"""Intervals for sensors and for the total of a network, and a fit to the whole record.

Three separate groups of 50 connected PEMS07 sensors. The model gets twelve five-minute
readings after a weekly profile was subtracted, both learned from four weeks. One
further week calibrates, and the last two weeks test 90% intervals for the next hour.

A profile follows the weeks it was learned from, so their deviations from it are smaller
than those of later weeks, and a model fitted to them expects errors that are too small.
Every training week is therefore compared with a profile of the other three. The record
also shows what happens without this precaution.

Run ``python benchmarks/pems07/intervals.py``. It needs the raw record, see
``docs/source/data.rst``. ``--full-fit`` also fits all 883 sensors and 28,224 snapshots
and reports the largest memory in use.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
from koopman_graph.data import SeasonalProfile
from koopman_graph.datasets import PemsTrafficBenchmark
from koopman_graph.uq import JointForecastUQ

WEEK = 7 * 288
DELAYS = 12
STEPS = 12
LEVEL = 0.9
RECORD = Path(__file__).parent / "results" / "intervals.json"


def groups(sequence: GraphSnapshotSequence, readings: np.ndarray) -> list[list[int]]:
    """Return three groups of 50 connected sensors that share no sensor."""
    neighbors: dict[int, set[int]] = {}
    for first, last in sequence.edge_index.T.tolist():
        if first != last:
            neighbors.setdefault(first, set()).add(last)
            neighbors.setdefault(last, set()).add(first)
    working = set(np.flatnonzero((readings == 0).mean(axis=0) < 0.02).tolist())
    chosen: list[list[int]] = []
    for start in range(0, readings.shape[1], 7):
        if start not in working:
            continue
        members = [start]
        for node in members:
            for near in sorted(neighbors.get(node, ())):
                if near in working and near not in members and len(members) < 50:
                    members.append(near)
        used = {node for group in chosen for node in group}
        if len(members) == 50 and not used & set(members):
            chosen.append(members)
        if len(chosen) == 3:
            break
    return chosen


def other_weeks(x: torch.Tensor, edges: torch.Tensor) -> list[GraphSnapshotSequence]:
    """Subtract from every week the profile of the other weeks."""
    weeks = len(x) // WEEK
    result = []
    for week in range(weeks):
        own = slice(week * WEEK, (week + 1) * WEEK)
        mask = torch.ones(x.shape[:2], dtype=torch.bool)
        mask[own] = False
        profile = SeasonalProfile.fit(x, mask, period=WEEK)
        part = GraphSnapshotSequence.from_arrays(x[own], edges, dtype=torch.float64)
        result.append(profile.transform_sequence(part, start=own.start))
    return result


def coverage(
    bands: JointForecastUQ, data: GraphSnapshotSequence, starts: range
) -> dict[str, float]:
    """Return how often the intervals contain the readings after 5 and 60 minutes."""
    nodes, totals = [], []
    for count, start in enumerate(starts):
        history = [data[k] for k in range(start - DELAYS + 1, start)]
        truth = torch.stack([data[start + 1 + k].x for k in range(STEPS)])
        total = bands.predict_sum(data[start], STEPS, level=LEVEL, history=history)
        value = truth.sum(dim=1, keepdim=True)
        totals.append(((value >= total.lower) & (value <= total.upper)).flatten())
        if count % 3 == 0:
            band = bands.predict_interval(
                data[start], STEPS, level=LEVEL, history=history
            )
            low = torch.stack([graph.x for graph in band.lower])
            high = torch.stack([graph.x for graph in band.upper])
            inside = (truth >= low) & (truth <= high)
            nodes.append(inside.double().mean(dim=(1, 2)))
    sensor = torch.stack(nodes).mean(dim=0)
    total = torch.stack(totals).double().mean(dim=0)
    return {
        "sensor, 5 min": round(float(sensor[0]), 3),
        "sensor, 60 min": round(float(sensor[-1]), 3),
        "total, 5 min": round(float(total[0]), 3),
        "total, 60 min": round(float(total[-1]), 3),
    }


def main() -> None:
    """Compute and store the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-fit", action="store_true")
    arguments = parser.parse_args()
    whole = PemsTrafficBenchmark("07").load_raw_sequence()
    readings = torch.stack([graph.x[:, 0] for graph in whole]).double().numpy()
    record: dict[str, object] = {"level": LEVEL, "groups": []}
    for members in groups(whole, readings):
        place = {node: index for index, node in enumerate(members)}
        pairs = {
            (place[a], place[b])
            for a, b in whole.edge_index.T.tolist()
            if a in place and b in place and a != b
        }
        edges = torch.tensor(sorted(pairs | {(b, a) for a, b in pairs})).T
        x = torch.tensor(readings[-7 * WEEK :, members])[..., None]
        whole_profile = SeasonalProfile.fit(x[: 4 * WEEK], period=WEEK)
        data = whole_profile.transform_sequence(
            GraphSnapshotSequence.from_arrays(x, edges, dtype=torch.float64), start=0
        )
        rows = {}
        for name, train in (
            ("", other_weeks(x[: 4 * WEEK], edges)),
            (", profile of the same weeks", data.slice(0, 4 * WEEK)),
        ):
            model = GraphDMDBaseline(
                adjacency="random_walk", delays=DELAYS, dictionary="linear"
            ).fit(train)
            starts = range(5 * WEEK, len(data) - STEPS - 1, STEPS)
            rows["from the fit" + name] = coverage(JointForecastUQ(model), data, starts)
            if name:
                continue
            measured = JointForecastUQ(model).calibrate(
                data.slice(4 * WEEK, 5 * WEEK), steps=STEPS
            )
            rows["calibrated on one week"] = coverage(measured, data, starts)
            levels = model._noise
            model._noise = replace(levels, shared=0 * levels.shared)
            rows["sensors taken for independent"] = coverage(
                JointForecastUQ(model), data, starts
            )
        record["groups"].append(rows)
        for name, row in rows.items():
            print(f"{name:42s} {row}", flush=True)
    if arguments.full_fit:
        begin = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GraphDMDBaseline(adjacency="random_walk", delays=DELAYS).fit(whole)
        # Kilobytes on Linux, bytes on macOS.
        unit = 1e9 if sys.platform == "darwin" else 1e6
        record["full fit"] = {
            "rows": model._training.rows,
            "seconds": round(time.perf_counter() - begin),
            "peak memory (GB)": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit, 2
            ),
        }
        print(record["full fit"])
    RECORD.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
