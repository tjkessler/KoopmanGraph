"""Fit a car-following rule on some platoons and forecast others.

The data are the cleaned OpenACC recordings of the Ultra-AV collection (Zhou et al.,
Sci. Data 11, 1123, 2024), figshare record 26339512: ``step2_ASta.csv`` (79 MB) and
``step2_ZalaZone.csv`` (311 MB). They list pairs of cars, some in several pieces.
Platoons are put together again from pairs that show the same car with the same speeds.

Run ``python benchmarks/measured_networks/platoons.py FOLDER`` with the folder of the
files.
"""

from __future__ import annotations

import itertools
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from common import as_edges, rms, settings, write
from torch_geometric.data import Data

from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
from koopman_graph.uq import JointForecastUQ

STEP = 0.5
PER_STEP = 5  # readings at 10 Hz
LAGS = 4  # most delays
HORIZON = 60
SLOWEST = 5.0
FARTHEST = 120.0
SHORTEST = 2 * HORIZON
LEADER = 100  # kind of the first car
SAME_SETTINGS = {"filter_degree": 2, "delays": LAGS, "ridge": 1e-6}
# The ridge weights that show how much the longer platoons depend on it.
RIDGES = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1)


@dataclass
class Platoon:
    """One uninterrupted drive.

    Attributes
    ----------
    cars : tuple of int
        Numbers of the cars, the leader first.
    speed : ndarray
        Speeds in m/s with shape ``(T, cars)``.
    gap : ndarray
        Distance of each follower to the car ahead in m, with shape ``(T, cars - 1)``.
    drive : int
        Number of the recording that the stretch belongs to.
    """

    cars: tuple[int, ...]
    speed: np.ndarray
    gap: np.ndarray
    drive: int

    @property
    def followers(self) -> int:
        """Return the number of followers."""
        return len(self.cars) - 1


@dataclass
class Pair:
    """Two cars in a row, as the files list them, at 10 Hz."""

    leader: int
    follower: int
    leader_speed: np.ndarray
    follower_speed: np.ndarray
    gap: np.ndarray


def read(path: Path) -> list[Platoon]:
    """Put the pairs of a file together to platoons, at 10 Hz.

    A car that follows in one pair and leads in another has exactly the same speeds in
    both, which tells how they lie in time. Moments without a reading are ``nan``.
    """
    columns = ["Trajectory_ID", "ID_LV", "ID_FAV", "Speed_LV", "Speed_FAV"]
    table = pd.read_csv(path, usecols=[*columns, "Spatial_Gap"])
    pairs = [
        Pair(
            int(rows.ID_LV.iloc[0]),
            int(rows.ID_FAV.iloc[0]),
            rows.Speed_LV.to_numpy(float),
            rows.Speed_FAV.to_numpy(float),
            rows.Spatial_Gap.to_numpy(float),
        )
        for _, rows in table.groupby("Trajectory_ID", sort=True)
    ]
    links = shared_moments(pairs)
    begin: dict[int, int] = {}
    platoons = []
    for first in range(len(pairs)):
        if first in begin:
            continue
        begin[first] = 0
        members = [first]
        for known in members:
            for other, shift in links.get(known, []):
                if other not in begin:
                    begin[other] = begin[known] + shift
                    members.append(other)
        platoon = join([pairs[k] for k in members], [begin[k] for k in members])
        if platoon is not None:
            platoon.drive = len(platoons)
            platoons.append(platoon)
    return platoons


def shared_moments(pairs: Sequence[Pair]) -> dict[int, list[tuple[int, int]]]:
    """Find pairs that show the same car, and how much later the other one starts.

    Four seconds of changing speed identify a moment. At least three seconds of such
    moments have to agree.
    """
    window = 40
    weights = np.random.default_rng(0).integers(1, 2**62, window, dtype=np.uint64)
    cars: dict[int, list[tuple[int, np.ndarray]]] = {}
    for index, pair in enumerate(pairs):
        cars.setdefault(pair.leader, []).append((index, pair.leader_speed))
        cars.setdefault(pair.follower, []).append((index, pair.follower_speed))
    links: dict[int, list[tuple[int, int]]] = {}
    for series in cars.values():
        marks, places, owners = [], [], []
        for index, speed in series:
            if len(speed) < window:
                continue
            view = np.lib.stride_tricks.sliding_window_view(speed, window)
            moving = (np.diff(view, axis=1) != 0).sum(axis=1) > window // 2
            bits = np.lib.stride_tricks.sliding_window_view(
                speed.view(np.uint64), window
            )
            marks.append((bits * weights).sum(axis=1, dtype=np.uint64)[moving])
            places.append(np.flatnonzero(moving))
            owners.append(np.full(int(moving.sum()), index))
        if not marks:
            continue
        mark, place, owner = map(np.concatenate, (marks, places, owners))
        order = np.argsort(mark, kind="stable")
        mark, place, owner = mark[order], place[order], owner[order]
        same = np.flatnonzero(mark[1:] == mark[:-1])
        found = Counter(
            zip(
                owner[same].tolist(),
                owner[same + 1].tolist(),
                (place[same] - place[same + 1]).tolist(),
                strict=True,
            )
        )
        for (one, other, shift), count in found.items():
            if one != other and count >= 30:
                links.setdefault(one, []).append((other, shift))
                links.setdefault(other, []).append((one, -shift))
    return links


def join(pairs: Sequence[Pair], begin: Sequence[int]) -> Platoon | None:
    """Combine the pairs of one recording, or return ``None`` if they form no chain."""
    after = {pair.leader: pair.follower for pair in pairs}
    first = [car for car in after if car not in after.values()]
    if len({(pair.leader, pair.follower) for pair in pairs}) != len(after) or (
        len(first) != 1
    ):
        return None
    cars = [first[0]]
    while cars[-1] in after:
        cars.append(after[cars[-1]])
    if len(cars) != len(after) + 1:
        return None
    start = min(begin)
    length = max(
        at - start + len(pair.gap) for pair, at in zip(pairs, begin, strict=True)
    )
    speed = np.full((length, len(cars)), np.nan)
    gap = np.full((length, len(cars) - 1), np.nan)
    for pair, at in zip(pairs, begin, strict=True):
        rows = slice(at - start, at - start + len(pair.gap))
        place = cars.index(pair.follower)
        speed[rows, place - 1] = pair.leader_speed
        speed[rows, place] = pair.follower_speed
        gap[rows, place - 1] = pair.gap
    return Platoon(tuple(cars), speed, gap, 0)


def stretches(platoon: Platoon) -> list[Platoon]:
    """Average over half a second and cut out what is no car following."""
    length = len(platoon.speed) // PER_STEP
    speed, gap = (
        values[: length * PER_STEP].reshape(length, PER_STEP, -1).mean(axis=1)
        for values in (platoon.speed, platoon.gap)
    )
    # Comparisons with a missing value are false.
    good = (speed >= SLOWEST).all(axis=1) & np.isfinite(gap).all(axis=1)
    good &= ((gap > 0) & (gap < FARTHEST)).all(axis=1)
    change = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
    return [
        Platoon(platoon.cars, speed[start:stop], gap[start:stop], platoon.drive)
        for start, stop in change.reshape(-1, 2)
        if stop - start >= SHORTEST
    ]


Wiring = Callable[[int], torch.Tensor]


def chain(cars: int) -> torch.Tensor:
    """Every car reads the one ahead."""
    return as_edges([(car, car - 1) for car in range(1, cars)])


def wrong_order(seed: int) -> Wiring:
    """Every car behind the first follower reads another car than the one ahead."""

    def wiring(cars: int) -> torch.Tensor:
        generator = np.random.default_rng(1000 * seed + cars)
        pairs = [(1, 0)]
        for car in range(2, cars):
            others = [k for k in range(cars) if k not in (car, car - 1)]
            pairs.append((car, int(generator.choice(others))))
        return as_edges(pairs)

    return wiring


def all_read_the_leader(cars: int) -> torch.Tensor:
    """Every car reads the first one."""
    return as_edges([(car, 0) for car in range(1, cars)])


def sequence(
    platoon: Platoon, wiring: Wiring = chain, each_car: bool = False
) -> GraphSnapshotSequence:
    """Describe a stretch by gap and speed of every car.

    The leader is a node of its own kind. Its equation is fitted and never used, because
    forecasts get its true speed. All followers share one rule, or, with ``each_car``,
    every car has its own.
    """
    gap = np.column_stack([np.zeros(len(platoon.gap)), platoon.gap])
    kinds = np.array(platoon.cars) if each_car else np.zeros(len(platoon.cars), int)
    kinds[0] = LEADER
    return GraphSnapshotSequence.from_arrays(
        np.stack([gap, platoon.speed], axis=-1),
        wiring(len(platoon.cars)),
        node_type=kinds,
        dtype=torch.float64,
    )


def starts(platoon: Platoon) -> range:
    """Return starting points of forecasts that do not overlap."""
    return range(LAGS - 1, len(platoon.speed) - HORIZON, HORIZON)


def forecasts(
    model: GraphDMDBaseline, data: Sequence[GraphSnapshotSequence], begin: list[range]
) -> list[np.ndarray]:
    """Forecast from every starting point, with all platoons side by side in one graph.

    After every step the leaders get their true speed. Returns one array per platoon
    with shape ``(starts, steps, followers, 2)``.
    """
    pieces = [(item, k) for item, at in zip(data, begin, strict=True) for k in at]
    offsets = np.cumsum([0, *(item.num_nodes for item, _ in pieces)])
    edges = torch.cat(
        [
            item.edge_index + int(offset)
            for (item, _), offset in zip(pieces, offsets[:-1], strict=True)
        ],
        dim=1,
    )
    kinds = torch.cat([item[0].node_type for item, _ in pieces])
    leaders = kinds == LEADER

    def truth(shift: int) -> torch.Tensor:
        return torch.cat([item[start + shift].x for item, start in pieces])

    window = [truth(shift) for shift in range(1 - model.delays, 1)]
    found = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step in range(1, HORIZON + 1):
            graphs = [Data(x=x, edge_index=edges, node_type=kinds) for x in window]
            after = model.predict(graphs[-1], 1, history=graphs[:-1])[0].x
            after = torch.where(leaders[:, None], truth(step), after)
            window = [*window[1:], after]
            found.append(after)
    parts = np.split(torch.stack(found).numpy(), offsets[1:-1], axis=1)
    result, position = [], 0
    for at in begin:
        chosen = parts[position : position + len(at)]
        result.append(np.stack([part[:, 1:] for part in chosen]))
        position += len(at)
    return result


def choose(
    train: list[Platoon], wiring: Wiring, hops: Sequence[int], each_car: bool = False
) -> GraphDMDBaseline:
    """Choose settings on drives held out of the training data, then fit to all of it.

    The search of the library does not know that the future of the leader is given.
    """
    drives = sorted({item.drive for item in train})
    folds = [set(drives[k::3]) for k in range(min(3, len(drives)))]
    data = [sequence(item, wiring, each_car) for item in train]
    begin = [starts(item) for item in train]
    best, chosen = np.inf, None
    for hop, delays, ridge in itertools.product(hops, (2, LAGS), (1e-6, 1e-2)):
        options = {
            "adjacency": "random_walk",
            "filter_degree": hop,
            "delays": delays,
            "ridge": ridge,
            "time_step": STEP,
            "node_kinds": True,
        }
        errors = []
        for fold in folds:
            rest = [k for k, item in enumerate(train) if item.drive not in fold]
            out = [k for k, item in enumerate(train) if item.drive in fold]
            try:
                model = GraphDMDBaseline(**options).fit([data[k] for k in rest])
                found = forecasts(
                    model, [data[k] for k in out], [begin[k] for k in out]
                )
            except ValueError:  # a car that drives in the held-out part only
                continue
            test = [train[k] for k in out]
            errors.append(score(found, test)["all cars, speed (m/s)"])
        if errors and rms(np.array(errors)) < best:
            best, chosen = rms(np.array(errors)), options
    assert chosen is not None
    return GraphDMDBaseline(**chosen).fit(data)


MEASURES = ("last car, speed (m/s)", "all cars, speed (m/s)", "all cars, gap (m)")


def losses(
    predicted: Sequence[np.ndarray], platoons: Sequence[Platoon]
) -> dict[int, np.ndarray]:
    """Return the sum of squared errors and their number for every recording.

    The arrays have one row per measure.
    """
    result: dict[int, np.ndarray] = {}
    for values, platoon in zip(predicted, platoons, strict=True):
        found = result.setdefault(platoon.drive, np.zeros((len(MEASURES), 2)))
        for forecast, start in zip(values, starts(platoon), strict=True):
            window = slice(start + 1, start + 1 + HORIZON)
            wrong = forecast[..., 1] - platoon.speed[window, 1:]
            apart = forecast[..., 0] - platoon.gap[window]
            for row, error in enumerate((wrong[:, -1], wrong, apart)):
                found[row] += np.square(error).sum(), error.size
    return result


def total(
    found: dict[int, np.ndarray], drives: Sequence[int] | None = None
) -> np.ndarray:
    """Return root mean square errors over some recordings, one per measure."""
    chosen = sorted(found) if drives is None else drives
    sums = np.sum([found[drive] for drive in chosen], axis=0)
    return np.sqrt(sums[:, 0] / np.maximum(sums[:, 1], 1))


def score(
    predicted: Sequence[np.ndarray], platoons: Sequence[Platoon]
) -> dict[str, float]:
    """Return root mean square errors over all steps of all forecasts."""
    return dict(zip(MEASURES, total(losses(predicted, platoons)).tolist(), strict=True))


def difference(
    ours: dict[int, np.ndarray], theirs: Sequence[dict[int, np.ndarray]]
) -> dict[str, list[float]]:
    """Return how much lower our error is, in percent, with a 95% interval.

    Whole recordings are drawn at random with replacement. Of several rivals the median
    counts.
    """
    drives = sorted(ours)
    generator = np.random.default_rng(0)

    def gain(chosen: Sequence[int]) -> np.ndarray:
        rival = np.median([total(one, chosen) for one in theirs], axis=0)
        return 100 * (1 - total(ours, chosen) / rival)

    draws = [gain(generator.choice(drives, len(drives)).tolist()) for _ in range(2000)]
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return {
        name: [round(float(value), 1) for value in row]
        for name, row in zip(
            MEASURES, np.stack([gain(drives), low, high], axis=1), strict=True
        )
    }


def held(platoons: Sequence[Platoon]) -> list[np.ndarray]:
    """Forecast that every car keeps its speed and its gap."""
    result = []
    for item in platoons:
        now = [
            np.stack([item.gap[at], item.speed[at, 1:]], axis=-1) for at in starts(item)
        ]
        result.append(np.repeat(np.stack(now)[:, None], HORIZON, axis=1))
    return result


def shifted(platoons: Sequence[Platoon], delay: float) -> list[np.ndarray]:
    """Forecast that every car repeats the leader, ``delay`` seconds per car later."""
    result = []
    for item in platoons:
        time = np.arange(len(item.speed)) * STEP
        rows = []
        for at in starts(item):
            ahead = time[at + 1 : at + 1 + HORIZON]
            speeds = [
                np.interp(ahead - delay * car, time, item.speed[:, 0])
                for car in range(item.followers + 1)
            ]
            speed = np.stack(speeds, axis=1)
            gap = item.gap[at] + np.cumsum(-np.diff(speed, axis=1), axis=0) * STEP
            rows.append(np.stack([gap, speed[:, 1:]], axis=-1))
        result.append(np.stack(rows))
    return result


def compare(
    train: list[Platoon], test: list[Platoon], fixed: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Fit all models on some platoons and score them on others.

    With ``fixed`` settings, nothing is searched.
    """
    begin = [starts(item) for item in test]
    details: dict[str, dict[int, np.ndarray]] = {}

    def run(
        name: str,
        wiring: Wiring,
        hops: Sequence[int] = (1, 2),
        fitted_on: list[Platoon] = train,
        each_car: bool = False,
    ) -> tuple[GraphDMDBaseline, dict[str, Any]]:
        if fixed is None:
            model = choose(fitted_on, wiring, hops, each_car)
        else:
            options = {**fixed, "filter_degree": min(max(hops), fixed["filter_degree"])}
            model = GraphDMDBaseline(
                adjacency="random_walk", time_step=STEP, node_kinds=True, **options
            ).fit([sequence(item, wiring, each_car) for item in fitted_on])
        data = [sequence(item, wiring, each_car) for item in test]
        details[name] = losses(forecasts(model, data, begin), test)
        return model, {**summary(details[name]), "settings": settings(model)}

    def summary(found: dict[int, np.ndarray]) -> dict[str, Any]:
        return dict(zip(MEASURES, total(found).tolist(), strict=True))

    result: dict[str, Any] = {}
    details["nothing changes"] = losses(held(test), test)
    result["nothing changes"] = summary(details["nothing changes"])
    delays = np.arange(0.0, 3.01, 0.1)
    errors = [score(shifted(train, d), train)["all cars, speed (m/s)"] for d in delays]
    delay = float(delays[int(np.argmin(errors))])
    details["shifted leader"] = losses(shifted(test, delay), test)
    result["shifted leader"] = {
        **summary(details["shifted leader"]),
        "delay (s)": round(delay, 1),
    }
    name = "own past only"
    result[name] = run(name, chain, hops=(0,))[1]
    name = "all read the leader"
    result[name] = run(name, all_read_the_leader, hops=(1,))[1]
    wrong = [f"wrong order {seed}" for seed in range(5)]
    for seed, name in enumerate(wrong):
        result[name] = run(name, wrong_order(seed))[1]
    shared, result["shared rule"] = run("shared rule", chain)
    known = {car for item in train for car in item.cars[1:]}
    if all(set(item.cars[1:]) <= known for item in test):
        name = "rule for each car"
        result[name] = run(name, chain, each_car=True)[1]
    name = "shared rule fitted to the test drives"
    result[name] = run(name, chain, fitted_on=test)[1]
    ours = details["shared rule"]
    result["percent better than, with 95% interval"] = {
        **{
            name: difference(ours, [details[name]])
            for name in details
            if name not in ("shared rule", *wrong)
        },
        "wrong order (median of 5)": difference(ours, [details[k] for k in wrong]),
    }
    result["coverage of 90% intervals"] = coverage(shared, test)
    result["recordings"] = [
        {
            "cars": list(item.cars),
            "forecasts": sum(len(starts(p)) for p in test if p.drive == drive),
            "median time gap (s)": time_gaps([p for p in test if p.drive == drive]),
            "last car, speed (m/s)": {
                name: round(float(total(found, [drive])[0]), 3)
                for name, found in details.items()
            },
        }
        for drive in sorted(ours)
        for item in [next(p for p in test if p.drive == drive)]
    ]
    result["test forecasts"] = sum(len(at) for at in begin)
    result["train recordings"] = len({item.drive for item in train})
    result["train minutes"] = round(sum(len(p.speed) for p in train) * STEP / 60, 1)
    return result


def time_gaps(platoons: Sequence[Platoon]) -> list[float]:
    """Return the median of distance over speed for every follower."""
    ratio = np.concatenate([item.gap / item.speed[:, 1:] for item in platoons])
    return np.median(ratio, axis=0).round(2).tolist()


def coverage(model: GraphDMDBaseline, test: list[Platoon]) -> dict[str, float]:
    """Return how often intervals from the fit contain the speed of the last car.

    The path of the leader is given, so nothing disturbs it.
    """
    levels = model.noise_levels()
    process = levels.process.clone()
    process[model._node_labels.index(LEADER)] = 0.0
    model._noise = replace(levels, process=process, shared=0 * levels.shared)
    bands, hits = JointForecastUQ(model), []
    for platoon in test:
        data = sequence(platoon)
        cars = len(platoon.cars)
        last = torch.zeros(cars, dtype=torch.float64)
        last[-1] = 1.0
        # The spread depends on the graph and not on the readings.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            band = bands.predict_sum(
                data[LAGS - 1],
                HORIZON,
                last,
                history=[data[k] for k in range(LAGS - model.delays, LAGS - 1)],
            )
        half = (band.upper - band.lower)[:, 0, 1].numpy() / 2
        for forecast, start in zip(
            forecasts(model, [data], [starts(platoon)])[0], starts(platoon), strict=True
        ):
            truth = platoon.speed[start + 1 : start + 1 + HORIZON, -1]
            hits.append(np.abs(truth - forecast[:, -1, 1]) <= half)
    model._noise = levels
    share = np.mean(hits, axis=0)
    return {
        "over 30 s": float(share.mean()),
        "after 1 s": float(share[1]),
        "after 10 s": float(share[19]),
        "after 30 s": float(share[-1]),
    }


def other_orders(folder: Path, fixed: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fit on two orders of five cars and forecast the third."""
    drives = [
        part for item in read(folder / "step2_ASta.csv") for part in stretches(item)
    ]
    result = {}
    for order in sorted({item.cars for item in drives}):
        test = [item for item in drives if item.cars == order]
        train = [item for item in drives if item.cars != order]
        name = "-".join(str(car) for car in order)
        result[name] = compare(train, test, fixed)
        show(name, result[name])
    return result


def longer_platoons(
    folder: Path, fixed: dict[str, Any] | None = None, *, strict: bool = False
) -> dict[str, Any]:
    """Fit on platoons of 3 to 7 cars and forecast those of 9 to 11.

    The first cars of a platoon may be missing from the files altogether. ``strict``
    leaves out all short platoons that could be a later part of a test platoon.
    """
    parts = [
        part for item in read(folder / "step2_ZalaZone.csv") for part in stretches(item)
    ]
    train = [item for item in parts if 3 <= len(item.cars) <= 7]
    test = [item for item in parts if len(item.cars) >= 9]
    if strict:
        whole = {item.cars for item in test}
        train = [k for k in train if not any(later_part(k.cars, w) for w in whole)]
    result = compare(train, test, fixed)
    show("longer platoons", result)
    return result


def later_part(cars: Sequence[int], platoon: Sequence[int]) -> bool:
    """Return whether cars drive in this order in a platoon, but not at its front."""
    rest = iter(platoon)
    return cars[0] != platoon[0] and all(car in rest for car in cars)


def main(folder: Path) -> None:
    """Run both tests side by side and store the record."""
    with ProcessPoolExecutor(3) as pool:
        jobs = {
            "other orders": pool.submit(other_orders, folder),
            "longer platoons": pool.submit(longer_platoons, folder),
            # Computed afterwards, to see what the choices change.
            "other orders, same settings for all": pool.submit(
                other_orders, folder, SAME_SETTINGS
            ),
            "longer platoons, strict choice": pool.submit(
                longer_platoons, folder, strict=True
            ),
        }
        by_ridge = {
            name: {
                f"{ridge:g}": pool.submit(
                    longer_platoons,
                    folder,
                    {**SAME_SETTINGS, "ridge": ridge},
                    strict=strict,
                )
                for ridge in RIDGES
            }
            for name, strict in (
                ("longer platoons, by ridge weight", False),
                ("longer platoons, strict choice, by ridge weight", True),
            )
        }
        record = {name: job.result() for name, job in jobs.items()}
        for name, runs in by_ridge.items():
            record[name] = {ridge: job.result() for ridge, job in runs.items()}
    write("results_platoons.json", record)


def show(name: str, result: dict[str, Any]) -> None:
    """Print one comparison."""
    print(f"\n{name}", flush=True)
    for model, values in result.items():
        if model == "recordings":
            continue
        if isinstance(values, dict):
            text = ", ".join(
                f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}"
                for key, value in values.items()
            )
        else:
            text = str(values)
        print(f"  {model:40s} {text}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
