"""How much does a seasonal profile help on PEMS07, and when does borrowing help?

Fits the shared least-squares model with twelve lags to raw readings, to deviations from
the level of each sensor, and to deviations from a seasonal profile, given histories of
different lengths. Each fit, the profile included, sees only its history. Forecasts of
one hour are scored over the two weeks after it, in vehicles per five minutes.

Usage
-----
::

    python benchmarks/pems07/seasonal_profile.py --days 7      # one history
    python benchmarks/pems07/seasonal_profile.py --collect     # join the parts

The record is ``benchmarks/pems07/results/pems07_seasonal_profile.json``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from koopman_graph import __version__
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, SeasonalProfile
from koopman_graph.metrics import evaluate_forecast

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data" / "pems07" / "raw"
DAY = 288
TEST_DAYS = (56, 84)  # first days of the test periods
TEST_LENGTH = 14
SENSOR_STEP = 4  # every fourth sensor
ORIGIN_STEP = 6
HORIZONS = tuple(range(1, 13))


def load() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return flows, which of them were measured, and the links between the sensors.

    Returns
    -------
    tuple of Tensor
        Flows ``(T, N, 1)``, mask ``(T, N)``, and edges in both directions.
    """
    with np.load(RAW / "PEMS07.npz") as archive:
        flow = archive[archive.files[0]][:, ::SENSOR_STEP, :1]
    values = torch.from_numpy(flow.astype(np.float32))
    nodes = values.shape[1]
    # Every node reads only itself here, so a ring stands in for the roads.
    ring = torch.arange(nodes)
    edges = torch.stack([ring, (ring + 1) % nodes])
    return values, values[..., 0] > 0, torch.cat([edges, edges.flip(0)], dim=1)


def score(days: int, first_test_day: int) -> dict[str, float]:
    """Return the error of every variant for one history and one test period.

    Parameters
    ----------
    days : int
        Length of the history.
    first_test_day : int
        Day on which the history ends.

    Returns
    -------
    dict
        Mean absolute error over the next twelve steps, by variant.
    """
    values, measured, edges = load()
    split = first_test_day * DAY
    start, stop = split - days * DAY, split + TEST_LENGTH * DAY

    def sequence(first: int, last: int) -> GraphSnapshotSequence:
        return GraphSnapshotSequence.from_arrays(
            values[first:last], edges, observation_masks=measured[first:last]
        )

    train, test = sequence(start, split), sequence(split - 12, stop)
    week, day = 7 * DAY, DAY
    profiles = {
        "raw readings": None,
        "level only": SeasonalProfile.fit(train),
        "day, own average": SeasonalProfile.fit(train, period=day, borrow=0.0),
        "day": SeasonalProfile.fit(train, period=day),
    }
    if days >= 7:
        profiles["week, own average"] = SeasonalProfile.fit(
            train, period=week, borrow=0.0
        )
        profiles["week"] = SeasonalProfile.fit(train, period=week)
    errors = {}
    for name, profile in profiles.items():
        seen, later = train, test
        if profile is not None:
            seen = profile.transform_sequence(train, start=0)
            later = profile.transform_sequence(test, start=days * DAY - 12)
        if name == "week, own average" and days == 7:
            # After one cycle a sensor's own average repeats the training data and
            # leaves nothing to fit. Take the coefficients of the daily deviations.
            seen = profiles["day"].transform_sequence(train, start=0)
        model = GraphDMDBaseline(
            filter_degree=0, delays=12, ridge=1e-4, dictionary="affine"
        ).fit(seen)
        # The error of a deviation is that of the reading.
        result = evaluate_forecast(
            model,
            later,
            horizons=HORIZONS,
            start_indices=range(11, len(later) - 12, ORIGIN_STEP),
            history_len=12,
            aggregation="pooled",
        )
        errors[name] = float(np.mean([step.mae for step in result.horizons]))
        errors["last value held"] = float(
            np.mean([step.hold_last_mae for step in result.horizons])
            if profile is None
            else errors["last value held"]
        )
    return errors


def main() -> None:
    """Score one history, or join all parts into the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--parts", type=Path, default=HERE / "results" / "parts")
    arguments = parser.parse_args()
    if not arguments.collect:
        warnings.simplefilter("ignore")
        errors = {str(day): score(arguments.days, day) for day in TEST_DAYS}
        arguments.parts.mkdir(parents=True, exist_ok=True)
        path = arguments.parts / f"{arguments.days}.json"
        path.write_text(json.dumps(errors, indent=2))
        print(path)
        return
    parts = {
        int(path.stem): json.loads(path.read_text())
        for path in sorted(arguments.parts.glob("*.json"), key=lambda p: int(p.stem))
    }
    table = {
        str(days): {
            name: round(float(np.mean([period[name] for period in errors.values()])), 2)
            for name in next(iter(errors.values()))
        }
        for days, errors in parts.items()
    }
    record = {
        "library_version": __version__,
        "data": "PEMS07 flow, every fourth sensor (221), 98 days",
        "metric": "mean absolute error over 12 steps, vehicles per 5 minutes",
        "test_periods": [f"days {day} to {day + TEST_LENGTH}" for day in TEST_DAYS],
        "history_days": table,
        "by_period": {str(days): errors for days, errors in parts.items()},
    }
    path = HERE / "results" / "pems07_seasonal_profile.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    for days, errors in table.items():
        print(days, errors)


if __name__ == "__main__":
    main()
