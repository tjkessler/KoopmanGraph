"""What helps? All estimators against the size of the crowd, and over unevenness, imbalance, and lag."""

from __future__ import annotations

import sys
from functools import lru_cache

import common as c
import numpy as np

FITS = {
    "two": c.fit_two,
    "two_estimated": c.fit_two_estimated,
    "two_change": c.fit_change,
    "two_attraction": lambda n, room: c.fit_attraction(n, room, use=2),
    "three_flat": c.fit_three,
    "three_attraction": lambda n, room: c.fit_attraction(n, room, use=3),
    "two_attraction_fine": lambda n, room: c.fit_attraction(n, room, use=2, smooth=120),
    "three_attraction_fine": lambda n, room: c.fit_attraction(
        n, room, use=3, smooth=120
    ),
}


@lru_cache(maxsize=16)
def hall(strength: float, lag: float) -> c.Hall:
    """Hall with a dense center."""
    return c.Hall("center", strength, lag)


def fit(
    strength: float, lag: float, extra: float, people: int, seed: int, names: list
) -> dict:
    """Fit one crowd with the named estimators and with the joint one."""
    room = hall(strength, lag)
    rng = np.random.default_rng(
        [seed, people, *(round(100 * v) for v in (strength, lag, extra))]
    )
    counts = room.count(people, extra, rng)
    out = {name: FITS[name](counts, room) for name in names}
    joint = c.fit_joint(counts, room)
    density = counts[0] / counts[0].sum()
    return out | {
        "joint": joint.pace,
        "share": joint.share,
        "steady_error": 0.5 * (joint.steady - room.steady).abs().sum().item(),
        "flat_error": 0.5 * (room.steady - 1 / len(room.steady)).abs().sum().item(),
        "moved": 0.5 * (density - joint.steady).abs().sum().item(),
        "moved_true": 0.5 * (room.start(extra) - room.steady).abs().sum().item(),
    }


GROWTH = (
    1000,
    3000,
    10_000,
    30_000,
    100_000,
    300_000,
    1_000_000,
    3_000_000,
    30_000_000,
)

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "growth":
        names = ["two", "two_estimated", "two_change", "three_flat"]
        tasks = [
            dict(strength=s, lag=lag, extra=0.1, people=n, seed=k, names=names)
            for s, lag in ((3.0, 6.0), (1.5, 1.0))
            for n in GROWTH
            for k in range(40)
        ]
    elif what in ("sweep", "sweep_small"):
        tasks = [
            dict(
                strength=s,
                lag=lag,
                extra=e,
                people=3_000_000 if what == "sweep" else 100_000,
                seed=k,
                names=["two", "three_flat"],
            )
            for s in (0.0, 1.5, 3.0)
            for lag in (0.25, 1.0, 3.0, 6.0, 10.0)
            for e in (0.0, 0.05, 0.1, 0.3)
            for k in range(64)
        ]
    else:  # The usual likelihood with a free steady density, with 60 and 120 modes.
        names = ["two_attraction", "three_attraction"]
        names += [f"{name}_fine" for name in names]
        tasks = [
            dict(strength=s, lag=lag, extra=e, people=n, seed=k, names=names)
            for s, lag, e in ((3.0, 6.0, 0.1), (1.5, 1.0, 0.1), (1.5, 1.0, 0.0))
            for n in (10_000, 300_000, 30_000_000)
            for k in range(12)
        ]
    records = c.run(fit, tasks, f"results_{what}.json")
    groups = {}
    for r in records:
        groups.setdefault(
            (r["strength"], r["lag"], r["extra"], r["people"]), []
        ).append(r)
    for key, rows in groups.items():
        shown = [*rows[0]["names"], "joint", "steady_error"]
        print(key, " | ".join(f"{n} {c.summary(r[n] for r in rows)}" for n in shown))
