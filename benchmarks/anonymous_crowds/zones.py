"""Does it matter where the extra people are? The second law for every zone, and fits for random zones."""

from __future__ import annotations

from functools import lru_cache

import common as c
import numpy as np

PEOPLE, EXTRA = 3_000_000, 0.1


@lru_cache(maxsize=16)
def hall(strength: float, lag: float) -> c.Hall:
    """Hall with a dense center."""
    return c.Hall("center", strength, lag)


def predict(strength: float, lag: float) -> dict:
    """Second law with the zone at every free cell."""
    room = hall(strength, lag)
    zones = [(x.item(), y.item()) for x, y in zip(*room.places, strict=True)]
    return {
        "zones": zones,
        "limit": [c.limit_three(room, PEOPLE, EXTRA, z) for z in zones],
        "left": c.limit_three(room, PEOPLE, EXTRA, "left"),
    }


def fit(strength: float, lag: float, x: float, y: float, crowds: int) -> dict:
    """Fit crowds whose extra people start in one zone."""
    room = hall(strength, lag)
    rng = np.random.default_rng([6, *(round(100 * v) for v in (strength, lag, x, y))])
    out = {"three_flat": [], "joint": [], "steady_error": []}
    for _ in range(crowds):
        counts = room.count(PEOPLE, EXTRA, rng, zone=(x, y))
        joint = c.fit_joint(counts, room)
        out["three_flat"].append(c.fit_three(counts, room))
        out["joint"].append(joint.pace)
        out["steady_error"].append(
            0.5 * (joint.steady - room.steady).abs().sum().item()
        )
    return out | {"limit": c.limit_three(room, PEOPLE, EXTRA, (x, y))}


if __name__ == "__main__":
    settings = [
        dict(strength=s, lag=lag) for s in (1.5, 3.0) for lag in (1.0, 3.0, 6.0, 10.0)
    ]
    for r in c.run(predict, settings, "results_zones_law.json"):
        v = np.array(r["limit"])
        print(
            f"center {r['strength']}, lag {r['lag']}: predicted pace {v.min():.2f} to {v.max():.2f}, "
            f"median {np.median(v):.2f}, within 10% for {np.mean(abs(v - 1) < 0.1):.0%} of the zones, "
            f"above 2 for {np.mean(v > 2):.1%}"
        )
    x, y = (v.numpy() for v in hall(1.5, 1.0).places)
    chosen = np.random.default_rng(5).choice(len(x), 40, replace=False)
    tasks = [
        dict(strength=s, lag=lag, x=float(x[k]), y=float(y[k]), crowds=8)
        for s in (1.5, 3.0)
        for lag in (1.0, 6.0)
        for k in chosen
    ]
    records = c.run(fit, tasks, "results_zones.json")
    for name in ("three_flat", "joint"):
        v = np.array([np.median(r[name]) for r in records])
        print(
            f"{name}: medians of 160 zones and settings from {v.min():.2f} to {v.max():.2f}, within 5% for {np.mean(abs(v - 1) < 0.05):.0%}"
        )
