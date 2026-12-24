"""Do the two laws predict what the fits return? Crowds are drawn from the motion between cells."""

from __future__ import annotations

from functools import lru_cache

import common as c
import numpy as np

REPEATS = 40


@lru_cache(maxsize=16)
def hall(pattern: str, strength: float, lag: float) -> c.Hall:
    """Hall for one setting."""
    return c.Hall(pattern, strength, lag)


def compare(
    law: int, pattern: str, strength: float, lag: float, extra: float, people: int
) -> dict:
    """Fit repeated crowds and compute the prediction."""
    room = hall(pattern, strength, lag)
    rng = np.random.default_rng([law, people, round(100 * lag), round(100 * strength)])
    crowds = [room.count(people, extra, rng, counts=law + 1) for _ in range(REPEATS)]
    fits = [(c.fit_two if law == 1 else c.fit_three)(n, room) for n in crowds]
    limit = (
        c.limit_two(room, people) if law == 1 else c.limit_three(room, people, extra)
    )
    emptiest = people * room.steady.min().item()
    return {"fits": fits, "limit": limit, "emptiest": emptiest}


def size(pattern: str, strength: float, lag: float) -> dict:
    """Critical crowd size and how visible the wrong density is there."""
    people, visible, slow = c.critical_size(hall(pattern, strength, lag))
    return {"critical": people, "visible": visible, "visible_slow": slow}


if __name__ == "__main__":
    sizes = (3000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 30_000_000)
    settings = [("waves", 0.1), ("waves", 0.3), ("center", 1.5), ("center", 3.0)]
    tasks = [
        dict(law=1, pattern=p, strength=s, lag=lag, extra=0.0, people=n)
        for p, s in settings
        for lag in (0.25, 1.0, 4.0)
        for n in sizes[:-1]
    ]
    tasks += [
        dict(law=2, pattern="center", strength=s, lag=lag, extra=e, people=n)
        for s in (1.5, 3.0)
        for lag in (1.0, 3.0, 6.0)
        for e in (0.1, 0.3)
        for n in sizes
    ]
    records = c.run(compare, tasks, "results_laws.json")
    for law in (1, 2):
        rows = [r for r in records if r["law"] == law and r["emptiest"] >= 10]
        found = np.array([np.median(r["fits"]) for r in rows])
        limit = np.array([r["limit"] for r in rows])
        inside = (limit > 0.0801) & (limit < 31.9)
        off = np.abs(found / limit - 1)[inside]
        print(
            f"law {law}: {inside.sum()} settings inside the search range, median within "
            f"{np.median(off):.1%}, 90% within {np.quantile(off, 0.9):.1%}, worst {off.max():.0%}"
        )
    lags = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    records = c.run(
        size,
        [dict(pattern=p, strength=s, lag=lag) for p, s in settings for lag in lags],
        "results_sizes.json",
    )
    for r in records:
        print(
            f"{r['pattern']} {r['strength']} lag {r['lag']}: critical size {r['critical']:.0f}, "
            f"visible at {r['visible']:.1f} sd"
        )
