"""Can the joint fit report an honest error? Simulate the later counts from the fitted model and fit again."""

from __future__ import annotations

from functools import lru_cache

import common as c
import numpy as np
import torch

REPEATS = 24


@lru_cache(maxsize=16)
def hall(strength: float, lag: float) -> c.Hall:
    """Hall with a dense center."""
    return c.Hall("center", strength, lag)


def bootstrap(
    strength: float, lag: float, extra: float, people: int, seen: float, seed: int
) -> dict:
    """Error of the logarithm of the pace, from the first count and the fitted model.

    If the fitted share recounted is below 1, people who were overlooked at the first count
    are added, spread like the others, and the later counts overlook people at random.
    """
    room, rng = hall(strength, lag), np.random.default_rng([10, seed, people])
    counts = room.count(people, extra, rng, seen=seen)
    joint = c.fit_joint(counts, room)
    decay, basis = c.modes(joint.steady, room.spreading)
    keep = torch.exp(-joint.pace * decay * lag)
    rows = ((1 + (basis * keep) @ basis.T) * joint.steady).clamp_min(0).numpy()
    rows = rows / rows.sum(1, keepdims=True)
    first, again = counts[0].numpy().astype(int), []
    for _ in range(REPEATS):
        crowd, everybody = [first], first
        if joint.share < 1:
            missed = round(first.sum() * (1 / joint.share - 1))
            everybody = first + rng.multinomial(missed, first / first.sum())
        for _ in range(2):
            everybody = rng.multinomial(everybody, rows).sum(0)
            crowd.append(rng.binomial(everybody, joint.share))
        crowd = torch.tensor(np.stack(crowd), dtype=torch.float64)
        again.append(np.log(c.fit_joint(crowd, room).pace))
    return {"pace": joint.pace, "error": float(np.std(again, ddof=1))}


if __name__ == "__main__":
    tasks = [
        dict(strength=s, lag=lag, extra=e, people=n, seen=p, seed=k)
        for s, lag, e, n, p in (
            (1.5, 1.0, 0.1, 100_000, 1.0),
            (3.0, 6.0, 0.1, 100_000, 1.0),
            (3.0, 1.0, 0.3, 100_000, 1.0),
            (1.5, 1.0, 0.0, 100_000, 1.0),
            (3.0, 6.0, 0.1, 3_000_000, 1.0),
            (1.5, 1.0, 0.1, 100_000, 0.9),
            (1.5, 1.0, 0.1, 100_000, 0.7),
        )
        for k in range(40)
    ]
    records = c.run(bootstrap, tasks, "results_errors.json")
    groups: dict[tuple, list] = {}
    for r in records:
        key = (r["strength"], r["lag"], r["extra"], r["people"], r["seen"])
        groups.setdefault(key, []).append(r)
    for key, rows in groups.items():
        off = np.array([np.log(r["pace"]) for r in rows])
        error = np.array([r["error"] for r in rows])
        print(
            f"{key}: scatter of log pace {off.std(ddof=1):.3f}, reported error "
            f"{np.median(error):.3f}, truth within two errors for {np.mean(abs(off) < 2 * error):.0%}"
        )
