"""Where does the joint fit struggle? Balance, imperfect counters, a wrong rule, smoothness, and cells."""

from __future__ import annotations

import json
import math
import sys
from functools import lru_cache

import common as c
import numpy as np
import torch
from scipy.optimize import minimize


@lru_cache(maxsize=16)
def hall(strength: float, lag: float, slow: float = 1.0) -> c.Hall:
    """Hall with a dense center."""
    return c.Hall("center", strength, lag, slow)


def result(counts: torch.Tensor, room: c.Hall, **options) -> dict:
    """Three estimators of the pace."""
    joint = c.fit_joint(counts, room, **options)
    return {
        "three_flat": c.fit_three(counts, room),
        "joint_no_share": c.fit_joint(counts, room, free_share=False, **options).pace,
        "joint": joint.pace,
        "share": joint.share,
        "steady_error": 0.5 * (joint.steady - room.steady).abs().sum().item(),
    }


def balance(
    kind: str, strength: float, lag: float, crowds: int, people: int, seed: int
) -> dict:
    """Several crowds in perfect balance, fitted together."""
    room, rng = hall(strength, lag), np.random.default_rng([1, seed, crowds, people])
    return result(
        torch.stack([room.count(people, 0.0, rng) for _ in range(crowds)]), room
    )


def counters(kind: str, flaw: str, people: int, seed: int) -> dict:
    """Counters that overlook people everywhere or in one quarter of the hall."""
    room, rng = hall(1.5, 1.0), np.random.default_rng([2, seed, people])
    x, y = room.places
    seen = {
        "none": 1.0,
        "10% missed": 0.9,
        "30% missed": 0.7,
        "half missed in a quarter": torch.where((x < 5) & (y < 5), 0.5, 1.0),
    }[flaw]
    return result(room.count(people, 0.1, rng, seen=seen), room)


def rule(kind: str, slow: float, people: int, seed: int) -> dict:
    """People are slower left of the wall, which the fit does not know."""
    room, rng = hall(1.5, 3.0, slow), np.random.default_rng([3, seed, people])
    return result(room.count(people, 0.1, rng), room)


def smoothness(kind: str, smooth: int, people: int, seed: int) -> dict:
    """Number of modes for the steady density."""
    room, rng = hall(3.0, 6.0), np.random.default_rng([4, seed, people])
    return result(room.count(people, 0.1, rng), room, smooth=smooth)


def continuous(
    kind: str, strength: float, lag: float, extra: float, people: int, seed: int
) -> dict:
    """Walkers without cells, counted on the grid."""
    room, rng = hall(strength, lag), np.random.default_rng([5, seed, people])
    cells = c.cells_of(c.walkers(room, people, rng, counts=3, extra=extra))
    keep = room.free.numpy()
    counts = np.stack([np.bincount(one, minlength=c.CELLS**2)[keep] for one in cells])
    return result(torch.tensor(counts, dtype=torch.float64), room)


def door(
    kind: str, strength: float, lag: float, extra: float, people: int, seed: int
) -> dict:
    """A large part of the crowd starts left of the wall, as if a door had been opened."""
    room, rng = hall(strength, lag), np.random.default_rng([9, seed, people])
    counts = room.count(people, extra, rng, zone="left")
    flat = 0.5 * (room.steady - 1 / len(room.steady)).abs().sum().item()
    return result(counts, room) | {"flat_error": flat}


def turnover(
    kind: str, strength: float, lag: float, replaced: float, people: int, seed: int
) -> dict:
    """In every interval, a share of the people leaves and others enter instead.

    Those who enter are spread like the steady crowd. No counter overlooks anybody.
    """
    room, rng = hall(strength, lag), np.random.default_rng([11, seed, people])
    start, steady = room.start(0.1).numpy(), room.steady.numpy()
    rows = room.move.numpy() / room.move.numpy().sum(1, keepdims=True)
    crowd = [rng.multinomial(people, start / start.sum())]
    for _ in range(2):
        stay = rng.binomial(crowd[-1], 1 - replaced)
        moved = rng.multinomial(stay, rows).sum(0)
        crowd.append(
            moved + rng.multinomial(people - stay.sum(), steady / steady.sum())
        )
    return result(torch.tensor(np.stack(crowd), dtype=torch.float64), room)


def fine(
    kind: str,
    pattern: str,
    strength: float,
    lag: float,
    smooth: int,
    people: int,
    seed: int,
) -> dict:
    """Steady densities with structure that 60 modes describe poorly or not at all."""
    room = c.Hall(pattern, strength, lag)
    rng = np.random.default_rng([13, seed, people])
    counts = room.count(people, 0.1, rng)
    return result(counts, room, smooth=smooth) | {
        "flat_error": 0.5 * (room.steady - 1 / len(room.steady)).abs().sum().item()
    }


class Movement(torch.autograd.Function):
    """Matrix exponential of rates in detailed balance, by their eigenvalues.

    The derivative of the exponential in the basis of the eigenvectors is known (Daleckii
    and Krein), so that both are obtained from one decomposition of a symmetric matrix.
    """

    @staticmethod
    def forward(ctx, rates: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
        """``root`` is the square root of the steady density."""
        even = root[:, None] * rates / root
        values, basis = torch.linalg.eigh((even + even.T) / 2)
        ctx.save_for_backward(values, basis, root)
        return (basis / root[:, None] * values.exp()) @ (basis.T * root)

    @staticmethod
    def backward(ctx, slope: torch.Tensor) -> tuple[torch.Tensor, None]:
        values, basis, root = ctx.saved_tensors
        gap = values[:, None] - values
        close = gap.abs() < 1e-9
        ratio = (values[:, None].exp() - values.exp()) / torch.where(close, 1.0, gap)
        ratio = torch.where(close, values.exp(), ratio)
        left, right = basis / root[:, None], basis * root[:, None]
        return right @ (ratio * (left.T @ slope @ right)) @ left.T, None


def gaussian(
    kind: str,
    strength: float,
    lag: float,
    extra: float,
    people: int,
    smooth: int,
    seed: int,
) -> dict:
    """One Gaussian likelihood for pace and steady density, with the exact covariances.

    Each count is Gaussian given the one before. The variables are the pace and the
    ``smooth`` slowest modes of the logarithm of the steady density, the same as in the
    joint fit, and everybody is recounted in both. The likelihood can have two maxima. It is
    climbed from the joint fit with its pace and with a pace 7 times lower, and the higher
    maximum is used.
    """
    room, rng = hall(strength, lag), np.random.default_rng([12, seed, people])
    counts = room.count(people, extra, rng)
    joint = c.fit_joint(counts, room, free_share=False, smooth=smooth)
    size = counts.shape[1]
    slow, links = room.flat[1][:, :smooth], room.spreading > 0
    scaled = counts / people

    def density(weights: torch.Tensor) -> torch.Tensor:
        return torch.softmax(slow @ weights[1:], 0)

    def climb(weights: np.ndarray) -> tuple[float, np.ndarray]:
        weights = torch.tensor(weights, requires_grad=True)
        log = density(weights).log()
        rates = torch.where(
            links, room.spreading * c.bernoulli(log[:, None] - log[None]), 0.0
        )
        rates = rates - torch.diag(rates.sum(1))
        root = (0.5 * log).exp().detach()
        move = Movement.apply(rates * weights[0].exp() * lag, root)
        value = 0.0
        for k in (0, 1):
            forecast = scaled[k] @ move
            spread = torch.diag(forecast) - move.T @ (scaled[k][:, None] * move)
            # The total is fixed: a constant makes the covariance invertible.
            root, failed = torch.linalg.cholesky_ex(spread * size + 1 / size)
            if (
                failed or not root.isfinite().all()
            ):  # A step that went too far: the search turns back.
                return 1e12, np.zeros(len(weights))
            miss = (scaled[k + 1] - forecast) * math.sqrt(size * people)
            solved = torch.linalg.solve_triangular(root, miss[:, None], upper=False)
            value = value + 0.5 * (solved**2).sum() + root.diagonal().log().sum()
        value.backward()
        return value.item(), weights.grad.numpy().copy()

    log = joint.steady.log()
    first = np.append(
        math.log(joint.pace), (slow.T @ (log - log.mean()) / size).numpy()
    )
    climbs = [
        minimize(
            climb,
            first + np.append(shift, np.zeros(smooth)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1000, "maxcor": 30, "ftol": 1e-13, "gtol": 1e-6},
        )
        for shift in (0.0, -2.0)
    ]
    best = min(climbs, key=lambda one: one.fun)
    steady = density(torch.tensor(best.x))
    return {
        "joint": joint.pace,
        "steady_error": 0.5 * (joint.steady - room.steady).abs().sum().item(),
        "gaussian": math.exp(best.x[0]),
        "gaussian_near": math.exp(climbs[0].x[0]),
        "gaussian_error": 0.5 * (steady - room.steady).abs().sum().item(),
    }


KINDS = {
    "turnover": turnover,
    "gaussian": gaussian,
    "fine": fine,
    "door": door,
    "balance": balance,
    "counters": counters,
    "rule": rule,
    "smoothness": smoothness,
    "continuous": continuous,
}


def one(kind: str, **task) -> dict:
    """Run a task of any kind."""
    return KINDS[kind](kind, **task)


if __name__ == "__main__":
    tasks = [
        dict(kind="balance", strength=s, lag=lag, crowds=m, people=10_000, seed=k)
        for m, repeats in ((64, 24), (16, 48), (4, 100), (1, 200))
        for s in (1.5, 3.0)
        for lag in (1.0, 6.0)
        for k in range(repeats)
    ]
    tasks += [
        dict(kind="counters", flaw=f, people=n, seed=k)
        for f in ("none", "10% missed", "30% missed", "half missed in a quarter")
        for n in (10_000, 100_000, 3_000_000)
        for k in range(16)
    ]
    tasks += [
        dict(kind="rule", slow=0.5, people=n, seed=k)
        for n in (10_000, 100_000, 3_000_000)
        for k in range(16)
    ]
    tasks += [
        dict(kind="smoothness", smooth=m, people=n, seed=k)
        for m in (10, 20, 40, 60, 120)
        for n in (10_000, 3_000_000)
        for k in range(16)
    ]
    tasks += [
        dict(kind="continuous", strength=s, lag=lag, extra=e, people=300_000, seed=k)
        for s, lag, e in (
            (0.0, 1.0, 0.3),
            (1.5, 1.0, 0.3),
            (1.5, 3.0, 0.3),
            (3.0, 1.0, 0.3),
            (3.0, 3.0, 0.3),
        )
        for k in range(12)
    ]
    tasks += [
        dict(kind="door", strength=s, lag=lag, extra=e, people=n, seed=k)
        for s in (1.5, 3.0)
        for lag in (1.0, 6.0)
        for e in (0.1, 0.5, 1.0)
        for n in (100_000, 3_000_000)
        for k in range(16)
    ]
    tasks += [
        dict(kind="turnover", strength=s, lag=lag, replaced=p, people=n, seed=k)
        for s, lag in ((1.5, 1.0), (3.0, 6.0))
        for p in (0.0, 0.02, 0.05, 0.1)
        for n in (100_000, 3_000_000)
        for k in range(16)
    ]
    tasks += [
        dict(kind="gaussian", strength=s, lag=lag, extra=e, people=n, smooth=m, seed=k)
        for s, lag, e, n in (
            (1.5, 1.0, 0.1, 100_000),
            (1.5, 1.0, 0.1, 3_000_000),
            (3.0, 6.0, 0.1, 100_000),
            (3.0, 6.0, 0.1, 3_000_000),
            (1.5, 1.0, 0.0, 100_000),
            (1.5, 1.0, 0.0, 3_000_000),
            (0.0, 1.0, 0.0, 100_000),
            (0.0, 1.0, 0.1, 3_000_000),
            (3.0, 1.0, 0.1, 3_000_000),
            (1.5, 6.0, 0.0, 100_000),
            (1.5, 6.0, 0.0, 3_000_000),
            (0.0, 6.0, 0.0, 100_000),
        )
        for m in (60, 120)
        for k in range(24)
    ]
    tasks += [
        dict(
            kind="fine",
            pattern=p,
            strength=s,
            lag=lag,
            smooth=m,
            people=3_000_000,
            seed=k,
        )
        for p, s in (
            ("narrow", 1.5),
            ("narrow", 3.0),
            ("ripples", 0.3),
            ("ripples", 0.6),
        )
        for lag in (1.0, 6.0)
        for m in (60, 120)
        for k in range(16)
    ]
    # Kinds can be selected by name, in which case the records of the others are kept.
    if sys.argv[1:]:
        file = c.HERE / "results_limits.json"
        kept = [
            r for r in json.loads(file.read_text()) if r["kind"] not in sys.argv[1:]
        ]
        tasks = [t for t in tasks if t["kind"] in sys.argv[1:]]
    records = c.run(one, tasks, "results_limits.json")
    if sys.argv[1:]:
        file.write_text(json.dumps(kept + records, indent=0) + "\n")
    groups = {}
    results = {
        "three_flat",
        "joint_no_share",
        "joint",
        "share",
        "steady_error",
        "flat_error",
        "gaussian",
        "gaussian_near",
        "gaussian_error",
    }
    for r in records:
        key = tuple(v for k, v in r.items() if k != "seed" and k not in results)
        groups.setdefault(key, []).append(r)
    for key, rows in groups.items():
        names = [k for k in rows[0] if k in results]
        print(key, " | ".join(f"{n} {c.summary(r[n] for r in rows)}" for n in names))
