"""Halls, crowds, laws, and estimators for the study of anonymous counts.

A *crowd* is a set of independent walkers in a hall with a wall and a door. Counters
report how many are in each cell, never who. ``Hall`` holds the true motion, built with
:mod:`koopman_graph.density`, and draws counts from it. The functions below it estimate
the pace of the walkers from two or three counts, and predict what these estimates tend
to. All paces are relative to the true one, so that 1 is right.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from koopman_graph.density import (
    DensityAxis,
    DensityGrid,
    DensityModel,
    Diffusion,
    Drift,
)

HERE = Path(__file__).parent
WORKERS = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) // 2)))
SIDE, CELLS, DIFFUSIVITY = 10.0, 20, 0.25
CENTER = (7.5, 5.0)  # Where the crowd gathers in the halls with a dense center.
BESIDE = (7.5, 3.5)  # The zone next to it, from which extra people start.
PACES = torch.exp(
    torch.linspace(math.log(0.08), math.log(32), 260, dtype=torch.float64)
)
SHARES = (1.0, 0.97, 0.94, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5)
_DECAYS = torch.linspace(0, 1 - 1e-6, 4000, dtype=torch.float64)

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
warnings.simplefilter("ignore")


def peak(values: Tensor, paces: Tensor = PACES) -> float:
    """Pace at the maximum, refined by a parabola through the best value and its neighbors."""
    best = int(values.argmax())
    if best in (0, len(values) - 1):
        return paces[best].item()
    low, top, high = (values[best + k].item() for k in (-1, 0, 1))
    shift = 0.5 * (low - high) / (low - 2 * top + high)
    step = math.log(paces[1] / paces[0])
    return paces[best].item() * math.exp(shift * step)


def wall(x, y):
    """Whether a place is inside the wall; the door is between y = 4 and y = 6."""
    return (x >= 5) & (x < 5.5) & ~((y >= 4) & (y < 6))


def bernoulli(z: Tensor) -> Tensor:
    """Return z / (exp(z) - 1), the factor of the library's exponentially fitted rates."""
    small = z.abs() < 1e-9
    safe = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, 1 - z / 2, safe / torch.expm1(safe))


@dataclass(frozen=True)
class Hall:
    """A hall with a wall and a door, and the true motion in it.

    Attributes
    ----------
    pattern : str
        ``"center"``: the crowd gathers at one place; ``"narrow"``: a center of half the width;
        ``"waves"``: one gentle wave along each side; ``"ripples"``: five waves along each side.
    strength : float
        The steady density varies by about ``exp(strength)`` for a center and between
        ``exp(-2 * strength)`` and ``exp(2 * strength)`` for waves.
    lag : float
        Time between two counts.
    slow : float
        Pace left of the wall relative to the pace on the right.
    """

    pattern: str = "center"
    strength: float = 1.5
    lag: float = 1.0
    slow: float = 1.0
    grid: DensityGrid = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        axes = [DensityAxis(name, CELLS, 0, SIDE) for name in ("x", "y")]
        grid = DensityGrid(axes, blocked=lambda s: wall(s["x"], s["y"]))
        object.__setattr__(self, "grid", grid)

    def slope(self, x, y):
        """Gradient of the logarithm of the steady density."""
        if self.pattern in ("waves", "ripples"):
            q = 2 * math.pi / SIDE * (5 if self.pattern == "ripples" else 1)
            return tuple(-self.strength * q * _sin(q * v) for v in (x, y))
        sharp = 4 if self.pattern == "narrow" else 1
        square = (x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2
        bump = sharp * self.strength * _exp(-sharp * square / 2)
        return -(x - CENTER[0]) * bump, -(y - CENTER[1]) * bump

    @cached_property
    def free(self) -> Tensor:
        """Cells that are not in the wall."""
        return (
            ~self.grid.evaluate(lambda s: 1.0 * wall(s["x"], s["y"])).flatten().bool()
        )

    @cached_property
    def places(self) -> tuple[Tensor, Tensor]:
        """Coordinates of the free cells."""
        return tuple(
            self.grid.evaluate(lambda s, n=name: s[n]).flatten()[self.free]
            for name in ("x", "y")
        )

    def _dense(self, model: DensityModel) -> Tensor:
        rates = model.rate_matrix(self.grid)
        rates = rates if rates.layout == torch.strided else rates.to_dense()
        rates = rates[self.free][:, self.free]
        return rates if rates.sum(1).abs().max() < 1e-9 else rates.T

    @cached_property
    def spreading(self) -> Tensor:
        """Rates of people who only spread, at the true pace: the assumed motion."""
        return self._dense(
            DensityModel([Diffusion("x", DIFFUSIVITY), Diffusion("y", DIFFUSIVITY)])
        )

    @cached_property
    def rates(self) -> Tensor:
        """True rates: people spread and gather."""

        def pace(s):
            return torch.where(s["x"] < 5, self.slow, 1.0)

        terms = []
        for k, axis in enumerate(("x", "y")):
            terms.append(Diffusion(axis, DIFFUSIVITY, pace, kind="mixing"))
            terms.append(
                Drift(
                    axis,
                    DIFFUSIVITY,
                    lambda s, k=k: self.slope(s["x"], s["y"])[k] * pace(s),
                )
            )
        return self._dense(DensityModel(terms))

    @cached_property
    def move(self) -> Tensor:
        """Chance to be in each cell at the next count, for every cell."""
        chances = torch.matrix_exp(self.rates * self.lag).clamp_min(0)
        return chances / chances.sum(1, keepdim=True)

    @cached_property
    def steady(self) -> Tensor:
        """True steady density."""
        return steady_density(self.move)

    @cached_property
    def flat(self) -> tuple[Tensor, Tensor]:
        """Decay rates and Koopman modes of the assumed motion with a flat density."""
        return modes(
            torch.full((len(self.steady),), 1 / len(self.steady)), self.spreading
        )

    def start(self, extra: float, zone: tuple[float, float] | str = BESIDE) -> Tensor:
        """Steady crowd of which a share ``extra`` was moved into a zone.

        The density of the extra people is the steady density times a Gaussian around the
        zone. ``zone="left"`` puts them left of the wall instead, spread like the steady crowd.
        """
        if zone == "left":
            behind = self.steady * (self.places[0] < 5)
            return (1 - extra) * self.steady + extra * behind / behind.sum()
        x, y = self.places
        near = torch.exp(-((x - zone[0]) ** 2 + (y - zone[1]) ** 2) / 2) * self.steady
        return (1 - extra) * self.steady + extra * near / near.sum()

    def count(
        self,
        people: int,
        extra: float,
        rng: np.random.Generator,
        *,
        counts: int = 3,
        seen: Tensor | float = 1.0,
        zone: tuple[float, float] = BESIDE,
    ) -> Tensor:
        """Count one crowd several times; ``seen`` is the chance to notice somebody."""
        start = self.start(extra, zone).numpy()
        rows = self.move.numpy()
        rows = rows / rows.sum(1, keepdims=True)
        crowd = [rng.multinomial(people, start / start.sum())]
        for _ in range(counts - 1):
            crowd.append(rng.multinomial(crowd[-1], rows).sum(0))
        if isinstance(seen, Tensor) or seen < 1:
            chance = seen.numpy() if isinstance(seen, Tensor) else seen
            crowd = [rng.binomial(one, chance) for one in crowd]
        return torch.tensor(np.stack(crowd), dtype=torch.float64)


def _sin(v):
    return torch.sin(v) if isinstance(v, Tensor) else np.sin(v)


def _exp(v):
    return torch.exp(v) if isinstance(v, Tensor) else np.exp(v)


def steady_density(move: Tensor) -> Tensor:
    """Density that a transition matrix leaves unchanged."""
    density = torch.full((len(move),), 1 / len(move))
    power = torch.matrix_power(move, 64)
    for _ in range(80):
        density = density @ power
    return density / density.sum()


def modes(density: Tensor, spreading: Tensor) -> tuple[Tensor, Tensor]:
    """Decay rates and Koopman modes if everybody spreads alike and gathers as ``density``.

    The rates between cells are those of the library (exponential fitting). The columns
    ``u`` of the second result have mean zero and variance one under ``density``; the
    constant mode is left out.
    """
    log = density.log()
    links = spreading > 0
    rates = torch.where(links, spreading * bernoulli(log[:, None] - log[None]), 0.0)
    rates = rates - torch.diag(rates.sum(1))
    root = density.sqrt()
    symmetric = root[:, None] * rates / root[None]
    decay, vectors = torch.linalg.eigh(-(symmetric + symmetric.T) / 2)
    return decay[1:].clamp_min(0), vectors[:, 1:] / root[:, None]


# --- Two counts -------------------------------------------------------------------------


def fit_two(counts: Tensor, hall: Hall) -> float:
    """Library's likelihood for two counts and a flat steady density."""
    decay, basis = hall.flat
    share = basis.T @ (counts[0] / counts[0].sum())
    keep = torch.exp(-PACES[:, None] * decay * hall.lag)
    forecast = (1 + (keep * share) @ basis.T).clamp_min(1e-9)
    return peak(forecast.log() @ counts[1])


def fit_two_estimated(counts: Tensor, hall: Hall) -> float:
    """The same, with a steady density estimated from the two counts."""
    flat_basis = hall.flat[1]
    total = counts[:2].sum()
    share = flat_basis.T @ counts[:2].sum(0) / total
    keep = share.abs() * math.sqrt(counts[0].sum()) > 3
    density = (1 + flat_basis[:, keep] @ share[keep]).clamp_min(0.02)
    density = density / density.sum()
    decay, basis = modes(density, hall.spreading)
    share = basis.T @ (counts[0] / counts[0].sum())
    keep = torch.exp(-PACES[:, None] * decay * hall.lag)
    forecast = (1 + (keep * share) @ basis.T).clamp_min(1e-9)
    return peak(forecast.log() @ counts[1])


def fit_change(counts: Tensor, hall: Hall) -> float:
    """Size of the change of each mode between two counts, for a crowd in balance."""
    decay, basis = hall.flat
    keep = torch.exp(-PACES[:, None] * decay * hall.lag)
    change = (
        counts[1] / counts[1].sum().sqrt() - counts[0] / counts[0].sum().sqrt()
    ) @ basis
    spread = (1 - keep).clamp_min(1e-12)
    return peak((-0.5 * spread.log() - 0.25 * change**2 / spread).sum(1))


def limit_two(hall: Hall, people: float, move: Tensor | None = None) -> float:
    """What ``fit_two`` tends to for a steady crowd of a given size (the first law).

    ``move`` replaces the true motion between cells, for example by a measured one.
    """
    flow, noise = _two_parts(hall, move)
    return peak(people * flow + noise)


@lru_cache(maxsize=8)
def _two_parts(hall: Hall, move: Tensor | None) -> tuple[Tensor, Tensor]:
    """Mismatch per person, and the part that does not depend on their number."""
    decay, basis = hall.flat
    density = hall.steady
    true = density[:, None] * (hall.move if move is None else move)
    size = len(density)
    flow, noise = [], []
    for pace in PACES:
        chances = (1 + (basis * torch.exp(-pace * decay * hall.lag)) @ basis.T) / size
        forecast = density @ chances
        flow.append((density * forecast.log()).sum())
        both = (true * chances).sum(0) / forecast
        alone = density * (density[:, None] * chances**2).sum(0) / forecast**2
        noise.append((both - 0.5 * alone).sum())
    return torch.stack(flow), torch.stack(noise)


def critical_size(hall: Hall) -> tuple[float, float, float]:
    """Crowd size N* at which bias and noise are equal, and how visible the error is there.

    The second number is the excess of a chi-square test of the first count against the
    assumed flat density, in standard deviations of chance. The third number is the same
    for a test that is restricted to the eight slowest modes.
    """
    decay, basis = hall.flat
    amplitude = basis.T @ hall.steady
    x = decay * hall.lag
    keep = torch.exp(-x)
    noise = ((x * keep) ** 2 * (1 - keep**2)).sum().sqrt()
    size = (noise / (amplitude**2 * x * keep * (1 - keep)).sum()).item()
    slow = (amplitude[:8] ** 2).sum().item() / math.sqrt(2 * 8)
    return size, size * (amplitude**2).sum().item() / math.sqrt(2 * len(x)), size * slow


# --- Three counts -----------------------------------------------------------------------


def _likelihood(
    second: Tensor, size: Tensor, crowds: int, decay: Tensor, share: float, lag: float
):
    """Corrected log-likelihood of the contrasts at all paces, from second moments.

    ``size`` holds the mean square of every mode over the people counted at each time, which is
    1 in balance. It sets the noise of the contrast for any crowd, in balance or not.
    """
    keep = torch.exp(-PACES[:, None] * decay * lag)
    weights = torch.stack([keep, -(1 + keep), torch.ones_like(keep)], -1)
    square = torch.einsum("pmi,ijm,pmj->pm", weights, second, weights)
    first, middle, last = size
    again = keep * (1 + keep) * middle + keep**2 * first
    alone = last + (1 + keep) ** 2 * middle + keep**2 * first
    variance = (alone - 2 * share * again).clamp_min(1e-12)
    term = (
        keep * first
        + (1 + keep) * middle
        - share * (keep * middle + (keep + keep**2) * first)
    )
    term = term / variance
    steps = 0.5 * (term[1:] + term[:-1]) * (keep[1:] - keep[:-1])
    correction = torch.cat([torch.zeros(1, len(decay)), steps.cumsum(0)])
    values = (
        crowds * (correction - 0.5 * variance.log()) - 0.5 * square / variance
    ).sum(1)
    best = values.argmax()
    lean = -again[best] / variance[best] * (square[best] / variance[best] - crowds)
    return best, values, lean.sum().item()


def _with_share(
    second: Tensor, size: Tensor, crowds: int, decay: Tensor, lag: float, free: bool
):
    """Pace and share recounted: the size of the contrasts decides about the share."""
    for share in SHARES if free else (1.0,):
        _, values, lean = _likelihood(second, size, crowds, decay, share, lag)
        if lean >= 0:
            break
    return peak(values), share


@dataclass(frozen=True)
class Joint:
    """Result of :func:`fit_joint`."""

    pace: float
    share: float
    steady: Tensor


def moments(counts: Tensor, basis: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Amplitudes ``(crowds, 3, modes)``, their summed products, and the size of the modes."""
    total = counts.sum(2, keepdim=True)
    amplitudes = (counts / total.sqrt()) @ basis
    second = torch.einsum("cim,cjm->ijm", amplitudes, amplitudes)
    return amplitudes, second, (counts / total).mean(0) @ basis**2


def fit_three(counts: Tensor, hall: Hall, *, free_share: bool = False) -> float:
    """Contrast of three counts with a flat steady density. ``counts``: (crowds, 3, cells)."""
    counts = counts if counts.ndim == 3 else counts[None]
    decay, basis = hall.flat
    _, second, size = moments(counts, basis)
    return _with_share(second, size, len(counts), decay, hall.lag, free_share)[0]


def fit_joint(
    counts: Tensor, hall: Hall, *, free_share: bool = True, smooth: int = 60
) -> Joint:
    """Find pace, steady density, and share recounted together from three counts.

    A model with a steady density makes two forecast errors, one for the second and one for
    the third count. Their difference does not see the steady density, so it gives the pace
    (and the share recounted). Their sum is zero on average only if the steady density is
    right, so it gives the steady density: the ``smooth`` slowest modes of its logarithm are
    moved toward the static part of the errors, in modes where that part exceeds its
    standard error. A step is taken only if the likelihood of the sum rises. There are two
    starts, the mean of the counts and a flat density.
    """
    counts = counts if counts.ndim == 3 else counts[None]
    crowds, _, size = counts.shape
    people = counts[:, 0].sum(1).mean().item()
    flat_basis = hall.flat[1]
    slow = flat_basis[:, :smooth]

    def solve(log: Tensor):
        density = (log - log.max()).exp().clamp_min(1e-4)
        density = density / density.sum()
        decay, basis = modes(density, hall.spreading)
        a, second, spread = moments(counts, basis)
        first, middle, last = spread
        pace, share = _with_share(second, spread, crowds, decay, hall.lag, free_share)
        keep = torch.exp(-pace * decay * hall.lag)
        gap = (1 - keep).clamp_min(1e-9)
        total = a[:, 2] + (1 - keep) * a[:, 1] - keep * a[:, 0]
        again = keep * (1 - keep) * middle - keep**2 * first
        variance = last + (1 - keep) ** 2 * middle + keep**2 * first + 2 * share * again
        variance = variance.clamp_min(1e-12)
        value = -0.5 * crowds * (variance.log().sum() + density.log().sum())
        value = (value - 0.5 * (total**2 / variance).sum()).item()
        static = total.mean(0) / (2 * gap)
        noise = variance.sqrt() / (2 * gap * math.sqrt(crowds))
        step = basis @ torch.where(static.abs() > noise, static, 0.0)
        step = (step / math.sqrt(people)).clamp(-0.9, 3)
        return value, pace, share, density, slow @ (slow.T @ step) / size

    mean = (counts / counts.sum(2, keepdim=True)).mean((0, 1))
    part = flat_basis.T @ (mean - 1 / size)
    clear = part.abs() * math.sqrt(crowds * people) > 3
    mean = (1 + flat_basis[:, clear] @ part[clear]).clamp_min(0.02).log()
    best = None
    for log in (slow @ (slow.T @ mean) / size, torch.zeros(size)):
        now = solve(log)
        for _ in range(25):
            for part in (1.0, 0.5, 0.2, 0.07, 0.02):
                trial = solve(log + part * now[4])
                if trial[0] > now[0] + 0.5:
                    break
            else:
                break
            log, now = log + part * now[4], trial
        if best is None or now[0] > best[0]:
            best = now
    return Joint(pace=best[1], share=best[2], steady=best[3])


@lru_cache(maxsize=16)
def _products(hall: Hall) -> list[Tensor]:
    """Products of every mode with its expected value 0, 1, and 2 counts later."""
    basis = hall.flat[1]
    later = [basis, hall.move @ basis]
    later.append(hall.move @ later[1])
    return [basis * one for one in later]


def limit_three(
    hall: Hall, people: float, extra: float, zone: tuple[float, float] = BESIDE
) -> float:
    """What ``fit_three`` tends to for one crowd of a given size (the second law)."""
    decay, basis = hall.flat
    products, density = _products(hall), [hall.start(extra, zone)]
    for _ in range(2):
        density.append(density[-1] @ hall.move)
    means = [one @ basis for one in density]
    second = torch.zeros(3, 3, len(decay))
    for i in range(3):
        for j in range(i, 3):
            pair = density[i] @ products[j - i]
            second[i, j] = second[j, i] = pair + (people - 1) * means[i] * means[j]
    size = torch.stack([one @ basis**2 for one in density])
    return peak(_likelihood(second, size, 1, decay, 1.0, hall.lag)[1])


def fit_attraction(
    counts: Tensor, hall: Hall, *, use: int = 3, smooth: int = 60
) -> float:
    """Usual likelihood with a free steady density: the obvious alternative.

    Each count is multinomial given the one before. The pace and ``smooth`` coefficients
    of the logarithm of the steady density are found by damped Gauss-Newton steps.
    """
    size, lag = counts.shape[1], hall.lag
    slow = hall.flat[1][:, :smooth]
    links = hall.spreading > 0

    def solve(log: Tensor, pace: float, slopes: bool):
        density = (log - log.max()).exp()
        density = density / density.sum()
        decay, basis = modes(density, hall.spreading)
        decay = torch.cat([torch.zeros(1), decay])
        right = torch.cat([torch.ones(size, 1), basis], 1)
        left = (right * density[:, None]).T
        keep = torch.exp(-pace * lag * decay)
        amplitudes = [counts[k] @ right for k in range(use - 1)]
        forecasts = [((a * keep) @ left).clamp_min(1e-9) for a in amplitudes]
        value = sum(
            (counts[k + 1] * forecasts[k].log()).sum() - forecasts[k].sum()
            for k in range(use - 1)
        ).item()
        if not slopes:
            return value
        z = log[:, None] - log[None]
        small = z.abs() < 1e-4
        safe = torch.where(small, torch.ones_like(z), z)
        grown = torch.expm1(safe)
        slope = (grown - safe * (grown + 1)) / grown**2
        slope = torch.where(small, z / 6 - 0.5, slope)
        rise = torch.where(links, hall.spreading * slope, 0.0)
        change = rise[None] * (slow.T[:, :, None] - slow.T[:, None, :])
        change = change - torch.diag_embed(change.sum(2))
        inner = left @ change @ right
        gap = decay[:, None] - decay[None]
        level = gap.abs() < 1e-9
        blend = -(keep[:, None] - keep[None]) / torch.where(level, 1.0, gap)
        blend = torch.where(level, pace * lag * keep[:, None].expand_as(gap), blend)
        tables = []
        for a in amplitudes:
            shape = torch.einsum("a,ab,mab->mb", a, blend, inner) @ left
            speed = (-a * decay * pace * lag * keep) @ left
            tables.append(torch.cat([speed[None], shape]))
        return value, forecasts, tables

    mean = counts[:use].sum(0) / counts[:use].sum()
    basis = hall.flat[1]
    part = basis.T @ (mean - 1 / size)
    clear = part.abs() * math.sqrt(counts[0].sum() * use) > 3
    start = (1 + basis[:, clear] @ part[clear]).clamp_min(0.05).log()
    best = (-math.inf, math.nan)
    for first in (0.3, 3.0):
        weights = torch.cat([torch.tensor([math.log(first)]), slow.T @ start / size])
        damping = 1e-3
        for _ in range(40):
            value, forecasts, tables = solve(
                slow @ weights[1:], math.exp(weights[0]), True
            )
            matrix = sum(t @ (t / f).T for t, f in zip(tables, forecasts, strict=True))
            pull = sum(
                t @ ((counts[k + 1] - f) / f)
                for k, (t, f) in enumerate(zip(tables, forecasts, strict=True))
            )
            for _ in range(8):
                ridge = damping * torch.diag(matrix.diagonal()) + 1e-6 * torch.eye(
                    len(pull)
                )
                step = torch.linalg.solve(matrix + ridge, pull)
                step = step / max(1.0, step.abs().max().item())
                trial = weights + step
                trial[0] = trial[0].clamp(math.log(PACES[0]), math.log(PACES[-1]))
                gain = solve(slow @ trial[1:], math.exp(trial[0]), False) - value
                if gain > 0:
                    break
                damping *= 6
            else:
                break
            weights, damping = trial, max(damping / 5, 1e-9)
            if gain < 1e-4:
                break
        best = max(
            best, (solve(slow @ weights[1:], math.exp(weights[0]), False), weights[0])
        )
    return math.exp(best[1])


# --- Walkers in continuous space --------------------------------------------------------


def walkers(
    hall: Hall, people: int, rng: np.random.Generator, *, counts: int, extra=0.0
):
    """Positions ``(counts, people, 2)`` of walkers who are simulated without any cells."""

    def draw(size: int, zone: bool) -> np.ndarray:
        kept, missing = [], size
        while missing > 0:
            place = SIDE * rng.random((6 * missing + 100, 2))
            x, y = place.T
            if hall.pattern == "waves":
                q = 2 * math.pi / SIDE
                log = hall.strength * (np.cos(q * x) + np.cos(q * y) - 2)
            else:
                near = (x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2
                log = hall.strength * (np.exp(-near / 2) - 1)
            if zone:
                log = log - ((x - BESIDE[0]) ** 2 + (y - BESIDE[1]) ** 2) / 2
            place = place[(rng.random(len(place)) < np.exp(log)) & ~wall(x, y)][
                :missing
            ]
            kept.append(place)
            missing -= len(place)
        return np.concatenate([np.empty((0, 2)), *kept])

    moved = round(extra * people)
    place = np.concatenate([draw(people - moved, False), draw(moved, True)])
    steps = max(20, round(40 * hall.lag))
    dt, path = hall.lag / steps, [place]
    for _ in range(counts - 1):
        for _ in range(steps):
            drift = np.stack(hall.slope(*place.T), 1)
            ahead = place + DIFFUSIVITY * drift * dt
            ahead = ahead + math.sqrt(2 * DIFFUSIVITY * dt) * rng.standard_normal(
                place.shape
            )
            ahead = np.abs(ahead)
            ahead = np.where(ahead > SIDE, 2 * SIDE - ahead, ahead)
            place = np.where(wall(*ahead.T)[:, None], place, ahead)
        path.append(place)
    return np.stack(path)


def cells_of(place: np.ndarray) -> np.ndarray:
    """Number of the grid cell of every position."""
    index = np.minimum((place / SIDE * CELLS).astype(int), CELLS - 1)
    return index[..., 0] * CELLS + index[..., 1]


# --- Running and recording --------------------------------------------------------------


def run(function: Callable[..., dict], tasks: Iterable[dict], name: str) -> list[dict]:
    """Call ``function(**task)`` for all tasks in parallel and save the records."""
    tasks = list(tasks)
    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(function, **task) for task in tasks]
        records = [
            task | one.result() for task, one in zip(tasks, futures, strict=True)
        ]
    (HERE / name).write_text(json.dumps(records, indent=0) + "\n")
    print(f"{len(records)} records in {name}")
    return records


def summary(values: Iterable[float]) -> str:
    """Median, mean, and scatter of repeated fits."""
    values = np.array(list(values), dtype=float)
    return f"{np.median(values):.3f} (mean {values.mean():.3f} +- {values.std(ddof=1):.3f})"
