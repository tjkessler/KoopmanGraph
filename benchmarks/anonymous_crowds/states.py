"""Taxis that drive or stand: hidden states, and predictions from tracks for anonymous fits.

``counts``: how many counts does one crowd need if a state is hidden? Every fit uses the
right rule but assumes a flat steady density. ``tracks``: the tracks of one half of the
days predict what a fit to the anonymous counts of the other half must return, although
the fitted rule is wrong (it knows no standing taxis).
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache

import common as c
import numpy as np
import torch
from torch import Tensor

from koopman_graph.density import (
    DensityAxis,
    DensityGrid,
    DensityModel,
    Diffusion,
    Drift,
    Switch,
)

DRIVE, STOP, GO = 0.5, 0.5, 0.5
HOURS = 12


@lru_cache(maxsize=4)
class City:
    """Hall with taxis in two states; the driving ones gather in the center."""

    def __init__(self, strength: float) -> None:
        self.room = c.Hall("center", strength, 1.0)
        axes = [
            *self.room.grid.axes,
            DensityAxis.categories("status", ["drive", "stand"]),
        ]
        grid = DensityGrid(axes, blocked=lambda s: c.wall(s["x"], s["y"]))
        terms = [
            Switch("status", "drive", "stand", STOP),
            Switch("status", "stand", "drive", GO),
        ]
        for k, axis in enumerate(("x", "y")):
            terms.append(Diffusion(axis, DRIVE, lambda s: s.where(status="drive")))
            terms.append(
                Drift(
                    axis,
                    DRIVE,
                    lambda s, k=k: (
                        self.room.slope(s["x"], s["y"])[k] * s.where(status="drive")
                    ),
                )
            )
        free = ~grid.evaluate(lambda s: 1.0 * c.wall(s["x"], s["y"])).flatten().bool()
        rates = DensityModel(terms).rate_matrix(grid)
        rates = rates if rates.layout == torch.strided else rates.to_dense()
        rates = rates[free][:, free]
        rates = rates if rates.sum(1).abs().max() < 1e-9 else rates.T
        move = torch.matrix_exp(rates).clamp_min(0)
        self.move = move / move.sum(1, keepdim=True)
        self.steady = c.steady_density(self.move)
        self.driving = grid.evaluate(lambda s: s.where(status="drive")).flatten()[free]
        self.x, self.y = (
            grid.evaluate(lambda s, n=n: s[n]).flatten()[free] for n in ("x", "y")
        )
        self.decay, self.basis = self.room.flat
        self.decay = self.decay * DRIVE / c.DIFFUSIVITY  # Rates of a driving taxi.

    def start(
        self, extra: float, zone: tuple[float, float], share: float = 0.5
    ) -> np.ndarray:
        """Steady crowd with a share of driving taxis, and extra driving taxis in a zone."""
        near = torch.exp(-((self.x - zone[0]) ** 2 + (self.y - zone[1]) ** 2) / 2)
        near = near * self.driving * self.steady
        mix = self.driving * share / 0.5 + (1 - self.driving) * (1 - share) / 0.5
        start = ((1 - extra) * self.steady * mix + extra * near / near.sum()).numpy()
        return start / start.sum()

    def count_cells(
        self, start: np.ndarray, people: int, rng, counts: int, wait: int = 0
    ) -> Tensor:
        """Counts that do not show the state."""
        rows = self.move.numpy()
        rows = rows / rows.sum(1, keepdims=True)
        crowd = [rng.multinomial(people, start)]
        for _ in range(wait + counts - 1):
            crowd.append(rng.multinomial(crowd[-1], rows).sum(0))
        seen = np.stack(crowd[wait:]).reshape(counts, -1, 2).sum(2)
        return torch.tensor(seen, dtype=torch.float64)

    def count(
        self, start: np.ndarray, people: int, rng, counts: int, wait: int = 0
    ) -> Tensor:
        """Amplitudes of such counts."""
        seen = self.count_cells(start, people, rng, counts, wait)
        return seen @ self.basis / math.sqrt(people)

    @lru_cache(maxsize=2)  # noqa: B019
    def tables(self) -> dict:
        """Contrasts, their variances, and unbiasing terms for all paces of the right rule."""
        paces = torch.exp(torch.linspace(math.log(0.08), math.log(12), 240))
        rule = torch.zeros(len(paces), len(self.decay), 2, 2)
        rule[..., 0, 0], rule[..., 0, 1] = -self.decay - STOP, STOP
        rule[..., 1, 0], rule[..., 1, 1] = GO, -GO
        step = torch.matrix_exp(rule * paces[:, None, None, None])
        state, lagged = torch.tensor([GO, STOP]) / (GO + STOP), []
        row = state.expand(len(paces), len(self.decay), 2)[..., None, :]
        for _ in range(4):
            lagged.append(row.sum((-1, -2)))
            row = row @ step
        lagged = torch.stack(lagged, -1)
        trace = step.diagonal(dim1=-2, dim2=-1).sum(-1)
        det = torch.linalg.det(step)
        ones = torch.ones_like(det)
        weights = {
            # Removes a static pattern, and a departure whose states are balanced.
            "three": torch.stack(
                [
                    lagged[..., 1] - lagged[..., 2],
                    lagged[..., 2] - 1,
                    1 - lagged[..., 1],
                ],
                -1,
            ),
            # (z - 1) det(z - E): removes a static pattern and any departure.
            "four": torch.stack([-det, trace + det, -(1 + trace), ones], -1),
        }
        tables = {"paces": paces, "lagged": lagged}
        for name, w in weights.items():
            n = w.shape[-1]
            table = lagged[..., (torch.arange(n)[:, None] - torch.arange(n)).abs()]
            variance = torch.einsum("pmi,pmij,pmj->pm", w, table, w)
            slope = torch.stack(
                [
                    torch.gradient(w[..., j], spacing=(paces,), dim=0)[0]
                    for j in range(n)
                ],
                -1,
            )
            term = torch.einsum("pmi,pmij,pmj->pm", w, table, slope) / variance
            term = torch.cat(
                [
                    torch.zeros(1, len(self.decay)),
                    torch.cumulative_trapezoid(term, paces, dim=0),
                ]
            )
            tables[name] = (w, variance, term)
        return tables


def fit_counts(
    extra: float, share: float, wait: int, people: int, crowds: int, seed: int
) -> dict:
    """Pace of the right rule from two, three, and four counts."""
    city, rng = City(1.5), np.random.default_rng([seed, people, crowds, wait])
    tables, start = city.tables(), city.start(extra, c.BESIDE, share)
    total = {"two": 0.0, "three": 0.0, "four": 0.0}
    for _ in range(crowds):
        a = city.count(start, people, rng, 4, wait)
        total["two"] = total["two"] - 0.5 * (
            (a[1] - tables["lagged"][..., 1] * a[0]) ** 2
        ).sum(1)
        for name in ("three", "four"):
            w, variance, term = tables[name]
            square = torch.einsum("pmi,im->pm", w, a[: w.shape[-1]]) ** 2
            total[name] = total[name] + (
                term - 0.5 * variance.log() - 0.5 * square / variance
            ).sum(1)
    return {name: c.peak(value, tables["paces"]) for name, value in total.items()}


def rehearse(
    extra: float, people: int, days: int, seed: int, walks: int = 6000
) -> dict:
    """Predict from tracks, then count. The extra zone moves with the hour of the day."""
    city, rng = City(1.5), np.random.default_rng([7, seed, round(100 * extra)])
    starts = []
    for hour in range(HOURS):
        angle = 2 * math.pi * hour / HOURS
        starts.append(
            city.start(extra, (5 + 3 * math.cos(angle), 5 + 3 * math.sin(angle)))
        )
    rows = city.move.numpy()
    ladder = np.cumsum(rows / rows.sum(1, keepdims=True), 1)
    second, mean, square, steps = [], [], [], []
    for start in starts:
        cells = [rng.choice(len(start), walks, p=start)]
        for _ in range(2):
            found = (ladder[cells[-1]] < rng.random((walks, 1))).sum(1)
            cells.append(np.minimum(found, len(start) - 1))
        a = torch.stack([city.basis[torch.tensor(one // 2)] for one in cells])
        second.append(torch.einsum("icm,jcm->ijm", a, a) / walks)
        mean.append(a.mean(1))
        square.append((a**2).mean(1))
        steps.append((cells[0] // 2, cells[1] // 2))
    decay = city.room.flat[0]  # The wrong rule: everybody only spreads.

    def top(moment: Tensor, size: Tensor) -> float:
        return (
            c.peak(c._likelihood(moment, size, 1, decay, 1.0, 1.0)[1]) * c.DIFFUSIVITY
        )

    def product(m: Tensor, s: Tensor, n: int) -> Tensor:
        return (m[:, None] * m[None] - s / n) / (1 - 1 / n)

    average, spread = sum(second) / HOURS, sum(square) / HOURS
    by_hour = (
        sum(product(m, s, walks) for m, s in zip(mean, second, strict=True)) / HOURS
    )
    overall = product(sum(mean) / HOURS, average, walks * HOURS)

    def found(chosen: list) -> float:
        moment, size = 0.0, 0.0
        for start in chosen:
            crowd = city.count_cells(start, people, rng, 3)
            a = crowd @ city.basis / math.sqrt(people)
            moment = moment + a[:, None] * a[None] / len(chosen)
            size = size + crowd @ city.basis**2 / people / len(chosen)
        return top(moment, size)

    mixed = sum(starts) / HOURS
    before, after = (
        torch.tensor(np.concatenate(one)) for one in zip(*steps, strict=True)
    )
    values = []
    for pace in c.PACES[::4]:
        chance = (1 + (city.basis * torch.exp(-pace * decay)) @ city.basis.T).clamp_min(
            1e-9
        )
        values.append(chance[before, after].log().sum())
    return {
        "tracks": c.peak(torch.stack(values), c.PACES[::4]) * c.DIFFUSIVITY,
        "whole_predicted": top(average + (people - 1) * by_hour, spread),
        "whole_found": found(starts * days),
        "mixed_predicted": top(average + (people - 1) * overall, spread),
        "mixed_found": found([mixed] * (days * HOURS)),
    }


if __name__ == "__main__":
    if sys.argv[1] == "counts":
        cases = [
            (0.0, 0.5, 0),
            (0.1, 0.5, 0),
            (0.3, 0.5, 0),
            (0.0, 0.75, 0),
            (0.0, 0.75, 2),
            (0.0, 1.0, 0),
            (0.0, 1.0, 2),
            (0.0, 1.0, 4),
        ]
        tasks = [
            dict(extra=e, share=s, wait=w, people=n, crowds=m, seed=k)
            for e, s, w in cases
            for n, m in ((3_000_000, 1), (2000, 36))
            for k in range(16)
        ]
        records, keys = (
            c.run(fit_counts, tasks, "results_states.json"),
            ("two", "three", "four"),
        )
    else:
        tasks = [
            dict(extra=e, people=500, days=12, seed=k)
            for e in (0.0, 0.1, 0.3, 1.0)
            for k in range(12)
        ]
        records = c.run(rehearse, tasks, "results_tracks.json")
        keys = (
            "tracks",
            "whole_predicted",
            "whole_found",
            "mixed_predicted",
            "mixed_found",
        )
    groups = {}
    for r in records:
        groups.setdefault(
            tuple(v for k, v in r.items() if k != "seed" and k not in keys), []
        ).append(r)
    for key, rows in groups.items():
        print(key, " | ".join(f"{k} {c.summary(r[k] for r in rows)}" for k in keys))
