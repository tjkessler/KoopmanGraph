"""Data for the figures that explain: no result of the paper is computed only here.

One crowd, its hidden paths, and what the fitted models forecast; the two parts of the
likelihood of two counts; the size at which a wrong density can be noticed; steady densities
that fit two exact counts at any pace; the two forecast errors of three counts; and steady
densities recovered from crowds of several sizes.
"""

from __future__ import annotations

import math

import common as c
import numpy as np
import torch
from remedy import fit as fit_growth
from scipy.optimize import least_squares
from states import City

from koopman_graph.density import DensityModel, Diffusion, Drift

PEOPLE, LATER = 100_000, 8.0
LINE_PACES = 2.0 ** (
    np.arange(-8, 9) / 4
)  # From one quarter to four times the true pace.


def forecast(room: c.Hall, model: DensityModel, start: torch.Tensor) -> dict:
    """Where a group is later, and how long it takes on average to reach the exit."""
    later = model.predict(start, [0.0, LATER], room.grid)[1]
    time = model.mean_arrival_time(
        lambda s: 1.0 * ((s["x"] > 9) & (s["y"] > 9)), room.grid
    )
    return {
        "later": later.numpy(),
        "time": float((time * start).nansum() / start.sum()),
    }


def hall_example() -> dict:
    """Fit one steady crowd with a dense center from two and from three counts."""
    room = c.Hall("center", 1.5, 1.0)
    counts = room.count(PEOPLE, 0.0, np.random.default_rng(12))
    joint = c.fit_joint(torch.stack([counts]), room)
    pace = {"two": c.fit_two(counts, room), "three": joint.pace}

    def on_map(values: torch.Tensor) -> torch.Tensor:
        full = torch.zeros(c.CELLS**2)
        full[room.free] = values
        return full.reshape(c.CELLS, c.CELLS)

    log = on_map(joint.steady.log())
    blocked = ~room.free.reshape(c.CELLS, c.CELLS)
    width = c.SIDE / c.CELLS

    def slope(axis: int) -> torch.Tensor:
        """Centered differences that do not reach into the wall or beyond the hall."""
        total, sides = torch.zeros_like(log), torch.zeros_like(log)
        for sign in (1, -1):
            near = torch.roll(log, -sign, axis)
            open_ = ~torch.roll(blocked, -sign, axis) & ~blocked
            edge = [slice(None)] * 2
            edge[axis] = -1 if sign == 1 else 0
            open_[tuple(edge)] = False
            total += torch.where(open_, sign * (near - log) / width, 0.0)
            sides += open_
        return total / sides.clamp_min(1)

    def spread(d: float) -> list:
        return [Diffusion("x", d), Diffusion("y", d)]

    d = c.DIFFUSIVITY
    fields = [slope(0), slope(1)]
    models = {
        "true": DensityModel(
            spread(d)
            + [
                Drift(a, d, lambda s, k=k: room.slope(s["x"], s["y"])[k])
                for k, a in enumerate("xy")
            ]
        ),
        "two": DensityModel(spread(d * pace["two"])),
        "three": DensityModel(
            spread(d * pace["three"])
            + [
                Drift(a, d * pace["three"], (("x", "y"), fields[k]))
                for k, a in enumerate("xy")
            ]
        ),
    }
    start = room.grid.evaluate(lambda s: 1.0 * ((s["x"] < 2) & (s["y"] < 2)))
    start = start / start.sum()
    out = {
        "counts": torch.stack([on_map(n) for n in counts]).numpy(),
        "start": start.numpy(),
    }
    out["blocked"], out["steady"] = blocked.numpy(), on_map(joint.steady).numpy()
    for name, model in models.items():
        result = forecast(room, model, start)
        out[f"later_{name}"], out[f"time_{name}"] = result["later"], result["time"]
        out[f"pace_{name}"] = pace.get(name, 1.0)
    return out


def corridor(cells: int = 40, lag: float = 1.0) -> dict:
    """Steady densities that explain the same two exact counts at different paces."""
    x = (torch.arange(cells) + 0.5) * c.SIDE / cells
    links = torch.diag(torch.ones(cells - 1), 1) + torch.diag(torch.ones(cells - 1), -1)
    links = links * c.DIFFUSIVITY / (c.SIDE / cells) ** 2

    def move(log: torch.Tensor, pace: float) -> torch.Tensor:
        rates = torch.where(
            links > 0, links * c.bernoulli(log[:, None] - log[None]), 0.0
        )
        return torch.matrix_exp((rates - torch.diag(rates.sum(1))) * pace * lag)

    true = 1.2 * torch.exp(-((x - 6.5) ** 2) / 2)
    steady = torch.exp(true) / torch.exp(true).sum()
    first = (
        0.85 * steady
        + 0.15 * torch.exp(-((x - 3) ** 2)) / torch.exp(-((x - 3) ** 2)).sum()
    )
    second = first @ move(true, 1.0)
    third = second @ move(true, 1.0)
    out = {
        "x": x.numpy(),
        "first": first.numpy(),
        "second": second.numpy(),
        "third": third.numpy(),
    }
    solutions: dict[int, np.ndarray] = {}
    middle = len(LINE_PACES) // 2
    for k in sorted(range(len(LINE_PACES)), key=lambda k: abs(k - middle)):
        pace = LINE_PACES[k]

        def gap(log: np.ndarray, pace: float = pace) -> np.ndarray:
            log = torch.tensor(log)
            miss = (first @ move(log, pace) - second) * 1e4
            return np.append(miss.numpy(), 1e-3 * log.mean().item())

        near = solutions.get(k + 1 if k < middle else k - 1)
        solved = least_squares(
            gap,
            true.numpy() - true.mean().item() if near is None else near,
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
            max_nfev=200,
        )
        solutions[k], log = solved.x, torch.tensor(solved.x)
        density = torch.exp(log - log.max())
        out[f"steady_{k}"] = (density / density.sum()).numpy()
        out[f"third_{k}"] = (second @ move(log, pace)).numpy()
        out[f"miss_{k}"] = (first @ move(log, pace) - second).abs().max().item()
        out[f"off_{k}"] = 0.5 * np.abs(out[f"third_{k}"] - third.numpy()).sum()
    return out | {"paces": LINE_PACES}


def nodal(cells: int = 400) -> dict:
    """Rate of change of the density in the corridor, and the pace from equation (nodal)."""
    width = c.SIDE / cells
    x = (torch.arange(cells) + 0.5) * width
    log = 1.2 * torch.exp(-((x - 6.5) ** 2) / 2)
    links = torch.diag(torch.ones(cells - 1), 1) + torch.diag(torch.ones(cells - 1), -1)
    rates = torch.where(
        links > 0,
        links * c.DIFFUSIVITY / width**2 * c.bernoulli(log[:, None] - log[None]),
        0.0,
    )
    rates = rates - torch.diag(rates.sum(1))
    steady = torch.exp(log) / torch.exp(log).sum()
    near = torch.exp(-((x - 3) ** 2))
    density = (0.85 * steady + 0.15 * near / near.sum()) / width
    change = density @ rates
    later = change @ rates
    flow = c.DIFFUSIVITY * torch.diff(change).abs() / width
    crossing = change[:-1] * change[1:] < 0
    gained = (later * (change > 0)).sum() * width
    return {
        "x": x.numpy(),
        "change": change.numpy(),
        "nodes": (x[:-1] + width / 2)[crossing].numpy(),
        "flows": flow[crossing].numpy(),
        "pace": (-gained / (flow[crossing].sum() / c.DIFFUSIVITY)).item(),
    }


def paths(shown: int = 700, parts: int = 24) -> dict:
    """What the counters do not see: paths between the two counts, in continuous space."""
    room = c.Hall("center", 1.5, 1.0 / parts)
    return {
        "walks": c.walkers(room, shown, np.random.default_rng(4), counts=parts + 1)
        .astype(np.float32)
        .transpose(1, 0, 2)
    }


def two_parts() -> dict:
    """Both terms of the first law for one wave of +-0.6, and critical and noticeable sizes."""
    room = c.Hall("waves", 0.3, 1.0)
    flow, noise = c._two_parts(room, None)
    lags = np.exp(np.linspace(math.log(0.2), math.log(10), 40))
    sizes = np.array([c.critical_size(c.Hall("waves", 0.1, lag)) for lag in lags])
    return {
        "paces": c.PACES.numpy(),
        "mismatch": (flow - flow.max()).numpy(),
        "information": (noise - noise.max()).numpy(),
        "lags": lags,
        "critical": sizes[:, 0],
        "noticed": 2 * sizes[:, 0] / sizes[:, 1],
        "noticed_slow": 2 * sizes[:, 0] / sizes[:, 2],
    }


def errors_of_forecast() -> dict:
    """The two forecast errors of a flat density for the crowd of the first figure.

    Errors are given in standard deviations of a cell at the true pace. The size of the
    contrast is measured in the modes of the steady density that the joint fit returns.
    """
    room = c.Hall("center", 1.5, 1.0)
    counts = room.count(PEOPLE, 0.0, np.random.default_rng(12))
    joint = c.fit_joint(torch.stack([counts]), room)
    move = torch.matrix_exp(room.spreading * room.lag)
    first, second = counts[1] - counts[0] @ move, counts[2] - counts[1] @ move
    mean = counts.mean(0)
    noise = (mean @ move - mean @ move**2).sqrt()
    decay, basis = c.modes(joint.steady, room.spreading)
    amplitude, products, size = c.moments(counts[None], basis)
    _, values, _ = c._likelihood(products, size, 1, decay, joint.share, room.lag)
    paces = np.array([0.25, 1.0, 4.0])
    ratios = []
    for pace in paces:
        keep = torch.exp(-pace * decay * room.lag)
        contrast = (
            amplitude[0, 2] - (1 + keep) * amplitude[0, 1] + keep * amplitude[0, 0]
        )
        spread = size[1] + size[2] - keep**2 * (size[0] + size[1])
        ratios.append((contrast**2 / spread).numpy())
    full = torch.full((4, c.CELLS**2), math.nan)
    full[:, room.free] = torch.stack(
        [
            first / noise,
            second / noise,
            (second - first) / noise / math.sqrt(2),
            (second + first) / noise / math.sqrt(2),
        ]
    )
    return {
        "maps": full.reshape(4, c.CELLS, c.CELLS).numpy(),
        "decay": decay.numpy(),
        "ratios": np.stack(ratios),
        "ratio_paces": paces,
        "values": (values - values.max()).numpy(),
        "pace": joint.pace,
    }


def recovered() -> dict:
    """Steady densities from crowds of three sizes, with the median error of 40 crowds each."""
    records = c.json.loads((c.HERE / "results_growth.json").read_text())
    out = {}
    for strength, lag in ((1.5, 1.0), (3.0, 6.0)):
        room = c.Hall("center", strength, lag)
        for people in (10_000, 100_000, 3_000_000):
            some = [
                r for r in records if (r["strength"], r["people"]) == (strength, people)
            ]
            typical = sorted(some, key=lambda r: r["steady_error"])[len(some) // 2]
            again = fit_growth(strength, lag, 0.1, people, typical["seed"], [])
            assert abs(again["steady_error"] - typical["steady_error"]) < 1e-6
            rng = np.random.default_rng(
                [
                    typical["seed"],
                    people,
                    *(round(100 * v) for v in (strength, lag, 0.1)),
                ]
            )
            joint = c.fit_joint(room.count(people, 0.1, rng), room)
            full = torch.full((c.CELLS**2,), math.nan)
            full[room.free] = joint.steady
            out[f"{strength}_{people}"] = full.reshape(c.CELLS, c.CELLS).numpy()
            out[f"{strength}_{people}_error"] = typical["steady_error"]
        full = torch.full((c.CELLS**2,), math.nan)
        full[room.free] = room.steady
        out[f"{strength}_true"] = full.reshape(c.CELLS, c.CELLS).numpy()
    return out


def taxis(shown: int = 26, parts: int = 40, time: float = 3.0) -> dict:
    """Example paths of taxis that drive or stand, in continuous space."""
    rng, dt = np.random.default_rng(8), time / parts / 10
    room = c.Hall("center", 1.5, 1.0)
    city = City(1.5)
    cell = rng.choice(
        len(city.steady), shown, p=(city.steady / city.steady.sum()).numpy()
    )
    place = np.stack([city.x.numpy()[cell], city.y.numpy()[cell]], 1)
    drives = city.driving.numpy()[cell] > 0.5
    path, state = [place], [drives]
    for _ in range(parts):
        for _ in range(10):
            drift = np.stack(room.slope(*place.T), 1)
            ahead = place + 0.5 * drift * dt
            ahead = ahead + math.sqrt(dt) * rng.standard_normal(place.shape)
            ahead = np.abs(ahead)
            ahead = np.where(ahead > c.SIDE, 2 * c.SIDE - ahead, ahead)
            stays = c.wall(*ahead.T) | ~drives
            place = np.where(stays[:, None], place, ahead)
            drives = np.where(rng.random(shown) < 0.5 * dt, ~drives, drives)
        path.append(place)
        state.append(drives)
    return {"paths": np.stack(path, 1), "drives": np.stack(state, 1)}


if __name__ == "__main__":
    hall, line = hall_example(), corridor()
    parts = {
        "line": line,
        "nodal": nodal(),
        "paths": paths(),
        "law": two_parts(),
        "errors": errors_of_forecast(),
        "recovered": recovered(),
        "taxis": taxis(),
    }
    np.savez_compressed(
        c.HERE / "illustration.npz",
        **hall,
        **{f"{name}_{k}": v for name, part in parts.items() for k, v in part.items()},
    )
    for name in ("true", "two", "three"):
        print(
            f"{name}: pace {hall[f'pace_{name}']:.3f}, mean time to the exit {hall[f'time_{name}']:.0f}"
        )
    for k, pace in enumerate(line["paces"]):
        print(
            f"corridor, pace x{pace:.2f}: misses the second count by {line[f'miss_{k}']:.1e}, share misplaced in the third {line[f'off_{k}']:.2e}"
        )
    print(
        "largest change between the counts:",
        math.log10(abs(line["second"] - line["first"]).max()),
    )
    print(f"corridor, pace from the lines without change: {parts['nodal']['pace']:.4f}")
