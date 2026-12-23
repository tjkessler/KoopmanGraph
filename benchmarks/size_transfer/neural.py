"""Do neural simulators inherit the limit, and do the usual remedies remove it?

One message-passing network ``F(x)_i = f(x_i) + sum_j g(x_i, x_j)`` is trained on the same
recordings in several ways:

``step``           ``x + dt F(x)``, trained on one step
``step_noise``     the same with noise added to the training inputs
``step_unrolled``  the same, trained on five steps
``step_mean``      messages are averaged instead of summed
``rate``           ``dx/dt = F(x)``, solved with steps that shrink with the largest hub
``rate_fixed``     the same network, solved with the two substeps used in training

The systems are two from ``run.py`` and ``transport``, where node states grow with the
degree, so that hubs in a larger graph leave the range of states seen in training.

For the step models, two derivatives of the trained network give a critical degree. The
Jacobian at a uniform state is ``(1 + dt f') I + dt (g1 D + g2 A)``, which is symmetric, so
its spectral radius is at least ``|1 + dt (f' + g1 d)|`` for the largest degree ``d``.

Run ``python benchmarks/size_transfer/neural.py``, and
again with ``--mode sweep``, ``--mode fine``, and ``--mode update``.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import statistics
import time
from pathlib import Path

import common as c
import numpy as np
import torch
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import eigsh
from torch import Tensor, nn

SYSTEMS = ("kuramoto", "radiation", "transport")
FAMILIES = ("hubs-2.1", "mesh")
SIZES = (64, 256, 1024, 4096)
DT = 0.05
VARIANTS = {
    "step": {},
    "step_noise": {"noise": 0.02},
    "step_unrolled": {"unroll": 5},
    "step_mean": {"mean": True},
    "rate": {"substeps": 2},
}
SUMMED = ("step", "step_noise", "step_unrolled")
FINE_SIZES = [round(64 * 2 ** (k / 2)) for k in range(13)]
SWEEP = {
    "noise 0.1": {"noise": 0.1},
    "noise 0.3": {"noise": 0.3},
    "unroll 10": {"unroll": 10},
    "unroll 20": {"unroll": 20},
}

UPDATE = {
    "update, tanh": {"update": True},
    "update, relu": {"update": True, "activation": nn.ReLU},
}
MODES = {
    "main": VARIANTS,
    "sweep": SWEEP,
    "update": UPDATE,
    "fine": {name: VARIANTS[name] for name in ("step", "rate")},
}


class Network(nn.Module):
    """``f(x_i)`` plus the sum or mean of ``g(x_i, x_j)`` over the neighbors.

    With ``update=True``, the sum of messages is an input of a second network instead,
    ``h(x_i, sum_j m(x_i, x_j))``, where the messages ``m`` are vectors.
    """

    def __init__(
        self,
        scale: float,
        mean: bool = False,
        update: bool = False,
        activation: type[nn.Module] = nn.Tanh,
        width: int = 32,
    ) -> None:
        super().__init__()

        def mlp(inputs: int, outputs: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(inputs, width),
                activation(),
                nn.Linear(width, width),
                activation(),
                nn.Linear(width, outputs),
            )

        self.scale, self.mean, self.update = scale, mean, update
        self.own = mlp(1 + width) if update else mlp(1)
        self.pair = mlp(2, width) if update else mlp(2)

    def forward(self, x: Tensor, source: Tensor, target: Tensor) -> Tensor:
        """Return rates for states of shape ``(batch, nodes, 1)``."""
        x = x / self.scale
        messages = self.pair(torch.cat([x[:, target], x[:, source]], dim=-1))
        total = messages.new_zeros((*x.shape[:2], messages.shape[-1]))
        total = total.index_add_(1, target, messages)
        if self.update:
            return self.scale * self.own(torch.cat([x, total], dim=-1))
        if self.mean:
            count = torch.bincount(target, minlength=x.shape[1]).clamp(min=1)
            total = total / count[:, None]
        return self.scale * (self.own(x) + total)

    @torch.enable_grad()
    def slopes(self, state: float) -> tuple[float, float, float]:
        """Return the derivatives ``f'``, ``g1``, and ``g2`` at a uniform state."""
        own = torch.tensor([[state / self.scale]], requires_grad=True)
        other = own.detach().clone().requires_grad_(True)
        first = torch.autograd.grad(self.own(own).sum(), own)[0]
        pair = self.pair(torch.cat([own, other], 1)).sum()
        second, third = torch.autograd.grad(pair, (own, other))
        return float(first), float(second), float(third)


def advance(net: Network, x: Tensor, edges: Tensor, substeps: int) -> Tensor:
    """Advance one time step: a residual step for ``substeps=0``, else Runge-Kutta."""
    if substeps == 0:
        return x + DT * net(x, *edges)
    h = DT / substeps
    for _ in range(substeps):
        k1 = net(x, *edges)
        k2 = net(x + h / 2 * k1, *edges)
        k3 = net(x + h / 2 * k2, *edges)
        k4 = net(x + h * k3, *edges)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def simulate(system: str, edges: np.ndarray, nodes: int, seed: int) -> np.ndarray:
    """Integrate one of the three systems."""
    if system != "transport":
        return c.simulate(system, edges, nodes, seed, DT)
    source, target = edges
    start = np.random.default_rng(1_000_000 + seed).uniform(0, 1, nodes)

    def velocity(x: np.ndarray) -> np.ndarray:
        return 1 - x + np.bincount(target, (x / (1 + x))[source], minlength=nodes)

    return c.integrate(velocity, start, DT, 4.0)[..., None]


def train(
    recordings: list,
    seed: int,
    updates: int,
    substeps: int = 0,
    unroll: int = 1,
    noise: float = 0.0,
    mean: bool = False,
    update: bool = False,
    activation: type[nn.Module] = nn.Tanh,
) -> Network:
    """Minimize the forecast error over ``unroll`` steps from random snapshots."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    size = recordings[0][1].shape[1]
    edges = torch.tensor(
        np.concatenate([e + k * size for k, (e, _) in enumerate(recordings)], 1)
    )
    states = torch.tensor(np.concatenate([x for _, x in recordings], axis=1)).float()
    scale = float(states.std())
    net = Network(scale, mean, update, activation)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-2, total_steps=updates)
    for _ in range(updates):
        times = torch.tensor(rng.integers(0, c.STEPS + 1 - unroll, 3))
        x = states[times]
        x = x + noise * scale * torch.randn_like(x)
        optimizer.zero_grad()
        loss = torch.zeros(())
        for ahead in range(1, unroll + 1):
            x = advance(net, x, edges, substeps)
            loss = loss + ((x - states[times + ahead]) / scale).square().mean()
        loss.backward()
        optimizer.step()
        schedule.step()
    return net.eval()


def jacobian_radius(net: Network, state: float, nodes: int, edges: np.ndarray) -> float:
    """Return the spectral radius of one step around a uniform state."""
    own, pair, other = net.slopes(state)
    links = coo_matrix((np.ones(edges.shape[1]), edges), (nodes, nodes)).tocsr()
    degrees = diags(np.asarray(links.sum(1)).ravel())
    jacobian = (1 + DT * own) * identity(nodes) + DT * (pair * degrees + other * links)
    value = eigsh(jacobian, 1, which="LM", return_eigenvectors=False, tol=1e-6)[0]
    return abs(float(value))


def run_cell(job: tuple) -> list[dict]:
    """Train every variant on small graphs and test it on every size."""
    system, family, seed, updates, mode = job
    torch.set_num_threads(1)
    base = 9_000_000 + 1000 * (10 * SYSTEMS.index(system) + seed)

    def record(nodes: int, number: int) -> c.Recording:
        edges = c.make_graph(family, nodes, number)
        return edges, simulate(system, edges, nodes, number)

    data = [record(c.TRAIN_NODES, base + k) for k in range(c.TRAIN_GRAPHS)]
    sizes = FINE_SIZES if mode == "fine" else SIZES
    tests = [record(nodes, base + 200 + k) for k, nodes in enumerate(sizes)]
    highest = max(float(x.max()) for _, x in data)
    center = float(np.mean([x.mean() for _, x in data]))
    limit, rows = c.GROWTH_LIMIT, []
    for name, options in MODES[mode].items():
        net = train(data, seed, updates, **options)
        solvers = {"rate": None, "rate_fixed": 2} if name == "rate" else {name: 0}
        # With an update network, the derivatives at a uniform state do not determine the
        # slope at a hub, and there is no critical degree.
        own, pair, _ = (math.nan,) * 3 if mode == "update" else net.slopes(center)
        for (edges, truth), (label, fixed) in (
            (t, s) for t in tests for s in solvers.items()
        ):
            links, hub = torch.tensor(edges.copy()), int(np.bincount(edges[0]).max())
            substeps = max(2, math.ceil(DT * 2 * hub / 1.5)) if fixed is None else fixed
            x, path = torch.tensor(truth[:1]).float(), []
            with torch.no_grad():
                for _ in range(c.STEPS):
                    x = advance(net, x, links, substeps)
                    path.append(x[0].double().numpy())
                radius = (
                    jacobian_radius(net, center, truth.shape[1], edges)
                    if label in SUMMED or mode == "sweep"
                    else None
                )
            forecast = np.stack(path)
            outside = truth.max(axis=(0, 2)) > highest
            wrong = np.square(forecast - truth[1:]).sum(axis=(0, 2))
            row = {
                "system": system,
                "family": family,
                "seed": seed,
                "model": label,
                "nodes": truth.shape[1],
                "largest_degree": hub,
                "training_degree": max(int(np.bincount(e[0]).max()) for e, _ in data),
                "error": c.relative_error(forecast, truth[1:]),
                # Nodes that exceed every state seen in training, and their part in the error.
                "outside_nodes": float(outside.mean()),
                "outside_error": float(wrong[outside].sum() / wrong.sum()),
                "jacobian_radius": radius,
            }
            if label in SUMMED or mode == "sweep":
                # The first degree at which |1 + dt (f' + g1 d)| passes the limit.
                bound = (limit + 1) / DT + own if pair < 0 else (limit - 1) / DT - own
                row["critical_degree"] = max(0.0, bound / abs(pair))
            rows.append(row)
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small settings")
    parser.add_argument(
        "--mode",
        choices=tuple(MODES),
        default="main",
        help="sweep: stronger noise and longer unrolling; fine: more network sizes; "
        "update: a second network acts on the sum of messages",
    )
    parser.add_argument("--workers", type=int, default=c.WORKERS)
    args = parser.parse_args()
    seeds, updates = (1, 40) if args.quick else (5, 800)
    systems, families = {
        "main": (SYSTEMS, FAMILIES),
        "sweep": (("kuramoto", "radiation"), ("hubs-2.1",)),
        "update": (("kuramoto", "radiation"), ("hubs-2.1",)),
        "fine": (SYSTEMS, ("hubs-2.1",)),
    }[args.mode]
    jobs = [
        (system, family, seed, updates, args.mode)
        for seed in range(seeds)
        for system in systems
        for family in families
    ]
    began = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        rows = [row for cell in pool.imap_unordered(run_cell, jobs) for row in cell]
    rows.sort(
        key=lambda r: (r["system"], r["family"], r["model"], r["nodes"], r["seed"])
    )
    if not args.quick:
        text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
        Path(__file__).with_name(
            {"main": "results_neural.json"}.get(args.mode, f"results_{args.mode}.json")
        ).write_text(text + "\n")
    print(f"{len(rows)} forecasts in {time.perf_counter() - began:.0f} s")
    count = len(FINE_SIZES if args.mode == "fine" else SIZES)
    for k in range(0, len(rows), count * seeds):
        group = rows[k : k + count * seeds]
        cells = [group[j : j + seeds] for j in range(0, len(group), seeds)]
        errors = " ".join(
            f"{statistics.median(r['error'] for r in cell):8.2g}" for cell in cells
        )
        degrees = [r["critical_degree"] for r in group if "critical_degree" in r]
        extra = f"  critical degree {statistics.median(degrees):.0f}" if degrees else ""
        first = group[0]
        print(
            f"{first['system']:10s} {first['family']:9s} {first['model']:14s} {errors}{extra}"
        )


if __name__ == "__main__":
    main()
