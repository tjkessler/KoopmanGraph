"""Why does an unconstrained rate model of the swing equation become unstable?

Two causes are possible: noise in the data, and the misfit of a linear model to coupling
through the sine of angle differences. The model is fitted to the swing equation and to
its linearization, both with and without noise. It is also fitted to 64 instead of 8
training graphs with 1 percent noise.

Run ``python benchmarks/size_transfer/origin.py``.
"""

from __future__ import annotations

import json
import multiprocessing
import warnings
from pathlib import Path

import common as c
import numpy as np
import torch

LEVELS, FAMILIES = (0.0, 0.01, 0.05), ("hubs-2.1", "hubs-3.0")
MORE_GRAPHS = 64


def run_cell(job: tuple[str, str, int, int]) -> list[dict]:
    """Fit one coupling, family, and seed at all noise levels."""
    system, family, seed, graphs = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    dt = c.SYSTEMS["swing"]
    base = 1000 * (10 * list(c.SYSTEMS).index("swing") + seed)
    clean = []
    for k in range(graphs):
        edges = c.make_graph(family, c.TRAIN_NODES, base + k)
        clean.append((edges, c.simulate(system, edges, c.TRAIN_NODES, base + k, dt)))
    seen = max(c.largest_eigenvalue(c.laplacian(e, c.TRAIN_NODES)) for e, _ in clean)
    rows = []
    for noise in LEVELS if graphs == c.TRAIN_GRAPHS else (0.01,):
        train = [(e, c.add_noise(x, noise, base + k)) for k, (e, x) in enumerate(clean)]
        constrained = c.Dissipative(train, dt)
        model = c.Rate(train, dt, starts=(constrained.rates(),))
        beyond = np.linalg.eigvals(model.factor(np.linspace(seen, 1400.0, 2000)))
        rows.append(
            {
                "coupling": system,
                "family": family,
                "seed": seed,
                "graphs": graphs,
                "noise": noise,
                "growth_at_zero": c.growth(model, 0.0),
                "growth_beyond": float(np.abs(beyond).max()),
                "trace": float(model.weights[0, 2] + model.weights[1, 3]),
                "loss": model.loss,
                "constrained_loss": constrained.loss,
            }
        )
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    jobs = [
        (system, family, seed, c.TRAIN_GRAPHS)
        for system in ("swing", "linear swing")
        for family in FAMILIES
        for seed in range(5)
    ]
    jobs += [
        ("swing", family, seed, MORE_GRAPHS) for family in FAMILIES for seed in range(5)
    ]
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        rows = [row for cell in pool.map(run_cell, jobs, chunksize=1) for row in cell]
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    Path(__file__).with_name("results_origin.json").write_text(text + "\n")
    for key in dict.fromkeys((r["coupling"], r["graphs"], r["noise"]) for r in rows):
        group = [r for r in rows if (r["coupling"], r["graphs"], r["noise"]) == key]
        zero = sum(r["growth_at_zero"] > 1.01 for r in group)
        beyond = sum(r["growth_beyond"] > 1.01 for r in group)
        print(
            *key,
            f"growth above 1.01 at zero {zero}, beyond training {beyond} of {len(group)}",
        )


if __name__ == "__main__":
    main()
