"""Longer forecasts, and where in the spectrum rate models grow.

The models of ``run.py`` are fitted to the same recordings of 20 steps and forecast 100
steps, on graphs with strong hubs and up to 1024 nodes. In the check, the amplification
is taken over 100 steps. For the swing equation, a rate model that ignores a uniform
shift of all angles is added, to separate the effect of this invariance from that of the
dissipative form.

Run ``python benchmarks/size_transfer/horizon.py``.
"""

from __future__ import annotations

import json
import multiprocessing
import statistics
import warnings
from pathlib import Path

import common as c
import numpy as np
import run as study
import torch

HORIZON, SIZES, NOISE = 100, (64, 256, 1024), 0.01


def run_cell(job: tuple[str, str, int]) -> list[dict]:
    """Fit the models of one system, family, and seed and forecast 100 steps."""
    system, family, seed = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    dt = c.SYSTEMS[system]
    base = 1000 * (10 * list(c.SYSTEMS).index(system) + seed)

    def record(nodes: int, number: int, steps: int) -> c.Recording:
        edges = c.make_graph(family, nodes, number)
        return edges, c.simulate(system, edges, nodes, number, steps=steps)

    clean = [record(c.TRAIN_NODES, base + k, c.STEPS) for k in range(c.TRAIN_GRAPHS)]
    train = [(e, c.add_noise(x, NOISE, base + k)) for k, (e, x) in enumerate(clean)]
    seen = max(c.largest_eigenvalue(c.laplacian(e, c.TRAIN_NODES)) for e, _ in train)
    models = study.fit_all(train, dt)
    if system == "swing":
        models["invariant"] = c.Invariant(
            train, dt, starts=(models["rate"].rates(), models["dissipative"].rates())
        )
    rows = []
    for k, nodes in enumerate(SIZES):
        edges, truth = record(nodes, base + 200 + k, HORIZON)
        start = c.add_noise(truth, NOISE, base + 200 + k)[0]
        top = c.largest_eigenvalue(c.laplacian(edges, nodes))
        row = {"system": system, "family": family, "seed": seed, "nodes": nodes}
        for name, model in models.items():
            path = c.forecast_modes(model, start, edges, HORIZON)
            row[f"{name}_error"] = c.relative_error(path, truth[1:])
            row[f"{name}_growth"] = c.growth(model, top)
            row[f"{name}_growth_at_zero"] = c.growth(model, 0.0)
            # The largest growth above the training range, up to the largest hub tested
            # on real networks.
            beyond = model.factor(np.linspace(seen, 1400.0, 2000))
            row[f"{name}_growth_beyond"] = (
                float(np.abs(np.linalg.eigvals(beyond)).max())
                if np.isfinite(beyond).all()
                else None
            )
        rows.append(row)
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    jobs = [
        (system, family, seed)
        for system in c.SYSTEMS
        for family in ("hubs-2.1", "hubs-3.0")
        for seed in range(5)
    ]
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        rows = [row for cell in pool.map(run_cell, jobs, chunksize=1) for row in cell]
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    Path(__file__).with_name("results_horizon.json").write_text(text + "\n")
    limit = c.AMPLIFICATION_LIMIT ** (1 / HORIZON)
    for system in c.SYSTEMS:
        group = [r for r in rows if r["system"] == system]
        names = [k[: -len("_error")] for k in group[0] if k.endswith("_error")]
        for name in names:
            pairs = [
                (r[f"{name}_growth"] > limit, r[f"{name}_error"] > 1) for r in group
            ]
            medians = [
                statistics.median(r[f"{name}_error"] for r in group if r["nodes"] == n)
                for n in SIZES
            ]
            print(
                f"{system:10s} {name:12s}",
                " ".join(f"{m:8.2g}" for m in medians),
                "(predicted, failed):",
                {k: pairs.count(k) for k in sorted(set(pairs))},
            )


if __name__ == "__main__":
    main()
