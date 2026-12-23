"""Does a model of network dynamics fitted on small graphs survive on large ones?

Step, rate, implicit, and dissipative models see the same recordings from eight 64-node graphs and
forecast 20 steps on graphs of 64 to 4096 nodes. Models are described in ``common.py``.

The rule under test: a forecast fails if the spectral radius of ``factor(lam)``, at its
largest between zero and the top Laplacian eigenvalue of the new graph and raised to the
number of steps, exceeds 10. A forecast has failed if its relative squared error exceeds
1. Both thresholds were fixed after a pilot study with other seeds and before
the first run of this script.

Run ``python benchmarks/size_transfer/run.py``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
import warnings
from pathlib import Path

import common as c
import numpy as np
import torch

FAMILIES = ("hubs-2.1", "hubs-2.5", "hubs-3.0", "hubs-3.9", "mesh")
SIZES = (64, 256, 1024, 4096)
MODELS = ("step1", "step2", "step3", "rate", "implicit", "dissipative")


def fit_all(recordings: list, dt: float) -> dict:
    """Fit every model to the same recordings."""
    models = {f"step{hops}": c.Step(recordings, hops, dt) for hops in (1, 2, 3)}
    dissipative = c.Dissipative(recordings, dt)
    # The constrained solution is also a start for the unconstrained model, which
    # therefore cannot fit the training data less well.
    rate = c.Rate(recordings, dt, starts=(dissipative.rates(),))
    implicit = c.Implicit(recordings, dt)
    return models | {"rate": rate, "implicit": implicit, "dissipative": dissipative}


def run_cell(job: tuple) -> list[dict]:
    """Fit on small graphs of one family and test on every size."""
    system, family, seed = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    dt = c.SYSTEMS[system]
    # Different systems and seeds never share a graph.
    base = 1000 * (10 * list(c.SYSTEMS).index(system) + seed)

    def record(nodes: int, number: int) -> c.Recording:
        edges = c.make_graph(family, nodes, number)
        return edges, c.simulate(system, edges, nodes, number)

    train = [record(c.TRAIN_NODES, base + k) for k in range(c.TRAIN_GRAPHS)]
    held_out = [record(c.TRAIN_NODES, base + 100 + k) for k in range(3)]
    tests = [record(nodes, base + 200 + k) for k, nodes in enumerate(SIZES)]
    training_degree = max(int(np.bincount(e[0]).max()) for e, _ in train)
    seen = max(c.largest_eigenvalue(c.laplacian(e, c.TRAIN_NODES)) for e, _ in train)
    rows = []
    for noise in (0.0, 0.01):
        noisy = [(e, c.add_noise(x, noise, base + k)) for k, (e, x) in enumerate(train)]
        models = fit_all(noisy, dt)

        def error(
            model: object, edges: np.ndarray, truth: np.ndarray, number: int
        ) -> float:
            start = truth[0] + (c.add_noise(truth, noise, number) - truth)[0]  # noqa: B023
            return c.relative_error(model.forecast(start, edges), truth[1:])

        scores = {
            name: np.mean(
                [
                    error(models[name], *r, base + 100 + k)
                    for k, r in enumerate(held_out)
                ]
            )
            for name in ("step1", "step2", "step3")
        }
        if system in c.Exact.MATRICES:
            models["exact"] = c.Exact(system, dt)
        for k, (edges, truth) in enumerate(tests):
            top = c.largest_eigenvalue(c.laplacian(edges, truth.shape[1]))
            row = {
                "system": system,
                "family": family,
                "seed": seed,
                "noise": noise,
                "nodes": truth.shape[1],
                "largest_degree": int(np.bincount(edges[0]).max()),
                "largest_eigenvalue": top,
                "training_eigenvalue": seen,
                "training_degree": training_degree,
                "chosen_step": min(scores, key=scores.get),
                "dissipative_form": models["dissipative"].form,
                "hold_error": c.relative_error(truth[:1], truth[1:]),
            }
            number = base + 200 + k
            start = truth[0] + (c.add_noise(truth, noise, number) - truth)[0]
            for name, model in models.items():
                path = model.forecast(start, edges)
                row[f"{name}_error"] = c.relative_error(path, truth[1:])
                if not name.startswith("step"):
                    groups = c.errors_by_degree(path, truth[1:], edges, training_degree)
                    row |= {f"{name}_{group}": value for group, value in groups.items()}
                row[f"{name}_growth"] = c.growth(model, top)
                if name.startswith("step"):
                    row[f"{name}_trial"] = c.trial_growth(
                        model, edges, truth.shape[1], number
                    )
                    row[f"{name}_critical"] = c.critical_eigenvalue(
                        model, c.GROWTH_LIMIT
                    )
            rows.append(row)
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=c.WORKERS)
    args = parser.parse_args()
    jobs = [(s, f, seed) for s in c.SYSTEMS for f in FAMILIES for seed in range(5)]
    began = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        rows = [row for cell in pool.imap(run_cell, jobs) for row in cell]
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    Path(__file__).with_name("results.json").write_text(text + "\n")
    print(f"{len(rows)} tests in {time.perf_counter() - began:.0f} s")
    for name in MODELS:
        flags = [
            (
                r[f"{name}_growth"] > c.GROWTH_LIMIT,
                r[f"{name}_error"] > 1,
            )
            for r in rows
        ]
        print(
            name,
            "(predicted, failed):",
            {k: flags.count(k) for k in sorted(set(flags))},
        )
    for system in c.SYSTEMS:
        for nodes in SIZES:
            group = [
                r
                for r in rows
                if (r["system"], r["family"], r["noise"], r["nodes"])
                == (system, "hubs-2.1", 0.01, nodes)
            ]
            chosen = np.median([r[f"{r['chosen_step']}_error"] for r in group])
            others = [
                f"{m} {np.median([r[f'{m}_error'] for r in group]):.2g}"
                for m in ("rate", "implicit", "dissipative")
            ]
            print(f"{system:10s} {nodes:5d} step {chosen:.2g}", *others)


if __name__ == "__main__":
    main()
