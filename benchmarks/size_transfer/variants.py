"""Three simpler remedies for a step model, and rate models with two hops.

``normalized``
    Dividing by degrees bounds the eigenvalues of the graph matrix, so a step model
    cannot fail as in ``run.py``. The best of two normalizations and one to three hops is
    chosen on held-out graphs of the training size.
``with stars``
    Two of the eight training graphs are replaced by stars, whose hub links to all other
    63 nodes. This is the widest range of eigenvalues that 64 nodes allow.
``clamped``
    The factor of the step model is held constant beyond the training range. This needs
    the eigenvectors of the new graph, so it is tested up to 1024 nodes.
``rate, two hops`` and ``dissipative, two hops``
    The exponent of a rate model is a polynomial in the eigenvalue. With two hops it can
    turn positive beyond the training range, unless its form is constrained.

Run ``python benchmarks/size_transfer/variants.py``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import statistics
import warnings
from pathlib import Path

import common as c
import numpy as np
import torch

from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import MultiTrajectory

SIZES, NOISE = (64, 256, 1024, 4096), 0.01


class Normalized:
    """A step model with normalized coupling, fitted with the library."""

    def __init__(self, recordings: list, adjacency: str, hops: int, dt: float) -> None:
        self.model = GraphDMDBaseline(
            time_step=dt, adjacency=adjacency, filter_degree=hops, dictionary="linear"
        ).fit(MultiTrajectory([c.as_sequence(x, e) for e, x in recordings]))

    forecast = c.Step.forecast


def star(nodes: int) -> np.ndarray:
    """Return a hub linked to all other nodes."""
    leaves = np.arange(1, nodes)
    pairs = np.stack([np.zeros_like(leaves), leaves])
    return np.concatenate([pairs, pairs[::-1]], axis=1)


def run_cell(job: tuple[str, str, int]) -> list[dict]:
    """Fit both remedies on the graphs of ``run.py`` and test them."""
    system, family, seed = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    dt = c.SYSTEMS[system]
    base = 1000 * (10 * list(c.SYSTEMS).index(system) + seed)

    def record(edges: np.ndarray, nodes: int, number: int) -> c.Recording:
        return edges, c.simulate(system, edges, nodes, number)

    def noisy(recordings: list) -> list:
        return [
            (e, c.add_noise(x, NOISE, base + k)) for k, (e, x) in enumerate(recordings)
        ]

    def score(model: object, recording: c.Recording, number: int) -> float:
        edges, truth = recording
        start = c.add_noise(truth, NOISE, number)[0]
        return c.relative_error(model.forecast(start, edges), truth[1:])

    n = c.TRAIN_NODES
    train = [record(c.make_graph(family, n, base + k), n, base + k) for k in range(8)]
    stars = train[:6] + [record(star(n), n, base + k) for k in (6, 7)]
    held_out = [
        record(c.make_graph(family, n, base + k), n, base + k) for k in range(100, 103)
    ]
    options = {
        "normalized": [
            Normalized(noisy(train), adjacency, hops, dt)
            for adjacency in ("symmetric", "random_walk")
            for hops in (1, 2, 3)
        ],
        "with stars": [c.Step(noisy(stars), hops, dt) for hops in (1, 2, 3)],
    }
    best = {
        name: min(
            models,
            key=lambda m: np.mean(
                [score(m, r, base + 100 + k) for k, r in enumerate(held_out)]
            ),
        )
        for name, models in options.items()
    }
    seen = max(c.largest_eigenvalue(c.laplacian(e, n)) for e, _ in train)
    steps = [c.Step(noisy(train), hops, dt) for hops in (1, 2, 3)]
    chosen = min(
        steps,
        key=lambda m: np.mean(
            [score(m, r, base + 100 + k) for k, r in enumerate(held_out)]
        ),
    )
    constrained = c.Dissipative(noisy(train), dt, hops=2)
    pairs = {
        "clamped": c.Clamped(chosen, seen),
        "rate, two hops": c.Rate(
            noisy(train), dt, hops=2, starts=(constrained.rates(),)
        ),
        "dissipative, two hops": constrained,
    }
    rows = []
    for k, nodes in enumerate(SIZES):
        number = base + 200 + k
        test = record(c.make_graph(family, nodes, number), nodes, number)
        top = c.largest_eigenvalue(c.laplacian(test[0], nodes))
        for name, model in pairs.items():
            row = {
                "system": system,
                "family": family,
                "seed": seed,
                "model": name,
                "nodes": nodes,
                "growth": c.growth(model, top),
                "error": None,
            }
            if nodes <= 1024:
                start = c.add_noise(test[1], NOISE, number)[0]
                path = c.forecast_modes(model, start, test[0])
                row["error"] = c.relative_error(path, test[1][1:])
            rows.append(row)
        rows += [
            {
                "system": system,
                "family": family,
                "seed": seed,
                "model": name,
                "nodes": nodes,
                "error": score(model, test, number),
            }
            for name, model in best.items()
        ]
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=c.WORKERS)
    args = parser.parse_args()
    jobs = [
        (s, f, k) for s in c.SYSTEMS for f in ("hubs-2.1", "mesh") for k in range(5)
    ]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        rows = [row for cell in pool.map(run_cell, jobs, chunksize=1) for row in cell]
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    Path(__file__).with_name("results_variants.json").write_text(text + "\n")
    for system, family in dict.fromkeys((r["system"], r["family"]) for r in rows):
        for name in dict.fromkeys(r["model"] for r in rows):
            cells = []
            for n in SIZES:
                group = [
                    r
                    for r in rows
                    if (r["system"], r["family"], r["model"], r["nodes"])
                    == (system, family, name, n)
                ]
                if group[0]["error"] is None and n > 1024:
                    cells.append(
                        f"flagged {sum(r['growth'] > c.GROWTH_LIMIT for r in group)}/5"
                    )
                else:
                    cells.append(f"{statistics.median(r['error'] for r in group):8.2g}")
            print(f"{system:10s} {family:9s} {name:22s}", " ".join(cells))


if __name__ == "__main__":
    main()
