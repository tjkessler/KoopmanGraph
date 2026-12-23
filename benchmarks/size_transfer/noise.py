"""Do the results hold with more measurement noise?

Repeats ``run.py`` on graphs with strong hubs with noise of 5 and 10 percent of the
standard deviation of the states, also in the snapshot from which forecasts start.

Run ``python benchmarks/size_transfer/noise.py``.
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

LEVELS = (0.05, 0.1)


def run_cell(job: tuple[str, int]) -> list[dict]:
    """Fit and test all models of one system and seed at both noise levels."""
    system, seed = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    dt = c.SYSTEMS[system]
    base = 1000 * (10 * list(c.SYSTEMS).index(system) + seed)

    def record(nodes: int, number: int) -> c.Recording:
        edges = c.make_graph("hubs-2.1", nodes, number)
        return edges, c.simulate(system, edges, nodes, number)

    train = [record(c.TRAIN_NODES, base + k) for k in range(c.TRAIN_GRAPHS)]
    held_out = [record(c.TRAIN_NODES, base + 100 + k) for k in range(3)]
    tests = [record(nodes, base + 200 + k) for k, nodes in enumerate(study.SIZES)]
    rows = []
    for noise in LEVELS:
        noisy = [(e, c.add_noise(x, noise, base + k)) for k, (e, x) in enumerate(train)]
        models = study.fit_all(noisy, dt)

        def error(model: object, recording: c.Recording, number: int) -> float:
            edges, truth = recording
            start = c.add_noise(truth, noise, number)[0]  # noqa: B023
            return c.relative_error(model.forecast(start, edges), truth[1:])

        scores = {
            name: np.mean(
                [error(models[name], r, base + 100 + k) for k, r in enumerate(held_out)]
            )
            for name in ("step1", "step2", "step3")
        }
        for k, test in enumerate(tests):
            top = c.largest_eigenvalue(c.laplacian(test[0], test[1].shape[1]))
            row = {
                "system": system,
                "seed": seed,
                "noise": noise,
                "nodes": test[1].shape[1],
                "chosen_step": min(scores, key=scores.get),
            }
            for name, model in models.items():
                row[f"{name}_error"] = error(model, test, base + 200 + k)
                row[f"{name}_growth"] = c.growth(model, top)
            rows.append(row)
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    jobs = [(system, seed) for system in c.SYSTEMS for seed in range(5)]
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        rows = [row for cell in pool.map(run_cell, jobs, chunksize=1) for row in cell]
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    Path(__file__).with_name("results_noise.json").write_text(text + "\n")
    for noise in LEVELS:
        for system in c.SYSTEMS:
            cells = []
            for model in ("chosen", "rate", "dissipative"):
                errors = [
                    statistics.median(
                        r[f"{r['chosen_step'] if model == 'chosen' else model}_error"]
                        for r in rows
                        if (r["noise"], r["system"], r["nodes"]) == (noise, system, n)
                    )
                    for n in study.SIZES
                ]
                cells.append(f"{model} " + " ".join(f"{e:.2g}" for e in errors))
            print(noise, system, " | ".join(cells))


if __name__ == "__main__":
    main()
