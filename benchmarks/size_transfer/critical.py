"""Is there a critical hub, and does it follow from the fitted matrices?

For every fitted step model, the critical eigenvalue is the first ``lam`` at which
``factor(lam)`` amplifies by more than 10 over the 20 steps. Graphs then grow by a factor
of about 1.4 at a time, and we record where forecasts start to fail. Three sampling
intervals per system test whether the limit scales like that of an explicit scheme.

Run ``python benchmarks/size_transfer/critical.py``.
"""

from __future__ import annotations

import json
import multiprocessing
import time
import warnings
from pathlib import Path

import common as c
import torch

SIZES = [round(64 * 2 ** (k / 2)) for k in range(14)]
SCALES = (0.5, 1.0, 2.0)


def run_cell(job: tuple) -> list[dict]:
    """Fit one set of models and test them on graphs of growing size."""
    system, family, scale, seed = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    dt = scale * c.SYSTEMS[system]
    index = 3 * list(c.SYSTEMS).index(system) + SCALES.index(scale)
    base = 100_000 + 1000 * (10 * index + seed)

    def record(nodes: int, number: int) -> c.Recording:
        edges = c.make_graph(family, nodes, number)
        return edges, c.simulate(system, edges, nodes, number, dt)

    train = [record(c.TRAIN_NODES, base + k) for k in range(c.TRAIN_GRAPHS)]
    train = [(e, c.add_noise(x, 0.01, base + k)) for k, (e, x) in enumerate(train)]
    models = {f"step{hops}": c.Step(train, hops, dt) for hops in (1, 2, 3)}
    limit = c.GROWTH_LIMIT
    critical = {name: c.critical_eigenvalue(m, limit) for name, m in models.items()}
    at_zero = {name: c.growth(m, 0.0) for name, m in models.items()}
    seen = max(c.largest_eigenvalue(c.laplacian(e, c.TRAIN_NODES)) for e, _ in train)
    rows = []
    for k, nodes in enumerate(SIZES):
        edges, truth = record(nodes, base + 200 + k)
        start = c.add_noise(truth, 0.01, base + 200 + k)[0]
        top = c.largest_eigenvalue(c.laplacian(edges, nodes))
        rows += [
            {
                "system": system,
                "family": family,
                "scale": scale,
                "seed": seed,
                "model": name,
                "nodes": nodes,
                "largest_eigenvalue": top,
                "critical_eigenvalue": critical[name],
                "training_eigenvalue": seen,
                "growth_at_zero": at_zero[name],
                "error": c.relative_error(model.forecast(start, edges), truth[1:]),
            }
            for name, model in models.items()
        ]
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    jobs = [
        (system, family, scale, seed)
        for system in c.SYSTEMS
        for family in ("hubs-2.1", "hubs-3.0")
        for scale in SCALES
        for seed in range(5)
    ]
    began = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        cells = pool.map(run_cell, jobs, chunksize=1)
    rows = [row for cell in cells for row in cell]
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    Path(__file__).with_name("results_critical.json").write_text(text + "\n")
    print(f"{len(rows)} forecasts in {time.perf_counter() - began:.0f} s")
    flags = [
        (r["largest_eigenvalue"] > r["critical_eigenvalue"], r["error"] > 1)
        for r in rows
    ]
    print("(beyond critical, failed):", {k: flags.count(k) for k in sorted(set(flags))})
    for system in c.SYSTEMS:
        for name in ("step1", "step2", "step3"):
            medians = [
                sorted(
                    {
                        r["critical_eigenvalue"]
                        for r in rows
                        if (r["system"], r["model"], r["scale"])
                        == (system, name, scale)
                    }
                )
                for scale in SCALES
            ]
            print(
                system,
                name,
                "median critical eigenvalue per interval",
                [round(m[len(m) // 2], 1) for m in medians],
            )


if __name__ == "__main__":
    main()
