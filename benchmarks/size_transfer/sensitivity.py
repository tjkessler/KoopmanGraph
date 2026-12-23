"""How much noise and how long a sampling interval does the local fit tolerate?

Repeats the setting ``embedded`` of ``topology.py`` for the rate models that are fitted
only at nodes whose neighbors were all recorded, on the four software networks. The
models are fitted at different sampling intervals, but all forecasts cover the same time,
20 of the original intervals. The linearized swing equation is included to separate the
effect of the sampling interval from that of the nonlinear coupling.

Run ``python benchmarks/size_transfer/sensitivity.py``.
"""

from __future__ import annotations

import json
import multiprocessing
import statistics
import warnings
from functools import partial
from pathlib import Path

import common as c
import numpy as np
import topology
import torch

# Noise level and multiple of the original sampling interval.
CASES = ((0.0, 1), (0.01, 1), (0.05, 1), (0.1, 1), (0.01, 0.5), (0.01, 2), (0.01, 4))
CASES += ((0.0, 2), (0.0, 4))
SYSTEMS = (*c.SYSTEMS, "linear swing")


def run_cell(job: tuple[str, str, int]) -> list[dict]:
    """Fit on pieces of one network under all conditions and test on the whole."""
    name, system, seed = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    edges = topology.load_networks()[name]
    size = int(edges.max()) + 1
    degree = np.bincount(edges[0], minlength=size)
    kind_of = system.removeprefix("linear ")
    base = 5_000_000 + 1000 * (10 * list(c.SYSTEMS).index(kind_of) + seed)
    original = c.SYSTEMS[kind_of]
    pieces = [topology.piece(edges, base + k) for k in range(c.TRAIN_GRAPHS)]
    clean: dict[float, np.ndarray] = {}
    truth = c.simulate(system, edges, size, base + 200, original)
    top = c.largest_eigenvalue(c.laplacian(edges, size))
    rows = []
    for noise, scale in CASES:
        dt = scale * original
        if scale not in clean:
            clean[scale] = c.simulate(system, edges, size, base, dt)
        whole = clean[scale]
        observed = []
        for k, (nodes, links) in enumerate(pieces):
            known = np.bincount(links[0], minlength=len(nodes))
            states = c.add_noise(whole[:, nodes], noise, base + k)
            observed.append(c.Observed(links, states, known == degree[nodes]))
        degrees = np.concatenate(
            [
                degree[nodes[part.complete]]
                for (nodes, _), part in zip(pieces, observed, strict=True)
            ]
        )
        start = c.add_noise(truth, noise, base + 200)[0]
        row = {
            "network": name,
            "system": system,
            "seed": seed,
            "noise": noise,
            "scale": scale,
            "median_degree": float(np.median(degrees)),
            "largest_degree": int(degrees.max()),
        }
        kinds = {"rate": c.LocalRate, "dissipative": c.LocalDissipative}
        if kind_of == "swing":
            kinds |= {"invariant": c.LocalInvariant, "kinematic": c.LocalKinematic}
            kinds["signed"] = c.LocalSigned
        for threshold in (0.02, 0.05, 0.1):
            kinds[f"sparse {threshold:g}"] = partial(c.LocalSparse, threshold=threshold)
        for label, kind in kinds.items():
            model = kind(observed, dt)
            if kind_of == "swing":
                row[f"{label}_mode"] = c.growing_mode(model, top)
                row[f"{label}_weights"] = model.rates().numpy().ravel().tolist()
            model.dt = original
            path = model.forecast(start, edges)
            row[f"{label}_error"] = c.relative_error(path, truth[1:])
            row[f"{label}_growth"] = c.growth(model, top)
        rows.append(row)
    return rows


def main() -> None:
    """Run every combination in parallel and write the record."""
    names = [n for n in topology.load_networks() if not n.startswith("IEEE")]
    jobs = [(n, s, k) for n in names for s in SYSTEMS for k in range(5)]
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        rows = [row for cell in pool.imap(run_cell, jobs) for row in cell]
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    Path(__file__).with_name("results_sensitivity.json").write_text(text + "\n")
    for system in SYSTEMS:
        for noise, scale in CASES:
            group = [
                r
                for r in rows
                if (r["system"], r["noise"], r["scale"]) == (system, noise, scale)
            ]
            cells = []
            for label in [k[:-6] for k in group[0] if k.endswith("_error")]:
                errors = [r[f"{label}_error"] for r in group]
                text = f"{label}: failed {sum(e > 1 for e in errors)}/{len(errors)}, "
                text += f"{statistics.median(errors):.2g} ({max(errors):.2g})"
                if f"{label}_mode" in group[0]:
                    kinds = [r[f"{label}_mode"] for r in group]
                    text += (
                        f" real {kinds.count('real')} osc {kinds.count('oscillating')}"
                    )
                cells.append(text)
            print(
                f"{system:10s} noise {noise:<5g} interval x{scale:<4g}",
                " | ".join(cells),
            )


if __name__ == "__main__":
    main()
