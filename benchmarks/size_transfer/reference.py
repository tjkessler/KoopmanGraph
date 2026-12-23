"""Checks of the data: accuracy of the reference, random graphs, and slope of the sine.

The test simulations on the two real networks with the largest hubs are repeated with
steps that are four times smaller, for every system and seed. The error of the reference
is relative to the variance of the states, for all nodes and for the largest hub. In
addition, the mean degree and the number of parts are counted for random graphs with the
seeds of ``run.py``. For the swing equation and the further seeds of ``baselines.py``, the
last part gives the slope of a linear fit of the summed sine to the summed angle
differences at the nodes used for the local fit. It explains why some fits underestimate
the coupling.

Run ``python benchmarks/size_transfer/reference.py``.
"""

from __future__ import annotations

import json
import math
import multiprocessing
from pathlib import Path
from unittest import mock

import common as c
import numpy as np
import topology
from scipy.sparse.csgraph import connected_components

NAMES = ("torch 2.13.0", "sympy 1.14.0")
SETTINGS = ("embedded", "hidden hub")


def compare(job: tuple[str, str, int]) -> dict:
    """Repeat one test simulation with four times smaller steps."""
    name, system, seed = job
    edges = topology.load_networks()[name]
    size = int(edges.max()) + 1
    number = 5_000_200 + 1000 * (10 * list(c.SYSTEMS).index(system) + seed)
    plain = c.integrate

    def finer(velocity, state, dt, fastest, steps):  # noqa: ANN001, ANN202
        count = max(10, math.ceil(dt * fastest))
        return plain(velocity, state, dt, 4 * count / dt * (1 - 1e-9), steps)

    states = c.simulate(system, edges, size, number)[1:]
    with mock.patch.object(c, "integrate", finer):
        better = c.simulate(system, edges, size, number)[1:]
    hub = [int(np.bincount(edges[0]).argmax())]
    return {
        "network": name,
        "system": system,
        "seed": seed,
        "error": c.relative_error(states, better),
        "hub": c.relative_error(states[:, hub], better[:, hub]),
    }


def count(job: tuple[str, int]) -> dict:
    """Describe the random graphs of one family and size."""
    family, nodes = job
    degrees, parts = [], []
    for system in range(5):
        for seed in range(5):
            base = 1000 * (10 * system + seed)
            numbers = range(base, base + 8) if nodes == 64 else [base + 203]
            for number in numbers:
                edges = c.make_graph(family, nodes, number)
                lap = c.laplacian(edges, nodes)
                degrees.append(edges.shape[1] / nodes)
                parts.append(int(connected_components(lap)[0]))
    return {
        "family": family,
        "nodes": nodes,
        "graphs": len(degrees),
        "mean_degree": float(np.mean(degrees)),
        "connected": sum(n == 1 for n in parts),
    }


def slope(job: tuple[str, str, int]) -> dict:
    """Fit a line to the coupling of the swing equation at nodes used for the local fit."""
    name, setting, seed = job
    edges = topology.load_networks()[name]
    size = int(edges.max()) + 1
    degree = np.bincount(edges[0], minlength=size)
    hidden = int(degree.argmax()) if setting == "hidden hub" else None
    base = 6_000_000 + 1000 * seed
    whole = c.simulate("swing", edges, size, base)[..., 0]
    above = below = largest = 0.0
    for number in range(base, base + c.TRAIN_GRAPHS):
        nodes, links = topology.piece(edges, number, hidden)
        complete = np.bincount(links[0], minlength=len(nodes)) == degree[nodes]
        for node in np.flatnonzero(complete):
            near = nodes[links[1][links[0] == node]]
            gap = whole[:, near] - whole[:, [nodes[node]]]
            bent, straight = np.sin(gap).sum(axis=1), gap.sum(axis=1)
            above += (bent * straight).sum()
            below += (straight * straight).sum()
            largest = max(largest, float(np.abs(gap).max()))
    return {
        "network": name,
        "setting": setting,
        "seed": seed,
        "slope": float(above / below),
        "largest_difference": largest,
    }


def main() -> None:
    """Run both parts and write the record."""
    jobs = [(n, s, k) for n in NAMES for s in c.SYSTEMS for k in range(5)]
    families = [f"hubs-{g}" for g in ("2.1", "2.5", "3.0", "3.9")] + ["mesh"]
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        rows = pool.map(compare, jobs, chunksize=1)
        graphs = pool.map(count, [(f, n) for f in families for n in (64, 4096)])
        names = [n for n in topology.load_networks() if not n.startswith("IEEE")]
        slopes = pool.map(
            slope,
            [(n, s, k) for n in names for s in SETTINGS for k in range(5, 30)],
            chunksize=1,
        )
    record = {"reference": rows, "graphs": graphs, "slopes": slopes}
    text = json.dumps(record, indent=0)
    Path(__file__).with_name("results_reference.json").write_text(text + "\n")
    for system in c.SYSTEMS:
        group = [r for r in rows if r["system"] == system]
        worst = [max(r[key] for r in group) for key in ("error", "hub")]
        print(f"{system:10s} largest error {worst[0]:.2g}, at the hub {worst[1]:.2g}")
    for row in graphs:
        print(row)


if __name__ == "__main__":
    main()
