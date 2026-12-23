"""The same question on real network structure.

Training graphs are 64-node pieces of one real network, collected by random walks. The
models then forecast on the whole network. The dynamics are simulated, in two ways:
``isolated`` pieces are small networks of their own, without the links to the rest;
``embedded`` pieces are recorded while they are part of the whole network, and the links
to unobserved nodes are missing from the data. In the second case, three one-hop models
are also fitted only at nodes whose neighbors were all recorded (``local_...``). For
``circuit``, ``local_coupled`` is also told which channels are coupled.
``hidden hub`` is the same, but the node with the largest degree is never recorded. Networks: import
graphs of four Python packages, which have strong hubs, and the IEEE 118-bus power grid,
which has none.

Run ``python benchmarks/size_transfer/topology.py``.
"""

from __future__ import annotations

import json
import multiprocessing
import warnings
from pathlib import Path

import common as c
import numpy as np
import run as study
import torch

HERE = Path(__file__).parent


def load_networks() -> dict[str, np.ndarray]:
    """Return the edges of every network, both directions listed."""
    with np.load(HERE / "networks" / "imports.npz") as record:
        networks = {name: record[name].astype(np.int64) for name in record.files}
    path = HERE.parents[1] / "data" / "ieee118" / "topology.pt"
    grid = torch.load(path, weights_only=False)["edge_index"].numpy()
    pairs = np.unique(np.sort(grid[:, grid[0] != grid[1]], axis=0), axis=1)
    return networks | {"IEEE 118-bus": np.concatenate([pairs, pairs[::-1]], axis=1)}


def piece(
    edges: np.ndarray, seed: int, hidden: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return 64 nodes visited by a random walk with restarts, and their links.

    The walk may pass through ``hidden``, but this node is not returned.
    """
    rng = np.random.default_rng(seed)
    order = np.argsort(edges[0], kind="stable")
    ends = edges[1, order]
    first = np.searchsorted(edges[0, order], np.arange(edges.max() + 2))
    home = here = int(rng.integers(edges.max() + 1))
    if home == hidden:
        home = here = int(ends[first[home]])
    visited = {home: 0}
    while len(visited) < c.TRAIN_NODES:
        here = (
            home
            if rng.random() < 0.1
            else int(rng.choice(ends[first[here] : first[here + 1]]))
        )
        if here != hidden:
            visited.setdefault(here, len(visited))
    rank = np.full(edges.max() + 1, -1)
    rank[list(visited)] = list(visited.values())
    links = rank[edges]
    return np.array(list(visited)), links[:, (links >= 0).all(axis=0)]


def run_cell(job: tuple) -> dict:
    """Fit on pieces of one network and forecast on all of it."""
    name, system, seed, setting = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    edges, dt = load_networks()[name], c.SYSTEMS[system]
    base = 5_000_000 + 1000 * (10 * list(c.SYSTEMS).index(system) + seed)
    size = int(edges.max()) + 1
    hub = int(np.bincount(edges[0]).argmax())
    chosen: list[np.ndarray] = []

    def pieces(numbers: range) -> list[c.Observed]:
        """Record the states of several pieces without noise."""
        if setting != "isolated":
            whole = c.simulate(system, edges, size, numbers[0])
        recordings = []
        degree = np.bincount(edges[0], minlength=size)
        for number in numbers:
            nodes, links = piece(
                edges, number, hub if setting == "hidden hub" else None
            )
            chosen.append(nodes)
            known = np.bincount(links[0], minlength=len(nodes))
            if setting != "isolated":
                states = whole[:, nodes]
            else:
                states = c.simulate(system, links, c.TRAIN_NODES, number)
            recordings.append(c.Observed(links, states, known == degree[nodes]))
        return recordings

    first = range(base, base + c.TRAIN_GRAPHS)
    observed = [
        part._replace(states=c.add_noise(part.states, 0.01, number))
        for number, part in zip(first, pieces(first), strict=True)
    ]
    train = [(part.edges, part.states) for part in observed]
    held_out = pieces(range(base + 100, base + 103))
    models = study.fit_all(train, dt)
    recorded = chosen[: c.TRAIN_GRAPHS]
    whole_nodes = np.concatenate(
        [nodes[part.complete] for nodes, part in zip(recorded, observed, strict=True)]
    )
    if system == "swing":
        models["invariant"] = c.Invariant(
            train, dt, starts=(models["rate"].rates(), models["dissipative"].rates())
        )
        if len(whole_nodes) and setting != "isolated":
            models["local_invariant"] = c.LocalInvariant(observed, dt)
            models["local_kinematic"] = c.LocalKinematic(observed, dt)
    # Without any complete neighborhood, the local fits are not possible and are left out.
    if len(whole_nodes) and setting != "isolated":
        models |= {
            "local_step1": c.LocalStep(observed, dt),
            "local_implicit": c.LocalImplicit(observed, dt),
            "local_rate": c.LocalRate(observed, dt),
            "local_dissipative": c.LocalDissipative(observed, dt),
        }
        if system == "circuit":
            # Only the voltage of a node depends on its neighbors, and only on their voltage.
            coupled = [[True, False], [False, False]]
            models["local_coupled"] = c.LocalCoupled(observed, dt, coupled)
    truth = c.simulate(system, edges, int(edges.max()) + 1, base + 200)
    start = c.add_noise(truth, 0.01, base + 200)[0]
    top = c.largest_eigenvalue(c.laplacian(edges, truth.shape[1]))

    def validation(model: object) -> float:
        errors = []
        for k, (links, states, *_) in enumerate(held_out):
            begin = c.add_noise(states, 0.01, base + 100 + k)[0]
            errors.append(c.relative_error(model.forecast(begin, links), states[1:]))
        return float(np.mean(errors))

    if system in c.Exact.MATRICES:
        models["exact"] = c.Exact(system, dt)
    # Variance of each node over time, to see how much the largest hub moves.
    variance = truth[1:].var(axis=0).sum(axis=1)
    degree = np.bincount(edges[0], minlength=size)
    fitted_degree = int(degree[whole_nodes].max()) if len(whole_nodes) else 0
    training_degree = max(int(np.bincount(links[0]).max()) for links, _ in train)
    row = {
        "fitted_degree": fitted_degree,
        "hub_variance": float(variance[hub] / variance.mean()),
        "training_degree": training_degree,
        "network": name,
        "setting": setting,
        "distinct_nodes": len(np.unique(np.concatenate(recorded))),
        "pieces_with_hub": sum(int(hub in nodes) for nodes in recorded),
        "complete_nodes": len(np.unique(whole_nodes)),
        "complete_at_hub": len(
            np.intersect1d(whole_nodes, np.append(edges[1, edges[0] == hub], hub))
        ),
        "system": system,
        "seed": seed,
        "nodes": truth.shape[1],
        "links": edges.shape[1] // 2,
        "largest_degree": int(np.bincount(edges[0]).max()),
        "largest_eigenvalue": top,
        "training_eigenvalue": max(
            c.largest_eigenvalue(c.laplacian(e, c.TRAIN_NODES)) for e, _ in train
        ),
        "chosen_step": min(
            ("step1", "step2", "step3"), key=lambda m: validation(models[m])
        ),
    }
    for label, model in models.items():
        path = model.forecast(start, edges)
        row[f"{label}_error"] = c.relative_error(path, truth[1:])
        if "step" not in label:
            # The exact linearization is compared to the local fits, on the same nodes.
            local = label.startswith("local") or (
                label == "exact" and setting != "isolated"
            )
            limit = fitted_degree if local else training_degree
            groups = c.errors_by_degree(path, truth[1:], edges, limit)
            row |= {f"{label}_{group}": value for group, value in groups.items()}
        row[f"{label}_growth"] = c.growth(model, top)
        if "step" in label:
            row[f"{label}_critical"] = c.critical_eigenvalue(model, c.GROWTH_LIMIT)
    return row


def main() -> None:
    """Run every combination in parallel and write the record."""
    names = list(load_networks())
    jobs = [
        (name, system, seed, setting)
        for setting in ("isolated", "embedded", "hidden hub")
        for name in names
        for system in c.SYSTEMS
        for seed in range(5)
    ]
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    (HERE / "results_topology.json").write_text(text + "\n")
    for setting in ("isolated", "embedded", "hidden hub"):
        for name in names:
            for system in c.SYSTEMS:
                group = [
                    r
                    for r in rows
                    if (r["setting"], r["network"], r["system"])
                    == (setting, name, system)
                ]
                cells = [
                    f"step {np.median([r[r['chosen_step'] + '_error'] for r in group]):.2g}"
                ]
                for key in dict.fromkeys(k for r in group for k in r):
                    if key.endswith("_error") and not key.startswith("step"):
                        errors = [r[key] for r in group if key in r]
                        missing = f" ({len(errors)} fits)" if len(errors) < 5 else ""
                        cells.append(f"{key[:-6]} {np.median(errors):.2g}{missing}")
                print(setting, name, system, *cells)


if __name__ == "__main__":
    main()
