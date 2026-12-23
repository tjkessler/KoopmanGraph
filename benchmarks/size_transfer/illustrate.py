"""Data behind the figures that show single networks, forecasts, and fitted models.

The other scripts record errors only. This one repeats a few of their fits and keeps what
a picture needs: states over time, errors of single nodes, spectra, fitted factors, and a
drawing of every network. Each repeated fit is compared to the error in
``results_topology.json``, so that the pictures show the cases that the paper counts.

Run ``python benchmarks/size_transfer/illustrate.py`` after ``topology.py``. It writes
``illustration.npz``.
"""

from __future__ import annotations

import json
import multiprocessing
import warnings
from pathlib import Path

import common as c
import networkx as nx
import neural
import numpy as np
import run as study
import topology
import torch

HERE = Path(__file__).parent
HUBS = ("torch", "sympy", "torch-geometric", "scipy")
SEEDS = range(5)
EXAMPLE = "torch-geometric"


def full_name(short: str) -> str:
    """Return the recorded name of a network, which includes the version."""
    return next(n for n in topology.load_networks() if n.split()[0] == short)


def local_case(job: tuple[str, str, int]) -> dict[str, np.ndarray]:
    """Repeat the local fits of one case of ``topology.py`` and keep the forecasts."""
    short, system, seed = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    name = full_name(short)
    edges, dt = topology.load_networks()[name], c.SYSTEMS[system]
    size, degree = int(edges.max()) + 1, np.bincount(edges[0])
    base = 5_000_000 + 1000 * (10 * list(c.SYSTEMS).index(system) + seed)
    whole = c.simulate(system, edges, size, base)
    observed, chosen = [], []
    for number in range(base, base + c.TRAIN_GRAPHS):
        nodes, links = topology.piece(edges, number)
        known = np.bincount(links[0], minlength=len(nodes))
        states = c.add_noise(whole[:, nodes], 0.01, number)
        observed.append(c.Observed(links, states, known == degree[nodes]))
        chosen.append(nodes)
    models = {
        "step1": c.LocalStep(observed, dt),
        "rate": c.LocalRate(observed, dt),
        "dissipative": c.LocalDissipative(observed, dt),
    }
    truth = c.simulate(system, edges, size, base + 200)
    start = c.add_noise(truth, 0.01, base + 200)[0]
    record = next(
        r
        for r in json.loads((HERE / "results_topology.json").read_text())
        if (r["network"], r["system"], r["seed"], r["setting"])
        == (name, system, seed, "embedded")
    )
    kept = {"degree": degree, "truth": truth, "start": start}
    kept["recorded"] = np.isin(np.arange(size), np.concatenate(chosen))
    whole_nodes = [n[part.complete] for n, part in zip(chosen, observed, strict=True)]
    kept["complete"] = np.isin(np.arange(size), np.concatenate(whole_nodes))
    kept["pieces"] = np.stack(chosen)
    if system in c.Exact.MATRICES:
        models["exact"] = c.Exact(system, dt)
    for label, model in models.items():
        path = model.forecast(start, edges)
        error = c.relative_error(path, truth[1:])
        stored = record["exact_error" if label == "exact" else f"local_{label}_error"]
        if stored is None or not np.isfinite(error):
            same = stored is None and not np.isfinite(error)
        else:
            same = abs(np.log(error / stored)) < 1e-3
        if not same:
            print(f"differs from the record: {job} {label} {error} {stored}")
        kept[label] = path
        if label != "step1":
            kept[f"{label}_rates"] = model.rates().numpy()
    return kept


def fitted_factors(system: str, grid: np.ndarray) -> dict[str, np.ndarray]:
    """Repeat the first fit of ``run.py`` for a system and evaluate its factors.

    A scalar factor is kept with its sign, otherwise the spectral radius is kept.
    """
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    base, dt = 10_000 * list(c.SYSTEMS).index(system), c.SYSTEMS[system]
    train = []
    for number in range(base, base + c.TRAIN_GRAPHS):
        edges = c.make_graph("hubs-2.1", c.TRAIN_NODES, number)
        states = c.simulate(system, edges, c.TRAIN_NODES, number)
        train.append((edges, c.add_noise(states, 0.01, number)))
    models = study.fit_all(train, dt)
    record = next(
        r
        for r in json.loads((HERE / "results.json").read_text())
        if (r["system"], r["family"], r["seed"], r["noise"])
        == (system, "hubs-2.1", 0, 0.01)
    )
    if system in c.Exact.MATRICES:
        models["exact"] = c.Exact(system, dt)
    kept = {f"training_{system}": np.array(record["training_eigenvalue"])}
    for label, model in models.items():
        maps = model.factor(grid)
        kept[f"factor_{system}_{label}"] = (
            maps[:, 0, 0]
            if maps.shape[-1] == 1
            else np.abs(np.linalg.eigvals(maps)).max(axis=1)
        )
        if label.startswith("step"):
            limit = c.critical_eigenvalue(model, c.GROWTH_LIMIT)
            kept[f"critical_{system}_{label}"] = np.array(limit)
            if abs(limit / record[f"{label}_critical"] - 1) > 1e-6:
                print(f"differs from the record: {system} {label} critical {limit}")
    return kept


def neural_case(nodes: int) -> dict[str, np.ndarray]:
    """Repeat a rate network of ``neural.py`` for transport and keep errors of nodes."""
    torch.set_num_threads(1)
    system, seed = "transport", 0
    base = 9_000_000 + 1000 * (10 * neural.SYSTEMS.index(system) + seed)
    data = []
    for number in range(base, base + c.TRAIN_GRAPHS):
        edges = c.make_graph("hubs-2.1", c.TRAIN_NODES, number)
        data.append((edges, neural.simulate(system, edges, c.TRAIN_NODES, number)))
    number = base + 200 + neural.FINE_SIZES.index(nodes)
    edges = c.make_graph("hubs-2.1", nodes, number)
    truth = neural.simulate(system, edges, nodes, number)
    net = neural.train(data, seed, 800, **neural.VARIANTS["rate"])
    hub = int(np.bincount(edges[0]).max())
    substeps = max(2, int(np.ceil(neural.DT * 2 * hub / 1.5)))
    x, links, path = torch.tensor(truth[:1]).float(), torch.tensor(edges.copy()), []
    with torch.no_grad():
        for _ in range(c.STEPS):
            x = neural.advance(net, x, links, substeps)
            path.append(x[0].double().numpy())
    forecast = np.stack(path)
    error = c.relative_error(forecast, truth[1:])
    stored = next(
        r["error"]
        for r in json.loads((HERE / "results_fine.json").read_text())
        if (r["system"], r["model"], r["seed"], r["nodes"])
        == (system, "rate", seed, nodes)
    )
    if abs(np.log(error / stored)) > 0.02:
        print(f"differs from the record: neural, error {error}, recorded {stored}")
    highest = max(float(states.max()) for _, states in data)
    return {
        "neural_state": truth.max(axis=(0, 2)) / highest,
        "neural_error": np.square(forecast - truth[1:]).sum(axis=(0, 2)),
        "neural_spread": np.array(((truth[1:] - truth[1:].mean()) ** 2).sum() / nodes),
    }


def layout(name: str) -> np.ndarray:
    """Return positions that place linked nodes close to each other."""
    edges = topology.load_networks()[name]
    graph = nx.Graph()
    graph.add_nodes_from(range(int(edges.max()) + 1))
    graph.add_edges_from(edges.T[edges[0] < edges[1]].tolist())
    spacing = 1.6 / np.sqrt(len(graph))
    places = nx.spring_layout(graph, seed=1, iterations=150, k=spacing)
    return np.array([places[node] for node in range(len(graph))])


def spectrum(nodes: int) -> np.ndarray:
    """Return the Laplacian eigenvalues of graphs with strong hubs.

    For 64 nodes, these are the eight training graphs behind ``fitted_factors``.
    """
    numbers = range(c.TRAIN_GRAPHS) if nodes == c.TRAIN_NODES else [200 + nodes]
    return np.concatenate(
        [
            np.linalg.eigvalsh(
                c.laplacian(c.make_graph("hubs-2.1", nodes, k), nodes).toarray()
            )
            for k in numbers
        ]
    )


def main() -> None:
    """Run everything in parallel and write one compressed file."""
    grid = np.concatenate([[0.0], np.geomspace(0.5, 3000, 1500)])
    jobs = [(name, "swing", seed) for name in HUBS for seed in SEEDS]
    names = list(topology.load_networks())
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        cases = pool.map_async(local_case, jobs, chunksize=1)
        factors = pool.starmap_async(
            fitted_factors, [(s, grid) for s in ("diffusion", "swing")], chunksize=1
        )
        places = pool.map_async(layout, names, chunksize=1)
        spectra = pool.map_async(spectrum, (64, 1024, 4096), chunksize=1)
        network = pool.apply_async(neural_case, (4096,))
        cases, factors = cases.get(), factors.get()
        places, spectra, network = places.get(), spectra.get(), network.get()
    kept = {"grid": grid} | factors[0] | factors[1] | network
    kept |= {
        f"layout_{name.split()[0]}": p for name, p in zip(names, places, strict=True)
    }
    kept |= {f"spectrum_{n}": v for n, v in zip((64, 1024, 4096), spectra, strict=True)}
    # Whole forecasts of one case, the first channel (angle) only.
    example = cases[jobs.index((EXAMPLE, "swing", 0))]
    for label in ("truth", "step1", "dissipative"):
        kept[f"example_{label}"] = example[label][..., 0]
    kept["example_start"] = example["start"][:, 0]
    kept |= {
        f"example_{key}": example[key] for key in ("recorded", "complete", "pieces")
    }
    # A drawing of the piece shown in the figure on partial recordings.
    nodes = example["pieces"][0]
    links = topology.load_networks()[full_name(EXAMPLE)]
    links = links[:, np.isin(links, nodes).all(axis=0)]
    graph = nx.Graph()
    graph.add_nodes_from(nodes.tolist())
    graph.add_edges_from(links.T.tolist())
    places = nx.kamada_kawai_layout(graph)
    kept["piece_layout"] = np.array([places[node] for node in nodes.tolist()])
    # Errors of single nodes and fitted generators of all cases.
    for (name, _, seed), case in zip(jobs, cases, strict=True):
        truth = case["truth"][1:]
        kept[f"nodes_{name}_{seed}_degree"] = case["degree"]
        kept[f"nodes_{name}_{seed}_fitted"] = np.array(
            case["degree"][case["complete"]].max()
        )
        # Sums over time give the variance within any group of nodes, as in ``common.py``.
        kept[f"nodes_{name}_{seed}_sum"] = truth.sum(axis=0)
        kept[f"nodes_{name}_{seed}_square"] = (truth**2).sum(axis=0)
        for label in ("dissipative", "exact"):
            gap = ((case[label] - truth) ** 2).sum((0, 2))
            kept[f"nodes_{name}_{seed}_{label}"] = gap
        for label in ("rate", "dissipative", "exact"):
            kept[f"rates_{name}_{seed}_{label}"] = case[f"{label}_rates"]
    small = {
        key: value.astype(np.float32) if value.dtype == np.float64 else value
        for key, value in kept.items()
        if not key.startswith(("rates", "nodes"))
    }
    small |= {
        key: value for key, value in kept.items() if key.startswith(("rates", "nodes"))
    }
    np.savez_compressed(HERE / "illustration.npz", **small)


if __name__ == "__main__":
    main()
