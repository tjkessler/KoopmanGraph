"""Fit a rule for coupled circuits on some wirings and forecast another one.

The data are 28 electronic Rossler oscillators in 20 wirings (Vera-Avila et al., 2019),
Zenodo record 3521009, CC BY 4.0. Four of the archives are used, ``R1.7z`` to ``R4.7z``
(1 GB each), and ``Structure.zip``. One of the three voltages of each circuit was
recorded, 30,000 readings with about 26 per cycle.

Run ``python benchmarks/measured_networks/circuits.py FOLDER`` with the folder of the
archives. The first run extracts twelve coupling strengths into ``FOLDER/converted``. It
needs ``bsdtar``, which reads 7z files.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from common import as_edges, rms, write

from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence

NETWORKS = (1, 2, 3, 4)
STRENGTHS = (0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100)
REPEATS = (1, 2, 3)
CIRCUITS = 28
EVERY = 2  # keeps 13 readings per cycle
LENGTH = 2500  # readings per recording for the fit
HORIZONS = {
    "quarter cycle": 3,
    "half cycle": 6,
    "one cycle": 13,
    "two cycles": 26,
}
STARTS = 60
# The same for all variants, so that they differ in the wiring only. Eight readings
# cover more than half a cycle, and stand for the two voltages that were not recorded.
SETTINGS: dict[str, Any] = {
    "adjacency": "laplacian",
    "filter_degree": 1,
    "delays": 8,
    "dictionary": "quadratic",
    "ridge": 1e-6,
}


def convert(folder: Path) -> None:
    """Extract the chosen recordings from the archives."""
    target = folder / "converted"
    target.mkdir(exist_ok=True)
    for network in NETWORKS:
        path = target / f"R{network}.npz"
        if path.exists():
            continue
        wanted = [f"*ST_{strength}_*.dat" for strength in STRENGTHS]
        with tempfile.TemporaryDirectory(dir=target) as place:
            subprocess.run(
                ["bsdtar", "-xf", str(folder / f"R{network}.7z"), "-C", place]
                + [part for name in wanted for part in ("--include", name)],
                check=True,
            )
            found = {
                file.stem: np.loadtxt(file, dtype=np.float32)
                for file in sorted(Path(place).rglob("ST_*.dat"))
            }
        np.savez(path, **found)


def wiring(folder: Path, network: int) -> torch.Tensor:
    """Read which circuits are connected."""
    with zipfile.ZipFile(folder / "Structure.zip") as archive:
        name = next(n for n in archive.namelist() if n.endswith(f"Net_{network}.dat"))
        pairs = np.loadtxt(archive.read(name).decode().splitlines(), dtype=int) - 1
    links = {(int(a), int(b)) for a, b in pairs} | {(int(b), int(a)) for a, b in pairs}
    return as_edges(sorted(links))


def rewired(edges: torch.Tensor, seed: int) -> torch.Tensor:
    """Exchange partners at random, so that every circuit keeps its number of links."""
    graph = nx.Graph([(a, b) for a, b in edges.T.tolist() if a < b])
    nx.double_edge_swap(graph, nswap=400, max_tries=100_000, seed=seed)
    return as_edges(sorted([*graph.edges, *((b, a) for a, b in graph.edges)]))


def sequence(readings: np.ndarray, edges: torch.Tensor) -> GraphSnapshotSequence:
    """Build a sequence from thinned readings."""
    return GraphSnapshotSequence.from_arrays(
        readings[..., None], edges, dtype=torch.float64
    )


def errors(
    model: GraphDMDBaseline, data: np.ndarray, edges: torch.Tensor
) -> list[float]:
    """Return errors at the horizons, relative to the spread of the readings.

    All forecasts run side by side in one graph.
    """
    steps, window = max(HORIZONS.values()), SETTINGS["delays"]
    begin = np.linspace(window - 1, len(data) - steps - 1, STARTS).round().astype(int)
    many = torch.cat([edges + CIRCUITS * k for k in range(STARTS)], dim=1)

    def snapshot(shift: int) -> Any:
        values = data[begin + shift].reshape(1, -1)
        return sequence(np.repeat(values, 2, axis=0), many)[0]

    history = [snapshot(-k) for k in range(model.delays - 1, 0, -1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forecast = model.predict(snapshot(0), steps, history=history)
    spread = float(data.std())
    return [
        rms(forecast[step - 1].x[:, 0].numpy() - data[begin + step].reshape(-1))
        / spread
        for step in HORIZONS.values()
    ]


def main(folder: Path) -> None:
    """Hold out one wiring after the other at every coupling strength."""
    convert(folder)
    edges = {network: wiring(folder, network) for network in NETWORKS}
    wrong = {
        (network, seed): rewired(edges[network], 10 * network + seed)
        for network in NETWORKS
        for seed in range(3)
    }
    store = {n: np.load(folder / "converted" / f"R{n}.npz") for n in NETWORKS}
    record: dict[str, Any] = {
        "settings": SETTINGS,
        "horizons": list(HORIZONS),
        "strengths": {},
    }
    for strength in STRENGTHS:
        data = {
            (n, r): store[n][f"ST_{strength}_{r}"][::EVERY].astype(np.float64)
            for n in NETWORKS
            for r in REPEATS
        }
        rows: dict[str, dict[int, list[float]]] = {}
        for held_out in NETWORKS:
            others = [n for n in NETWORKS if n != held_out]

            def run(
                graphs: dict[int, torch.Tensor],
                fitted_on: list[tuple[int, int]],
                tested_on: tuple[int, ...] = REPEATS,
                held_out: int = held_out,
                data: dict[tuple[int, int], np.ndarray] = data,
                **changes: Any,
            ) -> list[float]:
                train = [sequence(data[n, r][:LENGTH], graphs[n]) for n, r in fitted_on]
                model = GraphDMDBaseline(**{**SETTINGS, **changes}).fit(train)
                found = [
                    errors(model, data[held_out, r][LENGTH:], graphs[held_out])
                    for r in tested_on
                ]
                return np.mean(found, axis=0).tolist()

            away = [(n, r) for n in others for r in REPEATS]
            rows.setdefault("true wiring", {})[held_out] = run(edges, away)
            rows.setdefault("no wiring", {})[held_out] = run(
                edges, away, filter_degree=0
            )
            shuffled = [
                run({n: wrong[n, seed] for n in NETWORKS}, away) for seed in range(3)
            ]
            rows.setdefault("wrong wiring (mean of 3)", {})[held_out] = np.mean(
                shuffled, axis=0
            ).tolist()
            own = [(held_out, r) for r in REPEATS]
            rows.setdefault("fitted to the network itself", {})[held_out] = run(
                edges, own
            )
        record["strengths"][strength] = rows
        quarter = {name: np.array(list(v.values()))[:, 0] for name, v in rows.items()}
        gain = 1 - quarter["true wiring"] / np.minimum(
            quarter["no wiring"], quarter["wrong wiring (mean of 3)"]
        )
        print(
            f"strength {strength:3d}: "
            + "; ".join(f"{name} {v.mean():.3f}" for name, v in quarter.items())
            + f"; gain on each network {np.round(100 * gain, 1).tolist()} %",
            flush=True,
        )
    write("results_circuits.json", record)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
