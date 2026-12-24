"""Forecast and spectrum accuracy on networks never seen in training.

Trains on short trajectories from small random graphs and tests on larger graphs
drawn from the same family. Two systems:

``linear``
    Damped rotations coupled by the normalized Laplacian. The exact network
    spectrum is known, so spectral error is measured as well.
``kuramoto``
    Phase oscillators with sinusoidal coupling, observed as
    ``(cos, sin, frequency)``. Nonlinear, no finite linear model is exact.

Every method gets the same data. Errors are relative squared errors of a
multi-step forecast from one snapshot, so predicting zero scores about 1.

Run ``python benchmarks/network_transfer/run.py`` for the published table (about
ten minutes on a laptop CPU) or add ``--quick`` for a check of a few seconds.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import erdos_renyi_graph, to_undirected

import koopman_graph
from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.baselines import DMDBaseline, GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.training import LossWeights

RHO, THETA, COUPLING = 0.95, 0.4, 0.2


def random_graph(num_nodes: int, seed: int) -> Tensor:
    """Return a connected undirected graph with mean degree near five."""
    torch.manual_seed(seed)
    ring = torch.arange(num_nodes)
    chain = torch.stack([ring, (ring + 1) % num_nodes])
    extra = erdos_renyi_graph(num_nodes, min(1.0, 3.0 / num_nodes))
    return to_undirected(torch.cat([chain, extra], dim=1))


def normalized_adjacency(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Return the dense symmetric normalized adjacency."""
    adjacency = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)
    adjacency[edge_index[0], edge_index[1]] = 1.0
    degree = adjacency.sum(1)
    return adjacency / torch.sqrt(degree[:, None] * degree[None])


def simulate_linear(num_nodes: int, steps: int, seed: int) -> GraphSnapshotSequence:
    """Simulate the coupled damped rotations."""
    edges = random_graph(num_nodes, seed)
    filt = normalized_adjacency(edges, num_nodes)
    cos, sin = math.cos(THETA), math.sin(THETA)
    rotation = RHO * torch.tensor([[cos, -sin], [sin, cos]], dtype=torch.float64)
    state = torch.randn(num_nodes, 2, dtype=torch.float64)
    states = [state]
    for _ in range(steps - 1):
        state = state @ rotation.T - COUPLING * (state - filt @ state)
        states.append(state)
    return GraphSnapshotSequence([Data(x=x.float(), edge_index=edges) for x in states])


def simulate_kuramoto(num_nodes: int, steps: int, seed: int) -> GraphSnapshotSequence:
    """Simulate degree-normalized Kuramoto oscillators with RK4."""
    edges = random_graph(num_nodes, seed)
    source, target = edges
    degree = torch.bincount(target, minlength=num_nodes).double()
    phase = 2 * math.pi * torch.rand(num_nodes, dtype=torch.float64)
    frequency = 1.0 + 0.3 * torch.randn(num_nodes, dtype=torch.float64)

    def velocity(angle: Tensor) -> Tensor:
        pull = torch.zeros_like(angle).index_add_(
            0, target, torch.sin(angle[source] - angle[target])
        )
        return frequency + pull / degree

    step, substeps = 0.2, 4
    states = []
    for _ in range(steps):
        states.append(torch.stack([phase.cos(), phase.sin(), frequency - 1.0], dim=1))
        for _ in range(substeps):
            h = step / substeps
            k1 = velocity(phase)
            k2 = velocity(phase + h / 2 * k1)
            k3 = velocity(phase + h / 2 * k2)
            k4 = velocity(phase + h * k3)
            phase = phase + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return GraphSnapshotSequence([Data(x=x.float(), edge_index=edges) for x in states])


def neural(koopman: str, **kwargs: object) -> Callable[..., object]:
    """Return a trainer for a GraphKoopmanModel with default settings."""

    def train(data: MultiTrajectory, seed: int, epochs: int) -> GraphKoopmanModel:
        channels = data[0][0].x.shape[1]
        torch.manual_seed(seed)
        model = GraphKoopmanModel(
            encoder=GNNEncoder(channels, 32, 16),
            decoder=GNNDecoder(16, 32, channels),
            latent_dim=16,
            time_step=1.0,
            koopman=koopman,
            koopman_parameterization=str(kwargs.get("parameterization", "dense")),
        )
        model.fit(
            data,
            epochs=epochs,
            lr=3e-3,
            max_grad_norm=1.0,
            loss_weights=kwargs.get("loss_weights"),
        )
        return model

    return train


METHODS: dict[str, Callable[..., object]] = {
    "GraphKoopman (graph K)": neural("graph"),
    "GraphKoopman (stable graph K)": neural("graph", parameterization="stable"),
    "GraphKoopman (per-node K)": neural("pernode"),
    "GraphKoopman (one-step loss only)": neural("graph", loss_weights=LossWeights()),
    "GraphDMD (linear)": lambda data, seed, epochs: GraphDMDBaseline(
        adjacency="symmetric"
    ).fit(data),
    "GraphDMD (quadratic)": lambda data, seed, epochs: GraphDMDBaseline(
        adjacency="symmetric", dictionary="quadratic"
    ).fit(data),
}


def relative_error(predictions: Tensor, truth: Tensor) -> float:
    """Return the squared error relative to the squared signal."""
    if not torch.isfinite(predictions).all():
        return math.inf
    return float(((predictions - truth) ** 2).sum() / (truth**2).sum())


def forecast_error(model: object, sequence: GraphSnapshotSequence) -> float:
    """Return the relative error of a full-length forecast from snapshot 0.

    Only the two state variables count. The third channel of the oscillators is their
    natural frequency, which never changes and is given to every model.
    """
    steps = sequence.num_timesteps - 1
    truth = torch.stack([sequence[t].x[:, :2] for t in range(1, steps + 1)])
    forecast = torch.stack([g.x[:, :2] for g in model.predict(sequence[0], steps)])
    return relative_error(forecast, truth)


def same_network_errors(
    simulate: Callable[[int, int, int], GraphSnapshotSequence],
    settings: dict[str, int],
    transferred: MultiTrajectory,
) -> dict[str, dict[str, object]]:
    """Fit on a recording of a network and forecast how that recording continues.

    Plain DMD has one large matrix for one network, so this is the only setting in which
    it can compete.
    """
    split = settings["train_snapshots"]
    models: dict[str, Callable[[GraphSnapshotSequence], object]] = {
        "plain DMD": lambda own: DMDBaseline().fit(own),
        "GraphDMD (linear)": lambda own: GraphDMDBaseline(
            adjacency="symmetric"
        ).fit(own),
        "GraphDMD (quadratic)": lambda own: GraphDMDBaseline(
            adjacency="symmetric", dictionary="quadratic"
        ).fit(own),
        "GraphDMD (quadratic), fitted on other networks": lambda own: GraphDMDBaseline(
            adjacency="symmetric", dictionary="quadratic"
        ).fit(transferred),
    }
    errors: dict[str, list[float]] = {name: [] for name in models}
    for network in range(settings["own_graphs"]):
        own = simulate(
            settings["train_nodes"], settings["test_snapshots"], 20_000 + network
        )
        tail = own.slice(split - 1, own.num_timesteps)
        for name, train in models.items():
            errors[name].append(forecast_error(train(own.slice(0, split)), tail))
    return {name: {"forecast": summarize(values)} for name, values in errors.items()}


def spectral_error(model: object, sequence: GraphSnapshotSequence) -> float:
    """Return the mean distance from each true eigenvalue to a learned one."""
    num_nodes = sequence.num_nodes
    mu = torch.linalg.eigvalsh(normalized_adjacency(sequence.edge_index, num_nodes))
    real = RHO * math.cos(THETA) - COUPLING * (1 - mu)
    exact = torch.complex(real, torch.full_like(mu, RHO * math.sin(THETA)))
    if getattr(model, "koopman_kind", "graph") == "pernode":
        learned = model.spectrum().eigenvalues
    else:
        learned = model.spectrum(
            edge_index=sequence.edge_index, num_nodes=num_nodes
        ).eigenvalues
    learned = learned.detach().to(torch.complex128)
    return float((exact[:, None] - learned[None]).abs().min(dim=1).values.mean())


def summarize(values: list[float]) -> dict[str, object]:
    """Return the median, the range, and the value of every seed."""
    ordered = sorted(values)
    return {
        "median": statistics.median(values),
        "min": ordered[0],
        "max": ordered[-1],
        "seeds": values,
    }


def run(quick: bool) -> dict[str, object]:
    """Run every system, method, and seed."""
    settings = {
        "train_graphs": 4 if quick else 8,
        "train_nodes": 15,
        "train_snapshots": 12,
        "test_graphs": 2 if quick else 5,
        "test_nodes": 60,
        "test_snapshots": 21,
        "own_graphs": 3 if quick else 10,
        "epochs": 30 if quick else 400,
        "seeds": 1 if quick else 5,
    }
    results: dict[str, object] = {}
    for system, simulate in (
        ("linear", simulate_linear),
        ("kuramoto", simulate_kuramoto),
    ):
        table: dict[str, dict[str, object]] = {}
        held_out = [
            simulate(settings["test_nodes"], settings["test_snapshots"], 10_000 + g)
            for g in range(settings["test_graphs"])
        ]
        hold = [
            relative_error(
                s[0].x[:, :2].expand(s.num_timesteps - 1, -1, -1),
                torch.stack([s[t].x[:, :2] for t in range(1, s.num_timesteps)]),
            )
            for s in held_out
        ]
        table["Hold-last"] = {"forecast": summarize([sum(hold) / len(hold)])}
        for name, train in METHODS.items():
            errors, spectra, seconds = [], [], []
            for seed in range(settings["seeds"]):
                data = MultiTrajectory(
                    [
                        simulate(
                            settings["train_nodes"],
                            settings["train_snapshots"],
                            100 * seed + g,
                        )
                        for g in range(settings["train_graphs"])
                    ]
                )
                started = time.perf_counter()
                model = train(data, seed, settings["epochs"])
                seconds.append(time.perf_counter() - started)
                scores = [forecast_error(model, s) for s in held_out]
                errors.append(sum(scores) / len(scores))
                if system == "linear":
                    spectra.append(
                        sum(spectral_error(model, s) for s in held_out) / len(held_out)
                    )
            row: dict[str, object] = {
                "forecast": summarize(errors),
                "fit_seconds": round(sum(seconds) / len(seconds), 2),
            }
            if spectra:
                row["spectrum"] = summarize(spectra)
            table[name] = row
            print(
                f"{system:9s} {name:34s} forecast {row['forecast']['median']:.3g}"
                + (f"  spectrum {row['spectrum']['median']:.3g}" if spectra else ""),
                flush=True,
            )
        others = MultiTrajectory(
            [
                simulate(settings["train_nodes"], settings["train_snapshots"], g)
                for g in range(settings["train_graphs"])
            ]
        )
        own = same_network_errors(simulate, settings, others)
        for name, row in own.items():
            table[f"Same network: {name}"] = row
            print(
                f"{system:9s} same network, {name:46s} "
                f"forecast {row['forecast']['median']:.3g}",
                flush=True,
            )
        results[system] = table
    return {
        "settings": settings,
        "results": results,
        "environment": {
            "koopman_graph": koopman_graph.__version__,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
    }


def main() -> None:
    """Parse arguments, run the benchmark, and write the JSON record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")
    record = run(arguments.quick)
    default = Path(__file__).with_name(
        "quick.json" if arguments.quick else "results.json"
    )
    path = arguments.out or default
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
