"""Training objective, transfer error, long rollouts, and trust diagnostics.

Uses the systems and settings of ``benchmarks/network_transfer/run.py``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from style import INK, LEAST_SQUARES, MUTED, NEURAL, OTHER, REFERENCE, plt, save

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "network_transfer")
)
import run as benchmark  # noqa: E402

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel  # noqa: E402
from koopman_graph.data import MultiTrajectory  # noqa: E402
from koopman_graph.training import LossWeights  # noqa: E402

DEFAULT = "GraphKoopman (graph K)"
STABLE = "GraphKoopman (stable graph K)"
LINEAR = "GraphDMD (linear)"
QUADRATIC = "GraphDMD (quadratic)"
EPOCHS = 400


def fit(system: str, method: str, seed: int = 0) -> object:
    """Train one benchmark method."""
    simulate = getattr(benchmark, f"simulate_{system}")
    data = MultiTrajectory([simulate(15, 12, 100 * seed + g) for g in range(8)])
    return benchmark.METHODS[method](data, seed, EPOCHS)


def held_out(system: str, steps: int) -> list:
    """Return the five unseen 60-node networks."""
    simulate = getattr(benchmark, f"simulate_{system}")
    return [simulate(60, steps + 1, 10_000 + g) for g in range(5)]


def errors(model: object, sequence: object, steps: int) -> np.ndarray:
    """Return the relative squared error at every step."""
    # The third channel of the oscillators is their known, constant frequency.
    truth = torch.stack([sequence[t].x[:, :2] for t in range(1, steps + 1)])
    forecast = torch.stack([g.x[:, :2] for g in model.predict(sequence[0], steps)])
    error = ((forecast - truth) ** 2).sum((1, 2)) / (truth**2).sum((1, 2))
    return error.detach().numpy()


def spectra() -> None:
    """Draw the eigenvalues that each training objective finds.

    The latent dimension equals the true one, so every learned eigenvalue has an
    exact counterpart. Only the objective differs between the first two panels.
    """
    sequence = held_out("linear", 1)[0]
    mu = np.linalg.eigvalsh(
        benchmark.normalized_adjacency(sequence.edge_index, 60).numpy()
    )
    exact = benchmark.RHO * np.cos(benchmark.THETA) - benchmark.COUPLING * (1 - mu)
    height = benchmark.RHO * np.sin(benchmark.THETA)
    data = MultiTrajectory([benchmark.simulate_linear(15, 12, g) for g in range(8)])

    def neural(seed: int, loss_weights: LossWeights | None) -> object:
        torch.manual_seed(seed)
        model = GraphKoopmanModel(
            encoder=GNNEncoder(2, 32, 2),
            decoder=GNNDecoder(2, 32, 2),
            latent_dim=2,
            time_step=1.0,
            koopman="graph",
        )
        model.fit(
            data, epochs=EPOCHS, lr=3e-3, max_grad_norm=1.0, loss_weights=loss_weights
        )
        return model

    seeds = range(3)
    panels = (
        (
            "Trained on one-step error",
            [neural(s, LossWeights()) for s in seeds],
            NEURAL,
        ),
        ("Default training", [neural(s, None) for s in seeds], NEURAL),
        ("Least squares", [benchmark.METHODS[LINEAR](data, 0, 0)], LEAST_SQUARES),
    )
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.15, wspace=0.08)
    angle = np.linspace(-np.pi / 2, np.pi / 2, 400)
    for panel, (title, models, color) in zip(axes, panels, strict=True):
        panel.plot(np.cos(angle), np.sin(angle), color="#c2c2c2", lw=1.2, zorder=0)
        for sign in (1, -1):
            panel.plot(
                [exact.min(), exact.max()],
                [sign * height] * 2,
                color=INK,
                lw=7,
                alpha=0.9,
                zorder=1,
            )
        for model, marker in zip(models, ("o", "^", "s"), strict=False):
            values = model.spectrum(
                edge_index=sequence.edge_index, num_nodes=60
            ).eigenvalues
            values = values.detach().numpy()
            values = values[
                np.abs(values.imag) + np.abs(values.real - 1) > 1e-6
            ]  # drop the constant
            panel.scatter(
                values.real,
                values.imag,
                s=13,
                marker=marker,
                color=color,
                lw=0,
                zorder=2,
            )
        panel.set_title(title)
        panel.set_aspect("equal")
        panel.set_xlim(0.0, 1.32)
        panel.set_ylim(-0.56, 0.56)
        panel.set_xlabel("real part of the eigenvalue")
    axes[0].set_ylabel("imaginary part")
    axes[0].text(0.05, height, "exact", va="center", fontweight="bold")
    axes[0].annotate(
        "",
        (exact.min() - 0.01, height),
        (0.24, height),
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 1},
    )
    axes[2].text(1.0, -0.5, "unit circle", ha="left", color=MUTED, fontsize=10)
    save(figure, "spectrum-identification")


def transfer() -> None:
    """Draw forecast error against horizon on unseen networks."""
    series = (
        (STABLE, "neural, stable", NEURAL, "-"),
        (DEFAULT, "neural, unconstrained", OTHER, (0, (6, 1.5, 1, 1.5))),
        (QUADRATIC, "least squares, quadratic", LEAST_SQUARES, "-"),
        (LINEAR, "least squares, linear", LEAST_SQUARES, (0, (3, 1.6))),
    )
    steps = 30
    networks = held_out("kuramoto", steps)
    figure, axes = plt.subplots(figsize=(8.6, 4.4))
    figure.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.13)
    for method, label, color, style in series:
        runs = []
        for seed in range(3):
            model = fit("kuramoto", method, seed)
            runs.append(np.median([errors(model, s, steps) for s in networks], axis=0))
        middle = np.median(runs, axis=0)
        horizon = np.arange(1, steps + 1)
        axes.plot(horizon, middle, color=color, ls=style, label=label)
        axes.fill_between(
            horizon,
            np.min(runs, axis=0),
            np.max(runs, axis=0),
            color=color,
            alpha=0.12,
            lw=0,
        )
    held = []
    for sequence in networks:
        truth = torch.stack([sequence[t].x[:, :2] for t in range(1, steps + 1)])
        error = ((sequence[0].x[:, :2] - truth) ** 2).sum((1, 2))
        held.append((error / (truth**2).sum((1, 2))).numpy())
    hold = np.median(held, axis=0)
    axes.plot(
        np.arange(1, steps + 1), hold, color=REFERENCE, lw=1.6, label="hold last value"
    )
    axes.set_yscale("log")
    axes.set_ylim(1e-3, 6)
    axes.set_xlim(1, steps)
    axes.axhline(1, color=MUTED, lw=1, ls=(0, (6, 4)))
    axes.text(1.25, 1.12, "predicting zero", color=MUTED, fontsize=10)
    axes.set_xlabel("forecast step")
    axes.set_title("Relative squared error on unseen 60-node oscillator networks")
    axes.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02))
    save(figure, "transfer")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    spectra()
    transfer()
