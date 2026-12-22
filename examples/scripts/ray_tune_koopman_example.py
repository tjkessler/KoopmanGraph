#!/usr/bin/env python3
"""Search for a learning rate with Ray Tune.

Needs ``pip install "koopman-graph[ray]"``. Eight trials of 20 epochs each::

    python examples/scripts/ray_tune_koopman_example.py --epochs 20 --num-samples 8

Every trial trains on the first part of a recording and is judged by its loss on the
rest. The search space is set in ``main``; change it, ``_sequence``, and
``_build_model`` for your problem.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.tuning import (
    example_lr_loguniform_space,
    fit_history_metrics,
    run_ray_tune,
)

_RAY_INSTALL_HINT = 'pip install "koopman-graph[ray]"'


def _sequence(*, num_timesteps: int = 30) -> GraphSnapshotSequence:
    """Build a deterministic decay trajectory ``x_{t+1} = 0.9 * x_t``."""
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 4],
            [1, 0, 2, 1, 3, 2, 4, 3],
        ],
        dtype=torch.long,
    )
    x0 = torch.ones(5, 3)
    snapshots = [
        Data(x=x0 * (0.9**t), edge_index=edge_index) for t in range(num_timesteps)
    ]
    return GraphSnapshotSequence(snapshots)


def _build_model() -> GraphKoopmanModel:
    """Construct a small identically structured trainable model."""
    return GraphKoopmanModel(
        encoder=GNNEncoder(in_channels=3, hidden_channels=16, latent_dim=8),
        decoder=GNNDecoder(latent_dim=8, hidden_channels=16, out_channels=3),
        latent_dim=8,
        time_step=0.1,
    )


def _train_koopman(config: dict[str, Any]) -> None:
    """Train one model and report its losses to Ray Tune."""
    from ray import tune

    torch.manual_seed(int(config["seed"]))
    sequence = _sequence()
    model = _build_model()
    history = model.fit(
        sequence.slice(0, 20),
        validation_sequence=sequence.slice(20, 30),
        epochs=int(config["epochs"]),
        lr=float(config["lr"]),
        device="cpu",
    )
    tune.report(fit_history_metrics(history))


def parse_args() -> argparse.Namespace:
    """Parse the command-line options."""
    parser = argparse.ArgumentParser(
        description="Search for the learning rate of a small GraphKoopmanModel.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Training epochs per trial (default: 2).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=2,
        help="Number of learning rates to try (default: 2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed of the initial weights (default: 0).",
    )
    parser.add_argument(
        "--storage-path",
        type=Path,
        default=None,
        help="Folder for the results of all trials (default: chosen by Ray).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the search and print the best trial."""
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit(f"--epochs must be >= 1; got {args.epochs}")
    if args.num_samples < 1:
        raise SystemExit(f"--num-samples must be >= 1; got {args.num_samples}")

    # Search space: learning rates between 1e-3 and 1e-1, uniform in the logarithm.
    try:
        param_space = example_lr_loguniform_space(
            epochs=args.epochs,
            seed=args.seed,
        )
        results = run_ray_tune(
            _train_koopman,
            param_space,
            num_samples=args.num_samples,
            metric="val_loss",
            mode="min",
            storage_path=args.storage_path,
            run_name="koopman_graph_tune_example",
            ray_init_kwargs={
                "num_cpus": min(2, args.num_samples),
                "ignore_reinit_error": True,
            },
        )
    except ImportError as exc:
        raise SystemExit(
            f"Ray Tune is required for this example; install with: {_RAY_INSTALL_HINT}"
        ) from exc

    best = results.get_best_result(metric="val_loss", mode="min")
    best_loss = best.metrics.get("val_loss") if best.metrics else None
    print(
        "ray_tune_koopman_example: "
        f"best_lr={best.config.get('lr')!r} "
        f"best_val_loss={best_loss!r} "
        f"num_trials={len(results)}"
    )
    if best_loss is None or not torch.isfinite(torch.tensor(float(best_loss))).item():
        raise SystemExit("no trial finished with a finite validation loss")


if __name__ == "__main__":
    main()
