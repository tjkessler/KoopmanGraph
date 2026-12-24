"""Executed traffic-flow benchmark on the PEMS07 archive tracked in ``data/``.

Protocol: 12 observed five-minute frames predict the next 12; chronological
60 / 20 / 20 split; one z-score fitted on observed training readings; targets
with a missing (zero) reading are ignored; MAE, RMSE, and MAPE are pooled over
all test windows and reported in vehicles per 5 minutes at 15, 30, and 60
minutes. Hold-last, damped persistence, the time-of-week average, and a linear
graph filter are scored on the same windows, and every learned row is trained
for several seeds.

The default run keeps all 98 days and 100 connected sensors from the largest
road component (196 of the 883 sensors), and scores every third test window, so
that it fits on a CPU. ``--num-nodes``, ``--days``, and ``--origin-stride``
change that; the JSON records exactly what was used.

Usage
-----
::

    python benchmarks/pems07/run_pems07.py --quick
    python benchmarks/pems07/run_pems07.py --seeds 0,1,2,3,4 \\
        --output benchmarks/pems07/results/pems07.json

Adding a model: decorate a builder with :func:`register` here, or pass
``--plugin my_model.py`` where the plugin does the same after
``from run_pems07 import register``. A builder receives a :class:`Task` and a
seed and returns a fitted object with the ``predict`` or ``predict_batch``
interface that :func:`koopman_graph.metrics.evaluate_forecast` accepts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_geometric
from torch import Tensor
from torch_geometric.data import Data

import koopman_graph
from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.baselines.gnn import (
    AGCRNBaseline,
    DCRNNBaseline,
    GraphWaveNetBaseline,
    STGCNBaseline,
    pems_leaderboard_protocol,
)
from koopman_graph.data import (
    GraphSnapshotSequence,
    MultiTrajectory,
    ScaledTemporalSplit,
)
from koopman_graph.data.scaling import (
    replace_sequence_features,
    stack_sequence_features,
)
from koopman_graph.datasets import PemsTrafficBenchmark
from koopman_graph.metrics import EvaluationResult, reference_forecasts
from koopman_graph.training import default_loss_weights
from koopman_graph.training.time_batching import StaticTopologyBatch

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "pems07" / "raw"
STEPS_PER_DAY = 288
STEPS_PER_WEEK = 7 * STEPS_PER_DAY
MINUTES_PER_STEP = 5
REPORTED_STEPS = (3, 6, 12)
VALIDATION_WINDOWS = 32


@dataclass(frozen=True)
class Settings:
    """Run settings that are written to the result file.

    Attributes
    ----------
    num_nodes : int
        Sensors kept (``0`` keeps all 883).
    days : int
        Days kept from the start of the archive (``0`` keeps all 98).
    graph : str
        ``"mirrored"`` or ``"directed"`` road links.
    seeds : tuple of int
        Training seeds.
    epochs, patience, batch_size, windows_per_epoch : int
        Training budget shared by the learned rows.
    hidden : int
        Hidden width of the learned rows.
    origin_stride : int
        Spacing of the scored test windows.
    weekly_mean : bool
        Give learned rows deviations from the training time-of-week mean, the
        same calendar information the linear reference uses.
    quick : bool
        Smoke-test configuration; not a benchmark result.
    """

    num_nodes: int = 100
    days: int = 0
    graph: str = "mirrored"
    seeds: tuple[int, ...] = (0, 1, 2)
    epochs: int = 40
    patience: int = 8
    batch_size: int = 16
    windows_per_epoch: int = 512
    hidden: int = 32
    origin_stride: int = 3
    weekly_mean: bool = True
    quick: bool = False


QUICK = Settings(
    num_nodes=24,
    days=14,
    seeds=(0, 1),
    epochs=3,
    patience=3,
    windows_per_epoch=96,
    hidden=16,
    origin_stride=12,
    quick=True,
)


@dataclass(frozen=True)
class Task:
    """Everything a model builder may use.

    Attributes
    ----------
    split : ScaledTemporalSplit
        Standardized slices with observation masks. Fit on ``train`` and
        select on ``val``; the test slice is scored by the runner.
    settings : Settings
        Training budget.
    history_len, horizon : int
        Observed and forecast steps (12 and 12).
    """

    split: ScaledTemporalSplit
    settings: Settings
    history_len: int
    horizon: int


Builder = Callable[[Task, int], Any]
REGISTRY: dict[str, Builder] = {}


def register(name: str) -> Callable[[Builder], Builder]:
    """Register a model builder under ``name``.

    Parameters
    ----------
    name : str
        Row name used by ``--models`` and in the result file.

    Returns
    -------
    callable
        Decorator that returns the builder unchanged.
    """

    def decorate(builder: Builder) -> Builder:
        REGISTRY[name] = builder
        return builder

    return decorate


def lagged_features(frames: Tensor, lags: int) -> Tensor:
    """Stack ``lags`` consecutive frames as channels, newest first.

    Parameters
    ----------
    frames : Tensor
        Values with shape ``(..., T, N)``.
    lags : int
        Number of frames per state.

    Returns
    -------
    Tensor
        States with shape ``(..., T - lags + 1, N, lags)``.
    """
    count = frames.shape[-2] - lags + 1
    return torch.stack(
        [frames.narrow(-2, lags - 1 - lag, count) for lag in range(lags)], dim=-1
    )


def filled_frames(sequence: GraphSnapshotSequence) -> Tensor:
    """Return ``(T, N)`` readings with gaps filled by the previous value.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Standardized single-channel readings with observation masks.

    Returns
    -------
    Tensor
        Readings without gaps. Leading gaps become zero, the training mean.
    """
    steps = range(sequence.num_timesteps)
    frames = torch.stack([sequence[t].x[:, 0] for t in steps])
    if not sequence.has_observation_masks:
        return frames
    seen = torch.stack([sequence.observation_mask_at(t).bool() for t in steps])
    index = torch.arange(len(frames))[:, None].expand_as(frames)
    last = torch.where(seen, index, -1).cummax(dim=0).values
    filled = frames.gather(0, last.clamp_min(0))
    return torch.where(last >= 0, filled, torch.zeros_like(filled))


def lagged_sequence(
    frames: Tensor, reference: GraphSnapshotSequence, lags: int
) -> GraphSnapshotSequence:
    """Wrap lagged states as a sequence on the reference graph.

    Parameters
    ----------
    frames : Tensor
        Readings with shape ``(T, N)``.
    reference : GraphSnapshotSequence
        Sequence supplying the topology.
    lags : int
        Number of frames per state.

    Returns
    -------
    GraphSnapshotSequence
        Sequence with ``lags`` channels per node.
    """
    return GraphSnapshotSequence.from_arrays(
        lagged_features(frames, lags),
        reference.edge_index,
        edge_weight=reference.edge_weight,
    )


class LaggedForecaster:
    """Run a Koopman model whose node state is the last ``lags`` readings.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model trained on lagged states.
    edge_index : Tensor
        Road graph.
    edge_weight : Tensor or None
        Optional edge weights.
    lags : int
        Number of readings per state.
    """

    def __init__(
        self,
        model: GraphKoopmanModel,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        lags: int,
    ) -> None:
        """Store the model and its graph.

        Parameters
        ----------
        model, edge_index, edge_weight, lags
            See the class docstring.
        """
        self.model = model.eval()
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.lags = lags

    def predict_batch(
        self,
        history: Tensor,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Forecast several windows at once.

        Parameters
        ----------
        history : Tensor
            Observed frames ``(batch, length, nodes, 1)``, oldest first.
        steps : int
            Number of future frames.
        edge_index, edge_weight : Tensor or None, optional
            Graph override.

        Returns
        -------
        Tensor
            Forecasts ``(batch, steps, nodes, 1)``.
        """
        frames = history[:, -self.lags :, :, 0]
        missing = self.lags - frames.shape[1]
        if missing > 0:
            frames = torch.cat([frames[:, :1].expand(-1, missing, -1), frames], dim=1)
        batch = StaticTopologyBatch(
            model=self.model,
            features=lagged_features(frames, self.lags)[:, 0],
            edge_index=self.edge_index if edge_index is None else edge_index,
            edge_weight=self.edge_weight if edge_index is None else edge_weight,
        )
        forecast = []
        with torch.no_grad():
            state = batch.encode()
            for _ in range(steps):
                state = batch.advance(state)
                forecast.append(batch.decode(state)[..., :1])
        return torch.stack(forecast, dim=1)

    def predict(
        self, initial_graph: Data, steps: int, *, history: Sequence[Data] | None = None
    ) -> list[Data]:
        """Forecast from one window.

        Parameters
        ----------
        initial_graph : Data
            Latest snapshot.
        steps : int
            Number of future frames.
        history : sequence of Data or None, optional
            Earlier snapshots, oldest first.

        Returns
        -------
        list of Data
            Forecast snapshots.
        """
        frames = torch.stack([g.x for g in (*(history or ()), initial_graph)])
        forecast = self.predict_batch(frames[None], steps)[0]
        return [Data(x=x, edge_index=initial_graph.edge_index) for x in forecast]


def _fit_koopman(task: Task, seed: int, koopman: str, mode: str) -> LaggedForecaster:
    """Fit a graph Koopman autoencoder on lagged states.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Window-sampling seed (parameters are seeded by the runner).
    koopman : str
        Operator kind.
    mode : str
        Operator parameterization.

    Returns
    -------
    LaggedForecaster
        Fitted forecaster.
    """
    budget, lags = task.settings, task.history_len
    train = lagged_sequence(filled_frames(task.split.train), task.split.train, lags)
    held_out = lagged_sequence(filled_frames(task.split.val), task.split.val, lags)
    window = 2 * task.horizon + 1
    starts = np.linspace(0, held_out.num_timesteps - window, VALIDATION_WINDOWS)
    bounds = np.linspace(0, train.num_timesteps, VALIDATION_WINDOWS + 1).astype(int)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(lags, 2 * budget.hidden, budget.hidden),
        decoder=GNNDecoder(budget.hidden, 2 * budget.hidden, lags),
        latent_dim=budget.hidden,
        time_step=1.0,
        koopman=koopman,
        koopman_parameterization=mode,
    )
    # ``fit`` pairs training and validation trajectories one to one, so the
    # training slice is cut into as many pieces as there are validation windows.
    model.fit(
        MultiTrajectory(
            [
                train.slice(int(a), int(b))
                for a, b in zip(bounds, bounds[1:], strict=False)
            ]
        ),
        validation_sequence=MultiTrajectory(
            [held_out.slice(int(a), int(a) + window) for a in starts]
        ),
        epochs=budget.epochs,
        lr=1e-3,
        loss_weights=default_loss_weights(),
        rollout_horizon=task.horizon,
        rollout_start_indices=[0, task.horizon // 2, task.horizon],
        window_length=window,
        batch_size=budget.batch_size,
        windows_per_epoch=budget.windows_per_epoch,
        window_seed=seed,
        max_grad_norm=1.0,
        early_stopping_patience=budget.patience,
        restore_best_weights=True,
    )
    return LaggedForecaster(model, train.edge_index, train.edge_weight, lags)


@register("graph_koopman")
def build_graph_koopman(task: Task, seed: int) -> LaggedForecaster:
    """Fit the graph-coupled Koopman autoencoder with the certified operator.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Window-sampling seed.

    Returns
    -------
    LaggedForecaster
        Fitted forecaster.
    """
    return _fit_koopman(task, seed, "graph", "stable")


@register("pernode_koopman")
def build_pernode_koopman(task: Task, seed: int) -> LaggedForecaster:
    """Fit the per-node Koopman autoencoder (the library default operator).

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Window-sampling seed.

    Returns
    -------
    LaggedForecaster
        Fitted forecaster.
    """
    return _fit_koopman(task, seed, "pernode", "dense")


@register("graph_dmd")
def build_graph_dmd(task: Task, seed: int) -> GraphDMDBaseline:
    """Fit a least-squares graph operator on the same lagged states.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the fit is deterministic.

    Returns
    -------
    GraphDMDBaseline
        Fitted baseline.
    """
    del seed
    train = task.split.train
    frames = filled_frames(train)
    sequence = GraphSnapshotSequence.from_arrays(
        frames[..., None], train.edge_index, edge_weight=train.edge_weight
    )
    return GraphDMDBaseline(
        adjacency="symmetric", delays=task.history_len, ridge=1e-4
    ).fit(sequence)


@register("shared_autoregression")
def build_shared_autoregression(task: Task, seed: int) -> GraphDMDBaseline:
    """Fit the least-squares operator without the graph: one filter for all sensors.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the fit is deterministic.

    Returns
    -------
    GraphDMDBaseline
        Fitted baseline.
    """
    del seed
    train = task.split.train
    sequence = GraphSnapshotSequence.from_arrays(
        filled_frames(train)[..., None], train.edge_index
    )
    model = GraphDMDBaseline(delays=task.history_len, ridge=1e-4, filter_degree=0)
    return model.fit(sequence)


class SensorAutoregression:
    """One autoregression per sensor, fitted by least squares.

    Parameters
    ----------
    frames : Tensor
        Training readings with shape ``(time, sensors)``.
    lags : int
        Number of past readings.
    """

    def __init__(self, frames: Tensor, lags: int) -> None:
        """Fit the weights, newest reading first."""
        self.history_len = lags
        frames = frames.double()
        past = torch.stack(
            [frames[lags - 1 - lag : -1 - lag] for lag in range(lags)], dim=-1
        ).transpose(0, 1)
        gram = past.transpose(1, 2) @ past
        ridge = 1e-6 * past.shape[1] * torch.eye(lags, dtype=torch.float64)
        moment = past.transpose(1, 2) @ frames[lags:].T[..., None]
        self.weights = torch.linalg.solve(gram + ridge, moment)[..., 0]

    def predict_batch(
        self,
        history: Tensor,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Forecast several windows.

        Parameters
        ----------
        history : Tensor
            Readings with shape ``(windows, time, sensors, 1)``, oldest first.
        steps : int
            Number of future frames.
        edge_index, edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Forecasts with shape ``(windows, steps, sensors, 1)``.
        """
        del edge_index, edge_weight
        lags = self.history_len
        window = history[:, -lags:, :, 0].double().flip(1)
        forecasts = []
        for _ in range(steps):
            value = torch.einsum("wls,sl->ws", window, self.weights)
            forecasts.append(value)
            window = torch.cat([value[:, None], window[:, :-1]], dim=1)
        return torch.stack(forecasts, dim=1)[..., None].to(history.dtype)


@register("sensor_autoregression")
def build_sensor_autoregression(task: Task, seed: int) -> SensorAutoregression:
    """Fit one autoregression per sensor, without the graph.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the fit is deterministic.

    Returns
    -------
    SensorAutoregression
        Fitted forecaster.
    """
    del seed
    return SensorAutoregression(filled_frames(task.split.train), task.history_len)


def _fit_gnn(model: Any, task: Task) -> Any:
    """Train a teaching GNN on the 12-step masked MAE with early stopping.

    Parameters
    ----------
    model : GNNForecasterBaseline
        Untrained baseline.
    task : Task
        Data and budget.

    Returns
    -------
    GNNForecasterBaseline
        Fitted baseline.
    """
    budget = task.settings
    return model.fit(
        task.split.train,
        validation_sequence=task.split.val,
        epochs=budget.epochs,
        lr=1e-3,
        batch_size=budget.batch_size,
        windows_per_epoch=budget.windows_per_epoch,
        rollout_horizon=task.horizon,
        loss="mae",
        early_stopping_patience=budget.patience,
        max_grad_norm=5.0,
    )


@register("stgcn")
def build_stgcn(task: Task, seed: int) -> Any:
    """Fit the STGCN teaching port.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the runner seeds PyTorch.

    Returns
    -------
    STGCNBaseline
        Fitted model.
    """
    del seed
    width = task.settings.hidden
    return _fit_gnn(STGCNBaseline(1, width, 1, history_len=task.history_len), task)


@register("dcrnn")
def build_dcrnn(task: Task, seed: int) -> Any:
    """Fit the DCRNN teaching port.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the runner seeds PyTorch.

    Returns
    -------
    DCRNNBaseline
        Fitted model.
    """
    del seed
    width = task.settings.hidden
    return _fit_gnn(DCRNNBaseline(1, width, 1, history_len=task.history_len), task)


@register("graph_wavenet")
def build_graph_wavenet(task: Task, seed: int) -> Any:
    """Fit the Graph WaveNet teaching port.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the runner seeds PyTorch.

    Returns
    -------
    GraphWaveNetBaseline
        Fitted model.
    """
    del seed
    width = task.settings.hidden
    return _fit_gnn(
        GraphWaveNetBaseline(1, width, 1, history_len=task.history_len), task
    )


@register("agcrn")
def build_agcrn(task: Task, seed: int) -> Any:
    """Fit the AGCRN teaching port.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the runner seeds PyTorch.

    Returns
    -------
    AGCRNBaseline
        Fitted model.
    """
    del seed
    width = task.settings.hidden
    return _fit_gnn(AGCRNBaseline(1, width, 1, history_len=task.history_len), task)


def weekly_deviations(split: ScaledTemporalSplit) -> ScaledTemporalSplit:
    """Subtract each sensor's training time-of-week mean from every slice.

    The linear reference row sees this mean, so every learned row should too.
    Forecast errors are unchanged by the subtraction: the same known value is
    removed from forecast and target.

    Parameters
    ----------
    split : ScaledTemporalSplit
        Standardized slices.

    Returns
    -------
    ScaledTemporalSplit
        Slices of deviations with the original masks.
    """
    train = split.train
    values = stack_sequence_features(train)
    masks = train.observation_masks
    seen = (
        torch.ones(values.shape[:2], dtype=torch.bool)
        if masks is None
        else masks.bool()
    )
    slots = torch.arange(values.shape[0]) % STEPS_PER_WEEK
    weight = seen.to(values.dtype)
    shape = (STEPS_PER_WEEK, values.shape[1])
    counts = torch.zeros(shape).index_add_(0, slots, weight)
    totals = torch.zeros(shape).index_add_(0, slots, weight * values[..., 0])
    overall = totals.sum(0) / counts.sum(0).clamp_min(1)
    weekly = torch.where(counts > 0, totals / counts.clamp_min(1), overall)

    def deviate(part: GraphSnapshotSequence, offset: int) -> GraphSnapshotSequence:
        phase = (torch.arange(part.num_timesteps) + offset) % STEPS_PER_WEEK
        features = stack_sequence_features(part) - weekly[phase].unsqueeze(-1)
        return replace_sequence_features(part, features)

    return replace(
        split,
        train=deviate(split.train, 0),
        val=deviate(split.val, split.train.num_timesteps),
        test=deviate(split.test, split.test_start),
    )


class ZeroForecast:
    """Forecast zero deviation, which must reproduce the historical average."""

    def predict_batch(
        self,
        history: Tensor,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Return zeros with the forecast shape.

        Parameters
        ----------
        history : Tensor
            Observed frames ``(batch, length, nodes, channels)``.
        steps : int
            Number of future frames.
        edge_index, edge_weight : Tensor or None, optional
            Unused.

        Returns
        -------
        Tensor
            Zeros with shape ``(batch, steps, nodes, channels)``.
        """
        del edge_index, edge_weight
        return history.new_zeros(len(history), steps, *history.shape[2:])


def connected_sensors(num_nodes: int) -> list[int]:
    """Return a connected set of sensors from the largest road component.

    Parameters
    ----------
    num_nodes : int
        Number of sensors; ``0`` or ``883`` keeps the whole network. Beyond the
        largest component (196 sensors), further components are appended in
        order of size. Sensors are taken in breadth-first order.

    Returns
    -------
    list of int
        Sorted sensor indices.
    """
    probe = PemsTrafficBenchmark.load_raw_sequence(
        "07", num_timesteps=1, mirror_one_way=True
    )
    total = probe.num_nodes
    if num_nodes <= 0 or num_nodes >= total:
        return list(range(total))
    neighbors: list[list[int]] = [[] for _ in range(total)]
    for source, target in probe.edge_index.t().tolist():
        neighbors[source].append(target)
    components: list[list[int]] = []
    seen: set[int] = set()
    for root in range(total):
        if root in seen:
            continue
        seen.add(root)
        queue, order = deque([root]), []
        while queue:
            node = queue.popleft()
            order.append(node)
            for other in neighbors[node]:
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
        components.append(order)
    components.sort(key=len, reverse=True)
    ordered = [node for component in components for node in component]
    return sorted(ordered[:num_nodes])


def tabulate(result: EvaluationResult) -> dict[str, dict[str, float]]:
    """Convert an evaluation into the reported horizons plus the 12-step mean.

    Parameters
    ----------
    result : EvaluationResult
        Evaluation at every step from 1 to 12.

    Returns
    -------
    dict
        ``"15min"``, ``"30min"``, ``"60min"``, and ``"mean_1_12"`` with
        ``mae``, ``rmse``, ``mape_percent``, and ``mae_skill``.
    """
    table = {
        f"{metric.horizon * MINUTES_PER_STEP}min": {
            "mae": metric.mae,
            "rmse": metric.rmse,
            "mape_percent": 100.0 * metric.mape,
            "mae_skill": metric.mae_skill,
        }
        for metric in result.horizons
        if metric.horizon in REPORTED_STEPS
    }
    table["mean_1_12"] = {
        "mae": result.aggregate_mae,
        "rmse": result.aggregate_rmse,
        "mape_percent": 100.0 * result.aggregate_mape,
        "mae_skill": result.mae_skill,
    }
    return table


def summarize_seeds(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Average the metrics of several seeds.

    Parameters
    ----------
    rows : sequence of dict
        Per-seed entries with a ``metrics`` table.

    Returns
    -------
    dict
        Mean and sample standard deviation per horizon and metric; the
        deviation is ``None`` for a single seed.
    """
    summary: dict[str, dict[str, Any]] = {}
    for horizon, metrics in rows[0]["metrics"].items():
        summary[horizon] = {}
        for name in metrics:
            values = np.array([row["metrics"][horizon][name] for row in rows])
            summary[horizon][name] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            }
    return summary


def describe_environment(threads: int) -> dict[str, Any]:
    """Collect versions, hardware, code revision, and data digests.

    Parameters
    ----------
    threads : int
        PyTorch thread count of the run.

    Returns
    -------
    dict
        JSON-serializable environment record.
    """

    def git(*arguments: str) -> str | None:
        completed = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    digests = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (RAW_DIR / "PEMS07.npz", RAW_DIR / "PEMS07_adj.csv")
    }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.machine(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "numpy": np.__version__,
        "koopman_graph": koopman_graph.__version__,
        "threads": threads,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "data_sha256": digests,
    }


def run_model(
    name: str,
    task: Task,
    evaluate: Callable[[Any], EvaluationResult],
    *,
    hold_last: float,
) -> dict[str, Any]:
    """Train and score one registered model for every seed.

    Parameters
    ----------
    name : str
        Registry key.
    task : Task
        Data and budget.
    evaluate : callable
        Scores a fitted model on the shared test windows.
    hold_last : float
        Mean absolute error of holding the last reading, for the printed skill.

    Returns
    -------
    dict
        Per-seed rows and their summary.
    """
    rows = []
    for seed in task.settings.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        started = time.perf_counter()
        model = REGISTRY[name](task, seed)
        trained = time.perf_counter()
        result = evaluate(model)
        row = {
            "seed": seed,
            "metrics": tabulate(result),
            "train_seconds": round(trained - started, 1),
            "eval_seconds": round(time.perf_counter() - trained, 1),
        }
        if isinstance(model, torch.nn.Module):
            row["parameters"] = sum(p.numel() for p in model.parameters())
        history = getattr(model, "fit_history", None)
        if history is not None:
            row["best_epoch"] = history.best_epoch
            row["epochs_run"] = len(history.loss)
            row["optimizer_steps"] = history.optimizer_steps
        rows.append(row)
        mean = row["metrics"]["mean_1_12"]
        print(
            f"  {name:<20} seed {seed}: MAE {mean['mae']:7.2f}  "
            f"RMSE {mean['rmse']:7.2f}  skill {1 - mean['mae'] / hold_last:+.3f}  "
            f"({row['train_seconds']:.0f}s train, {row['eval_seconds']:.0f}s eval)",
            flush=True,
        )
    return {"seeds": rows, "summary": summarize_seeds(rows)}


def print_table(payload: dict[str, Any]) -> None:
    """Print the MAE / RMSE table of a finished run.

    Parameters
    ----------
    payload : dict
        Result record.
    """
    columns = [f"{step * MINUTES_PER_STEP}min" for step in REPORTED_STEPS]
    columns.append("mean_1_12")
    print(f"\n{'MAE / RMSE':<22}" + "".join(f"{column:>18}" for column in columns))
    for name, table in payload["references"].items():
        cells = [f"{table[c]['mae']:.2f} / {table[c]['rmse']:.2f}" for c in columns]
        print(f"{name:<22}" + "".join(f"{cell:>18}" for cell in cells))
    for name, entry in payload["models"].items():
        table = entry["summary"]
        cells = [
            f"{table[c]['mae']['mean']:.2f} / {table[c]['rmse']['mean']:.2f}"
            for c in columns
        ]
        print(f"{name:<22}" + "".join(f"{cell:>18}" for cell in cells))


def run(settings: Settings, models: Sequence[str], threads: int) -> dict[str, Any]:
    """Execute the benchmark.

    Parameters
    ----------
    settings : Settings
        Data selection and training budget.
    models : sequence of str
        Registry keys to train.
    threads : int
        PyTorch thread count, recorded in the output.

    Returns
    -------
    dict
        JSON-serializable result record.
    """
    protocol = pems_leaderboard_protocol("pems07")
    sensors = connected_sensors(settings.num_nodes)
    sequence = PemsTrafficBenchmark.load_raw_sequence(
        "07",
        num_timesteps=settings.days * STEPS_PER_DAY if settings.days else None,
        node_indices=sensors,
        mirror_one_way=settings.graph == "mirrored",
    )
    split = protocol.split(sequence)
    task = Task(split, settings, protocol.history_len, protocol.horizon)
    steps = tuple(range(1, protocol.horizon + 1))
    first = protocol.history_len - 1
    last = split.test.num_timesteps - protocol.horizon
    origins = list(range(first, last, settings.origin_stride))
    shared = {"start_indices": origins}
    print(
        f"PEMS07: {len(sensors)} sensors, {sequence.num_timesteps} steps, "
        f"train/val/test {split.train.num_timesteps}/{split.val.num_timesteps}/"
        f"{split.test.num_timesteps}, {len(origins)} test windows",
        flush=True,
    )
    started = time.perf_counter()
    references = reference_forecasts(
        split.train,
        split.test,
        horizons=steps,
        history_len=protocol.history_len,
        season_length=STEPS_PER_WEEK,
        test_offset=split.test_start,
        aggregation="pooled",
        scaler=split.scaler,
        null_value=protocol.null_value,
        **shared,
    )
    print(f"  references in {time.perf_counter() - started:.0f}s", flush=True)

    learned_split = weekly_deviations(split) if settings.weekly_mean else split
    learned_task = replace(task, split=learned_split)

    def evaluate(model: Any) -> EvaluationResult:
        return protocol.evaluate(
            model, learned_split, horizons=steps, origin_batch_size=64, **shared
        )

    if settings.weekly_mean:
        check = tabulate(evaluate(ZeroForecast()))["mean_1_12"]["mae"]
        expected = tabulate(references["historical_average"])["mean_1_12"]["mae"]
        if abs(check - expected) > 1e-2 * expected:
            msg = (
                "deviations do not reproduce the historical average: "
                f"{check:.3f} vs {expected:.3f}"
            )
            raise RuntimeError(msg)

    payload: dict[str, Any] = {
        "schema": "pems07_benchmark_v1",
        "status": "smoke test, not a result" if settings.quick else "benchmark",
        "protocol": {
            "dataset": "PEMS07 flow, vehicles per 5 minutes",
            "history_steps": protocol.history_len,
            "horizon_steps": protocol.horizon,
            "split": [protocol.train_ratio, protocol.val_ratio, protocol.test_ratio],
            "scaling": "channel z-score of observed training readings",
            "masking": "targets equal to 0 are excluded",
            "aggregation": "pooled over test windows, sensors, and observed targets",
            "steps_total": sequence.num_timesteps,
            "steps_train_val_test": [
                split.train.num_timesteps,
                split.val.num_timesteps,
                split.test.num_timesteps,
            ],
            "test_windows": len(origins),
            "num_sensors": len(sensors),
            "num_edges": int(sequence.edge_index.shape[1]),
            "sensors": sensors,
        },
        "settings": asdict(settings),
        "environment": describe_environment(threads),
        "references": {name: tabulate(row) for name, row in references.items()},
        "models": {},
    }
    for name in models:
        payload["models"][name] = run_model(
            name,
            learned_task,
            evaluate,
            hold_last=payload["references"]["hold_last"]["mean_1_12"]["mae"],
        )
    payload["wall_seconds"] = round(time.perf_counter() - started, 1)
    return payload


def load_plugin(path: Path) -> None:
    """Import a file that registers additional models.

    Parameters
    ----------
    path : Path
        Python file that calls :func:`register`.
    """
    sys.modules.setdefault("run_pems07", sys.modules[__name__])
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        msg = f"cannot import plugin {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments; defaults to ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Parsed options. Unset budget options keep the preset value.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="one-minute smoke test")
    parser.add_argument(
        "--models",
        default=(
            "graph_dmd,shared_autoregression,sensor_autoregression,"
            "pernode_koopman,graph_koopman,stgcn,dcrnn,graph_wavenet"
        ),
    )
    parser.add_argument("--plugin", type=Path, action="append", default=[])
    parser.add_argument("--seeds", help="comma-separated training seeds")
    parser.add_argument("--num-nodes", type=int, help="0 keeps all 883 sensors")
    parser.add_argument("--days", type=int, help="0 keeps all 98 days")
    parser.add_argument("--graph", choices=("mirrored", "directed"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--windows-per-epoch", type=int)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--origin-stride", type=int)
    parser.add_argument("--threads", type=int, default=torch.get_num_threads())
    parser.add_argument("--output", type=Path, help="write the JSON record here")
    parser.add_argument(
        "--merge",
        type=Path,
        nargs="+",
        help="combine records of runs that split models or seeds, and train nothing",
    )
    return parser.parse_args(argv)


def merge_records(paths: Sequence[Path]) -> dict[str, Any]:
    """Combine records of runs that split the models or seeds between them.

    Parameters
    ----------
    paths : sequence of Path
        Result files written with ``--output``.

    Returns
    -------
    dict
        One record with all rows and new seed summaries.

    Raises
    ------
    ValueError
        If the runs used different data or settings.
    """
    records = [json.loads(path.read_text()) for path in paths]
    merged = records[0]
    shared = {k: v for k, v in merged["settings"].items() if k != "seeds"}
    rows: dict[str, dict[int, dict[str, Any]]] = {}
    for path, record in zip(paths, records, strict=True):
        settings = {k: v for k, v in record["settings"].items() if k != "seeds"}
        if settings != shared or record["protocol"] != merged["protocol"]:
            msg = f"{path} used different data or settings"
            raise ValueError(msg)
        for name, model in record["models"].items():
            rows.setdefault(name, {}).update({r["seed"]: r for r in model["seeds"]})
    merged["models"] = {
        name: {
            "seeds": [by_seed[seed] for seed in sorted(by_seed)],
            "summary": summarize_seeds([by_seed[seed] for seed in sorted(by_seed)]),
        }
        for name, by_seed in rows.items()
    }
    merged["settings"]["seeds"] = sorted({s for row in rows.values() for s in row})
    merged["wall_seconds"] = round(sum(r["wall_seconds"] for r in records), 1)
    return merged


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark from the command line.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments.

    Returns
    -------
    int
        Process exit code.
    """
    options = parse_arguments(argv)
    if options.merge:
        payload = merge_records(options.merge)
        print_table(payload)
        if options.output is not None:
            options.output.parent.mkdir(parents=True, exist_ok=True)
            options.output.write_text(json.dumps(payload, indent=2) + "\n")
        return 0
    torch.set_num_threads(options.threads)
    for plugin in options.plugin:
        load_plugin(plugin)
    models = [name for name in options.models.split(",") if name]
    unknown = sorted(set(models) - set(REGISTRY))
    if unknown:
        print(f"unknown models {unknown}; registered: {sorted(REGISTRY)}")
        return 2
    preset = asdict(QUICK if options.quick else Settings())
    for name in preset:
        value = getattr(options, name, None)
        if name == "seeds" and value is not None:
            value = tuple(int(seed) for seed in value.split(","))
        if name != "quick" and value is not None:
            preset[name] = value
    payload = run(Settings(**preset), models, options.threads)
    print_table(payload)
    print(f"\n{payload['status']}; {payload['wall_seconds']:.0f}s")
    if options.output is not None:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {options.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
