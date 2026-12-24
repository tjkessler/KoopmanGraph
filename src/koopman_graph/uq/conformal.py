"""Prediction intervals from errors on held-out sequences (conformal prediction).

:class:`~koopman_graph.uq.ConformalKoopmanUQ` forecasts a set of calibration sequences,
records the errors, and uses a quantile of them as the half-width of future intervals.
The model may be wrong; the intervals then become wide.

With calibration errors that are exchangeable with future ones (Vovk; Lei et al.), an
interval contains the truth with probability of at least ``1 − α``. Sequences from
separate, similarly started runs satisfy this. Overlapping windows of one trajectory do
not, and for slowly changing dynamics their coverage can be far below the target. When
errors drift, use ``method="adaptive"``.

At least ``ceil((1 - alpha) / alpha)`` calibration sequences are needed, 9 for
``alpha=0.1``. With fewer, no finite interval has the requested coverage and calibration
raises an error.

The adaptive method (adaptive conformal inference, Gibbs and Candès, 2021) keeps the
past errors and a working rate ``α_t``. After each outcome it moves the rate by
``α_{t+1} = α_t + γ (α − err_t)``, where ``err_t`` is 1 for a miss, so misses widen the
next interval. The average miss rate over a long stream then approaches ``α`` for any
sequence of errors. A single step has no such guarantee. Outcomes enter through
:meth:`ConformalKoopmanUQ.update`; without these calls the interval does not adapt.

With ``neighbor_smoothing``, a node also uses calibration errors of its graph neighbors,
which makes widths per node less noisy (weighted conformal prediction, Barber et al.,
2023). Errors are first divided by the mean error of their own node, so only the shape
of the distribution is shared, not its scale. Coverage at a node then drops by an amount
that grows with how much the standardized errors of its neighbors differ from its own.
Diffusing scores over a graph as in Zargarbashi et al. (2023) is designed for
classification and would lose coverage at noisy nodes with quiet neighbors.

For heterogeneous models, errors are computed on the features of all node types stacked
in the ``node_types`` order of the operator, which requires the same number of features
per type. Neighbors come from all relations together.

References
----------
Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023).
Conformal prediction beyond exchangeability. *The Annals of Statistics*,
51(2), 816–845. https://doi.org/10.1214/23-AOS2276
Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under
distribution shift. *Advances in Neural Information Processing Systems* 34.
Zargarbashi, S. H., Antonelli, S., & Bojchevski, A. (2023). Conformal
prediction sets for graph neural networks. In *Proceedings of the 40th
International Conference on Machine Learning* (PMLR 202:12292–12318).
https://proceedings.mlr.press/v202/h-zargarbashi23a.html
(``Zargarbashi2023ConformalGNN``)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    resolve_hetero_sequence,
    resolve_sequence,
)
from koopman_graph.data.hetero_layout import (
    global_relation_edge_indices,
    stack_typed_features,
)
from koopman_graph.data.validation import (
    warn_about_ignored_masks,
    warn_about_ignored_times,
)
from koopman_graph.graph_utils import random_walk_normalized_adjacency_edge_weights
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.model.validation import validate_controls
from koopman_graph.operators import HeteroGraphKoopmanOperator
from koopman_graph.uq.common import (
    PredictionInterval,
    SnapshotLike,
    hetero_snapshot_with_features,
    snapshot_with_features,
)
from koopman_graph.uq.coverage import JointCoverageSpec, require_shipped_coverage

CalibrationSequence = (
    GraphSnapshotSequence
    | HeteroGraphSnapshotSequence
    | Sequence[Data]
    | Sequence[HeteroData]
)
ResolvedSequence = GraphSnapshotSequence | HeteroGraphSnapshotSequence

ConformalMethod = Literal["split", "adaptive"]
ConformalScore = Literal["aggregate", "per_node", "node_wise"]

_CALIBRATION_KIND = "ConformalKoopmanUQ.calibration.v3"
_LEGACY_CALIBRATION_KIND = "ConformalKoopmanUQ.calibration.v2"
#: Keeps rounding from raising ranks such as ``ceil(10 * 0.9)`` by one.
_RANK_TOL = 1e-9


@dataclass(frozen=True)
class _PoolingGraph:
    """Weights with which each node uses errors of itself and its neighbors.

    Attributes
    ----------
    node : Tensor
        Node that uses the error.
    source : Tensor
        Node whose error is used.
    weight : Tensor
        Non-negative weights that sum to one for each node.
    """

    node: Tensor
    source: Tensor
    weight: Tensor


@dataclass(frozen=True)
class _IssuedForecast:
    """The interval returned last, with the settings behind it.

    Attributes
    ----------
    interval : PredictionInterval
        Interval given to the caller.
    half_widths : Tensor
        Half-widths of the interval, in ``float64``.
    rates : Tensor
        Working miss rates at which it was computed.
    """

    interval: PredictionInterval
    half_widths: Tensor
    rates: Tensor


def _nonconformity_score(
    prediction: Tensor,
    target: Tensor,
    score: Literal["aggregate", "per_node"],
) -> float:
    """Reduce the forecast errors of a snapshot to one number.

    Parameters
    ----------
    prediction : Tensor
        Predicted node features with shape ``(num_nodes, num_features)``.
    target : Tensor
        Observed node features with the same shape.
    score : {"aggregate", "per_node"}
        ``"aggregate"`` takes the largest absolute error, ``"per_node"`` the largest
        Euclidean norm of a node's error.

    Returns
    -------
    float
        Error of the snapshot.

    Raises
    ------
    ValueError
        If ``score`` is not one of the two options.
    """
    residual = prediction - target
    if score == "aggregate":
        return float(residual.abs().max().item())
    if score == "per_node":
        per_node = torch.linalg.vector_norm(residual, dim=-1)
        return float(per_node.max().item())
    msg = f"score must be 'aggregate' or 'per_node', got {score!r}"
    raise ValueError(msg)


def _node_wise_scores(prediction: Tensor, target: Tensor) -> Tensor:
    """Compute the Euclidean norm of each node's forecast error.

    Parameters
    ----------
    prediction : Tensor
        Predicted node features with shape ``(num_nodes, num_features)``.
    target : Tensor
        Observed node features with the same shape.

    Returns
    -------
    Tensor
        Errors with shape ``(num_nodes,)``.
    """
    residual = prediction - target
    return torch.linalg.vector_norm(residual, dim=-1)


def _build_pooling_graph(
    edge_index: Tensor,
    *,
    edge_weight: Tensor | None,
    num_nodes: int,
    lam: float,
) -> _PoolingGraph:
    """Build the weights ``(1 - λ) I + λ D_out^{-1} A`` for sharing errors.

    Isolated nodes use only their own errors.

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``.
    edge_weight : Tensor or None
        Edge weights, or ``None`` for equal weights.
    num_nodes : int
        Number of nodes.
    lam : float
        Share ``λ`` taken from neighbors, in ``[0, 1]``.

    Returns
    -------
    _PoolingGraph
        Weights on CPU in ``float64``.
    """
    edges = edge_index.detach().cpu()
    weights = random_walk_normalized_adjacency_edge_weights(
        edges,
        num_nodes=num_nodes,
        edge_weight=None if edge_weight is None else edge_weight.detach().cpu(),
        dtype=torch.float64,
    )
    neighbor_total = torch.zeros(num_nodes, dtype=torch.float64)
    neighbor_total.index_add_(0, edges[0], weights)
    nodes = torch.arange(num_nodes)
    return _PoolingGraph(
        node=torch.cat([nodes, edges[0]]),
        source=torch.cat([nodes, edges[1]]),
        weight=torch.cat([1.0 - lam * neighbor_total, lam * weights]),
    )


def _conformal_ranks(count: int, rates: Tensor) -> Tensor:
    """Compute the conformal ranks ``ceil((n + 1)(1 - α))``.

    Parameters
    ----------
    count : int
        Number of calibration errors ``n``.
    rates : Tensor
        Miss rates ``α``.

    Returns
    -------
    Tensor
        Integer ranks. A value above ``n`` means that no finite quantile has the
        requested coverage.
    """
    return torch.ceil((count + 1) * (1.0 - rates) - _RANK_TOL).to(dtype=torch.long)


def _half_widths(scores: Tensor, rates: Tensor) -> Tensor:
    """Compute conformal quantiles of errors along the first axis.

    Parameters
    ----------
    scores : Tensor
        Errors with shape ``(n, *shape)``.
    rates : Tensor
        Miss rates with shape ``shape``. The adaptive method can move them outside ``(0,
        1)``.

    Returns
    -------
    Tensor
        Half-widths with shape ``shape`` in ``float64``: ``inf`` where the rank exceeds
        ``n``, zero where the rate is at least one.
    """
    count = int(scores.shape[0])
    ordered = torch.sort(scores.to(dtype=torch.float64), dim=0).values
    ranks = _conformal_ranks(count, rates)
    index = ranks.clamp(1, count) - 1
    quantiles = torch.gather(ordered, 0, index.unsqueeze(0)).squeeze(0)
    quantiles = torch.where(
        ranks > count, torch.full_like(quantiles, float("inf")), quantiles
    )
    return torch.where(ranks < 1, torch.zeros_like(quantiles), quantiles)


def _pooled_half_widths(
    scores: Tensor,
    graphs: Sequence[_PoolingGraph],
    rates: Tensor,
) -> Tensor:
    """Compute one quantile per node from errors shared between neighbors.

    Parameters
    ----------
    scores : Tensor
        Errors per node with shape ``(n, num_nodes)`` and ``n >= 2``.
    graphs : sequence of _PoolingGraph
        Sharing weights for each calibration sequence.
    rates : Tensor
        Miss rate of each node with shape ``(num_nodes,)``.

    Returns
    -------
    Tensor
        Half-widths with shape ``(num_nodes,)`` in ``float64``.

    Notes
    -----
    Each calibration error is divided by the mean of the node's other errors, and the
    future one by the mean of all of them, so that both are treated alike. The future
    error has weight one of ``n + 1`` and is placed at infinity, as in weighted
    conformal prediction.
    """
    count, num_nodes = scores.shape
    values = scores.to(dtype=torch.float64)
    total = values.sum(dim=0)
    scale = total / count
    floor = torch.finfo(torch.float64).tiny
    others = ((total - values) / (count - 1)).clamp_min(floor)
    standardized = values / others
    node = torch.cat([graph.node for graph in graphs])
    weight = torch.cat([graph.weight for graph in graphs])
    entries = torch.cat(
        [standardized[row][graph.source] for row, graph in enumerate(graphs)]
    )
    # Sort by value, then stably by node: this gives one sorted run per node.
    by_value = torch.argsort(entries)
    order = by_value[torch.argsort(node[by_value], stable=True)]
    node, weight, entries = node[order], weight[order], entries[order]
    cumulative = torch.cumsum(weight, dim=0)
    totals = torch.zeros(num_nodes, dtype=torch.float64)
    totals.index_add_(0, node, weight)
    before = torch.cumsum(totals, dim=0) - totals
    reached = cumulative - before[node]
    needed = (count + 1) * (1.0 - rates) - _RANK_TOL
    enough = reached >= needed[node]
    quantiles = torch.full((num_nodes,), float("inf"), dtype=torch.float64)
    quantiles.scatter_reduce_(0, node[enough], entries[enough], reduce="amin")
    widths = torch.where(scale > 0.0, quantiles * scale, torch.zeros_like(scale))
    return torch.where(needed <= 0.0, torch.zeros_like(widths), widths)


def _split_quantile(scores: Tensor, alpha: float) -> float:
    """Compute the conformal quantile of a set of errors.

    Parameters
    ----------
    scores : Tensor
        Calibration errors of any shape.
    alpha : float
        Miss rate in ``(0, 1)``.

    Returns
    -------
    float
        Half-width, or ``inf`` when there are too few errors for ``alpha``.

    Raises
    ------
    ValueError
        If ``scores`` is empty.
    """
    if int(scores.numel()) < 1:
        msg = "split conformal requires at least one calibration score"
        raise ValueError(msg)
    rates = torch.tensor(alpha, dtype=torch.float64)
    return float(_half_widths(scores.reshape(-1), rates).item())


def _minimum_calibration_count(alpha: float) -> int:
    """Return the smallest number of calibration sequences for a finite interval.

    Parameters
    ----------
    alpha : float
        Target miss rate in ``(0, 1)``.

    Returns
    -------
    int
        Smallest ``n`` with ``ceil((n + 1)(1 - alpha)) <= n``.
    """
    return max(1, int(ceil((1.0 - alpha) / alpha - _RANK_TOL)))


def _is_hetero_sequence(sequence: object) -> bool:
    """Return whether ``sequence`` holds heterogeneous snapshots.

    Parameters
    ----------
    sequence : object
        Sequence object or list of snapshots.

    Returns
    -------
    bool
        ``True`` for ``HeteroData`` snapshots.
    """
    if isinstance(sequence, HeteroGraphSnapshotSequence):
        return True
    if isinstance(sequence, Sequence) and not isinstance(sequence, (str, bytes)):
        return bool(sequence) and isinstance(sequence[0], HeteroData)
    return False


def _stack_hetero_features(
    snapshot: HeteroData,
    node_types: Sequence[str],
) -> Tensor:
    """Stack the features of all node types into one matrix.

    Parameters
    ----------
    snapshot : HeteroData
        Snapshot with ``x`` for every node type.
    node_types : sequence of str
        Node types in stacking order.

    Returns
    -------
    Tensor
        Features with shape ``(Σ_τ N_τ, F)``.

    Raises
    ------
    ValueError
        If a node type has no ``x`` or the feature widths differ.
    """
    feature_dict: dict[str, Tensor] = {}
    for name in node_types:
        if name not in snapshot.node_types:
            msg = (
                f"HeteroData snapshot is missing node type {name!r}; "
                f"present types are {sorted(snapshot.node_types)!r}"
            )
            raise ValueError(msg)
        features = snapshot[name].x
        if features is None:
            msg = f"HeteroData node type {name!r} is missing feature matrix x"
            raise ValueError(msg)
        feature_dict[name] = features
    return stack_typed_features(feature_dict, node_types)


def _union_relation_edge_index(
    snapshot: HeteroData,
    edge_types: Sequence[Sequence[str]],
    node_types: Sequence[str],
) -> Tensor:
    """Join the edges of all relations, using stacked node numbers.

    Parameters
    ----------
    snapshot : HeteroData
        Snapshot with edges per relation.
    edge_types : sequence of sequence of str
        Relations to join.
    node_types : sequence of str
        Node types in stacking order.

    Returns
    -------
    Tensor
        Edges with shape ``(2, E)``.

    Raises
    ------
    ValueError
        If no relation has edges.
    """
    banks = global_relation_edge_indices(snapshot, edge_types, node_types)
    nonempty = [bank for bank in banks if bank.numel() > 0]
    if not nonempty:
        msg = (
            "neighbor_smoothing requires at least one non-empty relation "
            "bank on the calibration / predict origin"
        )
        raise ValueError(msg)
    return torch.cat(nonempty, dim=1)


class ConformalKoopmanUQ:
    """Prediction intervals calibrated on held-out sequences.

    Call :meth:`calibrate` with sequences that were not used for training, then
    :meth:`predict_interval`. Intervals have the form ``ŷ ± q``, with one ``q`` per
    forecast step, and per node with ``score="node_wise"``.

    The coverage holds on average over new sequences, for each forecast step on its own.
    It assumes that calibration and new sequences are exchangeable, such as independent
    runs of the same system. Windows cut from one trajectory are not, so check the
    coverage on a later part of the data.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model that supplies the forecasts. It is not changed.
    method : {"split", "adaptive"}, optional
        ``"split"`` (default) computes the widths once from the calibration errors.
        ``"adaptive"`` also adjusts them after every outcome passed to :meth:`update`.
    score : {"aggregate", "per_node", "node_wise"}, optional
        How errors are measured.

        * ``"aggregate"`` (default): the largest absolute error over all nodes and
          features. The band has one width and contains the whole snapshot at once with
          the requested probability, so it is wide for nodes that are easy to predict.
        * ``"node_wise"``: the Euclidean norm of each node's error. Each node gets its
          own width and its own coverage. Prefer it when nodes differ in scale or
          difficulty.
        * ``"per_node"``: the largest of these norms. Like ``"aggregate"``, it gives one
          width for all nodes.
    gamma : float, optional
        Step size of the adaptive method, applied to the miss rate and therefore without
        unit. Larger values react faster and make the widths vary more, at times to
        infinity. Default is ``0.005``.
    neighbor_smoothing : float or None, optional
        Share ``λ`` in ``[0, 1]`` of a node's calibration weight that comes from its
        out-neighbors. Useful when there are few calibration sequences. It weakens the
        coverage guarantee per node. Requires ``score="node_wise"``. ``None`` (default)
        turns it off.
    coverage : JointCoverageSpec or None, optional
        Record of the intended coverage. Only ``target="per_node_marginal"`` with
        ``block="none"`` is supported. When given, its ``alpha`` must match the one
        passed to :meth:`calibrate`. Default is ``None``.
    window : int or None, optional
        Number of recent errors kept by ``method="adaptive"``, so that old regimes are
        forgotten. ``None`` (default) keeps all. With fewer than
        ``ceil((1 - alpha) / alpha)`` errors the intervals are infinite.

    Notes
    -----
    For heterogeneous models, nodes of all types are stacked, and all types must have
    the same number of features.

    References
    ----------
    Barber et al., *Ann. Statist.* 51(2):816–845 (2023).
    Gibbs and Candès, NeurIPS 2021.
    Zargarbashi, Antonelli and Bojchevski, ICML 2023 (PMLR 202:12292–12318).

    Examples
    --------
    >>> import torch
    >>> from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> from koopman_graph.uq import ConformalKoopmanUQ
    >>> def record(seed):
    ...     return SyntheticDynamicGraphBenchmark.generate(
    ...         num_nodes=6, num_timesteps=6, in_channels=2, seed=seed
    ...     )
    ...
    >>> _ = torch.manual_seed(0)
    >>> model = GraphKoopmanModel(
    ...     GNNEncoder(2, 16, 4), GNNDecoder(4, 16, 2), latent_dim=4, time_step=0.1
    ... )
    >>> uq = ConformalKoopmanUQ(model).calibrate(
    ...     [record(seed) for seed in range(20)], steps=3, alpha=0.1
    ... )
    >>> interval = uq.predict_interval(record(99)[0], steps=3, level=0.9)
    >>> bool((interval.lower[0].x <= interval.upper[0].x).all())
    True
    """

    def __init__(
        self,
        model: GraphKoopmanModel,
        *,
        method: ConformalMethod = "split",
        score: ConformalScore = "aggregate",
        gamma: float = 0.005,
        neighbor_smoothing: float | None = None,
        coverage: JointCoverageSpec | None = None,
        window: int | None = None,
    ) -> None:
        """Check and store the settings.

        Parameters
        ----------
        model, method, score, gamma, neighbor_smoothing, coverage, window
            See the class description.

        Raises
        ------
        ValueError
            If ``method`` or ``score`` is unknown, ``gamma`` is not positive, ``window``
            is below 1, or ``neighbor_smoothing`` is outside 0 to 1 or given without
            ``score="node_wise"``.
        """
        if method not in {"split", "adaptive"}:
            msg = f"method must be 'split' or 'adaptive', got {method!r}"
            raise ValueError(msg)
        if score not in {"aggregate", "per_node", "node_wise"}:
            msg = (
                f"score must be 'aggregate', 'per_node', or 'node_wise', got {score!r}"
            )
            raise ValueError(msg)
        if gamma <= 0:
            msg = f"gamma must be positive, got {gamma}"
            raise ValueError(msg)
        if neighbor_smoothing is not None:
            if score != "node_wise":
                msg = (
                    "neighbor_smoothing requires score='node_wise'; "
                    f"got score={score!r}"
                )
                raise ValueError(msg)
            if not 0.0 <= float(neighbor_smoothing) <= 1.0:
                msg = f"neighbor_smoothing must lie in [0, 1], got {neighbor_smoothing}"
                raise ValueError(msg)
        if window is not None and window < 1:
            msg = f"window must be positive, got {window}"
            raise ValueError(msg)
        self.model = model
        self.window = None if window is None else int(window)
        self.method: ConformalMethod = method
        self.score: ConformalScore = score
        self.gamma = float(gamma)
        self.neighbor_smoothing = (
            None if neighbor_smoothing is None else float(neighbor_smoothing)
        )
        self._coverage_spec = (
            None if coverage is None else require_shipped_coverage(coverage)
        )
        self._quantiles: Tensor | None = None
        self._alpha: float | None = None
        self._n_calibration: int = 0
        self._calibrated_steps: int = 0
        # State of the adaptive method, one entry per forecast step.
        self._scores: list[Tensor] = []
        self._graphs: list[list[_PoolingGraph]] = []
        self._rates: Tensor | None = None
        self._issued: _IssuedForecast | None = None

    @property
    def coverage(self) -> JointCoverageSpec:
        """Coverage that the intervals are meant to have.

        Returns
        -------
        JointCoverageSpec
            Coverage of each node, feature, and step on its own. ``alpha`` is the value
            given at construction or at the last calibration, and ``0.1`` before that.
        """
        if self._coverage_spec is not None:
            return self._coverage_spec
        alpha = 0.1 if self._alpha is None else float(self._alpha)
        return JointCoverageSpec(target="per_node_marginal", alpha=alpha, block="none")

    @property
    def _uses_hetero(self) -> bool:
        """Whether the model has a heterogeneous operator.

        Returns
        -------
        bool
            ``True`` for ``koopman="hetero_graph"``.
        """
        return bool(getattr(self.model, "uses_hetero_koopman", False))

    def _hetero_operator(self) -> HeteroGraphKoopmanOperator:
        """Return the heterogeneous operator of the model.

        Returns
        -------
        HeteroGraphKoopmanOperator
            Operator with node types and relations.

        Raises
        ------
        TypeError
            If the model has another operator.
        """
        koopman = self.model.koopman
        if not isinstance(koopman, HeteroGraphKoopmanOperator):
            msg = "hetero conformal helpers require HeteroGraphKoopmanOperator"
            raise TypeError(msg)
        return koopman

    def _stacked_features(self, snapshot: SnapshotLike) -> Tensor:
        """Return the features of a snapshot, stacked over node types.

        Parameters
        ----------
        snapshot : Data or HeteroData
            Forecast or observed snapshot.

        Returns
        -------
        Tensor
            Features with shape ``(num_nodes, num_features)``.

        Raises
        ------
        ValueError
            If ``snapshot`` has no node features.
        """
        if isinstance(snapshot, HeteroData):
            return _stack_hetero_features(
                snapshot,
                self._hetero_operator().node_types,
            )
        if snapshot.x is None:
            msg = "snapshots must define node features x"
            raise ValueError(msg)
        return snapshot.x

    def _pack_band(
        self,
        template: SnapshotLike,
        features: Tensor,
    ) -> SnapshotLike:
        """Put a feature matrix on the graph of a snapshot.

        Parameters
        ----------
        template : Data or HeteroData
            Snapshot that supplies the graph.
        features : Tensor
            New features, stacked over node types if there are several.

        Returns
        -------
        Data or HeteroData
            Snapshot of the same type as ``template``.
        """
        if isinstance(template, HeteroData):
            return hetero_snapshot_with_features(
                template,
                features,
                self._hetero_operator().node_types,
            )
        assert isinstance(template, Data)
        return snapshot_with_features(template, features)

    @property
    def is_calibrated(self) -> bool:
        """Whether interval widths are available.

        Returns
        -------
        bool
            ``True`` after :meth:`calibrate` or :meth:`load_calibration`.
        """
        return self._quantiles is not None

    @property
    def calibrated_steps(self) -> int:
        """Largest number of forecast steps with calibrated intervals.

        Returns
        -------
        int
            Number of steps, ``0`` before calibration.
        """
        return self._calibrated_steps

    @property
    def quantiles(self) -> Tensor:
        """Half-widths ``q`` of the intervals.

        The shape is ``(calibrated_steps,)``, or ``(calibrated_steps, num_nodes)`` for
        ``score="node_wise"``. Adaptive widths change with :meth:`update` and are
        infinite while the working miss rate is too small for the number of stored
        errors.

        Returns
        -------
        Tensor
            Half-widths in the units of the node features.

        Raises
        ------
        RuntimeError
            If the intervals are not calibrated.
        """
        if self._quantiles is None:
            msg = "ConformalKoopmanUQ is not calibrated; call calibrate() first"
            raise RuntimeError(msg)
        return self._quantiles

    @property
    def adaptive_alpha(self) -> Tensor:
        """Working miss rates ``α_t`` of the adaptive method.

        Returns
        -------
        Tensor
            ``float64`` rates with the shape of :attr:`quantiles`.

        Raises
        ------
        RuntimeError
            If ``method`` is not ``"adaptive"`` or the intervals are not calibrated.
        """
        if self._rates is None:
            msg = "adaptive_alpha needs method='adaptive' and a calibrate() call"
            raise RuntimeError(msg)
        return self._rates.clone()

    def calibrate(
        self,
        calibration_sequences: Sequence[CalibrationSequence],
        *,
        steps: int,
        alpha: float = 0.1,
        controls: Sequence[Sequence[Tensor] | None] | None = None,
        future_topologies: Sequence[Sequence[SnapshotLike] | None] | None = None,
        history_len: int = 1,
    ) -> ConformalKoopmanUQ:
        """Compute interval widths from forecast errors on held-out sequences.

        Parameters
        ----------
        calibration_sequences : sequence of trajectories
            Sequences not used for training, each with at least ``steps + history_len``
            snapshots. The forecast starts from the first snapshot, or the last one of
            the history, and is compared with the next ``steps``. Pass at least
            ``ceil((1 - alpha) / alpha)`` sequences, 9 for ``alpha=0.1``. For
            ``method="adaptive"`` pass them in time order. They must be complete: masks
            are ignored, with a warning.
        steps : int
            Number of forecast steps to calibrate. Later intervals can cover up to this
            many.
        alpha : float, optional
            Fraction of true values allowed outside the interval, in ``(0, 1)``. Default
            is ``0.1``, for 90 percent coverage.
        controls : sequence of control sequences or None, optional
            For each sequence, one control per forecast step.
        future_topologies : sequence of topology schedules or None, optional
            For each sequence, the known graphs of the forecast steps.
        history_len : int, optional
            Number of snapshots that the model sees, the starting one included. Set it
            to the number of delays of the model if your forecasts will get
            ``history``. The widths are too large otherwise. Default is ``1``.

        Returns
        -------
        ConformalKoopmanUQ
            This object, calibrated.

        Raises
        ------
        TypeError
            If the sequences are heterogeneous and the model is not, or the reverse.
        ValueError
            If an argument is invalid, a sequence is too short, or there are too few
            sequences for ``alpha``.

        Notes
        -----
        Exchangeability is discussed in the class description.
        """
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if not 0.0 < alpha < 1.0:
            msg = f"alpha must lie in (0, 1), got {alpha}"
            raise ValueError(msg)
        if history_len < 1:
            msg = f"history_len must be >= 1, got {history_len}"
            raise ValueError(msg)
        if self._coverage_spec is not None and float(alpha) != float(
            self._coverage_spec.alpha
        ):
            msg = (
                "calibrate alpha must match coverage.alpha "
                f"{self._coverage_spec.alpha}; got {alpha}"
            )
            raise ValueError(msg)
        if not calibration_sequences:
            msg = "calibration_sequences must be non-empty"
            raise ValueError(msg)

        uses_hetero = self._uses_hetero
        for seq in calibration_sequences:
            warn_about_ignored_masks(seq, "calibrate")
            if self.model.is_continuous:
                warn_about_ignored_times(seq, float(self.model.time_step), "calibrate")
            seq_is_hetero = _is_hetero_sequence(seq)
            if uses_hetero and not seq_is_hetero:
                msg = (
                    "hetero ConformalKoopmanUQ calibration requires "
                    "HeteroData / HeteroGraphSnapshotSequence trajectories"
                )
                raise TypeError(msg)
            if not uses_hetero and seq_is_hetero:
                msg = (
                    "homogeneous ConformalKoopmanUQ cannot calibrate on "
                    "HeteroData / HeteroGraphSnapshotSequence trajectories"
                )
                raise TypeError(msg)

        resolved: list[ResolvedSequence]
        if uses_hetero:
            resolved = [
                resolve_hetero_sequence(seq)  # type: ignore[arg-type]
                for seq in calibration_sequences
            ]
        else:
            resolved = [
                resolve_sequence(seq)  # type: ignore[arg-type]
                for seq in calibration_sequences
            ]
        for index, sequence in enumerate(resolved):
            if sequence.num_timesteps < steps + history_len:
                msg = (
                    f"calibration sequence {index} has {sequence.num_timesteps} "
                    f"snapshots; need >= {steps + history_len}"
                )
                raise ValueError(msg)

        if controls is not None and len(controls) != len(resolved):
            msg = (
                "controls must align with calibration_sequences; "
                f"got {len(controls)} vs {len(resolved)}"
            )
            raise ValueError(msg)
        if future_topologies is not None and len(future_topologies) != len(resolved):
            msg = (
                "future_topologies must align with calibration_sequences; "
                f"got {len(future_topologies)} vs {len(resolved)}"
            )
            raise ValueError(msg)

        min_count = _minimum_calibration_count(alpha)
        if len(resolved) < min_count:
            msg = (
                f"{self.score} calibration requires at least {min_count} "
                f"sequences for alpha={alpha}; got {len(resolved)}. With fewer, "
                "no finite interval has the requested coverage. Provide more "
                "calibration sequences or increase alpha."
            )
            raise ValueError(msg)

        scores, graphs = self._collect_scores(
            resolved,
            steps=steps,
            controls=controls,
            future_topologies=future_topologies,
            history_len=history_len,
        )
        self._alpha = float(alpha)
        self._n_calibration = len(resolved)
        self._calibrated_steps = steps
        self._issued = None
        rates = torch.full(scores.shape[1:], float(alpha), dtype=torch.float64)
        if self.method == "split":
            self._scores, self._graphs, self._rates = [], [], None
            self._set_half_widths(
                [
                    self._horizon_half_widths(scores[:, h], graphs, rates[h])
                    for h in range(steps)
                ]
            )
            return self
        self._run_adaptive_stream(scores, graphs, rates, warmup=min_count)
        return self

    def _smoothing_graph(
        self,
        snapshot: SnapshotLike,
        num_nodes: int,
    ) -> _PoolingGraph | None:
        """Return the weights for sharing errors on a snapshot's graph.

        Parameters
        ----------
        snapshot : Data or HeteroData
            Snapshot from which the forecast starts.
        num_nodes : int
            Number of nodes over all types.

        Returns
        -------
        _PoolingGraph or None
            Weights, or ``None`` without ``neighbor_smoothing``.

        Raises
        ------
        ValueError
            If the snapshot has no edges.
        """
        if not self.neighbor_smoothing:
            return None
        edge_weight: Tensor | None = None
        if isinstance(snapshot, HeteroData):
            operator = self._hetero_operator()
            edge_index = _union_relation_edge_index(
                snapshot, operator.edge_types, operator.node_types
            )
        else:
            if snapshot.edge_index is None:
                msg = "neighbor_smoothing requires edge_index on calibration origins"
                raise ValueError(msg)
            edge_index = snapshot.edge_index
            edge_weight = getattr(snapshot, "edge_weight", None)
        return _build_pooling_graph(
            edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            lam=self.neighbor_smoothing,
        )

    def _score(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Measure the forecast error at one step.

        Parameters
        ----------
        prediction, target : Tensor
            Node features with shape ``(num_nodes, num_features)``.

        Returns
        -------
        Tensor
            Scalar, or shape ``(num_nodes,)`` for ``score="node_wise"``, in ``float64``
            on CPU.
        """
        target = target.to(device=prediction.device)
        if self.score == "node_wise":
            values = _node_wise_scores(prediction, target)
            return values.detach().cpu().to(dtype=torch.float64)
        value = _nonconformity_score(prediction, target, self.score)
        return torch.tensor(value, dtype=torch.float64)

    def _collect_scores(
        self,
        resolved: list[ResolvedSequence],
        *,
        steps: int,
        controls: Sequence[Sequence[Tensor] | None] | None,
        future_topologies: Sequence[Sequence[SnapshotLike] | None] | None,
        history_len: int,
    ) -> tuple[Tensor, list[_PoolingGraph]]:
        """Forecast every calibration sequence and measure its errors.

        Parameters
        ----------
        resolved : list of snapshot sequences
            Calibration sequences.
        steps : int
            Number of forecast steps.
        controls : sequence or None
            Controls for each sequence.
        future_topologies : sequence or None
            Known graphs for each sequence.
        history_len : int
            Number of snapshots that the model sees.

        Returns
        -------
        tuple
            Errors with shape ``(n, steps)`` or ``(n, steps, num_nodes)``, and the
            sharing weights of each sequence (empty when not used).

        Raises
        ------
        ValueError
            If ``score="node_wise"`` and the sequences have different numbers of nodes.
        """
        num_nodes = int(self._stacked_features(resolved[0][0]).shape[0])
        rows: list[Tensor] = []
        graphs: list[_PoolingGraph] = []
        for seq_id, sequence in enumerate(resolved):
            traj_controls = None if controls is None else controls[seq_id]
            traj_future = (
                None if future_topologies is None else future_topologies[seq_id]
            )
            if traj_controls is not None:
                validate_controls(
                    control_dim=self.model.control_dim,
                    controls=traj_controls,
                    steps=steps,
                )
            start = history_len - 1
            origin = sequence[start]
            if (
                self.score == "node_wise"
                and int(self._stacked_features(origin).shape[0]) != num_nodes
            ):
                msg = (
                    "node_wise calibration requires a fixed node count; "
                    f"expected {num_nodes} nodes"
                )
                raise ValueError(msg)
            graph = self._smoothing_graph(origin, num_nodes)
            if graph is not None:
                graphs.append(graph)
            past: dict[str, Any] = {}
            if start:
                past["history"] = [sequence[index] for index in range(start)]
            forecast = self.model.predict(
                origin,
                steps,
                controls=traj_controls,
                future_topologies=traj_future,
                **past,
            )
            rows.append(
                torch.stack(
                    [
                        self._score(
                            self._stacked_features(forecast[horizon]),
                            self._stacked_features(sequence[start + horizon + 1]),
                        )
                        for horizon in range(steps)
                    ]
                )
            )
        return torch.stack(rows), graphs

    def _horizon_half_widths(
        self,
        scores: Tensor,
        graphs: Sequence[_PoolingGraph],
        rates: Tensor,
    ) -> Tensor:
        """Compute the half-widths of one forecast step.

        Parameters
        ----------
        scores : Tensor
            Errors with shape ``(n,)`` or ``(n, num_nodes)``.
        graphs : sequence of _PoolingGraph
            Sharing weights for each error, or empty.
        rates : Tensor
            Miss rate, scalar or per node.

        Returns
        -------
        Tensor
            Half-widths in ``float64`` with the shape of ``rates``.
        """
        if len(graphs) > 0 and scores.shape[0] > 1:
            return _pooled_half_widths(scores, graphs, rates)
        return _half_widths(scores, rates)

    def _set_half_widths(self, widths: Sequence[Tensor]) -> None:
        """Store the half-widths of all forecast steps.

        Parameters
        ----------
        widths : sequence of Tensor
            One tensor per step.
        """
        self._quantiles = torch.stack(list(widths)).to(dtype=torch.float32)

    def _run_adaptive_stream(
        self,
        scores: Tensor,
        graphs: list[_PoolingGraph],
        rates: Tensor,
        *,
        warmup: int,
    ) -> None:
        """Run the adaptive method over the calibration sequences in order.

        Parameters
        ----------
        scores : Tensor
            Errors in time order along the first axis.
        graphs : list of _PoolingGraph
            Sharing weights for each error, or empty.
        rates : Tensor
            Starting miss rates, equal to ``α``.
        warmup : int
            Number of errors used before the first update, enough for a finite width.
        """
        steps = int(scores.shape[1])
        self._rates = rates
        self._scores = [scores[:warmup, h] for h in range(steps)]
        self._graphs = [graphs[:warmup] for _ in range(steps)]
        for t in range(warmup, int(scores.shape[0])):
            for h in range(steps):
                width = self._horizon_half_widths(
                    self._scores[h], self._graphs[h], self._rates[h]
                )
                self._observe(
                    h,
                    scores[t, h],
                    graphs[t] if graphs else None,
                    miss=scores[t, h] > width,
                    issued=self._rates[h].clone(),
                )
        self._set_half_widths(
            [
                self._horizon_half_widths(
                    self._scores[h], self._graphs[h], self._rates[h]
                )
                for h in range(steps)
            ]
        )

    def _observe(
        self,
        horizon: int,
        score: Tensor,
        graph: _PoolingGraph | None,
        *,
        miss: Tensor,
        issued: Tensor,
    ) -> Tensor:
        """Update the miss rate of one forecast step and store the new error.

        Parameters
        ----------
        horizon : int
            Index of the step, starting at zero.
        score : Tensor
            Observed error, scalar or per node.
        graph : _PoolingGraph or None
            Sharing weights of the forecast's starting graph.
        miss : Tensor
            Whether the outcome was outside the interval.
        issued : Tensor
            Miss rate at which the interval was computed. A rate of one or more means an
            empty interval, which always misses.

        Returns
        -------
        Tensor
            Misses that were counted.
        """
        assert self._rates is not None and self._alpha is not None
        missed = miss | (issued >= 1.0)
        self._rates[horizon] += self.gamma * (
            self._alpha - missed.to(dtype=torch.float64)
        )
        buffer = torch.cat([self._scores[horizon], score.unsqueeze(0)])
        graphs = [*self._graphs[horizon]]
        if graph is not None:
            graphs.append(graph)
        if self.window is not None:
            buffer = buffer[-self.window :]
            graphs = graphs[-self.window :]
        self._scores[horizon] = buffer
        self._graphs[horizon] = graphs
        return missed

    def update(
        self,
        observed: SnapshotLike | Sequence[SnapshotLike],
        *,
        interval: PredictionInterval | None = None,
    ) -> Tensor:
        """Adjust the adaptive intervals with observed outcomes.

        Call it once per forecast, after the outcome is known::

            interval = uq.predict_interval(x_t, steps=1)
            missed = uq.update(x_tp1)

        Parameters
        ----------
        observed : Data, HeteroData, or sequence of them
            Observed snapshots for steps ``1, 2, …`` of the forecast. A shorter sequence
            updates only those steps.
        interval : PredictionInterval or None, optional
            Forecast that was observed. ``None`` (default) uses the last one returned by
            :meth:`predict_interval`.

        Returns
        -------
        Tensor
            Whether each outcome was outside, with shape ``(k,)``, or ``(k, num_nodes)``
            for ``score="node_wise"``. The average over many updates approaches
            ``alpha``.

        Raises
        ------
        ValueError
            If ``method`` is not ``"adaptive"``, or there are more snapshots than
            forecast steps.
        RuntimeError
            If there is no calibration or no forecast yet.

        Notes
        -----
        After ``T`` updates the average miss rate differs from ``α`` by at most ``(1 +
        γ) / (γ T)`` for any sequence of outcomes. The bound concerns the average over
        the stream, not a single step.
        """
        if self.method != "adaptive":
            msg = "update() requires method='adaptive'"
            raise ValueError(msg)
        if self._rates is None:
            msg = "ConformalKoopmanUQ is not calibrated; call calibrate() first"
            raise RuntimeError(msg)
        snapshots = (
            [observed] if isinstance(observed, Data | HeteroData) else list(observed)
        )
        issued = self._issued
        if interval is None:
            if issued is None:
                msg = "update() needs a forecast: call predict_interval() first"
                raise RuntimeError(msg)
            interval = issued.interval
        if not 1 <= len(snapshots) <= len(interval.mean):
            msg = (
                f"observed must hold 1 to {len(interval.mean)} snapshots, "
                f"got {len(snapshots)}"
            )
            raise ValueError(msg)
        misses: list[Tensor] = []
        for h, snapshot in enumerate(snapshots):
            mean = self._stacked_features(interval.mean[h])
            score = self._score(mean, self._stacked_features(snapshot))
            if issued is not None and interval is issued.interval:
                width, rate = issued.half_widths[h], issued.rates[h]
            else:
                width = self._band_half_width(interval, h)
                rate = self._rates[h].clone()
            graph = self._smoothing_graph(interval.mean[h], int(mean.shape[0]))
            misses.append(
                self._observe(h, score, graph, miss=score > width, issued=rate)
            )
        self._n_calibration = max(int(scores.shape[0]) for scores in self._scores)
        self._set_half_widths(
            [
                self._horizon_half_widths(
                    self._scores[h], self._graphs[h], self._rates[h]
                )
                for h in range(self._calibrated_steps)
            ]
        )
        return torch.stack(misses)

    def _band_half_width(self, interval: PredictionInterval, horizon: int) -> Tensor:
        """Compute the half-widths of an interval given by the caller.

        Parameters
        ----------
        interval : PredictionInterval
            Interval returned earlier by :meth:`predict_interval`.
        horizon : int
            Index of the step, starting at zero.

        Returns
        -------
        Tensor
            Scalar or per-node half-widths, enlarged by a factor of ``1 + 1e-6`` so that
            rounding does not count as a miss.
        """
        lower = self._stacked_features(interval.lower[horizon])
        upper = self._stacked_features(interval.upper[horizon])
        half = (0.5 * (upper - lower)).detach().cpu().to(dtype=torch.float64)
        half = half[:, 0] if self.score == "node_wise" else half.max()
        return half * (1.0 + 1e-6)

    def predict_interval(
        self,
        initial_graph: Tensor | SnapshotLike,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[SnapshotLike] | None = None,
        history: Sequence[SnapshotLike] | None = None,
        *,
        level: float = 0.9,
    ) -> PredictionInterval:
        """Forecast with a calibrated lower and upper bound for each step.

        Parameters
        ----------
        initial_graph : Tensor, Data, or HeteroData
            Snapshot from which the forecast starts, as for
            :meth:`~koopman_graph.model.GraphKoopmanModel.predict`. Heterogeneous models
            need ``HeteroData``.
        steps : int
            Number of forecast steps, at most :attr:`calibrated_steps`.
        edge_index, edge_weight, controls, future_topologies, history
            Passed to ``model.predict``.
        level : float, optional
            Requested coverage. It must equal ``1 - alpha`` of the calibration. Default
            is ``0.9``.

        Returns
        -------
        PredictionInterval
            Forecast and bounds ``mean ± q``. With ``score="node_wise"``, ``q`` is one
            number per node for all its features. Adaptive bounds can be infinite (see
            :attr:`quantiles`). ``n_members`` is the number of calibration errors used.

        Raises
        ------
        TypeError
            If ``initial_graph`` is heterogeneous and the model is not, or the reverse.
        RuntimeError
            If the intervals are not calibrated.
        ValueError
            If ``steps`` or ``level`` does not match the calibration.

        Notes
        -----
        Coverage holds for each step on its own and assumes that new sequences are
        exchangeable with the calibration sequences.
        """
        if self._quantiles is None or self._alpha is None:
            msg = "ConformalKoopmanUQ is not calibrated; call calibrate() first"
            raise RuntimeError(msg)
        uses_hetero = self._uses_hetero
        if uses_hetero and not isinstance(initial_graph, HeteroData):
            msg = (
                "hetero ConformalKoopmanUQ.predict_interval requires a "
                "HeteroData origin"
            )
            raise TypeError(msg)
        if not uses_hetero and isinstance(initial_graph, HeteroData):
            msg = (
                "homogeneous ConformalKoopmanUQ.predict_interval cannot "
                "accept HeteroData origins"
            )
            raise TypeError(msg)
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if steps > self._calibrated_steps:
            msg = f"steps={steps} exceeds calibrated horizon {self._calibrated_steps}"
            raise ValueError(msg)
        if not 0.0 < level < 1.0:
            msg = f"level must lie in (0, 1), got {level}"
            raise ValueError(msg)
        expected_level = 1.0 - self._alpha
        if abs(level - expected_level) > 1e-6:
            msg = (
                f"level={level} does not match calibrated 1 - alpha = {expected_level}"
            )
            raise ValueError(msg)

        mean_snaps = self.model.predict(
            initial_graph,
            steps,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,
            history=history,
        )
        lower_snaps: list[SnapshotLike] = []
        upper_snaps: list[SnapshotLike] = []
        node_wise = self.score == "node_wise"
        for horizon, mean_snap in enumerate(mean_snaps):
            if isinstance(mean_snap, Data) and mean_snap.x is None:
                msg = "predicted snapshots must define node features x"
                raise ValueError(msg)
            mean_x = self._stacked_features(mean_snap)
            half = self._quantiles[horizon].to(
                device=mean_x.device,
                dtype=mean_x.dtype,
            )
            if node_wise:
                if half.ndim != 1 or half.shape[0] != mean_x.shape[0]:
                    msg = (
                        "node_wise quantiles must match the forecast node "
                        f"count; got {tuple(half.shape)} vs "
                        f"{mean_x.shape[0]} nodes"
                    )
                    raise ValueError(msg)
                half = half.unsqueeze(-1)
            lower_snaps.append(self._pack_band(mean_snap, mean_x - half))
            upper_snaps.append(self._pack_band(mean_snap, mean_x + half))

        interval = PredictionInterval(
            mean=mean_snaps,
            lower=lower_snaps,
            upper=upper_snaps,
            level=level,
            n_members=self._n_calibration,
        )
        if self._rates is not None:
            self._issued = _IssuedForecast(
                interval=interval,
                half_widths=self._quantiles[:steps].to(dtype=torch.float64),
                rates=self._rates[:steps].clone(),
            )
        return interval

    def save_calibration(self, path: str | Path) -> None:
        """Save the interval widths and the adaptive state to a file.

        Parameters
        ----------
        path : str or Path
            File to write.

        Raises
        ------
        RuntimeError
            If :meth:`calibrate` has not been called yet.

        Notes
        -----
        The file does not contain the model. Save the model separately.
        """
        if self._quantiles is None or self._alpha is None:
            msg = "ConformalKoopmanUQ is not calibrated; call calibrate() first"
            raise RuntimeError(msg)
        payload = {
            "kind": _CALIBRATION_KIND,
            "method": self.method,
            "score": self.score,
            "neighbor_smoothing": self.neighbor_smoothing,
            "gamma": self.gamma,
            "alpha": self._alpha,
            "quantiles": self._quantiles.detach().cpu(),
            "n_calibration": self._n_calibration,
            "calibrated_steps": self._calibrated_steps,
            "window": self.window,
            "adaptive_alpha": None if self._rates is None else self._rates.clone(),
            "scores": [scores.clone() for scores in self._scores],
            "pooling_graphs": [
                [(graph.node, graph.source, graph.weight) for graph in graphs]
                for graphs in self._graphs
            ],
        }
        torch.save(payload, Path(path))

    def load_calibration(self, path: str | Path) -> ConformalKoopmanUQ:
        """Load interval widths saved by :meth:`save_calibration`.

        Parameters
        ----------
        path : str or Path
            File to read.

        Returns
        -------
        ConformalKoopmanUQ
            This object, calibrated.

        Raises
        ------
        ValueError
            If the file is not a calibration, was saved with another ``method``,
            ``score``, or ``neighbor_smoothing``, or comes from an older version whose
            adaptive or smoothed widths are not valid.
        """
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        kind = payload.get("kind")
        if kind not in {_CALIBRATION_KIND, _LEGACY_CALIBRATION_KIND}:
            msg = f"unsupported calibration payload kind: {kind!r}"
            raise ValueError(msg)
        if payload.get("method") != self.method or payload.get("score") != self.score:
            msg = (
                "calibration method/score "
                f"({payload.get('method')!r}, {payload.get('score')!r}) "
                f"do not match this instance ({self.method!r}, {self.score!r})"
            )
            raise ValueError(msg)
        stored_smooth = payload.get("neighbor_smoothing", None)
        if stored_smooth != self.neighbor_smoothing:
            msg = (
                "calibration neighbor_smoothing "
                f"{stored_smooth!r} does not match this instance "
                f"{self.neighbor_smoothing!r}"
            )
            raise ValueError(msg)
        if kind == _LEGACY_CALIBRATION_KIND and (
            self.method == "adaptive" or self.neighbor_smoothing
        ):
            msg = (
                "calibration.v2 payloads with method='adaptive' or "
                "neighbor_smoothing hold half-widths without the stated "
                "coverage; call calibrate() again"
            )
            raise ValueError(msg)
        self.gamma = float(payload.get("gamma", self.gamma))
        self._alpha = float(payload["alpha"])
        self._quantiles = payload["quantiles"].to(dtype=torch.float32)
        self._n_calibration = int(payload["n_calibration"])
        self._calibrated_steps = int(payload["calibrated_steps"])
        self.window = payload.get("window", self.window)
        self._rates = payload.get("adaptive_alpha")
        self._scores = list(payload.get("scores", []))
        self._graphs = [
            [_PoolingGraph(*parts) for parts in graphs]
            for graphs in payload.get("pooling_graphs", [])
        ]
        self._issued = None
        return self
