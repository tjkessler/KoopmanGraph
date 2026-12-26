"""Estimate latent states and the Koopman operator from the same data.

When readings are noisy or incomplete and the operator is also uncertain, estimating one
with the other fixed gives a biased result.
:class:`~koopman_graph.adaptation.JointStateTopologyObserver` alternates between
smoothing the states with the current operator and fitting the operator to the smoothed
states.

References
----------
Peng, C., Shen, X. & Zhu, Y. (2026). Koopman lifting with certified error bounds for
joint inference in nonlinear networks. *arXiv* 2606.17797. (``Peng2026KoopmanGKFA``;
preprint). Source of the condition that the encoder must treat nodes separately before
zero blocks of the operator can be read as missing edges. The estimator here is a
different one and has no error bound.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.adaptation.kalman import FilterResult, SmootherMoments
from koopman_graph.adaptation.observer import KoopmanObserver, ObservationModel
from koopman_graph.adaptation.rls import AdaptationStepResult, RecursiveKoopmanAdapter
from koopman_graph.baselines._graph_lift import DictionaryLift
from koopman_graph.data import GraphSnapshotSequence, resolve_pair_delta_t
from koopman_graph.graph_utils import (
    dense_random_walk_normalized_adjacency,
    dense_symmetric_normalized_adjacency,
    snapshot_edge_weight,
)
from koopman_graph.identification.sparse_factors import (
    DEFAULT_GROUP_LASSO_MAX_ITER,
    DEFAULT_STLSQ_MAX_ITER,
    SparseFactorGroup,
    SparseFactorMethod,
    SparseFactorReport,
    _group_masks,
    _ista_group_lasso,
    _stlsq_factors,
)
from koopman_graph.nn.separable import is_separable_dictionary
from koopman_graph.operators import (
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.operators.graph import _has_node_groups
from koopman_graph.protocols import ModeShapeModel

__all__ = [
    "JointObserverResult",
    "JointStateTopologyObserver",
]

_EM_RTOL = 1e-4

# Number of links over which a silent node takes its first state from others.
_HOPS = 64


@dataclass(frozen=True)
class JointObserverResult:
    """Filtered states and the operator fit of one window.

    Attributes
    ----------
    filter : FilterResult
        Filtered latent states with shape ``(T, N, d)`` under the updated operator.
    sparse_factors : SparseFactorReport or None
        Fitted matrices when the model has a graph operator, otherwise ``None``.
    rls_steps : tuple of AdaptationStepResult
        One result per step when the model has a per-node operator, otherwise empty.
        Steps before the first reading are left out.
    """

    filter: FilterResult
    sparse_factors: SparseFactorReport | None
    rls_steps: tuple[AdaptationStepResult, ...]


def _require_separable_graph_operator(
    model: ModeShapeModel,
    *,
    claim_homomorphism: bool,
) -> None:
    """Check that the operator can be read as a statement about edges.

    Parameters
    ----------
    model : ModeShapeModel
        Model with ``encoder`` and ``koopman``.
    claim_homomorphism : bool
        ``False`` skips the check.

    Raises
    ------
    ValueError
        If ``claim_homomorphism`` is ``True`` and the encoder mixes nodes or the
        operator has no neighbor coupling.
    """
    if not claim_homomorphism:
        return
    encoder = getattr(model, "encoder", None)
    if not is_separable_dictionary(encoder):
        msg = (
            "claim_homomorphism=True requires encoder_kind='separable' "
            "(node-wise dictionary). Default GNN encoders mix neighbors "
            "and the Structural Homomorphism Lemma does not apply "
            "(Peng2026KoopmanGKFA)."
        )
        raise ValueError(msg)
    if not isinstance(model.koopman, GraphKoopmanOperator):
        msg = (
            "claim_homomorphism=True requires GraphKoopmanOperator "
            "(block sparsity of coupling vs graph edges). Dense per-node "
            "K has no graph topology to identify."
        )
        raise ValueError(msg)


def _write_graph_factors(
    koopman: GraphKoopmanOperator,
    k_self: Tensor,
    k_nbr: Tensor,
) -> None:
    """Write fitted matrices into a graph operator.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        Dense graph operator with one hop. Changed in place.
    k_self, k_nbr : Tensor
        Matrices with shape ``(d, d)``.

    Raises
    ------
    ValueError
        If the operator is not dense.
    """
    if koopman.parameterization != "dense":
        msg = (
            "joint observer write-back requires parameterization='dense', "
            f"got {koopman.parameterization!r}"
        )
        raise ValueError(msg)
    target_self = koopman.K_self
    target_nbr = koopman.K_nbr
    with torch.no_grad():
        target_self.copy_(k_self.to(device=target_self.device, dtype=target_self.dtype))
        target_nbr.copy_(k_nbr.to(device=target_nbr.device, dtype=target_nbr.dtype))


def _pseudo_rows(moment: Tensor) -> Tensor:
    """Turn a second-moment matrix into regression rows.

    Parameters
    ----------
    moment : Tensor
        Symmetric positive semidefinite matrix ``M`` with shape ``(q, q)``.

    Returns
    -------
    Tensor
        Matrix ``R`` with shape ``(q, q)`` and ``Rᵀ R = M``. Least squares on its rows
        is the same as least squares with the moments ``M``.
    """
    values, vectors = _linalg.eigh(0.5 * (moment + moment.T))
    return values.clamp_min(0.0).sqrt().unsqueeze(1) * vectors.T


def _from_first_reading(sequence: GraphSnapshotSequence) -> GraphSnapshotSequence:
    """Leave out snapshots before the first one in which any node reports.

    The state starts at zero there. Its way to the first readings is not a rule of the
    system, but the fit would take it for one.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Snapshots.

    Returns
    -------
    GraphSnapshotSequence
        The rest, or all of them if fewer than two would be left.
    """
    if not sequence.has_observation_masks:
        return sequence
    count = len(sequence)
    for first in range(count - 1):
        if bool(sequence.observation_mask_at(first).any()):
            return sequence if first == 0 else sequence.slice(first, count)
    return sequence


def _converged(previous: Tensor, current: Tensor) -> bool:
    """Return whether an iteration left an operator nearly unchanged.

    Parameters
    ----------
    previous, current : Tensor
        Operator matrices before and after the iteration.

    Returns
    -------
    bool
        ``True`` when the change is below ``_EM_RTOL`` times the norm.
    """
    change = torch.linalg.norm(current.detach() - previous)
    return bool(change <= _EM_RTOL * torch.linalg.norm(previous))


def _node_controls(sequence: GraphSnapshotSequence, t: int, width: int) -> Tensor:
    """Return the control input of one step with one row per node.

    Parameters
    ----------
    sequence : GraphSnapshotSequence
        Sequence that may have controls.
    t : int
        Index of the snapshot before the step.
    width : int
        Number of control inputs of the operator.

    Returns
    -------
    Tensor
        Controls with shape ``(N, width)`` in ``float64``. ``width`` may be 0.
    """
    n_nodes = sequence.num_nodes
    if width == 0:
        return torch.zeros(n_nodes, 0, dtype=torch.float64)
    control = sequence.control_at(t).detach().cpu().to(dtype=torch.float64)
    if control.ndim == 1:
        control = control.unsqueeze(0).expand(n_nodes, -1)
    return control


class JointStateTopologyObserver:
    """Estimate latent states and update the operator on a window of data.

    Each call runs expectation-maximization: smooth the states with the current
    operator, fit the operator to the smoothed moments, and repeat. Fitting to moments
    instead of point estimates avoids a pull toward the operator that produced the
    estimates.

    With a graph operator, the self and neighbor matrices are fitted as in
    :func:`~koopman_graph.identification.identify_sparse_graph_factors`, on the graph
    after each step. The edges themselves are not estimated. A control matrix stays
    fixed, and its contribution is subtracted first.

    With a per-node operator, the fit uses
    :class:`~koopman_graph.adaptation.RecursiveKoopmanAdapter`, so information carries
    over from call to call. A control matrix is estimated together with ``K``.

    Parameters
    ----------
    model : ModeShapeModel
        Fitted model whose operator is updated in place.
    claim_homomorphism : bool, optional
        Require that zero entries of the coupling can be read as missing influence
        between nodes. This holds only for an encoder that treats each node separately
        and a graph operator with one hop; anything else raises an error. Default is
        ``False``.
    process_noise, observation_noise, observation_model
        Noise levels and measurement model, as for
        :class:`~koopman_graph.adaptation.KoopmanObserver`.
    sparse_group, sparse_method, sparse_threshold
        Grouping, method, and threshold for graph operators, as for
        :func:`~koopman_graph.identification.identify_sparse_graph_factors`.
    rls_forgetting_factor, rls_regularization
        Forgetting factor in ``(0, 1]`` and initial covariance for per-node operators,
        as for :class:`~koopman_graph.adaptation.RecursiveKoopmanAdapter`.
    em_iterations : int
        Largest number of iterations per call. Iteration stops early once the operator
        changes by less than ``1e-4`` of its norm.

    Notes
    -----
    The noise levels are inputs, not estimates, and wrong values bias the operator. The
    estimate also needs an observation model that is close to linear. The iteration
    converges to a local optimum, so a poor starting operator may need more iterations
    or calls.
    """

    def __init__(
        self,
        model: ModeShapeModel,
        *,
        claim_homomorphism: bool = False,
        process_noise: float = 1e-3,
        observation_noise: float = 1e-2,
        observation_model: ObservationModel = "latent_encode",
        sparse_group: SparseFactorGroup = "self_nbr",
        sparse_method: SparseFactorMethod = "group_lasso",
        sparse_threshold: float = 0.0,
        rls_forgetting_factor: float = 0.99,
        rls_regularization: float = 1e3,
        em_iterations: int = 20,
    ) -> None:
        """Set up the state estimator and the operator fit.

        Parameters
        ----------
        model : ModeShapeModel
            Fitted model whose operator is updated in place.
        claim_homomorphism : bool, optional
            Require an encoder that treats nodes separately and a graph operator.
            Default is ``False``.
        process_noise : float, optional
            Variance of the process noise per step. Default is ``1e-3``.
        observation_noise : float, optional
            Variance of the measurement noise. Default is ``1e-2``.
        observation_model : {"latent_encode", "decoder_jacobian"}, optional
            How readings enter the filter. Default is ``"latent_encode"``.
        sparse_group : {"none", "self_nbr", "orbit"}, optional
            Which entries of the graph matrices are kept or removed together. Default is
            ``"self_nbr"``.
        sparse_method : {"stlsq", "group_lasso"}, optional
            Method for finding sparse graph matrices. Default is ``"group_lasso"``.
        sparse_threshold : float, optional
            Smallest norm of a group to keep. Default is ``0.0``, which keeps all.
        rls_forgetting_factor : float, optional
            Forgetting factor for per-node operators. Default is ``0.99``.
        rls_regularization : float, optional
            Initial covariance for per-node operators. Default is ``1e3``.
        em_iterations : int, optional
            Largest number of iterations per call. Default is ``20``.

        Raises
        ------
        ValueError
            If ``claim_homomorphism=True`` and its condition does not hold, or a graph
            operator is not dense, has more than one hop or node groups, uses
            ``adjacency="dual_random_walk"``, or is ``koopman="hodge"``.
        TypeError
            If the operator is of another kind.
        """
        _require_separable_graph_operator(
            model,
            claim_homomorphism=claim_homomorphism,
        )
        if em_iterations < 1:
            msg = f"em_iterations must be >= 1, got {em_iterations}"
            raise ValueError(msg)
        koopman = model.koopman
        if isinstance(koopman, GraphKoopmanOperator):
            if int(koopman.filter_degree) != 1:
                msg = (
                    "JointStateTopologyObserver graph path requires "
                    f"filter_degree=1, got {koopman.filter_degree}"
                )
                raise ValueError(msg)
            if type(koopman) is not GraphKoopmanOperator:
                msg = (
                    "JointStateTopologyObserver does not support "
                    f"{type(koopman).__name__}"
                )
                raise ValueError(msg)
            if koopman.adjacency not in ("symmetric", "random_walk"):
                msg = (
                    "JointStateTopologyObserver does not support "
                    f"adjacency={koopman.adjacency!r}"
                )
                raise ValueError(msg)
            if _has_node_groups(koopman):
                msg = "JointStateTopologyObserver does not support node groups"
                raise ValueError(msg)
            if koopman.parameterization != "dense":
                msg = (
                    "JointStateTopologyObserver graph path requires "
                    "parameterization='dense'"
                )
                raise ValueError(msg)
            self._rls: RecursiveKoopmanAdapter | None = None
            self._rls_mode: str | None = None
        elif isinstance(koopman, ContinuousKoopmanOperator):
            self._rls = RecursiveKoopmanAdapter.from_operator(
                koopman,
                mode="continuous",
                forgetting_factor=rls_forgetting_factor,
                regularization=rls_regularization,
                delta_t=float(model.time_step),
            )
            self._rls_mode = "continuous"
        elif isinstance(koopman, KoopmanOperator):
            self._rls = RecursiveKoopmanAdapter.from_operator(
                koopman,
                mode="discrete",
                forgetting_factor=rls_forgetting_factor,
                regularization=rls_regularization,
            )
            self._rls_mode = "discrete"
        else:
            msg = (
                "JointStateTopologyObserver supports GraphKoopmanOperator, "
                "KoopmanOperator, or ContinuousKoopmanOperator, got "
                f"{type(koopman).__name__}"
            )
            raise TypeError(msg)

        if getattr(model, "n_delays", 1) > 1:
            msg = "JointStateTopologyObserver does not support models with n_delays > 1"
            raise ValueError(msg)

        self.model = model
        self.claim_homomorphism = bool(claim_homomorphism)
        self.sparse_group: SparseFactorGroup = sparse_group
        self.sparse_method: SparseFactorMethod = sparse_method
        self.sparse_threshold = float(sparse_threshold)
        self.em_iterations = int(em_iterations)
        self.observer = KoopmanObserver(
            model,
            process_noise=process_noise,
            observation_noise=observation_noise,
            observation_model=observation_model,
            # A silent node that starts at zero, far from its true value, would pass for
            # a change of the rules. For least-squares models this only sets the start.
            graph_diffusion_warm_start=isinstance(model.encoder, DictionaryLift),
            diffusion_iterations=_HOPS,
        )

    def filter_and_adapt(self, sequence: GraphSnapshotSequence) -> JointObserverResult:
        """Update the operator on a window of data and estimate the states.

        The update starts at the first snapshot in which any node reports.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots on graphs with one node type, at least two. Masked readings are
            allowed. Models with control inputs need ``control_inputs``.

        Returns
        -------
        JointObserverResult
            Filtered states and the operator fit. The model already has the new
            operator.

        Raises
        ------
        ValueError
            If there are fewer than two snapshots or controls are missing.
        """
        if len(sequence) < 2:
            msg = f"filter_and_adapt requires T >= 2 snapshots, got T={len(sequence)}"
            raise ValueError(msg)
        if self.model.control_dim > 0 and sequence.control_inputs is None:
            msg = "a controlled operator needs a sequence with control_inputs"
            raise ValueError(msg)
        window = _from_first_reading(sequence)
        _, graphs = self.observer._prepare(window)
        koopman = self.model.koopman
        report: SparseFactorReport | None = None
        steps: tuple[AdaptationStepResult, ...] = ()
        if isinstance(koopman, GraphKoopmanOperator):
            for _ in range(self.em_iterations):
                previous = torch.cat([koopman.K_self, koopman.K_nbr]).detach().clone()
                moments = self.observer.smooth_moments(window)
                report = self._fit_graph_factors(koopman, graphs, moments)
                _write_graph_factors(koopman, report.K_self, report.K_nbr)
                if _converged(previous, torch.cat([koopman.K_self, koopman.K_nbr])):
                    break
        else:
            assert self._rls is not None
            start = self._rls
            for _ in range(self.em_iterations):
                previous = koopman.matrix.detach().clone()
                moments = self.observer.smooth_moments(window)
                # Every iteration uses this window once, from the same prior.
                self._rls = copy.deepcopy(start)
                steps = self._update_dense(self._rls, graphs, moments)
                self._rls.apply_to(koopman)
                if _converged(previous, koopman.matrix):
                    break
        return JointObserverResult(
            filter=self.observer.filter(sequence),
            sparse_factors=report,
            rls_steps=steps,
        )

    def _fit_graph_factors(
        self,
        koopman: GraphKoopmanOperator,
        sequence: GraphSnapshotSequence,
        moments: SmootherMoments,
    ) -> SparseFactorReport:
        """Fit the graph matrices to the smoothed moments.

        Parameters
        ----------
        koopman : GraphKoopmanOperator
            Operator that sets the adjacency normalization and the control matrix.
        sequence : GraphSnapshotSequence
            Snapshots that supply graphs and controls.
        moments : SmootherMoments
            Smoothed moments of the latent states.

        Returns
        -------
        SparseFactorReport
            Fitted matrices in the data type of the latent states.
        """
        latents = moments.latents.cpu().to(dtype=torch.float64)
        covs = moments.covariances.cpu().to(dtype=torch.float64)
        cross = moments.cross_covariances.cpu().to(dtype=torch.float64)
        t_steps, n_nodes, d = latents.shape
        blocks = (n_nodes, d, n_nodes, d)
        identity = torch.eye(n_nodes, dtype=torch.float64)
        # The control matrix is fixed, so its contribution to the target is the
        # operator step from the zero state.
        offsets = self.observer._control_biases(
            sequence,
            state_dim=n_nodes * d,
            device=moments.latents.device,
            dtype=moments.latents.dtype,
        )
        total = torch.zeros(3 * d, 3 * d, dtype=torch.float64)
        sums = []
        for t in range(t_steps - 1):
            # Use the graph after the step, as in training and forecasts.
            snap = sequence[t + 1]
            edge_index = snap.edge_index.detach().cpu()
            weight = snapshot_edge_weight(snap)
            weight = None if weight is None else weight.detach().cpu()
            if koopman.adjacency == "random_walk":
                shift = dense_random_walk_normalized_adjacency(
                    edge_index,
                    n_nodes,
                    edge_weight=weight,
                    dtype=torch.float64,
                    direction="forward",
                )
            else:
                shift = dense_symmetric_normalized_adjacency(
                    edge_index,
                    n_nodes,
                    edge_weight=weight,
                    dtype=torch.float64,
                )
            sums.append(shift.sum(dim=1))
            offset = offsets[t].cpu().to(dtype=torch.float64).reshape(n_nodes, d)
            source = latents[t]
            target = latents[t + 1] - offset
            rows = torch.cat([source, shift @ source, target], dim=1)
            total += rows.T @ rows
            # Covariance terms: sum_ij W_ij Cov(z_i, z_j) for each pair.
            now, after = covs[t].reshape(blocks), covs[t + 1].reshape(blocks)
            lag = cross[t].reshape(blocks)
            terms = {
                (0, 0): torch.einsum("ij,iajb->ab", identity, now),
                (0, 1): torch.einsum("ij,iajb->ab", shift, now),
                (1, 1): torch.einsum("ij,iajb->ab", shift.T @ shift, now),
                (2, 0): torch.einsum("ij,iajb->ab", identity, lag),
                (2, 1): torch.einsum("ij,iajb->ab", shift, lag),
                (2, 2): torch.einsum("ij,iajb->ab", identity, after),
            }
            for (row, col), value in terms.items():
                total[row * d : (row + 1) * d, col * d : (col + 1) * d] += value
                if row != col:
                    total[col * d : (col + 1) * d, row * d : (row + 1) * d] += value.T

        pseudo = _pseudo_rows(total)
        design, response = pseudo[:, : 2 * d], pseudo[:, 2 * d :]
        constant = self.observer._sources()[2].cpu()
        reached = torch.cat(sums)
        if float(reached.max() - reached.min()) <= 1e-9 * float(reached.abs().max()):
            # What a constant gives at the neighbors repeats the constant itself, unless
            # nodes read their neighbors with different weights in total.
            design[:, d:][:, constant] = 0.0
        # Without links, only rounding is left of the neighbors.
        design[:, total.diagonal()[: 2 * d] == 0.0] = 0.0
        masks = _group_masks(self.sparse_group, d, device=design.device)
        if self.sparse_method == "stlsq":
            stacked = _stlsq_factors(
                design,
                response,
                masks,
                threshold=self.sparse_threshold,
                max_iter=DEFAULT_STLSQ_MAX_ITER,
            )
        else:
            stacked = _ista_group_lasso(
                design,
                response,
                masks,
                threshold=self.sparse_threshold,
                max_iter=DEFAULT_GROUP_LASSO_MAX_ITER,
            )
        # It stays what it is, whatever the data say.
        stacked[:, constant] = 0.0
        stacked[:d][constant, constant] = 1.0
        n_samples = (t_steps - 1) * n_nodes
        residual = (design @ stacked - response).square().sum() / (n_samples * d)
        stacked = stacked.to(device=moments.latents.device, dtype=moments.latents.dtype)
        k_self = stacked[:d].T.contiguous()
        k_nbr = stacked[d:].T.contiguous()
        return SparseFactorReport(
            K_self=k_self,
            K_nbr=k_nbr,
            active_mask_self=k_self.abs() > 0,
            active_mask_nbr=k_nbr.abs() > 0,
            residual=float(residual.item()),
            nnz=int((stacked != 0).sum().item()),
            n_samples=n_samples,
            method=self.sparse_method,
            group=self.sparse_group,
            threshold=self.sparse_threshold,
        )

    def _update_dense(
        self,
        adapter: RecursiveKoopmanAdapter,
        sequence: GraphSnapshotSequence,
        moments: SmootherMoments,
    ) -> tuple[AdaptationStepResult, ...]:
        """Update the per-node operator with the smoothed moments.

        Parameters
        ----------
        adapter : RecursiveKoopmanAdapter
            Adapter to update, in place.
        sequence : GraphSnapshotSequence
            Snapshots that supply controls and time steps.
        moments : SmootherMoments
            Smoothed moments of the latent states.

        Returns
        -------
        tuple of AdaptationStepResult
            One result per step.
        """
        latents = moments.latents.cpu().to(dtype=torch.float64)
        covs = moments.covariances.cpu().to(dtype=torch.float64)
        cross = moments.cross_covariances.cpu().to(dtype=torch.float64)
        t_steps, n_nodes, d = latents.shape
        blocks = (n_nodes, d, n_nodes, d)
        width = d + adapter.control_dim
        results: list[AdaptationStepResult] = []
        for t in range(t_steps - 1):
            controls = _node_controls(sequence, t, adapter.control_dim)
            rows = torch.cat([latents[t], controls, latents[t + 1]], dim=1)
            total = rows.T @ rows
            now = torch.einsum("iaib->ab", covs[t].reshape(blocks))
            after = torch.einsum("iaib->ab", covs[t + 1].reshape(blocks))
            lag = torch.einsum("iaib->ab", cross[t].reshape(blocks))
            total[:d, :d] += now
            total[width:, width:] += after
            total[width:, :d] += lag
            total[:d, width:] += lag.T
            pseudo = _pseudo_rows(total)
            delta_t = None
            if self._rls_mode == "continuous":
                delta_t = resolve_pair_delta_t(
                    sequence,
                    t,
                    default_time_step=float(self.model.time_step),
                )
            results.append(
                adapter.update(
                    pseudo[:, :d],
                    pseudo[:, width:],
                    control=pseudo[:, d:width] if adapter.control_dim > 0 else None,
                    delta_t=delta_t,
                )
            )
        return tuple(results)
