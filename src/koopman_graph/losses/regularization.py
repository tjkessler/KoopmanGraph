"""Penalties on growing eigenvalues and on the size of matrix entries."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.data.hetero_layout import stacked_latent_numel
from koopman_graph.graph_utils import KoopmanPropagator
from koopman_graph.graph_utils.topology import (
    dense_random_walk_normalized_adjacency,
    dense_symmetric_normalized_adjacency,
)
from koopman_graph.operators.continuous_graph import ContinuousGraphKoopmanOperator
from koopman_graph.operators.continuous_hetero import (
    ContinuousHeteroGraphKoopmanOperator,
)
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.heterogeneous import HeteroGraphKoopmanOperator
from koopman_graph.operators.hodge import HodgeKoopmanOperator
from koopman_graph.operators.hypergraph import HypergraphKoopmanOperator
from koopman_graph.operators.mixture import MixtureKoopmanOperator
from koopman_graph.operators.parametric import ParametricKoopmanOperator
from koopman_graph.operators.stable import is_undirected_topology
from koopman_graph.operators.switched import SwitchedKoopmanOperator
from koopman_graph.protocols import DynamicsMode

# Networks whose spectrum does not split into ``d × d`` blocks need an
# ``O((N·d)^3)`` eigendecomposition. Above this size the penalty is skipped
# with an :class:`EigenvaluePenaltySkippedWarning`.
MAX_ASSEMBLED_EIGREG_SIZE = 4096
# Up to this many nodes the eigenvalues of the graph filter are computed exactly.
# Larger undirected graphs use a grid over the interval ``[-1, 1]`` that
# contains them.
MAX_EXACT_FILTER_NODES = 2048
_FILTER_GRID_POINTS = 65


_MULTI_MATRIX_OPERATORS = (
    SwitchedKoopmanOperator,
    MixtureKoopmanOperator,
    ParametricKoopmanOperator,
)


class EigenvaluePenaltySkippedWarning(UserWarning):
    """The eigenvalue penalty was requested but could not be computed.

    The term is zero, so nothing keeps modes from growing. Use
    ``koopman_parameterization="stable"`` or a smaller graph.
    """


class EigenvalueRegularizationLoss(nn.Module):
    """Penalty on eigenvalues that make the model grow.

    In discrete time, eigenvalues outside the unit circle are penalized:

    .. math::

        \\mathcal{L}_{\\mathrm{eig}} =
        \\mathrm{mean}\\big(\\max(|\\lambda_i| - 1, 0)^2\\big)

    In continuous time, positive real parts are penalized in the same way. For stability
    by construction instead of a penalty, use ``koopman_parameterization="stable"``.

    Which eigenvalues are used depends on the operator:

    * One matrix for all nodes: its eigenvalues. Switched, mixture, and parametric
      operators: the penalty is averaged over their matrices.
    * Graph operators: the eigenvalues of the whole network. They come from one
      ``d × d`` problem per eigenvalue of the normalized adjacency, at a cost of
      ``O(N d^3)``. Above 2048 nodes, undirected graphs use a grid of 65 values
      in ``[-1, 1]`` instead, which covers every undirected graph.
    * Other network operators: those of the assembled ``N·d`` matrix. Above a
      size of 4096 the penalty is skipped with an
      :class:`EigenvaluePenaltySkippedWarning`.
    * ``sparsity="distributed"``: the largest ones only, for operators that
      support it.

    The penalty is zero for ``"stable"``, ``"schur"``, ``"lyapunov"``, and
    ``"dissipative"``, whose matrices cannot have growing eigenvalues. Except for
    ``"stable"``, this says nothing about the whole network. It is also zero for
    ``"auxiliary_spectral"``, without a warning, although its modes can grow.
    """

    def __init__(self) -> None:
        """Start without a stored graph."""
        super().__init__()
        self._last_filter: (
            tuple[tuple[object, ...], Tensor, Tensor | None, Tensor] | None
        ) = None

    def forward(
        self,
        koopman: KoopmanPropagator,
        *,
        dynamics_mode: DynamicsMode = "discrete",
        edge_index: Tensor | None = None,
        num_nodes: int | None = None,
        edge_weight: Tensor | None = None,
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Return the penalty for an operator.

        Parameters
        ----------
        koopman : KoopmanOperatorContract
            The operator.
        dynamics_mode : {"discrete", "continuous", "stochastic"}, optional
            Time model of the operator. ``"stochastic"`` is treated like ``"discrete"``,
            which is the default.
        edge_index : Tensor or None, optional
            Edges. Required for ``"dense"`` and ``"odo"`` graph operators.
        num_nodes : int or None, optional
            Number of nodes. Required for every operator that couples nodes.
        edge_weight : Tensor or None, optional
            Edge weights.
        hyperedge_index : Tensor or None, optional
            Hyperedges. Required for hypergraph operators.
        hyperedge_weight : Tensor or None, optional
            Hyperedge weights.
        edge_indices : sequence of Tensor or None, optional
            Edges per relation. Required for operators with several edge types.
        edge_weights : sequence of Tensor or None, optional
            Weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes per type, with several node types.

        Returns
        -------
        Tensor
            The penalty. It is zero, with a warning, if the network is too large.

        Raises
        ------
        ValueError
            If ``dynamics_mode`` is unknown, or if the operator needs a graph and none
            was given.
        """
        if dynamics_mode not in {"discrete", "continuous", "stochastic"}:
            msg = (
                "dynamics_mode must be 'discrete', 'continuous', or "
                f"'stochastic', got {dynamics_mode!r}"
            )
            raise ValueError(msg)

        if isinstance(koopman, _MULTI_MATRIX_OPERATORS):
            penalties = [
                self.forward(mode, dynamics_mode=dynamics_mode)
                for mode in koopman.modes
            ]
            return torch.stack(penalties).mean()

        device = next(koopman.parameters()).device
        if koopman.parameterization in {"dissipative", "auxiliary_spectral", "stable"}:
            return torch.zeros((), device=device)

        if koopman.parameterization in {"schur", "lyapunov"}:
            bound = koopman.bound_metric()
            if dynamics_mode == "continuous":
                violation = torch.relu(bound)
            else:
                violation = torch.relu(bound - 1.0)
            return violation**2

        block_eigenvalues = self._block_eigenvalues(
            koopman,
            edge_index=edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
        )
        if block_eigenvalues is not None:
            if dynamics_mode == "continuous":
                violation = torch.relu(block_eigenvalues.real)
            else:
                violation = torch.relu(block_eigenvalues.abs() - 1.0)
            return (violation**2).mean()

        if getattr(koopman, "sparsity", None) == "distributed":
            eigenvalues = _distributed_eigreg_eigenvalues(
                koopman,
                edge_index=edge_index,
                num_nodes=num_nodes,
                edge_weight=edge_weight,
                edge_indices=edge_indices,
                edge_weights=edge_weights,
            )
            if eigenvalues is None:
                _warn_penalty_skipped(koopman, "this distributed operator")
                return torch.zeros((), device=device)
            if dynamics_mode == "continuous":
                violation = torch.relu(eigenvalues.real)
            else:
                violation = torch.relu(eigenvalues.abs() - 1.0)
            return (violation**2).mean()

        if _assembled_eigreg_exceeds_ceiling(
            koopman,
            num_nodes=num_nodes,
            num_nodes_dict=num_nodes_dict,
        ):
            _warn_penalty_skipped(
                koopman, f"an assembled size above {MAX_ASSEMBLED_EIGREG_SIZE}"
            )
            return torch.zeros((), device=device)

        matrix = self._spectrum_matrix(
            koopman,
            edge_index=edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
        )
        eigenvalues = _linalg.eigvals(matrix)
        if dynamics_mode == "continuous":
            violation = torch.relu(eigenvalues.real)
        else:
            violation = torch.relu(eigenvalues.abs() - 1.0)
        return (violation**2).mean()

    def _block_eigenvalues(
        self,
        koopman: KoopmanPropagator,
        *,
        edge_index: Tensor | None,
        num_nodes: int | None,
        edge_weight: Tensor | None,
    ) -> Tensor | None:
        """Return the eigenvalues of a network from ``d × d`` blocks, if possible.

        Parameters
        ----------
        koopman : KoopmanPropagator
            The operator.
        edge_index : Tensor or None
            Edges.
        num_nodes : int or None
            Number of nodes.
        edge_weight : Tensor or None
            Edge weights.

        Returns
        -------
        Tensor or None
            Eigenvalues with shape ``(M, d)`` for ``M`` eigenvalues of the graph filter,
            or ``None`` if the operator has no such blocks.
        """
        if edge_index is None or num_nodes is None:
            return None
        if isinstance(koopman, HodgeKoopmanOperator):
            return None
        if isinstance(koopman, GraphKoopmanOperator):
            if (
                koopman.uses_orbit_selves
                or koopman.auto_orbits
                or koopman.isotypic_symmetry
            ):
                return None
            factors = koopman._kronecker_hop_matrices()
        elif isinstance(koopman, ContinuousGraphKoopmanOperator):
            factors = (koopman.L_self, koopman.L_nbr)
            if koopman.sparsity == "block_diagonal":
                # In continuous time this mode ignores the coupling in the forward
                # step. The discrete operator ignores it only in the inverse.
                return _linalg.eigvals(factors[0]).unsqueeze(0)
        else:
            return None
        if koopman.adjacency not in ("symmetric", "random_walk"):
            return None
        mu = self._filter_eigenvalues(
            edge_index, num_nodes, edge_weight, koopman.adjacency, factors[0].dtype
        )
        if mu is None:
            return None
        blocks = factors[0].to(mu.dtype).expand(mu.shape[0], -1, -1)
        for power, factor in enumerate(factors[1:], start=1):
            blocks = blocks + (mu**power)[:, None, None] * factor.to(mu.dtype)
        return _linalg.eigvals(blocks)

    def _filter_eigenvalues(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None,
        adjacency: str,
        dtype: torch.dtype,
    ) -> Tensor | None:
        """Return the eigenvalues of the normalized adjacency, reusing the last ones.

        Parameters
        ----------
        edge_index : Tensor
            Edges.
        num_nodes : int
            Number of nodes.
        edge_weight : Tensor or None
            Edge weights. No gradient flows into them.
        adjacency : str
            ``"symmetric"`` or ``"random_walk"``.
        dtype : torch.dtype
            Real data type of the operator.

        Returns
        -------
        Tensor or None
            Real values for undirected graphs and complex ones for directed graphs.
            ``None`` for directed graphs that are too large.
        """
        weight = None if edge_weight is None else edge_weight.detach()
        last = self._last_filter
        if (
            last is not None
            and last[0] == (num_nodes, adjacency, dtype, edge_index.device)
            and torch.equal(last[1], edge_index)
            and (last[2] is None) == (weight is None)
            and (weight is None or torch.equal(last[2], weight))
        ):
            return last[3]
        undirected = is_undirected_topology(edge_index, num_nodes, weight)
        if num_nodes > MAX_EXACT_FILTER_NODES:
            if not undirected:
                return None
            return torch.linspace(
                -1.0, 1.0, _FILTER_GRID_POINTS, dtype=dtype, device=edge_index.device
            )
        if undirected or adjacency == "symmetric":
            dense = dense_symmetric_normalized_adjacency(
                edge_index, num_nodes, edge_weight=weight, dtype=dtype
            )
        else:
            dense = dense_random_walk_normalized_adjacency(
                edge_index,
                num_nodes,
                edge_weight=weight,
                dtype=dtype,
                direction="forward",
            )
        # On undirected graphs both normalizations have the same eigenvalues.
        mu = _linalg.eigvalsh(dense) if undirected else _linalg.eigvals(dense)
        self._last_filter = (
            (num_nodes, adjacency, dtype, edge_index.device),
            edge_index.clone(),
            None if weight is None else weight.clone(),
            mu,
        )
        return mu

    @staticmethod
    def _spectrum_matrix(
        koopman: KoopmanPropagator,
        *,
        edge_index: Tensor | None,
        num_nodes: int | None,
        edge_weight: Tensor | None,
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Return the matrix whose eigenvalues are penalized.

        Parameters
        ----------
        koopman : KoopmanOperatorContract
            The operator.
        edge_index : Tensor or None
            Edges, for graph operators.
        num_nodes : int or None
            Number of nodes, for operators that couple nodes.
        edge_weight : Tensor or None
            Edge weights.
        hyperedge_index : Tensor or None, optional
            Hyperedges, for hypergraph operators.
        hyperedge_weight : Tensor or None, optional
            Hyperedge weights.
        edge_indices : sequence of Tensor or None, optional
            Edges per relation, for operators with several edge types.
        edge_weights : sequence of Tensor or None, optional
            Weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes per type, with several node types.

        Returns
        -------
        Tensor
            The shared matrix, or that of the whole network.

        Raises
        ------
        ValueError
            If the operator needs a graph and none was given.
        """
        if isinstance(koopman, HeteroGraphKoopmanOperator):
            if edge_indices is None or num_nodes is None:
                msg = (
                    "edge_indices and num_nodes are required for "
                    "EigenvalueRegularizationLoss on HeteroGraphKoopmanOperator "
                    "dense/odo modes (topology-coupled effective operator); "
                    "the per-node contract matrix K_self is not a substitute"
                )
                raise ValueError(msg)
            return koopman.effective_matrix(
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
            )
        if isinstance(koopman, HypergraphKoopmanOperator):
            if hyperedge_index is None or num_nodes is None:
                msg = (
                    "hyperedge_index and num_nodes are required for "
                    "EigenvalueRegularizationLoss on HypergraphKoopmanOperator "
                    "dense/odo modes (topology-coupled effective operator); "
                    "the per-node contract matrix K_self is not a substitute"
                )
                raise ValueError(msg)
            return koopman.effective_matrix(
                hyperedge_index,
                num_nodes,
                hyperedge_weight=hyperedge_weight,
            )
        if isinstance(koopman, ContinuousGraphKoopmanOperator):
            if edge_index is None or num_nodes is None:
                msg = (
                    "edge_index and num_nodes are required for "
                    "EigenvalueRegularizationLoss on "
                    "ContinuousGraphKoopmanOperator dense/odo modes "
                    "(topology-coupled effective generator); the per-node "
                    "contract matrix L_self is not a substitute"
                )
                raise ValueError(msg)
            return koopman.effective_generator(
                edge_index,
                num_nodes,
                edge_weight=edge_weight,
            )
        if isinstance(koopman, ContinuousHeteroGraphKoopmanOperator):
            if edge_indices is None or num_nodes is None:
                msg = (
                    "edge_indices and num_nodes are required for "
                    "EigenvalueRegularizationLoss on "
                    "ContinuousHeteroGraphKoopmanOperator dense/odo modes "
                    "(topology-coupled effective generator); the per-node "
                    "contract matrix L_self is not a substitute"
                )
                raise ValueError(msg)
            return koopman._step_generator(
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
            )
        if not isinstance(koopman, GraphKoopmanOperator):
            return koopman.matrix
        if edge_index is None or num_nodes is None:
            msg = (
                "edge_index and num_nodes are required for "
                "EigenvalueRegularizationLoss on GraphKoopmanOperator "
                "dense/odo modes (topology-coupled effective operator); "
                "the per-node contract matrix K_self is not a substitute"
            )
            raise ValueError(msg)
        return koopman.effective_matrix(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
        )


def _warn_penalty_skipped(koopman: KoopmanPropagator, reason: str) -> None:
    """Warn that the eigenvalue penalty is zero.

    Parameters
    ----------
    koopman : KoopmanPropagator
        The operator.
    reason : str
        What prevented the computation.
    """
    warnings.warn(
        f"The eigenvalue penalty is not available for {type(koopman).__name__} "
        f"with {reason}; the term is zero and does not discourage unstable modes.",
        EigenvaluePenaltySkippedWarning,
        stacklevel=4,
    )


def _distributed_eigreg_eigenvalues(
    koopman: KoopmanPropagator,
    *,
    edge_index: Tensor | None,
    num_nodes: int | None,
    edge_weight: Tensor | None,
    edge_indices: Sequence[Tensor] | None,
    edge_weights: Sequence[Tensor | None] | None,
) -> Tensor | None:
    """Return the largest eigenvalues of a ``"distributed"`` operator, if possible.

    Parameters
    ----------
    koopman : KoopmanPropagator
        Operator with ``sparsity="distributed"``.
    edge_index, num_nodes, edge_weight
        Graph, for a :class:`~koopman_graph.operators.GraphKoopmanOperator`.
    edge_indices, edge_weights
        Edges per relation, for a
        :class:`~koopman_graph.operators.HeteroGraphKoopmanOperator`.

    Returns
    -------
    Tensor or None
        The eigenvalues, or ``None`` for hypergraph, continuous, and multi-type
        operators.

    Raises
    ------
    ValueError
        If the graph is missing.
    """
    from koopman_graph.operators.matrix_free import (
        DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES,
        spectrum_k_eff_graph,
        spectrum_k_eff_hetero,
    )

    if isinstance(koopman, GraphKoopmanOperator):
        if edge_index is None or num_nodes is None:
            msg = (
                "edge_index and num_nodes are required for "
                "EigenvalueRegularizationLoss on GraphKoopmanOperator "
                "with sparsity='distributed'"
            )
            raise ValueError(msg)
        koopman.ensure_orbit_binding(int(num_nodes), edge_index=edge_index)
        self_blocks = koopman.tied_self_blocks(int(num_nodes))
        dim = int(num_nodes) * int(koopman.latent_dim)
        # Fewer modes than the full size, so that an early Arnoldi stop is harmless.
        num_modes = min(DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES, max(1, dim // 2))
        try:
            result = spectrum_k_eff_graph(
                k_self=koopman.K_self if self_blocks is None else self_blocks,
                k_nbr=koopman.neighbor_factor(),
                edge_index=edge_index,
                num_nodes=int(num_nodes),
                num_modes=num_modes,
                adjacency=koopman.adjacency,
                edge_weight=edge_weight,
                k_bwd=None if koopman._bwd is None else koopman.K_bwd,
                tol=1e-4,
            )
        except ValueError:
            return None
        return result.eigenvalues

    if isinstance(koopman, HeteroGraphKoopmanOperator):
        if koopman.is_typed or koopman.is_rectangular or koopman.uses_orbit_selves:
            return None
        if edge_indices is None or num_nodes is None:
            msg = (
                "edge_indices and num_nodes are required for "
                "EigenvalueRegularizationLoss on HeteroGraphKoopmanOperator "
                "with sparsity='distributed'"
            )
            raise ValueError(msg)
        dim = int(num_nodes) * int(koopman.latent_dim)
        num_modes = min(DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES, max(1, dim // 2))
        try:
            result = spectrum_k_eff_hetero(
                k_self=koopman.K_self,
                k_relations=list(koopman.K_relations),
                edge_indices=edge_indices,
                num_nodes=int(num_nodes),
                num_modes=num_modes,
                normalization=koopman.normalization,
                edge_weights=edge_weights,
                tol=1e-4,
            )
        except ValueError:
            return None
        return result.eigenvalues

    # Other network operators have no such method.
    return None


def _assembled_eigreg_size(
    koopman: KoopmanPropagator,
    *,
    num_nodes: int | None,
    num_nodes_dict: Mapping[str, int] | None = None,
) -> int | None:
    """Return the size of the assembled network matrix, if there is one.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        The operator.
    num_nodes : int or None
        Number of nodes.
    num_nodes_dict : mapping of str to int or None, optional
        Number of nodes per type, with several node types.

    Returns
    -------
    int or None
        ``N·d``, or ``Σ N_τ·d_τ`` if types have different widths. ``None`` for operators
        that do not couple nodes.
    """
    if num_nodes is None:
        return None
    if isinstance(koopman, HeteroGraphKoopmanOperator) and koopman.is_rectangular:
        if num_nodes_dict is None or koopman.latent_dims is None:
            return None
        return stacked_latent_numel(
            koopman.node_types,
            num_nodes_dict,
            koopman.latent_dims,
        )
    return int(num_nodes) * int(koopman.latent_dim)


def _assembled_eigreg_exceeds_ceiling(
    koopman: KoopmanPropagator,
    *,
    num_nodes: int | None,
    num_nodes_dict: Mapping[str, int] | None = None,
) -> bool:
    """Return whether the network matrix is too large for the penalty.

    Parameters
    ----------
    koopman : KoopmanOperatorContract
        The operator.
    num_nodes : int or None
        Number of nodes.
    num_nodes_dict : mapping of str to int or None, optional
        Number of nodes per type, with several node types.

    Returns
    -------
    bool
        ``True`` for a size above :data:`MAX_ASSEMBLED_EIGREG_SIZE`.
    """
    from koopman_graph.operators import ContinuousGraphKoopmanOperator

    if koopman.parameterization not in {"dense", "odo"}:
        return False
    if not isinstance(
        koopman,
        (
            GraphKoopmanOperator,
            HypergraphKoopmanOperator,
            HeteroGraphKoopmanOperator,
            ContinuousGraphKoopmanOperator,
            ContinuousHeteroGraphKoopmanOperator,
        ),
    ):
        return False
    size = _assembled_eigreg_size(
        koopman,
        num_nodes=num_nodes,
        num_nodes_dict=num_nodes_dict,
    )
    if size is None:
        return False
    return size > MAX_ASSEMBLED_EIGREG_SIZE


class KoopmanSparsityLoss(nn.Module):
    """Penalty that favors a sparse operator.

    The default is the mean absolute value of the entries. With ``p < 1`` it is a
    smoothed power that favors zeros more strongly:

    .. math::

        \\mathcal{L}_{\\mathrm{sp}}
        = \\mathrm{mean}\\big((|K_{ij}|^2 + \\varepsilon)^{p/2}\\big)

    For graph operators, the entries of all self and neighbor matrices count, and for
    switched, mixture, and parametric operators those of all their matrices. A sparse
    operator couples few latent coordinates. That is not the same as few edges in the
    network, and it gives readable equations only if the coordinates themselves have a
    meaning.
    """

    def __init__(self, *, p: float = 1.0, eps: float = 1e-8) -> None:
        """Create the penalty.

        Parameters
        ----------
        p : float, optional
            Exponent in ``(0, 1]``. Default is ``1.0``.
        eps : float, optional
            Smoothing for ``p < 1``, positive. Default is ``1e-8``.

        Raises
        ------
        ValueError
            If ``p`` is not in ``(0, 1]`` or ``eps`` is not positive.
        """
        super().__init__()
        if not 0.0 < p <= 1.0:
            msg = f"p must be in (0, 1], got {p}"
            raise ValueError(msg)
        if eps <= 0.0:
            msg = f"eps must be positive, got {eps}"
            raise ValueError(msg)
        self.p = float(p)
        self.eps = float(eps)

    def forward(self, koopman: KoopmanPropagator) -> Tensor:
        """Return the penalty for an operator.

        Parameters
        ----------
        koopman : KoopmanOperatorContract
            The operator.

        Returns
        -------
        Tensor
            The penalty.
        """
        entries = self._target_entries(koopman)
        if self.p == 1.0:
            return entries.abs().mean()
        return (entries.square() + self.eps).pow(self.p / 2.0).mean()

    @staticmethod
    def _target_entries(koopman: KoopmanPropagator) -> Tensor:
        """Return the entries that are penalized.

        Parameters
        ----------
        koopman : KoopmanOperatorContract
            The operator.

        Returns
        -------
        Tensor
            The entries as a vector.
        """
        if isinstance(koopman, GraphKoopmanOperator):
            coupling = [factor.K for factor in koopman._coupling_factors()]
            if koopman.filter_degree == 0:
                coupling = []
        elif isinstance(koopman, HypergraphKoopmanOperator):
            coupling = [koopman.K_hedge]
            if koopman.incidence_mode == "dual_random_walk":
                coupling.append(koopman.K_bwd)
        elif isinstance(koopman, ContinuousGraphKoopmanOperator):
            coupling = [koopman.L_nbr]
            if koopman.adjacency == "dual_random_walk":
                coupling.append(koopman.L_bwd)
            return torch.cat([m.reshape(-1) for m in [koopman.L_self, *coupling]])
        elif isinstance(
            koopman, (HeteroGraphKoopmanOperator, ContinuousHeteroGraphKoopmanOperator)
        ):
            matrices = (
                koopman.orbit_self_matrices()
                if getattr(koopman, "uses_orbit_selves", False)
                else [module.matrix for module in koopman._self_modules()]
            )
            matrices += [
                koopman.relation_matrix(index) for index in range(koopman.num_relations)
            ]
            return torch.cat([matrix.reshape(-1) for matrix in matrices])
        elif isinstance(koopman, _MULTI_MATRIX_OPERATORS):
            return torch.cat([mode.matrix.reshape(-1) for mode in koopman.modes])
        else:
            return koopman.matrix.reshape(-1)
        selves = [koopman.K_self]
        if koopman.uses_orbit_selves:
            selves = koopman.orbit_self_matrices()
            if coupling and koopman._orbit_nbrs is not None:
                # The first orbit's matrix is the one listed above.
                coupling = koopman.orbit_nbr_matrices() + coupling[1:]
        return torch.cat([matrix.reshape(-1) for matrix in [*selves, *coupling]])
