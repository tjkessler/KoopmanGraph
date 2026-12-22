"""The Koopman operator with coupling between neighbors, in discrete time."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from koopman_graph.graph_utils.symmetry import OrbitMethod
from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
    build_stability_certificate,
    coupling_noise,
)
from koopman_graph.operators.stable import (
    StableGraphFactors,
    is_undirected_topology,
)

if TYPE_CHECKING:
    from koopman_graph.operators.joint_stability import JointStabilityCertificate
from koopman_graph.operators.control import (
    ControlMode,
    all_or_nothing,
    bilinear_state_control_term,
    broadcast_control_term,
    effective_bilinear_matrix,
    per_node_effective_bilinear_matrices,
)
from koopman_graph.operators.discrete import KoopmanOperator
from koopman_graph.operators.discrete_propagation import dense_inverse_or_pinv
from koopman_graph.operators.graph_types import (
    DISCRETE_GRAPH_ADJACENCY_MODES,
    GraphAdjacency,
    GraphSparsity,
)
from koopman_graph.operators.kronecker_spectrum import (
    kronecker_sum_spectrum_eligible,
    spectrum_k_eff_kronecker_polynomial,
)
from koopman_graph.operators.matrix_free import (
    DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES,
    flatten_node_latents,
    invert_k_eff_graph,
    leading_spectrum,
    spectrum_k_eff_graph,
    unflatten_node_latents,
)
from koopman_graph.operators.orbit_ties import OrbitTiedSelfMixin
from koopman_graph.operators.polynomial_graph import (
    apply_monomial_powers,
    dense_polynomial_kronecker,
    validate_filter_degree,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum

__all__ = [
    "GraphAdjacency",
    "GraphKoopmanOperator",
    "GraphSparsity",
]


def _has_node_groups(koopman: GraphKoopmanOperator) -> bool:
    """Return whether groups of nodes have, or will get, matrices of their own.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        The operator.

    Returns
    -------
    bool
        ``True`` with an orbit partition, automatic orbits, or isotypic symmetry.
    """
    return bool(
        koopman.uses_orbit_selves or koopman.auto_orbits or koopman.isotypic_symmetry
    )


class GraphKoopmanOperator(OrbitTiedSelfMixin, nn.Module):
    """One matrix for each node's own state and one for its neighbors.

    The step is::

        Z_next = Z @ K_self.T + (Â Z) @ K_nbr.T

    ``Z`` has shape ``(N, latent_dim)`` and ``Â`` is the normalized adjacency matrix.
    The number of parameters does not depend on the size of the graph, so a trained
    operator applies to other graphs. Select it with ``koopman="graph"``.

    ``adjacency`` sets the normalization:

    - ``"symmetric"``: ``Â = D^{-1/2} A D^{-1/2}``, for undirected graphs.
    - ``"random_walk"``: ``Â = D_out^{-1} A``. Each node averages the nodes its edges
      point to. This is the opposite of message passing in PyTorch Geometric.
    - ``"dual_random_walk"``: adds the term ``(Â_b Z) @ K_bwd.T`` with
      ``Â_b = D_in^{-1} A^T``, so influence can differ along and against the edges.

    - ``"laplacian"``: ``D_out - A`` in place of ``Â``. Row ``i`` sums the differences
      ``z_i - z_j`` over the neighbors, without dividing by the degree. This is the
      coupling of diffusion, of circuits, and of the swing equation. It has no bound
      that holds for every graph, so ``"stable"`` does not accept it.

    ``filter_degree`` sets how many hops one step reaches. Degree ``P`` adds a matrix
    ``K_k`` for each power ``Â^k`` with ``2 ≤ k ≤ P``. Degree ``0`` drops the coupling,
    as in :class:`~koopman_graph.KoopmanOperator`.

    Stacked over all nodes, the step is one matrix ``K_eff = I ⊗ K_self + Â ⊗ K_nbr``.
    Its eigenvalues decide growth and decay. With ``parameterization="stable"`` its
    spectral radius stays below ``max_spectral_radius`` on every undirected graph with
    non-negative weights. The other parameterizations limit each matrix separately, and
    the network can still be unstable; check it with :meth:`stability_certificate`.

    For irregular sampling use :class:`~koopman_graph.ContinuousGraphKoopmanOperator`.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    parameterization : Parameterization
        Parameterization of the self and neighbor matrices.
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}
        How the adjacency is normalized.
    filter_degree : int
        Number of hops one step reaches.
    sparsity : {"dense", "block_diagonal", "distributed"}
        How inverses and spectra are computed.
    max_spectral_radius : float
        Limit on the spectral radius: of the network for ``"stable"``, otherwise of each
        matrix.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph import GraphKoopmanOperator
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> operator = GraphKoopmanOperator(latent_dim=4, parameterization="stable")
    >>> z = torch.randn(3, 4)
    >>> operator.advance(z, edge_index=edge_index).shape
    torch.Size([3, 4])
    >>> network = operator.effective_matrix(edge_index, num_nodes=3)
    >>> network.shape
    torch.Size([12, 12])
    >>> bool(torch.linalg.eigvals(network).abs().max() < 1.0)
    True
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_spectral_radius: float = 1.0,
        control_dim: int = 0,
        control_mode: ControlMode = "additive",
        bilinear_rank: int | None = None,
        sparsity: GraphSparsity = "dense",
        adjacency: GraphAdjacency = "symmetric",
        filter_degree: int = 1,
        orbit_partition: Sequence[Sequence[int]] | None = None,
        auto_orbits: bool = False,
        orbit_method: OrbitMethod = "auto",
        isotypic_symmetry: bool = False,
    ) -> None:
        """Create the self, neighbor, and control matrices.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How ``K_self`` starts. Neighbor matrices start near zero and ``K_bwd`` at
            zero, except with ``"dissipative"``, ``"symplectic"``, and the stochastic
            parameterizations, whose matrices are never zero.
        init_scale : float, optional
            Noise scale of the initialization.
        parameterization : Parameterization, optional
            Parameterization of the self and neighbor matrices, described in
            :class:`~koopman_graph.KoopmanOperator`. ``"stable"`` treats them jointly.
            Default is ``"dense"``.
        max_spectral_radius : float, optional
            Limit on the spectral radius. Default is ``1.0``.
        control_dim : int, optional
            Number of control inputs. Default is ``0``.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step. Default is ``"additive"``.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        sparsity : {"dense", "block_diagonal", "distributed"}, optional
            Forward steps are the same for all three. ``"dense"`` (default) assembles
            the ``N·d × N·d`` matrix for exact inverses. ``"block_diagonal"`` inverts
            node by node, which is approximate. ``"distributed"`` never assembles the
            matrix: inverses are iterative and :meth:`spectrum` returns only the leading
            eigenvalues. It does not spread work over devices.
        adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}, \
optional
            How the adjacency is normalized. Default is ``"symmetric"``.
        filter_degree : int, optional
            Number of hops one step reaches. Default is ``1``. ``0`` removes the
            coupling.
        orbit_partition : sequence of sequence of int or None, optional
            Groups of nodes that share their own ``K_self`` and ``K_nbr``, for example
            symmetric positions in the graph. ``K_bwd`` and the matrices of higher hops
            stay common to all nodes. Takes precedence over ``auto_orbits``.
        auto_orbits : bool, optional
            Find such groups from the symmetries of the first graph. Needs the
            ``symmetry`` extra unless all groups are single nodes. Default is ``False``.
        orbit_method : {"auto", "exact"}, optional
            How ``auto_orbits`` finds the groups. Default is ``"auto"``.
        isotypic_symmetry : bool, optional
            Use the exact symmetry group of the graph for the groups and store its
            decomposition. Cannot be combined with ``auto_orbits`` or
            ``orbit_partition``. Default is ``False``.

        Raises
        ------
        ValueError
            If an option is unknown, ``filter_degree`` is not a non-negative integer, or
            options cannot be combined.
        """
        super().__init__()
        if sparsity not in {"dense", "block_diagonal", "distributed"}:
            msg = (
                "GraphKoopmanOperator sparsity must be 'dense', "
                f"'block_diagonal', or 'distributed', got {sparsity!r}"
            )
            raise ValueError(msg)
        if adjacency not in DISCRETE_GRAPH_ADJACENCY_MODES:
            accepted = ", ".join(sorted(DISCRETE_GRAPH_ADJACENCY_MODES))
            msg = (
                "GraphKoopmanOperator adjacency must be one of "
                f"{{{accepted}}}, got {adjacency!r}"
            )
            raise ValueError(msg)
        if adjacency == "laplacian" and parameterization == "stable":
            msg = (
                "parameterization='stable' needs a normalized adjacency; the "
                "eigenvalues of adjacency='laplacian' grow with the degrees"
            )
            raise ValueError(msg)
        if adjacency == "laplacian" and sparsity != "dense":
            msg = f"adjacency='laplacian' needs sparsity='dense', got {sparsity!r}"
            raise ValueError(msg)
        filter_degree = validate_filter_degree(filter_degree)

        self.latent_dim = latent_dim
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.parameterization = parameterization
        if parameterization in ("row_stochastic", "doubly_stochastic"):
            warnings.warn(
                f"parameterization={parameterization!r} makes K_self and K_nbr "
                "stochastic, so their sum has the eigenvalue 2 and forecasts double "
                "at every step. Use it with a per-node operator, or 'stable' here.",
                UserWarning,
                stacklevel=2,
            )
        self.max_spectral_radius = max_spectral_radius
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank
        self.sparsity = sparsity
        self.adjacency = adjacency
        self.filter_degree = filter_degree

        # The self operator also holds the control matrices.
        self._self = KoopmanOperator(
            latent_dim,
            init_mode=init_mode,
            init_scale=init_scale,
            parameterization=parameterization,
            max_spectral_radius=max_spectral_radius,
            control_dim=control_dim,
            control_mode=control_mode,
            bilinear_rank=bilinear_rank,
        )
        self._nbr = KoopmanOperator(
            latent_dim,
            init_mode="identity",
            init_scale=init_scale,
            parameterization=parameterization,
            max_spectral_radius=max_spectral_radius,
            control_dim=0,
        )
        self._bwd: KoopmanOperator | None
        if adjacency == "dual_random_walk":
            self._bwd = KoopmanOperator(
                latent_dim,
                init_mode="identity",
                init_scale=init_scale,
                parameterization=parameterization,
                max_spectral_radius=max_spectral_radius,
                control_dim=0,
            )
        else:
            self._bwd = None
        extra_hops = max(filter_degree - 1, 0)
        self._hop_factors: nn.ModuleList | None
        self._bwd_hop_factors: nn.ModuleList | None
        if extra_hops == 0:
            self._hop_factors = None
            self._bwd_hop_factors = None
        else:
            self._hop_factors = nn.ModuleList(
                [self._make_neighbor_factor() for _ in range(extra_hops)]
            )
            if adjacency == "dual_random_walk":
                self._bwd_hop_factors = nn.ModuleList(
                    [self._make_neighbor_factor() for _ in range(extra_hops)]
                )
            else:
                self._bwd_hop_factors = None
        self._stable: StableGraphFactors | None = None
        if parameterization == "stable":
            if orbit_partition is not None or auto_orbits or isotypic_symmetry:
                msg = (
                    "parameterization='stable' does not support orbit or isotypic "
                    "ties; use parameterization='dense' with them"
                )
                raise ValueError(msg)
            self._link_stable_factors()
        self._reset_neighbor_parameters()
        self._init_orbit_config(
            orbit_partition=orbit_partition,
            auto_orbits=auto_orbits,
            orbit_method=orbit_method,
            isotypic_symmetry=isotypic_symmetry,
        )

    def _coupling_factors(self) -> list[KoopmanOperator]:
        """Return all neighbor matrices in a fixed order.

        Returns
        -------
        list of KoopmanOperator
            ``K_nbr``, then ``K_bwd``, then higher forward and backward hops.
        """
        factors = [self._nbr]
        if self._bwd is not None:
            factors.append(self._bwd)
        factors.extend(self._hop_factors or ())
        factors.extend(self._bwd_hop_factors or ())
        return factors

    def _link_stable_factors(self) -> None:
        """Replace separate matrices by a set that is stable together."""
        couplings = self._coupling_factors()
        self._stable = StableGraphFactors(
            self.latent_dim,
            len(couplings),
            self.max_spectral_radius,
            shared_symmetric_filter=(
                self.adjacency == "symmetric" and len(couplings) == 1
            ),
            init_mode=self.init_mode,
            init_scale=self.init_scale,
        )
        for index, factor in enumerate([self._self, *couplings]):
            factor.link_stable_factor(self._stable, index)

    def _make_neighbor_factor(self) -> KoopmanOperator:
        """Create a neighbor matrix.

        Returns
        -------
        KoopmanOperator
            Matrix with the parameterization of this operator, without control.
        """
        return KoopmanOperator(
            self.latent_dim,
            init_mode="identity",
            init_scale=self.init_scale,
            parameterization=self.parameterization,
            max_spectral_radius=self.max_spectral_radius,
            control_dim=0,
        )

    def _reset_factor_parameters(
        self,
        module: KoopmanOperator,
        *,
        allow_noise: bool,
    ) -> None:
        """Set a neighbor matrix to its starting value.

        Parameters
        ----------
        module : KoopmanOperator
            Matrix to reset.
        allow_noise : bool
            Whether to add noise of size ``init_scale``.
        """
        if self.parameterization == "dense":
            dense_k = module.K
            with torch.no_grad():
                dense_k.zero_()
                if allow_noise and self.init_mode in {"identity_noise", "xavier"}:
                    dense_k.add_(coupling_noise(dense_k, self.init_scale))
            return

        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            if allow_noise and self.init_mode in {"identity_noise", "xavier"}:
                for parameter in module.parameters():
                    parameter.add_(coupling_noise(parameter, self.init_scale))

    def _reset_neighbor_parameters(self) -> None:
        """Set the neighbor matrices to their starting values.

        Matrices along the edges start near zero and those against the edges at zero, so
        that ``"dual_random_walk"`` starts as ``"random_walk"``.
        """
        orbit_nbrs = getattr(self, "_orbit_nbrs", None)
        modules = list(orbit_nbrs) if orbit_nbrs is not None else [self._nbr]
        for module in modules:
            self._reset_factor_parameters(module, allow_noise=True)
        if self._bwd is not None:
            self._reset_factor_parameters(self._bwd, allow_noise=False)
        if self._hop_factors is not None:
            for module in self._hop_factors:
                self._reset_factor_parameters(module, allow_noise=True)
        if self._bwd_hop_factors is not None:
            for module in self._bwd_hop_factors:
                self._reset_factor_parameters(module, allow_noise=False)

    def reset_parameters(self) -> None:
        """Reinitialize all matrices.

        Neighbor matrices return to their starting values near zero.
        """
        self.reset_orbit_selves()
        if self._stable is not None:
            self._stable.reset_parameters()
        self._nbr.reset_parameters()
        if self._bwd is not None:
            self._bwd.reset_parameters()
        if self._hop_factors is not None:
            for module in self._hop_factors:
                module.reset_parameters()
        if self._bwd_hop_factors is not None:
            for module in self._bwd_hop_factors:
                module.reset_parameters()
        self._reset_neighbor_parameters()

    @property
    def K_self(self) -> Tensor:
        """Self matrix with shape ``(latent_dim, latent_dim)``.

        With an orbit partition this is the matrix of the first group.
        :meth:`effective_matrix` contains all of them.

        Returns
        -------
        Tensor
            Current ``K_self``.
        """
        return self._self.K

    @property
    def K_nbr(self) -> Tensor:
        """Neighbor matrix with shape ``(latent_dim, latent_dim)``.

        With an orbit partition this is the matrix of the first group.

        Returns
        -------
        Tensor
            Current ``K_nbr``.
        """
        return self._nbr.K

    @property
    def K_fwd(self) -> Tensor:
        """Neighbor matrix along the edges, the same as :attr:`K_nbr`.

        Returns
        -------
        Tensor
            Current ``K_nbr``.
        """
        return self.K_nbr

    @property
    def K_bwd(self) -> Tensor:
        """Neighbor matrix against the edges, for ``"dual_random_walk"`` only.

        Returns
        -------
        Tensor
            Current ``K_bwd``.

        Raises
        ------
        AttributeError
            If ``adjacency`` is not ``"dual_random_walk"``.
        """
        if self._bwd is None:
            msg = "K_bwd is only available when adjacency='dual_random_walk'"
            raise AttributeError(msg)
        return self._bwd.K

    def receptive_field_hops(self) -> int:
        """Return how many hops one step reaches.

        Returns
        -------
        int
            ``filter_degree``.
        """
        return self.filter_degree

    def _kronecker_hop_matrices(self) -> tuple[Tensor, ...]:
        """Return the matrices ``(K_0, …, K_P)`` of all hops.

        ``K_0`` is ``K_self`` and ``K_1`` is ``K_nbr``.

        Returns
        -------
        tuple of Tensor
            ``filter_degree + 1`` matrices with shape ``(d, d)``.
        """
        hops: list[Tensor] = [self.K_self]
        if self.filter_degree >= 1:
            hops.append(self.K_nbr)
        if self.filter_degree >= 2:
            hops.extend(self._extra_hop_matrices())
        return tuple(hops)

    def _extra_hop_matrices(self) -> tuple[Tensor, ...]:
        """Return the matrices ``K_2, …, K_P`` along the edges.

        Returns
        -------
        tuple of Tensor
            Empty when ``filter_degree < 2``.
        """
        if self._hop_factors is None:
            return ()
        return tuple(module.K for module in self._hop_factors)

    def _extra_bwd_hop_matrices(self) -> tuple[Tensor, ...]:
        """Return the matrices of hops 2 and above against the edges.

        Returns
        -------
        tuple of Tensor
            Empty when there are none.
        """
        if self._bwd_hop_factors is None:
            return ()
        return tuple(module.K for module in self._bwd_hop_factors)

    def _require_unit_filter_degree(self, *, action: str) -> None:
        """Raise an error unless ``filter_degree`` is ``1``.

        Parameters
        ----------
        action : str
            What was attempted, for the error message.

        Raises
        ------
        ValueError
            If ``filter_degree != 1``.
        """
        if self.filter_degree == 1:
            return
        msg = (
            f"{action} requires filter_degree=1 (one-hop factorization); "
            f"got filter_degree={self.filter_degree}. Use sparsity='dense' "
            "for inverse when P!=1, or set filter_degree=1."
        )
        raise ValueError(msg)

    @property
    def matrix(self) -> Tensor:
        """Self matrix ``K_self``, not the matrix of the network.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``. For the network use
            :meth:`effective_matrix` and :meth:`spectrum`.
        """
        return self.K_self

    @property
    def K(self) -> Tensor:
        """Self matrix, the same as :attr:`K_self`.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return self.K_self

    @all_or_nothing
    def set_dense_matrices(
        self,
        k_self: Tensor,
        k_nbr: Tensor,
        *,
        k_bwd: Tensor | None = None,
        hop_matrices: Sequence[Tensor] | None = None,
        bwd_hop_matrices: Sequence[Tensor] | None = None,
        control_matrix: Tensor | None = None,
        bilinear_matrices: Tensor | None = None,
    ) -> None:
        """Overwrite the self, neighbor, and control matrices.

        Needs ``parameterization="dense"``. With an orbit partition, all groups get the
        same matrices.

        Parameters
        ----------
        k_self : Tensor
            New ``K_self`` with shape ``(latent_dim, latent_dim)``.
        k_nbr : Tensor
            New ``K_nbr`` with shape ``(latent_dim, latent_dim)``.
        k_bwd : Tensor or None, optional
            New ``K_bwd``, for ``"dual_random_walk"`` only. ``None`` leaves it
            unchanged.
        hop_matrices : sequence of Tensor or None, optional
            New matrices of hops ``2`` to ``filter_degree``. ``None`` leaves them
            unchanged.
        bwd_hop_matrices : sequence of Tensor or None, optional
            The same for the backward direction of ``"dual_random_walk"``.
        control_matrix : Tensor or None, optional
            New ``B`` with shape ``(control_dim, latent_dim)``. Required when
            ``control_dim > 0``.
        bilinear_matrices : Tensor or None, optional
            New ``N`` with shape ``(control_dim, latent_dim, latent_dim)``. Required
            when ``control_mode="bilinear"`` with full matrices.

        Raises
        ------
        ValueError
            If the operator is not dense, a matrix does not apply to the chosen
            ``adjacency`` or ``filter_degree``, or a shape is wrong.
        """
        if k_bwd is not None and self._bwd is None:
            msg = "k_bwd is only valid when adjacency='dual_random_walk'"
            raise ValueError(msg)
        extra = 0 if self._hop_factors is None else len(self._hop_factors)
        if hop_matrices is not None:
            if extra == 0:
                msg = "hop_matrices requires filter_degree >= 2"
                raise ValueError(msg)
            if len(hop_matrices) != extra:
                msg = (
                    "hop_matrices must have length "
                    f"{extra} (filter_degree-1), got {len(hop_matrices)}"
                )
                raise ValueError(msg)
        if bwd_hop_matrices is not None:
            if self._bwd_hop_factors is None:
                msg = (
                    "bwd_hop_matrices is only valid when "
                    "adjacency='dual_random_walk' and filter_degree >= 2"
                )
                raise ValueError(msg)
            if len(bwd_hop_matrices) != extra:
                msg = (
                    "bwd_hop_matrices must have length "
                    f"{extra} (filter_degree-1), got {len(bwd_hop_matrices)}"
                )
                raise ValueError(msg)
        if self._orbit_selves is None:
            self._self.set_dense_matrix(
                k_self,
                control_matrix=control_matrix,
                bilinear_matrices=bilinear_matrices,
            )
        else:
            for orbit_id, module in enumerate(self._orbit_selves):
                module.set_dense_matrix(
                    k_self,
                    control_matrix=control_matrix if orbit_id == 0 else None,
                    bilinear_matrices=bilinear_matrices if orbit_id == 0 else None,
                )
        if self._orbit_nbrs is None:
            self._nbr.set_dense_matrix(k_nbr, control_matrix=None)
        else:
            for module in self._orbit_nbrs:
                module.set_dense_matrix(k_nbr, control_matrix=None)
        if k_bwd is not None:
            assert self._bwd is not None
            self._bwd.set_dense_matrix(k_bwd, control_matrix=None)
        if hop_matrices is not None:
            assert self._hop_factors is not None
            for module, matrix in zip(self._hop_factors, hop_matrices, strict=True):
                module.set_dense_matrix(matrix, control_matrix=None)
        if bwd_hop_matrices is not None:
            assert self._bwd_hop_factors is not None
            for module, matrix in zip(
                self._bwd_hop_factors, bwd_hop_matrices, strict=True
            ):
                module.set_dense_matrix(matrix, control_matrix=None)

    def bound_metric(self) -> Tensor:
        """Return the largest bound among the self and neighbor matrices.

        With ``parameterization="stable"`` this bounds the spectral radius of the whole
        network, on every graph with non-negative weights (undirected ones for
        ``adjacency="symmetric"``). Otherwise it is only the largest of the separate
        bounds, and the network can be unstable even when it is below one. Use
        :meth:`joint_bound_metric` or :meth:`stability_certificate` for the network.

        Returns
        -------
        Tensor
            Scalar.
        """
        if self._stable is not None:
            return self._stable.certified_bound()
        metric = torch.maximum(self._self.bound_metric(), self._nbr.bound_metric())
        if self._bwd is not None:
            metric = torch.maximum(metric, self._bwd.bound_metric())
        if self._hop_factors is not None:
            for module in self._hop_factors:
                metric = torch.maximum(metric, module.bound_metric())
        if self._bwd_hop_factors is not None:
            for module in self._bwd_hop_factors:
                metric = torch.maximum(metric, module.bound_metric())
        return self._bound_over_orbits(metric)

    def spectral_radius(self) -> Tensor:
        """Return the spectral radius of ``K_self``, not of the network.

        Returns
        -------
        Tensor
            Scalar. For the network use :meth:`spectrum` or
            :meth:`stability_certificate`.
        """
        return self._self.spectral_radius()

    def joint_bound_metric(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Return an upper bound on the spectral radius of the network.

        With ``parameterization="stable"`` this is the bound of the parameterization,
        which needs no assembly, provided the graph has non-negative weights (and is
        undirected for ``adjacency="symmetric"``). Otherwise it assembles the matrix and
        returns its largest absolute row sum
        (:func:`~koopman_graph.analysis.gershgorin_radius_bound`), which can be far
        above the spectral radius.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Scalar bound.
        """
        from koopman_graph.operators.joint_stability import gershgorin_radius_bound

        nonnegative = edge_weight is None or bool((edge_weight >= 0).all())
        if self._stable is not None and (
            is_undirected_topology(edge_index, num_nodes, edge_weight)
            if self.adjacency == "symmetric"
            else nonnegative
        ):
            return self._stable.certified_bound()
        effective = self.effective_matrix(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
        )
        return gershgorin_radius_bound(effective)

    def factor_stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin guaranteed by the parameterization, if any.

        With ``parameterization="stable"`` it holds for the whole network, under the
        conditions of :meth:`bound_metric`. Otherwise it covers ``K_self`` only; use
        :meth:`stability_certificate` for the network.

        Returns
        -------
        StabilityCertificate or None
            Certificate, or ``None`` when the parameterization does not guarantee
            stability.
        """
        if self._stable is not None:
            return build_stability_certificate(1.0 - self._stable.certified_bound())
        return self._self.stability_certificate()

    def stability_certificate(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None = None,
        *,
        kind: str = "gershgorin",
    ) -> JointStabilityCertificate:
        """Test the stability of the network on a graph.

        ``kind`` selects the bound on the spectral radius of the assembled matrix.
        ``"gershgorin"`` returns :meth:`joint_bound_metric`, which is cheap but can be
        far too large unless ``parameterization="stable"``. ``"schur"`` computes the
        spectral radius itself, for ``N·d`` up to 4096. ``"lyapunov"`` also returns a
        Lyapunov matrix, for ``N·d`` up to 64.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        kind : {"gershgorin", "schur", "lyapunov"}, optional
            How the bound is computed. Default is ``"gershgorin"``.

        Returns
        -------
        JointStabilityCertificate
            Bound on the spectral radius and the margin ``1 - bound``.

        Raises
        ------
        ValueError
            If ``kind`` is unknown, or the matrix is too large for ``"schur"`` or
            ``"lyapunov"``.
        """
        from koopman_graph.operators.joint_stability import (
            JOINT_BOUND_KINDS,
            joint_certificate_from_assembled,
        )

        if kind not in JOINT_BOUND_KINDS:
            msg = f"kind must be one of {sorted(JOINT_BOUND_KINDS)}, got {kind!r}"
            raise ValueError(msg)
        if kind == "gershgorin":
            from koopman_graph.operators.joint_stability import (
                build_joint_stability_certificate,
            )

            bound = self.joint_bound_metric(
                edge_index,
                num_nodes,
                edge_weight=edge_weight,
            )
            return build_joint_stability_certificate(bound)
        effective = self.effective_matrix(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
        )
        return joint_certificate_from_assembled(effective, kind=kind)  # type: ignore[arg-type]

    def _dense_neighbor_coupling(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None,
        dtype: torch.dtype,
    ) -> Tensor:
        """Assemble ``Â ⊗ K_nbr``, plus ``Â_b ⊗ K_bwd`` for ``"dual_random_walk"``.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.
        dtype : torch.dtype
            Type of the result.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.
        """
        from koopman_graph.graph_utils.topology import (
            dense_graph_laplacian,
            dense_random_walk_normalized_adjacency,
            dense_symmetric_normalized_adjacency,
        )

        if self.adjacency in ("symmetric", "laplacian"):
            assemble = (
                dense_symmetric_normalized_adjacency
                if self.adjacency == "symmetric"
                else dense_graph_laplacian
            )
            adj = assemble(
                edge_index,
                num_nodes,
                edge_weight=edge_weight,
                dtype=dtype,
            )
            return self.dense_tied_neighbor(adj)

        adj_fwd = dense_random_walk_normalized_adjacency(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
            direction="forward",
        )
        coupling = self.dense_tied_neighbor(adj_fwd)
        if self.adjacency == "random_walk":
            return coupling
        assert self._bwd is not None
        adj_bwd = dense_random_walk_normalized_adjacency(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
            direction="backward",
        )
        return coupling + torch.kron(adj_bwd, self.K_bwd)

    def _sparse_neighbor_term(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
    ) -> Tensor:
        """Return the coupling term of direct neighbors.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(N, d)``.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Coupling term with the shape of ``z``.
        """
        from koopman_graph.graph_utils.topology import (
            graph_laplacian_matvec,
            random_walk_normalized_adjacency_matvec,
            symmetric_normalized_adjacency_matvec,
        )

        if self.adjacency in ("symmetric", "laplacian"):
            multiply = (
                symmetric_normalized_adjacency_matvec
                if self.adjacency == "symmetric"
                else graph_laplacian_matvec
            )
            neighbor = multiply(
                edge_index,
                z,
                edge_weight=edge_weight,
                num_nodes=z.shape[0],
            )
            return self.apply_tied_neighbor(neighbor)

        neighbor_fwd = random_walk_normalized_adjacency_matvec(
            edge_index,
            z,
            edge_weight=edge_weight,
            num_nodes=z.shape[0],
            direction="forward",
        )
        term = self.apply_tied_neighbor(neighbor_fwd)
        if self.adjacency == "random_walk":
            return term
        neighbor_bwd = random_walk_normalized_adjacency_matvec(
            edge_index,
            z,
            edge_weight=edge_weight,
            num_nodes=z.shape[0],
            direction="backward",
        )
        return term + neighbor_bwd @ self.K_bwd.T

    def _dense_higher_hop_coupling(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None,
        dtype: torch.dtype,
    ) -> Tensor:
        """Assemble the coupling of hops 2 and above, ``sum_k Â^k ⊗ K_k``.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.
        dtype : torch.dtype
            Type of the result.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.
        """
        from koopman_graph.graph_utils.topology import (
            dense_graph_laplacian,
            dense_random_walk_normalized_adjacency,
            dense_symmetric_normalized_adjacency,
        )

        hop_matrices = self._extra_hop_matrices()
        if self.adjacency in ("symmetric", "laplacian"):
            assemble = (
                dense_symmetric_normalized_adjacency
                if self.adjacency == "symmetric"
                else dense_graph_laplacian
            )
            adj = assemble(
                edge_index,
                num_nodes,
                edge_weight=edge_weight,
                dtype=dtype,
            )
            return dense_polynomial_kronecker(adj, hop_matrices, start_power=2)

        adj_fwd = dense_random_walk_normalized_adjacency(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
            direction="forward",
        )
        coupling = dense_polynomial_kronecker(adj_fwd, hop_matrices, start_power=2)
        if self.adjacency == "random_walk":
            return coupling
        adj_bwd = dense_random_walk_normalized_adjacency(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
            direction="backward",
        )
        return coupling + dense_polynomial_kronecker(
            adj_bwd,
            self._extra_bwd_hop_matrices(),
            start_power=2,
        )

    def _sparse_higher_hop_term(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
    ) -> Tensor:
        """Return the coupling term of hops 2 and above.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(N, d)``.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Coupling term with the shape of ``z``.
        """
        from koopman_graph.graph_utils.topology import (
            graph_laplacian_matvec,
            random_walk_normalized_adjacency_matvec,
            symmetric_normalized_adjacency_matvec,
        )

        hop_matrices = self._extra_hop_matrices()
        num_nodes = z.shape[0]
        if self.adjacency in ("symmetric", "laplacian"):
            matvec = partial(
                symmetric_normalized_adjacency_matvec
                if self.adjacency == "symmetric"
                else graph_laplacian_matvec,
                edge_index,
                edge_weight=edge_weight,
                num_nodes=num_nodes,
            )
            return apply_monomial_powers(z, hop_matrices, matvec, min_power=2)

        matvec_fwd = partial(
            random_walk_normalized_adjacency_matvec,
            edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            direction="forward",
        )
        term = apply_monomial_powers(z, hop_matrices, matvec_fwd, min_power=2)
        if self.adjacency == "random_walk":
            return term
        matvec_bwd = partial(
            random_walk_normalized_adjacency_matvec,
            edge_index,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            direction="backward",
        )
        return term + apply_monomial_powers(
            z,
            self._extra_bwd_hop_matrices(),
            matvec_bwd,
            min_power=2,
        )

    def effective_matrix(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None = None,
        *,
        k_self: Tensor | None = None,
        k_self_blocks: Tensor | None = None,
    ) -> Tensor:
        """Assemble the matrix of the whole network.

        It acts on the node states stacked one after the other, ``Z.reshape(-1)``.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        k_self : Tensor or None, optional
            Matrix to use for every node in place of ``K_self``.
        k_self_blocks : Tensor or None, optional
            One self matrix per node, with shape ``(N, d, d)``. Cannot be combined with
            ``k_self``.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.

        Raises
        ------
        ValueError
            If both ``k_self`` and ``k_self_blocks`` are given, or ``k_self_blocks`` has
            the wrong shape.
        """
        if k_self is not None and k_self_blocks is not None:
            msg = "Pass at most one of k_self and k_self_blocks"
            raise ValueError(msg)

        self.ensure_orbit_binding(num_nodes, edge_index=edge_index)
        if k_self_blocks is None and k_self is None:
            k_self_blocks = self.tied_self_blocks(num_nodes)
        self_matrix = self.K_self if k_self is None else k_self
        if self.filter_degree == 0:
            if k_self_blocks is None:
                identity = torch.eye(
                    num_nodes,
                    dtype=self_matrix.dtype,
                    device=self_matrix.device,
                )
                return torch.kron(identity, self_matrix)
            expected = (num_nodes, self.latent_dim, self.latent_dim)
            if k_self_blocks.shape != expected:
                msg = (
                    f"k_self_blocks must have shape {expected}, "
                    f"got {tuple(k_self_blocks.shape)}"
                )
                raise ValueError(msg)
            return torch.block_diag(*k_self_blocks.unbind(0))

        neighbor = self._dense_neighbor_coupling(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=self_matrix.dtype,
        )
        if self.filter_degree >= 2:
            neighbor = neighbor + self._dense_higher_hop_coupling(
                edge_index,
                num_nodes,
                edge_weight=edge_weight,
                dtype=self_matrix.dtype,
            )
        if k_self_blocks is None:
            identity = torch.eye(
                num_nodes,
                dtype=neighbor.dtype,
                device=neighbor.device,
            )
            return torch.kron(identity, self_matrix.contiguous()) + neighbor

        expected = (num_nodes, self.latent_dim, self.latent_dim)
        if k_self_blocks.shape != expected:
            msg = (
                f"k_self_blocks must have shape {expected}, "
                f"got {tuple(k_self_blocks.shape)}"
            )
            raise ValueError(msg)
        self_blocks = torch.block_diag(*k_self_blocks.unbind(0))
        return self_blocks + neighbor

    def dense_effective_inverse(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None = None,
        k_self: Tensor | None = None,
        k_self_blocks: Tensor | None = None,
    ) -> Tensor:
        """Assemble and invert the matrix of the whole network.

        Compute it once when many steps are inverted on the same graph.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        k_self : Tensor or None, optional
            Matrix to use for every node in place of ``K_self``.
        k_self_blocks : Tensor or None, optional
            One self matrix per node, with shape ``(N, d, d)``.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``. The pseudo-inverse if the matrix is
            singular.

        Raises
        ------
        ValueError
            If ``sparsity`` is not ``"dense"``.
        """
        if self.sparsity != "dense":
            msg = "dense_effective_inverse requires sparsity='dense'"
            raise ValueError(msg)
        effective = self.effective_matrix(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            k_self=k_self,
            k_self_blocks=k_self_blocks,
        )
        return dense_inverse_or_pinv(effective)

    def spectrum(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None = None,
        time_step: float = 1.0,
        num_modes: int = DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES,
    ) -> KoopmanSpectrum:
        """Return the eigenvalues and modes of the network on a graph.

        When all nodes share ``K_self`` and ``adjacency`` is ``"symmetric"``,
        ``"random_walk"``, or ``"laplacian"``, the ``N·d`` eigenvalues come from ``N``
        small problems, one per eigenvalue of the graph. This is exact and much faster
        than decomposing the assembled matrix, which is done otherwise.

        With ``sparsity="distributed"`` only the ``num_modes`` eigenvalues of largest
        magnitude are computed, and ``filter_degree`` must be ``1``.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        time_step : float, optional
            Time between snapshots, used for growth rates and frequencies. Default is
            ``1.0``.
        num_modes : int, optional
            Number of eigenvalues for ``sparsity="distributed"``. Ignored otherwise.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues, modes, growth rates, and frequencies.
        """
        if self.sparsity == "distributed":
            self._require_unit_filter_degree(action="distributed Arnoldi spectrum")
            self.ensure_orbit_binding(num_nodes, edge_index=edge_index)
            self_blocks = self.tied_self_blocks(num_nodes)
            result = spectrum_k_eff_graph(
                k_self=self.K_self if self_blocks is None else self_blocks,
                k_nbr=self.neighbor_factor(),
                edge_index=edge_index,
                num_nodes=num_nodes,
                num_modes=num_modes,
                adjacency=self.adjacency,
                edge_weight=edge_weight,
                k_bwd=None if self._bwd is None else self.K_bwd,
            )
            return leading_spectrum(result, time_step)

        self.ensure_orbit_binding(num_nodes, edge_index=edge_index)
        if kronecker_sum_spectrum_eligible(
            adjacency=self.adjacency,
            sparsity=self.sparsity,
            shared_self=not self.uses_orbit_selves,
        ):
            kronecker = spectrum_k_eff_kronecker_polynomial(
                hop_matrices=self._kronecker_hop_matrices(),
                edge_index=edge_index,
                num_nodes=num_nodes,
                adjacency=self.adjacency,
                edge_weight=edge_weight,
                time_step=time_step,
            )
            if kronecker is not None:
                return kronecker

        return compute_spectrum(
            self.effective_matrix(edge_index, num_nodes, edge_weight=edge_weight),
            time_step,
        )

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
        control: Tensor | None = None,
    ) -> Tensor:
        """Advance node states by one step.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``z`` does not have shape ``(num_nodes, latent_dim)``, or if ``control``
            is missing for a model with control inputs or given for one without.
        """
        if z.ndim != 2:
            msg = (
                "GraphKoopmanOperator expects z with shape "
                f"(num_nodes, latent_dim), got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        if z.shape[-1] != self.latent_dim:
            msg = (
                f"Expected trailing dimension {self.latent_dim}, "
                f"got shape {tuple(z.shape)}"
            )
            raise ValueError(msg)

        self.ensure_orbit_binding(z.shape[0], edge_index=edge_index)
        z_next = self.apply_tied_self(z)
        if self.filter_degree >= 1:
            z_next = z_next + self._sparse_neighbor_term(
                z,
                edge_index,
                edge_weight,
            )
        if self.filter_degree >= 2:
            z_next = z_next + self._sparse_higher_hop_term(
                z,
                edge_index,
                edge_weight,
            )

        if self.control_dim == 0:
            if control is not None:
                msg = "control input provided to an uncontrolled operator"
                raise ValueError(msg)
            return z_next
        if control is None:
            msg = "control input is required when control_dim > 0"
            raise ValueError(msg)
        offset = self._self.control_term(control, num_nodes=z.shape[0])
        if control.ndim == 1:
            offset = broadcast_control_term(z, offset, latent_dim=self.latent_dim)
        z_next = z_next + offset
        if self.control_mode == "bilinear":
            z_next = z_next + bilinear_state_control_term(
                z,
                control,
                self._self.bilinear_matrices(),
            )
        return z_next

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance node states by one step, with process noise if it is attached.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        edge_index : Tensor or None, optional
            Edge index with shape ``(2, num_edges)``, required.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``edge_index`` is ``None``.
        """
        from koopman_graph.operators.stochastic import maybe_apply_process_noise

        _ = delta_t
        if edge_index is None:
            msg = "edge_index is required for GraphKoopmanOperator.advance"
            raise ValueError(msg)
        return maybe_apply_process_noise(
            self.forward(z, edge_index, edge_weight, control=control),
            self,
        )

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous node states.

        ``sparsity="dense"`` inverts the matrix of the network, so the result is exact;
        a singular matrix falls back to the pseudo-inverse. ``"block_diagonal"`` inverts
        node by node and is approximate unless the coupling is zero. ``"distributed"``
        iterates without assembling the matrix and needs the same self matrix for all
        nodes. The last two need ``filter_degree=1``.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step, with shape
            ``(num_nodes, latent_dim)``.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control applied during the forward step, with shape ``(control_dim,)`` or
            ``(num_nodes, control_dim)``.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse of the network matrix, for ``sparsity="dense"`` only.
        edge_index : Tensor or None, optional
            Edge index with shape ``(2, num_edges)``, required.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Previous latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``edge_index`` or ``control`` is missing, a shape is wrong, or an option
            is not supported by the chosen ``sparsity``.
        """
        from koopman_graph.operators.graph_inverse import (
            block_diagonal_graph_inverse_advance,
        )

        _ = delta_t
        if edge_index is None:
            msg = "edge_index is required for GraphKoopmanOperator.inverse_advance"
            raise ValueError(msg)
        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            msg = (
                "GraphKoopmanOperator.inverse_advance expects z with shape "
                f"(num_nodes, {self.latent_dim}), got {tuple(z.shape)}"
            )
            raise ValueError(msg)

        adjusted = z
        if self.control_dim > 0:
            if control is None:
                msg = "control input is required when control_dim > 0"
                raise ValueError(msg)
            offset = self._self.control_term(control, num_nodes=z.shape[0])
            if control.ndim == 1:
                offset = broadcast_control_term(z, offset, latent_dim=self.latent_dim)
            adjusted = z - offset

        num_nodes = z.shape[0]

        def _bilinear_self_factors() -> tuple[Tensor | None, Tensor | None]:
            """Return the self matrix, or matrices, with bilinear control included.

            Returns
            -------
            tuple of (Tensor or None, Tensor or None)
                A matrix shared by all nodes, or one matrix per node. Both are ``None``
                without bilinear control.

            Raises
            ------
            ValueError
                If ``control`` is missing or has the wrong shape.
            """
            if self.control_mode != "bilinear":
                return None, None
            if control is None:
                msg = "control input is required when control_dim > 0"
                raise ValueError(msg)
            coupling = self._self.bilinear_matrices()
            if control.ndim == 1:
                return (
                    effective_bilinear_matrix(self.K_self, control, coupling),
                    None,
                )
            if control.ndim == 2:
                if control.shape[0] != num_nodes:
                    msg = (
                        f"Per-node control has {control.shape[0]} rows, "
                        f"expected {num_nodes}"
                    )
                    raise ValueError(msg)
                return (
                    None,
                    per_node_effective_bilinear_matrices(
                        self.K_self,
                        control,
                        coupling,
                    ),
                )
            msg = (
                "control input must have shape (control_dim,) for "
                "global control or (num_nodes, control_dim) for "
                f"per-node control, got {tuple(control.shape)}"
            )
            raise ValueError(msg)

        if self.sparsity == "block_diagonal":
            self._require_unit_filter_degree(action="block_diagonal inverse_advance")
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is only supported for "
                    "GraphKoopmanOperator sparsity='dense'"
                )
                raise ValueError(msg)
            k_self_override, k_self_blocks = _bilinear_self_factors()
            if k_self_blocks is None and k_self_override is None:
                k_self_blocks = self.tied_self_blocks(num_nodes)
            return block_diagonal_graph_inverse_advance(
                adjusted,
                k_self=k_self_override if k_self_override is not None else self.K_self,
                k_nbr=self.neighbor_factor(),
                edge_index=edge_index,
                edge_weight=edge_weight,
                k_self_blocks=k_self_blocks,
                adjacency=self.adjacency,
                k_bwd=None if self._bwd is None else self.K_bwd,
            )

        if self.sparsity == "distributed":
            self._require_unit_filter_degree(action="distributed inverse_advance")
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is only supported for "
                    "GraphKoopmanOperator sparsity='dense'"
                )
                raise ValueError(msg)
            k_self_override, k_self_blocks = _bilinear_self_factors()
            if k_self_blocks is None and k_self_override is None:
                k_self_blocks = self.tied_self_blocks(num_nodes)
            if k_self_blocks is not None:
                msg = (
                    "GraphKoopmanOperator sparsity='distributed' inverse "
                    "requires a shared K_self (orbit ties / per-node bilinear "
                    "self blocks are unsupported); use sparsity='dense' or "
                    "'block_diagonal'"
                )
                raise ValueError(msg)
            result = invert_k_eff_graph(
                flatten_node_latents(adjusted),
                k_self=k_self_override if k_self_override is not None else self.K_self,
                k_nbr=self.K_nbr,
                edge_index=edge_index,
                num_nodes=num_nodes,
                adjacency=self.adjacency,
                edge_weight=edge_weight,
                k_bwd=None if self._bwd is None else self.K_bwd,
            )
            return unflatten_node_latents(
                result.solution,
                num_nodes=num_nodes,
                latent_dim=self.latent_dim,
            )

        if inverse_matrix is None:
            k_self_override, k_self_blocks = _bilinear_self_factors()
            if k_self_blocks is None and k_self_override is None:
                k_self_blocks = self.tied_self_blocks(num_nodes)
            inverse_matrix = self.dense_effective_inverse(
                edge_index,
                num_nodes,
                edge_weight=edge_weight,
                k_self=k_self_override,
                k_self_blocks=k_self_blocks,
            )

        flat = adjusted.reshape(-1)
        recovered = (inverse_matrix @ flat).view_as(adjusted)
        return recovered
