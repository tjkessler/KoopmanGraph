"""The Koopman operator with coupling through hyperedges, in discrete time."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor, nn

from koopman_graph.graph_utils.symmetry import OrbitMethod
from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
    coupling_noise,
)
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
from koopman_graph.operators.matrix_free import (
    flatten_node_latents,
    invert_k_eff_hypergraph,
    unflatten_node_latents,
)
from koopman_graph.operators.orbit_ties import OrbitTiedSelfMixin
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum

HypergraphSparsity = Literal["dense", "block_diagonal", "distributed"]
HypergraphIncidenceMode = Literal[
    "zhou_symmetric", "forward_random_walk", "dual_random_walk"
]
HYPERGRAPH_INCIDENCE_MODES: frozenset[str] = frozenset(
    {"zhou_symmetric", "forward_random_walk", "dual_random_walk"}
)


class HypergraphKoopmanOperator(OrbitTiedSelfMixin, nn.Module):
    """One matrix for each node's own state and one for its hyperedges.

    A hyperedge joins any number of nodes, such as the species of one reaction. The step
    is::

        Z_next = Z @ K_self.T + (H Z) @ K_hedge.T

    ``Z`` has shape ``(N, latent_dim)`` and ``H`` averages over shared hyperedges. The
    number of parameters does not depend on the size of the hypergraph. Select it with
    ``koopman="hypergraph"``.

    ``incidence_mode`` sets ``H``:

    - ``"zhou_symmetric"``: ``H = D_v^{-1/2} B W D_e^{-1} B^T D_v^{-1/2}`` with the
      undirected incidence matrix ``B`` in ``hyperedge_index``.
    - ``"forward_random_walk"``: directed hyperedges, given by ``tail_index`` and
      ``head_index``. Each node averages the heads of the hyperedges in which it is a
      tail, so influence runs from heads to tails.
    - ``"dual_random_walk"``: adds the reverse direction, from tails to heads, with its
      own matrix ``K_bwd``.

    The directed modes use the random walk of Ducournau and Bretto (2014). Encoders such
    as :class:`~koopman_graph.HypergraphEncoder` always read the undirected
    ``hyperedge_index``, so direction matters only in the step of the operator.

    Parameterizations limit each matrix, not the network, and ``"stable"`` is not
    available. To test the network, apply
    :func:`~koopman_graph.analysis.schur_radius_bound` to :meth:`effective_matrix`. With
    hyperedges of two nodes each, ``"zhou_symmetric"`` gives ``H = (I + Â) / 2`` with
    the ``Â`` of :class:`~koopman_graph.GraphKoopmanOperator`.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    parameterization : Parameterization
        Parameterization of the self and hyperedge matrices.
    incidence_mode : {"zhou_symmetric", "forward_random_walk", "dual_random_walk"}
        How shared hyperedges are averaged.
    sparsity : {"dense", "block_diagonal", "distributed"}
        How inverses are computed.
    max_spectral_radius : float
        Limit on the spectral radius of each matrix. ``"dense"`` ignores it.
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
        sparsity: HypergraphSparsity = "dense",
        incidence_mode: HypergraphIncidenceMode = "zhou_symmetric",
        orbit_partition: Sequence[Sequence[int]] | None = None,
        auto_orbits: bool = False,
        orbit_method: OrbitMethod = "auto",
    ) -> None:
        """Create the self, hyperedge, and control matrices.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How ``K_self`` starts. Hyperedge matrices start near zero and ``K_bwd`` at
            zero, except with ``"dissipative"``, ``"symplectic"``, and the stochastic
            parameterizations, whose matrices are never zero.
        init_scale : float, optional
            Noise scale of the initialization.
        parameterization : Parameterization, optional
            Parameterization of each matrix, described in
            :class:`~koopman_graph.KoopmanOperator`. ``"stable"`` is not available.
            Default is ``"dense"``.
        max_spectral_radius : float, optional
            Limit on the spectral radius of each matrix. ``"dense"`` ignores it. Default
            is ``1.0``.
        control_dim : int, optional
            Number of control inputs. Default is ``0``.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step. Default is ``"additive"``.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        sparsity : {"dense", "block_diagonal", "distributed"}, optional
            Forward steps are the same for all three. ``"dense"`` (default) assembles
            the ``N·d × N·d`` matrix for exact inverses. ``"block_diagonal"`` inverts
            node by node, which is approximate. ``"distributed"`` inverts by iteration
            without assembling. The last two need ``"zhou_symmetric"``.
        incidence_mode : str, optional
            How shared hyperedges are averaged: ``"zhou_symmetric"`` (default),
            ``"forward_random_walk"``, or ``"dual_random_walk"``, described above.
        orbit_partition : sequence of sequence of int or None, optional
            Groups of nodes that share their own ``K_self`` and ``K_hedge``. ``K_bwd``
            stays common to all nodes.
        auto_orbits : bool, optional
            Find such groups from the symmetries of the first hypergraph. Default is
            ``False``.
        orbit_method : {"auto", "exact"}, optional
            How ``auto_orbits`` finds the groups. Default is ``"auto"``.

        Raises
        ------
        ValueError
            If an option is unknown or options cannot be combined.
        """
        super().__init__()
        if parameterization == "stable":
            msg = (
                "parameterization='stable' is available for per-node and graph "
                "operators only; HypergraphKoopmanOperator has no joint certificate"
            )
            raise ValueError(msg)
        if sparsity not in {"dense", "block_diagonal", "distributed"}:
            msg = (
                "HypergraphKoopmanOperator sparsity must be 'dense', "
                f"'block_diagonal', or 'distributed', got {sparsity!r}"
            )
            raise ValueError(msg)
        if incidence_mode not in HYPERGRAPH_INCIDENCE_MODES:
            accepted = ", ".join(sorted(HYPERGRAPH_INCIDENCE_MODES))
            msg = (
                "HypergraphKoopmanOperator incidence_mode must be one of "
                f"{{{accepted}}}, got {incidence_mode!r}"
            )
            raise ValueError(msg)

        self.latent_dim = latent_dim
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.parameterization = parameterization
        self.max_spectral_radius = max_spectral_radius
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank
        self.sparsity = sparsity
        self.incidence_mode: HypergraphIncidenceMode = incidence_mode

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
        self._hedge = KoopmanOperator(
            latent_dim,
            init_mode="identity",
            init_scale=init_scale,
            parameterization=parameterization,
            max_spectral_radius=max_spectral_radius,
            control_dim=0,
        )
        self._bwd: KoopmanOperator | None
        if incidence_mode == "dual_random_walk":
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
        self._reset_hyperedge_parameters()
        self._init_orbit_config(
            orbit_partition=orbit_partition,
            auto_orbits=auto_orbits,
            orbit_method=orbit_method,
        )

    def _reset_factor_parameters(
        self,
        module: KoopmanOperator,
        *,
        allow_noise: bool,
    ) -> None:
        """Set a hyperedge matrix to its starting value.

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

    def _reset_hyperedge_parameters(self) -> None:
        """Set the hyperedge matrices to their starting values.

        ``K_hedge`` starts near zero and ``K_bwd`` at zero, so that
        ``"dual_random_walk"`` starts as ``"forward_random_walk"``.
        """
        orbit_nbrs = getattr(self, "_orbit_nbrs", None)
        modules = list(orbit_nbrs) if orbit_nbrs is not None else [self._hedge]
        for module in modules:
            self._reset_factor_parameters(module, allow_noise=True)
        if self._bwd is not None:
            self._reset_factor_parameters(self._bwd, allow_noise=False)

    def reset_parameters(self) -> None:
        """Reinitialize all matrices.

        Hyperedge matrices return to their starting values near zero.
        """
        self.reset_orbit_selves()
        self._hedge.reset_parameters()
        if self._bwd is not None:
            self._bwd.reset_parameters()
        self._reset_hyperedge_parameters()

    def clear_hyperedge_cache(self) -> None:
        """Forget the stored hyperedge averages ``H``.

        This only frees memory. They are rebuilt on their own when the incidence or the
        weights change. All hypergraph operators share this storage.
        """
        from koopman_graph.graph_utils import clear_hyperedge_cache

        clear_hyperedge_cache()

    @property
    def K_self(self) -> Tensor:
        """Self matrix with shape ``(latent_dim, latent_dim)``.

        With an orbit partition this is the matrix of the first group.

        Returns
        -------
        Tensor
            Current ``K_self``.
        """
        return self._self.K

    @property
    def K_hedge(self) -> Tensor:
        """Hyperedge matrix with shape ``(latent_dim, latent_dim)``.

        With an orbit partition this is the matrix of the first group.

        Returns
        -------
        Tensor
            Current ``K_hedge``.
        """
        return self._hedge.K

    @property
    def K_bwd(self) -> Tensor:
        """Hyperedge matrix of the reverse direction, for ``"dual_random_walk"`` only.

        Returns
        -------
        Tensor
            Current ``K_bwd``.

        Raises
        ------
        RuntimeError
            If ``incidence_mode`` is not ``"dual_random_walk"``.
        """
        if self._bwd is None:
            msg = "K_bwd is only available when incidence_mode='dual_random_walk'"
            raise RuntimeError(msg)
        return self._bwd.K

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
        k_hedge: Tensor,
        *,
        k_bwd: Tensor | None = None,
        control_matrix: Tensor | None = None,
        bilinear_matrices: Tensor | None = None,
    ) -> None:
        """Overwrite the self, hyperedge, and control matrices.

        Needs ``parameterization="dense"``. With an orbit partition, all groups get the
        same matrices.

        Parameters
        ----------
        k_self : Tensor
            New ``K_self`` with shape ``(latent_dim, latent_dim)``.
        k_hedge : Tensor
            New ``K_hedge`` with shape ``(latent_dim, latent_dim)``.
        k_bwd : Tensor or None, optional
            New ``K_bwd``, for ``"dual_random_walk"`` only. ``None`` leaves it
            unchanged.
        control_matrix : Tensor or None, optional
            New ``B`` with shape ``(control_dim, latent_dim)``. Required when
            ``control_dim > 0``.
        bilinear_matrices : Tensor or None, optional
            New ``N`` with shape ``(control_dim, latent_dim, latent_dim)``. Required
            when ``control_mode="bilinear"`` with full matrices.

        Raises
        ------
        ValueError
            If the operator is not dense, a shape is wrong, a control matrix is missing,
            or ``k_bwd`` is given and ``incidence_mode`` is not ``"dual_random_walk"``.
        """
        if k_bwd is not None and self._bwd is None:
            msg = "k_bwd is only valid when incidence_mode='dual_random_walk'"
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
            self._hedge.set_dense_matrix(k_hedge, control_matrix=None)
        else:
            for module in self._orbit_nbrs:
                module.set_dense_matrix(k_hedge, control_matrix=None)
        if k_bwd is not None:
            assert self._bwd is not None
            self._bwd.set_dense_matrix(k_bwd, control_matrix=None)

    def bound_metric(self) -> Tensor:
        """Return the largest bound among the self and hyperedge matrices.

        The network can be unstable even when this is below one. Use :meth:`spectrum`
        for the network.

        Returns
        -------
        Tensor
            Scalar.
        """
        metric = torch.maximum(self._self.bound_metric(), self._hedge.bound_metric())
        if self._bwd is not None:
            metric = torch.maximum(metric, self._bwd.bound_metric())
        return self._bound_over_orbits(metric)

    def spectral_radius(self) -> Tensor:
        """Return the spectral radius of ``K_self``, not of the network.

        Returns
        -------
        Tensor
            Scalar. For the network use :meth:`spectrum`.
        """
        return self._self.spectral_radius()

    def stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin of ``K_self``, if it is guaranteed.

        Returns
        -------
        StabilityCertificate or None
            Certificate for ``K_self`` alone, or ``None``. For the network use
            :meth:`spectrum`.
        """
        return self._self.stability_certificate()

    def _require_directed_incidence(
        self,
        *,
        tail_index: Tensor | None,
        head_index: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Return the directed incidence, or raise an error if it is missing.

        Parameters
        ----------
        tail_index : Tensor or None
            Pairs of tail node and hyperedge.
        head_index : Tensor or None
            Pairs of head node and hyperedge.

        Returns
        -------
        tuple of Tensor
            ``(tail_index, head_index)``.

        Raises
        ------
        ValueError
            If ``tail_index`` or ``head_index`` is ``None``.
        """
        if tail_index is None or head_index is None:
            msg = (
                f"incidence_mode={self.incidence_mode!r} requires "
                "tail_index and head_index"
            )
            raise ValueError(msg)
        return tail_index, head_index

    def _orbit_incidence_for_binding(
        self,
        *,
        hyperedge_index: Tensor | None,
        tail_index: Tensor | None,
        head_index: Tensor | None,
    ) -> Tensor | None:
        """Return the incidence used to find orbits.

        Parameters
        ----------
        hyperedge_index : Tensor or None
            Undirected incidence.
        tail_index : Tensor or None
            Tails of directed hyperedges.
        head_index : Tensor or None
            Heads of directed hyperedges.

        Returns
        -------
        Tensor or None
            Pairs of node and hyperedge. In the directed modes, tails and heads
            together.
        """
        if self.incidence_mode == "zhou_symmetric":
            return hyperedge_index
        if tail_index is None or head_index is None:
            return hyperedge_index
        parts = [part for part in (tail_index, head_index) if part.numel() > 0]
        if not parts:
            device = tail_index.device
            return torch.zeros(2, 0, dtype=torch.long, device=device)
        return torch.cat(parts, dim=1)

    def _dense_coupling_adjacency(
        self,
        *,
        num_nodes: int,
        dtype: torch.dtype,
        hyperedge_index: Tensor | None,
        hyperedge_weight: Tensor | None,
        tail_index: Tensor | None,
        head_index: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        """Assemble the hyperedge averages as dense matrices.

        Parameters
        ----------
        num_nodes : int
            Number of nodes ``N``.
        dtype : torch.dtype
            Type of the result.
        hyperedge_index : Tensor or None
            Undirected incidence, for ``"zhou_symmetric"``.
        hyperedge_weight : Tensor or None
            Hyperedge weights.
        tail_index : Tensor or None
            Tails, for the directed modes.
        head_index : Tensor or None
            Heads, for the directed modes.

        Returns
        -------
        tuple of (Tensor, Tensor or None)
            Matrices with shape ``(N, N)``. The second is the reverse direction of
            ``"dual_random_walk"``.

        Raises
        ------
        ValueError
            If ``incidence_mode`` is ``"zhou_symmetric"`` and ``hyperedge_index`` is
            ``None``.
        """
        from koopman_graph.graph_utils.topology import (
            dense_hyperedge_dual_random_walk_factors,
            dense_hyperedge_forward_random_walk_adjacency,
            dense_hyperedge_normalized_adjacency,
        )

        if self.incidence_mode == "zhou_symmetric":
            if hyperedge_index is None:
                msg = "hyperedge_index is required when incidence_mode='zhou_symmetric'"
                raise ValueError(msg)
            hat = dense_hyperedge_normalized_adjacency(
                hyperedge_index,
                num_nodes=num_nodes,
                hyperedge_weight=hyperedge_weight,
                dtype=dtype,
            )
            return hat, None
        tail, head = self._require_directed_incidence(
            tail_index=tail_index,
            head_index=head_index,
        )
        if self.incidence_mode == "forward_random_walk":
            forward = dense_hyperedge_forward_random_walk_adjacency(
                tail,
                head,
                num_nodes=num_nodes,
                hyperedge_weight=hyperedge_weight,
                dtype=dtype,
            )
            return forward, None
        forward, backward = dense_hyperedge_dual_random_walk_factors(
            tail,
            head,
            num_nodes=num_nodes,
            hyperedge_weight=hyperedge_weight,
            dtype=dtype,
        )
        return forward, backward

    def effective_matrix(
        self,
        hyperedge_index: Tensor | None = None,
        num_nodes: int | None = None,
        hyperedge_weight: Tensor | None = None,
        *,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
        k_self: Tensor | None = None,
        k_self_blocks: Tensor | None = None,
    ) -> Tensor:
        """Assemble the matrix of the whole network.

        It acts on the node states stacked one after the other, ``Z.reshape(-1)``.

        Parameters
        ----------
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``, for
            ``"zhou_symmetric"``.
        num_nodes : int or None, optional
            Number of nodes ``N``, required.
        hyperedge_weight : Tensor or None, optional
            Weights with shape ``(num_hyperedges,)``.
        tail_index, head_index : Tensor or None, optional
            Pairs of tail or head node and hyperedge, for the directed modes.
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
            If ``num_nodes`` or the incidence is missing, both ``k_self`` and
            ``k_self_blocks`` are given, or ``k_self_blocks`` has the wrong shape.
        """
        if num_nodes is None:
            msg = "num_nodes is required for effective_matrix"
            raise ValueError(msg)
        if k_self is not None and k_self_blocks is not None:
            msg = "Pass at most one of k_self and k_self_blocks"
            raise ValueError(msg)

        orbit_incidence = self._orbit_incidence_for_binding(
            hyperedge_index=hyperedge_index,
            tail_index=tail_index,
            head_index=head_index,
        )
        self.ensure_orbit_binding(num_nodes, hyperedge_index=orbit_incidence)
        if k_self_blocks is None and k_self is None:
            k_self_blocks = self.tied_self_blocks(num_nodes)
        self_matrix = self.K_self if k_self is None else k_self
        a_fwd, a_bwd = self._dense_coupling_adjacency(
            num_nodes=num_nodes,
            dtype=self_matrix.dtype,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
        )
        coupling = self.dense_tied_neighbor(a_fwd)
        if a_bwd is not None:
            coupling = coupling + torch.kron(a_bwd, self.K_bwd)
        if k_self_blocks is None:
            identity = torch.eye(num_nodes, dtype=a_fwd.dtype, device=a_fwd.device)
            return torch.kron(identity, self_matrix) + coupling

        expected = (num_nodes, self.latent_dim, self.latent_dim)
        if k_self_blocks.shape != expected:
            msg = (
                f"k_self_blocks must have shape {expected}, "
                f"got {tuple(k_self_blocks.shape)}"
            )
            raise ValueError(msg)
        self_blocks = torch.block_diag(*k_self_blocks.unbind(0))
        return self_blocks + coupling

    def dense_effective_inverse(
        self,
        hyperedge_index: Tensor | None = None,
        num_nodes: int | None = None,
        *,
        hyperedge_weight: Tensor | None = None,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
        k_self: Tensor | None = None,
        k_self_blocks: Tensor | None = None,
    ) -> Tensor:
        """Assemble and invert the matrix of the whole network.

        Compute it once when many steps are inverted on the same hypergraph.

        Parameters
        ----------
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``, for
            ``"zhou_symmetric"``.
        num_nodes : int or None, optional
            Number of nodes ``N``, required.
        hyperedge_weight : Tensor or None, optional
            Weights with shape ``(num_hyperedges,)``.
        tail_index, head_index : Tensor or None, optional
            Pairs of tail or head node and hyperedge, for the directed modes.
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
            hyperedge_index,
            num_nodes,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            k_self=k_self,
            k_self_blocks=k_self_blocks,
        )
        return dense_inverse_or_pinv(effective)

    def spectrum(
        self,
        hyperedge_index: Tensor | None = None,
        num_nodes: int | None = None,
        *,
        hyperedge_weight: Tensor | None = None,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
        time_step: float = 1.0,
    ) -> KoopmanSpectrum:
        """Return the eigenvalues and modes of the network on a hypergraph.

        The assembled matrix is decomposed for every ``sparsity``.

        Parameters
        ----------
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``, for
            ``"zhou_symmetric"``.
        num_nodes : int or None, optional
            Number of nodes ``N``, required.
        hyperedge_weight : Tensor or None, optional
            Weights with shape ``(num_hyperedges,)``.
        tail_index, head_index : Tensor or None, optional
            Pairs of tail or head node and hyperedge, for the directed modes.
        time_step : float, optional
            Time between snapshots, used for growth rates and frequencies. Default is
            ``1.0``.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues, modes, growth rates, and frequencies.
        """
        return compute_spectrum(
            self.effective_matrix(
                hyperedge_index,
                num_nodes,
                hyperedge_weight=hyperedge_weight,
                tail_index=tail_index,
                head_index=head_index,
            ),
            time_step,
        )

    def forward(
        self,
        z: Tensor,
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        control: Tensor | None = None,
        *,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
    ) -> Tensor:
        """Advance node states by one step.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``, for
            ``"zhou_symmetric"``.
        hyperedge_weight : Tensor or None, optional
            Weights with shape ``(num_hyperedges,)``.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        tail_index, head_index : Tensor or None, optional
            Pairs of tail or head node and hyperedge, for the directed modes.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``z`` does not have shape ``(num_nodes, latent_dim)``, if the hyperedges
            that ``incidence_mode`` needs are missing, or if ``control`` is missing for
            a model with control inputs or given for one without.
        """
        if z.ndim != 2:
            msg = (
                "HypergraphKoopmanOperator expects z with shape "
                f"(num_nodes, latent_dim), got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        if z.shape[-1] != self.latent_dim:
            msg = (
                f"Expected trailing dimension {self.latent_dim}, "
                f"got shape {tuple(z.shape)}"
            )
            raise ValueError(msg)

        from koopman_graph.graph_utils.topology import (
            hyperedge_forward_random_walk_matvec,
            hyperedge_normalized_adjacency_matvec,
        )

        orbit_incidence = self._orbit_incidence_for_binding(
            hyperedge_index=hyperedge_index,
            tail_index=tail_index,
            head_index=head_index,
        )
        self.ensure_orbit_binding(z.shape[0], hyperedge_index=orbit_incidence)

        if self.incidence_mode == "zhou_symmetric":
            if hyperedge_index is None:
                msg = "hyperedge_index is required when incidence_mode='zhou_symmetric'"
                raise ValueError(msg)
            coupled = hyperedge_normalized_adjacency_matvec(
                hyperedge_index,
                z,
                hyperedge_weight=hyperedge_weight,
                num_nodes=z.shape[0],
            )
            z_next = self.apply_tied_self(z) + self.apply_tied_neighbor(coupled)
        else:
            tail, head = self._require_directed_incidence(
                tail_index=tail_index,
                head_index=head_index,
            )
            coupled_fwd = hyperedge_forward_random_walk_matvec(
                tail,
                head,
                z,
                hyperedge_weight=hyperedge_weight,
                num_nodes=z.shape[0],
            )
            z_next = self.apply_tied_self(z) + self.apply_tied_neighbor(coupled_fwd)
            if self.incidence_mode == "dual_random_walk":
                coupled_bwd = hyperedge_forward_random_walk_matvec(
                    head,
                    tail,
                    z,
                    hyperedge_weight=hyperedge_weight,
                    num_nodes=z.shape[0],
                )
                z_next = z_next + coupled_bwd @ self.K_bwd.T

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
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
    ) -> Tensor:
        """Advance node states by one step, the same as calling the operator.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        edge_index, edge_weight : Tensor or None, optional
            Ignored; the coupling uses hyperedges.
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``. Required for
            ``"zhou_symmetric"``.
        hyperedge_weight : Tensor or None, optional
            Weights with shape ``(num_hyperedges,)``.
        tail_index, head_index : Tensor or None, optional
            Pairs of tail or head node and hyperedge. Required for the directed modes.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        _ = delta_t, edge_index, edge_weight
        return self.forward(
            z,
            hyperedge_index,
            hyperedge_weight,
            control=control,
            tail_index=tail_index,
            head_index=head_index,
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
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous node states.

        ``sparsity="dense"`` inverts the matrix of the network, so the result is exact;
        a singular matrix falls back to the pseudo-inverse. ``"block_diagonal"`` inverts
        node by node and is approximate unless the coupling is zero. ``"distributed"``
        iterates without assembling the matrix and needs the same self matrix for all
        nodes. The last two need ``incidence_mode="zhou_symmetric"``.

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
        edge_index, edge_weight : Tensor or None, optional
            Ignored; the coupling uses hyperedges.
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``, for
            ``"zhou_symmetric"``.
        hyperedge_weight : Tensor or None, optional
            Weights with shape ``(num_hyperedges,)``.
        tail_index, head_index : Tensor or None, optional
            Pairs of tail or head node and hyperedge, for the directed modes.

        Returns
        -------
        Tensor
            Previous latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If the incidence or ``control`` is missing, a shape is wrong, an option is
            not supported by the chosen ``sparsity``, or the iteration of
            ``"distributed"`` does not converge.
        """
        from koopman_graph.operators.graph_inverse import (
            block_diagonal_hypergraph_inverse_advance,
        )

        _ = delta_t, edge_index, edge_weight
        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            msg = (
                "HypergraphKoopmanOperator.inverse_advance expects z with shape "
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
            if self.incidence_mode != "zhou_symmetric":
                msg = (
                    "block_diagonal inverse_advance supports only "
                    "incidence_mode='zhou_symmetric'; use sparsity='dense' "
                    f"for {self.incidence_mode!r}"
                )
                raise ValueError(msg)
            if hyperedge_index is None:
                msg = (
                    "hyperedge_index is required for "
                    "HypergraphKoopmanOperator.inverse_advance"
                )
                raise ValueError(msg)
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is only supported for "
                    "HypergraphKoopmanOperator sparsity='dense'"
                )
                raise ValueError(msg)
            k_self_override, k_self_blocks = _bilinear_self_factors()
            if k_self_blocks is None and k_self_override is None:
                k_self_blocks = self.tied_self_blocks(num_nodes)
            return block_diagonal_hypergraph_inverse_advance(
                adjusted,
                k_self=(
                    k_self_override if k_self_override is not None else self.K_self
                ),
                k_hedge=self.neighbor_factor(),
                hyperedge_index=hyperedge_index,
                hyperedge_weight=hyperedge_weight,
                k_self_blocks=k_self_blocks,
            )

        if self.sparsity == "distributed" and inverse_matrix is not None:
            msg = (
                "inverse_matrix is only supported for "
                "HypergraphKoopmanOperator sparsity='dense'"
            )
            raise ValueError(msg)

        if inverse_matrix is None:
            k_self_override, k_self_blocks = _bilinear_self_factors()
            if k_self_blocks is None and k_self_override is None:
                k_self_blocks = self.tied_self_blocks(num_nodes)
            if self.sparsity == "distributed":
                if k_self_blocks is not None:
                    msg = (
                        "HypergraphKoopmanOperator sparsity='distributed' "
                        "inverse requires a shared K_self (orbit ties / "
                        "per-node bilinear self blocks are unsupported)"
                    )
                    raise ValueError(msg)
                if self.incidence_mode != "zhou_symmetric":
                    msg = (
                        "matrix-free hypergraph inverse supports "
                        "incidence_mode='zhou_symmetric' only; use "
                        "sparsity='dense' for directed incidence"
                    )
                    raise ValueError(msg)
                if hyperedge_index is None:
                    msg = (
                        "hyperedge_index is required for "
                        "HypergraphKoopmanOperator sparsity='distributed' inverse"
                    )
                    raise ValueError(msg)
                result = invert_k_eff_hypergraph(
                    flatten_node_latents(adjusted),
                    k_self=(
                        k_self_override if k_self_override is not None else self.K_self
                    ),
                    k_hedge=self.K_hedge,
                    hyperedge_index=hyperedge_index,
                    num_nodes=num_nodes,
                    hyperedge_weight=hyperedge_weight,
                )
                return unflatten_node_latents(
                    result.solution,
                    num_nodes=num_nodes,
                    latent_dim=self.latent_dim,
                )
            inverse_matrix = self.dense_effective_inverse(
                hyperedge_index,
                num_nodes,
                hyperedge_weight=hyperedge_weight,
                tail_index=tail_index,
                head_index=head_index,
                k_self=k_self_override,
                k_self_blocks=k_self_blocks,
            )

        flat = adjusted.reshape(-1)
        recovered = (inverse_matrix @ flat).view_as(adjusted)
        return recovered
