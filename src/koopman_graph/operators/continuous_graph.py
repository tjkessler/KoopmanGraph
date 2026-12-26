"""The Koopman operator with coupling between neighbors, in continuous time."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators._cache import BoundedCache, ParameterStamp, is_same_content
from koopman_graph.operators.continuous import ContinuousKoopmanOperator
from koopman_graph.operators.continuous_propagation import (
    advance_controlled_network,
)
from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
    build_stability_certificate,
    cache_is_differentiable,
    coupling_noise,
)
from koopman_graph.operators.control import (
    ControlMode,
    all_or_nothing,
    effective_bilinear_matrix,
    per_node_effective_bilinear_matrices,
)
from koopman_graph.operators.graph_types import (
    DISCRETE_GRAPH_ADJACENCY_MODES,
    GraphAdjacency,
)
from koopman_graph.operators.kronecker_spectrum import (
    kronecker_sum_spectrum_eligible,
    spectrum_l_eff_kronecker_sum,
)
from koopman_graph.operators.matrix_free import (
    DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES,
    leading_spectrum,
    spectrum_k_eff_graph,
)
from koopman_graph.operators.stable import (
    StableGraphGenerators,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_generator_spectrum

ContinuousGraphSparsity = Literal["dense", "block_diagonal", "distributed"]


class ContinuousGraphKoopmanOperator(nn.Module):
    """One generator for each node's own state and one for its neighbors.

    The stacked node states follow ``dz/dt = L_eff z``, and a step of length ``Δt`` is
    ``expm(L_eff Δt)``. ``adjacency`` sets ``L_eff``:

    - ``"symmetric"``: ``I ⊗ L_self + Â ⊗ L_nbr`` with ``Â = D^{-1/2} A D^{-1/2}``, for
      undirected graphs.
    - ``"random_walk"``: the same with ``Â = D_out^{-1} A``. Each node averages the
      nodes its edges point to.
    - ``"dual_random_walk"``: adds ``Â_b ⊗ L_bwd`` with ``Â_b = D_in^{-1} A^T``.
    - ``"laplacian"``: ``D_out - A`` in place of ``Â``. Row ``i`` sums the differences
      to the neighbors, as in diffusion, circuits, and the swing equation.

    Use it for irregular sampling, or when you want growth rates per unit of time. The
    number of parameters does not depend on the size of the graph. Select it with
    ``koopman="graph"`` and ``dynamics_mode="continuous"``.

    Each step needs the exponential of an ``N·d × N·d`` matrix, so the cost grows
    quickly with the number of nodes. ``sparsity="block_diagonal"`` avoids it by
    ignoring the neighbors. For long records on large graphs with even sampling, use
    :class:`~koopman_graph.GraphKoopmanOperator`.

    With ``parameterization="stable"``, every mode decays on every undirected graph with
    non-negative weights. The other parameterizations limit each generator separately,
    and the network can still be unstable; check it with :meth:`spectrum`.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    parameterization : Parameterization
        Parameterization of the self and neighbor generators.
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}
        How the adjacency is normalized.
    sparsity : {"dense", "block_diagonal", "distributed"}
        How steps and spectra are computed.
    max_real_eigenvalue : float
        Largest decay rate of a single generator.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_real_eigenvalue: float = 1.0,
        control_dim: int = 0,
        control_mode: ControlMode = "additive",
        bilinear_rank: int | None = None,
        sparsity: ContinuousGraphSparsity = "dense",
        adjacency: GraphAdjacency = "symmetric",
    ) -> None:
        """Create the self, neighbor, and control matrices.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How ``L_self`` starts. Neighbor generators start near zero, except with
            ``"dissipative"``.
        init_scale : float, optional
            Noise scale of the initialization.
        parameterization : Parameterization, optional
            Parameterization of the self and neighbor generators, described in
            :class:`~koopman_graph.ContinuousKoopmanOperator`. ``"stable"`` treats them
            jointly and needs ``adjacency="symmetric"``. ``"auxiliary_spectral"`` is not
            available. Default is ``"dense"``.
        max_real_eigenvalue : float, optional
            Largest decay rate of a single generator, per unit of time. ``"dense"``,
            ``"dissipative"``, and ``"stable"`` ignore it. Default is ``1.0``.
        control_dim : int, optional
            Number of control inputs. Default is ``0``.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the dynamics. Default is ``"additive"``.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        sparsity : {"dense", "block_diagonal", "distributed"}, optional
            ``"dense"`` (default) uses the full matrix exponential. ``"block_diagonal"``
            uses ``L_self`` only, so neighbors have no effect. ``"distributed"`` steps
            like ``"dense"``, but :meth:`spectrum` returns only leading eigenvalues.
        adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}, \
optional
            How the adjacency is normalized. ``"laplacian"`` cannot be combined with
            ``sparsity="distributed"``. Default is ``"symmetric"``.

        Raises
        ------
        ValueError
            If an option is unknown or options cannot be combined.
        """
        super().__init__()
        if sparsity not in {"dense", "block_diagonal", "distributed"}:
            msg = (
                "ContinuousGraphKoopmanOperator sparsity must be 'dense', "
                f"'block_diagonal', or 'distributed', got {sparsity!r}"
            )
            raise ValueError(msg)
        if adjacency not in DISCRETE_GRAPH_ADJACENCY_MODES:
            accepted = ", ".join(sorted(DISCRETE_GRAPH_ADJACENCY_MODES))
            msg = (
                "ContinuousGraphKoopmanOperator adjacency must be one of "
                f"{{{accepted}}}, got {adjacency!r}"
            )
            raise ValueError(msg)
        if adjacency == "laplacian" and sparsity == "distributed":
            msg = "adjacency='laplacian' cannot be combined with sparsity='distributed'"
            raise ValueError(msg)
        if parameterization == "auxiliary_spectral":
            msg = (
                "parameterization='auxiliary_spectral' is not supported for "
                "ContinuousGraphKoopmanOperator (state-dependent + topology)"
            )
            raise ValueError(msg)

        self.latent_dim = latent_dim
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.parameterization = parameterization
        self.max_real_eigenvalue = max_real_eigenvalue
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank
        self.sparsity = sparsity
        self.adjacency = adjacency

        self._self = ContinuousKoopmanOperator(
            latent_dim,
            init_mode=init_mode,
            init_scale=init_scale,
            parameterization=parameterization,
            max_real_eigenvalue=max_real_eigenvalue,
            control_dim=control_dim,
            control_mode=control_mode,
            bilinear_rank=bilinear_rank,
        )
        self._nbr = ContinuousKoopmanOperator(
            latent_dim,
            init_mode="identity",
            init_scale=init_scale,
            parameterization=parameterization,
            max_real_eigenvalue=max_real_eigenvalue,
            control_dim=0,
        )
        self._bwd: ContinuousKoopmanOperator | None
        if adjacency == "dual_random_walk":
            self._bwd = ContinuousKoopmanOperator(
                latent_dim,
                init_mode="identity",
                init_scale=init_scale,
                parameterization=parameterization,
                max_real_eigenvalue=max_real_eigenvalue,
                control_dim=0,
            )
        else:
            self._bwd = None
        self._stable: StableGraphGenerators | None = None
        if parameterization == "stable":
            if adjacency != "symmetric":
                msg = (
                    "parameterization='stable' requires adjacency='symmetric' for "
                    "ContinuousGraphKoopmanOperator: the joint certificate needs a "
                    f"graph filter with real spectrum, got adjacency={adjacency!r}"
                )
                raise ValueError(msg)
            self._stable = StableGraphGenerators(
                latent_dim, init_mode=init_mode, init_scale=init_scale
            )
            self._self.link_stable_factor(self._stable, 0)
            self._nbr.link_stable_factor(self._stable, 1)
        self._reset_neighbor_parameters()
        # Reuse the assembled generator and its exponential within one loss evaluation.
        self._cache_stamp: ParameterStamp | None = None
        self._leff_cache = BoundedCache()
        self._phi_cache = BoundedCache()

    def clear_transition_cache(self) -> None:
        """Forget the assembled generators and their exponentials.

        This only frees memory. Stored matrices are rebuilt on their own when a
        parameter, the graph, or ``Δt`` changes, and they are not saved with the model.
        """
        self._leff_cache.clear()
        self._phi_cache.clear()
        self._cache_stamp = None

    def _drop_stale_transitions(self) -> None:
        """Forget stored generators if a parameter has changed."""
        if self._cache_stamp is None or not self._cache_stamp.matches(
            self.parameters()
        ):
            self._leff_cache.clear()
            self._phi_cache.clear()
            self._cache_stamp = ParameterStamp(self.parameters())

    def _topology_payload_equal(
        self,
        edge_index_a: Tensor,
        edge_weight_a: Tensor | None,
        edge_index_b: Tensor,
        edge_weight_b: Tensor | None,
    ) -> bool:
        """Return whether two graphs have the same edges and weights.

        Parameters
        ----------
        edge_index_a, edge_index_b : Tensor
            Edge indices with shape ``(2, num_edges)``.
        edge_weight_a, edge_weight_b : Tensor or None
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        bool
            ``True`` when edges and weights agree.
        """
        if not torch.equal(edge_index_a, edge_index_b):
            return False
        if (edge_weight_a is None) != (edge_weight_b is None):
            return False
        if edge_weight_a is None:
            return True
        assert edge_weight_b is not None
        return is_same_content(edge_weight_a, edge_weight_b)

    def _lookup_cached_generator(
        self,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        num_nodes: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor | None:
        """Return the stored generator of a graph, if there is one.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.
        num_nodes : int
            Number of nodes ``N``.
        dtype : torch.dtype
            Type of the generator.
        device : torch.device
            Device of the generator.

        Returns
        -------
        Tensor or None
            Stored generator, or ``None``.
        """
        self._drop_stale_transitions()
        for (
            cached_index,
            cached_weight,
            cached_nodes,
            cached_dtype,
            cached_device,
            cached_generator,
        ) in self._leff_cache:
            if (
                cached_nodes == num_nodes
                and cached_dtype == dtype
                and cached_device == device
                and self._topology_payload_equal(
                    edge_index, edge_weight, cached_index, cached_weight
                )
                and cache_is_differentiable(cached_generator)
            ):
                return cached_generator
        return None

    def _lookup_cached_transition(
        self,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        delta_value: float,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor | None:
        """Return the stored step matrix of a graph and interval, if there is one.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.
        delta_value : float
            Length of the interval.
        dtype : torch.dtype
            Type of the matrix.
        device : torch.device
            Device of the matrix.

        Returns
        -------
        Tensor or None
            Stored matrix, or ``None``.
        """
        self._drop_stale_transitions()
        for (
            cached_index,
            cached_weight,
            cached_delta,
            cached_dtype,
            cached_device,
            cached_phi,
        ) in self._phi_cache:
            if (
                cached_delta == delta_value
                and cached_dtype == dtype
                and cached_device == device
                and self._topology_payload_equal(
                    edge_index, edge_weight, cached_index, cached_weight
                )
                and cache_is_differentiable(cached_phi)
            ):
                return cached_phi
        return None

    def _reset_factor_parameters(
        self,
        module: ContinuousKoopmanOperator,
        *,
        allow_noise: bool,
    ) -> None:
        """Set a neighbor generator to its starting value.

        Parameters
        ----------
        module : ContinuousKoopmanOperator
            Generator to reset.
        allow_noise : bool
            Whether to add noise of size ``init_scale``.
        """
        if self.parameterization == "dense":
            dense_l = module.L
            with torch.no_grad():
                dense_l.zero_()
                if allow_noise and self.init_mode in {"identity_noise", "xavier"}:
                    dense_l.add_(coupling_noise(dense_l, self.init_scale))
            return
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.zero_()
            if allow_noise and self.init_mode in {"identity_noise", "xavier"}:
                for parameter in module.parameters():
                    parameter.add_(coupling_noise(parameter, self.init_scale))

    def _reset_neighbor_parameters(self) -> None:
        """Set the neighbor generators to their starting values.

        ``L_nbr`` starts near zero and ``L_bwd`` at zero, so that ``"dual_random_walk"``
        starts as ``"random_walk"``.
        """
        self._reset_factor_parameters(self._nbr, allow_noise=True)
        if self._bwd is not None:
            self._reset_factor_parameters(self._bwd, allow_noise=False)

    def reset_parameters(self) -> None:
        """Reinitialize all generators and the control matrices."""
        if self._stable is not None:
            self._stable.reset_parameters()
        self._self.reset_parameters()
        if self.control_dim > 0:
            self._self.reset_control_parameters()
        self._nbr.reset_parameters()
        if self._bwd is not None:
            self._bwd.reset_parameters()
        self._reset_neighbor_parameters()

    @property
    def L_self(self) -> Tensor:
        """Self generator with shape ``(latent_dim, latent_dim)``.

        Returns
        -------
        Tensor
            Current ``L_self``.
        """
        return self._self.L

    @property
    def L_nbr(self) -> Tensor:
        """Neighbor generator with shape ``(latent_dim, latent_dim)``.

        Returns
        -------
        Tensor
            Current ``L_nbr``.
        """
        return self._nbr.L

    @property
    def L_fwd(self) -> Tensor:
        """Neighbor generator along the edges, the same as :attr:`L_nbr`.

        Returns
        -------
        Tensor
            Current ``L_nbr``.
        """
        return self.L_nbr

    @property
    def L_bwd(self) -> Tensor:
        """Neighbor generator against the edges, for ``"dual_random_walk"`` only.

        Returns
        -------
        Tensor
            Current ``L_bwd``.

        Raises
        ------
        AttributeError
            If ``adjacency`` is not ``"dual_random_walk"``.
        """
        if self._bwd is None:
            msg = "L_bwd is only available when adjacency='dual_random_walk'"
            raise AttributeError(msg)
        return self._bwd.L

    @property
    def matrix(self) -> Tensor:
        """Self generator ``L_self``, not the generator of the network.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``. For the network use
            :meth:`effective_generator` and :meth:`spectrum`.
        """
        return self.L_self

    @property
    def L(self) -> Tensor:
        """Self generator, the same as :attr:`L_self`.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.
        """
        return self.matrix

    @all_or_nothing
    def set_dense_matrices(
        self,
        l_self: Tensor,
        l_nbr: Tensor,
        *,
        l_bwd: Tensor | None = None,
        control_matrix: Tensor | None = None,
        bilinear_matrices: Tensor | None = None,
    ) -> None:
        """Overwrite the self, neighbor, and control matrices.

        Needs ``parameterization="dense"``.

        Parameters
        ----------
        l_self : Tensor
            New ``L_self`` with shape ``(latent_dim, latent_dim)``.
        l_nbr : Tensor
            New ``L_nbr`` with shape ``(latent_dim, latent_dim)``.
        l_bwd : Tensor or None, optional
            New ``L_bwd``, for ``"dual_random_walk"`` only. ``None`` leaves it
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
            If the operator is not dense, ``l_bwd`` is given without
            ``"dual_random_walk"``, or a shape is wrong.
        """
        if l_bwd is not None and self._bwd is None:
            msg = "l_bwd is only valid when adjacency='dual_random_walk'"
            raise ValueError(msg)
        self._self.set_dense_matrix(
            l_self,
            control_matrix=control_matrix,
            bilinear_matrices=bilinear_matrices,
        )
        self._nbr.set_dense_matrix(l_nbr, control_matrix=None)
        if l_bwd is not None:
            assert self._bwd is not None
            self._bwd.set_dense_matrix(l_bwd, control_matrix=None)

    @property
    def B(self) -> Tensor | None:
        """Control matrix ``B``, or ``None`` without control.

        Returns
        -------
        Tensor or None
            Matrix with shape ``(control_dim, latent_dim)``.
        """
        if self.control_dim <= 0:
            return None
        return self._self.B

    def bound_metric(self) -> Tensor:
        """Return the largest bound among the self and neighbor generators.

        With ``parameterization="stable"`` this bounds the real part of every eigenvalue
        of the network, on every undirected graph with non-negative weights. Otherwise
        it is only the largest of the separate bounds, and the network can be unstable
        even when it is negative. Use :meth:`spectrum` for the network.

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
        return metric

    def max_real_part(self) -> Tensor:
        """Return the largest real part of the eigenvalues of ``L_self``.

        Returns
        -------
        Tensor
            Scalar. It describes one node without neighbors; for the network use
            :meth:`spectrum`.
        """
        return self._self.max_real_part()

    def spectral_radius(self) -> Tensor:
        """Return :meth:`max_real_part`, under the name discrete operators use.

        Returns
        -------
        Tensor
            Scalar ``max Re λ(L_self)``. It is a rate, not a magnitude, and can be
            negative.
        """
        return self.max_real_part()

    def stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin guaranteed by the parameterization, if any.

        With ``parameterization="stable"`` it holds for the network on every undirected
        graph with non-negative weights. Otherwise it covers ``L_self`` only.

        Returns
        -------
        StabilityCertificate or None
            Certificate, or ``None`` when the parameterization does not guarantee
            stability.
        """
        if self._stable is not None:
            return build_stability_certificate(-self._stable.certified_bound())
        return self._self.stability_certificate()

    def _dense_neighbor_coupling(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None,
        dtype: torch.dtype,
    ) -> Tensor:
        """Assemble the coupling term of the network generator.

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
            return torch.kron(adj, self.L_nbr)

        adj_fwd = dense_random_walk_normalized_adjacency(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=dtype,
            direction="forward",
        )
        coupling = torch.kron(adj_fwd, self.L_nbr)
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
        return coupling + torch.kron(adj_bwd, self.L_bwd)

    def effective_generator(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None = None,
        *,
        l_self: Tensor | None = None,
        l_self_blocks: Tensor | None = None,
    ) -> Tensor:
        """Assemble the generator of the whole network.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        l_self : Tensor or None, optional
            Generator to use for every node in place of ``L_self``.
        l_self_blocks : Tensor or None, optional
            One self generator per node, with shape ``(N, d, d)``. Cannot be combined
            with ``l_self``.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.

        Raises
        ------
        ValueError
            If both ``l_self`` and ``l_self_blocks`` are given, or ``l_self_blocks`` has
            the wrong shape.

        Notes
        -----
        The result is reused for the same graph and parameters unless ``l_self`` or
        ``l_self_blocks`` is given.
        """
        if l_self is not None and l_self_blocks is not None:
            msg = "Pass at most one of l_self and l_self_blocks"
            raise ValueError(msg)

        use_cache = l_self is None and l_self_blocks is None
        if use_cache:
            cached = self._lookup_cached_generator(
                edge_index,
                edge_weight,
                num_nodes,
                self.L_self.dtype,
                self.L_self.device,
            )
            if cached is not None:
                return cached

        self_matrix = self.L_self if l_self is None else l_self
        neighbor = self._dense_neighbor_coupling(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            dtype=self_matrix.dtype,
        )
        if l_self_blocks is None:
            identity = torch.eye(
                num_nodes,
                dtype=neighbor.dtype,
                device=neighbor.device,
            )
            generator = torch.kron(identity, self_matrix) + neighbor
        else:
            expected = (num_nodes, self.latent_dim, self.latent_dim)
            if l_self_blocks.shape != expected:
                msg = (
                    f"l_self_blocks must have shape {expected}, "
                    f"got {tuple(l_self_blocks.shape)}"
                )
                raise ValueError(msg)
            self_blocks = torch.block_diag(*l_self_blocks.unbind(0))
            generator = self_blocks + neighbor

        if use_cache:
            self._leff_cache.append(
                (
                    edge_index.clone(),
                    None if edge_weight is None else edge_weight.detach().clone(),
                    num_nodes,
                    generator.dtype,
                    generator.device,
                    generator,
                )
            )
        return generator

    def spectrum(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None = None,
    ) -> KoopmanSpectrum:
        """Return the eigenvalues and modes of the network on a graph.

        Growth rates are the real parts of the eigenvalues, per unit of time. For
        ``adjacency`` in ``"symmetric"`` and ``"random_walk"`` the ``N·d`` eigenvalues
        come from ``N`` small problems. This is exact and much faster than decomposing
        the assembled generator, which is done otherwise.

        With ``sparsity="distributed"`` only a few eigenvalues of largest magnitude are
        computed. For decaying dynamics these are usually the fastest modes; use
        ``"dense"`` to see the slow ones.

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
        KoopmanSpectrum
            Eigenvalues and modes, slowest decay first. With
            ``sparsity="block_diagonal"`` they belong to ``I ⊗ L_self``, the generator
            that the forward step uses.
        """
        if self.sparsity == "block_diagonal":
            # The forward step of this mode uses ``L_self`` only.
            identity = torch.eye(
                num_nodes, dtype=self.L_self.dtype, device=self.L_self.device
            )
            return compute_generator_spectrum(
                torch.kron(identity, self.L_self.contiguous())
            )
        if self.sparsity == "distributed":
            ambient = int(num_nodes) * int(self.latent_dim)
            n_modes = min(DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES, ambient)
            result = spectrum_k_eff_graph(
                k_self=self.L_self,
                k_nbr=self.L_nbr,
                edge_index=edge_index,
                num_nodes=num_nodes,
                num_modes=n_modes,
                adjacency=self.adjacency,
                edge_weight=edge_weight,
                k_bwd=None if self._bwd is None else self.L_bwd,
            )
            return leading_spectrum(result, None)

        if kronecker_sum_spectrum_eligible(
            adjacency=self.adjacency,
            sparsity=self.sparsity,
            shared_self=True,
        ):
            kronecker = spectrum_l_eff_kronecker_sum(
                l_self=self.L_self,
                l_nbr=self.L_nbr,
                edge_index=edge_index,
                num_nodes=num_nodes,
                adjacency=self.adjacency,
                edge_weight=edge_weight,
            )
            if kronecker is not None:
                return kronecker

        return compute_generator_spectrum(
            self.effective_generator(edge_index, num_nodes, edge_weight=edge_weight)
        )

    def transition_matrix(
        self,
        delta_t: float | Tensor,
        edge_index: Tensor,
        num_nodes: int,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Return ``expm(L_eff Δt)``, the matrix of one step of the network.

        The result is reused for the same graph, ``Δt``, and parameters.

        Parameters
        ----------
        delta_t : float or Tensor
            Length of the interval.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.
        """
        dtype = self.L_self.dtype
        device = self.L_self.device
        delta = torch.as_tensor(delta_t, dtype=dtype, device=device)
        delta_value = float(delta.detach().reshape(-1)[0].item())
        cached_phi = self._lookup_cached_transition(
            edge_index,
            edge_weight,
            delta_value,
            dtype,
            device,
        )
        if cached_phi is not None:
            return cached_phi
        generator = self.effective_generator(
            edge_index, num_nodes, edge_weight=edge_weight
        )
        phi = _linalg.matrix_exp(generator * delta)
        self._phi_cache.append(
            (
                edge_index.clone(),
                None if edge_weight is None else edge_weight.detach().clone(),
                delta_value,
                generator.dtype,
                generator.device,
                phi,
            )
        )
        return phi

    def _advance_dense(
        self,
        z: Tensor,
        delta_t: Tensor,
        *,
        control: Tensor | None,
        edge_index: Tensor,
        edge_weight: Tensor | None,
    ) -> Tensor:
        """Advance with the matrix exponential of the whole network.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        delta_t : Tensor
            Length of the interval.
        control : Tensor or None
            Control, constant over the interval.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``control`` is missing, not applicable, or has the wrong shape.
        """
        num_nodes = z.shape[0]
        if self.control_dim == 0:
            if control is not None:
                msg = "control input provided to an uncontrolled operator"
                raise ValueError(msg)
            # Without control the exponential can be reused.
            transition = self.transition_matrix(
                delta_t, edge_index, num_nodes, edge_weight=edge_weight
            )
            return (z.reshape(1, -1) @ transition.T).view_as(z)
        if control is None:
            msg = "control input is required when control_dim > 0"
            raise ValueError(msg)

        l_self_override: Tensor | None = None
        l_self_blocks: Tensor | None = None
        if self.control_mode == "bilinear":
            coupling = self._self.bilinear_matrices()
            if control.ndim == 1:
                l_self_override = effective_bilinear_matrix(
                    self.L_self, control, coupling
                )
            elif control.ndim == 2:
                l_self_blocks = per_node_effective_bilinear_matrices(
                    self.L_self, control, coupling
                )

        generator = self.effective_generator(
            edge_index,
            num_nodes,
            edge_weight=edge_weight,
            l_self=l_self_override,
            l_self_blocks=l_self_blocks,
        )

        assert self.B is not None
        return advance_controlled_network(
            z, delta_t, control, generator=generator, control_matrix=self.B
        )

    def _advance_block_diagonal(
        self,
        z: Tensor,
        delta_t: float | Tensor,
        *,
        control: Tensor | None,
    ) -> Tensor:
        """Advance each node by ``L_self`` only.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        delta_t : float or Tensor
            Length of the interval.
        control : Tensor or None
            Control, constant over the interval.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.
        """
        return self._self.advance(z, delta_t, control=control)

    def forward(
        self,
        z: Tensor,
        delta_t: float | Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
        control: Tensor | None = None,
    ) -> Tensor:
        """Advance node states over an interval.

        The step is exact for a control that is constant over the interval, whether all
        nodes share it or each has its own.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        delta_t : float or Tensor
            Length of the interval. ``0`` returns ``z``.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        control : Tensor or None, optional
            Control, constant over the interval, with shape ``(control_dim,)`` or
            ``(num_nodes, control_dim)``. Required when ``control_dim > 0``.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``z`` does not have shape ``(num_nodes, latent_dim)``.
        """
        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            msg = (
                "ContinuousGraphKoopmanOperator expects z with shape "
                f"(num_nodes, {self.latent_dim}), got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
        if bool((delta == 0).all().item()):
            return z

        if self.sparsity == "block_diagonal":
            return self._advance_block_diagonal(z, delta, control=control)
        return self._advance_dense(
            z,
            delta,
            control=control,
            edge_index=edge_index,
            edge_weight=edge_weight,
        )

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance node states over an interval, the same as calling the operator.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        delta_t : float, Tensor, or None, optional
            Length of the interval, required. ``0`` returns ``z``.
        control : Tensor or None, optional
            Control, constant over the interval, with shape ``(control_dim,)`` or
            ``(num_nodes, control_dim)``.
        edge_index : Tensor or None, optional
            Edge index with shape ``(2, num_edges)``, required.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``delta_t`` or ``edge_index`` is missing, or ``z`` or ``control`` has the
            wrong shape.
        """
        if delta_t is None:
            msg = "delta_t is required for ContinuousGraphKoopmanOperator.advance"
            raise ValueError(msg)
        if edge_index is None:
            msg = "edge_index is required for ContinuousGraphKoopmanOperator.advance"
            raise ValueError(msg)
        return self.forward(
            z, delta_t, edge_index, edge_weight=edge_weight, control=control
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
        """Recover the node states at the start of an interval.

        Parameters
        ----------
        z : Tensor
            Latent states at the end of the interval, with shape
            ``(num_nodes, latent_dim)``.
        delta_t : float, Tensor, or None, optional
            Length of the interval, required.
        control : Tensor or None, optional
            Control applied during the interval. Required when ``control_dim > 0``.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse step with shape ``(N·d, N·d)``. Only without control and
            not with ``sparsity="block_diagonal"``.
        edge_index : Tensor or None, optional
            Edge index with shape ``(2, num_edges)``, required.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Latent states at the start of the interval.

        Raises
        ------
        ValueError
            If a required argument is missing, or ``inverse_matrix`` or ``control`` does
            not apply.

        Notes
        -----
        With ``sparsity="block_diagonal"`` only ``L_self`` is inverted, which matches
        the forward step.
        """
        if delta_t is None:
            msg = (
                "delta_t is required for ContinuousGraphKoopmanOperator.inverse_advance"
            )
            raise ValueError(msg)
        if edge_index is None:
            msg = (
                "edge_index is required for "
                "ContinuousGraphKoopmanOperator.inverse_advance"
            )
            raise ValueError(msg)
        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            msg = (
                "ContinuousGraphKoopmanOperator.inverse_advance expects z with "
                f"shape (num_nodes, {self.latent_dim}), got {tuple(z.shape)}"
            )
            raise ValueError(msg)

        if self.sparsity == "block_diagonal":
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is only supported for "
                    "ContinuousGraphKoopmanOperator sparsity='dense'"
                )
                raise ValueError(msg)
            return self._self.inverse_advance(z, delta_t, control=control)

        delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
        if self.control_dim > 0:
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is not supported for controlled "
                    "ContinuousGraphKoopmanOperator.inverse_advance"
                )
                raise ValueError(msg)
            # The control is constant over the interval, so a step of length -delta_t
            # undoes the forward step.
            return self._advance_dense(
                z,
                -delta,
                control=control,
                edge_index=edge_index,
                edge_weight=edge_weight,
            )

        if control is not None:
            msg = "control input provided to an uncontrolled operator"
            raise ValueError(msg)
        # "distributed" steps with expm(L_eff dt), so the inverse is the same as for
        # "dense".
        if inverse_matrix is None:
            generator = self.effective_generator(
                edge_index, z.shape[0], edge_weight=edge_weight
            )
            inverse_matrix = _linalg.matrix_exp(generator * (-delta))
        recovered = z.reshape(1, -1) @ inverse_matrix.T
        return recovered.view_as(z)
