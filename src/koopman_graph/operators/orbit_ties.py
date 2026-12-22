"""Separate matrices for groups of equivalent nodes in graph and hypergraph operators.

Nodes that a symmetry of the graph maps onto each other form an orbit. With orbit ties,
nodes in the same orbit share ``K_self`` and ``K_nbr``, and different orbits have their
own.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from koopman_graph.graph_utils.representation import (
    IsotypicDecomposition,
    compute_isotypic_decomposition,
)
from koopman_graph.graph_utils.symmetry import (
    OrbitMethod,
    OrbitPartition,
    apply_orbit_self,
    assemble_orbit_self_blocks,
    hyperedge_two_section,
    node_orbit_index,
    node_orbit_partition,
    validate_orbit_partition,
)
from koopman_graph.operators.contract import InitMode, Parameterization
from koopman_graph.operators.control import ControlMode
from koopman_graph.operators.discrete import KoopmanOperator


def build_orbit_self_bank(
    *,
    num_orbits: int,
    latent_dim: int,
    init_mode: InitMode,
    init_scale: float,
    parameterization: Parameterization,
    max_spectral_radius: float,
    control_dim: int,
    control_mode: ControlMode,
    bilinear_rank: int | None,
) -> nn.ModuleList:
    """Create one matrix per orbit.

    Only the first one holds the control matrices.

    Parameters
    ----------
    num_orbits : int
        Number of orbits.
    latent_dim : int
        Width of the latent state.
    init_mode : InitMode
        How each matrix starts.
    init_scale : float
        Noise scale for ``"identity_noise"``.
    parameterization : Parameterization
        Parameterization of each matrix.
    max_spectral_radius : float
        Limit on the spectral radius of each matrix.
    control_dim : int
        Number of control inputs.
    control_mode : ControlMode
        How controls enter the step.
    bilinear_rank : int or None
        Rank of the bilinear matrices, or ``None`` for full matrices.

    Returns
    -------
    nn.ModuleList
        One :class:`~koopman_graph.KoopmanOperator` per orbit.
    """
    modules: list[KoopmanOperator] = []
    for orbit_id in range(num_orbits):
        modules.append(
            KoopmanOperator(
                latent_dim,
                init_mode=init_mode,
                init_scale=init_scale,
                parameterization=parameterization,
                max_spectral_radius=max_spectral_radius,
                control_dim=control_dim if orbit_id == 0 else 0,
                control_mode=control_mode,
                bilinear_rank=bilinear_rank if orbit_id == 0 else None,
            )
        )
    return nn.ModuleList(modules)


class OrbitTiedSelfMixin:
    """Adds one self matrix and one neighbor matrix per orbit to a network operator.

    Operators with several relations get separate self matrices only.
    """

    latent_dim: int
    init_mode: InitMode
    init_scale: float
    parameterization: Parameterization
    max_spectral_radius: float
    control_dim: int
    control_mode: ControlMode
    bilinear_rank: int | None
    _self: KoopmanOperator
    auto_orbits: bool
    orbit_method: OrbitMethod
    orbit_partition: OrbitPartition | None
    isotypic_symmetry: bool
    isotypic_decomposition: IsotypicDecomposition | None
    _orbit_selves: nn.ModuleList | None
    _orbit_nbrs: nn.ModuleList | None
    _node_orbit: Tensor | None

    def _init_orbit_config(
        self,
        *,
        orbit_partition: Sequence[Sequence[int]] | None,
        auto_orbits: bool,
        orbit_method: OrbitMethod,
        isotypic_symmetry: bool = False,
    ) -> None:
        """Store the symmetry options, and create the matrices if a partition is given.

        Parameters
        ----------
        orbit_partition : sequence of sequence of int or None
            Groups of nodes. Takes precedence over ``auto_orbits``.
        auto_orbits : bool
            Find the orbits of the first graph.
        orbit_method : {"auto", "exact"}
            How ``auto_orbits`` finds the orbits.
        isotypic_symmetry : bool, optional
            Use the exact orbits and store the
            :func:`~koopman_graph.graph_utils.compute_isotypic_decomposition` of the
            first graph.

        Raises
        ------
        ValueError
            If the options cannot be combined, ``orbit_method`` is unknown, or the
            operator has bilinear control.
        """
        if orbit_method not in {"auto", "exact"}:
            msg = f"orbit_method must be 'auto' or 'exact', got {orbit_method!r}"
            raise ValueError(msg)
        if isotypic_symmetry and orbit_partition is not None:
            msg = (
                "isotypic_symmetry is mutually exclusive with an explicit "
                "orbit_partition"
            )
            raise ValueError(msg)
        if isotypic_symmetry and auto_orbits:
            msg = (
                "isotypic_symmetry is mutually exclusive with auto_orbits; "
                "use koopman_symmetry='isotypic' alone"
            )
            raise ValueError(msg)
        if self.control_mode == "bilinear" and (
            orbit_partition is not None or auto_orbits or isotypic_symmetry
        ):
            msg = "node groups do not support control_mode='bilinear'"
            raise ValueError(msg)
        # auto_orbits stays True in checkpoints whose partition was found automatically.
        self.isotypic_symmetry = bool(isotypic_symmetry)
        self.isotypic_decomposition = None
        self.auto_orbits = bool(auto_orbits) or self.isotypic_symmetry
        self.orbit_method = "exact" if self.isotypic_symmetry else orbit_method
        self.orbit_partition = None
        self._orbit_selves = None
        self._orbit_nbrs = None
        self._node_orbit = None
        self._bound_edges: Tensor | None = None
        if orbit_partition is not None:
            num_nodes = max(max(orbit) for orbit in orbit_partition) + 1
            self.set_orbit_partition(orbit_partition, num_nodes=num_nodes)

    def _bound_over_orbits(self, metric: Tensor) -> Tensor:
        """Return the largest of a bound and those of the matrices of all orbits.

        Parameters
        ----------
        metric : Tensor
            Largest bound of the other matrices.

        Returns
        -------
        Tensor
            Scalar.
        """
        for bank in (self._orbit_selves, self._orbit_nbrs):
            for module in () if bank is None else bank:
                metric = torch.maximum(metric, module.bound_metric())
        return metric

    @property
    def uses_orbit_selves(self) -> bool:
        """Whether each orbit has its own matrices.

        Returns
        -------
        bool
            ``True`` once a partition is set.
        """
        return self._orbit_selves is not None

    def _bind_representative_neighbor_bank(self, num_orbits: int) -> None:
        """Create one neighbor matrix per orbit, starting from the shared one.

        The first one replaces the shared matrix, so no unused parameter remains.
        Operators with several relations keep their relation matrices common to all
        nodes.

        Parameters
        ----------
        num_orbits : int
            Number of orbits.
        """
        neighbor = getattr(self, "_nbr", None)
        if neighbor is None:
            neighbor = getattr(self, "_hedge", None)
        if neighbor is None:
            self._orbit_nbrs = None
            return
        self._orbit_nbrs = build_orbit_self_bank(
            num_orbits=num_orbits,
            latent_dim=self.latent_dim,
            init_mode="identity",
            init_scale=self.init_scale,
            parameterization=self.parameterization,
            max_spectral_radius=self.max_spectral_radius,
            control_dim=0,
            control_mode=self.control_mode,
            bilinear_rank=None,
        )
        state = neighbor.state_dict()
        for module in self._orbit_nbrs:
            module.load_state_dict(state)
        if getattr(self, "_nbr", None) is not None:
            self._nbr = self._orbit_nbrs[0]
        else:
            self._hedge = self._orbit_nbrs[0]

    def set_orbit_partition(
        self,
        partition: Sequence[Sequence[int]],
        *,
        num_nodes: int,
    ) -> None:
        """Give each orbit of a partition its own matrices.

        This creates new parameters, so call it before you build an optimizer. The self
        and control matrices start from their initial values. The neighbor matrices
        start as copies of the shared one.

        Parameters
        ----------
        partition : sequence of sequence of int
            Groups of nodes. Every node must be in exactly one.
        num_nodes : int
            Number of nodes.

        Raises
        ------
        ValueError
            If a group is empty, or a node is missing, repeated, or out of range.
        """
        validated = validate_orbit_partition(partition, num_nodes)
        like = next(self.parameters())
        self.orbit_partition = validated
        self._node_orbit = node_orbit_index(validated, num_nodes)
        self._orbit_selves = build_orbit_self_bank(
            num_orbits=len(validated),
            latent_dim=self.latent_dim,
            init_mode=self.init_mode,
            init_scale=self.init_scale,
            parameterization=self.parameterization,
            max_spectral_radius=self.max_spectral_radius,
            control_dim=self.control_dim,
            control_mode=self.control_mode,
            bilinear_rank=self.bilinear_rank,
        )
        # The first orbit also holds the control matrices.
        self._self = self._orbit_selves[0]
        self._bind_representative_neighbor_bank(len(validated))
        for bank in (self._orbit_selves, self._orbit_nbrs):
            if bank is not None:
                bank.to(device=like.device, dtype=like.dtype)

    def bind_auto_orbits(
        self,
        *,
        num_nodes: int,
        edge_index: Tensor | None = None,
        hyperedge_index: Tensor | None = None,
    ) -> None:
        """Find the orbits of a graph and give each its own matrices.

        Does nothing if a partition is already set.

        Parameters
        ----------
        num_nodes : int
            Number of nodes.
        edge_index : Tensor or None, optional
            Edge index with shape ``(2, num_edges)``.
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``, used when
            ``edge_index`` is missing. Nodes in a common hyperedge count as neighbors.

        Raises
        ------
        RuntimeError
            If the operator was not built to find orbits.
        ValueError
            If no graph is given.
        """
        if not self.auto_orbits and not self.isotypic_symmetry:
            msg = "bind_auto_orbits requires auto_orbits=True or isotypic_symmetry"
            raise RuntimeError(msg)
        if self.orbit_partition is not None:
            return
        if edge_index is None and hyperedge_index is None:
            msg = "edge_index or hyperedge_index is required to bind auto_orbits"
            raise ValueError(msg)
        if edge_index is None:
            assert hyperedge_index is not None
            edge_index = hyperedge_two_section(hyperedge_index, num_nodes)
        if self.isotypic_symmetry:
            # Store the isotypic decomposition and tie matrices on the exact orbits.
            self.isotypic_decomposition = compute_isotypic_decomposition(
                edge_index,
                num_nodes,
                method="automorphism",
            )
            partition = node_orbit_partition(
                edge_index,
                num_nodes,
                method="exact",
            )
        else:
            partition = node_orbit_partition(
                edge_index,
                num_nodes,
                method=self.orbit_method,
            )
        self.set_orbit_partition(partition, num_nodes=num_nodes)
        self._bound_edges = edge_index.detach().clone()

    def ensure_orbit_binding(
        self,
        num_nodes: int,
        *,
        edge_index: Tensor | None = None,
        hyperedge_index: Tensor | None = None,
    ) -> None:
        """Find the orbits on first use, and check later graphs against them.

        Parameters
        ----------
        num_nodes : int
            Number of nodes of the current graph.
        edge_index : Tensor or None, optional
            Edge index with shape ``(2, num_edges)``.
        hyperedge_index : Tensor or None, optional
            Pairs of node and hyperedge with shape ``(2, nnz)``, used when
            ``edge_index`` is missing.

        Raises
        ------
        ValueError
            If the number of nodes changed, or orbits found automatically do not fit the
            new graph.
        """
        pending = (self.auto_orbits or self.isotypic_symmetry) and (
            self.orbit_partition is None
        )
        if pending:
            self.bind_auto_orbits(
                num_nodes=num_nodes,
                edge_index=edge_index,
                hyperedge_index=hyperedge_index,
            )
            return
        if self._node_orbit is not None and self._node_orbit.numel() != num_nodes:
            msg = (
                "orbit partition was bound for "
                f"{self._node_orbit.numel()} nodes, got num_nodes={num_nodes}"
            )
            raise ValueError(msg)
        # Orbits found automatically belong to one graph, so check them when it changes.
        # A partition given by the caller is kept.
        if self._bound_edges is None and not self.isotypic_symmetry:
            return
        if edge_index is None:
            if hyperedge_index is None:
                return
            edge_index = hyperedge_two_section(hyperedge_index, num_nodes)
        bound = self._bound_edges
        if (
            bound is not None
            and bound.device == edge_index.device
            and torch.equal(bound, edge_index)
        ):
            return
        fresh = node_orbit_partition(edge_index, num_nodes, method=self.orbit_method)
        if fresh != self.orbit_partition:
            msg = (
                "the orbit partition found on another graph does not match the "
                "current topology; use a fresh model for a graph with other symmetries"
            )
            raise ValueError(msg)
        self._bound_edges = edge_index.detach().clone()

    def orbit_self_matrices(self) -> list[Tensor]:
        """Return the self matrix of each orbit.

        Returns
        -------
        list of Tensor
            Matrices with shape ``(latent_dim, latent_dim)``, in orbit order.

        Raises
        ------
        RuntimeError
            If no partition is set.
        """
        if self._orbit_selves is None:
            msg = "orbit self bank is not allocated"
            raise RuntimeError(msg)
        return [module.K for module in self._orbit_selves]

    def apply_tied_self(self, z: Tensor) -> Tensor:
        """Multiply each node state by the self matrix of its orbit.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``. Leading batch
            dimensions are allowed when no partition is set.

        Returns
        -------
        Tensor
            ``z @ K_self.T`` for each node, with the shape of ``z``.
        """
        if self._orbit_selves is None or self._node_orbit is None:
            return z @ self._self.K.T
        return apply_orbit_self(z, self.orbit_self_matrices(), self._node_orbit)

    def orbit_nbr_matrices(self) -> list[Tensor]:
        """Return the neighbor matrix of each orbit.

        Returns
        -------
        list of Tensor
            ``K_nbr``, or the hyperedge matrix, of each orbit.

        Raises
        ------
        RuntimeError
            If the operator has no separate neighbor matrix per orbit.
        """
        if self._orbit_nbrs is None:
            msg = "orbit neighbor bank is not allocated"
            raise RuntimeError(msg)
        return [module.K for module in self._orbit_nbrs]

    def apply_tied_neighbor(self, neighbor: Tensor) -> Tensor:
        """Multiply each node's neighbor average by the neighbor matrix of its orbit.

        Parameters
        ----------
        neighbor : Tensor
            Neighbor averages ``Â Z`` with shape ``(N, d)``.

        Returns
        -------
        Tensor
            Coupling term with shape ``(N, d)``.

        Raises
        ------
        RuntimeError
            If the operator has no neighbor matrix.
        """
        if self._orbit_nbrs is None or self._node_orbit is None:
            hedge = getattr(self, "_hedge", None)
            factor = getattr(self, "_nbr", hedge)
            if factor is None:
                msg = "no neighbor factor is allocated"
                raise RuntimeError(msg)
            return neighbor @ factor.K.T
        return apply_orbit_self(neighbor, self.orbit_nbr_matrices(), self._node_orbit)

    def neighbor_factor(self) -> Tensor:
        """Return the neighbor matrix of every node.

        Returns
        -------
        Tensor
            One matrix with shape ``(d, d)``, or one per node with shape ``(N, d, d)``.
        """
        if self._orbit_nbrs is None or self._node_orbit is None:
            return (getattr(self, "_nbr", None) or self._hedge).K
        return torch.stack(self.orbit_nbr_matrices())[self._node_orbit]

    def dense_tied_neighbor(self, adjacency: Tensor) -> Tensor:
        """Assemble the coupling term of the whole network.

        Parameters
        ----------
        adjacency : Tensor
            Normalized adjacency with shape ``(N, N)``. Row ``i`` holds the inputs of
            node ``i``.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.
        """
        factor = self.neighbor_factor()
        if factor.ndim == 2:
            return torch.kron(adjacency, factor.contiguous())
        size = adjacency.shape[0] * self.latent_dim
        blocks = torch.einsum("ij,iab->iajb", adjacency, factor)
        return blocks.reshape(size, size)

    def tied_self_blocks(self, num_nodes: int) -> Tensor | None:
        """Return the self matrix of every node, or ``None`` without orbits.

        Parameters
        ----------
        num_nodes : int
            Number of nodes.

        Returns
        -------
        Tensor or None
            Matrices with shape ``(num_nodes, latent_dim, latent_dim)``.
        """
        if self._orbit_selves is None or self._node_orbit is None:
            return None
        return assemble_orbit_self_blocks(
            self.orbit_self_matrices(),
            self._node_orbit,
            num_nodes,
        )

    def reset_orbit_selves(self) -> None:
        """Reinitialize the matrices of all orbits.

        Control matrices become zero, and neighbor matrices get the ``"identity"``
        start. The method ``reset_parameters`` of the operator calls this and then sets
        the neighbor matrices near zero.
        """
        if self._orbit_selves is None:
            self._self.reset_parameters()
            if self.control_dim > 0:
                self._self.reset_control_parameters()
            return
        for orbit_id, module in enumerate(self._orbit_selves):
            module.reset_parameters()
            if orbit_id == 0 and self.control_dim > 0:
                module.reset_control_parameters()
        if self._orbit_nbrs is not None:
            for module in self._orbit_nbrs:
                module.reset_parameters()

    def symmetry_config(self) -> dict[str, object] | None:
        """Return the symmetry settings that a checkpoint stores.

        Returns
        -------
        dict or None
            Options and the partition, or ``None`` without symmetry.
        """
        if (
            not self.auto_orbits
            and not self.isotypic_symmetry
            and self.orbit_partition is None
        ):
            return None
        partition = (
            [list(orbit) for orbit in self.orbit_partition]
            if self.orbit_partition is not None
            else None
        )
        config: dict[str, object] = {
            "auto_orbits": self.auto_orbits and not self.isotypic_symmetry,
            "orbit_partition": partition,
            "method": self.orbit_method,
        }
        if self.isotypic_symmetry:
            config["symmetry"] = "isotypic"
            if self.isotypic_decomposition is not None:
                config["isotypic_dimensions"] = list(
                    self.isotypic_decomposition.dimensions
                )
                config["group_order"] = self.isotypic_decomposition.group_order
        else:
            # Checkpoints written before this label existed do not have it.
            config["symmetry"] = "orbit"
        return config
