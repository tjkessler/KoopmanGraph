"""The continuous-time operator for networks with several kinds of edges or nodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.data import (
    latent_type_slices_from_dims,
    node_type_offsets,
    stacked_latent_numel,
    validate_latent_dims,
)
from koopman_graph.graph_utils import (
    RELATION_NORMALIZATION_MODES,
    RelationNormalization,
    dense_relation_normalized_adjacency,
)
from koopman_graph.operators._cache import BoundedCache, ParameterStamp, is_same_content
from koopman_graph.operators.continuous import ContinuousKoopmanOperator
from koopman_graph.operators.continuous_propagation import (
    advance_controlled_network,
)
from koopman_graph.operators.contract import (
    InitMode,
    Parameterization,
    StabilityCertificate,
    cache_is_differentiable,
    coupling_noise,
)
from koopman_graph.operators.control import (
    ControlMode,
    all_or_nothing,
    effective_bilinear_matrix,
    per_node_effective_bilinear_matrices,
)
from koopman_graph.operators.graph_types import GraphSparsity
from koopman_graph.operators.heterogeneous import (
    RELATION_TYING_MODES,
    RelationTying,
    _basis_factor_key,
    _normalize_edge_types,
    _normalize_node_types,
    _validate_relation_tying,
    relation_factor_key,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_generator_spectrum

__all__ = [
    "ContinuousHeteroGraphKoopmanOperator",
    "RELATION_TYING_MODES",
    "RelationTying",
    "relation_factor_key",
]

EdgeTypeTriple = tuple[str, str, str]


class ContinuousHeteroGraphKoopmanOperator(nn.Module):
    """One generator for each node's own state and one for each kind of edge.

    The stacked node states follow ``dz/dt = L_eff z`` with
    ``L_eff = I ⊗ L_self + sum_r Â_r ⊗ L_r``, and a step of length ``Δt`` is
    ``expm(L_eff Δt)``. ``Â_r`` is the normalized adjacency of relation ``r``.

    This is the continuous-time version of
    :class:`~koopman_graph.operators.HeteroGraphKoopmanOperator`, whose description
    covers normalization, node types, latent widths, and shared relation matrices. Use
    it for irregular sampling, or when you want growth rates per unit of time. Select it
    with ``koopman="hetero_graph"`` and ``dynamics_mode="continuous"``.

    Each step needs the exponential of an ``N·d × N·d`` matrix, so the cost grows
    quickly with the number of nodes. ``sparsity="block_diagonal"`` avoids it by
    ignoring the relations.

    Parameterizations limit each generator, not the network, and ``"stable"`` and
    ``"auxiliary_spectral"`` are not available. Check the network with :meth:`spectrum`.
    Control is available for a single node type only.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    latent_dims : dict of str to int or None
        Latent width of each node type, or ``None`` if all are ``latent_dim``.
    is_rectangular : bool
        Whether latent widths differ between node types.
    num_relations : int
        Number of relations.
    node_types : tuple of str
        Names of the node types, in the order in which nodes are numbered.
    is_typed : bool
        Whether there is more than one node type.
    edge_types : tuple of tuple of str
        Relations as ``(src, rel, dst)``.
    relation_tying : {"independent", "basis"}
        Whether each relation has its own generator or shares a basis.
    basis_size : int or None
        Number of shared generators, or ``None`` without a basis.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the dynamics.
    parameterization : Parameterization
        Parameterization of each generator.
    normalization : {"rgcn_in_degree", "random_walk"}
        How the adjacency of each relation is normalized.
    sparsity : {"dense", "block_diagonal", "distributed"}
        How steps are computed.
    max_real_eigenvalue : float
        Largest decay rate of a single generator.
    """

    def __init__(
        self,
        latent_dim: int,
        num_relations: int,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_real_eigenvalue: float = 1.0,
        sparsity: GraphSparsity = "dense",
        normalization: RelationNormalization = "rgcn_in_degree",
        control_dim: int = 0,
        control_mode: ControlMode = "additive",
        bilinear_rank: int | None = None,
        node_types: Sequence[str] | None = None,
        edge_types: Sequence[Sequence[str]] | None = None,
        relation_tying: RelationTying = "independent",
        basis_size: int | None = None,
        latent_dims: Mapping[str, int] | None = None,
    ) -> None:
        """Create the self, relation, and control matrices.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        num_relations : int
            Number of relations, at least one.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How the self generators start. Relation generators start near zero, except
            with ``"dissipative"``.
        init_scale : float, optional
            Noise scale of the initialization.
        parameterization : Parameterization, optional
            Parameterization of each generator, described in
            :class:`~koopman_graph.ContinuousKoopmanOperator`. ``"stable"`` and
            ``"auxiliary_spectral"`` are not available. Default is ``"dense"``.
        max_real_eigenvalue : float, optional
            Largest decay rate of a single generator, per unit of time. ``"dense"`` and
            ``"dissipative"`` ignore it. Default is ``1.0``.
        sparsity : {"dense", "block_diagonal", "distributed"}, optional
            ``"dense"`` (default) uses the full matrix exponential. ``"block_diagonal"``
            uses the self generators only, so neighbors have no effect.
            ``"distributed"`` behaves like ``"dense"``.
        normalization : {"rgcn_in_degree", "random_walk"}, optional
            How the adjacency of each relation is normalized. Default is
            ``"rgcn_in_degree"``.
        control_dim : int, optional
            Number of control inputs. Default is ``0``. Needs a single node type.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the dynamics. Default is ``"additive"``.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        node_types : sequence of str or None, optional
            Names of the node types. Default is one type named ``"node"``.
        edge_types : sequence of sequence of str or None, optional
            Relations as ``(src, rel, dst)``, one per relation. Required with several
            node types.
        relation_tying : {"independent", "basis"}, optional
            Whether each relation has its own generator (``"independent"``, the default)
            or shares a basis (``"basis"``).
        basis_size : int or None, optional
            Number of shared generators, from 1 to ``num_relations``. Required for
            ``"basis"``.
        latent_dims : mapping of str to int or None, optional
            Latent width of each node type. Default is ``latent_dim`` for all. Widths
            that differ from it need ``relation_tying="independent"``,
            ``parameterization="dense"``, and ``sparsity="dense"``.

        Raises
        ------
        ValueError
            If an option is unknown or options cannot be combined.
        """
        super().__init__()
        if parameterization == "stable":
            msg = (
                "parameterization='stable' is available for per-node and graph "
                "operators only; ContinuousHeteroGraphKoopmanOperator has no "
                "joint certificate"
            )
            raise ValueError(msg)
        if latent_dim < 1:
            msg = f"latent_dim must be positive, got {latent_dim}"
            raise ValueError(msg)
        if num_relations < 1:
            msg = f"num_relations must be positive, got {num_relations}"
            raise ValueError(msg)
        if control_dim < 0:
            msg = f"control_dim must be non-negative, got {control_dim}"
            raise ValueError(msg)
        if sparsity not in {"dense", "block_diagonal", "distributed"}:
            msg = (
                "ContinuousHeteroGraphKoopmanOperator sparsity must be "
                f"'dense', 'block_diagonal', or 'distributed', got "
                f"{sparsity!r}"
            )
            raise ValueError(msg)
        if normalization not in RELATION_NORMALIZATION_MODES:
            msg = (
                "normalization must be one of "
                f"{sorted(RELATION_NORMALIZATION_MODES)}, got {normalization!r}"
            )
            raise ValueError(msg)
        if parameterization == "auxiliary_spectral":
            msg = (
                "parameterization='auxiliary_spectral' is not supported for "
                "ContinuousHeteroGraphKoopmanOperator (state-dependent + "
                "topology)"
            )
            raise ValueError(msg)

        resolved_tying, resolved_basis_size = _validate_relation_tying(
            relation_tying,
            basis_size,
            num_relations=num_relations,
        )
        resolved_node_types = _normalize_node_types(node_types)
        resolved_edge_types = _normalize_edge_types(
            edge_types,
            num_relations=num_relations,
            node_types=resolved_node_types,
        )
        is_typed = len(resolved_node_types) > 1
        if is_typed and control_dim > 0:
            msg = (
                "control is unsupported for typed "
                "ContinuousHeteroGraphKoopmanOperator "
                f"(node_types={resolved_node_types!r}); set control_dim=0"
            )
            raise ValueError(msg)

        resolved_latent_dims = validate_latent_dims(
            resolved_node_types,
            latent_dims,
            shared_latent_dim=latent_dim,
        )
        is_rectangular = False
        if resolved_latent_dims is not None:
            if not is_typed:
                sole = resolved_latent_dims[resolved_node_types[0]]
                if sole != latent_dim:
                    msg = (
                        "multiplex latent_dims must equal latent_dim "
                        f"({latent_dim}); got {resolved_latent_dims!r}"
                    )
                    raise ValueError(msg)
            else:
                is_rectangular = any(
                    width != latent_dim for width in resolved_latent_dims.values()
                )
        if is_rectangular:
            if resolved_tying != "independent":
                msg = (
                    "rectangular ContinuousHeteroGraphKoopmanOperator requires "
                    "relation_tying='independent'"
                )
                raise ValueError(msg)
            if parameterization != "dense":
                msg = (
                    "rectangular ContinuousHeteroGraphKoopmanOperator requires "
                    "parameterization='dense'"
                )
                raise ValueError(msg)
            if sparsity != "dense":
                msg = (
                    "rectangular ContinuousHeteroGraphKoopmanOperator requires "
                    "sparsity='dense'"
                )
                raise ValueError(msg)
            if control_dim > 0:
                msg = (
                    "control is unsupported for rectangular "
                    "ContinuousHeteroGraphKoopmanOperator; set control_dim=0"
                )
                raise ValueError(msg)

        if is_rectangular and normalization == "random_walk":
            # As for the discrete operator: relations between types would vanish.
            msg = (
                "normalization='random_walk' does not support different latent_dims "
                "per node type; use 'rgcn_in_degree'"
            )
            raise ValueError(msg)
        self.latent_dim = latent_dim
        self.latent_dims = resolved_latent_dims
        self.is_rectangular = is_rectangular
        self.num_relations = num_relations
        self.node_types = resolved_node_types
        self.is_typed = is_typed
        self.edge_types = resolved_edge_types
        self.relation_tying: RelationTying = resolved_tying
        self.basis_size = resolved_basis_size
        self.init_mode = init_mode
        self.init_scale = init_scale
        self.parameterization = parameterization
        self.max_real_eigenvalue = max_real_eigenvalue
        self.sparsity = sparsity
        self.normalization: RelationNormalization = normalization
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank

        def _build_self_factor(width: int) -> ContinuousKoopmanOperator:
            """Create a self generator.

            Parameters
            ----------
            width : int
                Width of the latent state.

            Returns
            -------
            ContinuousKoopmanOperator
                Self generator of one node type.
            """
            return ContinuousKoopmanOperator(
                width,
                init_mode=init_mode,
                init_scale=init_scale,
                parameterization=parameterization,
                max_real_eigenvalue=max_real_eigenvalue,
                control_dim=control_dim,
                control_mode=control_mode,
                bilinear_rank=bilinear_rank,
            )

        def _build_relation_factor() -> ContinuousKoopmanOperator:
            """Create a relation generator, or a shared generator of a basis.

            Returns
            -------
            ContinuousKoopmanOperator
                Generator without control.
            """
            return ContinuousKoopmanOperator(
                latent_dim,
                init_mode="identity",
                init_scale=init_scale,
                parameterization=parameterization,
                max_real_eigenvalue=max_real_eigenvalue,
                control_dim=0,
            )

        # A single type keeps the name ``_self``, as in the discrete operator, so that
        # checkpoints have the same keys.
        if is_typed:
            self._selves = nn.ModuleDict(
                {
                    name: _build_self_factor(
                        resolved_latent_dims[name]
                        if is_rectangular and resolved_latent_dims is not None
                        else latent_dim
                    )
                    for name in resolved_node_types
                }
            )
        else:
            self._self = _build_self_factor(latent_dim)

        if is_rectangular:
            assert resolved_latent_dims is not None
            # L_r has shape (d_src, d_dst). The assembled generator uses Â ⊗ L_r.T.
            self._rel_rect = nn.ParameterDict()
            for edge_type in resolved_edge_types:
                src, _rel, dst = edge_type
                d_src = resolved_latent_dims[src]
                d_dst = resolved_latent_dims[dst]
                key = relation_factor_key(edge_type)
                self._rel_rect[key] = nn.Parameter(torch.zeros(d_src, d_dst))
        elif resolved_tying == "independent":
            self._rel = nn.ModuleDict(
                {
                    relation_factor_key(edge_type): _build_relation_factor()
                    for edge_type in resolved_edge_types
                }
            )
        else:
            assert resolved_basis_size is not None
            self._basis = nn.ModuleDict(
                {
                    _basis_factor_key(basis_idx): _build_relation_factor()
                    for basis_idx in range(resolved_basis_size)
                }
            )
            coeffs = torch.zeros(num_relations, resolved_basis_size)
            eye = torch.eye(num_relations, resolved_basis_size)
            coeffs.copy_(eye)
            self._rel_coeff = nn.Parameter(coeffs)
        self._reset_relation_parameters()

        # Reuse the assembled generator and its exponential within one loss evaluation.
        # Not used with several node types.
        self._cache_stamp: ParameterStamp | None = None
        self._leff_cache = BoundedCache()
        self._phi_cache = BoundedCache()

    # -- type / relation module lookups -------------------------------------

    def self_operator_for(self, node_type: str) -> ContinuousKoopmanOperator:
        """Return the self operator of a node type.

        Parameters
        ----------
        node_type : str
            Name from ``node_types``.

        Returns
        -------
        ContinuousKoopmanOperator
            Operator that holds ``L_self`` of this type.

        Raises
        ------
        KeyError
            If ``node_type`` is not in ``node_types``.
        """
        if node_type not in self.node_types:
            msg = (
                f"unknown node type {node_type!r}; "
                f"valid types are {list(self.node_types)!r}"
            )
            raise KeyError(msg)
        if self.is_typed:
            module = self._selves[node_type]
            assert isinstance(module, ContinuousKoopmanOperator)
            return module
        return self._self

    def _self_modules(self) -> tuple[ContinuousKoopmanOperator, ...]:
        """Return the self operators in the order of ``node_types``.

        Returns
        -------
        tuple of ContinuousKoopmanOperator
            One operator per node type.
        """
        return tuple(self.self_operator_for(name) for name in self.node_types)

    def l_self_for(self, node_type: str) -> Tensor:
        """Return the self generator of a node type.

        Parameters
        ----------
        node_type : str
            Name from ``node_types``.

        Returns
        -------
        Tensor
            Matrix with shape ``(d, d)``, where ``d`` is the latent width of the type.

        Raises
        ------
        KeyError
            If ``node_type`` is not in ``node_types``.
        """
        return self.self_operator_for(node_type).L

    def typed_l_self_blocks(self, num_nodes_dict: Mapping[str, int]) -> Tensor:
        """Return the self generator of every node.

        Parameters
        ----------
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        Tensor
            Matrices with shape ``(N, latent_dim, latent_dim)`` in the common node
            numbering, as :meth:`effective_generator` accepts them.

        Raises
        ------
        ValueError
            If latent widths differ, or ``num_nodes_dict`` does not list every type.
        """
        if self.is_rectangular:
            msg = (
                "typed_l_self_blocks is undefined for rectangular "
                "ContinuousHeteroGraphKoopmanOperator; use "
                "effective_generator / pack_typed_latents with latent_dims"
            )
            raise ValueError(msg)
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        blocks = [
            self.l_self_for(name).expand(counts[name], self.latent_dim, self.latent_dim)
            for name in self.node_types
        ]
        return torch.cat(blocks, dim=0)

    def d_for(self, node_type: str) -> int:
        """Return the latent width of a node type.

        Parameters
        ----------
        node_type : str
            Name from ``node_types``.

        Returns
        -------
        int
            Width of the latent state.

        Raises
        ------
        KeyError
            If ``node_type`` is not in ``node_types``.
        """
        if node_type not in self.node_types:
            msg = (
                f"unknown node type {node_type!r}; "
                f"valid types are {list(self.node_types)!r}"
            )
            raise KeyError(msg)
        if self.latent_dims is not None:
            return int(self.latent_dims[node_type])
        return int(self.latent_dim)

    def pack_typed_latents(
        self,
        z_by_type: Mapping[str, Tensor],
        num_nodes_dict: Mapping[str, int],
    ) -> Tensor:
        """Stack the latent states of all node types into one vector.

        Parameters
        ----------
        z_by_type : mapping of str to Tensor
            Latent states of each type, with shape ``(N_type, d_type)``.
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        Tensor
            Vector whose length is the sum of ``N_type * d_type``.

        Raises
        ------
        ValueError
            If a type is missing or a shape is wrong.
        """
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        if set(z_by_type) != set(self.node_types):
            msg = (
                "z_by_type keys must match node_types "
                f"{list(self.node_types)!r}; got {sorted(z_by_type)!r}"
            )
            raise ValueError(msg)
        blocks: list[Tensor] = []
        for name in self.node_types:
            width = self.d_for(name)
            expected = (counts[name], width)
            block = z_by_type[name]
            if tuple(block.shape) != expected:
                msg = (
                    f"z_by_type[{name!r}] must have shape {expected}, "
                    f"got {tuple(block.shape)}"
                )
                raise ValueError(msg)
            blocks.append(block.reshape(-1))
        return torch.cat(blocks, dim=0)

    def unpack_typed_latents(
        self,
        z_flat: Tensor,
        num_nodes_dict: Mapping[str, int],
    ) -> dict[str, Tensor]:
        """Split a vector into the latent states of each node type.

        Parameters
        ----------
        z_flat : Tensor
            Vector from :meth:`pack_typed_latents`.
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        dict of str to Tensor
            Latent states of each type, with shape ``(N_type, d_type)``.

        Raises
        ------
        ValueError
            If the length does not fit the node counts.
        """
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        if self.is_rectangular:
            assert self.latent_dims is not None
            expected = stacked_latent_numel(
                self.node_types,
                counts,
                self.latent_dims,
            )
            slices = latent_type_slices_from_dims(
                self.node_types,
                counts,
                self.latent_dims,
            )
        else:
            expected = sum(counts.values()) * self.latent_dim
            slices = {
                name: slice(
                    sum(counts[n] for n in self.node_types[:idx]) * self.latent_dim,
                    sum(counts[n] for n in self.node_types[: idx + 1])
                    * self.latent_dim,
                )
                for idx, name in enumerate(self.node_types)
            }
        if z_flat.ndim != 1 or int(z_flat.numel()) != expected:
            msg = f"z_flat must have shape ({expected},), got {tuple(z_flat.shape)}"
            raise ValueError(msg)
        return {
            name: z_flat[slices[name]].reshape(counts[name], self.d_for(name))
            for name in self.node_types
        }

    def _validate_num_nodes_dict(
        self,
        num_nodes_dict: Mapping[str, int],
        *,
        num_nodes: int | None = None,
    ) -> dict[str, int]:
        """Check the number of nodes of each type.

        Parameters
        ----------
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.
        num_nodes : int or None, optional
            Total to compare with, if known.

        Returns
        -------
        dict of str to int
            Number of nodes by type.

        Raises
        ------
        ValueError
            If a type is missing or unknown, a number is not positive, or the sum is not
            ``num_nodes``.
        """
        if set(num_nodes_dict) != set(self.node_types):
            msg = (
                "num_nodes_dict keys must match operator node_types "
                f"{list(self.node_types)!r}; got {sorted(num_nodes_dict)!r}"
            )
            raise ValueError(msg)
        counts: dict[str, int] = {}
        for name in self.node_types:
            count = int(num_nodes_dict[name])
            if count < 1:
                msg = f"num_nodes_dict[{name!r}] must be positive, got {count}"
                raise ValueError(msg)
            counts[name] = count
        total = sum(counts.values())
        if num_nodes is not None and total != num_nodes:
            msg = (
                f"num_nodes_dict sums to {total} but the stacked latent block "
                f"has {num_nodes} rows"
            )
            raise ValueError(msg)
        return counts

    def _require_num_nodes_dict(
        self,
        num_nodes_dict: Mapping[str, int] | None,
        *,
        num_nodes: int | None = None,
        caller: str,
    ) -> dict[str, int] | None:
        """Check ``num_nodes_dict`` when there are several node types.

        Parameters
        ----------
        num_nodes_dict : mapping of str to int or None
            Number of nodes of each type.
        num_nodes : int or None, optional
            Total to compare with, if known.
        caller : str
            Method name for the error message.

        Returns
        -------
        dict of str to int or None
            Number of nodes by type, or ``None`` with a single node type.

        Raises
        ------
        ValueError
            If ``num_nodes_dict`` is missing with several node types, or is
            inconsistent.
        """
        if not self.is_typed:
            if num_nodes_dict is None:
                return None
            return self._validate_num_nodes_dict(num_nodes_dict, num_nodes=num_nodes)
        if num_nodes_dict is None:
            msg = (
                f"{caller} requires num_nodes_dict for typed "
                "ContinuousHeteroGraphKoopmanOperator (node_types="
                f"{list(self.node_types)!r}) so per-type L_self blocks can be "
                "sliced from the stacked latent block"
            )
            raise ValueError(msg)
        return self._validate_num_nodes_dict(num_nodes_dict, num_nodes=num_nodes)

    def _relation_modules(self) -> tuple[ContinuousKoopmanOperator, ...]:
        """Return the operators of all relations, in the order of ``edge_types``.

        Returns
        -------
        tuple of ContinuousKoopmanOperator
            One operator per relation.

        Raises
        ------
        ValueError
            If relations share a basis or latent widths differ.
        """
        if self.is_rectangular:
            msg = (
                "_relation_modules is undefined for rectangular operators; "
                "use relation_matrix() / _rel_rect"
            )
            raise ValueError(msg)
        if self.relation_tying != "independent":
            msg = (
                "_relation_modules is only defined for "
                "relation_tying='independent'; use _basis_modules() / "
                "relation_matrix() when relation_tying='basis'"
            )
            raise ValueError(msg)
        return tuple(
            self._rel[relation_factor_key(edge_type)] for edge_type in self.edge_types
        )

    def _basis_modules(self) -> tuple[ContinuousKoopmanOperator, ...]:
        """Return the shared generators ``V_b``.

        Returns
        -------
        tuple of ContinuousKoopmanOperator
            ``basis_size`` operators.

        Raises
        ------
        ValueError
            If relations do not share a basis.
        """
        if self.relation_tying != "basis":
            msg = (
                "_basis_modules is only defined for relation_tying='basis'; "
                f"got {self.relation_tying!r}"
            )
            raise ValueError(msg)
        assert self.basis_size is not None
        return tuple(
            self._basis[_basis_factor_key(basis_idx)]
            for basis_idx in range(self.basis_size)
        )

    def _assembled_relation_matrix(self, relation_index: int) -> Tensor:
        """Return ``L_r``, combined from the basis if there is one.

        Parameters
        ----------
        relation_index : int
            Index from ``0`` to ``num_relations - 1``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``, or ``(d_src, d_dst)`` when
            latent widths differ.

        Raises
        ------
        IndexError
            If ``relation_index`` is out of range.
        """
        if not 0 <= relation_index < self.num_relations:
            msg = (
                f"relation_index must be in [0, {self.num_relations}), "
                f"got {relation_index}"
            )
            raise IndexError(msg)
        if self.is_rectangular:
            key = relation_factor_key(self.edge_types[relation_index])
            return self._rel_rect[key]
        if self.relation_tying == "independent":
            return self._relation_modules()[relation_index].L
        assert self.basis_size is not None
        assembled = self._rel_coeff.new_zeros(self.latent_dim, self.latent_dim)
        for basis_idx, module in enumerate(self._basis_modules()):
            weight = self._rel_coeff[relation_index, basis_idx]
            assembled = assembled + weight * module.L
        return assembled

    # -- parameter initialization / reset -----------------------------------

    def _reset_factor_parameters(
        self,
        module: ContinuousKoopmanOperator,
        *,
        allow_noise: bool,
    ) -> None:
        """Set a relation generator to its starting value.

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

    def _reset_relation_parameters(self) -> None:
        """Set all relation generators to their starting values near zero."""
        if self.is_rectangular:
            with torch.no_grad():
                for parameter in self._rel_rect.values():
                    parameter.zero_()
                    if self.init_mode in {"identity_noise", "xavier"}:
                        parameter.add_(coupling_noise(parameter, self.init_scale))
            return
        if self.relation_tying == "independent":
            for module in self._relation_modules():
                self._reset_factor_parameters(module, allow_noise=True)
            return
        assert self.basis_size is not None
        for module in self._basis_modules():
            self._reset_factor_parameters(module, allow_noise=True)
        with torch.no_grad():
            self._rel_coeff.zero_()
            eye = torch.eye(
                self.num_relations,
                self.basis_size,
                dtype=self._rel_coeff.dtype,
                device=self._rel_coeff.device,
            )
            self._rel_coeff.copy_(eye)

    def reset_parameters(self) -> None:
        """Reinitialize all generators and the control matrices."""
        for module in self._self_modules():
            module.reset_parameters()
        if self.control_dim > 0 and not self.is_typed:
            self._self.reset_control_parameters()
        if not self.is_rectangular:
            if self.relation_tying == "independent":
                for module in self._relation_modules():
                    module.reset_parameters()
            else:
                for module in self._basis_modules():
                    module.reset_parameters()
        self._reset_relation_parameters()

    # -- cache management -----------------------------------------------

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

    def _relation_banks_equal(
        self,
        indices_a: Sequence[Tensor],
        weights_a: Sequence[Tensor | None],
        indices_b: Sequence[Tensor],
        weights_b: Sequence[Tensor | None],
    ) -> bool:
        """Return whether two sets of relations have the same edges and weights.

        Parameters
        ----------
        indices_a, indices_b : sequence of Tensor
            One edge index per relation.
        weights_a, weights_b : sequence of Tensor or None
            Edge weights of each relation.

        Returns
        -------
        bool
            ``True`` when all relations agree in edges and weights.
        """
        if len(indices_a) != len(indices_b):
            return False
        for index_a, index_b in zip(indices_a, indices_b, strict=True):
            if not torch.equal(index_a, index_b):
                return False
        for weight_a, weight_b in zip(weights_a, weights_b, strict=True):
            if (weight_a is None) != (weight_b is None):
                return False
            if weight_a is not None:
                assert weight_b is not None
                if not is_same_content(weight_a, weight_b):
                    return False
        return True

    def _lookup_cached_generator(
        self,
        indices: Sequence[Tensor],
        weights: Sequence[Tensor | None],
        num_nodes: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor | None:
        """Return the stored generator of a graph, if there is one.

        Parameters
        ----------
        indices : sequence of Tensor
            One edge index per relation.
        weights : sequence of Tensor or None
            Edge weights of each relation.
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
            cached_indices,
            cached_weights,
            cached_nodes,
            cached_dtype,
            cached_device,
            cached_generator,
        ) in self._leff_cache:
            if (
                cached_nodes == num_nodes
                and cached_dtype == dtype
                and cached_device == device
                and self._relation_banks_equal(
                    indices, weights, cached_indices, cached_weights
                )
                and cache_is_differentiable(cached_generator)
            ):
                return cached_generator
        return None

    def _lookup_cached_transition(
        self,
        indices: Sequence[Tensor],
        weights: Sequence[Tensor | None],
        delta_value: float,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor | None:
        """Return the stored step matrix of a graph and interval, if there is one.

        Parameters
        ----------
        indices : sequence of Tensor
            One edge index per relation.
        weights : sequence of Tensor or None
            Edge weights of each relation.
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
            cached_indices,
            cached_weights,
            cached_delta,
            cached_dtype,
            cached_device,
            cached_phi,
        ) in self._phi_cache:
            if (
                cached_delta == delta_value
                and cached_dtype == dtype
                and cached_device == device
                and self._relation_banks_equal(
                    indices, weights, cached_indices, cached_weights
                )
                and cache_is_differentiable(cached_phi)
            ):
                return cached_phi
        return None

    # -- assembled matrices / properties -------------------------------------

    @property
    def L_self(self) -> Tensor:
        """Self generator of a network with a single node type.

        Returns
        -------
        Tensor
            Current ``L_self`` with shape ``(latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If there are several node types. Use :meth:`l_self_for` for one type or
            :meth:`typed_l_self_blocks` for all nodes.
        """
        if self.is_typed:
            msg = (
                "L_self is undefined for typed "
                "ContinuousHeteroGraphKoopmanOperator "
                f"(node_types={list(self.node_types)!r}); use "
                "l_self_for(node_type) or typed_l_self_blocks(num_nodes_dict)"
            )
            raise ValueError(msg)
        return self._self.L

    @property
    def L_relations(self) -> tuple[Tensor, ...]:
        """Generators of all relations, in the order of ``edge_types``.

        Returns
        -------
        tuple of Tensor
            Matrices with shape ``(latent_dim, latent_dim)``, or ``(d_src, d_dst)`` when
            latent widths differ.
        """
        return tuple(
            self._assembled_relation_matrix(relation_idx)
            for relation_idx in range(self.num_relations)
        )

    def relation_matrix(self, relation_index: int) -> Tensor:
        """Return the generator ``L_r`` of one relation.

        Parameters
        ----------
        relation_index : int
            Index from ``0`` to ``num_relations - 1``.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``, or ``(d_src, d_dst)`` when
            latent widths differ.

        Raises
        ------
        IndexError
            If ``relation_index`` is out of range.
        """
        return self._assembled_relation_matrix(relation_index)

    @property
    def matrix(self) -> Tensor:
        """Self generator ``L_self``, not the generator of the network.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``. For the network use
            :meth:`effective_generator`.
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

    @all_or_nothing
    def set_dense_matrices(
        self,
        l_self: Tensor | Mapping[str, Tensor],
        l_relations: Sequence[Tensor],
        *,
        control_matrix: Tensor | None = None,
        bilinear_matrices: Tensor | None = None,
    ) -> None:
        """Overwrite the self, relation, and control matrices.

        Needs ``parameterization="dense"``.

        Parameters
        ----------
        l_self : Tensor or mapping of str to Tensor
            New ``L_self``. With several node types, a mapping from type to matrix.
        l_relations : sequence of Tensor
            New generators ``L_r``, one per relation, with shape
            ``(latent_dim, latent_dim)`` or ``(d_src, d_dst)`` when latent widths
            differ.
        control_matrix : Tensor or None, optional
            New ``B`` with shape ``(control_dim, latent_dim)``. Required when
            ``control_dim > 0``.
        bilinear_matrices : Tensor or None, optional
            New ``N`` with shape ``(control_dim, latent_dim, latent_dim)``. Required
            when ``control_mode="bilinear"`` with full matrices.

        Raises
        ------
        ValueError
            If relations share a basis (use :meth:`set_basis_factors`), the number of
            relations is wrong, a shape is wrong, or ``l_self`` does not fit the node
            types.
        """
        if self.relation_tying == "basis":
            msg = (
                "set_dense_matrices is unsupported when "
                "relation_tying='basis'; use set_basis_factors(...) for "
                "V_b / a_{r,b}, and self_operator_for(...).set_dense_matrix(...) "
                "for L_self"
            )
            raise ValueError(msg)
        if len(l_relations) != self.num_relations:
            msg = (
                f"Expected {self.num_relations} relation generators, "
                f"got {len(l_relations)}"
            )
            raise ValueError(msg)
        if self.is_typed:
            if not isinstance(l_self, Mapping):
                msg = (
                    "typed ContinuousHeteroGraphKoopmanOperator."
                    "set_dense_matrices requires a mapping node_type -> "
                    f"L_self^tau for node_types {list(self.node_types)!r}"
                )
                raise ValueError(msg)
            if set(l_self) != set(self.node_types):
                msg = (
                    "l_self keys must match node_types "
                    f"{list(self.node_types)!r}; got {sorted(l_self)!r}"
                )
                raise ValueError(msg)
            for name in self.node_types:
                self.self_operator_for(name).set_dense_matrix(
                    l_self[name],
                    control_matrix=None,
                )
        else:
            if isinstance(l_self, Mapping):
                msg = (
                    "multiplex ContinuousHeteroGraphKoopmanOperator."
                    "set_dense_matrices requires a single dense L_self "
                    "tensor, not a mapping"
                )
                raise ValueError(msg)
            self._self.set_dense_matrix(
                l_self,
                control_matrix=control_matrix,
                bilinear_matrices=bilinear_matrices,
            )
        if self.is_rectangular:
            assert self.latent_dims is not None
            for relation_idx, l_rel in enumerate(l_relations):
                src, _rel, dst = self.edge_types[relation_idx]
                expected = (
                    self.latent_dims[src],
                    self.latent_dims[dst],
                )
                if tuple(l_rel.shape) != expected:
                    msg = (
                        f"l_relations[{relation_idx}] must have shape "
                        f"{expected} for edge {self.edge_types[relation_idx]!r} "
                        f"(Appendix B d_src×d_dst), got {tuple(l_rel.shape)}"
                    )
                    raise ValueError(msg)
                key = relation_factor_key(self.edge_types[relation_idx])
                with torch.no_grad():
                    self._rel_rect[key].copy_(l_rel)
            return
        for module, l_rel in zip(self._relation_modules(), l_relations, strict=True):
            module.set_dense_matrix(l_rel, control_matrix=None)

    @all_or_nothing
    def set_basis_factors(
        self,
        basis_matrices: Sequence[Tensor],
        coefficients: Tensor,
    ) -> None:
        """Overwrite the shared generators and coefficients of a basis.

        Needs ``relation_tying="basis"``.

        Parameters
        ----------
        basis_matrices : sequence of Tensor
            New generators ``V_b``, ``basis_size`` of them, with shape
            ``(latent_dim, latent_dim)``.
        coefficients : Tensor
            New coefficients ``a_rb`` with shape ``(num_relations, basis_size)``.

        Raises
        ------
        ValueError
            If relations do not share a basis or a shape is wrong.
        """
        if self.relation_tying != "basis":
            msg = (
                "set_basis_factors requires relation_tying='basis'; "
                f"got {self.relation_tying!r}"
            )
            raise ValueError(msg)
        assert self.basis_size is not None
        if len(basis_matrices) != self.basis_size:
            msg = (
                f"Expected {self.basis_size} basis matrices, got {len(basis_matrices)}"
            )
            raise ValueError(msg)
        if coefficients.shape != (self.num_relations, self.basis_size):
            msg = (
                "coefficients must have shape "
                f"({self.num_relations}, {self.basis_size}), "
                f"got {tuple(coefficients.shape)}"
            )
            raise ValueError(msg)
        for module, basis_matrix in zip(
            self._basis_modules(), basis_matrices, strict=True
        ):
            module.set_dense_matrix(basis_matrix, control_matrix=None)
        with torch.no_grad():
            self._rel_coeff.copy_(coefficients.to(dtype=self._rel_coeff.dtype))

    def bound_metric(self) -> Tensor:
        """Return the largest bound among the self and relation generators.

        With a basis, the shared generators ``V_b`` are used instead of ``L_r``. The
        network can be unstable even when this is negative. Use :meth:`spectrum` for the
        network.

        Returns
        -------
        Tensor
            Scalar.
        """
        if self.is_rectangular:
            metric = self._self_modules()[0].bound_metric()
            for module in self._self_modules()[1:]:
                metric = torch.maximum(metric, module.bound_metric())
            for parameter in self._rel_rect.values():
                rel_norm = _linalg.spectral_norm(parameter)
                metric = torch.maximum(metric, rel_norm)
            return metric
        if self.relation_tying == "independent":
            modules = (*self._self_modules(), *self._relation_modules())
        else:
            modules = (*self._self_modules(), *self._basis_modules())
        metric = modules[0].bound_metric()
        for module in modules[1:]:
            metric = torch.maximum(metric, module.bound_metric())
        return metric

    def stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin of the first self generator, if it is guaranteed.

        It says nothing about the network; use :meth:`spectrum` for that.

        Returns
        -------
        StabilityCertificate or None
            Certificate for the first entry of ``node_types``, or ``None``.
        """
        return self._self_modules()[0].stability_certificate()

    # -- relations and assembly ----------------------------------------------

    def _resolve_relation_banks(
        self,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None] | None,
    ) -> tuple[list[Tensor], list[Tensor | None]]:
        """Check the number of relations and fill in missing weights.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.

        Returns
        -------
        tuple of (list of Tensor, list of Tensor or None)
            Edge indices and edge weights, one entry per relation.

        Raises
        ------
        ValueError
            If the number of entries is not ``num_relations``.
        """
        if len(edge_indices) != self.num_relations:
            msg = (
                f"Expected {self.num_relations} relation edge banks, "
                f"got {len(edge_indices)}"
            )
            raise ValueError(msg)
        indices = list(edge_indices)
        if edge_weights is None:
            weights: list[Tensor | None] = [None] * self.num_relations
        else:
            if len(edge_weights) != self.num_relations:
                msg = (
                    f"Expected {self.num_relations} relation weight banks, "
                    f"got {len(edge_weights)}"
                )
                raise ValueError(msg)
            weights = list(edge_weights)
        return indices, weights

    def _relation_coupling_generator(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """Assemble ``Σ_r Â_r ⊗ L_r``.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation.
        num_nodes : int
            Number of nodes ``N``.
        edge_weights : sequence of Tensor or None
            Edge weights of each relation.
        dtype : torch.dtype
            Type of the result.
        device : torch.device
            Device of the result.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.

        Raises
        ------
        ValueError
            If latent widths differ. Use :meth:`_rectangular_effective_generator`.
        """
        if self.is_rectangular:
            msg = (
                "_relation_coupling_generator is shared-d only; use "
                "_rectangular_effective_generator for unequal d_τ"
            )
            raise ValueError(msg)
        coupling = torch.zeros(
            (num_nodes * self.latent_dim, num_nodes * self.latent_dim),
            dtype=dtype,
            device=device,
        )
        for relation_idx, edge_index in enumerate(edge_indices):
            adj = dense_relation_normalized_adjacency(
                edge_index,
                num_nodes,
                edge_weight=edge_weights[relation_idx],
                dtype=dtype,
                normalization=self.normalization,
            )
            l_rel = self._assembled_relation_matrix(relation_idx)
            coupling = coupling + torch.kron(adj, l_rel)
        return coupling

    def _rectangular_effective_generator(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None],
        num_nodes_dict: Mapping[str, int],
    ) -> Tensor:
        """Assemble the network generator when latent widths differ.

        A relation from ``src`` to ``dst`` contributes the block ``Â_r ⊗ L_r.T``.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        num_nodes : int
            Number of nodes of all types together.
        edge_weights : sequence of Tensor or None
            Edge weights of each relation.
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        Tensor
            Square matrix. Its size is the sum of ``N_type * d_type``.

        Raises
        ------
        ValueError
            If the generator of a node type does not fit its number of nodes and latent
            dimension.
        """
        assert self.latent_dims is not None
        counts = self._validate_num_nodes_dict(num_nodes_dict, num_nodes=num_nodes)
        total = stacked_latent_numel(self.node_types, counts, self.latent_dims)
        slices = latent_type_slices_from_dims(
            self.node_types,
            counts,
            self.latent_dims,
        )
        offsets = node_type_offsets(self.node_types, counts)
        ref = self.l_self_for(self.node_types[0])
        effective = torch.zeros(
            (total, total),
            dtype=ref.dtype,
            device=ref.device,
        )
        for name in self.node_types:
            width = self.latent_dims[name]
            identity = torch.eye(
                counts[name],
                dtype=ref.dtype,
                device=ref.device,
            )
            block = torch.kron(identity, self.l_self_for(name))
            type_slice = slices[name]
            expected_block = (counts[name] * width, counts[name] * width)
            if tuple(block.shape) != expected_block:
                msg = (
                    f"self block for {name!r} has shape {tuple(block.shape)}, "
                    f"expected {expected_block}"
                )
                raise ValueError(msg)
            effective[type_slice, type_slice] = (
                effective[type_slice, type_slice] + block
            )

        for relation_idx, edge_index in enumerate(edge_indices):
            adj = dense_relation_normalized_adjacency(
                edge_index,
                num_nodes,
                edge_weight=edge_weights[relation_idx],
                dtype=ref.dtype,
                normalization=self.normalization,
            )
            src, _rel, dst = self.edge_types[relation_idx]
            src_nodes = slice(offsets[src], offsets[src] + counts[src])
            dst_nodes = slice(offsets[dst], offsets[dst] + counts[dst])
            adj_block = adj[dst_nodes, src_nodes]
            l_rel = self._assembled_relation_matrix(relation_idx)
            coupling = torch.kron(
                adj_block,
                l_rel.transpose(-2, -1).contiguous(),
            )
            effective[slices[dst], slices[src]] = (
                effective[slices[dst], slices[src]] + coupling
            )
        return effective

    def effective_generator(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None] | None = None,
        *,
        l_self: Tensor | None = None,
        l_self_blocks: Tensor | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Assemble the generator of the whole network.

        It acts on the node states stacked one after the other, ``Z.reshape(-1)``.
        Memory grows with the square of the number of nodes.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        num_nodes : int
            Number of nodes of all types together.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        l_self : Tensor or None, optional
            Generator to use for every node in place of ``L_self``. Not available when
            latent widths differ.
        l_self_blocks : Tensor or None, optional
            One self generator per node, with shape ``(N, d, d)``. Cannot be combined
            with ``l_self``, and not available when latent widths differ.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Square matrix with ``N·d`` rows, or the sum of ``N_type * d_type`` rows when
            latent widths differ.

        Raises
        ------
        ValueError
            If the number of relations is wrong, ``num_nodes`` is not positive,
            ``num_nodes_dict`` is missing, or ``l_self`` and ``l_self_blocks`` do not
            apply.

        Notes
        -----
        With a single node type, the result is reused for the same graph and parameters
        unless ``l_self`` or ``l_self_blocks`` is given.
        """
        if num_nodes < 1:
            msg = f"num_nodes must be positive, got {num_nodes}"
            raise ValueError(msg)
        if l_self is not None and l_self_blocks is not None:
            msg = "Pass at most one of l_self and l_self_blocks"
            raise ValueError(msg)
        indices, weights = self._resolve_relation_banks(edge_indices, edge_weights)

        if self.is_rectangular:
            if l_self is not None or l_self_blocks is not None:
                msg = (
                    "l_self / l_self_blocks overrides are unsupported for "
                    "rectangular ContinuousHeteroGraphKoopmanOperator"
                )
                raise ValueError(msg)
            if num_nodes_dict is None:
                msg = (
                    "ContinuousHeteroGraphKoopmanOperator.effective_generator "
                    "requires num_nodes_dict when latent_dims is rectangular"
                )
                raise ValueError(msg)
            return self._rectangular_effective_generator(
                indices,
                num_nodes,
                weights,
                num_nodes_dict,
            )

        use_cache = l_self is None and l_self_blocks is None and not self.is_typed
        if self.is_typed and l_self is None and l_self_blocks is None:
            self._require_num_nodes_dict(
                num_nodes_dict,
                num_nodes=num_nodes,
                caller="ContinuousHeteroGraphKoopmanOperator.effective_generator",
            )
            assert num_nodes_dict is not None
            l_self_blocks = self.typed_l_self_blocks(num_nodes_dict)

        if l_self is not None:
            dtype_ref = l_self
        elif l_self_blocks is not None:
            dtype_ref = l_self_blocks[0]
        else:
            dtype_ref = self.L_self

        if use_cache:
            cached = self._lookup_cached_generator(
                indices,
                weights,
                num_nodes,
                dtype_ref.dtype,
                dtype_ref.device,
            )
            if cached is not None:
                return cached

        relation = self._relation_coupling_generator(
            indices,
            num_nodes,
            weights,
            dtype=dtype_ref.dtype,
            device=dtype_ref.device,
        )
        if l_self_blocks is None:
            self_matrix = self.L_self if l_self is None else l_self
            identity = torch.eye(
                num_nodes,
                dtype=relation.dtype,
                device=relation.device,
            )
            generator = torch.kron(identity, self_matrix) + relation
        else:
            expected = (num_nodes, self.latent_dim, self.latent_dim)
            if l_self_blocks.shape != expected:
                msg = (
                    f"l_self_blocks must have shape {expected}, "
                    f"got {tuple(l_self_blocks.shape)}"
                )
                raise ValueError(msg)
            self_blocks = torch.block_diag(*l_self_blocks.unbind(0))
            generator = self_blocks + relation

        if use_cache:
            self._leff_cache.append(
                (
                    [index.clone() for index in indices],
                    [None if w is None else w.detach().clone() for w in weights],
                    num_nodes,
                    generator.dtype,
                    generator.device,
                    generator,
                )
            )
        return generator

    def _step_generator(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None] | None = None,
        *,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Assemble the generator that the forward step uses.

        Parameters
        ----------
        edge_indices, num_nodes, edge_weights, num_nodes_dict
            As in :meth:`effective_generator`.

        Returns
        -------
        Tensor
            The result of :meth:`effective_generator`, or its self blocks alone with
            ``sparsity="block_diagonal"``.
        """
        if self.sparsity != "block_diagonal":
            return self.effective_generator(
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
            )
        if self.is_typed:
            counts = self._require_num_nodes_dict(
                num_nodes_dict,
                num_nodes=num_nodes,
                caller="ContinuousHeteroGraphKoopmanOperator._step_generator",
            )
            assert counts is not None
            blocks = self.typed_l_self_blocks(counts)
        else:
            blocks = self.L_self.expand(num_nodes, -1, -1)
        return torch.block_diag(*blocks.unbind(0))

    def spectrum(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        *,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> KoopmanSpectrum:
        """Return the eigenvalues and modes of the network on a graph.

        Growth rates are the real parts of the eigenvalues, per unit of time.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation.
        num_nodes : int
            Number of nodes of all types together.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues and modes of :meth:`effective_generator`, slowest decay first.
            With ``sparsity="block_diagonal"`` they belong to the self generators alone,
            which are what the forward step uses.
        """
        return compute_generator_spectrum(
            self._step_generator(
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
            )
        )

    def transition_matrix(
        self,
        delta_t: float | Tensor,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None] | None = None,
        *,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Return ``expm(L_eff Δt)``, the matrix of one step of the network.

        With a single node type, the result is reused for the same graph, ``Δt``, and
        parameters.

        Parameters
        ----------
        delta_t : float or Tensor
            Length of the interval.
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        num_nodes : int
            Number of nodes of all types together.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Square matrix with the size of :meth:`effective_generator`.
        """
        indices, weights = self._resolve_relation_banks(edge_indices, edge_weights)
        reference = self._self_modules()[0].L
        dtype = reference.dtype
        device = reference.device
        delta = torch.as_tensor(delta_t, dtype=dtype, device=device)
        delta_value = float(delta.detach().reshape(-1)[0].item())

        if not self.is_typed:
            cached_phi = self._lookup_cached_transition(
                indices, weights, delta_value, dtype, device
            )
            if cached_phi is not None:
                return cached_phi

        generator = self.effective_generator(
            indices,
            num_nodes,
            edge_weights=weights,
            num_nodes_dict=num_nodes_dict,
        )
        phi = _linalg.matrix_exp(generator * delta)
        if not self.is_typed:
            self._phi_cache.append(
                (
                    [index.clone() for index in indices],
                    [None if w is None else w.detach().clone() for w in weights],
                    delta_value,
                    generator.dtype,
                    generator.device,
                    phi,
                )
            )
        return phi

    # -- advance / inverse ----------------------------------------------

    def _advance_dense(
        self,
        z: Tensor,
        delta_t: Tensor,
        *,
        control: Tensor | None,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None],
        num_nodes_dict: Mapping[str, int] | None,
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
        edge_indices : sequence of Tensor
            One edge index per relation.
        edge_weights : sequence of Tensor or None
            Edge weights of each relation.
        num_nodes_dict : mapping of str to int or None
            Number of nodes of each type. Required with several node types.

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
        # Several node types never have control, so they always end here.
        if self.control_dim == 0:
            if control is not None:
                msg = "control input provided to an uncontrolled operator"
                raise ValueError(msg)
            # Without control the exponential can be reused.
            transition = self.transition_matrix(
                delta_t,
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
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
            edge_indices,
            num_nodes,
            edge_weights=edge_weights,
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
        num_nodes_dict: Mapping[str, int] | None,
    ) -> Tensor:
        """Advance each node by its self generator only.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``.
        delta_t : float or Tensor
            Length of the interval.
        control : Tensor or None
            Control, constant over the interval.
        num_nodes_dict : mapping of str to int or None
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.
        """
        if not self.is_typed:
            return self._self.advance(z, delta_t, control=control)
        counts = self._require_num_nodes_dict(
            num_nodes_dict,
            num_nodes=int(z.shape[0]),
            caller="ContinuousHeteroGraphKoopmanOperator._advance_block_diagonal",
        )
        assert counts is not None
        blocks: list[Tensor] = []
        cursor = 0
        for name in self.node_types:
            stop = cursor + counts[name]
            blocks.append(
                self.self_operator_for(name).advance(
                    z[cursor:stop], delta_t, control=control
                )
            )
            cursor = stop
        return torch.cat(blocks, dim=0)

    def forward(
        self,
        z: Tensor,
        delta_t: float | Tensor,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None] | None = None,
        control: Tensor | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Advance node states over an interval.

        The step is exact for a control that is constant over the interval, whether all
        nodes share it or each has its own.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``. When latent widths
            differ, a vector from :meth:`pack_typed_latents`.
        delta_t : float or Tensor
            Length of the interval. ``0`` returns ``z``.
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        control : Tensor or None, optional
            Control, constant over the interval. Required when ``control_dim > 0``.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.

        Raises
        ------
        ValueError
            If a shape or the number of relations is wrong, or ``num_nodes_dict`` or
            ``control`` is missing or does not apply.
        """
        if self.is_rectangular:
            if control is not None:
                msg = (
                    "control is unsupported for rectangular "
                    "ContinuousHeteroGraphKoopmanOperator"
                )
                raise ValueError(msg)
            if num_nodes_dict is None:
                msg = (
                    "ContinuousHeteroGraphKoopmanOperator.forward requires "
                    "num_nodes_dict when latent_dims is rectangular"
                )
                raise ValueError(msg)
            if z.ndim != 1:
                msg = (
                    "rectangular ContinuousHeteroGraphKoopmanOperator expects "
                    f"flat z with shape (Σ N_τ·d_τ,), got {tuple(z.shape)}; "
                    "use pack_typed_latents(...)"
                )
                raise ValueError(msg)
            indices, weights = self._resolve_relation_banks(
                edge_indices,
                edge_weights,
            )
            delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
            if bool((delta == 0).all().item()):
                return z
            counts = self._validate_num_nodes_dict(num_nodes_dict)
            num_nodes = sum(counts.values())
            if self.sparsity == "block_diagonal":
                z_by_type = self.unpack_typed_latents(z, counts)
                next_by_type = {
                    name: self.self_operator_for(name).advance(
                        z_by_type[name], delta, control=None
                    )
                    for name in self.node_types
                }
                return self.pack_typed_latents(next_by_type, counts)
            transition = self.transition_matrix(
                delta,
                indices,
                num_nodes,
                edge_weights=weights,
                num_nodes_dict=counts,
            )
            return transition @ z

        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            msg = (
                "ContinuousHeteroGraphKoopmanOperator expects z with shape "
                f"(num_nodes, {self.latent_dim}), got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        indices, weights = self._resolve_relation_banks(edge_indices, edge_weights)
        delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
        if bool((delta == 0).all().item()):
            return z

        if self.sparsity == "block_diagonal":
            return self._advance_block_diagonal(
                z, delta, control=control, num_nodes_dict=num_nodes_dict
            )
        return self._advance_dense(
            z,
            delta,
            control=control,
            edge_indices=indices,
            edge_weights=weights,
            num_nodes_dict=num_nodes_dict,
        )

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        control: Tensor | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Advance node states over an interval, the same as calling the operator.

        Parameters
        ----------
        z : Tensor
            Latent states, as in :meth:`forward`.
        delta_t : float, Tensor, or None, optional
            Length of the interval, required. ``0`` returns ``z``.
        edge_indices : sequence of Tensor or None, optional
            One edge index per relation, required.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        control : Tensor or None, optional
            Control, constant over the interval. Required when ``control_dim > 0``.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Latent states after ``delta_t``, with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``delta_t`` or ``edge_indices`` is missing.
        """
        if delta_t is None:
            msg = "delta_t is required for ContinuousHeteroGraphKoopmanOperator.advance"
            raise ValueError(msg)
        if edge_indices is None:
            msg = (
                "edge_indices is required for "
                "ContinuousHeteroGraphKoopmanOperator.advance"
            )
            raise ValueError(msg)
        return self.forward(
            z,
            delta_t,
            edge_indices,
            edge_weights=edge_weights,
            control=control,
            num_nodes_dict=num_nodes_dict,
        )

    def _inverse_block_diagonal(
        self,
        z: Tensor,
        delta_t: float | Tensor,
        *,
        control: Tensor | None,
        num_nodes_dict: Mapping[str, int] | None,
    ) -> Tensor:
        """Undo a step that used the self generators only.

        Parameters
        ----------
        z : Tensor
            Latent states at the end of the interval, with shape
            ``(num_nodes, latent_dim)``.
        delta_t : float or Tensor
            Length of the interval.
        control : Tensor or None
            Control applied during the interval.
        num_nodes_dict : mapping of str to int or None
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Latent states at the start of the interval, with the shape of ``z``.
        """
        if not self.is_typed:
            return self._self.inverse_advance(z, delta_t, control=control)
        counts = self._require_num_nodes_dict(
            num_nodes_dict,
            num_nodes=int(z.shape[0]),
            caller="ContinuousHeteroGraphKoopmanOperator._inverse_block_diagonal",
        )
        assert counts is not None
        blocks: list[Tensor] = []
        cursor = 0
        for name in self.node_types:
            stop = cursor + counts[name]
            blocks.append(
                self.self_operator_for(name).inverse_advance(
                    z[cursor:stop], delta_t, control=control
                )
            )
            cursor = stop
        return torch.cat(blocks, dim=0)

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Recover the node states at the start of an interval.

        With ``sparsity="block_diagonal"`` only the self generators are inverted, which
        matches the forward step.

        Parameters
        ----------
        z : Tensor
            Latent states at the end of the interval, as in :meth:`forward`.
        delta_t : float, Tensor, or None, optional
            Length of the interval, required.
        control : Tensor or None, optional
            Control applied during the interval. Required when ``control_dim > 0``.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse step with the size of :meth:`effective_generator`. Only
            without control and not with ``sparsity="block_diagonal"``.
        edge_indices : sequence of Tensor or None, optional
            One edge index per relation, required.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Latent states at the start of the interval.

        Raises
        ------
        ValueError
            If ``delta_t`` or ``edge_indices`` is missing, a shape is wrong, or
            ``inverse_matrix`` does not apply.
        """
        if delta_t is None:
            msg = (
                "delta_t is required for "
                "ContinuousHeteroGraphKoopmanOperator.inverse_advance"
            )
            raise ValueError(msg)
        if edge_indices is None:
            msg = (
                "edge_indices is required for "
                "ContinuousHeteroGraphKoopmanOperator.inverse_advance"
            )
            raise ValueError(msg)
        if self.is_rectangular:
            if control is not None:
                msg = (
                    "control is unsupported for rectangular "
                    "ContinuousHeteroGraphKoopmanOperator.inverse_advance"
                )
                raise ValueError(msg)
            if num_nodes_dict is None:
                msg = (
                    "ContinuousHeteroGraphKoopmanOperator.inverse_advance "
                    "requires num_nodes_dict when latent_dims is rectangular"
                )
                raise ValueError(msg)
            if z.ndim != 1:
                msg = (
                    "rectangular inverse_advance expects flat z with shape "
                    f"(Σ N_τ·d_τ,), got {tuple(z.shape)}"
                )
                raise ValueError(msg)
            indices, weights = self._resolve_relation_banks(
                edge_indices,
                edge_weights,
            )
            counts = self._validate_num_nodes_dict(num_nodes_dict)
            num_nodes = sum(counts.values())
            delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
            if inverse_matrix is None:
                generator = self.effective_generator(
                    indices,
                    num_nodes,
                    edge_weights=weights,
                    num_nodes_dict=counts,
                )
                inverse_matrix = _linalg.matrix_exp(generator * (-delta))
            return inverse_matrix @ z

        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            msg = (
                "ContinuousHeteroGraphKoopmanOperator.inverse_advance expects "
                f"z with shape (num_nodes, {self.latent_dim}), got "
                f"{tuple(z.shape)}"
            )
            raise ValueError(msg)
        indices, weights = self._resolve_relation_banks(edge_indices, edge_weights)

        if self.sparsity == "block_diagonal":
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is only supported for "
                    "ContinuousHeteroGraphKoopmanOperator sparsity='dense'"
                )
                raise ValueError(msg)
            return self._inverse_block_diagonal(
                z, delta_t, control=control, num_nodes_dict=num_nodes_dict
            )

        delta = torch.as_tensor(delta_t, dtype=z.dtype, device=z.device)
        if self.control_dim > 0:
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is not supported for controlled "
                    "ContinuousHeteroGraphKoopmanOperator.inverse_advance"
                )
                raise ValueError(msg)
            # The control is constant over the interval, so a step of length -delta_t
            # undoes the forward step.
            return self._advance_dense(
                z,
                -delta,
                control=control,
                edge_indices=indices,
                edge_weights=weights,
                num_nodes_dict=num_nodes_dict,
            )

        if control is not None:
            msg = "control input provided to an uncontrolled operator"
            raise ValueError(msg)
        if inverse_matrix is None:
            generator = self.effective_generator(
                indices,
                z.shape[0],
                edge_weights=weights,
                num_nodes_dict=num_nodes_dict,
            )
            inverse_matrix = _linalg.matrix_exp(generator * (-delta))
        recovered = z.reshape(1, -1) @ inverse_matrix.T
        return recovered.view_as(z)
