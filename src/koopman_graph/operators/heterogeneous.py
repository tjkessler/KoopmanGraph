"""The Koopman operator for networks with several kinds of edges or nodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn

from koopman_graph import _linalg

if TYPE_CHECKING:
    from koopman_graph.operators.joint_stability import JointStabilityCertificate

from koopman_graph.data.hetero_layout import (
    latent_type_slices_from_dims,
    node_type_offsets,
    stacked_latent_numel,
    validate_latent_dims,
)
from koopman_graph.graph_utils import (
    RELATION_NORMALIZATION_MODES,
    RelationNormalization,
    dense_relation_normalized_adjacency,
    relation_normalized_adjacency_matvec,
)
from koopman_graph.graph_utils.symmetry import OrbitMethod, node_orbit_partition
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
from koopman_graph.operators.graph_types import GraphSparsity
from koopman_graph.operators.matrix_free import (
    DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES,
    flatten_node_latents,
    invert_k_eff_hetero,
    leading_spectrum,
    spectrum_k_eff_hetero,
    unflatten_node_latents,
)
from koopman_graph.operators.orbit_ties import OrbitTiedSelfMixin
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum

__all__ = [
    "HeteroGraphKoopmanOperator",
    "RELATION_TYING_MODES",
    "RelationTying",
    "relation_factor_key",
]

EdgeTypeTriple = tuple[str, str, str]
RelationTying = Literal["independent", "basis"]
RELATION_TYING_MODES: frozenset[str] = frozenset({"independent", "basis"})


def _basis_factor_key(basis_index: int) -> str:
    """Return the name under which a shared matrix ``V_b`` is stored.

    Parameters
    ----------
    basis_index : int
        Index ``b``, starting at ``0``.

    Returns
    -------
    str
        ``"b{b}"``, as used in ``state_dict`` keys.
    """
    return f"b{basis_index}"


def _validate_relation_tying(
    relation_tying: str,
    basis_size: int | None,
    *,
    num_relations: int,
) -> tuple[RelationTying, int | None]:
    """Check that ``relation_tying`` and ``basis_size`` fit together.

    Parameters
    ----------
    relation_tying : str
        ``"independent"`` or ``"basis"``.
    basis_size : int or None
        Number of shared matrices.
    num_relations : int
        Number of relations.

    Returns
    -------
    relation_tying : {"independent", "basis"}
        The same value.
    basis_size : int or None
        Number of shared matrices, or ``None`` without a basis.

    Raises
    ------
    ValueError
        If ``relation_tying`` is unknown or ``basis_size`` does not fit it.
    """
    if relation_tying not in RELATION_TYING_MODES:
        msg = (
            "relation_tying must be one of "
            f"{sorted(RELATION_TYING_MODES)}, got {relation_tying!r}"
        )
        raise ValueError(msg)
    if relation_tying == "independent":
        if basis_size is not None:
            msg = (
                "basis_size must be None when relation_tying='independent'; "
                f"got {basis_size!r}"
            )
            raise ValueError(msg)
        return "independent", None
    if basis_size is None:
        msg = "basis_size is required when relation_tying='basis'"
        raise ValueError(msg)
    resolved = int(basis_size)
    if resolved < 1:
        msg = (
            "basis_size must be a positive int when "
            f"relation_tying='basis'; got {basis_size!r}"
        )
        raise ValueError(msg)
    if resolved > num_relations:
        msg = f"basis_size ({resolved}) must be <= num_relations ({num_relations})"
        raise ValueError(msg)
    return "basis", resolved


def relation_factor_key(edge_type: EdgeTypeTriple) -> str:
    """Return the name under which the matrix of a relation is stored.

    Parameters
    ----------
    edge_type : tuple of str
        Relation as ``(src, rel, dst)``.

    Returns
    -------
    str
        ``"{src}__{rel}__{dst}"``, as used in ``state_dict`` keys.
    """
    src, rel, dst = edge_type
    return f"{src}__{rel}__{dst}"


def _default_multiplex_node_types() -> tuple[str, ...]:
    """Return the default name of a single node type.

    Returns
    -------
    tuple of str
        ``("node",)``.
    """
    return ("node",)


def _default_multiplex_edge_types(num_relations: int) -> tuple[EdgeTypeTriple, ...]:
    """Return default relations ``(node, r{i}, node)``, sorted by name.

    They are for models with one node type.

    Parameters
    ----------
    num_relations : int
        Number of relations.

    Returns
    -------
    tuple of tuple of str
        Relations as ``(src, rel, dst)``.
    """
    return tuple(
        ("node", name, "node") for name in sorted(f"r{i}" for i in range(num_relations))
    )


def _normalize_node_types(
    node_types: Sequence[str] | None,
) -> tuple[str, ...]:
    """Check the names of the node types and return them as a tuple.

    Parameters
    ----------
    node_types : sequence of str or None
        Names, or ``None`` for one type named ``"node"``.

    Returns
    -------
    tuple of str
        Names in the order in which nodes are numbered.

    Raises
    ------
    ValueError
        If there is no name, or a name is empty or repeated.
    """
    resolved = (
        _default_multiplex_node_types()
        if node_types is None
        else tuple(str(name) for name in node_types)
    )
    if not resolved:
        msg = "node_types must contain at least one node type"
        raise ValueError(msg)
    if any(not name for name in resolved):
        msg = f"node_types entries must be non-empty strings; got {resolved!r}"
        raise ValueError(msg)
    if len(set(resolved)) != len(resolved):
        msg = f"node_types must be unique; got {resolved!r}"
        raise ValueError(msg)
    return resolved


def _normalize_edge_types(
    edge_types: Sequence[Sequence[str]] | None,
    *,
    num_relations: int,
    node_types: tuple[str, ...],
) -> tuple[EdgeTypeTriple, ...]:
    """Check the relations and return them as a tuple.

    Parameters
    ----------
    edge_types : sequence of sequence of str or None
        Relations as ``(src, rel, dst)``, or ``None`` for default names.
    num_relations : int
        Number of relations.
    node_types : tuple of str
        Names of the node types.

    Returns
    -------
    tuple of tuple of str
        Relations as ``(src, rel, dst)``.

    Raises
    ------
    ValueError
        If the number of relations is wrong, an entry is not a triple of known types, a
        relation is repeated, or defaults are requested with several node types.
    """
    if edge_types is None:
        if node_types == _default_multiplex_node_types():
            return _default_multiplex_edge_types(num_relations)
        if len(node_types) > 1:
            msg = (
                "edge_types is required for typed HeteroGraphKoopmanOperator "
                f"(node_types={node_types!r}); default (src, rel, dst) triples "
                "are defined for a single node type only"
            )
            raise ValueError(msg)
        sole = node_types[0]
        return tuple(
            (sole, name, sole) for name in sorted(f"r{i}" for i in range(num_relations))
        )

    resolved: list[EdgeTypeTriple] = []
    for entry in edge_types:
        if len(entry) != 3:
            msg = (
                "edge_types entries must be (src, rel, dst) triples; "
                f"got {tuple(entry)!r}"
            )
            raise ValueError(msg)
        src, rel, dst = (str(part) for part in entry)
        if not src or not rel or not dst:
            msg = "edge_types entries must use non-empty strings"
            raise ValueError(msg)
        resolved.append((src, rel, dst))

    if len(resolved) != num_relations:
        msg = (
            f"edge_types length ({len(resolved)}) must match "
            f"num_relations ({num_relations})"
        )
        raise ValueError(msg)

    keys = [relation_factor_key(triple) for triple in resolved]
    if len(set(keys)) != len(keys):
        msg = f"edge_types must be unique after key encoding; got {resolved!r}"
        raise ValueError(msg)

    known = set(node_types)
    for triple in resolved:
        src, _rel, dst = triple
        for name in (src, dst):
            if name not in known:
                msg = (
                    f"edge type {triple!r} references node type {name!r} "
                    f"outside node_types {list(node_types)!r}"
                )
                raise ValueError(msg)
    return tuple(resolved)


def _union_relation_edge_index(edge_indices: Sequence[Tensor]) -> Tensor:
    """Join the edges of all relations into one edge index.

    Parameters
    ----------
    edge_indices : sequence of Tensor
        One edge index per relation, in the common node numbering.

    Returns
    -------
    Tensor
        Edge index with shape ``(2, num_edges)``.
    """
    nonempty = [bank for bank in edge_indices if bank.numel() > 0]
    if not nonempty:
        device = edge_indices[0].device if edge_indices else torch.device("cpu")
        dtype = edge_indices[0].dtype if edge_indices else torch.long
        return torch.zeros(2, 0, dtype=dtype, device=device)
    return torch.cat(nonempty, dim=1)


class HeteroGraphKoopmanOperator(OrbitTiedSelfMixin, nn.Module):
    """One matrix for each node's own state and one for each kind of edge.

    Use it for networks with several relations, such as lines and transformers, or with
    several node types, such as species and reactions. The step is::

        Z_next = Z @ K_self.T + sum_r (Â_r Z) @ K_r.T

    ``Â_r`` is the normalized adjacency of relation ``r``. With
    ``normalization="rgcn_in_degree"`` each node averages the nodes that point to it, as
    in R-GCN (Schlichtkrull et al.); with ``"random_walk"`` it averages the nodes its
    edges point to. Influence runs one way only. To let it run both ways, add reverse
    relations with :func:`~koopman_graph.graph_utils.synthesize_reverse_edge_types`.

    Select it with ``koopman="hetero_graph"``. For irregular sampling use
    :class:`~koopman_graph.operators.ContinuousHeteroGraphKoopmanOperator`.

    With several node types, each type has its own ``K_self``. Nodes are numbered type
    after type in the order of ``node_types``, edges use this common numbering, and
    calls need ``num_nodes_dict``. The types can have latent states of different width
    (``latent_dims``). Then ``K_r`` has shape ``(d_src, d_dst)`` and acts as
    ``(Â_r Z_src) @ K_r``, and the states are passed as one flat vector (see
    :meth:`pack_typed_latents`).

    ``relation_tying="basis"`` builds the relation matrices from a few shared ones,
    ``K_r = sum_b a_rb V_b``. This saves parameters when there are many relations.

    Parameterizations limit each matrix, not the network, and ``"stable"`` is not
    available. Test the network with :meth:`stability_certificate`. Control is available
    for a single node type only.

    Attributes
    ----------
    latent_dim : int
        Width of the latent state.
    num_relations : int
        Number of relations.
    node_types : tuple of str
        Names of the node types, in the order in which nodes are numbered.
    is_typed : bool
        Whether there is more than one node type.
    edge_types : tuple of tuple of str
        Relations as ``(src, rel, dst)``.
    relation_tying : {"independent", "basis"}
        Whether each relation has its own matrix or shares a basis.
    basis_size : int or None
        Number of shared matrices, or ``None`` without a basis.
    control_dim : int
        Number of control inputs. ``0`` means no control.
    control_mode : {"additive", "bilinear"}
        How controls enter the step.
    parameterization : Parameterization
        Parameterization of each matrix.
    normalization : {"rgcn_in_degree", "random_walk"}
        How the adjacency of each relation is normalized.
    sparsity : {"dense", "block_diagonal", "distributed"}
        How inverses and spectra are computed.
    max_spectral_radius : float
        Limit on the spectral radius of each matrix. ``"dense"`` ignores it.
    """

    def __init__(
        self,
        latent_dim: int,
        num_relations: int,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_spectral_radius: float = 1.0,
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
        orbit_partition: Sequence[Sequence[int]] | None = None,
        auto_orbits: bool = False,
        orbit_method: OrbitMethod = "auto",
    ) -> None:
        """Create the self, relation, and control matrices.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        num_relations : int
            Number of relations, at least one.
        init_mode : {"identity", "identity_noise", "xavier"}, optional
            How the self matrices start. Relation matrices start near zero, except with
            ``"dissipative"``, ``"symplectic"``, and the stochastic parameterizations,
            whose matrices are never zero.
        init_scale : float, optional
            Noise scale of the initialization.
        parameterization : Parameterization, optional
            Parameterization of each matrix, described in
            :class:`~koopman_graph.KoopmanOperator`. ``"stable"`` is not available, and
            latent widths that differ need ``"dense"``. Default is ``"dense"``.
        max_spectral_radius : float, optional
            Limit on the spectral radius of each matrix. ``"dense"`` ignores it. Default
            is ``1.0``.
        sparsity : {"dense", "block_diagonal", "distributed"}, optional
            Forward steps are the same for all three. ``"dense"`` (default) assembles
            the matrix of the network for exact inverses. ``"block_diagonal"`` inverts
            the self matrices only and leaves out the relations. ``"distributed"`` never
            assembles the matrix, for a single node type only: inverses are iterative
            and :meth:`spectrum` returns only the leading eigenvalues.
        normalization : {"rgcn_in_degree", "random_walk"}, optional
            How the adjacency of each relation is normalized. Default is
            ``"rgcn_in_degree"``.
        control_dim : int, optional
            Number of control inputs. Default is ``0``. Needs a single node type.
        control_mode : {"additive", "bilinear"}, optional
            How controls enter the step. Default is ``"additive"``.
        bilinear_rank : int or None, optional
            Rank of the bilinear matrices, or ``None`` for full matrices.
        node_types : sequence of str or None, optional
            Names of the node types. Default is one type named ``"node"``.
        edge_types : sequence of sequence of str or None, optional
            Relations as ``(src, rel, dst)``, one per relation. Required with several
            node types.
        relation_tying : {"independent", "basis"}, optional
            Whether each relation has its own matrix (``"independent"``, the default) or
            shares a basis (``"basis"``).
        basis_size : int or None, optional
            Number of shared matrices, from 1 to ``num_relations``. Required for
            ``"basis"``.
        latent_dims : mapping of str to int or None, optional
            Latent width of each node type. Default is ``latent_dim`` for all. Widths
            that differ from it need ``relation_tying="independent"``,
            ``parameterization="dense"``, and ``sparsity="dense"``.
        orbit_partition : sequence of sequence of int or None, optional
            Groups of nodes that share their own self matrix. A group must stay within
            one node type. Not available when latent widths differ.
        auto_orbits : bool, optional
            Find such groups from the symmetries of the first graph: from all relations
            together with a single node type, and otherwise from the relations within
            each type. Default is ``False``.
        orbit_method : {"auto", "exact"}, optional
            How ``auto_orbits`` finds the groups
            (:func:`~koopman_graph.graph_utils.node_orbit_partition`). Default is
            ``"auto"``.

        Raises
        ------
        ValueError
            If an option is unknown or options cannot be combined.
        """
        super().__init__()
        if parameterization == "stable":
            msg = (
                "parameterization='stable' is available for per-node and graph "
                "operators only; HeteroGraphKoopmanOperator has no joint certificate"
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
                "HeteroGraphKoopmanOperator sparsity must be 'dense', "
                f"'block_diagonal', or 'distributed', got {sparsity!r}"
            )
            raise ValueError(msg)
        if normalization not in RELATION_NORMALIZATION_MODES:
            msg = (
                "normalization must be one of "
                f"{sorted(RELATION_NORMALIZATION_MODES)}, got {normalization!r}"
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
                "control is unsupported for typed HeteroGraphKoopmanOperator "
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
                    "rectangular HeteroGraphKoopmanOperator requires "
                    "relation_tying='independent'"
                )
                raise ValueError(msg)
            if parameterization != "dense":
                msg = (
                    "rectangular HeteroGraphKoopmanOperator requires "
                    "parameterization='dense'"
                )
                raise ValueError(msg)
            if sparsity != "dense":
                msg = "rectangular HeteroGraphKoopmanOperator requires sparsity='dense'"
                raise ValueError(msg)

        orbits_requested = orbit_partition is not None or auto_orbits
        if orbits_requested and is_rectangular:
            msg = (
                "orbit ties are unsupported for rectangular HeteroGraphKoopmanOperator"
            )
            raise ValueError(msg)

        self.latent_dim = latent_dim
        self.latent_dims = resolved_latent_dims
        if is_rectangular and normalization == "random_walk":
            # Normalized over the edges that leave a node within its own type, so
            # relations between types would vanish.
            msg = (
                "normalization='random_walk' does not support different latent_dims "
                "per node type; use 'rgcn_in_degree'"
            )
            raise ValueError(msg)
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
        self.max_spectral_radius = max_spectral_radius
        self.sparsity = sparsity
        self.normalization: RelationNormalization = normalization
        self.control_dim = control_dim
        self.control_mode = control_mode
        self.bilinear_rank = bilinear_rank

        def _build_self_factor(width: int) -> KoopmanOperator:
            """Create a self matrix.

            Parameters
            ----------
            width : int
                Width of the latent state.

            Returns
            -------
            KoopmanOperator
                Self matrix of one node type.
            """
            return KoopmanOperator(
                width,
                init_mode=init_mode,
                init_scale=init_scale,
                parameterization=parameterization,
                max_spectral_radius=max_spectral_radius,
                control_dim=control_dim,
                control_mode=control_mode,
                bilinear_rank=bilinear_rank,
            )

        def _build_relation_factor() -> KoopmanOperator:
            """Create a relation matrix, or a shared matrix of a basis.

            Returns
            -------
            KoopmanOperator
                Matrix without control.
            """
            return KoopmanOperator(
                latent_dim,
                init_mode="identity",
                init_scale=init_scale,
                parameterization=parameterization,
                max_spectral_radius=max_spectral_radius,
                control_dim=0,
            )

        # A single type keeps the name ``_self``, so checkpoints load in both layouts.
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
            # K_r has shape (d_src, d_dst). The step uses (Â Z_src) @ K_r, and the
            # assembled
            # matrix uses Â ⊗ K_r.T.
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
            # Each relation starts with one basis matrix of its own, as far as they go.
            coeffs = torch.zeros(num_relations, resolved_basis_size)
            eye = torch.eye(num_relations, resolved_basis_size)
            coeffs.copy_(eye)
            self._rel_coeff = nn.Parameter(coeffs)
        self._reset_relation_parameters()
        self._init_orbit_config(
            orbit_partition=orbit_partition,
            auto_orbits=auto_orbits,
            orbit_method=orbit_method,
        )

    def _orbits_requested(self) -> bool:
        """Return whether nodes are grouped into orbits.

        Returns
        -------
        bool
            ``True`` when a partition is given or will be found.
        """
        return bool(self.auto_orbits or self.orbit_partition is not None)

    def _type_global_ranges(
        self,
        num_nodes_dict: Mapping[str, int],
    ) -> dict[str, range]:
        """Return the range of node numbers of each type.

        Parameters
        ----------
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        dict of str to range
            Range of node numbers, by type.
        """
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        offsets = node_type_offsets(self.node_types, counts)
        return {
            name: range(offsets[name], offsets[name] + counts[name])
            for name in self.node_types
        }

    def _validate_orbits_within_type_blocks(
        self,
        partition: Sequence[Sequence[int]],
        num_nodes_dict: Mapping[str, int],
    ) -> None:
        """Raise an error if a group contains nodes of several types.

        Parameters
        ----------
        partition : sequence of sequence of int
            Groups of nodes, in the common numbering.
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Raises
        ------
        ValueError
            If a group contains nodes of several types.
        """
        ranges = self._type_global_ranges(num_nodes_dict)
        for orbit in partition:
            owners: set[str] = set()
            for node in orbit:
                node_i = int(node)
                matched = [name for name, block in ranges.items() if node_i in block]
                if not matched:
                    msg = (
                        f"orbit node {node_i} lies outside typed stacked "
                        f"ranges for num_nodes_dict={dict(num_nodes_dict)!r}"
                    )
                    raise ValueError(msg)
                owners.add(matched[0])
            if len(owners) != 1:
                msg = (
                    "typed orbit partition must not mix node-type blocks; "
                    f"orbit {tuple(int(n) for n in orbit)!r} spans types "
                    f"{sorted(owners)!r}"
                )
                raise ValueError(msg)

    def _intra_type_edge_index(
        self,
        edge_indices: Sequence[Tensor],
        type_name: str,
        num_nodes_dict: Mapping[str, int],
    ) -> Tensor:
        """Return the edges between nodes of one type.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        type_name : str
            Name of the node type.
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        Tensor
            Edge index with shape ``(2, num_edges)``, numbered within the type.
        """
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        offset = node_type_offsets(self.node_types, counts)[type_name]
        local_banks: list[Tensor] = []
        for bank, edge_type in zip(edge_indices, self.edge_types, strict=True):
            src, _rel, dst = edge_type
            if src != type_name or dst != type_name:
                continue
            if bank.numel() == 0:
                continue
            local_banks.append(bank - offset)
        if not local_banks:
            return torch.zeros(2, 0, dtype=torch.long)
        return torch.cat(local_banks, dim=1)

    def _bind_typed_auto_orbits(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes_dict: Mapping[str, int],
    ) -> None:
        """Find the orbits within each node type and create their matrices.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Raises
        ------
        RuntimeError
            If the operator was not built with ``auto_orbits=True``.
        """
        if not self.auto_orbits:
            msg = "_bind_typed_auto_orbits requires auto_orbits=True"
            raise RuntimeError(msg)
        if self.orbit_partition is not None:
            return
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        offsets = node_type_offsets(self.node_types, counts)
        global_orbits: list[tuple[int, ...]] = []
        for name in self.node_types:
            local_edges = self._intra_type_edge_index(
                edge_indices,
                name,
                counts,
            )
            if local_edges.device.type != "cpu":
                local_edges = local_edges.cpu()
            local_part = node_orbit_partition(
                local_edges,
                counts[name],
                method=self.orbit_method,
            )
            base = offsets[name]
            for orbit in local_part:
                global_orbits.append(tuple(base + int(node) for node in orbit))
        total = int(sum(counts[name] for name in self.node_types))
        self.set_orbit_partition(global_orbits, num_nodes=total)

    def ensure_typed_orbit_binding(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes_dict: Mapping[str, int],
    ) -> None:
        """Find or check the orbits of a graph with several node types.

        Orbits found automatically use the relations within each type. A partition given
        by the user must not mix types.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Raises
        ------
        ValueError
            If there is only one node type, latent widths differ, or the partition does
            not fit the nodes.
        """
        if not self.is_typed:
            msg = (
                "ensure_typed_orbit_binding requires a typed HeteroGraphKoopmanOperator"
            )
            raise ValueError(msg)
        if self.is_rectangular:
            msg = (
                "orbit ties are unsupported for rectangular HeteroGraphKoopmanOperator"
            )
            raise ValueError(msg)
        if not self._orbits_requested():
            return
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        total = int(sum(counts[name] for name in self.node_types))
        if self.auto_orbits and self.orbit_partition is None:
            self._bind_typed_auto_orbits(edge_indices, counts)
            return
        assert self.orbit_partition is not None
        self._validate_orbits_within_type_blocks(self.orbit_partition, counts)
        self.ensure_orbit_binding(total)

    def self_operator_for(self, node_type: str) -> KoopmanOperator:
        """Return the self operator of a node type.

        Parameters
        ----------
        node_type : str
            Name from ``node_types``.

        Returns
        -------
        KoopmanOperator
            Operator that holds ``K_self`` of this type.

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
            assert isinstance(module, KoopmanOperator)
            return module
        return self._self

    def _self_modules(self) -> tuple[KoopmanOperator, ...]:
        """Return the self operators in the order of ``node_types``.

        Returns
        -------
        tuple of KoopmanOperator
            One operator per node type.
        """
        return tuple(self.self_operator_for(name) for name in self.node_types)

    def k_self_for(self, node_type: str) -> Tensor:
        """Return the self matrix of a node type.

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
        return self.self_operator_for(node_type).K

    def typed_k_self_blocks(self, num_nodes_dict: Mapping[str, int]) -> Tensor:
        """Return the self matrix of every node.

        Parameters
        ----------
        num_nodes_dict : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        Tensor
            Matrices with shape ``(N, latent_dim, latent_dim)`` in the common node
            numbering, as :meth:`effective_matrix` accepts them.

        Raises
        ------
        ValueError
            If latent widths differ, or ``num_nodes_dict`` does not list every type.
        """
        if self.is_rectangular:
            msg = (
                "typed_k_self_blocks is undefined for rectangular "
                "HeteroGraphKoopmanOperator; use effective_matrix / "
                "pack_typed_latents with latent_dims"
            )
            raise ValueError(msg)
        counts = self._validate_num_nodes_dict(num_nodes_dict)
        blocks = [
            self.k_self_for(name).expand(counts[name], self.latent_dim, self.latent_dim)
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
            return self._validate_num_nodes_dict(
                num_nodes_dict,
                num_nodes=num_nodes,
            )
        if num_nodes_dict is None:
            msg = (
                f"{caller} requires num_nodes_dict for typed "
                "HeteroGraphKoopmanOperator (node_types="
                f"{list(self.node_types)!r}) so per-type K_self blocks can be "
                "sliced from the stacked latent block"
            )
            raise ValueError(msg)
        return self._validate_num_nodes_dict(num_nodes_dict, num_nodes=num_nodes)

    def _relation_modules(self) -> tuple[KoopmanOperator, ...]:
        """Return the operators of all relations, in the order of ``edge_types``.

        Returns
        -------
        tuple of KoopmanOperator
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

    def _basis_modules(self) -> tuple[KoopmanOperator, ...]:
        """Return the shared matrices ``V_b``.

        Returns
        -------
        tuple of KoopmanOperator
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
        """Return ``K_r``, combined from the basis if there is one.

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
            return self._relation_modules()[relation_index].K
        assert self.basis_size is not None
        assembled = self._rel_coeff.new_zeros(self.latent_dim, self.latent_dim)
        for basis_idx, module in enumerate(self._basis_modules()):
            weight = self._rel_coeff[relation_index, basis_idx]
            assembled = assembled + weight * module.K
        return assembled

    def _reset_factor_parameters(
        self,
        module: KoopmanOperator,
        *,
        allow_noise: bool,
    ) -> None:
        """Set a relation matrix to its starting value.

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

    def _reset_relation_parameters(self) -> None:
        """Set all relation matrices to their starting values near zero."""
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
        """Reinitialize all matrices."""
        if self.uses_orbit_selves:
            self.reset_orbit_selves()
        else:
            for module in self._self_modules():
                module.reset_parameters()
                module.reset_control_parameters()
        if self.is_rectangular:
            self._reset_relation_parameters()
            return
        if self.relation_tying == "independent":
            for module in self._relation_modules():
                module.reset_parameters()
        else:
            for module in self._basis_modules():
                module.reset_parameters()
        self._reset_relation_parameters()

    @property
    def K_self(self) -> Tensor:
        """Self matrix with shape ``(latent_dim, latent_dim)``, for a single node type.

        Returns
        -------
        Tensor
            Current ``K_self``.

        Raises
        ------
        ValueError
            If there are several node types. Use :meth:`k_self_for` for one type or
            :meth:`typed_k_self_blocks` for all nodes.
        """
        if self.is_typed:
            msg = (
                "K_self is undefined for typed HeteroGraphKoopmanOperator "
                f"(node_types={list(self.node_types)!r}); use "
                "k_self_for(node_type) or "
                "typed_k_self_blocks(num_nodes_dict)"
            )
            raise ValueError(msg)
        return self._self.K

    @property
    def K_relations(self) -> tuple[Tensor, ...]:
        """Matrices of all relations, in the order of ``edge_types``.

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
        """Return the matrix ``K_r`` of one relation.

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
        """Self matrix ``K_self``, not the matrix of the network.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``. For the network use
            :meth:`effective_matrix`.

        Raises
        ------
        ValueError
            If there are several node types.
        """
        return self.K_self

    @property
    def K(self) -> Tensor:
        """Self matrix, the same as :attr:`K_self`.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``.

        Raises
        ------
        ValueError
            If there are several node types.
        """
        return self.K_self

    @all_or_nothing
    def set_dense_matrices(
        self,
        k_self: Tensor | Mapping[str, Tensor],
        k_relations: Sequence[Tensor],
        *,
        control_matrix: Tensor | None = None,
        bilinear_matrices: Tensor | None = None,
    ) -> None:
        """Overwrite the self, relation, and control matrices.

        Needs ``parameterization="dense"``.

        Parameters
        ----------
        k_self : Tensor or mapping of str to Tensor
            New ``K_self``. With several node types, a mapping from type to matrix.
        k_relations : sequence of Tensor
            New matrices ``K_r``, one per relation, with shape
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
            If the operator is not dense, relations share a basis (use
            :meth:`set_basis_factors`), the number of relations is wrong, a shape is
            wrong, a control matrix is missing, or ``k_self`` does not fit the node
            types.
        """
        if self.relation_tying == "basis":
            msg = (
                "set_dense_matrices is unsupported when "
                "relation_tying='basis'; use set_basis_factors(...) for "
                "V_b / a_{r,b}, and self_operator_for(...).set_dense_matrix(...) "
                "for K_self"
            )
            raise ValueError(msg)
        if len(k_relations) != self.num_relations:
            msg = (
                f"Expected {self.num_relations} relation matrices, "
                f"got {len(k_relations)}"
            )
            raise ValueError(msg)
        if self.is_typed:
            if not isinstance(k_self, Mapping):
                msg = (
                    "typed HeteroGraphKoopmanOperator.set_dense_matrices "
                    "requires a mapping node_type -> K_self^tau for node_types "
                    f"{list(self.node_types)!r}"
                )
                raise ValueError(msg)
            if set(k_self) != set(self.node_types):
                msg = (
                    "k_self keys must match node_types "
                    f"{list(self.node_types)!r}; got {sorted(k_self)!r}"
                )
                raise ValueError(msg)
            for name in self.node_types:
                self.self_operator_for(name).set_dense_matrix(
                    k_self[name],
                    control_matrix=None,
                )
        else:
            if isinstance(k_self, Mapping):
                msg = (
                    "multiplex HeteroGraphKoopmanOperator.set_dense_matrices "
                    "requires a single dense K_self tensor, not a mapping"
                )
                raise ValueError(msg)
            self._self.set_dense_matrix(
                k_self,
                control_matrix=control_matrix,
                bilinear_matrices=bilinear_matrices,
            )
        if self.is_rectangular:
            assert self.latent_dims is not None
            for relation_idx, k_rel in enumerate(k_relations):
                src, _rel, dst = self.edge_types[relation_idx]
                expected = (
                    self.latent_dims[src],
                    self.latent_dims[dst],
                )
                if tuple(k_rel.shape) != expected:
                    msg = (
                        f"k_relations[{relation_idx}] must have shape "
                        f"{expected} for edge {self.edge_types[relation_idx]!r} "
                        f"(Appendix B d_src×d_dst), got {tuple(k_rel.shape)}"
                    )
                    raise ValueError(msg)
                key = relation_factor_key(self.edge_types[relation_idx])
                with torch.no_grad():
                    self._rel_rect[key].copy_(k_rel)
            return
        for module, k_rel in zip(self._relation_modules(), k_relations, strict=True):
            module.set_dense_matrix(k_rel, control_matrix=None)

    @all_or_nothing
    def set_basis_factors(
        self,
        basis_matrices: Sequence[Tensor],
        coefficients: Tensor,
    ) -> None:
        """Overwrite the shared matrices and coefficients of ``relation_tying="basis"``.

        Parameters
        ----------
        basis_matrices : sequence of Tensor
            New matrices ``V_b``, ``basis_size`` of them, with shape
            ``(latent_dim, latent_dim)``.
        coefficients : Tensor
            New coefficients ``a_rb`` with shape ``(num_relations, basis_size)``.

        Raises
        ------
        ValueError
            If relations do not share a basis, the operator is not dense, or a shape is
            wrong.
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
        """Return the largest bound among the self and relation matrices.

        With a basis, the shared matrices ``V_b`` are used instead of ``K_r``. The
        network can be unstable even when this is below one. Use :meth:`spectral_radius`
        for the network.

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
        return self._bound_over_orbits(metric)

    def spectral_radius(
        self,
        edge_indices: Sequence[Tensor] | None = None,
        num_nodes: int | None = None,
        *,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Return the spectral radius of the network on a graph.

        Assembles the matrix of the network and computes all its eigenvalues.

        Parameters
        ----------
        edge_indices : sequence of Tensor or None
            One edge index per relation, required.
        num_nodes : int or None
            Number of nodes of all types together, required.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Scalar.

        Raises
        ------
        ValueError
            If ``edge_indices`` or ``num_nodes`` is missing.
        """
        if edge_indices is None or num_nodes is None:
            msg = (
                "HeteroGraphKoopmanOperator.spectral_radius requires "
                "edge_indices and num_nodes to return assembled ρ(K_eff); "
                "use bound_metric() for factor-level monitoring without "
                "topology"
            )
            raise ValueError(msg)
        effective = self.effective_matrix(
            edge_indices,
            num_nodes,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
        )
        return _linalg.eigvals(effective).abs().max().real

    def joint_bound_metric(
        self,
        edge_indices: Sequence[Tensor] | None = None,
        num_nodes: int | None = None,
        *,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Return the largest absolute row sum of the network matrix.

        It is an upper bound on the spectral radius
        (:func:`~koopman_graph.analysis.gershgorin_radius_bound`) and can be far above
        it. :meth:`spectral_radius` is exact.

        Parameters
        ----------
        edge_indices : sequence of Tensor or None
            One edge index per relation, required.
        num_nodes : int or None
            Number of nodes of all types together, required.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Scalar bound.

        Raises
        ------
        ValueError
            If ``edge_indices`` or ``num_nodes`` is missing.
        """
        if edge_indices is None or num_nodes is None:
            msg = (
                "HeteroGraphKoopmanOperator.joint_bound_metric requires "
                "edge_indices and num_nodes to assemble K_eff; use "
                "bound_metric() for factor-level monitoring without topology"
            )
            raise ValueError(msg)
        from koopman_graph.operators.joint_stability import gershgorin_radius_bound

        effective = self.effective_matrix(
            edge_indices,
            num_nodes,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
        )
        return gershgorin_radius_bound(effective)

    def factor_stability_certificate(self) -> StabilityCertificate | None:
        """Return the stability margin of the first self matrix, if it is guaranteed.

        It says nothing about the network; use :meth:`stability_certificate` for that.

        Returns
        -------
        StabilityCertificate or None
            Certificate for the first entry of ``node_types``, or ``None``.
        """
        return self._self_modules()[0].stability_certificate()

    def stability_certificate(
        self,
        edge_indices: Sequence[Tensor] | None = None,
        num_nodes: int | None = None,
        *,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
        kind: str = "gershgorin",
    ) -> JointStabilityCertificate:
        """Test the stability of the network on a graph.

        ``kind`` selects the bound on the spectral radius of the assembled matrix.
        ``"gershgorin"`` is the largest absolute row sum, which is cheap but can be far
        too large. ``"schur"`` computes the spectral radius itself, for up to 4096 rows.
        ``"lyapunov"`` also returns a Lyapunov matrix, for up to 64 rows.

        Parameters
        ----------
        edge_indices : sequence of Tensor or None
            One edge index per relation, required.
        num_nodes : int or None
            Number of nodes of all types together, required.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.
        kind : {"gershgorin", "schur", "lyapunov"}, optional
            How the bound is computed. Default is ``"gershgorin"``.

        Returns
        -------
        JointStabilityCertificate
            Bound on the spectral radius and the margin ``1 - bound``.

        Raises
        ------
        ValueError
            If ``edge_indices`` or ``num_nodes`` is missing, ``kind`` is unknown, or the
            matrix is too large for ``"schur"`` or ``"lyapunov"``.
        """
        from koopman_graph.operators.joint_stability import (
            JOINT_BOUND_KINDS,
            build_joint_stability_certificate,
            joint_certificate_from_assembled,
        )

        if kind not in JOINT_BOUND_KINDS:
            msg = f"kind must be one of {sorted(JOINT_BOUND_KINDS)}, got {kind!r}"
            raise ValueError(msg)
        if edge_indices is None or num_nodes is None:
            msg = (
                "HeteroGraphKoopmanOperator.stability_certificate requires "
                "edge_indices and num_nodes to assemble K_eff; use "
                "factor_stability_certificate() for factor-level margins"
            )
            raise ValueError(msg)
        if kind == "gershgorin":
            bound = self.joint_bound_metric(
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
            )
            return build_joint_stability_certificate(bound)
        effective = self.effective_matrix(
            edge_indices,
            num_nodes,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
        )
        return joint_certificate_from_assembled(effective, kind=kind)  # type: ignore[arg-type]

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

    def _sparse_relation_term(
        self,
        z: Tensor,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None],
    ) -> Tensor:
        """Return the coupling term ``sum_r (Â_r Z) @ K_r.T``.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(N, d)``.
        edge_indices : sequence of Tensor
            One edge index per relation.
        edge_weights : sequence of Tensor or None
            Edge weights of each relation.

        Returns
        -------
        Tensor
            Coupling term with shape ``(N, d)``.
        """
        contribution = z.new_zeros(z.shape)
        for relation_idx, edge_index in enumerate(edge_indices):
            aggregated = relation_normalized_adjacency_matvec(
                edge_index,
                z,
                edge_weight=edge_weights[relation_idx],
                num_nodes=z.size(0),
                normalization=self.normalization,
            )
            k_rel = self._assembled_relation_matrix(relation_idx)
            contribution = contribution + aggregated @ k_rel.transpose(-2, -1)
        return contribution

    def _typed_self_term(
        self,
        z: Tensor,
        counts: Mapping[str, int] | None,
    ) -> Tensor:
        """Multiply the states of each node type by its self matrix.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(N, d)``.
        counts : mapping of str to int or None
            Number of nodes of each type.

        Returns
        -------
        Tensor
            Product with the shape of ``z``.
        """
        assert counts is not None
        blocks: list[Tensor] = []
        cursor = 0
        for name in self.node_types:
            stop = cursor + int(counts[name])
            k_self = self.k_self_for(name)
            blocks.append(z[cursor:stop] @ k_self.transpose(-2, -1))
            cursor = stop
        return torch.cat(blocks, dim=0)

    def _relation_coupling_matrix(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """Assemble ``Σ_r Â_r ⊗ K_r``.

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
            If latent widths differ. Use :meth:`_rectangular_effective_matrix`.
        """
        if self.is_rectangular:
            msg = (
                "_relation_coupling_matrix is shared-d only; use "
                "_rectangular_effective_matrix for unequal d_τ"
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
            k_rel = self._assembled_relation_matrix(relation_idx)
            coupling = coupling + torch.kron(adj, k_rel)
        return coupling

    def _rectangular_effective_matrix(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None],
        num_nodes_dict: Mapping[str, int],
    ) -> Tensor:
        """Assemble the network matrix when latent widths differ.

        A relation from ``src`` to ``dst`` contributes the block ``Â_r ⊗ K_r.T``,
        because ``K_r`` acts without a transpose in the step.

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
            If the matrix of a node type does not fit its number of nodes and latent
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
        ref = self.k_self_for(self.node_types[0])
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
            block = torch.kron(identity, self.k_self_for(name))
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
            k_rel = self._assembled_relation_matrix(relation_idx)
            # Y = A X K_r corresponds to A ⊗ K_r.T acting on the stacked rows of X.
            coupling = torch.kron(
                adj_block,
                k_rel.transpose(-2, -1).contiguous(),
            )
            effective[slices[dst], slices[src]] = (
                effective[slices[dst], slices[src]] + coupling
            )
        return effective

    def _sparse_relation_term_rectangular(
        self,
        z_by_type: Mapping[str, Tensor],
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None],
        counts: Mapping[str, int],
    ) -> dict[str, Tensor]:
        """Return the coupling term when latent widths differ.

        Parameters
        ----------
        z_by_type : mapping of str to Tensor
            Latent states of each type, with shape ``(N_type, d_type)``.
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        edge_weights : sequence of Tensor or None
            Edge weights of each relation.
        counts : mapping of str to int
            Number of nodes of each type.

        Returns
        -------
        dict of str to Tensor
            Coupling term of each type.
        """
        assert self.latent_dims is not None
        offsets = node_type_offsets(self.node_types, counts)
        num_nodes = sum(counts.values())
        contribution = {
            name: z_by_type[name].new_zeros(z_by_type[name].shape)
            for name in self.node_types
        }
        for relation_idx, edge_index in enumerate(edge_indices):
            src, _rel, dst = self.edge_types[relation_idx]
            d_src = self.latent_dims[src]
            z_pad = z_by_type[src].new_zeros(num_nodes, d_src)
            src_start = offsets[src]
            z_pad[src_start : src_start + counts[src]] = z_by_type[src]
            aggregated = relation_normalized_adjacency_matvec(
                edge_index,
                z_pad,
                edge_weight=edge_weights[relation_idx],
                num_nodes=num_nodes,
                normalization=self.normalization,
            )
            k_rel = self._assembled_relation_matrix(relation_idx)
            # K_r has shape (d_src, d_dst), so the message is (Â Z_src) @ K_r.
            message = aggregated @ k_rel
            dst_start = offsets[dst]
            contribution[dst] = (
                contribution[dst] + message[dst_start : dst_start + counts[dst]]
            )
        return contribution

    def effective_matrix(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        edge_weights: Sequence[Tensor | None] | None = None,
        *,
        k_self: Tensor | None = None,
        k_self_blocks: Tensor | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Assemble the matrix of the whole network.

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
        k_self : Tensor or None, optional
            Matrix to use for every node in place of ``K_self``. Not available when
            latent widths differ.
        k_self_blocks : Tensor or None, optional
            One self matrix per node, with shape ``(N, d, d)``. Cannot be combined with
            ``k_self``, and not available when latent widths differ.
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
            ``num_nodes_dict`` is missing, or ``k_self`` and ``k_self_blocks`` do not
            apply.
        """
        if num_nodes < 1:
            msg = f"num_nodes must be positive, got {num_nodes}"
            raise ValueError(msg)
        if k_self is not None and k_self_blocks is not None:
            msg = "Pass at most one of k_self and k_self_blocks"
            raise ValueError(msg)
        indices, weights = self._resolve_relation_banks(edge_indices, edge_weights)
        if self.is_rectangular:
            if k_self is not None or k_self_blocks is not None:
                msg = (
                    "k_self / k_self_blocks overrides are unsupported for "
                    "rectangular HeteroGraphKoopmanOperator"
                )
                raise ValueError(msg)
            if num_nodes_dict is None:
                msg = (
                    "HeteroGraphKoopmanOperator.effective_matrix requires "
                    "num_nodes_dict when latent_dims is rectangular"
                )
                raise ValueError(msg)
            return self._rectangular_effective_matrix(
                indices,
                num_nodes,
                weights,
                num_nodes_dict,
            )
        if k_self is None and k_self_blocks is None and self._orbits_requested():
            if self.is_typed:
                self._require_num_nodes_dict(
                    num_nodes_dict,
                    num_nodes=num_nodes,
                    caller="HeteroGraphKoopmanOperator.effective_matrix",
                )
                assert num_nodes_dict is not None
                self.ensure_typed_orbit_binding(indices, num_nodes_dict)
            else:
                self.ensure_orbit_binding(
                    num_nodes,
                    edge_index=_union_relation_edge_index(indices),
                )
            k_self_blocks = self.tied_self_blocks(num_nodes)
        elif self.is_typed and k_self is None and k_self_blocks is None:
            self._require_num_nodes_dict(
                num_nodes_dict,
                num_nodes=num_nodes,
                caller="HeteroGraphKoopmanOperator.effective_matrix",
            )
            assert num_nodes_dict is not None
            k_self_blocks = self.typed_k_self_blocks(num_nodes_dict)
        if k_self is not None:
            self_matrix = k_self
        elif k_self_blocks is not None:
            self_matrix = k_self_blocks[0]
        else:
            self_matrix = self.K_self
        relation = self._relation_coupling_matrix(
            indices,
            num_nodes,
            weights,
            dtype=self_matrix.dtype,
            device=self_matrix.device,
        )
        if k_self_blocks is None:
            identity = torch.eye(
                num_nodes,
                dtype=self_matrix.dtype,
                device=self_matrix.device,
            )
            return torch.kron(identity, self_matrix) + relation

        expected = (num_nodes, self.latent_dim, self.latent_dim)
        if k_self_blocks.shape != expected:
            msg = (
                f"k_self_blocks must have shape {expected}, "
                f"got {tuple(k_self_blocks.shape)}"
            )
            raise ValueError(msg)
        self_blocks = torch.block_diag(*k_self_blocks.unbind(0))
        return self_blocks + relation

    def dense_effective_inverse(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        *,
        edge_weights: Sequence[Tensor | None] | None = None,
        k_self: Tensor | None = None,
        k_self_blocks: Tensor | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Assemble and invert the matrix of the whole network.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation.
        num_nodes : int
            Number of nodes of all types together.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        k_self : Tensor or None, optional
            Matrix to use for every node in place of ``K_self``.
        k_self_blocks : Tensor or None, optional
            One self matrix per node, with shape ``(N, d, d)``.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Inverse of :meth:`effective_matrix`, or the pseudo-inverse if it is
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
            edge_indices,
            num_nodes,
            edge_weights=edge_weights,
            k_self=k_self,
            k_self_blocks=k_self_blocks,
            num_nodes_dict=num_nodes_dict,
        )
        return dense_inverse_or_pinv(effective)

    def spectrum(
        self,
        edge_indices: Sequence[Tensor],
        num_nodes: int,
        *,
        edge_weights: Sequence[Tensor | None] | None = None,
        time_step: float = 1.0,
        num_nodes_dict: Mapping[str, int] | None = None,
        num_modes: int = DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES,
    ) -> KoopmanSpectrum:
        """Return the eigenvalues and modes of the network on a graph.

        With ``sparsity="distributed"`` only the ``num_modes`` eigenvalues of largest
        magnitude are computed, for a single node type.

        Parameters
        ----------
        edge_indices : sequence of Tensor
            One edge index per relation.
        num_nodes : int
            Number of nodes of all types together.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        time_step : float, optional
            Time between snapshots, used for growth rates and frequencies. Default is
            ``1.0``.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.
        num_modes : int, optional
            Number of eigenvalues for ``sparsity="distributed"``. Ignored otherwise.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues, modes, growth rates, and frequencies.

        Raises
        ------
        ValueError
            If ``sparsity="distributed"`` is used with several node types or node
            groups, or its
            iteration does not converge, or ``num_nodes_dict`` is missing.
        """
        if self.sparsity == "distributed":
            if self.uses_orbit_selves:
                msg = (
                    "HeteroGraphKoopmanOperator sparsity='distributed' spectrum does "
                    "not support node groups; use sparsity='dense'"
                )
                raise ValueError(msg)
            if self.is_typed or self.is_rectangular:
                msg = (
                    "HeteroGraphKoopmanOperator sparsity='distributed' "
                    "spectrum requires multiplex shared-d operators; use "
                    "sparsity='dense' for typed / rectangular spectra"
                )
                raise ValueError(msg)
            result = spectrum_k_eff_hetero(
                k_self=self.K_self,
                k_relations=list(self.K_relations),
                edge_indices=edge_indices,
                num_nodes=num_nodes,
                num_modes=num_modes,
                normalization=self.normalization,
                edge_weights=edge_weights,
            )
            return leading_spectrum(result, time_step)
        return compute_spectrum(
            self.effective_matrix(
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
            ),
            time_step,
        )

    def forward(
        self,
        z: Tensor,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None] | None = None,
        control: Tensor | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Advance node states by one step.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(num_nodes, latent_dim)``. When latent widths
            differ, a vector from :meth:`pack_typed_latents`.
        edge_indices : sequence of Tensor
            One edge index per relation, in the common node numbering.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If a shape or the number of relations is wrong, or ``num_nodes_dict`` or
            ``control`` is missing or does not apply.
        """
        if self.is_rectangular:
            if control is not None:
                msg = (
                    "control is unsupported for rectangular HeteroGraphKoopmanOperator"
                )
                raise ValueError(msg)
            if num_nodes_dict is None:
                msg = (
                    "HeteroGraphKoopmanOperator.forward requires "
                    "num_nodes_dict when latent_dims is rectangular"
                )
                raise ValueError(msg)
            if z.ndim != 1:
                msg = (
                    "rectangular HeteroGraphKoopmanOperator expects flat z "
                    f"with shape (Σ N_τ·d_τ,), got {tuple(z.shape)}; "
                    "use pack_typed_latents(...)"
                )
                raise ValueError(msg)
            indices, weights = self._resolve_relation_banks(
                edge_indices,
                edge_weights,
            )
            counts = self._validate_num_nodes_dict(num_nodes_dict)
            z_by_type = self.unpack_typed_latents(z, counts)
            next_by_type: dict[str, Tensor] = {}
            for name in self.node_types:
                k_self = self.k_self_for(name)
                next_by_type[name] = z_by_type[name] @ k_self.transpose(-2, -1)
            relation = self._sparse_relation_term_rectangular(
                z_by_type,
                indices,
                weights,
                counts,
            )
            for name in self.node_types:
                next_by_type[name] = next_by_type[name] + relation[name]
            return self.pack_typed_latents(next_by_type, counts)

        if z.ndim != 2:
            msg = (
                "HeteroGraphKoopmanOperator expects z with shape "
                f"(num_nodes, latent_dim), got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        if z.shape[-1] != self.latent_dim:
            msg = (
                f"Expected trailing dimension {self.latent_dim}, "
                f"got shape {tuple(z.shape)}"
            )
            raise ValueError(msg)
        indices, weights = self._resolve_relation_banks(edge_indices, edge_weights)
        counts = self._require_num_nodes_dict(
            num_nodes_dict,
            num_nodes=int(z.shape[0]),
            caller="HeteroGraphKoopmanOperator.forward",
        )
        if self.is_typed and self._orbits_requested():
            assert counts is not None
            self.ensure_typed_orbit_binding(indices, counts)
            self_term = self.apply_tied_self(z)
        elif self.is_typed:
            self_term = self._typed_self_term(z, counts)
        else:
            self.ensure_orbit_binding(
                z.shape[0],
                edge_index=_union_relation_edge_index(indices),
            )
            self_term = self.apply_tied_self(z)
        z_next = self_term + self._sparse_relation_term(
            z,
            indices,
            weights,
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
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        control: Tensor | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> Tensor:
        """Advance node states by one step, with process noise if it is attached.

        Parameters
        ----------
        z : Tensor
            Latent states, as in :meth:`forward`.
        delta_t : float or Tensor or None, optional
            Ignored in discrete time.
        edge_indices : sequence of Tensor or None, optional
            One edge index per relation, required.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        control : Tensor or None, optional
            Control for this step. Required when ``control_dim > 0``.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``edge_indices`` is missing.
        """
        from koopman_graph.operators.stochastic import maybe_apply_process_noise

        del delta_t  # discrete hetero advance ignores Δt
        if edge_indices is None:
            msg = "edge_indices is required for HeteroGraphKoopmanOperator.advance"
            raise ValueError(msg)
        return maybe_apply_process_noise(
            self.forward(
                z,
                edge_indices,
                edge_weights,
                control=control,
                num_nodes_dict=num_nodes_dict,
            ),
            self,
        )

    def _bilinear_self_factors(
        self,
        control: Tensor | None,
        num_nodes: int,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Return the self matrix, or matrices, with bilinear control included.

        Parameters
        ----------
        control : Tensor or None
            Control applied during the step.
        num_nodes : int
            Number of nodes ``N``.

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
        """Recover the previous node states.

        ``sparsity="dense"`` inverts the matrix of the network, so the result is exact;
        a singular matrix falls back to the pseudo-inverse. ``"block_diagonal"`` inverts
        the self matrices only, which is exact only without coupling. ``"distributed"``
        iterates without assembling the matrix, for a single node type and the same self
        matrix for all nodes.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step, as in :meth:`forward`.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Control applied during the forward step, with shape ``(control_dim,)`` or
            ``(num_nodes, control_dim)``.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse of the network matrix, for ``sparsity="dense"`` only.
        edge_indices : sequence of Tensor or None, optional
            One edge index per relation, required.
        edge_weights : sequence of Tensor or None, optional
            One tensor of edge weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes of each type. Required with several node types.

        Returns
        -------
        Tensor
            Previous latent states with the shape of ``z``.

        Raises
        ------
        ValueError
            If ``edge_indices`` or ``control`` is missing, a shape is wrong, an option
            is not supported by the chosen ``sparsity``, or the iteration of
            ``"distributed"`` does not converge.
        """
        from koopman_graph.operators.graph_inverse import (
            apply_self_inverse,
        )

        del delta_t
        if edge_indices is None:
            msg = (
                "edge_indices is required for "
                "HeteroGraphKoopmanOperator.inverse_advance"
            )
            raise ValueError(msg)
        if self.is_rectangular:
            if control is not None:
                msg = (
                    "control is unsupported for rectangular "
                    "HeteroGraphKoopmanOperator.inverse_advance"
                )
                raise ValueError(msg)
            if num_nodes_dict is None:
                msg = (
                    "HeteroGraphKoopmanOperator.inverse_advance requires "
                    "num_nodes_dict when latent_dims is rectangular"
                )
                raise ValueError(msg)
            if z.ndim != 1:
                msg = (
                    "rectangular inverse_advance expects flat z with shape "
                    f"(Σ N_τ·d_τ,), got {tuple(z.shape)}"
                )
                raise ValueError(msg)
            counts = self._validate_num_nodes_dict(num_nodes_dict)
            num_nodes = sum(counts.values())
            if inverse_matrix is None:
                inverse_matrix = self.dense_effective_inverse(
                    edge_indices,
                    num_nodes,
                    edge_weights=edge_weights,
                    num_nodes_dict=counts,
                )
            return inverse_matrix @ z

        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            msg = (
                "HeteroGraphKoopmanOperator.inverse_advance expects z with "
                f"shape (num_nodes, {self.latent_dim}), got {tuple(z.shape)}"
            )
            raise ValueError(msg)

        num_nodes = z.shape[0]
        counts = self._require_num_nodes_dict(
            num_nodes_dict,
            num_nodes=int(num_nodes),
            caller="HeteroGraphKoopmanOperator.inverse_advance",
        )

        adjusted = z
        if self.control_dim > 0:
            if control is None:
                msg = "control input is required when control_dim > 0"
                raise ValueError(msg)
            offset = self._self.control_term(control, num_nodes=z.shape[0])
            if control.ndim == 1:
                offset = broadcast_control_term(z, offset, latent_dim=self.latent_dim)
            adjusted = z - offset

        k_self_override, k_self_blocks = self._bilinear_self_factors(
            control,
            num_nodes,
        )
        if (
            k_self_blocks is None
            and k_self_override is None
            and self._orbits_requested()
        ):
            if self.is_typed:
                assert counts is not None
                self.ensure_typed_orbit_binding(edge_indices, counts)
            else:
                self.ensure_orbit_binding(
                    num_nodes,
                    edge_index=_union_relation_edge_index(edge_indices),
                )
            k_self_blocks = self.tied_self_blocks(num_nodes)
        elif self.is_typed and k_self_blocks is None:
            assert counts is not None
            k_self_blocks = self.typed_k_self_blocks(counts)

        if self.sparsity == "block_diagonal":
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is only supported for "
                    "HeteroGraphKoopmanOperator sparsity='dense'"
                )
                raise ValueError(msg)
            # This mode leaves out the relations.
            if k_self_blocks is not None:
                return apply_self_inverse(adjusted, k_self_blocks=k_self_blocks)
            return apply_self_inverse(
                adjusted,
                k_self=k_self_override if k_self_override is not None else self.K_self,
            )

        if self.sparsity == "distributed":
            if inverse_matrix is not None:
                msg = (
                    "inverse_matrix is only supported for "
                    "HeteroGraphKoopmanOperator sparsity='dense'"
                )
                raise ValueError(msg)
            if self.is_typed:
                msg = (
                    "HeteroGraphKoopmanOperator sparsity='distributed' "
                    "inverse requires multiplex shared-d operators; use "
                    "sparsity='dense' for typed operators"
                )
                raise ValueError(msg)
            if k_self_blocks is not None:
                msg = (
                    "HeteroGraphKoopmanOperator sparsity='distributed' "
                    "inverse requires a shared K_self (orbit ties / per-node "
                    "bilinear self blocks are unsupported); use "
                    "sparsity='dense' or 'block_diagonal'"
                )
                raise ValueError(msg)
            result = invert_k_eff_hetero(
                flatten_node_latents(adjusted),
                k_self=k_self_override if k_self_override is not None else self.K_self,
                k_relations=list(self.K_relations),
                edge_indices=edge_indices,
                num_nodes=num_nodes,
                normalization=self.normalization,
                edge_weights=edge_weights,
            )
            return unflatten_node_latents(
                result.solution,
                num_nodes=num_nodes,
                latent_dim=self.latent_dim,
            )

        if inverse_matrix is None:
            inverse_matrix = self.dense_effective_inverse(
                edge_indices,
                num_nodes,
                edge_weights=edge_weights,
                k_self=k_self_override,
                k_self_blocks=k_self_blocks,
            )

        flat = adjusted.reshape(-1)
        return (inverse_matrix @ flat).view_as(adjusted)
