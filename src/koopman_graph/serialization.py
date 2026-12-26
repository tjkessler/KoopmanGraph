"""Saving and loading of trained models.

Use :meth:`~koopman_graph.model.GraphKoopmanModel.save` and
:meth:`~koopman_graph.model.GraphKoopmanModel.load`, which call :func:`save_checkpoint`
and :func:`load_checkpoint`.

The default format ``"safetensors_v1"`` has three files: ``meta.json`` with the
versions, ``config.json`` with the settings of the model, and ``model.safetensors`` with
the weights. They are written to a directory, or to one archive if the name ends in
``.kgckpt`` or ``.zip``. Loading them cannot run code. The older format ``"legacy_pt"``
is a pickle file, which can, so load it only from sources you trust.

Not saved: custom operator classes (saving raises an error), custom lifting functions
(pass them again when loading), and data such as presence masks. ``format_version`` is
1. Files from development versions that lack required settings are refused; train and
save such models again.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping, Sequence
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save as safetensors_save_bytes
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from koopman_graph.data.graph_state import graph_dynamics_from_mapping
from koopman_graph.data.hetero_layout import validate_latent_dims
from koopman_graph.nn import (
    DEFAULT_TOPOLOGY_EMBEDDING_DIM,
    CellComplexGNNDecoder,
    CellComplexGNNEncoder,
    DelayEmbeddingEncoder,
    DiffConvDecoder,
    DiffConvEncoder,
    GATDecoder,
    GATEncoder,
    GNNDecoder,
    GNNEncoder,
    GraphTransformerDecoder,
    GraphTransformerEncoder,
    HypergraphDecoder,
    HypergraphEncoder,
    InvariantGeometryEncoder,
    RelGraphDecoder,
    RelGraphEncoder,
    SAGEDecoder,
    SAGEEncoder,
    SheafGNNDecoder,
    SheafGNNEncoder,
    SimplicialDecoder,
    SimplicialEncoder,
)
from koopman_graph.observables import (
    PHYSICS_POSITION,
    PhysicsLiftingFn,
    PhysicsPosition,
    resolve_physics_lifting_fn,
    resolve_physics_position,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GlobalLocalKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HodgeKoopmanOperator,
    HypergraphKoopmanOperator,
    KoopmanOperator,
    MixtureKoopmanOperator,
    ParametricKoopmanOperator,
    SwitchedKoopmanOperator,
    resolve_factory_stability_bound,
)
from koopman_graph.protocols import ModeShapeModel

FORMAT_VERSION = 1
_SAVE_HINT = (
    "Checkpoints cannot rebuild it; save model.state_dict() with torch.save and "
    "load it into a model built with the same arguments."
)
SUPPORTED_FORMAT_VERSIONS = frozenset({1})

CheckpointFormat = Literal["safetensors_v1", "legacy_pt"]
SAFE_CONTAINER = "safetensors_v1"
SAFE_META_FILENAME = "meta.json"
SAFE_CONFIG_FILENAME = "config.json"
SAFE_WEIGHTS_FILENAME = "model.safetensors"
SAFE_BUNDLE_SUFFIXES = frozenset({".kgckpt", ".zip"})
SAFE_ZIP_MEMBER_NAMES = frozenset(
    {
        SAFE_META_FILENAME,
        SAFE_CONFIG_FILENAME,
        SAFE_WEIGHTS_FILENAME,
    }
)

# Keys that every ``config.json`` has. Files without them are refused.
_FORMAT_1_REQUIRED_KEYS = frozenset(
    {
        "latent_dim",
        "time_step",
        "dynamics_mode",
        "koopman_kind",
        "koopman_init_mode",
        "koopman_init_scale",
        "koopman_parameterization",
        "koopman_max_spectral_radius",
        "control_dim",
        "control_mode",
        "bilinear_rank",
        "n_delays",
        "physics",
        "encoder",
        "decoder",
        "sparsity",
        "adjacency",
        "learn_topology",
        "topology_embedding_dim",
        "symmetry",
        "local_window",
        "local_rank",
        "local_hidden_dims",
    }
)

Decoder = (
    GNNDecoder
    | GATDecoder
    | SAGEDecoder
    | DiffConvDecoder
    | GraphTransformerDecoder
    | HypergraphDecoder
    | SimplicialDecoder
    | SheafGNNDecoder
    | CellComplexGNNDecoder
    | RelGraphDecoder
)
BaseEncoder = (
    GNNEncoder
    | GATEncoder
    | SAGEEncoder
    | DiffConvEncoder
    | GraphTransformerEncoder
    | HypergraphEncoder
    | SimplicialEncoder
    | SheafGNNEncoder
    | CellComplexGNNEncoder
    | InvariantGeometryEncoder
    | RelGraphEncoder
)
_SERIALIZABLE_KOOPMAN_TYPES = (
    KoopmanOperator,
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    HypergraphKoopmanOperator,
    GlobalLocalKoopmanOperator,
    ContinuousGraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    SwitchedKoopmanOperator,
    MixtureKoopmanOperator,
    HodgeKoopmanOperator,
    ParametricKoopmanOperator,
)
_RESERVED_KOOPMAN_KINDS: dict[str, str] = {}

_HETERO_REQUIRED_KEYS = frozenset(
    {
        "node_types",
        "edge_types",
        "relation_tying",
        "basis_size",
        "relation_normalization",
    }
)
_RELATION_NORMALIZATION_MODES = frozenset({"rgcn_in_degree", "random_walk"})
_RELATION_TYING_MODES = frozenset({"independent", "basis"})


_NETWORKED_ADJACENCY_KINDS = frozenset({"graph", "continuous_graph", "hodge"})
_GRAPH_ADJACENCY_MODES = frozenset({"symmetric", "random_walk", "dual_random_walk"})


def _require_format1_schema(config: dict[str, Any]) -> None:
    """Raise an error if required settings are missing.

    Parameters
    ----------
    config : dict
        Settings from a checkpoint.

    Raises
    ------
    ValueError
        If a required key is missing.
    """
    missing = sorted(_FORMAT_1_REQUIRED_KEYS - config.keys())
    if missing:
        msg = (
            "Deprecated checkpoint schema: missing required format_version 1 "
            f"fields: {', '.join(missing)}. Pre-1.0 checkpoints are not "
            "migrated; re-save the model with the current package or "
            "reconstruct the architecture explicitly."
        )
        raise ValueError(msg)


def _resolve_checkpoint_adjacency(
    adjacency: Any,
    *,
    koopman_kind: str,
) -> str:
    """Check the stored adjacency normalization.

    Parameters
    ----------
    adjacency : Any
        Stored value. ``None`` for operators that do not couple neighbors.
    koopman_kind : str
        Stored operator kind.

    Returns
    -------
    str
        Value for ``koopman_adjacency``. ``"symmetric"`` if the operator has none.

    Raises
    ------
    ValueError
        If the value does not fit the operator kind.
    """
    accepted = ", ".join(sorted(_GRAPH_ADJACENCY_MODES))
    if koopman_kind in _NETWORKED_ADJACENCY_KINDS:
        if adjacency is None:
            msg = (
                "Checkpoint config.adjacency is required for networked "
                f"koopman_kind={koopman_kind!r}; accepted values: "
                f"{{{accepted}}}"
            )
            raise ValueError(msg)
        if adjacency not in _GRAPH_ADJACENCY_MODES:
            msg = (
                "Checkpoint config.adjacency must be one of "
                f"{{{accepted}}}, got {adjacency!r}"
            )
            raise ValueError(msg)
        return str(adjacency)
    if adjacency is not None:
        msg = (
            "Checkpoint config.adjacency must be null for non-networked "
            f"koopman_kind={koopman_kind!r}, got {adjacency!r}"
        )
        raise ValueError(msg)
    return "symmetric"


def _migrate_config(config: dict[str, Any], *, format_version: int) -> dict[str, Any]:
    """Check the settings of a checkpoint.

    Parameters
    ----------
    config : dict
        Settings from a checkpoint.
    format_version : int
        Format version from the checkpoint.

    Returns
    -------
    dict
        Settings for :func:`reconstruct_model`.

    Raises
    ------
    ValueError
        If the version is not supported or a setting is missing or invalid.
    """
    if format_version == 1:
        _require_format1_schema(config)
        if config.get("koopman_kind") == "hetero_graph":
            _require_hetero_schema(config)
        return config

    msg = (
        f"No migration path for checkpoint format_version {format_version}; "
        f"supported versions: {sorted(SUPPORTED_FORMAT_VERSIONS)}"
    )
    raise ValueError(msg)


def _require_hetero_schema(config: dict[str, Any]) -> None:
    """Check the settings of an operator with several edge types.

    Parameters
    ----------
    config : dict
        Settings from a checkpoint.

    Raises
    ------
    ValueError
        If a setting is missing or invalid.
    """
    missing = sorted(_HETERO_REQUIRED_KEYS - config.keys())
    if missing:
        msg = (
            "Incomplete hetero checkpoint schema: missing required "
            f"fields: {', '.join(missing)}. Hetero checkpoints require "
            "node_types and edge_types; re-save with the current package."
        )
        raise ValueError(msg)

    node_types = config["node_types"]
    edge_types = config["edge_types"]
    if not isinstance(node_types, (list, tuple)) or not node_types:
        msg = "Checkpoint config.node_types must be a non-empty sequence of strings"
        raise ValueError(msg)
    if any(not isinstance(name, str) or not name for name in node_types):
        msg = "Checkpoint config.node_types entries must be non-empty strings"
        raise ValueError(msg)
    if not isinstance(edge_types, (list, tuple)) or not edge_types:
        msg = (
            "Checkpoint config.edge_types must be a non-empty sequence of "
            "(src, rel, dst) triples"
        )
        raise ValueError(msg)
    for entry in edge_types:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            msg = (
                "Checkpoint config.edge_types entries must be "
                f"(src, rel, dst) triples; got {entry!r}"
            )
            raise ValueError(msg)
        if any(not isinstance(part, str) or not part for part in entry):
            msg = "Checkpoint config.edge_types triples must use non-empty strings"
            raise ValueError(msg)

    relation_tying = config["relation_tying"]
    if relation_tying not in _RELATION_TYING_MODES:
        accepted = ", ".join(sorted(_RELATION_TYING_MODES))
        msg = (
            "Checkpoint config.relation_tying must be one of "
            f"{{{accepted}}}, got {relation_tying!r}"
        )
        raise ValueError(msg)
    basis_size = config["basis_size"]
    if relation_tying == "independent":
        if basis_size is not None:
            msg = (
                "Checkpoint config.basis_size must be null when "
                "relation_tying='independent'"
            )
            raise ValueError(msg)
    else:
        if not isinstance(basis_size, int) or isinstance(basis_size, bool):
            msg = (
                "Checkpoint config.basis_size must be a positive int when "
                f"relation_tying='basis'; got {basis_size!r}"
            )
            raise ValueError(msg)
        if basis_size < 1:
            msg = (
                "Checkpoint config.basis_size must be a positive int when "
                f"relation_tying='basis'; got {basis_size!r}"
            )
            raise ValueError(msg)

    relation_normalization = config["relation_normalization"]
    if relation_normalization not in _RELATION_NORMALIZATION_MODES:
        accepted = ", ".join(sorted(_RELATION_NORMALIZATION_MODES))
        msg = (
            "Checkpoint config.relation_normalization must be one of "
            f"{{{accepted}}}, got {relation_normalization!r}"
        )
        raise ValueError(msg)

    if "synthesize_reverse_relations" in config:
        flag = config["synthesize_reverse_relations"]
        if not isinstance(flag, bool):
            msg = (
                "Checkpoint config.synthesize_reverse_relations must be a "
                f"bool when present, got {flag!r}"
            )
            raise ValueError(msg)

    if "latent_dims" in config:
        latent_dims = config["latent_dims"]
        if not isinstance(latent_dims, dict):
            msg = (
                "Checkpoint config.latent_dims must be a mapping of node type "
                f"to positive int when present, got {type(latent_dims).__name__}"
            )
            raise ValueError(msg)
        try:
            validate_latent_dims(
                node_types,
                latent_dims,
                shared_latent_dim=int(config["latent_dim"]),
            )
        except ValueError as exc:
            msg = (
                f"Checkpoint config.latent_dims is incomplete or invalid: {exc}. "
                "Re-save with the current package (FORMAT_VERSION=1 additive "
                "latent_dims); shared-d checkpoints omit this key."
            )
            raise ValueError(msg) from exc

    encoder = config.get("encoder")
    if (
        isinstance(encoder, dict)
        and "normalization" in encoder
        and encoder["normalization"] != relation_normalization
    ):
        msg = (
            "Checkpoint config.relation_normalization "
            f"({relation_normalization!r}) must match "
            f"encoder.normalization ({encoder['normalization']!r})"
        )
        raise ValueError(msg)


def _state_dict_has_rectangular_hetero_markers(
    state_dict: dict[str, Any],
) -> bool:
    """Return whether the weights belong to node types with different widths.

    Parameters
    ----------
    state_dict : dict
        Weights from a checkpoint.

    Returns
    -------
    bool
        ``True`` if they do.
    """
    for key in state_dict:
        if key.startswith("koopman._rel_rect."):
            return True
        if ".type_latent." in key or ".type_latent_in." in key:
            return True
    return False


def _validate_hetero_latent_dims_vs_state(
    config: dict[str, Any],
    state_dict: dict[str, Any],
) -> None:
    """Check that the latent widths per node type match the weights.

    Parameters
    ----------
    config : dict
        Settings from a checkpoint.
    state_dict : dict
        Weights from a checkpoint.

    Raises
    ------
    ValueError
        If ``latent_dims`` is missing or does not match the shapes of the weights.
    """
    has_rect = _state_dict_has_rectangular_hetero_markers(state_dict)
    latent_dims = config.get("latent_dims")
    if has_rect and latent_dims is None:
        msg = (
            "Checkpoint state_dict contains rectangular hetero factors "
            "(_rel_rect / type_latent*) but config.latent_dims is missing; "
            "re-save with the current package (FORMAT_VERSION=1 additive "
            "latent_dims). Rectangular mode is never inferred from weights alone."
        )
        raise ValueError(msg)
    if latent_dims is None:
        return

    validated = validate_latent_dims(
        config["node_types"],
        latent_dims,
        shared_latent_dim=int(config["latent_dim"]),
    )
    assert validated is not None
    is_rectangular = any(
        width != int(config["latent_dim"]) for width in validated.values()
    )
    if is_rectangular and not any(
        key.startswith("koopman._rel_rect.") for key in state_dict
    ):
        msg = (
            "Checkpoint config.latent_dims implies rectangular relation "
            "factors but state_dict has no koopman._rel_rect.* keys; "
            "re-save with the current package."
        )
        raise ValueError(msg)

    for name, width in validated.items():
        self_key = f"koopman._selves.{name}.K"
        if self_key not in state_dict:
            continue
        shape = tuple(state_dict[self_key].shape)
        expected = (int(width), int(width))
        if shape != expected:
            msg = (
                f"Checkpoint state_dict[{self_key!r}] has shape {shape} but "
                f"config.latent_dims[{name!r}]={width} expects {expected}; "
                "re-save with matching latent_dims / factors."
            )
            raise ValueError(msg)


def _parse_symmetry_config(
    symmetry: Any,
) -> tuple[list[list[int]] | None, bool, str, str | None]:
    """Read the settings for nodes that share matrices.

    Parameters
    ----------
    symmetry : Any
        Stored settings, or ``None``.

    Returns
    -------
    tuple
        ``(orbit_partition, auto_orbits, orbit_method, koopman_symmetry)``, the
        arguments of the model.

    Raises
    ------
    ValueError
        If a setting is invalid.
    """
    if symmetry is None:
        return None, False, "auto", None
    if not isinstance(symmetry, dict):
        msg = f"symmetry config must be a dict or None, got {type(symmetry).__name__}"
        raise ValueError(msg)
    mode = symmetry.get("symmetry")
    if mode is not None and mode not in {"orbit", "isotypic"}:
        msg = f"symmetry.symmetry must be 'orbit', 'isotypic', or absent, got {mode!r}"
        raise ValueError(msg)
    koopman_symmetry = "isotypic" if mode == "isotypic" else None
    auto_orbits = bool(symmetry.get("auto_orbits", False))
    method = symmetry.get("method", "auto")
    if koopman_symmetry == "isotypic":
        method = "exact"
        auto_orbits = False
    if method not in {"auto", "exact"}:
        msg = f"symmetry.method must be 'auto' or 'exact', got {method!r}"
        raise ValueError(msg)
    raw_partition = symmetry.get("orbit_partition")
    if raw_partition is None:
        return None, auto_orbits, method, koopman_symmetry
    if not isinstance(raw_partition, (list, tuple)):
        msg = "symmetry.orbit_partition must be a sequence of orbits or None"
        raise ValueError(msg)
    partition: list[list[int]] = []
    for orbit in raw_partition:
        if not isinstance(orbit, (list, tuple)):
            msg = "each symmetry.orbit_partition orbit must be a sequence of ints"
            raise ValueError(msg)
        partition.append([int(node) for node in orbit])
    return partition, auto_orbits, method, koopman_symmetry


def _package_version() -> str:
    """Return the version of the installed package.

    Returns
    -------
    str
        The version, or ``"0.0.0"`` if the package is not installed.
    """
    try:
        return version("koopman-graph")
    except PackageNotFoundError:
        return "0.0.0"


_SUPPORTED_ENCODER_TYPES: dict[str, type[BaseEncoder]] = {
    "gcn": GNNEncoder,
    "gat": GATEncoder,
    "sage": SAGEEncoder,
    "diffconv": DiffConvEncoder,
    "transformer": GraphTransformerEncoder,
    "hyper_enc": HypergraphEncoder,
    "sim_enc": SimplicialEncoder,
    "sheaf_enc": SheafGNNEncoder,
    "cell_enc": CellComplexGNNEncoder,
    "inv_geom_enc": InvariantGeometryEncoder,
    "relgraph_enc": RelGraphEncoder,
}

_SUPPORTED_DECODER_TYPES: dict[str, type[Decoder]] = {
    "gcn": GNNDecoder,
    "gat": GATDecoder,
    "sage": SAGEDecoder,
    "diffconv": DiffConvDecoder,
    "transformer": GraphTransformerDecoder,
    "hyper_dec": HypergraphDecoder,
    "sim_dec": SimplicialDecoder,
    "sheaf_dec": SheafGNNDecoder,
    "cell_dec": CellComplexGNNDecoder,
    "relgraph_dec": RelGraphDecoder,
}


def _encoder_type(encoder: BaseEncoder) -> str:
    """Return the name under which an encoder is stored.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.

    Returns
    -------
    str
        The name, for example ``"gcn"``.

    Raises
    ------
    TypeError
        If this class of encoder cannot be saved.
    """
    _reject_custom_subclass(encoder)
    if isinstance(encoder, GraphTransformerEncoder):
        return "transformer"
    if isinstance(encoder, DiffConvEncoder):
        return "diffconv"
    if isinstance(encoder, SAGEEncoder):
        return "sage"
    if isinstance(encoder, GATEncoder):
        return "gat"
    if isinstance(encoder, GNNEncoder):
        return "gcn"
    if isinstance(encoder, HypergraphEncoder):
        return "hyper_enc"
    if isinstance(encoder, SimplicialEncoder):
        return "sim_enc"
    if isinstance(encoder, SheafGNNEncoder):
        return "sheaf_enc"
    if isinstance(encoder, CellComplexGNNEncoder):
        return "cell_enc"
    if isinstance(encoder, InvariantGeometryEncoder):
        return "inv_geom_enc"
    if isinstance(encoder, RelGraphEncoder):
        return "relgraph_enc"
    msg = f"Unsupported encoder type: {type(encoder).__name__}. {_SAVE_HINT}"
    raise TypeError(msg)


def _unwrap_base_encoder(
    encoder: nn.Module,
) -> tuple[BaseEncoder, int]:
    """Return the encoder without a delay wrapper, and the number of delays.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.

    Returns
    -------
    base_encoder : nn.Module
        The inner encoder.
    n_delays : int
        Number of snapshots the encoder sees, ``1`` without a wrapper.

    Raises
    ------
    TypeError
        If checkpoints do not support the type of ``encoder`` or of the encoder inside a
        delay wrapper.
    """
    if isinstance(encoder, DelayEmbeddingEncoder):
        base = encoder.base_encoder
        if not isinstance(
            base,
            (
                GNNEncoder,
                GATEncoder,
                SAGEEncoder,
                DiffConvEncoder,
                GraphTransformerEncoder,
            ),
        ):
            msg = (
                "DelayEmbeddingEncoder.base_encoder must be GNNEncoder, "
                "GATEncoder, SAGEEncoder, DiffConvEncoder, or "
                "GraphTransformerEncoder for "
                f"checkpoints; got {type(base).__name__}"
            )
            raise TypeError(msg)
        return base, encoder.n_delays
    if isinstance(
        encoder,
        (
            GNNEncoder,
            GATEncoder,
            SAGEEncoder,
            DiffConvEncoder,
            GraphTransformerEncoder,
            HypergraphEncoder,
            SimplicialEncoder,
            SheafGNNEncoder,
            CellComplexGNNEncoder,
            InvariantGeometryEncoder,
            RelGraphEncoder,
        ),
    ):
        return encoder, 1
    msg = f"Unsupported encoder type: {type(encoder).__name__}. {_SAVE_HINT}"
    raise TypeError(msg)


def _decoder_type(decoder: Decoder) -> str:
    """Return the name under which a decoder is stored.

    Parameters
    ----------
    decoder : nn.Module
        Decoder of the model.

    Returns
    -------
    str
        The name, for example ``"gcn"``.

    Raises
    ------
    TypeError
        If this class of decoder cannot be saved.
    """
    _reject_custom_subclass(decoder)
    if isinstance(decoder, GraphTransformerDecoder):
        return "transformer"
    if isinstance(decoder, DiffConvDecoder):
        return "diffconv"
    if isinstance(decoder, SAGEDecoder):
        return "sage"
    if isinstance(decoder, GATDecoder):
        return "gat"
    if isinstance(decoder, GNNDecoder):
        return "gcn"
    if isinstance(decoder, HypergraphDecoder):
        return "hyper_dec"
    if isinstance(decoder, SimplicialDecoder):
        return "sim_dec"
    if isinstance(decoder, SheafGNNDecoder):
        return "sheaf_dec"
    if isinstance(decoder, CellComplexGNNDecoder):
        return "cell_dec"
    if isinstance(decoder, RelGraphDecoder):
        return "relgraph_dec"
    msg = f"Unsupported decoder type: {type(decoder).__name__}. {_SAVE_HINT}"
    raise TypeError(msg)


def _reject_custom_subclass(part: object) -> None:
    """Raise an error for a user's subclass of a built-in class.

    It would be loaded as the built-in class, without its changes.

    Parameters
    ----------
    part : object
        Encoder, decoder, or operator of the model.

    Raises
    ------
    TypeError
        If the class inherits from one in :mod:`koopman_graph` but is not in it.
    """
    cls, *bases = type(part).__mro__
    builtin = [base for base in bases if base.__module__.startswith("koopman_graph.")]
    if builtin and not cls.__module__.startswith("koopman_graph."):
        msg = (
            f"Unsupported custom class {cls.__name__}: it would be loaded as "
            f"{builtin[0].__name__}. {_SAVE_HINT}"
        )
        raise TypeError(msg)


def _require_serializable_koopman(model: ModeShapeModel) -> None:
    """Raise an error if the operator is a custom class.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model to save.

    Raises
    ------
    TypeError
        If the operator is not one of the built-in classes in
        :mod:`koopman_graph.operators`, uses ``adjacency="laplacian"``, or is a
        switched or mixture operator with more than two matrices.
    """
    _reject_custom_subclass(model.koopman)
    if (
        isinstance(model.koopman, (SwitchedKoopmanOperator, MixtureKoopmanOperator))
        and model.koopman.num_modes != 2
    ):
        msg = (
            f"Checkpoints store {type(model.koopman).__name__} with two matrices only, "
            f"got {model.koopman.num_modes}. {_SAVE_HINT}"
        )
        raise TypeError(msg)
    if getattr(model.koopman, "adjacency", None) == "laplacian" and not isinstance(
        model.koopman, HodgeKoopmanOperator
    ):
        kind = type(model.koopman).__name__
        msg = f"Checkpoints cannot store {kind}(adjacency='laplacian'). "
        if isinstance(model.koopman, ContinuousGraphKoopmanOperator):
            msg += _SAVE_HINT
        else:
            msg += (
                "On an undirected graph, koopman='hodge' takes the same step and can "
                "be saved."
            )
        raise TypeError(msg)
    if isinstance(model.koopman, _SERIALIZABLE_KOOPMAN_TYPES):
        return
    if isinstance(model.koopman, ContinuousHeteroGraphKoopmanOperator):
        msg = f"Unsupported operator type: continuous hetero_graph. {_SAVE_HINT}"
        raise TypeError(msg)
    msg = (
        "Checkpoint serialization supports only built-in KoopmanOperator, "
        "ContinuousKoopmanOperator, GraphKoopmanOperator, "
        "HypergraphKoopmanOperator, GlobalLocalKoopmanOperator, "
        "ContinuousGraphKoopmanOperator, HeteroGraphKoopmanOperator, "
        "SwitchedKoopmanOperator, MixtureKoopmanOperator, "
        "ParametricKoopmanOperator, and HodgeKoopmanOperator "
        "instances. Custom injected operators are not round-trippable; "
        "save the operator state separately or reconstruct the model with "
        f"koopman=... after load. Got {type(model.koopman).__name__}."
    )
    raise TypeError(msg)


def _operator_bound_num_nodes(model: ModeShapeModel) -> int | None:
    """Return the number of nodes to which a model is tied, if any.

    Parameters
    ----------
    model : ModeShapeModel
        The model.

    Returns
    -------
    int or None
        Number of nodes, or ``None`` if the model works on graphs of any size.
    """
    koopman = getattr(model, "koopman", None)
    node_orbit = getattr(koopman, "_node_orbit", None)
    if node_orbit is not None:
        return int(node_orbit.numel())
    adaptive = getattr(model, "adaptive_topology", None)
    if adaptive is not None and getattr(adaptive, "num_nodes", None) is not None:
        return int(adaptive.num_nodes)
    return None


def _coerce_checkpoint_entity_ids(
    raw: object,
) -> tuple[str | int, ...] | None:
    """Check stored node names.

    Parameters
    ----------
    raw : object
        Stored value.

    Returns
    -------
    tuple of str or int, or None
        The names.

    Raises
    ------
    ValueError
        If the value is not a non-empty list of strings or integers.
    """
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        msg = (
            "Checkpoint config.entity_ids must be a list of str/int or null; "
            f"got {type(raw).__name__}. Re-save with the current package."
        )
        raise ValueError(msg)
    if len(raw) < 1:
        msg = "Checkpoint config.entity_ids must be non-empty when provided"
        raise ValueError(msg)
    ids: list[str | int] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            msg = (
                "Checkpoint config.entity_ids entries must be str or int; "
                f"index {idx} has type {type(item).__name__}. Re-save with "
                "the current package."
            )
            raise ValueError(msg)
        ids.append(item)
    return tuple(ids)


def _reject_entity_ids_length_mismatch(
    model: ModeShapeModel,
    entity_ids: Sequence[str | int],
) -> None:
    """Raise an error if the number of node names does not match the model.

    Parameters
    ----------
    model : ModeShapeModel
        Model that may be tied to a number of nodes.
    entity_ids : sequence of str or int
        Node names.

    Raises
    ------
    ValueError
        If the numbers differ.
    """
    bound = _operator_bound_num_nodes(model)
    if bound is None:
        return
    if len(entity_ids) == bound:
        return
    msg = (
        f"Checkpoint entity_ids length ({len(entity_ids)}) disagrees with "
        f"operator N_max ({bound}); re-save with matching entity_ids or "
        "rebuild the model. Presence mask tensors are sequence data and are "
        "not stored in checkpoints."
    )
    raise ValueError(msg)


def _apply_churn_contract_from_config(
    model: ModeShapeModel,
    config: dict[str, Any],
) -> None:
    """Restore what is known about nodes that appear and disappear.

    Missing settings mean that all nodes are always present.

    Parameters
    ----------
    model : ModeShapeModel
        Model that receives the settings.
    config : dict
        Settings from a checkpoint.

    Raises
    ------
    ValueError
        If the node names are invalid or do not match the model.
    """
    allow = bool(config.get("allow_node_churn", False))
    has_presence = bool(config.get("has_presence_masks", False))
    entity_ids = _coerce_checkpoint_entity_ids(config.get("entity_ids"))
    if entity_ids is not None:
        _reject_entity_ids_length_mismatch(model, entity_ids)
    model._allow_node_churn = allow  # type: ignore[attr-defined]
    model._has_presence_masks = has_presence  # type: ignore[attr-defined]
    model._entity_ids = entity_ids  # type: ignore[attr-defined]


def build_model_config(model: ModeShapeModel) -> dict[str, Any]:
    """Return the settings of a model as a dictionary for JSON.

    Parameters
    ----------
    model : ModeShapeModel
        The model.

    Returns
    -------
    dict
        Everything needed to build the model again, except the weights and a custom
        ``physics_lifting_fn``.

    Raises
    ------
    TypeError
        If the encoder, decoder, or operator is a custom class, or the operator is a
        :class:`~koopman_graph.GraphKoopmanOperator` with ``adjacency="laplacian"``.
    ValueError
        If the node names do not match the model.
    """
    _require_serializable_koopman(model)
    encoder, n_delays = _unwrap_base_encoder(model.encoder)
    decoder = model.decoder
    encoder_config: dict[str, Any] = {
        "type": _encoder_type(encoder),
        "in_channels": encoder.in_channels,
        "hidden_channels": encoder.hidden_channels,
        "latent_dim": encoder.latent_dim,
        "num_layers": encoder.num_layers,
        "activation": encoder.activation_name,
    }
    if isinstance(encoder, (GATEncoder, GraphTransformerEncoder)):
        encoder_config["heads"] = encoder.heads
        encoder_config["dropout"] = encoder.dropout
    if isinstance(encoder, GraphTransformerEncoder):
        encoder_config["edge_dim"] = encoder.edge_dim
    if isinstance(encoder, DiffConvEncoder):
        encoder_config["diffusion_steps"] = encoder.diffusion_steps
    if isinstance(
        encoder,
        (
            GNNEncoder,
            GATEncoder,
            HypergraphEncoder,
            SimplicialEncoder,
            SheafGNNEncoder,
            CellComplexGNNEncoder,
            InvariantGeometryEncoder,
        ),
    ):
        encoder_config["root_weight"] = encoder.root_weight
    if isinstance(encoder, SimplicialEncoder):
        encoder_config["residual"] = encoder.residual
    if isinstance(encoder, SheafGNNEncoder):
        encoder_config["residual"] = encoder.residual
        encoder_config["restriction_maps"] = encoder.restriction_maps
    if isinstance(encoder, CellComplexGNNEncoder):
        encoder_config["residual"] = encoder.residual
    if isinstance(encoder, RelGraphEncoder):
        encoder_config["num_relations"] = encoder.num_relations
        encoder_config["normalization"] = encoder.normalization
        encoder_config["root_weight"] = encoder.root_weight
        if encoder.node_types is not None:
            encoder_config["node_types"] = list(encoder.node_types)
        if encoder.edge_types is not None:
            encoder_config["edge_types"] = [
                list(triple) for triple in encoder.edge_types
            ]

    decoder_config: dict[str, Any] = {
        "type": _decoder_type(decoder),
        "latent_dim": decoder.latent_dim,
        "hidden_channels": decoder.hidden_channels,
        "out_channels": decoder.out_channels,
        "num_layers": decoder.num_layers,
        "activation": decoder.activation_name,
    }
    if isinstance(decoder, (GATDecoder, GraphTransformerDecoder)):
        decoder_config["heads"] = decoder.heads
        decoder_config["dropout"] = decoder.dropout
    if isinstance(decoder, GraphTransformerDecoder):
        decoder_config["edge_dim"] = decoder.edge_dim
    if isinstance(decoder, DiffConvDecoder):
        decoder_config["diffusion_steps"] = decoder.diffusion_steps
    if isinstance(
        decoder,
        (
            GNNDecoder,
            GATDecoder,
            HypergraphDecoder,
            SimplicialDecoder,
            SheafGNNDecoder,
            CellComplexGNNDecoder,
        ),
    ):
        decoder_config["root_weight"] = decoder.root_weight
    if isinstance(decoder, SimplicialDecoder):
        decoder_config["residual"] = decoder.residual
    if isinstance(decoder, SheafGNNDecoder):
        decoder_config["residual"] = decoder.residual
        decoder_config["restriction_maps"] = decoder.restriction_maps
    if isinstance(decoder, CellComplexGNNDecoder):
        decoder_config["residual"] = decoder.residual
    if isinstance(decoder, RelGraphDecoder):
        decoder_config["num_relations"] = decoder.num_relations
        decoder_config["normalization"] = decoder.normalization
        decoder_config["root_weight"] = decoder.root_weight
        if decoder.node_types is not None:
            decoder_config["node_types"] = list(decoder.node_types)
        if decoder.edge_types is not None:
            decoder_config["edge_types"] = [
                list(triple) for triple in decoder.edge_types
            ]

    physics_config: dict[str, Any] | None = None
    if model.physics_dim > 0:
        physics_config = {
            "dim": model.physics_dim,
            "preset": model.physics_preset,
            "position": model.physics_position,
        }

    sparsity = getattr(model.koopman, "sparsity", "dense")
    adjacency = getattr(model.koopman, "adjacency", None)
    incidence_mode = getattr(model.koopman, "incidence_mode", None)
    config: dict[str, Any] = {
        "latent_dim": model.latent_dim,
        "time_step": model.time_step,
        "dynamics_mode": model.dynamics_mode,
        "koopman_kind": getattr(model, "koopman_kind", "pernode"),
        "koopman_init_mode": model.koopman.init_mode,
        "koopman_init_scale": model.koopman.init_scale,
        "koopman_parameterization": model.koopman.parameterization,
        "koopman_max_spectral_radius": resolve_factory_stability_bound(
            model.koopman,
            dynamics_mode=model.dynamics_mode,
        ),
        "koopman_auxiliary_hidden_dims": (
            list(model.koopman.auxiliary_hidden_dims)
            if isinstance(model.koopman, ContinuousKoopmanOperator)
            and model.koopman.parameterization == "auxiliary_spectral"
            else None
        ),
        "local_window": (
            int(model.koopman.local_window)
            if isinstance(
                model.koopman,
                (GlobalLocalKoopmanOperator, MixtureKoopmanOperator),
            )
            else None
        ),
        "local_rank": (
            int(model.koopman.local_rank)
            if isinstance(model.koopman, GlobalLocalKoopmanOperator)
            else None
        ),
        "local_hidden_dims": (
            list(model.koopman.local_hidden_dims)
            if isinstance(model.koopman, GlobalLocalKoopmanOperator)
            else None
        ),
        "control_dim": model.control_dim,
        "control_mode": getattr(model, "control_mode", "additive"),
        "bilinear_rank": getattr(model, "bilinear_rank", None),
        "n_delays": n_delays,
        "physics": physics_config,
        "encoder": encoder_config,
        "decoder": decoder_config,
        "sparsity": sparsity,
        "adjacency": adjacency,
        "filter_degree": (
            int(model.koopman.filter_degree)
            if isinstance(model.koopman, GraphKoopmanOperator)
            else None
        ),
        "hypergraph_incidence_mode": (
            str(incidence_mode)
            if isinstance(model.koopman, HypergraphKoopmanOperator)
            else None
        ),
        "learn_topology": getattr(model, "learn_topology", None),
        "topology_embedding_dim": (
            int(model.topology_embedding_dim)
            if getattr(model, "learn_topology", None) is not None
            else None
        ),
        "graph_dynamics": (
            model.graph_dynamics.to_mapping()
            if getattr(model, "graph_dynamics", None) is not None
            else None
        ),
        "symmetry": (
            model.koopman.symmetry_config()
            if hasattr(model.koopman, "symmetry_config")
            else None
        ),
        "allow_node_churn": bool(getattr(model, "allow_node_churn", False)),
        "has_presence_masks": bool(getattr(model, "has_presence_masks", False)),
        "koopman_num_modes": (
            int(model.koopman.num_modes)
            if isinstance(model.koopman, ParametricKoopmanOperator)
            else None
        ),
        "koopman_parameter_dim": (
            int(model.koopman.parameter_dim)
            if isinstance(model.koopman, ParametricKoopmanOperator)
            else None
        ),
        "koopman_weight_kind": (
            str(model.koopman.weight_kind)
            if isinstance(model.koopman, ParametricKoopmanOperator)
            else None
        ),
    }
    entity_ids = getattr(model, "entity_ids", None)
    if entity_ids is not None:
        config["entity_ids"] = list(entity_ids)
        _reject_entity_ids_length_mismatch(model, entity_ids)
    if isinstance(model.koopman, HeteroGraphKoopmanOperator):
        config["node_types"] = list(model.koopman.node_types)
        config["edge_types"] = [list(triple) for triple in model.koopman.edge_types]
        config["relation_tying"] = model.koopman.relation_tying
        config["basis_size"] = model.koopman.basis_size
        config["relation_normalization"] = model.koopman.normalization
        config["synthesize_reverse_relations"] = bool(
            getattr(model, "synthesize_reverse_relations", False)
        )
        config["adjacency"] = None
        if model.koopman.latent_dims is not None:
            config["latent_dims"] = dict(model.koopman.latent_dims)
    return config


def _build_encoder(
    config: dict[str, Any],
    *,
    latent_dims: dict[str, int] | None = None,
) -> BaseEncoder:
    """Create an encoder from stored settings.

    Parameters
    ----------
    config : dict
        Settings of the encoder.
    latent_dims : dict of str to int or None
        Latent width per node type.

    Returns
    -------
    nn.Module
        Encoder with new weights.

    Raises
    ------
    ValueError
        If the stored encoder type is not supported.
    """
    encoder_type = config["type"]
    encoder_cls = _SUPPORTED_ENCODER_TYPES.get(encoder_type)
    if encoder_cls is None:
        msg = f"Unsupported encoder type in checkpoint: {encoder_type!r}"
        raise ValueError(msg)

    common_kwargs = {
        "in_channels": config["in_channels"],
        "hidden_channels": config["hidden_channels"],
        "latent_dim": config["latent_dim"],
        "num_layers": config["num_layers"],
        "activation": config["activation"],
    }
    # Files from release 0.16 or earlier have no such weights.
    root_weight = bool(config.get("root_weight", False))
    if encoder_type == "gat":
        return GATEncoder(
            **common_kwargs,
            root_weight=root_weight,
            heads=config.get("heads", 1),
            dropout=config.get("dropout", 0.0),
        )
    if encoder_type == "transformer":
        return GraphTransformerEncoder(
            **common_kwargs,
            heads=config.get("heads", 1),
            dropout=config.get("dropout", 0.0),
            edge_dim=config.get("edge_dim"),
        )
    if encoder_type == "sage":
        return SAGEEncoder(**common_kwargs)
    if encoder_type == "diffconv":
        return DiffConvEncoder(
            **common_kwargs,
            diffusion_steps=config.get("diffusion_steps", 2),
        )
    if encoder_type == "hyper_enc":
        return HypergraphEncoder(**common_kwargs, root_weight=root_weight)
    if encoder_type == "sim_enc":
        return SimplicialEncoder(
            **common_kwargs,
            root_weight=root_weight,
            residual=config.get("residual", False),
        )
    if encoder_type == "sheaf_enc":
        return SheafGNNEncoder(
            **common_kwargs,
            root_weight=root_weight,
            residual=config.get("residual", False),
            restriction_maps=config.get("restriction_maps", "diagonal"),
        )
    if encoder_type == "cell_enc":
        return CellComplexGNNEncoder(
            **common_kwargs,
            root_weight=root_weight,
            residual=config.get("residual", False),
        )
    if encoder_type == "inv_geom_enc":
        return InvariantGeometryEncoder(**common_kwargs, root_weight=root_weight)
    if encoder_type == "relgraph_enc":
        return RelGraphEncoder(
            **common_kwargs,
            num_relations=config["num_relations"],
            normalization=config.get("normalization", "rgcn_in_degree"),
            root_weight=config.get("root_weight", True),
            node_types=config.get("node_types"),
            edge_types=config.get("edge_types"),
            latent_dims=latent_dims,
        )
    return GNNEncoder(**common_kwargs, root_weight=root_weight)


def _build_decoder(
    config: dict[str, Any],
    *,
    latent_dims: dict[str, int] | None = None,
) -> Decoder:
    """Create a decoder from stored settings.

    Parameters
    ----------
    config : dict
        Settings of the decoder.
    latent_dims : dict of str to int or None
        Latent width per node type.

    Returns
    -------
    nn.Module
        Decoder with new weights.

    Raises
    ------
    ValueError
        If the stored decoder type is not supported.
    """
    decoder_type = config.get("type", "gcn")
    decoder_cls = _SUPPORTED_DECODER_TYPES.get(decoder_type)
    if decoder_cls is None:
        msg = f"Unsupported decoder type in checkpoint: {decoder_type!r}"
        raise ValueError(msg)

    common_kwargs = {
        "latent_dim": config["latent_dim"],
        "hidden_channels": config["hidden_channels"],
        "out_channels": config["out_channels"],
        "num_layers": config["num_layers"],
        "activation": config["activation"],
    }
    # Files from release 0.16 or earlier have no such weights.
    root_weight = bool(config.get("root_weight", False))
    if decoder_type == "gat":
        return GATDecoder(
            **common_kwargs,
            root_weight=root_weight,
            heads=config.get("heads", 1),
            dropout=config.get("dropout", 0.0),
        )
    if decoder_type == "transformer":
        return GraphTransformerDecoder(
            **common_kwargs,
            heads=config.get("heads", 1),
            dropout=config.get("dropout", 0.0),
            edge_dim=config.get("edge_dim"),
        )
    if decoder_type == "sage":
        return SAGEDecoder(**common_kwargs)
    if decoder_type == "diffconv":
        return DiffConvDecoder(
            **common_kwargs,
            diffusion_steps=config.get("diffusion_steps", 2),
        )
    if decoder_type == "hyper_dec":
        return HypergraphDecoder(**common_kwargs, root_weight=root_weight)
    if decoder_type == "sim_dec":
        return SimplicialDecoder(
            **common_kwargs,
            root_weight=root_weight,
            residual=config.get("residual", False),
        )
    if decoder_type == "sheaf_dec":
        return SheafGNNDecoder(
            **common_kwargs,
            root_weight=root_weight,
            residual=config.get("residual", False),
            restriction_maps=config.get("restriction_maps", "diagonal"),
        )
    if decoder_type == "cell_dec":
        return CellComplexGNNDecoder(
            **common_kwargs,
            root_weight=root_weight,
            residual=config.get("residual", False),
        )
    if decoder_type == "relgraph_dec":
        return RelGraphDecoder(
            **common_kwargs,
            num_relations=config["num_relations"],
            normalization=config.get("normalization", "rgcn_in_degree"),
            root_weight=config.get("root_weight", True),
            node_types=config.get("node_types"),
            edge_types=config.get("edge_types"),
            latent_dims=latent_dims,
        )
    return GNNDecoder(**common_kwargs, root_weight=root_weight)


def reconstruct_model(
    config: dict[str, Any],
    *,
    physics_lifting_fn: PhysicsLiftingFn | None = None,
) -> ModeShapeModel:
    """Create a model from stored settings, without its weights.

    Parameters
    ----------
    config : dict
        Settings from :func:`build_model_config`.
    physics_lifting_fn : callable or None, optional
        Custom lifting function. Required if the model was built with one.

    Returns
    -------
    GraphKoopmanModel
        Model with new weights.

    Raises
    ------
    ValueError
        If a lifting function is needed and missing, or a setting is not supported.
    """
    import importlib

    estimator_mod = importlib.import_module("koopman_graph.model.estimator")
    GraphKoopmanModel = estimator_mod.GraphKoopmanModel

    hetero_latent_dims = (
        dict(config["latent_dims"])
        if config.get("koopman_kind") == "hetero_graph"
        and config.get("latent_dims") is not None
        else None
    )
    decoder = _build_decoder(config["decoder"], latent_dims=hetero_latent_dims)
    encoder = _build_encoder(config["encoder"], latent_dims=hetero_latent_dims)

    physics_config = config.get("physics")
    physics_dim = 0
    physics_preset: str | None = None
    physics_position: PhysicsPosition = PHYSICS_POSITION
    resolved_physics_fn: PhysicsLiftingFn | None = None
    if isinstance(physics_config, dict):
        physics_dim = int(physics_config.get("dim", 0))
        physics_preset = physics_config.get("preset")
        if physics_dim > 0:
            physics_position = resolve_physics_position(physics_config.get("position"))
            resolved_physics_fn = resolve_physics_lifting_fn(
                physics_preset=physics_preset,
                physics_lifting_fn=physics_lifting_fn,
            )
            if resolved_physics_fn is None:
                msg = (
                    "Checkpoint uses hybrid physics observables but no preset is "
                    "stored; pass physics_lifting_fn to load_checkpoint"
                )
                raise ValueError(msg)

    koopman_kind = config.get("koopman_kind", "pernode")
    if koopman_kind in _RESERVED_KOOPMAN_KINDS:
        task = _RESERVED_KOOPMAN_KINDS[koopman_kind]
        msg = f"koopman_kind={koopman_kind!r} is planned; lands in {task}"
        raise ValueError(msg)
    orbit_partition, auto_orbits, orbit_method, koopman_symmetry = (
        _parse_symmetry_config(config.get("symmetry"))
    )
    koopman_adjacency = _resolve_checkpoint_adjacency(
        config["adjacency"],
        koopman_kind=str(koopman_kind),
    )

    learn_topology = config.get("learn_topology")
    topology_embedding_dim = config.get("topology_embedding_dim")
    hetero_node_types = (
        list(config["node_types"]) if koopman_kind == "hetero_graph" else None
    )
    hetero_edge_types = (
        [list(triple) for triple in config["edge_types"]]
        if koopman_kind == "hetero_graph"
        else None
    )
    # These options exclude each other in the constructor. A stored partition is set
    # afterwards, so that the shapes of the weights match.
    factory_orbit_partition = (
        None if koopman_symmetry == "isotypic" else orbit_partition
    )
    factory_auto_orbits = False if koopman_symmetry == "isotypic" else auto_orbits
    factory_orbit_method = "auto" if koopman_symmetry == "isotypic" else orbit_method
    model = GraphKoopmanModel(
        encoder=encoder,
        decoder=decoder,
        latent_dim=config["latent_dim"],
        time_step=config["time_step"],
        dynamics_mode=config.get("dynamics_mode", "discrete"),
        koopman=koopman_kind,
        koopman_init_mode=config["koopman_init_mode"],
        koopman_init_scale=config["koopman_init_scale"],
        koopman_parameterization=config.get("koopman_parameterization", "dense"),
        koopman_max_spectral_radius=config.get("koopman_max_spectral_radius", 1.0),
        koopman_auxiliary_hidden_dims=config.get("koopman_auxiliary_hidden_dims"),
        koopman_sparsity=config.get("sparsity", "dense"),
        koopman_adjacency=koopman_adjacency,
        koopman_filter_degree=(
            1 if config.get("filter_degree") is None else int(config["filter_degree"])
        ),
        koopman_hypergraph_incidence_mode=str(
            config.get("hypergraph_incidence_mode", "zhou_symmetric")
            or "zhou_symmetric"
        ),
        koopman_local_window=(
            int(config["local_window"]) if config.get("local_window") is not None else 4
        ),
        koopman_local_rank=(
            int(config["local_rank"]) if config.get("local_rank") is not None else 2
        ),
        koopman_local_hidden_dims=config.get("local_hidden_dims"),
        koopman_orbit_partition=factory_orbit_partition,
        koopman_auto_orbits=factory_auto_orbits,
        koopman_orbit_method=factory_orbit_method,
        koopman_symmetry=koopman_symmetry,
        learn_topology=learn_topology,
        topology_embedding_dim=(
            int(topology_embedding_dim)
            if topology_embedding_dim is not None
            else DEFAULT_TOPOLOGY_EMBEDDING_DIM
        ),
        graph_dynamics=graph_dynamics_from_mapping(config.get("graph_dynamics")),
        control_dim=config.get("control_dim", 0),
        control_mode=config.get("control_mode", "additive"),
        bilinear_rank=config.get("bilinear_rank"),
        physics_lifting_fn=resolved_physics_fn,
        physics_preset=physics_preset,
        physics_dim=physics_dim,
        physics_position=physics_position,
        n_delays=int(config.get("n_delays", 1)),
        koopman_node_types=hetero_node_types,
        koopman_edge_types=hetero_edge_types,
        koopman_relation_tying=(
            str(config["relation_tying"])
            if koopman_kind == "hetero_graph"
            else "independent"
        ),
        koopman_basis_size=(
            None
            if koopman_kind != "hetero_graph" or config["basis_size"] is None
            else int(config["basis_size"])
        ),
        koopman_synthesize_reverse_relations=(
            bool(config.get("synthesize_reverse_relations", False))
            if koopman_kind == "hetero_graph"
            else False
        ),
        koopman_latent_dims=hetero_latent_dims,
        koopman_num_modes=(
            2
            if config.get("koopman_num_modes") is None
            else int(config["koopman_num_modes"])
        ),
        koopman_parameter_dim=(
            1
            if config.get("koopman_parameter_dim") is None
            else int(config["koopman_parameter_dim"])
        ),
        koopman_weight_kind=(
            "rbf"
            if config.get("koopman_weight_kind") is None
            else str(config["koopman_weight_kind"])
        ),
    )
    if (
        koopman_symmetry == "isotypic"
        and orbit_partition is not None
        and hasattr(model.koopman, "set_orbit_partition")
    ):
        num_nodes = max(max(orbit) for orbit in orbit_partition) + 1
        model.koopman.set_orbit_partition(orbit_partition, num_nodes=num_nodes)
    _apply_churn_contract_from_config(model, config)
    return model


def build_checkpoint(model: ModeShapeModel) -> dict[str, Any]:
    """Return the settings, weights, and versions of a model.

    Parameters
    ----------
    model : ModeShapeModel
        The model.

    Returns
    -------
    dict
        Dictionary for :func:`torch.save`. Its weights are those of the model, not
        copies, so further training changes them.

    Raises
    ------
    TypeError
        If the encoder, decoder, or operator cannot be saved; see
        :func:`build_model_config`.
    ValueError
        If the node names do not match the model.
    """
    return {
        "format_version": FORMAT_VERSION,
        "package_version": _package_version(),
        "config": build_model_config(model),
        "state_dict": model.state_dict(),
    }


def _json_ready(value: Any) -> Any:
    """Convert tuples in nested settings to lists, for JSON.

    Parameters
    ----------
    value : Any
        Settings.

    Returns
    -------
    Any
        The same with lists instead of tuples.
    """
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def _state_dict_for_safetensors(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Copy weights to the CPU in the layout that safetensors needs.

    Parameters
    ----------
    state_dict : mapping of str to Tensor
        Weights of the model.

    Returns
    -------
    dict of str to Tensor
        Copies on the CPU.
    """
    return {
        key: tensor.detach().cpu().contiguous().clone()
        for key, tensor in state_dict.items()
    }


def _safetensors_v1_member_payload(
    model: ModeShapeModel,
) -> tuple[str, str, dict[str, torch.Tensor]]:
    """Return the contents of the three files of a checkpoint.

    Parameters
    ----------
    model : ModeShapeModel
        Model to save.

    Returns
    -------
    meta_text, config_text, weights
        Text of ``meta.json``, text of ``config.json``, and the weights.
    """
    config = _json_ready(build_model_config(model))
    meta = {
        "container": SAFE_CONTAINER,
        "format_version": FORMAT_VERSION,
        "package_version": _package_version(),
    }
    meta_text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    config_text = json.dumps(config, indent=2, sort_keys=True) + "\n"
    weights = _state_dict_for_safetensors(model.state_dict())
    return meta_text, config_text, weights


def _save_safetensors_v1_directory(model: ModeShapeModel, path: Path) -> None:
    """Write a checkpoint to a directory.

    Parameters
    ----------
    model : ModeShapeModel
        Model to save.
    path : Path
        The directory. It is created if missing.

    Raises
    ------
    ValueError
        If ``path`` is a file.
    """
    if path.exists() and path.is_file():
        msg = (
            f"safetensors_v1 checkpoint path must be a directory; "
            f"got existing file {path}"
        )
        raise ValueError(msg)

    path.mkdir(parents=True, exist_ok=True)
    meta_text, config_text, weights = _safetensors_v1_member_payload(model)
    (path / SAFE_META_FILENAME).write_text(meta_text, encoding="utf-8")
    (path / SAFE_CONFIG_FILENAME).write_text(config_text, encoding="utf-8")
    safetensors_save_file(weights, path / SAFE_WEIGHTS_FILENAME)


def _save_safetensors_v1_zip(model: ModeShapeModel, path: Path) -> None:
    """Write a checkpoint to one archive.

    Parameters
    ----------
    model : ModeShapeModel
        Model to save.
    path : Path
        File ending in ``.kgckpt`` or ``.zip``.

    Raises
    ------
    ValueError
        If ``path`` is a directory.
    """
    if path.exists() and path.is_dir():
        msg = (
            f"safetensors_v1 zip checkpoint path must be a file; "
            f"got existing directory {path}"
        )
        raise ValueError(msg)

    path.parent.mkdir(parents=True, exist_ok=True)
    meta_text, config_text, weights = _safetensors_v1_member_payload(model)
    weight_bytes = safetensors_save_bytes(weights)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(SAFE_META_FILENAME, meta_text)
        archive.writestr(SAFE_CONFIG_FILENAME, config_text)
        archive.writestr(SAFE_WEIGHTS_FILENAME, weight_bytes)


def _is_safetensors_v1_zip(path: Path) -> bool:
    """Return whether a file is an archive with the three checkpoint files.

    ``.pt`` files are often zip archives too, so the names of the contents decide.

    Parameters
    ----------
    path : Path
        File to check.

    Returns
    -------
    bool
        ``True`` if it has the three files.
    """
    if not path.is_file() or not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, mode="r") as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile:
        return False
    return SAFE_ZIP_MEMBER_NAMES.issubset(names)


def save_checkpoint(
    model: ModeShapeModel,
    path: str | Path,
    *,
    format: CheckpointFormat = "safetensors_v1",
) -> None:
    """Save a trained model.

    Parameters
    ----------
    model : ModeShapeModel
        Model to save.
    path : str or Path
        A file ending in ``.kgckpt`` or ``.zip``. Any other path becomes a directory.
        For ``format="legacy_pt"``, a ``.pt`` file. Missing parent directories are
        created, and an earlier checkpoint is overwritten.
    format : {"safetensors_v1", "legacy_pt"}, optional
        ``"safetensors_v1"`` (default), or a pickle file with ``"legacy_pt"``.

    Raises
    ------
    ValueError
        If ``format`` is unknown, or if ``path`` exists as a file where a directory is
        needed, or the other way round.
    TypeError
        If the encoder, decoder, or operator cannot be saved; see
        :func:`build_model_config`.
    """
    destination = Path(path)
    if format == "legacy_pt":
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(build_checkpoint(model), destination)
        return
    if format == "safetensors_v1":
        if destination.suffix.lower() in SAFE_BUNDLE_SUFFIXES:
            _save_safetensors_v1_zip(model, destination)
        else:
            _save_safetensors_v1_directory(model, destination)
        return
    msg = f"Unsupported checkpoint format {format!r}"
    raise ValueError(msg)


def _allocate_adaptive_topology_from_state(
    model: ModeShapeModel,
    state_dict: dict[str, Any],
) -> None:
    """Create the parameters of a learned graph with the stored size.

    Parameters
    ----------
    model : ModeShapeModel
        The model.
    state_dict : dict
        Weights from a checkpoint.
    """
    adaptive = getattr(model, "adaptive_topology", None)
    if adaptive is None:
        return
    source = state_dict.get("adaptive_topology.source_embedding")
    if source is None:
        return
    adaptive.set_num_nodes(int(source.shape[0]), device=source.device)


def _resolve_safetensors_device(
    map_location: str | torch.device | None,
) -> str:
    """Return the device on which to load weights.

    Parameters
    ----------
    map_location : str, torch.device, or None
        Requested device. A function is not supported.

    Returns
    -------
    str
        Name of the device. ``"cpu"`` for ``None``.
    """
    if map_location is None:
        return "cpu"
    return str(map_location)


def _load_safetensors_v1_directory(
    path: Path,
    *,
    map_location: str | torch.device | None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], int]:
    """Read a checkpoint from a directory.

    Parameters
    ----------
    path : Path
        The directory.
    map_location : str, torch.device, or None
        Device for the weights.

    Returns
    -------
    config : dict
        Settings of the model.
    state_dict : dict of str to Tensor
        Weights of the model.
    format_version : int
        Format version.

    Raises
    ------
    ValueError
        If a file is missing or invalid.
    """
    meta_path = path / SAFE_META_FILENAME
    config_path = path / SAFE_CONFIG_FILENAME
    weights_path = path / SAFE_WEIGHTS_FILENAME
    if not meta_path.is_file():
        msg = f"safetensors_v1 checkpoint missing {SAFE_META_FILENAME}: {path}"
        raise ValueError(msg)
    if not config_path.is_file():
        msg = f"safetensors_v1 checkpoint missing {SAFE_CONFIG_FILENAME}: {path}"
        raise ValueError(msg)
    if not weights_path.is_file():
        msg = f"safetensors_v1 checkpoint missing {SAFE_WEIGHTS_FILENAME}: {path}"
        raise ValueError(msg)

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        msg = f"Invalid {SAFE_META_FILENAME} in safetensors_v1 checkpoint: {path}"
        raise ValueError(msg) from exc
    if not isinstance(meta, dict):
        msg = f"{SAFE_META_FILENAME} must be a JSON object: {path}"
        raise ValueError(msg)
    container = meta.get("container")
    if container != SAFE_CONTAINER:
        msg = (
            f"Unsupported safetensors container {container!r} in {meta_path}; "
            f"expected {SAFE_CONTAINER!r}"
        )
        raise ValueError(msg)
    format_version = meta.get("format_version", FORMAT_VERSION)
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        supported = ", ".join(
            str(version) for version in sorted(SUPPORTED_FORMAT_VERSIONS)
        )
        msg = (
            f"Unsupported checkpoint format_version {format_version!r}; "
            f"supported versions: {supported}"
        )
        raise ValueError(msg)

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        msg = f"Invalid {SAFE_CONFIG_FILENAME} in safetensors_v1 checkpoint: {path}"
        raise ValueError(msg) from exc
    if not isinstance(config, dict):
        msg = f"{SAFE_CONFIG_FILENAME} must be a JSON object: {path}"
        raise ValueError(msg)

    state_dict = safetensors_load_file(
        weights_path,
        device=_resolve_safetensors_device(map_location),
    )
    return config, state_dict, int(format_version)


def _load_safetensors_v1_zip(
    path: Path,
    *,
    map_location: str | torch.device | None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], int]:
    """Read a checkpoint from one archive.

    Only the three expected files are extracted.

    Parameters
    ----------
    path : Path
        The archive.
    map_location : str, torch.device, or None
        Device for the weights.

    Returns
    -------
    config : dict
        Settings of the model.
    state_dict : dict of str to Tensor
        Weights of the model.
    format_version : int
        Format version.

    Raises
    ------
    ValueError
        If a file is missing or the archive is invalid.
    """
    try:
        with zipfile.ZipFile(path, mode="r") as archive:
            names = set(archive.namelist())
            missing = sorted(SAFE_ZIP_MEMBER_NAMES - names)
            if missing:
                msg = f"safetensors_v1 zip missing members {missing} in {path}"
                raise ValueError(msg)
            with TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                for member in SAFE_ZIP_MEMBER_NAMES:
                    archive.extract(member, path=tmp_path)
                return _load_safetensors_v1_directory(
                    tmp_path,
                    map_location=map_location,
                )
    except zipfile.BadZipFile as exc:
        msg = f"Invalid safetensors_v1 zip checkpoint: {path}"
        raise ValueError(msg) from exc


def _load_legacy_pt_file(
    path: Path,
    *,
    map_location: str | torch.device | None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], int]:
    """Read a checkpoint from a pickle file.

    Parameters
    ----------
    path : Path
        The file. It can run code, so it must come from a trusted source.
    map_location : str, torch.device, or None
        Device for the weights.

    Returns
    -------
    config : dict
        Settings of the model.
    state_dict : dict of str to Tensor
        Weights of the model.
    format_version : int
        Format version.

    Raises
    ------
    ValueError
        If the contents or the version are invalid.
    """
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        msg = "Checkpoint must be a dictionary payload"
        raise ValueError(msg)

    format_version = payload.get("format_version")
    if format_version not in SUPPORTED_FORMAT_VERSIONS:
        supported = ", ".join(
            str(version) for version in sorted(SUPPORTED_FORMAT_VERSIONS)
        )
        msg = (
            f"Unsupported checkpoint format_version {format_version!r}; "
            f"supported versions: {supported}"
        )
        raise ValueError(msg)

    config = payload.get("config")
    state_dict = payload.get("state_dict")
    if not isinstance(config, dict) or not isinstance(state_dict, dict):
        msg = "Checkpoint must contain 'config' and 'state_dict' dictionaries"
        raise ValueError(msg)
    return config, state_dict, int(format_version)


def _assemble_model_from_checkpoint(
    config: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    *,
    format_version: int,
    physics_lifting_fn: PhysicsLiftingFn | None,
) -> ModeShapeModel:
    """Create a model from settings and weights.

    Parameters
    ----------
    config : dict
        Settings from a checkpoint.
    state_dict : dict of str to Tensor
        Weights from a checkpoint.
    format_version : int
        Format version from the checkpoint.
    physics_lifting_fn : callable or None
        Custom lifting function.

    Returns
    -------
    ModeShapeModel
        The model in evaluation mode.
    """
    migrated_config = _migrate_config(config, format_version=format_version)
    if migrated_config.get("koopman_kind") == "hetero_graph":
        _validate_hetero_latent_dims_vs_state(migrated_config, state_dict)
    model = reconstruct_model(migrated_config, physics_lifting_fn=physics_lifting_fn)
    _allocate_adaptive_topology_from_state(model, state_dict)
    # The number of nodes is known only after the weights are loaded.
    _apply_churn_contract_from_config(model, migrated_config)
    if migrated_config.get("koopman_kind") == "hetero_graph":
        state_dict = _relabel_relations(migrated_config, state_dict)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _relabel_relations(
    config: dict[str, Any], state_dict: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Give stored matrices the names of the relations that they were applied to.

    With one node type, a model reads relations sorted by name and applies the matrix
    at position ``i`` to relation ``i``. Older versions kept the names in the order they
    were given, so a matrix could have the name of another relation.

    Parameters
    ----------
    config : dict
        Settings from the checkpoint.
    state_dict : dict of str to Tensor
        Weights from the checkpoint.

    Returns
    -------
    dict of str to Tensor
        Weights with the matrix at each position named after the sorted relation there.
        Unchanged for several node types and for sorted names.
    """
    if len(config["node_types"]) != 1:
        return state_dict
    stored = [tuple(triple) for triple in config["edge_types"]]
    names = {
        "__".join(old): "__".join(new)
        for old, new in zip(stored, sorted(stored, key=repr), strict=True)
    }
    prefix = "koopman._rel."
    renamed = {}
    for key, value in state_dict.items():
        if key.startswith(prefix):
            name, rest = key[len(prefix) :].split(".", 1)
            key = f"{prefix}{names[name]}.{rest}"
        renamed[key] = value
    return renamed


def load_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device | None = None,
    physics_lifting_fn: PhysicsLiftingFn | None = None,
) -> ModeShapeModel:
    """Load a trained model.

    The format is detected from the contents. A directory or archive with the three
    files of :func:`save_checkpoint` is read without pickle. Any other file is read with
    ``torch.load``, which can run code, so open only files you trust.

    Parameters
    ----------
    path : str or Path
        Checkpoint written by :func:`save_checkpoint`.
    map_location : str, torch.device, or None, optional
        Device for the weights. ``None`` means the CPU, or the stored device for a
        ``.pt`` file.
    physics_lifting_fn : callable or None, optional
        Custom lifting function. Required if the model was built with one.

    Returns
    -------
    GraphKoopmanModel
        The model in evaluation mode.

    Raises
    ------
    ValueError
        If the contents or the version are invalid.
    FileNotFoundError
        If ``path`` does not exist.
    """
    destination = Path(path)
    if not destination.exists():
        msg = f"Checkpoint path not found: {destination}"
        raise FileNotFoundError(msg)

    if destination.is_dir():
        config, state_dict, format_version = _load_safetensors_v1_directory(
            destination,
            map_location=map_location,
        )
    elif _is_safetensors_v1_zip(destination):
        config, state_dict, format_version = _load_safetensors_v1_zip(
            destination,
            map_location=map_location,
        )
    elif destination.is_file():
        if destination.suffix.lower() in SAFE_BUNDLE_SUFFIXES:
            msg = (
                f"Path {destination} has a safetensors_v1 bundle suffix but "
                f"is not a zip with {sorted(SAFE_ZIP_MEMBER_NAMES)}"
            )
            raise ValueError(msg)
        config, state_dict, format_version = _load_legacy_pt_file(
            destination,
            map_location=map_location,
        )
    else:
        msg = f"Unsupported checkpoint path type: {destination}"
        raise ValueError(msg)

    return _assemble_model_from_checkpoint(
        config,
        state_dict,
        format_version=format_version,
        physics_lifting_fn=physics_lifting_fn,
    )


def snapshot_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return a copy of the weights of a module.

    Parameters
    ----------
    module : nn.Module
        The module.

    Returns
    -------
    dict
        Weights that no longer change with the module.
    """
    state = {key: value.detach().clone() for key, value in module.state_dict().items()}
    return deepcopy(state)
