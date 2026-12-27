"""Read Koopman modes: timescales, node patterns, and energy per node type."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.data.hetero_layout import (
    latent_type_slices,
    latent_type_slices_from_dims,
)
from koopman_graph.graph_utils.topology import resolve_edge_index, resolve_edge_weight
from koopman_graph.protocols import ModeShapeModel
from koopman_graph.spectrum_types import (
    aliasing_warning_mask,
    compute_generator_spectrum,
    compute_spectrum,
    discrete_spectrum_at_delta_t,
    discretize_generator_spectrum,
)

# The spectrum helpers live in spectrum_types because the operators use them too.
__all__ = [
    "ImpliedTimescales",
    "ModeEnergyAttribution",
    "attribute_mode_energy",
    "compute_generator_spectrum",
    "compute_spectrum",
    "decode_mode_shapes",
    "discrete_spectrum_at_delta_t",
    "discretize_generator_spectrum",
    "implied_timescales",
]


@dataclass(frozen=True)
class ImpliedTimescales:
    """Decay times of discrete-time Koopman modes.

    For an eigenvalue ``λ`` of a map that advances the state by a lag ``τ``, the implied
    timescale

    .. math::

        t = -\\tau / \\ln|\\lambda|

    is the time in which the mode decays by a factor of :math:`e`. It is defined for ``ε
    < |λ| < 1 - ε``. Other modes, including the stationary one with eigenvalue near 1,
    get ``+∞`` and ``valid=False``.

    Timescales have the unit of ``τ``. Without a ``timestep`` that unit is ``"steps"``.

    A timescale is a property of the system only if it does not change with the lag.
    Compute the spectrum at several lags and use the range where the timescales are
    flat.

    Attributes
    ----------
    timescales : Tensor
        Timescales with the shape of the input eigenvalues. Invalid entries are ``+∞``.
    valid : Tensor
        ``True`` where the timescale is finite and meaningful.
    aliasing_warning : Tensor
        ``True`` where the angle of ``λ`` is within ``ALIASING_ARG_ATOL`` radians of
        :math:`\\pi`, as for negative real eigenvalues. Such a mode oscillates at or
        above the fastest frequency that the sampling can resolve, so its frequency is
        unreliable. The timescale uses only :math:`|\\lambda|`, so ``valid`` is
        unaffected.
    magnitudes : Tensor
        Magnitudes ``|λ|``.
    lag_steps : int
        Lag in snapshots.
    tau : float
        Lag ``τ`` in the unit of the timescales.
    unit : str
        Unit of ``tau`` and ``timescales``: ``"steps"`` or the given unit name.
    timestep : float or None
        Time between snapshots, if given.
    magnitude_atol : float
        Tolerance ``ε`` of the validity window.
    """

    timescales: Tensor
    valid: Tensor
    aliasing_warning: Tensor
    magnitudes: Tensor
    lag_steps: int
    tau: float
    unit: str
    timestep: float | None
    magnitude_atol: float


def implied_timescales(
    eigenvalues: Tensor,
    *,
    lag_steps: int,
    timestep: float | None = None,
    timestep_unit: str | None = None,
    magnitude_atol: float = 1e-8,
) -> ImpliedTimescales:
    """Compute the decay time of each discrete-time eigenvalue.

    The timescale is :math:`t_i = -\\tau / \\ln|\\lambda_i|` with :math:`\\tau` equal to
    ``lag_steps``, or to ``lag_steps * timestep`` when ``timestep`` is given. Repeat the
    calculation at several lags and trust timescales that do not change.

    Parameters
    ----------
    eigenvalues : Tensor
        Eigenvalues of a discrete-time operator, real or complex.
    lag_steps : int
        Number of snapshots that the operator advances, at least 1.
    timestep : float or None, optional
        Time between snapshots. ``None`` (default) reports timescales in steps.
    timestep_unit : str or None, optional
        Name of the unit of ``timestep``, for example ``"ps"``. Required when
        ``timestep`` is given.
    magnitude_atol : float, optional
        Tolerance ``ε`` of the validity window ``ε < |λ| < 1 - ε``. Must lie in ``(0,
        0.5)``. Default is ``1e-8``.

    Returns
    -------
    ImpliedTimescales
        Timescales, validity mask, aliasing mask, magnitudes, and units.

    Raises
    ------
    ValueError
        If ``lag_steps``, ``timestep``, ``timestep_unit``, or ``magnitude_atol`` is
        invalid.
    """
    if lag_steps < 1:
        msg = f"lag_steps must be >= 1, got {lag_steps}"
        raise ValueError(msg)
    if magnitude_atol <= 0.0:
        msg = f"magnitude_atol must be > 0, got {magnitude_atol}"
        raise ValueError(msg)
    if magnitude_atol >= 0.5:
        msg = (
            f"magnitude_atol must be < 0.5 so the validity window is "
            f"non-empty, got {magnitude_atol}"
        )
        raise ValueError(msg)

    if timestep is None:
        if timestep_unit is not None:
            msg = "timestep_unit must be None when timestep is None"
            raise ValueError(msg)
        tau = float(lag_steps)
        unit = "steps"
    else:
        if not (math.isfinite(timestep) and timestep > 0.0):
            msg = f"timestep must be a finite value > 0, got {timestep}"
            raise ValueError(msg)
        if timestep_unit is None or not str(timestep_unit).strip():
            msg = "timestep_unit is required when timestep is provided"
            raise ValueError(msg)
        tau = float(lag_steps) * float(timestep)
        unit = str(timestep_unit).strip()

    magnitudes = eigenvalues.detach().abs().real.to(dtype=torch.float64)
    lower = float(magnitude_atol)
    upper = 1.0 - lower
    valid = (magnitudes > lower) & (magnitudes < upper)
    # Avoid log(0) / log(1) by evaluating only on the valid window.
    log_mag = torch.empty_like(magnitudes)
    log_mag = torch.where(
        valid,
        magnitudes.clamp(min=lower, max=upper).log(),
        torch.ones_like(magnitudes),
    )
    timescales = torch.full_like(magnitudes, float("inf"))
    timescales = torch.where(valid, -tau / log_mag, timescales)

    return ImpliedTimescales(
        timescales=timescales,
        valid=valid,
        aliasing_warning=aliasing_warning_mask(eigenvalues),
        magnitudes=magnitudes,
        lag_steps=int(lag_steps),
        tau=tau,
        unit=unit,
        timestep=None if timestep is None else float(timestep),
        magnitude_atol=float(magnitude_atol),
    )


@dataclass(frozen=True)
class ModeEnergyAttribution:
    """Share of each mode's energy per node type and per relation.

    The fractions are an interpretive summary of where a mode lives on a heterogeneous
    graph. Type fractions sum to 1 when the types cover all nodes. Relation fractions
    need not sum to 1, because relations can cancel or reinforce each other.

    Attributes
    ----------
    mode_indices : tuple of int
        Columns of the eigenvector matrix that were analyzed.
    type_fractions : dict of str to Tensor
        Fraction of each mode on each node type, shape ``(num_modes,)`` per type.
    relation_fractions : dict of str to Tensor
        Strength of each relation relative to the whole step, shape ``(num_modes,)`` per
        relation.
    latent_dim : int
        Latent width ``d`` shared by the node types.
    """

    mode_indices: tuple[int, ...]
    type_fractions: dict[str, Tensor]
    relation_fractions: dict[str, Tensor]
    latent_dim: int


def attribute_mode_energy(
    k_eff: Tensor,
    eigenvectors: Tensor,
    *,
    latent_dim: int,
    node_type_slices: Mapping[str, slice] | None = None,
    relation_blocks: Mapping[str, Tensor] | None = None,
    mode_indices: Sequence[int] | None = None,
    latent_dims: Mapping[str, int] | None = None,
    num_nodes_dict: Mapping[str, int] | None = None,
    flat_type_slices: Mapping[str, slice] | None = None,
) -> ModeEnergyAttribution:
    """Split the energy of Koopman modes over node types and relations.

    Use it to see which node types take part in a mode and which relations drive it. The
    fractions are interpretive: they describe the fitted matrix, not what would happen
    if a relation were removed from the system. To check whether a mode is supported by
    data at all, use :func:`~koopman_graph.analysis.spectral_residuals` or ResDMD
    (:func:`~koopman_graph.analysis.resdmd`).

    For an eigenvector ``v`` of the assembled operator ``K_eff``:

    * The type fraction is the share of the mode on the nodes of type ``τ``::

          ‖P_τ v‖² / ‖v‖²

    * The relation fraction compares the action of one coupling block ``C_r`` with the
      whole step::

          ‖C_r v‖² / ‖K_eff v‖²

      ``C_r`` is ``Â_r ⊗ K_r`` when all types share one latent width. With different
      widths it is ``Â_{dst←src} ⊗ K_r.T``, where ``K_r`` has shape ``(d_src, d_dst)``.

    Parameters
    ----------
    k_eff : Tensor
        Assembled operator, square, with shape ``(N·d, N·d)``, or ``(Σ N_τ·d_τ, Σ
        N_τ·d_τ)`` when node types have different latent widths.
    eigenvectors : Tensor
        Eigenvectors in columns, for example ``eigenvectors`` of a
        :class:`~koopman_graph.spectrum_types.KoopmanSpectrum`.
    latent_dim : int
        Latent width ``d`` shared by the node types. When ``flat_type_slices`` or
        ``latent_dims`` is given, it is only copied to the result.
    node_type_slices : mapping of str to slice or None, optional
        Rows of each node type, from :func:`~koopman_graph.data.node_type_slices`, for
        types that share ``latent_dim``. Ignored when ``flat_type_slices`` or
        ``latent_dims`` is given. Without any of the three there are no type fractions.
    relation_blocks : mapping of str to Tensor or None, optional
        Coupling block ``C_r`` of each relation, with the shape of ``k_eff``. ``None``
        (default) gives no relation fractions.
    mode_indices : sequence of int or None, optional
        Columns of ``eigenvectors`` to analyze. ``None`` (default) uses all.
    latent_dims : mapping of str to int or None, optional
        Latent width of each node type, when they differ. Requires ``num_nodes_dict``.
    num_nodes_dict : mapping of str to int or None, optional
        Number of nodes of each type. Used with ``latent_dims``.
    flat_type_slices : mapping of str to slice or None, optional
        Latent rows of each node type. Takes precedence over ``latent_dims`` and
        ``node_type_slices``.

    Returns
    -------
    ModeEnergyAttribution
        Type and relation fractions of each mode.

    Raises
    ------
    ValueError
        If shapes do not match, ``latent_dim`` is not positive, a mode index is out of
        range, or ``latent_dims`` is given without ``num_nodes_dict``.
    """
    if k_eff.ndim != 2 or k_eff.shape[0] != k_eff.shape[1]:
        msg = f"k_eff must be a square matrix; got {tuple(k_eff.shape)}"
        raise ValueError(msg)
    if eigenvectors.ndim != 2:
        msg = (
            "eigenvectors must have shape (assembled_dim, num_modes); "
            f"got {tuple(eigenvectors.shape)}"
        )
        raise ValueError(msg)
    if eigenvectors.shape[0] != k_eff.shape[0]:
        msg = (
            "eigenvectors rows must match k_eff dimension "
            f"({k_eff.shape[0]}); got {eigenvectors.shape[0]}"
        )
        raise ValueError(msg)
    if latent_dim < 1:
        msg = f"latent_dim must be positive, got {latent_dim}"
        raise ValueError(msg)

    rectangular = flat_type_slices is not None or latent_dims is not None
    if rectangular:
        if flat_type_slices is None:
            if num_nodes_dict is None or latent_dims is None:
                msg = (
                    "rectangular attribute_mode_energy requires latent_dims "
                    "and num_nodes_dict (or precomputed flat_type_slices)"
                )
                raise ValueError(msg)
            # Keep the mapping order: it is the node order of the operator.
            node_type_names = tuple(latent_dims)
            flat_slices = latent_type_slices_from_dims(
                node_type_names,
                num_nodes_dict,
                latent_dims,
            )
        else:
            flat_slices = dict(flat_type_slices)
    else:
        if k_eff.shape[0] % latent_dim != 0:
            msg = (
                f"k_eff dimension {k_eff.shape[0]} is not divisible by "
                f"latent_dim={latent_dim}"
            )
            raise ValueError(msg)
        flat_slices = (
            latent_type_slices(node_type_slices, latent_dim) if node_type_slices else {}
        )

    num_modes_total = eigenvectors.shape[1]
    indices = (
        list(range(num_modes_total)) if mode_indices is None else list(mode_indices)
    )
    if any(index < 0 or index >= num_modes_total for index in indices):
        msg = f"mode_indices must be between 0 and {num_modes_total - 1}, got {indices}"
        raise ValueError(msg)

    selected = eigenvectors[:, indices]
    # Also valid for complex modes, whose energy is |v|^2.
    mode_norms_sq = _column_energy(selected)
    type_fractions: dict[str, Tensor] = {}
    for name, flat_slice in flat_slices.items():
        if flat_slice.stop > k_eff.shape[0] or flat_slice.start < 0:
            msg = (
                f"latent slice for type {name!r} {flat_slice!r} is outside "
                f"[0, {k_eff.shape[0]})"
            )
            raise ValueError(msg)
        projected = selected[flat_slice, :]
        type_fractions[name] = _column_energy(projected) / mode_norms_sq.clamp_min(
            torch.finfo(mode_norms_sq.dtype).tiny
        )

    relation_fractions: dict[str, Tensor] = {}
    if relation_blocks:
        action = k_eff.to(dtype=selected.dtype, device=selected.device) @ selected
        action_norms_sq = _column_energy(action).clamp_min(
            torch.finfo(mode_norms_sq.dtype).tiny
        )
        for name, coupling in relation_blocks.items():
            if coupling.shape != k_eff.shape:
                msg = (
                    f"relation_blocks[{name!r}] must have shape "
                    f"{tuple(k_eff.shape)}, got {tuple(coupling.shape)}"
                )
                raise ValueError(msg)
            coupling_mat = coupling.to(
                dtype=selected.dtype,
                device=selected.device,
            )
            coupled = coupling_mat @ selected
            relation_fractions[str(name)] = _column_energy(coupled) / action_norms_sq

    return ModeEnergyAttribution(
        mode_indices=tuple(indices),
        type_fractions=type_fractions,
        relation_fractions=relation_fractions,
        latent_dim=int(latent_dim),
    )


def _column_energy(matrix: Tensor) -> Tensor:
    """Return the squared Euclidean norm of each column.

    Parameters
    ----------
    matrix : Tensor
        Real or complex matrix with shape ``(dim, num_modes)``.

    Returns
    -------
    Tensor
        Energies with shape ``(num_modes,)``.
    """
    if torch.is_complex(matrix):
        return (matrix.real.square() + matrix.imag.square()).sum(dim=0)
    return matrix.square().sum(dim=0)


def decode_mode_shapes(
    model: ModeShapeModel,
    x_or_data: Tensor | Data,
    mode_indices: Sequence[int] | None = None,
    *,
    edge_index: Tensor | None = None,
    perturbation: float = 1e-3,
) -> Tensor:
    """Show Koopman modes as patterns over nodes and features.

    The decoder is generally nonlinear, so the pattern of a mode is the change in the
    decoded features when the latent state moves along the eigenvector, computed by a
    centered finite difference at the encoded reference snapshot. Real and imaginary
    parts are computed separately. The magnitude of the result shows where a mode is
    strong, and its angle shows the phase of each node.

    Parameters
    ----------
    model : ModeShapeModel
        Model whose spectrum and decoder are used, for example
        :class:`~koopman_graph.model.GraphKoopmanModel`.
    x_or_data : Tensor or Data
        Reference snapshot at which the decoder is linearized.
    mode_indices : sequence of int or None, optional
        Modes to decode, by position in the spectrum, slowest-decaying first. ``None``
        (default) decodes all.
    edge_index : Tensor or None, optional
        Edges, required when ``x_or_data`` is a tensor.
    perturbation : float, optional
        Size of the finite-difference step in latent units. Must be positive. Default is
        ``1e-3``.

    Returns
    -------
    Tensor
        Complex patterns with shape ``(num_modes, num_nodes, out_channels)``.

    Raises
    ------
    ValueError
        If ``perturbation`` is not positive, a mode index is out of range, or no edges
        are available.
    """
    if perturbation <= 0:
        msg = f"perturbation must be positive, got {perturbation}"
        raise ValueError(msg)

    edges = resolve_edge_index(x_or_data, edge_index)
    edge_weight = resolve_edge_weight(x_or_data, None)
    kinds = getattr(model, "node_kinds", False) or getattr(model, "edge_kinds", False)
    if kinds and isinstance(x_or_data, Data):
        # The kinds of nodes and edges are attributes of the snapshot.
        graph = copy.copy(x_or_data)
        graph.edge_index = edges
        spectrum = model.spectrum(graph)
    elif model.uses_graph_koopman or model.uses_continuous_graph_koopman:
        if isinstance(x_or_data, Data):
            num_nodes = (
                int(x_or_data.num_nodes)
                if x_or_data.num_nodes is not None
                else int(x_or_data.x.size(0))
            )
        else:
            # Features (N, F) or a window of delays (..., N, F).
            num_nodes = int(x_or_data.shape[-2])
        spectrum = model.spectrum(
            edge_index=edges,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
        )
    else:
        spectrum = model.spectrum()
    latent_dim = spectrum.eigenvalues.numel()
    indices = list(range(latent_dim)) if mode_indices is None else list(mode_indices)
    if any(index < 0 or index >= latent_dim for index in indices):
        msg = f"mode_indices must be between 0 and {latent_dim - 1}, got {indices}"
        raise ValueError(msg)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            latent = model.encode(x_or_data, edges, edge_weight)
            edges = edges.to(latent.device)
            if edge_weight is not None:
                edge_weight = edge_weight.to(latent.device)
            if getattr(model, "learns_pairwise_topology", False):
                edges, edge_weight = model.resolve_pairwise_topology(  # type: ignore[attr-defined]
                    x_or_data, edges, edge_weight
                )
            mode_shapes = [
                _decode_complex_direction(
                    model,
                    latent,
                    edges,
                    edge_weight,
                    spectrum.eigenvectors[:, index],
                    perturbation,
                )
                for index in indices
            ]
    finally:
        model.train(was_training)

    if mode_shapes:
        return torch.stack(mode_shapes)
    output_shape = (0, latent.shape[0], model.decoder.out_channels)
    return torch.empty(
        output_shape,
        dtype=spectrum.eigenvalues.dtype,
        device=latent.device,
    )


def _decode_complex_direction(
    model: ModeShapeModel,
    latent: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    direction: Tensor,
    perturbation: float,
) -> Tensor:
    """Compute the decoder response to one complex latent direction.

    Parameters
    ----------
    model : ModeShapeModel
        Model providing the decoder.
    latent : Tensor
        Encoded reference state with shape ``(N, d)``.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``.
    direction : Tensor
        Complex eigenvector with ``d`` or ``N * d`` entries.
    perturbation : float
        Size of the finite-difference step.

    Returns
    -------
    Tensor
        Complex response with shape ``(N, out_channels)``.
    """
    direction = direction.to(device=latent.device)
    minimum_norm = torch.finfo(direction.real.dtype).eps
    direction = direction / direction.norm().clamp_min(minimum_norm)
    real_shape = _decode_real_direction(
        model,
        latent,
        edge_index,
        edge_weight,
        direction.real.to(latent.dtype),
        perturbation,
    )
    imag_shape = _decode_real_direction(
        model,
        latent,
        edge_index,
        edge_weight,
        direction.imag.to(latent.dtype),
        perturbation,
    )
    return torch.complex(real_shape, imag_shape)


def _decode_real_direction(
    model: ModeShapeModel,
    latent: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    direction: Tensor,
    perturbation: float,
) -> Tensor:
    """Compute the decoder response to one real latent direction.

    Parameters
    ----------
    model : ModeShapeModel
        Model providing the decoder.
    latent : Tensor
        Encoded reference state with shape ``(N, d)``.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``.
    direction : Tensor
        Real vector with ``d`` or ``N * d`` entries.
    perturbation : float
        Size of the finite-difference step.

    Returns
    -------
    Tensor
        Response with shape ``(N, out_channels)``.
    """
    if direction.numel() == latent.numel() and direction.shape != latent.shape:
        # Eigenvectors that couple nodes have N * d entries.
        direction = direction.reshape_as(latent)
    if not torch.count_nonzero(direction):
        return torch.zeros(
            (latent.shape[0], model.decoder.out_channels),
            dtype=latent.dtype,
            device=latent.device,
        )
    plus = model.decoder(latent + perturbation * direction, edge_index, edge_weight)
    minus = model.decoder(latent - perturbation * direction, edge_index, edge_weight)
    return (plus - minus) / (2 * perturbation)
