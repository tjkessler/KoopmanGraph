"""Sparse polynomial equations for latent dynamics (SINDy).

Encodes a snapshot sequence with a fitted model and looks for a few polynomial terms
that explain the latent dynamics, by sequentially thresholded least squares (STLSQ). The
equations are written in latent coordinates, which are defined by the encoder, so they
do not directly give governing equations of the original variables.

References
----------
Brunton, S. L., Proctor, J. L., and Kutz, J. N. (2016). Discovering governing
equations from data by sparse identification of nonlinear dynamical systems.
*Proceedings of the National Academy of Sciences*, 113(15), 3932–3937.
https://doi.org/10.1073/pnas.1517384113
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Literal

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph._evaluation import evaluation_mode
from koopman_graph.baselines.base import require_static_topology
from koopman_graph.data import GraphSnapshotSequence, resolve_sequence
from koopman_graph.data.construction import use_learned_graph
from koopman_graph.graph_utils import (
    resolve_edge_index,
    resolve_edge_weight,
    symmetric_normalized_laplacian_matvec,
)
from koopman_graph.protocols import ModeShapeModel

SINDyLibrary = Literal["poly", "graph"]
SINDyMode = Literal["discrete", "derivative"]


@dataclass(frozen=True)
class SINDyReport:
    """Sparse equations fitted to latent dynamics.

    Attributes
    ----------
    coefficients : Tensor
        Matrix ``Ξ`` with shape ``(n_features, latent_dim)``, one column per latent
        coordinate. Inactive entries are exactly zero.
    active_mask : Tensor
        ``True`` for active terms, with the shape of ``coefficients``.
    term_names : tuple of str
        Name of the library term in each row of ``coefficients``, such as ``"z0*z1"``.
    residual : float
        Mean squared error of the sparse fit.
    threshold_history : tuple of float
        Threshold applied at each iteration. Its length is the number of iterations run.
    mode : {"discrete", "derivative"}
        Whether the next state or the time derivative was fitted.
    library : {"poly", "graph"}
        Library of candidate terms.
    """

    coefficients: Tensor
    active_mask: Tensor
    term_names: tuple[str, ...]
    residual: float
    threshold_history: tuple[float, ...]
    mode: SINDyMode
    library: SINDyLibrary


def _monomial_name(indices: tuple[int, ...]) -> str:
    """Format a monomial name such as ``z0^2*z1``.

    Parameters
    ----------
    indices : tuple of int
        Coordinate of each factor, for example ``(0, 0, 1)``. Empty for the constant.

    Returns
    -------
    str
        Name of the monomial, ``"1"`` for the constant.
    """
    if not indices:
        return "1"
    counts: dict[int, int] = {}
    for idx in indices:
        counts[idx] = counts.get(idx, 0) + 1
    parts: list[str] = []
    for idx in sorted(counts):
        power = counts[idx]
        if power == 1:
            parts.append(f"z{idx}")
        else:
            parts.append(f"z{idx}^{power}")
    return "*".join(parts)


def _poly_multi_indices(latent_dim: int, degree: int) -> list[tuple[int, ...]]:
    """List the monomials of total degree ``1`` to ``degree``.

    Parameters
    ----------
    latent_dim : int
        Number of latent coordinates.
    degree : int
        Largest total degree.

    Returns
    -------
    list of tuple of int
        Coordinates of the factors of each monomial.
    """
    indices: list[tuple[int, ...]] = []
    for total_degree in range(1, degree + 1):
        indices.extend(combinations_with_replacement(range(latent_dim), total_degree))
    return indices


def _build_poly_library(
    z: Tensor,
    degree: int,
    *,
    include_constant: bool = True,
    name_prefix: str = "",
) -> tuple[Tensor, list[str]]:
    """Evaluate all monomials up to a total degree.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(num_samples, latent_dim)``.
    degree : int
        Largest total degree, at least 1.
    include_constant : bool, optional
        Prepend a column of ones, named ``"1"`` after the prefix. Default is ``True``.
    name_prefix : str, optional
        Prefix of all term names. Default is ``""``.

    Returns
    -------
    Theta : Tensor
        Values with shape ``(num_samples, n_features)``.
    term_names : list of str
        Names of the columns of ``Theta``.

    Raises
    ------
    ValueError
        If ``z`` is not two-dimensional, or ``degree`` is below 1.
    """
    if z.ndim != 2:
        msg = f"z must have shape (num_samples, latent_dim), got {tuple(z.shape)}"
        raise ValueError(msg)
    if degree < 1:
        msg = f"degree must be >= 1, got {degree}"
        raise ValueError(msg)

    num_samples, latent_dim = z.shape
    columns: list[Tensor] = []
    names: list[str] = []
    if include_constant:
        columns.append(torch.ones(num_samples, 1, dtype=z.dtype, device=z.device))
        names.append(f"{name_prefix}1" if name_prefix else "1")

    for multi in _poly_multi_indices(latent_dim, degree):
        term = torch.ones(num_samples, dtype=z.dtype, device=z.device)
        for idx in multi:
            term = term * z[:, idx]
        columns.append(term.unsqueeze(-1))
        base = _monomial_name(multi)
        names.append(f"{name_prefix}{base}" if name_prefix else base)

    return torch.cat(columns, dim=-1), names


def _build_graph_library(
    z_nodes: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    degree: int,
) -> tuple[Tensor, list[str]]:
    """Evaluate monomials of ``z`` and of the graph Laplacian applied to ``z``.

    Parameters
    ----------
    z_nodes : Tensor
        Latent states with shape ``(num_nodes, latent_dim)``.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``.
    degree : int
        Largest total degree.

    Returns
    -------
    Theta : Tensor
        Values with shape ``(num_nodes, n_features)``.
    term_names : list of str
        Names of the columns. Laplacian terms start with ``"Lsym:"``.

    Raises
    ------
    ValueError
        If ``z_nodes`` is not two-dimensional.
    """
    if z_nodes.ndim != 2:
        msg = (
            "z_nodes must have shape (num_nodes, latent_dim), "
            f"got {tuple(z_nodes.shape)}"
        )
        raise ValueError(msg)
    theta_z, names_z = _build_poly_library(z_nodes, degree, include_constant=True)
    lap_z = symmetric_normalized_laplacian_matvec(
        edge_index,
        z_nodes,
        edge_weight=edge_weight,
        num_nodes=z_nodes.shape[0],
    )
    theta_l, names_l = _build_poly_library(
        lap_z,
        degree,
        include_constant=False,
        name_prefix="Lsym:",
    )
    return torch.cat([theta_z, theta_l], dim=-1), names_z + names_l


def _stlsq(
    theta: Tensor,
    target: Tensor,
    *,
    threshold: float,
    max_iter: int,
) -> tuple[Tensor, Tensor, tuple[float, ...]]:
    """Fit sparse coefficients by sequentially thresholded least squares.

    Entries below ``threshold`` are set to zero and the remaining ones are fitted again,
    column by column, until nothing changes.

    Parameters
    ----------
    theta : Tensor
        Library values with shape ``(num_samples, n_features)``.
    target : Tensor
        Targets with shape ``(num_samples, latent_dim)``.
    threshold : float
        Smallest absolute coefficient to keep.
    max_iter : int
        Largest number of iterations.

    Returns
    -------
    coefficients : Tensor
        Sparse coefficients with shape ``(n_features, latent_dim)``.
    active_mask : Tensor
        ``True`` for nonzero coefficients.
    history : tuple of float
        Threshold applied at each iteration.

    Raises
    ------
    ValueError
        If ``threshold`` is negative, ``max_iter`` is below 1, or the shapes do not
        match.
    """
    if threshold < 0:
        msg = f"threshold must be non-negative, got {threshold}"
        raise ValueError(msg)
    if max_iter < 1:
        msg = f"max_iter must be >= 1, got {max_iter}"
        raise ValueError(msg)
    if theta.ndim != 2 or target.ndim != 2:
        msg = "theta and target must be 2D"
        raise ValueError(msg)
    if theta.shape[0] != target.shape[0]:
        msg = (
            "theta and target must share the sample axis, got "
            f"{theta.shape[0]} vs {target.shape[0]}"
        )
        raise ValueError(msg)
    if theta.shape[0] < 1:
        msg = "STLSQ requires at least one sample"
        raise ValueError(msg)

    latent_dim = target.shape[1]
    coefficients = torch.linalg.lstsq(theta, target, rcond=None).solution
    if coefficients.ndim == 1:
        coefficients = coefficients.unsqueeze(-1)
    history: list[float] = []

    for _ in range(max_iter):
        history.append(float(threshold))
        previous = coefficients.clone()
        coefficients = coefficients.clone()
        coefficients[coefficients.abs() < threshold] = 0
        for col in range(latent_dim):
            active = coefficients[:, col].abs() > 0
            if not torch.any(active):
                continue
            sol = torch.linalg.lstsq(
                theta[:, active],
                target[:, col],
                rcond=None,
            ).solution
            coefficients[:, col] = 0
            coefficients[active, col] = sol
            small = coefficients[:, col].abs() < threshold
            coefficients[small, col] = 0
        if torch.allclose(coefficients, previous):
            break

    active_mask = coefficients.abs() > 0
    return coefficients, active_mask, tuple(history)


def _encode_latent_trajectory(
    model: ModeShapeModel,
    sequence: GraphSnapshotSequence,
) -> list[Tensor]:
    """Encode every snapshot of a sequence.

    Parameters
    ----------
    model : ModeShapeModel
        Model providing ``encode_at``.
    sequence : GraphSnapshotSequence
        Snapshots to encode.

    Returns
    -------
    list of Tensor
        One latent tensor with shape ``(num_nodes, latent_dim)`` per snapshot.
    """
    with evaluation_mode(model), torch.no_grad():
        return [
            model.encode_at(sequence, index).detach()
            for index in range(sequence.num_timesteps)
        ]


def _finite_difference_targets(
    latents: Sequence[Tensor],
    *,
    timestamps: Tensor | None,
    time_step: float,
) -> tuple[Tensor, Tensor]:
    r"""Estimate time derivatives of latent states by forward differences.

    Parameters
    ----------
    latents : sequence of Tensor
        Latent states with shape ``(N, d)``, one per snapshot.
    timestamps : Tensor or None
        Times of the snapshots, or ``None`` for uniform spacing.
    time_step : float
        Spacing used when ``timestamps`` is ``None``.

    Returns
    -------
    states : Tensor
        Node states at all times but the last, stacked to shape ``(S, d)``.
    derivatives : Tensor
        Matching derivatives with shape ``(S, d)``.

    Raises
    ------
    ValueError
        If there are fewer than two latent states, or a time interval is not positive.
    """
    if len(latents) < 2:
        msg = "derivative mode requires at least two latent frames"
        raise ValueError(msg)

    state_rows: list[Tensor] = []
    deriv_rows: list[Tensor] = []
    for index in range(len(latents) - 1):
        if timestamps is not None:
            delta = float((timestamps[index + 1] - timestamps[index]).item())
        else:
            delta = float(time_step)
        if delta <= 0:
            msg = f"non-positive time increment at index {index}: {delta}"
            raise ValueError(msg)
        z_t = latents[index]
        z_next = latents[index + 1]
        state_rows.append(z_t)
        deriv_rows.append((z_next - z_t) / delta)

    return torch.cat(state_rows, dim=0), torch.cat(deriv_rows, dim=0)


def _discrete_pairs(
    latents: Sequence[Tensor],
) -> tuple[Tensor, Tensor]:
    """Stack pairs of consecutive latent states over nodes and times.

    Parameters
    ----------
    latents : sequence of Tensor
        Latent states with shape ``(N, d)``, one per snapshot.

    Returns
    -------
    states : Tensor
        States before each step, stacked to shape ``(S, d)``.
    next_states : Tensor
        States after each step, with the same shape.

    Raises
    ------
    ValueError
        If there are fewer than two snapshots.
    """
    if len(latents) < 2:
        msg = "discrete mode requires at least two latent frames"
        raise ValueError(msg)
    states = torch.cat(list(latents[:-1]), dim=0)
    targets = torch.cat(list(latents[1:]), dim=0)
    return states, targets


def _library_for_frames(
    latents: Sequence[Tensor],
    *,
    library: SINDyLibrary,
    degree: int,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
    frame_indices: Sequence[int],
) -> tuple[Tensor, tuple[str, ...]]:
    """Evaluate the library on the nodes of several snapshots.

    Parameters
    ----------
    latents : sequence of Tensor
        Latent states with shape ``(N, d)``, one per snapshot.
    library : {"poly", "graph"}
        Library of candidate terms.
    degree : int
        Largest total degree.
    edge_index : Tensor or None
        Edges, required for ``"graph"``.
    edge_weight : Tensor or None
        Edge weights for ``edge_index``.
    frame_indices : sequence of int
        Snapshots to use.

    Returns
    -------
    Theta : Tensor
        Library values with one row per node and snapshot.
    term_names : tuple of str
        Names of the columns.

    Raises
    ------
    ValueError
        If no snapshots are given, or ``"graph"`` is used without edges.
    """
    blocks: list[Tensor] = []
    term_names: list[str] | None = None
    for index in frame_indices:
        z = latents[index]
        if library == "poly":
            theta, names = _build_poly_library(z, degree)
        else:
            if edge_index is None:
                msg = "graph library requires edge_index"
                raise ValueError(msg)
            theta, names = _build_graph_library(z, edge_index, edge_weight, degree)
        blocks.append(theta)
        if term_names is None:
            term_names = names
    if term_names is None:
        msg = "no frames provided for library construction"
        raise ValueError(msg)
    return torch.cat(blocks, dim=0), tuple(term_names)


def identify_sparse_dynamics(
    model: ModeShapeModel,
    sequence: GraphSnapshotSequence | Sequence[Data],
    *,
    library: SINDyLibrary = "poly",
    degree: int = 2,
    threshold: float,
    mode: SINDyMode = "discrete",
    max_iter: int = 10,
) -> SINDyReport:
    """Find sparse polynomial equations for the latent dynamics of a model.

    Encodes the sequence and fits one set of equations to all nodes. Rows of ``Z`` are
    nodes, ``Θ`` holds the library terms, and ``Ξ`` the sparse coefficients:

    - discrete: ``Z_{t+1} ≈ Θ(Z_t) Ξ``
    - derivative: ``dZ_t/dt ≈ Θ(Z_t) Ξ``, with forward differences

    The equations hold in latent coordinates, which the encoder defines. To interpret
    them in the original variables, use an encoder whose latent coordinates you
    understand.

    Parameters
    ----------
    model : ModeShapeModel
        Fitted model, used only to encode the snapshots.
    sequence : GraphSnapshotSequence or sequence of Data
        Snapshots, at least two. A delay model needs ``n_delays + 1``, because its first
        ``n_delays - 1`` states are left out of the fit. The ``"graph"`` library needs a
        fixed graph.
    library : {"poly", "graph"}, optional
        ``"poly"`` (default) uses a constant and all monomials up to ``degree``.
        ``"graph"`` adds the same monomials of the neighbor term ``L_sym Z``, where
        ``L_sym`` is the symmetric normalized Laplacian.
    degree : int, optional
        Largest total degree of the monomials. Default is ``2``.
    threshold : float
        Coefficients with a smaller absolute value are set to zero. Choose it from the
        scale of the latent states: compare the residual at several values.
    mode : {"discrete", "derivative"}, optional
        ``"discrete"`` (default) fits the next state. ``"derivative"`` fits the time
        derivative, using ``sequence.timestamps`` if present and ``model.time_step``
        otherwise.
    max_iter : int, optional
        Largest number of thresholding iterations. Default is ``10``.

    Returns
    -------
    SINDyReport
        Coefficients, names of the terms, and residual.

    Raises
    ------
    ValueError
        If an argument is invalid, the sequence is too short, or ``"graph"`` is used
        with a missing or changing graph.
    """
    if library not in {"poly", "graph"}:
        msg = f"library must be 'poly' or 'graph', got {library!r}"
        raise ValueError(msg)
    if mode not in {"discrete", "derivative"}:
        msg = f"mode must be 'discrete' or 'derivative', got {mode!r}"
        raise ValueError(msg)
    if degree < 1:
        msg = f"degree must be >= 1, got {degree}"
        raise ValueError(msg)

    resolved = resolve_sequence(sequence)
    if resolved.num_timesteps < 2:
        msg = "identify_sparse_dynamics requires at least two snapshots"
        raise ValueError(msg)

    edge_index: Tensor | None = None
    edge_weight: Tensor | None = None
    if library == "graph":
        require_static_topology(resolved)
        with torch.no_grad():
            graph = use_learned_graph(model, resolved)[0]
        edge_index = resolve_edge_index(graph, None)
        edge_weight = resolve_edge_weight(graph, None)

    latents = _encode_latent_trajectory(model, resolved)
    if model.n_delays > 1:
        # The first states of a delay model see zeros instead of a history.
        latents = latents[model.n_delays - 1 :]
        resolved = resolved.slice(model.n_delays - 1, resolved.num_timesteps)
    latent_dim = latents[0].shape[-1]
    if any(frame.shape[-1] != latent_dim for frame in latents):
        msg = "encoded latent dimension is inconsistent across timesteps"
        raise ValueError(msg)

    frame_indices = range(resolved.num_timesteps - 1)
    theta, term_names = _library_for_frames(
        latents,
        library=library,
        degree=degree,
        edge_index=edge_index,
        edge_weight=edge_weight,
        frame_indices=frame_indices,
    )

    if mode == "discrete":
        _, target = _discrete_pairs(latents)
    else:
        _, target = _finite_difference_targets(
            latents,
            timestamps=resolved.timestamps,
            time_step=model.time_step,
        )

    if theta.shape[0] != target.shape[0]:
        msg = (
            "library and target sample counts disagree: "
            f"{theta.shape[0]} vs {target.shape[0]}"
        )
        raise ValueError(msg)

    theta, target = _linalg.on_solver_device(theta), _linalg.on_solver_device(target)
    coefficients, active_mask, history = _stlsq(
        theta,
        target,
        threshold=threshold,
        max_iter=max_iter,
    )
    residual = float(torch.mean((theta @ coefficients - target) ** 2).item())
    return SINDyReport(
        coefficients=coefficients,
        active_mask=active_mask,
        term_names=term_names,
        residual=residual,
        threshold_history=history,
        mode=mode,
        library=library,
    )
