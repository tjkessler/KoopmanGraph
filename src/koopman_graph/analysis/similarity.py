"""Distances between Koopman spectra, to compare models or regimes."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.protocols import SpectrumProvider
from koopman_graph.spectrum_types import (
    KoopmanSpectrum,
    discretize_generator_spectrum,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

SpectrumDistanceMethod = Literal["wasserstein", "magnitude", "subspace_angle"]
SpectrumSource = KoopmanSpectrum | SpectrumProvider


def spectrum_distance(
    spectrum_a: KoopmanSpectrum,
    spectrum_b: KoopmanSpectrum,
    method: SpectrumDistanceMethod = "wasserstein",
    *,
    num_modes: int | None = None,
) -> Tensor:
    """Measure how different the dynamics of two Koopman spectra are.

    Parameters
    ----------
    spectrum_a, spectrum_b : KoopmanSpectrum
        Spectra to compare, both discrete or both generator spectra. Discrete
        spectra should share a sampling interval.
    method : {"wasserstein", "magnitude", "subspace_angle"}, optional
        Distance definition. Default is ``"wasserstein"``.

        * ``"wasserstein"``: match the eigenvalues one to one and average the distance
          :math:`|\\lambda_i-\\lambda'_{\\pi(i)}|` in the complex plane (Wasserstein-1
          distance). It sees both decay rates and frequencies and does not change with
          latent coordinates. When discrete spectra differ in size, the shorter one is
          padded with zero eigenvalues.
        * ``"magnitude"``: mean absolute difference of the sorted :math:`|\\lambda|`,
          padded with zeros. It ignores frequency, so two rotations at different rates
          are at distance 0.
        * ``"subspace_angle"``: mean angle in radians between the subspaces spanned by
          the leading eigenvectors. Use it only when both spectra share the same latent
          coordinates, for example two operators behind one encoder.
    num_modes : int or None, optional
        Number of leading modes for ``"subspace_angle"``. ``None`` (default) uses half
        of the smaller dimension, rounded up. Comparing all modes would compare the
        whole space with itself and always give 0. Ignored by the other methods.

    Returns
    -------
    Tensor
        Scalar distance in the units of the eigenvalues, or in radians for
        ``"subspace_angle"``. It carries no gradient.

    Raises
    ------
    ValueError
        If ``method`` is unknown, ``num_modes`` is out of range, a generator spectrum is
        compared with a discrete one, or two generator spectra differ in size.
    """
    if method in ("wasserstein", "magnitude"):
        if spectrum_a.is_generator != spectrum_b.is_generator:
            msg = (
                "cannot compare a generator spectrum with a discrete one; "
                "pass delta_t or use discretize_generator_spectrum first"
            )
            raise ValueError(msg)
        if spectrum_a.is_generator and (
            spectrum_a.eigenvalues.numel() != spectrum_b.eigenvalues.numel()
        ):
            msg = (
                "generator spectra must have the same size to compare "
                "eigenvalues; discretize them first"
            )
            raise ValueError(msg)
    if method == "wasserstein":
        return _wasserstein_eigenvalue_distance(
            spectrum_a.eigenvalues,
            spectrum_b.eigenvalues,
        )
    if method == "magnitude":
        return _magnitude_distance(
            spectrum_a.magnitudes,
            spectrum_b.magnitudes,
        )
    if method == "subspace_angle":
        modes = _resolve_num_modes(
            spectrum_a.eigenvectors.shape[1],
            spectrum_b.eigenvectors.shape[1],
            num_modes,
        )
        return _subspace_angle_distance(
            spectrum_a.eigenvectors[:, :modes],
            spectrum_b.eigenvectors[:, :modes],
        )
    msg = (
        "method must be 'wasserstein', 'magnitude', or 'subspace_angle', "
        f"got {method!r}"
    )
    raise ValueError(msg)


def koopman_std(
    spectra: Sequence[KoopmanSpectrum],
    method: SpectrumDistanceMethod = "wasserstein",
    *,
    num_modes: int | None = None,
) -> Tensor:
    """Compute the distances between all pairs of spectra.

    Applies :func:`spectrum_distance` to every pair. The published KoopSTD method also
    separates timescales and selects eigenvalues by residual; those steps are not
    included.

    Parameters
    ----------
    spectra : sequence of KoopmanSpectrum
        Spectra to compare, one per trajectory, model, or regime.
    method : {"wasserstein", "magnitude", "subspace_angle"}, optional
        Distance to use, see :func:`spectrum_distance`. Default is ``"wasserstein"``.
    num_modes : int or None, optional
        Number of leading modes for ``"subspace_angle"``, see :func:`spectrum_distance`.

    Returns
    -------
    Tensor
        Symmetric matrix with shape ``(len(spectra), len(spectra))`` and zero
        diagonal.

    Raises
    ------
    ValueError
        If ``spectra`` is empty.
    """
    if not spectra:
        raise ValueError("spectra must be non-empty")

    count = len(spectra)
    matrix = torch.zeros((count, count), dtype=torch.float64)
    for row in range(count):
        for col in range(row + 1, count):
            distance = spectrum_distance(
                spectra[row],
                spectra[col],
                method,
                num_modes=num_modes,
            )
            value = distance.to(dtype=matrix.dtype, device=matrix.device)
            matrix[row, col] = value
            matrix[col, row] = value
    return matrix


def resolve_spectrum(
    source: SpectrumSource,
    *,
    delta_t: float | None = None,
    edge_index: Tensor | None = None,
    num_nodes: int | None = None,
    edge_weight: Tensor | None = None,
) -> KoopmanSpectrum:
    """Return the spectrum of a model, or the spectrum itself if one is given.

    Parameters
    ----------
    source : KoopmanSpectrum or SpectrumProvider
        Spectrum, or an object with a ``spectrum`` method, such as
        :class:`~koopman_graph.model.GraphKoopmanModel` or a fitted DMD baseline.
    delta_t : float or None, optional
        Time step that converts a continuous model to one-step eigenvalues. ``None``
        returns the generator spectrum of such a model. Ignored for discrete models and
        precomputed spectra.
    edge_index : Tensor or None, optional
        Edges, required when the operator couples nodes.
    num_nodes : int or None, optional
        Number of nodes, required when the operator couples nodes.
    edge_weight : Tensor or None, optional
        Edge weights for ``edge_index``.

    Returns
    -------
    KoopmanSpectrum
        The spectrum.

    Raises
    ------
    TypeError
        If ``source`` is neither a spectrum nor an object with a ``spectrum`` method.
    """
    if isinstance(source, KoopmanSpectrum):
        return source
    if not isinstance(source, SpectrumProvider):
        msg = (
            "source must be a KoopmanSpectrum or SpectrumProvider, "
            f"got {type(source).__name__}"
        )
        raise TypeError(msg)

    spectrum_fn = source.spectrum
    call_kwargs: dict[str, object] = {}
    if delta_t is not None:
        call_kwargs["delta_t"] = delta_t
    if edge_index is not None:
        call_kwargs["edge_index"] = edge_index
    if num_nodes is not None:
        call_kwargs["num_nodes"] = num_nodes
    if edge_weight is not None:
        call_kwargs["edge_weight"] = edge_weight

    spectrum = spectrum_fn(**_accepted_kwargs(spectrum_fn, call_kwargs))
    if delta_t is not None and spectrum.is_generator:
        # Providers without a delta_t argument return the generator spectrum.
        return discretize_generator_spectrum(spectrum, delta_t)
    return spectrum


def _accepted_kwargs(
    function: Callable[..., KoopmanSpectrum],
    kwargs: dict[str, object],
) -> dict[str, object]:
    """Drop keyword arguments that ``function`` does not accept.

    Parameters
    ----------
    function : callable
        ``spectrum`` method of a model.
    kwargs : dict
        Candidate keyword arguments.

    Returns
    -------
    dict
        Accepted subset. Empty when the signature cannot be inspected.
    """
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return {}
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in parameters}


def dynamical_similarity(
    model_a: SpectrumSource,
    model_b: SpectrumSource,
    method: SpectrumDistanceMethod = "wasserstein",
    *,
    num_modes: int | None = None,
    delta_t: float | None = None,
    edge_index: Tensor | None = None,
    num_nodes: int | None = None,
    edge_weight: Tensor | None = None,
) -> Tensor:
    """Measure how different the dynamics of two models are.

    Each argument may be a spectrum, a fitted DMD baseline, or a neural model. The other
    arguments are passed to the models that accept them.

    Call patterns::

        dynamical_similarity(spectrum_a, spectrum_b)
        dynamical_similarity(dmd_a, dmd_b)
        dynamical_similarity(dmd, neural_model)
        dynamical_similarity(neural_a, neural_b, delta_t=0.1)
        dynamical_similarity(
            graph_a, graph_b, edge_index=edges, num_nodes=n
        )

    To compare the spatial patterns of modes, use
    :func:`~koopman_graph.analysis.decode_mode_shapes`.

    Parameters
    ----------
    model_a, model_b : KoopmanSpectrum or SpectrumProvider
        Spectra or fitted models to compare.
    method : {"wasserstein", "magnitude", "subspace_angle"}, optional
        Distance definition, see :func:`spectrum_distance`. Default is
        ``"wasserstein"``.
    num_modes : int or None, optional
        Number of leading modes for ``"subspace_angle"``, see :func:`spectrum_distance`.
    delta_t : float or None, optional
        Time step that converts continuous models to one-step eigenvalues. Needed to
        compare a continuous model with a discrete one.
    edge_index : Tensor or None, optional
        Edges, required when an operator couples nodes.
    num_nodes : int or None, optional
        Number of nodes, required when an operator couples nodes.
    edge_weight : Tensor or None, optional
        Edge weights for ``edge_index``.

    Returns
    -------
    Tensor
        Scalar distance, see :func:`spectrum_distance`.
    """
    return spectrum_distance(
        resolve_spectrum(
            model_a,
            delta_t=delta_t,
            edge_index=edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
        ),
        resolve_spectrum(
            model_b,
            delta_t=delta_t,
            edge_index=edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
        ),
        method,
        num_modes=num_modes,
    )


def _resolve_num_modes(
    num_modes_a: int,
    num_modes_b: int,
    num_modes: int | None,
) -> int:
    """Choose or check the number of eigenvector columns to compare.

    Parameters
    ----------
    num_modes_a, num_modes_b : int
        Number of modes in each spectrum.
    num_modes : int or None
        Requested number. ``None`` uses half of the smaller of the two, rounded up and
        kept below it.

    Returns
    -------
    int
        Number of leading modes to compare.

    Raises
    ------
    ValueError
        If ``num_modes`` is outside ``[1, min(num_modes_a, num_modes_b)]``.
    """
    maximum = min(num_modes_a, num_modes_b)
    if num_modes is None:
        return max(1, min((maximum + 1) // 2, maximum - 1))
    if num_modes < 1 or num_modes > maximum:
        msg = f"num_modes must be in [1, {maximum}], got {num_modes}"
        raise ValueError(msg)
    return num_modes


def _zero_pad(values: Tensor, length: int) -> Tensor:
    """Pad a vector with zeros to a given length.

    Parameters
    ----------
    values : Tensor
        Vector with at most ``length`` entries.
    length : int
        Length of the result.

    Returns
    -------
    Tensor
        Vector with shape ``(length,)``.
    """
    return torch.nn.functional.pad(values, (0, length - values.numel()))


def _magnitude_distance(magnitudes_a: Tensor, magnitudes_b: Tensor) -> Tensor:
    """Compute the mean absolute difference of sorted magnitudes.

    Parameters
    ----------
    magnitudes_a, magnitudes_b : Tensor
        Eigenvalue magnitudes in any order, possibly of different lengths.

    Returns
    -------
    Tensor
        Scalar distance after zero-padding.
    """
    length = max(magnitudes_a.numel(), magnitudes_b.numel())
    if length == 0:
        return torch.tensor(0.0, dtype=torch.float64)
    a = magnitudes_a.detach().cpu().to(torch.float64).sort(descending=True).values
    b = magnitudes_b.detach().cpu().to(torch.float64).sort(descending=True).values
    return torch.mean(torch.abs(_zero_pad(a, length) - _zero_pad(b, length)))


def _wasserstein_eigenvalue_distance(
    eigenvalues_a: Tensor,
    eigenvalues_b: Tensor,
) -> Tensor:
    """Compute the Wasserstein-1 distance of two eigenvalue sets.

    Parameters
    ----------
    eigenvalues_a, eigenvalues_b : Tensor
        Complex eigenvalues. The shorter vector is padded with zeros.

    Returns
    -------
    Tensor
        Mean distance under the best one-to-one matching in the complex plane.
    """
    length = max(eigenvalues_a.numel(), eigenvalues_b.numel())
    if length == 0:
        return torch.tensor(0.0, dtype=torch.float64)
    a = _zero_pad(eigenvalues_a.detach().cpu().to(torch.complex128), length)
    b = _zero_pad(eigenvalues_b.detach().cpu().to(torch.complex128), length)
    cost = (a.unsqueeze(1) - b.unsqueeze(0)).abs()
    columns = _optimal_assignment(cost)
    return cost[torch.arange(length), columns].mean()


def _optimal_assignment(cost: Tensor) -> Tensor:
    """Match rows to columns at the lowest total cost.

    Uses shortest augmenting paths with dual potentials (Kuhn 1955; Jonker and Volgenant
    1987), which costs :math:`O(n^3)`. Written in torch because SciPy is an optional
    dependency.

    Parameters
    ----------
    cost : Tensor
        Finite cost matrix with shape ``(n, n)``.

    Returns
    -------
    Tensor
        ``columns[i]`` is the column assigned to row ``i``, shape ``(n,)``.
    """
    size = int(cost.shape[0])
    row_potential = torch.zeros(size, dtype=cost.dtype)
    # Column index ``size`` is a virtual start column.
    column_potential = torch.zeros(size + 1, dtype=cost.dtype)
    row_of_column = [-1] * (size + 1)
    for row in range(size):
        row_of_column[size] = row
        column = size
        slack = torch.full((size,), float("inf"), dtype=cost.dtype)
        previous = torch.full((size,), size, dtype=torch.long)
        visited = torch.zeros(size, dtype=torch.bool)
        tree_rows: list[int] = []
        tree_columns: list[int] = []
        while row_of_column[column] != -1:
            current_row = row_of_column[column]
            tree_rows.append(current_row)
            tree_columns.append(column)
            if column < size:
                visited[column] = True
            reduced = (
                cost[current_row] - row_potential[current_row] - column_potential[:size]
            )
            improved = (reduced < slack) & ~visited
            slack[improved] = reduced[improved]
            previous[improved] = column
            column = int(torch.argmin(slack.masked_fill(visited, float("inf"))))
            step = slack[column].clone()
            row_potential[tree_rows] += step
            column_potential[tree_columns] -= step
            slack[~visited] -= step
        while column != size:
            parent = int(previous[column])
            row_of_column[column] = row_of_column[parent]
            column = parent
    columns = torch.empty(size, dtype=torch.long)
    columns[row_of_column[:size]] = torch.arange(size)
    return columns


def _subspace_angle_distance(vectors_a: Tensor, vectors_b: Tensor) -> Tensor:
    """Compute the mean principal angle between eigenvector subspaces.

    Parameters
    ----------
    vectors_a, vectors_b : Tensor
        Eigenvector columns with shape ``(latent_dim, num_modes)``.

    Returns
    -------
    Tensor
        Mean principal angle in radians.
    """
    if vectors_a.numel() == 0:
        return torch.tensor(0.0, dtype=torch.float64)

    dtype = torch.complex128 if vectors_a.is_complex() else torch.float64
    basis_a, _ = _linalg.qr(vectors_a.detach().cpu().to(dtype))
    basis_b, _ = _linalg.qr(vectors_b.detach().cpu().to(dtype))
    cosines = _linalg.svdvals(basis_a.conj().T @ basis_b).clamp(0.0, 1.0)
    return torch.arccos(cosines).mean().to(torch.float64)
