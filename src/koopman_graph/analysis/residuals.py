"""Test each Koopman mode of a trained model against data.

A trained model always has eigenvalues, whether or not the data support them.
:func:`~koopman_graph.analysis.spectral_residuals` encodes a snapshot sequence and
checks, mode by mode, that the amplitude at the next step equals the eigenvalue times
the amplitude at this step. Use snapshots that were not used for training.

Residuals are measured in the learned latent space, so compare them between modes of one
model, not between models. For residuals on a dictionary you choose, which converge to
those of the Koopman operator as data grow, use ResDMD:
:func:`~koopman_graph.analysis.resdmd`.

See Also
--------
:func:`~koopman_graph.analysis.resdmd`
    Residuals on a fixed dictionary of observables.

References
----------
Colbrook, M. J. and Townsend, A. (2023/2024). Rigorous data-driven computation
of spectral properties of Koopman operators for dynamical systems.
*Communications on Pure and Applied Mathematics*, 77(1), 221–283.
https://doi.org/10.1002/cpa.22125 (``ColbrookTownsend2023ResDMD``)

Colbrook, M. J., Ayton, L. J., and Szőke, M. (2023). Residual dynamic mode
decomposition: robust and verified Koopmanism. *Journal of Fluid Mechanics*,
955, A21. https://doi.org/10.1017/jfm.2022.1052
(``Colbrook2023ResidualDMD``)
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.data import GraphSnapshotSequence, resolve_sequence
from koopman_graph.data.validation import (
    warn_about_ignored_masks,
    warn_about_ignored_times,
)
from koopman_graph.graph_utils.topology import (
    resolve_edge_index,
    resolve_edge_weight,
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
)
from koopman_graph.protocols import ModeShapeModel
from koopman_graph.spectrum_types import (
    KoopmanSpectrum,
    discretize_generator_spectrum,
)


@dataclass(frozen=True)
class SpectralResidualReport:
    """Residual of every mode of a model on one snapshot sequence.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex one-step eigenvalues with shape ``(latent_dim,)``, in the order of the
        spectrum. ``latent_dim`` is ``N * d`` for operators that couple nodes.
    residuals : Tensor
        Residuals with shape ``(latent_dim,)``. ``+inf`` marks a mode whose amplitude in
        the sequence is zero up to rounding, so the data say nothing about it.
    num_pairs : int
        Number of pairs of consecutive snapshots.
    tolerance : float
        Largest residual accepted by :meth:`trustworthy_mask`.
    """

    eigenvalues: Tensor
    residuals: Tensor
    num_pairs: int
    tolerance: float

    def trustworthy_mask(self) -> Tensor:
        """Return which modes have a residual of at most ``tolerance``.

        Returns
        -------
        Tensor
            Boolean tensor with shape ``(latent_dim,)``.
        """
        return self.residuals <= self.tolerance


def spectral_residuals(
    model: ModeShapeModel,
    sequence: GraphSnapshotSequence | Sequence[Data],
    *,
    spectrum: KoopmanSpectrum | None = None,
    tolerance: float = 1e-2,
    edge_index: Tensor | None = None,
    edge_weight: Tensor | None = None,
    delta_t: float | None = None,
) -> SpectralResidualReport:
    """Measure how well each Koopman mode predicts its own next amplitude.

    Use snapshots that were not used for training. On the training sequence the residual
    only measures the quality of the fit.

    For each eigenpair :math:`(\\lambda_i, v_i)`, the amplitude :math:`a_i(t)` is the
    coefficient of :math:`v_i` in the encoded state :math:`z_t`. The residual is

    .. math::

        \\mathrm{res}_i^2 =
        \\frac{\\sum_t |a_i(t+1) - \\lambda_i a_i(t)|^2}
             {\\sum_t |a_i(t)|^2}

    where the sum also runs over nodes for per-node operators. It is a relative one-step
    error: 0.05 means that the mode predicts its next amplitude up to 5 percent. Treat
    modes above ``tolerance`` as artifacts of the fit, and raise ``tolerance`` for noisy
    data.

    :math:`\\lambda_i` is always a one-step multiplier. Eigenvalues of a generator are
    mapped through :math:`e^{\\mu_i\\Delta t}` first. A mode whose amplitude is zero up
    to rounding gets ``+inf``, because the sequence says nothing about it.

    The step tested is ``z_{t+1} = K z_t`` over one time step of the model. The effect
    of controls counts as error, and timestamps and masks are ignored, each with a
    warning.

    For residuals on a dictionary you choose, use ResDMD
    (:func:`~koopman_graph.analysis.resdmd`).

    Parameters
    ----------
    model : ModeShapeModel
        Model with ``encode`` and ``spectrum``, such as
        :class:`~koopman_graph.model.GraphKoopmanModel`.
    sequence : GraphSnapshotSequence or sequence of Data
        Snapshots to test the modes on, at least ``n_delays + 1``.
    spectrum : KoopmanSpectrum or None, optional
        Spectrum to test. ``None`` (default) computes it from ``model``, on the graph of
        the first snapshot when the operator couples nodes. Generator spectra are
        converted to steps of ``delta_t``.
    tolerance : float, optional
        Largest residual accepted by :meth:`SpectralResidualReport.trustworthy_mask`.
        Must be positive. Default is ``1e-2``.
    edge_index : Tensor or None, optional
        Edges to use instead of those stored in the snapshots.
    edge_weight : Tensor or None, optional
        Edge weights for ``edge_index``.
    delta_t : float or None, optional
        Time between snapshots for continuous models. ``None`` (default) uses
        ``model.time_step``.

    Returns
    -------
    SpectralResidualReport
        Eigenvalues, residuals, number of pairs, and tolerance.

    Raises
    ------
    ValueError
        If ``tolerance`` or ``delta_t`` is not positive, the sequence is too short, the
        spectrum does not fit the latent state, or the graph cannot be determined.

    Warns
    -----
    UserWarning
        If the sequence has controls, missing readings, or uneven timestamps, or if
        its timestamps differ from the time step of a continuous model.

    See Also
    --------
    :func:`~koopman_graph.analysis.resdmd`
        Residuals on a fixed dictionary of observables.

    Examples
    --------
    No mode of an untrained model agrees with the data:

    >>> import torch
    >>> from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
    >>> from koopman_graph.analysis import spectral_residuals
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> sequence = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=6, num_timesteps=20, in_channels=2, seed=0
    ... )
    >>> _ = torch.manual_seed(0)
    >>> model = GraphKoopmanModel(
    ...     GNNEncoder(2, 16, 4), GNNDecoder(4, 16, 2), latent_dim=4, time_step=0.1
    ... )
    >>> report = spectral_residuals(model, sequence, tolerance=0.1)
    >>> report.trustworthy_mask()
    tensor([False, False, False, False])
    """
    if tolerance <= 0:
        msg = f"tolerance must be positive, got {tolerance}"
        raise ValueError(msg)

    snapshots = resolve_sequence(sequence)
    needed = getattr(model, "n_delays", 1) + 1
    if snapshots.num_timesteps < needed:
        msg = (
            f"spectral_residuals requires at least {needed} snapshots, "
            f"got {snapshots.num_timesteps}"
        )
        raise ValueError(msg)
    warn_about_ignored_masks(snapshots, "spectral_residuals")
    warn_about_ignored_times(
        snapshots,
        float(delta_t or model.time_step)
        if getattr(model, "is_continuous", False)
        else None,
        "spectral_residuals",
    )
    if snapshots.has_controls:
        warnings.warn(
            "spectral_residuals tests the step without controls, so their effect "
            "counts as error of the modes.",
            UserWarning,
            stacklevel=2,
        )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if spectrum is None:
                resolved_spectrum = _resolve_spectrum(
                    model,
                    snapshots,
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                    delta_t=delta_t,
                )
            elif spectrum.is_generator:
                resolved_spectrum = discretize_generator_spectrum(
                    spectrum, _resolve_horizon(model, delta_t)
                )
            else:
                resolved_spectrum = spectrum
            latents = _encode_latent_trajectory(
                model,
                snapshots,
                edge_index=edge_index,
                edge_weight=edge_weight,
            )
            residuals, num_pairs = _compute_mode_residuals(
                resolved_spectrum,
                latents,
            )
    finally:
        model.train(was_training)

    return SpectralResidualReport(
        eigenvalues=resolved_spectrum.eigenvalues.detach().clone(),
        residuals=residuals,
        num_pairs=num_pairs,
        tolerance=float(tolerance),
    )


def _resolve_horizon(model: ModeShapeModel, delta_t: float | None) -> float:
    """Return the time step used to convert a generator spectrum.

    Parameters
    ----------
    model : ModeShapeModel
        Model providing ``resolve_delta_t``.
    delta_t : float or None
        Requested time step, or ``None`` for ``model.time_step``.

    Returns
    -------
    float
        Time step in the model's time unit.

    Raises
    ------
    ValueError
        If the time step is not positive.
    """
    horizon = (
        float(delta_t) if delta_t is not None else float(model.resolve_delta_t(None))
    )
    if horizon <= 0:
        msg = f"delta_t must be positive, got {horizon}"
        raise ValueError(msg)
    return horizon


def _resolve_spectrum(
    model: ModeShapeModel,
    sequence: GraphSnapshotSequence,
    *,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
    delta_t: float | None,
) -> KoopmanSpectrum:
    """Compute the one-step spectrum on the graph of the first snapshot.

    Parameters
    ----------
    model : ModeShapeModel
        Model providing ``spectrum``.
    sequence : GraphSnapshotSequence
        Sequence whose first snapshot supplies the graph.
    edge_index : Tensor or None
        Edges to use instead of those of the first snapshot.
    edge_weight : Tensor or None
        Edge weights for ``edge_index``.
    delta_t : float or None
        Time step for continuous models.

    Returns
    -------
    KoopmanSpectrum
        Spectrum of one-step multipliers.

    Raises
    ------
    ValueError
        If a hypergraph model has no hyperedges in the first snapshot, or ``delta_t`` is
        not positive.
    """
    reference = sequence[0]
    edges = resolve_edge_index(reference, edge_index)
    weights = resolve_edge_weight(reference, edge_weight)
    if getattr(model, "node_kinds", False) or getattr(model, "edge_kinds", False):
        # The kinds of nodes and edges are attributes of the snapshot.
        graph = copy.copy(reference)
        graph.edge_index, graph.edge_weight = edges, weights
        return model.spectrum(graph)
    num_nodes = (
        int(reference.num_nodes)
        if reference.num_nodes is not None
        else int(reference.x.size(0))
    )

    uses_graph = bool(getattr(model, "uses_graph_koopman", False))
    uses_continuous_graph = bool(getattr(model, "uses_continuous_graph_koopman", False))
    uses_hypergraph = bool(getattr(model, "uses_hypergraph_koopman", False))
    is_continuous = bool(getattr(model, "is_continuous", False))

    kwargs: dict[str, object] = {}
    if uses_graph or uses_continuous_graph:
        kwargs["edge_index"] = edges
        kwargs["num_nodes"] = num_nodes
        kwargs["edge_weight"] = weights
    if uses_hypergraph:
        hyperedge_index = snapshot_hyperedge_index(reference)
        if hyperedge_index is None:
            msg = (
                "hypergraph spectrum requires hyperedge_index on the reference snapshot"
            )
            raise ValueError(msg)
        kwargs["hyperedge_index"] = hyperedge_index
        kwargs["hyperedge_weight"] = snapshot_hyperedge_weight(reference)
        kwargs["num_nodes"] = num_nodes

    if not is_continuous:
        return model.spectrum(**kwargs)  # type: ignore[arg-type]
    # Without delta_t every continuous operator returns its generator
    # spectrum, so mu -> exp(mu dt) is applied here for all of them.
    horizon = _resolve_horizon(model, delta_t)
    generator = model.spectrum(**kwargs)  # type: ignore[arg-type]
    return discretize_generator_spectrum(generator, horizon)


def _encode_latent_trajectory(
    model: ModeShapeModel,
    sequence: GraphSnapshotSequence,
    *,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
) -> list[Tensor]:
    """Encode every snapshot of a sequence.

    Parameters
    ----------
    model : ModeShapeModel
        Model providing ``encode`` and optionally ``encode_at``.
    sequence : GraphSnapshotSequence
        Snapshots to encode.
    edge_index : Tensor or None
        Edges to use instead of those stored in the snapshots.
    edge_weight : Tensor or None
        Edge weights for ``edge_index``.

    Returns
    -------
    list of Tensor
        One latent tensor with shape ``(N, d)`` per snapshot that has a full history.
    """
    encode_at = getattr(model, "encode_at", None)
    latents: list[Tensor] = []
    # The first states of a delay model see zeros instead of a history: leave them out.
    for index in range(getattr(model, "n_delays", 1) - 1, sequence.num_timesteps):
        if callable(encode_at) and edge_index is None and edge_weight is None:
            latent = encode_at(sequence, index)
        else:
            snapshot = sequence[index]
            edges = resolve_edge_index(snapshot, edge_index)
            weights = resolve_edge_weight(snapshot, edge_weight)
            latent = model.encode(snapshot, edges, weights)
        latents.append(latent.detach())
    return latents


def _compute_mode_residuals(
    spectrum: KoopmanSpectrum,
    latents: Sequence[Tensor],
) -> tuple[Tensor, int]:
    """Compute the residual of every mode over consecutive latent states.

    Parameters
    ----------
    spectrum : KoopmanSpectrum
        Spectrum of one-step multipliers.
    latents : sequence of Tensor
        Encoded snapshots in time order.

    Returns
    -------
    residuals : Tensor
        Non-negative real residuals with shape ``(latent_dim,)``; ``+inf``
        for modes whose amplitude is zero up to rounding.
    num_pairs : int
        Number of consecutive pairs used.

    Raises
    ------
    ValueError
        If there are fewer than two latent states.
    """
    if len(latents) < 2:
        msg = "residual computation requires at least two latent frames"
        raise ValueError(msg)

    home = spectrum.eigenvalues.device
    spectrum = replace(
        spectrum,
        eigenvalues=_linalg.on_solver_device(spectrum.eigenvalues),
        eigenvectors=_linalg.on_solver_device(spectrum.eigenvectors),
    )
    latents = [_linalg.on_solver_device(latent) for latent in latents]
    spectral_dim = int(spectrum.eigenvalues.numel())
    device = spectrum.eigenvalues.device
    numerators = torch.zeros(spectral_dim, dtype=torch.float64, device=device)
    denominators = torch.zeros(spectral_dim, dtype=torch.float64, device=device)
    num_pairs = 0

    for index in range(len(latents) - 1):
        state = _prepare_amplitude_state(latents[index], spectral_dim)
        next_state = _prepare_amplitude_state(latents[index + 1], spectral_dim)
        amplitudes = spectrum.mode_amplitudes(state)
        next_amplitudes = spectrum.mode_amplitudes(next_state)
        predicted = amplitudes * spectrum.eigenvalues.to(
            dtype=amplitudes.dtype,
            device=amplitudes.device,
        )
        error = next_amplitudes - predicted
        # Sum over nodes and other leading dimensions; keep the mode axis.
        reduce_dims = tuple(range(error.ndim - 1))
        if reduce_dims:
            numerators = numerators + error.abs().square().sum(dim=reduce_dims).to(
                dtype=torch.float64,
                device=device,
            )
            denominators = denominators + amplitudes.abs().square().sum(
                dim=reduce_dims
            ).to(dtype=torch.float64, device=device)
        else:
            numerators = numerators + error.abs().square().to(
                dtype=torch.float64,
                device=device,
            )
            denominators = denominators + amplitudes.abs().square().to(
                dtype=torch.float64,
                device=device,
            )
        num_pairs += 1

    # Rounding leaves amplitudes of order eps * ||z|| in modes the data never
    # excites. Their residual is undefined, not zero.
    precision = torch.finfo(latents[0].dtype).eps * spectral_dim
    excited = denominators > denominators.sum() * precision**2
    residuals = torch.where(
        excited,
        torch.sqrt(
            numerators
            / torch.where(excited, denominators, torch.ones_like(denominators))
        ),
        torch.full_like(numerators, float("inf")),
    )
    if home.type == "mps":
        # Apple GPUs have no double precision.
        residuals = residuals.to(dtype=torch.float32).to(device=home)
    return residuals, num_pairs


def _prepare_amplitude_state(latent: Tensor, spectral_dim: int) -> Tensor:
    """Reshape a latent state to match the size of the spectrum.

    Per-node spectra need shape ``(N, d)``. Spectra of size ``N * d`` need the flattened
    state.

    Parameters
    ----------
    latent : Tensor
        Encoded snapshot.
    spectral_dim : int
        Number of eigenvalues.

    Returns
    -------
    Tensor
        Latent state whose last axis has length ``spectral_dim``.

    Raises
    ------
    ValueError
        If the latent shape does not fit ``spectral_dim``.
    """
    if latent.ndim == 0:
        msg = f"latent state must be at least 1-D, got shape {tuple(latent.shape)}"
        raise ValueError(msg)
    if latent.shape[-1] == spectral_dim:
        return latent
    flat = latent.reshape(-1)
    if flat.numel() != spectral_dim:
        msg = (
            "latent state is incompatible with spectrum dimension "
            f"{spectral_dim}: got shape {tuple(latent.shape)} "
            f"(flattened length {flat.numel()})"
        )
        raise ValueError(msg)
    return flat
