"""Online updates of the operator by recursive least squares."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.adaptation.rls import AdaptationStepResult, RecursiveKoopmanAdapter
from koopman_graph.operators.contract import KoopmanOperatorContract
from koopman_graph.protocols import DynamicsMode

EncodeSnapshotFn = Callable[[Data], Tensor]


def enable_online_adaptation(
    *,
    encoder: nn.Module,
    decoder: nn.Module,
    koopman: KoopmanOperatorContract,
    is_continuous: bool,
    forgetting_factor: float = 0.99,
    regularization: float = 1e3,
    time_step: float | None = None,
) -> RecursiveKoopmanAdapter:
    """Freeze the encoder and decoder and build a recursive least-squares adapter.

    Parameters
    ----------
    encoder, decoder : nn.Module
        Modules to freeze.
    koopman : KoopmanOperatorContract
        Operator with ``"dense"`` parameterization. Its matrix is the first estimate.
    is_continuous : bool
        Whether the operator is a continuous-time generator.
    forgetting_factor : float, optional
        Weight of the past, in ``(0, 1]``, applied once per snapshot. Default is
        ``0.99``.
    regularization : float, optional
        Initial scale of the covariance matrix. Default is ``1e3``.
    time_step : float or None, optional
        Interval over which a continuous operator is converted to a step map before the
        first update. ``None`` means ``1.0``. Updates use their own interval.

    Returns
    -------
    RecursiveKoopmanAdapter
        The adapter.

    Raises
    ------
    ValueError
        If the parameterization is not ``"dense"``.
    TypeError
        If the operator is not a per-node operator.
    """
    if koopman.parameterization != "dense":
        msg = (
            "Online adaptation requires dense Koopman parameterization; "
            f"got {koopman.parameterization!r}."
        )
        raise ValueError(msg)

    mode: DynamicsMode = "continuous" if is_continuous else "discrete"
    # Build the adapter first: if the operator is unsupported, nothing gets frozen.
    adapter = RecursiveKoopmanAdapter.from_operator(
        koopman,
        mode=mode,
        forgetting_factor=forgetting_factor,
        regularization=regularization,
        delta_t=1.0 if time_step is None else float(time_step),
    )
    freeze_modules((encoder, decoder))
    return adapter


def run_adapt_step(
    adapter: RecursiveKoopmanAdapter,
    *,
    encode: EncodeSnapshotFn,
    koopman: KoopmanOperatorContract,
    is_continuous: bool,
    time_step: float,
    snapshot_t: Data,
    snapshot_tp1: Data,
    control: Tensor | None = None,
    delta_t: float | Tensor | None = None,
) -> AdaptationStepResult:
    """Update the operator from one observed transition.

    Parameters
    ----------
    adapter : RecursiveKoopmanAdapter
        Adapter that holds the current estimate.
    encode : callable
        Maps a snapshot to latent coordinates.
    koopman : KoopmanOperatorContract
        Operator that receives the new estimate.
    is_continuous : bool
        Whether the operator is a continuous-time generator.
    time_step : float
        Interval used for a continuous operator when ``delta_t`` is omitted.
    snapshot_t, snapshot_tp1 : Data
        Snapshots before and after the step.
    control : Tensor or None, optional
        Control input during the step.
    delta_t : float, Tensor, or None, optional
        Time between the snapshots, for continuous models.

    Returns
    -------
    AdaptationStepResult
        Diagnostics of the update.
    """
    resolved_delta = delta_t
    if is_continuous and resolved_delta is None:
        resolved_delta = time_step

    with torch.no_grad():
        z_t = encode(snapshot_t)
        z_tp1 = encode(snapshot_tp1)
        result = adapter.update(
            z_t,
            z_tp1,
            control=control,
            delta_t=resolved_delta,
        )
        adapter.apply_to(koopman)
    return result


def disable_online_adaptation(
    *,
    encoder: nn.Module,
    decoder: nn.Module,
    unfreeze: bool = True,
) -> None:
    """Make the encoder and decoder trainable again.

    Parameters
    ----------
    encoder, decoder : nn.Module
        Modules frozen by :func:`enable_online_adaptation`.
    unfreeze : bool, optional
        ``False`` leaves them frozen. Default is ``True``.
    """
    if not unfreeze:
        return
    for parameter in encoder.parameters():
        parameter.requires_grad_(True)
    for parameter in decoder.parameters():
        parameter.requires_grad_(True)


def freeze_modules(modules: Iterable[nn.Module]) -> None:
    """Set ``requires_grad=False`` on all parameters of the given modules.

    Parameters
    ----------
    modules : Iterable[nn.Module]
        Modules to freeze.
    """
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(False)
