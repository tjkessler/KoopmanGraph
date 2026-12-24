"""Depth-2 multi-resolution DMD baseline.

Builds a coarse root DMD on the full window plus two child DMDs on
half-window residuals after a slow-mode filter (Kutz, Fu & Brunton, 2016,
"Multiresolution Dynamic Mode Decomposition", SIAM J. Appl. Dyn. Syst.
15(2), 713-735, truncated at depth 2). The published method is a
decomposition of a recorded window; it does not define a forecast. Here
``predict`` evolves the slow part with the root operator and the remainder
with the operator of the most recent half window, so it tracks fast dynamics
that changed during training. On noise-free linear data both parts agree with
:class:`~koopman_graph.baselines.DMDBaseline`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.baselines.base import (
    ClassicalBaseline,
    RankSpec,
    check_initial_graph,
    check_training_data,
    copy_topology,
    fit_row_operator,
    flatten_snapshots,
    require_static_topology,
    resolve_fit_rank,
)
from koopman_graph.data import (
    GraphSnapshotSequence,
    resolve_sequence,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum


@dataclass
class MRDMDNode:
    """One node in a depth-2 multi-resolution DMD tree.

    Parameters
    ----------
    level : int
        Tree depth (``0`` root, ``1`` children).
    start : int
        Inclusive snapshot index in the training window.
    stop : int
        Exclusive snapshot index.
    K : Tensor
        Local row-convention operator for this window.
    eigenvalues : Tensor
        Eigenvalues of ``K``.
    children : list of MRDMDNode
        Child nodes (empty at leaves).
    """

    level: int
    start: int
    stop: int
    K: Tensor
    eigenvalues: Tensor
    children: list[MRDMDNode] = field(default_factory=list)


def _slow_mode_mask(
    eigenvalues: Tensor,
    num_timesteps: int,
    max_cycles: float = 1.0,
) -> Tensor:
    """Return a boolean mask for slow eigenvalues.

    A mode is slow when ``|log(λ)| <= 2π max_cycles / T``. Using the complex
    logarithm counts growth and decay as well as rotation, so a rapidly
    decaying real mode is not slow.

    Parameters
    ----------
    eigenvalues : Tensor
        Complex discrete eigenvalues.
    num_timesteps : int
        Window length ``T``.
    max_cycles : float, optional
        Largest number of cycles over the window that counts as slow.

    Returns
    -------
    Tensor
        Boolean mask with the shape of ``eigenvalues``.
    """
    rate = torch.log(eigenvalues.to(torch.complex128)).abs()
    return rate <= 2.0 * math.pi * max_cycles / float(num_timesteps)


def _slow_projector(operator: Tensor, num_timesteps: int, max_cycles: float) -> Tensor:
    """Spectral projector onto the slow eigenspace of ``operator``.

    Parameters
    ----------
    operator : Tensor
        Root Koopman matrix ``K`` with ``x_next = x @ K.T``.
    num_timesteps : int
        Training window length.
    max_cycles : float
        Slow-mode threshold, see :func:`_slow_mode_mask`.

    Returns
    -------
    Tensor
        Complex matrix ``P = V_slow W_slow`` commuting with ``K``.
    """
    eigenvalues, eigenvectors = torch.linalg.eig(operator.to(dtype=torch.complex128))
    slow = _slow_mode_mask(eigenvalues, num_timesteps, max_cycles)
    dual = _linalg.pinv(eigenvectors)
    return eigenvectors[:, slow] @ dual[slow]


def _slow_trajectory(
    states: Tensor,
    operator: Tensor,
    max_cycles: float = 1.0,
) -> Tensor:
    """Reconstruct the slow-mode trajectory under ``operator``.

    Parameters
    ----------
    states : Tensor
        Training states ``(T, state_dim)``.
    operator : Tensor
        Root Koopman matrix ``K`` with ``x_next = x @ K.T``.
    max_cycles : float, optional
        Slow-mode threshold, see :func:`_slow_mode_mask`.

    Returns
    -------
    Tensor
        Slow reconstruction with the same shape as ``states``.
    """
    num_timesteps = int(states.shape[0])
    working = operator.to(dtype=torch.complex128)
    eigenvalues, eigenvectors = torch.linalg.eig(working)
    slow = _slow_mode_mask(eigenvalues, num_timesteps, max_cycles)
    if not bool(slow.any()):
        return torch.zeros_like(states)

    initial = states[0].to(dtype=torch.complex128)
    coefficients = torch.linalg.solve(eigenvectors, initial)
    slow_coefficients = torch.where(slow, coefficients, torch.zeros_like(coefficients))
    trajectory = []
    for step in range(num_timesteps):
        amplitudes = slow_coefficients * (eigenvalues**step)
        reconstructed = eigenvectors @ amplitudes
        trajectory.append(reconstructed.real.to(dtype=states.dtype))
    return torch.stack(trajectory, dim=0)


class MRDMDBaseline(ClassicalBaseline):
    """Two-level multi-resolution DMD, for fast dynamics that change over time.

    Fits a root DMD on the full sequence, subtracts a slow-mode
    reconstruction, and fits child DMDs on each residual half-window.
    Forecasts use ``K = K_root P + K_last (I - P)``, where ``P`` projects
    onto the slow root modes and ``K_last`` is the operator of the most
    recent half window. When that window has fewer transitions than the
    residual has dimensions, ``K_last`` is underdetermined; forecasts then use
    the root operator, i.e. plain DMD, and ``fit`` warns. Set ``rank`` to
    avoid this for large states. ``root.K`` is always the full-window DMD
    operator.

    Edges are ignored.

    Parameters
    ----------
    time_step : float, optional
        Physical duration represented by one snapshot transition. Used by
        :meth:`spectrum`. Default is ``1.0``.
    rank : int or None or {"auto"}, optional
        Truncated-SVD rank for each window fit. Default is ``None``.
    max_cycles : float, optional
        Modes with ``|log λ| <= 2π max_cycles / T`` belong to the slow level.
        Default is ``1.0``.
    """

    def __init__(
        self,
        *,
        time_step: float = 1.0,
        rank: RankSpec = None,
        max_cycles: float = 1.0,
    ) -> None:
        """Initialize the depth-2 mrDMD baseline.

        Parameters
        ----------
        time_step : float, optional
            Physical duration of one snapshot transition. Default ``1.0``.
        rank : int or None or {"auto"}, optional
            Truncated-SVD rank for each window fit. Default ``None``.
        max_cycles : float, optional
            Slow-mode threshold in cycles per window. Default ``1.0``.

        Raises
        ------
        ValueError
            If ``max_cycles`` is not positive.
        """
        super().__init__(time_step=time_step, rank=rank)
        if not max_cycles > 0.0:
            msg = f"max_cycles must be positive, got {max_cycles}"
            raise ValueError(msg)
        self.max_cycles = float(max_cycles)
        self.root: MRDMDNode | None = None

    def _is_fitted(self) -> bool:
        """Return whether the root operator has been fit.

        Returns
        -------
        bool
            ``True`` when the root operator is available.
        """
        return self.K is not None and self.root is not None

    def fit(
        self,
        sequence: GraphSnapshotSequence | Sequence[Data],
    ) -> MRDMDBaseline:
        """Fit a depth-2 multi-resolution DMD tree.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Training snapshots with shared topology. Requires at least four
            snapshots so each half-window has two or more samples.

        Returns
        -------
        MRDMDBaseline
            The fitted baseline (``self``) for sklearn-style chaining.

        Raises
        ------
        ValueError
            If fewer than four snapshots are provided, topology varies, or
            rank is invalid.
        """
        resolved = resolve_sequence(sequence)
        check_training_data(resolved)
        require_static_topology(resolved)
        if resolved.num_timesteps < 4:
            msg = (
                "MRDMDBaseline.fit requires at least four snapshots for a depth-2 tree"
            )
            raise ValueError(msg)

        states = flatten_snapshots(resolved)
        left = states[:-1]
        self.selected_rank = resolve_fit_rank(left, self.rank)
        k_root = fit_row_operator(left, states[1:], self.selected_rank)
        root_eigs = torch.linalg.eigvals(k_root.to(dtype=torch.complex128))

        slow = _slow_trajectory(states, k_root, self.max_cycles)
        residual = states - slow
        midpoint = residual.shape[0] // 2
        children: list[MRDMDNode] = []
        for start, stop in ((0, midpoint), (midpoint, residual.shape[0])):
            window = residual[start:stop]
            if window.shape[0] < 2:
                continue
            child_left = window[:-1]
            child_rank = resolve_fit_rank(child_left, self.rank)
            child_k = fit_row_operator(child_left, window[1:], child_rank)
            children.append(
                MRDMDNode(
                    level=1,
                    start=start,
                    stop=stop,
                    K=child_k,
                    eigenvalues=torch.linalg.eigvals(
                        child_k.to(dtype=torch.complex128)
                    ),
                )
            )

        self.root = MRDMDNode(
            level=0,
            start=0,
            stop=int(states.shape[0]),
            K=k_root,
            eigenvalues=root_eigs,
            children=children,
        )
        self.K = self._forecast_operator(k_root, children[-1].K, states, residual)
        self.num_nodes = resolved.num_nodes
        self.in_channels = resolved.in_channels
        self.state_dim = states.shape[1]
        return self

    def _forecast_operator(
        self,
        root: Tensor,
        latest: Tensor,
        states: Tensor,
        residual: Tensor,
    ) -> Tensor:
        """Combine slow root dynamics with the latest fast dynamics.

        Parameters
        ----------
        root : Tensor
            Full-window operator ``(state_dim, state_dim)``.
        latest : Tensor
            Operator fitted on the last residual half window.
        states : Tensor
            Training states ``(T, state_dim)``.
        residual : Tensor
            Training states minus the slow reconstruction ``(T, state_dim)``.

        Returns
        -------
        Tensor
            One-step operator ``K_root P + K_last (I - P)``.
        """
        num_timesteps = int(states.shape[0])
        available = num_timesteps - num_timesteps // 2 - 1
        rounding = (
            max(states.shape)
            * torch.finfo(states.dtype).eps
            * _linalg.spectral_norm(states)
        )
        required = int((_linalg.svdvals(residual) > rounding).sum())
        if self.selected_rank is not None:
            required = min(required, self.selected_rank)
        if required == 0:
            return root
        if available < required:
            warnings.warn(
                f"mrDMD: the last half window has {available} transitions for "
                f"a residual of dimension {required}; forecasts use the root "
                "operator and equal plain DMD. Lower rank= to use the fast "
                "level.",
                UserWarning,
                stacklevel=3,
            )
            return root
        projector = _slow_projector(root, num_timesteps, self.max_cycles)
        identity = torch.eye(root.shape[0], dtype=projector.dtype, device=root.device)
        combined = root.to(projector.dtype) @ projector + latest.to(projector.dtype) @ (
            identity - projector
        )
        return combined.real.to(dtype=root.dtype)

    def predict(self, initial_graph: Data, steps: int) -> list[Data]:
        """Autoregressively predict with the combined operator (Data-only).

        Parameters
        ----------
        initial_graph : Data
            Starting snapshot, ``x`` of shape ``(num_nodes, in_channels)``.
        steps : int
            Number of future steps to predict, ``>= 1``.

        Returns
        -------
        list of Data
            ``steps`` snapshots (initial state excluded) with copied topology.

        Raises
        ------
        ValueError
            If ``steps`` is below 1.
        """
        operator = self._require_operator()
        num_nodes, in_channels = self._require_graph_metadata()
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        check_initial_graph(
            initial_graph,
            num_nodes=num_nodes,
            in_channels=in_channels,
        )

        state = initial_graph.x.reshape(-1)
        topology = copy_topology(initial_graph)
        predictions: list[Data] = []
        for _ in range(steps):
            state = state @ operator.T
            x = state.reshape(num_nodes, in_channels)
            predictions.append(Data(x=x, **topology))
        return predictions

    def spectrum(self) -> KoopmanSpectrum:
        """Return the spectrum of the combined forecast operator.

        Returns
        -------
        KoopmanSpectrum
            Eigenpairs by descending magnitude; rates and frequencies use
            ``time_step``.
        """
        return compute_spectrum(self._require_operator(), self.time_step)
