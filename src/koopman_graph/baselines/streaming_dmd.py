"""Dynamic mode decomposition that is updated one snapshot at a time.

A QR factorization of the source states is updated with every snapshot. The operator
matches a batch least-squares fit on the same pairs, without squaring the condition
number as accumulated Gram matrices would.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.baselines.base import (
    ClassicalBaseline,
    check_initial_graph,
    check_training_data,
    copy_topology,
    flatten_snapshots,
    require_static_topology,
    streaming_qr_update,
)
from koopman_graph.data import (
    GraphSnapshotSequence,
    resolve_sequence,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum


class StreamingDMDBaseline(ClassicalBaseline):
    """DMD for data streams: update the operator with each new snapshot.

    :meth:`fit` processes a sequence, and :meth:`update` adds one new
    snapshot after it. The learned operator follows
    ``x_next = x @ K.T``. State is an ``R`` factor and a rotated target
    matrix, each at most ``state_dim`` square and held in float64, so memory
    does not grow with the stream. Edges are ignored.

    Parameters
    ----------
    time_step : float, optional
        Physical duration represented by one snapshot transition. Used by
        :meth:`spectrum`. Default is ``1.0``.
    """

    def __init__(self, *, time_step: float = 1.0) -> None:
        """Initialize the streaming DMD baseline (rank is unused).

        Parameters
        ----------
        time_step : float, optional
            Physical duration of one snapshot transition. Default ``1.0``.
        """
        super().__init__(time_step=time_step, rank=None)
        self._factor: Tensor | None = None
        self._cross: Tensor | None = None
        self._last_state: Tensor | None = None

    def _is_fitted(self) -> bool:
        """Return whether at least one transition has been accumulated.

        Returns
        -------
        bool
            ``True`` when at least one transition has been seen.
        """
        return self.K is not None

    def fit(
        self,
        sequence: GraphSnapshotSequence | Sequence[Data],
    ) -> StreamingDMDBaseline:
        """Fit by accumulating all consecutive snapshot pairs.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Training snapshots with shared topology.

        Returns
        -------
        StreamingDMDBaseline
            The fitted baseline (``self``) for sklearn-style chaining.

        Raises
        ------
        ValueError
            If fewer than two snapshots are provided or topology varies.
        """
        resolved = resolve_sequence(sequence)
        check_training_data(resolved)
        require_static_topology(resolved)
        if resolved.num_timesteps < 2:
            msg = "StreamingDMDBaseline.fit requires at least two snapshots"
            raise ValueError(msg)

        states = flatten_snapshots(resolved)
        state_dim = int(states.shape[1])
        self._factor = torch.zeros(
            0, state_dim, dtype=torch.float64, device=states.device
        )
        self._cross = torch.zeros_like(self._factor)
        self._absorb(states[:-1], states[1:])
        self.selected_rank = None
        self.num_nodes = resolved.num_nodes
        self.in_channels = resolved.in_channels
        self.state_dim = state_dim
        self._last_state = states[-1].detach().clone()
        return self

    def _absorb(self, sources: Tensor, targets: Tensor) -> None:
        """Add transitions to the factorization and refresh ``K``.

        Parameters
        ----------
        sources, targets : Tensor
            Transition rows with shape ``(num_new, state_dim)``.
        """
        assert self._factor is not None and self._cross is not None
        self._factor, self._cross = streaming_qr_update(
            self._factor, self._cross, sources, targets
        )
        solution = _linalg.lstsq(self._factor, self._cross)
        self.K = solution.T.to(dtype=sources.dtype)

    def update(self, snapshot: Data) -> StreamingDMDBaseline:
        """Ingest one new snapshot and refresh the operator.

        Parameters
        ----------
        snapshot : Data
            Next graph snapshot after the current buffer.

        Returns
        -------
        StreamingDMDBaseline
            ``self`` after the incremental update.

        Raises
        ------
        RuntimeError
            If :meth:`fit` has not been called.
        ValueError
            If graph metadata does not match the fitted sequence.
        """
        if self._factor is None or self._cross is None or self._last_state is None:
            msg = "StreamingDMDBaseline.update requires a prior fit()"
            raise RuntimeError(msg)
        num_nodes, in_channels = self._require_graph_metadata()
        check_initial_graph(
            snapshot,
            num_nodes=num_nodes,
            in_channels=in_channels,
        )
        new_state = snapshot.x.reshape(-1).to(
            dtype=self._last_state.dtype,
            device=self._last_state.device,
        )
        self._absorb(self._last_state.unsqueeze(0), new_state.unsqueeze(0))
        self._last_state = new_state.detach().clone()
        return self

    def predict(self, initial_graph: Data, steps: int) -> list[Data]:
        """Autoregressively predict future graph snapshots (Data-only).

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
        """Return the streaming DMD operator spectrum.

        Returns
        -------
        KoopmanSpectrum
            Eigenpairs by descending magnitude; rates and frequencies use
            ``time_step``.
        """
        return compute_spectrum(self._require_operator(), self.time_step)
