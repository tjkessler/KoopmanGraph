"""Total least squares dynamic mode decomposition.

Ordinary least squares assumes that only the later snapshot of a pair is noisy. Total
least squares treats both the same way, after a joint projection onto the leading
singular directions.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch_geometric.data import Data

from koopman_graph.baselines.base import (
    ClassicalBaseline,
    check_initial_graph,
    check_training_data,
    copy_topology,
    fit_tls_row_operator,
    flatten_snapshots,
    require_static_topology,
    resolve_fit_rank,
)
from koopman_graph.data import (
    GraphSnapshotSequence,
    resolve_sequence,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum


class TLSDMDBaseline(ClassicalBaseline):
    """Total least squares DMD, for noise in every snapshot.

    Ordinary DMD treats the earlier snapshot of each pair as exact, which biases
    eigenvalues toward decay. This fit treats both snapshots as noisy. The learned
    operator follows ``x_next = x @ K.T``, and edges are ignored.

    Parameters
    ----------
    time_step : float, optional
        Physical duration represented by one snapshot transition. Used by
        :meth:`spectrum`. Default is ``1.0``.
    rank : int or None or {"auto"}, optional
        Truncated-SVD rank for the joint data matrix. ``None`` keeps the
        largest rank for which total least squares is well posed, which drops
        directions that carry only noise; ``selected_rank`` stays ``None``.
        ``"auto"`` follows :class:`~koopman_graph.baselines.DMDBaseline`.
        Default is ``None``.
    """

    def _is_fitted(self) -> bool:
        """Return whether the TLS DMD operator has been fit.

        Returns
        -------
        bool
            ``True`` when ``K`` is available.
        """
        return self.K is not None

    def fit(
        self,
        sequence: GraphSnapshotSequence | Sequence[Data],
    ) -> TLSDMDBaseline:
        """Fit the TLS DMD operator from consecutive graph snapshots.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Training snapshots with shared topology.

        Returns
        -------
        TLSDMDBaseline
            The fitted baseline (``self``) for sklearn-style chaining.

        Raises
        ------
        ValueError
            If fewer than two snapshots are provided, the sequence has
            dynamic topology, or rank is invalid.
        """
        resolved = resolve_sequence(sequence)
        check_training_data(resolved)
        require_static_topology(resolved)
        if resolved.num_timesteps < 2:
            msg = "TLSDMDBaseline.fit requires at least two snapshots"
            raise ValueError(msg)

        states = flatten_snapshots(resolved)
        left = states[:-1]
        self.selected_rank = resolve_fit_rank(left, self.rank)
        self.K = fit_tls_row_operator(left, states[1:], self.selected_rank)
        self.num_nodes = resolved.num_nodes
        self.in_channels = resolved.in_channels
        self.state_dim = states.shape[1]
        return self

    def predict(self, initial_graph: Data, steps: int) -> list[Data]:
        """Autoregressively predict future graph snapshots (Data-only).

        Parameters
        ----------
        initial_graph : Data
            Initial graph snapshot. Its topology is copied to every prediction.
        steps : int
            Number of future snapshots to predict.

        Returns
        -------
        list of Data
            Predicted graph snapshots with the same node/feature shape as the
            fitted training data.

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
        """Return the TLS DMD operator spectrum.

        Returns
        -------
        KoopmanSpectrum
            Eigendecomposition and continuous-time mode characteristics of the
            fitted operator.
        """
        return compute_spectrum(self._require_operator(), self.time_step)
