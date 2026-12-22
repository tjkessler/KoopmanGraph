"""Forward-backward dynamic mode decomposition.

Least squares on noisy snapshots underestimates eigenvalue magnitudes. Fitting the data
forward and backward in time and combining both maps cancels most of that bias.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch_geometric.data import Data

from koopman_graph.baselines.base import (
    ClassicalBaseline,
    check_initial_graph,
    check_training_data,
    copy_topology,
    fit_fb_row_operator,
    flatten_snapshots,
    require_static_topology,
    resolve_fit_rank,
)
from koopman_graph.data import (
    GraphSnapshotSequence,
    resolve_sequence,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum


class FBDMDBaseline(ClassicalBaseline):
    """Forward-backward DMD, which reduces the bias that noise adds to eigenvalues.

    Fits one map forward and one backward in time and returns the matrix square root of
    their combination, in the convention ``x_next = x @ K.T``. The state is the
    flattened snapshot, so edges are ignored.

    Prefer it to :class:`~koopman_graph.baselines.DMDBaseline` when decay rates come out
    too fast on noisy measurements.

    Parameters
    ----------
    time_step : float, optional
        Physical duration represented by one snapshot transition. Used by
        :meth:`spectrum`. Default is ``1.0``.
    rank : int or None or {"auto"}, optional
        Number of POD modes onto which both directional fits are projected.
        ``None`` keeps the numerical rank. ``"auto"`` selects the
        Gavish–Donoho unknown-``σ`` median hard threshold. Default is
        ``None``.
    """

    def _is_fitted(self) -> bool:
        """Return whether the forward–backward operator has been fit.

        Returns
        -------
        bool
            ``True`` when ``K`` is available.
        """
        return self.K is not None

    def fit(
        self,
        sequence: GraphSnapshotSequence | Sequence[Data],
    ) -> FBDMDBaseline:
        """Fit the forward–backward DMD operator from consecutive snapshots.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Training snapshots with shared topology.

        Returns
        -------
        FBDMDBaseline
            The fitted baseline (``self``) for sklearn-style chaining.

        Raises
        ------
        ValueError
            If fewer than two snapshots are provided, the sequence has
            dynamic topology, rank is invalid, or the backward map is
            singular.
        """
        resolved = resolve_sequence(sequence)
        check_training_data(resolved)
        require_static_topology(resolved)
        if resolved.num_timesteps < 2:
            msg = "FBDMDBaseline.fit requires at least two snapshots"
            raise ValueError(msg)

        states = flatten_snapshots(resolved)
        left = states[:-1]
        self.selected_rank = resolve_fit_rank(left, self.rank)
        self.K = fit_fb_row_operator(left, states[1:], self.selected_rank)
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
        """Return the forward–backward DMD operator spectrum.

        Returns
        -------
        KoopmanSpectrum
            Eigendecomposition and continuous-time mode characteristics of the
            fitted operator.
        """
        return compute_spectrum(self._require_operator(), self.time_step)
