"""Dynamic Mode Decomposition baseline on flattened node states."""

from __future__ import annotations

from collections.abc import Sequence

from torch_geometric.data import Data

from koopman_graph.baselines.base import (
    ClassicalBaseline,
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


class DMDBaseline(ClassicalBaseline):
    """Dynamic mode decomposition: one linear map for the whole flattened network.

    Each snapshot becomes one vector of length ``num_nodes * in_channels``, and ``x_next
    = x @ K.T`` is fitted by least squares. Edges are ignored. Use it for clean, linear
    data on a fixed set of nodes. With measurement noise, prefer
    :class:`~koopman_graph.baselines.OptDMDBaseline` or
    :class:`~koopman_graph.baselines.TLSDMDBaseline`; for few snapshots or other graphs,
    use :class:`~koopman_graph.baselines.GraphDMDBaseline`.

    Parameters
    ----------
    time_step : float, optional
        Physical duration represented by one snapshot transition. Used by
        :meth:`spectrum`. Default is ``1.0``.
    rank : int or None or {"auto"}, optional
        Optional truncated-SVD rank for the data matrix. ``None`` uses the full
        least-squares solution. ``"auto"`` selects the Gavish–Donoho
        unknown-``σ`` median hard threshold. Default is ``None``.

    Examples
    --------
    >>> import torch
    >>> from koopman_graph.baselines import DMDBaseline
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> sequence = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=4, num_timesteps=40, in_channels=1, seed=0
    ... )
    >>> model = DMDBaseline(time_step=0.1).fit(sequence)
    >>> forecast = model.predict(sequence[0], steps=5)
    >>> torch.allclose(forecast[-1].x, sequence[5].x, atol=1e-4)
    True
    """

    def _is_fitted(self) -> bool:
        """Return whether the DMD operator has been fit.

        Returns
        -------
        bool
            ``True`` when ``K`` is available.
        """
        return self.K is not None

    def fit(
        self,
        sequence: GraphSnapshotSequence | Sequence[Data],
    ) -> DMDBaseline:
        """Fit the operator to consecutive snapshots.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Training snapshots with shared topology.

        Returns
        -------
        DMDBaseline
            The fitted baseline itself, so calls can be chained.

        Raises
        ------
        ValueError
            If fewer than two snapshots are provided, the sequence has dynamic
            topology, or rank is invalid.
        """
        resolved = resolve_sequence(sequence)
        check_training_data(resolved)
        require_static_topology(resolved)
        if resolved.num_timesteps < 2:
            msg = "DMDBaseline.fit requires at least two snapshots"
            raise ValueError(msg)

        states = flatten_snapshots(resolved)
        left = states[:-1]
        self.selected_rank = resolve_fit_rank(left, self.rank)
        self.K = fit_row_operator(left, states[1:], self.selected_rank)
        self.num_nodes = resolved.num_nodes
        self.in_channels = resolved.in_channels
        self.state_dim = states.shape[1]
        return self

    def predict(self, initial_graph: Data, steps: int) -> list[Data]:
        """Forecast ``steps`` snapshots from an initial snapshot.

        The forecast repeats ``x_next = x @ K.T``.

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
        """Return the DMD operator spectrum.

        Takes no kwargs (unlike continuous
        :meth:`~koopman_graph.model.GraphKoopmanModel.spectrum`).

        Returns
        -------
        KoopmanSpectrum
            Eigendecomposition and continuous-time mode characteristics of the
            fitted DMD operator.
        """
        return compute_spectrum(self._require_operator(), self.time_step)
