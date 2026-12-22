"""Optimized dynamic mode decomposition by variable projection.

Fits a sum of exponentials to the whole trajectory with the method of Askham and Kutz
(2018), started from exact DMD. The bagging, eigenvalue constraints, and uncertainty
estimates of BOP-DMD are not implemented. ``fit_opt_row_operator`` in
``koopman_graph.baselines.base`` documents the solver.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch_geometric.data import Data

from koopman_graph.baselines.base import (
    ClassicalBaseline,
    RankSpec,
    check_initial_graph,
    check_training_data,
    copy_topology,
    fit_opt_row_operator,
    flatten_snapshots,
    require_static_topology,
    resolve_fit_rank,
)
from koopman_graph.data import (
    GraphSnapshotSequence,
    resolve_sequence,
)
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum


class OptDMDBaseline(ClassicalBaseline):
    """Optimized DMD: fit a sum of exponentials to the whole trajectory.

    Fits a sum of exponentials to the full trajectory instead of one-step pairs,
    starting from exact DMD and never ending with a larger misfit. This avoids the
    damping bias that noise causes in one-step fits, at a higher cost. The learned
    operator follows ``x_next = x @ K.T``, and edges are ignored.

    Parameters
    ----------
    time_step : float, optional
        Physical duration represented by one snapshot transition. Used by
        :meth:`spectrum`. Default is ``1.0``.
    rank : int or None or {"auto"}, optional
        Number of exponentials. ``None`` uses the numerical rank of the
        snapshots. Default is ``None``.
    max_iter : int, optional
        Maximum Levenberg–Marquardt trial steps. Default is ``100``.
    """

    def __init__(
        self,
        *,
        time_step: float = 1.0,
        rank: RankSpec = None,
        max_iter: int = 100,
    ) -> None:
        """Initialize the optimized DMD baseline.

        Parameters
        ----------
        time_step : float, optional
            Physical duration of one snapshot transition. Default ``1.0``.
        rank : int or None or {"auto"}, optional
            Number of exponentials. ``None`` (default) uses the numerical rank
            of the snapshots; ``"auto"`` uses an optimal hard threshold.
        max_iter : int, optional
            Maximum Levenberg-Marquardt trial steps, ``>= 1``. Default ``100``.

        Raises
        ------
        ValueError
            If ``max_iter`` is below 1.
        """
        super().__init__(time_step=time_step, rank=rank)
        if max_iter < 1:
            msg = f"max_iter must be >= 1, got {max_iter}"
            raise ValueError(msg)
        self.max_iter = int(max_iter)

    def _is_fitted(self) -> bool:
        """Return whether the optimized DMD operator has been fit.

        Returns
        -------
        bool
            ``True`` when ``K`` is available.
        """
        return self.K is not None

    def fit(
        self,
        sequence: GraphSnapshotSequence | Sequence[Data],
    ) -> OptDMDBaseline:
        """Fit the optimized DMD operator from consecutive snapshots.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Training snapshots with shared topology.

        Returns
        -------
        OptDMDBaseline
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
            msg = "OptDMDBaseline.fit requires at least two snapshots"
            raise ValueError(msg)

        states = flatten_snapshots(resolved)
        left = states[:-1]
        self.selected_rank = resolve_fit_rank(left, self.rank)
        self.K = fit_opt_row_operator(
            left,
            states[1:],
            self.selected_rank,
            max_iter=self.max_iter,
        )
        self.num_nodes = resolved.num_nodes
        self.in_channels = resolved.in_channels
        self.state_dim = states.shape[1]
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
        """Return the optimized DMD operator spectrum.

        Returns
        -------
        KoopmanSpectrum
            Eigenpairs by descending magnitude; rates and frequencies use
            ``time_step``.
        """
        return compute_spectrum(self._require_operator(), self.time_step)
