"""Dynamic mode decomposition with one operator shared across a graph.

Classical DMD flattens ``N`` nodes into one vector and fits an ``N F × N F``
matrix. That needs about ``N F`` snapshots and says nothing about any other
graph. :class:`GraphDMDBaseline` fits the shared factors of

.. math::

    \\psi(Z_{t+1}) \\approx \\psi(Z_t) K_{self}^\\top
    + \\sum_{k=1}^{P} \\hat A^k \\psi(Z_t) K_k^\\top

by least squares, using every node at every time as a sample. A handful of
snapshots is enough when the shared form is right, and the fitted factors apply
to any graph.

There is no neural network and no iterative training, so this is the reference a
learned graph Koopman model should beat.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines.base import check_training_data, copy_topology
from koopman_graph.data import (
    GraphSnapshotSequence,
    MultiTrajectory,
    resolve_sequence,
)
from koopman_graph.data.scaling import stack_loss_masks
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.graph_types import GraphAdjacency
from koopman_graph.spectrum_types import KoopmanSpectrum

__all__ = ["GraphDMDBaseline", "GraphDictionary"]

GraphDictionary = Literal["linear", "affine", "quadratic"] | Callable[[Tensor], Tensor]


def _quadratic_terms(states: Tensor) -> Tensor:
    """Return every product ``x_i x_j`` with ``i <= j`` along the last axis.

    Parameters
    ----------
    states : Tensor
        Values with shape ``(..., C)``.

    Returns
    -------
    Tensor
        Products with shape ``(..., C (C + 1) / 2)``.
    """
    rows, cols = torch.triu_indices(states.shape[-1], states.shape[-1])
    return states[..., rows] * states[..., cols]


class GraphDMDBaseline:
    """Fit one linear operator for the whole graph by least squares, without a network.

    Parameters
    ----------
    time_step : float, optional
        Time between snapshots, used by :meth:`spectrum`. Default is ``1.0``.
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}, optional
        How a node sees its neighbors. ``"random_walk"`` averages them. ``"laplacian"``
        sums the differences to them without dividing by the degree, as in diffusion,
        circuits, and the swing equation. ``"dual_random_walk"`` separates the two
        directions of an edge. With one-way edges, a node sees the nodes that its edges
        point to, the opposite of message passing in PyTorch Geometric. Default is
        ``"symmetric"``.
    filter_degree : int, optional
        Number of hops one step reaches. Default is ``1``. With ``0`` the graph is
        ignored: fit it once to see whether the graph helps on your data.
    delays : int, optional
        Number of snapshots stacked into each node state, newest first. Default
        is ``1``.
    dictionary : {"linear", "affine", "quadratic"} or callable, optional
        Node-wise observables of the stacked state. ``"linear"`` uses the state,
        ``"affine"`` adds a constant, ``"quadratic"`` adds a constant and all
        pairwise products. A callable must return the state unchanged in its
        leading channels. It gets double-precision tensors with shape ``(..., width)``
        and any number of leading axes, so join along ``dim=-1``. Default is
        ``"affine"``.
    ridge : float, optional
        Relative ridge weight, see
        :func:`~koopman_graph.identification.identify_graph_operator`. Default is
        ``1e-8``. Raise it, for example to ``1e-4``, when delays repeat the same
        information: the forecast then grows without bound at the default.

    Attributes
    ----------
    operator : GraphKoopmanOperator or None
        Fitted factors in double precision, ``None`` before :meth:`fit`.

    Examples
    --------
    Fit a small ring, then forecast a larger one that the model has not seen:

    >>> import torch
    >>> from koopman_graph.baselines import GraphDMDBaseline
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> small = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=8, num_timesteps=20, topology="ring", seed=0
    ... )
    >>> model = GraphDMDBaseline(time_step=0.1).fit(small)
    >>> large = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=30, num_timesteps=20, topology="ring", seed=1
    ... )
    >>> forecast = model.predict(large[0], steps=10)
    >>> torch.allclose(forecast[-1].x, large[10].x, atol=1e-4)
    True
    """

    def __init__(
        self,
        *,
        time_step: float = 1.0,
        adjacency: GraphAdjacency = "symmetric",
        filter_degree: int = 1,
        delays: int = 1,
        dictionary: GraphDictionary = "affine",
        ridge: float = 1e-8,
    ) -> None:
        """Validate and store the settings.

        Parameters
        ----------
        time_step, adjacency, filter_degree, delays, dictionary, ridge
            See the class docstring.

        Raises
        ------
        ValueError
            If a setting is out of range.
        """
        if time_step <= 0:
            msg = f"time_step must be positive, got {time_step}"
            raise ValueError(msg)
        if delays < 1:
            msg = f"delays must be >= 1, got {delays}"
            raise ValueError(msg)
        if filter_degree < 0:
            msg = f"filter_degree must be >= 0, got {filter_degree}"
            raise ValueError(msg)
        if isinstance(dictionary, str) and dictionary not in {
            "linear",
            "affine",
            "quadratic",
        }:
            msg = f"unknown dictionary {dictionary!r}"
            raise ValueError(msg)
        self.time_step = float(time_step)
        self.adjacency = adjacency
        self.filter_degree = filter_degree
        self.delays = delays
        self.dictionary = dictionary
        self.ridge = ridge
        self.operator: GraphKoopmanOperator | None = None
        self.in_channels: int | None = None

    def _lift(self, states: Tensor) -> Tensor:
        """Evaluate the dictionary on stacked node states.

        Parameters
        ----------
        states : Tensor
            Values with shape ``(..., delays * F)``.

        Returns
        -------
        Tensor
            Observables whose leading channels are ``states``.

        Raises
        ------
        ValueError
            If a callable dictionary does not start with the state.
        """
        if callable(self.dictionary):
            lifted = self.dictionary(states)
            width = states.shape[-1]
            if lifted.shape[-1] < width or not torch.equal(lifted[..., :width], states):
                msg = (
                    "a callable dictionary must return the state in its first channels"
                )
                raise ValueError(msg)
            return lifted
        if self.dictionary == "linear":
            return states
        parts = [states]
        if self.dictionary == "quadratic":
            parts.append(_quadratic_terms(states))
        parts.append(torch.ones_like(states[..., :1]))
        return torch.cat(parts, dim=-1)

    def fit(
        self, sequence: GraphSnapshotSequence | MultiTrajectory | Sequence[Data]
    ) -> GraphDMDBaseline:
        """Fit the shared factors from one or more trajectories.

        Parameters
        ----------
        sequence : GraphSnapshotSequence, MultiTrajectory, or sequence of Data
            Training trajectories. Their graphs may differ.

        Returns
        -------
        GraphDMDBaseline
            The fitted baseline.

        Raises
        ------
        ValueError
            If a trajectory is shorter than ``delays + 1`` or has NaN or infinite
            features.

        Warns
        -----
        UserWarning
            If the sequence has controls, which are ignored, or uneven time steps.
        AsymmetricTopologyWarning
            If ``adjacency`` assumes undirected edges and some go one way only.
        """
        from koopman_graph.identification import (
            graph_regression,
            identify_graph_operator,
        )
        from koopman_graph.training.preflight import warn_about_one_way_edges

        trajectories = (
            list(sequence)
            if isinstance(sequence, MultiTrajectory)
            else [resolve_sequence(sequence)]
        )
        regressions = []
        operator: GraphKoopmanOperator | None = None
        for trajectory in trajectories:
            check_training_data(trajectory, uses_masks=True, uses_edge_weights=True)
            if trajectory.num_timesteps < self.delays + 1:
                msg = (
                    f"GraphDMDBaseline with delays={self.delays} needs at least "
                    f"{self.delays + 1} snapshots, got {trajectory.num_timesteps}"
                )
                raise ValueError(msg)
            features = torch.stack(
                [trajectory[t].x for t in range(trajectory.num_timesteps)]
            ).double()
            count = trajectory.num_timesteps - self.delays + 1
            stacked = torch.cat(
                [
                    features[self.delays - 1 - lag :][:count]
                    for lag in range(self.delays)
                ],
                dim=-1,
            )
            lifted = self._lift(stacked)
            if operator is None:
                operator = GraphKoopmanOperator(
                    lifted.shape[-1],
                    adjacency=self.adjacency,
                    filter_degree=self.filter_degree,
                ).double()
                self.in_channels = int(features.shape[-1])
            regressions.append(
                graph_regression(
                    operator,
                    lifted,
                    trajectory.slice(self.delays - 1, trajectory.num_timesteps),
                    valid=self._complete_windows(trajectory),
                )
            )
        assert operator is not None
        factors = identify_graph_operator(regressions, ridge=self.ridge)
        with torch.no_grad():
            modules = [operator._self]
            if self.filter_degree > 0:
                modules += operator._coupling_factors()
            for module, factor in zip(modules, factors, strict=True):
                module.K.copy_(factor)
        self.operator = operator.requires_grad_(False)
        if self.filter_degree > 0:
            warn_about_one_way_edges(self.operator, trajectories, stacklevel=3)
        return self

    def _complete_windows(self, trajectory: GraphSnapshotSequence) -> Tensor | None:
        """Return which delay vectors contain only observed readings.

        Parameters
        ----------
        trajectory : GraphSnapshotSequence
            Training trajectory.

        Returns
        -------
        Tensor or None
            Boolean mask ``(T - delays + 1, N)``, or ``None`` without masks.
        """
        observed = stack_loss_masks(trajectory)
        if observed is None:
            return None
        windows = observed.bool().unfold(0, self.delays, 1)
        return windows.all(dim=-1)

    def _require_operator(self) -> GraphKoopmanOperator:
        """Return the fitted operator.

        Returns
        -------
        GraphKoopmanOperator
            Fitted factors.

        Raises
        ------
        RuntimeError
            If :meth:`fit` has not been called.
        """
        if self.operator is None:
            msg = "GraphDMDBaseline must be fitted before use"
            raise RuntimeError(msg)
        return self.operator

    def predict(
        self,
        initial_graph: Data,
        steps: int,
        *,
        history: Sequence[Data] | None = None,
    ) -> list[Data]:
        """Forecast by advancing the observables linearly.

        Parameters
        ----------
        initial_graph : Data
            Latest snapshot. Its graph is held fixed over the forecast and may
            differ from the training graphs.
        steps : int
            Number of steps.
        history : sequence of Data or None, optional
            Earlier snapshots, oldest first, used when ``delays > 1``. Missing
            ones repeat the earliest available snapshot.

        Returns
        -------
        list of Data
            Forecast snapshots.

        Raises
        ------
        ValueError
            If ``steps`` is not positive or the channel count is wrong.
        """
        operator = self._require_operator()
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if initial_graph.x.shape[-1] != self.in_channels:
            msg = (
                f"expected {self.in_channels} feature channels, "
                f"got {initial_graph.x.shape[-1]}"
            )
            raise ValueError(msg)
        past = [*(history or ()), initial_graph][-self.delays :]
        past = [past[0]] * (self.delays - len(past)) + past
        state = self._lift(
            torch.cat([graph.x.double() for graph in reversed(past)], dim=-1)
        )
        topology = copy_topology(initial_graph)
        edge_weight = getattr(initial_graph, "edge_weight", None)
        weight = None if edge_weight is None else edge_weight.double()
        forecast = []
        for _ in range(steps):
            state = operator(state, initial_graph.edge_index, weight)
            x = state[:, : self.in_channels].to(initial_graph.x.dtype)
            forecast.append(Data(x=x, **topology))
        return forecast

    def spectrum(
        self, edge_index: Tensor, num_nodes: int, *, edge_weight: Tensor | None = None
    ) -> KoopmanSpectrum:
        """Return the spectrum of the network operator on a given graph.

        Parameters
        ----------
        edge_index : Tensor
            Edges of the graph.
        num_nodes : int
            Number of nodes.
        edge_weight : Tensor or None, optional
            Optional edge weights.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues and modes of the assembled operator.
        """
        return self._require_operator().spectrum(
            edge_index,
            num_nodes,
            edge_weight=None if edge_weight is None else edge_weight.double(),
            time_step=self.time_step,
        )
