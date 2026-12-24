"""Dynamic mode decomposition with one operator shared across a graph.

Classical DMD flattens ``N`` nodes into one vector and fits an ``N F × N F``
matrix. That needs about ``N F`` snapshots and says nothing about any other
graph. :class:`GraphDMDBaseline` fits the shared factors of

.. math::

    \\psi(Z_{t+1}) \\approx \\psi(Z_t) K_{self}^\\top
    + \\sum_{k=1}^{P} \\hat A^k \\psi(Z_t) K_k^\\top + U_t B

by least squares, using every node at every time as a sample. A handful of
snapshots is enough when the shared form is right, and the fitted factors apply
to any graph.

There is no neural network and no iterative training, so this is the reference a
learned graph Koopman model should beat.
"""

from __future__ import annotations

import copy
import json
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.baselines._graph_lift import (
    NAMED_DICTIONARIES,
    DictionaryLift,
    GraphDictionary,
    StateReadOut,
    check_names,
    term_names,
)
from koopman_graph.baselines.base import check_training_data, copy_topology
from koopman_graph.baselines.growth import GrowthReport, warn_about_growth
from koopman_graph.baselines.state_space import StateSpace
from koopman_graph.data import (
    GraphSnapshotSequence,
    MultiTrajectory,
    interpolate_missing,
    resolve_sequence,
)
from koopman_graph.data.missing import steps_to_nearest_reading
from koopman_graph.data.scaling import stack_loss_masks
from koopman_graph.graph_utils.topology import (
    node_degrees,
    resolve_edge_index,
    snapshot_edge_weight,
)
from koopman_graph.operators._growth import amplification, network_spectral_radius
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.graph_types import GraphAdjacency
from koopman_graph.spectrum_types import KoopmanSpectrum

if TYPE_CHECKING:
    from koopman_graph.identification import GraphRegression

__all__ = ["GraphDMDBaseline", "GraphDictionary"]

_FORMAT = "koopman_graph.GraphDMDBaseline"
_FORMAT_VERSION = "1"
# Graphs on which the growth of the training data is measured, and graphs whose
# spectral radius is remembered.
_MAX_TRAINING_GRAPHS = 16
_MAX_KNOWN_GRAPHS = 32
_MAX_FUTURE_GRAPHS = 8
# Ridge penalty, relative to the variance of an observable, that changes results.
_DISTORTING = 1e-3
# An input whose square is explained by the state up to this share has no effect of
# its own in the data.
_DEPENDENT_INPUT = 1e-6
_MAX_INPUT_ROWS = 20_000
# A missing reading of a neighbor is interpolated if a reading is this close in time.
_LONGEST_BRIDGE = 5
# Smallest contribution to a printed equation, relative to the predicted value.
_VISIBLE_SHARE = 1e-4
_COUPLING_LEGEND = {
    "symmetric": "A(x): sum of x / sqrt(own degree * neighbor's degree) over neighbors",
    "random_walk": "W(x): average of x over neighbors",
    "dual_random_walk": "W(x), W_in(x): average of x over the nodes that the edges of "
    "a node point to, and that point to it",
    "laplacian": "L(x): sum of (own x - neighbor's x) over neighbors",
}


@dataclass(frozen=True)
class _Training:
    """What a fitted model remembers about its training data.

    Attributes
    ----------
    recordings : int
        Number of trajectories.
    steps : int
        Largest number of steps in a trajectory.
    rows : int
        Number of rows of the regression.
    left_out : int
        Rows that were not used because a reading is missing.
    bridged : int
        Used rows with a missing neighbor.
    residual : tuple of float
        Root mean square error of the one-step prediction, per measured channel.
    change : tuple of float
        Root mean square change of each measured channel in one step.
    shared_inputs : bool
        Whether the inputs were common to all nodes.
    radius : float or None
        Largest spectral radius on the training graphs, once computed.
    """

    recordings: int
    steps: int
    rows: int
    left_out: int
    bridged: int
    residual: tuple[float, ...]
    change: tuple[float, ...]
    shared_inputs: bool
    radius: float | None = None


class GraphDMDBaseline:
    """Fit one linear operator for the whole graph by least squares, without a network.

    Every setting below changes the result, and the best ones depend on the system. Let
    :func:`~koopman_graph.baselines.select_graph_dmd` choose them on recordings that it
    holds out.

    Parameters
    ----------
    time_step : float, optional
        Time between snapshots, used by :meth:`spectrum`. Default is ``1.0``.
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"} or None, \
optional
        How a node sees its neighbors. ``"random_walk"`` averages them. ``"laplacian"``
        sums the differences to them without dividing by the degree, as in diffusion,
        circuits, and the swing equation. ``"dual_random_walk"`` separates the two
        directions of an edge. ``"symmetric"`` is common in graph neural networks. It
        does not keep equal values equal if nodes have different degrees, so it rarely
        fits a physical network. With one-way edges, a node sees the nodes that its
        edges point to, the opposite of message passing in PyTorch Geometric. ``None``
        (default) means ``"symmetric"``, with a warning if degrees differ; a later
        release will change this default.
    filter_degree : int, optional
        Number of hops one step reaches. Default is ``1``. With ``0`` the graph is
        ignored.
    delays : int, optional
        Number of snapshots stacked into each node state, newest first. Default
        is ``1``. Inputs are not delayed.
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
    >>> model = GraphDMDBaseline(time_step=0.1, adjacency="laplacian").fit(small)
    >>> large = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=30, num_timesteps=20, topology="ring", seed=1
    ... )
    >>> forecast = model.predict(large[0], steps=10)
    >>> torch.allclose(forecast[-1].x, large[10].x, atol=1e-4)
    True
    """

    # What the tools in analysis, uq, and adaptation ask of a model.
    training = False
    is_continuous = False
    dynamics_mode = "discrete"
    control_mode = "additive"
    koopman_kind = "graph"
    uses_graph_koopman = True
    uses_continuous_graph_koopman = False

    def __init__(
        self,
        *,
        time_step: float = 1.0,
        adjacency: GraphAdjacency | None = None,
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
        if isinstance(dictionary, str) and dictionary not in NAMED_DICTIONARIES:
            msg = f"unknown dictionary {dictionary!r}"
            raise ValueError(msg)
        self.time_step = float(time_step)
        self._names_adjacency = adjacency is not None
        self.adjacency: GraphAdjacency = adjacency or "symmetric"
        self.filter_degree = filter_degree
        self.delays = delays
        self.dictionary = dictionary
        self.ridge = ridge
        self.encoder = DictionaryLift(dictionary, delays)
        self.operator: GraphKoopmanOperator | None = None
        self.in_channels: int | None = None
        self._training: _Training | None = None
        self._sizes: dict[str, Tensor] = {}
        self._training_graphs: list[tuple[Tensor, Tensor | None, int]] = []
        self._known_radii: list[tuple[Tensor, Tensor | None, int, float]] = []

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled model, also one from version 0.18 or earlier.

        Parameters
        ----------
        state : dict
            Attributes of the pickled object. Older ones know nothing about their
            training data, so they can forecast but not check for growth.
        """
        self.__dict__.update(state)
        if "_training" in state:
            return
        self._names_adjacency = True
        self.encoder = DictionaryLift(self.dictionary, self.delays)
        if self.in_channels is not None:
            self.decoder = StateReadOut(self.in_channels)
        self._training = None
        self._sizes = {}
        self._training_graphs = []
        self._known_radii = []

    def __repr__(self) -> str:
        """Return the settings, and how much data the fit used.

        Returns
        -------
        str
            One line.
        """
        name = self.dictionary
        settings = [
            f"adjacency={self.adjacency!r}",
            f"filter_degree={self.filter_degree}",
            f"delays={self.delays}",
            f"dictionary={name if callable(name) else repr(name)}",
            f"ridge={self.ridge:g}",
            f"time_step={self.time_step:g}",
        ]
        state = "not fitted" if self.operator is None else "fitted by an old version"
        if self._training is not None:
            state = (
                f"fitted to {self._training.recordings} recording(s), "
                f"{self._training.rows} rows"
            )
        return f"GraphDMDBaseline({', '.join(settings)}) [{state}]"

    def fit(
        self,
        sequence: GraphSnapshotSequence
        | MultiTrajectory
        | Sequence[GraphSnapshotSequence]
        | Sequence[Data],
    ) -> GraphDMDBaseline:
        """Fit the shared factors from one or more trajectories.

        If the sequences have control inputs, their effect on a node is fitted too, with
        one input matrix for all nodes. ``predict`` then needs the future inputs.

        A node whose reading is missing is left out. Where it is a neighbor of a
        measured node, its value is interpolated in time if it has a reading at most 5
        steps away, and such rows count less if they fit worse. Otherwise the measured
        node is left out as well, and so are the neighbors of a node that is absent.
        :meth:`summary` tells how many rows are left.

        Parameters
        ----------
        sequence : GraphSnapshotSequence, MultiTrajectory, or sequence
            Training trajectories. Their graphs may differ. A list of
            ``GraphSnapshotSequence`` or the snapshots of a single one also work.

        Returns
        -------
        GraphDMDBaseline
            The fitted baseline.

        Raises
        ------
        ValueError
            If a trajectory is shorter than ``delays + 1``, a feature or input is NaN or
            infinite, only some trajectories have inputs, or missing readings leave no
            row to fit.

        Warns
        -----
        UserWarning
            If time steps are uneven, if an input can be computed from the state in the
            training data, so that its effect cannot be told from that of the state, or
            if data far from zero meet a dictionary without a constant.
        FutureWarning
            If ``adjacency`` was not given and nodes have different degrees.
        AsymmetricTopologyWarning
            If ``adjacency`` assumes undirected edges and some go one way only.
        """
        from koopman_graph.identification import identify_graph_operator
        from koopman_graph.training.preflight import warn_about_one_way_edges

        trajectories = as_trajectories(sequence)
        num_inputs = _count_inputs(trajectories)
        operator: GraphKoopmanOperator | None = None
        regressions = []
        for trajectory in trajectories:
            check_training_data(
                trajectory,
                uses_controls=True,
                uses_masks=True,
                uses_edge_weights=True,
            )
            regression, operator = self._regression(trajectory, operator, num_inputs)
            regressions.append(regression)
        assert operator is not None
        if sum(len(block.design) for block in regressions) == 0:
            msg = (
                "missing readings leave no row to fit: no reading is followed by "
                "another, or every measured node has a neighbor without a reading "
                f"within {_LONGEST_BRIDGE} steps. Remove nodes without data from the "
                "graph, or use fewer hops"
            )
            raise ValueError(msg)
        constant = operator.latent_dim - 1 if self.encoder.has_constant else None
        factors = identify_graph_operator(
            regressions,
            ridge=self.ridge,
            num_inputs=num_inputs,
            constant=constant,
            channels=trajectories[0].in_channels,
        )
        with torch.no_grad():
            if num_inputs:
                control_matrix = operator._self.B
                assert control_matrix is not None
                control_matrix.copy_(factors.pop().T)
            modules = [operator._self]
            if self.filter_degree > 0:
                modules += operator._coupling_factors()
            for module, factor in zip(modules, factors, strict=True):
                module.K.copy_(factor)
        self.operator = operator.requires_grad_(False)
        self.in_channels = trajectories[0].in_channels
        self.decoder = StateReadOut(self.in_channels)
        self._remember(trajectories, regressions)
        if num_inputs:
            _warn_about_dependent_inputs(regressions, num_inputs, constant is not None)
        if constant is None:
            self._warn_about_offsets(regressions)
        else:
            self._warn_about_single_steps(regressions)
        if self.filter_degree > 0:
            if not self._names_adjacency:
                _warn_about_default_adjacency(trajectories)
            warn_about_one_way_edges(self.operator, trajectories, stacklevel=3)
        return self

    def _regression(
        self,
        trajectory: GraphSnapshotSequence,
        operator: GraphKoopmanOperator | None,
        num_inputs: int,
    ) -> tuple[GraphRegression, GraphKoopmanOperator]:
        """Lift a trajectory and build its least-squares problem.

        Parameters
        ----------
        trajectory : GraphSnapshotSequence
            Training trajectory.
        operator : GraphKoopmanOperator or None
            Operator with the settings of this model, or ``None`` to create one.
        num_inputs : int
            Number of control inputs.

        Returns
        -------
        tuple
            The problem, and the operator.

        Raises
        ------
        ValueError
            If the trajectory is too short.
        """
        from koopman_graph.identification import graph_regression

        count = trajectory.num_timesteps - self.delays + 1
        if count < 2:
            msg = (
                f"GraphDMDBaseline with delays={self.delays} needs at least "
                f"{self.delays + 1} snapshots, got {trajectory.num_timesteps}"
            )
            raise ValueError(msg)
        features = torch.stack([trajectory[t].x.cpu() for t in range(len(trajectory))])
        features = features.double()
        bridged = unknown = None
        measured = stack_loss_masks(trajectory)
        if measured is not None and not bool(measured.all()):
            measured = measured.cpu().bool()
            features = interpolate_missing(features, measured)
            # An absent node has no value to guess, nor has one far from any reading.
            lost = steps_to_nearest_reading(measured) > _LONGEST_BRIDGE
            if trajectory.has_presence_masks:
                lost = lost | ~trajectory.presence_masks.cpu().bool()
            bridged = (~measured).unfold(0, self.delays, 1).any(dim=-1)
            unknown = lost.unfold(0, self.delays, 1).any(dim=-1)
        lifted = self._lift(
            torch.cat(
                [
                    features[self.delays - 1 - lag :][:count]
                    for lag in range(self.delays)
                ],
                dim=-1,
            )
        )
        if operator is None:
            operator = GraphKoopmanOperator(
                lifted.shape[-1],
                adjacency=self.adjacency,
                filter_degree=self.filter_degree,
                control_dim=num_inputs,
            ).double()
        regression = graph_regression(
            operator,
            lifted,
            trajectory.slice(self.delays - 1, trajectory.num_timesteps),
            valid=self._complete_windows(trajectory),
            bridged=bridged,
            unknown=unknown,
            inputs=num_inputs > 0,
        )
        return regression, operator

    def _warn_about_single_steps(self, regressions: Sequence[GraphRegression]) -> None:
        """Warn if levels of the nodes cannot be told from their movement.

        With one step per node and recording, the ridge penalty is measured by the
        differences between nodes. It distorts the fit if those are far larger than a
        step.

        Parameters
        ----------
        regressions : sequence of GraphRegression
            Least-squares problems of a dictionary with a known constant.
        """
        if any(
            block.rows is None or len(block.rows) > len(block.rows[:, 1].unique())
            for block in regressions
        ):
            return
        width = self._require_operator().latent_dim
        states = torch.cat([block.design[:, :width] for block in regressions])
        step = torch.cat([block.target for block in regressions]) - states
        moved = step.square().mean(dim=0)
        distorted = self.ridge * states.var(dim=0, correction=0) > _DISTORTING * moved
        far = torch.nonzero((moved > 0) & distorted)[:, 0]
        if len(far):
            warnings.warn(
                f"Observable(s) {far.tolist()} differ much more between nodes than "
                "they move in a step, and no recording has more than one step to fit, "
                "so the ridge penalty distorts the fit. Use longer recordings, or a "
                "smaller ridge.",
                UserWarning,
                stacklevel=3,
            )

    def _warn_about_offsets(self, regressions: Sequence[GraphRegression]) -> None:
        """Warn if values far from zero make the ridge penalty distort the fit.

        Parameters
        ----------
        regressions : sequence of GraphRegression
            Least-squares problems of a dictionary without a known constant.
        """
        width = self._require_operator().latent_dim
        states = torch.cat([block.design[:, :width] for block in regressions])
        moved = _typical_sizes(regressions)[1][:width].square()
        size = states.square().mean(dim=0)
        # The penalty relative to the movement instead of the size.
        distorted = self.ridge * size > _DISTORTING * moved
        far = torch.nonzero((moved > 0) & distorted & (size > 10 * moved))[:, 0]
        if len(far):
            warnings.warn(
                f"Observable(s) {far.tolist()} move little compared with their size, "
                "so the ridge penalty distorts the fit. Subtract the mean of every "
                "node, or use dictionary='affine', which handles different levels.",
                UserWarning,
                stacklevel=3,
            )

    def _remember(
        self,
        trajectories: Sequence[GraphSnapshotSequence],
        regressions: Sequence[GraphRegression],
    ) -> None:
        """Store what later calls need to know about the training data.

        Parameters
        ----------
        trajectories : sequence of GraphSnapshotSequence
            Training trajectories.
        regressions : sequence of GraphRegression
            Their least-squares problems.
        """
        operator = self._require_operator()
        channels = trajectories[0].in_channels
        stacked = self._stacked_factors()[:channels]
        design = torch.cat([block.design for block in regressions])
        target = torch.cat([block.target for block in regressions])[:, :channels]
        guessed = torch.cat(
            [
                torch.zeros(len(block.design), dtype=torch.bool)
                if block.bridged is None
                else block.bridged
                for block in regressions
            ]
        )
        exact = ~guessed if bool((~guessed).any()) else guessed
        error = (design[exact] @ stacked.T - target[exact]).square().mean(dim=0).sqrt()
        change = (design[exact, :channels] - target[exact]).square().mean(dim=0).sqrt()
        possible = sum(
            (len(trajectory) - self.delays) * trajectory.num_nodes
            for trajectory in trajectories
        )
        spread, moved = _typical_sizes(regressions)
        # A constant contributes its value.
        size = design.square().mean(dim=0).sqrt()
        self._sizes = {
            "spread": torch.where(spread > 0, spread, size),
            "movement": torch.where(moved > 0, moved, size),
            "variation": moved[: operator.latent_dim].clone(),
        }
        controls = trajectories[0].control_inputs
        self._training = _Training(
            recordings=len(trajectories),
            steps=max(len(trajectory) for trajectory in trajectories) - 1,
            rows=len(design),
            left_out=possible - len(design),
            bridged=int(guessed.sum()),
            residual=tuple(error.tolist()),
            change=tuple(change.tolist()),
            shared_inputs=controls is not None and controls.ndim == 2,
        )
        self._known_radii = []
        self._training_graphs = _distinct_graphs(
            [
                snapshot
                for trajectory in trajectories
                for snapshot in (
                    trajectory if trajectory.is_dynamic_topology else [trajectory[0]]
                )
            ],
            _MAX_TRAINING_GRAPHS,
        )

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
        """
        return self.encoder.lift(states)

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
        windows = observed.bool().cpu().unfold(0, self.delays, 1)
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

    def _require_training(self) -> _Training:
        """Return the record of the training data.

        Returns
        -------
        _Training
            The record.

        Raises
        ------
        RuntimeError
            If the model comes from a version that did not keep one.
        """
        self._require_operator()
        if self._training is None:
            msg = (
                "this model was pickled by version 0.18 or earlier and knows nothing "
                "about its training data. It can forecast; fit it again for the rest"
            )
            raise RuntimeError(msg)
        return self._training

    def _stacked_factors(self) -> Tensor:
        """Return all fitted matrices side by side.

        Returns
        -------
        Tensor
            Coefficients with shape ``(d, q d + m)``: one row per predicted observable,
            one column per regressor.
        """
        operator = self._require_operator()
        factors = [operator.K_self]
        if self.filter_degree > 0:
            factors += [module.K for module in operator._coupling_factors()]
        if operator.control_dim:
            control_matrix = operator._self.B
            assert control_matrix is not None
            factors.append(control_matrix.T)
        return torch.cat(factors, dim=1).detach()

    @property
    def koopman(self) -> GraphKoopmanOperator:
        """Return the fitted operator, as neural models do.

        Returns
        -------
        GraphKoopmanOperator
            The same object as ``operator``.
        """
        return self._require_operator()

    @property
    def latent_dim(self) -> int:
        """Return the number of observables per node.

        Returns
        -------
        int
            Width of the lifted state.
        """
        return self._require_operator().latent_dim

    @property
    def control_dim(self) -> int:
        """Return the number of control inputs.

        Returns
        -------
        int
            ``0`` if the training data had none, or before the fit.
        """
        return 0 if self.operator is None else self.operator.control_dim

    @property
    def n_delays(self) -> int:
        """Return the number of readings in a node state.

        Returns
        -------
        int
            The same as ``delays``.
        """
        return self.delays

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        """Return the fitted matrices.

        Parameters
        ----------
        recurse : bool, optional
            Accepted for compatibility with ``torch.nn.Module``.

        Returns
        -------
        Iterator of Parameter
            The matrices, which do not require gradients.
        """
        del recurse
        return self._require_operator().parameters()

    def modules(self) -> Iterator[nn.Module]:
        """Return the parts of the model that are PyTorch modules.

        Returns
        -------
        Iterator of Module
            The operator and its parts.
        """
        return self._require_operator().modules()

    def eval(self) -> GraphDMDBaseline:
        """Do nothing. The model has no training mode.

        Returns
        -------
        GraphDMDBaseline
            The model.
        """
        return self

    def train(self, mode: bool = True) -> GraphDMDBaseline:
        """Do nothing. The model has no training mode; use :meth:`fit`.

        Parameters
        ----------
        mode : bool, optional
            Ignored.

        Returns
        -------
        GraphDMDBaseline
            The model.
        """
        del mode
        return self

    def resolve_delta_t(self, delta_t: float | Tensor | None = None) -> float | Tensor:
        """Return the time of one step.

        Parameters
        ----------
        delta_t : float, Tensor, or None, optional
            Requested interval. ``None`` means :attr:`time_step`.

        Returns
        -------
        float or Tensor
            The interval.
        """
        return self.time_step if delta_t is None else delta_t

    def encode(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Evaluate the observables of every node.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot, or readings with shape ``(N, F)`` or ``(L, N, F)``, oldest first.
            With delays, the first reading is repeated if there are too few.
        edge_index, edge_weight : Tensor or None, optional
            Ignored. The dictionary looks at one node at a time.

        Returns
        -------
        Tensor
            Observables with shape ``(N, d)`` in double precision.
        """
        x = x_or_data.x if isinstance(x_or_data, Data) else x_or_data
        return self.encoder(x.cpu(), edge_index, edge_weight)

    def encode_at(self, sequence: GraphSnapshotSequence, index: int) -> Tensor:
        """Evaluate the observables at one time, with the readings before it.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots.
        index : int
            Position of the newest reading.

        Returns
        -------
        Tensor
            Observables with shape ``(N, d)`` in double precision.
        """
        first = max(0, index - self.delays + 1)
        window = [sequence[position].x for position in range(first, index + 1)]
        return self.encode(torch.stack(window))

    def predict(
        self,
        initial_graph: Data | Tensor,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        future_presence: Tensor | Sequence[Tensor] | None = None,
        history: Sequence[Data] | None = None,
    ) -> list[Data]:
        """Forecast by advancing the observables linearly.

        Parameters
        ----------
        initial_graph : Data or Tensor
            Latest snapshot, or its readings ``(N, F)``. The graph may differ from the
            training graphs.
        steps : int
            Number of steps.
        edge_index, edge_weight : Tensor or None, optional
            Graph for tensor input. Ignored otherwise.
        controls : sequence of Tensor or None, optional
            One input per step, with shape ``(m,)`` for all nodes or ``(N, m)``. The
            first one acts between ``initial_graph`` and the first forecast. Required if
            the training data had control inputs.
        future_topologies : sequence of Data or None, optional
            Known future graphs, one per step. Their features are ignored. If there are
            fewer than ``steps``, the last one is kept. By default the graph of
            ``initial_graph`` is kept.
        future_presence : Tensor, sequence of Tensor, or None, optional
            Which nodes exist at each step, with shape ``(steps, N)``. An absent node
            keeps its last state until it returns.
        history : sequence of Data or None, optional
            Earlier snapshots, oldest first. A model with ``delays > 1`` needs
            ``delays - 1`` of them. Missing ones repeat the earliest available snapshot,
            with a warning.

        Returns
        -------
        list of Data
            Forecast snapshots, each with the graph of its step.

        Raises
        ------
        ValueError
            If ``steps`` is not positive, the channel count is wrong, or the controls,
            graphs, or presence of future steps do not fit.

        Warns
        -----
        GraphGrowthWarning
            If modes grow on this graph that did not grow on the training graphs.
        UserWarning
            If ``history`` is shorter than the model needs.
        """
        from koopman_graph.model.validation import validate_controls

        operator = self._require_operator()
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if isinstance(initial_graph, Tensor):
            edges = resolve_edge_index(initial_graph, edge_index)
            initial_graph = Data(x=initial_graph, edge_index=edges)
            if edge_weight is not None:
                initial_graph.edge_weight = edge_weight
        x = initial_graph.x
        if x.shape[-1] != self.in_channels:
            msg = f"expected {self.in_channels} feature channels, got {x.shape[-1]}"
            raise ValueError(msg)
        validate_controls(control_dim=self.control_dim, controls=controls, steps=steps)
        graphs = _graphs_of_steps(initial_graph, future_topologies, steps)
        if future_presence is not None and len(future_presence) < steps:
            msg = f"future_presence needs {steps} rows, got {len(future_presence)}"
            raise ValueError(msg)
        self._warn_if_growing(graphs, steps, stacklevel=3)
        past = [*(history or ()), initial_graph][-self.delays :]
        if len(past) < self.delays:
            warnings.warn(
                f"The model has delays={self.delays} and got {len(past)} snapshot(s). "
                "It repeats the first one, as if nothing had moved before, and the "
                f"forecast can be far off. Pass the {self.delays - 1} snapshot(s) "
                "before initial_graph as history=..., or score with "
                f"evaluate_forecast(..., history_len={self.delays}).",
                UserWarning,
                stacklevel=2,
            )
        state = self.encode(torch.stack([graph.x.to(x.device) for graph in past]))
        forecast = []
        for step, graph in enumerate(graphs):
            weight = snapshot_edge_weight(graph)
            control = None
            if controls is not None:
                control = _checked_input(controls[step], len(state), self.control_dim)
            advanced = operator(
                state,
                graph.edge_index.cpu(),
                None if weight is None else weight.detach().cpu().double(),
                control=control,
            )
            if future_presence is not None:
                present = torch.as_tensor(future_presence[step]).bool().cpu()
                advanced = torch.where(present[:, None], advanced, state)
            state = advanced
            values = state[:, : self.in_channels].to(dtype=x.dtype, device=x.device)
            forecast.append(Data(x=values, **copy_topology(graph)))
        return forecast

    def spectrum(
        self,
        edge_index: Tensor | Data,
        num_nodes: int | None = None,
        *,
        edge_weight: Tensor | None = None,
    ) -> KoopmanSpectrum:
        """Return the spectrum of the network operator on a given graph.

        Parameters
        ----------
        edge_index : Tensor or Data
            Edges of the graph, or a snapshot that contains them.
        num_nodes : int or None, optional
            Number of nodes. Required unless a snapshot is given.
        edge_weight : Tensor or None, optional
            Optional edge weights, for tensor input.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues and modes of the assembled operator.

        Raises
        ------
        ValueError
            If ``num_nodes`` is missing.

        Warns
        -----
        GraphGrowthWarning
            If modes grow on this graph that did not grow on the training graphs, judged
            over the length of the longest training recording.
        """
        operator = self._require_operator()
        graph = _as_graph(edge_index, num_nodes, edge_weight)
        if self._training is not None:
            self._warn_if_growing([graph], self._training.steps, stacklevel=3)
        weight = snapshot_edge_weight(graph)
        return operator.spectrum(
            graph.edge_index.cpu(),
            int(graph.num_nodes),
            edge_weight=None if weight is None else weight.cpu().double(),
            time_step=self.time_step,
        )

    def _radius(self, graph: tuple[Tensor, Tensor | None, int]) -> float:
        """Return the spectral radius on a graph, computed once per graph.

        Parameters
        ----------
        graph : tuple
            Edges, edge weights or ``None``, and number of nodes.

        Returns
        -------
        float
            The radius.
        """
        for *known, radius in self._known_radii:
            if _is_same_graph(tuple(known), graph):
                return radius
        edges, weight, nodes = graph
        radius = network_spectral_radius(self._require_operator(), edges, nodes, weight)
        self._known_radii.append((edges, weight, nodes, radius))
        del self._known_radii[:-_MAX_KNOWN_GRAPHS]
        return radius

    def _training_radius(self) -> float:
        """Return the largest spectral radius on the training graphs.

        Returns
        -------
        float
            The radius, computed at the first call.
        """
        training = self._require_training()
        if training.radius is None:
            radius = max(self._radius(graph) for graph in self._training_graphs)
            training = self._training = replace(training, radius=radius)
        assert training.radius is not None
        return training.radius

    def _warn_if_growing(
        self, graphs: Sequence[Data], steps: int, *, stacklevel: int
    ) -> None:
        """Warn if modes grow on one of the graphs and did not in training.

        Parameters
        ----------
        graphs : sequence of Data
            Graphs of the forecast. A few of them are checked if there are many.
        steps : int
            Number of steps.
        stacklevel : int
            Stack level for the warning, counted from the caller.
        """
        if self.filter_degree == 0 or self._training is None:
            return
        radius = max(
            self._radius(graph)
            for graph in _distinct_graphs(graphs, _MAX_FUTURE_GRAPHS)
        )
        warn_about_growth(
            radius, self._training_radius(), steps, stacklevel=stacklevel + 1
        )

    def growth(
        self,
        edge_index: Tensor | Data,
        num_nodes: int | None = None,
        *,
        edge_weight: Tensor | None = None,
        steps: int | None = None,
    ) -> GrowthReport:
        """Check whether the model grows on a graph before you forecast it.

        :meth:`predict` and :meth:`spectrum` run the first part of this check and warn.
        The report adds the largest growth of a disturbance, which matters on graphs
        with one-way edges: there, a chain of nodes can enlarge a disturbance many
        times although every mode decays.

        A quiet report does not make a forecast right. Forecasts can also be bounded and
        wrong, above all at nodes unlike those of the training graphs.

        Parameters
        ----------
        edge_index : Tensor or Data
            Edges of the graph, or a snapshot that contains them.
        num_nodes : int or None, optional
            Number of nodes. Required unless a snapshot is given.
        edge_weight : Tensor or None, optional
            Edge weights, for tensor input.
        steps : int or None, optional
            Number of steps of the forecast. Default is the length of the longest
            training recording.

        Returns
        -------
        GrowthReport
            Growth per step here and in training, and that of a disturbance.

        Raises
        ------
        ValueError
            If ``steps`` is not positive, or ``num_nodes`` is missing.
        """
        steps = self._require_training().steps if steps is None else steps
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        graph = _as_graph(edge_index, num_nodes, edge_weight)
        edges, weight, nodes = _distinct_graphs([graph], 1)[0]
        largest, step = amplification(
            self._require_operator(),
            edges,
            nodes,
            weight,
            steps=steps,
            scale=self._sizes["variation"],
        )
        return GrowthReport(
            steps=steps,
            spectral_radius=self._radius((edges, weight, nodes)),
            training_spectral_radius=self._training_radius(),
            amplification=largest,
            amplification_step=step,
        )

    def state_space(
        self,
        edge_index: Tensor | Data,
        num_nodes: int | None = None,
        *,
        edge_weight: Tensor | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> StateSpace:
        """Return the matrices of the whole network on a given graph.

        Use them in packages for control, estimation, or optimization. The constant
        observable of ``"affine"`` and ``"quadratic"`` dictionaries becomes the
        ``offset``, because no input can change it.

        The matrices are dense: 2000 states take 32 MB, 20 000 states 3.2 GB.

        Parameters
        ----------
        edge_index : Tensor or Data
            Edges of the graph, or a snapshot that contains them.
        num_nodes : int or None, optional
            Number of nodes. Required unless a snapshot is given.
        edge_weight : Tensor or None, optional
            Edge weights, for tensor input.
        feature_names : sequence of str or None, optional
            Names of the measured channels. Default is ``x0``, ``x1``, and so on.

        Returns
        -------
        StateSpace
            Matrices in double precision. The inputs are those of node 0, then those of
            node 1, and so on, or the common ones if the training inputs were common to
            all nodes.
        """
        operator = self._require_operator()
        graph = _as_graph(edge_index, num_nodes, edge_weight)
        nodes = int(graph.num_nodes)
        weight = snapshot_edge_weight(graph)
        network = operator.effective_matrix(
            graph.edge_index.cpu(),
            nodes,
            edge_weight=None if weight is None else weight.cpu().double(),
        ).detach()
        width, channels = operator.latent_dim, int(self.in_channels or 0)
        names = term_names(
            self.dictionary,
            check_names(feature_names, channels, "feature"),
            self.delays,
            width,
        )
        kept = torch.ones(width, dtype=torch.bool)
        if self.encoder.has_constant:
            kept[-1] = False
        states = kept.repeat(nodes)
        offset = network[states][:, ~states].sum(dim=1)
        eye = torch.eye(nodes, dtype=network.dtype)
        read = torch.eye(channels, width, dtype=network.dtype)[:, kept]
        inputs = network.new_zeros(int(states.sum()), 0)
        if operator.control_dim:
            control_matrix = operator._self.B
            assert control_matrix is not None
            per_node = control_matrix.detach().T[kept].contiguous()
            shared = self._require_training().shared_inputs
            inputs = per_node.repeat(nodes, 1) if shared else torch.kron(eye, per_node)
        return StateSpace(
            A=network[states][:, states],
            B=inputs,
            C=torch.kron(eye, read.contiguous()),
            offset=offset,
            time_step=self.time_step,
            state_names=tuple(
                f"node {node}: {name}"
                for node in range(nodes)
                for name, keep in zip(names, kept.tolist(), strict=True)
                if keep
            ),
        )

    def _regressor_names(
        self, feature_names: Sequence[str] | None, input_names: Sequence[str] | None
    ) -> tuple[list[str], list[str]]:
        """Name the measured channels and every regressor.

        Parameters
        ----------
        feature_names, input_names : sequence of str or None
            Names given by the user.

        Returns
        -------
        tuple of list of str
            Names of the channels, and of the columns of the regression.
        """
        operator = self._require_operator()
        features = check_names(feature_names, int(self.in_channels or 0), "feature")
        inputs = check_names(input_names, operator.control_dim, "input")
        terms = term_names(self.dictionary, features, self.delays, operator.latent_dim)
        symbols = {
            "symmetric": ["A"],
            "random_walk": ["W"],
            "laplacian": ["L"],
            "dual_random_walk": ["W", "W_in"],
        }[self.adjacency]
        labels = [""]
        if self.filter_degree > 0:
            labels += symbols
            for symbol in symbols:
                labels += [
                    f"{symbol}^{hop}" for hop in range(2, self.filter_degree + 1)
                ]
        names = [
            f"{label}({term})" if label else term for label in labels for term in terms
        ]
        return features, names + inputs

    def coefficients(
        self,
        feature_names: Sequence[str] | None = None,
        input_names: Sequence[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Return the fitted equations as named numbers.

        Parameters
        ----------
        feature_names : sequence of str or None, optional
            Names of the measured channels. Default is ``x0``, ``x1``, and so on.
        input_names : sequence of str or None, optional
            Names of the control inputs. Default is ``u0``, ``u1``, and so on.

        Returns
        -------
        dict
            For each measured channel, the coefficient of every term in the equation of
            its next value. ``pandas.DataFrame(model.coefficients())`` shows it as a
            table. :meth:`summary` explains the names.
        """
        features, names = self._regressor_names(feature_names, input_names)
        rows = self._stacked_factors()[: len(features)].tolist()
        return {
            feature: dict(zip(names, row, strict=True))
            for feature, row in zip(features, rows, strict=True)
        }

    def summary(
        self,
        feature_names: Sequence[str] | None = None,
        input_names: Sequence[str] | None = None,
    ) -> str:
        """Describe the fit in words: data, equations, and one-step error.

        The errors are measured on the training data. Judge the model on other data,
        with :func:`~koopman_graph.metrics.evaluate_forecast`. Standard errors are not
        available yet; :meth:`regression_table` gives the data to compute them.

        Parameters
        ----------
        feature_names : sequence of str or None, optional
            Names of the measured channels. Default is ``x0``, ``x1``, and so on.
        input_names : sequence of str or None, optional
            Names of the control inputs. Default is ``u0``, ``u1``, and so on.

        Returns
        -------
        str
            The description. Terms that contribute less than 0.01% are not shown.

        Examples
        --------
        >>> from koopman_graph.baselines import GraphDMDBaseline
        >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
        >>> heat = SyntheticDynamicGraphBenchmark.generate(
        ...     num_nodes=8, num_timesteps=20, topology="ring", seed=0, in_channels=1
        ... )
        >>> model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear")
        >>> print(model.fit(heat).summary(["heat"]).splitlines()[5])
          heat = +0.95 heat -0.2375 L(heat)
        """
        training = self._require_training()
        features, names = self._regressor_names(feature_names, input_names)
        lines = [
            repr(self).split(" [")[0],
            "",
            f"Data: {training.recordings} recording(s), {training.rows} rows "
            "(one per node and step)",
        ]
        if training.left_out or training.bridged:
            lines.append(
                f"      {training.left_out} rows left out for missing readings, "
                f"{training.bridged} used with a missing neighbor"
            )
        lines += ["", "Next value of each channel:"]
        hidden = 0
        for index, row in enumerate(self._stacked_factors()[: len(features)]):
            visible = torch.zeros(len(row), dtype=torch.bool)
            for measure in ("spread", "movement"):
                shares = row.abs() * self._sizes[measure]
                # The constant must not hide what changes.
                changing = shares.clone()
                if self.encoder.has_constant:
                    changing[self.latent_dim - 1] = 0.0
                visible |= shares > _VISIBLE_SHARE * changing.max()
            hidden += int((~visible).sum())
            parts = [
                f"{value:+.4g} {name}"
                for value, name, show in zip(
                    row.tolist(), names, visible.tolist(), strict=True
                )
                if show
            ]
            lines.append(f"  {features[index]} = {' '.join(parts) or '0'}")
        if hidden:
            lines.append(f"  ({hidden} terms below 0.01% are not shown)")
        if self.filter_degree > 0:
            lines += ["", _COUPLING_LEGEND[self.adjacency]]
        lines += ["", "One-step error on the training data (root mean square):"]
        for name, error, change in zip(
            features, training.residual, training.change, strict=True
        ):
            lines.append(f"  {name}: {error:.3g}; the value changes by {change:.3g}")
        return "\n".join(lines)

    def regression_table(
        self,
        sequence: GraphSnapshotSequence | MultiTrajectory | Sequence[Data],
        feature_names: Sequence[str] | None = None,
        input_names: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return the rows of the regression with names, for use in other packages.

        Statistics packages can fit the same equations with standard errors, other
        penalties, or other terms. Neighbors and successive times are not independent,
        so cluster standard errors by ``time`` or ``recording``.

        Parameters
        ----------
        sequence : GraphSnapshotSequence, MultiTrajectory, or sequence of Data
            Trajectories, usually those of the fit.
        feature_names : sequence of str or None, optional
            Names of the measured channels. Default is ``x0``, ``x1``, and so on.
        input_names : sequence of str or None, optional
            Names of the control inputs. Default is ``u0``, ``u1``, and so on.

        Returns
        -------
        dict of str to ndarray
            Columns of equal length, ready for ``pandas.DataFrame``: ``recording``,
            ``time`` (index of the snapshot that the step starts from), ``node`` (its
            name if the sequence has ``entity_ids``), ``neighbor_missing``, ``next ...``
            for each measured channel, and one column per term of :meth:`coefficients`.

        Raises
        ------
        ValueError
            If the trajectories do not have the channels and inputs of the fit.
        """
        operator = self._require_operator()
        features, names = self._regressor_names(feature_names, input_names)
        trajectories = as_trajectories(sequence)
        blocks: dict[str, list[np.ndarray]] = {}
        for index, trajectory in enumerate(trajectories):
            if (
                trajectory.in_channels != self.in_channels
                or trajectory.control_dim != operator.control_dim
            ):
                msg = (
                    f"trajectory {index} has {trajectory.in_channels} channels and "
                    f"{trajectory.control_dim} inputs, the fit had {self.in_channels} "
                    f"and {operator.control_dim}"
                )
                raise ValueError(msg)
            rows, _ = self._regression(trajectory, operator, operator.control_dim)
            count = len(rows.design)
            assert rows.rows is not None
            time, node = rows.rows.T.numpy()
            labels = np.asarray(
                trajectory.entity_ids or range(trajectory.num_nodes), dtype=object
            )
            guessed = rows.bridged
            columns = {
                "recording": np.full(count, index),
                "time": time + self.delays - 1,
                "node": labels[node] if trajectory.entity_ids else node,
                "neighbor_missing": (
                    np.zeros(count, dtype=bool) if guessed is None else guessed.numpy()
                ),
                **{
                    f"next {name}": rows.target[:, channel].numpy()
                    for channel, name in enumerate(features)
                },
                **{
                    name: rows.design[:, position].numpy()
                    for position, name in enumerate(names)
                },
            }
            for name, values in columns.items():
                blocks.setdefault(name, []).append(values)
        return {name: np.concatenate(parts) for name, parts in blocks.items()}

    def save(self, path: str | Path) -> None:
        """Write the fitted model to one file.

        The file has the ``safetensors`` format. Loading it cannot run code.

        Parameters
        ----------
        path : str or Path
            File to write, for example ``"grid.safetensors"``.
        """
        from safetensors.torch import save_file

        from koopman_graph import __version__

        operator = self._require_operator()
        self._training_radius()
        custom = callable(self.dictionary)
        config = {
            "time_step": self.time_step,
            "adjacency": self.adjacency,
            "filter_degree": self.filter_degree,
            "delays": self.delays,
            "dictionary": "custom" if custom else self.dictionary,
            "ridge": self.ridge,
            "in_channels": self.in_channels,
            "latent_dim": operator.latent_dim,
            "control_dim": operator.control_dim,
            "training": asdict(self._require_training()),
        }
        tensors = {"factors": self._stacked_factors(), **self._sizes}
        save_file(
            {name: tensor.contiguous().clone() for name, tensor in tensors.items()},
            str(path),
            metadata={
                "format": _FORMAT,
                "format_version": _FORMAT_VERSION,
                "library_version": __version__,
                "config": json.dumps(config),
            },
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        dictionary: Callable[[Tensor], Tensor] | None = None,
    ) -> GraphDMDBaseline:
        """Read a model written by :meth:`save`.

        Parameters
        ----------
        path : str or Path
            File to read.
        dictionary : callable or None, optional
            The function that the model was fitted with, if its dictionary was a
            callable. Functions are not stored in the file.

        Returns
        -------
        GraphDMDBaseline
            The fitted model.

        Raises
        ------
        ValueError
            If the file holds something else or comes from a newer version, or if
            ``dictionary`` is missing, not needed, or has another number of functions.
        """
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as file:
            metadata = file.metadata() or {}
            if metadata.get("format") != _FORMAT:
                msg = f"{path} does not contain a GraphDMDBaseline"
                raise ValueError(msg)
            if metadata.get("format_version") != _FORMAT_VERSION:
                msg = (
                    f"{path} was written by koopman-graph "
                    f"{metadata.get('library_version')}, which this version cannot read"
                )
                raise ValueError(msg)
            tensors = {name: file.get_tensor(name) for name in file.keys()}  # noqa: SIM118
        config: dict[str, Any] = json.loads(metadata["config"])
        custom = config["dictionary"] == "custom"
        if custom != (dictionary is not None):
            msg = (
                "the model was fitted with a function as dictionary; pass it as "
                "dictionary=..."
                if custom
                else f"the model uses dictionary={config['dictionary']!r}; do not "
                "pass another"
            )
            raise ValueError(msg)
        model = cls(
            time_step=config["time_step"],
            adjacency=config["adjacency"],
            filter_degree=config["filter_degree"],
            delays=config["delays"],
            dictionary=dictionary if dictionary is not None else config["dictionary"],
            ridge=config["ridge"],
        )
        channels, width = config["in_channels"], config["latent_dim"]
        lifted = model._lift(torch.zeros(1, channels * model.delays).double())
        if lifted.shape[-1] != width:
            msg = (
                f"dictionary returns {lifted.shape[-1]} functions, the model has "
                f"{width}"
            )
            raise ValueError(msg)
        operator = GraphKoopmanOperator(
            width,
            adjacency=model.adjacency,
            filter_degree=model.filter_degree,
            control_dim=config["control_dim"],
        ).double()
        modules = [operator._self]
        if model.filter_degree > 0:
            modules += operator._coupling_factors()
        factors = tensors.pop("factors")
        with torch.no_grad():
            for index, module in enumerate(modules):
                module.K.copy_(factors[:, index * width : (index + 1) * width])
            if operator.control_dim:
                control_matrix = operator._self.B
                assert control_matrix is not None
                control_matrix.copy_(factors[:, len(modules) * width :].T)
        model.operator = operator.requires_grad_(False)
        model.in_channels = channels
        model.decoder = StateReadOut(channels)
        model._sizes = tensors
        training = config["training"]
        for name in ("residual", "change"):
            training[name] = tuple(training[name])
        model._training = _Training(**training)
        return model


def as_trajectories(
    data: GraphSnapshotSequence
    | MultiTrajectory
    | Sequence[GraphSnapshotSequence]
    | Sequence[Data],
) -> list[GraphSnapshotSequence]:
    """Return a list of recordings, whatever form they have.

    Parameters
    ----------
    data : GraphSnapshotSequence, MultiTrajectory, or sequence
        One recording, several, or the snapshots of one.

    Returns
    -------
    list of GraphSnapshotSequence
        The recordings.
    """
    if isinstance(data, MultiTrajectory):
        return list(data)
    if not isinstance(data, GraphSnapshotSequence):
        data = list(data)
        if data and all(isinstance(item, GraphSnapshotSequence) for item in data):
            return list(MultiTrajectory(data))
    return [resolve_sequence(data)]


def _count_inputs(trajectories: Sequence[GraphSnapshotSequence]) -> int:
    """Check that trajectories fit together and return their number of control inputs.

    Parameters
    ----------
    trajectories : sequence of GraphSnapshotSequence
        Training trajectories.

    Returns
    -------
    int
        The number, ``0`` without inputs.

    Raises
    ------
    ValueError
        If the trajectories differ in channels or inputs.
    """
    channels = {trajectory.in_channels for trajectory in trajectories}
    if len(channels) > 1:
        msg = f"all trajectories need the same channels, got {sorted(channels)}"
        raise ValueError(msg)
    counts = {trajectory.control_dim for trajectory in trajectories}
    if len(counts) > 1:
        msg = (
            "all trajectories need the same number of control inputs, got "
            f"{sorted(counts)}. Give an undriven recording inputs of zero"
        )
        raise ValueError(msg)
    layouts = {
        trajectory.control_inputs.ndim
        for trajectory in trajectories
        if trajectory.control_inputs is not None
    }
    if len(layouts) > 1:
        msg = (
            "control_inputs must have one shape: (T, m) for inputs common to all "
            "nodes, or (T, N, m), in all trajectories"
        )
        raise ValueError(msg)
    return counts.pop()


def _checked_input(control: Tensor, num_nodes: int, width: int) -> Tensor:
    """Convert one control input and check its shape.

    Parameters
    ----------
    control : Tensor
        Input for one step.
    num_nodes : int
        Number of nodes.
    width : int
        Number of inputs of the model.

    Returns
    -------
    Tensor
        Input with shape ``(num_nodes, width)`` in double precision.

    Raises
    ------
    ValueError
        If the shape is wrong.
    """
    values = torch.as_tensor(control).detach().cpu().double()
    if values.shape not in {(width,), (num_nodes, width)}:
        msg = (
            f"each control needs shape ({width},) or ({num_nodes}, {width}), got "
            f"{tuple(values.shape)}"
        )
        raise ValueError(msg)
    return values.expand(num_nodes, width)


def _typical_sizes(regressions: Sequence[GraphRegression]) -> tuple[Tensor, Tensor]:
    """Return how much each regressor varies between rows, and within nodes over time.

    Parameters
    ----------
    regressions : sequence of GraphRegression
        Least-squares problems.

    Returns
    -------
    tuple of Tensor
        Standard deviations with shape ``(p,)``, ``0`` for a regressor that is the same
        everywhere. The second one is that of a node over time, where it moves.
    """
    from koopman_graph.identification.graph_operator import typical_size

    design = torch.cat([block.design for block in regressions])
    moved = torch.cat([block.movement() for block in regressions])
    center = design.mean(dim=0)
    squares = (design - center).square().mean(dim=0)
    spread = typical_size(squares, torch.zeros_like(squares), center)
    return spread, typical_size(squares, moved.square().mean(dim=0), center)


def _warn_about_dependent_inputs(
    regressions: Sequence[GraphRegression], num_inputs: int, has_constant: bool
) -> None:
    """Warn if inputs follow from the state in the training data.

    Parameters
    ----------
    regressions : sequence of GraphRegression
        Least-squares problems with the inputs in the last columns.
    num_inputs : int
        Number of inputs.
    has_constant : bool
        Whether the state contains a constant, which explains the mean of an input.
    """
    design = torch.cat([block.design for block in regressions])
    design = design[:: max(1, len(design) // _MAX_INPUT_ROWS)]
    states, inputs = design[:, :-num_inputs], design[:, -num_inputs:]
    if has_constant:
        states = states - states.mean(dim=0)
        inputs = inputs - inputs.mean(dim=0)
    scale = states.norm(dim=0).clamp_min(torch.finfo(states.dtype).tiny)
    solution = _linalg.lstsq(states / scale, inputs)
    left = (inputs - states / scale @ solution).square().sum(dim=0)
    # Inputs at different levels are judged by their movement.
    moved = _typical_sizes(regressions)[1][-num_inputs:].square() * len(design)
    size = torch.where(moved > 0, moved, inputs.square().sum(dim=0))
    dependent = left <= _DEPENDENT_INPUT * size
    if len(design) <= design.shape[1] or not bool(dependent.any()):
        return
    warnings.warn(
        f"Control input(s) {torch.nonzero(dependent)[:, 0].tolist()} follow from the "
        "state in the training data, for example because of feedback or because they "
        "never change. The fit cannot tell their effect from that of the state, and "
        "forecasts are valid only while this relation holds.",
        UserWarning,
        stacklevel=3,
    )


def _warn_about_default_adjacency(
    trajectories: Sequence[GraphSnapshotSequence],
) -> None:
    """Warn if ``adjacency`` was not given and the choice matters.

    Parameters
    ----------
    trajectories : sequence of GraphSnapshotSequence
        Training trajectories. The first graph of each is checked.
    """
    for trajectory in trajectories:
        degrees = node_degrees(
            trajectory[0].edge_index,
            num_nodes=trajectory.num_nodes,
            edge_weight=snapshot_edge_weight(trajectory[0]),
            dtype=torch.float64,
        )
        if float(degrees.max() - degrees.min()) > 1e-5 * float(degrees.max()):
            break
    else:
        # On graphs with equal degrees it is the same as "random_walk".
        return
    warnings.warn(
        "GraphDMDBaseline was created without adjacency and uses 'symmetric'. On this "
        "graph, whose nodes have different degrees, that does not keep equal values "
        "equal, and it rarely fits a physical network. Let select_graph_dmd choose, or "
        "pass adjacency='laplacian' (sums of differences, as in diffusion and "
        "circuits), 'random_walk' (averages), or 'symmetric' to keep the present "
        "behavior. A later release will change the default to 'random_walk'.",
        FutureWarning,
        stacklevel=3,
    )


def _graphs_of_steps(
    initial_graph: Data, future_topologies: Sequence[Data] | None, steps: int
) -> list[Data]:
    """Return the graph of every step of a forecast.

    Parameters
    ----------
    initial_graph : Data
        Starting snapshot.
    future_topologies : sequence of Data or None
        Known future graphs. The last one is repeated.
    steps : int
        Number of steps.

    Returns
    -------
    list of Data
        The graphs.

    Raises
    ------
    TypeError
        If a future graph is not a ``Data`` object.
    ValueError
        If a future graph has another number of nodes than the starting snapshot.
    """
    if not future_topologies:
        return [initial_graph] * steps
    nodes = len(initial_graph.x)
    known = []
    for step, graph in enumerate(list(future_topologies)[:steps]):
        if not isinstance(graph, Data):
            msg = (
                f"future_topologies[{step}] must be a Data object with the edges, got "
                f"{type(graph).__name__}"
            )
            raise TypeError(msg)
        if graph.x is None and "num_nodes" not in graph:
            # The number of nodes cannot be told from the edges alone.
            graph = copy.copy(graph)
            largest = int(graph.edge_index.max()) + 1 if graph.edge_index.numel() else 0
            graph.num_nodes = max(nodes, largest)
        if graph.num_nodes != nodes:
            msg = (
                f"future_topologies[{step}] has {graph.num_nodes} nodes, the starting "
                f"snapshot {nodes}"
            )
            raise ValueError(msg)
        known.append(graph)
    return known + known[-1:] * (steps - len(known))


def _as_graph(
    edge_index: Tensor | Data, num_nodes: int | None, edge_weight: Tensor | None
) -> Data:
    """Collect a graph in one object.

    Parameters
    ----------
    edge_index : Tensor or Data
        Edges, or a snapshot that contains them.
    num_nodes : int or None
        Number of nodes, for tensor input.
    edge_weight : Tensor or None
        Edge weights, for tensor input.

    Returns
    -------
    Data
        The graph.

    Raises
    ------
    ValueError
        If ``num_nodes`` is missing for tensor input.
    """
    if isinstance(edge_index, Data):
        return edge_index
    if num_nodes is None:
        msg = "num_nodes is required unless you pass a snapshot"
        raise ValueError(msg)
    graph = Data(edge_index=edge_index, num_nodes=num_nodes)
    if edge_weight is not None:
        graph.edge_weight = edge_weight
    return graph


def _is_same_graph(
    left: tuple[Tensor, Tensor | None, int], right: tuple[Tensor, Tensor | None, int]
) -> bool:
    """Return whether two graphs have the same nodes, edges, and weights.

    Parameters
    ----------
    left, right : tuple
        Edges, edge weights or ``None``, and number of nodes.

    Returns
    -------
    bool
        ``True`` if they are equal. The order of the edges does not matter.
    """
    if left[2] != right[2] or (left[1] is None) != (right[1] is None):
        return False
    if left[0].shape != right[0].shape:
        return False
    if left[0] is right[0] and left[1] is right[1]:
        return True
    edges, weights = [], []
    for edge_index, weight, nodes in (left, right):
        label = edge_index[0] * nodes + edge_index[1]
        order = label.argsort(stable=True)
        if weight is not None:
            # Repeated edges are sorted by weight.
            order = order[weight[order].argsort(stable=True)]
            order = order[label[order].argsort(stable=True)]
            weights.append(weight[order])
        edges.append(label[order])
    return torch.equal(*edges) and (not weights or torch.equal(*weights))


def _distinct_graphs(
    snapshots: Sequence[Data], limit: int
) -> list[tuple[Tensor, Tensor | None, int]]:
    """Return the different graphs among snapshots, evenly chosen if there are many.

    Parameters
    ----------
    snapshots : sequence of Data
        Snapshots.
    limit : int
        Largest number of graphs to return.

    Returns
    -------
    list of tuple
        Edges, edge weights or ``None``, and number of nodes.
    """
    unique: list[tuple[Tensor, Tensor | None, int]] = []
    seen: set[int] = set()
    candidates = []
    for snapshot in snapshots:
        if id(snapshot) not in seen:
            seen.add(id(snapshot))
            candidates.append(snapshot)
    positions = np.unique(
        np.linspace(0, len(candidates) - 1, min(len(candidates), 4 * limit)).round()
    )
    for position in positions.astype(int):
        snapshot = candidates[position]
        weight = snapshot_edge_weight(snapshot)
        graph = (
            snapshot.edge_index.detach().cpu(),
            None if weight is None else weight.detach().cpu().double(),
            int(snapshot.num_nodes),
        )
        if not any(_is_same_graph(graph, other) for other in unique):
            unique.append(graph)
    chosen = np.linspace(0, len(unique) - 1, min(len(unique), limit)).round()
    return [unique[index] for index in np.unique(chosen).astype(int)]
