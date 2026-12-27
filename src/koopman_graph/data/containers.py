"""Graph snapshot sequence containers (homogeneous and heterogeneous)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph.data.construction import (
    build_snapshots_from_arrays,
    build_snapshots_from_dynamic_arrays,
    build_windowed_snapshots,
)
from koopman_graph.data.validation import (
    ArrayLike,
    EdgeTypeTriple,
    hetero_snapshots_have_dynamic_topology,
    snapshots_have_dynamic_topology,
    validate_control_inputs,
    validate_entity_ids,
    validate_hetero_control_inputs,
    validate_hetero_observation_masks,
    validate_hetero_presence_masks,
    validate_hetero_snapshot_metadata,
    validate_node_churn_policy,
    validate_observation_masks,
    validate_parameter_trajectory,
    validate_presence_masks,
    validate_shared_hetero_topology,
    validate_shared_topology,
    validate_snapshot_metadata,
    validate_static_hyperedges,
    validate_timestamps,
)
from koopman_graph.graph_utils import (
    snapshot_edge_weight,
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
)

if TYPE_CHECKING:
    import pandas as pd


class GraphSnapshotSequence:
    """A time series on a graph: one ``Data`` snapshot per time step.

    This is the input of every model in the package. Build it from an array of shape
    ``(time, nodes, features)`` with :meth:`from_arrays`, or from a list of PyG ``Data``
    objects. All snapshots have the same nodes and features. They also share one graph,
    unless ``allow_dynamic_topology=True`` lets the edges change from step to step.
    Hyperedges, if present, must be the same in every snapshot.

    Optional records travel with the snapshots:

    * :attr:`control_inputs`: known inputs. Entry ``t`` acts on the step from ``t`` to
      ``t + 1``. Shape ``(T, C)`` for one input vector per step, or ``(T, N, C)`` for
      one per node. :class:`~koopman_graph.env.GraphKoopmanEnv` and
      :class:`~koopman_graph.baselines.DMDcBaseline` accept only the first.
    * :attr:`timestamps`: times of the snapshots, for irregular sampling.
    * :attr:`parameter_trajectory`: known parameters :math:`\\mu_t` of shape
      ``(T, d_mu)``, used by ``koopman="parametric"``.
    * :attr:`observation_masks`: which nodes were measured at each step.
    * :attr:`presence_masks`: which nodes exist at each step. Nodes that come and go
      need a row for every node that ever appears, and ``allow_node_churn=True``.

    A node can exist without being measured, so the two masks are separate. A row counts
    in a training loss only if the node exists and was measured, and losses are averaged
    over the rows that count.

    The sequence itself cannot be changed after construction. The ``Data`` objects are
    not copied, so changing one in place changes the sequence.

    Notes
    -----
    :attr:`edge_index` and :attr:`edge_weight` exist only when all snapshots share one
    graph. Otherwise use ``sequence[t].edge_index``. Training needs at least two
    snapshots; a single one is enough to start a forecast.

    Examples
    --------
    Fifty time steps of two features on three nodes in a row, with both edge directions
    listed:

    >>> import torch
    >>> from koopman_graph import GraphSnapshotSequence
    >>> features = torch.randn(50, 3, 2)
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> sequence = GraphSnapshotSequence.from_arrays(features, edge_index)
    >>> sequence.num_timesteps, sequence.num_nodes
    (50, 3)
    >>> sequence[0].x.shape
    torch.Size([3, 2])
    """

    def __init__(
        self,
        snapshots: Sequence[Data],
        *,
        allow_dynamic_topology: bool = False,
        control_inputs: Tensor | None = None,
        timestamps: Tensor | None = None,
        parameter_trajectory: Tensor | None = None,
        observation_masks: Tensor | None = None,
        presence_masks: Tensor | None = None,
        entity_ids: Sequence[str | int] | None = None,
        allow_node_churn: bool = False,
    ) -> None:
        """Check the snapshots and attach the optional records.

        Parameters
        ----------
        snapshots : sequence of Data
            Time-ordered graph snapshots. Validated for shared node count and
            feature dimension on construction. Topology is also validated to be
            shared unless ``allow_dynamic_topology=True``.
        allow_dynamic_topology : bool, optional
            When ``True``, permit per-snapshot ``edge_index`` and
            ``edge_weight``. Default is ``False``.
        control_inputs : Tensor or None, optional
            Per-timestep control inputs. Global controls use shape
            ``(num_timesteps, control_dim)``; per-node controls use
            ``(num_timesteps, num_nodes, control_dim)``. Entry ``t`` drives the
            transition from ``snapshots[t]`` to ``snapshots[t+1]``.
        timestamps : Tensor or None, optional
            Strictly increasing physical timestamps with shape
            ``(num_timesteps,)``. When present, training uses per-pair
            ``Δt = timestamps[t+1] - timestamps[t]``.
        parameter_trajectory : Tensor or None, optional
            Per-snapshot regime coordinates with shape
            ``(num_timesteps, d_mu)`` and ``d_mu >= 1``. Units are
            caller-defined (dimensionless if unspecified). Carrying this
            tensor does not change the default operator.
        observation_masks : Tensor or None, optional
            Per-timestep node observation mask with shape
            ``(num_timesteps, num_nodes)``. ``True`` (or ``1``) marks an
            observed node measurement at that snapshot.
        presence_masks : Tensor or None, optional
            Which nodes exist at each step, shape ``(num_timesteps, num_nodes)``.
            ``True`` (or ``1``) marks a node that exists. Masks with absent nodes need
            ``allow_node_churn=True``.
        entity_ids : sequence of str or int, optional
            One unique name per node row. Without it, rows are identified by their
            index.
        allow_node_churn : bool, optional
            Whether nodes may be absent at some steps. When ``True``, ``presence_masks``
            is required. Rows of absent nodes are usually filled with zeros. The set of
            all nodes must be known in advance; see
            :class:`~koopman_graph.data.EntityRemap` to map recordings into it.
        """
        snapshot_list = list(snapshots)
        if allow_dynamic_topology:
            validate_snapshot_metadata(snapshot_list)
        else:
            validate_shared_topology(snapshot_list)
        validate_static_hyperedges(snapshot_list)
        num_nodes = int(snapshot_list[0].num_nodes)
        num_timesteps = len(snapshot_list)
        if control_inputs is not None:
            validate_control_inputs(
                control_inputs,
                num_timesteps=num_timesteps,
                num_nodes=num_nodes,
            )
        if timestamps is not None:
            validate_timestamps(
                timestamps,
                num_timesteps=num_timesteps,
            )
        if parameter_trajectory is not None:
            validate_parameter_trajectory(
                parameter_trajectory,
                num_timesteps=num_timesteps,
            )
        validated_masks = None
        if observation_masks is not None:
            validated_masks = validate_observation_masks(
                observation_masks,
                num_timesteps=num_timesteps,
                num_nodes=num_nodes,
            )
        validated_presence = None
        if presence_masks is not None:
            validated_presence = validate_presence_masks(
                presence_masks,
                num_timesteps=num_timesteps,
                num_nodes=num_nodes,
            )
        validate_node_churn_policy(
            allow_node_churn=allow_node_churn,
            presence_masks=validated_presence,
        )
        validated_ids = None
        if entity_ids is not None:
            validated_ids = validate_entity_ids(entity_ids, num_nodes=num_nodes)
        # Tuple freezes collection length/order; Data elements remain borrowed.
        self._snapshots = tuple(snapshot_list)
        self._control_inputs = control_inputs
        self._timestamps = timestamps
        self._parameter_trajectory = parameter_trajectory
        self._observation_masks = validated_masks
        self._presence_masks = validated_presence
        self._entity_ids = validated_ids
        self._allow_node_churn = allow_node_churn
        self._allow_dynamic_topology = allow_dynamic_topology
        self._is_dynamic_topology = (
            allow_dynamic_topology and snapshots_have_dynamic_topology(snapshot_list)
        )

    @classmethod
    def from_arrays(
        cls,
        node_features: ArrayLike,
        edge_index: ArrayLike,
        *,
        edge_weight: ArrayLike | None = None,
        hyperedge_index: ArrayLike | None = None,
        hyperedge_weight: ArrayLike | None = None,
        control_inputs: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
        parameter_trajectory: ArrayLike | None = None,
        observation_masks: ArrayLike | None = None,
        presence_masks: ArrayLike | None = None,
        entity_ids: Sequence[str | int] | None = None,
        node_type: ArrayLike | None = None,
        edge_type: ArrayLike | None = None,
        allow_node_churn: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> GraphSnapshotSequence:
        """Build a sequence from node feature arrays and a shared topology.

        Parameters
        ----------
        node_features : array-like
            Array with shape ``(num_timesteps, num_nodes, in_channels)``.
        edge_index : array-like
            Shared edge index with shape ``(2, num_edges)``.
        edge_weight : array-like, optional
            Shared scalar edge weights with shape ``(num_edges,)``. When
            provided, attached to every snapshot.
        hyperedge_index : array-like, optional
            Shared PyG bipartite hyperedge incidence with shape ``(2, nnz)``
            (row 0 = nodes, row 1 = hyperedges).
        hyperedge_weight : array-like, optional
            Shared hyperedge weights with shape ``(num_hyperedges,)``.
            Requires ``hyperedge_index``.
        control_inputs : array-like, optional
            Per-timestep control inputs with shape ``(num_timesteps,
            control_dim)`` or ``(num_timesteps, num_nodes, control_dim)``.
        timestamps : array-like, optional
            Strictly increasing physical timestamps with shape
            ``(num_timesteps,)``.
        parameter_trajectory : array-like, optional
            Per-snapshot regime coordinates with shape
            ``(num_timesteps, d_mu)``.
        observation_masks : array-like, optional
            Per-timestep node observation mask with shape
            ``(num_timesteps, num_nodes)``.
        presence_masks : array-like, optional
            Per-timestep entity presence mask with shape
            ``(num_timesteps, num_nodes)`` (exists vs measured; see class docs).
        entity_ids : sequence of str or int, optional
            Stable key per universe row (length ``N_max``, unique).
        node_type : array-like, optional
            Kind of each node as a whole number, for models that tell kinds apart, such
            as ``GraphDMDBaseline(node_kinds=True)``.
        edge_type : array-like, optional
            Kind of each edge as a whole number, in the order of ``edge_index``.
        allow_node_churn : bool, optional
            Permit presence drops when ``True``. Default ``False``.
        dtype : torch.dtype, optional
            Type to which features, weights, controls, and parameters are converted,
            tensors included. Default is ``torch.float32``. Timestamps are stored in
            ``torch.float64``.

        Returns
        -------
        :class:`~koopman_graph.data.GraphSnapshotSequence`
            Validated snapshot sequence.

        Raises
        ------
        ValueError
            If ``node_features``, ``edge_index``, ``edge_weight``, or hyperedge
            fields have invalid shape.
        """
        built = build_snapshots_from_arrays(
            node_features,
            edge_index,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            control_inputs=control_inputs,
            timestamps=timestamps,
            parameter_trajectory=parameter_trajectory,
            observation_masks=observation_masks,
            presence_masks=presence_masks,
            node_type=node_type,
            edge_type=edge_type,
            dtype=dtype,
        )
        return cls(
            built.snapshots,
            control_inputs=built.control_inputs,
            timestamps=built.timestamps,
            parameter_trajectory=built.parameter_trajectory,
            observation_masks=built.observation_masks,
            presence_masks=built.presence_masks,
            entity_ids=entity_ids,
            allow_node_churn=allow_node_churn,
        )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame | Mapping[str, pd.DataFrame],
        graph: Any,
        *,
        inputs: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
        weight: str | None = "weight",
        edge_meaning: Literal["influences", "depends_on"] | None = None,
        node_scale: Mapping[Any, float] | pd.Series | None = None,
        node_type: str | Mapping[Any, int] | pd.Series | None = None,
        edge_type: str | None = None,
        time_unit: str = "s",
        origin: Any = None,
        allow_unrecorded: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> GraphSnapshotSequence:
        """Build a sequence from a table and a graph, matched by node names.

        The order of the nodes does not matter. If the table and the graph do not have
        the same names, an error lists the difference. Needs pandas.

        If some nodes of the graph have no sensor, do not remove them from the graph.
        Pass ``allow_unrecorded=True`` instead.

        Parameters
        ----------
        frame : pandas.DataFrame or mapping of str to pandas.DataFrame
            Table with one row per time and one column per node. For several channels
            pass one table per channel, such as ``{"angle": angles, "speed": speeds}``.
            Missing values become ``observation_masks``. They are filled with the last
            reading of the node, or before its first reading with the mean of the nodes
            measured at that time. A node without any reading gets the mean of the
            nodes around it.
        graph : networkx.Graph, networkx.DiGraph, or pandas.DataFrame
            Graph with the same node names, or its adjacency matrix with the names on
            both axes and 0 for no edge.
        inputs : pandas.DataFrame or mapping of str to pandas.DataFrame, optional
            Known inputs at each node, in the same form as ``frame``. Row ``t`` acts
            between ``t`` and ``t + 1``.
        weight : str or None, optional
            Edge attribute with the weights, used if the edges have it. Default is
            ``"weight"``. ``None`` ignores weights. Entries of a matrix are always
            weights.
        edge_meaning : {"influences", "depends_on"} or None, optional
            What an edge from ``u`` to ``v`` says about ``u``. Required for one-way
            edges, because both readings are common.
        node_scale : mapping or pandas.Series, optional
            Known positive number per node that multiplies the influence of its
            neighbors, such as 1 / inertia. See
            :func:`~koopman_graph.graph_utils.scale_by_node`.
        node_type : str, mapping, or pandas.Series, optional
            Kind of each node as a whole number, for models that tell kinds apart: the
            name of a node attribute of a networkx graph, or the kind of every name. For
            kinds such as ``"generator"``, number them first, the same way for all
            tables.
        edge_type : str or None, optional
            Edge attribute of a networkx graph with the kind of each edge as a whole
            number. Default is none.
        time_unit : str, optional
            Unit of ``timestamps`` if the rows are dates, such as ``"s"``, ``"min"``, or
            ``"h"``. Default is ``"s"``.
        origin : date, str, or None, optional
            Date that has the time 0. ``None`` (default) takes the first row, so every
            table has its own clock, and times of two tables cannot be compared. If the
            time of day matters, as for :class:`~koopman_graph.data.SeasonalProfile`,
            pass the same date to all tables, one before their first rows. A date
            without a time zone takes that of the rows.
        allow_unrecorded : bool, optional
            Whether the graph may have nodes without a column in ``frame``. They follow
            after the others, as nodes without readings. ``inputs``, ``node_scale``, and
            ``node_type`` must name them, too. If they are many, :meth:`part` keeps only
            those next to a reading. Default is ``False``, because a node without a
            column is often just misspelled.
        dtype : torch.dtype, optional
            Type of the features, weights, and inputs. Default is ``torch.float32``.

        Returns
        -------
        :class:`~koopman_graph.data.GraphSnapshotSequence`
            Sequence with the column names as ``entity_ids``. It has ``timestamps``
            unless the rows are just numbered.

        Raises
        ------
        ValueError
            If names, rows, or weights do not fit together, rows are not in time order,
            or ``edge_meaning`` is missing for one-way edges.
        TypeError
            If ``frame`` or ``graph`` has an unsupported type.

        Examples
        --------
        >>> import networkx as nx
        >>> import pandas as pd
        >>> from koopman_graph import GraphSnapshotSequence
        >>> table = pd.DataFrame({"b": [1.0, 2.0], "a": [3.0, None], "c": [5.0, 6.0]})
        >>> graph = nx.Graph([("a", "b"), ("b", "c")])
        >>> sequence = GraphSnapshotSequence.from_frame(table, graph)
        >>> sequence.entity_ids
        ('b', 'a', 'c')
        >>> sequence.observation_masks[1]
        tensor([ True, False,  True])
        """
        from koopman_graph.data._frames import sequence_from_frame

        return sequence_from_frame(
            cls,
            frame,
            graph,
            inputs=inputs,
            weight=weight,
            edge_meaning=edge_meaning,
            node_scale=node_scale,
            node_type=node_type,
            edge_type=edge_type,
            time_unit=time_unit,
            origin=origin,
            allow_unrecorded=allow_unrecorded,
            dtype=dtype,
        )

    @classmethod
    def from_dynamic_arrays(
        cls,
        node_features: ArrayLike,
        edge_indices: Sequence[ArrayLike],
        *,
        edge_weights: Sequence[ArrayLike | None] | None = None,
        control_inputs: ArrayLike | None = None,
        timestamps: ArrayLike | None = None,
        parameter_trajectory: ArrayLike | None = None,
        observation_masks: ArrayLike | None = None,
        presence_masks: ArrayLike | None = None,
        entity_ids: Sequence[str | int] | None = None,
        allow_node_churn: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> GraphSnapshotSequence:
        """Build a dynamic-topology sequence from per-timestep edge indices.

        Parameters
        ----------
        node_features : array-like
            Array with shape ``(num_timesteps, num_nodes, in_channels)``.
        edge_indices : sequence of array-like
            One edge index per timestep, each with shape ``(2, num_edges_t)``.
        edge_weights : sequence of array-like or None, optional
            Optional per-timestep scalar edge weights aligned with
            ``edge_indices``. When provided, must have the same length as
            ``edge_indices``.
        control_inputs : array-like, optional
            Per-timestep control inputs with shape ``(num_timesteps,
            control_dim)`` or ``(num_timesteps, num_nodes, control_dim)``.
        timestamps : array-like, optional
            Strictly increasing physical timestamps with shape
            ``(num_timesteps,)``.
        parameter_trajectory : array-like, optional
            Per-snapshot regime coordinates with shape
            ``(num_timesteps, d_mu)``.
        observation_masks : array-like, optional
            Per-timestep node observation mask with shape
            ``(num_timesteps, num_nodes)``.
        presence_masks : array-like, optional
            Per-timestep entity presence mask with shape
            ``(num_timesteps, num_nodes)`` (exists vs measured; see class docs).
        entity_ids : sequence of str or int, optional
            Stable key per universe row (length ``N_max``, unique).
        allow_node_churn : bool, optional
            Permit presence drops when ``True``. Default ``False``.
        dtype : torch.dtype, optional
            Type to which features, weights, controls, and parameters are converted,
            tensors included. Default is ``torch.float32``. Timestamps are stored in
            ``torch.float64``.

        Returns
        -------
        :class:`~koopman_graph.data.GraphSnapshotSequence`
            Validated snapshot sequence with ``allow_dynamic_topology=True``.

        Raises
        ------
        ValueError
            If shapes are inconsistent or ``edge_indices`` length mismatches
            ``num_timesteps``.
        """
        built = build_snapshots_from_dynamic_arrays(
            node_features,
            edge_indices,
            edge_weights=edge_weights,
            control_inputs=control_inputs,
            timestamps=timestamps,
            parameter_trajectory=parameter_trajectory,
            observation_masks=observation_masks,
            presence_masks=presence_masks,
            dtype=dtype,
        )
        return cls(
            built.snapshots,
            allow_dynamic_topology=built.allow_dynamic_topology,
            control_inputs=built.control_inputs,
            timestamps=built.timestamps,
            parameter_trajectory=built.parameter_trajectory,
            observation_masks=built.observation_masks,
            presence_masks=built.presence_masks,
            entity_ids=entity_ids,
            allow_node_churn=allow_node_churn,
        )

    @property
    def is_dynamic_topology(self) -> bool:
        """Return whether the edges or their weights change between snapshots.

        Returns
        -------
        bool
            ``True`` when the sequence was constructed with
            ``allow_dynamic_topology=True`` and at least one snapshot has another
            ``edge_index`` or ``edge_weight`` than the first.
        """
        return self._is_dynamic_topology

    @property
    def allow_dynamic_topology(self) -> bool:
        """Return whether dynamic topology mode was enabled at construction.

        Returns
        -------
        bool
            ``True`` when per-snapshot ``edge_index`` values are permitted.
        """
        return self._allow_dynamic_topology

    @property
    def control_inputs(self) -> Tensor | None:
        """Return per-timestep control inputs when present.

        Returns
        -------
        Tensor or None
            Control tensor with shape ``(num_timesteps, control_dim)`` or
            ``(num_timesteps, num_nodes, control_dim)``.
        """
        return self._control_inputs

    @property
    def has_controls(self) -> bool:
        """Return whether the sequence carries control inputs.

        Returns
        -------
        bool
            ``True`` when :attr:`control_inputs` is not ``None``.
        """
        return self._control_inputs is not None

    @property
    def control_dim(self) -> int:
        """Return the control feature dimension.

        Returns
        -------
        int
            Control dimension when controls are present, otherwise ``0``.
        """
        if self._control_inputs is None:
            return 0
        if self._control_inputs.ndim == 2:
            return int(self._control_inputs.shape[1])
        return int(self._control_inputs.shape[2])

    @property
    def timestamps(self) -> Tensor | None:
        """Return per-snapshot physical timestamps when present.

        Returns
        -------
        Tensor or None
            Timestamps with shape ``(num_timesteps,)``.
        """
        return self._timestamps

    @property
    def has_timestamps(self) -> bool:
        """Return whether the sequence carries timestamps.

        Returns
        -------
        bool
            ``True`` when :attr:`timestamps` is not ``None``.
        """
        return self._timestamps is not None

    @property
    def parameter_trajectory(self) -> Tensor | None:
        """Return per-snapshot regime coordinates when present.

        Returns
        -------
        Tensor or None
            Coordinates with shape ``(num_timesteps, d_mu)``.
        """
        return self._parameter_trajectory

    @property
    def has_parameter_trajectory(self) -> bool:
        """Return whether the sequence carries regime coordinates.

        Returns
        -------
        bool
            ``True`` when :attr:`parameter_trajectory` is not ``None``.
        """
        return self._parameter_trajectory is not None

    def delta_t_at(self, index: int) -> Tensor:
        """Return ``timestamps[index + 1] - timestamps[index]``.

        Parameters
        ----------
        index : int
            Source snapshot index for the transition pair.

        Returns
        -------
        Tensor
            Scalar time gap ``Δt`` in the units of ``timestamps``.

        Raises
        ------
        ValueError
            If timestamps are absent or ``index`` is out of range.
        """
        if self._timestamps is None:
            msg = "sequence does not contain timestamps"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps - 1:
            msg = (
                f"delta_t index {index} is out of range for "
                f"{self.num_timesteps} timesteps"
            )
            raise ValueError(msg)
        return self._timestamps[index + 1] - self._timestamps[index]

    @property
    def observation_masks(self) -> Tensor | None:
        """Return per-timestep node observation masks when present.

        Returns
        -------
        Tensor or None
            Boolean mask with shape ``(num_timesteps, num_nodes)``.
        """
        return self._observation_masks

    @property
    def has_observation_masks(self) -> bool:
        """Return whether the sequence carries observation masks.

        Returns
        -------
        bool
            ``True`` when :attr:`observation_masks` is not ``None``.
        """
        return self._observation_masks is not None

    def observation_mask_at(self, index: int) -> Tensor:
        """Return the observation mask for snapshot ``index``.

        Parameters
        ----------
        index : int
            Timestep index in ``[0, num_timesteps - 1]``.

        Returns
        -------
        Tensor
            Boolean mask with shape ``(num_nodes,)``.

        Raises
        ------
        ValueError
            If masks are absent or ``index`` is out of range.
        """
        if self._observation_masks is None:
            msg = "sequence does not contain observation_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps:
            msg = (
                f"observation mask index {index} is out of range for "
                f"{self.num_timesteps} timesteps"
            )
            raise ValueError(msg)
        return self._observation_masks[index]

    @property
    def presence_masks(self) -> Tensor | None:
        """Return which nodes exist at each step, or ``None``.

        :attr:`observation_masks` record something else: whether an existing node was
        measured.

        Returns
        -------
        Tensor or None
            Boolean mask with shape ``(num_timesteps, num_nodes)``.
        """
        return self._presence_masks

    @property
    def has_presence_masks(self) -> bool:
        """Return whether the sequence carries presence masks.

        Returns
        -------
        bool
            ``True`` when :attr:`presence_masks` is not ``None``.
        """
        return self._presence_masks is not None

    def presence_mask_at(self, index: int) -> Tensor:
        """Return the presence mask for snapshot ``index``.

        Parameters
        ----------
        index : int
            Timestep index in ``[0, num_timesteps - 1]``.

        Returns
        -------
        Tensor
            Boolean mask with shape ``(num_nodes,)``.

        Raises
        ------
        ValueError
            If masks are absent or ``index`` is out of range.
        """
        if self._presence_masks is None:
            msg = "sequence does not contain presence_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps:
            msg = (
                f"presence mask index {index} is out of range for "
                f"{self.num_timesteps} timesteps"
            )
            raise ValueError(msg)
        return self._presence_masks[index]

    @property
    def entity_ids(self) -> tuple[str | int, ...] | None:
        """Return stable entity keys for the fixed union universe.

        Returns
        -------
        tuple of str or int, or None
            One key per ``N_max`` row when provided at construction.
        """
        return self._entity_ids

    @property
    def has_entity_ids(self) -> bool:
        """Return whether the sequence carries entity ids.

        Returns
        -------
        bool
            ``True`` when :attr:`entity_ids` is not ``None``.
        """
        return self._entity_ids is not None

    @property
    def allow_node_churn(self) -> bool:
        """Return whether presence-mask entity drop-in/out is permitted.

        Returns
        -------
        bool
            ``True`` when fixed-union churn was enabled at construction.
        """
        return self._allow_node_churn

    def pair_observation_mask(self, index: int) -> Tensor:
        """Return ``mask[index] & mask[index + 1]`` for transition pairs.

        Parameters
        ----------
        index : int
            Source snapshot index for the transition pair.

        Returns
        -------
        Tensor
            Boolean mask with shape ``(num_nodes,)``.

        Raises
        ------
        ValueError
            If masks are absent or ``index`` is out of range for a pair.
        """
        if self._observation_masks is None:
            msg = "sequence does not contain observation_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps - 1:
            msg = (
                f"pair observation mask index {index} is out of range for "
                f"{self.num_timesteps} timesteps"
            )
            raise ValueError(msg)
        return self._observation_masks[index] & self._observation_masks[index + 1]

    def pair_presence_mask(self, index: int) -> Tensor:
        """Return ``presence[index] & presence[index + 1]`` for transition pairs.

        Parameters
        ----------
        index : int
            Source snapshot index for the transition pair.

        Returns
        -------
        Tensor
            Boolean mask with shape ``(num_nodes,)``.

        Raises
        ------
        ValueError
            If presence masks are absent or ``index`` is out of range for a pair.
        """
        if self._presence_masks is None:
            msg = "sequence does not contain presence_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps - 1:
            msg = (
                f"pair presence mask index {index} is out of range for "
                f"{self.num_timesteps} timesteps"
            )
            raise ValueError(msg)
        return self._presence_masks[index] & self._presence_masks[index + 1]

    def loss_mask_at(self, index: int) -> Tensor | None:
        """Return which nodes count in a loss at snapshot ``index``.

        A node counts if it exists (:attr:`presence_masks`) and was measured
        (:attr:`observation_masks`). Returns ``None`` when the sequence has neither
        mask. Average over the nodes that count, not over all rows.

        Parameters
        ----------
        index : int
            Timestep index in ``[0, num_timesteps - 1]``.

        Returns
        -------
        Tensor or None
            Boolean mask with shape ``(num_nodes,)``, or ``None`` when neither
            presence nor observation masks are attached.
        """
        presence = self.presence_mask_at(index) if self.has_presence_masks else None
        observation = (
            self.observation_mask_at(index) if self.has_observation_masks else None
        )
        if presence is None and observation is None:
            return None
        if presence is None:
            return observation
        if observation is None:
            return presence
        return presence & observation

    def pair_loss_mask(self, index: int) -> Tensor | None:
        """Return the contributing-node mask for pair objectives at ``index``.

        Composes :meth:`pair_presence_mask` and :meth:`pair_observation_mask`
        with the same present-and-observed rule as :meth:`loss_mask_at`.
        Returns ``None`` when neither mask family is attached.

        Parameters
        ----------
        index : int
            Source snapshot index for the transition pair ``(index, index + 1)``.

        Returns
        -------
        Tensor or None
            Boolean mask with shape ``(num_nodes,)``, or ``None``.
        """
        presence = self.pair_presence_mask(index) if self.has_presence_masks else None
        observation = (
            self.pair_observation_mask(index) if self.has_observation_masks else None
        )
        if presence is None and observation is None:
            return None
        if presence is None:
            return observation
        if observation is None:
            return presence
        return presence & observation

    def control_at(self, index: int) -> Tensor:
        """Return the control input driving transition from snapshot ``index``.

        Parameters
        ----------
        index : int
            Timestep index in ``[0, num_timesteps - 1]``.

        Returns
        -------
        Tensor
            Control vector for the transition ``index -> index + 1``.

        Raises
        ------
        ValueError
            If controls are absent or ``index`` is out of range.
        """
        if self._control_inputs is None:
            msg = "sequence does not contain control inputs"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps:
            msg = (
                f"control index {index} is out of range for "
                f"{self.num_timesteps} timesteps"
            )
            raise ValueError(msg)
        return self._control_inputs[index]

    def rollout_controls(self, start: int, steps: int) -> list[Tensor]:
        """Return controls for an autoregressive rollout from a start snapshot.

        Parameters
        ----------
        start : int
            Index of the initial snapshot.
        steps : int
            Number of rollout steps.

        Returns
        -------
        list of Tensor
            Control inputs for each rollout step. Empty when the sequence has
            no controls.

        Raises
        ------
        ValueError
            If ``start`` or ``steps`` are invalid or controls are unavailable
            for the requested horizon.
        """
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if start < 0 or start >= self.num_timesteps:
            msg = f"start index {start} is out of range"
            raise ValueError(msg)
        if not self.has_controls:
            return []
        end = start + steps
        if end > self.num_timesteps:
            msg = (
                f"sequence has controls for {self.num_timesteps} timesteps but "
                f"rollout from start={start} requires {steps} controls"
            )
            raise ValueError(msg)
        return [self.control_at(start + step) for step in range(steps)]

    @property
    def snapshots(self) -> tuple[Data, ...]:
        """Return the immutable sequence of graph snapshots.

        Returns
        -------
        tuple of Data
            Time-ordered PyG graph snapshots. The tuple itself cannot be
            mutated; individual ``Data`` objects are borrowed references
            (see class docstring).
        """
        return self._snapshots

    @property
    def edge_index(self) -> Tensor:
        """Return the shared edge index for static-topology sequences.

        Returns
        -------
        Tensor
            Edge index with shape ``(2, num_edges)``.

        Raises
        ------
        ValueError
            If :attr:`is_dynamic_topology` is ``True``.
        """
        if self._is_dynamic_topology:
            msg = (
                "edge_index is undefined for dynamic-topology sequences; "
                "use sequence[t].edge_index"
            )
            raise ValueError(msg)
        return self._snapshots[0].edge_index

    @property
    def edge_weight(self) -> Tensor | None:
        """Return the shared scalar edge weights for static-topology sequences.

        Returns
        -------
        Tensor or None
            Edge weights with shape ``(num_edges,)``, or ``None`` when the
            sequence is unweighted.

        Raises
        ------
        ValueError
            If :attr:`is_dynamic_topology` is ``True``.
        """
        if self._is_dynamic_topology:
            msg = (
                "edge_weight is undefined for dynamic-topology sequences; "
                "use sequence[t].edge_weight"
            )
            raise ValueError(msg)
        return snapshot_edge_weight(self._snapshots[0])

    @property
    def has_hyperedges(self) -> bool:
        """Return whether snapshots carry a hyperedge incidence.

        Returns
        -------
        bool
            ``True`` when snapshot 0 has ``hyperedge_index`` (validated as
            shared across the sequence at construction).
        """
        return snapshot_hyperedge_index(self._snapshots[0]) is not None

    @property
    def hyperedge_index(self) -> Tensor | None:
        """Return the shared hyperedge incidence when present.

        Returns
        -------
        Tensor or None
            Bipartite incidence with shape ``(2, nnz)``, or ``None`` when the
            sequence has no hyperedges.
        """
        return snapshot_hyperedge_index(self._snapshots[0])

    @property
    def hyperedge_weight(self) -> Tensor | None:
        """Return the shared hyperedge weights when present.

        Returns
        -------
        Tensor or None
            Weights with shape ``(num_hyperedges,)``, or ``None`` when
            unweighted or when hyperedges are absent.
        """
        return snapshot_hyperedge_weight(self._snapshots[0])

    @property
    def num_nodes(self) -> int:
        """Return the number of nodes in the graph topology.

        Returns
        -------
        int
            Node count shared across all snapshots.
        """
        return int(self._snapshots[0].num_nodes)

    @property
    def num_timesteps(self) -> int:
        """Return the number of timesteps in the sequence.

        Returns
        -------
        int
            Length of the temporal sequence.
        """
        return len(self._snapshots)

    @property
    def in_channels(self) -> int:
        """Return the node feature dimension.

        Returns
        -------
        int
            Feature dimension shared across all snapshots.
        """
        return int(self._snapshots[0].x.shape[1])

    def __len__(self) -> int:
        """Return the number of timesteps in the sequence.

        Returns
        -------
        int
            Same value as :attr:`num_timesteps`.
        """
        return len(self._snapshots)

    def __getitem__(self, index: int) -> Data:
        """Return the graph snapshot at ``index``.

        Parameters
        ----------
        index : int
            Timestep index.

        Returns
        -------
        Data
            Graph snapshot at the requested timestep.
        """
        return self._snapshots[index]

    def slice(self, start: int, stop: int) -> GraphSnapshotSequence:
        """Return a contiguous temporal sub-sequence.

        Parameters
        ----------
        start : int
            Inclusive start index.
        stop : int
            Exclusive stop index.

        Returns
        -------
        GraphSnapshotSequence
            Snapshots in ``[start, stop)`` with matching controls and topology
            policy.

        Raises
        ------
        ValueError
            If the bounds are negative, empty, reversed, or exceed the
            sequence length.
        """
        if start < 0 or stop <= start or stop > self.num_timesteps:
            msg = (
                "slice bounds must satisfy "
                f"0 <= start < stop <= {self.num_timesteps}, "
                f"got start={start}, stop={stop}"
            )
            raise ValueError(msg)
        return GraphSnapshotSequence(
            self._snapshots[start:stop],
            allow_dynamic_topology=self.allow_dynamic_topology,
            control_inputs=(
                None if self.control_inputs is None else self.control_inputs[start:stop]
            ),
            timestamps=(
                None if self.timestamps is None else self.timestamps[start:stop]
            ),
            parameter_trajectory=(
                None
                if self.parameter_trajectory is None
                else self.parameter_trajectory[start:stop]
            ),
            observation_masks=(
                None
                if self.observation_masks is None
                else self.observation_masks[start:stop]
            ),
            presence_masks=(
                None if self.presence_masks is None else self.presence_masks[start:stop]
            ),
            entity_ids=self.entity_ids,
            allow_node_churn=self.allow_node_churn,
        )

    def part(self, nodes: Iterable[Any] | None = None) -> GraphSnapshotSequence:
        """Return the part of the network that some nodes recorded.

        The neighbors of these nodes stay in the graph, as nodes without readings.
        Without them, nodes at the edge of the part would seem to have fewer neighbors
        than they have, and a fit would get the coupling wrong. A
        :class:`~koopman_graph.baselines.GraphDMDBaseline` or
        :class:`~koopman_graph.baselines.GraphRateBaseline` leaves out the nodes that
        depend on them, and ``summary()`` tells how many.

        Parameters
        ----------
        nodes : iterable or None, optional
            The recorded nodes: names if the sequence has ``entity_ids``, otherwise
            positions. Default is every node with at least one reading, which only
            removes nodes that are far from all readings.

        Returns
        -------
        GraphSnapshotSequence
            The given nodes, in this order, and then their neighbors in either direction
            of an edge. All edges among them are kept. ``observation_masks`` is
            ``False`` for the neighbors, also if the sequence has readings of them.
            Their features are the mean of the readings around them, as a guess to start
            forecasts from. ``entity_ids`` holds the names, or the positions in the
            whole network.

        Raises
        ------
        TypeError
            If ``nodes`` is a mask or a single node.
        ValueError
            If a node does not exist or occurs twice, no node is left, or the sequence
            has hyperedges.

        Examples
        --------
        Six nodes in a row, of which the first three have a sensor:

        >>> import torch
        >>> from koopman_graph import GraphSnapshotSequence
        >>> node = torch.arange(5)
        >>> row = torch.stack([node, node + 1])
        >>> row = torch.cat([row, row.flip(0)], dim=1)
        >>> whole = GraphSnapshotSequence.from_arrays(torch.randn(50, 6, 1), row)
        >>> part = whole.part([0, 1, 2])
        >>> part.entity_ids
        (0, 1, 2, 3)
        >>> part.observation_masks[0]
        tensor([ True,  True,  True, False])
        """
        from koopman_graph.data.partial import recorded_part

        return recorded_part(self, nodes)

    def windowed(
        self,
        n_delays: int,
        *,
        stride: int = 1,
        pad: bool = True,
        zero_unobserved: bool = True,
    ) -> GraphSnapshotSequence:
        """Return a sequence whose node features are stacked past snapshots.

        Each output snapshot at position ``i`` stores node features
        ``(num_nodes, n_delays * F)`` built from the source window ending at
        source index ``start + i * stride`` (with optional left zero-padding).
        Topology, controls, timestamps, observation masks, and presence masks
        are taken from the end of each window. Topology changes inside a
        window raise unless :attr:`allow_dynamic_topology` is ``True``.

        Parameters
        ----------
        n_delays : int
            Delay window length (must be >= 1). ``1`` returns a feature-cloned
            copy of the (possibly strided) source sequence.
        stride : int, optional
            Step between successive window ends. Default is ``1``.
        pad : bool, optional
            Zero-pad missing history at the sequence start. When ``False``,
            the first window end is ``n_delays - 1``. Default is ``True``.
        zero_unobserved : bool, optional
            Zero unobserved node rows inside each delay slot when observation
            masks are present. Default is ``True``.

        Returns
        -------
        GraphSnapshotSequence
            Windowed trajectory with stacked channel features.

        Raises
        ------
        ValueError
            If ``n_delays < 1``, ``stride < 1``, the sequence is too short when
            ``pad=False``, or a window spans a topology change on a static
            sequence.
        """
        built = build_windowed_snapshots(
            self,
            n_delays,
            stride=stride,
            pad=pad,
            zero_unobserved=zero_unobserved,
        )
        return GraphSnapshotSequence(
            built.snapshots,
            allow_dynamic_topology=built.allow_dynamic_topology,
            control_inputs=built.control_inputs,
            timestamps=built.timestamps,
            parameter_trajectory=built.parameter_trajectory,
            observation_masks=built.observation_masks,
            presence_masks=built.presence_masks,
            entity_ids=self.entity_ids,
            allow_node_churn=self.allow_node_churn,
        )

    def __iter__(self) -> Iterator[Data]:
        """Iterate over graph snapshots in temporal order.

        Yields
        ------
        Data
            Graph snapshot at each timestep.
        """
        return iter(self._snapshots)


class HeteroGraphSnapshotSequence:
    """A time series on a graph with several node or edge types.

    Snapshots use PyG ``(src_type, relation, dst_type)`` edge stores. Node
    counts ``N_τ``, feature dims ``F_τ``, and the edge-type set are fixed across
    the sequence. Per-relation ``edge_index`` values are shared unless
    ``allow_dynamic_topology=True``.

    Use it for systems with different kinds of nodes, such as generators and loads, or
    different kinds of edges between the same nodes.

    Per-type :attr:`observation_masks` mark which nodes were measured, and
    :attr:`presence_masks` which nodes exist. A node counts in a loss only if both hold.
    Absent nodes need ``allow_node_churn=True``.

    Edges are stored per type: use :attr:`edge_index_dict` for a fixed graph, or
    ``sequence[t][edge_type]``.

    The sequence cannot be changed after construction. The ``HeteroData`` objects are
    not copied.

    Parameters
    ----------
    snapshots : sequence of HeteroData
        Time-ordered heterogeneous snapshots.
    allow_dynamic_topology : bool, optional
        When ``True``, permit ``edge_index`` and ``edge_weight`` per snapshot and
        relation. Default is ``False``.
    control_inputs : Tensor or mapping of str to Tensor or None, optional
        Global ``(T, C)`` controls, single-type ``(T, N, C)``, or a dict of
        per-type ``(T, C)`` / ``(T, N_τ, C)`` tensors.
    timestamps : Tensor or None, optional
        Strictly increasing timestamps with shape ``(T,)``.
    observation_masks : mapping of str to Tensor or None, optional
        Masks with shape ``(T, N_τ)`` for every node type. ``True`` marks a measured
        node.
    presence_masks : mapping of str to Tensor or None, optional
        Per-type entity-existence masks with shape ``(T, N_τ)``. Drops require
        ``allow_node_churn=True``.
    allow_node_churn : bool, optional
        When ``True``, permit presence-driven drop-in/out per type. Default
        ``False`` rejects any presence ``False``.
    """

    def __init__(
        self,
        snapshots: Sequence[HeteroData],
        *,
        allow_dynamic_topology: bool = False,
        control_inputs: Tensor | Mapping[str, Tensor] | None = None,
        timestamps: Tensor | None = None,
        observation_masks: Mapping[str, Tensor] | None = None,
        presence_masks: Mapping[str, Tensor] | None = None,
        allow_node_churn: bool = False,
    ) -> None:
        """Initialize from a sequence of heterogeneous graph snapshots.

        Parameters
        ----------
        snapshots : sequence of HeteroData
            Time-ordered heterogeneous snapshots. Validated for fixed
            ``N_τ``, ``F_τ``, and edge-type set. Topology is shared unless
            ``allow_dynamic_topology=True``.
        allow_dynamic_topology : bool, optional
            When ``True``, permit ``edge_index`` and ``edge_weight`` per snapshot
            and relation. Default is ``False``.
        control_inputs : Tensor or mapping of str to Tensor or None, optional
            Global ``(T, C)`` controls, single-type ``(T, N, C)``, or a dict of
            per-type ``(T, C)`` / ``(T, N_τ, C)`` tensors.
        timestamps : Tensor or None, optional
            Strictly increasing timestamps with shape ``(T,)``.
        observation_masks : mapping of str to Tensor or None, optional
            Per-type masks with shape ``(T, N_τ)`` for every node type.
        presence_masks : mapping of str to Tensor or None, optional
            Per-type entity-existence masks with shape ``(T, N_τ)``.
        allow_node_churn : bool, optional
            Permit presence drops when ``True``. Default ``False``.

        Raises
        ------
        TypeError
            If a snapshot is not a ``HeteroData`` object.
        ValueError
            If there are no snapshots, nodes, features, or edge types differ between
            snapshots, edges differ without ``allow_dynamic_topology``, controls,
            timestamps, or masks have a wrong shape, or a node is absent without
            ``allow_node_churn``.
        """
        snapshot_list = list(snapshots)
        for idx, snapshot in enumerate(snapshot_list):
            if not isinstance(snapshot, HeteroData):
                msg = (
                    "HeteroGraphSnapshotSequence snapshots must be HeteroData; "
                    f"index {idx} has type {type(snapshot).__name__}"
                )
                raise TypeError(msg)

        if allow_dynamic_topology:
            node_feature_dims, num_nodes, edge_types = (
                validate_hetero_snapshot_metadata(snapshot_list)
            )
        else:
            node_feature_dims, num_nodes, edge_types = validate_shared_hetero_topology(
                snapshot_list
            )

        if control_inputs is not None:
            validate_hetero_control_inputs(
                control_inputs,
                num_timesteps=len(snapshot_list),
                num_nodes=num_nodes,
            )
        if timestamps is not None:
            validate_timestamps(
                timestamps,
                num_timesteps=len(snapshot_list),
            )
        validated_masks = None
        if observation_masks is not None:
            validated_masks = validate_hetero_observation_masks(
                observation_masks,
                num_timesteps=len(snapshot_list),
                num_nodes=num_nodes,
            )
        validated_presence = None
        if presence_masks is not None:
            validated_presence = validate_hetero_presence_masks(
                presence_masks,
                num_timesteps=len(snapshot_list),
                num_nodes=num_nodes,
            )
        validate_node_churn_policy(
            allow_node_churn=allow_node_churn,
            presence_masks=validated_presence,
        )

        self._snapshots = tuple(snapshot_list)
        self._node_feature_dims = dict(node_feature_dims)
        self._num_nodes = dict(num_nodes)
        self._edge_types = list(edge_types)
        self._node_type_names = list(node_feature_dims.keys())
        self._control_inputs: Tensor | dict[str, Tensor] | None
        if isinstance(control_inputs, Mapping):
            self._control_inputs = dict(control_inputs)
        else:
            self._control_inputs = control_inputs
        self._timestamps = timestamps
        self._observation_masks = validated_masks
        self._presence_masks = validated_presence
        self._allow_node_churn = allow_node_churn
        self._allow_dynamic_topology = allow_dynamic_topology
        self._is_dynamic_topology = (
            allow_dynamic_topology
            and hetero_snapshots_have_dynamic_topology(snapshot_list, edge_types)
        )

    @property
    def node_types(self) -> dict[str, int]:
        """Return mapping from node type name to feature dimension ``F_τ``.

        Returns
        -------
        dict of str to int
            Feature dimension per node type (ordered as in snapshot 0).
        """
        return dict(self._node_feature_dims)

    @property
    def node_type_names(self) -> tuple[str, ...]:
        """Return ordered node type names from snapshot 0.

        Returns
        -------
        tuple of str
            Node type names in schema order.
        """
        return tuple(self._node_type_names)

    @property
    def edge_types(self) -> tuple[EdgeTypeTriple, ...]:
        """Return ordered ``(src_type, relation, dst_type)`` triples.

        Returns
        -------
        tuple of (str, str, str)
            Edge types shared across the sequence.
        """
        return tuple(self._edge_types)

    @property
    def num_nodes_dict(self) -> dict[str, int]:
        """Return mapping from node type to node count ``N_τ``.

        Returns
        -------
        dict of str to int
            Fixed per-type cardinalities.
        """
        return dict(self._num_nodes)

    def num_nodes_of(self, node_type: str) -> int:
        """Return the node count for ``node_type``.

        Parameters
        ----------
        node_type : str
            Node type name.

        Returns
        -------
        int
            ``N_τ`` for the requested type.

        Raises
        ------
        KeyError
            If ``node_type`` is not in the sequence schema.
        """
        if node_type not in self._num_nodes:
            msg = (
                f"unknown node type {node_type!r}; "
                f"valid types are {sorted(self._num_nodes)!r}"
            )
            raise KeyError(msg)
        return int(self._num_nodes[node_type])

    @property
    def num_nodes(self) -> int:
        """Return node count for multiplex (single-type) sequences.

        Returns
        -------
        int
            ``N`` when the sequence has exactly one node type.

        Raises
        ------
        ValueError
            If more than one node type is present; use
            :attr:`num_nodes_dict`, :meth:`num_nodes_of`, or
            :attr:`num_nodes_total` instead.
        """
        if len(self._num_nodes) != 1:
            msg = (
                "num_nodes is defined only for single-node-type (multiplex) "
                f"sequences; got types {sorted(self._num_nodes)!r}. "
                "Use num_nodes_dict, num_nodes_of(...), or num_nodes_total."
            )
            raise ValueError(msg)
        return int(next(iter(self._num_nodes.values())))

    @property
    def num_nodes_total(self) -> int:
        """Return the sum of per-type node counts.

        Returns
        -------
        int
            ``sum_τ N_τ``.
        """
        return int(sum(self._num_nodes.values()))

    @property
    def in_channels(self) -> int:
        """Return feature dim for multiplex (single-type) sequences.

        Returns
        -------
        int
            ``F`` when exactly one node type is present.

        Raises
        ------
        ValueError
            If more than one node type is present; use :attr:`node_types`.
        """
        if len(self._node_feature_dims) != 1:
            msg = (
                "in_channels is defined only for single-node-type (multiplex) "
                f"sequences; got types {sorted(self._node_feature_dims)!r}. "
                "Use node_types[type] instead."
            )
            raise ValueError(msg)
        return int(next(iter(self._node_feature_dims.values())))

    @property
    def is_dynamic_topology(self) -> bool:
        """Return whether the edges or weights of any relation change.

        Returns
        -------
        bool
            ``True`` when dynamic topology was enabled and at least one
            relation differs from snapshot 0.
        """
        return self._is_dynamic_topology

    @property
    def allow_dynamic_topology(self) -> bool:
        """Return whether dynamic topology mode was enabled at construction.

        Returns
        -------
        bool
            ``True`` when per-snapshot per-relation ``edge_index`` is permitted.
        """
        return self._allow_dynamic_topology

    @property
    def edge_index_dict(self) -> dict[EdgeTypeTriple, Tensor]:
        """Return per-relation edge indices for static-topology sequences.

        Returns
        -------
        dict of (str, str, str) to Tensor
            Mapping from edge type to ``edge_index`` with shape ``(2, E_r)``.

        Raises
        ------
        ValueError
            If :attr:`is_dynamic_topology` is ``True``.
        """
        if self._is_dynamic_topology:
            msg = (
                "edge_index_dict is undefined for dynamic-topology sequences; "
                "use sequence[t][edge_type].edge_index"
            )
            raise ValueError(msg)
        reference = self._snapshots[0]
        return {
            edge_type: reference[edge_type].edge_index for edge_type in self._edge_types
        }

    @property
    def control_inputs(self) -> Tensor | dict[str, Tensor] | None:
        """Return control inputs when present.

        Returns
        -------
        Tensor or dict of str to Tensor or None
            Global/per-node tensor or per-type mapping.
        """
        return self._control_inputs

    @property
    def has_controls(self) -> bool:
        """Return whether the sequence carries control inputs.

        Returns
        -------
        bool
            ``True`` when :attr:`control_inputs` is not ``None``.
        """
        return self._control_inputs is not None

    @property
    def control_dim(self) -> int:
        """Return the control feature dimension.

        Returns
        -------
        int
            Shared control dimension when controls are present, else ``0``.
        """
        controls = self._control_inputs
        if controls is None:
            return 0
        if isinstance(controls, Mapping):
            first = next(iter(controls.values()))
            if first.ndim == 2:
                return int(first.shape[1])
            return int(first.shape[2])
        if controls.ndim == 2:
            return int(controls.shape[1])
        return int(controls.shape[2])

    @property
    def timestamps(self) -> Tensor | None:
        """Return per-snapshot physical timestamps when present.

        Returns
        -------
        Tensor or None
            Timestamps with shape ``(num_timesteps,)``.
        """
        return self._timestamps

    @property
    def has_timestamps(self) -> bool:
        """Return whether the sequence carries timestamps.

        Returns
        -------
        bool
            ``True`` when :attr:`timestamps` is not ``None``.
        """
        return self._timestamps is not None

    @property
    def observation_masks(self) -> dict[str, Tensor] | None:
        """Return per-type observation masks when present.

        Returns
        -------
        dict of str to Tensor or None
            Boolean masks with shape ``(T, N_τ)`` per node type.
        """
        if self._observation_masks is None:
            return None
        return dict(self._observation_masks)

    @property
    def has_observation_masks(self) -> bool:
        """Return whether the sequence carries observation masks.

        Returns
        -------
        bool
            ``True`` when :attr:`observation_masks` is not ``None``.
        """
        return self._observation_masks is not None

    def observation_mask_at(self, index: int) -> dict[str, Tensor]:
        """Return per-type observation masks at ``index``.

        Parameters
        ----------
        index : int
            Timestep index.

        Returns
        -------
        dict of str to Tensor
            Boolean masks with shape ``(N_τ,)`` per node type.

        Raises
        ------
        ValueError
            If the sequence has no observation masks.
        IndexError
            If ``index`` is out of range.
        """
        if self._observation_masks is None:
            msg = "sequence does not contain observation_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps:
            msg = f"index must satisfy 0 <= index < {self.num_timesteps}, got {index}"
            raise IndexError(msg)
        return {
            node_type: mask[index]
            for node_type, mask in self._observation_masks.items()
        }

    def pair_observation_mask(self, index: int) -> dict[str, Tensor]:
        """Return per-type masks observed at both ``index`` and ``index + 1``.

        Parameters
        ----------
        index : int
            Index of the first snapshot in the consecutive pair.

        Returns
        -------
        dict of str to Tensor
            Element-wise ``AND`` of consecutive masks per node type.

        Raises
        ------
        ValueError
            If the sequence has no observation masks.
        IndexError
            If ``index`` is not a valid pair start.
        """
        if self._observation_masks is None:
            msg = "sequence does not contain observation_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps - 1:
            msg = (
                f"index must satisfy 0 <= index < {self.num_timesteps - 1}, got {index}"
            )
            raise IndexError(msg)
        return {
            node_type: mask[index] & mask[index + 1]
            for node_type, mask in self._observation_masks.items()
        }

    @property
    def presence_masks(self) -> dict[str, Tensor] | None:
        """Return which nodes of each type exist at each step, or ``None``.

        :attr:`observation_masks` record something else: whether an existing node was
        measured.

        Returns
        -------
        dict of str to Tensor or None
            Boolean masks with shape ``(T, N_τ)`` per node type.
        """
        if self._presence_masks is None:
            return None
        return dict(self._presence_masks)

    @property
    def has_presence_masks(self) -> bool:
        """Return whether the sequence carries presence masks.

        Returns
        -------
        bool
            ``True`` when :attr:`presence_masks` is not ``None``.
        """
        return self._presence_masks is not None

    def presence_mask_at(self, index: int) -> dict[str, Tensor]:
        """Return per-type presence masks at ``index``.

        Parameters
        ----------
        index : int
            Timestep index.

        Returns
        -------
        dict of str to Tensor
            Boolean masks with shape ``(N_τ,)`` per node type.

        Raises
        ------
        ValueError
            If the sequence has no presence masks.
        IndexError
            If ``index`` is out of range.
        """
        if self._presence_masks is None:
            msg = "sequence does not contain presence_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps:
            msg = f"index must satisfy 0 <= index < {self.num_timesteps}, got {index}"
            raise IndexError(msg)
        return {
            node_type: mask[index] for node_type, mask in self._presence_masks.items()
        }

    def pair_presence_mask(self, index: int) -> dict[str, Tensor]:
        """Return per-type masks present at both ``index`` and ``index + 1``.

        Parameters
        ----------
        index : int
            Index of the first snapshot in the consecutive pair.

        Returns
        -------
        dict of str to Tensor
            Element-wise ``AND`` of consecutive presence masks per node type.

        Raises
        ------
        ValueError
            If the sequence has no presence masks.
        IndexError
            If ``index`` is not a valid pair start.
        """
        if self._presence_masks is None:
            msg = "sequence does not contain presence_masks"
            raise ValueError(msg)
        if index < 0 or index >= self.num_timesteps - 1:
            msg = (
                f"index must satisfy 0 <= index < {self.num_timesteps - 1}, got {index}"
            )
            raise IndexError(msg)
        return {
            node_type: mask[index] & mask[index + 1]
            for node_type, mask in self._presence_masks.items()
        }

    @property
    def allow_node_churn(self) -> bool:
        """Return whether presence-mask entity drop-in/out is permitted.

        Returns
        -------
        bool
            ``True`` when fixed-union churn was enabled at construction.
        """
        return self._allow_node_churn

    def loss_mask_at(self, index: int) -> dict[str, Tensor] | None:
        """Return, for each type, which nodes count in a loss at ``index``.

        A node counts if it exists (:attr:`presence_masks`) and was measured
        (:attr:`observation_masks`). Returns ``None`` when the sequence has neither
        mask.

        Parameters
        ----------
        index : int
            Timestep index.

        Returns
        -------
        dict of str to Tensor or None
            Boolean masks with shape ``(N_τ,)`` per node type, or ``None``.
        """
        presence = self.presence_mask_at(index) if self.has_presence_masks else None
        observation = (
            self.observation_mask_at(index) if self.has_observation_masks else None
        )
        if presence is None and observation is None:
            return None
        if presence is None:
            assert observation is not None
            return observation
        if observation is None:
            return presence
        return {
            node_type: presence[node_type] & observation[node_type]
            for node_type in presence
        }

    def pair_loss_mask(self, index: int) -> dict[str, Tensor] | None:
        """Return per-type contributing masks for pair objectives at ``index``.

        Composes :meth:`pair_presence_mask` and :meth:`pair_observation_mask`
        with the same present-and-observed rule as :meth:`loss_mask_at`.
        Returns ``None`` when neither mask family is attached.

        Parameters
        ----------
        index : int
            Source snapshot index for the transition pair ``(index, index + 1)``.

        Returns
        -------
        dict of str to Tensor or None
            Boolean masks with shape ``(N_τ,)`` per node type, or ``None``.
        """
        presence = self.pair_presence_mask(index) if self.has_presence_masks else None
        observation = (
            self.pair_observation_mask(index) if self.has_observation_masks else None
        )
        if presence is None and observation is None:
            return None
        if presence is None:
            assert observation is not None
            return observation
        if observation is None:
            return presence
        return {
            node_type: presence[node_type] & observation[node_type]
            for node_type in presence
        }

    @property
    def snapshots(self) -> tuple[HeteroData, ...]:
        """Return the immutable sequence of heterogeneous snapshots.

        Returns
        -------
        tuple of HeteroData
            Time-ordered snapshots (borrowed references).
        """
        return self._snapshots

    @property
    def num_timesteps(self) -> int:
        """Return the number of timesteps in the sequence.

        Returns
        -------
        int
            Length of the temporal sequence.
        """
        return len(self._snapshots)

    def __len__(self) -> int:
        """Return the number of timesteps in the sequence.

        Returns
        -------
        int
            Same value as :attr:`num_timesteps`.
        """
        return len(self._snapshots)

    def __getitem__(self, index: int) -> HeteroData:
        """Return the heterogeneous snapshot at ``index``.

        Parameters
        ----------
        index : int
            Timestep index.

        Returns
        -------
        HeteroData
            Snapshot at the requested timestep.
        """
        return self._snapshots[index]

    def __iter__(self) -> Iterator[HeteroData]:
        """Iterate over heterogeneous snapshots in temporal order.

        Yields
        ------
        HeteroData
            Snapshot at each timestep.
        """
        return iter(self._snapshots)

    def slice(self, start: int, stop: int) -> HeteroGraphSnapshotSequence:
        """Return a contiguous temporal sub-sequence.

        Parameters
        ----------
        start : int
            Inclusive start index.
        stop : int
            Exclusive stop index.

        Returns
        -------
        HeteroGraphSnapshotSequence
            Snapshots in ``[start, stop)`` with matching metadata.

        Raises
        ------
        ValueError
            If the bounds are invalid.
        """
        if start < 0 or stop <= start or stop > self.num_timesteps:
            msg = (
                "slice bounds must satisfy "
                f"0 <= start < stop <= {self.num_timesteps}, "
                f"got start={start}, stop={stop}"
            )
            raise ValueError(msg)

        controls: Tensor | dict[str, Tensor] | None
        if self._control_inputs is None:
            controls = None
        elif isinstance(self._control_inputs, Mapping):
            controls = {
                node_type: tensor[start:stop]
                for node_type, tensor in self._control_inputs.items()
            }
        else:
            controls = self._control_inputs[start:stop]

        masks = None
        if self._observation_masks is not None:
            masks = {
                node_type: mask[start:stop]
                for node_type, mask in self._observation_masks.items()
            }
        presence = None
        if self._presence_masks is not None:
            presence = {
                node_type: mask[start:stop]
                for node_type, mask in self._presence_masks.items()
            }

        return HeteroGraphSnapshotSequence(
            self._snapshots[start:stop],
            allow_dynamic_topology=self.allow_dynamic_topology,
            control_inputs=controls,
            timestamps=(
                None if self._timestamps is None else self._timestamps[start:stop]
            ),
            observation_masks=masks,
            presence_masks=presence,
            allow_node_churn=self.allow_node_churn,
        )
