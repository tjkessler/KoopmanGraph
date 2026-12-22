"""The GraphKoopmanModel class."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch_geometric.data import Data, HeteroData

from koopman_graph._evaluation import evaluation_mode
from koopman_graph.adaptation.rls import AdaptationStepResult, RecursiveKoopmanAdapter
from koopman_graph.data import (
    GraphDynamicsConfig,
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    RolloutStartIndices,
    SnapshotSequence,
    WindowLikeSampler,
    mask_hetero_snapshot_features,
)
from koopman_graph.data.validation import (
    check_finite_features,
    warn_about_uneven_time_steps,
)
from koopman_graph.graph_utils import (
    OrbitMethod,
    autoregressive_hetero_latent_rollout,
    hold_last_relation_topology_at,
    pack_hetero_rollout_snapshots,
    propagate_latent,
    resolve_delta_t,
    resolve_edge_index,
    resolve_edge_weight,
    snapshot_head_index,
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
    snapshot_tail_index,
)
from koopman_graph.metrics import EvaluationResult
from koopman_graph.nn import (
    DEFAULT_TOPOLOGY_EMBEDDING_DIM,
    AdaptiveAdjacency,
    HypergraphDecoder,
    HypergraphEncoder,
    PredictedTopologyHead,
    PresenceHead,
    RelGraphDecoder,
    RelGraphEncoder,
    SparseCandidateTopologyHead,
    TopologyPolicy,
    bind_hypergraph_decoder,
    check_encoder_operator_receptive_field,
)
from koopman_graph.nn.delay import history_from_snapshots
from koopman_graph.nn.heterogeneous import (
    resolve_multiplex_relation_inputs,
    resolve_typed_relation_inputs,
)
from koopman_graph.observables import (
    PHYSICS_POSITION,
    PhysicsLiftingFn,
    PhysicsPosition,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
    InitMode,
    Parameterization,
)
from koopman_graph.operators.control import ControlMode
from koopman_graph.operators.parametric import WeightKind
from koopman_graph.protocols import DynamicsMode
from koopman_graph.spectrum_types import KoopmanSpectrum
from koopman_graph.training import (
    EarlyStoppingMonitor,
    ExtraLosses,
    FitCallback,
    FitHistory,
    LossWeights,
    LossWeightSchedule,
    LRSchedulerFactory,
    TrainingInput,
    ValidationInput,
    run_fit_loop,
    warn_about_feature_scale,
    warn_about_learned_edges,
    warn_about_one_way_edges,
)
from koopman_graph.training.device import inputs_to_device, resolve_device

from .encoding import (
    encode_at_index,
    encode_features,
)
from .encoding import (
    encode_rollout_origin as encode_rollout_origin_helper,
)
from .factory import (
    DEFAULT_BILINEAR_RANK,
    DEFAULT_CONTROL_MODE,
    DEFAULT_KOOPMAN_INIT_MODE,
    DEFAULT_KOOPMAN_INIT_SCALE,
    DEFAULT_KOOPMAN_LOCAL_RANK,
    DEFAULT_KOOPMAN_LOCAL_WINDOW,
    DEFAULT_KOOPMAN_MAX_SPECTRAL_RADIUS,
    DEFAULT_KOOPMAN_NUM_MODES,
    DEFAULT_KOOPMAN_PARAMETER_DIM,
    DEFAULT_KOOPMAN_PARAMETERIZATION,
    DEFAULT_KOOPMAN_WEIGHT_KIND,
    Decoder,
    Encoder,
    KoopmanArg,
    apply_resolved_components,
    resolve_model_components,
)
from .inference import (
    compute_model_spectrum,
    evaluate_sequence,
    latent_decode_rollout,
    predict_at_snapshots,
    predict_snapshots,
    rollout_noise_context,
    sequence_subspace_invariance,
    warn_if_spectrum_unidentified,
)
from .online_adaptation import (
    disable_online_adaptation as disable_online_adaptation_helper,
)
from .online_adaptation import (
    enable_online_adaptation as enable_online_adaptation_helper,
)
from .online_adaptation import (
    run_adapt_step,
)
from .timing import resolve_time_increments, validate_uniform_discrete_increments
from .validation import (
    prepare_fit_inputs,
    uses_cell_complex_modules,
    uses_hypergraph_modules,
    uses_relgraph_modules,
    uses_sheaf_modules,
    uses_simplicial_modules,
)

if TYPE_CHECKING:
    from koopman_graph.distributed import DistributedWindowSampler
    from koopman_graph.identification import (
        IdentificationConfig,
        IdentificationReport,
        SubspaceInvarianceReport,
    )


class GraphKoopmanModel(nn.Module):
    """Linear dynamics on a graph, in coordinates learned by neural networks.

    An encoder maps the measurements at each node to ``latent_dim`` latent coordinates.
    A Koopman operator, which is a linear map, advances the coordinates by one time
    step. A decoder maps them back to measurements. Forecasts repeat the linear step
    (:meth:`predict`), and the eigenvalues of the operator give the growth rates and
    frequencies of the system (:meth:`spectrum`).

    Fit :class:`~koopman_graph.baselines.GraphDMDBaseline` first. It takes the same
    data, is scored by the same evaluation, and is fitted by least squares in about a
    second. Train this model when a fixed dictionary is not accurate enough.

    Attributes
    ----------
    encoder : nn.Module
        Maps node features to latent coordinates.
    decoder : nn.Module
        Maps latent coordinates to node features.
    latent_dim : int
        Number of latent coordinates per node.
    time_step : float
        Time between two snapshots. Growth rates and frequencies are per unit of it.
    koopman : nn.Module
        The linear operator, a
        :class:`~koopman_graph.operators.KoopmanOperatorContract`.
    koopman_kind : str
        Kind of operator, for example ``"pernode"`` or ``"graph"``.
    dynamics_mode : {"discrete", "continuous", "stochastic"}
        Whether the operator is a step map, a generator, or a step map with process
        noise.
    identification_report : IdentificationReport or None
        Result of the closed-form operator fit after ``fit(..., identification=...)``.
    graph_dynamics : GraphDynamicsConfig or None
        Settings of the edge-prediction head, if the model predicts its own edges.
    predicted_topology : nn.Module or None
        The edge-prediction head built from ``graph_dynamics``.
    presence_head : PresenceHead or None
        Predicts which nodes are present when ``graph_dynamics`` is set.

    Notes
    -----
    .. rubric:: Choosing the operator

    ``koopman`` sets how nodes enter the linear step:

    ``"pernode"`` (default)
        One matrix shared by all nodes. Nodes interact only through the encoder and
        decoder.
    ``"graph"``
        Adds a matrix for the neighbors, so the linear step itself couples the nodes.
        Use it when interactions drive the dynamics, when you want modes of the whole
        network, or when the model must transfer to another graph.
    ``"hypergraph"``, ``"hetero_graph"``, ``"hodge"``
        Coupling through hyperedges, through several node and edge types, or through the
        graph Laplacian.
    ``"switched"``, ``"mixture"``, ``"global_local"``
        Operators that depend on the latent state: one of two matrices at each step, a
        weighted average of two, or one matrix plus a low-rank correction from recent
        steps. For systems that change regime or drift.
    ``"parametric"``
        An operator that depends on a known operating condition, such as a temperature.

    .. rubric:: Choosing the parameterization

    ``koopman_parameterization`` sets which matrices the operator can represent:

    ``"dense"`` (default)
        Any matrix. If training leaves an eigenvalue above one, long forecasts grow
        without bound.
    ``"stable"``
        Every matrix with spectral radius below ``koopman_max_spectral_radius``, damped
        oscillations included. Recommended for long forecasts of systems that do not
        grow. For ``koopman="graph"`` the bound holds for the whole network on every
        undirected graph.
    ``"schur"``, ``"lyapunov"``, ``"dissipative"``
        Stable, but with real eigenvalues only. They cannot represent oscillation.
    ``"odo"``
        Bounds the norm of each matrix. In discrete time this also bounds its spectral
        radius.

    Except with ``"stable"``, a bound on the individual matrices of a graph operator
    does not bound the whole network. Look at the largest magnitude in :meth:`spectrum`
    instead.

    Examples
    --------
    Fit a model to diffusion on a ring and read the slowest mode:

    >>> import torch
    >>> from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> sequence = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=8, num_timesteps=20, in_channels=2, topology="ring", seed=0
    ... )
    >>> _ = torch.manual_seed(0)
    >>> model = GraphKoopmanModel(
    ...     GNNEncoder(2, 16, 8, num_layers=1),
    ...     GNNDecoder(8, 16, 2, num_layers=1),
    ...     latent_dim=8,
    ...     time_step=0.1,
    ...     koopman="graph",
    ...     koopman_parameterization="stable",
    ... )
    >>> history = model.fit(sequence, epochs=5, lr=1e-2)
    >>> history.loss[-1] < history.loss[0]
    True
    >>> forecast = model.predict(sequence[0], steps=3)
    >>> len(forecast), tuple(forecast[0].x.shape)
    (3, (8, 2))
    >>> spectrum = model.spectrum(edge_index=sequence.edge_index, num_nodes=8)
    >>> bool(spectrum.magnitudes.max() < 1.0)
    True
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        latent_dim: int,
        time_step: float,
        *,
        dynamics_mode: DynamicsMode = "discrete",
        koopman: KoopmanArg = None,
        koopman_init_mode: InitMode = DEFAULT_KOOPMAN_INIT_MODE,
        koopman_init_scale: float = DEFAULT_KOOPMAN_INIT_SCALE,
        koopman_parameterization: Parameterization = DEFAULT_KOOPMAN_PARAMETERIZATION,
        koopman_max_spectral_radius: float = DEFAULT_KOOPMAN_MAX_SPECTRAL_RADIUS,
        koopman_auxiliary_hidden_dims: Sequence[int] | None = None,
        koopman_sparsity: str = "dense",
        koopman_adjacency: str = "symmetric",
        koopman_filter_degree: int = 1,
        koopman_hypergraph_incidence_mode: str = "zhou_symmetric",
        koopman_local_window: int = DEFAULT_KOOPMAN_LOCAL_WINDOW,
        koopman_local_rank: int = DEFAULT_KOOPMAN_LOCAL_RANK,
        koopman_local_hidden_dims: Sequence[int] | None = None,
        koopman_orbit_partition: Sequence[Sequence[int]] | None = None,
        koopman_auto_orbits: bool = False,
        koopman_orbit_method: OrbitMethod = "auto",
        koopman_symmetry: str | None = None,
        control_dim: int = 0,
        control_mode: ControlMode = DEFAULT_CONTROL_MODE,
        bilinear_rank: int | None = DEFAULT_BILINEAR_RANK,
        physics_lifting_fn: PhysicsLiftingFn | None = None,
        physics_preset: str | None = None,
        physics_dim: int = 0,
        physics_position: PhysicsPosition = PHYSICS_POSITION,
        n_delays: int = 1,
        learn_topology: str | None = None,
        topology_embedding_dim: int = DEFAULT_TOPOLOGY_EMBEDDING_DIM,
        graph_dynamics: GraphDynamicsConfig | None = None,
        koopman_node_types: Sequence[str] | None = None,
        koopman_edge_types: Sequence[Sequence[str]] | None = None,
        koopman_relation_tying: str = "independent",
        koopman_basis_size: int | None = None,
        koopman_synthesize_reverse_relations: bool = False,
        koopman_latent_dims: Mapping[str, int] | None = None,
        koopman_num_modes: int = DEFAULT_KOOPMAN_NUM_MODES,
        koopman_parameter_dim: int = DEFAULT_KOOPMAN_PARAMETER_DIM,
        koopman_weight_kind: WeightKind = DEFAULT_KOOPMAN_WEIGHT_KIND,
    ) -> None:
        """Assemble the model from an encoder, a decoder, and an operator.

        Parameters
        ----------
        encoder : nn.Module
            Encoder from :mod:`koopman_graph.nn`, for example
            :class:`~koopman_graph.nn.GNNEncoder`. With ``n_delays > 1``, give it
            ``in_channels = n_delays * num_features``.
        decoder : nn.Module
            Matching decoder, for example :class:`~koopman_graph.nn.GNNDecoder`. Its
            ``latent_dim`` must equal the ``latent_dim`` below.
        latent_dim : int
            Number of latent coordinates per node: ``encoder.latent_dim + physics_dim``.
        time_step : float
            Time between two snapshots, in the unit you want rates and frequencies in.
        dynamics_mode : {"discrete", "continuous", "stochastic"}, optional
            ``"discrete"`` (default) learns the map from one snapshot to the next.
            ``"continuous"`` learns a generator and integrates it with matrix
            exponentials; use it for irregularly sampled data. ``"stochastic"`` adds
            learned process noise to the discrete map; it works with the operator kinds
            ``"pernode"``, ``"graph"``, and ``"hetero_graph"``.
        koopman : str, KoopmanOperatorContract, or None, optional
            Operator kind: ``"pernode"`` (same as ``None``, the default), ``"graph"``,
            ``"hypergraph"``, ``"hetero_graph"``, ``"hodge"``, ``"switched"``,
            ``"mixture"``, ``"global_local"``, or ``"parametric"``. See the class notes
            for when to use which. Only ``"pernode"``, ``"graph"``, and
            ``"hetero_graph"`` support continuous time. You can also pass an operator
            module; the ``koopman_*`` options must then stay at their defaults. A model
            with an operator, encoder, or decoder class of your own cannot be saved.
        koopman_init_mode : {"identity", "identity_noise", "xavier"}, optional
            How the operator is initialized. The default ``"identity_noise"`` starts at
            a small random rotation, so no mode grows at the start of training.
        koopman_init_scale : float, optional
            Size of that rotation. Default is ``1e-2``.
        koopman_parameterization : str, optional
            Which matrices the operator can represent. ``"dense"`` (default) allows any
            matrix. ``"stable"`` keeps every mode from growing and still allows
            oscillation; use it for long forecasts. For operators that depend on the
            state it constrains each matrix, not their combination. It is available for
            all kinds except ``"hypergraph"``, ``"hetero_graph"``, ``"hodge"``, and
            ``"parametric"``. ``"schur"``, ``"lyapunov"``, and ``"dissipative"`` allow
            real eigenvalues only, and ``"odo"`` bounds the matrix norm. In discrete
            time, ``"row_stochastic"``, ``"doubly_stochastic"``, and ``"symplectic"``
            give Markov and Hamiltonian matrices. ``"auxiliary_spectral"`` (continuous,
            ``"pernode"`` only) lets a small network set the eigenvalues from the latent
            state, for frequencies that change with amplitude.
        koopman_max_spectral_radius : float, optional
            Bound on the eigenvalue magnitude per step for every parameterization except
            ``"dense"``, ``"dissipative"``, and the Markov and Hamiltonian ones. Default
            is ``1.0``, which is also the largest value that ``"stable"``, ``"schur"``,
            and ``"lyapunov"`` accept. In continuous time it is instead the fastest
            decay rate of ``"schur"`` and ``"lyapunov"``, and ``"stable"`` ignores it.
        koopman_auxiliary_hidden_dims : sequence of int or None, optional
            Hidden widths of the ``"auxiliary_spectral"`` network. Default is
            ``(64, 64)``.
        koopman_sparsity : {"dense", "block_diagonal", "distributed"}, optional
            How inverses and spectra of network operators are computed. ``"dense"``
            (default) builds the full ``N·d`` matrix. ``"block_diagonal"`` approximates
            the inverse node by node, and in continuous time it ignores the neighbor
            coupling. ``"distributed"`` never builds the matrix and returns only the
            leading modes; use it for large graphs. Training on several devices is
            separate: see ``strategy`` in :meth:`fit`.
        koopman_adjacency : {"symmetric", "random_walk", "dual_random_walk"}, optional
            How the adjacency matrix is normalized for ``koopman="graph"``.
            ``"symmetric"`` (default) assumes undirected edges. ``"random_walk"``
            averages over the neighbors, and ``"dual_random_walk"`` treats the two
            directions of one-way edges separately. With one-way edges, a node sees the
            nodes that its edges point to, the opposite of message passing in PyTorch
            Geometric.
        koopman_filter_degree : int, optional
            Number of hops the linear step reaches for discrete ``koopman="graph"``,
            with one matrix per hop. Default is ``1``. ``0`` keeps the self term only.
        koopman_hypergraph_incidence_mode : str, optional
            Normalization for ``koopman="hypergraph"``: ``"zhou_symmetric"`` (default,
            undirected), ``"forward_random_walk"``, or ``"dual_random_walk"`` (directed
            hyperedges).
        koopman_local_window : int, optional
            Number of recent latent states used by ``koopman="global_local"``. Default
            is ``4``.
        koopman_local_rank : int, optional
            Rank of the correction in ``koopman="global_local"``. Default is ``2``.
        koopman_local_hidden_dims : sequence of int or None, optional
            Hidden widths of the network that computes this correction. Default is
            ``(32,)``.
        koopman_orbit_partition : sequence of sequence of int or None, optional
            Groups of equivalent nodes. Each group gets its own self matrix, and for
            ``koopman="graph"`` and ``"hypergraph"`` also its own neighbor or hyperedge
            matrix. Also for discrete ``"hetero_graph"``.
        koopman_auto_orbits : bool, optional
            Find these groups from the symmetries of the first graph the model sees.
            Needs the ``symmetry`` extra when the graph has any. Default is ``False``.
        koopman_orbit_method : {"auto", "exact"}, optional
            How symmetries are found with ``koopman_auto_orbits``. Default is
            ``"auto"``.
        koopman_symmetry : {None, "isotypic"}, optional
            ``"isotypic"`` ties matrices over the exact automorphism group of the graph,
            for discrete ``koopman="graph"``. Not combinable with the orbit options.
            Default is ``None``.
        control_dim : int, optional
            Number of control inputs. ``0`` (default) means no control.
        control_mode : {"additive", "bilinear"}, optional
            ``"additive"`` (default) adds ``u @ B`` to the step. ``"bilinear"`` also
            lets controls scale the latent state, for control-affine systems.
        bilinear_rank : int or None, optional
            Rank of the bilinear control matrices. ``None`` (default) means full rank.
        physics_lifting_fn : callable or None, optional
            Function from a ``Data`` snapshot to known observables of shape
            ``(num_nodes, physics_dim)``. They are placed before the learned
            coordinates.
        physics_preset : str or None, optional
            Built-in lifting used when ``physics_lifting_fn`` is not given, for example
            ``"graph_laplacian"``. See :mod:`koopman_graph.observables`.
        physics_dim : int, optional
            Number of these observables per node. ``0`` (default) without physics
            lifting. For ``"graph_laplacian"`` it equals the number of node features.
        physics_position : {"prepend"}, optional
            Place of the physics observables in the latent vector. ``"prepend"`` is the
            only option.
        n_delays : int, optional
            Number of consecutive snapshots the encoder sees. ``1`` (default) uses the
            current one. Use more when the measurements do not determine the state, for
            example positions without velocities. The encoder is wrapped in
            :class:`~koopman_graph.nn.DelayEmbeddingEncoder` and must be a GNN, GAT,
            SAGE, diffusion-convolution, or graph transformer encoder.
        learn_topology : {"self_adaptive"} or None, optional
            ``"self_adaptive"`` replaces the edges in the data with one learned weighted
            graph over all node pairs. Hyperedges are kept. Default is ``None``.
        topology_embedding_dim : int, optional
            Width of the node embeddings behind the learned graph. Default is ``8``.
        graph_dynamics : GraphDynamicsConfig or None, optional
            Predict the edges of the next step from the latent state and use them in
            forecasts. ``None`` (default) keeps the edges of the data. Not combinable
            with ``learn_topology`` unless ``topology_head="none"``.
        koopman_node_types : sequence of str or None, optional
            Node types of ``koopman="hetero_graph"``, in order. Default is one type,
            ``"node"``.
        koopman_edge_types : sequence of sequence of str or None, optional
            ``(source, relation, target)`` triples of ``koopman="hetero_graph"``. With
            several node types the order is kept. With one node type they are sorted by
            name, and ``edge_indices`` in :meth:`spectrum` must have this order too:
            ``koopman.edge_types`` lists it.
        koopman_relation_tying : {"independent", "basis"}, optional
            One matrix per relation (``"independent"``, default), or relations built
            from a few shared matrices (``"basis"``).
        koopman_basis_size : int or None, optional
            Number of shared matrices for ``koopman_relation_tying="basis"``.
        koopman_synthesize_reverse_relations : bool, optional
            Add a reverse relation for every edge type and resize the encoder and
            decoder to match. The snapshots must contain the reverse edges; see
            :func:`~koopman_graph.graph_utils.materialize_reverse_relation_edges`.
            Default is ``False``.
        koopman_latent_dims : mapping of str to int or None, optional
            Latent width of each node type, if they differ. For
            ``koopman="hetero_graph"``.
        koopman_num_modes : int, optional
            Number of matrices that ``koopman="parametric"`` interpolates. Default is
            ``2``.
        koopman_parameter_dim : int, optional
            Number of values that describe the operating condition for
            ``koopman="parametric"``. Default is ``1``. Store them in
            :attr:`~koopman_graph.data.GraphSnapshotSequence.parameter_trajectory`.
        koopman_weight_kind : {"rbf", "simplex"}, optional
            Interpolation weights for ``koopman="parametric"``: Gaussian kernels
            (``"rbf"``, default) or a softmax of a linear function.

        Raises
        ------
        ValueError
            If sizes do not match, an option does not apply to the chosen operator, or
            options exclude each other.
        TypeError
            If ``koopman`` is neither a string nor a module, or ``graph_dynamics`` is
            not a :class:`~koopman_graph.data.GraphDynamicsConfig`.
        """
        super().__init__()
        components = resolve_model_components(
            encoder,
            decoder,
            latent_dim,
            time_step,
            dynamics_mode=dynamics_mode,
            koopman=koopman,
            koopman_init_mode=koopman_init_mode,
            koopman_init_scale=koopman_init_scale,
            koopman_parameterization=koopman_parameterization,
            koopman_max_spectral_radius=koopman_max_spectral_radius,
            koopman_auxiliary_hidden_dims=koopman_auxiliary_hidden_dims,
            koopman_sparsity=koopman_sparsity,
            koopman_adjacency=koopman_adjacency,  # type: ignore[arg-type]
            koopman_filter_degree=koopman_filter_degree,
            koopman_hypergraph_incidence_mode=koopman_hypergraph_incidence_mode,
            koopman_local_window=koopman_local_window,
            koopman_local_rank=koopman_local_rank,
            koopman_local_hidden_dims=koopman_local_hidden_dims,
            koopman_orbit_partition=koopman_orbit_partition,
            koopman_auto_orbits=koopman_auto_orbits,
            koopman_orbit_method=koopman_orbit_method,
            koopman_symmetry=koopman_symmetry,
            control_dim=control_dim,
            control_mode=control_mode,
            bilinear_rank=bilinear_rank,
            physics_lifting_fn=physics_lifting_fn,
            physics_preset=physics_preset,
            physics_dim=physics_dim,
            physics_position=physics_position,
            n_delays=n_delays,
            koopman_node_types=koopman_node_types,
            koopman_edge_types=koopman_edge_types,
            koopman_relation_tying=koopman_relation_tying,
            koopman_basis_size=koopman_basis_size,
            koopman_synthesize_reverse_relations=(koopman_synthesize_reverse_relations),
            koopman_latent_dims=koopman_latent_dims,
            koopman_num_modes=koopman_num_modes,
            koopman_parameter_dim=koopman_parameter_dim,
            koopman_weight_kind=koopman_weight_kind,
        )
        apply_resolved_components(self, components)
        if learn_topology is not None and learn_topology != "self_adaptive":
            msg = (
                "learn_topology must be None or 'self_adaptive', "
                f"got {learn_topology!r}"
            )
            raise ValueError(msg)
        if topology_embedding_dim < 1:
            msg = (
                f"topology_embedding_dim must be positive, got {topology_embedding_dim}"
            )
            raise ValueError(msg)
        if learn_topology is not None and uses_relgraph_modules(
            components.encoder, components.decoder
        ):
            msg = (
                "learn_topology is unsupported with RelGraphEncoder / "
                "RelGraphDecoder (koopman='hetero_graph')"
            )
            raise ValueError(msg)
        self.learn_topology = learn_topology
        self.topology_embedding_dim = topology_embedding_dim
        self.adaptive_topology: AdaptiveAdjacency | None
        if learn_topology == "self_adaptive":
            self.adaptive_topology = AdaptiveAdjacency(topology_embedding_dim)
        else:
            self.adaptive_topology = None
        if graph_dynamics is not None and not isinstance(
            graph_dynamics, GraphDynamicsConfig
        ):
            msg = (
                "graph_dynamics must be GraphDynamicsConfig or None, got "
                f"{type(graph_dynamics).__name__}"
            )
            raise TypeError(msg)
        if graph_dynamics is not None:
            if uses_relgraph_modules(components.encoder, components.decoder):
                msg = (
                    "graph_dynamics is unsupported with RelGraphEncoder / "
                    "RelGraphDecoder (koopman='hetero_graph')"
                )
                raise ValueError(msg)
            if uses_hypergraph_modules(components.encoder, components.decoder):
                msg = (
                    "graph_dynamics is unsupported with HypergraphEncoder / "
                    "HypergraphDecoder"
                )
                raise ValueError(msg)
            if (
                learn_topology == "self_adaptive"
                and graph_dynamics.topology_head != "none"
            ):
                msg = (
                    "learn_topology='self_adaptive' cannot be combined with "
                    "graph_dynamics.topology_head="
                    f"{graph_dynamics.topology_head!r}"
                )
                raise ValueError(msg)
        self.graph_dynamics = graph_dynamics
        self.predicted_topology: (
            PredictedTopologyHead | SparseCandidateTopologyHead | None
        )
        self.presence_head: PresenceHead | None
        if graph_dynamics is None:
            self.predicted_topology = None
            self.presence_head = None
        else:
            self.presence_head = PresenceHead(components.latent_dim)
            if graph_dynamics.topology_head == "none":
                self.predicted_topology = None
            elif graph_dynamics.topology_head == "sparse_candidate":
                self.predicted_topology = SparseCandidateTopologyHead(
                    components.latent_dim,
                    candidate_k=graph_dynamics.candidate_k,
                )
            else:
                self.predicted_topology = PredictedTopologyHead(components.latent_dim)
        # Saved in checkpoints. The presence masks themselves stay with the data.
        self._allow_node_churn = False
        self._has_presence_masks = False
        self._entity_ids: tuple[str | int, ...] | None = None
        self.identification_report: IdentificationReport | None = None

    @property
    def allow_node_churn(self) -> bool:
        """Whether the last training sequence allowed nodes to appear and disappear.

        The flag is stored in checkpoints. The presence masks themselves stay with the
        data.

        Returns
        -------
        bool
            ``True`` when the sequence had ``allow_node_churn=True``.
        """
        return self._allow_node_churn

    @property
    def has_presence_masks(self) -> bool:
        """Whether the last training sequence had presence masks.

        Returns
        -------
        bool
            ``True`` when presence masks were attached.
        """
        return self._has_presence_masks

    @property
    def entity_ids(self) -> tuple[str | int, ...] | None:
        """Names of the nodes in the last training sequence, if it had any.

        Returns
        -------
        tuple of str or int, or None
            One name per node, or ``None``. Always ``None`` for heterogeneous sequences.
        """
        return self._entity_ids

    def _stamp_node_churn_contract(self, sequence: SnapshotSequence) -> None:
        """Copy the node-presence flags of a sequence, for checkpoints.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
            First training sequence. Node names are copied from homogeneous sequences
            only.
        """
        self._allow_node_churn = bool(getattr(sequence, "allow_node_churn", False))
        self._has_presence_masks = bool(getattr(sequence, "has_presence_masks", False))
        if (
            isinstance(sequence, GraphSnapshotSequence)
            and sequence.entity_ids is not None
        ):
            self._entity_ids = tuple(sequence.entity_ids)
        else:
            self._entity_ids = None

    @property
    def uses_graph_koopman(self) -> bool:
        """Whether the operator couples neighbors on the graph.

        Returns
        -------
        bool
            ``True`` for a :class:`~koopman_graph.operators.GraphKoopmanOperator`
            (discrete ``koopman="graph"`` and ``"hodge"``).
        """
        return isinstance(self.koopman, GraphKoopmanOperator)

    @property
    def uses_hypergraph_koopman(self) -> bool:
        """Whether the operator couples nodes through hyperedges.

        Returns
        -------
        bool
            ``True`` for a :class:`~koopman_graph.operators.HypergraphKoopmanOperator`.
        """
        return isinstance(self.koopman, HypergraphKoopmanOperator)

    @property
    def uses_hetero_koopman(self) -> bool:
        """Whether the operator couples nodes through several edge types.

        Returns
        -------
        bool
            ``True`` for ``koopman="hetero_graph"``, in discrete or continuous time. Use
            :attr:`uses_continuous_hetero_koopman` to tell them apart.
        """
        return isinstance(
            self.koopman,
            (HeteroGraphKoopmanOperator, ContinuousHeteroGraphKoopmanOperator),
        )

    @property
    def uses_continuous_hetero_koopman(self) -> bool:
        """Whether the operator is a continuous generator with several edge types.

        Returns
        -------
        bool
            ``True`` for a
            :class:`~koopman_graph.operators.ContinuousHeteroGraphKoopmanOperator`.
        """
        return isinstance(self.koopman, ContinuousHeteroGraphKoopmanOperator)

    @property
    def uses_typed_hetero(self) -> bool:
        """Whether the model distinguishes several node types.

        Returns
        -------
        bool
            ``True`` when the encoder has its own input layer for each node type.
        """
        return bool(getattr(self.encoder, "is_typed", False))

    def _resolve_hetero_relation_inputs(
        self,
        x_or_data: Tensor | Data | HeteroData,
        edge_index: Tensor | None,
        edge_weight: Tensor | None,
    ) -> tuple[list[Tensor], list[Tensor | None], dict[str, int] | None]:
        """Read the edges of each relation from a snapshot or from tensors.

        Parameters
        ----------
        x_or_data : Tensor, Data, or HeteroData
            Snapshot, or stacked node features.
        edge_index : Tensor or None
            Edges per relation for tensor input. Ignored for ``HeteroData``.
        edge_weight : Tensor or None
            Optional weights per relation for tensor input.

        Returns
        -------
        tuple
            ``(edge_indices, edge_weights, num_nodes_dict)``. ``num_nodes_dict`` is
            ``None`` with a single node type.

        Raises
        ------
        TypeError
            If the encoder is not a :class:`~koopman_graph.nn.RelGraphEncoder`.
        """
        encoder = self.encoder
        if not isinstance(encoder, RelGraphEncoder):
            msg = "HeteroData input requires a RelGraphEncoder and RelGraphDecoder"
            raise TypeError(msg)
        if encoder.is_typed:
            _, edge_indices, edge_weights, num_nodes_dict = (
                resolve_typed_relation_inputs(
                    cast("HeteroData | Mapping[str, Tensor]", x_or_data),
                    edge_index,
                    edge_weight,
                    node_types=encoder.node_types,
                    edge_types=encoder.edge_types,
                    num_relations=encoder.num_relations,
                )
            )
            return edge_indices, edge_weights, num_nodes_dict
        _, edge_indices, edge_weights = resolve_multiplex_relation_inputs(
            x_or_data,
            edge_index,
            edge_weight,
            num_relations=encoder.num_relations,
        )
        return edge_indices, edge_weights, None

    def _decode_hetero(
        self,
        z: Tensor,
        edge_indices: Sequence[Tensor],
        edge_weights: Sequence[Tensor | None],
        num_nodes_dict: Mapping[str, int] | None,
    ) -> Tensor | dict[str, Tensor]:
        """Decode stacked latent states with the relational decoder.

        Parameters
        ----------
        z : Tensor
            Latent states ``(N, latent_dim)`` of all node types, stacked.
        edge_indices : sequence of Tensor
            Edges per relation, numbered over the stacked nodes.
        edge_weights : sequence of Tensor or None
            Optional weights per relation.
        num_nodes_dict : mapping of str to int or None
            Number of nodes per type. Needed with several node types.

        Returns
        -------
        Tensor or dict of str to Tensor
            Node features, per type with several node types.
        """
        decoder = self.decoder
        if isinstance(decoder, RelGraphDecoder) and decoder.is_typed:
            return decoder(
                z,
                edge_indices,
                edge_weights,
                num_nodes_dict=num_nodes_dict,
            )
        return decoder(z, edge_indices, edge_weights)

    @property
    def uses_continuous_graph_koopman(self) -> bool:
        """Whether the operator is a continuous generator that couples neighbors.

        Returns
        -------
        bool
            ``True`` for a
            :class:`~koopman_graph.operators.ContinuousGraphKoopmanOperator`.
        """
        return isinstance(self.koopman, ContinuousGraphKoopmanOperator)

    @property
    def learns_pairwise_topology(self) -> bool:
        """Whether the edges of the data are replaced by a learned graph.

        Returns
        -------
        bool
            ``True`` with ``learn_topology="self_adaptive"``.

        Notes
        -----
        Hyperedges are never replaced, so hypergraph models keep the edges of the
        data.
        """
        return self.adaptive_topology is not None

    def _uses_hypergraph_encode(self) -> bool:
        """Whether the encoder reads hyperedges.

        Returns
        -------
        bool
            ``True`` for :class:`~koopman_graph.nn.HypergraphEncoder`.
        """
        return isinstance(self.encoder, HypergraphEncoder)

    def _uses_relgraph_encode(self) -> bool:
        """Whether the encoder reads one edge set per relation.

        Returns
        -------
        bool
            ``True`` for :class:`~koopman_graph.nn.RelGraphEncoder`.
        """
        return isinstance(self.encoder, RelGraphEncoder)

    def materialize_learned_topology(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        *,
        num_nodes: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return the learned graph as edges and weights.

        The number of nodes is fixed by the first call.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot or node features, used to read the number of nodes and the device.
        edge_index, edge_weight : Tensor or None, optional
            Ignored, because the learned graph replaces them.
        num_nodes : int or None, optional
            Number of nodes. Read from ``x_or_data`` when omitted.

        Returns
        -------
        tuple of Tensor
            ``edge_index`` with shape ``(2, N²)`` and ``edge_weight`` with shape
            ``(N²,)``.

        Raises
        ------
        RuntimeError
            If the model does not learn its graph.
        ValueError
            If the number of nodes is unknown or differs from the first call.
        """
        del edge_index, edge_weight  # The learned graph replaces the given edges.
        if self.adaptive_topology is None:
            msg = "materialize_learned_topology requires learn_topology='self_adaptive'"
            raise RuntimeError(msg)
        if num_nodes is None:
            if isinstance(x_or_data, Data):
                num_nodes = (
                    int(x_or_data.num_nodes)
                    if x_or_data.num_nodes is not None
                    else int(x_or_data.x.size(0))
                )
                device = x_or_data.x.device
            elif isinstance(x_or_data, Tensor):
                num_nodes = int(x_or_data.shape[-2])
                device = x_or_data.device
            else:
                msg = "num_nodes is required when x_or_data has no node axis"
                raise ValueError(msg)
        elif isinstance(x_or_data, (Data, Tensor)):
            device = (
                x_or_data.x.device if isinstance(x_or_data, Data) else x_or_data.device
            )
        else:
            device = None
        self.adaptive_topology.set_num_nodes(num_nodes, device=device)
        return self.adaptive_topology.materialize()

    def resolve_pairwise_topology(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        *,
        num_nodes: int | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Return the edges the model uses, either learned or given.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot, or node features ``(..., num_nodes, channels)``.
        edge_index : Tensor or None
            Edges ``(2, E)`` for tensor input. Unused for ``Data`` input or a learned
            graph.
        edge_weight : Tensor or None
            Weights ``(E,)`` for tensor input, under the same rule.
        num_nodes : int or None
            Number of nodes of a learned graph. ``None`` reads it from the input.

        Returns
        -------
        tuple
            ``edge_index``, and ``edge_weight`` or ``None``. A learned graph has
            ``N**2`` edges.

        Notes
        -----
        Models with a hypergraph encoder always use the given edges.
        """
        if self.learns_pairwise_topology and not self._uses_hypergraph_encode():
            return self.materialize_learned_topology(
                x_or_data,
                edge_index,
                edge_weight,
                num_nodes=num_nodes,
            )
        return (
            resolve_edge_index(x_or_data, edge_index),
            resolve_edge_weight(x_or_data, edge_weight),
        )

    @property
    def is_continuous(self) -> bool:
        """Whether the model learns a continuous-time generator.

        Returns
        -------
        bool
            ``True`` when :attr:`dynamics_mode` is ``"continuous"``.
        """
        return self.dynamics_mode == "continuous"

    def resolve_delta_t(
        self,
        delta_t: float | Tensor | None = None,
    ) -> float | Tensor:
        """Return the time interval to integrate over.

        Parameters
        ----------
        delta_t : float, Tensor, or None, optional
            Interval. ``None`` means :attr:`time_step`.

        Returns
        -------
        float or Tensor
            The interval.
        """
        return resolve_delta_t(delta_t, default_delta_t=self.time_step)

    def _advance_latent(
        self,
        z: Tensor,
        *,
        control: Tensor | None = None,
        delta_t: float | Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
        latent_window: Tensor | None = None,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
        parameters: Tensor | None = None,
        phase_index: int | None = None,
    ) -> Tensor:
        """Advance latent states by one step of the Koopman operator.

        Parameters
        ----------
        z : Tensor
            Latent states ``(num_nodes, latent_dim)``.
        control : Tensor or None
            Control input of this step.
        delta_t : float, Tensor, or None
            Time interval for continuous models. ``None`` means :attr:`time_step`.
        edge_index : Tensor or None
            Edges ``(2, E)``, for operators that couple neighbors.
        edge_weight : Tensor or None
            Edge weights ``(E,)``.
        hyperedge_index : Tensor or None
            Hyperedge membership, for hypergraph operators.
        hyperedge_weight : Tensor or None
            Hyperedge weights.
        tail_index, head_index : Tensor or None
            Tails and heads of directed hyperedges.
        latent_window : Tensor or None
            Recent latent states for ``koopman="global_local"``.
        edge_indices : sequence of Tensor or None
            Edges per relation for ``koopman="hetero_graph"``.
        edge_weights : sequence of Tensor or None
            Optional weights per relation.
        num_nodes_dict : mapping of str to int or None
            Number of nodes per type, with several node types.
        parameters : Tensor or None, optional
            Operating condition :math:`\\mu` for ``koopman="parametric"``.
        phase_index : int or None, optional
            Mode to use with ``koopman="switched"``.

        Returns
        -------
        Tensor
            Latent states one step later.
        """
        return propagate_latent(
            self.koopman,
            z,
            control=control,
            delta_t=self.resolve_delta_t(delta_t),
            default_delta_t=self.time_step,
            edge_index=edge_index,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            latent_window=latent_window,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
            parameters=parameters,
            phase_index=phase_index,
        )

    def _on_model_device(self, *inputs: Any) -> tuple[Any, ...]:
        """Return the inputs on the device of the model.

        Parameters
        ----------
        *inputs : Any
            Tensors, graphs, sequences, containers of these, or ``None``.

        Returns
        -------
        tuple
            Copies in the same order. The originals are not changed.
        """
        device = resolve_device(self, None)
        return tuple(inputs_to_device(value, device) for value in inputs)

    def spectrum(
        self,
        *,
        delta_t: float | None = None,
        edge_index: Tensor | None = None,
        num_nodes: int | None = None,
        edge_weight: Tensor | None = None,
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
    ) -> KoopmanSpectrum:
        """Return eigenvalues, growth rates, and frequencies of the learned operator.

        For ``koopman="graph"`` and the other network operators this is the spectrum of
        the whole network, so it depends on the graph. Pass its edges and its number of
        nodes; the graph does not have to be one the model was trained on. For
        ``"pernode"`` it is the spectrum of the one shared matrix, and no graph is
        needed.

        Parameters
        ----------
        delta_t : float or None, optional
            For continuous models. ``None`` returns the eigenvalues of the generator,
            and a number returns those of the map over that interval.
        edge_index : Tensor or None, optional
            Edges ``(2, E)``. Required for ``koopman="graph"`` and ``"hodge"``.
        num_nodes : int or None, optional
            Number of nodes ``N``. Required for every network operator.
        edge_weight : Tensor or None, optional
            Edge weights ``(E,)``.
        hyperedge_index : Tensor or None, optional
            Hyperedge membership. Required for ``koopman="hypergraph"``.
        hyperedge_weight : Tensor or None, optional
            Hyperedge weights.
        edge_indices : sequence of Tensor or None, optional
            Edges per relation. Required for ``koopman="hetero_graph"``.
        edge_weights : sequence of Tensor or None, optional
            Weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes per type, with several node types.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues and eigenvectors with ``magnitudes``, ``growth_rates`` (negative
            means decay), and ``frequencies`` in cycles per unit time. The
            slowest-decaying mode comes first. A network operator has ``N * latent_dim``
            modes; with ``koopman_sparsity="distributed"`` only those of largest
            magnitude are returned. In continuous time these are usually the fastest, so
            a growing mode can be missing. When the step depends on the state, this is
            the spectrum of the first matrix for ``"switched"``, of the average matrix
            for ``"mixture"`` and ``"parametric"``, and of the fixed matrix for
            ``"global_local"``. A model with ``learn_topology`` uses its learned graph
            instead of the edges given here.

        Raises
        ------
        ValueError
            If the operator needs a graph and none was given, or if the parameterization
            is ``"auxiliary_spectral"``, whose eigenvalues depend on the state.
        RuntimeError
            If the model learns its edges but has no module that holds them.

        Warns
        -----
        UnidentifiedSpectrumWarning
            If the last ``fit`` trained on one-step prediction only, which does not
            determine the eigenvalues.
        """
        warn_if_spectrum_unidentified(self)
        if (
            self.learns_pairwise_topology
            and not self.uses_hypergraph_koopman
            and (self.uses_graph_koopman or self.uses_continuous_graph_koopman)
        ):
            if num_nodes is None:
                msg = (
                    "num_nodes is required for spectrum when "
                    "learn_topology='self_adaptive' (materialize learned Â)"
                )
                raise ValueError(msg)
            if self.adaptive_topology is None:
                msg = "adaptive_topology module missing"
                raise RuntimeError(msg)
            self.adaptive_topology.set_num_nodes(num_nodes)
            edge_index, edge_weight = self.adaptive_topology.materialize()
        edge_index, edge_weight, hyperedge_index, hyperedge_weight = (
            self._on_model_device(
                edge_index, edge_weight, hyperedge_index, hyperedge_weight
            )
        )
        edge_indices, edge_weights = self._on_model_device(edge_indices, edge_weights)
        return compute_model_spectrum(
            self.koopman,
            uses_graph_koopman=self.uses_graph_koopman,
            uses_hypergraph_koopman=self.uses_hypergraph_koopman,
            uses_continuous_graph_koopman=self.uses_continuous_graph_koopman,
            uses_hetero_koopman=self.uses_hetero_koopman,
            uses_continuous_hetero_koopman=self.uses_continuous_hetero_koopman,
            is_continuous=self.is_continuous,
            time_step=self.time_step,
            delta_t=delta_t,
            edge_index=edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
        )

    def encode(
        self,
        x_or_data: Tensor | Data | HeteroData,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        *,
        resolve_learned_topology: bool = True,
    ) -> Tensor:
        """Map node features to latent coordinates.

        With physics observables, the result is ``[physics, learned]`` along the last
        axis. For a model with delays, :meth:`encode_at` builds the window of past
        snapshots from a sequence.

        Parameters
        ----------
        x_or_data : Tensor, Data, or HeteroData
            Snapshot or node features ``(num_nodes, F)``. With ``n_delays > 1``, a
            window ``(n_delays, num_nodes, F)`` or stacked features ``(num_nodes,
            n_delays * F)``.
        edge_index : Tensor or None, optional
            Edges. Required for tensor input. A relational encoder takes one edge set
            per relation.
        edge_weight : Tensor or None, optional
            Edge weights for tensor input.
        resolve_learned_topology : bool, optional
            Compute the learned graph here, if the model has one. Pass ``False`` when
            ``edge_index`` already holds it. Default is ``True``.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``, on the device of the model.
        """
        x_or_data, edge_index, edge_weight = self._on_model_device(
            x_or_data, edge_index, edge_weight
        )
        if isinstance(x_or_data, HeteroData) or self._uses_relgraph_encode():
            return encode_features(
                self.encoder,
                x_or_data,
                edge_index,
                edge_weight,
                physics_lifting_fn=self.physics_lifting_fn,
                physics_dim=self.physics_dim,
                physics_position=self.physics_position,
                prefer_explicit_topology=False,
            )
        replace = self.learns_pairwise_topology and not self._uses_hypergraph_encode()
        if replace and resolve_learned_topology:
            edge_index, edge_weight = self.materialize_learned_topology(
                x_or_data, edge_index, edge_weight
            )
        elif self.adaptive_topology is not None and not replace:
            # Fixes N for hypergraph models. Their hyperedges are not replaced.
            self.materialize_learned_topology(x_or_data, edge_index, edge_weight)
        return encode_features(
            self.encoder,
            x_or_data,
            edge_index,
            edge_weight,
            physics_lifting_fn=self.physics_lifting_fn,
            physics_dim=self.physics_dim,
            physics_position=self.physics_position,
            prefer_explicit_topology=replace,
        )

    def encode_rollout_origin(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        history: Sequence[Data] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Encode the state from which a forecast starts.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot or node features at the start.
        edge_index : Tensor or None, optional
            Edges, for tensor input.
        edge_weight : Tensor or None, optional
            Edge weights, for tensor input.
        history : sequence of Data or None, optional
            Earlier snapshots, oldest first, for models with delays. Missing ones are
            replaced by zeros.

        Returns
        -------
        tuple
            Latent coordinates, ``edge_index``, and ``edge_weight`` or ``None``, on the
            device of the model.
        """
        x_or_data, edge_index, edge_weight, history = self._on_model_device(
            x_or_data, edge_index, edge_weight, history
        )
        if self.learns_pairwise_topology and not self._uses_hypergraph_encode():
            # Compute the learned graph once and reuse it for encoding.
            if edge_index is None or edge_weight is None:
                edge_resolved, weight_resolved = self.materialize_learned_topology(
                    x_or_data, edge_index, edge_weight
                )
            else:
                edge_resolved, weight_resolved = edge_index, edge_weight
            if self.n_delays > 1 and isinstance(x_or_data, Data):
                past = list(history) if history is not None else []
                x_window, _, _, _ = history_from_snapshots(
                    [*past, x_or_data],
                    self.n_delays,
                    pad=True,
                )
                z = self.encode(
                    x_window,
                    edge_resolved,
                    weight_resolved,
                    resolve_learned_topology=False,
                )
            else:
                z = self.encode(
                    x_or_data,
                    edge_resolved,
                    weight_resolved,
                    resolve_learned_topology=False,
                )
            return z, edge_resolved, weight_resolved

        return encode_rollout_origin_helper(
            self.encode,
            n_delays=self.n_delays,
            x_or_data=x_or_data,
            edge_index=edge_index,
            edge_weight=edge_weight,
            history=history,
        )

    def encode_at(
        self,
        sequence: SnapshotSequence,
        index: int,
        *,
        pad: bool = True,
        zero_unobserved: bool = True,
    ) -> Tensor:
        """Encode one snapshot of a sequence, together with the history it needs.

        With ``n_delays > 1`` the encoder sees the observed snapshots that end at
        ``index``.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
            Source trajectory.
        index : int
            Position of the snapshot, the last of the window.
        pad : bool, optional
            Use zeros for history before the start of the sequence. Default is ``True``.
        zero_unobserved : bool, optional
            Set features that the observation masks mark as missing to zero. Default is
            ``True``.

        Returns
        -------
        Tensor
            Latent coordinates ``(num_nodes, latent_dim)``.

        Raises
        ------
        ValueError
            If a heterogeneous sequence is used with ``n_delays > 1``.
        """
        if isinstance(sequence, HeteroGraphSnapshotSequence):
            if self.n_delays != 1:
                msg = (
                    "HeteroGraphSnapshotSequence encode_at requires n_delays=1 "
                    f"(got n_delays={self.n_delays})"
                )
                raise ValueError(msg)
            snapshot = sequence[index]
            if zero_unobserved and sequence.has_observation_masks:
                snapshot = mask_hetero_snapshot_features(
                    snapshot,
                    sequence.observation_mask_at(index),
                )
            return self.encode(snapshot)
        return encode_at_index(
            self.encoder,
            self.encode,
            sequence,
            index,
            n_delays=self.n_delays,
            pad=pad,
            zero_unobserved=zero_unobserved,
            physics_lifting_fn=self.physics_lifting_fn,
            physics_dim=self.physics_dim,
            physics_position=self.physics_position,
        )

    @property
    def uses_physics_observables(self) -> bool:
        """Whether known physics observables are part of the latent state.

        Returns
        -------
        bool
            ``True`` when a physics lifting function is set.
        """
        return self.physics_lifting_fn is not None

    def enable_online_adaptation(
        self,
        *,
        forgetting_factor: float = 0.99,
        regularization: float = 1e3,
    ) -> RecursiveKoopmanAdapter:
        """Prepare the model for online updates of its operator.

        The encoder and decoder are frozen. Each later :meth:`adapt_step` updates the
        operator by recursive least squares.

        Parameters
        ----------
        forgetting_factor : float, optional
            Weight of the past per snapshot, in ``(0, 1]``. Smaller values adapt faster
            and are noisier. Default is ``0.99``.
        regularization : float, optional
            Initial scale of the covariance matrix. Larger values let the first updates
            move the operator further. Default is ``1e3``.

        Returns
        -------
        RecursiveKoopmanAdapter
            The adapter, also kept on the model.

        Raises
        ------
        ValueError
            If ``koopman_parameterization`` is not ``"dense"``.
        TypeError
            If the operator is not a ``"pernode"`` operator.
        """
        adapter = enable_online_adaptation_helper(
            encoder=self.encoder,
            decoder=self.decoder,
            koopman=self.koopman,
            is_continuous=self.is_continuous,
            forgetting_factor=forgetting_factor,
            regularization=regularization,
            time_step=float(self.time_step),
        )
        self._adaptation_adapter = adapter
        return adapter

    @property
    def online_adaptation_enabled(self) -> bool:
        """Whether :meth:`adapt_step` can be used.

        Returns
        -------
        bool
            ``True`` between :meth:`enable_online_adaptation` and
            :meth:`disable_online_adaptation`.
        """
        return getattr(self, "_adaptation_adapter", None) is not None

    def adapt_step(
        self,
        snapshot_t: Data,
        snapshot_tp1: Data,
        *,
        control: Tensor | None = None,
        delta_t: float | Tensor | None = None,
    ) -> AdaptationStepResult:
        """Update the operator from one observed transition.

        Parameters
        ----------
        snapshot_t : Data
            Snapshot before the step.
        snapshot_tp1 : Data
            Snapshot after the step.
        control : Tensor or None, optional
            Control input during the step. Required for controlled models.
        delta_t : float, Tensor, or None, optional
            Time between the snapshots, for continuous models. Defaults to
            :attr:`time_step`.

        Returns
        -------
        AdaptationStepResult
            Diagnostics of the update.

        Raises
        ------
        RuntimeError
            If :meth:`enable_online_adaptation` has not been called.
        ValueError
            If ``delta_t`` is not positive in continuous time.

        Notes
        -----
        In continuous time, the update fits the step map and takes a matrix logarithm to
        recover the generator. That is ambiguous when a mode turns by more than half a
        cycle within ``delta_t``. For uniformly sampled data, a discrete model avoids
        the problem. See :class:`~koopman_graph.adaptation.RecursiveKoopmanAdapter`.
        """
        adapter = getattr(self, "_adaptation_adapter", None)
        if adapter is None:
            msg = "call enable_online_adaptation() before adapt_step()"
            raise RuntimeError(msg)
        with evaluation_mode(self):
            return run_adapt_step(
                adapter,
                encode=self.encode,
                koopman=self.koopman,
                is_continuous=self.is_continuous,
                time_step=self.time_step,
                snapshot_t=snapshot_t,
                snapshot_tp1=snapshot_tp1,
                control=control,
                delta_t=delta_t,
            )

    def disable_online_adaptation(self, *, unfreeze: bool = True) -> None:
        """Stop online updates and make the encoder and decoder trainable again.

        Parameters
        ----------
        unfreeze : bool, optional
            Whether to unfreeze the encoder and decoder. Default is ``True``.
        """
        self._adaptation_adapter = None
        disable_online_adaptation_helper(
            encoder=self.encoder,
            decoder=self.decoder,
            unfreeze=unfreeze,
        )

    def save(
        self,
        path: str | Path,
        *,
        format: Literal["safetensors_v1", "legacy_pt"] = "safetensors_v1",
    ) -> None:
        """Save the weights and the configuration of the model.

        Parameters
        ----------
        path : str or Path
            A directory to create, or a single archive if the name ends in ``.kgckpt``
            or ``.zip``. For ``format="legacy_pt"``, a ``.pt`` file. Missing parent
            directories are created.
        format : {"safetensors_v1", "legacy_pt"}, optional
            The default stores the weights with safetensors, which cannot run code when
            loaded. ``"legacy_pt"`` writes a pickle file.
        """
        import importlib

        serialization = importlib.import_module("koopman_graph.serialization")
        serialization.save_checkpoint(self, path, format=format)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device | None = None,
        physics_lifting_fn: PhysicsLiftingFn | None = None,
    ) -> GraphKoopmanModel:
        """Load a model written by :meth:`save`.

        The format is detected from the path. A ``.pt`` file is a pickle, which can run
        code when loaded, so open only files you trust.

        Parameters
        ----------
        path : str or Path
            Checkpoint directory or file.
        map_location : str, torch.device, or None, optional
            Device on which to place the weights, for example ``"cpu"``.
        physics_lifting_fn : callable or None, optional
            Lifting function to attach. Required when the model was trained with a
            custom one, because functions are not saved.

        Returns
        -------
        GraphKoopmanModel
            The model in evaluation mode.
        """
        import importlib

        serialization = importlib.import_module("koopman_graph.serialization")
        return serialization.load_checkpoint(
            path,
            map_location=map_location,
            physics_lifting_fn=physics_lifting_fn,
        )

    def forward(
        self,
        x_or_data: Tensor | Data | HeteroData,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        control: Tensor | None = None,
        delta_t: float | Tensor | None = None,
        parameters: Tensor | None = None,
        phase_index: int | None = None,
    ) -> Tensor | dict[str, Tensor]:
        """Predict the next snapshot: encode, one linear step, decode.

        Keeps gradients. Use :meth:`predict` for forecasts.

        Parameters
        ----------
        x_or_data : Tensor, Data, or HeteroData
            Current snapshot, or node features ``(num_nodes, in_channels)``.
        edge_index : Tensor or None, optional
            Edges ``(2, E)``. Required for tensor input and ignored otherwise. A
            relational encoder takes one edge set per relation.
        edge_weight : Tensor or None, optional
            Edge weights ``(E,)`` for tensor input.
        control : Tensor or None, optional
            Control input of this step. Required when :attr:`control_dim` is positive.
        delta_t : float, Tensor, or None, optional
            Time interval for continuous models. Defaults to :attr:`time_step`.
        parameters : Tensor or None, optional
            Operating condition :math:`\\mu` with shape ``(d_mu,)`` for
            ``koopman="parametric"``.
        phase_index : int or None, optional
            Mode to use in this step with ``koopman="switched"``.

        Returns
        -------
        Tensor or dict of str to Tensor
            Predicted node features ``(num_nodes, out_channels)``, per node type if
            there are several.

        Raises
        ------
        TypeError
            If the input is ``HeteroData`` and the encoder is not a
            :class:`~koopman_graph.nn.RelGraphEncoder`.
        ValueError
            If the decoder needs hyperedges and the snapshot has none.
        """
        if self.uses_hetero_koopman or isinstance(x_or_data, HeteroData):
            if not isinstance(self.encoder, RelGraphEncoder):
                msg = "HeteroData input requires a RelGraphEncoder and RelGraphDecoder"
                raise TypeError(msg)
            edge_indices, edge_weights, num_nodes_dict = (
                self._resolve_hetero_relation_inputs(x_or_data, edge_index, edge_weight)
            )
            z = self.encode(
                x_or_data,
                edge_index,
                edge_weight,
                resolve_learned_topology=False,
            )
            z_next = self._advance_latent(
                z,
                control=control,
                delta_t=delta_t,
                edge_indices=edge_indices,
                edge_weights=edge_weights,
                num_nodes_dict=num_nodes_dict,
                parameters=parameters,
                phase_index=phase_index,
            )
            return self._decode_hetero(
                z_next, edge_indices, edge_weights, num_nodes_dict
            )

        edge_index, edge_weight = self.resolve_pairwise_topology(
            x_or_data, edge_index, edge_weight
        )
        if isinstance(x_or_data, Data):
            hyperedge_index = snapshot_hyperedge_index(x_or_data)
            hyperedge_weight = snapshot_hyperedge_weight(x_or_data)
            tail_index = snapshot_tail_index(x_or_data)
            head_index = snapshot_head_index(x_or_data)
        else:
            hyperedge_index = None
            hyperedge_weight = None
            tail_index = None
            head_index = None
        z = self.encode(
            x_or_data,
            edge_index,
            edge_weight,
            resolve_learned_topology=False,
        )
        z_next = self._advance_latent(
            z,
            control=control,
            delta_t=delta_t,
            edge_index=edge_index,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            parameters=parameters,
            phase_index=phase_index,
        )
        if isinstance(self.decoder, HypergraphDecoder):
            if hyperedge_index is None:
                msg = "HypergraphDecoder requires hyperedge_index on Data input"
                raise ValueError(msg)
            return self.decoder(z_next, hyperedge_index, hyperedge_weight)
        return self.decoder(z_next, edge_index, edge_weight)

    def _rollout_hetero(
        self,
        x_or_data: Tensor | HeteroData,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[HeteroData] | None = None,
        step_deltas: Sequence[float] | Sequence[Tensor] | None = None,
    ) -> list[tuple[Tensor | dict[str, Tensor], list[Tensor], list[Tensor | None]]]:
        """Forecast on a graph with several edge types.

        Parameters
        ----------
        x_or_data : Tensor or HeteroData
            Snapshot or stacked features at the start.
        steps : int
            Number of steps, at least 1.
        edge_index : Tensor or None, optional
            Edges per relation, for tensor input.
        edge_weight : Tensor or None, optional
            Weights per relation, for tensor input.
        controls : sequence of Tensor or None, optional
            One control input per step, for controlled models.
        future_topologies : sequence of HeteroData or None, optional
            Known future edges, one entry per step. The last entry is held.
        step_deltas : sequence of float or Tensor or None, optional
            Time interval of each step.

        Returns
        -------
        list of tuple
            For each step: decoded features, edges per relation, and weights per
            relation.

        Raises
        ------
        ValueError
            If ``steps``, ``controls``, or ``step_deltas`` are invalid.
        TypeError
            If the encoder or decoder is not relational.
        """
        from koopman_graph.model.validation import validate_controls

        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if not isinstance(self.encoder, RelGraphEncoder):
            msg = "HeteroData forecasts require a RelGraphEncoder"
            raise TypeError(msg)
        if not isinstance(self.decoder, RelGraphDecoder):
            msg = "HeteroData forecasts require a RelGraphDecoder"
            raise TypeError(msg)
        validate_controls(control_dim=self.control_dim, controls=controls, steps=steps)
        if step_deltas is not None and len(step_deltas) != steps:
            msg = f"expected {steps} step_deltas for rollout, got {len(step_deltas)}"
            raise ValueError(msg)

        z = self.encode(x_or_data, edge_index, edge_weight)
        edge_indices, edge_weights, num_nodes_dict = (
            self._resolve_hetero_relation_inputs(x_or_data, edge_index, edge_weight)
        )
        control_at = None if controls is None else (lambda step: controls[step])
        delta_t_at = None if step_deltas is None else (lambda step: step_deltas[step])

        def decode(
            latent: Tensor,
            banks: Sequence[Tensor],
            weights: Sequence[Tensor | None],
        ) -> Tensor | dict[str, Tensor]:
            """Decode the latent states of one step.

            Parameters
            ----------
            latent : Tensor
                Latent states of all node types, stacked.
            banks : sequence of Tensor
                Edges per relation.
            weights : sequence of Tensor or None
                Optional weights per relation.

            Returns
            -------
            Tensor or dict of str to Tensor
                Node features of this step.
            """
            return self._decode_hetero(latent, banks, weights, num_nodes_dict)

        return autoregressive_hetero_latent_rollout(
            self.koopman,
            decode,
            z,
            steps=steps,
            topology_at=hold_last_relation_topology_at(
                edge_indices,
                edge_weights,
                future_topologies,
                num_relations=self.encoder.num_relations,
                node_types=self.encoder.node_types,
                edge_types=self.encoder.edge_types,
            ),
            control_at=control_at,
            delta_t_at=delta_t_at,
            default_delta_t=self.time_step,
            num_nodes_dict=num_nodes_dict,
        )

    def _rollout(
        self,
        x_or_data: Tensor | Data | HeteroData,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | Sequence[HeteroData] | None = None,
        future_presence: Tensor | Sequence[Tensor] | None = None,
        step_deltas: Sequence[float] | Sequence[Tensor] | None = None,
        history: Sequence[Data] | None = None,
        topology_policy: TopologyPolicy | str = "auto",
        parameters: Sequence[Tensor] | None = None,
    ) -> list[tuple[Tensor, Tensor, Tensor | None]]:
        """Encode once, then repeat the linear step and decode after each one.

        Forecasts are never fed back into the encoder.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot or node features at the start.
        steps : int
            Number of steps, at least 1.
        edge_index : Tensor or None, optional
            Edges ``(2, E)``, for tensor input.
        edge_weight : Tensor or None, optional
            Edge weights ``(E,)``, for tensor input.
        controls : sequence of Tensor or None, optional
            One control input per step, for controlled models.
        parameters : sequence of Tensor or None, optional
            One operating condition ``(d_mu,)`` per step, for ``koopman="parametric"``.
        future_topologies : sequence of Data or None, optional
            Known future edges, one entry per step. The last entry is held.
        future_presence : Tensor, sequence of Tensor, or None, optional
            Which nodes are present at each step. Absent nodes keep their last state.
        step_deltas : sequence of float or Tensor or None, optional
            Time interval of each step. Defaults to :attr:`time_step`.
        history : sequence of Data or None, optional
            Earlier snapshots, oldest first, for models with delays. Missing ones are
            replaced by zeros.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            Source of future edges; see :meth:`predict`.

        Returns
        -------
        list of tuple
            For each step: decoded features, ``edge_index``, and ``edge_weight`` or
            ``None``.

        Raises
        ------
        ValueError
            If ``steps < 1``, if controls are missing or do not match ``steps``, or if
            the decoder needs hyperedges and the snapshot has none.
        TypeError
            If the model or the snapshot uses ``HeteroData``.
        """
        if self.uses_hetero_koopman or isinstance(x_or_data, HeteroData):
            msg = (
                "Use predict() for multiplex HeteroData rollouts; "
                "_rollout is homogeneous-only"
            )
            raise TypeError(msg)
        decoder_fn: Any = self.decoder
        if isinstance(self.decoder, HypergraphDecoder):
            if isinstance(x_or_data, Data):
                hyperedge_index = snapshot_hyperedge_index(x_or_data)
                hyperedge_weight = snapshot_hyperedge_weight(x_or_data)
            else:
                resolved_index = resolve_edge_index(x_or_data, edge_index)
                hyperedge_index = resolved_index
                hyperedge_weight = resolve_edge_weight(x_or_data, edge_weight)
            if hyperedge_index is None:
                msg = (
                    "HypergraphDecoder rollout requires hyperedge_index on "
                    "the origin graph"
                )
                raise ValueError(msg)
            decoder_fn = bind_hypergraph_decoder(
                self.decoder,
                hyperedge_index,
                hyperedge_weight,
            )
        # A learned graph does not change over time, so known future edges are ignored.
        rollout_futures = (
            None
            if self.learns_pairwise_topology and not self._uses_hypergraph_encode()
            else future_topologies
        )
        if self.learns_pairwise_topology and not self._uses_hypergraph_encode():
            edge_index, edge_weight = self.materialize_learned_topology(
                x_or_data, edge_index, edge_weight
            )
        return latent_decode_rollout(
            self.koopman,
            decoder_fn,
            self.encode_rollout_origin,
            x_or_data=x_or_data,
            steps=steps,
            control_dim=self.control_dim,
            default_delta_t=self.time_step,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=rollout_futures,
            future_presence=future_presence,
            step_deltas=step_deltas,
            history=history,
            topology_policy=topology_policy,
            topology_model=self,
            parameters=parameters,
        )

    def predict(
        self,
        initial_graph: Tensor | Data | HeteroData,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | Sequence[HeteroData] | None = None,
        future_presence: Tensor | Sequence[Tensor] | None = None,
        history: Sequence[Data] | None = None,
        *,
        topology_policy: TopologyPolicy | str = "auto",
        parameters: Sequence[Tensor] | None = None,
        sample: bool = False,
    ) -> list[Data] | list[HeteroData]:
        """Forecast ``steps`` snapshots from one observed snapshot.

        The starting snapshot is encoded once. The linear step is then repeated, and the
        result is decoded after each repetition. The model runs in evaluation mode
        without gradients.

        ``topology_policy`` and ``future_topologies`` set the edges of future steps. By
        default the edges of ``initial_graph`` are kept.

        Parameters
        ----------
        initial_graph : Tensor, Data, or HeteroData
            Last observed snapshot, or its node features ``(num_nodes, in_channels)``.
            The graph may differ from the training graphs, also in size.
        steps : int
            Number of snapshots to forecast, at least 1.
        edge_index : Tensor or None, optional
            Edges ``(2, E)``. Required for tensor input and ignored otherwise.
        edge_weight : Tensor or None, optional
            Edge weights ``(E,)``, for tensor input.
        controls : sequence of Tensor or None, optional
            One control input per step. Required when :attr:`control_dim` is positive.
        future_topologies : sequence of Data or HeteroData or None, optional
            Known future edges, one graph per step. Node features in them are ignored.
            If there are fewer than ``steps``, the last one is kept.
        future_presence : Tensor, sequence of Tensor, or None, optional
            Which nodes are present at each step, with shape ``(steps, num_nodes)``. An
            absent node keeps its last state until it returns. Not available for
            ``HeteroData``.
        history : sequence of Data or None, optional
            Snapshots before ``initial_graph``, oldest first, for models with ``n_delays
            > 1``. Missing ones are replaced by zeros, so pass ``n_delays - 1`` of them.
            Not available for ``HeteroData``.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            Source of future edges when ``future_topologies`` is not given.
            ``"recursive"`` uses the edges predicted by a model with ``graph_dynamics``.
            ``"hold_last"`` keeps the last known edges. ``"auto"`` (default) uses
            predicted edges if the model was built with ``recursive_training=True``, and
            otherwise keeps the last ones.
        parameters : sequence of Tensor or None, optional
            One operating condition ``(d_mu,)`` per step, for ``koopman="parametric"``.
        sample : bool, optional
            For ``dynamics_mode="stochastic"``. ``False`` (default) follows the mean of
            the latent state, so forecasts are repeatable. ``True`` draws one random
            path.

        Returns
        -------
        list of Data or list of HeteroData
            The forecasts, one graph per step. ``x`` holds the predicted node features,
            and the edges are those used in that step.

        Raises
        ------
        ValueError
            If ``steps < 1``, if controls are missing or do not match ``steps``, or if
            an option is not available for ``HeteroData``.
        TypeError
            If the model needs a ``HeteroData`` snapshot and ``initial_graph`` is
            something else.
        """
        (
            initial_graph,
            edge_index,
            edge_weight,
            controls,
            future_topologies,
            future_presence,
            history,
            parameters,
        ) = self._on_model_device(
            initial_graph,
            edge_index,
            edge_weight,
            controls,
            future_topologies,
            future_presence,
            history,
            parameters,
        )
        if self.uses_hetero_koopman or isinstance(initial_graph, HeteroData):
            if topology_policy == "recursive":
                msg = (
                    "topology_policy='recursive' is unsupported for HeteroData predict"
                )
                raise ValueError(msg)
            if history is not None:
                msg = "history / delay embedding is unsupported for HeteroData predict"
                raise ValueError(msg)
            if future_presence is not None:
                msg = "future_presence is unsupported for HeteroData predict"
                raise ValueError(msg)
            if not isinstance(initial_graph, HeteroData):
                msg = (
                    "koopman='hetero_graph' predict requires a HeteroData snapshot; "
                    "for tensors with one edge_index per relation use forward"
                )
                raise TypeError(msg)
            was_training = self.training
            self.eval()
            try:
                with torch.no_grad(), rollout_noise_context(self, sample=sample):
                    rollout = self._rollout_hetero(
                        initial_graph,
                        steps,
                        edge_index=edge_index,
                        edge_weight=edge_weight,
                        controls=controls,
                        future_topologies=future_topologies,  # type: ignore[arg-type]
                    )
            finally:
                self.train(was_training)
            encoder = self.encoder
            typed_node_types = (
                encoder.node_types
                if isinstance(encoder, RelGraphEncoder) and encoder.is_typed
                else None
            )
            typed_edge_types = (
                encoder.edge_types
                if isinstance(encoder, RelGraphEncoder) and encoder.is_typed
                else None
            )
            return pack_hetero_rollout_snapshots(
                rollout,
                template=initial_graph,
                node_types=typed_node_types,
                edge_types=typed_edge_types,
            )

        return predict_snapshots(
            self,
            self._rollout,
            initial_graph,
            steps,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,  # type: ignore[arg-type]
            future_presence=future_presence,
            history=history,
            topology_policy=topology_policy,
            parameters=parameters,
            sample=sample,
        )

    def predict_at(
        self,
        initial_graph: Tensor | Data | HeteroData,
        *,
        query_times: Sequence[float] | Sequence[Tensor] | None = None,
        step_deltas: Sequence[float] | Sequence[Tensor] | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | Sequence[HeteroData] | None = None,
        future_presence: Tensor | Sequence[Tensor] | None = None,
        topology_policy: TopologyPolicy | str = "auto",
    ) -> list[Data] | list[HeteroData]:
        """Forecast at chosen times instead of at multiples of :attr:`time_step`.

        Give either ``query_times`` or ``step_deltas``. Arbitrary times need
        ``dynamics_mode="continuous"``. A discrete model accepts only intervals equal to
        :attr:`time_step`.

        Parameters
        ----------
        initial_graph : Tensor, Data, or HeteroData
            Last observed snapshot, at time 0.
        query_times : sequence of float or Tensor or None, optional
            Times after the initial snapshot, positive and strictly increasing.
        step_deltas : sequence of float or Tensor or None, optional
            Positive intervals between successive forecasts.
        edge_index, edge_weight, controls, future_topologies, future_presence
            As in :meth:`predict`, with one entry per requested time.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As in :meth:`predict`.

        Returns
        -------
        list of Data or list of HeteroData
            One forecast per requested time.

        Raises
        ------
        ValueError
            If both or neither of ``query_times`` and ``step_deltas`` are given, if
            times are not increasing, if a discrete model gets another interval than
            :attr:`time_step`, or if an option is not available for ``HeteroData``.
        TypeError
            If the model needs a ``HeteroData`` snapshot and ``initial_graph`` is
            something else.

        Notes
        -----
        There is no ``history`` argument. A model with ``n_delays > 1`` sees zeros for
        earlier snapshots.
        """
        (
            initial_graph,
            edge_index,
            edge_weight,
            controls,
            future_topologies,
            future_presence,
        ) = self._on_model_device(
            initial_graph,
            edge_index,
            edge_weight,
            controls,
            future_topologies,
            future_presence,
        )
        if self.uses_hetero_koopman or isinstance(initial_graph, HeteroData):
            if topology_policy == "recursive":
                msg = (
                    "topology_policy='recursive' is unsupported for HeteroData "
                    "predict_at"
                )
                raise ValueError(msg)
            if future_presence is not None:
                msg = "future_presence is unsupported for HeteroData predict_at"
                raise ValueError(msg)
            if not isinstance(initial_graph, HeteroData):
                msg = (
                    "koopman='hetero_graph' predict_at requires a HeteroData "
                    "snapshot; for tensors with one edge_index per relation use forward"
                )
                raise TypeError(msg)
            increments = resolve_time_increments(
                query_times=query_times,
                step_deltas=step_deltas,
            )
            if not self.is_continuous:
                validate_uniform_discrete_increments(
                    time_step=self.time_step,
                    increments=increments,
                )
            was_training = self.training
            self.eval()
            try:
                with torch.no_grad(), rollout_noise_context(self, sample=False):
                    rollout = self._rollout_hetero(
                        initial_graph,
                        len(increments),
                        edge_index=edge_index,
                        edge_weight=edge_weight,
                        controls=controls,
                        future_topologies=future_topologies,  # type: ignore[arg-type]
                        step_deltas=increments,
                    )
            finally:
                self.train(was_training)
            encoder = self.encoder
            typed_node_types = (
                encoder.node_types
                if isinstance(encoder, RelGraphEncoder) and encoder.is_typed
                else None
            )
            typed_edge_types = (
                encoder.edge_types
                if isinstance(encoder, RelGraphEncoder) and encoder.is_typed
                else None
            )
            return pack_hetero_rollout_snapshots(
                rollout,
                template=initial_graph,
                node_types=typed_node_types,
                edge_types=typed_edge_types,
            )

        return predict_at_snapshots(
            self,
            self._rollout,
            initial_graph,
            is_continuous=self.is_continuous,
            time_step=self.time_step,
            query_times=query_times,
            step_deltas=step_deltas,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,  # type: ignore[arg-type]
            future_presence=future_presence,
            topology_policy=topology_policy,
        )

    def evaluate(
        self,
        sequence: SnapshotSequence | Sequence[Data] | Sequence[HeteroData],
        *,
        horizons: Sequence[int] = (3, 6, 12),
        start_indices: Sequence[int] | None = None,
        include_resdmd: bool = False,
        include_invariance: bool = False,
        topology_policy: TopologyPolicy | str = "auto",
        **options: Any,
    ) -> EvaluationResult:
        """Score forecasts from many starting points against the data.

        The model forecasts from every possible starting snapshot. The errors at each
        horizon are averaged over the starting points and reported next to the error of
        repeating the last observed value. Calls
        :func:`~koopman_graph.metrics.evaluate_forecast`, which also accepts the
        least-squares baselines.

        If the edges of the sequence change over time, forecasts get the recorded future
        edges. Pass ``topology_policy="hold_last"`` to withhold them.

        Parameters
        ----------
        sequence : GraphSnapshotSequence, HeteroGraphSnapshotSequence, or sequence
            Snapshots not used in training. A heterogeneous sequence must have fixed
            edges and no controls or observation masks. Timestamps are ignored; see
            :func:`~koopman_graph.metrics.evaluate_forecast`.
        horizons : sequence of int, optional
            Numbers of steps ahead to score. Default is ``(3, 6, 12)``.
        start_indices : sequence of int or None, optional
            Positions of the starting snapshots. ``None`` uses all that leave room for
            the longest horizon.
        include_resdmd : bool, optional
            Also report how well each mode is supported by the data (ResDMD residuals).
            Default is ``False``.
        include_invariance : bool, optional
            Also report how closed the latent coordinates are under the dynamics; see
            :meth:`subspace_invariance_report`. Default is ``False``.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            Edges used in the forecasts. ``"auto"`` (default) uses predicted edges for a
            model with ``graph_dynamics`` and ``recursive_training=True``, and the
            recorded ones otherwise.
        **options
            ``history_len``, ``aggregation``, ``scaler``, ``null_value``, and
            ``origin_batch_size`` of :func:`~koopman_graph.metrics.evaluate_forecast`.

        Returns
        -------
        EvaluationResult
            MAE, RMSE, and MAPE per horizon and averaged, with the hold-last errors and
            the skill relative to them.
        """
        (sequence,) = self._on_model_device(sequence)
        return evaluate_sequence(
            self,
            sequence,
            horizons=horizons,
            start_indices=start_indices,
            include_resdmd=include_resdmd,
            include_invariance=include_invariance,
            topology_policy=topology_policy,
            **options,
        )

    def subspace_invariance_report(
        self,
        sequence: SnapshotSequence | Sequence[Data] | Sequence[HeteroData],
        *,
        held_out: bool = True,
    ) -> SubspaceInvarianceReport:
        """Measure how closed the latent coordinates are under the dynamics.

        The number :math:`\\eta` is the sine of the largest angle between the span of
        the latent coordinates and the span of the same coordinates one step later. At
        0, a linear operator can reproduce the dynamics of the coordinates exactly. Near
        1, some coordinate moves in a way that no linear operator in this space can
        follow. It is an estimate from the given snapshots.

        Works for ``koopman="pernode"`` with ``"dense"`` parameterization in discrete
        time.

        Parameters
        ----------
        sequence : GraphSnapshotSequence or sequence of Data
            Snapshots to encode.
        held_out : bool, optional
            Use only the last half of the sequence. Needs at least four snapshots.
            Default is ``True``.

        Returns
        -------
        SubspaceInvarianceReport
            :math:`\\eta`, the number of samples, the rank of the coordinates, and the
            error of the operator.

        Raises
        ------
        ValueError
            If the operator is of another kind, the sequence is heterogeneous or too
            short, or the latent coordinates are degenerate.

        See Also
        --------
        koopman_graph.identification.subspace_invariance_report : For any encodings.
        """
        return sequence_subspace_invariance(self, sequence, held_out=held_out)

    def fit(
        self,
        data_sequence: TrainingInput,
        *,
        epochs: int = 100,
        lr: float = 1e-3,
        optimizer: Callable[..., Optimizer] = torch.optim.Adam,
        device: str | torch.device | None = None,
        loss_weights: LossWeights | None = None,
        loss_weight_schedule: LossWeightSchedule | None = None,
        extra_losses: ExtraLosses | None = None,
        rollout_horizon: int | None = None,
        rollout_start_indices: RolloutStartIndices = None,
        rollout_starts_per_epoch: int | None = None,
        rollout_start_seed: int | None = None,
        lr_scheduler: LRScheduler | LRSchedulerFactory | None = None,
        window_length: int | None = None,
        batch_size: int = 8,
        windows_per_epoch: int | None = None,
        window_seed: int | None = None,
        sampler: WindowLikeSampler | DistributedWindowSampler | None = None,
        max_grad_norm: float | None = None,
        use_amp: bool = False,
        amp_dtype: torch.dtype | None = None,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 0.0,
        early_stopping_monitor: EarlyStoppingMonitor = "auto",
        validation_sequence: ValidationInput = None,
        restore_best_weights: bool = False,
        checkpoint_path: str | Path | None = None,
        callbacks: Sequence[FitCallback] | None = None,
        strategy: Literal["ddp"] | None = None,
        find_unused_parameters: bool | None = None,
        batch_graphs: bool = False,
        identification: IdentificationConfig | None = None,
        **optimizer_kwargs: Any,
    ) -> FitHistory:
        """Train the encoder, the operator, and the decoder together.

        Without ``loss_weights``, the loss is the sum of four mean squared errors
        (:func:`~koopman_graph.training.default_loss_weights`):

        * one-step prediction: ``dec(K enc(x_t))`` against ``x_{t+1}``;
        * autoencoding: ``dec(enc(x_t))`` against ``x_t``;
        * latent consistency: ``K enc(x_t)`` against ``enc(x_{t+1})``, relative to the
          variance of the latent coordinates and in units of the feature variance;
        * rollout: forecasts of up to eight steps against the data.

        Together they tie the eigenvalues of ``K`` to the data. One-step prediction
        alone (``LossWeights()``) does not, because any invertible change of latent
        coordinates gives the same predictions with another ``K``.

        Each epoch takes one optimizer step on all snapshots of all trajectories. Set
        ``window_length`` to take several steps per epoch on shorter windows. Scale
        every feature to about zero mean and unit variance first, for example with
        :class:`~koopman_graph.data.StandardScaler`.

        Parameters
        ----------
        data_sequence : GraphSnapshotSequence, MultiTrajectory, or sequence of Data
            One trajectory, or several in a
            :class:`~koopman_graph.data.MultiTrajectory`, which may have different
            graphs. A list of ``Data`` is one trajectory. A plain list of sequences is
            refused.
        epochs : int, optional
            Number of epochs. Default is ``100``.
        lr : float, optional
            Learning rate. Default is ``1e-3``.
        optimizer : callable, optional
            Optimizer class. Default is :class:`torch.optim.Adam`.
        device : str, torch.device, or None, optional
            Where to train. ``None`` keeps the current device of the model. The model
            stays on this device afterwards.
        loss_weights : LossWeights or None, optional
            Weights of the loss terms. Terms that you do not set are zero, except for
            the one-step prediction. ``None`` uses the four terms above.
        loss_weight_schedule : callable or None, optional
            Function from the epoch to :class:`~koopman_graph.training.LossWeights`.
            Replaces ``loss_weights``.
        extra_losses : ExtraLosses or None, optional
            Known equations for the ``lie`` and ``pde`` loss terms. Required when one of
            these weights is not zero. They are not saved with the model.
        rollout_horizon : int or None, optional
            Steps per forecast in the rollout term. ``None`` means at most
            :data:`~koopman_graph.training.DEFAULT_ROLLOUT_HORIZON` (8) with the default
            loss on whole trajectories, and otherwise the full length of the trajectory
            or window.
        rollout_start_indices : sequence of int, "all", or None, optional
            Where these forecasts start. ``"all"`` uses every possible snapshot of the
            first training trajectory, and the same positions in all others, validation
            data included, which must not be shorter. ``None`` covers the trajectory
            with consecutive forecasts under the default loss, and starts at the first
            snapshot only otherwise.
        rollout_starts_per_epoch : int or None, optional
            Draw this many random starting points in each epoch.
        rollout_start_seed : int or None, optional
            Seed of these draws. Epoch ``e`` uses ``rollout_start_seed + e``.
        lr_scheduler : LRScheduler, callable, or None, optional
            Function that builds a scheduler from the optimizer, for example
            ``lambda opt: StepLR(opt, 30)``. Advanced once per epoch. A scheduler that
            you built for another optimizer and ``ReduceLROnPlateau`` are refused.
        window_length : int or None, optional
            Train on windows of this many snapshots, with several optimizer steps per
            epoch. ``None`` (default) trains on whole trajectories.
        batch_size : int, optional
            Windows per optimizer step. Default is ``8``.
        windows_per_epoch : int or None, optional
            Largest number of windows per epoch. ``None`` uses all.
        window_seed : int or None, optional
            Seed for shuffling the windows.
        sampler : WindowSampler or None, optional
            A ready-made sampler, used instead of ``window_length``. A
            :class:`~koopman_graph.data.NeighborWindowSampler` trains on subgraphs of a
            large graph; ``predict`` and ``evaluate`` still use the full graph. With
            ``strategy="ddp"``, pass a
            :class:`~koopman_graph.distributed.DistributedWindowSampler`.
        max_grad_norm : float or None, optional
            Clip the gradient norm to this value.
        use_amp : bool, optional
            Mixed precision on CUDA. On other devices it warns and trains in full
            precision. Default is ``False``.
        amp_dtype : torch.dtype or None, optional
            Type used for mixed precision. Default is ``torch.float16``.
        early_stopping_patience : int or None, optional
            Stop after this many epochs without improvement. ``None`` (default) never
            stops early.
        early_stopping_min_delta : float, optional
            Smallest decrease that counts as an improvement. Default is ``0.0``.
        early_stopping_monitor : {"auto", "train", "val"}, optional
            Loss to watch. ``"auto"`` (default) takes the validation loss if there is
            one.
        validation_sequence : GraphSnapshotSequence, MultiTrajectory, or None, optional
            Held-out snapshots, scored in every epoch. One sequence serves all training
            trajectories. A :class:`~koopman_graph.data.MultiTrajectory` must have as
            many trajectories as the training data.
        restore_best_weights : bool, optional
            Return to the weights of the epoch with the lowest watched loss. Default is
            ``False``.
        checkpoint_path : str, Path, or None, optional
            Write the model with the best weights to this ``.pt`` file when training
            ends. Nothing is written if it is interrupted. Read it with :meth:`load`.
        callbacks : sequence of FitCallback or None, optional
            Hooks called during training, for example the loggers in
            :mod:`koopman_graph.tracking`. Not available with ``strategy="ddp"``.
        strategy : {"ddp"} or None, optional
            ``"ddp"`` trains on several processes started with ``torchrun``, using
            :func:`~koopman_graph.distributed.run_ddp_fit_loop`. ``None`` (default) uses
            one process.
        find_unused_parameters : bool or None, optional
            Passed to PyTorch DDP. ``None`` means ``True`` for
            ``koopman="hetero_graph"`` and ``False`` otherwise.
        batch_graphs : bool, optional
            Compute the one-step prediction of all trajectories in one batch. The loss
            is the same. Compare run times before you use it: on a CPU the default is
            often faster. Not available with windows, ``strategy="ddp"``, controls,
            delays, orbit ties, a learned graph, continuous time, hyperedges, or several
            edge types. Default is ``False``.
        identification : IdentificationConfig or None, optional
            Fit the operator by least squares on the current latent coordinates in every
            epoch, and train only the encoder and decoder by gradient steps. For
            ``"dense"`` ``"pernode"`` and ``"graph"`` operators in discrete time,
            without windows, ``batch_graphs``, ``strategy``, controls, delays, a learned
            graph, or nodes that come and go. The result is stored in
            :attr:`identification_report`. ``None`` (default) trains everything by
            gradient steps.
        **optimizer_kwargs
            More arguments for the optimizer.

        Returns
        -------
        FitHistory
            Loss per epoch, in total and per term, for training and validation data.
            (The classical baselines return themselves from ``fit`` instead.)

        Raises
        ------
        ValueError
            If a trajectory has fewer than two snapshots, or if options are out of range
            or exclude each other.
        TypeError
            If ``data_sequence`` has an unsupported type.

        Warns
        -----
        FeatureScaleWarning
            If a feature is far from zero mean and unit variance.
        UserWarning
            If the time steps are uneven and the model is discrete.
        AsymmetricTopologyWarning
            If an operator with ``koopman_adjacency="symmetric"`` gets one-way or
            learned edges.
        ReceptiveFieldMismatchWarning
            If the encoder looks further along the graph than the operator. This does
            not hurt forecasts, but the neighbor matrix is then not the physical
            coupling.
        """
        check_encoder_operator_receptive_field(
            self.encoder,
            self.koopman,
            stacklevel=3,
        )
        uses_simplicial_modules(self.encoder, self.decoder)
        uses_sheaf_modules(self.encoder, self.decoder)
        uses_cell_complex_modules(self.encoder, self.decoder)
        prepared = prepare_fit_inputs(
            control_dim=self.control_dim,
            data_sequence=data_sequence,
            validation_sequence=validation_sequence,
            epochs=epochs,
            early_stopping_patience=early_stopping_patience,
            early_stopping_monitor=early_stopping_monitor,
            allow_hyperedges=(
                uses_hypergraph_modules(self.encoder, self.decoder)
                or self.uses_hypergraph_koopman
            ),
        )
        for name, group in (
            ("training trajectory", prepared.train_sequences),
            ("validation trajectory", prepared.val_sequences or ()),
            ("sampler trajectory", getattr(sampler, "sequences", ())),
        ):
            check_finite_features(group, name=name)
        if not self.is_continuous:
            warn_about_uneven_time_steps(prepared.train_sequences, stacklevel=3)
        warn_about_learned_edges(self, stacklevel=3)
        warn_about_one_way_edges(self.koopman, prepared.train_sequences, stacklevel=3)
        warn_about_feature_scale(prepared.train_sequences, stacklevel=3)
        self._stamp_node_churn_contract(prepared.train_sequences[0])
        loop_kwargs: dict[str, Any] = {
            "epochs": epochs,
            "lr": lr,
            "optimizer": optimizer,
            "device": device,
            "loss_weights": loss_weights,
            "loss_weight_schedule": loss_weight_schedule,
            "extra_losses": extra_losses,
            "rollout_horizon": rollout_horizon,
            "rollout_start_indices": rollout_start_indices,
            "rollout_starts_per_epoch": rollout_starts_per_epoch,
            "rollout_start_seed": rollout_start_seed,
            "lr_scheduler": lr_scheduler,
            "window_length": window_length,
            "batch_size": batch_size,
            "windows_per_epoch": windows_per_epoch,
            "window_seed": window_seed,
            "sampler": sampler,
            "max_grad_norm": max_grad_norm,
            "use_amp": use_amp,
            "amp_dtype": amp_dtype,
            "early_stopping_patience": early_stopping_patience,
            "early_stopping_min_delta": early_stopping_min_delta,
            "early_stopping_monitor": prepared.early_stopping_monitor,
            "val_sequences": prepared.val_sequences,
            "restore_best_weights": restore_best_weights,
            "checkpoint_path": checkpoint_path,
            "batch_graphs": batch_graphs,
            **optimizer_kwargs,
        }
        if strategy is None:
            return run_fit_loop(
                self,
                prepared.train_sequences,
                callbacks=callbacks,
                identification=identification,
                **loop_kwargs,
            )
        if identification is not None:
            msg = (
                "fit(..., identification=...) is not supported with "
                'strategy="ddp"; use strategy=None (single-process)'
            )
            raise ValueError(msg)
        if strategy == "ddp":
            if batch_graphs:
                msg = (
                    "fit(..., batch_graphs=True) is not supported with "
                    'strategy="ddp"; use strategy=None (single-process)'
                )
                raise ValueError(msg)
            if callbacks is not None:
                msg = (
                    "fit(..., callbacks=...) is not supported with "
                    'strategy="ddp" yet; use strategy=None (single-process) '
                    "or Lightning loggers for distributed tracking"
                )
                raise ValueError(msg)
            from koopman_graph.distributed import run_ddp_fit_loop

            ddp_kwargs = {
                key: value
                for key, value in loop_kwargs.items()
                if key != "batch_graphs"
            }
            return run_ddp_fit_loop(
                self,
                prepared.train_sequences,
                find_unused_parameters=find_unused_parameters,
                **ddp_kwargs,
            )
        msg = (
            f"unsupported fit strategy {strategy!r}; expected None or 'ddp' "
            "(see koopman_graph.distributed.run_ddp_fit_loop)"
        )
        raise ValueError(msg)

    def to_latent_env(
        self,
        sequence: GraphSnapshotSequence,
        reward_fn: Callable[[Data, int], float],
        *,
        control_low: float | Sequence[float] = -1.0,
        control_high: float | Sequence[float] = 1.0,
        max_episode_steps: int = 50,
        start_index: int | None = None,
        random_start: bool = True,
        delta_t: float | None = None,
        device: torch.device | str | None = None,
    ) -> Any:
        """Build a Gymnasium environment in which an agent controls the model.

        The agent sees the latent state and chooses the control input. The reward is
        computed from the decoded snapshot. The model is put in evaluation mode and its
        weights do not change. Needs the ``rl`` extra and a model with ``control_dim >
        0``.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots from which episodes start. Their graph is kept during an episode.
        reward_fn : callable
            ``reward_fn(decoded_snapshot, step_index) -> float``.
        control_low : float or sequence of float, optional
            Lower bound of the control. Default is ``-1.0``.
        control_high : float or sequence of float, optional
            Upper bound of the control. Default is ``1.0``.
        max_episode_steps : int, optional
            Steps per episode. Default is ``50``.
        start_index : int or None, optional
            Always start from this snapshot. Replaces ``random_start``.
        random_start : bool, optional
            Start each episode from a random snapshot. Default is ``True``.
        delta_t : float or None, optional
            Time per environment step. ``None`` means :attr:`time_step`. Only continuous
            models accept another value.
        device : torch.device, str, or None, optional
            Device to run on. ``None`` keeps that of the model.

        Returns
        -------
        GraphKoopmanEnv
            The environment.

        Raises
        ------
        ValueError
            If ``control_dim`` is zero or an argument is invalid.
        ImportError
            If Gymnasium is not installed.
        """
        import importlib

        env_mod = importlib.import_module("koopman_graph.env")
        GraphKoopmanEnv = env_mod.GraphKoopmanEnv

        if self.control_dim <= 0:
            msg = "to_latent_env requires control_dim > 0"
            raise ValueError(msg)

        return GraphKoopmanEnv(
            self,
            sequence,
            reward_fn,
            control_low=control_low,
            control_high=control_high,
            max_episode_steps=max_episode_steps,
            start_index=start_index,
            random_start=random_start,
            delta_t=delta_t,
            device=device,
        )
