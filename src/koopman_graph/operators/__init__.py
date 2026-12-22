"""Koopman operators: the linear maps that advance the latent state.

Choose one with ``koopman=...`` on :class:`~koopman_graph.GraphKoopmanModel`, or build
it directly. :class:`~koopman_graph.KoopmanOperator` applies one matrix to every node.
:class:`~koopman_graph.GraphKoopmanOperator` adds coupling between neighbors.
:class:`~koopman_graph.ContinuousKoopmanOperator` and
:class:`~koopman_graph.ContinuousGraphKoopmanOperator` are their continuous-time
versions, for irregular sampling. Other classes cover hypergraphs, networks with several
kinds of nodes or edges, and dynamics that switch or depend on a parameter.

The functions ``apply_k_eff_*``, ``invert_k_eff_*``, and ``spectrum_k_eff_*`` work on
large networks without assembling the full matrix.
"""

from koopman_graph.operators.auxiliary_spectral import (
    DEFAULT_AUXILIARY_HIDDEN_DIMS,
    AuxiliarySpectralNetwork,
    assemble_block_diagonal_generator,
    normalize_auxiliary_hidden_dims,
    spectral_output_dim,
)
from koopman_graph.operators.cochain import (
    DEFAULT_NILPOTENCY_ATOL,
    BoundaryNilpotencyReport,
    CochainKoopmanOperator,
    CochainState,
    boundary_nilpotency,
)
from koopman_graph.operators.continuous import (
    VAN_LOAN_WRITEBACK_ATOL,
    ContinuousKoopmanOperator,
    GeneratorParameterization,
    matrix_log,
    van_loan_factors,
    van_loan_generator_from_discrete,
)
from koopman_graph.operators.continuous_graph import (
    ContinuousGraphKoopmanOperator,
    ContinuousGraphSparsity,
)
from koopman_graph.operators.continuous_hetero import (
    ContinuousHeteroGraphKoopmanOperator,
)
from koopman_graph.operators.contract import (
    DISSIPATIVE_MIN_EIGENVALUE,
    STABILITY_EPS_MARGIN,
    DynamicsMode,
    InitMode,
    KoopmanKind,
    KoopmanOperatorContract,
    Parameterization,
    StabilityCertificate,
    bounded_diagonal,
    build_stability_certificate,
    cayley_orthogonal,
    resolve_factory_stability_bound,
    safe_diagonal_inverse,
    strict_diagonal_values,
    strict_spectral_bound,
)
from koopman_graph.operators.control import ControlMode
from koopman_graph.operators.discrete import KoopmanOperator
from koopman_graph.operators.equivariant import EquivariantKoopmanOperator
from koopman_graph.operators.global_local import (
    DEFAULT_LOCAL_HIDDEN_DIMS,
    DEFAULT_LOCAL_RANK,
    DEFAULT_LOCAL_WINDOW,
    GlobalLocalKoopmanOperator,
    normalize_local_hidden_dims,
    pad_latent_window,
    stack_latent_window,
)
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.graph_types import GraphAdjacency, GraphSparsity
from koopman_graph.operators.graphon import (
    MAX_GRAPHON_NODES,
    GraphonEstimate,
    estimate_graphon,
    sample_graphon_adjacency,
)
from koopman_graph.operators.heterogeneous import HeteroGraphKoopmanOperator
from koopman_graph.operators.hodge import HodgeKoopmanOperator
from koopman_graph.operators.hypergraph import (
    HypergraphKoopmanOperator,
    HypergraphSparsity,
)
from koopman_graph.operators.linear import (
    MAX_DENSE_LINEAR_OPERATOR_SIZE,
    EigResult,
    LinearOperatorProtocol,
    MatrixFreeGraphLinearOperator,
    MemoryEstimate,
    PolynomialGraphLinearOperator,
)
from koopman_graph.operators.matrix_free import (
    DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES,
    DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES,
    DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS,
    DEFAULT_MATRIX_FREE_INVERSE_TOL,
    DEFAULT_MATRIX_FREE_SPECTRUM_TOL,
    MatrixFreeInverseResult,
    MatrixFreeSpectrumResult,
    apply_k_eff_graph,
    apply_k_eff_hetero,
    apply_k_eff_hypergraph,
    flatten_node_latents,
    invert_k_eff_graph,
    invert_k_eff_hetero,
    invert_k_eff_hypergraph,
    spectrum_k_eff_graph,
    spectrum_k_eff_hetero,
    spectrum_k_eff_hypergraph,
    unflatten_node_latents,
)
from koopman_graph.operators.mixture import MixtureKoopmanOperator
from koopman_graph.operators.parametric import (
    LeaveOneRegimeOutReport,
    ParametricKoopmanOperator,
    leave_one_regime_out,
)
from koopman_graph.operators.sparse_backend import sparse_leading_eigenvalues
from koopman_graph.operators.stochastic import (
    apply_process_noise,
    attach_process_noise,
    diagonal_process_covariance,
    maybe_apply_process_noise,
)
from koopman_graph.operators.stochastic_sde import DriftDiffusionKoopman
from koopman_graph.operators.switched import (
    DEFAULT_NUM_MODES,
    SwitchedKoopmanOperator,
)

__all__ = [
    "AuxiliarySpectralNetwork",
    "BoundaryNilpotencyReport",
    "CochainKoopmanOperator",
    "CochainState",
    "DEFAULT_NILPOTENCY_ATOL",
    "ContinuousGraphKoopmanOperator",
    "ContinuousGraphSparsity",
    "ContinuousHeteroGraphKoopmanOperator",
    "ContinuousKoopmanOperator",
    "ControlMode",
    "DEFAULT_AUXILIARY_HIDDEN_DIMS",
    "DEFAULT_LOCAL_HIDDEN_DIMS",
    "DEFAULT_LOCAL_RANK",
    "DEFAULT_LOCAL_WINDOW",
    "DEFAULT_DISTRIBUTED_EIGREG_NUM_MODES",
    "DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES",
    "DEFAULT_MATRIX_FREE_INVERSE_MAX_ITERS",
    "DEFAULT_MATRIX_FREE_INVERSE_TOL",
    "DEFAULT_MATRIX_FREE_SPECTRUM_TOL",
    "DEFAULT_NUM_MODES",
    "DISSIPATIVE_MIN_EIGENVALUE",
    "DriftDiffusionKoopman",
    "DynamicsMode",
    "EigResult",
    "EquivariantKoopmanOperator",
    "GeneratorParameterization",
    "GlobalLocalKoopmanOperator",
    "GraphAdjacency",
    "GraphKoopmanOperator",
    "GraphSparsity",
    "GraphonEstimate",
    "HeteroGraphKoopmanOperator",
    "HodgeKoopmanOperator",
    "HypergraphKoopmanOperator",
    "HypergraphSparsity",
    "InitMode",
    "KoopmanKind",
    "KoopmanOperator",
    "KoopmanOperatorContract",
    "LinearOperatorProtocol",
    "MAX_DENSE_LINEAR_OPERATOR_SIZE",
    "MatrixFreeGraphLinearOperator",
    "MatrixFreeInverseResult",
    "MatrixFreeSpectrumResult",
    "MAX_GRAPHON_NODES",
    "MemoryEstimate",
    "MixtureKoopmanOperator",
    "ParametricKoopmanOperator",
    "LeaveOneRegimeOutReport",
    "Parameterization",
    "PolynomialGraphLinearOperator",
    "STABILITY_EPS_MARGIN",
    "StabilityCertificate",
    "SwitchedKoopmanOperator",
    "VAN_LOAN_WRITEBACK_ATOL",
    "apply_k_eff_graph",
    "apply_k_eff_hetero",
    "apply_k_eff_hypergraph",
    "apply_process_noise",
    "assemble_block_diagonal_generator",
    "attach_process_noise",
    "boundary_nilpotency",
    "bounded_diagonal",
    "build_stability_certificate",
    "cayley_orthogonal",
    "diagonal_process_covariance",
    "estimate_graphon",
    "flatten_node_latents",
    "invert_k_eff_graph",
    "invert_k_eff_hetero",
    "invert_k_eff_hypergraph",
    "leave_one_regime_out",
    "matrix_log",
    "maybe_apply_process_noise",
    "normalize_auxiliary_hidden_dims",
    "normalize_local_hidden_dims",
    "pad_latent_window",
    "resolve_factory_stability_bound",
    "safe_diagonal_inverse",
    "sample_graphon_adjacency",
    "sparse_leading_eigenvalues",
    "spectral_output_dim",
    "spectrum_k_eff_graph",
    "spectrum_k_eff_hetero",
    "spectrum_k_eff_hypergraph",
    "stack_latent_window",
    "strict_diagonal_values",
    "strict_spectral_bound",
    "unflatten_node_latents",
    "van_loan_factors",
    "van_loan_generator_from_discrete",
]
