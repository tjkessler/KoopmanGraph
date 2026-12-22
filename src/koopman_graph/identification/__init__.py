"""Fit Koopman operators by least squares on fixed latent states.

For a fixed encoder the best one-step operator has a closed form, so it need not be
trained by gradient descent. Pass
:class:`~koopman_graph.identification.IdentificationConfig` to ``fit(...,
identification=...)`` to solve for the operator before every epoch and train only the
encoder and decoder by gradients. This works for dense per-node and graph operators in
discrete time without control inputs or delays.

With latent states of your own, call
:func:`~koopman_graph.identification.identify_operator` for a per-node operator,
:func:`~koopman_graph.identification.identify_graph_operator` for a graph operator, or
:func:`~koopman_graph.identification.identify_sparse_graph_factors` for a sparse one.

Three functions help to choose the latent space.
:func:`~koopman_graph.identification.subspace_invariance_report` measures how well any
linear operator could advance it,
:func:`~koopman_graph.identification.select_latent_rank` picks its dimension, and
:func:`~koopman_graph.identification.select_resdmd_gated` picks a dictionary whose modes
the data support.
"""

from koopman_graph.identification.config import (
    IDENTIFICATION_SOLVERS,
    IdentificationConfig,
    IdentificationSolver,
)
from koopman_graph.identification.gate import (
    DEFAULT_RESDMD_GATE_TOLERANCE,
    ResDMDGateCandidate,
    ResDMDGateResult,
    select_resdmd_gated,
)
from koopman_graph.identification.graph_operator import (
    GraphRegression,
    build_graph_identification_report,
    graph_regression,
    identify_graph_operator,
    require_identifiable_graph_operator,
)
from koopman_graph.identification.invariance import (
    SubspaceInvarianceReport,
    subspace_invariance_report,
)
from koopman_graph.identification.metrics import (
    DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON,
    build_identification_report,
)
from koopman_graph.identification.protocol import (
    IdentificationBackend,
    LatentPairs,
    OperatorSnapshot,
)
from koopman_graph.identification.rank import (
    LatentRankReport,
    select_latent_rank,
)
from koopman_graph.identification.report import (
    IdentificationReport,
    InvarianceBlock,
    MetricBlock,
    SpectralReliabilityBlock,
    StabilityBlock,
)
from koopman_graph.identification.solvers import (
    ClosedFormBackend,
    apply_operator_snapshot,
    identify_operator,
)
from koopman_graph.identification.sparse_factors import (
    SparseFactorReport,
    identify_sparse_graph_factors,
)

__all__ = [
    "DEFAULT_IDENTIFICATION_ROLLOUT_HORIZON",
    "DEFAULT_RESDMD_GATE_TOLERANCE",
    "IDENTIFICATION_SOLVERS",
    "ClosedFormBackend",
    "GraphRegression",
    "IdentificationBackend",
    "IdentificationConfig",
    "IdentificationReport",
    "IdentificationSolver",
    "InvarianceBlock",
    "LatentPairs",
    "LatentRankReport",
    "MetricBlock",
    "OperatorSnapshot",
    "ResDMDGateCandidate",
    "ResDMDGateResult",
    "SpectralReliabilityBlock",
    "SparseFactorReport",
    "StabilityBlock",
    "SubspaceInvarianceReport",
    "apply_operator_snapshot",
    "build_graph_identification_report",
    "build_identification_report",
    "graph_regression",
    "identify_graph_operator",
    "identify_operator",
    "identify_sparse_graph_factors",
    "require_identifiable_graph_operator",
    "select_latent_rank",
    "select_resdmd_gated",
    "subspace_invariance_report",
]
