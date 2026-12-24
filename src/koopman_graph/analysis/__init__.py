"""Tools to read, check, and compare the dynamics of a fitted model.

Start with ``model.spectrum()``, which returns a
:class:`~koopman_graph.KoopmanSpectrum`: the growth rates and frequencies of the modes.
:func:`~koopman_graph.analysis.plot_spectrum` draws it, and
:func:`~koopman_graph.analysis.decode_mode_shapes` shows each mode as a pattern over
nodes.

Then check which modes to believe. :func:`~koopman_graph.analysis.spectral_residuals`
tests every mode on snapshots that were not used for training.
:func:`~koopman_graph.analysis.resdmd` does the same for least-squares fits on a
dictionary, and :func:`~koopman_graph.analysis.markov_closure_report` tests forecast
residuals for memory. :func:`~koopman_graph.analysis.schur_radius_bound` and
:func:`~koopman_graph.analysis.gershgorin_radius_bound` compute and bound the spectral
radius of the whole network, which decides whether forecasts stay bounded.

Other functions compare models (:func:`~koopman_graph.analysis.spectrum_distance`),
group nodes (:func:`~koopman_graph.analysis.koopman_spectral_clustering`), relate growth
to the graph (:func:`~koopman_graph.analysis.graph_dispersion`), and test a model on a
new graph (:func:`~koopman_graph.analysis.evaluate_topology_transfer`).
"""

from koopman_graph.analysis.anomaly import (
    AnomalyDetectionResult,
    AnomalyThresholdMethod,
    calibrate_anomaly_threshold,
    detect_anomaly,
)
from koopman_graph.analysis.causal import (
    CausalInfluenceReport,
    granger_latent_influence,
)
from koopman_graph.analysis.causal_intervention import (
    SyntheticInterventionReport,
    SyntheticSCM,
    recover_synthetic_interventional_edges,
    sample_synthetic_intervention,
    sample_synthetic_observational,
    teaching_three_node_scm,
)
from koopman_graph.analysis.clustering import (
    ClusteringResult,
    koopman_spectral_clustering,
)
from koopman_graph.analysis.conditioning import (
    CONDITION_WARN,
    DefectiveSpectrumError,
    SpectralDiagnostics,
    compute_spectral_diagnostics,
)
from koopman_graph.analysis.criticality import (
    CriticalityReport,
    monitor_critical_transition,
)
from koopman_graph.analysis.dispersion import DispersionRelation, graph_dispersion
from koopman_graph.analysis.explain import (
    RepresentationExplanation,
    explain_representation,
)
from koopman_graph.analysis.hodge_modes import (
    HodgeModeComponents,
    hodge_decompose_modes,
)
from koopman_graph.analysis.joint_stability import (
    MAX_JOINT_LYAPUNOV_SIZE,
    MAX_JOINT_SCHUR_SIZE,
    JointStabilityCertificate,
    build_joint_stability_certificate,
    gershgorin_radius_bound,
    lyapunov_joint_bound,
    schur_radius_bound,
)
from koopman_graph.analysis.lmi import LyapunovLMIResult, discrete_lyapunov_lmi
from koopman_graph.analysis.memory import (
    FiniteMemoryKoopman,
    MarkovClosureReport,
    markov_closure_report,
)
from koopman_graph.analysis.plotting import (
    SpectrumLimits,
    plot_dispersion,
    plot_forecast,
    plot_spectrum,
)
from koopman_graph.analysis.pseudospectra import (
    EmpiricalSpectralMeasure,
    ResolventNormGrid,
    empirical_spectral_measure,
    resolvent_norm_grid,
)
from koopman_graph.analysis.resdmd import (
    ResDMDReport,
    resdmd,
    resdmd_from_encodings,
)
from koopman_graph.analysis.residuals import (
    SpectralResidualReport,
    spectral_residuals,
)
from koopman_graph.analysis.similarity import (
    SpectrumDistanceMethod,
    SpectrumSource,
    dynamical_similarity,
    koopman_std,
    resolve_spectrum,
    spectrum_distance,
)
from koopman_graph.analysis.sindy import SINDyReport, identify_sparse_dynamics
from koopman_graph.analysis.spectrum import (
    ImpliedTimescales,
    ModeEnergyAttribution,
    attribute_mode_energy,
    compute_generator_spectrum,
    compute_spectrum,
    decode_mode_shapes,
    discrete_spectrum_at_delta_t,
    discretize_generator_spectrum,
    implied_timescales,
)
from koopman_graph.analysis.tda import (
    PersistenceDiagram,
    betti_curve,
    persistence_diagram_0d,
)
from koopman_graph.analysis.topology_estimation import (
    CouplingEstimate,
    estimate_coupling_from_snapshots,
)
from koopman_graph.analysis.transfer import (
    TRANSFER_ADVANTAGE_EPSILON,
    TopologyTransferReport,
    evaluate_topology_transfer,
)
from koopman_graph.spectrum_types import KoopmanSpectrum

__all__ = [
    "AnomalyDetectionResult",
    "AnomalyThresholdMethod",
    "CausalInfluenceReport",
    "ClusteringResult",
    "CONDITION_WARN",
    "CouplingEstimate",
    "CriticalityReport",
    "DefectiveSpectrumError",
    "DispersionRelation",
    "EmpiricalSpectralMeasure",
    "FiniteMemoryKoopman",
    "HodgeModeComponents",
    "ImpliedTimescales",
    "JointStabilityCertificate",
    "KoopmanSpectrum",
    "LyapunovLMIResult",
    "MarkovClosureReport",
    "MAX_JOINT_LYAPUNOV_SIZE",
    "MAX_JOINT_SCHUR_SIZE",
    "ModeEnergyAttribution",
    "PersistenceDiagram",
    "ResDMDReport",
    "RepresentationExplanation",
    "ResolventNormGrid",
    "SINDyReport",
    "SpectralDiagnostics",
    "SpectralResidualReport",
    "SpectrumDistanceMethod",
    "SpectrumLimits",
    "SpectrumSource",
    "SyntheticInterventionReport",
    "SyntheticSCM",
    "TRANSFER_ADVANTAGE_EPSILON",
    "TopologyTransferReport",
    "attribute_mode_energy",
    "betti_curve",
    "build_joint_stability_certificate",
    "calibrate_anomaly_threshold",
    "compute_generator_spectrum",
    "compute_spectral_diagnostics",
    "compute_spectrum",
    "decode_mode_shapes",
    "detect_anomaly",
    "discrete_lyapunov_lmi",
    "discrete_spectrum_at_delta_t",
    "discretize_generator_spectrum",
    "dynamical_similarity",
    "empirical_spectral_measure",
    "estimate_coupling_from_snapshots",
    "evaluate_topology_transfer",
    "explain_representation",
    "gershgorin_radius_bound",
    "graph_dispersion",
    "granger_latent_influence",
    "hodge_decompose_modes",
    "identify_sparse_dynamics",
    "implied_timescales",
    "koopman_spectral_clustering",
    "koopman_std",
    "lyapunov_joint_bound",
    "markov_closure_report",
    "monitor_critical_transition",
    "persistence_diagram_0d",
    "plot_dispersion",
    "plot_forecast",
    "plot_spectrum",
    "recover_synthetic_interventional_edges",
    "resdmd",
    "resdmd_from_encodings",
    "resolvent_norm_grid",
    "resolve_spectrum",
    "sample_synthetic_intervention",
    "sample_synthetic_observational",
    "schur_radius_bound",
    "spectral_residuals",
    "spectrum_distance",
    "teaching_three_node_scm",
]
