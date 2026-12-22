Spectral analysis and diagnostics
=================================

.. py:module:: koopman_graph.analysis
   :synopsis: Spectra, modes, and diagnostics.

.. py:module:: koopman_graph.spectrum_types
   :synopsis: Spectrum type and helpers.

.. py:currentmodule:: None

Read the modes of a fitted model, then check which ones to believe.
:func:`~koopman_graph.analysis.spectral_residuals` tests each mode against data; use snapshots
that were not used for fitting. The guide is :doc:`../spectral_diagnostics`.

Spectrum and modes
------------------

``model.spectrum()`` returns a :class:`~koopman_graph.KoopmanSpectrum`. Use
:func:`~koopman_graph.compute_spectrum` for a matrix of your own.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.KoopmanSpectrum
   ~koopman_graph.compute_spectrum
   ~koopman_graph.analysis.compute_generator_spectrum
   ~koopman_graph.analysis.discretize_generator_spectrum
   ~koopman_graph.analysis.discrete_spectrum_at_delta_t
   ~koopman_graph.spectrum_types.generator_mode_order
   ~koopman_graph.analysis.implied_timescales
   ~koopman_graph.analysis.ImpliedTimescales
   ~koopman_graph.analysis.decode_mode_shapes
   ~koopman_graph.analysis.attribute_mode_energy
   ~koopman_graph.analysis.ModeEnergyAttribution
   ~koopman_graph.analysis.plot_spectrum

.. constants:: koopman_graph.analysis

   SpectrumLimits: Axis limits of ``plot_spectrum``.

Which modes can I trust?
------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.spectral_residuals
   ~koopman_graph.analysis.SpectralResidualReport
   ~koopman_graph.analysis.resdmd
   ~koopman_graph.analysis.resdmd_from_encodings
   ~koopman_graph.analysis.ResDMDReport
   ~koopman_graph.analysis.compute_spectral_diagnostics
   ~koopman_graph.analysis.SpectralDiagnostics
   ~koopman_graph.analysis.DefectiveSpectrumError
   ~koopman_graph.spectrum_types.aliasing_warning_mask
   ~koopman_graph.analysis.markov_closure_report
   ~koopman_graph.analysis.MarkovClosureReport
   ~koopman_graph.analysis.FiniteMemoryKoopman

.. constants:: koopman_graph.analysis

   CONDITION_WARN: Condition number of the eigenvectors above which mode amplitudes
     trigger a warning.

.. constants:: koopman_graph.analysis.memory

   DEFAULT_ALPHA: Default significance level of the whiteness test.
   DEFAULT_MAX_LAG: Default number of lags of the whiteness test.
   DEFAULT_MEMORY_ORDER: Default number of extra past states in ``FiniteMemoryKoopman``.
   LAG_UNIT: Unit of the reported lags.

Modes and the graph
-------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.graph_dispersion
   ~koopman_graph.analysis.DispersionRelation
   ~koopman_graph.analysis.plot_dispersion
   ~koopman_graph.analysis.koopman_spectral_clustering
   ~koopman_graph.analysis.ClusteringResult
   ~koopman_graph.analysis.hodge_decompose_modes
   ~koopman_graph.analysis.HodgeModeComponents

.. constants:: koopman_graph.analysis.hodge_modes

   DEFAULT_HODGE_ATOL: Tolerance in the tests that the parts sum to the mode. The library
     does not apply it.

Compare systems and detect change
---------------------------------

Use the spectral distance to compare two models, the anomaly test to flag a spectrum far from a
reference set, and the criticality monitor to follow a mode that approaches instability.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.spectrum_distance
   ~koopman_graph.analysis.dynamical_similarity
   ~koopman_graph.analysis.koopman_std
   ~koopman_graph.analysis.resolve_spectrum
   ~koopman_graph.analysis.detect_anomaly
   ~koopman_graph.analysis.calibrate_anomaly_threshold
   ~koopman_graph.analysis.AnomalyDetectionResult
   ~koopman_graph.analysis.monitor_critical_transition
   ~koopman_graph.analysis.CriticalityReport

.. constants:: koopman_graph.analysis

   SpectrumSource: A spectrum, or anything with a ``spectrum()`` method.
   SpectrumDistanceMethod: Available spectral distances.
   AnomalyThresholdMethod: How the anomaly threshold is set from the reference spectra.

Sensitivity of eigenvalues
--------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.resolvent_norm_grid
   ~koopman_graph.analysis.ResolventNormGrid
   ~koopman_graph.analysis.empirical_spectral_measure
   ~koopman_graph.analysis.EmpiricalSpectralMeasure

Equations and influence between nodes
-------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.identify_sparse_dynamics
   ~koopman_graph.analysis.SINDyReport
   ~koopman_graph.analysis.estimate_coupling_from_snapshots
   ~koopman_graph.analysis.CouplingEstimate
   ~koopman_graph.analysis.granger_latent_influence
   ~koopman_graph.analysis.CausalInfluenceReport
   ~koopman_graph.analysis.explain_representation
   ~koopman_graph.analysis.RepresentationExplanation

Interventions on a simulated causal model
-----------------------------------------

A small linear system with known edges, to test whether an intervention recovers them.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.SyntheticSCM
   ~koopman_graph.analysis.teaching_three_node_scm
   ~koopman_graph.analysis.sample_synthetic_observational
   ~koopman_graph.analysis.sample_synthetic_intervention
   ~koopman_graph.analysis.recover_synthetic_interventional_edges
   ~koopman_graph.analysis.SyntheticInterventionReport

.. constants:: koopman_graph.analysis.causal_intervention

   TEACHING_SCM_N_NODES: Number of nodes in ``teaching_three_node_scm``.
   DEFAULT_SCM_EDGE_WEIGHT: Default weight of its edges.
   DEFAULT_SCM_NOISE_SCALE: Default standard deviation of its noise.
   DEFAULT_SCM_SAMPLES: Default number of samples per intervention.
   DEFAULT_SCM_SEED: Default random seed.
   DEFAULT_INTERVENTION_LOW: Default lower intervention value.
   DEFAULT_INTERVENTION_HIGH: Default upper intervention value.
   DEFAULT_ATE_THRESHOLD: Smallest average effect that counts as an edge.

Topology of a field
-------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.analysis.persistence_diagram_0d
   ~koopman_graph.analysis.PersistenceDiagram
   ~koopman_graph.analysis.betti_curve
