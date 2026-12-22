Datasets
========

.. py:module:: koopman_graph.datasets
   :synopsis: Benchmark datasets.

.. py:module:: koopman_graph.datasets.molecular
   :synopsis: Molecular-dynamics datasets.

.. py:module:: koopman_graph.interop
   :synopsis: Exchange with other libraries.

.. py:currentmodule:: None

Generators need no download. All but ``CylinderWakeBenchmark``, which has ``load_sequence``,
return a snapshot sequence from ``generate``. Use one with a
known answer to check a method before you trust it on your own data. Reaction networks have
their own page, :doc:`reaction`.

Simulated dynamics
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.SyntheticDynamicGraphBenchmark
   ~koopman_graph.datasets.GridDynamicGraphBenchmark
   ~koopman_graph.datasets.AnisotropicAdvectionGridBenchmark
   ~koopman_graph.datasets.EpidemicNetworkBenchmark
   ~koopman_graph.datasets.Lorenz96GraphBenchmark
   ~koopman_graph.datasets.KuramotoSivashinskyBenchmark
   ~koopman_graph.datasets.CylinderWakeBenchmark

Power grids
-----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.IEEE118DynamicBenchmark
   ~koopman_graph.datasets.TypedIEEE118Topology
   ~koopman_graph.datasets.TopologyPayload

Traffic and contacts
--------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.MetrLaTrafficBenchmark
   ~koopman_graph.datasets.PemsBayTrafficBenchmark
   ~koopman_graph.datasets.PemsTrafficBenchmark
   ~koopman_graph.datasets.ContactEpidemicBenchmark

Cached sensor series
--------------------

The traffic loaders read a small file in the repository. These helpers read its units,
missing-data mask, and split.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.teaching_cache.sequence_from_cache
   ~koopman_graph.datasets.teaching_cache.split_from_cache
   ~koopman_graph.datasets.teaching_cache.raw_cache_fields
   ~koopman_graph.datasets.teaching_cache.cache_units
   ~koopman_graph.datasets.teaching_cache.resolve_observation_mask
   ~koopman_graph.datasets.teaching_cache.is_standardized_cache
   ~koopman_graph.datasets.teaching_cache.warn_standardized_cache
   ~koopman_graph.datasets.teaching_cache.TeachingCacheWarning

.. constants:: koopman_graph.datasets.teaching_cache

   CACHE_SCHEMA_VERSION: Version written by the current download scripts. Version 2
     stores physical units.
   STANDARDIZED_UNITS: Unit name reported for version 1 files, which store z-scores.
   DEFAULT_TRAIN_RATIO: Default fraction of the series used for training.
   NormalizeMode: Whether to standardize with training statistics or keep physical
     units.

Molecular dynamics
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.molecular.generate_synthetic_two_state
   ~koopman_graph.datasets.molecular.SyntheticTwoStateTrajectory
   ~koopman_graph.datasets.molecular.synthetic_two_state_oracle_timescale
   ~koopman_graph.datasets.molecular.synthetic_two_state_slow_eigenvalue
   ~koopman_graph.datasets.molecular.load_synthetic_two_state_metadata
   ~koopman_graph.datasets.molecular.load_md_trajectory
   ~koopman_graph.datasets.molecular.MDTrajectory
   ~koopman_graph.datasets.molecular.contact_edge_index
   ~koopman_graph.datasets.molecular.alanine_dipeptide_card
   ~koopman_graph.datasets.molecular.require_mdtraj

.. constants:: koopman_graph.datasets.molecular

   ContactGranularity: Whether a node is an atom or a residue.

Random fields for testing mesh models
-------------------------------------

Noise on a small ring mesh, without dynamics and without ERA5 data.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.generate_tiny_era5_mesh
   ~koopman_graph.datasets.era5_slice_card
   ~koopman_graph.datasets.ERA5SliceCard

Exchange with other libraries
-----------------------------

Convert trajectories to and from deeptime, and incidence matrices to tensors for TopoModelX.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.interop.trajectory_features_to_deeptime
   ~koopman_graph.interop.trajectory_features_from_deeptime
   ~koopman_graph.interop.require_deeptime
   ~koopman_graph.interop.incidence_tensors_from_arrays
