Benchmark records
=================

.. py:module:: koopman_graph.benchmark
   :synopsis: Benchmark records.

.. py:currentmodule:: None

A manifest records the dataset, split, metrics, and seeds of an experiment with a hash of the
data. ``run`` writes a summary bound to that manifest, and ``verify`` detects a later change.
Neither trains a model. The guide is :doc:`../benchmarks`.

Manifests
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.benchmark.ExperimentManifest
   ~koopman_graph.benchmark.load_manifest
   ~koopman_graph.benchmark.dump_manifest
   ~koopman_graph.benchmark.manifest_from_mapping
   ~koopman_graph.benchmark.manifest_to_mapping
   ~koopman_graph.benchmark.verify_dataset_hash
   ~koopman_graph.benchmark.DatasetRef
   ~koopman_graph.benchmark.SplitSpec
   ~koopman_graph.benchmark.PreprocessingSpec
   ~koopman_graph.benchmark.MethodSpec
   ~koopman_graph.benchmark.ComputeBudget
   ~koopman_graph.benchmark.UQSpec
   ~koopman_graph.benchmark.OODShiftSpec
   ~koopman_graph.benchmark.ManifestError
   ~koopman_graph.benchmark.EmptyMethodDeviationsError

Summaries
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.benchmark.run_manifest
   ~koopman_graph.benchmark.verify_summary
   ~koopman_graph.benchmark.BenchmarkSummary
   ~koopman_graph.benchmark.SummaryMethodRef
   ~koopman_graph.benchmark.build_summary
   ~koopman_graph.benchmark.load_summary
   ~koopman_graph.benchmark.dump_summary
   ~koopman_graph.benchmark.summary_from_mapping
   ~koopman_graph.benchmark.summary_to_mapping
   ~koopman_graph.benchmark.resolve_summary_path
   ~koopman_graph.benchmark.canonical_sha256
   ~koopman_graph.benchmark.SummaryError

Accepted values
---------------

.. constants:: koopman_graph.benchmark

   SCHEMA_VERSION: Version tag of a manifest.
   SUMMARY_SCHEMA_VERSION: Version tag of a summary.
   SUMMARY_FILENAME: File name of a summary.
   MIN_MANIFEST_SEEDS: Smallest number of seeds a manifest may list.
   BENCHMARK_TRACKS: Accepted tracks.
   BENCHMARK_METRICS: Accepted metrics.
   METHOD_ROLES: Accepted method roles.
   CONTROL_TOKENS: Accepted names of control methods.

.. constants:: koopman_graph.benchmark.schema

   MANIFEST_KEYS: Keys of a manifest.
   DATASET_REF_KEYS: Keys of its dataset entry.
   METHOD_SPEC_KEYS: Keys of a method entry.
   RATIO_SUM_ATOL: Tolerance when split fractions are checked to sum to one.
