Contributor guide
=================

How the package is organized, what happens in a fit, and how to add an operator, an encoder,
or a dataset. To use the library you do not need this page. For setup, tests, and pull
requests, see `CONTRIBUTING.md
<https://github.com/tjkessler/KoopmanGraph/blob/main/CONTRIBUTING.md>`_.

The model in one picture
------------------------

:class:`~koopman_graph.model.GraphKoopmanModel` composes three modules:

.. math::

   x_t \;\xrightarrow{\ \text{encoder}\ }\; z_t
   \;\xrightarrow{\ \text{operator}\ }\; z_{t+1}
   \;\xrightarrow{\ \text{decoder}\ }\; \hat x_{t+1} .

Latent states are matrices :math:`Z` of shape ``(num_nodes, latent_dim)``, one row per node.
All code uses the **row convention** ``z_next = z @ K.T``, so ``K`` is the matrix that acts on
column vectors. The network operator is

.. math::

   K_{\mathrm{eff}} = I_N \otimes K_{\mathrm{self}} + \hat A \otimes K_{\mathrm{nbr}}

acting on ``z.reshape(-1)``. Least-squares baselines and neural models share the operator
classes, the containers, and the evaluator, so results are comparable.

Package map
-----------

From low to high level:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Module
     - Holds
   * - :mod:`koopman_graph.spectrum_types`, :mod:`koopman_graph.protocols`
     - Result types and typing protocols that everything may import
   * - :mod:`koopman_graph.graph_utils`, :mod:`koopman_graph.observables`
     - Adjacency and Laplacian products, propagation and rollout, known observables
   * - :mod:`koopman_graph.data`
     - Snapshot containers, windows, splits, scaling. :mod:`koopman_graph.datasets` builds on it
   * - :mod:`koopman_graph.operators`
     - Every operator, its parameterizations, spectra, and inverses
   * - :mod:`koopman_graph.nn`
     - Encoders, decoders, topology heads
   * - :mod:`koopman_graph.identification`
     - Closed-form solvers and their reports
   * - :mod:`koopman_graph.losses`, :mod:`koopman_graph.training`
     - Loss terms; the objective, epochs, and the fit loop
   * - :mod:`koopman_graph.model`, :mod:`koopman_graph.serialization`
     - The model, its operator factory, and checkpoints
   * - :mod:`koopman_graph.density`
     - Densities of many individuals on a grid: terms, rates, propagation, and their fit. It uses
       only the containers and the spectrum type
   * - :mod:`koopman_graph.baselines`, :mod:`koopman_graph.metrics`
     - Classical and neural baselines; forecast evaluation
   * - :mod:`koopman_graph.analysis`, :mod:`koopman_graph.statistics`
     - Modes, residuals, diagnostics; long-horizon statistics
   * - :mod:`koopman_graph.uq`, :mod:`koopman_graph.mpc`, :mod:`koopman_graph.adaptation`,
       :mod:`koopman_graph.env`
     - Uncertainty, control, filtering, reinforcement learning
   * - :mod:`koopman_graph.distributed`, :mod:`koopman_graph.tracking`,
       :mod:`koopman_graph.tuning`, :mod:`koopman_graph.export`, :mod:`koopman_graph.interop`,
       :mod:`koopman_graph.benchmark`, :mod:`koopman_graph.cli`
     - Tools around the model

Keep one level of packages. ``baselines.gnn``, ``datasets.reaction``, and
``datasets.molecular`` are the only nested ones.

**Public names.** A name is public if it is in the ``__all__`` of its package. The package root
exports only the core workflow (`Root exports`_); everything else is imported from its package.
A function or class with a leading underscore stays in its module, and a module with one
(``_linalg``, ``operators._cache``) is internal to the package.

How a fit runs
--------------

1. :meth:`~koopman_graph.model.GraphKoopmanModel.fit` checks the data and arguments, warns
   about one-way edges and badly scaled features, and calls
   :func:`~koopman_graph.training.run_fit_loop`. With ``strategy="ddp"`` it calls
   :func:`~koopman_graph.distributed.run_ddp_fit_loop` instead.
2. The loop moves the model to the device and copies the data there. The caller's data stay
   where they are.
3. It creates the optimizer. With ``identification=...`` the operator is left out of it and
   solved in closed form at the start of every epoch.
4. Each epoch is one step over all trajectories
   (:func:`~koopman_graph.training.train_one_epoch`) or one step per batch of windows
   (:func:`~koopman_graph.training.train_windowed_epoch`).
5. :func:`~koopman_graph.training.compute_training_loss` adds up the active terms. The defaults
   come from :func:`~koopman_graph.training.default_loss_weights`: one-step prediction,
   autoencoding, forward consistency, and a rollout of up to eight steps.
6. Validation, learning-rate schedule, best weights, callbacks, and early stopping follow.
   ``fit`` returns a :class:`~koopman_graph.training.FitHistory`.

For a fixed graph without inputs, masks, or timestamps, a plain encoder, and a per-node or graph
operator, step 5 evaluates all snapshots in one call on disjoint copies of the graph (``training/time_batching.py``). The
snapshot-by-snapshot path is the reference, and the two must agree. If you add an option that
changes the forward pass, make ``StaticTopologyBatch.build`` return ``None`` for it, or support
it there.

The operator contract
---------------------

An operator is a ``torch.nn.Module`` that satisfies
:class:`~koopman_graph.operators.KoopmanOperatorContract`:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Member
     - Meaning
   * - ``latent_dim``, ``control_dim``
     - Sizes. ``control_dim`` is 0 without inputs
   * - ``parameterization``
     - One of the names in :data:`~koopman_graph.operators.Parameterization`. ``"dense"`` makes
       the eigenvalue penalty use the eigenvalues of ``matrix``
   * - ``matrix``
     - The assembled ``d × d`` matrix: :math:`K` in discrete time, the generator :math:`L` in
       continuous time. For network operators it is the **self** term only
   * - ``advance(z, delta_t, ...)``
     - One step. Discrete operators ignore ``delta_t``
   * - ``inverse_advance(z, delta_t, ...)``
     - The step back. Raise an error if it cannot be computed, as
       :class:`~koopman_graph.operators.MixtureKoopmanOperator` does: its weights depend on
       the unknown previous state
   * - ``bound_metric()``
     - A cheap upper bound used for monitoring, not necessarily the spectral radius

Network operators also offer ``effective_matrix(edge_index, num_nodes)`` and
``spectrum(edge_index, num_nodes)``. Never report the spectrum of the self term as the spectrum
of the network. The forward step, the assembled matrix, the spectrum, and the inverse must
describe the same map; ``tests/known_answers/test_operators_exact.py`` checks this against
dense algebra.

Add an operator
---------------

Pass an instance to the model. No registration is needed:

.. code-block:: python

   import torch
   from torch import nn

   from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
   from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
   from koopman_graph.operators import KoopmanOperatorContract

   class DiagonalOperator(nn.Module):
       """One decay rate per latent coordinate."""

       control_dim = 0
       parameterization = "dense"

       def __init__(self, latent_dim):
           super().__init__()
           self.latent_dim = latent_dim
           self.raw = nn.Parameter(torch.full((latent_dim,), 2.0))

       @property
       def matrix(self):
           return torch.diag(torch.tanh(self.raw))

       def advance(self, z, delta_t=None, *, control=None, edge_index=None,
                   edge_weight=None):
           return z @ self.matrix.T

       def inverse_advance(self, z, delta_t=None, *, control=None, inverse_matrix=None,
                           edge_index=None, edge_weight=None):
           return z / torch.tanh(self.raw)

       def bound_metric(self):
           return torch.tanh(self.raw).abs().max()

   operator = DiagonalOperator(latent_dim=8)
   print(isinstance(operator, KoopmanOperatorContract))

   data = SyntheticDynamicGraphBenchmark.generate(num_nodes=10, num_timesteps=20, seed=0)
   features = data[0].x.shape[1]
   model = GraphKoopmanModel(
       GNNEncoder(features, 16, 8), GNNDecoder(8, 16, features),
       latent_dim=8, time_step=1.0, koopman=operator,
   )
   history = model.fit(data, epochs=5)
   print(history.loss[-1] < history.loss[0], len(model.spectrum().eigenvalues))

.. code-block:: text

   True
   True 8

Injected operators train, forecast, and give a spectrum. They cannot be saved with ``save``. To
make one a built-in ``koopman="..."`` kind:

1. add the name to :data:`~koopman_graph.operators.KoopmanKind` in ``operators/contract.py``;
2. parse and build it in ``model/factory.py`` (``parse_koopman_arg``, ``build_koopman``), and
   reject options it does not support instead of ignoring them;
3. add it to ``_SERIALIZABLE_KOOPMAN_TYPES`` and the config functions in ``serialization.py``;
4. decide what the eigenvalue penalty does with it in ``losses/regularization.py``;
5. add a test with a known answer: exact recovery of a system it can represent.

Add an encoder
--------------

An encoder is a module with a ``latent_dim`` attribute and the signature
``forward(x_or_data, edge_index=None, edge_weight=None)``. The first argument may be a ``Data``
snapshot; :func:`~koopman_graph.graph_utils.resolve_graph_inputs` unpacks either form. Return
latent states of shape ``(num_nodes, latent_dim)``. A decoder takes
``(z, edge_index, edge_weight)`` and returns features.

.. code-block:: python

   from koopman_graph.graph_utils import resolve_graph_inputs

   class NodeEncoder(nn.Module):
       """Lift each node on its own and keep its measurements."""

       def __init__(self, in_channels, latent_dim):
           super().__init__()
           self.latent_dim = latent_dim
           self.lift = nn.Linear(in_channels, latent_dim - in_channels)

       def forward(self, x_or_data, edge_index=None, edge_weight=None):
           x, _, _ = resolve_graph_inputs(x_or_data, edge_index, edge_weight)
           return torch.cat([x, torch.tanh(self.lift(x))], dim=-1)

   model = GraphKoopmanModel(
       NodeEncoder(features, 8), GNNDecoder(8, 16, features),
       latent_dim=8, time_step=1.0, koopman="graph",
   )
   history = model.fit(data, epochs=5)
   print(history.loss[-1] < history.loss[0])

.. code-block:: text

   True

An encoder must be able to pass a node's own signal through. Pure averaging layers cannot, so
the built-in ones subclass ``BaseGNNModule`` in ``nn/gnn.py``, which adds a linear map of the
node's own features to each layer. For checkpoints, add the pair to the type tables in
``serialization.py``.

Add a dataset
-------------

Simulated data get a class with ``generate(...)``, recorded data one with ``load_sequence`` and
``load_topology``. Both return the containers in :mod:`koopman_graph.data`. Take a ``seed`` and
default it to ``None``. Fit scalers on the training part only. Do not download without being
asked, and check files with ``verify_sha256`` in ``datasets/download.py``. Describe
source, units, license, and limits in :doc:`data`.

Import rules
------------

Tests enforce these. "At import" means when the module is loaded; a function may still import
what it needs when it runs.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Module
     - Must not import
   * - ``data``
     - ``nn``
   * - ``operators``
     - ``analysis``
   * - ``graph_utils.topology``
     - ``nn``, ``operators``, ``analysis``, ``model``, ``uq``
   * - ``identification``
     - ``training``, ``model``, ``adaptation``
   * - ``training``, ``model``
     - ``identification`` at import
   * - ``training``
     - ``tracking``, ``tuning``, Lightning
   * - ``model``
     - Lightning, Ray
   * - ``benchmark``
     - ``training``, ``model``
   * - ``uq``
     - ``model.inference``
   * - Any package
     - ``cli``; ``benchmark``, except inside ``cli`` handlers
   * - ``import koopman_graph``
     - SciPy, Cantera, or torchdiffeq, even when installed

Optional dependencies are imported inside the function that needs them, and the error names the
extra to install. Some leaf modules have their own check, for example that
``operators/linear.py`` does not import the model; look for ``does_not_import`` in ``tests/``.

Caches
------

Caches may only save time, never change a result. Compare **contents**, not object identity or
memory address: a freed tensor's address is reused, and writes through ``param.data`` leave
PyTorch's version counter unchanged. ``operators/_cache.py`` has the tools:

* ``MatrixCache`` holds a matrix assembled from parameters. It returns nothing if a parameter
  changed, or if the stored matrix has no gradient but one is needed.
* ``BoundedCache`` is a short list of entries, for example per graph. Compare its keys with
  ``is_same_content``.

Both copy and pickle as empty. Never put cached tensors into ``state_dict``.

Checkpoints and compatibility
-----------------------------

``model.save`` writes a directory or a ``.kgckpt`` file with ``meta.json``, ``config.json``, and
``model.safetensors``. ``format="legacy_pt"`` writes one pickle file.

* The schema version is ``FORMAT_VERSION`` in :mod:`koopman_graph.serialization`, separate from
  the package version. Loaders reject other versions and incomplete configs.
* New config keys must be optional. A missing key means the old behavior.
* A change that old files cannot express needs a new version and a migration in
  ``_migrate_config``.
* Defaults may change between minor releases before 1.0. Record each change, with the setting
  that restores the old behavior, in the changelog. Renamed modules get no aliases.

Conventions
-----------

* **Devices.** ``fit`` moves the model. ``predict``, ``evaluate``, and ``spectrum`` move their
  inputs to the model.
* **Linear algebra.** Call ``eig``, ``eigvals``, and ``matrix_exp`` through
  ``koopman_graph._linalg``. Apple GPUs lack them, and the wrappers fall back to the CPU.
* **Results** are frozen dataclasses with named fields.
* **Unsupported combinations raise.** A silent no-op is a bug. If a penalty or check cannot run,
  warn and say what to use.
* **Known answers.** Every numerical feature needs a test against a system whose answer is known
  (``tests/known_answers/``). Tests of shapes alone have let wrong numbers pass.

Root exports
------------

``koopman_graph.__all__`` holds exactly these names. Changing the list is a breaking change.

* Models and data: ``GraphDMDBaseline``, ``select_graph_dmd``, ``GraphKoopmanModel``,
  ``GraphSnapshotSequence``, ``MultiTrajectory``
* Encoders: ``GNNEncoder``, ``GATEncoder``, ``SAGEEncoder``, ``DiffConvEncoder``,
  ``GraphTransformerEncoder``, ``HypergraphEncoder``, ``SimplicialEncoder``,
  ``SheafGNNEncoder``, ``CellComplexGNNEncoder``, ``InvariantGeometryEncoder``,
  ``E3EquivariantEncoder``, ``RelGraphEncoder``, ``DelayEmbeddingEncoder``
* Decoders: ``GNNDecoder``, ``GATDecoder``, ``SAGEDecoder``, ``DiffConvDecoder``,
  ``GraphTransformerDecoder``, ``HypergraphDecoder``, ``SimplicialDecoder``,
  ``SheafGNNDecoder``, ``CellComplexGNNDecoder``, ``RelGraphDecoder``
* Operators: ``KoopmanOperator``, ``GraphKoopmanOperator``, ``HypergraphKoopmanOperator``,
  ``GlobalLocalKoopmanOperator``, ``ContinuousKoopmanOperator``,
  ``ContinuousGraphKoopmanOperator``
* Spectra and callbacks: ``KoopmanSpectrum``, ``compute_spectrum``, ``FitCallback``,
  ``NoOpFitCallback``
* ``__version__``
