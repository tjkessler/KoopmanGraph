Questions and problems
======================

Code on this page continues the :doc:`quickstart`: ``split``, ``baseline``,
``model``, and ``edge_index`` are defined there. Numbers without another source come
from its pendulum network.

Choosing a model
----------------

Least squares or a neural network?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fit :class:`~koopman_graph.baselines.GraphDMDBaseline` first, best with
:func:`~koopman_graph.baselines.select_graph_dmd`, which chooses its settings. It takes seconds
and gives the error to beat. Then train a
:class:`~koopman_graph.model.GraphKoopmanModel` and keep it only if it forecasts
held-out data better.

* Least squares recovers a linear network of its own form exactly. On 50 traffic sensors it
  reached 29.9 vehicles per five minutes, against 33.4 for the neural model.
* On large-amplitude pendulums the neural model cut the error by more than a third against
  a linear dictionary. A dictionary with cubic terms did better still.
* On Kuramoto oscillators the two tie, once the least-squares model gets quadratic
  terms (``dictionary="quadratic"``).

The traffic and Kuramoto results are in the `benchmarks folder
<https://github.com/tjkessler/KoopmanGraph/blob/main/benchmarks/README.md>`_.

Which operator should I choose?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Start with ``koopman="graph"``. It has one block for a node's own observables and one
for its neighbors, and it transfers well to new graphs. Choose another one for a
reason:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your system
     - Setting
   * - Neighbors influence each other, same rule at every node
     - ``koopman="graph"``
   * - Nodes evolve on their own; the graph only helps to describe their state
     - ``koopman="pernode"`` (the default)
   * - Irregular time steps
     - ``dynamics_mode="continuous"`` with either of the above, or
       :class:`~koopman_graph.baselines.GraphRateBaseline` without training
   * - Several kinds of nodes or links
     - :class:`~koopman_graph.baselines.GraphDMDBaseline` with ``node_kinds=True`` or
       ``edge_kinds=True`` (:ref:`kinds`), or ``koopman="hetero_graph"``
   * - Interactions among groups of nodes
     - ``koopman="hypergraph"``
   * - Dynamics that depend on a known parameter, such as temperature
     - ``koopman="parametric"``
   * - Distinct operating regimes
     - ``koopman="switched"``
   * - Slow drift over time
     - ``koopman="global_local"``, or :ref:`online adaptation <quickstart-online>`

:doc:`time_conditioning` covers the parametric and switched operators. The
:doc:`tutorials` show the others.

Which parameterization should I choose?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``koopman_parameterization="stable"`` when the real system does not grow without
bound. It guarantees that no mode grows, on any undirected graph, and still allows
oscillation. The default,
``"dense"``, has no restriction, so use it for systems that do grow, for short
forecasts, and for online adaptation. The modes ``"schur"``, ``"lyapunov"``, and
``"dissipative"`` are also stable but cannot oscillate; use them only for pure decay.

What settings should I start with?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The settings of our transfer benchmark are a reasonable start: ``latent_dim=16``,
``hidden_channels=32``, two layers, ``lr=3e-3``, 400 epochs, and
``max_grad_norm=1.0``. Pass a validation sequence and set
``restore_best_weights=True``.

Can I use it for traffic leaderboards?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No. Use `BasicTS <https://github.com/GestaltCogTeam/BasicTS>`_ or `LibCity
<https://github.com/LibCity/Bigscity-LibCity>`_, which reproduce the published models
with their splits and training schedules. The traffic models in
``koopman_graph.baselines.gnn`` are compact versions for side-by-side comparison on
your own data, and our traffic numbers cover 50 sensors, not the full network.

Data
----

How much data do I need?
~~~~~~~~~~~~~~~~~~~~~~~~

For least squares, often little, because every node at every step is one sample. On the
20-node pendulum network, ten snapshots gave as good a three-second forecast as 210
(skill 0.78 and 0.71). An ordinary matrix for the whole network, fitted by
:class:`~koopman_graph.baselines.DMDBaseline`, has 1,600 entries there and was worse than
hold-last at three seconds even with 210 snapshots. It can also be the other way round: on
Kuramoto oscillators, the large matrix was three times more accurate after 12 snapshots of a 15-node network (:doc:`benchmarks`).

A neural model needs more. In our transfer benchmark, eight 15-node graphs with 12
snapshots each were enough. Whatever the count, the recording should cover at least one
period of the slowest oscillation you care about.

Do I have to scale my data?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a neural model, yes. Call :func:`~koopman_graph.data.scaled_temporal_split`, which
splits first and scales with training statistics only. Pass its ``scaler`` to the
evaluator to get errors in the original units. Least squares does not depend on the
units of a measurement.

.. _faq-directed:

My graph is directed
~~~~~~~~~~~~~~~~~~~~

Set ``koopman_adjacency="dual_random_walk"`` (``adjacency=`` for
:class:`~koopman_graph.baselines.GraphDMDBaseline`). It learns one block for each
direction along the edges:

.. code-block:: python

   directed = GraphKoopmanModel(
       encoder=GNNEncoder(2, 32, 16),
       decoder=GNNDecoder(16, 32, 2),
       latent_dim=16,
       time_step=0.1,
       koopman="graph",
       koopman_adjacency="dual_random_walk",
       koopman_parameterization="stable",
   )

* ``"symmetric"``, the default, assumes undirected edges. If your edges are really
  undirected but listed once, call ``torch_geometric.utils.to_undirected``.
* ``"random_walk"`` averages over the nodes that a node's edges point *to*. If an edge
  means "source drives target", that is backwards: swap the two rows of
  ``edge_index`` or use ``"dual_random_walk"``.

Some readings are missing
~~~~~~~~~~~~~~~~~~~~~~~~~

Fill the gaps and mark them in ``observation_masks``. Neural models,
``GraphDMDBaseline``, and the evaluator then skip them; the other baselines warn and use the
fill. The :doc:`data page <data>` has the code. With a pandas table,
``GraphSnapshotSequence.from_frame`` does both.

Some nodes have no sensor at all
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Do not remove them from the graph. Their neighbors would seem to have fewer links than they have,
and the coupling comes out wrong without a warning. Pass ``allow_unrecorded=True`` to
``from_frame``, or use :meth:`~koopman_graph.data.GraphSnapshotSequence.part`. The
:ref:`data page <partly-recorded>` has an example.

I can only measure part of the state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give the model the last few snapshots. With only the angle of each pendulum, one
snapshot cannot say which way it is moving; two can:

.. code-block:: python

   angles = GraphSnapshotSequence.from_arrays(features[:, :, :1], edge_index)
   angle_split = scaled_temporal_split(angles, per="channel")
   for delays in (1, 2):
       fitted = GraphDMDBaseline(
           delays=delays, dictionary="linear", adjacency="random_walk"
       )
       fitted.fit(angle_split.train)
       result = evaluate_forecast(
           fitted, angle_split.test, horizons=(30,), history_len=2
       )
       print(f"{delays} snapshot(s): skill {result.mae_skill:.2f}")

.. code-block:: text

   1 snapshot(s): skill 0.29
   2 snapshot(s): skill 0.70

For the neural model, set ``n_delays`` and give the encoder ``n_delays`` times as many
input channels. Tutorial: `17, delay embedding
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/17_delay_embedding_partial_observability.ipynb>`_.

I do not know the graph
~~~~~~~~~~~~~~~~~~~~~~~

To forecast, use ``learn_topology="self_adaptive"``, which learns a graph during training.
Such a model works only for the nodes it was trained on. Do not read its adjacency matrix as
a map: it depends on the random start. To find the links, use
:func:`~koopman_graph.analysis.estimate_coupling_from_snapshots` with a long recording.
Tutorial: `28, adaptive topology
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/28_adaptive_topology_learning.ipynb>`_.
For a small network, :class:`~koopman_graph.baselines.DMDBaseline` needs no graph.

Can I train on several graphs?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes. Wrap the sequences in :class:`~koopman_graph.data.MultiTrajectory` and pass that to
``fit``. Scale them all with one scaler, using ``per="channel"``.

What stops a model from working on a new graph?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Anything tied to particular nodes: a scaler with ``per="node"``, a learned topology,
or node orbits (``koopman_auto_orbits``, ``koopman_symmetry``). Also check that the new
nodes follow the same rule and that their measurements lie in the range seen in training.

Reading results
---------------

What do growth rate and frequency mean?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both are per unit of time, in the unit of ``time_step``. A frequency ``f`` is ``f`` cycles per time unit; a
growth rate ``g`` multiplies the amplitude by ``exp(g)`` every time unit. The
:doc:`quickstart` works through an example. Oscillations faster than
``1 / (2 * time_step)`` cannot be seen in the data and appear at a wrong, lower
frequency.

Why does ``spectrum()`` warn?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``UnidentifiedSpectrumWarning`` means that the model was trained on one-step
prediction alone (``loss_weights=LossWeights()``). Many different ``K`` give the same
one-step predictions, so the eigenvalues are arbitrary. Leave ``loss_weights`` unset, or
include ``forward`` or ``rollout``, and train again.

A warning about the Nyquist frequency means that a mode changes sign almost every
step. Sample faster, or ignore that mode.

Which eigenvalues can I trust?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Those that pass :func:`~koopman_graph.analysis.spectral_residuals` on held-out data, as in
the quickstart. For a fixed set of observables, use
:func:`~koopman_graph.analysis.resdmd`. In our test on pure noise, these checks accepted
none of 80 modes.

Why are some eigenvalues exactly 1?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

They belong to the constant that ``dictionary="affine"`` (the default) and
``"quadratic"`` add. With the default ``adjacency="symmetric"`` there is usually one per
node. With random-walk couplings, or when all nodes have the same degree, only one equals 1,
and the others look like decaying modes but mean nothing. Before you read a spectrum,
subtract the mean and use ``dictionary="linear"``.

Why is the MAPE huge?
~~~~~~~~~~~~~~~~~~~~~

It divides by the true value. When the signal crosses zero, or was scaled, use MAE and
the skill against hold-last instead.

My results change from run to run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Call ``torch.manual_seed`` *before* you build the encoder and decoder: that is when the
initial weights are drawn. Report several seeds. In the transfer benchmark, five seeds
of one model ranged from 0.20 to 0.28 in relative error.

When something goes wrong
-------------------------

My forecast blows up
~~~~~~~~~~~~~~~~~~~~

Use ``koopman_parameterization="stable"``. Then look for the cause. Any eigenvalue with
magnitude above 1 grows at every step:

.. code-block:: python

   spectrum = model.spectrum(edge_index=split.train.edge_index, num_nodes=20)
   print(bool(spectrum.magnitudes.max() < 1))

.. code-block:: text

   True

With the default ``"dense"`` parameterization, the quickstart model has an eigenvalue of
magnitude 1.33. Its forecast is as good at 10 steps and useless at 30 (skill -18). Other
causes:

* You passed ``loss_weights=LossWeights()``. That trains one step only; leave it out.
* The data are not scaled.
* A least-squares fit with too few snapshots or too many delays. Delays that repeat the
  same information create spurious growing modes, above all when the data have little
  noise. On the quickstart data, ``delays=2`` needs ``ridge=1e-4`` instead of the default
  ``1e-8``.

My model is worse than hold-last
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check, in this order: does least squares beat hold-last? If not, one snapshot may not
determine the future; add delays. Is the training loss still falling? Train longer or
raise ``lr``. Is the validation loss rising while the training loss falls? Reduce
``latent_dim`` or add recordings. Is one step longer than the system's memory? Sample
faster.

The loss is NaN
~~~~~~~~~~~~~~~

``fit`` refuses NaN in the features, so the training diverged. Scale the data, lower
``lr``, and set ``max_grad_norm=1.0``.

What do the warnings mean?
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Warning
     - Meaning
     - What to do
   * - ``FeatureScaleWarning``
     - A measurement is far from mean 0 and standard deviation 1.
     - Use ``scaled_temporal_split``.
   * - ``GraphGrowthWarning``
     - Modes of the least-squares model grow on this graph much faster than on the training
       graphs, or than anything in the recordings.
     - Train on graphs with similar hubs, or pass the graph as ``target`` to
       ``select_graph_dmd``. If a hub of the training graphs has no readings, use
       ``adjacency="random_walk"``. Ignore it if you expect growth.
   * - ``FutureWarning`` about ``adjacency``
     - You did not say how neighbors act, and it matters on your graph.
     - Pass ``adjacency``, or use ``select_graph_dmd``.
   * - ``AsymmetricTopologyWarning``
     - One-way or learned edges with an operator that assumes undirected ones.
     - See :ref:`directed graphs <faq-directed>`.
   * - ``ReceptiveFieldMismatchWarning``
     - The encoder looks further along the graph than ``K``.
     - Nothing, for forecasting. Otherwise use fewer layers or a larger
       ``koopman_filter_degree``.
   * - ``UnidentifiedSpectrumWarning``
     - The training objective does not determine the eigenvalues.
     - Leave ``loss_weights`` unset.
   * - ``EigenvaluePenaltySkippedWarning``
     - The network is too large for the eigenvalue penalty of this operator.
     - Use ``koopman_parameterization="stable"``.
   * - ``TeachingCacheWarning``
     - You loaded a one-day sample in standardized units.
     - Build :ref:`the full history <full-traffic-data>` before you report errors.

Training is slow or runs out of memory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Time grows in proportion to nodes times snapshots. On one CPU core, an epoch over
10,000 nodes and 50 snapshots took 1.7 s. Slower cases, and what to do:

* **A long recording.** Set ``window_length`` (for example 24) and ``batch_size``. The
  model then takes many steps per epoch and holds less in memory.
* **Delays, inputs, missing readings, timestamps, or a graph that changes.** These train one
  snapshot at a time. Use fewer snapshots or a GPU.
* **Continuous time with** ``koopman="graph"``. It computes the exponential of a matrix
  over all nodes and observables. :class:`~koopman_graph.baselines.GraphRateBaseline` needs
  no training and does not store that matrix. Otherwise resample to equal steps and use the
  discrete model if the network has more than a few hundred nodes.
* **The spectrum of a large network.** It takes a few seconds for 1,000 nodes and grows
  with the cube of the node count. See :doc:`matrix_free` for the leading eigenvalues
  only.

``ImportError: cannot import name ... from 'koopman_graph'``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only the two models, ``select_graph_dmd``, encoders, decoders, operators, and sequence
containers live at the top level. Everything else is in a submodule:

.. code-block:: python

   from koopman_graph.adaptation import KoopmanObserver
   from koopman_graph.analysis import resdmd, spectral_residuals
   from koopman_graph.baselines import DMDBaseline, EDMDBaseline, GraphDMDBaseline
   from koopman_graph.data import StandardScaler, scaled_temporal_split
   from koopman_graph.metrics import evaluate_forecast, reference_forecasts
   from koopman_graph.mpc import KoopmanMPC
   from koopman_graph.training import LossWeights
   from koopman_graph.uq import ConformalKoopmanUQ, JointForecastUQ

The :doc:`api` lists every name with its module.

The install fails, or CUDA is not found
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

See :ref:`install-problems`.

My checkpoint does not load
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The error names the reason. The usual ones:

* **Unsupported format version.** The file was written by a release whose format is no
  longer read. Load it with that release, or train again.
* **A custom observable.** A function you passed as ``physics_lifting_fn`` is not stored.
  Pass it again: ``GraphKoopmanModel.load(path, physics_lifting_fn=...)``.

Open ``.pt`` files only from people you trust. They can run code when loaded; the default
format cannot.

Running it
----------

How do I use a GPU?
~~~~~~~~~~~~~~~~~~~

Pass ``device`` to ``fit``. Your data can stay on the CPU; ``predict`` and ``evaluate``
follow the model:

.. code-block:: python

   if torch.cuda.is_available():
       model.fit(split.train, epochs=400, device="cuda")

Forecasts come back on the GPU. Move them before you combine them with your data or plot
them: ``forecast[0].x.cpu()``.

On Apple silicon, use ``device="mps"``. PyTorch has no eigenvalue solver, matrix
exponential, or double precision there, so those steps run on the CPU, and continuous-time
models gain little. Small networks usually train faster on the CPU. Never join a CPU and an
``mps`` tensor with ``torch.cat``: PyTorch 2.13 then crashes Python without a message.

How do I use several GPUs?
~~~~~~~~~~~~~~~~~~~~~~~~~~

Call ``model.fit(..., strategy="ddp", window_length=...)`` in a script and start it with
``torchrun``; ``examples/scripts/ddp_fit_torchrun.py`` is a complete example. To train
independent models side by side instead, start one process per model.

How do I log training?
~~~~~~~~~~~~~~~~~~~~~~

``fit`` returns the loss history. To write it to a file as you train, pass a callback:

.. code-block:: python

   from koopman_graph.tracking import CsvFitLogger

   history = model.fit(split.train, epochs=5, callbacks=[CsvFitLogger("fit.csv")])

``TensorBoardFitLogger("runs/")`` works the same way (``pip install tensorboard``).
``examples/tracking/wandb_mlflow_callback.py`` has callbacks for Weights & Biases and
MLflow.

Where can I ask?
~~~~~~~~~~~~~~~~

* Questions about using the library: `GitHub Discussions
  <https://github.com/tjkessler/KoopmanGraph/discussions>`_.
* A crash or a wrong result: `bug report
  <https://github.com/tjkessler/KoopmanGraph/issues/new?template=bug_report.yml>`_, with a
  short script that shows it.
* A missing feature: `feature request
  <https://github.com/tjkessler/KoopmanGraph/issues/new?template=feature_request.yml>`_.
* A security problem: report it privately, as described in ``SECURITY.md``.
