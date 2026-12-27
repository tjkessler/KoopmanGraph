Quickstart
==========

This page takes arrays of measurements on a network to a fitted, checked, and
saved model. You will fit a linear model in a fraction of a second, train a nonlinear one
in about ten seconds, score both against the simplest possible forecast, read the
oscillations they found, and apply them to a larger network they have never seen.

Allow 15 minutes. Run the blocks in order. The output shown comes from a laptop
CPU; numbers from the trained network differ slightly between machines.

A *Koopman model* describes nonlinear dynamics with a linear map. Instead of
forcing the state itself to advance linearly, it uses functions of the state,
called *observables*, that do: ``z[t+1] = K z[t]``. On a network, KoopmanGraph
splits ``K`` into one block for a node's own observables and one for a weighted
average over its neighbors. The same two blocks serve every node, so they also
apply to graphs of a different size. :doc:`concepts` explains the idea at leisure.

Start from arrays
-----------------

You need two arrays:

* ``features`` with shape ``(T, N, C)``: ``C`` measurements at ``N`` nodes, at
  ``T`` equally spaced times.
* ``edge_index`` with shape ``(2, E)``: one column per edge, source node on top,
  target node below. An undirected edge takes two columns, one per direction.

Here the system is a network of pendulums, each pulled toward the average angle of
its neighbors. Every node has an angle (rad) and an angular velocity (rad/s).
Swings start as large as 1.5 rad, so a linear model of these two variables can
only be approximate. With your own data, load your arrays instead of running this
block.

.. code-block:: python

   import numpy as np
   import torch
   from torch_geometric.utils import to_undirected


   def random_graph(num_nodes, seed):
       """Return a ring with random chords, every edge in both directions."""
       rng = np.random.default_rng(seed)
       ring = np.stack([np.arange(num_nodes), np.roll(np.arange(num_nodes), -1)])
       chords = rng.integers(0, num_nodes, (2, num_nodes // 2))
       chords = chords[:, chords[0] != chords[1]]
       edges = torch.from_numpy(np.concatenate([ring, chords], axis=1))
       return to_undirected(edges).numpy()


   def simulate(edge_index, num_steps, seed, dt=0.1, substeps=20):
       """Return angle and velocity with shape (num_steps, num_nodes, 2)."""
       source, target = edge_index
       degree = np.bincount(target)
       angle = np.random.default_rng(seed).uniform(-1.5, 1.5, len(degree))
       velocity = np.zeros(len(degree))
       states = []
       for _ in range(num_steps):
           states.append(np.stack([angle, velocity], axis=1))
           for _ in range(substeps):
               pull = np.bincount(target, angle[source] - angle[target]) / degree
               torque = -9.0 * np.sin(angle) - 0.02 * velocity + 4.0 * pull
               velocity = velocity + dt / substeps * torque
               angle = angle + dt / substeps * velocity
       return np.stack(states)


   edge_index = random_graph(20, seed=0)
   features = simulate(edge_index, num_steps=300, seed=0)
   print(features.shape, edge_index.shape)

.. code-block:: text

   (300, 20, 2) (2, 58)

Turn the arrays into a :class:`~koopman_graph.data.GraphSnapshotSequence`, the
container every model accepts:

.. code-block:: python

   from koopman_graph.data import GraphSnapshotSequence

   sequence = GraphSnapshotSequence.from_arrays(features, edge_index)
   print(sequence.num_timesteps, sequence.num_nodes, sequence.in_channels)

.. code-block:: text

   300 20 2

Missing readings, timestamps, inputs, and changing graphs are further arguments; the
:doc:`data page <data>` shows each of them. For a ready-made sequence, call
``koopman_graph.datasets.SyntheticDynamicGraphBenchmark.generate(seed=42)`` or
pick one from :ref:`the dataset table <dataset-table>`.

Split in time, then scale
-------------------------

:func:`~koopman_graph.data.scaled_temporal_split` cuts the sequence in time order
(70% training, 10% validation, 20% test). It computes the mean and standard
deviation on the training part only, so nothing about the later data leaks into
the model:

.. code-block:: python

   from koopman_graph.data import scaled_temporal_split

   split = scaled_temporal_split(sequence, per="channel")
   print(len(split.train), len(split.val), len(split.test))

.. code-block:: text

   210 30 60

``per="channel"`` keeps one mean and one standard deviation per measurement, so
the scaler also fits another network. The default, ``per="node"``, gives every
node its own. Use it when sensors have different normal levels and you will only
forecast those same nodes.

Fit by least squares first
--------------------------

:class:`~koopman_graph.baselines.GraphDMDBaseline` uses the measurements
themselves as observables and solves for ``K`` by least squares. This is dynamic
mode decomposition (DMD) with one operator shared by all nodes. ``adjacency`` says
how neighbors act; ``"random_walk"`` averages them, as in this system. The fit takes a
fraction of a second and tells you what a more flexible model has to beat:

.. code-block:: python

   from koopman_graph.baselines import GraphDMDBaseline
   from koopman_graph.metrics import evaluate_forecast

   baseline = GraphDMDBaseline(
       time_step=0.1, dictionary="linear", adjacency="random_walk"
   ).fit(split.train)
   result = evaluate_forecast(
       baseline, split.test, horizons=(1, 10, 30), scaler=split.scaler
   )
   print(result.summary())

.. code-block:: text

   horizon       MAE      RMSE      MAPE hold-last MAE MAE skill
         1    0.0259    0.0386    0.1346        0.3568     0.927
        10    0.1523    0.1990    1.2041        1.9047     0.920
        30    0.3825    0.5149    3.3213        1.3830     0.723

The evaluator forecasts from every possible starting snapshot in the test part.

* **horizon** counts snapshots. Thirty steps of 0.1 s are 3 s.
* **MAE** is the mean absolute error in the original units, because you passed the
  scaler.
* **hold-last MAE** is the error of assuming that nothing changes.
* **MAE skill** is ``1 - MAE / hold-last MAE``. One is perfect, zero is no better
  than hold-last, and negative is worse.
* **MAPE**, the relative error, means little for signals that cross zero.

This model is two 2-by-2 matrices: eight numbers for the whole network. The first
ten training snapshots already give a skill of 0.79 at 30 steps. Print the equations
with ``print(baseline.summary(["angle", "velocity"]))``.

If you do not know how neighbors act, or whether delays or other terms would help, let
held-out data decide. :func:`~koopman_graph.baselines.select_graph_dmd` tries combinations on
the training part and returns the best model:

.. code-block:: python

   from koopman_graph import select_graph_dmd

   choice = select_graph_dmd(split.train, horizon=30, time_step=0.1)
   print(choice)
   result = evaluate_forecast(
       choice.model,
       split.test,
       horizons=(1, 10, 30),
       scaler=split.scaler,
       history_len=choice.model.delays,
   )
   print([round(metrics.mae_skill, 3) for metrics in result.horizons])

.. code-block:: text

   chosen: adjacency='random_walk', filter_degree=3, delays=4, dictionary='affine', ridge=1e-08
   held-out error over 30 steps: 0.031 of the squared error of repeating the last value (3 folds, 120 settings)
   best without the graph: 0.08. A lower error with the graph helps forecasts, but does not show that nodes influence each other
   [0.994, 0.948, 0.765]

The search found the averaging by itself, and added delays and hops. The error falls by a factor
of ten at one step and by a sixth at 30 steps. ``history_len`` gives the model the earlier
snapshots that its delays need. The rest of this page keeps the simpler ``baseline``.

Train learned observables
-------------------------

:class:`~koopman_graph.model.GraphKoopmanModel` learns the observables. An
*encoder*, a graph neural network whose layers mix each node with its neighbors,
turns the two measurements into 16 observables per node. ``K`` advances them, and
a *decoder* turns them back into measurements:

.. code-block:: python

   from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel

   torch.manual_seed(0)  # fixes the initial weights
   model = GraphKoopmanModel(
       encoder=GNNEncoder(in_channels=2, hidden_channels=32, latent_dim=16),
       decoder=GNNDecoder(latent_dim=16, hidden_channels=32, out_channels=2),
       latent_dim=16,
       time_step=0.1,
       koopman="graph",
       koopman_parameterization="stable",
   )
   history = model.fit(
       split.train,
       validation_sequence=split.val,
       epochs=400,
       lr=1e-2,
       restore_best_weights=True,
   )
   result = evaluate_forecast(
       model, split.test, horizons=(1, 10, 30), scaler=split.scaler
   )
   print(result.summary())

.. code-block:: text

   horizon       MAE      RMSE      MAPE hold-last MAE MAE skill
         1    0.0246    0.0361    0.1954        0.3568     0.931
        10    0.0985    0.1485    0.6895        1.9047     0.948
        30    0.2514    0.3524    1.7684        1.3830     0.818

* ``koopman="graph"`` gives ``K`` its neighbor block. The default,
  ``"pernode"``, has only the block for a node's own observables.
* ``koopman_parameterization="stable"`` keeps every mode from growing, on any
  undirected graph, and still allows oscillation. Use it for long forecasts of
  systems that do not blow up.
* ``validation_sequence`` with ``restore_best_weights=True`` keeps the weights of
  the epoch with the lowest validation loss.

``fit`` prints a ``ReceptiveFieldMismatchWarning`` here: two encoder layers look
two edges away, ``K`` only one. That is fine for forecasting. To match them, use
``num_layers=1`` in the encoder and decoder, or ``koopman_filter_degree=2``.

The network cuts the error by more than a third at 10 and 30 steps, without being told
anything about pendulums. Over five seeds its errors at those horizons are 0.09 to 0.10
and 0.25 to 0.31.

Use what you know
-----------------

If you know something about the system, put it into the dictionary. A pendulum's restoring
force is odd in the angle, so the first missing terms are cubic. ``dictionary`` accepts any
function that returns the measurements followed by further observables:

.. code-block:: python

   def cubic(x):
       angle, velocity = x[..., :1], x[..., 1:]
       return torch.cat(
           [x, angle**3, angle**2 * velocity, angle * velocity**2, velocity**3], dim=-1
       )


   informed = GraphDMDBaseline(
       time_step=0.1, dictionary=cubic, adjacency="random_walk"
   ).fit(split.train)
   result = evaluate_forecast(
       informed, split.test, horizons=(1, 10, 30), scaler=split.scaler
   )
   print(result.summary())

.. code-block:: text

   horizon       MAE      RMSE      MAPE hold-last MAE MAE skill
         1    0.0022    0.0032    0.0152        0.3568     0.994
        10    0.0425    0.0654    0.2429        1.9047     0.978
        30    0.2525    0.3489    2.4251        1.3830     0.817

This fit takes a tenth of a second and beats the network at 1 and 10 steps. That is typical: in our
benchmarks a well-chosen dictionary matched or beat the trained models. Train a network when
you cannot guess the terms, or when you need a stability guarantee, and always compare on
held-out data.

Read the spectrum
-----------------

An eigenvalue of ``K`` describes one *mode*: a pattern over the network that
oscillates at one frequency and grows or decays at one rate. ``time_step=0.1``
said that snapshots are 0.1 s apart, so growth rates are per second and
frequencies are cycles per second (Hz). Had you given minutes, both would be per
minute.

.. code-block:: python

   spectrum = baseline.spectrum(split.train.edge_index, num_nodes=20)
   oscillating = spectrum.frequencies > 0  # eigenvalues come in pairs, +f and -f
   frequency = spectrum.frequencies[oscillating]
   growth = spectrum.growth_rates[oscillating]
   print(f"{len(frequency)} modes")
   print(f"frequency {frequency.min():.3f} to {frequency.max():.3f} Hz")
   print(f"growth    {growth.min():.4f} to {growth.max():.4f} per second")

.. code-block:: text

   20 modes
   frequency 0.420 to 0.616 Hz
   growth    -0.0182 to -0.0108 per second

* A frequency ``f`` means a period of ``1 / f``: here 1.6 to 2.4 s.
* A growth rate ``g`` means that the amplitude changes as ``exp(g t)``. At
  -0.0108 per second it halves in ``log(2) / 0.0108``, about 64 s. A positive rate
  means growth.

The simulation tells us the right answer for small swings: 0.477 to 0.646 Hz and
-0.010 per second. The fitted frequencies are a little lower because large swings
are slower, and a linear fit averages over all of them.

The trained model has 16 observables on each of 20 nodes, hence 320 eigenvalues.
Many of them describe nothing in the data. Check them on held-out snapshots with
:func:`~koopman_graph.analysis.spectral_residuals`, which asks whether each mode
advances the way its eigenvalue says:

.. code-block:: python

   from koopman_graph.analysis import spectral_residuals

   spectrum = model.spectrum(edge_index=split.train.edge_index, num_nodes=20)
   report = spectral_residuals(model, split.test, spectrum=spectrum, tolerance=0.05)
   passed = report.trustworthy_mask()
   print(f"{int(passed.sum())} of {len(passed)} eigenvalues pass")
   for index in torch.nonzero(passed & (spectrum.frequencies > 0)).flatten()[:4]:
       print(
           f"{spectrum.frequencies[index]:.3f} Hz, "
           f"growth {spectrum.growth_rates[index]:+.3f} per second"
       )

.. code-block:: text

   38 of 320 eigenvalues pass
   0.448 Hz, growth -0.011 per second
   0.632 Hz, growth -0.021 per second
   0.463 Hz, growth -0.021 per second
   0.630 Hz, growth -0.021 per second

The frequencies fall in the range found by least squares. The decay rates are too
fast, which is typical: frequencies are easier to learn than small decay rates.
See :doc:`spectral_diagnostics` for further checks.

Forecast a network it has not seen
----------------------------------

The training network has 20 nodes. This one has 60, with other edges:

.. code-block:: python

   new_edges = random_graph(60, seed=1)
   new_network = split.scaler.transform_sequence(
       GraphSnapshotSequence.from_arrays(
           simulate(new_edges, num_steps=60, seed=1), new_edges
       )
   )
   for name, fitted in (("least squares", baseline), ("trained", model)):
       result = evaluate_forecast(
           fitted, new_network, horizons=(1, 10, 30), scaler=split.scaler
       )
       skill = [round(metrics.mae_skill, 2) for metrics in result.horizons]
       print(f"{name}: skill {skill}")

.. code-block:: text

   least squares: skill [0.94, 0.94, 0.79]
   trained: skill [0.93, 0.95, 0.82]

Both do as well as on the training network, with no refitting. This works when the
nodes of the new network follow the same rule as the old ones.

To get the forecast itself, call ``predict`` and undo the scaling:

.. code-block:: python

   forecast = model.predict(new_network[0], steps=30)  # one graph per step
   values = split.scaler.inverse_transform(torch.stack([g.x for g in forecast]))
   print(values.shape)

.. code-block:: text

   torch.Size([30, 60, 2])

Save and load
-------------

A checkpoint holds the weights and the settings needed to rebuild the model. The
scaler is separate, so save it too:

.. code-block:: python

   from koopman_graph.data import StandardScaler

   model.save("pendulums.kgckpt")
   torch.save(split.scaler.state_dict(), "pendulums_scaler.pt")

   model = GraphKoopmanModel.load("pendulums.kgckpt")
   scaler = StandardScaler.from_state_dict(torch.load("pendulums_scaler.pt"))

If your data are different
--------------------------

The blocks below continue the example. They train briefly to show the calls; the
linked tutorials train properly.

Uneven sampling
~~~~~~~~~~~~~~~

Attach ``timestamps``. :class:`~koopman_graph.baselines.GraphRateBaseline` then fits rates of
change by least squares, and a neural model learns them with ``dynamics_mode="continuous"``.
Both can forecast at any time:

.. code-block:: python

   kept = np.sort(np.random.default_rng(0).choice(210, 120, replace=False))
   train_features = torch.stack([split.train[t].x for t in kept])
   uneven = GraphSnapshotSequence.from_arrays(
       train_features, edge_index, timestamps=0.1 * kept
   )
   continuous = GraphKoopmanModel(
       encoder=GNNEncoder(2, 32, 16),
       decoder=GNNDecoder(16, 32, 2),
       latent_dim=16,
       time_step=0.1,
       dynamics_mode="continuous",
       koopman_parameterization="stable",
   )
   continuous.fit(uneven, epochs=20)
   forecast = continuous.predict_at(uneven[0], query_times=[0.15, 0.37, 0.82])

   from koopman_graph.baselines import GraphRateBaseline

   rates = GraphRateBaseline(adjacency="random_walk", dictionary="quadratic").fit(uneven)
   forecast = rates.predict_at(uneven[0], query_times=[0.15, 0.37, 0.82])

Guide: :doc:`time_conditioning`. Tutorial: `12, irregular sampling
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/12_irregular_sampling_continuous_time.ipynb>`_.

Known inputs
~~~~~~~~~~~~

Store what you applied to the system as ``control_inputs`` and tell the model how
many there are. This epidemic has one input, the strength of contact reduction:

.. code-block:: python

   from koopman_graph.datasets import EpidemicNetworkBenchmark

   outbreak = EpidemicNetworkBenchmark.generate(
       expose_intervention_control=True, seed=0
   )
   controlled = GraphKoopmanModel(
       encoder=GNNEncoder(3, 32, 16),
       decoder=GNNDecoder(16, 32, 3),
       latent_dim=16,
       time_step=1.0,
       control_dim=1,
       control_mode="bilinear",  # the input changes how fast the state evolves
   )
   controlled.fit(outbreak, epochs=20)
   half_contacts = [torch.tensor([0.5])] * 10
   forecast = controlled.predict(outbreak[0], steps=10, controls=half_contacts)

Tutorials: `19, inputs
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/19_bilinear_control_koopman.ipynb>`_
and `31, model predictive control
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/31_koopman_mpc_control.ipynb>`_.

Forecast intervals
~~~~~~~~~~~~~~~~~~

:class:`~koopman_graph.uq.ConformalKoopmanUQ` measures the errors of a fitted model
on trajectories it was not trained on and turns them into bands. A 90% band needs at
least nine such trajectories:

.. code-block:: python

   from koopman_graph.uq import ConformalKoopmanUQ


   def episode(seed):
       values = simulate(edge_index, num_steps=31, seed=seed)
       return scaler.transform_sequence(
           GraphSnapshotSequence.from_arrays(values, edge_index)
       )


   intervals = ConformalKoopmanUQ(model, score="node_wise").calibrate(
       [episode(seed) for seed in range(100, 140)], steps=30, alpha=0.1
   )
   inside = []
   for seed in range(200, 240):
       truth = episode(seed)
       band = intervals.predict_interval(truth[0], steps=30, level=0.9)
       inside += [
           ((low.x <= x.x) & (x.x <= high.x)).float().mean()
           for low, x, high in zip(band.lower, list(truth)[1:], band.upper)
       ]
   print(f"{torch.stack(inside).mean():.2f} of the new values lie inside")

.. code-block:: text

   0.97 of the new values lie inside

The band covers both measurements of a node together, so it covers each one more
often than 90%.
Tutorial: `30, conformal intervals
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/30_conformal_uncertainty.ipynb>`_.

.. _quickstart-online:

Updating the model as data arrive
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Online adaptation keeps the observables and updates ``K`` after each new snapshot.
It needs the default operator, ``koopman="pernode"`` with the ``"dense"``
parameterization:

.. code-block:: python

   live = GraphKoopmanModel(
       encoder=GNNEncoder(2, 32, 16),
       decoder=GNNDecoder(16, 32, 2),
       latent_dim=16,
       time_step=0.1,
   )
   live.fit(split.train, epochs=100, lr=1e-2)
   live.enable_online_adaptation(forgetting_factor=0.99)
   for t in range(len(split.val) - 1):
       live.adapt_step(split.val[t], split.val[t + 1])

Tutorial: `13, online adaptation
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/13_online_adaptation_topology_shock.ipynb>`_.

Where to go next
----------------

* :doc:`data`: bring your own data, and the datasets you can load.
* :doc:`faq`: which operator to choose, what the warnings mean, what to do when a
  forecast blows up.
* :doc:`tutorials`: worked examples by topic.
* :doc:`cli`: train and forecast from a config file.
* :doc:`api`: every class and argument.
