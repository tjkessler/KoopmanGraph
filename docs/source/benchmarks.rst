Benchmarks
==========

Three experiments answer the questions most readers ask: does a model carry over to a
network it has never seen, does that hold for measured networks, and how does it compare with
simple alternatives on real data? Scripts, settings, seeds, and complete records are in
`benchmarks/ <https://github.com/tjkessler/KoopmanGraph/tree/main/benchmarks>`_.

**In short:** fit :class:`~koopman_graph.baselines.GraphDMDBaseline` first. It is exact on a
linear network of its own form and ties with the neural model on nonlinear oscillators. If you
only care about the network you recorded, fit plain DMD as well: on the oscillators it was
better. On traffic, least squares with twelve lags has the lowest error, and the graph does
not add to it. A neural lift needs the ``"stable"`` operator for long forecasts.

Networks not seen in training
-----------------------------

Every method is trained on eight random networks of 15 nodes with 12 snapshots each, and
tested on five networks of 60 nodes. The first system is linear, so its exact spectrum is
known. The second is a network of Kuramoto phase oscillators, which is nonlinear. Each
oscillator is observed as the cosine and sine of its phase, and every model also gets its
natural frequency, as a third feature that never changes. Errors count the cosine and sine
only.

.. figure:: _static/figures/transfer.png
   :alt: On unseen oscillator networks, the stable neural operator and quadratic least squares have the lowest forecast error. The unconstrained neural operator diverges.
   :width: 90%

   Kuramoto oscillators: median error over the five unseen networks and three seeds, with
   the range over seeds. At 1 a forecast is no better than predicting zero. The stable model
   stays below that for all 30 steps. Least squares passes it at step 21 with linear
   features and at step 27 with quadratic ones. The unconstrained model passes it at step 15
   and leaves the chart at step 20. The table below uses five seeds and averages over the
   networks.

.. list-table:: Relative squared forecast error over 20 steps, median (range) over five seeds
   :header-rows: 1

   * - Method
     - Linear network
     - Spectrum error
     - Kuramoto oscillators
   * - Neural, coupled, stable
     - 0.0024 (0.0016–0.0033)
     - 0.0025
     - 0.26 (0.20–0.28)
   * - Neural, coupled, unconstrained
     - 0.0030 (0.0017–0.0051)
     - 0.0019
     - 1.3 (0.76–2.3)
   * - Neural, no coupling in the operator
     - 0.049 (0.016–0.056)
     - 0.055
     - 0.67 (0.57–1.1)
   * - Neural, trained on one-step error
     - 1757 (513–4110)
     - 0.25
     - 3322 (650–23240)
   * - Least squares, quadratic features
     - 4e-15
     - 9e-9
     - 0.28 (0.24–0.30)
   * - Least squares, measurements only
     - 4e-15
     - 9e-9
     - 0.43 (0.41–0.48)
   * - Hold last value
     - 11
     - –
     - 2.1

"Spectrum error" is the mean distance from each exact eigenvalue to the nearest learned
one. It does not count spurious eigenvalues, of which the neural models have many: 960
eigenvalues for 120 exact ones. Training on one-step error alone gives forecasts that
explode and eigenvalues that are wrong; :doc:`concepts` explains why.

If you recorded the network itself
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An operator shared by all nodes is not always the best choice when you only care about one
network and have recorded it. Here every model is fitted to the first 12 snapshots of a
15-node network and forecasts the next nine.

.. list-table:: Relative squared error over 9 steps, median (range) over ten networks
   :header-rows: 1

   * - Method
     - Linear network
     - Kuramoto oscillators
   * - Plain DMD, one large matrix
     - 4.5e-4 (2e-4–8e-4)
     - 0.050 (0.005–0.24)
   * - Least squares with the graph, measurements only
     - 3e-15
     - 0.16 (0.06–0.39)
   * - Least squares with the graph, quadratic features
     - 1e-14
     - 0.15 (0.08–0.22)
   * - The same, fitted to eight other networks instead
     - 3e-15
     - 0.075 (0.03–0.19)

Where the dynamics have the form the operator assumes, as in the linear network, sharing is
exact. The oscillators do not have it. Plain DMD gives every pair of nodes its own
coefficients, which a shared operator cannot. This is not only because the oscillators turn at
different rates: when we gave all of them the same rate, plain DMD still had the lowest error.
So fit :class:`~koopman_graph.baselines.DMDBaseline` too if you do not need another network,
and compare on held-out snapshots.

.. code-block:: bash

   python benchmarks/network_transfer/run.py --quick   # a few seconds, smaller settings
   python benchmarks/network_transfer/run.py           # the table above, about ten minutes

Measured networks
-----------------

In simulated networks the rule is the same everywhere. We also fitted shared rules to measured data and
forecast networks that were held out, with criteria written down before each test. Four of nine
criteria failed, and five were met. Three of the five belong to the test of longer platoons, which
replaced a faulty one on largely the same recordings.

.. list-table:: Speed error of the last car over 30 s, in m/s
   :header-rows: 1

   * - Rule
     - Longer platoons
     - Order A
     - Order B
     - Order C
   * - Shared rule, fitted to other platoons
     - 0.77
     - 1.86
     - 1.71
     - 3.01
   * - The same, fitted to the test platoons
     - 0.79
     - 1.36
     - 1.08
     - 1.99
   * - The speed of the leader, shifted in time
     - 1.19
     - 2.08
     - 2.03
     - 2.05
   * - All cars read the leader
     - 1.05
     - 1.96
     - 1.45
     - 2.32
   * - Wrong order of the cars (median of five)
     - 1.14
     - 1.89
     - 1.67
     - 2.46
   * - Without the other cars
     - 1.71
     - 4.89
     - 3.86
     - 4.76

* **From short car platoons to longer ones the rule carries over.** Every car follows the one ahead,
  and the path of the leader is given. Fitted to 28 recordings of 3 to 7 cars, the shared rule
  forecasts 20 recordings of 9 to 11 cars 35% better than the shifted leader (95% interval 23 to 45%),
  27% better than a rule in which all cars read the leader (9 to 40%), and about as well as a rule
  fitted to the long platoons. Without 11 training recordings that may be later parts of longer
  platoons, these numbers are 28% and 20%. The ridge weight matters. The search chose 0.01
  rather than 1e-6 on training data. With all recordings, the leads are clear from 1e-4 to 0.1. Without the 11, they need at
  least 0.01, and with 1e-6 or less there is no lead.
* **To drives of five cars in another order it did not carry over as required.** The shared rule had to be
  20% better than the shifted leader on three orders. It was 11 and 16% better on two, and worse on
  the third. It did not clearly beat wrong orders of the cars either. In hindsight, the main reason is
  one drive in which all cars kept 2.4 to 3.5 s to the car ahead instead of 1.1
  to 1.3 s. No training drive showed such behavior, and the drive also misled the choice of the settings
  for the other orders.
* **On electronic circuits, knowing the wiring helps little.** 28 chaotic circuits in four wirings. A rule
  fitted to three wirings loses at most 9% on three of them against a rule fitted to the held-out
  wiring, and up to 22% on the fourth, over a quarter of a cycle. The true wiring lowers the error by at
  most 7% against wrong wiring, and raises it on the fourth network.
* **90% intervals from the fit** contained 90% of the values on longer platoons, and 64 to 75% in the other
  orders.

So test transfer on a network of your own that you hold out, as
:func:`~koopman_graph.baselines.select_graph_dmd` does, before you rely on it. The criteria, all
results, and the scripts are in `benchmarks/measured_networks
<https://github.com/tjkessler/KoopmanGraph/tree/main/benchmarks/measured_networks>`_. The data have to
be downloaded.

Traffic flow
------------

Fifty connected sensors of the public PEMS07 dataset over six weeks, split 6:2:2 in time.
From twelve five-minute readings, forecast the next twelve. Every trained model also
receives the weekly average of the training period. This is a subset of the dataset, so
the numbers are not comparable with published leaderboards.

.. figure:: _static/figures/traffic.png
   :alt: Mean absolute error of eight methods on PEMS07 traffic flow. Three least-squares models are lowest, with and without the graph.
   :width: 90%

   Error over the next hour. Black lines: standard deviation over three seeds, for the
   trained networks.

.. list-table:: Mean absolute error, vehicles per five minutes; mean ± standard deviation over three seeds
   :header-rows: 1

   * - Method
     - 15 min
     - 30 min
     - 60 min
     - Average over the hour
   * - Autoregression per sensor, no graph
     - 27.6
     - 29.6
     - 31.8
     - 29.6
   * - Autoregression shared by all sensors, no graph
     - 27.8
     - 29.9
     - 32.0
     - 29.8
   * - Graph Koopman operator, least squares, 12 delays
     - 28.0
     - 30.0
     - 32.1
     - 29.9
   * - STGCN, compact version, 40 epochs
     - 29.3
     - 31.0
     - 32.9
     - 31.0 ± 0.1
   * - Linear graph filter
     - 29.6
     - 31.5
     - 33.4
     - 31.4
   * - Graph Koopman operator, neural lift
     - 32.2
     - 33.6
     - 34.9
     - 33.4 ± 0.7
   * - Per-node Koopman operator, neural lift
     - 32.0
     - 33.7
     - 35.3
     - 33.5 ± 1.0
   * - Weekly average
     - 34.8
     - 34.8
     - 34.7
     - 34.9
   * - Hold last value
     - 38.5
     - 49.4
     - 71.9
     - 51.4

What stands out:

* **The graph does not help here.** Four kinds of coupling with one to three hops gave
  29.9 to 30.1, and none improved on a sensor's own history (29.8). Five minutes and one road
  segment are apparently too coarse for the neighbors to add news. Always fit
  ``filter_degree=0`` as a control.
* **The neural Koopman models lose to least squares** and beat the weekly average only
  slightly. The coupled and per-node versions cannot be told apart.
* **The season matters more than the model.** All learned rows see deviations from a weekly
  average. How much that helps, also with a short history, is in :doc:`time_conditioning`.
* **STGCN is a compact version**, :class:`~koopman_graph.baselines.gnn.STGCNBaseline`, with 21
  thousand parameters. Two of its three seeds were still improving near the limit of 40
  epochs, so longer training may lower its error.

.. code-block:: bash

   python benchmarks/pems07/run_pems07.py --quick
   python benchmarks/pems07/run_pems07.py --num-nodes 50 --days 42

Your own comparison
-------------------

:func:`~koopman_graph.metrics.evaluate_forecast` scores any model with a ``predict``
method at several horizons and reports the error of holding the last value next to it.
:func:`~koopman_graph.metrics.reference_forecasts` adds damped persistence, a seasonal
average, and a linear graph filter, scored on the same origins, targets, and masks.

Protocol records
----------------

``koopman-graph benchmark`` stores what an experiment consists of (dataset hash, seeds,
horizons, metrics, methods) in a manifest and checks later that nothing changed. It does
not train models or compute scores. The manifests in ``benchmarks/v0.15`` and
``benchmarks/v0.16`` are small examples.

.. code-block:: bash

   koopman-graph benchmark verify \
     --manifest benchmarks/v0.15/smoke_telemetry.yaml \
     --against benchmarks/v0.15/summaries/smoke_telemetry.json

From Python, use :class:`~koopman_graph.benchmark.ExperimentManifest` and
:mod:`koopman_graph.benchmark`. See :doc:`limitations` for the scope of these results.
