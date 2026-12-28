Scope and limitations
=====================

KoopmanGraph models **dynamics on networks**: measurements at nodes, recorded over time, with
a graph that says who influences whom. It is a good fit when you want forecasts together with
modes, stability, or transfer to other networks. This page lists what would change your
decision to use it, and what to do in each case.

When to use something else
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Your problem
     - Better choice
   * - The state is one vector without a graph
     - `PyDMD <https://github.com/PyDMD/PyDMD>`_ (`paper
       <https://doi.org/10.21105/joss.00530>`__) for the DMD family, `PyKoopman
       <https://github.com/dynamicslab/pykoopman>`_ (`paper
       <https://doi.org/10.21105/joss.05881>`__) for Koopman operators with a scikit-learn
       interface, `kooplearn
       <https://github.com/Machine-Learning-Dynamical-Systems/kooplearn>`_ (`paper
       <https://doi.org/10.21105/joss.10342>`__) for learned evolution operators
   * - Molecular dynamics and Markov state models
     - `deeptime <https://github.com/deeptime-ml/deeptime>`_ (`paper
       <https://doi.org/10.1088/2632-2153/ac3de0>`__)
   * - You recorded the one network that you want to forecast, and need no other
     - Try plain DMD as well, :class:`~koopman_graph.baselines.DMDBaseline` or PyDMD. It can
       be more accurate, because it has separate coefficients for every pair of nodes
       (:doc:`benchmarks`)
   * - The best score on a traffic benchmark
     - `LibCity <https://github.com/LibCity/Bigscity-LibCity>`_ or `BasicTS
       <https://github.com/GestaltCogTeam/BasicTS>`_ with their tuned models. The ones in
       :mod:`koopman_graph.baselines.gnn` are small reimplementations for comparison
   * - Message passing on complexes, sheaves, or hypergraphs in general
     - `TopoModelX <https://github.com/pyt-team/TopoModelX>`_ and TopoNetX
   * - Proven error bounds on the spectrum of the underlying system
     - Methods with verified residuals in the large-data limit, such as `ResDMD
       <https://doi.org/10.1002/cpa.22125>`_. Here residuals come from finite data

Data
----

* **All nodes follow the same rules.** Every node shares the same matrices. If nodes come in
  known kinds, use ``GraphDMDBaseline(node_kinds=True)`` (:ref:`kinds`) or
  ``koopman="hetero_graph"``. If you know a constant that makes them differ, use
  :func:`~koopman_graph.graph_utils.scale_by_node`. Otherwise expect an average.
* **Discrete models assume equal time steps.** They warn when timestamps are uneven and then
  treat every step as equal. Use :class:`~koopman_graph.baselines.GraphRateBaseline`,
  ``dynamics_mode="continuous"``, or resample.
* **Scale your features.** Losses are squared errors in your units. ``fit`` warns if a channel
  is badly scaled, unless the data have masks;
  :class:`~koopman_graph.data.StandardScaler` fixes it. Compute statistics on the training part
  only.
* **One-way edges need a setting.** The default normalization assumes an undirected graph and
  graph operators warn in ``fit`` otherwise. Use ``koopman_adjacency="dual_random_walk"``. With
  ``"random_walk"``, a node listens to the nodes its edges point *to*, the opposite of PyTorch
  Geometric.
* **The number of nodes is fixed within a sequence.** For nodes that come and go, reserve rows
  and pass presence masks (:doc:`graph_dynamics`). Matching identities between data sets is up
  to you.
* **Missing readings count as zeros while a neural model trains**, which is the mean after
  scaling, and losses skip them. ``GraphDMDBaseline`` interpolates the gaps of neighbors in time.
  If a neighbor has no reading within 5 steps, or with ``correct_noise=True``, it leaves the row
  out. Frequent gaps still weaken
  the coupling it finds. Forecasts and scores start from the value you filled in. For long gaps
  use :class:`~koopman_graph.adaptation.KoopmanObserver`, also with delays. It does not
  support bilinear control. ``BayesianKoopmanUQ``, ``KoopmanMPC``, ``GraphKoopmanEnv``, and
  :class:`~koopman_graph.adaptation.JointStateTopologyObserver` do not support delays.
* **Nodes without a sensor cost their neighbors, too.** A least-squares fit can only use nodes whose
  neighbors all have readings (:ref:`data page <partly-recorded>`). With scattered sensors, or
  around large hubs, few are left, mostly nodes with few links. ``select_graph_dmd`` compares its
  settings on these few. It warns if none is left, or if other measured nodes have more than three
  times as many links, and may then ignore the graph. Neural models read zeros at nodes without a
  sensor and still train on their neighbors, so the coupling that they learn can be wrong.
  :meth:`~koopman_graph.data.GraphSnapshotSequence.part` does not support hyperedges or
  heterogeneous sequences.
* **Delay models need history.** Pass ``history=`` to ``predict``. Without it, neural, Hankel,
  and HAVOK models assume zeros, and ``GraphDMDBaseline`` repeats the first reading and warns.
  One such start can dominate an average error, so score with
  ``evaluate_forecast(..., history_len=...)``.
* **Few least-squares models use control inputs.** ``GraphDMDBaseline`` does, per node or common to
  all nodes, and :class:`~koopman_graph.baselines.DMDcBaseline` takes common ones. The others warn
  and ignore them. An input that follows from the state, as in feedback, cannot be separated from
  it.

Operators and spectra
---------------------

* **One linear operator cannot hold several destinations.** Under mild conditions a finite
  linear model with continuous observables cannot tell apart the equilibria or cycles of a
  system that has several (`Liu, Ozay, and Sontag, 2023
  <https://arxiv.org/abs/2312.17045>`_). Bistable chemistry and epidemics above the threshold
  are of this kind. Fit one operator per basin, or try ``koopman="switched"``.
* **Neighbor coupling is linear in the lifted state.** Products of neighboring states, as in
  coupled oscillators or infection, must come from the lift or are approximated. On Kuramoto
  oscillators the best relative squared error on unseen graphs is 0.26, against 0.003 or less
  on a linear network (:doc:`benchmarks`).
* **Good one-step forecasts do not determine eigenvalues.** The default loss adds the terms
  that do. With your own ``LossWeights`` and no forward or rollout term,
  :meth:`~koopman_graph.model.GraphKoopmanModel.spectrum` warns. Directions the data never
  excite stay arbitrary in any case: check residuals.
* **A per-node operator has no network modes.** ``koopman="pernode"`` is the default and
  returns ``latent_dim`` eigenvalues, the same for every node. Use ``"graph"`` for modes.
* **More layers do not widen the operator.** The linear step reaches one hop. ``fit`` warns when
  the encoder reaches farther; raise ``koopman_filter_degree`` if the dynamics need it.
* **A learned lift rarely beats a good dictionary.** On linear, epidemic, and traffic data least
  squares matched or beat it. On Kuramoto oscillators it beats a linear dictionary by about 40%
  and ties with a quadratic one. On the pendulums of the :doc:`quickstart` it beats linear and
  quadratic dictionaries by 35 to 45% in mean absolute error at 10 steps over five seeds, and a
  cubic one beats it. Train a lift when you cannot guess the terms, and compare on held-out
  data.
* **The graph does not always help.** Compare with ``filter_degree=0`` at the horizon you need, on
  held-out data, and ask for a clear margin. A lower error with the graph is *not evidence that
  nodes influence each other*: with noisy sensors and a common driver, such as the weather or the
  time of day, unconnected nodes help to predict each other too. In our simulations of such nodes
  the graph lowered the one-step error in most recordings, usually by less than 2%. Remove daily
  and weekly patterns first (:doc:`time_conditioning`). On six weeks
  of PEMS07 traffic flow no coupling improved on the sensors' own history. On one day of METR-LA
  speeds, with twelve lags, the graph lowered the root mean square error by 2 to 4%. The graph
  matters most when coupling drives the dynamics, or when you change the network.
* **Transfer to another network is not guaranteed.** On measured data, four of nine criteria that we had
  set beforehand failed. A rule for short car platoons forecast longer ones about as well as a rule
  fitted to them. But for five cars in another order it missed the mark on all three orders, mainly
  because of one drive with two to three times the usual time gaps. On electronic circuits, knowing the
  wiring lowered the error by a few percent on three networks and raised it on the fourth
  (:doc:`benchmarks`). Hold out a network of your own.
* **The form of the coupling matters.** An average over neighbors and a sum of differences are
  different models on graphs with unequal degrees. In `tutorial 57
  <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/57_grid_waves_unseen_network.ipynb>`_
  the wrong one raises the error from 0.005 to 0.37. Let
  :func:`~koopman_graph.baselines.select_graph_dmd` choose it.
* **Larger hubs can make a good model explode.** With ``adjacency="laplacian"`` or several hops, a
  node with more links than any training node can turn a decaying mode into a growing one. So can a
  hub of the training graphs that has no readings, because nothing constrains the model there.
  :class:`~koopman_graph.baselines.GraphDMDBaseline` warns before it forecasts, but it cannot see
  forecasts that stay bounded and are wrong, or errors that grow no faster than the recordings did,
  for which one jump is enough. With control inputs, it does not notice a hub without readings.
  Neural graph models have no such check; use ``"stable"`` for them.
* **Noise makes least-squares decay rates too fast.** More data do not help. Fit with
  ``correct_noise=True``, which also gives intervals (:doc:`spectral_diagnostics`). They assume
  the right terms, the right graph, and noise that is independent between snapshots.
* **Even sampling hides fast oscillations.** With fewer than two snapshots per cycle, a
  fast mode looks like a slow one, and nothing in evenly spaced data shows it. Timestamps
  that differ by a few percent do not help either.

Stability guarantees
--------------------

``koopman_parameterization="stable"`` keeps :math:`\rho(K_{\mathrm{eff}})` below
``koopman_max_spectral_radius``. The guarantee holds when both of these do:

* the operator is ``"pernode"`` or ``"graph"``;
* for ``"graph"``, edge weights are nonnegative, and the graph is undirected or
  ``koopman_adjacency`` is ``"random_walk"`` or ``"dual_random_walk"``.

In continuous time only ``"symmetric"`` is accepted, so one-way edges have no guarantee there.

The graph may have any size and may change at every step. With random-walk normalization or
several hops the bound is more conservative, so some stable networks cannot be represented.

It is a statement about the model, not about your system: it holds because you imposed it.
With a bound below or at 1, every long forecast settles to the same decoded state,
``decoder(0)``, whatever the start. That is wrong for epidemics that end at different sizes and
for systems with conserved totals. Use it for horizons over which the system has not settled.

It covers the latent linear step. It does not cover:

* **the decoder**, which may amplify a bounded latent state;
* **bilinear control**, where an input changes the operator;
* **transients**. A stable operator can grow before it decays (:doc:`spectral_diagnostics`).

Rounding is covered: the matrices are measured in double precision when they are assembled and
corrected if they would pass the bound.

All other parameterizations constrain each matrix separately, and the network can still be
unstable: with ``"lyapunov"`` matrices below 1, the combined radius can approach 2.
With ``"row_stochastic"`` and ``"doubly_stochastic"`` a graph operator always has an
eigenvalue of 2 or more, so use them per node only. ``"schur"``, ``"lyapunov"``, and
``"dissipative"`` exclude oscillation. On a rotation by 0.5 rad per step with modulus 0.98 they
leave a one-step error of 33 to 48%, however long you train.

``stability_certificate`` checks a finished operator on one graph. The default
``kind="gershgorin"`` proves stability if the margin is positive and proves nothing otherwise.
``kind="schur"`` computes the exact radius for :math:`Nd \le 4096`.

Densities
---------

* **Individuals must not influence each other** in :mod:`koopman_graph.density`. The check with
  a second recording may not notice weak interaction.
* **The grid blurs steady motion.** Learned speeds and turning rates come out low on coarse grids,
  by more than their standard errors. The report of a fit estimates by how much (:doc:`density`).
* **The ends of an axis are walls**, and nobody enters. If individuals leave the place you watch,
  make the grid longer than that place, or give them a category.
* **Standard errors need the number of individuals** if some are overlooked. Without it they rely on
  an estimate from the totals, which is rough with few snapshots.
* **Totals are ignored** unless you say that everybody was counted (``complete=True``). Without that, a
  fit cannot tell how fast individuals leave if they do so at the same rate everywhere.
* **Three to four axes are practical.** The number of cells is the product over all axes.

Diagnostics
-----------

* **Residuals need held-out data.** With fewer transitions than observables, any fit is exact.
  :func:`~koopman_graph.analysis.resdmd` then trusts no mode. In our tests it approved 0 of 80
  modes fitted to noise.
* **Granger scores and explanation masks are not causal.** A common driver produces the same
  score as a direct link. Only an experiment can tell.
* **Lyapunov exponents depend on settings.**
  :func:`~koopman_graph.statistics.largest_lyapunov_exponent` varies with delay, embedding, and
  fit range. Vary them before quoting a value.
* **Chaotic systems** lose pointwise accuracy after a short time. Compare long forecasts by
  their statistics (:mod:`koopman_graph.statistics`).

Uncertainty and control
-----------------------

* **Conformal intervals need enough recordings**: at least :math:`(1-\alpha)/\alpha`, so 9 for
  90% coverage. Fewer raise an error.
* **Coverage is an average** over recordings, not a promise for all nodes at once, and assumes
  that calibration and test recordings are exchangeable. Overlapping windows of one recording are not, and coverage
  can fall well below the target. If the system drifts, use ``method="adaptive"`` and call
  ``update`` with each outcome.
* **Intervals of nodes do not add up.** For the total of a network or a region use
  :class:`~koopman_graph.uq.JointForecastUQ`. From the fit alone, it takes the coefficients for
  exact and disturbances for independent from step to step. On PEMS07 traffic, 90% intervals of
  the total of 50 sensors contained 84 to 93% of the values, and 76 to 85% if the seasonal profile
  came from the same weeks as the fit (:ref:`how to avoid that <other-periods>`). On car platoons that the model had
  not seen, they contained 64 to 90% of the speeds of the last car. With ``calibrate`` on
  held-out data of the same network, intervals rest on measured errors.
* **Sensor noise is not always known.** If a model has more delays than needed, there are few data,
  or nodes forget their state within a step or two, noise of the readings cannot be told from other
  disturbances. ``noise_levels().problem`` says so. The observer then warns and takes the readings
  for exact, unless you pass ``observation_noise``. More recordings help. This is not always noticed: if nodes kept 5 to
  20% of their state per step, up to 7% of the fits in our tests stated too much noise with noisy
  sensors, and about 1% with exact ones. All sensors of a channel count as equally good.
* **An ensemble shows disagreement, not noise**, until you call ``calibrate_residuals`` on
  held-out data. Bayesian intervals cover the operator, not the encoder.
* **Noise levels of neural models are yours to choose.** ``GraphDMDBaseline`` estimates them,
  and :class:`~koopman_graph.adaptation.KoopmanObserver` uses what it found. For other models,
  the observer and :class:`~koopman_graph.uq.LatentGaussianKoopmanUQ` take them as inputs. ``dynamics_mode="stochastic"`` learns one Gaussian scale per latent coordinate, and
  ``predict`` returns the mean unless ``sample=True``.
* **Predictive control** needs a per-node operator in discrete time and inputs shared by all
  nodes, and it bounds and tracks the *average* over nodes. It carries no proof of closed-loop stability, also in its
  :class:`~koopman_graph.mpc.TubeKoopmanMPC` form.

Size limits
-----------

:math:`N` is the number of nodes and :math:`d` the latent dimension. Forecasting and training
are sparse and have no fixed limit. :doc:`matrix_free` gives alternatives.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Operation
     - Limit
   * - ``model.spectrum`` for a graph operator
     - Stores :math:`(Nd)^2` numbers: 0.13 GB at :math:`Nd = 4096`, 3.2 GB at 20 000 (single
       precision)
   * - Eigenvalue penalty
     - Exact to 2048 nodes for one normalization. Above that, a grid for undirected graphs,
       and none for directed ones. For typed, hypergraph, and two-way operators it is skipped
       above :math:`Nd = 4096`. It warns when it is skipped
   * - ``stability_certificate``
     - :math:`Nd \le 4096` (``"schur"``), :math:`Nd \le 64` (``"lyapunov"``)
   * - Rows of ``GraphDMDBaseline.fit``
     - None: large data are read in pieces. With ``correct_noise=True`` or for rates about 2 KB
       per node and step with 12 delays
   * - Growth check with ``node_kinds`` or ``edge_kinds``
     - Exact for :math:`Nd \le 1500`, above that an estimate
   * - Growth check of ``GraphDMDBaseline``
     - Exact if no more than 1024 nodes reach each other, so also on river-like graphs of any
       size. For larger undirected graphs slightly too high. For larger one-way groups, and
       ``"dual_random_walk"`` above :math:`Nd = 512`, an estimate. The growth of a disturbance is
       always an estimate
   * - Backward loss, continuous graph operators
     - A dense :math:`Nd \times Nd` inverse or exponential
   * - ``DiffConv`` layers, hypergraph filters, ``learn_topology``
     - A dense :math:`N \times N` matrix
   * - ``topology_head="dense_mlp"``
     - 64 nodes
   * - ``estimate_graphon``
     - 256 nodes
   * - ``koopman_symmetry="isotypic"``
     - 20 nodes

Two more facts about training. Without ``window_length``, one epoch is one optimizer step, so
the default 100 epochs are 100 steps. And :class:`~koopman_graph.data.NeighborWindowSampler`
biases the neighbor coupling if ``num_hops`` is smaller than the reach of encoder, rollout, and
decoder together. Automatic mixed precision works on CUDA only.

Saving and exporting
--------------------

* ``model.save`` rebuilds most built-in encoders and operators. It refuses classes of your own,
  ``E3EquivariantEncoder``, ``SeparableDictionaryEncoder``, continuous typed operators,
  ``GraphKoopmanOperator(adjacency="laplacian")``, switched and mixture operators with more
  than two matrices, and constraint decoders. Save ``state_dict()`` for those.
* ``export_inference_module`` freezes one graph and exports one step. It refuses controls,
  delays, node and edge kinds, physics observables, continuous time, typed graphs, hypergraphs, learned or predicted
  edges, and switched, mixture, or parametric operators.
* Load only checkpoints you trust, in particular ``legacy_pt`` files. See ``SECURITY.md``.

Little-used modules
-------------------

These have tests against known answers but little use on real data. Expect rough edges, and
validate them on a case you understand:

* :mod:`koopman_graph.hierarchical` (dropped nodes are only interpolated),
  :mod:`koopman_graph.probabilistic`, :mod:`koopman_graph.federated` (averages weights; adds no
  privacy guarantee), and :mod:`koopman_graph.robustness`;
* sheaf, cell-complex, simplicial, and geometric encoders, and
  :class:`~koopman_graph.operators.CochainKoopmanOperator`;
* ``koopman="hodge"``, ``"switched"``, ``"mixture"``, and ``"parametric"``, and
  :class:`~koopman_graph.operators.DriftDiffusionKoopman`;
* :class:`~koopman_graph.analysis.FiniteMemoryKoopman`,
  :class:`~koopman_graph.adaptation.JointStateTopologyObserver`, and
  :class:`~koopman_graph.baselines.GraphVAMPBaseline`.

What the tests cover
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - Tested
   * - CPU, Linux and macOS
     - On every change to the code. macOS leaves out the slow and multi-process tests
   * - Apple GPU
     - Training and analysis give the CPU result. Run by hand, not on every change
   * - NVIDIA GPU
     - The same tests exist, but the maintainers have no such machine to run them. Mixed
       precision is available there only and is therefore untested
   * - Several processes
     - Two processes on one computer give the result of one, with PyTorch, Lightning Fabric,
       the Lightning ``Trainer``, and Ray Train. So do two simulated nodes with PyTorch. Run by
       hand. A real cluster is untested
   * - ONNX files
     - Untested. Compare the output of a file from ``export_onnx`` with the model before you
       rely on it
   * - Windows
     - Untested

Included datasets are described with their own limits in :doc:`data`. The IEEE 118-bus and
cylinder-wake sets are simulations, not measurements.
