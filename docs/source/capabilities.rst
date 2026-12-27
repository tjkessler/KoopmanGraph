What you can do
===============

Find your task, then open the tutorial in the last column. Whatever the task, start with
:func:`~koopman_graph.baselines.select_graph_dmd`. It fits
:class:`~koopman_graph.baselines.GraphDMDBaseline` with settings chosen on held-out data in a few
seconds, and tells you whether a neural model earns its cost. New to the ideas? Read :doc:`concepts`.

Forecast a network
------------------

Give the library snapshots of node measurements and the edges; get forecasts for any
horizon. Always compare with holding the last value, which
:func:`~koopman_graph.metrics.evaluate_forecast` reports by default.

.. list-table::
   :header-rows: 1
   :widths: 25 37 28 10

   * - Option
     - What it does
     - Use it when
     - Tutorial
   * - :class:`~koopman_graph.baselines.GraphDMDBaseline`
     - One least-squares operator shared by all nodes
     - First, always
     - `01 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/01_synthetic_graph.ipynb>`__
   * - :func:`~koopman_graph.baselines.select_graph_dmd`
     - Chooses coupling, hops, delays, and terms on recordings it holds out, and avoids settings
       that explode on your target graph
     - You do not know the right settings
     - :doc:`identification`
   * - ``node_kinds=True``, ``edge_kinds=True``
     - One least-squares rule per known kind of node or edge
     - Generators and loads, lines and transformers, or different cars differ
     - :ref:`kinds`
   * - :class:`~koopman_graph.baselines.DMDBaseline`
     - One large matrix with a coefficient for every pair of nodes, without the graph
     - You recorded the network and need no other
     - `03 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/03_traffic_network.ipynb>`__
   * - :class:`~koopman_graph.model.GraphKoopmanModel`
     - Learns the lift with graph neural networks
     - Least squares leaves structure in the error
     - `05 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/05_custom_data.ipynb>`__
   * - ``delays=`` / ``n_delays=``
     - Stacks recent readings at each node
     - Part of the state is not measured
     - `17 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/17_delay_embedding_partial_observability.ipynb>`__
   * - :class:`~koopman_graph.baselines.GraphRateBaseline`
     - Fits rates of change by least squares
     - Time steps are uneven, or you want rates per unit of time
     - :doc:`time_conditioning`
   * - :class:`~koopman_graph.data.SeasonalProfile`
     - Removes the usual daily or weekly course of each node
     - Readings follow the clock
     - :doc:`time_conditioning`
   * - ``dynamics_mode="continuous"``
     - Learns rates of change with a neural model
     - Time steps are uneven
     - `12 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/12_irregular_sampling_continuous_time.ipynb>`__
   * - :func:`~koopman_graph.metrics.reference_forecasts`
     - Persistence, seasonal averages, linear filter
     - You report a result
     - `03 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/03_traffic_network.ipynb>`__
   * - :mod:`koopman_graph.baselines.gnn`
     - Compact STGCN, DCRNN, Graph WaveNet, and others
     - You want a neural comparison
     - `42 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/42_traffic_teaching_baselines.ipynb>`__

Forecast a crowd from counts
----------------------------

If your data say how many individuals are in each place, but not who is who, describe them by a
density. You write down how one individual moves, and
:class:`~koopman_graph.density.DensityModel` learns the coefficients from the counts, with
standard errors. It forecasts on maps it has not seen and tells the chance to reach a goal from
every place. Read :doc:`density`, and see it at work in `tutorial 58 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/58_lost_at_sea.ipynb>`_, which follows 28,800 bath
toys across the Pacific.

Choose the operator
-------------------

The operator is the linear step between lifted states :math:`z_i`. The default gives every
node the same matrix and leaves all coupling to the encoder. Use ``"graph"`` when you want
modes of the network or transfer between networks.

.. list-table:: Operator kinds: ``GraphKoopmanModel(..., koopman=...)``
   :header-rows: 1
   :widths: 20 42 38

   * - ``koopman=``
     - One step
     - Use it when
   * - ``"pernode"`` (default)
     - :math:`z_i \mapsto K z_i`
     - Nodes evolve alike and coupling is weak
   * - ``"graph"``
     - :math:`z_i \mapsto K_{\mathrm{self}} z_i + \sum_j \hat A_{ij} K_{\mathrm{nbr}} z_j`
     - Neighbors drive each other
   * - ``"hetero_graph"``
     - One :math:`K_{\mathrm{nbr}}` per edge type, one :math:`K_{\mathrm{self}}` per node type
     - Nodes or edges come in kinds (`39 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/39_heterogeneous_relational_koopman.ipynb>`__)
   * - ``"hypergraph"``
     - Coupling through shared hyperedges
     - Interactions involve groups (`27 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/27_hypergraph_koopman.ipynb>`__)
   * - ``"hodge"``
     - Graph Laplacian in place of :math:`\hat A`
     - Coupling acts on differences
   * - ``"parametric"``
     - :math:`K(\mu) = \sum_j \alpha_j(\mu) K_j`
     - A known condition :math:`\mu` changes the rules (:doc:`time_conditioning`)
   * - ``"switched"``, ``"mixture"``
     - Picks or blends two operators from the current state
     - There are distinct regimes
   * - ``"global_local"``
     - :math:`K` plus a correction from the last four states
     - Dynamics drift (`33 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/33_nonstationary_global_local.ipynb>`__)

``"pernode"``, ``"graph"``, and ``"hetero_graph"`` also run in continuous time and with
learned process noise (``dynamics_mode="stochastic"``). The others are discrete.

The lift is an encoder with a matching decoder. ``SAGEEncoder``, ``GNNEncoder``,
``GATEncoder``, and ``GraphTransformerEncoder`` are interchangeable, and ``DiffConvEncoder``
follows directed edges. ``"hetero_graph"`` needs ``RelGraphEncoder``, and ``"hypergraph"``
is meant for ``HypergraphEncoder``.

Keep forecasts stable
---------------------

Set ``koopman_parameterization``. Use ``"stable"`` for long horizons. In the table,
:math:`r` is ``koopman_max_spectral_radius`` (default 1), :math:`\rho` the largest eigenvalue
modulus, and statements are for discrete time.

.. list-table:: Parameterizations and their guarantees
   :header-rows: 1
   :widths: 22 37 13 28

   * - Value
     - Each matrix
     - Oscillation
     - Whole network
   * - ``"dense"`` (default)
     - No constraint
     - yes
     - no
   * - ``"stable"``
     - :math:`\rho(K) < r`; covers every such matrix
     - yes
     - :math:`\rho < r` on every undirected graph
   * - ``"odo"``
     - :math:`\lVert K \rVert_2 \le r`
     - yes
     - no
   * - ``"schur"``, ``"lyapunov"``
     - :math:`\rho(K) < r`
     - no
     - no
   * - ``"dissipative"``
     - Symmetric, eigenvalues between 0 and 1
     - no
     - no
   * - ``"row_stochastic"``, ``"doubly_stochastic"``
     - Each output is an average of the inputs; the second also keeps their sum
     - yes
     - no: use with ``"pernode"``
   * - ``"symplectic"``
     - Eigenvalues come in pairs :math:`\lambda, 1/\lambda`: no damping
     - yes
     - no

``"stable"`` works for per-node and pairwise graph operators; :doc:`limitations` lists its
conditions. In continuous time the guarantee becomes :math:`\operatorname{Re}\lambda < 0`,
``"odo"`` guarantees nothing, and the last two rows do not exist. Continuous per-node
operators add ``"auxiliary_spectral"``, whose rates depend on the state (`20 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/20_continuous_spectrum_auxiliary_network.ipynb>`__).
Tutorials: `11 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/11_long_horizon_stability.ipynb>`__, `08 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/08_loss_stability.ipynb>`__.

Find modes and check them
-------------------------

``model.spectrum(...)`` returns eigenvalues, growth rates, frequencies, and damping ratios, and
``spectrum.participation(num_nodes)`` the share of each node in each mode. To report a decay rate,
fit ``GraphDMDBaseline(correct_noise=True)`` and call ``mode_intervals``, which adds confidence
intervals. Before you interpret one, test its residual on held-out data: :doc:`spectral_diagnostics`.

.. list-table::
   :header-rows: 1
   :widths: 33 57 10

   * - Tool in :mod:`koopman_graph.analysis`
     - Answers
     - Tutorial
   * - ``resdmd``, ``spectral_residuals``
     - Which modes are real?
     - `40 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/40_resdmd_pseudospectra.ipynb>`__
   * - ``decode_mode_shapes``
     - What does a mode look like on the network?
     - –
   * - ``graph_dispersion``
     - How fast do smooth and rough patterns decay?
     - –
   * - ``koopman_spectral_clustering``
     - Which nodes move together?
     - `36 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/36_koopman_spectral_clustering.ipynb>`__
   * - ``dynamical_similarity``, ``detect_anomaly``
     - Have the dynamics changed?
     - `16 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/16_spectral_similarity_anomalies.ipynb>`__
   * - ``monitor_critical_transition``
     - Is the system losing stability? (:doc:`criticality`)
     - `54 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/54_criticality_monitor.ipynb>`__

Control and estimate
--------------------

``GraphDMDBaseline`` fits the inputs in your data by itself, and
``model.state_space(graph)`` returns the matrices of the network for packages such as
python-control. In a neural model, set ``control_dim`` to add inputs, and
``control_mode="bilinear"`` if inputs change the dynamics rather than shift the state (`19 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/19_bilinear_control_koopman.ipynb>`__).
Each node can have its own inputs. In continuous time they are integrated exactly over the
interval, also through the network.

.. list-table::
   :header-rows: 1
   :widths: 40 50 10

   * - Class
     - What it does
     - Tutorial
   * - :class:`~koopman_graph.mpc.KoopmanMPC`
     - Predictive control with input and output bounds (per-node operator)
     - `31 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/31_koopman_mpc_control.ipynb>`__
   * - :class:`~koopman_graph.env.GraphKoopmanEnv`
     - Gymnasium environment for reinforcement learning
     - `15 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/15_closed_loop_voltage_control_rl.ipynb>`__
   * - :class:`~koopman_graph.adaptation.KoopmanObserver`
     - Kalman filter for noisy or missing readings, also for models with delays. Takes the noise
       levels from the fit of ``GraphDMDBaseline``
     - `25 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/25_kalman_koopman_state_estimation.ipynb>`__
   * - :class:`~koopman_graph.adaptation.RecursiveKoopmanAdapter`
     - Updates the operator as data arrive
     - `13 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/13_online_adaptation_topology_shock.ipynb>`__

Quantify uncertainty
--------------------

.. list-table::
   :header-rows: 1
   :widths: 38 52 10

   * - Class in :mod:`koopman_graph.uq`
     - Use it when
     - Tutorial
   * - ``ConformalKoopmanUQ``
     - You need intervals with a stated coverage and have calibration recordings
     - `30 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/30_conformal_uncertainty.ipynb>`__
   * - ``JointForecastUQ``
     - You need intervals for the total of a network or region, or for a least-squares model
       without further data
     - Below
   * - ``EnsembleGraphKoopmanModel``
     - You can train several models
     - `21 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/21_uncertainty_quantification.ipynb>`__
   * - ``LatentGaussianKoopmanUQ``
     - You know the noise levels
     - `21 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/21_uncertainty_quantification.ipynb>`__
   * - ``BayesianKoopmanUQ``
     - You want the uncertainty of the operator itself
     - –

If the weather or another common cause moves all nodes, their errors add up in a total. Intervals
that treat nodes as independent are then far too narrow. On PEMS07 traffic, such 90% intervals of
the total of 50 sensors contained 55 to 69% of the values, and with common errors 84 to 93%
(:ref:`if the seasonal profile comes from other weeks than those of the fit <other-periods>`).
:class:`~koopman_graph.uq.JointForecastUQ` keeps track of common errors:

.. code-block:: python

   import torch
   from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence
   from koopman_graph.uq import JointForecastUQ

   generator = torch.Generator().manual_seed(0)
   first = torch.arange(20)
   after = (first + 1) % 20
   ring = torch.stack([torch.cat([first, after]), torch.cat([after, first])])
   x = torch.zeros(1500, 20, 1)
   for t in range(1499):
       weather, own = torch.randn(1, 1, generator=generator), torch.randn(20, 1, generator=generator)
       x[t + 1] = 0.9 * x[t] + 0.5 * weather + own
   data = GraphSnapshotSequence.from_arrays(x, ring)

   model = GraphDMDBaseline(adjacency="random_walk").fit(data.slice(0, 1000))
   print(model.noise_levels())
   north = torch.zeros(20)
   north[:8] = 1.0  # the first eight nodes, in the order of the data
   total = JointForecastUQ(model).predict_sum(
       data[1000], steps=5, weights=torch.stack([torch.ones(20), north]), level=0.9
   )
   for name, low, high in zip(("all", "north"), total.lower[-1, :, 0], total.upper[-1, :, 0]):
       print(f"{name} after 5 steps: between {low:.0f} and {high:.0f}")

.. code-block:: text

     x0: 1.13 per step, 21% of its variance common to all nodes; readings below 0.25
   all after 5 steps: between -26 and 43
   north after 5 steps: between -15 and 16

``weights`` selects regions, one row per region with a weight for each node, in the order of the
nodes (``sequence.entity_ids`` for data from a table). If you have recordings of the same network that
were not used for the fit, call ``calibrate`` first: the intervals then rest on measured errors, and
work for any model with ``predict``.

Work with unusual graphs
------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 50 20

   * - Your graph
     - Use
     - More
   * - Edges change
     - ``allow_dynamic_topology=True``, ``future_topologies``
     - :doc:`graph_dynamics`
   * - Nodes join or leave
     - ``allow_node_churn=True`` with presence masks
     - `41 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/41_node_churn_presence_masks.ipynb>`__
   * - Edges have a direction
     - ``koopman_adjacency="dual_random_walk"``
     - `04 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/04_grid_attention.ipynb>`__
   * - Edges are unknown
     - ``learn_topology="self_adaptive"``
     - `28 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/28_adaptive_topology_learning.ipynb>`__
   * - It is symmetric
     - ``koopman_auto_orbits=True`` ties equivalent nodes
     - `35 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/35_symmetry_adapted_operator.ipynb>`__
   * - Its size differs from the training graphs
     - ``koopman="graph"`` or ``GraphDMDBaseline``
     - :doc:`graphon`
   * - It has thousands of nodes
     - Windows, subgraphs, matrix-free spectra
     - :doc:`matrix_free`

Build in what you know
----------------------

``physics_preset="graph_laplacian"`` adds known observables to the latent state, and
``ExtraLosses`` adds a known equation to the training loss (`14 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/14_physics_informed_advection.ipynb>`__).
:class:`~koopman_graph.nn.MassConservingDecoder`,
:class:`~koopman_graph.nn.LinearConservingDecoder`, and
:class:`~koopman_graph.nn.PositivityDecoder` enforce totals, linear balances, or signs exactly
in every forecast.

Train, save, and automate
-------------------------

``fit`` handles windows, schedules, early stopping, and validation (`10 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/10_advanced_training.ipynb>`__). ``model.save``
writes a ``safetensors`` checkpoint. :func:`~koopman_graph.export.export_inference_module`
exports a one-step predictor for one fixed graph. Several GPUs:
:mod:`koopman_graph.distributed`. Logging: :mod:`koopman_graph.tracking`. Without Python code:
:doc:`cli`.

Specialized tools
-----------------

These work and are tested, but few people have used them on real problems.

.. list-table::
   :header-rows: 1
   :widths: 48 42 10

   * - Task
     - Tool
     - Tutorial
   * - Sparse equations for the latent state
     - :func:`~koopman_graph.analysis.identify_sparse_dynamics`
     - `32 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/32_sindy_operator_identification.ipynb>`__
   * - Forecasts at coarse and fine resolution
     - :class:`~koopman_graph.hierarchical.HierarchicalGraphKoopmanModel`
     - `23 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/23_hierarchical_multiresolution.ipynb>`__
   * - Slow processes in molecular trajectories
     - :class:`~koopman_graph.baselines.GraphVAMPBaseline`
     - `44 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/44_graphvamp_md.ipynb>`__
   * - Which nodes and features drive a forecast
     - :func:`~koopman_graph.analysis.explain_representation`
     - `46 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/46_representation_explain.ipynb>`__
   * - Signals on edges and faces
     - :class:`~koopman_graph.operators.CochainKoopmanOperator`, sheaf and cell-complex layers
     - `52 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/52_cochain_hodge_modes.ipynb>`__, `43 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/43_tdl_sheaf_cell_ablation.ipynb>`__

Compare with classical methods
------------------------------

:mod:`koopman_graph.baselines` holds DMD, DMD with control, extended DMD, Hankel DMD,
optimized and total-least-squares DMD, and more, with the same ``fit``, ``predict``, and
``spectrum``. The neural forecasters have no spectrum, and ``GraphVAMPBaseline`` learns slow
coordinates and does not forecast. Datasets with known answers are listed in :doc:`data`.
