Your data and the built-in datasets
===================================

Every model takes a *snapshot sequence*: the measurements at all nodes at
successive times, together with the graph. This page shows how to build one from
your own arrays, then lists the datasets you can load or generate.

Bring your own data
-------------------

The example below uses 12 sensors on a ring, read 200 times. The code blocks
continue one another.

.. code-block:: python

   import numpy as np
   import torch
   from koopman_graph.data import GraphSnapshotSequence

   rng = np.random.default_rng(0)
   readings = rng.normal(size=(200, 12, 1)).cumsum(axis=0)  # time, node, measurement
   nodes = np.arange(12)
   one_way = np.stack([nodes, np.roll(nodes, -1)])  # edge i -> i + 1
   edge_index = np.concatenate([one_way, one_way[::-1]], axis=1)  # and back

   sequence = GraphSnapshotSequence.from_arrays(readings, edge_index)
   print(sequence[0])

.. code-block:: text

   Data(x=[12, 1], edge_index=[2, 24])

``from_arrays`` accepts NumPy arrays or tensors and stores ``float32`` values.
``sequence[t]`` is a PyTorch Geometric ``Data`` object, ``len(sequence)`` is the
number of snapshots, and ``sequence.slice(start, stop)`` cuts out a period. If you
already have a list of ``Data`` objects, pass it to ``GraphSnapshotSequence``.

Tables with named nodes
~~~~~~~~~~~~~~~~~~~~~~~

A table and a graph usually list the nodes in different orders, and with plain arrays nothing
can notice that. The fit then finds almost no coupling, while the one-step error hardly
changes. ``from_frame`` matches both by name and raises an error that lists the difference if
they do not fit together. It needs pandas, and takes a NetworkX graph or a table with the
adjacency matrix:

.. code-block:: python

   import networkx as nx
   import pandas as pd

   levels = pd.DataFrame(
       {"harbor": [2.0, 2.1, 2.3], "bridge": [1.0, None, 1.2], "weir": [3.0, 2.9, 2.7]},
       index=pd.date_range("2026-01-01", periods=3, freq="15min"),
   )
   river = nx.DiGraph([("weir", "bridge"), ("bridge", "harbor")])
   named = GraphSnapshotSequence.from_frame(
       levels, river, edge_meaning="influences", time_unit="min"
   )
   print(named.entity_ids, named.timestamps.tolist())
   print(named.observation_masks[1].tolist())

.. code-block:: text

   ('harbor', 'bridge', 'weir') [0.0, 15.0, 30.0]
   [True, False, True]

For one-way edges say what they mean: ``"influences"`` if an edge from ``u`` to ``v`` says that
``u`` influences ``v``, or ``"depends_on"``. Several channels are a dictionary of tables, known
inputs are passed as ``inputs=``, and missing values become ``observation_masks``.
:func:`~koopman_graph.data.snapshots_to_frame` turns a forecast back into a table.

Edges
~~~~~

``edge_index`` has one column per edge, source on top and target below. Give an
undirected edge twice, once per direction;
``torch_geometric.utils.to_undirected`` does it for you. From an adjacency
matrix, take the nonzero entries, and pass their values as ``edge_weight``:

.. code-block:: python

   adjacency = np.zeros((12, 12))
   adjacency[edge_index[0], edge_index[1]] = 0.5
   edges = np.stack(np.nonzero(adjacency))
   weighted = GraphSnapshotSequence.from_arrays(
       readings, edges, edge_weight=adjacency[edges[0], edges[1]]
   )

Weights are strengths, not distances: a larger weight couples two nodes more.
Convert distances first, for example with ``exp(-(d / s) ** 2)``. If nodes react to their
neighbors with *known* unequal strength, such as machines with different inertia, include it
with :func:`~koopman_graph.graph_utils.scale_by_node` and use ``adjacency="laplacian"``. For one-way
edges, see :ref:`directed graphs <faq-directed>`.

Missing readings
~~~~~~~~~~~~~~~~

Mark what was measured with ``observation_masks``, one ``True`` or ``False`` per
time and node, and fill the gaps:

.. code-block:: python

   from koopman_graph.data import forward_fill

   gappy = torch.from_numpy(readings).float()
   gappy[40:60, 3] = float("nan")  # sensor 3 is silent for 20 steps

   observed = torch.isfinite(gappy).all(dim=-1)
   filled = forward_fill(gappy, observed)  # repeat the last reading of the node
   sequence = GraphSnapshotSequence.from_arrays(
       filled, edge_index, observation_masks=observed
   )
   print(f"{(~observed).sum()} of {observed.numel()} readings are missing")

.. code-block:: text

   20 of 2400 readings are missing

Training, scaling, and scoring skip the masked readings. The classical baselines, such
as :class:`~koopman_graph.baselines.DMDBaseline`, and
:class:`~koopman_graph.uq.ConformalKoopmanUQ` do not: they use the filled values and warn.
:class:`~koopman_graph.uq.JointForecastUQ` starts its calibration forecasts from the last reading
before a gap.

The neighbors of a masked node need its value too.
:class:`~koopman_graph.baselines.GraphDMDBaseline` ignores the fill and interpolates between
the readings before and after the gap. Rows that use such a value count less if they fit
worse. A row is left out if a neighbor has no reading within 5 steps, or is absent. For nodes
that never have a reading, see :ref:`below <partly-recorded>`. Neural
training uses zeros instead. Every *forecast* starts from the fill, so it matters there. Only
:func:`~koopman_graph.baselines.select_graph_dmd` replaces it, with the last reading. A gap at
the very start has no earlier reading; fill it yourself, for example with the node's mean.

Fill every NaN before training. ``fit`` raises if one is left, because a single NaN would
spread to every weight.

Some archives write a missing reading as 0.
:func:`~koopman_graph.data.missing_value_mask` builds the mask from such a code, and
``evaluate_forecast(..., null_value=0.0)`` leaves those targets out of the score.

.. _partly-recorded:

Sensors at some nodes only
~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the nodes without a sensor in the graph. If you remove them, their neighbors seem to have
fewer links than they have, and a fit gets the coupling wrong without a warning. Here heat
spreads over a grid of 64 places, and 40 of them have a sensor. No heat is lost:

.. code-block:: python

   from koopman_graph.baselines import GraphDMDBaseline

   area = nx.convert_node_labels_to_integers(nx.grid_2d_graph(8, 8))
   flow = nx.laplacian_matrix(area).toarray()
   heat = [rng.normal(size=64)]
   for _ in range(40):
       heat.append(heat[-1] - 0.1 * flow @ heat[-1])
   sensors = sorted(rng.choice(64, 40, replace=False).tolist())
   table = pd.DataFrame(heat)[sensors]

   kept = GraphSnapshotSequence.from_frame(table, area, allow_unrecorded=True)
   removed = GraphSnapshotSequence.from_frame(table, area.subgraph(sensors))
   for name, data in (("kept", kept), ("removed", removed)):
       fitted = GraphDMDBaseline(adjacency="laplacian").fit(data)
       terms = fitted.coefficients()["x0"]
       print(f"{name}: own {terms['x0']:.3f}, neighbors {terms['L(x0)']:.3f}")

.. code-block:: text

   kept: own 1.000, neighbors -0.100
   removed: own 0.970, neighbors -0.122

Without the 24 nodes, the fit invents a loss of heat. With them it is right, because
:class:`~koopman_graph.baselines.GraphDMDBaseline` and
:class:`~koopman_graph.baselines.GraphRateBaseline` leave out every node that depends on one
without readings. ``summary()`` says how many that are:

.. code-block:: python

   print(GraphDMDBaseline(adjacency="laplacian").fit(kept).summary().splitlines()[4])

.. code-block:: text

         35 of 40 measured nodes left out, because they depend on a node without any reading

So a connected patch of sensors tells more than the same number scattered over the network: with
the 40 sensors in the first five rows of this grid, 32 of the 40 nodes would count.

With arrays, put the readings of the recorded nodes into an array for all nodes, mark them in
``observation_masks``, and call :meth:`~koopman_graph.data.GraphSnapshotSequence.part`. It keeps
the recorded nodes and their neighbors, drops everything farther away, and fills the neighbors
with a guess:

.. code-block:: python

   everywhere = np.zeros((41, 64, 1))
   everywhere[:, sensors, 0] = table
   seen = np.zeros((41, 64), dtype=bool)
   seen[:, sensors] = True
   links = np.array(area.to_directed().edges).T
   whole = GraphSnapshotSequence.from_arrays(everywhere, links, observation_masks=seen)
   part = whole.part()
   print(part.num_nodes, part.entity_ids[:3])

.. code-block:: text

   63 (0, 1, 2)

``whole.part(nodes)`` also cuts a piece out of a complete recording, for example to fit a small
part of a large network. If you know that a node has links to the outside, but not to whom, link
it to an extra node without readings.

* **It costs data.** On real, noisy data the lost rows can matter as much as the wrong coupling. In
  measured platoons of cars, some without a logger, keeping these cars changed the error of the
  forecast speeds by +2 to -5% against removing them. Linking each car to the next recorded one
  ahead did better than both. If few nodes are left, compare on recordings that you hold out.
* **Large hubs** seldom have a sensor at every neighbor, so a fit sees mostly nodes with few
  links. If the influence adds up over links, as in diffusion, circuits, and power grids, use
  ``GraphRateBaseline(adjacency="laplacian")`` for such networks. The steps of
  ``GraphDMDBaseline`` often grow without bound at hubs that were not in the data. ``predict``
  warns then.
* **The settings search**, :func:`~koopman_graph.baselines.select_graph_dmd`, compares settings on
  the nodes that are not close to one without readings. ``print(result)`` tells how many that are.
  The error that it reports counts all measured nodes, so it is larger than that of a forecast
  with all sensors. If only nodes with few links are left although others have many, it warns, and
  its choice may ignore the graph.
* **Forecasts** start from the guess at nodes without a sensor.
  :class:`~koopman_graph.adaptation.KoopmanObserver` estimates them from the readings before.
* **Kinds of nodes** (``node_kinds=True``) need a reading of every kind. If no node of a kind has a
  sensor, give these nodes the number of a similar kind.
* **Neural models** read zeros at these nodes and train on their neighbors all the same.

Graphs that change
~~~~~~~~~~~~~~~~~~

Give one edge array per snapshot. The nodes must stay the same:

.. code-block:: python

   closed = np.delete(edge_index, [0, 12], axis=1)  # drop the link 0 - 1, both ways
   changing = GraphSnapshotSequence.from_dynamic_arrays(
       readings, [edge_index if t < 100 else closed for t in range(200)]
   )
   print(changing.is_dynamic_topology)

.. code-block:: text

   True

When forecasting, a :class:`~koopman_graph.model.GraphKoopmanModel` keeps the graph
of the starting snapshot unless you pass the later ones as ``future_topologies``;
its ``evaluate`` takes them from the sequence.
:class:`~koopman_graph.baselines.GraphDMDBaseline` accepts them in the same way.
To predict the graph itself, see :doc:`graph_dynamics`.

Nodes that come and go
~~~~~~~~~~~~~~~~~~~~~~

List every node that ever exists, and mark when it does:

.. code-block:: python

   present = np.ones((200, 12), dtype=bool)
   present[150:, 11] = False  # node 11 leaves at step 150
   churn = GraphSnapshotSequence.from_arrays(
       readings, edge_index, presence_masks=present, allow_node_churn=True
   )

Presence and observation are different things. An absent node does not exist; an
unobserved node exists but was not measured. A sequence can carry both masks.
Tutorial: `41, node churn
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/41_node_churn_presence_masks.ipynb>`_.

Known inputs
~~~~~~~~~~~~

Pass what you applied to the system as ``control_inputs``, with shape ``(T, C)``
for inputs shared by all nodes or ``(T, N, C)`` for one set per node. Row ``t`` acts
between snapshots ``t`` and ``t + 1``.
:class:`~koopman_graph.baselines.GraphDMDBaseline` fits their effect whenever they are there.
A neural model must know how many inputs to expect (``control_dim=C``). Both then need the
future inputs to forecast: ``predict(..., controls=[...])``.

If the readings follow a daily or weekly course, subtract it first with
:class:`~koopman_graph.data.SeasonalProfile` (:doc:`time_conditioning`). If the *rules* change
with the hour, time of day is an input too.
:func:`~koopman_graph.data.diurnal_control_features` turns times into sine and cosine
columns:

.. code-block:: python

   from koopman_graph.data import diurnal_control_features

   hours = torch.arange(200) * 0.5  # one snapshot every 30 minutes
   clock = diurnal_control_features(hours, period=24.0)
   driven = GraphSnapshotSequence.from_arrays(
       readings, edge_index, control_inputs=clock
   )
   print(driven.control_dim)

.. code-block:: text

   2

See :doc:`time_conditioning` for this and for operators that depend on a known
parameter.

Uneven sampling
~~~~~~~~~~~~~~~

Pass ``timestamps`` in any unit, strictly increasing. Then fit
:class:`~koopman_graph.baselines.GraphRateBaseline`, or train a neural model with
``dynamics_mode="continuous"``:

.. code-block:: python

   times = np.cumsum(rng.uniform(0.5, 1.5, size=200))
   uneven = GraphSnapshotSequence.from_arrays(
       readings, edge_index, timestamps=times
   )

The default discrete models and the other least-squares baselines assume equal steps.
They warn when timestamps are uneven and then treat every step as equal, so resample
first if you want to use them.

Several recordings
~~~~~~~~~~~~~~~~~~

Wrap separate runs in :class:`~koopman_graph.data.MultiTrajectory`. Their lengths and,
for operators that transfer, their graphs may differ:

.. code-block:: python

   from koopman_graph.baselines import GraphDMDBaseline
   from koopman_graph.data import MultiTrajectory

   path = np.concatenate([one_way[:, :5], one_way[::-1, :5]], axis=1)  # 0 - 1 - ... - 5
   runs = MultiTrajectory(
       [
           GraphSnapshotSequence.from_arrays(readings, edge_index),
           GraphSnapshotSequence.from_arrays(readings[:50, :6], path),
       ]
   )
   fitted = GraphDMDBaseline(adjacency="random_walk").fit(runs)

Do not join separate runs into one long sequence. The jump between them would look
like dynamics.

Several kinds of nodes, edges, or groups
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Nodes or edges that follow rules of their own, with the same measured channels: give each a
  whole number for its kind. ``from_arrays`` takes ``node_type`` in the order of the nodes and
  ``edge_type`` in the order of ``edge_index``. ``from_frame`` takes names of attributes of the
  networkx graph, or for the nodes a dictionary or Series by name, see below.
  :class:`~koopman_graph.baselines.GraphDMDBaseline` uses them with ``node_kinds=True`` and
  ``edge_kinds=True`` (:ref:`kinds`).
* Node types with different channels, for neural models:
  :class:`~koopman_graph.data.HeteroGraphSnapshotSequence` holds PyTorch Geometric
  ``HeteroData`` snapshots for ``koopman="hetero_graph"``. Tutorial: `39, relational
  operators
  <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/39_heterogeneous_relational_koopman.ipynb>`_.
* Interactions among more than two nodes: pass ``hyperedge_index`` to
  ``from_arrays`` and use ``koopman="hypergraph"``. Tutorial: `27, hypergraphs
  <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/27_hypergraph_koopman.ipynb>`_.

.. code-block:: python

   import networkx as nx
   import pandas as pd

   power = pd.DataFrame({"plant": [5.0, 5.1, 5.2], "city": [3.0, 2.9, 2.9], "mill": [1.0, 1.2, 1.1]})
   grid = nx.Graph()
   grid.add_node("plant", sort=0)
   grid.add_node("city", sort=1)
   grid.add_node("mill", sort=1)
   grid.add_edge("plant", "city", line=0)
   grid.add_edge("city", "mill", line=1)
   typed = GraphSnapshotSequence.from_frame(power, grid, node_type="sort", edge_type="line")
   print(typed.entity_ids, typed[0].node_type.tolist())

.. code-block:: text

   ('plant', 'city', 'mill') [0, 1, 1]

.. _dataset-table:

Datasets
--------

All of them are importable from :mod:`koopman_graph.datasets`. Sizes are the defaults,
as nodes × snapshots × measurements.

.. list-table::
   :header-rows: 1
   :widths: 17 26 12 16 16 13

   * - Dataset
     - What it is
     - Kind
     - Size
     - How to get it
     - License
   * - :class:`METR-LA <koopman_graph.datasets.MetrLaTrafficBenchmark>`
     - Highway speeds, Los Angeles
     - Measured
     - 207 × 288 × 1 (one day)
     - One day in ``data/``; full history by script
     - Provider's terms
   * - :class:`PEMS-BAY <koopman_graph.datasets.PemsBayTrafficBenchmark>`
     - Highway speeds, San Francisco Bay Area
     - Measured
     - 325 × 288 × 1 (one day)
     - One day in ``data/``; full history by script
     - Caltrans PeMS terms
   * - :class:`PEMS07 <koopman_graph.datasets.PemsTrafficBenchmark>`
     - Highway flow, California district 7
     - Measured
     - 883 × 28,224 × 1 (98 days)
     - Complete in ``data/``
     - Caltrans PeMS terms
   * - :class:`PEMS03, 04, 08 <koopman_graph.datasets.PemsTrafficBenchmark>`
     - Highway flow, districts 3, 4, and 8
     - Measured
     - 358, 307, and 170 sensors
     - Bring the archive
     - Caltrans PeMS terms
   * - :class:`School contacts <koopman_graph.datasets.ContactEpidemicBenchmark>`
     - Face-to-face contacts in a primary school
     - Measured
     - 242 × 24 × 1
     - In ``data/``
     - CC BY-NC-SA
   * - :class:`IEEE 118-bus <koopman_graph.datasets.IEEE118DynamicBenchmark>`
     - Real transmission network, artificial dynamics
     - Simulated
     - 118 × 40 × 4
     - Network in ``data/``; ``generate``
     - Apache-2.0; network from MATPOWER
   * - :class:`Epidemic <koopman_graph.datasets.EpidemicNetworkBenchmark>`
     - Susceptible-infected-recovered model on a contact network
     - Simulated
     - 36 × 60 × 3
     - ``generate``
     - Apache-2.0
   * - :class:`Lorenz-96 <koopman_graph.datasets.Lorenz96GraphBenchmark>`
     - Chaotic ring of coupled variables
     - Simulated
     - 40 × 500 × 1
     - ``generate``
     - Apache-2.0
   * - :class:`Kuramoto-Sivashinsky <koopman_graph.datasets.KuramotoSivashinskyBenchmark>`
     - Chaotic partial differential equation on a line
     - Simulated
     - 64 × 400 × 1
     - ``generate``
     - Apache-2.0
   * - :class:`Cylinder wake <koopman_graph.datasets.CylinderWakeBenchmark>`
     - Oscillating flow behind a cylinder, reduced model
     - Simulated
     - 72 × 120 × 1
     - In ``data/``, or built on first use
     - Apache-2.0
   * - :class:`Path or ring <koopman_graph.datasets.SyntheticDynamicGraphBenchmark>`
     - Diffusion with decay
     - Simulated
     - 20 × 50 × 3
     - ``generate``
     - Apache-2.0
   * - :class:`Grid <koopman_graph.datasets.GridDynamicGraphBenchmark>`
     - Diffusion with decay on a 10 by 10 grid
     - Simulated
     - 100 × 40 × 3
     - ``generate``
     - Apache-2.0
   * - :class:`Advection <koopman_graph.datasets.AnisotropicAdvectionGridBenchmark>`
     - Transport in one direction on an 8 by 8 grid
     - Simulated
     - 64 × 40 × 3
     - ``generate``
     - Apache-2.0
   * - :class:`Reaction networks <koopman_graph.datasets.ReactionNetworkBenchmark>`
     - Six chemical systems with known time scales
     - Simulated
     - 2 to 10 species, 16 or 32 runs
     - ``generate``
     - Apache-2.0
   * - :func:`Two-state molecule <koopman_graph.datasets.molecular.generate_synthetic_two_state>`
     - Random switching between two states, known time scale
     - Simulated
     - 4 × 256 × 2
     - Call the function
     - Apache-2.0

Datasets marked ``generate`` have that method. Pass ``seed`` to repeat a run:

.. code-block:: python

   from koopman_graph.datasets import EpidemicNetworkBenchmark

   outbreak = EpidemicNetworkBenchmark.generate(seed=0)
   print(outbreak.num_nodes, outbreak.num_timesteps, outbreak.in_channels)

.. code-block:: text

   36 60 3

The ``data/`` folder is in the `repository
<https://github.com/tjkessler/KoopmanGraph>`_, not in the package on PyPI. With a clone
installed by ``pip install -e .``, the loaders find it. Otherwise pass
``cache_dir``, the ``pathlib.Path`` of the folder that holds the ``.pt`` file.

.. code-block:: python

   from koopman_graph.datasets import PemsBayTrafficBenchmark

   traffic = PemsBayTrafficBenchmark.load_split()
   print(len(traffic.train), len(traffic.val), len(traffic.test))

.. code-block:: text

   201 28 59

``load_split`` returns training, validation, and test parts, scaled on the training
part. ``load_sequence`` returns one sequence, scaled on its first 70%.

.. _full-traffic-data:

Full traffic histories
~~~~~~~~~~~~~~~~~~~~~~

The traffic and school-contact files hold a short sample in standardized units, and
the loaders warn about that. Use them to try things out, not to report errors. For
results in real units:

* **PEMS07** needs no download. ``load_raw_sequence`` reads the full archive in
  vehicles per five minutes and marks missing readings:

  .. code-block:: python

     from koopman_graph.datasets import PemsTrafficBenchmark

     week = PemsTrafficBenchmark.load_raw_sequence("07", num_timesteps=7 * 288)
     print(week.num_nodes, week.num_timesteps)

  .. code-block:: text

     883 2016

* **METR-LA and PEMS-BAY** are downloaded and checked against a known SHA-256 hash.
  Reading them needs ``pip install h5py``. These commands build four weeks of
  five-minute readings:

  .. code-block:: bash

     python scripts/download_metr_la.py --fetch --num-timesteps 8064 --offset 0 \
         --cache-dir metr_la_4_weeks
     python scripts/download_pems.py --benchmark bay --fetch --num-timesteps 8064 \
         --offset 0 --cache-dir pems_bay_4_weeks

  Then call ``MetrLaTrafficBenchmark.load_split(cache_dir=Path("metr_la_4_weeks"))``.

* **PEMS03, 04, and 08** need the archive and adjacency file from a source you trust:

  .. code-block:: bash

     python scripts/download_pems.py --benchmark 04 --npz-path PEMS04.npz \
         --adj-csv PEMS04.csv --expected-sha256 HASH --cache-dir pems04

Every script lists its sources with ``--print-acquisition``.

Dataset cards
-------------

Traffic: METR-LA, PEMS-BAY, PEMS03, 04, 07, 08
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **What:** road sensors read every five minutes. METR-LA and PEMS-BAY give speed in
  miles per hour, the numbered PEMS sets give flow in vehicles per five minutes.
* **Graph:** for METR-LA and PEMS-BAY, a Gaussian kernel of road distance between
  sensors, as in the diffusion convolutional network (DCRNN) release. The numbered
  sets come with their own adjacency file; in PEMS07 the road links are one-way.
* **Missing readings:** stored as 0 in the archives. The loaders fill them and mark
  them in ``observation_masks``. In the METR-LA sample all sensors are silent for 59 of
  288 steps.
* **Keep in mind:** a daily and weekly rhythm explains much of the signal, so compare
  against a weekly average as well as hold-last. Published tables use other splits and
  the full history; for those, use LibCity or BasicTS.
* **Source:** Caltrans Performance Measurement System (PEMS sets). METR-LA and PEMS-BAY
  as released with Li et al., *Diffusion Convolutional Recurrent Neural Network*, ICLR
  2018. The numbered sets use the packaging common in papers on spatiotemporal graph
  networks.
* **License:** the providers' terms apply to the data.

School contacts
~~~~~~~~~~~~~~~

* **What:** face-to-face contacts among 242 children and teachers, recorded by wearable
  sensors every 20 seconds. The file holds contact counts per person in 24 one-hour
  bins, and edges weighted by the number of contacts.
* **Keep in mind:** contact activity is not infection. Twenty-four steps are enough for
  a demonstration only. ``scripts/download_contact_epidemic.py`` builds finer bins.
* **Source:** SocioPatterns, `primary school temporal network
  <https://sociopatterns.org/datasets/primary-school-temporal-network-data/>`_. Cite
  Stehlé et al., *PLoS ONE* 6(8):e23176 (2011) and Gemmetto et al., *BMC Infectious
  Diseases* 14:695 (2014), and acknowledge the SocioPatterns collaboration.
* **License:** CC BY-NC-SA, also for files derived from it. No commercial use.

IEEE 118-bus
~~~~~~~~~~~~

* **What:** the network and starting values of the IEEE 118-bus test case. Each bus has
  a voltage magnitude, a voltage angle, and active and reactive load.
* **Dynamics:** artificial. Voltages diffuse over the network and loads follow a slow
  sine wave. The loads do not affect the voltages.
* **Keep in mind:** this is a real topology for testing methods. It does not solve the
  power-flow equations and says nothing about how a grid behaves.
* **Typed version:** ``generate_typed`` separates generator, load, and slack buses.
* **Source:** MATPOWER ``case118``.

Epidemic, Lorenz-96, and Kuramoto-Sivashinsky
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Epidemic:** each node carries susceptible, infected, and recovered fractions that
  sum to 1. Set the infection rate ``beta``, the recovery rate ``gamma``, and the
  network. ``expose_intervention_control=True`` adds a contact-reduction input.
* **Lorenz-96:** a chaotic ring with forcing 8, sampled every 0.01 time units.
  ``forcing`` and ``dt`` change that.
* **Kuramoto-Sivashinsky:** a chaotic field on a periodic domain of length 22, sampled
  every 0.25 time units.
* **Keep in mind:** in the chaotic systems, nearby states separate exponentially. No
  model can forecast single trajectories far ahead.

Cylinder wake
~~~~~~~~~~~~~

* **What:** one velocity-like value at 72 points behind a cylinder, sampled every 0.15
  time units. The oscillation, with angular frequency 0.8, grows toward a constant
  amplitude.
* **Keep in mind:** the data come from a normal-form equation (Stuart-Landau) that
  modulates fixed spatial patterns. It is not a flow simulation.

Two-state molecule
~~~~~~~~~~~~~~~~~~

* **What:** four atoms whose features switch at random between two states, plus noise.
  The probability of switching is 0.05 per step, so the slow eigenvalue is 0.9 and the
  slow time scale 9.49 steps. It tests whether a method recovers a known time scale.
* **Call:** ``generate_synthetic_two_state().sequence``. The returned object also holds
  the true states and time scale.
* **Real trajectories:** :func:`~koopman_graph.datasets.molecular.load_md_trajectory`
  reads your own files (needs the ``md`` extra). The package contains no molecular
  dynamics data. Tutorial: `44, molecular dynamics
  <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/44_graphvamp_md.ipynb>`_.

.. _reaction-cards:

Reaction networks
~~~~~~~~~~~~~~~~~

Six mass-action systems with a known equilibrium, known conservation laws, and known
time scales, for checking whether a model recovers them.
``ReactionNetworkBenchmark.generate(name)`` integrates them from random starting
concentrations and returns a dataset; ``.sequence(i)`` gives run ``i`` with
timestamps. Nodes are chemical species. The value is a concentration in mol/L, or its
logarithm where the table says so.

.. list-table::
   :header-rows: 1
   :widths: 27 25 18 30

   * - Name
     - System
     - Runs × steps, spacing
     - Known time scales, and what to watch for
   * - ``reaction_chain_v1``
     - Linear chain of 4 species
     - 32 × 64, 0.25 s
     - 4, 2, and 1 s. Logarithm: no longer exactly linear.
   * - ``reaction_michaelis_menten_v1``
     - Enzyme kinetics, 4 species
     - 32 × 64, 0.5 s
     - 4 and 0.4 s. Logarithm, cut off at 10\ :sup:`-8` when the substrate runs out.
   * - ``reaction_brusselator_v1``
     - Chemical oscillator, 2 species
     - 32 × 128, 0.1 s
     - The known eigenvalues (0.5 ± 0.866i per second) describe the unstable fixed
       point, not the oscillation the runs settle on.
   * - ``reaction_van_de_vusse_v1``
     - Stirred tank reactor, 4 species, 2 inputs (temperature, dilution rate)
     - 32 × 100, 0.01 h
     - 0.057, 0.029, and 0.021 h at the middle of the input range. Temperature is set
       directly; there is no energy balance.
   * - ``reaction_random_network_v1``
     - Random network, 6 species
     - 32 × 64, 0.1 s
     - 1.22, 1.21, and 0.033 s. Logarithm. The rates are random, not measured.
   * - ``reaction_cantera_h2o2_v1``
     - Hydrogen and oxygen in argon at 1200 K, 10 species
     - 16 × 50, 0.02 ms
     - From 2 × 10\ :sup:`-5` to 2 × 10\ :sup:`3` s. Logarithm. Needs the ``cantera``
       extra. Not validated for quantitative use.

``ReactionNetworkBenchmark.load_card(name)`` returns the full record: units, rates,
equilibrium, conservation laws, source, and limitations. Sources beyond this
repository: Klatt and Engell, *Computers & Chemical Engineering* 22(4-5):491-502 (1998)
and Chen, Kremling, and Allgöwer, *Proc. 3rd European Control Conference* (1995) for the
stirred tank; Cantera 3.2.0 (doi:10.5281/zenodo.17620923) and GRI-Mech 3.0 for hydrogen
and oxygen. :doc:`reaction` shows a complete analysis.
