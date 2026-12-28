Fitting an operator by least squares
====================================

*Can I get the operator without training a network, and how do I judge the result?*

Yes. If the lifted state follows one linear step, the operator is the solution of a
regression, and least squares finds it in under a second with no learning rate and no
random seed. Use it:

* first, on every new dataset. A neural model is worth its cost only if it beats this fit;
* when you have a few snapshots, or several short recordings on different graphs;
* inside training, to replace gradient steps on :math:`K` by an exact solve.

Minimal example
---------------

Write :math:`Z_t` for the :math:`N \times d` matrix whose rows are the node states, and
:math:`\hat A` for the normalized adjacency matrix. The graph operator advances

.. math::

   Z_{t+1} = Z_t K_{\mathrm{self}}^\top + \hat A Z_t K_{\mathrm{nbr}}^\top .

Every node at every time is one row of the regression, so four 15-node graphs with 12
noisy snapshots each are enough:

.. code-block:: python

   import torch
   from torch_geometric.data import Data
   from torch_geometric.utils import erdos_renyi_graph, to_undirected

   from koopman_graph import GraphSnapshotSequence, MultiTrajectory
   from koopman_graph.baselines import GraphDMDBaseline
   from koopman_graph.graph_utils import symmetric_normalized_adjacency_matvec

   torch.manual_seed(0)
   K_self = torch.tensor([[0.80, -0.45], [0.45, 0.80]], dtype=torch.float64)
   K_nbr = torch.tensor([[0.05, 0.00], [0.10, 0.05]], dtype=torch.float64)

   def simulate(num_nodes, steps, noise=0.0):
       edges = to_undirected(erdos_renyi_graph(num_nodes, 0.2))
       z = torch.randn(num_nodes, 2, dtype=torch.float64)
       snapshots = [Data(x=z, edge_index=edges)]
       for _ in range(steps - 1):
           neighbors = symmetric_normalized_adjacency_matvec(edges, z, num_nodes=num_nodes)
           z = z @ K_self.T + neighbors @ K_nbr.T
           snapshots.append(Data(x=z + noise * torch.randn_like(z), edge_index=edges))
       return GraphSnapshotSequence(snapshots)

   train = MultiTrajectory([simulate(15, 12, noise=0.01) for _ in range(4)])
   test = simulate(60, 21)

   model = GraphDMDBaseline(adjacency="symmetric", dictionary="linear").fit(train)
   print("K_self", model.operator.K_self.detach().numpy().round(2).tolist())
   print("K_nbr", model.operator.K_nbr.detach().numpy().round(2).tolist())

   forecast = torch.stack([s.x for s in model.predict(test[0], 20)])
   truth = torch.stack([s.x for s in list(test)[1:]])
   print(f"error on an unseen 60-node graph: {(forecast - truth).norm() / truth.norm():.3f}")

.. code-block:: text

   K_self [[0.8, -0.45], [0.45, 0.8]]
   K_nbr [[0.05, -0.0], [0.1, 0.05]]
   error on an unseen 60-node graph: 0.002

``model.summary()`` prints the fitted equations, and ``model.save(path)`` stores the model.

Let held-out data choose the settings
-------------------------------------

Every setting of this model matters, and the best ones depend on the system:

* ``adjacency`` says how neighbors act. ``"random_walk"`` averages them, ``"laplacian"`` sums
  the differences to them (:doc:`concepts`).
* ``filter_degree`` is the number of hops per step. ``0`` ignores the graph.
* ``delays=12`` stacks the last twelve readings at each node. It helps when part of the state
  is not measured, and against noise.
* ``dictionary="quadratic"`` adds products of the readings. The default ``"affine"`` adds a
  constant, which models an offset. It also adds one eigenvalue per node that describes no
  dynamics (:doc:`faq`).

:func:`~koopman_graph.baselines.select_graph_dmd` tries combinations. It holds out some
recordings, forecasts them from several starting points, and keeps what forecasts best. A single
recording is split in time. Give it the graph you want to forecast as ``target``. Here power grids with at most six lines per
station train a model for one in which a single station has 25:

.. code-block:: python

   import warnings

   from koopman_graph import select_graph_dmd

   def swing(edges, num_nodes, seed, steps=40):
       """Simulate angles and speeds of equal machines, with 1% noise."""
       generator = torch.Generator().manual_seed(seed)
       state = torch.randn(num_nodes, 2, generator=generator).double() * 0.2
       source, target = edges
       states = []
       for _ in range(steps):
           states.append(state)
           for _ in range(20):
               angle, speed = state.T
               pull = torch.zeros(num_nodes).double().index_add_(
                   0, source, torch.sin(angle[target] - angle[source])
               )
               speed = speed + 0.01 * (pull - 0.2 * speed)
               state = torch.stack([angle + 0.01 * speed, speed], dim=1)
       values = torch.stack(states)
       values = values + 0.002 * torch.randn(values.shape, generator=generator)
       return GraphSnapshotSequence.from_arrays(values, edges, dtype=torch.float64)

   def grid(num_nodes, seed, hub=0):
       torch.manual_seed(seed)
       ring = torch.stack([torch.arange(num_nodes), (torch.arange(num_nodes) + 1) % num_nodes])
       extra = torch.randint(num_nodes, (2, num_nodes // 3))
       spokes = torch.stack([torch.zeros(hub, dtype=torch.long), 1 + 2 * torch.arange(hub)])
       edges = torch.cat([ring, extra, spokes], dim=1)
       return to_undirected(edges[:, edges[0] != edges[1]])

   grids = MultiTrajectory([swing(grid(20, seed), 20, seed) for seed in range(6)])
   large = swing(grid(80, 9, hub=23), 80, seed=9)

   def error(model):
       past = [large[t] for t in range(model.delays - 1)]
       with warnings.catch_warnings():
           warnings.simplefilter("ignore")
           forecast = model.predict(large[model.delays - 1], 20, history=past)
       truth = torch.stack([large[model.delays + t].x for t in range(20)])
       return float(((torch.stack([s.x for s in forecast]) - truth) ** 2).sum() / (truth**2).sum())

   choice = select_graph_dmd(grids, target=large[0])
   print(choice)
   default = GraphDMDBaseline(adjacency="symmetric").fit(grids)
   print(f"on the large grid: default {error(default):.2f}, chosen {error(choice.model):.4f}")
   careless = select_graph_dmd(grids)
   print("without target:", "explodes" if error(careless.model) > 1e3 else "bounded")

.. code-block:: text

   chosen: adjacency='laplacian', filter_degree=1, delays=4, dictionary='affine', ridge=1e-08
   held-out error over 18 steps: 0.00048 of the squared error of repeating the last value (4 folds, 120 settings)
   best without the graph: 0.23. A lower error with the graph helps forecasts, but does not show that nodes influence each other
   7 settings with a lower error were passed over, because modes grow on the target graph
   on the large grid: default 0.36, chosen 0.0041
   without target: explodes

Errors on the large grid are relative to the signal. The default settings are far off, because
``"symmetric"`` weights do not describe power lines. Choosing on the small grids alone is worse:
it prefers several hops, whose modes explode at the large station. With ``target`` the search
passes over settings whose modes grow there and did not in training.

How to use the result:

* **Say how far you want to forecast** with ``horizon``. The settings that are best for one step
  are rarely the best for thirty.
* **Keep a test set back.** The error of the winner is slightly too low, because it won.
* **Read the error next to that without the graph**, but do not read influence into it. Nodes
  that share a driver, such as the weather, predict each other without any influence between
  them.
* **A warning about a weak error is not a failure.** If the system is noisy or driven from
  outside, no model may forecast it much better.
* **Inputs and changing graphs count as known.** The held-out forecasts use their true future
  values. If you will not know them, the error in use is larger.

Before you use a model on a new graph
-------------------------------------

``predict`` and ``spectrum`` compare the growth of the modes on the graph with two things: the
growth of the modes on the training graphs, and how fast the observables grew in the recordings.
They raise a :class:`~koopman_graph.baselines.GraphGrowthWarning` if modes grow much faster than
one of them. There are two usual causes:

* **A node has more links than any training node.** Train on graphs with similar hubs, or let
  ``select_graph_dmd(..., target=graph)`` choose the settings.
* **A hub of the training graphs has no readings.** Nothing constrains the model there, so it can
  explode even on its own training graph. Use ``adjacency="random_walk"`` or
  :class:`~koopman_graph.baselines.GraphRateBaseline`.

``model.growth(graph, steps=...)`` reports the numbers, and also the largest growth of a
disturbance within these steps. On a one-way graph, such as a river, that can be large although
every mode decays, because each node passes on more than it received. It is no error: compare
it with what you know about the system.

Growth can be correct, for example in a system that loses its stability on large networks. And the
comparison with the recordings has gaps. It is skipped with control inputs, because feedback can
hold an unstable system still, and if most snapshots lie in recordings too short to show growth. A
single jump in one channel, such as a switch or a kick, counts as growth and can hide that of a
wrong model. So can noise if snapshots are very unevenly spaced.
``model.growth(graph).recorded_growth`` tells what the check has seen. And a quiet check does not
make a forecast right: it cannot see errors that stay bounded. An example is a node without
neighbors, if every training node had some. Its neighbors count as 0, which is far off if the data
are not centered around 0 (not with ``"laplacian"``, which uses differences).

.. _kinds:

Nodes and edges of different kinds
----------------------------------

One rule for all nodes is the strongest assumption of the model. If you know that nodes come in
kinds, such as generators and loads, let each kind have its own:

.. code-block:: python

   import torch
   from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence


   def network(nodes, seed, steps=40):
       """Heavy and light masses on a random ring, coupled by springs."""
       generator = torch.Generator().manual_seed(seed)
       heavy = (torch.rand(nodes, generator=generator) < 0.5).long()
       first = torch.arange(nodes)
       after = (first + 1) % nodes
       edges = torch.stack([torch.cat([first, after]), torch.cat([after, first])])
       pull = torch.where(heavy == 1, 0.05, 0.2)
       x = torch.randn(1, nodes, 2, generator=generator)
       for _ in range(steps - 1):
           place, speed = x[-1].T
           force = place[(first - 1) % nodes] + place[after] - 3 * place
           now = torch.stack([place + 0.3 * speed, 0.97 * speed + pull * force], dim=1)
           x = torch.cat([x, now[None]])
       return GraphSnapshotSequence.from_arrays(x, edges, node_type=heavy)


   runs = [network(12, seed) for seed in range(6)]
   unseen = network(60, seed=99)
   for node_kinds in (False, True):
       model = GraphDMDBaseline(adjacency="laplacian", node_kinds=node_kinds).fit(runs)
       forecast = torch.stack([graph.x for graph in model.predict(unseen[0], steps=30)])
       truth = torch.stack([unseen[t].x for t in range(1, 31)])
       error = ((forecast - truth).square().sum() / truth.square().sum()).item()
       print(f"node_kinds={node_kinds}: relative squared error {error:.2g}")

.. code-block:: text

   node_kinds=False: relative squared error 1.5
   node_kinds=True: relative squared error 2.8e-12

* Kinds are whole numbers in ``node_type``. They mean the same in all recordings, and every kind
  has to occur in the training data.
* ``edge_kinds=True`` gives every kind of edge a matrix of its own, for example lines and
  transformers. The kind of an edge may change in time, as for a line that is switched off. To
  let a node react differently to neighbors of different kinds, use
  ``edge_type = node_type[edge_index[1]]``.
* :func:`~koopman_graph.baselines.select_graph_dmd` tries the model with and without kinds if
  the data have them, and keeps the simpler one unless kinds clearly help.
* Every kind is fitted to its own rows. With few nodes of a kind, its coefficients are
  uncertain. A fit with ``correct_noise=True`` tells how much, in ``standard_errors`` and
  ``mode_intervals``.
* If you know the constant that makes nodes differ, such as inertia,
  :func:`~koopman_graph.graph_utils.scale_by_node` needs no further coefficients.

Large data
----------

A fit needs memory for the readings, not for all rows of the regression: from about 34 million
numbers on, it reads the data in pieces. The result is the same up to rounding. The full PEMS07
record, with 883 sensors, 28,224 snapshots, and 12 delays, takes less than 3 GB and one to
three minutes.
With all rows in memory it would need roughly 57 GB. That is still so with
``correct_noise=True``, for rates, and in ``select_graph_dmd``, so pass a part of long recordings
there.

Inputs, missing readings, and known constants
---------------------------------------------

* **Inputs.** If the sequences have ``control_inputs``, the fit includes one input matrix for all
  nodes, and ``predict`` needs ``controls``. An input that follows from the state, as in feedback,
  cannot be told apart from it; ``fit`` warns.
* **Missing readings.** Mark them in ``observation_masks``. Short gaps of neighbors are bridged
  in time, and rows with longer ones are left out.
* **Nodes without a sensor.** Keep them in the graph. Without them, the coupling comes out wrong.
  :ref:`Sensors at some nodes only <partly-recorded>` shows how.
* **Offsets.** The default dictionary contains one constant for all nodes, so a common offset,
  such as 50 Hz ± 0.02, needs no preparation. Subtract the mean of every node first if each
  node returns to a level of its own, because one constant cannot describe that, and with
  ``dictionary="linear"`` or your own functions.
* **Known constants**, such as inertia, belong in the edge weights:
  :func:`~koopman_graph.graph_utils.scale_by_node`.

Use the result in other packages
--------------------------------

``model.regression_table(data)`` returns the rows of the regression with names, ready for
pandas, statsmodels, or scikit-learn. For standard errors, fit with ``correct_noise=True`` and
call ``standard_errors`` (:doc:`spectral_diagnostics`). If you compute your own, cluster them by
time or recording, because neighbors are not independent.

``model.state_space(graph)`` returns the matrices ``A``, ``B``, ``C`` and an offset for one
graph:

.. code-block:: python

   system = choice.model.state_space(large[0])
   print(tuple(system.A.shape), tuple(system.C.shape))
   # control.ss(*system.to_numpy(), system.time_step) in python-control

.. code-block:: text

   (640, 640) (160, 640)

Inside neural training
----------------------

Pass an :class:`~koopman_graph.identification.IdentificationConfig` to ``fit``. Each epoch
then solves for the operator on the current encodings and updates only the encoder and
decoder by gradient descent.

.. code-block:: python

   from koopman_graph import GraphKoopmanModel
   from koopman_graph.identification import IdentificationConfig
   from koopman_graph.nn import SAGEDecoder, SAGEEncoder

   def to_float(sequence):
       return GraphSnapshotSequence(
           [Data(x=s.x.float(), edge_index=s.edge_index) for s in sequence]
       )

   torch.manual_seed(0)
   neural = GraphKoopmanModel(
       SAGEEncoder(2, 16, 4, num_layers=1),
       SAGEDecoder(4, 16, 2, num_layers=1),
       latent_dim=4,
       time_step=1.0,
       koopman="graph",
   )
   neural.fit(
       MultiTrajectory([to_float(s) for s in train]),
       epochs=20,
       lr=1e-2,
       identification=IdentificationConfig(solver="ridge", ridge=1e-4),
   )
   report = neural.identification_report
   print(f"one-step error {report.one_step.mse:.3f}")
   print(f"spectral radius {report.stability.spectral_radius:.2f}")

.. code-block:: text

   one-step error 0.005
   spectral radius 1.02

The report holds the one-step and short-rollout errors in latent coordinates and the
spectral radius, all on the training data. In our tests the closed-form step was not more
accurate than gradient training when the encoder is learned. Its advantage is with a fixed
lift, as in the first example.

How to read the result
----------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Question
     - Tool
   * - Is a mode real?
     - Residuals on held-out data:
       :func:`~koopman_graph.analysis.resdmd`, see :doc:`spectral_diagnostics`
   * - Do my observables suffice?
     - :func:`~koopman_graph.identification.subspace_invariance_report`. ``leakage`` is the
       sine of the largest angle between the span of the observables and the span of their
       successors: 0 means closed under the dynamics, 1 means some observable leaves the
       span entirely
   * - How many latent dimensions carry signal?
     - :func:`~koopman_graph.identification.select_latent_rank` on encodings of training
       data, with ``criterion="stability_penalized"``: it takes the rank with the lowest
       held-out error. The other criteria need nearly noise-free data
   * - Which couplings are zero?
     - :func:`~koopman_graph.identification.identify_sparse_graph_factors`
   * - Which of several dictionaries?
     - :func:`~koopman_graph.identification.select_resdmd_gated` drops those with a residual
       above 0.01, then takes the lowest one-step error

Limits
------

* ``fit(identification=...)`` needs a discrete, dense per-node or graph operator. It
  raises for controls, delays, windows, continuous time, typed graphs, and learned edges.
* Graph operators accept ``solver="ridge"`` or ``"alternating"``, which solve the same
  regression. ``"tls"`` and ``"constrained_ls"`` are for per-node operators. ``"varpro"``
  is a reserved name and raises.
* ``gate_resdmd=True`` works for per-node operators only and raises for graph operators.
* Inputs of :class:`~koopman_graph.baselines.GraphDMDBaseline` add to the state. If an input
  changes how fast the state evolves, use a neural model with ``control_mode="bilinear"``. With
  delays, only the present input enters.
* The settings search fits every combination on every fold. With many nodes or long recordings,
  pass shorter lists of values.

Next: :doc:`spectral_diagnostics` to check the modes. Tutorials: `48 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/48_identification_invariance.ipynb>`__ (reports and
dictionary choice), `53 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/53_latent_rank_selection.ipynb>`__ (rank selection), `01 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/01_synthetic_graph.ipynb>`__ (least squares next to a neural model).
API: :mod:`koopman_graph.identification`.
