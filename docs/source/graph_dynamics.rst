Networks whose edges change
===========================

*Links appear and disappear in my network. How do I train on that, and which graph does a
forecast use?*

Read this if ``edge_index`` or ``edge_weight`` differs between snapshots: contact networks,
lines that trip, links that depend on the state. If both are fixed, skip it. If nodes come and go, see
`Changing node sets`_ below.

Training needs no special model. Store the edges with each snapshot, set
``allow_dynamic_topology=True``, and use ``koopman="graph"`` so that the linear step itself
follows the edges. A forecast has to know the *future* edges, and there are three ways to
supply them:

.. list-table::
   :header-rows: 1
   :widths: 26 38 36

   * - Future edges
     - How
     - Use it when
   * - Known
     - ``predict(..., future_topologies=[...])``
     - Switching is scheduled or measured. Always the first choice
   * - Held at the last graph
     - default, or ``topology_policy="hold_last"``
     - Edges change slowly compared with the forecast
   * - Predicted from the state
     - :class:`~koopman_graph.data.GraphDynamicsConfig`
     - Links follow from the node states, and you have examples of them changing

Example: links that depend on the state
---------------------------------------

Ten nodes rotate and pull on each other. Two of them are linked while both have a positive
first feature. The model learns the motion and the linking rule together:

.. code-block:: python

   import torch
   from torch_geometric.data import Data

   from koopman_graph import GraphKoopmanModel, GraphSnapshotSequence, MultiTrajectory
   from koopman_graph.data import GraphDynamicsConfig
   from koopman_graph.graph_utils import symmetric_normalized_adjacency_matvec
   from koopman_graph.nn import SAGEDecoder, SAGEEncoder

   N = 10
   pairs = torch.combinations(torch.arange(N)).T
   pairs = torch.cat([pairs, pairs.flip(0)], dim=1)
   rotation = 0.95 * torch.tensor([[0.86, -0.50], [0.50, 0.86]])

   def linked(z):
       return pairs[:, (z[pairs[0], 0] > 0) & (z[pairs[1], 0] > 0)]

   def simulate(steps):
       z = torch.randn(N, 2)
       snapshots = [Data(x=z, edge_index=linked(z))]
       for _ in range(steps - 1):
           z = z @ rotation.T
           edges = linked(z)
           z = 0.8 * z + 0.4 * symmetric_normalized_adjacency_matvec(edges, z, num_nodes=N)
           snapshots.append(Data(x=z, edge_index=edges))
       return GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)

   torch.manual_seed(0)
   train = MultiTrajectory([simulate(12) for _ in range(6)])
   test = [simulate(9) for _ in range(10)]

   torch.manual_seed(0)
   model = GraphKoopmanModel(
       SAGEEncoder(2, 16, 4, num_layers=1),
       SAGEDecoder(4, 16, 2, num_layers=1),
       latent_dim=4,
       time_step=1.0,
       koopman="graph",
       koopman_adjacency="random_walk",
       koopman_parameterization="stable",
       graph_dynamics=GraphDynamicsConfig(candidate_k=N - 1),
   )
   model.fit(train, epochs=80, lr=2e-2)

   def rmse(policy="auto", known=False):
       squared = []
       for sequence in test:
           truth = list(sequence)[1:]
           futures = truth if known else None
           forecast = model.predict(
               sequence[0], 8, future_topologies=futures, topology_policy=policy
           )
           squared += [(p.x - t.x).square().mean() for p, t in zip(forecast, truth)]
       return torch.stack(squared).mean().sqrt()

   still = [(t.x - s[0].x).square().mean() for s in test for t in list(s)[1:]]
   print(f"last state held   {torch.stack(still).mean().sqrt():.2f}")
   print(f"last graph held   {rmse('hold_last'):.2f}")
   print(f"edges predicted   {rmse('recursive'):.2f}")
   print(f"edges known       {rmse(known=True):.2f}")

.. code-block:: text

   last state held   1.28
   last graph held   0.30
   edges predicted   0.17
   edges known       0.16

These are root mean square errors over eight steps on ten unseen recordings. Predicting the
links removes about 40% of the error of holding the last graph and is nearly as good as
knowing them. Two other seeds gave the same picture: 0.26 falls to 0.18, and 0.33 to 0.17.

How it works
------------

After each step a small network scores pairs of nodes from their latent states. The scores,
between 0 and 1, become edge weights of the next step. ``fit`` adds a classification loss on
the observed next edges. With a config attached, ``predict`` and ``evaluate`` use predicted
edges unless you pass ``future_topologies`` or ``topology_policy="hold_last"``.

``candidate_k`` is the number of partners scored per node (default 8). Current neighbors
come first and random nodes fill the rest, and the set stays the same for the whole forecast.
A link outside it can never form, so set ``candidate_k`` as large as you can afford;
``topology_head="dense_mlp"`` scores all pairs, up to 64 nodes.

.. _changing-node-sets:

Changing node sets
------------------

Every snapshot of a sequence has the same number of rows. For nodes that join or leave,
allocate rows for all of them and mark who is present:
``GraphSnapshotSequence(..., allow_node_churn=True, presence_masks=mask)`` with ``mask`` of
shape ``(time, nodes)``. Losses skip absent nodes.
:class:`~koopman_graph.data.EntityRemap` and
:func:`~koopman_graph.data.remap_node_features` copy your node identifiers into those rows.
You supply the mapping; the library does not match identities.

Limits
------

* Predicted links have a direction. Use ``koopman_adjacency="random_walk"`` or
  ``"dual_random_walk"`` with a topology head. The default ``"symmetric"`` normalization
  assumes equal weights both ways; with one-way weights it is unbounded, the ``"stable"``
  guarantee does not hold, and training can diverge. ``fit`` warns.
* The held-last graph is a strong reference when edges change slowly. Compare with it.
* Topology heads work for homogeneous graphs only, not for typed graphs or hypergraphs, and
  cannot be combined with ``learn_topology="self_adaptive"``, which learns one fixed graph.
* :class:`~koopman_graph.baselines.GraphDMDBaseline` trains on changing edges and accepts known
  future ones, but it cannot predict edges.

Tutorials: `18 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/18_networked_koopman_dynamic_topology.ipynb>`__ (known future edges), `50 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/50_graph_state_closure.ipynb>`__ (predicted edges), `41 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/41_node_churn_presence_masks.ipynb>`__ (nodes that come and
go), `28 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/28_adaptive_topology_learning.ipynb>`__ (learning one fixed graph). API: :class:`~koopman_graph.data.GraphDynamicsConfig`.
