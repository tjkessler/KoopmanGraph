Networks of different sizes
===========================

*I fitted a model on small networks. What can I expect on a large one?*

Read this if you train on graphs of one size and predict on another, or want to test
transfer before you trust it. The fitted matrices :math:`K_{\mathrm{self}}` and
:math:`K_{\mathrm{nbr}}` do not depend on the number of nodes, so they apply to any graph.
Whether they are *right* there is a question about the graphs: do large ones look like
bigger samples of the same kind of network?

A **graphon** makes "the same kind" precise. It is a symmetric function
:math:`W(u, v) \in [0, 1]`. Give each node a position :math:`u_i` drawn uniformly from
:math:`[0, 1]` and link nodes :math:`i` and :math:`j` with probability
:math:`W(u_i, u_j)`. Graphs of every size drawn from one :math:`W` form a family with a
common limit (`Lovász and Szegedy, 2006 <https://doi.org/10.1016/j.jctb.2006.05.002>`_).

Example: train on 20 nodes, predict on 1280
-------------------------------------------

:func:`~koopman_graph.operators.sample_graphon_adjacency` draws such graphs. The product
graphon :math:`W(u, v) = uv` has a few well-connected nodes and many sparse ones. The
dynamics are diffusion with a cubic loss, so no linear model is exact:

.. code-block:: python

   import torch
   from torch_geometric.data import Data

   from koopman_graph import GraphSnapshotSequence, MultiTrajectory
   from koopman_graph.baselines import GraphDMDBaseline
   from koopman_graph.graph_utils import symmetric_normalized_adjacency_matvec
   from koopman_graph.operators import sample_graphon_adjacency

   def simulate(num_nodes, steps=11):
       edges = sample_graphon_adjacency(num_nodes, kernel="product")
       x = 2 * torch.rand(num_nodes, 1, dtype=torch.float64)
       snapshots = [Data(x=x, edge_index=edges)]
       for _ in range(steps - 1):
           neighbors = symmetric_normalized_adjacency_matvec(edges, x, num_nodes=num_nodes)
           x = 0.4 * x + 0.55 * neighbors - 0.05 * x**3
           snapshots.append(Data(x=x, edge_index=edges))
       return GraphSnapshotSequence(snapshots)

   torch.manual_seed(0)
   train = MultiTrajectory([simulate(20) for _ in range(8)])
   model = GraphDMDBaseline(dictionary="linear", adjacency="symmetric").fit(train)

   print("nodes  error  hold-last  slowest  next")
   for num_nodes in (20, 80, 320, 1280):
       test = simulate(num_nodes)
       truth = torch.stack([s.x for s in list(test)[1:]])
       forecast = torch.stack([s.x for s in model.predict(test[0], 10)])
       error = (forecast - truth).norm() / truth.norm()
       hold = (test[0].x - truth).norm() / truth.norm()
       modes = model.spectrum(test[0].edge_index, num_nodes).magnitudes
       print(f"{num_nodes:5d}  {error:.2f}   {hold:.2f}       {modes[0]:.2f}     {modes[1]:.2f}")

.. code-block:: text

   nodes  error  hold-last  slowest  next
      20  0.09   2.14       0.91     0.77
      80  0.07   1.17       0.91     0.50
     320  0.07   1.27       0.91     0.40
    1280  0.07   1.26       0.91     0.34

The relative error does not grow with the size of the network, here 64 times the training
size.

How to read the result
----------------------

Each eigenvalue :math:`\mu` of the normalized adjacency matrix gives the network the
eigenvalues of :math:`K_{\mathrm{self}} + \mu K_{\mathrm{nbr}}` (see :doc:`matrix_free`).

* On a connected graph the largest :math:`\mu` is always 1. Here it belongs to the slowest
  mode, which is therefore the same at every size and dominates long forecasts.
* The other :math:`\mu` of a dense random graph shrink as nodes gain neighbors, so the
  remaining modes gather around the eigenvalues of :math:`K_{\mathrm{self}}`. That is the
  last column.
* Small training graphs with varied structure cover a wide range of :math:`\mu`. A single
  large, dense graph covers a narrow one and determines :math:`K_{\mathrm{nbr}}` poorly.

To estimate :math:`W` from data, pass several graphs *on the same nodes* to
:func:`~koopman_graph.operators.estimate_graphon`. It returns the edge density
(``kernel_family="constant"``), one connectivity score per node (``"product"``), or a
low-rank table of link probabilities (``"low_rank"``).

For your own data, hold out whole graphs rather than time steps.
:func:`~koopman_graph.analysis.evaluate_topology_transfer` does this for neural models and
always reports a per-node model next to the coupled one.

Limits
------

* Both functions build an :math:`N \times N` table. The estimator refuses more than 256 nodes
  and graphs of different sizes.
* ``"product"`` assumes positions spread evenly over :math:`[0, 1]`; scores are biased
  otherwise.
* A graphon describes dense families, where the number of neighbors grows with :math:`N`. Road
  networks and power grids are not of this kind: their neighbor counts stay fixed. Test
  transfer on held-out graphs there. Error bounds for graph neural networks across sizes
  (`Ruiz, Chamon, and Ribeiro, 2023 <https://doi.org/10.1109/TSP.2023.3297848>`_) assume
  graphs sampled from a graphon.
* Learned edges, orbit ties, and one-hot node identities tie a model to one node set. Such
  models do not transfer.

Tutorials: `37 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/37_cross_topology_transfer.ipynb>`__ (from 15 to 240 oscillators), `57 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/57_grid_waves_unseen_network.ipynb>`__ (a power grid that was never
measured). Results with several seeds: :doc:`benchmarks`. API: :func:`~koopman_graph.operators.sample_graphon_adjacency`,
:class:`~koopman_graph.operators.GraphonEstimate`.
