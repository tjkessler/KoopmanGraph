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

   model = GraphDMDBaseline(dictionary="linear").fit(train)
   print("K_self", model.operator.K_self.detach().numpy().round(2).tolist())
   print("K_nbr", model.operator.K_nbr.detach().numpy().round(2).tolist())

   forecast = torch.stack([s.x for s in model.predict(test[0], 20)])
   truth = torch.stack([s.x for s in list(test)[1:]])
   print(f"error on an unseen 60-node graph: {(forecast - truth).norm() / truth.norm():.3f}")

.. code-block:: text

   K_self [[0.8, -0.45], [0.45, 0.8]]
   K_nbr [[0.05, -0.0], [0.1, 0.05]]
   error on an unseen 60-node graph: 0.002

Two settings are worth testing on a held-out recording. ``adjacency`` says how neighbors act:
``"random_walk"`` averages them, ``"laplacian"`` sums the differences to them
(:doc:`concepts`). ``filter_degree`` is the number of hops per step, and ``0`` ignores the
graph, which tells you whether the graph helps at all.

If one step is not linear in the measurements, change the lift: ``delays=12`` stacks the
last twelve readings at each node, and ``dictionary="quadratic"`` adds products. The
default ``"affine"`` adds a constant, which models an offset. It also adds one eigenvalue per
node that describes no dynamics (:doc:`faq`).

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

   one-step error 0.001
   spectral radius 0.99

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
* :class:`~koopman_graph.baselines.GraphDMDBaseline` does not use control inputs. For driven
  systems use :class:`~koopman_graph.baselines.DMDcBaseline` or a model with ``control_dim``.

Next: :doc:`spectral_diagnostics` to check the modes. Tutorials: `48 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/48_identification_invariance.ipynb>`__ (reports and
dictionary choice), `53 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/53_latent_rank_selection.ipynb>`__ (rank selection), `01 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/01_synthetic_graph.ipynb>`__ (least squares next to a neural model).
API: :mod:`koopman_graph.identification`.
