Large networks
==============

*My network has thousands of nodes. What still works, and what do I use instead?*

Forecasting and training scale well: one step costs a sparse product with the adjacency
matrix and two :math:`d \times d` products per node. What does not scale is anything that
builds the network operator

.. math::

   K_{\mathrm{eff}} = I_N \otimes K_{\mathrm{self}} + \hat A \otimes K_{\mathrm{nbr}},

a matrix with :math:`(Nd)^2` entries for :math:`N` nodes and :math:`d` latent dimensions.
You need this page once :math:`Nd` passes a few thousand and you want modes, an inverse, or
a stability check.

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - You want
     - Default cost
     - At large :math:`N`
   * - A bound on growth
     - free with the ``"stable"`` parameterization
     - the same, for every undirected graph
   * - All eigenvalues
     - eigendecomposition of :math:`\hat A`, :math:`O(N^3 + N d^3)`; the modes take
       :math:`(Nd)^2` numbers
     - the curve below, or the leading ones with ``koopman_sparsity="distributed"``
   * - The inverse step (backward loss, smoothing)
     - dense :math:`Nd \times Nd` inverse
     - ``koopman_sparsity="block_diagonal"`` (approximate: drops coupling from the inverse)
       or ``"distributed"`` (iterative)
   * - Continuous time
     - dense matrix exponential per distinct interval
     - discrete time, or fewer latent dimensions
   * - Training memory
     - all snapshots at once
     - ``fit(window_length=..., batch_size=...)`` and
       :class:`~koopman_graph.data.NeighborWindowSampler`

Read the spectrum without the network
-------------------------------------

Every eigenvalue :math:`\mu` of :math:`\hat A` contributes the eigenvalues of one small
matrix, :math:`K_{\mathrm{self}} + \mu K_{\mathrm{nbr}}`. For an undirected graph with
nonnegative weights and the symmetric or random-walk normalization, :math:`\mu` lies in
:math:`[-1, 1]`. So a scan over :math:`\mu` covers the spectrum on *every* such graph,
whatever its size, in milliseconds. This does not hold for ``"laplacian"`` and
``koopman="hodge"``, whose :math:`\mu` grows with the degree.

.. code-block:: python

   import torch

   K_self = torch.tensor([[0.70, -0.30], [0.30, 0.70]], dtype=torch.float64)
   K_nbr = torch.tensor([[0.15, 0.05], [-0.05, 0.15]], dtype=torch.float64)

   mu = torch.linspace(-1, 1, 201, dtype=torch.float64)
   blocks = K_self + mu[:, None, None] * K_nbr
   radius = torch.linalg.eigvals(blocks).abs().amax(dim=-1)
   print(f"largest modulus {radius.max():.3f} at mu = {mu[radius.argmax()]:.0f}")

.. code-block:: text

   largest modulus 0.886 at mu = 1

The network is stable on every undirected graph, because the largest modulus is below 1. A
connected graph always has :math:`\mu = 1`, so 0.886 is reached. Take the two matrices from
a fitted model as ``model.koopman.K_self`` and ``model.koopman.K_nbr``.

Leading modes of one large graph
--------------------------------

:class:`~koopman_graph.operators.MatrixFreeGraphLinearOperator` applies
:math:`K_{\mathrm{eff}}` without storing it and finds the leading eigenvalues with an
Arnoldi iteration. Here :math:`Nd = 4200`:

.. code-block:: python

   from torch_geometric.utils import barabasi_albert_graph

   from koopman_graph.operators import MatrixFreeGraphLinearOperator

   torch.manual_seed(0)
   edges = barabasi_albert_graph(2100, 4)
   operator = MatrixFreeGraphLinearOperator(
       K_self, K_nbr, edge_index=edges, num_nodes=2100
   )
   leading = operator.leading_eigpairs(2, tol=1e-6)
   print(f"modulus {leading.eigenvalues[0].abs():.3f}, converged {leading.converged}")

   state = torch.randn(4200, dtype=torch.float64)
   recovered = operator.solve(operator.matvec(state), tol=1e-10, max_iters=200)
   print("inverse step recovers the state:", torch.allclose(recovered, state))

.. code-block:: text

   modulus 0.886, converged True
   inverse step recovers the state: True

A model built with ``koopman="graph"`` and ``koopman_sparsity="distributed"`` uses the same
routines inside :meth:`~koopman_graph.model.GraphKoopmanModel.spectrum` and the inverse step.
:class:`~koopman_graph.operators.PolynomialGraphLinearOperator` covers more than one hop.

Limits
------

* :math:`Nd = 4096` is the size above which the library refuses to assemble a dense matrix in
  :class:`~koopman_graph.operators.MatrixFreeGraphLinearOperator`, in
  ``stability_certificate(kind="schur")``, and in the eigenvalue penalty of operators
  without the block form. ``model.spectrum`` with default settings has no such stop: at
  :math:`Nd = 20\,000` the modes alone take 3.2 GB in single precision.
* Arnoldi returns each distinct eigenvalue once, with one mode shape. It is slow when many
  eigenvalues have nearly the same modulus, as on long chains and grids, and raises if the
  leading ones do not converge.
* The iterative inverse converges only while neighbor coupling is weak compared with
  :math:`K_{\mathrm{self}}`. It raises otherwise.
* ``adjacency="dual_random_walk"`` has two filters that do not share eigenvectors, so the
  scan over :math:`\mu` does not apply. Neither does it to typed graphs and hypergraphs.
* ``koopman_sparsity="distributed"`` is a numerical method on one machine. Training on
  several GPUs is separate (:mod:`koopman_graph.distributed`) and does not shrink these
  matrices.
* ``DiffConv`` layers, hypergraph filters, and ``learn_topology="self_adaptive"`` store
  :math:`N \times N` matrices.

Tutorial: `29 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/29_large_graph_block_diagonal.ipynb>`__ (training on parts of a large graph). API:
:class:`~koopman_graph.operators.LinearOperatorProtocol`,
:class:`~koopman_graph.operators.GraphKoopmanOperator`.
