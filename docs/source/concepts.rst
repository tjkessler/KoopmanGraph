Koopman operators on graphs
===========================

This page explains the idea behind the library, how to read what it returns, and what
can go wrong. It assumes linear algebra and nothing else.

One linear step, shared by all nodes
------------------------------------

.. figure:: _static/figures/concept.png
   :alt: Node measurements and a graph go in. One linear step, built from a self matrix and a neighbor matrix shared by all nodes, gives forecasts, modes, transfer to other graphs, and with a neural lift a stability bound.
   :width: 100%

Take a network of :math:`N` nodes with a few measurements :math:`x_i(t)` at each one.
First describe every node by a vector of :math:`d` coordinates :math:`z_i(t)`, the
*lift*. Then assume that one step in time is linear:

.. math::

   z_i(t+1) = K_{\mathrm{self}}\, z_i(t)
   + \sum_j \hat{A}_{ij}\, K_{\mathrm{nbr}}\, z_j(t).

:math:`K_{\mathrm{self}}` says how a node evolves on its own. :math:`K_{\mathrm{nbr}}`
says how it responds to its neighbors. Both are small :math:`d \times d` matrices, and
every node uses the same two. :math:`\hat{A}` says how neighbors act:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - ``adjacency=``
     - A node responds to
     - Typical systems
   * - ``"random_walk"``
     - the average of its neighbors
     - opinions, traffic, contact rates per person
   * - ``"laplacian"``
     - the sum of the differences to its neighbors
     - diffusion, circuits, power grids
   * - ``"symmetric"``
     - a sum weighted by both degrees
     - few physical ones: with unequal degrees, equal values do not stay equal
   * - ``"dual_random_walk"``
     - upstream and downstream averages, separately
     - transport, food webs

On a network with unequal degrees this choice can decide everything. If you are not sure,
let :func:`~koopman_graph.baselines.select_graph_dmd` choose on recordings that it holds out
(:doc:`identification`). `Tutorial 57
<https://github.com/tjkessler/KoopmanGraph/blob/main/examples/57_grid_waves_unseen_network.ipynb>`_
does it by hand. ``"laplacian"`` is available for least-squares fits. For a neural model on an undirected
graph, use ``koopman="hodge"``, which is the same coupling with one hop.

Stack all nodes and the whole network obeys one linear map,

.. math::

   K_{\mathrm{eff}} = I_N \otimes K_{\mathrm{self}} + \hat{A} \otimes K_{\mathrm{nbr}}.

Nothing in :math:`K_{\mathrm{self}}` or :math:`K_{\mathrm{nbr}}` depends on the number
of nodes. That is why a model fitted on small networks can be applied to a large one:
only :math:`\hat{A}` changes.

Why a linear model can describe a nonlinear system
--------------------------------------------------

Koopman's observation is that a nonlinear system becomes linear if you follow enough
*functions* of the state instead of the state itself. A small example:

.. math::

   x_1^+ = 0.9\, x_1, \qquad x_2^+ = 0.5\, x_2 + 0.4\, x_1^2 .

The second equation is nonlinear. Add :math:`x_1^2` as a third coordinate and the
system is exactly linear, because :math:`(x_1^2)^+ = 0.81\, x_1^2`. Least squares finds
it from data:

.. code-block:: python

   import numpy as np

   x = np.random.default_rng(0).uniform(-1, 1, (200, 2))
   after = np.stack([0.9 * x[:, 0], 0.5 * x[:, 1] + 0.4 * x[:, 0] ** 2], axis=1)

   def lift(x):
       return np.column_stack([x, x[:, 0] ** 2])

   K = np.linalg.lstsq(lift(x), lift(after), rcond=None)[0].T
   print(np.linalg.eigvals(K).round(3))

.. code-block:: text

   [0.9  0.81 0.5 ]

For most systems no finite set of functions is exact, and the lift is a choice that
you test on held-out data. The library offers three:

* **The measurements themselves**, or their products
  (:class:`~koopman_graph.baselines.GraphDMDBaseline` with ``dictionary="affine"`` or
  ``"quadratic"``).
* **Delays**: the last few readings at each node (``delays=12``). This recovers
  quantities you do not measure, such as a velocity.
* **A learned lift**: a graph neural network finds the coordinates and a second one maps
  them back (:class:`~koopman_graph.model.GraphKoopmanModel`).

Reading the spectrum
--------------------

A linear map is understood through its eigenvalues. Each eigenvalue :math:`\lambda`
belongs to a *mode*: a pattern over the network that keeps its shape while it
oscillates, grows, or decays. With :math:`\Delta t` between snapshots,

.. list-table::
   :header-rows: 1
   :widths: 34 34 32

   * - Quantity
     - Formula
     - In :class:`~koopman_graph.spectrum_types.KoopmanSpectrum`
   * - Growth rate (negative: decay)
     - :math:`\ln|\lambda| / \Delta t`
     - ``growth_rates``
   * - Frequency, cycles per unit time
     - :math:`\arg\lambda / (2\pi\,\Delta t)`
     - ``frequencies``
   * - Magnitude per step (below 1: stable)
     - :math:`|\lambda|`
     - ``magnitudes``
   * - Damping ratio (0: rings for ever, 1: no swing)
     - :math:`-\operatorname{Re} s / |s|` with :math:`s = \ln\lambda / \Delta t`
     - ``damping_ratios``
   * - Share of each node in each mode
     - :math:`|v_{ki} w_{ik}|`, summed per node
     - ``participation(num_nodes)``

.. figure:: _static/figures/physics.png
   :alt: Top: learned oscillation frequencies and growth rates lie close to the exact curves for an unseen 300-node grid. Bottom: the shapes of three slow modes with learned and exact periods.
   :width: 100%

   Modes of a simulated power grid. The operator was fitted on eight 30-node grids;
   everything here is for a 300-node grid it has never seen. Top: frequency and growth
   rate of every third mode against the exact values of the linearized grid. Bottom: three
   slow modes, in which red and blue regions swing against each other. Periods and decay
   times are learned; the shapes are eigenvectors of the graph Laplacian. The parameters
   are illustrative: in a real grid these modes are faster and less damped.

The shared matrices give the spectrum on *any* graph. Every eigenvalue :math:`\mu` of
:math:`\hat{A}` contributes the :math:`d` eigenvalues of the small matrix
:math:`K_{\mathrm{self}} + \mu K_{\mathrm{nbr}}`, with one more term per extra hop (the
figure uses two hops, so three matrices). For the Laplacian, used in the figure,
small values of :math:`\mu` are smooth patterns that vary slowly over the network and large
values are rough ones. The upper panels are therefore a dispersion relation: frequency and
damping as a function of how rough the pattern is.

Two offsets are worth understanding, because you will meet both in your own data.

* **Frequencies are 2.5% low because the system is nonlinear.** The exact curve is for
  infinitely small swings. The training transients are large enough to feel the softening
  of the sine in the swing equation, and a linear fit averages over that. On transients
  half as large the offset is 0.6%.
* **Decay is about 12% too fast because of measurement noise.** Noise biases least
  squares toward faster decay, and small signals suffer most: on transients half as large
  the bias is 46%. More data hardly help (11% with 64 training grids instead of eight).
  Delay coordinates do: ``delays=4`` brings it to 1%. To report a decay rate, fit with
  ``correct_noise=True``, which removes the bias and gives an interval
  (:doc:`spectral_diagnostics`).

For the same reason the uniform mode, whose growth rate is exactly 0 because only angle
differences matter, comes out at -0.008 per second.

Two ways to fit
---------------

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * -
     - Least squares
     - Neural lift
   * - Class
     - :class:`~koopman_graph.baselines.GraphDMDBaseline`
     - :class:`~koopman_graph.model.GraphKoopmanModel`
   * - Cost
     - under a second, no tuning
     - seconds to minutes, seeds and settings matter
   * - Use it when
     - always, first
     - you cannot guess the right observables, and it beats least squares on held-out
       forecasts
   * - Exact when
     - the lifted dynamics are linear
     - never guaranteed

Training a lift has a trap. Good one-step predictions do not determine the eigenvalues.
Any invertible matrix :math:`T` can move from the operator into the encoder,
:math:`K \to K T^{-1}` and :math:`z \to T z`, without changing the prediction, and that
changes the eigenvalues of :math:`K`.
The default training objective adds terms that remove this freedom: the lift must be
invertible, and the lifted state itself must follow the operator over several steps.

.. figure:: _static/figures/spectrum-identification.png
   :alt: Eigenvalues in the complex plane for three fits. Training on one-step error gives wrong eigenvalues, default training and least squares match the exact ones.
   :width: 100%

   Eigenvalues found for an unseen 60-node network whose exact spectrum (black) is
   known. Left and center: the same neural model and data, three random seeds each, with
   two training objectives. Right: least squares.

If you choose your own loss weights and leave those terms out,
:meth:`~koopman_graph.model.GraphKoopmanModel.spectrum` warns that the eigenvalues are
not determined.

Keeping long forecasts bounded
------------------------------

An eigenvalue slightly above 1 is invisible after one step and ruins a forecast after
fifty. ``koopman_parameterization="stable"`` builds :math:`K_{\mathrm{self}}` and
:math:`K_{\mathrm{nbr}}` so that every eigenvalue of :math:`K_{\mathrm{eff}}` stays below
a limit you set, on every undirected graph, while oscillation remains possible.

.. figure:: _static/figures/transfer.png
   :alt: On unseen oscillator networks, the stable neural operator and quadratic least squares have the lowest forecast error. The unconstrained neural operator diverges.
   :width: 85%

   Forecasts on unseen networks of 60 nonlinear oscillators, trained on eight networks
   of 15. Every model is given the natural frequency of each oscillator. Lines are medians
   over five test networks and three seeds; bands show the range over seeds. The constraint makes the difference beyond ten steps.

What can go wrong
-----------------

**Modes that are not there.** Any fit returns eigenvalues, also for noise. A residual on
data that was not used in the fit exposes modes that do not predict their own next step.

.. figure:: _static/figures/trust.png
   :alt: Left: 36 fitted eigenvalues that look alike. Right: residuals on a second recording separate the six modes of the oscillations from thirty noise modes.
   :width: 100%

   Three decaying oscillations recorded next to 30 channels of white noise, 40 snapshots.
   Conjugate pairs of eigenvalues coincide on the right.
   The eigenvalues alone do not show which to trust. Residuals on a second recording do:
   all six modes of the oscillations pass and no noise mode does. Slow drifts can pass
   too; see :doc:`spectral_diagnostics`.

**Nodes that follow different rules.** The model gives every node the same two matrices.
If nodes come in known kinds, fit one rule per kind (:ref:`kinds`), or use a typed graph in a
neural model (``koopman="hetero_graph"``). Otherwise expect an average.

**Sampling that is too slow.** An oscillation needs more than two snapshots per period.
Faster ones appear at a wrong, lower frequency.

**Conditions you did not observe.** A forecast is only as good as the range of states in
the training data. This holds for least squares and for neural lifts.

**One-way edges.** The default normalization assumes that every edge has its reverse. For
directed influence use ``adjacency="dual_random_walk"``.

Further reading
---------------

* B. O. Koopman, *Hamiltonian systems and transformation in Hilbert space* (1931),
  `doi:10.1073/pnas.17.5.315 <https://doi.org/10.1073/pnas.17.5.315>`_. The original idea.
* S. L. Brunton, M. Budišić, E. Kaiser, J. N. Kutz, *Modern Koopman theory for dynamical
  systems* (2022), `doi:10.1137/21M1401243 <https://doi.org/10.1137/21M1401243>`_. A broad
  review.
* Y. Li, H. He, J. Wu, D. Katabi, A. Torralba, *Learning compositional Koopman operators
  for model-based control* (2020), `OpenReview <https://openreview.net/forum?id=H1ldzA4tPr>`_.
  Shared blocks for interacting objects, the form used here.
* M. Knight, K. Leeming, G. Nason, M. Nunes, *Generalized network autoregressive processes
  and the GNAR package* (2020), `doi:10.18637/jss.v096.i05
  <https://doi.org/10.18637/jss.v096.i05>`_. The statistical view of linear models on
  networks with delays.
* K. Fujii, Y. Kawahara, *Dynamic mode decomposition in vector-valued reproducing kernel
  Hilbert spaces for extracting dynamical structure among observables* (2019),
  `doi:10.1016/j.neunet.2019.04.020 <https://doi.org/10.1016/j.neunet.2019.04.020>`_. An
  earlier graph DMD, for sequences of adjacency matrices.
* M. J. Colbrook, A. Townsend, *Rigorous data-driven computation of spectral properties
  of Koopman operators for dynamical systems* (2024),
  `doi:10.1002/cpa.22125 <https://doi.org/10.1002/cpa.22125>`_. Residuals that expose
  spurious modes.
* F. Fan, B. Yi, D. Rye, G. Shi, I. R. Manchester, *Learning stable Koopman embeddings for
  identification and control* (2024), `arXiv:2401.08153 <https://arxiv.org/abs/2401.08153>`_.
  Stability by construction.

The :doc:`quickstart` puts this into practice, and the figures on this page can be
regenerated with the scripts in
`docs/figures <https://github.com/tjkessler/KoopmanGraph/tree/main/docs/figures>`_.
