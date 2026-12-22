Reaction networks
=================

*Can a learned operator recover the true time scales of a chemical system?*

:mod:`koopman_graph.datasets.reaction` lets you test that. It turns mass-action reaction
networks into graph data whose answer is known: species are nodes, stoichiometry gives the
edges, and the eigenvalues of the kinetics are stored next to the data. Use it to check a
modeling choice where the truth is available, before you apply it to measured kinetics.

Minimal example
---------------

The chain :math:`S_0 \to S_1 \to S_2 \to S_3` with rates 1, 0.5, and 0.25 is linear, so
dynamic mode decomposition (DMD, a least-squares operator on the whole state) should find
the rates exactly:

.. code-block:: python

   import dataclasses

   import torch

   from koopman_graph.baselines import DMDBaseline
   from koopman_graph.datasets import ReactionNetworkBenchmark
   from koopman_graph.datasets.reaction import element_balance_violation

   chain = ReactionNetworkBenchmark.generate(
       "reaction_chain_v1", num_trajectories=4, num_timesteps=48
   )
   chain = dataclasses.replace(chain, transform=None)  # raw concentrations, not logs
   train, test = chain.sequence(0), chain.sequence(1)

   dmd = DMDBaseline(time_step=chain.card["time_step"]).fit(train)
   rates = dmd.spectrum().growth_rates
   print("fitted rates", " ".join(f"{rate:.2f}" for rate in rates))
   print("true rates  ", *chain.card["oracle"]["dynamic_eigenvalues_real"])

   forecast = dmd.predict(test[0], len(test) - 1)
   states = torch.stack([s.x for s in [test[0], *forecast]]).squeeze(-1).double()
   drift = element_balance_violation(states, states[0], chain.system.element_matrix)
   print("mass conserved:", bool(drift.abs().max() < 1e-4))

.. code-block:: text

   fitted rates 0.00 -0.25 -0.50 -1.00
   true rates   -0.25 -0.5 -1.0
   mass conserved: True

The extra rate 0 is the conserved total mass.

What is in a dataset
--------------------

:meth:`~koopman_graph.datasets.ReactionNetworkBenchmark.dataset_ids` lists six systems: the
linear chain, Michaelis-Menten enzyme kinetics, the Brusselator oscillator, the van de Vusse
stirred tank with two control inputs, a random network, and a hydrogen-oxygen mechanism that
needs the ``[cantera]`` extra. Each comes as a *card*, a JSON record with the rate laws, time
step, initial ranges, units, license, and the known answer:

* **equilibrium** reached from the middle of the initial ranges;
* **rates**: the eigenvalues :math:`\lambda` of the Jacobian
  :math:`J = N\, \partial r / \partial c` there, where :math:`\dot c = N\, r(c)`,
  :math:`N` is the stoichiometric matrix, and :math:`r` the reaction rates. A discrete
  operator with step :math:`\Delta t` should have the eigenvalues
  :math:`e^{\lambda \Delta t}`;
* **conservation laws** :math:`W` with :math:`W N = 0`. Each gives an operator eigenvalue 1.

For nonlinear systems the rates describe the final approach to that one equilibrium. Other
initial totals lead to another equilibrium; recompute with
:func:`~koopman_graph.datasets.reaction.equilibrium` and
:func:`~koopman_graph.datasets.reaction.oracle_spectrum`.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Choice
     - Options
   * - Graph
     - ``sequence(i, graph_encoding="species_influence")``: a directed edge from each reactant
       to every species its reaction changes. ``"reaction_hyperedge"``: one hyperedge per
       reaction. :func:`~koopman_graph.datasets.reaction.species_reaction_bipartite`: species
       and reactions as two node types
   * - Features
     - Four cards use :math:`\log \max(c, \varepsilon)`, the others raw concentrations. Set
       ``transform=None`` for raw values
   * - Noise
     - ``generate(..., simulator="ssa")`` draws random reaction events (Gillespie) instead of
       solving the rate equations
   * - Split
     - :meth:`~koopman_graph.datasets.ReactionNetworkBenchmark.split` separates whole
       trajectories, 70/10/20

Recommended workflow
--------------------

1. Fit DMD and polynomial EDMD, and report their error next to holding the last value.
2. Fit a graph model. Influence edges are one-way, so use
   ``koopman_adjacency="dual_random_walk"``. Give each species its own identity, for example a
   one-hot feature: a shared encoder cannot tell apart two species with the same
   neighborhood, although their rates differ.
3. Keep only modes with a small residual on held-out trajectories
   (:doc:`spectral_diagnostics`), then compare their time scales with the card.
4. If atoms must balance exactly, model raw concentrations with
   :class:`~koopman_graph.nn.LinearConservingDecoder`.

Expect step 1 to be hard to beat. In tutorial 56, polynomial EDMD forecasts Michaelis-Menten
kinetics several times more accurately than the neural model.

Limits
------

* **Logarithms stop at the floor.** A species that decays below :math:`\varepsilon` looks
  frozen. The operator then shows a slow mode without a chemical counterpart, and the element
  balance is off by up to :math:`\varepsilon` per species.
* **Exact balance needs one atom budget.**
  :class:`~koopman_graph.nn.LinearConservingDecoder` projects onto fixed totals, so all
  trajectories must share them. It works on raw concentrations only, and models that contain
  it cannot be saved with ``save``.
* **Fast reactions** that finish within one sample are invisible.
* **Rate constants are baked in.** An operator fitted at one temperature is wrong at another.
  See :doc:`time_conditioning`.
* **Hyperedge models** are discrete in time. Neither they nor models with inputs can be
  exported, and :class:`~koopman_graph.mpc.KoopmanMPC` needs a per-node operator.
* The systems have a few species. The hydrogen-oxygen data are simulations of a published
  mechanism, not measurements.

Tutorials: `55 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/55_reaction_network_oracles.ipynb>`__ (time scales from concentration data, with noise), `56 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/56_reaction_network_koopman.ipynb>`__ (polynomials
against a neural model, and exact atom balance).
Dataset cards: :doc:`data`. API: :mod:`koopman_graph.datasets.reaction`.
