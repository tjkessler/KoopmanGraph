Reaction networks
=================

.. py:module:: koopman_graph.datasets.reaction
   :synopsis: Reaction-network datasets.

.. py:currentmodule:: None

Build a mass-action reaction system, simulate it, and compare a fitted operator with the exact
linearization. :class:`~koopman_graph.datasets.ReactionNetworkBenchmark` generates complete,
seeded datasets; the other names let you build your own. The guide is :doc:`../reaction`.

Datasets
--------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.ReactionNetworkBenchmark
   ~koopman_graph.datasets.reaction.ReactionDataset
   ~koopman_graph.datasets.reaction.ReactionDatasetSplit
   ~koopman_graph.datasets.reaction.system_from_card
   ~koopman_graph.datasets.reaction.compute_card_oracle
   ~koopman_graph.datasets.reaction.LogConcentrationTransform
   ~koopman_graph.datasets.reaction.element_balance_violation

.. constants:: koopman_graph.datasets.reaction

   GraphEncoding: Graph attached to each snapshot.
   DEFAULT_LOG_FLOOR: Smallest concentration before the logarithm is taken.
   PAYLOAD_FORMAT: Tag written into saved datasets.
   PAYLOAD_FORMAT_VERSION: Version of the saved format.

Reaction systems
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.reaction.ReactionSystem
   ~koopman_graph.datasets.reaction.ArrheniusParams
   ~koopman_graph.datasets.reaction.check_element_balance
   ~koopman_graph.datasets.reaction.ElementBalanceReport
   ~koopman_graph.datasets.reaction.first_order_chain
   ~koopman_graph.datasets.reaction.reversible_dimerization
   ~koopman_graph.datasets.reaction.michaelis_menten
   ~koopman_graph.datasets.reaction.brusselator
   ~koopman_graph.datasets.reaction.lotka_volterra
   ~koopman_graph.datasets.reaction.van_de_vusse_cstr
   ~koopman_graph.datasets.reaction.VanDeVusseCSTR
   ~koopman_graph.datasets.reaction.sample_random_network
   ~koopman_graph.datasets.reaction.SampledReactionNetwork

.. constants:: koopman_graph.datasets.reaction

   GAS_CONSTANT_J_PER_MOL_K: Molar gas constant in J/(mol K).
   DEFAULT_CHAIN_RATE: Rate of the first step of ``first_order_chain``.
   DEFAULT_CHAIN_RATIO: Ratio between successive rates of ``first_order_chain``.
   DEFAULT_DIMERIZATION_RATES: Forward and reverse rate of ``reversible_dimerization``.
   DEFAULT_MICHAELIS_MENTEN_RATES: Binding, unbinding, and catalytic rate of
     ``michaelis_menten``.
   DEFAULT_BRUSSELATOR_PARAMS: ``(a, b)`` of ``brusselator``, in the oscillating regime.
   DEFAULT_LOTKA_VOLTERRA_RATES: ``(alpha, beta, gamma)`` of ``lotka_volterra``.
   VAN_DE_VUSSE_FEED_A: Nominal feed concentration of A in mol/L.
   VAN_DE_VUSSE_NOMINAL_DILUTION: Nominal dilution rate in 1/h.
   VAN_DE_VUSSE_NOMINAL_TEMPERATURE_K: Nominal reactor temperature in K.

Simulation
----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.reaction.integrate_reaction_system
   ~koopman_graph.datasets.reaction.integrate_rk4
   ~koopman_graph.datasets.reaction.integrate_expm
   ~koopman_graph.datasets.reaction.integrate_stiff
   ~koopman_graph.datasets.reaction.gillespie_ssa
   ~koopman_graph.datasets.reaction.SSATrajectory
   ~koopman_graph.datasets.reaction.bin_to_grid
   ~koopman_graph.datasets.reaction.propensities
   ~koopman_graph.datasets.reaction.require_scipy

.. constants:: koopman_graph.datasets.reaction

   IntegrationMethod: Available integrators.
   DEFAULT_MAX_EVENTS: Largest number of events in one stochastic simulation.

Exact answers
-------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.reaction.equilibrium
   ~koopman_graph.datasets.reaction.oracle_spectrum
   ~koopman_graph.datasets.reaction.OracleSpectrum
   ~koopman_graph.datasets.reaction.oracle_timescales
   ~koopman_graph.datasets.reaction.eigenvalue_timescales
   ~koopman_graph.datasets.reaction.conservation_laws
   ~koopman_graph.datasets.reaction.stoichiometric_rank
   ~koopman_graph.datasets.reaction.mass_action_jacobian
   ~koopman_graph.datasets.reaction.linear_rate_equations

Graphs of a reaction system
---------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.reaction.species_influence_graph
   ~koopman_graph.datasets.reaction.species_reaction_bipartite
   ~koopman_graph.datasets.reaction.reaction_hyperedge_index
   ~koopman_graph.datasets.reaction.reaction_directed_hyperedges

.. constants:: koopman_graph.datasets.reaction

   SPECIES_NODE: Node type of species.
   REACTION_NODE: Node type of reactions.
   REACTANT_RELATION: Edge type from a reactant to its reaction.
   PRODUCT_RELATION: Edge type from a reaction to its product.

Cantera mechanisms
------------------

These need the ``cantera`` extra.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.datasets.reaction.load_cantera_mechanism
   ~koopman_graph.datasets.reaction.CanteraMechanism
   ~koopman_graph.datasets.reaction.CanteraProvenance
   ~koopman_graph.datasets.reaction.simulate_cantera_reactor
   ~koopman_graph.datasets.reaction.CanteraReactorTrajectory
   ~koopman_graph.datasets.reaction.resolve_mechanism_path
   ~koopman_graph.datasets.reaction.mechanism_sha256
   ~koopman_graph.datasets.reaction.require_cantera

.. constants:: koopman_graph.datasets.reaction

   DEFAULT_MECHANISM: Mechanism file used when none is given.
   StateDependentPolicy: What to do with rates that are not mass action.
   CANTERA_CITATION_DOI: DOI of the Cantera release to cite.
   CANTERA_ILLUSTRATION_NOTE: Caution about the mechanisms bundled with Cantera, stored
     with every converted system.
