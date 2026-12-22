Control
=======

.. py:module:: koopman_graph.mpc
   :synopsis: Model predictive control.

.. py:module:: koopman_graph.env
   :synopsis: Reinforcement-learning environment.

.. py:currentmodule:: None

Fit a model with ``control_dim > 0``, then plan inputs with
:class:`~koopman_graph.mpc.KoopmanMPC`, which solves a quadratic program at every step and
needs the default per-node operator. To train a reinforcement-learning policy on the fitted
model instead, use the environment.

Model predictive control
------------------------

The tube version leaves a margin for model error, so constraints are violated less often.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.mpc.KoopmanMPC
   ~koopman_graph.mpc.TubeKoopmanMPC
   ~koopman_graph.mpc.TubeMPCReport
   ~koopman_graph.mpc.ensemble_residual_radii

Reinforcement learning
----------------------

Needs the ``rl`` extra.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.env.GraphKoopmanEnv
   ~koopman_graph.env.flatten_latent
   ~koopman_graph.env.unflatten_latent
