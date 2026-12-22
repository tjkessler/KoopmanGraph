"""Model predictive control with a fitted Koopman model.

At every step the controller plans the inputs for the next few steps, applies the first
one, and plans again from the new state. Because the latent dynamics are linear, each
plan is a quadratic program that OSQP solves quickly (``pip install
"koopman-graph[mpc]"``).

:class:`~koopman_graph.mpc.KoopmanMPC` tracks a reference with limits on inputs and
outputs. :class:`~koopman_graph.mpc.TubeKoopmanMPC` leaves a margin for model error,
taken from prediction intervals, and reports how often limits are violated.

Both need a per-node operator in discrete time with ``control_dim > 0``. One input
vector acts on all nodes, and outputs are averages over nodes. To keep individual nodes
within limits, leave a margin and check ``node_violation_rate`` in
:class:`~koopman_graph.mpc.TubeMPCReport`.

References
----------
Korda, M. and Mezić, I. (2018). Linear predictors for nonlinear dynamical
systems: Koopman operator meets model predictive control. *Automatica*, 93,
149–160.
Zhang, X., Pan, W., Scattolini, R., Yu, S., and Xu, X. (2022). Robust tube-based model
predictive control with Koopman operators. *Automatica*, 137, 110114.
(``Zhang2022TubeMPC``)
"""

from koopman_graph.mpc.controller import KoopmanMPC
from koopman_graph.mpc.tube import (
    TubeKoopmanMPC,
    TubeMPCReport,
    ensemble_residual_radii,
)

__all__ = [
    "KoopmanMPC",
    "TubeKoopmanMPC",
    "TubeMPCReport",
    "ensemble_residual_radii",
]
