"""Forecasts of large graphs on a smaller graph.

:class:`~koopman_graph.hierarchical.HierarchicalGraphKoopmanModel` keeps a fraction of
the nodes, forecasts them with a :class:`~koopman_graph.model.GraphKoopmanModel`, and
interpolates the others. This is faster but loses detail. Compare ``predict(...,
resolution="coarse")`` with ``"fine"`` to see where, and compare with a model on the
full graph. With ``pool_ratios=(1.0,)`` all nodes are kept.
"""

from koopman_graph.hierarchical.model import HierarchicalGraphKoopmanModel
from koopman_graph.hierarchical.pooling import (
    PoolStep,
    ScatterUnpool,
    apply_pool_layer,
    build_pool_layer,
    pool_control,
    pool_control_sequence,
)

__all__ = [
    "HierarchicalGraphKoopmanModel",
    "PoolStep",
    "ScatterUnpool",
    "apply_pool_layer",
    "build_pool_layer",
    "pool_control",
    "pool_control_sequence",
]
