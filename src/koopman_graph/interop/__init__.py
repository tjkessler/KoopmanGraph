"""Exchange data with deeptime and TopologicX.

The other library is imported when a function needs it, so importing this package works
without it. Trajectory conversion needs the ``msm`` extra
(:func:`~koopman_graph.interop.trajectory_features_to_deeptime`,
:func:`~koopman_graph.interop.trajectory_features_from_deeptime`).
:func:`~koopman_graph.interop.incidence_tensors_from_arrays` needs no extra.
"""

from koopman_graph.interop.deeptime import (
    require_deeptime,
    trajectory_features_from_deeptime,
    trajectory_features_to_deeptime,
)
from koopman_graph.interop.topologicx import incidence_tensors_from_arrays

__all__ = [
    "incidence_tensors_from_arrays",
    "require_deeptime",
    "trajectory_features_from_deeptime",
    "trajectory_features_to_deeptime",
]
