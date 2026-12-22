"""Molecular trajectories as contact graphs.

:func:`~koopman_graph.datasets.molecular.generate_synthetic_two_state` returns a
trajectory whose slow timescale is known exactly.
:func:`~koopman_graph.datasets.molecular.load_md_trajectory` reads your own simulation
(``md`` extra, which installs mdtraj).
:func:`~koopman_graph.datasets.molecular.contact_edge_index` turns coordinates into a
contact graph.
"""

from koopman_graph.datasets.molecular.contact_graph import (
    ContactGranularity,
    contact_edge_index,
)
from koopman_graph.datasets.molecular.md_io import (
    MDTrajectory,
    alanine_dipeptide_card,
    load_md_trajectory,
    require_mdtraj,
)
from koopman_graph.datasets.molecular.synthetic import (
    SyntheticTwoStateTrajectory,
    generate_synthetic_two_state,
    load_synthetic_two_state_metadata,
    synthetic_two_state_oracle_timescale,
    synthetic_two_state_slow_eigenvalue,
)

__all__ = [
    "ContactGranularity",
    "SyntheticTwoStateTrajectory",
    "MDTrajectory",
    "alanine_dipeptide_card",
    "contact_edge_index",
    "generate_synthetic_two_state",
    "load_md_trajectory",
    "load_synthetic_two_state_metadata",
    "require_mdtraj",
    "synthetic_two_state_oracle_timescale",
    "synthetic_two_state_slow_eigenvalue",
]
