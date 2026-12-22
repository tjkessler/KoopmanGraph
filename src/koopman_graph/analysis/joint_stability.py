"""Stability bounds and certificates for the assembled network operator.

See :func:`~koopman_graph.analysis.gershgorin_radius_bound`,
:func:`~koopman_graph.analysis.schur_radius_bound`, and
:func:`~koopman_graph.analysis.lyapunov_joint_bound`.
"""

from __future__ import annotations

from koopman_graph.operators.joint_stability import (
    JOINT_BOUND_KINDS,
    MAX_JOINT_LYAPUNOV_SIZE,
    MAX_JOINT_SCHUR_SIZE,
    JointBoundKind,
    JointStabilityCertificate,
    build_joint_stability_certificate,
    gershgorin_radius_bound,
    joint_certificate_from_assembled,
    lyapunov_joint_bound,
    require_joint_assembled_size,
    schur_radius_bound,
)

__all__ = [
    "JOINT_BOUND_KINDS",
    "MAX_JOINT_LYAPUNOV_SIZE",
    "MAX_JOINT_SCHUR_SIZE",
    "JointBoundKind",
    "JointStabilityCertificate",
    "build_joint_stability_certificate",
    "gershgorin_radius_bound",
    "joint_certificate_from_assembled",
    "lyapunov_joint_bound",
    "require_joint_assembled_size",
    "schur_radius_bound",
]
