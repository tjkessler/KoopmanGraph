"""What a prediction interval is meant to cover.

A 90 percent interval can mean that each node is inside its interval 90 percent of the
time, or that all nodes are inside at once. :class:`~koopman_graph.uq.JointCoverageSpec`
records which one is meant. The conformal methods provide
``target="per_node_marginal"``: each node, feature, and step on its own. Simultaneous
intervals are the subject of recent work (``Schlembach2025Conformal``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CoverageTarget = Literal[
    "per_node_marginal",
    "simultaneous_node_feature_horizon",
    "event",
]
CoverageBlock = Literal["none", "temporal", "graph"]

DEFAULT_COVERAGE_ALPHA = 0.1
DEFAULT_COVERAGE_TARGET: CoverageTarget = "per_node_marginal"
DEFAULT_COVERAGE_BLOCK: CoverageBlock = "none"
SHIPPED_COVERAGE_TARGET: CoverageTarget = "per_node_marginal"
SHIPPED_COVERAGE_BLOCK: CoverageBlock = "none"

__all__ = [
    "DEFAULT_COVERAGE_ALPHA",
    "DEFAULT_COVERAGE_BLOCK",
    "DEFAULT_COVERAGE_TARGET",
    "JointCoverageSpec",
    "require_shipped_coverage",
]


@dataclass(frozen=True)
class JointCoverageSpec:
    """Record of what an interval covers.

    Attributes
    ----------
    target : {"per_node_marginal", "simultaneous_node_feature_horizon", "event"}
        ``"per_node_marginal"`` (default) covers each node, feature, and step on its
        own. ``"simultaneous_node_feature_horizon"`` covers all of them at once, and
        ``"event"`` covers a user-defined event. Only the first is computed by the
        methods in this package.
    alpha : float
        Fraction of true values allowed outside, in ``(0, 1)``. Default is ``0.1``.
    block : {"none", "temporal", "graph"}
        Dependence between samples: ``"none"`` (default), ``"temporal"``, or
        ``"graph"``. Only ``"none"`` is computed by the methods in this package.

    Notes
    -----
    Coverage also depends on assumptions about the data. Conformal prediction needs
    calibration and test sequences that are exchangeable, meaning that their order
    carries no information.
    """

    target: CoverageTarget = DEFAULT_COVERAGE_TARGET
    alpha: float = DEFAULT_COVERAGE_ALPHA
    block: CoverageBlock = DEFAULT_COVERAGE_BLOCK

    def __post_init__(self) -> None:
        """Check that ``target``, ``alpha``, and ``block`` are valid.

        Raises
        ------
        ValueError
            If ``target``, ``alpha``, or ``block`` is invalid.
        """
        if self.target not in {
            "per_node_marginal",
            "simultaneous_node_feature_horizon",
            "event",
        }:
            msg = (
                "coverage target must be 'per_node_marginal', "
                "'simultaneous_node_feature_horizon', or 'event', "
                f"got {self.target!r}"
            )
            raise ValueError(msg)
        if not 0.0 < float(self.alpha) < 1.0:
            msg = f"coverage alpha must lie in (0, 1), got {self.alpha!r}"
            raise ValueError(msg)
        if self.block not in {"none", "temporal", "graph"}:
            msg = (
                "coverage block must be 'none', 'temporal', or 'graph', "
                f"got {self.block!r}"
            )
            raise ValueError(msg)


def require_shipped_coverage(spec: JointCoverageSpec) -> JointCoverageSpec:
    """Check that a coverage type is one the package can compute.

    Parameters
    ----------
    spec : JointCoverageSpec
        Requested coverage.

    Returns
    -------
    JointCoverageSpec
        The same record when it asks for per-node coverage without dependence.

    Raises
    ------
    ValueError
        If ``target`` is not ``"per_node_marginal"`` or ``block`` is not ``"none"``.
    """
    if spec.target != SHIPPED_COVERAGE_TARGET:
        msg = (
            f"coverage target {spec.target!r} is not implemented; "
            "use 'per_node_marginal'"
        )
        raise ValueError(msg)
    if spec.block != SHIPPED_COVERAGE_BLOCK:
        msg = f"coverage block {spec.block!r} is not implemented; use 'none'"
        raise ValueError(msg)
    return spec
