"""Update a fitted model as data arrive, and estimate unobserved nodes.

:class:`~koopman_graph.adaptation.RecursiveKoopmanAdapter` updates the operator from new
transitions when the system drifts after training.
:class:`~koopman_graph.adaptation.KoopmanObserver` estimates the latent state of all
nodes when only some of them report, and can fill in the missing readings.
:class:`~koopman_graph.adaptation.JointStateTopologyObserver` does both on one window of
data. The encoder and decoder stay as trained.
"""

from __future__ import annotations

from typing import Any

from koopman_graph.adaptation.kalman import FilterResult
from koopman_graph.adaptation.observer import (
    KoopmanObserver,
    ObservationModel,
)
from koopman_graph.adaptation.rls import (
    AdaptationMode,
    AdaptationStepResult,
    RecursiveKoopmanAdapter,
)

__all__ = [
    "AdaptationMode",
    "AdaptationStepResult",
    "FilterResult",
    "JointObserverResult",
    "JointStateTopologyObserver",
    "KoopmanObserver",
    "ObservationModel",
    "RecursiveKoopmanAdapter",
]


def __getattr__(name: str) -> Any:
    """Import the joint observer on first use.

    Parameters
    ----------
    name : str
        Name requested from this module.

    Returns
    -------
    object
        The requested class.

    Raises
    ------
    AttributeError
        If the module has no such name.
    """
    if name in {"JointObserverResult", "JointStateTopologyObserver"}:
        from koopman_graph.adaptation.joint_observer import (
            JointObserverResult,
            JointStateTopologyObserver,
        )

        if name == "JointObserverResult":
            return JointObserverResult
        return JointStateTopologyObserver
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    """Return the public names.

    Returns
    -------
    list of str
        Names in :data:`__all__`.
    """
    return sorted(__all__)
