"""Read molecular-dynamics trajectories with mdtraj (``md`` extra).

mdtraj is imported when a function needs it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import Tensor

_MDTRAJ_INSTALL_HINT = (
    "mdtraj is required for molecular trajectory I/O. "
    "Install with: pip install 'koopman-graph[md]'"
)


def require_mdtraj() -> ModuleType:
    """Import ``mdtraj``, or explain how to install it.

    Returns
    -------
    module
        The ``mdtraj`` package.

    Raises
    ------
    ImportError
        If ``mdtraj`` is not installed.
    """
    try:
        import mdtraj
    except ImportError as exc:  # pragma: no cover - exercised via mock
        raise ImportError(_MDTRAJ_INSTALL_HINT) from exc
    return mdtraj


@dataclass(frozen=True)
class MDTrajectory:
    """Coordinates of a loaded trajectory.

    Attributes
    ----------
    xyz : Tensor
        Coordinates in nanometers with shape ``(T, n_atoms, 3)``.
    n_atoms : int
        Atom count.
    """

    xyz: Tensor
    n_atoms: int


def load_md_trajectory(path: str | Path, **kwargs: Any) -> MDTrajectory:
    """Load a molecular-dynamics trajectory as tensors.

    Parameters
    ----------
    path : str or Path
        Trajectory file.
    **kwargs
        More arguments for ``mdtraj.load``, for example ``top`` for formats that do not
        contain the topology.

    Returns
    -------
    MDTrajectory
        Coordinates in nanometers.

    Raises
    ------
    ImportError
        If ``mdtraj`` is not installed.
    """
    mdtraj = require_mdtraj()
    traj = mdtraj.load(str(path), **kwargs)
    xyz = torch.from_numpy(traj.xyz.copy()).to(dtype=torch.float32)
    return MDTrajectory(xyz=xyz, n_atoms=int(xyz.shape[1]))


def alanine_dipeptide_card() -> dict[str, Any]:
    """Return the description of the alanine dipeptide dataset.

    The trajectory itself is not included.

    Returns
    -------
    dict of str to object
        Fields of the dataset description.
    """
    package = resources.files("koopman_graph.datasets.molecular").joinpath("data")
    payload = package.joinpath("alanine_dipeptide_v1.json").read_text(encoding="utf-8")
    return json.loads(payload)
