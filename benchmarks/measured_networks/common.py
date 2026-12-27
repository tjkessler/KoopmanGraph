"""Shared parts of the transfer tests on measured networks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from koopman_graph import GraphDMDBaseline

HERE = Path(__file__).parent


def rms(values: np.ndarray) -> float:
    """Return the root mean square."""
    return float(np.sqrt(np.mean(np.square(values))))


def settings(model: GraphDMDBaseline) -> dict[str, Any]:
    """Return what the search has chosen."""
    return {
        name: getattr(model, name)
        for name in ("adjacency", "filter_degree", "delays", "dictionary", "ridge")
    }


def write(name: str, record: dict[str, Any]) -> None:
    """Store a record next to the scripts."""
    path = HERE / name
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {path}")


def as_edges(pairs: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Return edges from the reading node to the node that it reads."""
    return torch.tensor(list(pairs), dtype=torch.long).reshape(-1, 2).T
