"""Random fields on a ring mesh, for testing mesh models.

The fields are independent noise without dynamics. No ERA5 data are included.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Data

from koopman_graph.data import GraphSnapshotSequence


@dataclass(frozen=True)
class ERA5SliceCard:
    """Name, source, and checksum of a weather data slice.

    Attributes
    ----------
    name : str
        Slice identifier.
    source_url : str
        Where ERA5 data are published. Nothing is downloaded from it.
    sha256 : str
        Checksum of the slice.
    num_nodes : int
        Number of mesh nodes.
    """

    name: str
    source_url: str
    sha256: str
    num_nodes: int


def era5_slice_card() -> ERA5SliceCard:
    """Return the entry of the small mesh, with a placeholder checksum.

    Returns
    -------
    ERA5SliceCard
        Entry whose ``sha256`` is all zeros, because no real slice exists.
    """
    return ERA5SliceCard(
        name="era5-tiny-mesh",
        source_url="https://cds.climate.copernicus.eu/",
        sha256="0" * 64,
        num_nodes=8,
    )


def generate_tiny_era5_mesh(
    *,
    num_nodes: int = 8,
    num_timesteps: int = 6,
    seed: int = 0,
) -> GraphSnapshotSequence:
    """Return random noise on a small ring mesh, to test shapes and code paths.

    Parameters
    ----------
    num_nodes : int, optional
        Mesh size. Default is 8.
    num_timesteps : int, optional
        Snapshot count.
    seed : int, optional
        RNG seed.

    Returns
    -------
    GraphSnapshotSequence
        Ring-mesh snapshots.
    """
    generator = torch.Generator().manual_seed(int(seed))
    src = torch.arange(num_nodes)
    dst = (src + 1) % num_nodes
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    snapshots: list[Data] = []
    for _ in range(int(num_timesteps)):
        features = torch.randn(num_nodes, 2, generator=generator)
        snapshots.append(Data(x=features, edge_index=edge_index))
    return GraphSnapshotSequence(snapshots)
