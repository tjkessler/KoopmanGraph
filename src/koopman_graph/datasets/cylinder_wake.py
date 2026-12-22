"""Surrogate of the flow behind a cylinder, for testing oscillating modes.

A Stuart-Landau oscillator modulates spatial modes on an unstructured mesh. The
frequency and amplitude are known.
"""

from __future__ import annotations

import cmath
import math
from pathlib import Path

import torch
from torch import Tensor

from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.datasets.download import resolve_cache_path
from koopman_graph.datasets.topology import TopologyPayload

DEFAULT_WAKE_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "cylinder_wake"
DEFAULT_WAKE_NUM_NODES = 72
DEFAULT_WAKE_NUM_TIMESTEPS = 120
IN_CHANNELS_SCALAR = 1
WAKE_FILENAME = "wake.pt"


def _default_wake_path(cache_dir: Path | None = None) -> Path:
    """Return the default on-disk path for the cylinder-wake cache.

    Parameters
    ----------
    cache_dir : Path or None, optional
        Optional cache directory override.

    Returns
    -------
    Path
        Path to ``wake.pt``.
    """
    return resolve_cache_path(
        cache_dir,
        default_dir=DEFAULT_WAKE_CACHE_DIR,
        filename=WAKE_FILENAME,
    )


def _cylinder_wake_mesh(
    *,
    num_nodes: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Build a coarse unstructured wake mesh and k-NN edge index.

    Points fill a rectangular channel excluding a unit-diameter cylinder at the
    origin. Edges are symmetric k-nearest-neighbor links.

    Parameters
    ----------
    num_nodes : int
        Number of mesh nodes to keep.
    seed : int
        RNG seed for point sampling.

    Returns
    -------
    tuple of Tensor
        ``(coords, edge_index)`` with shapes ``(N, 2)`` and ``(2, E)``.
    """
    generator = torch.Generator().manual_seed(seed)
    # Oversample then reject interior points until we have num_nodes.
    coords_list: list[Tensor] = []
    radius = 0.5
    while len(coords_list) < num_nodes:
        batch = torch.rand(num_nodes * 2, 2, generator=generator)
        xs = -1.5 + batch[:, 0] * 10.0
        ys = -2.5 + batch[:, 1] * 5.0
        pts = torch.stack([xs, ys], dim=1)
        keep = (pts[:, 0] ** 2 + pts[:, 1] ** 2) >= radius**2
        for row in pts[keep]:
            coords_list.append(row)
            if len(coords_list) >= num_nodes:
                break
    coords = torch.stack(coords_list[:num_nodes], dim=0)

    # Symmetric 6-NN graph.
    dists = torch.cdist(coords, coords)
    dists.fill_diagonal_(float("inf"))
    knn = torch.topk(dists, k=min(6, num_nodes - 1), largest=False).indices
    undirected: set[tuple[int, int]] = set()
    for i in range(num_nodes):
        for j in knn[i].tolist():
            undirected.add((min(i, j), max(i, j)))
    src: list[int] = []
    dst: list[int] = []
    for u, v in sorted(undirected):
        src.extend([u, v])
        dst.extend([v, u])
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    return coords, edge_index


def _stuart_landau_step(z: complex, *, dt: float, omega: float, mu: float) -> complex:
    """Advance ``ż = (μ + iω)z − |z|² z`` exactly over ``dt``.

    Parameters
    ----------
    z : complex
        Oscillator state.
    dt : float
        Time increment.
    omega : float
        Oscillation frequency.
    mu : float
        Growth parameter. The limit cycle has amplitude ``sqrt(mu)``.

    Returns
    -------
    complex
        State after ``dt``.
    """
    growth = 2.0 * dt if mu == 0.0 else math.expm1(2.0 * mu * dt) / mu
    return z * cmath.exp((mu + 1j * omega) * dt) / math.sqrt(1 + abs(z) ** 2 * growth)


def build_cylinder_wake_payload(
    *,
    num_nodes: int = DEFAULT_WAKE_NUM_NODES,
    num_timesteps: int = DEFAULT_WAKE_NUM_TIMESTEPS,
    dt: float = 0.15,
    omega: float = 0.8,
    mu: float = 0.15,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> dict[str, object]:
    """Build the cached wake dataset from a Stuart-Landau oscillator.

    The field is a mean wake plus a complex Stuart–Landau oscillator modulating
    two spatial modes that approximate a von Kármán street.

    Parameters
    ----------
    num_nodes : int, optional
        Mesh size. Default is ``72``.
    num_timesteps : int, optional
        Number of stored snapshots. Default is ``120``.
    dt : float, optional
        Time between snapshots. Default is ``0.15``.
    omega : float, optional
        Angular frequency of the oscillation in radians per time unit. Default is
        ``0.8``.
    mu : float, optional
        Stuart–Landau growth parameter; the limit cycle has amplitude
        ``sqrt(mu)``. Default is ``0.15``.
    seed : int, optional
        Random seed of the mesh. The oscillator always starts from the same state.
        Default is ``0``.
    dtype : torch.dtype, optional
        Feature dtype. Default is ``torch.float32``.

    Returns
    -------
    dict
        Serializable cache payload for ``wake.pt``.
    """
    coords, edge_index = _cylinder_wake_mesh(num_nodes=num_nodes, seed=seed)
    x = coords[:, 0]
    y = coords[:, 1]
    # Mean wake deficit + two oscillatory modes (streamwise fluctuation).
    mean = -0.35 * torch.exp(-((y / 1.2) ** 2)) * torch.sigmoid(x)
    mode_r = torch.exp(-((y / 1.4) ** 2)) * torch.sin(0.9 * x) * torch.sigmoid(x + 0.5)
    mode_i = torch.exp(-((y / 1.4) ** 2)) * torch.cos(0.9 * x) * torch.sigmoid(x + 0.5)

    # Complex Stuart–Landau: ż = (μ + iω)z − |z|² z
    z = complex(0.05, 0.02)
    frames: list[Tensor] = []
    for _ in range(num_timesteps):
        amp_r = z.real
        amp_i = z.imag
        field = mean + amp_r * mode_r + amp_i * mode_i
        frames.append(field.to(dtype=dtype).unsqueeze(-1))
        z = _stuart_landau_step(z, dt=dt, omega=omega, mu=mu)

    features = torch.stack(frames, dim=0)
    return {
        "features": features,
        "edge_index": edge_index,
        "coords": coords.to(dtype=dtype),
        "num_nodes": int(num_nodes),
        "num_timesteps": int(num_timesteps),
        "dt": float(dt),
        "omega": float(omega),
        "mu": float(mu),
        "seed": int(seed),
        "description": (
            "Stuart-Landau model of a cylinder wake on a coarse mesh, "
            "not a flow simulation."
        ),
    }


def ensure_wake_cache(
    cache_dir: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Build the cylinder-wake cache if missing.

    Parameters
    ----------
    cache_dir : Path, optional
        Cache directory. Defaults to ``data/cylinder_wake``.
    force : bool, optional
        Rebuild even when the cache exists. Default is ``False``.

    Returns
    -------
    Path
        Path to ``wake.pt``.
    """
    path = _default_wake_path(cache_dir)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_cylinder_wake_payload()
    torch.save(payload, path)
    return path


def load_wake_cache(
    cache_dir: Path | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, object]:
    """Load the cached cylinder-wake payload, building it if needed.

    Parameters
    ----------
    cache_dir : Path, optional
        Cache directory. Defaults to ``data/cylinder_wake``.
    dtype : torch.dtype, optional
        Floating dtype for returned tensors.

    Returns
    -------
    dict
        Cache payload with ``features``, ``edge_index``, and metadata.
    """
    path = ensure_wake_cache(cache_dir)
    payload = torch.load(path, weights_only=False)
    payload["edge_index"] = payload["edge_index"].to(dtype=torch.long)
    payload["features"] = payload["features"].to(dtype=dtype)
    if "coords" in payload:
        payload["coords"] = payload["coords"].to(dtype=dtype)
    return payload


class CylinderWakeBenchmark:
    """Oscillating wake behind a cylinder, from a Stuart-Landau model.

    Use it to test whether a method recovers a limit cycle and its frequency. The fields
    come from an oscillator that modulates spatial modes, not from a flow simulation.
    ``load_topology`` returns the mesh and ``load_sequence`` the snapshots.
    ``ensure_wake_cache`` with ``force=True`` rebuilds the file.

    The snapshots are 0.15 time units apart and carry no timestamps, so pass
    ``time_step=0.15`` to the model. The angular frequency is 0.8 radians per time unit.
    The oscillation starts small and reaches about 90% of the amplitude of the limit
    cycle at the end of the series.
    """

    NUM_NODES = DEFAULT_WAKE_NUM_NODES
    IN_CHANNELS = IN_CHANNELS_SCALAR

    @classmethod
    def load_topology(
        cls,
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> TopologyPayload:
        """Load cached wake-mesh topology.

        Parameters
        ----------
        cache_dir : Path, optional
            Directory containing ``wake.pt``.
        dtype : torch.dtype, optional
            Has no effect, because the result holds no floating-point values.

        Returns
        -------
        TopologyPayload
            Frozen topology with ``edge_index`` and ``num_nodes``.
        """
        payload = load_wake_cache(cache_dir, dtype=dtype)
        return TopologyPayload(
            edge_index=payload["edge_index"],  # type: ignore[arg-type]
            num_nodes=int(payload["num_nodes"]),  # type: ignore[arg-type]
        )

    @classmethod
    def load_sequence(
        cls,
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> GraphSnapshotSequence:
        """Load the cached wake snapshot sequence.

        Parameters
        ----------
        cache_dir : Path, optional
            Directory containing ``wake.pt``.
        dtype : torch.dtype, optional
            Feature dtype.

        Returns
        -------
        GraphSnapshotSequence
            Time-ordered streamwise-fluctuation snapshots.

        Raises
        ------
        ValueError
            If the cached features do not have shape ``(T, N, 1)``.
        """
        payload = load_wake_cache(cache_dir, dtype=dtype)
        features = payload["features"]
        assert isinstance(features, Tensor)
        edge_index = payload["edge_index"]
        assert isinstance(edge_index, Tensor)
        if features.ndim != 3 or features.shape[2] != IN_CHANNELS_SCALAR:
            msg = (
                f"Expected features shape (T, N, {IN_CHANNELS_SCALAR}), "
                f"got {tuple(features.shape)}"
            )
            raise ValueError(msg)
        return GraphSnapshotSequence.from_arrays(features, edge_index, dtype=dtype)
