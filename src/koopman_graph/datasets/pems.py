"""Traffic data from the Caltrans Performance Measurement System (PeMS).

PEMS-BAY has speeds; PEMS03, 04, 07, and 08 have flows. ``scripts/download_pems.py``
downloads the archives that are not in the repository and checks their SHA-256.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from koopman_graph.data import GraphSnapshotSequence, ScaledTemporalSplit
from koopman_graph.datasets.cache_cli import warn_force_ignored
from koopman_graph.datasets.download import (
    download_url_bytes,
    resolve_cache_path,
    verify_sha256,
    verify_sha256_bytes,
)
from koopman_graph.datasets.metr_la import (
    adjacency_to_edge_index,
    adjacency_to_edge_weight,
    build_adjacency_matrix,
    observed_speed_mask,
    preprocess_speeds,
)
from koopman_graph.datasets.teaching_cache import (
    DEFAULT_TRAIN_RATIO,
    NormalizeMode,
    cache_units,
    raw_cache_fields,
    sequence_from_cache,
    split_from_cache,
)
from koopman_graph.datasets.topology import TopologyPayload

DCRNN_SENSOR_GRAPH_BASE = (
    "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph"
)
BAY_SENSOR_LOCATIONS_URL = f"{DCRNN_SENSOR_GRAPH_BASE}/graph_sensor_locations_bay.csv"
BAY_DISTANCES_URL = f"{DCRNN_SENSOR_GRAPH_BASE}/distances_bay_2017.csv"
BAY_SENSOR_LOCATIONS_SHA256 = (
    "276ee01059610774d4e59572507f7e32eaac21f1f5882fcd9e3d7d426a4b7a6c"
)
BAY_DISTANCES_SHA256 = (
    "e5feed06bfa1ba4c554a946d0e03d99f2018365eec5a8f28fd8504dea9d082b5"
)
# Public mirrors for the DCRNN PEMS-BAY HDF5 (user may override).
DEFAULT_BAY_H5_MIRROR_URL = (
    "https://huggingface.co/datasets/MintBruce/SkyTraffic/resolve/main/pems-bay.h5"
)
# Content SHA256 of DEFAULT_BAY_H5_MIRROR_URL (HF LFS oid; verified 2026-07-25).
DEFAULT_BAY_H5_SHA256 = (
    "65d69fb0a2323dba9867179eb7af47c8b814186bc459ff0a4937d21614153c8f"
)
DCRNN_BAY_H5_GOOGLE_DRIVE = (
    "https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX"
)

PemsVariant = Literal["03", "04", "07", "08"]
VALID_PEMS_VARIANTS: tuple[PemsVariant, ...] = ("03", "04", "07", "08")

VARIANT_NUM_SENSORS: dict[PemsVariant, int] = {
    "03": 358,
    "04": 307,
    "07": 883,
    "08": 170,
}
# Community packaging used by ASTGCN / STFGNN-style NPZ releases (flow channel 0).
VARIANT_COMMUNITY_NOTES: dict[PemsVariant, str] = {
    "03": "Caltrans PeMS District 03; community NPZ+CSV packaging (ASTGCN/STFGNN)",
    "04": "Caltrans PeMS District 04; community NPZ+CSV packaging (ASTGCN/STFGNN)",
    "07": "Caltrans PeMS District 07; community NPZ+CSV packaging (ASTGCN/STFGNN)",
    "08": "Caltrans PeMS District 08; community NPZ+CSV packaging (ASTGCN/STFGNN)",
}

BAY_NUM_SENSORS = 325
IN_CHANNELS = 1
SPEED_UNITS = "mph"
FLOW_UNITS = "vehicles / 5 min"
DEFAULT_NUM_TIMESTEPS = 288
DEFAULT_BAY_TIMESTEP_OFFSET = 0
TRAFFIC_FILENAME = "traffic.pt"
DEFAULT_BAY_H5_FILENAME = "pems-bay.h5"
DEFAULT_BAY_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "pems_bay"


def _default_bay_traffic_path(cache_dir: Path | None = None) -> Path:
    """Return the default path of the PEMS-BAY ``traffic.pt``.

    Parameters
    ----------
    cache_dir : Path or None
        Folder of the file. ``None`` uses the default data folder.

    Returns
    -------
    Path
        Path of the cache file.
    """
    return resolve_cache_path(
        cache_dir,
        default_dir=DEFAULT_BAY_CACHE_DIR,
        filename=TRAFFIC_FILENAME,
    )


def default_variant_cache_dir(variant: PemsVariant) -> Path:
    """Return the default cache directory for a PEMS0X variant.

    Prefers a directory that already contains ``traffic.pt``, checking the
    package-rooted ``data/`` tree and common notebook working directories
    (repo root or ``examples/``). When no cache exists yet, returns the
    package-rooted path used by ``scripts/download_pems.py``.

    Parameters
    ----------
    variant : PemsVariant
        PEMS0X district key (``\"03\"`` / ``\"04\"`` / ``\"07\"`` / ``\"08\"``).

    Returns
    -------
    Path
        Cache directory for ``traffic.pt``.
    """
    package_rooted = Path(__file__).resolve().parents[3] / "data" / f"pems{variant}"
    candidates = (
        package_rooted,
        Path.cwd() / "data" / f"pems{variant}",
        Path.cwd().parent / "data" / f"pems{variant}",
    )
    for cache_dir in candidates:
        if (cache_dir / TRAFFIC_FILENAME).is_file():
            return cache_dir.resolve()
    return package_rooted


def _default_variant_traffic_path(
    variant: PemsVariant,
    cache_dir: Path | None = None,
) -> Path:
    """Return the default path of ``traffic.pt`` for a PEMS flow dataset.

    Parameters
    ----------
    variant : str
        ``"03"``, ``"04"``, ``"07"``, or ``"08"``.
    cache_dir : Path or None
        Folder of the file. ``None`` uses the default data folder.

    Returns
    -------
    Path
        Path of the cache file.
    """
    return resolve_cache_path(
        cache_dir,
        default_dir=default_variant_cache_dir(variant),
        filename=TRAFFIC_FILENAME,
    )


def normalize_pems_variant(variant: str) -> PemsVariant:
    """Validate and normalize a PEMS0X variant string.

    Parameters
    ----------
    variant : str
        District such as ``"04"`` or ``"PEMS04"``. Case and spaces at both ends are
        ignored.

    Returns
    -------
    PemsVariant
        One of ``"03"``, ``"04"``, ``"07"``, ``"08"``.

    Raises
    ------
    ValueError
        If the district is not one of those four.
    """
    key = variant.strip().lower().removeprefix("pems")
    if key not in VALID_PEMS_VARIANTS:
        msg = f"variant must be one of {VALID_PEMS_VARIANTS}, got {variant!r}"
        raise ValueError(msg)
    return key  # type: ignore[return-value]


def read_bay_h5_speed_window(
    h5_path: Path,
    *,
    num_timesteps: int,
    offset: int = 0,
) -> np.ndarray:
    """Read a window of PEMS-BAY speeds from a DCRNN-format HDF5 file.

    Parameters
    ----------
    h5_path : Path
        ``pems-bay.h5`` with a ``df/`` or ``speed/`` table.
    num_timesteps : int
        Number of consecutive 5-minute readings to load.
    offset : int
        First row to read. Default ``0``.

    Returns
    -------
    np.ndarray
        Raw ``float32`` speeds (mph) ``(num_timesteps, num_sensors)``.

    Raises
    ------
    ImportError
        If ``h5py`` is not installed.
    KeyError
        If neither speed table is present.
    ValueError
        If the requested window is empty or outside the table.
    """
    try:
        import h5py
    except ImportError as exc:
        msg = "h5py is required to read PEMS-BAY HDF5 files (`pip install h5py`)"
        raise ImportError(msg) from exc

    # DCRNN pandas store uses ``df/``; some public mirrors use ``speed/``.
    candidate_keys = ("df/block0_values", "speed/block0_values")
    with h5py.File(h5_path, "r") as handle:
        values = None
        for key in candidate_keys:
            if key in handle:
                values = handle[key]
                break
        if values is None:
            available = ", ".join(sorted(handle.keys())) or "(empty)"
            msg = (
                "PEMS-BAY HDF5 missing speed table "
                f"(tried {', '.join(candidate_keys)}; top-level keys: {available})"
            )
            raise KeyError(msg)
        total_rows = int(values.shape[0])
        end = offset + num_timesteps
        if offset < 0 or num_timesteps < 1 or end > total_rows:
            msg = (
                f"Requested window offset={offset}, num_timesteps={num_timesteps} "
                f"exceeds available rows ({total_rows})"
            )
            raise ValueError(msg)
        speeds = values[offset:end]
    return np.asarray(speeds, dtype=np.float32)


def download_bay_sensor_ids(*, verify: bool = True) -> list[str]:
    """Download ordered PEMS-BAY sensor IDs from DCRNN locations CSV.

    Parameters
    ----------
    verify : bool, optional
        When ``True`` (default), verify the SHA256 of the downloaded bytes
        against :data:`BAY_SENSOR_LOCATIONS_SHA256`.

    Returns
    -------
    list[str]
        The 325 sensor IDs in file order.

    Raises
    ------
    ValueError
        If ``verify`` is ``True`` and the SHA256 does not match, or the file does not
        list 325 sensors.
    OSError
        If the download fails.
    """
    raw = download_url_bytes(
        BAY_SENSOR_LOCATIONS_URL, label="PEMS-BAY sensor locations"
    )
    if verify:
        verify_sha256_bytes(
            raw,
            BAY_SENSOR_LOCATIONS_SHA256,
            label="PEMS-BAY sensor locations",
        )
    sensor_ids: list[str] = []
    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    for row in reader:
        if not row:
            continue
        sensor_ids.append(row[0].strip())
    if len(sensor_ids) != BAY_NUM_SENSORS:
        msg = f"Expected {BAY_NUM_SENSORS} PEMS-BAY sensors, got {len(sensor_ids)}"
        raise ValueError(msg)
    return sensor_ids


def download_bay_distances_csv(*, verify: bool = True) -> str:
    """Download the PEMS-BAY pairwise road-distance CSV from DCRNN.

    Parameters
    ----------
    verify : bool
        Check the download against the pinned SHA256. Default ``True``.

    Returns
    -------
    str
        CSV text with a ``from,to,cost`` header (added when missing).

    Raises
    ------
    ValueError
        If ``verify`` is ``True`` and the SHA256 does not match.
    OSError
        If the download fails.
    """
    raw = download_url_bytes(BAY_DISTANCES_URL, label="PEMS-BAY distances")
    if verify:
        verify_sha256_bytes(
            raw,
            BAY_DISTANCES_SHA256,
            label="PEMS-BAY distances",
        )
    text = raw.decode("utf-8")
    # Upstream BAY file is headerless; METR-LA / build_adjacency_matrix expect
    # ``from,to,cost``.
    first_line = text.splitlines()[0] if text else ""
    if first_line.strip().lower() != "from,to,cost":
        text = "from,to,cost\n" + text.lstrip("\n")
    return text


def read_npz_flow_window(
    npz_path: Path,
    *,
    num_timesteps: int | None,
    offset: int = 0,
    channel: int = 0,
) -> np.ndarray:
    """Read a window of traffic-flow values from a community PEMS NPZ.

    Parameters
    ----------
    npz_path : Path
        Path to ``PEMSXX.npz`` with a ``data`` array of shape ``(T, N, C)``.
    num_timesteps : int or None
        Number of consecutive 5-minute readings to load. ``None`` loads every
        row after ``offset``.
    offset : int, optional
        Starting row offset. Default is ``0``.
    channel : int, optional
        Feature channel (``0`` = flow in ASTGCN/STFGNN packaging). Default
        ``0``.

    Returns
    -------
    ndarray
        Flow array with shape ``(num_timesteps, num_sensors)``.

    Raises
    ------
    ValueError
        If the file has no three-dimensional ``data`` array, or if ``offset``,
        ``num_timesteps``, or ``channel`` is outside that array.
    """
    payload = np.load(npz_path)
    if "data" not in payload:
        msg = f"PEMS NPZ must contain a 'data' array, keys={list(payload.keys())}"
        raise ValueError(msg)
    values = np.asarray(payload["data"])
    if values.ndim != 3:
        msg = f"Expected data shape (T, N, C), got {values.shape}"
        raise ValueError(msg)
    total_rows = int(values.shape[0])
    if num_timesteps is None:
        num_timesteps = total_rows - offset
    end = offset + num_timesteps
    if offset < 0 or num_timesteps < 1 or end > total_rows:
        msg = (
            f"Requested window offset={offset}, num_timesteps={num_timesteps} "
            f"exceeds available rows ({total_rows})"
        )
        raise ValueError(msg)
    if channel < 0 or channel >= values.shape[2]:
        msg = f"channel={channel} is out of range for C={values.shape[2]}"
        raise ValueError(msg)
    return np.asarray(values[offset:end, :, channel], dtype=np.float32)


def read_adjacency_csv(csv_path: Path) -> np.ndarray:
    """Load a dense square adjacency matrix from CSV (no header).

    Parameters
    ----------
    csv_path : Path
        Path to an ``N×N`` adjacency CSV as distributed with community PEMS
        NPZ packages.

    Returns
    -------
    ndarray
        Adjacency matrix with shape ``(N, N)`` and dtype ``float32``.

    Raises
    ------
    ValueError
        If the matrix is not square.
    """
    adj = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        msg = f"adjacency CSV must be square, got shape {adj.shape}"
        raise ValueError(msg)
    return adj


def build_bay_cache_payload(
    speeds: np.ndarray,
    sensor_ids: list[str],
    *,
    distance_csv: str,
    normalized_k: float = 0.1,
    source_h5_url: str = DEFAULT_BAY_H5_MIRROR_URL,
    timestep_offset: int = 0,
) -> dict[str, Any]:
    """Assemble a PEMS-BAY ``traffic.pt`` payload in physical units.

    Parameters
    ----------
    speeds : np.ndarray
        Raw speeds (mph) ``(num_timesteps, num_sensors)``; values ``<= 0`` are
        treated as missing.
    sensor_ids : list[str]
        Sensor IDs in the column order of ``speeds``.
    distance_csv : str
        CSV text with ``from,to,cost`` road distances.
    normalized_k : float
        Gaussian-kernel weights below this value are dropped, in ``[0, 1]``.
    source_h5_url : str
        Speed-history URL stored as provenance.
    timestep_offset : int
        Source row of the first reading, stored as metadata only.

    Returns
    -------
    dict[str, Any]
        Directed ``edge_index`` and ``edge_weight``, imputed ``speeds``
        ``(T, N, 1)``, ``observation_mask``, and metadata.

    Raises
    ------
    ValueError
        If ``speeds`` is not 2-D, its width differs from ``len(sensor_ids)``,
        or ``normalized_k`` is out of range.
    """
    if speeds.ndim != 2:
        msg = f"speeds must have shape (num_timesteps, num_sensors), got {speeds.shape}"
        raise ValueError(msg)
    if speeds.shape[1] != len(sensor_ids):
        msg = (
            f"speeds has {speeds.shape[1]} sensors but sensor_ids has "
            f"{len(sensor_ids)} entries"
        )
        raise ValueError(msg)
    adj_mx = build_adjacency_matrix(distance_csv, sensor_ids, normalized_k=normalized_k)
    edge_index = adjacency_to_edge_index(adj_mx)
    edge_weight = adjacency_to_edge_weight(adj_mx)
    return {
        "benchmark": "pems_bay",
        "sensor_ids": sensor_ids,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        **raw_cache_fields(
            preprocess_speeds(speeds),
            units=SPEED_UNITS,
            observation_mask=observed_speed_mask(speeds),
        ),
        "num_nodes": len(sensor_ids),
        "source_h5_url": source_h5_url,
        "timestep_offset": timestep_offset,
        "num_timesteps_cached": int(speeds.shape[0]),
        "normalized_k": normalized_k,
        "feature": "speed",
    }


def build_variant_cache_payload(
    flows: np.ndarray,
    adj_mx: np.ndarray,
    *,
    variant: PemsVariant,
    source_url: str,
    timestep_offset: int = 0,
) -> dict[str, Any]:
    """Assemble a PEMS0X ``traffic.pt`` payload in physical units.

    Parameters
    ----------
    flows : np.ndarray
        Raw flows ``(num_timesteps, num_sensors)`` in vehicles per 5 min;
        values ``<= 0`` are treated as missing.
    adj_mx : np.ndarray
        Weighted adjacency ``(num_sensors, num_sensors)``.
    variant : PemsVariant
        District key; fixes the expected sensor count.
    source_url : str
        Provenance string stored in the payload.
    timestep_offset : int
        Source row of the first reading, stored as metadata only.

    Returns
    -------
    dict[str, Any]
        Directed ``edge_index`` and ``edge_weight``, imputed flows under
        ``speeds`` ``(T, N, 1)``, ``observation_mask``, and metadata.

    Raises
    ------
    ValueError
        If ``flows`` or ``adj_mx`` does not match the district's sensor count.
    """
    expected = VARIANT_NUM_SENSORS[variant]
    if flows.ndim != 2:
        msg = f"flows must have shape (num_timesteps, num_sensors), got {flows.shape}"
        raise ValueError(msg)
    if flows.shape[1] != expected:
        msg = f"PEMS{variant} expects {expected} sensors, got {flows.shape[1]}"
        raise ValueError(msg)
    if adj_mx.shape != (expected, expected):
        msg = (
            f"PEMS{variant} adjacency must have shape "
            f"{(expected, expected)}, got {adj_mx.shape}"
        )
        raise ValueError(msg)
    edge_index = adjacency_to_edge_index(adj_mx)
    edge_weight = adjacency_to_edge_weight(adj_mx)
    sensor_ids = [f"pems{variant}_{index:04d}" for index in range(expected)]
    return {
        "benchmark": f"pems{variant}",
        "variant": variant,
        "sensor_ids": sensor_ids,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        **raw_cache_fields(
            preprocess_speeds(flows),
            units=FLOW_UNITS,
            observation_mask=observed_speed_mask(flows),
        ),
        "num_nodes": expected,
        "source_url": source_url,
        "timestep_offset": timestep_offset,
        "num_timesteps_cached": int(flows.shape[0]),
        "feature": "flow",
    }


def ensure_bay_traffic_cache(
    cache_dir: Path | None = None,
    *,
    force: bool = False,
    h5_path: Path | None = None,
    num_timesteps: int = DEFAULT_NUM_TIMESTEPS,
    offset: int = DEFAULT_BAY_TIMESTEP_OFFSET,
    normalized_k: float = 0.1,
    expected_h5_sha256: str | None = None,
) -> Path:
    """Build the cached PEMS-BAY dataset if the file is missing.

    Parameters
    ----------
    cache_dir : Path | None
        Cache directory. ``None`` uses ``data/pems_bay``.
    force : bool
        Rebuild over an existing cache. Without ``h5_path`` the existing file
        is kept, with a warning.
    h5_path : Path | None
        Local ``pems-bay.h5``. Required to build; sensor IDs and distances are
        then downloaded.
    num_timesteps : int
        Number of 5-minute readings to cache. Default ``288`` (one day).
    offset : int
        First HDF5 row to read. Default ``0``.
    normalized_k : float
        Gaussian-kernel adjacency threshold. Default ``0.1``.
    expected_h5_sha256 : str | None
        If given, verify ``h5_path`` against this digest.

    Returns
    -------
    Path
        Location of ``traffic.pt``.

    Raises
    ------
    FileNotFoundError
        If there is no cache and ``h5_path`` is ``None``.
    ValueError
        If a checksum, the sensor count, or the requested window is wrong.

    Notes
    -----
    When ``expected_h5_sha256`` is provided, the local HDF5 is verified before
    reading.
    """
    path = _default_bay_traffic_path(cache_dir)
    if path.exists() and not force:
        return path
    if h5_path is None:
        if path.exists():
            warn_force_ignored(path)
            return path
        msg = (
            "PEMS-BAY cache is missing. Provide --h5-path or --fetch to "
            "scripts/download_pems.py after obtaining pems-bay.h5 from the "
            "DCRNN release."
        )
        raise FileNotFoundError(msg)
    if expected_h5_sha256 is not None:
        verify_sha256(h5_path, expected_h5_sha256)

    sensor_ids = download_bay_sensor_ids()
    distance_csv = download_bay_distances_csv()
    speeds = read_bay_h5_speed_window(
        h5_path, num_timesteps=num_timesteps, offset=offset
    )
    if speeds.shape[1] != BAY_NUM_SENSORS:
        msg = f"Expected {BAY_NUM_SENSORS} PEMS-BAY sensors, got {speeds.shape[1]}"
        raise ValueError(msg)
    payload = build_bay_cache_payload(
        speeds,
        sensor_ids,
        distance_csv=distance_csv,
        normalized_k=normalized_k,
        timestep_offset=offset,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def ensure_variant_traffic_cache(
    variant: str,
    cache_dir: Path | None = None,
    *,
    force: bool = False,
    npz_path: Path | None = None,
    adj_csv_path: Path | None = None,
    num_timesteps: int = DEFAULT_NUM_TIMESTEPS,
    offset: int = 0,
    expected_npz_sha256: str | None = None,
    source_url: str | None = None,
) -> Path:
    """Build a cached PEMS flow dataset from a local archive and adjacency table.

    Parameters
    ----------
    variant : str
        District ``"03"``, ``"04"``, ``"07"``, or ``"08"``.
    cache_dir : Path | None
        Cache directory. ``None`` uses :func:`default_variant_cache_dir`.
    force : bool
        Rebuild over an existing cache. Without both input paths the existing
        file is kept, with a warning.
    npz_path : Path | None
        Community NPZ with ``data`` ``(T, N, C)``; channel 0 (flow) is read.
    adj_csv_path : Path | None
        Headerless square ``N x N`` adjacency CSV.
    num_timesteps : int
        Number of 5-minute readings to cache. Default ``288`` (one day).
    offset : int
        First row to read. Default ``0``.
    expected_npz_sha256 : str | None
        If given, verify ``npz_path`` against this digest.
    source_url : str | None
        Provenance string. ``None`` stores ``str(npz_path)``.

    Returns
    -------
    Path
        Location of ``traffic.pt``.

    Raises
    ------
    FileNotFoundError
        If there is no cache and an input path is missing.
    ValueError
        If the district, a checksum, the window, or array shapes are invalid.
    """
    key = normalize_pems_variant(variant)
    path = _default_variant_traffic_path(key, cache_dir)
    if path.exists() and not force:
        return path
    if npz_path is None or adj_csv_path is None:
        if path.exists():
            warn_force_ignored(path)
            return path
        msg = (
            f"PEMS{key} cache is missing. Provide --npz-path and --adj-csv "
            "to scripts/download_pems.py after obtaining the community NPZ "
            "package."
        )
        raise FileNotFoundError(msg)
    if expected_npz_sha256 is not None:
        verify_sha256(npz_path, expected_npz_sha256)

    flows = read_npz_flow_window(
        npz_path, num_timesteps=num_timesteps, offset=offset, channel=0
    )
    adj_mx = read_adjacency_csv(adj_csv_path)
    payload = build_variant_cache_payload(
        flows,
        adj_mx,
        variant=key,
        source_url=source_url or str(npz_path),
        timestep_offset=offset,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_bay_traffic_cache(
    cache_dir: Path | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Load cached PEMS-BAY topology and speed readings.

    Parameters
    ----------
    cache_dir : Path | None
        Cache directory. ``None`` uses ``data/pems_bay``. The cache must
        already exist.
    dtype : torch.dtype
        Dtype of ``speeds`` and ``edge_weight``.

    Returns
    -------
    dict[str, Any]
        Saved payload with topology and ``speeds`` ``(T, 325, 1)``.

    Raises
    ------
    FileNotFoundError
        If there is no cache file.
    """
    path = ensure_bay_traffic_cache(cache_dir)
    payload = torch.load(path, weights_only=False)
    payload["edge_index"] = payload["edge_index"].to(dtype=torch.long)
    payload["speeds"] = payload["speeds"].to(dtype=dtype)
    if payload.get("edge_weight") is not None:
        payload["edge_weight"] = payload["edge_weight"].to(dtype=dtype)
    return payload


def load_variant_traffic_cache(
    variant: str,
    cache_dir: Path | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Load cached PEMS0X topology and flow readings.

    Parameters
    ----------
    variant : str
        District ``"03"``, ``"04"``, ``"07"``, or ``"08"``.
    cache_dir : Path | None
        Cache directory. ``None`` uses :func:`default_variant_cache_dir`. The
        cache must already exist.
    dtype : torch.dtype
        Dtype of ``speeds`` and ``edge_weight``.

    Returns
    -------
    dict[str, Any]
        Saved payload; ``speeds`` holds flows ``(T, N, 1)``.

    Raises
    ------
    FileNotFoundError
        If there is no cache file for this district.
    ValueError
        If the district is unknown.
    """
    key = normalize_pems_variant(variant)
    path = ensure_variant_traffic_cache(key, cache_dir)
    payload = torch.load(path, weights_only=False)
    payload["edge_index"] = payload["edge_index"].to(dtype=torch.long)
    payload["speeds"] = payload["speeds"].to(dtype=dtype)
    if payload.get("edge_weight") is not None:
        payload["edge_weight"] = payload["edge_weight"].to(dtype=dtype)
    return payload


def _validate_payload(
    payload: dict[str, Any],
    *,
    expected_nodes: int,
) -> dict[str, Any]:
    """Check the speed / flow tensor and node count of a cache payload.

    Parameters
    ----------
    payload : dict
        Loaded cache payload.
    expected_nodes : int
        Sensor count of the benchmark.

    Returns
    -------
    dict
        The unchanged payload.

    Raises
    ------
    ValueError
        If the series rank, channel count, or sensor count is unexpected.
    """
    speeds = payload["speeds"]
    if speeds.ndim != 3 or speeds.shape[2] != IN_CHANNELS:
        msg = f"Expected speeds shape (T, N, {IN_CHANNELS}), got {tuple(speeds.shape)}"
        raise ValueError(msg)
    num_nodes = int(payload["num_nodes"])
    if num_nodes != expected_nodes:
        msg = f"Expected {expected_nodes} sensors, got {num_nodes}"
        raise ValueError(msg)
    return payload


class PemsBayTrafficBenchmark:
    """Traffic speeds from 325 sensors in the San Francisco Bay Area (PEMS-BAY).

    :meth:`load_sequence` returns the speeds and :meth:`load_topology` the sensor graph.

    Attributes
    ----------
    NUM_SENSORS : int
        Fixed sensor count (``325``).
    IN_CHANNELS : int
        Speed feature dimension (``1``).

    Notes
    -----
    Dataset card:

    * Scope: highway loop detectors, 5-minute averages.
    * Size: 325 sensors, about 52,000 steps in the full history. The file in the
      repository holds one day (288 steps).
    * Format: one channel. A rebuilt file holds mph and a mask of missing readings; the
      one-day sample holds z-scores without units.
    * Source: Caltrans PeMS, in the DCRNN release (``Li2018DCRNN``) with its sensor
      graph.
    * License: Caltrans PeMS terms for the data, MIT for the DCRNN code. The raw file is
      downloaded, not redistributed.
    * Limits: missing readings are coded as zero in the source. The graph is a kernel of
      road distances with self-loops. In the one-day sample one-way links also run
      backward.
    * Version: ``pems_bay_v1`` for the sample. Rebuilt files use schema 2.
    """

    NUM_SENSORS = BAY_NUM_SENSORS
    IN_CHANNELS = IN_CHANNELS

    @classmethod
    def load_topology(
        cls,
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> TopologyPayload:
        """Load cached PEMS-BAY graph topology and metadata.

        Parameters
        ----------
        cache_dir : Path | None
            Cache directory. ``None`` uses ``data/pems_bay``.
        dtype : torch.dtype
            Dtype of ``edge_weight``.

        Returns
        -------
        TopologyPayload
            Road graph with self-loops, sensor IDs, kernel threshold, and speed units.
            A rebuilt file keeps one-way links; in the one-day sample they also run
            backward.
        """
        payload = load_bay_traffic_cache(cache_dir, dtype=dtype)
        return TopologyPayload(
            sensor_ids=list(payload["sensor_ids"]),
            edge_index=payload["edge_index"],
            edge_weight=payload["edge_weight"],
            num_nodes=int(payload["num_nodes"]),
            source_h5_url=payload.get("source_h5_url"),
            normalized_k=float(payload.get("normalized_k", 0.1)),
            feature_units=cache_units(payload),
        )

    @classmethod
    def load_sequence(
        cls,
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        normalize: NormalizeMode = "train",
        train_ratio: float = DEFAULT_TRAIN_RATIO,
    ) -> GraphSnapshotSequence:
        """Load the speeds as a snapshot sequence.

        Parameters
        ----------
        cache_dir : Path or None, optional
            Directory containing ``traffic.pt``.
        dtype : torch.dtype, optional
            Feature dtype. Default is ``torch.float32``.
        normalize : {"train", "none"}, optional
            ``"train"`` standardizes each sensor with statistics of the first
            ``train_ratio`` of the window; ``"none"`` returns the stored
            values. Default is ``"train"``.
        train_ratio : float, optional
            Training fraction used for scaling. Default is ``0.7``.

        Returns
        -------
        GraphSnapshotSequence
            Snapshots with ``observation_masks`` when readings are missing.
        """
        payload = _validate_payload(
            load_bay_traffic_cache(cache_dir, dtype=dtype),
            expected_nodes=cls.NUM_SENSORS,
        )
        return sequence_from_cache(
            payload,
            name="PEMS-BAY",
            dtype=dtype,
            normalize=normalize,
            train_ratio=train_ratio,
        )

    @classmethod
    def load_split(
        cls,
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        val_ratio: float = 0.1,
        test_ratio: float = 0.2,
    ) -> ScaledTemporalSplit:
        """Load train / validation / test slices scaled on the training slice.

        Parameters
        ----------
        cache_dir : Path or None, optional
            Directory containing ``traffic.pt``.
        dtype : torch.dtype, optional
            Feature dtype. Default is ``torch.float32``.
        train_ratio, val_ratio, test_ratio : float, optional
            Split fractions; must sum to ``1``.

        Returns
        -------
        ScaledTemporalSplit
            Standardized slices and the train-fitted scaler.
        """
        payload = _validate_payload(
            load_bay_traffic_cache(cache_dir, dtype=dtype),
            expected_nodes=cls.NUM_SENSORS,
        )
        return split_from_cache(
            payload,
            name="PEMS-BAY",
            dtype=dtype,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )


class PemsTrafficBenchmark:
    """Traffic flow from four California districts (PEMS03, 04, 07, and 08).

    Choose the district with ``variant``. :meth:`load_sequence` and :meth:`load_split`
    read the cached window, and :meth:`load_raw_sequence` reads the full archive. Only
    PEMS07 comes with the repository. The other districts, ``"04"`` included, need files
    made with ``scripts/download_pems.py``.

    Attributes
    ----------
    IN_CHANNELS : int
        Flow feature dimension (``1``).
    variant : str
        Normalized district key (``"03"``, ``"04"``, ``"07"``, or ``"08"``).
    NUM_SENSORS : int
        Sensor count for the selected variant.

    Notes
    -----
    Dataset card:

    * Scope: highway flow in vehicles per 5 minutes.
    * Size: 358 sensors (03), 307 (04), 883 (07), 170 (08). The PEMS07 file in the
      repository holds one day (288 steps), its archive 28,224 steps.
    * Format: one channel. A rebuilt file holds flow and a mask of missing readings; the
      one-day PEMS07 sample holds z-scores without units.
    * Source: Caltrans PeMS, as packaged for ASTGCN and STFGNN. Cite PeMS and the
      package you download.
    * License: Caltrans PeMS terms. Only the PEMS07 archive is in the repository; the
      others are downloaded.
    * Limits: the adjacency is the static one from the package. In the PEMS07 sample
      one-way links also run backward.
    * Version: ``pems0x_v1`` for the sample. Rebuilt files use schema 2.
    """

    IN_CHANNELS = IN_CHANNELS

    def __init__(self, variant: str = "04") -> None:
        """Bind a PEMS0X district variant.

        Parameters
        ----------
        variant : str, optional
            District key (``"03"``, ``"04"``, ``"07"``, or ``"08"``).
            Default is ``"04"``.
        """
        self.variant = normalize_pems_variant(variant)
        self.NUM_SENSORS = VARIANT_NUM_SENSORS[self.variant]

    @classmethod
    def load_topology(
        cls,
        variant: str = "04",
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> TopologyPayload:
        """Load cached PEMS0X graph topology for ``variant``.

        Parameters
        ----------
        variant : str
            District ``"03"``, ``"04"`` (default), ``"07"``, or ``"08"``.
        cache_dir : Path | None
            Cache directory. ``None`` uses :func:`default_variant_cache_dir`.
        dtype : torch.dtype
            Dtype of ``edge_weight``.

        Returns
        -------
        TopologyPayload
            Weighted sensor graph, generated sensor IDs, and flow units.

        Raises
        ------
        FileNotFoundError
            If there is no cache file for this district.
        """
        key = normalize_pems_variant(variant)
        payload = load_variant_traffic_cache(key, cache_dir, dtype=dtype)
        return TopologyPayload(
            sensor_ids=list(payload["sensor_ids"]),
            edge_index=payload["edge_index"],
            edge_weight=payload["edge_weight"],
            num_nodes=int(payload["num_nodes"]),
            source_url=payload.get("source_url"),
            feature_units=cache_units(payload),
        )

    @classmethod
    def load_sequence(
        cls,
        variant: str = "04",
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        normalize: NormalizeMode = "train",
        train_ratio: float = DEFAULT_TRAIN_RATIO,
    ) -> GraphSnapshotSequence:
        """Load the flow of one district as a snapshot sequence.

        Parameters
        ----------
        variant : str, optional
            District key. Default is ``"04"``.
        cache_dir : Path or None, optional
            Directory containing ``traffic.pt``.
        dtype : torch.dtype, optional
            Feature dtype. Default is ``torch.float32``.
        normalize : {"train", "none"}, optional
            ``"train"`` standardizes each sensor with statistics of the first
            ``train_ratio`` of the window; ``"none"`` returns the stored
            values. Default is ``"train"``.
        train_ratio : float, optional
            Training fraction used for scaling. Default is ``0.7``.

        Returns
        -------
        GraphSnapshotSequence
            Snapshots with ``observation_masks`` when readings are missing.
        """
        key = normalize_pems_variant(variant)
        payload = _validate_payload(
            load_variant_traffic_cache(key, cache_dir, dtype=dtype),
            expected_nodes=VARIANT_NUM_SENSORS[key],
        )
        return sequence_from_cache(
            payload,
            name=f"PEMS{key}",
            dtype=dtype,
            normalize=normalize,
            train_ratio=train_ratio,
        )

    @classmethod
    def load_split(
        cls,
        variant: str = "04",
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
    ) -> ScaledTemporalSplit:
        """Load training, validation, and test parts, scaled on the training part.

        Parameters
        ----------
        variant : str, optional
            District key. Default is ``"04"``.
        cache_dir : Path or None, optional
            Directory containing ``traffic.pt``.
        dtype : torch.dtype, optional
            Feature dtype. Default is ``torch.float32``.
        train_ratio, val_ratio, test_ratio : float, optional
            Split fractions; must sum to ``1``. Defaults are the
            ``0.6 / 0.2 / 0.2`` convention of the PEMS0X flow datasets.

        Returns
        -------
        ScaledTemporalSplit
            Standardized slices and the train-fitted scaler.
        """
        key = normalize_pems_variant(variant)
        payload = _validate_payload(
            load_variant_traffic_cache(key, cache_dir, dtype=dtype),
            expected_nodes=VARIANT_NUM_SENSORS[key],
        )
        return split_from_cache(
            payload,
            name=f"PEMS{key}",
            dtype=dtype,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

    @classmethod
    def load_raw_sequence(
        cls,
        variant: str = "07",
        *,
        npz_path: Path | None = None,
        adj_csv_path: Path | None = None,
        offset: int = 0,
        num_timesteps: int | None = None,
        node_indices: Sequence[int] | None = None,
        mirror_one_way: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> GraphSnapshotSequence:
        """Load flow in vehicles per 5 minutes from the community archive.

        The repository tracks the PEMS07 archive, so this works offline for
        ``variant="07"``. Other districts need local files.

        Parameters
        ----------
        variant : str, optional
            District key. Default is ``"07"``.
        npz_path : Path or None, optional
            Archive with a ``data`` array ``(T, N, C)``. Defaults to
            ``data/pemsXX/raw/PEMSXX.npz``.
        adj_csv_path : Path or None, optional
            Dense adjacency CSV. Defaults to
            ``data/pemsXX/raw/PEMSXX_adj.csv``.
        offset : int, optional
            First 5-minute row to load. Default is ``0``.
        num_timesteps : int or None, optional
            Number of rows. ``None`` loads everything after ``offset``.
        node_indices : sequence of int or None, optional
            Sensors to keep, in the given order, with the induced subgraph.
        mirror_one_way : bool, optional
            Mirror one-way road links. Default is ``False``.
        dtype : torch.dtype, optional
            Feature dtype. Default is ``torch.float32``.

        Returns
        -------
        GraphSnapshotSequence
            Unscaled flows. A missing reading has the last value of its sensor, or the
            first one if there is none before it, and is ``False`` in
            ``observation_masks``.

        Raises
        ------
        FileNotFoundError
            If the archive or the adjacency file is missing.
        ValueError
            If the sensor count does not match the district, the district is unknown, or
            the requested rows are outside the archive.
        """
        key = normalize_pems_variant(variant)
        raw_dir = default_variant_cache_dir(key) / "raw"
        npz_path = raw_dir / f"PEMS{key}.npz" if npz_path is None else Path(npz_path)
        adj_csv_path = (
            raw_dir / f"PEMS{key}_adj.csv"
            if adj_csv_path is None
            else Path(adj_csv_path)
        )
        for path in (npz_path, adj_csv_path):
            if not path.is_file():
                msg = f"PEMS{key} raw file not found: {path}"
                raise FileNotFoundError(msg)
        flows = read_npz_flow_window(
            npz_path, num_timesteps=num_timesteps, offset=offset
        )
        adjacency = read_adjacency_csv(adj_csv_path)
        expected = VARIANT_NUM_SENSORS[key]
        if flows.shape[1] != expected or adjacency.shape[0] != expected:
            msg = (
                f"PEMS{key} expects {expected} sensors, got flows for "
                f"{flows.shape[1]} and adjacency for {adjacency.shape[0]}"
            )
            raise ValueError(msg)
        if node_indices is not None:
            keep = np.asarray(list(node_indices), dtype=np.int64)
            flows = flows[:, keep]
            adjacency = adjacency[np.ix_(keep, keep)]
        return GraphSnapshotSequence.from_arrays(
            preprocess_speeds(flows)[:, :, None],
            adjacency_to_edge_index(adjacency, mirror_one_way=mirror_one_way),
            edge_weight=adjacency_to_edge_weight(
                adjacency, mirror_one_way=mirror_one_way
            ),
            observation_masks=observed_speed_mask(flows),
            dtype=dtype,
        )
