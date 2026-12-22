"""METR-LA traffic speeds."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from koopman_graph.data import GraphSnapshotSequence, ScaledTemporalSplit
from koopman_graph.datasets.download import (
    download_url_text,
    resolve_cache_path,
    verify_sha256,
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
SENSOR_IDS_URL = f"{DCRNN_SENSOR_GRAPH_BASE}/graph_sensor_ids.txt"
DISTANCES_URL = f"{DCRNN_SENSOR_GRAPH_BASE}/distances_la_2012.csv"
DEFAULT_H5_MIRROR_URL = (
    "https://huggingface.co/datasets/MintBruce/SkyTraffic/resolve/main/metr-la.h5"
)
# Content SHA256 of DEFAULT_H5_MIRROR_URL (HF LFS oid; verified 2026-07-25).
DEFAULT_H5_SHA256 = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"
DCRNN_H5_GOOGLE_DRIVE = (
    "https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX"
)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "metr_la"
TRAFFIC_FILENAME = "traffic.pt"
DEFAULT_H5_FILENAME = "metr-la.h5"
NUM_SENSORS = 207
IN_CHANNELS = 1
SPEED_UNITS = "mph"
# One weekday of 5-minute samples from a high-contrast congestion day
# (HDF5 row offset ``DEFAULT_TIMESTEP_OFFSET``).
DEFAULT_NUM_TIMESTEPS = 288
DEFAULT_TIMESTEP_OFFSET = 6048


def _default_traffic_path(cache_dir: Path | None = None) -> Path:
    """Return the default on-disk path for cached METR-LA traffic data.

    Parameters
    ----------
    cache_dir : Path or None, optional
        Root cache directory. Defaults to ``data/metr_la`` at the repository
        root.

    Returns
    -------
    Path
        Path to ``traffic.pt`` inside the cache directory.
    """
    return resolve_cache_path(
        cache_dir,
        default_dir=DEFAULT_CACHE_DIR,
        filename=TRAFFIC_FILENAME,
    )


def download_sensor_ids() -> list[str]:
    """Download the ordered METR-LA sensor ID list from the DCRNN repository.

    Returns
    -------
    list of str
        Sensor identifiers in graph node order.

    Raises
    ------
    OSError
        If the download fails.
    """
    text = download_url_text(
        SENSOR_IDS_URL,
        label="METR-LA sensor IDs",
    ).strip()
    return text.split(",")


def download_distances_csv() -> str:
    """Download the METR-LA pairwise road-distance CSV from DCRNN.

    Returns
    -------
    str
        Raw CSV text with columns ``from``, ``to``, and ``cost``.

    Raises
    ------
    OSError
        If the download fails.
    """
    return download_url_text(DISTANCES_URL, label="METR-LA distances")


def build_adjacency_matrix(
    distance_csv: str,
    sensor_ids: list[str],
    *,
    normalized_k: float = 0.1,
) -> np.ndarray:
    """Build a Gaussian-kernel adjacency matrix from DCRNN distance CSV data.

    Follows the preprocessing in the
    `DCRNN gen_adj_mx script <https://github.com/liyaguang/DCRNN/blob/master/scripts/gen_adj_mx.py>`_.

    Parameters
    ----------
    distance_csv : str
        CSV text with columns ``from``, ``to``, and ``cost``.
    sensor_ids : list of str
        Ordered sensor identifiers.
    normalized_k : float, optional
        Entries below this threshold after kernel normalization are zeroed.
        Default is ``0.1``.

    Returns
    -------
    ndarray
        Adjacency matrix with shape ``(len(sensor_ids), len(sensor_ids))``.

    Raises
    ------
    ValueError
        If ``normalized_k`` is outside 0 to 1.
    """
    if not 0.0 <= normalized_k <= 1.0:
        msg = f"normalized_k must be in [0, 1], got {normalized_k}"
        raise ValueError(msg)

    num_sensors = len(sensor_ids)
    dist_mx = np.full((num_sensors, num_sensors), np.inf, dtype=np.float32)
    sensor_id_to_ind = {sensor_id: index for index, sensor_id in enumerate(sensor_ids)}

    reader = csv.DictReader(io.StringIO(distance_csv))
    for row in reader:
        from_id = row["from"]
        to_id = row["to"]
        if from_id not in sensor_id_to_ind or to_id not in sensor_id_to_ind:
            continue
        dist_mx[sensor_id_to_ind[from_id], sensor_id_to_ind[to_id]] = float(row["cost"])

    distances = dist_mx[~np.isinf(dist_mx)].flatten()
    std = float(distances.std())
    adj_mx = np.exp(-np.square(dist_mx / std))
    adj_mx[adj_mx < normalized_k] = 0.0
    return adj_mx.astype(np.float32)


def _directed_edges(
    adj_mx: np.ndarray,
    *,
    mirror_one_way: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """List the edges of a weighted adjacency matrix in row-major order.

    Parameters
    ----------
    adj_mx : ndarray
        Weighted adjacency matrix.
    mirror_one_way : bool
        Emit the missing reverse of every one-way link with the same weight.

    Returns
    -------
    tuple of ndarray
        Source indices, destination indices, and weights.
    """
    src, dst = np.nonzero(adj_mx > 0.0)
    weight = adj_mx[src, dst]
    if not mirror_one_way:
        return src, dst, weight
    one_way = adj_mx[dst, src] <= 0.0
    # A mirrored edge directly follows its forward edge.
    repeats = 1 + one_way.astype(np.int64)
    position = np.repeat(np.arange(src.size), repeats)
    mirrored = np.zeros(position.size, dtype=bool)
    mirrored[np.cumsum(repeats)[one_way] - 1] = True
    return (
        np.where(mirrored, dst[position], src[position]),
        np.where(mirrored, src[position], dst[position]),
        weight[position],
    )


def adjacency_to_edge_index(
    adj_mx: np.ndarray,
    *,
    mirror_one_way: bool = False,
) -> Tensor:
    """Convert an adjacency matrix to a directed PyG ``edge_index``.

    Each positive entry ``A[i, j]`` emits the edge ``(i → j)`` once, and a positive
    diagonal entry gives a self-loop. Road graphs are directed, so a link that exists in
    one direction only stays one-way unless ``mirror_one_way=True``.

    Parameters
    ----------
    adj_mx : ndarray
        Weighted adjacency matrix.
    mirror_one_way : bool, optional
        Also emit ``(j → i)`` for one-way links, which makes the sparsity
        pattern symmetric. Default is ``False``.

    Returns
    -------
    Tensor
        Long tensor with shape ``(2, num_edges)``.
    """
    src, dst, _ = _directed_edges(adj_mx, mirror_one_way=mirror_one_way)
    return torch.from_numpy(np.stack([src, dst]).astype(np.int64))


def adjacency_to_edge_weight(
    adj_mx: np.ndarray,
    *,
    mirror_one_way: bool = False,
) -> Tensor:
    """Extract scalar edge weights aligned with :func:`adjacency_to_edge_index`.

    Parameters
    ----------
    adj_mx : ndarray
        Weighted adjacency matrix.
    mirror_one_way : bool, optional
        Must match the value passed to :func:`adjacency_to_edge_index`. A
        mirrored edge reuses the forward weight. Default is ``False``.

    Returns
    -------
    Tensor
        Float tensor with shape ``(num_edges,)``.
    """
    _, _, weight = _directed_edges(adj_mx, mirror_one_way=mirror_one_way)
    return torch.from_numpy(weight.astype(np.float32))


def read_h5_speed_window(
    h5_path: Path,
    *,
    num_timesteps: int,
    offset: int = 0,
) -> np.ndarray:
    """Read a window of METR-LA speed values from an HDF5 file.

    Parameters
    ----------
    h5_path : Path
        Path to ``metr-la.h5`` in the DCRNN pandas HDF5 format.
    num_timesteps : int
        Number of consecutive 5-minute readings to load.
    offset : int, optional
        Starting row offset in the speed table. Default is ``0``.

    Returns
    -------
    ndarray
        Speed array with shape ``(num_timesteps, num_sensors)``.

    Raises
    ------
    ImportError
        If ``h5py`` is not installed.
    ValueError
        If the requested window exceeds the available rows.
    """
    try:
        import h5py
    except ImportError as exc:
        msg = "h5py is required to read METR-LA HDF5 files (`pip install h5py`)"
        raise ImportError(msg) from exc

    with h5py.File(h5_path, "r") as handle:
        values = handle["df/block0_values"]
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


def preprocess_speeds(speeds: np.ndarray) -> np.ndarray:
    """Impute missing METR-LA readings before normalization.

    The DCRNN HDF5 release encodes missing loop-detector samples as ``0``.
    Non-positive values are treated as missing and filled along time per
    sensor using forward fill followed by backward fill. The filled entries
    are not measurements: store :func:`observed_speed_mask` next to the result
    so that losses and metrics can ignore them.

    Parameters
    ----------
    speeds : ndarray
        Raw speed array with shape ``(num_timesteps, num_sensors)``.

    Returns
    -------
    ndarray
        Imputed speeds with the same shape.

    Raises
    ------
    ValueError
        If ``speeds`` is not two-dimensional.
    """
    if speeds.ndim != 2:
        msg = f"speeds must have shape (num_timesteps, num_sensors), got {speeds.shape}"
        raise ValueError(msg)

    filled = speeds.astype(np.float32, copy=True)
    filled[filled <= 0.0] = np.nan
    num_timesteps, num_sensors = filled.shape

    for sensor in range(num_sensors):
        series = filled[:, sensor]
        if np.all(np.isnan(series)):
            filled[:, sensor] = 0.0
            continue

        last_valid = np.nan
        for step in range(num_timesteps):
            if not np.isnan(series[step]):
                last_valid = series[step]
            elif not np.isnan(last_valid):
                series[step] = last_valid

        next_valid = np.nan
        for step in range(num_timesteps - 1, -1, -1):
            if not np.isnan(series[step]):
                next_valid = series[step]
            # After the forward pass, any remaining NaN is a leading gap, so a
            # valid future value has always been seen by the backward scan.
            elif not np.isnan(next_valid):  # pragma: no branch
                series[step] = next_valid

        filled[:, sensor] = np.nan_to_num(series, nan=0.0)

    return filled


def observed_speed_mask(speeds: np.ndarray) -> np.ndarray:
    """Return which raw readings are measurements rather than missing codes.

    Parameters
    ----------
    speeds : ndarray
        Raw readings with shape ``(num_timesteps, num_sensors)``.

    Returns
    -------
    ndarray
        Boolean mask with the same shape; ``False`` for non-positive or
        non-finite readings.
    """
    return np.isfinite(speeds) & (speeds > 0.0)


def normalize_speeds(speeds: np.ndarray) -> np.ndarray:
    """Per-sensor z-score normalization along the time axis.

    The statistics come from every row that is passed in. Pass the training
    rows only, or use :class:`~koopman_graph.data.StandardScaler`, when the
    result feeds a forecasting experiment. The cache builders no longer call
    this function.

    Parameters
    ----------
    speeds : ndarray
        Speed array with shape ``(num_timesteps, num_sensors)``.

    Returns
    -------
    ndarray
        Normalized speeds with the same shape.
    """
    mean = speeds.mean(axis=0, keepdims=True)
    std = speeds.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return ((speeds - mean) / std).astype(np.float32)


def build_traffic_cache_payload(
    speeds: np.ndarray,
    sensor_ids: list[str],
    *,
    normalized_k: float = 0.1,
    source_h5_url: str = DEFAULT_H5_MIRROR_URL,
    timestep_offset: int = 0,
) -> dict[str, Any]:
    """Assemble a cache payload from speed readings and DCRNN graph metadata.

    Downloads the road distances for the graph. The payload stores speeds in mph
    (missing readings filled in time) and the observation mask. Scaling is left to the
    loaders, which fit it on the training slice.

    Parameters
    ----------
    speeds : ndarray
        Raw speed readings with shape ``(num_timesteps, num_sensors)``.
    sensor_ids : list of str
        Ordered sensor identifiers.
    normalized_k : float, optional
        Adjacency sparsity threshold. Default is ``0.1``.
    source_h5_url : str, optional
        Provenance URL for the speed source file.
    timestep_offset : int, optional
        Row offset used when extracting ``speeds`` from the HDF5 table.

    Returns
    -------
    dict
        Serializable cache payload for ``traffic.pt``.

    Raises
    ------
    ValueError
        If ``speeds`` is not two-dimensional or does not have one column per sensor in
        ``sensor_ids``, or ``normalized_k`` is outside 0 to 1.
    OSError
        If the download fails.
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

    distance_csv = download_distances_csv()
    adj_mx = build_adjacency_matrix(distance_csv, sensor_ids, normalized_k=normalized_k)
    edge_index = adjacency_to_edge_index(adj_mx)
    edge_weight = adjacency_to_edge_weight(adj_mx)

    return {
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
    }


def ensure_traffic_cache(
    cache_dir: Path | None = None,
    *,
    force: bool = False,
    h5_path: Path | None = None,
    num_timesteps: int = DEFAULT_NUM_TIMESTEPS,
    offset: int = DEFAULT_TIMESTEP_OFFSET,
    normalized_k: float = 0.1,
    expected_h5_sha256: str | None = None,
) -> Path:
    """Download graph metadata and build the METR-LA traffic cache if needed.

    Parameters
    ----------
    cache_dir : Path, optional
        Directory used for ``traffic.pt``. Defaults to ``data/metr_la``.
    force : bool, optional
        Rebuild the cache even when it already exists.
    h5_path : Path, optional
        Local ``metr-la.h5`` file used to refresh speed readings. When omitted
        and ``force=True``, an existing cache is reused without fetching HDF5.
    num_timesteps : int, optional
        Number of timesteps stored in the cache. Default is
        ``DEFAULT_NUM_TIMESTEPS`` (one weekday of 5-minute samples).
    offset : int, optional
        Starting row in the HDF5 speed table. Default is
        ``DEFAULT_TIMESTEP_OFFSET`` (high-contrast congestion day used by the
        tutorial cache).
    normalized_k : float, optional
        Adjacency sparsity threshold. Default is ``0.1``.
    expected_h5_sha256 : str, optional
        When provided, verify the local HDF5 digest before reading.

    Returns
    -------
    Path
        Path to ``traffic.pt``.

    Raises
    ------
    FileNotFoundError
        If the cache has to be built and ``h5_path`` is ``None``.
    ValueError
        If the digest does not match ``expected_h5_sha256``, or the window exceeds the
        rows of the speed table.
    ImportError
        If ``h5py`` is not installed and the cache has to be built.
    OSError
        If the download of the sensor list or the distances fails.
    """
    path = _default_traffic_path(cache_dir)
    if path.exists() and not force:
        return path
    if h5_path is None:
        if path.exists():
            return path
        msg = (
            "METR-LA cache is missing. Provide --h5-path or --fetch to "
            "scripts/download_metr_la.py after obtaining metr-la.h5 "
            "from the DCRNN release."
        )
        raise FileNotFoundError(msg)
    if expected_h5_sha256 is not None:
        verify_sha256(h5_path, expected_h5_sha256)

    sensor_ids = download_sensor_ids()
    speeds = read_h5_speed_window(h5_path, num_timesteps=num_timesteps, offset=offset)
    payload = build_traffic_cache_payload(
        speeds,
        sensor_ids,
        normalized_k=normalized_k,
        timestep_offset=offset,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def _ensure_edge_weight(payload: dict[str, Any]) -> Tensor:
    """Return the edge weights of a cache, computing them if they are missing.

    Parameters
    ----------
    payload : dict
        Cached METR-LA payload containing ``edge_index`` and ``sensor_ids``.

    Returns
    -------
    Tensor
        Scalar edge weights aligned with ``payload["edge_index"]``.
    """
    edge_weight = payload.get("edge_weight")
    if edge_weight is not None:
        return edge_weight

    sensor_ids = payload["sensor_ids"]
    normalized_k = float(payload.get("normalized_k", 0.1))
    distance_csv = download_distances_csv()
    adj_mx = build_adjacency_matrix(
        distance_csv,
        sensor_ids,
        normalized_k=normalized_k,
    )
    edge_index = payload["edge_index"]
    weights = [
        float(adj_mx[int(edge_index[0, idx].item()), int(edge_index[1, idx].item())])
        for idx in range(edge_index.shape[1])
    ]
    return torch.tensor(weights, dtype=torch.float32)


def load_traffic_cache(
    cache_dir: Path | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Load cached METR-LA topology and speed readings.

    Parameters
    ----------
    cache_dir : Path, optional
        Directory containing ``traffic.pt``.
    dtype : torch.dtype, optional
        Floating dtype for returned speeds and edge weights. Default is
        ``torch.float32``.

    Returns
    -------
    dict
        Cache payload with ``edge_index``, ``edge_weight``, and ``speeds``. The speeds
        have shape ``(T, 207, 1)``. They are in mph, or z-scores when the file has no
        ``units`` entry, as the file in the repository.

    Raises
    ------
    FileNotFoundError
        If there is no cached file.
    """
    path = ensure_traffic_cache(cache_dir)
    payload = torch.load(path, weights_only=False)
    payload["edge_index"] = payload["edge_index"].to(dtype=torch.long)
    payload["speeds"] = payload["speeds"].to(dtype=dtype)
    if payload.get("edge_weight") is None and "sensor_ids" in payload:
        payload["edge_weight"] = _ensure_edge_weight(payload)
    elif payload.get("edge_weight") is not None:
        payload["edge_weight"] = payload["edge_weight"].to(dtype=dtype)
    return payload


class MetrLaTrafficBenchmark:
    """Traffic speeds from 207 sensors in Los Angeles (METR-LA).

    The graph uses the Gaussian kernel of road distances from DCRNN.
    :meth:`load_sequence` returns the speeds, :meth:`load_split` splits and standardizes
    them, and :meth:`load_topology` returns the sensor graph.

    The file in the repository covers one weekday of 5-minute readings, stored as
    z-scores without mph values. On that day every sensor drops out from about 04:25 to
    08:30 and from 15:15 to 15:55; the file holds constants there, and the loaders mark
    those rows as unobserved. Its graph lists every road link in both directions, while
    a rebuilt file keeps one-way links. Both contain a self-loop at every sensor. For
    forecasting results, rebuild the file from the full history.

    Full speed history is distributed with the
    `DCRNN release <https://github.com/liyaguang/DCRNN>`_ (Google Drive /
    Baidu Yun). A public mirror is documented in ``scripts/download_metr_la.py``.

    Attributes
    ----------
    NUM_SENSORS : int
        Number of sensors in the METR-LA graph.
    IN_CHANNELS : int
        Node feature dimension (one speed per sensor).
    """

    NUM_SENSORS = NUM_SENSORS
    IN_CHANNELS = IN_CHANNELS

    @classmethod
    def load_topology(
        cls,
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> TopologyPayload:
        """Load cached METR-LA graph topology and metadata.

        Parameters
        ----------
        cache_dir : Path, optional
            Directory containing cached traffic artifacts. Defaults to the
            package ``data/metr_la`` directory.
        dtype : torch.dtype, optional
            Floating dtype for returned tensors. Default is ``torch.float32``.

        Returns
        -------
        TopologyPayload
            Frozen topology with ``sensor_ids``, ``edge_index``, ``edge_weight``,
            ``num_nodes``, ``source_h5_url``, and ``normalized_k`` (also supports
            mapping-style ``payload["edge_index"]`` access).
        """
        payload = load_traffic_cache(cache_dir, dtype=dtype)
        return TopologyPayload(
            sensor_ids=list(payload["sensor_ids"]),
            edge_index=payload["edge_index"],
            edge_weight=payload["edge_weight"],
            num_nodes=int(payload["num_nodes"]),
            source_h5_url=payload["source_h5_url"],
            normalized_k=float(payload["normalized_k"]),
            feature_units=cache_units(payload),
        )

    @classmethod
    def _load_payload(
        cls,
        cache_dir: Path | None,
        dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Load and validate the cached payload.

        Parameters
        ----------
        cache_dir : Path or None
            Directory containing cached traffic artifacts.
        dtype : torch.dtype
            Floating dtype for speed features.

        Returns
        -------
        dict
            Validated cache payload.

        Raises
        ------
        ValueError
            If the speed tensor or the sensor count has an unexpected shape.
        """
        payload = load_traffic_cache(cache_dir, dtype=dtype)
        speeds = payload["speeds"]
        if speeds.ndim != 3 or speeds.shape[2] != IN_CHANNELS:
            msg = (
                f"Expected speeds shape (T, N, {IN_CHANNELS}), "
                f"got {tuple(speeds.shape)}"
            )
            raise ValueError(msg)
        num_nodes = int(payload["num_nodes"])
        if num_nodes != NUM_SENSORS:
            msg = f"Expected {NUM_SENSORS} sensors, got {num_nodes}"
            raise ValueError(msg)
        return payload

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
        cache_dir : Path, optional
            Directory containing cached traffic artifacts. Defaults to the
            package ``data/metr_la`` directory.
        dtype : torch.dtype, optional
            Floating dtype for speed features. Default is ``torch.float32``.
        normalize : {"train", "none"}, optional
            ``"train"`` standardizes each sensor with statistics of the first
            ``train_ratio`` of the window; ``"none"`` returns the stored
            values. Default is ``"train"``.
        train_ratio : float, optional
            Training fraction used for scaling. Default is ``0.7``. Use the
            ratio of your own split, or call :meth:`load_split`.

        Returns
        -------
        :class:`~koopman_graph.data.GraphSnapshotSequence`
            Time-ordered graph snapshots with one speed feature per sensor and
            ``observation_masks`` that exclude missing readings.

        Raises
        ------
        FileNotFoundError
            If there is no cached file.

        Warns
        -----
        TeachingCacheWarning
            If the file stores z-scores instead of mph.
        """
        return sequence_from_cache(
            cls._load_payload(cache_dir, dtype),
            name="METR-LA",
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
        cache_dir : Path, optional
            Directory containing cached traffic artifacts.
        dtype : torch.dtype, optional
            Floating dtype for speed features. Default is ``torch.float32``.
        train_ratio, val_ratio, test_ratio : float, optional
            Split fractions; must sum to ``1``.

        Returns
        -------
        :class:`~koopman_graph.data.ScaledTemporalSplit`
            Standardized slices and the train-fitted scaler.
        """
        return split_from_cache(
            cls._load_payload(cache_dir, dtype),
            name="METR-LA",
            dtype=dtype,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )
