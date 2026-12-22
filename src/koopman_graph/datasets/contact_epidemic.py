"""Face-to-face contacts in a primary school, from SocioPatterns.

A measured contact network with a time series of contact counts. For simulated epidemics
see :class:`~koopman_graph.datasets.EpidemicNetworkBenchmark`.

Licensing
---------
The data are licensed CC-BY-NC-SA by SocioPatterns. The package does not include them;
the repository has a small derived file in ``data/contact_epidemic/``.
``scripts/download_contact_epidemic.py`` downloads them and checks their SHA-256. You
are responsible for the non-commercial and share-alike terms.
"""

from __future__ import annotations

import gzip
import io
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.datasets.cache_cli import warn_force_ignored
from koopman_graph.datasets.download import (
    download_url_bytes,
    resolve_cache_path,
    verify_sha256,
    verify_sha256_bytes,
)
from koopman_graph.datasets.teaching_cache import (
    DEFAULT_TRAIN_RATIO,
    NormalizeMode,
    cache_units,
    raw_cache_fields,
    sequence_from_cache,
)
from koopman_graph.datasets.topology import TopologyPayload

CONTACTS_URL = "https://sociopatterns.org/assets/data/primaryschool.csv.gz"
METADATA_URL = "https://sociopatterns.org/assets/data/primaryschool_metadata.txt"
CONTACTS_SHA256 = "5c93d9f5a61ad44b3c90fb5146d42345ae86dd44d77bc5da2461989d3d547fc9"
METADATA_SHA256 = "92844d1206ba38825d6ca801563cfc5c0f1c993f3efd012012c21aceaeff4329"
DATASET_PAGE_URL = (
    "https://sociopatterns.org/datasets/primary-school-temporal-network-data/"
)

NUM_NODES = 242
IN_CHANNELS = 1
INTENSITY_UNITS = "contacts / bin"
DEFAULT_BIN_SECONDS = 3600
DEFAULT_NUM_BINS = 24
CACHE_FILENAME = "contact.pt"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "contact_epidemic"


def _default_cache_path(cache_dir: Path | None = None) -> Path:
    """Return the default path of ``contact.pt``.

    Parameters
    ----------
    cache_dir : Path or None
        Folder of the file. ``None`` uses ``data/contact_epidemic``.

    Returns
    -------
    Path
        Path of the cache file.
    """
    return resolve_cache_path(
        cache_dir,
        default_dir=DEFAULT_CACHE_DIR,
        filename=CACHE_FILENAME,
    )


def download_contacts_bytes(*, verify: bool = True) -> bytes:
    """Download the gzipped primary-school contact list.

    Parameters
    ----------
    verify : bool
        Check the download against the pinned SHA256. Default ``True``.

    Returns
    -------
    bytes
        The gzip file as downloaded (not decompressed).

    Raises
    ------
    ValueError
        If ``verify`` is ``True`` and the SHA256 does not match.
    OSError
        If the download fails.
    """
    raw = download_url_bytes(
        CONTACTS_URL, label="SocioPatterns primary-school contacts"
    )
    if verify:
        # Hash the on-wire gzip bytes (not the decompressed TSV).
        verify_sha256_bytes(
            raw,
            CONTACTS_SHA256,
            label="SocioPatterns primary-school contacts",
        )
    return raw


def download_metadata_text(*, verify: bool = True) -> str:
    """Download primary-school node metadata (id, class, gender).

    Parameters
    ----------
    verify : bool
        Check the download against the pinned SHA256. Default ``True``.

    Returns
    -------
    str
        UTF-8 decoded metadata, one ``id class gender`` row per node.

    Raises
    ------
    ValueError
        If ``verify`` is ``True`` and the SHA256 does not match.
    OSError
        If the download fails.
    """
    raw = download_url_bytes(
        METADATA_URL, label="SocioPatterns primary-school metadata"
    )
    if verify:
        verify_sha256_bytes(
            raw,
            METADATA_SHA256,
            label="SocioPatterns primary-school metadata",
        )
    return raw.decode("utf-8")


def parse_metadata(text: str) -> tuple[list[int], list[str], list[str]]:
    """Parse SocioPatterns metadata into ordered node ids / classes / genders.

    Parameters
    ----------
    text : str
        Whitespace-separated ``id class gender`` rows, 242 non-blank lines.

    Returns
    -------
    tuple
        ``(node_ids, classes, genders)`` aligned lists.

    Raises
    ------
    ValueError
        If a line has fewer than three fields, or the number of nodes is not the
        expected one.
    """
    node_ids: list[int] = []
    classes: list[str] = []
    genders: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            msg = f"metadata line must have id class gender, got {line!r}"
            raise ValueError(msg)
        node_ids.append(int(parts[0]))
        classes.append(parts[1])
        genders.append(parts[2])
    if len(node_ids) != NUM_NODES:
        msg = f"Expected {NUM_NODES} metadata rows, got {len(node_ids)}"
        raise ValueError(msg)
    return node_ids, classes, genders


def _open_contacts_text(contacts: bytes | str | Path) -> io.TextIOBase:
    """Open contact data as text, whether it is gzipped or plain.

    Parameters
    ----------
    contacts : bytes, str, or Path
        The data, their text, or a file to read.

    Returns
    -------
    io.TextIOBase
        Text stream over the contact list.
    """
    if isinstance(contacts, Path):
        raw = contacts.read_bytes()
    elif isinstance(contacts, str):
        raw = contacts.encode("utf-8")
    else:
        raw = contacts
    if raw[:2] == b"\x1f\x8b":
        handle = gzip.GzipFile(fileobj=io.BytesIO(raw))
        return io.TextIOWrapper(handle, encoding="utf-8")
    if isinstance(raw, bytes):
        return io.StringIO(raw.decode("utf-8"))
    return io.StringIO(raw)


def parse_contact_events(
    contacts: bytes | str | Path,
) -> list[tuple[int, int, int]]:
    """Parse ``(t, i, j)`` contact events from SocioPatterns TSV/GZ.

    Parameters
    ----------
    contacts : bytes, str, or Path
        Gzipped or plain tab-separated contact list: the data (``bytes``), the text
        itself (``str``), or a file to read (``Path``).

    Returns
    -------
    list of tuple
        Events as ``(time_seconds, node_i, node_j)``.

    Raises
    ------
    ValueError
        If a line has fewer than three fields, or there are no events.
    """
    events: list[tuple[int, int, int]] = []
    with _open_contacts_text(contacts) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                msg = f"contact line must start with t i j, got {line!r}"
                raise ValueError(msg)
            events.append((int(parts[0]), int(parts[1]), int(parts[2])))
    if not events:
        msg = "contact list is empty"
        raise ValueError(msg)
    return events


def build_contact_cache_payload(
    contacts: bytes | str | Path,
    metadata_text: str,
    *,
    bin_seconds: int = DEFAULT_BIN_SECONDS,
    num_bins: int = DEFAULT_NUM_BINS,
    time_offset: int | None = None,
    source_url: str = DATASET_PAGE_URL,
) -> dict[str, Any]:
    """Build the cached dataset from the contact list and the metadata.

    Parameters
    ----------
    contacts : bytes | str | Path
        Contact list ``t i j ...``: gzip or plain bytes, the text itself
        (``str``), or a file to read (``Path``).
    metadata_text : str
        Contents of the node metadata file (``id class gender`` rows).
    bin_seconds : int
        Width of one time bin in seconds, ``>= 1``. Default ``3600``.
    num_bins : int
        Number of bins in the window, ``>= 1``. Default ``24``.
    time_offset : int | None
        Window start in dataset seconds. ``None`` uses the earliest event.
    source_url : str
        Provenance URL stored in the payload.

    Returns
    -------
    dict[str, Any]
        Topology (``edge_index``, ``edge_weight``), ``speeds`` holding contact
        counts ``(num_bins, 242, 1)``, node metadata, and window settings.

    Raises
    ------
    ValueError
        If a bin setting is below ``1``, parsing fails, or the window has no
        contacts.

    Notes
    -----
    One contact is one 20-second interval in which two people were close. An edge weight
    is the number of contacts between two people in the window. Features are contact
    counts per person and time bin, unscaled; the loader standardizes them on the
    training part. Contacts with a person who is not in the metadata are left out.
    """
    if bin_seconds < 1:
        msg = f"bin_seconds must be >= 1, got {bin_seconds}"
        raise ValueError(msg)
    if num_bins < 1:
        msg = f"num_bins must be >= 1, got {num_bins}"
        raise ValueError(msg)

    node_ids, classes, genders = parse_metadata(metadata_text)
    id_to_index = {node_id: index for index, node_id in enumerate(node_ids)}
    events = parse_contact_events(contacts)
    t_min = min(event[0] for event in events)
    start = t_min if time_offset is None else int(time_offset)
    end = start + num_bins * bin_seconds

    edge_counts: dict[tuple[int, int], float] = defaultdict(float)
    intensities = np.zeros((num_bins, NUM_NODES), dtype=np.float32)

    for time_s, left, right in events:
        if time_s < start or time_s >= end:
            continue
        if left not in id_to_index or right not in id_to_index:
            continue
        i = id_to_index[left]
        j = id_to_index[right]
        if i == j:
            continue
        bin_index = (time_s - start) // bin_seconds
        intensities[bin_index, i] += 1.0
        intensities[bin_index, j] += 1.0
        key = (i, j) if i < j else (j, i)
        edge_counts[key] += 1.0

    if not edge_counts:
        msg = (
            f"No contacts in the selected time window "
            f"[start={start}, bins={num_bins}, bin_seconds={bin_seconds}]"
        )
        raise ValueError(msg)

    src: list[int] = []
    dst: list[int] = []
    weights: list[float] = []
    for (i, j), count in sorted(edge_counts.items()):
        src.extend([i, j])
        dst.extend([j, i])
        weights.extend([count, count])

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float32)

    return {
        "benchmark": "contact_epidemic",
        "sensor_ids": [str(node_id) for node_id in node_ids],
        "node_classes": classes,
        "node_genders": genders,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        **raw_cache_fields(intensities, units=INTENSITY_UNITS),
        "num_nodes": NUM_NODES,
        "source_url": source_url,
        "bin_seconds": int(bin_seconds),
        "num_bins": int(num_bins),
        "time_offset": int(start),
        "feature": "contact_intensity",
        "license": "CC-BY-NC-SA",
    }


def ensure_contact_cache(
    cache_dir: Path | None = None,
    *,
    force: bool = False,
    contacts_path: Path | None = None,
    metadata_path: Path | None = None,
    bin_seconds: int = DEFAULT_BIN_SECONDS,
    num_bins: int = DEFAULT_NUM_BINS,
    time_offset: int | None = None,
    expected_contacts_sha256: str | None = None,
    fetch: bool = False,
) -> Path:
    """Build the cached dataset if the file is missing.

    Parameters
    ----------
    fetch : bool, optional
        When ``True`` and local paths are omitted, download SocioPatterns
        assets (with built-in SHA256 verification).
    cache_dir : Path | None
        Cache directory. ``None`` uses ``data/contact_epidemic``.
    force : bool
        Rebuild over an existing cache. With no inputs and ``fetch=False``,
        the existing file is kept, with a warning.
    contacts_path : Path | None
        Local contact list, gzip or plain.
    metadata_path : Path | None
        Local node metadata file.
    bin_seconds : int
        Width of one time bin in seconds. Default ``3600``.
    num_bins : int
        Number of time bins. Default ``24``.
    time_offset : int | None
        Window start in dataset seconds. ``None`` uses the earliest event.
    expected_contacts_sha256 : str | None
        If given, verify ``contacts_path`` against this digest.

    Returns
    -------
    Path
        Location of ``contact.pt``.

    Raises
    ------
    FileNotFoundError
        If there is no cached file, ``fetch`` is ``False``, and ``contacts_path`` or
        ``metadata_path`` is missing.
    """
    path = _default_cache_path(cache_dir)
    if path.exists() and not force:
        return path

    contacts_bytes: bytes | None = None
    metadata_text: str | None = None
    cache_root = path.parent

    if contacts_path is not None:
        if expected_contacts_sha256 is not None:
            verify_sha256(contacts_path, expected_contacts_sha256)
        contacts_bytes = contacts_path.read_bytes()
    if metadata_path is not None:
        metadata_text = metadata_path.read_text(encoding="utf-8")

    if contacts_bytes is None or metadata_text is None:
        if fetch:
            cache_root.mkdir(parents=True, exist_ok=True)
            if contacts_bytes is None:
                contacts_bytes = download_contacts_bytes(verify=True)
                contacts_dest = cache_root / "primaryschool.csv.gz"
                contacts_dest.write_bytes(contacts_bytes)
            if metadata_text is None:
                metadata_text = download_metadata_text(verify=True)
                metadata_dest = cache_root / "primaryschool_metadata.txt"
                metadata_dest.write_text(metadata_text, encoding="utf-8")
        elif path.exists():
            warn_force_ignored(path)
            return path
        else:
            msg = (
                "Contact-epidemic cache is missing. Provide --contacts-path and "
                "--metadata-path to scripts/download_contact_epidemic.py, or "
                "pass --fetch (CC-BY-NC-SA; user responsibility)."
            )
            raise FileNotFoundError(msg)

    payload = build_contact_cache_payload(
        contacts_bytes,
        metadata_text,
        bin_seconds=bin_seconds,
        num_bins=num_bins,
        time_offset=time_offset,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_contact_cache(
    cache_dir: Path | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Load cached contact topology and intensity series.

    Parameters
    ----------
    cache_dir : Path | None
        Cache directory. ``None`` uses ``data/contact_epidemic``. The cache
        must already exist.
    dtype : torch.dtype
        Dtype of ``speeds`` and ``edge_weight``.

    Returns
    -------
    dict[str, Any]
        Saved payload. ``speeds`` with shape ``(T, 242, 1)`` holds contact counts, or
        z-scores of them when the file has no ``units`` entry, as the file in the
        repository.

    Raises
    ------
    FileNotFoundError
        If there is no cached file.
    """
    path = ensure_contact_cache(cache_dir)
    payload = torch.load(path, weights_only=False)
    payload["edge_index"] = payload["edge_index"].to(dtype=torch.long)
    payload["speeds"] = payload["speeds"].to(dtype=dtype)
    if payload.get("edge_weight") is not None:
        payload["edge_weight"] = payload["edge_weight"].to(dtype=dtype)
    return payload


class ContactEpidemicBenchmark:
    """Contacts between children and teachers in a primary school.

    Public entry points: ``load_topology`` / ``load_sequence`` (no ``generate``).

    Attributes
    ----------
    NUM_NODES : int
        Fixed individual count (``242``).
    IN_CHANNELS : int
        Contact-intensity feature dimension (``1``).

    Notes
    -----
    Dataset card:

    * Scope: face-to-face contacts of children and teachers, 20-second resolution.
    * Size: 242 people. The cache holds 24 hourly bins by default
      (``bin_seconds=3600``).
    * Format: one channel, contact counts, on a weighted undirected graph. The copy in
      the repository stores the counts as z-scores over the whole window; rebuild the
      file to get counts.
    * Source: SocioPatterns, primary school temporal network
      (https://sociopatterns.org/datasets/primary-school-temporal-network-data/). Cite
      Gemmetto et al., BMC Infect Dis 2014, and Stehlé et al., PLoS ONE 2011, and
      acknowledge the SocioPatterns collaboration.
    * License: CC BY-NC-SA, also for files derived from the data. No commercial use.
      The repository holds a copy under this license; the package on PyPI does not.
    * Limits: contact counts are not infection states. The cached window is one day, and
      14 of its 24 hourly bins are the night without contacts, which includes most of
      the validation and test parts.
    * Version: ``contact_epidemic_v1``.
    """

    NUM_NODES = NUM_NODES
    IN_CHANNELS = IN_CHANNELS

    @classmethod
    def load_topology(
        cls,
        cache_dir: Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> TopologyPayload:
        """Load cached contact-graph topology.

        Parameters
        ----------
        cache_dir : Path | None
            Cache directory. ``None`` uses ``data/contact_epidemic``.
        dtype : torch.dtype
            Ignored; edge weights are ``float32``.

        Returns
        -------
        TopologyPayload
            Undirected contact graph (both directions) weighted by contact
            counts, with node IDs and units.

        Raises
        ------
        FileNotFoundError
            If there is no cached file.

        Notes
        -----
        Node identifiers are exposed via ``sensor_ids`` (SocioPatterns
        anonymous integer IDs as strings). Class/gender lists are stored in
        the on-disk cache and are not part of ``TopologyPayload`` fields.
        """
        del dtype  # topology tensors are index/weight only
        payload = load_contact_cache(cache_dir)
        return TopologyPayload(
            edge_index=payload["edge_index"],
            num_nodes=int(payload["num_nodes"]),
            edge_weight=payload.get("edge_weight"),
            sensor_ids=list(payload["sensor_ids"]),
            source_url=payload.get("source_url", DATASET_PAGE_URL),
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
        """Load the contact counts per person and time bin.

        Parameters
        ----------
        cache_dir : Path or None, optional
            Directory containing ``contact.pt``.
        dtype : torch.dtype, optional
            Feature dtype. Default is ``torch.float32``.
        normalize : {"train", "none"}, optional
            ``"train"`` standardizes each node with statistics of the first
            ``train_ratio`` of the window; ``"none"`` returns the stored
            values. Default is ``"train"``.
        train_ratio : float, optional
            Training fraction used for scaling. Default is ``0.7``.

        Returns
        -------
        GraphSnapshotSequence
            Contact-intensity snapshots. Zero counts are genuine (nobody met),
            so no observation mask is attached.

        Raises
        ------
        ValueError
            If the cached series or node count has an unexpected shape.
        FileNotFoundError
            If there is no cached file.

        Warns
        -----
        TeachingCacheWarning
            If the file stores z-scores instead of contact counts.
        """
        payload = load_contact_cache(cache_dir, dtype=dtype)
        speeds = payload["speeds"]
        if speeds.ndim != 3 or speeds.shape[2] != IN_CHANNELS:
            msg = (
                f"Expected speeds shape (T, N, {IN_CHANNELS}), "
                f"got {tuple(speeds.shape)}"
            )
            raise ValueError(msg)
        if int(payload["num_nodes"]) != NUM_NODES:
            msg = f"Expected {NUM_NODES} nodes, got {payload['num_nodes']}"
            raise ValueError(msg)
        return sequence_from_cache(
            payload,
            name="contact-epidemic",
            dtype=dtype,
            normalize=normalize,
            train_ratio=train_ratio,
            detect_outages=False,
        )
