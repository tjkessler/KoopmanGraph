"""Read cached sensor data: units, missing readings, and splits.

Files exist in two versions. Version 2 stores physical values, a mask of missing
readings, and the unit. Version 1 files, used by the tutorials, store only z-scores
computed over the whole window. Their validation and test parts leak into the scaling,
and the units are lost.

Loading a version 1 file standardizes it again on the training part. The stored z-score
is affine per node, so the result equals what a scaler fitted on the training part would
have produced from the raw readings. Steps at which the whole network repeats itself are
marked as unobserved, and a :class:`TeachingCacheWarning` is shown once per dataset.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from koopman_graph.data import (
    GraphSnapshotSequence,
    ScaledTemporalSplit,
    StandardScaler,
    detect_network_outage,
    scaled_temporal_split,
)

CACHE_SCHEMA_VERSION = 2
STANDARDIZED_UNITS = "z-score (full cached window)"
DEFAULT_TRAIN_RATIO = 0.7

NormalizeMode = Literal["train", "none"]
_NORMALIZE_MODES: tuple[str, ...] = ("train", "none")
_WARNED: set[str] = set()


class TeachingCacheWarning(UserWarning):
    """Warns that a cached dataset stores z-scores instead of physical units.

    Notes
    -----
    The cache is a one-day sample in standardized units; errors computed on it
    are not comparable with published results in physical units.
    """


def raw_cache_fields(
    values: np.ndarray,
    *,
    units: str,
    observation_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return the entries that a version 2 cache file stores for a series.

    Parameters
    ----------
    values : ndarray
        Physical readings ``(num_timesteps, num_nodes)`` after imputation.
    units : str
        Physical unit name, for example ``"mph"``.
    observation_mask : ndarray or None, optional
        Boolean mask ``(num_timesteps, num_nodes)``; ``False`` marks readings
        that were missing before imputation.

    Returns
    -------
    dict
        ``speeds`` (``float32``, physical, shape ``(T, N, 1)``), ``units``,
        ``schema_version``, and ``observation_mask`` if one was given.
    """
    fields: dict[str, Any] = {
        "speeds": torch.tensor(values, dtype=torch.float32).unsqueeze(-1),
        "units": units,
        "schema_version": CACHE_SCHEMA_VERSION,
    }
    if observation_mask is not None:
        fields["observation_mask"] = torch.tensor(observation_mask, dtype=torch.bool)
    return fields


def is_standardized_cache(payload: Mapping[str, Any]) -> bool:
    """Return whether a cached dataset stores z-scores instead of physical units.

    Parameters
    ----------
    payload : Mapping
        Loaded cache payload.

    Returns
    -------
    bool
        ``True`` when the payload declares no physical units.
    """
    return payload.get("units") is None


def cache_units(payload: Mapping[str, Any]) -> str:
    """Return the unit of a cached series.

    Parameters
    ----------
    payload : Mapping
        Loaded cache payload.

    Returns
    -------
    str
        Physical unit, or :data:`STANDARDIZED_UNITS` for schema 1.
    """
    return STANDARDIZED_UNITS if is_standardized_cache(payload) else payload["units"]


def warn_standardized_cache(name: str) -> None:
    """Warn the first time ``name`` is loaded from a file without units.

    Parameters
    ----------
    name : str
        Dataset name shown in the message.
    """
    if name in _WARNED:
        return
    _WARNED.add(name)
    warnings.warn(
        f"The {name} cache is a short sample stored as z-scores over "
        "its whole window, without physical units. It is re-standardized on "
        "the training slice, but errors on it are not comparable with "
        "published results. Rebuild the cache from the raw archive to get "
        "physical units and the missing-value mask.",
        TeachingCacheWarning,
        stacklevel=4,
    )


def resolve_observation_mask(
    payload: Mapping[str, Any],
    values: Tensor,
    *,
    detect_outages: bool,
) -> Tensor | None:
    """Return which readings of a cached series were measured.

    Parameters
    ----------
    payload : Mapping
        Loaded cache payload.
    values : Tensor
        Cached series ``(num_timesteps, num_nodes, 1)``.
    detect_outages : bool
        Recover filled network outages from a payload that stores no mask.

    Returns
    -------
    Tensor or None
        Boolean mask ``(num_timesteps, num_nodes)``, or ``None`` when every
        reading is observed.
    """
    mask = payload.get("observation_mask")
    if mask is None and detect_outages and is_standardized_cache(payload):
        outage = detect_network_outage(values)
        mask = ~outage.unsqueeze(1).expand(values.shape[:2])
    if mask is None:
        return None
    mask = torch.as_tensor(mask, dtype=torch.bool)
    return None if bool(mask.all()) else mask.clone()


def sequence_from_cache(
    payload: Mapping[str, Any],
    *,
    name: str,
    dtype: torch.dtype,
    normalize: NormalizeMode = "train",
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    detect_outages: bool = True,
) -> GraphSnapshotSequence:
    """Build a snapshot sequence from a cache file.

    Parameters
    ----------
    payload : Mapping
        Loaded cache payload with ``speeds`` and ``edge_index``.
    name : str
        Dataset name used in :class:`TeachingCacheWarning`.
    dtype : torch.dtype
        Feature dtype.
    normalize : {"train", "none"}, optional
        ``"train"`` standardizes each node with the statistics of the first
        ``train_ratio`` of the window. ``"none"`` returns the stored values
        (physical units for schema 2). Default is ``"train"``.
    train_ratio : float, optional
        Fraction of the window treated as training data. Default is ``0.7``,
        matching :func:`~koopman_graph.data.temporal_split`.
    detect_outages : bool, optional
        Flag filled network outages in schema 1 payloads. Default is ``True``.

    Returns
    -------
    GraphSnapshotSequence
        Sequence with ``observation_masks`` when any reading is missing. If the
        training part has no measured reading at all, the values are not standardized.

    Raises
    ------
    ValueError
        If ``normalize`` is unknown or ``train_ratio`` is outside ``(0, 1]``.
    """
    if normalize not in _NORMALIZE_MODES:
        msg = f"normalize must be one of {_NORMALIZE_MODES}, got {normalize!r}"
        raise ValueError(msg)
    if not 0.0 < train_ratio <= 1.0:
        msg = f"train_ratio must be in (0, 1], got {train_ratio}"
        raise ValueError(msg)
    values = payload["speeds"].to(dtype=dtype)
    if is_standardized_cache(payload):
        warn_standardized_cache(name)
    mask = resolve_observation_mask(payload, values, detect_outages=detect_outages)
    if normalize == "train":
        num_train = min(values.shape[0], max(2, int(values.shape[0] * train_ratio)))
        train_mask = None if mask is None else mask[:num_train]
        if train_mask is None or bool(train_mask.any()):
            scaler = StandardScaler.fit(values[:num_train], train_mask)
            values = scaler.transform(values)
    return GraphSnapshotSequence.from_arrays(
        values,
        payload["edge_index"],
        edge_weight=payload.get("edge_weight"),
        observation_masks=mask,
        dtype=dtype,
    )


def split_from_cache(
    payload: Mapping[str, Any],
    *,
    name: str,
    dtype: torch.dtype,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    detect_outages: bool = True,
) -> ScaledTemporalSplit:
    """Split a cached series in time and standardize it on the training part.

    Parameters
    ----------
    payload : Mapping
        Loaded cache payload with ``speeds`` and ``edge_index``.
    name : str
        Dataset name used in :class:`TeachingCacheWarning`.
    dtype : torch.dtype
        Feature dtype.
    train_ratio, val_ratio, test_ratio : float, optional
        Split fractions; must sum to ``1``.
    detect_outages : bool, optional
        Flag filled network outages in schema 1 payloads. Default is ``True``.

    Returns
    -------
    ScaledTemporalSplit
        Standardized slices and the scaler that maps them back to the stored
        units (physical for schema 2, cached z-scores for schema 1).

    Raises
    ------
    ValueError
        If the fractions do not sum to ``1``, the series is too short, or a part has no
        measured reading.
    """
    sequence = sequence_from_cache(
        payload,
        name=name,
        dtype=dtype,
        normalize="none",
        detect_outages=detect_outages,
    )
    return scaled_temporal_split(
        sequence,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "DEFAULT_TRAIN_RATIO",
    "NormalizeMode",
    "STANDARDIZED_UNITS",
    "TeachingCacheWarning",
    "cache_units",
    "is_standardized_cache",
    "raw_cache_fields",
    "resolve_observation_mask",
    "sequence_from_cache",
    "split_from_cache",
    "warn_standardized_cache",
]
