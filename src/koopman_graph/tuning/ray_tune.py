"""Run a Ray Tune search (``ray`` extra)."""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

_RAY_INSTALL_HINT = 'pip install "koopman-graph[ray]"'


def _prefer_driver_interpreter_for_uv_run() -> None:
    """Disable Ray's ``uv run`` worker rewrite when unset.

    Must run before ``import ray`` so Ray reads the flag at import time.

    Notes
    -----
    Sets ``RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`` via ``setdefault`` so existing
    user overrides are preserved.
    """
    os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")


def _import_ray_tune() -> tuple[Any, Any, Any]:
    """Import ``ray``, ``ray.tune``, and its ``RunConfig`` lazily.

    Returns
    -------
    ray_module, tune_module, RunConfig
        Imported symbols.

    Raises
    ------
    ImportError
        If Ray / Ray Tune is not installed (``[ray]`` extra missing).
    """
    _prefer_driver_interpreter_for_uv_run()
    try:
        ray_module = importlib.import_module("ray")
        tune_module = importlib.import_module("ray.tune")
        # Older versions of Ray have the class only in ``ray.train``.
        run_config_cls = getattr(tune_module, "RunConfig", None)
        if run_config_cls is None:
            run_config_cls = importlib.import_module("ray.train").RunConfig
    except ImportError as exc:
        msg = (
            "Ray Tune is required for koopman_graph.tuning.run_ray_tune; "
            f"install with: {_RAY_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc
    return ray_module, tune_module, run_config_cls


def run_ray_tune(
    trainable: Callable[..., Any] | type,
    param_space: Mapping[str, Any],
    *,
    num_samples: int = 1,
    metric: str = "val_loss",
    mode: str = "min",
    storage_path: str | Path | None = None,
    run_name: str | None = None,
    ray_init_kwargs: Mapping[str, Any] | None = None,
    **tuner_kwargs: Any,
) -> Any:
    """Run a Ray Tune search over your training function.

    Builds a :class:`ray.tune.Tuner` and calls its ``fit``. The search space is yours to
    define. Needs the ``ray`` extra.

    Parameters
    ----------
    trainable : callable or class
        Ray Tune trainable (function or Trainable subclass).
    param_space : mapping
        Search space / fixed config owned by the caller.
    num_samples : int, optional
        Number of samples for :class:`~ray.tune.TuneConfig` (default 1).
    metric : str, optional
        Metric name reported by the trainable (default ``"val_loss"``, the key
        that :func:`~koopman_graph.tuning.fit_history_metrics` emits when
        ``fit`` received a ``validation_sequence``). Selecting trials on the
        training loss rewards overfitting; pass ``metric="loss"`` only when no
        validation data exists.
    mode : str, optional
        Optimization mode ``\"min\"`` or ``\"max\"`` (default ``\"min\"``).
    storage_path : str, Path, or None, optional
        When set, builds a :class:`~ray.train.RunConfig` with this storage
        directory.
    run_name : str or None, optional
        Optional Tune run name when ``storage_path`` is set (default
        ``koopman_graph_tune``).
    ray_init_kwargs : mapping or None, optional
        Forwarded to ``ray.init`` when Ray is not already initialized.
    **tuner_kwargs
        More arguments for :class:`ray.tune.Tuner`. A ``tune_config`` given here
        replaces the one built from ``num_samples``, ``metric``, and ``mode``. A
        ``run_config`` replaces the one built from ``storage_path`` and ``run_name``.

    Returns
    -------
    ray.tune.ResultGrid
        Results of all trials.

    Raises
    ------
    ImportError
        If Ray Tune is not installed.
    ValueError
        If ``num_samples < 1``.

    Notes
    -----
    ``examples/scripts/ray_tune_koopman_example.py`` is a complete example.
    """
    if num_samples < 1:
        msg = f"num_samples must be >= 1, got {num_samples}"
        raise ValueError(msg)

    ray_module, tune_module, run_config_cls = _import_ray_tune()

    if not ray_module.is_initialized():
        init_kwargs = dict(ray_init_kwargs or {})
        ray_module.init(**init_kwargs)

    tune_config = tuner_kwargs.pop("tune_config", None)
    if tune_config is None:
        tune_config = tune_module.TuneConfig(
            num_samples=num_samples,
            metric=metric,
            mode=mode,
        )

    run_config = tuner_kwargs.pop("run_config", None)
    if run_config is None and storage_path is not None:
        run_config = run_config_cls(
            name=run_name or "koopman_graph_tune",
            storage_path=(
                str(storage_path)
                if "://" in str(storage_path)
                else str(Path(storage_path).resolve())
            ),
        )

    tuner = tune_module.Tuner(
        trainable,
        param_space=dict(param_space),
        tune_config=tune_config,
        run_config=run_config,
        **tuner_kwargs,
    )
    return tuner.fit()
