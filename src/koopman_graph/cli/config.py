"""Load and validate CLI train configs (JSON always; YAML via ``[cli]``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Top-level sections of a training config.
_TRAIN_TOP_LEVEL = frozenset({"model", "data", "fit", "checkpoint"})

# Accepted keys. Unknown keys are an error, so typing mistakes do not pass silently.
_MODEL_KEYS = frozenset(
    {
        "encoder",
        "decoder",
        "in_channels",
        "hidden_channels",
        "latent_dim",
        "num_layers",
        "time_step",
        "dynamics_mode",
        "koopman",
        "koopman_parameterization",
        "koopman_init_mode",
        "koopman_init_scale",
        "n_delays",
        "control_dim",
        "control_mode",
    }
)

_DATA_KINDS = frozenset({"synthetic_path", "cached_sequence"})

_DATA_KEYS = frozenset(
    {
        "kind",
        "num_nodes",
        "num_timesteps",
        "seed",
        "in_channels",
        "path",
        "feature_dim",
    }
)

_FIT_KEYS = frozenset(
    {
        "seed",
        "epochs",
        "lr",
        "device",
        "batch_size",
        "window_length",
        "max_grad_norm",
        "use_amp",
        "early_stopping_patience",
        "early_stopping_min_delta",
        "restore_best_weights",
    }
)

_CHECKPOINT_KEYS = frozenset({"path", "format"})


class ConfigError(ValueError):
    """Raised when a configuration file has an unknown key or an invalid value.

    Notes
    -----
    Raised by config loaders and train/predict handlers for actionable CLI
    failures (exit code 1 at the boundary).
    """


def _require_mapping(value: object, *, path: str) -> dict[str, Any]:
    """Return ``value`` as a ``dict`` or raise :class:`ConfigError`.

    Parameters
    ----------
    value : object
        Candidate mapping from a parsed config.
    path : str
        Dotted config path used in error messages (for example ``"model"``).

    Returns
    -------
    dict of str to Any
        The same mapping after key-type checks.

    Raises
    ------
    ConfigError
        If ``value`` is not a ``dict`` or contains non-string keys.
    """
    if not isinstance(value, dict):
        msg = f"{path} must be a mapping, got {type(value).__name__}"
        raise ConfigError(msg)
    # JSON object keys are str; reject non-str keys early.
    for key in value:
        if not isinstance(key, str):
            msg = f"{path} keys must be strings, got {type(key).__name__}"
            raise ConfigError(msg)
    return value


def _reject_unknown_keys(
    section: dict[str, Any],
    *,
    allowed: frozenset[str],
    path: str,
) -> None:
    """Raise if ``section`` contains keys outside ``allowed``.

    Parameters
    ----------
    section : dict
        Config subsection to check.
    allowed : frozenset of str
        Allowlisted keys for this subsection.
    path : str
        Dotted config path prefix for error messages.

    Raises
    ------
    ConfigError
        If any key is not in ``allowed``.
    """
    unknown = sorted(set(section) - allowed)
    if unknown:
        dotted = ", ".join(f"{path}.{key}" for key in unknown)
        msg = f"Unknown config key(s): {dotted}"
        raise ConfigError(msg)


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a JSON or YAML configuration file into a dictionary.

    Parameters
    ----------
    path : str or Path
        Config file path. Suffix ``.json`` uses the stdlib; ``.yaml`` /
        ``.yml`` require PyYAML (``pip install 'koopman-graph[cli]'``).

    Returns
    -------
    dict
        Parsed mapping (not yet schema-validated).

    Raises
    ------
    ConfigError
        If the file is missing, has an unsupported suffix, fails to parse,
        or does not contain a top-level mapping.
    ImportError
        If a YAML file is requested but PyYAML is not installed.
    """
    destination = Path(path)
    if not destination.is_file():
        msg = f"Config file not found: {destination}"
        raise ConfigError(msg)

    suffix = destination.suffix.lower()
    text = destination.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            msg = f"Invalid JSON in {destination}: {exc.msg}"
            raise ConfigError(msg) from exc
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            msg = (
                "YAML configs require PyYAML. Install with: "
                "pip install 'koopman-graph[cli]' (or: pip install 'pyyaml>=6')"
            )
            raise ImportError(msg) from exc
        try:
            payload = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            msg = f"Invalid YAML in {destination}: {exc}"
            raise ConfigError(msg) from exc
    else:
        msg = (
            f"Unsupported config suffix {suffix!r} for {destination}; "
            "use .json, .yaml, or .yml"
        )
        raise ConfigError(msg)

    return _require_mapping(payload, path="config")


def validate_data_config(data: Any) -> dict[str, Any]:
    """Check the ``data`` section of a configuration.

    Parameters
    ----------
    data : Any
        The section.

    Returns
    -------
    dict
        The same section.

    Raises
    ------
    ConfigError
        If it is not a mapping, has unknown keys, or lacks ``kind`` or ``path``.
    """
    data = _require_mapping(data, path="data")
    _reject_unknown_keys(data, allowed=_DATA_KEYS, path="data")
    kind = data.get("kind")
    if kind is None:
        raise ConfigError("Missing required key: data.kind")
    if kind not in _DATA_KINDS:
        allowed = ", ".join(sorted(_DATA_KINDS))
        msg = f"Unsupported data.kind {kind!r}; allowed: {allowed}"
        raise ConfigError(msg)
    if kind == "cached_sequence" and "path" not in data:
        raise ConfigError("data.kind='cached_sequence' requires data.path")
    return data


def validate_train_config(config: dict[str, Any]) -> dict[str, Any]:
    """Check a training config and return it.

    Parameters
    ----------
    config : dict
        Parsed config mapping.

    Returns
    -------
    dict
        The same mapping after validation (mutated only by type checks;
        callers may treat the return as the validated config).

    Raises
    ------
    ConfigError
        On unknown keys, missing required sections, or an invalid ``data.kind`` or
        ``checkpoint.format``.
    """
    _reject_unknown_keys(config, allowed=_TRAIN_TOP_LEVEL, path="config")

    if "model" not in config:
        raise ConfigError("Missing required section: model")
    if "data" not in config:
        raise ConfigError("Missing required section: data")

    model = _require_mapping(config["model"], path="model")
    _reject_unknown_keys(model, allowed=_MODEL_KEYS, path="model")

    validate_data_config(config["data"])

    if "fit" in config:
        fit = _require_mapping(config["fit"], path="fit")
        _reject_unknown_keys(fit, allowed=_FIT_KEYS, path="fit")

    if "checkpoint" in config:
        checkpoint = _require_mapping(config["checkpoint"], path="checkpoint")
        _reject_unknown_keys(checkpoint, allowed=_CHECKPOINT_KEYS, path="checkpoint")
        if "path" not in checkpoint:
            raise ConfigError("checkpoint section requires checkpoint.path")
        fmt = checkpoint.get("format", "safetensors_v1")
        if fmt not in ("safetensors_v1", "legacy_pt"):
            raise ConfigError(f"Unsupported checkpoint.format {fmt!r}")

    return config


def load_train_config(path: str | Path) -> dict[str, Any]:
    """Read a training configuration file and check it.

    Parameters
    ----------
    path : str or Path
        JSON or YAML config path.

    Returns
    -------
    dict
        Validated train config.

    Raises
    ------
    ConfigError
        If the file is missing or cannot be parsed, or the config has an unknown key, a
        missing section, or an unsupported ``data.kind`` or ``checkpoint.format``.
    ImportError
        If the file is YAML and PyYAML is not installed.
    """
    return validate_train_config(load_config(path))
