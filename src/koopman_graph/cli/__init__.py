"""The ``koopman-graph`` command: train, predict, and check benchmarks from the shell.

Every command reads a configuration file. See :func:`~koopman_graph.cli.load_config` for
the accepted formats.
"""

from koopman_graph.cli.config import (
    ConfigError,
    load_config,
    load_train_config,
    validate_train_config,
)
from koopman_graph.cli.main import main

__all__ = [
    "ConfigError",
    "load_config",
    "load_train_config",
    "main",
    "validate_train_config",
]
