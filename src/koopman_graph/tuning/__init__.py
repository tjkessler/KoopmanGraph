"""Helpers for hyperparameter search with Ray Tune or Optuna.

You choose the search space and the objective.
:func:`~koopman_graph.tuning.fit_history_metrics` turns the result of ``fit`` into
scalars for a reporter. :func:`~koopman_graph.tuning.run_ray_tune` runs a search and
needs the ``ray`` extra, which is imported when it is called.
"""

from koopman_graph.tuning.metrics import fit_history_metrics
from koopman_graph.tuning.ray_tune import run_ray_tune
from koopman_graph.tuning.search_spaces import (
    example_lr_latent_dim_space,
    example_lr_loguniform_space,
)

__all__ = [
    "example_lr_latent_dim_space",
    "example_lr_loguniform_space",
    "fit_history_metrics",
    "run_ray_tune",
]
