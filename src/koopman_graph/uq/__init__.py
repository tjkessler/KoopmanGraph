"""Prediction intervals for Koopman forecasts, and scores to check them.

Start with :class:`~koopman_graph.uq.ConformalKoopmanUQ` when you have held-out
sequences. It measures the forecast errors of a fitted model on them and sets the width
of the intervals from those errors, whatever the model.

For the total of a network or a region, use
:class:`~koopman_graph.uq.JointForecastUQ`. It knows which errors nodes have in common,
from held-out sequences or from the fit of a
:class:`~koopman_graph.baselines.GraphDMDBaseline`.

The other methods model the source of the error.
:class:`~koopman_graph.uq.EnsembleGraphKoopmanModel` trains several models and uses
their spread. :class:`~koopman_graph.uq.BayesianKoopmanUQ` samples operators that fit
the training data about equally well. :class:`~koopman_graph.uq.LatentGaussianKoopmanUQ`
propagates noise levels that you supply. Their intervals are only as good as these
assumptions, so check them on held-out data with
:func:`~koopman_graph.uq.empirical_coverage` and a score such as
:func:`~koopman_graph.uq.gaussian_crps` or :func:`~koopman_graph.uq.energy_score`.
"""

from koopman_graph.uq.bayesian import (
    BayesianKoopmanUQ,
    LaplaceFactorSpec,
    LaplacePosterior,
)
from koopman_graph.uq.common import (
    PredictionInterval,
    hetero_snapshot_with_features,
    quantile_levels,
    snapshot_with_features,
)
from koopman_graph.uq.conformal import ConformalKoopmanUQ
from koopman_graph.uq.coverage import JointCoverageSpec, require_shipped_coverage
from koopman_graph.uq.ensemble import (
    EnsembleGraphKoopmanModel,
    IntervalForecastModel,
    empirical_coverage,
)
from koopman_graph.uq.joint import JointForecastUQ, SumForecast
from koopman_graph.uq.latent_gaussian import (
    LatentGaussianForecast,
    LatentGaussianKoopmanUQ,
    dense_nodewise_transition,
    propagate_gaussian_covariance,
)
from koopman_graph.uq.scores import energy_score, gaussian_crps, gaussian_nll

__all__ = [
    "BayesianKoopmanUQ",
    "ConformalKoopmanUQ",
    "EnsembleGraphKoopmanModel",
    "IntervalForecastModel",
    "JointCoverageSpec",
    "JointForecastUQ",
    "LaplaceFactorSpec",
    "LaplacePosterior",
    "LatentGaussianForecast",
    "LatentGaussianKoopmanUQ",
    "PredictionInterval",
    "SumForecast",
    "dense_nodewise_transition",
    "empirical_coverage",
    "energy_score",
    "gaussian_crps",
    "gaussian_nll",
    "hetero_snapshot_with_features",
    "propagate_gaussian_covariance",
    "quantile_levels",
    "require_shipped_coverage",
    "snapshot_with_features",
]
