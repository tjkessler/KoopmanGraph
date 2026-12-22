"""Settings for fitting the operator by least squares during ``fit``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

IdentificationSolver = Literal[
    "ridge",
    "tls",
    "constrained_ls",
    "varpro",
    "alternating",
]

IDENTIFICATION_SOLVERS: frozenset[str] = frozenset(
    {"ridge", "tls", "constrained_ls", "varpro", "alternating"}
)

__all__ = [
    "IDENTIFICATION_SOLVERS",
    "IdentificationConfig",
    "IdentificationSolver",
]


@dataclass(frozen=True)
class IdentificationConfig:
    """Settings of the closed-form operator fit.

    Pass it as ``fit(..., identification=...)``. The operator is then solved by least
    squares before every epoch and once more at the end, and gradient descent trains
    only the encoder and decoder.

    Attributes
    ----------
    solver : {"ridge", "tls", "constrained_ls", "varpro", "alternating"}
        Method for solving for ``K``.

        * ``"ridge"`` (default) and ``"alternating"``: least squares with ridge penalty.
          The two names give the same result.
        * ``"tls"``: total least squares, which corrects for noise in both snapshots of
          a pair.
        * ``"constrained_ls"``: ridge least squares with a spectral radius of at most 1.
          It searches only operators that are contractions in the eigenvectors of the
          unconstrained fit, so a stable operator with a smaller error can exist.
        * ``"varpro"``: accepted here, but solving raises :class:`NotImplementedError`.
          Use :class:`~koopman_graph.baselines.OptDMDBaseline` for variable projection.

        Graph operators support ``"ridge"`` and ``"alternating"``.
    ridge : float
        Ridge weight, finite and non-negative. Default is ``1e-4``. Not used by
        ``"tls"``. For per-node operators it is added to the Gram matrix of the latent
        states, so its effect shrinks as samples are added. For graph operators the
        regressors are scaled to unit mean square first, so it does not depend on units
        or on the number of samples.
    gate_resdmd : bool
        Compute the largest ResDMD residual of the fitted operator and store it in the
        ``spectral`` block of the report. It does not stop the fit. Applies to per-node
        operators. Default is ``False``. To stop on a poor residual use
        :class:`~koopman_graph.training.ResDMDFitCallback` with ``mode="gate"``.

    Examples
    --------
    Solve for the operator by least squares while gradient descent trains the rest:

    >>> import torch
    >>> from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
    >>> from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
    >>> from koopman_graph.identification import IdentificationConfig
    >>> sequence = SyntheticDynamicGraphBenchmark.generate(
    ...     num_nodes=6, num_timesteps=20, in_channels=2, seed=0
    ... )
    >>> _ = torch.manual_seed(0)
    >>> model = GraphKoopmanModel(
    ...     GNNEncoder(2, 16, 4), GNNDecoder(4, 16, 2), latent_dim=4, time_step=0.1
    ... )
    >>> history = model.fit(
    ...     sequence, epochs=3, identification=IdentificationConfig(solver="ridge")
    ... )
    >>> model.identification_report is not None
    True
    """

    solver: IdentificationSolver = "ridge"
    ridge: float = 1e-4
    gate_resdmd: bool = False

    def __post_init__(self) -> None:
        """Check solver name, ridge weight, and options.

        Raises
        ------
        ValueError
            If ``solver`` is unknown, ``ridge`` is negative or not finite, or
            ``gate_resdmd`` is not a ``bool``.
        """
        if self.solver not in IDENTIFICATION_SOLVERS:
            allowed = ", ".join(sorted(IDENTIFICATION_SOLVERS))
            msg = f"solver must be one of {{{allowed}}}; got {self.solver!r}"
            raise ValueError(msg)
        if not math.isfinite(self.ridge) or self.ridge < 0.0:
            msg = f"ridge must be a finite non-negative float, got {self.ridge!r}"
            raise ValueError(msg)
        if type(self.gate_resdmd) is not bool:
            msg = f"gate_resdmd must be a bool, got {type(self.gate_resdmd).__name__}"
            raise ValueError(msg)
