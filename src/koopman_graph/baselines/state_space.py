"""The matrices of a fitted model on one graph, for use in other packages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch import Tensor

__all__ = ["StateSpace"]


@dataclass(frozen=True)
class StateSpace:
    """Linear state-space model of a whole network.

    .. math::

        s_{t+1} = A s_t + B u_t + c, \\qquad y_t = C s_t

    The state :math:`s` stacks the observables of node 0, then those of node 1, and so
    on. The output :math:`y` stacks the measured channels in the same way, and the
    input :math:`u` the inputs of each node, unless they are common to all nodes.

    Attributes
    ----------
    A : Tensor
        Step matrix with shape ``(n, n)``.
    B : Tensor
        Input matrix with shape ``(n, m)``. ``m`` is 0 for a model without inputs.
    C : Tensor
        Output matrix with shape ``(p, n)``.
    offset : Tensor
        Constant term ``c`` with shape ``(n,)``. Subtract the equilibrium from the
        state, or treat ``c`` as a known disturbance, before you use a method that
        expects none.
    time_step : float
        Time between steps.
    state_names : tuple of str
        One name per state, such as ``"node 3: speed"``.
    """

    A: Tensor
    B: Tensor
    C: Tensor
    offset: Tensor
    time_step: float
    state_names: tuple[str, ...]

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the arrays ``(A, B, C, D)``, with ``D = 0``.

        They fit ``control.ss(*matrices, time_step)`` of python-control and
        ``scipy.signal.StateSpace``. The offset is not part of them.

        Returns
        -------
        tuple of ndarray
            Arrays in double precision.
        """
        a, b, c = (matrix.detach().cpu().numpy() for matrix in (self.A, self.B, self.C))
        return a, b, c, np.zeros((c.shape[0], b.shape[1]))
