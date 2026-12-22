"""Model predictive control of a fitted Koopman model.

The controller works with the mean latent state over nodes and one input vector for the
whole graph. The decoder is linearized at the current state, including its value there.
An affine decoder is therefore represented exactly, and a nonlinear one near the current
state.

References
----------
Korda, M. and Mezić, I. (2018). Linear predictors for nonlinear dynamical
systems: Koopman operator meets model predictive control. *Automatica*, 93,
149–160. https://doi.org/10.1016/j.automatica.2018.03.046
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph._evaluation import evaluation_mode
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.mpc.qp import (
    assemble_condensed_mpc,
    solve_dense_qp,
    solve_softened_qp,
)
from koopman_graph.operators import GraphKoopmanOperator, KoopmanOperator
from koopman_graph.operators.continuous import ContinuousKoopmanOperator
from koopman_graph.operators.continuous_graph import ContinuousGraphKoopmanOperator
from koopman_graph.operators.hypergraph import HypergraphKoopmanOperator
from koopman_graph.uq.common import snapshot_with_features

if TYPE_CHECKING:
    from koopman_graph.uq import ConformalKoopmanUQ

InfeasibleAction = Literal["raise", "soften"]

#: Weight on the squared output violation in the bilinear line search, relative
#: to the largest output cost.
_VIOLATION_WEIGHT = 1e4


def _validate_mpc_model(model: GraphKoopmanModel) -> KoopmanOperator:
    """Check that a model can be controlled and return its operator.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model.

    Returns
    -------
    KoopmanOperator
        Operator of the model.

    Raises
    ------
    TypeError
        If the operator is not a per-node operator.
    ValueError
        If the model is continuous, couples nodes, has no control input, or has
        ``n_delays > 1``.
    """
    koopman = model.koopman
    if getattr(model, "n_delays", 1) > 1:
        msg = "KoopmanMPC does not support models with n_delays > 1"
        raise ValueError(msg)
    if getattr(model, "dynamics_mode", "discrete") != "discrete":
        msg = (
            "KoopmanMPC requires dynamics_mode='discrete' "
            f"(got {getattr(model, 'dynamics_mode', None)!r})"
        )
        raise ValueError(msg)
    if isinstance(koopman, ContinuousKoopmanOperator | ContinuousGraphKoopmanOperator):
        msg = (
            "KoopmanMPC requires dynamics_mode='discrete'; "
            "continuous operators are not supported"
        )
        raise ValueError(msg)
    if isinstance(koopman, GraphKoopmanOperator | HypergraphKoopmanOperator):
        msg = (
            "KoopmanMPC does not support operators that couple nodes; "
            "use koopman='pernode'"
        )
        raise ValueError(msg)
    if not isinstance(koopman, KoopmanOperator):
        msg = (
            "KoopmanMPC requires a discrete KoopmanOperator, "
            f"got {type(koopman).__name__}"
        )
        raise TypeError(msg)
    if koopman.control_dim <= 0:
        msg = "KoopmanMPC requires control_dim > 0"
        raise ValueError(msg)
    if koopman.control_mode not in {"additive", "bilinear"}:
        msg = (
            "KoopmanMPC supports control_mode='additive' or 'bilinear'; "
            f"got {koopman.control_mode!r}"
        )
        raise ValueError(msg)
    if koopman.B is None:
        msg = "KoopmanMPC requires a control matrix B"
        raise ValueError(msg)
    return koopman


def _mean_latent(z: Tensor) -> Tensor:
    """Average latent states over nodes.

    Parameters
    ----------
    z : Tensor
        Latent states with shape ``(N, d)``.

    Returns
    -------
    Tensor
        Mean with shape ``(d,)``.

    Raises
    ------
    ValueError
        If ``z`` is not two-dimensional.
    """
    if z.ndim != 2:
        msg = f"latent must have shape (num_nodes, latent_dim), got {tuple(z.shape)}"
        raise ValueError(msg)
    return z.mean(dim=0)


def _linearize_output(
    model: GraphKoopmanModel,
    z: Tensor,
    *,
    edge_index: Tensor,
    edge_weight: Tensor | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Linearize the node-averaged decoder output as ``y = C x + d``.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model whose decoder is linearized.
    z : Tensor
        Current latents with shape ``(N, d)``.
    edge_index : Tensor
        Edges for the decoder.
    edge_weight : Tensor or None
        Edge weights for ``edge_index``.

    Returns
    -------
    tuple of ndarray
        ``C`` with shape ``(F, d)``, the response to a shift applied to all nodes, and
        ``d`` with shape ``(F,)``, chosen so that the result is exact at the current
        state.
    """
    latent_dim = int(z.shape[1])

    def _mean_output(shift: Tensor) -> Tensor:
        """Decode the shifted latent state and average over nodes.

        Parameters
        ----------
        shift : Tensor
            Shift with shape ``(d,)`` added to every node.

        Returns
        -------
        Tensor
            Mean features with shape ``(F,)``.
        """
        return model.decoder(z + shift, edge_index, edge_weight).mean(dim=0)

    shift = torch.zeros(latent_dim, dtype=z.dtype, device=z.device)
    shift.requires_grad_(True)
    with torch.enable_grad():
        output = _mean_output(shift)
    if output.requires_grad:
        rows = [
            torch.autograd.grad(entry, shift, retain_graph=True)[0] for entry in output
        ]
        c_mat = torch.stack(rows, dim=0)
    else:
        # The decoder does not support automatic differentiation: use central
        # differences, with a step that balances truncation and rounding.
        eps = torch.finfo(z.dtype).eps ** (1.0 / 3.0) * max(1.0, float(z.abs().max()))
        columns = []
        with torch.no_grad():
            for index in range(latent_dim):
                delta = torch.zeros(latent_dim, dtype=z.dtype, device=z.device)
                delta[index] = eps
                difference = _mean_output(delta) - _mean_output(-delta)
                columns.append(difference / (2.0 * eps))
        c_mat = torch.stack(columns, dim=1)
    c_np = _as_numpy(c_mat)
    offset = _as_numpy(output) - c_np @ _as_numpy(_mean_latent(z))
    return c_np, offset


def _as_numpy(value: Tensor | NDArray[np.floating]) -> NDArray[np.float64]:
    """Convert a tensor or array to ``float64`` NumPy.

    Parameters
    ----------
    value : Tensor or ndarray
        Values to convert.

    Returns
    -------
    ndarray
        Array in ``float64``.
    """
    if isinstance(value, Tensor):
        return value.detach().cpu().numpy().astype(np.float64)
    return np.asarray(value, dtype=np.float64)


ReferenceLike = Tensor | NDArray[np.floating] | Sequence[Tensor | NDArray[np.floating]]


def _resolve_reference(
    reference: ReferenceLike,
    *,
    horizon: int,
    out_dim: int,
) -> NDArray[np.float64]:
    """Expand a reference to one target per stage.

    Parameters
    ----------
    reference : Tensor, ndarray, or sequence
        Constant target ``(F,)`` or one target per stage ``(H + 1, F)``.
    horizon : int
        Horizon ``H``.
    out_dim : int
        Number of output features ``F``.

    Returns
    -------
    ndarray
        Targets with shape ``(H + 1, F)``.

    Raises
    ------
    ValueError
        If the reference does not fit this shape.
    """
    if isinstance(reference, Sequence) and not isinstance(
        reference, Tensor | np.ndarray
    ):
        rows = [np.asarray(item, dtype=np.float64).reshape(-1) for item in reference]
        refs = np.stack(rows, axis=0)
    else:
        refs = np.asarray(reference, dtype=np.float64)
        if refs.ndim == 1:
            shape = (horizon + 1, refs.shape[0])
            refs = np.broadcast_to(refs.reshape(1, -1), shape).copy()
        elif refs.ndim == 2 and refs.shape[0] == 1:
            refs = np.broadcast_to(refs, (horizon + 1, refs.shape[1])).copy()
    if refs.shape != (horizon + 1, out_dim):
        msg = (
            f"reference must broadcast to shape {(horizon + 1, out_dim)}, "
            f"got {refs.shape}"
        )
        raise ValueError(msg)
    return refs


def _validate_constraint_tightening(
    tightening: object | None,
    *,
    model: GraphKoopmanModel,
    horizon: int,
    y_min: NDArray[np.float64] | None,
    y_max: NDArray[np.float64] | None,
) -> ConformalKoopmanUQ | None:
    """Check that prediction intervals can be used to tighten output limits.

    Parameters
    ----------
    tightening : ConformalKoopmanUQ or None
        Calibrated intervals, or ``None`` for no margin.
    model : GraphKoopmanModel
        Model of the controller.
    horizon : int
        Horizon ``H``.
    y_min : ndarray or None
        Lower output limits.
    y_max : ndarray or None
        Upper output limits.

    Returns
    -------
    ConformalKoopmanUQ or None
        The same object.

    Raises
    ------
    RuntimeError
        If the intervals are not calibrated.
    TypeError
        If ``tightening`` is of another type.
    ValueError
        If it belongs to another model, covers fewer steps than the horizon, or there
        are no output limits.
    """
    if tightening is None:
        return None
    # Imported here so that loading mpc does not load uq.
    from koopman_graph.uq import ConformalKoopmanUQ

    if not isinstance(tightening, ConformalKoopmanUQ):
        msg = (
            "constraint_tightening must be a ConformalKoopmanUQ instance, "
            f"got {type(tightening).__name__}"
        )
        raise TypeError(msg)
    if not tightening.is_calibrated:
        msg = "ConformalKoopmanUQ is not calibrated; call calibrate() first"
        raise RuntimeError(msg)
    if tightening.model is not model:
        msg = (
            "constraint_tightening.model must be the same GraphKoopmanModel "
            "instance passed to KoopmanMPC"
        )
        raise ValueError(msg)
    if tightening.calibrated_steps < horizon:
        msg = (
            f"constraint_tightening calibrated_steps="
            f"{tightening.calibrated_steps} is shorter than MPC horizon="
            f"{horizon}"
        )
        raise ValueError(msg)
    if y_min is None and y_max is None:
        msg = (
            "constraint_tightening requires y_min and/or y_max "
            "(output constraints to shrink)"
        )
        raise ValueError(msg)
    return tightening


def _conformal_stage_margins(
    tightening: ConformalKoopmanUQ,
    *,
    horizon: int,
) -> NDArray[np.float64]:
    """Return the output margin of each stage from calibrated intervals.

    Parameters
    ----------
    tightening : ConformalKoopmanUQ
        Calibrated intervals.
    horizon : int
        Horizon ``H``.

    Returns
    -------
    ndarray
        Margins with shape ``(H + 1,)``. Stage 0 is the current state and has margin 0.
        Stage ``h`` has the half-width for ``h`` steps ahead.

    Raises
    ------
    ValueError
        If a half-width is infinite.

    Notes
    -----
    With ``score="node_wise"`` the largest half-width over nodes is used. It bounds the
    error of the node average whenever every node is within its own interval. The
    calibration does not say how often that happens for all nodes at once.
    """
    quantiles = tightening.quantiles.detach().cpu().numpy().astype(np.float64)
    if quantiles.ndim == 2:
        quantiles = quantiles.max(axis=1)
    margins = np.zeros(horizon + 1, dtype=np.float64)
    margins[1:] = quantiles[:horizon]
    if not np.all(np.isfinite(margins)):
        msg = (
            "conformal half-widths are infinite within the MPC horizon, so no "
            "output box remains; calibrate with more sequences or a larger alpha"
        )
        raise ValueError(msg)
    return margins


class KoopmanMPC:
    """Track a reference with a fitted Koopman model and limits on inputs and outputs.

    The controller minimizes the sum of ``(y - r)ᵀ Q (y - r) + uᵀ R u`` over the next
    ``horizon`` steps, where ``y`` is the average output over nodes. With additive
    control each plan is one quadratic program. With bilinear control it is a sequence
    of them, each linearized along the previous plan with a line search on the true
    cost, which finds a local optimum.

    The limits hold for the model and the node average. Real outputs can exceed them by
    the model error, and individual nodes can lie outside. Use ``constraint_tightening``
    to leave a margin.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model with a per-node operator in discrete time and ``control_dim > 0``.
    horizon : int
        Number of steps to plan, ``H ≥ 1``.
    Q, R : Tensor or ndarray
        Output and input cost matrices, symmetric positive semidefinite, with shapes
        ``(F, F)`` and ``(control_dim, control_dim)``.
    Qf : Tensor or ndarray or None, optional
        Output cost at the last step. ``None`` (default) uses ``Q``.
    u_min, u_max : Tensor or ndarray or None, optional
        Limits of each input, with shape ``(control_dim,)``.
    y_min, y_max : Tensor or ndarray or None, optional
        Limits of the node-averaged output with shape ``(F,)``, applied at steps ``1 …
        H``. The current output is not constrained, because no input can change it.
    constraint_tightening : ConformalKoopmanUQ or None, optional
        Intervals calibrated on the same model. Their half-widths shrink the output
        limits at each step. Coverage assumes that the calibration sequences are
        exchangeable with the controlled runs (see
        :class:`~koopman_graph.uq.ConformalKoopmanUQ`).
    bilinear_qp_iters : int, optional
        Largest number of linearizations for bilinear control. Iteration stops early
        when the cost stops improving. Default is ``10``. Ignored for additive control.
    on_infeasible : {"raise", "soften"}, optional
        What :meth:`solve` does when no input keeps the predicted outputs within their
        limits. ``"raise"`` (default) raises ``RuntimeError``. ``"soften"`` returns an
        input with approximately the smallest squared violation. Input limits always
        hold.

    Examples
    --------
    Plan one input that moves the average of the nodes toward a target:

    >>> import torch
    >>> from torch_geometric.data import Data
    >>> from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
    >>> from koopman_graph.mpc import KoopmanMPC
    >>> _ = torch.manual_seed(0)
    >>> model = GraphKoopmanModel(
    ...     GNNEncoder(1, 8, 4),
    ...     GNNDecoder(4, 8, 1),
    ...     latent_dim=4,
    ...     time_step=0.1,
    ...     control_dim=1,
    ... )
    >>> controller = KoopmanMPC(
    ...     model,
    ...     horizon=5,
    ...     Q=torch.eye(1),
    ...     R=0.1 * torch.eye(1),
    ...     u_min=-torch.ones(1),
    ...     u_max=torch.ones(1),
    ... )
    >>> graph = Data(
    ...     x=torch.zeros(3, 1),
    ...     edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
    ... )
    >>> inputs = controller.solve(graph, reference=torch.ones(1))
    >>> bool((inputs.abs() <= 1.0 + 1e-4).all())
    True
    """

    def __init__(
        self,
        model: GraphKoopmanModel,
        horizon: int,
        Q: Tensor | NDArray[np.floating],
        R: Tensor | NDArray[np.floating],
        *,
        Qf: Tensor | NDArray[np.floating] | None = None,
        u_min: Tensor | NDArray[np.floating] | None = None,
        u_max: Tensor | NDArray[np.floating] | None = None,
        y_min: Tensor | NDArray[np.floating] | None = None,
        y_max: Tensor | NDArray[np.floating] | None = None,
        constraint_tightening: ConformalKoopmanUQ | None = None,
        bilinear_qp_iters: int = 10,
        on_infeasible: InfeasibleAction = "raise",
    ) -> None:
        """Check the model, costs, and limits.

        Parameters
        ----------
        model, horizon, Q, R, Qf, u_min, u_max, y_min, y_max
            See the class description.
        constraint_tightening, bilinear_qp_iters, on_infeasible
            See the class description.

        Raises
        ------
        ValueError
            If ``horizon`` or ``bilinear_qp_iters`` is below 1, or ``on_infeasible`` is
            unknown. The shapes of the costs and limits are checked in :meth:`solve`.
        """
        if horizon < 1:
            msg = f"horizon must be >= 1, got {horizon}"
            raise ValueError(msg)

        self.model = model
        self.horizon = int(horizon)
        self._operator = _validate_mpc_model(model)
        self.Q = _as_numpy(Q)
        self.R = _as_numpy(R)
        self.Qf = self.Q.copy() if Qf is None else _as_numpy(Qf)
        self.u_min = None if u_min is None else _as_numpy(u_min).reshape(-1)
        self.u_max = None if u_max is None else _as_numpy(u_max).reshape(-1)
        self.y_min = None if y_min is None else _as_numpy(y_min).reshape(-1)
        self.y_max = None if y_max is None else _as_numpy(y_max).reshape(-1)
        self._tightening = _validate_constraint_tightening(
            constraint_tightening,
            model=model,
            horizon=self.horizon,
            y_min=self.y_min,
            y_max=self.y_max,
        )
        if bilinear_qp_iters < 1:
            msg = f"bilinear_qp_iters must be >= 1, got {bilinear_qp_iters}"
            raise ValueError(msg)
        self.bilinear_qp_iters = int(bilinear_qp_iters)
        if on_infeasible not in {"raise", "soften"}:
            msg = f"on_infeasible must be 'raise' or 'soften', got {on_infeasible!r}"
            raise ValueError(msg)
        self.on_infeasible: InfeasibleAction = on_infeasible

    def _plant_matrices(
        self,
        linearization: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the plant matrices for column vectors.

        Parameters
        ----------
        linearization : ndarray or None, optional
            Input at which bilinear terms are added to ``A``.

        Returns
        -------
        tuple of ndarray
            ``(A, B_u)`` with ``x⁺ = A x + B_u u``.
        """
        # Row vectors: z+ = z @ K.T + u @ B. Column vectors: x+ = K x + B.T u.
        k = self._operator.K.detach().cpu().numpy().astype(np.float64)
        b_row = self._operator.B.detach().cpu().numpy().astype(np.float64)
        if self._operator.control_mode == "bilinear" and linearization is not None:
            coupling = (
                self._operator.bilinear_matrices()
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            k = k + np.einsum("c,cij->ij", linearization, coupling)
        return k, b_row.T

    def solve(
        self,
        current_graph: Data,
        reference: ReferenceLike,
    ) -> Tensor:
        """Plan from the current state and return the first input.

        Parameters
        ----------
        current_graph : Data
            Current snapshot with features and edges.
        reference : Tensor or sequence
            Target output with shape ``(F,)``, or one target per stage with shape ``(H +
            1, F)``, starting at the current time.

        Returns
        -------
        Tensor
            Input with shape ``(control_dim,)``.

        Raises
        ------
        ImportError
            If OSQP is not installed.
        RuntimeError
            If no plan satisfies the limits and ``on_infeasible="raise"``.
        ValueError
            If a cost, a limit, or ``reference`` has the wrong shape, or a cost is not
            symmetric positive semidefinite.
        """
        stage_margins = None
        if self._tightening is not None:
            stage_margins = _conformal_stage_margins(
                self._tightening, horizon=self.horizon
            )
        try:
            plan = self._solve_plan(
                current_graph, reference, stage_margins=stage_margins
            )
        except RuntimeError:
            if self.on_infeasible == "raise":
                raise
            plan = self._solve_plan(
                current_graph, reference, stage_margins=stage_margins, soften=True
            )
        return torch.tensor(plan[0], dtype=torch.float32)

    def _solve_plan(
        self,
        current_graph: Data,
        reference: ReferenceLike,
        *,
        stage_margins: NDArray[np.float64] | None,
        soften: bool = False,
    ) -> NDArray[np.float64]:
        """Optimize the inputs over the horizon.

        Parameters
        ----------
        current_graph : Data
            Current snapshot.
        reference : Tensor or sequence
            Target output, constant or per stage.
        stage_margins : ndarray or None
            Margins of the output limits with shape ``(H + 1,)``.
        soften : bool, optional
            Penalize output violations instead of forbidding them. Default is ``False``.

        Returns
        -------
        ndarray
            Inputs with shape ``(H, control_dim)``, within their limits.
        """
        with evaluation_mode(self.model):
            with torch.no_grad():
                z = self.model.encode(current_graph)
                edges, weights = self.model.resolve_pairwise_topology(current_graph)
            c_mat, offset = _linearize_output(
                self.model, z, edge_index=edges, edge_weight=weights
            )
        problem: dict[str, Any] = {
            "c_mat": c_mat,
            "x0": _as_numpy(_mean_latent(z)),
            "references": _resolve_reference(
                reference, horizon=self.horizon, out_dim=c_mat.shape[0]
            ),
            "q_cost": self.Q,
            "r_cost": self.R,
            "qf_cost": self.Qf,
            "u_min": self.u_min,
            "u_max": self.u_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "stage_margins": stage_margins,
            "output_offset": offset,
        }
        if self._operator.control_mode == "bilinear":
            plan = self._solve_bilinear(problem, soften=soften)
        else:
            a_mat, b_mat = self._plant_matrices()
            plan = self._solve_qp(
                {**problem, "a_mat": a_mat, "b_mat": b_mat}, soften=soften
            )
        return self._clip_inputs(plan)

    def _clip_inputs(self, plan: NDArray[np.float64]) -> NDArray[np.float64]:
        """Move inputs that exceed their limits by solver tolerance back onto them.

        Parameters
        ----------
        plan : ndarray
            Inputs with last axis ``control_dim``.

        Returns
        -------
        ndarray
            Clipped inputs.
        """
        if self.u_min is not None:
            plan = np.maximum(plan, self.u_min)
        if self.u_max is not None:
            plan = np.minimum(plan, self.u_max)
        return plan

    def _solve_qp(
        self,
        problem: dict[str, Any],
        *,
        soften: bool,
    ) -> NDArray[np.float64]:
        """Set up and solve one quadratic program.

        Parameters
        ----------
        problem : dict
            Keyword arguments of ``assemble_condensed_mpc``.
        soften : bool
            Penalize output violations instead of forbidding them.

        Returns
        -------
        ndarray
            Inputs with shape ``(H, control_dim)``.
        """
        data = assemble_condensed_mpc(**problem)
        control_dim = self._operator.control_dim
        if not soften:
            return solve_dense_qp(*data).reshape(self.horizon, control_dim)
        bounded = self.u_min is not None or self.u_max is not None
        n_hard = self.horizon * control_dim if bounded else 0
        return solve_softened_qp(*data, n_hard=n_hard).reshape(
            self.horizon, control_dim
        )

    def _solve_bilinear(
        self,
        problem: dict[str, Any],
        *,
        soften: bool,
    ) -> NDArray[np.float64]:
        """Plan for the bilinear model ``x⁺ = (K + Σ_c u_c N_c) x + Bᵀ u``.

        Solves a sequence of quadratic programs. Along a trajectory ``(x̄_h, ū_h)`` the
        first-order expansion is ``A_h = K + Σ_c ū_c N_c``, ``B_h = Bᵀ + [N_c x̄_h]_c``,
        and ``w_h = -Σ_c ū_c N_c x̄_h``.

        Parameters
        ----------
        problem : dict
            Data of the quadratic program without the plant matrices.
        soften : bool
            Penalize output violations instead of forbidding them.

        Returns
        -------
        ndarray
            Best inputs found, with shape ``(H, control_dim)``.

        Raises
        ------
        RuntimeError
            If the first quadratic program has no solution.
        """
        _, b_mat = self._plant_matrices()
        coupling = _as_numpy(self._operator.bilinear_matrices())
        x0 = problem["x0"]
        shape = (self.horizon, self._operator.control_dim)
        plan = self._clip_inputs(np.zeros(shape, dtype=np.float64))
        merit = self._bilinear_merit(plan, problem)
        for iteration in range(self.bilinear_qp_iters):
            a_stages = []
            b_stages = []
            offsets = []
            state = x0
            for control in plan:
                a_h, _ = self._plant_matrices(linearization=control)
                sensitivity = np.einsum("cij,j->ic", coupling, state)
                a_stages.append(a_h)
                b_stages.append(b_mat + sensitivity)
                offsets.append(-sensitivity @ control)
                state = a_h @ state + b_mat @ control
            linearized = {
                **problem,
                "a_mat": np.stack(a_stages),
                "b_mat": np.stack(b_stages),
                "state_offsets": np.stack(offsets),
            }
            try:
                proposal = self._clip_inputs(self._solve_qp(linearized, soften=soften))
            except RuntimeError:
                if iteration == 0:
                    raise
                break
            step = 1.0
            improved = False
            while step > 1e-3:
                trial = plan + step * (proposal - plan)
                trial_merit = self._bilinear_merit(trial, problem)
                if trial_merit < merit:
                    improved = merit - trial_merit > 1e-9 * max(1.0, abs(merit))
                    plan, merit = trial, trial_merit
                    break
                step *= 0.5
            if not improved:
                break
        return plan

    def _bilinear_merit(
        self,
        plan: NDArray[np.float64],
        problem: dict[str, Any],
    ) -> float:
        """Evaluate the true bilinear cost with a penalty for output violations.

        Parameters
        ----------
        plan : ndarray
            Inputs with shape ``(H, control_dim)``.
        problem : dict
            Data of the quadratic program without the plant matrices.

        Returns
        -------
        float
            Cost with penalty. Smaller is better.
        """
        _, b_mat = self._plant_matrices()
        c_mat, offset = problem["c_mat"], problem["output_offset"]
        references = problem["references"]
        margins = problem["stage_margins"]
        penalty = _VIOLATION_WEIGHT * max(float(np.abs(np.diag(self.Q)).max()), 1e-8)
        state = problem["x0"]
        total = 0.0
        for h in range(self.horizon + 1):
            output = c_mat @ state + offset
            error = output - references[h]
            weight = self.Qf if h == self.horizon else self.Q
            total += float(error @ weight @ error)
            if h > 0:
                margin = 0.0 if margins is None else float(margins[h])
                if self.y_min is not None:
                    below = np.maximum(self.y_min + margin - output, 0.0)
                    total += penalty * float(below @ below)
                if self.y_max is not None:
                    above = np.maximum(output - self.y_max + margin, 0.0)
                    total += penalty * float(above @ above)
            if h < self.horizon:
                control = plan[h]
                total += float(control @ self.R @ control)
                a_h, _ = self._plant_matrices(linearization=control)
                state = a_h @ state + b_mat @ control
        return total

    def rollout(
        self,
        initial_graph: Data,
        reference: ReferenceLike,
        steps: int,
    ) -> list[Data]:
        """Simulate the controller with the fitted model as the plant.

        The model has no error in this simulation, so real performance can be worse. To
        test on another plant, call :meth:`solve` in your own loop or use
        :meth:`~koopman_graph.mpc.TubeKoopmanMPC.evaluate`.

        Parameters
        ----------
        initial_graph : Data
            Starting snapshot.
        reference : Tensor or sequence
            Target output as for :meth:`solve`. Targets per stage are the same at every
            step of the simulation, counted from that step.
        steps : int
            Number of steps to simulate.

        Returns
        -------
        list of Data
            One snapshot after each input.

        Raises
        ------
        ValueError
            If ``steps`` is below 1.
        """
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        current = initial_graph
        outputs: list[Data] = []
        for _ in range(steps):
            action = self.solve(current, reference)
            with evaluation_mode(self.model), torch.no_grad():
                z = self.model.encode(current)
                edges, weights = self.model.resolve_pairwise_topology(current)
                z_next = self.model.koopman.advance(
                    z, control=action, edge_index=edges, edge_weight=weights
                )
                decoded = self.model.decoder(z_next, edges, weights)
            current = snapshot_with_features(current, decoded)
            outputs.append(current)
        return outputs
