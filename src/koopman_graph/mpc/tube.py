"""Model predictive control with a margin for model error.

:class:`~koopman_graph.mpc.TubeKoopmanMPC` shrinks the output limits by the expected
prediction error at each step and then plans as :class:`~koopman_graph.mpc.KoopmanMPC`
does. The error comes from conformal intervals, from the spread of an ensemble, or from
numbers you supply. The idea follows tube-based control (Zhang, Pan, Scattolini, Yu, and
Xu, *Automatica* 137:110114, 2022, doi:10.1016/j.automatica.2021.110114,
``Zhang2022TubeMPC``), which adds a nonlinear feedback law to prove robustness. That
feedback law is not included here.

The smaller limits can make a plan impossible, and a possible plan at one step does not
ensure one at the next (no recursive feasibility). When that happens in a simulation,
the controller uses, in this order, a plan that violates the smaller limits as little as
possible, the previous plan shifted by one step, or a zero input within its limits. The
``feasibility_rate`` in the report says how often none of these was needed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph._evaluation import evaluation_mode
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.mpc.controller import (
    KoopmanMPC,
    ReferenceLike,
    _as_numpy,
    _conformal_stage_margins,
    _resolve_reference,
    _validate_constraint_tightening,
    _validate_mpc_model,
)
from koopman_graph.uq.common import PredictionInterval, snapshot_with_features
from koopman_graph.uq.coverage import JointCoverageSpec, require_shipped_coverage

PlantFn = Callable[[Data, Tensor], Data]

__all__ = [
    "TubeKoopmanMPC",
    "TubeMPCReport",
    "ensemble_residual_radii",
]


def ensemble_residual_radii(interval: PredictionInterval) -> Tensor:
    """Convert a prediction interval to one margin per step.

    Parameters
    ----------
    interval : PredictionInterval
        Interval from an ensemble or another method. The margin of a step is the largest
        value of ``(upper - lower) / 2`` over nodes and features.

    Returns
    -------
    Tensor
        Margins with shape ``(H,)`` for ``H`` forecast steps.

    Raises
    ------
    TypeError
        If the snapshots have no ``x`` or several node types.
    ValueError
        If the interval has no steps or an upper bound is below the lower one.
    """
    if len(interval.lower) < 1 or len(interval.upper) < 1:
        msg = "PredictionInterval must contain at least one forecast step"
        raise ValueError(msg)
    if len(interval.lower) != len(interval.upper):
        msg = (
            "PredictionInterval lower/upper lengths differ: "
            f"{len(interval.lower)} vs {len(interval.upper)}"
        )
        raise ValueError(msg)
    radii: list[Tensor] = []
    for lower, upper in zip(interval.lower, interval.upper, strict=True):
        lower_x = getattr(lower, "x", None)
        upper_x = getattr(upper, "x", None)
        if lower_x is None or upper_x is None:
            msg = (
                "ensemble residual radii require homogeneous node features "
                "on interval.lower / interval.upper"
            )
            raise TypeError(msg)
        half = 0.5 * (upper_x - lower_x)
        if bool(torch.any(half < -1e-12)):
            msg = "ensemble interval half-widths must be non-negative"
            raise ValueError(msg)
        radii.append(half.reshape(-1).max().clamp(min=0.0))
    return torch.stack(radii)


def _horizon_radii(
    residual_source: object,
    *,
    horizon: int,
) -> NDArray[np.float64]:
    """Convert given margins to one non-negative number per step.

    Parameters
    ----------
    residual_source : Tensor or ndarray
        Scalar, ``(H,)``, or ``(H, F)`` margins. The largest value over features is
        used.
    horizon : int
        Horizon ``H``.

    Returns
    -------
    ndarray
        Margins with shape ``(H,)``.

    Raises
    ------
    ValueError
        If there are too few steps, too many dimensions, or a negative value.
    """
    arr = np.asarray(residual_source, dtype=np.float64)
    if arr.ndim == 0:
        radii = np.full((horizon,), float(arr), dtype=np.float64)
    elif arr.ndim == 1:
        if arr.shape[0] < horizon:
            msg = (
                f"ensemble residual radii must cover horizon={horizon}, "
                f"got shape {arr.shape}"
            )
            raise ValueError(msg)
        radii = arr[:horizon].astype(np.float64, copy=True)
    elif arr.ndim == 2:
        if arr.shape[0] < horizon:
            msg = (
                f"ensemble residual radii must cover horizon={horizon}, "
                f"got shape {arr.shape}"
            )
            raise ValueError(msg)
        radii = arr[:horizon].max(axis=1).astype(np.float64, copy=True)
    else:
        msg = (
            "ensemble residual radii must be a scalar, shape (H,), or "
            f"(H, F); got shape {arr.shape}"
        )
        raise ValueError(msg)
    if np.any(radii < -1e-12):
        msg = "ensemble residual radii must be non-negative"
        raise ValueError(msg)
    return np.maximum(radii, 0.0)


def _stage_margins_from_radii(
    radii: NDArray[np.floating],
    *,
    horizon: int,
) -> NDArray[np.float64]:
    """Add a zero margin for the current state.

    Parameters
    ----------
    radii : ndarray
        Margins with shape ``(H,)``.
    horizon : int
        Horizon ``H``.

    Returns
    -------
    ndarray
        Margins with shape ``(H + 1,)``, zero at stage 0.
    """
    vec = np.asarray(radii, dtype=np.float64).reshape(-1)
    margins = np.zeros(horizon + 1, dtype=np.float64)
    margins[1:] = vec[:horizon]
    return margins


def _resolve_stage_margins(
    residual_source: object,
    *,
    model: GraphKoopmanModel,
    horizon: int,
    y_min: NDArray[np.float64],
    y_max: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the margin of each stage from any supported source.

    Parameters
    ----------
    residual_source : ConformalKoopmanUQ or PredictionInterval or array
        Intervals calibrated on ``model``, a prediction interval, or explicit margins.
    model : GraphKoopmanModel
        Model of the controller.
    horizon : int
        Horizon ``H``.
    y_min, y_max : ndarray
        Output limits.

    Returns
    -------
    ndarray
        Margins with shape ``(H + 1,)``, non-negative.

    Raises
    ------
    TypeError
        If ``residual_source`` is of another type.
    """
    # Imported here so that loading mpc does not load uq.
    from koopman_graph.uq import ConformalKoopmanUQ

    if isinstance(residual_source, ConformalKoopmanUQ):
        tightening = _validate_constraint_tightening(
            residual_source,
            model=model,
            horizon=horizon,
            y_min=y_min,
            y_max=y_max,
        )
        assert tightening is not None
        return _conformal_stage_margins(tightening, horizon=horizon)
    if isinstance(residual_source, PredictionInterval):
        radii = ensemble_residual_radii(residual_source)
        return _stage_margins_from_radii(
            _horizon_radii(radii, horizon=horizon),
            horizon=horizon,
        )
    if isinstance(residual_source, Tensor | np.ndarray):
        return _stage_margins_from_radii(
            _horizon_radii(residual_source, horizon=horizon),
            horizon=horizon,
        )
    msg = (
        "residual_source must be a calibrated ConformalKoopmanUQ, "
        "a PredictionInterval, or non-negative residual radii, "
        f"got {type(residual_source).__name__}"
    )
    raise TypeError(msg)


def _node_outputs(graph: Data) -> NDArray[np.float64]:
    """Return the node features of a snapshot as an array.

    Parameters
    ----------
    graph : Data
        Snapshot returned by the plant.

    Returns
    -------
    ndarray
        Features with shape ``(N, F)``.

    Raises
    ------
    ValueError
        If the snapshot has no node features.
    """
    if graph.x is None:
        msg = "the plant must return snapshots with node features x"
        raise ValueError(msg)
    return graph.x.detach().cpu().numpy().astype(np.float64)


def _outside_nominal_box(
    y: NDArray[np.floating],
    y_min: NDArray[np.floating],
    y_max: NDArray[np.floating],
    *,
    atol: float = 1e-6,
) -> bool:
    """Return whether an output lies outside its limits.

    Parameters
    ----------
    y : ndarray
        Outputs with shape ``(F,)`` or ``(N, F)``.
    y_min, y_max : ndarray
        Output limits with shape ``(F,)``.
    atol : float, optional
        Tolerance for rounding. Default is ``1e-6``.

    Returns
    -------
    bool
        ``True`` when any value is outside ``[y_min, y_max]``.
    """
    vec = np.asarray(y, dtype=np.float64)
    lo = np.asarray(y_min, dtype=np.float64).reshape(-1)
    hi = np.asarray(y_max, dtype=np.float64).reshape(-1)
    return bool(np.any(vec < lo - atol) or np.any(vec > hi + atol))


def _quadratic_stage_cost(
    y: NDArray[np.floating],
    reference: NDArray[np.floating],
    u: NDArray[np.floating],
    q_cost: NDArray[np.floating],
    r_cost: NDArray[np.floating],
) -> float:
    """Compute the cost of one step from output error and input.

    Parameters
    ----------
    y : ndarray
        Node-averaged output with shape ``(F,)``.
    reference : ndarray
        Target output with shape ``(F,)``.
    u : ndarray
        Applied input with shape ``(C,)``.
    q_cost, r_cost : ndarray
        Output and input cost matrices.

    Returns
    -------
    float
        ``(y - r)ᵀ Q (y - r) + uᵀ R u``.
    """
    err = np.asarray(y, dtype=np.float64).reshape(-1) - np.asarray(
        reference, dtype=np.float64
    ).reshape(-1)
    ctrl = np.asarray(u, dtype=np.float64).reshape(-1)
    q = np.asarray(q_cost, dtype=np.float64)
    r = np.asarray(r_cost, dtype=np.float64)
    return float(err @ q @ err + ctrl @ r @ ctrl)


def _fallback_control(controller: KoopmanMPC) -> Tensor:
    """Return a zero input, moved into the input limits if necessary.

    Parameters
    ----------
    controller : KoopmanMPC
        Controller with the limits.

    Returns
    -------
    Tensor
        Input with shape ``(control_dim,)``.
    """
    control_dim = controller._operator.control_dim
    first = np.zeros(control_dim, dtype=np.float64)
    if controller.u_min is not None:
        first = np.maximum(first, controller.u_min)
    if controller.u_max is not None:
        first = np.minimum(first, controller.u_max)
    return torch.tensor(first, dtype=torch.float32)


def _default_model_plant(
    model: GraphKoopmanModel,
    graph: Data,
    control: Tensor,
) -> Data:
    """Advance the fitted model by one step with a given input.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model with control input.
    graph : Data
        Current snapshot.
    control : Tensor
        Input with shape ``(control_dim,)``.

    Returns
    -------
    Data
        Decoded next snapshot.
    """
    with evaluation_mode(model), torch.no_grad():
        z = model.encode(graph)
        edges, weights = model.resolve_pairwise_topology(graph)
        z_next = model.koopman.advance(
            z, control=control, edge_index=edges, edge_weight=weights
        )
        decoded = model.decoder(z_next, edges, weights)
    return snapshot_with_features(graph, decoded)


@dataclass(frozen=True)
class TubeMPCReport:
    """Limits kept and cost paid in a simulated run.

    All limits are the ones you asked for, not the smaller ones used for planning.

    Attributes
    ----------
    violation_rate : float
        Fraction of steps at which the node-averaged output of the plant was outside
        ``y_min`` or ``y_max`` for any feature.
    feasibility_rate : float
        Fraction of steps at which a plan within the smaller limits existed. The other
        steps used a fallback input.
    cost : float
        Mean of ``(y - r)ᵀ Q (y - r) + uᵀ R u`` over the steps with such a plan, ``nan``
        without any.
    n_steps : int
        Number of simulated steps.
    n_feasible : int
        Number of steps with a plan within the smaller limits.
    n_violations : int
        Number of steps outside the limits.
    coverage : JointCoverageSpec
        What the margins are meant to cover. See
        :class:`~koopman_graph.uq.JointCoverageSpec`.
    node_violation_rate : float or None
        Fraction of steps at which at least one node was outside the limits. The
        controller limits only the node average, so this can be large while
        ``violation_rate`` is zero.
    """

    violation_rate: float
    feasibility_rate: float
    cost: float
    n_steps: int
    n_feasible: int
    n_violations: int
    coverage: JointCoverageSpec
    node_violation_rate: float | None = None

    def __post_init__(self) -> None:
        """Check that counts and rates agree.

        Raises
        ------
        ValueError
            If they do not.
        """
        if self.n_steps < 1:
            msg = f"n_steps must be >= 1, got {self.n_steps}"
            raise ValueError(msg)
        if self.n_feasible < 0 or self.n_feasible > self.n_steps:
            msg = f"n_feasible must lie in [0, {self.n_steps}], got {self.n_feasible}"
            raise ValueError(msg)
        if self.n_violations < 0 or self.n_violations > self.n_steps:
            msg = (
                f"n_violations must lie in [0, {self.n_steps}], got {self.n_violations}"
            )
            raise ValueError(msg)
        expected_feas = self.n_feasible / self.n_steps
        expected_viol = self.n_violations / self.n_steps
        if abs(self.feasibility_rate - expected_feas) > 1e-12:
            msg = "feasibility_rate must equal n_feasible / n_steps"
            raise ValueError(msg)
        if abs(self.violation_rate - expected_viol) > 1e-12:
            msg = "violation_rate must equal n_violations / n_steps"
            raise ValueError(msg)


class TubeKoopmanMPC:
    """Track a reference and leave a margin for model error.

    Plans with output limits that are shrunk by the expected prediction error at each
    step, so the real system violates the original limits less often than with
    :class:`~koopman_graph.mpc.KoopmanMPC`. Use :meth:`evaluate` to measure how often.
    No bound on the violations of a closed loop is proven.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model with a per-node operator in discrete time and additive control.
    horizon : int
        Number of steps to plan, ``H >= 1``.
    Q, R : Tensor or ndarray
        Output and input cost matrices, symmetric positive semidefinite.
    residual_source : ConformalKoopmanUQ or PredictionInterval or array
        Source of the margins: a calibrated
        :class:`~koopman_graph.uq.ConformalKoopmanUQ` of the same model, a
        :class:`~koopman_graph.uq.PredictionInterval` over the horizon, or non-negative
        numbers with shape ``(H,)`` or ``(H, F)``. Of ``(H, F)`` the largest value per
        step is used for all features.
    y_min, y_max : Tensor or ndarray
        Output limits with shape ``(F,)``. Both are required.
    Qf : Tensor or ndarray or None, optional
        Output cost at the last step. ``None`` (default) uses ``Q``.
    u_min, u_max : Tensor or ndarray or None, optional
        Limits of each input.
    coverage : JointCoverageSpec or None, optional
        What the margins are meant to cover. Only the default, per-node coverage without
        dependence, is supported.

    References
    ----------
    Zhang, X., Pan, W., Scattolini, R., Yu, S., and Xu, X. (2022).
    Robust tube-based model predictive control with Koopman operators.
    *Automatica*, 137, 110114.
    https://doi.org/10.1016/j.automatica.2021.110114
    (``Zhang2022TubeMPC``)
    """

    def __init__(
        self,
        model: GraphKoopmanModel,
        horizon: int,
        Q: Tensor | NDArray[np.floating],
        R: Tensor | NDArray[np.floating],
        *,
        residual_source: object,
        y_min: Tensor | NDArray[np.floating],
        y_max: Tensor | NDArray[np.floating],
        Qf: Tensor | NDArray[np.floating] | None = None,
        u_min: Tensor | NDArray[np.floating] | None = None,
        u_max: Tensor | NDArray[np.floating] | None = None,
        coverage: JointCoverageSpec | None = None,
    ) -> None:
        """Check the model and compute the margins.

        Parameters
        ----------
        model, horizon, Q, R, residual_source, y_min, y_max, Qf, u_min
            See the class description.
        u_max, coverage
            See the class description.

        Raises
        ------
        ValueError
            If the model does not use additive control, or if ``y_min`` or ``y_max`` is
            missing.
        """
        operator = _validate_mpc_model(model)
        if operator.control_mode != "additive":
            msg = (
                "TubeKoopmanMPC requires control_mode='additive' "
                f"(got {operator.control_mode!r}); bilinear sequential "
                "linearization is refused"
            )
            raise ValueError(msg)
        self.coverage = require_shipped_coverage(
            JointCoverageSpec() if coverage is None else coverage
        )
        self._controller = KoopmanMPC(
            model,
            horizon,
            Q,
            R,
            Qf=Qf,
            u_min=u_min,
            u_max=u_max,
            y_min=y_min,
            y_max=y_max,
        )
        if self._controller.y_min is None or self._controller.y_max is None:
            msg = "TubeKoopmanMPC requires y_min and y_max"
            raise ValueError(msg)
        self._stage_margins = _resolve_stage_margins(
            residual_source,
            model=model,
            horizon=self._controller.horizon,
            y_min=self._controller.y_min,
            y_max=self._controller.y_max,
        )

    @property
    def model(self) -> GraphKoopmanModel:
        """Model used for planning.

        Returns
        -------
        GraphKoopmanModel
            The model passed at construction.
        """
        return self._controller.model

    @property
    def horizon(self) -> int:
        """Number of steps to plan, ``H``.

        Returns
        -------
        int
            The horizon.
        """
        return self._controller.horizon

    def solve(
        self,
        current_graph: Data,
        reference: ReferenceLike,
    ) -> Tensor:
        """Plan within the smaller limits and return the first input.

        Parameters
        ----------
        current_graph : Data
            Current snapshot with features and edges.
        reference : Tensor or sequence
            Target output with shape ``(F,)``, or one target per stage with shape ``(H +
            1, F)``.

        Returns
        -------
        Tensor
            Input with shape ``(control_dim,)``.

        Raises
        ------
        ImportError
            If OSQP is not installed.
        RuntimeError
            If no plan satisfies the smaller limits.
        """
        plan = self._controller._solve_plan(
            current_graph, reference, stage_margins=self._stage_margins
        )
        return torch.tensor(plan[0], dtype=torch.float32)

    def _plan_step(
        self,
        current: Data,
        reference: ReferenceLike,
        previous: NDArray[np.float64] | None,
    ) -> tuple[NDArray[np.float64], bool]:
        """Plan one simulated step, with fallbacks.

        Parameters
        ----------
        current : Data
            Current snapshot.
        reference : Tensor or sequence
            Target output.
        previous : ndarray or None
            Plan of the previous step.

        Returns
        -------
        tuple
            Inputs with shape ``(H, control_dim)``, and whether a plan within the
            smaller limits existed.
        """
        controller = self._controller
        margins = self._stage_margins
        try:
            plan = controller._solve_plan(current, reference, stage_margins=margins)
        except RuntimeError:
            pass
        else:
            return plan, True
        try:
            plan = controller._solve_plan(
                current, reference, stage_margins=margins, soften=True
            )
        except RuntimeError:
            if previous is not None:
                return np.vstack([previous[1:], previous[-1:]]), False
            hold = _as_numpy(_fallback_control(controller))
            return np.tile(hold, (controller.horizon, 1)), False
        return plan, False

    def rollout(
        self,
        initial_graph: Data,
        reference: ReferenceLike,
        steps: int,
        *,
        plant: PlantFn | None = None,
    ) -> list[Data]:
        """Simulate the controller and return the snapshots.

        When no plan exists, a fallback input is applied and the simulation goes on. Use
        :meth:`evaluate` to count violations.

        Parameters
        ----------
        initial_graph : Data
            Starting snapshot.
        reference : Tensor or sequence
            Target output as for :meth:`solve`. Targets per stage are the same at every
            step of the simulation, counted from that step.
        steps : int
            Number of steps to simulate.
        plant : callable or None, optional
            Function ``plant(graph, u)`` that returns the next snapshot. ``None``
            (default) uses the fitted model.

        Returns
        -------
        list of Data
            One snapshot after each input.

        Raises
        ------
        ValueError
            If ``steps`` is below 1.
        """
        report_plant = plant
        snapshots, _report = self._closed_loop(
            initial_graph,
            reference,
            steps,
            plant=report_plant,
        )
        return snapshots

    def evaluate(
        self,
        initial_graph: Data,
        reference: ReferenceLike,
        steps: int,
        *,
        plant: PlantFn | None = None,
    ) -> TubeMPCReport:
        """Simulate the controller and count violations of the original limits.

        Parameters
        ----------
        initial_graph : Data
            Starting snapshot.
        reference : Tensor or sequence
            Target output as for :meth:`solve`. Targets per stage are the same at every
            step of the simulation, counted from that step.
        steps : int
            Number of steps to simulate.
        plant : callable or None, optional
            Function ``plant(graph, u)`` that returns the next snapshot. ``None``
            (default) uses the fitted model, which has no model error. Pass a different
            plant, such as a simulator, to see whether the margins suffice.

        Returns
        -------
        TubeMPCReport
            Violation rates, fraction of steps with a plan, and mean cost.

        Raises
        ------
        ValueError
            If ``steps`` is below 1.
        """
        _snapshots, report = self._closed_loop(
            initial_graph,
            reference,
            steps,
            plant=plant,
        )
        return report

    def _closed_loop(
        self,
        initial_graph: Data,
        reference: ReferenceLike,
        steps: int,
        *,
        plant: PlantFn | None,
    ) -> tuple[list[Data], TubeMPCReport]:
        """Simulate the controller and collect snapshots and counts.

        Parameters
        ----------
        initial_graph : Data
            Starting snapshot.
        reference : Tensor or sequence
            Target output.
        steps : int
            Number of steps to simulate.
        plant : callable or None
            Function that returns the next snapshot, or ``None`` for the fitted model.

        Returns
        -------
        tuple
            Snapshots and the :class:`TubeMPCReport`.

        Raises
        ------
        ValueError
            If ``steps`` is below 1.
        """
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        controller = self._controller
        assert controller.y_min is not None
        assert controller.y_max is not None
        out_dim = int(controller.y_min.shape[0])
        refs = _resolve_reference(
            reference, horizon=controller.horizon, out_dim=out_dim
        )
        current = initial_graph
        outputs: list[Data] = []
        n_feasible = 0
        n_violations = 0
        n_node_violations = 0
        cost_sum = 0.0
        plan: NDArray[np.float64] | None = None
        for _ in range(steps):
            plan, feasible = self._plan_step(current, reference, plan)
            n_feasible += int(feasible)
            action = torch.tensor(plan[0], dtype=torch.float32)
            if plant is None:
                current = _default_model_plant(controller.model, current, action)
            else:
                current = plant(current, action)
            outputs.append(current)
            nodes = _node_outputs(current)
            y = nodes.mean(axis=0)
            if _outside_nominal_box(y, controller.y_min, controller.y_max):
                n_violations += 1
            if _outside_nominal_box(nodes, controller.y_min, controller.y_max):
                n_node_violations += 1
            if feasible:
                cost_sum += _quadratic_stage_cost(
                    y,
                    refs[1],
                    _as_numpy(action),
                    controller.Q,
                    controller.R,
                )
        mean_cost = float("nan") if n_feasible == 0 else cost_sum / float(n_feasible)
        report = TubeMPCReport(
            violation_rate=n_violations / steps,
            feasibility_rate=n_feasible / steps,
            cost=mean_cost,
            n_steps=steps,
            n_feasible=n_feasible,
            n_violations=n_violations,
            coverage=self.coverage,
            node_violation_rate=n_node_violations / steps,
        )
        return outputs, report
