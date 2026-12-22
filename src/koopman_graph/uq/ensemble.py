"""Prediction intervals from several independently trained models.

The members of an ensemble start from different random weights, so their forecasts
differ where the data leave the model undetermined (deep ensembles, Lakshminarayanan et
al., NeurIPS 2017). The spread of the members gives the width of the interval. It leaves
out noise in the data and errors that all members share, so alone it is usually too
narrow. :meth:`EnsembleGraphKoopmanModel.calibrate_residuals` adds that part from
held-out data.

Intervals use a Student-t factor, because the quantiles of a few members do not reach
the requested level. With five members the 5 to 95 percent range covers about 62
percent, not 90.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.data.validation import (
    warn_about_ignored_masks,
    warn_about_ignored_times,
)
from koopman_graph.graph_utils import (
    autoregressive_latent_rollout,
    pack_rollout_snapshots,
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
)
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.model.validation import validate_controls
from koopman_graph.nn.predicted_topology import resolve_rollout_topology_at
from koopman_graph.training import FitHistory
from koopman_graph.uq.common import (
    PredictionInterval,
    quantile_levels,
    snapshot_with_features,
    student_t_quantile,
)

IntervalRule = Literal["student_t", "quantile"]
MemberFactory = Callable[[], GraphKoopmanModel]

_MANIFEST_NAME = "ensemble_manifest.json"
_MEMBER_PATTERN = "member_{index:02d}.pt"


@runtime_checkable
class IntervalForecastModel(Protocol):
    """Interface of models and wrappers that provide ``predict_interval``.

    All uncertainty classes in this package follow it. Test for it with
    ``isinstance(model, IntervalForecastModel)``.
    """

    def predict_interval(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        *args: Any,
        level: float = 0.9,
        **kwargs: Any,
    ) -> PredictionInterval:
        """Return a forecast with lower and upper bounds.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of forecast steps.
        *args, **kwargs
            Options of the particular method.
        level : float, optional
            Requested coverage in ``(0, 1)``. Default is ``0.9``.

        Returns
        -------
        PredictionInterval
            Forecast with a lower and an upper bound per step.
        """
        ...


def empirical_coverage(
    targets: Sequence[Data],
    interval: PredictionInterval,
) -> float:
    """Return the fraction of observed values inside an interval.

    Counts every node, feature, and forecast step equally. Compare the result with
    ``interval.level`` on held-out data. A single trajectory gives a noisy estimate, so
    average over many.

    Parameters
    ----------
    targets : sequence of Data
        Observed snapshots, one per forecast step of ``interval``.
    interval : PredictionInterval
        Interval from any method in this package.

    Returns
    -------
    float
        Fraction in ``[0, 1]``.

    Raises
    ------
    ValueError
        If the numbers of steps or the feature shapes differ.
    """
    n_steps = len(targets)
    if n_steps == 0:
        msg = "targets must contain at least one snapshot"
        raise ValueError(msg)
    if (
        len(interval.lower) != n_steps
        or len(interval.upper) != n_steps
        or len(interval.mean) != n_steps
    ):
        msg = (
            "targets and interval must share the same number of steps; "
            f"got targets={n_steps}, mean={len(interval.mean)}, "
            f"lower={len(interval.lower)}, upper={len(interval.upper)}"
        )
        raise ValueError(msg)

    hits = 0
    total = 0
    for target, lower, upper in zip(
        targets, interval.lower, interval.upper, strict=True
    ):
        if target.x is None or lower.x is None or upper.x is None:
            msg = "all snapshots must define node features ``x``"
            raise ValueError(msg)
        if target.x.shape != lower.x.shape or target.x.shape != upper.x.shape:
            msg = (
                "target and interval feature shapes must match; "
                f"got target={tuple(target.x.shape)}, "
                f"lower={tuple(lower.x.shape)}, upper={tuple(upper.x.shape)}"
            )
            raise ValueError(msg)
        inside = (target.x >= lower.x) & (target.x <= upper.x)
        hits += int(inside.sum().item())
        total += int(inside.numel())
    return hits / total


def _member_autoregressive_rollout(
    member: GraphKoopmanModel,
    initial_graph: Tensor | Data,
    steps: int,
    *,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
    controls: Sequence[Tensor] | None,
    future_topologies: Sequence[Data] | None,
    history: Sequence[Data] | None,
    topology_policy: str = "auto",
) -> list[Data]:
    """Forecast with one member, without gradients.

    Parameters
    ----------
    member : GraphKoopmanModel
        Ensemble member.
    initial_graph : Tensor or Data
        Snapshot from which the forecast starts.
    steps : int
        Number of forecast steps, at least 1.
    edge_index : Tensor or None
        Edges, required when ``initial_graph`` is a tensor.
    edge_weight : Tensor or None
        Edge weights for ``edge_index``.
    controls : sequence of Tensor or None
        One control per step.
    future_topologies : sequence of Data or None
        Known graphs of the forecast steps.
    history : sequence of Data or None
        Earlier snapshots for delay models.
    topology_policy : {"auto", "recursive", "hold_last"}, optional
        As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`.

    Returns
    -------
    list of Data
        One snapshot per forecast step.

    Raises
    ------
    ValueError
        If ``steps`` is below 1.
    """
    if steps < 1:
        msg = f"steps must be >= 1, got {steps}"
        raise ValueError(msg)

    validate_controls(
        control_dim=member.control_dim,
        controls=controls,
        steps=steps,
    )

    was_training = member.training
    member.eval()
    try:
        with torch.no_grad():
            z, origin_edge, origin_weight = member.encode_rollout_origin(
                initial_graph,
                edge_index=edge_index,
                edge_weight=edge_weight,
                history=history,
            )
            hyperedge_index = (
                snapshot_hyperedge_index(initial_graph)
                if isinstance(initial_graph, Data)
                else None
            )
            hyperedge_weight = (
                snapshot_hyperedge_weight(initial_graph)
                if isinstance(initial_graph, Data)
                else None
            )
            control_at = None if controls is None else (lambda step: controls[step])
            rollout = autoregressive_latent_rollout(
                member.koopman,
                member.decoder,
                z,
                steps=steps,
                topology_at=resolve_rollout_topology_at(
                    member,
                    origin_edge,
                    origin_weight,
                    future_topologies,
                    topology_policy,
                ),
                control_at=control_at,
                default_delta_t=member.time_step,
                hyperedge_index=hyperedge_index,
                hyperedge_weight=hyperedge_weight,
            )
            return pack_rollout_snapshots(rollout)
    finally:
        member.train(was_training)


def _stack_member_features(
    member_rollouts: Sequence[Sequence[Data]],
) -> list[Tensor]:
    """Stack the forecasts of all members, step by step.

    Parameters
    ----------
    member_rollouts : sequence of sequence of Data
        One forecast per member.

    Returns
    -------
    list of Tensor
        One tensor with shape ``(M, num_nodes, num_features)`` per step.

    Raises
    ------
    ValueError
        If there are no forecasts, their lengths differ, or ``x`` is missing.
    """
    if not member_rollouts:
        msg = "ensemble must contain at least one member rollout"
        raise ValueError(msg)
    n_steps = len(member_rollouts[0])
    if any(len(rollout) != n_steps for rollout in member_rollouts):
        msg = "all member rollouts must have the same number of steps"
        raise ValueError(msg)

    stacked: list[Tensor] = []
    for step in range(n_steps):
        features = [rollout[step].x for rollout in member_rollouts]
        if any(feat is None for feat in features):
            msg = "all predicted snapshots must define node features ``x``"
            raise ValueError(msg)
        stacked.append(torch.stack(features, dim=0))
    return stacked


def _epistemic_variance(features: Tensor) -> Tensor:
    """Return the variance of a further member around the ensemble mean.

    Parameters
    ----------
    features : Tensor
        Member values with shape ``(M, ...)``.

    Returns
    -------
    Tensor
        ``s² (1 + 1/M)`` with the unbiased member variance ``s²``. Zero for one member.
    """
    members = features.shape[0]
    if members < 2:
        return torch.zeros_like(features[0])
    return features.var(dim=0, unbiased=True) * (1.0 + 1.0 / members)


def _student_t_half_width(
    features: Tensor,
    upper_probability: float,
    *,
    residual: Tensor | None,
    residual_dof: float | None,
) -> Tensor:
    """Return the half-width of the Student-t interval.

    Parameters
    ----------
    features : Tensor
        Member values with shape ``(M, num_nodes, num_features)``.
    upper_probability : float
        Upper quantile level, for example ``0.95``.
    residual : Tensor or None
        Residual variance per feature, if calibrated.
    residual_dof : float or None
        Number of residuals used for ``residual``.

    Returns
    -------
    Tensor
        Half-widths with shape ``(num_nodes, num_features)``.
    """
    epistemic = _epistemic_variance(features.cpu().to(dtype=torch.float64))
    aleatoric = torch.zeros_like(epistemic)
    if residual is not None:
        aleatoric = residual.expand_as(epistemic)
    total = epistemic + aleatoric
    # Welch-Satterthwaite: each variance carries its own degrees of freedom.
    member_dof = max(features.shape[0] - 1, 1)
    noise_dof = max(residual_dof or 1.0, 1.0)
    spread = epistemic.square() / member_dof + aleatoric.square() / noise_dof
    dof = torch.where(spread > 0.0, total.square() / spread, torch.ones_like(total))
    half = student_t_quantile(upper_probability, dof.clamp_min(1.0)) * total.sqrt()
    return half.to(device=features.device, dtype=features.dtype)


class EnsembleGraphKoopmanModel:
    """Ensemble of independently trained models with prediction intervals.

    Build it from trained models, or create the members with :meth:`from_factory` and
    train them with :meth:`fit`. Then call :meth:`calibrate_residuals` on held-out
    sequences and :meth:`predict_interval`. Training costs grow in proportion to the
    number of members. Five is a common choice.

    Parameters
    ----------
    members : sequence of GraphKoopmanModel
        Models with different random initialization, at least one.
    """

    def __init__(self, members: Sequence[GraphKoopmanModel]) -> None:
        """Store the members without copying them.

        Parameters
        ----------
        members : sequence of GraphKoopmanModel
            Models with different random initialization.

        Raises
        ------
        ValueError
            If ``members`` is empty.
        """
        if len(members) == 0:
            msg = "EnsembleGraphKoopmanModel requires at least one member"
            raise ValueError(msg)
        self._members = list(members)
        self._residual_variance: Tensor | None = None
        self._residual_count: Tensor | None = None

    @property
    def residual_variance(self) -> Tensor | None:
        """Variance of the errors that the members do not explain.

        Returns
        -------
        Tensor or None
            Variances with shape ``(steps, num_features)`` in ``float64``, or ``None``
            before :meth:`calibrate_residuals`.
        """
        return self._residual_variance

    @classmethod
    def from_factory(
        cls,
        factory: MemberFactory,
        n_members: int,
        *,
        seeds: Sequence[int] | None = None,
    ) -> EnsembleGraphKoopmanModel:
        """Create the members by calling a factory with different random seeds.

        Parameters
        ----------
        factory : callable
            Function without arguments that returns a new
            :class:`~koopman_graph.model.GraphKoopmanModel`.
        n_members : int
            Number of members, at least 1.
        seeds : sequence of int or None, optional
            One seed per member. ``None`` (default) uses ``0, 1, ..., n_members - 1``.

        Returns
        -------
        EnsembleGraphKoopmanModel
            Ensemble of untrained members.

        Raises
        ------
        ValueError
            If ``n_members`` is below 1, or ``seeds`` does not have ``n_members``
            entries.
        """
        if n_members < 1:
            msg = f"n_members must be >= 1; got {n_members}"
            raise ValueError(msg)
        resolved = list(range(n_members) if seeds is None else seeds)
        if len(resolved) != n_members:
            msg = (
                "seeds must have length n_members; "
                f"got len(seeds)={len(resolved)}, n_members={n_members}"
            )
            raise ValueError(msg)

        members: list[GraphKoopmanModel] = []
        for seed in resolved:
            torch.manual_seed(int(seed))
            members.append(factory())
        return cls(members)

    @property
    def members(self) -> tuple[GraphKoopmanModel, ...]:
        """Members in the order in which they were given.

        Returns
        -------
        tuple of GraphKoopmanModel
            The models themselves, not copies.
        """
        return tuple(self._members)

    @property
    def n_members(self) -> int:
        """Number of members.

        Returns
        -------
        int
            Number of models.
        """
        return len(self._members)

    def fit(
        self,
        data_sequence: Any,
        *,
        seeds: Sequence[int] | None = None,
        parallel_backend: str | None = None,
        member_factory: MemberFactory | None = None,
        **fit_kwargs: Any,
    ) -> list[FitHistory]:
        """Train every member on the same data.

        Parameters
        ----------
        data_sequence : GraphSnapshotSequence or sequence
            Training data, passed to the ``fit`` method of each member.
        seeds : sequence of int or None, optional
            Random seed set before training each member. ``None`` (default) continues
            with the current random state. With ``"ray"`` it means ``0, 1, ...,
            n_members - 1``.
        parallel_backend : {None, "sequential", "ray"}, optional
            ``None`` (default) and ``"sequential"`` train one member after the other.
            ``"ray"`` creates new members with ``member_factory``, trains them in
            parallel with :func:`~koopman_graph.distributed.fit_ensemble_with_ray`, and
            copies their weights here. It needs the ``ray`` extra.
        member_factory : callable or None, optional
            Function without arguments that returns a new model. Required for ``"ray"``.
            Define it at module level so that Ray can send it to its workers.
        **fit_kwargs
            Further arguments for :meth:`~koopman_graph.model.GraphKoopmanModel.fit`.

        Returns
        -------
        list of FitHistory
            Training history of each member.

        Raises
        ------
        ValueError
            If the number of seeds is wrong, ``parallel_backend`` is unknown, or
            ``member_factory`` is missing for ``"ray"``.
        ImportError
            If ``parallel_backend="ray"`` and Ray is not installed.
        """
        if seeds is not None and len(seeds) != self.n_members:
            msg = (
                "seeds must have length n_members; "
                f"got len(seeds)={len(seeds)}, n_members={self.n_members}"
            )
            raise ValueError(msg)

        # Residuals of the previous weights do not describe the new ones.
        self._residual_variance = None
        self._residual_count = None
        backend = "sequential" if parallel_backend is None else parallel_backend
        if backend == "sequential":
            histories: list[FitHistory] = []
            for index, member in enumerate(self._members):
                if seeds is not None:
                    torch.manual_seed(int(seeds[index]))
                histories.append(member.fit(data_sequence, **fit_kwargs))
            return histories
        if backend == "ray":
            if member_factory is None:
                msg = (
                    "member_factory is required when parallel_backend='ray'; "
                    "pass a zero-argument GraphKoopmanModel factory "
                    "(prefer module-level for Ray serialization)"
                )
                raise ValueError(msg)
            from koopman_graph.distributed.ray_jobs import fit_ensemble_with_ray

            state_dicts, histories = fit_ensemble_with_ray(
                member_factory,
                data_sequence,
                num_members=self.n_members,
                seeds=seeds,
                **fit_kwargs,
            )
            for member, state_dict in zip(self._members, state_dicts, strict=True):
                member.load_state_dict(state_dict)
            return histories
        msg = (
            "parallel_backend must be None, 'sequential', or 'ray'; "
            f"got {parallel_backend!r}"
        )
        raise ValueError(msg)

    def calibrate_residuals(
        self,
        sequences: Sequence[Sequence[Data]],
        *,
        steps: int,
        controls: Sequence[Sequence[Tensor] | None] | None = None,
        topology_policy: str = "auto",
    ) -> EnsembleGraphKoopmanModel:
        """Estimate the forecast error that the spread of members does not explain.

        Forecasts held-out sequences and compares the squared error of the ensemble mean
        with the variance between members. The excess is stored and added to every later
        interval.

        Parameters
        ----------
        sequences : sequence of trajectories
            Sequences that were not used for training. Errors on training data are too
            small and would make the intervals too narrow. They must be complete: masks
            are ignored, with a warning. With ``n_delays > 1`` the earlier snapshots are
            taken as zero.
        steps : int
            Largest number of forecast steps to calibrate. :meth:`predict_interval` with
            ``interval_rule="student_t"`` then accepts at most this many.
        controls : sequence or None, optional
            For each sequence, one control per transition.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`predict`.

        Returns
        -------
        EnsembleGraphKoopmanModel
            This object, calibrated.

        Raises
        ------
        ValueError
            If ``steps`` is below 1, controls do not match the sequences, or no sequence
            is long enough.

        Notes
        -----
        The variance is averaged over nodes, starting points, and sequences, separately
        for each step and feature. When nodes have different noise levels, use
        :class:`~koopman_graph.uq.ConformalKoopmanUQ` with ``score="node_wise"``
        instead. :meth:`save` does not store the variance, so calibrate again after
        loading.
        """
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if controls is not None and len(controls) != len(sequences):
            msg = (
                "controls must align with sequences; "
                f"got {len(controls)} vs {len(sequences)}"
            )
            raise ValueError(msg)
        totals: list[Tensor | None] = [None] * steps
        counts = torch.zeros(steps, dtype=torch.float64)
        for index, sequence in enumerate(sequences):
            warn_about_ignored_masks(sequence, "calibrate_residuals")
            if self._members[0].is_continuous:
                warn_about_ignored_times(
                    sequence, float(self._members[0].time_step), "calibrate_residuals"
                )
            snapshots = list(sequence)
            schedule = None if controls is None else controls[index]
            for start in range(len(snapshots) - 1):
                horizon = min(steps, len(snapshots) - 1 - start)
                stacked = self._member_features(
                    snapshots[start],
                    horizon,
                    controls=(
                        None
                        if schedule is None
                        else list(schedule[start : start + horizon])
                    ),
                    topology_policy=topology_policy,
                )
                for h, features in enumerate(stacked):
                    values = features.cpu().to(dtype=torch.float64)
                    target = snapshots[start + h + 1].x
                    if target is None:
                        msg = "calibration snapshots must define node features x"
                        raise ValueError(msg)
                    error = target.to(values) - values.mean(dim=0)
                    excess = error.square() - _epistemic_variance(values)
                    total = excess.sum(dim=0).cpu()
                    previous = totals[h]
                    totals[h] = total if previous is None else previous + total
                    counts[h] += excess.shape[0]
        if any(total is None for total in totals):
            msg = f"no calibration trajectory has {steps + 1} snapshots"
            raise ValueError(msg)
        summed = torch.stack([total for total in totals if total is not None])
        self._residual_variance = (summed / counts.unsqueeze(1)).clamp_min(0.0)
        self._residual_count = counts
        return self

    def predict(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        *,
        topology_policy: str = "auto",
    ) -> list[Data]:
        """Forecast with the mean of all members.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of steps to forecast.
        edge_index : Tensor or None, optional
            Edges, required when ``initial_graph`` is a tensor.
        edge_weight : Tensor or None, optional
            Edge weights for ``edge_index``.
        controls : sequence of Tensor or None, optional
            One control per step.
        future_topologies : sequence of Data or None, optional
            Known graphs of the forecast steps.
        history : sequence of Data or None, optional
            Earlier snapshots for delay models.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`. Default is
            ``"auto"``.

        Returns
        -------
        list of Data
            Mean of the member forecasts, one snapshot per step.
        """
        interval = self.predict_interval(
            initial_graph,
            steps,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,
            history=history,
            level=0.9,
            topology_policy=topology_policy,
            interval_rule="quantile",
        )
        return interval.mean

    def _member_features(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        *,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        topology_policy: str = "auto",
        templates: list[Data] | None = None,
    ) -> list[Tensor]:
        """Forecast with every member and stack the results.

        Parameters
        ----------
        initial_graph, steps, edge_index, edge_weight, controls
            See :meth:`predict_interval`.
        future_topologies, history, topology_policy
            See :meth:`predict_interval`.
        templates : list of Data or None, optional
            List that receives the snapshots of the first member, for their graphs.

        Returns
        -------
        list of Tensor
            One ``(n_members, num_nodes, num_features)`` tensor per step.
        """
        rollouts = [
            _member_autoregressive_rollout(
                member,
                initial_graph,
                steps,
                edge_index=edge_index,
                edge_weight=edge_weight,
                controls=controls,
                future_topologies=future_topologies,
                history=history,
                topology_policy=topology_policy,
            )
            for member in self._members
        ]
        if templates is not None:
            templates.extend(rollouts[0])
        return _stack_member_features(rollouts)

    def predict_interval(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        *,
        level: float = 0.9,
        topology_policy: str = "auto",
        interval_rule: IntervalRule = "student_t",
    ) -> PredictionInterval:
        """Forecast with lower and upper bounds.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of steps to forecast.
        edge_index : Tensor or None, optional
            Edges, required when ``initial_graph`` is a tensor.
        edge_weight : Tensor or None, optional
            Edge weights for ``edge_index``.
        controls : sequence of Tensor or None, optional
            One control per step.
        future_topologies : sequence of Data or None, optional
            Known graphs of the forecast steps.
        history : sequence of Data or None, optional
            Earlier snapshots for delay models.
        level : float, optional
            Requested coverage in ``(0, 1)``. Default is ``0.9``.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`. Default is
            ``"auto"``.
        interval_rule : {"student_t", "quantile"}, optional
            ``"student_t"`` (default) uses ``mean ± t · sd`` with ``sd² = s² (1 + 1/M) +
            σ²``, where ``s²`` is the variance between members and ``σ²`` is
            :attr:`residual_variance`, zero until calibrated. The degrees of freedom
            follow Welch and Satterthwaite. ``"quantile"`` uses quantiles of the members
            and ignores ``σ²``. It is too narrow for small ensembles.

        Returns
        -------
        PredictionInterval
            Ensemble mean with lower and upper bounds. With one member and no
            calibration the bounds equal the mean.

        Raises
        ------
        ValueError
            If ``interval_rule`` is unknown, or ``steps`` exceeds the number of
            calibrated steps.

        Notes
        -----
        The interval reaches ``level`` when the truth behaves like a further member plus
        independent Gaussian noise. Without :meth:`calibrate_residuals` it leaves out
        noise in the data and errors shared by all members, and is usually too narrow.
        Check the result with :func:`~koopman_graph.uq.empirical_coverage`.
        """
        if interval_rule not in {"student_t", "quantile"}:
            msg = (
                "interval_rule must be 'student_t' or 'quantile', "
                f"got {interval_rule!r}"
            )
            raise ValueError(msg)
        lower_q, upper_q = quantile_levels(level)
        residual = self._residual_variance if interval_rule == "student_t" else None
        if residual is not None and steps > residual.shape[0]:
            msg = (
                f"steps={steps} exceeds the residual-calibrated horizon "
                f"{residual.shape[0]}; call calibrate_residuals with more steps"
            )
            raise ValueError(msg)
        template: list[Data] = []
        stacked = self._member_features(
            initial_graph,
            steps,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,
            history=history,
            topology_policy=topology_policy,
            templates=template,
        )

        mean_snaps: list[Data] = []
        lower_snaps: list[Data] = []
        upper_snaps: list[Data] = []
        for step, features in enumerate(stacked):
            mean_x = features.mean(dim=0)
            if interval_rule == "student_t":
                half = _student_t_half_width(
                    features,
                    upper_q,
                    residual=None if residual is None else residual[step],
                    residual_dof=(
                        None
                        if self._residual_count is None
                        else float(self._residual_count[step])
                    ),
                )
                lower_x = mean_x - half
                upper_x = mean_x + half
            elif features.shape[0] == 1:
                lower_x = mean_x.clone()
                upper_x = mean_x.clone()
            else:
                # torch.quantile needs a floating-point type.
                q = torch.tensor(
                    [lower_q, upper_q],
                    device=features.device,
                    dtype=features.dtype,
                )
                bounds = torch.quantile(features.float(), q, dim=0).to(
                    dtype=features.dtype
                )
                lower_x = bounds[0]
                upper_x = bounds[1]
            mean_snaps.append(snapshot_with_features(template[step], mean_x))
            lower_snaps.append(snapshot_with_features(template[step], lower_x))
            upper_snaps.append(snapshot_with_features(template[step], upper_x))

        return PredictionInterval(
            mean=mean_snaps,
            lower=lower_snaps,
            upper=upper_snaps,
            level=level,
            n_members=self.n_members,
        )

    def save(self, directory: str | Path) -> None:
        """Save all members to a directory.

        Writes one ``member_XX.pt`` checkpoint per member and the file
        ``ensemble_manifest.json``. The residual variance is not saved.

        Parameters
        ----------
        directory : str or Path
            Directory to write to, created if missing.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        member_files: list[str] = []
        for index, member in enumerate(self._members):
            filename = _MEMBER_PATTERN.format(index=index)
            member.save(root / filename)
            member_files.append(filename)
        manifest = {
            "kind": "EnsembleGraphKoopmanModel",
            "n_members": self.n_members,
            "members": member_files,
            "member_format": "GraphKoopmanModel.save",
        }
        (root / _MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        map_location: str | torch.device | None = None,
    ) -> EnsembleGraphKoopmanModel:
        """Load an ensemble saved by :meth:`save`.

        Parameters
        ----------
        directory : str or Path
            Directory written by :meth:`save`.
        map_location : str, torch.device, or None, optional
            Device for the members, as for
            :meth:`~koopman_graph.model.GraphKoopmanModel.load`.

        Returns
        -------
        EnsembleGraphKoopmanModel
            The ensemble, without residual variance.

        Raises
        ------
        FileNotFoundError
            If ``directory`` does not contain the manifest written by :meth:`save`.
        ValueError
            If the manifest lists no members.
        """
        root = Path(directory)
        manifest_path = root / _MANIFEST_NAME
        if not manifest_path.is_file():
            msg = f"ensemble manifest not found: {manifest_path}"
            raise FileNotFoundError(msg)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        member_files = manifest.get("members")
        if not isinstance(member_files, list) or not member_files:
            msg = "ensemble manifest must list at least one member checkpoint"
            raise ValueError(msg)
        members = [
            GraphKoopmanModel.load(root / filename, map_location=map_location)
            for filename in member_files
        ]
        return cls(members)
