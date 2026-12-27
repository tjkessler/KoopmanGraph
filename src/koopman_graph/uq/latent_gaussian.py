"""Prediction intervals from Gaussian noise propagated in latent space.

Under a linear operator a Gaussian latent state stays Gaussian, so its mean and
covariance have a closed form at every step. Samples of the latent state are decoded to
obtain intervals for the node features. Observations that arrive during the forecast can
correct the state with a Kalman update, as in
:class:`~koopman_graph.adaptation.KoopmanObserver`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.graph_utils import (
    call_topology_at,
    propagate_latent,
    resolve_delta_t,
)
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.nn.predicted_topology import resolve_rollout_topology_at
from koopman_graph.operators import (
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.operators.stochastic import suspend_process_noise
from koopman_graph.uq.common import (
    PredictionInterval,
    quantile_levels,
    snapshot_with_features,
)


@dataclass(frozen=True)
class LatentGaussianForecast:
    """Mean and covariance of the latent state at each forecast step.

    Attributes
    ----------
    means : Tensor
        Means with shape ``(steps, num_nodes, latent_dim)``.
    covariances : Tensor
        Covariances with shape ``(steps, num_nodes * latent_dim, num_nodes *
        latent_dim)``, in the order of ``means.reshape(steps, -1)``.
    """

    means: Tensor
    covariances: Tensor


def propagate_gaussian_covariance(
    transition: Tensor,
    covariance: Tensor,
    process_noise: Tensor | float,
) -> Tensor:
    """Advance a covariance by one linear step, ``A P Aᵀ + Q``.

    Parameters
    ----------
    transition : Tensor
        Transition matrix ``A`` with shape ``(D, D)``.
    covariance : Tensor
        Covariance ``P`` before the step, with shape ``(D, D)``.
    process_noise : Tensor or float
        Covariance ``Q`` of the noise added in the step. A number ``q`` means ``q I``.

    Returns
    -------
    Tensor
        Covariance after the step, symmetric.

    Raises
    ------
    ValueError
        If ``transition``, ``covariance``, and a ``process_noise`` matrix do not have
        the same shape.
    """
    if transition.shape != covariance.shape:
        msg = (
            "transition and covariance must share shape; "
            f"got {tuple(transition.shape)} vs {tuple(covariance.shape)}"
        )
        raise ValueError(msg)
    dim = transition.shape[0]
    if isinstance(process_noise, (float, int)):
        q_mat = float(process_noise) * torch.eye(
            dim, dtype=covariance.dtype, device=covariance.device
        )
    else:
        q_mat = process_noise
        if q_mat.shape != covariance.shape:
            msg = (
                "process_noise tensor must match covariance shape; "
                f"got {tuple(q_mat.shape)} vs {tuple(covariance.shape)}"
            )
            raise ValueError(msg)
    updated = transition @ covariance @ transition.T + q_mat
    return 0.5 * (updated + updated.T)


def dense_nodewise_transition(k_matrix: Tensor, num_nodes: int) -> Tensor:
    """Build the transition ``I_N ⊗ K`` of a network from a per-node operator.

    Parameters
    ----------
    k_matrix : Tensor
        Operator ``K`` with shape ``(d, d)``.
    num_nodes : int
        Number of nodes ``N``.

    Returns
    -------
    Tensor
        Transition with shape ``(N d, N d)``.

    Raises
    ------
    ValueError
        If ``num_nodes`` is below 1.
    """
    if num_nodes < 1:
        msg = f"num_nodes must be positive, got {num_nodes}"
        raise ValueError(msg)
    identity = torch.eye(num_nodes, dtype=k_matrix.dtype, device=k_matrix.device)
    return torch.kron(identity, k_matrix)


class LatentGaussianKoopmanUQ:
    """Prediction intervals for noise levels that you supply.

    Use it when you know the noise of the process and of the measurements, or want to
    correct a forecast with new observations. The latent covariance advances as ``P ← A
    P Aᵀ + Q``, and intervals are quantiles of decoded samples.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model with a discrete or continuous per-node operator, or a discrete
        graph operator, and without bilinear control.
    process_noise : float, optional
        Variance ``q`` added to each latent coordinate per step, ``Q = q I``. Default is
        ``1e-3``.
    observation_noise : float, optional
        Variance ``r`` of encoded observations, ``R = r I``, used when ``observations``
        are given. Default is ``1e-2``.
    initial_covariance : float, optional
        Variance ``p_0`` of the encoded starting state, ``P_0 = p_0 I``. The default
        ``1.0`` is large when latent states are of order one and then dominates the
        first intervals.
    n_samples : int, optional
        Number of latent samples decoded per step. Default is ``64``.

    Notes
    -----
    The noise levels are inputs, not estimates. The noise scale learned by stochastic
    operators is not used. Tune them so that
    :func:`~koopman_graph.uq.empirical_coverage` on held-out data matches the requested
    level. The intervals describe the decoded state without measurement noise, so they
    are too narrow for noisy observations unless ``process_noise`` accounts for it.

    The covariance has ``(num_nodes * latent_dim)²`` entries, which limits the method to
    small networks.
    """

    def __init__(
        self,
        model: GraphKoopmanModel,
        *,
        process_noise: float = 1e-3,
        observation_noise: float = 1e-2,
        initial_covariance: float = 1.0,
        n_samples: int = 64,
    ) -> None:
        """Check and store the noise levels.

        Parameters
        ----------
        model : GraphKoopmanModel
            Fitted model without bilinear control.
        process_noise : float
            Variance added to each latent coordinate per step, greater than 0. Default
            is ``1e-3``.
        observation_noise : float
            Variance of encoded observations, greater than 0. Default is ``1e-2``.
        initial_covariance : float
            Variance of the starting state, greater than 0. Default is ``1.0``.
        n_samples : int
            Number of latent samples per step, at least 1. Default is ``64``.

        Raises
        ------
        ValueError
            If a variance or ``n_samples`` is out of range, or the model has bilinear
            control.
        TypeError
            If the model is a least-squares model.
        """
        if process_noise <= 0.0:
            msg = f"process_noise must be positive, got {process_noise}"
            raise ValueError(msg)
        if observation_noise <= 0.0:
            msg = f"observation_noise must be positive, got {observation_noise}"
            raise ValueError(msg)
        if initial_covariance <= 0.0:
            msg = f"initial_covariance must be positive, got {initial_covariance}"
            raise ValueError(msg)
        if n_samples < 1:
            msg = f"n_samples must be >= 1; got {n_samples}"
            raise ValueError(msg)
        if not hasattr(model, "encode_rollout_origin"):
            msg = (
                "LatentGaussianKoopmanUQ needs a GraphKoopmanModel, got "
                f"{type(model).__name__}. For GraphDMDBaseline use "
                "koopman_graph.uq.JointForecastUQ, which knows its noise levels"
            )
            raise TypeError(msg)
        if getattr(model, "control_mode", "additive") == "bilinear":
            msg = (
                "LatentGaussianKoopmanUQ does not support bilinear "
                "control_mode; use additive control or an uncontrolled model"
            )
            raise ValueError(msg)

        self.model = model
        self.process_noise = float(process_noise)
        self.observation_noise = float(observation_noise)
        self.initial_covariance = float(initial_covariance)
        self.n_samples = int(n_samples)

    def forecast_latents(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        observations: Sequence[Data] | None = None,
        topology_policy: str = "auto",
    ) -> LatentGaussianForecast:
        """Compute the latent mean and covariance at each forecast step.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of forecast steps, at least 1.
        edge_index, edge_weight, controls, future_topologies, history
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`.
        observations : sequence of Data or None, optional
            One observed snapshot per forecast step. Each is encoded and used to correct
            the state after the step (Kalman update). The update treats the encoded
            observation as a noisy measurement of the latent state, which is approximate
            for nonlinear encoders.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`. Default is
            ``"auto"``.

        Returns
        -------
        LatentGaussianForecast
            Latent means and covariances.

        Raises
        ------
        ValueError
            If ``steps`` is below 1, or ``observations`` does not have ``steps``
            entries.
        """
        if steps < 1:
            msg = f"steps must be >= 1; got {steps}"
            raise ValueError(msg)
        if observations is not None and getattr(self.model, "n_delays", 1) > 1:
            msg = "observations are not supported for models with n_delays > 1"
            raise ValueError(msg)
        if observations is not None and len(observations) != steps:
            msg = (
                "observations must have length equal to steps; "
                f"got len={len(observations)}, steps={steps}"
            )
            raise ValueError(msg)

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                return self._forecast_latents_impl(
                    initial_graph,
                    steps,
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                    controls=controls,
                    future_topologies=future_topologies,
                    history=history,
                    observations=observations,
                    topology_policy=topology_policy,
                )
        finally:
            self.model.train(was_training)

    def predict(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        observations: Sequence[Data] | None = None,
        topology_policy: str = "auto",
    ) -> list[Data]:
        """Forecast by decoding the latent mean.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts, or features with shape
            ``(num_nodes, channels)``.
        steps : int
            Number of forecast steps, at least 1.
        edge_index : Tensor or None
            Edges with shape ``(2, E)``, required for tensor input.
        edge_weight : Tensor or None
            Edge weights with shape ``(E,)``.
        controls : sequence of Tensor or None
            One control per step.
        future_topologies : sequence of Data or None
            Known graphs of the forecast steps.
        history : sequence of Data or None
            Earlier snapshots for delay models.
        observations : sequence of Data or None
            One observed snapshot per step, used to correct that step.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`. Default is
            ``"auto"``.

        Returns
        -------
        list of Data
            One snapshot per step.
        """
        interval = self.predict_interval(
            initial_graph,
            steps,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,
            history=history,
            observations=observations,
            level=0.9,
            topology_policy=topology_policy,
        )
        return interval.mean

    def predict_interval(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        *args: Any,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        observations: Sequence[Data] | None = None,
        level: float = 0.9,
        generator: torch.Generator | None = None,
        topology_policy: str = "auto",
        **kwargs: Any,
    ) -> PredictionInterval:
        """Forecast with lower and upper bounds from latent samples.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of forecast steps, at least 1.
        *args, **kwargs
            Not used. Any value raises ``TypeError``.
        edge_index, edge_weight, controls, future_topologies, history
            As for :meth:`forecast_latents`.
        observations : sequence of Data or None, optional
            One observed snapshot per step, used to correct that step.
        level : float, optional
            Requested coverage in ``(0, 1)``. Default is ``0.9``.
        generator : torch.Generator or None, optional
            Random generator for the latent samples.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`forecast_latents`.

        Returns
        -------
        PredictionInterval
            Decoded mean with lower and upper sample quantiles. ``n_members`` is the
            number of latent samples.

        Raises
        ------
        TypeError
            If arguments after ``steps`` are passed by position, or an unknown keyword
            argument is given.
        """
        if args:
            msg = (
                "LatentGaussianKoopmanUQ.predict_interval takes no "
                "positional args after steps"
            )
            raise TypeError(msg)
        if kwargs:
            msg = "unexpected keyword arguments for predict_interval: " + ", ".join(
                sorted(kwargs)
            )
            raise TypeError(msg)

        initial_graph, edge_index, edge_weight, controls, future_topologies, history = (
            self.model._on_model_device(
                initial_graph,
                edge_index,
                edge_weight,
                controls,
                future_topologies,
                history,
            )
        )
        observations = self.model._on_model_device(observations)[0]
        lower_q, upper_q = quantile_levels(level)
        forecast = self.forecast_latents(
            initial_graph,
            steps,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,
            history=history,
            observations=observations,
            topology_policy=topology_policy,
        )
        z0, init_edge, init_weight = self.model.encode_rollout_origin(
            initial_graph,
            edge_index=edge_index,
            edge_weight=edge_weight,
            history=history,
        )
        topology_at = resolve_rollout_topology_at(
            self.model,
            init_edge,
            init_weight,
            future_topologies,
            topology_policy,
        )

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                mean_snaps: list[Data] = []
                lower_snaps: list[Data] = []
                upper_snaps: list[Data] = []
                current_z = z0
                for step in range(steps):
                    edge_t, weight_t = call_topology_at(topology_at, step, current_z)
                    template = Data(x=forecast.means[step], edge_index=edge_t)
                    if weight_t is not None:
                        template.edge_weight = weight_t
                    z_mean = forecast.means[step]
                    mean_x = self.model.decoder(z_mean, edge_t, weight_t)
                    samples = self._sample_latents(
                        forecast.means[step],
                        forecast.covariances[step],
                        generator=generator,
                    )
                    decoded = [
                        self.model.decoder(sample, edge_t, weight_t)
                        for sample in samples
                    ]
                    stacked = torch.stack(decoded, dim=0)
                    if stacked.shape[0] == 1:
                        lower_x = mean_x.clone()
                        upper_x = mean_x.clone()
                    else:
                        q = torch.tensor(
                            [lower_q, upper_q],
                            device=stacked.device,
                            dtype=stacked.dtype,
                        )
                        bounds = torch.quantile(stacked, q, dim=0)
                        lower_x = bounds[0]
                        upper_x = bounds[1]
                    mean_snaps.append(snapshot_with_features(template, mean_x))
                    lower_snaps.append(snapshot_with_features(template, lower_x))
                    upper_snaps.append(snapshot_with_features(template, upper_x))
                    current_z = forecast.means[step]
        finally:
            self.model.train(was_training)

        return PredictionInterval(
            mean=mean_snaps,
            lower=lower_snaps,
            upper=upper_snaps,
            level=level,
            n_members=self.n_samples,
        )

    def _forecast_latents_impl(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        *,
        edge_index: Tensor | None,
        edge_weight: Tensor | None,
        controls: Sequence[Tensor] | None,
        future_topologies: Sequence[Data] | None,
        history: Sequence[Data] | None,
        observations: Sequence[Data] | None,
        topology_policy: str = "auto",
    ) -> LatentGaussianForecast:
        """Compute latent means and covariances without changing the model mode.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of forecast steps.
        edge_index : Tensor or None
            Edges, required for tensor input.
        edge_weight : Tensor or None
            Edge weights for ``edge_index``.
        controls : sequence of Tensor or None
            One control per step.
        future_topologies : sequence of Data or None
            Known graphs of the forecast steps.
        history : sequence of Data or None
            Earlier snapshots for delay models.
        observations : sequence of Data or None
            One observed snapshot per step.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`.

        Returns
        -------
        LatentGaussianForecast
            Latent means and covariances.
        """
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype

        z0, init_edge, init_weight = self.model.encode_rollout_origin(
            initial_graph,
            edge_index=edge_index,
            edge_weight=edge_weight,
            history=history,
        )
        z0 = z0.to(device=device, dtype=dtype)
        n_nodes = z0.shape[0]
        d = self.model.latent_dim
        state_dim = n_nodes * d

        mean = z0.reshape(-1)
        cov = self.initial_covariance * torch.eye(state_dim, dtype=dtype, device=device)
        q_mat = self.process_noise * torch.eye(state_dim, dtype=dtype, device=device)

        means = torch.empty(steps, n_nodes, d, dtype=dtype, device=device)
        covs = torch.empty(steps, state_dim, state_dim, dtype=dtype, device=device)

        topology_at = resolve_rollout_topology_at(
            self.model,
            init_edge,
            init_weight,
            future_topologies,
            topology_policy,
        )
        control_at = None if controls is None else (lambda step: controls[step])
        default_delta_t = self.model.time_step

        for t in range(steps):
            z_t = mean.reshape(n_nodes, d)
            edge_t, weight_t = call_topology_at(topology_at, t, z_t)
            control = None if control_at is None else control_at(t)
            transition, bias = self._transition_and_bias(
                n_nodes=n_nodes,
                edge_index=edge_t,
                edge_weight=weight_t,
                control=control,
                default_delta_t=default_delta_t,
                device=device,
                dtype=dtype,
            )
            mean = transition @ mean + bias
            cov = propagate_gaussian_covariance(transition, cov, q_mat)

            if observations is not None:
                mean, cov = self._kalman_update_latent_encode(
                    mean,
                    cov,
                    observations[t],
                    device=device,
                    dtype=dtype,
                )

            means[t] = mean.reshape(n_nodes, d)
            covs[t] = cov

        return LatentGaussianForecast(means=means, covariances=covs)

    def _transition_and_bias(
        self,
        *,
        n_nodes: int,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        control: Tensor | None,
        default_delta_t: float | Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Build the transition matrix and control offset of one step.

        Parameters
        ----------
        n_nodes : int
            Number of nodes ``N``.
        edge_index : Tensor
            Edges with shape ``(2, E)``.
        edge_weight : Tensor or None
            Edge weights with shape ``(E,)``.
        control : Tensor or None
            Control for this step.
        default_delta_t : float or Tensor
            Time step of a continuous operator.
        device : torch.device
            Device of the result.
        dtype : torch.dtype
            Data type of the result.

        Returns
        -------
        transition : Tensor
            Matrix with shape ``(N d, N d)``.
        bias : Tensor
            Offset with shape ``(N d,)``, zero without control.

        Raises
        ------
        TypeError
            If the operator is neither a per-node operator nor a discrete graph
            operator.
        """
        koopman = self.model.koopman
        d = self.model.latent_dim
        state_dim = n_nodes * d
        delta = resolve_delta_t(None, default_delta_t=default_delta_t)

        if isinstance(koopman, GraphKoopmanOperator):
            transition = koopman.effective_matrix(
                edge_index,
                n_nodes,
                edge_weight=edge_weight,
            ).to(device=device, dtype=dtype)
        elif isinstance(koopman, ContinuousKoopmanOperator):
            phi = _linalg.matrix_exp(koopman.L.detach() * float(delta))
            transition = dense_nodewise_transition(
                phi.to(device=device, dtype=dtype), n_nodes
            )
        elif isinstance(koopman, KoopmanOperator):
            k_mat = koopman.matrix.detach().to(device=device, dtype=dtype)
            transition = dense_nodewise_transition(k_mat, n_nodes)
        else:
            msg = (
                "LatentGaussianKoopmanUQ requires a built-in discrete, "
                "continuous, or graph Koopman operator"
            )
            raise TypeError(msg)

        bias = torch.zeros(state_dim, dtype=dtype, device=device)
        if control is not None and getattr(self.model, "control_dim", 0) > 0:
            z0 = torch.zeros(n_nodes, d, dtype=dtype, device=device)
            # The offset is a mean, so stochastic operators must not add noise here.
            with suspend_process_noise(self.model.koopman):
                z1 = propagate_latent(
                    self.model.koopman,
                    z0,
                    control=control,
                    delta_t=self.model.resolve_delta_t(delta),
                    default_delta_t=default_delta_t,
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                )
            bias = z1.reshape(-1)
        return transition, bias

    def _kalman_update_latent_encode(
        self,
        mean: Tensor,
        cov: Tensor,
        observation: Data,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Correct the latent state with an encoded observation.

        Parameters
        ----------
        mean : Tensor
            Latent mean with shape ``(N d,)``.
        cov : Tensor
            Latent covariance with shape ``(N d, N d)``.
        observation : Data
            Observed snapshot.
        device : torch.device
            Device of the calculation.
        dtype : torch.dtype
            Data type of the calculation.

        Returns
        -------
        mean : Tensor
            Corrected mean.
        cov : Tensor
            Corrected covariance.
        """
        with torch.no_grad():
            z_meas = self.model.encode(observation).to(device=device, dtype=dtype)
        y = z_meas.reshape(-1)
        state_dim = mean.shape[0]
        h_mat = torch.eye(state_dim, dtype=dtype, device=device)
        r_mat = self.observation_noise * torch.eye(
            state_dim, dtype=dtype, device=device
        )
        innov_cov = h_mat @ cov @ h_mat.T + r_mat
        gain = torch.linalg.solve(innov_cov, h_mat @ cov).T
        innov = y - h_mat @ mean
        mean_upd = mean + gain @ innov
        eye = torch.eye(state_dim, dtype=dtype, device=device)
        cov_upd = (eye - gain @ h_mat) @ cov
        cov_upd = 0.5 * (cov_upd + cov_upd.T)
        return mean_upd, cov_upd

    def _sample_latents(
        self,
        mean: Tensor,
        covariance: Tensor,
        *,
        generator: torch.Generator | None,
    ) -> Tensor:
        """Draw ``n_samples`` latent states from ``N(mean, covariance)``.

        Parameters
        ----------
        mean : Tensor
            Latent mean with shape ``(num_nodes, latent_dim)``.
        covariance : Tensor
            Covariance with shape ``(N d, N d)``.
        generator : torch.Generator or None
            Random generator, or ``None`` for the global one.

        Returns
        -------
        Tensor
            Samples with shape ``(n_samples, num_nodes, latent_dim)``.
        """
        n_nodes, d = mean.shape
        flat_mean = mean.reshape(-1)
        state_dim = flat_mean.shape[0]
        # A small diagonal term keeps the Cholesky factorization stable.
        jitter = 1e-6 * torch.eye(
            state_dim, dtype=covariance.dtype, device=covariance.device
        )
        scale = torch.linalg.cholesky(covariance + jitter)
        noise = torch.randn(
            self.n_samples,
            state_dim,
            dtype=covariance.dtype,
            device=covariance.device,
            generator=generator,
        )
        samples = flat_mean.unsqueeze(0) + noise @ scale.T
        return samples.reshape(self.n_samples, n_nodes, d)
