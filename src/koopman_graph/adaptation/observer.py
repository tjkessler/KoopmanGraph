"""Kalman filter in latent space for graphs with missing readings."""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph._evaluation import evaluation_mode
from koopman_graph.adaptation.impute import graph_diffuse_impute
from koopman_graph.adaptation.kalman import FilterResult, SmootherMoments
from koopman_graph.baselines._graph_lift import DictionaryLift
from koopman_graph.baselines.noise import NoiseLevels
from koopman_graph.data import GraphSnapshotSequence, resolve_pair_delta_t
from koopman_graph.data.construction import use_learned_graph
from koopman_graph.data.delay_windows import apply_observation_mask_to_features
from koopman_graph.graph_utils import propagate_latent, snapshot_edge_weight
from koopman_graph.nn.predicted_topology import recursive_training_enabled
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GlobalLocalKoopmanOperator,
    GraphKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.operators._kinds import KindGraphOperator
from koopman_graph.operators.global_local import stack_latent_window
from koopman_graph.operators.stochastic import suspend_process_noise
from koopman_graph.protocols import ModeShapeModel

ObservationModel = Literal["latent_encode", "decoder_jacobian"]

#: Operators with a step x -> A x + b in which A does not depend on x.
_LINEAR_OPERATORS = (
    GraphKoopmanOperator,
    ContinuousGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    KoopmanOperator,
    KindGraphOperator,
)
#: Variance of the constant observable. It is 1 exactly, whatever the unit of the data,
#: but covariances with an exact zero could not be inverted.
_KNOWN = 1e-30
#: Smallest noise relative to the typical movement, for models that fit without error.
_LEAST_NOISE = 1e-6


def _cpu_weight(snapshot: Data) -> Tensor | None:
    """Return the edge weights of a snapshot for a model on the CPU.

    Parameters
    ----------
    snapshot : Data
        The snapshot.

    Returns
    -------
    Tensor or None
        Weights in double precision.
    """
    weight = snapshot_edge_weight(snapshot)
    return None if weight is None else weight.detach().cpu().double()


@dataclass(frozen=True)
class _ForwardPass:
    """Results of one forward filter pass over flattened states.

    Attributes
    ----------
    means, covs : Tensor
        Filtered means and covariances.
    pred_means, pred_covs : Tensor
        Means and covariances predicted one step ahead.
    transitions : list of Tensor
        Transition matrix of each step.
    """

    means: Tensor
    covs: Tensor
    pred_means: Tensor
    pred_covs: Tensor
    transitions: list[Tensor]


def _filter_dtype(device: torch.device, dtype: torch.dtype) -> torch.dtype:
    """Return the data type used for covariance calculations.

    Parameters
    ----------
    device : torch.device
        Device of the calculation.
    dtype : torch.dtype
        Data type of the model.

    Returns
    -------
    torch.dtype
        ``float64``, or ``float32`` on Apple GPUs, which do not support it.
    """
    return dtype if device.type == "mps" else torch.float64


def _as_bool_mask(mask: Tensor | None, num_nodes: int) -> Tensor:
    """Return a boolean mask with one entry per node.

    Parameters
    ----------
    mask : Tensor or None
        ``True`` for observed nodes. ``None`` means that all are observed.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        Mask with shape ``(num_nodes,)``.
    """
    if mask is None:
        return torch.ones(num_nodes, dtype=torch.bool)
    return mask.bool()


class KoopmanObserver:
    """Estimate the latent state of all nodes from incomplete readings.

    The operator predicts the next latent state, and each new reading corrects the
    prediction (Kalman filter). Because the filter uses the dynamics and the coupling
    between nodes, it can estimate nodes that do not report. When no node reports, the
    prediction is used alone and the uncertainty grows until the next reading.

    For per-node, continuous, and graph operators the step is linear: ``z_{t+1} = z_t @
    K.T`` per node, or ``A = I_N ⊗ K`` for the flattened state, and the assembled
    network matrix for a graph operator. Operators that depend on the state, such as
    switched and mixture operators, are linearized at the current estimate, as in an
    extended Kalman filter.

    Readings are node features, while the state is latent. ``observation_model`` sets
    how the two are connected:

    ``"latent_encode"`` (default)
        Encode the readings and treat the result as a noisy measurement of the latent
        state of the observed nodes. Fast. Missing readings are set to zero, or filled
        from neighbors, before encoding, so an encoder that mixes nodes passes some of
        that error on.

    ``"decoder_jacobian"``
        Compare the readings with the decoded prediction and linearize the decoder at
        that point. Uses only observed readings, but computes a Jacobian with ``(N d) (N
        F)`` entries per step and is accurate only near the prediction.

    The state of a :class:`~koopman_graph.baselines.GraphDMDBaseline` contains the
    reading itself. With the dictionaries ``"linear"`` and ``"affine"`` the estimates
    are the exact conditional means of the model, also with delays: stored older
    readings and the constant are not measured again. Products and other functions are
    measured with the uncertainty that the noise of the reading gives them, but only
    without delays. With delays they are predicted only, which works poorly for nodes
    that do not report, so prefer ``"affine"`` there.

    A neural model with delays encodes the whole window. With ``"latent_encode"``
    successive measurements then share readings, which makes the uncertainty somewhat
    too small, and the first ``n_delays - 1`` readings only fill the window.
    ``"decoder_jacobian"`` uses each reading once. Readings that are missing in a window
    are replaced by their estimates.

    Notes
    -----
    The covariances depend on the noise levels. A
    :class:`~koopman_graph.baselines.GraphDMDBaseline` has estimated them from its
    training data, and the observer uses these unless you pass your own. For other
    models you have to supply them: the defaults know nothing about your data, and with
    wrong ones the estimates can be worse than the readings. The noise scale learned by
    stochastic operators is not used.

    If the fit could not tell the noise of the readings from other disturbances, for
    example because the model has more delays than needed, the observer warns. It then
    takes readings for exact, so it only helps with missing ones. Pass
    ``observation_noise`` if you know how noisy the sensors are. Noise that is too weak
    to be seen in the training data counts with its standard error.

    The measurement model is approximate for nonlinear encoders and decoders, so check
    the estimates on readings that you hold out.

    Bilinear control is not supported.

    Examples
    --------
    Estimate all nodes although node 0 never reports:

    >>> import torch
    >>> from koopman_graph import (
    ...     GNNDecoder,
    ...     GNNEncoder,
    ...     GraphKoopmanModel,
    ...     GraphSnapshotSequence,
    ... )
    >>> from koopman_graph.adaptation import KoopmanObserver
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> measured = torch.ones(10, 3, dtype=torch.bool)
    >>> measured[:, 0] = False
    >>> sequence = GraphSnapshotSequence.from_arrays(
    ...     torch.randn(10, 3, 1), edge_index, observation_masks=measured
    ... )
    >>> _ = torch.manual_seed(0)
    >>> model = GraphKoopmanModel(
    ...     GNNEncoder(1, 8, 4), GNNDecoder(4, 8, 1), latent_dim=4, time_step=0.1
    ... )
    >>> result = KoopmanObserver(model).filter(sequence)
    >>> result.latents.shape
    torch.Size([10, 3, 4])
    """

    def __init__(
        self,
        model: ModeShapeModel,
        *,
        process_noise: float | None = None,
        observation_noise: float | None = None,
        observation_model: ObservationModel = "latent_encode",
        graph_diffusion_warm_start: bool = False,
        diffusion_iterations: int = 8,
        initial_covariance: float | None = None,
    ) -> None:
        """Check and store the settings.

        Parameters
        ----------
        model : ModeShapeModel
            Fitted model.
        process_noise : float or None, optional
            Variance ``q`` added to each latent coordinate per ``time_step`` of the
            model, except to stored older readings and the constant of a dictionary.
            Continuous models use ``q Δt / time_step`` for a step of length ``Δt``.
            A larger value trusts the readings more. ``None`` (default) uses what the
            fit of a ``GraphDMDBaseline`` has found, for each channel and with the part
            that is common to all nodes, and ``1e-3`` for other models, including those
            saved by version 0.20 or earlier.
        observation_noise : float or None, optional
            Variance ``r`` of each measured entry. A larger value trusts the prediction
            more. ``None`` (default) uses what the fit of a ``GraphDMDBaseline`` has
            found for each channel, and ``1e-2`` for other models.
        observation_model : {"latent_encode", "decoder_jacobian"}, optional
            How readings are compared with the state. Default is ``"latent_encode"``.
        graph_diffusion_warm_start : bool, optional
            Fill missing readings with averages over neighbors before encoding. With
            ``"decoder_jacobian"``, or for models with delays, this affects only the
            first state. ``False``
            (default) sets them to zero.
        diffusion_iterations : int, optional
            Number of averaging sweeps. Default is ``8``.
        initial_covariance : float or None, optional
            Variance ``p_0`` of the first state estimate. ``None`` (default) means ten
            times the variance of the training data for a ``GraphDMDBaseline`` with
            known noise levels, and ``1.0`` for other models.

        Raises
        ------
        ValueError
            If a variance is not positive, ``observation_model`` is unknown, or the
            model has bilinear control or predicts its edges in every step
            (``recursive_training=True``).
        """
        if process_noise is not None and process_noise <= 0.0:
            msg = f"process_noise must be positive, got {process_noise}"
            raise ValueError(msg)
        if observation_noise is not None and observation_noise <= 0.0:
            msg = f"observation_noise must be positive, got {observation_noise}"
            raise ValueError(msg)
        if initial_covariance is not None and initial_covariance <= 0.0:
            msg = f"initial_covariance must be positive, got {initial_covariance}"
            raise ValueError(msg)
        if observation_model not in {"latent_encode", "decoder_jacobian"}:
            msg = (
                "observation_model must be 'latent_encode' or "
                f"'decoder_jacobian', got {observation_model!r}"
            )
            raise ValueError(msg)
        if getattr(model, "control_mode", "additive") == "bilinear":
            msg = (
                "KoopmanObserver does not support bilinear control_mode; "
                "use additive control or an uncontrolled model"
            )
            raise ValueError(msg)

        if recursive_training_enabled(model):
            msg = (
                "KoopmanObserver does not support graph_dynamics with "
                "recursive_training=True, where every step predicts its own edges"
            )
            raise ValueError(msg)

        self.model = model
        self._levels: NoiseLevels | None = getattr(model, "_noise", None)
        if self._levels is None:
            process_noise = 1e-3 if process_noise is None else process_noise
            observation_noise = 1e-2 if observation_noise is None else observation_noise
            initial_covariance = (
                1.0 if initial_covariance is None else initial_covariance
            )
        elif observation_noise is None and self._levels.problem is not None:
            warnings.warn(
                "The fit could not tell the noise of the readings from other "
                f"disturbances: {self._levels.problem}. The observer then takes the "
                "readings for exact. Pass observation_noise=... with the variance of "
                "their noise if you know it.",
                UserWarning,
                stacklevel=2,
            )
        self.process_noise = None if process_noise is None else float(process_noise)
        self.observation_noise = (
            None if observation_noise is None else float(observation_noise)
        )
        self.observation_model: ObservationModel = observation_model
        self.graph_diffusion_warm_start = bool(graph_diffusion_warm_start)
        self.diffusion_iterations = int(diffusion_iterations)
        self.initial_covariance = (
            None if initial_covariance is None else float(initial_covariance)
        )
        self._delays = int(getattr(model, "n_delays", 1))

    def filter(self, sequence: GraphSnapshotSequence) -> FilterResult:
        """Estimate each state from the readings up to that time.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots. ``observation_masks`` marks the nodes that report.

        Returns
        -------
        FilterResult
            Means and covariances of the latent states.
        """
        sequence, graphs = self._prepare(sequence)
        with evaluation_mode(self.model):
            forward = self._forward_filter(sequence, graphs)
        dtype = next(self.model.parameters()).dtype
        return FilterResult(
            latents=self._node_view(forward.means, sequence).to(dtype=dtype),
            covariances=forward.covs.to(dtype=dtype),
        )

    def smooth(self, sequence: GraphSnapshotSequence) -> FilterResult:
        """Estimate each state from all readings, earlier and later.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots. ``observation_masks`` marks the nodes that report.

        Returns
        -------
        FilterResult
            Means and covariances of the latent states.
        """
        moments = self.smooth_moments(sequence)
        return FilterResult(
            latents=moments.latents,
            covariances=moments.covariances,
        )

    def smooth_moments(self, sequence: GraphSnapshotSequence) -> SmootherMoments:
        """Smooth the states and return covariances between consecutive times.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots. ``observation_masks`` marks the nodes that report.

        Returns
        -------
        SmootherMoments
            Means, covariances, and ``Cov(x_{t+1}, x_t)``.

        Notes
        -----
        For operators that depend on the state, the transitions are the linearizations
        of the forward pass.
        """
        sequence, graphs = self._prepare(sequence)
        with evaluation_mode(self.model):
            forward = self._forward_filter(sequence, graphs)
        sm_means = forward.means.clone()
        sm_covs = forward.covs.clone()
        t_steps, state_dim = sm_means.shape
        cross = sm_covs.new_zeros(max(t_steps - 1, 0), state_dim, state_dim)
        for t in range(t_steps - 2, -1, -1):
            a_mat = forward.transitions[t]
            gain = torch.linalg.solve(
                forward.pred_covs[t + 1], a_mat @ forward.covs[t]
            ).T
            sm_means[t] = forward.means[t] + gain @ (
                sm_means[t + 1] - forward.pred_means[t + 1]
            )
            updated = (
                forward.covs[t]
                + gain @ (sm_covs[t + 1] - forward.pred_covs[t + 1]) @ gain.T
            )
            sm_covs[t] = 0.5 * (updated + updated.T)
            cross[t] = sm_covs[t + 1] @ gain.T
        dtype = next(self.model.parameters()).dtype
        return SmootherMoments(
            latents=self._node_view(sm_means, sequence).to(dtype=dtype),
            covariances=sm_covs.to(dtype=dtype),
            cross_covariances=cross.to(dtype=dtype),
        )

    def _prepare(
        self, sequence: GraphSnapshotSequence
    ) -> tuple[GraphSnapshotSequence, GraphSnapshotSequence]:
        """Move a sequence to the device of the model and add the model's own graph.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots.

        Returns
        -------
        tuple of GraphSnapshotSequence
            Snapshots on the device of the model, for the encoder, and the same with the
            edges for the step and the decoder. The two differ only if the model learns
            its graph.
        """
        from koopman_graph.training.device import sequence_to_device

        device = next(self.model.parameters()).device
        if sequence[0].x.device != device:
            sequence = sequence_to_device(sequence, device)  # type: ignore[assignment]
        with torch.no_grad():
            return sequence, use_learned_graph(self.model, sequence)

    def _node_view(self, flat: Tensor, sequence: GraphSnapshotSequence) -> Tensor:
        """Reshape flattened states to one row per node.

        Parameters
        ----------
        flat : Tensor
            States with shape ``(T, N d)``.
        sequence : GraphSnapshotSequence
            Sequence that sets the number of nodes.

        Returns
        -------
        Tensor
            States with shape ``(T, N, d)``.
        """
        return flat.reshape(-1, sequence.num_nodes, self.model.latent_dim)

    def impute(
        self,
        sequence: GraphSnapshotSequence,
        *,
        use_smoother: bool = True,
    ) -> GraphSnapshotSequence:
        """Fill in missing node features from the estimated states.

        Observed features are kept. Missing ones are replaced by the decoded estimate.
        Without ``observation_masks`` all features are replaced, which smooths them.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots with ``observation_masks``.
        use_smoother : bool, optional
            Use :meth:`smooth` (default), which also uses later readings. ``False`` uses
            :meth:`filter`.

        Returns
        -------
        GraphSnapshotSequence
            Copy of the sequence with filled features. It keeps the original
            ``observation_masks``, so you can tell which values were filled in.
        """
        result = self.smooth(sequence) if use_smoother else self.filter(sequence)
        _, graphs = self._prepare(sequence)
        snapshots: list[Data] = []
        for t, snap in enumerate(sequence):
            edge_index = snap.edge_index
            edge_weight = snapshot_edge_weight(snap)
            graph = graphs[t]
            with evaluation_mode(self.model), torch.no_grad():
                x_hat = self.model.decoder(
                    result.latents[t], graph.edge_index, snapshot_edge_weight(graph)
                ).to(snap.x.device)
            x_out = snap.x.clone()
            if sequence.has_observation_masks:
                mask = sequence.observation_mask_at(t)
                x_out = torch.where(mask.unsqueeze(1), x_out, x_hat)
            else:
                x_out = x_hat
            data = Data(x=x_out, edge_index=edge_index)
            if edge_weight is not None:
                data.edge_weight = edge_weight
            snapshots.append(data)
        return GraphSnapshotSequence(
            snapshots,
            allow_dynamic_topology=sequence.allow_dynamic_topology,
            control_inputs=(
                None
                if sequence.control_inputs is None
                else sequence.control_inputs.clone()
            ),
            timestamps=(
                None if sequence.timestamps is None else sequence.timestamps.clone()
            ),
            parameter_trajectory=(
                None
                if sequence.parameter_trajectory is None
                else sequence.parameter_trajectory.clone()
            ),
            observation_masks=(
                None
                if sequence.observation_masks is None
                else sequence.observation_masks.clone()
            ),
            presence_masks=(
                None
                if sequence.presence_masks is None
                else sequence.presence_masks.clone()
            ),
            entity_ids=sequence.entity_ids,
            allow_node_churn=sequence.allow_node_churn,
        )

    def _forward_filter(
        self, sequence: GraphSnapshotSequence, graphs: GraphSnapshotSequence
    ) -> _ForwardPass:
        """Run the filter once and keep what the smoother needs.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        graphs : GraphSnapshotSequence
            The same snapshots with the edges for the step and the decoder.

        Returns
        -------
        _ForwardPass
            Means and covariances of the flattened states.
        """
        device = next(self.model.parameters()).device
        model_dtype = next(self.model.parameters()).dtype
        dtype = _filter_dtype(device, model_dtype)
        state_dim = sequence.num_nodes * self.model.latent_dim
        t_steps = len(sequence)
        eye = torch.eye(state_dim, dtype=dtype, device=device)
        # Readings that are stored in the state, and the constant, do not change by
        # themselves. The constant is known from the start.
        _, stored, constant = self._sources()
        drift = self._disturbance(sequence, stored).to(dtype=dtype, device=device)
        fixed = constant.repeat(sequence.num_nodes).to(device)
        if self.initial_covariance is None:
            spread = self.model._sizes["spread"][: self.model.latent_dim]
            doubt = (10.0 * spread.square()).clamp_min(_KNOWN)
            doubt = doubt.repeat(sequence.num_nodes).to(dtype=dtype, device=device)
        else:
            doubt = torch.full(
                (state_dim,), self.initial_covariance, dtype=dtype, device=device
            )
        doubt[fixed] = _KNOWN
        readings: list[Tensor] = []

        transitions: list[Tensor] = []
        biases: list[Tensor] = []
        if self._has_linear_process:
            transitions = self._transition_matrices(graphs, dtype=dtype)
            biases = self._control_biases(
                graphs, state_dim=state_dim, device=device, dtype=model_dtype
            )
        noise_scales = self._process_noise_scales(sequence)

        means = torch.empty(t_steps, state_dim, dtype=dtype, device=device)
        covs = torch.empty(t_steps, state_dim, state_dim, dtype=dtype, device=device)
        pred_means = torch.empty_like(means)
        pred_covs = torch.empty_like(covs)

        x_pred = self._initial_state(sequence, device=device, dtype=model_dtype).to(
            dtype=dtype
        )
        p_pred = torch.diag(doubt)
        for t in range(t_steps):
            if t > 0:
                if self._has_linear_process:
                    x_pred = transitions[t - 1] @ means[t - 1] + biases[t - 1].to(dtype)
                else:
                    x_pred, a_mat = self._linearized_step(
                        graphs, t - 1, means[:t], dtype=model_dtype
                    )
                    transitions.append(a_mat)
                a_mat = transitions[t - 1]
                p_pred = a_mat @ covs[t - 1] @ a_mat.T + noise_scales[t - 1] * drift
            pred_means[t] = x_pred
            pred_covs[t] = p_pred
            if not self._has_measurement(sequence, t):
                # No reading: the prediction is the estimate.
                means[t] = x_pred
                covs[t] = p_pred
                self._store_reading(readings, sequence, graphs, t, means[t])
                continue

            innov, h_mat, r_mat = self._measurement(
                sequence,
                graphs,
                t,
                x_pred,
                device=device,
                dtype=model_dtype,
                readings=readings,
            )
            innov_cov = h_mat @ p_pred @ h_mat.T + r_mat
            # Solve H P for gain = P H^T S^{-1} via S^{-1} (H P).
            gain = torch.linalg.solve(innov_cov, h_mat @ p_pred).T
            means[t] = x_pred + gain @ innov
            # The Joseph form keeps the covariance positive semidefinite.
            residual_map = eye - gain @ h_mat
            p_filt = residual_map @ p_pred @ residual_map.T + gain @ r_mat @ gain.T
            covs[t] = 0.5 * (p_filt + p_filt.T)
            self._store_reading(readings, sequence, graphs, t, means[t])

        return _ForwardPass(
            means=means,
            covs=covs,
            pred_means=pred_means,
            pred_covs=pred_covs,
            transitions=transitions,
        )

    def _disturbance(self, sequence: GraphSnapshotSequence, stored: Tensor) -> Tensor:
        """Return the covariance of the disturbances of one step.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        stored : Tensor
            Which latent coordinates do not change by themselves, with shape ``(d,)``.

        Returns
        -------
        Tensor
            Matrix with shape ``(N d, N d)``. With one noise level for all coordinates
            it is that of unit noise, which :meth:`_process_noise_scales` multiplies.
        """
        nodes = sequence.num_nodes
        moving = (~stored).double()
        if self.process_noise is not None:
            return torch.diag(moving.repeat(nodes))
        assert self._levels is not None
        koopman = self.model.koopman
        kind = torch.zeros(nodes, dtype=torch.long)
        if isinstance(koopman, KindGraphOperator):
            kind = koopman.rows_of(sequence[0], nodes)
        # A little more than nothing, so that all matrices can be inverted.
        least = (_LEAST_NOISE * self.model._sizes["movement"][: len(moving)]).square()
        own = self._levels.process + torch.diag(least * moving)
        return replace(self._levels, process=own).between_nodes(kind)

    def _reading_variances(self, channels: int) -> Tensor:
        """Return the variance of the noise of each measured channel.

        Parameters
        ----------
        channels : int
            Number of channels.

        Returns
        -------
        Tensor
            Variances with shape ``(F,)``.
        """
        if self.observation_noise is not None:
            return torch.full((channels,), self.observation_noise, dtype=torch.float64)
        assert self._levels is not None
        least = (_LEAST_NOISE * self.model._sizes["movement"][:channels]).square()
        likely = self._levels.likely_measurement()
        return torch.maximum(likely, least.clamp_min(_KNOWN))

    def _sources(self) -> tuple[Tensor, Tensor, Tensor]:
        """Tell which latent coordinates are measured, stored, and constant.

        Returns
        -------
        tuple of Tensor
            Boolean masks with shape ``(d,)``: coordinates to compare with a reading,
            coordinates without a change of their own, and the constant one.
        """
        width = self.model.latent_dim
        encoder = self.model.encoder
        constant = torch.zeros(width, dtype=torch.bool)
        if not isinstance(encoder, DictionaryLift):
            return ~constant, constant, constant
        measured, stored = encoder.sources(self.model.in_channels, width)
        constant[-1] = encoder.has_constant
        return measured, stored, constant

    def _has_measurement(self, sequence: GraphSnapshotSequence, t: int) -> bool:
        """Return whether the readings at one time can correct the prediction.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        t : int
            Index of the snapshot.

        Returns
        -------
        bool
            ``False`` if no node reports, or a neural encoder still lacks a part of its
            first window.
        """
        if sequence.has_observation_masks and not bool(
            sequence.observation_mask_at(t).any()
        ):
            return False
        return (
            t >= self._delays - 1
            or self.observation_model == "decoder_jacobian"
            or isinstance(self.model.encoder, DictionaryLift)
        )

    def _store_reading(
        self,
        readings: list[Tensor],
        sequence: GraphSnapshotSequence,
        graphs: GraphSnapshotSequence,
        t: int,
        state: Tensor,
    ) -> None:
        """Keep the readings at one time for later windows.

        Parameters
        ----------
        readings : list of Tensor
            Earlier readings, extended in place. Unused without delays.
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        graphs : GraphSnapshotSequence
            The same snapshots with the edges for the decoder.
        t : int
            Index of the snapshot.
        state : Tensor
            Estimated state with shape ``(N d,)``, for nodes that do not report.
        """
        if self._delays == 1:
            return
        readings.append(self._completed(sequence, graphs, t, state))
        del readings[: -(self._delays - 1)]

    def _completed(
        self,
        sequence: GraphSnapshotSequence,
        graphs: GraphSnapshotSequence,
        t: int,
        state: Tensor,
    ) -> Tensor:
        """Return the readings at one time with estimates in place of missing ones.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        graphs : GraphSnapshotSequence
            The same snapshots with the edges for the decoder.
        t : int
            Index of the snapshot.
        state : Tensor
            State from which to estimate, with shape ``(N d,)``.

        Returns
        -------
        Tensor
            Readings with shape ``(N, F)``.
        """
        snap, graph = sequence[t], graphs[t]
        dtype = next(self.model.parameters()).dtype
        values = snap.x.to(device=state.device, dtype=dtype)
        if not sequence.has_observation_masks:
            return values
        weight = snapshot_edge_weight(graph)
        with torch.no_grad():
            estimate = self.model.decoder(
                state.to(dtype).reshape(sequence.num_nodes, -1),
                graph.edge_index.to(state.device),
                None if weight is None else weight.to(values),
            )
        mask = sequence.observation_mask_at(t).to(state.device)
        return torch.where(mask[:, None], values, estimate.to(values))

    @property
    def _has_linear_process(self) -> bool:
        """Return whether the operator step is linear in the state.

        Returns
        -------
        bool
            ``True`` for built-in per-node, continuous, and graph operators.
        """
        return isinstance(self.model.koopman, _LINEAR_OPERATORS)

    def _process_noise_scales(self, sequence: GraphSnapshotSequence) -> list[float]:
        """Return the process-noise variance of each step.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.

        Returns
        -------
        list of float
            One variance per step, scaled by ``Δt / time_step`` for continuous models.
        """
        count = len(sequence) - 1
        if self.process_noise is None:
            return [1.0] * count
        continuous = isinstance(self.model.koopman, ContinuousKoopmanOperator) or bool(
            getattr(self.model, "is_continuous", False)
        )
        if not continuous:
            return [self.process_noise] * count
        step = float(self.model.time_step)
        return [
            self.process_noise
            * float(resolve_pair_delta_t(sequence, t, default_time_step=step))
            / step
            for t in range(count)
        ]

    def _transition_matrices(
        self,
        sequence: GraphSnapshotSequence,
        *,
        dtype: torch.dtype | None = None,
    ) -> list[Tensor]:
        """Return the transition matrix of each step for linear operators.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots. Graph and time step may change from step to step.
        dtype : torch.dtype or None, optional
            Data type of the result. ``None`` uses that of the model.

        Returns
        -------
        list of Tensor
            One matrix with shape ``(N d, N d)`` per step.

        Raises
        ------
        TypeError
            If the step depends on the state.
        """
        koopman = self.model.koopman
        n_nodes = sequence.num_nodes
        parameter = next(self.model.parameters())
        device = parameter.device
        dtype = parameter.dtype if dtype is None else dtype
        identity = torch.eye(n_nodes, dtype=dtype, device=device)
        matrices: list[Tensor] = []
        for t in range(len(sequence) - 1):
            # Use the graph after the step, as in training and forecasts.
            snap = sequence[t + 1]
            if isinstance(koopman, KindGraphOperator):
                a_mat = koopman.bind(snap).effective_matrix(
                    snap.edge_index.cpu(), n_nodes, edge_weight=_cpu_weight(snap)
                )
            elif isinstance(koopman, GraphKoopmanOperator):
                a_mat = koopman.effective_matrix(
                    snap.edge_index,
                    n_nodes,
                    edge_weight=snapshot_edge_weight(snap),
                ).detach()
            elif isinstance(koopman, ContinuousGraphKoopmanOperator):
                delta = resolve_pair_delta_t(
                    sequence,
                    t,
                    default_time_step=float(self.model.time_step),
                )
                weight = snapshot_edge_weight(snap)
                if koopman.sparsity == "block_diagonal":
                    # In this mode a step ignores the neighbors.
                    generator = koopman.L_self.detach().to(device=device, dtype=dtype)
                    phi = _linalg.matrix_exp(generator * float(delta))
                    a_mat = torch.kron(identity, phi)
                else:
                    a_mat = koopman.transition_matrix(
                        float(delta),
                        snap.edge_index,
                        n_nodes,
                        edge_weight=None if weight is None else weight.to(parameter),
                    ).detach()
            elif isinstance(koopman, ContinuousKoopmanOperator):
                delta = resolve_pair_delta_t(
                    sequence,
                    t,
                    default_time_step=float(self.model.time_step),
                )
                generator = koopman.L.detach().to(device=device, dtype=dtype)
                phi = _linalg.matrix_exp(generator * float(delta))
                a_mat = torch.kron(identity, phi)
            elif isinstance(koopman, KoopmanOperator):
                k_mat = koopman.matrix.detach().to(device=device, dtype=dtype)
                a_mat = torch.kron(identity, k_mat)
            else:
                msg = (
                    f"{type(koopman).__name__} has no state-independent "
                    "transition matrix"
                )
                raise TypeError(msg)
            matrices.append(a_mat.to(device=device, dtype=dtype))
        return matrices

    def _advance_mean(
        self,
        sequence: GraphSnapshotSequence,
        t: int,
        z: Tensor,
        *,
        history: Tensor | None = None,
    ) -> Tensor:
        """Advance the state by one step without noise.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots that supply graph, control, time step, and regime.
        t : int
            Index of the snapshot before the step.
        z : Tensor
            Latent states with shape ``(N, d)``.
        history : Tensor or None, optional
            Earlier estimates with shape ``(k, N, d)``, oldest first, for global/local
            operators.

        Returns
        -------
        Tensor
            Next latent state with shape ``(N, d)``.
        """
        koopman = self.model.koopman
        # Use the graph after the step, as in training and forecasts.
        snap = sequence[t + 1]
        controlled = sequence.control_inputs is not None and self.model.control_dim > 0
        if isinstance(koopman, KindGraphOperator):
            control = None
            if controlled:
                control = sequence.control_at(t).to(z)
                control = control.expand(len(z), -1)
            return koopman.bind(snap)(
                z, snap.edge_index.cpu(), _cpu_weight(snap), control=control
            )
        window = None
        if isinstance(koopman, GlobalLocalKoopmanOperator):
            window = stack_latent_window(
                [] if history is None else list(history),
                window=koopman.local_window,
                current=z,
            )
        regimes = sequence.parameter_trajectory
        with suspend_process_noise(koopman):
            return propagate_latent(
                koopman,
                z,
                control=sequence.control_at(t).to(z) if controlled else None,
                delta_t=resolve_pair_delta_t(
                    sequence,
                    t,
                    default_time_step=float(self.model.time_step),
                ),
                default_delta_t=self.model.time_step,
                edge_index=snap.edge_index,
                edge_weight=snapshot_edge_weight(snap),
                latent_window=window,
                parameters=None if regimes is None else regimes[t],
            )

    def _linearized_step(
        self,
        sequence: GraphSnapshotSequence,
        t: int,
        filtered: Tensor,
        *,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        """Advance a state-dependent operator and linearize it.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        t : int
            Index of the snapshot before the step.
        filtered : Tensor
            Filtered means up to time ``t``, shape ``(t + 1, N d)``.
        dtype : torch.dtype
            Data type of the model.

        Returns
        -------
        tuple of Tensor
            Predicted flattened mean, and the Jacobian at the current estimate. Earlier
            states are treated as known.
        """
        states = self._node_view(filtered, sequence).to(dtype=dtype)
        history = states[:-1]
        base = states[-1].clone().requires_grad_(True)
        with torch.enable_grad():
            advanced = self._advance_mean(sequence, t, base, history=history)
        mean = advanced.detach().reshape(-1).to(dtype=filtered.dtype)
        if not advanced.requires_grad:
            jacobian = self._finite_diff_transition(
                sequence,
                t,
                device=filtered.device,
                dtype=dtype,
                base=states[-1],
                history=history,
            )
            return mean, jacobian.to(dtype=filtered.dtype)
        rows = [
            torch.autograd.grad(entry, base, retain_graph=True)[0].reshape(-1)
            for entry in advanced.reshape(-1)
        ]
        return mean, torch.stack(rows, dim=0).to(dtype=filtered.dtype)

    def _finite_diff_transition(
        self,
        sequence: GraphSnapshotSequence,
        t: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        base: Tensor | None = None,
        history: Tensor | None = None,
    ) -> Tensor:
        """Approximate the transition matrix by central differences.

        Used only when automatic differentiation of ``advance`` fails.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        t : int
            Index of the snapshot before the step.
        device : torch.device
            Device of the calculation.
        dtype : torch.dtype
            Data type of the calculation.
        base : Tensor or None, optional
            State ``(N, d)`` at which to linearize. ``None`` uses zero.
        history : Tensor or None, optional
            Earlier estimates for global/local operators.

        Returns
        -------
        Tensor
            Matrix with shape ``(N d, N d)``.
        """
        n_nodes = sequence.num_nodes
        d = self.model.latent_dim
        if base is None:
            base = torch.zeros(n_nodes, d, dtype=dtype, device=device)
        # Cube root of machine epsilon balances truncation and roundoff.
        eps = torch.finfo(dtype).eps ** (1.0 / 3.0) * max(1.0, float(base.abs().max()))
        columns: list[Tensor] = []
        with torch.no_grad():
            for j in range(n_nodes * d):
                delta = torch.zeros(n_nodes * d, dtype=dtype, device=device)
                delta[j] = eps
                shift = delta.reshape(n_nodes, d)
                plus = self._advance_mean(sequence, t, base + shift, history=history)
                minus = self._advance_mean(sequence, t, base - shift, history=history)
                columns.append((plus - minus).reshape(-1) / (2.0 * eps))
        return torch.stack(columns, dim=1)

    def _control_biases(
        self,
        sequence: GraphSnapshotSequence,
        *,
        state_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[Tensor]:
        """Return the control contribution to each step.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots that may have controls.
        state_dim : int
            Length ``N * d`` of the flattened state.
        device : torch.device
            Device of the calculation.
        dtype : torch.dtype
            Data type of the calculation.

        Returns
        -------
        list of Tensor
            One vector with shape ``(state_dim,)`` per step.
        """
        biases: list[Tensor] = []
        n_nodes = sequence.num_nodes
        d = self.model.latent_dim
        for t in range(len(sequence) - 1):
            if sequence.control_inputs is None or self.model.control_dim == 0:
                biases.append(torch.zeros(state_dim, dtype=dtype, device=device))
                continue
            z0 = torch.zeros(n_nodes, d, dtype=dtype, device=device)
            with torch.no_grad():
                z1 = self._advance_mean(sequence, t, z0)
            biases.append(z1.reshape(-1))
        return biases

    def _initial_state(
        self,
        sequence: GraphSnapshotSequence,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Encode the first snapshot.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        device : torch.device
            Device of the calculation.
        dtype : torch.dtype
            Data type of the calculation.

        Returns
        -------
        Tensor
            Mean of the first state with shape ``(N d,)``.
        """
        snap = sequence[0]
        mask = (
            sequence.observation_mask_at(0)
            if sequence.has_observation_masks
            else torch.ones(sequence.num_nodes, dtype=torch.bool, device=device)
        )
        x = self._prepare_features(snap.x.to(device=device, dtype=dtype), mask, snap)
        center = None
        if self.initial_covariance is None and not self.graph_diffusion_warm_start:
            center = self.model._sizes.get("center")
        if center is not None and not bool(mask.all()):
            # The doubt about the start is that around a usual value, so begin there.
            known = mask.to(device)
            usual = center[: x.shape[-1]].to(x)
            if bool(known.any()):
                usual = x[known].mean(dim=0)
            x = torch.where(known[:, None], x, usual)
        if self._delays > 1:
            x = self._window([], x)
        with torch.no_grad():
            z = self.model.encode(self._with_features(snap, x))
        return z.reshape(-1).to(device=device, dtype=dtype)

    def _window(self, readings: list[Tensor], newest: Tensor) -> Tensor:
        """Stack readings for the encoder of a model with delays.

        Parameters
        ----------
        readings : list of Tensor
            Earlier readings, oldest first.
        newest : Tensor
            Newest readings with shape ``(N, F)``.

        Returns
        -------
        Tensor
            Window with shape ``(L, N, F)``. Before the start, a neural encoder sees
            zeros, as in training. A dictionary repeats the first reading by itself.
        """
        window = [*readings, newest]
        if not isinstance(self.model.encoder, DictionaryLift):
            missing = self._delays - len(window)
            window = [torch.zeros_like(newest)] * missing + window
        return torch.stack(window)

    @staticmethod
    def _with_features(snap: Data, x: Tensor) -> Data:
        """Copy a snapshot with other node features, on their device.

        Parameters
        ----------
        snap : Data
            Snapshot that supplies the graph and all other fields.
        x : Tensor
            New node features.

        Returns
        -------
        Data
            The copy. ``snap`` is unchanged.
        """
        data = copy.copy(snap)
        data.x = x
        data.num_nodes = x.shape[-2]
        weight = snapshot_edge_weight(snap)
        if weight is not None:
            data.edge_weight = weight.to(dtype=x.dtype)
        return data.to(x.device)

    def _prepare_features(self, x: Tensor, mask: Tensor, snap: Data) -> Tensor:
        """Fill missing rows from neighbors or with zeros.

        Values stored in unobserved rows never reach the encoder.

        Parameters
        ----------
        x : Tensor
            Node features with shape ``(num_nodes, feature_dim)``.
        mask : Tensor
            ``True`` for observed nodes, shape ``(num_nodes,)``.
        snap : Data
            Snapshot that supplies the edges.

        Returns
        -------
        Tensor
            Features for the encoder.
        """
        if self.graph_diffusion_warm_start and not bool(mask.all()):
            return graph_diffuse_impute(
                x,
                mask,
                snap.edge_index,
                iterations=self.diffusion_iterations,
            )
        return apply_observation_mask_to_features(x, mask)

    def _measurement(
        self,
        sequence: GraphSnapshotSequence,
        graphs: GraphSnapshotSequence,
        t: int,
        x_pred: Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
        readings: list[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compare the readings at one time with the predicted state.

        Parameters
        ----------
        sequence : GraphSnapshotSequence
            Snapshots to filter.
        graphs : GraphSnapshotSequence
            The same snapshots with the edges for the decoder.
        t : int
            Index of the snapshot.
        x_pred : Tensor
            Predicted state with shape ``(N d,)``.
        device : torch.device
            Device of the calculation.
        dtype : torch.dtype
            Data type of the model.
        readings : list of Tensor or None, optional
            Earlier readings of the window, for a model with delays.

        Returns
        -------
        tuple of Tensor
            Difference between readings and prediction, observation matrix, and noise
            covariance, for observed rows only.
        """
        work = x_pred.dtype
        snap = sequence[t]
        n_nodes = sequence.num_nodes
        d = self.model.latent_dim
        mask = _as_bool_mask(
            sequence.observation_mask_at(t) if sequence.has_observation_masks else None,
            n_nodes,
        ).to(device=device)

        if self.observation_model == "latent_encode":
            if self._delays > 1:
                newest = self._completed(sequence, graphs, t, x_pred)
                x = self._window(readings or [], newest)
            else:
                x = self._prepare_features(
                    snap.x.to(device=device, dtype=dtype), mask, snap
                )
            with torch.no_grad():
                z_meas = self.model.encode(self._with_features(snap, x))
            innov_full = z_meas.reshape(-1).to(dtype=work) - x_pred
            h_full = torch.eye(n_nodes * d, dtype=work, device=device)
            reading, stored, _ = self._sources()
            encoder = self.model.encoder
            if not isinstance(encoder, DictionaryLift):
                # Every latent coordinate counts as a reading.
                variances = self._reading_variances(1).expand(n_nodes * d)
            elif self._delays == 1:
                # Functions of the reading are measured as well, but less precisely.
                reading = ~stored
                variances = encoder.noise_variances(
                    x.to(dtype=work), self._reading_variances(x.shape[-1]).to(x_pred)
                ).reshape(-1)
            else:
                each = torch.ones(d, dtype=torch.float64)
                each[reading] = self._reading_variances(int(reading.sum()))
                variances = each.repeat(n_nodes)
            measured_rows = mask[:, None] & reading.to(device)
            return self._select_observed(
                innov_full, h_full, measured_rows.reshape(-1), variances.to(x_pred)
            )

        # decoder_jacobian
        feat_dim = int(snap.x.shape[1])
        z_mat = x_pred.detach().to(dtype=dtype).reshape(n_nodes, d)
        z_mat = z_mat.clone().requires_grad_(True)
        edge_index = graphs[t].edge_index.to(device)
        edge_weight = snapshot_edge_weight(graphs[t])
        if edge_weight is not None:
            edge_weight = edge_weight.to(device=device, dtype=dtype)
        with torch.enable_grad():
            x_hat = self.model.decoder(z_mat, edge_index, edge_weight)
        measured = snap.x.to(device=device, dtype=dtype)
        # The difference uses decode(z), not its linearization H z.
        innov_full = (measured - x_hat.detach()).reshape(-1).to(dtype=work)
        # Jacobian of the flattened decoder output with respect to the state.
        flat_pred = x_hat.reshape(-1)
        h_rows: list[Tensor] = []
        for i in range(flat_pred.numel()):
            grads = torch.autograd.grad(
                flat_pred[i],
                z_mat,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if grads is None:
                h_rows.append(torch.zeros(n_nodes * d, dtype=dtype, device=device))
            else:
                h_rows.append(grads.reshape(-1))
        h_full = torch.stack(h_rows, dim=0).to(dtype=work)
        node_expand = mask.repeat_interleave(feat_dim)
        variances = self._reading_variances(feat_dim).repeat(n_nodes).to(x_pred)
        return self._select_observed(innov_full, h_full, node_expand, variances)

    def _select_observed(
        self,
        y_full: Tensor,
        h_full: Tensor,
        observed_rows: Tensor,
        variances: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Keep the observed measurement rows and build their noise covariance.

        Parameters
        ----------
        y_full : Tensor
            Measurements or differences for all rows.
        h_full : Tensor
            Observation matrix for all rows.
        observed_rows : Tensor
            ``True`` for observed rows.
        variances : Tensor or None, optional
            Noise variance of each row. Default is ``observation_noise`` for all.

        Returns
        -------
        tuple of Tensor
            Observed entries, observation matrix, and diagonal noise covariance.

        Raises
        ------
        ValueError
            If no row is observed.
        """
        if not bool(observed_rows.any()):
            msg = "observation mask has no observed entries at this timestep"
            raise ValueError(msg)
        if variances is None:
            variances = self._reading_variances(1).to(y_full).expand(len(y_full))
        y = y_full[observed_rows]
        h_mat = h_full[observed_rows]
        r_mat = torch.diag(variances[observed_rows])
        return y, h_mat, r_mat
