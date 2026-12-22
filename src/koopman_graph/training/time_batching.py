"""Encoding and decoding of a whole trajectory in one call.

On a fixed graph, ``T`` snapshots can be treated as ``T`` separate copies of the graph.
One call on all copies gives the same numbers as ``T`` calls and is several times
faster. :meth:`StaticTopologyBatch.build` lists the conditions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import torch
from torch import Tensor, nn

from koopman_graph.data import GraphSnapshotSequence, SnapshotSequence
from koopman_graph.data.rollout import sequence_rollout_plan
from koopman_graph.nn import (
    GATDecoder,
    GATEncoder,
    GNNDecoder,
    GNNEncoder,
    GraphTransformerDecoder,
    GraphTransformerEncoder,
    SAGEDecoder,
    SAGEEncoder,
)
from koopman_graph.operators import (
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.protocols import TrainableKoopmanModel
from koopman_graph.training.history import LossWeights, TrainingLossBreakdown

__all__ = ["StaticTopologyBatch", "compute_window_batch_loss"]

_ENCODERS = (GNNEncoder, GATEncoder, SAGEEncoder, GraphTransformerEncoder)
_DECODERS = (GNNDecoder, GATDecoder, SAGEDecoder, GraphTransformerDecoder)


@dataclass
class StaticTopologyBatch:
    """Run a model on many snapshots of one graph at once.

    Attributes
    ----------
    model : TrainableKoopmanModel
        Model being trained.
    features : Tensor
        Node features with shape ``(T, N, F)``.
    edge_index : Tensor
        Edges of the graph.
    edge_weight : Tensor or None
        Edge weights of the graph.
    """

    model: TrainableKoopmanModel
    features: Tensor
    edge_index: Tensor
    edge_weight: Tensor | None
    _unions: dict[int, tuple[Tensor, Tensor | None]] = field(default_factory=dict)

    @classmethod
    def build(
        cls, model: TrainableKoopmanModel, sequence: SnapshotSequence
    ) -> StaticTopologyBatch | None:
        """Create the object, or return ``None`` if the snapshots must stay separate.

        It needs a :class:`~koopman_graph.model.GraphKoopmanModel` that is not
        subclassed, with a GCN, GAT, GraphSAGE, or transformer encoder and decoder and a
        per-node or graph operator without node groups, process noise, or
        ``"auxiliary_spectral"``. Physics observables, delays, and learned or predicted
        edges are not supported. The sequence must have one fixed graph and no masks,
        controls, timestamps, parameters, or hyperedges.

        Parameters
        ----------
        model : TrainableKoopmanModel
            Model being trained.
        sequence : SnapshotSequence
            Trajectory or window.

        Returns
        -------
        StaticTopologyBatch or None
            The object, or ``None``.
        """
        from koopman_graph.model import GraphKoopmanModel

        if type(model) is not GraphKoopmanModel or type(sequence) is not (
            GraphSnapshotSequence
        ):
            return None
        plain_model = (
            type(model.encoder) in _ENCODERS
            and type(model.decoder) in _DECODERS
            and model.dynamics_mode in {"discrete", "continuous"}
            and model.n_delays == 1
            and model.physics_lifting_fn is None
            and model.adaptive_topology is None
            and model.graph_dynamics is None
            and _supports_batched_advance(model.koopman)
        )
        plain_data = not (
            sequence.is_dynamic_topology
            or sequence.has_controls
            or sequence.has_timestamps
            or sequence.has_observation_masks
            or sequence.has_presence_masks
            or sequence.has_hyperedges
            or getattr(sequence, "parameter_trajectory", None) is not None
        )
        if not (plain_model and plain_data):
            return None
        return cls(
            model=model,
            features=torch.stack(
                [sequence[t].x for t in range(sequence.num_timesteps)]
            ),
            edge_index=sequence.edge_index,
            edge_weight=sequence.edge_weight,
        )

    def _union(self, copies: int) -> tuple[Tensor, Tensor | None]:
        """Return the edges and weights of several separate copies of the graph.

        Parameters
        ----------
        copies : int
            Number of copies.

        Returns
        -------
        tuple
            Edges and weights.
        """
        if copies not in self._unions:
            num_nodes, num_edges = self.features.shape[1], self.edge_index.shape[1]
            shift = torch.arange(copies, device=self.edge_index.device)
            shift = shift.repeat_interleave(num_edges) * num_nodes
            repeats = (copies,) + (1,) * (
                0 if self.edge_weight is None else self.edge_weight.ndim - 1
            )
            self._unions[copies] = (
                self.edge_index.repeat(1, copies) + shift,
                None if self.edge_weight is None else self.edge_weight.repeat(repeats),
            )
        return self._unions[copies]

    def _message_pass(self, module: nn.Module, values: Tensor) -> Tensor:
        """Apply the encoder or decoder to all snapshots.

        Parameters
        ----------
        module : nn.Module
            Encoder or decoder.
        values : Tensor
            Input with shape ``(K, N, C)``.

        Returns
        -------
        Tensor
            Output with shape ``(K, N, C')``.
        """
        copies, num_nodes = values.shape[:2]
        out = module(values.flatten(0, 1), *self._union(copies))
        return out.unflatten(0, (copies, num_nodes))

    def encode(self) -> Tensor:
        """Encode every snapshot.

        Returns
        -------
        Tensor
            Latent states with shape ``(T, N, d)``.
        """
        return self._message_pass(self.model.encoder, self.features)

    def decode(self, latents: Tensor) -> Tensor:
        """Decode latent states.

        Parameters
        ----------
        latents : Tensor
            Latent states with shape ``(K, N, d)``.

        Returns
        -------
        Tensor
            Features with shape ``(K, N, F)``.
        """
        return self._message_pass(self.model.decoder, latents)

    def advance(self, latents: Tensor) -> Tensor:
        """Advance latent states by one step.

        Parameters
        ----------
        latents : Tensor
            Latent states with shape ``(K, N, d)``.

        Returns
        -------
        Tensor
            The next states, with the same shape.
        """
        koopman = self.model.koopman
        if isinstance(koopman, GraphKoopmanOperator):
            copies, num_nodes = latents.shape[:2]
            advanced = koopman(latents.flatten(0, 1), *self._union(copies))
            return advanced.unflatten(0, (copies, num_nodes))
        if isinstance(koopman, ContinuousKoopmanOperator):
            return koopman.advance(latents, self.model.resolve_delta_t(None))
        return koopman(latents)

    def rollout_loss(
        self, latents: Tensor, *, horizon: int, start_indices: Sequence[int]
    ) -> Tensor:
        """Return the error of multi-step forecasts, averaged over starts and steps.

        Parameters
        ----------
        latents : Tensor
            Encoded trajectory with shape ``(T, N, d)``.
        horizon : int
            Number of steps per forecast.
        start_indices : sequence of int
            Positions of the starting snapshots.

        Returns
        -------
        Tensor
            Mean squared error.

        Raises
        ------
        ValueError
            If ``horizon`` is not positive, ``start_indices`` is empty, or a forecast
            would run past the end.
        """
        num_timesteps = self.features.shape[0]
        if horizon < 1:
            msg = f"horizon must be >= 1, got {horizon}"
            raise ValueError(msg)
        if not start_indices:
            msg = "start_indices must contain at least one origin"
            raise ValueError(msg)
        if min(start_indices) < 0 or max(start_indices) + horizon >= num_timesteps:
            msg = (
                f"sequence too short for rollout from starts={list(start_indices)} "
                f"with horizon={horizon} (num_timesteps={num_timesteps})"
            )
            raise ValueError(msg)
        starts = torch.as_tensor(list(start_indices), device=latents.device)
        state = latents[starts]
        states, targets = [], []
        for step in range(1, horizon + 1):
            state = self.advance(state)
            states.append(state)
            targets.append(self.features[starts + step])
        return nn.functional.mse_loss(
            self.decode(torch.cat(states)), torch.cat(targets)
        )


def _supports_batched_advance(koopman: object) -> bool:
    """Return whether an operator can advance several snapshots at once.

    Parameters
    ----------
    koopman : object
        Operator of the model.

    Returns
    -------
    bool
        ``True`` for per-node and graph operators without node groups.
    """
    if type(koopman) is KoopmanOperator:
        return True
    if type(koopman) is ContinuousKoopmanOperator:
        return koopman.parameterization != "auxiliary_spectral"
    if type(koopman) is GraphKoopmanOperator:
        return not (
            koopman.uses_orbit_selves
            or koopman.auto_orbits
            or koopman.isotypic_symmetry
        )
    return False


_WINDOW_TERMS = frozenset(
    {"reconstruction", "forward", "rollout", "autoencoding", "eigenvalue", "sparsity"}
)


def compute_window_batch_loss(
    model: TrainableKoopmanModel,
    windows: Sequence[SnapshotSequence],
    loss_weights: LossWeights,
    *,
    rollout_horizon: int | None = None,
    rollout_start_indices: Sequence[int] | Literal["tiled"] | None = None,
) -> TrainingLossBreakdown | None:
    """Compute the mean loss of several windows of one graph in one call.

    Equals the mean of :func:`~koopman_graph.training.compute_training_loss` over the
    windows.

    Parameters
    ----------
    model : TrainableKoopmanModel
        Model being trained.
    windows : sequence of SnapshotSequence
        Training windows.
    loss_weights : LossWeights
        Weights of the loss terms.
    rollout_horizon : int or None, optional
        Steps per forecast in the rollout term. ``None`` uses the whole window.
    rollout_start_indices : sequence of int, "tiled", or None, optional
        Where these forecasts start. ``None`` uses the first snapshot.

    Returns
    -------
    TrainingLossBreakdown or None
        Mean loss terms, or ``None`` if the windows must be computed separately. That is
        so for a single window, different graphs or lengths, masks, controls,
        unsupported layers, and terms other than prediction, forward, rollout,
        autoencoding, eigenvalue, and sparsity.

    Raises
    ------
    ValueError
        If a rollout from one of the starting positions does not fit in the windows.
    """
    from koopman_graph.training.extra_objectives import compute_sparsity_loss
    from koopman_graph.training.objectives import (
        clear_operator_caches,
        compute_eigenvalue_regularization_loss,
    )

    active = {
        name
        for name, weight in vars(loss_weights).items()
        if name != "normalize_forward" and weight != 0.0
    }
    if len(windows) < 2 or not active <= _WINDOW_TERMS:
        return None
    parts = [StaticTopologyBatch.build(model, window) for window in windows]
    first = parts[0]
    if first is None or first.features.shape[0] < 2:
        return None
    for part in parts:
        if (
            part is None
            or part.features.shape != first.features.shape
            or not _same_graph(part, first)
        ):
            return None
    clear_operator_caches(model.koopman)
    count, steps = len(parts), first.features.shape[0]
    features = torch.stack([part.features for part in parts if part is not None])
    batch = StaticTopologyBatch(
        model=model,
        features=features.flatten(0, 1),
        edge_index=first.edge_index,
        edge_weight=first.edge_weight,
    )
    zero = features.new_zeros(())
    latents = batch.encode().unflatten(0, (count, steps))
    terms = dict.fromkeys(_WINDOW_TERMS, zero)
    if active & {"reconstruction", "forward"}:
        advanced = batch.advance(latents[:, :-1].flatten(0, 1))
        if "reconstruction" in active:
            terms["reconstruction"] = nn.functional.mse_loss(
                batch.decode(advanced), features[:, 1:].flatten(0, 1)
            )
        if "forward" in active:
            residual = advanced.unflatten(0, (count, steps - 1)) - latents[:, 1:]
            errors = residual.square().mean(dim=(1, 2, 3))
            if loss_weights.normalize_forward:
                errors = errors * variance_ratio(features, latents)
            terms["forward"] = errors.mean()
    if "autoencoding" in active:
        terms["autoencoding"] = nn.functional.mse_loss(
            batch.decode(latents.flatten(0, 1)), batch.features
        )
    if "rollout" in active:
        horizon, starts = sequence_rollout_plan(
            steps, rollout_horizon, rollout_start_indices
        )
        if starts and max(starts) + horizon >= steps:
            msg = (
                f"windows of {steps} snapshots are too short for rollout from "
                f"starts={starts} with horizon={horizon}"
            )
            raise ValueError(msg)
        terms["rollout"] = batch.rollout_loss(
            latents.flatten(0, 1),
            horizon=horizon,
            start_indices=[
                window * steps + start for window in range(count) for start in starts
            ],
        )
    if "eigenvalue" in active:
        terms["eigenvalue"] = compute_eigenvalue_regularization_loss(model, windows[0])
    if "sparsity" in active:
        terms["sparsity"] = compute_sparsity_loss(model, weight=loss_weights.sparsity)
    total = zero
    for name, value in terms.items():
        total = total + getattr(loss_weights, name) * value
    return replace(TrainingLossBreakdown.zeros(features.device), **terms, total=total)


def variance_ratio(features: Tensor, latents: Tensor) -> Tensor:
    """Return ``var(x) / var(z)`` for each window.

    Parameters
    ----------
    features : Tensor
        Features with shape ``(W, T, N, F)``. No gradient flows into them.
    latents : Tensor
        Latent states with shape ``(W, T, N, d)``.

    Returns
    -------
    Tensor
        One ratio per window.
    """
    spread = features.detach().flatten(1, 2).var(dim=1, unbiased=False).mean(dim=-1)
    latent_spread = latents.flatten(1, 2).var(dim=1, unbiased=False).mean(dim=-1)
    floor = (1e-8 * latents.detach().square().mean(dim=(1, 2, 3))).clamp_min(1e-12)
    return spread / torch.maximum(latent_spread, floor)


def _same_graph(left: StaticTopologyBatch, right: StaticTopologyBatch) -> bool:
    """Return whether two objects have the same edges and weights.

    Parameters
    ----------
    left, right : StaticTopologyBatch
        Objects to compare.

    Returns
    -------
    bool
        ``True`` if the graphs are equal.
    """
    if left.edge_index is not right.edge_index and not torch.equal(
        left.edge_index, right.edge_index
    ):
        return False
    if left.edge_weight is None or right.edge_weight is None:
        return left.edge_weight is None and right.edge_weight is None
    return left.edge_weight is right.edge_weight or torch.equal(
        left.edge_weight, right.edge_weight
    )
