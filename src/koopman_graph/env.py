"""A Gymnasium environment in which an agent controls a trained model.

Needs the ``rl`` extra (``pip install koopman-graph[rl]``). Without it, the import
works, and creating an environment raises an ``ImportError``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph.data import GraphSnapshotSequence, HeteroGraphSnapshotSequence
from koopman_graph.data.hetero_layout import stack_typed_features, stacked_latent_numel
from koopman_graph.data.validation import require_no_hyperedges
from koopman_graph.graph_utils import (
    TopologyAtFn,
    advance_and_decode,
    call_topology_at,
    propagate_latent,
    snapshot_edge_weight,
    snapshot_to_device,
)
from koopman_graph.nn.heterogeneous import (
    resolve_multiplex_relation_inputs,
    resolve_typed_relation_inputs,
)
from koopman_graph.nn.predicted_topology import resolve_rollout_topology_at
from koopman_graph.protocols import ModeShapeModel

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - exercised in test_env_requires_gymnasium
    gym = None  # type: ignore[assignment,misc]
    spaces = None  # type: ignore[assignment,misc]

SnapshotLike = Data | HeteroData
RewardFn = Callable[[SnapshotLike, int], float]
ReferenceSequence = GraphSnapshotSequence | HeteroGraphSnapshotSequence

_GYMNASIUM_IMPORT_ERROR = (
    "Gymnasium is required for GraphKoopmanEnv. "
    "Install with: pip install koopman-graph[rl]"
)


def _require_gymnasium() -> tuple[Any, Any]:
    """Return the Gymnasium modules, or explain how to install them.

    Returns
    -------
    tuple
        The modules ``gymnasium`` and ``gymnasium.spaces``.

    Raises
    ------
    ImportError
        If Gymnasium is not installed (``pip install koopman-graph[rl]``).
    """
    if gym is None or spaces is None:
        raise ImportError(_GYMNASIUM_IMPORT_ERROR)
    return gym, spaces


def flatten_latent(z: Tensor) -> np.ndarray:
    """Turn latent states into an observation vector.

    Parameters
    ----------
    z : Tensor
        Latent states ``(num_nodes, latent_dim)``, or a vector if node types have
        different widths.

    Returns
    -------
    ndarray
        Vector of type ``float32`` with all entries, node by node.
    """
    return z.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)


def unflatten_latent(
    observation: np.ndarray,
    *,
    num_nodes: int,
    latent_dim: int,
    obs_numel: int | None = None,
) -> Tensor:
    """Turn an observation vector back into latent states.

    Parameters
    ----------
    observation : ndarray
        Observation.
    num_nodes : int
        Number of nodes, of all types together.
    latent_dim : int
        Number of latent coordinates per node.
    obs_numel : int or None, optional
        Length of the observation if node types have different widths. The result is
        then a vector.

    Returns
    -------
    Tensor
        Latent states ``(num_nodes, latent_dim)``, or a vector of length ``obs_numel``.

    Raises
    ------
    ValueError
        If the length of ``observation`` is not ``obs_numel`` or, without it,
        ``num_nodes * latent_dim``.
    """
    if obs_numel is not None:
        if observation.size != obs_numel:
            msg = (
                f"expected flattened observation size {obs_numel}, "
                f"got {observation.size}"
            )
            raise ValueError(msg)
        return torch.from_numpy(np.asarray(observation, dtype=np.float32).reshape(-1))
    expected = num_nodes * latent_dim
    if observation.size != expected:
        msg = f"expected flattened observation size {expected}, got {observation.size}"
        raise ValueError(msg)
    return torch.from_numpy(observation.reshape(num_nodes, latent_dim))


def _reference_num_nodes(sequence: ReferenceSequence) -> int:
    """Return the number of nodes, of all types together.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Sequence from which episodes start.

    Returns
    -------
    int
        Number of nodes.
    """
    if isinstance(sequence, HeteroGraphSnapshotSequence):
        return int(sequence.num_nodes_total)
    return int(sequence.num_nodes)


class GraphKoopmanEnv(gym.Env if gym is not None else object):  # type: ignore[misc]
    """Environment in which the control inputs of a model are the actions.

    An episode starts from a snapshot of a sequence. The agent sees the latent state as
    a vector and chooses a control input. The model advances the latent state by one
    step and decodes it, and your function computes the reward from the decoded
    snapshot. The model never changes. Since the agent learns from the model and not
    from the real system, check the resulting controls in a simulator or on data. The
    approach follows Recursive Koopman Learning (Zhang et al., CoRL 2025).

    Limits:

    * The control input is one vector for the whole graph.
    * The graph of the starting snapshot is kept during the episode, unless the
      model learns or predicts its edges. Sequences whose graph changes over
      time are refused.
    * Models with several edge types work and give ``HeteroData`` snapshots to
      the reward function. Models with several node types have no control
      inputs.

    Parameters
    ----------
    model : GraphKoopmanModel
        Trained model with ``control_dim > 0`` and ``n_delays=1``.
    reference_sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Sequence with a fixed graph from which episodes start, of the type that the
        model was trained on.
    reward_fn : callable
        ``reward_fn(decoded_snapshot, step_index) -> float``. ``step_index`` counts the
        steps of the episode from zero.
    control_low : float or sequence of float, optional
        Lower bound of the control input. Default is ``-1.0``.
    control_high : float or sequence of float, optional
        Upper bound of the control input. Default is ``1.0``.
    max_episode_steps : int, optional
        Steps per episode. Default is ``50``.
    start_index : int or None, optional
        Always start from this snapshot. Replaces ``random_start``.
    random_start : bool, optional
        Start each episode from a random snapshot. Default is ``True``.
    delta_t : float or None, optional
        Time per environment step. ``None`` (default) means the ``time_step`` of the
        model. Only continuous models accept another value.
    device : torch.device or str or None, optional
        Device for the data. It must be that of the model, which is the default.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        model: ModeShapeModel,
        reference_sequence: ReferenceSequence,
        reward_fn: RewardFn,
        *,
        control_low: float | Sequence[float] = -1.0,
        control_high: float | Sequence[float] = 1.0,
        max_episode_steps: int = 50,
        start_index: int | None = None,
        random_start: bool = True,
        delta_t: float | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        """Create the environment.

        Parameters
        ----------
        model : GraphKoopmanModel
            Trained model with ``control_dim > 0``.
        reference_sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
            Sequence with a fixed graph and no hyperedges from which episodes start.
        reward_fn : callable
            ``reward_fn(decoded_snapshot, step_index) -> float``.
        control_low : float or sequence of float, optional
            Lower bound, one number or one per control input. Default is ``-1.0``.
        control_high : float or sequence of float, optional
            Upper bound, one number or one per control input. Default is ``1.0``.
        max_episode_steps : int, optional
            Steps per episode, at least 1. Default is ``50``.
        start_index : int or None, optional
            Always start from this snapshot. Replaces ``random_start``.
        random_start : bool, optional
            Start each episode from a random snapshot. Default is ``True``.
        delta_t : float or None, optional
            Time per environment step. ``None`` means the ``time_step`` of the model,
            the only value that discrete models accept.
        device : torch.device or str or None, optional
            Device for the data. It must be that of the model, which is the default.

        Raises
        ------
        ImportError
            If Gymnasium is not installed.
        TypeError
            If the model or the sequence has an unsuitable type.
        ValueError
            If a size, bound, or index is invalid, the graph changes over time, or
            ``delta_t`` does not suit the model.
        """
        _require_gymnasium()
        # Checked by attributes, because importing ``koopman_graph.model`` here would
        # be circular.
        required = (
            "encode",
            "decoder",
            "koopman",
            "control_dim",
            "latent_dim",
            "time_step",
            "resolve_delta_t",
        )
        if not all(hasattr(model, name) for name in required):
            msg = "model must provide GraphKoopmanModel encode/decode/koopman surface"
            raise TypeError(msg)
        uses_hetero = bool(getattr(model, "uses_hetero_koopman", False))
        rectangular_zero_control = (
            uses_hetero
            and bool(getattr(model.koopman, "is_rectangular", False))
            and int(model.control_dim) == 0
        )
        if getattr(model, "n_delays", 1) > 1:
            msg = "GraphKoopmanEnv does not support models with n_delays > 1"
            raise ValueError(msg)
        if model.control_dim < 0:
            msg = f"model.control_dim must be non-negative, got {model.control_dim}"
            raise ValueError(msg)
        if model.control_dim == 0 and not rectangular_zero_control:
            msg = (
                "GraphKoopmanEnv requires model.control_dim > 0 "
                "(control_dim=0 is allowed only for rectangular hetero "
                "observation smokes)"
            )
            raise ValueError(msg)

        seq_is_hetero = isinstance(reference_sequence, HeteroGraphSnapshotSequence)
        if uses_hetero and not seq_is_hetero:
            msg = (
                "hetero GraphKoopmanEnv requires HeteroGraphSnapshotSequence "
                "reference_sequence"
            )
            raise TypeError(msg)
        if not uses_hetero and seq_is_hetero:
            msg = (
                "homogeneous GraphKoopmanEnv cannot use "
                "HeteroGraphSnapshotSequence reference_sequence"
            )
            raise TypeError(msg)

        if reference_sequence.num_timesteps < 1:
            msg = "reference_sequence must contain at least one snapshot"
            raise ValueError(msg)
        if reference_sequence.is_dynamic_topology:
            msg = (
                "GraphKoopmanEnv requires a fixed graph topology; "
                "reference_sequence.is_dynamic_topology must be False "
                "(topology is held from the reset snapshot for the episode)"
            )
            raise ValueError(msg)
        require_no_hyperedges(reference_sequence)
        if max_episode_steps < 1:
            msg = f"max_episode_steps must be >= 1, got {max_episode_steps}"
            raise ValueError(msg)
        if start_index is not None and not (
            0 <= start_index < reference_sequence.num_timesteps
        ):
            msg = (
                f"start_index must be in [0, {reference_sequence.num_timesteps}), "
                f"got {start_index}"
            )
            raise ValueError(msg)
        if delta_t is not None and delta_t <= 0:
            msg = f"delta_t must be positive, got {delta_t}"
            raise ValueError(msg)
        if (
            not model.is_continuous
            and delta_t is not None
            and not math.isclose(delta_t, model.time_step, rel_tol=1e-4)
        ):
            msg = (
                "discrete models require delta_t is None or equal to "
                f"model.time_step ({model.time_step}), got {delta_t}"
            )
            raise ValueError(msg)

        super().__init__()

        self.model = model
        self.reference_sequence = reference_sequence
        self.reward_fn = reward_fn
        self.max_episode_steps = max_episode_steps
        self._fixed_start_index = start_index
        self._random_start = random_start
        self._delta_t = float(delta_t) if delta_t is not None else None
        self._device = (
            torch.device(device)
            if device is not None
            else next(model.parameters()).device
        )
        self._uses_hetero = uses_hetero

        self.num_nodes = _reference_num_nodes(reference_sequence)
        self.latent_dim = model.latent_dim
        self.control_dim = model.control_dim
        self._latent_dims: dict[str, int] | None = None
        self._is_rectangular = False
        if uses_hetero:
            koopman = model.koopman
            self.node_type_names: tuple[str, ...] = tuple(koopman.node_types)
            self._edge_types: tuple[tuple[str, str, str], ...] = tuple(
                tuple(edge_type) for edge_type in koopman.edge_types
            )
            if isinstance(reference_sequence, HeteroGraphSnapshotSequence):
                self._num_nodes_dict: dict[str, int] | None = dict(
                    reference_sequence.num_nodes_dict
                )
            else:  # pragma: no cover - guarded above
                self._num_nodes_dict = None
            latent_dims = getattr(koopman, "latent_dims", None)
            is_rectangular = bool(getattr(koopman, "is_rectangular", False))
            if is_rectangular:
                if self._num_nodes_dict is None or latent_dims is None:
                    msg = (
                        "rectangular hetero GraphKoopmanEnv requires "
                        "HeteroGraphSnapshotSequence.num_nodes_dict and "
                        "operator.latent_dims"
                    )
                    raise ValueError(msg)
                self._latent_dims = dict(latent_dims)
                self._is_rectangular = True
        else:
            self.node_type_names = ()
            self._edge_types = ()
            self._num_nodes_dict = None

        control_low_arr = np.full(self.control_dim, control_low, dtype=np.float32)
        control_high_arr = np.full(self.control_dim, control_high, dtype=np.float32)
        if isinstance(control_low, Sequence) and not isinstance(control_low, str):
            control_low_arr = np.asarray(control_low, dtype=np.float32)
        if isinstance(control_high, Sequence) and not isinstance(control_high, str):
            control_high_arr = np.asarray(control_high, dtype=np.float32)
        if control_low_arr.shape != (self.control_dim,):
            msg = (
                f"control_low must have shape ({self.control_dim},), "
                f"got {control_low_arr.shape}"
            )
            raise ValueError(msg)
        if control_high_arr.shape != (self.control_dim,):
            msg = (
                f"control_high must have shape ({self.control_dim},), "
                f"got {control_high_arr.shape}"
            )
            raise ValueError(msg)

        self._control_low = control_low_arr
        self._control_high = control_high_arr

        if self._is_rectangular:
            assert self._num_nodes_dict is not None
            assert self._latent_dims is not None
            obs_size = stacked_latent_numel(
                self.node_type_names,
                self._num_nodes_dict,
                self._latent_dims,
            )
        else:
            obs_size = self.num_nodes * self.latent_dim
        self._obs_numel = int(obs_size)
        self.observation_space = spaces.Box(  # type: ignore[union-attr]
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(  # type: ignore[union-attr]
            low=self._control_low,
            high=self._control_high,
            dtype=np.float32,
        )

        self._edge_index: Tensor | None = None
        self._edge_weight: Tensor | None = None
        self._topology_at: TopologyAtFn | None = None
        self._edge_indices: list[Tensor] | None = None
        self._edge_weights: list[Tensor | None] | None = None
        self._topology_template: HeteroData | None = None
        self._latent: Tensor | None = None
        self._step_count = 0
        self._start_index = 0

        self.model.eval()

    def reshape_observation(self, observation: np.ndarray) -> Tensor:
        """Turn an observation back into latent states.

        Parameters
        ----------
        observation : ndarray
            Observation from :meth:`reset` or :meth:`step`.

        Returns
        -------
        Tensor
            Latent states ``(num_nodes, latent_dim)``, or a vector if node types have
            different widths.
        """
        return unflatten_latent(
            observation,
            num_nodes=self.num_nodes,
            latent_dim=self.latent_dim,
            obs_numel=self._obs_numel if self._is_rectangular else None,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode.

        Parameters
        ----------
        seed : int, optional
            Seed for the random starting snapshot.
        options : dict, optional
            ``{"start_index": int}`` chooses the starting snapshot of this episode.

        Returns
        -------
        tuple
            ``(observation, info)``. ``info`` has the step number, the starting
            snapshot, and the decoded node features.

        Raises
        ------
        ValueError
            If ``options["start_index"]`` is not a position in the reference sequence.
        """
        super().reset(seed=seed)
        self.model.eval()
        options = options or {}

        if "start_index" in options:
            start_index = int(options["start_index"])
            if not (0 <= start_index < self.reference_sequence.num_timesteps):
                msg = (
                    "options['start_index'] must be in "
                    f"[0, {self.reference_sequence.num_timesteps})"
                )
                raise ValueError(msg)
        elif self._fixed_start_index is not None:
            start_index = self._fixed_start_index
        elif self._random_start:
            start_index = int(
                self.np_random.integers(0, self.reference_sequence.num_timesteps)
            )
        else:
            start_index = 0

        snapshot = self.reference_sequence[start_index]
        with torch.no_grad():
            snapshot_device = snapshot_to_device(snapshot, self._device)
            if self._uses_hetero:
                assert isinstance(snapshot_device, HeteroData)
                self._cache_hetero_topology(snapshot_device)
                self._latent = self.model.encode(snapshot_device)
            else:
                assert isinstance(snapshot_device, Data)
                edge_index = snapshot_device.edge_index
                edge_weight = snapshot_edge_weight(snapshot_device)
                if getattr(self.model, "learns_pairwise_topology", False):
                    edge_index, edge_weight = self.model.resolve_pairwise_topology(
                        snapshot_device, edge_index, edge_weight
                    )
                self._edge_index, self._edge_weight = edge_index, edge_weight
                self._topology_at = resolve_rollout_topology_at(
                    self.model, edge_index, edge_weight
                )
                self._edge_indices = None
                self._edge_weights = None
                self._topology_template = None
                self._latent = self.model.encode(snapshot_device)

        self._step_count = 0
        self._start_index = start_index

        decoded = self._decode_current()
        observation = flatten_latent(self._latent)
        info = self._build_info(decoded)
        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply a control input for one step.

        Parameters
        ----------
        action : ndarray
            Control input with shape ``(control_dim,)``. Values outside the bounds are
            clipped.

        Returns
        -------
        tuple
            ``(observation, reward, terminated, truncated, info)``. ``truncated`` is
            ``True`` after ``max_episode_steps`` steps, and ``terminated`` is always
            ``False``.

        Raises
        ------
        RuntimeError
            If :meth:`reset` has not been called yet.
        """
        if self._latent is None:
            msg = "reset() must be called before step()"
            raise RuntimeError(msg)
        if self._uses_hetero:
            if self._edge_indices is None:
                msg = "reset() must be called before step()"
                raise RuntimeError(msg)
        elif self._edge_index is None:
            msg = "reset() must be called before step()"
            raise RuntimeError(msg)

        clipped = np.clip(action, self._control_low, self._control_high)
        control: Tensor | None
        if self.control_dim == 0:
            control = None
        else:
            control = torch.as_tensor(
                clipped,
                dtype=self._latent.dtype,
                device=self._device,
            )

        self.model.eval()
        with torch.no_grad():
            if self._uses_hetero:
                assert self._edge_indices is not None
                assert self._edge_weights is not None
                self._latent = propagate_latent(
                    self.model.koopman,
                    self._latent,
                    control=control,
                    delta_t=self.model.resolve_delta_t(self._delta_t),
                    default_delta_t=self.model.time_step,
                    edge_indices=self._edge_indices,
                    edge_weights=self._edge_weights,
                    num_nodes_dict=self._num_nodes_dict,
                )
                prediction = self._decode_hetero_latent(self._latent)
            else:
                assert self._topology_at is not None
                self._edge_index, self._edge_weight = call_topology_at(
                    self._topology_at, self._step_count, self._latent
                )
                self._latent, prediction = advance_and_decode(
                    self.model.koopman,
                    self.model.decoder,
                    self._latent,
                    self._edge_index,
                    self._edge_weight,
                    control=control,
                    delta_t=self.model.resolve_delta_t(self._delta_t),
                    default_delta_t=self.model.time_step,
                )

        decoded = self._package_decoded(prediction)
        reward = float(self.reward_fn(decoded, self._step_count))
        self._step_count += 1

        terminated = False
        truncated = self._step_count >= self.max_episode_steps
        observation = flatten_latent(self._latent)
        info = self._build_info(decoded)
        return observation, reward, terminated, truncated, info

    def _cache_hetero_topology(self, snapshot: HeteroData) -> None:
        """Store the edges per relation of the starting snapshot.

        Parameters
        ----------
        snapshot : HeteroData
            Starting snapshot.
        """
        encoder = self.model.encoder
        if bool(getattr(encoder, "is_typed", False)):
            _, edge_indices, edge_weights, num_nodes_dict = (
                resolve_typed_relation_inputs(
                    snapshot,
                    None,
                    None,
                    node_types=encoder.node_types,
                    edge_types=encoder.edge_types,
                    num_relations=encoder.num_relations,
                )
            )
            self._num_nodes_dict = dict(num_nodes_dict)
        else:
            _, edge_indices, edge_weights = resolve_multiplex_relation_inputs(
                snapshot,
                None,
                None,
                num_relations=encoder.num_relations,
            )
            self._num_nodes_dict = None
        self._edge_indices = [bank.to(self._device) for bank in edge_indices]
        self._edge_weights = [
            None if weight is None else weight.to(self._device)
            for weight in edge_weights
        ]
        self._edge_index = None
        self._edge_weight = None
        # The reward function gets edges numbered within each node type.
        self._topology_template = snapshot.clone().cpu()

    def _decode_hetero_latent(
        self,
        latent: Tensor,
    ) -> Tensor | dict[str, Tensor]:
        """Decode latent states with the relational decoder.

        Parameters
        ----------
        latent : Tensor
            Latent states of all nodes.

        Returns
        -------
        Tensor or dict of str to Tensor
            Node features, per type if there are several.
        """
        assert self._edge_indices is not None
        assert self._edge_weights is not None
        decoder = self.model.decoder
        if bool(getattr(decoder, "is_typed", False)):
            return decoder(
                latent,
                self._edge_indices,
                self._edge_weights,
                num_nodes_dict=self._num_nodes_dict,
            )
        return decoder(latent, self._edge_indices, self._edge_weights)

    def _decode_current(self) -> SnapshotLike:
        """Decode the current latent state.

        Returns
        -------
        Data or HeteroData
            Snapshot on the CPU.
        """
        assert self._latent is not None
        with torch.no_grad():
            if self._uses_hetero:
                prediction = self._decode_hetero_latent(self._latent)
            else:
                assert self._edge_index is not None
                prediction = self.model.decoder(
                    self._latent,
                    self._edge_index,
                    self._edge_weight,
                )
        return self._package_decoded(prediction)

    def _package_decoded(
        self,
        prediction: Tensor | Mapping[str, Tensor],
    ) -> SnapshotLike:
        """Create a snapshot from decoded features.

        Parameters
        ----------
        prediction : Tensor or mapping of str to Tensor
            Node features, per type if there are several.

        Returns
        -------
        Data or HeteroData
            Snapshot on the CPU with the edges of the episode.

        Raises
        ------
        TypeError
            If the graph has several node types and ``prediction`` is a single tensor.
        """
        if self._uses_hetero:
            assert self._topology_template is not None
            out = self._topology_template.clone()
            if isinstance(prediction, Mapping):
                for name in self.node_type_names:
                    out[name].x = prediction[name].detach().cpu()
            else:
                if len(self.node_type_names) != 1:
                    msg = (
                        "typed hetero decode must return a per-type feature "
                        "mapping; got a tensor"
                    )
                    raise TypeError(msg)
                out[self.node_type_names[0]].x = prediction.detach().cpu()
            return out

        assert self._edge_index is not None
        assert isinstance(prediction, Tensor)
        fields: dict[str, Tensor] = {
            "x": prediction.detach().cpu(),
            "edge_index": self._edge_index.detach().cpu(),
        }
        if self._edge_weight is not None:
            fields["edge_weight"] = self._edge_weight.detach().cpu()
        return Data(**fields)

    def _build_info(self, decoded: SnapshotLike) -> dict[str, Any]:
        """Create the ``info`` dictionary.

        Parameters
        ----------
        decoded : Data or HeteroData
            Decoded snapshot.

        Returns
        -------
        dict
            Step number and decoded node features ``decoded_x``. With several edge types
            also ``decoded_x_by_type``.
        """
        info: dict[str, Any] = {
            "step_index": self._step_count,
            "start_index": self._start_index,
            "num_nodes": self.num_nodes,
            "latent_dim": self.latent_dim,
        }
        if isinstance(decoded, HeteroData):
            by_type = {
                name: decoded[name].x.detach().cpu().numpy()
                for name in self.node_type_names
            }
            stacked = stack_typed_features(
                {name: torch.as_tensor(by_type[name]) for name in self.node_type_names},
                self.node_type_names,
            )
            info["decoded_x"] = stacked.numpy()
            info["decoded_x_by_type"] = by_type
            info["node_type_names"] = self.node_type_names
        else:
            info["decoded_x"] = decoded.x.numpy()
        return info
