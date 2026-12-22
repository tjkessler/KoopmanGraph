"""Known-answer tests for pooling, sampling, export, simulators, and other modules."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import GraphKoopmanModel, GraphSnapshotSequence
from koopman_graph.data import (
    GraphDynamicsConfig,
    MultiTrajectory,
    NeighborWindowSampler,
    induced_cluster_subgraph,
)
from koopman_graph.datasets.cylinder_wake import build_cylinder_wake_payload
from koopman_graph.datasets.epidemic import EpidemicNetworkBenchmark
from koopman_graph.datasets.reaction import (
    integrate_reaction_system,
    michaelis_menten,
)
from koopman_graph.export import export_inference_module
from koopman_graph.federated import federated_average
from koopman_graph.hierarchical import HierarchicalGraphKoopmanModel, ScatterUnpool
from koopman_graph.nn import (
    GNNDecoder,
    GNNEncoder,
    LinearConservingDecoder,
    MassConservingDecoder,
    PositivityDecoder,
    RelGraphDecoder,
    RelGraphEncoder,
    SeparableDictionaryDecoder,
    SeparableDictionaryEncoder,
)
from koopman_graph.training import LossWeights, compute_training_loss

_ROTATION = 0.9 * torch.tensor([[0.8, -0.6], [0.6, 0.8]])


def _ring(num_nodes: int) -> Tensor:
    """Return both directions of a ring."""
    nodes = torch.arange(num_nodes)
    ahead = torch.stack([nodes, (nodes + 1) % num_nodes])
    return torch.cat([ahead, ahead.flip(0)], dim=1)


def _exact_model(**options: object) -> GraphKoopmanModel:
    """Return a two-feature model whose encoder and decoder are the identity."""
    encoder = SeparableDictionaryEncoder(2, 2, 2, num_layers=1)
    decoder = SeparableDictionaryDecoder(2, 2, 2, num_layers=1)
    model = GraphKoopmanModel(encoder, decoder, 2, 1.0, **options)
    with torch.no_grad():
        for module in (encoder, decoder):
            module.mlp[0].weight.copy_(torch.eye(2))
            module.mlp[0].bias.zero_()
    return model


def _rotating_sequence(start: Tensor, length: int = 6) -> GraphSnapshotSequence:
    """Return ``x[t + 1] = x[t] R`` on a ring, without coupling."""
    states = [start]
    for _ in range(length - 1):
        states.append(states[-1] @ _ROTATION.T)
    edges = _ring(start.shape[0])
    return GraphSnapshotSequence([Data(x=x, edge_index=edges) for x in states])


def _features(snapshots: list[Data]) -> Tensor:
    """Stack forecast features over time."""
    return torch.stack([snapshot.x for snapshot in snapshots])


def _pooled_exact_model(**options: object) -> HierarchicalGraphKoopmanModel:
    """Wrap the exact rotation model in a pooling hierarchy."""
    torch.manual_seed(0)
    model = _exact_model()
    with torch.no_grad():
        model.koopman.K.copy_(_ROTATION)
    return HierarchicalGraphKoopmanModel(model, **options)


@pytest.mark.parametrize("schedule", ["hold_perm", "per_snapshot"])
@pytest.mark.parametrize("pooling", ["topk", "sag"])
def test_pooled_forecast_of_kept_nodes_is_the_coarse_forecast(
    schedule: str, pooling: str
) -> None:
    hierarchy = _pooled_exact_model(
        pool_ratios=(0.75, 0.5), pooling=pooling, pool_schedule=schedule
    )
    truth = _rotating_sequence(torch.randn(12, 2))
    steps = hierarchy.pool_down(truth[0])[1]
    kept = steps[0].perm[steps[1].perm]
    assert 0 < kept.numel() < 12
    forecast = _features(hierarchy.predict(truth[0], steps=5))
    expected = _features(list(truth)[1:])
    assert torch.allclose(forecast[:, kept], expected[:, kept], atol=1e-6)


def test_pooled_forecast_of_a_uniform_field_is_exact_everywhere() -> None:
    hierarchy = _pooled_exact_model(pool_ratios=(0.5,))
    truth = _rotating_sequence(torch.tensor([[1.0, -2.0]]).repeat(12, 1))
    forecast = _features(hierarchy.predict(truth[0], steps=5))
    assert torch.allclose(forecast, _features(list(truth)[1:]), atol=1e-6)


def test_dropped_nodes_are_interpolated_over_the_fine_graph() -> None:
    path = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    unpool = ScatterUnpool(1)
    line = unpool(torch.tensor([[0.0], [3.0]]), torch.tensor([0, 2]), 7, path)
    # Node 1 averages its kept neighbors, 3-5 copy along the path, 6 is isolated.
    expected = torch.tensor([0.0, 1.5, 3.0, 3.0, 3.0, 3.0, 1.5])
    assert torch.allclose(line.flatten(), expected)
    weight = torch.tensor([1.0, 2.0, 1.0, 1.0, 1.0])
    weighted = unpool(
        torch.tensor([[0.0], [3.0]]), torch.tensor([0, 2]), 7, path, weight
    )
    assert float(weighted[1]) == pytest.approx(2.0)


def test_hierarchical_fit_follows_the_same_nodes_through_time(tmp_path: Path) -> None:
    torch.manual_seed(1)
    sequence = _rotating_sequence(torch.randn(12, 2), length=12)
    model = GraphKoopmanModel(GNNEncoder(2, 8, 4), GNNDecoder(4, 8, 2), 4, 1.0)
    hierarchy = HierarchicalGraphKoopmanModel(model, pool_ratios=(0.5,))
    scored = [hierarchy.pool_down(snap)[1][0].perm for snap in sequence]
    assert any(not torch.equal(perm, scored[0]) for perm in scored)

    history = hierarchy.fit(
        sequence, epochs=1, validation_sequence=sequence.slice(6, 12)
    )
    coarse_validation = hierarchy._pool_sequence(sequence.slice(6, 12))[0]
    assert coarse_validation.num_nodes == scored[0].numel()
    assert history.val_loss is not None
    for snapshot in sequence:
        coarse, steps = hierarchy.pool_down(snapshot)
        assert torch.equal(steps[0].perm, scored[0])
        assert torch.equal(coarse.x, snapshot.x[scored[0]])

    hierarchy.save(tmp_path / "hierarchy")
    loaded = HierarchicalGraphKoopmanModel.load(tmp_path / "hierarchy")
    assert torch.equal(
        _features(loaded.predict(sequence[8], steps=3)),
        _features(hierarchy.predict(sequence[8], steps=3)),
    )


def test_per_snapshot_pooling_refuses_to_fit_changing_nodes() -> None:
    hierarchy = _pooled_exact_model(pool_schedule="per_snapshot")
    sequence = _rotating_sequence(torch.randn(12, 2), length=12)
    with pytest.raises(ValueError, match="different nodes"):
        hierarchy.fit(sequence, epochs=1)


def test_hierarchical_checkpoints_from_0_16_load(tmp_path: Path) -> None:
    hierarchy = HierarchicalGraphKoopmanModel(
        GraphKoopmanModel(GNNEncoder(2, 8, 4), GNNDecoder(4, 8, 2), 4, 1.0),
        pool_schedule="per_snapshot",
        refine_unpool=False,
    )
    hierarchy.save(tmp_path)
    payload = torch.load(tmp_path / "wrapper.pt", weights_only=False)
    for key in ("refine_unpool", "held_num_nodes", "held_perms"):
        del payload[key]
    torch.save(payload, tmp_path / "wrapper.pt")
    loaded = HierarchicalGraphKoopmanModel.load(tmp_path)
    assert loaded.pool_schedule == "per_snapshot"
    graph = Data(x=torch.randn(8, 2), edge_index=_ring(8))
    assert torch.equal(
        _features(loaded.predict(graph, steps=2)),
        _features(hierarchy.predict(graph, steps=2)),
    )


def test_pooled_masks_follow_the_kept_nodes() -> None:
    hierarchy = _pooled_exact_model()
    plain = _rotating_sequence(torch.randn(8, 2))
    masks = torch.rand(6, 8) < 0.5
    masked = GraphSnapshotSequence(list(plain), observation_masks=masks)
    coarse, steps = hierarchy._pool_sequence(masked)
    assert torch.equal(coarse.observation_masks, masks[:, steps[0][0].perm])


_HEADS = {
    "mass": lambda inner: MassConservingDecoder(inner, channels=[0], mass=2.0),
    "simplex": lambda inner: MassConservingDecoder(
        inner, channels=[0], mass=2.0, method="softmax"
    ),
    "linear": lambda inner: LinearConservingDecoder(
        inner,
        channels=[0],
        constraint=torch.tensor([[1.0, 2.0, 0.0, 1.0, 1.0, 1.0]]),
        target=torch.tensor([2.0]),
    ),
    "softplus": lambda inner: PositivityDecoder(inner, channels=[0]),
    "exp": lambda inner: PositivityDecoder(inner, channels=[0], method="exp"),
}


@pytest.mark.parametrize("name", list(_HEADS))
def test_constraint_heads_have_exact_gradients_and_train_in_fit(name: str) -> None:
    torch.manual_seed(0)
    head = _HEADS[name](GNNDecoder(4, 8, 2))
    table = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(head.project, (table,))

    model = GraphKoopmanModel(GNNEncoder(2, 8, 4), head, 4, 1.0)
    before = [parameter.detach().clone() for parameter in head.parameters()]
    # A single constrained channel gets its gradient only through the projection.
    sequence = _rotating_sequence(torch.randn(6, 2))
    model.fit(sequence, epochs=3, lr=1e-2)
    channel = [old[..., 0] for old in before if old.shape[-1:] == (2,)]
    now = [new[..., 0] for new in head.parameters() if new.shape[-1:] == (2,)]
    assert all(
        not torch.equal(a, b) for a, b in zip(before, head.parameters(), strict=True)
    )
    assert channel and all(
        not torch.equal(a, b) for a, b in zip(channel, now, strict=True)
    )


@pytest.mark.parametrize("dynamics_mode", ["discrete", "stochastic"])
def test_exported_module_matches_predict_on_a_weighted_graph(
    dynamics_mode: str,
) -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(2, 8, 4),
        GNNDecoder(4, 8, 2),
        4,
        1.0,
        koopman="graph",
        koopman_init_mode="xavier",
        dynamics_mode=dynamics_mode,
    )
    graph = Data(
        x=torch.randn(6, 2), edge_index=_ring(6), edge_weight=3 * torch.rand(12)
    )
    exported = export_inference_module(model, graph)
    expected = model.predict(graph, steps=1)[0].x
    unweighted = Data(x=graph.x, edge_index=graph.edge_index)
    assert not torch.allclose(model.predict(unweighted, steps=1)[0].x, expected)
    with torch.no_grad():
        assert torch.allclose(exported(graph.x), expected, atol=1e-6)


@pytest.mark.parametrize("adjacency", ["symmetric", "random_walk", "dual_random_walk"])
@pytest.mark.parametrize("directed", [False, True])
def test_neighbor_sampling_does_not_bias_the_loss(
    adjacency: str, directed: bool
) -> None:
    torch.manual_seed(0)
    model = _exact_model(koopman="graph", koopman_adjacency=adjacency).double()
    with torch.no_grad():
        for parameter in model.koopman.parameters():
            parameter.copy_(0.4 * torch.randn_like(parameter))
    grid = torch.arange(100).view(10, 10)
    edges = torch.cat(
        [
            torch.stack([grid[:, :-1].flatten(), grid[:, 1:].flatten()]),
            torch.stack([grid[:-1].flatten(), grid[1:].flatten()]),
        ],
        dim=1,
    )
    back = edges.flip(0)
    edges = torch.cat([edges, back[:, ::3] if directed else back], dim=1)
    states = [torch.randn(100, 2, dtype=torch.float64)]
    with torch.no_grad():
        for _ in range(3):
            states.append(model.koopman.advance(states[-1], edge_index=edges))
    sequence = GraphSnapshotSequence([Data(x=x, edge_index=edges) for x in states])

    # The model generated the data, so every unbiased loss is zero.
    weights = LossWeights(forward=1.0, rollout=1.0)
    sampler = NeighborWindowSampler(
        sequence, window_length=2, num_nodes=3, num_hops=2, seed=0
    )
    windows = [window for batch in sampler.iter_epoch() for window in batch]
    assert any(window.num_nodes < 100 for window in windows)
    for window in windows:
        assert int(window.pair_loss_mask(0).sum()) >= 3
        assert float(compute_training_loss(model, window, weights).total) < 1e-20


def test_sampled_loss_nodes_respect_observation_masks() -> None:
    sequence = _rotating_sequence(torch.randn(20, 2), length=3)
    masks = torch.rand(3, 20) < 0.5
    observed = GraphSnapshotSequence(
        [Data(x=s.x, edge_index=s.edge_index) for s in sequence],
        observation_masks=masks,
    )
    sampler = NeighborWindowSampler(
        observed, window_length=3, num_nodes=2, num_hops=2, shuffle=False, seed=0
    )
    window = next(iter(sampler))[0]
    rows = (window[0].x[:, None] == sequence[0].x[None]).all(-1).nonzero()[:, 1]
    # A ring node is complete when both neighbors up to two hops are sampled.
    complete = torch.tensor(
        [all((row + hop) % 20 in rows for hop in range(-2, 3)) for row in rows.tolist()]
    )
    assert 2 <= int(complete.sum()) < rows.numel()
    for step in range(3):
        assert torch.equal(window.loss_mask_at(step), masks[step, rows] & complete)
        assert torch.equal(window.slice(1, 3).loss_mask_at(0), window.loss_mask_at(1))


def test_cluster_subgraphs_keep_their_edge_weights() -> None:
    edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    graph = Data(x=torch.eye(4), edge_index=edges, edge_weight=torch.arange(1.0, 5.0))
    cluster = induced_cluster_subgraph(graph, 1, torch.tensor([0, 1, 1, 1]))
    assert cluster.edge_index.tolist() == [[0, 1], [1, 2]]
    assert cluster.edge_weight.tolist() == [2.0, 3.0]


def _graph_state_model() -> GraphKoopmanModel:
    """Return a controlled model that predicts its own sparse topology."""
    torch.manual_seed(0)
    return GraphKoopmanModel(
        GNNEncoder(2, 8, 4),
        GNNDecoder(4, 8, 2),
        4,
        1.0,
        koopman="graph",
        koopman_init_mode="xavier",
        control_dim=1,
        graph_dynamics=GraphDynamicsConfig(
            topology_head="sparse_candidate", recursive_training=True
        ),
    )


def test_predicted_topology_forecasts_repeat_and_leave_the_rng_alone() -> None:
    model = _graph_state_model()
    graph = Data(x=torch.randn(12, 2), edge_index=_ring(12))
    controls = torch.zeros(4, 1)
    state = torch.get_rng_state()
    first = _features(model.predict(graph, steps=4, controls=controls))
    assert torch.equal(torch.get_rng_state(), state)
    second = _features(model.predict(graph, steps=4, controls=controls))
    assert torch.equal(first, second)


@pytest.mark.parametrize("topology", ["learned", "predicted"])
def test_environment_steps_match_predict(topology: str) -> None:
    pytest.importorskip("gymnasium")
    from koopman_graph.env import GraphKoopmanEnv

    if topology == "predicted":
        model = _graph_state_model()
    else:
        torch.manual_seed(0)
        model = GraphKoopmanModel(
            GNNEncoder(2, 8, 4),
            GNNDecoder(4, 8, 2),
            4,
            1.0,
            koopman="graph",
            koopman_init_mode="xavier",
            control_dim=1,
            learn_topology="self_adaptive",
        )
        model.adaptive_topology.set_num_nodes(12)
        with torch.no_grad():
            for embedding in model.adaptive_topology.parameters():
                embedding.mul_(20.0)
    model.encoder.convs[0].bias.requires_grad_(False)
    trainable = [parameter.requires_grad for parameter in model.parameters()]

    graph = Data(x=torch.randn(12, 2), edge_index=_ring(12))
    sequence = GraphSnapshotSequence([graph], control_inputs=torch.zeros(1, 1))
    environment = GraphKoopmanEnv(model, sequence, lambda _state, _step: 0.0)
    environment.reset(seed=0)
    decoded = [
        environment.step(np.array([0.7], dtype=np.float32))[4]["decoded_x"]
        for _ in range(3)
    ]
    expected = _features(
        model.predict(graph, steps=3, controls=torch.full((3, 1), 0.7))
    )
    assert np.allclose(np.stack(decoded), expected.numpy(), atol=1e-6)
    assert [parameter.requires_grad for parameter in model.parameters()] == trainable


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(("beta", "gamma"), [(0.45, 0.12), (3.0, 0.12), (50.0, 1.7)])
def test_epidemic_fractions_sum_to_one(
    beta: float, gamma: float, dtype: torch.dtype
) -> None:
    sequence = EpidemicNetworkBenchmark.generate(beta=beta, gamma=gamma, dtype=dtype)
    states = _features(list(sequence))
    assert states.dtype == dtype
    assert float(states.min()) >= 0.0
    assert torch.allclose(states.sum(-1), torch.ones(()).to(dtype), atol=1e-5)
    assert bool((states[1:, :, 0] <= states[:-1, :, 0] + 1e-6).all())


def test_cylinder_wake_settles_on_the_stuart_landau_limit_cycle() -> None:
    mu = 0.15
    payload = build_cylinder_wake_payload(
        num_timesteps=3000, mu=mu, dtype=torch.float64
    )
    x, y = payload["coords"].T
    mean = -0.35 * torch.exp(-((y / 1.2) ** 2)) * torch.sigmoid(x)
    envelope = torch.exp(-((y / 1.4) ** 2)) * torch.sigmoid(x + 0.5)
    settled = payload["features"][1000:, :, 0] - mean
    amplitude = settled.abs().amax(dim=0) / envelope
    expected = torch.full_like(amplitude, math.sqrt(mu))
    assert torch.allclose(amplitude, expected, rtol=1e-3)


def test_automatic_integration_handles_stiff_reactions() -> None:
    pytest.importorskip("scipy")
    system = michaelis_menten(k_on=1e3, k_off=1e2, k_cat=10.0)
    initial = torch.tensor([[1.0, 0.5, 0.0, 0.0], [0.2, 1.0, 0.0, 0.0]]).double()
    times = torch.linspace(0.0, 1.0, 6, dtype=torch.float64)
    states = integrate_reaction_system(system, initial, times)
    for index, state in enumerate(initial):
        reference = integrate_reaction_system(
            system, state, times, method="radau", rtol=1e-10
        )
        assert torch.allclose(states[:, index], reference, atol=1e-7)
    with pytest.raises(RuntimeError, match="too stiff for RK4"):
        integrate_reaction_system(system, initial.requires_grad_(), times)


def test_federated_average_keeps_double_precision() -> None:
    clients = [{"w": torch.tensor([1e10 + 1], dtype=torch.float64)} for _ in range(3)]
    average = federated_average(clients)["w"]
    assert average.dtype == torch.float64
    assert float(average) == 1e10 + 1


def test_unsupported_checkpoints_say_how_to_save_the_weights(tmp_path: Path) -> None:
    relational = {"num_relations": 1, "num_layers": 1}
    models = [
        _exact_model(),
        GraphKoopmanModel(
            RelGraphEncoder(2, 8, 4, **relational),
            RelGraphDecoder(4, 8, 2, **relational),
            4,
            1.0,
            koopman="hetero_graph",
            koopman_edge_types=(("node", "a", "node"),),
            dynamics_mode="continuous",
        ),
        GraphKoopmanModel(
            GNNEncoder(2, 8, 4), _HEADS["mass"](GNNDecoder(4, 8, 2)), 4, 1.0
        ),
    ]
    for model in models:
        with pytest.raises(TypeError, match=r"save model\.state_dict\(\)"):
            model.save(tmp_path / "model.kgckpt")


def test_batched_graphs_refuse_a_conserving_decoder() -> None:
    sequence = _rotating_sequence(torch.randn(12, 2), length=4)
    decoder = MassConservingDecoder(GNNDecoder(4, 8, 2), channels=[0], mass=1.0)
    model = GraphKoopmanModel(GNNEncoder(2, 8, 4), decoder, 4, 1.0)
    with pytest.raises(ValueError, match="batch_graphs=False"):
        model.fit(MultiTrajectory([sequence] * 2), epochs=1, batch_graphs=True)
