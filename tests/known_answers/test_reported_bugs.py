"""Defects found while documenting and reviewing less-used modules."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
from torch.nn import Module
from torch_geometric.data import Data, HeteroData

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.analysis.transfer import _build_control_model
from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.baselines.vamp2 import vamp2_score
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.data.missing import missing_value_mask
from koopman_graph.data.rollout import sequence_rollout_plan
from koopman_graph.data.sampling import NeighborWindowSampler, WindowSampler
from koopman_graph.data.scaling import StandardScaler
from koopman_graph.datasets import IEEE118DynamicBenchmark
from koopman_graph.datasets.pems import ensure_variant_traffic_cache
from koopman_graph.graph_utils.symmetry import apply_orbit_self
from koopman_graph.hierarchical import HierarchicalGraphKoopmanModel
from koopman_graph.losses import EigenvalueRegularizationLoss
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.nn import (
    HGTDecoder,
    HGTEncoder,
    InvariantGeometryEncoder,
    RelGraphDecoder,
    RelGraphEncoder,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    GraphKoopmanOperator,
    HodgeKoopmanOperator,
)
from koopman_graph.operators.stable import (
    StableGraphGenerators,
    is_undirected_topology,
)
from koopman_graph.training import LossWeights, compute_training_loss
from koopman_graph.training.schedules import resolve_default_rollout_plan

_RING = torch.stack([torch.arange(8), (torch.arange(8) + 1) % 8])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)


@pytest.mark.parametrize("sparsity", ["dense", "distributed"])
def test_continuous_graph_inverse_undoes_the_forward_step(sparsity: str) -> None:
    torch.manual_seed(0)
    operator = ContinuousGraphKoopmanOperator(3, sparsity=sparsity).double()
    operator.set_dense_matrices(
        torch.randn(3, 3).double(), 0.3 * torch.randn(3, 3).double()
    )
    state = torch.randn(8, 3).double()
    ahead = operator.advance(state, 0.1, edge_index=_EDGES)
    assert float((ahead - state).norm()) > 0.1
    back = operator.inverse_advance(ahead, 0.1, edge_index=_EDGES)
    assert torch.allclose(back, state, atol=1e-10)


def test_orbit_maps_reject_nodes_without_a_matrix() -> None:
    with pytest.raises(ValueError, match="node_orbit"):
        apply_orbit_self(torch.ones(2, 3), [torch.eye(3)], torch.tensor([0, 1]))


def test_unseeded_neighbor_samples_follow_the_global_seed() -> None:
    x = torch.arange(8.0)[:, None]
    sequence = GraphSnapshotSequence([Data(x=x, edge_index=_EDGES) for _ in range(6)])

    def draw(global_seed: int) -> list[list[float]]:
        torch.manual_seed(global_seed)
        sampler = NeighborWindowSampler(
            sequence, window_length=2, num_nodes=2, num_hops=0, shuffle=False
        )
        batches = sampler.iter_epoch(epoch=0)
        return [w[0].x.flatten().tolist() for batch in batches for w in batch]

    assert draw(1) == draw(1)
    assert draw(1) != draw(2)
    assert WindowSampler(sequence, window_length=2).seed is None


def test_forced_rebuild_without_raw_files_warns(tmp_path: Path) -> None:
    cache = tmp_path / "traffic.pt"
    cache.write_bytes(b"old")
    with pytest.warns(UserWarning, match="force=True ignored"):
        assert ensure_variant_traffic_cache("07", cache_dir=tmp_path, force=True)


def test_hierarchical_spectrum_of_a_multiplex_model() -> None:
    torch.manual_seed(0)
    edge_types = (("node", "a", "node"), ("node", "b", "node"))
    options = {"num_relations": 2, "num_layers": 1}
    model = GraphKoopmanModel(
        encoder=RelGraphEncoder(2, hidden_channels=8, latent_dim=3, **options),
        decoder=RelGraphDecoder(
            latent_dim=3, hidden_channels=8, out_channels=2, **options
        ),
        latent_dim=3,
        time_step=1.0,
        koopman="hetero_graph",
        koopman_edge_types=edge_types,
    )
    graph = HeteroData()
    graph["node"].x = torch.randn(8, 2)
    for name, edges in zip("ab", (_RING, _RING.flip(0)), strict=True):
        graph["node", name, "node"].edge_index = edges
    hierarchy = HierarchicalGraphKoopmanModel(model, pool_ratios=(0.5,))
    coarse, _ = hierarchy.pool_down(graph)
    expected = model.spectrum(
        num_nodes=4, edge_indices=[coarse[t].edge_index for t in edge_types]
    )
    actual = hierarchy.spectrum(graph)
    assert actual.eigenvalues.numel() == 4 * 3
    assert torch.allclose(actual.magnitudes, expected.magnitudes)


def _graph_model(**options: object) -> GraphKoopmanModel:
    torch.manual_seed(0)
    settings = {"latent_dim": 3, "time_step": 1.0, "koopman": "graph", **options}
    return GraphKoopmanModel(
        encoder=GNNEncoder(2, 8, 3), decoder=GNNDecoder(3, 8, 2), **settings
    )


def _sequence(length: int, seed: int = 0, **options: object) -> GraphSnapshotSequence:
    generator = torch.Generator().manual_seed(seed)
    return GraphSnapshotSequence(
        [
            Data(x=torch.randn(8, 2, generator=generator), edge_index=_EDGES)
            for _ in range(length)
        ],
        **options,
    )


def test_hodge_matrix_and_spectrum_match_the_forward_step() -> None:
    torch.manual_seed(0)
    operator = HodgeKoopmanOperator(2).double()
    with torch.no_grad():
        for parameter in operator.parameters():
            parameter.copy_(torch.randn_like(parameter))
    weight = torch.rand(8).double().repeat(2)
    step = torch.func.jacrev(
        lambda flat: operator(flat.view(8, 2), _EDGES, weight).flatten()
    )(torch.zeros(16).double())
    matrix = operator.effective_matrix(_EDGES, 8, edge_weight=weight)
    assert torch.allclose(matrix, step, atol=1e-12)
    radius = torch.linalg.eigvals(step).abs().max()
    spectrum = operator.spectrum(_EDGES, 8, edge_weight=weight)
    assert float(spectrum.magnitudes[0]) == pytest.approx(float(radius))
    penalty = EigenvalueRegularizationLoss()(
        operator, edge_index=_EDGES, num_nodes=8, edge_weight=weight
    )
    excess = torch.relu(torch.linalg.eigvals(step).abs() - 1).square().mean()
    assert float(penalty) == pytest.approx(float(excess))


def test_hodge_rejects_the_stable_certificate() -> None:
    with pytest.raises(ValueError, match="hodge"):
        HodgeKoopmanOperator(3, parameterization="stable")


@pytest.mark.parametrize("sparsity", ["dense", "block_diagonal", "distributed"])
def test_eigenvalue_penalty_sees_the_neighbor_coupling(sparsity: str) -> None:
    operator = GraphKoopmanOperator(2, sparsity=sparsity).double()
    operator.set_dense_matrices(0.8 * torch.eye(2), 0.8 * torch.eye(2))
    penalty = EigenvalueRegularizationLoss()(operator, edge_index=_EDGES, num_nodes=8)
    filters = torch.cos(2 * torch.pi * torch.arange(8) / 8).double()
    expected = torch.relu((0.8 + 0.8 * filters).abs() - 1).square().mean()
    assert float(penalty) == pytest.approx(float(expected))


def test_default_fit_trains_a_parametric_operator() -> None:
    sequence = _sequence(12, parameter_trajectory=torch.linspace(0, 1, 12)[:, None])
    model = _graph_model(koopman="parametric")
    history = model.fit(sequence, epochs=2)
    assert history.loss[-1] < history.loss[0]


def test_scaler_ignores_nan_at_masked_entries() -> None:
    values = torch.tensor([[1.0, 5.0], [3.0, float("nan")], [5.0, 7.0]])[..., None]
    mask = missing_value_mask(values)
    scaler = StandardScaler.fit(values, mask)
    assert scaler.mean.flatten().tolist() == [3.0, 6.0]
    pooled = StandardScaler.fit(values, mask, per="channel")
    assert float(pooled.mean) == pytest.approx(21 / 5)


def test_default_rollouts_cover_each_trajectory_separately() -> None:
    horizon, starts = resolve_default_rollout_plan(
        [_sequence(40), _sequence(5)],
        [_sequence(3)],
        loss_weights=None,
        loss_weight_schedule=None,
        rollout_horizon=None,
        rollout_start_indices=None,
        rollout_starts_per_epoch=None,
        windowed=False,
    )
    assert sequence_rollout_plan(40, horizon, starts) == (8, [0, 8, 16, 24])
    assert sequence_rollout_plan(5, horizon, starts) == (4, [0])
    assert sequence_rollout_plan(3, horizon, starts) == (2, [0])


def test_a_short_validation_set_does_not_change_training() -> None:
    losses = []
    for validation in (None, _sequence(3, seed=1)):
        model = _graph_model()
        history = model.fit(
            _sequence(30),
            epochs=3,
            validation_sequence=validation,
            restore_best_weights=False,
        )
        losses.append(history.loss)
    assert losses[0] == losses[1]


def test_graph_dmd_drops_rows_with_a_masked_lag() -> None:
    angle = torch.tensor(0.3).double()
    phase = 2 * torch.pi * torch.rand(8, generator=torch.manual_seed(0)).double()
    truth = torch.cos(angle * torch.arange(60)[:, None] + phase)[..., None]
    mask = torch.rand(60, 8) > 0.2
    observed = torch.where(mask[..., None], truth, 0.0)
    sequence = GraphSnapshotSequence(
        [Data(x=x, edge_index=_EDGES) for x in observed], observation_masks=mask
    )
    baseline = GraphDMDBaseline(time_step=1.0, delays=2, dictionary="linear").fit(
        sequence
    )
    history = [Data(x=truth[0], edge_index=_EDGES)]
    forecast = baseline.predict(
        Data(x=truth[1], edge_index=_EDGES), steps=10, history=history
    )
    assert torch.allclose(forecast[-1].x, truth[11], atol=1e-4)


def test_graph_dmd_does_not_depend_on_channel_units() -> None:
    torch.manual_seed(0)
    step = torch.tensor([[0.8, 0.2], [-0.2, 0.8]]).double()
    states = [torch.randn(8, 2).double()]
    for _ in range(19):
        states.append(states[-1] @ step.T)
    units = torch.tensor([1.0, 1e4]).double()
    forecasts = []
    for scale in (torch.ones(2).double(), units):
        sequence = [Data(x=x * scale, edge_index=_EDGES) for x in states]
        baseline = GraphDMDBaseline(time_step=1.0, dictionary="quadratic").fit(sequence)
        forecasts.append(baseline.predict(sequence[0], steps=10)[-1].x / scale)
    assert torch.allclose(forecasts[1], forecasts[0], atol=1e-6)
    assert torch.allclose(forecasts[1], states[10], atol=1e-3)


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param([1.0, 1.0, 1e-6, 0.0], id="weak one-way edge"),
        pytest.param([1.0, 1.0, -1.0, -1.0], id="negative"),
    ],
)
def test_undirected_check_is_not_fooled(weights: list[float]) -> None:
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    assert is_undirected_topology(edges, 3)
    assert not is_undirected_topology(edges, 3, torch.tensor(weights))


@pytest.mark.parametrize("adjacency", ["symmetric", "random_walk"])
def test_stable_powers_stay_below_the_transient_bound(adjacency: str) -> None:
    leaves = torch.arange(1, 31)
    hub = torch.zeros(30, dtype=torch.long)
    edges = torch.stack([torch.cat([hub, leaves]), torch.cat([leaves, hub])])
    torch.manual_seed(0)
    operator = GraphKoopmanOperator(2, parameterization="stable", adjacency=adjacency)
    operator = operator.double()
    matrix = operator.effective_matrix(edges, 31).detach()
    bound = float(operator.joint_bound_metric(edges, 31))
    factor = float(operator._stable.transient_factor())
    factor *= 1.0 if adjacency == "symmetric" else 30**0.5
    power = torch.eye(62).double()
    for step in range(1, 8):
        power = power @ matrix
        norm = float(torch.linalg.matrix_norm(power, 2))
        assert norm <= factor * bound**step * (1 + 1e-9)


def test_hold_last_skips_sensors_without_a_reading_yet() -> None:
    values = torch.full((20, 2, 1), 5.0)
    values[:8, 1] = 0.0  # missing at the start
    edges = torch.tensor([[0, 1], [1, 0]])
    sequence = GraphSnapshotSequence([Data(x=x, edge_index=edges) for x in values])

    class Perfect:
        def predict(self, graph: Data, steps: int, **_: object) -> list[Data]:
            return [Data(x=torch.full((2, 1), 5.0), edge_index=edges)] * steps

    result = evaluate_forecast(Perfect(), sequence, horizons=[1, 3], null_value=0.0)
    assert result.aggregate_mae == pytest.approx(0.0)
    assert result.horizons[0].hold_last_mae == pytest.approx(0.0)


def test_evaluation_gives_graph_dmd_its_delays() -> None:
    phase = torch.arange(8) * 2 * torch.pi / 8
    truth = torch.cos(0.4 * torch.arange(40)[:, None] + phase)[..., None].double()
    sequence = GraphSnapshotSequence([Data(x=x, edge_index=_EDGES) for x in truth])
    baseline = GraphDMDBaseline(time_step=1.0, delays=2).fit(sequence)
    origins = range(1, 30)  # origin 0 has no earlier frame
    result = evaluate_forecast(
        baseline, sequence, horizons=[1, 5], start_indices=origins
    )
    assert result.aggregate_mae < 1e-3


@pytest.mark.parametrize("mode", ["dense", "stable", "schur"])
@pytest.mark.parametrize("dynamics", ["discrete", "continuous"])
def test_fitted_models_can_be_copied(mode: str, dynamics: str) -> None:
    if mode == "schur" and dynamics == "continuous":
        pytest.skip("schur is discrete")
    model = _graph_model(koopman_parameterization=mode, dynamics_mode=dynamics)
    sequence = _sequence(6)
    model.fit(sequence, epochs=1)
    twin = copy.deepcopy(model)
    left, right = (m.predict(sequence[0], steps=2)[-1].x for m in (model, twin))
    assert torch.equal(left, right)


def test_reset_generators_forget_the_old_matrices() -> None:
    generators = StableGraphGenerators(3, init_mode="identity_noise", init_scale=0.1)
    before = generators.matrices()[0].detach().clone()
    generators.reset_parameters()
    assert not torch.equal(generators.matrices()[0], before)


def test_constant_encoder_gives_a_finite_forward_loss() -> None:
    model = _graph_model(koopman="pernode")
    with torch.no_grad():
        for parameter in model.encoder.parameters():
            parameter.zero_()
        model.encoder.convs[-1].bias.fill_(1.0)
    weights = LossWeights(reconstruction=0.0, forward=1.0, normalize_forward=True)
    loss = compute_training_loss(model, _sequence(5), weights)
    assert float(loss.total) < 1e10


def test_grid_control_input_sets_the_next_load() -> None:
    sequence = IEEE118DynamicBenchmark.generate(
        num_timesteps=8, noise_std=0.0, expose_load_ramp_control=True, seed=0
    )
    bus = int(sequence[0].x[:, 2].abs().argmax())
    base = sequence[0].x[bus, 2]
    for step in range(7):
        ramp = sequence.control_inputs[step, 0]
        assert float(sequence[step + 1].x[bus, 2]) == pytest.approx(float(base * ramp))


@pytest.mark.parametrize("weights", [None, LossWeights()])
def test_windows_without_readings_do_not_break_training(
    weights: LossWeights | None,
) -> None:
    mask = torch.ones(60, 8, dtype=torch.bool)
    mask[20:40] = False  # an outage longer than a window
    sequence = _sequence(60, observation_masks=mask)
    model = _graph_model()
    history = model.fit(
        sequence, epochs=2, window_length=8, batch_size=1, loss_weights=weights
    )
    assert all(math.isfinite(value) for value in history.loss)
    assert all(bool(p.isfinite().all()) for p in model.parameters())
    outage = model.fit(sequence.slice(22, 38), epochs=1, loss_weights=weights)
    assert math.isfinite(outage.loss[0])


def _explained_variance(encoder: Module, decoder: Module, graphs: list) -> float:
    """Train an autoencoder on random node signals and score an unseen one."""
    parameters = [*encoder.parameters(), *decoder.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=5e-3)

    def residuals(graph: Data | HeteroData) -> list[torch.Tensor]:
        latents = encoder(graph)
        if isinstance(graph, HeteroData):
            decoded = decoder(latents, graph)
            return [decoded[name] - graph[name].x for name in graph.node_types]
        return [decoder(latents, graph.edge_index) - graph.x]

    *training, held_out = graphs
    for step in range(600):
        loss = sum(r.square().mean() for r in residuals(training[step % len(training)]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return 1.0 - max(float(r.square().mean()) for r in residuals(held_out))


def test_hgt_autoencoder_keeps_node_signals() -> None:
    """``HGTConv`` alone drops the residual and explains about 3 percent."""
    types = {
        "node_types": ("a", "b"),
        "edge_types": (("a", "r", "b"), ("b", "s", "a"), ("a", "t", "a")),
    }
    widths = {"a": 2, "b": 3}
    generator = torch.Generator().manual_seed(0)
    graphs = []
    for _ in range(17):
        graph = HeteroData()
        for name, width in widths.items():
            graph[name].x = torch.randn(8, width, generator=generator)
        for triple, edges in zip(
            types["edge_types"], (_RING, _RING.flip(0), _EDGES), strict=True
        ):
            graph[triple].edge_index = edges
        graphs.append(graph)
    torch.manual_seed(0)
    encoder = HGTEncoder(widths, 32, 16, **types)
    decoder = HGTDecoder(16, 32, widths, **types)
    assert _explained_variance(encoder, decoder, graphs) > 0.9


def test_geometric_autoencoder_keeps_node_signals(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    position = torch.randn(8, 3, generator=generator)
    graphs = [
        Data(x=torch.randn(8, 2, generator=generator), edge_index=_EDGES, pos=position)
        for _ in range(17)
    ]
    torch.manual_seed(0)
    encoder = InvariantGeometryEncoder(2, 32, 16)
    decoder = GNNDecoder(16, 32, 2)
    assert _explained_variance(encoder, decoder, graphs) > 0.9
    model = GraphKoopmanModel(
        encoder=encoder, decoder=decoder, latent_dim=16, time_step=1.0
    )
    model.save(tmp_path / "model.pt")
    loaded = GraphKoopmanModel.load(tmp_path / "model.pt")
    assert torch.equal(loaded.encode(graphs[0]), model.encode(graphs[0]))


def test_transfer_controls_keep_the_template_operator_settings() -> None:
    template = _graph_model(
        koopman_filter_degree=2,
        koopman_adjacency="random_walk",
        koopman_parameterization="stable",
    )
    same = _build_control_model(template, koopman="graph").koopman
    assert (same.filter_degree, same.adjacency) == (2, "random_walk")
    assert same.parameterization == "stable"
    control = _build_control_model(template, koopman="pernode").koopman
    assert control.parameterization == "stable"


def test_vamp2_score_of_collinear_features_matches_double_precision() -> None:
    generator = torch.Generator().manual_seed(0)
    slow = torch.zeros(4001).double()
    for step in range(4000):
        noise = torch.randn((), generator=generator).double()
        slow[step + 1] = 0.93 * slow[step] + noise
    tiny = 1e-3 * torch.randn(4001, 3, generator=generator).double()
    features = slow[:, None] * torch.tensor([1.0, 0.7, -0.4]).double() + tiny
    exact = vamp2_score(features[:-1], features[1:])
    single = vamp2_score(features[:-1].float(), features[1:].float())
    assert float(exact) < 1.0
    assert float(single) == pytest.approx(float(exact), abs=1e-3)
