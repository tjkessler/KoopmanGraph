"""More inputs that used to give a wrong result without an error, or a wrong error."""

from __future__ import annotations

import copy
import json
import math

import pytest
import torch
from torch_geometric.data import Data, HeteroData

from koopman_graph import (
    DiffConvDecoder,
    DiffConvEncoder,
    GNNDecoder,
    GNNEncoder,
    GraphKoopmanModel,
    HypergraphDecoder,
    HypergraphEncoder,
    RelGraphDecoder,
    RelGraphEncoder,
)
from koopman_graph.analysis import (
    estimate_coupling_from_snapshots,
    koopman_spectral_clustering,
)
from koopman_graph.analysis.transfer import _reinitialize_parameters
from koopman_graph.baselines.gnn.leaderboard import LeaderboardProtocol
from koopman_graph.benchmark.schema import ManifestError, _method_from_mapping
from koopman_graph.cli.main import main
from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    MultiTrajectory,
)
from koopman_graph.datasets.reaction import (
    ReactionNetworkBenchmark,
    first_order_chain,
    integrate_reaction_system,
)
from koopman_graph.datasets.reaction.benchmark import compute_card_oracle
from koopman_graph.datasets.topology import ring_edge_index
from koopman_graph.distributed import prepare_ddp_model
from koopman_graph.export import export_inference_module
from koopman_graph.graph_utils.topology import dense_hyperedge_normalized_adjacency
from koopman_graph.hierarchical import HierarchicalGraphKoopmanModel
from koopman_graph.nn import FourierNeuralOperatorEncoder, SheafGNNEncoder
from koopman_graph.operators import (
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
    KoopmanOperator,
    MixtureKoopmanOperator,
)
from koopman_graph.operators.linear import PolynomialGraphLinearOperator
from koopman_graph.operators.stochastic import softplus_inverse
from koopman_graph.operators.stochastic_sde import DriftDiffusionKoopman
from koopman_graph.tracking.csv import CSV_FIT_FIELDNAMES
from koopman_graph.training.history import TrainingLossBreakdown

_NODES = 6
_RING = torch.stack([torch.arange(_NODES), (torch.arange(_NODES) + 1) % _NODES])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)
_GROUPS = [[0, 1, 2], [3, 4, 5]]


def _model(**kwargs: object) -> GraphKoopmanModel:
    torch.manual_seed(0)
    return GraphKoopmanModel(
        GNNEncoder(2, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        **kwargs,  # type: ignore[arg-type]
    )


def _features(steps: int = 12, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(steps, _NODES, 2, generator=generator)


def test_batched_training_ignores_missing_readings() -> None:
    observed = torch.ones(12, _NODES, dtype=torch.bool)
    observed[3:6, 2] = False

    def loss(fill: float, batch_graphs: bool) -> float:
        features = _features()
        features[~observed] = fill
        sequences = MultiTrajectory(
            [
                GraphSnapshotSequence.from_arrays(
                    features, _EDGES, observation_masks=observed
                )
            ]
            * 2
        )
        history = _model(koopman="graph").fit(
            sequences, epochs=1, batch_graphs=batch_graphs
        )
        return history.loss[0]

    assert loss(0.0, True) == pytest.approx(loss(1000.0, True))
    assert loss(0.0, True) == pytest.approx(loss(0.0, False), rel=1e-5)


def test_batched_training_decodes_on_the_graph_after_the_step() -> None:
    features = _features()
    snapshots = [
        Data(x=features[t], edge_index=_EDGES if t % 2 else _RING) for t in range(12)
    ]
    sequences = MultiTrajectory(
        [GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)] * 2
    )
    losses = [
        _model(koopman="graph", koopman_adjacency="random_walk")
        .fit(sequences, epochs=1, batch_graphs=batch)
        .loss[0]
        for batch in (False, True)
    ]
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)


@pytest.mark.parametrize("kind", ["pernode", "global_local", "mixture", "switched"])
def test_clustering_accepts_models_with_one_matrix_per_node(kind: str) -> None:
    result = koopman_spectral_clustering(
        _model(koopman=kind), 2, x_or_data=Data(x=_features()[0], edge_index=_EDGES)
    )
    assert result.labels.shape == (_NODES,)


@pytest.mark.parametrize(
    "encoder",
    [
        DiffConvEncoder(2, 4, 2),
        SheafGNNEncoder(2, 4, 2),
        FourierNeuralOperatorEncoder(2, 4, 2),
    ],
    ids=lambda encoder: type(encoder).__name__,
)
def test_transfer_models_start_from_new_weights(encoder: torch.nn.Module) -> None:
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.fill_(100.0)
    _reinitialize_parameters(encoder)
    assert all(float(p.abs().max()) < 50.0 for p in encoder.parameters())


def test_a_text_is_not_a_list_of_letters() -> None:
    method = {"name": "stgcn", "role": "teaching_gnn", "deviations": "fewer epochs"}
    with pytest.raises(ManifestError, match="sequence of strings"):
        _method_from_mapping(method)


def test_unscaled_leaderboard_split_keeps_the_units() -> None:
    protocol = LeaderboardProtocol(
        "raw", 2, 2, 0.6, 0.2, 0.2, "mae", zscore=False, null_value=None
    )
    features = _features(30) + 50.0
    split = protocol.split(GraphSnapshotSequence.from_arrays(features, _EDGES))
    torch.testing.assert_close(split.train[0].x, features[0])
    torch.testing.assert_close(
        split.scaler.inverse_transform(split.test[0].x), split.test[0].x
    )
    torch.testing.assert_close(split.test[0].x, features[split.test_start])


@pytest.mark.parametrize("damage", ["text", "empty", "truncated"])
def test_command_line_reports_bad_files(damage: str, tmp_path, capsys) -> None:
    damaged = tmp_path / "data.pt"
    torch.save([Data(x=x, edge_index=_EDGES) for x in _features()], damaged)
    content = damaged.read_bytes()
    damaged.write_bytes(
        {"text": b"not a pickle", "empty": b"", "truncated": content[:-200]}[damage]
    )
    config = tmp_path / "train.json"
    config.write_text(
        json.dumps(
            {
                "model": {
                    "encoder": "gcn",
                    "in_channels": 2,
                    "hidden_channels": 4,
                    "latent_dim": 2,
                },
                "data": {"kind": "cached_sequence", "path": str(damaged)},
            }
        )
    )
    assert main(["train", "--config", str(config)]) == 1
    assert "error:" in capsys.readouterr().err


def test_missing_features_are_named() -> None:
    with pytest.raises(ValueError, match="no node features"):
        GraphSnapshotSequence([Data(edge_index=_EDGES, num_nodes=_NODES)] * 2)
    typed = HeteroData()
    typed["a"].num_nodes = 2
    typed["a", "to", "a"].edge_index = torch.tensor([[0], [1]])
    with pytest.raises(ValueError, match="no feature tensor x"):
        HeteroGraphSnapshotSequence([typed, typed])


def test_coupling_estimate_warns_about_gaps() -> None:
    observed = torch.ones(12, _NODES, dtype=torch.bool)
    observed[3] = False
    sequence = GraphSnapshotSequence.from_arrays(
        _features(), _EDGES, observation_masks=observed
    )
    with pytest.warns(UserWarning, match="ignores observation_masks"):
        estimate_coupling_from_snapshots(sequence, threshold=0.1)


@pytest.mark.parametrize(
    "operator",
    [
        GraphKoopmanOperator(2, orbit_partition=_GROUPS),
        HypergraphKoopmanOperator(2, orbit_partition=_GROUPS),
        HeteroGraphKoopmanOperator(2, num_relations=1, orbit_partition=_GROUPS),
    ],
    ids=lambda operator: type(operator).__name__,
)
def test_bound_covers_every_node_group(operator) -> None:
    with torch.no_grad():
        operator._orbit_selves[1].K.copy_(5.0 * torch.eye(2))
    assert float(operator.bound_metric()) == pytest.approx(5.0)
    if operator._orbit_nbrs is not None:
        with torch.no_grad():
            operator._orbit_nbrs[1].K.copy_(7.0 * torch.eye(2))
        assert float(operator.bound_metric()) == pytest.approx(7.0)


def test_typed_operators_refuse_what_they_would_ignore() -> None:
    with pytest.raises(ValueError, match="random_walk"):
        HeteroGraphKoopmanOperator(
            2,
            num_relations=1,
            node_types=("a", "b"),
            edge_types=[("a", "to", "b")],
            latent_dims={"a": 2, "b": 3},
            normalization="random_walk",
        )
    operator = HeteroGraphKoopmanOperator(
        2, num_relations=1, orbit_partition=_GROUPS, sparsity="distributed"
    )
    with pytest.raises(ValueError, match="node groups"):
        operator.spectrum([_EDGES], _NODES)


def test_typed_operators_with_different_widths_can_be_reset() -> None:
    operator = HeteroGraphKoopmanOperator(
        2,
        num_relations=1,
        node_types=("a", "b"),
        edge_types=[("a", "to", "b")],
        latent_dims={"a": 2, "b": 3},
    )
    with torch.no_grad():
        for parameter in operator.parameters():
            parameter.fill_(100.0)
    operator.reset_parameters()
    assert all(float(p.abs().max()) < 10.0 for p in operator.parameters())


def test_logged_terms_include_every_term_of_the_loss() -> None:
    zero = torch.tensor(0.0)
    terms = TrainingLossBreakdown(
        reconstruction=zero,
        forward=zero,
        backward=zero,
        rollout=zero,
        eigenvalue=zero,
        total=zero,
    ).to_floats()
    assert {f"train_{name}" for name in terms} <= set(CSV_FIT_FIELDNAMES)


def test_hypergraph_models_find_node_groups_from_the_hyperedges() -> None:
    hyperedges = torch.stack([torch.arange(_NODES), torch.tensor([0, 0, 0, 1, 1, 1])])
    path = torch.stack([torch.arange(_NODES - 1), torch.arange(1, _NODES)])
    snapshots = [
        Data(x=x, edge_index=path, hyperedge_index=hyperedges) for x in _features()
    ]
    model = GraphKoopmanModel(
        HypergraphEncoder(2, 4, 2),
        HypergraphDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        koopman="hypergraph",
        koopman_auto_orbits=True,
    )
    pytest.importorskip("pynauty")
    history = model.fit(GraphSnapshotSequence(snapshots), epochs=1)
    assert math.isfinite(history.loss[0])


def test_operators_that_cannot_be_loaded_are_not_saved(tmp_path) -> None:
    model = _model(koopman=MixtureKoopmanOperator(2, num_modes=3))
    with pytest.raises(TypeError, match="two matrices only"):
        model.save(tmp_path / "model")


def test_leading_eigenvalues_of_a_polynomial_operator() -> None:
    nodes = 60
    ring = torch.stack([torch.arange(nodes), (torch.arange(nodes) + 1) % nodes])
    edges = torch.cat([ring, ring.flip(0)], dim=1)
    k_self = torch.tensor([[0.5, 0.1], [0.0, 0.3]], dtype=torch.float64)
    k_nbr = torch.tensor([[0.3, 0.0], [0.1, 0.2]], dtype=torch.float64)
    operator = PolynomialGraphLinearOperator(
        (k_self, k_nbr, 0.1 * torch.eye(2, dtype=torch.float64)),
        edge_index=edges,
        num_nodes=nodes,
    )
    leading = operator.leading_eigpairs(1).eigenvalues.abs().max()
    exact = torch.linalg.eigvals(operator.dense_matrix()).abs().max()
    assert float(leading) == pytest.approx(float(exact), rel=1e-5)


def test_node_groups_and_bilinear_control_are_refused_together() -> None:
    with pytest.raises(ValueError, match="node groups"):
        GraphKoopmanOperator(
            2, orbit_partition=_GROUPS, control_dim=1, control_mode="bilinear"
        )


def test_a_failed_write_changes_nothing() -> None:
    operator = KoopmanOperator(2, control_dim=1)
    before = operator.K.detach().clone()
    with pytest.raises(ValueError, match="control_matrix"):
        operator.set_dense_matrix(torch.zeros(2, 2))
    torch.testing.assert_close(operator.K.detach(), before)


@pytest.mark.parametrize("control_mode", ["additive", "bilinear"])
def test_state_dependent_generators_accept_batches(control_mode: str) -> None:
    torch.manual_seed(0)
    operator = ContinuousKoopmanOperator(
        2,
        parameterization="auxiliary_spectral",
        control_dim=1,
        control_mode=control_mode,
    )
    states, controls = torch.randn(3, _NODES, 2), torch.randn(_NODES, 1)
    batched = operator.advance(states, 0.5, control=controls)
    single = torch.stack([operator.advance(z, 0.5, control=controls) for z in states])
    torch.testing.assert_close(batched, single)
    back = operator.inverse_advance(batched, 0.5, control=controls)
    one_by_one = torch.stack(
        [operator.inverse_advance(z, 0.5, control=controls) for z in batched]
    )
    torch.testing.assert_close(back, one_by_one)


def test_state_dependent_generator_of_one_coordinate() -> None:
    operator = ContinuousKoopmanOperator(1, parameterization="auxiliary_spectral")
    assert operator.advance(torch.randn(4, 1), 0.5).shape == (4, 1)


def test_large_scales_do_not_overflow() -> None:
    assert softplus_inverse(1000.0) == pytest.approx(1000.0)
    assert math.log1p(math.exp(softplus_inverse(0.3))) == pytest.approx(0.3)


def test_implicit_drift_step_accepts_a_single_state() -> None:
    operator = DriftDiffusionKoopman(2, step_kind="yosida")
    states = torch.randn(3, 2)
    torch.testing.assert_close(
        operator.mean_advance(states[0], 0.1), operator.mean_advance(states, 0.1)[0]
    )


def test_a_single_snapshot_is_not_training_data() -> None:
    with pytest.raises(TypeError, match="not a trajectory"):
        _model().fit(Data(x=_features()[0], edge_index=_EDGES), epochs=1)


def _typed_model(edge_types, **kwargs) -> GraphKoopmanModel:  # noqa: ANN001, ANN003
    torch.manual_seed(0)
    return GraphKoopmanModel(
        RelGraphEncoder(2, 4, 2, num_relations=2),
        RelGraphDecoder(2, 4, 2, num_relations=2),
        latent_dim=2,
        time_step=1.0,
        koopman="hetero_graph",
        koopman_node_types=("n",),
        koopman_edge_types=edge_types,
        **kwargs,
    )


def test_relations_keep_their_matrices_whatever_the_order_given() -> None:
    snapshot = HeteroData()
    snapshot["n"].x = _features()[0]
    snapshot["n", "r2", "n"].edge_index = _EDGES
    snapshot["n", "r1", "n"].edge_index = torch.tensor([[0, 2, 1], [2, 0, 1]])
    model = _typed_model([("n", "r2", "n"), ("n", "r1", "n")])
    with torch.no_grad():
        for parameter in model.koopman.parameters():
            parameter.normal_()
    hierarchical = HierarchicalGraphKoopmanModel(model, pool_ratios=(1.0,))
    spectrum = hierarchical.spectrum(snapshot)

    names = model.koopman.edge_types
    assert [name for _, name, _ in names] == ["r1", "r2"]
    banks = [snapshot[name].edge_index for name in names]
    states = torch.eye(2 * _NODES).reshape(2 * _NODES, _NODES, 2)
    step = torch.stack([model.koopman(state, banks).flatten() for state in states]).T
    exact = torch.linalg.eigvals(step).abs().sort().values
    torch.testing.assert_close(
        spectrum.magnitudes.sort().values, exact, atol=1e-4, rtol=1e-4
    )


def test_export_refuses_hypergraph_encoders() -> None:
    hyperedges = torch.stack([torch.arange(_NODES), torch.tensor([0, 0, 0, 1, 1, 1])])
    model = GraphKoopmanModel(
        HypergraphEncoder(2, 4, 2),
        HypergraphDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
    )
    graph = Data(x=_features()[0], edge_index=_EDGES, hyperedge_index=hyperedges)
    with pytest.raises(ValueError, match="hypergraph"):
        export_inference_module(model, graph)


def test_physics_observables_of_delay_models_skip_missing_readings() -> None:
    features = _features()
    observed = torch.ones(12, _NODES, dtype=torch.bool)
    observed[5, 1] = False
    features[5, 1] = float("nan")
    sequence = GraphSnapshotSequence.from_arrays(
        features, _EDGES, observation_masks=observed
    )
    model = GraphKoopmanModel(
        GNNEncoder(4, 4, 2),
        GNNDecoder(4, 4, 2),
        latent_dim=4,
        time_step=1.0,
        n_delays=2,
        physics_lifting_fn=lambda data: data.x.square(),
        physics_dim=2,
    )
    assert bool(torch.isfinite(model.encode_at(sequence, 5)).all())


def test_reaction_cards_with_a_fixed_input() -> None:
    card = copy.deepcopy(ReactionNetworkBenchmark.load_card("reaction_van_de_vusse_v1"))
    ranges = card["controls"]["ranges"]
    fixed = sum(ranges.pop("temperature_k")) / 2.0
    full = compute_card_oracle(
        ReactionNetworkBenchmark.load_card("reaction_van_de_vusse_v1")
    )
    card["controls"]["names"] = ["dilution_rate"]
    card["controls"]["fixed"] = {"temperature_k": fixed}
    assert compute_card_oracle(card)["timescales"] == full["timescales"]
    card["simulator"]["kind"] = "bdf"
    with pytest.raises(ValueError, match="simulator of a card"):
        ReactionNetworkBenchmark.generate_from_card(card, num_trajectories=1)


def test_datasets_accept_a_boolean_mask() -> None:
    dataset = ReactionNetworkBenchmark.generate(
        "reaction_chain_v1", num_trajectories=3, num_timesteps=4
    )
    kept = dataset.subset(torch.tensor([True, False, True]))
    torch.testing.assert_close(kept.concentrations, dataset.concentrations[[0, 2]])


def test_stiff_integration_accepts_one_time() -> None:
    pytest.importorskip("scipy")
    initial = torch.tensor([1.0, 0.0])
    states = integrate_reaction_system(
        first_order_chain(2), initial, torch.zeros(1), method="bdf"
    )
    torch.testing.assert_close(states, initial.double()[None])


def test_cached_hypergraph_matrix_cannot_be_overwritten() -> None:
    hyperedges = torch.stack([torch.arange(_NODES), torch.tensor([0, 0, 0, 1, 1, 1])])

    def matrix() -> torch.Tensor:
        return dense_hyperedge_normalized_adjacency(
            hyperedges, num_nodes=_NODES, dtype=torch.float32
        )

    expected = matrix().clone()
    matrix().zero_()
    torch.testing.assert_close(matrix(), expected)


@pytest.mark.parametrize("kind", [DiffConvEncoder, DiffConvDecoder])
def test_reach_of_diffusion_layers(kind) -> None:
    torch.manual_seed(0)
    encoder = kind(1, 32, 8, num_layers=2, diffusion_steps=3, activation="tanh")
    nodes = 12
    path = torch.stack([torch.arange(nodes - 1), torch.arange(1, nodes)])
    x = torch.rand(nodes, 1, requires_grad=True)
    out = encoder(x, torch.cat([path, path.flip(0)], dim=1))
    out[0].square().sum().backward()
    assert encoder.receptive_field_hops() == int(x.grad.abs().sum(1).nonzero().max())


def test_hierarchical_forecasts_need_only_the_edges_of_future_graphs() -> None:
    model = HierarchicalGraphKoopmanModel(_model(koopman="graph"), pool_ratios=(0.5,))
    start = Data(x=_features()[0], edge_index=_EDGES)
    edges_only = [Data(edge_index=_EDGES, num_nodes=_NODES)] * 2
    with_features = [Data(x=_features()[1], edge_index=_EDGES)] * 2
    first = model.predict(start, 2, future_topologies=edges_only)
    second = model.predict(start, 2, future_topologies=with_features)
    torch.testing.assert_close(first[-1].x, second[-1].x)


def test_a_ring_of_two_nodes_has_two_edges() -> None:
    assert ring_edge_index(2).tolist() == [[0, 1], [1, 0]]


def test_ddp_refuses_to_train_each_process_alone(monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(RuntimeError, match="process group"):
        prepare_ddp_model(_model(), device=torch.device("cpu"))
