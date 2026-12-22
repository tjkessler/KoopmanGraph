"""Faults found by a third review, and fixes that no other test protected."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data, HeteroData

from koopman_graph import (
    GNNDecoder,
    GNNEncoder,
    GraphKoopmanModel,
    RelGraphDecoder,
    RelGraphEncoder,
)
from koopman_graph.adaptation import JointStateTopologyObserver, KoopmanObserver
from koopman_graph.analysis import (
    decode_mode_shapes,
    identify_sparse_dynamics,
    spectral_residuals,
)
from koopman_graph.analysis.causal_intervention import teaching_three_node_scm
from koopman_graph.analysis.resdmd import resdmd_from_encodings
from koopman_graph.analysis.transfer import evaluate_topology_transfer
from koopman_graph.baselines import (
    DMDBaseline,
    DMDcBaseline,
    GraphDMDBaseline,
    GraphVAMPBaseline,
)
from koopman_graph.baselines.gnn import STGCNBaseline
from koopman_graph.cli.config import ConfigError
from koopman_graph.cli.predict import load_sequence_from_path
from koopman_graph.data import (
    GraphDynamicsConfig,
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    WindowSampler,
)
from koopman_graph.data.construction import use_learned_graph
from koopman_graph.data.hetero_layout import mask_hetero_snapshot_features
from koopman_graph.data.sampling import SubgraphWindow
from koopman_graph.distributed import run_ddp_fit_loop
from koopman_graph.distributed.ddp import prepare_ddp_model
from koopman_graph.env import GraphKoopmanEnv
from koopman_graph.hierarchical import HierarchicalGraphKoopmanModel
from koopman_graph.losses import KoopmanSparsityLoss
from koopman_graph.metrics import _identity_resdmd, evaluate_forecast
from koopman_graph.mpc import KoopmanMPC
from koopman_graph.mpc.tube import _default_model_plant
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
)
from koopman_graph.operators.parametric import ParametricKoopmanOperator
from koopman_graph.operators.sparse_backend import sparse_leading_eigenvalues
from koopman_graph.training import ExtraLosses, LossWeights, compute_training_loss
from koopman_graph.training.objectives import (
    compute_eigenvalue_regularization_loss,
    compute_rollout_loss,
)
from koopman_graph.training.pair_objectives import (
    compute_autoencoding_sequence_loss,
    compute_backward_consistency_sequence_loss,
    compute_forward_consistency_sequence_loss,
    compute_process_noise_nll,
    compute_sequence_loss,
)
from koopman_graph.uq import (
    BayesianKoopmanUQ,
    EnsembleGraphKoopmanModel,
    LatentGaussianKoopmanUQ,
)

_NODES = 6
_RING = torch.stack([torch.arange(_NODES), (torch.arange(_NODES) + 1) % _NODES])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)
_LEARNED = {
    "koopman": "graph",
    "koopman_adjacency": "random_walk",
    "learn_topology": "self_adaptive",
}


def _features(steps: int = 12, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(steps, _NODES, 2, generator=generator)


def _sequence(edges: torch.Tensor = _EDGES, **fields: object) -> GraphSnapshotSequence:
    return GraphSnapshotSequence.from_arrays(_features(), edges, **fields)  # type: ignore[arg-type]


def _changing(first: torch.Tensor = _RING) -> GraphSnapshotSequence:
    return GraphSnapshotSequence(
        [
            Data(x=x, edge_index=_EDGES if t % 2 else first)
            for t, x in enumerate(_features())
        ],
        allow_dynamic_topology=True,
    )


def _model(**kwargs: object) -> GraphKoopmanModel:
    torch.manual_seed(0)
    return GraphKoopmanModel(
        GNNEncoder(2, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        **kwargs,  # type: ignore[arg-type]
    )


def _known_graph(**kwargs: object) -> GraphKoopmanModel:
    """Return a model whose learned graph already has its size."""
    model = _model(**_LEARNED, **kwargs)
    model.predict(_sequence()[0], 1)
    with torch.no_grad():
        for parameter in model.koopman.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
        model.adaptive_topology.source_embedding.mul_(10)
    return model


# Every parameter is trained.


@pytest.mark.parametrize(
    "options",
    [
        {"koopman": "graph"},
        _LEARNED,
        {"learn_topology": "self_adaptive"},
        {"koopman": "graph", "koopman_auto_orbits": True},
        {"koopman": "graph", "koopman_parameterization": "stable"},
        {"koopman": "graph", "koopman_adjacency": "dual_random_walk"},
        {"koopman": "graph", "koopman_filter_degree": 2},
        {"koopman": "graph", "koopman_sparsity": "distributed"},
        {"koopman": "graph", "dynamics_mode": "continuous"},
        {"koopman": "graph", "dynamics_mode": "stochastic"},
        {"koopman": "hodge"},
    ],
    ids=str,
)
def test_training_changes_every_parameter(options: dict[str, object]) -> None:
    model = _model(**options)
    model.fit(_sequence(), epochs=1, lr=1e-2)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.fit(_sequence(), epochs=3, lr=1e-2)
    unchanged = [
        name for name, p in model.named_parameters() if torch.equal(p, before[name])
    ]
    assert not unchanged


def test_one_fit_trains_the_learned_graph() -> None:
    graphs = []
    for epochs in (1, 20):
        model = _model(**_LEARNED)
        model.fit(_sequence(), epochs=epochs, lr=1e-2)
        graphs.append(model.adaptive_topology.dense_adjacency().detach())
    assert float((graphs[0] - graphs[1]).abs().max()) > 1e-3


def test_a_learned_graph_can_be_restored_from_the_first_epoch(tmp_path: Path) -> None:
    model = _model(**_LEARNED)
    # The loss grows, so the first epoch is the best.
    model.fit(
        _sequence(),
        epochs=3,
        lr=3.0,
        restore_best_weights=True,
        checkpoint_path=tmp_path / "model.pt",
    )
    loaded = GraphKoopmanModel.load(tmp_path / "model.pt")
    torch.testing.assert_close(
        loaded.adaptive_topology.dense_adjacency(),
        model.adaptive_topology.dense_adjacency(),
    )


@pytest.mark.parametrize("options", [_LEARNED, {"koopman_auto_orbits": True}], ids=str)
def test_lightning_refuses_parameters_that_it_would_not_train(options) -> None:
    pytest.importorskip("lightning")
    from koopman_graph.distributed import KoopmanLightningModule
    from koopman_graph.training.loop import bind_pending_orbit_ties

    model = _model(**{"koopman": "graph", **options})
    module = KoopmanLightningModule(model)
    with pytest.raises(RuntimeError, match="before training"):
        module.configure_optimizers()
    bind_pending_orbit_ties(model, [_sequence()])
    trained = module.configure_optimizers().param_groups[0]["params"]
    assert {id(p) for p in trained} == {id(p) for p in model.parameters()}


def test_ddp_keeps_the_weights_with_the_best_loss() -> None:
    model = _model(koopman="graph")
    history = run_ddp_fit_loop(
        model, [_sequence()], epochs=4, lr=0.3, restore_best_weights=True, device="cpu"
    )
    loss = compute_training_loss(model.eval(), _sequence(), LossWeights())
    fresh = _model(koopman="graph")
    other = fresh.fit(_sequence(), epochs=4, lr=0.3, restore_best_weights=True)
    assert history.loss == pytest.approx(other.loss)
    expected = compute_training_loss(fresh.eval(), _sequence(), LossWeights())
    assert float(loss.total) == pytest.approx(float(expected.total))


def test_ddp_refuses_an_unsavable_model_before_training(tmp_path: Path) -> None:
    class Mine(GNNEncoder):
        """A class that checkpoints cannot store."""

    model = GraphKoopmanModel(
        Mine(2, 4, 2), GNNDecoder(2, 4, 2), latent_dim=2, time_step=1.0
    )
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(TypeError, match="Mine"):
        run_ddp_fit_loop(
            model, [_sequence()], epochs=2, checkpoint_path=tmp_path / "a.pt"
        )
    for parameter, start in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter.detach(), start)


def test_an_empty_world_size_means_one_process(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "")
    model = _model()
    assert prepare_ddp_model(model, device=torch.device("cpu")) is model


# Relations keep their matrices.


def _typed(names: list[str] | None, count: int, **options: object) -> GraphKoopmanModel:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        RelGraphEncoder(2, 4, 2, num_relations=count),
        RelGraphDecoder(2, 4, 2, num_relations=count),
        latent_dim=2,
        time_step=1.0,
        koopman="hetero_graph",
        koopman_edge_types=(
            None if names is None else [("node", name, "node") for name in names]
        ),
        **options,  # type: ignore[arg-type]
    )
    with torch.no_grad():
        for parameter in model.koopman.parameters():
            parameter.copy_(torch.randn_like(parameter))
    return model


def _typed_snapshot(names: list[str]) -> HeteroData:
    data = HeteroData()
    data["node"].x = _features()[0]
    for shift, name in enumerate(names, start=1):
        nodes = torch.arange(_NODES)
        data["node", name, "node"].edge_index = torch.stack(
            [nodes, (nodes + shift) % _NODES]
        )
    return data


@pytest.mark.parametrize("names", [["b", "a"], [f"r{i}" for i in range(12)]])
def test_checkpoints_with_unsorted_relations_keep_their_forecast(
    names: list[str], tmp_path: Path
) -> None:
    model = _typed(names, len(names))
    snapshot = _typed_snapshot(names)
    expected = model.predict(snapshot, 3)[-1]["node"].x
    path = tmp_path / "model.pt"
    model.save(path, format="legacy_pt")
    new = GraphKoopmanModel.load(path).predict(snapshot, 3)[-1]["node"].x
    torch.testing.assert_close(new, expected)

    # Version 0.16 stored the names as given, with the matrices in sorted order.
    payload = torch.load(path, weights_only=False)
    payload["config"]["edge_types"] = [["node", name, "node"] for name in names]
    old_names = dict(zip(sorted(names), names, strict=True))
    state = {}
    for key, value in payload["state_dict"].items():
        for new_name, old_name in old_names.items():
            prefix = f"koopman._rel.node__{new_name}__node."
            if key.startswith(prefix):
                rest = key[len(prefix) :]
                key = f"koopman._rel.node__{old_name}__node.{rest}"
                break
        state[key] = value
    payload["state_dict"] = state
    torch.save(payload, path)
    old = GraphKoopmanModel.load(path).predict(snapshot, 3)[-1]["node"].x
    torch.testing.assert_close(old, expected)


@pytest.mark.parametrize("names", [["z"], ["a", "m", "z"]])
def test_models_with_added_reverse_relations_can_be_loaded(
    names: list[str], tmp_path: Path
) -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        RelGraphEncoder(2, 4, 2, num_relations=len(names)),
        RelGraphDecoder(2, 4, 2, num_relations=len(names)),
        latent_dim=2,
        time_step=1.0,
        koopman="hetero_graph",
        koopman_edge_types=[("node", name, "node") for name in names],
        koopman_synthesize_reverse_relations=True,
    )
    with torch.no_grad():
        for parameter in model.koopman.parameters():
            parameter.copy_(torch.randn_like(parameter))
    snapshot = _typed_snapshot(names)
    for name in names:
        edges = snapshot["node", name, "node"].edge_index
        snapshot["node", f"rev_{name}", "node"].edge_index = edges.flip(0)
    model.save(tmp_path / "model")
    loaded = GraphKoopmanModel.load(tmp_path / "model")
    torch.testing.assert_close(
        loaded.predict(snapshot, 3)[-1]["node"].x,
        model.predict(snapshot, 3)[-1]["node"].x,
    )


def test_many_unnamed_relations_work_with_a_named_node_type() -> None:
    model = _typed(None, 12, koopman_node_types=("n",))
    names = [relation for _, relation, _ in model.koopman.edge_types]
    assert names == sorted(names)
    default = HeteroGraphKoopmanOperator(2, num_relations=12).edge_types
    assert [name for _, name, _ in default] == names


@pytest.mark.parametrize(
    "operator",
    [
        HeteroGraphKoopmanOperator(
            2, num_relations=2, relation_tying="basis", basis_size=2
        ),
        ContinuousHeteroGraphKoopmanOperator(
            2, num_relations=2, relation_tying="basis", basis_size=2
        ),
    ],
    ids=lambda operator: type(operator).__name__,
)
def test_a_failed_write_of_shared_matrices_changes_nothing(operator) -> None:
    before = [p.detach().clone() for p in operator.parameters()]
    with pytest.raises(ValueError):
        operator.set_basis_factors(
            [torch.full((2, 2), 9.0), torch.zeros(3, 3)], torch.ones(2, 2)
        )
    for parameter, start in zip(operator.parameters(), before, strict=True):
        torch.testing.assert_close(parameter.detach(), start)


# Learned graphs are used for the step and the decoder, and only there.


def test_physics_features_keep_the_edges_of_the_data() -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(2, 4, 2),
        GNNDecoder(4, 4, 2),
        latent_dim=4,
        time_step=1.0,
        physics_preset="graph_laplacian",
        physics_dim=2,
        **_LEARNED,  # type: ignore[arg-type]
    )
    sequence = _sequence()
    model.predict(sequence[0], 1)
    loss = compute_training_loss(model, sequence, LossWeights(reconstruction=1.0))
    errors = [
        (model.predict(sequence[t], 1)[0].x - sequence[t + 1].x).square().mean()
        for t in range(11)
    ]
    assert float(loss.total) == pytest.approx(
        float(torch.stack(errors).mean()), rel=1e-5
    )
    # With tiny observation noise the filtered state is the encoded reading.
    latents = KoopmanObserver(model, observation_noise=1e-9).filter(sequence).latents
    torch.testing.assert_close(
        latents[3], model.encode(sequence[3]).detach(), atol=1e-3, rtol=1e-3
    )


def test_known_equations_get_the_edges_of_the_data() -> None:
    seen: dict[str, list[torch.Tensor]] = {"pde": [], "lie": []}

    def residual(prediction: torch.Tensor, snapshot: Data) -> torch.Tensor:
        seen["pde"].append(snapshot.edge_index)
        return prediction

    def velocity(snapshot: Data) -> torch.Tensor:
        seen["lie"].append(snapshot.edge_index)
        return snapshot.x

    extra = ExtraLosses(pde_residual_fn=residual, lie_dynamics_fn=velocity)
    model = _known_graph()
    compute_training_loss(model, _sequence(), LossWeights(pde=1.0), extra_losses=extra)
    continuous = _model(learn_topology="self_adaptive", dynamics_mode="continuous")
    compute_training_loss(
        continuous, _sequence(), LossWeights(lie=1.0), extra_losses=extra
    )
    for edges in seen.values():
        assert edges
        assert all(torch.equal(value, _EDGES) for value in edges)


def test_each_loss_term_uses_the_learned_graph() -> None:
    terms = {
        "one step": compute_sequence_loss,
        "forward": compute_forward_consistency_sequence_loss,
        "backward": compute_backward_consistency_sequence_loss,
        "autoencoding": compute_autoencoding_sequence_loss,
        "rollout": lambda m, s: compute_rollout_loss(
            m, s, horizon=3, start_indices=[0, 4]
        ),
        "one rollout": lambda m, s: compute_rollout_loss(
            m, s, horizon=3, start_indices=[2]
        ),
        "eigenvalue": compute_eigenvalue_regularization_loss,
    }
    model = _known_graph()
    with torch.no_grad():
        model.koopman.set_dense_matrices(1.5 * torch.eye(2), 0.5 * torch.eye(2))
    for name, term in terms.items():
        values = [float(term(model, _sequence(edges))) for edges in (_EDGES, _RING)]
        assert values[0] == pytest.approx(values[1]), name
        assert values[0] > 0, name
    noisy = _known_graph(dynamics_mode="stochastic")
    values = [
        float(compute_process_noise_nll(noisy, _sequence(edges)))
        for edges in (_EDGES, _RING)
    ]
    assert values[0] == pytest.approx(values[1])


def test_the_learned_graph_is_replaced_when_it_has_changed() -> None:
    model = _known_graph()
    first = use_learned_graph(model, _sequence())
    assert use_learned_graph(model, first) is first
    with torch.no_grad():
        model.adaptive_topology.source_embedding.mul_(-1)
    second = use_learned_graph(model, first)
    torch.testing.assert_close(
        second[0].edge_weight, model.materialize_learned_topology(second[0])[1]
    )
    assert not torch.allclose(second[0].edge_weight, first[0].edge_weight)
    other = _known_graph()
    assert use_learned_graph(other, second) is not second


def test_analysis_and_adaptation_use_the_learned_graph() -> None:
    reports = [
        identify_sparse_dynamics(
            _known_graph(), _sequence(edges), library="graph", degree=1, threshold=0.0
        ).coefficients
        for edges in (_EDGES, _RING)
    ]
    torch.testing.assert_close(*reports)
    fitted = []
    for edges in (_EDGES, _RING):
        model = _known_graph()
        JointStateTopologyObserver(model, em_iterations=2).filter_and_adapt(
            _sequence(edges)
        )
        fitted.append(model.koopman.K_nbr.detach())
    torch.testing.assert_close(*fitted)


def test_control_and_mode_shapes_use_the_learned_graph() -> None:
    results: dict[str, list[torch.Tensor]] = {"plan": [], "run": [], "modes": []}
    for edges in (_EDGES, _RING):
        torch.manual_seed(0)
        model = _model(learn_topology="self_adaptive", control_dim=1)
        start = _sequence(edges)[0]
        controller = KoopmanMPC(model, 3, torch.eye(2), torch.eye(1))
        reference = torch.zeros(4, 2)
        results["plan"].append(controller.solve(start, reference))
        results["run"].append(controller.rollout(start, reference, steps=2)[-1].x)
        applied = _default_model_plant(model, start, torch.ones(1)).x
        forecast = model.predict(start, 1, controls=[torch.ones(1)])[0].x
        torch.testing.assert_close(applied, forecast)
        results["modes"].append(decode_mode_shapes(_known_graph(), start).abs())
    for first, second in results.values():
        torch.testing.assert_close(first, second)


def test_imputed_values_are_decoded_with_the_learned_graph() -> None:
    observed = torch.ones(12, _NODES, dtype=torch.bool)
    observed[3, 2] = False
    filled = []
    for edges in (_EDGES, _RING):
        observer = KoopmanObserver(_known_graph())
        sequence = _sequence(edges, observation_masks=observed)
        filled.append(observer.impute(sequence)[3].x)
    torch.testing.assert_close(*filled)


def test_state_estimators_refuse_predicted_edges() -> None:
    model = _model(
        koopman="graph", graph_dynamics=GraphDynamicsConfig(recursive_training=True)
    )
    for build in (KoopmanObserver, JointStateTopologyObserver, BayesianKoopmanUQ):
        with pytest.raises(ValueError, match="recursive_training"):
            build(model)


def test_bayesian_fit_accepts_snapshots_without_edges() -> None:
    class NodeWise(torch.nn.Module):
        """Encoder or decoder that ignores the graph."""

        def __init__(self) -> None:
            super().__init__()
            self.layer = torch.nn.Linear(2, 2)

        def forward(self, x, edge_index=None, edge_weight=None) -> torch.Tensor:
            return self.layer(x.x if isinstance(x, Data) else x)

    model = _model()
    model.encoder, model.decoder = NodeWise(), NodeWise()
    snapshots = [Data(x=x) for x in _features()]
    fitted = BayesianKoopmanUQ(model).fit_posterior([snapshots])
    with_edges = BayesianKoopmanUQ(model).fit_posterior([_sequence()])
    assert float(fitted.noise_std.mean()) == pytest.approx(
        float(with_edges.noise_std.mean())
    )


# Input checks refuse what harms the fit, and nothing else.


def _controlled(position: int) -> GraphSnapshotSequence:
    controls = torch.linspace(0, 1, 12)[:, None].clone()
    controls[position] = float("nan")
    return _sequence(control_inputs=controls)


def test_the_last_control_may_be_missing() -> None:
    model = _model(control_dim=1)
    history = model.fit(_controlled(-1), epochs=1)
    assert math.isfinite(history.loss[0])
    DMDcBaseline().fit(_controlled(-1))
    with pytest.raises(ValueError, match="Controls must be finite"):
        DMDcBaseline().fit(_controlled(4))


def test_baselines_check_only_what_they_use() -> None:
    weights = torch.ones(12)
    weights[3] = float("nan")
    with pytest.warns(UserWarning, match="ignores control_inputs"):
        DMDBaseline().fit(_controlled(4))
    DMDBaseline().fit(_sequence(edge_weight=weights))
    with pytest.raises(ValueError, match="Edge weights must be finite"):
        GraphDMDBaseline().fit(_sequence(edge_weight=weights))


def test_messages_name_the_data_with_missing_values() -> None:
    features = _features()
    features[3, 1, 0] = float("nan")
    broken = GraphSnapshotSequence.from_arrays(features, _EDGES)
    with pytest.raises(ValueError, match="validation trajectory 0"):
        _model().fit(_sequence(), validation_sequence=broken, epochs=1)
    sampler = WindowSampler(broken, window_length=4)
    with pytest.raises(ValueError, match="sampler trajectory 0"):
        _model().fit(_sequence(), sampler=sampler, epochs=1)
    with pytest.raises(ValueError, match="Features must be finite"):
        GraphVAMPBaseline(2, 4, 2).fit(broken, lag=1, epochs=1)
    with pytest.raises(ValueError, match="Features must be finite"):
        STGCNBaseline(2, 4, 2, history_len=3).fit(broken, epochs=1)


def test_missing_edge_weights_of_typed_data_are_found() -> None:
    snapshots = []
    for features in _features():
        data = _typed_snapshot(["a"])
        data["node"].x = features
        data["node", "a", "node"].edge_weight = torch.ones(_NODES)
        snapshots.append(data)
    for data in snapshots:
        data["node", "a", "node"].edge_weight[2] = float("inf")
    with pytest.raises(ValueError, match="Edge weights must be finite"):
        _typed(["a"], 1).fit(HeteroGraphSnapshotSequence(snapshots), epochs=1)


# Scoring any forecaster.


def test_neural_baselines_can_be_scored_on_changing_graphs() -> None:
    torch.manual_seed(0)
    weights = [
        Data(x=x, edge_index=_EDGES, edge_weight=torch.full((12,), 1.0 + t))
        for t, x in enumerate(_features())
    ]
    sequence = GraphSnapshotSequence(weights, allow_dynamic_topology=True)
    model = STGCNBaseline(2, 4, 2, history_len=3)
    model.fit(_sequence(), epochs=1)
    result = evaluate_forecast(model, sequence, horizons=[1, 2])
    assert result.horizons[0].mae > 0


def test_future_graphs_reach_a_forecaster_with_any_options() -> None:
    received = []

    class Mine:
        def predict(self, graph: Data, steps: int, **options: object) -> list[Data]:
            received.append(options.get("future_topologies"))
            return [graph] * steps

    evaluate_forecast(Mine(), _changing(), horizons=[2])
    assert all(len(graphs) == 2 for graphs in received)
    torch.testing.assert_close(received[0][0].edge_index, _EDGES)


def test_typed_loss_uses_the_graph_after_the_step() -> None:
    names = ["a"]
    model = _typed(names, 1)
    snapshots = []
    for t, features in enumerate(_features()[:4]):
        data = _typed_snapshot(names)
        data["node"].x = features
        if t % 2:
            store = data["node", "a", "node"]
            store.edge_index = store.edge_index.flip(0)
        snapshots.append(data)
    sequence = HeteroGraphSnapshotSequence(snapshots, allow_dynamic_topology=True)
    errors = [
        (
            model.predict(sequence[t], 1, future_topologies=[sequence[t + 1]])[0][
                "node"
            ].x
            - sequence[t + 1]["node"].x
        )
        .square()
        .mean()
        for t in range(3)
    ]
    assert float(compute_sequence_loss(model, sequence)) == pytest.approx(
        float(torch.stack(errors).mean()), rel=1e-5
    )


def test_transfer_errors_use_the_controls() -> None:
    controls = 5.0 * torch.randn(12, 1, generator=torch.Generator().manual_seed(0))
    errors = []
    for scale in (1.0, 0.0):
        holdout = _sequence(control_inputs=scale * controls)
        report = evaluate_topology_transfer(
            _model(koopman="graph", control_dim=1),
            _sequence(control_inputs=controls),
            holdout,
            holdout,
            steps=3,
            epochs=2,
        )
        errors.append(report.transfer_mse["graph"])
    assert errors[0] != pytest.approx(errors[1], rel=1e-4)


# Residuals, penalties, and intervals.


def test_residuals_in_evaluate_skip_the_padded_start() -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(6, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        n_delays=3,
    )
    sequence = _sequence()
    report = _identity_resdmd(model, sequence)
    states = [model.encode_at(sequence, t).detach() for t in range(2, 12)]
    expected = resdmd_from_encodings(torch.stack(states), pool_nodes=True)
    torch.testing.assert_close(report.residuals, expected.residuals)


def test_spectral_residuals_need_only_an_encoder_and_a_matrix() -> None:
    model = _model()

    class Minimal:
        """The documented minimum, without ``is_continuous``."""

        def __init__(self) -> None:
            for name in ("encode", "encode_at", "spectrum", "koopman", "time_step"):
                setattr(self, name, getattr(model, name))
            self.n_delays = 1
            self.training = False

        def eval(self) -> None:
            """Do nothing."""

        def train(self, mode: bool = True) -> None:
            """Do nothing."""

    full = spectral_residuals(model, _sequence())
    small = spectral_residuals(Minimal(), _sequence())  # type: ignore[arg-type]
    torch.testing.assert_close(small.residuals, full.residuals)


def test_spectral_residuals_warn_about_controls() -> None:
    with pytest.warns(UserWarning, match="without controls"):
        spectral_residuals(
            _model(control_dim=1), _sequence(control_inputs=torch.ones(12, 1))
        )


@pytest.mark.parametrize(
    ("operator", "name"),
    [
        (ContinuousGraphKoopmanOperator(2, adjacency="dual_random_walk"), "L_bwd"),
        (HypergraphKoopmanOperator(2, incidence_mode="dual_random_walk"), "K_bwd"),
    ],
    ids=["continuous", "hypergraph"],
)
def test_sparsity_counts_the_upstream_matrix(operator, name: str) -> None:
    before = float(KoopmanSparsityLoss()(operator))
    with torch.no_grad():
        operator._bwd.K.fill_(100.0) if hasattr(
            operator._bwd, "K"
        ) else operator._bwd.L.fill_(100.0)
    assert float(getattr(operator, name).mean()) == pytest.approx(100.0)
    assert float(KoopmanSparsityLoss()(operator)) > before + 10


def test_gaussian_intervals_keep_double_precision() -> None:
    model = _model(dynamics_mode="stochastic").double()
    snapshot = Data(x=_features()[0].double(), edge_index=_EDGES)
    interval = LatentGaussianKoopmanUQ(model).predict_interval(snapshot, steps=2)
    assert interval.lower[0].x.dtype == torch.float64
    assert bool((interval.lower[0].x <= interval.upper[0].x).all())


def test_ensemble_calibration_warns_about_uneven_times() -> None:
    times = torch.arange(12.0)
    times[5:] += 3.0
    ensemble = EnsembleGraphKoopmanModel(
        [_model(dynamics_mode="continuous"), _model(dynamics_mode="continuous")]
    )
    with pytest.warns(UserWarning, match="calibrate_residuals"):
        ensemble.calibrate_residuals([_sequence(timestamps=times)], steps=2)


# Small things.


def test_large_length_scales_do_not_overflow() -> None:
    operator = ParametricKoopmanOperator(2)
    for value in (1000.0, 0.5, 1e-3):
        operator.set_lengthscale(value)
        assert float(operator.lengthscale) == pytest.approx(value, rel=1e-3)


def test_teaching_model_keeps_the_exact_weight() -> None:
    assert float(teaching_three_node_scm(edge_weight=0.1).weights[0, 1]) == 0.1


def test_environments_refuse_delay_models() -> None:
    model = GraphKoopmanModel(
        GNNEncoder(6, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        n_delays=3,
        control_dim=1,
    )
    with pytest.raises(ValueError, match="n_delays > 1"):
        GraphKoopmanEnv(model, _sequence(), lambda snapshot, step: 0.0)


def test_predict_command_checks_its_data_section(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text('{"data": {"kind": "ieee118", "no_such_key": 1}}')
    with pytest.raises(ConfigError, match="no_such_key"):
        load_sequence_from_path(path)


def test_masked_typed_snapshots_keep_global_fields() -> None:
    data = _typed_snapshot(["a"])
    data.day = 4
    observed = torch.ones(_NODES, dtype=torch.bool)
    observed[2] = False
    masked = mask_hetero_snapshot_features(data, {"node": observed})
    assert masked.day == 4
    assert float(masked["node"].x[2].abs().sum()) == 0


def test_slices_of_sampled_windows_keep_changing_graphs() -> None:
    window = SubgraphWindow(
        list(_changing()),
        loss_nodes=torch.arange(_NODES) < 3,
        allow_dynamic_topology=True,
    )
    part = window.slice(2, 5)
    assert part.is_dynamic_topology
    torch.testing.assert_close(part[1].edge_index, _EDGES)


def test_leading_eigenvalues_have_the_requested_number() -> None:
    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(40, 40, dtype=torch.float64, generator=generator)
    exact = torch.linalg.eigvals(matrix).abs().sort(descending=True).values
    for count in range(1, 9):
        values = sparse_leading_eigenvalues(matrix, num_modes=count)
        assert values.shape == (count,)
        torch.testing.assert_close(values.abs(), exact[:count])


def test_typed_future_graphs_need_no_features() -> None:
    hierarchical = HierarchicalGraphKoopmanModel(_typed(["a"], 1), pool_ratios=(0.5,))
    origin = _typed_snapshot(["a"])
    bare = copy.deepcopy(origin)
    del bare["node"].x
    bare["node"].num_nodes = _NODES
    expected = hierarchical.predict(origin, 2, future_topologies=[origin] * 2)
    actual = hierarchical.predict(origin, 2, future_topologies=[bare] * 2)
    torch.testing.assert_close(actual[-1]["node"].x, expected[-1]["node"].x)
