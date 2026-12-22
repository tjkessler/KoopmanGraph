"""Calls on a trained model: evaluation mode, masks, weights, and exports."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data, HeteroData

from koopman_graph import (
    GATDecoder,
    GATEncoder,
    GNNDecoder,
    GNNEncoder,
    GraphKoopmanModel,
)
from koopman_graph.adaptation import KoopmanObserver
from koopman_graph.analysis import explain_representation, identify_sparse_dynamics
from koopman_graph.data import GraphDynamicsConfig, GraphSnapshotSequence
from koopman_graph.export import export_inference_module
from koopman_graph.mpc import KoopmanMPC
from koopman_graph.nn import (
    HypergraphDecoder,
    HypergraphEncoder,
    InvariantGeometryEncoder,
    RelGraphDecoder,
    RelGraphEncoder,
)

_RING = torch.stack([torch.arange(6), (torch.arange(6) + 1) % 6])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)
_HYPEREDGES = torch.stack([torch.arange(6), torch.tensor([0, 0, 0, 1, 1, 1])])


def _sequence(
    length: int = 6, controls: bool = False, **fields
) -> GraphSnapshotSequence:
    generator = torch.Generator().manual_seed(0)
    return GraphSnapshotSequence(
        [
            Data(x=torch.randn(6, 2, generator=generator), edge_index=_EDGES, **fields)
            for _ in range(length)
        ],
        control_inputs=(
            torch.randn(length, 1, generator=generator) if controls else None
        ),
    )


def _model_with_dropout() -> GraphKoopmanModel:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GATEncoder(2, 8, 3, dropout=0.5),
        GATDecoder(3, 8, 2, dropout=0.5),
        latent_dim=3,
        time_step=1.0,
        control_dim=1,
    )
    with torch.no_grad():
        model.koopman.B.normal_()
    return model


def _sindy(model: GraphKoopmanModel) -> torch.Tensor:
    report = identify_sparse_dynamics(model, _sequence(), threshold=0.0)
    return report.coefficients


def _filter(model: GraphKoopmanModel) -> torch.Tensor:
    return KoopmanObserver(model).filter(_sequence(controls=True)).latents


def _filter_with_jacobian(model: GraphKoopmanModel) -> torch.Tensor:
    observer = KoopmanObserver(model, observation_model="decoder_jacobian")
    return observer.smooth(_sequence(controls=True)).latents


def _impute(model: GraphKoopmanModel) -> torch.Tensor:
    return KoopmanObserver(model).impute(_sequence(controls=True))[2].x


def _plan(model: GraphKoopmanModel) -> torch.Tensor:
    controller = KoopmanMPC(model, 3, torch.eye(2), 0.1 * torch.eye(1))
    return controller.solve(_sequence()[0], torch.ones(2))


def _simulate(model: GraphKoopmanModel) -> torch.Tensor:
    controller = KoopmanMPC(model, 3, torch.eye(2), 0.1 * torch.eye(1))
    return controller.rollout(_sequence()[0], torch.ones(2), steps=2)[-1].x


def _adapt(model: GraphKoopmanModel) -> torch.Tensor:
    sequence = _sequence()
    model.enable_online_adaptation()
    model.adapt_step(sequence[0], sequence[1], control=torch.ones(1))
    return model.koopman.K.detach().clone()


@pytest.mark.parametrize(
    "call",
    [_sindy, _filter, _filter_with_jacobian, _impute, _plan, _simulate, _adapt],
)
def test_dropout_is_off_and_the_mode_is_restored(call) -> None:
    if call in (_plan, _simulate):
        pytest.importorskip("osqp")
    expected = call(_model_with_dropout().eval())
    model = _model_with_dropout().train()
    model.decoder.eval()
    assert torch.equal(call(model), expected)
    assert model.training and model.encoder.training
    assert not model.decoder.training


def test_explanations_use_edge_weights_and_keep_frozen_parameters() -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(2, 8, 3),
        GNNDecoder(3, 8, 2),
        latent_dim=3,
        time_step=1.0,
        koopman="graph",
    )
    model.encoder.requires_grad_(False)
    before = [parameter.requires_grad for parameter in model.parameters()]
    weight = torch.ones(12)
    weight[[2, 8]] = 0.0  # both directions of the edge between nodes 2 and 3
    graph = Data(x=_sequence()[0].x, edge_index=_EDGES, edge_weight=weight)
    for target in ("latent", "reconstruction", "one_step_forecast"):
        mask = explain_representation(model, graph, target=target, epochs=5).edge_mask
        assert torch.equal(mask > 0, weight > 0)
    assert [parameter.requires_grad for parameter in model.parameters()] == before


@pytest.mark.parametrize("kind", ["hypergraph", "geometry"])
def test_masked_training_keeps_the_fields_an_encoder_needs(kind: str) -> None:
    torch.manual_seed(0)
    if kind == "hypergraph":
        fields = {"hyperedge_index": _HYPEREDGES}
        modules = HypergraphEncoder(2, 8, 3), HypergraphDecoder(3, 8, 2)
        options = {"koopman": "hypergraph"}
    else:
        fields = {"pos": torch.randn(6, 3)}
        modules = InvariantGeometryEncoder(2, 8, 3), GNNDecoder(3, 8, 2)
        options = {}
    model = GraphKoopmanModel(*modules, latent_dim=3, time_step=1.0, **options)
    masks = torch.ones(6, 6, dtype=torch.bool)
    masks[:, 4] = False
    clean = _sequence(**fields)
    snapshots = [snapshot.clone() for snapshot in clean]
    for snapshot in snapshots:
        snapshot.x[4] = 99.0
    sequence = GraphSnapshotSequence(snapshots, observation_masks=masks)
    model.fit(sequence, epochs=1)
    blank = snapshots[2].clone()
    blank.x[4] = 0.0
    assert torch.equal(model.encode_at(sequence, 2), model.encode(blank))
    assert float(sequence[2].x[4, 0]) == 99.0


def test_stochastic_multiplex_forecasts_follow_the_mean() -> None:
    torch.manual_seed(0)
    options = {"num_relations": 1, "num_layers": 1}
    model = GraphKoopmanModel(
        RelGraphEncoder(2, 8, 3, **options),
        RelGraphDecoder(3, 8, 2, **options),
        latent_dim=3,
        time_step=0.5,
        koopman="hetero_graph",
        koopman_edge_types=(("node", "to", "node"),),
        dynamics_mode="stochastic",
    )
    graph = HeteroData()
    graph["node"].x = _sequence()[0].x
    graph["node", "to", "node"].edge_index = _EDGES
    expected = model.predict(graph, 3)
    actual = model.predict_at(graph, step_deltas=[0.5] * 3)
    noisy = model.predict(graph, 3, sample=True)
    assert not torch.allclose(noisy[-1]["node"].x, expected[-1]["node"].x)
    for left, right in zip(actual, expected, strict=True):
        assert torch.allclose(left["node"].x, right["node"].x)


@pytest.mark.parametrize("recursive", [True, False])
def test_export_matches_predict_or_refuses_predicted_edges(recursive: bool) -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(2, 8, 3),
        GNNDecoder(3, 8, 2),
        latent_dim=3,
        time_step=1.0,
        koopman="graph",
        graph_dynamics=GraphDynamicsConfig(recursive_training=recursive),
    ).eval()
    graph = _sequence()[0]
    if recursive:
        with pytest.raises(ValueError, match="predicts its edges"):
            export_inference_module(model, graph)
        return
    exported = export_inference_module(model, graph)
    assert torch.allclose(exported(graph.x), model.predict(graph, 1)[0].x, atol=1e-6)
