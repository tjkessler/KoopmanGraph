"""Sibling cases that the first corrections missed, found by a second review."""

from __future__ import annotations

import csv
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
from koopman_graph.analysis import identify_sparse_dynamics
from koopman_graph.baselines import DMDBaseline, GraphDMDBaseline, GraphVAMPBaseline
from koopman_graph.data import (
    GraphSnapshotSequence,
    HeteroGraphSnapshotSequence,
    MultiTrajectory,
)
from koopman_graph.datasets.download import download_url_to_path
from koopman_graph.losses import EigenvalueRegularizationLoss, KoopmanSparsityLoss
from koopman_graph.losses.regularization import EigenvaluePenaltySkippedWarning
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousHeteroGraphKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HypergraphKoopmanOperator,
)
from koopman_graph.tracking.csv import CSV_FIT_FIELDNAMES, CsvFitLogger
from koopman_graph.training import LossWeights, compute_training_loss
from koopman_graph.uq import BayesianKoopmanUQ, EnsembleGraphKoopmanModel

_NODES = 6
_RING = torch.stack([torch.arange(_NODES), (torch.arange(_NODES) + 1) % _NODES])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)
_GROUPS = [[0, 1, 2], [3, 4, 5]]


def _features(steps: int = 12, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(steps, _NODES, 2, generator=generator)


def _sequence(edges: torch.Tensor = _EDGES, **fields: object) -> GraphSnapshotSequence:
    return GraphSnapshotSequence.from_arrays(_features(), edges, **fields)  # type: ignore[arg-type]


def _model(**kwargs: object) -> GraphKoopmanModel:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(2, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        **kwargs,  # type: ignore[arg-type]
    )
    with torch.no_grad():
        for parameter in model.koopman.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    return model


def _learned() -> GraphKoopmanModel:
    model = _model(
        koopman="graph",
        koopman_adjacency="random_walk",
        learn_topology="self_adaptive",
    )
    model.predict(_sequence()[0], 1)  # fixes the number of nodes
    return model


def test_a_learned_graph_is_used_in_training_as_in_forecasts() -> None:
    weights = LossWeights(
        reconstruction=1.0, forward=1.0, backward=1.0, rollout=1.0, autoencoding=1.0
    )
    model = _learned()
    with_ring = compute_training_loss(model, _sequence(), weights).to_floats()
    without = compute_training_loss(model, _sequence(_RING), weights).to_floats()
    assert with_ring == pytest.approx(without)
    sequence = _sequence()
    errors = [
        (model.predict(sequence[t], 1)[0].x - sequence[t + 1].x).square().mean()
        for t in range(11)
    ]
    assert with_ring["reconstruction"] == pytest.approx(
        float(torch.stack(errors).mean()), rel=1e-5
    )


def test_learned_graphs_are_trained_through_the_operator() -> None:
    model = _learned()
    compute_training_loss(
        model, _sequence(), LossWeights(reconstruction=0.0, forward=1.0)
    ).total.backward()
    assert float(model.adaptive_topology.source_embedding.grad.abs().sum()) > 0


def test_state_estimates_use_the_learned_graph() -> None:
    model = _learned()
    first = KoopmanObserver(model).filter(_sequence()).latents
    torch.testing.assert_close(
        first, KoopmanObserver(model).filter(_sequence(_RING)).latents
    )
    means = [
        BayesianKoopmanUQ(model).fit_posterior([_sequence(edges)]).noise_std
        for edges in (_EDGES, _RING)
    ]
    torch.testing.assert_close(torch.as_tensor(means[0]), torch.as_tensor(means[1]))


def test_joint_observer_refuses_the_laplacian_operator() -> None:
    with pytest.raises(ValueError, match="HodgeKoopmanOperator"):
        JointStateTopologyObserver(_model(koopman="hodge"))


def test_continuous_typed_operators_refuse_random_walk_between_widths() -> None:
    with pytest.raises(ValueError, match="random_walk"):
        ContinuousHeteroGraphKoopmanOperator(
            2,
            num_relations=1,
            node_types=("a", "b"),
            edge_types=[("a", "to", "b")],
            latent_dims={"a": 2, "b": 3},
            normalization="random_walk",
        )


def test_typed_penalties_see_every_node_group() -> None:
    operator = HeteroGraphKoopmanOperator(
        2, num_relations=1, orbit_partition=_GROUPS, sparsity="distributed"
    )
    before = float(KoopmanSparsityLoss()(operator))
    with torch.no_grad():
        operator._orbit_selves[1].K.fill_(100.0)
    assert float(KoopmanSparsityLoss()(operator)) > before + 10
    with pytest.warns(EigenvaluePenaltySkippedWarning):
        EigenvalueRegularizationLoss()(
            operator, edge_indices=[_EDGES], num_nodes=_NODES
        )


def test_injected_operators_need_sorted_relations() -> None:
    def build(names: list[str]) -> GraphKoopmanModel:
        operator = HeteroGraphKoopmanOperator(
            2, num_relations=2, edge_types=[("node", n, "node") for n in names]
        )
        return GraphKoopmanModel(
            RelGraphEncoder(2, 4, 2, num_relations=2),
            RelGraphDecoder(2, 4, 2, num_relations=2),
            latent_dim=2,
            time_step=1.0,
            koopman=operator,
        )

    build(["r1", "r2"])
    with pytest.raises(ValueError, match="sorted"):
        build(["r2", "r1"])


@pytest.mark.parametrize("where", ["validation", "controls", "weights"])
def test_missing_values_are_found_wherever_they_are(where: str) -> None:
    bad = torch.tensor(float("nan"))
    features, controls, weights = _features(), torch.zeros(12, 1), torch.ones(12)
    if where == "validation":
        features[3, 1, 0] = bad
    elif where == "controls":
        controls[3] = bad
    else:
        weights[3] = bad
    broken = GraphSnapshotSequence.from_arrays(
        features, _EDGES, edge_weight=weights, control_inputs=controls
    )
    good = _sequence(edge_weight=torch.ones(12), control_inputs=torch.zeros(12, 1))
    model = _model(control_dim=1)
    with pytest.raises(ValueError, match="must be finite"):
        if where == "validation":
            model.fit(good, validation_sequence=broken, epochs=1)
        else:
            model.fit(broken, epochs=1)


def test_missing_values_in_typed_data_are_found() -> None:
    snapshots = []
    for features in _features():
        data = HeteroData()
        data["node"].x = features.clone()
        data["node", "to", "node"].edge_index = _EDGES
        snapshots.append(data)
    snapshots[4]["node"].x[2, 1] = float("nan")
    model = GraphKoopmanModel(
        RelGraphEncoder(2, 4, 2, num_relations=1),
        RelGraphDecoder(2, 4, 2, num_relations=1),
        latent_dim=2,
        time_step=1.0,
        koopman="hetero_graph",
    )
    with pytest.raises(ValueError, match="node 2 of type 'node'"):
        model.fit(HeteroGraphSnapshotSequence(snapshots), epochs=1)


def _changing_weights() -> GraphSnapshotSequence:
    return GraphSnapshotSequence(
        [
            Data(x=x, edge_index=_EDGES, edge_weight=torch.full((12,), 1.0 + t))
            for t, x in enumerate(_features())
        ],
        allow_dynamic_topology=True,
    )


def test_models_without_future_graphs_can_be_scored_on_changing_weights() -> None:
    class HoldLast:
        def predict(self, graph: Data, steps: int) -> list[Data]:
            return [graph] * steps

    fitted = DMDBaseline().fit(_sequence())
    for model in (HoldLast(), fitted, GraphDMDBaseline().fit(_changing_weights())):
        result = evaluate_forecast(model, _changing_weights(), horizons=[1])
        assert result.horizons[0].mae > 0


@pytest.mark.parametrize("kind", ["dual_random_walk", "node groups", "typed"])
def test_distributed_eigenvalue_penalty_can_be_trained(kind: str) -> None:
    operator: torch.nn.Module
    if kind == "typed":
        operator = HeteroGraphKoopmanOperator(
            2, num_relations=1, sparsity="distributed"
        )
        graph = {"edge_indices": [_EDGES], "num_nodes": _NODES}
    else:
        operator = GraphKoopmanOperator(
            2,
            sparsity="distributed",
            adjacency="dual_random_walk" if kind != "node groups" else "symmetric",
            orbit_partition=_GROUPS if kind == "node groups" else None,
        )
        graph = {"edge_index": _EDGES, "num_nodes": _NODES}
    with torch.no_grad():
        for parameter in operator.parameters():
            parameter.add_(torch.randn_like(parameter))
    penalty = EigenvalueRegularizationLoss()(operator, **graph)
    penalty.backward()
    assert float(penalty.detach()) > 0
    assert any(p.grad is not None and p.grad.any() for p in operator.parameters())


def test_an_unsavable_model_is_refused_before_training(tmp_path: Path) -> None:
    class Mine(GNNEncoder):
        """A class that checkpoints cannot store."""

    model = GraphKoopmanModel(
        Mine(2, 4, 2), GNNDecoder(2, 4, 2), latent_dim=2, time_step=1.0
    )
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(TypeError, match="Mine"):
        model.fit(_sequence(), epochs=2, checkpoint_path=tmp_path / "model.pt")
    for parameter, start in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter.detach(), start)


def test_graph_vamp_names_the_problem_with_several_trajectories() -> None:
    with pytest.raises(TypeError, match="MultiTrajectory|one trajectory"):
        GraphVAMPBaseline(2, 4, 2).fit(MultiTrajectory([_sequence()] * 2), lag=1)


@pytest.mark.parametrize(
    "operator",
    [
        GraphKoopmanOperator(2),
        HypergraphKoopmanOperator(2),
        ContinuousGraphKoopmanOperator(2),
        HeteroGraphKoopmanOperator(2, num_relations=1),
        ContinuousHeteroGraphKoopmanOperator(2, num_relations=1),
    ],
    ids=lambda operator: type(operator).__name__,
)
def test_a_failed_write_of_several_matrices_changes_nothing(operator) -> None:
    before = [p.detach().clone() for p in operator.parameters()]
    wrong = torch.zeros(3, 3)
    neighbors = [wrong] if "Hetero" in type(operator).__name__ else wrong
    with pytest.raises(ValueError):
        operator.set_dense_matrices(torch.full((2, 2), 9.0), neighbors)
    for parameter, start in zip(operator.parameters(), before, strict=True):
        torch.testing.assert_close(parameter.detach(), start)


def test_log_files_of_another_version_are_not_extended(tmp_path: Path) -> None:
    path = tmp_path / "log.csv"
    path.write_text("epoch,train_total\n0,1.0\n")
    with pytest.raises(ValueError, match="other columns"):
        CsvFitLogger(path, overwrite=False).on_fit_start(model=None, fit_kwargs={})
    path.unlink()
    for _ in range(2):
        logger = CsvFitLogger(path, overwrite=False)
        logger.on_fit_start(model=None, fit_kwargs={})
        logger._file.close()
    with path.open(newline="") as file:
        assert list(csv.reader(file)) == [list(CSV_FIT_FIELDNAMES)]


def test_sparse_dynamics_of_delay_models_skip_the_padded_start() -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(6, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        n_delays=3,
    )
    sequence = _sequence()
    latents = torch.stack([model.encode_at(sequence, t) for t in range(2, 12)])
    left, right = latents[:-1].flatten(0, 1), latents[1:].flatten(0, 1)
    library = torch.cat([torch.ones(len(left), 1), left], dim=1)
    exact = torch.linalg.lstsq(library, right).solution.detach()
    report = identify_sparse_dynamics(model, sequence, degree=1, threshold=0.0)
    torch.testing.assert_close(report.coefficients.float(), exact, atol=1e-3, rtol=1e-3)


def test_a_download_with_the_wrong_checksum_is_deleted(tmp_path: Path) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"data")
    with pytest.raises(ValueError, match="SHA256"):
        download_url_to_path(
            source.as_uri(), target, label="test", expected_sha256="0" * 64
        )
    assert not target.exists()


def test_ensemble_calibration_warns_about_gaps() -> None:
    observed = torch.ones(12, _NODES, dtype=torch.bool)
    observed[2, 3] = False
    ensemble = EnsembleGraphKoopmanModel([_model(), _model()])
    with pytest.warns(UserWarning, match="calibrate_residuals ignores"):
        ensemble.calibrate_residuals([_sequence(observation_masks=observed)], steps=2)
