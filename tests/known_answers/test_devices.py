"""Models give the same answers on an accelerator, from data left on the CPU."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data, HeteroData

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
from koopman_graph.graph_utils import snapshot_to_device
from koopman_graph.training.device import inputs_to_device

_ACCELERATOR = next(
    (
        name
        for name, available in (
            ("cuda", torch.cuda.is_available()),
            ("mps", torch.backends.mps.is_available()),
        )
        if available
    ),
    None,
)
_META = torch.device("meta")


def _hetero() -> HeteroData:
    graph = HeteroData()
    graph["node"].x = torch.ones(3, 2)
    graph["node", "a", "node"].edge_index = torch.tensor([[0, 1], [1, 2]])
    return graph


def test_moving_inputs_leaves_the_originals_in_place() -> None:
    edges = torch.tensor([[0, 1], [1, 0]])
    graph, hetero = Data(x=torch.ones(2, 1), edge_index=edges), _hetero()
    moved = inputs_to_device([graph, hetero, {"a": edges}, None, "auto"], _META)
    assert moved[0].x.device == _META
    assert moved[1]["node"].x.device == _META
    assert moved[2]["a"].device == _META
    assert moved[3:] == [None, "auto"]
    assert graph.x.device.type == hetero["node"].x.device.type == "cpu"
    cpu = torch.device("cpu")
    assert inputs_to_device(graph, cpu) is graph


def test_moving_a_hetero_snapshot_does_not_move_the_users_data() -> None:
    snapshot = _hetero()
    assert snapshot_to_device(snapshot, _META)["node"].x.device == _META
    assert snapshot["node"].x.device.type == "cpu"


@pytest.mark.skipif(_ACCELERATOR is None, reason="needs a GPU")
@pytest.mark.parametrize("mode", ["discrete", "continuous"])
@pytest.mark.parametrize("koopman", ["pernode", "graph"])
def test_accelerator_matches_cpu(koopman: str, mode: str) -> None:
    sequence: GraphSnapshotSequence = SyntheticDynamicGraphBenchmark.generate(
        num_nodes=8, num_timesteps=12, in_channels=2, seed=0
    )
    results = []
    for device in ("cpu", _ACCELERATOR):
        torch.manual_seed(0)
        model = GraphKoopmanModel(
            encoder=GNNEncoder(2, 8, 4),
            decoder=GNNDecoder(4, 8, 2),
            latent_dim=4,
            time_step=0.1,
            koopman=koopman,
            dynamics_mode=mode,
            koopman_parameterization="stable",
        )
        history = model.fit(sequence, epochs=3, device=device)
        topology = (
            {"edge_index": sequence[0].edge_index, "num_nodes": 8}
            if koopman == "graph"
            else {}
        )
        results.append(
            [
                history.loss[-1],
                float(model.predict(sequence[0], steps=4)[-1].x.norm()),
                model.evaluate(sequence, horizons=[1, 3]).aggregate_mae,
                float(model.spectrum(**topology).magnitudes[0]),
            ]
        )
    assert results[1] == pytest.approx(results[0], rel=1e-2)
