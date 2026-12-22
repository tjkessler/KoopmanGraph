"""Two processes take the same optimizer steps as one."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.distributed import DistributedWindowSampler, run_ddp_fit_loop
from koopman_graph.training import LossWeights
from koopman_graph.training.loop import bind_pending_orbit_ties

_RING = torch.stack([torch.arange(6), (torch.arange(6) + 1) % 6])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)
_CASES = (
    "equal",
    "uneven lengths",
    "uneven count",
    "random starts",
    "windows",
    "outage",
    "learned graph",
)


def _data(case: str) -> MultiTrajectory:
    lengths = {
        "equal": (9, 9),
        "learned graph": (9, 9),
        "uneven lengths": (12, 4),
        "uneven count": (6, 7, 8),
        "random starts": (6, 7, 8),
    }
    sequences = []
    for seed, length in enumerate(lengths.get(case, (12,))):
        generator = torch.Generator().manual_seed(seed)
        mask = torch.ones(length, 6, dtype=torch.bool)
        if case == "outage":
            mask[4:] = False
        sequences.append(
            GraphSnapshotSequence(
                [
                    Data(
                        x=torch.randn(6, 2, generator=generator).double(),
                        edge_index=_EDGES,
                    )
                    for _ in range(length)
                ],
                observation_masks=mask if case == "outage" else None,
            )
        )
    return MultiTrajectory(sequences)


def _model(case: str = "equal") -> GraphKoopmanModel:
    torch.manual_seed(0)
    return GraphKoopmanModel(
        encoder=GNNEncoder(2, 8, 4),
        decoder=GNNDecoder(4, 8, 2),
        latent_dim=4,
        time_step=1.0,
        koopman="graph",
        koopman_parameterization="stable",
        learn_topology="self_adaptive" if case == "learned graph" else None,
    ).double()


def _options(case: str, world_size: int) -> dict:
    options = {"epochs": 2, "lr": 1e-2, "max_grad_norm": 1.0}
    if case == "random starts":
        options["loss_weights"] = LossWeights(reconstruction=1.0, rollout=1.0)
        options |= {"rollout_starts_per_epoch": 2, "rollout_start_seed": 0}
    if case in {"windows", "outage"}:  # an odd number of windows
        # Both processes together see the windows that one process sees.
        options["sampler"] = lambda rank: DistributedWindowSampler(
            _data(case),
            window_length=4,
            batch_size=4 // world_size,
            seed=0,
            rank=rank,
            world_size=world_size,
        )
    return options


def _result(model: GraphKoopmanModel, loss: tuple[float, ...]) -> Tensor:
    weights = [p.detach().flatten() for p in model.parameters()]
    return torch.cat([*weights, torch.tensor(loss, dtype=torch.float64)])


def _train(case: str, rank: int, world_size: int) -> Tensor:
    options = _options(case, world_size)
    if "sampler" in options:
        options["sampler"] = options["sampler"](rank)
    model = _model(case)
    history = run_ddp_fit_loop(model, _data(case), device="cpu", **options)
    return _result(model, history.loss)


def _worker(rank: int, port: int, folder: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        results = {case: _train(case, rank, 2) for case in _CASES}
        torch.save(results, Path(folder) / f"{rank}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
def test_two_processes_match_one(tmp_path: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    mp.spawn(_worker, args=(port, str(tmp_path)), nprocs=2, join=True)
    for case in _CASES:
        model = _model(case)
        bind_pending_orbit_ties(model, _data(case))  # creates the learned graph
        start = _result(model, (0.0, 0.0))
        expected = _train(case, 0, 1)
        assert not torch.allclose(expected, start, atol=1e-3)
        for rank in range(2):
            actual = torch.load(tmp_path / f"{rank}.pt")[case]
            # A learned graph has single precision.
            tolerance = 1e-6 if case == "learned graph" else 1e-10
            assert torch.allclose(actual, expected, atol=tolerance), (case, rank)
