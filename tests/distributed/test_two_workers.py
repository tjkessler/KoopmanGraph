"""Two workers with one trajectory each train like one process with both."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest
import torch
from tests.helpers import REPO_ROOT

SCRIPT = """
import sys
import torch
from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark

DATA = [
    SyntheticDynamicGraphBenchmark.generate(num_nodes=8, num_timesteps=16, seed=seed)
    for seed in (0, 1)
]
SETTINGS = {"epochs": 3, "lr": 1e-2}
CHANNELS = DATA[0].in_channels


def build():
    torch.manual_seed(3)
    return GraphKoopmanModel(
        GNNEncoder(CHANNELS, 8, 4, num_layers=1),
        GNNDecoder(4, 8, CHANNELS, num_layers=1),
        latent_dim=4,
        time_step=1.0,
        koopman="graph",
        koopman_parameterization="stable",
    )


def main(kind, path):
    model, rank = build(), 0
    if kind == "one":
        from koopman_graph.training import run_fit_loop

        run_fit_loop(model, DATA, device="cpu", **SETTINGS)
    elif kind == "ray":
        from koopman_graph.distributed import run_ray_train_fit_loop

        run_ray_train_fit_loop(model, DATA, num_workers=2, seed=3, **SETTINGS)
    elif kind == "fabric":
        from koopman_graph.distributed import fit_with_fabric, get_rank

        fit_with_fabric(
            model, DATA, accelerator="cpu", devices=2, strategy="ddp", **SETTINGS
        )
        rank = get_rank()
    elif kind == "trainer":
        from lightning import Trainer
        from torch.utils.data import DataLoader

        from koopman_graph.distributed import KoopmanLightningModule

        trainer = Trainer(
            accelerator="cpu",
            devices=2,
            strategy="ddp",
            max_epochs=SETTINGS["epochs"],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        loader = DataLoader(DATA, batch_size=1, collate_fn=list)
        trainer.fit(KoopmanLightningModule(model, lr=SETTINGS["lr"]), loader)
        rank = trainer.global_rank
    if rank == 0:
        torch.save(model.state_dict(), path)


if __name__ == "__main__":
    main(*sys.argv[1:])
"""


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("kind", "package"),
    [("ray", "ray"), ("fabric", "lightning"), ("trainer", "lightning")],
)
def test_two_workers_match_one_process(kind: str, package: str, tmp_path) -> None:
    if os.environ.get("KOOPMAN_GRAPH_DISTRIBUTED_TESTS") != "1":
        pytest.skip("set KOOPMAN_GRAPH_DISTRIBUTED_TESTS=1 to start several processes")
    if importlib.util.find_spec(package) is None:
        pytest.skip(f"needs {package}")
    script = tmp_path / "train.py"
    script.write_text(SCRIPT)
    environment = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "OMP_NUM_THREADS": "1",
    }
    states = []
    for name in ("one", kind):
        path = tmp_path / f"{name}.pt"
        subprocess.run(
            [sys.executable, str(script), name, str(path)],
            check=True,
            env=environment,
            cwd=tmp_path,
            timeout=300,
            capture_output=True,
        )
        states.append(torch.load(path, weights_only=True))
    for key, value in states[0].items():
        torch.testing.assert_close(states[1][key], value, atol=1e-6, rtol=1e-5)
