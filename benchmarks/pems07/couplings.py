"""Least squares on PEMS07 with every kind of coupling and one to three hops.

A plugin for ``run_pems07.py`` that registers one row per choice. It backs the
statement that no coupling improves on a sensor's own history.

Usage
-----
::

    python benchmarks/pems07/run_pems07.py --num-nodes 50 --days 42 --seeds 0 \\
        --plugin benchmarks/pems07/couplings.py \\
        --models shared_autoregression,symmetric_1,symmetric_2,symmetric_3,\\
    random_walk_1,random_walk_2,random_walk_3,dual_random_walk_1,\\
    dual_random_walk_2,dual_random_walk_3,laplacian_1,laplacian_2,laplacian_3 \\
        --output benchmarks/pems07/results/pems07_couplings.json
"""

from __future__ import annotations

from functools import partial
from typing import Any

from run_pems07 import Task, filled_frames, register

from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence

COUPLINGS = ("symmetric", "random_walk", "dual_random_walk", "laplacian")


def build(task: Task, seed: int, adjacency: Any, hops: int) -> GraphDMDBaseline:
    """Fit least squares with twelve lags and one kind of coupling.

    Parameters
    ----------
    task : Task
        Data and budget.
    seed : int
        Unused; the fit is deterministic.
    adjacency : str
        Kind of coupling.
    hops : int
        Number of hops.

    Returns
    -------
    GraphDMDBaseline
        Fitted baseline.
    """
    del seed
    train = task.split.train
    sequence = GraphSnapshotSequence.from_arrays(
        filled_frames(train)[..., None],
        train.edge_index,
        edge_weight=train.edge_weight,
    )
    model = GraphDMDBaseline(
        delays=task.history_len, ridge=1e-4, adjacency=adjacency, filter_degree=hops
    )
    return model.fit(sequence)


for coupling in COUPLINGS:
    for degree in (1, 2, 3):
        register(f"{coupling}_{degree}")(
            partial(build, adjacency=coupling, hops=degree)
        )
