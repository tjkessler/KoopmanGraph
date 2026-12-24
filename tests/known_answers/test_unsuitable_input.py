"""Data or settings that would silently give wrong results warn or raise."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.analysis import monitor_critical_transition
from koopman_graph.baselines import (
    DMDBaseline,
    DMDcBaseline,
    EDMDBaseline,
    GraphDMDBaseline,
)
from koopman_graph.cli.train import run_train
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.identification import IdentificationConfig
from koopman_graph.losses import KoopmanSparsityLoss
from koopman_graph.operators import GraphKoopmanOperator
from koopman_graph.operators.parametric import leave_one_regime_out
from koopman_graph.training import AsymmetricTopologyWarning

EDGES = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]])


def recording(steps: int = 20, **options) -> GraphSnapshotSequence:
    values = np.random.default_rng(0).standard_normal((steps, 4, 2))
    return GraphSnapshotSequence.from_arrays(values, EDGES, **options)


def small_model(**options) -> GraphKoopmanModel:
    torch.manual_seed(0)
    settings = {"latent_dim": 4, "time_step": 1.0, **options}
    return GraphKoopmanModel(
        GNNEncoder(2, 8, 4, num_layers=1), GNNDecoder(4, 8, 2, num_layers=1), **settings
    )


def uneven_times(steps: int = 20) -> np.ndarray:
    return np.cumsum(np.random.default_rng(1).uniform(0.5, 1.5, steps))


@pytest.mark.parametrize(
    "fit",
    [
        lambda data: small_model().fit(data, epochs=1),
        lambda data: GraphDMDBaseline().fit(data),
        lambda data: DMDBaseline().fit(data),
    ],
    ids=["neural", "graph_dmd", "dmd"],
)
def test_discrete_fits_warn_about_uneven_time_steps(fit) -> None:
    with pytest.warns(UserWarning, match="treats every step as equal"):
        fit(recording(timestamps=uneven_times()))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*treats every step as equal.*")
        fit(recording(timestamps=0.1 * np.arange(20)))
        fit(recording())


def test_continuous_model_accepts_uneven_time_steps() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*treats every step as equal.*")
        small_model(dynamics_mode="continuous").fit(
            recording(timestamps=uneven_times()), epochs=1
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_features_are_rejected_by_position(value: float) -> None:
    data = recording()
    data[7].x[2, 1] = value
    model = small_model()
    with pytest.raises(ValueError, match="time 7, node 2, channel 1"):
        model.fit(data, epochs=1)
    assert all(bool(p.isfinite().all()) for p in model.parameters())


def test_baselines_warn_when_they_ignore_inputs() -> None:
    data = recording(control_inputs=np.ones((20, 1)))
    for baseline in (EDMDBaseline(), DMDBaseline()):
        with pytest.warns(UserWarning, match="ignores control_inputs"):
            baseline.fit(data)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*ignores control_inputs.*")
        DMDcBaseline().fit(data)


def test_learned_edges_need_a_bounded_normalization() -> None:
    options = {"koopman": "graph", "learn_topology": "self_adaptive"}
    with pytest.warns(AsymmetricTopologyWarning, match="Learned edge weights"):
        small_model(**options).fit(recording(), epochs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AsymmetricTopologyWarning)
        small_model(**options, koopman_adjacency="random_walk").fit(
            recording(), epochs=1
        )


@pytest.mark.parametrize("kind", ["row_stochastic", "doubly_stochastic"])
def test_stochastic_factors_double_a_graph_operator(kind: str) -> None:
    with pytest.warns(UserWarning, match="eigenvalue 2"):
        operator = GraphKoopmanOperator(3, parameterization=kind)
    matrix = operator.effective_matrix(EDGES, 4).detach()
    assert torch.linalg.eigvals(matrix).abs().max() == pytest.approx(2.0, abs=1e-5)


def test_symplectic_graph_operator_assembles_its_matrix() -> None:
    operator = GraphKoopmanOperator(4, parameterization="symplectic")
    matrix = operator.effective_matrix(EDGES, 4).detach()
    z = torch.randn(4, 4)
    expected = operator.advance(z, edge_index=EDGES).detach().reshape(-1)
    assert torch.allclose(matrix @ z.reshape(-1), expected, atol=1e-5)


def test_failed_online_adaptation_leaves_the_encoder_trainable() -> None:
    model = small_model(koopman="graph")
    with pytest.raises(TypeError, match="koopman='pernode'"):
        model.enable_online_adaptation()
    assert all(p.requires_grad for p in model.encoder.parameters())


def test_resdmd_gate_is_rejected_for_graph_operators() -> None:
    config = IdentificationConfig(solver="ridge", gate_resdmd=True)
    with pytest.raises(ValueError, match="per-node operators only"):
        small_model(koopman="graph").fit(recording(), epochs=1, identification=config)


def test_leave_one_regime_out_accepts_double_precision() -> None:
    generator = torch.Generator().manual_seed(0)
    regimes = []
    for mu in (0.0, 0.5, 1.0):
        z = torch.randn(30, 2, generator=generator, dtype=torch.float64)
        regimes.append(
            (torch.tensor([mu], dtype=torch.float64), z, (0.5 + 0.4 * mu) * z)
        )
    report = leave_one_regime_out(regimes, hold_out=1)
    assert report.interpolant_mse < report.pooled_lti_mse + 1e-6


def test_cli_training_is_reproducible(tmp_path) -> None:
    config = {
        "model": {
            "encoder": "gcn",
            "in_channels": 3,
            "hidden_channels": 8,
            "latent_dim": 4,
            "time_step": 1.0,
        },
        "data": {"kind": "synthetic_path", "num_nodes": 5, "num_timesteps": 8},
        "fit": {"epochs": 2},
    }
    states = []
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        fit = {**config["fit"], "seed": seed}
        path = run_train(
            {**config, "fit": fit, "checkpoint": {"path": f"{name}.kgckpt"}},
            out_dir=tmp_path,
        )
        states.append(GraphKoopmanModel.load(path).state_dict())
    first, again, other = states
    assert all(torch.equal(first[key], again[key]) for key in first)
    assert any(not torch.equal(first[key], other[key]) for key in first)


def test_single_trajectory_fits_say_so() -> None:
    data = MultiTrajectory([recording(), recording()])
    with pytest.raises(TypeError, match="not a MultiTrajectory"):
        DMDBaseline().fit(data)


def test_least_squares_warns_about_one_way_edges() -> None:
    one_way = GraphSnapshotSequence.from_arrays(
        np.random.default_rng(0).standard_normal((20, 4, 2)), EDGES[:, ::2]
    )
    with pytest.warns(AsymmetricTopologyWarning, match="undirected"):
        GraphDMDBaseline().fit(one_way)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AsymmetricTopologyWarning)
        GraphDMDBaseline(adjacency="dual_random_walk").fit(one_way)
        GraphDMDBaseline(filter_degree=0).fit(one_way)


def test_constant_observable_hides_the_stability_margin() -> None:
    def spectra(dictionary: str) -> list:
        parts = [recording(steps=12 + step) for step in range(4)]
        return [
            GraphDMDBaseline(dictionary=dictionary).fit(part).spectrum(EDGES, 4)
            for part in parts
        ]

    with pytest.warns(UserWarning, match="hides the stability margin"):
        monitor_critical_transition(spectra("affine"), window=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = monitor_critical_transition(spectra("linear"), window=2)
    assert bool((report.stability_margin > 0).all())


def test_sparsity_penalty_counts_every_matrix() -> None:
    operator = GraphKoopmanOperator(
        2, filter_degree=2, orbit_partition=[[0, 1], [2, 3]]
    )
    KoopmanSparsityLoss()(operator).backward()
    for name, parameter in operator.named_parameters():
        assert parameter.grad is not None, name
        assert float(parameter.grad.abs().sum()) > 0, name
