"""Calls on a model that was trained on a GPU give the CPU result.

The data stay on the CPU, as in the documentation. Runs on CUDA or Apple GPUs and is
skipped elsewhere.
"""

from __future__ import annotations

import copy

import pytest
import torch

from koopman_graph import (
    GNNDecoder,
    GNNEncoder,
    GraphKoopmanModel,
    HypergraphDecoder,
    HypergraphEncoder,
    _linalg,
)
from koopman_graph.adaptation import JointStateTopologyObserver, KoopmanObserver
from koopman_graph.analysis import (
    decode_mode_shapes,
    detect_anomaly,
    dynamical_similarity,
    explain_representation,
    identify_sparse_dynamics,
    resdmd_from_encodings,
    resolvent_norm_grid,
    spectral_residuals,
)
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
from koopman_graph.identification import (
    IdentificationConfig,
    identify_sparse_graph_factors,
    select_latent_rank,
    subspace_invariance_report,
)
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.nn import (
    LinearConservingDecoder,
    MassConservingDecoder,
    PositivityDecoder,
)
from koopman_graph.uq import (
    BayesianKoopmanUQ,
    ConformalKoopmanUQ,
    EnsembleGraphKoopmanModel,
    LatentGaussianKoopmanUQ,
)

GPU = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else None
)
pytestmark = pytest.mark.skipif(GPU is None, reason="needs a GPU")

NODES = 10
DATA = SyntheticDynamicGraphBenchmark.generate(
    num_nodes=NODES, num_timesteps=24, seed=0
)
CHANNELS = DATA.in_channels


def network(**options) -> GraphKoopmanModel:
    torch.manual_seed(0)
    return GraphKoopmanModel(
        GNNEncoder(CHANNELS, 16, 6, num_layers=1),
        GNNDecoder(6, 16, CHANNELS, num_layers=1),
        latent_dim=6,
        time_step=1.0,
        **options,
    )


def pair(fit_options: dict | None = None, **options):
    """Train the same model on the CPU, and copy it to the GPU."""
    model = network(**options)
    model.fit(DATA, epochs=3, **(fit_options or {}))
    return model, copy.deepcopy(model).to(GPU)


def close(first, second, tolerance: float = 1e-4) -> None:
    first, second = (torch.as_tensor(x).detach().cpu() for x in (first, second))
    torch.testing.assert_close(
        first.to(torch.complex128 if first.is_complex() else torch.float64),
        second.to(torch.complex128 if second.is_complex() else torch.float64),
        atol=tolerance,
        rtol=tolerance,
    )


GRAPH = {"koopman": "graph", "koopman_parameterization": "stable"}


@pytest.mark.parametrize(
    ("options", "fit_options"),
    [
        ({}, {}),
        (GRAPH, {"window_length": 8, "batch_size": 4}),
        ({"koopman": "graph", "koopman_auto_orbits": True}, {}),
        ({**GRAPH, "dynamics_mode": "continuous"}, {}),
        (
            {"koopman": "graph"},
            {"identification": IdentificationConfig(solver="ridge")},
        ),
        ({}, {"identification": IdentificationConfig(solver="tls")}),
        ({"n_delays": 1, "learn_topology": "self_adaptive"}, {}),
    ],
    ids=["node", "graph", "orbits", "continuous", "ridge", "tls", "learned"],
)
def test_training_matches_the_cpu(options: dict, fit_options: dict) -> None:
    losses = []
    for device in ("cpu", GPU):
        model = network(**options)
        history = model.fit(DATA, epochs=3, device=device, **fit_options)
        losses.append(history.loss)
        assert next(model.parameters()).device.type == device
    close(torch.tensor(losses[0]), torch.tensor(losses[1]), 1e-3)


def test_forecasts_scores_and_spectra() -> None:
    cpu, gpu = pair(**GRAPH)
    close(cpu.predict(DATA[0], 5)[-1].x, gpu.predict(DATA[0], 5)[-1].x)
    scores = [
        evaluate_forecast(m, DATA, horizons=(1, 5)).horizons[1].rmse for m in (cpu, gpu)
    ]
    assert scores[0] == pytest.approx(scores[1], rel=1e-3)
    spectra = [
        m.spectrum(edge_index=DATA.edge_index, num_nodes=NODES) for m in (cpu, gpu)
    ]
    close(spectra[0].magnitudes, spectra[1].magnitudes)
    for model in (cpu, gpu):
        encoded = model.encode(DATA[0].x, DATA.edge_index)
        assert encoded.device == next(model.parameters()).device


def test_diagnostics() -> None:
    cpu, gpu = pair(**GRAPH)
    results = []
    for model in (cpu, gpu):
        spectrum = model.spectrum(edge_index=DATA.edge_index, num_nodes=NODES)
        report = spectral_residuals(model, DATA, spectrum=spectrum)
        shapes = decode_mode_shapes(model, DATA[0], mode_indices=[0])
        latents = torch.stack([model.encode(s) for s in DATA]).detach()
        resdmd = resdmd_from_encodings(latents[:12], heldout_encodings=latents[12:])
        similarity = detect_anomaly([spectrum], spectrum, threshold=0.5)
        results.append((report.residuals.sort().values, resdmd.residuals.sort().values))
        assert shapes is not None
        assert similarity is not None
    close(results[0][0], results[1][0], 1e-2)
    close(results[0][1], results[1][1], 1e-2)


def test_sparse_dynamics_and_explanations() -> None:
    _, gpu = pair()
    assert identify_sparse_dynamics(gpu, DATA, threshold=0.1) is not None
    assert explain_representation(gpu, DATA[0], epochs=2) is not None


def test_online_adaptation() -> None:
    cpu, gpu = pair()
    for model in (cpu, gpu):
        model.enable_online_adaptation()
        model.adapt_step(DATA[0], DATA[1])
    close(cpu.koopman.K, gpu.koopman.K, 1e-3)


def test_filter() -> None:
    cpu, gpu = pair()
    results = [
        KoopmanObserver(m, process_noise=0.1, observation_noise=0.1).filter(DATA)
        for m in (cpu, gpu)
    ]
    close(results[0].latents[-1], results[1].latents[-1], 1e-3)


def test_uncertainty() -> None:
    cpu, gpu = pair()
    widths = []
    for model in (cpu, gpu):
        conformal = ConformalKoopmanUQ(model).calibrate([DATA] * 12, steps=3, alpha=0.1)
        band = conformal.predict_interval(DATA[0], steps=3, level=0.9)
        gaussian = LatentGaussianKoopmanUQ(
            model, process_noise=0.1, observation_noise=0.1
        ).predict_interval(DATA[0], steps=3, level=0.9)
        widths.append(
            [(b.upper[-1].x - b.lower[-1].x).mean() for b in (band, gaussian)]
        )
        bayes = BayesianKoopmanUQ(model)
        bayes.fit_posterior([DATA])
        assert bayes.predict_interval(DATA[0], steps=3, level=0.9) is not None
    # The conformal band is deterministic; the other one is sampled.
    close(widths[0][0], widths[1][0], 1e-3)
    close(widths[0][1], widths[1][1], 0.2)


def test_constraints_and_checkpoints(tmp_path) -> None:
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(CHANNELS, 16, 6),
        PositivityDecoder(GNNDecoder(6, 16, CHANNELS), channels=[0]),
        latent_dim=6,
        time_step=1.0,
    )
    model.fit(DATA, epochs=2, device=GPU)
    assert bool((model.predict(DATA[0], 3)[-1].x[:, 0] >= 0).all())
    _, gpu = pair(**GRAPH)
    gpu.save(tmp_path / "model.kgckpt")
    loaded = GraphKoopmanModel.load(tmp_path / "model.kgckpt")
    close(gpu.predict(DATA[0], 3)[-1].x, loaded.predict(DATA[0], 3)[-1].x)


def test_hypergraph() -> None:
    hyperedges = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 1]])
    data = GraphSnapshotSequence.from_arrays(
        torch.stack([s.x for s in DATA]), DATA.edge_index, hyperedge_index=hyperedges
    )
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        HypergraphEncoder(CHANNELS, 16, 6),
        HypergraphDecoder(6, 16, CHANNELS),
        latent_dim=6,
        time_step=1.0,
        koopman="hypergraph",
    )
    model.fit(data, epochs=2, device=GPU)
    assert bool(model.predict(data[0], 3)[-1].x.isfinite().all())


@pytest.mark.parametrize(
    "parameterization", ["dense", "stable", "odo", "schur", "lyapunov", "dissipative"]
)
def test_stability_bounds(parameterization: str) -> None:
    cpu, gpu = pair(koopman="graph", koopman_parameterization=parameterization)
    bounds = []
    for model in (cpu, gpu):
        operator = model.koopman
        edges = DATA.edge_index.to(next(model.parameters()).device)
        bounds.append(
            [
                operator.bound_metric(),
                operator.joint_bound_metric(edges, NODES),
                operator.stability_certificate(edges, NODES, kind="schur").bound,
            ]
        )
    for first, second in zip(*bounds, strict=True):
        close(first, second, 1e-3)


def test_operator_analysis() -> None:
    cpu, gpu = pair()
    results = []
    for model in (cpu, gpu):
        matrix = model.koopman.matrix.detach()
        latents = torch.stack([model.encode(s) for s in DATA]).detach()
        grid = torch.linspace(-1, 1, 3)
        norms = resolvent_norm_grid(matrix, grid, grid)
        invariance = subspace_invariance_report(latents, matrix)
        rank = select_latent_rank(latents, [1, 2, 3], criterion="stability_penalized")
        distance = dynamical_similarity(cpu.spectrum(), model.spectrum())
        sparse = identify_sparse_graph_factors(
            latents, DATA.edge_index, method="stlsq", threshold=0.01
        )
        results.append((norms.resolvent_norms, invariance.leakage, rank.selected_rank))
        assert distance is not None
        assert sparse is not None
    close(results[0][0], results[1][0], 1e-2)
    close(results[0][1], results[1][1], 1e-2)
    assert results[0][2] == results[1][2]


def test_leading_spectrum_of_a_large_graph() -> None:
    cpu, gpu = pair(koopman="graph", koopman_sparsity="distributed")
    spectra = [
        m.spectrum(edge_index=DATA.edge_index, num_nodes=NODES).magnitudes
        for m in (cpu, gpu)
    ]
    close(spectra[0], spectra[1], 1e-3)


@pytest.mark.parametrize("kind", ["mass", "linear"])
def test_conserved_totals(kind: str) -> None:
    decoder = GNNDecoder(6, 16, CHANNELS)
    if kind == "mass":
        decoder = MassConservingDecoder(decoder, mass=2.0, channels=[0])
    else:
        decoder = LinearConservingDecoder(
            decoder,
            constraint=torch.ones(1, NODES),
            target=torch.tensor([2.0]),
            channels=[0],
        )
    model = GraphKoopmanModel(
        GNNEncoder(CHANNELS, 16, 6), decoder, latent_dim=6, time_step=1.0
    )
    model.fit(DATA, epochs=2, device=GPU)
    totals = [float(g.x[:, 0].sum()) for g in model.predict(DATA[0], 3)]
    assert totals == pytest.approx([2.0] * 3, abs=1e-4)


def test_ensemble() -> None:
    members = []
    for seed in range(2):
        torch.manual_seed(seed)
        member = network()
        member.fit(DATA, epochs=2 + seed, device=GPU)
        members.append(member)
    ensemble = EnsembleGraphKoopmanModel(members)
    ensemble.calibrate_residuals([DATA], steps=3)
    band = ensemble.predict_interval(DATA[0], steps=3, level=0.9)
    assert bool((band.upper[-1].x >= band.lower[-1].x).all())


def test_mode_amplitudes() -> None:
    _, on_gpu = pair()
    states = on_gpu.encode(DATA[0])
    spectrum = on_gpu.spectrum()
    amplitudes = spectrum.mode_amplitudes(states)
    vectors = spectrum.eigenvectors.to(amplitudes.device)
    close((amplitudes.cpu() @ vectors.cpu().T).real, states)


def test_state_estimates_with_a_graph_operator() -> None:
    on_cpu, on_gpu = pair(koopman="graph")
    for call in ("filter", "smooth"):
        close(
            getattr(KoopmanObserver(on_cpu), call)(DATA).latents,
            getattr(KoopmanObserver(on_gpu), call)(DATA).latents,
        )
    close(
        KoopmanObserver(on_cpu).impute(DATA)[3].x,
        KoopmanObserver(on_gpu).impute(DATA)[3].x,
    )
    noise = [
        torch.as_tensor(BayesianKoopmanUQ(model).fit_posterior([DATA]).noise_std)
        for model in (on_cpu, on_gpu)
    ]
    close(*noise)
    for model in (on_cpu, on_gpu):
        JointStateTopologyObserver(model, em_iterations=2).filter_and_adapt(DATA)
    close(on_cpu.koopman.K_nbr, on_gpu.koopman.K_nbr, 1e-3)


def test_factorizations_of_large_matrices() -> None:
    """Apple GPUs hand these to the CPU, where some sizes would crash Python."""
    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(1058, 389, generator=generator)
    target = torch.randn(1058, 3, generator=generator)
    on_gpu = matrix.to(GPU)
    left, values, right = _linalg.svd(on_gpu)
    orthogonal, triangular = _linalg.qr(on_gpu)
    results = {
        "svd": ((left * values) @ right, matrix),
        "qr": (orthogonal @ triangular, matrix),
        "svdvals": (_linalg.svdvals(on_gpu), _linalg.svdvals(matrix)),
        "pinv": (_linalg.pinv(on_gpu), _linalg.pinv(matrix)),
        "lstsq": (
            _linalg.lstsq(on_gpu, target.to(GPU)),
            _linalg.lstsq(matrix, target),
        ),
    }
    for name, (actual, expected) in results.items():
        assert actual.device.type == GPU, name
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=1e-4, atol=1e-4, msg=name
        )
