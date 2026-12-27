"""Known-answer tests for the default objective, encoders, and operator caches.

Each test compares the library with an answer that can be worked out by hand or
from a system whose spectrum is known, using default settings wherever the point
is what a new user gets.
"""

from __future__ import annotations

import copy
import math
import warnings

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
from koopman_graph.model import UnidentifiedSpectrumWarning
from koopman_graph.nn import (
    DiffConvDecoder,
    DiffConvEncoder,
    GATDecoder,
    GATEncoder,
    SAGEDecoder,
    SAGEEncoder,
)
from koopman_graph.nn.gnn import DiffusionConv
from koopman_graph.operators import ContinuousKoopmanOperator, KoopmanOperator
from koopman_graph.training import (
    AsymmetricTopologyWarning,
    FeatureScaleWarning,
    LossWeights,
    compute_training_loss,
    default_loss_weights,
    mean_training_loss_breakdown,
)
from koopman_graph.training.time_batching import (
    StaticTopologyBatch,
    compute_window_batch_loss,
)


def _ring(num_nodes: int) -> Tensor:
    """Return an undirected ring."""
    pairs = [[i, (i + 1) % num_nodes] for i in range(num_nodes)]
    return to_undirected(torch.tensor(pairs).T)


def _synthetic(seed: int = 42, num_timesteps: int = 30) -> GraphSnapshotSequence:
    """Return the README quickstart data."""
    return SyntheticDynamicGraphBenchmark.generate(
        num_nodes=20,
        num_timesteps=num_timesteps,
        in_channels=3,
        seed=seed,
        noise_std=0.01,
    )


def _quickstart_model(**kwargs: object) -> GraphKoopmanModel:
    """Return the README quickstart model."""
    torch.manual_seed(0)
    return GraphKoopmanModel(
        encoder=GNNEncoder(3, 64, 64),
        decoder=GNNDecoder(64, 64, 3),
        latent_dim=64,
        time_step=0.1,
        **kwargs,
    )


def _rollout_mse(model: GraphKoopmanModel, sequence: GraphSnapshotSequence) -> float:
    """Return the full-length rollout error from the first snapshot."""
    steps = sequence.num_timesteps - 1
    forecast = torch.stack([g.x for g in model.predict(sequence[0], steps=steps)])
    truth = torch.stack([sequence[t].x for t in range(1, steps + 1)])
    return float(((forecast - truth) ** 2).mean())


def _hold_last_mse(sequence: GraphSnapshotSequence) -> float:
    """Return the full-length error of repeating the first snapshot."""
    truth = torch.stack([sequence[t].x for t in range(1, sequence.num_timesteps)])
    return float(((sequence[0].x[None] - truth) ** 2).mean())


def _scale_latents(model: GraphKoopmanModel, factor: float) -> GraphKoopmanModel:
    """Return a copy whose encoder output is multiplied by ``factor``."""
    scaled = copy.deepcopy(model)
    last = len(scaled.encoder.convs) - 1
    with torch.no_grad():
        for parameter in (
            scaled.encoder.convs[last].lin.weight,
            scaled.encoder.convs[last].bias,
            scaled.encoder.root_lins[last].weight,
        ):
            parameter.mul_(factor)
    return scaled


def test_readme_quickstart_rollout_beats_hold_last() -> None:
    """Default training gives a long rollout with skill, on old and new data."""
    sequence = _synthetic()
    model = _quickstart_model()
    model.fit(sequence, epochs=20, lr=1e-3)
    assert _rollout_mse(model, sequence) < 0.5 * _hold_last_mse(sequence)
    unseen = _synthetic(seed=43)
    assert _rollout_mse(model, unseen) < 0.5 * _hold_last_mse(unseen)


def _damped_rotation_network() -> tuple[MultiTrajectory, Tensor, Tensor]:
    """Return trajectories, edges, and the exact spectrum of a linear network.

    ``x_i' = R x_i - a (L x)_i`` with a damped rotation ``R`` commutes with the
    normalized Laplacian ``L``, so its eigenvalues are ``rho e^{+-i th} - a mu_k``.
    """
    num_nodes, rho, theta, coupling = 6, 0.95, 0.4, 0.2
    edge_index = to_undirected(
        torch.cat([_ring(num_nodes), torch.tensor([[0], [3]])], dim=1)
    )
    adjacency = torch.zeros(num_nodes, num_nodes)
    adjacency[edge_index[0], edge_index[1]] = 1.0
    degree = adjacency.sum(1)
    laplacian = torch.eye(num_nodes) - adjacency / torch.sqrt(
        degree[:, None] * degree[None]
    )
    rotation = rho * torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    trajectories = []
    for seed in range(5):
        x = torch.randn(num_nodes, 2, generator=torch.Generator().manual_seed(seed))
        states = [x]
        for _ in range(9):
            x = x @ rotation.T - coupling * laplacian @ x
            states.append(x)
        trajectories.append(
            GraphSnapshotSequence([Data(x=s, edge_index=edge_index) for s in states])
        )
    mu = torch.linalg.eigvalsh(laplacian)
    real = rho * math.cos(theta) - coupling * mu
    imag = torch.full_like(mu, rho * math.sin(theta))
    spectrum = torch.cat([torch.complex(real, imag), torch.complex(real, -imag)])
    return MultiTrajectory(trajectories), edge_index, spectrum


def test_default_objective_recovers_a_known_network_spectrum() -> None:
    """Defaults find every eigenvalue; one-step prediction alone does not."""
    data, edge_index, truth = _damped_rotation_network()
    errors = {}
    for name, weights in (("default", None), ("one_step", LossWeights())):
        torch.manual_seed(1)
        model = GraphKoopmanModel(
            encoder=GNNEncoder(2, 16, 4, activation="tanh"),
            decoder=GNNDecoder(4, 16, 2, activation="tanh"),
            latent_dim=4,
            time_step=1.0,
            koopman="graph",
        )
        model.fit(data, epochs=400, lr=1e-2, loss_weights=weights, max_grad_norm=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UnidentifiedSpectrumWarning)
            learned = model.spectrum(edge_index=edge_index, num_nodes=6).eigenvalues
        distance = (truth[:, None] - learned.detach()[None]).abs().min(dim=1).values
        errors[name] = float(distance.mean())
    assert errors["default"] < 0.02
    assert errors["one_step"] > 5 * errors["default"]


def test_latent_rescaling_changes_only_the_unidentified_objective() -> None:
    """Moving a scale from the encoder into K is free under one-step loss only."""
    sequence = _synthetic(num_timesteps=8)
    model = _quickstart_model()
    rescaled = _scale_latents(model, 0.5)
    with torch.no_grad():
        rescaled.koopman.K.mul_(2.0)

    def loss(net: GraphKoopmanModel, weights: LossWeights) -> float:
        with torch.no_grad():
            return float(compute_training_loss(net, sequence, weights).total)

    one_step = LossWeights()
    assert loss(rescaled, one_step) == pytest.approx(loss(model, one_step), rel=1e-6)
    default = default_loss_weights()
    assert loss(rescaled, default) > 1.5 * loss(model, default)


def test_normalized_forward_loss_ignores_latent_scale() -> None:
    """Shrinking the whole latent space leaves the normalized term unchanged."""
    sequence = _synthetic(num_timesteps=8)
    model = _quickstart_model()
    shrunk = _scale_latents(model, 1e-2)

    def forward_ratio(weights: LossWeights) -> float:
        with torch.no_grad():
            small = compute_training_loss(shrunk, sequence, weights).forward
            full = compute_training_loss(model, sequence, weights).forward
        return float(small / full)

    raw = LossWeights(0.0, forward=1.0)
    normalized = LossWeights(0.0, forward=1.0, normalize_forward=True)
    assert forward_ratio(raw) == pytest.approx(1e-4, rel=1e-3)
    assert forward_ratio(normalized) == pytest.approx(1.0, rel=1e-3)


def test_autoencoding_loss_matches_direct_computation() -> None:
    """The autoencoding term is the mean of ``(dec(enc(x_t)) - x_t)^2``."""
    sequence = _synthetic(num_timesteps=6)
    model = _quickstart_model()
    with torch.no_grad():
        errors = [
            ((model.decoder(model.encode(snap), snap.edge_index) - snap.x) ** 2).mean()
            for snap in (sequence[t] for t in range(sequence.num_timesteps))
        ]
        expected = float(torch.stack(errors).mean())
        actual = compute_training_loss(
            model, sequence, LossWeights(0.0, autoencoding=1.0)
        )
    assert float(actual.autoencoding) == pytest.approx(expected, rel=1e-5)
    assert float(actual.total) == pytest.approx(expected, rel=1e-5)


def test_spectrum_warns_only_when_the_objective_leaves_k_free() -> None:
    """``spectrum`` flags one-step training and stays quiet by default."""
    sequence = _synthetic(num_timesteps=6)
    model = _quickstart_model()
    model.fit(sequence, epochs=1, loss_weights=LossWeights())
    with pytest.warns(UnidentifiedSpectrumWarning):
        model.spectrum()
    model.fit(sequence, epochs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnidentifiedSpectrumWarning)
        model.spectrum()


@pytest.mark.parametrize(
    ("encoder_cls", "decoder_cls"),
    [
        (GNNEncoder, GNNDecoder),
        (GATEncoder, GATDecoder),
        (SAGEEncoder, SAGEDecoder),
        (DiffConvEncoder, DiffConvDecoder),
    ],
)
def test_encoder_decoder_can_carry_arbitrary_node_signals(
    encoder_cls: type, decoder_cls: type
) -> None:
    """Each pair can autoencode white noise on a ring, high frequencies included."""
    num_nodes, batch = 10, 6
    edges = _ring(num_nodes)
    shift = torch.arange(batch).repeat_interleave(edges.shape[1]) * num_nodes
    batched = edges.repeat(1, batch) + shift
    torch.manual_seed(0)
    encoder, decoder = encoder_cls(2, 32, 16), decoder_cls(16, 32, 2)
    optimizer = torch.optim.Adam(
        [*encoder.parameters(), *decoder.parameters()], lr=5e-3
    )
    for _ in range(400):
        x = torch.randn(batch * num_nodes, 2)
        loss = ((decoder(encoder(x, batched), batched) - x) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x = torch.randn(batch * num_nodes, 2)
    with torch.no_grad():
        error = ((decoder(encoder(x, batched), batched) - x) ** 2).mean()
    assert float(error) < 0.1


@pytest.mark.parametrize("dynamics_mode", ["discrete", "continuous"])
@pytest.mark.parametrize("mode", ["odo", "schur", "lyapunov", "dissipative"])
def test_validation_pass_does_not_freeze_the_operator(
    mode: str, dynamics_mode: str
) -> None:
    """Training with a validation set updates K exactly as without one."""
    train, held_out = _synthetic(num_timesteps=5), _synthetic(43, num_timesteps=5)
    trained = []
    for validation in (None, held_out):
        torch.manual_seed(0)
        model = GraphKoopmanModel(
            encoder=GNNEncoder(3, 8, 4),
            decoder=GNNDecoder(4, 8, 3),
            latent_dim=4,
            time_step=0.1,
            koopman_parameterization=mode,
            dynamics_mode=dynamics_mode,
        )
        model.fit(train, epochs=4, lr=1e-2, validation_sequence=validation)
        trained.append(model.koopman.matrix.detach().clone())
    assert torch.allclose(trained[0], trained[1], atol=1e-6)


def test_continuous_graph_predictions_use_the_final_weights() -> None:
    """``predict`` after ``fit`` equals ``predict`` from a fresh cache."""
    sequence = _synthetic(num_timesteps=5)
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(3, 8, 4),
        decoder=GNNDecoder(4, 8, 3),
        latent_dim=4,
        time_step=0.1,
        koopman="graph",
        dynamics_mode="continuous",
    )
    model.fit(sequence, epochs=4, lr=1e-2)
    first = model.predict(sequence[0], steps=2)[-1].x
    model.koopman.clear_transition_cache()
    assert torch.equal(first, model.predict(sequence[0], steps=2)[-1].x)


def test_diffusion_conv_follows_the_graph_it_is_given() -> None:
    """A new graph is never served supports cached for a freed one."""
    torch.manual_seed(0)
    conv = DiffusionConv(2, 2, diffusion_steps=2)
    for seed in range(30):
        generator = torch.Generator().manual_seed(seed)
        edge_index = torch.randint(0, 8, (2, 20), generator=generator)
        x = torch.randn(8, 2, generator=generator)
        cached = conv(x, edge_index)
        conv.clear_support_cache()
        assert torch.equal(cached, conv(x, edge_index))
        del edge_index


@pytest.mark.parametrize("latent_dim", [4, 64])
def test_default_operator_starts_without_growing_modes(latent_dim: int) -> None:
    """The noisy near-identity start keeps every mode on the stability boundary."""
    torch.manual_seed(0)
    discrete = KoopmanOperator(latent_dim).double()
    discrete.reset_parameters()
    assert float(discrete.spectral_radius()) == pytest.approx(1.0, abs=1e-9)
    continuous = ContinuousKoopmanOperator(latent_dim).double()
    continuous.reset_parameters()
    growth = torch.linalg.eigvals(continuous.matrix.detach()).real.max()
    assert float(growth) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("koopman", ["pernode", "graph"])
@pytest.mark.parametrize(
    ("encoder_cls", "decoder_cls"),
    [(GNNEncoder, GNNDecoder), (GATEncoder, GATDecoder), (SAGEEncoder, SAGEDecoder)],
)
def test_time_batched_loss_matches_the_per_snapshot_path(
    encoder_cls: type,
    decoder_cls: type,
    koopman: str,
    weighted: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batching snapshots changes neither any loss term nor any gradient."""
    generator = torch.Generator().manual_seed(0)
    edge_index = _ring(6)
    fields: dict[str, Tensor] = {"edge_index": edge_index}
    if weighted:
        fields["edge_weight"] = torch.rand(
            edge_index.shape[1], dtype=torch.float64, generator=generator
        )
    states = torch.randn(8, 6, 2, dtype=torch.float64, generator=generator)
    sequence = GraphSnapshotSequence([Data(x=x, **fields) for x in states])
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=encoder_cls(2, 8, 4),
        decoder=decoder_cls(4, 8, 2),
        latent_dim=4,
        time_step=0.5,
        koopman=koopman,
    ).double()
    weights = LossWeights(
        1.0, 1.0, 0.1, 1.0, worst_case=0.1, autoencoding=1.0, normalize_forward=True
    )
    assert StaticTopologyBatch.build(model, sequence) is not None

    def evaluate() -> tuple[dict[str, float], tuple[Tensor, ...]]:
        breakdown = compute_training_loss(
            model,
            sequence,
            weights,
            rollout_horizon=3,
            rollout_start_indices=[0, 2, 4],
        )
        gradients = torch.autograd.grad(breakdown.total, list(model.parameters()))
        return breakdown.to_floats(), gradients

    batched_terms, batched_gradients = evaluate()
    monkeypatch.setattr(
        StaticTopologyBatch, "build", classmethod(lambda cls, model, sequence: None)
    )
    reference_terms, reference_gradients = evaluate()
    assert batched_terms == pytest.approx(reference_terms, abs=1e-12)
    for left, right in zip(batched_gradients, reference_gradients, strict=True):
        assert torch.allclose(left, right, atol=1e-10)


def test_structural_operators_support_gradient_accumulation() -> None:
    """Two backward passes without a step do not reuse a freed graph."""
    sequence = _synthetic(num_timesteps=5)
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(3, 8, 4),
        decoder=GNNDecoder(4, 8, 3),
        latent_dim=4,
        time_step=0.1,
        koopman_parameterization="odo",
    )
    weights = default_loss_weights()
    compute_training_loss(model, sequence, weights).total.backward()
    once = model.koopman.diag_raw.grad.clone()
    compute_training_loss(model, sequence, weights).total.backward()
    assert torch.allclose(model.koopman.diag_raw.grad, 2 * once)


def test_fit_warns_about_one_way_edges_and_feature_scale() -> None:
    """Silent training hazards are reported once at the start of ``fit``."""
    ring = torch.arange(5)
    one_way = torch.stack([ring, (ring + 1) % 5])
    states = torch.randn(5, 5, 3, generator=torch.Generator().manual_seed(0))

    def model() -> GraphKoopmanModel:
        return GraphKoopmanModel(
            encoder=GNNEncoder(3, 8, 4),
            decoder=GNNDecoder(4, 8, 3),
            latent_dim=4,
            time_step=0.1,
            koopman="graph",
            koopman_filter_degree=2,
        )

    directed = GraphSnapshotSequence([Data(x=x, edge_index=one_way) for x in states])
    with pytest.warns(AsymmetricTopologyWarning):
        model().fit(directed, epochs=1)
    speeds = GraphSnapshotSequence(
        [Data(x=60 + 10 * x, edge_index=_ring(5)) for x in states]
    )
    with pytest.warns(FeatureScaleWarning):
        model().fit(speeds, epochs=1)
    clean = GraphSnapshotSequence([Data(x=x, edge_index=_ring(5)) for x in states])
    # On Python 3.13, PyTorch Geometric causes a warning when a layer is created.
    quiet = model()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet.fit(clean, epochs=1)


def test_stochastic_forecasts_are_repeatable_unless_sampled() -> None:
    """``predict`` follows the mean; ``sample=True`` draws random paths."""
    sequence = _synthetic(num_timesteps=5)
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(3, 8, 4),
        decoder=GNNDecoder(4, 8, 3),
        latent_dim=4,
        time_step=0.1,
        dynamics_mode="stochastic",
    )
    mean = model.predict(sequence[0], steps=3)[-1].x
    assert torch.equal(mean, model.predict(sequence[0], steps=3)[-1].x)
    draws = [model.predict(sequence[0], 3, sample=True)[-1].x for _ in range(2)]
    assert not torch.equal(draws[0], draws[1])


@pytest.mark.parametrize("mode", ["dense", "stable"])
@pytest.mark.parametrize("koopman", ["pernode", "graph"])
def test_window_batches_match_separate_windows(koopman: str, mode: str) -> None:
    """One pass over several windows gives the mean loss and gradient."""
    generator = torch.Generator().manual_seed(0)
    edges = _ring(6)
    windows = [
        GraphSnapshotSequence(
            [
                Data(
                    x=(1 + scale) * torch.randn(6, 2, generator=generator).double(),
                    edge_index=edges,
                )
                for _ in range(7)
            ]
        )
        for scale in range(3)
    ]
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(2, 8, 4),
        decoder=GNNDecoder(4, 8, 2),
        latent_dim=4,
        time_step=1.0,
        koopman=koopman,
        koopman_parameterization=mode,
    ).double()
    weights = LossWeights(
        1.0,
        0.7,
        0.0,
        1.3,
        eigenvalue=0.2,
        sparsity=0.01,
        autoencoding=0.5,
        normalize_forward=True,
    )
    options = {"rollout_horizon": 3, "rollout_start_indices": [0, 3]}
    batched = compute_window_batch_loss(model, windows, weights, **options)
    assert batched is not None
    batched_gradients = torch.autograd.grad(batched.total, list(model.parameters()))
    separate = mean_training_loss_breakdown(
        [compute_training_loss(model, window, weights, **options) for window in windows]
    )
    gradients = torch.autograd.grad(separate.total, list(model.parameters()))
    assert batched.to_floats() == pytest.approx(separate.to_floats(), abs=1e-12)
    for left, right in zip(batched_gradients, gradients, strict=True):
        assert torch.allclose(left, right, atol=1e-11)
