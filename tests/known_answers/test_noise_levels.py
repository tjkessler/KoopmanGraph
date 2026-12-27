"""The fit tells unknown influences from sensor noise, and the observer uses both."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch

from koopman_graph import (
    GraphDMDBaseline,
    GraphKoopmanModel,
    GraphSnapshotSequence,
    MultiTrajectory,
    SAGEDecoder,
    SAGEEncoder,
)
from koopman_graph.adaptation import KoopmanObserver
from koopman_graph.baselines import GraphRateBaseline, NoiseLevels, graph_dmd
from koopman_graph.baselines import noise as noise_module
from koopman_graph.baselines.noise import _common, _nonnegative

EDGES = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0, 3], [1, 2, 3, 4, 5, 6, 7, 0, 4, 7]])
EDGES = torch.cat([EDGES, EDGES.flip(0)], dim=1)
NODES = 8


def swing(
    seed: int,
    *,
    steps: int = 300,
    push: float = 0.1,
    common: float = 0.0,
    noise: tuple[float, float] = (0.0, 0.0),
    level: float = 0.0,
    masked: float = 0.0,
) -> tuple[GraphSnapshotSequence, torch.Tensor]:
    """Return noisy readings of oscillators pushed at random, and the true states."""
    generator = torch.Generator().manual_seed(seed)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    near = torch.zeros(NODES, NODES, dtype=torch.float64)
    near[EDGES[0], EDGES[1]] = 1.0
    laplacian = torch.diag(near.sum(dim=1)) - near
    x, dt = torch.zeros(steps + 100, NODES, 2, dtype=torch.float64), 0.2
    for t in range(steps + 99):
        pull = -(0.3 * laplacian + 0.2 * torch.eye(NODES)).double() @ x[t, :, 0]
        kick = (1 - common) ** 0.5 * normal(NODES) + common**0.5 * normal(1)
        x[t + 1, :, 0] = x[t, :, 0] + dt * x[t, :, 1]
        x[t + 1, :, 1] = 0.95 * x[t, :, 1] + dt * pull + push * kick
    x = x[100:] + level
    readings = x + torch.tensor(noise, dtype=torch.float64) * normal(steps, NODES, 2)
    masks = None
    if masked:
        masks = torch.rand(steps, NODES, generator=generator) > masked
        readings = torch.where(masks[..., None], readings, 1e3)
    sequence = GraphSnapshotSequence.from_arrays(
        readings, EDGES, observation_masks=masks, dtype=torch.float64
    )
    return sequence, x


def fitted(count: int = 6, *, settings: dict | None = None, **options: object):
    """Return a model fitted to several recordings."""
    data = MultiTrajectory([swing(seed, **options)[0] for seed in range(count)])
    return GraphDMDBaseline(**{"adjacency": "laplacian", **(settings or {})}).fit(data)


@pytest.mark.parametrize("correct_noise", [False, True])
@pytest.mark.parametrize("dictionary", ["linear", "affine", "quadratic"])
def test_levels_are_found(dictionary: str, correct_noise: bool) -> None:
    """Pushes, their common part, and the noise of both channels have the right size."""
    settings = {"dictionary": dictionary, "correct_noise": correct_noise}
    levels = fitted(settings=settings, common=0.5, noise=(0.05, 0.03)).noise_levels()
    assert levels.problem is None
    assert levels.measurement_std.tolist() == pytest.approx([0.05, 0.03], rel=0.15)
    assert float(levels.process_std[0, 1]) == pytest.approx(0.1, rel=0.1)
    assert float(levels.process_std[0, 0]) < 0.03
    assert float(levels.shared_share[0, 1]) == pytest.approx(0.5, abs=0.08)


def test_levels_do_not_depend_on_units_or_offsets() -> None:
    """Data far from zero and in other units give the same levels in these units."""
    near = fitted(noise=(0.05, 0.03)).noise_levels()
    far = fitted(noise=(0.05, 0.03), level=40.0).noise_levels()
    assert torch.allclose(near.measurement, far.measurement, rtol=1e-4)
    data = [swing(seed, noise=(0.05, 0.03))[0] for seed in range(6)]
    scaled = [
        GraphSnapshotSequence.from_arrays(
            torch.stack([g.x for g in item]) * torch.tensor([1e3, 1e-4]).double(),
            EDGES,
            dtype=torch.float64,
        )
        for item in data
    ]
    other = GraphDMDBaseline(adjacency="laplacian").fit(scaled).noise_levels()
    ratio = other.measurement_std / near.measurement_std
    assert ratio.tolist() == pytest.approx([1e3, 1e-4], rel=1e-3)


def test_no_noise_and_no_pushes() -> None:
    """Exact data have no levels, and data without sensor noise get none."""
    levels = fitted(noise=(0.0, 0.0)).noise_levels()
    assert float(levels.measurement_std.max()) < 0.01
    assert float(levels.process_std[0, 1]) == pytest.approx(0.1, rel=0.05)
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(1, NODES, 1, generator=generator, dtype=torch.float64)
    x = x * 0.9 ** torch.arange(40)[:, None, None]
    decay = GraphSnapshotSequence.from_arrays(x, EDGES, dtype=torch.float64)
    exact = GraphDMDBaseline(adjacency="laplacian").fit([decay] * 6).noise_levels()
    assert float(exact.process_std.max()) < 1e-6
    assert float(exact.measurement_std.max()) < 1e-6


def test_missing_readings_do_not_count() -> None:
    """Values that fill gaps have no influence on the levels."""
    levels = fitted(noise=(0.05, 0.03), masked=0.1).noise_levels()
    assert levels.measurement_std.tolist() == pytest.approx([0.05, 0.03], rel=0.25)
    assert float(levels.process_std[0, 1]) == pytest.approx(0.1, rel=0.2)


def test_hidden_velocity_with_delays() -> None:
    """With one channel and two delays the noise of the readings is still found."""
    data = [
        GraphSnapshotSequence.from_arrays(
            torch.stack([g.x[:, :1] for g in swing(seed, noise=(0.05, 0.0))[0]]),
            EDGES,
            dtype=torch.float64,
        )
        for seed in range(6)
    ]
    model = GraphDMDBaseline(adjacency="laplacian", delays=2).fit(data)
    levels = model.noise_levels()
    assert float(levels.measurement_std[0]) == pytest.approx(0.05, rel=0.1)
    # Stored readings are not disturbed.
    assert float(levels.process[0, 1].abs().max()) < 1e-6


def test_one_step_errors_are_explained() -> None:
    """Process and measurement noise together give the error of the fit."""
    model = fitted(noise=(0.05, 0.03), common=0.3)
    levels, training = model.noise_levels(), model._training
    space = model.state_space(swing(0)[0][0])
    step = space.C @ space.A
    start = levels.measurement.repeat(NODES)
    variance = (step.square() @ start).reshape(NODES, 2).mean(dim=0)
    variance = variance + levels.process[0].diagonal()[:2] + levels.measurement
    assert variance.sqrt().tolist() == pytest.approx(training.residual, rel=0.05)


def test_too_few_data_count_everything_as_process_noise() -> None:
    """The levels say so if the two kinds of noise cannot be told apart."""
    short = swing(0, steps=5, noise=(0.05, 0.03))[0]
    levels = GraphDMDBaseline(adjacency="laplacian", delays=3).fit(short).noise_levels()
    assert levels.problem is not None
    assert float(levels.measurement.max()) == 0.0
    assert bool(torch.isinf(levels.measurement_error).all())
    assert "readings unknown" in str(levels)


def test_stretches_of_long_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """A part of long recordings gives nearly the same levels."""
    whole = fitted(noise=(0.05, 0.03)).noise_levels()
    monkeypatch.setattr(noise_module, "_ROWS", 6000)
    part = fitted(noise=(0.05, 0.03)).noise_levels()
    assert not torch.equal(whole.process, part.process)
    assert torch.allclose(whole.measurement_std, part.measurement_std, rtol=0.2)


def test_fit_in_pieces_has_levels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Data that are read in pieces get the same levels."""
    whole = fitted(noise=(0.05, 0.03)).noise_levels()
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
    pieces = fitted(noise=(0.05, 0.03)).noise_levels()
    assert torch.allclose(whole.process, pieces.process, rtol=1e-6, atol=1e-12)


def test_save_load_and_summary(tmp_path: Path) -> None:
    """Levels are stored with the model and shown in its summary."""
    model = fitted(noise=(0.05, 0.03))
    model.save(tmp_path / "model.safetensors")
    again = GraphDMDBaseline.load(tmp_path / "model.safetensors")
    first, second = model.noise_levels(), again.noise_levels()
    assert isinstance(second, NoiseLevels)
    for name in ("process", "shared", "measurement"):
        assert torch.equal(getattr(first, name), getattr(second, name))
    assert "readings 0.0" in model.summary()
    assert again.summary() == model.summary()


def test_the_fit_leaves_random_numbers_alone() -> None:
    """A seeded program gives the same numbers after a fit."""
    data = [swing(seed)[0] for seed in range(3)]
    torch.manual_seed(5)
    # Creating one operator has always used some.
    GraphDMDBaseline(adjacency="laplacian")._new_operator(3, 0)
    expected = torch.randn(3)
    torch.manual_seed(5)
    GraphDMDBaseline(adjacency="laplacian").fit(data)
    assert torch.equal(torch.randn(3), expected)


def test_models_without_levels() -> None:
    """Models of rates and unfitted models say that they have none."""
    with pytest.raises(RuntimeError, match="must be fitted"):
        GraphDMDBaseline().noise_levels()
    rates = GraphRateBaseline(adjacency="laplacian").fit([swing(0)[0]])
    with pytest.raises(ValueError, match="does not estimate noise levels"):
        rates.noise_levels()


def observer_error(
    observer: KoopmanObserver, sequence: GraphSnapshotSequence, truth: torch.Tensor
) -> torch.Tensor:
    """Return the error of the estimates per channel after they have settled."""
    states = observer.filter(sequence).latents[:, :, :2]
    return (states - truth)[50:].square().mean(dim=(0, 1)).sqrt()


@pytest.mark.parametrize("noise", [(0.02, 0.01), (0.2, 0.15), (0.02, 0.3)])
@pytest.mark.parametrize("dictionary", ["affine", "quadratic"])
def test_observer_is_nearly_optimal_without_settings(
    noise: tuple[float, float], dictionary: str
) -> None:
    """Defaults from the fit are nearly as good as the true model and levels."""
    settings = {"dictionary": dictionary, "correct_noise": True}
    model = fitted(noise=noise, settings=settings)
    sequence, truth = swing(77, noise=noise)
    found = observer_error(KoopmanObserver(model), sequence, truth)
    best = KoopmanObserver(fitted())
    process, shared = torch.zeros_like(best._levels.process), best._levels.shared
    process[0, 1, 1] = 0.01
    variances = torch.tensor(noise, dtype=torch.float64).square()
    best._levels = NoiseLevels(process, 0 * shared, variances, 0 * variances)
    best = observer_error(best, sequence, truth)
    assert bool((found < 1.25 * best).all())


@pytest.mark.parametrize("noise", [(0.02, 0.01), (0.2, 0.15), (0.02, 0.3)])
def test_observer_never_loses_to_the_readings(noise: tuple[float, float]) -> None:
    """That also holds if noise has biased the fit."""
    model = fitted(noise=noise)
    sequence, truth = swing(77, noise=noise)
    found = observer_error(KoopmanObserver(model), sequence, truth)
    assert bool((found < 1.05 * torch.tensor(noise)).all())


def test_silent_nodes_profit_from_common_disturbances() -> None:
    """If all nodes are pushed together, the others tell how a silent one moves."""
    options = {"common": 0.9, "noise": (0.02, 0.02)}
    model = fitted(**options)
    sequence, truth = swing(88, **options)
    masks = torch.ones(300, NODES, dtype=torch.bool)
    masks[:, 5] = False
    silent = GraphSnapshotSequence.from_arrays(
        torch.stack([g.x for g in sequence]),
        EDGES,
        observation_masks=masks,
        dtype=torch.float64,
    )

    def error(observer: KoopmanObserver) -> float:
        states = observer.filter(silent).latents[:, 5, :2]
        return float((states - truth[:, 5])[50:].square().mean().sqrt())

    known = KoopmanObserver(model)
    alone = KoopmanObserver(model)
    alone._levels = model._noise.without_shared()
    assert error(known) < 0.8 * error(alone)


def test_own_numbers_still_count() -> None:
    """Passing noise levels to the observer replaces those of the fit."""
    model = fitted(noise=(0.05, 0.05))
    sequence, _ = swing(3, noise=(0.05, 0.05))
    default = KoopmanObserver(model).filter(sequence).latents
    trusting = KoopmanObserver(model, observation_noise=1e-10).filter(sequence).latents
    readings = torch.stack([g.x for g in sequence])
    assert torch.allclose(trusting[1:, :, :2], readings[1:], atol=1e-3)
    assert not torch.allclose(default[1:, :, :2], readings[1:], atol=1e-3)


def test_neural_models_keep_their_defaults() -> None:
    """Nothing changes for models that do not know their noise."""
    torch.manual_seed(0)
    neural = GraphKoopmanModel(
        SAGEEncoder(2, 8, 4), SAGEDecoder(4, 8, 2), latent_dim=4, time_step=1.0
    )
    observer = KoopmanObserver(neural)
    assert observer.process_noise == 1e-3
    assert observer.observation_noise == 1e-2
    assert observer.initial_covariance == 1.0


def test_shared_part_never_exceeds_the_whole() -> None:
    """The covariance of a network of any size has no negative eigenvalue."""
    generator = torch.Generator().manual_seed(0)
    for rank in (2, 4):
        for _ in range(20):
            root = torch.randn(2, 4, rank, generator=generator, dtype=torch.float64)
            process = root @ root.transpose(1, 2)
            other = torch.randn(8, 8, generator=generator, dtype=torch.float64)
            pairs = (3 * (other + other.T)).reshape(2, 4, 2, 4).transpose(1, 2)
            nothing = torch.zeros(4, dtype=torch.float64)
            levels = NoiseLevels(*_common(process, pairs), nothing, nothing)
            assert bool(
                (
                    levels.process_std >= process.diagonal(dim1=1, dim2=2).sqrt() - 1e-9
                ).all()
            )
            for kind in ([0], [0, 1], [0, 0, 0, 1], [1] * 6 + [0] * 3):
                whole = levels.between_nodes(torch.tensor(kind))
                assert torch.allclose(whole, whole.T, atol=1e-10)
                low = torch.linalg.eigvalsh(whole)[0]
                assert float(low) > -1e-8 * float(whole.diagonal().max())
    made = _nonnegative(torch.tensor([[1.0, 3.0], [3.0, 1.0]]).double())
    assert float(torch.linalg.eigvalsh(made)[0]) >= -1e-12


def test_what_nodes_share_is_kept() -> None:
    """If it exceeds the disturbances of a node in one direction, these are raised."""
    process = torch.diag(torch.tensor([1e-10, 1.0], dtype=torch.float64))[None]
    pairs = torch.tensor([[1e-5, 2e-3], [2e-3, 0.9]], dtype=torch.float64)[None, None]
    raised, shared = _common(process, pairs)
    assert torch.allclose(shared, pairs)
    assert raised[0].diagonal().tolist() == pytest.approx([1e-5, 1.0], rel=0.05)


def test_random_fields_give_the_answer_of_a_full_simulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The short way for linear observables agrees with the general one."""
    options = {"noise": (0.05, 0.03), "common": 0.3}
    short = fitted(**options).noise_levels()
    data = MultiTrajectory([swing(seed, **options)[0] for seed in range(6)])

    def affine(states: torch.Tensor) -> torch.Tensor:
        return torch.cat([states, torch.zeros_like(states[..., :1])], dim=-1)

    general = GraphDMDBaseline(adjacency="laplacian", dictionary=affine).fit(data)
    other = general.noise_levels()
    assert torch.allclose(short.measurement_std, other.measurement_std, rtol=0.03)
    assert torch.allclose(short.process_std, other.process_std, rtol=0.05, atol=0.005)


@pytest.mark.parametrize("channels", [1, 2, 3])
@pytest.mark.parametrize("function", [torch.sqrt, torch.log])
def test_functions_with_a_limited_range(function: object, channels: int) -> None:
    """Noise that leaves the range of a function does not break the fit."""
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(80, NODES, channels, generator=generator, dtype=torch.float64)
    x[::7, ::3] = 0.0 if function is torch.sqrt else 1e-12
    data = GraphSnapshotSequence.from_arrays(x, EDGES, dtype=torch.float64)

    def dictionary(states: torch.Tensor) -> torch.Tensor:
        return torch.cat([states, function(states)], dim=-1)

    model = GraphDMDBaseline(adjacency="random_walk", dictionary=dictionary).fit(data)
    levels = model.noise_levels()
    for part in (levels.process, levels.shared, levels.measurement):
        assert bool(torch.isfinite(part).all())
    states = KoopmanObserver(model, observation_noise=1e-4).filter(data).latents
    assert bool(torch.isfinite(states[:, :, :channels]).all())


def test_a_failing_estimate_leaves_the_model_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without an estimate, all errors count as disturbances."""

    def fail(*_: object) -> None:
        raise torch.linalg.LinAlgError("no convergence")

    monkeypatch.setattr(noise_module, "_separate", fail)
    model = fitted(noise=(0.05, 0.03))
    levels = model.noise_levels()
    assert levels.problem is not None
    assert levels.process_std[0].tolist() == pytest.approx(model._training.residual)


def test_every_row_with_a_guess() -> None:
    """Rows with guessed neighbors count if there are hardly any others."""
    nodes, generator = 30, torch.Generator().manual_seed(0)
    edges = torch.tensor([[a, b] for a in range(nodes) for b in range(nodes) if a != b])
    x = torch.zeros(200, nodes, 1, dtype=torch.float64)
    for t in range(199):
        push = torch.randn(nodes, 1, generator=generator, dtype=torch.float64)
        x[t + 1] = 0.8 * x[t] + 0.1 * push
    masks = torch.rand(200, nodes, generator=generator) > 0.3
    data = GraphSnapshotSequence.from_arrays(
        x, edges.T, observation_masks=masks, dtype=torch.float64
    )
    levels = GraphDMDBaseline(adjacency="random_walk").fit(data).noise_levels()
    assert float(levels.process_std) == pytest.approx(0.1, rel=0.1)


def test_unknown_noise_is_not_silent() -> None:
    """The observer says that it takes the readings for exact."""
    options = {"noise": (0.05, 0.1), "steps": 400, "push": 0.3}
    data = [swing(seed, **options)[0] for seed in range(6)]
    model = GraphDMDBaseline(adjacency="laplacian", delays=3).fit(data)
    assert model.noise_levels().problem is not None
    with pytest.warns(UserWarning, match="takes the readings for exact"):
        KoopmanObserver(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        KoopmanObserver(model, observation_noise=0.01)


def test_silent_nodes_start_at_a_usual_value() -> None:
    """The first estimate of a node that never reports is not zero."""
    options = {"noise": (0.02, 0.02), "level": 20.0}
    model = fitted(**options)
    sequence, truth = swing(88, **options)
    masks = torch.ones(300, NODES, dtype=torch.bool)
    masks[:, 5] = False
    silent = GraphSnapshotSequence.from_arrays(
        torch.where(masks[..., None], torch.stack([g.x for g in sequence]), 0.0),
        EDGES,
        observation_masks=masks,
        dtype=torch.float64,
    )
    for estimate in (KoopmanObserver(model).filter, KoopmanObserver(model).smooth):
        found = estimate(silent)
        width = found.latents.shape[2]
        place = 5 * width + torch.arange(2)
        doubt = found.covariances[:, place, place].sqrt()
        wrong = (found.latents[:, 5, :2] - truth[:, 5]).abs() / doubt
        assert float(wrong[:20].max()) < 6


def test_many_channels_do_not_slow_the_fit_down() -> None:
    """The estimate takes the same number of regressions for any number of channels."""
    generator = torch.Generator().manual_seed(0)
    calls = []
    original = GraphDMDBaseline._regression

    def counted(self: GraphDMDBaseline, *args: object, **options: object) -> object:
        calls.append(1)
        return original(self, *args, **options)

    counts = []
    for channels in (1, 12):
        x = torch.randn(300, NODES, channels, generator=generator, dtype=torch.float64)
        data = GraphSnapshotSequence.from_arrays(x, EDGES, dtype=torch.float64)
        calls.clear()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(GraphDMDBaseline, "_regression", counted)
            GraphDMDBaseline(adjacency="laplacian").fit(data)
        counts.append(len(calls))
    assert counts[0] == counts[1]


RING = torch.stack([torch.arange(10), (torch.arange(10) + 1) % 10])
RING = torch.cat([RING, RING.flip(0)], dim=1)


def forgetful(
    seed: int,
    memory: float,
    *,
    steps: int = 400,
    common: float = 0.0,
    noise: float = 0.0,
) -> GraphSnapshotSequence:
    """Return nodes that keep a share of their state, pushed with a size of 0.1."""
    generator = torch.Generator().manual_seed(seed)
    size = (steps, 10)
    own = torch.randn(size, generator=generator, dtype=torch.float64)
    shared = torch.randn(steps, 1, generator=generator, dtype=torch.float64)
    x = torch.zeros(size, dtype=torch.float64)
    push = 0.1 * ((1 - common) ** 0.5 * own + common**0.5 * shared)
    for t in range(steps - 1):
        x[t + 1] = memory * x[t] + push[t]
    x = x + noise * torch.randn(size, generator=generator, dtype=torch.float64)
    return GraphSnapshotSequence.from_arrays(x[..., None], RING, dtype=torch.float64)


@pytest.mark.parametrize(("memory", "delays"), [(0.1, 1), (0.3, 1), (0.9, 2)])
def test_disturbances_are_not_taken_for_noise(memory: float, delays: int) -> None:
    """The error of the coefficients counts, which nodes that forget make large."""
    found = 0
    for seed in range(12):
        data = [forgetful(100 * seed + part, memory) for part in range(2)]
        levels = GraphDMDBaseline(adjacency="random_walk", delays=delays).fit(data)
        levels = levels.noise_levels()
        found += float(levels.measurement) > 0
        assert float(levels.process_std) > 0.07
        assert (levels.problem is None) == bool(levels.measurement_error.isfinite())
    # One in forty is expected.
    assert found <= 2


def test_the_error_of_a_level_is_right() -> None:
    """Levels scatter over repetitions as much as their standard errors say."""
    levels = []
    for seed in range(30):
        data = forgetful(seed, 0.8, steps=600, noise=0.08)
        levels.append(GraphDMDBaseline(adjacency="random_walk").fit(data)._noise)
    assert all(item.problem is None for item in levels)
    found = torch.cat([item.measurement for item in levels])
    stated = torch.cat([item.measurement_error for item in levels])
    assert float(found.mean()) == pytest.approx(0.0064, rel=0.1)
    assert 0.6 < float(found.std() / stated.mean()) < 1.6


def test_noise_of_sensors_does_not_explain_what_nodes_share() -> None:
    """Totals keep their uncertainty where noise and pushes look alike."""
    for seed in range(6):
        data = [forgetful(100 * seed + part, 0.1, common=0.8) for part in range(4)]
        model = GraphDMDBaseline(adjacency="random_walk").fit(data)
        assert float(model.noise_levels().shared_share) == pytest.approx(0.8, abs=0.08)
        assert float(model.noise_levels().process_std) == pytest.approx(0.1, rel=0.1)


def test_weak_noise_has_a_bound() -> None:
    """Noise that is not clearly above zero is not reported as exactly zero."""
    data = [forgetful(seed, 0.9, steps=300, noise=0.015) for seed in range(3)]
    model = GraphDMDBaseline(adjacency="random_walk").fit(data)
    levels = model.noise_levels()
    assert levels.problem is None
    assert float(levels.measurement) == 0.0
    error = float(levels.measurement_error)
    assert 0.0 < error < 0.05 * 0.01
    assert "readings below 0.0" in str(levels)
    assert 4 * error > 0.015**2
    assert float(levels.likely_measurement()) == error
    # The observer does not claim to know what it cannot know.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = KoopmanObserver(model).filter(data[0])
    claimed = found.covariances[100].diagonal()[::2].mean().sqrt()
    assert 0.005 < float(claimed) < 0.03


def test_channels_have_their_own_verdict() -> None:
    """One channel without memory does not hide the noise of the others."""
    generator = torch.Generator().manual_seed(0)
    slow = torch.stack([g.x for g in forgetful(0, 0.9, steps=1500, noise=0.1)])
    white = torch.randn(slow.shape, generator=generator, dtype=torch.float64)
    data = GraphSnapshotSequence.from_arrays(
        torch.cat([slow, white], dim=2), RING, dtype=torch.float64
    )
    levels = GraphDMDBaseline(adjacency="random_walk").fit(data).noise_levels()
    assert levels.measurement_std[0] == pytest.approx(0.1, rel=0.1)
    assert torch.isinf(levels.measurement_error).tolist() == [False, True]
    assert levels.problem is not None and levels.problem.startswith("for x1, ")
    assert "readings unknown" in str(levels).splitlines()[1]


@pytest.mark.parametrize("error", [ValueError, AssertionError, RuntimeError])
def test_dictionaries_that_check_their_input(error: type[Exception]) -> None:
    """The estimate must not break a fit whose data are fine."""
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(300, 10, 1, generator=generator, dtype=torch.float64) * 1e-3
    data = GraphSnapshotSequence.from_arrays(x, RING, dtype=torch.float64)

    def roots(states: torch.Tensor) -> torch.Tensor:
        if bool((states < 0).any()):
            raise error("counts must not be negative")
        return torch.cat([states, states.sqrt()], dim=-1)

    model = GraphDMDBaseline(adjacency="random_walk", dictionary=roots).fit(data)
    levels = model.noise_levels()
    assert levels.problem is not None and "must not be negative" in levels.problem
    assert float(levels.process_std) == pytest.approx(
        model._require_training().residual[0], rel=0.05
    )


def test_one_node_of_a_kind() -> None:
    """The description does not claim that a node shares something with itself."""
    data = forgetful(0, 0.8)
    kinds = torch.zeros(10, dtype=torch.long)
    kinds[3] = 1
    data = GraphSnapshotSequence.from_arrays(
        torch.stack([g.x for g in data]), RING, node_type=kinds, dtype=torch.float64
    )
    model = GraphDMDBaseline(adjacency="random_walk", node_kinds=True).fit(data)
    first, second = str(model.noise_levels()).splitlines()[:2]
    assert "or there is only one" in second and "only one" not in first


def test_strong_noise_of_slow_states_is_found() -> None:
    """The errors that noise causes change with the coefficients, too."""
    found = []
    for start in range(0, 60, 6):
        data = [forgetful(start + part, 0.95, noise=0.6) for part in range(6)]
        model = GraphDMDBaseline(adjacency="random_walk", correct_noise=True).fit(data)
        levels = model.noise_levels()
        assert levels.problem is None
        assert float(levels.process_std) < 0.2
        found.append((float(levels.measurement) - 0.36, levels.measurement_error))
    # Without a bias, the mean of ten has a third of the error of one.
    wrong, stated = (torch.tensor(values).mean() for values in zip(*found, strict=True))
    assert abs(float(wrong)) < 1.2 * float(stated)


@pytest.mark.parametrize("lags", [1, 3])
def test_test_noise_has_no_relations_by_chance(lags: int) -> None:
    """Its products are exact where random numbers only come close."""
    generator = torch.Generator().manual_seed(0)
    period = 2 * lags + 1
    noise = noise_module._test_noise((20 * period, 50, 2), lags, generator)
    assert float(noise.square().mean()) == pytest.approx(1.0)
    for lag in range(1, period):
        assert float((noise[lag:] * noise[:-lag]).abs().max()) == 0.0


@pytest.mark.parametrize("memory", [0.05, 0.2])
def test_coefficients_that_are_far_off_do_not_look_like_noise(memory: float) -> None:
    """A slow system with noise and a fast one without it look nearly the same."""
    for seed in range(20):
        data = [forgetful(50 * seed + part, memory, steps=300) for part in range(2)]
        levels = GraphDMDBaseline(adjacency="random_walk").fit(data).noise_levels()
        assert float(levels.measurement) == 0.0
        assert levels.problem is not None
        assert float(levels.process_std) == pytest.approx(0.1, rel=0.1)


@pytest.mark.parametrize("noise", [0.1, 0.3])
def test_a_rare_kind_does_not_decide_for_all(noise: float) -> None:
    """A kind in one of many recordings says nothing about the sensors."""
    recordings = []
    for seed in range(30):
        kinds = torch.zeros(10, dtype=torch.long)
        kinds[7:] = int(seed == 29)
        item = forgetful(seed, 0.9, steps=40, noise=noise)
        recordings.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack([g.x for g in item]),
                RING,
                node_type=kinds,
                dtype=torch.float64,
            )
        )
    model = GraphDMDBaseline(adjacency="random_walk", node_kinds=True)
    levels = model.fit(recordings).noise_levels()
    assert levels.problem is None
    assert float(levels.measurement_std) == pytest.approx(noise, rel=0.1)
    common, rare = levels.process_std[:, 0].tolist()
    # The noise stays in the disturbances of the rare kind, which errs on the safe side.
    assert common < 0.8 * rare
    assert rare > noise


def test_a_kind_with_few_rows_does_not_decide_for_all() -> None:
    """That holds also if these rows come from several recordings."""
    recordings = []
    for seed in range(35):
        rare = seed >= 30
        item = forgetful(seed, 0.9, steps=8 if rare else 40, noise=0.3)
        kinds = torch.zeros(10, dtype=torch.long)
        kinds[7:] = int(rare)
        recordings.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack([g.x for g in item]),
                RING,
                node_type=kinds,
                dtype=torch.float64,
            )
        )
    model = GraphDMDBaseline(adjacency="random_walk", node_kinds=True)
    levels = model.fit(recordings).noise_levels()
    assert levels.problem is None
    assert float(levels.measurement_std) == pytest.approx(0.3, rel=0.1)


def test_missing_readings_do_not_hide_the_noise() -> None:
    """The corrected fit leaves out many rows, but not the test for noise."""
    for start in range(0, 32, 4):
        recordings = []
        for seed in range(start, start + 4):
            generator = torch.Generator().manual_seed(seed)
            item = forgetful(seed, 0.9, noise=0.05)
            masks = torch.rand(400, 10, generator=generator) > 0.2
            recordings.append(
                GraphSnapshotSequence.from_arrays(
                    torch.where(
                        masks[..., None], torch.stack([g.x for g in item]), 0.0
                    ),
                    RING,
                    observation_masks=masks,
                    dtype=torch.float64,
                )
            )
        model = GraphDMDBaseline(adjacency="random_walk", correct_noise=True)
        levels = model.fit(recordings).noise_levels()
        assert float(levels.measurement_std) == pytest.approx(0.05, rel=0.4)


def test_guessed_neighbors_do_not_look_like_noise() -> None:
    """Strong inputs, missing readings, and exact sensors leave no related errors."""
    fired = 0
    for start in range(0, 40, 4):
        recordings = []
        for seed in range(start, start + 4):
            generator = torch.Generator().manual_seed(seed)
            options = {"generator": generator, "dtype": torch.float64}
            drive = torch.randn(400, 1, **options)
            x = torch.zeros(400, 10, dtype=torch.float64)
            for t in range(399):
                x[t + 1] = (
                    0.2 * x[t] + 0.3 * drive[t] + 0.1 * torch.randn(10, **options)
                )
            masks = torch.rand(400, 10, generator=generator) > 0.15
            recordings.append(
                GraphSnapshotSequence.from_arrays(
                    torch.where(masks, x, 0.0)[..., None],
                    RING,
                    control_inputs=drive,
                    observation_masks=masks,
                    dtype=torch.float64,
                )
            )
        model = GraphDMDBaseline(adjacency="random_walk").fit(recordings)
        fired += float(model.noise_levels().measurement) > 0
    assert fired <= 1


def test_recordings_that_say_nothing_are_left_out() -> None:
    """Recordings shorter than the delays, or without readings, change no level."""
    data = [forgetful(seed, 0.9, noise=0.1) for seed in range(4)]
    silent = GraphSnapshotSequence.from_arrays(
        torch.zeros(50, 10, 1),
        RING,
        observation_masks=torch.zeros(50, 10, dtype=torch.bool),
        dtype=torch.float64,
    )
    model = GraphDMDBaseline(adjacency="random_walk")
    levels = model.fit(data).noise_levels()
    more = model.fit([*data, forgetful(9, 0.9, steps=2), silent]).noise_levels()
    assert torch.allclose(levels.measurement, more.measurement, rtol=0.02)
    assert more.problem is None


@pytest.mark.parametrize("name", ["_unbiased_factors", "_clean_errors"])
def test_any_failing_part_leaves_the_fit(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The errors of the fit then count as disturbances, and the reason is given."""

    def fail(*_: object) -> None:
        raise RuntimeError("out of luck")

    monkeypatch.setattr(noise_module, name, fail)
    data = forgetful(0, 0.9)
    model = GraphDMDBaseline(adjacency="random_walk").fit(data)
    levels = model.noise_levels()
    assert levels.problem is not None and "out of luck" in levels.problem
    assert bool(torch.isinf(levels.measurement_error).all())
    assert float(levels.process_std) == pytest.approx(0.1, rel=0.05)


def test_infinite_levels_are_not_passed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the products of the errors overflow, the size of the errors is used."""
    original = noise_module._Products.own

    def broken(self: object) -> torch.Tensor:
        return original(self) * float("inf")

    monkeypatch.setattr(noise_module._Products, "own", broken)
    model = GraphDMDBaseline(adjacency="random_walk").fit(forgetful(0, 0.9))
    levels = model.noise_levels()
    assert levels.problem is not None
    assert float(levels.process_std) == pytest.approx(0.1, rel=0.05)


def test_a_kind_without_readings_in_the_stretches() -> None:
    """Its disturbances count as those of the loudest kind, and the fit says so."""
    kinds = torch.zeros(10, dtype=torch.long)
    kinds[8:] = 1
    x = torch.stack([g.x for g in forgetful(0, 0.8, steps=4000)])
    masks = torch.ones(4000, 10, dtype=torch.bool)
    masks[:, 8:] = False
    # Two readings in a row, far from the stretches that the estimate reads.
    masks[1000:1012, 8:] = True
    data = GraphSnapshotSequence.from_arrays(
        x, RING, node_type=kinds, observation_masks=masks, dtype=torch.float64
    )
    model = GraphDMDBaseline(adjacency="random_walk", node_kinds=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(noise_module, "_ROWS", 8000)
        levels = model.fit(data).noise_levels()
    assert levels.problem is not None
    assert levels.process_std[1].tolist() == levels.process_std[0].tolist()
