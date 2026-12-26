"""The Kalman observer for models with delays, against exact conditional means."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import Tensor

from koopman_graph import (
    DelayEmbeddingEncoder,
    GNNDecoder,
    GNNEncoder,
    GraphKoopmanModel,
)
from koopman_graph.adaptation import JointStateTopologyObserver, KoopmanObserver
from koopman_graph.baselines import GraphDMDBaseline, GraphRateBaseline
from koopman_graph.baselines._graph_lift import DictionaryLift
from koopman_graph.data import GraphSnapshotSequence

EDGES = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
NODES = 4


def _angles(
    seed: int, steps: int = 60, noise: float = 0.0, offset: float = 0.0
) -> Tensor:
    """Return only the angles of coupled swinging nodes, not their speeds."""
    generator = torch.Generator().manual_seed(seed)
    links = torch.zeros(NODES, NODES, dtype=torch.float64)
    links[EDGES[0], EDGES[1]] = 1.0
    laplacian = torch.diag(links.sum(dim=1)) - links
    angle, speed = torch.randn(2, NODES, dtype=torch.float64, generator=generator)
    rows = []
    for _ in range(steps):
        rows.append(angle)
        speed = 0.98 * speed - 0.1 * (laplacian @ angle) - 0.05 * angle
        angle = angle + 0.4 * speed
    values = torch.stack(rows) + offset
    noise = noise * torch.randn(values.shape, dtype=torch.float64, generator=generator)
    return (values + noise)[..., None]


def _sequence(values: Tensor, mask: Tensor | None = None) -> GraphSnapshotSequence:
    """Put values on the graph."""
    return GraphSnapshotSequence.from_arrays(
        values, EDGES, dtype=torch.float64, observation_masks=mask
    )


def _model(dictionary: str = "linear", **options: object) -> GraphDMDBaseline:
    """Fit a model that needs two readings, because speeds are not measured."""
    model = GraphDMDBaseline(
        adjacency="laplacian", delays=2, dictionary=dictionary, **options
    )
    return model.fit([_sequence(_angles(seed)) for seed in range(8)])


def _exact(
    model: GraphDMDBaseline,
    values: Tensor,
    mask: Tensor,
    *,
    drift: float,
    error: float,
    doubt: float,
    smooth: bool,
) -> Tensor:
    """Condition the joint Gaussian of all states on the readings, by brute force."""
    network = model.operator.effective_matrix(EDGES, NODES).detach()
    size, steps = len(network), len(values)
    newest = torch.zeros(size, dtype=torch.bool)
    newest[::2] = True
    cause = torch.diag(newest.double()) * drift
    # Every state is a sum of the first one and the disturbances.
    first = values[0, :, 0].repeat_interleave(2)
    means, spread = [first], torch.zeros(size * steps, size * steps).double()
    spread[:size, :size] = doubt * torch.eye(size)
    maps = torch.zeros(size * steps, size * steps, dtype=torch.float64)
    for step in range(steps):
        maps[step * size : (step + 1) * size, step * size : (step + 1) * size] = (
            torch.eye(size)
        )
        if step:
            means.append(network @ means[-1])
            now, before = (
                slice(step * size, (step + 1) * size),
                slice((step - 1) * size, step * size),
            )
            maps[now, : step * size] = network @ maps[before, : step * size]
            spread[now, now] = cause
    joint = maps @ spread @ maps.T
    mean = torch.cat(means)
    read = torch.zeros(steps, NODES, size * steps, dtype=torch.float64)
    for step in range(steps):
        for node in range(NODES):
            read[step, node, step * size + 2 * node] = 1.0
    result = []
    for step in range(steps):
        known = mask.clone()
        if not smooth:
            known[step + 1 :] = False
        rows = read[known]
        gap = values[..., 0][known] - rows @ mean
        inner = rows @ joint @ rows.T + error * torch.eye(len(rows))
        estimate = mean + joint @ rows.T @ torch.linalg.solve(inner, gap)
        result.append(estimate[step * size : (step + 1) * size].reshape(NODES, 2))
    return torch.stack(result)


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("observation_model", ["latent_encode", "decoder_jacobian"])
def test_estimates_are_the_exact_conditional_means(
    smooth: bool, observation_model: str
) -> None:
    """Every reading counts once, also through the older readings in the state."""
    torch.manual_seed(0)
    model = _model()
    values = _angles(20, steps=9, noise=0.05)
    mask = torch.rand(9, NODES) > 0.3
    mask[0] = True
    mask[4] = False
    settings = {"process_noise": 1e-3, "observation_noise": 4e-3}
    observer = KoopmanObserver(
        model, initial_covariance=0.5, observation_model=observation_model, **settings
    )
    sequence = _sequence(torch.where(mask[..., None], values, 1e3), mask)
    found = observer.smooth(sequence) if smooth else observer.filter(sequence)
    expected = _exact(
        model, values, mask, drift=1e-3, error=4e-3, doubt=0.5, smooth=smooth
    )
    torch.testing.assert_close(found.latents, expected, atol=1e-8, rtol=1e-6)


def test_a_silent_node_is_estimated_from_its_neighbors() -> None:
    """The delays supply the unmeasured speeds, which one reading cannot."""
    model = _model("affine")
    values = _angles(31, offset=0.0)
    mask = torch.ones(60, NODES, dtype=torch.bool)
    mask[10:, 1] = False
    sequence = _sequence(torch.where(mask[..., None], values, 0.0), mask)
    observer = KoopmanObserver(model, process_noise=1e-6, observation_noise=1e-6)
    filled = observer.impute(sequence, use_smoother=False)
    estimate = torch.stack([snapshot.x for snapshot in filled])
    error = (estimate - values)[30:, 1].square().mean().sqrt()
    assert error < 0.02 * values[30:, 1].std()
    single = GraphDMDBaseline(adjacency="laplacian", dictionary="affine").fit(
        [_sequence(_angles(seed)) for seed in range(8)]
    )
    filled = KoopmanObserver(single).impute(sequence, use_smoother=False)
    other = torch.stack([snapshot.x for snapshot in filled])
    assert (other - values)[30:, 1].square().mean().sqrt() > 10 * error


def test_the_constant_observable_stays_one() -> None:
    """It is known, so readings and gaps do not move it."""
    model = _model("affine")
    values = _angles(5, noise=0.1, offset=3.0)
    mask = torch.ones(60, NODES, dtype=torch.bool)
    mask[20:40] = False
    model = GraphDMDBaseline(adjacency="laplacian", delays=2).fit(
        [_sequence(_angles(seed, offset=3.0)) for seed in range(8)]
    )
    for result in (
        KoopmanObserver(model).filter(_sequence(values, mask)),
        KoopmanObserver(model).smooth(_sequence(values, mask)),
    ):
        torch.testing.assert_close(
            result.latents[..., -1], torch.ones(60, NODES).double(), atol=1e-6, rtol=0
        )
        assert bool(torch.isfinite(result.covariances).all())


@pytest.mark.parametrize("dictionary", ["quadratic", "own"])
def test_products_of_readings(dictionary: str) -> None:
    """Only the reading is measured, and only stored terms get no noise."""

    def with_sine(states: Tensor) -> Tensor:
        return torch.cat([states, torch.sin(states[..., :1])], dim=-1)

    model = _model(with_sine if dictionary == "own" else dictionary, ridge=1e-6)
    measured, stored = model.encoder.sources(1, model.latent_dim)
    if dictionary == "own":
        assert measured.tolist() == [True, False, False]
        assert stored.tolist() == [False, True, False]
    else:
        # x, x[-1], x*x, x*x[-1], x[-1]*x[-1], 1
        assert measured.tolist() == [True, False, False, False, False, False]
        assert stored.tolist() == [False, True, False, False, True, True]
    values = _angles(8, noise=0.05)
    result = KoopmanObserver(model, observation_noise=2.5e-3).filter(_sequence(values))
    clean = _angles(8)
    error = (result.latents[5:, :, 0] - clean[5:, :, 0]).square().mean().sqrt()
    assert error < 0.05


@pytest.mark.parametrize("observation_model", ["latent_encode", "decoder_jacobian"])
def test_neural_models_with_delays(observation_model: str) -> None:
    """The encoder sees the window as in training, with estimates for the gaps."""
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        DelayEmbeddingEncoder(GNNEncoder(3, 8, 4), n_delays=3),
        GNNDecoder(4, 8, 1),
        latent_dim=4,
        time_step=1.0,
        n_delays=3,
    )
    values = _angles(3, steps=12).float()
    sequence = GraphSnapshotSequence.from_arrays(values, EDGES)
    # Trust in the readings only: the estimate is the encoding of the window.
    observer = KoopmanObserver(
        model,
        process_noise=1e6,
        observation_noise=1e-6,
        observation_model=observation_model,
    )
    result = observer.filter(sequence)
    assert result.latents.shape == (12, NODES, 4)
    if observation_model == "latent_encode":
        with torch.no_grad():
            for step in (2, 7, 11):
                torch.testing.assert_close(
                    result.latents[step],
                    model.encode_at(sequence, step),
                    atol=1e-3,
                    rtol=1e-3,
                )
    mask = torch.ones(12, NODES, dtype=torch.bool)
    mask[5:8, 1] = False
    outcomes = []
    for filler in (0.0, 1e3):
        gaps = GraphSnapshotSequence.from_arrays(
            torch.where(mask[..., None], values, filler), EDGES, observation_masks=mask
        )
        outcomes.append(KoopmanObserver(model).smooth(gaps).latents)
    torch.testing.assert_close(outcomes[0], outcomes[1])


def test_rates_with_uneven_times() -> None:
    """A model of rates filters readings at uneven times with exact steps."""
    generator = torch.Generator().manual_seed(1)
    rate = torch.tensor([[-0.1, 1.0], [-1.0, -0.1]], dtype=torch.float64)

    def record(seed: int) -> GraphSnapshotSequence:
        draw = torch.Generator().manual_seed(seed)
        times = torch.rand(30, dtype=torch.float64, generator=draw).cumsum(0)
        start = torch.randn(NODES, 2, dtype=torch.float64, generator=draw)
        rows = [start @ torch.matrix_exp(rate * t).T for t in times]
        return GraphSnapshotSequence.from_arrays(
            torch.stack(rows), EDGES, timestamps=times, dtype=torch.float64
        )

    model = GraphRateBaseline(adjacency="laplacian").fit([record(s) for s in range(6)])
    clean = record(9)
    values = torch.stack([snapshot.x for snapshot in clean])
    noise = 0.1 * torch.randn(values.shape, dtype=torch.float64, generator=generator)
    noisy = GraphSnapshotSequence.from_arrays(
        values + noise, EDGES, timestamps=clean.timestamps, dtype=torch.float64
    )
    observer = KoopmanObserver(model, process_noise=1e-8, observation_noise=1e-2)
    error = (observer.smooth(noisy).latents[..., :2] - values).square().mean().sqrt()
    assert error < 0.05
    matrices = observer._transition_matrices(noisy)
    length = float(clean.timestamps[4] - clean.timestamps[3])
    step = torch.matrix_exp(rate * length)
    torch.testing.assert_close(matrices[3][:2, :2], step, atol=1e-5, rtol=0)


def test_joint_observer_still_refuses_delays() -> None:
    """It would have to update an operator whose rows are partly fixed."""
    model = GraphKoopmanModel(
        DelayEmbeddingEncoder(GNNEncoder(2, 8, 4), n_delays=2),
        GNNDecoder(4, 8, 1),
        latent_dim=4,
        time_step=1.0,
        n_delays=2,
        koopman="graph",
    )
    with pytest.raises(ValueError, match="n_delays"):
        JointStateTopologyObserver(model)


def _cooling(seed: int, noise: float = 0.0) -> Tensor:
    """Return heat that spreads along the path around a level of 3."""
    generator = torch.Generator().manual_seed(seed)
    links = torch.zeros(NODES, NODES, dtype=torch.float64)
    links[EDGES[0], EDGES[1]] = 1.0
    laplacian = torch.diag(links.sum(dim=1)) - links
    heat, rows = torch.randn(NODES, dtype=torch.float64, generator=generator), []
    for _ in range(80):
        rows.append(heat)
        heat = heat - 0.02 * laplacian @ heat
    values = 3.0 + torch.stack(rows)
    noise = noise * torch.randn(values.shape, dtype=torch.float64, generator=generator)
    return (values + noise)[..., None]


@pytest.mark.parametrize("delays", [1, 2])
def test_products_do_not_make_the_filter_worse_than_the_readings(delays: int) -> None:
    """Squares are functions of the reading and not further measurements of it."""
    model = GraphDMDBaseline(
        adjacency="laplacian", delays=delays, dictionary="quadratic", ridge=1e-6
    ).fit([_sequence(_cooling(seed)) for seed in range(8)])
    observer = KoopmanObserver(model, process_noise=1e-4, observation_noise=0.04)
    values, truth = _cooling(9, noise=0.2), _cooling(9)[..., 0]
    estimate = observer.filter(_sequence(values)).latents[..., 0]
    raw = (values[..., 0] - truth)[20:].square().mean().sqrt()
    assert (estimate - truth)[20:].square().mean().sqrt() < 0.6 * raw


def test_functions_of_a_reading_have_their_own_uncertainty() -> None:
    """The variance of a square grows with the reading, checked by sampling.

    No function counts as more certain than the reading.
    """

    def functions(states: Tensor) -> Tensor:
        x, y = states[..., :1], states[..., 1:]
        parts = [states, x * y, y * y, torch.sin(3 * x), x * 0 + 2.0]
        return torch.cat(parts, dim=-1)

    lift = DictionaryLift(functions, 1)
    states = torch.tensor([[5.0, -2.0], [0.3, 0.0]], dtype=torch.float64)
    found = lift.noise_variances(states, 0.01)
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(200000, 2, 2, dtype=torch.float64, generator=generator)
    sampled = lift.lift(states + 0.1 * noise).var(dim=0)
    torch.testing.assert_close(found, sampled.clamp_min(0.01), rtol=0.03, atol=1e-5)
    # Far from linear, the fourth moment of the noise counts as well.
    loud = lift.noise_variances(0 * states, 4.0)
    assert loud[0, 2] == pytest.approx(16.0)
    assert loud[0, 3] == pytest.approx(32.0)


@pytest.mark.parametrize("kind", ["threshold", "without gradients", "numpy"])
def test_functions_without_a_derivative(kind: str) -> None:
    """Any function that fits also filters, and does not hurt."""

    def function(states: Tensor) -> Tensor:
        if kind == "threshold":
            extra = (states > 3.0).to(states)
        elif kind == "numpy":
            extra = torch.from_numpy(np.sin(states.numpy()))
        else:
            with torch.no_grad():
                extra = torch.sin(states)
        return torch.cat([states, extra], dim=-1)

    model = GraphDMDBaseline(adjacency="laplacian", dictionary=function)
    model.fit([_sequence(_cooling(seed)) for seed in range(8)])
    observer = KoopmanObserver(model, process_noise=1e-4, observation_noise=0.01)
    ratios = []
    for seed in range(5):
        values, truth = _cooling(seed + 9, noise=0.1), _cooling(seed + 9)[..., 0]
        estimate = observer.filter(_sequence(values)).latents[..., 0]
        raw = (values[..., 0] - truth).square().mean()
        ratios.append(float((estimate - truth).square().mean() / raw))
    assert sum(ratios) / len(ratios) < 0.8


@pytest.mark.parametrize("function", [torch.log, torch.sqrt, torch.asin])
def test_functions_with_a_limited_domain(function: object) -> None:
    """Noise may carry a small share below zero, where a logarithm is not defined."""
    generator = torch.Generator().manual_seed(0)
    links = torch.zeros(NODES, NODES, dtype=torch.float64)
    links[EDGES[0], EDGES[1]] = 1.0

    def growth() -> Tensor:
        share = 0.05 + 0.3 * torch.rand(NODES, generator=generator).double()
        rows = []
        for _ in range(40):
            rows.append(share)
            share = share + 0.1 * share * (0.9 - share)
        return torch.stack(rows)[..., None]

    model = GraphDMDBaseline(
        adjacency="laplacian",
        dictionary=lambda x: torch.cat([x, function(x)], dim=-1),
    ).fit([_sequence(growth()) for _ in range(6)])
    clean = growth()
    noise = 0.01 * torch.randn(clean.shape, generator=generator).double()
    result = KoopmanObserver(model).filter(_sequence((clean + noise).clamp_min(1e-3)))
    error = result.latents[..., 0] - clean[..., 0]
    assert float(error.square().mean().sqrt()) < 0.05


@pytest.mark.parametrize("adjacency", ["random_walk", "symmetric"])
@pytest.mark.parametrize("dictionary", ["linear", "affine", "quadratic"])
@pytest.mark.parametrize("level", [0.0, 300.0])
def test_the_joint_observer_keeps_the_constant(
    adjacency: str, dictionary: str, level: float
) -> None:
    """Its average over neighbors says the same, which must not blow up the fit."""
    if level and dictionary != "affine":
        pytest.skip("only the constant can describe a level")
    ring = torch.arange(8)
    edges = torch.stack([ring, (ring + 1) % 8])
    edges = torch.cat([edges, edges.flip(0)], dim=1)

    def record(seed: int, steps: int, own: float, link: float) -> Tensor:
        generator = torch.Generator().manual_seed(seed)
        state, rows = torch.randn(8, generator=generator).double(), []
        for _ in range(steps):
            rows.append(state)
            around = 0.5 * (state.roll(1) + state.roll(-1))
            push = 0.1 * torch.randn(8, generator=generator).double()
            state = own * state + link * around + push
        return level + torch.stack(rows)[..., None]

    def sequence(values: Tensor) -> GraphSnapshotSequence:
        return GraphSnapshotSequence.from_arrays(values, edges, dtype=torch.float64)

    model = GraphDMDBaseline(adjacency=adjacency, dictionary=dictionary)
    model.fit([sequence(record(seed, 60, 0.9, 0.05)) for seed in range(6)])
    # The rules have changed since the training.
    clean = record(50, 150, 0.6, 0.2)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(1))
    joint = JointStateTopologyObserver(
        model, process_noise=0.01, observation_noise=0.0025
    )
    result = joint.filter_and_adapt(sequence(clean + 0.05 * noise.double()))
    error = result.filter.latents[..., :1] - clean
    assert float(error.square().mean().sqrt()) < 0.055
    factors = model._stacked_factors()
    assert float(factors[0].abs().max()) < 2 + level
    if dictionary != "linear":
        width = model.latent_dim
        expected = torch.zeros(2 * width, dtype=torch.float64)
        expected[width - 1] = 1.0
        torch.testing.assert_close(factors[-1], expected)


@pytest.mark.parametrize("adjacency", ["symmetric", "random_walk"])
@pytest.mark.parametrize("level", [0.0, 3.0, 300.0])
def test_the_joint_observer_keeps_the_coupling(adjacency: str, level: float) -> None:
    """On a tree, nodes read their neighbors with different weights in total."""
    links = torch.tensor([[0, 0, 1, 1, 2, 2, 5], [1, 2, 3, 4, 5, 6, 7]])
    edges = torch.cat([links, links.flip(0)], dim=1)
    if adjacency == "random_walk":
        # A node without links reads nothing.
        edges = edges[:, (edges != 7).all(dim=0)]
    dense = torch.zeros(8, 8, dtype=torch.float64)
    dense[edges[0], edges[1]] = 1.0
    degree = dense.sum(dim=1).clamp_min(1.0)
    if adjacency == "symmetric":
        dense = dense / torch.outer(degree, degree).sqrt()
    else:
        dense = dense / degree[:, None]

    def record(seed: int, steps: int, noise: float = 0.0) -> GraphSnapshotSequence:
        generator = torch.Generator().manual_seed(seed)
        state, rows = torch.randn(8, generator=generator).double(), []
        for _ in range(steps):
            rows.append(state)
            push = 0.1 * torch.randn(8, generator=generator).double()
            state = 0.6 * state + 0.3 * dense @ state + push
        values = level + torch.stack(rows)[..., None]
        values = values + noise * torch.randn(values.shape, generator=generator)
        return GraphSnapshotSequence.from_arrays(values, edges, dtype=torch.float64)

    model = GraphDMDBaseline(adjacency=adjacency)
    model.fit([record(seed, 60) for seed in range(6)])
    joint = JointStateTopologyObserver(
        model, process_noise=0.01, observation_noise=0.0025
    )
    result = joint.filter_and_adapt(record(50, 400, noise=0.05))
    assert result.sparse_factors is not None
    assert float(model.operator.K_nbr[0, 0]) == pytest.approx(0.3, abs=0.08)
    assert float(model.operator.K_self[0, 0]) == pytest.approx(0.6, abs=0.08)


@pytest.mark.parametrize("silent", ["leaf", "hub", "isolated", "first snapshot"])
@pytest.mark.parametrize("level", [0.0, 20.0, 300.0])
def test_silent_sensors_do_not_bend_the_coupling(silent: str, level: float) -> None:
    """A node that starts far from its value must not look like a changed rule."""
    links = torch.tensor([[0, 0, 0, 0, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7]])
    if silent == "isolated":
        links = links[:, :-1]
    edges = torch.cat([links, links.flip(0)], dim=1)
    dense = torch.zeros(8, 8, dtype=torch.float64)
    dense[edges[0], edges[1]] = 1.0
    dense = dense / dense.sum(dim=1, keepdim=True).clamp_min(1.0)

    def record(seed: int, steps: int) -> Tensor:
        generator = torch.Generator().manual_seed(seed)
        state, rows = torch.randn(8, generator=generator).double(), []
        for _ in range(steps):
            rows.append(state)
            push = 0.1 * torch.randn(8, generator=generator).double()
            state = 0.6 * state + 0.3 * dense @ state + push
        return level + torch.stack(rows)[..., None]

    def sequence(values: Tensor, mask: Tensor | None = None) -> GraphSnapshotSequence:
        return GraphSnapshotSequence.from_arrays(
            values, edges, dtype=torch.float64, observation_masks=mask
        )

    model = GraphDMDBaseline(adjacency="random_walk")
    model.fit([sequence(record(seed, 60)) for seed in range(6)])
    clean = record(50, 300)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(1))
    mask = torch.ones(300, 8, dtype=torch.bool)
    if silent == "first snapshot":
        mask[0] = False
    else:
        mask[:, {"leaf": 3, "hub": 0, "isolated": 7}[silent]] = False
    values = torch.where(mask[..., None], clean + 0.05 * noise.double(), 0.0)
    joint = JointStateTopologyObserver(
        model, process_noise=0.01, observation_noise=0.0025
    )
    result = joint.filter_and_adapt(sequence(values, mask))
    assert result.filter.latents.shape[0] == 300
    assert float(model.operator.K_nbr[0, 0]) == pytest.approx(0.3, abs=0.09)
    assert float(model.operator.K_self[0, 0]) == pytest.approx(0.6, abs=0.06)


def test_a_window_without_links_gives_no_coupling() -> None:
    """Nothing tells it, and rounding must not decide."""
    model = GraphDMDBaseline(adjacency="random_walk")
    model.fit([_sequence(_cooling(seed)) for seed in range(4)])
    window = GraphSnapshotSequence.from_arrays(
        _cooling(9, noise=0.05),
        torch.zeros(2, 0, dtype=torch.long),
        dtype=torch.float64,
    )
    JointStateTopologyObserver(model).filter_and_adapt(window)
    assert float(model.operator.K_nbr.abs().max()) == 0.0


def test_the_unit_of_the_data_does_not_matter() -> None:
    """Pressure in pascal and in kilopascal gives the same estimates."""
    results = []
    mask = torch.ones(80, NODES, dtype=torch.bool)
    mask[:, 2] = False
    for unit in (1000.0, 1.0):
        runs = [_sequence(unit * (98 + _cooling(seed))) for seed in range(6)]
        model = GraphDMDBaseline(adjacency="laplacian").fit(runs)
        observer = KoopmanObserver(
            model,
            process_noise=(0.02 * unit) ** 2,
            observation_noise=(0.05 * unit) ** 2,
            initial_covariance=(100 * unit) ** 2,
        )
        values = _sequence(unit * (98 + _cooling(9, noise=0.05)), mask)
        for outcome in (observer.filter(values), observer.smooth(values)):
            constant = outcome.latents[..., 1]
            torch.testing.assert_close(
                constant, torch.ones_like(constant), rtol=0, atol=1e-9
            )
            results.append(
                torch.stack(
                    [
                        outcome.latents[..., 0] / unit,
                        outcome.covariances.diagonal(dim1=1, dim2=2)
                        .reshape(80, NODES, 2)[..., 0]
                        .sqrt()
                        / unit,
                    ]
                )
            )
    torch.testing.assert_close(results[0], results[2], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(results[1], results[3], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("sparsity", ["dense", "block_diagonal", "distributed"])
@pytest.mark.parametrize("mode", ["discrete", "continuous"])
def test_the_observer_steps_like_the_model(mode: str, sparsity: str) -> None:
    """Its matrices are those of the operator, also if that ignores neighbors."""
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GNNEncoder(2, 8, 3),
        GNNDecoder(3, 8, 2),
        latent_dim=3,
        time_step=0.1,
        koopman="graph",
        koopman_sparsity=sparsity,
        dynamics_mode=mode,
    )
    with torch.no_grad():
        for parameter in model.koopman.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    values = torch.randn(4, NODES, 2)
    sequence = GraphSnapshotSequence.from_arrays(
        values, EDGES, timestamps=torch.tensor([0.0, 0.1, 0.4, 0.5])
    )
    observer = KoopmanObserver(model)
    state = torch.randn(NODES, 3)
    for step, matrix in enumerate(observer._transition_matrices(sequence)):
        expected = observer._advance_mean(sequence, step, state)
        found = (matrix @ state.reshape(-1)).reshape(NODES, 3)
        torch.testing.assert_close(found, expected, atol=1e-5, rtol=1e-5)


def test_silent_nodes_of_a_nonlinear_system() -> None:
    """Products of the readings that exist help to estimate the nodes without any."""
    generator = torch.Generator().manual_seed(0)
    links = torch.zeros(NODES, NODES, dtype=torch.float64)
    links[EDGES[0], EDGES[1]] = 1.0

    def growth(start: Tensor) -> Tensor:
        state, rows = start, []
        for _ in range(60):
            rows.append(state)
            state = state + 0.15 * state * (1 - state)
            state = state - 0.05 * (torch.diag(links.sum(dim=1)) - links) @ state
        return torch.stack(rows)[..., None]

    def draw() -> Tensor:
        return 0.3 * torch.rand(NODES, dtype=torch.float64, generator=generator)

    model = GraphDMDBaseline(adjacency="laplacian", dictionary="quadratic")
    model.fit([_sequence(growth(draw())) for _ in range(8)])
    values = growth(draw())
    mask = torch.ones(60, NODES, dtype=torch.bool)
    mask[1:, 2] = False
    noise = 0.01 * torch.randn(values.shape, dtype=torch.float64, generator=generator)
    observer = KoopmanObserver(model, process_noise=1e-5, observation_noise=1e-4)
    result = observer.filter(_sequence(values + noise, mask)).latents[..., 0]
    error = (result - values[..., 0])[5:, 2].square().mean().sqrt()
    assert error < 0.05


def test_inputs_in_single_precision() -> None:
    """The usual type of inputs works with a model in double precision."""
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(60, 1, generator=generator)
    runs = [
        GraphSnapshotSequence.from_arrays(_angles(seed), EDGES, control_inputs=inputs)
        for seed in range(4)
    ]
    assert runs[0].control_inputs.dtype == torch.float32
    model = GraphDMDBaseline(adjacency="laplacian", delays=2).fit(runs)
    result = KoopmanObserver(model).filter(runs[0])
    assert bool(torch.isfinite(result.latents).all())
