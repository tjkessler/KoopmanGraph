"""Rates of change fitted by least squares, against systems with known rates."""

from __future__ import annotations

import math
import pickle
import warnings

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.analysis import decode_mode_shapes, spectral_residuals
from koopman_graph.baselines import (
    GraphDMDBaseline,
    GraphGrowthWarning,
    GraphRateBaseline,
)
from koopman_graph.data import GraphSnapshotSequence, interpolate_missing
from koopman_graph.identification._rates import NetworkFlow
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.model.timing import resolve_time_increments
from koopman_graph.operators import ContinuousGraphKoopmanOperator, GraphKoopmanOperator
from koopman_graph.uq import ConformalKoopmanUQ

L_SELF = torch.tensor([[0.0, 1.0], [-0.3, -0.35]], dtype=torch.float64)
L_NBR = torch.tensor([[0.0, 0.0], [-1.2, -0.05]], dtype=torch.float64)
B = torch.tensor([[0.0, 0.8], [0.3, 0.0]], dtype=torch.float64)
HEAT_SELF = torch.tensor([[-0.1]], dtype=torch.float64)
HEAT_NBR = torch.tensor([[-0.4]], dtype=torch.float64)
EDGES_OF_A_PAIR = torch.tensor([[0, 1], [1, 0]])


def _graph(num_nodes: int, seed: int) -> Tensor:
    """Return a connected undirected random graph."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.rand(num_nodes, num_nodes, generator=generator) < 1.5 / num_nodes
    path = torch.arange(num_nodes - 1)
    dense[path, path + 1] = True
    return (dense | dense.T).fill_diagonal_(False).nonzero().T


def _coupling(kind: str, edges: Tensor, num_nodes: int) -> list[Tensor]:
    """Return the matrices by which nodes read their neighbors, without the library."""
    links = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)
    links[edges[0], edges[1]] = 1.0
    out, into = links.sum(dim=1).clamp_min(1.0), links.sum(dim=0).clamp_min(1.0)
    if kind == "laplacian":
        return [torch.diag(links.sum(dim=1)) - links]
    if kind == "symmetric":
        return [links / (out[:, None] * out[None]).sqrt()]
    if kind == "random_walk":
        return [links / out[:, None]]
    return [links / out[:, None], (links.T / into[:, None]).contiguous()]


def _network(kind: str, edges: Tensor, num_nodes: int, *rates: Tensor) -> Tensor:
    """Assemble the rates of a whole network."""
    own, *others = rates
    total = torch.kron(torch.eye(num_nodes, dtype=torch.float64), own)
    for read, matrix in zip(_coupling(kind, edges, num_nodes), others, strict=False):
        total = total + torch.kron(read, matrix)
    return total


def _record(
    seed: int,
    *,
    steps: int = 30,
    longest: float = 0.4,
    noise: float = 0.0,
    offset: float = 0.0,
    kind: str = "laplacian",
    rates: tuple[Tensor, ...] = (L_SELF, L_NBR),
    inputs: bool = False,
    num_nodes: int = 12,
    edges: Tensor | None = None,
    even: bool = False,
) -> GraphSnapshotSequence:
    """Sample a linear network exactly, at uneven times."""
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape: int) -> Tensor:
        return torch.randn(*shape, dtype=torch.float64, generator=generator)

    edges = _graph(num_nodes, seed) if edges is None else edges
    network = _network(kind, edges, num_nodes, *rates)
    size = len(network)
    lengths = torch.rand(steps - 1, dtype=torch.float64, generator=generator)
    lengths = longest * (torch.ones(steps - 1) if even else 0.1 + 0.9 * lengths)
    controls = draw(steps, num_nodes, 2) if inputs else None
    state, rows = draw(size), []
    for step in range(steps):
        rows.append(state.reshape(num_nodes, -1))
        if step == steps - 1:
            break
        joint = torch.zeros(size + 1, size + 1, dtype=torch.float64)
        joint[:size, :size] = network
        if controls is not None:
            joint[:size, size] = (controls[step] @ B).reshape(-1)
        moved = torch.linalg.matrix_exp(joint.double() * float(lengths[step]))
        state = moved[:size, :size] @ state + moved[:size, size]
    values = torch.stack(rows) + offset
    times = torch.cat([torch.zeros(1, dtype=torch.float64), lengths.double().cumsum(0)])
    return GraphSnapshotSequence.from_arrays(
        values + noise * draw(*values.shape),
        edges,
        dtype=torch.float64,
        control_inputs=controls,
        timestamps=times,
    )


def _assert_rates(model: GraphRateBaseline, tolerance: float, *rates: Tensor) -> None:
    """Compare the fitted matrices with the true ones."""
    width = rates[0].shape[0]
    fitted = model._stacked_factors()[:width]
    size = model.latent_dim
    for index, expected in enumerate(rates):
        found = fitted[:, index * size : index * size + width]
        torch.testing.assert_close(found, expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize("correct_noise", [True, False])
@pytest.mark.parametrize("dictionary", ["linear", "affine"])
def test_rates_are_exact_for_any_intervals(
    correct_noise: bool, dictionary: str
) -> None:
    """Exact data at uneven times give the exact rates, also for long intervals."""
    model = GraphRateBaseline(
        adjacency="laplacian", dictionary=dictionary, correct_noise=correct_noise
    )
    model.fit([_record(seed, longest=0.7) for seed in range(6)])
    _assert_rates(model, 1e-5, L_SELF, L_NBR)


@pytest.mark.parametrize("kind", ["symmetric", "random_walk", "dual_random_walk"])
def test_every_kind_of_coupling(kind: str) -> None:
    """Averages, normalized sums, and both directions of one-way edges."""
    edges = None
    rates: tuple[Tensor, ...] = (L_SELF, L_NBR)
    if kind != "symmetric":
        generator = torch.Generator().manual_seed(1)
        edges = (torch.rand(12, 12, generator=generator) < 0.2).nonzero().T
        edges = edges[:, edges[0] != edges[1]]
    if kind == "dual_random_walk":
        rates = (L_SELF, L_NBR, -0.4 * L_NBR)
    runs = [_record(seed, kind=kind, rates=rates, edges=edges) for seed in range(5)]
    model = GraphRateBaseline(adjacency=kind).fit(runs)
    _assert_rates(model, 1e-5, *rates)
    forecast = model.predict_at(
        runs[0][0], step_deltas=runs[0].timestamps.diff().tolist()
    )
    torch.testing.assert_close(forecast[-1].x, runs[0][-1].x, atol=1e-5, rtol=0)


def test_very_fast_decay_next_to_slow_modes() -> None:
    """Diffusion around a hub is over within one interval, and still fits."""
    own = torch.tensor([[-0.05]], dtype=torch.float64)
    spread = torch.tensor([[-2.0]], dtype=torch.float64)
    leaves = torch.arange(1, 12)
    hub = torch.stack([torch.zeros(11, dtype=torch.long), leaves])
    star = torch.cat([hub, hub.flip(0)], dim=1)
    runs = [
        _record(seed, rates=(own, spread), edges=star, longest=0.5) for seed in range(4)
    ]
    model = GraphRateBaseline(adjacency="laplacian", correct_noise=False).fit(runs)
    _assert_rates(model, 1e-5, own, spread)


def test_uneven_steps_defeat_the_step_model_but_not_the_rates() -> None:
    """On a new network, rates forecast to rounding and equal steps do not."""
    runs = [_record(seed) for seed in range(6)]
    test = _record(99, num_nodes=25)
    deltas = test.timestamps.diff()
    rates = GraphRateBaseline(adjacency="laplacian").fit(runs)
    forecast = rates.predict_at(test[0], query_times=test.timestamps[1:].tolist())
    later = list(test)[1:]
    error = torch.stack([a.x - b.x for a, b in zip(forecast, later, strict=True)])
    assert float(error.abs().max()) < 1e-4
    with pytest.warns(UserWarning, match="GraphRateBaseline"):
        steps = GraphDMDBaseline(adjacency="laplacian", filter_degree=3).fit(runs)
    moved = steps.predict(test[0], len(deltas))
    wrong = torch.stack([a.x - b.x for a, b in zip(moved, later, strict=True)])
    assert float(wrong.abs().max()) > 0.1


def test_even_steps_agree_with_the_step_model() -> None:
    """With equal intervals the rates are the logarithm of the step."""
    runs = [_record(seed, even=True, longest=0.3) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian").fit(runs)
    assert model.time_step == pytest.approx(0.3)
    space = model.state_space(runs[0][0])
    exact = torch.linalg.matrix_exp(
        0.3 * _network("laplacian", runs[0].edge_index, 12, L_SELF, L_NBR)
    )
    torch.testing.assert_close(space.A, exact, atol=1e-6, rtol=0)
    forecast = model.predict(runs[0][0], 5)
    torch.testing.assert_close(forecast[4].x, runs[0][5].x, atol=1e-6, rtol=0)


def test_inputs_act_during_the_whole_interval() -> None:
    """Inputs per node that stay constant over each interval are recovered."""
    runs = [_record(seed, inputs=True) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian").fit(runs)
    _assert_rates(model, 1e-5, L_SELF, L_NBR)
    torch.testing.assert_close(model.operator.B[:, :2], B, atol=1e-6, rtol=0)
    sequence = runs[0]
    forecast = model.predict_at(
        sequence[0],
        step_deltas=sequence.timestamps.diff().tolist(),
        controls=list(sequence.control_inputs[:-1]),
    )
    torch.testing.assert_close(forecast[-1].x, sequence[-1].x, atol=1e-5, rtol=0)
    # The matrices for steps of another length do the same.
    space = model.state_space(sequence[0], time_step=0.2)
    pushed = model.predict_at(
        sequence[0], step_deltas=[0.2], controls=[sequence.control_inputs[0]]
    )
    state = space.A @ sequence[0].x.reshape(-1) + space.offset
    state = state + space.B @ sequence.control_inputs[0].reshape(-1)
    torch.testing.assert_close(state, pushed[0].x.reshape(-1))


def test_offsets_become_the_constant_term() -> None:
    """Data around 50 give the same rates."""
    runs = [_record(seed, offset=50.0) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian").fit(runs)
    _assert_rates(model, 1e-5, L_SELF, L_NBR)
    forecast = model.predict_at(runs[1][0], step_deltas=[0.1])
    assert abs(float(forecast[0].x.mean()) - 50.0) < 2.0


def test_changing_graphs_and_missing_readings() -> None:
    """Every interval uses the graph at its end, and gaps are bridged in time."""
    kinds = [_graph(8, seed) for seed in range(3)]
    generator = torch.Generator().manual_seed(0)
    state = torch.randn(16, dtype=torch.float64, generator=generator)
    times, rows, graphs = [0.0], [state.reshape(8, 2)], [kinds[0]]
    for step in range(60):
        length, edges = 0.05 + 0.2 * (step % 3), kinds[step % 3]
        network = _network("laplacian", edges, 8, L_SELF, L_NBR)
        if step % 20 == 19:
            state = torch.randn(16, dtype=torch.float64, generator=generator)
        state = torch.linalg.matrix_exp(length * network) @ state
        times.append(times[-1] + length)
        rows.append(state.reshape(8, 2))
        graphs.append(edges)
    cuts = [(0, 20), (21, 40), (41, 60)]
    runs = [
        GraphSnapshotSequence.from_dynamic_arrays(
            torch.stack(rows[a:b]),
            graphs[a:b],
            timestamps=torch.tensor(times[a:b], dtype=torch.float64),
            dtype=torch.float64,
        )
        for a, b in cuts
    ]
    model = GraphRateBaseline(adjacency="laplacian").fit(runs)
    _assert_rates(model, 1e-5, L_SELF, L_NBR)

    fits = []
    for filler in (0.0, 1e5):
        gaps = []
        for seed in range(6):
            run = _record(seed)
            generator = torch.Generator().manual_seed(seed)
            measured = torch.rand(len(run), 12, generator=generator) > 0.03
            values = torch.stack([snapshot.x for snapshot in run])
            gaps.append(
                GraphSnapshotSequence.from_arrays(
                    torch.where(measured[..., None], values, filler),
                    run.edge_index,
                    dtype=torch.float64,
                    timestamps=run.timestamps,
                    observation_masks=measured,
                )
            )
        fits.append(GraphRateBaseline(adjacency="laplacian").fit(gaps))
    torch.testing.assert_close(fits[0]._stacked_factors(), fits[1]._stacked_factors())
    _assert_rates(fits[0], 0.02, L_SELF, L_NBR)


def test_gaps_are_bridged_by_time_and_not_by_position() -> None:
    """A reading missing late in a long interval is close to the next one."""
    values = torch.tensor([[0.0], [-9.0], [10.0]])[..., None]
    measured = torch.tensor([[True], [False], [True]])
    times = torch.tensor([0.0, 9.0, 10.0], dtype=torch.float64)
    assert float(interpolate_missing(values, measured, times)[1]) == pytest.approx(9.0)
    assert float(interpolate_missing(values, measured)[1]) == pytest.approx(5.0)


def test_noise_and_random_forces_do_not_bias_the_decay() -> None:
    """Both kinds of error at once. Counting half of it into the average fails."""
    network_edges = _graph(12, 5)
    network = _network("laplacian", network_edges, 12, L_SELF, L_NBR)
    decay = -float(torch.linalg.eigvals(network).real.max())
    found = []
    for trial in range(6):
        generator = torch.Generator().manual_seed(trial)
        lengths = 0.05 + 0.35 * torch.rand(
            599, dtype=torch.float64, generator=generator
        )
        state, rows = torch.zeros(24, dtype=torch.float64), []
        for step in range(600):
            rows.append(state.reshape(12, 2))
            if step == 599:
                break
            length = float(lengths[step])
            force = torch.zeros(12, 2, dtype=torch.float64)
            force[:, 1] = torch.randn(12, dtype=torch.float64, generator=generator)
            state = torch.linalg.matrix_exp(length * network) @ state
            state = state + 0.2 * math.sqrt(length) * force.reshape(-1)
        clean = torch.stack(rows)
        noise = torch.randn(clean.shape, dtype=torch.float64, generator=generator)
        times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
        run = GraphSnapshotSequence.from_arrays(
            clean + 0.03 * noise, network_edges, timestamps=times, dtype=torch.float64
        )
        model = GraphRateBaseline(adjacency="laplacian").fit(run)
        modes = model.mode_intervals(run[0])
        low, high = modes.growth_rate_intervals[0]
        found.append((-float(modes.growth_rates[0]), float(low) < -decay < float(high)))
    typical = sorted(rate for rate, _ in found)[2:4]
    assert sum(typical) / 2 == pytest.approx(decay, rel=0.2)
    assert sum(hit for _, hit in found) >= 5


def test_intervals_of_noisy_recordings_contain_the_truth() -> None:
    """Coverage of 95% intervals over 16 repetitions, on a new network."""
    target = _graph(8, 77)
    truth = torch.linalg.eigvals(_network("laplacian", target, 8, L_SELF, L_NBR))
    truth = truth[truth.imag > 0]
    hits = []
    for trial in range(16):
        runs = [_record(100 * trial + run, noise=0.03) for run in range(6)]
        modes = (
            GraphRateBaseline(adjacency="laplacian").fit(runs).mode_intervals(target, 8)
        )
        nearest = (modes.eigenvalues[None] - truth[:, None]).abs().argmin(dim=1)
        ends = modes.growth_rate_intervals[nearest]
        turns = 2 * math.pi * modes.frequency_intervals[nearest]
        hits.append(
            torch.stack(
                [
                    (ends[:, 0] < truth.real) & (truth.real < ends[:, 1]),
                    (turns[:, 0] < truth.imag) & (truth.imag < turns[:, 1]),
                ]
            ).double()
        )
    coverage = torch.stack(hits).mean(dim=(0, 2))
    assert bool((coverage > 0.87).all()), coverage


def _turning(
    speed: float, longest: float, *, even: bool
) -> list[GraphSnapshotSequence]:
    """Record nodes that turn at a given speed without coupling."""
    own = torch.tensor([[-0.05, speed], [-speed, -0.05]], dtype=torch.float64)
    none = torch.zeros(2, 2, dtype=torch.float64)
    return [
        _record(seed, rates=(own, none), longest=longest, even=even, steps=20)
        for seed in range(4)
    ]


def test_a_mode_that_is_too_fast_for_the_sampling_is_reported() -> None:
    """Few readings per cycle give a warning, and too few give no result."""
    with pytest.warns(UserWarning, match="has 2.5 snapshots per cycle"):
        model = GraphRateBaseline(adjacency="laplacian").fit(
            _turning(3.0, 0.85, even=True)
        )
    assert float(model.operator.L_self[0, 1]) == pytest.approx(3.0, abs=1e-4)
    # Uneven times help only if some of them are short enough.
    runs = _turning(60.0, 0.85, even=False)
    model = GraphRateBaseline(adjacency="laplacian")
    with pytest.warns(UserWarning) as caught:
        model.fit(runs)
    texts = " ".join(str(warning.message) for warning in caught)
    assert "do not use them" in texts or "No standard errors" in texts


def test_short_intervals_find_a_mode_that_typical_ones_miss() -> None:
    """A few short intervals among long ones tell the true speed."""
    model = GraphRateBaseline(adjacency="laplacian", correct_noise=False)
    with pytest.warns(UserWarning, match="snapshots per cycle"):
        model.fit(_turning(9.0, 0.85, even=False))
    assert float(model.operator.L_self[0, 1]) == pytest.approx(9.0, abs=1e-3)


@pytest.mark.parametrize("correct_noise", [True, False])
@pytest.mark.parametrize("pause", [1.5, 3.0, 30.0])
def test_a_pause_in_the_recording_does_no_harm(
    pause: float, correct_noise: bool
) -> None:
    """An oscillation turns many times in a pause, and wrong rates could fit that."""
    own = torch.tensor([[0.0, 1.0], [-9.0, -0.2]], dtype=torch.float64)
    runs = []
    for seed in range(6):
        generator = torch.Generator().manual_seed(seed)
        lengths = 0.05 + 0.1 * torch.rand(39, dtype=torch.float64, generator=generator)
        lengths[19] = pause
        times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
        start = torch.randn(6, 2, dtype=torch.float64, generator=generator)
        rows = [start @ torch.linalg.matrix_exp(t * own).T for t in times]
        runs.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack(rows),
                EDGES_OF_A_PAIR,
                timestamps=times,
                dtype=torch.float64,
            )
        )
    model = GraphRateBaseline(filter_degree=0, correct_noise=correct_noise).fit(runs)
    _assert_rates(model, 1e-4, own)


def _heat(
    seed: int,
    *,
    pause: float | None = None,
    inputs: bool = False,
    noise: float = 0.02,
) -> GraphSnapshotSequence:
    """Record heat on a ring with random loads and smooth inputs at every node."""
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape: int) -> Tensor:
        return torch.randn(*shape, dtype=torch.float64, generator=generator)

    lengths = 0.1 + 0.4 * torch.rand(39, dtype=torch.float64, generator=generator)
    if pause is not None:
        lengths[20] = pause
    node = torch.arange(12)
    edges = torch.stack([node, (node + 1) % 12])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    network = _network("laplacian", edges, 12, HEAT_SELF, HEAT_NBR)
    values, modes = torch.linalg.eigh(network)
    state, push = draw(12), draw(12)
    rows, controls = [], []
    for step in range(40):
        rows.append(state + noise * draw(12))
        push = 0.9 * push + 0.19**0.5 * draw(12)
        controls.append(push)
        if step == 39:
            break
        parts = max(1, min(40, int(lengths[step] / 0.1)))
        part = float(lengths[step]) / parts
        for _ in range(parts):
            decay = torch.exp(part * values)
            force = modes.T @ (0.3 * push * float(inputs))
            state = modes @ (decay * (modes.T @ state) + (decay - 1) / values * force)
            state = state + 0.1 * part**0.5 * draw(12)
    times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
    return GraphSnapshotSequence.from_arrays(
        torch.stack(rows)[..., None],
        edges,
        dtype=torch.float64,
        timestamps=times,
        control_inputs=torch.stack(controls)[..., None] if inputs else None,
    )


@pytest.mark.parametrize("pause", [30.0, 300.0])
def test_a_pause_does_no_harm_without_oscillation(pause: float) -> None:
    """Heat has settled long before the pause ends, which tells nothing about rates."""
    model = GraphRateBaseline(adjacency="laplacian")
    model.fit([_heat(seed, pause=pause) for seed in range(6)])
    assert model.coefficients()["x0"]["L(x0)"] == pytest.approx(-0.4, abs=0.05)
    assert "72 further rows left out" in model.summary()
    assert model._training.rows == 6 * 12 * (39 - 2 - 1)


def test_inputs_from_outside_are_no_feedback() -> None:
    """Smooth inputs that move the state get an effect with an interval."""
    model = GraphRateBaseline(adjacency="laplacian")
    model.fit([_heat(seed, inputs=True) for seed in range(8)])
    effect = model.coefficients()["x0"]["u0"]
    error = model.standard_errors()["x0"]["u0"]
    assert abs(effect - 0.3) < 4 * error < 0.1


def test_a_periodic_input_at_uneven_times_is_no_feedback() -> None:
    """Noisy readings help to predict it, which must not look like a reaction."""
    ring = torch.arange(12)
    edges = torch.stack([ring, (ring + 1) % 12])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    network = _network("laplacian", edges, 12, L_SELF, L_NBR)
    effect = torch.zeros(24, 12, dtype=torch.float64)
    effect[2 * ring + 1, ring] = 1.0
    together = torch.zeros(36, 36, dtype=torch.float64)
    together[:24] = torch.cat([network, effect], dim=1)
    refused = 0
    for trial in range(8):
        runs = []
        for seed in range(8):
            generator = torch.Generator().manual_seed(100 * trial + seed)

            def draw(*shape: int, source: torch.Generator = generator) -> Tensor:
                return torch.randn(*shape, dtype=torch.float64, generator=source)

            lengths = 0.12 + 0.36 * torch.rand(39, generator=generator).double()
            times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
            controls = torch.sin(0.8 * times)[:, None] * draw(12)
            state, rows = 0.6 * draw(24), []
            for step in range(40):
                rows.append(state.reshape(12, 2) + 0.02 * draw(12, 2))
                if step < 39:
                    full = torch.cat([state, controls[step]])
                    state = (torch.matrix_exp(together * lengths[step]) @ full)[:24]
                    push = 0.05 * lengths[step].sqrt() * draw(12)
                    state = state + effect @ push
            runs.append(
                GraphSnapshotSequence.from_arrays(
                    torch.stack(rows),
                    edges,
                    dtype=torch.float64,
                    timestamps=times,
                    control_inputs=controls[..., None],
                )
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GraphRateBaseline(adjacency="laplacian").fit(runs)
        refused += model._training.problem is not None
    assert refused == 0


@pytest.mark.parametrize("noise", [1e-4, 0.02])
def test_errors_with_many_coefficients(noise: float) -> None:
    """The faster way for many coefficients gives the same errors."""
    import koopman_graph.identification._rates as rates

    runs = [_record(seed, noise=noise, longest=0.6) for seed in range(6)]
    results = []
    for direct in (rates._DIRECT, 0):
        with pytest.MonkeyPatch.context() as patch:
            # With 0, no number of groups is enough for the direct way.
            patch.setattr(rates, "_DIRECT", direct)
            model = GraphRateBaseline(adjacency="laplacian").fit(runs)
        results.append(torch.tensor(list(model.standard_errors()["x1"].values())))
    torch.testing.assert_close(results[1], results[0], rtol=0.02, atol=1e-6)


@pytest.mark.parametrize("correct", [True, False])
@pytest.mark.parametrize("burst", [5, 10])
@pytest.mark.parametrize("loud", [0.1, 0.2])
def test_bursts_of_readings_do_not_hide_slow_rates(
    correct: bool, burst: int, loud: float
) -> None:
    """Within a burst there is only noise. The pauses between them tell the rates."""
    ring = torch.arange(10)
    edges = torch.stack([ring, (ring + 1) % 10])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    own = torch.tensor([[-0.005]], dtype=torch.float64)
    network = _network("laplacian", edges, 10, own, 2 * own)
    # Sensors wake up every ten minutes and take readings one second apart.
    lengths = torch.tensor(([1 / 60] * (burst - 1) + [10.0]) * 20)[:-1].double()
    times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
    values, modes = torch.linalg.eigh(network)
    runs = []
    for seed in range(30, 36):
        generator = torch.Generator().manual_seed(seed)
        start = torch.randn(10, dtype=torch.float64, generator=generator)
        heat = torch.exp(times[:, None] * values) * (modes.T @ start) @ modes.T
        noise = torch.randn(heat.shape, dtype=torch.float64, generator=generator)
        runs.append(
            GraphSnapshotSequence.from_arrays(
                (heat + loud * noise)[..., None],
                edges,
                dtype=torch.float64,
                timestamps=times,
            )
        )
    model = GraphRateBaseline(adjacency="laplacian", correct_noise=correct)
    model.fit(runs)
    found = model.coefficients()["x0"]
    # Without the correction, noise makes the decay look too fast.
    allowed = 0.004 if correct or loud < 0.2 else 0.015
    assert found["L(x0)"] == pytest.approx(-0.01, abs=allowed)
    assert found["x0"] == pytest.approx(-0.005, abs=0.006 + allowed)


@pytest.mark.parametrize("correct", [True, False])
@pytest.mark.parametrize(("speed", "many"), [(4.5, 5), (7.4, 5), (7.4, 8), (8.2, 3)])
def test_an_alias_in_noisy_data_is_not_silent(
    speed: float, many: int, correct: bool
) -> None:
    """Noise blurs what the short intervals say, but they still contradict it."""
    own = torch.tensor([[-0.1, speed], [-speed, -0.1]], dtype=torch.float64)
    none = torch.zeros(2, 2, dtype=torch.float64)
    ring = torch.arange(8)
    edges = torch.stack([ring, (ring + 1) % 8])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    network = _network("laplacian", edges, 8, own, none)
    silent = 0
    for trial in range(6):
        runs = []
        for seed in range(6):
            generator = torch.Generator().manual_seed(100 * trial + seed)
            lengths = torch.tensor(([1.0] * many + [0.1]) * (54 // (many + 1)))
            wobble = torch.rand(len(lengths), generator=generator)
            lengths = (lengths * (0.97 + 0.06 * wobble)).double()
            times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
            start = torch.randn(16, dtype=torch.float64, generator=generator)
            rows = torch.stack([torch.matrix_exp(network * t) @ start for t in times])
            noise = torch.randn(rows.shape, dtype=torch.float64, generator=generator)
            runs.append(
                GraphSnapshotSequence.from_arrays(
                    (rows + 0.1 * noise).reshape(-1, 8, 2),
                    edges,
                    dtype=torch.float64,
                    timestamps=times,
                )
            )
        model = GraphRateBaseline(
            adjacency="laplacian", dictionary="linear", correct_noise=correct
        )
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            model.fit(runs)
        found = float(torch.linalg.eigvals(model.operator.L_self).imag.abs().max())
        told = [str(entry.message) for entry in seen]
        if abs(found - speed) > 0.05 * speed and not told:
            silent += 1
        if any("speak for other rates" in message for message in told):
            assert not any("No standard errors" in message for message in told)
            assert "problem: the shortest intervals speak" in model.summary()
            reason = "speak for other rates" if correct else "correct_noise=True"
            with pytest.raises(ValueError, match=reason):
                model.mode_intervals(runs[0][0])
    assert silent == 0


def _heat_with_forces(
    seed: int, lengths: Tensor, *, own: float, link: float, noise: float, force: float
) -> GraphSnapshotSequence:
    """Sample heat on a ring of 12 nodes exactly, driven by white noise."""
    generator = torch.Generator().manual_seed(seed)
    ring = torch.arange(12)
    edges = torch.stack([ring, (ring + 1) % 12])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    rate = torch.tensor([[own]], dtype=torch.float64)
    values, modes = torch.linalg.eigh(
        _network("laplacian", edges, 12, rate, torch.full_like(rate, link))
    )

    def draw() -> Tensor:
        return torch.randn(12, dtype=torch.float64, generator=generator)

    spread = force / (-2 * values).sqrt()
    state, rows = spread * draw(), []
    for length in [*lengths.tolist(), 0.0]:
        rows.append(modes @ state + noise * draw())
        decay = torch.exp(length * values)
        state = decay * state + spread * (1 - decay.square()).sqrt() * draw()
    times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
    return GraphSnapshotSequence.from_arrays(
        torch.stack(rows)[..., None], edges, dtype=torch.float64, timestamps=times
    )


def test_dense_noisy_sessions_with_long_pauses() -> None:
    """A model without any change must not win because it explains the pauses."""
    session = torch.full((32,), 0.1, dtype=torch.float64)
    night = torch.tensor([20000.0], dtype=torch.float64)
    lengths = torch.cat([session, night, session, night, session])
    missed = 0
    for trial in range(8):
        runs = [
            _heat_with_forces(
                100 * trial + seed, lengths, own=-0.1, link=-0.4, noise=0.6, force=1.0
            )
            for seed in range(6)
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GraphRateBaseline(adjacency="laplacian").fit(runs)
        found = model.coefficients()["x0"]["L(x0)"]
        error = model.standard_errors()["x0"]["L(x0)"]
        missed += abs(found + 0.4) > 3 * error
        assert found < -0.05
    assert missed <= 1


def test_pauses_of_a_network_that_nearly_conserves_its_total() -> None:
    """A mode that grows a little too fast explodes over a pause it was not fitted to.

    That must not speak for a solution without any change.
    """
    session = torch.full((9,), 0.1, dtype=torch.float64)
    pause = torch.tensor([1000.0], dtype=torch.float64)
    lengths = torch.cat(
        [*[part for _ in range(9) for part in (session, pause)], session]
    )
    for trial in range(30, 42):
        runs = [
            _heat_with_forces(
                100 * trial + seed, lengths, own=-0.001, link=-0.4, noise=0.6, force=0.5
            )
            for seed in range(4)
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GraphRateBaseline(adjacency="laplacian").fit(runs)
        found = model.coefficients()["x0"]["L(x0)"]
        error = model.standard_errors()["x0"]["L(x0)"]
        assert abs(found + 0.4) < 6 * error


@pytest.mark.parametrize("correct", [True, False])
def test_changing_graphs_with_recordings_of_different_sampling(correct: bool) -> None:
    """A start from the short intervals leaves some recordings without any."""
    runs = []
    for seed in range(6):
        generator = torch.Generator().manual_seed(seed)
        lengths = (0.1 if seed % 2 else 0.5) * (
            0.8 + 0.4 * torch.rand(19, generator=generator).double()
        )
        graphs = [_graph(8, 10 + step % 4) for step in range(20)]
        state = torch.randn(16, dtype=torch.float64, generator=generator)
        rows = [state]
        for step, length in enumerate(lengths.tolist()):
            network = _network("laplacian", graphs[step + 1], 8, L_SELF, L_NBR)
            state = torch.matrix_exp(length * network) @ state
            rows.append(state)
        noise = torch.randn(20, 16, dtype=torch.float64, generator=generator)
        runs.append(
            GraphSnapshotSequence.from_dynamic_arrays(
                (torch.stack(rows) + 0.01 * noise).reshape(20, 8, 2),
                graphs,
                timestamps=torch.cat([torch.zeros(1), lengths.cumsum(0)]).double(),
                dtype=torch.float64,
            )
        )
    model = GraphRateBaseline(adjacency="laplacian", correct_noise=correct).fit(runs)
    _assert_rates(model, 0.15, L_SELF, L_NBR)


def test_a_noisy_channel_is_no_reason_to_distrust_the_rates() -> None:
    """A forecast from one noisy speed is poor, but the rates are right."""
    scale = torch.tensor([0.02, 1.0], dtype=torch.float64)
    runs = []
    for seed in range(8):
        run = _record(seed, steps=100)
        generator = torch.Generator().manual_seed(seed)
        values = torch.stack([snapshot.x for snapshot in run])
        noise = torch.randn(values.shape, dtype=torch.float64, generator=generator)
        spread = values.std(dim=(0, 1))
        runs.append(
            GraphSnapshotSequence.from_arrays(
                values + 1.6 * spread * scale * noise,
                run.edge_index,
                timestamps=run.timestamps,
                dtype=torch.float64,
            )
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = GraphRateBaseline(adjacency="laplacian").fit(runs)
    found, error = model.coefficients()["x0"], model.standard_errors()["x0"]
    assert abs(found["x1"] - 1.0) < 4 * error["x1"]


def test_slow_modes_of_a_stiff_network_are_exact() -> None:
    """A hub sets the fastest mode. The others still move when that has settled."""
    leaves = torch.arange(1, 121)
    edges = torch.stack([torch.zeros_like(leaves), leaves])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    own = torch.tensor([[-0.05]], dtype=torch.float64)
    network = _network("laplacian", edges, 121, own, 2 * own)
    values, modes = torch.linalg.eigh(network)
    runs = []
    for seed in range(3):
        generator = torch.Generator().manual_seed(seed)
        start = modes.T @ torch.randn(121, dtype=torch.float64, generator=generator)
        lengths = 0.5 + 5.5 * torch.rand(12, dtype=torch.float64, generator=generator)
        times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
        heat = (torch.exp(times[:, None] * values) * start) @ modes.T
        runs.append(
            GraphSnapshotSequence.from_arrays(
                heat[..., None], edges, timestamps=times, dtype=torch.float64
            )
        )
    model = GraphRateBaseline(
        adjacency="laplacian", dictionary="linear", correct_noise=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(runs)
    _assert_rates(model, 1e-5, own, 2 * own)


@pytest.mark.parametrize("burst", [1, 5, 10])
def test_bursts_do_not_look_like_resting_values(burst: int) -> None:
    """Intervals of different length have errors of different size."""
    lengths = torch.tensor(([1 / 60] * (burst - 1) + [10.0]) * 20).double()
    for trial in range(4):
        runs = [
            _heat_with_forces(
                100 * trial + seed,
                lengths,
                own=-0.005,
                link=-0.01,
                noise=0.02,
                force=0.05,
            )
            for seed in range(6)
        ]
        model = GraphRateBaseline(adjacency="laplacian").fit(runs)
        assert model._training.problem is None


def test_a_pause_costs_little_time() -> None:
    """Every interval is solved with as many substeps as its own length needs."""
    lengths = torch.full((59,), 0.2, dtype=torch.float64)
    counts = []
    rate = NetworkFlow.rate
    for pause in (0.2, 1000.0):
        lengths[30] = pause
        runs = [
            _heat_with_forces(seed, lengths, own=-0.1, link=-0.4, noise=0.02, force=0.1)
            for seed in range(3)
        ]
        work = [0]

        def counted(
            flow: NetworkFlow, states: Tensor, work: list[int] = work
        ) -> Tensor:
            work[0] += states.numel()
            return rate(flow, states)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(NetworkFlow, "rate", counted)
            GraphRateBaseline(adjacency="laplacian").fit(runs)
        counts.append(work[0])
    # The fit starts twice instead of once.
    assert counts[1] < 5 * counts[0]


@pytest.mark.parametrize("speed", [4.5, 6.0, 7.4, 8.2])
@pytest.mark.parametrize("few", [3, 14])
def test_a_few_short_intervals_rule_out_an_alias(speed: float, few: int) -> None:
    """Rates that fit the many long intervals only are wrong."""
    own = torch.tensor([[-0.1, speed], [-speed, -0.1]], dtype=torch.float64)
    none = torch.zeros(2, 2, dtype=torch.float64)
    ring = torch.arange(6)
    edges = torch.stack([ring, (ring + 1) % 6])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    network = _network("laplacian", edges, 6, own, none)
    lengths = torch.tensor(([1.0] * few + [0.1]) * (42 // few), dtype=torch.float64)
    times = torch.cat([torch.zeros(1), lengths.cumsum(0)]).double()
    runs = []
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        start = torch.randn(12, dtype=torch.float64, generator=generator)
        rows = torch.stack([torch.matrix_exp(network * time) @ start for time in times])
        noise = torch.randn(rows.shape, dtype=torch.float64, generator=generator)
        runs.append(
            GraphSnapshotSequence.from_arrays(
                (rows + 0.01 * noise).reshape(-1, 6, 2),
                edges,
                dtype=torch.float64,
                timestamps=times,
            )
        )
    model = GraphRateBaseline(adjacency="laplacian", dictionary="linear").fit(runs)
    assert model.operator.L_self[1, 0] == pytest.approx(-speed, rel=0.02)
    if speed > 5 or few > 3:
        return
    # If the search had missed it, the short intervals would show that it is an alias.
    turned = 2 * math.pi - speed
    alias = torch.tensor([[-0.1, -turned, 0, 0], [turned, -0.1, 0, 0]]).double()
    recordings = [
        model._recording(run, model._regression(run, model._reader(2), 0)[0])
        for run in runs
    ]
    assert model._contradicts(recordings, model._reader(2), alias)
    assert not model._contradicts(
        recordings, model._reader(2), torch.cat([own, none], dim=1)
    )


def test_changing_graphs_are_solved_together() -> None:
    """All intervals in one network give what each gives with its own graph."""
    generator = torch.Generator().manual_seed(3)
    values = torch.randn(6, 5, 2, dtype=torch.float64, generator=generator)
    graphs = [
        torch.randint(0, 5, (2, 4 + step), generator=generator) for step in range(6)
    ]
    weights = [torch.rand(graph.shape[1], generator=generator) for graph in graphs]
    inputs = torch.randn(6, 5, 1, dtype=torch.float64, generator=generator)
    times = torch.tensor([0.0, 0.3, 0.5, 1.4, 1.5, 2.0], dtype=torch.float64)
    run = GraphSnapshotSequence.from_dynamic_arrays(
        values,
        graphs,
        edge_weights=weights,
        control_inputs=inputs,
        timestamps=times,
        dtype=torch.float64,
    )
    model = GraphRateBaseline(adjacency="laplacian", dictionary="linear")
    model.in_channels = 2
    reader = model._reader(2, 1)
    recording = model._recording(run, model._regression(run, reader, 1)[0])
    factors = torch.cat([L_SELF, L_NBR, torch.tensor([[0.0], [0.5]])], dim=1).double()
    ends, means = recording.solve(reader, factors)
    for kept in (recording, recording.up_to(0.4)):
        ends, means = kept.solve(reader, factors)
        for place, step in enumerate(kept.steps.tolist()):
            flow = NetworkFlow(reader, factors, graphs[step + 1], weights[step + 1], 5)
            end, mean = flow.advance(
                values[step][None],
                times[step + 1 : step + 2] - times[step],
                inputs[step][None],
            )
            torch.testing.assert_close(ends[place], end[0])
            torch.testing.assert_close(means[place], mean[0])
    assert kept.steps.tolist() == [0, 1, 3]


def test_growth_does_not_take_longer_after_a_pause() -> None:
    """A pause that the fit leaves out is not part of the horizon."""
    runs = [_record(seed, noise=0.02) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian", dictionary="linear").fit(runs)
    plain = model._training.steps
    paused = []
    for run in runs:
        times = run.timestamps.clone()
        times[20:] += 2000.0
        values = torch.stack([snapshot.x for snapshot in run])
        values[20:] = values[20:] * 0.5
        paused.append(
            GraphSnapshotSequence.from_arrays(
                values, run.edge_index, dtype=torch.float64, timestamps=times
            )
        )
    model.fit(paused)
    assert model._training.steps <= plain
    report = model.growth(runs[0][0], steps=2000)
    space = model.state_space(runs[0][0])
    assert report.spectral_radius == pytest.approx(
        float(torch.linalg.eigvals(space.A).abs().max()), rel=1e-6
    )
    # The operator of one step is that of the forecasts.
    state = torch.randn(12, 2, dtype=torch.float64)
    graph = runs[0][0]
    torch.testing.assert_close(
        model._step_operator()(state, graph.edge_index, None),
        model._advance(state, graph, None, model.time_step),
    )


def test_forecasts_at_large_and_close_times() -> None:
    """Times keep double precision."""
    model = GraphRateBaseline(adjacency="laplacian").fit(
        [_record(seed) for seed in range(6)]
    )
    start = _record(9)[0]
    exact = model.predict_at(start, step_deltas=[0.7])[0].x
    whole = torch.matrix_exp(
        0.7 * _network("laplacian", start.edge_index, 12, L_SELF, L_NBR)
    )
    expected = (whole @ start.x.reshape(-1)).reshape(12, 2)
    torch.testing.assert_close(exact, expected, atol=1e-6, rtol=0)
    assert resolve_time_increments(query_times=None, step_deltas=[0.7]) == [0.7]
    late = model.predict_at(start, query_times=[86400000.0, 86400001.0])
    assert len(late) == 2


def test_messages_name_the_class_and_its_arguments() -> None:
    """They must not suggest what rates of change do not have."""
    with pytest.raises(ValueError, match="GraphRateBaseline with correct_noise=True"):
        GraphRateBaseline(adjacency="laplacian").fit(_record(0, steps=3))
    with pytest.raises(ValueError, match="GraphRateBaseline needs at least 2"):
        GraphRateBaseline(adjacency="laplacian", correct_noise=False).fit(
            _record(0, steps=1)
        )
    with pytest.warns(FutureWarning, match="GraphRateBaseline was created") as seen:
        GraphRateBaseline().fit([_record(seed) for seed in range(6)])
    assert not any("select_graph_dmd" in str(entry.message) for entry in seen)


def test_modes_that_are_gone_after_one_interval_are_reported() -> None:
    """Little is left to measure, and a fast oscillation would look the same."""
    own = torch.tensor([[-0.2, 0.0], [0.0, -6.0]], dtype=torch.float64)
    none = torch.zeros(2, 2, dtype=torch.float64)
    runs = [_record(seed, rates=(own, none), longest=0.8) for seed in range(6)]
    model = GraphRateBaseline(filter_degree=0)
    with pytest.warns(UserWarning, match="shrinks by a factor of"):
        model.fit(runs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit([_record(seed, rates=(own, none), longest=0.3) for seed in range(6)])
        # An oscillation that hardly decays is not gone, however fast it turns.
        turning = torch.tensor([[-0.05, 6.0], [-6.0, -0.05]], dtype=torch.float64)
        fast = [_record(seed, rates=(turning, none), longest=0.55) for seed in range(6)]
        model.fit(fast)


def test_plots_of_uneven_recordings_warn() -> None:
    """Equal steps against readings at uneven times are no fair comparison."""
    pytest.importorskip("matplotlib")
    from koopman_graph.analysis import plot_forecast

    run = _record(0)
    model = GraphRateBaseline(adjacency="laplacian").fit(
        [_record(seed) for seed in range(6)]
    )
    with pytest.warns(UserWarning, match="plot_forecast ignores timestamps"):
        plot_forecast(model, run, steps=5)


def test_data_at_a_high_level_cost_no_more() -> None:
    """Pressure in pascals gives the rates of the deviations, in the same time."""
    runs = [_record(seed, offset=101325.0) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian").fit(runs)
    _assert_rates(model, 1e-3, L_SELF, L_NBR)
    flow = model._flow(runs[0][0])
    assert flow.size < 50.0
    late = model.predict_at(runs[0][0], query_times=[1.0, 1e5])[1].x
    space = model.state_space(runs[0][0], time_step=1e5)
    exact = space.A @ runs[0][0].x.reshape(-1) + space.offset
    torch.testing.assert_close(late.reshape(-1), exact, rtol=1e-6, atol=1e-3)


def test_a_failed_fit_keeps_the_earlier_one() -> None:
    """Mixing recordings with and without times is an error, not a new model."""
    runs = [_record(seed) for seed in range(5)]
    mixed = [runs[0], GraphSnapshotSequence(list(_record(1)))]
    model = GraphRateBaseline(adjacency="laplacian")
    with pytest.raises(ValueError, match="need timestamps or none"):
        model.fit(mixed)
    with pytest.raises(RuntimeError, match="must be fitted"):
        model.spectrum(runs[0][0])
    model.fit(runs)
    before = model._stacked_factors()
    with pytest.raises(ValueError, match="need timestamps or none"):
        model.fit(mixed)
    assert torch.equal(model._stacked_factors(), before)


def test_warnings_point_to_the_line_that_calls_fit() -> None:
    """The user sees the own code in the warning and not the library's."""
    one_way = torch.tensor([[0, 1, 2], [1, 2, 3]])
    cases = [
        (GraphRateBaseline(adjacency="laplacian"), _turning(3.0, 0.85, even=True)),
        (
            GraphRateBaseline(adjacency="symmetric"),
            [_record(s, edges=one_way, num_nodes=4) for s in range(5)],
        ),
        (GraphRateBaseline(adjacency="laplacian"), _turning(60.0, 0.85, even=False)),
        (GraphRateBaseline(adjacency="laplacian"), [_record(0, steps=12)]),
    ]
    for model, runs in cases:
        with pytest.warns(Warning) as caught:
            model.fit(runs)
        assert {item.filename for item in caught} == {__file__}


def test_uneven_times_show_a_mode_that_even_times_hide() -> None:
    """Evenly spaced data cannot tell a fast oscillation from its alias."""
    alias = GraphRateBaseline(adjacency="laplacian", correct_noise=False)
    alias.fit(_turning(9.0, 0.85, even=True))
    assert alias._training.residual[0] < 1e-3
    assert abs(float(alias.operator.L_self[0, 1])) < 2.0


def test_flow_matches_the_matrix_exponential() -> None:
    """End and average of the solution, with inputs and for several lengths at once."""
    edges = _graph(6, 0)
    factors = torch.cat([L_SELF, L_NBR, B.T], dim=1)
    reader = GraphKoopmanOperator(2, adjacency="laplacian", control_dim=2).double()
    flow = NetworkFlow(reader, factors, edges, None, 6)
    torch.manual_seed(0)
    states = torch.randn(3, 6, 2, dtype=torch.float64)
    inputs = torch.randn(3, 6, 2, dtype=torch.float64)
    lengths = torch.tensor([0.01, 1.0, 4.0], dtype=torch.float64)
    ends, means = flow.advance(states, lengths, inputs)
    network = _network("laplacian", edges, 6, L_SELF, L_NBR)
    eye = torch.eye(12, dtype=torch.float64)
    for index, length in enumerate(lengths.tolist()):
        joint = torch.zeros(37, 37, dtype=torch.float64)
        joint[:12, :12] = network
        joint[:12, 36] = (inputs[index] @ B).reshape(-1)
        joint[12:24, :12] = eye
        moved = torch.linalg.matrix_exp(length * joint)
        start = torch.cat(
            [
                states[index].reshape(-1),
                torch.zeros(24).double(),
                torch.ones(1).double(),
            ]
        )
        exact = moved @ start
        torch.testing.assert_close(ends[index].reshape(-1), exact[:12])
        torch.testing.assert_close(means[index].reshape(-1), exact[12:24] / length)


def test_laplacian_coupling_of_the_continuous_operator() -> None:
    """The operator behind the rates assembles, steps, and decomposes correctly."""
    operator = ContinuousGraphKoopmanOperator(2, adjacency="laplacian").double()
    operator.set_dense_matrices(L_SELF, L_NBR)
    edges = _graph(7, 2)
    network = _network("laplacian", edges, 7, L_SELF, L_NBR)
    torch.testing.assert_close(operator.effective_generator(edges, 7), network)
    state = torch.randn(7, 2, dtype=torch.float64)
    expected = (torch.linalg.matrix_exp(0.3 * network) @ state.reshape(-1)).reshape(
        7, 2
    )
    torch.testing.assert_close(operator(state, 0.3, edges), expected)
    found = operator.spectrum(edges, 7).eigenvalues
    exact = torch.linalg.eigvals(network)
    assert float((found[:, None] - exact).abs().min(dim=1).values.max()) < 1e-10
    with pytest.raises(ValueError, match="distributed"):
        ContinuousGraphKoopmanOperator(2, adjacency="laplacian", sparsity="distributed")
    with pytest.raises(ValueError, match="stable"):
        ContinuousGraphKoopmanOperator(
            2, adjacency="laplacian", parameterization="stable"
        )


def test_growth_is_checked_in_units_of_the_time_step() -> None:
    """The factor per step is the exponential of the fastest rate."""
    runs = [_record(seed) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian", time_step=0.25).fit(runs)
    graph = Data(edge_index=_graph(9, 1), num_nodes=9)
    fastest = model.spectrum(graph).growth_rates.max()
    report = model.growth(graph, steps=40)
    assert report.spectral_radius == pytest.approx(math.exp(0.25 * float(fastest)))
    network = _network("laplacian", graph.edge_index, 9, L_SELF, L_NBR)
    scale = model._sizes["variation"][:2].repeat(9)
    largest = max(
        float(
            torch.linalg.matrix_norm(
                torch.linalg.matrix_exp(0.25 * step * network) * scale / scale[:, None],
                2,
            )
        )
        for step in range(1, 41)
    )
    assert report.amplification == pytest.approx(largest, rel=0.05)


def test_growth_on_a_new_graph_is_warned_about() -> None:
    """Links that pump energy in are harmless on small graphs and not on a hub."""
    pump = torch.tensor([[0.0, 0.0], [0.0, 0.06]], dtype=torch.float64)
    runs = [_record(seed, rates=(L_SELF, pump), num_nodes=6) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian").fit(runs)
    leaves = torch.arange(1, 60)
    hub = torch.stack([torch.zeros(59, dtype=torch.long), leaves])
    star = Data(
        x=torch.zeros(60, 2).double(), edge_index=torch.cat([hub, hub.flip(0)], 1)
    )
    with pytest.warns(GraphGrowthWarning):
        model.predict(star, 30)
    with pytest.warns(GraphGrowthWarning):
        model.predict_at(star, query_times=[8.0])


def test_the_model_works_with_the_other_tools(tmp_path) -> None:
    """Scores, residuals, modes, intervals of forecasts, files, pickles, and tables."""
    runs = [_record(seed, even=True, longest=0.2, noise=0.005) for seed in range(12)]
    model = GraphRateBaseline(adjacency="laplacian").fit(runs[:6])
    score = evaluate_forecast(model, runs[7], horizons=(1, 5))
    assert score.horizons[1].rmse < 0.1 * score.horizons[1].hold_last_rmse
    residuals = spectral_residuals(model, runs[8], tolerance=0.2)
    assert float(residuals.residuals.min()) < 0.05
    shapes = decode_mode_shapes(model, runs[8][0])
    assert shapes is not None
    bands = ConformalKoopmanUQ(model).calibrate(runs[2:12], steps=3, alpha=0.2)
    assert bands is not None
    path = tmp_path / "rates.safetensors"
    model.save(path)
    loaded = GraphRateBaseline.load(path)
    for other in (loaded, pickle.loads(pickle.dumps(model))):
        assert other.time_step == model.time_step
        torch.testing.assert_close(
            other.predict(runs[0][0], 3)[2].x, model.predict(runs[0][0], 3)[2].x
        )
        torch.testing.assert_close(
            other.mode_intervals(runs[0][0]).growth_rate_errors,
            model.mode_intervals(runs[0][0]).growth_rate_errors,
        )
    # A step that came from the data follows new data, also after loading.
    slower = [_record(seed, even=True, longest=0.3) for seed in range(5)]
    assert loaded.fit(slower).time_step == pytest.approx(0.3)
    with pytest.raises(ValueError, match="does not contain a GraphDMDBaseline"):
        GraphDMDBaseline.load(path)
    text = model.summary(["angle", "speed"])
    assert text.startswith("GraphRateBaseline(")
    assert "Rate of change of each channel:" in text
    assert "d(angle)/dt = " in text
    table = model.regression_table(runs[:6])
    design = torch.stack(
        [torch.from_numpy(table[name]) for name in ("x0", "x1", "L(x0)", "L(x1)")], 1
    )
    rate = torch.from_numpy(table["rate of x1"])
    solved = torch.linalg.lstsq(design, rate[:, None]).solution[:, 0]
    assert float(solved[2]) == pytest.approx(-1.2, abs=0.05)


def test_unsuitable_settings_and_data_are_refused() -> None:
    """Messages say what to change."""
    for options, message in (
        ({"filter_degree": 2}, "0 or 1"),
        ({"time_step": 0.0}, "time_step"),
        ({"dictionary": "cubic"}, "unknown dictionary"),
    ):
        with pytest.raises(ValueError, match=message):
            GraphRateBaseline(**options)
    run = _record(0)
    plain = GraphSnapshotSequence(list(_record(1)))
    with pytest.raises(ValueError, match="need timestamps or none"):
        GraphRateBaseline(adjacency="laplacian").fit([run, plain])
    with pytest.raises(ValueError, match="needs at least 4 snapshots"):
        GraphRateBaseline().fit(run.slice(0, 3))
    model = GraphRateBaseline(adjacency="laplacian")
    with pytest.raises(RuntimeError, match="GraphRateBaseline must be fitted"):
        model.predict(run[0], 1)
    model.fit([_record(seed) for seed in range(5)])
    with pytest.raises(ValueError, match="exactly one"):
        model.predict_at(run[0])
    with pytest.raises(ValueError, match="increasing"):
        model.predict_at(run[0], query_times=[1.0, 0.5])
    with pytest.raises(ValueError, match="time_step must be positive"):
        model.state_space(run[0], time_step=0.0)


def test_without_the_graph() -> None:
    """``filter_degree=0`` fits every node on its own."""
    none = torch.zeros(2, 2, dtype=torch.float64)
    runs = [_record(seed, rates=(L_SELF, none)) for seed in range(6)]
    model = GraphRateBaseline(filter_degree=0).fit(runs)
    _assert_rates(model, 1e-5, L_SELF)
    modes = model.mode_intervals(runs[0][0])
    exact = torch.linalg.eigvals(L_SELF)
    assert (
        float((modes.eigenvalues[:, None] - exact).abs().min(dim=1).values.max()) < 1e-6
    )


@pytest.mark.parametrize("kind", [GraphDMDBaseline, GraphRateBaseline])
def test_using_a_model_leaves_the_random_numbers_alone(kind: type, tmp_path) -> None:
    """Seeded code after a fit gives what it gave in earlier versions."""
    runs = [_record(seed, even=True, noise=0.01) for seed in range(6)]
    torch.manual_seed(3)
    GraphKoopmanOperator(3, adjacency="laplacian")
    expected = torch.rand(1)
    torch.manual_seed(3)
    # A fit has always created one operator.
    model = kind(adjacency="laplacian", correct_noise=True).fit(runs)
    model.predict(runs[0][0], 2)
    model.mode_intervals(runs[0][0])
    model.regression_table(runs[0])
    model.growth(runs[0][0], steps=3)
    model.save(tmp_path / "model.safetensors")
    kind.load(tmp_path / "model.safetensors")
    assert float(torch.rand(1)) == float(expected)
