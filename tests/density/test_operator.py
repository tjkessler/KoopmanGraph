"""Rates, forecasts, and questions about the future against dense linear algebra."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from koopman_graph.density import (
    DensityAxis,
    DensityGrid,
    DensityModel,
    Diffusion,
    Drift,
    Switch,
    misplaced_share,
)
from koopman_graph.density._propagation import (
    Mesh,
    Propagator,
    Rates,
    _poisson_weights,
)
from koopman_graph.density.terms import (
    Moves,
    Step,
    _transport_blur,
    bernoulli,
    share_of_stage,
)

DOUBLE = torch.float64


def _wall(s) -> torch.Tensor:
    return (s["x"] > 0.4) & (s["x"] < 0.6) & (s["y"] > 1)


@pytest.fixture(scope="module")
def grid() -> DensityGrid:
    """Two distances, a direction, and a category, with a wall that has a gap."""
    return DensityGrid(
        [
            DensityAxis("x", 5),
            DensityAxis("y", 4, 0, 2),
            DensityAxis.angle("heading", 3),
            DensityAxis.categories("kind", ["u", "v"]),
        ],
        blocked=_wall,
    )


@pytest.fixture(scope="module")
def model() -> DensityModel:
    """Diffusion and changes of category, for which forecasts are exact exponentials."""
    return DensityModel(
        [
            Diffusion("heading", "wander"),
            Diffusion("x", "mixing", lambda s: s["y"]),
            Diffusion("y", 0.03),
            Switch("kind", "u", "v", "change", lambda s: s["x"]),
            Switch("kind", "v", "u", 0.2),
        ],
        coefficients={"wander": 0.4, "mixing": 0.01, "change": 0.6},
    )


@pytest.fixture(scope="module")
def matrix(model: DensityModel, grid: DensityGrid) -> torch.Tensor:
    return model.rate_matrix(grid).to_dense()


@pytest.fixture(scope="module")
def start(grid: DensityGrid) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    density = torch.rand(grid.shape, generator=generator, dtype=DOUBLE) * grid.free
    return density / density.sum()


def test_bernoulli_function_and_derivative() -> None:
    z = torch.tensor([-1.0, -0.01001, -0.00999, 0.0, 0.00999, 0.01001, 2.0]).double()
    z.requires_grad_()
    direct = torch.where(z == 0, 1.0, z / torch.expm1(torch.where(z == 0, 1.0, z)))
    value, slope = bernoulli(z.detach())
    assert torch.allclose(value, direct.detach(), rtol=1e-13)
    (expected,) = torch.autograd.grad(direct.sum(), z)
    assert torch.allclose(slope[z != 0], expected[z != 0], rtol=1e-9)
    assert slope[3] == -0.5
    value, slope = bernoulli(torch.tensor([-1e12, -800.0, 800.0, 1e12], dtype=DOUBLE))
    assert value.tolist() == [1e12, 800.0, 0.0, 0.0]
    assert torch.allclose(slope, torch.tensor([-1.0, -1.0, 0.0, 0.0]).double())


@pytest.mark.parametrize("name", ["model", "walkers"])
def test_rate_matrix_is_a_generator(name: str, grid: DensityGrid, request) -> None:
    matrix = request.getfixturevalue(name).rate_matrix(grid).to_dense()
    assert float(matrix.sum(1).abs().max()) < 1e-13
    assert float((matrix - torch.diag(matrix.diag())).min()) >= 0
    blocked = ~grid.free.reshape(-1)
    assert float(matrix[blocked].abs().max()) == 0
    assert float(matrix[:, blocked].abs().max()) == 0


def test_rates_between_two_cells_by_hand() -> None:
    line = DensityGrid([DensityAxis("x", 2, 0, 1)])
    v, d, h = 0.3, 0.05, 0.5
    z = v * h / d
    ratio = z / (math.exp(z) - 1)
    q = DensityModel([Drift("x", v), Diffusion("x", d)]).rate_matrix(line).to_dense()
    assert float(q[1, 0]) == pytest.approx(d / h**2 * ratio, rel=1e-12)
    assert float(q[0, 1]) == pytest.approx(d / h**2 * ratio + v / h, rel=1e-12)
    upwind = DensityModel([Drift("x", -v)]).rate_matrix(line).to_dense()
    assert upwind.tolist() == [[0.0, 0.0], [v / h, -v / h]]


def test_two_cells_on_a_circle_exchange_through_both_sides() -> None:
    circle = DensityGrid([DensityAxis("x", 2, 0, 1, periodic=True)])
    q = DensityModel([Diffusion("x", 1.0)]).rate_matrix(circle).to_dense()
    assert q.tolist() == [[-8.0, 8.0], [8.0, -8.0]]
    alone = DensityGrid([DensityAxis("x", 1, periodic=True)])
    assert float(DensityModel([Diffusion("x", 1.0)]).rate_matrix(alone).to_dense()) == 0


def test_forecast_equals_the_matrix_exponential(
    model: DensityModel, grid: DensityGrid, matrix: torch.Tensor, start: torch.Tensor
) -> None:
    times = [0.0, 0.3, 1.7, 9.0]
    forecast = model.predict(start, times, grid)
    for density, time in zip(forecast, times, strict=True):
        exact = start.reshape(-1) @ torch.matrix_exp(matrix * time)
        assert torch.allclose(density.reshape(-1), exact, rtol=0, atol=1e-13)
    assert torch.allclose(forecast.flatten(1).sum(1), torch.ones(4).double())
    assert float(forecast.min()) >= 0


@pytest.fixture(scope="module")
def walkers() -> DensityModel:
    """Steady motion along two axes that depends on a third and on the place."""
    return DensityModel(
        [
            Drift("x", "speed", lambda s: torch.cos(s["heading"]) * (1 + s["y"])),
            Drift("y", "speed", lambda s: torch.sin(s["heading"])),
            Drift("heading", "turn", lambda s: s["x"] - 0.5),
            Diffusion("heading", "wander"),
            Switch("kind", "u", "v", 0.3),
        ],
        coefficients={"speed": 0.6, "turn": 1.3, "wander": 0.4},
    )


def test_transport_conserves_and_has_an_exact_transpose(
    walkers: DensityModel, grid: DensityGrid, start: torch.Tensor
) -> None:
    times = [0.0, 0.31, 2.0]
    forecast = walkers.predict(start, times, grid)
    assert torch.allclose(forecast.flatten(1).sum(1), torch.ones(3).double())
    assert float(forecast.min()) >= 0
    assert float(forecast[:, ~grid.free].abs().max()) == 0

    def function(s):
        return s["x"] - s["y"] ** 2 + s.where(kind="v")

    mean = float((forecast[1] * grid.evaluate(function)).sum())
    values = walkers.expected_value(function, [0.31], grid)[0].nan_to_num()
    assert float((start * values).sum()) == pytest.approx(mean, rel=1e-12)


def _street(cells: int = 10, length: float = 1.0) -> DensityGrid:
    return DensityGrid(
        [
            DensityAxis("x", cells, 0, length),
            DensityAxis.categories("way", ["left", "right"]),
        ]
    )


def _way(s) -> torch.Tensor:
    return s.where(way="right") - s.where(way="left")


def test_time_steps_follow_the_motion() -> None:
    street = _street()

    def step(speed: float, turn: float, mixing: float = 0.0) -> float:
        terms = [
            Drift("x", speed, _way),
            Diffusion("x", mixing),
            Switch("way", "left", "right", turn),
            Switch("way", "right", "left", turn),
        ]
        propagator = DensityModel(terms)._propagator(street)
        assert propagator.cycle == 1
        return propagator.longest

    # The velocity decays at the rate 2 * turn, and a step holds a fifth of that.
    assert step(1.0, 0.4) == pytest.approx(0.25)
    # About one cell is always possible.
    assert step(1.0, 5.0) == pytest.approx(0.09)
    # The less the velocity changes, the more cells at once, but not without limit.
    assert step(1.0, 0.001) > step(1.0, 0.1) > 0.2
    assert step(200.0, 0.0) == pytest.approx(6.4 / 200)
    # At a wall, diffusion needs short steps: less than a cell, or little spreading.
    assert step(1.0, 0.0, mixing=0.05) == pytest.approx(0.09)
    assert step(1.0, 0.0, mixing=0.01) == pytest.approx(0.25)
    # Strong diffusion balances all drift, so nothing is transported.
    assert math.isinf(step(1.0, 0.1, mixing=0.3))
    still = DensityModel([Switch("way", "left", "right", 1.0)])
    assert not still._propagator(street).moving


@pytest.mark.parametrize("aisles", [1, 100])
def test_nobody_skips_a_small_gate(aisles: int) -> None:
    """The rest of the map makes no difference to what happens in one place."""
    hall = DensityGrid(
        [
            DensityAxis("x", 80, 0, 20),
            DensityAxis("aisle", aisles, 0, aisles),
            DensityAxis.categories("status", ["inside", "out"]),
        ]
    )

    def gate(s):
        return 1.0 * (s["x"] > 12) * (s["x"] < 12.25) * (s["aisle"] < 1)

    model = DensityModel(
        [
            Drift("x", 1.0, lambda s: s.where(status="inside")),
            Switch("status", "inside", "out", 10.0, gate),
        ]
    )
    begin = torch.zeros(hall.shape)
    begin[:16, 0, 0] = 1
    out = model.predict(begin, [0.0, 18.0], hall)[1, ..., 1].sum()
    assert float(out) == pytest.approx(1 - math.exp(-10 * 0.25), abs=0.02)


def test_nobody_skips_a_strip_where_individuals_spread() -> None:
    """Whoever crosses it at unit speed gains a variance of 2 * D * width / speed."""
    for cells in (40, 160):
        river = DensityGrid([DensityAxis("x", cells, 0, 8), DensityAxis("y", 40, 0, 8)])
        strip = 1.0 * ((river.states["x"] > 3) & (river.states["x"] < 3.8)).expand(
            -1, 1
        )
        model = DensityModel(
            [Drift("x", 1.0), Diffusion("y", 0.5, (("x",), strip.reshape(-1)))]
        )
        begin = torch.zeros(river.shape)
        begin[: cells // 8, 20] = 1
        end = model.predict(begin, [0.0, 6.0], river)[1].sum(0)
        y = river.axis("y").centers
        spread = float(end @ y**2 - (end @ y) ** 2)
        assert spread == pytest.approx(2 * 0.5 * 0.8, rel=0.03)


@pytest.mark.parametrize("kind", ["walk", "mixing"])
def test_diffusion_in_a_part_of_a_stream(kind: str) -> None:
    """On a ring, a stirred stream stays even; a walk leaves the mean speed as it is."""
    ring = DensityGrid([DensityAxis("x", 100, 0, 10, periodic=True)])

    def strip(s):
        return 1.0 * (s["x"] > 4) * (s["x"] < 5)

    model = DensityModel([Drift("x", 1.0), Diffusion("x", 0.5, strip, kind=kind)])
    if kind == "mixing":
        uniform = torch.full((100,), 0.01, dtype=DOUBLE)
        end = model.predict(uniform, [0.0, 6.0], ring)[1]
        assert float(misplaced_share(end, uniform, dimensions=1)) < 0.02
        return
    begin = torch.zeros(100)
    begin[10:20] = 1
    end = model.predict(begin, [0.0, 6.0], ring)[1]
    assert float(end @ ring.states["x"]) == pytest.approx(7.5, abs=0.1)


def test_slow_ground_holds_individuals_back_better_on_finer_grids() -> None:
    errors = []
    for cells in (80, 320):
        line = DensityGrid([DensityAxis("x", cells, 0, 4)])
        model = DensityModel(
            [Drift("x", 1.0, lambda s: 1 - 0.9 * ((s["x"] > 1) & (s["x"] < 1.5)))]
        )
        begin = ((line.states["x"] > 0.2) & (line.states["x"] < 0.8)).double()
        end = model.predict(begin, [0.0, 4.0], line)[1]
        # Whoever entered after a time of 0.2 to 0.8 has crossed a tenth of the rest.
        errors.append(abs(float(end @ line.states["x"]) - 1.35))
    assert errors[1] < 0.4 * errors[0]


@pytest.mark.parametrize("rounding", [0.0, 0.1, 0.3, 0.5])
def test_stages_carry_individuals_the_right_distance(rounding: float) -> None:
    """On average as far as they should go, with the spread that is accounted for."""
    crossed = torch.linspace(0, 4, 801, dtype=DOUBLE)
    stages = [share_of_stage(crossed, stage, rounding)[0] for stage in range(6)]
    assert torch.allclose(sum(stages), crossed, atol=1e-14)
    assert min(float(one.min()) for one in stages) >= 0
    spread = sum(one * (1 - one) for one in stages)
    blur, slope = _transport_blur(crossed, 1.0, Step(1.0, rounding))
    assert torch.allclose(2 * blur, spread, atol=1e-14)
    if rounding == 0.5:
        assert float(spread[crossed >= 0.5].min()) > 0.2
        assert float(slope.diff().abs().max()) < 0.02  # no corners


def test_forecasts_change_smoothly_with_the_speed() -> None:
    """Also where individuals cross a whole number of cells per step."""
    street = _street(40, 4.0)
    begin = torch.zeros(street.shape)
    begin[10:20] = 1
    speeds = torch.linspace(0.8, 1.6, 401, dtype=DOUBLE)
    means = []
    for speed in speeds.tolist():
        terms = [
            Drift("x", speed, _way),
            Switch("way", "left", "right", 0.3),
            Switch("way", "right", "left", 0.3),
        ]
        end = DensityModel(terms).predict(begin, [0.0, 1.0], street)[1]
        means.append(end.sum(1))
    change = torch.stack(means).diff(dim=0).abs().sum(1) / 2
    assert float(change.max()) < 1.5 * float(change.median())


def test_pure_drift_never_goes_back() -> None:
    line = DensityGrid([DensityAxis("x", 40)])
    model = DensityModel([Drift("x", -0.37)])
    begin = torch.zeros(40)
    begin[25] = 1
    path = model.predict(begin, [0.0, 0.1, 1.0, 50.0], line)
    assert float(path[:, 26:].sum()) == 0
    assert float(path[-1, 0]) == pytest.approx(1.0)
    chance = model.arrival_probability(lambda s: s["x"] > 0.9, [100.0], line)
    assert float(chance[0, :36].max()) == 0


def test_a_forecast_does_not_depend_on_the_other_times(
    walkers: DensityModel, grid: DensityGrid, start: torch.Tensor
) -> None:
    few = walkers.predict(start, [0.0, 3.0], grid)
    many = walkers.predict(start, torch.linspace(0, 3, 41, dtype=DOUBLE), grid)
    assert torch.allclose(few[1], many[40], atol=1e-12)


def test_frequent_snapshots_do_not_blur() -> None:
    line = DensityGrid([DensityAxis("x", 60, 0, 6)])
    begin = torch.zeros(60, dtype=DOUBLE)
    begin[10:20] = 0.1
    model = DensityModel([Drift("x", 0.5), Diffusion("x", 0.01)])
    forecast = model.predict(begin, torch.linspace(0, 1, 101, dtype=DOUBLE), line)
    x = line.states["x"]
    spread = forecast @ x**2 - (forecast @ x) ** 2
    assert float(spread[-1] - spread[0]) == pytest.approx(0.02, rel=0.15)


def test_drift_apart_does_not_move_more_than_everybody() -> None:
    """In the middle, individuals leave to both sides within one window."""
    line = DensityGrid([DensityAxis("x", 9, -1, 1)])
    model = DensityModel([Drift("x", 40.0, lambda s: torch.sign(s["x"]) + s["x"])])
    begin = torch.zeros(9, dtype=DOUBLE)
    begin[4] = 1
    end = model.predict(begin, [0.0, 0.01, 1.0], line)
    assert torch.allclose(end.sum(1), torch.ones(3).double())
    assert float(end.min()) >= 0
    assert torch.allclose(end, end.flip(1), atol=1e-12)
    assert float(end[2, [0, 8]].sum()) > 0.85


def test_expected_value_is_the_transposed_operator(
    model: DensityModel, grid: DensityGrid, matrix: torch.Tensor, start: torch.Tensor
) -> None:
    def function(s):
        return s["x"] * s["y"] - s.where(kind="v")

    values = model.expected_value(function, [0.0, 0.8, 2.0], grid)
    free = grid.free.reshape(-1)
    exact = torch.matrix_exp(matrix * 2.0) @ grid.evaluate(function).reshape(-1)
    assert torch.allclose(values[2].reshape(-1)[free], exact[free], atol=1e-13)
    assert bool(torch.isnan(values[:, ~grid.free]).all())
    # Averaging the function over the forecast density gives the same number.
    later = model.predict(start, [0.0, 0.8], grid)[1]
    mean = (later * grid.evaluate(function)).sum()
    assert float((start * values[1].nan_to_num()).sum()) == pytest.approx(float(mean))


def test_arrival_probability_and_mean_time(
    model: DensityModel, grid: DensityGrid, matrix: torch.Tensor
) -> None:
    pytest.importorskip("scipy")

    def goal(s):
        return s["x"] > 0.8

    reached = (grid.evaluate(goal) > 0).reshape(-1)
    free = grid.free.reshape(-1)
    stopped = matrix.clone()
    stopped[reached] = 0
    exact = torch.matrix_exp(stopped * 1.5)[:, reached].sum(1)
    chance = model.arrival_probability(goal, [0.5, 1.5], grid).reshape(2, -1)
    assert torch.allclose(chance[1, free], exact[free], atol=1e-13)
    assert bool((chance[1, free] >= chance[0, free] - 1e-15).all())
    others = free & ~reached
    exact = torch.linalg.solve(
        -matrix[others][:, others], torch.ones(int(others.sum())).double()
    )
    time = model.mean_arrival_time(goal, grid).reshape(-1)
    assert torch.allclose(time[others], exact, rtol=1e-10)
    assert bool((time[reached & free] == 0).all())
    assert bool(torch.isnan(time[~free]).all())


def _uneven() -> DensityModel:
    """Drift and diffusion whose strengths change along the same axis."""
    return DensityModel(
        [
            Drift("x", "wind", lambda s: 0.3 + s["x"] * s["y"]),
            Diffusion("x", "steps", lambda s: 0.2 + s["x"]),
            Diffusion("x", "mixing", lambda s: 1 + s["x"], kind="mixing"),
            Drift("y", "wind", 0.5),
        ],
        coefficients={"wind": 0.7, "steps": 0.02, "mixing": 0.003},
    )


@pytest.mark.parametrize("name", ["model", "walkers", "uneven"])
def test_derivatives_match_finite_differences(
    name: str, grid: DensityGrid, start: torch.Tensor, request, monkeypatch
) -> None:
    # The number of terms in a sum may differ between the two sides of a difference.
    monkeypatch.setattr("koopman_graph.density._propagation._STEP_TAIL", 1e-15)
    model = request.getfixturevalue(name) if name != "uneven" else _uneven()
    parameters = model._parameters(model.coefficients)
    structure = model._structures([grid])[0]
    count = len(parameters)
    propagator = Propagator(structure, parameters, slopes=True)
    density, slopes = start.reshape(-1), torch.zeros((count, grid.size)).double()
    for duration in (0.7, 0.4):
        density, slopes = propagator.run_with_slopes(density, slopes, duration, 2)
    for position in range(count):
        ends = []
        for sign in (1, -1):
            moved = parameters.clone()
            moved[position] += sign * 1e-5
            other = Propagator(structure, moved, window=propagator.window)
            end = other.run(start.reshape(-1), 0.7, 2, "forward")
            ends.append(other.run(end, 0.4, 2, "forward"))
        difference = (ends[0] - ends[1]) / 2e-5
        error = (slopes[position] - difference).abs().max()
        assert float(error) < 1e-7 * float(slopes[position].abs().max())


def test_nobody_leaves_twice() -> None:
    """A safety net: if more than everybody would leave a state, all shares shrink."""
    source, target = torch.tensor([1, 1, 0, 2]), torch.tensor([0, 2, 1, 1])

    def rates(parameters, step, slopes):
        one, other = parameters.exp()
        rate = torch.stack([one, other, 0.5 * one, 0.0 * one])
        nothing = 0.0 * one
        first = torch.stack([one, nothing, 0.5 * one, nothing])
        second = torch.stack([nothing, other, nothing, nothing])
        return (rate, torch.stack([first, second])) if slopes else (rate,)

    mesh = Mesh(Moves(source, target, 3, rates))
    parameters = torch.tensor([0.8, 0.6], dtype=DOUBLE).log()
    begin = torch.tensor([0.2, 0.5, 0.3], dtype=DOUBLE)
    moves = Rates(mesh, parameters, slopes=True)
    end, slopes = moves.move_with_slopes(
        begin, torch.zeros((2, 3), dtype=DOUBLE), 1.0, 0
    )
    # Of the middle state, 0.8 and 0.6 would leave, so 4/7 and 3/7 do.
    exact = torch.tensor([0.2 * 0.6 + 0.5 * 4 / 7, 0.2 * 0.4, 0.3 + 0.5 * 3 / 7])
    assert torch.allclose(end, exact.double(), atol=1e-7)
    assert float(end.sum()) == pytest.approx(1.0, abs=1e-14)
    for position in range(2):
        ends = []
        for sign in (1, -1):
            moved = parameters.clone()
            moved[position] += sign * 1e-6
            ends.append(Rates(mesh, moved).move(begin, 1.0, 0, "forward"))
        difference = (ends[0] - ends[1]) / 2e-6
        assert torch.allclose(slopes[position], difference, rtol=0, atol=1e-9)


@pytest.mark.parametrize("kind", ["walk", "mixing"])
@pytest.mark.parametrize("speed", [0.5, 0.0])
def test_diffusion_that_fades_to_almost_nothing(kind: str, speed: float) -> None:
    """Far from a lamp, exp(-x**2) is too small to divide by, but it is not zero."""
    line = DensityGrid([DensityAxis("x", 100, 0, 100)])
    begin = torch.zeros(100, dtype=DOUBLE)
    begin[10:20] = 0.1

    def lamp(s):
        return torch.exp(-((s["x"] / 3) ** 2))

    def cut(s):
        return torch.where(lamp(s) > 1e-150, lamp(s), 0.0)

    assert 0 < float(lamp(line.states)[lamp(line.states) > 0].min()) < 1e-308
    results = []
    for field in (lamp, cut):
        terms = [Drift("x", "speed"), Diffusion("x", "strength", field, kind=kind)]
        model = DensityModel(terms, coefficients={"speed": speed, "strength": 1.0})
        parameters = model._parameters(model.coefficients)
        propagator = Propagator(model._structures([line])[0], parameters, slopes=True)
        window = min(propagator.longest, 1.0)
        slopes = torch.zeros((2, 100), dtype=DOUBLE)
        end, slopes = propagator.run_with_slopes(begin, slopes, window, 5)
        results.append(torch.cat([end[None], slopes]))
    assert bool(torch.isfinite(results[0]).all())
    assert torch.allclose(*results, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mean", [1e-8, 0.3, 30.0, 5000.0])
def test_poisson_weights(mean: float) -> None:
    weights = torch.tensor(_poisson_weights(mean), dtype=DOUBLE)
    order = torch.arange(len(weights), dtype=DOUBLE)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-14)
    assert float((weights * order).sum()) == pytest.approx(mean, rel=1e-9, abs=1e-15)


def test_equilibrium_of_drift_and_diffusion() -> None:
    """The settled density in a potential U is exp(-U / D), to second order."""
    pytest.importorskip("scipy")
    errors = []
    for cells in (16, 32, 64):
        line = DensityGrid([DensityAxis("x", cells, -1, 1)])
        x = line.states["x"]
        model = DensityModel(
            [
                Drift("x", 1.0, lambda s: -(6 * s["x"] + 4 * torch.cos(4 * s["x"]))),
                Diffusion("x", 0.5),
            ]
        )
        exact = torch.softmax(-(3 * x**2 + torch.sin(4 * x)) / 0.5, 0)
        settled = model.long_run(line)
        errors.append(float((settled - exact).abs().sum()))
    assert errors[2] < 2e-3
    assert errors[0] / errors[1] > 2.5
    assert errors[1] / errors[2] > 2.5


def test_forecast_converges_to_the_known_solution() -> None:
    """A normal distribution stays normal under an Ornstein-Uhlenbeck process."""
    errors = []
    for cells in (40, 80, 160):
        line = DensityGrid([DensityAxis("x", cells, -4, 4)])
        ends = torch.linspace(-4, 4, cells + 1, dtype=DOUBLE)
        decay = math.exp(-0.8)
        spread = (0.09 * decay**2 + 0.25 * (1 - decay**2)) ** 0.5
        begin = torch.special.ndtr((ends - 1.5) / 0.3).diff()
        exact = torch.special.ndtr((ends - 1.5 * decay) / spread).diff()
        model = DensityModel([Drift("x", -1.0, "x"), Diffusion("x", 0.25)])
        end = model.predict(begin, [0.0, 0.8], line)[1]
        errors.append(float((end - exact).abs().sum() / 2))
    assert errors[2] < 1.5e-3
    assert errors[0] / errors[1] > 2
    assert errors[1] / errors[2] > 2


def test_steady_motion_is_exact_on_average_and_blurred_as_reported() -> None:
    line = DensityGrid([DensityAxis("x", 200, 0, 4)])
    x = line.states["x"]
    begin = torch.zeros(200, dtype=DOUBLE)
    begin[20:30] = 0.1
    for speed in (0.5, 0.473):
        model = DensityModel([Drift("x", speed)])
        end = model.predict(begin, [0.0, 2.0], line)[1]
        mean, later = float(begin @ x), float(end @ x)
        assert later - mean == pytest.approx(2 * speed, abs=1e-9)
        spread = float(end @ x**2) - later**2 - (float(begin @ x**2) - mean**2)
        # At most a quarter of a squared cell per time step, whatever the distance.
        assert spread <= 2 * 0.25 * 0.02**2 + 1e-12
    walkers = DensityModel([Drift("x", 0.5, _way), Switch("way", "left", "right", 9.0)])
    street = _street(200, 4.0)
    begin = torch.zeros(200, 2, dtype=DOUBLE)
    begin[60:70, 1] = 0.1
    # Nobody turns back to the left, so all blur comes from the grid.
    end = walkers.predict(begin, [0.0, 2.0], street)[1].sum(1)
    mean, later = float(begin.sum(1) @ x), float(end @ x)
    spread = float(end @ x**2) - later**2 - float(begin.sum(1) @ x**2) + mean**2
    blur = walkers.grid_blur(street, begin)["x"]
    assert spread == pytest.approx(2 * 2.0 * blur, abs=2e-4)
    assert blur < 0.5 * 0.02 * 0.5  # what moves at random times would add


def test_walk_and_drift_balance_at_a_wall() -> None:
    """The settled density is exp(v * integral(1 / D)) / D, to second order."""
    pytest.importorskip("scipy")
    errors = []
    for cells in (50, 100, 200):
        line = DensityGrid([DensityAxis("x", cells)])
        x = line.states["x"]
        model = DensityModel(
            [Drift("x", 0.5), Diffusion("x", 0.2, lambda s: 0.5 + s["x"])]
        )
        exact = (0.5 + x) ** (0.5 / 0.2 - 1)
        settled = model.long_run(line)
        errors.append(float((settled - exact / exact.sum()).abs().sum()))
    assert errors[2] < 5e-4
    assert errors[0] > 2.5 * errors[1] > 6 * errors[2]


def test_blur_on_several_grids() -> None:
    axes = [DensityAxis("x", 50)]
    slow, fast = (DensityGrid(axes, fields={"wind": wind}) for wind in (0.5, 2.0))
    model = DensityModel([Drift("x", 1.0, "wind"), Diffusion("x", 1e-5)])
    alone, together = model.grid_blur(slow)["x"], model.grid_blur([slow, fast])["x"]
    assert together == pytest.approx(model.grid_blur([fast, slow])["x"])
    # The fast grid shortens the steps, which adds blur on the slow one.
    assert together > alone
    with pytest.raises(ValueError, match="at least one grid"):
        model.grid_blur([])


def test_blur_belongs_to_the_axis_with_the_drift() -> None:
    field = DensityGrid([DensityAxis("x", 14), DensityAxis("y", 10)])
    model = DensityModel([Drift("x", 0.8), Diffusion("y", 0.05)])
    blur = model.grid_blur(field)
    assert blur["x"] > 0
    assert blur["y"] == 0


def test_reported_blur_includes_late_turns() -> None:
    """Walkers turn between steps, which spreads them more than turns at any time."""
    street = _street(200, 200.0)
    model = DensityModel(
        [
            Drift("x", 1.0, _way),
            Switch("way", "left", "right", 1.0),
            Switch("way", "right", "left", 1.0),
        ]
    )
    x = street.states["x"].reshape(-1)
    begin = torch.zeros(200, 2)
    begin[98:102] = 1
    path = model.predict(begin, [0.0, 10.0, 30.0], street).sum(2)
    spread = path @ x**2 - (path @ x) ** 2
    # The true diffusivity of such walkers is speed**2 / (2 * turning rate).
    extra = float(spread[2] - spread[1]) / 40 - 0.5
    assert model.grid_blur(street)["x"] == pytest.approx(extra, rel=0.05)


def test_weak_diffusion_is_not_drowned_by_the_grid() -> None:
    """Drift 0.5, diffusivity 0.01, cells of 0.1: plain rates would blur by 0.025."""
    line = DensityGrid([DensityAxis("x", 60, 0, 6)])
    x = line.states["x"]

    def bell(mean: float, variance: float) -> torch.Tensor:
        ends = torch.linspace(0, 6, 61, dtype=DOUBLE)
        share = torch.special.ndtr((ends - mean) / variance**0.5).diff()
        return share / share.sum()

    model = DensityModel([Drift("x", 0.5), Diffusion("x", 0.01)])
    end = model.predict(bell(1.5, 0.0625), [0.0, 2.0], line)[1]
    exact = bell(2.5, 0.0625 + 0.04)
    assert float((end - exact).abs().sum() / 2) < 0.01
    assert float(end @ x) == pytest.approx(2.5, abs=1e-6)
    plain = torch.matrix_exp(2 * model.rate_matrix(line).to_dense())
    assert float((bell(1.5, 0.0625) @ plain - exact).abs().sum() / 2) > 0.1


def test_rotating_flow_returns_to_where_it_was() -> None:
    """After one turn a cloud is back, wider by the diffusion."""
    plane = DensityGrid([DensityAxis(name, 80, -3, 3) for name in ("x", "y")])
    ends = torch.linspace(-3, 3, 81, dtype=DOUBLE)

    def cloud(variance: float) -> torch.Tensor:
        parts = [
            torch.special.ndtr((ends - mean) / variance**0.5).diff()
            for mean in (1.0, 0.0)
        ]
        return parts[0][:, None] * parts[1]

    turn = 2 * math.pi
    model = DensityModel(
        [
            Drift("x", -turn, "y"),
            Drift("y", turn, "x"),
            Diffusion("x", 0.05),
            Diffusion("y", 0.05),
        ]
    )
    end = model.predict(cloud(0.09), [0.0, 1.0], plane)[1]
    assert float((end - cloud(0.19)).abs().sum() / 2) < 0.08


def test_blur_vanishes_when_diffusion_dominates() -> None:
    line = DensityGrid([DensityAxis("x", 100)])
    blur = DensityModel([Drift("x", 0.1), Diffusion("x", 1.0)]).grid_blur(line)
    assert 0 <= blur["x"] < 1e-6


def test_two_kinds_of_varying_diffusion() -> None:
    """Mixing keeps a uniform density; whoever walks gathers where steps are small."""
    line = DensityGrid([DensityAxis("x", 20)])

    def field(s):
        return 0.1 + s["x"]

    uniform = torch.full((20,), 0.05, dtype=DOUBLE)
    mixing = DensityModel([Diffusion("x", 1.0, field, kind="mixing")])
    assert torch.allclose(mixing.predict(uniform, [0, 3], line)[1], uniform, atol=1e-12)
    settled = DensityModel([Diffusion("x", 1.0, field)]).predict(
        uniform, [0.0, 9.0], line
    )[1]
    exact = 1 / field(line.states)
    assert torch.allclose(settled, exact / exact.sum(), atol=1e-12)
    with pytest.raises(ValueError, match="'walk' or 'mixing'"):
        Diffusion("x", 1.0, kind="ito")


def test_a_random_walk_with_varying_steps_matches_a_simulation() -> None:
    rng = torch.Generator().manual_seed(0)
    x = torch.rand(100_000, generator=rng, dtype=DOUBLE)
    line = DensityGrid([DensityAxis("x", 50)])
    begin = line.count({"x": x})
    step = 5e-4
    for _ in range(1000):
        size = (2 * 0.2 * (0.05 + x**2) * step).sqrt()
        x = (x + size * torch.randn(len(x), generator=rng, dtype=DOUBLE)).abs()
        x = torch.where(x > 1, 2 - x, x)
    model = DensityModel([Diffusion("x", 0.2, lambda s: 0.05 + s["x"] ** 2)])
    end = model.predict(begin, [0.0, 0.5], line)[1]
    assert float(misplaced_share(end, line.count({"x": x}), dimensions=1)) < 0.02


def test_nobody_changes_into_a_blocked_state() -> None:
    boat = DensityGrid(
        [DensityAxis("x", 4), DensityAxis.categories("state", ["afloat", "ashore"])],
        blocked=lambda s: s.where(state="ashore") * (s["x"] > 0.5),
    )
    model = DensityModel([Switch("state", "afloat", "ashore", 5.0)])
    begin = torch.tensor([[1.0, 0.0]]).repeat(4, 1)
    end = model.predict(begin, [0.0, 10.0], boat)[1]
    exact = torch.tensor([[0.0, 0.25], [0.0, 0.25], [0.25, 0.0], [0.25, 0.0]])
    assert torch.allclose(end, exact.double(), atol=1e-12)


def test_an_axis_with_a_single_cell() -> None:
    line = DensityGrid([DensityAxis("x", 1), DensityAxis("y", 5)])
    model = DensityModel([Drift("x", 1.0), Diffusion("x", 1.0), Drift("y", 0.1)])
    begin = torch.zeros(1, 5)
    begin[0, 0] = 1
    end = model.predict(begin, [0.0, 100.0], line)[1]
    assert float(end[0, 4]) == pytest.approx(1.0)


def test_nobody_passes_a_closed_wall() -> None:
    room = DensityGrid(
        [DensityAxis("x", 9), DensityAxis("y", 3)],
        blocked=lambda s: (s["x"] > 0.4) & (s["x"] < 0.6),
    )
    begin = torch.zeros(room.shape)
    begin[0, 0] = 1
    model = DensityModel([Drift("x", 5.0), Diffusion("x", 1.0), Diffusion("y", 1.0)])
    end = model.predict(begin, [0.0, 50.0], room)[1]
    assert float(end[4:].sum()) == 0
    assert float(end[:4].sum()) == pytest.approx(1.0)


def test_surroundings_may_change_between_snapshots() -> None:
    """A door that closes halfway keeps in whoever has not left."""
    axes = [DensityAxis("x", 9)]
    door_open = DensityGrid(axes)
    door_closed = DensityGrid(axes, blocked=lambda s: (s["x"] > 0.44) & (s["x"] < 0.55))
    model = DensityModel([Diffusion("x", 0.1)])
    begin = torch.zeros(9)
    begin[0] = 1
    path = model.predict(begin, [0.0, 0.5, 5.0], [door_open, door_closed])
    assert float(path[1, 5:].sum()) > 0.01
    assert float(path[2, 5:].sum()) == pytest.approx(float(path[1, 5:].sum()))
    with pytest.raises(ValueError, match="one grid per interval: 2, got 1"):
        model.predict(begin, [0.0, 0.5, 5.0], [door_open])
    with pytest.raises(ValueError, match="same axes"):
        other = DensityGrid([DensityAxis("x", 9, 0, 2)])
        model.predict(begin, [0.0, 0.5, 5.0], [door_open, other])


def test_equal_grids_are_one_grid() -> None:
    """One grid per interval must not make time steps shorter, which would blur."""
    axes = [DensityAxis("x", 80, 0, 4)]
    one = DensityGrid(axes, fields={"wind": 1.0})
    begin = torch.zeros(80)
    begin[5:15] = 1
    times = torch.linspace(0, 1, 101, dtype=DOUBLE)
    model = DensityModel([Drift("x", 1.7, "wind")])
    many = [DensityGrid(axes, fields={"wind": 1.0}) for _ in range(100)]
    together = model.predict(begin, times, many)
    assert torch.equal(together, model.predict(begin, times, one))


def test_changing_wind_adds_up_without_blur() -> None:
    axes = [DensityAxis("x", 120, 0, 6)]
    winds = [1 + 0.6 * math.sin(k / 3) for k in range(40)]
    grids = [DensityGrid(axes, fields={"wind": wind}) for wind in winds]
    x = grids[0].states["x"]
    begin = torch.exp(-((x - 1) ** 2) / 0.02)
    begin = begin / begin.sum()
    model = DensityModel([Drift("x", 0.8, "wind"), Diffusion("x", 0.01)])
    times = 0.1 * torch.arange(41, dtype=DOUBLE)
    path = model.predict(begin, times, grids)
    moved = path @ x - begin @ x
    exact = 0.8 * 0.1 * torch.tensor([0.0, *winds], dtype=DOUBLE).cumsum(0)
    assert torch.allclose(moved, exact, atol=2e-3)
    spread = path @ x**2 - (path @ x) ** 2
    assert float(spread[-1] - spread[0]) == pytest.approx(2 * 0.01 * 4, rel=0.05)


def test_a_door_that_opens_while_the_belt_stands() -> None:
    """What never happens at the same time must not be mixed within a time step."""
    axes = [DensityAxis("x", 100, 0, 10), DensityAxis.categories("s", ["on", "off"])]
    moving = DensityGrid(axes, fields={"belt": 1.0, "door": 0.0})
    standing = DensityGrid(axes, fields={"belt": 0.0, "door": 1.0})

    def door(s):
        return s["door"] * (s["x"] > 4) * (s["x"] < 5)

    model = DensityModel(
        [
            Drift("x", 1.0, lambda s: s["belt"] * s.where(s="on")),
            Switch("s", "on", "off", 3.0, door),
        ]
    )
    # The first belt stops with everybody in front of the door, the second in between.
    for first, exact in ((10, 1 - math.exp(-3)), (15, 0.5 * (2 - 2 * math.exp(-3)))):
        begin = torch.zeros(100, 2)
        begin[first : first + 10, 0] = 1
        end = model.predict(begin, torch.arange(11.0), [moving, standing] * 5)[-1]
        assert float(end[:, 1].sum()) == pytest.approx(exact, abs=0.08)


def test_functions_cannot_change_the_grid() -> None:
    line = DensityGrid([DensityAxis("x", 4)])

    def careless(s):
        x = s["x"]
        x *= 0
        return x

    line.evaluate(careless)
    assert float(line.states["x"][3]) == 0.875


def test_long_forecast_warns_about_its_cost() -> None:
    line = DensityGrid([DensityAxis("x", 3)])
    model = DensityModel([Diffusion("x", 1.0)])
    model_warns = pytest.warns(UserWarning, match="sparse products")
    with model_warns, pytest.MonkeyPatch.context() as patch:
        patch.setattr("koopman_graph.density.model.SLOW_PRODUCTS", 10)
        model.predict(torch.ones(3), [0.0, 1.0], line)


@pytest.mark.parametrize(
    ("terms", "error", "message"),
    [
        ([], ValueError, "at least one term"),
        ([Drift("x", "a"), "drift"], TypeError, "must be Drift, Diffusion, or Switch"),
        ([Drift("x", "a"), Diffusion("x", "a")], ValueError, "use two names"),
    ],
)
def test_model_rejects_invalid_terms(terms: list, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        DensityModel(terms)


def test_terms_reject_invalid_coefficients() -> None:
    with pytest.raises(ValueError, match="needs a name"):
        Drift("x", "")
    with pytest.raises(TypeError, match="a number if it is known"):
        Drift("x", None)
    assert Drift("x", np.float32(0.5)).coefficient == 0.5
    with pytest.raises(ValueError, match="not negative"):
        Diffusion("x", -1.0)
    with pytest.raises(ValueError, match="finite"):
        Drift("x", math.nan)
    with pytest.raises(ValueError, match="must change the category"):
        Switch("kind", "u", "u", 1.0)


@pytest.mark.parametrize(
    ("term", "message"),
    [
        (Drift("z", 1.0), "no axis 'z'"),
        (Drift("kind", 1.0), "has labels"),
        (Switch("kind", "u", "w", 1.0), "no label 'w'"),
        (Switch("x", "u", "v", 1.0), "no labels"),
        (Diffusion("x", 1.0, lambda s: s["x"] - 0.5), "must not be negative"),
        (Drift("x", 1.0, lambda s: torch.log(s["x"] - 0.5)), "must be finite"),
        (Drift("x", 1.0, "height"), "no axis or field 'height'"),
    ],
)
def test_terms_that_do_not_fit_the_grid(
    term: object, message: str, grid: DensityGrid
) -> None:
    with pytest.raises((ValueError, KeyError), match=message):
        DensityModel([term]).rate_matrix(grid)


def test_coefficients_are_checked(grid: DensityGrid, start: torch.Tensor) -> None:
    terms = [Drift("x", "v"), Diffusion("x", "d")]
    with pytest.raises(ValueError, match=r"must be named \['v', 'd'\]"):
        DensityModel(terms, coefficients={"v": 1.0})
    with pytest.raises(ValueError, match="'d' must be positive"):
        DensityModel(terms, coefficients={"v": 1.0, "d": 0.0})
    with pytest.raises(ValueError, match="background"):
        DensityModel(terms, background=1.0)
    with pytest.raises(RuntimeError, match="call fit"):
        DensityModel(terms).predict(start, [0.0, 1.0], grid)
    assert "not fitted" in repr(DensityModel(terms))
    assert "v=1" in repr(DensityModel(terms, coefficients={"v": 1.0, "d": 2.0}))


def test_forecast_arguments_are_checked(
    model: DensityModel, grid: DensityGrid, start: torch.Tensor
) -> None:
    with pytest.raises(ValueError, match="needs the grid"):
        model.predict(start, [0.0, 1.0])
    for call in (
        lambda one: model.expected_value("x", [1.0], one),
        lambda one: model.arrival_probability("x", [1.0], one),
        lambda one: model.mean_arrival_time("x", one),
        model.rate_matrix,
    ):
        with pytest.raises(TypeError, match="one DensityGrid, got list"):
            call([grid])
    with pytest.raises(ValueError, match="finite and increase"):
        model.predict(start, [1.0, 1.0], grid)
    with pytest.raises(ValueError, match="at least 1"):
        model.predict(start, [], grid)
    with pytest.raises(ValueError, match="zero in blocked cells"):
        model.predict(torch.ones(grid.shape), [0.0, 1.0], grid)
    with pytest.raises(ValueError, match="must not be zero everywhere"):
        model.predict(torch.zeros(grid.shape), [0.0, 1.0], grid)
    with pytest.raises(ValueError, match="finite and not negative"):
        model.predict(-start, [0.0, 1.0], grid)
    with pytest.raises(ValueError, match="must be one density"):
        model.predict(torch.stack([start, start]), [0.0, 1.0], grid)
    with pytest.raises(ValueError, match="must not be negative"):
        model.expected_value(1.0, [-1.0], grid)
    with pytest.raises(ValueError, match="no free cell"):
        model.arrival_probability(_wall, [1.0], grid)
