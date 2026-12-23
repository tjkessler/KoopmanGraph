"""Unlimited time: settled densities, modes, and waiting times."""

from __future__ import annotations

import math
import sys

import pytest
import torch

from koopman_graph.density import (
    DensityAxis,
    DensityGrid,
    DensityModel,
    Diffusion,
    Drift,
    Switch,
)

pytest.importorskip("scipy")


def _long(model: DensityModel, grid: DensityGrid) -> float:
    """Return a long time that is a whole number of time windows."""
    return 2000 * min(model._propagator(grid).longest, 1.0)


def _assert_modes(model: DensityModel, grid: DensityGrid, spectrum) -> None:
    """The forecast multiplies every mode by the exponential of its eigenvalue."""
    propagator = model._propagator(grid)
    window = min(propagator.longest, 1.0)
    for value, mode in zip(spectrum.eigenvalues, spectrum.eigenvectors.T, strict=True):
        moved = torch.complex(
            *(
                propagator.run(part.contiguous(), window, 1, "forward")
                for part in (mode.real, mode.imag)
            )
        )
        assert float((moved - torch.exp(value * window) * mode).abs().max()) < 1e-6


def _beach() -> tuple[DensityModel, DensityGrid]:
    """Objects drift about and may strand at either end, for good."""
    grid = DensityGrid(
        [DensityAxis("x", 10), DensityAxis.categories("status", ["afloat", "ashore"])]
    )
    terms = [
        Diffusion("x", 0.05, lambda s: s.where(status="afloat")),
        Switch("status", "afloat", "ashore", 1.0, lambda s: 1.0 * (s["x"] < 0.1)),
        Switch("status", "afloat", "ashore", 2.0, lambda s: 1.0 * (s["x"] > 0.9)),
    ]
    return DensityModel(terms), grid


def test_long_run_equals_a_very_long_forecast() -> None:
    grid = DensityGrid(
        [DensityAxis("x", 6), DensityAxis.angle("heading", 4)],
        blocked=lambda s: s["x"] > 0.9,
    )
    model = DensityModel(
        [
            Drift("x", 0.5, lambda s: torch.cos(s["heading"])),
            Drift("heading", 1.0, lambda s: torch.sin(s["heading"])),
            Diffusion("heading", 0.5),
        ]
    )
    settled = model.long_run(grid)
    begin = torch.zeros(grid.shape)
    begin[0, 0] = 1
    later = model.predict(begin, [0.0, _long(model, grid)], grid)[1]
    assert torch.allclose(settled, later, atol=1e-10)
    assert float(settled.sum()) == pytest.approx(1.0)
    # A start makes no difference when there is only one answer.
    assert torch.allclose(model.long_run(grid, start=begin), settled)


def test_long_run_with_final_places_depends_on_the_start() -> None:
    model, grid = _beach()
    with pytest.raises(ValueError, match="places that nobody leaves again"):
        model.long_run(grid)
    begin = torch.zeros(grid.shape)
    begin[3, 0] = 0.75
    begin[9, 1] = 0.25  # already ashore
    settled = model.long_run(grid, start=begin)
    later = model.predict(begin, [0.0, 800.0], grid)[1]
    assert torch.allclose(settled, later, atol=1e-10)
    assert float(settled[:, 0].sum()) == 0
    assert float(settled[[0, 9], 1].sum()) == pytest.approx(1.0)


def test_long_run_in_separate_rooms() -> None:
    rooms = DensityGrid(
        [DensityAxis("x", 9)], blocked=lambda s: (s["x"] > 0.4) & (s["x"] < 0.6)
    )
    model = DensityModel([Drift("x", -0.3), Diffusion("x", 0.1)])
    begin = torch.zeros(9)
    begin[1], begin[7] = 0.3, 0.7
    settled = model.long_run(rooms, start=begin)
    assert float(settled[:4].sum()) == pytest.approx(0.3)
    later = model.predict(begin, [0.0, 200.0], rooms)[1]
    assert torch.allclose(settled, later, atol=1e-10)


def test_settled_density_with_extreme_contrast() -> None:
    """The first cell holds 1e-13 of the mass, which must not spoil the others."""
    line = DensityGrid([DensityAxis("x", 60)])
    model = DensityModel([Drift("x", 3.0), Diffusion("x", 0.1)])
    settled = model.long_run(line)
    exact = torch.softmax(30 * line.states["x"], 0)
    assert float((settled - exact).abs().sum()) < 0.02


def test_everybody_is_swept_to_the_last_cell() -> None:
    line = DensityGrid([DensityAxis("x", 12)])
    settled = DensityModel([Drift("x", 0.5)]).long_run(line)
    assert settled.tolist() == [0.0] * 11 + [1.0]


def test_arrival_with_rates_that_look_like_zeros() -> None:
    """Diffusion spans 300 powers of ten, and the drift alone decides."""
    line = DensityGrid([DensityAxis("x", 100, 0, 100)])
    lamp = Diffusion("x", 1.0, lambda s: torch.exp(-((s["x"] / 3) ** 2)))
    time = DensityModel([Drift("x", 0.5), lamp]).mean_arrival_time(
        lambda s: s["x"] > 90, line
    )
    exact = (90 - line.states["x"][20:89]) / 0.5
    assert torch.allclose(time[20:89], exact, atol=1.1)  # half a cell takes 1


@pytest.mark.parametrize("cycles", [(), (1,)])
def test_no_answer_is_better_than_a_wrong_one(cycles, field, monkeypatch) -> None:
    """If the iteration ends too early, there is an error that says what to do."""
    model, grid = field
    monkeypatch.setattr("koopman_graph.density._long_run._CYCLES", cycles)
    monkeypatch.setattr(
        "koopman_graph.density._long_run.iterate",
        lambda advance, cycles, first, start, *rest: (start, False),
    )
    for question in (
        lambda: model.long_run(grid),
        lambda: model.mean_arrival_time(lambda s: s["x"] > 0.9, grid),
    ):
        with pytest.raises(RuntimeError, match="forecast over a long time"):
            question()


def test_mean_arrival_time_is_infinite_where_the_goal_can_be_missed() -> None:
    model, grid = _beach()
    time = model.mean_arrival_time(
        lambda s: s.where(status="ashore") * (s["x"] < 0.1), grid
    )
    assert float(time[0, 1]) == 0
    assert bool(torch.isinf(time[:, 0]).all())  # everyone may strand on the other side
    either = model.mean_arrival_time(lambda s: s.where(status="ashore"), grid)
    assert bool(torch.isfinite(either).all())


def test_mean_arrival_time_of_free_diffusion() -> None:
    """Between a wall and a goal at distance L, the mean time is (L^2 - x^2) / 2D."""
    line = DensityGrid([DensityAxis("x", 400)])
    model = DensityModel([Diffusion("x", 0.5)])
    time = model.mean_arrival_time(lambda s: s["x"] > 1 - 1 / 400, line)
    x = line.states["x"]
    assert torch.allclose(time[:-1], 1 - x[:-1] ** 2, rtol=0, atol=0.006)


@pytest.mark.parametrize("cells", [40, 600])
def test_modes_of_diffusion_between_walls(cells: int) -> None:
    """Rates are -D (pi k)^2; small grids use the dense and large the sparse solver."""
    line = DensityGrid([DensityAxis("x", cells)])
    spectrum = DensityModel([Diffusion("x", 0.2)]).spectrum(line, num_modes=4)
    k = torch.arange(4, dtype=torch.float64)
    exact = -0.2 * (torch.pi * k) ** 2
    assert spectrum.is_generator
    assert spectrum.eigenvectors.shape == (cells, 4)
    assert torch.allclose(spectrum.growth_rates, exact, rtol=0.01, atol=1e-9)
    assert float(spectrum.frequencies.abs().max()) < 1e-9


def test_modes_are_eigenvectors_and_skip_blocked_cells() -> None:
    circle = DensityGrid(
        [DensityAxis("x", 30, periodic=True), DensityAxis("y", 12)],
        blocked=lambda s: s["y"] > 0.9,
    )
    model = DensityModel([Drift("x", 1.0), Diffusion("x", 0.02), Diffusion("y", 0.3)])
    spectrum = model.spectrum(circle, num_modes=5)
    _assert_modes(model, circle, spectrum)
    assert float(spectrum.eigenvectors[~circle.free.reshape(-1)].abs().max()) == 0
    # One turn takes one time unit.
    turning = spectrum.frequencies[spectrum.frequencies > 0.1]
    assert float(turning.min()) == pytest.approx(1.0, rel=0.01)


def test_spectrum_rejects_impossible_requests() -> None:
    line = DensityGrid([DensityAxis("x", 5)])
    model = DensityModel([Diffusion("x", 1.0)])
    with pytest.raises(ValueError, match="must be positive"):
        model.spectrum(line, num_modes=0)
    with pytest.raises(ValueError, match="5 free cells"):
        model.spectrum(line, num_modes=6)
    assert len(model.spectrum(line, num_modes=5).eigenvalues) == 5


def test_missing_scipy_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    line = DensityGrid([DensityAxis("x", 5)])
    with pytest.raises(ImportError, match=r"koopman-graph\[density\]"):
        DensityModel([Diffusion("x", 1.0)]).long_run(line)


@pytest.fixture(scope="module")
def field() -> tuple[DensityModel, DensityGrid]:
    """Animals that walk steadily, with a wandering heading pulled to the right."""
    grid = DensityGrid(
        [DensityAxis("x", 14), DensityAxis("y", 11), DensityAxis.angle("heading", 6)],
        blocked=lambda s: (s["x"] > 0.6) & (s["x"] < 0.7) & (s["y"] < 0.6),
    )
    terms = [
        Drift("x", 0.8, lambda s: torch.cos(s["heading"])),
        Drift("y", 0.8, lambda s: torch.sin(s["heading"])),
        Drift("heading", -0.4, lambda s: torch.sin(s["heading"])),
        Diffusion("heading", 0.9),
    ]
    return DensityModel(terms), grid


def test_long_run_and_modes_belong_to_the_operator_of_the_forecasts(field) -> None:
    model, grid = field
    settled = model.long_run(grid)
    begin = torch.zeros(grid.shape)
    begin[0, 0] = 1
    later = model.predict(begin, [0.0, _long(model, grid)], grid)[1]
    assert torch.allclose(settled, later, atol=1e-9)
    spectrum = model.spectrum(grid, num_modes=4)
    assert float(spectrum.growth_rates[0]) == pytest.approx(0, abs=1e-7)
    _assert_modes(model, grid, spectrum)


def test_mean_arrival_time_is_the_area_under_the_survival_curve(field) -> None:
    model, grid = field

    def goal(s):
        return s["x"] > 0.9

    propagator = model._propagator(grid, absorbing=model._goal(goal, grid))
    step = propagator.longest
    times = step * torch.arange(0, 1200, dtype=torch.float64)
    survival = 1 - model.arrival_probability(goal, times, grid)
    area = step * (survival.sum(0) - 0.5 * survival[0])
    mean = model.mean_arrival_time(goal, grid)
    away = grid.free & (grid.evaluate(goal) == 0)
    assert torch.allclose(mean[away], area[away], rtol=1e-3, atol=0.5 * step)


def test_mean_arrival_time_near_the_goal() -> None:
    """Steady walkers arrive after distance / speed, also from the next cell."""
    line = DensityGrid([DensityAxis("x", 100)])
    x = line.states["x"]
    for mixing in (0.0, 1e-4, 5e-3):
        model = DensityModel([Drift("x", 0.5), Diffusion("x", mixing)])
        time = model.mean_arrival_time(lambda s: s["x"] > 0.9, line)
        exact = (0.9 - x[10:90]) / 0.5
        # Half a cell takes 0.01.
        assert torch.allclose(time[10:90], exact, atol=0.011), mixing


def test_arrival_probability_never_falls() -> None:
    grid = DensityGrid([DensityAxis("x", 20), DensityAxis.angle("heading", 8)])
    model = DensityModel(
        [
            Drift("x", 1.0, lambda s: torch.cos(s["heading"])),
            Diffusion("heading", 0.1),
        ]
    )
    times = torch.linspace(0, 2, 81, dtype=torch.float64)
    chance = model.arrival_probability(lambda s: s["x"] > 0.9, times, grid)
    assert float(chance.diff(dim=0).min()) >= 0


@pytest.mark.parametrize("cells", [40, 100])
def test_modes_that_turn_more_than_once_per_step(cells: int) -> None:
    circle = DensityGrid([DensityAxis("x", cells, periodic=True)])
    model = DensityModel([Drift("x", 1.0), Diffusion("x", 5e-4)])
    spectrum = model.spectrum(circle, num_modes=7)
    turns = spectrum.frequencies.abs().sort().values
    exact = torch.tensor([0.0, 1, 1, 2, 2, 3, 3], dtype=torch.float64)
    assert torch.allclose(turns, exact, atol=0.02)
    fading = 4 * math.pi**2 * 5e-4 * exact**2
    assert torch.allclose(-spectrum.growth_rates, fading, rtol=0.1, atol=1e-3)


def test_modes_of_a_small_grid_with_transport() -> None:
    """A dense and an iterative solution of the same problem agree."""
    grid = DensityGrid([DensityAxis("x", 12), DensityAxis.angle("heading", 6)])
    model = DensityModel(
        [
            Drift("x", 0.5, lambda s: torch.cos(s["heading"])),
            Diffusion("heading", 0.7),
        ]
    )
    dense = model.spectrum(grid, num_modes=4).eigenvalues
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("koopman_graph.density._long_run._DENSE_STATES", 0)
        sparse = model.spectrum(grid, num_modes=4).eigenvalues
    assert torch.allclose(dense.real, sparse.real, atol=1e-6)
    assert torch.allclose(dense.imag.abs(), sparse.imag.abs(), atol=1e-6)


def test_final_places_with_transport() -> None:
    """People walk along a corridor and leave at either end."""
    grid = DensityGrid(
        [
            DensityAxis("x", 12),
            DensityAxis.categories("status", ["left", "right", "out"]),
        ]
    )
    way = DensityModel(
        [
            Drift("x", 0.4, lambda s: s.where(status="right") - s.where(status="left")),
            Switch("status", "left", "right", 0.5),
            Switch("status", "right", "left", 0.5),
            Switch("status", "left", "out", 2.0, lambda s: 1.0 * (s["x"] < 0.1)),
            Switch("status", "right", "out", 2.0, lambda s: 1.0 * (s["x"] > 0.9)),
        ]
    )
    begin = torch.zeros(grid.shape)
    begin[3, :2] = 1
    settled = way.long_run(grid, start=begin)
    later = way.predict(begin, [0.0, _long(way, grid)], grid)[1]
    assert torch.allclose(settled, later, atol=1e-8)
    assert float(settled[0, 2]) > float(settled[11, 2]) > 0
