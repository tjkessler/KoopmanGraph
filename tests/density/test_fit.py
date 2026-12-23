"""Learning from counts: recovery, uncertainty, hidden properties, and warnings."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import pytest
import torch

from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.density import (
    DensityAxis,
    DensityFitWarning,
    DensityGrid,
    DensityModel,
    DensityRecording,
    Diffusion,
    Drift,
    Switch,
    _fit,
    misplaced_share,
)
from koopman_graph.density._fit import detection, evaluate
from koopman_graph.density.grid import HalvedGrid

DOUBLE = torch.float64
TIMES = torch.tensor([0.0, 0.3, 0.7, 1.2, 2.0, 3.0], dtype=DOUBLE)
TRUE = {"speed": 0.8, "wind": 0.1, "turn": 0.7}


def _heading(s) -> torch.Tensor:
    return s.where(way="right") - s.where(way="left")


TERMS = [
    Drift("x", "speed", _heading),
    Drift("x", "wind"),
    Diffusion("x", 0.02),
    Switch("way", "left", "right", "turn"),
    Switch("way", "right", "left", "turn"),
]


def _street(cells: int = 24) -> DensityGrid:
    """People walk left or right and turn around at random."""
    return DensityGrid(
        [
            DensityAxis("x", cells, 0, 3),
            DensityAxis.categories("way", ["left", "right"]),
        ]
    )


def _start(grid: DensityGrid) -> torch.Tensor:
    begin = ((grid.states["x"] > 1) & (grid.states["x"] < 1.75)).double()
    begin = begin.expand(grid.shape)
    return begin / begin.sum()


def _expected_counts(grid: DensityGrid, individuals: float = 1e6) -> torch.Tensor:
    """Counts without chance, over position and direction."""
    truth = DensityModel(TERMS, coefficients=TRUE)
    return individuals * truth.predict(_start(grid), TIMES, grid)


def _walk(people: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Follow people in continuous space; the library has no part in this."""
    rng = torch.Generator().manual_seed(seed)
    step = 0.005
    x = 1 + 0.75 * torch.rand(people, generator=rng, dtype=DOUBLE)
    way = torch.where(torch.rand(people, generator=rng) < 0.5, -1.0, 1.0).double()
    path, ways = [x], [way]
    for duration in TIMES.diff().tolist():
        for _ in range(round(duration / step)):
            noise = torch.randn(people, generator=rng, dtype=DOUBLE)
            x = x + (0.8 * way + 0.1) * step + (2 * 0.02 * step) ** 0.5 * noise
            x = torch.where(x < 0, -x, x)
            x = torch.where(x > 3, 6 - x, x)
            way = torch.where(torch.rand(people, generator=rng) < 0.7 * step, -way, way)
        path.append(x)
        ways.append(way)
    return torch.stack(path), (torch.stack(ways) + 1) / 2


@pytest.fixture(scope="module")
def crowd() -> tuple[torch.Tensor, torch.Tensor]:
    """Paths of many people, and whether they walk to the right."""
    return _walk(100_000, seed=0)


def test_recovers_the_coefficients_from_positions_alone(crowd) -> None:
    """Coarse and fine grids agree with the simulation, from any first guess."""
    for cells, tolerance in ((24, 0.08), (72, 0.03)):
        grid = _street(cells)
        recording = DensityRecording(
            grid.count({"x": crowd[0]}), TIMES, grid, axes=["x"]
        )
        found = []
        for guess in (None, {"speed": 1.5, "wind": 0.3, "turn": 0.2}):
            model = DensityModel(TERMS)
            assert model.fit(recording, initial=guess) is model
            assert model.report.converged
            assert model.coefficients == pytest.approx(TRUE, rel=tolerance, abs=0.01)
            found.append(list(model.coefficients.values()))
        assert found[0] == pytest.approx(found[1], rel=3e-3)
    assert model.report.names == ("speed", "wind", "turn")
    assert "speed" in str(model.report)


def test_recovers_negative_drift_without_a_hint() -> None:
    line = DensityGrid([DensityAxis("x", 40, 0, 4)])
    truth = DensityModel([Drift("x", -0.6), Diffusion("x", 0.05)])
    begin = torch.softmax(-((line.states["x"] - 3) ** 2) / 0.1, 0)
    times = torch.linspace(0, 3, 7)
    recording = DensityRecording(1e6 * truth.predict(begin, times, line), times, line)
    model = DensityModel([Drift("x", "v"), Diffusion("x", "d")]).fit(recording)
    assert model.coefficients == pytest.approx({"v": -0.6, "d": 0.05}, rel=0.01)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e4])
def test_units_of_space_and_time_do_not_matter(scale: float) -> None:
    line = DensityGrid([DensityAxis("x", 30, 0, scale)])
    speed, mixing = 0.05 * scale**2, 0.002 * scale**3
    truth = DensityModel([Drift("x", speed), Diffusion("x", mixing)])
    begin = torch.zeros(30)
    begin[3:9] = 1
    times = torch.linspace(0, 6 / scale, 7, dtype=DOUBLE)
    counts = 1e5 * truth.predict(begin, times, line)
    model = DensityModel([Drift("x", "v"), Diffusion("x", "d")])
    model.fit(DensityRecording(counts, times, line))
    assert model.report.converged
    assert model.coefficients == pytest.approx({"v": speed, "d": mixing}, rel=1e-2)


def test_learns_from_several_maps_together() -> None:
    """Each recording alone leaves one coefficient open; together they settle both."""
    axes = [DensityAxis("x", 30, 0, 3)]
    terms = [Drift("x", "slope", "tilt"), Drift("x", "wind"), Diffusion("x", 0.02)]
    truth = DensityModel(terms, coefficients={"slope": 0.3, "wind": 0.2})
    begin = torch.zeros(30)
    begin[8:14] = 1
    recordings = []
    for tilt in (0.0, 1.0):
        grid = DensityGrid(axes, fields={"tilt": tilt})
        counts = 1e5 * truth.predict(begin, [0.0, 1.0, 2.0], grid)
        recordings.append(DensityRecording(counts, [0.0, 1.0, 2.0], grid))
    with pytest.warns(DensityFitWarning, match="do not determine slope, wind"):
        alone = DensityModel(terms).fit(recordings[1])
    assert set(alone.report.undetermined) == {"slope", "wind"}
    assert alone.report.standard_errors["slope"] == math.inf
    assert math.isnan(float(alone.report.covariance[0, 0]))
    together = DensityModel(terms).fit(recordings)
    assert together.coefficients == pytest.approx({"slope": 0.3, "wind": 0.2}, rel=1e-3)
    assert together.report.undetermined == ()


def test_coefficient_without_any_effect_is_reported() -> None:
    grid = _street()
    recording = DensityRecording(_expected_counts(grid).sum(-1), TIMES, grid, axes="x")
    terms = [*TERMS, Drift("x", "nothing", 0.0)]
    with pytest.warns(DensityFitWarning, match="do not determine nothing"):
        model = DensityModel(terms).fit(recording)
    assert model.coefficients["speed"] == pytest.approx(0.8, rel=0.02)
    assert math.isfinite(model.report.standard_errors["speed"])


@pytest.mark.slow
@pytest.mark.parametrize("case", ["hidden", "seen", "missed", "badly started"])
def test_standard_errors_match_the_scatter_of_repeated_experiments(case: str) -> None:
    """Counting the same people again and again is not new evidence."""
    grid, repetitions, people = _street(), 60, 400
    x, way = _walk(repetitions * people, seed=11)
    rng = torch.Generator().manual_seed(3)
    if case == "missed":  # 4 of 10 are overlooked every time
        x = torch.where(torch.rand(x.shape, generator=rng) < 0.4, math.nan, x)
    if case == "badly started":  # 3 of 4 are overlooked, but only at first
        first = torch.rand(x.shape[1], generator=rng) < 0.75
        x[0] = torch.where(first, math.nan, x[0])
    estimates, errors, ratios = [], [], []
    for number in range(repetitions):
        group = slice(number * people, (number + 1) * people)
        places = {"x": x[:, group]}
        if case == "seen":
            places["way"] = way[:, group]
        recording = DensityRecording(
            grid.count(places), TIMES, grid, axes=list(places), population=people
        )
        model = DensityModel(TERMS).fit(recording, initial=TRUE, check_grid=False)
        assert model.report.converged
        estimates.append(list(model.coefficients.values()))
        errors.append(list(model.report.standard_errors.values()))
        ratios.append(model.goodness_of_fit(recording).ratio)
    ratio = (
        torch.tensor(estimates).std(0) / torch.tensor(errors).square().mean(0) ** 0.5
    )
    assert bool(((ratio > 0.75) & (ratio < 1.25)).all()), ratio
    assert 0.75 < sum(ratios) / len(ratios) < 1.2


def test_the_share_of_overlooked_individuals_shows_in_the_totals() -> None:
    grid = _street()
    x, _ = _walk(20_000, seed=2)
    rng = torch.Generator().manual_seed(4)
    some = torch.where(torch.rand(x.shape, generator=rng) < 0.5, math.nan, x)
    counts = grid.count({"x": some})
    known = DensityRecording(counts, TIMES, grid, axes=["x"], population=20_000)
    guessed = DensityRecording(counts, TIMES, grid, axes=["x"])
    everybody = DensityRecording(grid.count({"x": x}), TIMES, grid, axes=["x"])
    seen = [1.0] * 6
    assert detection(known, seen)[1] == pytest.approx([0.5] * 6, abs=0.02)
    assert max(detection(guessed, seen)[1]) < 0.95
    assert detection(everybody, seen) == (20_000, [1.0] * 6)
    errors = [
        DensityModel(TERMS).fit(one, initial=TRUE).report.standard_errors["wind"]
        for one in (known, everybody)
    ]
    assert errors[0] > 1.2 * errors[1]
    for wrong in (100, math.inf, math.nan):
        with pytest.raises(ValueError, match="at least the largest total"):
            DensityRecording(counts, TIMES, grid, axes=["x"], population=wrong)


def test_report_says_how_much_the_grid_matters(crowd) -> None:
    """The expected change has the right sign and about the size of the true error."""
    expected = []
    for cells in (16, 24, 40):
        grid = _street(cells)
        counts = grid.count({"x": crowd[0]})
        recording = DensityRecording(counts, TIMES, grid, axes=["x"])
        report = DensityModel(TERMS).fit(recording).report
        expected.append(report.grid_shifts["turn"])
        assert 0.2 < expected[-1] / (0.7 - report.coefficients["turn"]) < 1.5
    assert expected[0] > 5 * report.standard_errors["turn"]
    assert expected[0] > expected[1] > expected[2]
    assert "with half as wide cells" in str(report)
    again = DensityModel(TERMS).fit(recording, initial=TRUE, check_grid=False)
    assert math.isnan(again.report.grid_shifts["turn"])


def test_finer_grid_with_fields_given_as_numbers() -> None:
    """Numbers keep the value of the old cell; functions use the new centers."""
    x = torch.arange(20, dtype=DOUBLE)
    grid = DensityGrid(
        [DensityAxis("x", 20), DensityAxis.categories("kind", ["a", "b"])],
        fields={"slope": ("x", x / 20), "height": lambda s: s["x"] ** 2},
        blocked=("x", 1.0 * (x == 19)),
    )
    halved = HalvedGrid(grid)
    assert halved.shape == (40, 2)
    assert torch.equal(halved.evaluate("slope")[:, 0], (x / 20).repeat_interleave(2))
    centers = halved.states["x"].reshape(-1)
    assert torch.equal(halved.evaluate("height")[:, 1], centers**2)
    assert torch.equal(halved.free[:, 0], (x < 19).repeat_interleave(2))
    fixed = torch.arange(40, dtype=DOUBLE).reshape(20, 2)
    assert torch.equal(halved.evaluate(lambda s: fixed)[::2], fixed)


def test_fit_on_a_grid_with_a_single_cell_along_one_axis() -> None:
    line = DensityGrid([DensityAxis("y", 1), DensityAxis("x", 20)])
    truth = DensityModel([Diffusion("x", 0.01)])
    begin = torch.zeros(1, 20)
    begin[0, 5:8] = 1
    recording = DensityRecording(
        1e4 * truth.predict(begin, [0.0, 1.0, 2.0], line), [0, 1, 2], line
    )
    model = DensityModel([Diffusion("x", "d"), Drift("y", 1.0)]).fit(recording)
    assert model.coefficients["d"] == pytest.approx(0.01, rel=1e-3)
    assert model.goodness_of_fit(recording).ratio < 1e-6


def test_fast_motion_on_a_ring_is_not_taken_for_an_even_spread() -> None:
    """From a poor first guess all individuals are spread evenly at once."""
    rng = torch.Generator().manual_seed(11)
    ring = DensityGrid([DensityAxis("x", 24, periodic=True)])
    x = 0.5 + 0.1 * (2 * torch.rand(20_000, generator=rng, dtype=DOUBLE) - 1)
    path = [x]
    for _ in range(4):
        noise = torch.randn(len(x), generator=rng, dtype=DOUBLE)
        x = x - 0.165 / 4 + (2 * 0.0034 / 4) ** 0.5 * noise
        path.append(x)
    counts = ring.count({"x": torch.stack(path)})
    recording = DensityRecording(counts, torch.linspace(0, 1, 5), ring)
    model = DensityModel([Drift("x", "v"), Diffusion("x", "d")]).fit(recording)
    assert model.coefficients["v"] == pytest.approx(-0.165, abs=0.003)
    assert model.coefficients["d"] == pytest.approx(0.0034, rel=0.1)


def test_several_unknown_coefficients_from_a_poor_first_guess() -> None:
    """Everything the model needs has to be found: scales, a sign, and a mirror."""
    grid = DensityGrid(
        [DensityAxis("x", 42), DensityAxis.categories("way", ["right", "left"])]
    )
    terms = [
        Drift("x", "speed", _heading),
        Switch("way", "right", "left", "turn"),
        Switch("way", "left", "right", "turn"),
        Drift("x", "wind"),
        Drift("x", "pull", lambda s: 0.5 - s["x"]),
        Diffusion("x", "d"),
    ]
    true = {"speed": 0.4, "turn": 1.0, "wind": -0.6, "pull": 2.2, "d": 0.0065}
    truth = DensityModel(terms, coefficients=true)
    begin = ((grid.states["x"] - 0.6).abs() < 0.1).double().expand(grid.shape)
    times = torch.linspace(0, 1, 6, dtype=DOUBLE)
    counts = 1e4 * grid.observe(truth.predict(begin, times, grid), ["x"])
    recording = DensityRecording(counts, times, grid, axes=["x"])
    model = DensityModel(terms).fit(recording)
    assert model.report.converged
    assert model.log_likelihood(recording) == pytest.approx(
        truth.log_likelihood(recording), abs=1e-5
    )
    found = dict(model.coefficients)
    found["speed"] = abs(found["speed"])  # the counts cannot tell left from right
    assert found == pytest.approx(true, rel=0.05)


@pytest.mark.parametrize("mixing", [0.03, 0.3, 1.0, 3.0])
def test_diffusion_that_spreads_a_crowd_over_the_whole_axis(mixing: float) -> None:
    """The search must not stop because such forecasts cost more."""
    line = DensityGrid([DensityAxis("x", 100, 0, 10)])
    begin = torch.zeros(100)
    begin[10:20] = 1
    times = torch.linspace(0, 10, 6, dtype=DOUBLE)
    truth = DensityModel([Diffusion("x", mixing)])
    recording = DensityRecording(1e4 * truth.predict(begin, times, line), times, line)
    model = DensityModel([Diffusion("x", "d")]).fit(recording)
    assert model.report.converged
    assert model.coefficients["d"] == pytest.approx(mixing, rel=1e-3)


@pytest.mark.parametrize("factor", [0.1, 0.9, 3.0])
def test_a_first_guess_does_not_limit_the_search(factor: float) -> None:
    """Also if the forecast at the maximum costs far more than at the first guess."""
    line = DensityGrid([DensityAxis("x", 100, 0, 10)])
    begin = torch.zeros(100)
    begin[45:55] = 1
    times = torch.linspace(0, 10, 11, dtype=DOUBLE)
    truth = DensityModel([Drift("x", 0.2), Diffusion("x", 1.0)])
    recording = DensityRecording(1e4 * truth.predict(begin, times, line), times, line)
    initial = {"v": 0.2 * factor, "d": factor}
    model = DensityModel([Drift("x", "v"), Diffusion("x", "d")])
    model.fit(recording, initial=initial)
    assert model.report.converged
    assert model.coefficients == pytest.approx({"v": 0.2, "d": 1.0}, rel=1e-3)
    assert model.report.standard_errors["d"] < 0.1


def test_a_long_recording_of_a_crowd_that_spread_long_ago() -> None:
    """What counts is how far individuals get between two snapshots."""
    hall = DensityGrid([DensityAxis("x", 20, 0, 10)])
    begin = torch.zeros(20)
    begin[:3] = 1
    times = torch.linspace(0, 60, 61, dtype=DOUBLE)
    truth = DensityModel([Diffusion("x", 1.5)])
    recording = DensityRecording(2e3 * truth.predict(begin, times, hall), times, hall)
    model = DensityModel([Diffusion("x", "d")]).fit(recording)
    assert model.report.converged
    assert model.coefficients["d"] == pytest.approx(1.5, rel=1e-3)


def test_far_out_results_return_to_an_ordinary_size(monkeypatch) -> None:
    """Otherwise a long recording lets the search wander to extreme values."""
    looked, searches = [], []
    look, run = _fit.Search.look_around, _fit.Search.run

    def spy(self, start, snapshots, *others, **options):
        looked.append(float((start - self.typical_for(snapshots)).abs().max()))
        return look(self, start, snapshots, *others, **options)

    def remember(self):
        searches.append(self)
        return run(self)

    monkeypatch.setattr(_fit.Search, "look_around", spy)
    monkeypatch.setattr(_fit.Search, "run", remember)
    line = DensityGrid([DensityAxis("x", 20)])
    begin = torch.zeros(20)
    begin[10] = 1
    times = torch.arange(31.0)
    truth = DensityModel([Diffusion("x", 1e-3)])
    recording = DensityRecording(1e3 * truth.predict(begin, times, line), times, line)
    DensityModel([Diffusion("x", "d")]).fit(recording, check_grid=False)
    far = searches[0].typical_for(1) + 50
    result = searches[0].climb(far, 30)
    assert float(result.parameters.exp()) == pytest.approx(1e-3, rel=0.01)
    assert max(looked) <= math.log(_fit._ROOM) + 1e-9


def test_a_search_that_is_already_there_has_not_been_stopped(monkeypatch) -> None:
    """The last, negligible step would be too expensive, but it does not matter."""
    line = DensityGrid([DensityAxis("x", 50)])
    begin = torch.zeros(50)
    begin[20:30] = 1
    truth = DensityModel([Diffusion("x", 0.01)])
    counts = 1e3 * truth.predict(begin, [0.0, 1.0, 2.0], line)
    recording = DensityRecording(counts, [0, 1, 2], line)
    model = DensityModel([Diffusion("x", "d")])
    first = model.fit(recording, tolerance=1e-6).report
    error = first.standard_errors["d"]
    nearly = {"d": model.coefficients["d"] - 0.005 * error}
    costs = itertools.count(1)  # every step costs more than the last
    monkeypatch.setattr(_fit.Search, "allowed", lambda *_: 0.0)
    monkeypatch.setattr(_fit, "_cost", lambda *_: next(costs))
    again = model.fit(recording, initial=nearly, tolerance=1e-3).report
    assert again.converged
    assert again.coefficients["d"] == pytest.approx(nearly["d"], rel=1e-9)
    assert again.standard_errors["d"] == pytest.approx(error, rel=0.01)


def test_standard_errors_if_a_given_start_was_partly_watched() -> None:
    """The unwatched half is not overlooked: nobody could see it."""
    line = DensityGrid([DensityAxis("x", 40, 0, 10)])
    begin = torch.zeros(40)
    begin[10:30] = 1
    times = torch.arange(6.0)
    truth = DensityModel([Diffusion("x", 0.3)])
    everybody = 1e3 * truth.predict(begin, times, line)
    partly = everybody.clone()
    partly[0, :20] = math.nan
    errors = []
    for counts, options in (
        (everybody, {}),
        (partly, {}),
        (partly, {"population": 1000}),
    ):
        recording = DensityRecording(counts, times, line, start=begin, **options)
        model = DensityModel([Diffusion("x", "d")]).fit(recording, check_grid=False)
        errors.append(model.report.standard_errors["d"])
    assert errors[1:] == pytest.approx(errors[:1] * 2, rel=0.02)


@pytest.mark.parametrize("complete", [False, True])
def test_starting_cells_that_close_later(complete: bool) -> None:
    """The first snapshot belongs to the first grid, not to the last."""
    axis = DensityAxis("x", 50, 0, 10)
    opened = DensityGrid([axis])
    closed = DensityGrid([axis], blocked=lambda s: s["x"] < 2)
    begin = torch.zeros(50)
    begin[2:9] = 1
    times = torch.arange(9.0)
    truth = DensityModel([Drift("x", 0.8), Diffusion("x", 0.05)])
    reports = []
    for grids in ([opened] * 8, [opened] * 7 + [closed]):
        counts = 1e3 * truth.predict(begin, times, grids)
        counts[-1, 10] += counts[-1, :10].sum()
        counts[-1, :10] = 0
        options = {}
        if complete:
            options = {"start": begin, "population": 1e3, "complete": True}
            counts[0, :10] = math.nan
        recording = DensityRecording(counts, times, grids, **options)
        share = _fit.seen_share(recording, 0, begin.double() / 7)
        assert share == pytest.approx(float(not complete), abs=1e-12)
        model = DensityModel([Drift("x", "v"), Diffusion("x", "d")])
        reports.append(model.fit(recording, check_grid=False).report)
    for report in reports:
        assert report.coefficients == pytest.approx({"v": 0.8, "d": 0.05}, rel=0.01)
        assert report.standard_errors == pytest.approx(
            reports[0].standard_errors, rel=0.05
        )


def test_complete_counts_that_are_not_whole_numbers() -> None:
    """Rounding errors in the totals are not missing individuals."""
    line = DensityGrid([DensityAxis("x", 50, 0, 10)])
    begin = torch.zeros(50)
    begin[5:15] = 1
    times = torch.arange(9.0)
    truth = DensityModel([Drift("x", 0.7), Diffusion("x", 0.08)])
    counts = 700 / 3 * truth.predict(begin, times, line)
    recording = DensityRecording(counts, times, line, complete=True)
    assert max(float(recording.view(one).counts[-1]) for one in range(9)) == 0
    model = DensityModel([Drift("x", "v"), Diffusion("x", "d")])
    model.fit(recording, check_grid=False)
    assert model.coefficients == pytest.approx({"v": 0.7, "d": 0.08}, rel=0.01)
    assert math.isfinite(model.report.log_likelihood)


def test_the_speed_is_positive_if_nobody_sees_the_heading(monkeypatch) -> None:
    """Also if the search ended at the mirror image, with slightly other time steps."""
    prefer = _fit.Search.positive_side

    def mirrored(self, solution):
        found = solution.parameters.clone()
        found[0] = -found[0].abs()
        value = solution.evaluation.value * (1 + 1e-6)
        rough = replace(solution.evaluation, value=value)
        return prefer(self, replace(solution, parameters=found, evaluation=rough))

    monkeypatch.setattr(_fit.Search, "positive_side", mirrored)
    line = DensityGrid([DensityAxis("x", 20), DensityAxis.angle("h", 4)])
    begin = torch.zeros(20)
    begin[8:12] = 1
    terms = [Drift("x", "v", lambda s: torch.cos(s["h"])), Diffusion("h", "turn")]
    truth = DensityModel(terms, coefficients={"v": 0.2, "turn": 0.5})
    start = DensityRecording(begin[None], [0.0], line, axes=["x"])
    path = line.observe(truth.predict(start, [0.0, 0.5, 1.0]), ["x"])
    recording = DensityRecording(1e4 * path, [0.0, 0.5, 1.0], line, axes=["x"])
    model = DensityModel(terms).fit(recording, check_grid=False)
    assert model.coefficients["v"] == pytest.approx(0.2, rel=0.01)


def test_two_speeds_on_a_patchy_map() -> None:
    """An unaided search ends where one that starts from the truth does."""
    patches = torch.sin(1.3 * torch.arange(12))[:, None]
    patches = 1.0 * (patches + torch.cos(1.1 * torch.arange(12)) > 0.2)
    field = DensityGrid(
        [
            DensityAxis("x", 12, 0, 6),
            DensityAxis("y", 12, 0, 6),
            DensityAxis.angle("heading", 8),
        ],
        fields={"woods": (("x", "y"), patches)},
    )

    def terms(name, ground):
        return [
            Drift("x", name, lambda s: ground(s) * torch.cos(s["heading"])),
            Drift("y", name, lambda s: ground(s) * torch.sin(s["heading"])),
        ]

    walk = [
        *terms("open", lambda s: 1 - s["woods"]),
        *terms("inside", lambda s: s["woods"]),
        Diffusion("heading", "wander"),
    ]
    true = {"open": 2.0, "inside": 0.6, "wander": 1.5}
    begin = torch.zeros(field.shape)
    begin[3:8, 3:8] = 1
    times = 0.3 * torch.arange(7)
    shares = DensityModel(walk, coefficients=true).predict(begin, times, field)
    counts = 3000 * field.observe(shares, ["x", "y"])
    recording = DensityRecording(counts, times, field, axes=["x", "y"])
    model = DensityModel(walk).fit(recording, check_grid=False)
    assert model.coefficients == pytest.approx(true, rel=0.02)


def test_score_is_the_derivative_of_the_likelihood() -> None:
    grid = _street()
    counts = _expected_counts(grid, 1e3).sum(-1)
    counts[2, 3] = math.nan
    model = DensityModel(TERMS, background=1e-3)
    prepared = model._prepare([DensityRecording(counts, TIMES, grid, axes=["x"])])
    parameters = torch.tensor([0.5, -0.1, math.log(0.4)], dtype=DOUBLE)
    score = evaluate(prepared, parameters, 1e-3).score
    for position in range(3):
        ends = []
        for sign in (1, -1):
            moved = parameters.clone()
            moved[position] += sign * 1e-5
            ends.append(evaluate(prepared, moved, 1e-3, slopes=False).value)
        assert float(score[position]) == pytest.approx(
            (ends[0] - ends[1]) / 2e-5, rel=1e-4
        )


def test_cells_that_nobody_watched_are_left_out() -> None:
    grid = _street()
    counts = _expected_counts(grid).sum(-1)
    counts[1:, 14:] = math.nan
    recording = DensityRecording(counts, TIMES, grid, axes=["x"])
    model = DensityModel(TERMS).fit(recording)
    assert model.coefficients == pytest.approx(TRUE, rel=0.03)
    wrong = torch.where(torch.isnan(counts), 0.0, counts)
    misread = DensityRecording(wrong, TIMES, grid, axes=["x"])
    assert DensityModel(TERMS).fit(misread).coefficients["speed"] < 0.6


def test_a_forecast_carries_over_to_a_finer_grid() -> None:
    coarse, fine = _street(24), _street(96)
    truth = DensityModel(
        [*TERMS[:2], Diffusion("x", 0.3), *TERMS[3:]], coefficients=TRUE
    )
    begin = _start(fine)
    on_fine = truth.predict(begin, TIMES, fine).reshape(6, 24, 4, 2).sum(2)
    on_coarse = truth.predict(begin.reshape(24, 4, 2).sum(1), TIMES, coarse)
    assert float(misplaced_share(on_fine, on_coarse, dimensions=2).max()) < 0.015


def test_one_impossible_individual_does_not_rule_out_the_model() -> None:
    rooms = DensityGrid(
        [DensityAxis("x", 9)], blocked=lambda s: (s["x"] > 0.4) & (s["x"] < 0.6)
    )
    truth = DensityModel([Diffusion("x", 0.02)])
    begin = torch.zeros(9)
    begin[0] = 1
    counts = 1e4 * truth.predict(begin, [0.0, 0.5, 1.0], rooms)
    counts[1, 8] = 1  # behind the wall
    recording = DensityRecording(counts, [0.0, 0.5, 1.0], rooms)
    model = DensityModel([Diffusion("x", "d")]).fit(recording)
    assert model.coefficients["d"] == pytest.approx(0.02, rel=1e-3)


def test_goodness_of_fit_tells_a_wrong_model_from_a_right_one() -> None:
    grid = _street(48)
    truth = DensityModel(TERMS, coefficients=TRUE)
    x, _ = _walk(40_000, seed=5)
    results = []
    for number in range(20):
        group = x[:, 2000 * number : 2000 * (number + 1)]
        recording = DensityRecording(grid.count({"x": group}), TIMES, grid, axes=["x"])
        results.append(truth.goodness_of_fit(recording))
    # On average the ratio is 1, for all snapshots together and for each.
    assert sum(one.ratio for one in results) / 20 == pytest.approx(1.0, abs=0.2)
    ratios = torch.stack([one.ratios for one in results]).mean(0)
    assert ratios.shape == (5,)
    assert bool(((ratios > 0.6) & (ratios < 1.6)).all())
    assert bool((results[0].expected <= 7).all())
    slower = DensityModel(TERMS, coefficients=TRUE | {"speed": 0.7})
    assert slower.goodness_of_fit(recording).ratio > 3
    wrong = DensityModel([Diffusion("x", "d")]).fit(recording)
    assert wrong.goodness_of_fit(recording).ratio > 5
    likelihoods = [model.log_likelihood(recording) for model in (wrong, truth)]
    assert likelihoods[0] < likelihoods[1]
    assert likelihoods[0] == pytest.approx(wrong.report.log_likelihood)


def test_goodness_of_fit_tells_a_coarse_grid_from_a_wrong_model(crowd) -> None:
    x = crowd[0][:, :30_000]
    grid = _street(12)
    recording = DensityRecording(grid.count({"x": x}), TIMES, grid, axes=["x"])
    right = DensityModel(TERMS, coefficients=TRUE).goodness_of_fit(recording)
    assert right.ratio > 5
    assert 0.4 * (right.ratio - 1) < right.grid_ratio <= right.ratio - 1
    fine = _street(96)
    recording = DensityRecording(fine.count({"x": x}), TIMES, fine, axes=["x"])
    slower = DensityModel(TERMS, coefficients=TRUE | {"speed": 0.7})
    wrong = slower.goodness_of_fit(recording)
    assert wrong.ratio > 20
    assert wrong.grid_ratio < 0.2 * wrong.ratio
    fast = slower.goodness_of_fit(recording, check_grid=False)
    assert math.isnan(fast.grid_ratio)
    assert fast.ratio == pytest.approx(wrong.ratio)


@pytest.mark.parametrize("snapshots", [4, 30])
def test_error_of_a_rate_that_was_never_seen(snapshots: int) -> None:
    """Looking again and again at people who never change says little more."""
    kinds = DensityGrid([DensityAxis.categories("kind", ["a", "b"])])
    counts = torch.tensor([[1000.0, 0.0]]).repeat(snapshots + 1, 1)
    times = torch.linspace(0, 10, snapshots + 1, dtype=DOUBLE)
    model = DensityModel([Switch("kind", "a", "b", "rate")])
    report = model.fit(DensityRecording(counts, times, kinds)).report
    assert report.coefficients["rate"] < 1e-5
    # One change among 1000 people in 10 time units would be a rate of 1e-4.
    assert 4e-5 < report.standard_errors["rate"] < 1.2e-4
    assert report.undetermined == ()


def test_goodness_of_fit_with_a_given_start() -> None:
    """Then nobody's starting cell is known, and chi-square is the usual one."""
    line = DensityGrid([DensityAxis("x", 12)])
    model = DensityModel([Diffusion("x", 0.02)])
    begin = torch.arange(1.0, 13)
    shares = model.predict(begin, [0.0, 1.0], line)
    rng = torch.Generator().manual_seed(0)
    ratios = []
    for _ in range(100):
        drawn = torch.multinomial(shares[1], 500, replacement=True, generator=rng)
        counts = torch.stack([500 * shares[0], torch.bincount(drawn, minlength=12)])
        recording = DensityRecording(counts, [0.0, 1.0], line, start=begin)
        result = model.goodness_of_fit(recording, blocks=12)
        assert float(result.expected[0]) == pytest.approx(11.0)
        ratios.append(result.ratio)
    assert sum(ratios) / 100 == pytest.approx(1.0, abs=0.15)


def test_goodness_of_fit_when_everybody_is_somewhere_else() -> None:
    line = DensityGrid([DensityAxis("x", 40)])
    counts = torch.zeros(2, 40)
    counts[0, 5] = counts[1, 25] = 100
    recording = DensityRecording(counts, [0.0, 1.0], line)
    backward = DensityModel([Drift("x", -0.5), Diffusion("x", 1e-3)])
    assert backward.goodness_of_fit(recording).ratio > 1e3
    assert backward.log_likelihood(recording) < -10
    with pytest.raises(ValueError, match="between 0 and 1"):
        DensityModel([Drift("x", -0.5)], background=0)


def test_goodness_of_fit_without_individuals() -> None:
    grid = _street()
    counts = _expected_counts(grid, 1.0).sum(-1)
    counts[1:] = 0
    model = DensityModel(TERMS, coefficients=TRUE)
    recording = DensityRecording(counts, TIMES, grid, axes=["x"])
    result = model.goodness_of_fit(recording)
    assert math.isnan(result.ratio)
    assert bool(torch.isnan(result.ratios).all())
    with pytest.raises(ValueError, match="must be positive"):
        model.goodness_of_fit(recording, blocks=0)


def test_start_weights_place_hidden_properties() -> None:
    grid = _street()
    counts = _expected_counts(grid).sum(-1)
    recording = DensityRecording(
        counts, TIMES, grid, axes=["x"], start_weights=lambda s: s.where(way="right")
    )
    assert float(recording.start[:, 0].sum()) == 0
    assert float(recording.start.sum()) == pytest.approx(1.0)
    even = DensityRecording(counts, TIMES, grid, axes=["x"])
    assert torch.allclose(even.start[:, 0], even.start[:, 1])


def test_merged_counts_and_given_start() -> None:
    grid = _street()
    counts = _expected_counts(grid).sum(-1).reshape(6, 8, 3).sum(-1)
    recording = DensityRecording(
        counts,
        TIMES,
        grid,
        axes=["x"],
        groups={"x": torch.arange(24) // 3},
        start=5 * _start(grid),
    )
    assert float(recording.start.sum()) == pytest.approx(1.0)
    model = DensityModel(TERMS).fit(recording)
    assert model.coefficients == pytest.approx(TRUE, rel=0.03)
    assert "6 snapshots from 0 to 3, counts over x" in repr(recording)


@pytest.mark.parametrize(
    ("change", "options", "message"),
    [
        (lambda c: c[:, :5], {}, "counts must have shape"),
        (lambda c: -c, {}, "finite and not negative"),
        (lambda c: c * math.inf, {}, "finite and not negative"),
        (lambda c: c * 0, {}, "must contain individuals"),
        (
            lambda c: c.index_fill(1, torch.tensor([2]), math.nan),
            {},
            "give the density",
        ),
        (lambda c: c, {"start_weights": 0.0}, "leave no state"),
        (lambda c: c, {"start_weights": -1.0}, "must not be negative"),
        (
            lambda c: c,
            {"start": torch.ones(24, 2), "start_weights": 1.0},
            "either start or start_weights",
        ),
    ],
)
def test_recording_rejects_invalid_counts(change, options: dict, message: str) -> None:
    grid = _street()
    counts = change(_expected_counts(grid).sum(-1))
    with pytest.raises(ValueError, match=message):
        DensityRecording(counts, TIMES, grid, axes=["x"], **options)


def test_recording_rejects_individuals_in_walls() -> None:
    line = DensityGrid([DensityAxis("x", 3)], blocked=lambda s: s["x"] > 0.9)
    DensityRecording(torch.tensor([[1, 1, 0], [1, 1, 0]]), [0, 1], line)
    line = DensityGrid([DensityAxis("x", 3)], blocked=lambda s: s["x"] > 0.6)
    with pytest.raises(ValueError, match="2 individuals were counted in blocked cells"):
        DensityRecording(torch.tensor([[1, 1, 0], [0, 0, 2]]), [0, 1], line)


def test_fit_rejects_what_it_cannot_do() -> None:
    grid = _street()
    counts = _expected_counts(grid).sum(-1)
    recording = DensityRecording(counts, TIMES, grid, axes=["x"])
    with pytest.raises(ValueError, match="at least one recording"):
        DensityModel(TERMS).fit([])
    with pytest.raises(ValueError, match="nothing to fit"):
        DensityModel([Drift("x", 1.0)]).fit(recording)
    with pytest.raises(ValueError, match="must be named"):
        DensityModel(TERMS).fit(recording, initial={"pace": 1.0})
    with pytest.raises(ValueError, match="'turn' must be positive"):
        DensityModel(TERMS).fit(recording, initial={"turn": -1.0})
    counts = counts.clone()
    counts[1:] = 0
    empty = DensityRecording(counts, TIMES, grid, axes=["x"])
    with pytest.raises(ValueError, match="no counts after the first"):
        DensityModel(TERMS).fit(empty)
    with pytest.raises(ValueError, match="no counts after the first"):
        DensityModel(TERMS, coefficients=TRUE).log_likelihood(empty)


def test_fit_warns_when_it_stops_early() -> None:
    grid = _street()
    recording = DensityRecording(
        _expected_counts(grid).sum(-1), TIMES, grid, axes=["x"]
    )
    with pytest.warns(DensityFitWarning, match="stopped after 1 iterations"):
        model = DensityModel(TERMS).fit(recording, max_iterations=1)
    assert not model.report.converged


def test_a_single_snapshot_starts_a_forecast() -> None:
    grid = _street()
    counts = _expected_counts(grid).sum(-1)
    now = DensityRecording(counts[2:3], TIMES[2:3], grid, axes=["x"])
    assert now.durations == []
    model = DensityModel(TERMS, coefficients=TRUE)
    path = model.predict(now, [0.7, 2.0])
    assert torch.allclose(path, model.predict(now.start, [0.0, 1.3], grid))
    with pytest.raises(ValueError, match="recording starts at time 0.7"):
        model.predict(now, [0.0, 1.3])
    with pytest.raises(ValueError, match="no counts after the first"):
        DensityModel(TERMS).fit(now)


def test_cells_that_need_not_be_watched_at_first() -> None:
    """Nobody has left yet, so nobody has to count those who left."""
    grid = DensityGrid(
        [DensityAxis("x", 20), DensityAxis.categories("status", ["inside", "gone"])]
    )
    terms = [
        Drift("x", 0.4, lambda s: s.where(status="inside")),
        Diffusion("x", 0.02, lambda s: s.where(status="inside")),
        Switch("status", "inside", "gone", "leave", lambda s: 1.0 * (s["x"] > 0.9)),
    ]
    truth = DensityModel(terms, coefficients={"leave": 3.0})
    begin = torch.zeros(grid.shape)
    begin[2:6, 0] = 1
    counts = 1e4 * truth.predict(begin, [0.0, 1.0, 2.0, 3.0], grid)
    counts[:, :, 1] = math.nan
    recording = DensityRecording(
        counts,
        [0.0, 1.0, 2.0, 3.0],
        grid,
        start_weights=lambda s: s.where(status="inside"),
    )
    model = DensityModel(terms).fit(recording)
    # Only the shape of the crowd that is left tells how fast it leaves.
    assert model.coefficients["leave"] == pytest.approx(3.0, rel=0.02)
    with pytest.raises(ValueError, match="not watched in the first snapshot"):
        DensityRecording(counts, [0.0, 1.0, 2.0, 3.0], grid)


def test_totals_tell_how_fast_individuals_leave_if_everybody_is_counted() -> None:
    """The same rate everywhere changes no shares, only the totals."""
    pond = DensityGrid(
        [DensityAxis("x", 10), DensityAxis.categories("state", ["here", "gone"])]
    )
    terms = [
        Diffusion("x", "mixing", lambda s: s.where(state="here")),
        Switch("state", "here", "gone", "leaving"),
    ]
    true = {"mixing": 0.02, "leaving": 0.3}
    begin = torch.zeros(pond.shape)
    begin[:3, 0] = 1
    times = [0.0, 1.0, 2.0, 4.0]
    counts = 3000 * DensityModel(terms, coefficients=true).predict(begin, times, pond)
    counts[..., 1] = math.nan

    def recording(**options) -> DensityRecording:
        here = {"start_weights": lambda s: s.where(state="here")}
        return DensityRecording(counts, times, pond, **here, **options)

    with pytest.warns(DensityFitWarning, match="do not determine leaving"):
        DensityModel(terms).fit(recording())
    everybody = recording(complete=True)
    model = DensityModel(terms).fit(everybody)
    assert model.coefficients == pytest.approx(true, rel=1e-3)
    # 3000 individuals, of whom 1 - exp(-0.3 * 4) leave: about 1 / sqrt(2100) of 0.3.
    assert model.report.standard_errors["leaving"] == pytest.approx(0.0066, rel=0.15)
    assert model.goodness_of_fit(everybody).ratio < 1e-6
    slower = DensityModel(terms, coefficients=true | {"leaving": 0.2})
    assert slower.goodness_of_fit(everybody).ratio > 20
    assert slower.goodness_of_fit(recording()).ratio < 1
    with pytest.raises(ValueError, match="more individuals than there were"):
        recording(complete=True, population=3000).counts.flip(0)
        DensityRecording(
            counts.flip(0),
            times,
            pond,
            complete=True,
            start_weights=lambda s: s.where(state="here"),
        )
    full = torch.nan_to_num(counts)
    with pytest.raises(ValueError, match="individuals are missing in snapshot 1"):
        DensityRecording(full, times, pond, complete=True)


def test_complete_counts_have_to_agree_with_the_start() -> None:
    line = DensityGrid([DensityAxis("x", 10)])
    truth = DensityModel([Diffusion("x", 0.01)])
    begin = torch.zeros(10)
    begin[2:8] = 1
    counts = 600 * truth.predict(begin, [0.0, 1.0, 2.0], line)
    counts[:, 5:] = math.nan  # nobody watches the right half
    options = {"start": begin, "complete": True}
    recording = DensityRecording(counts, [0, 1, 2], line, population=600, **options)
    model = DensityModel([Diffusion("x", "d")]).fit(recording)
    assert model.coefficients["d"] == pytest.approx(0.01, rel=1e-3)
    DensityRecording(counts, [0, 1, 2], line, population=610, **options)
    for population in (900, 400):
        with pytest.raises(ValueError, match="the first snapshot shows 300 indiv"):
            DensityRecording(counts, [0, 1, 2], line, population=population, **options)
    with pytest.raises(ValueError, match="pass the population"):
        DensityRecording(counts, [0, 1, 2], line, **options)


def test_one_counter_per_room() -> None:
    """Rooms of any shape, each with a single number of people."""
    house = DensityGrid([DensityAxis("x", 6), DensityAxis("y", 4)])
    room = torch.zeros(6, 4, dtype=torch.long)
    room[3:] = 1
    room[4:, 2:] = 2
    groups = {("x", "y"): room}
    model = DensityModel([Diffusion("x", "d"), Diffusion("y", "d")])
    truth = DensityModel(model.terms, coefficients={"d": 0.05})
    begin = torch.zeros(6, 4)
    begin[room == 0] = 1
    times = [0.0, 0.5, 1.0, 2.0]
    shares = house.observe(
        truth.predict(begin, times, house), ["x", "y"], groups=groups
    )
    assert shares.shape == (4, 3)
    recording = DensityRecording(
        1000 * shares, times, house, axes=["x", "y"], groups=groups
    )
    model.fit(recording)
    assert model.coefficients["d"] == pytest.approx(0.05, rel=1e-3)
    assert model.goodness_of_fit(recording).ratio < 1e-6
    swapped = house.observe(shares.new_ones(6, 4), ["y", "x"], groups={"y": [0] * 4})
    assert swapped.shape == (1, 6)
    with pytest.raises(ValueError, match="not observed axes in this order"):
        house.observe(torch.ones(6, 4), ["y", "x"], groups=groups)
    with pytest.raises(ValueError, match="6 by 4 integers"):
        house.observe(torch.ones(6, 4), ["x", "y"], groups={("x", "y"): room.T})


def test_a_snapshot_in_which_nobody_was_seen() -> None:
    """Counts of zero everywhere say as little about the places as no counts."""
    line = DensityGrid([DensityAxis("x", 20, 0, 2)])
    begin = torch.zeros(20)
    begin[3:6] = 1
    times = 0.3 * torch.arange(5.0)
    truth = DensityModel([Drift("x", 0.8), Diffusion("x", 0.03)])
    reports = []
    for value in (0.0, math.nan):
        counts = 1e4 * truth.predict(begin, times, line)
        counts[2] = value
        model = DensityModel([Drift("x", "v"), Diffusion("x", "d")])
        reports.append(model.fit(DensityRecording(counts, times, line)).report)
    assert reports[0].coefficients == pytest.approx({"v": 0.8, "d": 0.03}, rel=0.01)
    assert reports[0].coefficients == pytest.approx(reports[1].coefficients)
    assert reports[0].standard_errors == pytest.approx(reports[1].standard_errors)
    assert reports[0].log_likelihood == pytest.approx(reports[1].log_likelihood)


def test_learning_a_diffusion_that_fades_to_almost_nothing() -> None:
    """Far from a lamp, exp(-x**2) is too small to divide by."""
    line = DensityGrid([DensityAxis("x", 100, 0, 100)])
    begin = torch.zeros(100)
    begin[:6] = 1
    times = torch.arange(0.0, 13.0, 3.0)
    terms = [
        Drift("x", "v"),
        Diffusion("x", "d", lambda s: torch.exp(-((s["x"] / 3) ** 2))),
    ]
    true = {"v": 0.5, "d": 2.0}
    truth = DensityModel(terms, coefficients=true)
    counts = 1e5 * truth.predict(begin, times, line)
    model = DensityModel(terms).fit(DensityRecording(counts, times, line))
    assert model.coefficients == pytest.approx(true, rel=0.01)


def test_a_coefficient_that_ended_far_out_gets_a_second_chance(monkeypatch) -> None:
    look = _fit.Search.look_again

    def lost(self, solution):
        found = look(self, solution).parameters.clone()
        found[1] = math.log(1e-12)
        poor = evaluate(self.recordings, found, self.background)
        return replace(solution, parameters=found, evaluation=poor)

    monkeypatch.setattr(_fit.Search, "look_again", lost)
    line = DensityGrid([DensityAxis("x", 20, 0, 2)])
    begin = torch.zeros(20)
    begin[3:6] = 1
    truth = DensityModel([Drift("x", 0.8), Diffusion("x", 0.03)])
    counts = 1e4 * truth.predict(begin, [0.0, 0.3, 0.6], line)
    recording = DensityRecording(counts, [0.0, 0.3, 0.6], line)
    model = DensityModel([Drift("x", "v"), Diffusion("x", "d")]).fit(recording)
    assert model.coefficients == pytest.approx({"v": 0.8, "d": 0.03}, rel=0.01)


def test_goodness_of_fit_leaves_out_what_nobody_watched() -> None:
    grid = _street(48)
    truth = DensityModel(TERMS, coefficients=TRUE)
    x, _ = _walk(20_000, seed=9)
    ratios = []
    for number in range(10):
        counts = grid.count({"x": x[:, 2000 * number : 2000 * (number + 1)]})
        counts[1:, 20:] = math.nan
        counts[3] = math.nan
        counts[3, :10] = 7.0
        recording = DensityRecording(counts, TIMES, grid, axes=["x"])
        result = truth.goodness_of_fit(recording)
        ratios.append(torch.cat([result.ratios[:2], result.ratios[3:]]).mean())
    assert float(sum(ratios)) / 10 == pytest.approx(1.0, abs=0.35)


def test_order_of_recordings_and_clock_times() -> None:
    axes = [DensityAxis("x", 30, 0, 3)]
    terms = [Drift("x", "current", "river"), Diffusion("x", "mixing")]
    true = {"current": 0.4, "mixing": 0.02}
    begin = torch.zeros(30)
    begin[8:14] = 1
    clock = 1.75e9 + torch.tensor([0.0, 60.0, 120.0], dtype=DOUBLE)
    recordings = []
    for river in (0.0, 1 / 60):
        grid = DensityGrid(axes, fields={"river": river})
        truth = DensityModel(
            [terms[0], Diffusion("x", "mixing", 1 / 60)], coefficients=true
        )
        counts = 1e4 * truth.predict(begin, clock, grid)
        recordings.append(DensityRecording(counts, clock, grid))
    terms = [terms[0], Diffusion("x", "mixing", 1 / 60)]
    guesses = []
    for order in (recordings, recordings[::-1]):
        model = DensityModel(terms)
        guesses.append(model._typical(model._prepare(order)))
        assert model.fit(order).coefficients == pytest.approx(true, rel=1e-3)
    assert guesses[0] == pytest.approx(guesses[1])
    with pytest.raises(ValueError, match="recording starts at time 1750000000"):
        model.predict(recordings[1], clock[1:])


def test_recordings_without_a_second_snapshot_are_skipped() -> None:
    grid = _street()
    counts = _expected_counts(grid).sum(-1)
    whole = DensityRecording(counts, TIMES, grid, axes=["x"])
    single = DensityRecording(counts[:1], TIMES[:1], grid, axes=["x"])
    model = DensityModel(TERMS).fit([single, whole], initial=TRUE)
    assert model.coefficients == pytest.approx(TRUE, rel=1e-3)
    for call in (model.fit, lambda one: model.log_likelihood([one])):
        with pytest.raises(TypeError, match="needs a DensityRecording"):
            call(counts)


def test_hidden_heading_gives_a_positive_speed() -> None:
    grid = _street()
    recording = DensityRecording(
        _expected_counts(grid).sum(-1), TIMES, grid, axes=["x"]
    )
    backward = DensityModel(TERMS).fit(
        recording, initial={"wind": 0.1}, check_grid=False
    )
    assert backward.coefficients["speed"] > 0


def test_counts_are_copies() -> None:
    line = DensityGrid([DensityAxis("x", 3)])
    counts = torch.ones(2, 3)
    recording = DensityRecording(counts, [0, 1], line)
    counts[0, 0] = 5
    recording.counts[0, 0] = 7
    assert float(recording.counts[0, 0]) == 1


def test_coefficients_can_be_changed_and_are_checked() -> None:
    grid = _street()
    model = DensityModel(TERMS, coefficients=TRUE)
    before = model.predict(_start(grid), [0.0, 1.0], grid)
    model.coefficients["speed"] = 0.0
    assert not torch.allclose(before, model.predict(_start(grid), [0.0, 1.0], grid))
    model.coefficients["turn"] = 0.0
    with pytest.raises(ValueError, match="'turn' must be positive.*leave the term out"):
        model.predict(_start(grid), [0.0, 1.0], grid)


def test_predict_from_a_recording() -> None:
    grid = _street()
    recording = DensityRecording(
        _expected_counts(grid).sum(-1), TIMES, grid, axes=["x"]
    )
    model = DensityModel(TERMS, coefficients=TRUE)
    forecast = grid.observe(model.predict(recording, TIMES), ["x"])
    assert float(misplaced_share(forecast, recording.counts, dimensions=1).max()) < 1e-9
    changing = DensityRecording(
        recording.counts, TIMES, [grid, *[_street()] * 4], axes=["x"]
    )
    with pytest.raises(ValueError, match="changes; pass grid"):
        model.predict(changing, TIMES)


def test_shares_and_graph_snapshots() -> None:
    room = DensityGrid(
        [DensityAxis("x", 3), DensityAxis("y", 2), DensityAxis.angle("heading", 4)],
        blocked=lambda s: (s["x"] > 0.9) & (s["y"] < 0.5),
    )
    counts = torch.arange(12.0).reshape(2, 3, 2) + 1
    recording = DensityRecording(counts, [0.0, 2.0], room, axes=["x", "y"])
    assert torch.allclose(recording.totals, torch.tensor([21.0, 57.0]).double())
    assert torch.allclose(recording.shares()[1], counts[1].double() / 57)
    sequence = recording.to_sequence()
    assert sequence.num_timesteps == 2
    edges = {tuple(edge) for edge in sequence[0].edge_index.T.tolist()}
    expected = {(0, 2), (2, 4), (1, 3), (3, 5), (0, 1), (2, 3), (4, 5)}
    assert edges == expected | {(b, a) for a, b in expected}
    assert torch.allclose(sequence[1].x[:, 0], counts[1].double().reshape(-1) / 57)


def test_graph_snapshots_suit_the_other_models() -> None:
    """Free diffusion is what a shared graph operator can represent exactly."""
    line = DensityGrid([DensityAxis("x", 12)])
    truth = DensityModel([Diffusion("x", 0.01)])
    begin = torch.zeros(12)
    begin[2:5] = 1
    times = torch.linspace(0, 0.5, 11, dtype=DOUBLE)
    counts = truth.predict(begin, times, line)
    sequence = DensityRecording(counts, times, line).to_sequence()
    baseline = GraphDMDBaseline(
        time_step=0.05, adjacency="laplacian", filter_degree=4, dictionary="linear"
    ).fit(sequence)
    forecast = torch.stack(
        [graph.x[:, 0] for graph in baseline.predict(sequence[0], 10)]
    )
    assert float((forecast - counts[1:]).abs().max()) < 1e-4


def test_graph_snapshots_need_complete_counts() -> None:
    grid = _street()
    counts = _expected_counts(grid).sum(-1)
    missing = counts.clone()
    missing[1, 1] = math.nan
    with pytest.raises(ValueError, match="every cell must be watched"):
        DensityRecording(missing, TIMES, grid, axes=["x"]).to_sequence()
    changing = DensityRecording(counts, TIMES, [grid, *[_street()] * 4], axes=["x"])
    with pytest.raises(ValueError, match="must stay the same"):
        changing.to_sequence()


def test_misplaced_share() -> None:
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    b = torch.tensor([[0.0, 2.0], [2.0, 0.0]])
    assert float(misplaced_share(a, a, dimensions=2)) == 0
    assert float(misplaced_share(a, b, dimensions=2)) == 1
    assert misplaced_share(a, b, dimensions=1).tolist() == [1.0, 1.0]
    half = misplaced_share(
        torch.tensor([1.0, 1.0]), torch.tensor([1.0, 0.0]), dimensions=1
    )
    assert float(half) == 0.5
    with pytest.raises(ValueError, match="same cells"):
        misplaced_share(torch.ones(3), torch.ones(4), dimensions=1)
    with pytest.raises(ValueError, match="dimensions of cells"):
        misplaced_share(torch.ones(3), torch.ones(3), dimensions=2)
    with pytest.raises(ValueError, match="zero everywhere"):
        misplaced_share(torch.zeros(3), torch.ones(3), dimensions=1)
    with pytest.raises(ValueError, match="not negative"):
        misplaced_share(-torch.ones(3), torch.ones(3), dimensions=1)


def test_a_model_that_cannot_explain_the_counts_runs_away_with_a_warning() -> None:
    """Everybody is spread evenly at once, faster than any diffusion."""
    line = DensityGrid([DensityAxis("x", 20)])
    counts = torch.ones(2, 20)
    counts[0] = 0
    counts[0, 0] = 20
    recording = DensityRecording(1e4 * counts, [0.0, 1.0], line)
    with pytest.warns(DensityFitWarning):
        model = DensityModel([Diffusion("x", "d")]).fit(recording)
    assert model.coefficients["d"] > 0.5
    assert model.report.standard_errors["d"] == math.inf


def test_a_search_that_becomes_too_expensive_says_so(monkeypatch) -> None:
    line = DensityGrid([DensityAxis("x", 50)])
    begin = torch.zeros(50)
    begin[20:30] = 1
    truth = DensityModel([Diffusion("x", 0.05)])
    counts = 1e3 * truth.predict(begin, [0.0, 1.0, 2.0], line)
    monkeypatch.setattr("koopman_graph.density._fit.Search.allowed", lambda *_: 100.0)
    with pytest.warns(DensityFitWarning, match="ever faster motion"):
        model = DensityModel([Diffusion("x", "d")]).fit(
            DensityRecording(counts, [0, 1, 2], line)
        )
    assert model.coefficients["d"] < 0.05
    assert not model.report.converged
    assert model.report.standard_errors["d"] == math.inf
