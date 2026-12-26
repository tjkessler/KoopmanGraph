"""Tests of the seasonal profile against courses that are known exactly."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines import GraphDMDBaseline
from koopman_graph.data import GraphSnapshotSequence, SeasonalProfile
from koopman_graph.metrics import evaluate_forecast

PERIOD = 24
EDGES = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])


def _course(phase: float = 0.0) -> Tensor:
    """Return one cycle with mean zero."""
    angle = 2 * math.pi * torch.arange(PERIOD, dtype=torch.float64) / PERIOD
    return torch.sin(angle + phase) + 0.4 * torch.cos(2 * angle)


def _sequence(values: Tensor, **options: object) -> GraphSnapshotSequence:
    """Put values ``(T, N)`` or ``(T, N, C)`` on a path of four nodes."""
    if values.ndim == 2:
        values = values[..., None]
    return GraphSnapshotSequence.from_arrays(
        values, EDGES, dtype=values.dtype, **options
    )


def _scaled_courses(count: int) -> Tensor:
    """Return nodes whose courses differ in level and size only."""
    course = _course()[torch.arange(count) % PERIOD]
    level = torch.tensor([10.0, -3.0, 0.0, 200.0], dtype=torch.float64)
    size = torch.tensor([1.0, 0.2, 3.0, 20.0], dtype=torch.float64)
    return level + size * course[:, None]


def test_courses_of_one_shape_are_learned_from_one_cycle() -> None:
    """One cycle is enough for the level and size of every node."""
    data = _scaled_courses(PERIOD)
    profile = SeasonalProfile.fit(_sequence(data), period=PERIOD)
    torch.testing.assert_close(
        profile.at(PERIOD, start=0)[..., 0], data, rtol=1e-3, atol=1e-3
    )
    assert profile.period == PERIOD
    torch.testing.assert_close(
        profile.level[:, 0], data.mean(dim=0), rtol=1e-9, atol=1e-9
    )


def test_a_node_with_its_own_course_wins_over_the_network_with_time() -> None:
    """The weight of the own average is ``n / (n + borrow)``."""
    data = _scaled_courses(6 * PERIOD)
    own = _course(phase=2.0)[torch.arange(6 * PERIOD) % PERIOD]
    data[:, 2] = own
    for cycles, borrow in ((1, 1.0), (3, 1.0), (6, 2.0), (2, 0.0)):
        part = _sequence(data[: cycles * PERIOD])
        profile = SeasonalProfile.fit(part, period=PERIOD, borrow=borrow)
        network = SeasonalProfile.fit(part, period=PERIOD, borrow=math.inf)
        weight = cycles / (cycles + borrow)
        expected = weight * own[:PERIOD] + (1 - weight) * network.values[:, 2, 0]
        torch.testing.assert_close(profile.values[:, 2, 0], expected)


def test_borrowing_helps_a_node_with_a_short_noisy_history() -> None:
    """With two noisy cycles, the network knows the course better than the node."""
    torch.manual_seed(0)
    truth = _scaled_courses(PERIOD)[:, [0, 0, 0, 0]].repeat(2, 1)
    noisy = _sequence(truth + 0.5 * torch.randn_like(truth))
    errors = {
        borrow: float(
            (
                SeasonalProfile.fit(noisy, period=PERIOD, borrow=borrow).values[..., 0]
                - truth[:PERIOD]
            )
            .square()
            .mean()
        )
        for borrow in (0.0, 1.0)
    }
    assert errors[1.0] < 0.75 * errors[0.0]


def test_missing_readings_do_not_enter() -> None:
    """The fill of a missing reading has no effect, whatever its value."""
    torch.manual_seed(1)
    data = _scaled_courses(4 * PERIOD)
    measured = torch.rand(data.shape) > 0.3
    profiles = []
    for filler in (0.0, 1e6, math.nan):
        filled = torch.where(measured, data, filler)
        profiles.append(SeasonalProfile.fit(filled[..., None], measured, period=PERIOD))
    for other in profiles[1:]:
        torch.testing.assert_close(other.values, profiles[0].values)
    # Nodes were measured at different times, and still get the right level.
    torch.testing.assert_close(
        profiles[0].values[..., 0], data[:PERIOD], rtol=1e-3, atol=1e-2
    )


def test_a_sensor_installed_late_gets_a_full_course() -> None:
    """A quarter of a cycle fixes level and size; the shape comes from the others."""
    data = _scaled_courses(3 * PERIOD)
    measured = torch.ones(data.shape, dtype=torch.bool)
    measured[: -PERIOD // 4, 3] = False
    profile = SeasonalProfile.fit(
        _sequence(data, observation_masks=measured), period=PERIOD
    )
    error = (profile.values[:, 3, 0] - data[:PERIOD, 3]).abs().max()
    assert error < 0.1 * data[:, 3].std()


def test_nodes_without_readings_and_unseen_slots() -> None:
    """A node without data gets the average node; empty slots are bridged."""
    data = _scaled_courses(3 * PERIOD)
    measured = torch.ones(data.shape, dtype=torch.bool)
    measured[:, 1] = False
    profile = SeasonalProfile.fit(data[..., None], measured, period=PERIOD)
    others = profile.level[[0, 2, 3], 0].mean()
    torch.testing.assert_close(profile.level[1, 0], others)
    measured[torch.arange(3 * PERIOD) % PERIOD == 0] = False
    with pytest.warns(UserWarning, match="1 of 24 slots"):
        bridged = SeasonalProfile.fit(data[..., None], measured, period=PERIOD)
    middle = 0.5 * (bridged.shape[1] + bridged.shape[-1])
    torch.testing.assert_close(bridged.shape[0], middle)


def test_round_trip_and_positions() -> None:
    """Subtracting and adding back gives the data, at any position in the cycle."""
    torch.manual_seed(2)
    data = _scaled_courses(5 * PERIOD) + torch.randn(5 * PERIOD, 4, dtype=torch.float64)
    train, later = _sequence(data[: 3 * PERIOD]), _sequence(data[3 * PERIOD + 5 :])
    profile = SeasonalProfile.fit(train, period=PERIOD)
    start = 3 * PERIOD + 5
    rest = profile.transform_sequence(later, start=start)
    back = profile.inverse_transform_sequence(rest, start=start)
    torch.testing.assert_close(back[7].x, later[7].x)
    usual = profile.at(1, start=start + 7)[0]
    torch.testing.assert_close(rest[7].x, later[7].x - usual)
    forecast = profile.restore([rest[7], rest[8]], start=start + 7)
    torch.testing.assert_close(forecast[1].x, later[8].x)
    assert rest[7].x is not forecast[0].x
    with pytest.raises(ValueError, match="pass start"):
        profile.transform_sequence(later)


def test_timestamps_find_the_slot() -> None:
    """With timestamps no position is needed, also for uneven or shifted times."""
    data = _scaled_courses(4 * PERIOD)
    hours = 1000.0 + 0.5 * torch.arange(4 * PERIOD, dtype=torch.float64)
    keep = torch.ones(4 * PERIOD, dtype=torch.bool)
    keep[[3, 4, 30, 71]] = False
    train = _sequence(
        data[: 3 * PERIOD][keep[: 3 * PERIOD]],
        timestamps=hours[: 3 * PERIOD][keep[: 3 * PERIOD]],
    )
    profile = SeasonalProfile.fit(train, period=PERIOD)
    assert profile.step == 0.5
    test = _sequence(data[80:], timestamps=hours[80:])
    rest = profile.transform_sequence(test)
    assert max(float(snapshot.x.abs().max()) for snapshot in rest) < 0.02
    restored = profile.restore([rest[3]], times=[float(hours[83])])
    torch.testing.assert_close(restored[0].x, test[3].x)
    with pytest.raises(ValueError, match="fitted without timestamps"):
        SeasonalProfile.fit(_sequence(data), period=PERIOD).at(times=[3.0])
    with pytest.raises(ValueError, match="1 times for 2"):
        profile.restore([rest[3], rest[4]], times=[float(hours[83])])
    single = Data(x=rest[3].x[:1])
    with pytest.raises(ValueError, match="belongs to 4 nodes"):
        profile.restore([single], times=[float(hours[83])])


def test_uneven_times_need_the_length_of_a_step() -> None:
    """The median of uneven steps does not tell how long a day is."""
    torch.manual_seed(4)
    times = (0.1 + 1.4 * torch.rand(800, dtype=torch.float64)).cumsum(0)
    angle = 2 * math.pi * times / 24
    readings = (10 * torch.sin(angle))[:, None].expand(-1, 4)
    readings = readings + torch.randn(800, 4, dtype=torch.float64)
    sequence = _sequence(readings, timestamps=times)
    with pytest.raises(ValueError, match="Pass step"):
        SeasonalProfile.fit(sequence, period=PERIOD)
    profile = SeasonalProfile.fit(sequence, period=PERIOD, step=1.0)
    rest = torch.stack(
        [snapshot.x for snapshot in profile.transform_sequence(sequence)]
    )
    assert readings.std() > 7.0
    assert rest.std() < 1.4
    # The level alone needs no clock.
    assert SeasonalProfile.fit(sequence).period == 1
    with pytest.raises(ValueError, match="step must be positive"):
        SeasonalProfile.fit(sequence, period=PERIOD, step=0.0)


@pytest.mark.parametrize("kind", ["rounded", "late"])
def test_imprecise_clocks_do_not_drift(kind: str) -> None:
    """Rounding or delay of single timestamps does not add up over 90 days."""
    period, steps = 288, 288 * 90
    exact = torch.arange(steps, dtype=torch.float64) / period
    if kind == "rounded":
        times = (torch.arange(steps) / period).double()
    else:
        generator = torch.Generator().manual_seed(0)
        late = 0.2 * torch.rand(steps, dtype=torch.float64, generator=generator)
        times = exact + late / period
    course = torch.sin(2 * math.pi * exact)[:, None].expand(-1, 4)
    sequence = _sequence(10 * course, timestamps=times)
    profile = SeasonalProfile.fit(sequence, period=period)
    assert profile.step == pytest.approx(1 / period, rel=1e-6)
    rest = torch.stack(
        [snapshot.x for snapshot in profile.transform_sequence(sequence, start=0)]
    )
    assert float(rest.abs().max()) < 0.25


def test_nothing_left_to_fit_is_reported() -> None:
    """A profile that repeats the training data leaves zeros for the model."""
    data = _scaled_courses(PERIOD) + torch.rand(PERIOD, 4, dtype=torch.float64)
    with pytest.warns(UserWarning, match="no deviations are left"):
        SeasonalProfile.fit(_sequence(data), period=PERIOD, borrow=0.0)
    single = torch.ones(PERIOD, 4, dtype=torch.bool)
    single[:, 1:] = False
    with pytest.warns(UserWarning, match="no deviations are left"):
        SeasonalProfile.fit(data[..., None], single, period=PERIOD)


def test_a_prior_leaves_nothing_to_fit_either() -> None:
    """The check looks at the deviations and not at the settings."""
    long = SeasonalProfile.fit(_sequence(_scaled_courses(4 * PERIOD)), period=PERIOD)
    data = _scaled_courses(PERIOD) + torch.rand(PERIOD, 4, dtype=torch.float64)
    with pytest.warns(UserWarning, match="no deviations are left"):
        SeasonalProfile.fit(_sequence(data), prior=long, start=0, borrow=0.0)


def test_clocks_after_a_pause_and_for_one_snapshot() -> None:
    """A pause does not stretch the day, and one timed snapshot has a phase."""
    generator = torch.Generator().manual_seed(1)
    period = 288
    index = torch.cat([torch.arange(period * 14), torch.arange(period * 14) + 17280])
    late = 0.2 * torch.rand(len(index), dtype=torch.float64, generator=generator)
    times = 300.0 * (index + late)
    course = torch.sin(2 * math.pi * index / period)[:, None].expand(-1, 4)
    sequence = _sequence(10 * course.double(), timestamps=times)
    profile = SeasonalProfile.fit(sequence, period=period)
    rest = torch.stack(
        [snapshot.x for snapshot in profile.transform_sequence(sequence)]
    )
    assert float(rest.std()) < 0.5
    hours = torch.arange(2 * PERIOD, dtype=torch.float64)
    data = _scaled_courses(2 * PERIOD)
    timed = SeasonalProfile.fit(_sequence(data, timestamps=hours), period=PERIOD)
    single = _sequence(data[7:8], timestamps=hours[7:8] + 10 * PERIOD)
    after = SeasonalProfile.fit(single, prior=timed, borrow=float("inf"))
    torch.testing.assert_close(after.shape[3], timed.shape[10], rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="prior has steps of 1"):
        SeasonalProfile.fit(single, prior=timed, step=2.0)
    with pytest.raises(ValueError, match="needs data with timestamps"):
        SeasonalProfile.fit(_sequence(data), period=PERIOD, step=1.0)


def _largest(sequence: GraphSnapshotSequence) -> float:
    """Return the largest absolute entry."""
    return max(float(snapshot.x.abs().max()) for snapshot in sequence)


def test_tables_with_dates_need_a_common_clock() -> None:
    """Every table starts at time 0, which must not pass for the time of day."""
    pandas = pytest.importorskip("pandas")
    networkx = pytest.importorskip("networkx")
    names = ["a", "b", "c", "d"]
    table = pandas.DataFrame(
        _scaled_courses(6 * PERIOD).numpy(),
        columns=names,
        index=pandas.date_range("2026-01-01", periods=6 * PERIOD, freq="h"),
    )
    graph = networkx.path_graph(names)
    early, late = table.iloc[: 4 * PERIOD], table.iloc[4 * PERIOD + 9 :]

    def read(part: object, **options: object) -> GraphSnapshotSequence:
        return GraphSnapshotSequence.from_frame(
            part, graph, time_unit="h", dtype=torch.float64, **options
        )

    profile = SeasonalProfile.fit(read(early), period=PERIOD)
    with pytest.raises(ValueError, match="timestamps start at 0"):
        profile.transform_sequence(read(late))
    with pytest.raises(ValueError, match="timestamps start at 0"):
        SeasonalProfile.fit(read(late), prior=profile)
    start = 4 * PERIOD + 9
    assert _largest(profile.transform_sequence(read(late), start=start)) < 0.02
    placed = SeasonalProfile.fit(read(late.iloc[:10]), prior=profile, start=start)
    assert _largest(placed.transform_sequence(read(late), start=0)) < 0.1
    # Any earlier date gives all of them the same clock.
    shared = {
        part: read(table, origin="2025-12-31")
        for part, table in (("early", early), ("late", late))
    }
    assert float(shared["late"].timestamps[0]) == start + 24
    timed = SeasonalProfile.fit(shared["early"], period=PERIOD)
    for sequence in shared.values():
        assert _largest(timed.transform_sequence(sequence)) < 0.02
    numbered = table.reset_index(drop=True)
    with pytest.raises(ValueError, match="rows with dates"):
        read(numbered, origin="2026-01-01")


def test_start_places_the_first_snapshot_and_times_the_others() -> None:
    """Missing snapshots do not shift those after them."""
    data = _scaled_courses(6 * PERIOD)
    hours = torch.arange(6 * PERIOD, dtype=torch.float64)
    keep = torch.ones(6 * PERIOD, dtype=torch.bool)
    keep[30:37] = keep[100:105] = False
    train = _sequence(data[keep][:80], timestamps=hours[keep][:80])
    test = _sequence(data[keep][80:], timestamps=hours[keep][80:])
    profile = SeasonalProfile.fit(train, period=PERIOD)
    assert _largest(profile.transform_sequence(train, start=0)) < 0.02
    assert _largest(profile.transform_sequence(test, start=87)) < 0.02
    with pytest.warns(UserWarning, match="start=80 contradicts the timestamps") as seen:
        profile.transform_sequence(test, start=len(train))
    assert seen[0].filename == __file__
    with pytest.warns(UserWarning, match="put the first snapshot 87 steps") as seen:
        SeasonalProfile.fit(test, prior=profile, start=len(train))
    assert seen[0].filename == __file__
    # The profile may have no clock while the later data have one.
    untimed = SeasonalProfile.fit(_sequence(data[: 3 * PERIOD]), period=PERIOD)
    assert _largest(untimed.transform_sequence(test, start=87)) < 0.02


def test_a_prior_needs_the_position_of_the_data() -> None:
    """Nothing is assumed about the time of day of the first snapshot."""
    data = _scaled_courses(6 * PERIOD)
    hours = torch.arange(6 * PERIOD, dtype=torch.float64) + 7.0
    part = slice(4 * PERIOD + 15, 5 * PERIOD)
    for timed_prior, timed_data in ((0, 0), (0, 1), (1, 0)):
        prior = SeasonalProfile.fit(
            _sequence(
                data[: 4 * PERIOD],
                timestamps=hours[: 4 * PERIOD] if timed_prior else None,
            ),
            period=PERIOD,
        )
        new = _sequence(data[part], timestamps=hours[part] if timed_data else None)
        with pytest.raises(ValueError, match="pass start"):
            SeasonalProfile.fit(new, prior=prior)
        profile = SeasonalProfile.fit(new, prior=prior, start=4 * PERIOD + 15)
        rest = profile.transform_sequence(_sequence(data[part]), start=0)
        assert _largest(rest) < 0.05
        if timed_prior or timed_data:
            later = _sequence(data[-20:], timestamps=hours[-20:])
            assert _largest(profile.transform_sequence(later)) < 0.05
    level = SeasonalProfile.fit(_sequence(data))
    assert SeasonalProfile.fit(_sequence(data[:3]), prior=level).period == 1


def test_large_nodes_do_not_dictate_the_shape() -> None:
    """A node counts once, whether it carries ten or ten thousand vehicles."""
    generator = torch.Generator().manual_seed(0)
    course = _course().repeat(7)[:, None]
    noise = torch.randn(7 * PERIOD, 20, dtype=torch.float64, generator=generator)
    data = 50 + 10 * course + noise
    data[:, 0] = 50 + 100 * _course(phase=2.5).repeat(7)
    measured = torch.ones(data.shape, dtype=torch.bool)
    measured[:-8, 1] = False
    profile = SeasonalProfile.fit(data[..., None], measured, period=PERIOD)
    error = profile.values[:, 1, 0] - 50 - 10 * _course()
    assert float(error.square().mean().sqrt()) < 2.0
    together = torch.stack([profile.shape[:, 0], _course()])
    assert float(torch.corrcoef(together)[0, 1]) > 0.99


def test_few_readings_do_not_blow_up_the_swings() -> None:
    """Three noisy readings within a flat hour say nothing about a whole day."""
    generator = torch.Generator().manual_seed(0)
    errors = []
    for _ in range(20):
        noise = torch.randn(4 * PERIOD, 4, dtype=torch.float64, generator=generator)
        data = 50 + 10 * _course().repeat(4)[:, None] + noise
        measured = torch.ones(data.shape, dtype=torch.bool)
        measured[:, 2] = False
        measured[4:7, 2] = True
        profile = SeasonalProfile.fit(data[..., None], measured, period=PERIOD)
        error = profile.values[:, 2, 0] - 50 - 10 * _course()
        errors.append(float(error.abs().max()))
    assert max(errors) < 20.0


@pytest.mark.parametrize("hours", [1, 2, 3, 6])
def test_a_prior_tells_the_usual_size(hours: int) -> None:
    """Last month's profile and the first readings of today, one sensor silent."""
    generator = torch.Generator().manual_seed(0)
    size = torch.tensor([10.0, 8.0, 12.0, 9.0], dtype=torch.float64)
    course = 50 + size * _course().repeat(14)[:, None]

    def noisy() -> Tensor:
        noise = torch.randn(course.shape, dtype=torch.float64, generator=generator)
        return course + noise

    prior = SeasonalProfile.fit(noisy()[..., None], period=PERIOD)
    errors = []
    for first in range(PERIOD):
        part = noisy()[first : first + hours, :, None]
        measured = torch.ones(hours, 4, dtype=torch.bool)
        measured[:, 3] = False
        profile = SeasonalProfile.fit(part, measured, prior=prior, start=first)
        found = profile.values[..., 0].roll(first, 0)
        silent = found[:, 3] - found[:, 3].mean()
        assert float(silent.std()) == pytest.approx(
            10 * float(_course().std()), rel=0.35
        )
        errors.append((found - course[:PERIOD])[:, :3].square().mean(dim=0).sqrt())
    # Without any swing, the error is 0.76 of its size even at the right level.
    assert float((torch.stack(errors) / size[:3]).median()) < 0.45


@pytest.mark.parametrize("nodes", [2, 3, 20])
@pytest.mark.parametrize("hours", [3, 8, 11, 12, 13, 18])
def test_a_late_sensor_among_few(nodes: int, hours: int) -> None:
    """Its own readings must not pass for knowledge about the usual size.

    Half a day can lie in the flat half of the course.
    """
    generator = torch.Generator().manual_seed(0)
    worst = 0.0
    for _ in range(40):
        size = 1 + torch.rand(nodes, dtype=torch.float64, generator=generator)
        noise = torch.randn(5 * PERIOD, nodes, dtype=torch.float64, generator=generator)
        course = size * _course().repeat(5)[:, None]
        data = 50 + course + 0.2 * size * noise
        measured = torch.ones(data.shape, dtype=torch.bool)
        measured[:-hours, 0] = False
        profile = SeasonalProfile.fit(data[..., None], measured, period=PERIOD)
        error = (profile.values[:, 0, 0] - 50 - course[:PERIOD, 0]) / size[0]
        worst = max(worst, float(error.square().mean().sqrt()))
    # A level without any course has an error of 0.76.
    assert worst < (3.0 if hours < 8 else 1.5)


def test_units_do_not_change_the_profile() -> None:
    """Also with two slots, where nothing tells the noise."""
    generator = torch.Generator().manual_seed(0)
    data = torch.randn(12, 4, 1, dtype=torch.float64, generator=generator)
    for period in (2, 3, 6):
        for borrow in (1.0, math.inf):
            one, other = (
                SeasonalProfile.fit(unit * data, period=period, borrow=borrow).values
                for unit in (1.0, 1e-3)
            )
            torch.testing.assert_close(other / 1e-3, one)


def test_nodes_in_another_order_are_refused() -> None:
    """The profile belongs to named nodes, not to positions."""
    data = _scaled_courses(2 * PERIOD)
    names = ("a", "b", "c", "d")
    train = _sequence(data, entity_ids=names)
    profile = SeasonalProfile.fit(train, period=PERIOD)
    assert profile.entity_ids == names
    loaded = SeasonalProfile.from_state_dict(profile.state_dict())
    assert loaded.entity_ids == names
    turned = _sequence(data.flip(1), entity_ids=names[::-1])
    with pytest.raises(ValueError, match="another order"):
        loaded.transform_sequence(turned, start=0)
    with pytest.raises(ValueError, match="one profile for each network"):
        loaded.transform_sequence(_sequence(data, entity_ids=tuple("wxyz")), start=0)
    assert _largest(loaded.transform_sequence(train, start=0)) < 0.02
    assert _largest(loaded.transform_sequence(_sequence(data), start=0)) < 0.02


def test_opposite_courses_do_not_cancel() -> None:
    """Two nodes that mirror each other share one shape with opposite signs."""
    course = 5 * _course()
    data = torch.stack([course, -course, course, -course], dim=1)
    profile = SeasonalProfile.fit(data[..., None], period=PERIOD)
    torch.testing.assert_close(profile.values[..., 0], data, atol=1e-6, rtol=0)


def test_whole_numbers_become_real_ones() -> None:
    """Deviations of counts are not cut to whole numbers."""
    counts = (10 * _scaled_courses(2 * PERIOD)).round().long()[..., None]
    snapshots = [Data(x=row, edge_index=EDGES) for row in counts]
    sequence = GraphSnapshotSequence(snapshots)
    profile = SeasonalProfile.fit(sequence)
    rest = profile.transform_sequence(sequence)
    expected = counts[3].double() - counts.double().mean(dim=0)
    torch.testing.assert_close(rest[3].x.double(), expected, atol=1e-3, rtol=1e-5)


def test_the_shape_of_another_network_replaces_a_full_cycle() -> None:
    """With a prior, a part of a cycle is enough, at the right position."""
    long = SeasonalProfile.fit(_sequence(_scaled_courses(4 * PERIOD)), period=PERIOD)
    truth = 5.0 + 2.0 * _course()[:, None].repeat(2, 4)
    part = _sequence(truth[10:20])
    profile = SeasonalProfile.fit(part, prior=long, start=10)
    # As without a prior, the first snapshot of the training data has the position 0.
    torch.testing.assert_close(
        profile.at(PERIOD, start=0)[..., 0],
        truth[10 : 10 + PERIOD],
        rtol=0.02,
        atol=0.05,
    )
    rest = profile.transform_sequence(part, start=0)
    assert max(float(snapshot.x.abs().max()) for snapshot in rest) < 0.05
    hours = torch.arange(2 * PERIOD, dtype=torch.float64)
    timed = SeasonalProfile.fit(
        _sequence(_scaled_courses(2 * PERIOD), timestamps=hours), period=PERIOD
    )
    later = _sequence(truth[10:20], timestamps=hours[10:20] + 5 * PERIOD)
    for start in (None, 0):
        profile = SeasonalProfile.fit(later, prior=timed)
        rest = profile.transform_sequence(later, start=start)
        assert max(float(snapshot.x.abs().max()) for snapshot in rest) < 0.05
    with pytest.raises(ValueError, match="less than one period"):
        SeasonalProfile.fit(part, period=PERIOD)
    with pytest.raises(ValueError, match="prior has a period of 24"):
        SeasonalProfile.fit(part, period=12, prior=long)
    with pytest.raises(ValueError, match="1 channels"):
        SeasonalProfile.fit(truth[10:20, :, None].repeat(1, 1, 2), prior=long)


def test_level_only() -> None:
    """Without a period only the mean of each node is removed, at any position."""
    data = _scaled_courses(30)
    profile = SeasonalProfile.fit(_sequence(data))
    assert profile.period == 1
    rest = profile.transform_sequence(_sequence(data[7:]))
    expected = data[7] - data.mean(dim=0)
    torch.testing.assert_close(rest[0].x[:, 0], expected)


def test_missing_readings_become_the_usual_value() -> None:
    """Deviations are 0 where nothing was measured."""
    data = _scaled_courses(2 * PERIOD)
    measured = torch.ones(data.shape, dtype=torch.bool)
    measured[5, 2] = False
    filled = torch.where(measured, data, -99.0)
    sequence = _sequence(filled, observation_masks=measured)
    profile = SeasonalProfile.fit(sequence, period=PERIOD)
    rest = profile.transform_sequence(sequence, start=0)
    assert float(rest[5].x[2]) == 0.0
    back = profile.inverse_transform_sequence(rest, start=0)
    torch.testing.assert_close(back[5].x[2], profile.values[5, 2])
    assert rest.has_observation_masks


def test_saved_profile_is_the_same(tmp_path) -> None:
    """The state survives a round trip through a file."""
    hours = torch.arange(2 * PERIOD, dtype=torch.float64)
    sequence = _sequence(_scaled_courses(2 * PERIOD).float(), timestamps=hours)
    profile = SeasonalProfile.fit(sequence, period=PERIOD)
    torch.save(profile.state_dict(), tmp_path / "profile.pt")
    state = torch.load(tmp_path / "profile.pt", weights_only=True)
    loaded = SeasonalProfile.from_state_dict(state)
    assert torch.equal(loaded.values, profile.values)
    assert loaded.values.dtype == torch.float32
    assert (loaded.origin, loaded.step) == (0.0, 1.0)


def test_unsuitable_input_is_refused() -> None:
    """Wrong shapes, arguments, and values raise errors that say why."""
    values = _scaled_courses(PERIOD)[..., None]
    for arguments, message in (
        ({"readings": values[..., 0]}, "shape"),
        ({"readings": values, "mask": torch.ones(3, 4)}, "mask must have shape"),
        ({"readings": values, "mask": torch.zeros(PERIOD, 4)}, "without any measured"),
        ({"readings": values * math.nan}, "NaN"),
        ({"readings": values, "period": 0}, "at least 1"),
        ({"readings": values, "period": 6.7}, "whole number"),
        ({"readings": values, "period": "day"}, "whole number"),
        ({"readings": values, "period": math.nan}, "whole number"),
        (
            {
                "readings": _sequence(
                    values, observation_masks=torch.ones(PERIOD, 4, dtype=torch.bool)
                ),
                "mask": torch.ones(3, 4),
            },
            "mask must have shape",
        ),
        ({"readings": values, "borrow": -1.0}, "borrow"),
        ({"readings": values, "borrow": math.nan}, "borrow"),
    ):
        with pytest.raises(ValueError, match=message):
            SeasonalProfile.fit(**arguments)
    with pytest.raises(TypeError, match="one profile for each recording"):
        SeasonalProfile.fit([_sequence(values), _sequence(values)])
    profile = SeasonalProfile.fit(values, period=PERIOD)
    with pytest.raises(ValueError, match="pass count"):
        profile.at(start=0)
    small = GraphSnapshotSequence.from_arrays(
        values[:, :2], EDGES[:, :2], dtype=torch.float64
    )
    with pytest.raises(ValueError, match="belongs to 4 nodes"):
        profile.transform_sequence(small, start=0)


def test_removing_the_course_makes_a_driven_network_forecastable() -> None:
    """A linear model of deviations beats one of raw readings, in the same units."""
    torch.manual_seed(3)
    steps = 12 * PERIOD
    usual = 5 * _scaled_courses(steps)[:, [0, 1, 0, 2]]
    state = torch.zeros(4, dtype=torch.float64)
    rows = []
    for _ in range(steps):
        neighbors = torch.stack([state[1], state[0] + state[2], state[1], state[2]])
        state = 0.7 * state + 0.1 * neighbors + 0.3 * torch.randn(4).double()
        rows.append(state)
    data = usual + torch.stack(rows)
    cut = 9 * PERIOD
    train, test = _sequence(data[:cut]), _sequence(data[cut:])
    profile = SeasonalProfile.fit(train, period=PERIOD)
    model = GraphDMDBaseline(adjacency="random_walk")
    raw = evaluate_forecast(model.fit(train), test, horizons=(6,)).horizons[0].rmse
    rest = profile.transform_sequence(test, start=cut)
    model.fit(profile.transform_sequence(train, start=0))
    scored = evaluate_forecast(model, rest, horizons=(6,)).horizons[0].rmse
    assert scored < 0.2 * raw
    # The errors of deviations are those of the readings.
    forecast = profile.restore(model.predict(rest[10], 6), start=cut + 11)
    direct = model.predict(rest[10], 6)[5].x - rest[16].x
    torch.testing.assert_close(forecast[5].x - test[16].x, direct)
    assert isinstance(forecast[0], Data)
