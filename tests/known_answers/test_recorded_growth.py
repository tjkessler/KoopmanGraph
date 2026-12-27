"""The growth check compares a model with the recordings, not only with itself."""

from __future__ import annotations

import math
import pickle
import warnings
from pathlib import Path

import pytest
import torch
from torch import Tensor

from koopman_graph.baselines import (
    GraphDMDBaseline,
    GraphGrowthWarning,
    GraphRateBaseline,
    select_graph_dmd,
)
from koopman_graph.baselines.growth import (
    Moments,
    grows_beyond_training,
    recorded_growth,
    warn_about_growth,
)
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.datasets import EpidemicNetworkBenchmark

STEP = 0.1


def _network(num_nodes: int, hub: int, seed: int) -> Tensor:
    """Return a chain with shortcuts, and node 0 linked to ``hub`` others."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
    ring = torch.arange(num_nodes - 1)
    dense[ring, ring + 1] = True
    ahead = torch.randint(2, 5, (num_nodes // 2,), generator=generator)
    start = torch.randperm(num_nodes - 5, generator=generator)[: num_nodes // 2]
    dense[start, start + ahead] = True
    dense[0, 1 + torch.randperm(num_nodes - 1, generator=generator)[:hub]] = True
    return (dense | dense.T).fill_diagonal_(False).nonzero().T


def _heat(
    edges: Tensor,
    num_nodes: int,
    steps: int,
    seed: int,
    *,
    own: float = 0.0,
    start: float = 0.0,
    rest: float = 0.0,
    silent_hub: bool = False,
    kinds: Tensor | None = None,
) -> GraphSnapshotSequence:
    """Let heat spread exactly, with 1% noise, and hide the readings of node 0."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.zeros(num_nodes, num_nodes, dtype=torch.float64)
    dense[edges[0], edges[1]] = 1.0
    rates = own * torch.eye(num_nodes) - torch.diag(dense.sum(dim=1)) + dense
    flow = torch.linalg.matrix_exp(STEP * rates.double())
    spread = 1.0 if start == 0.0 else 0.2
    noise = torch.randn(num_nodes, dtype=torch.float64, generator=generator)
    states = [start - rest + spread * noise]
    for _ in range(steps):
        states.append(flow @ states[-1])
    x = torch.stack(states)[..., None] + rest
    x += 0.01 * x.std() * torch.randn(x.shape, dtype=x.dtype, generator=generator)
    seen = torch.ones(steps + 1, num_nodes, dtype=torch.bool)
    if silent_hub:
        seen[:, 0] = False
        x[:, 0] = 0.0
    return GraphSnapshotSequence.from_arrays(
        x, edges, observation_masks=seen, node_type=kinds, dtype=torch.float64
    )


def _recordings(silent_hub: bool, **options) -> list[GraphSnapshotSequence]:
    """Return five recordings of one network with a hub of about 40 links."""
    edges = _network(80, 40, 0)
    return [
        _heat(edges, 80, 30, seed, silent_hub=silent_hub, **options)
        for seed in range(5)
    ]


@pytest.mark.parametrize(
    ("own", "start", "rest"),
    [(0.0, 0.0, 0.0), (-0.5, 1.0, 0.0), (-0.5, 0.1, 1.0), (0.5, 0.0, 0.0)],
    ids=["spreading", "cooling", "warming", "growing"],
)
def test_a_hub_without_readings_does_not_silence_the_warning(
    own: float, start: float, rest: float
) -> None:
    """The model explodes on its own training graph, and no recording did."""
    options = {"own": own, "start": start, "rest": rest}
    recordings = _recordings(True, **options)
    model = GraphDMDBaseline(time_step=STEP, adjacency="laplacian").fit(recordings)
    truth = _heat(_network(80, 40, 0), 80, 20, 9, **options)
    with pytest.warns(GraphGrowthWarning, match="recordings"):
        forecast = model.predict(truth[0], 20)
    largest = max(float(snapshot.x.abs().max()) for snapshot in truth)
    assert float(forecast[-1].x.abs().max()) > 1e3 * largest
    with pytest.warns(GraphGrowthWarning, match="recordings"):
        model.spectrum(truth[0])
    report = model.growth(truth[0], steps=20)
    assert report.grows
    # The old check compared these two, which are the same.
    assert report.spectral_radius == pytest.approx(report.training_spectral_radius)
    assert report.recorded_growth is not None
    assert report.recorded_growth < 1.2 < report.spectral_radius
    assert "recordings" in str(report)


def test_a_measured_hub_that_is_fitted_well_gives_no_warning() -> None:
    recordings = _recordings(False)
    model = GraphRateBaseline(time_step=STEP, adjacency="laplacian").fit(recordings)
    with warnings.catch_warnings():
        warnings.simplefilter("error", GraphGrowthWarning)
        model.predict(recordings[0][0], 20)
        model.spectrum(recordings[0][0])


def test_the_check_works_with_kinds() -> None:
    kinds = torch.arange(80) % 2
    recordings = _recordings(True, kinds=kinds)
    model = GraphDMDBaseline(time_step=STEP, adjacency="laplacian", node_kinds=True)
    model.fit(recordings)
    with pytest.warns(GraphGrowthWarning, match="recordings"):
        model.predict(recordings[0][0], 20)


@pytest.mark.parametrize("steps", [10, 30])
def test_an_epidemic_with_quadratic_terms_is_no_false_alarm(steps: int) -> None:
    """Modes of the lifted model grow, and so did the outbreak at first."""
    outbreaks = [
        EpidemicNetworkBenchmark.generate(
            topology="small_world",
            num_nodes=40,
            num_timesteps=40,
            patient_zero=share,
            seed=seed,
        )
        for seed, share in enumerate((0.05, 0.1, 0.2, 0.3))
    ]
    model = GraphDMDBaseline(dictionary="quadratic", adjacency="random_walk", delays=2)
    model.fit(outbreaks)
    first, second = outbreaks[1][0], outbreaks[1][1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", GraphGrowthWarning)
        model.predict(second, steps, history=[first])


def _growth(values: Tensor, seen: Tensor | None = None, **options) -> float | None:
    """Return the growth of some readings with shape ``(T, N)`` or ``(T, N, F)``."""
    values = values[..., None] if values.ndim == 2 else values
    data = GraphSnapshotSequence.from_arrays(
        values, _network(12, 2, 0), observation_masks=seen, dtype=torch.float64
    )
    return GraphDMDBaseline(**options)._recorded_growth([data])


def test_growth_of_recordings_has_known_answers() -> None:
    """A mode that grows by 5% per step around any level and in any unit."""
    power = 1.05 ** torch.arange(41, dtype=torch.float64)[:, None]
    pattern = torch.linspace(-1, 1, 12, dtype=torch.float64)
    assert _growth(power * pattern) == pytest.approx(1.05)
    assert _growth(300 + 1e-3 * power * pattern) == pytest.approx(1.05)
    # All nodes leave a level for good and cross their mean on the way.
    assert _growth(20 + power.expand(-1, 12)) == pytest.approx(1.05)
    assert _growth(power * pattern, delays=3) == pytest.approx(1.05)
    # What decays or rests does not grow, in whatever unit.
    decaying = pattern / power
    assert _growth(decaying) == 1.0
    assert _growth(torch.ones(41, 12)) == 1.0
    both = torch.stack([power * pattern, 1e6 * decaying], dim=-1)
    assert _growth(both) == pytest.approx(1.05)


def test_squares_grow_twice_as_fast() -> None:
    """The modes of a model with squares do so too, which is no false growth."""
    power = 1.05 ** torch.arange(41, dtype=torch.float64)[:, None]
    pattern = torch.linspace(-1, 1, 12, dtype=torch.float64)
    squares = _growth(power * pattern, dictionary="quadratic")
    assert squares == pytest.approx(1.05**2)

    def cubes(states: Tensor) -> Tensor:
        return torch.cat([states, states**3], dim=-1)

    assert _growth(power * pattern, dictionary=cubes) == pytest.approx(1.05**3)


@pytest.mark.parametrize("delays", [1, 3])
@pytest.mark.parametrize("share", [0.1, 0.4])
def test_gaps_do_not_look_like_growth(share: float, delays: int) -> None:
    generator = torch.Generator().manual_seed(0)
    power = 0.95 ** torch.arange(41, dtype=torch.float64)[:, None]
    x = 5 + power * torch.randn(12, dtype=torch.float64, generator=generator)
    seen = torch.rand(x.shape, generator=generator) > share
    x = torch.where(seen, x, 0.0)
    assert _growth(x, seen, delays=delays) == 1.0

    def logarithm(states: Tensor) -> Tensor:
        """Fail at the filler of a missing reading."""
        assert bool((states > 0).all())
        return torch.cat([states, states.log()], dim=-1)

    assert _growth(x, seen, dictionary=logarithm, delays=delays) == 1.0


def test_growth_is_unknown_if_no_two_moments_can_be_compared() -> None:
    """Every node reports at every other step, so no pair of readings is complete."""
    step = torch.arange(20)[:, None]
    seen = (step + torch.arange(12)) % 2 == 0
    x = 1.05**step * torch.linspace(-1, 1, 12, dtype=torch.float64)
    assert _growth(torch.where(seen, x, 0.0), seen, delays=2) is None
    # The same without a model: one, two, and three moments.
    for count, answer in ((1, None), (2, None), (3, pytest.approx(2.0))):
        times = torch.arange(count, dtype=torch.float64)
        known = torch.ones(count, 1, dtype=torch.bool)
        moments = Moments((2.0**times)[:, None, None], known, times)
        assert recorded_growth([moments]) == answer
    assert recorded_growth([]) is None


def test_long_recordings_and_short_ones() -> None:
    """Only some moments of a long recording are read, and two tell nothing."""
    power = 1.001 ** torch.arange(5001, dtype=torch.float64)[:, None]
    pattern = torch.linspace(-1, 1, 12, dtype=torch.float64)
    assert _growth(power * pattern) == pytest.approx(1.001, rel=1e-6)
    # Two changes are the least that can grow. Without them, the answer is not "no".
    assert _growth((power * pattern)[:3]) == pytest.approx(1.001, rel=1e-6)
    assert _growth((power * pattern)[:2]) is None
    assert _growth((power * pattern)[:3], delays=2) is None


def test_growth_of_recordings_counts_time_and_not_snapshots() -> None:
    """Uneven steps, then a pause, then a second session that starts anew."""
    generator = torch.Generator().manual_seed(1)
    gaps = 0.02 + 0.16 * torch.rand(121, dtype=torch.float64, generator=generator)
    gaps[60] = 500.0
    times = torch.cat([torch.zeros(1, dtype=torch.float64), gaps.cumsum(0)])
    since = torch.where(times < 400, times, times - times[61])
    pattern = torch.linspace(-1, 1, 12, dtype=torch.float64)
    x = torch.exp(0.5 * since)[:, None] * pattern
    data = GraphSnapshotSequence.from_arrays(
        x[..., None], _network(12, 2, 0), timestamps=times, dtype=torch.float64
    )
    model = GraphRateBaseline(time_step=0.2, adjacency="laplacian").fit(data)
    recorded = model.growth(data[0]).recorded_growth
    assert recorded == pytest.approx(math.exp(0.5 * 0.2), rel=0.01)


def _mutual(steps: int, start: Tensor) -> GraphSnapshotSequence:
    """Two nodes that make each other grow by a factor 1.2 per step."""
    matrix = torch.tensor([[1.1, 0.1], [0.1, 1.1]], dtype=torch.float64)
    states = [start.double()]
    for _ in range(steps):
        states.append(matrix @ states[-1])
    return GraphSnapshotSequence.from_arrays(
        torch.stack(states)[..., None], [[0, 1], [1, 0]], dtype=torch.float64
    )


def test_pairs_of_snapshots_do_not_count_as_no_growth() -> None:
    """A correct model that grows, from data too short to show growth."""
    generator = torch.Generator().manual_seed(0)
    starts = torch.randn(9, 2, generator=generator)
    truth = _mutual(20, torch.tensor([0.3, 0.7]))
    model = GraphDMDBaseline(adjacency="laplacian").fit([_mutual(1, x) for x in starts])
    assert model.growth(truth[0]).recorded_growth is None
    assert "recordings" not in str(model.growth(truth[0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", GraphGrowthWarning)
        forecast = model.predict(truth[0], 20)
    assert torch.allclose(forecast[-1].x, truth[20].x, rtol=1e-3)
    # One long recording at rest says nothing about the many pairs.
    rest = _mutual(12, torch.tensor([1e-9, -1e-9]))
    mixed = [_mutual(1, x) for x in torch.randn(30, 2, generator=generator)]
    model = GraphDMDBaseline(adjacency="laplacian").fit([rest, *mixed])
    assert model.growth(truth[0]).recorded_growth is None


def test_feedback_that_holds_an_unstable_system_still_is_no_false_alarm() -> None:
    """The recordings stay bounded, and the model rightly has modes that grow."""
    edges = _network(30, 3, 0)
    dense = torch.zeros(30, 30, dtype=torch.float64)
    dense[edges[0], edges[1]] = 1.0
    laplacian = torch.diag(dense.sum(dim=1)) - dense
    step = torch.eye(30).double() * 1.2 - 0.1 * laplacian
    generator = torch.Generator().manual_seed(0)
    recordings = []
    for _ in range(4):
        x = torch.randn(30, dtype=torch.float64, generator=generator)
        states, inputs = [], []
        for _ in range(60):
            push = torch.randn(30, dtype=torch.float64, generator=generator)
            states.append(x)
            inputs.append(-4 * x + push)
            x = step @ x + 0.1 * inputs[-1]
        recordings.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack(states)[..., None],
                edges,
                control_inputs=torch.stack(inputs)[..., None],
                dtype=torch.float64,
            )
        )
    model = GraphDMDBaseline(adjacency="laplacian").fit(recordings)
    report = model.growth(recordings[0][0], steps=20)
    assert report.spectral_radius == pytest.approx(1.2, rel=1e-6)
    assert report.recorded_growth is None
    with warnings.catch_warnings():
        warnings.simplefilter("error", GraphGrowthWarning)
        model.predict(recordings[0][0], 20, controls=recordings[0].control_inputs[:20])
    found = select_graph_dmd(
        recordings,
        target=recordings[0][0],
        adjacency=("laplacian",),
        filter_degree=(1,),
        horizon=20,
    )
    assert found.rejected == 0


def test_rates_far_above_one_per_step_do_not_overflow() -> None:
    """Readings every second with a time step of an hour, and a burst of readings."""
    time = torch.arange(6, dtype=torch.float64)
    edges = [[0, 1], [1, 0]]

    def record(times: Tensor, noise: float) -> GraphSnapshotSequence:
        generator = torch.Generator().manual_seed(len(times))
        x = torch.exp(0.05 * times)[:, None] * torch.tensor([1.0, -1.0])
        x = x + noise * torch.randn(x.shape, dtype=x.dtype, generator=generator)
        return GraphSnapshotSequence.from_arrays(
            x[..., None], edges, timestamps=times, dtype=torch.float64
        )

    options = {"adjacency": "laplacian", "dictionary": "linear"}
    options["correct_noise"] = False
    hourly = GraphRateBaseline(time_step=3600 * 8, **options).fit(record(time, 0.0))
    assert hourly.growth(record(time, 0.0)[0]).recorded_growth == math.inf
    sessions = [record(torch.arange(40).double(), 1e-3) for _ in range(2)]
    burst = record(1e-3 * torch.arange(4, dtype=torch.float64), 1e-3)
    model = GraphRateBaseline(time_step=1.0, **options).fit([*sessions, burst])
    recorded = model.growth(burst[0]).recorded_growth
    assert recorded == pytest.approx(math.exp(0.05), rel=0.05)


def test_blocks_of_observables_give_the_same_growth(monkeypatch) -> None:
    from koopman_graph.baselines import growth

    generator = torch.Generator().manual_seed(0)
    x = torch.randn(30, 12, 2, dtype=torch.float64, generator=generator).cumsum(dim=0)
    whole = _growth(x, dictionary="quadratic", delays=2)
    monkeypatch.setattr(growth, "_VALUES_AT_ONCE", 1)
    assert _growth(x, dictionary="quadratic", delays=2) == pytest.approx(whole)


@pytest.mark.parametrize(
    ("selectable", "advice"), [(True, "select_graph_dmd"), (False, "Measure that hub")]
)
def test_the_warning_gives_advice_that_fits_the_model(
    selectable: bool, advice: str
) -> None:
    """The search cannot choose the settings of a model of rates."""
    with pytest.warns(GraphGrowthWarning, match=advice):
        warn_about_growth(1.5, 1.5, 20, recorded=1.0, selectable=selectable)


def test_the_stricter_rule_only_adds_warnings() -> None:
    """The reference is never larger than that of the training graphs."""
    for radius in (1.0, 1.05, 1.3, 2.0, math.inf):
        for training in (0.9, 1.1, 1.3):
            for recorded in (1.0, 1.1, 1.5):
                before = grows_beyond_training(radius, training, 20)
                after = grows_beyond_training(radius, training, 20, recorded=recorded)
                assert after or not before
    assert not grows_beyond_training(1.3, 1.3, 20)
    assert grows_beyond_training(1.3, 1.3, 20, recorded=1.0)
    assert not grows_beyond_training(1.3, 1.3, 20, recorded=1.3)
    # The search passes a lower limit, which holds for the training graphs only.
    assert not grows_beyond_training(1.05, 1.05, 20, recorded=1.0, limit=1.5)
    assert grows_beyond_training(1.05, 1.0, 20, recorded=1.0, limit=1.5)


@pytest.mark.parametrize("kinds", [False, True])
def test_the_search_passes_over_settings_that_explode_at_a_silent_hub(
    kinds: bool,
) -> None:
    recordings = _recordings(True, kinds=torch.arange(80) % 2 if kinds else None)
    options = {"adjacency": ("laplacian",), "filter_degree": (1,), "delays": (1,)}
    options["node_kinds"] = (kinds,)
    options |= {"dictionary": ("affine",), "ridge": (1e-8,), "horizon": 5}
    with pytest.raises(ValueError, match="allow_growth=True"):
        select_graph_dmd(recordings, target=recordings[0][0], **options)
    found = select_graph_dmd(
        recordings, target=recordings[0][0], allow_growth=True, **options
    )
    assert found.settings["adjacency"] == "laplacian"


def test_recordings_too_short_for_the_delays_do_not_switch_the_guard_off() -> None:
    """The fit does not use them, so ``predict`` would reject what the search chose."""
    edges = _network(80, 25, 0)
    long = [_heat(edges, 80, 30, seed, silent_hub=True) for seed in range(5)]
    pairs = [_heat(edges, 80, 1, 100 + seed, silent_hub=True) for seed in range(120)]
    options = {"adjacency": ("laplacian",), "filter_degree": (1,), "delays": (2,)}
    options |= {"dictionary": ("affine",), "horizon": 5}
    for recordings in (long, long + pairs):
        with pytest.raises(ValueError, match="allow_growth=True"):
            select_graph_dmd(recordings, target=long[0][0], **options)


def test_saved_and_older_models_keep_the_check(tmp_path: Path) -> None:
    recordings = _recordings(True)
    model = GraphDMDBaseline(time_step=STEP, adjacency="laplacian").fit(recordings)
    model.save(tmp_path / "model.safetensors")
    loaded = GraphDMDBaseline.load(tmp_path / "model.safetensors")
    copied = pickle.loads(pickle.dumps(model))
    for other in (loaded, copied):
        with pytest.warns(GraphGrowthWarning, match="recordings"):
            other.predict(recordings[0][0], 20)
    # A model from a version that did not measure the recordings compares as before.
    object.__setattr__(copied._training, "recorded_growth", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", GraphGrowthWarning)
        copied.predict(recordings[0][0], 20)
    assert copied.growth(recordings[0][0]).recorded_growth is None


def test_version_0_21_can_read_the_files(tmp_path: Path) -> None:
    """It passes the record of the training data on as arguments, so none may be new."""
    import json

    from safetensors import safe_open

    model = GraphDMDBaseline(time_step=STEP, adjacency="laplacian")
    model.fit(_recordings(False)).save(tmp_path / "model.safetensors")
    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as file:
        metadata = file.metadata()
    config = json.loads(metadata["config"])
    assert metadata["format_version"] == "3"
    assert "recorded_growth" not in config["training"]
    assert config["recorded_growth"] >= 1.0


def test_fits_in_pieces_measure_the_same_growth(monkeypatch) -> None:
    from koopman_graph.baselines import graph_dmd

    recordings = _recordings(True)
    whole = GraphDMDBaseline(time_step=STEP, adjacency="laplacian").fit(recordings)
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 2**8)
    monkeypatch.setattr(graph_dmd.GraphDMDBaseline, "_needs_pieces", lambda *_: True)
    pieces = GraphDMDBaseline(time_step=STEP, adjacency="laplacian").fit(recordings)
    graph = recordings[0][0]
    assert pieces.growth(graph).recorded_growth == whole.growth(graph).recorded_growth
