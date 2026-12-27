"""Large data are fitted piece by piece, with the result of a fit to all rows."""

from __future__ import annotations

import warnings

import pytest
import torch

from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence, MultiTrajectory
from koopman_graph.adaptation import KoopmanObserver
from koopman_graph.baselines import graph_dmd
from koopman_graph.identification._running import Moments

RING = torch.tensor([[0, 1, 2, 3, 4, 5, 1, 0], [1, 2, 3, 4, 5, 0, 0, 1]])


def recording(
    seed: int,
    *,
    level: float = 0.0,
    gaps: bool = False,
    inputs: bool = False,
    channels: int = 2,
    dynamic: bool = False,
    steps: int = 60,
) -> GraphSnapshotSequence:
    """Return a damped, driven motion on a small graph."""
    generator = torch.Generator().manual_seed(seed)
    edges = torch.cat([RING, RING.flip(0)], dim=1).unique(dim=1)
    x = torch.zeros(steps, 6, channels, dtype=torch.float64)
    x[0] = torch.randn(6, channels, generator=generator, dtype=torch.float64)
    u = torch.randn(steps, 6, 1, generator=generator, dtype=torch.float64)
    for t in range(steps - 1):
        neighbors = torch.zeros(6, channels, dtype=torch.float64).index_add_(
            0, edges[0], x[t][edges[1]]
        )
        noise = torch.randn(6, channels, generator=generator, dtype=torch.float64)
        x[t + 1] = 0.7 * x[t] + 0.08 * neighbors + 0.05 * noise
        if inputs:
            x[t + 1] += 0.3 * u[t]
    x = x + level * (1 + torch.arange(6, dtype=torch.float64))[None, :, None]
    masks = None
    if gaps:
        masks = torch.rand(steps, 6, generator=generator) > 0.15
        x = torch.where(masks[..., None], x, 1e3)
    options = {"control_inputs": u} if inputs else {}
    sequence = GraphSnapshotSequence.from_arrays(
        x, edges, observation_masks=masks, dtype=torch.float64, **options
    )
    if not dynamic:
        return sequence
    snapshots = [snapshot.clone() for snapshot in sequence]
    for index, snapshot in enumerate(snapshots):
        if index % 3 == 0:
            snapshot.edge_index = edges[:, 2:]
    return GraphSnapshotSequence(
        snapshots, allow_dynamic_topology=True, observation_masks=masks, **options
    )


CASES = {
    "plain": ({}, {}),
    "delays": ({"delays": 3}, {}),
    "far from zero": ({"delays": 2}, {"level": 50.0}),
    "gaps": ({"adjacency": "laplacian"}, {"gaps": True}),
    "gaps and level": ({"delays": 2}, {"gaps": True, "level": 5.0}),
    "inputs": ({}, {"inputs": True}),
    "quadratic": ({"dictionary": "quadratic"}, {"channels": 1}),
    "linear": ({"dictionary": "linear"}, {}),
    "hops": ({"filter_degree": 2, "adjacency": "dual_random_walk"}, {}),
    "without graph": ({"filter_degree": 0}, {}),
    "changing graph": ({"adjacency": "laplacian"}, {"dynamic": True}),
}


def fit_both_ways(
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, object],
    data: list[GraphSnapshotSequence],
    values: int = 1000,
) -> tuple[GraphDMDBaseline, GraphDMDBaseline]:
    """Fit once with all rows in memory and once in pieces."""
    settings = {"adjacency": "random_walk", **settings}
    whole = GraphDMDBaseline(**settings).fit(MultiTrajectory(data))
    calls = []
    original = GraphDMDBaseline._fit_in_pieces
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
    monkeypatch.setattr(graph_dmd, "_VALUES_PER_PIECE", values)
    monkeypatch.setattr(
        GraphDMDBaseline,
        "_fit_in_pieces",
        lambda self, *args: calls.append(1) or original(self, *args),
    )
    pieces = GraphDMDBaseline(**settings).fit(MultiTrajectory(data))
    assert calls, "the data were not read in pieces"
    return whole, pieces


@pytest.mark.parametrize("name", CASES)
def test_pieces_give_the_same_model(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Coefficients, summary, and what the model remembers agree."""
    settings, options = CASES[name]
    data = [recording(seed, **options) for seed in range(3)]
    whole, pieces = fit_both_ways(monkeypatch, settings, data)
    left, right = whole._stacked_factors(), pieces._stacked_factors()
    assert torch.allclose(left, right, atol=1e-8 * float(left.abs().max()), rtol=1e-7)
    for key, value in whole._sizes.items():
        assert torch.allclose(value, pieces._sizes[key], rtol=1e-9, atol=1e-12), key
    first, second = whole._training, pieces._training
    assert first is not None and second is not None
    for field in ("recordings", "steps", "rows", "left_out", "bridged"):
        assert getattr(first, field) == getattr(second, field), field
    assert first.residual == pytest.approx(second.residual, rel=1e-6)
    assert first.change == pytest.approx(second.change, rel=1e-6)
    if name != "hops":
        # There, both directions of the edges are the same, and rounding decides the
        # sign of terms that vanish.
        assert whole.summary() == pieces.summary()


def test_small_movement_around_a_large_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """A grid frequency of 50 Hz that moves by 0.02 keeps its digits."""
    data = [recording(seed, channels=1) for seed in range(4)]
    data = [
        GraphSnapshotSequence.from_arrays(
            torch.stack([snapshot.x for snapshot in item]) * 0.01 + 50.0,
            item.edge_index,
            dtype=torch.float64,
        )
        for item in data
    ]
    whole, pieces = fit_both_ways(monkeypatch, {"adjacency": "laplacian"}, data)
    assert torch.allclose(
        whole._stacked_factors()[0], pieces._stacked_factors()[0], rtol=1e-6
    )


def test_repeated_information(monkeypatch: pytest.MonkeyPatch) -> None:
    """Delays of noise-free data nearly repeat each other; forecasts still agree."""
    steps = torch.arange(200, dtype=torch.float64)[:, None, None]
    phase = torch.arange(6, dtype=torch.float64)[None, :, None]
    x = torch.sin(0.05 * steps + phase) + 0.3 * torch.cos(0.11 * steps - phase)
    data = [GraphSnapshotSequence.from_arrays(x, RING, dtype=torch.float64)]
    whole, pieces = fit_both_ways(monkeypatch, {"delays": 6, "filter_degree": 0}, data)
    history = [data[0][t] for t in range(5)]
    left, right = (
        torch.stack([g.x for g in model.predict(data[0][5], 20, history=history)])
        for model in (whole, pieces)
    )
    assert torch.allclose(left, right, atol=1e-5)


def test_dependent_inputs_are_noticed_in_pieces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inputs that follow from the state cause a warning, at the line of the user."""
    base = recording(0)
    x = torch.stack([snapshot.x for snapshot in base])
    data = [
        GraphSnapshotSequence.from_arrays(
            x, base.edge_index, control_inputs=2.0 * x[..., :1], dtype=torch.float64
        )
    ]
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
    monkeypatch.setattr(graph_dmd, "_VALUES_PER_PIECE", 500)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GraphDMDBaseline(adjacency="random_walk").fit(MultiTrajectory(data))
    texts = [item for item in caught if "follow from the" in str(item.message)]
    assert len(texts) == 1
    assert texts[0].filename == __file__


def test_no_rows_and_earlier_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed fit in pieces says why and keeps the earlier model."""
    good = recording(0)
    model = GraphDMDBaseline(adjacency="random_walk").fit(good)
    before = model._stacked_factors().clone()
    masks = torch.zeros(60, 6, dtype=torch.bool)
    masks[::2] = True
    empty = GraphSnapshotSequence.from_arrays(
        torch.stack([snapshot.x for snapshot in good]),
        good.edge_index,
        observation_masks=masks,
        dtype=torch.float64,
    )
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
    with pytest.raises(ValueError, match="no row to fit"):
        model.fit(empty)
    assert torch.equal(model._stacked_factors(), before)


def test_running_moments_match_direct_ones() -> None:
    """Means and squared deviations do not depend on how rows are split."""
    generator = torch.Generator().manual_seed(0)
    values = 1e6 + torch.randn(500, 3, generator=generator, dtype=torch.float64)
    group = torch.randint(0, 4, (500,), generator=generator)
    moments = Moments(5, 3)
    for start in range(0, 500, 37):
        moments.add(values[start : start + 37], group[start : start + 37])
    for index in range(4):
        rows = values[group == index]
        assert torch.allclose(moments.mean[index], rows.mean(dim=0), rtol=1e-14)
        squares = (rows - rows.mean(dim=0)).square().sum(dim=0)
        assert torch.allclose(moments.squares[index], squares, rtol=1e-6)
    assert float(moments.count[4]) == 0.0


def test_inputs_that_start_at_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows that are checked do not all come from the start of a recording."""
    generator = torch.Generator().manual_seed(0)
    data = []
    for _ in range(40):
        u = torch.randn(6, 6, 1, generator=generator, dtype=torch.float64)
        u[0] = 0.0
        x = torch.randn(6, 6, 1, generator=generator, dtype=torch.float64)
        for t in range(5):
            x[t + 1] = 0.8 * x[t] + 0.5 * u[t]
        data.append(
            GraphSnapshotSequence.from_arrays(
                x, RING, control_inputs=u, dtype=torch.float64
            )
        )
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
    # Every 29th row, while a recording has 30.
    monkeypatch.setattr(graph_dmd, "_MAX_INPUT_ROWS", 41)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GraphDMDBaseline(adjacency="random_walk").fit(MultiTrajectory(data))


def test_single_steps_far_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """Levels that differ far more than they move cause the same warning."""
    generator = torch.Generator().manual_seed(0)
    data = []
    for _ in range(30):
        first = 1e4 * torch.randn(6, 1, generator=generator, dtype=torch.float64)
        step = 1e-3 * torch.randn(6, 1, generator=generator, dtype=torch.float64)
        x = torch.stack([first, first + step])
        data.append(GraphSnapshotSequence.from_arrays(x, RING, dtype=torch.float64))
    for limit in (2**25, 1):
        monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", limit)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            GraphDMDBaseline(adjacency="random_walk").fit(MultiTrajectory(data))
        found = [item for item in caught if "differ much more" in str(item.message)]
        assert len(found) == 1
        assert found[0].filename == __file__


def test_functions_that_are_not_defined_at_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The number of functions is found with readings."""

    def dictionary(states: torch.Tensor) -> torch.Tensor:
        if not bool((states > 0).all()):
            raise ValueError("only positive values")
        return torch.cat([states, torch.log(states)], dim=-1)

    generator = torch.Generator().manual_seed(0)
    x = 5 + torch.rand(80, 6, 1, generator=generator, dtype=torch.float64)
    data = GraphSnapshotSequence.from_arrays(x, RING, dtype=torch.float64)
    options = {"adjacency": "random_walk", "dictionary": dictionary}
    whole = GraphDMDBaseline(**options).fit(data)
    monkeypatch.setattr(graph_dmd, "_MAX_VALUES_AT_ONCE", 1)
    pieces = GraphDMDBaseline(**options).fit(data)
    assert torch.allclose(
        whole._stacked_factors(), pieces._stacked_factors(), rtol=1e-5
    )


@pytest.mark.parametrize("used", [False, True])
def test_pickles_of_version_0_20(used: bool) -> None:
    """Models stored by the last release forecast and check for growth."""
    data = [recording(seed) for seed in range(3)]
    model = GraphDMDBaseline(adjacency="laplacian").fit(MultiTrajectory(data))
    expected = model.predict(data[0][0], 3)[-1].x
    radius = model.growth(data[0][0]).spectral_radius
    state = dict(model.__dict__)
    # That version stored graphs as plain tuples and did not know the other entries.
    for name in ("_noise", "node_kinds", "edge_kinds"):
        state.pop(name)
    state["_sizes"] = {k: v for k, v in state["_sizes"].items() if k != "center"}
    state["_training_graphs"] = [tuple(g[:3]) for g in model._training_graphs]
    state["_known_radii"] = [(*graph[:3], one) for graph, one in model._known_radii]
    if not used:
        state["_known_radii"] = []
    old = GraphDMDBaseline.__new__(GraphDMDBaseline)
    old.__setstate__(state)
    assert torch.equal(old.predict(data[0][0], 3)[-1].x, expected)
    assert old.growth(data[0][0]).spectral_radius == pytest.approx(radius)
    old.spectrum(data[1][0])
    with pytest.raises(RuntimeError, match="0.20 or earlier"):
        old.noise_levels()
    KoopmanObserver(old).filter(data[0])
