"""Known answers of the least-squares graph model on awkward data.

Offsets, dead sensors, absent nodes, systems at rest, one-way edges, and recordings of
unequal length must not change a law that is known exactly.
"""

from __future__ import annotations

import math
import pickle
import warnings
from dataclasses import replace

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.analysis import compute_spectrum
from koopman_graph.baselines import (
    GraphDMDBaseline,
    GraphGrowthWarning,
    select_graph_dmd,
)
from koopman_graph.baselines.growth import GROWTH_LIMIT, grows_beyond_training
from koopman_graph.baselines.selection import (
    _candidates,
    _channel_scale,
    _HeldOut,
    _Part,
    _Problems,
    _simplest,
    _split,
)
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.graph_utils import graph_laplacian_matvec
from koopman_graph.identification.graph_operator import RowBlock, solve_rows
from koopman_graph.operators import _growth as growth
from koopman_graph.operators.graph import GraphKoopmanOperator

K_SELF = torch.tensor([[0.90, -0.30], [0.30, 0.85]], dtype=torch.float64)
K_NBR = torch.tensor([[-0.04, 0.00], [0.02, -0.05]], dtype=torch.float64)


def _undirected(num_nodes: int, seed: int) -> Tensor:
    """Return a ring with random chords."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.rand(num_nodes, num_nodes, generator=generator) < 2.0 / num_nodes
    ring = torch.arange(num_nodes)
    dense[ring, (ring + 1) % num_nodes] = True
    dense = (dense | dense.T).fill_diagonal_(False)
    return dense.nonzero().T


def _directed(num_nodes: int, seed: int) -> Tensor:
    """Return a one-way ring with random one-way chords."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.rand(num_nodes, num_nodes, generator=generator) < 1.5 / num_nodes
    ring = torch.arange(num_nodes)
    dense[ring, (ring + 1) % num_nodes] = True
    return dense.fill_diagonal_(False).nonzero().T


def _chain(num_nodes: int) -> Tensor:
    """Return a chain in which every node reads the one before."""
    return torch.stack([torch.arange(1, num_nodes), torch.arange(num_nodes - 1)])


def _law(
    own: Tensor = K_SELF, neighbor: Tensor = K_NBR, adjacency: str = "laplacian"
) -> GraphKoopmanOperator:
    operator = GraphKoopmanOperator(len(own), adjacency=adjacency).double()
    operator.set_dense_matrices(own, neighbor)
    return operator


def _two_way_law(own: float, along: float, against: float) -> GraphKoopmanOperator:
    operator = GraphKoopmanOperator(1, adjacency="dual_random_walk").double()
    with torch.no_grad():
        for module, value in zip(
            [operator._self, *operator._coupling_factors()],
            (own, along, against),
            strict=True,
        ):
            module.K.fill_(value)
    return operator


def _run(
    law: GraphKoopmanOperator, edges: Tensor, steps: int, seed: int, noise: float = 0.0
) -> Tensor:
    """Return values with shape ``(steps, N, d)`` from a random start."""
    generator = torch.Generator().manual_seed(seed)
    shape = (int(edges.max()) + 1, law.latent_dim)
    state = torch.randn(shape, dtype=torch.float64, generator=generator)
    states = [state]
    with torch.no_grad():
        for _ in range(steps - 1):
            push = torch.randn(shape, dtype=torch.float64, generator=generator)
            states.append(law(states[-1], edges) + noise * push)
    return torch.stack(states)


def _record(values: Tensor, edges: Tensor, **options: object) -> GraphSnapshotSequence:
    options.setdefault("dtype", torch.float64)
    return GraphSnapshotSequence.from_arrays(values, edges, **options)


def _recordings(count: int = 4, steps: int = 25, **options: float) -> list:
    return [
        _record(
            _run(_law(), _undirected(14, seed), steps, seed, **options),
            _undirected(14, seed),
        )
        for seed in range(count)
    ]


# --- offsets and units


def test_offsets_do_not_change_the_fit_or_the_choice() -> None:
    """50 Hz +- 0.02 gives the same dynamics as 0 +- 1."""

    def shifted(offset: float, size: float) -> MultiTrajectory:
        return MultiTrajectory(
            [
                _record(
                    offset + size * _run(_law(), _undirected(15, s), 60, s, noise=0.02),
                    _undirected(15, s),
                )
                for s in range(4)
            ]
        )

    plain = GraphDMDBaseline(adjacency="laplacian").fit(shifted(0.0, 1.0))
    moved = GraphDMDBaseline(adjacency="laplacian").fit(shifted(50.0, 0.02))
    assert torch.allclose(plain.operator.K_self[:2, :2], K_SELF, atol=0.02)
    for name in ("K_self", "K_nbr"):
        expected = getattr(plain.operator, name)[:2, :2]
        found = getattr(moved.operator, name)[:2, :2]
        assert torch.allclose(found, expected, atol=1e-6)
    options = {"horizon": 8, "delays": (1, 2), "dictionary": ("affine",)}
    first = select_graph_dmd(shifted(0.0, 1.0), **options)
    second = select_graph_dmd(shifted(50.0, 0.02), **options)
    assert first.settings == second.settings
    assert first.error == pytest.approx(second.error, rel=1e-3)


def _levels(spread: float, seed: int, steps: int = 60) -> GraphSnapshotSequence:
    """Return water levels that move by centimeters around very different means.

    The next level is ``1.97 x - 0.97 x[-1] - 0.06 (L(x) - L(x[-1]))`` plus noise.
    """
    generator = torch.Generator().manual_seed(seed)
    edges = _undirected(15, seed)
    draw = {"generator": generator, "dtype": torch.float64}
    level = spread * torch.randn(15, 1, **draw)
    speed = 0.02 * torch.randn(15, 1, **draw)
    states = [level]
    for _ in range(steps - 1):
        coupling = graph_laplacian_matvec(edges, speed)
        speed = 0.97 * speed - 0.06 * coupling + 4e-4 * torch.randn(15, 1, **draw)
        states.append(states[-1] + speed)
    return _record(torch.stack(states), edges)


@pytest.mark.parametrize("spread", [0.0, 3.0, 300.0, 1e5])
@pytest.mark.filterwarnings("error")
def test_different_levels_of_the_nodes_do_not_matter(spread: float) -> None:
    """Neither for the fit nor for the choice of the settings."""
    recordings = [_levels(spread, seed) for seed in range(4)]
    model = GraphDMDBaseline(adjacency="laplacian", delays=2).fit(recordings)
    found = model.coefficients()["x0"]
    assert found["x0"] == pytest.approx(1.97, abs=0.01)
    assert found["x0[-1]"] == pytest.approx(-0.97, abs=0.01)
    assert found["L(x0)"] == pytest.approx(-0.06, abs=0.005)
    result = select_graph_dmd(recordings, horizon=5)
    assert result.settings["adjacency"] == "laplacian"
    assert result.settings["delays"] == 2
    assert result.error < 0.06


@pytest.mark.parametrize("level", [0.0, 1e2, 1e5])
def test_compressed_rows_keep_small_movements(level: float) -> None:
    """Three columns that differ by 1e-3 of their movement, on top of large levels."""
    generator = torch.Generator().manual_seed(0)
    draw = {"generator": generator, "dtype": torch.float64}
    noise = torch.randn(3000, 4, **draw)
    levels = level * torch.randn(50, 1, **draw).repeat_interleave(60, dim=0)
    first = levels + noise[:, :1]
    columns = [first, first + 1e-3 * noise[:, 1:2], first + 1e-3 * noise[:, 2:3]]
    design = torch.cat([*columns, noise[:, 3:], torch.ones_like(first)], dim=1)
    truth = torch.tensor([[1.7, -0.9, 0.2, 0.3, 4.0]], dtype=torch.float64)
    movement = design.square().sum(dim=0)
    rows = RowBlock(design, design @ truth.T, movement, len(design), constant=4)
    small = rows.compress()
    assert len(small.design) == 6
    assert small.count == 3000
    nothing = replace(rows, design=design[:0], target=rows.target[:0], count=0)
    solution = small.solve_with(nothing, 0.0, 0.0)
    assert torch.allclose(solution, truth, atol=1e-4)
    direct = rows.solve_with(nothing, 0.0, 1e-9)
    assert torch.allclose(small.solve_with(nothing, 0.0, 1e-9), direct, atol=1e-6)


@pytest.mark.parametrize("shape", [(600, 250), (600, 300), (700, 450), (575, 242)])
def test_compression_does_not_crash(shape: tuple[int, int]) -> None:
    """LAPACK's QR of macOS 26 writes out of bounds for these shapes."""
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(shape, dtype=torch.float64, generator=generator)
    values[:, 0] = 1.0
    width = shape[1] - 5
    movement = torch.ones(width, dtype=torch.float64)
    rows = RowBlock(values[:, :width], values[:, width:], movement, shape[0], 0)
    for _ in range(5):
        small = rows.compress()
    products = torch.cat([small.design, small.target], dim=1)
    assert torch.allclose(products.T @ products, values.T @ values, atol=1e-9)


def test_levels_need_more_than_one_step_per_recording() -> None:
    """With one step, a level looks like movement; ``fit`` says so."""
    short = [_levels(30.0, seed, steps=3) for seed in range(60)]
    with pytest.warns(UserWarning, match="Use longer recordings"):
        GraphDMDBaseline(adjacency="laplacian", delays=2).fit(short)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        long = [_levels(30.0, seed, steps=4) for seed in range(60)]
        model = GraphDMDBaseline(adjacency="laplacian", delays=2).fit(long)
        # Pairs of snapshots from random states are fine.
        pairs = _recordings(40, 2)
        exact = GraphDMDBaseline(adjacency="laplacian").fit(pairs)
    assert model.coefficients()["x0"]["L(x0)"] == pytest.approx(-0.06, abs=0.005)
    assert torch.allclose(exact.operator.K_self[:2, :2], K_SELF, atol=1e-6)


def test_dependent_channels_do_not_disturb_a_search_without_ridge() -> None:
    """Rounding in the compressed rows must not pass for data."""
    recordings = []
    for seed in range(4):
        edges = _undirected(15, seed)
        values = _run(_law(), edges, 40, seed, noise=0.02)
        both = torch.cat([values, 2 * values[..., :1] + 1], dim=-1)
        recordings.append(_record(both, edges))
    result = select_graph_dmd(recordings, horizon=5, ridge=(0.0,))
    assert result.settings["adjacency"] == "laplacian"
    assert max(row["error"] for row in result.table) < 1.0


def test_known_constants_of_the_nodes_keep_their_effect() -> None:
    """A channel that never moves is measured by its variation between nodes."""
    generator = torch.Generator().manual_seed(0)
    recordings = []
    for seed in range(3):
        edges = _undirected(15, seed)
        size = 1e4 * torch.randn(15, 1, dtype=torch.float64, generator=generator)
        state = torch.randn(15, 1, dtype=torch.float64, generator=generator)
        states = [state]
        for _ in range(20):
            coupling = graph_laplacian_matvec(edges, states[-1])
            states.append(0.9 * states[-1] - 0.05 * coupling + 1e-5 * size)
        values = torch.stack([torch.cat([x, size], dim=1) for x in states])
        recordings.append(_record(values, edges))
    model = GraphDMDBaseline(adjacency="laplacian", ridge=1e-6).fit(recordings)
    found = model.coefficients(["x", "size"])["x"]
    assert found["size"] == pytest.approx(1e-5, rel=1e-3)
    assert found["x"] == pytest.approx(0.9, abs=1e-4)


def test_summary_judges_terms_by_levels_and_by_movement() -> None:
    """A term is shown if it matters for either."""
    edges = _undirected(15, 0)
    generator = torch.Generator().manual_seed(0)
    draw = {"generator": generator, "dtype": torch.float64}
    level = 1e3 * torch.randn(15, 1, **draw)
    height, speed = level, torch.randn(15, 1, **draw)
    states = []
    for _ in range(80):
        states.append(torch.cat([height, speed], dim=1))
        push = torch.randn(15, 1, **draw)
        # Speed moves the height by far less than the levels differ. The levels drive
        # the speed, although their movement hardly does.
        moved = 0.95 * height + 0.05 * level + 0.01 * speed
        height, speed = moved, 0.5 * speed + 2e-4 * height + push
    data = _record(torch.stack(states), edges)
    options = {"adjacency": "laplacian", "filter_degree": 0}
    text = GraphDMDBaseline(**options).fit(data).summary(["h", "v"])
    height_line, speed_line = text.split("\n")[5:7]
    assert "v" in height_line.split("=")[1]
    assert " h" in speed_line.split("=")[1]


def test_summary_shows_the_coupling_of_data_with_an_offset() -> None:
    recordings = [
        _record(
            50.0 + 0.02 * _run(_law(), _undirected(15, s), 40, s), _undirected(15, s)
        )
        for s in range(3)
    ]
    text = GraphDMDBaseline(adjacency="laplacian").fit(recordings).summary(["f", "v"])
    assert "f = +0.9 f -0.3 v +20 1 -0.04 L(f)\n" in text
    assert "v = +0.3 f +0.85 v -7.5 1 +0.02 L(f) -0.05 L(v)\n" in text


def test_a_dictionary_without_a_constant_warns_about_offsets() -> None:
    edges = _undirected(15, 0)
    data = _record(300.0 + _run(_law(), edges, 40, 0, noise=0.02), edges)
    with pytest.warns(UserWarning, match="move little compared with their size"):
        GraphDMDBaseline(adjacency="laplacian", dictionary="linear", ridge=1e-6).fit(
            data
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GraphDMDBaseline(adjacency="laplacian", ridge=1e-6).fit(data)
        # Zero-mean data are not a reason to warn, whatever the ridge.
        centered = _record(_run(_law(), edges, 40, 0, noise=0.02), edges)
        GraphDMDBaseline(adjacency="laplacian", dictionary="linear", ridge=0.1).fit(
            centered
        )
    levels = _levels(30.0, 0)
    with pytest.warns(UserWarning, match="Subtract the mean of every node"):
        GraphDMDBaseline(adjacency="laplacian", dictionary="linear").fit(levels)


def test_an_independent_input_with_an_offset_is_not_reported() -> None:
    """300 +- 0.2 is explained by the constant except for its variation."""
    generator = torch.Generator().manual_seed(0)
    edges = _undirected(15, 0)
    drive = 0.2 * torch.randn(60, 15, 1, dtype=torch.float64, generator=generator)
    law, effect = _law(), torch.tensor([[2.5, 0.5]], dtype=torch.float64)
    states = [torch.randn(15, 2, dtype=torch.float64, generator=generator)]
    with torch.no_grad():
        for step in range(59):
            states.append(law(states[-1], edges) + drive[step] @ effect)
    data = _record(torch.stack(states), edges, control_inputs=300.0 + drive)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = GraphDMDBaseline(adjacency="laplacian").fit(data)
    assert torch.allclose(model.operator._self.B[:, :2], effect, atol=1e-5)


# --- missing readings and absent nodes


@pytest.mark.parametrize("adjacency", ["laplacian", "dual_random_walk"])
@pytest.mark.parametrize("gaps", [False, True])
def test_search_solves_the_same_problems_as_the_model(
    adjacency: str, gaps: bool
) -> None:
    """Coefficients agree for every number of hops and delays, on one-way edges too."""
    recordings = []
    for seed in range(3):
        edges = _directed(12, seed) if "dual" in adjacency else _undirected(12, seed)
        values = 5.0 + _run(_law(), edges, 40, seed, noise=0.05)
        options = {}
        if gaps:
            generator = torch.Generator().manual_seed(seed)
            seen = torch.rand(40, 12, generator=generator) > 0.1
            values = torch.where(seen[..., None], values, -7.0)
            options["observation_masks"] = seen
        recordings.append(_record(values, edges, **options))
    candidates = _candidates(
        recordings,
        adjacency=(adjacency,),
        filter_degree=(0, 1, 2, 3),
        delays=(1, 2),
        dictionary=("affine",),
        ridge=(1e-8, 1e-4),
    )
    problems = _Problems(recordings, candidates, 0)
    for choice in candidates:
        model = GraphDMDBaseline(**choice.as_arguments())
        expected = model.fit(MultiTrajectory(recordings))._stacked_factors()
        assert torch.allclose(problems.fit(choice, range(3)), expected, atol=1e-6)


def test_search_survives_a_dead_sensor() -> None:
    """Every node is within three hops of the dead one, but not within one."""
    recordings = []
    for seed in range(4):
        edges = _undirected(15, seed)
        seen = torch.ones(30, 15, dtype=torch.bool)
        seen[:, 3] = False
        values = _run(_law(), edges, 30, seed, noise=0.02)
        recordings.append(
            _record(
                torch.where(seen[..., None], values, 0.0), edges, observation_masks=seen
            )
        )
    result = select_graph_dmd(MultiTrajectory(recordings), horizon=5)
    assert result.settings["adjacency"] == "laplacian"
    assert result.settings["filter_degree"] == 1
    assert result.model.coefficients()["x0"]["L(x0)"] == pytest.approx(-0.04, abs=5e-3)


@pytest.mark.parametrize("hops", [1, 2])
@pytest.mark.parametrize("filler", [0.0, 1e4])
def test_values_of_absent_nodes_are_never_read(hops: int, filler: float) -> None:
    """Not when the node returns, nor next to a gap, nor two hops away."""
    edges = _undirected(16, 1)
    law = GraphKoopmanOperator(2, adjacency="laplacian", filter_degree=hops).double()
    with torch.no_grad():
        for module, matrix in zip(
            [law._self, *law._coupling_factors()],
            (K_SELF, K_NBR, 0.1 * K_NBR)[: hops + 1],
            strict=True,
        ):
            module.K.copy_(matrix)
    values = _run(law, edges, 40, 0)
    present = torch.ones(40, 16, dtype=torch.bool)
    present[10:20, 5] = False
    seen = torch.ones(40, 16, dtype=torch.bool)
    seen[9, 5] = False  # The last reading before it leaves is missing too.
    hidden = ~(present & seen)
    # While the node is absent, its neighbors do not read it.
    without = edges[:, (edges != 5).all(dim=0)]
    with torch.no_grad():
        for step in range(9, 39):
            graph = without if not present[step + 1, 5] else edges
            values[step + 1] = law(values[step], graph)
    values = torch.where(hidden[..., None], filler, values)
    snapshots = [
        Data(x=values[t], edge_index=edges if present[t, 5] else without)
        for t in range(40)
    ]
    data = GraphSnapshotSequence(
        snapshots,
        observation_masks=seen,
        presence_masks=present,
        allow_dynamic_topology=True,
        allow_node_churn=True,
    )
    model = GraphDMDBaseline(
        adjacency="laplacian", filter_degree=hops, dictionary="linear", ridge=0.0
    ).fit(data)
    assert torch.allclose(model.operator.K_self, K_SELF, atol=1e-7)
    assert torch.allclose(model.operator.K_nbr, K_NBR, atol=1e-7)
    # Missing are the 12 steps from or to a hidden value of the node, and the rows that
    # would read it in the step in which it returns.
    dense = torch.eye(16, dtype=torch.bool)
    dense[edges[0], edges[1]] = True
    reach = torch.linalg.matrix_power(dense.double(), hops)[:, 5] > 0
    assert model._training.rows == 39 * 16 - 12 - (int(reach.sum()) - 1)


@pytest.mark.parametrize("split", [True, False])
def test_the_filler_of_a_gap_does_not_decide_about_the_search(split: bool) -> None:
    """Neither where a recording is cut, nor before the first reading of a node."""
    generator = torch.Generator().manual_seed(0)
    recordings = []
    for seed in range(1 if split else 3):
        edges = _undirected(15, seed)
        steps = 200 if split else 40
        values = 60.0 + _run(_law(), edges, steps, seed, noise=0.3)
        seen = torch.ones(steps, 15, dtype=torch.bool)
        for node in range(15):
            starts = torch.nonzero(torch.rand(steps, generator=generator) < 0.02)
            for start in [0] * (node < 3) + starts[:, 0].tolist():
                seen[start : start + 7, node] = False
        recordings.append((values, seen, edges))
    results = []
    for filler in (0.0, 60.0, 1e6):
        data = [
            _record(
                torch.where(seen[..., None], values, filler),
                edges,
                observation_masks=seen,
            )
            for values, seen, edges in recordings
        ]
        results.append(select_graph_dmd(data, horizon=6))
    assert results[0].settings["adjacency"] == "laplacian"
    for other in results[1:]:
        assert other.settings == results[0].settings
        assert other.error == pytest.approx(results[0].error, rel=1e-6)
        for row, same in zip(other.table, results[0].table, strict=True):
            assert row["error"] == pytest.approx(same["error"], rel=1e-4)


@pytest.mark.parametrize("late", ["all", "one"])
def test_a_late_first_reading_does_not_count_against_delays(late: str) -> None:
    """Before it, a delay vector contains no value that the model could know."""
    full, gappy, cut = [], [], []
    for seed in range(4):
        edges = _undirected(15, seed)
        # Only the position of an oscillator is measured, so several delays help.
        values = 50.0 + _run(_law(), edges, 60, seed, noise=0.02)[..., :1]
        seen = torch.ones(60, 15, dtype=torch.bool)
        seen[:1, : 15 if late == "all" else 1] = False
        full.append(_record(values, edges))
        cut.append(_record(values[1:], edges))
        gappy.append(
            _record(
                torch.where(seen[..., None], values, 0.0), edges, observation_masks=seen
            )
        )
    results = [select_graph_dmd(data, horizon=10) for data in (full, gappy, cut)]
    best = [
        min(row["error"] for row in result.table if row["delays"] == 4)
        for result in results
    ]
    # The starting points differ a little. Scored from an invented value, 4 delays would
    # be worse than repeating the last one.
    assert max(best) < 0.2
    assert {result.settings["adjacency"] for result in results} == {"laplacian"}
    assert min(result.settings["delays"] for result in results) > 1


@pytest.mark.parametrize("silent", [True, False])
def test_recordings_without_information_do_not_replace_the_good_one(
    silent: bool,
) -> None:
    """Whether the system is at rest in the second one, or nothing was measured."""
    edges, other = _undirected(14, 0), _undirected(14, 1)
    good = _record(_run(_law(), edges, 100, 0, noise=0.05), edges)
    seen = torch.full((100, 14), not silent)
    options = {"observation_masks": seen} if silent else {}
    useless = _record(torch.zeros(100, 14, 2), other, **options)
    alone = select_graph_dmd(good, horizon=8)
    for recordings in ([good, useless], [useless, good]):
        result = select_graph_dmd(recordings, horizon=8)
        assert result.folds == alone.folds
        assert result.settings["adjacency"] == alone.settings["adjacency"]
        assert result.error == pytest.approx(alone.error, rel=0.2)


def test_a_long_recording_at_rest_does_not_set_the_horizon() -> None:
    edges = _undirected(14, 0)
    good = _record(_run(_law(), edges, 60, 0, noise=0.05), edges)
    rest = _record(torch.zeros(400, 14, 2), edges)
    assert select_graph_dmd(good).horizon == 7
    assert select_graph_dmd([good, rest]).horizon == 7


def test_a_late_node_does_not_make_a_recording_move() -> None:
    """All come to rest after 10 steps. One is measured only from step 40 on."""
    edges = _undirected(6, 0)
    values = torch.arange(6.0)[None, :, None].expand(60, -1, -1).double().clone()
    values[:10] += torch.linspace(1, 0.1, 10).double()[:, None, None]
    seen = torch.ones(60, 6, dtype=torch.bool)
    seen[:40, 5] = False
    part = _Part.of(_record(values, edges, observation_masks=seen))
    assert part.moving_length(torch.ones(1).double()) == 11
    rest = _Part.of(_record(values[20:], edges))
    assert rest.moving_length(torch.ones(1).double()) == 0


def test_a_constant_of_the_nodes_is_not_scored_if_one_starts_late() -> None:
    """The stand-in before the first reading is not a change of the channel."""
    edges = _undirected(14, 0)
    size = torch.arange(14.0, dtype=torch.float64)[:, None] / 3
    values = torch.cat([_run(_law(), edges, 30, 0), size.expand(30, -1, -1)], dim=-1)
    seen = torch.ones(30, 14, dtype=torch.bool)
    seen[:4, 2] = False
    scale = _channel_scale([_Part.of(_record(values, edges, observation_masks=seen))])
    assert torch.isfinite(scale).tolist() == [True, True, False]


def test_gaps_are_filled_from_the_past_and_the_neighbors() -> None:
    """A node counts only after its first reading. Until then others stand in."""
    values = torch.tensor([[1.0, 3.0, 9.0], [2.0, 9.0, 9.0], [9.0, 5.0, 7.0]])
    seen = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 1, 1]], dtype=torch.bool)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    part = _Part.of(_record(values[..., None], edges, observation_masks=seen))
    known = torch.tensor([[1.0, 3.0, 2.0], [2.0, 3.0, 2.5], [2.0, 5.0, 7.0]])
    assert torch.equal(part.known[..., 0], known.double())
    assert part.started.tolist() == [[True, True, False]] * 2 + [[True] * 3]
    late = part.slice(1, 3)
    assert torch.equal(late.known[..., 0], known[1:].double())
    held_out = _HeldOut(part, torch.ones(1).double(), 1, 1)
    # From step 0 only node 0 has a reading ahead. From step 1 it is node 1.
    assert held_out.scored.tolist() == [[[True, False, False], [False, True, False]]]
    assert held_out.reference == pytest.approx(1.0 + 4.0)


def test_search_forecasts_absent_nodes_as_the_model_does() -> None:
    """The scores are those of ``predict`` with the known graphs and presence."""
    edges = _undirected(12, 0)
    present = torch.ones(30, 12, dtype=torch.bool)
    present[8:14, 5] = False
    without = edges[:, (edges != 5).all(dim=0)]
    values = _run(_law(), edges, 30, 0, noise=0.1)
    values[8:14, 5] = values[7, 5]  # The search repeats the last reading.
    snapshots = [
        Data(x=values[t], edge_index=edges if present[t, 5] else without)
        for t in range(30)
    ]
    data = GraphSnapshotSequence(
        snapshots,
        presence_masks=present,
        allow_dynamic_topology=True,
        allow_node_churn=True,
    )
    choice = _candidates(
        [data],
        adjacency=("laplacian",),
        filter_degree=(1,),
        delays=(2,),
        dictionary=("affine",),
        ridge=(1e-8,),
    )[0]
    model = GraphDMDBaseline(**choice.as_arguments()).fit(data)
    scale = torch.tensor([2.0, 0.5], dtype=torch.float64)
    held_out = _HeldOut(_Part.of(data), scale, 9, 2)
    expected = 0.0
    for start in held_out.origins.tolist():
        forecast = model.predict(
            data[start],
            9,
            history=[data[start - 1]],
            future_topologies=data[start + 1 : start + 10],
            future_presence=present[start + 1 : start + 10],
        )
        for step, graph in enumerate(forecast):
            time = start + 1 + step
            error = (graph.x - values[time]).square() / scale
            expected += float(error[present[time]].sum())
    found = held_out.error(model._stacked_factors(), choice)
    assert found == pytest.approx(expected, rel=1e-9)


def test_bridged_rows_with_full_weight_count_like_others() -> None:
    """Also for the size of the penalty, which depends on their movement."""
    generator = torch.Generator().manual_seed(0)
    design = torch.randn(200, 4, dtype=torch.float64, generator=generator)
    design = design * torch.linspace(1, 9, 200)[:, None]
    design[:, 3] = 1.0
    target = design @ torch.arange(1.0, 9.0).double().reshape(4, 2)
    moved = (0.3 * design).square()

    def rows(start: int, stop: int) -> RowBlock:
        part = slice(start, stop)
        sizes = moved[part].sum(dim=0)
        return RowBlock(design[part], target[part], sizes, stop - start, constant=3)

    whole, nothing = rows(0, 200), rows(0, 0)
    together = rows(0, 50).solve_with(rows(50, 200), 1.0, 0.5)
    assert torch.allclose(together, whole.solve_with(nothing, 0.0, 0.5), atol=1e-10)
    assert not torch.allclose(together, whole.solve_with(nothing, 0.0, 0.0), atol=0.01)


@pytest.mark.parametrize("ridge", [0.0, 1e-8])
@pytest.mark.parametrize("noise", [0.0, 0.3])
def test_a_constant_channel_does_not_decide_about_bridged_rows(
    noise: float, ridge: float
) -> None:
    """It is exact in every row. What counts is how well the others fit."""
    edges = _undirected(20, 0)
    law = _law(K_SELF[:1, :1], torch.tensor([[-0.1]], dtype=torch.float64))
    values = _run(law, edges, 60, 0, noise=noise)
    size = torch.arange(20.0, dtype=torch.float64)[:, None].expand(60, -1, -1)
    generator = torch.Generator().manual_seed(0)
    seen = torch.rand(60, 20, generator=generator) > 0.1
    values = torch.where(seen[..., None], torch.cat([values, size], dim=-1), 0.0)
    data = _record(values, edges, observation_masks=seen)
    problem, _ = GraphDMDBaseline(adjacency="laplacian")._regression(data, None, 0)
    moved = problem.movement().square()
    exact, bridged = (
        RowBlock(
            problem.design[rows],
            problem.target[rows],
            moved[rows].sum(dim=0),
            int(rows.sum()),
            constant=2,
        )
        for rows in (~problem.bridged, problem.bridged)
    )
    _, weight = solve_rows(exact, bridged, ridge=ridge, channels=2)
    if noise:
        assert 0.3 < weight <= 1.0
    else:
        assert weight < 1e-6


def test_long_gaps_are_not_bridged() -> None:
    """Half of the sensors die early; the coupling stays close to the truth."""
    edges = _undirected(20, 0)
    law = _law(
        torch.tensor([[0.8]], dtype=torch.float64),
        torch.tensor([[-0.1]], dtype=torch.float64),
    )
    values = _run(law, edges, 200, 0, noise=0.1)
    seen = torch.ones(200, 20, dtype=torch.bool)
    seen[5:, 7] = False
    data = _record(
        torch.where(seen[..., None], values, 0.0), edges, observation_masks=seen
    )
    model = GraphDMDBaseline(adjacency="laplacian").fit(data)
    neighbors = int((edges[0] == 7).sum())
    rows = 199 * 19 + 4  # All transitions between two readings.
    # Readings of the neighbors count while the last reading is at most 5 steps old.
    assert model._training.rows == rows - neighbors * (199 - 10)
    coupling = model.coefficients()["x0"]["L(x0)"]
    assert coupling == pytest.approx(-0.1, abs=0.01)


# --- growth on graphs with one-way edges


@pytest.mark.parametrize("adjacency", ["random_walk", "laplacian", "symmetric"])
@pytest.mark.parametrize("weighted", [False, True])
def test_groups_of_nodes_give_all_modes_of_a_one_way_graph(
    adjacency: str, weighted: bool
) -> None:
    """Dense eigenvalues agree on small graphs with cycles, loops, and trees."""
    for seed in range(5):
        generator = torch.Generator().manual_seed(seed)
        dense = torch.rand(40, 40, generator=generator) < 0.03
        edges = dense.nonzero().T
        weight = None
        if weighted:
            weight = 0.1 + torch.rand(edges.shape[1], generator=generator).double()
        operator = GraphKoopmanOperator(2, adjacency=adjacency, filter_degree=2)
        operator = operator.double()
        with torch.no_grad():
            for parameter in operator.parameters():
                parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
        network = operator.effective_matrix(edges, 40, edge_weight=weight)
        exact = float(torch.linalg.eigvals(network.detach()).abs().max())
        found = growth.network_spectral_radius(operator, edges, 40, weight)
        assert found == pytest.approx(exact, rel=1e-6)


@pytest.mark.parametrize("num_nodes", [100, 500, 520, 3000])
def test_long_one_way_chains_do_not_raise_false_alarms(num_nodes: int) -> None:
    """A triangular matrix has the modes of a single node, however long the chain."""
    law = _law(torch.tensor([[0.5]]), torch.tensor([[0.9]]), "random_walk")
    radius = growth.network_spectral_radius(law, _chain(num_nodes), num_nodes, None)
    assert radius == pytest.approx(0.5)
    data = MultiTrajectory(
        [_record(_run(law, _chain(n), 12, n), _chain(n)) for n in (8, 9, 10)]
    )
    model = GraphDMDBaseline(adjacency="random_walk", dictionary="linear").fit(data)
    start = Data(x=torch.randn(num_nodes, 1).double(), edge_index=_chain(num_nodes))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.predict(start, 20)


@pytest.mark.parametrize("num_nodes", [100, 400, 520, 2000])
def test_modes_of_a_chain_with_weak_influence_against_the_flow(num_nodes: int) -> None:
    """The exact radius is ``a + 2 sqrt(b c) cos(π / (n + 1))``.

    A general eigenvalue solver returns 1.09 for 100 nodes.
    """
    law = _two_way_law(0.6, 0.7, 0.02)
    exact = 0.6 + 2 * math.sqrt(0.7 * 0.02) * math.cos(math.pi / (num_nodes + 1))
    found = growth.network_spectral_radius(law, _chain(num_nodes), num_nodes, None)
    # Above 512 states it is an estimate.
    tolerance = 1e-6 if num_nodes <= 512 else 5e-3
    assert found == pytest.approx(exact, rel=tolerance)


@pytest.mark.parametrize("num_nodes", [30, 300, 1000, 1500])
@pytest.mark.parametrize("own", [0.95, 0.5])
def test_modes_of_a_chain_with_unequal_weights(num_nodes: int, own: float) -> None:
    """Weights 1 along and 0.1 against the flow. A plain solver reports 1.15."""
    chain = _chain(num_nodes)
    edges = torch.cat([chain, chain.flip(0)], dim=1)
    ones = torch.ones(num_nodes - 1, dtype=torch.float64)
    weight = torch.cat([ones, 0.1 * ones])
    law = _law(torch.tensor([[own]]), torch.tensor([[-1.2]]))
    dense = law.effective_matrix(edges, num_nodes, edge_weight=weight).detach()
    # A tridiagonal matrix has the eigenvalues of a symmetric one.
    off = (dense.diagonal(1) * dense.diagonal(-1)).sqrt()
    symmetric = torch.diag(dense.diagonal())
    symmetric = symmetric + torch.diag(off, 1) + torch.diag(off, -1)
    exact = float(torch.linalg.eigvalsh(symmetric).abs().max())
    found = growth.network_spectral_radius(law, edges, num_nodes, weight)
    # Above 1024 nodes it is an estimate.
    tolerance = 1e-6 if num_nodes <= 1024 else 5e-3
    assert found == pytest.approx(exact, rel=tolerance)


@pytest.mark.parametrize("num_nodes", [60, 170, 700])
def test_modes_of_a_ring_with_a_preferred_direction(num_nodes: int) -> None:
    """All nodes are equal, so equal values grow by ``a + b + c``.

    Units that grow along the ring would not match where it closes.
    """
    law = _two_way_law(0.6, 0.7, 0.02)
    nodes = torch.arange(num_nodes)
    ring = torch.stack([nodes, (nodes + 1) % num_nodes])
    found = growth.network_spectral_radius(law, ring, num_nodes, None)
    assert found == pytest.approx(1.32, rel=1e-6 if num_nodes <= 512 else 5e-3)


def test_units_balance_a_chain_next_to_a_ring() -> None:
    """On the ring the best units are equal; along the chain they grow by a factor."""
    nodes = torch.arange(40)
    ring = torch.stack([nodes, (nodes + 1) % 40])
    links = torch.cat([ring, 40 + _chain(50)], dim=1)
    both = torch.cat([links, links.flip(0)], dim=1)
    strengths = torch.cat([torch.full((89,), 0.7), torch.full((89,), 0.02)]).double()
    units = growth._balancing_units(both, strengths, 90)
    assert torch.allclose(units[:40], units[:1], atol=1e-6)
    step = 0.5 * math.log(0.7 / 0.02)
    assert torch.allclose(units[40:].diff(), torch.tensor(step).double(), atol=1e-6)


def test_a_link_from_end_to_start_does_not_break_the_balance() -> None:
    """In the units of the chain alone this link would have a factor of 1e80."""
    chain = _chain(400)
    edges = torch.cat([chain, chain.flip(0), torch.tensor([[0], [399]])], dim=1)
    ones = torch.ones(399, dtype=torch.float64)
    weight = torch.cat([ones, 0.1 * ones, ones[:1]])
    law = _law(torch.tensor([[0.5]]), torch.tensor([[0.4]]), "random_walk")
    found = growth.network_spectral_radius(law, edges, 400, weight)
    # The rows of the averages add up to 1, so equal values are the fastest mode.
    assert found == pytest.approx(0.9, rel=1e-6)


def test_two_way_estimates_agree_with_small_networks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for seed in range(6):
        generator = torch.Generator().manual_seed(seed)
        edges = _directed(40, seed)
        weight = 0.1 + torch.rand(edges.shape[1], generator=generator).double()
        operator = GraphKoopmanOperator(
            2, adjacency="dual_random_walk", filter_degree=1 + seed % 2
        ).double()
        with torch.no_grad():
            for parameter in operator.parameters():
                parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
        network = operator.effective_matrix(edges, 40, edge_weight=weight)
        exact = float(torch.linalg.eigvals(network.detach()).abs().max())
        arguments = (operator, edges, 40, weight)
        found = growth.network_spectral_radius(*arguments)
        assert found == pytest.approx(exact, rel=1e-6)
        with monkeypatch.context() as patch:
            patch.setattr(growth, "_MAX_EXACT_STATES", 0)
            estimate = growth.network_spectral_radius(*arguments)
        assert estimate == pytest.approx(exact, rel=0.02)


def test_amplification_is_the_largest_within_the_horizon() -> None:
    """On a short chain a disturbance grows, leaves at the end, and is gone."""
    law = _law(torch.tensor([[0.5]]), torch.tensor([[1.0]]), "random_walk")
    data = MultiTrajectory(
        [_record(_run(law, _chain(n), 8, n), _chain(n)) for n in (3, 4)]
    )
    model = GraphDMDBaseline(adjacency="random_walk", dictionary="linear", ridge=0.0)
    model.fit(data)
    network = law.effective_matrix(_chain(20), 20).detach()
    exact = [
        float(torch.linalg.matrix_norm(torch.linalg.matrix_power(network, t), 2))
        for t in range(1, 101)
    ]
    report = model.growth(_chain(20), 20, steps=100)
    assert exact[-1] < 1.0 < max(exact)
    assert report.amplification == pytest.approx(max(exact), rel=0.03)
    assert exact[report.amplification_step - 1] > 0.9 * max(exact)
    assert f"after {report.amplification_step} steps" in str(report)
    assert model.growth(_chain(20), 20, steps=5).amplification_step == 5


def test_growth_limit_is_a_factor_of_ten() -> None:
    assert GROWTH_LIMIT == 10
    assert not grows_beyond_training(9.0 ** (1 / 20), 1.0, 20)
    assert grows_beyond_training(11.0 ** (1 / 20), 1.0, 20)
    assert not grows_beyond_training(1.2, 1.2, 100)


def test_growth_depends_on_edge_weights() -> None:
    """The same links with other weights are another graph."""
    model = GraphDMDBaseline(adjacency="laplacian", dictionary="linear")
    model.fit(MultiTrajectory(_recordings(2)))
    edges = _undirected(14, 0)
    weak, strong = (torch.full((edges.shape[1],), w).double() for w in (1.0, 20.0))
    first = model.growth(edges, 14, edge_weight=weak, steps=5).spectral_radius
    second = model.growth(edges, 14, edge_weight=strong, steps=5).spectral_radius
    assert second > first + 1.0
    assert model.growth(edges, 14, edge_weight=weak, steps=5).spectral_radius == first


# --- recordings that the search has to cope with


def test_recordings_at_rest_do_not_decide() -> None:
    recordings = _recordings(3)
    rest = _record(torch.zeros(25, 14, 2), _undirected(14, 9))
    result = select_graph_dmd([*recordings, rest], horizon=5)
    assert result.folds == 3
    assert result.settings["adjacency"] == "laplacian"
    assert result.error < 1e-6
    # The recording moves only while it is needed for the fit.
    quiet = torch.zeros(60, 14, 2, dtype=torch.float64)
    quiet[:3] = _run(_law(), _undirected(14, 0), 3, 0)
    with pytest.raises(ValueError, match="no stretch of 5 steps can be held out"):
        select_graph_dmd(_record(quiet, _undirected(14, 0)), horizon=5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_long_recording_that_settles_is_split_while_it_moves(
    dtype: torch.dtype,
) -> None:
    law = _law(
        torch.tensor([[0.7]], dtype=torch.float64),
        torch.tensor([[-0.05]], dtype=torch.float64),
    )
    edges = _undirected(20, 0)
    values = _run(law, edges, 400, 0).to(dtype)
    result = select_graph_dmd(_record(values, edges, dtype=dtype), horizon=10)
    assert result.settings["adjacency"] == "laplacian"
    assert result.settings["filter_degree"] == 1
    assert result.settings["dictionary"] == "affine"
    assert result.error < 1e-4


def test_short_recordings_are_only_used_to_fit() -> None:
    """They neither shorten the horizon nor stop the search."""
    recordings = _recordings(4)
    for length in (4, 6):
        edges = _undirected(14, 7)
        short = _record(_run(_law(), edges, length, 7), edges)
        result = select_graph_dmd([*recordings, short])
        assert result.horizon == select_graph_dmd(recordings).horizon == 10
        assert result.folds == 4
        assert result.settings["adjacency"] == "laplacian"
        assert result.model._training.recordings == 5
    with pytest.raises(ValueError, match="too few to hold out"):
        select_graph_dmd(recordings, horizon=40)


def test_the_only_long_recording_is_split_and_keeps_teaching() -> None:
    """Short ones are added to every fit. They do not replace the long one."""
    edges, other = _undirected(14, 0), _undirected(14, 5)
    long = _record(_run(_law(), edges, 200, 0, noise=0.05), edges)
    alone = select_graph_dmd(long, horizon=8)
    for graph, length in ((edges, 4), (other, 4), (other, 9)):
        short = _record(_run(_law(), graph, length, 1, noise=0.05), graph)
        result = select_graph_dmd([short, long], horizon=8)
        assert result.folds == alone.folds == 4
        both = [_Part.of(short), _Part.of(long)]
        parts, folds = _split(both, torch.ones(2).double(), 8, 4, 4)
        assert parts[5].sequence is short
        assert [train for train, _ in folds] == [[*range(k), 5] for k in range(1, 5)]
        assert result.error == pytest.approx(alone.error, rel=0.05)
        assert result.model._training.recordings == 2


def test_the_horizon_suits_most_of_the_data() -> None:
    """One long recording does not set the horizon for five short ones."""
    recordings = [
        _record(_run(_law(), _undirected(14, k), steps, k), _undirected(14, k))
        for k, steps in enumerate((100, 30, 30, 30, 30, 30))
    ]
    assert select_graph_dmd(recordings).horizon == 13


def test_a_few_short_recordings_do_not_shorten_the_horizon() -> None:
    edges = _undirected(14, 0)
    recordings = [
        _record(_run(_law(), edges, steps, k), edges)
        for k, steps in enumerate((100, 8, 8, 8, 1))
    ]
    assert select_graph_dmd(recordings).horizon == 12
    assert select_graph_dmd(recordings[:1]).horizon == 12
    with pytest.raises(ValueError, match="at least 2 snapshots"):
        select_graph_dmd(recordings[-1])


def test_the_final_fit_leaves_out_recordings_shorter_than_the_delays() -> None:
    recordings = [_levels(0.0, seed) for seed in range(4)] + [_levels(0.0, 4, steps=2)]
    result = select_graph_dmd(recordings, horizon=5)
    assert result.settings["delays"] == 2
    assert result.model._training.recordings == 4


@pytest.mark.parametrize("start", [45, 52])
def test_stretches_without_data_for_the_fit_are_skipped(start: int) -> None:
    edges = _undirected(15, 0)
    seen = torch.ones(100, 15, dtype=torch.bool)
    seen[:start] = False
    values = _run(_law(), edges, 100, 0, noise=0.05)
    values = torch.where(seen[..., None], values, 0.0)
    data = _record(values, edges, observation_masks=seen)
    result = select_graph_dmd(data, horizon=8)
    assert result.folds == (4 if start < 50 else 3)
    assert result.error < 0.6


def test_rounding_of_the_readings_does_not_choose_settings() -> None:
    """At 1000 +- 1 in single precision, all good fits are equally exact."""
    recordings = [
        _record(
            (1000.0 + _run(_law(), _undirected(14, s), 25, s)).float(),
            _undirected(14, s),
            dtype=torch.float32,
        )
        for s in range(4)
    ]
    result = select_graph_dmd(recordings, horizon=5)
    settings = (result.settings["filter_degree"], result.settings["delays"])
    assert settings == (1, 1)
    assert result.settings["adjacency"] == "laplacian"
    assert result.settings["dictionary"] == "affine"
    assert 1e-9 < result.error < 1e-4


def test_recordings_of_one_graph_are_held_out_together() -> None:
    """The order in which edges are listed does not make another graph."""
    law, edges, other = _law(), _undirected(14, 0), _undirected(14, 1)
    recordings = []
    for seed in range(3):
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(edges.shape[1], generator=generator)
        recordings.append(_record(_run(law, edges, 25, seed), edges[:, order]))
    recordings.append(_record(_run(law, other, 25, 3), other))
    assert select_graph_dmd(recordings, horizon=5).folds == 2


def test_equal_errors_prefer_fewer_terms() -> None:
    errors = torch.tensor([0.500, 0.520, 0.530, 0.9]).log()
    assert _simplest(errors, 0, [9, 5, 2, 1]) == 1
    # An error of 1 or more is no better than repeating the last value.
    errors = torch.tensor([0.98, 0.99, 1.01]).log()
    assert _simplest(errors, 0, [9, 5, 2]) == 1
    # A second hop adds nothing to a law with one hop, whatever the noise says.
    result = select_graph_dmd(
        _recordings(6, 40, noise=0.05), horizon=5, adjacency=("laplacian",)
    )
    terms = {key: result.settings[key] for key in ("filter_degree", "delays")}
    assert terms == {"filter_degree": 1, "delays": 1}
    assert result.settings["dictionary"] == "affine"
    assert result.error <= 1.05 * result.table[0]["error"]


def test_time_step_reaches_the_model_and_its_spectrum() -> None:
    recordings = _recordings(3)
    result = select_graph_dmd(recordings, horizon=5, time_step=0.5)
    assert result.model.time_step == 0.5
    graph = recordings[0][0]
    unit = GraphDMDBaseline(**result.settings).fit(recordings).spectrum(graph)
    half = result.model.spectrum(graph)
    assert torch.allclose(half.eigenvalues, unit.eigenvalues, atol=1e-8)
    assert torch.allclose(half.frequencies.abs(), 2 * unit.frequencies.abs(), atol=1e-6)
    decaying = unit.growth_rates < -1e-6
    assert bool(decaying.any())
    assert torch.allclose(
        half.growth_rates[decaying], 2 * unit.growth_rates[decaying], rtol=1e-5
    )


def test_the_search_explains_wrong_input() -> None:
    recordings = _recordings(3)
    with pytest.raises(ValueError, match="delays must be a non-empty list"):
        select_graph_dmd(recordings, delays=2)
    broken = _run(_law(), _undirected(14, 0), 25, 0)
    broken[3, 2] = math.nan
    with pytest.raises(ValueError, match="nan at time 3, node 2"):
        select_graph_dmd([*recordings, _record(broken, _undirected(14, 0))])


# --- forecasts


def test_wrong_future_graphs_are_named() -> None:
    model = GraphDMDBaseline(adjacency="laplacian").fit(_recordings(2))
    start = _recordings(1)[0][0]
    larger = Data(edge_index=_undirected(16, 1), num_nodes=16)
    with pytest.raises(ValueError, match=r"future_topologies\[1\] has 16 nodes"):
        model.predict(start, 3, future_topologies=[start, larger])
    with pytest.raises(TypeError, match=r"future_topologies\[0\] must be a Data"):
        model.predict(start, 3, future_topologies=[_undirected(14, 1)])
    with pytest.raises(ValueError, match="future_presence needs 3 rows"):
        model.predict(start, 3, future_presence=torch.ones(2, 14))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bare = [Data(edge_index=_undirected(14, 1))]
        assert len(model.predict(start, 3, future_topologies=bare)) == 3


def test_models_pickled_by_older_versions_still_forecast() -> None:
    recording = _recordings(1)[0]
    model = GraphDMDBaseline(adjacency="laplacian").fit(recording)
    expected = model.predict(recording[0], 5)[-1].x
    state = dict(model.__dict__)
    for name in ("_training", "_sizes", "_training_graphs", "_known_radii"):
        del state[name]
    for name in ("encoder", "decoder", "_names_adjacency"):
        del state[name]
    old = GraphDMDBaseline.__new__(GraphDMDBaseline)
    old.__setstate__(pickle.loads(pickle.dumps(state)))
    assert torch.equal(old.predict(recording[0], 5)[-1].x, expected)
    assert "fitted by an old version" in repr(old)
    assert old.spectrum(recording[0]).eigenvalues.shape == (14 * 3,)
    with pytest.raises(RuntimeError, match="pickled by version 0.18 or earlier"):
        old.summary()


def test_modes_that_stay_where_they_are_have_no_damping() -> None:
    """An affine fit has one mode per node that keeps the constant."""
    recording = _recordings(1)[0]
    model = GraphDMDBaseline(adjacency="laplacian").fit(recording)
    spectrum = model.spectrum(recording[0])
    neutral = (spectrum.eigenvalues - 1).abs() < 1e-6
    assert int(neutral.sum()) == 14
    assert torch.equal(spectrum.damping_ratios[neutral], torch.zeros(14).double())
    # In single precision the eigenvalue misses 1 on either side.
    for value in (1.0 - 1.2e-7, 1.0 + 1.2e-7):
        matrix = torch.diag(torch.tensor([value, 0.5], dtype=torch.float32))
        ratios = compute_spectrum(matrix, time_step=1.0).damping_ratios
        assert sorted(ratios.tolist()) == [0.0, 1.0]


def test_growth_warning_still_works_at_hubs() -> None:
    model = GraphDMDBaseline(adjacency="laplacian").fit(_recordings(3))
    leaves = torch.arange(1, 81)
    spokes = torch.stack([torch.zeros(80, dtype=torch.long), leaves])
    star = torch.cat([spokes, spokes.flip(0)], dim=1)
    with pytest.warns(GraphGrowthWarning):
        model.predict(Data(x=torch.randn(81, 2).double(), edge_index=star), 10)
