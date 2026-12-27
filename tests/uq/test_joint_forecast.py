"""Intervals for sums over nodes are right if errors are related, and on new graphs."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data

from koopman_graph import GraphDMDBaseline, GraphSnapshotSequence, MultiTrajectory
from koopman_graph.baselines import DMDBaseline, GraphRateBaseline
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.uq import JointForecastUQ, LatentGaussianKoopmanUQ, SumForecast


def ring(nodes: int) -> torch.Tensor:
    """Return a ring with one chord."""
    first = torch.arange(nodes)
    after = (first + 1) % nodes
    return torch.stack(
        [
            torch.cat([first, after, torch.tensor([0, nodes // 2])]),
            torch.cat([after, first, torch.tensor([nodes // 2, 0])]),
        ]
    )


def matrix(nodes: int) -> torch.Tensor:
    """Return the true matrix of one step."""
    edges = ring(nodes)
    near = torch.zeros(nodes, nodes, dtype=torch.float64)
    near[edges[0], edges[1]] = 1.0
    laplacian = torch.diag(near.sum(dim=1)) - near
    return 0.95 * torch.eye(nodes, dtype=torch.float64) - 0.08 * laplacian


def record(
    seed: int,
    *,
    nodes: int = 10,
    steps: int = 150,
    push: float = 0.1,
    common: float = 0.4,
    noise: float = 0.0,
) -> GraphSnapshotSequence:
    """Return a recording whose nodes share a part of their disturbances."""
    generator = torch.Generator().manual_seed(seed)
    step = matrix(nodes)
    x = torch.zeros(steps + 50, nodes, dtype=torch.float64)
    for t in range(steps + 49):
        own = torch.randn(nodes, generator=generator, dtype=torch.float64)
        both = torch.randn(1, generator=generator, dtype=torch.float64)
        w = (1 - common) ** 0.5 * own + common**0.5 * both
        x[t + 1] = step @ x[t] + push * w
    x = x[50:]
    x = x + noise * torch.randn(x.shape, generator=generator, dtype=torch.float64)
    return GraphSnapshotSequence.from_arrays(
        x[..., None], ring(nodes), dtype=torch.float64
    )


def fitted(noise: float = 0.0, **settings: object) -> GraphDMDBaseline:
    """Return a model fitted to eight recordings."""
    options = {"adjacency": "laplacian", **settings}
    data = MultiTrajectory([record(seed, noise=noise) for seed in range(8)])
    return GraphDMDBaseline(**options).fit(data)


def starts(
    data: list[GraphSnapshotSequence], window: int, steps: int
) -> list[tuple[GraphSnapshotSequence, int]]:
    """Return starting points that do not overlap."""
    return [
        (item, start)
        for item in data
        for start in range(window - 1, len(item) - steps, steps)
    ]


@pytest.mark.parametrize(("noise", "delays"), [(0.0, 1), (0.0, 3), (0.1, 1)])
def test_coverage_on_an_unseen_graph(noise: float, delays: int) -> None:
    """Nodes and totals are covered as often as promised on a larger network."""
    # Without the correction, noise makes the modes decay too fast, and with them the
    # doubt about later steps.
    model = fitted(noise, delays=delays, correct_noise=noise > 0)
    uq = JointForecastUQ(model)
    data = [record(100 + seed, nodes=24, noise=noise) for seed in range(12)]
    steps, node_hits, sum_hits = 6, [], []
    for item, start in starts(data, delays, steps):
        history = [item[t] for t in range(start - delays + 1, start)]
        truth = torch.stack([item[start + 1 + t].x for t in range(steps)])
        band = uq.predict_interval(item[start], steps, level=0.9, history=history)
        low = torch.stack([graph.x for graph in band.lower])
        high = torch.stack([graph.x for graph in band.upper])
        node_hits.append(((truth >= low) & (truth <= high)).double().mean(dim=(1, 2)))
        total = uq.predict_sum(item[start], steps, level=0.9, history=history)
        value = truth.sum(dim=1, keepdim=True)
        inside = (value >= total.lower) & (value <= total.upper)
        sum_hits.append(inside.double().mean(dim=(1, 2)))
    nodes = torch.stack(node_hits).mean(dim=0)
    sums = torch.stack(sum_hits).mean(dim=0)
    assert float((nodes - 0.9).abs().max()) < 0.04
    assert float((sums - 0.9).abs().max()) < 0.06


def test_variance_matches_the_dense_formula() -> None:
    """Following influences back gives the covariance of the assembled network."""
    model = fitted(0.05, delays=2)
    item = record(50, nodes=9)
    levels = model.noise_levels()
    space = model.state_space(item[1])
    # The constant does not fluctuate.
    kept = model.latent_dim - 1
    own = levels.process[0, :kept, :kept]
    both = levels.shared[0, 0, :kept, :kept]
    eye = torch.eye(9, dtype=torch.float64)
    step = torch.kron(eye, own) + torch.kron(1 - eye, both)
    covariance = float(levels.measurement[0]) * torch.eye(9 * kept).double()
    weights = torch.stack([torch.ones(9), torch.arange(9.0)]).double()
    found = JointForecastUQ(model).predict_sum(item[1], 4, weights, history=[item[0]])
    for index in range(4):
        covariance = space.A @ covariance @ space.A.T + step
        read = weights @ space.C
        variance = (read @ covariance @ read.T).diagonal()
        variance = variance + weights.square().sum(dim=1) * levels.measurement[0]
        assert torch.allclose(found.std[index, :, 0], variance.sqrt(), rtol=1e-8)


def test_changing_graphs_and_nonlinear_terms() -> None:
    """A list of equal future graphs changes nothing, and other graphs do."""
    model = fitted(0.05, dictionary="quadratic")
    item = record(50, nodes=9)
    uq = JointForecastUQ(model)
    plain = uq.predict_sum(item[0], 4)
    same = uq.predict_sum(item[0], 4, future_topologies=[item[t] for t in range(1, 5)])
    assert torch.allclose(plain.std, same.std, rtol=1e-10)
    alone = Data(edge_index=torch.zeros(2, 0, dtype=torch.long), num_nodes=9)
    uneven = torch.arange(9.0).double()
    first = uq.predict_sum(item[0], 4, uneven)
    other = uq.predict_sum(item[0], 4, uneven, future_topologies=[alone] * 4)
    assert not torch.allclose(first.std, other.std, rtol=1e-3)


def test_nodes_and_sums_agree() -> None:
    """A sum with one node has the interval of that node, in both ways."""
    model = fitted(0.05)
    item = record(60, steps=400)
    uq = JointForecastUQ(model)
    for _ in range(2):
        band = uq.predict_interval(item[0], 3, level=0.8)
        single = uq.predict_sum(item[0], 3, torch.eye(10), level=0.8)
        assert isinstance(single, SumForecast)
        high = torch.stack([graph.x for graph in band.upper])
        low = torch.stack([graph.x for graph in band.lower])
        assert torch.allclose(high, single.upper, rtol=1e-8)
        assert torch.allclose(low, single.lower, rtol=1e-8)
        uq.calibrate(item, steps=3)


def test_calibration_covers_what_the_model_leaves_out() -> None:
    """Slow, common disturbances break the promise of the fit, not of calibration."""

    def slow(seed: int, steps: int) -> GraphSnapshotSequence:
        generator = torch.Generator().manual_seed(seed)
        step, x, w = matrix(10), torch.zeros(steps, 10).double(), torch.zeros(1)
        for t in range(steps - 1):
            w = 0.9 * w + torch.randn(1, generator=generator)
            own = torch.randn(10, generator=generator)
            x[t + 1] = step @ x[t] + 0.05 * (w + own).double()
        return GraphSnapshotSequence.from_arrays(
            x[..., None], ring(10), dtype=torch.float64
        )

    model = GraphDMDBaseline(adjacency="laplacian").fit(slow(0, 1500))
    plain = JointForecastUQ(model)
    measured = JointForecastUQ(model).calibrate(slow(1, 3000), steps=8)
    assert measured.calibrated_steps == 8
    hits = {"plain": [], "measured": []}
    for item, start in starts([slow(2, 3000)], 1, 8):
        value = item[start + 8].x.sum()
        for name, uq in (("plain", plain), ("measured", measured)):
            total = uq.predict_sum(item[start], 8)
            hits[name].append(
                bool(total.lower[-1, 0, 0] <= value <= total.upper[-1, 0, 0])
            )
    share = {name: sum(found) / len(found) for name, found in hits.items()}
    assert share["measured"] == pytest.approx(0.9, abs=0.05)
    assert share["plain"] < share["measured"] - 0.1


@pytest.mark.parametrize("placeholder", [0.0, 1e6, float("nan")])
def test_calibration_with_missing_readings(placeholder: float) -> None:
    """The value that stands for a missing reading does not matter."""
    model = fitted()
    item = record(70, steps=600)
    masks = torch.rand(600, 10, generator=torch.Generator().manual_seed(0)) > 0.05
    x = torch.stack([snapshot.x for snapshot in item]) + 20.0
    shifted = [
        GraphSnapshotSequence.from_arrays(
            torch.stack([g.x for g in record(seed)]) + 20.0, ring(10), dtype=x.dtype
        )
        for seed in range(8)
    ]
    model = GraphDMDBaseline(adjacency="laplacian").fit(shifted)
    gaps = GraphSnapshotSequence.from_arrays(
        torch.where(masks[..., None], x, placeholder),
        item.edge_index,
        observation_masks=masks,
        dtype=torch.float64,
    )
    whole = GraphSnapshotSequence.from_arrays(x, item.edge_index, dtype=x.dtype)
    full = JointForecastUQ(model).calibrate(whole, steps=1)
    uq = JointForecastUQ(model).calibrate(gaps, steps=1)
    left, right = (one.predict_sum(whole[0], 1) for one in (uq, full))
    assert float(left.std) == pytest.approx(float(right.std), rel=0.15)
    nodes = [one.predict_interval(whole[0], 1) for one in (uq, full)]
    width = [(band.upper[0].x - band.lower[0].x).mean() for band in nodes]
    assert float(width[0]) == pytest.approx(float(width[1]), rel=0.15)


def test_calibration_skips_the_time_before_the_first_reading() -> None:
    """A node that starts late has no value to forecast from."""
    model, item = fitted(), record(70, steps=200)
    masks = torch.ones(200, 10, dtype=torch.bool)
    masks[:150, 4] = False
    late = GraphSnapshotSequence.from_arrays(
        torch.stack([g.x for g in item]),
        item.edge_index,
        observation_masks=masks,
        dtype=torch.float64,
    )
    uq = JointForecastUQ(model).calibrate(late, steps=2)
    assert len(uq._errors) == 24
    with pytest.raises(ValueError, match="first reading of every node"):
        uq.calibrate(late.slice(0, 150 + 1), steps=2)


@pytest.mark.parametrize("placeholder", [0.0, 1e6, float("nan")])
def test_calibration_with_a_dead_sensor(placeholder: float) -> None:
    """Only the node that never reports, and sums with it, stay unknown."""
    model, item = fitted(), record(70, steps=600)
    masks = torch.ones(600, 10, dtype=torch.bool)
    masks[:, 4] = False
    x = torch.stack([g.x for g in item])
    dead = GraphSnapshotSequence.from_arrays(
        torch.where(masks[..., None], x, placeholder),
        item.edge_index,
        observation_masks=masks,
        dtype=torch.float64,
    )
    uq = JointForecastUQ(model).calibrate(dead, steps=2)
    full = JointForecastUQ(model).calibrate(item, steps=2)
    weights = torch.ones(2, 10)
    weights[1, 4] = 0.0
    left, right = (one.predict_sum(item[0], 2, weights) for one in (uq, full))
    assert bool(torch.isinf(left.std[:, 0]).all() & torch.isinf(left.upper[:, 0]).all())
    assert torch.allclose(left.std[:, 1], right.std[:, 1], rtol=0.2)
    bands = [one.predict_interval(item[0], 2) for one in (uq, full)]
    width = [torch.stack([up.x for up in band.upper])[..., 0] for band in bands]
    assert torch.isinf(width[0]).any(dim=0).tolist() == (~masks[0]).tolist()
    none = GraphSnapshotSequence.from_arrays(
        x, item.edge_index, observation_masks=masks & False, dtype=torch.float64
    )
    with pytest.raises(ValueError, match="contain no reading"):
        uq.calibrate(none, steps=2)


def test_models_that_need_a_constant_graph() -> None:
    """A model without future graphs says so."""
    item = record(5, steps=60)
    snapshots = [snapshot.clone() for snapshot in item]
    for snapshot in snapshots[::2]:
        snapshot.edge_index = snapshot.edge_index[:, 1:]
    changing = GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)
    uq = JointForecastUQ(DMDBaseline().fit(item))
    with pytest.raises(ValueError, match="changing graph"):
        uq.calibrate(changing, steps=2)
    assert uq.calibrate(item, steps=2).calibrated_steps == 2

    class Passing:
        """A wrapper that hands on every argument."""

        def __init__(self, model: object) -> None:
            self.model = model

        def predict(self, graph: object, steps: int, **options: object) -> object:
            return self.model.predict(graph, steps, **options)

    uq = JointForecastUQ(Passing(GraphDMDBaseline(adjacency="laplacian").fit(item)))
    assert uq.calibrate(changing, steps=2).calibrated_steps == 2


@pytest.mark.parametrize("sizes", [(1.0, 0.1), (1.0, 0.0), (0.3, 1.0)])
def test_totals_with_kinds_of_different_strength(sizes: tuple[float, float]) -> None:
    """A weak or quiet kind does not hide what the others have in common."""
    kind = torch.arange(20) % 2
    size = torch.tensor(sizes, dtype=torch.float64)[kind]

    def run(seed: int, steps: int = 300) -> GraphSnapshotSequence:
        generator = torch.Generator().manual_seed(seed)
        step, x = matrix(20), torch.zeros(steps, 20, dtype=torch.float64)
        for t in range(steps - 1):
            own = torch.randn(20, generator=generator, dtype=torch.float64)
            both = torch.randn(1, generator=generator, dtype=torch.float64)
            x[t + 1] = step @ x[t] + size * (0.9**0.5 * both + 0.1**0.5 * own)
        return GraphSnapshotSequence.from_arrays(
            x[..., None], ring(20), node_type=kind, dtype=torch.float64
        )

    model = GraphDMDBaseline(adjacency="laplacian", node_kinds=True)
    model.fit([run(seed) for seed in range(4)])
    share = model.noise_levels().shared_share[:, 0]
    assert float(share[0]) == pytest.approx(0.9, abs=0.05)
    uq, hits = JointForecastUQ(model), []
    for item, start in starts([run(seed) for seed in range(50, 53)], 1, 3):
        total = uq.predict_sum(item[start], 1)
        value = item[start + 1].x.sum()
        hits.append(bool(total.lower[0, 0, 0] <= value <= total.upper[0, 0, 0]))
    assert sum(hits) / len(hits) == pytest.approx(0.9, abs=0.06)


def test_unsuitable_use() -> None:
    """Mistakes are refused with a reason."""
    model = fitted()
    item = record(80)
    uq = JointForecastUQ(model)
    with pytest.raises(ValueError, match="weights need shape"):
        uq.predict_sum(item[0], 2, torch.ones(4))
    with pytest.raises(ValueError, match="level must be between"):
        uq.predict_interval(item[0], 2, level=1.0)
    with pytest.raises(TypeError, match="by name"):
        uq.predict_interval(item[0], 2, None)
    with pytest.raises(TypeError, match="needs a model with predict"):
        JointForecastUQ(object())
    with pytest.raises(TypeError, match="JointForecastUQ"):
        LatentGaussianKoopmanUQ(model)
    uq.calibrate(item, steps=5)
    with pytest.raises(ValueError, match="measured for 5 steps, got 6"):
        uq.predict_sum(item[0], 6)
    with pytest.raises(ValueError, match="network of 10 nodes, this one has 12"):
        uq.predict_sum(record(1, nodes=12)[0], 2)
    with pytest.raises(ValueError, match="needs at least 99 measured errors"):
        uq.predict_sum(item[0], 2, level=0.99)
    with pytest.raises(ValueError, match="long enough"):
        uq.calibrate(item.slice(0, 4), steps=5)
    times = torch.arange(150.0).square()
    uneven = GraphSnapshotSequence.from_arrays(
        torch.stack([snapshot.x for snapshot in item]), ring(10), timestamps=times
    )
    with pytest.raises(ValueError, match="evenly spaced"):
        uq.calibrate(uneven, steps=2)


def test_rate_models_need_calibration() -> None:
    """A model of rates has no noise levels, but its errors can be measured."""
    data = [record(seed, noise=0.01) for seed in range(6)]
    model = GraphRateBaseline(adjacency="laplacian").fit(data[:5])
    uq = JointForecastUQ(model)
    with pytest.raises(TypeError, match="calibrate"):
        uq.predict_sum(data[5][0], 2)
    total = uq.calibrate(data[5], steps=2).predict_sum(data[5][0], 2)
    assert bool((total.upper > total.lower).all())


def test_the_mean_is_the_forecast() -> None:
    """The middle of the interval is what the model predicts."""
    model = fitted(delays=2)
    item = record(90)
    band = JointForecastUQ(model).predict_interval(item[1], 3, history=[item[0]])
    forecast = model.predict(item[1], 3, history=[item[0]])
    assert torch.equal(band.mean[-1].x, forecast[-1].x)
    assert evaluate_forecast(model, item, horizons=(3,), history_len=2).horizons


@pytest.mark.parametrize("delays", [1, 2])
def test_calibration_hands_on_inputs_and_history(delays: int) -> None:
    """Forecasts of a perfect model only fit if inputs and earlier readings are used."""
    recordings = []
    for seed in range(3):
        generator = torch.Generator().manual_seed(seed)
        drive = torch.randn(60, 1, generator=generator, dtype=torch.float64)
        x = torch.zeros(60, 10, dtype=torch.float64)
        x[:2] = torch.randn(2, 10, generator=generator, dtype=torch.float64)
        for t in range(1, 59):
            x[t + 1] = matrix(10) @ x[t] - 0.5 * (delays - 1) * x[t - 1] + drive[t]
        recordings.append(
            GraphSnapshotSequence.from_arrays(
                x[1:, :, None], ring(10), control_inputs=drive[1:], dtype=torch.float64
            )
        )
    model = GraphDMDBaseline(adjacency="laplacian", delays=delays).fit(recordings)
    uq = JointForecastUQ(model).calibrate(recordings, steps=4)
    assert uq._errors is not None and uq._errors.shape[1:] == (4, 10, 1)
    assert float(uq._errors.abs().max()) < 1e-5


def test_a_tensor_with_edges_is_enough() -> None:
    """The start may be given as a snapshot or as readings with edges and weights."""
    model, item = fitted(), record(80)
    uq = JointForecastUQ(model)
    edges = item.edge_index
    weight = torch.linspace(0.5, 1.5, edges.shape[1], dtype=torch.float64)
    graph = item[0].clone()
    graph.edge_weight = weight
    whole = uq.predict_sum(graph, 3)
    parts = uq.predict_sum(item[0].x, 3, edge_index=edges, edge_weight=weight)
    assert torch.allclose(whole.mean, parts.mean)
    assert torch.allclose(whole.std, parts.std)
    plain = uq.predict_sum(item[0].x, 3, edge_index=edges)
    assert torch.allclose(plain.std, uq.predict_sum(item[0], 3).std)


def test_more_unsuitable_use() -> None:
    """Mistakes in calibration and weights are refused with a reason."""
    model, item = fitted(), record(80)
    uq = JointForecastUQ(model)
    with pytest.raises(ValueError, match="steps and every must be >= 1"):
        uq.calibrate(item, steps=0)
    with pytest.raises(ValueError, match="at least one recording"):
        uq.calibrate([], steps=2)
    with pytest.raises(ValueError, match="need the same nodes"):
        uq.calibrate([item, record(1, nodes=12)], steps=2)
    with pytest.raises(ValueError, match="weights must be finite"):
        uq.predict_sum(item[0], 2, torch.full((10,), float("inf")))
    with pytest.raises(ValueError, match="future_presence needs calibrate"):
        uq.predict_sum(item[0], 2, future_presence=torch.ones(2, 10, dtype=torch.bool))
    with pytest.raises(TypeError, match="does not know its errors"):
        JointForecastUQ(DMDBaseline().fit(item)).predict_sum(item[0], 2)
