"""Known-answer tests for the forecasting data pipeline and its metrics.

Each test encodes a value that can be derived by hand and that the previous
implementation got wrong: leaked scaling, vanished outages, one optimizer step
per epoch, unusable lookbacks, and error averages that rewarded missing data.
"""

from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.baselines.gnn import (
    DCRNNBaseline,
    GraphWaveNetBaseline,
    STGCNBaseline,
    metr_la_leaderboard_protocol,
    pems_leaderboard_protocol,
)
from koopman_graph.baselines.gnn.base import GNNForecasterBaseline, forecast_loss
from koopman_graph.baselines.gnn.protocol import ForecasterProtocol
from koopman_graph.data import (
    GraphSnapshotSequence,
    StandardScaler,
    detect_network_outage,
    forward_fill,
    missing_value_mask,
    scaled_temporal_split,
    temporal_split,
)
from koopman_graph.datasets import (
    ContactEpidemicBenchmark,
    MetrLaTrafficBenchmark,
    PemsBayTrafficBenchmark,
    PemsTrafficBenchmark,
)
from koopman_graph.datasets.metr_la import (
    adjacency_to_edge_index,
    adjacency_to_edge_weight,
)
from koopman_graph.datasets.pems import build_bay_cache_payload
from koopman_graph.metrics import evaluate_forecast, reference_forecasts
from koopman_graph.tuning import run_ray_tune

EDGES = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)


def _sequence(values: Tensor, mask: Tensor | None = None) -> GraphSnapshotSequence:
    """Wrap ``(T, 3, C)`` values on a three-node path graph."""
    return GraphSnapshotSequence.from_arrays(values, EDGES, observation_masks=mask)


def _ramp(steps: int) -> Tensor:
    """Return ``x[t, n] = t + 10 n`` for three nodes."""
    time = torch.arange(steps, dtype=torch.float32).view(-1, 1, 1)
    return time + 10.0 * torch.arange(3, dtype=torch.float32).view(1, 3, 1)


class _LastValue(nn.Module):
    """Forecaster that repeats its input frame."""

    control_dim = 0

    def predict(self, graph: Data, steps: int, **_: object) -> list[Data]:
        return [Data(x=graph.x.clone(), edge_index=graph.edge_index)] * steps


class _DriftBaseline(GNNForecasterBaseline):
    """Exact extrapolation of a linear trend from the full lookback."""

    def __init__(self, history_len: int) -> None:
        super().__init__(1, 1, 1, history_len=history_len)
        self.offset = nn.Parameter(torch.zeros(()))

    def predict_next(self, history, edge_index, edge_weight=None):  # noqa: ANN001
        time_dim = history.ndim - 3
        first = history.select(time_dim, 0)
        last = history.select(time_dim, history.shape[time_dim] - 1)
        return last + (last - first) / (self.history_len - 1) + self.offset

    def protocol(self) -> ForecasterProtocol:
        return self._teaching_protocol(name="drift", deviations=("test double",))


# --- 1. Scaling is fitted on training data only ----------------------------


def test_scaler_statistics_ignore_validation_test_and_missing_readings() -> None:
    """Statistics of a hand-made series come from observed training rows."""
    values = torch.tensor([1.0, 3.0, 99.0, 5.0, 1e3, 2e3]).view(6, 1, 1).repeat(1, 3, 1)
    mask = torch.ones(6, 3, dtype=torch.bool)
    mask[2] = False
    split = scaled_temporal_split(
        _sequence(values, mask),
        train_ratio=4 / 6,
        val_ratio=1 / 6,
        test_ratio=1 / 6,
        min_val_timesteps=1,
    )
    # Observed training readings are 1, 3, 5: mean 3, variance 8 / 3.
    assert split.scaler.mean.flatten().tolist() == pytest.approx([3.0] * 3)
    assert split.scaler.std.flatten().tolist() == pytest.approx([math.sqrt(8 / 3)] * 3)
    assert (split.val_start, split.test_start) == (4, 5)
    restored = split.scaler.inverse_transform_sequence(split.test)
    assert restored[0].x.flatten().tolist() == pytest.approx([2e3] * 3)
    assert torch.equal(split.train.observation_masks, mask[:4])

    copy = StandardScaler.from_state_dict(split.scaler.state_dict())
    probe = torch.randn(2, 3, 1)
    assert torch.equal(copy.transform(probe), split.scaler.transform(probe))


def test_scaler_falls_back_for_dead_and_constant_sensors() -> None:
    """A sensor without readings uses pooled statistics, never ``nan``."""
    values = torch.tensor([[0.0, 2.0, 7.0], [0.0, 4.0, 7.0]]).unsqueeze(-1)
    mask = torch.tensor([[False, True, True], [False, True, True]])
    scaler = StandardScaler.fit(values, mask)
    assert scaler.mean.flatten().tolist() == pytest.approx([5.0, 3.0, 7.0])
    pooled_std = math.sqrt((9 + 1 + 4 + 4) / 4)
    assert scaler.std.flatten().tolist() == pytest.approx([pooled_std, 1.0, pooled_std])
    with pytest.raises(ValueError, match="without any observed"):
        StandardScaler.fit(values, torch.zeros(2, 3, dtype=torch.bool))


@pytest.mark.parametrize(
    "load",
    [
        MetrLaTrafficBenchmark.load_sequence,
        PemsBayTrafficBenchmark.load_sequence,
        lambda: PemsTrafficBenchmark.load_sequence("07"),
        ContactEpidemicBenchmark.load_sequence,
    ],
)
def test_teaching_caches_are_standardized_on_the_training_slice(load) -> None:  # noqa: ANN001
    """Per-node training mean and variance are 0 and 1; the full window's are not."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sequence = load()
    values = torch.stack([snapshot.x[:, 0] for snapshot in sequence]).double()
    train_end = int(0.7 * sequence.num_timesteps)
    weight = torch.ones_like(values)
    if sequence.observation_masks is not None:
        weight = sequence.observation_masks.double()
    train, train_weight = values[:train_end], weight[:train_end]
    mean = (train * train_weight).sum(0) / train_weight.sum(0)
    variance = ((train - mean) ** 2 * train_weight).sum(0) / train_weight.sum(0)
    assert mean.abs().max() < 1e-4
    varying = variance > 1e-6
    assert (variance[varying] - 1).abs().max() < 1e-3
    assert values.mean(0).abs().max() > 0.05


def test_rebuilt_cache_stores_physical_values_and_the_missing_mask() -> None:
    """The regeneration path keeps mph values and flags filled zeros."""
    speeds = np.array([[60.0, 30.0], [0.0, 40.0], [50.0, 0.0]], dtype=np.float32)
    payload = build_bay_cache_payload(
        speeds,
        ["a", "b"],
        distance_csv="from,to,cost\na,a,0.0\na,b,10.0\nb,b,0.0\n",
    )
    assert payload["units"] == "mph"
    assert payload["speeds"][:, :, 0].tolist() == [[60, 30], [60, 40], [50, 40]]
    assert payload["observation_mask"].tolist() == [
        [True, True],
        [False, True],
        [True, False],
    ]


# --- 2. Missing data stays missing -----------------------------------------


def test_metr_la_outage_is_masked_and_ignored_by_metrics() -> None:
    """The filled 04:25–08:30 and 15:15–15:55 outages are 59 unobserved rows."""
    sequence = MetrLaTrafficBenchmark.load_sequence()
    outage = ~sequence.observation_masks.any(dim=1)
    rows = torch.where(outage)[0]
    assert rows.numel() == 59
    assert (rows[0], rows[49], rows[50], rows[-1]) == (53, 102, 183, 191)
    # Every target in the outage equals the held value, so scoring it would
    # report a perfect zero; an unobserved horizon must be undefined instead.
    inside = evaluate_forecast(_LastValue(), sequence.slice(60, 90), horizons=(3,))
    assert math.isnan(inside.horizons[0].mae)
    assert inside.horizons[0].num_observed == 0
    with pytest.raises(ValueError, match="no observed reading"):
        temporal_split(sequence.slice(0, 96))


def test_outage_detection_needs_a_network_wide_run() -> None:
    """Single repeats and single-sensor flat lines are not an outage."""
    values = torch.arange(24, dtype=torch.float32).view(8, 3, 1).clone()
    values[:, 0] = 5.0
    values[2] = values[1]
    assert not detect_network_outage(values).any()
    values[4:8] = values[4]
    assert detect_network_outage(values).nonzero().flatten().tolist() == [5, 6, 7]
    filled = forward_fill(
        torch.tensor([9.0, 1.0, 0.0, 0.0, 4.0]).view(-1, 1, 1),
        torch.tensor([False, True, False, False, True]).view(-1, 1),
    )
    assert filled.flatten().tolist() == [9, 1, 1, 1, 4]
    raw = torch.tensor([[0.0, 3.0], [2.0, math.nan]])
    assert missing_value_mask(raw).tolist() == [[False, True], [True, False]]


def test_unobserved_origins_do_not_count_as_perfect_forecasts() -> None:
    """Hold-last on a unit ramp has error ``h`` whatever is missing."""
    mask = torch.ones(8, 3, dtype=torch.bool)
    mask[3:6] = False
    result = evaluate_forecast(_LastValue(), _sequence(_ramp(8), mask), horizons=(1,))
    # Averaging zeros for the three unobserved targets would give 4 / 7.
    assert result.aggregate_mae == pytest.approx(1.0)
    assert result.horizons[0].num_observed == 4 * 3


# --- 3. Metrics: units, pooling, history, references -----------------------


def test_physical_units_zero_masking_and_pooled_rmse() -> None:
    """Errors 1 and 7 pool to RMSE 5; per-origin averaging gives 4."""
    raw = torch.tensor([50.0, 51.0, 58.0]).view(3, 1, 1).repeat(1, 3, 1)
    raw[2, 2] = 0.0  # missing-value code
    scaler = StandardScaler(mean=torch.tensor([[40.0]]), std=torch.tensor([[8.0]]))
    sequence = scaler.transform_sequence(_sequence(raw))
    options = {"horizons": (1,), "scaler": scaler, "null_value": 0.0}
    per_origin = evaluate_forecast(_LastValue(), sequence, **options)
    pooled = evaluate_forecast(_LastValue(), sequence, aggregation="pooled", **options)
    assert per_origin.units == "physical"
    assert per_origin.aggregate_rmse == pytest.approx((1 + 7) / 2, abs=1e-4)
    assert pooled.aggregate_rmse == pytest.approx(
        math.sqrt((3 * 1 + 2 * 49) / 5), abs=1e-4
    )
    assert pooled.aggregate_mae == pytest.approx((3 * 1 + 2 * 7) / 5, abs=1e-4)
    assert pooled.horizons[0].num_observed == 5
    assert pooled.mae_skill == pytest.approx(0.0, abs=1e-6)


def test_history_reaches_the_model_and_aligns_origins() -> None:
    """A 12-frame lookback makes trend extrapolation exact on a ramp."""
    sequence = _sequence(_ramp(30))
    model = _DriftBaseline(history_len=12)
    model.num_nodes, model._fitted = 3, True
    model._topology = {"edge_index": EDGES}
    aligned = evaluate_forecast(model, sequence, horizons=(3, 12), history_len=12)
    assert aligned.num_origins == 30 - 12 - 12 + 1
    assert aligned.aggregate_mae == pytest.approx(0.0, abs=1e-4)
    assert aligned.mae_skill == pytest.approx(1.0, abs=1e-4)
    assert [m.hold_last_mae for m in aligned.horizons] == pytest.approx([3.0, 12.0])

    history = [sequence[t] for t in range(11)]
    with_history = model.predict(sequence[11], steps=2, history=history)
    assert with_history[1].x.flatten().tolist() == pytest.approx([13.0, 23.0, 33.0])
    padded = model.predict(sequence[11], steps=2)
    assert padded[1].x.flatten().tolist() == pytest.approx([11.0, 21.0, 31.0])


def test_union_batching_matches_one_origin_at_a_time() -> None:
    """Merging origins into a disjoint graph leaves every error unchanged."""
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(1, 8, 4),
        decoder=GNNDecoder(4, 8, 1),
        latent_dim=4,
        time_step=1.0,
    )
    sequence = _sequence(torch.randn(20, 3, 1))
    single = evaluate_forecast(model, sequence, horizons=(1, 4))
    batched = evaluate_forecast(model, sequence, horizons=(1, 4), origin_batch_size=5)
    for left, right in zip(single.horizons, batched.horizons, strict=True):
        assert left.mae == pytest.approx(right.mae, rel=1e-5)
        assert left.rmse == pytest.approx(right.rmse, rel=1e-5)


def test_reference_rows_recover_their_own_generators() -> None:
    """Each reference is exact on the process it assumes."""
    generator = torch.Generator().manual_seed(0)
    # A period-4 series: the historical average is exact in every phase.
    cycle = torch.tensor([1.0, 5.0, 2.0, 8.0])
    periodic = cycle[torch.arange(46) % 4].view(-1, 1, 1).repeat(1, 3, 1)
    rows = reference_forecasts(
        _sequence(periodic[:29]),
        _sequence(periodic[33:]),
        horizons=(1, 2, 3),
        history_len=2,
        season_length=4,
        test_offset=33,
    )
    assert rows["historical_average"].aggregate_mae == pytest.approx(0.0, abs=1e-9)
    assert rows["hold_last"].aggregate_mae > 1.0
    assert rows["hold_last"].mae_skill == pytest.approx(0.0)
    with pytest.raises(ValueError, match="test_offset"):
        reference_forecasts(
            _sequence(periodic[:29]), _sequence(periodic[33:]), season_length=4
        )

    # x[t+1] = 0.5 x[t] + 0.4 P x[t] with P the random walk on the path graph.
    walk = torch.tensor([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.0, 1.0, 0.0]]).double()
    states = [torch.randn(3, 1, generator=generator).double()]
    noise = torch.randn(400, 3, 1, generator=generator).double()
    for step in range(399):
        drive = noise[step] if step < 300 else 0.0
        states.append(0.5 * states[-1] + 0.4 * walk @ states[-1] + drive)
    diffusion = torch.stack(states)
    rows = reference_forecasts(
        GraphSnapshotSequence.from_arrays(diffusion[:300], EDGES, dtype=torch.float64),
        GraphSnapshotSequence.from_arrays(
            diffusion[301:320], EDGES, dtype=torch.float64
        ),
        horizons=(1,),
        history_len=1,
        num_hops=1,
        ridge=1e-6,
    )
    linear = rows["linear_graph_filter"]
    assert linear.aggregate_rmse < 0.15 * rows["hold_last"].aggregate_rmse
    assert linear.rmse_skill > 0.85


# --- 4. Teaching GNN baselines ---------------------------------------------


def test_default_fit_takes_one_step_per_mini_batch() -> None:
    """33 windows in batches of 16 are three Adam steps per epoch, not one."""
    torch.manual_seed(0)
    sequence = _sequence(torch.randn(34, 3, 1))
    model = DCRNNBaseline(1, 4, 1, history_len=1, diffusion_steps=1)
    model.fit(sequence, epochs=2)
    assert model.fit_history.optimizer_steps == 2 * 3
    model.fit(sequence, epochs=2, batch_size=None)
    assert model.fit_history.optimizer_steps == 2
    model.fit(sequence, epochs=2, windows_per_epoch=20)
    assert model.fit_history.optimizer_steps == 2 * 2


def test_validation_early_stopping_restores_the_best_weights() -> None:
    """Training toward one drift moves away from a validation set without it."""
    steps = torch.arange(40, dtype=torch.float32)
    rising = (0.05 * steps**2).view(-1, 1, 1).repeat(1, 3, 1)
    model = _DriftBaseline(history_len=2)
    model.fit(
        _sequence(rising),
        epochs=50,
        lr=1e-2,
        validation_sequence=_sequence(_ramp(12)),
        early_stopping_patience=3,
    )
    record = model.fit_history
    assert record.stopped_early
    assert record.best_epoch == 0
    assert len(record.val_loss) == 4
    assert record.val_loss[0] == min(record.val_loss)
    assert float(model.offset.detach()) ** 2 == pytest.approx(
        record.val_loss[0], rel=1e-3
    )


def test_multi_horizon_loss_unrolls_and_skips_missing_targets() -> None:
    """An unrolled constant offset ``b`` costs ``mean((k b)^2)`` over steps."""
    model = _DriftBaseline(history_len=2)
    with torch.no_grad():
        model.offset.fill_(1.0)
    history = _ramp(2).unsqueeze(0)
    forecast = model._unroll(history, 3, EDGES, None)
    target = _ramp(5)[2:].unsqueeze(0)
    # The slope estimate inherits the offset: errors are 1, 3, 6.
    assert (forecast - target)[0, :, 0, 0].tolist() == pytest.approx([1, 3, 6])
    mask = torch.ones(1, 3, 3, dtype=torch.bool)
    mask[0, 2] = False
    loss = forecast_loss(forecast, target, mask)
    assert float(loss) == pytest.approx((1 + 9) / 2)
    assert float(forecast_loss(forecast, target, None, kind="mae")) == pytest.approx(
        10 / 3
    )


def test_wavenet_readout_keeps_the_node_own_signal() -> None:
    """Without neighbors the forecast must still depend on the node's input."""
    torch.manual_seed(0)
    model = GraphWaveNetBaseline(
        1, 8, 1, num_layers=1, history_len=2, adaptive_adj=False
    )
    isolated = torch.zeros((2, 0), dtype=torch.long)
    low = model.predict_next(torch.zeros(2, 3, 1), isolated)
    high = model.predict_next(torch.ones(2, 3, 1), isolated)
    assert (low - high).abs().max() > 1e-3


def test_stgcn_batches_match_separate_graphs() -> None:
    """Broadcast graph convolution equals one call per window."""
    torch.manual_seed(0)
    model = STGCNBaseline(1, 8, 1, num_st_blocks=1, history_len=4)
    windows = torch.randn(5, 4, 3, 1)
    weight = torch.tensor([0.2, 0.9, 0.5, 0.1])
    batched = model.predict_next(windows, EDGES, weight)
    single = torch.stack([model.predict_next(w, EDGES, weight) for w in windows])
    assert torch.allclose(batched, single, atol=1e-6)


def test_leaderboard_protocols_use_published_splits_and_execute() -> None:
    """PEMS0X flow is split 6:2:2; the protocol scores 12-in / 12-out windows."""
    for name in ("pems04", "PEMS-D8", "07"):
        protocol = pems_leaderboard_protocol(name)
        ratios = (protocol.train_ratio, protocol.val_ratio, protocol.test_ratio)
        assert ratios == (0.6, 0.2, 0.2)
    assert pems_leaderboard_protocol().train_ratio == 0.7
    protocol = metr_la_leaderboard_protocol()
    split = protocol.split(_sequence(_ramp(200) + 1.0))
    result = protocol.evaluate(_LastValue(), split)
    assert result.num_origins == 40 - 12 - 12 + 1
    assert (result.units, result.aggregation) == ("physical", "pooled")
    assert [m.mae for m in result.horizons] == pytest.approx([3, 6, 12], abs=1e-3)


# --- 5. Raw data, graph direction, tuning ----------------------------------


def test_pems07_archive_loads_in_physical_units() -> None:
    """The tracked archive yields integer vehicle counts and one-way links."""
    sequence = PemsTrafficBenchmark.load_raw_sequence(
        "07", num_timesteps=24, node_indices=[721, 445, 542, 480]
    )
    values = torch.stack([snapshot.x for snapshot in sequence])
    assert values.shape == (24, 4, 1)
    assert values.max() > 50.0
    assert torch.equal(values, values.round())
    # PEMS07.csv lists 721 -> 445 and 542 -> 480, never the reverse.
    assert sequence.edge_index.tolist() == [[0, 2], [1, 3]]


def test_one_way_road_links_stay_one_way() -> None:
    """Mirroring changes the graph, so it happens only on request."""
    adjacency = np.array([[1.0, 0.8, 0.0], [0.0, 1.0, 0.6], [0.0, 0.3, 1.0]])
    pairs = adjacency_to_edge_index(adjacency).t().tolist()
    assert [1, 0] not in pairs
    assert [0, 1] in pairs and [1, 2] in pairs and [2, 1] in pairs
    assert adjacency_to_edge_weight(adjacency).sum() == pytest.approx(4.7)
    mirrored = adjacency_to_edge_index(adjacency, mirror_one_way=True)
    assert [1, 0] in mirrored.t().tolist()


def test_ray_tune_selects_on_validation_loss_by_default() -> None:
    """Model selection must not default to the training loss."""
    assert inspect.signature(run_ray_tune).parameters["metric"].default == "val_loss"
