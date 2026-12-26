"""Noise-corrected fits and the intervals of decay rates, frequencies, and damping."""

from __future__ import annotations

import math
import pickle
import warnings

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.baselines import GraphDMDBaseline, ModeIntervals
from koopman_graph.baselines._mode_intervals import student_quantile
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
from koopman_graph.graph_utils import graph_laplacian_matvec

K_SELF = torch.tensor([[0.97, 0.10], [-0.05, 0.93]], dtype=torch.float64)
K_NBR = torch.tensor([[0.0, 0.0], [-0.10, -0.02]], dtype=torch.float64)
DT = 0.1


def _graph(num_nodes: int, seed: int) -> Tensor:
    """Return a connected undirected random graph."""
    generator = torch.Generator().manual_seed(seed)
    dense = torch.rand(num_nodes, num_nodes, generator=generator) < 1.5 / num_nodes
    path = torch.arange(num_nodes - 1)
    dense[path, path + 1] = True
    return (dense | dense.T).fill_diagonal_(False).nonzero().T


def _record(
    seed: int,
    *,
    steps: int = 40,
    noise: float = 0.0,
    load: float = 0.0,
    offset: float = 0.0,
    inputs: Tensor | None = None,
    masks: Tensor | None = None,
    filler: float = 0.0,
    num_nodes: int = 16,
) -> GraphSnapshotSequence:
    """Simulate damped oscillators coupled by differences, with noisy readings."""
    generator = torch.Generator().manual_seed(seed)
    edges = _graph(num_nodes, seed)

    def draw(*shape: int) -> Tensor:
        return torch.randn(*shape, dtype=torch.float64, generator=generator)

    state = draw(num_nodes, 2) * (0.1 if load else 0.6)
    controls = None if inputs is None else draw(steps, num_nodes, len(inputs))
    rows = [state]
    for step in range(steps - 1):
        neighbors = graph_laplacian_matvec(edges, state)
        state = state @ K_SELF.T + neighbors @ K_NBR.T
        if controls is not None:
            state = state + controls[step] @ inputs
        if load:
            # Neighbors share most of the load, so their errors are related.
            common = 0.8 * draw(1).expand(num_nodes) + 0.6 * draw(num_nodes)
            state = state + load * torch.stack([torch.zeros(num_nodes), common], dim=1)
        rows.append(state)
    values = torch.stack(rows) + offset
    values = values + noise * draw(*values.shape)
    if masks is not None:
        values = torch.where(masks[..., None], values, filler)
    return GraphSnapshotSequence.from_arrays(
        values,
        edges,
        dtype=torch.float64,
        control_inputs=controls,
        observation_masks=masks,
    )


def _true_rates(edges: Tensor, num_nodes: int) -> Tensor:
    """Return the oscillating modes of the simulated network, slowest decay first."""
    eye = torch.eye(num_nodes, dtype=torch.float64)
    laplacian = graph_laplacian_matvec(edges, eye)
    network = torch.kron(eye, K_SELF) + torch.kron(laplacian, K_NBR)
    rates = torch.log(torch.linalg.eigvals(network)) / DT
    rates = rates[rates.imag > 1e-9]
    return rates[rates.real.argsort(descending=True)]


def _fit(recordings: list[GraphSnapshotSequence], **options: object) -> ModeIntervals:
    """Fit with noise correction and return the modes of a new network."""
    options = {"adjacency": "laplacian", "correct_noise": True, **options}
    model = GraphDMDBaseline(time_step=DT, **options).fit(recordings)
    return model.mode_intervals(_graph(10, 999), 10)


def _matched(modes: ModeIntervals, truth: Tensor) -> Tensor:
    """Return which intervals contain the truth, for decay, frequency, and damping."""
    rates = torch.complex(modes.growth_rates, 2 * math.pi * modes.frequencies)
    nearest = (rates[None] - truth[:, None]).abs().argmin(dim=1)
    wanted = (truth.real, truth.imag / (2 * math.pi), -truth.real / truth.abs())
    ends = (
        modes.growth_rate_intervals,
        modes.frequency_intervals,
        modes.damping_ratio_intervals,
    )
    return torch.stack(
        [
            (end[nearest, 0] <= value) & (value <= end[nearest, 1])
            for end, value in zip(ends, wanted, strict=True)
        ]
    )


@pytest.mark.parametrize(
    ("probability", "freedom", "expected"),
    [
        (0.975, 1, 12.7062),
        (0.975, 2, 4.30265),
        (0.975, 4, 2.77645),
        (0.975, 7, 2.36462),
        (0.95, 19, 1.72913),
        (0.995, 30, 2.75000),
        (0.5, 3, 0.0),
    ],
)
def test_student_quantiles_match_the_tables(
    probability: float, freedom: int, expected: float
) -> None:
    """Values of printed tables."""
    assert student_quantile(probability, freedom) == pytest.approx(expected, abs=2e-5)


def test_student_quantile_refuses_impossible_arguments() -> None:
    """Probabilities and degrees of freedom must make sense."""
    for arguments in ((0.4, 3), (1.0, 3), (0.9, 0)):
        with pytest.raises(ValueError, match="need"):
            student_quantile(*arguments)


def test_noise_no_longer_speeds_up_the_decay() -> None:
    """Ordinary least squares is far off, also with many data; the corrected fit not."""
    recordings = [_record(seed, noise=0.05) for seed in range(20)]
    truth = _true_rates(_graph(10, 999), 10)
    plain = GraphDMDBaseline(time_step=DT, adjacency="laplacian").fit(recordings)
    rates = plain.spectrum(_graph(10, 999), 10).growth_rates
    # Without the constant, which does not change.
    assert rates[rates.abs() > 1e-9].max() < 1.2 * truth.real[0]
    modes = _fit(recordings)
    assert modes.growth_rates[0] == pytest.approx(float(truth.real[0]), rel=0.05)
    assert bool(_matched(modes, truth).double().mean() > 0.8)


@pytest.mark.parametrize(
    ("count", "options", "grouping"),
    [
        (8, {"noise": 0.03}, "recordings"),
        (1, {"noise": 0.02, "load": 0.05, "steps": 400}, "blocks of time"),
        (3, {"load": 0.05, "steps": 150}, "blocks of time"),
    ],
)
def test_intervals_contain_the_truth_as_often_as_they_say(
    count: int, options: dict[str, float], grouping: str
) -> None:
    """Coverage of nominal 95% intervals over 40 repetitions of an experiment."""
    truth = _true_rates(_graph(10, 999), 10)
    hits = []
    for trial in range(40):
        runs = [_record(1000 * trial + run, **options) for run in range(count)]
        modes = _fit(runs)
        hits.append(_matched(modes, truth).double().mean(dim=1))
    assert modes.grouping == grouping
    assert (modes.groups == count) == (grouping == "recordings")
    coverage = torch.stack(hits).mean(dim=0)
    assert bool((coverage > 0.87).all()), coverage
    # Wide enough is not enough: the intervals must also say something.
    half = modes.factor * modes.growth_rate_errors[0]
    assert half < modes.growth_rates[0].abs()


def test_the_result_is_exact_without_noise() -> None:
    """Exact data give the exact matrices and errors of the size of rounding."""
    model = GraphDMDBaseline(adjacency="laplacian", correct_noise=True)
    model.fit([_record(seed) for seed in range(6)])
    torch.testing.assert_close(model.operator.K_self[:2, :2], K_SELF, atol=1e-6, rtol=0)
    torch.testing.assert_close(model.operator.K_nbr[:2, :2], K_NBR, atol=1e-6, rtol=0)
    errors = model.standard_errors()["x1"]
    assert max(errors.values()) < 1e-5


def test_offsets_do_not_matter() -> None:
    """A frequency of 50 Hz gives the modes of the deviations."""
    plain = _fit([_record(seed, noise=0.03) for seed in range(8)])
    shifted = _fit([_record(seed, noise=0.03, offset=50.0) for seed in range(8)])
    torch.testing.assert_close(
        shifted.growth_rates, plain.growth_rates, rtol=1e-4, atol=1e-6
    )
    torch.testing.assert_close(
        shifted.growth_rate_errors, plain.growth_rate_errors, rtol=1e-3, atol=1e-6
    )


def test_inputs_are_corrected_too() -> None:
    """The effect of known inputs comes out right next to noisy readings."""
    inputs = torch.tensor([[0.0, 0.2], [0.1, 0.0]], dtype=torch.float64)
    runs = [_record(seed, noise=0.05, inputs=inputs) for seed in range(10)]
    model = GraphDMDBaseline(adjacency="laplacian", correct_noise=True).fit(runs)
    fitted, errors = model.coefficients(), model.standard_errors()
    for channel, name in enumerate(("x0", "x1")):
        for index in range(2):
            gap = abs(fitted[name][f"u{index}"] - float(inputs[index, channel]))
            assert gap < 4 * errors[name][f"u{index}"]
            assert 0 < errors[name][f"u{index}"] < 0.02


def test_missing_readings_are_left_out_and_their_fill_is_ignored() -> None:
    """Whatever stands in for a missing reading has no effect."""
    torch.manual_seed(5)
    masks = torch.rand(8, 60, 16) > 0.03
    results = []
    for filler in (0.0, 1e4):
        runs = [
            _record(seed, noise=0.02, steps=60, masks=masks[seed], filler=filler)
            for seed in range(8)
        ]
        model = GraphDMDBaseline(
            time_step=DT, adjacency="laplacian", correct_noise=True
        ).fit(runs)
        results.append(model.coefficients()["x1"])
    assert results[0] == pytest.approx(results[1], rel=1e-9, abs=1e-12)
    assert results[0]["L(x0)"] == pytest.approx(-0.10, abs=0.01)
    assert "rows left out" in model.summary()


def _numeric_slopes(
    model: GraphDMDBaseline, graph: Data, row: int, column: int
) -> tuple[Tensor, Tensor]:
    """Return the network's eigenvalues, and those after a small change."""
    factors = model._stacked_factors()
    results = []
    for shift in (0.0, 1e-6):
        changed = factors.clone()
        changed[row, column] += shift
        operator = model._build_operator(changed, factors.shape[0], 0)
        network = operator.effective_matrix(graph.edge_index, graph.num_nodes)
        results.append(torch.linalg.eigvals(network))
    return results[0], results[1]


@pytest.mark.parametrize(
    ("adjacency", "hops"),
    [
        ("laplacian", 2),
        ("symmetric", 1),
        ("random_walk", 2),
        ("dual_random_walk", 1),
        ("dual_random_walk", 2),
        ("laplacian", 0),
    ],
)
def test_reaction_of_the_modes_matches_finite_differences(
    adjacency: str, hops: int
) -> None:
    """The derivative of every eigenvalue, for every kind of coupling."""
    runs = [_record(seed, noise=0.01) for seed in range(6)]
    model = GraphDMDBaseline(
        adjacency=adjacency, filter_degree=hops, dictionary="linear", correct_noise=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(runs)
    if adjacency.endswith("random_walk"):
        edges = torch.tensor([[0, 1, 2, 2, 3, 4, 1], [1, 2, 0, 3, 4, 2, 4]])
    else:
        edges = _graph(5, 3)
    graph = Data(edge_index=edges, num_nodes=5)
    from koopman_graph.baselines._mode_intervals import mode_sensitivities

    modes = mode_sensitivities(
        model._stacked_factors(),
        model._graph_filters(graph),
        single=adjacency != "dual_random_walk",
    )
    for row, column in ((0, 1), (1, 0), (1, model._stacked_factors().shape[1] - 1)):
        before, after = _numeric_slopes(model, graph, row, column)
        predicted = modes.eigenvalues + 1e-6 * modes.slopes[:, row, column]
        # Same eigenvalues, and the same ones after the change.
        for ours, theirs in ((modes.eigenvalues, before), (predicted, after)):
            distance = (ours[:, None] - theirs[None]).abs()
            assert float(distance.min(dim=0).values.max()) < 1e-9
            assert float(distance.min(dim=1).values.max()) < 1e-9


def test_a_chain_of_one_way_edges_has_finite_errors() -> None:
    """There the network has too few eigenvectors, but its modes are well defined."""
    model = GraphDMDBaseline(adjacency="random_walk", correct_noise=True)
    model.fit([_record(seed, noise=0.01) for seed in range(6)])
    nodes = torch.arange(29)
    chain = torch.stack([nodes, nodes + 1])
    modes = model.mode_intervals(chain, 30)
    own = torch.linalg.eigvals(model.operator.K_self[:2, :2])
    assert (
        float((modes.eigenvalues[:, None] - own).abs().min(dim=1).values.max()) < 1e-9
    )
    assert bool(torch.isfinite(modes.growth_rate_errors).all())


def test_modes_agree_with_the_spectrum() -> None:
    """The intervals are around the values that ``spectrum`` reports."""
    model = GraphDMDBaseline(time_step=DT, adjacency="laplacian", correct_noise=True)
    model.fit([_record(seed, noise=0.02) for seed in range(8)])
    graph = Data(edge_index=_graph(12, 4), num_nodes=12)
    modes, spectrum = model.mode_intervals(graph), model.spectrum(graph)
    others = torch.nonzero((spectrum.eigenvalues - 1).abs() > 1e-12)[:, 0]
    torch.testing.assert_close(modes.growth_rates, spectrum.growth_rates[others])
    torch.testing.assert_close(
        modes.frequencies.abs(), spectrum.frequencies[others].abs()
    )
    torch.testing.assert_close(modes.damping_ratios, spectrum.damping_ratios[others])


def test_merging_modes_get_no_false_precision() -> None:
    """At critical damping two modes merge, and a linear error estimate fails."""
    from koopman_graph.baselines._mode_intervals import mode_sensitivities

    eye = [torch.eye(1, dtype=torch.float64)]
    nudge = 1e-3 * torch.tensor([[[0.0, 0.0], [1.0, 0.0]]] * 2, dtype=torch.float64)
    critical = torch.tensor([[0.9, 0.1], [1e-7, 0.9]], dtype=torch.float64)
    assert bool(
        torch.isnan(
            mode_sensitivities(critical, eye, single=True).shifts(nudge).real
        ).all()
    )
    apart = torch.tensor([[0.9, 0.1], [0.0, 0.5]], dtype=torch.float64)
    assert bool(
        torch.isfinite(
            mode_sensitivities(apart, eye, single=True).shifts(nudge).real
        ).all()
    )


def test_a_mode_that_may_grow_or_decay_has_an_unknown_damping_ratio() -> None:
    """The ratio jumps between 1 and -1 there, so an error of 0 would be wrong."""
    rates = torch.tensor([-0.01, -2.0, -math.inf], dtype=torch.complex128)
    shifts = 0.05 * torch.ones(4, 3, dtype=torch.complex128)
    modes = ModeIntervals.from_rates(
        torch.exp(rates), rates, shifts, level=0.95, groups=8, grouping="recordings"
    )
    assert bool(torch.isnan(modes.damping_ratio_errors[0]))
    assert float(modes.damping_ratios[1]) == 1.0
    assert float(modes.damping_ratio_errors[1]) == 0.0
    # A mode that is gone after one step has no finite rate.
    assert float(modes.damping_ratios[2]) == 1.0
    assert bool(torch.isnan(modes.growth_rate_errors[2]))


def test_reasons_for_missing_errors_are_given() -> None:
    """Models without reliable errors say why."""
    runs = [_record(seed, noise=0.03) for seed in range(8)]
    with pytest.raises(ValueError, match="correct_noise=True"):
        GraphDMDBaseline(adjacency="laplacian").fit(runs).mode_intervals(runs[0][0])
    # Two readings of a state that one reading determines repeat each other.
    delayed = GraphDMDBaseline(adjacency="laplacian", delays=2, correct_noise=True)
    with pytest.warns(UserWarning, match="No standard errors"):
        delayed.fit(runs)
    with pytest.raises(ValueError, match="earlier readings say too little"):
        delayed.standard_errors()
    few = GraphDMDBaseline(adjacency="laplacian", correct_noise=True)
    with pytest.warns(UserWarning, match="only 2 independent"):
        few.fit(_record(0, noise=0.03, steps=22))
    with pytest.raises(ValueError, match="at least 5"):
        few.mode_intervals(runs[0][0])
    with pytest.raises(ValueError, match="needs at least 4 snapshots, got 3"):
        few.fit(_record(0, steps=3))
    good = GraphDMDBaseline(adjacency="laplacian", correct_noise=True).fit(runs)
    with pytest.raises(ValueError, match="level"):
        good.mode_intervals(runs[0][0], level=95)


def test_terms_that_repeat_each_other_are_named() -> None:
    """If two channels are equal, their effects cannot be told apart."""
    runs = []
    for seed in range(6):
        values = torch.stack([snapshot.x for snapshot in _record(seed, noise=0.03)])
        doubled = torch.cat([values, values[..., :1]], dim=-1)
        runs.append(
            GraphSnapshotSequence.from_arrays(
                doubled, _graph(16, seed), dtype=torch.float64
            )
        )
    model = GraphDMDBaseline(adjacency="laplacian", correct_noise=True)
    with pytest.warns(UserWarning, match="apart: .*x0.*x2"):
        model.fit(runs)


def test_saved_models_keep_their_uncertainty(tmp_path) -> None:
    """Files and pickles give the same intervals and coefficients."""
    model = GraphDMDBaseline(time_step=DT, adjacency="laplacian", correct_noise=True)
    model.fit([_record(seed, noise=0.02) for seed in range(8)])
    graph = Data(edge_index=_graph(10, 999), num_nodes=10)
    expected = model.mode_intervals(graph).to_dict()
    model.save(tmp_path / "model.safetensors")
    loaded = GraphDMDBaseline.load(tmp_path / "model.safetensors")
    for other in (loaded, pickle.loads(pickle.dumps(model))):
        assert other.correct_noise
        result = other.mode_intervals(graph).to_dict()
        for name, values in expected.items():
            torch.testing.assert_close(
                torch.from_numpy(result[name]), torch.from_numpy(values)
            )
    assert "correct_noise=True" in repr(loaded)


def test_files_of_the_previous_version_can_be_read(tmp_path) -> None:
    """Version 0.19 wrote no entry about noise."""
    import json

    from safetensors import safe_open
    from safetensors.torch import save_file

    model = GraphDMDBaseline(adjacency="laplacian").fit([_record(0)])
    path = tmp_path / "model.safetensors"
    model.save(path)
    with safe_open(str(path), framework="pt") as file:
        metadata = file.metadata()
        tensors = {name: file.get_tensor(name) for name in file.keys()}  # noqa: SIM118
    config = json.loads(metadata["config"])
    del config["correct_noise"]
    for name in ("groups", "grouping", "problem"):
        del config["training"][name]
    metadata |= {"config": json.dumps(config), "format_version": "1"}
    save_file(tensors, str(path), metadata=metadata)
    loaded = GraphDMDBaseline.load(path)
    assert loaded.coefficients() == model.coefficients()
    assert not loaded.correct_noise


def test_printed_results_show_the_errors() -> None:
    """The summary puts errors in brackets, and the modes print as a table."""
    model = GraphDMDBaseline(time_step=DT, adjacency="laplacian", correct_noise=True)
    model.fit([_record(seed, noise=0.02) for seed in range(8)])
    text = model.summary(["angle", "speed"])
    assert "standard errors in brackets, from 8 recordings" in text
    error = model.standard_errors(["angle", "speed"])["speed"]["L(angle)"]
    assert f"({error:.2g}) L(angle)" in text
    table = str(model.mode_intervals(_graph(30, 1), 30)).splitlines()
    assert table[0] == "95% intervals from 8 recordings"
    assert "growth rate" in table[1]
    assert table[-1].startswith("... and")
    assert "+/-" in table[2]


def _controlled(seed: int, gain: float, noise: float = 0.05) -> GraphSnapshotSequence:
    """Record oscillators whose input follows the noisy reading, plus a test signal."""
    generator = torch.Generator().manual_seed(seed)
    edges = _graph(16, seed)

    def draw(*shape: int) -> Tensor:
        return torch.randn(*shape, dtype=torch.float64, generator=generator)

    state, readings, inputs = 0.6 * draw(16, 2), [], []
    for _ in range(40):
        readings.append(state + noise * draw(16, 2))
        inputs.append(-gain * readings[-1][:, 1:] + 0.1 * draw(16, 1))
        push = torch.tensor([[0.0, 0.1]], dtype=torch.float64)
        neighbors = graph_laplacian_matvec(edges, state)
        state = state @ K_SELF.T + neighbors @ K_NBR.T + inputs[-1] @ push
    return GraphSnapshotSequence.from_arrays(
        torch.stack(readings),
        edges,
        dtype=torch.float64,
        control_inputs=torch.stack(inputs),
    )


def test_feedback_from_the_readings_is_detected() -> None:
    """Such inputs contain the noise of the reading, which breaks the correction."""
    model = GraphDMDBaseline(adjacency="laplacian", correct_noise=True)
    with pytest.warns(UserWarning, match="feedback"):
        model.fit([_controlled(seed, gain=0.5) for seed in range(8)])
    with pytest.raises(ValueError, match="feedback"):
        model.standard_errors()
    # The way out that the message names.
    plain = GraphDMDBaseline(adjacency="laplacian").fit(
        [_controlled(seed, gain=0.5) for seed in range(8)]
    )
    assert plain.coefficients()["x1"]["u0"] == pytest.approx(0.1, abs=0.01)
    # Inputs that only happen to be there raise no alarm.
    model.fit([_controlled(seed, gain=0.0) for seed in range(8)])
    gap = abs(model.coefficients()["x1"]["u0"] - 0.1)
    assert gap < 4 * model.standard_errors()["x1"]["u0"]


def _refusals(runs: list[GraphSnapshotSequence], **options: object) -> str | None:
    """Fit with the correction and return why there are no errors."""
    options = {"adjacency": "laplacian", **options}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GraphDMDBaseline(correct_noise=True, **options).fit(runs)
    return model._training.problem


def _shifted(
    run: GraphSnapshotSequence, rest: Tensor, measured: int = 2
) -> GraphSnapshotSequence:
    """Add a value of its own to every node, and keep some channels."""
    values = torch.stack([snapshot.x for snapshot in run]) + rest
    return GraphSnapshotSequence.from_arrays(
        values[..., :measured], run.edge_index, dtype=torch.float64
    )


@pytest.mark.parametrize("size", [0.03, 0.3, 3.0])
def test_offsets_of_sensors_are_detected(size: float) -> None:
    """Also if they are as small as the noise, and with a hidden state."""
    generator = torch.Generator().manual_seed(5)
    rest = size * torch.randn(16, 2, dtype=torch.float64, generator=generator)
    runs = [_record(seed, noise=0.03) for seed in range(10)]
    # One network with the same sensors in every recording.
    assert "of their own" in _refusals([_shifted(run, rest) for run in runs])
    if size >= 0.3:
        hidden = [_shifted(run, rest, measured=1) for run in runs]
        assert "of their own" in _refusals(hidden, delays=2)
    assert _refusals(runs) is None
    assert (
        _refusals([_shifted(r, 0 * rest, measured=1) for r in runs], delays=2) is None
    )


@pytest.mark.parametrize("load", [0.0, 0.05])
def test_a_channel_with_the_resting_value_is_enough(load: float) -> None:
    """The model then explains what each node rests at, and the errors are right."""
    runs, bare = [], []
    for seed in range(8):
        run = _record(seed, noise=0.03, load=load, steps=60)
        generator = torch.Generator().manual_seed(seed)
        rest = torch.randn(16, 2, dtype=torch.float64, generator=generator)
        values = torch.stack([snapshot.x for snapshot in run]) + rest
        values = torch.cat([values, rest.expand(60, -1, -1)], dim=-1)
        runs.append(
            GraphSnapshotSequence.from_arrays(
                values, run.edge_index, dtype=torch.float64
            )
        )
        bare.append(_shifted(run, rest))
    assert _refusals(bare) is not None
    model = GraphDMDBaseline(adjacency="laplacian", correct_noise=True).fit(runs)
    found, error = model.coefficients(), model.standard_errors()
    for name, term, exact in (
        ("x0", "x0", K_SELF[0, 0]),
        ("x1", "x1", K_SELF[1, 1]),
        ("x1", "L(x0)", K_NBR[1, 0]),
        # The resting value enters with 1 minus the coefficient of the reading.
        ("x0", "x2", 1 - K_SELF[0, 0]),
    ):
        assert abs(found[name][term] - float(exact)) < 4 * error[name][term]


@pytest.mark.parametrize("wobble", [0.001, 0.03, 0.1])
@pytest.mark.parametrize("load", [0.0, 0.05])
def test_a_measured_resting_value_is_enough(wobble: float, load: float) -> None:
    """Its noise moves the channel, which must not count as movement of the node."""
    runs = []
    for seed in range(8):
        run = _record(seed, noise=0.03, load=load, steps=60)
        generator = torch.Generator().manual_seed(seed)
        rest = torch.randn(16, 2, dtype=torch.float64, generator=generator)
        noise = torch.randn(60, 16, 2, dtype=torch.float64, generator=generator)
        values = torch.stack([snapshot.x for snapshot in run]) + rest
        values = torch.cat([values, rest + wobble * noise], dim=-1)
        runs.append(
            GraphSnapshotSequence.from_arrays(
                values, run.edge_index, dtype=torch.float64
            )
        )
    assert _refusals(runs) is None


@pytest.mark.parametrize(("noise", "load"), [(0.03, 0.005), (0.1, 0.02)])
@pytest.mark.parametrize("size", [0.3, 1.0, 5.0])
def test_resting_values_of_a_quiet_network_are_detected(
    noise: float, load: float, size: float
) -> None:
    """If nothing moves visibly, a state must not pass for a channel that is still."""
    for trial in range(4):
        runs = []
        for seed in range(100 * trial, 100 * trial + 8):
            run = _record(seed, noise=noise, load=load, steps=110, num_nodes=12)
            generator = torch.Generator().manual_seed(seed)
            rest = torch.randn(12, 2, dtype=torch.float64, generator=generator)
            values = torch.stack([snapshot.x for snapshot in run])[50:] + size * rest
            runs.append(
                GraphSnapshotSequence.from_arrays(
                    values, run.edge_index, dtype=torch.float64
                )
            )
        assert _refusals(runs) is not None


def test_resting_values_of_small_networks_without_noise() -> None:
    """Rounding must not make a perfectly predicted channel look still."""
    passed = 0
    for trial in range(40):
        runs = []
        for seed in range(10 * trial, 10 * trial + 6):
            run = _record(seed, load=0.05, num_nodes=4)
            generator = torch.Generator().manual_seed(seed)
            rest = torch.randn(4, 2, dtype=torch.float64, generator=generator)
            runs.append(_shifted(run, rest))
        passed += _refusals(runs) is None
    assert passed <= 1


@pytest.mark.parametrize("wobble", [0.001, 0.03])
def test_inputs_near_a_level_of_each_node_are_fine(wobble: float) -> None:
    """A load that hardly changes does not tell its effect by its changes."""
    effect = torch.tensor([[0.0, 0.1]], dtype=torch.float64)
    runs = []
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)

        def draw(*shape: int, source: torch.Generator = generator) -> Tensor:
            return torch.randn(*shape, dtype=torch.float64, generator=source)

        edges = _graph(12, seed)
        controls = draw(1, 12, 1) + wobble * draw(60, 12, 1)
        state, rows = 0.6 * draw(12, 2), []
        for step in range(60):
            rows.append(state + 0.03 * draw(12, 2))
            state = (
                state @ K_SELF.T
                + graph_laplacian_matvec(edges, state) @ K_NBR.T
                + controls[step] @ effect
                + 0.05 * draw(12, 2)
            )
        runs.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack(rows), edges, dtype=torch.float64, control_inputs=controls
            )
        )
    assert _refusals(runs) is None


@pytest.mark.parametrize("load", [0.05, 0.2])
def test_simulations_without_measurement_noise_are_fine(load: float) -> None:
    """Forces act on the speed, so the equation of the angle is exact.

    Only rounding is left in it, which must not count as a resting value.
    """
    for seed in range(3):
        runs = [_record(10 * seed + part, load=load, steps=60) for part in range(8)]
        assert _refusals(runs) is None


@pytest.mark.parametrize(
    "kind",
    ["constant", "ramp", "sine", "two sines", "step", "random", "last reading"],
)
@pytest.mark.parametrize("load", [0.0, 0.05])
def test_inputs_from_outside_are_no_feedback(kind: str, load: float) -> None:
    """Also if the past predicts them exactly, so that only rounding is left."""
    ring = torch.arange(12)
    edges = torch.stack([ring, (ring + 1) % 12])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    effect = torch.tensor([[0.0, 0.1]], dtype=torch.float64)
    time = torch.arange(60, dtype=torch.float64)
    runs = []
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)

        def draw(*shape: int, source: torch.Generator = generator) -> Tensor:
            return torch.randn(*shape, dtype=torch.float64, generator=source)

        size = draw(12, 1)
        shape = {
            "constant": torch.ones(60),
            "ramp": time / 60,
            "sine": torch.sin(0.3 * time),
            "two sines": torch.sin(0.3 * time) + 0.7 * torch.sin(0.9 * time),
            "step": time >= 30,
        }.get(kind)
        controls = draw(60, 12, 1)
        if shape is not None:
            controls = shape.double()[:, None, None] * size
        state, rows = 0.6 * draw(12, 2), []
        for step in range(60):
            rows.append(state + 0.03 * draw(12, 2))
            if kind == "last reading":
                # A controller that needs one step to react sees no noise in common.
                controls[step] = -0.5 * rows[max(0, step - 1)][:, 1:]
            state = (
                state @ K_SELF.T
                + graph_laplacian_matvec(edges, state) @ K_NBR.T
                + controls[step] @ effect
                + load * draw(12, 2)
            )
        runs.append(
            GraphSnapshotSequence.from_arrays(
                torch.stack(rows), edges, dtype=torch.float64, control_inputs=controls
            )
        )
    problem = _refusals(runs)
    if kind == "last reading" and problem is not None:
        assert "too little about the present" in problem
        return
    assert problem is None


def test_random_inputs_of_few_recordings_are_no_feedback() -> None:
    """With five recordings, five standard errors occur by chance."""
    wrong = 0
    for trial in range(40):
        effects = 0.1 * torch.ones(4, 2, dtype=torch.float64)
        runs = [
            _record(100 * trial + seed, noise=0.05, load=0.1, inputs=effects)
            for seed in range(5)
        ]
        wrong += "feedback" in (_refusals(runs) or "")
    assert wrong <= 1


def test_nodes_with_resting_values_of_their_own_are_detected() -> None:
    """One constant cannot describe them, and decay would look far too slow."""

    def shifted(seed: int) -> GraphSnapshotSequence:
        run = _record(seed, noise=0.03)
        generator = torch.Generator().manual_seed(seed)
        rest = torch.randn(16, 2, dtype=torch.float64, generator=generator)
        values = torch.stack([snapshot.x for snapshot in run]) + rest
        return GraphSnapshotSequence.from_arrays(
            values, run.edge_index, dtype=torch.float64
        )

    runs = [shifted(seed) for seed in range(8)]
    model = GraphDMDBaseline(adjacency="laplacian", correct_noise=True)
    with pytest.warns(UserWarning, match="rest at values of their own"):
        model.fit(runs)


def test_constant_data_have_no_errors() -> None:
    """Nothing can be learned from data without movement, and nothing crashes."""
    still = torch.full((30, 16, 2), 5.0)
    for level, dictionary in ((5.0, "affine"), (0.0, "linear")):
        run = GraphSnapshotSequence.from_arrays(still / 5 * level, _graph(16, 0))
        model = GraphDMDBaseline(
            adjacency="laplacian", dictionary=dictionary, correct_noise=True
        )
        with pytest.warns(UserWarning, match="nothing moves"):
            model.fit(run)
        forecast = model.predict(run[0], 3)[2].x
        torch.testing.assert_close(forecast, run[0].x)


def test_real_modes_are_exactly_real_and_all_listed() -> None:
    """Rounding must not turn a decay into an oscillation of frequency 1e-20."""
    generator = torch.Generator().manual_seed(1)
    ring = torch.arange(12)
    edges = torch.stack([ring, (ring + 1) % 12])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    own = torch.diag(torch.tensor([0.95, 0.9, 0.7], dtype=torch.float64))
    own[0, 1] = own[1, 2] = 0.1
    runs = []
    for _ in range(6):
        state = torch.randn(12, 3, dtype=torch.float64, generator=generator)
        rows = []
        for _ in range(30):
            rows.append(state)
            pull = 0.5 * (state.roll(1, 0) + state.roll(-1, 0))
            state = state @ own.T + 0.03 * pull
        values = torch.stack(rows)
        noise = torch.randn(values.shape, dtype=torch.float64, generator=generator)
        runs.append(
            GraphSnapshotSequence.from_arrays(
                values + 0.01 * noise, edges, dtype=torch.float64
            )
        )
    for adjacency in ("random_walk", "laplacian"):
        model = GraphDMDBaseline(adjacency=adjacency, correct_noise=True).fit(runs)
        modes = model.mode_intervals(runs[0][0])
        slow = modes.eigenvalues.abs() > 0.8
        assert bool((modes.frequencies[slow] == 0).all())
        first = f"{float(modes.growth_rates[0]):.4g} +/-"
        assert first in str(modes).splitlines()[2]


def test_equal_modes_of_a_symmetric_graph_have_errors() -> None:
    """Twins of a symmetry stay equal, so they are not about to merge."""
    from koopman_graph.baselines._mode_intervals import mode_sensitivities

    ring = torch.arange(8)
    forward = torch.zeros(8, 8, dtype=torch.float64)
    forward[ring, (ring + 1) % 8] = 0.5
    forward = forward + forward.T
    filters = [torch.eye(8, dtype=torch.float64), forward, forward.clone()]
    own = torch.tensor([[1.0, 0.1], [-0.9, 0.9]], dtype=torch.float64)
    link = torch.tensor([[0.0, 0.0], [0.1, 0.0]], dtype=torch.float64)
    modes = mode_sensitivities(torch.cat([own, link, link], 1), filters, single=False)
    nudge = 1e-3 * torch.ones(3, 2, 6, dtype=torch.float64)
    assert bool(torch.isfinite(modes.shifts(nudge).real).all())


def test_an_interval_of_a_fast_mode_reaches_to_minus_infinity() -> None:
    """If a mode may be gone after one step, only an upper end is known."""
    factors = torch.tensor([0.9, 0.05], dtype=torch.complex128)
    rates = torch.log(factors) / DT
    # The error of both factors is 0.03 per step.
    shifts = torch.full((8, 2), 0.03 / 8**0.5) / (factors * DT)
    modes = ModeIntervals.from_rates(
        factors,
        rates,
        shifts,
        level=0.95,
        groups=8,
        grouping="recordings",
        time_step=DT,
    )
    ends = torch.exp(DT * modes.growth_rate_intervals)
    half = modes.factor * 0.03
    expected = torch.tensor([[0.9 - half, 0.9 + half], [0.0, 0.05 + half]])
    torch.testing.assert_close(ends, expected.double())
    assert bool(torch.isnan(modes.frequency_errors[1]))
    assert bool(torch.isfinite(modes.frequency_errors[0]))


@pytest.mark.parametrize("dictionary", ["affine", "linear"])
@pytest.mark.parametrize("load", [0.0, 0.05])
def test_the_check_of_resting_values(dictionary: str, load: float) -> None:
    """It finds them in every kind of data, and only if they are there."""
    options = {"noise": 0.03, "load": load, "steps": 60}
    clean = [_record(seed, **options) for seed in range(6)]
    moved = []
    for seed, run in enumerate(clean):
        generator = torch.Generator().manual_seed(seed)
        rest = 0.5 * torch.randn(16, 2, dtype=torch.float64, generator=generator)
        values = torch.stack([snapshot.x for snapshot in run]) + rest
        moved.append(
            GraphSnapshotSequence.from_arrays(
                values, run.edge_index, dtype=torch.float64
            )
        )
    model = GraphDMDBaseline(
        adjacency="laplacian", dictionary=dictionary, correct_noise=True
    )
    model.fit(clean)
    assert model._training.problem is None
    with pytest.warns(UserWarning, match="does not explain"):
        model.fit(moved)


def test_a_wrong_kind_of_coupling_is_detected() -> None:
    """Heat on a path with averages normalized by degree is no plain Laplacian."""
    runs = [
        SyntheticDynamicGraphBenchmark.generate(
            num_nodes=12, num_timesteps=40, noise_std=0.02, seed=seed
        )
        for seed in range(8)
    ]
    with pytest.warns(UserWarning, match="try another adjacency"):
        GraphDMDBaseline(adjacency="laplacian", correct_noise=True).fit(runs)
    right = GraphDMDBaseline(adjacency="symmetric", correct_noise=True).fit(runs)
    assert right._training.problem is None


def test_large_networks_with_random_loads_raise_no_alarm() -> None:
    """More data must not turn a small approximation into a finding."""
    generator = torch.Generator().manual_seed(0)
    ring = torch.arange(100)
    edges = torch.stack([ring, (ring + 1) % 100])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    runs = []
    for _ in range(10):
        state = torch.randn(100, 1, dtype=torch.float64, generator=generator)
        rows = []
        for _ in range(80):
            rows.append(state)
            pull = 0.5 * (state.roll(1, 0) + state.roll(-1, 0))
            push = torch.randn(100, 1, dtype=torch.float64, generator=generator)
            state = 0.8 * state + 0.15 * pull + 0.3 * push
        values = torch.stack(rows[20:])
        noise = torch.randn(values.shape, dtype=torch.float64, generator=generator)
        runs.append(
            GraphSnapshotSequence.from_arrays(
                values + 0.1 * noise, edges, dtype=torch.float64
            )
        )
    model = GraphDMDBaseline(adjacency="random_walk", correct_noise=True).fit(runs)
    found, errors = model.coefficients()["x0"], model.standard_errors()["x0"]
    assert abs(found["x0"] - 0.8) < 4 * errors["x0"]
    assert abs(found["W(x0)"] - 0.15) < 4 * errors["W(x0)"]
