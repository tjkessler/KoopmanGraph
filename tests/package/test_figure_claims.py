"""The numbers quoted on the front page follow from the code in this repository."""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("scipy")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "docs" / "figures"
sys.path.insert(0, str(FIGURES))

PUBLIC_PAGES = [ROOT / "README.md", *sorted((ROOT / "docs" / "source").glob("*.rst"))]


def test_unseen_grid_forecast_matches_the_caption() -> None:
    import grid_waves
    import numpy as np

    from koopman_graph.baselines import GraphDMDBaseline

    data = grid_waves.training_data()
    assert (len(data), data[0].num_nodes) == (8, 30)
    _, edges, truth = grid_waves.unseen_disturbance()
    noise = np.random.default_rng(0).standard_normal(truth[:2].shape)
    start = grid_waves.as_sequence(truth[:2] + grid_waves.NOISE * noise, edges)[0]
    assert start.num_nodes == 300

    def error(model) -> float:
        """Return the error of the frequencies, which are what the figure shows."""
        forecast = torch.stack([g.x for g in model.predict(start, 75)]).numpy()
        target = truth[1:, :, 1]
        return ((forecast[..., 1] - target) ** 2).sum() / (target**2).sum()

    fitted = error(grid_waves.fit_operator(data))
    for page in (ROOT / "README.md", ROOT / "docs" / "source" / "index.rst"):
        assert f"{fitted:.1%}" in page.read_text(), page.name
    for hops in (1, 2):
        averaging = GraphDMDBaseline(
            time_step=grid_waves.TIME_STEP,
            adjacency="random_walk",
            filter_degree=hops,
            dictionary="linear",
        )
        assert error(averaging.fit(data)) > 0.5


def test_offsets_come_from_nonlinearity_and_noise() -> None:
    """Large swings lower the frequency; measurement noise speeds up the decay."""
    import grid_waves
    import numpy as np

    from koopman_graph.baselines import GraphDMDBaseline
    from koopman_graph.data import MultiTrajectory

    _, edges_unseen = grid_waves.grid_network(300, 99)
    gap = grid_waves.graph_modes(edges_unseen, 300)[0][1:]
    exact = grid_waves.exact_rate(gap)

    def offsets(
        amplitude: float, noise: float, **options: object
    ) -> tuple[float, float]:
        trajectories = []
        for seed in range(8):
            _, edges = grid_waves.grid_network(30, seed)
            generator = np.random.default_rng(seed)
            start = amplitude * generator.standard_normal((30, 2)) * [0.35, 1.0]
            states = grid_waves.simulate(edges, start, 40)
            states = states + noise * generator.standard_normal(states.shape)
            trajectories.append(grid_waves.as_sequence(states, edges))
        model = GraphDMDBaseline(
            time_step=grid_waves.TIME_STEP,
            adjacency="laplacian",
            filter_degree=2,
            dictionary="linear",
            **options,
        )
        operator = model.fit(MultiTrajectory(trajectories)).operator
        if model.correct_noise:
            modes = model.mode_intervals(torch.as_tensor(edges_unseen), 300)
            ends = modes.growth_rate_intervals
            width = 0.5 * (ends[:, 1] - ends[:, 0]) / modes.growth_rates.abs()
            assert 100 * float(width.median()) == pytest.approx(3, abs=0.5)
        hops = [k.detach().numpy() for k in operator._kronecker_hop_matrices()]
        learned = []
        for value, target in zip(gap, exact, strict=True):
            block = sum(value**power * k for power, k in enumerate(hops))
            rates = np.log(np.linalg.eigvals(block).astype(complex))
            rates = rates / grid_waves.TIME_STEP
            learned.append(rates[np.abs(rates - target).argmin()])
        learned = np.array(learned)
        return (
            100 * float(np.median(learned.imag / exact.imag - 1)),
            100 * float(np.median(learned.real / exact.real - 1)),
        )

    noise = grid_waves.NOISE
    assert offsets(0.6, noise) == pytest.approx((-2.5, 11.5), abs=0.5)
    assert offsets(0.3, noise) == pytest.approx((-0.6, 47), abs=1)
    assert offsets(0.6, noise, delays=4) == pytest.approx((-2.4, 1), abs=0.5)
    corrected = offsets(0.6, noise, correct_noise=True)
    assert corrected == pytest.approx((-2.5, 2), abs=0.5)
    assert offsets(0.6, 0.0) == pytest.approx((-2.5, 0), abs=0.3)
    assert offsets(0.03, 0.0) == pytest.approx((0, 0), abs=0.05)


def test_residuals_separate_modes_from_noise_as_shown() -> None:
    import trust

    from koopman_graph.analysis import resdmd

    fitted = trust.record(0, trust.FITTED_STEPS)
    fresh = trust.record(1, trust.FRESH_STEPS)
    report = resdmd(
        fitted[:-1],
        fitted[1:],
        heldout_psi0=fresh[:-1],
        heldout_psi1=fresh[1:],
        tolerance=0.05,
    )
    assert report.eigenvalues.numel() == 36
    magnitudes = report.eigenvalues.abs()[report.trustworthy_mask()]
    assert sorted(magnitudes.tolist()) == pytest.approx(
        [0.93, 0.93, 0.96, 0.96, 0.99, 0.99], abs=2e-3
    )
    # The caption says that the eigenvalues alone do not tell which to trust.
    rejected = report.eigenvalues.abs()[~report.trustworthy_mask()]
    assert int((rejected > 0.93).sum()) >= 10


def test_traffic_numbers_come_from_the_record() -> None:
    path = ROOT / "benchmarks/pems07/results/pems07_50sensors.json"
    record = json.loads(path.read_text())
    readme = (ROOT / "README.md").read_text()
    sentence = next(line for line in readme.splitlines() if "PEMS07" in line)
    names = ("sensor_autoregression", "graph_dmd", "stgcn", "graph_koopman")
    for name in names:
        value = record["models"][name]["summary"]["mean_1_12"]["mae"]["mean"]
        assert f"{value:.1f}" in sentence, name
    hold = record["references"]["hold_last"]["mean_1_12"]["mae"]
    assert f"{hold:.1f}" in sentence


def test_transfer_tables_come_from_the_record() -> None:
    folder = ROOT / "benchmarks" / "network_transfer"
    results = json.loads((folder / "results.json").read_text())["results"]
    page = (ROOT / "docs" / "source" / "benchmarks.rst").read_text()
    rows = {
        "Neural, coupled, stable": "GraphKoopman (stable graph K)",
        "Neural, coupled, unconstrained": "GraphKoopman (graph K)",
        "Neural, no coupling in the operator": "GraphKoopman (per-node K)",
        "Neural, trained on one-step error": "GraphKoopman (one-step loss only)",
        "Least squares, quadratic features": "GraphDMD (quadratic)",
        "Least squares, measurements only": "GraphDMD (linear)",
        "Hold last value": "Hold-last",
        "Plain DMD, one large matrix": "Same network: plain DMD",
        "Least squares with the graph, measurements only": (
            "Same network: GraphDMD (linear)"
        ),
        "Least squares with the graph, quadratic features": (
            "Same network: GraphDMD (quadratic)"
        ),
        "The same, fitted to eight other networks instead": (
            "Same network: GraphDMD (quadratic), fitted on other networks"
        ),
    }
    for label, name in rows.items():
        cells = page.split(f"* - {label}\n")[1].split("* -")[0]
        numbers = [float(x) for x in re.findall(r"\d[\d.]*(?:e-\d+)?", cells)]
        for system in ("linear", "kuramoto"):
            forecast = results[system][name]["forecast"]
            median = forecast["median"]
            assert median == statistics.median(forecast["seeds"])
            if median < 1e-12:  # rounding, which depends on the machine
                continue
            assert any(x == pytest.approx(median, rel=0.06) for x in numbers), (
                label,
                system,
                median,
            )


def test_quoted_ranges_come_from_the_records() -> None:
    folder = ROOT / "benchmarks"
    transfer = json.loads((folder / "network_transfer" / "results.json").read_text())
    stable = transfer["results"]["kuramoto"]["GraphKoopman (stable graph K)"]
    low, high = stable["forecast"]["min"], stable["forecast"]["max"]
    faq = " ".join((ROOT / "docs" / "source" / "faq.rst").read_text().split())
    assert f"ranged from {low:.2f} to {high:.2f}" in faq

    record = folder / "pems07" / "results" / "pems07_couplings.json"
    models = json.loads(record.read_text())["models"]
    errors = {
        name: row["summary"]["mean_1_12"]["mae"]["mean"] for name, row in models.items()
    }
    own_history = errors.pop("shared_autoregression")
    assert len(errors) == 12
    page = " ".join((ROOT / "docs" / "source" / "benchmarks.rst").read_text().split())
    low, high = min(errors.values()), max(errors.values())
    assert f"{low:.1f} to {high:.1f}" in page
    assert f"own history ({own_history:.1f})" in page
    assert own_history < low


def test_seasonal_numbers_come_from_the_record() -> None:
    path = ROOT / "benchmarks/pems07/results/pems07_seasonal_profile.json"
    periods = json.loads(path.read_text())["by_period"]
    error = {
        days: {
            name: f"{statistics.mean(part[name] for part in parts.values()):.1f}"
            for name in parts["56"]
        }
        for days, parts in periods.items()
    }
    page = (ROOT / "docs" / "source" / "time_conditioning.rst").read_text()
    for label, name in (
        ("Raw readings", "raw readings"),
        ("Daily profile", "day"),
        ("Weekly profile, each node alone", "week, own average"),
        ("Weekly profile that borrows", "week"),
    ):
        cells = page.split(f"* - {label}\n")[1].split("* -")[0]
        expected = [
            error[days][name] for days in ("3", "7", "14", "28") if name in error[days]
        ]
        assert re.findall(r"\d+\.\d", cells)[: len(expected)] == expected, label
    changes = " ".join((ROOT / "CHANGELOG.md").read_text().split())
    month, week = error["28"], error["7"]
    assert f"from {month['raw readings']} to {month['week']} vehicles" in changes
    assert f"With one week it falls to {week['week']}." in changes
    alone = min(week["day, own average"], week["week, own average"])
    assert f"without borrowing is then {alone}" in changes
    readme = (ROOT / "benchmarks" / "README.md").read_text()
    columns = ("raw readings", "day, own average", "day", "week, own average", "week")
    for days, row in error.items():
        cells = " | ".join(row.get(name, "–") for name in columns)
        assert f"| {days} days | {cells} |" in readme


def test_images_on_public_pages_exist() -> None:
    static = ROOT / "docs" / "source" / "_static"
    for page in PUBLIC_PAGES:
        for name in re.findall(
            r"_static/([\w./-]+\.(?:png|gif|svg))", page.read_text()
        ):
            assert (static / name).is_file(), f"{page.name}: {name}"
