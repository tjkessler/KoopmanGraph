"""Bar chart of the recorded PEMS07 benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from style import INK, LEAST_SQUARES, NEURAL, plt, save

RECORD = (
    Path(__file__).resolve().parents[2]
    / "benchmarks/pems07/results/pems07_50sensors.json"
)
CONTEXT = "#b9b9b9"
ROWS = (
    ("sensor_autoregression", "Autoregression per sensor, no graph", CONTEXT),
    ("shared_autoregression", "Shared autoregression, no graph", CONTEXT),
    ("graph_dmd", "Graph Koopman operator, least squares", LEAST_SQUARES),
    ("stgcn", "STGCN (compact, 40 epochs)", CONTEXT),
    ("linear_graph_filter", "Linear graph filter", CONTEXT),
    ("graph_koopman", "Graph Koopman operator, neural lift", NEURAL),
    ("historical_average", "Weekly average", CONTEXT),
    ("hold_last", "Hold last value", CONTEXT),
)


def make() -> None:
    """Write ``traffic.png`` from the benchmark record."""
    record = json.loads(RECORD.read_text())
    figure, axes = plt.subplots(figsize=(9, 4.3))
    figure.subplots_adjust(left=0.37, right=0.96, top=0.88, bottom=0.05)
    for position, (name, label, color) in enumerate(ROWS):
        if name in record["models"]:
            entry = record["models"][name]["summary"]["mean_1_12"]["mae"]
            value, spread = entry["mean"], entry["std"] or 0.0
        else:
            value, spread = record["references"][name]["mean_1_12"]["mae"], 0.0
        axes.barh(position, value, height=0.46, color=color)
        if spread > 0.05:
            axes.plot(
                [value - spread, value + spread], [position] * 2, color=INK, lw=1.4
            )
        axes.text(
            max(value, value + spread) + 0.6,
            position,
            f"{value:.1f}",
            va="center",
            color=INK,
        )
        axes.text(-0.8, position, label, ha="right", va="center", color=INK)
    axes.invert_yaxis()
    axes.set_xlim(0, 56)
    axes.set_axis_off()
    axes.axvline(0, color="#c2c2c2", lw=1)
    figure.text(
        0.02,
        0.935,
        "Traffic flow over the next hour: mean absolute error, vehicles per 5 minutes",
        fontsize=12.5,
        fontweight="bold",
    )
    save(figure, "traffic")


if __name__ == "__main__":
    make()
