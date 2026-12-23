"""Draw the figures and print every number quoted in the paper.

Run ``python papers/size_transfer/make_figures.py`` after the experiments in
``benchmarks/size_transfer``. It writes PDF files to ``papers/size_transfer/figures`` and
the quoted numbers to ``papers/size_transfer/numbers.txt``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import draw
import numpy as np
from draw import LABELS, MODELS, STUDY, best_cut, c, median, value

HERE = Path(__file__).parent
notes: list[str] = []
SUFFIXES = ("_error", "_hub", "_long", "_push_angle", "_push_frequency")


def note(text: str) -> None:
    """Record a number for the paper."""
    notes.append(text)
    print(text)


def load(name: str) -> list[dict]:
    """Read a record; ``None`` marks an error that overflowed."""
    return json.loads((STUDY / name).read_text())


def scientific(error: float) -> str:
    """Format an error for the paper."""
    if not np.isfinite(error):
        return r"$\infty$"
    if 1 < error < 1.05:
        return f"{error:.2f}"  # Shown as a failure and not rounded to 1.
    if 1e-3 <= error < 100:
        return f"{float(f'{error:.2g}'):g}"
    power = int(np.floor(np.log10(error)))
    lead = f"{error / 10.0**power:.1f}"
    return rf"${lead} \times 10^{{{power}}}$"


def write_table(rows: list[dict]) -> None:
    """Write the rows of the error table."""
    lines = []
    for system in c.SYSTEMS:
        for k, (model, style) in enumerate(MODELS.items()):
            cells = []
            for nodes in (64, 256, 1024, 4096):
                group = [
                    r
                    for r in rows
                    if (r["system"], r["family"], r["noise"], r["nodes"])
                    == (system, "hubs-2.1", 0.01, nodes)
                ]
                cells.append(
                    scientific(
                        median(
                            [
                                r[
                                    f"{r['chosen_step'] if model == 'step' else model}_error"
                                ]
                                for r in group
                            ]
                        )
                    )
                )
            label = style["label"][0].upper() + style["label"][1:]
            lines.append(
                f"    {LABELS[system] if k == 0 else ''} & {label} & {' & '.join(cells)} \\\\"
            )
        lines.append(r"    \midrule")
    (HERE / "table_errors.tex").write_text(
        "\n".join([*lines[:-1], r"    \bottomrule"]) + "\n"
    )


def write_local_table(rows: list[dict], extra: list[dict]) -> None:
    """Write the rows of the table for the local fit."""
    keys = ("network", "setting", "system", "seed")
    more = {tuple(r[k] for k in keys): r for r in extra}
    # The baselines have a record of their own, for the same fits.
    # A solver that did not converge has no error; the baselines use the eigenbasis instead.
    rows = [
        more.get(tuple(r[k] for k in keys), {})
        | {k: v for k, v in r.items() if v is not None}
        for r in rows
    ]
    rows += [r for r in extra if r["seed"] >= 5]
    models = {
        "local_step1": "Step, one hop",
        "local_clamped_degree": "Step, one hop, clamped",
        "local_implicit": "Implicit step",
        "local_rate": "Rate",
        "local_clipped": "Rate, clipped",
        "local_sparse_0.05": "Rate, sparse",
        "local_invariant": "Shift-invariant",
        "local_kinematic": "Kinematic",
        "local_signed": "Kinematic, nonnegative",
        "local_dissipative": "Dissipative rate",
    }
    lines = []
    for setting, label in (
        ("embedded", "Pieces with the largest hub"),
        ("hidden hub", "Pieces without the largest hub"),
    ):
        # LaTeX does not allow a file to begin with this heading; the paper has the first one.
        if setting != "embedded":
            lines.append(rf"    \multicolumn{{10}}{{l}}{{\emph{{{label}}}}} \\")
        hubs = [
            r for r in rows if r["setting"] == setting and r["network"][:4] != "IEEE"
        ]
        for model, name in models.items():
            cells = []
            for swing, further in ((True, False), (True, True), (False, False)):
                errors = [
                    value(r[f"{model}_error"])
                    for r in hubs
                    if (r["system"] == "swing", r["seed"] >= 5) == (swing, further)
                    and f"{model}_error" in r
                ]
                if errors:
                    lost = sum(e > 1 for e in errors)
                    cells += [
                        f"{lost}/{len(errors)}",
                        scientific(float(np.median(errors))),
                        scientific(max(errors)),
                    ]
                else:
                    cells += ["", "", ""]
            lines.append("    " + " & ".join([name, *cells]) + r" \\")
        lines.append(r"    \midrule")
    text = "\n".join([*lines[:-1], r"    \bottomrule"])
    (HERE / "table_local.tex").write_text(text + "\n")


def write_sensitivity_table(rows: list[dict]) -> None:
    """Write the rows of the table for noise and sampling, and print the other systems."""
    lines = []
    cases = list(dict.fromkeys((r["noise"], r["scale"]) for r in rows))
    for system in dict.fromkeys(r["system"] for r in rows):
        for noise, scale in cases:
            group = [
                r
                for r in rows
                if (r["system"], r["noise"], r["scale"]) == (system, noise, scale)
            ]
            cells = []
            for model in (
                *("rate", "sparse 0.02", "sparse 0.05", "sparse 0.1"),
                *("invariant", "kinematic", "signed", "dissipative"),
            ):
                if f"{model}_error" not in group[0]:
                    continue
                errors = [value(r[f"{model}_error"]) for r in group]
                lost = f"{sum(e > 1 for e in errors)}/{len(errors)}"
                middle, worst = (
                    scientific(float(np.median(errors))),
                    scientific(max(errors)),
                )
                text = f"{model} failed {lost}, median {middle}, largest {worst}"
                if f"{model}_mode" in group[0]:
                    kinds = [r[f"{model}_mode"] for r in group]
                    failed = [
                        r[f"{model}_mode"]
                        for r in group
                        if value(r[f"{model}_error"]) > 1
                    ]
                    text += (
                        f", growing real {kinds.count('real')} and oscillating "
                        f"{kinds.count('oscillating')}, of the failed {failed.count('real')} and "
                        f"{failed.count('oscillating')}"
                    )
                note(f"sensitivity {system}, noise {noise}, interval x{scale}: {text}")
                if model == "rate":
                    cells += [lost, middle]
                elif model in ("sparse 0.05", "signed", "dissipative"):
                    cells += [lost, middle, worst]
            if system == "swing":
                lines.append(
                    rf"    {100 * noise:g}\% & {scale:g}$\Delta t$ & "
                    + " & ".join(cells)
                    + r" \\"
                )
    text = "\n".join([*lines, r"    \bottomrule"])
    (HERE / "table_sensitivity.tex").write_text(text + "\n")
    for name in dict.fromkeys(r["network"] for r in rows):
        group = [
            r for r in rows if (r["network"], r["noise"], r["scale"]) == (name, 0.01, 1)
        ]
        note(
            f"sensitivity {name}: degree of complete nodes, median "
            f"{np.median([r['median_degree'] for r in group]):g}, largest "
            f"{min(r['largest_degree'] for r in group)}-{max(r['largest_degree'] for r in group)}"
        )


def write_hub_table(main: list[dict], networks: list[dict]) -> None:
    """Write errors for all nodes, nodes beyond the fitted degrees, and the largest hub."""
    real = [
        r for r in networks if r["setting"] == "embedded" and r["network"][:4] != "IEEE"
    ]
    drawn = [
        r
        for r in main
        if (r["family"], r["noise"], r["nodes"]) == ("hubs-2.1", 0.01, 4096)
    ]
    for system in c.SYSTEMS:
        parts = [r["hub_variance"] for r in real if r["system"] == system]
        note(
            f"variance of the largest hub relative to the average node, {system}: median "
            f"{np.median(parts):.2g}, largest {max(parts):.2g}, above 0.01 in "
            f"{sum(v > 0.01 for v in parts)} of {len(parts)}"
        )
        for model in ("local_dissipative", "local_coupled", "exact"):
            group = [r for r in real if r["system"] == system and f"{model}_hub" in r]
            if group:
                hub = [value(r[f"{model}_hub"]) for r in group]
                size = [value(r[f"{model}_hub"]) * r["hub_variance"] for r in group]
                note(
                    f"  error at the hub, {model}: median {np.median(hub):.2g}, above 1 in "
                    f"{sum(e > 1 for e in hub)} of {len(hub)}; in units of the variance of "
                    f"the average node: median {np.median(size):.2g}, largest "
                    f"{max(size):.2g}, above 0.1 in {sum(e > 0.1 for e in size)}"
                )
    lines = []
    for label, rows, prefix in (
        ("Software networks", real, "local_"),
        ("Random graphs", drawn, ""),
    ):
        for k, system in enumerate(c.SYSTEMS):
            group = [r for r in rows if r["system"] == system]
            cells = []
            for model in (f"{prefix}dissipative", "exact"):
                for part in ("error", "beyond", "hub"):
                    errors = [
                        value(r[f"{model}_{part}"])
                        for r in group
                        if f"{model}_{part}" in r
                    ]
                    if not errors:
                        cells.append("")
                        continue
                    cells.append(scientific(float(np.median(errors))))
                    note(
                        f"by degree, {label}, {system}, {model}, {part}: median "
                        f"{np.median(errors):.2g}, {min(errors):.2g} to {max(errors):.2g}, above 1 "
                        f"in {sum(e > 1 for e in errors)} of {len(errors)}"
                    )
            lines.append(
                f"    {label if k == 0 else ''} & {LABELS[system]} & "
                + " & ".join(cells)
                + r" \\"
            )
        lines.append(r"    \midrule")
        for model in (f"{prefix}rate", f"{prefix}implicit", f"{prefix}kinematic"):
            errors = [
                value(r[f"{model}_hub"])
                for r in rows
                if r["system"] == "swing" and f"{model}_hub" in r
            ]
            if errors:
                note(
                    f"by degree, {label}, swing, {model}, hub: median {np.median(errors):.2g}, "
                    f"{min(errors):.2g} to {max(errors):.2g}, above 1 in "
                    f"{sum(e > 1 for e in errors)} of {len(errors)}"
                )
    text = "\n".join([*lines[:-1], r"    \bottomrule"])
    (HERE / "table_hubs.tex").write_text(text + "\n")


def report_origin(rows: list[dict]) -> None:
    """Print where rate models grow, with and without noise and nonlinearity."""
    for key in dict.fromkeys((r["coupling"], r["graphs"], r["noise"]) for r in rows):
        group = [r for r in rows if (r["coupling"], r["graphs"], r["noise"]) == key]
        zero = sum(r["growth_at_zero"] > 1.01 for r in group)
        beyond = sum(r["growth_beyond"] > 1.01 for r in group)
        note(
            f"origin {key[0]}, {key[1]} graphs, noise {key[2]}: growth above 1.01 at zero in "
            f"{zero} and beyond training in {beyond} of {len(group)} fits"
        )


def failures(rows: list[dict], flag: object, error: object) -> str:
    """Return the four counts of a prediction as text."""
    table = Counter((bool(flag(r)), bool(value(error(r)) > 1)) for r in rows)
    names = {
        (True, True): "failed and predicted",
        (False, True): "failed, missed",
        (True, False): "false alarm",
        (False, False): "neither",
    }
    return ", ".join(f"{text} {table[key]}" for key, text in names.items())


def report(main: list, critical: list, networks: list) -> None:
    """Print the numbers quoted for the linear experiments."""
    cases = [
        {
            "growth": value(r[f"step{h}_growth"]) ** c.STEPS,
            "error": r[f"step{h}_error"],
            "trial": value(r[f"step{h}_trial"]),
            "ratio": r["largest_eigenvalue"] / r["training_eigenvalue"],
            "largest": r["largest_eigenvalue"],
            "kind": (r["system"], h),
            "distance": r["largest_eigenvalue"] / value(r[f"step{h}_critical"]),
        }
        for r in main
        for h in (1, 2, 3)
    ]
    for limit in (3, 10, 30):
        counts = failures(cases, lambda k: k["growth"] > limit, lambda k: k["error"])  # noqa: B023
        note(f"main rule, limit {limit}: {counts} of {len(cases)}")
    failed = [value(k["error"]) > 1 for k in cases]
    for name in ("growth", "trial", "ratio", "largest"):
        best = best_cut([k[name] for k in cases], failed)[1]
        note(f"main, best threshold on {name} in hindsight: {best} errors")
    separate = 0
    for kind in dict.fromkeys(k["kind"] for k in cases):
        some = [
            (k["largest"], bad)
            for k, bad in zip(cases, failed, strict=True)
            if k["kind"] == kind
        ]
        separate += best_cut(*map(list, zip(*some, strict=True)))[1]
    note(
        f"main, separate thresholds on the eigenvalue per system and hops: {separate} errors"
    )
    counts = failures(cases, lambda k: k["trial"] > 10, lambda k: k["error"])
    note(f"main, trial forecast grows more than 10: {counts}")
    for label, factor, extra in (
        ("largest degree plus one", 1, 1),
        ("twice the degree", 2, 0),
    ):
        simple = [
            (
                factor * r["largest_degree"] + extra,
                value(r[f"step{h}_critical"]),
                r[f"step{h}_error"],
            )
            for r in main
            for h in (1, 2, 3)
        ]
        counts = failures(simple, lambda k: k[0] > k[1], lambda k: k[2])
        note(f"main rule with {label}: {counts}")
    hold = [r["hold_error"] for r in main]
    note(
        f"error of the initial value: {min(hold):.2g} to {max(hold):.2g}, median {np.median(hold):.2g}"
    )
    huge = sum(value(k["error"]) > 1e6 for k in cases)
    note(f"main, failures with an error above 1e6: {huge}")
    near = [k for k in cases if 0.8 < k["distance"] < 1.25]
    counts = failures(near, lambda k: k["growth"] > 10, lambda k: k["error"])
    note(f"main, near the limit: {counts} of {len(near)}")
    mesh = [
        value(r[f"step{h}_error"]) > 1
        for r in main
        if r["family"] == "mesh"
        for h in (1, 2, 3)
    ]
    note(f"mesh failures {sum(mesh)} of {len(mesh)}")
    for model in ("rate", "dissipative", "implicit"):
        errors = [value(r[f"{model}_error"]) for r in main]
        note(
            f"{model}: failures {sum(e > 1 for e in errors)} of {len(errors)}, "
            f"worst {max(errors):.3g}"
        )
    last = [
        r
        for r in main
        if r["system"] == "swing" and r["nodes"] == 4096 and r["family"] != "mesh"
    ]
    for noise in (0.0, 0.01):
        some = [r for r in last if r["noise"] == noise]
        better = sum(r["dissipative_error"] < r["rate_error"] for r in some)
        note(
            f"swing, 4096 nodes, noise {noise}: dissipative better in {better} of {len(some)}"
        )
    for model in ("rate", "dissipative"):
        some = [
            r[f"{model}_error"]
            for r in last
            if r["noise"] == 0.01 and r["family"] == "hubs-2.1"
        ]
        note(f"swing, 4096 nodes, {model}: {min(some):.2g} to {max(some):.2g}")
    forms = Counter(
        (r["system"], r["dissipative_form"]) for r in main if r["nodes"] == 64
    )
    note(f"selected dissipative forms: {dict(sorted(forms.items()))}")
    pairs = np.array(
        [
            (2 * np.log10(k["growth"]), np.log10(k["error"]))
            for k in cases
            if k["error"] and 1 < k["error"]
        ]
    )
    note(f"failed finite {len(pairs)}, correlation {np.corrcoef(pairs.T)[0, 1]:.4f}")

    beyond = lambda r: r["largest_eigenvalue"] > value(r["critical_eigenvalue"])  # noqa: E731
    lost = [value(r["error"]) > 1 for r in critical]
    for name, score in (
        (
            "training",
            [r["largest_eigenvalue"] / r["training_eigenvalue"] for r in critical],
        ),
        ("unscaled", [r["largest_eigenvalue"] for r in critical]),
        (
            "critical",
            [
                r["largest_eigenvalue"] / value(r["critical_eigenvalue"])
                for r in critical
            ],
        ),
    ):
        note(
            f"critical, best threshold in hindsight on the largest eigenvalue, relative to: {name}: "
            f"{best_cut(score, lost)[1]} errors"
        )
    note(
        f"critical rule: {failures(critical, beyond, lambda r: r['error'])} of {len(critical)}"
    )
    inside = [
        r
        for r in critical
        if value(r["critical_eigenvalue"]) < r["training_eigenvalue"]
    ]
    kinds = Counter(
        (r["system"], r["model"], r["scale"]) for r in inside if r["nodes"] == 64
    )
    note(f"critical eigenvalue within the training range, fits: {dict(kinds)}")
    note(
        f"  their forecasts: {failures(inside, beyond, lambda r: r['error'])} of {len(inside)}"
    )
    rest = [
        r
        for r in critical
        if value(r["critical_eigenvalue"]) >= r["training_eigenvalue"]
    ]
    note(
        f"  all other forecasts: {failures(rest, beyond, lambda r: r['error'])} of {len(rest)}"
    )
    near = [
        r
        for r in critical
        if 0.8 < r["largest_eigenvalue"] / value(r["critical_eigenvalue"]) < 1.25
    ]
    note(
        f"critical, near the limit: {failures(near, beyond, lambda r: r['error'])} of {len(near)}"
    )
    huge = sum(value(r["error"]) > 1e6 for r in critical)
    note(f"critical, failures with an error above 1e6: {huge}")
    fits = [r for r in critical if r["nodes"] == 64]
    marginal = sum(1 < r["growth_at_zero"] < 1.05 for r in fits)
    above = sum(r["growth_at_zero"] > 1 for r in fits)
    note(
        f"fits with a growth above 1 at zero: {above} of {len(fits)}, below 1.05: {marginal}"
    )
    for system in c.SYSTEMS:
        for h in (1, 2, 3):
            medians = [
                np.median(
                    [
                        value(r["critical_eigenvalue"])
                        for r in fits
                        if (r["system"], r["model"], r["scale"])
                        == (system, f"step{h}", scale)
                    ]
                )
                for scale in (0.5, 1.0, 2.0)
            ]
            note(
                f"critical eigenvalue {system} step{h}: "
                + ", ".join(f"{m:.0f}" for m in medians)
            )
    note(
        f"largest training eigenvalue, median {np.median([r['training_eigenvalue'] for r in fits]):.0f}"
    )
    groups: dict = {}
    for r in critical:
        key = (r["family"], r["system"], r["scale"], r["seed"], r["model"])
        groups.setdefault(key, []).append(r)
    for family in ("hubs-2.1", "hubs-3.0"):
        ratios, silent = [], 0
        for key, group in groups.items():
            guess = value(group[0]["critical_eigenvalue"]) ** 2 / c.MEAN_DEGREE
            if key[0] != family or not 64 < guess < 5793:
                continue
            sizes = [r["nodes"] for r in group if value(r["error"]) > 1]
            if sizes:
                ratios.append(min(sizes) / guess)
            else:
                silent += 1
        good = sum(0.5 < q < 2 for q in ratios)
        note(
            f"critical size {family}: median observed/estimated {np.median(ratios):.2f}, "
            f"within a factor of two {good} of {len(ratios) + silent}, never failed {silent}"
        )

    for setting in ("isolated", "embedded", "hidden hub"):
        rows = [r for r in networks if r["setting"] == setting]
        hubs = [r for r in rows if not r["network"].startswith("IEEE")]
        note(f"{setting}: {len(rows)} fits, {len(hubs)} on networks with hubs")
        checked = [
            (value(r[k]) > 1, value(r[f"{k[:-6]}_growth"]) > c.GROWTH_LIMIT)
            for r in rows
            for k in r
            if k.endswith("_error")
            and not any(name in k for name in ("invariant", "local", "exact"))
        ]
        alarms = Counter(
            (k[:-6], r["system"])
            for r in hubs
            for k in r
            if k.startswith("local")
            and k.endswith("_error")
            and value(r[k]) <= 1
            and value(r[f"{k[:-6]}_growth"]) > c.GROWTH_LIMIT
        )
        unseen = [
            (k[:-6], r["system"], float(f"{value(r[k]):.2g}"))
            for r in hubs
            for k in r
            if k.startswith("local")
            and k.endswith("_error")
            and value(r[k]) > 1
            and value(r[f"{k[:-6]}_growth"]) <= c.GROWTH_LIMIT
        ]
        note(
            f"  local fits, false alarms {dict(alarms)}, failures not flagged {unseen}"
        )
        note(
            f"  check right for {sum(a == b for a, b in checked)} of {len(checked)} standard fits"
        )
        chosen = [value(r[f"{r['chosen_step']}_error"]) for r in hubs]
        grid = [value(r[f"{r['chosen_step']}_error"]) for r in rows if r not in hubs]
        note(
            f"  chosen step fails in {sum(e > 1 for e in chosen)} of {len(chosen)} with hubs "
            f"and {sum(e > 1 for e in grid)} of {len(grid)} on the power grid"
        )
        for key in dict.fromkeys(k for r in hubs for k in r if k.endswith("_error")):
            model = key[:-6]
            for label, group in (
                ("all", hubs),
                ("swing", [r for r in hubs if r["system"] == "swing"]),
                ("others", [r for r in hubs if r["system"] != "swing"]),
            ):
                group = [r for r in group if key in r]
                if not group or (label != "swing" and "invariant" in model):
                    continue
                errors = [value(r[key]) for r in group]
                missed = sum(
                    value(r[key]) > 1 and value(r[f"{model}_growth"]) <= c.GROWTH_LIMIT
                    for r in group
                )
                note(
                    f"  {model}, {label}: failures {sum(e > 1 for e in errors)} of "
                    f"{len(errors)} ({missed} not flagged), median {np.median(errors):.2g}, "
                    f"worst {max(errors):.3g}"
                )
        swing = [r for r in hubs if r["system"] == "swing" and "local_rate_hub" in r]
        worse = Counter(
            r["network"] for r in swing if r["local_dissipative_hub"] > r["exact_hub"]
        )
        note(
            f"  swing, dissipative model less accurate at the hub than the linearization: "
            f"{sum(worse.values())} of {len(swing)}, {dict(worse)}"
        )
        for system in dict.fromkeys(r["system"] for r in hubs):
            pairs = [
                (value(r["local_implicit_error"]), r["local_dissipative_error"])
                for r in hubs
                if r["system"] == system and "local_implicit_error" in r
            ]
            if pairs:
                first, second = np.median(pairs, axis=0)
                note(
                    f"  local fits, {system}: implicit step {first:.2g}, dissipative rate "
                    f"{second:.2g}, implicit more accurate in {sum(a < b for a, b in pairs)} "
                    f"of {len(pairs)}"
                )
        for name in dict.fromkeys(r["network"] for r in rows):
            group = [r for r in rows if r["network"] == name]
            nodes = [r["complete_nodes"] for r in group]
            share = [
                r["complete_at_hub"] / r["complete_nodes"]
                for r in group
                if r["complete_nodes"]
            ]
            distinct = np.median([r["distinct_nodes"] for r in group])
            hubs_in = [r["pieces_with_hub"] for r in group]
            text = f"  {name}: distinct nodes {distinct:.0f} of {group[0]['nodes']} "
            text += f"({distinct / group[0]['nodes']:.0%}), pieces with the hub {min(hubs_in)}-"
            text += (
                f"{max(hubs_in)}, distinct complete nodes {min(nodes)}-{max(nodes)} "
            )
            text += f"(median {np.median(nodes):.0f}), "
            if share:
                text += f"at the hub {np.median(share):.0%}, "
            note(text + f"fits without any {sum(n == 0 for n in nodes)}")
    for name in dict.fromkeys(r["network"] for r in networks):
        group = [
            r for r in networks if (r["network"], r["setting"]) == (name, "isolated")
        ]
        size, mean = group[0]["nodes"], 2 * group[0]["links"] / group[0]["nodes"]
        guess = [value(r[f"{r['chosen_step']}_critical"]) ** 2 / mean for r in group]
        note(
            f"network {name}: n {size}, links {group[0]['links']}, hub "
            f"{group[0]['largest_degree']}, eigenvalue {group[0]['largest_eigenvalue']:.0f}, "
            f"trained to {np.median([r['training_eigenvalue'] for r in group]):.0f}, "
            f"structural cutoff {np.sqrt(mean * size):.0f}, estimated critical size above "
            f"the size in {sum(g > size for g in guess)} of {len(group)}"
        )


def report_horizon(rows: list[dict]) -> None:
    """Print the numbers quoted for forecasts of 100 steps."""
    limit = c.AMPLIFICATION_LIMIT ** (1 / 100)
    for label, group in (
        ("radiation", [r for r in rows if r["system"] == "radiation"]),
        ("other systems", [r for r in rows if r["system"] != "radiation"]),
    ):
        cases = [(r, m) for r in group for m in ("step1", "step2", "step3")]
        counts = failures(
            cases,
            lambda k: value(k[0][f"{k[1]}_growth"]) > limit,
            lambda k: k[0][f"{k[1]}_error"],
        )
        note(f"100 steps, {label}, step models: {counts} of {len(cases)}")
        for model in ("rate", "dissipative", "implicit"):
            errors = [value(r[f"{model}_error"]) for r in group]
            note(
                f"100 steps, {label}, {model}: failures {sum(e > 1 for e in errors)} of "
                f"{len(errors)}, median {np.median(errors):.2g}, worst {max(errors):.3g}"
            )
    swing = [r for r in rows if r["system"] == "swing"]
    fits = [r for r in swing if r["nodes"] == 64]
    for model in ("rate", "invariant", "dissipative"):
        errors = [value(r[f"{model}_error"]) for r in swing]
        medians = [
            median([r[f"{model}_error"] for r in swing if r["nodes"] == n])
            for n in (64, 256, 1024)
        ]
        zero = [r[f"{model}_growth_at_zero"] > 1.01 for r in fits]
        beyond = [value(r[f"{model}_growth_beyond"]) > 1.01 for r in fits]
        note(
            f"100 steps, swing, {model}: failures {sum(e > 1 for e in errors)} of {len(errors)}, "
            f"medians "
            + ", ".join(f"{m:.2g}" for m in medians)
            + f", worst {max(errors):.3g}; "
            f"fits with growth above 1.01 at zero {sum(zero)}, beyond training {sum(beyond)}, "
            f"both {sum(a and b for a, b in zip(zero, beyond, strict=True))} of {len(fits)}"
        )


def report_noise(rows: list[dict]) -> None:
    """Print the numbers quoted for higher noise."""
    for noise in (0.05, 0.1):
        group = [r for r in rows if r["noise"] == noise]
        cases = [(r, m) for r in group for m in ("step1", "step2", "step3")]
        counts = failures(
            cases,
            lambda k: value(k[0][f"{k[1]}_growth"]) > c.GROWTH_LIMIT,
            lambda k: k[0][f"{k[1]}_error"],
        )
        note(f"noise {noise}, step models: {counts} of {len(cases)}")
        for model in ("rate", "dissipative", "implicit"):
            counts = failures(
                group,
                lambda r: value(r[f"{model}_growth"]) > c.GROWTH_LIMIT,  # noqa: B023
                lambda r: r[f"{model}_error"],  # noqa: B023
            )
            note(f"noise {noise}, {model}: {counts} of {len(group)}")
        for system in c.SYSTEMS:
            some = [r for r in group if r["system"] == system and r["nodes"] == 4096]
            note(
                f"noise {noise} {system} at 4096: "
                + ", ".join(
                    f"{m} {median([r[f'{m}_error'] for r in some]):.2g}"
                    for m in ("rate", "dissipative")
                )
            )


def report_neural(rows: list[dict]) -> None:
    """Print the numbers quoted for the neural simulators."""
    summed = [r for r in rows if r["jacobian_radius"] is not None]
    start = {
        (r["system"], r["family"], r["model"], r["seed"]): r["error"]
        for r in rows
        if r["nodes"] == 64
    }
    for name, systems in (
        ("bounded states", ("kuramoto", "radiation")),
        ("transport", ("transport",)),
    ):
        group = [r for r in summed if r["system"] in systems]
        for label, failed in (
            ("error above 1", lambda r: value(r["error"]) > 1),
            (
                "tenfold",
                lambda r: (
                    value(r["error"])
                    > 10 * start[r["system"], r["family"], r["model"], r["seed"]]
                ),
            ),
        ):
            table = Counter(
                (r["jacobian_radius"] > c.GROWTH_LIMIT, failed(r)) for r in group
            )
            note(f"neural {name}, {label}: (predicted, failed) {dict(table)}")
    for system in ("kuramoto", "radiation", "transport"):
        degrees = [r["critical_degree"] for r in summed if r["system"] == system]
        note(
            f"neural critical degree {system}: {min(degrees):.0f} to {max(degrees):.0f}"
        )
        for model in dict.fromkeys(r["model"] for r in rows):
            errors = [
                median(
                    [
                        r["error"]
                        for r in rows
                        if (r["system"], r["family"], r["model"], r["nodes"])
                        == (system, "hubs-2.1", model, n)
                    ]
                )
                for n in (64, 256, 1024, 4096)
            ]
            note(f"neural {system} {model}: " + ", ".join(f"{e:.2g}" for e in errors))
    for model in ("step", "rate"):
        group = [
            r
            for r in rows
            if (r["system"], r["family"], r["model"])
            == ("transport", "hubs-2.1", model)
            and r["nodes"] >= 256
        ]
        for name in ("outside_nodes", "outside_error"):
            medians = [
                np.median([r[name] for r in group if r["nodes"] == n])
                for n in (256, 1024, 4096)
            ]
            single = [r[name] for r in group]
            note(
                f"neural, transport {model} {name}: medians {min(medians):.3f} to "
                f"{max(medians):.3f}, single forecasts {min(single):.3f} to {max(single):.3f}"
            )


def report_fine(rows: list[dict]) -> None:
    """Print the numbers quoted for the finer range of network sizes."""
    start = {
        (r["system"], r["model"], r["seed"]): r["error"]
        for r in rows
        if r["nodes"] == 64
    }
    steps = [r for r in rows if r["model"] == "step" and r["system"] != "transport"]
    worse = [r["error"] > 10 * start[r["system"], "step", r["seed"]] for r in steps]
    flags = [r["jacobian_radius"] > c.GROWTH_LIMIT for r in steps]
    table = Counter(zip(flags, worse, strict=True))
    note(
        f"fine, (flagged, ten times worse than at 64 nodes): {dict(table)} of {len(steps)}"
    )
    note(
        f"fine, flagged with an error above 1: "
        f"{sum(f and r['error'] > 1 for f, r in zip(flags, steps, strict=True))}"
    )
    ratio = [r["largest_degree"] / r["training_degree"] for r in steps]
    for factor in (3, 5, 10, 30, 100):
        some = [
            r["error"] > factor * start[r["system"], "step", r["seed"]] for r in steps
        ]
        wrong = sum(a != b for a, b in zip(flags, some, strict=True))
        note(
            f"fine, degraded by a factor of {factor}: {wrong} errors of the check, "
            f"{best_cut(ratio, some)[1]} of the best threshold on the degree ratio"
        )
    carried = [r for r in rows if (r["system"], r["model"]) == ("transport", "step")]
    lost = [r["error"] > 10 * start["transport", "step", r["seed"]] for r in carried]
    seen = [r["jacobian_radius"] > c.GROWTH_LIMIT for r in carried]
    table = Counter(zip(seen, lost, strict=True))
    onset = [
        min(
            r["largest_degree"]
            for r, bad in zip(carried, lost, strict=True)
            if bad and r["seed"] == seed
        )
        for seed in range(5)
    ]
    degrees = [r["critical_degree"] for r in carried]
    note(
        f"fine, transport step (flagged, degraded): {dict(table)} of {len(carried)}, onset at "
        f"degree {min(onset)}-{max(onset)}, critical {min(degrees):.0f}-{max(degrees):.0f}"
    )
    note(
        f"fine, best threshold on the degree ratio in hindsight: {best_cut(ratio, worse)[1]}"
    )
    apart = 0
    for system in ("kuramoto", "radiation"):
        some = [
            (r["largest_degree"], bad)
            for r, bad in zip(steps, worse, strict=True)
            if r["system"] == system
        ]
        apart += best_cut(*map(list, zip(*some, strict=True)))[1]
    note(f"fine, best separate thresholds on the degree in hindsight: {apart}")
    for model in ("step", "rate"):
        group = [
            r
            for r in rows
            if (r["system"], r["model"]) == ("transport", model) and r["nodes"] >= 256
        ]
        share = [r["outside_error"] for r in group]
        note(
            f"fine, transport {model}, outside_error of single forecasts: {min(share):.2f} to {max(share):.2f}"
        )
        for name in ("outside_nodes", "outside_error"):
            medians = [
                np.median([r[name] for r in group if r["nodes"] == n])
                for n in sorted({r["nodes"] for r in group})
            ]
            note(
                f"fine, transport {model} {name}: {min(medians):.3f} to {max(medians):.3f}"
            )


def report_sweep(rows: list[dict], main: list[dict]) -> None:
    """Print critical degrees and errors for stronger noise and longer unrolling."""
    both = [r for r in main if r["family"] == "hubs-2.1"] + rows
    for system in ("kuramoto", "radiation"):
        for model in (
            "step",
            "step_noise",
            "noise 0.1",
            "noise 0.3",
            "step_unrolled",
            "unroll 10",
            "unroll 20",
        ):
            group = [r for r in both if (r["system"], r["model"]) == (system, model)]
            degree = np.median(
                [r["critical_degree"] for r in group if r["nodes"] == 64]
            )
            errors = [
                median([r["error"] for r in group if r["nodes"] == n])
                for n in (64, 256, 1024, 4096)
            ]
            note(
                f"sweep {system} {model}: critical degree {degree:.0f}, errors "
                + ", ".join(f"{e:.2g}" for e in errors)
            )


def report_baselines(rows: list[dict]) -> None:
    """Print the numbers quoted for the further baselines and longer forecasts."""
    for setting, further in (
        (s, k) for k in (False, True) for s in ("embedded", "hidden hub")
    ):
        group = [
            r for r in rows if (r["setting"], r["seed"] >= 5) == (setting, further)
        ]
        setting += ", further seeds" if further else ""
        keys = [k for r in group for k in r if k.endswith(SUFFIXES)]
        for key in dict.fromkeys(keys):
            for name, some in [
                *((s, [r for r in group if r["system"] == s]) for s in LABELS),
                ("all", group),
                ("all except radiation", [r for r in group if r["system"][0] != "r"]),
            ]:
                errors = [value(r[key]) for r in some if key in r]
                if errors:
                    lost = sum(e > 1 for e in errors)
                    note(
                        f"baselines, {setting}, {key}, {name}: median {np.median(errors):.2g}, "
                        f"largest {max(errors):.2g}, above 1 in {lost} of {len(errors)}"
                    )
        for name in (
            *("share_beyond", "share_hubs", "share_hub", "nodes_beyond", "nodes_hubs"),
            *("recorded", "unrecorded", "matched_ratio", "partial_start"),
            *("without_coupling", "neighbors_at_zero"),
        ):
            for system in dict.fromkeys(r["system"] for r in group):
                values = [r[name] for r in group if r["system"] == system]
                note(
                    f"dissipative, {setting}, {system}, {name}: median "
                    f"{np.median(values):.2g}, {min(values):.2g} to {max(values):.2g}"
                )
    further = [r for r in rows if r["seed"] >= 5]
    for setting in ("embedded", "hidden hub"):
        group = [r for r in further if r["setting"] == setting]
        above = sum(r["local_dissipative_error"] > 0.17 for r in group)
        lower = sum(
            r["local_dissipative_error"] < value(r["local_rate_error"]) for r in group
        )
        for model in ("local_rate", "local_implicit", "local_dissipative"):
            lost = Counter(
                r["network"] for r in group if value(r[f"{model}_error"]) > 1
            )
            note(f"further seeds, {setting}, failures of {model}: {dict(lost)}")
        for model in (
            "rate",
            "invariant",
            "kinematic",
            "implicit",
            "signed",
            "dissipative",
        ):
            pairs = [
                (
                    value(r[f"local_{model}_growth"]) > c.GROWTH_LIMIT,
                    value(r[f"local_{model}_error"]) > 1,
                )
                for r in group
            ]
            table = Counter(pairs)
            note(
                f"further seeds, {setting}, check for {model}: {table[True, True]} failures "
                f"flagged, {table[False, True]} missed, {table[True, False]} false alarms"
            )
        for name in dict.fromkeys(r["network"] for r in group):
            errors = [
                r["local_dissipative_error"] for r in group if r["network"] == name
            ]
            note(f"further seeds, {setting}, {name}: median {np.median(errors):.2g}")
        coupling = [-r["rates"][6] for r in group]
        note(
            f"further seeds, {setting}: dissipative error above 0.17 in {above}, lower than for "
            f"the rate model in {lower} of {len(group)}; fitted coupling median "
            f"{np.median(coupling):.2f}, {min(coupling):.2f} to {max(coupling):.2f}"
        )
        for r in group:
            if r["local_dissipative_error"] > 1:
                note(
                    f"  failed: {r['network']}, seed {r['seed']}, {r['complete_nodes']} distinct "
                    f"complete nodes with at most {r['fitted_degree']} links, coupling "
                    f"{-r['rates'][6]:.2f}, linearization {r['exact_error']:.2g}"
                )
    entries = [
        round(r["rates"][7], 4)
        for r in rows
        if (r["system"], r["setting"], r["network"][:5])
        == ("circuit", "embedded", "sympy")
    ]
    note(f"circuit, sympy: fitted coupling of the current, five seeds: {entries}")
    for model in (
        "local_clamped_degree",
        "local_implicit",
        "local_rate",
        "local_dissipative",
    ):
        errors = [
            value(r[f"{model}_hub"])
            for r in rows
            if r["setting"] == "embedded" and r["seed"] < 5
        ]
        note(
            f"hub, all systems, {model}: above 1 in {sum(e > 1 for e in errors)} of {len(errors)}"
        )
    swing = [
        r["local_dissipative_error"]
        for r in rows
        if (r["system"], r["setting"]) == ("swing", "embedded")
    ]
    note(
        f"swing, all seeds: dissipative error above 0.1 in {sum(e > 0.1 for e in swing)} of {len(swing)}"
    )
    lost = [r for r in rows if value(r["local_implicit_error"]) > 1]
    free = [r for r in lost if not r["implicit_poles"]]
    note(
        f"implicit step, both settings and all seeds: {len(lost)} failures, {len(free)} of them "
        f"without a pole at a positive eigenvalue"
    )
    for r in lost:
        if r["system"] != "swing":
            poles = ", ".join(f"{p:.0f}" for p in r["implicit_poles"])
            note(f"  {r['system']}, {r['network']}, {r['setting']}: poles at {poles}")
    for further in (False, True):
        for setting in ("embedded", "hidden hub"):
            nodes = [
                r["complete_nodes"]
                for r in rows
                if (r["setting"], r["seed"] >= 5) == (setting, further)
            ]
            note(
                f"distinct complete nodes, {setting}, {'further' if further else 'first'} "
                f"seeds: {min(nodes)}-{max(nodes)}"
            )
    for setting in ("embedded", "hidden hub"):
        group = [r for r in rows if (r["system"], r["setting"]) == ("swing", setting)]
        for model in (
            *(
                "local_dissipative",
                "local_signed",
                "local_sparse_0.02",
                "local_sparse_0.05",
            ),
            *("local_rate", "exact", "calm_dissipative", "calm_rate"),
        ):
            for name in ("error", "long", "push_angle", "push_frequency"):
                errors = [value(r[f"{model}_{name}"]) for r in group]
                note(
                    f"swing, all seeds, {setting}, {model}, {name}: median "
                    f"{np.median(errors):.2g}, {min(errors):.2g} to {max(errors):.2g}, above 1 in "
                    f"{sum(e > 1 for e in errors)} of {len(errors)}"
                )
        for name in ("rates", "calm_rates"):
            coupling = [-r[name][6] for r in group]
            note(
                f"swing, all seeds, {setting}, {name}: coupling {np.median(coupling):.2f}, "
                f"{min(coupling):.2f} to {max(coupling):.2f}"
            )
    signs = [r["coupled_flow_form"] for r in rows if "coupled_flow_form" in r]
    note(f"refitted circuit models with the flow form: {sum(signs)} of {len(signs)}")


def report_reference(record: dict, baselines: list[dict]) -> None:
    """Print the accuracy of the reference and the properties of the data."""
    fits = {(r["network"], r["setting"], r["seed"], r["system"]): r for r in baselines}
    for setting in ("embedded", "hidden hub"):
        group = [r for r in record["slopes"] if r["setting"] == setting]
        pairs = [(r, fits[r["network"], setting, r["seed"], "swing"]) for r in group]
        slopes = [r["slope"] for r, _ in pairs]
        coupling = [-fit["rates"][6] for _, fit in pairs]
        note(
            f"slope of the sine, {setting}: median {np.median(slopes):.2f}, correlation with "
            f"the fitted coupling {np.corrcoef(slopes, coupling)[0, 1]:.2f}"
        )
        for r, fit in pairs:
            if fit["local_dissipative_error"] > 1:
                note(
                    f"  failed: {r['network']}, seed {r['seed']}: slope {r['slope']:.2f}, "
                    f"largest difference {r['largest_difference']:.1f}, coupling "
                    f"{-fit['rates'][6]:.2f}, error {fit['local_dissipative_error']:.3f}"
                )
    for system in dict.fromkeys(r["system"] for r in record["reference"]):
        group = [r for r in record["reference"] if r["system"] == system]
        worst = [max(r[key] for r in group) for key in ("error", "hub")]
        note(
            f"reference, {system}: largest error {worst[0]:.2g}, at the hub {worst[1]:.2g}"
        )
    for r in record["graphs"]:
        note(
            f"random graphs, {r['family']}, {r['nodes']} nodes: mean degree "
            f"{r['mean_degree']:.1f}, connected {r['connected']} of {r['graphs']}"
        )


def report_variants(rows: list[dict]) -> None:
    """Print the numbers quoted for the remedies."""
    for system, family in dict.fromkeys((r["system"], r["family"]) for r in rows):
        for model in dict.fromkeys(r["model"] for r in rows):
            group = [
                r
                for r in rows
                if (r["system"], r["family"], r["model"]) == (system, family, model)
            ]
            cells = []
            for nodes in (64, 256, 1024, 4096):
                some = [r for r in group if r["nodes"] == nodes]
                if some[0]["error"] is None and nodes == 4096 and "growth" in some[0]:
                    flagged = sum(r["growth"] > c.GROWTH_LIMIT for r in some)
                    cells.append(f"flagged {flagged}/{len(some)}")
                else:
                    cells.append(f"{median([r['error'] for r in some]):.2g}")
            note(f"variants {system} {family} {model}: " + ", ".join(cells))


def main() -> None:
    """Draw everything that has a record."""
    main_rows, critical, networks = (
        load(f"results{name}.json") for name in ("", "_critical", "_topology")
    )
    with np.load(STUDY / "illustration.npz") as record:
        data = dict(record)
    for line in draw.draw_failure(data) + draw.draw_pieces(data, networks):
        note(line)
    draw.draw_mechanism(data, networks)
    draw.draw_sizes(main_rows)
    write_table(main_rows)
    baselines = load("results_baselines.json")
    write_local_table(networks, baselines)
    write_hub_table(main_rows, networks)
    draw.draw_collapse(critical)
    draw.draw_networks(data, networks)
    report(main_rows, critical, networks)
    report_baselines(baselines)
    report_reference(load("results_reference.json"), baselines)
    report_variants(load("results_variants.json"))
    report_noise(load("results_noise.json"))
    report_horizon(load("results_horizon.json"))
    write_sensitivity_table(load("results_sensitivity.json"))
    report_origin(load("results_origin.json"))
    if (STUDY / "results_neural.json").exists():
        for line in draw.draw_neural(
            data, load("results_neural.json"), load("results_fine.json")
        ):
            note(line)
        report_neural(load("results_neural.json"))
        report_sweep(load("results_sweep.json"), load("results_neural.json"))
        report_fine(load("results_fine.json"))
        for r_system, r_model in (
            (s, k)
            for s in ("kuramoto", "radiation")
            for k in ("update, tanh", "update, relu")
        ):
            group = [
                r
                for r in load("results_update.json")
                if (r["system"], r["model"]) == (r_system, r_model)
            ]
            text = ", ".join(
                f"{median([r['error'] for r in group if r['nodes'] == n]):.2g}"
                for n in (64, 256, 1024, 4096)
            )
            last = [value(r["error"]) for r in group if r["nodes"] == 4096]
            note(
                f"{r_model}, {r_system}: {text}; at 4096 nodes {min(last):.2g} to {max(last):.2g}"
            )
    (HERE / "numbers.txt").write_text("\n".join(notes) + "\n")


if __name__ == "__main__":
    main()
