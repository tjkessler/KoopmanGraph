"""Draw the figures, write the tables, and print every number quoted in the paper.

Run ``python papers/anonymous_crowds/make_figures.py`` after the experiments in
``benchmarks/anonymous_crowds``. It writes ``figures``, ``table_*.tex``, and ``numbers.txt``.
The figures themselves are in ``drawings.py``.
"""

from __future__ import annotations

import numpy as np
from drawings import HERE, STUDY, draw_all, load, pick, spread

notes: list[str] = []


def note(text: str) -> None:
    """Record a number for the paper."""
    notes.append(text)
    print(text)


def note_examples() -> None:
    """The crowd of the first figure, and the corridor."""
    data = np.load(STUDY / "illustration.npz")
    for n in ("true", "two", "three"):
        note(
            f"illustration, {n}: pace {float(data[f'pace_{n}']):.3f}, mean time to the exit {float(data[f'time_{n}']):.0f}"
        )
    for k, pace in enumerate(data["line_paces"]):
        note(
            f"corridor, pace x{pace:.3g}: second count missed by {float(data[f'line_miss_{k}']):.1e}, share misplaced in the third {float(data[f'line_off_{k}']):.2e}"
        )
    note(
        f"corridor, diffusivity from the lines without change: {0.25 * float(data['nodal_pace']) / 0.25:.4f} (true 0.25)"
    )
    paces, cost, known = (
        data[f"law_{k}"] for k in ("paces", "mismatch", "information")
    )
    for people in (1000, 10_000, 100_000, 1_000_000):
        note(
            f"first law, waves 0.3, lag 1, motion between cells, {people} people: {paces[(people * cost + known).argmax()]:.2f}"
        )
    lags, critical = data["law_lags"], data["law_critical"]
    for name in ("noticed", "noticed_slow"):
        seen = data[f"law_{name}"]
        note(
            f"waves 0.1, first count {name} at 2 sd from {seen[0]:.0f} people; critical size is smaller from lag {np.interp(0, np.log(seen / critical), lags):.1f}"
        )
    maps = data["errors_maps"]
    for k, name in enumerate(("second", "third", "difference", "sum")):
        note(f"forecast errors, {name}: largest {np.nanmax(np.abs(maps[k])):.1f} sd")


def note_laws() -> None:
    """The library against the size of the crowd, and both laws in all settings."""
    rows, laws, all_laws = load("trap"), load("trap_law"), load("laws")
    sizes = sorted({r["people"] for r in rows})
    for strength in (0.0, 0.3):
        limit = next(one["limit"] for one in laws if one["strength"] == strength)
        for n in sizes:
            some = pick(rows, strength=strength, people=n)
            m, e, misfit = (spread(some, k)[0] for k in ("pace", "error", "misfit"))
            note(
                f"library, waves {strength}, {n} people: median {m:.3f}, reported error {e:.3f}, predicted {limit[str(n)]:.3f}, misfit {misfit:.2f}"
            )
            off = np.array([(r["pace"] - 1) / r["error"] for r in some])
            note(
                f"library, waves {strength}, {n} people: true pace within two reported errors for {np.sum(np.abs(off) < 2)} of {len(off)}, median distance {np.median(np.abs(off)):.1f} errors"
            )
    critical = {
        (r["pattern"], r["strength"], r["lag"]): r["critical"] for r in load("sizes")
    }
    for law in (1, 2):
        dense = [
            r
            for r in all_laws
            if r["law"] == law and r["emptiest"] >= 10 and 0.0801 < r["limit"] < 31.9
        ]
        limit = np.array([r["limit"] for r in dense])
        found = np.array([np.median(r["fits"]) for r in dense])
        off = np.abs(found / limit - 1)
        note(
            f"law {law}: {len(dense)} settings, off by a median of {np.median(off):.1%}, at most {off.max():.1%}; paces from {limit.min():.2f} to {limit.max():.2f}"
        )
        for least in (10, 100):
            bias = (np.abs(limit - 1) > 0.1) & (
                np.array([r["emptiest"] for r in dense]) >= least
            )
            miss = np.abs(found - limit)[bias] / np.abs(limit - 1)[bias]
            note(
                f"law {law}: bias above 10% and {least} people in the emptiest cell ({bias.sum()} settings): bias missed by a median of {np.median(miss):.1%}, at most {miss.max():.1%}"
            )
        if law == 1:
            ratio = np.array(
                [
                    r["people"] / critical[r["pattern"], r["strength"], r["lag"]]
                    for r in dense
                ]
            )
            for low, high in ((0, 0.5), (0.5, 2), (5, 20), (50, 200)):
                some = (ratio >= low) & (ratio < high)
                note(
                    f"law 1, {low} to {high} critical sizes: {some.sum()} settings, medians {found[some].min():.2f} to {found[some].max():.2f}"
                )


def note_growth() -> None:
    """All estimators against the size of the crowd, and the scatter in and out of balance."""
    rows, fine = load("growth"), load("attraction")
    sizes = sorted({r["people"] for r in rows})
    settings = ((1.5, 1.0), (3.0, 6.0))
    for strength, lag in settings:
        for name in ("two", "two_estimated", "two_change", "three_flat", "joint"):
            for n in sizes:
                if n in (10_000, 100_000, 300_000, 3_000_000, 30_000_000):
                    some = pick(rows, strength=strength, lag=lag, people=n)
                    scatter = np.std([r[name] for r in some], ddof=1)
                    note(
                        f"growth, center {strength}, lag {lag}, {n} people, {name}: median {spread(some, name)[0]:.3f}, scatter {scatter:.3f}"
                    )
        for n in sorted({r["people"] for r in fine}):
            for name in (
                "two_attraction",
                "two_attraction_fine",
                "three_attraction",
                "three_attraction_fine",
            ):
                m, *_ = spread(
                    pick(fine, strength=strength, lag=lag, extra=0.1, people=n), name
                )
                note(
                    f"free density, center {strength}, lag {lag}, extra 0.1, {n} people, {name}: median {m:.3f}"
                )
    balance = pick(load("limits"), kind="balance")
    calm = {100_000: load("sweep_small"), 3_000_000: load("sweep")}
    for strength, lag in settings:
        groups = {10_000: pick(balance, strength=strength, lag=lag, crowds=1)}
        groups |= {
            n: pick(r, strength=strength, lag=lag, extra=0.0) for n, r in calm.items()
        }
        for n, some in groups.items():
            note(
                f"balance, one crowd, center {strength}, lag {lag}, {n} people: scatter of the joint fit {np.std([r['joint'] for r in some], ddof=1):.2f} ({len(some)} fits)"
            )


def note_sweep() -> None:
    """Median pace over lag, imbalance, and unevenness."""
    rows = load("sweep")
    lags, extras, strengths = (
        sorted({r[k] for r in rows}) for k in ("lag", "extra", "strength")
    )
    for name in ("two", "three_flat", "joint"):
        uneven = [
            spread(pick(rows, lag=lag, extra=e, strength=s), name)[0]
            for lag in lags
            for e in extras[1:]
            for s in strengths
        ]
        note(
            f"sweep, {name}, 45 unbalanced settings: medians from {min(uneven):.3f} to {max(uneven):.3f}"
        )
        balanced = [r[name] for r in rows if r["extra"] == 0]
        note(
            f"sweep, {name}, balanced: scatter of single fits {np.std(balanced, ddof=1):.3f}, median {np.median(balanced):.3f}"
        )


def note_zones() -> None:
    """Where the extra people are decides whether an assumed density matters."""
    laws, fits = load("zones_law"), load("zones")
    for law in laws:
        note(
            f"zones, center {law['strength']}, lag {law['lag']}: 10% extra people spread left "
            f"of the wall: predicted {law['left']:.2f}"
        )
    for law in laws:
        v = np.array(law["limit"])
        note(
            f"zones, center {law['strength']}, lag {law['lag']}: predicted {v.min():.2f} to {v.max():.2f}, median {np.median(v):.2f}, within 10% for {np.mean(abs(v - 1) < 0.1):.0%}, above 1.5 for {np.mean(v > 1.5):.1%}, above 2 for {np.mean(v > 2):.1%}, below 0.8 for {np.mean(v < 0.8):.1%}"
        )
    for name in ("three_flat", "joint"):
        v = np.array([np.median(r[name]) for r in fits])
        note(
            f"zones, fits, {name}: {len(v)} medians from {v.min():.2f} to {v.max():.2f}, within 5% for {np.mean(abs(v - 1) <= 0.05):.0%}, within 10% for {np.mean(abs(v - 1) <= 0.1):.0%}"
        )
    off = np.array([np.median(r["three_flat"]) / r["limit"] - 1 for r in fits])
    note(
        f"zones, fits, three_flat against the second law: off by a median of {np.median(abs(off)):.1%}, at most {abs(off).max():.1%}"
    )


def note_tracks() -> None:
    """Predictions from tracks, and hidden states."""
    rows, states = load("tracks"), load("states")
    extras = sorted({r["extra"] for r in rows})
    for kind in ("whole", "mixed"):
        for e in extras:
            some = pick(rows, extra=e)
            found = [r[f"{kind}_found"] for r in some]
            limit = np.median([r[f"{kind}_predicted"] for r in some])
            note(
                f"tracks, extra {e}, {kind}: predicted {limit:.3f}, found {np.median(found):.3f} (scatter {np.std(found, ddof=1):.3f}, {np.std(found, ddof=1) / np.median(found):.1%})"
            )
    for e in extras:
        pace = np.median([r["tracks"] for r in pick(rows, extra=e)])
        note(f"tracks, extra {e}: pace of the tracks {pace:.3f}")
    for r in states:
        r["key"] = (r["extra"], r["share"], r["wait"], r["people"])
    for key in dict.fromkeys(r["key"] for r in states):
        some = pick(states, key=key)
        note(
            f"states, extra {key[0]}, share driving {key[1]}, wait {key[2]}, {key[3]} people: "
            + ", ".join(
                f"{n} {np.median([r[n] for r in some]):.2f} (scatter {np.std([r[n] for r in some], ddof=1):.2f})"
                for n in ("two", "three", "four")
            )
        )


def write_sweep_table() -> None:
    """Medians of all settings for three million people."""
    rows, lines = load("sweep"), []
    lags, extras = (sorted({r[k] for r in rows}) for k in ("lag", "extra"))
    names = (
        ("two", "Two counts, flat density"),
        ("three_flat", "Three counts, flat density"),
        ("joint", "Three counts, joint fit"),
    )
    for name, title in names:
        lines.append(rf"    \multicolumn{{16}}{{l}}{{{title}}} \\")
        for e in reversed(extras):
            cells = [f"{e:.0%}".replace("%", r"\%")]
            for strength in (0.0, 1.5, 3.0):
                for lag in lags:
                    m = spread(pick(rows, lag=lag, extra=e, strength=strength), name)[0]
                    cells.append(
                        r"$\ast$" if m < 0.0801 else f"{m:.2f}" if m < 3 else f"{m:.1f}"
                    )
            lines.append("    " + " & ".join(cells) + r" \\")
        lines.append(r"    \midrule")
    (HERE / "table_sweep.tex").write_text(
        "\n".join([*lines[1:-1], r"    \bottomrule"]) + "\n"
    )  # The first title is in main.tex, as an included table cannot start with it.


def cell(rows: list[dict], name: str) -> str:
    """Median and scatter for a table."""
    values = np.array([r[name] for r in rows])
    middle, scatter = np.median(values), values.std(ddof=1)
    return (
        f"{middle:.2f} ({scatter:.2f})"
        if scatter < 10
        else f"{middle:.2f} ({scatter:.0f})"
    )


def write_tables() -> None:
    """Critical sizes, and the limits of the joint fit."""
    sizes, lines = load("sizes"), []
    for strength, label in ((0.1, r"$\pm 0.2$"), (0.3, r"$\pm 0.6$")):
        some = sorted(
            pick(sizes, pattern="waves", strength=strength), key=lambda r: r["lag"]
        )
        lines.append(
            f"    {label} & $N^*$ & "
            + " & ".join(f"{float(format(r['critical'], '.2g')):,.0f}" for r in some)
            + r" \\"
        )
        lines.append(
            "     & visible & "
            + " & ".join(
                f"{r['visible']:.1f}" if r["visible"] < 10 else f"{r['visible']:.0f}"
                for r in some
            )
            + r" \\"
        )
        for r in some:
            note(
                f"critical size, waves {strength}, lag {r['lag']}: {r['critical']:.0f}, visible at {r['visible']:.2f} sd, in the eight slowest modes at {r['visible_slow']:.2f} sd"
            )
    (HERE / "table_sizes.tex").write_text(
        "\n".join([*lines, r"    \bottomrule"]) + "\n"
    )
    rows = load("limits")
    groups = [("As assumed", dict(kind="counters", flaw="none"))]
    groups += [
        (t, dict(kind="counters", flaw=f))
        for t, f in (
            ("10\\% missed everywhere", "10% missed"),
            ("30\\% missed everywhere", "30% missed"),
            ("Half missed in one quarter", "half missed in a quarter"),
        )
    ]
    groups += [("Half the pace left of the wall", dict(kind="rule"))]
    lines = []
    for title, want in groups:
        for k, n in enumerate((10_000, 100_000, 3_000_000)):
            some = pick(rows, people=n, **want)
            lines.append(
                f"    {title if k == 0 else ''} & {n:,} & "
                + " & ".join(
                    cell(some, m) for m in ("three_flat", "joint_no_share", "joint")
                )
                + r" \\"
            )
        lines.append(r"    \midrule")
    (HERE / "table_limits.tex").write_text(
        "\n".join([*lines[:-1], r"    \bottomrule"]) + "\n"
    )
    results = (
        "three_flat",
        "joint_no_share",
        "joint",
        "share",
        "gaussian",
        "gaussian_near",
    )
    errors = ("steady_error", "flat_error", "gaussian_error")
    for r in rows:
        r["key"] = tuple(
            v for k, v in r.items() if k not in ("seed", *results, *errors)
        )
    for key in dict.fromkeys(r["key"] for r in rows):
        some = pick(rows, key=key)
        text = [f"{m} {cell(some, m)}" for m in results if m in some[0]]
        text += [
            f"{m} {np.median([r[m] for r in some]):.3f}" for m in errors if m in some[0]
        ]
        note(f"limits {key}: " + ", ".join(text))


def write_density_table() -> None:
    """How well the joint fit recovers the steady density and the departure from balance."""
    sweep, growth, lines = load("sweep"), load("growth"), []

    def entry(rows: list[dict]) -> str:
        error = np.median([r["steady_error"] for r in rows])
        ratio = np.median([r["moved"] for r in rows]) / rows[0]["moved_true"]
        return f"{100 * error:.1f} & {ratio:.2f}"

    for lag in sorted({r["lag"] for r in sweep}):
        cells = [
            entry(pick(sweep, strength=s, lag=lag, extra=e))
            for s in (1.5, 3.0)
            for e in (0.05, 0.1, 0.3)
        ]
        lines.append(f"    {lag:g} & " + " & ".join(cells) + r" \\")
    (HERE / "table_density.tex").write_text(
        "\n".join([*lines, r"    \bottomrule"]) + "\n"
    )
    rows = [r for r in sweep if r["strength"] > 0 and r["extra"] > 0]
    for strength in (1.5, 3.0):
        some = pick(rows, strength=strength)
        groups = [
            pick(some, lag=lag, extra=e)
            for lag in sorted({r["lag"] for r in rows})
            for e in (0.05, 0.1, 0.3)
        ]
        errors = [np.median([r["steady_error"] for r in g]) for g in groups]
        ratios = [
            np.median([r["moved"] for r in g]) / g[0]["moved_true"] for g in groups
        ]
        note(
            f"density, center {strength}, 3 million: misplaced {min(errors):.3f} to {max(errors):.3f} (flat {some[0]['flat_error']:.3f}); departure over true {min(ratios):.2f} to {max(ratios):.2f}"
        )
        balanced = [
            np.median(
                [
                    r["steady_error"]
                    for r in pick(sweep, strength=strength, extra=0.0, lag=lag)
                ]
            )
            for lag in sorted({r["lag"] for r in rows})
        ]
        note(
            f"density, center {strength}, 3 million, balance: misplaced {min(balanced):.3f} to {max(balanced):.3f}"
        )
    for strength, lag in ((1.5, 1.0), (3.0, 6.0)):
        for n in sorted({r["people"] for r in growth}):
            some = pick(growth, strength=strength, lag=lag, people=n)
            note(
                f"density, center {strength}, lag {lag}, {n} people: misplaced {np.median([r['steady_error'] for r in some]):.3f} (flat {some[0]['flat_error']:.3f}); departure over true {np.median([r['moved'] for r in some]) / some[0]['moved_true']:.2f}"
            )


def note_accuracy() -> None:
    """Numbers without a figure: warnings, balance, and the usual likelihood with a free density."""
    trap = load("trap")
    flat = pick(trap, strength=0.0)
    limit = np.quantile([r["misfit"] for r in flat], 0.95)
    note(f"misfit of flat crowds: 95% quantile {limit:.2f}")
    for n in sorted({r["people"] for r in trap}):
        some = pick(trap, strength=0.3, people=n)
        note(
            f"warnings, {n} people: misfit {np.median([r['misfit'] for r in some]):.2f}, above the quantile for {np.mean([r['misfit'] > limit for r in some]):.0%}; first count off by {np.median([r['first'] for r in some]):.1f} sd, above 2 sd for {np.mean([r['first'] > 2 for r in some]):.0%}"
        )
    small = [r for r in load("sweep_small") if r["strength"] > 0 and r["extra"] > 0]
    for name in ("two", "three_flat", "joint"):
        groups: dict[tuple, list] = {}
        for r in small:
            groups.setdefault((r["strength"], r["lag"], r["extra"]), []).append(r[name])
        middle = [np.median(v) for v in groups.values()]
        scatter = [np.std(v, ddof=1) for v in groups.values()]
        note(
            f"sweep of 100,000 people, {name}, {len(middle)} uneven, unbalanced settings: medians "
            f"{min(middle):.2f} to {max(middle):.2f}, scatter {min(scatter):.2f} to "
            f"{max(scatter):.2f}, median scatter {np.median(scatter):.2f}"
        )
    errors = load("errors")
    lines = []
    for r in errors:
        r["key"] = (r["strength"], r["lag"], r["extra"], r["people"], r["seen"])
    for key in dict.fromkeys(r["key"] for r in errors):
        some = pick(errors, key=key)
        off = np.log([r["pace"] for r in some])
        error = np.array([r["error"] for r in some])
        note(
            f"errors {key}: scatter of the log pace {off.std(ddof=1):.3f}, reported "
            f"{np.median(error):.3f}, within two errors {np.mean(np.abs(off) < 2 * error):.1%}"
        )
        size = f"{key[3]:,}".replace(",", "{,}")
        cells = [
            "4-fold" if key[0] == 1.5 else "16-fold",
            f"{key[1]:g}",
            f"{key[2]:.0%}".replace("%", "\\%"),
            size,
            f"{1 - key[4]:.0%}".replace("%", "\\%"),
            f"{np.median(error):.2f}",
            f"{off.std(ddof=1):.2f}",
            f"{np.mean(np.abs(off) < 2 * error):.0%}".replace("%", "\\%"),
        ]
        lines.append("    " + " & ".join(cells) + " \\\\")
    (HERE / "table_errors.tex").write_text(
        "\n".join([*lines, "    \\bottomrule"]) + "\n"
    )
    rows, lines = pick(load("limits"), kind="gaussian"), []
    keys = dict.fromkeys(
        (r["strength"], r["lag"], r["extra"], r["people"]) for r in rows
    )
    for strength, lag, extra, people in sorted(
        keys, key=lambda k: (k[2] == 0, [1.5, 3.0, 0.0].index(k[0]), k[1], k[3])
    ):
        cells = [
            {0.0: "flat", 1.5: "4-fold", 3.0: "16-fold"}[strength],
            f"{lag:g}",
            f"{extra:.0%}".replace("%", "\\%"),
            f"{people:,}".replace(",", "{,}"),
        ]
        for name in ("gaussian", "joint"):
            for modes in (60, 120):
                some = pick(
                    rows, strength=strength, lag=lag, extra=extra, people=people
                )
                some = [r[name] for r in some if r["smooth"] == modes]
                cells.append(f"{np.median(some):.2f} ({np.std(some, ddof=1):.2f})")
        if extra == 0 and not any("midrule" in line for line in lines):
            lines.append("    \\midrule")
        lines.append("    " + " & ".join(cells) + " \\\\")
    (HERE / "table_gaussian.tex").write_text(
        "\n".join([*lines, "    \\bottomrule"]) + "\n"
    )
    limits = pick(load("limits"), kind="balance")
    for key in dict.fromkeys((r["strength"], r["lag"], r["crowds"]) for r in limits):
        some = [
            r["joint"] for r in limits if (r["strength"], r["lag"], r["crowds"]) == key
        ]
        note(
            f"balance, center {key[0]}, lag {key[1]}, {key[2]} crowds of 10,000 ({len(some)} repeats): median {np.median(some):.2f}, 5-95% {np.quantile(some, 0.05):.2f} to {np.quantile(some, 0.95):.2f}, standard deviation {np.std(some, ddof=1):.2f}"
        )
    rows = load("attraction")
    for key in dict.fromkeys(
        (r["strength"], r["lag"], r["extra"], r["people"]) for r in rows
    ):
        some = [
            r for r in rows if (r["strength"], r["lag"], r["extra"], r["people"]) == key
        ]
        names = (
            "two_attraction",
            "two_attraction_fine",
            "three_attraction",
            "three_attraction_fine",
            "joint",
        )
        note(f"free density {key}: " + ", ".join(f"{m} {cell(some, m)}" for m in names))


if __name__ == "__main__":
    draw_all()
    note_examples()
    note_laws()
    note_growth()
    note_sweep()
    note_zones()
    note_tracks()
    write_tables()
    write_density_table()
    write_sweep_table()
    note_accuracy()
    (HERE / "numbers.txt").write_text("\n".join(notes) + "\n")
