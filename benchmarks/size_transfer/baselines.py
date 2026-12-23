"""Further baselines and longer forecasts for the fits to pieces of real networks.

The recordings are those of ``topology.py`` for pieces recorded within the four software
networks, with and without the largest hub. Added are:

``clamped``
    The step model with the selected number of hops, with its factor held constant beyond
    the largest eigenvalue of the training graphs.
``local_clamped``
    The same for the step model with one hop that is fitted at nodes with complete
    neighborhoods. ``local_clamped_degree`` is held constant beyond the largest degree of
    these nodes instead.
``local_signed``
    The kinematic model of the swing equation with nonnegative damping and coupling, a
    special case of the dissipative form.
``local_sparse_...``
    A rate model fitted by sparse regression with the given threshold. The structure is
    then found from the data and not given.
``local_clipped``
    The unconstrained rate model, with the positive real parts of the eigenvalues of its
    generator set to zero after the fit.
``all_rate`` and ``all_dissipative``
    Fits at all recorded nodes with their true number of neighbors, where neighbors that
    were not recorded are set to the average of the recorded states. They separate the
    effect of the correct number of neighbors from that of complete neighborhoods.
``calm_rate`` and ``calm_dissipative``
    Fits to recordings of the swing equation with ten times smaller states.
``without_coupling`` and ``neighbors_at_zero``
    Forecasts of the dissipative rate model as a scale for the errors: without the coupling
    matrix, and with the part of the coupling that depends on the state of a node itself.
``partial_start``
    The forecast of the dissipative rate model if only the recorded nodes are known at the
    start, and all others are set to the average of the recorded ones.
``..._push_angle`` and ``..._push_frequency``
    Errors for the swing equation if the network starts at rest, except for the largest
    hub, the angle or frequency of which is displaced by one standard deviation of the
    random initial states.
``..._long`` and ``..._growth``
    Errors of the local fits over 100 instead of 20 steps, and the largest growth per step
    that enters the check.

For the dissipative rate model, the record lists how the squared error is divided between
nodes: ``share_beyond`` is the share of nodes with more neighbors than any node used for
the fit, ``share_hubs`` that of nodes with more than 50, and ``share_hub`` that of the
largest hub. ``recorded`` and ``unrecorded`` are errors of the nodes in and outside of the
training pieces, and ``matched_ratio`` is the ratio of their squared errors if both groups
have the same distribution of degrees.

For the swing equation, on which the comparison of the rate models rests, both settings are
repeated with 25 further seeds (seeds 5 to 29), also for the other models of ``topology.py``.

For ``circuit``, the record also states whether the model that knows which channels are
coupled has the signs for which it is stable on every graph.

Run ``python benchmarks/size_transfer/baselines.py`` after ``topology.py``.
"""

from __future__ import annotations

import json
import multiprocessing
import warnings
from pathlib import Path

import common as c
import numpy as np
import topology
import torch

HERE = Path(__file__).parent
HORIZON, THRESHOLDS = 100, (0.01, 0.02, 0.05, 0.1)
# One standard deviation of the initial angle and frequency of the swing equation.
PUSHES = {"angle": (0.2, 0.0), "frequency": (0.0, 0.6)}


def flow_signs(model: c.Rate) -> bool:
    """Return whether a circuit model has the flow form (second proposition, Appendix A)."""
    own, pair = np.split(model.rates().numpy(), 2, axis=1)
    return bool(
        own[0, 0] < 0
        and own[1, 1] < 0
        and own[0, 1] * own[1, 0] < 0
        and pair[0, 0] <= 0
        and np.count_nonzero(pair) <= 1
    )


def run_cell(job: tuple) -> dict:
    """Repeat the fits of one cell of ``topology.py`` and add the baselines."""
    name, system, seed, setting = job
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    edges, dt = topology.load_networks()[name], c.SYSTEMS[system]
    base = 5_000_000 + 1000 * (10 * list(c.SYSTEMS).index(system) + seed)
    if seed >= 5:  # Further repetitions that are not part of ``topology.py``.
        base = 6_000_000 + 1000 * seed
    size = int(edges.max()) + 1
    degree = np.bincount(edges[0], minlength=size)
    hidden = int(degree.argmax()) if setting == "hidden hub" else None

    def pieces(numbers: range) -> list[c.Observed]:
        whole = c.simulate(system, edges, size, numbers[0])
        parts = []
        for number in numbers:
            nodes, links = topology.piece(edges, number, hidden)
            known = np.bincount(links[0], minlength=len(nodes))
            parts.append(c.Observed(links, whole[:, nodes], known == degree[nodes]))
        return parts

    observed = [
        part._replace(states=c.add_noise(part.states, 0.01, base + k))
        for k, part in enumerate(pieces(range(base, base + c.TRAIN_GRAPHS)))
    ]
    train = [(part.edges, part.states) for part in observed]
    seen = max(c.largest_eigenvalue(c.laplacian(e, c.TRAIN_NODES)) for e, _ in train)
    held_out = pieces(range(base + 100, base + 103))

    def validation(model: c.Step) -> float:
        errors = []
        for k, (links, states, *_) in enumerate(held_out):
            begin = c.add_noise(states, 0.01, base + 100 + k)[0]
            errors.append(c.relative_error(model.forecast(begin, links), states[1:]))
        return float(np.mean(errors))

    fitted_degree = max(
        np.bincount(part.edges[0], minlength=c.TRAIN_NODES)[part.complete].max(
            initial=0
        )
        for part in observed
    )
    steps = [c.Step(train, hops, dt) for hops in (1, 2, 3)]
    local = c.LocalStep(observed, dt)
    models = {
        "clamped": c.Clamped(min(steps, key=validation), seen),
        "local_step1": local,
        "local_clamped": c.Clamped(local, seen),
        "local_clamped_degree": c.Clamped(local, fitted_degree),
        "local_rate": c.LocalRate(observed, dt),
        "local_clipped": c.Clipped(c.LocalRate(observed, dt)),
        "local_implicit": c.LocalImplicit(observed, dt),
        "local_dissipative": c.LocalDissipative(observed, dt),
    }
    for threshold in THRESHOLDS:
        models[f"local_sparse_{threshold:g}"] = c.LocalSparse(observed, dt, threshold)
    if system == "swing":
        models["local_invariant"] = c.LocalInvariant(observed, dt)
        models["exact"] = c.Exact(system, dt)
        models["local_kinematic"] = c.LocalKinematic(observed, dt)
        models["local_signed"] = c.LocalSigned(observed, dt)
    if system == "circuit":
        coupled = [[True, False], [False, False]]
        models["local_coupled"] = c.LocalCoupled(observed, dt, coupled)
    truth = c.simulate(system, edges, size, base + 200, steps=HORIZON)
    start = c.add_noise(truth[: c.STEPS + 1], 0.01, base + 200)[0]
    hub = degree.argmax()
    recorded = [
        topology.piece(edges, base + k, hidden)[0] for k in range(c.TRAIN_GRAPHS)
    ]
    inside = np.isin(np.arange(size), np.concatenate(recorded))
    whole = [n[p.complete] for n, p in zip(recorded, observed, strict=True)]
    complete_nodes = len(np.unique(np.concatenate(whole)))
    corrected = [
        part._replace(
            complete=np.ones(len(nodes), dtype=bool),
            missing=degree[nodes] - np.bincount(part.edges[0], minlength=len(nodes)),
        )
        for nodes, part in zip(recorded, observed, strict=True)
    ]
    if system == "swing":
        # The same recordings with ten times smaller states, for which the sine is linear.
        rng = np.random.default_rng(1_000_000 + base)
        calm = 0.1 * rng.standard_normal((size, 2)) * [0.2, 0.6]
        states = c.simulate(system, edges, size, base, begin=calm)
        quiet = [
            part._replace(states=c.add_noise(states[:, nodes], 0.01, base + k))
            for k, (nodes, part) in enumerate(zip(recorded, observed, strict=True))
        ]
        models["calm_dissipative"] = c.LocalDissipative(quiet, dt)
        models["calm_rate"] = c.LocalRate(quiet, dt)
        row_rates = models["calm_dissipative"].rates().numpy().ravel().tolist()
    models["all_rate"] = c.LocalRate(corrected, dt)
    models["all_dissipative"] = c.LocalDissipative(corrected, dt)

    basis = np.linalg.eigh(c.laplacian(edges, size).toarray())
    partial = np.where(inside[:, None], start, start[inside].mean(axis=0))

    def matched(square: np.ndarray) -> float:
        """Compare recorded nodes to others with the same number of neighbors."""
        sums = np.zeros(2)
        for links in np.unique(degree):
            groups = [square[(degree == links) & (inside == k)] for k in (True, False)]
            if all(len(g) for g in groups):
                weight = min(len(g) for g in groups)
                sums += [weight * g.mean() for g in groups]
        return float(sums[0] / sums[1])

    def alone(model: c.Rate, weight: float) -> np.ndarray:
        """Forecast each node on its own, with or without its own part of the coupling."""
        own, pair = (torch.tensor(m) for m in np.split(model.rates().numpy(), 2, 1))
        rates = own + weight * torch.tensor(degree)[:, None, None] * pair
        maps, state, path = torch.matrix_exp(dt * rates).numpy(), start, []
        for _ in range(c.STEPS):
            state = np.einsum("nij,nj->ni", maps, state)
            path.append(state)
        return np.stack(path)

    row = {"network": name, "setting": setting, "system": system, "seed": seed}
    for label, model in models.items():
        path = c.forecast_modes(model, start, edges, HORIZON, basis)
        short, real = path[: c.STEPS], truth[1 : c.STEPS + 1]
        row[f"{label}_error"] = c.relative_error(short, real)
        row[f"{label}_hub"] = c.relative_error(short[:, [hub]], real[:, [hub]])
        row[f"{label}_long"] = c.relative_error(path, truth[1:])
        row[f"{label}_growth"] = c.growth(model, basis[0].max())
        if label == "local_dissipative":
            square = ((short - real) ** 2).sum(axis=(0, 2))
            total = square.sum()
            row |= {
                "share_beyond": float(square[degree > fitted_degree].sum() / total),
                "share_hubs": float(square[degree > 50].sum() / total),
                "share_hub": float(square[hub] / total),
                "complete_nodes": complete_nodes,
                "fitted_degree": int(fitted_degree),
                "rates": model.rates().numpy().ravel().tolist(),
                "nodes_beyond": float((degree > fitted_degree).mean()),
                "nodes_hubs": float((degree > 50).mean()),
                "recorded": c.relative_error(short[:, inside], real[:, inside]),
                "unrecorded": c.relative_error(short[:, ~inside], real[:, ~inside]),
                "without_coupling": c.relative_error(alone(model, 0.0), real),
                "neighbors_at_zero": c.relative_error(alone(model, 1.0), real),
                "partial_start": c.relative_error(
                    c.forecast_modes(model, partial, edges, c.STEPS, basis), real
                ),
                "matched_ratio": matched(square),
            }
    # The implicit step has a pole at the reciprocal of each positive real eigenvalue of Q.
    first, second = np.split(models["local_implicit"].weights.numpy(), 2, axis=1)
    values = np.linalg.eigvals(second)
    row["implicit_poles"] = [
        float(1 / v.real) for v in values if v.real > 0 and abs(v.imag) < 1e-12
    ]
    row["implicit_at_zero"] = float(np.abs(np.linalg.eigvals(first)).max())
    if system == "circuit":
        row["coupled_flow_form"] = flow_signs(models["local_coupled"])
    if system == "swing":
        for kind, push in PUSHES.items():
            rest = np.zeros((size, 2))
            rest[hub] = push
            real = c.simulate(system, edges, size, 0, begin=rest)[1:]
            for label, model in models.items():
                path = c.forecast_modes(model, rest, edges, c.STEPS, basis)
                row[f"{label}_push_{kind}"] = c.relative_error(path, real)
        row["calm_rates"] = row_rates
        row["signed_rates"] = models["local_signed"].weights[1].tolist()
    return row


def main() -> None:
    """Run every combination in parallel and write the record."""
    jobs = [
        (name, system, seed, setting)
        for setting in ("embedded", "hidden hub")
        for name in topology.load_networks()
        if name != "IEEE 118-bus"
        for system in c.SYSTEMS
        for seed in range(5)
    ]
    jobs += [
        (name, "swing", seed, setting)
        for setting in ("embedded", "hidden hub")
        for name in topology.load_networks()
        if name != "IEEE 118-bus"
        for seed in range(5, 30)
    ]
    with multiprocessing.get_context("spawn").Pool(c.WORKERS) as pool:
        rows = pool.map(run_cell, jobs, chunksize=1)
    text = json.dumps(c.finite(rows), indent=0, allow_nan=False)
    (HERE / "results_baselines.json").write_text(text + "\n")
    infinite = float("inf")
    first, more = ([r for r in rows if (r["seed"] < 5) == k] for k in (True, False))
    parts = [(s, k) for k in (first, more) for s in ("embedded", "hidden hub")]
    for setting, part in parts:
        for system in c.SYSTEMS:
            group = [
                r for r in part if (r["setting"], r["system"]) == (setting, system)
            ]
            if not group:
                continue
            keys = [k for k in group[0] if k.endswith(("_error", "_hub", "_long"))]
            for key in keys:
                errors = [infinite if r[key] is None else r[key] for r in group]
                print(
                    f"{setting:10s} {system:9s} {key:24s}",
                    f"median {np.median(errors):8.2g} largest {max(errors):8.2g}",
                    f"failed {sum(e > c.FAILURE_ERROR for e in errors)}/{len(errors)}",
                )


if __name__ == "__main__":
    main()
