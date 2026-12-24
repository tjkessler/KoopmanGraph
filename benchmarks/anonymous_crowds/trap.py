"""Does ``DensityModel.fit`` get worse with more people? Walkers in continuous space, two counts.

The crowd is steady, with one gentle wave along each side in its density. The fitted model lets people
spread only, so that its own steady density is flat. The prediction uses the movement
between cells that is measured with separate walkers, and no fitted number.
"""

from __future__ import annotations

from functools import lru_cache

import common as c
import numpy as np
import torch

from koopman_graph.density import DensityModel, DensityRecording, Diffusion

PEOPLE = (300, 1000, 3000, 10_000, 30_000, 100_000)
REPEATS = 40


@lru_cache(maxsize=4)
def hall(strength: float) -> c.Hall:
    """Hall with one wave along each side."""
    return c.Hall("waves", strength, 1.0)


def fit(strength: float, people: int, seed: int) -> dict:
    """Fit one simulated crowd with the library."""
    room = hall(strength)
    rng = np.random.default_rng([seed, people, round(100 * strength)])
    path = c.walkers(room, people, rng, counts=2)
    places = {name: torch.tensor(path[..., k]) for k, name in enumerate(("x", "y"))}
    recording = DensityRecording(room.grid.count(places), [0.0, room.lag], room.grid)
    model = DensityModel([Diffusion("x", "D"), Diffusion("y", "D")])
    report = model.fit(recording, initial={"D": c.DIFFUSIVITY}).report
    first = recording.counts[0].flatten()[room.free]
    expected = people / len(first)
    excess = ((first - expected) ** 2 / expected).sum().item() - (len(first) - 1)
    return {
        "first": excess
        / (2 * (len(first) - 1)) ** 0.5,  # Is the first count flat? In sd.
        "pace": report.coefficients["D"] / c.DIFFUSIVITY,
        "error": report.standard_errors["D"] / c.DIFFUSIVITY,
        "misfit": model.goodness_of_fit(recording, check_grid=False).ratio,
    }


def movement(strength: float, seed: int, people: int = 400_000) -> np.ndarray:
    """Count moves between cells."""
    room = hall(strength)
    path = c.walkers(room, people, np.random.default_rng([99, seed]), counts=2)
    cells = c.cells_of(path)
    pairs = cells[0] * c.CELLS**2 + cells[1]
    return np.bincount(pairs, minlength=c.CELLS**4)


def predict(strength: float, moves: np.ndarray) -> dict:
    """First law for the measured movement."""
    room = hall(strength)
    keep = room.free.numpy()
    table = torch.tensor(
        moves.reshape(c.CELLS**2, -1)[keep][:, keep], dtype=torch.float64
    )
    table = table / table.sum(1, keepdim=True).clamp_min(1)
    return {str(n): c.limit_two(room, n, table) for n in PEOPLE}


if __name__ == "__main__":
    tasks = [
        {"strength": s, "people": n, "seed": k}
        for n in reversed(PEOPLE)
        for s in (0.3, 0.0)
        for k in range(REPEATS)
    ]
    records = c.run(fit, tasks, "results_trap.json")
    laws = []
    for strength in (0.3, 0.0):
        with c.ProcessPoolExecutor(c.WORKERS) as pool:
            moves = sum(pool.map(movement, [strength] * 12, range(12)))
        laws.append({"strength": strength, "limit": predict(strength, moves)})
    (c.HERE / "results_trap_law.json").write_text(c.json.dumps(laws, indent=0) + "\n")
    for law in laws:
        for n in PEOPLE:
            rows = [
                r
                for r in records
                if (r["strength"], r["people"]) == (law["strength"], n)
            ]
            print(
                f"waves {law['strength']}, {n:6d} people: {c.summary(r['pace'] for r in rows)}, "
                f"reported error {np.median([r['error'] for r in rows]):.3f}, "
                f"misfit {np.median([r['misfit'] for r in rows]):.2f}, "
                f"predicted {law['limit'][str(n)]:.3f}"
            )
