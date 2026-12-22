"""Eigenvalues cannot tell true modes from noise; residuals on new data can."""

from __future__ import annotations

import numpy as np
import torch
from style import INK, LEAST_SQUARES, MUTED, REFERENCE, plt, save

from koopman_graph.analysis import resdmd

RATES = ((0.99, 0.35), (0.96, 0.8), (0.93, 1.5))
NOISE_CHANNELS, FITTED_STEPS, FRESH_STEPS = 30, 40, 60


def record(seed: int, steps: int) -> torch.Tensor:
    """Return three decaying oscillations next to channels of pure noise."""
    generator = np.random.default_rng(seed)
    state = generator.standard_normal((len(RATES), 2)) * 3
    rows = []
    for _ in range(steps):
        rows.append(state.ravel().copy())
        for k, (decay, angle) in enumerate(RATES):
            c, s = np.cos(angle), np.sin(angle)
            state[k] = decay * np.array([[c, -s], [s, c]]) @ state[k]
    signal = np.array(rows) + 1e-3 * generator.standard_normal((steps, 2 * len(RATES)))
    noise = generator.standard_normal((steps, NOISE_CHANNELS))
    return torch.as_tensor(np.concatenate([signal, noise], axis=1))


def make() -> dict[str, float]:
    """Write ``trust.png`` and return the numbers in the caption."""
    fitted, fresh = record(0, FITTED_STEPS), record(1, FRESH_STEPS)
    report = resdmd(
        fitted[:-1],
        fitted[1:],
        heldout_psi0=fresh[:-1],
        heldout_psi1=fresh[1:],
        tolerance=0.05,
    )
    values = report.eigenvalues.numpy()
    residuals = report.residuals.numpy()
    exact = np.array([r * np.exp(1j * sign * a) for r, a in RATES for sign in (1, -1)])
    real = np.abs(values[:, None] - exact[None]).min(1) < 0.02
    trusted = report.trustworthy_mask().numpy()

    figure, (plane, scores) = plt.subplots(
        1, 2, figsize=(11, 4.4), width_ratios=[1, 1.45]
    )
    figure.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.14, wspace=0.16)
    angle = np.linspace(0, 2 * np.pi, 400)
    plane.plot(np.cos(angle), np.sin(angle), color="#c2c2c2", lw=1.2)
    plane.scatter(values.real, values.imag, s=46, color=INK, edgecolors="white", lw=0.8)
    plane.set_aspect("equal")
    plane.set_xlim(-1.12, 1.12)
    plane.set_ylim(-1.12, 1.12)
    plane.set_xlabel("real part")
    plane.set_ylabel("imaginary part")
    plane.set_title("Fitted eigenvalues: which can you trust?")
    for mask, color, label in (
        (real, LEAST_SQUARES, "oscillation in the data"),
        (~real, REFERENCE, "white noise"),
    ):
        scores.scatter(
            np.abs(values[mask]),
            residuals[mask],
            s=46,
            color=color,
            edgecolors="white",
            lw=0.8,
            label=label,
            zorder=2,
        )
    scores.set_yscale("log")
    scores.set_ylim(5e-4, 4)
    scores.set_xlim(0, 1.08)
    scores.axhline(0.05, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    scores.text(0.0, 0.041, " tolerance 0.05", color=MUTED, va="top", fontsize=10)
    scores.set_xlabel("eigenvalue magnitude")
    scores.set_title("Residual on a second recording")
    scores.legend(loc="center left", bbox_to_anchor=(0.0, 0.28), handletextpad=0.2)
    save(figure, "trust")
    return {
        "modes": len(values),
        "real modes": int(real.sum()),
        "trusted": int(trusted.sum()),
        "trusted and real": int((trusted & real).sum()),
        "largest noise magnitude": float(np.abs(values[~real]).max()),
        "smallest noise residual": float(residuals[~real].min()),
        "largest real residual": float(residuals[real].max()),
    }


if __name__ == "__main__":
    print(make())
