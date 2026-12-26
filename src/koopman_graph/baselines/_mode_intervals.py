"""How well the data determine the modes of a network."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph._student import student_quantile

__all__ = [
    "ModeIntervals",
    "ModeSensitivities",
    "mode_sensitivities",
]

# Eigenvalues with a condition number above this react strongly to the coefficients.
# Their errors are given only if they are small compared with the distance to the next
# eigenvalue, because the linear approximation fails where two of them merge.
_SENSITIVE = 3.0
# Eigenvalues closer than this, relative to the largest, are equal up to rounding.
_EQUAL = 1e-10
_SHOWN_MODES = 12


@dataclass(frozen=True)
class ModeSensitivities:
    """Eigenvalues of a network and how they react to the shared coefficients.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex eigenvalues with shape ``(m,)``.
    slopes : Tensor
        Derivatives with respect to the coefficients, with shape ``(m, d, q d)``.
    condition : Tensor
        Condition number of each eigenvalue, at least 1.
    distance : Tensor
        Distance to the eigenvalue with which it could merge.
    """

    eigenvalues: Tensor
    slopes: Tensor
    condition: Tensor
    distance: Tensor

    def shifts(self, deviations: Tensor) -> Tensor:
        """Return the change of the eigenvalues for changes of the coefficients.

        Parameters
        ----------
        deviations : Tensor
            Changes of the coefficients, with shape ``(G, d, q d)``.

        Returns
        -------
        Tensor
            Changes with shape ``(G, m)``, ``nan`` where the linear approximation does
            not hold.
        """
        changes = torch.einsum(
            "gab,mab->gm", deviations.to(self.slopes.dtype), self.slopes
        )
        size = changes.abs().square().sum(dim=0).sqrt()
        merging = (self.condition > _SENSITIVE) & (size > 0.25 * self.distance)
        return torch.where(merging, torch.nan, changes)


@dataclass(frozen=True)
class ModeIntervals:
    """Growth rates, frequencies, and damping ratios with their standard errors.

    The slowest-decaying mode comes first. The errors describe what other recordings of
    the same system would give. They assume that the model has the right terms and that
    the graph is right, and they hold for one mode at a time: among 100 modes, about
    five 95% intervals miss.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex eigenvalues, those of
        :meth:`~koopman_graph.baselines.GraphDMDBaseline.spectrum` without the constant
        observable.
    growth_rates : Tensor
        Growth per unit of time. Negative means decay.
    frequencies : Tensor
        Cycles per unit of time. Modes that oscillate come in pairs of opposite sign.
    damping_ratios : Tensor
        ``1`` for decay without oscillation, ``0`` for oscillation without decay.
    growth_rate_errors, frequency_errors, damping_ratio_errors : Tensor
        Standard errors. ``nan`` if the mode reacts too strongly to the coefficients for
        this approximation, as at critical damping, where two modes merge. The error of
        a damping ratio is also ``nan`` if a mode does not oscillate and the data do not
        tell whether it grows or decays. Frequency and damping of a mode that may be
        gone after one step have the error ``nan``, too.
    level : float
        Share of such intervals that contain the true value.
    groups : int
        Number of independent groups of data. With few, intervals are wide.
    grouping : str
        ``"recordings"``, or ``"blocks of time"`` if there were too few recordings.
        Blocks say nothing about differences between recordings.
    time_step : float or None
        Length of a step for a model of steps. An interval of a growth rate then comes
        from an interval of the factor per step, so that it is not symmetric for a mode
        that decays within a few steps, and it reaches to ``-inf`` if the mode may be
        gone after one.
    """

    eigenvalues: Tensor
    growth_rates: Tensor
    frequencies: Tensor
    damping_ratios: Tensor
    growth_rate_errors: Tensor
    frequency_errors: Tensor
    damping_ratio_errors: Tensor
    level: float
    groups: int
    grouping: str
    time_step: float | None = None

    @classmethod
    def from_rates(
        cls,
        eigenvalues: Tensor,
        rates: Tensor,
        shifts: Tensor,
        *,
        level: float,
        groups: int,
        grouping: str,
        time_step: float | None = None,
    ) -> ModeIntervals:
        """Build the result from complex rates and their changes.

        Parameters
        ----------
        eigenvalues : Tensor
            Eigenvalues with shape ``(m,)``.
        rates : Tensor
            Growth rate plus ``i`` times the angular frequency of each mode.
        shifts : Tensor
            Change of the rates without each group of data, with shape ``(G, m)``,
            scaled so that the squares add up to the variance.
        level : float
            Level of the intervals.
        groups : int
            Number of groups.
        grouping : str
            What the groups are.
        time_step : float or None, optional
            Length of a step, for a model of steps.

        Returns
        -------
        ModeIntervals
            The result, slowest decay first.
        """
        order = torch.argsort(rates.real, descending=True, stable=True)
        rates, shifts = rates[order], shifts[:, order]
        growth, angular = rates.real, rates.imag
        # A mode that vanishes in one step has no finite rate.
        gone = torch.isinf(growth)
        size = torch.where(gone, 1.0, rates.abs()).clamp_min(1e-300)
        turned = angular * (growth * shifts.imag - angular * shifts.real) / size**3
        growth_error, angular_error, damping_error = (
            changes.square().sum(dim=0).sqrt()
            for changes in (shifts.real, shifts.imag, turned)
        )
        growth_error = torch.where(gone, torch.nan, growth_error)
        # Without oscillation the ratio is 1 or -1. The data must tell which.
        half = student_quantile(0.5 + 0.5 * level, groups - 1)
        undecided = (angular == 0) & ~(growth.abs() > half * growth_error)
        if time_step is not None:
            vanishing = ~(half * growth_error * time_step < 1.0)
            angular_error = torch.where(vanishing, torch.nan, angular_error)
            undecided |= vanishing & ~gone
        return cls(
            eigenvalues=eigenvalues[order],
            growth_rates=growth,
            frequencies=angular / (2 * torch.pi),
            damping_ratios=torch.where(gone, 1.0, -growth / size),
            growth_rate_errors=growth_error,
            frequency_errors=angular_error / (2 * torch.pi),
            damping_ratio_errors=torch.where(undecided, torch.nan, damping_error),
            level=level,
            groups=groups,
            grouping=grouping,
            time_step=time_step,
        )

    @property
    def factor(self) -> float:
        """Return the half width of an interval in standard errors.

        Returns
        -------
        float
            Quantile of Student's distribution with ``groups - 1`` degrees of freedom.
        """
        return student_quantile(0.5 + 0.5 * self.level, self.groups - 1)

    def _interval(self, values: Tensor, errors: Tensor) -> Tensor:
        """Return intervals around values.

        Parameters
        ----------
        values, errors : Tensor
            Values and standard errors with shape ``(m,)``.

        Returns
        -------
        Tensor
            Lower and upper ends with shape ``(m, 2)``.
        """
        half = self.factor * errors
        return torch.stack([values - half, values + half], dim=1)

    @property
    def growth_rate_intervals(self) -> Tensor:
        """Return the intervals of the growth rates.

        Returns
        -------
        Tensor
            Lower and upper ends with shape ``(m, 2)``.
        """
        if self.time_step is None:
            return self._interval(self.growth_rates, self.growth_rate_errors)
        share = self.factor * self.growth_rate_errors * self.time_step
        change = torch.stack([(1.0 - share).clamp_min(0.0), 1.0 + share], dim=1)
        return self.growth_rates[:, None] + torch.log(change) / self.time_step

    @property
    def frequency_intervals(self) -> Tensor:
        """Return the intervals of the frequencies.

        Returns
        -------
        Tensor
            Lower and upper ends with shape ``(m, 2)``.
        """
        return self._interval(self.frequencies, self.frequency_errors)

    @property
    def damping_ratio_intervals(self) -> Tensor:
        """Return the intervals of the damping ratios.

        Returns
        -------
        Tensor
            Lower and upper ends with shape ``(m, 2)``.
        """
        return self._interval(self.damping_ratios, self.damping_ratio_errors)

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return one column per quantity, ready for ``pandas.DataFrame``.

        Returns
        -------
        dict of str to ndarray
            Each quantity, followed by its lower and upper end.
        """
        columns: dict[str, np.ndarray] = {}
        for name in ("growth_rate", "frequency", "damping_ratio"):
            plural = "frequencies" if name == "frequency" else f"{name}s"
            ends = getattr(self, f"{name}_intervals")
            columns[name] = getattr(self, plural).numpy()
            columns[f"{name}_low"] = ends[:, 0].numpy()
            columns[f"{name}_high"] = ends[:, 1].numpy()
        return columns

    def __str__(self) -> str:
        """Return a table of the slowest modes, one row per oscillating pair.

        Returns
        -------
        str
            The table.
        """
        rows = torch.nonzero(self.frequencies >= 0)[:, 0].tolist()
        lines = [
            f"{self.level:.0%} intervals from {self.groups} {self.grouping}",
            f"{'growth rate':>24} {'frequency':>24} {'damping ratio':>24}",
        ]
        half = self.factor
        for row in rows[:_SHOWN_MODES]:
            cells = [
                f"{float(value[row]):.4g} +/- {half * float(error[row]):.2g}"
                for value, error in (
                    (self.growth_rates, self.growth_rate_errors),
                    (self.frequencies, self.frequency_errors),
                    (self.damping_ratios, self.damping_ratio_errors),
                )
            ]
            lines.append(" ".join(f"{cell:>24}" for cell in cells))
        if len(rows) > _SHOWN_MODES:
            lines.append(f"... and {len(rows) - _SHOWN_MODES} faster ones")
        return "\n".join(lines)


def mode_sensitivities(
    factors: Tensor, filters: Sequence[Tensor], *, single: bool
) -> ModeSensitivities:
    """Return the eigenvalues of a network and their derivatives.

    The matrix of the network is ``Σ_h F_h ⊗ K_h`` with a filter matrix ``F_h`` for each
    small matrix ``K_h`` that all nodes share.

    Parameters
    ----------
    factors : Tensor
        Small matrices side by side, with shape ``(d, q d)``.
    filters : sequence of Tensor
        The matrices ``F_0 = I, F_1, ..``, each with shape ``(N, N)``.
    single : bool
        Whether every ``F_h`` is the ``h``-th power of ``F_1``. The eigenvalues then
        follow from those of ``F_1`` one by one, which is faster, and exact on chains of
        one-way edges, where the network has too few eigenvectors.

    Returns
    -------
    ModeSensitivities
        The ``N d`` eigenvalues with their derivatives.
    """
    width = factors.shape[0]
    blocks = list(factors.split(width, dim=1))
    nodes = filters[0].shape[0]
    if single:
        points = torch.ones(nodes, dtype=torch.complex128)
        if len(filters) > 1:
            points = _filter_eigenvalues(filters[1])
        # Real problems have exactly real or paired eigenvalues only in real numbers.
        turning = points.imag != 0
        if bool(turning.any()) and not bool(turning.all()):
            return _joined(
                [
                    _pencil_sensitivities(blocks, part)
                    for part in (points[~turning], points[turning])
                ]
            )
        return _pencil_sensitivities(blocks, points)
    network = sum(
        torch.kron(matrix.contiguous(), block.contiguous())
        for matrix, block in zip(filters, blocks, strict=True)
    )
    assert isinstance(network, Tensor)
    values, right = _linalg.eig(network)
    left, length = _left_vectors(right[None])
    count = len(values)
    lefts = left[0].conj().T.reshape(count, nodes, width)
    rights = right.T.reshape(count, nodes, width)
    parts = []
    for matrix in filters:
        read = torch.einsum("nk,mkb->mnb", matrix.to(rights.dtype), rights)
        parts.append(torch.einsum("mna,mnb->mab", lefts, read))
    return ModeSensitivities(
        values, torch.cat(parts, dim=2), length[0], _distance_to_next(values[None])[0]
    )


def _pencil_sensitivities(
    blocks: Sequence[Tensor], points: Tensor
) -> ModeSensitivities:
    """Return the modes of ``Σ_h μ^h K_h`` for given graph eigenvalues.

    Parameters
    ----------
    blocks : sequence of Tensor
        Matrices ``K_h`` with shape ``(d, d)``.
    points : Tensor
        Values of ``μ``, either all real or all complex, with a complex type.

    Returns
    -------
    ModeSensitivities
        ``d`` modes per value.
    """
    width = blocks[0].shape[0]
    values = points if bool((points.imag != 0).any()) else points.real
    powers = torch.stack([values**hop for hop in range(len(blocks))])
    stacked = torch.einsum("hn,hab->nab", powers, torch.stack(blocks).to(powers.dtype))
    eigenvalues, right = _linalg.eig(stacked)
    left, length = _left_vectors(right)
    small = torch.einsum("nam,nbm->nmab", left.conj(), right)
    slopes = torch.einsum("hn,nmab->nmhab", powers.to(small.dtype), small)
    slopes = slopes.permute(0, 1, 3, 2, 4).reshape(-1, width, len(blocks) * width)
    return ModeSensitivities(
        eigenvalues.reshape(-1),
        slopes,
        length.reshape(-1),
        _distance_to_next(eigenvalues).reshape(-1),
    )


def _joined(parts: Sequence[ModeSensitivities]) -> ModeSensitivities:
    """Join the modes of several problems.

    Parameters
    ----------
    parts : sequence of ModeSensitivities
        The parts.

    Returns
    -------
    ModeSensitivities
        All modes.
    """
    return ModeSensitivities(
        *(
            torch.cat([getattr(part, name) for part in parts])
            for name in ("eigenvalues", "slopes", "condition", "distance")
        )
    )


def _filter_eigenvalues(matrix: Tensor) -> Tensor:
    """Return all eigenvalues of a filter matrix, with repetitions.

    Parameters
    ----------
    matrix : Tensor
        Matrix with shape ``(N, N)``.

    Returns
    -------
    Tensor
        Complex eigenvalues.
    """
    if torch.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        return torch.linalg.eigvalsh(matrix).to(torch.complex128)
    # Groups of nodes that reach each other form blocks on the diagonal. Rounding would
    # move the eigenvalues of a long one-way chain far away without them.
    from koopman_graph.operators._growth import _mutually_reachable

    links = matrix.nonzero().T
    group = _mutually_reachable(links, len(matrix))
    found = []
    for label in group.unique().tolist():
        members = torch.nonzero(group == label)[:, 0]
        found.append(torch.linalg.eigvals(matrix[members][:, members]))
    return torch.cat(found)


def _left_vectors(right: Tensor) -> tuple[Tensor, Tensor]:
    """Return the left eigenvectors that belong to right ones.

    Parameters
    ----------
    right : Tensor
        Unit right eigenvectors in columns, with shape ``(b, n, n)``.

    Returns
    -------
    tuple of Tensor
        Left eigenvectors in columns, scaled so that ``u^H v = 1``, and the length of
        each, with shape ``(b, n)``. The length is the condition number of the
        eigenvalue: ``1`` at best, ``inf`` if there are too few eigenvectors.
    """
    inverse, info = torch.linalg.inv_ex(right)
    left = inverse.mH
    length = left.norm(dim=1)
    failed = ~torch.isfinite(length) | (info != 0)[:, None]
    left = torch.where(failed[:, None], torch.nan, left)
    return left, torch.where(failed, torch.inf, length)


def _distance_to_next(values: Tensor) -> Tensor:
    """Return the distance of each eigenvalue to the nearest different one.

    Equal eigenvalues that belong to a symmetry of the graph do not merge: they stay
    equal when the coefficients change.

    Parameters
    ----------
    values : Tensor
        Eigenvalues with shape ``(b, n)``.

    Returns
    -------
    Tensor
        Distances with shape ``(b, n)``, ``inf`` for a single eigenvalue.
    """
    distance = (values[:, :, None] - values[:, None]).abs()
    size = values.abs().amax(dim=1)[:, None, None]
    return distance.masked_fill(distance <= _EQUAL * size, torch.inf).amin(dim=2)
