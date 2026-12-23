"""A density that moves by a rule learned from counts."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph.density._fit import (
    Prepared,
    Search,
    Solution,
    detection,
    evaluate,
    grid_shift,
    probabilities,
    seen_share,
    uncertainty,
    upper_error,
)
from koopman_graph.density._propagation import (
    SLOW_PRODUCTS,
    Course,
    Mesh,
    Propagator,
    Rates,
    Structure,
    longest_window,
    split,
)
from koopman_graph.density.grid import DensityGrid, FieldLike, as_double
from koopman_graph.density.recording import (
    DensityRecording,
    check_density,
    check_times,
    expand_grids,
    intervals,
)
from koopman_graph.density.terms import (
    DensityTerm,
    Diffusion,
    Drift,
    RateTable,
    Step,
    Switch,
)
from koopman_graph.spectrum_types import KoopmanSpectrum

__all__ = [
    "DensityFitReport",
    "DensityFitWarning",
    "DensityGoodnessOfFit",
    "DensityModel",
    "misplaced_share",
]


#: Number of random signs with which the goodness of fit estimates sums over blocks, for
#: all snapshots together. Every snapshot gets at least two.
_PROBES = 16


class DensityFitWarning(UserWarning):
    """The counts do not settle the coefficients of a density model."""


@dataclass(frozen=True)
class DensityFitReport:
    """Result of :meth:`~koopman_graph.density.DensityModel.fit`.

    Attributes
    ----------
    names : tuple of str
        Learned coefficients.
    coefficients : dict of str to float
        Their values.
    standard_errors : dict of str to float
        Uncertainty of each value from the limited number of individuals; ``inf`` if the
        counts say nothing about it. It assumes that individuals move independently and
        that the terms are right, and leaves out the effect of the grid. For a value
        near zero it says how large the value could be. All are ``inf`` if the search
        stopped because the motion became too fast.
    grid_shifts : dict of str to float
        How much each value is likely to change on a grid with half as wide cells. If
        that is many standard errors, the grid and not the number of individuals limits
        the accuracy. NaN if it was not computed.
    covariance : Tensor
        Covariance matrix of the coefficients, in the order of ``names``.
    log_likelihood : float
        Average log-probability of one counted individual. Higher is better.
    iterations : int
        Number of iterations.
    converged : bool
        Whether the search ended at a maximum.
    undetermined : tuple of str
        Coefficients that the counts cannot tell, alone or in combination.
    """

    names: tuple[str, ...]
    coefficients: dict[str, float]
    standard_errors: dict[str, float]
    grid_shifts: dict[str, float]
    covariance: Tensor
    log_likelihood: float
    iterations: int
    converged: bool
    undetermined: tuple[str, ...]

    def __str__(self) -> str:
        """Format the coefficients as a table.

        Returns
        -------
        str
            One line per coefficient.
        """
        width = max((len(name) for name in self.names), default=0)
        lines = [
            f"{name:<{width}}  {self.coefficients[name]:.4g} "
            f"+/- {self.standard_errors[name]:.2g} "
            f"({self.grid_shifts[name]:+.2g} with half as wide cells)"
            for name in self.names
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class DensityGoodnessOfFit:
    """Comparison of counts with their forecast.

    Attributes
    ----------
    ratio : float
        Chi-square of all snapshots, divided by the value that chance alone leads to.
        Near 1 if the model is right; larger if the counts differ from the forecast by
        more than chance. With ``expected.sum()`` near 30, chance alone moves it by
        about 0.3.
    grid_ratio : float
        Estimate of the part of the ratio beyond 1 that comes from the blur of the grid,
        right to about a factor of two. It follows from a forecast with half as wide
        cells, which have half of the blur. If it is most of the excess, use narrower
        cells before you doubt the terms. NaN if it was not computed.
    ratios : Tensor
        The same for each snapshot after the first; NaN if nothing can be compared.
    chi_square : Tensor
        Chi-square of each snapshot.
    expected : Tensor
        Its mean if the model is right.
    """

    ratio: float
    grid_ratio: float
    ratios: Tensor
    chi_square: Tensor
    expected: Tensor


class DensityModel:
    """Forecast where individuals are, as a density over a grid.

    You describe the motion of one individual by :class:`Drift`, :class:`Diffusion`, and
    :class:`Switch` terms with unknown coefficients. If individuals do not influence
    each other, the density of many obeys a linear equation, however irregular the paths
    are. The model builds its operator on any :class:`DensityGrid`, learns the
    coefficients from counts per cell, and forecasts. Nobody needs to be tracked.

    The coefficients belong to the motion and not to the grid, so a model learned on one
    map applies to another. The operator is the Perron-Frobenius operator of the motion.
    Its transpose, the Koopman operator, answers questions about the future of a single
    individual; see :meth:`expected_value` and :meth:`arrival_probability`.

    Parameters
    ----------
    terms : sequence of Drift, Diffusion, or Switch
        Parts of the motion.
    coefficients : mapping of str to float or None, optional
        Values of the named coefficients, if they are known. Default is ``None``, and
        :meth:`fit` learns them.
    background : float, optional
        Share of counts that may be anywhere, for example by mistake, between 0 and 1.
        It keeps a single individual in an impossible place from ruling out every
        model. Default is ``1e-6``.

    Attributes
    ----------
    terms : tuple of Drift, Diffusion, or Switch
        Parts of the motion.
    coefficients : dict of str to float
        Values of the named coefficients. Empty before :meth:`fit` if none were given.
    report : DensityFitReport or None
        Result of the last fit.

    Notes
    -----
    Everything is computed in double precision on the CPU. The cost of a forecast grows
    with the number of cells and with the number of cells that an individual can cross
    in the given time, not with the number of individuals.

    The grid blurs motion that is steady over many cells. :meth:`grid_blur` says by how
    much, and the report of a fit how far this moves the coefficients.

    Examples
    --------
    Particles drift to the right and diffuse. Learn both rates from counts:

    >>> import torch
    >>> from koopman_graph.density import (
    ...     DensityAxis, DensityGrid, DensityModel, DensityRecording, Diffusion, Drift
    ... )
    >>> times = torch.linspace(0, 1, 11, dtype=torch.float64)
    >>> generator = torch.Generator().manual_seed(0)
    >>> steps = 0.05 + 0.02**0.5 * 0.1**0.5 * torch.randn(10, 5000, generator=generator)
    >>> begin = 1 + torch.rand(5000, generator=generator)
    >>> paths = begin + torch.cat([torch.zeros(1, 5000), steps.cumsum(0)])
    >>> grid = DensityGrid([DensityAxis("x", 120, 0, 6)])
    >>> recording = DensityRecording(grid.count({"x": paths}), times, grid)
    >>> model = DensityModel([Drift("x", "velocity"), Diffusion("x", "diffusivity")])
    >>> fitted = model.fit(recording).coefficients
    >>> abs(fitted["velocity"] - 0.5) < 0.01, abs(fitted["diffusivity"] - 0.01) < 0.002
    (True, True)
    """

    def __init__(
        self,
        terms: Sequence[DensityTerm],
        *,
        coefficients: Mapping[str, float] | None = None,
        background: float = 1e-6,
    ) -> None:
        """Check and store the terms.

        Parameters
        ----------
        terms : sequence of Drift, Diffusion, or Switch
            Parts of the motion.
        coefficients : mapping of str to float or None, optional
            Values of the named coefficients.
        background : float, optional
            Share of counts that may be anywhere.

        Raises
        ------
        TypeError
            If an entry is not a term.
        ValueError
            If there are no terms, one name is used for a drift and for another kind of
            term, a value is missing or invalid, or ``background`` is out of range.
        """
        self.terms = (
            (terms,) if isinstance(terms, Drift | Diffusion | Switch) else tuple(terms)
        )
        if not self.terms:
            raise ValueError("a density model needs at least one term")
        signs: dict[str, bool] = {}
        for term in self.terms:
            if not isinstance(term, Drift | Diffusion | Switch):
                msg = f"terms must be Drift, Diffusion, or Switch, got {term!r}"
                raise TypeError(msg)
            if isinstance(term.coefficient, str):
                positive = not isinstance(term, Drift)
                if signs.setdefault(term.coefficient, positive) != positive:
                    msg = (
                        f"{term.coefficient!r} names a drift, which may be negative, "
                        "and another term, which may not; use two names"
                    )
                    raise ValueError(msg)
        if not 0 < background < 1:
            raise ValueError(f"background must be between 0 and 1, got {background}")
        self._names = tuple(signs)
        self._positive = torch.tensor(list(signs.values()), dtype=torch.bool)
        self.background = float(background)
        self.coefficients: dict[str, float] = {}
        self.report: DensityFitReport | None = None
        if coefficients is not None:
            self.coefficients = self._checked(coefficients, complete=True)

    def __repr__(self) -> str:
        """Describe the model.

        Returns
        -------
        str
            Terms and coefficients.
        """
        kinds = ", ".join(
            f"{type(term).__name__}({term.axis!r}, {term.coefficient!r})"
            for term in self.terms
        )
        values = ", ".join(f"{k}={v:.4g}" for k, v in self.coefficients.items())
        unknown = "not fitted" if self._names else "all coefficients known"
        return f"DensityModel([{kinds}]; {values or unknown})"

    # -- learning ---------------------------------------------------------------------

    def fit(
        self,
        recordings: DensityRecording | Sequence[DensityRecording],
        *,
        initial: Mapping[str, float] | None = None,
        max_iterations: int = 100,
        tolerance: float = 1e-3,
        check_grid: bool = True,
    ) -> DensityModel:
        """Learn the named coefficients from counts.

        Finds the coefficients under which the counts of all snapshots are most likely,
        given the first snapshot of each recording. The whole recording is forecast from
        its start, because over a single short step the blur of the cells looks like
        motion.

        Parameters
        ----------
        recordings : DensityRecording or sequence of DensityRecording
            Counts. The recordings may come from different maps.
        initial : mapping of str to float or None, optional
            First guesses. For names left out, a search over scales and signs finds a
            start, first for the early snapshots and then for all. Give one if the
            counts allow several answers. For example, walking forward and walking
            backward with a hidden heading look the same. The result of a coarser grid
            is a good first guess for a fine one, and saves time. Default is ``None``.
        max_iterations : int, optional
            Largest number of iterations. Default is ``100``.
        tolerance : float, optional
            The search ends when the remaining step is smaller than this fraction of the
            statistical uncertainty. Default is ``1e-3``.
        check_grid : bool, optional
            Whether to estimate how the coefficients would change with half as wide
            cells. That takes one forecast with such cells along every axis with
            distances. Default is ``True``.

        Returns
        -------
        DensityModel
            The model itself. :attr:`report` holds standard errors.

        Raises
        ------
        ValueError
            If there is nothing to learn or no counts after the first snapshot.

        Warns
        -----
        DensityFitWarning
            If the search did not converge or the counts leave a coefficient open.
        """
        if isinstance(recordings, DensityRecording):
            recordings = [recordings]
        recordings = self._check_recordings(recordings)
        if not recordings:
            raise ValueError("fit needs at least one recording")
        if not self._names:
            raise ValueError("every coefficient is known, so there is nothing to fit")
        recordings = [one for one in recordings if one.durations]
        counted = sum(one.informative for one in recordings)
        if counted == 0:
            raise ValueError("there are no counts after the first snapshot")
        prepared = self._prepare(recordings)
        scale = self._typical(prepared)
        first = self._checked(initial or {}, complete=False)
        guess = {name: first.get(name, scale[name]) for name in self._names}
        power = {Drift: 1.0, Diffusion: 2.0, Switch: 0.0}
        powers = {term.coefficient: power[type(term)] for term in self.terms}
        sizes = torch.tensor([scale[n] for n in self._names], dtype=torch.float64)
        solution = Search(
            prepared,
            self._parameters(guess),
            self._positive,
            torch.tensor([name not in first for name in self._names]),
            torch.tensor([powers[n] for n in self._names], dtype=torch.float64),
            sizes,
            self.background,
            max_iterations,
            tolerance,
        ).run()
        self._finish(prepared, solution, sizes, counted, check_grid, max_iterations)
        return self

    def log_likelihood(self, recording: DensityRecording) -> float:
        """Return the average log-probability of one individual counted after the start.

        Compare models on a recording that none of them was fitted to. The higher value
        forecasts better. With very many individuals, small differences may come from
        the grid, whose blur changes a little with the coefficients.

        Parameters
        ----------
        recording : DensityRecording
            Counts.

        Returns
        -------
        float
            Natural logarithm.

        Raises
        ------
        ValueError
            If there are no counts after the first snapshot.
        """
        self._check_recordings([recording])
        counted = recording.informative
        if counted == 0:
            raise ValueError("there are no counts after the first snapshot")
        value = evaluate(
            self._prepare([recording]),
            self._parameters(self._values()),
            self.background,
            slopes=False,
        ).value
        return value / counted

    def goodness_of_fit(
        self,
        recording: DensityRecording,
        *,
        blocks: int = 8,
        minimum: float = 5.0,
        check_grid: bool = True,
    ) -> DensityGoodnessOfFit:
        """Compare counts with their forecast by a chi-square statistic.

        The cells are merged into blocks. If the model is right, the squared differences
        have a known mean: it is smaller if the start of everybody was counted, and
        larger if only a part of them was. The ratio compares the two. Missing terms and
        wrong fields raise it, and so do individuals that move in groups. With very many
        individuals the blur of the grid raises it, too. Use a recording that the model
        was not fitted to, if there is one.

        Parameters
        ----------
        recording : DensityRecording
            Counts.
        blocks : int, optional
            Cells are merged into at most this many blocks along every observed axis
            that has distances. Default is ``8``.
        minimum : float, optional
            Blocks where fewer individuals are expected are merged into one. Default is
            ``5.0``.
        check_grid : bool, optional
            Whether to estimate the effect of the grid from one forecast with half as
            wide cells. Default is ``True``.

        Returns
        -------
        DensityGoodnessOfFit
            The ratio, in total and per snapshot.

        Raises
        ------
        ValueError
            If ``blocks`` or ``minimum`` is not positive.
        """
        self._check_recordings([recording])
        if blocks < 1 or minimum <= 0:
            raise ValueError("blocks and minimum must be positive")
        prepared = self._prepare([recording])[0]
        parameters = self._parameters(self._values())
        block = self._blocks(recording, int(blocks))
        # Those who are not in a watched cell are a block of their own.
        block = torch.cat([block, block.max(dim=0, keepdim=True).values + 1])
        size = int(block[-1]) + 1
        start = recording.start.reshape(-1)
        steps = list(zip(prepared.structures, recording.durations, strict=False))
        forecasts, seen = self._shares(prepared, parameters)
        better = forecasts
        if check_grid:
            halved = self._prepare([recording.halved()])[0]
            better, _ = self._shares(halved, parameters)
        population, detected = detection(recording, seen)
        counted = recording._counted_start
        # Overlooked individuals make the start uncertain; see score_covariance.
        factor = 1 / max(detected[0], 1e-3) - 2 if counted else 0.0
        made = {id(one): Propagator(one, parameters) for one in prepared.distinct()}
        statistics, means, from_grid = [], [], 0.0
        for index, share in enumerate(forecasts):
            view = recording.view(index + 1)
            counts = view.counts
            total = float(counts.sum())
            group, expected = self._merge(block, share * total, size, minimum)
            zeros = torch.zeros(len(expected), dtype=torch.float64)
            found = zeros.index_add(0, group, counts)
            weight = 1 / expected.clamp(min=1.0)
            moved = 2 * zeros.index_add(0, group, (better[index] - share) * total)
            size_of_block = torch.maximum(expected, expected + moved).clamp(min=1.0)
            from_grid += float((moved.square() / size_of_block).sum())
            statistics.append(float((weight * (found - expected).square()).sum()))
            mean = expected * (1 - expected / max(total, 1.0))
            means.append(float((weight * mean).sum()))
            if factor == 0 or total == 0 or len(expected) < 2:
                continue
            # The mean of (h @ z)**2 over random signs z is the sum over the blocks of
            # h**2, where h is the chance to end in a block, for every start.
            count = len(expected)
            probes = max(2, math.ceil(_PROBES / len(forecasts)))
            signs = math.sqrt(probes) * torch.eye(count, dtype=torch.float64)
            if count > probes:
                generator = torch.Generator().manual_seed(index)
                signs = torch.randint(0, 2, (probes, count), generator=generator)
                signs = (2.0 * signs - 1).double()
            spread = 0.0
            for row in signs:
                contrast = row * weight.sqrt()
                values = contrast[group] - float(contrast @ expected) / total
                values = (values * view.watched)[view.cells.index]
                for structure, duration in reversed(steps[: index + 1]):
                    values = made[id(structure)].functions(values, duration)
                mass = recording._cells.total(start)
                mean = recording._cells.total(start * values)
                spread += float((mean.square() / mass.clamp(min=1e-300)).sum())
            spread = spread / probes
            means[-1] += factor * population * detected[index + 1] ** 2 * spread
            means[-1] = max(means[-1], 0.0)
        chi_square = torch.tensor(statistics, dtype=torch.float64)
        expected = torch.tensor(means, dtype=torch.float64)
        total = float(expected.sum())
        ratio = float(chi_square.sum()) / total if total > 0 else math.nan
        grid_ratio = math.nan
        if total > 0:
            grid_ratio = min(from_grid / total, max(ratio - 1.0, 0.0))
        return DensityGoodnessOfFit(
            ratio=ratio,
            grid_ratio=grid_ratio if check_grid else math.nan,
            ratios=chi_square / torch.where(expected > 0, expected, math.nan),
            chi_square=chi_square,
            expected=expected,
        )

    def _shares(
        self, prepared: Prepared, parameters: Tensor
    ) -> tuple[list[Tensor], list[float]]:
        """Forecast the shares of a recording.

        Parameters
        ----------
        prepared : Prepared
            The recording.
        parameters : Tensor
            Drift coefficients, and logarithms of the others.

        Returns
        -------
        tuple
            Expected share of every observed cell for each snapshot after the first, and
            the share of individuals in watched cells for all snapshots.
        """
        recording = prepared.recording
        window = prepared.window(parameters)
        course = Course(parameters, window, recording.start.reshape(-1))
        forecasts, seen = [], [seen_share(recording, 0, recording.start.reshape(-1))]
        for index, structure in enumerate(
            prepared.structures[: len(recording.durations)]
        ):
            density, none = course.advance(structure, recording.durations[index])
            share, _ = probabilities(
                prepared, index + 1, density, none, self.background
            )
            seen.append(seen_share(recording, index + 1, density))
            forecasts.append(share)
        return forecasts, seen

    @staticmethod
    def _blocks(recording: DensityRecording, blocks: int) -> Tensor:
        """Divide the observed cells into blocks.

        Parameters
        ----------
        recording : DensityRecording
            The recording.
        blocks : int
            Largest number of blocks along an axis that has distances.

        Returns
        -------
        Tensor
            Number of the block of every observed cell.
        """
        shape = recording._cells.shape
        block, size = torch.zeros(shape, dtype=torch.long), 1
        for position, (names, cells) in enumerate(
            zip(recording._cells.names, shape, strict=True)
        ):
            whole = len(names) > 1 or recording.grids[0].axis(names[0]).labels
            merged = cells if whole else min(cells, blocks)
            along = torch.arange(cells) * merged // cells
            block = block * merged + along.reshape(
                [cells if other == position else 1 for other in range(len(shape))]
            )
            size *= merged
        return block.reshape(-1)

    @staticmethod
    def _merge(
        block: Tensor, share: Tensor, size: int, minimum: float
    ) -> tuple[Tensor, Tensor]:
        """Merge the blocks in which few individuals are expected.

        Parameters
        ----------
        block : Tensor
            Number of the block of every observed cell.
        share : Tensor
            Expected number of individuals in every observed cell.
        size : int
            Number of blocks.
        minimum : float
            Smallest expected number of a block of its own.

        Returns
        -------
        tuple of Tensor
            New number of the block of every observed cell, and the expected number of
            individuals in every new block.
        """
        expected = torch.zeros(size, dtype=torch.float64).index_add(0, block, share)
        large = expected >= minimum
        number = torch.where(large, large.cumsum(0) - 1, int(large.sum()))
        group = number[block]
        merged = torch.zeros(int(number.max()) + 1, dtype=torch.float64)
        return group, merged.index_add(0, group, share)

    # -- forecasting ------------------------------------------------------------------

    def predict(
        self,
        start: Tensor | DensityRecording,
        times: Sequence[float] | Tensor,
        grid: DensityGrid | Sequence[DensityGrid] | None = None,
    ) -> Tensor:
        """Forecast a density.

        Parameters
        ----------
        start : Tensor or DensityRecording
            Density at the first time, with the shape of the grid, or a recording whose
            start is used. A forecast keeps its total, which is scaled to 1.
        times : sequence of float or Tensor
            Times of the forecast. The first one is the time of ``start``; for a
            recording, that is the time of its first snapshot.
        grid : DensityGrid or sequence of DensityGrid or None, optional
            The grid, or one per interval between the times if the surroundings change.
            Default is ``None``, for the grid of a recording.

        Returns
        -------
        Tensor
            Densities ``(times, *grid shape)``. Use
            :meth:`~koopman_graph.density.DensityGrid.observe` to sum over axes.

        Raises
        ------
        ValueError
            If the start does not fit the grid or the times, or the grid is missing.
        """
        moments = check_times(times, minimum=1)
        if isinstance(start, DensityRecording):
            begin = float(start.times[0])
            spans = [float(one[-1] - one[0]) for one in (moments, start.times)]
            allowed = 1e-6 * max(spans) + 1e-12 * abs(begin)
            if abs(float(moments[0]) - begin) > allowed:
                msg = (
                    f"the recording starts at time {begin:.12g}, so times must begin "
                    f"with it, got {float(moments[0]):.12g}. To forecast from a later "
                    "snapshot, make a DensityRecording of that snapshot alone"
                )
                raise ValueError(msg)
            if grid is None:
                grid = start.grids[0]
                if any(other is not grid for other in start.grids):
                    raise ValueError("the grid of the recording changes; pass grid")
            start = start.start
        elif grid is None:
            raise ValueError("predict needs the grid of the density")
        grids = expand_grids(grid, len(moments) - 1)
        density = check_density(start, grids[0], "start").reshape(-1)
        durations = intervals(moments)
        parameters = self._parameters(self._values())
        structures = self._structures(grids)
        made = {id(one): Propagator(one, parameters) for one in structures}
        self._warn_if_slow([made[id(one)] for one in structures], durations)
        distinct = list({id(one): one for one in structures}.values())
        window = longest_window(distinct, parameters)
        course, result = Course(parameters, window, density), [density]
        for structure, duration in zip(structures, durations, strict=False):
            result.append(course.advance(structure, duration)[0])
        return torch.stack(result).reshape(len(moments), *grids[0].shape)

    def expected_value(
        self,
        function: FieldLike,
        elapsed: Sequence[float] | Tensor,
        grid: DensityGrid,
    ) -> Tensor:
        """Return the mean of a function of the state after some time, for every start.

        This applies the Koopman operator of the motion to the function. One call
        answers the question for all starting cells at once.

        Parameters
        ----------
        function : field
            Function of the state, given like a field of the grid.
        elapsed : sequence of float or Tensor
            Time spans, not negative and increasing.
        grid : DensityGrid
            The grid.

        Returns
        -------
        Tensor
            Means ``(times, *grid shape)`` by starting cell; NaN in blocked cells.
        """
        values = self._one(grid).evaluate(function, "function")
        values = torch.where(grid.free, values, 0.0).reshape(-1)
        return self._backward(values, elapsed, grid, absorbing=None)

    def arrival_probability(
        self,
        goal: FieldLike,
        elapsed: Sequence[float] | Tensor,
        grid: DensityGrid,
    ) -> Tensor:
        """Return the chance to have reached a goal within some time, for every start.

        Individuals that pass through the goal and leave it again count as arrived.

        Parameters
        ----------
        goal : field
            Cells to reach, given like a field of the grid; nonzero means goal.
        elapsed : sequence of float or Tensor
            Time spans, not negative and increasing.
        grid : DensityGrid
            The grid.

        Returns
        -------
        Tensor
            Probabilities ``(times, *grid shape)`` by starting cell; NaN in blocked
            cells.

        Raises
        ------
        ValueError
            If the goal contains no free cell.
        """
        reached = self._goal(goal, self._one(grid))
        result = self._backward(reached.double(), elapsed, grid, absorbing=reached)
        # Taking turns between drift and chance may let it fall by a small amount.
        return result.clamp(max=1.0).cummax(dim=0).values

    def mean_arrival_time(self, goal: FieldLike, grid: DensityGrid) -> Tensor:
        """Return the mean time until a goal is reached, for every start.

        Requires SciPy.

        Parameters
        ----------
        goal : field
            Cells to reach, given like a field of the grid; nonzero means goal.
        grid : DensityGrid
            The grid.

        Returns
        -------
        Tensor
            Mean times with the shape of the grid. ``inf`` if an individual may never
            arrive, and NaN in blocked cells.

        Raises
        ------
        ValueError
            If the goal contains no free cell.
        ImportError
            If SciPy is not installed.
        """
        from koopman_graph.density._long_run import waiting_time

        reached = self._goal(goal, self._one(grid))
        free = grid.free.reshape(-1)
        stopping = self._propagator(grid, absorbing=reached)
        result = waiting_time(self._rates(grid), stopping, free, reached)
        return torch.where(free, result, torch.nan).reshape(grid.shape)

    # -- the operator -----------------------------------------------------------------

    def long_run(self, grid: DensityGrid, *, start: Tensor | None = None) -> Tensor:
        """Return the density after unlimited time.

        Requires SciPy.

        Parameters
        ----------
        grid : DensityGrid
            The grid.
        start : Tensor or None, optional
            Density at the beginning. Needed only if the long run depends on it, because
            there are separate places that nobody leaves again. Default is ``None``.

        Returns
        -------
        Tensor
            Density with the shape of the grid and total 1.

        Raises
        ------
        ValueError
            If the answer depends on the start and none is given.
        ImportError
            If SciPy is not installed.
        """
        from koopman_graph.density._long_run import settle

        if start is not None:
            start = check_density(start, self._one(grid), "start").reshape(-1)
        rates, propagator = self._rates(grid), self._propagator(grid)
        settled = settle(rates, propagator, grid.free.reshape(-1), start)
        return settled.reshape(grid.shape)

    def spectrum(self, grid: DensityGrid, *, num_modes: int = 6) -> KoopmanSpectrum:
        """Return the slow modes of the density on a grid.

        The first growth rate is 0 and belongs to the density in the long run. The
        others are negative: ``-1 / growth_rate`` is the time after which the mode has
        faded to a third. Requires SciPy.

        Parameters
        ----------
        grid : DensityGrid
            The grid.
        num_modes : int, optional
            Number of modes. A mode that rotates much faster than it fades may be left
            out. Default is ``6``.

        Returns
        -------
        KoopmanSpectrum
            Spectrum of the rate matrix, with one row of ``eigenvectors`` per cell of
            the flattened grid.

        Raises
        ------
        ValueError
            If ``num_modes`` is out of range.
        ImportError
            If SciPy is not installed.
        """
        from koopman_graph.density._long_run import slow_modes

        if num_modes < 1:
            raise ValueError(f"num_modes must be positive, got {num_modes}")
        rates, propagator = self._rates(grid), self._propagator(grid)
        return slow_modes(rates, propagator, grid.free.reshape(-1), num_modes)

    def rate_matrix(self, grid: DensityGrid) -> Tensor:
        """Return the matrix of rates between states.

        Entry ``(i, j)`` is the rate of moving from state ``i`` to state ``j`` of the
        flattened grid, and every row sums to zero. A density ``p`` obeys
        ``dp/dt = p @ Q``; in the convention of the library, the operator is ``Q.T``.
        Forecasts equal ``p @ matrix_exp(t * Q)`` unless drift is fast compared with
        diffusion. Then they are more accurate, because they move individuals over whole
        cells instead of at random times.

        Parameters
        ----------
        grid : DensityGrid
            The grid.

        Returns
        -------
        Tensor
            Sparse matrix ``(size, size)`` in coordinate format.
        """
        rates = self._rates(grid)
        moves = rates.moves
        diagonal = torch.arange(grid.size)
        rows = torch.cat([moves.source, diagonal])
        columns = torch.cat([moves.target, diagonal])
        values = torch.cat([rates.rate, -rates.leave])
        return torch.sparse_coo_tensor(
            torch.stack([rows, columns]),
            values,
            (grid.size, grid.size),
            check_invariants=False,
        ).coalesce()

    def grid_blur(
        self, grid: DensityGrid | Sequence[DensityGrid], density: Tensor | None = None
    ) -> dict[str, float]:
        """Return the diffusivity that the grid adds to the motion along each axis.

        Individuals that cross a part of a cell in a time step do so by chance, which
        spreads them as if they also diffused. Diffusion along the same axis is reduced
        to make up for it. This is what remains. Where chance also changes the velocity,
        as for a heading that wanders, the error of taking turns between the two is
        included. Compare the value with the diffusivity of your individuals, or with
        ``distance**2 / (2 * time)`` for the distances you care about.

        Parameters
        ----------
        grid : DensityGrid or sequence of DensityGrid
            The grid, or one per interval if the surroundings change. Then the steps
            have to suit all of them, and the result is their average.
        density : Tensor or None, optional
            Where individuals are, with the shape of the grid. Default is ``None``,
            which means evenly over all free cells.

        Returns
        -------
        dict of str to float
            Average, in squared axis units per unit time, for every axis with a drift or
            diffusion.

        Raises
        ------
        ValueError
            If no grid is given.
        """
        grids = [grid] if isinstance(grid, DensityGrid) else list(grid)
        if not grids:
            raise ValueError("grid_blur needs at least one grid")
        structures = self._structures([self._one(one) for one in grids])
        parameters = self._parameters(self._values())
        distinct = list({id(one): one for one in structures}.values())
        window = longest_window(distinct, parameters)
        step = Step(0.0)
        if math.isfinite(window.length):
            step = Step(window.length / distinct[0].table.cycle, window.rounding)
        blur = {id(one): one.table.blur(parameters, step) for one in distinct}
        result: dict[str, float] = {}
        for one, structure in zip(grids, structures, strict=True):
            where = one.free.to(torch.float64) if density is None else density
            weight = check_density(where, one, "density").reshape(-1)
            for axis, values in blur[id(structure)].items():
                share = float(values @ weight) / len(grids)
                result[axis] = result.get(axis, 0.0) + share
        return result

    # -- internals --------------------------------------------------------------------

    def _values(self) -> dict[str, float]:
        """Return the coefficients.

        Returns
        -------
        dict of str to float
            Value of every named coefficient.

        Raises
        ------
        RuntimeError
            If they are not known yet.
        """
        if self._names and not self.coefficients:
            msg = (
                "the coefficients are not known yet; call fit, or pass them as "
                "coefficients when you create the model"
            )
            raise RuntimeError(msg)
        return self._checked(self.coefficients, complete=True)

    def _checked(
        self, values: Mapping[str, float], *, complete: bool
    ) -> dict[str, float]:
        """Check values given by the user.

        Parameters
        ----------
        values : mapping of str to float
            Coefficients.
        complete : bool
            Whether all names must be present.

        Returns
        -------
        dict of str to float
            The values, in the order of the names.

        Raises
        ------
        ValueError
            If a name is unknown or missing, or a value is not allowed.
        """
        unknown = set(values) - set(self._names)
        missing = set(self._names) - set(values)
        if unknown or (complete and missing):
            msg = f"coefficients must be named {list(self._names)}, got {list(values)}"
            raise ValueError(msg)
        positive = dict(zip(self._names, self._positive.tolist(), strict=True))
        result = {}
        for name in self._names:
            if name in values:
                value = float(values[name])
                if not math.isfinite(value) or (positive[name] and value <= 0):
                    kind = "positive" if positive[name] else "finite"
                    msg = f"{name!r} must be {kind}, got {value}"
                    if value == 0:
                        msg += "; leave the term out, or give it the coefficient 0.0"
                    raise ValueError(msg)
                result[name] = value
        return result

    def _parameters(self, values: Mapping[str, float]) -> Tensor:
        """Convert coefficients to parameters.

        Parameters
        ----------
        values : mapping of str to float
            Coefficients.

        Returns
        -------
        Tensor
            Drift coefficients, and logarithms of the others.
        """
        raw = torch.tensor([values[name] for name in self._names], dtype=torch.float64)
        return torch.where(
            self._positive, torch.where(self._positive, raw, 1.0).log(), raw
        )

    def _structures(self, grids: Sequence[DensityGrid]) -> list[Structure]:
        """Evaluate the terms on grids, once for all grids that are alike.

        Parameters
        ----------
        grids : sequence of DensityGrid
            Grids with the same axes.

        Returns
        -------
        list of Structure
            Moves on every grid.
        """
        made: dict[int, Structure] = {}
        distinct: list[Structure] = []
        for grid in grids:
            if id(grid) in made:
                continue
            table = RateTable(self.terms, self._names, grid)
            alike = [one for one in distinct if one.table.equals(table)]
            if not alike:
                alike = [Structure(table, distinct[0] if distinct else None)]
                distinct += alike
            made[id(grid)] = alike[0]
        cycle = max(one.table.cycle for one in distinct)
        for one in distinct:
            one.table.cycle = cycle
        return [made[id(grid)] for grid in grids]

    def _rates(self, grid: DensityGrid) -> Rates:
        """Compute the rates of all moves on a grid.

        Parameters
        ----------
        grid : DensityGrid
            The grid.

        Returns
        -------
        Rates
            The rates.
        """
        table = RateTable(self.terms, self._names, self._one(grid))
        return Rates(Mesh(table.everything()), self._parameters(self._values()))

    def _propagator(
        self, grid: DensityGrid, *, absorbing: Tensor | None = None
    ) -> Propagator:
        """Prepare forecasts on a grid.

        Parameters
        ----------
        grid : DensityGrid
            The grid.
        absorbing : Tensor or None, optional
            States that nobody leaves. Default is ``None``.

        Returns
        -------
        Propagator
            The operator.
        """
        structure = self._structures([self._one(grid)])[0]
        parameters = self._parameters(self._values())
        return Propagator(structure, parameters, absorbing=absorbing)

    @staticmethod
    def _check_recordings(
        recordings: Sequence[DensityRecording],
    ) -> list[DensityRecording]:
        """Check the type of recordings.

        Parameters
        ----------
        recordings : sequence of DensityRecording
            The recordings.

        Returns
        -------
        list of DensityRecording
            The recordings.

        Raises
        ------
        TypeError
            If one is something else, for example a tensor of counts.
        """
        recordings = list(recordings)
        for one in recordings:
            if not isinstance(one, DensityRecording):
                msg = f"this needs a DensityRecording, got {type(one).__name__}"
                raise TypeError(msg)
        return recordings

    @staticmethod
    def _one(grid: DensityGrid) -> DensityGrid:
        """Check that a single grid was given.

        Parameters
        ----------
        grid : DensityGrid
            The grid.

        Returns
        -------
        DensityGrid
            The grid.

        Raises
        ------
        TypeError
            If it is something else, for example a list of grids.
        """
        if not isinstance(grid, DensityGrid):
            msg = f"this needs one DensityGrid, got {type(grid).__name__}"
            raise TypeError(msg)
        return grid

    def _prepare(self, recordings: Sequence[DensityRecording]) -> list[Prepared]:
        """Evaluate the terms on the grids of recordings.

        Parameters
        ----------
        recordings : sequence of DensityRecording
            The recordings.

        Returns
        -------
        list of Prepared
            Recordings with the moves on their grids.
        """
        result = []
        for recording in recordings:
            structures = self._structures(recording.grids)
            result.append(Prepared(recording, structures))
        return result

    def _typical(self, recordings: Sequence[Prepared]) -> dict[str, float]:
        """Return coefficients that move individuals by a tenth of an axis.

        Parameters
        ----------
        recordings : sequence of Prepared
            The recordings.

        Returns
        -------
        dict of str to float
            One positive value per name.
        """
        spans = [
            float(one.recording.times[-1] - one.recording.times[0])
            for one in recordings
        ]
        duration = sorted(spans)[len(spans) // 2]
        grids = {id(g): g for one in recordings for g in one.recording.grids}
        axes = recordings[0].recording.grids[0]
        found: dict[str, list[float]] = {name: [] for name in self._names}
        for term in self.terms:
            if not isinstance(term.coefficient, str):
                continue
            values = torch.cat(
                [one.evaluate(term.field)[one.free] for one in grids.values()]
            )
            size = float(values.square().mean().sqrt())
            if size == 0:
                continue
            axis = axes.axis(term.axis)
            distance = 0.1 * (axis.upper - axis.lower)
            if isinstance(term, Drift):
                typical = distance / duration
            elif isinstance(term, Diffusion):
                typical = distance**2 / (2 * duration)
            else:
                size = float(values[values > 0].mean())
                typical = 0.5 / duration
            found[term.coefficient].append(typical / size)
        return {
            name: math.exp(sum(map(math.log, values)) / len(values)) if values else 1.0
            for name, values in found.items()
        }

    def _finish(
        self,
        prepared: Sequence[Prepared],
        solution: Solution,
        scale: Tensor,
        counted: float,
        check_grid: bool,
        max_iterations: int,
    ) -> None:
        """Compute standard errors and store the result.

        Parameters
        ----------
        prepared : sequence of Prepared
            The recordings.
        solution : Solution
            Result of the search.
        scale : Tensor
            Typical size of each coefficient.
        counted : float
            Number of counts after the first snapshots.
        check_grid : bool
            Whether to compare with a finer grid.
        max_iterations : int
            Largest number of iterations.
        """
        covariance, inverse, open_ones = uncertainty(
            prepared, solution, self._positive, scale, self.background
        )
        shift = torch.full_like(solution.parameters, math.nan)
        if check_grid:
            halved = self._prepare([one.recording.halved() for one in prepared])
            shift = grid_shift(prepared, halved, solution, inverse, self.background)
        parameters = solution.parameters
        values = torch.where(self._positive, parameters.exp(), parameters)
        slope = torch.where(self._positive, values, 1.0)
        covariance = covariance * slope * slope.reshape(-1, 1)
        covariance[open_ones] = math.nan
        covariance[:, open_ones] = math.nan
        errors = covariance.diagonal().clamp(min=0).sqrt()
        errors = torch.where(open_ones | solution.runaway, math.inf, errors)
        for place in torch.nonzero(open_ones & self._positive).reshape(-1).tolist():
            typical = math.log(float(scale[place]))
            if float(parameters[place]) < typical:
                errors[place] = upper_error(
                    prepared, solution, place, typical, self.background
                )
        open_ones = open_ones & torch.isinf(errors)
        change = values * torch.expm1(shift.clamp(max=2.0))
        shift = torch.where(self._positive, change, shift)
        shift = torch.where(open_ones, math.nan, shift)
        undetermined = tuple(
            name
            for name, is_open in zip(self._names, open_ones.tolist(), strict=True)
            if is_open
        )
        self.coefficients = dict(zip(self._names, values.tolist(), strict=True))
        self.report = DensityFitReport(
            names=self._names,
            coefficients=dict(self.coefficients),
            standard_errors=dict(zip(self._names, errors.tolist(), strict=True)),
            grid_shifts=dict(zip(self._names, shift.tolist(), strict=True)),
            covariance=covariance,
            log_likelihood=solution.evaluation.value / counted,
            iterations=solution.iterations,
            converged=solution.converged,
            undetermined=undetermined,
        )
        spread_evenly = 0.0
        for one in prepared:
            recording = one.recording
            for snapshot in range(1, len(recording.times)):
                view = recording.view(snapshot)
                cells = max(int(view.watched.sum()), 1)
                spread_evenly -= float(view.counts.sum()) * math.log(cells)
        if solution.evaluation.value < spread_evenly:
            warnings.warn(
                "the forecast explains the counts worse than an even spread over all "
                "cells; the search is probably stuck, so pass other initial values",
                DensityFitWarning,
                stacklevel=3,
            )
        if undetermined:
            warnings.warn(
                f"the counts do not determine {', '.join(undetermined)}; "
                "fix a value, remove a term, or record other situations",
                DensityFitWarning,
                stacklevel=3,
            )
        if not solution.converged:
            reason = (
                "because it moves toward ever faster motion; maybe individuals spread "
                "evenly between two snapshots, the terms cannot explain the counts, or "
                "another start is needed"
                if solution.runaway
                else "without reaching a maximum"
            )
            advice = "Pass other initial values"
            if solution.iterations >= max_iterations:
                advice += ", or raise max_iterations"
            warnings.warn(
                f"the fit stopped after {solution.iterations} iterations {reason}. "
                f"{advice}",
                DensityFitWarning,
                stacklevel=3,
            )

    @staticmethod
    def _goal(goal: FieldLike, grid: DensityGrid) -> Tensor:
        """Return the cells of a goal.

        Parameters
        ----------
        goal : field
            Cells to reach.
        grid : DensityGrid
            The grid.

        Returns
        -------
        Tensor
            Boolean tensor ``(size,)``.

        Raises
        ------
        ValueError
            If it contains no free cell.
        """
        reached = ((grid.evaluate(goal, "goal") != 0) & grid.free).reshape(-1)
        if not bool(reached.any()):
            raise ValueError("the goal contains no free cell")
        return reached

    def _backward(
        self,
        values: Tensor,
        elapsed: Sequence[float] | Tensor,
        grid: DensityGrid,
        *,
        absorbing: Tensor | None,
    ) -> Tensor:
        """Propagate a function of the state.

        Parameters
        ----------
        values : Tensor
            Function ``(size,)``.
        elapsed : sequence of float or Tensor
            Time spans.
        grid : DensityGrid
            The grid.
        absorbing : Tensor or None
            States that nobody leaves.

        Returns
        -------
        Tensor
            Values ``(times, *grid shape)``; NaN in blocked cells.

        Raises
        ------
        ValueError
            If a time span is negative.
        """
        moments = check_times(elapsed, minimum=1)
        if float(moments[0]) < 0:
            raise ValueError("elapsed times must not be negative")
        propagator = self._propagator(grid, absorbing=absorbing)
        self._warn_if_slow([propagator], [float(moments[-1])])
        # The rest of the time windows comes first. Times with the same rest share the
        # full windows.
        started: list[tuple[float, int, Tensor]] = []
        result = []
        for duration in moments.tolist():
            count, rest = split(duration, propagator.longest)
            alike = [
                position
                for position, (other, _, _) in enumerate(started)
                if abs(other - rest) <= 1e-6 * duration
            ]
            if not alike:
                alike = [len(started)]
                started.append((rest, 0, propagator.run(values, rest, 1, "backward")))
            position = alike[0]
            done = started[position][1]
            current = propagator.run(
                started[position][2], propagator.longest, count - done, "backward"
            )
            started[position] = (rest, count, current)
            result.append(current)
        stacked = torch.stack(result).reshape(len(moments), *grid.shape)
        return torch.where(grid.free, stacked, torch.nan)

    @staticmethod
    def _warn_if_slow(
        propagators: Sequence[Propagator], durations: Sequence[float]
    ) -> None:
        """Warn before a forecast that takes long.

        Parameters
        ----------
        propagators : sequence of Propagator
            Rates for every interval.
        durations : sequence of float
            Length of every interval.
        """
        products = sum(
            propagator.products(duration)
            for propagator, duration in zip(propagators, durations, strict=False)
        )
        if products > SLOW_PRODUCTS:
            warnings.warn(
                f"this needs about {products:.0f} sparse products, because individuals "
                "cross that many cells; use wider cells, a shorter time, or long_run",
                UserWarning,
                stacklevel=3,
            )


def misplaced_share(first: Tensor, second: Tensor, *, dimensions: int) -> Tensor:
    """Return the share of individuals that two densities place differently.

    This is the total variation distance, half the sum of the absolute differences: the
    smallest share of individuals that has to be moved to turn one density into the
    other. It is 0 for equal densities and 1 for densities without common cells. Both
    are scaled to a total of 1, so counts are fine too.

    Parameters
    ----------
    first, second : Tensor
        Densities or counts whose last ``dimensions`` dimensions are the cells.
    dimensions : int
        Number of dimensions that are cells, for example 2 for a map.

    Returns
    -------
    Tensor
        Shares with the remaining dimensions.

    Raises
    ------
    ValueError
        If shapes do not match, a value is negative or not finite, or a density is zero.
    """
    pair = [as_double(values) for values in (first, second)]
    if dimensions < 1 or any(values.ndim < dimensions for values in pair):
        raise ValueError(f"densities need {dimensions} dimensions of cells, at least 1")
    if pair[0].shape[-dimensions:] != pair[1].shape[-dimensions:]:
        shapes = [tuple(values.shape) for values in pair]
        raise ValueError(f"densities must have the same cells, got shapes {shapes}")
    scaled = []
    for values in pair:
        flat = values.flatten(start_dim=values.ndim - dimensions)
        total = flat.sum(-1, keepdim=True)
        if not bool(torch.isfinite(flat).all()) or bool((flat < 0).any()):
            raise ValueError("densities must be finite and not negative")
        if not bool((total > 0).all()):
            raise ValueError("a density must not be zero everywhere")
        scaled.append(flat / total)
    return 0.5 * (scaled[0] - scaled[1]).abs().sum(-1)
