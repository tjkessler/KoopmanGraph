"""Likelihood of counts, its derivatives, and the search for its maximum.

Given where everybody started, the counts of one later snapshot follow a multinomial
distribution whose probabilities are the forecast density, summed over what was not
observed. The sum of these log-likelihoods over the snapshots is maximized. Snapshots of
the same individuals are not independent, which leaves the maximum unbiased for many
individuals but matters for its spread: the standard errors use the exact covariance of
the score of a moving individual (a sandwich estimator for a composite likelihood).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from koopman_graph.density._propagation import (
    Course,
    Propagator,
    Structure,
    Window,
    longest_window,
)
from koopman_graph.density.recording import DensityRecording

#: Largest change of the logarithm of a coefficient in one iteration.
_LOG_STEP = 1.0
#: How much larger than usual a coefficient may be before a forecast counts as too
#: expensive: ten times the distance by drift and by diffusion, whose coefficient grows
#: with the square, and twenty times the rate of a change of category.
_FARTHEST, _FASTEST = 10.0, 20.0
#: Largest factor that a short interval between snapshots may add to that.
_HASTIEST = 1000.0
#: Number of sparse products per forecast that is always acceptable.
_CHEAP = 1e3
#: How often the search may continue with other time steps after it has settled, and how
#: far they may be from the suitable ones in the end.
_RENEWALS, _SETTLED = 8, 1e-3
#: Iterations with which the search tries the opposite sign of a drift.
_SECOND_LOOK = 10
#: Gain in log-likelihood that says nothing, and after how many such steps to stop.
_STALLED, _PATIENCE = 1e-2, 3
#: Remaining step, in units of the uncertainty, that is close to the maximum then.
_NEAR = 0.3
#: Iterations and remaining step, in units of the uncertainty, for a part of the times.
_ROUGH_ITERATIONS, _ROUGH = 6, 1.0
#: Relative speeds of the first guesses, and how many different results to pursue.
_PACES, _STARTS = (0.1, 1.0), 2
#: First guesses for all snapshots at once, if the result misses the counts by more than
#: this, as an average log-likelihood per individual.
_MORE_PACES, _MISFIT = (0.03, 0.3, 3.0), 0.005
#: Difference in log-likelihood below which two results count as the same.
_SAME = 1.0
#: How far a first guess may be from the typical size of a coefficient, as a factor.
_ROOM = 10.0
#: Share of individuals that may be anywhere while the search looks around. Then a guess
#: that explains most of them beats one that explains none.
_TOLERANT = 0.05
#: A coefficient is suspicious if it is this many times smaller or larger than typical,
#: and open if its uncertainty is this many times as large as itself.
_EXTREME, _VAGUE = 300.0, 3.0


@dataclass
class Prepared:
    """A recording with the moves on its grids.

    Attributes
    ----------
    recording : DensityRecording
        The recording.
    structures : list of Structure
        Moves for every interval.
    """

    recording: DensityRecording
    structures: list[Structure]

    def distinct(self) -> list[Structure]:
        """Return every structure once.

        Returns
        -------
        list of Structure
            The structures.
        """
        return list({id(one): one for one in self.structures}.values())

    def reach(self, parameters: Tensor) -> float:
        """Return how far drift carries individuals between two snapshots.

        Parameters
        ----------
        parameters : Tensor
            Drift coefficients, and logarithms of the others.

        Returns
        -------
        float
            Largest share of an axis, for the two snapshots that are closest in time.
        """
        shortest = min(self.recording.durations)
        return shortest * max(one.table.reach(parameters) for one in self.distinct())

    def window(self, parameters: Tensor) -> Window:
        """Return the time window that suits the whole recording.

        Parameters
        ----------
        parameters : Tensor
            Drift coefficients, and logarithms of the others.

        Returns
        -------
        Window
            The window.
        """
        return longest_window(self.distinct(), parameters)

    def cost(self, parameters: Tensor, snapshots: int | None = None) -> float:
        """Return the cost of one forecast.

        Parameters
        ----------
        parameters : Tensor
            Drift coefficients, and logarithms of the others.
        snapshots : int or None, optional
            Number of snapshots to forecast. Default is ``None``, for all.

        Returns
        -------
        float
            Approximate number of sparse products.
        """
        made = {id(one): Propagator(one, parameters) for one in self.distinct()}
        return sum(
            made[id(structure)].products(duration)
            for structure, duration in zip(
                self.structures[:snapshots],
                self.recording.durations[:snapshots],
                strict=True,
            )
        )


def _windows(recordings: Sequence[Prepared], parameters: Tensor) -> list[Window]:
    """Return the time window that suits every recording.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.

    Returns
    -------
    list of Window
        The windows.
    """
    return [prepared.window(parameters) for prepared in recordings]


def _alike(
    windows: list[Window], suitable: list[Window], shorter: float, longer: float
) -> bool:
    """Return whether time windows are close to the suitable ones.

    Parameters
    ----------
    windows, suitable : list of Window
        The windows.
    shorter, longer : float
        Limits for the length, relative to the suitable one.

    Returns
    -------
    bool
        Whether all are.
    """
    return all(
        one.length == other.length
        or shorter * other.length <= one.length <= longer * other.length < math.inf
        for one, other in zip(windows, suitable, strict=True)
    )


def probabilities(
    prepared: Prepared,
    snapshot: int,
    density: Tensor,
    slopes: Tensor,
    background: float,
) -> tuple[Tensor, Tensor]:
    """Return the probability of being counted in every group, given being counted.

    Parameters
    ----------
    prepared : Prepared
        The recording.
    snapshot : int
        Position of the snapshot, from 1.
    density : Tensor
        Forecast density ``(size,)``.
    slopes : Tensor
        Its derivatives ``(k, size)``.
    background : float
        Share of counts spread evenly over all watched cells.

    Returns
    -------
    tuple of Tensor
        Probabilities ``(groups,)`` and derivatives ``(groups, k)``; zero in groups that
        were not watched.
    """
    view = prepared.recording.view(snapshot)
    watched = view.watched
    share = view.cells.total(density) * watched
    slope = view.cells.total(slopes.T) * watched.reshape(-1, 1)
    seen = share.sum().clamp(min=1e-300)
    slope = (slope - share.reshape(-1, 1) * slope.sum(0) / seen) / seen
    share = share / seen
    even = watched / watched.sum().clamp(min=1)
    return (1 - background) * share + background * even, (1 - background) * slope


@dataclass
class Evaluation:
    """The fit at one set of parameters.

    Attributes
    ----------
    value : float
        Log-likelihood of all counts.
    score : Tensor
        Its derivatives ``(k,)``.
    information : Tensor
        Expected negative second derivatives ``(k, k)``.
    """

    value: float
    score: Tensor
    information: Tensor


def evaluate(
    recordings: Sequence[Prepared],
    parameters: Tensor,
    background: float,
    *,
    slopes: bool = True,
    windows: list[Window] | None = None,
    snapshots: int | None = None,
) -> Evaluation:
    """Compute the log-likelihood and its derivatives.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    background : float
        Share of counts spread evenly over all watched cells.
    slopes : bool, optional
        Whether derivatives are needed. Default is ``True``.
    windows : list of Window or None, optional
        Time window for every recording. Default is ``None``, for the longest that suits
        the parameters.
    snapshots : int or None, optional
        Number of snapshots after the first that count. Default is ``None``, for all.

    Returns
    -------
    Evaluation
        The result. Without derivatives, score and information are zero.
    """
    count = len(parameters)
    result = Evaluation(
        0.0,
        torch.zeros(count, dtype=torch.float64),
        torch.zeros((count, count), dtype=torch.float64),
    )
    for number, prepared in enumerate(recordings):
        recording = prepared.recording
        window = prepared.window(parameters) if windows is None else windows[number]
        course = Course(parameters, window, recording.start.reshape(-1), slopes=slopes)
        for index, structure in enumerate(prepared.structures[:snapshots]):
            density, slope = course.advance(structure, recording.durations[index])
            counts = recording.view(index + 1).counts
            total = float(counts.sum())
            if total == 0:
                continue
            share, share_slope = probabilities(
                prepared, index + 1, density, slope, background
            )
            result.value += float(torch.xlogy(counts, share).sum())
            present = share > 0
            share, share_slope = share[present], share_slope[present]
            counts = counts[present]
            if slopes:
                relative = share_slope / share.reshape(-1, 1)
                result.score += relative.T @ counts
                result.information += total * share_slope.T @ relative
    return result


def seen_share(recording: DensityRecording, snapshot: int, density: Tensor) -> float:
    """Return the share of the individuals in cells that somebody watched.

    Parameters
    ----------
    recording : DensityRecording
        The recording.
    snapshot : int
        Position of the snapshot.
    density : Tensor
        Density ``(size,)`` at that time.

    Returns
    -------
    float
        The share.
    """
    view = recording.view(snapshot)
    return float((view.cells.total(density) * view.watched)[:-1].sum())


def detection(
    recording: DensityRecording, seen: list[float]
) -> tuple[float, list[float]]:
    """Estimate how many individuals there are, and what share of them is counted.

    If nobody is overlooked, the total can only vary because individuals go to places
    that are not watched. If it varies more, some were overlooked by chance.

    Parameters
    ----------
    recording : DensityRecording
        The recording.
    seen : list of float
        Forecast share of the individuals in watched cells, for every snapshot.

    Returns
    -------
    tuple
        Number of individuals, and for every snapshot the probability that one in a
        watched cell is counted.
    """
    if recording.complete and recording.population is not None:
        return recording.population, [1.0] * len(seen)
    totals = recording.totals.tolist()
    pairs = [(n, max(w, 1e-12)) for n, w in zip(totals, seen, strict=True) if n > 0]
    watched = sum(w for _, w in pairs)
    counted = sum(n for n, _ in pairs) / watched  # individuals times probability
    population = recording.population
    if population is None:
        share = 1.0
        if len(pairs) > 1:
            excess = sum((n - counted * w) ** 2 for n, w in pairs) / (counted * watched)
            excess *= len(pairs) / (len(pairs) - 1)
            share = (1 - excess) * len(pairs) / watched
        population = max(
            counted / min(max(share, 0.05), 1.0), *(n / w for n, w in pairs)
        )
    return population, [
        min(n / (population * max(w, 1e-12)), 1.0)
        for n, w in zip(totals, seen, strict=True)
    ]


def score_covariance(
    recordings: Sequence[Prepared], parameters: Tensor, background: float
) -> Tensor:
    """Return the covariance of the score when each individual is counted repeatedly.

    One individual contributes the sum of ``g_t(X_t)`` over the snapshots in which it is
    counted, where ``g_t`` is the derivative of the log-probability of its cell. The
    variance of that sum follows from the chain itself: going back in time, ``h_t`` is
    the expected later contribution given the state at time ``t``.

    The start is taken from the first counts. If they show everybody, only the spread
    around the known starting cells matters. If they show a share ``d`` of the
    individuals, they are a sample of the starting cells, and its error adds up. Both
    cases follow from the factor ``1 / d - 2`` for the variance between starting cells.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    background : float
        Share of counts spread evenly over all watched cells.

    Returns
    -------
    Tensor
        Covariance matrix ``(k, k)``.
    """
    count = len(parameters)
    covariance = torch.zeros((count, count), dtype=torch.float64)
    for prepared in recordings:
        recording = prepared.recording
        durations = recording.durations
        if not durations:
            continue
        window = prepared.window(parameters)
        course = Course(parameters, window, recording.start.reshape(-1), slopes=True)
        densities, contributions = [], []
        seen = [seen_share(recording, 0, recording.start.reshape(-1))]
        for index, structure in enumerate(prepared.structures):
            density, slope = course.advance(structure, durations[index])
            share, share_slope = probabilities(
                prepared, index + 1, density, slope, background
            )
            relative = share_slope / torch.where(share > 0, share, 1.0).reshape(-1, 1)
            densities.append(density)
            contributions.append(relative)
            seen.append(seen_share(recording, index + 1, density))
        population, detected = detection(recording, seen)
        made = {id(one): Propagator(one, parameters) for one in prepared.distinct()}
        later = torch.zeros((recording.grids[0].size, count), dtype=torch.float64)
        for index in range(len(durations) - 1, -1, -1):
            probability = detected[index + 1]
            now = contributions[index][recording.view(index + 1).cells.index]
            weighted = densities[index].reshape(-1, 1) * now
            cross = probability * weighted.T @ later
            covariance += population * (
                probability * weighted.T @ now + cross + cross.T
            )
            total = probability * now + later
            propagator = made[id(prepared.structures[index])]
            later = torch.stack(
                [propagator.functions(column, durations[index]) for column in total.T],
                dim=1,
            )
        if recording._counted_start:
            start = recording.start.reshape(-1)
            share = recording._cells.total(start)
            mean = recording._cells.total(start.reshape(-1, 1) * later)
            scaled = mean / torch.where(share > 0, share, 1.0).reshape(-1, 1)
            factor = 1 / max(detected[0], 1e-3) - 2
            covariance += factor * population * mean.T @ scaled
    return 0.5 * (covariance + covariance.T)


def scaled_information(
    information: Tensor, size: Tensor, counted: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Bring the information matrix to a form without units.

    Parameters
    ----------
    information : Tensor
        Expected negative second derivatives ``(k, k)``.
    size : Tensor
        Change of each parameter that counts as large.
    counted : float
        Number of counts.

    Returns
    -------
    tuple of Tensor
        Matrix with ones on the diagonal, the factors that were divided out, and which
        parameters influence the counts at all. The rows of the others are zero.
    """
    diagonal = information.diagonal()
    active = diagonal * size.square() > 1e-12 * counted
    root = torch.where(active, diagonal, 1.0).sqrt()
    scaled = information / root / root.reshape(-1, 1)
    return scaled * active * active.reshape(-1, 1), root, active


@dataclass
class Solution:
    """Result of the search.

    Attributes
    ----------
    parameters : Tensor
        Best parameters.
    evaluation : Evaluation
        The fit there.
    iterations : int
        Number of iterations.
    converged : bool
        Whether the last step was negligible compared with the uncertainty.
    runaway : bool
        Whether the search ended because forecasts became too expensive.
    """

    parameters: Tensor
    evaluation: Evaluation
    iterations: int
    converged: bool
    runaway: bool = False


def _cost(
    recordings: Sequence[Prepared], parameters: Tensor, snapshots: int | None = None
) -> float:
    """Return the cost of one forecast of all recordings.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    parameters : Tensor
        Drift coefficients, and logarithms of the others.
    snapshots : int or None, optional
        Number of snapshots to forecast. Default is ``None``, for all.

    Returns
    -------
    float
        Approximate number of sparse products.
    """
    return sum(prepared.cost(parameters, snapshots) for prepared in recordings)


def maximize(
    recordings: Sequence[Prepared],
    parameters: Tensor,
    positive: Tensor,
    scale: Tensor,
    background: float,
    *,
    max_iterations: int,
    tolerance: float,
    allowed: float = math.inf,
    snapshots: int | None = None,
) -> Solution:
    """Find the parameters that make the counts most likely.

    Uses Fisher scoring with damping. A step is limited in size and in the cost of the
    forecast that it leads to, shortened if it went past the maximum, and taken only if
    it improves the likelihood.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    parameters : Tensor
        First guess.
    positive : Tensor
        Which parameters are logarithms.
    scale : Tensor
        Typical size of each drift coefficient.
    background : float
        Share of counts spread evenly over all watched cells.
    max_iterations : int
        Largest number of iterations.
    tolerance : float
        Largest remaining step, in units of the uncertainty, that counts as converged.
    allowed : float, optional
        Largest number of sparse products for one forecast. Default is no limit.
    snapshots : int or None, optional
        Number of snapshots after the first that count. Default is ``None``, for all.

    Returns
    -------
    Solution
        The best parameters found.
    """
    counted = sum(one.recording.informative for one in recordings)
    damping, runaway, distance, idle = 1e-3, False, math.inf, 0

    def at(point: Tensor) -> Evaluation:
        """Evaluate the likelihood with the current time windows.

        Parameters
        ----------
        point : Tensor
            Parameters.

        Returns
        -------
        Evaluation
            The value and its derivatives.
        """
        return evaluate(
            recordings, point, background, windows=windows, snapshots=snapshots
        )

    # The time windows stay fixed while candidates are compared, because others blur the
    # forecast differently. In the end they have to suit the result.
    allowed = max(allowed, _cost(recordings, parameters, snapshots))
    windows, renewals = _windows(recordings, parameters), 0
    current = at(parameters)
    converged = False
    for iteration in range(1, max_iterations + 1):
        size = torch.where(positive, 1.0, torch.maximum(parameters.abs(), scale))
        scaled, root, active = scaled_information(current.information, size, counted)
        score = torch.where(active, current.score / root, 0.0)
        remaining = torch.linalg.pinv(scaled, rcond=1e-10, hermitian=True) @ score
        distance = float((remaining @ score).clamp(min=0).sqrt())
        converged = distance < tolerance
        improved = runaway = False
        while not converged and not improved and damping < 1e12:
            matrix = scaled + torch.diag(damping + (~active).to(scaled))
            step = torch.linalg.solve(matrix, score) / root
            limit = torch.where(
                positive, _LOG_STEP, torch.maximum(3 * parameters.abs(), scale)
            )
            step = step / float((step.abs() / limit).max().clamp(min=1.0))
            trial = parameters + step
            if _cost(recordings, trial, snapshots) > allowed:
                runaway = True
                damping *= 10
                continue
            suitable = _windows(recordings, trial)
            if not _alike(windows, suitable, 0.6, 1.1):
                windows = suitable
                current = at(parameters)
            predicted = float(step @ current.score)
            predicted -= 0.5 * float(step @ current.information @ step)
            candidate = at(trial)
            before, after = float(step @ current.score), float(step @ candidate.score)
            if after < -0.3 * before and before > 0:
                # The step went past the maximum along its direction: interpolate.
                between = parameters + step * before / (before - after)
                refined = at(between)
                if refined.value > candidate.value:
                    trial, candidate = between, refined
            gain = candidate.value - current.value
            if math.isfinite(gain) and gain > 0:
                parameters, current, improved = trial, candidate, True
                idle = idle + 1 if gain < _STALLED else 0
                if gain < 0.25 * predicted:
                    damping *= 4
                elif gain > 0.75 * predicted:
                    damping = max(damping / 10, 1e-12)
            else:
                damping *= 10
        if converged:
            pass
        elif not improved:
            # Rounding can hide the last, negligible gain.
            converged = distance < 10 * tolerance
        elif idle >= _PATIENCE:
            # On a flat ridge the parameters still move, but nothing depends on it.
            converged = distance < _NEAR
        else:
            continue
        suitable = _windows(recordings, parameters)
        settled = _alike(windows, suitable, 1 - _SETTLED, 1 + _SETTLED)
        if settled or renewals == _RENEWALS:
            stopped = runaway and not converged
            return Solution(parameters, current, iteration, converged, stopped)
        windows, renewals, idle, damping = suitable, renewals + 1, 0, 1e-3
        current = at(parameters)
    return Solution(parameters, current, max_iterations, converged, False)


def uncertainty(
    recordings: Sequence[Prepared],
    solution: Solution,
    positive: Tensor,
    scale: Tensor,
    background: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the covariance of the parameters at a solution.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    solution : Solution
        Result of the search.
    positive : Tensor
        Which parameters are logarithms.
    scale : Tensor
        Typical size of each drift coefficient.
    background : float
        Share of counts spread evenly over all watched cells.

    Returns
    -------
    tuple of Tensor
        Covariance ``(k, k)``, the inverse of the information ``(k, k)``, and which
        parameters the counts leave open ``(k,)``.
    """
    size = torch.where(positive, 1.0, torch.maximum(solution.parameters.abs(), scale))
    counted = sum(one.recording.informative for one in recordings)
    scaled, root, active = scaled_information(
        solution.evaluation.information, size, counted
    )
    values, directions = torch.linalg.eigh(scaled)
    weak = values < 1e-10
    inverse = torch.where(weak, 0.0, 1 / values.clamp(min=1e-10))
    inverse = directions @ torch.diag(inverse) @ directions.T
    inverse = inverse / root / root.reshape(-1, 1)
    spread = score_covariance(recordings, solution.parameters, background)
    covariance = inverse @ spread @ inverse
    left_open = ~active | (directions[:, weak].abs() > 0.1).any(dim=1)
    left_open |= covariance.diagonal().clamp(min=0).sqrt() > _VAGUE * size
    return covariance, inverse, left_open


def upper_error(
    recordings: Sequence[Prepared],
    solution: Solution,
    place: int,
    highest: float,
    background: float,
) -> float:
    """Return how large a coefficient near zero could be.

    Its logarithm has no upper and lower error, because nothing changes below some
    value. Instead, this is the value at which the log-likelihood is lower by 1/2, as
    for one standard error, with the other parameters fixed. The snapshots show the same
    individuals again and again, so the difference has to be larger by the ratio between
    the actual variance of the score and the one for independent counts.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    solution : Solution
        Result of the search.
    place : int
        Position of the parameter, a logarithm.
    highest : float
        Largest value to try.
    background : float
        Share of counts spread evenly over all watched cells.

    Returns
    -------
    float
        The value; infinite if there is none.
    """
    parameters = solution.parameters.clone()

    def crossing(loss: float) -> float:
        """Find where the log-likelihood has fallen by an amount.

        Parameters
        ----------
        loss : float
            The amount.

        Returns
        -------
        float
            Logarithm of the coefficient.
        """
        lower, upper = float(solution.parameters[place]), highest
        for step in range(20):
            middle = upper if step == 0 else 0.5 * (lower + upper)
            parameters[place] = middle
            value = evaluate(recordings, parameters, background, slopes=False).value
            lost = value < solution.evaluation.value - loss
            if step == 0 and not lost:
                return math.inf
            lower, upper = (lower, middle) if lost else (middle, upper)
            if upper - lower < 0.05:
                break
        return upper

    repeated, result = 1.0, math.inf
    for _ in range(2):
        result = crossing(0.5 * repeated)
        if not math.isfinite(result):
            return result
        parameters[place] = result
        single = evaluate(recordings, parameters, background).information[place, place]
        actual = score_covariance(recordings, parameters, background)[place, place]
        repeated = max(1.0, float(actual / single)) if float(single) > 0 else 1.0
    return math.exp(result)


def misfit(recordings: Sequence[Prepared], value: float) -> float:
    """Return how much better the counts could be explained at all.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    value : float
        Log-likelihood of the model.

    Returns
    -------
    float
        Distance to the log-likelihood of the observed shares themselves, per
        individual, beyond about twice what chance leads to.
    """
    best, occupied, counted = 0.0, 0, 0.0
    for prepared in recordings:
        recording = prepared.recording
        for snapshot in range(1, len(recording.times)):
            counts = recording.view(snapshot).counts
            total = float(counts.sum())
            if total > 0:
                best += float(torch.xlogy(counts, counts / total).sum())
                occupied += int((counts > 0).sum())
                counted += total
    return (best - value - occupied) / counted


@dataclass
class Search:
    """Search for the most likely parameters without a good first guess.

    A wrong guess leads to a forecast that has little in common with the counts at late
    times, and then small changes make no difference. So the search explains the first
    snapshot after the start, then twice as many, and so on. Each part starts from the
    best results of the one before, after a look at other scales and signs.

    Attributes
    ----------
    recordings : sequence of Prepared
        The recordings.
    typical : Tensor
        Typical parameters for the whole duration, or values given by the user.
    positive : Tensor
        Which parameters are logarithms.
    unknown : Tensor
        Which parameters were not given by the user.
    spreads : Tensor
        How each coefficient grows with the distance that individuals move: 1 in
        proportion, 2 with the square, 0 not at all.
    scale : Tensor
        Typical size of each coefficient.
    background : float
        Share of counts spread evenly over all watched cells.
    max_iterations : int
        Largest number of iterations.
    tolerance : float
        Largest remaining step, in units of the uncertainty, that counts as converged.
    """

    recordings: Sequence[Prepared]
    typical: Tensor
    positive: Tensor
    unknown: Tensor
    spreads: Tensor
    scale: Tensor
    background: float
    max_iterations: int
    tolerance: float

    @property
    def longest(self) -> int:
        """Number of snapshots after the first in the longest recording.

        Returns
        -------
        int
            The number.
        """
        return max(len(one.structures) for one in self.recordings)

    @property
    def haste(self) -> float:
        """Logarithm of how often the shortest interval fits into a recording.

        Coefficients may be larger by this factor than what the whole duration suggests.

        Returns
        -------
        float
            The logarithm.
        """
        durations = [one.recording.durations for one in self.recordings]
        return math.log(min(max(sum(one) / min(one) for one in durations), _HASTIEST))

    def run(self) -> Solution:
        """Find the parameters.

        Returns
        -------
        Solution
            The best solution found.
        """
        if not bool(self.unknown.any()):
            return self.climb(self.typical, self.longest)
        solution = self.pursue(_PACES)
        if misfit(self.recordings, solution.evaluation.value) > _MISFIT:
            other = self.pursue(_MORE_PACES, self.longest)
            solution = self.distinct([solution, other], 1)[0]
        return self.positive_side(self.revive(self.look_again(solution)))

    def look_again(self, solution: Solution) -> Solution:
        """Try the opposite sign for each drift, and other scales for everything.

        For example, two speeds may have found opposite signs, although individuals go
        the same way in both places. Then the search has to start again from the other
        side.

        Parameters
        ----------
        solution : Solution
            Result of the search.

        Returns
        -------
        Solution
            The same or a better one.
        """
        drifts = torch.nonzero(self.unknown & ~self.positive).reshape(-1).tolist()
        for place in drifts if len(drifts) > 1 else []:
            found = solution.parameters
            flipped = torch.where(self.positive & self.unknown, self.typical, found)
            flipped[place] = -flipped[place]
            other = maximize(
                self.recordings,
                flipped,
                self.positive,
                self.scale,
                self.background,
                max_iterations=min(_SECOND_LOOK, self.max_iterations),
                tolerance=_ROUGH,
                allowed=self.allowed(self.longest),
            )
            if other.evaluation.value > solution.evaluation.value + _SAME:
                solution = other
        again = self.climb(solution.parameters, self.longest)
        better = again.evaluation.value > solution.evaluation.value + _STALLED
        return again if better or not solution.converged else solution

    def positive_side(self, solution: Solution) -> Solution:
        """Prefer positive coefficients among mirror images.

        If nobody sees the heading, walking forward and walking backward look the same.

        Parameters
        ----------
        solution : Solution
            Result of the search.

        Returns
        -------
        Solution
            The same or an equally likely one.
        """
        found = solution.parameters
        negative = self.unknown & ~self.positive & (found < 0)
        places = torch.nonzero(negative).reshape(-1).tolist()
        singles = [torch.arange(len(found)) == place for place in places]
        if places:  # both with new time steps, or the values would differ slightly
            value = evaluate(self.recordings, found, self.background).value
        for flipped in [negative, *singles] if places else []:
            mirrored = torch.where(flipped, -found, found)
            evaluation = evaluate(self.recordings, mirrored, self.background)
            if math.isclose(evaluation.value, value, rel_tol=1e-9):
                return replace(solution, parameters=mirrored, evaluation=evaluation)
        return solution

    def pursue(self, paces: Sequence[float], snapshots: int = 1) -> Solution:
        """Explain more and more snapshots.

        Parameters
        ----------
        paces : sequence of float
            Speeds of the first guesses, relative to the typical one.
        snapshots : int, optional
            Number of snapshots after the first to begin with. Default is ``1``.

        Returns
        -------
        Solution
            The best solution for all snapshots.
        """
        starts = [self.typical_for(snapshots, pace) for pace in paces]
        solutions = [self.climb(start, snapshots, wide=True) for start in starts]
        while snapshots < self.longest:
            snapshots = min(2 * snapshots, self.longest)
            solutions = [
                self.climb(one.parameters, snapshots)
                for one in self.distinct(solutions, _STARTS)
            ]
        return self.distinct(solutions, 1)[0]

    def revive(self, solution: Solution) -> Solution:
        """Try ordinary values again for coefficients that ended far out.

        Near zero or far out, a coefficient can take the meaning from others. For
        example, the rate of a change that never happens leaves open what happens after
        it.

        Parameters
        ----------
        solution : Solution
            Result of the search.

        Returns
        -------
        Solution
            The same or a better one.
        """
        tried = torch.zeros_like(self.unknown)
        for _ in range(2):
            _, _, left_open = uncertainty(
                self.recordings, solution, self.positive, self.scale, self.background
            )
            found = solution.parameters
            far = (found - self.typical).abs() > math.log(_EXTREME)
            wide = found.abs() > _EXTREME * self.scale
            suspicious = left_open | torch.where(self.positive, far, wide)
            suspicious &= self.unknown
            if not bool((suspicious & ~tried).any()):
                break
            tried |= suspicious
            start = torch.where(suspicious, self.typical, found)
            again = self.climb(start, self.longest)
            if again.evaluation.value <= solution.evaluation.value + _STALLED:
                break
            solution = again
        return solution

    def typical_for(self, snapshots: int, pace: float = 1.0) -> Tensor:
        """Return parameters that move individuals about as far in a shorter time.

        Parameters
        ----------
        snapshots : int
            Number of snapshots after the first.
        pace : float, optional
            Factor for the speed. Default is ``1.0``.

        Returns
        -------
        Tensor
            Parameters.
        """
        durations = [one.recording.durations for one in self.recordings]
        whole = max(sum(one) for one in durations)
        faster = math.log(whole / max(sum(one[:snapshots]) for one in durations) * pace)
        moved = torch.where(
            self.positive, self.typical + faster, self.typical * math.exp(faster)
        )
        return torch.where(self.unknown, moved, self.typical)

    def allowed(self, snapshots: int) -> float:
        """Return the largest acceptable cost of a forecast.

        Parameters
        ----------
        snapshots : int
            Number of snapshots after the first.

        Returns
        -------
        float
            Number of sparse products.
        """
        # Whoever is spread over a whole axis between any two snapshots is spread
        # evenly, and the counts cannot tell how fast that went.
        growth = torch.where(
            self.spreads > 0, self.spreads * math.log(_FARTHEST), math.log(_FASTEST)
        )
        larger = torch.maximum(self.typical.abs(), self.scale)
        largest = torch.where(
            self.positive,
            torch.maximum(self.typical, self.scale.log()) + growth + self.haste,
            larger * _FARTHEST * math.exp(self.haste),
        )
        return max(_cost(self.recordings, largest, snapshots), _CHEAP)

    def climb(self, start: Tensor, snapshots: int, *, wide: bool = False) -> Solution:
        """Look around and then go to the next maximum.

        Early snapshots may have left a coefficient open, which then ends far out. It
        returns to a more ordinary size first.

        Parameters
        ----------
        start : Tensor
            Parameters.
        snapshots : int
            Number of snapshots after the first that count.
        wide : bool, optional
            Whether to look farther. Default is ``False``.

        Returns
        -------
        Solution
            The solution.
        """
        early = snapshots < self.longest
        middle = self.typical_for(snapshots)
        allowed = self.allowed(snapshots)
        tolerant = max(self.background, _TOLERANT)
        if bool(self.unknown.any()):
            room = math.log(_ROOM)
            most = _ROOM * middle.abs().clamp(min=1e-300)
            near = torch.where(
                self.positive,
                start.clamp(middle - room, middle + room),
                start.clamp(-most, most),
            )
            start = torch.where(self.unknown, near, start)
            start = self.look_around(start, snapshots, tolerant, allowed, wide=wide)
        return maximize(
            self.recordings,
            start,
            self.positive,
            self.scale,
            tolerant if early else self.background,
            max_iterations=_ROUGH_ITERATIONS if early else self.max_iterations,
            tolerance=_ROUGH if early else self.tolerance,
            allowed=allowed,
            snapshots=snapshots,
        )

    def look_around(
        self,
        start: Tensor,
        snapshots: int,
        background: float,
        allowed: float,
        *,
        wide: bool,
    ) -> Tensor:
        """Try other scales and signs and return the most likely candidate.

        Parameters
        ----------
        start : Tensor
            Where to begin.
        snapshots : int
            Number of snapshots after the first that count.
        background : float
            Share of counts spread evenly over all watched cells.
        allowed : float
            Largest number of sparse products for one forecast.
        wide : bool
            Whether to scale all coefficients together first, and look farther.

        Returns
        -------
        Tensor
            The most likely candidate.
        """
        reach = max(1.0, min(one.reach(start) for one in self.recordings))
        known: dict[tuple[float, ...], float] = {}

        def value(candidate: Tensor) -> float:
            """Return the log-likelihood, or minus infinity if it is out of question.

            That is so if the forecast is too expensive, or if individuals cross more
            than a whole axis between two snapshots.

            Parameters
            ----------
            candidate : Tensor
                Parameters.

            Returns
            -------
            float
                The value.
            """
            key = tuple(candidate.tolist())
            if key not in known:
                known[key] = -math.inf
                cheap = _cost(self.recordings, candidate, snapshots) <= allowed
                if (
                    cheap
                    and min(one.reach(candidate) for one in self.recordings) <= reach
                ):
                    known[key] = evaluate(
                        self.recordings,
                        candidate,
                        background,
                        slopes=False,
                        snapshots=snapshots,
                    ).value
            return known[key]

        def choose(best: Tensor, candidates: list[Tensor]) -> Tensor:
            """Return the most likely candidate; the best one so far wins a tie.

            Parameters
            ----------
            best : Tensor
                The best one so far.
            candidates : list of Tensor
                Parameters.

            Returns
            -------
            Tensor
                The best.
            """
            for candidate in candidates:
                before, after = value(best), value(candidate)
                if after > before and not math.isclose(after, before, rel_tol=1e-9):
                    best = candidate
            return best

        def scaled(best: Tensor, factor: float, power: Tensor) -> Tensor:
            """Multiply coefficients.

            Parameters
            ----------
            best : Tensor
                Parameters.
            factor : float
                Growth of the distance that individuals move.
            power : Tensor
                How each coefficient grows with the distance; 0 for no change.

            Returns
            -------
            Tensor
                Parameters.
            """
            size = power * math.log(factor)
            return torch.where(self.positive, best + size, best * size.exp())

        best = start
        factors, signs = (0.3, 3.0), (-1.0,)
        if wide:
            together = self.spreads * self.unknown
            scales = (0.03, 0.1, 0.3, 3.0, 10.0)
            best = choose(best, [scaled(best, one, together) for one in scales])
            factors, signs = (0.1, 0.3, 3.0, 10.0), (-1.0, -0.3, -3.0)
        for _ in range(3):
            before = best
            # The last names come first, so that earlier ones stay positive in a tie.
            for place in reversed(torch.nonzero(self.unknown).reshape(-1).tolist()):
                only = torch.arange(len(best)) == place
                power = only * self.spreads.clamp(min=1.0)
                candidates = [scaled(best, factor, power) for factor in factors]
                if not bool(self.positive[place]):
                    candidates += [
                        torch.where(only, sign * best, best) for sign in signs
                    ]
                best = choose(best, candidates)
            if torch.equal(best, before):
                break
        return best

    @staticmethod
    def distinct(solutions: Sequence[Solution], most: int) -> list[Solution]:
        """Sort solutions, best first, and drop those that are alike.

        Parameters
        ----------
        solutions : sequence of Solution
            The solutions, slow motion first.
        most : int
            Largest number to keep.

        Returns
        -------
        list of Solution
            The ones to keep.
        """
        # Fast motion can look like slow motion, for example after a full turn, so a
        # small advantage does not count.
        ranked = sorted(
            enumerate(solutions),
            key=lambda pair: pair[1].evaluation.value - pair[0],
            reverse=True,
        )
        kept: list[Solution] = []
        for _, one in ranked:
            # Other parameters with the same likelihood are a mirror image, or differ in
            # what makes no difference yet.
            value = one.evaluation.value
            if all(abs(value - other.evaluation.value) >= _SAME for other in kept):
                kept.append(one)
        return kept[:most]


def grid_shift(
    recordings: Sequence[Prepared],
    halved: Sequence[Prepared],
    solution: Solution,
    inverse: Tensor,
    background: float,
) -> Tensor:
    """Estimate how the parameters would change on a grid with half as wide cells.

    To first order this follows from the score of the counts that the finer grid expects
    for the same parameters.

    Parameters
    ----------
    recordings : sequence of Prepared
        The recordings.
    halved : sequence of Prepared
        The same on a grid with half as wide cells.
    solution : Solution
        Result of the search.
    inverse : Tensor
        Inverse of the information ``(k, k)``.
    background : float
        Share of counts spread evenly over all watched cells.

    Returns
    -------
    Tensor
        Expected change of every parameter ``(k,)``.
    """
    parameters = solution.parameters
    score = torch.zeros_like(parameters)
    for prepared, finer in zip(recordings, halved, strict=True):
        recording = prepared.recording
        course, fine = (
            Course(
                parameters,
                one.window(parameters),
                one.recording.start.reshape(-1),
                slopes=one is prepared,
            )
            for one in (prepared, finer)
        )
        for index, duration in enumerate(recording.durations):
            density, slope = course.advance(prepared.structures[index], duration)
            better, none = fine.advance(finer.structures[index], duration)
            share, share_slope = probabilities(
                prepared, index + 1, density, slope, background
            )
            expected, _ = probabilities(finer, index + 1, better, none, background)
            relative = share_slope / torch.where(share > 0, share, 1.0).reshape(-1, 1)
            total = float(recording.view(index + 1).counts.sum())
            score += total * relative.T @ (expected - share)
    return -inverse @ score
