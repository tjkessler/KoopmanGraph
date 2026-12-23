"""Questions about unlimited time: settled densities, slow modes, and waiting times.

They are linear systems for the same operator that makes the forecasts. Without drift
that is the exponential of the rate matrix, and the rates themselves can be solved with
a sparse factorization. With drift it is a product of stages, described in
:mod:`koopman_graph.density._propagation`. Its matrix has many more entries, so it is
only applied, in iterations that start from the solution for the plain rates.

SciPy provides the solvers and is imported when a function is called.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor

from koopman_graph.density._propagation import Propagator, Rates
from koopman_graph.spectrum_types import KoopmanSpectrum, generator_mode_order

_SCIPY_IMPORT_ERROR = (
    "SciPy is required for long_run, spectrum, and mean_arrival_time. "
    "Install it with: pip install koopman-graph[density]"
)
#: Up to this number of states the spectrum is computed from a dense matrix.
_DENSE_STATES = 256
#: Relative residual that the iterative solutions aim for, and the one they need.
_RESIDUAL, _ENOUGH = 1e-12, 1e-9
#: Numbers of cycles over which the iterative solutions try to forget.
_CYCLES = (8, 32, 128, 512, 2048)
_NOT_CONVERGED = (
    "the long-run solver did not converge on this grid; "
    "forecast over a long time with predict instead"
)


def _require_scipy() -> tuple[Any, Any, Any]:
    """Import and return the sparse modules of SciPy.

    Returns
    -------
    tuple of module
        ``scipy.sparse``, ``scipy.sparse.linalg``, and ``scipy.sparse.csgraph``.

    Raises
    ------
    ImportError
        If SciPy is not installed.
    """
    try:
        import scipy.sparse as sparse
        import scipy.sparse.csgraph as csgraph
        import scipy.sparse.linalg as linalg
    except ImportError as exc:
        raise ImportError(_SCIPY_IMPORT_ERROR) from exc
    return sparse, linalg, csgraph


class _Balance:
    """Net loss from every state per unit time, for the operator of the forecasts.

    For densities this is ``-(C - I) / t``, where ``C`` advances a density by the time
    ``t`` of one time window. Without transport it is minus the rate matrix.

    Parameters
    ----------
    rates : Rates
        Rates of all moves.
    propagator : Propagator
        The forecasts.
    """

    def __init__(self, rates: Rates, propagator: Propagator) -> None:
        """Store the rates as a SciPy matrix.

        Parameters
        ----------
        rates : Rates
            Rates of all moves.
        propagator : Propagator
            The forecasts.
        """
        sparse, _, _ = _require_scipy()
        table = rates.moves
        self.size = rates.size
        #: Rate from every row to every column, without a diagonal and without zeros.
        self.moves = sparse.csr_matrix(
            (rates.rate.numpy(), (table.source.numpy(), table.target.numpy())),
            shape=(self.size, self.size),
        )
        self.moves.eliminate_zeros()
        self.leave = np.asarray(self.moves.sum(axis=1)).ravel()
        source, target = (ends.numpy() for ends in propagator.links())
        #: Which states the forecasts connect directly.
        self.links = sparse.csr_matrix(
            (np.ones(len(source)), (source, target)), shape=(self.size, self.size)
        )
        self.propagator = propagator
        self.stepped = propagator.moving
        #: One time window of the drift.
        self.cycle = propagator.longest if self.stepped else 0.0

    def advance(self, values: np.ndarray, kind: str) -> np.ndarray:
        """Advance a density or function by one time window.

        Parameters
        ----------
        values : ndarray
            Values ``(size,)``.
        kind : {"densities", "functions"}
            What they are.

        Returns
        -------
        ndarray
            Values afterwards.
        """
        way = {"densities": "forward", "functions": "backward"}[kind]
        moved = self.propagator.run(torch.from_numpy(values), self.cycle, 1, way)
        return moved.numpy()

    def solver(
        self, states: np.ndarray, kind: str, stepped: bool = True
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return a function that solves for some states, with zeros elsewhere.

        Parameters
        ----------
        states : ndarray
            Indices of the unknowns.
        kind : {"densities", "functions"}
            Whether the unknown is a density or a function.
        stepped : bool, optional
            Whether to use the steps of the forecasts, if there are any, and not the
            plain rates. Default is ``True``.

        Returns
        -------
        callable
            Maps a right-hand side ``(len(states),)`` to the solution.

        Raises
        ------
        RuntimeError
            If the iteration does not converge.
        """
        sparse, linalg, _ = _require_scipy()
        matrix = sparse.diags(self.leave[states]) - self.moves[states][:, states]
        if kind == "densities":
            matrix = matrix.T
        try:
            factors = linalg.splu(matrix.tocsc())
        except RuntimeError as exc:
            # Rates that differ by many orders of magnitude look like zeros.
            if not self.stepped:
                raise RuntimeError(_NOT_CONVERGED) from exc
            factors = None
        if factors is not None and not (stepped and self.stepped):
            return factors.solve
        if not stepped:
            return lambda right: np.ones_like(right)

        def forward(values: np.ndarray) -> np.ndarray:
            """Advance values on the chosen states by one cycle.

            Parameters
            ----------
            values : ndarray
                Values ``(len(states),)``.

            Returns
            -------
            ndarray
                Values afterwards.
            """
            full = np.zeros(self.size)
            full[states] = values
            return self.advance(full, kind)[states]

        def solve(right: np.ndarray) -> np.ndarray:
            """Solve iteratively, starting from the solution for the plain rates.

            Parameters
            ----------
            right : ndarray
                Right-hand side.

            Returns
            -------
            ndarray
                The solution.
            """
            total = term = right * self.cycle
            start, cycles = total if factors is None else factors.solve(right), 1
            for wanted in _CYCLES:
                # x - C x = b and x - C^n x = b + C b + ... have the same solution.
                for _ in range(cycles, wanted):
                    term = forward(term)
                    total = total + term
                cycles = wanted
                start, converged = iterate(forward, cycles, total, start)
                if converged:
                    return start
            raise RuntimeError(_NOT_CONVERGED)

        return solve


def iterate(
    forward: Callable[[np.ndarray], np.ndarray],
    cycles: int,
    right: np.ndarray,
    start: np.ndarray,
    direction: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Solve ``x - C^n x = right`` for an operator ``C`` that forgets.

    Over many cycles only slow modes survive, and the solver removes each of them in
    about one iteration.

    Parameters
    ----------
    forward : callable
        The operator ``C``.
    cycles : int
        The power ``n``.
    right : ndarray
        Right-hand side.
    start : ndarray
        First guess.
    direction : ndarray or None, optional
        If given, ``direction * sum(x)`` is added on the left, which makes the solution
        unique if ``C`` conserves the total. Default is ``None``.

    Returns
    -------
    tuple
        Solution, and whether it is accurate.
    """
    _, linalg, _ = _require_scipy()

    def left(values: np.ndarray) -> np.ndarray:
        """Return the left-hand side.

        Parameters
        ----------
        values : ndarray
            The unknown.

        Returns
        -------
        ndarray
            Its image.
        """
        moved = values = values.ravel()
        for _ in range(cycles):
            moved = forward(moved)
        result = values - moved
        return result if direction is None else result + direction * values.sum()

    shape = (len(right), len(right))
    solution, _ = linalg.gmres(
        linalg.LinearOperator(shape, matvec=left, dtype=float),
        right,
        x0=start,
        rtol=_RESIDUAL,
        atol=0.0,
        restart=40,
        maxiter=1,
    )
    error = np.linalg.norm(left(solution) - right)
    return solution, bool(error <= _ENOUGH * np.linalg.norm(right))


def _final_classes(moves: Any, states: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Find the sets of states that nobody leaves once inside.

    Parameters
    ----------
    moves : scipy.sparse.csr_matrix
        Rates between the given states.
    states : ndarray
        Boolean mask of the states to consider; moves to the others count as leaving.

    Returns
    -------
    tuple
        Class of every state, and the classes that nobody leaves.
    """
    _, _, csgraph = _require_scipy()
    _, label = csgraph.connected_components(moves, directed=True, connection="strong")
    source, target = moves.nonzero()
    leaving = label[source] != label[target]
    final = np.ones(label.max() + 1, dtype=bool)
    final[label[source[leaving]]] = False
    final[label[~states]] = False
    return label, np.flatnonzero(final).tolist()


def _settled(balance: _Balance, states: np.ndarray) -> np.ndarray:
    """Return the density that the motion within one class leaves unchanged.

    Parameters
    ----------
    balance : _Balance
        The operator.
    states : ndarray
        Indices of the states of the class.

    Returns
    -------
    ndarray
        Density over these states, with total 1.
    """
    if len(states) == 1:
        return np.ones(1)
    # Fix one state and solve for the others. A state with little mass is a poor choice,
    # because the others are then huge, so a second pass starts from the fullest one.
    fixed = 0
    for _ in range(2):
        rest = np.delete(states, fixed)
        inflow = np.asarray(balance.moves[states[fixed]].todense()).ravel()[rest]
        solution = np.ones(len(states))
        others = np.arange(len(states)) != fixed
        solution[others] = balance.solver(rest, "densities", stepped=False)(inflow)
        fixed = int(np.argmax(solution))
    solution = np.clip(solution, 0.0, None)
    solution = solution / solution.sum()
    if not balance.stepped:
        return solution

    def forward(density: np.ndarray) -> np.ndarray:
        """Advance a density over the class by one cycle.

        Parameters
        ----------
        density : ndarray
            Density over the class.

        Returns
        -------
        ndarray
            Density afterwards.
        """
        full = np.zeros(balance.size)
        full[states] = density
        return balance.advance(full, "densities")[states]

    first = solution
    for cycles in _CYCLES:
        solution, converged = iterate(forward, cycles, first, solution, first)
        if converged:
            solution = np.clip(solution, 0.0, None)
            return solution / solution.sum()
    raise RuntimeError(_NOT_CONVERGED)


def settle(
    rates: Rates, propagator: Propagator, free: Tensor, start: Tensor | None
) -> Tensor:
    """Return the density after unlimited time.

    Parameters
    ----------
    rates : Rates
        Rates of all moves.
    propagator : Propagator
        The forecasts.
    free : Tensor
        Cells that are not blocked, as a boolean tensor ``(size,)``.
    start : Tensor or None
        Density at the beginning ``(size,)``.

    Returns
    -------
    Tensor
        Density ``(size,)``.

    Raises
    ------
    ValueError
        If the answer depends on the start and none is given.
    """
    balance = _Balance(rates, propagator)
    free_states = free.numpy()
    label, final = _final_classes(balance.links, free_states)
    result = np.zeros(rates.size)
    if len(final) == 1:
        states = np.flatnonzero(label == final[0])
        result[states] = _settled(balance, states)
        return torch.from_numpy(result)
    if start is None:
        msg = (
            f"there are {len(final)} places that nobody leaves again, so the density "
            "in the long run depends on where individuals start; pass start"
        )
        raise ValueError(msg)
    initial = start.numpy()
    is_final = np.isin(label, final)
    passing = np.flatnonzero(~is_final & free_states)
    arrived = np.where(is_final, initial, 0.0)
    if len(passing):
        # Expected time spent in each state before settling.
        spent = np.zeros(rates.size)
        spent[passing] = balance.solver(passing, "densities")(initial[passing])
        if balance.stepped:
            entered = balance.advance(spent, "densities") / balance.cycle
        else:
            entered = np.asarray(balance.moves.T @ spent).ravel()
        arrived = arrived + np.where(is_final, entered, 0.0)
    share = np.bincount(label, weights=arrived, minlength=label.max() + 1)
    size = np.bincount(label, minlength=label.max() + 1)
    single = is_final & (size[label] == 1)
    result[single] = arrived[single]
    for one in final:
        if size[one] > 1 and share[one] > 0:
            states = np.flatnonzero(label == one)
            result[states] = share[one] * _settled(balance, states)
    result = np.clip(result, 0.0, None)
    return torch.from_numpy(result / result.sum())


def waiting_time(
    rates: Rates, propagator: Propagator, free: Tensor, goal: Tensor
) -> Tensor:
    """Return the mean time to reach a set of states for the first time.

    Parameters
    ----------
    rates : Rates
        Rates of all moves.
    propagator : Propagator
        Forecasts in which nobody leaves the goal.
    free : Tensor
        Cells that are not blocked, as a boolean tensor ``(size,)``.
    goal : Tensor
        States to reach, as a boolean tensor ``(size,)``.

    Returns
    -------
    Tensor
        Mean time by starting state ``(size,)``; ``inf`` where the goal may never be
        reached.
    """
    sparse, _, _ = _require_scipy()
    balance = _Balance(rates, propagator)
    target = goal.numpy()
    others = free.numpy() & ~target
    result = np.full(rates.size, np.inf)
    result[target] = 0.0
    before = (sparse.diags(others.astype(float)) @ balance.links).tocsr()
    label, final = _final_classes(before, others)
    lost = np.isin(label, final) & others
    incoming = before.tocsc()
    while True:
        # Whoever can move to a lost state may be lost as well.
        reach = np.asarray(incoming[:, lost].sum(axis=1)).ravel() > 0
        grown = lost | (reach & others)
        if grown.sum() == lost.sum():
            break
        lost = grown
    sure = np.flatnonzero(others & ~lost)
    if len(sure):
        looks = np.ones(len(sure))
        if balance.stepped and propagator.cycle == 2:
            looks = propagator.first_step(torch.from_numpy(others.astype(float)))
            looks = 0.5 * (1 + looks.numpy()[sure])
        time = balance.solver(sure, "functions")(looks)
        # Whoever arrives in a step was counted as on the way until its end.
        result[sure] = time - 0.5 * balance.cycle / propagator.cycle
    return torch.from_numpy(result)


def _growth(balance: _Balance, factors: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """Return growth rates and frequencies from the factors of one time window.

    A mode that turns by more than half a circle in a window looks as if it turned the
    other way. The plain rates tell roughly how fast it turns.

    Parameters
    ----------
    balance : _Balance
        The operator.
    factors : ndarray
        Factor by which each mode changes in one window.
    modes : ndarray
        The modes as columns over all states.

    Returns
    -------
    ndarray
        Eigenvalues per unit time.
    """
    values = np.log(factors.astype(complex)) / balance.cycle
    change = balance.moves.T @ modes - balance.leave[:, None] * modes
    rough = (modes.conj() * change).sum(axis=0) / (np.abs(modes) ** 2).sum(axis=0)
    turns = np.round((rough.imag - values.imag) * balance.cycle / (2 * np.pi))
    return values + 2j * np.pi * turns / balance.cycle


def _stepped_modes(
    balance: _Balance, states: np.ndarray, values: np.ndarray, vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the slowest modes of the steps, starting from those of the plain rates.

    Parameters
    ----------
    balance : _Balance
        The operator.
    states : ndarray
        Indices of the free states.
    values, vectors : ndarray
        Eigenvalues and modes of the rate matrix.

    Returns
    -------
    tuple of ndarray
        Eigenvalues per unit time, and modes as columns.

    Raises
    ------
    RuntimeError
        If the iteration does not converge.
    """
    _, linalg, _ = _require_scipy()
    count = len(values)

    def advance(density: np.ndarray, cycles: int) -> np.ndarray:
        """Advance a density over the free states.

        Parameters
        ----------
        density : ndarray
            Density over the free states.
        cycles : int
            Number of cycles.

        Returns
        -------
        ndarray
            Density afterwards.
        """
        full = np.zeros(balance.size)
        full[states] = density.ravel()
        for _ in range(cycles):
            full = balance.advance(full, "densities")
        return full[states]

    # Over about the time in which the last mode fades, the slow ones stand out.
    fading = float(np.abs(values.real).max())
    cycles = int(np.clip(1 / max(fading * balance.cycle, 1e-12), 1, 64))
    for repeats in dict.fromkeys((cycles, 1)):
        operator = linalg.LinearOperator(
            (len(states), len(states)),
            matvec=lambda density, repeats=repeats: advance(density, repeats),
            dtype=float,
        )
        _, modes = linalg.eigs(
            operator,
            k=count,
            v0=vectors.real.sum(axis=1),
            ncv=min(max(2 * count + 10, 30), len(states)),
            tol=1e-10,
        )
        modes = modes / np.linalg.norm(modes, axis=0)
        # A single cycle tells rotations apart that look alike over many.
        moved = np.stack(
            [advance(mode.real, 1) + 1j * advance(mode.imag, 1) for mode in modes.T],
            axis=1,
        )
        factors = (modes.conj() * moved).sum(axis=0)
        if np.linalg.norm(moved - factors * modes, axis=0).max() < 1e-6:
            full = np.zeros((balance.size, count), dtype=complex)
            full[states] = modes
            return _growth(balance, factors, full), modes
    raise RuntimeError(_NOT_CONVERGED)


def slow_modes(
    rates: Rates, propagator: Propagator, free: Tensor, num_modes: int
) -> KoopmanSpectrum:
    """Return the modes of the density that fade most slowly.

    Parameters
    ----------
    rates : Rates
        Rates of all moves.
    propagator : Propagator
        The forecasts.
    free : Tensor
        Cells that are not blocked, as a boolean tensor ``(size,)``.
    num_modes : int
        Number of modes.

    Returns
    -------
    KoopmanSpectrum
        Density modes as columns over all states, slowest decay first.

    Raises
    ------
    ValueError
        If more modes are asked for than there are free cells.
    """
    sparse, linalg, _ = _require_scipy()
    states = np.flatnonzero(free.numpy())
    if num_modes > len(states):
        msg = f"the grid has {len(states)} free cells and no more modes than that"
        raise ValueError(msg)
    balance = _Balance(rates, propagator)
    if len(states) <= max(_DENSE_STATES, num_modes + 1):
        if balance.stepped:
            unit = np.eye(rates.size)[states]
            columns = [balance.advance(one, "densities")[states] for one in unit]
            values, vectors = np.linalg.eig(np.stack(columns, axis=1))
            full = np.zeros((rates.size, len(states)), dtype=complex)
            full[states] = vectors
            values = np.where(np.abs(values) < 1e-300, 1e-300, values)
            values = _growth(balance, values, full)
            order = np.argsort(-values.real, kind="stable")[:num_modes]
        else:
            moves = balance.moves[states][:, states].toarray()
            values, vectors = np.linalg.eig(moves.T - np.diag(balance.leave[states]))
            order = np.argsort(np.abs(values), kind="stable")[:num_modes]
        values, vectors = values[order], vectors[:, order]
    else:
        # The largest eigenvalues of the inverse. A small loss makes it exist.
        shift = 1e-6 * rates.top
        leave = sparse.diags(balance.leave[states] + shift)
        factors = linalg.splu((leave - balance.moves[states][:, states]).T.tocsc())
        shape = (len(states), len(states))
        inverse = linalg.LinearOperator(shape, matvec=factors.solve, dtype=float)
        values, vectors = linalg.eigs(inverse, k=num_modes, v0=np.ones(len(states)))
        values = shift - 1 / values
        if balance.stepped:
            values, vectors = _stepped_modes(balance, states, values, vectors)
    eigenvalues = torch.from_numpy(np.asarray(values, dtype=complex))
    order = generator_mode_order(eigenvalues)
    eigenvalues = eigenvalues[order]
    modes = torch.zeros((rates.size, num_modes), dtype=torch.complex128)
    columns_ = torch.from_numpy(np.asarray(vectors, dtype=complex))[:, order]
    modes[torch.from_numpy(states)] = columns_
    return KoopmanSpectrum(
        eigenvalues=eigenvalues,
        eigenvectors=modes,
        magnitudes=eigenvalues.abs(),
        growth_rates=eigenvalues.real,
        frequencies=eigenvalues.imag / (2 * torch.pi),
        time_step=1.0,
        is_generator=True,
    )
