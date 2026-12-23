"""Graphs, systems, and linear models shared by the size-transfer experiments.

Every linear model multiplies the graph mode with Laplacian eigenvalue ``lam`` by a small
matrix ``factor(lam)`` per time step:

``step``
    ``K0 + lam K1 + lam^2 K2 + ...``, fitted by ``GraphDMDBaseline``.
``rate``
    ``expm(dt (A + lam B))``.
``implicit``
    ``inv(I - lam Q) P``, an implicit step with as many parameters as ``rate``.
``dissipative``
    ``expm(dt (J - S) (Q0 + lam Q1))`` or ``expm(dt (J0 - S0 + lam (J1 - S1)) Q)``, with
    skew-symmetric ``J`` and positive semidefinite ``S`` and ``Q``. The better fit is
    used. Neither can grow exponentially for any ``lam >= 0``, so on any graph.

The last two also accept more hops, that is, higher powers of ``lam``.
"""

from __future__ import annotations

import math
import os

# One thread per worker process: the matrices are small, and extra threads only compete.
for _name in ("OMP_NUM", "OPENBLAS_NUM", "MKL_NUM", "VECLIB_MAXIMUM"):
    os.environ.setdefault(f"{_name}_THREADS", "1")

from collections.abc import Callable  # noqa: E402
from typing import NamedTuple  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import nnls  # noqa: E402
from scipy.sparse import coo_matrix, csr_matrix, diags, identity, kron  # noqa: E402
from scipy.sparse.linalg import eigsh, expm_multiply, gmres  # noqa: E402

from koopman_graph.baselines import GraphDMDBaseline  # noqa: E402
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory  # noqa: E402

STEPS, TRAIN_NODES, TRAIN_GRAPHS, MEAN_DEGREE = 20, 64, 8, 10
AMPLIFICATION_LIMIT, FAILURE_ERROR = 10.0, 1.0
# Growth per step at which the amplification over all steps reaches the limit.
GROWTH_LIMIT = AMPLIFICATION_LIMIT ** (1 / STEPS)
WORKERS = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) // 2)))
SYSTEMS = {
    "diffusion": 0.05,
    "kuramoto": 0.05,
    "radiation": 0.05,
    "swing": 0.2,
    "circuit": 0.1,
}
Recording = tuple[np.ndarray, np.ndarray]


def make_graph(family: str, nodes: int, seed: int) -> np.ndarray:
    """Return undirected edges, both directions listed.

    ``hubs-g`` draws edges with probability proportional to node weights that follow a
    power law with exponent ``g``, cut off where multiple edges would become common.
    ``mesh`` links random points in the unit square to their five nearest neighbors.
    """
    rng = np.random.default_rng(seed)
    if family == "mesh":
        from scipy.spatial import cKDTree

        points = rng.random((nodes, 2))
        _, near = cKDTree(points).query(points, k=6)
        pairs = np.stack([np.repeat(np.arange(nodes), 5), near[:, 1:].ravel()])
    else:
        exponent = float(family.split("-")[1])
        weights = (1 - rng.random(nodes)) ** (-1 / (exponent - 1))
        weights = np.minimum(
            weights * MEAN_DEGREE / weights.mean(), math.sqrt(MEAN_DEGREE * nodes)
        )
        chance = weights / weights.sum()
        pairs = rng.choice(nodes, size=(2, nodes * MEAN_DEGREE // 2), p=chance)
        lonely = np.setdiff1d(np.arange(nodes), pairs)
        links = rng.choice(nodes, size=len(lonely), p=chance)
        pairs = np.concatenate([pairs, np.stack([lonely, links])], axis=1)
    pairs = np.sort(pairs[:, pairs[0] != pairs[1]], axis=0)
    pairs = np.unique(pairs, axis=1)
    return np.concatenate([pairs, pairs[::-1]], axis=1)


def laplacian(edges: np.ndarray, nodes: int) -> csr_matrix:
    """Return the sparse graph Laplacian ``D - A``."""
    links = coo_matrix((np.ones(edges.shape[1]), edges), (nodes, nodes)).tocsr()
    return (diags(np.asarray(links.sum(1)).ravel()) - links).tocsr()


def largest_eigenvalue(matrix: csr_matrix) -> float:
    """Return the largest eigenvalue of a graph Laplacian."""
    return float(eigsh(matrix, 1, return_eigenvectors=False, tol=1e-6)[0])


def integrate(
    velocity: Callable, state: np.ndarray, dt: float, fastest: float, steps: int = STEPS
) -> np.ndarray:
    """Integrate with Runge-Kutta steps that resolve the fastest rate."""
    substeps = max(10, math.ceil(dt * fastest))
    h, states = dt / substeps, [state]
    for _ in range(steps):
        for _ in range(substeps):
            k1 = velocity(state)
            k2 = velocity(state + h / 2 * k1)
            k3 = velocity(state + h / 2 * k2)
            k4 = velocity(state + h * k3)
            state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        states.append(state)
    return np.stack(states)


def simulate(
    system: str,
    edges: np.ndarray,
    nodes: int,
    seed: int,
    dt: float | None = None,
    steps: int = STEPS,
    begin: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate a system from a random state to ``(time, nodes, channels)``.

    For the swing equation, ``begin`` replaces the random state.
    """
    rng = np.random.default_rng(1_000_000 + seed)
    source, target = edges
    lap = laplacian(edges, nodes)
    dt = SYSTEMS[system] if dt is None else dt
    fastest = 2.0 * np.bincount(target).max()

    def pull(angle: np.ndarray) -> np.ndarray:
        differences = np.sin(angle[source] - angle[target])
        return np.bincount(target, differences, minlength=nodes)

    # Hubs oscillate many times in the swing equation, and errors of the phase add up. Four
    # times finer steps keep the error at the largest hub below 1e-6 of its variance.
    if system == "swing":
        start = rng.standard_normal((nodes, 2)) * [0.2, 0.6]
        start = start if begin is None else begin
        return integrate(
            lambda x: np.stack([x[:, 1], pull(x[:, 0]) - 0.15 * x[:, 1]], axis=1),
            start,
            dt,
            4 * math.sqrt(fastest),
            steps,
        )
    if system == "linear swing":
        # For comparison only: the swing equation without the sine.
        start = rng.standard_normal((nodes, 2)) * [0.2, 0.6]
        return integrate(
            lambda x: np.stack([x[:, 1], -(lap @ x[:, 0]) - 0.15 * x[:, 1]], axis=1),
            start,
            dt,
            4 * math.sqrt(fastest),
            steps,
        )
    if system == "circuit":
        # Voltage and inductor current of resonators linked by resistors.
        start = rng.standard_normal((nodes, 2)) * [1.0, 0.3]

        def circuit(x: np.ndarray) -> np.ndarray:
            volt, current = x[:, 0], x[:, 1]
            drain = 0.5 * volt + 0.1 * volt**3 + current + 0.5 * (lap @ volt)
            return np.stack([-drain, 0.1 * volt - 0.05 * current], axis=1)

        return integrate(circuit, start, dt, fastest, steps)
    if system == "kuramoto":
        start = rng.uniform(-1.5, 1.5, (nodes, 1))
        return integrate(lambda x: pull(x[:, 0])[:, None], start, dt, fastest, steps)
    if system == "radiation":
        start = rng.uniform(0.2, 1.5, (nodes, 1))
        return integrate(
            lambda x: -0.3 * (lap @ x) - 0.3 * x**4, start, dt, fastest, steps
        )
    start = rng.standard_normal((nodes, 1))
    return integrate(lambda x: -0.5 * (lap @ x), start, dt, fastest, steps)


def add_noise(states: np.ndarray, level: float, seed: int) -> np.ndarray:
    """Add measurement noise relative to the spread of the states."""
    rng = np.random.default_rng(2_000_000 + seed)
    return states + level * states.std() * rng.standard_normal(states.shape)


def as_sequence(states: np.ndarray, edges: np.ndarray) -> GraphSnapshotSequence:
    """Wrap arrays for the library."""
    return GraphSnapshotSequence.from_arrays(
        torch.tensor(states), torch.tensor(edges.copy())
    )


def relative_error(forecast: np.ndarray, truth: np.ndarray) -> float:
    """Return the squared error relative to the variance of the truth."""
    with np.errstate(all="ignore"):
        spread = (truth - truth.mean((0, 1))) ** 2
        value = float(((forecast - truth) ** 2).sum() / spread.sum())
    return value if math.isfinite(value) else math.inf


def errors_by_degree(
    forecast: np.ndarray, truth: np.ndarray, edges: np.ndarray, known: int
) -> dict[str, float | None]:
    """Return the relative error separately for groups of nodes.

    ``within`` are nodes with at most ``known`` neighbors, the largest degree used in the
    fit, ``beyond`` those with more, and ``hub`` is the node with the most neighbors. The
    error of a group is relative to the variance within that group.
    """
    degree = np.bincount(edges[0], minlength=truth.shape[1])
    groups = {
        "within": degree <= known,
        "beyond": degree > known,
        "hub": np.arange(len(degree)) == degree.argmax(),
    }
    return {
        name: relative_error(forecast[:, nodes], truth[:, nodes])
        if nodes.any()
        else None
        for name, nodes in groups.items()
    }


class Step:
    """A step model fitted with the library."""

    def __init__(self, recordings: list[Recording], hops: int, dt: float) -> None:
        self.model = GraphDMDBaseline(
            time_step=dt, adjacency="laplacian", filter_degree=hops, dictionary="linear"
        ).fit(MultiTrajectory([as_sequence(x, e) for e, x in recordings]))
        operator = self.model.operator
        factors = [operator.K_self, *(f.K for f in operator._coupling_factors())]
        self.matrices = np.stack([factor.detach().numpy() for factor in factors])

    def factor(self, lam: np.ndarray) -> np.ndarray:
        """Return the one-step matrices for an array of eigenvalues."""
        powers = lam[:, None] ** np.arange(len(self.matrices))
        return np.einsum("gp,pij->gij", powers, self.matrices)

    def forecast(self, start: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Forecast ``STEPS`` steps on any graph."""
        first = as_sequence(start[None], edges)[0]
        return np.stack([g.x.numpy() for g in self.model.predict(first, steps=STEPS)])


class _Fitted:
    """Matrices fitted by minimizing the exact one-step error over all modes."""

    def __init__(
        self,
        recordings: list[Recording],
        dt: float,
        hops: int = 1,
        starts: tuple[torch.Tensor, ...] = (),
    ) -> None:
        self.dt, self.hops = dt, hops
        before, after, spectra = [], [], []
        for edges, states in recordings:
            lap = laplacian(edges, states.shape[1]).toarray()
            values, vectors = np.linalg.eigh(lap)
            modes = np.einsum("nm,tnc->mtc", vectors, states)
            before.append(modes[:, :-1])
            after.append(modes[:, 1:])
            spectra.append(values)
        x, y, lam = (torch.tensor(np.concatenate(v)) for v in (before, after, spectra))
        self.width = width = x.shape[-1]
        # Higher powers are measured in units of the largest eigenvalue seen.
        self.unit = 1.0 if hops == 1 else float(lam.max())
        middle = (x + y) / 2
        powers = [
            (lam[:, None, None] / self.unit) ** k * middle for k in range(hops + 1)
        ]
        rates = ((y - x) / dt).reshape(-1, width)
        design = torch.cat(powers, -1).reshape(-1, (hops + 1) * width)
        start = torch.linalg.lstsq(design, rates).solution.T
        # The loss is relative, and the tolerance is far below the defaults: small losses
        # are common here, and the defaults would stop far from the optimum.
        scale = (y - x).square().mean()

        def minimize(
            guess: torch.Tensor, iterations: int
        ) -> tuple[float, torch.Tensor]:
            weights = guess.clone().requires_grad_(True)
            best = [(math.inf, weights.detach().clone())]
            optimizer = torch.optim.LBFGS(
                [weights],
                max_iter=iterations,
                history_size=20,
                tolerance_grad=0.0,
                tolerance_change=1e-15,
                line_search_fn="strong_wolfe",
            )

            def loss() -> torch.Tensor:
                optimizer.zero_grad()
                gap = x @ self._factor(weights, lam).mT - y
                value = gap.square().mean() / scale
                value.backward()
                if float(value.detach()) < best[0][0]:
                    best[0] = (float(value.detach()), weights.detach().clone())
                return value

            optimizer.step(loss)
            value = float(loss().detach())
            if math.isfinite(value):
                return value, weights.detach()
            return best[0]  # The line search left the range of the exponential.

        # Compare all starts briefly, then finish the best one.
        guesses = [*self._initial(start), *starts]
        if len(guesses) > 1:
            guesses = [min((minimize(g, 40) for g in guesses), key=lambda r: r[0])[1]]
        self.loss, self.weights = minimize(guesses[0], 500)

    def _initial(self, rates: torch.Tensor) -> list[torch.Tensor]:
        return [rates]

    def factor(self, lam: np.ndarray) -> np.ndarray:
        """Return the one-step matrices for an array of eigenvalues."""
        return self._factor(self.weights, torch.as_tensor(lam)).numpy()


class Rate(_Fitted):
    """A generator with one or more hops, advanced by the matrix exponential."""

    def _factor(self, weights: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        blocks = weights.split(self.width, dim=1)
        ratio = lam[:, None, None] / self.unit
        generator = sum(ratio**k * block for k, block in enumerate(blocks))
        return torch.matrix_exp(self.dt * generator)

    def rates(self) -> torch.Tensor:
        """Return the matrices of the generator side by side."""
        return self.weights

    def forecast(self, start: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Forecast ``STEPS`` steps on any graph."""
        own, pair = np.split(self.rates().numpy(), 2, axis=1)
        lap = laplacian(edges, len(start))
        generator = (kron(identity(len(start)), own) + kron(lap, pair)).tocsr()
        work = abs(generator).sum(axis=1).max() * STEPS * self.dt
        if work > 5e4 and len(start) <= 4096:
            # The solver below would need too many steps. This is exact but dense.
            return forecast_modes(self, start, edges)
        span = {"start": self.dt, "stop": STEPS * self.dt, "num": STEPS}
        with np.errstate(all="ignore"):
            path = expm_multiply(generator, start.ravel(), **span)
        return path.reshape(STEPS, *start.shape)


class Exact(Rate):
    """The linearization of a system around zero, as a reference that is not fitted."""

    MATRICES = {
        "diffusion": ([[0.0]], [[-0.5]]),
        "kuramoto": ([[0.0]], [[-1.0]]),
        "swing": ([[0.0, 1.0], [0.0, -0.15]], [[0.0, 0.0], [-1.0, 0.0]]),
        "circuit": ([[-0.5, -1.0], [0.1, -0.05]], [[-0.5, 0.0], [0.0, 0.0]]),
    }

    def __init__(self, system: str, dt: float) -> None:
        own, pair = (
            torch.tensor(m, dtype=torch.float64) for m in self.MATRICES[system]
        )
        self.dt, self.hops, self.unit, self.width = dt, 1, 1.0, len(own)
        self.weights = torch.cat([own, pair], 1)


class Invariant(Rate):
    """A rate model of the swing equation that ignores a uniform shift of all angles."""

    def _factor(self, weights: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        return super()._factor(self._masked(weights), lam)

    def _masked(self, weights: torch.Tensor) -> torch.Tensor:
        mask = torch.ones_like(weights)
        mask[:, 0] = 0
        return weights * mask

    def rates(self) -> torch.Tensor:
        """Return the matrices of the generator side by side."""
        return self._masked(self.weights)


class Dissipative(Rate):
    """A rate model whose energy cannot increase in any graph mode.

    ``form="energy"`` lets the graph enter through the energy, as in networks of masses
    and springs. ``form="loss"`` lets it enter through the flow, as in networks of
    resistors. By default both are fitted and the one with the lower training error is
    kept.
    """

    def __init__(
        self,
        recordings: list[Recording],
        dt: float,
        hops: int = 1,
        form: str | None = None,
    ) -> None:
        if form is not None:
            self.form = form
            super().__init__(recordings, dt, hops)
            return
        fits = [Dissipative(recordings, dt, hops, form) for form in ("energy", "loss")]
        self.__dict__.update(min(fits, key=lambda fit: fit.loss).__dict__)

    def _initial(self, rates: torch.Tensor) -> list[torch.Tensor]:
        # Start from the structured generators closest to the unconstrained estimate.
        found, parts = [], {"energy": 3 + self.hops, "loss": 3 + 2 * self.hops}
        for seed in range(8):
            torch.manual_seed(seed)
            shape = (parts[self.form], self.width, self.width)
            guess = torch.randn(shape, dtype=rates.dtype).requires_grad_(True)
            optimizer = torch.optim.LBFGS(
                [guess], max_iter=400, line_search_fn="strong_wolfe"
            )

            def loss() -> torch.Tensor:
                optimizer.zero_grad()  # noqa: B023
                value = (self._generator(guess) - rates).square().sum()  # noqa: B023
                value.backward()
                return value

            optimizer.step(loss)
            found.append((float(loss().detach()), seed, guess.detach()))
        return [guess for _, _, guess in sorted(found)[:3]]

    def _generator(self, weights: torch.Tensor) -> torch.Tensor:
        def flow(skew: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
            return skew - skew.mT - loss @ loss.mT

        if self.form == "energy":
            skew, loss, *energies = weights
            blocks = [flow(skew, loss) @ root @ root.mT for root in energies]
        else:
            root, *flows = weights
            pairs = zip(flows[::2], flows[1::2], strict=True)
            blocks = [flow(*pair) @ root @ root.mT for pair in pairs]
        return torch.cat(blocks, 1)

    def _factor(self, weights: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        return super()._factor(self._generator(weights), lam)

    def rates(self) -> torch.Tensor:
        """Return the matrices of the generator side by side."""
        return self._generator(self.weights)


class Implicit(_Fitted):
    """An implicit step with one hop."""

    def _initial(self, rates: torch.Tensor) -> list[torch.Tensor]:
        own, pair = rates[:, : self.width], rates[:, self.width :]
        eye = torch.eye(self.width, dtype=rates.dtype)
        return [torch.cat([eye + self.dt * own, self.dt * pair], 1)]

    def _factor(self, weights: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        own, pair = weights[:, : self.width], weights[:, self.width :]
        eye = torch.eye(self.width, dtype=weights.dtype)
        return torch.linalg.solve(
            eye - lam[:, None, None] * pair, own.expand(len(lam), -1, -1)
        )

    def forecast(self, start: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Forecast ``STEPS`` steps on any graph."""
        own, pair = np.split(self.weights.numpy(), 2, axis=1)
        lap = laplacian(edges, len(start))
        matrix = (identity(start.size) - kron(lap, pair)).tocsr()
        state, path = start, []
        for _ in range(STEPS):
            right = (state @ own.T).ravel()
            state, info = gmres(matrix, right, rtol=1e-10, restart=60, maxiter=50)
            if info:
                return np.full((STEPS, *start.shape), np.nan)
            state = state.reshape(start.shape)
            path.append(state)
        return np.stack(path)


class Observed(NamedTuple):
    """A recording of some nodes of a larger network.

    ``complete`` marks the nodes whose neighbors were all recorded. With ``missing``, the
    number of neighbors of each node that were not recorded, the local fits set these
    neighbors to the average of the recorded states.
    """

    edges: np.ndarray
    states: np.ndarray
    complete: np.ndarray
    missing: np.ndarray | None = None


def _local_regression(
    recordings: list[Observed], dt: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return regressors ``[x, L x]`` and targets at nodes with complete neighborhoods.

    With ``dt``, the targets are rates: the change over two intervals equals the integral
    of the rate, which Simpson's rule gives to fourth order. Without it, the targets are
    the next states.
    """
    inputs, targets = [], []
    for edges, states, complete, missing in recordings:
        lap = laplacian(edges, states.shape[1])
        coupled = np.stack([lap @ x for x in states])
        if missing is not None:
            coupled += missing[:, None] * (states - states.mean(axis=1, keepdims=True))
        both = np.concatenate([states, coupled], axis=-1)
        if dt is None:
            design, target = both[:-1], states[1:]
        else:
            design = (both[:-2] + 4 * both[1:-1] + both[2:]) / 6
            target = (states[2:] - states[:-2]) / (2 * dt)
        inputs.append(design[:, complete].reshape(-1, both.shape[-1]))
        targets.append(target[:, complete].reshape(-1, states.shape[-1]))
    return torch.tensor(np.concatenate(inputs)), torch.tensor(np.concatenate(targets))


class LocalStep(Step):
    """A step model with one hop, fitted at nodes with complete neighborhoods."""

    def __init__(self, recordings: list[Observed], dt: float) -> None:
        design, target = _local_regression(recordings, None)
        weights = torch.linalg.lstsq(design, target).solution.T
        # A dummy fit on the right number of channels provides the library's forecast.
        super().__init__([(r.edges, r.states) for r in recordings], 1, dt)
        self.matrices = np.stack([w.numpy() for w in weights.split(len(weights), 1)])
        operator = self.model.operator
        with torch.no_grad():
            for factor, value in zip(
                (operator.K_self, operator._coupling_factors()[0].K),
                self.matrices,
                strict=True,
            ):
                factor.copy_(torch.tensor(value))


class LocalImplicit(Implicit):
    """The implicit step, fitted at nodes with complete neighborhoods.

    ``x(t + dt) - Q (L x)(t + dt) = P x(t)`` involves a node and its neighbors only.
    """

    def __init__(self, recordings: list[Observed], dt: float) -> None:
        designs, targets = [], []
        for edges, states, complete, _ in recordings:
            lap = laplacian(edges, states.shape[1])
            coupled = np.stack([lap @ x for x in states[1:]])
            width = states.shape[-1]
            design = np.concatenate([states[:-1], coupled], axis=-1)[:, complete]
            designs.append(design.reshape(-1, 2 * width))
            targets.append(states[1:, complete].reshape(-1, width))
        design, target = (torch.tensor(np.concatenate(v)) for v in (designs, targets))
        self.dt, self.hops, self.unit, self.width = dt, 1, 1.0, target.shape[1]
        self.weights = torch.linalg.lstsq(design, target).solution.T


class LocalRate(Rate):
    """A rate model fitted by linear regression at nodes with complete neighborhoods."""

    def __init__(self, recordings: list[Observed], dt: float) -> None:
        design, target = _local_regression(recordings, dt)
        self.dt, self.hops, self.unit, self.width = dt, 1, 1.0, target.shape[1]
        self.weights = torch.linalg.lstsq(design, target).solution.T


class LocalInvariant(Invariant):
    """The shift-invariant rate model of the swing equation, fitted like ``LocalRate``."""

    def __init__(self, recordings: list[Observed], dt: float) -> None:
        design, target = _local_regression(recordings, dt)
        self.dt, self.hops, self.unit, self.width = dt, 1, 1.0, target.shape[1]
        kept = torch.linalg.lstsq(design[:, 1:], target).solution.T
        self.weights = torch.cat([torch.zeros_like(kept[:, :1]), kept], 1)


class LocalKinematic(LocalRate):
    """A model of the swing equation with known structure, fitted like ``LocalRate``.

    The angle changes at the rate of the frequency, and a uniform shift of all angles has
    no effect. Three numbers remain: damping, coupling, and coupled damping.
    """

    def __init__(self, recordings: list[Observed], dt: float) -> None:
        design, target = _local_regression(recordings, dt)
        self.dt, self.hops, self.unit, self.width = dt, 1, 1.0, 2
        fitted = torch.linalg.lstsq(design[:, 1:], target[:, 1:]).solution.T
        self.weights = torch.zeros(2, 4, dtype=torch.float64)
        self.weights[0, 1] = 1.0
        self.weights[1, 1:] = fitted[0]


class LocalSigned(LocalKinematic):
    """The kinematic model with nonnegative damping, coupling, and coupled damping.

    It is a special case of the dissipative form.
    """

    def __init__(self, recordings: list[Observed], dt: float) -> None:
        super().__init__(recordings, dt)
        design, target = _local_regression(recordings, dt)
        found, _ = nnls(-design[:, 1:].numpy(), target[:, 1].numpy())
        self.weights[1, 1:] = -torch.tensor(found)


class LocalCoupled(LocalRate):
    """A rate model that knows which channels are coupled, fitted like ``LocalRate``.

    ``coupled[i][j]`` states whether channel ``i`` of a node depends on channel ``j`` of its
    neighbors. All other entries of the coupling matrix are zero.
    """

    def __init__(
        self, recordings: list[Observed], dt: float, coupled: list[list[bool]]
    ) -> None:
        design, target = _local_regression(recordings, dt)
        self.dt, self.hops, self.unit, self.width = dt, 1, 1.0, target.shape[1]
        self.weights = torch.zeros(self.width, 2 * self.width, dtype=torch.float64)
        for channel, row in enumerate(coupled):
            kept = torch.tensor([True] * self.width + list(row))
            fitted = torch.linalg.lstsq(design[:, kept], target[:, [channel]]).solution
            self.weights[channel, kept] = fitted[:, 0]


class LocalSparse(LocalRate):
    """A rate model fitted by sparse regression, without knowledge of the structure.

    Entries below ``threshold`` are set to zero, and the others are fitted again, until the
    pattern no longer changes (sequentially thresholded least squares).
    """

    def __init__(self, recordings: list[Observed], dt: float, threshold: float) -> None:
        super().__init__(recordings, dt)
        design, target = _local_regression(recordings, dt)
        for channel in range(self.width):
            for _ in range(20):
                old = self.weights[channel] != 0
                kept = self.weights[channel].abs() >= threshold
                self.weights[channel] = 0
                if kept.any():
                    fitted = torch.linalg.lstsq(design[:, kept], target[:, [channel]])
                    self.weights[channel, kept] = fitted.solution[:, 0]
                if (kept == old).all():
                    break


def growing_mode(model: Rate, top: float) -> str:
    """Return how a model with two channels grows at large eigenvalues.

    ``real`` is a growing mode without oscillation (negative determinant), ``oscillating``
    one with it (positive trace), and ``none`` means that no mode grows beyond ``top/2``.
    """
    own, pair = np.split(model.rates().numpy(), 2, axis=1)
    values = np.linalg.eigvals(
        own + np.linspace(top / 2, top, 200)[:, None, None] * pair
    )
    first = values.flat[values.real.argmax()]
    if first.real <= 1e-9:
        return "none"
    return "oscillating" if abs(first.imag) > 1e-9 else "real"


class LocalDissipative(Dissipative):
    """The dissipative rate model, fitted like ``LocalRate``."""

    def __init__(self, recordings: list[Observed], dt: float) -> None:
        design, target = _local_regression(recordings, dt)
        self.dt, self.hops, self.unit, self.width = dt, 1, 1.0, target.shape[1]
        free = torch.linalg.lstsq(design, target).solution.T
        moment, cross = design.T @ design, design.T @ target
        energy = target.square().sum()
        self.loss = math.inf
        for form in ("energy", "loss"):
            self.form = form
            for guess in self._initial(free):
                weights = guess.clone().requires_grad_(True)
                optimizer = torch.optim.LBFGS(
                    [weights],
                    max_iter=500,
                    tolerance_grad=0.0,
                    tolerance_change=1e-15,
                    line_search_fn="strong_wolfe",
                )

                def loss() -> torch.Tensor:
                    optimizer.zero_grad()  # noqa: B023
                    rates = self._generator(weights)  # noqa: B023
                    square = ((rates @ moment) * rates).sum() - 2 * (
                        rates.T * cross
                    ).sum()
                    value = square / energy + 1
                    value.backward()
                    return value

                optimizer.step(loss)
                value = float(loss().detach())
                if value < self.loss:
                    self.loss, best = value, (form, weights.detach())
        self.form, self.weights = best


class Clamped:
    """A step model whose factor is held constant beyond the training range."""

    def __init__(self, step: Step, seen: float) -> None:
        self.step, self.seen = step, seen

    def factor(self, lam: np.ndarray) -> np.ndarray:
        """Return the one-step matrices for an array of eigenvalues."""
        return self.step.factor(np.minimum(lam, self.seen))


class Clipped:
    """A rate model whose growing modes are stopped after the fit.

    The real part of every eigenvalue of the generator that is positive is set to zero.
    """

    def __init__(self, rate: Rate) -> None:
        self.rate = rate

    def factor(self, lam: np.ndarray) -> np.ndarray:
        """Return the one-step matrices for an array of eigenvalues."""
        own, pair = np.split(self.rate.rates().numpy(), 2, axis=1)
        values, vectors = np.linalg.eig(own + np.asarray(lam)[:, None, None] * pair)
        values = np.minimum(values.real, 0) + 1j * values.imag
        maps = vectors * np.exp(self.rate.dt * values)[:, None, :]
        return (maps @ np.linalg.inv(vectors)).real


def forecast_modes(
    model: object,
    start: np.ndarray,
    edges: np.ndarray,
    steps: int = STEPS,
    basis: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Forecast in the eigenbasis of the graph, for any model on small graphs.

    ``basis`` are the eigenvalues and eigenvectors, if they are known already.
    """
    if basis is None:
        basis = np.linalg.eigh(laplacian(edges, len(start)).toarray())
    values, vectors = basis
    with np.errstate(all="ignore"):
        factor, modes, path = model.factor(values), vectors.T @ start, []
        for _ in range(steps):
            modes = np.einsum("mij,mj->mi", factor, modes)
            path.append(vectors @ modes)
    return np.stack(path)


def trial_growth(model: Step, edges: np.ndarray, nodes: int, seed: int) -> float:
    """Return by how much a forecast from a random state grows, without a reference."""
    width = model.matrices.shape[-1]
    start = np.random.default_rng(3_000_000 + seed).standard_normal((nodes, width))
    with np.errstate(all="ignore"):
        ratio = float(
            np.linalg.norm(model.forecast(start, edges)[-1]) / np.linalg.norm(start)
        )
    return ratio if math.isfinite(ratio) else math.inf


def growth(model: Step | _Fitted, top: float) -> float:
    """Return the largest spectral radius of ``factor(lam)`` for ``lam`` in ``[0, top]``."""
    maps = model.factor(np.linspace(0.0, top, 400))
    if not np.isfinite(maps).all():
        return math.inf
    return float(np.abs(np.linalg.eigvals(maps)).max())


def critical_eigenvalue(model: Step | _Fitted, limit: float) -> float:
    """Return the first ``lam`` whose growth per step exceeds ``limit``."""
    grid = np.geomspace(0.1, 1e6, 6000)
    maps = model.factor(grid)
    radius = np.full(len(grid), np.inf)
    good = np.isfinite(maps).all(axis=(1, 2))
    radius[good] = np.abs(np.linalg.eigvals(maps[good])).max(axis=1)
    above = radius > limit
    return float(grid[above.argmax()]) if above.any() else math.inf


def finite(value: object) -> object:
    """Replace infinities by ``None``, because JSON has no infinity."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value
