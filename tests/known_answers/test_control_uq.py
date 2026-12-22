"""Known-answer tests for control, filtering, adaptation, and UQ.

Each test compares the library with a result obtained another way: a
hand-written Kalman filter, a Riccati solution, a brute-force optimum, batch
weighted least squares, exact Bayesian linear regression, or empirical
coverage on data with known noise.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.adaptation import (
    JointStateTopologyObserver,
    KoopmanObserver,
    RecursiveKoopmanAdapter,
)
from koopman_graph.adaptation.impute import graph_diffuse_impute
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.operators import (
    ContinuousKoopmanOperator,
    DriftDiffusionKoopman,
    MixtureKoopmanOperator,
    ParametricKoopmanOperator,
    SwitchedKoopmanOperator,
)
from koopman_graph.uq import (
    BayesianKoopmanUQ,
    ConformalKoopmanUQ,
    EnsembleGraphKoopmanModel,
)
from koopman_graph.uq.common import snapshot_with_features

_ROTATION = torch.tensor([[0.95, 0.2], [-0.2, 0.9]])


class _AffineDecoder(nn.Module):
    """Decode ``f(z Cᵀ + b)`` node by node."""

    def __init__(
        self,
        matrix: Tensor,
        bias: Tensor | None = None,
        nonlinearity: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.matrix = matrix
        self.bias = torch.zeros(matrix.shape[0]) if bias is None else bias
        self.nonlinearity = nonlinearity
        self.latent_dim = matrix.shape[1]
        self.out_channels = matrix.shape[0]

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        del edge_index, edge_weight
        out = z @ self.matrix.T.to(z) + self.bias.to(z)
        return out if self.nonlinearity is None else self.nonlinearity(out)


def _ring(num_nodes: int) -> Tensor:
    """Bidirectional ring topology."""
    index = torch.arange(num_nodes)
    following = (index + 1) % num_nodes
    return torch.stack([torch.cat([index, following]), torch.cat([following, index])])


def _graph(x: Tensor) -> Data:
    """Wrap node features on a ring."""
    return Data(x=x, edge_index=_ring(x.shape[0]))


def _plant(
    k_matrix: Tensor,
    b_matrix: Tensor | None = None,
    *,
    bias: Tensor | None = None,
    nonlinearity: Callable[[Tensor], Tensor] | None = None,
    encode: Callable[[Tensor], Tensor] | None = None,
    **kwargs: object,
) -> GraphKoopmanModel:
    """Model with known ``K``, ``B``, and an affine decoder it can invert."""
    d = k_matrix.shape[0]
    decoder = _AffineDecoder(torch.eye(d), bias, nonlinearity)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(d, 4, d, num_layers=1),
        decoder=decoder,
        latent_dim=d,
        time_step=1.0,
        control_dim=0 if b_matrix is None else b_matrix.shape[0],
        **kwargs,  # type: ignore[arg-type]
    )
    with torch.no_grad():
        model.koopman.K.copy_(k_matrix)
        if b_matrix is not None:
            model.koopman.B.copy_(b_matrix)
    lift = encode if encode is not None else (lambda x: x - decoder.bias.to(x))
    model.encode = (  # type: ignore[method-assign]
        lambda data, *_args, **_kwargs: lift(data.x if isinstance(data, Data) else data)
    )
    return model


# --------------------------------------------------------------------- MPC


def test_mpc_first_input_matches_infinite_horizon_lqr() -> None:
    """With the Riccati terminal cost, unconstrained MPC is exactly LQR."""
    pytest.importorskip("osqp")
    linalg = pytest.importorskip("scipy.linalg")
    from koopman_graph.mpc import KoopmanMPC

    a = np.array([[1.1, 0.3], [0.0, 0.9]])
    b = np.array([[0.2], [1.0]])
    q, r = np.diag([1.0, 0.5]), np.array([[0.3]])
    riccati = linalg.solve_discrete_are(a, b, q, r)
    gain = np.linalg.solve(r + b.T @ riccati @ b, b.T @ riccati @ a)
    model = _plant(
        torch.tensor(a, dtype=torch.float32), torch.tensor(b.T, dtype=torch.float32)
    )
    x0 = np.array([1.0, -0.4])
    graph = _graph(torch.tensor(np.stack([x0, x0]), dtype=torch.float32))
    action = KoopmanMPC(model, 6, q, r, Qf=riccati).solve(graph, torch.zeros(2))
    np.testing.assert_allclose(action.numpy(), -gain @ x0, atol=1e-5)


def test_mpc_tracks_and_respects_bounds_through_a_decoder_bias() -> None:
    """An exact affine plant reaches its reference inside its output box."""
    pytest.importorskip("osqp")
    from koopman_graph.mpc import KoopmanMPC, TubeKoopmanMPC

    model = _plant(
        torch.tensor([[0.9]]), torch.tensor([[1.0]]), bias=torch.tensor([2.0])
    )
    start = _graph(torch.zeros(2, 1))
    box = {"y_min": np.array([-5.0]), "y_max": np.array([1.5])}
    controller = KoopmanMPC(model, 6, np.eye(1), 1e-4 * np.eye(1), **box)
    final = controller.rollout(start, torch.tensor([1.0]), 10)[-1]
    assert torch.allclose(final.x, torch.ones(2, 1), atol=1e-2)

    tube = TubeKoopmanMPC(
        model,
        6,
        np.eye(1),
        1e-4 * np.eye(1),
        residual_source=torch.full((6,), 0.1),
        **box,
    )
    # A reference outside the box stops at the tightened bound 1.5 - 0.1.
    snapshots = tube.rollout(start, torch.tensor([3.0]), 10)
    assert torch.allclose(snapshots[-1].x, torch.full((2, 1), 1.4), atol=1e-3)
    assert tube.evaluate(start, torch.tensor([3.0]), 10).violation_rate == 0.0


@pytest.mark.parametrize("b_value", [0.0, 0.2, -0.2])
def test_bilinear_mpc_matches_brute_force_optimum(b_value: float) -> None:
    """Sequential QP finds the optimum of ``x⁺ = (0.95 + 0.5 u) x + b u``."""
    pytest.importorskip("osqp")
    from koopman_graph.mpc import KoopmanMPC

    model = _plant(
        torch.tensor([[0.95]]), torch.tensor([[b_value]]), control_mode="bilinear"
    )
    with torch.no_grad():
        model.koopman.N.copy_(torch.tensor([[[0.5]]]))
    grid = np.linspace(-2.0, 2.0, 161)
    u0, u1, u2 = np.meshgrid(grid, grid, grid, indexing="ij")
    cost = np.zeros_like(u0)
    state = np.ones_like(u0)
    for control in (u0, u1, u2):
        cost += state**2 + 0.05 * control**2
        state = (0.95 + 0.5 * control) * state + b_value * control
    cost += state**2
    best = u0.reshape(-1)[np.argmin(cost)]

    controller = KoopmanMPC(
        model,
        3,
        np.eye(1),
        0.05 * np.eye(1),
        u_min=np.array([-2.0]),
        u_max=np.array([2.0]),
    )
    action = controller.solve(_graph(torch.ones(2, 1)), torch.zeros(1))
    assert float(action) == pytest.approx(best, abs=0.03)


def test_mpc_recovers_from_a_state_outside_the_output_box() -> None:
    """A violated current output must not make the problem infeasible."""
    pytest.importorskip("osqp")
    from koopman_graph.mpc import KoopmanMPC, TubeKoopmanMPC

    model = _plant(torch.tensor([[1.2]]), torch.tensor([[1.0]]))
    box = {"y_min": np.array([-1.0]), "y_max": np.array([1.0])}
    outside = _graph(torch.full((2, 1), 1.01))
    strong = KoopmanMPC(model, 4, np.eye(1), 1e-3 * np.eye(1), **box)
    assert float(strong.solve(outside, torch.zeros(1))) == pytest.approx(
        -1.212, abs=0.01
    )

    # Weak inputs: the box is unreachable at first, yet recovery is possible.
    weak = TubeKoopmanMPC(
        model,
        4,
        np.eye(1),
        1e-3 * np.eye(1),
        residual_source=torch.full((4,), 0.05),
        u_min=np.array([-0.5]),
        u_max=np.array([0.5]),
        **box,
    )
    far = _graph(torch.full((2, 1), 2.0))
    trajectory = [float(s.x[0, 0]) for s in weak.rollout(far, torch.zeros(1), 8)]
    assert trajectory[0] == pytest.approx(1.2 * 2.0 - 0.5, abs=1e-4)
    assert trajectory[-1] < 2.0
    report = weak.evaluate(far, torch.zeros(1), 8)
    assert 0.0 < report.feasibility_rate < 1.0

    raising = KoopmanMPC(
        model,
        4,
        np.eye(1),
        np.eye(1),
        u_min=np.array([-0.5]),
        u_max=np.array([0.5]),
        **box,
    )
    with pytest.raises(RuntimeError, match="QP solve failed"):
        raising.solve(far, torch.zeros(1))
    raising.on_infeasible = "soften"
    assert float(raising.solve(far, torch.zeros(1))) == pytest.approx(-0.5, abs=1e-4)


def test_tube_report_scores_the_plant_not_its_reconstruction() -> None:
    """A saturating encoder cannot hide a violation; node violations show."""
    pytest.importorskip("osqp")
    from koopman_graph.mpc import TubeKoopmanMPC

    def _tube(model: GraphKoopmanModel) -> TubeKoopmanMPC:
        return TubeKoopmanMPC(
            model,
            3,
            np.eye(1),
            np.eye(1),
            residual_source=torch.zeros(3),
            y_min=np.array([-1.0]),
            y_max=np.array([1.0]),
        )

    k_matrix, b_matrix = torch.tensor([[0.9]]), torch.tensor([[1.0]])
    saturating = _plant(k_matrix, b_matrix, encode=lambda x: x.clamp(-0.9, 0.9))
    stuck = _tube(saturating).evaluate(
        _graph(torch.zeros(2, 1)),
        torch.zeros(1),
        4,
        plant=lambda _graph_in, _control: _graph(torch.full((2, 1), 5.0)),
    )
    assert stuck.violation_rate == 1.0

    opposed = _tube(_plant(k_matrix, b_matrix)).evaluate(
        _graph(torch.tensor([[5.0], [-5.0]])), torch.zeros(1), 4
    )
    assert opposed.violation_rate == 0.0
    assert opposed.node_violation_rate == 1.0


def test_decoder_jacobian_is_accurate_for_large_outputs() -> None:
    """The output map keeps full precision when outputs are of order 1000."""
    pytest.importorskip("osqp")
    from koopman_graph.mpc import KoopmanMPC

    linalg = pytest.importorskip("scipy.linalg")
    a, b = np.array([[0.9]]), np.array([[1.0]])
    riccati = linalg.solve_discrete_are(a, b, np.eye(1), np.eye(1))
    gain = float((b.T @ riccati @ a / (1.0 + b.T @ riccati @ b))[0, 0])
    offset = torch.tensor([1000.0])
    model = _plant(torch.tensor([[0.9]]), torch.tensor([[1.0]]), bias=offset)
    controller = KoopmanMPC(model, 5, np.eye(1), np.eye(1), Qf=riccati)
    action = controller.solve(_graph(torch.full((2, 1), 1001.0)), offset)
    assert float(action) == pytest.approx(-gain, abs=1e-3)


def test_output_map_survives_a_decoder_that_blocks_autograd() -> None:
    """Central differences replace autograd instead of a silent zero map."""
    pytest.importorskip("osqp")
    from koopman_graph.mpc.controller import _linearize_output

    model = _plant(
        torch.eye(2),
        torch.ones(1, 2),
        bias=torch.tensor([5.0, -3.0]),
        nonlinearity=lambda x: (2.0 * x).detach(),
    )
    c_mat, offset = _linearize_output(
        model,
        torch.tensor([[0.1, 0.2], [0.3, 0.6]]),
        edge_index=_ring(2),
        edge_weight=None,
    )
    np.testing.assert_allclose(c_mat, 2.0 * np.eye(2), atol=2e-3)
    np.testing.assert_allclose(offset, [10.0, -6.0], atol=2e-3)


def test_node_wise_conformal_margins_reach_the_mpc() -> None:
    """Per-node half-widths tighten by their maximum instead of crashing."""
    pytest.importorskip("osqp")
    from koopman_graph.mpc import KoopmanMPC

    model = _plant(torch.tensor([[0.9]]), torch.tensor([[1.0]]))
    generator = torch.Generator().manual_seed(0)
    scales = torch.tensor([[0.1], [0.4], [0.2]])
    sequences = [
        [_graph(scales * torch.randn(3, 1, generator=generator)) for _ in range(3)]
        for _ in range(12)
    ]
    uq = ConformalKoopmanUQ(model, score="node_wise").calibrate(
        sequences, steps=2, controls=[[torch.zeros(1)] * 2] * 12
    )
    controller = KoopmanMPC(
        model,
        2,
        np.eye(1),
        1e-6 * np.eye(1),
        y_max=np.array([3.0]),
        constraint_tightening=uq,
    )
    action = controller.solve(_graph(torch.zeros(3, 1)), torch.tensor([9.0]))
    assert float(action) == pytest.approx(3.0 - float(uq.quantiles[0].max()), abs=1e-3)


# --------------------------------------------------------------- filtering


def _simulate(
    observe: Callable[[Tensor], Tensor],
    *,
    steps: int,
    process: float,
    measurement: float,
    nodes: int = 3,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """Latents of ``_ROTATION`` with noise, and noisy observations of them."""
    generator = torch.Generator().manual_seed(seed)
    state = torch.randn(nodes, 2, generator=generator)
    latents, observations = [], []
    for _ in range(steps):
        latents.append(state)
        noise = torch.randn(nodes, 2, generator=generator)
        observations.append(observe(state) + math.sqrt(measurement) * noise)
        kick = torch.randn(nodes, 2, generator=generator)
        state = state @ _ROTATION.T + math.sqrt(process) * kick
    return torch.stack(latents), torch.stack(observations)


def _extended_kalman(
    observations: Tensor,
    observe: Callable[[Tensor], Tensor],
    start: Tensor,
    *,
    process: float,
    measurement: float,
) -> Tensor:
    """Hand-written EKF for one node with the Joseph update."""
    k_matrix = _ROTATION.double()
    eye = torch.eye(2, dtype=torch.float64)
    mean, cov = start.double(), eye.clone()
    estimates = []
    for t, measured in enumerate(observations.double()):
        if t > 0:
            mean = k_matrix @ mean
            cov = k_matrix @ cov @ k_matrix.T + process * eye
        jacobian = torch.autograd.functional.jacobian(observe, mean)
        innovation_cov = jacobian @ cov @ jacobian.T + measurement * eye
        gain = cov @ jacobian.T @ torch.linalg.inv(innovation_cov)
        mean = mean + gain @ (measured - observe(mean))
        keep = eye - gain @ jacobian
        cov = keep @ cov @ keep.T + measurement * gain @ gain.T
        estimates.append(mean)
    return torch.stack(estimates)


@pytest.mark.parametrize("decoder", ["affine", "tanh"])
def test_decoder_jacobian_filter_matches_hand_written_ekf(decoder: str) -> None:
    """The EKF residual is ``x - decode(z)``, for any smooth decoder."""
    process, measurement = 1e-3, 1e-2
    bias = torch.tensor([2.0, -1.0]) if decoder == "affine" else None
    nonlinearity = None if decoder == "affine" else torch.tanh

    def _observe(z: Tensor) -> Tensor:
        shifted = z if bias is None else z + bias.to(z)
        return shifted if nonlinearity is None else nonlinearity(shifted)

    encode = None if bias is not None else (lambda x: torch.atanh(x.clamp(-0.99, 0.99)))
    model = _plant(_ROTATION, bias=bias, nonlinearity=nonlinearity, encode=encode)
    latents, observations = _simulate(
        _observe, steps=30, process=process, measurement=measurement
    )
    result = KoopmanObserver(
        model,
        process_noise=process,
        observation_noise=measurement,
        observation_model="decoder_jacobian",
    ).filter(GraphSnapshotSequence([_graph(x) for x in observations]))
    start = model.encode(_graph(observations[0]))
    expected = torch.stack(
        [
            _extended_kalman(
                observations[:, node],
                _observe,
                start[node],
                process=process,
                measurement=measurement,
            )
            for node in range(3)
        ],
        dim=1,
    )
    torch.testing.assert_close(result.latents.double(), expected, atol=1e-4, rtol=0.0)
    error = (result.latents[5:] - latents[5:]).square().mean().sqrt()
    assert float(error) < 0.1


def test_observer_uses_the_step_of_a_state_dependent_operator() -> None:
    """A gated mixture advances by its own map, not by its map at zero."""
    mixture = MixtureKoopmanOperator(2, 2)
    with torch.no_grad():
        mixture.modes[0].K.copy_(0.9 * torch.eye(2))
        mixture.modes[1].K.copy_(-0.9 * torch.eye(2))
        mixture.gate.weight.copy_(torch.tensor([[3.0, 0.0], [-3.0, 0.0]]))
        mixture.gate.bias.zero_()
    model = _plant(torch.eye(2))
    model.koopman = mixture
    state = torch.ones(2, 2)
    snapshots = [state]
    for _ in range(4):
        snapshots.append(mixture.advance(snapshots[-1]).detach())
    # Measurements are nearly ignored, so the filter must follow the operator.
    observer = KoopmanObserver(
        model, process_noise=1e-8, observation_noise=1e4, initial_covariance=1e-6
    )
    result = observer.filter(GraphSnapshotSequence([_graph(x) for x in snapshots]))
    torch.testing.assert_close(
        result.latents, torch.stack(snapshots), atol=1e-4, rtol=0.0
    )


def test_filter_bridges_timesteps_without_observations() -> None:
    """With nothing measured, moments follow ``K P Kᵀ + Q`` alone."""
    _, observations = _simulate(lambda z: z, steps=6, process=1e-3, measurement=1e-2)
    masks = torch.ones(6, 3, dtype=torch.bool)
    masks[3:5] = False
    sequence = GraphSnapshotSequence(
        [_graph(x) for x in observations], observation_masks=masks
    )
    result = KoopmanObserver(_plant(_ROTATION), process_noise=1e-3).filter(sequence)
    transition = torch.kron(torch.eye(3), _ROTATION)
    for t in (3, 4):
        torch.testing.assert_close(
            result.latents[t], result.latents[t - 1] @ _ROTATION.T
        )
        previous = result.covariances[t - 1]
        torch.testing.assert_close(
            result.covariances[t],
            transition @ previous @ transition.T + 1e-3 * torch.eye(6),
        )


def test_masked_values_never_influence_imputation() -> None:
    """Held-out truths and NaN placeholders do not leak into estimates."""
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    mask = torch.tensor([True, False, False, True])
    base = torch.tensor([[1.0], [0.0], [0.0], [4.0]])
    leaked = torch.tensor([[1.0], [70.0], [float("nan")], [4.0]])
    filled = graph_diffuse_impute(base, mask, edge_index, iterations=60)
    assert torch.equal(
        filled, graph_diffuse_impute(leaked, mask, edge_index, iterations=60)
    )
    # The harmonic interpolant between 1 and 4 on a path is linear.
    expected = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    torch.testing.assert_close(filled, expected, atol=1e-4, rtol=0.0)


def test_diffusion_warm_start_reaches_the_encoder() -> None:
    """The option must change what a neighbor-mixing encoder sees."""
    model = _plant(
        _ROTATION,
        encode=lambda x: 0.5 * x + 0.25 * (torch.roll(x, 1, 0) + torch.roll(x, -1, 0)),
    )
    _, observations = _simulate(
        lambda z: z, steps=6, process=1e-3, measurement=1e-2, nodes=4
    )
    masks = torch.ones(6, 4, dtype=torch.bool)
    masks[:, 2] = False
    sequence = GraphSnapshotSequence(
        [_graph(x) for x in observations], observation_masks=masks
    )
    plain = KoopmanObserver(model).filter(sequence).latents
    warm = KoopmanObserver(model, graph_diffusion_warm_start=True).filter(sequence)
    assert float((plain - warm.latents).abs().max()) > 1e-3


# -------------------------------------------------------------- adaptation


def _weighted_least_squares(
    sources: Tensor,
    targets: Tensor,
    weights: Tensor,
    prior: float,
) -> Tensor:
    """Batch solution of ``min Σ w ‖y - z Kᵀ‖² + prior ‖K‖²``."""
    z, y = sources.double(), targets.double()
    gram = z.T @ (weights[:, None] * z) + prior * torch.eye(z.shape[1]).double()
    return torch.linalg.solve(gram, z.T @ (weights[:, None] * y)).T


def test_rls_forgets_once_per_snapshot() -> None:
    """RLS equals batch WLS weighted per snapshot, in any node order."""
    generator = torch.Generator().manual_seed(0)
    steps, nodes, forgetting = 40, 60, 0.95
    sources = torch.randn(steps, nodes, 2, generator=generator)
    noise = 0.5 * torch.randn(steps, nodes, 2, generator=generator)
    targets = sources @ _ROTATION.T + noise
    order = torch.randperm(nodes, generator=generator)

    def _run(permutation: Tensor) -> Tensor:
        adapter = RecursiveKoopmanAdapter(
            2, forgetting_factor=forgetting, initial_k=torch.zeros(2, 2)
        )
        for z, y in zip(sources, targets, strict=True):
            adapter.update(z[permutation], y[permutation])
        return adapter.discrete_matrix

    estimate = _run(torch.arange(nodes))
    ages = torch.arange(steps - 1, -1, -1).double().repeat_interleave(nodes)
    expected = _weighted_least_squares(
        sources.reshape(-1, 2),
        targets.reshape(-1, 2),
        forgetting**ages,
        forgetting**steps / 1e3,
    )
    torch.testing.assert_close(estimate.double(), expected, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(_run(order), estimate, atol=1e-6, rtol=0.0)


def test_rls_does_not_wind_up_at_a_steady_state() -> None:
    """A settled, noisy trajectory leaves the learned operator alone."""
    generator = torch.Generator().manual_seed(1)
    adapter = RecursiveKoopmanAdapter(2, initial_k=torch.eye(2))
    state = torch.randn(50, 2, generator=generator)
    for _ in range(1500):
        following = state @ _ROTATION.T
        jitter = 1e-4 * torch.randn(2, 50, 2, generator=generator)
        adapter.update(state + jitter[0], following + jitter[1])
        state = following
    error = torch.linalg.norm(adapter.discrete_matrix - _ROTATION)
    assert float(error) < 1e-2

    # Identical rows excite one direction only.
    frozen = RecursiveKoopmanAdapter(4)
    row = torch.randn(1, 4, generator=generator).expand(100, 4)
    for _ in range(400):
        frozen.update(row, row)
    assert torch.allclose(frozen.discrete_matrix, torch.eye(4), atol=1e-4)
    assert torch.linalg.eigvalsh(frozen.covariance).max() <= 1e3 * (1 + 1e-5)


def test_rls_continuous_seed_and_irregular_intervals() -> None:
    """Data that agree with the generator must not move it."""
    generator = torch.Generator().manual_seed(2)
    drift = torch.diag(torch.tensor([-0.5, -1.0, -2.0, -3.0]))
    drift = drift + 0.1 * torch.randn(4, 4, generator=generator)
    operator = ContinuousKoopmanOperator(4)
    operator.set_dense_matrix(drift)

    def _step(z: Tensor, delta_t: float) -> Tensor:
        return z @ torch.linalg.matrix_exp(drift * delta_t).T

    # Two rows cannot determine a 4 x 4 map: the rest must come from the seed.
    adapter = RecursiveKoopmanAdapter.from_operator(operator, mode="continuous")
    z = torch.randn(2, 4, generator=generator)
    adapter.update(z, _step(z, 0.1), delta_t=0.1)
    torch.testing.assert_close(adapter.generator_matrix, drift, atol=1e-3, rtol=0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for index in range(60):
            delta_t = 0.05 if index % 2 else 0.2
            z = torch.randn(6, 4, generator=generator)
            adapter.update(z, _step(z, delta_t), delta_t=delta_t)
    torch.testing.assert_close(adapter.generator_matrix, drift, atol=1e-3, rtol=0.0)


def test_rls_warns_when_an_interval_change_has_no_logarithm() -> None:
    """A propagator with a negative eigenvalue has no real generator."""
    adapter = RecursiveKoopmanAdapter(2, mode="continuous", forgetting_factor=1.0)
    generator = torch.Generator().manual_seed(8)
    flip = torch.diag(torch.tensor([-0.5, 0.8]))
    z = torch.randn(20, 2, generator=generator)
    adapter.update(z, z @ flip.T, delta_t=0.1)
    with pytest.warns(RuntimeWarning, match="cannot be moved"):
        adapter.update(z, z @ flip.T, delta_t=0.2)
    torch.testing.assert_close(adapter.discrete_matrix, flip, atol=1e-3, rtol=0.0)


def test_joint_observer_recovers_a_generator_from_irregular_samples() -> None:
    """The continuous path identifies ``L`` across unequal intervals."""
    drift = torch.tensor([[-0.3, 1.0], [-1.0, -0.2]])
    generator = torch.Generator().manual_seed(9)
    intervals = torch.where(torch.arange(119) % 3 == 0, 0.05, 0.15)
    timestamps = torch.cat([torch.zeros(1), torch.cumsum(intervals, dim=0)])
    state = torch.randn(4, 2, generator=generator)
    snapshots = [_graph(state)]
    for delta_t in intervals:
        kick = torch.randn(4, 2, generator=generator) * math.sqrt(0.1 * float(delta_t))
        state = state @ torch.linalg.matrix_exp(drift * delta_t).T + kick
        snapshots.append(_graph(state + 0.01 * torch.randn(4, 2, generator=generator)))
    model = GraphKoopmanModel(
        encoder=GNNEncoder(2, 4, 2, num_layers=1),
        decoder=_AffineDecoder(torch.eye(2)),
        latent_dim=2,
        time_step=0.1,
        dynamics_mode="continuous",
    )
    model.koopman.set_dense_matrix(-0.1 * torch.eye(2))
    model.encode = lambda data, *_a, **_k: data.x  # type: ignore[method-assign]
    JointStateTopologyObserver(
        model,
        process_noise=0.01,
        observation_noise=1e-4,
        rls_forgetting_factor=1.0,
    ).filter_and_adapt(GraphSnapshotSequence(snapshots, timestamps=timestamps))
    assert float(torch.linalg.norm(model.koopman.L.detach() - drift)) < 0.25


def test_joint_observer_is_not_biased_toward_its_starting_operator() -> None:
    """One call recovers ``K`` although the filter starts from ``K = I``."""
    process, measurement = 1e-3, 1e-2
    _, observations = _simulate(
        lambda z: z, steps=150, process=process, measurement=measurement, nodes=4
    )
    model = _plant(torch.eye(2))
    JointStateTopologyObserver(
        model,
        process_noise=process,
        observation_noise=measurement,
        rls_forgetting_factor=1.0,
    ).filter_and_adapt(GraphSnapshotSequence([_graph(x) for x in observations]))
    # The starting error is 0.31; filtering then regressing leaves 0.1.
    assert float(torch.linalg.norm(model.koopman.K.detach() - _ROTATION)) < 0.03


@pytest.mark.parametrize("networked", [True, False])
def test_joint_observer_accounts_for_controls(networked: bool) -> None:
    """A constant input must not be absorbed into the operator."""
    b_matrix = torch.tensor([[1.0, -0.5]])
    k_self = torch.tensor([[0.6, 0.1], [-0.1, 0.5]])
    k_nbr = torch.tensor([[0.3, 0.0], [0.05, 0.3]])
    if networked:
        model = GraphKoopmanModel(
            encoder=GNNEncoder(2, 4, 2, num_layers=1),
            decoder=_AffineDecoder(torch.eye(2)),
            latent_dim=2,
            time_step=1.0,
            control_dim=1,
            koopman="graph",
        )
        model.koopman.set_dense_matrices(k_self, k_nbr, control_matrix=b_matrix)
        model.encode = lambda data, *_a, **_k: data.x  # type: ignore[method-assign]
    else:
        model = _plant(k_self, b_matrix)
    generator = torch.Generator().manual_seed(3)
    state = torch.randn(5, 2, generator=generator)
    controls = torch.ones(300, 1)
    snapshots = []
    for control in controls:
        snapshots.append(_graph(state))
        with torch.no_grad():
            state = model.koopman.advance(state, control=control, edge_index=_ring(5))
        state = state + 0.1 * torch.randn(5, 2, generator=generator)
    observer = JointStateTopologyObserver(
        model,
        process_noise=1e-2,
        observation_noise=1e-6,
        rls_forgetting_factor=1.0,
    )
    observer.filter_and_adapt(GraphSnapshotSequence(snapshots, control_inputs=controls))
    if networked:
        error = torch.linalg.norm(model.koopman.K_self - k_self)
        error = error + torch.linalg.norm(model.koopman.K_nbr - k_nbr)
        assert float(error) < 0.12
    else:
        assert float(torch.linalg.norm(model.koopman.K - k_self)) < 0.06


# --------------------------------------------------------------- conformal


def _zero_forecaster() -> GraphKoopmanModel:
    """Model that always forecasts zero, so residuals are the targets."""
    model = _plant(torch.eye(1))

    def _predict(initial_graph: Data, steps: int, **_kwargs: object) -> list[Data]:
        zeros = torch.zeros_like(initial_graph.x)
        return [snapshot_with_features(initial_graph, zeros) for _ in range(steps)]

    model.predict = _predict  # type: ignore[method-assign]
    return model


def _residual_sequences(
    count: int,
    scales: Tensor,
    generator: torch.Generator,
) -> list[list[Data]]:
    """One-step trajectories with Gaussian residuals of known scale."""
    origin = _graph(torch.zeros(scales.shape[0], 1))
    return [
        [
            origin,
            _graph(scales[:, None] * torch.randn(len(scales), 1, generator=generator)),
        ]
        for _ in range(count)
    ]


def _normal_coverage(half_width: Tensor, scales: Tensor) -> Tensor:
    """Probability that ``N(0, scale²)`` lies within the half-width."""
    return torch.erf(half_width.double() / scales.double() / math.sqrt(2.0))


@pytest.mark.parametrize("unit", [1.0, 1000.0])
def test_adaptive_conformal_starts_calibrated_in_any_unit(unit: float) -> None:
    """Default ACI covers about 90 % right after calibration."""
    generator = torch.Generator().manual_seed(0)
    model, scales = _zero_forecaster(), torch.full((4,), unit)
    coverage = []
    for _ in range(12):
        uq = ConformalKoopmanUQ(model, method="adaptive", score="node_wise")
        uq.calibrate(_residual_sequences(60, scales, generator), steps=1, alpha=0.1)
        coverage.append(_normal_coverage(uq.quantiles[0], scales))
    assert float(torch.cat(coverage).mean()) == pytest.approx(0.9, abs=0.03)


def test_adaptive_conformal_tracks_drift_through_update() -> None:
    """Long-run miscoverage stays at ``alpha`` while the noise quadruples."""
    generator = torch.Generator().manual_seed(1)
    uq = ConformalKoopmanUQ(_zero_forecaster(), method="adaptive", gamma=0.02)
    uq.calibrate(_residual_sequences(60, torch.ones(3), generator), steps=1, alpha=0.1)
    frozen = float(uq.quantiles[0])
    origin = _graph(torch.zeros(3, 1))
    misses, frozen_misses = [], []
    for step in range(1200):
        scale = 1.0 + 3.0 * min(step / 600, 1.0)
        outcome = _graph(scale * torch.randn(3, 1, generator=generator))
        uq.predict_interval(origin, steps=1)
        misses.append(bool(uq.update(outcome)))
        frozen_misses.append(float(outcome.x.abs().max()) > frozen)
    assert np.mean(misses) == pytest.approx(0.1, abs=0.02)
    assert np.mean(misses[600:]) == pytest.approx(0.1, abs=0.03)
    assert np.mean(frozen_misses[600:]) > 0.6


def test_smoothing_keeps_per_node_coverage() -> None:
    """Every node keeps 90 % when a noisy node sits beside quiet ones."""
    generator = torch.Generator().manual_seed(2)
    model, scales = _zero_forecaster(), torch.tensor([1.0, 0.1, 0.1, 0.1])
    coverage = []
    for _ in range(40):
        uq = ConformalKoopmanUQ(model, score="node_wise", neighbor_smoothing=0.5)
        uq.calibrate(_residual_sequences(40, scales, generator), steps=1, alpha=0.1)
        coverage.append(_normal_coverage(uq.quantiles[0], scales))
    per_node = torch.stack(coverage).mean(dim=0)
    assert float(per_node.min()) > 0.88
    assert float(per_node.max()) < 0.95


def test_split_conformal_refuses_too_few_scores() -> None:
    """The rank rule needs ``n >= 9`` at 90 %; nine scores suffice."""
    generator = torch.Generator().manual_seed(3)
    model, scales = _zero_forecaster(), torch.ones(2)
    for count in (2, 8):
        with pytest.raises(ValueError, match="at least 9 sequences"):
            ConformalKoopmanUQ(model).calibrate(
                _residual_sequences(count, scales, generator), steps=1, alpha=0.1
            )
    sequences = _residual_sequences(9, scales, generator)
    uq = ConformalKoopmanUQ(model).calibrate(sequences, steps=1, alpha=0.1)
    largest = max(float(sequence[1].x.abs().max()) for sequence in sequences)
    assert float(uq.quantiles[0]) == pytest.approx(largest)


# ------------------------------------------------------- Bayes, ensembles


def _autoregressive_data(
    noise: float, seed: int, trajectories: int
) -> list[list[Data]]:
    """Trajectories of ``z⁺ = z Kᵀ + noise`` on six nodes."""
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(trajectories):
        state = torch.randn(6, 2, generator=generator)
        snapshots = []
        for _ in range(20):
            snapshots.append(_graph(state))
            kick = torch.randn(6, 2, generator=generator)
            state = state @ _ROTATION.T + noise * kick
        out.append(snapshots)
    return out


def test_laplace_posterior_is_exact_bayesian_linear_regression() -> None:
    """Row covariances equal ``(τ I + ZᵀZ / σ²)⁻¹`` and shrink with data."""
    data = _autoregressive_data(0.1, seed=0, trajectories=3)
    sources = torch.cat([s[t].x for s in data for t in range(19)]).double()
    targets = torch.cat([s[t + 1].x for s in data for t in range(19)]).double()
    solution = torch.linalg.lstsq(sources, targets).solution.T
    model = _plant(solution.float())

    known = BayesianKoopmanUQ(model, observation_noise=0.1, prior_precision=2.0)
    posterior = known.fit_posterior(data)
    exact = torch.linalg.inv(2.0 * torch.eye(2).double() + sources.T @ sources / 0.1**2)
    assert posterior.row_covariances is not None
    for row in posterior.row_covariances:
        torch.testing.assert_close(row, exact, rtol=1e-4, atol=0.0)
    marginal = torch.diagonal(exact).repeat(2).float()
    torch.testing.assert_close(posterior.diag_variance, marginal, rtol=1e-4, atol=0.0)

    # By default the noise comes from the residuals of the least-squares fit.
    estimated = BayesianKoopmanUQ(model).fit_posterior(data)
    residual = targets - sources @ solution.T
    unbiased = (residual.square().sum(dim=0) / (len(sources) - 2)).sqrt()
    assert estimated.noise_std is not None
    torch.testing.assert_close(
        estimated.noise_std.double(), unbiased, rtol=1e-3, atol=0.0
    )


def test_laplace_posterior_contracts_when_the_model_is_exact() -> None:
    """Noise-free data leave no spread in the forecast."""
    model = _plant(_ROTATION)
    uq = BayesianKoopmanUQ(model, n_samples=64)
    uq.fit_posterior(_autoregressive_data(0.0, seed=1, trajectories=2))
    interval = uq.sample_forecast(
        _graph(torch.ones(6, 2)), 10, generator=torch.Generator().manual_seed(0)
    )
    width = (interval.upper[-1].x - interval.lower[-1].x).max()
    assert float(width) < 1e-3


def test_laplace_factor_blocks_match_a_joint_graph_regression() -> None:
    """Graph factors share one regression on ``[z, Â z]``."""
    model = GraphKoopmanModel(
        encoder=GNNEncoder(2, 4, 2, num_layers=1),
        decoder=_AffineDecoder(torch.eye(2)),
        latent_dim=2,
        time_step=1.0,
        koopman="graph",
    )
    model.encode = lambda data, *_a, **_k: data.x  # type: ignore[method-assign]
    data = _autoregressive_data(0.1, seed=4, trajectories=2)
    posterior = BayesianKoopmanUQ(model, observation_noise=0.5).fit_posterior(data)
    shift = torch.zeros(6, 6)
    edges = _ring(6)
    shift[edges[0], edges[1]] = 0.5  # every ring node has degree two
    rows = [torch.cat([s.x, shift @ s.x], dim=1) for seq in data for s in seq[:-1]]
    design = torch.cat(rows).double()
    exact = torch.linalg.inv(torch.eye(4).double() + design.T @ design / 0.25)
    assert posterior.row_covariances is not None
    torch.testing.assert_close(
        posterior.row_covariances[0], exact, rtol=1e-4, atol=1e-7
    )


class _ConstantForecaster(nn.Module):
    """Stand-in decoder that returns fixed node values."""

    def __init__(self, values: Tensor) -> None:
        super().__init__()
        self.values = values
        self.latent_dim = 1
        self.out_channels = 1

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        del z, edge_index, edge_weight
        return self.values


def _ensemble(member_values: Tensor) -> EnsembleGraphKoopmanModel:
    """Ensemble whose members forecast the given ``(M, N, 1)`` values."""
    members = []
    for values in member_values:
        model = _plant(torch.eye(1))
        model.decoder = _ConstantForecaster(values)
        members.append(model)
    return EnsembleGraphKoopmanModel(members)


@pytest.mark.parametrize("members", [3, 5])
def test_ensemble_interval_covers_for_few_members(members: int) -> None:
    """A truth drawn like one more member is covered 90 % of the time."""
    generator = torch.Generator().manual_seed(5)
    nodes = 20_000
    ensemble = _ensemble(torch.randn(members, nodes, 1, generator=generator))
    truth = torch.randn(nodes, 1, generator=generator)
    interval = ensemble.predict_interval(_graph(torch.zeros(nodes, 1)), 1, level=0.9)
    inside = (truth >= interval.lower[0].x) & (truth <= interval.upper[0].x)
    assert float(inside.double().mean()) == pytest.approx(0.9, abs=0.01)


def test_ensemble_residual_variance_restores_coverage_of_noisy_data() -> None:
    """The residual term is estimated net of the members' own spread."""
    generator = torch.Generator().manual_seed(6)
    nodes = 4000
    ensemble = _ensemble(0.5 * torch.randn(5, nodes, 1, generator=generator))
    # Truth: one more member-like draw, plus observation noise of scale 2.
    signal = 0.5 * torch.randn(nodes, 1, generator=generator)

    def _observation() -> Data:
        return _graph(signal + 2.0 * torch.randn(nodes, 1, generator=generator))

    start = _graph(torch.zeros(nodes, 1))
    ensemble.calibrate_residuals([[start, _observation()] for _ in range(3)], steps=1)
    assert ensemble.residual_variance is not None
    assert float(ensemble.residual_variance) == pytest.approx(4.0, rel=0.05)
    interval = ensemble.predict_interval(start, 1, level=0.9)
    target = _observation().x
    inside = (target >= interval.lower[0].x) & (target <= interval.upper[0].x)
    assert float(inside.double().mean()) == pytest.approx(0.9, abs=0.02)


# --------------------------------------------------------------- operators


def _shear_pair(bank: nn.ModuleList) -> None:
    """Two maps of radius 0.9 whose mix and product are both unstable."""
    with torch.no_grad():
        bank[0].K.copy_(torch.tensor([[0.9, 2.0], [0.0, 0.9]]))
        bank[1].K.copy_(torch.tensor([[0.9, 0.0], [2.0, 0.9]]))


def test_bank_bounds_hold_for_mixing_and_switching() -> None:
    """Bounds of operator banks are at least the rates they claim to bound."""
    mixture = MixtureKoopmanOperator(2, 2)
    switched = SwitchedKoopmanOperator(2, 2)
    parametric = ParametricKoopmanOperator(2, 2)
    for operator in (mixture, switched, parametric):
        _shear_pair(operator.modes)
    first, second = (mode.K.detach() for mode in mixture.modes)

    def _radius(matrix: Tensor) -> float:
        return float(torch.linalg.eigvals(matrix).abs().max())

    mixed = _radius(0.5 * (first + second))
    assert mixed == pytest.approx(1.9)
    assert float(mixture.bound_metric()) >= mixed
    assert float(parametric.bound_metric()) >= mixed
    assert float(switched.bound_metric()) >= math.sqrt(_radius(first @ second))
    assert switched.stability_certificate() is None

    # A bank that contracts in one norm is certified for any switching.
    with torch.no_grad():
        for mode, angle in zip(switched.modes, (0.3, 1.1), strict=True):
            cos, sin = 0.8 * math.cos(angle), 0.8 * math.sin(angle)
            mode.K.copy_(torch.tensor([[cos, -sin], [sin, cos]]))
    certificate = switched.stability_certificate()
    assert certificate is not None
    assert float(certificate.margin) == pytest.approx(0.2, abs=1e-6)


def test_switched_operator_learns_both_regimes() -> None:
    """Plain gradient training identifies a two-regime map and its gate.

    The seed is one of those that reach the global optimum; others can stop at
    a worse partition.
    """
    regimes = (_ROTATION, torch.tensor([[0.9, -0.6], [0.2, 0.9]]))
    generator = torch.Generator().manual_seed(1)
    states = torch.randn(80, 1, 2, generator=generator)
    targets = torch.stack(
        [z @ regimes[0 if float(z[0, 0]) > 0 else 1].T for z in states]
    )
    torch.manual_seed(1)
    operator = SwitchedKoopmanOperator(2, 2)
    optimizer = torch.optim.Adam(operator.parameters(), lr=0.03)

    def _loss() -> Tensor:
        errors = [
            (operator.advance(z) - y).square().mean()
            for z, y in zip(states, targets, strict=True)
        ]
        return torch.stack(errors).mean()

    for _ in range(120):
        optimizer.zero_grad()
        _loss().backward()
        optimizer.step()
    pooled = _weighted_least_squares(
        states[:, 0], targets[:, 0], torch.ones(80).double(), 0.0
    )
    single_map = (states[:, 0].double() @ pooled.T - targets[:, 0]).square().mean()
    assert float(_loss()) < 0.1 * float(single_map)


def test_fit_moves_every_mode_and_the_gate_of_a_switched_model() -> None:
    """``koopman="switched"`` no longer trains mode 0 alone."""
    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(1, 8, 3),
        decoder=GNNDecoder(3, 8, 1),
        latent_dim=3,
        time_step=1.0,
        koopman="switched",
    )
    before = {k: v.detach().clone() for k, v in model.koopman.named_parameters()}
    state = torch.randn(5, 1)
    snapshots = []
    for _ in range(16):
        snapshots.append(_graph(state))
        state = 0.9 * state + 0.1 * torch.sin(3 * state)
    model.fit(GraphSnapshotSequence(snapshots), epochs=8)
    gate = model.koopman.gate.weight.detach()
    assert not torch.equal(gate, before["gate.weight"])


def test_switched_checkpoints_without_a_latch_load_as_mode_zero() -> None:
    """Older state dicts keep predicting with the only mode they trained."""
    source = SwitchedKoopmanOperator(2, 2, gating="latched")
    state = {k: v for k, v in source.state_dict().items() if k != "latched_mode"}
    target = SwitchedKoopmanOperator(2, 2)
    target.load_state_dict(state)
    assert target.gating == "latched"
    z = torch.randn(3, 2)
    torch.testing.assert_close(target.advance(z), source.modes[0].advance(z))


@pytest.mark.parametrize("with_validation", [False, True])
def test_validation_does_not_freeze_low_rank_bilinear_factors(
    with_validation: bool,
) -> None:
    """A no-grad pass must not leave a detached coupling for training."""

    def _sequence(seed: int) -> GraphSnapshotSequence:
        generator = torch.Generator().manual_seed(seed)
        state = torch.randn(5, 1, generator=generator)
        controls = 2.0 * torch.rand(10, 1, generator=generator) - 1.0
        snapshots = []
        for control in controls:
            snapshots.append(_graph(state))
            state = 0.8 * state + 0.6 * control * state + 0.1
        return GraphSnapshotSequence(snapshots, control_inputs=controls)

    torch.manual_seed(0)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(1, 8, 3),
        decoder=GNNDecoder(3, 8, 1),
        latent_dim=3,
        time_step=1.0,
        control_dim=1,
        control_mode="bilinear",
        bilinear_rank=2,
    )
    with torch.no_grad():
        model.koopman.P.normal_(std=0.1)
        model.koopman.Q.normal_(std=0.1)
    validation = {"validation_sequence": _sequence(2)} if with_validation else {}
    model.fit(_sequence(1), epochs=2, lr=1e-2, **validation)
    middle = model.koopman.P.detach().clone()
    model.fit(_sequence(1), epochs=4, lr=1e-2, **validation)
    assert float((model.koopman.P.detach() - middle).abs().max()) > 1e-3


def test_coupling_cached_without_gradients_is_rebuilt_for_training() -> None:
    """The cached tensor is reused only when it can carry gradients."""
    model = _plant(
        torch.eye(2), torch.ones(1, 2), control_mode="bilinear", bilinear_rank=1
    )
    operator = model.koopman
    with torch.no_grad():
        operator.P.normal_()
        operator.Q.normal_()
        detached = operator.bilinear_matrices()
        assert operator.bilinear_matrices() is detached
    operator.advance(torch.ones(1, 2), control=torch.ones(1)).sum().backward()
    assert operator.P.grad is not None
    assert float(operator.P.grad.abs().max()) > 0.0


def test_process_noise_scale_is_identified_by_its_likelihood() -> None:
    """The NLL optimum is the residual scale; an MSE on draws gives zero."""
    from koopman_graph.operators.stochastic import (
        process_noise_nll,
        process_noise_std,
        suspend_process_noise,
    )

    model = _plant(_ROTATION, dynamics_mode="stochastic")
    operator = model.koopman
    generator = torch.Generator().manual_seed(7)
    states = torch.randn(4000, 2, generator=generator)
    noise = torch.tensor([0.5, 0.2]) * torch.randn(4000, 2, generator=generator)
    targets = states @ _ROTATION.T + noise
    with torch.no_grad(), suspend_process_noise(operator):
        residual = targets - operator.advance(states)
    optimizer = torch.optim.Adam([operator.process_log_std], lr=0.05)
    for _ in range(300):
        optimizer.zero_grad()
        process_noise_nll(residual, operator).backward()
        optimizer.step()
    torch.testing.assert_close(
        process_noise_std(operator).detach(), noise.std(dim=0), rtol=0.02, atol=0.0
    )


def test_filtering_a_stochastic_controlled_model_is_deterministic() -> None:
    """The control bias is a mean, so repeated filtering agrees."""
    model = _plant(_ROTATION, torch.tensor([[0.3, 0.1]]), dynamics_mode="stochastic")
    with torch.no_grad():
        model.koopman.process_log_std.fill_(0.0)
    sequence = GraphSnapshotSequence(
        [_graph(torch.ones(2, 2)) for _ in range(5)], control_inputs=torch.ones(5, 1)
    )
    observer = KoopmanObserver(model, observation_noise=1.0)
    first, second = observer.filter(sequence), observer.filter(sequence)
    assert torch.equal(first.latents, second.latents)
    assert model.koopman.process_noise_scale == 1.0


def test_drift_diffusion_refuses_per_node_intervals() -> None:
    """Distinct intervals raise instead of silently using the first."""
    operator = DriftDiffusionKoopman(2)
    z = torch.ones(2, 2)
    with pytest.raises(ValueError, match="one interval"):
        operator.mean_advance(z, torch.tensor([0.5, 0.0]))
    torch.testing.assert_close(
        operator.mean_advance(z, torch.tensor([0.5, 0.5])),
        operator.mean_advance(z, 0.5),
    )
