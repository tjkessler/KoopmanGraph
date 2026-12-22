"""Known-answer tests for spectral analysis, identification, and baselines.

Every system here has a spectrum, invariant subspace, or dependence structure
that is known in closed form. Each test pins a result that was wrong before
the December 2026 audit.
"""

from __future__ import annotations

import cmath
import math
import warnings

import pytest
import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph.analysis import (
    discrete_lyapunov_lmi,
    estimate_coupling_from_snapshots,
    granger_latent_influence,
    graph_dispersion,
    koopman_spectral_clustering,
    markov_closure_report,
    monitor_critical_transition,
    resdmd,
    resolvent_norm_grid,
    spectral_residuals,
    spectrum_distance,
)
from koopman_graph.analysis._galerkin import (
    assemble_edmd_matrix,
    assemble_galerkin_grams,
)
from koopman_graph.analysis.residuals import _compute_mode_residuals
from koopman_graph.baselines import (
    DMDBaseline,
    EDMDBaseline,
    FBDMDBaseline,
    MRDMDBaseline,
    OptDMDBaseline,
    StreamingDMDBaseline,
    TLSDMDBaseline,
    UlamTransferOperatorBaseline,
)
from koopman_graph.baselines.vamp2 import vamp2_score
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.graph_utils.topology import dense_symmetric_normalized_adjacency
from koopman_graph.identification import (
    IdentificationConfig,
    LatentPairs,
    build_identification_report,
    identify_operator,
    select_latent_rank,
    subspace_invariance_report,
)
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.nn import GNNDecoder, GNNEncoder
from koopman_graph.operators import GraphKoopmanOperator
from koopman_graph.operators.kronecker_spectrum import eigenvalues_k_eff_kronecker_sum
from koopman_graph.spectrum_types import (
    compute_generator_spectrum,
    compute_spectrum,
    discrete_spectrum_at_delta_t,
)
from koopman_graph.statistics import largest_lyapunov_exponent

_F64 = torch.float64
_PAIR = torch.tensor([[0, 1], [1, 0]])


class _IdentityEncoder(GNNEncoder):
    """Encoder that returns node features unchanged."""

    def forward(self, x: Tensor | Data, *_args: object, **_kwargs: object) -> Tensor:
        """Return the node features."""
        return x.x if isinstance(x, Data) else x


def _path_edges(num_nodes: int) -> Tensor:
    """Undirected path graph."""
    left = torch.arange(num_nodes - 1)
    return torch.stack([torch.cat([left, left + 1]), torch.cat([left + 1, left])])


def _two_cliques(size: int) -> tuple[Tensor, Tensor]:
    """Two cliques joined by one edge, with planted labels."""
    edges = [
        (i, j)
        for i in range(2 * size)
        for j in range(2 * size)
        if i != j and i // size == j // size
    ]
    edges += [(0, size), (size, 0)]
    return torch.tensor(edges).T, torch.arange(2 * size) // size


def _sequence(states: Tensor, edge_index: Tensor = _PAIR) -> GraphSnapshotSequence:
    """Wrap ``(T, n)`` states as ``n`` nodes with one feature."""
    return GraphSnapshotSequence(
        [Data(x=state.reshape(-1, 1), edge_index=edge_index) for state in states]
    )


def _rotation(radius: float, angle: float) -> Tensor:
    """Scaled planar rotation with eigenvalues ``radius * exp(±i angle)``."""
    cosine, sine = math.cos(angle), math.sin(angle)
    return radius * torch.tensor([[cosine, -sine], [sine, cosine]], dtype=_F64)


def _oscillations(
    eigenvalues: list[complex],
    *,
    num_times: int,
    num_observed: int,
    noise: float,
    seed: int,
) -> Tensor:
    """Noisy isometric embedding of independent damped rotations."""
    generator = torch.Generator().manual_seed(seed)
    operator = torch.block_diag(
        *[_rotation(abs(value), cmath.phase(value)) for value in eigenvalues]
    )
    size = operator.shape[0]
    states = [torch.ones(size, dtype=_F64)]
    for _ in range(num_times - 1):
        states.append(operator @ states[-1])
    frame, _ = torch.linalg.qr(
        torch.randn(num_observed, size, dtype=_F64, generator=generator)
    )
    clean = torch.stack(states) @ frame.T
    return clean + noise * torch.randn(clean.shape, dtype=_F64, generator=generator)


def _spectral_error(operator: Tensor, expected: list[complex]) -> float:
    """Largest distance from a true eigenvalue to the fitted spectrum."""
    fitted = torch.linalg.eigvals(operator.to(torch.complex128))
    return max(float((fitted - value).abs().min()) for value in expected)


def _spectral_radius(operator: Tensor) -> float:
    """Spectral radius of a real matrix."""
    return float(torch.linalg.eigvals(operator).abs().max())


def _slow_manifold_pairs(
    num_samples: int = 400, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """States and successors of a map with a closed Koopman subspace.

    ``x1+ = 0.9 x1`` and ``x2+ = 0.5 x2 + (0.81 - 0.5) x1²`` make
    ``{x1, x2, x1²}`` invariant with eigenvalues 0.9, 0.5, 0.81. The pair
    ``{x1, x2}`` is not invariant.
    """
    generator = torch.Generator().manual_seed(seed)
    x = 2.0 * torch.rand(num_samples, 2, dtype=_F64, generator=generator) - 1.0
    y = torch.stack([0.9 * x[:, 0], 0.5 * x[:, 1] + 0.31 * x[:, 0] ** 2], dim=1)
    return x, y


def _with_square(states: Tensor, scale: float = 1.0) -> Tensor:
    """Append ``scale * x1²`` to the state."""
    return torch.cat([states, scale * states[:, :1] ** 2], dim=1)


# --------------------------------------------------------------------------
# Residual diagnostics
# --------------------------------------------------------------------------


@pytest.mark.parametrize("time_step", [1.0, 0.1])
def test_residuals_vanish_on_the_continuous_graph_models_own_trajectory(
    time_step: float,
) -> None:
    """Generator eigenvalues must be exponentiated before scoring one step."""
    num_nodes = 4
    edges = _path_edges(num_nodes)
    model = GraphKoopmanModel(
        _IdentityEncoder(2, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=time_step,
        koopman="graph",
        dynamics_mode="continuous",
    )
    with torch.no_grad():
        for name, parameter in model.koopman.named_parameters():
            parameter.copy_(
                0.1 * torch.eye(2)
                if "nbr" in name
                else torch.tensor([[-0.3, 0.5], [-0.5, -0.3]])
            )
        step = torch.linalg.matrix_exp(
            time_step * model.koopman.effective_generator(edges, num_nodes)
        )
    torch.manual_seed(0)
    state = torch.randn(num_nodes * 2)
    snapshots = []
    for _ in range(12):
        snapshots.append(Data(x=state.reshape(num_nodes, 2), edge_index=edges))
        state = step @ state
    sequence = GraphSnapshotSequence(snapshots)

    report = spectral_residuals(model, sequence)
    assert float(report.residuals.max()) < 1e-4
    assert bool(report.trustworthy_mask().all())

    supplied = model.spectrum(edge_index=edges, num_nodes=num_nodes)
    again = spectral_residuals(model, sequence, spectrum=supplied)
    assert float(again.residuals.max()) < 1e-4


@pytest.mark.parametrize("amplitude", [0.0, 1e-17])
def test_unexcited_mode_is_not_trusted(amplitude: float) -> None:
    """A mode with no amplitude in the data has no measurable residual."""
    spectrum = compute_spectrum(torch.diag(torch.tensor([0.9, 0.7], dtype=_F64)), 1.0)
    torch.manual_seed(0)
    latents = torch.zeros(30, 1, 2, dtype=_F64)
    latents[:, 0, 0] = 0.9 ** torch.arange(30)
    latents[:, 0, 1] = amplitude * torch.randn(30, dtype=_F64)
    residuals, _ = _compute_mode_residuals(spectrum, list(latents))
    assert float(residuals[0]) < 1e-6
    assert float(residuals[1]) == math.inf


@pytest.mark.parametrize("num_pairs", [20, 80])
def test_resdmd_does_not_trust_noise_when_pairs_do_not_exceed_the_dictionary(
    num_pairs: int,
) -> None:
    """Least squares interpolates; a zero in-sample residual means nothing."""
    torch.manual_seed(0)
    psi0 = torch.randn(num_pairs, 80, dtype=_F64)
    psi1 = torch.randn(num_pairs, 80, dtype=_F64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = resdmd(psi0, psi1)
    assert int(report.trustworthy_mask().sum()) == 0
    with pytest.warns(UserWarning, match="uninformative"):
        resdmd(psi0, psi1)


def test_resdmd_heldout_pairs_separate_dynamics_from_noise() -> None:
    """Three pairs identify the closed dictionary; fresh pairs verify it."""
    x, y = _slow_manifold_pairs()
    lifted0, lifted1 = _with_square(x), _with_square(y)
    exact = resdmd(
        lifted0[:3],
        lifted1[:3],
        heldout_psi0=lifted0[3:],
        heldout_psi1=lifted1[3:],
    )
    torch.testing.assert_close(
        exact.eigenvalues.real, torch.tensor([0.9, 0.81, 0.5], dtype=_F64)
    )
    assert exact.held_out and not exact.vacuous
    assert float(exact.residuals.max()) < 1e-10

    torch.manual_seed(1)
    noise = torch.randn(200, 3, dtype=_F64)
    spurious = resdmd(
        lifted0[:3], noise[:3], heldout_psi0=lifted0[3:203], heldout_psi1=noise
    )
    assert float(spurious.residuals.min()) > 0.5


def test_resdmd_node_pooling_recovers_a_shared_node_map() -> None:
    """Five transitions of ten nodes are 50 samples of a per-node map."""
    from koopman_graph.analysis import resdmd_from_encodings

    torch.manual_seed(0)
    shared = torch.tensor([[0.9, 0.2], [0.0, 0.6]], dtype=_F64)
    frames = [torch.randn(10, 2, dtype=_F64)]
    for _ in range(5):
        frames.append(frames[-1] @ shared.T)
    encodings = torch.stack(frames)

    pooled = resdmd_from_encodings(encodings)
    assert pooled.num_pairs == 50 and pooled.rank == 2
    torch.testing.assert_close(
        pooled.eigenvalues.real, torch.tensor([0.9, 0.6], dtype=_F64)
    )
    assert bool(pooled.trustworthy_mask().all())

    # A pair straddling two trajectories would not follow the shared map.
    two = resdmd_from_encodings([encodings, -3.0 * encodings])
    assert two.num_pairs == 100
    assert float(two.residuals.max()) < 1e-10
    torch.manual_seed(1)
    noise = torch.randn(6, 10, 2, dtype=_F64)
    assert not bool(resdmd_from_encodings(noise).trustworthy_mask().any())


@pytest.mark.parametrize("extra", ["dead", "collinear"])
def test_resdmd_drops_redundant_dictionary_entries(extra: str) -> None:
    """A dead or duplicated feature must not break or pollute the spectrum."""
    x, y = _slow_manifold_pairs()
    lifted0, lifted1 = _with_square(x), _with_square(y)
    if extra == "dead":
        add0, add1 = torch.zeros(400, 1, dtype=_F64), torch.zeros(400, 1, dtype=_F64)
    else:
        add0 = lifted0[:, :1] + lifted0[:, 1:2]
        add1 = lifted1[:, :1] + lifted1[:, 1:2]
    report = resdmd(torch.cat([lifted0, add0], 1), torch.cat([lifted1, add1], 1))
    assert report.rank == 3
    torch.testing.assert_close(
        report.eigenvalues.real, torch.tensor([0.9, 0.81, 0.5], dtype=_F64)
    )
    assert float(report.residuals.max()) < 1e-10


def test_identification_gate_marks_unassessable_fits_polluted() -> None:
    """Two pairs of a two-dimensional latent say nothing about reliability."""
    torch.manual_seed(0)
    pairs = LatentPairs(
        z_t=torch.randn(2, 2, dtype=_F64), z_next=torch.randn(2, 2, dtype=_F64)
    )
    snapshot = identify_operator(pairs, IdentificationConfig(solver="ridge", ridge=0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = build_identification_report(pairs, snapshot, gate_resdmd=True)
    assert report.spectral.polluted is True


def test_invariance_proximity_is_the_sine_of_the_largest_principal_angle() -> None:
    """``{x1, x2, x1²}`` is invariant and ``{x1, x2}`` is not."""
    x, y = _slow_manifold_pairs()
    open_pair = torch.stack([x, y])
    closed = torch.stack([_with_square(x), _with_square(y)])
    source, _ = torch.linalg.qr(x)
    target, _ = torch.linalg.qr(y)
    cosines = torch.linalg.svdvals(source.T @ target)
    expected = math.sqrt(1.0 - float(cosines.min()) ** 2)
    assert expected > 0.3

    fitted = torch.linalg.lstsq(x, y).solution.T
    report = subspace_invariance_report(open_pair, fitted, held_out=False)
    assert report.leakage == pytest.approx(expected, abs=1e-10)
    exact = torch.linalg.lstsq(closed[0], closed[1]).solution.T
    invariant = subspace_invariance_report(closed, exact, held_out=False)
    assert invariant.leakage == pytest.approx(0.0, abs=1e-10)

    # The proximity belongs to the data. A wrong K shows up separately.
    torch.manual_seed(0)
    random_map = torch.randn(2, 2, dtype=_F64)
    wrong = subspace_invariance_report(open_pair, random_map, held_out=False)
    assert wrong.leakage == pytest.approx(report.leakage, abs=1e-12)
    assert wrong.operator_error > 2.0 * report.operator_error


def test_gram_weighted_resolvent_ignores_dictionary_units() -> None:
    """Rescaling an observable must not move the pseudospectrum."""
    x, y = _slow_manifold_pairs()
    point = torch.tensor([0.65], dtype=_F64)
    origin = torch.zeros(1, dtype=_F64)
    norms = []
    for scale in (1.0, 1e3):
        grams = assemble_galerkin_grams(_with_square(x, scale), _with_square(y, scale))
        grid = resolvent_norm_grid(
            assemble_edmd_matrix(grams), point, origin, gram=grams.g00
        )
        norms.append(float(grid.resolvent_norms))
    assert norms[0] == pytest.approx(norms[1], rel=1e-8)
    # A normal operator in its own inner product: 1 / distance to the spectrum.
    diagonal = torch.diag(torch.tensor([0.9, 0.5], dtype=_F64))
    normal = resolvent_norm_grid(
        diagonal, point, origin, gram=torch.diag(torch.tensor([4.0, 9.0], dtype=_F64))
    )
    assert float(normal.resolvent_norms) == pytest.approx(1.0 / 0.15)


# --------------------------------------------------------------------------
# Graph and generator spectra
# --------------------------------------------------------------------------


def test_dispersion_pairs_each_wavenumber_with_its_own_growth_rate() -> None:
    """Scalar latent: ``growth(μ) = log|0.2 + 0.7 μ| / Δt``."""
    edges = _path_edges(6)
    operator = GraphKoopmanOperator(latent_dim=1).double()
    with torch.no_grad():
        operator.K_self.fill_(0.2)
        operator.K_nbr.fill_(0.7)
    shift = dense_symmetric_normalized_adjacency(edges, 6, dtype=_F64)
    wavenumbers = torch.linalg.eigvalsh(shift)
    expected = torch.log((0.2 + 0.7 * wavenumbers).abs())
    relation = graph_dispersion(operator, edges, 6)
    torch.testing.assert_close(relation.wavenumbers, wavenumbers)
    torch.testing.assert_close(relation.growth_rates, expected)
    halved = graph_dispersion(operator, edges, 6, time_step=0.5)
    torch.testing.assert_close(halved.growth_rates, 2.0 * expected)


def test_dispersion_keeps_latent_branches_and_hops_apart() -> None:
    """Diagonal factors give branches ``a_j + b_j μ + c_j μ²`` in closed form."""
    edges = _path_edges(5)
    operator = GraphKoopmanOperator(latent_dim=2, filter_degree=2).double()
    factors = [[0.5, 0.1], [0.3, 0.2], [0.1, 0.4]]
    with torch.no_grad():
        for matrix, diagonal in zip(
            operator._kronecker_hop_matrices(), factors, strict=True
        ):
            matrix.copy_(torch.diag(torch.tensor(diagonal, dtype=_F64)))
    relation = graph_dispersion(operator, edges, 5)
    mu = relation.wavenumbers.unsqueeze(1)
    a, b, c = (torch.tensor(row, dtype=_F64) for row in factors)
    expected = torch.log((a + b * mu + c * mu**2).abs()).sort(dim=1, descending=True)
    torch.testing.assert_close(relation.branch_growth_rates, expected.values)


def test_generator_spectra_list_the_slowest_mode_first() -> None:
    """The order of ``Re μ`` is the order of ``|exp(μ Δt)|``."""
    generator = torch.diag(torch.tensor([-100.0, -0.01, -1.0], dtype=_F64))
    spectrum = compute_generator_spectrum(generator)
    assert spectrum.eigenvalues.real.tolist() == [-0.01, -1.0, -100.0]
    # exp(-1000) underflows, but the growth rate is known exactly.
    discrete = discrete_spectrum_at_delta_t(generator, 10.0)
    torch.testing.assert_close(
        discrete.growth_rates, torch.tensor([-0.01, -1.0, -100.0], dtype=_F64)
    )
    assert float(discrete.eigenvalues[0].real) == pytest.approx(math.exp(-0.1))


def test_kronecker_eigenvalues_do_not_need_eigenvectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The eigenvalue-only path must not build the ambient eigenbasis."""
    torch.manual_seed(0)
    k_self, k_nbr = torch.randn(2, 3, 3, dtype=_F64)
    edges = _path_edges(7)
    shift = dense_symmetric_normalized_adjacency(edges, 7, dtype=_F64)
    dense = torch.kron(torch.eye(7, dtype=_F64), k_self) + torch.kron(shift, k_nbr)

    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("eigenvectors were computed")

    monkeypatch.setattr(torch.linalg, "eig", _refuse)
    reduced = eigenvalues_k_eff_kronecker_sum(
        k_self=k_self,
        k_nbr=k_nbr,
        edge_index=edges,
        num_nodes=7,
        adjacency="symmetric",
    )
    assert reduced is not None
    distances = (reduced.unsqueeze(1) - torch.linalg.eigvals(dense).unsqueeze(0)).abs()
    assert float(distances.min(dim=1).values.max()) < 1e-10


def _community_model(k_self: Tensor, k_nbr: Tensor, mode: str) -> GraphKoopmanModel:
    """Graph model with prescribed factors."""
    width = int(k_self.shape[0])
    model = GraphKoopmanModel(
        GNNEncoder(1, 4, width),
        GNNDecoder(width, 4, 1),
        latent_dim=width,
        time_step=1.0,
        koopman="graph",
        dynamics_mode=mode,
    )
    with torch.no_grad():
        for name, parameter in model.koopman.named_parameters():
            parameter.copy_(k_nbr if "nbr" in name else k_self)
    return model


@pytest.mark.parametrize(
    ("mode", "k_self", "k_nbr"),
    [
        # Leading latent direction (1, 1), then (1, -1) whose channel mean is 0.
        ("discrete", [[0.25, 0.05], [0.05, 0.25]], [[0.35, 0.3], [0.3, 0.35]]),
        ("discrete", [[0.25, -0.05], [-0.05, 0.25]], [[0.35, -0.3], [-0.3, 0.35]]),
        # Growth -3 + 2.99 μ: the two slowest modes separate the cliques.
        ("continuous", [[-3.0]], [[2.99]]),
    ],
)
def test_clustering_recovers_two_cliques_for_every_seed(
    mode: str,
    k_self: list[list[float]],
    k_nbr: list[list[float]],
) -> None:
    """Two weakly coupled cliques are the two slowest graph modes."""
    edges, planted = _two_cliques(8)
    model = _community_model(torch.tensor(k_self), torch.tensor(k_nbr), mode)
    for seed in range(6):
        labels = koopman_spectral_clustering(
            model, 2, edge_index=edges, num_nodes=16, seed=seed
        ).labels
        agreement = float((labels == planted).float().mean())
        assert max(agreement, 1.0 - agreement) == 1.0


def test_clustering_embeds_a_conjugate_pair_as_two_coordinates() -> None:
    """Travelling waves on a directed ring embed as a circle, not a line."""
    from koopman_graph.analysis.clustering import _embedding_from_effective_eigenvectors

    size = 12
    ring = torch.roll(torch.eye(size, dtype=_F64), 1, dims=1)
    spectrum = compute_spectrum(0.5 * torch.eye(size, dtype=_F64) + 0.5 * ring, 1.0)
    embedding = _embedding_from_effective_eigenvectors(
        spectrum.eigenvectors, num_nodes=size, n_modes=3
    )
    radius = embedding[:, 1:].norm(dim=1)
    torch.testing.assert_close(radius, radius.mean().expand(size))


# --------------------------------------------------------------------------
# Similarity, stability, and dependence
# --------------------------------------------------------------------------


def test_eigenvalue_distance_sees_frequency_and_ignores_coordinates() -> None:
    """Rotations at 0.1 and 2.5 rad differ; similar matrices do not."""
    slow = compute_spectrum(_rotation(0.95, 0.1), 1.0)
    fast = compute_spectrum(_rotation(0.95, 2.5), 1.0)
    chord = 0.95 * abs(cmath.exp(0.1j) - cmath.exp(2.5j))
    assert float(spectrum_distance(slow, fast)) == pytest.approx(chord)
    assert float(spectrum_distance(slow, fast, "magnitude")) < 1e-12

    torch.manual_seed(0)
    operator, change = torch.randn(2, 5, 5, dtype=_F64)
    conjugate = change @ operator @ torch.linalg.inv(change)
    same = spectrum_distance(
        compute_spectrum(operator, 1.0), compute_spectrum(conjugate, 1.0)
    )
    assert float(same) < 1e-8


def test_subspace_angle_default_is_not_the_whole_space() -> None:
    """Orthogonal leading modes are 90 degrees apart without ``num_modes``."""
    first = compute_spectrum(torch.diag(torch.tensor([0.9, 0.5], dtype=_F64)), 1.0)
    second = compute_spectrum(torch.diag(torch.tensor([0.5, 0.9], dtype=_F64)), 1.0)
    distance = spectrum_distance(first, second, "subspace_angle")
    assert float(distance) == pytest.approx(math.pi / 2)


def test_lyapunov_matrix_decreases_along_trajectories() -> None:
    """``P`` must satisfy ``Kᵀ P K - P = -I`` for a non-normal stable map."""
    operator = torch.tensor([[0.9, 2.0], [0.0, 0.5]], dtype=_F64)
    result = discrete_lyapunov_lmi(operator)
    assert result.feasible
    certificate = result.lyapunov_matrix
    torch.testing.assert_close(
        operator.T @ certificate @ operator - certificate,
        -torch.eye(2, dtype=_F64),
        atol=1e-8,
        rtol=0.0,
    )
    assert not discrete_lyapunov_lmi(1.1 * torch.eye(2, dtype=_F64)).feasible


def test_granger_score_does_not_credit_an_echo() -> None:
    """``x`` repeats ``y`` one step late and carries nothing new about it."""
    generator = torch.Generator().manual_seed(1)
    shocks = torch.randn(2000, 2, dtype=_F64, generator=generator)
    states = torch.zeros(2000, 2, dtype=_F64)
    for step in range(1, 2000):
        states[step, 1] = 0.95 * states[step - 1, 1] + shocks[step, 1]
        states[step, 0] = states[step - 1, 1] + 0.1 * shocks[step, 0]
    scores = granger_latent_influence(states.unsqueeze(-1)).scores
    assert float(scores[0, 1]) < 0.01
    assert float(scores[1, 0]) > 0.9


def test_granger_conditioning_removes_relayed_influence() -> None:
    """In ``a → b → c`` node ``a`` reaches ``c`` only through ``b``."""
    generator = torch.Generator().manual_seed(2)
    shocks = torch.randn(3000, 3, dtype=_F64, generator=generator)
    states = torch.zeros(3000, 3, dtype=_F64)
    for step in range(1, 3000):
        past = states[step - 1]
        states[step, 0] = 0.9 * past[0] + shocks[step, 0]
        states[step, 1] = past[0] + shocks[step, 1]
        states[step, 2] = past[1] + shocks[step, 2]
    latents = states.unsqueeze(-1)
    pairwise = granger_latent_influence(latents).scores
    full = granger_latent_influence(latents, conditioning="all").scores
    assert float(pairwise[0, 2]) > 0.1
    assert float(full[0, 2]) < 0.01
    assert float(full[1, 2]) > 0.3


def test_stability_margin_tracks_critical_slowing_down() -> None:
    """One eigenvalue drifts to the unit circle while the gap stays 0.3."""
    leading = [0.8, 0.9, 0.95, 0.99]
    spectra = [
        compute_spectrum(torch.diag(torch.tensor([value, 0.5, 0.2], dtype=_F64)), 1.0)
        for value in leading
    ]
    report = monitor_critical_transition(spectra, window=2)
    assert report.max_gap_closure_rate == pytest.approx(0.0, abs=1e-12)
    assert report.stability_margin.tolist() == pytest.approx([0.2, 0.1, 0.05, 0.01])
    assert report.max_margin_closure_rate == pytest.approx(0.1)
    generators = [
        compute_generator_spectrum(torch.diag(torch.tensor([rate, -3.0], dtype=_F64)))
        for rate in (-0.5, -0.1)
    ]
    continuous = monitor_critical_transition(generators, window=2)
    assert continuous.stability_margin.tolist() == pytest.approx([0.5, 0.1])


def test_closure_test_detects_memory_with_constant_residual_norm() -> None:
    """A residual rotating in latent space is fully predictable."""
    torch.manual_seed(0)
    angles = 0.5 * torch.arange(500, dtype=_F64)
    circle = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
    rotating = circle + 0.1 * torch.randn(500, 2, dtype=_F64)
    report = markov_closure_report(rotating)
    assert not report.white
    assert float(report.autocorrelation[0]) == pytest.approx(math.cos(0.5), abs=0.05)

    # Channel 0 drives channel 1 one step later; both are white by themselves.
    driver = torch.randn(501, dtype=_F64)
    relay = torch.stack([driver[1:], driver[:-1]], dim=1)
    assert not markov_closure_report(relay).white


def test_closure_test_keeps_its_size_on_white_vectors() -> None:
    """About 5% of white eight-channel series are rejected at α = 0.05."""
    generator = torch.Generator().manual_seed(0)
    rejected = sum(
        not markov_closure_report(
            torch.randn(300, 8, dtype=_F64, generator=generator)
        ).white
        for _ in range(200)
    )
    assert 2 <= rejected <= 24


def test_lyapunov_exponent_is_invariant_to_a_constant_shift() -> None:
    """Adding a constant changes no distance, so it changes no exponent."""
    values = [0.4]
    for _ in range(800):
        values.append(4.0 * values[-1] * (1.0 - values[-1]))
    series = torch.tensor(values, dtype=_F64)
    centered = float(largest_lyapunov_exponent(series - series.mean()))
    assert float(largest_lyapunov_exponent(series)) == pytest.approx(centered)
    assert float(largest_lyapunov_exponent(series + 10.0)) == pytest.approx(centered)


# --------------------------------------------------------------------------
# DMD family
# --------------------------------------------------------------------------

_SLOW_PAIR = [0.999 * cmath.exp(0.3j), 0.98 * cmath.exp(0.8j)]
_MIXED_PAIR = [0.999 * cmath.exp(0.3j), 0.8 * cmath.exp(0.8j)]


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_forward_backward_dmd_works_with_rank_truncation(noise: float) -> None:
    """Rank 4 in 20 sensors: the backward map is inverted in POD space."""
    for seed in range(3):
        states = _oscillations(
            _SLOW_PAIR, num_times=100, num_observed=20, noise=noise, seed=seed
        )
        baseline = FBDMDBaseline(rank=4).fit(_sequence(states))
        assert _spectral_error(baseline.K, _SLOW_PAIR) < 1e-9 + 0.2 * noise
        assert _spectral_radius(baseline.K) < 1.01


def test_forward_backward_dmd_removes_the_noise_bias_of_dmd() -> None:
    """Sensor noise shrinks DMD eigenvalues; the forward-backward mean does not."""
    errors = {FBDMDBaseline: 0.0, DMDBaseline: 0.0}
    for seed in range(5):
        states = _oscillations(
            _SLOW_PAIR, num_times=100, num_observed=20, noise=0.05, seed=seed
        )
        for cls in errors:
            fitted = cls(rank=4).fit(_sequence(states))
            errors[cls] += _spectral_error(fitted.K, _SLOW_PAIR) / 5
    assert errors[FBDMDBaseline] < 0.5 * errors[DMDBaseline]


@pytest.mark.parametrize("eigenvalues", [_SLOW_PAIR, _MIXED_PAIR])
def test_optimized_dmd_beats_one_step_regression_under_noise(
    eigenvalues: list[complex],
) -> None:
    """Fitting the whole trajectory reduces eigenvalue error several-fold."""
    optimized = regression = 0.0
    for seed in range(5):
        states = _oscillations(
            eigenvalues, num_times=100, num_observed=4, noise=0.1, seed=seed
        )
        optimized += _spectral_error(
            OptDMDBaseline().fit(_sequence(states)).K, eigenvalues
        )
        regression += _spectral_error(
            DMDBaseline().fit(_sequence(states)).K, eigenvalues
        )
    assert optimized < 0.25 * regression


def test_optimized_dmd_never_fits_worse_than_its_start() -> None:
    """The variable-projection residual can only decrease from the DMD start."""

    def _misfit(operator: Tensor, states: Tensor) -> float:
        exponents = torch.linalg.eigvals(operator)
        times = torch.arange(states.shape[0], dtype=_F64)
        powers = exponents.unsqueeze(0) ** times.unsqueeze(1).to(torch.complex128)
        data = states.to(torch.complex128)
        fit = powers @ torch.linalg.lstsq(powers, data).solution
        return float((data - fit).norm())

    for seed in range(8):
        states = _oscillations(
            _MIXED_PAIR, num_times=60, num_observed=4, noise=0.1, seed=seed
        )
        start = _misfit(DMDBaseline().fit(_sequence(states)).K, states)
        final = _misfit(OptDMDBaseline().fit(_sequence(states)).K, states)
        assert final <= start * (1.0 + 1e-9)


@pytest.mark.parametrize("noise", [0.0, 1e-3])
def test_total_least_squares_ignores_directions_without_signal(noise: float) -> None:
    """Four decaying modes in ten channels: no spurious unstable eigenvalue."""
    torch.manual_seed(0)
    rates = torch.tensor([0.99, 0.9, 0.8, 0.6], dtype=_F64)
    frames = [torch.randn(50, 4, dtype=_F64)]
    for _ in range(20):
        frames.append(frames[-1] * rates)
    mixing, _ = torch.linalg.qr(torch.randn(10, 4, dtype=_F64))
    latents = torch.stack(frames) @ mixing.T
    latents = latents + noise * torch.randn_like(latents)

    identified = identify_operator(
        LatentPairs(z_t=latents[:-1], z_next=latents[1:]),
        IdentificationConfig(solver="tls"),
    ).matrix
    fitted = TLSDMDBaseline().fit(_sequence(latents[:, 0]))
    assert _spectral_error(identified, rates.tolist()) < 1e-8 + 5.0 * noise
    assert _spectral_radius(identified) < 0.999
    assert _spectral_radius(fitted.K) < 1.01


def test_streaming_dmd_matches_batch_dmd_in_single_precision() -> None:
    """Mixed feature scales: normal equations would lose the small modes."""
    torch.manual_seed(0)
    rates = torch.tensor([0.99, 0.9, 0.7, 0.5], dtype=_F64)
    scales = torch.tensor([1.0, 1.0, 1e-3, 1e-3], dtype=_F64)
    mixing, _ = torch.linalg.qr(torch.randn(4, 4, dtype=_F64))
    steps = torch.arange(30, dtype=_F64).unsqueeze(1)
    states = ((rates**steps) * scales @ mixing.T).float()
    whole = StreamingDMDBaseline().fit(_sequence(states))
    assert _spectral_error(whole.K, rates.tolist()) < 5e-3
    online = StreamingDMDBaseline().fit(_sequence(states[:10]))
    for state in states[10:]:
        online.update(Data(x=state.reshape(-1, 1), edge_index=_PAIR))
    assert _spectral_error(online.K, rates.tolist()) < 5e-3


def test_edmd_predicts_a_nonzero_fixed_point() -> None:
    """``x+ = 0.5x + 1`` and ``x+ = 0.8x + 1`` settle at 2 and 5."""
    slope = torch.tensor([0.5, 0.8], dtype=_F64)
    states = [torch.tensor([3.0, -2.0], dtype=_F64)]
    for _ in range(40):
        states.append(slope * states[-1] + 1.0)
    baseline = EDMDBaseline(polynomial_degree=1, include_constant=True)
    baseline.fit(_sequence(torch.stack(states)))
    torch.testing.assert_close(
        baseline.spectrum().eigenvalues.real, torch.tensor([1.0, 0.8, 0.5], dtype=_F64)
    )
    start = Data(x=torch.tensor([[-3.0], [4.0]], dtype=_F64), edge_index=_PAIR)
    final = baseline.predict(start, 80)[-1].x.reshape(-1)
    torch.testing.assert_close(final, torch.tensor([2.0, 5.0], dtype=_F64))


def test_nonlinear_edmd_dictionaries_contain_the_constant() -> None:
    """One is an eigenvalue of every Koopman operator."""
    generator = torch.Generator().manual_seed(0)
    states = [torch.tensor([1.0, 0.5], dtype=_F64)]
    for _ in range(24):
        kick = torch.randn(2, dtype=_F64, generator=generator)
        states.append(0.6 * states[-1] + 0.5 + 0.3 * kick)
    sequence = _sequence(torch.stack(states))
    # Fewer than 32 snapshots also exercises the default center count.
    for options in (
        {},
        {"dictionary": "rbf", "length_scale": 2.0, "rank": 5},
    ):
        eigenvalues = EDMDBaseline(**options).fit(sequence).spectrum().eigenvalues
        assert float((eigenvalues - 1.0).abs().min()) < 1e-2


def test_ulam_unvisited_cells_do_not_create_a_slow_mode() -> None:
    """A correlated AR(1) pair with ``a = 0.5`` visits a tenth of the grid."""
    generator = torch.Generator().manual_seed(0)
    shocks = torch.randn(8000, 2, dtype=_F64, generator=generator)
    values = torch.zeros(8000, dtype=_F64)
    for step in range(1, 8000):
        values[step] = 0.5 * values[step - 1] + math.sqrt(0.75) * shocks[step, 0]
    states = torch.stack([values, values + 1e-3 * shocks[:, 1]], dim=1)
    baseline = UlamTransferOperatorBaseline(bins_per_dim=12).fit(_sequence(states))
    spectrum = baseline.spectrum()
    assert float(spectrum.magnitudes[0]) == pytest.approx(1.0)
    assert float(spectrum.magnitudes[1]) == pytest.approx(0.5, abs=0.06)
    torch.testing.assert_close(
        baseline.P.sum(dim=1), torch.ones(baseline.n_cells, dtype=_F64)
    )


def test_ulam_density_modes_evolve_by_their_eigenvalues() -> None:
    """Amplitudes of a density obey ``a(t+1) = λ a(t)``."""
    generator = torch.Generator().manual_seed(0)
    values = [torch.zeros(1, dtype=_F64)]
    for _ in range(4000):
        shock = torch.randn(1, dtype=_F64, generator=generator)
        values.append(0.5 * values[-1] + math.sqrt(0.75) * shock)
    loop = torch.tensor([[0], [0]])
    baseline = UlamTransferOperatorBaseline(bins_per_dim=5).fit(
        _sequence(torch.stack(values), loop)
    )
    spectrum = baseline.spectrum()
    density = torch.tensor([0.1, 0.4, 0.2, 0.2, 0.1], dtype=_F64)
    before = spectrum.mode_amplitudes(density)
    after = spectrum.mode_amplitudes(baseline.propagate_density(density, 1))
    torch.testing.assert_close(after, spectrum.eigenvalues * before)


def test_multiresolution_forecast_follows_the_latest_fast_dynamics() -> None:
    """A slow decay plus a rotation whose rate changes at half time."""
    slow = 0.999 ** torch.arange(80, dtype=_F64)
    phase = torch.cat(
        [0.9 * torch.arange(40, dtype=_F64), 36.0 + 1.6 * torch.arange(40, dtype=_F64)]
    )
    states = torch.stack([slow, torch.cos(phase), torch.sin(phase)], dim=1)
    edges = _path_edges(3)
    baseline = MRDMDBaseline().fit(_sequence(states, edges))
    truth = [0.999, cmath.exp(1.6j), cmath.exp(-1.6j)]
    assert _spectral_error(baseline.K, truth) < 0.02
    plain = DMDBaseline().fit(_sequence(states, edges))
    assert _spectral_error(plain.K, truth) > 0.1


def test_automatic_rank_ignores_rounding_error() -> None:
    """Noise-free rank-4 data in 20 sensors has rank 4."""
    for seed in range(3):
        states = _oscillations(
            _SLOW_PAIR, num_times=100, num_observed=20, noise=0.0, seed=seed
        )
        assert DMDBaseline(rank="auto").fit(_sequence(states)).selected_rank == 4


# --------------------------------------------------------------------------
# Rank selection, VAMP-2, constrained fits, and coupling
# --------------------------------------------------------------------------


def test_residual_elbow_finds_the_number_of_modes() -> None:
    """Four modes in ten channels plus weak noise: the elbow is at rank 4."""
    torch.manual_seed(0)
    rates = torch.tensor([0.99, 0.9, 0.8, 0.6], dtype=_F64)
    frames = [torch.randn(50, 4, dtype=_F64)]
    for _ in range(30):
        frames.append(frames[-1] * rates)
    mixing, _ = torch.linalg.qr(torch.randn(10, 4, dtype=_F64))
    latents = torch.stack(frames) @ mixing.T
    latents = latents + 1e-3 * torch.randn_like(latents)
    report = select_latent_rank(latents, range(1, 11), criterion="resdmd_elbow")
    assert report.selected_rank == 4
    split = select_latent_rank(
        latents[:, :25],
        range(1, 11),
        criterion="resdmd_elbow",
        validation_z=latents[:, 25:],
    )
    assert split.selected_rank == 4


def test_vamp2_score_does_not_depend_on_feature_units() -> None:
    """The exact score is invariant to invertible linear feature maps."""
    torch.manual_seed(0)
    x = torch.randn(1500, 3, dtype=_F64)
    y = x * torch.tensor([0.9, 0.8, 0.6], dtype=_F64) + 0.3 * torch.randn(
        1500, 3, dtype=_F64
    )
    reference = float(vamp2_score(x, y))
    # Closed form for independent channels: the sum of squared correlations.
    exact = sum(
        float(torch.corrcoef(torch.stack([x[:, i], y[:, i]]))[0, 1]) ** 2
        for i in range(3)
    )
    assert reference == pytest.approx(exact, abs=0.02)
    for units in ([1e-4] * 3, [1.0, 1e-3, 1e3]):
        scale = torch.tensor(units, dtype=_F64)
        assert float(vamp2_score(x * scale, y * scale)) == pytest.approx(reference)
    constant = torch.full((1500, 1), 5.0, dtype=_F64)
    padded = vamp2_score(torch.cat([x, constant], 1), torch.cat([y, constant], 1))
    assert float(padded) == pytest.approx(reference)


def test_constrained_fit_leaves_stable_modes_alone() -> None:
    """Only the unstable eigenvalue 1.25 moves; 0.5 is not rescaled."""
    torch.manual_seed(0)
    truth = torch.diag(torch.tensor([1.25, 0.5], dtype=_F64))
    source = torch.randn(200, 2, dtype=_F64)
    target = source @ truth.T
    config = IdentificationConfig(solver="constrained_ls", ridge=0.0)
    fitted = identify_operator(LatentPairs(z_t=source, z_next=target), config).matrix
    eigenvalues = torch.linalg.eigvals(fitted).abs().sort().values
    torch.testing.assert_close(
        eigenvalues, torch.tensor([0.5, 1.0], dtype=_F64), atol=1e-3, rtol=0.0
    )


def test_constrained_fit_is_at_least_as_good_as_clipping() -> None:
    """Eigenvalue clipping and rescaling are feasible but not optimal."""
    torch.manual_seed(2)
    raw = torch.randn(5, 5, dtype=_F64)
    truth = 1.15 * raw / _spectral_radius(raw)
    source = torch.randn(200, 5, dtype=_F64)
    target = source @ truth.T
    config = IdentificationConfig(solver="constrained_ls", ridge=0.0)
    fitted = identify_operator(LatentPairs(z_t=source, z_next=target), config).matrix
    values, vectors = torch.linalg.eig(truth)
    clipped = (
        vectors
        @ torch.diag(values / values.abs().clamp(min=1.0))
        @ torch.linalg.inv(vectors)
    ).real
    rescaled = truth / _spectral_radius(truth)

    def _error(operator: Tensor) -> float:
        return float((source @ operator.T - target).square().mean())

    assert _spectral_radius(fitted) <= 1.0 + 1e-9
    assert _error(fitted) < min(_error(clipped), _error(rescaled))


def test_coupling_edges_can_follow_the_message_passing_convention() -> None:
    """In the chain 0 → 1 → 2 each node drives the next one."""
    operator = torch.tensor([[0.9, 0, 0], [0.5, 0.6, 0], [0, 0.4, 0.7]], dtype=_F64)
    chain = torch.tensor([[0, 1], [1, 2]])
    torch.manual_seed(0)
    states = [torch.randn(3, dtype=_F64)]
    for _ in range(11):
        states.append(operator @ states[-1])
    sequence = _sequence(torch.stack(states), chain)
    messages = estimate_coupling_from_snapshots(
        sequence, threshold=0.1, edge_convention="source_to_target"
    )
    assert messages.edge_index.tolist() == [[0, 1], [1, 2]]
    default = estimate_coupling_from_snapshots(sequence, threshold=0.1)
    assert default.edge_index.tolist() == [[1, 2], [0, 1]]
