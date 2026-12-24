"""Known-answer tests for matrices on which Apple's LAPACK fails.

On macOS 26, QR, least squares, and the singular value decomposition of PyTorch write
out of bounds or return wrong vectors for many matrices with more than about 100 rows
and columns. ``koopman_graph._linalg`` avoids both. These tests use such sizes. They run
everywhere: on other systems a fixture switches the safe route on.
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor

import koopman_graph
from koopman_graph import (
    GraphDMDBaseline,
    GraphSnapshotSequence,
    MultiTrajectory,
    _linalg,
)
from koopman_graph.adaptation import RecursiveKoopmanAdapter
from koopman_graph.baselines.base import (
    fit_opt_row_operator,
    fit_row_operator,
    fit_tls_row_operator,
    streaming_gram_init,
    streaming_gram_solve,
    streaming_gram_update,
    streaming_qr_update,
)
from koopman_graph.graph_utils import graph_laplacian_matvec
from koopman_graph.operators.auxiliary_spectral import _invert_van_loan_step
from koopman_graph.operators.continuous_propagation import inverse_advance_bilinear

_GUARD_ALLOCATOR = "/usr/lib/libgmalloc.dylib"
_SHAPES = [
    (600, 300, torch.float64),
    (600, 250, torch.float64),
    (300, 600, torch.float64),
    (600, 600, torch.float64),
    (700, 450, torch.float64),
    (1058, 389, torch.float32),
    (640, 560, torch.float32),
    (600, 250, torch.complex128),
]


@pytest.fixture(autouse=True)
def safe_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take the route for Macs on every system."""
    monkeypatch.setattr(_linalg, "sys", SimpleNamespace(platform="darwin"))


def _cosines(size: int, count: int, dtype: torch.dtype) -> Tensor:
    """Return columns that are orthonormal in closed form (cosine transform)."""
    rows = torch.arange(size, dtype=torch.float64).unsqueeze(1) + 0.5
    basis = torch.cos(math.pi / size * rows * torch.arange(count))
    basis *= math.sqrt(2.0 / size)
    basis[:, 0] /= math.sqrt(2.0)
    return basis.to(dtype)


def _precision(dtype: torch.dtype) -> float:
    """Return the allowed relative error."""
    return 5000 * torch.finfo(dtype).eps


def _known_svd(
    rows: int, columns: int, rank: int, dtype: torch.dtype
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return a matrix and its factors, with singular values from 3 down to 1."""
    left, right = _cosines(rows, rank, dtype), _cosines(columns, rank, dtype)
    if dtype.is_complex:
        left = left * torch.exp(1j * torch.arange(rows, dtype=torch.float64)).unsqueeze(
            1
        )
    values = torch.linspace(3.0, 1.0, rank, dtype=left.real.dtype)
    return (left * values) @ right.mH, left, values, right.mH


def _low_rank(seed: int) -> Tensor:
    """Return a 240 x 240 matrix of rank 150."""
    generator = torch.Generator().manual_seed(seed)
    left = torch.randn(240, 150, dtype=torch.float64, generator=generator)
    right = torch.randn(150, 240, dtype=torch.float64, generator=generator)
    return left @ right


@pytest.mark.parametrize(("rows", "columns", "dtype"), _SHAPES)
def test_singular_values_and_vectors(
    rows: int, columns: int, dtype: torch.dtype
) -> None:
    rank = min(rows, columns)
    matrix, left, values, right = _known_svd(rows, columns, rank, dtype)
    tolerance = _precision(dtype)
    u, s, vh = _linalg.svd(matrix)
    assert u.shape == (rows, rank) and vh.shape == (rank, columns)
    torch.testing.assert_close(s, values, rtol=tolerance, atol=0.0)
    # Singular vectors are unique up to one phase for each pair.
    phase = (left.conj() * u).sum(dim=0)
    gap = 1.0 / float(values[0] - values[1])
    torch.testing.assert_close(u, left * phase, rtol=0.0, atol=gap * tolerance)
    torch.testing.assert_close(
        vh, phase.conj().unsqueeze(1) * right, rtol=0.0, atol=gap * tolerance
    )
    torch.testing.assert_close(
        _linalg.svdvals(matrix), values, rtol=tolerance, atol=0.0
    )
    assert float(_linalg.spectral_norm(matrix)) == pytest.approx(3.0, rel=tolerance)


def test_full_and_batched_singular_vectors() -> None:
    matrix, _, values, _ = _known_svd(600, 250, 250, torch.float64)
    u, s, vh = _linalg.svd(matrix, full_matrices=True)
    assert u.shape == (600, 600)
    torch.testing.assert_close(u.mT @ u, torch.eye(600, dtype=torch.float64))
    torch.testing.assert_close((u[:, :250] * s) @ vh, matrix)
    batch = _linalg.svd(torch.stack([matrix, 2 * matrix]))
    torch.testing.assert_close(batch[1], torch.stack([values, 2 * values]))


@pytest.mark.parametrize(("rows", "columns", "dtype"), _SHAPES)
def test_qr_factors(rows: int, columns: int, dtype: torch.dtype) -> None:
    size = min(rows, columns)
    orthogonal = _cosines(rows, size, dtype)
    # LAPACK makes the diagonal of R negative for some columns, so compare up to signs.
    triangular = torch.ones(size, columns, dtype=dtype).triu() / columns
    triangular += torch.eye(size, columns, dtype=dtype)
    matrix = orthogonal @ triangular
    q, r = _linalg.qr(matrix)
    signs = torch.sgn(torch.diagonal(r))
    tolerance = _precision(dtype)
    torch.testing.assert_close(q * signs, orthogonal, rtol=0.0, atol=tolerance)
    torch.testing.assert_close(
        r * signs.conj().unsqueeze(1), triangular, rtol=0.0, atol=tolerance
    )
    torch.testing.assert_close(_linalg.qr(matrix, mode="r")[1], r)


@pytest.mark.parametrize(("rows", "columns", "dtype"), _SHAPES)
@pytest.mark.parametrize("full_rank", [True, False])
def test_least_squares_and_pseudo_inverse(
    rows: int, columns: int, dtype: torch.dtype, full_rank: bool
) -> None:
    rank = min(rows, columns) // (1 if full_rank else 2)
    matrix, left, values, right = _known_svd(rows, columns, rank, dtype)
    inverse = (right.mH / values) @ left.mH
    # A part outside the range of the matrix must not change the solution.
    generator = torch.Generator().manual_seed(0)
    target = torch.randn(rows, 3, dtype=dtype, generator=generator)
    tolerance = _precision(dtype)
    solution = _linalg.lstsq(matrix, target)
    torch.testing.assert_close(solution, inverse @ target, rtol=0.0, atol=tolerance)
    torch.testing.assert_close(
        _linalg.lstsq(matrix, target[:, 0]), solution[:, 0], rtol=0.0, atol=tolerance
    )
    torch.testing.assert_close(_linalg.pinv(matrix), inverse, rtol=0.0, atol=tolerance)


def test_least_squares_does_not_depend_on_leftover_memory() -> None:
    """The default solver of PyTorch reads pivots from memory that it never sets."""
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(200, 4, dtype=torch.float64, generator=generator)
    zero = torch.zeros_like(noise[:, :1])
    # The second column repeats the first, so the smallest solution shares 0.8 equally.
    matrix = torch.cat([noise[:, :1], noise[:, :1], zero, noise[:, 2:]], dim=1)
    truth = torch.tensor([1.7, -0.9, 5.0, 0.3, 4.0], dtype=torch.float64)
    smallest = torch.tensor([0.4, 0.4, 0.0, 0.3, 4.0], dtype=torch.float64)
    for _ in range(20):
        blocks = [torch.ones(5, dtype=torch.int32) for _ in range(100)]
        del blocks
        torch.testing.assert_close(
            _linalg.lstsq(matrix, matrix @ truth), smallest, rtol=0.0, atol=1e-12
        )


def test_streamed_products_without_full_rank() -> None:
    """The third coordinate never changes, so its column of the operator is zero."""
    generator = torch.Generator().manual_seed(0)
    operator = torch.tensor(
        [[0.9, -0.3, 0.0], [0.3, 0.8, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
    )
    gram, cross = streaming_gram_init(
        3, dtype=torch.float64, device=torch.device("cpu")
    )
    for _ in range(10):
        state = torch.randn(3, dtype=torch.float64, generator=generator)
        state[2] = 0.0
        gram, cross = streaming_gram_update(gram, cross, state, operator @ state)
    torch.testing.assert_close(
        streaming_gram_solve(gram, cross), operator, rtol=0.0, atol=1e-10
    )


def test_exponential_fit_with_more_nodes_than_times() -> None:
    """One damped oscillation, seen at 8 times on 40 nodes."""
    generator = torch.Generator().manual_seed(0)
    small = torch.tensor([[0.9, -0.3], [0.3, 0.8]], dtype=torch.float64)
    shapes = torch.randn(2, 40, dtype=torch.float64, generator=generator)
    states = [torch.tensor([1.0, -0.5], dtype=torch.float64)]
    for _ in range(7):
        states.append(small @ states[-1])
    data = torch.stack(states) @ shapes
    operator = fit_opt_row_operator(data[:-1], data[1:], 2)
    torch.testing.assert_close(data[:-1] @ operator.T, data[1:], rtol=0.0, atol=1e-8)
    # On the plane of the oscillation it is the small matrix, and zero elsewhere.
    torch.testing.assert_close(
        operator,
        shapes.T @ small @ torch.linalg.inv(shapes @ shapes.T) @ shapes,
        rtol=0.0,
        atol=1e-8,
    )


def test_undoing_a_step_in_which_a_mode_vanished() -> None:
    """``exp(-10000)`` is zero, so that mode cannot be recovered and becomes zero."""
    options = {
        "generator": torch.diag(torch.tensor([-1e4, -0.1], dtype=torch.float64)),
        "control_matrix": torch.tensor([[0.0, 2.0]], dtype=torch.float64),
        "latent_dim": 2,
    }
    step = torch.tensor(1.0, dtype=torch.float64)
    control = torch.tensor([0.5], dtype=torch.float64)
    # The input adds 2 u (1 - exp(-0.1)) / 0.1 to the second mode.
    decay = math.exp(-0.1)
    after = torch.tensor([0.0, 3.0 * decay + (1.0 - decay) / 0.1], dtype=torch.float64)
    before = torch.tensor([0.0, 3.0], dtype=torch.float64)
    single = _invert_van_loan_step(after, control, delta_t=step, **options)
    torch.testing.assert_close(single, before, rtol=0.0, atol=1e-10)
    coupling = torch.zeros(1, 2, 2, dtype=torch.float64)
    bilinear = inverse_advance_bilinear(
        after, step, control, coupling=coupling, **options
    )
    torch.testing.assert_close(bilinear, before, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("seed", [74, 80, 113, 176])
def test_matrices_without_full_rank(seed: int) -> None:
    """PyTorch on macOS 26 reconstructs these matrices with errors above 20%."""
    matrix = _low_rank(seed)
    u, s, vh = _linalg.svd(matrix)
    identity = torch.eye(240, dtype=torch.float64)
    torch.testing.assert_close((u * s) @ vh, matrix)
    torch.testing.assert_close(u.mT @ u, identity)
    torch.testing.assert_close(vh @ vh.mT, identity)
    assert int((s > 1e-10 * s[0]).sum()) == 150
    torch.testing.assert_close(matrix @ _linalg.pinv(matrix) @ matrix, matrix)

    step = _cosines(240, 240, torch.float64)
    operator = fit_row_operator(matrix, matrix @ step.T, rank=150)
    torch.testing.assert_close(matrix @ operator.T, matrix @ step.T)


def test_gradients() -> None:
    """The gradient of ``sum(W * X)`` for ``A X = B`` is ``-A^-T W X^T``."""
    matrix, _, _, _ = _known_svd(300, 300, 300, torch.float64)
    generator = torch.Generator().manual_seed(0)
    target = torch.randn(300, 2, dtype=torch.float64, generator=generator)
    weight = torch.randn(300, 2, dtype=torch.float64, generator=generator)
    inverse = _linalg.pinv(matrix)
    matrix.requires_grad_()
    target.requires_grad_()
    solution = _linalg.lstsq(matrix, target)
    (weight * solution).sum().backward()
    torch.testing.assert_close(target.grad, inverse.T @ weight)
    torch.testing.assert_close(
        matrix.grad, -inverse.T @ weight @ solution.detach().T, rtol=1e-9, atol=1e-11
    )

    tall, left, _, right = _known_svd(600, 250, 250, torch.float64)
    tall.requires_grad_()
    _linalg.svd(tall)[1].sum().backward()
    torch.testing.assert_close(tall.grad, left @ right, rtol=1e-9, atol=1e-11)
    tall.grad = None
    _linalg.pinv(tall).sum().backward()
    assert tall.grad is not None and bool(torch.isfinite(tall.grad).all())


def test_values_that_are_not_finite() -> None:
    matrix, _, _, _ = _known_svd(600, 250, 250, torch.float64)
    small = matrix[:, :5].clone()
    matrix[3, 4] = torch.nan
    assert bool(_linalg.lstsq(matrix, matrix[:, 0]).isnan().all())
    for value in (torch.nan, torch.inf):
        small[3, 4] = value
        assert bool(_linalg.lstsq(small, small[:, 0]).isnan().all())
    with pytest.raises(torch.linalg.LinAlgError):
        _linalg.svd(matrix)


def test_iteration_that_does_not_converge(monkeypatch: pytest.MonkeyPatch) -> None:
    """NumPy rejects about one matrix without full rank in 1500; a second try works."""
    decompose = np.linalg.svd
    failures = [1]

    def flaky(array: np.ndarray, full_matrices: bool) -> tuple[np.ndarray, ...]:
        if failures[0] > 0:
            failures[0] -= 1
            raise np.linalg.LinAlgError("SVD did not converge")
        return decompose(array, full_matrices=full_matrices)

    monkeypatch.setattr(np.linalg, "svd", flaky)
    matrix, _, values, _ = _known_svd(250, 600, 250, torch.float64)
    u, s, vh = _linalg.svd(matrix)
    torch.testing.assert_close(s, values)
    torch.testing.assert_close((u * s) @ vh, matrix)
    failures[0] = 2
    with pytest.raises(torch.linalg.LinAlgError, match="did not converge"):
        _linalg.svd(matrix)


def test_route_depends_on_size_and_system(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _linalg._needs_safe_route(torch.empty(600, 300))
    assert not _linalg._needs_safe_route(torch.empty(100_000, 64))
    monkeypatch.setattr(_linalg, "sys", SimpleNamespace(platform="linux"))
    assert not _linalg._needs_safe_route(torch.empty(600, 300))


@pytest.mark.parametrize("rank", [None, 300])
def test_linear_dynamics_of_300_nodes(rank: int | None) -> None:
    """The fits recover an operator that is known, from 640 pairs of states."""
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(640, 300, dtype=torch.float64, generator=generator)
    operator = 0.9 * _cosines(300, 300, torch.float64)
    after = states @ operator.T
    for fit in (fit_row_operator, fit_tls_row_operator):
        torch.testing.assert_close(
            fit(states, after, rank), operator, rtol=0.0, atol=1e-10
        )
    empty = states.new_empty(0, 300)
    factor, cross = streaming_qr_update(empty, empty, states, after)
    torch.testing.assert_close(
        torch.linalg.solve_triangular(factor, cross, upper=True),
        operator.T,
        rtol=0.0,
        atol=1e-10,
    )


@pytest.mark.parametrize("feedback", [False, True])
def test_graph_model_with_200_terms_per_node(feedback: bool) -> None:
    """The fit recovers known dynamics and reports an input that follows the state."""
    nodes, channels = 10, 100
    generator = torch.Generator().manual_seed(0)
    ring = torch.arange(nodes)
    edges = torch.stack([ring, (ring + 1) % nodes])
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    own = 0.5 * _cosines(channels, channels, torch.float64)
    coupling = 0.1 * own.flip(0)
    effect = torch.randn(channels, dtype=torch.float64, generator=generator)
    recordings = []
    for _ in range(40):
        states = torch.randn(
            3, nodes, channels, dtype=torch.float64, generator=generator
        )
        inputs = torch.randn(3, nodes, 1, dtype=torch.float64, generator=generator)
        for step in range(2):
            now = states[step]
            if feedback:
                inputs[step] = -0.2 * now[:, :1]
            states[step + 1] = (
                now @ own.T
                + graph_laplacian_matvec(edges, now) @ coupling.T
                + inputs[step] * effect
            )
        recordings.append(
            GraphSnapshotSequence.from_arrays(
                states, edges, control_inputs=inputs, dtype=torch.float64
            )
        )
    model = GraphDMDBaseline(adjacency="laplacian", ridge=1e-13)
    data = MultiTrajectory(recordings)
    if feedback:
        with pytest.warns(UserWarning, match="follow from the state"):
            model.fit(data)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(data)
    operator = model.operator
    assert operator is not None
    for fitted, true in ((operator.K_self, own), (operator.K_nbr, coupling)):
        torch.testing.assert_close(
            fitted[:channels, :channels], true, rtol=0.0, atol=1e-8
        )
    torch.testing.assert_close(
        operator.state_dict()["_self.B"][0, :channels], effect, rtol=0.0, atol=1e-8
    )


def test_adaptation_with_300_latent_coordinates() -> None:
    generator = torch.Generator().manual_seed(0)
    operator = 0.9 * _cosines(300, 300, torch.float64)
    adapter = RecursiveKoopmanAdapter(300, regularization=1e10)
    states = torch.randn(700, 300, dtype=torch.float64, generator=generator)
    adapter.update(states, states @ operator.T)
    torch.testing.assert_close(
        adapter.discrete_matrix.double(), operator, rtol=0.0, atol=1e-6
    )


@pytest.mark.skipif(
    not Path(_GUARD_ALLOCATOR).exists(), reason="needs the guard allocator of macOS"
)
def test_no_write_out_of_bounds() -> None:
    """Under Apple's guard allocator, a write out of bounds kills the process."""
    # Loading only this module keeps the test short: the allocator is slow.
    code = """
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("_linalg", sys.argv[1])
_linalg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_linalg)
for rows, columns in ((600, 300), (600, 600)):
    matrix = torch.randn(rows, columns, dtype=torch.float64)
    _linalg.qr(matrix)
    _linalg.svd(matrix)
    _linalg.svdvals(matrix)
    _linalg.spectral_norm(matrix)
    _linalg.pinv(matrix)
    _linalg.lstsq(matrix, matrix[:, :3])
print("finished")
"""
    environment = {**os.environ, "DYLD_INSERT_LIBRARIES": _GUARD_ALLOCATOR}
    result = subprocess.run(
        [sys.executable, "-c", code, str(_linalg.__file__)],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "finished", result.stderr[-2000:]


def test_library_does_not_call_the_faulty_functions_directly() -> None:
    """``_linalg`` is the only module that may call them.

    ``svdvals``, ``cond``, and ``matrix_norm`` are safe for square matrices, and
    ``pinv`` with ``hermitian=True`` uses eigenvalues.
    """
    package = Path(koopman_graph.__file__).parent
    found = []
    for path in sorted(package.rglob("*.py")):
        if path.name == "_linalg.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            hermitian = any(keyword.arg == "hermitian" for keyword in node.keywords)
            if name in {f"torch.linalg.{f}" for f in ("qr", "svd", "lstsq")} or (
                name == "torch.linalg.pinv" and not hermitian
            ):
                found.append(f"{path.relative_to(package)}:{node.lineno} {name}")
    assert found == []
