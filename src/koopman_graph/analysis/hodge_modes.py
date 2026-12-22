"""Split Koopman modes into gradient, curl, and harmonic parts.

A signal on the edges of a graph splits into a part that is the difference of node
potentials (gradient), a part that circulates around faces (curl), and a remainder that
circulates around cycles (harmonic).
:func:`~koopman_graph.analysis.hodge_decompose_modes` applies this Hodge decomposition
(``Lim2020Hodge``)

.. math::

    z_k = d_{k-1}\\alpha + \\delta_{k+1}\\beta + \\gamma

to eigenvectors on nodes (:math:`k=0`) or edges (:math:`k=1`), using the signed
node-edge incidence matrix :math:`B_1`. On nodes the gradient part is zero and ``curl``
is the image of :math:`\\delta_1=B_1`. On edges faces are not used, so ``curl`` is zero
and ``gradient`` is the image of :math:`d_0=B_1^{\\top}`. A cycle with consistent
orientation has one harmonic edge signal: the constant circulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph import _linalg
from koopman_graph.observables import boundary_incidence_b1
from koopman_graph.spectrum_types import KoopmanSpectrum

DEFAULT_HODGE_ATOL = 1e-6

__all__ = [
    "DEFAULT_HODGE_ATOL",
    "HodgeModeComponents",
    "hodge_decompose_modes",
]


@dataclass(frozen=True)
class HodgeModeComponents:
    """Gradient, curl, and harmonic parts of a set of modes.

    Attributes
    ----------
    gradient : Tensor
        Image of :math:`d_{k-1}`, shape ``(n_cells, n_modes)``, in the units of the
        eigenvectors. Zero for :math:`k=0`.
    curl : Tensor
        Image of :math:`\\delta_{k+1}`, shape ``(n_cells, n_modes)``. Zero for
        :math:`k=1`, because faces are not used.
    harmonic : Tensor
        Part in :math:`\\ker L_k`, shape ``(n_cells, n_modes)``. For edge modes it
        measures circulation around cycles.
    """

    gradient: Tensor
    curl: Tensor
    harmonic: Tensor

    def __post_init__(self) -> None:
        """Check that the three parts share one two-dimensional shape.

        Raises
        ------
        ValueError
            If the shapes differ or are not two-dimensional.
        """
        shape = tuple(self.gradient.shape)
        if self.gradient.ndim != 2 or int(self.gradient.shape[1]) < 1:
            msg = f"gradient must have shape (n_cells, n_modes), got {shape}"
            raise ValueError(msg)
        if tuple(self.curl.shape) != shape or tuple(self.harmonic.shape) != shape:
            msg = (
                "gradient, curl, and harmonic must share shape "
                f"{shape}; got {tuple(self.curl.shape)} and "
                f"{tuple(self.harmonic.shape)}"
            )
            raise ValueError(msg)


def _project_image(basis: Tensor, vectors: Tensor) -> Tensor:
    """Project columns of ``vectors`` onto :math:`\\operatorname{im}(basis)`.

    Parameters
    ----------
    basis : Tensor
        Matrix whose columns span the target subspace, shape
        ``(n_cells, n_gen)``.
    vectors : Tensor
        Columns to project, shape ``(n_cells, n_modes)``.

    Returns
    -------
    Tensor
        Projected columns, same shape as ``vectors``.
    """
    if int(basis.shape[1]) == 0:
        return torch.zeros_like(vectors)
    coefficients = torch.linalg.lstsq(basis, vectors).solution
    return basis @ coefficients


def _resolve_degree(
    n_rows: int,
    *,
    num_nodes: int,
    num_edges: int,
    degree: int | None,
) -> int:
    """Choose nodes or edges from the eigenvector length, or check the choice.

    Parameters
    ----------
    n_rows : int
        Number of rows of the eigenvector matrix.
    num_nodes : int
        Number of nodes.
    num_edges : int
        Number of edges.
    degree : int or None
        ``0`` for nodes, ``1`` for edges, or ``None`` to infer it.

    Returns
    -------
    int
        ``0`` or ``1``.

    Raises
    ------
    ValueError
        If the degree is not 0 or 1, or the row count does not match it.
    """
    if degree is None:
        if n_rows == int(num_nodes):
            return 0
        if n_rows == int(num_edges):
            return 1
        msg = (
            "eigenvector rows must equal num_nodes or num_edges to infer "
            f"degree, got rows={n_rows}, N={num_nodes}, E={num_edges}"
        )
        raise ValueError(msg)
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise ValueError(f"degree must be 0 or 1, got {degree!r}")
    if int(degree) not in {0, 1}:
        msg = f"degree must be 0 (nodes) or 1 (edges), got {degree}"
        raise ValueError(msg)
    expected = int(num_nodes) if int(degree) == 0 else int(num_edges)
    if n_rows != expected:
        kind = "num_nodes" if int(degree) == 0 else "num_edges"
        msg = (
            f"degree={degree} requires eigenvector rows equal to {kind} "
            f"{expected}, got {n_rows}"
        )
        raise ValueError(msg)
    return int(degree)


def hodge_decompose_modes(
    spectrum: KoopmanSpectrum,
    edge_index: Tensor,
    *,
    num_nodes: int,
    degree: int | None = None,
) -> HodgeModeComponents:
    """Split eigenvectors into gradient, curl, and harmonic parts.

    Each eigenvector column is a signal on the nodes or on the oriented edges of the
    graph. The real and imaginary parts of complex columns are projected separately. The
    result depends only on the graph and the eigenvectors; whether an edge signal is a
    physical flow depends on what your edge data measure.

    Parameters
    ----------
    spectrum : KoopmanSpectrum
        Spectrum whose eigenvectors have ``num_nodes`` rows (:math:`k=0`) or one row per
        column of ``edge_index`` (:math:`k=1`).
    edge_index : Tensor
        Oriented edges with shape ``(2, E)``, one column per undirected edge.
    num_nodes : int
        Number of nodes :math:`N`.
    degree : int or None, optional
        ``0`` for node signals or ``1`` for edge signals. ``None`` infers it from the
        number of rows and picks ``0`` when ``num_nodes == num_edges``, so pass
        ``degree=1`` for edge signals on a cycle graph.

    Returns
    -------
    HodgeModeComponents
        Three parts with shape ``(n_cells, n_modes)`` that sum to the eigenvectors.

    Raises
    ------
    TypeError
        If ``spectrum`` is not a :class:`~koopman_graph.spectrum_types.KoopmanSpectrum`.
    ValueError
        If ``num_nodes``, ``edge_index``, ``degree``, or the eigenvector shape is
        invalid.

    Notes
    -----
    Without edges :math:`L_0=0`, so every node signal is harmonic. The curl of edge
    signals around faces (:math:`\\operatorname{im} B_2`) is not computed and stays in
    ``harmonic``.

    References
    ----------
    Lim, L.-H. (2020). Hodge Laplacians on graphs. *SIAM Review*
    62:685–715. doi:10.1137/18M1223101 (``Lim2020Hodge``).
    Hajij, M. et al. (2024). TopoX: a suite of Python packages for
    machine learning on topological domains. arXiv:2402.02441
    (``TopoX2024``).
    """
    if not isinstance(spectrum, KoopmanSpectrum):
        msg = f"spectrum must be a KoopmanSpectrum, got {type(spectrum).__name__}"
        raise TypeError(msg)
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int):
        raise ValueError(f"num_nodes must be a positive int, got {num_nodes!r}")
    if int(num_nodes) < 1:
        raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
    vectors = spectrum.eigenvectors
    if vectors.ndim != 2 or int(vectors.shape[0]) < 1 or int(vectors.shape[1]) < 1:
        msg = (
            "spectrum.eigenvectors must have shape (n_cells, n_modes) "
            f"with n_cells >= 1, got {tuple(vectors.shape)}"
        )
        raise ValueError(msg)
    if not bool(torch.isfinite(vectors).all().item()):
        raise ValueError("spectrum.eigenvectors must be finite")
    incidence = boundary_incidence_b1(edge_index, num_nodes=int(num_nodes))
    resolved = _resolve_degree(
        int(vectors.shape[0]),
        num_nodes=int(num_nodes),
        num_edges=int(incidence.shape[1]),
        degree=degree,
    )
    working = _linalg.on_solver_device(vectors.detach()).to(dtype=torch.complex128)
    real = working.real.to(dtype=torch.float64)
    imag = working.imag.to(dtype=torch.float64)
    incidence64 = incidence.to(dtype=torch.float64, device=working.device)
    if resolved == 0:
        gradient_real = torch.zeros_like(real)
        curl_real = _project_image(incidence64, real)
        harmonic_real = real - curl_real
        gradient_imag = torch.zeros_like(imag)
        curl_imag = _project_image(incidence64, imag)
        harmonic_imag = imag - curl_imag
    else:
        coboundary = incidence64.transpose(0, 1)
        gradient_real = _project_image(coboundary, real)
        curl_real = torch.zeros_like(real)
        harmonic_real = real - gradient_real
        gradient_imag = _project_image(coboundary, imag)
        curl_imag = torch.zeros_like(imag)
        harmonic_imag = imag - gradient_imag
    if not vectors.is_complex():
        return HodgeModeComponents(
            gradient=gradient_real.to(dtype=vectors.dtype),
            curl=curl_real.to(dtype=vectors.dtype),
            harmonic=harmonic_real.to(dtype=vectors.dtype),
        )
    return HodgeModeComponents(
        gradient=torch.complex(gradient_real, gradient_imag).to(dtype=vectors.dtype),
        curl=torch.complex(curl_real, curl_imag).to(dtype=vectors.dtype),
        harmonic=torch.complex(harmonic_real, harmonic_imag).to(dtype=vectors.dtype),
    )
