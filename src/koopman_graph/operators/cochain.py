"""Operators for latent states on nodes and on edges (cochains).

:class:`~koopman_graph.operators.CochainState` holds the states and
:class:`~koopman_graph.operators.CochainKoopmanOperator` advances them.
:func:`~koopman_graph.operators.boundary_nilpotency` checks a pair of incidence
matrices. Use these when flows on edges matter, not only values on nodes. Background:
Lim (2020; ``Lim2020Hodge``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from koopman_graph.observables import boundary_incidence_b1

DEFAULT_NILPOTENCY_ATOL = 1e-6

__all__ = [
    "DEFAULT_NILPOTENCY_ATOL",
    "BoundaryNilpotencyReport",
    "CochainKoopmanOperator",
    "CochainState",
    "boundary_nilpotency",
]


def _require_feature_matrix(name: str, value: Tensor) -> None:
    """Check that a table of states is real, finite, and two-dimensional.

    Parameters
    ----------
    name : str
        Name of the argument in the error message.
    value : Tensor
        Table with shape ``(num_cells, d)``.

    Raises
    ------
    TypeError
        If ``value`` is not a tensor.
    ValueError
        If the shape, type, or a value is wrong.
    """
    if not isinstance(value, Tensor):
        msg = f"{name} must be a Tensor, got {type(value).__name__}"
        raise TypeError(msg)
    if value.is_complex():
        raise ValueError(f"{name} must be real")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if int(value.ndim) != 2 or int(value.shape[0]) < 0:
        raise ValueError(
            f"{name} must have shape (n_cells, d), got {tuple(value.shape)}"
        )
    if int(value.shape[1]) < 1:
        raise ValueError(f"{name} latent width must be >= 1, got {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class CochainState:
    """Latent states on the nodes and edges of a graph.

    In topology these are cochains of degree 0 and 1.

    Attributes
    ----------
    node : Tensor
        Node states with shape ``(N, d)``.
    edge : Tensor
        Edge states with shape ``(E, d)``.
    face : Tensor or None
        Face states with shape ``(F, d2)``. The operator passes them on unchanged.
    """

    node: Tensor
    edge: Tensor
    face: Tensor | None = None

    def __post_init__(self) -> None:
        """Check the shapes and types of all states.

        Raises
        ------
        TypeError
            If a field is not a tensor.
        ValueError
            If a shape, type, or value is wrong.
        """
        _require_feature_matrix("node", self.node)
        _require_feature_matrix("edge", self.edge)
        if int(self.node.shape[1]) != int(self.edge.shape[1]):
            msg = (
                "node and edge must share latent width d, "
                f"got {tuple(self.node.shape)} and {tuple(self.edge.shape)}"
            )
            raise ValueError(msg)
        if self.face is not None:
            _require_feature_matrix("face", self.face)


@dataclass(frozen=True)
class BoundaryNilpotencyReport:
    """Result of checking that two incidence matrices satisfy ``B_1 B_2 = 0``.

    Attributes
    ----------
    product : Tensor
        Product ``B_1 B_2`` with shape ``(N, F)``.
    max_abs : float
        Largest absolute entry of the product.
    atol : float
        Tolerance used for ``nilpotent``.
    nilpotent : bool
        ``True`` when ``max_abs <= atol``.
    """

    product: Tensor
    max_abs: float
    atol: float
    nilpotent: bool

    def __post_init__(self) -> None:
        """Check the product and the tolerance.

        Raises
        ------
        ValueError
            If the product is not a matrix or a number is invalid.
        """
        if self.product.ndim != 2:
            msg = f"product must have shape (N, F), got {tuple(self.product.shape)}"
            raise ValueError(msg)
        if not math.isfinite(self.max_abs) or self.max_abs < 0.0:
            raise ValueError(
                f"max_abs must be a finite non-negative float, got {self.max_abs!r}"
            )
        if not math.isfinite(self.atol) or self.atol < 0.0:
            raise ValueError(
                f"atol must be a finite non-negative float, got {self.atol!r}"
            )


def boundary_nilpotency(
    b1: Tensor,
    b2: Tensor,
    *,
    atol: float = DEFAULT_NILPOTENCY_ATOL,
) -> BoundaryNilpotencyReport:
    """Check that two incidence matrices satisfy ``B_1 B_2 = 0``.

    The boundary of a boundary is empty, so the product is zero when nodes, edges, and
    faces are oriented consistently (``Lim2020Hodge``).
    :func:`~koopman_graph.nn.boundary_incidence_b2` builds ``B_2``.

    Parameters
    ----------
    b1 : Tensor
        Signed node-edge incidence ``B_1`` with shape ``(N, E)``.
    b2 : Tensor
        Signed edge-face incidence ``B_2`` with shape ``(E, F)``.
    atol : float, optional
        Tolerance for each entry. Default is ``1e-6``.

    Returns
    -------
    BoundaryNilpotencyReport
        The product, its largest entry, and whether it is within tolerance.

    Raises
    ------
    TypeError
        If an argument is not a tensor.
    ValueError
        If shapes, dtypes, or ``atol`` are invalid.
    """
    if not isinstance(b1, Tensor) or not isinstance(b2, Tensor):
        raise TypeError("b1 and b2 must be tensors")
    if b1.ndim != 2 or b2.ndim != 2:
        msg = f"b1 and b2 must be 2-D, got {tuple(b1.shape)} and {tuple(b2.shape)}"
        raise ValueError(msg)
    if int(b1.shape[1]) != int(b2.shape[0]):
        msg = (
            "b1 columns must match b2 rows (shared E), "
            f"got {tuple(b1.shape)} and {tuple(b2.shape)}"
        )
        raise ValueError(msg)
    if not bool(torch.isfinite(b1).all().item()) or not bool(
        torch.isfinite(b2).all().item()
    ):
        raise ValueError("b1 and b2 must be finite")
    if not math.isfinite(float(atol)) or float(atol) < 0.0:
        raise ValueError(f"atol must be a finite non-negative float, got {atol!r}")
    product = b1 @ b2
    max_abs = float(product.abs().max().item()) if int(product.numel()) else 0.0
    return BoundaryNilpotencyReport(
        product=product,
        max_abs=max_abs,
        atol=float(atol),
        nilpotent=max_abs <= float(atol),
    )


class CochainKoopmanOperator(nn.Module):
    """Advance node states and edge states of a fixed graph by one step.

    Each kind of state has its own matrix. Optional cross terms couple them through the
    signed node-edge incidence :math:`B_1`:

    .. math::

        z_0^{+} = z_0 K_0^{\\top} + (B_1 z_1) C_{0\\leftarrow 1}^{\\top}

        z_1^{+} = z_1 K_1^{\\top} + (B_1^{\\top} z_0) C_{1\\leftarrow 0}^{\\top}

    Parameters
    ----------
    latent_dim : int
        Width of the node and edge states.
    edge_index : Tensor
        Edges with shape ``(2, E)``, one column per undirected edge. The direction sets
        the sign of the edge states.
    num_nodes : int
        Number of nodes.
    use_cross_degree : bool, optional
        Whether to include the cross terms. Default is ``False``.

    Notes
    -----
    Both matrices start at ``0.5 I`` and the cross terms at zero.
    :class:`~koopman_graph.GraphKoopmanModel` does not build this operator; train it as
    a module of your own. To couple node states through the graph Laplacian in a model,
    use ``koopman="hodge"``.

    References
    ----------
    Lim, L.-H. (2020). Hodge Laplacians on graphs. *SIAM Review*
    62:685–715. doi:10.1137/18M1223101 (``Lim2020Hodge``).
    Hajij, M. et al. (2024). TopoX: a suite of Python packages for
    machine learning on topological domains. arXiv:2402.02441
    (``TopoX2024``).
    """

    def __init__(
        self,
        latent_dim: int,
        edge_index: Tensor,
        *,
        num_nodes: int,
        use_cross_degree: bool = False,
    ) -> None:
        """Create the matrices and the incidence matrix ``B_1``.

        Parameters
        ----------
        latent_dim : int
            Width of the node and edge states.
        edge_index : Tensor
            Edges with shape ``(2, E)``, one column per undirected edge.
        num_nodes : int
            Number of nodes.
        use_cross_degree : bool, optional
            Whether to include the cross terms. Default is ``False``.

        Raises
        ------
        ValueError
            If dimensions or ``edge_index`` are invalid.
        """
        super().__init__()
        if isinstance(latent_dim, bool) or not isinstance(latent_dim, int):
            raise ValueError(f"latent_dim must be a positive int, got {latent_dim!r}")
        if int(latent_dim) < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, int):
            raise ValueError(f"num_nodes must be a positive int, got {num_nodes!r}")
        if int(num_nodes) < 1:
            raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
        if not isinstance(use_cross_degree, bool):
            msg = f"use_cross_degree must be a bool, got {use_cross_degree!r}"
            raise ValueError(msg)
        width = int(latent_dim)
        nodes = int(num_nodes)
        incidence = boundary_incidence_b1(edge_index, num_nodes=nodes)
        self.latent_dim = width
        self.num_nodes = nodes
        self.num_edges = int(incidence.shape[1])
        self.use_cross_degree = bool(use_cross_degree)
        self.register_buffer("incidence", incidence)
        self.k_node = nn.Parameter(0.5 * torch.eye(width))
        self.k_edge = nn.Parameter(0.5 * torch.eye(width))
        self.c_node_from_edge = nn.Parameter(torch.zeros(width, width))
        self.c_edge_from_node = nn.Parameter(torch.zeros(width, width))

    def _incidence_for(self, state: CochainState) -> Tensor:
        """Return ``B_1`` with the device and type of the state.

        Parameters
        ----------
        state : CochainState
            Current state.

        Returns
        -------
        Tensor
            Incidence matrix with shape ``(N, E)``.

        Raises
        ------
        ValueError
            If the state does not fit the graph.
        """
        if int(state.node.shape[0]) != self.num_nodes:
            msg = (
                "state.node rows must equal num_nodes "
                f"{self.num_nodes}, got {tuple(state.node.shape)}"
            )
            raise ValueError(msg)
        if int(state.edge.shape[0]) != self.num_edges:
            msg = (
                "state.edge rows must equal num_edges "
                f"{self.num_edges}, got {tuple(state.edge.shape)}"
            )
            raise ValueError(msg)
        if int(state.node.shape[1]) != self.latent_dim:
            msg = (
                "state latent width must equal latent_dim "
                f"{self.latent_dim}, got {tuple(state.node.shape)}"
            )
            raise ValueError(msg)
        return self.incidence.to(dtype=state.node.dtype, device=state.node.device)

    def commuting_residual(self, state: CochainState) -> Tensor:
        """Return how far node and edge dynamics are from commuting with the gradient.

        With the discrete gradient ``d_0 = B_1^T``, the residual is
        ``d_0 (z_0 K_0^T) - (d_0 z_0) K_1^T``. It is zero when both matrices are equal.
        Without cross terms, edge states that start as differences of node states then
        stay so.

        Parameters
        ----------
        state : CochainState
            Current state. Only the node states are used.

        Returns
        -------
        Tensor
            Residual with shape ``(E, d)``.
        """
        incidence = self._incidence_for(state)
        coboundary = incidence.transpose(0, 1) @ state.node
        left = incidence.transpose(0, 1) @ (state.node @ self.k_node.transpose(-1, -2))
        right = coboundary @ self.k_edge.transpose(-1, -2)
        return left - right

    def commuting_loss(self, state: CochainState) -> Tensor:
        """Return the mean square of :meth:`commuting_residual`, for use as a loss.

        Parameters
        ----------
        state : CochainState
            Current state. Only the node states are used.

        Returns
        -------
        Tensor
            Scalar.
        """
        residual = self.commuting_residual(state)
        return residual.square().mean()

    def advance(self, state: CochainState) -> CochainState:
        """Advance node and edge states by one step.

        Parameters
        ----------
        state : CochainState
            Current state.

        Returns
        -------
        CochainState
            Next state. Face states are unchanged.
        """
        incidence = self._incidence_for(state)
        node_next = state.node @ self.k_node.transpose(-1, -2)
        edge_next = state.edge @ self.k_edge.transpose(-1, -2)
        if self.use_cross_degree:
            node_next = node_next + (
                incidence @ state.edge
            ) @ self.c_node_from_edge.transpose(-1, -2)
            edge_next = edge_next + (
                incidence.transpose(0, 1) @ state.node
            ) @ self.c_edge_from_node.transpose(-1, -2)
        return CochainState(node=node_next, edge=edge_next, face=state.face)

    def forward(self, state: CochainState) -> CochainState:
        """Advance node and edge states by one step, the same as :meth:`advance`.

        Parameters
        ----------
        state : CochainState
            Current state.

        Returns
        -------
        CochainState
            Next state.
        """
        return self.advance(state)
