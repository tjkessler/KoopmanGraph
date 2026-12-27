"""How fast the fastest mode of a graph operator grows on a given graph.

The matrices of a graph operator are shared by all nodes, so one fit applies to any
graph. Whether its modes decay depends on the graph, however: with
``adjacency="laplacian"`` or with several hops, a hub with more links than any training
node can make a mode grow although every training graph was stable.

With one filter matrix ``Â`` the modes of the network are those of the small matrices
``B(μ) = Σ_k μ^k K_k``, one for each eigenvalue ``μ`` of ``Â``. The eigenvalues of the
graph are then all that is needed, and can be reused for other fits. With one-way edges
they are those of the groups of nodes that reach each other, so a tree has a trivial
spectrum. A general eigenvalue solver would miss that: on long chains rounding errors
move its results far away.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import torch
from torch import Tensor

from koopman_graph.graph_utils.topology import (
    dense_graph_laplacian,
    dense_symmetric_normalized_adjacency,
    graph_laplacian_matvec,
    node_degrees,
    random_walk_normalized_adjacency_edge_weights,
    symmetric_normalized_adjacency_edge_weights,
    symmetric_normalized_adjacency_matvec,
)
from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.stable import is_undirected_topology

# Largest graph, and largest group of nodes that reach each other along one-way edges,
# whose eigenvalues are all computed. Above, undirected graphs use the range between
# their extreme eigenvalues, and others use repeated steps.
_MAX_EXACT_NODES = 1024
# Largest matrix of a network with two-way coupling that is decomposed.
_MAX_EXACT_STATES = 512
# Coupling in one direction below this share of the other is rounding.
_NEGLIGIBLE = 1e-8
# Largest network whose matrix is decomposed if nothing is known about its structure.
_MAX_DENSE_STATES = 1500
_RANGE_POINTS = 513
_LANCZOS_STEPS = 80
_REPEATED_STEPS = 256
_BALANCING_STEPS = 200
_AMPLIFICATION_SWEEPS = 10

# Rows, columns, and values of a sparse matrix.
_Walk = tuple[Tensor, Tensor, Tensor]


def graph_eigenvalues(
    adjacency: str,
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Tensor | None = None,
) -> Tensor | None:
    """Return the eigenvalues of a graph as an operator sees it.

    Parameters
    ----------
    adjacency : {"symmetric", "random_walk", "dual_random_walk", "laplacian"}
        How the operator normalizes the graph.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(E,)``.

    Returns
    -------
    Tensor or None
        Different eigenvalues, real for undirected graphs. For large undirected graphs,
        points that cover their range. ``None`` if one matrix does not describe the
        coupling, or too many nodes reach each other along one-way edges.
    """
    if adjacency == "dual_random_walk":
        return None
    edges = edge_index.cpu()
    weight = None if edge_weight is None else edge_weight.detach().cpu().double()
    laplacian = adjacency == "laplacian"
    if not is_undirected_topology(edges, num_nodes, weight):
        return _one_way_eigenvalues(adjacency, edges, num_nodes, weight)
    if num_nodes > _MAX_EXACT_NODES:
        low, high = _extreme_eigenvalues(edges, num_nodes, weight, laplacian)
        return torch.linspace(low, high, _RANGE_POINTS, dtype=torch.float64)
    # The random-walk matrix of an undirected graph has the same eigenvalues as the
    # symmetric one.
    assemble = (
        dense_graph_laplacian if laplacian else dense_symmetric_normalized_adjacency
    )
    matrix = assemble(edges, num_nodes, edge_weight=weight, dtype=torch.float64)
    return torch.linalg.eigvalsh(0.5 * (matrix + matrix.T))


def _one_way_eigenvalues(
    adjacency: str, edges: Tensor, num_nodes: int, weight: Tensor | None
) -> Tensor | None:
    """Return the eigenvalues of a graph with one-way edges.

    Ordered by groups of nodes that reach each other, the matrix is block triangular, so
    its eigenvalues are those of the blocks. A node on no cycle is a block of its own.

    Parameters
    ----------
    adjacency : {"symmetric", "random_walk", "laplacian"}
        How the operator normalizes the graph.
    edges : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes.
    weight : Tensor or None
        Edge weights.

    Returns
    -------
    Tensor or None
        Different eigenvalues, or ``None`` if a group is too large.
    """
    reader, read, entries = _graph_entries(adjacency, edges, num_nodes, weight)
    group = _mutually_reachable(torch.stack([reader, read]), num_nodes)
    sizes = torch.bincount(group)
    if int(sizes.max()) > _MAX_EXACT_NODES:
        return None
    diagonal = torch.zeros(num_nodes, dtype=torch.float64)
    loops = reader == read
    diagonal.index_add_(0, reader[loops], entries[loops])
    found = [diagonal[sizes[group] == 1].unique().to(torch.complex128)]
    position = torch.zeros(num_nodes, dtype=torch.long)
    for label in torch.nonzero(sizes > 1)[:, 0].tolist():
        members = torch.nonzero(group == label)[:, 0]
        count = len(members)
        position[members] = torch.arange(count)
        links = (group[reader] == label) & (group[read] == label)
        walk = (position[reader[links]], position[read[links]], entries[links])
        ((rows, columns, values),) = _balance([walk], [1.0], count)
        block = torch.zeros(count, count, dtype=torch.float64)
        block.index_put_((rows, columns), values, accumulate=True)
        found.append(torch.linalg.eigvals(block))
    return torch.cat(found)


def _graph_entries(
    adjacency: str, edges: Tensor, num_nodes: int, weight: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the entries of the matrix that couples neighbors.

    Parameters
    ----------
    adjacency : {"symmetric", "random_walk", "laplacian"}
        How the operator normalizes the graph.
    edges : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes.
    weight : Tensor or None
        Edge weights.

    Returns
    -------
    tuple of Tensor
        Rows, columns, and values. Repeated positions add up.
    """
    if adjacency == "laplacian":
        # Row i holds the sum of the weights on the diagonal and minus each weight.
        if weight is None:
            weight = torch.ones(edges.shape[1], dtype=torch.float64)
        degrees = torch.zeros(num_nodes, dtype=torch.float64)
        degrees.index_add_(0, edges[0], weight)
        nodes = torch.arange(num_nodes)
        return (
            torch.cat([edges[0], nodes]),
            torch.cat([edges[1], nodes]),
            torch.cat([-weight, degrees]),
        )
    normalize = (
        random_walk_normalized_adjacency_edge_weights
        if adjacency == "random_walk"
        else symmetric_normalized_adjacency_edge_weights
    )
    entries = normalize(
        edges, num_nodes=num_nodes, edge_weight=weight, dtype=torch.float64
    )
    return edges[0], edges[1], entries


def _mutually_reachable(edges: Tensor, num_nodes: int) -> Tensor:
    """Number the groups of nodes that reach each other along the edges.

    Parameters
    ----------
    edges : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        Group of each node (its strongly connected component).
    """
    neighbors: list[list[int]] = [[] for _ in range(num_nodes)]
    reverse: list[list[int]] = [[] for _ in range(num_nodes)]
    for start, end in edges.T.tolist():
        neighbors[start].append(end)
        reverse[end].append(start)
    # Kosaraju: order the nodes by when a search leaves them, then collect groups with
    # searches against the edges, last node first.
    seen = [False] * num_nodes
    order: list[int] = []
    for root in range(num_nodes):
        if seen[root]:
            continue
        seen[root] = True
        stack = [(root, iter(neighbors[root]))]
        while stack:
            node, links = stack[-1]
            for link in links:
                if not seen[link]:
                    seen[link] = True
                    stack.append((link, iter(neighbors[link])))
                    break
            else:
                order.append(node)
                stack.pop()
    group = [-1] * num_nodes
    count = 0
    for root in reversed(order):
        if group[root] >= 0:
            continue
        group[root] = count
        pending = [root]
        while pending:
            for link in reverse[pending.pop()]:
                if group[link] < 0:
                    group[link] = count
                    pending.append(link)
        count += 1
    return torch.tensor(group, dtype=torch.long)


def network_spectral_radius(
    operator: GraphKoopmanOperator,
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    *,
    eigenvalues: Tensor | None = None,
) -> float:
    """Return the spectral radius of an operator on a graph.

    Parameters
    ----------
    operator : GraphKoopmanOperator
        Operator with the same matrices for all nodes.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(E,)``.
    eigenvalues : Tensor or None, optional
        Result of :func:`graph_eigenvalues` for this graph, if it is known already.

    Returns
    -------
    float
        Largest factor per step by which a mode grows. For large undirected graphs it
        can be slightly too large. It is an estimate for ``"dual_random_walk"``, and if
        more than 1024 nodes reach each other along one-way edges.
    """
    with torch.no_grad():
        if operator.filter_degree == 0:
            return float(torch.linalg.eigvals(operator.K_self.cpu()).abs().max())
        if operator.adjacency == "dual_random_walk":
            return _two_way_radius(operator, edge_index, num_nodes, edge_weight)
        if eigenvalues is None:
            eigenvalues = graph_eigenvalues(
                operator.adjacency, edge_index, num_nodes, edge_weight
            )
        own, *hops = operator._kronecker_hop_matrices()
        if eigenvalues is None:
            weight = (
                None if edge_weight is None else edge_weight.detach().cpu().double()
            )
            walk = _graph_entries(
                operator.adjacency, edge_index.cpu(), num_nodes, weight
            )
            return _coupled_radius(own, [walk], [hops], num_nodes, exact=False)
        return pencil_radius((own, *hops), eigenvalues)


def _two_way_radius(
    operator: GraphKoopmanOperator,
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Tensor | None,
) -> float:
    """Return the spectral radius with separate coupling along and against the edges.

    Parameters
    ----------
    operator : GraphKoopmanOperator
        Operator with ``adjacency="dual_random_walk"``.
    edge_index : Tensor
        Edges.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None
        Edge weights.

    Returns
    -------
    float
        The radius, estimated for large networks.
    """
    forward = (operator.K_nbr, *operator._extra_hop_matrices())
    backward = (operator.K_bwd, *operator._extra_bwd_hop_matrices())
    sizes = [sum(float(k.norm()) for k in part) for part in (forward, backward)]
    for along, against, part, edges in (
        (sizes[0], sizes[1], forward, edge_index),
        (sizes[1], sizes[0], backward, edge_index.flip(0)),
    ):
        # Influence in one direction only is the simpler case.
        if against <= _NEGLIGIBLE * along:
            values = graph_eigenvalues("random_walk", edges, num_nodes, edge_weight)
            if values is not None:
                return pencil_radius((operator.K_self, *part), values)
    edges = edge_index.cpu()
    weight = None if edge_weight is None else edge_weight.detach().cpu().double()
    shares = [
        random_walk_normalized_adjacency_edge_weights(
            edges,
            num_nodes=num_nodes,
            edge_weight=weight,
            dtype=torch.float64,
            direction=direction,
        )
        for direction in ("forward", "backward")
    ]
    walks = [
        (reader, read, share)
        for share, (reader, read) in zip(shares, (edges, edges.flip(0)), strict=True)
    ]
    exact = num_nodes * operator.latent_dim <= _MAX_EXACT_STATES
    return _coupled_radius(
        operator.K_self, walks, [forward, backward], num_nodes, exact=exact
    )


def _coupled_radius(
    own: Tensor,
    walks: list[_Walk],
    parts: Sequence[Sequence[Tensor]],
    num_nodes: int,
    *,
    exact: bool,
) -> float:
    """Return the spectral radius of ``I ⊗ K_0 + Σ_w Σ_k A_w^k ⊗ K_wk``.

    Parameters
    ----------
    own : Tensor
        Matrix ``K_0`` with shape ``(d, d)``.
    walks : list of tuple
        Rows, columns, and values of each graph matrix ``A_w``.
    parts : sequence
        Matrices ``K_wk`` for each graph matrix, first hop first.
    num_nodes : int
        Number of nodes.
    exact : bool
        Whether to compute all eigenvalues, or to estimate the largest one from the
        growth of a random state.

    Returns
    -------
    float
        The radius.
    """
    own = own.detach().cpu().double()
    parts = [[k.detach().cpu().double() for k in part] for part in parts]
    sizes = [sum(float(k.norm()) for k in part) for part in parts]
    walks = _balance(walks, sizes, num_nodes)
    if exact:
        identity = torch.eye(num_nodes, dtype=torch.float64)
        network = torch.kron(identity, own)
        for walk, matrices in zip(walks, parts, strict=True):
            power = identity
            for matrix in matrices:
                power = _read_neighbors(walk, power)
                network = network + torch.kron(power, matrix)
        return float(torch.linalg.eigvals(network).abs().max())

    def step(state: Tensor) -> Tensor:
        """Advance a state in the new units.

        Parameters
        ----------
        state : Tensor
            States with shape ``(N, d)``.

        Returns
        -------
        Tensor
            Next states.
        """
        result = state @ own.T
        for walk, matrices in zip(walks, parts, strict=True):
            current = state
            for matrix in matrices:
                current = _read_neighbors(walk, current)
                result = result + current @ matrix.T
        return result

    generator = torch.Generator().manual_seed(0)
    state = torch.randn(num_nodes, len(own), dtype=torch.float64, generator=generator)
    return _growth_rate(step, state / state.norm())


def _balance(walks: list[_Walk], sizes: Sequence[float], num_nodes: int) -> list[_Walk]:
    """Choose units of the nodes in which influence is about equal in both directions.

    Other units leave the eigenvalues as they are. Without the change, rounding errors
    decide about the eigenvalues of long chains that pass influence mostly one way.

    Parameters
    ----------
    walks : list of tuple
        Rows, columns, and values of matrices with shape ``(N, N)``.
    sizes : sequence of float
        How much each matrix counts.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    list of tuple
        The matrices in the new units.
    """
    links = torch.cat([torch.stack(walk[:2]) for walk in walks], dim=1)
    strengths = torch.cat(
        [walk[2].abs() * size for walk, size in zip(walks, sizes, strict=True)]
    )
    units = _balancing_units(links, strengths, num_nodes)
    change = units[links[1]] - units[links[0]]
    # A link without a counterpart can grow in the new units. Go only as far as the
    # whole matrix gets smaller.
    shares = (1.0, 0.75, 0.5, 0.25, 0.0)
    norms = [float((strengths * (s * change).exp()).square().sum()) for s in shares]
    norms = [norm if math.isfinite(norm) else math.inf for norm in norms]
    share = shares[norms.index(min(norms))]
    return [
        (reader, read, values * (share * (units[read] - units[reader])).exp())
        for reader, read, values in walks
    ]


def _read_neighbors(walk: _Walk, state: Tensor) -> Tensor:
    """Multiply a sparse matrix by a state.

    Parameters
    ----------
    walk : tuple of Tensor
        Rows, columns, and values of the matrix.
    state : Tensor
        One row per node.

    Returns
    -------
    Tensor
        The product.
    """
    reader, read, entries = walk
    return torch.zeros_like(state).index_add_(0, reader, entries[:, None] * state[read])


def _balancing_units(links: Tensor, strengths: Tensor, num_nodes: int) -> Tensor:
    """Return logarithms of node units in which influence is equal in both directions.

    Along a chain that passes influence mostly one way, the units grow from node to
    node. On a graph without cycles they follow from node to node. Otherwise they are
    fitted by least squares, starting from a spanning tree.

    Parameters
    ----------
    links : Tensor
        Pairs of a node and another that it reads, with shape ``(2, E)``.
    strengths : Tensor
        Strength of each influence.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    Tensor
        Logarithms with shape ``(N,)``.
    """
    used = (strengths > 0) & (links[0] != links[1])
    links, strengths = links[:, used], strengths[used]
    label, inverse = torch.unique(links[0] * num_nodes + links[1], return_inverse=True)
    total = torch.zeros(len(label), dtype=torch.float64)
    total.index_add_(0, inverse, strengths)
    reader = torch.div(label, num_nodes, rounding_mode="floor")
    read = label % num_nodes
    if not len(label):
        return torch.zeros(num_nodes, dtype=torch.float64)
    mirrored = read * num_nodes + reader
    partner = torch.searchsorted(label, mirrored).clamp_max(len(label) - 1)
    mutual = label[partner] == mirrored
    # The unit of the reader minus that of the node it reads.
    difference = 0.5 * torch.log(total[mutual] / total[partner[mutual]])
    reader, read = reader[mutual], read[mutual]

    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for start, end, gap in zip(
        reader.tolist(), read.tolist(), difference.tolist(), strict=True
    ):
        neighbors[start].append((end, gap))
    units = [math.nan] * num_nodes
    for root in range(num_nodes):
        if not math.isnan(units[root]):
            continue
        units[root] = 0.0
        pending = [root]
        while pending:
            node = pending.pop()
            for other, gap in neighbors[node]:
                if math.isnan(units[other]):
                    units[other] = units[node] - gap
                    pending.append(other)
    result = torch.tensor(units, dtype=torch.float64)

    # Conjugate gradients for the least-squares fit to all differences.
    def divergence(flow: Tensor) -> Tensor:
        """Sum a quantity on the links at the reading node.

        Parameters
        ----------
        flow : Tensor
            One value per link.

        Returns
        -------
        Tensor
            One value per node.
        """
        return torch.zeros(num_nodes, dtype=torch.float64).index_add_(0, reader, flow)

    residual = divergence(difference - (result[reader] - result[read]))
    direction, power = residual, float(residual.square().sum())
    limit = 1e-16 * max(1.0, float(difference.square().sum()))
    for _ in range(_BALANCING_STEPS):
        if power <= limit:
            break
        image = divergence(direction[reader] - direction[read])
        length = power / float(direction @ image)
        result = result + length * direction
        residual = residual - length * image
        previous, power = power, float(residual.square().sum())
        direction = residual + power / previous * direction
    return result


def pencil_radius(hop_matrices: tuple[Tensor, ...], eigenvalues: Tensor) -> float:
    """Return the largest spectral radius of ``Σ_k μ^k K_k`` over graph eigenvalues.

    Parameters
    ----------
    hop_matrices : tuple of Tensor
        Matrices ``K_0`` to ``K_P`` with shape ``(d, d)``.
    eigenvalues : Tensor
        Values of ``μ``.

    Returns
    -------
    float
        The radius, ``inf`` if a matrix is not finite.
    """
    width = hop_matrices[0].shape[0]
    points = _thin(eigenvalues, max(65, int(1024 * min(1.0, (16 / width) ** 2))))
    stacked = torch.zeros(len(points), width, width, dtype=points.dtype)
    for matrix in reversed(hop_matrices):
        # Horner's rule.
        stacked = stacked * points[:, None, None] + matrix.detach().cpu().to(points)
    if not bool(torch.isfinite(stacked).all()):
        return math.inf
    return float(torch.linalg.eigvals(stacked).abs().max())


def _thin(values: Tensor, limit: int) -> Tensor:
    """Keep the extreme eigenvalues and an even selection of the others.

    Parameters
    ----------
    values : Tensor
        Eigenvalues.
    limit : int
        Largest number to keep.

    Returns
    -------
    Tensor
        At most about ``limit`` values.
    """
    if len(values) <= limit:
        return values
    key = values.abs() if values.is_complex() else values
    ordered = values[key.argsort()]
    ends = limit // 4
    middle = torch.linspace(ends, len(values) - ends - 1, limit - 2 * ends).long()
    return torch.cat([ordered[:ends], ordered[middle], ordered[-ends:]])


def _extreme_eigenvalues(
    edge_index: Tensor, num_nodes: int, weight: Tensor | None, laplacian: bool
) -> tuple[float, float]:
    """Return the ends of the spectrum of an undirected graph.

    Parameters
    ----------
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes.
    weight : Tensor or None
        Edge weights.
    laplacian : bool
        Whether the matrix is the Laplacian or the normalized adjacency.

    Returns
    -------
    tuple of float
        Smallest and largest eigenvalue, each at most slightly too far out.
    """
    if laplacian:
        degrees = node_degrees(
            edge_index, num_nodes=num_nodes, edge_weight=weight, dtype=torch.float64
        )
        # No eigenvalue exceeds the largest sum of the degrees of two linked nodes.
        bound = float((degrees[edge_index[0]] + degrees[edge_index[1]]).max())

        def difference(vector: Tensor) -> Tensor:
            """Apply the Laplacian.

            Parameters
            ----------
            vector : Tensor
                One value per node.

            Returns
            -------
            Tensor
                One value per node.
            """
            return graph_laplacian_matvec(
                edge_index, vector[:, None], edge_weight=weight, num_nodes=num_nodes
            )[:, 0]

        return 0.0, min(_largest_eigenvalue(difference, num_nodes), bound)

    def complement(vector: Tensor) -> Tensor:
        """Apply the identity minus the normalized adjacency.

        Parameters
        ----------
        vector : Tensor
            One value per node.

        Returns
        -------
        Tensor
            One value per node.
        """
        averaged = symmetric_normalized_adjacency_matvec(
            edge_index, vector[:, None], edge_weight=weight, num_nodes=num_nodes
        )
        return vector - averaged[:, 0]

    return 1.0 - min(_largest_eigenvalue(complement, num_nodes), 2.0), 1.0


def _largest_eigenvalue(apply: Callable[[Tensor], Tensor], size: int) -> float:
    """Return an upper estimate of the largest eigenvalue of a symmetric matrix.

    Uses the Lanczos method and adds the residual of the result.

    Parameters
    ----------
    apply : callable
        Function that multiplies a vector by the matrix.
    size : int
        Number of rows.

    Returns
    -------
    float
        The estimate.
    """
    generator = torch.Generator().manual_seed(0)
    vector = torch.randn(size, dtype=torch.float64, generator=generator)
    steps = min(size, _LANCZOS_STEPS)
    basis = torch.zeros(size, steps, dtype=torch.float64)
    projected = torch.zeros(steps, steps, dtype=torch.float64)
    norm = vector.norm()
    for step in range(steps):
        basis[:, step] = vector / norm
        vector = apply(basis[:, step])
        known = basis[:, : step + 1]
        for _ in range(2):  # The second pass is for accuracy.
            coefficients = known.T @ vector
            vector = vector - known @ coefficients
            projected[: step + 1, step] += coefficients
        norm = vector.norm()
        if step + 1 < steps:
            projected[step + 1, step] = norm
        if float(norm) <= 1e-12:
            projected = projected[: step + 1, : step + 1]
            break
    values, vectors = torch.linalg.eigh(0.5 * (projected + projected.T))
    return float(values[-1] + norm * vectors[-1, -1].abs())


def linear_step_radius(
    step: Any, edge_index: Tensor, num_nodes: int, edge_weight: Tensor | None = None
) -> float:
    """Return the spectral radius of a step without a special structure.

    Parameters
    ----------
    step : callable
        Linear step with the attributes ``latent_dim``, ``control_dim``, and ``K_self``
        and the method ``effective_matrix`` of a graph operator.
    edge_index : Tensor
        Edges.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None, optional
        Edge weights.

    Returns
    -------
    float
        The radius, for more than 1500 states an estimate from many steps.
    """
    size = num_nodes * step.latent_dim
    with torch.no_grad():
        if size <= _MAX_DENSE_STATES:
            matrix = step.effective_matrix(
                edge_index, num_nodes, edge_weight=_as(edge_weight, step.K_self)
            )
            return float(torch.linalg.eigvals(matrix).abs().max())
        generator = torch.Generator().manual_seed(0)
        state = torch.randn(num_nodes, step.latent_dim, generator=generator)
        state = state.to(step.K_self)
        return _growth_rate(
            lambda current: _linear_step(step, current, edge_index, edge_weight),
            state / state.norm(),
        )


def _growth_rate(step: Callable[[Tensor], Tensor], state: Tensor) -> float:
    """Return the mean growth per step after many steps.

    Parameters
    ----------
    step : callable
        Linear map of a state to the next one.
    state : Tensor
        First state, with norm 1.

    Returns
    -------
    float
        The factor per step, ``inf`` if the state overflows.
    """
    logarithm, half = 0.0, _REPEATED_STEPS // 2
    for count in range(_REPEATED_STEPS):
        state = step(state)
        norm = float(state.norm())
        if norm == 0.0:
            return 0.0
        if not math.isfinite(norm):
            return math.inf
        state = state / norm
        if count >= half:
            logarithm += math.log(norm)
    return math.exp(logarithm / (_REPEATED_STEPS - half))


def _as(weight: Tensor | None, like: Tensor) -> Tensor | None:
    """Convert edge weights to the type of a tensor.

    Parameters
    ----------
    weight : Tensor or None
        Edge weights.
    like : Tensor
        Tensor with the wanted type and device.

    Returns
    -------
    Tensor or None
        The weights.
    """
    return None if weight is None else weight.detach().to(like)


def _linear_step(
    operator: GraphKoopmanOperator,
    state: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
) -> Tensor:
    """Advance a state by one step without control inputs.

    Parameters
    ----------
    operator : GraphKoopmanOperator
        The operator.
    state : Tensor
        States with shape ``(N, d)``.
    edge_index : Tensor
        Edges.
    edge_weight : Tensor or None
        Edge weights.

    Returns
    -------
    Tensor
        Next states.
    """
    control = None
    if operator.control_dim:
        control = state.new_zeros(state.shape[0], operator.control_dim)
    return operator(state, edge_index, _as(edge_weight, state), control=control)


def amplification(
    operator: GraphKoopmanOperator,
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Tensor | None,
    *,
    steps: int,
    scale: Tensor,
) -> tuple[float, int]:
    """Return the largest growth of any disturbance within a number of steps.

    A chain of one-way edges can pass a disturbance on and enlarge it at every node,
    although every mode decays. The spectral radius does not show that.

    Parameters
    ----------
    operator : GraphKoopmanOperator
        The operator.
    edge_index : Tensor
        Edges.
    num_nodes : int
        Number of nodes.
    edge_weight : Tensor or None
        Edge weights.
    steps : int
        Largest number of steps.
    scale : Tensor
        Typical variation of each latent coordinate, with shape ``(d,)``. Disturbances
        are measured in these units. Coordinates that never vary cannot be disturbed.

    Returns
    -------
    tuple
        Largest ratio of the size of a disturbance to its size at the start, and the
        step at which it occurs. Both are approximate: a selection of steps is tried,
        each with a power iteration.
    """
    scale = scale.to(operator.K_self)
    generator = torch.Generator().manual_seed(0)
    start = torch.randn(num_nodes, operator.latent_dim, generator=generator)
    start = start.to(scale) * (scale > 0)
    if float(start.norm()) == 0.0:
        return 0.0, 0
    known: dict[int, float] = {}

    def growth(count: int) -> float:
        """Return the largest growth after exactly this many steps.

        Parameters
        ----------
        count : int
            Number of steps.

        Returns
        -------
        float
            The ratio.
        """
        if count not in known:
            known[count] = _growth_after(
                operator, edge_index, edge_weight, start, scale, count
            )
        return known[count]

    # A geometric grid, then two refinements around the largest value.
    grid = sorted({min(steps, math.ceil(1.6**power)) for power in range(64)})
    for _ in range(3):
        best = max(grid, key=growth)
        place = grid.index(best)
        around = grid[max(0, place - 1) : place + 2]
        middle = {(low + high) // 2 for low, high in pairwise(around)}
        grid = sorted({*grid, *middle})
    best = max(grid, key=growth)
    return growth(best), best


def _growth_after(
    operator: GraphKoopmanOperator,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    state: Tensor,
    scale: Tensor,
    steps: int,
) -> float:
    """Return the largest growth of a disturbance after a fixed number of steps.

    Parameters
    ----------
    operator : GraphKoopmanOperator
        The operator.
    edge_index : Tensor
        Edges.
    edge_weight : Tensor or None
        Edge weights.
    state : Tensor
        First guess of the disturbance, with shape ``(N, d)``.
    scale : Tensor
        Units of the coordinates.
    steps : int
        Number of steps.

    Returns
    -------
    float
        The norm of the map over these steps, at most slightly too small.
    """
    inverse = torch.where(scale > 0, 1 / scale, torch.zeros_like(scale))
    ratio = 0.0
    for _ in range(_AMPLIFICATION_SWEEPS):
        start = (state / state.norm()).requires_grad_(True)
        with torch.enable_grad():
            current = start * scale
            for _ in range(steps):
                current = _linear_step(operator, current, edge_index, edge_weight)
            size = (current * inverse).norm()
        previous, ratio = ratio, float(size.detach())
        if ratio == 0.0 or not math.isfinite(ratio):
            break
        # The gradient of |M x| is Mᵀ M x / |M x|, one step of the power iteration.
        state = torch.autograd.grad(size, start)[0]
        if float(state.norm()) == 0.0 or abs(ratio - previous) <= 1e-3 * ratio:
            break
    return ratio
