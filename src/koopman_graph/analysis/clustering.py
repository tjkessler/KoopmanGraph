"""Group nodes that move together, using the leading Koopman modes.

Each node is described by its value in the slowest-decaying modes, and k-means groups
nodes with similar values. The groups describe the operator you supply, so check its
forecasts before you interpret them.

A networked eigenvector has ``N·d`` entries and is reshaped to ``(N, d)``. The node
coordinate is the leading left singular vector of that array. For a mode of the form
:math:`u\\otimes w` this recovers the graph mode :math:`u` for every latent direction
:math:`w`, whereas an average over the latent block would vanish when the entries of
:math:`w` sum to zero. Complex modes are rotated to a common phase, and a conjugate pair
contributes its real and imaginary parts. The sign of each column is chosen so that its
largest entry is positive.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.analysis.similarity import SpectrumSource, resolve_spectrum
from koopman_graph.analysis.spectrum import decode_mode_shapes
from koopman_graph.spectrum_types import KoopmanSpectrum

_KMEANS_RESTARTS = 10
_CONJUGATE_ATOL = 1e-4


@dataclass(frozen=True)
class ClusteringResult:
    """Node clusters found from the leading Koopman modes.

    Attributes
    ----------
    labels : Tensor
        Cluster of each node, integers with shape ``(num_nodes,)``.
    embedding : Tensor
        Node coordinates used for k-means, shape ``(num_nodes, n_modes)``.
    eigen_indices : tuple of int
        Indices of the modes used, slowest-decaying first.
    inertia : float
        Within-cluster sum of squared distances of the best of several k-means runs.
    """

    labels: Tensor
    embedding: Tensor
    eigen_indices: tuple[int, ...]
    inertia: float


def _canonicalize_columns(matrix: Tensor) -> Tensor:
    """Flip each column so its largest-magnitude entry has positive real part.

    Parameters
    ----------
    matrix : Tensor
        Real or complex array with shape ``(N, n_modes)``.

    Returns
    -------
    Tensor
        Real array with the same shape.

    Raises
    ------
    ValueError
        If ``matrix`` is not two-dimensional.
    """
    if matrix.ndim != 2:
        msg = f"matrix must be 2D, got shape {tuple(matrix.shape)}"
        raise ValueError(msg)
    out = matrix.clone()
    for col in range(out.shape[1]):
        column = out[:, col]
        if column.numel() == 0:
            continue
        idx = int(torch.argmax(column.abs()).item())
        pivot = column[idx]
        real = pivot.real if torch.is_complex(pivot) else pivot
        if real < 0:
            out[:, col] = -column
    return out.real if torch.is_complex(out) else out


def _normalize_modes_matrix(modes: Tensor, n_modes: int) -> Tensor:
    """Accept ``(N, n_modes)`` or ``(n_modes, N)`` and return ``(N, n_modes)``.

    Parameters
    ----------
    modes : Tensor
        Mode matrix in either orientation. A square matrix is read as ``(N, n_modes)``.
    n_modes : int
        Number of modes.

    Returns
    -------
    Tensor
        Single-precision embedding with shape ``(N, n_modes)`` and fixed signs.

    Raises
    ------
    ValueError
        If ``modes`` is not two-dimensional or no axis has length ``n_modes``.
    """
    if modes.ndim != 2:
        msg = f"modes must be 2D, got shape {tuple(modes.shape)}"
        raise ValueError(msg)
    if modes.shape[1] == n_modes:
        embedding = modes
    elif modes.shape[0] == n_modes:
        embedding = modes.T
    else:
        msg = (
            f"modes must have one axis equal to n_modes={n_modes}, "
            f"got shape {tuple(modes.shape)}"
        )
        raise ValueError(msg)
    return _canonicalize_columns(embedding.to(dtype=torch.float64)).to(
        dtype=torch.float32
    )


def _embedding_from_effective_eigenvectors(
    eigenvectors: Tensor,
    *,
    num_nodes: int,
    n_modes: int,
) -> Tensor:
    """Build ``(N, n_modes)`` node coordinates from ``N·d`` eigenvectors.

    Parameters
    ----------
    eigenvectors : Tensor
        Eigenvectors of the assembled operator in columns, shape ``(N * d, M)``.
    num_nodes : int
        Number of nodes ``N``.
    n_modes : int
        Number of leading columns to use.

    Returns
    -------
    Tensor
        Real embedding with shape ``(N, n_modes)``.

    Raises
    ------
    ValueError
        If the eigenvector length is not a multiple of ``num_nodes`` or ``n_modes``
        exceeds the number of eigenvectors.
    """
    state_dim = eigenvectors.shape[0]
    if state_dim % num_nodes != 0:
        msg = (
            f"eigenvector length {state_dim} is not divisible by num_nodes={num_nodes}"
        )
        raise ValueError(msg)
    if n_modes > eigenvectors.shape[1]:
        msg = f"n_modes={n_modes} exceeds spectrum size {eigenvectors.shape[1]}"
        raise ValueError(msg)
    blocks = eigenvectors[:, :n_modes].T.reshape(n_modes, num_nodes, -1)
    return _embedding_from_node_blocks(blocks)


def _embedding_from_node_blocks(blocks: Tensor) -> Tensor:
    """Reduce ``(n_modes, N, C)`` mode arrays to one real column per mode.

    Each mode is replaced by the node factor of its best rank-one
    approximation, rotated so that the energy of the real part is maximal.
    When a mode is the complex conjugate of the previous one, its column
    holds the imaginary part of that node factor instead of repeating the
    real part.

    Parameters
    ----------
    blocks : Tensor
        Real or complex mode arrays with shape ``(n_modes, N, C)``.

    Returns
    -------
    Tensor
        Real node coordinates with shape ``(N, n_modes)`` and fixed signs.
    """
    left, singular_values, _ = _linalg.svd(blocks.detach())
    profiles = left[..., 0] * singular_values[..., :1]
    if not profiles.is_complex():
        return _canonicalize_columns(profiles.T.contiguous())
    half_phase = 0.5 * torch.angle(profiles.square().sum(dim=-1, keepdim=True))
    profiles = profiles * torch.polar(torch.ones_like(half_phase), -half_phase)

    columns: list[Tensor] = []
    for index, profile in enumerate(profiles):
        column = profile.real
        if index > 0 and _is_conjugate_pair(profiles[index - 1], profile):
            column = profiles[index - 1].imag
        columns.append(column)
    return _canonicalize_columns(torch.stack(columns, dim=-1))


def _is_conjugate_pair(first: Tensor, second: Tensor) -> bool:
    """Return whether two phase-aligned node profiles are complex conjugates.

    Parameters
    ----------
    first, second : Tensor
        Complex node profiles with shape ``(N,)``.

    Returns
    -------
    bool
        ``True`` when ``second`` equals ``conj(first)`` up to a phase and
        ``first`` is not real.
    """
    scale = float(first.norm() * second.norm())
    if scale == 0.0:
        return False
    overlap = float((first * second).sum().abs()) / scale
    imaginary = float(first.imag.norm() / first.norm())
    return overlap > 1.0 - _CONJUGATE_ATOL and imaginary > _CONJUGATE_ATOL


def _embedding_from_mode_shapes(mode_shapes: Tensor, n_modes: int) -> Tensor:
    """Reduce ``(n_modes, N, C)`` complex mode shapes to ``(N, n_modes)``.

    Parameters
    ----------
    mode_shapes : Tensor
        Decoded mode shapes with shape ``(M, N, C)`` and ``M >= n_modes``.
    n_modes : int
        Number of leading modes to use.

    Returns
    -------
    Tensor
        Real embedding with shape ``(N, n_modes)``.

    Raises
    ------
    ValueError
        If ``mode_shapes`` is not three-dimensional or has fewer than ``n_modes`` modes.
    """
    if mode_shapes.ndim != 3:
        msg = (
            "mode_shapes must have shape (n_modes, num_nodes, channels), "
            f"got {tuple(mode_shapes.shape)}"
        )
        raise ValueError(msg)
    if mode_shapes.shape[0] < n_modes:
        msg = (
            f"mode_shapes provides {mode_shapes.shape[0]} modes, need n_modes={n_modes}"
        )
        raise ValueError(msg)
    return _embedding_from_node_blocks(mode_shapes[:n_modes])


def _relabel_by_embedding_mean(labels: Tensor, embedding: Tensor) -> Tensor:
    """Renumber clusters by ascending mean of the first embedding column.

    Parameters
    ----------
    labels : Tensor
        Cluster of each node with shape ``(N,)``.
    embedding : Tensor
        Node coordinates with shape ``(N, n_modes)``.

    Returns
    -------
    Tensor
        Renumbered labels with shape ``(N,)``.
    """
    n_clusters = int(labels.max().item()) + 1
    means = []
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        if not torch.any(mask):
            means.append((float("inf"), cluster_id))
            continue
        means.append((float(embedding[mask, 0].mean().item()), cluster_id))
    means.sort(key=lambda item: item[0])
    mapping = {old: new for new, (_, old) in enumerate(means)}
    remapped = torch.empty_like(labels)
    for old, new in mapping.items():
        remapped[labels == old] = new
    return remapped


def _kmeans(
    embedding: Tensor,
    n_clusters: int,
    *,
    seed: int,
    max_iter: int,
    n_init: int = _KMEANS_RESTARTS,
) -> tuple[Tensor, float]:
    """Run k-means several times and keep the best result.

    Parameters
    ----------
    embedding : Tensor
        Node coordinates with shape ``(N, n_modes)``.
    n_clusters : int
        Number of clusters.
    seed : int
        Random seed shared by every restart.
    max_iter : int
        Maximum Lloyd iterations per restart.
    n_init : int, optional
        Number of restarts. The run with the lowest inertia is returned.

    Returns
    -------
    tuple[Tensor, float]
        Labels with shape ``(N,)`` and the within-cluster sum of squares.

    Raises
    ------
    ValueError
        If the embedding is not 2-D or a count is out of range.
    """
    if embedding.ndim != 2:
        msg = f"embedding must be 2D, got shape {tuple(embedding.shape)}"
        raise ValueError(msg)
    num_nodes = embedding.shape[0]
    if n_clusters < 1:
        msg = f"n_clusters must be >= 1, got {n_clusters}"
        raise ValueError(msg)
    if n_clusters > num_nodes:
        msg = f"n_clusters ({n_clusters}) cannot exceed num_nodes ({num_nodes})"
        raise ValueError(msg)
    if max_iter < 1:
        msg = f"max_iter must be >= 1, got {max_iter}"
        raise ValueError(msg)

    generator = torch.Generator(device=embedding.device)
    generator.manual_seed(seed)
    best_labels: Tensor | None = None
    best_inertia = float("inf")
    for _ in range(n_init):
        centers = _kmeans_plus_plus(embedding, n_clusters, generator)
        labels, inertia = _lloyd(embedding, centers, generator, max_iter=max_iter)
        if best_labels is None or inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    assert best_labels is not None
    return _relabel_by_embedding_mean(best_labels, embedding), best_inertia


def _kmeans_plus_plus(
    embedding: Tensor,
    n_clusters: int,
    generator: torch.Generator,
) -> Tensor:
    """Draw k-means++ initial centers, favoring points far from earlier ones.

    Parameters
    ----------
    embedding : Tensor
        Node coordinates with shape ``(N, n_modes)``.
    n_clusters : int
        Number of centers.
    generator : torch.Generator
        Random source.

    Returns
    -------
    Tensor
        Centers with shape ``(n_clusters, n_modes)``.
    """
    num_nodes = embedding.shape[0]
    chosen = [
        int(
            torch.randint(
                0, num_nodes, (1,), generator=generator, device=embedding.device
            ).item()
        )
    ]
    distances = (embedding - embedding[chosen[0]]).square().sum(dim=1)
    while len(chosen) < n_clusters:
        # Duplicated rows can leave every distance at zero.
        weights = (
            distances if float(distances.sum()) > 0.0 else torch.ones_like(distances)
        )
        index = int(torch.multinomial(weights, 1, generator=generator).item())
        chosen.append(index)
        distances = torch.minimum(
            distances, (embedding - embedding[index]).square().sum(dim=1)
        )
    return embedding[chosen].clone()


def _lloyd(
    embedding: Tensor,
    centers: Tensor,
    generator: torch.Generator,
    *,
    max_iter: int,
) -> tuple[Tensor, float]:
    """Run Lloyd iterations from given centers.

    Parameters
    ----------
    embedding : Tensor
        Node coordinates with shape ``(N, n_modes)``.
    centers : Tensor
        Initial centers with shape ``(n_clusters, n_modes)``; updated in place.
    generator : torch.Generator
        Random source for re-seeding empty clusters.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    tuple[Tensor, float]
        Labels with shape ``(N,)`` and the within-cluster sum of squares.
    """
    num_nodes, n_clusters = embedding.shape[0], centers.shape[0]
    labels = torch.full((num_nodes,), -1, dtype=torch.long, device=embedding.device)
    for _ in range(max_iter):
        new_labels = torch.argmin(torch.cdist(embedding, centers), dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for cluster_id in range(n_clusters):
            mask = labels == cluster_id
            if torch.any(mask):
                centers[cluster_id] = embedding[mask].mean(dim=0)
            else:
                # Re-seed empty cluster from a random point.
                idx = int(
                    torch.randint(
                        0,
                        num_nodes,
                        (1,),
                        generator=generator,
                        device=embedding.device,
                    ).item()
                )
                centers[cluster_id] = embedding[idx]
    return labels, float(torch.sum((embedding - centers[labels]) ** 2).item())


def _is_graph_koopman_model(source: object) -> bool:
    """Return whether ``source`` is a model whose operator couples nodes.

    Parameters
    ----------
    source : object
        Spectrum provider to inspect.

    Returns
    -------
    bool
        ``True`` for graph and continuous graph operators.
    """
    return bool(
        getattr(source, "uses_graph_koopman", False)
        or getattr(source, "uses_continuous_graph_koopman", False)
    )


def _is_graph_koopman_model_type(source: object) -> bool:
    """Return whether ``source`` has an encoder method and a decoder.

    Parameters
    ----------
    source : object
        Spectrum provider to inspect.

    Returns
    -------
    bool
        ``True`` when both exist.
    """
    return hasattr(source, "encode") and hasattr(source, "decoder")


def koopman_spectral_clustering(
    source: SpectrumSource,
    n_clusters: int,
    *,
    n_modes: int | None = None,
    modes: Tensor | None = None,
    x_or_data: Tensor | Data | None = None,
    delta_t: float | None = None,
    edge_index: Tensor | None = None,
    num_nodes: int | None = None,
    edge_weight: Tensor | None = None,
    seed: int = 0,
    max_iter: int = 100,
) -> ClusteringResult:
    """Cluster nodes by their values in the leading Koopman modes.

    Call patterns::

        koopman_spectral_clustering(
            graph_model, 2, edge_index=edges, num_nodes=n
        )
        koopman_spectral_clustering(
            pernode_model, 2, x_or_data=snapshot, n_modes=2
        )
        koopman_spectral_clustering(spectrum, 2, modes=node_modes)

    The clusters describe the operator you supply. If its forecasts are poor, the
    clusters are not meaningful either.

    Parameters
    ----------
    source : KoopmanSpectrum or SpectrumProvider
        Precomputed spectrum, or an object with a ``spectrum`` method such as
        :class:`~koopman_graph.model.GraphKoopmanModel`.
    n_clusters : int
        Number of k-means clusters (``≥ 1``).
    n_modes : int or None, optional
        Number of leading (slowest-decaying) modes in the embedding.
        Defaults to ``n_clusters``.
    modes : Tensor or None, optional
        Node coordinates with shape ``(N, n_modes)`` or ``(n_modes, N)``. Required when
        ``source`` is a :class:`~koopman_graph.spectrum_types.KoopmanSpectrum` or a
        baseline, because their eigenvectors do not say which entry belongs to which
        node.
    x_or_data : Tensor, Data, or None, optional
        Snapshot whose encoding and decoding map modes to nodes. Required for models
        with a per-node operator.
    delta_t, edge_index, num_nodes, edge_weight
        Passed to :func:`~koopman_graph.analysis.resolve_spectrum` when the source
        accepts them. ``num_nodes`` is required for operators that couple nodes.
    seed : int, optional
        Random seed for k-means. Default is ``0``.
    max_iter : int, optional
        Maximum k-means iterations per restart. Default is ``100``.

    Returns
    -------
    ClusteringResult
        Labels, node coordinates, mode indices, and inertia.

    Raises
    ------
    ValueError
        If ``modes``, ``num_nodes``, or ``x_or_data`` is needed and missing, or a count
        is out of range, or ``source`` is a hypergraph model and ``modes`` is missing.
    TypeError
        If ``modes`` is given and ``source`` has no ``spectrum`` method.
    """
    if n_clusters < 1:
        msg = f"n_clusters must be >= 1, got {n_clusters}"
        raise ValueError(msg)
    resolved_n_modes = n_clusters if n_modes is None else n_modes
    if resolved_n_modes < 1:
        msg = f"n_modes must be >= 1, got {resolved_n_modes}"
        raise ValueError(msg)

    eigen_indices = tuple(range(resolved_n_modes))

    if modes is not None:
        embedding = _normalize_modes_matrix(modes, resolved_n_modes)
        # Resolve the spectrum anyway, to check that it has this many modes.
        if isinstance(source, KoopmanSpectrum):
            if resolved_n_modes > source.eigenvalues.numel():
                msg = (
                    f"n_modes={resolved_n_modes} exceeds spectrum size "
                    f"{source.eigenvalues.numel()}"
                )
                raise ValueError(msg)
        else:
            spectrum = resolve_spectrum(
                source,
                delta_t=delta_t,
                edge_index=edge_index,
                num_nodes=num_nodes,
                edge_weight=edge_weight,
            )
            if resolved_n_modes > spectrum.eigenvalues.numel():
                msg = (
                    f"n_modes={resolved_n_modes} exceeds spectrum size "
                    f"{spectrum.eigenvalues.numel()}"
                )
                raise ValueError(msg)
    elif isinstance(source, KoopmanSpectrum):
        msg = (
            "modes is required when source is a KoopmanSpectrum "
            "(pass a (num_nodes, n_modes) mode matrix)"
        )
        raise ValueError(msg)
    elif getattr(source, "uses_hypergraph_koopman", False):
        msg = (
            "hypergraph models are not supported directly; compute model.spectrum(...) "
            "and pass its node coordinates as modes"
        )
        raise ValueError(msg)
    elif getattr(source, "node_kinds", False) or getattr(source, "edge_kinds", False):
        if not isinstance(x_or_data, Data):
            msg = (
                "the model tells nodes or edges apart by their kind. Pass a snapshot "
                "with node_type and edge_type as x_or_data"
            )
            raise ValueError(msg)
        spectrum = source.spectrum(x_or_data)
        embedding = _embedding_from_effective_eigenvectors(
            spectrum.eigenvectors,
            num_nodes=int(x_or_data.num_nodes),
            n_modes=resolved_n_modes,
        )
    elif _is_graph_koopman_model(source):
        if num_nodes is None:
            msg = "num_nodes is required for networked Koopman spectral clustering"
            raise ValueError(msg)
        spectrum = resolve_spectrum(
            source,
            delta_t=delta_t,
            edge_index=edge_index,
            num_nodes=num_nodes,
            edge_weight=edge_weight,
        )
        embedding = _embedding_from_effective_eigenvectors(
            spectrum.eigenvectors,
            num_nodes=num_nodes,
            n_modes=resolved_n_modes,
        )
    elif _is_graph_koopman_model_type(source):
        if x_or_data is None:
            msg = (
                "x_or_data is required for per-node Koopman spectral "
                "clustering (decode_mode_shapes path)"
            )
            raise ValueError(msg)
        model = source  # type: GraphKoopmanModel
        mode_shapes = decode_mode_shapes(
            model,
            x_or_data,
            mode_indices=list(eigen_indices),
            edge_index=edge_index,
        )
        embedding = _embedding_from_mode_shapes(mode_shapes, resolved_n_modes)
    else:
        # A source that only offers spectrum() cannot map modes to nodes.
        msg = (
            "Unable to build a node embedding from this source; pass modes= "
            "explicitly, or supply a GraphKoopmanModel"
        )
        raise ValueError(msg)

    labels, inertia = _kmeans(
        embedding,
        n_clusters,
        seed=seed,
        max_iter=max_iter,
    )
    return ClusteringResult(
        labels=labels,
        embedding=embedding,
        eigen_indices=eigen_indices,
        inertia=inertia,
    )
