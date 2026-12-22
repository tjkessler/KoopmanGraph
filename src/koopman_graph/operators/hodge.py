r"""Graph Koopman operator that couples neighbors through the Laplacian."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch_geometric.utils import get_laplacian

from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.matrix_free import DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES
from koopman_graph.spectrum_types import KoopmanSpectrum, compute_spectrum


class HodgeKoopmanOperator(GraphKoopmanOperator):
    """Graph operator that couples neighbors through the graph Laplacian.

    The step is ``Z_next = Z K_self^T + (L_0 Z) K_nbr^T`` with ``L_0 = D - A``. The
    coupling acts on differences between neighbors, as in diffusion or consensus. Select
    it with ``koopman="hodge"``. The graph must be undirected, with both directions of
    each edge listed.

    Parameters
    ----------
    latent_dim : int
        Width of the latent state.
    **kwargs
        Other options of :class:`~koopman_graph.GraphKoopmanOperator`. ``adjacency`` has
        no effect.

    Notes
    -----
    The Laplacian is not normalized. Its spectrum grows with the node degree, so the
    stability of the network depends on the graph and :meth:`bound_metric` does not
    control it. Check :meth:`spectrum` on your graph.
    """

    def __init__(self, latent_dim: int, **kwargs: Any) -> None:
        """Check the options and create the matrices.

        Parameters
        ----------
        latent_dim : int
            Width of the latent state.
        **kwargs
            Other options of :class:`~koopman_graph.GraphKoopmanOperator`.

        Raises
        ------
        ValueError
            For ``parameterization="stable"`` or ``filter_degree != 1``.
        """
        if kwargs.get("parameterization") == "stable":
            msg = (
                "parameterization='stable' certifies filters with spectrum in "
                "[-1, 1]; the Laplacian of koopman='hodge' exceeds that. Use "
                "koopman='graph'"
            )
            raise ValueError(msg)
        if kwargs.get("filter_degree", 1) != 1:
            msg = "HodgeKoopmanOperator supports filter_degree=1 only"
            raise ValueError(msg)
        super().__init__(latent_dim, **kwargs)

    def _dense_neighbor_coupling(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None,
        dtype: torch.dtype,
    ) -> Tensor:
        """Assemble the coupling term ``L_0 ⊗ K_nbr``.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.
        dtype : torch.dtype
            Type of the result.

        Returns
        -------
        Tensor
            Matrix with shape ``(N·d, N·d)``.
        """
        index, weight = get_laplacian(
            edge_index, edge_weight=edge_weight, num_nodes=num_nodes, dtype=dtype
        )
        laplacian = torch.zeros(num_nodes, num_nodes, dtype=dtype, device=index.device)
        laplacian = laplacian.index_put(
            (index[1], index[0]), weight.to(dtype), accumulate=True
        )
        return self.dense_tied_neighbor(laplacian)

    def spectrum(
        self,
        edge_index: Tensor,
        num_nodes: int,
        *,
        edge_weight: Tensor | None = None,
        time_step: float = 1.0,
        num_modes: int = DEFAULT_DISTRIBUTED_SPECTRUM_NUM_MODES,
    ) -> KoopmanSpectrum:
        """Return the eigenvalues and modes of the operator on a graph.

        Parameters
        ----------
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        num_nodes : int
            Number of nodes ``N``.
        edge_weight : Tensor or None, optional
            Edge weights with shape ``(num_edges,)``.
        time_step : float, optional
            Time between snapshots. Default is ``1.0``.
        num_modes : int, optional
            Ignored; all modes are returned.

        Returns
        -------
        KoopmanSpectrum
            Eigenvalues and modes of ``I ⊗ K_self + L_0 ⊗ K_nbr``.
        """
        del num_modes
        return compute_spectrum(
            self.effective_matrix(edge_index, num_nodes, edge_weight=edge_weight),
            time_step,
        )

    def inverse_advance(self, z: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        """Recover the previous latent state with a dense inverse.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step, with shape ``(N, d)``.
        *args, **kwargs
            Arguments of :meth:`~koopman_graph.GraphKoopmanOperator.inverse_advance`.

        Returns
        -------
        Tensor
            Previous latent states with shape ``(N, d)``.

        Raises
        ------
        ValueError
            If ``sparsity`` is not ``"dense"``.
        """
        if self.sparsity != "dense":
            msg = (
                "HodgeKoopmanOperator.inverse_advance needs sparsity='dense', "
                f"got {self.sparsity!r}"
            )
            raise ValueError(msg)
        return super().inverse_advance(z, *args, **kwargs)

    def _sparse_neighbor_term(
        self,
        z: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
    ) -> Tensor:
        """Return the coupling term ``(L_0 Z) K_nbr^T``.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(N, d)``.
        edge_index : Tensor
            Edge index with shape ``(2, num_edges)``.
        edge_weight : Tensor or None
            Edge weights with shape ``(num_edges,)``.

        Returns
        -------
        Tensor
            Coupling term with shape ``(N, d)``.
        """
        lap_index, lap_weight = get_laplacian(
            edge_index,
            edge_weight=edge_weight,
            num_nodes=z.shape[0],
        )
        laplacian_z = torch.zeros_like(z)
        src, dst = lap_index[0], lap_index[1]
        laplacian_z.index_add_(0, dst, lap_weight.unsqueeze(-1) * z[src])
        return self.apply_tied_neighbor(laplacian_z)
