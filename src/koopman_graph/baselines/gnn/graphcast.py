"""Mesh forecaster after GraphCast, in plain PyTorch.

A small encoder, processor, and decoder on a latitude-longitude mesh, inspired by Lam et
al., Science 2023 ("Learning skillful medium-range global weather forecasting"). It has
one mesh level.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from koopman_graph.baselines.gnn.base import (
    GNNForecasterBaseline,
    dense_adjacency,
    random_walk_normalize,
)
from koopman_graph.baselines.gnn.protocol import ForecasterProtocol


def build_teaching_mesh_edge_index(
    num_lat: int = 3,
    num_lon: int = 4,
) -> Tensor:
    """Build an undirected lat–lon mesh edge index (longitude wraps).

    Parameters
    ----------
    num_lat : int, optional
        Number of latitude bands. Default is ``3``.
    num_lon : int, optional
        Number of longitude samples per band. Default is ``4``.

    Returns
    -------
    Tensor
        COO edge index with shape ``(2, E)`` for ``num_lat * num_lon`` nodes
        indexed row-major as ``lat * num_lon + lon``.

    Raises
    ------
    ValueError
        If ``num_lat`` or ``num_lon`` is not at least ``2``.
    """
    if num_lat < 2 or num_lon < 2:
        msg = (
            "the mesh requires num_lat >= 2 and num_lon >= 2, "
            f"got num_lat={num_lat}, num_lon={num_lon}"
        )
        raise ValueError(msg)

    edges: list[tuple[int, int]] = []
    for lat in range(num_lat):
        for lon in range(num_lon):
            node = lat * num_lon + lon
            # East neighbor (periodic in longitude).
            east = lat * num_lon + (lon + 1) % num_lon
            edges.append((node, east))
            # North neighbor. The mesh does not wrap at the poles.
            if lat + 1 < num_lat:
                north = (lat + 1) * num_lon + lon
                edges.append((node, north))
    directed = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return torch.cat([directed, directed.flip(0)], dim=1)


class _MeshProcessorLayer(nn.Module):
    """Residual graph layer of the processor.

    Notes
    -----
    See class definition.
    """

    def __init__(self, channels: int) -> None:
        """Initialize a residual spatial processor layer.

        Parameters
        ----------
        channels : int
            Latent channel width.
        """
        super().__init__()
        self.linear = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)

    def forward(self, hidden: Tensor, adjacency: Tensor) -> Tensor:
        """Apply RW-normalized mix with residual and LayerNorm.

        Parameters
        ----------
        hidden : Tensor
            Latent features ``(batch, num_nodes, channels)``.
        adjacency : Tensor
            Dense normalized adjacency ``(num_nodes, num_nodes)``.

        Returns
        -------
        Tensor
            Updated latents with the same shape as ``hidden``.
        """
        mixed = torch.einsum("ij,bjc->bic", adjacency, hidden)
        return self.norm(hidden + torch.relu(self.linear(mixed)))


class GraphCastBaseline(GNNForecasterBaseline):
    """Mesh forecaster after GraphCast (Lam et al., Science 2023).

    An encoder, a stack of residual mesh layers, and a decoder. Use it for gridded
    fields such as weather; for sensor networks use one of the other baselines. It has a
    single mesh level and trains on the data you pass, not on ERA5.

    :meth:`spectrum` raises :class:`RuntimeError` (no linear Koopman operator).

    Notes
    -----
    Constructor arguments are documented on :meth:`__init__`. For a documented
    small mesh see ``build_teaching_mesh_edge_index``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        num_processor_layers: int = 2,
        history_len: int = 2,
        time_step: float = 1.0,
    ) -> None:
        """Create the network.

        Parameters
        ----------
        in_channels : int
            Input node-feature dimension.
        hidden_channels : int
            Latent width for encoder / processor / decoder.
        out_channels : int
            Output node-feature dimension.
        num_processor_layers : int, optional
            Number of residual mesh processor layers. Default is ``2``.
        history_len : int, optional
            Number of input snapshots. Default is ``2``, as in GraphCast.
        time_step : float, optional
            Snapshot interval metadata. Default is ``1.0``.

        Raises
        ------
        ValueError
            If ``num_processor_layers`` is below 1.
        """
        super().__init__(
            in_channels,
            hidden_channels,
            out_channels,
            history_len=history_len,
            time_step=time_step,
        )
        if num_processor_layers < 1:
            msg = f"num_processor_layers must be positive, got {num_processor_layers}"
            raise ValueError(msg)
        self.encoder = nn.Sequential(
            nn.Linear(in_channels * history_len, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.processors = nn.ModuleList(
            [_MeshProcessorLayer(hidden_channels) for _ in range(num_processor_layers)]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels),
        )
        self._cached_rw_adj: Tensor | None = None

    def protocol(self) -> ForecasterProtocol:
        """Return the evaluation protocol, with the differences from the paper.

        Returns
        -------
        ForecasterProtocol
            Lookback, horizon, split, metric, and differences from Lam et al.
        """
        return self._teaching_protocol(
            name="graphcast",
            deviations=(
                "architecture: small PyTorch encoder–processor–decoder on a coarse "
                "lat–lon mesh; not DeepMind's JAX GraphCast, and no pretrained "
                "weights",
                "data: no ERA5 / HRES / eccodes / multi-mesh hierarchy or "
                "pressure-level atmospheric state vector",
                "problem class: weather on a mesh — not a PEMS/METR sensor-traffic "
                "forecaster, so do not rank it against traffic models",
                "architecture: next-frame fit only; not 10-day autoregressive "
                "weather rollouts at operational resolution",
                "dependency: needs only the core install; the extra "
                "[baselines-graphcast] adds nothing yet",
            ),
        )

    def _bind_topology(
        self,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        num_nodes: int,
    ) -> None:
        """Cache the random-walk adjacency of a static graph.

        Parameters
        ----------
        edge_index : Tensor
            Graph connectivity.
        edge_weight : Tensor or None
            Optional edge weights.
        num_nodes : int
            Node count.
        """
        self._cached_rw_adj = random_walk_normalize(
            dense_adjacency(edge_index, edge_weight, num_nodes)
        )

    def _release_topology(self) -> None:
        """Drop the cached adjacency.

        Notes
        -----
        Called after every fit and forecast, so a stale graph is never reused.
        """
        self._cached_rw_adj = None

    def predict_next(
        self,
        history: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Predict the next mesh frame with encoder–processor–decoder.

        Parameters
        ----------
        history : Tensor
            History with shape ``(history_len, num_nodes, in_channels)`` or
            ``(batch, history_len, num_nodes, in_channels)``.
        edge_index : Tensor
            Mesh connectivity.
        edge_weight : Tensor or None, optional
            Optional edge weights.

        Returns
        -------
        Tensor
            Next-step features with shape ``(num_nodes, out_channels)`` or
            ``(batch, num_nodes, out_channels)`` when ``history`` is batched.

        Raises
        ------
        ValueError
            If ``history`` is not three- or four-dimensional, or its length or number of
            features differs from ``history_len`` or ``in_channels`` of the model.
        """
        squeeze = history.dim() == 3
        if squeeze:
            history = history.unsqueeze(0)
        elif history.dim() != 4:
            msg = (
                "history must have shape (history_len, N, C) or "
                f"(batch, history_len, N, C), got {tuple(history.shape)}"
            )
            raise ValueError(msg)

        batch, history_len, num_nodes, channels = history.shape
        if history_len != self.history_len:
            msg = (
                f"history_len mismatch: model expects {self.history_len}, "
                f"got {history_len}"
            )
            raise ValueError(msg)
        if channels != self.in_channels:
            msg = (
                f"in_channels mismatch: model expects {self.in_channels}, "
                f"got {channels}"
            )
            raise ValueError(msg)

        cached = self._cached_rw_adj
        if cached is not None and cached.shape[0] == num_nodes:
            adjacency = cached
        else:
            adjacency = random_walk_normalize(
                dense_adjacency(edge_index, edge_weight, num_nodes)
            )

        # Flatten lookback into features: (B, N, T*C).
        flat = history.permute(0, 2, 1, 3).reshape(batch, num_nodes, -1)
        hidden = self.encoder(flat)
        for layer in self.processors:
            hidden = layer(hidden, adjacency)
        output = self.decoder(hidden)
        return output[0] if squeeze else output
