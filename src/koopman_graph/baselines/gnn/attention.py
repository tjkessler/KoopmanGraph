"""Temporal attention with graph convolution, after STAEformer.

One temporal self-attention block followed by a GCN layer.
"""

from __future__ import annotations

from torch import Tensor, nn
from torch_geometric.nn import GCNConv

from koopman_graph.baselines.gnn.base import GNNForecasterBaseline
from koopman_graph.baselines.gnn.protocol import ForecasterProtocol


class STAEformerBaseline(GNNForecasterBaseline):
    """Forecaster with temporal self-attention and one graph convolution.

    There is no positional encoding, so the order of the earlier frames has no effect.

    Parameters
    ----------
    in_channels, hidden_channels, out_channels : int
        Feature widths.
    history_len : int, optional
        Lookback. Default is 4.
    n_heads : int, optional
        Attention heads. Default is 2.
    time_step : float, optional
        Snapshot interval. Default is 1.0.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        history_len: int = 4,
        n_heads: int = 2,
        time_step: float = 1.0,
    ) -> None:
        """Create the network.

        Parameters
        ----------
        in_channels, hidden_channels, out_channels : int
            Feature widths.
        history_len : int, optional
            Lookback.
        n_heads : int, optional
            Attention heads.
        time_step : float, optional
            Snapshot interval.

        Raises
        ------
        ValueError
            If ``n_heads`` is below 1.
        """
        super().__init__(
            in_channels,
            hidden_channels,
            out_channels,
            history_len=history_len,
            time_step=time_step,
        )
        if n_heads < 1:
            raise ValueError(f"n_heads must be positive, got {n_heads}")
        self.n_heads = int(n_heads)
        self.lift = nn.Linear(in_channels, hidden_channels)
        self.attn = nn.MultiheadAttention(
            hidden_channels,
            self.n_heads,
            batch_first=True,
        )
        self.spatial = GCNConv(hidden_channels, hidden_channels)
        self.readout = nn.Linear(hidden_channels, out_channels)

    def protocol(self) -> ForecasterProtocol:
        """Return the evaluation protocol, with the differences from the paper.

        Returns
        -------
        ForecasterProtocol
            Lookback, horizon, split, metric, and differences from the paper.
        """
        return self._teaching_protocol(
            name="staeformer",
            deviations=(
                "architecture: one temporal MultiheadAttention + GCN; not "
                "STAEformer encoder stacks or adaptive embeddings",
                "training: next-frame map (optionally unrolled), not paper 12-step MAE "
                "schedules on METR-LA / PEMS",
            ),
        )

    def predict_next(
        self,
        history: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Predict the next frame from a history window.

        Parameters
        ----------
        history : Tensor
            ``(history_len, N, F)`` or batched ``(B, history_len, N, F)``.
        edge_index : Tensor
            Graph connectivity.
        edge_weight : Tensor or None, optional
            Optional edge weights.

        Returns
        -------
        Tensor
            Next-frame node features.
        """
        batched = history.ndim == 4
        if not batched:
            history = history.unsqueeze(0)
        batch, lookback, num_nodes, _ = history.shape
        tokens = self.lift(
            history.permute(0, 2, 1, 3).reshape(batch * num_nodes, lookback, -1)
        )
        attended, _ = self.attn(tokens, tokens, tokens)
        last = attended[:, -1].view(batch, num_nodes, self.hidden_channels)
        out = self.readout(self.spatial(last, edge_index, edge_weight))
        if not batched:
            return out.squeeze(0)
        return out
