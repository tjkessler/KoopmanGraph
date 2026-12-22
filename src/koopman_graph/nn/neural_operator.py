"""Encoder that mixes nodes with a Fourier transform, for regular 1-D meshes."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.nn.gnn import validate_positive_dims


class FourierNeuralOperatorEncoder(nn.Module):
    """Encoder for nodes that lie in order on a regular 1-D mesh.

    The node features are mapped linearly to ``out_channels``. A Fourier transform along
    the node index then lets each of the ``n_modes`` lowest frequencies pass through its
    own learned matrix. Higher frequencies pass unchanged. The weights do not depend on
    the number of nodes, so the encoder accepts meshes of any resolution. Edges are
    ignored.

    It takes a ``Data`` snapshot only and cannot be used inside
    :class:`~koopman_graph.model.GraphKoopmanModel`.

    Parameters
    ----------
    in_channels, hidden_channels, out_channels : int
        Number of input features and output coordinates. ``hidden_channels`` is not
        used.
    n_modes : int, optional
        Number of frequencies with a learned matrix. Default is ``8``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        *,
        n_modes: int = 8,
    ) -> None:
        """Create the encoder.

        Parameters
        ----------
        in_channels, hidden_channels, out_channels : int
            Number of input features and output coordinates. ``hidden_channels`` is not
            used.
        n_modes : int, optional
            Number of frequencies with a learned matrix. Default is ``8``.
        """
        super().__init__()
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
        )
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.out_channels = int(out_channels)
        self.n_modes = int(n_modes)
        self.lift = nn.Linear(in_channels, out_channels)
        self.spectral = nn.Parameter(
            torch.randn(max(n_modes, 1), out_channels, out_channels) * 0.02
        )

    def reset_parameters(self) -> None:
        """Draw new weights."""
        self.lift.reset_parameters()
        nn.init.normal_(self.spectral, std=0.02)

    def forward(self, data: Data) -> Tensor:
        """Map the node features of a snapshot.

        Parameters
        ----------
        data : Data
            Snapshot with ``x`` of shape ``(N, in_channels)``, nodes in mesh order.

        Returns
        -------
        Tensor
            Coordinates with shape ``(N, out_channels)``.

        Raises
        ------
        ValueError
            If ``data`` has no node features ``x``.
        """
        if data.x is None:
            raise ValueError("FourierNeuralOperatorEncoder requires Data.x")
        lifted = self.lift(data.x)
        spectrum = torch.fft.rfft(lifted, dim=0)
        modes = min(self.n_modes, spectrum.shape[0])
        mixed = spectrum.clone()
        for mode in range(modes):
            mixed[mode] = spectrum[mode] @ self.spectral[mode].to(dtype=spectrum.dtype)
        return torch.fft.irfft(mixed, n=lifted.shape[0], dim=0)
