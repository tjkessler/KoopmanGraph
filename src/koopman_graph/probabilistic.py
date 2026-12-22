r"""A variational encoder with a linear operator.

For uncertainty intervals of a trained model, see :mod:`koopman_graph.uq`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.nn.encoder import GNNEncoder
from koopman_graph.operators.discrete import KoopmanOperator


@dataclass(frozen=True)
class VAELatent:
    """A random latent state and its distance from the prior.

    Attributes
    ----------
    z : Tensor
        The latent state.
    kl : Tensor
        Kullback-Leibler divergence to a standard normal distribution, averaged over
        nodes and latent coordinates. Multiply by their number for the sum used in the
        evidence lower bound.
    """

    z: Tensor
    kl: Tensor


class KoopmanVAEEncoder(nn.Module):
    """Encoder that returns a random latent state, with a linear operator.

    A :class:`~koopman_graph.nn.GNNEncoder` predicts the mean and the variance of each
    latent coordinate. You supply the decoder and the training loop.

    Parameters
    ----------
    in_channels, hidden_channels, latent_dim : int
        Number of features per node, width between layers, and number of latent
        coordinates per node.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
    ) -> None:
        """Create the encoder and the operator.

        Parameters
        ----------
        in_channels, hidden_channels, latent_dim : int
            Number of features per node, width between layers, and number of latent
            coordinates per node.
        """
        super().__init__()
        self.encoder = GNNEncoder(in_channels, hidden_channels, 2 * latent_dim)
        self.latent_dim = int(latent_dim)
        self.koopman = KoopmanOperator(latent_dim, init_mode="identity")

    def encode(self, data: Data) -> VAELatent:
        """Draw a latent state for a snapshot.

        Parameters
        ----------
        data : Data
            Snapshot with ``x`` and ``edge_index``.

        Returns
        -------
        VAELatent
            The latent state and its divergence from the prior.
        """
        stats = self.encoder(data)
        mu, logvar = stats.split(self.latent_dim, dim=-1)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        kl = -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
        return VAELatent(z=z, kl=kl)

    def advance(self, z: Tensor) -> Tensor:
        """Advance a latent state by one linear step.

        Parameters
        ----------
        z : Tensor
            Latent state.

        Returns
        -------
        Tensor
            The next latent state.
        """
        return self.koopman.advance(z)
