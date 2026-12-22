"""Encoder and decoder that treat every node separately.

A lift is called separable when the coordinates of a node depend only on the features of
that node. This is the condition under which Peng, Shen, and Zhu derive error bounds for
Koopman models of networks.

References
----------
Peng, C., Shen, X. & Zhu, Y. (2026). Koopman lifting with certified error bounds for
joint inference in nonlinear networks. *arXiv* 2606.17797, Def. 2.2.
(``Peng2026KoopmanGKFA``)
"""

from __future__ import annotations

from typing import Literal

from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.nn.gnn import ActivationName, validate_positive_dims

__all__ = [
    "SeparableDictionaryDecoder",
    "SeparableDictionaryEncoder",
    "is_separable_dictionary",
]


def _activation(name: ActivationName) -> nn.Module:
    """Return the activation layer with the given name.

    Parameters
    ----------
    name : {"relu", "sigmoid", "tanh"}
        Name of the activation function.

    Returns
    -------
    nn.Module
        The layer.
    """
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    return nn.Tanh()


def _nodewise_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    *,
    num_layers: int,
    activation: ActivationName,
) -> nn.Sequential:
    """Create a small network that is applied to every node separately.

    Parameters
    ----------
    in_dim, hidden_dim, out_dim : int
        Input width, width between layers, and output width.
    num_layers : int
        Number of linear layers. With ``1`` there is no activation.
    activation : {"relu", "sigmoid", "tanh"}
        Activation between layers.

    Returns
    -------
    nn.Sequential
        Network that acts on the rows of an ``(N, in_dim)`` matrix.
    """
    if num_layers == 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim))
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        _activation(activation),
    ]
    for _ in range(num_layers - 2):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(_activation(activation))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def is_separable_dictionary(module: object) -> bool:
    """Return whether an encoder treats every node separately.

    Looks inside delay wrappers. Graph encoders mix neighbors, so the answer for them is
    ``False``.

    Parameters
    ----------
    module : object
        Encoder, or ``None``.

    Returns
    -------
    bool
        ``True`` for :class:`~koopman_graph.nn.SeparableDictionaryEncoder` and for
        encoders with ``encoder_kind="separable"``.
    """
    current: object | None = module
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, SeparableDictionaryEncoder):
            return True
        kind = getattr(current, "encoder_kind", None)
        if kind == "separable":
            return True
        current = getattr(current, "base_encoder", None)
    return False


class SeparableDictionaryEncoder(nn.Module):
    """Encoder that maps each node by itself: :math:`z_i = \\psi(x_i)`.

    All interaction between nodes is left to the linear operator, so use it with
    ``koopman="graph"``. The neighbor matrix can then be read as the coupling. The
    conditions of ``Peng2026KoopmanGKFA`` require such a lift.

    Attributes
    ----------
    encoder_kind : str
        Always ``"separable"``.
    in_channels : int
        Number of features per node.
    hidden_channels : int
        Width between layers.
    latent_dim : int
        Number of latent coordinates per node.
    num_layers : int
        Number of linear layers.
    """

    encoder_kind: Literal["separable"] = "separable"

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        latent_dim: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
    ) -> None:
        """Create the encoder.

        Parameters
        ----------
        in_channels : int
            Number of features per node.
        hidden_channels : int
            Width between layers, if ``num_layers > 1``.
        latent_dim : int
            Number of latent coordinates per node.
        num_layers : int, optional
            Number of linear layers. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.

        Raises
        ------
        ValueError
            If a size is not a positive integer.
        """
        super().__init__()
        validate_positive_dims(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            num_layers=num_layers,
        )
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.latent_dim = int(latent_dim)
        self.num_layers = int(num_layers)
        self.activation_name = activation
        self.mlp = _nodewise_mlp(
            self.in_channels,
            self.hidden_channels,
            self.latent_dim,
            num_layers=self.num_layers,
            activation=activation,
        )

    def receptive_field_hops(self) -> int:
        """Return how many edges away a node can influence the output, which is zero.

        Returns
        -------
        int
            ``0``.
        """
        return 0

    def forward(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map every node to latent coordinates.

        Parameters
        ----------
        x_or_data : Tensor or Data
            A ``Data`` snapshot, or node features ``(N, in_channels)``.
        edge_index : Tensor or None, optional
            Ignored.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Latent coordinates ``(N, latent_dim)``.

        Raises
        ------
        ValueError
            If the shape of the features is wrong.
        """
        del edge_index, edge_weight
        x = x_or_data.x if isinstance(x_or_data, Data) else x_or_data
        if x.ndim != 2 or int(x.shape[1]) != self.in_channels:
            msg = (
                "SeparableDictionaryEncoder expects features "
                f"(N, {self.in_channels}), got {tuple(x.shape)}"
            )
            raise ValueError(msg)
        return self.mlp(x)


class SeparableDictionaryDecoder(nn.Module):
    """Decoder that maps each node by itself: :math:`\\hat x_i = \\phi(z_i)`.

    Counterpart of :class:`~koopman_graph.nn.SeparableDictionaryEncoder`.

    Attributes
    ----------
    latent_dim : int
        Number of latent coordinates per node.
    hidden_channels : int
        Width between layers.
    out_channels : int
        Number of features per node.
    num_layers : int
        Number of linear layers.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_channels: int,
        out_channels: int,
        *,
        num_layers: int = 2,
        activation: ActivationName = "relu",
    ) -> None:
        """Create the decoder.

        Parameters
        ----------
        latent_dim : int
            Number of latent coordinates per node.
        hidden_channels : int
            Width between layers, if ``num_layers > 1``.
        out_channels : int
            Number of features per node.
        num_layers : int, optional
            Number of linear layers. Default is ``2``.
        activation : {"relu", "sigmoid", "tanh"}, optional
            Activation between layers. Default is ``"relu"``.

        Raises
        ------
        ValueError
            If a size is not a positive integer.
        """
        super().__init__()
        validate_positive_dims(
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
        )
        self.latent_dim = int(latent_dim)
        self.hidden_channels = int(hidden_channels)
        self.out_channels = int(out_channels)
        self.num_layers = int(num_layers)
        self.activation_name = activation
        self.mlp = _nodewise_mlp(
            self.latent_dim,
            self.hidden_channels,
            self.out_channels,
            num_layers=self.num_layers,
            activation=activation,
        )

    def receptive_field_hops(self) -> int:
        """Return how many edges away a node can influence the output, which is zero.

        Returns
        -------
        int
            ``0``.
        """
        return 0

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map every node back to features.

        Parameters
        ----------
        z : Tensor
            Latent coordinates ``(N, latent_dim)``.
        edge_index : Tensor or None, optional
            Ignored.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Node features ``(N, out_channels)``.

        Raises
        ------
        ValueError
            If the shape of the latent coordinates is wrong.
        """
        del edge_index, edge_weight
        if z.ndim != 2 or int(z.shape[1]) != self.latent_dim:
            msg = (
                "SeparableDictionaryDecoder expects latents "
                f"(N, {self.latent_dim}), got {tuple(z.shape)}"
            )
            raise ValueError(msg)
        return self.mlp(z)
