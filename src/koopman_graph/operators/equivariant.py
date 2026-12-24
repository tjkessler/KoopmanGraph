r"""A Koopman operator that commutes with rotations in three dimensions."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from koopman_graph import _linalg
from koopman_graph.operators.contract import InitMode, Parameterization
from koopman_graph.operators.discrete import KoopmanOperator
from koopman_graph.operators.discrete_propagation import advance_step

VECTOR_IRREP_DIM = 3
TENSOR_IRREP_L = 2
TENSOR_IRREP_DIM = 5

__all__ = [
    "TENSOR_IRREP_DIM",
    "TENSOR_IRREP_L",
    "VECTOR_IRREP_DIM",
    "EquivariantKoopmanOperator",
]


class EquivariantKoopmanOperator(nn.Module):
    """Operator for latent states made of scalars, vectors, and tensors.

    Rotating the input rotates the output. Scalars mix through a full matrix. Each
    three-dimensional vector, and each :math:`l=2` tensor with five components, is only
    multiplied by one learned number, because no other linear map keeps the symmetry
    without mixing channels.

    :class:`~koopman_graph.GraphKoopmanModel` does not build this operator.
    :class:`~koopman_graph.E3EquivariantEncoder` encodes molecules and point clouds
    (Thomas et al., 2018, ``Thomas2018TFN``; Geiger and Smidt, 2022,
    ``Geiger2022e3nn``).

    Parameters
    ----------
    n_scalars : int
        Number of scalars, which do not change under rotation.
    n_vectors : int, optional
        Number of vectors. Default is ``0``.
    n_tensors : int, optional
        Number of :math:`l=2` tensors. Default is ``0``.
    """

    def __init__(
        self,
        n_scalars: int,
        n_vectors: int = 0,
        n_tensors: int = 0,
        *,
        init_mode: InitMode = "identity_noise",
        init_scale: float = 1e-2,
        parameterization: Parameterization = "dense",
        max_spectral_radius: float = 0.99,
    ) -> None:
        """Create the scalar matrix and the factors of the other channels.

        Parameters
        ----------
        n_scalars : int
            Number of scalars.
        n_vectors : int, optional
            Number of vectors. Default is ``0``.
        n_tensors : int, optional
            Number of :math:`l=2` tensors. Default is ``0``.
        init_mode : InitMode, optional
            How the scalar matrix starts.
        init_scale : float, optional
            Noise scale of the scalar matrix.
        parameterization : Parameterization, optional
            Parameterization of the scalar matrix.
        max_spectral_radius : float, optional
            Limit on the spectral radius of the scalar matrix, for a parameterization
            that enforces one; the default ``"dense"`` does not. The factors of vectors
            and tensors are not limited; they start at ``1``.

        Raises
        ------
        ValueError
            If a number of channels is negative or all are zero.
        """
        super().__init__()
        if isinstance(n_scalars, bool) or isinstance(n_vectors, bool):
            raise ValueError("n_scalars and n_vectors must be non-negative ints")
        if isinstance(n_tensors, bool):
            raise ValueError("n_tensors must be a non-negative int")
        if n_scalars < 0 or n_vectors < 0 or n_tensors < 0:
            msg = "n_scalars, n_vectors, and n_tensors must be non-negative"
            raise ValueError(msg)
        if n_scalars == 0 and n_vectors == 0 and n_tensors == 0:
            raise ValueError(
                "at least one scalar, vector, or tensor channel is required"
            )
        self.n_scalars = int(n_scalars)
        self.n_vectors = int(n_vectors)
        self.n_tensors = int(n_tensors)
        self.latent_dim = (
            self.n_scalars
            + VECTOR_IRREP_DIM * self.n_vectors
            + TENSOR_IRREP_DIM * self.n_tensors
        )
        self.control_dim = 0
        self.control_mode = "additive"
        self.parameterization = parameterization
        self.scalar = (
            KoopmanOperator(
                self.n_scalars,
                init_mode=init_mode,
                init_scale=init_scale,
                parameterization=parameterization,
                max_spectral_radius=max_spectral_radius,
                control_dim=0,
            )
            if self.n_scalars > 0
            else None
        )
        self.vector_scales = nn.Parameter(torch.ones(self.n_vectors))
        self.tensor_scales = nn.Parameter(torch.ones(self.n_tensors))

    def _block_device_dtype(self) -> tuple[torch.device, torch.dtype]:
        """Return the device and type of the parameters.

        Returns
        -------
        tuple of (torch.device, torch.dtype)
            Device and floating-point type.
        """
        if self.n_vectors > 0:
            return self.vector_scales.device, self.vector_scales.dtype
        if self.n_tensors > 0:
            return self.tensor_scales.device, self.tensor_scales.dtype
        assert self.scalar is not None
        matrix = self.scalar.matrix
        return matrix.device, matrix.dtype

    @property
    def matrix(self) -> Tensor:
        """Block-diagonal matrix of the whole operator.

        Returns
        -------
        Tensor
            Matrix with shape ``(latent_dim, latent_dim)``: scalars first, then vectors,
            then tensors.
        """
        blocks: list[Tensor] = []
        device, dtype = self._block_device_dtype()
        if self.scalar is not None:
            blocks.append(self.scalar.matrix)
        eye3 = torch.eye(VECTOR_IRREP_DIM, device=device, dtype=dtype)
        for scale in self.vector_scales:
            blocks.append(scale * eye3)
        eye5 = torch.eye(TENSOR_IRREP_DIM, device=device, dtype=dtype)
        for scale in self.tensor_scales:
            blocks.append(scale * eye5)
        return torch.block_diag(*blocks) if blocks else torch.empty(0, 0)

    def bound_metric(self) -> Tensor:
        """Return an upper bound on the spectral radius.

        Returns
        -------
        Tensor
            Largest of the scalar bound and the magnitudes of all factors.
        """
        parts: list[Tensor] = []
        if self.n_vectors > 0:
            parts.append(self.vector_scales.abs().max())
        if self.n_tensors > 0:
            parts.append(self.tensor_scales.abs().max())
        if self.scalar is not None:
            parts.append(self.scalar.bound_metric())
        return torch.stack(parts).max()

    def advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Advance latent states by one step.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``: scalars first, then vectors,
            then tensors.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Ignored; this operator takes no control.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        del delta_t, control, edge_index, edge_weight
        return advance_step(
            z,
            None,
            matrix=self.matrix,
            control_matrix=None,
            control_dim=0,
            control_mode="additive",
            latent_dim=self.latent_dim,
        )

    def inverse_advance(
        self,
        z: Tensor,
        delta_t: float | Tensor | None = None,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Recover the previous latent state with the pseudo-inverse of the matrix.

        Parameters
        ----------
        z : Tensor
            Latent states after the forward step.
        delta_t : float, Tensor, or None, optional
            Ignored in discrete time.
        control : Tensor or None, optional
            Ignored; this operator takes no control.
        inverse_matrix : Tensor or None, optional
            Precomputed inverse of :attr:`matrix`.
        edge_index : Tensor or None, optional
            Ignored; this operator has no neighbor coupling.
        edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Previous latent states.
        """
        del delta_t, control, edge_index, edge_weight
        if inverse_matrix is None:
            inverse_matrix = _linalg.pinv(self.matrix)
        return z @ inverse_matrix.T

    def forward(self, z: Tensor) -> Tensor:
        """Advance latent states by one step, the same as :meth:`advance`.

        Parameters
        ----------
        z : Tensor
            Latent states with shape ``(..., latent_dim)``.

        Returns
        -------
        Tensor
            Next latent states with the shape of ``z``.
        """
        return self.advance(z)
