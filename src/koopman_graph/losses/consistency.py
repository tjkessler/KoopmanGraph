"""Losses that compare successive latent states."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor, nn

from koopman_graph.graph_utils import (
    KoopmanPropagator,
    inverse_propagate_latent,
    propagate_latent,
)
from koopman_graph.losses.reconstruction import masked_mse_loss


class ForwardConsistencyLoss(nn.Module):
    """Forward consistency: the error of the linear step in latent coordinates.

    The loss is the mean squared difference between the advanced state ``z_t @ K.T``,
    plus control if there is any, and the next state ``z_{t+1}``:

    .. math::

        \\mathcal{L}_{\\mathrm{fc}}
        = \\mathrm{mean}\\big((z_t K^{\\top} - z_{t+1})^2\\big)

    The mean runs over all entries.
    """

    def forward(
        self,
        z_t: Tensor,
        z_t1: Tensor,
        koopman: KoopmanPropagator,
        *,
        control: Tensor | None = None,
        delta_t: float | Tensor | None = None,
        default_delta_t: float | Tensor = 1.0,
        mask: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
        latent_window: Tensor | None = None,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
        num_nodes_dict: Mapping[str, int] | None = None,
        parameters: Tensor | None = None,
    ) -> Tensor:
        """Return the loss for two successive latent states.

        Parameters
        ----------
        z_t : Tensor
            Latent state before the step, with shape ``(..., latent_dim)``.
        z_t1 : Tensor
            Latent state after the step, with the same shape.
        koopman : nn.Module
            The operator, for example a
            :class:`~koopman_graph.operators.KoopmanOperator`.
        control : Tensor or None, optional
            Control input during the step.
        delta_t : float, Tensor, or None, optional
            Time between the states. Used by continuous operators only.
        default_delta_t : float or Tensor, optional
            Interval used when ``delta_t`` is ``None``. Default is ``1.0``; pass the
            ``time_step`` of the model.
        mask : Tensor or None, optional
            Observed nodes, with shape ``(num_nodes,)``. Only they count.
        edge_index : Tensor or None, optional
            Edges, for operators that couple neighbors.
        edge_weight : Tensor or None, optional
            Edge weights.
        hyperedge_index : Tensor or None, optional
            Hyperedges, for hypergraph operators.
        hyperedge_weight : Tensor or None, optional
            Hyperedge weights.
        tail_index, head_index : Tensor or None, optional
            Tails and heads of directed hyperedges.
        latent_window : Tensor or None, optional
            Recent latent states, for ``"global_local"`` operators.
        edge_indices : sequence of Tensor or None, optional
            Edges per relation, for operators with several edge types.
        edge_weights : sequence of Tensor or None, optional
            Weights per relation.
        num_nodes_dict : mapping of str to int or None, optional
            Number of nodes per type, with several node types.
        parameters : Tensor or None, optional
            Operating condition, for parametric operators.

        Returns
        -------
        Tensor
            Mean squared error.
        """
        z_pred = propagate_latent(
            koopman,
            z_t,
            control=control,
            delta_t=delta_t,
            default_delta_t=default_delta_t,
            edge_index=edge_index,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            latent_window=latent_window,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
            num_nodes_dict=num_nodes_dict,
            parameters=parameters,
        )
        if mask is None:
            return nn.functional.mse_loss(z_pred, z_t1)
        return masked_mse_loss(z_pred, z_t1, mask)


class BackwardConsistencyLoss(nn.Module):
    """Backward consistency: the error of the inverse linear step.

    With ``z_{t+1} = z_t @ K.T``, the inverse step should lead back from ``z_{t+1}`` to
    ``z_t``:

    .. math::

        \\mathcal{L}_{\\mathrm{bc}}
        = \\mathrm{mean}\\big((z_t - z_{t+1} (K^{\\dagger})^{\\top})^2\\big)

    ``K^{\\dagger}`` is the inverse or pseudo-inverse of ``K``, and the mean runs over
    all entries.

    Use it together with the forward term for reversible dynamics (Lusch et al., 2018).
    It suits strongly damped systems less, because their inverse grows fast. A
    ``"dense"`` operator needs a matrix inverse in every optimizer step; for ``"odo"``
    the inverse is cheap.
    """

    def forward(
        self,
        z_t: Tensor,
        z_t1: Tensor,
        koopman: KoopmanPropagator,
        *,
        control: Tensor | None = None,
        inverse_matrix: Tensor | None = None,
        delta_t: float | Tensor | None = None,
        default_delta_t: float | Tensor = 1.0,
        mask: Tensor | None = None,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        hyperedge_index: Tensor | None = None,
        hyperedge_weight: Tensor | None = None,
        tail_index: Tensor | None = None,
        head_index: Tensor | None = None,
        edge_indices: Sequence[Tensor] | None = None,
        edge_weights: Sequence[Tensor | None] | None = None,
    ) -> Tensor:
        """Return the loss for two successive latent states.

        Parameters
        ----------
        z_t : Tensor
            Latent state before the step, with shape ``(..., latent_dim)``.
        z_t1 : Tensor
            Latent state after the step, with the same shape.
        koopman : nn.Module
            The operator, which must provide an inverse step.
        control : Tensor or None, optional
            Control input during the step.
        inverse_matrix : Tensor or None, optional
            Inverse matrix, if already computed.
        delta_t : float, Tensor, or None, optional
            Time between the states. Used by continuous operators only.
        default_delta_t : float or Tensor, optional
            Interval used when ``delta_t`` is ``None``. Default is ``1.0``; pass the
            ``time_step`` of the model.
        mask : Tensor or None, optional
            Observed nodes, with shape ``(num_nodes,)``. Only they count.
        edge_index : Tensor or None, optional
            Edges, for operators that couple neighbors.
        edge_weight : Tensor or None, optional
            Edge weights.
        hyperedge_index : Tensor or None, optional
            Hyperedges, for hypergraph operators.
        hyperedge_weight : Tensor or None, optional
            Hyperedge weights.
        tail_index, head_index : Tensor or None, optional
            Tails and heads of directed hyperedges.
        edge_indices : sequence of Tensor or None, optional
            Edges per relation, for operators with several edge types.
        edge_weights : sequence of Tensor or None, optional
            Weights per relation.

        Returns
        -------
        Tensor
            Mean squared error.
        """
        z_recovered = inverse_propagate_latent(
            koopman,
            z_t1,
            control=control,
            inverse_matrix=inverse_matrix,
            delta_t=delta_t,
            default_delta_t=default_delta_t,
            edge_index=edge_index,
            edge_weight=edge_weight,
            hyperedge_index=hyperedge_index,
            hyperedge_weight=hyperedge_weight,
            tail_index=tail_index,
            head_index=head_index,
            edge_indices=edge_indices,
            edge_weights=edge_weights,
        )
        if mask is None:
            return nn.functional.mse_loss(z_recovered, z_t)
        return masked_mse_loss(z_recovered, z_t, mask)


class LieConsistencyLoss(nn.Module):
    r"""Agreement of a continuous generator with a known right-hand side.

    If the dynamics ``dx/dt = f(x)`` are known, the latent coordinates ``phi(x)`` should
    satisfy the chain rule:

    .. math::

        \mathcal{L}_{\mathrm{Lie}}
        = \operatorname{mean}\left(
          \left(\nabla_x \phi(x) f(x) - L(\phi(x))\phi(x)\right)^2
          \right),

    ``L(z)`` is the generator, which depends on ``z`` for ``"auxiliary_spectral"``
    operators. The product with the Jacobian is computed without forming the matrix.
    """

    def forward(
        self,
        state: Tensor,
        *,
        observable_fn: Callable[[Tensor], Tensor],
        dynamics_fn: Callable[[Tensor], Tensor],
        koopman: KoopmanPropagator,
    ) -> Tensor:
        """Return the loss at one state.

        Parameters
        ----------
        state : Tensor
            State at which the two sides are compared.
        observable_fn : callable
            Differentiable map from the state to latent coordinates.
        dynamics_fn : callable
            Known right-hand side, from the state to ``dx/dt``.
        koopman : KoopmanOperatorContract
            Continuous operator with a method ``generator_at(z)``.

        Returns
        -------
        Tensor
            Mean squared error.

        Raises
        ------
        ValueError
            If the right-hand side or the generator has the wrong shape.
        TypeError
            If the operator has no ``generator_at``.
        """
        vector_field = dynamics_fn(state)
        if vector_field.shape != state.shape:
            msg = (
                "dynamics_fn output must match state shape, got "
                f"{tuple(vector_field.shape)} and {tuple(state.shape)}"
            )
            raise ValueError(msg)
        if koopman.control_dim != 0:
            msg = (
                "LieConsistencyLoss currently supports uncontrolled continuous "
                "operators only"
            )
            raise ValueError(msg)

        latent, lie_derivative = torch.autograd.functional.jvp(
            observable_fn,
            state,
            vector_field,
            create_graph=torch.is_grad_enabled(),
        )
        generator_at = getattr(koopman, "generator_at", None)
        if not callable(generator_at):
            msg = (
                "LieConsistencyLoss requires a continuous operator with generator_at(z)"
            )
            raise TypeError(msg)
        generator = generator_at(latent)
        expected_matrix_shape = (latent.shape[-1], latent.shape[-1])
        if generator.shape[-2:] != expected_matrix_shape:
            msg = (
                "generator_at output must end with shape "
                f"{expected_matrix_shape}, got {tuple(generator.shape)}"
            )
            raise ValueError(msg)

        latent_derivative = torch.matmul(
            latent.unsqueeze(-2),
            generator.transpose(-1, -2),
        ).squeeze(-2)
        if latent_derivative.shape != lie_derivative.shape:
            msg = (
                "latent generator derivative must match observable JVP shape, got "
                f"{tuple(latent_derivative.shape)} and {tuple(lie_derivative.shape)}"
            )
            raise ValueError(msg)
        return nn.functional.mse_loss(lie_derivative, latent_derivative)
