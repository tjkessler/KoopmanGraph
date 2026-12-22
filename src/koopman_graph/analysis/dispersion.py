"""Growth rate of a graph operator as a function of graph wavenumber.

For :math:`K_{\\mathrm{eff}}=\\sum_k \\widehat{A}^{k}\\otimes K_k` each
eigenvalue :math:`\\mu_i` of the normalized adjacency :math:`\\widehat{A}`
selects a :math:`d\\times d` latent block
:math:`B(\\mu_i)=\\sum_k \\mu_i^{k} K_k`. The dispersion relation is the map
from :math:`\\mu_i` to the growth rates
:math:`\\log|\\lambda_j(B(\\mu_i))|/\\Delta t`, so every growth rate stays
attached to the graph mode that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph.operators.graph import GraphKoopmanOperator
from koopman_graph.operators.kronecker_spectrum import (
    adjacency_factor_eigenvalues,
    kronecker_sum_spectrum_eligible,
)


@dataclass(frozen=True)
class DispersionRelation:
    """Growth rates and frequencies at each eigenvalue of the graph.

    Row ``i`` of every field belongs to the same adjacency eigenvalue.

    Attributes
    ----------
    wavenumbers : Tensor
        Real part of the eigenvalues :math:`\\mu_i` of the normalized adjacency
        :math:`\\widehat{A}` used by the operator, ascending, shape ``(N,)``.
        :math:`\\mu=1` is the smoothest graph mode; :math:`1-\\mu` is the
        normalized-Laplacian frequency.
    growth_rates : Tensor
        Largest temporal growth rate over the ``d`` latent branches at each
        :math:`\\mu_i`, shape ``(N,)``, in inverse ``time_step`` units.
    branch_growth_rates : Tensor
        Every branch, shape ``(N, d)``, descending along the last axis.
    branch_frequencies : Tensor
        Matching frequencies in cycles per unit time, shape ``(N, d)``.
    """

    wavenumbers: Tensor
    growth_rates: Tensor
    branch_growth_rates: Tensor
    branch_frequencies: Tensor


def graph_dispersion(
    operator: GraphKoopmanOperator,
    edge_index: Tensor,
    num_nodes: int,
    edge_weight: Tensor | None = None,
    *,
    time_step: float = 1.0,
) -> DispersionRelation:
    """Return the temporal growth rate at each graph wavenumber.

    Parameters
    ----------
    operator : GraphKoopmanOperator
        Discrete graph operator with any number of hops.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    num_nodes : int
        Number of nodes ``N``.
    edge_weight : Tensor or None, optional
        Edge weights with shape ``(E,)``. ``None`` weights every edge equally.
    time_step : float, optional
        Duration of one operator step. Default is ``1.0``.

    Returns
    -------
    DispersionRelation
        Growth rates and frequencies, sorted by wavenumber.

    Raises
    ------
    ValueError
        If ``time_step`` is not positive, or the operator does not split into one latent
        block per graph mode: dual random-walk adjacency, orbit-specific self factors,
        ``sparsity="distributed"``, or an adjacency whose eigendecomposition is
        unreliable.
    """
    if time_step <= 0:
        msg = f"time_step must be positive, got {time_step}"
        raise ValueError(msg)
    blocks = None
    if kronecker_sum_spectrum_eligible(
        adjacency=operator.adjacency,
        sparsity=operator.sparsity,
        shared_self=not operator.uses_orbit_selves,
    ):
        blocks = adjacency_factor_eigenvalues(
            hop_matrices=operator._kronecker_hop_matrices(),
            edge_index=edge_index,
            num_nodes=num_nodes,
            adjacency=operator.adjacency,
            edge_weight=edge_weight,
        )
    if blocks is None:
        raise ValueError("Kronecker-sum spectrum is not eligible for this operator")
    adjacency_eigenvalues, factor_eigenvalues = blocks

    order = torch.argsort(adjacency_eigenvalues.real, stable=True)
    branches = factor_eigenvalues[order].detach()
    growth = torch.log(branches.abs()) / time_step
    frequencies = torch.angle(branches) / (2 * torch.pi * time_step)
    ranking = torch.argsort(growth, dim=-1, descending=True, stable=True)
    growth = torch.gather(growth, -1, ranking)
    return DispersionRelation(
        wavenumbers=adjacency_eigenvalues[order].real.detach(),
        growth_rates=growth[:, 0],
        branch_growth_rates=growth,
        branch_frequencies=torch.gather(frequencies, -1, ranking),
    )
