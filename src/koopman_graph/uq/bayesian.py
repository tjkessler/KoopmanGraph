"""Bayesian uncertainty of the Koopman operator (Laplace approximation).

Many operators explain the training data almost equally well.
:class:`~koopman_graph.uq.BayesianKoopmanUQ` describes them by a Gaussian distribution
around the fitted operator, draws samples from it, and forecasts with each. The spread
of the forecasts gives the interval. The encoder and decoder remain point-estimated:
their uncertainty is not included.

For a fixed encoder, one step is linear in the operator entries ``θ``: ``z_{t+1} = Φ_t θ
+ ε`` with ``ε ~ N(0, diag(σ²))``. Row ``a`` of the operator then has posterior
precision ``τ I + Φᵀ Φ / σ_a²``, where ``τ`` is the prior precision. With known ``σ``
and an operator at the ridge solution this is the exact posterior of Bayesian linear
regression. ``covariance="diagonal"`` keeps only the diagonal and ignores correlations
between the entries of a row.

The bands are approximate credible intervals. For a stated coverage on new data use
:class:`~koopman_graph.uq.ConformalKoopmanUQ`, which also supports heterogeneous models.
Related methods place a distribution on all network weights (Bayesian neural networks)
or predict the parameters of the forecast distribution (Deep Probabilistic Koopman).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor
from torch_geometric.data import Data, HeteroData

from koopman_graph import _linalg
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.data.construction import use_learned_graph
from koopman_graph.data.validation import warn_about_ignored_masks
from koopman_graph.graph_utils import (
    autoregressive_latent_rollout,
    call_topology_at,
    hold_last_topology_at,
    pack_rollout_snapshots,
    propagate_latent,
    snapshot_hyperedge_index,
    snapshot_hyperedge_weight,
    snapshot_to_device,
)
from koopman_graph.graph_utils.topology import (
    random_walk_normalized_adjacency_matvec,
    symmetric_normalized_adjacency_matvec,
)
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.model.validation import validate_controls
from koopman_graph.nn.predicted_topology import (
    recursive_training_enabled,
    resolve_rollout_topology_at,
)
from koopman_graph.operators import GraphKoopmanOperator, KoopmanOperator
from koopman_graph.operators.graph import _has_node_groups
from koopman_graph.uq.common import (
    PredictionInterval,
    quantile_levels,
    snapshot_with_features,
)

CalibrationSequence = Sequence[Data]
PosteriorCovariance = Literal["row_full", "diagonal"]
#: Smallest estimated noise variance, relative to the latent signal.
_NOISE_FLOOR = 1e-12


@dataclass(frozen=True)
class LaplaceFactorSpec:
    """Position of one operator matrix in the flattened parameter vector.

    Attributes
    ----------
    name : str
        Name of the matrix: ``"K"``, ``"K_self"``, ``"K_nbr"``, or ``"K_bwd"``.
    shape : tuple of int
        Shape of the matrix, ``(d, d)``.
    offset : int
        Index of its first entry in the vector.
    numel : int
        Number of entries.
    """

    name: str
    shape: tuple[int, ...]
    offset: int
    numel: int


@dataclass(frozen=True)
class LaplacePosterior:
    """Gaussian distribution over the entries of the operator.

    Attributes
    ----------
    mean : Tensor
        Entries of the fitted operator with shape ``(P,)``.
    diag_variance : Tensor
        Posterior variance of each entry with shape ``(P,)``.
    factors : tuple of LaplaceFactorSpec
        Position of each matrix in ``mean``.
    n_data : int
        Number of transitions between snapshots used. Nodes are not counted separately.
    prior_precision : float
        Prior precision ``τ``, equal for all entries.
    row_covariances : Tensor or None
        Covariance of each row, over all matrices together, with shape ``(d, p, p)`` and
        ``p = d · number_of_factors``. ``None`` for ``covariance="diagonal"``.
    noise_std : Tensor or None
        Standard deviation of the one-step latent noise with shape ``(d,)``.
    """

    mean: Tensor
    diag_variance: Tensor
    factors: tuple[LaplaceFactorSpec, ...]
    n_data: int
    prior_precision: float
    row_covariances: Tensor | None = None
    noise_std: Tensor | None = None


def _as_data_sequence(sequence: CalibrationSequence | Any) -> list[Data]:
    """Convert a trajectory to a list of ``Data`` snapshots.

    Parameters
    ----------
    sequence : sequence of Data
        Snapshots in time order.

    Returns
    -------
    list of Data
        The snapshots.

    Raises
    ------
    TypeError
        If the trajectory contains something other than ``Data``.
    ValueError
        If the trajectory is empty or contains ``HeteroData``.
    """
    snaps = list(sequence)
    if not snaps:
        msg = "calibration sequences must be non-empty"
        raise ValueError(msg)
    for snap in snaps:
        if isinstance(snap, HeteroData):
            msg = (
                "BayesianKoopmanUQ does not support HeteroData trajectories; "
                "use ConformalKoopmanUQ for hetero intervals"
            )
            raise ValueError(msg)
        if not isinstance(snap, Data):
            msg = (
                "BayesianKoopmanUQ calibration sequences require homogeneous "
                f"Data snapshots, got {type(snap).__name__}"
            )
            raise TypeError(msg)
    return snaps


def _factor_specs(
    koopman: KoopmanOperator | GraphKoopmanOperator,
) -> tuple[LaplaceFactorSpec, ...]:
    """List the operator matrices in the order of the parameter vector.

    Parameters
    ----------
    koopman : KoopmanOperator or GraphKoopmanOperator
        Operator with dense matrices.

    Returns
    -------
    tuple of LaplaceFactorSpec
        Position of each matrix.
    """
    d = int(koopman.latent_dim)
    specs: list[LaplaceFactorSpec] = []
    offset = 0
    if isinstance(koopman, GraphKoopmanOperator):
        names = ["K_self", "K_nbr"]
        if getattr(koopman, "adjacency", None) == "dual_random_walk":
            names.append("K_bwd")
        for name in names:
            specs.append(
                LaplaceFactorSpec(name=name, shape=(d, d), offset=offset, numel=d * d)
            )
            offset += d * d
        return tuple(specs)
    specs.append(LaplaceFactorSpec(name="K", shape=(d, d), offset=0, numel=d * d))
    return tuple(specs)


def _read_factor_vector(
    koopman: KoopmanOperator | GraphKoopmanOperator,
    factors: tuple[LaplaceFactorSpec, ...],
) -> Tensor:
    """Copy the operator matrices into one parameter vector.

    Parameters
    ----------
    koopman : KoopmanOperator or GraphKoopmanOperator
        Operator to read.
    factors : tuple of LaplaceFactorSpec
        Position of each matrix.

    Returns
    -------
    Tensor
        Entries with shape ``(P,)``.

    Raises
    ------
    ValueError
        If an entry of ``factors`` has an unknown name.
    """
    pieces: list[Tensor] = []
    for spec in factors:
        if spec.name == "K":
            assert isinstance(koopman, KoopmanOperator)
            mat = koopman.K.detach()
        elif spec.name == "K_self":
            assert isinstance(koopman, GraphKoopmanOperator)
            mat = koopman.K_self.detach()
        elif spec.name == "K_nbr":
            assert isinstance(koopman, GraphKoopmanOperator)
            mat = koopman.K_nbr.detach()
        elif spec.name == "K_bwd":
            assert isinstance(koopman, GraphKoopmanOperator)
            mat = koopman.K_bwd.detach()
        else:
            msg = f"unknown factor name {spec.name!r}"
            raise ValueError(msg)
        pieces.append(mat.reshape(-1))
    return torch.cat(pieces, dim=0)


def _matrices_from_theta(
    theta: Tensor,
    factors: tuple[LaplaceFactorSpec, ...],
) -> dict[str, Tensor]:
    """Split a parameter vector into the operator matrices.

    Parameters
    ----------
    theta : Tensor
        Entries with shape ``(P,)``.
    factors : tuple of LaplaceFactorSpec
        Position of each matrix.

    Returns
    -------
    dict of str to Tensor
        Matrix for each name.
    """
    out: dict[str, Tensor] = {}
    for spec in factors:
        block = theta[spec.offset : spec.offset + spec.numel]
        out[spec.name] = block.reshape(spec.shape)
    return out


def _apply_theta(
    koopman: KoopmanOperator | GraphKoopmanOperator,
    theta: Tensor,
    factors: tuple[LaplaceFactorSpec, ...],
) -> None:
    """Write a parameter vector into an operator, in place.

    Parameters
    ----------
    koopman : KoopmanOperator or GraphKoopmanOperator
        Operator to change.
    theta : Tensor
        Entries with shape ``(P,)``.
    factors : tuple of LaplaceFactorSpec
        Position of each matrix.
    """
    mats = _matrices_from_theta(theta, factors)
    if isinstance(koopman, GraphKoopmanOperator):
        koopman.set_dense_matrices(
            mats["K_self"],
            mats["K_nbr"],
            k_bwd=mats.get("K_bwd"),
        )
        return
    koopman.set_dense_matrix(mats["K"])


def _control_offset(
    koopman: KoopmanOperator | GraphKoopmanOperator,
    z: Tensor,
    control: Tensor | None,
) -> Tensor:
    """Compute the contribution of the control input to the next state.

    The control matrix ``B`` is taken as fitted and has no uncertainty.

    Parameters
    ----------
    koopman : KoopmanOperator or GraphKoopmanOperator
        Operator with the control matrix.
    z : Tensor
        Latent states with shape ``(N, d)``.
    control : Tensor or None
        Control for this step, or ``None`` without control.

    Returns
    -------
    Tensor
        Contribution with shape ``(N, d)``, zero without control.

    Raises
    ------
    ValueError
        If ``control`` is missing for a model with control inputs or given for one
        without.
    """
    control_dim = int(getattr(koopman, "control_dim", 0) or 0)
    if control_dim == 0:
        if control is not None:
            msg = "control input provided to an uncontrolled operator"
            raise ValueError(msg)
        return torch.zeros_like(z)
    if control is None:
        msg = "control input is required when control_dim > 0"
        raise ValueError(msg)
    # Graph operators keep the control matrix with the self factor.
    owner = (
        koopman._self  # noqa: SLF001
        if isinstance(koopman, GraphKoopmanOperator)
        else koopman
    )
    offset = owner.control_term(control, num_nodes=z.shape[0])
    if offset.ndim == 1:
        return offset.unsqueeze(0).expand_as(z)
    return offset


def _neighbor_term_from_factors(
    koopman: GraphKoopmanOperator,
    z: Tensor,
    edge_index: Tensor,
    edge_weight: Tensor | None,
    k_nbr: Tensor,
    k_bwd: Tensor | None,
) -> Tensor:
    """Compute the neighbor contribution for given operator matrices.

    Parameters
    ----------
    koopman : GraphKoopmanOperator
        Operator that sets the adjacency normalization.
    z : Tensor
        Latent states with shape ``(N, d)``.
    edge_index : Tensor
        Edges with shape ``(2, E)``.
    edge_weight : Tensor or None
        Edge weights with shape ``(E,)``.
    k_nbr : Tensor
        Neighbor matrix, or the forward one for dual random walks.
    k_bwd : Tensor or None
        Backward matrix, used with ``adjacency="dual_random_walk"``.

    Returns
    -------
    Tensor
        Contribution with shape ``(N, d)``.

    Raises
    ------
    ValueError
        If the operator uses both edge directions and ``k_bwd`` is ``None``.
    """
    if koopman.adjacency == "symmetric":
        neighbor = symmetric_normalized_adjacency_matvec(
            edge_index,
            z,
            edge_weight=edge_weight,
            num_nodes=z.shape[0],
        )
        return neighbor @ k_nbr.T

    neighbor_fwd = random_walk_normalized_adjacency_matvec(
        edge_index,
        z,
        edge_weight=edge_weight,
        num_nodes=z.shape[0],
        direction="forward",
    )
    term = neighbor_fwd @ k_nbr.T
    if koopman.adjacency == "random_walk":
        return term
    if k_bwd is None:
        msg = "K_bwd is required for dual_random_walk adjacency"
        raise ValueError(msg)
    neighbor_bwd = random_walk_normalized_adjacency_matvec(
        edge_index,
        z,
        edge_weight=edge_weight,
        num_nodes=z.shape[0],
        direction="backward",
    )
    return term + neighbor_bwd @ k_bwd.T


def _advance_from_theta(
    koopman: KoopmanOperator | GraphKoopmanOperator,
    z: Tensor,
    theta: Tensor,
    factors: tuple[LaplaceFactorSpec, ...],
    *,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
    control: Tensor | None,
) -> Tensor:
    """Advance the latent state with operator matrices given as a vector.

    Parameters
    ----------
    koopman : KoopmanOperator or GraphKoopmanOperator
        Operator that sets adjacency and control.
    z : Tensor
        Latent states with shape ``(N, d)``.
    theta : Tensor
        Entries with shape ``(P,)``. Gradients pass through.
    factors : tuple of LaplaceFactorSpec
        Position of each matrix.
    edge_index : Tensor or None
        Edges, required for graph operators.
    edge_weight : Tensor or None
        Edge weights for ``edge_index``.
    control : Tensor or None
        Control for this step.

    Returns
    -------
    Tensor
        Next latent states with shape ``(N, d)``.

    Raises
    ------
    ValueError
        If ``koopman`` is a graph operator and ``edge_index`` is ``None``.
    """
    mats = _matrices_from_theta(theta, factors)
    if isinstance(koopman, GraphKoopmanOperator):
        if edge_index is None:
            msg = "graph Bayesian UQ requires edge_index for each transition"
            raise ValueError(msg)
        z_next = z @ mats["K_self"].T + _neighbor_term_from_factors(
            koopman,
            z,
            edge_index,
            edge_weight,
            mats["K_nbr"],
            mats.get("K_bwd"),
        )
        return z_next + _control_offset(koopman, z, control)
    z_next = z @ mats["K"].T
    return z_next + _control_offset(koopman, z, control)


def _posterior_sampler(
    posterior: LaplacePosterior,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Callable[[Tensor], Tensor]:
    """Return a function that turns normal vectors into posterior samples.

    Parameters
    ----------
    posterior : LaplacePosterior
        Posterior to sample.
    device : torch.device
        Device of the samples.
    dtype : torch.dtype
        Data type of the samples.

    Returns
    -------
    callable
        Function that maps a standard normal vector with shape ``(P,)`` to a deviation
        from ``posterior.mean`` with the same shape.
    """
    if posterior.row_covariances is None:
        std = posterior.diag_variance.to(device=device, dtype=dtype).sqrt()
        return lambda eps: std * eps
    covariances = posterior.row_covariances
    values, vectors = _linalg.eigh(covariances)
    root = vectors * values.clamp_min(0.0).sqrt().unsqueeze(-2)
    root = root.to(device=device, dtype=dtype)
    rows, width = covariances.shape[0], covariances.shape[1]

    def _draw(eps: Tensor) -> Tensor:
        """Scale and correlate a normal vector.

        Parameters
        ----------
        eps : Tensor
            Standard normal vector with shape ``(P,)``.

        Returns
        -------
        Tensor
            Deviation from the mean with shape ``(P,)``.
        """
        colored = torch.einsum("aij,aj->ai", root, eps.reshape(rows, width))
        return colored.reshape(rows, width // rows, rows).transpose(0, 1).reshape(-1)

    return _draw


def _regressors(
    koopman: KoopmanOperator | GraphKoopmanOperator,
    z: Tensor,
    factors: tuple[LaplaceFactorSpec, ...],
    *,
    edge_index: Tensor | None,
    edge_weight: Tensor | None,
) -> Tensor:
    """Build the regressors ``Φ`` of the one-step model.

    The model is ``z_next = Φ [K_1ᵀ; K_2ᵀ; …]`` plus the control contribution.

    Parameters
    ----------
    koopman : KoopmanOperator or GraphKoopmanOperator
        Operator that sets the adjacency normalization.
    z : Tensor
        Latent states with shape ``(N, d)``.
    factors : tuple of LaplaceFactorSpec
        Position of each matrix. Each contributes ``d`` columns.
    edge_index : Tensor or None
        Edges, required for graph operators.
    edge_weight : Tensor or None
        Edge weights for ``edge_index``.

    Returns
    -------
    Tensor
        Rows with shape ``(N, d · len(factors))``.

    Raises
    ------
    ValueError
        If ``koopman`` is a graph operator and ``edge_index`` is ``None``.
    """
    if not isinstance(koopman, GraphKoopmanOperator):
        return z
    if edge_index is None:
        msg = "graph Bayesian UQ requires edge_index for each transition"
        raise ValueError(msg)
    identity = torch.eye(z.shape[1], dtype=z.dtype, device=z.device)
    zero = torch.zeros_like(identity)
    blocks = [z]
    for spec in factors[1:]:
        forward = spec.name == "K_nbr"
        blocks.append(
            _neighbor_term_from_factors(
                koopman,
                z,
                edge_index,
                edge_weight,
                identity if forward else zero,
                zero if forward else identity,
            )
        )
    return torch.cat(blocks, dim=1)


class BayesianKoopmanUQ:
    """Prediction intervals from the uncertainty of the Koopman operator.

    Call :meth:`fit_posterior` with training or calibration sequences, then
    :meth:`sample_forecast`. The model is not retrained and keeps its operator.

    Parameters
    ----------
    model : GraphKoopmanModel
        Fitted model with a dense per-node or graph operator in discrete time.
    prior_precision : float, optional
        Prior precision ``τ`` of each operator entry. Default is ``1.0``.
    observation_noise : float or None, optional
        Standard deviation ``σ`` of the one-step latent noise. ``None`` (default)
        estimates one value per latent coordinate from the one-step residuals.
    n_samples : int, optional
        Number of operators sampled per forecast. Default is ``32``.
    covariance : {"row_full", "diagonal"}, optional
        ``"row_full"`` (default) keeps correlations between the entries of an operator
        row. ``"diagonal"`` ignores them.

    Notes
    -----
    The intervals are credible intervals under the model and have no guaranteed
    coverage. Check them with :func:`~koopman_graph.uq.empirical_coverage`, or use
    :class:`~koopman_graph.uq.ConformalKoopmanUQ`.

    Two effects make them too narrow. The posterior is centered at the fitted operator,
    so if multi-step training moved it away from the one-step solution, that bias is not
    represented (the noise estimate grows, which compensates in part). Residuals are
    treated as independent across nodes and time, so correlated errors count as more
    information than they contain.

    Heterogeneous, continuous, hypergraph, and Hodge operators, node groups
    (``koopman_orbit_partition``, ``koopman_auto_orbits``, ``koopman_symmetry``), a
    ``koopman_filter_degree`` other than 1, bilinear control, ``n_delays > 1``, and
    parameterizations other than ``"dense"`` are not supported.
    """

    def __init__(
        self,
        model: GraphKoopmanModel,
        *,
        prior_precision: float = 1.0,
        observation_noise: float | None = None,
        n_samples: int = 32,
        covariance: PosteriorCovariance = "row_full",
    ) -> None:
        """Check the model and store the settings.

        Parameters
        ----------
        model : GraphKoopmanModel
            Fitted model with a dense operator.
        prior_precision : float, optional
            Prior precision of each operator entry. Must be positive.
        observation_noise : float or None, optional
            Standard deviation of the one-step latent noise, or ``None`` to estimate it.
        n_samples : int, optional
            Number of operators sampled per forecast, at least 1.
        covariance : {"row_full", "diagonal"}, optional
            Whether to keep correlations between the entries of a row.

        Raises
        ------
        ValueError
            If ``prior_precision`` or ``observation_noise`` is not positive,
            ``n_samples`` is below 1, or ``covariance`` is unknown.
        """
        if prior_precision <= 0.0:
            msg = f"prior_precision must be positive, got {prior_precision}"
            raise ValueError(msg)
        if observation_noise is not None and observation_noise <= 0.0:
            msg = f"observation_noise must be positive, got {observation_noise}"
            raise ValueError(msg)
        if n_samples < 1:
            msg = f"n_samples must be >= 1; got {n_samples}"
            raise ValueError(msg)
        if covariance not in {"row_full", "diagonal"}:
            msg = f"covariance must be 'row_full' or 'diagonal', got {covariance!r}"
            raise ValueError(msg)

        self.model = model
        self.prior_precision = float(prior_precision)
        self.observation_noise = (
            None if observation_noise is None else float(observation_noise)
        )
        self.covariance: PosteriorCovariance = covariance
        self.n_samples = int(n_samples)
        self._posterior: LaplacePosterior | None = None
        self._validate_model()

    def _validate_model(self) -> None:
        """Check that the operator and control mode are supported.

        Raises
        ------
        ValueError
            If the model is heterogeneous, has bilinear control or ``n_delays > 1``,
            predicts its edges in every step (``recursive_training=True``), or
            its operator is not dense, has a filter degree other than 1, or has node
            groups.
        TypeError
            If the operator is not a discrete per-node or graph operator.
        """
        if recursive_training_enabled(self.model):
            msg = (
                "BayesianKoopmanUQ does not support graph_dynamics with "
                "recursive_training=True, where every step predicts its own edges"
            )
            raise ValueError(msg)
        if bool(getattr(self.model, "uses_hetero_koopman", False)):
            msg = (
                "BayesianKoopmanUQ does not support hetero Koopman models; "
                "use ConformalKoopmanUQ for hetero intervals"
            )
            raise ValueError(msg)
        if getattr(self.model, "n_delays", 1) > 1:
            msg = "BayesianKoopmanUQ does not support models with n_delays > 1"
            raise ValueError(msg)
        koopman = self.model.koopman
        control_mode = getattr(self.model, "control_mode", None)
        if control_mode is None:
            control_mode = getattr(koopman, "control_mode", "additive")
        if control_mode == "bilinear":
            msg = (
                "BayesianKoopmanUQ does not support bilinear control_mode; "
                "use additive control or an uncontrolled model"
            )
            raise ValueError(msg)
        if not isinstance(koopman, (KoopmanOperator, GraphKoopmanOperator)):
            msg = (
                "BayesianKoopmanUQ requires a dense discrete KoopmanOperator "
                "or GraphKoopmanOperator (continuous / hypergraph / custom "
                "operators are unsupported); got "
                f"{type(koopman).__name__}"
            )
            raise TypeError(msg)
        if isinstance(koopman, GraphKoopmanOperator) and (
            type(koopman) is not GraphKoopmanOperator
            or koopman.filter_degree != 1
            or koopman.adjacency == "laplacian"
            or _has_node_groups(koopman)
        ):
            msg = (
                "BayesianKoopmanUQ requires a graph operator with one neighbor matrix "
                "per direction, common to all nodes: koopman='graph' with "
                "koopman_filter_degree=1 and without node groups. Use "
                "ConformalKoopmanUQ for the other operators"
            )
            raise ValueError(msg)
        parameterization = getattr(koopman, "parameterization", None)
        if parameterization != "dense":
            msg = (
                "BayesianKoopmanUQ requires parameterization='dense' over "
                "linear factors; got "
                f"{parameterization!r}. Non-dense modes (schur/odo/lyapunov/"
                "dissipative/auxiliary_spectral) are unsupported in v1"
            )
            raise ValueError(msg)

    @property
    def posterior(self) -> LaplacePosterior | None:
        """Result of the last :meth:`fit_posterior`, or ``None`` before it.

        Returns
        -------
        LaplacePosterior or None
            Distribution over the operator entries.
        """
        return self._posterior

    def fit_posterior(
        self,
        calibration_sequences: Sequence[CalibrationSequence],
        *,
        controls: Sequence[Sequence[Tensor] | None] | None = None,
    ) -> LaplacePosterior:
        """Compute the distribution of operators that are consistent with data.

        Encodes the sequences and uses every transition ``(z_t, z_{t+1})``. Row ``a`` of
        the operator gets the covariance ``(τ I + Φᵀ Φ / σ_a²)^{-1}``, so more data and
        less noise both make it narrower.

        Parameters
        ----------
        calibration_sequences : sequence of trajectories
            Sequences of ``Data`` snapshots, each with at least two. They must be
            complete: masks are ignored, with a warning.
        controls : sequence of control sequences or None, optional
            For each sequence, one control per transition (``len(sequence) - 1``).

        Returns
        -------
        LaplacePosterior
            The distribution, also available as :attr:`posterior`.

        Raises
        ------
        ValueError
            If there are no sequences, one is too short or heterogeneous, or the
            controls do not match.
        """
        self._validate_model()
        if not calibration_sequences:
            msg = "calibration_sequences must be non-empty"
            raise ValueError(msg)
        if controls is not None and len(controls) != len(calibration_sequences):
            msg = (
                "controls must align with calibration_sequences; "
                f"got {len(controls)} vs {len(calibration_sequences)}"
            )
            raise ValueError(msg)

        for sequence in calibration_sequences:
            warn_about_ignored_masks(sequence, "fit_posterior")

        koopman = self.model.koopman
        assert isinstance(koopman, (KoopmanOperator, GraphKoopmanOperator))
        factors = _factor_specs(koopman)
        mean = _read_factor_vector(koopman, factors)
        device = mean.device
        dtype = mean.dtype
        latent_dim = int(koopman.latent_dim)
        width = latent_dim * len(factors)
        gram = torch.zeros(width, width, dtype=torch.float64)
        squared_error = torch.zeros(latent_dim, dtype=torch.float64)
        squared_signal = torch.zeros(latent_dim, dtype=torch.float64)
        n_rows = 0
        n_data = 0

        was_training = self.model.training
        self.model.eval()
        try:
            for seq_idx, sequence in enumerate(calibration_sequences):
                snaps = _as_data_sequence(sequence)
                if snaps and snaps[0].x.device != device:
                    snaps = [snapshot_to_device(snap, device) for snap in snaps]
                if len(snaps) < 2:
                    msg = (
                        "each calibration sequence must contain at least two "
                        f"snapshots; got length {len(snaps)}"
                    )
                    raise ValueError(msg)
                seq_controls = None if controls is None else controls[seq_idx]
                if seq_controls is not None and len(seq_controls) != len(snaps) - 1:
                    msg = (
                        "controls[i] must have length len(sequence) - 1; "
                        f"got {len(seq_controls)} vs {len(snaps) - 1}"
                    )
                    raise ValueError(msg)

                graphs: Sequence[Data] = snaps
                if self.model.learns_pairwise_topology:
                    with torch.no_grad():
                        graphs = use_learned_graph(  # type: ignore[assignment]
                            self.model,
                            GraphSnapshotSequence(snaps, allow_dynamic_topology=True),
                        )
                for t in range(len(snaps) - 1):
                    z0 = self.model.encode(snaps[t]).detach()
                    z1 = self.model.encode(snaps[t + 1]).detach()
                    # Use the graph after the step, as in training and forecasts.
                    edge_index = graphs[t + 1].edge_index
                    edge_weight = getattr(graphs[t + 1], "edge_weight", None)
                    control = None if seq_controls is None else seq_controls[t]
                    if control is not None:
                        control = control.to(device=device, dtype=dtype)

                    source = z0.to(device=device, dtype=dtype)
                    target = z1.to(device=device, dtype=dtype)
                    pred = _advance_from_theta(
                        koopman,
                        source,
                        mean,
                        factors,
                        edge_index=edge_index,
                        edge_weight=edge_weight,
                        control=control,
                    )
                    rows = _regressors(
                        koopman,
                        source,
                        factors,
                        edge_index=edge_index,
                        edge_weight=edge_weight,
                    )
                    design = rows.detach().cpu().to(dtype=torch.float64)
                    residual = (target - pred).detach().cpu().to(dtype=torch.float64)
                    gram += design.T @ design
                    squared_error += residual.square().sum(dim=0)
                    squared_signal += target.detach().cpu().double().square().sum(dim=0)
                    n_rows += design.shape[0]
                    n_data += 1
        finally:
            self.model.train(was_training)

        if n_data < 1:
            msg = "fit_posterior collected no transition pairs"
            raise ValueError(msg)

        if self.observation_noise is None:
            residual_dof = max(n_rows - width, 1)
            floor = _NOISE_FLOOR * squared_signal / n_rows + torch.finfo(dtype).tiny
            noise_variance = torch.maximum(squared_error / residual_dof, floor)
        else:
            noise_variance = torch.full(
                (latent_dim,), self.observation_noise**2, dtype=torch.float64
            )
        precision = self.prior_precision * torch.eye(
            width, dtype=torch.float64
        ) + gram / noise_variance.reshape(-1, 1, 1)
        row_covariances: Tensor | None = None
        if self.covariance == "row_full":
            row_covariances = torch.linalg.inv(precision)
            row_covariances = 0.5 * (row_covariances + row_covariances.mT)
            marginal = torch.diagonal(row_covariances, dim1=-2, dim2=-1)
        else:
            marginal = 1.0 / torch.diagonal(precision, dim1=-2, dim2=-1)
        # (row, factor * column) -> matrices flattened row by row.
        diag_variance = (
            marginal.reshape(latent_dim, len(factors), latent_dim)
            .transpose(0, 1)
            .reshape(-1)
        )
        posterior = LaplacePosterior(
            mean=mean.detach().clone(),
            diag_variance=diag_variance.to(device=device, dtype=dtype),
            factors=factors,
            n_data=n_data,
            prior_precision=self.prior_precision,
            row_covariances=row_covariances,
            noise_std=noise_variance.sqrt().to(device=device, dtype=dtype),
        )
        self._posterior = posterior
        return posterior

    def sample_forecast(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        *args: Any,
        level: float = 0.9,
        n_samples: int | None = None,
        generator: torch.Generator | None = None,
        compose_latent_gaussian: bool = False,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        topology_policy: str = "auto",
        **kwargs: Any,
    ) -> PredictionInterval:
        """Forecast with sampled operators and return the spread as an interval.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of forecast steps, at least 1.
        *args, **kwargs
            Not used. Any value raises ``TypeError``.
        level : float, optional
            Requested probability in ``(0, 1)``. Default is ``0.9``.
        n_samples : int or None, optional
            Number of operators to sample. ``None`` (default) uses :attr:`n_samples`.
        generator : torch.Generator or None, optional
            Random generator for the samples.
        compose_latent_gaussian : bool, optional
            Add latent noise with the posterior's ``noise_std`` before decoding. The
            noise is added at each step separately and does not accumulate, so intervals
            for several steps still understate process noise. With ``False`` (default)
            the interval covers only the uncertainty of the operator, not the noise of
            new observations.
        edge_index, edge_weight, controls, future_topologies, history
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`.
        topology_policy : {"auto", "recursive", "hold_last"}, optional
            As for :meth:`~koopman_graph.model.GraphKoopmanModel.predict`. Default is
            ``"auto"``.

        Returns
        -------
        PredictionInterval
            Mean, lower, and upper snapshots for each step. ``n_members`` is the number
            of sampled operators.

        Raises
        ------
        ValueError
            If :meth:`fit_posterior` was not called, an argument is out of range, or
            ``initial_graph`` is heterogeneous.
        TypeError
            If unknown arguments are passed.
        """
        if args:
            msg = (
                "BayesianKoopmanUQ.sample_forecast takes no positional args after steps"
            )
            raise TypeError(msg)
        if kwargs:
            msg = "unexpected keyword arguments for sample_forecast: " + ", ".join(
                sorted(kwargs)
            )
            raise TypeError(msg)
        if isinstance(initial_graph, HeteroData):
            msg = (
                "BayesianKoopmanUQ does not support HeteroData origins; "
                "use ConformalKoopmanUQ for hetero intervals"
            )
            raise ValueError(msg)
        if steps < 1:
            msg = f"steps must be >= 1, got {steps}"
            raise ValueError(msg)
        if self._posterior is None:
            msg = "call fit_posterior before sample_forecast"
            raise ValueError(msg)

        n_draw = self.n_samples if n_samples is None else int(n_samples)
        if n_draw < 1:
            msg = f"n_samples must be >= 1; got {n_draw}"
            raise ValueError(msg)

        lower_q, upper_q = quantile_levels(level)
        posterior = self._posterior
        koopman = self.model.koopman
        assert isinstance(koopman, (KoopmanOperator, GraphKoopmanOperator))

        validate_controls(
            control_dim=int(getattr(self.model, "control_dim", 0) or 0),
            controls=controls,
            steps=steps,
        )

        initial_graph, edge_index, edge_weight, controls, future_topologies, history = (
            self.model._on_model_device(
                initial_graph,
                edge_index,
                edge_weight,
                controls,
                future_topologies,
                history,
            )
        )
        map_theta = _read_factor_vector(koopman, posterior.factors)
        device = map_theta.device
        dtype = map_theta.dtype
        mean = posterior.mean.to(device=device, dtype=dtype)
        draw_offset = _posterior_sampler(posterior, device=device, dtype=dtype)

        was_training = self.model.training
        self.model.eval()
        member_features: list[list[Tensor]] = []
        init_edge: Tensor
        init_weight: Tensor | None
        try:
            with torch.no_grad():
                z0, init_edge, init_weight = self.model.encode_rollout_origin(
                    initial_graph,
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                    history=history,
                )
                hyperedge_index = (
                    snapshot_hyperedge_index(initial_graph)
                    if isinstance(initial_graph, Data)
                    else None
                )
                hyperedge_weight = (
                    snapshot_hyperedge_weight(initial_graph)
                    if isinstance(initial_graph, Data)
                    else None
                )
                topology_at = resolve_rollout_topology_at(
                    self.model,
                    init_edge,
                    init_weight,
                    future_topologies,
                    topology_policy,
                )
                control_at = None if controls is None else (lambda step: controls[step])

                for _ in range(n_draw):
                    eps = torch.randn(
                        mean.shape,
                        dtype=dtype,
                        device=device,
                        generator=generator,
                    )
                    theta = mean + draw_offset(eps)
                    _apply_theta(koopman, theta, posterior.factors)
                    if compose_latent_gaussian:
                        snaps = self._rollout_with_decode_noise(
                            z0,
                            steps=steps,
                            topology_at=topology_at,
                            control_at=control_at,
                            noise_std=self._decode_noise_std(posterior),
                            generator=generator,
                        )
                    else:
                        rollout = autoregressive_latent_rollout(
                            self.model.koopman,
                            self.model.decoder,
                            z0,
                            steps=steps,
                            topology_at=topology_at,
                            control_at=control_at,
                            default_delta_t=self.model.time_step,
                            hyperedge_index=hyperedge_index,
                            hyperedge_weight=hyperedge_weight,
                        )
                        snaps = pack_rollout_snapshots(rollout)
                    member_features.append([snap.x for snap in snaps])
        finally:
            _apply_theta(koopman, map_theta, posterior.factors)
            self.model.train(was_training)

        topology_at = hold_last_topology_at(
            init_edge,
            init_weight,
            future_topologies,
        )
        mean_snaps: list[Data] = []
        lower_snaps: list[Data] = []
        upper_snaps: list[Data] = []
        for step in range(steps):
            stacked = torch.stack(
                [features[step] for features in member_features],
                dim=0,
            )
            edge_t, weight_t = topology_at(step)
            template = Data(x=stacked.mean(dim=0), edge_index=edge_t)
            if weight_t is not None:
                template.edge_weight = weight_t
            mean_x = stacked.mean(dim=0)
            if stacked.shape[0] == 1:
                lower_x = mean_x.clone()
                upper_x = mean_x.clone()
            else:
                q = torch.tensor(
                    [lower_q, upper_q],
                    device=stacked.device,
                    dtype=torch.float32,
                )
                bounds = torch.quantile(stacked.float(), q, dim=0).to(
                    dtype=stacked.dtype
                )
                lower_x = bounds[0]
                upper_x = bounds[1]
            mean_snaps.append(snapshot_with_features(template, mean_x))
            lower_snaps.append(snapshot_with_features(template, lower_x))
            upper_snaps.append(snapshot_with_features(template, upper_x))

        return PredictionInterval(
            mean=mean_snaps,
            lower=lower_snaps,
            upper=upper_snaps,
            level=level,
            n_members=n_draw,
        )

    def _decode_noise_std(self, posterior: LaplacePosterior) -> Tensor | float:
        """Return the standard deviation of the latent noise added in forecasts.

        Parameters
        ----------
        posterior : LaplacePosterior
            Posterior in use.

        Returns
        -------
        Tensor or float
            One value per latent coordinate, or the value given by the user if the
            posterior has none.

        Raises
        ------
        ValueError
            If neither ``posterior`` nor the object holds a noise level.
        """
        if posterior.noise_std is not None:
            return posterior.noise_std
        if self.observation_noise is not None:
            return self.observation_noise
        msg = "the posterior has no noise_std; call fit_posterior or set one"
        raise ValueError(msg)

    def _rollout_with_decode_noise(
        self,
        z0: Tensor,
        *,
        steps: int,
        topology_at: Any,
        control_at: Any,
        noise_std: Tensor | float,
        generator: torch.Generator | None,
    ) -> list[Data]:
        """Forecast and add latent noise before decoding each step.

        Parameters
        ----------
        z0 : Tensor
            Encoded starting state with shape ``(N, d)``.
        steps : int
            Number of forecast steps.
        topology_at : callable
            Function that returns the graph of each step.
        control_at : callable or None
            Function that returns the control of each step.
        noise_std : Tensor or float
            Standard deviation of the noise, per latent coordinate or shared.
        generator : torch.Generator or None
            Random generator for the noise.

        Returns
        -------
        list of Data
            Decoded snapshots, one per step.
        """
        snaps: list[Data] = []
        latent = z0
        for step in range(steps):
            edge_t, weight_t = call_topology_at(topology_at, step, latent)
            control = None if control_at is None else control_at(step)
            latent = propagate_latent(
                self.model.koopman,
                latent,
                control=control,
                default_delta_t=self.model.time_step,
                edge_index=edge_t,
                edge_weight=weight_t,
            )
            noise = noise_std * torch.randn(
                latent.shape,
                dtype=latent.dtype,
                device=latent.device,
                generator=generator,
            )
            pred = self.model.decoder(latent + noise, edge_t, weight_t)
            fields: dict[str, Tensor] = {"x": pred, "edge_index": edge_t}
            if weight_t is not None:
                fields["edge_weight"] = weight_t
            snaps.append(Data(**fields))
        return snaps

    def predict_interval(
        self,
        initial_graph: Tensor | Data,
        steps: int,
        *args: Any,
        level: float = 0.9,
        n_samples: int | None = None,
        generator: torch.Generator | None = None,
        compose_latent_gaussian: bool = False,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
        controls: Sequence[Tensor] | None = None,
        future_topologies: Sequence[Data] | None = None,
        history: Sequence[Data] | None = None,
        **kwargs: Any,
    ) -> PredictionInterval:
        """Return the interval of :meth:`sample_forecast`.

        Parameters
        ----------
        initial_graph : Tensor or Data
            Snapshot from which the forecast starts.
        steps : int
            Number of forecast steps.
        *args, **kwargs
            Passed to :meth:`sample_forecast`.
        level, n_samples, generator, compose_latent_gaussian
            See :meth:`sample_forecast`.
        edge_index, edge_weight, controls, future_topologies, history
            See :meth:`sample_forecast`.

        Returns
        -------
        PredictionInterval
            Mean, lower, and upper snapshots for each step.
        """
        return self.sample_forecast(
            initial_graph,
            steps,
            *args,
            level=level,
            n_samples=n_samples,
            generator=generator,
            compose_latent_gaussian=compose_latent_gaussian,
            edge_index=edge_index,
            edge_weight=edge_weight,
            controls=controls,
            future_topologies=future_topologies,
            history=history,
            **kwargs,
        )
