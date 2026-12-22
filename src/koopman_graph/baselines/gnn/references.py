"""Closed-form reference forecasts for spatiotemporal benchmarks.

A learned forecaster has skill only if it beats these rows on the same split.
They cost seconds, use nothing but the training slice, and on five-minute
traffic data the first one is often hard to beat at short horizons.

``hold_last``
    Repeat the last observed reading.
``damped_persistence``
    Shrink the last reading toward the node's training mean with one
    least-squares coefficient per horizon.
``historical_average``
    Training mean of the target phase within ``season_length`` (for example
    time of week), or the per-node training mean without a season.
``linear_graph_filter``
    One ridge regression per horizon, shared by all nodes, on the last
    ``history_len`` readings of a node and of its random-walk neighborhoods.
    With a season it also sees the historical average at the origin and at the
    target.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

REFERENCE_NAMES: tuple[str, ...] = (
    "hold_last",
    "damped_persistence",
    "historical_average",
    "linear_graph_filter",
)
_FIT_CHUNK = 128


@dataclass(frozen=True)
class ReferenceInputs:
    """Series and graph that every reference forecast uses.

    Attributes
    ----------
    train : Tensor
        Training features ``(T_train, N, C)``, double precision, with missing
        readings already filled causally.
    train_mask : Tensor
        Observed training readings ``(T_train, N)``.
    test : Tensor
        Test features ``(T_test, N, C)``, filled causally.
    origins : Tensor
        Forecast origins (indices into ``test``).
    transitions : tuple of Tensor
        Sparse random-walk operators ``(N, N)``, one per edge direction.
    """

    train: Tensor
    train_mask: Tensor
    test: Tensor
    origins: Tensor
    transitions: tuple[Tensor, ...]


def random_walk_transitions(
    edge_index: Tensor,
    edge_weight: Tensor | None,
    num_nodes: int,
) -> tuple[Tensor, ...]:
    """Return the averages over neighbors, along and against the edges.

    Parameters
    ----------
    edge_index : Tensor
        COO connectivity ``(2, E)``.
    edge_weight : Tensor or None
        Optional edge weights.
    num_nodes : int
        Number of nodes.

    Returns
    -------
    tuple of Tensor
        Sparse operators: the average over in-neighbors and, for a directed
        graph, the average over out-neighbors. Isolated nodes get zero rows.
    """
    weight = (
        torch.ones(edge_index.shape[1], dtype=torch.float64)
        if edge_weight is None
        else edge_weight.detach().cpu().double()
    )
    source, target = edge_index.detach().cpu()
    operators = []
    for rows, columns in ((target, source), (source, target)):
        degree = torch.zeros(num_nodes, dtype=torch.float64).index_add_(0, rows, weight)
        values = weight / degree.clamp_min(1e-12)[rows]
        operators.append(
            torch.sparse_coo_tensor(
                torch.stack([rows, columns]),
                values,
                (num_nodes, num_nodes),
                check_invariants=False,
            ).coalesce()
        )
    forward, backward = operators
    symmetric = torch.equal(forward.indices(), backward.indices()) and torch.allclose(
        forward.values(), backward.values()
    )
    return (forward,) if symmetric else (forward, backward)


def _phase_means(
    train: Tensor,
    mask: Tensor,
    season_length: int,
) -> Tensor:
    """Average training readings by phase within the season.

    Parameters
    ----------
    train : Tensor
        Training features ``(T, N, C)``.
    mask : Tensor
        Observed readings ``(T, N)``.
    season_length : int
        Season length in steps; ``1`` gives the per-node training mean.

    Returns
    -------
    Tensor
        Means ``(season_length, N, C)``. Unobserved phases fall back to the
        node mean, unobserved nodes to the network mean.
    """
    weight = mask.to(train).unsqueeze(-1)
    phase = torch.arange(train.shape[0]) % season_length
    shape = (season_length, *train.shape[1:])
    total = train.new_zeros(shape).index_add_(0, phase, train * weight)
    count = train.new_zeros((season_length, train.shape[1], 1)).index_add_(
        0, phase, weight
    )
    network = (train * weight).sum(dim=(0, 1)) / weight.sum().clamp_min(1.0)
    node_count = weight.sum(dim=0)
    node = (train * weight).sum(dim=0) / node_count.clamp_min(1.0)
    node = torch.where(node_count > 0, node, network)
    return torch.where(count > 0, total / count.clamp_min(1.0), node)


def damped_persistence(inputs: ReferenceInputs, horizon: int) -> Tensor:
    """Forecast by pulling the last reading toward the training mean.

    Parameters
    ----------
    inputs : ReferenceInputs
        Shared series and origins.
    horizon : int
        Forecast step.

    Returns
    -------
    Tensor
        Forecasts ``(num_origins, N, C)``.
    """
    mean = _phase_means(inputs.train, inputs.train_mask, 1)[0]
    deviation = inputs.train - mean
    damping = torch.zeros(inputs.train.shape[-1], dtype=torch.float64)
    if horizon < inputs.train.shape[0]:
        past, future = deviation[:-horizon], deviation[horizon:]
        both = inputs.train_mask[:-horizon] & inputs.train_mask[horizon:]
        weight = both.to(past).unsqueeze(-1)
        energy = (past**2 * weight).sum(dim=(0, 1))
        damping = (past * future * weight).sum(dim=(0, 1)) / energy.clamp_min(1e-12)
    return mean + damping * (inputs.test[inputs.origins] - mean)


def historical_average(
    inputs: ReferenceInputs,
    horizon: int,
    *,
    season_length: int,
    test_offset: int,
) -> Tensor:
    """Forecast the training average for the same time of day or week.

    Parameters
    ----------
    inputs : ReferenceInputs
        Shared series and origins.
    horizon : int
        Forecast step.
    season_length : int
        Season length in steps.
    test_offset : int
        Steps from the first training frame to the first test frame.

    Returns
    -------
    Tensor
        Forecasts ``(num_origins, N, C)``.
    """
    means = _phase_means(inputs.train, inputs.train_mask, season_length)
    return means[(inputs.origins + test_offset + horizon) % season_length]


class LinearGraphFilter:
    """Ridge regression on past readings of a node and its neighbors.

    Parameters
    ----------
    inputs : ReferenceInputs
        Shared series and origins.
    history_len : int
        Number of lags, including the origin.
    num_hops : int
        Neighborhood hops per edge direction.
    ridge : float
        Ridge penalty on the summed squared error of standardized values.
    season_length : int
        Season length in steps; ``1`` disables the seasonal regressors.
    test_offset : int
        Steps from the first training frame to the first test frame.
    """

    def __init__(
        self,
        inputs: ReferenceInputs,
        *,
        history_len: int,
        num_hops: int,
        ridge: float,
        season_length: int,
        test_offset: int,
    ) -> None:
        """Standardize the series and precompute neighborhood averages.

        Parameters
        ----------
        inputs, history_len, num_hops, ridge, season_length, test_offset
            See the class documentation.
        """
        self.inputs = inputs
        self.history_len = history_len
        self.ridge = ridge
        self.season_length = season_length
        self.test_offset = test_offset
        weight = inputs.train_mask.to(inputs.train).unsqueeze(-1)
        count = weight.sum().clamp_min(1.0)
        self._mean = (inputs.train * weight).sum(dim=(0, 1)) / count
        variance = ((inputs.train - self._mean) ** 2 * weight).sum(dim=(0, 1)) / count
        self._std = variance.sqrt().clamp_min(1e-12)
        self._train = self._hop_stack((inputs.train - self._mean) / self._std, num_hops)
        self._test = self._hop_stack((inputs.test - self._mean) / self._std, num_hops)
        means = _phase_means(inputs.train, inputs.train_mask, season_length)
        self._season = (means - self._mean) / self._std

    def _hop_stack(self, values: Tensor, num_hops: int) -> Tensor:
        """Stack a series with its neighborhood averages.

        Parameters
        ----------
        values : Tensor
            Standardized series ``(T, N, C)``.
        num_hops : int
            Hops per edge direction.

        Returns
        -------
        Tensor
            Hop features ``(T, N, C, 1 + directions * num_hops)``.
        """
        steps, nodes, channels = values.shape
        flat = values.permute(1, 0, 2).reshape(nodes, -1)
        stack = [flat]
        for operator in self.inputs.transitions:
            current = flat
            for _ in range(num_hops):
                current = torch.sparse.mm(operator, current)
                stack.append(current)
        stacked = torch.stack(stack, dim=-1).reshape(nodes, steps, channels, -1)
        return stacked.permute(1, 0, 2, 3)

    def _design(self, hops: Tensor, origins: Tensor, offset: int, step: int) -> Tensor:
        """Build regression features at the given origins.

        Parameters
        ----------
        hops : Tensor
            Output of :meth:`_hop_stack`.
        origins : Tensor
            Forecast origins; early lags repeat the first frame.
        offset : int
            Steps from the first training frame to the first frame of ``hops``.
        step : int
            Forecast step.

        Returns
        -------
        Tensor
            Features ``(num_origins, N, C, F)`` with a trailing intercept.
        """
        lags = [hops[(origins - lag).clamp_min(0)] for lag in range(self.history_len)]
        columns = [torch.cat(lags, dim=-1)]
        if self.season_length > 1:
            phase = origins + offset
            for shift in (0, step):
                seasonal = self._season[(phase + shift) % self.season_length]
                columns.append(seasonal.unsqueeze(-1))
        columns.append(torch.ones_like(columns[0][..., :1]))
        return torch.cat(columns, dim=-1)

    def predict(self, horizon: int) -> Tensor:
        """Fit the regression for one horizon and forecast every test origin.

        Parameters
        ----------
        horizon : int
            Forecast step.

        Returns
        -------
        Tensor
            Forecasts ``(num_origins, N, C)`` in the units of the inputs.

        Raises
        ------
        ValueError
            If the training slice has no window for this horizon.
        """
        first, last = self.history_len - 1, self._train.shape[0] - horizon
        if last <= first:
            msg = (
                f"training slice of {self._train.shape[0]} steps is too short for "
                f"history_len={self.history_len} and horizon={horizon}"
            )
            raise ValueError(msg)
        channels = self._train.shape[2]
        gram: Tensor | None = None
        moment: Tensor | None = None
        for origins in torch.arange(first, last).split(_FIT_CHUNK):
            design = self._design(self._train, origins, 0, horizon)
            weight = self.inputs.train_mask[origins + horizon].to(design)
            target = self._train[origins + horizon][..., 0]
            size = design.shape[-1]
            if gram is None or moment is None:
                gram = design.new_zeros((channels, size, size))
                moment = design.new_zeros((channels, size))
            for channel in range(channels):
                block = design[:, :, channel].reshape(-1, size)
                scaled = block * weight.reshape(-1, 1)
                gram[channel] += scaled.T @ block
                moment[channel] += scaled.T @ target[:, :, channel].reshape(-1)
        assert gram is not None and moment is not None
        penalty = self.ridge * torch.eye(gram.shape[-1], dtype=gram.dtype)
        penalty[-1, -1] = 1e-9  # the intercept is not shrunk
        coefficients = torch.linalg.solve(gram + penalty, moment.unsqueeze(-1))[..., 0]
        forecasts = [
            torch.einsum(
                "oncf,cf->onc",
                self._design(self._test, origins, self.test_offset, horizon),
                coefficients,
            )
            for origins in self.inputs.origins.split(_FIT_CHUNK)
        ]
        return torch.cat(forecasts) * self._std + self._mean


__all__ = [
    "LinearGraphFilter",
    "REFERENCE_NAMES",
    "ReferenceInputs",
    "damped_persistence",
    "historical_average",
    "random_walk_transitions",
]
