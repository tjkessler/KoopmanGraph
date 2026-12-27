"""Lift and read-out of the least-squares graph model, and names for its terms."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import torch
from torch import Tensor, nn

GraphDictionary = Literal["linear", "affine", "quadratic"] | Callable[[Tensor], Tensor]

#: Dictionaries that can be named, and whether their last function is the constant.
NAMED_DICTIONARIES = {"linear": False, "affine": True, "quadratic": True}


def quadratic_terms(states: Tensor) -> Tensor:
    """Return every product ``x_i x_j`` with ``i <= j`` along the last axis.

    Parameters
    ----------
    states : Tensor
        Values with shape ``(..., C)``.

    Returns
    -------
    Tensor
        Products with shape ``(..., C (C + 1) / 2)``.
    """
    rows, cols = torch.triu_indices(states.shape[-1], states.shape[-1])
    return states[..., rows] * states[..., cols]


class DictionaryLift(nn.Module):
    """Evaluate a dictionary of functions on the state of each node.

    Parameters
    ----------
    dictionary : {"linear", "affine", "quadratic"} or callable
        The functions.
    delays : int
        Number of readings in a node state.
    """

    def __init__(self, dictionary: GraphDictionary, delays: int) -> None:
        """Store the settings.

        Parameters
        ----------
        dictionary : {"linear", "affine", "quadratic"} or callable
            The functions.
        delays : int
            Number of readings in a node state.
        """
        super().__init__()
        self.dictionary = dictionary
        self.delays = delays

    @property
    def has_constant(self) -> bool:
        """Return whether the last function is known to be the constant one.

        Returns
        -------
        bool
            ``True`` for ``"affine"`` and ``"quadratic"``.
        """
        return isinstance(self.dictionary, str) and NAMED_DICTIONARIES[self.dictionary]

    def sources(self, channels: int, width: int) -> tuple[Tensor, Tensor]:
        """Tell where each observable comes from.

        Parameters
        ----------
        channels : int
            Number of measured channels.
        width : int
            Number of observables.

        Returns
        -------
        tuple of Tensor
            Boolean masks with shape ``(width,)``. The first marks the newest reading.
            The second marks observables that are only stored: older readings, functions
            of them, and the constant. Functions of a callable do not count as stored.
        """
        states = channels * self.delays
        reading = torch.arange(width) < channels
        newest = torch.ones(width, dtype=torch.bool)
        newest[channels:states] = False
        if self.dictionary == "quadratic":
            rows, _ = torch.triu_indices(states, states)
            newest[states : states + len(rows)] = rows < channels
        if self.has_constant:
            newest[-1] = False
        return reading, ~newest

    def noise_variances(self, states: Tensor, variance: float | Tensor) -> Tensor:
        """Return how uncertain the noise of the readings makes each observable.

        Parameters
        ----------
        states : Tensor
            Readings with shape ``(N, F)``.
        variance : float or Tensor
            Variance of the noise of each channel, with shape ``(F,)``, or one for all.

        Returns
        -------
        Tensor
            Variances with shape ``(N, d)``, at least the smallest one of a reading.
            They are exact for polynomials up to the second degree: a square of a large
            reading is much less certain than the reading. Noisy values at which a
            function is not defined do not count.
        """
        channels = states.shape[1]
        variance = torch.as_tensor(variance).to(states).expand(channels)
        center = self.lift(states)
        mean = torch.zeros_like(center)
        square = torch.zeros_like(center)
        # Average over the noise with the points of a rule that is exact up to the
        # fifth degree (Stroud 1971): along each axis, and along each diagonal.
        axis = (4.0 - channels) / (2.0 * (channels + 2) ** 2)
        identity = torch.eye(channels, dtype=states.dtype, device=states.device)
        points = [
            (axis, sign * math.sqrt(channels + 2) * identity[i])
            for i in range(channels)
            for sign in (1.0, -1.0)
        ]
        points += [
            (
                1.0 / (channels + 2) ** 2,
                math.sqrt(0.5 * (channels + 2)) * (a * identity[i] + b * identity[j]),
            )
            for i in range(channels)
            for j in range(i)
            for a in (1.0, -1.0)
            for b in (1.0, -1.0)
        ]
        for weight, point in points:
            moved = self.lift(states + variance.sqrt() * point) - center
            # A logarithm, for example, is not defined on the other side of zero.
            moved = torch.where(torch.isfinite(moved), moved, 0.0)
            mean = mean + weight * moved
            square = square + weight * moved.square()
        least = variance.min().expand(center.shape[-1]).clone()
        least[:channels] = variance
        return torch.maximum(square - mean.square(), least)

    def lift(self, states: Tensor) -> Tensor:
        """Evaluate the dictionary on node states.

        Parameters
        ----------
        states : Tensor
            Stacked readings with shape ``(..., delays * F)``, newest first.

        Returns
        -------
        Tensor
            Observables whose leading channels are ``states``.

        Raises
        ------
        ValueError
            If a callable dictionary does not start with the state.
        """
        if callable(self.dictionary):
            lifted = self.dictionary(states)
            width = states.shape[-1]
            if lifted.shape[-1] < width or not torch.equal(lifted[..., :width], states):
                msg = (
                    "a callable dictionary must return the state in its first channels"
                )
                raise ValueError(msg)
            return lifted
        if self.dictionary == "linear":
            return states
        parts = [states]
        if self.dictionary == "quadratic":
            parts.append(quadratic_terms(states))
        parts.append(torch.ones_like(states[..., :1]))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Lift one reading per node, or a window of readings.

        Parameters
        ----------
        x : Tensor
            Readings with shape ``(N, F)``, or ``(L, N, F)`` with the oldest first. The
            first reading is repeated if there are fewer than ``delays``.
        edge_index, edge_weight : Tensor or None, optional
            Ignored. The dictionary looks at one node at a time.

        Returns
        -------
        Tensor
            Observables with shape ``(N, d)`` in double precision.
        """
        del edge_index, edge_weight
        window = x.unsqueeze(0) if x.ndim == 2 else x
        window = window.double()[-self.delays :]
        padding = [window[:1]] * (self.delays - window.shape[0])
        window = torch.cat([*padding, window])
        return self.lift(torch.cat(list(window.flip(0)), dim=-1))


class StateReadOut(nn.Module):
    """Return the newest reading contained in the observables.

    Parameters
    ----------
    out_channels : int
        Number of measured channels.
    """

    def __init__(self, out_channels: int) -> None:
        """Store the number of channels.

        Parameters
        ----------
        out_channels : int
            Number of measured channels.
        """
        super().__init__()
        self.out_channels = out_channels

    def forward(
        self,
        z: Tensor,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Select the first channels.

        Parameters
        ----------
        z : Tensor
            Observables with shape ``(..., d)``.
        edge_index, edge_weight : Tensor or None, optional
            Ignored.

        Returns
        -------
        Tensor
            Readings with shape ``(..., out_channels)``.
        """
        del edge_index, edge_weight
        return z[..., : self.out_channels]


def term_names(
    dictionary: GraphDictionary, features: Sequence[str], delays: int, width: int
) -> list[str]:
    """Name every observable of a dictionary.

    Parameters
    ----------
    dictionary : {"linear", "affine", "quadratic"} or callable
        The functions.
    features : sequence of str
        Names of the measured channels.
    delays : int
        Number of readings in a node state.
    width : int
        Number of observables.

    Returns
    -------
    list of str
        Names such as ``"speed"``, ``"speed[-1]"`` for the reading one step earlier,
        ``"angle*speed"``, and ``"1"``. Functions of a callable are ``"f0"``, ``"f1"``,
        and so on.
    """
    names = [
        name if lag == 0 else f"{name}[-{lag}]"
        for lag in range(delays)
        for name in features
    ]
    if callable(dictionary):
        return names + [f"f{index}" for index in range(width - len(names))]
    if dictionary == "quadratic":
        rows, cols = torch.triu_indices(len(names), len(names)).tolist()
        names = names + [
            f"{names[i]}*{names[j]}" for i, j in zip(rows, cols, strict=True)
        ]
    if NAMED_DICTIONARIES[dictionary]:
        names = [*names, "1"]
    return names


def check_names(names: Sequence[str] | None, count: int, kind: str) -> list[str]:
    """Return one distinct name per channel.

    Parameters
    ----------
    names : sequence of str or None
        Names given by the user, or ``None`` for ``x0``, ``x1``, and so on.
    count : int
        Number of channels.
    kind : str
        ``"feature"`` or ``"input"``.

    Returns
    -------
    list of str
        The names.

    Raises
    ------
    ValueError
        If the number of names is wrong or a name occurs twice.
    """
    if names is None:
        letter = "x" if kind == "feature" else "u"
        return [f"{letter}{index}" for index in range(count)]
    if isinstance(names, str) or len(names) != count:
        given = 1 if isinstance(names, str) else len(names)
        msg = f"expected {count} {kind}_names, got {given}"
        raise ValueError(msg)
    if len(set(names)) != count:
        msg = f"{kind}_names must be distinct, got {list(names)}"
        raise ValueError(msg)
    return [str(name) for name in names]
