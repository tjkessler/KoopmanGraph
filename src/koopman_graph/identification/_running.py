"""Least-squares problems that are read piece by piece.

The rows of a regression can need many times the memory of the readings. A fit only
depends on inner products of the columns, on the movement of every regressor, and on a
few means. This module collects those from one piece of the data after the other.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from koopman_graph.identification.graph_operator import (
    GraphRegression,
    RowBlock,
    typical_size,
)

__all__ = ["DesignSummary", "Moments", "RunningRegression", "summarize_design"]


class Moments:
    """Count, mean, and squared deviations of the rows of several groups.

    Parameters
    ----------
    groups : int
        Number of groups.
    width : int
        Number of columns.
    """

    def __init__(self, groups: int, width: int) -> None:
        """Start without any row.

        Parameters
        ----------
        groups : int
            Number of groups.
        width : int
            Number of columns.
        """
        self.count = torch.zeros(groups, 1, dtype=torch.float64)
        self.mean = torch.zeros(groups, width, dtype=torch.float64)
        self.squares = torch.zeros(groups, width, dtype=torch.float64)

    def add(self, values: Tensor, group: Tensor) -> None:
        """Include further rows.

        Means are updated by their change, so a small movement around a large level
        keeps its digits, which a sum of squares would lose.

        Parameters
        ----------
        values : Tensor
            Rows with shape ``(M, width)``.
        group : Tensor
            Group of each row.
        """
        count = torch.zeros_like(self.count)
        count.index_add_(0, group, torch.ones(len(values), 1, dtype=torch.float64))
        size = count.clamp_min(1.0)
        # The mean is found as a deviation from the known one, or from the first row.
        start = torch.where(self.count > 0, self.mean, 0.0)
        fresh = (self.count == 0) & (count > 0)
        if bool(fresh.any()) and len(values):
            order = torch.arange(len(values) - 1, -1, -1)
            first = torch.zeros_like(self.mean).index_copy_(
                0, group[order], values[order]
            )
            start = torch.where(fresh, first, start)
        moved = values - start[group]
        shift = torch.zeros_like(self.mean).index_add_(0, group, moved) / size
        inner = (moved - shift[group]).square()
        squares = torch.zeros_like(self.mean).index_add_(0, group, inner)
        total = (self.count + count).clamp_min(1.0)
        self.squares += squares + shift.square() * self.count * count / total
        self.mean = start + shift * count / total
        self.count += count

    def around(self, center: Tensor) -> Tensor:
        """Return the sum of squared deviations from given values.

        Parameters
        ----------
        center : Tensor
            Values with shape ``(groups, width)``.

        Returns
        -------
        Tensor
            Sums with shape ``(groups, width)``.
        """
        return self.squares + self.count * (self.mean - center).square()


@dataclass(frozen=True)
class DesignSummary:
    """What a fit needs to know about its regressors besides their products.

    Attributes
    ----------
    rows : int
        Number of rows.
    guessed : int
        Number of rows with a guessed value of a neighbor.
    center : Tensor
        Mean of each regressor, with shape ``(p,)``.
    size : Tensor
        Root mean square of each regressor.
    spread : Tensor
        Standard deviation over all rows, ``0`` for a regressor that is the same
        everywhere.
    movement : Tensor
        Typical deviation from the mean over time of the same node.
    """

    rows: int
    guessed: int
    center: Tensor
    size: Tensor
    spread: Tensor
    movement: Tensor


def summarize_design(regressions: list[GraphRegression]) -> DesignSummary:
    """Summarize the regressors of problems that are in memory.

    Parameters
    ----------
    regressions : list of GraphRegression
        Least-squares problems, one per recording.

    Returns
    -------
    DesignSummary
        The summary.
    """
    design = torch.cat([block.design for block in regressions])
    moved = torch.cat([block.movement() for block in regressions])
    center = design.mean(dim=0)
    squares = (design - center).square().mean(dim=0)
    return DesignSummary(
        rows=len(design),
        guessed=sum(
            0 if block.bridged is None else int(block.bridged.sum())
            for block in regressions
        ),
        center=center,
        size=design.square().mean(dim=0).sqrt(),
        spread=typical_size(squares, torch.zeros_like(squares), center),
        movement=typical_size(squares, moved.square().mean(dim=0), center),
    )


class RunningRegression:
    """A least-squares problem that grows by one piece of the data at a time.

    Parameters
    ----------
    constant : int or None
        Position of a regressor that is always 1.
    """

    def __init__(self, constant: int | None) -> None:
        """Start without data.

        Parameters
        ----------
        constant : int or None
            Position of a regressor that is always 1.
        """
        self._constant = constant
        self._blocks: list[RowBlock | None] = [None, None]
        self._movement: Tensor | None = None
        self._all: Moments | None = None
        self._nodes: list[Moments] = []
        #: Whether no node has more than one row in any recording so far.
        self.single_steps = True

    def add(self, piece: GraphRegression, num_nodes: int) -> None:
        """Include the rows of some steps of the current recording.

        Parameters
        ----------
        piece : GraphRegression
            The rows, with known nodes.
        num_nodes : int
            Number of nodes of the recording.
        """
        design, target = piece.design.double(), piece.target.double()
        if not len(design):
            return
        width = design.shape[1]
        assert piece.rows is not None
        node = piece.rows[:, 1]
        guessed = piece.bridged
        if guessed is None:
            guessed = torch.zeros(len(design), dtype=torch.bool)
        if self._all is None:
            self._all = Moments(1, width)
            self._movement = torch.zeros(2, width, dtype=torch.float64)
        if not self._nodes:
            self._nodes = [Moments(num_nodes, width) for _ in range(2)]
        self._all.add(design, torch.zeros_like(node))
        for kind, rows in enumerate((~guessed, guessed)):
            if not bool(rows.any()):
                continue
            self._nodes[kind].add(design[rows], node[rows])
            block = RowBlock(
                design[rows],
                target[rows],
                design.new_zeros(width),
                int(rows.sum()),
                self._constant,
            ).compress()
            known = self._blocks[kind]
            self._blocks[kind] = block if known is None else (known + block).compress()

    def end_recording(self) -> None:
        """Finish a recording. Nodes of the next one count as other nodes."""
        if not self._nodes:
            return
        exact, guessed = self._nodes
        self.single_steps &= bool((exact.count + guessed.count <= 1).all())
        count = (exact.count + guessed.count).clamp_min(1.0)
        # Written as a deviation from one of the means, to keep the digits.
        base = torch.where(exact.count > 0, exact.mean, guessed.mean)
        center = base + guessed.count * (guessed.mean - base) / count
        assert self._movement is not None
        for kind, moments in enumerate(self._nodes):
            self._movement[kind] += moments.around(center).sum(dim=0)
        self._nodes = []

    @property
    def rows(self) -> int:
        """Return the number of rows so far.

        Returns
        -------
        int
            The number.
        """
        return sum(0 if block is None else block.count for block in self._blocks)

    @property
    def variance(self) -> Tensor:
        """Return the variance of each regressor over all rows.

        Returns
        -------
        Tensor
            Variances with shape ``(p,)``.
        """
        assert self._all is not None
        return self._all.squares[0] / self.rows

    def blocks(self) -> tuple[RowBlock, RowBlock]:
        """Return the rows made of measured values, and those with a guess.

        Returns
        -------
        tuple of RowBlock
            Blocks with at most one row per column.
        """
        some = next(block for block in self._blocks if block is not None)
        assert self._movement is not None
        width, outputs = some.design.shape[1], some.target.shape[1]
        result = []
        for kind, block in enumerate(self._blocks):
            if block is None:
                block = RowBlock(
                    some.design.new_zeros(0, width),
                    some.target.new_zeros(0, outputs),
                    some.design.new_zeros(width),
                    0,
                    self._constant,
                )
            result.append(
                RowBlock(
                    block.design,
                    block.target,
                    self._movement[kind],
                    block.count,
                    self._constant,
                )
            )
        return result[0], result[1]

    def summary(self) -> DesignSummary:
        """Summarize the regressors.

        Returns
        -------
        DesignSummary
            The summary, as :func:`summarize_design` gives it for the same rows.
        """
        assert self._all is not None and self._movement is not None
        guessed = self._blocks[1]
        rows = self.rows
        center = self._all.mean[0]
        squares = self._all.squares[0] / rows
        moved = self._movement.sum(dim=0) / rows
        return DesignSummary(
            rows=rows,
            guessed=0 if guessed is None else guessed.count,
            center=center.clone(),
            size=(squares + center.square()).sqrt(),
            spread=typical_size(squares, torch.zeros_like(squares), center),
            movement=typical_size(squares, moved, center),
        )
