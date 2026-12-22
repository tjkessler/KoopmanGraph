"""Mean merging distance of a point cloud."""

from __future__ import annotations

from torch import Tensor, nn

from koopman_graph.analysis.tda import persistence_diagram_0d


class PersistenceRegularizer(nn.Module):
    """Weighted mean distance at which the points of a cloud join.

    When balls around the points grow, separate clusters merge one after another. The
    distances at which this happens are the death times of the 0-dimensional persistence
    diagram. A small mean indicates a compact cloud. As a loss term it pulls together
    the pairs of points at which clusters merge.

    Parameters
    ----------
    weight : float, optional
        Factor for the mean. Default is ``1.0``.
    """

    def __init__(self, weight: float = 1.0) -> None:
        """Store the weight.

        Parameters
        ----------
        weight : float, optional
            Factor for the mean, not negative. Default is ``1.0``.

        Raises
        ------
        ValueError
            If ``weight`` is negative.
        """
        super().__init__()
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        self.weight = float(weight)

    def forward(self, points: Tensor) -> Tensor:
        """Return the weighted mean merging distance.

        Parameters
        ----------
        points : Tensor
            Coordinates ``(n, dim)``.

        Returns
        -------
        Tensor
            ``weight`` times the mean death time, or zero without any merger.
        """
        diagram = persistence_diagram_0d(points)
        if diagram.pairs.numel() == 0:
            return points.new_zeros(())
        return self.weight * diagram.pairs[:, 1].mean()
