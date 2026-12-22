"""Callbacks that log training to a CSV file or to TensorBoard.

Pass them to ``fit`` as ``callbacks=[...]``.
:class:`~koopman_graph.tracking.CsvFitLogger` needs nothing else.
:class:`~koopman_graph.tracking.TensorBoardFitLogger` needs the ``tensorboard`` package.
"""

from koopman_graph.tracking.csv import CSV_FIT_FIELDNAMES, CsvFitLogger
from koopman_graph.tracking.tensorboard import TensorBoardFitLogger

__all__ = [
    "CSV_FIT_FIELDNAMES",
    "CsvFitLogger",
    "TensorBoardFitLogger",
]
