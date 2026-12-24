"""KoopmanGraph fits linear models to dynamics on networks.

You give it snapshots of measurements at the nodes, and the graph. You get an operator
that forecasts, shows the modes of the network with their frequencies and growth rates,
can be kept stable, and applies to other graphs.

Start with these names:

* :class:`~koopman_graph.data.GraphSnapshotSequence` holds the data: a list
  of PyTorch Geometric ``Data`` objects, one per time step. Several
  experiments go into a :class:`~koopman_graph.data.MultiTrajectory`.
* :class:`~koopman_graph.baselines.GraphDMDBaseline` fits the operator by
  least squares in about a second, and
  :func:`~koopman_graph.baselines.select_graph_dmd` chooses its settings on
  recordings that it holds out. Start with them.
* :class:`~koopman_graph.model.GraphKoopmanModel` uses graph neural networks
  to learn coordinates in which the dynamics are linear. Use it if it beats
  the baseline on held-out data.
* :func:`~koopman_graph.metrics.evaluate_forecast` scores both in the same
  way, next to the error of repeating the last observed value.

Both models have the methods ``fit``, ``predict``, and ``spectrum``.
:mod:`koopman_graph.analysis` interprets the modes, and :mod:`koopman_graph.datasets`
has example systems.
"""

from koopman_graph.analysis import KoopmanSpectrum, compute_spectrum
from koopman_graph.baselines import GraphDMDBaseline, select_graph_dmd
from koopman_graph.data import GraphSnapshotSequence, MultiTrajectory
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.nn import (
    CellComplexGNNDecoder,
    CellComplexGNNEncoder,
    DelayEmbeddingEncoder,
    DiffConvDecoder,
    DiffConvEncoder,
    E3EquivariantEncoder,
    GATDecoder,
    GATEncoder,
    GNNDecoder,
    GNNEncoder,
    GraphTransformerDecoder,
    GraphTransformerEncoder,
    HypergraphDecoder,
    HypergraphEncoder,
    InvariantGeometryEncoder,
    RelGraphDecoder,
    RelGraphEncoder,
    SAGEDecoder,
    SAGEEncoder,
    SheafGNNDecoder,
    SheafGNNEncoder,
    SimplicialDecoder,
    SimplicialEncoder,
)
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GlobalLocalKoopmanOperator,
    GraphKoopmanOperator,
    HypergraphKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.training import FitCallback, NoOpFitCallback

__all__ = [
    "CellComplexGNNDecoder",
    "CellComplexGNNEncoder",
    "ContinuousGraphKoopmanOperator",
    "ContinuousKoopmanOperator",
    "DelayEmbeddingEncoder",
    "DiffConvDecoder",
    "DiffConvEncoder",
    "E3EquivariantEncoder",
    "FitCallback",
    "GATDecoder",
    "GATEncoder",
    "GNNDecoder",
    "GNNEncoder",
    "GlobalLocalKoopmanOperator",
    "GraphDMDBaseline",
    "GraphKoopmanModel",
    "GraphKoopmanOperator",
    "GraphSnapshotSequence",
    "GraphTransformerDecoder",
    "GraphTransformerEncoder",
    "HypergraphDecoder",
    "HypergraphEncoder",
    "HypergraphKoopmanOperator",
    "InvariantGeometryEncoder",
    "KoopmanOperator",
    "KoopmanSpectrum",
    "MultiTrajectory",
    "NoOpFitCallback",
    "RelGraphDecoder",
    "RelGraphEncoder",
    "SAGEDecoder",
    "SAGEEncoder",
    "SheafGNNDecoder",
    "SheafGNNEncoder",
    "SimplicialDecoder",
    "SimplicialEncoder",
    "__version__",
    "compute_spectrum",
    "select_graph_dmd",
]
__version__ = "0.18.0"
