"""Neural forecasters to compare a Koopman model with.

Compact versions of published spatiotemporal networks. All share ``fit``, ``predict``,
and the evaluator of :mod:`koopman_graph.metrics`, so they can be scored next to
:class:`~koopman_graph.GraphKoopmanModel`. For published traffic results use the
authors' code or a dedicated library.

Import as::

    from koopman_graph.baselines.gnn import (
        AGCRNBaseline,
        DCRNNBaseline,
        ForecasterProtocol,
        GraphCastBaseline,
        GraphWaveNetBaseline,
        MTGNNBaseline,
        STGCNBaseline,
        STGODEBaseline,
    )

``protocol()`` describes the evaluation setup of a baseline and lists its differences
from the paper in ``deviations``.

These models have no linear operator, so ``spectrum()`` raises :class:`RuntimeError`.

``STGODEBaseline`` needs the ``baselines-ode`` extra (``torchdiffeq``) for ``fit`` and
``predict``. ``GraphCastBaseline`` is meant for fields on a latitude-longitude mesh; the
others suit sensor networks.
"""

from koopman_graph.baselines.gnn.agcrn import AGCRNBaseline
from koopman_graph.baselines.gnn.attention import STAEformerBaseline
from koopman_graph.baselines.gnn.dcrnn import DCRNNBaseline
from koopman_graph.baselines.gnn.graphcast import GraphCastBaseline
from koopman_graph.baselines.gnn.leaderboard import (
    LeaderboardProtocol,
    metr_la_leaderboard_protocol,
    multi_seed_summary,
    pems_leaderboard_protocol,
)
from koopman_graph.baselines.gnn.mtgnn import MTGNNBaseline
from koopman_graph.baselines.gnn.protocol import (
    EmptyProtocolDeviationsError,
    ForecasterProtocol,
)
from koopman_graph.baselines.gnn.ssm import SpatiotemporalSSMBaseline
from koopman_graph.baselines.gnn.stgcn import STGCNBaseline
from koopman_graph.baselines.gnn.stgode import STGODEBaseline
from koopman_graph.baselines.gnn.wavenet import GraphWaveNetBaseline

# Every forecaster in this package. The registry tests iterate over this tuple.
TEACHING_BASELINES: tuple[type, ...] = (
    STGCNBaseline,
    DCRNNBaseline,
    GraphWaveNetBaseline,
    AGCRNBaseline,
    MTGNNBaseline,
    STGODEBaseline,
    GraphCastBaseline,
    STAEformerBaseline,
    SpatiotemporalSSMBaseline,
)

__all__ = [
    "AGCRNBaseline",
    "DCRNNBaseline",
    "EmptyProtocolDeviationsError",
    "ForecasterProtocol",
    "GraphCastBaseline",
    "GraphWaveNetBaseline",
    "LeaderboardProtocol",
    "MTGNNBaseline",
    "STAEformerBaseline",
    "STGCNBaseline",
    "STGODEBaseline",
    "SpatiotemporalSSMBaseline",
    "TEACHING_BASELINES",
    "metr_la_leaderboard_protocol",
    "multi_seed_summary",
    "pems_leaderboard_protocol",
]
