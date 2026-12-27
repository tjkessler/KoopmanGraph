"""Koopman operators fitted by least squares, without a neural network.

Start with :class:`~koopman_graph.baselines.GraphDMDBaseline`. It fits one graph
operator shared by all nodes, needs few snapshots, and applies to other graphs. The
classes built on :class:`~koopman_graph.baselines.ClassicalBaseline` flatten all nodes
into one state vector instead, so they ignore the edges and work only for the nodes they
were fitted on. Every model has ``fit``, ``predict``, and ``spectrum``.

The neural forecasters are in :mod:`koopman_graph.baselines.gnn`.

GNN forecasters are neural ``nn.Module`` baselines with sklearn-style ``fit``
returning ``self``. Their ``spectrum`` method raises ``RuntimeError`` (no linear
operator). Prefer ``from koopman_graph.baselines.gnn import …``.

Dynamic-topology sequences
(:attr:`~koopman_graph.data.GraphSnapshotSequence.is_dynamic_topology`) are
rejected at ``fit`` for both classical and GNN forecaster baselines: predictions
freeze the initial graph's edges, so varying topology would be silently ignored.

Per-node (3-D) control layouts are rejected by :class:`DMDcBaseline`:
classical DMDc uses a single global control vector per transition, while
neural / adaptation paths preserve per-node control rows. See the architecture
control layout capability matrix.
"""

from koopman_graph.baselines._mode_intervals import ModeIntervals
from koopman_graph.baselines.base import ClassicalBaseline
from koopman_graph.baselines.dmd import DMDBaseline
from koopman_graph.baselines.dmdc import DMDcBaseline
from koopman_graph.baselines.edmd import EDMDBaseline
from koopman_graph.baselines.fbdmd import FBDMDBaseline
from koopman_graph.baselines.gedmd import GEDMDBaseline
from koopman_graph.baselines.gnn import (
    AGCRNBaseline,
    DCRNNBaseline,
    GraphCastBaseline,
    GraphWaveNetBaseline,
    MTGNNBaseline,
    STGCNBaseline,
    STGODEBaseline,
)
from koopman_graph.baselines.graph_dmd import GraphDMDBaseline
from koopman_graph.baselines.graph_rates import GraphRateBaseline
from koopman_graph.baselines.graph_vamp import GraphVAMPBaseline
from koopman_graph.baselines.growth import GraphGrowthWarning, GrowthReport
from koopman_graph.baselines.hankel_dmd import HankelDMDBaseline
from koopman_graph.baselines.havok import HAVOKBaseline
from koopman_graph.baselines.mpedmd import MpEDMDBaseline
from koopman_graph.baselines.mrdmd import MRDMDBaseline
from koopman_graph.baselines.noise import NoiseLevels
from koopman_graph.baselines.optdmd import OptDMDBaseline
from koopman_graph.baselines.selection import GraphDMDSelection, select_graph_dmd
from koopman_graph.baselines.state_space import StateSpace
from koopman_graph.baselines.streaming_dmd import StreamingDMDBaseline
from koopman_graph.baselines.tlsdmd import TLSDMDBaseline
from koopman_graph.baselines.transfer_operator import UlamTransferOperatorBaseline
from koopman_graph.baselines.vamp2 import vamp2_loss, vamp2_score

__all__ = [
    "AGCRNBaseline",
    "ClassicalBaseline",
    "DCRNNBaseline",
    "DMDBaseline",
    "DMDcBaseline",
    "EDMDBaseline",
    "FBDMDBaseline",
    "GEDMDBaseline",
    "GraphCastBaseline",
    "GraphDMDBaseline",
    "GraphDMDSelection",
    "GraphGrowthWarning",
    "GraphRateBaseline",
    "GraphVAMPBaseline",
    "GraphWaveNetBaseline",
    "GrowthReport",
    "HAVOKBaseline",
    "HankelDMDBaseline",
    "MRDMDBaseline",
    "MTGNNBaseline",
    "ModeIntervals",
    "MpEDMDBaseline",
    "NoiseLevels",
    "OptDMDBaseline",
    "STGCNBaseline",
    "STGODEBaseline",
    "StateSpace",
    "StreamingDMDBaseline",
    "TLSDMDBaseline",
    "UlamTransferOperatorBaseline",
    "select_graph_dmd",
    "vamp2_loss",
    "vamp2_score",
]
