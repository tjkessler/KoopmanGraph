Least-squares and DMD baselines
===============================

.. py:module:: koopman_graph.baselines
   :synopsis: Least-squares and DMD baselines.

.. py:currentmodule:: None

Fit :class:`~koopman_graph.baselines.GraphDMDBaseline` before you train a network. It
estimates the same graph operator by least squares in about a second, needs few snapshots
because every node is a sample, and applies to graphs it has not seen.
:func:`~koopman_graph.baselines.select_graph_dmd` chooses its settings; the guide is
:doc:`../identification`. For snapshots at uneven times, use
:class:`~koopman_graph.baselines.GraphRateBaseline`. The other methods here flatten all nodes into one state vector, so they ignore the graph and are tied to one
set of nodes.

One operator shared across the graph
------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.GraphDMDBaseline
   ~koopman_graph.baselines.select_graph_dmd
   ~koopman_graph.baselines.GraphDMDSelection
   ~koopman_graph.baselines.GraphRateBaseline
   ~koopman_graph.baselines.ModeIntervals
   ~koopman_graph.baselines.NoiseLevels
   ~koopman_graph.baselines.GrowthReport
   ~koopman_graph.baselines.GraphGrowthWarning
   ~koopman_graph.baselines.StateSpace
   ~koopman_graph.baselines.GraphVAMPBaseline

.. constants:: koopman_graph.baselines.graph_dmd

   GraphDictionary: Accepted ``dictionary`` arguments: a named set of functions, or your
     own.

Dynamic mode decomposition on the flattened state
-------------------------------------------------

Use :class:`~koopman_graph.baselines.DMDBaseline` for clean linear data. With measurement
noise, forward-backward, total least squares, and optimized DMD give less biased
eigenvalues.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.DMDBaseline
   ~koopman_graph.baselines.FBDMDBaseline
   ~koopman_graph.baselines.TLSDMDBaseline
   ~koopman_graph.baselines.OptDMDBaseline
   ~koopman_graph.baselines.StreamingDMDBaseline
   ~koopman_graph.baselines.MRDMDBaseline
   ~koopman_graph.baselines.DMDcBaseline
   ~koopman_graph.baselines.ClassicalBaseline

Nonlinear dictionaries
----------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.EDMDBaseline
   ~koopman_graph.baselines.GEDMDBaseline
   ~koopman_graph.baselines.MpEDMDBaseline
   ~koopman_graph.baselines.mpedmd.fit_mpedmd_row_operator

Delay coordinates
-----------------

Use these when a few channels are measured from a larger system.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.HankelDMDBaseline
   ~koopman_graph.baselines.HAVOKBaseline
   ~koopman_graph.baselines.hankel_dmd.delay_embed_rows
   ~koopman_graph.baselines.hankel_dmd.assemble_delay_state

Transfer operators and slow modes
---------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.baselines.UlamTransferOperatorBaseline
   ~koopman_graph.baselines.vamp2_score
   ~koopman_graph.baselines.vamp2_loss
