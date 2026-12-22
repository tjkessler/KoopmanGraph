Online adaptation and state estimation
======================================

.. py:module:: koopman_graph.adaptation
   :synopsis: Online adaptation and state estimation.

.. py:currentmodule:: None

Use the observer when only some nodes report, and the adapter when the system drifts after
training. Both work on a fitted model and leave the encoder and decoder unchanged.

Estimate missing node states
----------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.adaptation.KoopmanObserver
   ~koopman_graph.adaptation.FilterResult
   ~koopman_graph.adaptation.JointStateTopologyObserver
   ~koopman_graph.adaptation.JointObserverResult

.. constants:: koopman_graph.adaptation

   ObservationModel: How readings enter the filter: through the encoder, or through the
     linearized decoder.

Update the operator as data arrive
----------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.adaptation.RecursiveKoopmanAdapter
   ~koopman_graph.adaptation.AdaptationStepResult

.. constants:: koopman_graph.adaptation

   AdaptationMode: Whether the adapter updates a step matrix or a continuous generator.
