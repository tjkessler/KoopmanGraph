Densities of many individuals
=============================

.. py:module:: koopman_graph.density
   :synopsis: Densities of many individuals, learned from counts.

.. py:currentmodule:: None

Forecast where hundreds or thousands of individuals are, from counts per cell. Nobody has to be
tracked. The guide is :doc:`../density`.

Grid and data
-------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.density.DensityAxis
   ~koopman_graph.density.DensityGrid
   ~koopman_graph.density.GridStates
   ~koopman_graph.density.DensityRecording

.. constants:: koopman_graph.density

   FieldLike: How to give one number per cell.

Motion of one individual
------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.density.Drift
   ~koopman_graph.density.Diffusion
   ~koopman_graph.density.Switch

.. constants:: koopman_graph.density

   DensityTerm: The kinds of terms.

Model
-----

.. autosummary::
   :toctree: generated
   :nosignatures:

   ~koopman_graph.density.DensityModel
   ~koopman_graph.density.DensityFitReport
   ~koopman_graph.density.DensityGoodnessOfFit
   ~koopman_graph.density.DensityFitWarning
   ~koopman_graph.density.misplaced_share
