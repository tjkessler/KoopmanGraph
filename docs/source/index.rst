KoopmanGraph
============

**Interpretable linear models of dynamics on networks**

.. figure:: _static/figures/hero.gif
   :alt: A frequency disturbance spreads through a simulated 300-node power grid. In the forecast beside it, the main wave follows the same path.
   :width: 100%

   A disturbance crosses a simulated 300-node power grid with identical machines and
   lines. The forecast comes from an operator fitted by least squares to eight noisy
   30-node grids. It has never seen this network and starts from one noisy snapshot.
   The frequencies shown have a relative squared error of 3.7% over 75 steps.

KoopmanGraph fits linear models to dynamics on networks, such as power grids, epidemics,
coupled oscillators, and reaction networks. You give it measurements at the nodes over
time, and the graph. You get one small operator that forecasts, shows the network's modes
with their frequencies and growth rates, and applies to a graph it has never seen.

Fit the operator by least squares in a second, or let a graph neural network learn the
coordinates in which the dynamics become linear. The neural version can also be
constrained to be stable. Both use the same data format and evaluation.

In Koopman terms, this is extended dynamic mode decomposition (EDMD) on graphs: all nodes
share one set of small matrices, so the size of the operator does not depend on the size
of the network.

.. code-block:: bash

   pip install git+https://github.com/tjkessler/KoopmanGraph.git

These pages describe the next release. Version 0.19.0 on PyPI is older and has `its own
documentation <https://koopmangraph.readthedocs.io/en/stable/>`_.

Versions 0.17 and 0.19 correct results of earlier releases. If you upgrade, :ref:`check
what to fit again or recompute <upgrading>`.

Is it for you?
--------------

**Good fit** if you have recordings from a network whose nodes follow the same rule, and
want a model you can inspect: which modes exist, how fast they grow or decay, whether the
fitted model is stable, and what happens on another graph.

**Look elsewhere** if there is no graph (`PyDMD <https://pydmd.github.io/PyDMD/>`_,
`kooplearn <https://kooplearn.readthedocs.io/>`_, `deeptime
<https://deeptime-ml.github.io/>`_), if you need the lowest error on a traffic leaderboard
(`BasicTS <https://github.com/GestaltCogTeam/BasicTS>`_, `LibCity
<https://github.com/LibCity/Bigscity-LibCity>`_), or if you only want to forecast the one
network you recorded: there, plain DMD can be more accurate (:doc:`benchmarks`).

Where to start
--------------

.. container:: card-grid wide

   .. container:: card

      .. image:: _static/figures/card-concepts.png
         :target: concepts.html
         :alt: Schematic of the graph Koopman operator

      :doc:`Understand the idea <concepts>`

      Koopman operators on graphs in ten minutes: the linear step, how to read a
      spectrum, and what can go wrong.

   .. container:: card

      .. image:: _static/figures/card-quickstart.png
         :target: quickstart.html
         :alt: Forecast of a disturbance on an unseen network

      :doc:`Fit your first model <quickstart>`

      From arrays to a forecast you can judge: split, scale, fit, compare with
      simple references, read the modes.

   .. container:: card

      .. image:: _static/figures/card-tutorials.png
         :target: tutorials.html
         :alt: Learned and exact modes of a power grid

      :doc:`Browse the tutorials <tutorials>`

      Notebooks on grids, epidemics, traffic, reaction networks, control, and
      uncertainty.

   .. container:: card

      .. image:: _static/figures/card-trust.png
         :target: spectral_diagnostics.html
         :alt: Residuals separate true modes from noise

      :doc:`Check what you can trust <spectral_diagnostics>`

      Test each mode on new data, and know the :doc:`limits <limitations>` before you
      rely on a result.

.. toctree::
   :caption: Get started
   :hidden:

   installation
   quickstart
   concepts
   tutorials
   faq

.. toctree::
   :caption: Guides
   :hidden:

   capabilities
   data
   identification
   spectral_diagnostics
   reaction
   density
   time_conditioning
   graph_dynamics
   graphon
   criticality
   matrix_free
   cli

.. toctree::
   :caption: Results and limits
   :hidden:

   benchmarks
   limitations

.. toctree::
   :caption: Reference
   :hidden:

   api
   architecture
   Changelog <https://github.com/tjkessler/KoopmanGraph/blob/main/CHANGELOG.md>
   GitHub <https://github.com/tjkessler/KoopmanGraph>
