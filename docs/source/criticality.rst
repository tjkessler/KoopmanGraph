Is the system losing stability?
===============================

*My system drifts slowly. Can the fitted operator warn me before it tips?*

Close to many instabilities a system recovers ever more slowly from small disturbances. In
an operator fitted to recent data this shows as a leading eigenvalue that creeps toward the
unit circle. Use this page when you have a long recording, a slow drift, and enough natural
or deliberate disturbance for the dynamics to be visible.

The recipe: cut the recording into windows, fit one operator per window, and follow the
**stability margin**

.. math::

   m_t = 1 - \rho(K_t),

the distance of the largest eigenvalue modulus from 1. It is positive for a stable window
and reaches 0 at the transition.

Example
-------

Two coupled states are kicked by noise at every step while the slow decay rate drifts from
0.80 toward 0.99:

.. code-block:: python

   import torch

   from koopman_graph.analysis import compute_spectrum, monitor_critical_transition

   torch.manual_seed(0)
   steps, window = 2000, 400
   x = torch.zeros(2, dtype=torch.float64)
   states = []
   for t in range(steps):
       slow = 0.80 + 0.19 * t / steps
       A = torch.tensor([[slow, 0.0], [0.2, 0.5]], dtype=torch.float64)
       x = A @ x + 0.1 * torch.randn(2, dtype=torch.float64)
       states.append(x)
   states = torch.stack(states)

   starts = range(0, steps - window + 1, 400)
   spectra = []
   for start in starts:
       piece = states[start : start + window]
       K = torch.linalg.lstsq(piece[:-1], piece[1:]).solution.T
       spectra.append(compute_spectrum(K, time_step=1.0))

   report = monitor_critical_transition(spectra, window=2)
   print("window center  margin  true margin")
   for start, margin in zip(starts, report.stability_margin):
       center = start + window // 2
       print(f"{center:13d}  {margin:.2f}    {0.20 - 0.19 * center / steps:.2f}")

.. code-block:: text

   window center  margin  true margin
             200  0.18    0.18
             600  0.16    0.14
            1000  0.08    0.11
            1400  0.09    0.07
            1800  0.02    0.03

For a network, subtract the mean, fit ``GraphDMDBaseline(dictionary="linear", adjacency=...)``
on each window, and pass its ``spectrum(edge_index, num_nodes)``. The default dictionary contains a constant,
which adds eigenvalues equal to 1 and hides the margin.

How to read the report
----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``stability_margin``
     - Distance to instability per window. Negative: the window fits a growing mode
   * - ``margin_closure_rate``
     - Average loss of margin per step of the monitor over ``window`` spectra. Positive:
       stability is being lost
   * - ``spectral_gap``
     - Smallest distance between two eigenvalues
   * - ``gap_closure_rate``
     - Positive when two eigenvalues approach each other, which can precede an oscillatory
       instability
   * - ``near_defective``
     - The modes of this window are nearly parallel, so single amplitudes mean little

Watch the margin first. In the example above the smallest distance between eigenvalues says
nothing: it *grows* from 0.34 to 0.48.

Decide on a threshold with recordings that are known to be stable. The scatter of the margin
between their windows is your noise level.

Limits
------

* Short windows are noisy and long windows blur the drift. Repeat with half and twice the
  length; a real trend survives.
* Without disturbances there is nothing to measure. A system resting at its equilibrium
  gives no margin.
* Only gradual loss of stability shows up. A sudden change, such as a line trip or a jump to
  another branch, gives no warning.
* The monitor does not predict *when* the transition happens. It is a trend, not a
  probability.
* It needs at least two eigenvalues, and every spectrum must have the same number.

Related work on transitions in infrastructure networks: `Ghosh, 2025
<https://doi.org/10.1016/j.iswa.2025.200575>`_. Tutorial: `54 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/54_criticality_monitor.ipynb>`__. API:
:func:`~koopman_graph.analysis.monitor_critical_transition`,
:class:`~koopman_graph.analysis.CriticalityReport`.
