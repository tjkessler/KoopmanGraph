Which modes can I trust?
========================

*A fit always returns eigenvalues, also for noise. Which ones describe the system?*

Read this before you interpret a frequency, a growth rate, or a mode shape. Four checks
cover the ways an eigenvalue can mislead:

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Check
     - What goes wrong without it
     - Tool
   * - Residual on held-out data
     - Modes fitted to noise look like real ones
     - :func:`~koopman_graph.analysis.resdmd`,
       :func:`~koopman_graph.analysis.spectral_residuals`
   * - Sampling rate
     - Fast oscillations appear at a lower, wrong frequency
     - ``diagnostics.nyquist_frequency``, ``diagnostics.aliasing_warning``
   * - Conditioning of the modes
     - Mode amplitudes are huge and cancel; a decaying system first grows
     - ``diagnostics.eigenvector_condition``
   * - Sensitivity to perturbations
     - Small errors in the operator move the eigenvalues far
     - :func:`~koopman_graph.analysis.resolvent_norm_grid`

.. figure:: _static/figures/trust.png
   :alt: Left: 36 fitted eigenvalues that look alike. Right: residuals on a second recording separate six true modes from thirty noise modes.
   :width: 100%

   Three decaying oscillations recorded next to 30 channels of white noise. Residuals on a
   second recording separate the six true modes from the thirty noise modes.

Residuals: real or noise?
-------------------------

With observables :math:`\psi`, a mode is a coefficient vector :math:`g` and an eigenvalue
:math:`\lambda` such that the quantity :math:`\varphi_t = \psi(x_t)\, g` obeys
:math:`\varphi_{t+1} = \lambda \varphi_t`. The residual measures how far held-out data are
from that,

.. math::

   \mathrm{res}(\lambda, g) =
   \frac{\lVert \varphi_{t+1} - \lambda \varphi_t \rVert}{\lVert \varphi_t \rVert},

with norms over all recorded steps. Near 0, the mode predicts itself. Near 1 or above, it
predicts nothing. Here two of four observables carry a damped rotation and two are noise:

.. code-block:: python

   import torch

   from koopman_graph.analysis import resdmd_from_encodings

   torch.manual_seed(0)
   angle = torch.tensor(0.3, dtype=torch.float64)
   rotation = 0.98 * torch.stack([
       torch.stack([angle.cos(), -angle.sin()]),
       torch.stack([angle.sin(), angle.cos()]),
   ])

   def record(steps, num_nodes=20):
       z = [torch.randn(num_nodes, 2, dtype=torch.float64)]
       for _ in range(steps - 1):
           z.append(z[-1] @ rotation.T)
       signal = torch.stack(z)
       return torch.cat([signal, 0.5 * torch.randn_like(signal)], dim=-1)

   report = resdmd_from_encodings(
       record(60), heldout_encodings=record(60), tolerance=0.1
   )
   for value, residual, trusted in zip(
       report.eigenvalues, report.residuals, report.trustworthy_mask()
   ):
       print(f"|lambda| {abs(value):.2f}  residual {residual:.2f}  trusted {bool(trusted)}")

.. code-block:: text

   |lambda| 0.98  residual 0.00  trusted True
   |lambda| 0.98  residual 0.00  trusted True
   |lambda| 0.04  residual 1.00  trusted False
   |lambda| 0.02  residual 1.01  trusted False

:func:`~koopman_graph.analysis.resdmd_from_encodings` takes arrays of shape
``(time, nodes, features)`` and pools the nodes as samples. For a trained
:class:`~koopman_graph.model.GraphKoopmanModel`, call
:func:`~koopman_graph.analysis.spectral_residuals` with a held-out sequence: it tests the
eigenpairs of the model's own operator. Set the tolerance to the noise level you accept;
the default is 0.01.

Sampling and conditioning
-------------------------

:func:`~koopman_graph.analysis.compute_spectrum` attaches the remaining numbers as
``spectrum.diagnostics``. This operator is stable, with eigenvalues 0.95 and 0.90, yet a
state can grow fivefold before it decays:

.. code-block:: python

   from koopman_graph.analysis import compute_spectrum

   K = torch.tensor([[0.95, 1.0], [0.0, 0.90]], dtype=torch.float64)
   spectrum = compute_spectrum(K, time_step=0.5)
   gain = [torch.linalg.matrix_norm(torch.linalg.matrix_power(K, k), 2) for k in range(60)]

   print(f"spectral radius {spectrum.magnitudes[0]:.2f}")
   print(f"condition number of the modes {spectrum.diagnostics.eigenvector_condition:.0f}")
   print(f"largest growth {max(gain):.1f} after {gain.index(max(gain))} steps")
   print(f"highest visible frequency {spectrum.diagnostics.nyquist_frequency}")

.. code-block:: text

   spectral radius 0.95
   condition number of the modes 40
   largest growth 5.2 after 13 steps
   highest visible frequency 1.0

* **Condition number** :math:`\kappa(V)` of the eigenvector matrix. For orthogonal modes it
  is 1. In general :math:`\lVert K^k \rVert \le \kappa(V)\, \rho(K)^k`, so a large value
  allows transient growth and makes
  :meth:`~koopman_graph.spectrum_types.KoopmanSpectrum.mode_amplitudes` unreliable. That
  method warns above :math:`10^6` and raises
  :class:`~koopman_graph.spectrum_types.DefectiveSpectrumError` when the computed modes are
  dependent to working precision. Rounding usually hides a defective matrix, so do not use
  amplitudes after the warning, and check the condition number in double precision.
* **Highest visible frequency** :math:`1/(2\Delta t)`, in cycles per unit time. A faster
  oscillation is folded into the visible range and looks like a slow one. No calculation on
  the same data can detect that. If a mode sits near the limit, sample faster and compare.
  ``aliasing_warning`` marks eigenvalues on the negative real axis, where the sign alternates
  at every step.

Noise and decay rates
---------------------

Measurement noise biases least squares in one direction: modes seem to decay faster than
they do. Frequencies are hardly affected, and the residuals do not reveal it. This is the
power grid of the front page, recorded with noise of standard deviation 0.01 on swings of
about 0.6 rad/s:

.. list-table:: Median error of the decay rate
   :header-rows: 1
   :widths: 60 40

   * - Fit
     - Decay rate
   * - 8 recordings
     - 11.5% too fast
   * - 64 recordings: more data do not help
     - 10.8% too fast
   * - 8 recordings, noise 0.003
     - 0.8% too fast
   * - 8 recordings, swings half as large
     - 46% too fast
   * - 8 recordings, ``delays=2``
     - 2.5% too fast
   * - 8 recordings, ``delays=4``
     - 1.2% too fast

If you report a decay rate or a distance to instability, refit with two to four delays and
see whether it moves. On data with very little noise, raise ``ridge`` to ``1e-4`` at the same
time; otherwise redundant delays create spurious modes. For data without a graph,
:class:`~koopman_graph.baselines.TLSDMDBaseline` and
:class:`~koopman_graph.baselines.FBDMDBaseline` correct for noise.

Limits
------

* **Anything slow passes.** The residual compares neighboring snapshots, so drift and
  smooth random fluctuations look predictable. Noise smoothed over many snapshots can pass;
  white noise does not. Compare the residual
  with :math:`|\lambda - 1|`, which is what "nothing changes" would give, and repeat the
  test with every fifth snapshot.
* **A tolerance is a resolution.** A mode that passes at tolerance :math:`\epsilon` has a
  growth rate known to about :math:`\epsilon / \Delta t`. With 0.05 and snapshots 0.1 s
  apart that is 0.5 per second, much more than most decay rates.
* Residuals test what the data excite. A mode with no amplitude in the held-out recording
  gets an infinite residual, which means "not tested".
* An in-sample residual is zero for any data once there are no more transitions than
  observables. :func:`~koopman_graph.analysis.resdmd` detects this, warns, and trusts no
  mode. Use held-out data, pool nodes, or lower ``rank``.
* A small residual says that the mode predicts itself on this data. It does not bound the
  error of a forecast outside the range you recorded.
* Exact spectra of graph operators leave ``spectrum.diagnostics`` empty. Compute them for the
  small matrices :math:`K_{\mathrm{self}} + \mu K_{\mathrm{nbr}}` instead (see
  :doc:`matrix_free`).

Tutorials: `07 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/07_koopman_spectrum.ipynb>`__ (reading a spectrum), `40 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/40_resdmd_pseudospectra.ipynb>`__ (residuals and pseudospectra), `51 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/51_spectral_diagnostics.ipynb>`__
(sampling and conditioning). API: :mod:`koopman_graph.analysis`.
