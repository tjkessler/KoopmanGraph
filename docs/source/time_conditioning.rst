When the dynamics depend on time or conditions
==============================================

*One operator assumes the rules never change. Mine change with temperature, load, time of
day, or an uneven sampling clock. What do I use?*

.. list-table::
   :header-rows: 1
   :widths: 32 36 32

   * - Situation
     - Use
     - Note
   * - A known parameter changes the dynamics (temperature, load, a rate)
     - ``koopman="parametric"`` with ``parameter_trajectory``
     - Example below
   * - A daily or weekly cycle
     - :func:`~koopman_graph.data.diurnal_control_features` as ``control_inputs``
     - Additive control shifts the state; ``control_mode="bilinear"`` changes the dynamics
   * - Uneven time steps
     - ``dynamics_mode="continuous"`` with ``timestamps``
     - Example below
   * - A few unknown regimes
     - ``koopman="switched"`` or ``"mixture"``
     - A gate on the state picks or blends operators
   * - Slow, unmodeled drift
     - :class:`~koopman_graph.adaptation.RecursiveKoopmanAdapter`, or
       ``koopman="global_local"``
     - Update the operator online, or add a correction from recent states

If the cycle is only in the *level* of the signal, as in traffic, subtract the average for
each time of the week first. That is simpler than all of the above and often enough.

A known parameter
-----------------

``koopman="parametric"`` blends a few operators with weights that depend on the parameter
:math:`\mu`:

.. math::

   Z_{t+1} = Z_t K(\mu_t)^\top, \qquad
   K(\mu) = \sum_j \alpha_j(\mu) K_j, \qquad
   \alpha_j \ge 0, \quad \sum_j \alpha_j = 1 .

Here :math:`\mu` is the rotation speed. The model sees the speeds 0.2, 0.6, and 1.0 and is
tested at 0.4 and 0.8:

.. code-block:: python

   import torch
   from torch_geometric.data import Data

   from koopman_graph import GraphKoopmanModel, GraphSnapshotSequence, MultiTrajectory
   from koopman_graph.nn import SAGEDecoder, SAGEEncoder

   edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

   def simulate(speed, times):
       rates = torch.tensor([[-0.03, -speed], [speed, -0.03]])
       start = torch.randn(3, 2)
       return GraphSnapshotSequence(
           [Data(x=start @ torch.matrix_exp(rates * t).T, edge_index=edges) for t in times],
           timestamps=times,
           parameter_trajectory=torch.full((len(times), 1), speed),
       )

   def rmse(forecasts, tests):
       errors = [
           (snapshot.x - truth.x).square().mean()
           for forecast, test in zip(forecasts, tests)
           for snapshot, truth in zip(forecast, list(test)[1:])
       ]
       return torch.stack(errors).mean().sqrt()

   torch.manual_seed(0)
   clock = torch.arange(12.0)
   train = MultiTrajectory([simulate(s, clock) for s in (0.2, 0.2, 0.6, 0.6, 1.0, 1.0)])
   tests = [simulate(s, clock[:11]) for s in (0.4, 0.8) for _ in range(5)]

   def fit(**operator):
       torch.manual_seed(0)
       model = GraphKoopmanModel(
           SAGEEncoder(2, 16, 4), SAGEDecoder(4, 16, 2), latent_dim=4, time_step=1.0,
           **operator,
       )
       model.fit(train, epochs=50, lr=2e-2)
       return model

   fixed = fit()
   parametric = fit(koopman="parametric", koopman_num_modes=3)

   hold = rmse([[test[0]] * 10 for test in tests], tests)
   print(f"last value held   {hold:.2f}")
   print(f"one operator      {rmse([fixed.predict(t[0], 10) for t in tests], tests):.2f}")
   adapted = [
       parametric.predict(t[0], 10, parameters=t.parameter_trajectory[:10]) for t in tests
   ]
   print(f"K(mu)             {rmse(adapted, tests):.2f}")

.. code-block:: text

   last value held   1.39
   one operator      0.71
   K(mu)             0.35

With two other random seeds, :math:`K(\mu)` reached 0.20 and 0.26 against 0.65 and 0.78 for
one operator. Entry :math:`t` of ``parameter_trajectory`` applies to the step from :math:`t`
to :math:`t+1`, and ``predict`` needs one value per step. If you already have latent states
for each condition, :func:`~koopman_graph.operators.leave_one_regime_out`
makes the same comparison by least squares, without training.

Uneven time steps
-----------------

A discrete operator means "one step of length :math:`\Delta t`". For uneven sampling, learn
the generator :math:`L` instead. Any interval is then a matrix exponential,
:math:`Z(t + \Delta t) = Z(t)\, e^{L^\top \Delta t}`:

.. code-block:: python

   def uneven(num_steps):
       return torch.cat([torch.zeros(1), (0.2 + 0.6 * torch.rand(num_steps - 1)).cumsum(0)])

   torch.manual_seed(0)
   train = MultiTrajectory([simulate(0.5, uneven(12)) for _ in range(6)])
   tests = [simulate(0.5, uneven(8)) for _ in range(5)]

   model = GraphKoopmanModel(
       SAGEEncoder(2, 16, 4, num_layers=1), SAGEDecoder(4, 16, 2, num_layers=1),
       latent_dim=4, time_step=0.5, dynamics_mode="continuous",
   )
   model.fit(train, epochs=60, lr=2e-2)

   forecasts = [
       model.predict_at(t[0], query_times=t.timestamps[1:].tolist()) for t in tests
   ]
   hold = rmse([[test[0]] * 7 for test in tests], tests)
   print(f"last value held   {hold:.2f}")
   print(f"continuous model  {rmse(forecasts, tests):.2f}")
   print(f"frequency         {model.spectrum().frequencies[0].abs():.3f}  (true 0.080)")

.. code-block:: text

   last value held   0.91
   continuous model  0.10
   frequency         0.079  (true 0.080)

Limits
------

* A discrete model treats every pair of snapshots as one step. ``fit`` warns when the
  timestamps are uneven, because the operator is then wrong, and
  :meth:`~koopman_graph.model.GraphKoopmanModel.predict_at` raises an error.
* :meth:`~koopman_graph.model.GraphKoopmanModel.evaluate` compares snapshots with forecasts
  at whole multiples of ``time_step``. A continuous model warns when the timestamps of the
  data disagree; a discrete one does not.
* ``koopman="parametric"`` has no neighbor coupling in the linear step and is discrete only.
  It accepts the ``"dense"``, ``"row_stochastic"``, and ``"doubly_stochastic"``
  parameterizations. Outside the range of training conditions it extrapolates without warning.
* ``model.spectrum()`` of a parametric model uses the plain average of the operators. For one
  condition, take ``model.koopman.effective_matrix(mu)`` and pass it to
  :func:`~koopman_graph.analysis.compute_spectrum`.
* Switched operators pick a mode from the state in ``fit`` and ``predict``. To switch by the
  clock, call the model one step at a time with ``phase_index`` from
  :func:`~koopman_graph.data.diurnal_phase_index`.
* Continuous graph models compute a matrix exponential of the whole network for each distinct
  interval. See :doc:`matrix_free` for sizes.

Tutorials: `12 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/12_irregular_sampling_continuous_time.ipynb>`__ (uneven sampling), `34 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/34_continuous_networked_operator.ipynb>`__ (continuous time on a graph), `33 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/33_nonstationary_global_local.ipynb>`__ (drifting
systems), `13 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/13_online_adaptation_topology_shock.ipynb>`__ (online updates), `19 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/19_bilinear_control_koopman.ipynb>`__ (bilinear control). API:
:class:`~koopman_graph.operators.ParametricKoopmanOperator`,
:class:`~koopman_graph.operators.ContinuousKoopmanOperator`,
:class:`~koopman_graph.data.ConditioningContext`.
