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
   * - The level follows a daily or weekly cycle
     - :class:`~koopman_graph.data.SeasonalProfile`
     - Example below
   * - The *rules* follow a daily or weekly cycle
     - :func:`~koopman_graph.data.diurnal_control_features` as ``control_inputs``
     - Additive control shifts the state; ``control_mode="bilinear"`` changes the dynamics
   * - Uneven time steps
     - :class:`~koopman_graph.baselines.GraphRateBaseline`, or
       ``dynamics_mode="continuous"``, with ``timestamps``
     - Example below
   * - A few unknown regimes
     - ``koopman="switched"`` or ``"mixture"``
     - A gate on the state picks or blends operators
   * - Slow, unmodeled drift
     - :class:`~koopman_graph.adaptation.RecursiveKoopmanAdapter`, or
       ``koopman="global_local"``
     - Update the operator online, or add a correction from recent states

A daily or weekly course
------------------------

Traffic, demand, and temperature follow the clock. If only their *level* does, subtract the
usual course and model the deviations. :class:`~koopman_graph.data.SeasonalProfile` learns the
course of every node from the training data and adds it back to forecasts. Here 20 nodes with a
weekly course influence their neighbors, and the history is two weeks:

.. code-block:: python

   import math

   import torch

   from koopman_graph.baselines import GraphDMDBaseline
   from koopman_graph.data import GraphSnapshotSequence, SeasonalProfile
   from koopman_graph.metrics import evaluate_forecast

   torch.manual_seed(0)
   nodes, hour = 20, torch.arange(24 * 7 * 5, dtype=torch.float64)
   ring = torch.arange(nodes)
   edges = torch.stack([ring, (ring + 1) % nodes])
   edges = torch.cat([edges, edges.flip(0)], dim=1)
   weekend = (hour // 24) % 7 >= 5
   course = torch.sin(2 * math.pi * hour / 24) * torch.where(weekend, 0.4, 1.0)
   usual = 50 + 10 * torch.rand(nodes) + (5 + 10 * torch.rand(nodes)) * course[:, None]
   state, rows = torch.zeros(nodes, dtype=torch.float64), []
   for _ in hour:
       neighbors = 0.5 * (state.roll(1) + state.roll(-1))
       state = 0.6 * state + 0.3 * neighbors + torch.randn(nodes).double()
       rows.append(state)
   demand = (usual + torch.stack(rows))[..., None]

   week = 24 * 7
   train = GraphSnapshotSequence.from_arrays(demand[: 2 * week], edges)
   test = GraphSnapshotSequence.from_arrays(demand[2 * week :], edges)

   profile = SeasonalProfile.fit(train, period=week)
   model = GraphDMDBaseline(adjacency="random_walk")
   model.fit(train)
   raw = evaluate_forecast(model, test, horizons=(6,)).horizons[0].rmse
   model.fit(profile.transform_sequence(train, start=0))
   rest = profile.transform_sequence(test, start=len(train))
   deviations = evaluate_forecast(model, rest, horizons=(6,)).horizons[0].rmse
   print(f"error 6 hours ahead: {raw:.1f} raw, {deviations:.1f} with the profile")

   forecast = profile.restore(model.predict(rest[0], steps=6), start=len(train) + 1)
   node = float(forecast[5].x[0])
   print(f"node 0 in 6 hours: {node:.0f}, measured {float(test[6].x[0]):.0f}")

.. code-block:: text

   error 6 hours ahead: 7.4 raw, 1.6 with the profile
   node 0 in 6 hours: 66, measured 64

``start`` is the number of time steps since the first training snapshot. A wrong value shifts
the clock, so the methods ask for it unless ``timestamps`` of the same clock tell it. If you
read training and test data from two tables with dates, ``from_frame`` starts both at time 0.
Pass both the same earlier date, for example ``origin="2000-01-01"``, and the profile finds the
time of day by itself.
With timestamps, also tell ``fit`` how long a time step is, for example ``period=24, step=1.0``
for a day in hours, unless the snapshots keep time exactly.

Errors of deviations are errors of the readings, so scores need no conversion. "Last value
held" then means that the last deviation stays.

Few nodes have a long history, so the profile *borrows*. It fits the average shape of the
network to the level and the size of the swings of each node, and after :math:`n` cycles
gives the node's own average the weight :math:`n / (n + 1)`. If a node has only a few readings,
its swings are assumed to be of the usual size. On PEMS07 traffic, with the
error averaged over the next hour in vehicles per five minutes:

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - History
     - 3 days
     - 7 days
     - 14 days
     - 28 days
   * - Raw readings
     - 33.5
     - 33.2
     - 33.1
     - 33.0
   * - Daily profile
     - 27.9
     - 25.1
     - 24.6
     - 24.4
   * - Weekly profile, each node alone
     - –
     - 26.8
     - 23.4
     - 21.2
   * - Weekly profile that borrows
     - –
     - 23.4
     - 22.3
     - 21.0

After one week, a road's own weekly average repeats the training data, so that entry takes the
coefficients of the model from the daily profile.
Here a weekly profile wins from the first full week, because roads are busy at other hours on
weekends. If all days are alike, a daily one is better, since every slot then has seven times
as many readings. Compare both on later data. For less than one cycle, pass the profile of a
similar network, in the same unit, as ``prior``, with ``start`` as above. Without ``period`` the profile holds only the level
of each node, which helps if nodes rest at different values. The record is in
``benchmarks/pems07/results/pems07_seasonal_profile.json``.

The profile assumes that every cycle is alike. Holidays, trends, and slow changes of the course
stay in the deviations. It has seen the training data, so their deviations are smaller than
later ones, and errors on them look too good.

.. _other-periods:

.. rubric:: If you need intervals or noise levels

A profile follows the periods it was learned from. Their deviations from it are smaller than
those of later data, and a model fitted to them expects errors that are too small. On PEMS07
traffic with four weeks of training data, 90% intervals of a network total then contained 76 to
85% of the values. Compare every week with a profile of the other weeks for the fit, and use the
profile of all of them for forecasts, which gave 84 to 93%:

.. code-block:: python

   parts = []
   for first in range(0, len(train), week):
       others = torch.ones(len(train), nodes, dtype=torch.bool)
       others[first : first + week] = False
       usual_course = SeasonalProfile.fit(train, others, period=week)
       own = train.slice(first, first + week)
       parts.append(usual_course.transform_sequence(own, start=first))
   careful = GraphDMDBaseline(adjacency="random_walk").fit(parts)
   print(f"disturbances: {float(careful.noise_levels().process_std):.2f}", end=", ")
   print(f"with one profile: {float(model.noise_levels().process_std):.2f}")

.. code-block:: text

   disturbances: 1.14, with one profile: 0.74

The true value is 1.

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
the rates of change :math:`L` instead. Any interval is then a matrix exponential,
:math:`Z(t + \Delta t) = Z(t)\, e^{L^\top \Delta t}`.

:class:`~koopman_graph.baselines.GraphRateBaseline` fits the rates by least squares. Here heat
spreads along a ring and is measured with noise at random times:

.. code-block:: python

   from koopman_graph.baselines import GraphRateBaseline

   ring = torch.arange(10)
   links = torch.stack([ring, (ring + 1) % 10])
   links = torch.cat([links, links.flip(0)], dim=1)
   laplacian = 2 * torch.eye(10) - torch.eye(10).roll(1, 0) - torch.eye(10).roll(-1, 0)

   def cool(seed, noise=0.02):
       generator = torch.Generator().manual_seed(seed)
       times = (0.1 + 1.4 * torch.rand(25, generator=generator)).cumsum(0)
       start = 5 * torch.rand(10, generator=generator)
       rates = -0.05 * torch.eye(10) - 0.4 * laplacian
       heat = torch.stack([torch.matrix_exp(t * rates) @ start for t in times])
       heat = heat + noise * torch.randn(heat.shape, generator=generator)
       return GraphSnapshotSequence.from_arrays(heat[..., None], links, timestamps=times)

   model = GraphRateBaseline(adjacency="laplacian", dictionary="linear")
   model.fit([cool(seed) for seed in range(8)])
   print(model.summary(["heat"]).split("\n\n")[2])
   test = cool(9, noise=0.0)
   later = model.predict_at(test[0], query_times=[0.5, 7.25])
   print(f"warmest node after 7.25 hours: {float(later[1].x.max()):.2f}")

.. code-block:: text

   Rate of change of each channel:
     d(heat)/dt = -0.05035 (0.0005) heat -0.3949 (0.011) L(heat)
   warmest node after 7.25 hours: 2.39

The true rates are -0.05 and -0.4 per hour, and the standard errors are in brackets. The fit
corrects for measurement noise, which would otherwise distort rates over short intervals. An
oscillation needs about three snapshots per cycle; ``fit`` warns if it finds fewer. Pauses and
bursts of readings do no harm: long intervals are left out if the fastest mode turns or decays
far within them, and ``summary`` tells how many. With *evenly* spaced snapshots, a faster
oscillation can hide behind a slow one without any sign in the data. Uneven times reveal it only
if some intervals are short enough. If the short intervals contradict the rates, ``fit`` warns
and gives no errors.

Rates need movement that is larger than the noise. If each session of readings is so short that
noise hides the change, and long pauses separate the sessions, the rates can come out near zero
with an interval that is too narrow. Then make the sessions longer.

If least squares is not enough, the neural model learns rates with
``dynamics_mode="continuous"``. This is the rotation from above at uneven times:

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

* :class:`~koopman_graph.baselines.GraphRateBaseline` has no delays, because a reading "one
  step earlier" has no fixed meaning at uneven times.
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
:class:`~koopman_graph.data.SeasonalProfile`,
:class:`~koopman_graph.baselines.GraphRateBaseline`,
:class:`~koopman_graph.data.ConditioningContext`.
