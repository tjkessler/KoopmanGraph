Densities of many individuals
=============================

*I can count individuals per place but not tell them apart. How do they move, and where
will they be?*

People in a building, animals in a landscape, floats on the sea: often there are hundreds or
thousands of them, and all you have is how many are where. :mod:`koopman_graph.density` treats
them as a density over a grid. You write down how **one** individual moves, with the
coefficients you do not know. The library turns that into the linear operator that moves the
density, learns the coefficients from counts, and forecasts, also on maps it has not seen.
Nobody has to be tracked.

Use it when

* individuals do not influence each other, or hardly;
* you can say what one of them does: drift, wander, turn, stop, leave;
* a handful of axes describes one individual, for example two coordinates and a heading.

`Tutorial 58 <https://github.com/tjkessler/KoopmanGraph/blob/main/examples/58_lost_at_sea.ipynb>`_
shows all of it on one problem: 28,800 bath toys that fall into the Pacific.

Minimal example
---------------

People walk through a hall of 5 by 5 m at a constant speed. Their heading wanders. A counter
reports how many are in each cell every quarter of a second. First we simulate them, in
continuous space and without any grid:

.. code-block:: python

   import math

   import torch

   from koopman_graph.density import (
       DensityAxis, DensityGrid, DensityModel, DensityRecording, Diffusion, Drift,
       misplaced_share,
   )

   times = torch.arange(13) * 0.25


   def simulate(people, corner, seed, wall=None):
       """Walk at 1 m/s; the heading wanders at 0.5 rad^2/s; walls stop you."""
       rng = torch.Generator().manual_seed(seed)
       place = torch.tensor(corner) + 1.5 * torch.rand(people, 2, generator=rng)
       heading = 2 * math.pi * torch.rand(people, generator=rng)
       path = [place]
       for step in range(1, 301):
           for axis, way in enumerate((heading.cos(), heading.sin())):
               ahead = place.clone()
               ahead[:, axis] = (ahead[:, axis] + 0.01 * way).clamp(0, 5)
               stopped = wall(*ahead.T) if wall else torch.zeros(people).bool()
               place = torch.where(stopped[:, None], place, ahead)
           heading = heading + 0.1 * torch.randn(people, generator=rng)
           if step % 25 == 0:
               path.append(place)
       return {"x": torch.stack(path)[..., 0], "y": torch.stack(path)[..., 1]}

The model gets the counts of 3000 people, a grid, and what one person does. The grid has a
heading axis, because a person walks on in the same direction, although no counter sees it:

.. code-block:: python

   def hall(blocked=None):
       places = [DensityAxis("x", 40, 0, 5), DensityAxis("y", 40, 0, 5)]
       return DensityGrid([*places, DensityAxis.angle("heading", 8)], blocked=blocked)


   grid = hall()
   counts_first = grid.count(simulate(3000, (1.5, 2.0), seed=0))
   recording = DensityRecording(counts_first, times, grid, axes=["x", "y"])

   model = DensityModel(
       [
           Drift("x", "speed", lambda s: torch.cos(s["heading"])),
           Drift("y", "speed", lambda s: torch.sin(s["heading"])),
           Diffusion("heading", "wander"),
       ]
   )
   print(model.fit(recording).report)

.. code-block:: text

   speed   0.9562 +/- 0.006 (+0.017 with half as wide cells)
   wander  0.4286 +/- 0.018 (+0.027 with half as wide cells)

The true values are 1 and 0.5. Both come out a little low, by more than their standard
errors, because the grid blurs the motion. The report says so, too: the numbers in parentheses
are the changes to expect with half as wide cells. See `Choose the grid`_.

Now build a wall that the model has never seen, with one gap, and forecast 50,000 people who
start to its left:

.. code-block:: python

   def wall(x, y):
       return (x >= 2.5) & (x < 2.75) & ((y < 3.5) | (y >= 4.25))


   divided = hall(lambda s: wall(s["x"], s["y"]))
   seen = divided.count(simulate(50_000, (0.5, 2.5), seed=1, wall=wall))
   start = DensityRecording(seen, times, divided, axes=["x", "y"])

   forecast = divided.observe(model.predict(start, times), ["x", "y"])
   error = misplaced_share(forecast, seen, dimensions=2)
   unmoved = misplaced_share(seen[:1], seen, dimensions=2)
   behind = [float(d[22:].sum() / d.sum()) for d in (forecast[-1], seen[-1])]
   print(f"misplaced after 1 s: {error[4]:.3f}, after 3 s: {error[12]:.3f}")
   print(f"if nobody had moved: {unmoved[4]:.3f} and {unmoved[12]:.3f}")
   print(f"behind the wall after 3 s: {behind[0]:.4f} forecast, {behind[1]:.4f} counted")

.. code-block:: text

   misplaced after 1 s: 0.059, after 3 s: 0.061
   if nobody had moved: 0.667 and 0.978
   behind the wall after 3 s: 0.0833 forecast, 0.0917 counted

:func:`~koopman_graph.density.misplaced_share` is the share of people that would have to be
moved to turn one picture into the other.

Describe one individual
-----------------------

Each term has a coefficient and a field. The coefficient is a name if it is to be learned and
a number if you know it. Terms with the same name share it.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Term
     - Meaning
   * - ``Drift(axis, coefficient, field)``
     - Steady motion along an axis at the velocity ``coefficient * field``. Several add up:
       a current plus a push by the wind
   * - ``Diffusion(axis, coefficient, field, kind="walk")``
     - Random steps that spread individuals by ``sqrt(2 * coefficient * field * t)`` in a time
       ``t``. Along a heading: wandering
   * - ``Switch(axis, source, target, coefficient, field)``
     - Change of category at the rate ``coefficient * field``: to stop, to sink, to leave
       through a door

A field is a number, the name of a field of the grid, or a function of the state. The function
gets the centers of all cells and works on them at once. ``s["height"]`` is a field that you
attached to the grid, and ``s.where(status="walking")`` is 1 for that category and 0 elsewhere:

.. code-block:: python

   from koopman_graph.density import Switch

   visitors = DensityModel(
       [
           Drift("x", 1.2, lambda s: s["to_exit_x"] * s.where(status="walking")),
           Diffusion("x", "sway", lambda s: s.where(status="walking")),
           Switch("status", "walking", "looking", "stop"),
           Switch("status", "looking", "walking", "go"),
           Switch("status", "walking", "left", 5.0, lambda s: 1.0 * (s["x"] > 9)),
       ],
       coefficients={"sway": 0.2, "stop": 0.1, "go": 0.05},
   )
   corridor = DensityGrid(
       [
           DensityAxis("x", 50, 0, 10),
           DensityAxis.categories("status", ["walking", "looking", "left"]),
       ],
       fields={"to_exit_x": 1.0},
   )

Because the terms belong to the individual and not to the grid, the same model runs on any grid
that has their axes and fields.

**If the diffusivity changes along its own axis**, two kinds of motion differ. With
``kind="walk"``, everybody takes random steps whose size depends on the place, so that many gather
where the steps are small. That is what a simulation with ``x += sqrt(2 * D(x) * dt) * noise``
does. With ``kind="mixing"``, a uniform density stays uniform, as for particles that a fluid stirs.

**The ends of an axis are walls** unless it is periodic. Make the axis longer than the place you
watch if individuals can walk out of it, and put NaN into the counts beyond. If leaving is final,
give them a category for it, as above.

What the counts may leave out
-----------------------------

:class:`~koopman_graph.density.DensityRecording` says how counts and grid belong together. One
snapshot is enough for a forecast; a fit needs at least two.

* **Hidden axes.** ``axes=["x", "y"]`` means that only these are counted. At the start,
  individuals are spread evenly over the hidden axes. If you know better, pass
  ``start_weights``, for example ``lambda s: s.where(status="walking")``. The spread at the start
  is not learned.
* **Merged cells.** ``groups={"status": [0, 0, 1]}`` counts the first two categories together.
  ``groups={"x": torch.arange(40) // 4}`` is for a counter that is coarser than the grid, and
  ``groups={("x", "y"): room}`` for one counter per room, where ``room`` holds the number of the room
  for every cell of the map.
* **Cells that nobody watched.** Put NaN there. The fit uses the shares among the watched cells.
  In the first snapshot, every cell must be watched where ``start_weights`` are not zero. If that is
  impossible, pass the density at the ``start``.
* **People in walls.** If walls do not follow the edges of the cells, some individuals fall into
  blocked cells. ``grid.count(positions, nearest=True)`` counts them in the nearest free cell.
* **Overlooked individuals.** The coefficients stay right if individuals are overlooked equally
  often everywhere, because only the shares between the cells count. Their standard errors grow,
  because the start is less certain. Pass the true number as ``population`` if you know it. Otherwise
  it is estimated from how much the totals vary.
* **Changing surroundings.** Pass one grid per interval if a door closes or the wind turns.

**If everybody in a watched cell is counted**, say so with ``complete=True``. Then the totals count,
too: whoever is missing must have gone somewhere else. That is how a fit learns how fast individuals
leave. The first snapshot must then show everybody, or you give a ``start`` and the ``population``. Nobody has to count those who left. Their column holds NaN, and since everybody was inside at
first, ``start_weights`` puts them there:

.. code-block:: python

   leaving = torch.linspace(0, 12, 7)
   inside = lambda s: s.where(status=["walking", "looking"])  # noqa: E731
   begin = torch.zeros(corridor.shape)
   begin[5:20, 0] = 1
   counts = 2000 * visitors.predict(begin, leaving, corridor)
   counts[..., 2] = math.nan
   watched = DensityRecording(counts, leaving, corridor, start_weights=inside, complete=True)
   print(f"counted inside: {watched.totals[0]:.0f} at first, {watched.totals[-1]:.0f} later")
   print(DensityModel(visitors.terms).fit(watched).report)

.. code-block:: text

   counted inside: 2000 at first, 688 later
   sway  0.2 +/- 0.01 (-0.0017 with half as wide cells)
   stop  0.1 +/- 0.004 (+0.00011 with half as wide cells)
   go    0.05 +/- 0.0043 (+0.00011 with half as wide cells)

Several recordings, also from different maps, can be fitted together: ``fit([first, second])``.

Ask about the future
--------------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Method
     - Answers
   * - ``predict(start, times, grid)``
     - Where is everyone at these times?
   * - ``arrival_probability(goal, elapsed, grid)``
     - What is the chance to have reached a goal by then, from every starting cell?
   * - ``mean_arrival_time(goal, grid)``
     - How long does it take on average? ``inf`` if some never arrive
   * - ``expected_value(function, elapsed, grid)``
     - What is the mean of any function of the later state?
   * - ``long_run(grid, start=None)``
     - Where does the crowd settle, or where does everyone end up?
   * - ``spectrum(grid)``
     - How fast does the crowd forget where it started?

The second to fourth look at the future of one individual and answer for all starting cells in
one calculation. They use the transpose of the operator that moves the density, which is the
Koopman operator. The last two and ``mean_arrival_time`` need SciPy:
``pip install "koopman-graph[density]"``.

.. code-block:: python

   def out(s):
       return s.where(status="left")


   middle = corridor.axis("x").locate(torch.tensor(5.0))
   chance = visitors.arrival_probability(out, [10, 60], corridor)[:, middle, 0]
   mean = visitors.mean_arrival_time(out, corridor)[middle, 0]
   print(f"from the middle, out within 10 s: {chance[0]:.2f}, within 60 s: {chance[1]:.2f}")
   print(f"mean time: {mean:.1f} s")

.. code-block:: text

   from the middle, out within 10 s: 0.77, within 60 s: 0.97
   mean time: 10.7 s

Check the model
---------------

Use a second recording that starts elsewhere.

* :meth:`~koopman_graph.density.DensityModel.goodness_of_fit` compares counts and forecast by
  a chi-square statistic, divided by the value that chance alone would lead to. A ratio near 1
  means that the counts look like chance around the forecast. It is a little higher on a second
  recording, because the learned coefficients are not exact. ``grid_ratio`` estimates how much the
  blur of the grid adds, right to about a factor of two. If that is most of what is beyond 1, use
  narrower cells before you doubt the terms.
* :meth:`~koopman_graph.density.DensityModel.log_likelihood` compares models: the higher one
  forecasts better.
* :attr:`~koopman_graph.density.DensityModel.report` has standard errors. They allow for the
  fact that the same individuals are counted again and again. ``undetermined`` lists
  coefficients that the counts cannot tell.

.. code-block:: python

   second = grid.count(simulate(3000, (3.0, 3.0), seed=2))
   second = DensityRecording(second, times, grid, axes=["x", "y"])

   flat = DensityGrid(grid.axes[:2])  # no heading: people only spread
   spread = DensityModel([Diffusion("x", "mixing"), Diffusion("y", "mixing")])
   spread.fit(DensityRecording(counts_first, times, flat))
   second_flat = DensityRecording(second.counts, times, flat)

   right, wrong = model.goodness_of_fit(second), spread.goodness_of_fit(second_flat)
   print(f"with heading:    {right.ratio:.1f}, blur of the grid {right.grid_ratio:.1f}")
   print(f"without heading: {wrong.ratio:.1f}, blur of the grid {wrong.grid_ratio:.1f}")

.. code-block:: text

   with heading:    1.1, blur of the grid 0.1
   without heading: 26.2, blur of the grid 0.0

Choose the grid
---------------

A cell forgets where in the cell an individual is, which blurs motion. A forecast moves drift in
time steps. In each step, individuals cross as many whole cells as their speed says, and one more
with about the probability that is left over. That chance is the blur.

* **With diffusion along an axis**, the blur is deducted from it.
* **Without it**, as for the walkers above, there is nothing to deduct it from.
  :meth:`~koopman_graph.density.DensityModel.grid_blur` returns the diffusivity that remains. It
  shrinks at least in proportion to the cells. If the grid changes, pass all of them.
* **Where anything changes from cell to cell**, on any of the grids of a recording, steps are short, so
  that nobody skips a door or a strip of mud. Then more blur remains, up to half a cell times the
  speed. A single such place shortens the steps everywhere. Errors at an abrupt edge shrink slowly
  with the cells; a ramp over a few cells helps.

Cells should be small compared with the shape of the crowd, with the distance that an individual
walks before it turns, and with everything on the map that matters.

The report of a fit estimates how the coefficients would change with half as wide cells. If that is
much more than the standard errors and the coefficients themselves matter to you, use narrower
cells. Here the estimates from 20 cells foresee what 40 cells change:

.. code-block:: python

   def walkers(cells):
       places = [DensityAxis(name, cells, 0, 5) for name in ("x", "y")]
       grid = DensityGrid([*places, DensityAxis.angle("heading", 16)])
       counts = grid.count(simulate(3000, (1.5, 2.0), seed=0))
       recording = DensityRecording(counts, times, grid, axes=["x", "y"])
       return DensityModel(model.terms).fit(recording, initial=model.coefficients).report


   coarse, fine = walkers(20), walkers(40)
   for name in ("speed", "wander"):
       change = fine.coefficients[name] - coarse.coefficients[name]
       print(f"{name}: {coarse.coefficients[name]:.2f} with 20 cells, "
             f"change expected {coarse.grid_shifts[name]:+.2f}, found {change:+.2f}")

.. code-block:: text

   speed: 0.93 with 20 cells, change expected +0.03, found +0.03
   wander: 0.36 with 20 cells, change expected +0.10, found +0.06

For forecasts on the grid of the fit, use the coefficients as they are, because they make up for a
part of the blur.

Start individuals over an area of several cells. If all of them start in one cell, the model spreads
them over it.

How it works
------------

The terms define a rate :math:`q_{ij} \ge 0` of moving from cell :math:`i` to a neighboring cell
:math:`j`. If individuals move independently, the density :math:`p` obeys a linear equation,
although the paths are irregular and the fields may be nonlinear:

.. math::

   \dot p_j = \sum_i p_i\, q_{ij} - p_j \sum_i q_{ji} .

What leaves one cell enters another, so the total is conserved and no density turns negative. This
operator is known as the Perron-Frobenius or transfer operator. Estimating it cell by cell from
tracks is Ulam's method, which :class:`~koopman_graph.baselines.UlamTransferOperatorBaseline` offers
for one trajectory. Here a few coefficients determine all rates, so counts are enough and the result
applies to other maps.

* **Rates.** Drift that diffusion balances within a cell is combined with it by exponential fitting
  (Scharfetter and Gummel, 1969). Faster drift is moved over whole cells in time steps, alternating
  with everything random (Strang splitting), which is exponentiated by uniformization (Jensen, 1953).
  Both only add up nonnegative numbers.
* **Learning.** Given the first snapshot, the counts of a later one are multinomial with the forecast
  as probabilities. The sum of these log-likelihoods is maximized by Fisher scoring with exact
  derivatives. The standard errors are those of a composite likelihood (Varin, Reid, and Firth,
  2011), with the covariance between snapshots computed from the model.

Learning movement from counts without identities is the subject of collective graphical models
(Sheldon and Dietterich, 2011), which estimate how many individuals moved between each pair of
places.

Limits
------

* **Individuals must be independent.** Crowding, following, and avoiding make the rates depend on the
  density, and the equation is no longer linear. The goodness of fit may not notice weak interaction.
  Individuals that move in groups raise its ratio, and standard errors are then too small.
* **The start is taken as counted.** With few individuals it is only a rough picture of where a
  larger crowd would start.
* **Everyone follows the same rule.** If individuals differ, for example in speed, give them a
  category or an axis for it. If nobody can see it, the shares at the start must be known. To find
  them, fit with several ``start_weights`` and compare ``report.log_likelihood``.
* **The number of cells grows quickly.** With 20 cells per axis, three axes have 8000 cells, four
  160,000. A forecast takes seconds for 100,000 cells and typical times. A fit makes some tens to
  hundreds of forecasts, more if it has to find its own start. Fit on a coarse grid first and pass the
  result as ``initial``.
* **Standard errors cover chance only**, not the blur of the grid or missing terms. Forecasts come
  without error bands.
* **Nobody enters.** Individuals can leave through a :class:`~koopman_graph.density.Switch`, but the
  model has no source of new ones.
* **The search for coefficients may end at a local maximum.** It tries several scales and signs, and
  explains the early snapshots first. In tests with random models of up to five coefficients it failed
  in about 1 of 100. If a value looks absurd, pass ``initial`` and compare
  ``report.log_likelihood``. If nobody sees the heading, walking forward and walking backward look the
  same, and the fit returns a positive speed.
* **Few headings are coarse directions.** With 8 of them, steady walkers go in 8 directions. Use more
  if individuals turn little during a forecast.
* **Models are not saved.** Terms contain your functions. Save ``coefficients`` and pass them to a
  new :class:`~koopman_graph.density.DensityModel`.

References
----------

* S. M. Ulam, *A Collection of Mathematical Problems* (1960).
* D. L. Scharfetter and H. K. Gummel, *Large-signal analysis of a silicon Read diode oscillator*
  (1969), `doi:10.1109/T-ED.1969.16566 <https://doi.org/10.1109/T-ED.1969.16566>`_.
* A. Jensen, *Markoff chains as an aid in the study of Markoff processes* (1953),
  `doi:10.1080/03461238.1953.10419459 <https://doi.org/10.1080/03461238.1953.10419459>`_.
* C. Varin, N. Reid, and D. Firth, *An overview of composite likelihood methods*, Statistica Sinica
  21 (2011).
* D. Sheldon and T. Dietterich, *Collective graphical models*, Advances in Neural Information
  Processing Systems 24 (2011).
