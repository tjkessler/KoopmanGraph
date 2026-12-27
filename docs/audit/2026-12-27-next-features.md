# What KoopmanGraph should add after 0.21.0

Literature review with tests, 2026-12-27, for version 0.21.0. Revised in three rounds of adversarial review.

**Status.** Item 1 was built on the same day (see `CHANGELOG.md`). Building it changed how the growth of the recordings is measured:
the definition in section 1 below raised 39 false alarms in 232 good forecasts of epidemics with quadratic terms, the example of the
README, where the old check had 3. The library compares how fast the *changes* of the *observables* grew instead. If the state grows by a factor g, its squares
grow by g², in the data as in the model. That leaves the 3 false alarms. On 1,816 forecasts, the check now notices 218 of 223 that exploded, instead of 170, with
25 instead of 13 false alarms among 1,337 good ones (`growth_check_wide.py`).
The comparison is skipped with control inputs and if most snapshots lie in recordings too short to show growth. One jump in the recordings can still hide a wrong
model. A second adversarial reviewer accepted the change in the third round.

Item 2 was built on the same day as well: `sequence.part(nodes)`, `from_frame(..., allow_unrecorded=True)`, and a report of the nodes that
count. Building it showed two defects that section 2 had missed, because its data were centered at zero and it did not use the search:

- `GraphRateBaseline` follows the whole network over an interval, so the values that filled the place of a never recorded node changed the
  rates. At a level of 300 with zeros as fill, the coupling was -0.75 instead of -0.5.
- `select_graph_dmd` compared settings mostly at nodes whose surroundings nobody knows. In 40 cases without large hubs, the repaired search is better by a
  factor of 1.5 or more in 20 and worse in 9, up to 40 times where both errors are small (`partly_recorded_search.py`). With large hubs, settings can only be compared on nodes with few links. A search that
  relied on them alone was worse than before, so the library keeps the old way there and warns. `GraphRateBaseline(adjacency="laplacian")` forecast better than the chosen model in all 30 cases
  with large hubs and in 30 of the 40 others. In all five systems, influence adds up over links.

**On measured data the gain is small.** In platoons of real cars, some without a logger, keeping these cars in the graph lowered the error of the speed by at most
about 5% against removing them, and raised it by 2% in one of four settings. Linking each car to the next recorded one ahead was better than both, by 6 to 24%
(`partly_recorded_platoons.py`). The clear gains in section 2 are those of simulated physics with known equations. A third adversarial reviewer accepted
the change in the third round.

## Short answer

Recent papers push control, online adaptation, Bayesian updates, pairwise terms, and
structure-preserving fits. I tested what these would bring to the least-squares model that the library
recommends first. None earns a large feature now. Two smaller things do:

| | Add | Why | Size |
|---|---|---|---|
| **Now** | | | |
| 1 | Repair the growth check (a defect) | If a hub has no sensor, forecasts can explode without a warning | Small |
| 2 | Support for partly recorded networks | Leaving out unrecorded neighbors biases the coupling, and the docs do not say so | Small |
| **Later** | | | |
| 3 | A stable least-squares fit of rates | Only if you forecast networks with very large hubs | Medium to large |

Do 1 before 2, because 2 leads users straight into the defect.

**What the evidence can bear.** All three rest on simulated dynamics. The large networks are the
layout of the IEEE 118-bus grid and the *import graphs of Python packages* (SciPy, PyTorch Geometric, SymPy) from the
size-transfer study. Those have large hubs, but nobody has measured dynamics on them. The ideas that I tested on
real data are in the lists below, because none of them held up well enough.

## 1. Repair the growth check

`predict` should warn if modes grow on a graph and did not in training. For "in training" it takes the
*model's* growth on the training graphs, not that of the *recordings*. If the model already explodes on a
training graph, the check takes growth for normal.

This happens when a hub in the training graph has no readings. The fit leaves out its rows, so
nothing constrains the model there. Heat on 80 nodes, one hub with about 41 links and no sensor
(`silent_growth.py`):

| | Hub measured | Hub without sensor |
|---|---|---|
| Largest true value at any time | 2.2 to 3.2 | the same |
| Largest forecast after 20 steps, `GraphDMDBaseline` | 0.2 to 0.4 in 5 of 6 cases, 4,650 in one | 8.6 million to 74 million in 6 of 6 |
| Warnings in `fit` and `predict` | none | none |

**The repair:** take the *smaller* of two growth rates as the reference, that of the model in training and
that of the recordings. Every warning that either gives is then kept.

| Test | Failed | Noticed today | Noticed after the repair | False alarms, today and after |
|---|---|---|---|---|
| Large networks after fits to recorded parts (`growth_reference_wiring.py`) | 48 of 120 | 0 | 48 | 0 and 0 of 72 |
| Systems that cool, warm, or grow (`growth_reference_growing.py`) | 232 of 360 | 218 | 228 | 4 and 5 of 128 |
| Five systems on 60 nodes (`growth_reference.py`) | 1 of 360 | 0 | 1 | 0 and 0 of 359 |

Do not use the recordings alone, as I first proposed. Readings that cool or warm toward a common value then
look as if they grew, and only 200 of the 232 failures are noticed.

Growth of the recordings here means: the distance of the readings from their overall mean, compared between any two moments at
least a quarter of a recording apart, as a factor per step. Compare only nodes measured at *both* moments. My first version
dropped every node with a gap, and with 10% of the readings missing it saw growth of up to twofold per step in data that
decay (`growth_reference_gaps.py`).

`select_graph_dmd` uses the same reference for its guard and needs the same change. A warning in `fit` would
help too, if the model grows on its own training graph and the recordings do not.

**Limits.** The check stays blind if the recordings themselves grow as fast as the wrong model, and it needs
tenfold growth over the forecast, so smaller errors pass. I did not test kinds, uneven
time steps, or `select_graph_dmd` with the repaired guard.

## 2. Support for partly recorded networks

Often only part of a network has sensors. If you pass that part alone, nodes at its edge seem to
have fewer links than they have. The library already has the means for a remedy: add the unrecorded neighbors as nodes
without readings, and the fit skips nodes whose neighborhood is incomplete. I found no page of the docs that says so, and
one error message advises the opposite ("Remove nodes without data from the graph", `graph_dmd.py`).

Fits to eight recorded parts of a network, forecasts of the whole one over 20 steps, `"laplacian"` coupling, squared error relative to the
variance (`partial_network.py`). On the layout of the IEEE 118-bus grid, medians of three cases:

| System | `GraphRateBaseline`: part alone | Neighbors marked | `GraphDMDBaseline`: part alone | Neighbors marked |
|---|---|---|---|---|
| Diffusion | 0.0019 | 0.00004 | 0.0030 | 0.00014 |
| Kuramoto | 0.015 | 0.007 | 0.019 | 0.012 |
| Circuit | 0.0021 | 0.0010 | 0.0060 | 0.0019 |
| Swing equation | 0.019 | 0.006 | 0.023 | 0.005 |
| Heat radiation | 0.060 | 0.065 | 0.048 | 0.052 |

On two import graphs with hubs of 200 and 256 links, the two classes differ:

| 30 cases, 6 per system | Failed: part alone | Neighbors marked | Warned: part alone | Neighbors marked |
|---|---|---|---|---|
| `GraphRateBaseline` | 6 (all swing equation) | **0** | 3 | 0 |
| `GraphDMDBaseline` | 30 | 30 | 30 | **0** |

So with large hubs, marking helps `GraphRateBaseline`, except that its error for heat radiation grows from 0.03 to 0.19. It does not rescue
`GraphDMDBaseline`, and it silences the warning. That is the defect of item 1. With `"random_walk"` averages, marking changes
little, and the swing equation cannot be forecast well either way.

**Smallest version.** A method such as `sequence.part(nodes)` that cuts out the recorded nodes and
marks their unrecorded neighbors, a report of how many rows are left, a better error message, and a section in the
docs that recommends `GraphRateBaseline` if there are large hubs. It is no cure for very large ones: on SymPy's import graph, which is not in these
tables, it failed in 5 of 5 cases of the swing equation with marked neighbors (item 3).

**Limits.** It costs rows: 74% of the recorded nodes had complete neighborhoods on the IEEE layout, 20 and 37% on the
two import graphs, and 2% on that of SymPy (`partial_network_rows.py`). The size-transfer study of this
project found the effect first; the library does not yet make use of it.

## 3. A stable least-squares fit of rates

No least-squares fit of a *graph* operator in the library guarantees stability. Per node there is one
(`solver="constrained_ls"`). The dissipative fit from the size-transfer paper gives the guarantee on
every undirected graph, but it exists only in `benchmarks/size_transfer`.

Swing equation, 20 forecasts: five draws on each of four networks (`stable_rates.py`):

| | Failed | Median error |
|---|---|---|
| `GraphDMDBaseline` | 15 | very large |
| `GraphRateBaseline` | 6 | 0.047 |
| Dissipative fit | **0** | **0.014** |

**Limits.** Five of the six failures are on SymPy's import graph, whose largest hub has 568 links. On the layout of
the IEEE 118-bus grid, where no node has more than 9, all three are equally good. In the records of the size-transfer study,
plain rates never exploded for the four other systems. Over 100 steps, errors for heat radiation exceed 1, but equally often with the
dissipative fit. The fit is iterative and has no standard errors. A related
convex method (Ehrhardt and Zinihi) can cost much accuracy, depending on its metric. After item 1, users get a
warning in five of the six failed cases (`growth_reference_rates.py`).

## Wait for data

**Levels of nodes.** Nodes often settle at levels that no input explains: a careful driver keeps a longer gap.
`SeasonalProfile.fit(recording)` without a period already stores the level of every node, also on a new network, so one could let
`select_graph_dmd` try it. I ran this proposal on real car platoons: ridge weight and levels chosen on held-out drives, levels of the new
platoon from its first minute (`node_levels_chosen.py`). The error changed by +2% on other orders of five cars, and by 0% on longer
platoons, where the search never picked levels.

- Used always, `SeasonalProfile` changed the error by -11 to -31% on other orders, by -2 to -7% on longer platoons, and by -3 to +3% if
  training recordings that may be parts of test platoons are left out (`node_levels_library.py`). One unusual drive carries
  the whole gain on other orders, and all 95% intervals there include zero.
- Constants estimated from the errors of the model did better on longer platoons (-11 to -19%, or -5 to -13% with the strict choice,
  `node_levels.py`). That is a new estimator, tested on one kind of system.
- Published results on real traffic point the same way. Cini et al. moved forecasters to a new network. With one week of data, refitting
  only the node-specific part of a mixed model beat refitting all of a purely shared one on all four networks (22.2 against 23.8 on
  PEMS07). Those parts are learned vectors, which can do more than a constant.

Worth doing now: a docs section on `SeasonalProfile` for a new network whose nodes rest at other levels. It should warn about short
histories: with levels from 30 s instead of a minute, the error of single drives became up to three times as large.

**Terms in which inputs or known node properties multiply the state** (bilinear models). Neural models have
`control_mode="bilinear"`; the least-squares model has nothing like it. In simulations the gain is large: the error of
a heat network with controlled flow fell from 0.045 to 0.0003. With known inertia and damping, it fell from 0.050 to 0.005
if they vary fourfold, and from 0.009 to 0.004 if they vary by half (`products_with_inputs.py`). The two
tests on real data that I read call for caution. On a heater whose inputs simply add, a bilinear model did worse than a linear one (0.50
against 0.35 °C). On a diesel engine, the standard bilinear model diverged on test data. A generalized form, with separate lifting functions for
the state and for the part that multiplies the inputs, beat the linear one (R² 0.94 and 0.91 against 0.92 and 0.83). All three had optimized lifting. Build it when a user brings a system with a known product, and only behind a
held-out comparison.

**Fitting the whole forecast instead of one step.** The gain is small and mixed. With the ridge weight chosen on held-out drives, the
error changed by -4% (95% interval -7 to 0) and -6% (-8 to -3, strict choice) on longer platoons. On other orders it changed by
+12% (-6 to +20), but by -3% without the one unusual drive, and 6 of 8 drives were better (`whole_horizon_fair.py`). On traffic it changed by 0.1%. In simulations it often beat the one-step fit, but
`GraphRateBaseline`, which exists, was about as good or better on four of five systems (`whole_horizon_simulated.py`). It is not
convex and has no error bars.

## Tested and not recommended now

| Idea, with a recent example | Result here | Data |
|---|---|---|
| Quadratic products of neighboring states (compare Peng et al.) | Better by 15 to 34% on two orders of cars. On the third they diverge, and with limits they are worse for two of three ridge weights. No gain on longer platoons | Real |
| Adapt all coefficients to a new network (compare MetaKoopman) | About as good as constants per node, and it changes the modes | Real |
| Choose the strength of adaptation by plain Bayesian evidence | Worse than no adaptation on other orders (3.1 against 2.2 m/s for the last car) and no clear gain on longer platoons (0.62 against 0.61). It takes successive errors for independent and gives the old data almost no weight. A discount for that may repair it | Real |
| Update the operator as data arrive (many papers). `RecursiveKoopmanAdapter` does it for per-node operators; this is about the least-squares graph model | 0.3% over ten weeks of traffic. Refreshing the seasonal profile gives 5 to 8%, which is possible today | Real, one network |
| A controller for networks | Not needed: `state_space` and three lines of SciPy cut the squared frequency deviations of an unseen grid by 50 to 62% | Simulated |

The first row bears on a question that the audit of 2026-12-23 left open: pairwise terms were to wait for
a test on real data. This was one such test, with quadratic products on one kind of system. It does not support
them. It says nothing about other terms, such as sines, on other systems.

## How this was done

I listed 769 arXiv papers from March to December 2026 that match searches for Koopman, dynamic mode decomposition,
and network dynamics, read all titles since June, about 40 abstracts, and the relevant parts of 13 papers.
Then I tested candidates on the code. I started from the three earlier rankings of this month and did
not repeat what they settled.

An adversarial reviewer then tried to refute the first draft and rejected it. The review corrected the repair in item 1, showed the
limits of item 2, and overturned my verdict that fits to the whole forecast are worse. It also removed what was my third recommendation, levels of
nodes: `SeasonalProfile` already has them, and letting a search choose them on held-out drives gained nothing.

**Not covered.** Paywalled journals. User requests: the evidence is papers and tests, not users. Real power
grids: no recordings with a known network were at hand. All platoon tests use one kind of system, and I tried several
variants on the same drives, so small gains there may be optimistic. A small gain may also have been missed: there are only 8 and 14 to 20 test drives.

The scripts and their output are in [`2026-12-27-next-features/checks`](2026-12-27-next-features/checks/). Those on platoons need
the two files named in `benchmarks/measured_networks/platoons.py`, with their folder in the variable `PLATOONS`.

## Sources

- Node-specific parameters: [Cini et al. 2023](https://arxiv.org/abs/2302.04071), Table 5;
  also [Butera et al. 2024](https://arxiv.org/abs/2410.14630), Table 3.
- Adaptation: [MetaKoopman, 2026](https://arxiv.org/abs/2607.26345).
- Products with inputs: [tutorial with a real heater, 2026](https://arxiv.org/abs/2612.13371), Table II;
  [diesel engine, 2026](https://arxiv.org/abs/2602.15422), Table III.
- Whole forecasts: [multi-step least squares, 2026](https://arxiv.org/abs/2601.11901) (abstract only).
- Structure-preserving fits: [Ehrhardt and Zinihi 2026](https://arxiv.org/abs/2611.27730), Table 1.
- Pairwise terms: [Peng et al. 2026](https://arxiv.org/abs/2606.17797).
- Partly recorded networks and the dissipative fit: `benchmarks/size_transfer/README.md`.
