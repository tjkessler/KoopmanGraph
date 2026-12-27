# Does a shared linear rule transfer between real networks?

Until now, the claim that one rule fitted on some networks forecasts another was tested on
simulations only. Here it meets measurements.

**In short:** sometimes. A rule fitted to platoons of 3 to 7 cars forecasts platoons of 9 to 11 cars
better than every rival, and about as well as a rule fitted to these. For five cars in another order,
the rule missed the mark set beforehand on all three orders. In hindsight, one drive with two to
three times the usual time gaps explains most of this. On electronic circuits, the rule transfers to
three of four wirings, but knowing the wiring lowers the error by a few percent only, and raises it
on the fourth. Of nine criteria, four failed, and five were met.

## The tests and their criteria

Criteria 1 to 6 were written on 2026-12-26, after looking at the format of the data and before
fitting anything. They go back to a plan of 2026-12-23
(`docs/audit/2026-12-feature-gaps/real_data.md`) with these changes: the error counts over 30 s
instead of at 30 s, the model gets 2 s of history instead of 10 s, and the fourth criterion asks
about intervals instead of amplification. Criteria 7 to 9 were written after a review had shown that
the first test of longer platoons was wrong, and before the new one was computed. The repository
cannot prove these dates, because everything was committed together.

**Platoons of cars** (`platoons.py`). Every car follows the one ahead, so the graph is a chain and is
known. The model gets 2 s of all cars, and the speed of the leading car throughout. It forecasts gap
and speed of every follower over 30 s without correction. Time steps are 0.5 s. Only stretches in
which every car drives at least 5 m/s count.

- *Other orders:* 8 drives of 5 cars in 3 orders on the AstaZero track. Fit on two orders, forecast
  the third.
- *Longer platoons:* 106 recordings from the ZalaZone tracks. Fit on all of 3 to 7 cars, forecast
  those of 9 to 11 cars.

| | The claim fails if | Verdict |
|---|---|---|
| 1 | in another order, the shared rule does not beat both a rule without neighbors and the shifted speed of the leader by 20% in the speed error of the last car, on each of the three orders | **failed** |
| 2 | the true order does not beat wrong orders there | **failed** |
| 3 | in another order, the error of the shared rule is more than twice that of rules for each car | met |
| 4 | the 90% intervals from the fit contain the speed of the last car less than 80% of the time | **failed** on the orders, met on longer platoons |
| 7 | on longer platoons, the last car is not clearly better than with the shifted leader and with a rule in which all cars read the leader (the 95% interval of the difference includes zero) | met |
| 8 | the true order is not clearly better than the median of five wrong orders there | met |
| 9 | a shared rule fitted to the long platoons themselves is more than 10% better | met |

**Electronic oscillators** (`circuits.py`). 28 chaotic circuits, wired in different ways, at 12
coupling strengths from none to nearly full synchrony. Fit on three wirings, forecast the fourth, at
the same coupling strength.

| | The claim fails if | Verdict |
|---|---|---|
| 5 | there is no range of coupling strengths in which the true wiring lowers the error over a quarter of a cycle by at least 5% against both no wiring and wrong wiring, on all four held-out networks | **failed** |
| 6 | without coupling, the true wiring seems to help by more than 1% against both, which would show a fault of the test | met |

## Results: longer platoons

Error of the speed over 30 s in m/s (root mean square), 28 recordings to fit and 20 to forecast, 134
forecasts. "Wrong order" is the median of five random orders in which every car
behind the first follower reads another car than the one ahead:

| Rule | Last car |
|---|---|
| nothing changes | 1.82 |
| own past only | 1.71 |
| shifted leader | 1.19 |
| all read the leader | 1.05 |
| wrong order (median of 5) | 1.14 |
| shared rule | 0.77 |
| shared rule fitted to the test drives | 0.79 |

The shared rule is better by these percentages for the last car, with 95% intervals from drawing
recordings with replacement:

| Rival | All short platoons (the test) | Strict choice |
|---|---|---|
| shifted leader | 35% (23 to 45) | 28% (19 to 34) |
| all read the leader | 27% (9 to 40) | 20% (8 to 29) |
| wrong order (median of 5) | 32% (25 to 41) | 22% (13 to 28) |
| own past only | 55% (48 to 60) | 43% (31 to 54) |
| shared rule fitted to the test drives | 2% (-1 to 6) | -9% (-21 to 2) |

- **The rule carries over to longer platoons.** It beats the shifted leader in 18 of 20 recordings,
  and is as good as a rule fitted to the long platoons. Its 90% intervals contain 90% of the
  speeds of the last car.
- **"Strict choice"** leaves out 11 training recordings that could be later parts of a test platoon
  whose first cars are missing from the files. The criteria are met without them, too, but a rule
  fitted to the long platoons is then 9% better.
- *An earlier version of this test was wrong.* It joined pairs of cars by their position in the file.
  Gaps in the record broke the chains, so its "platoons of 4 to 6 cars" were pieces of platoons of 6
  to 11 cars. Recordings are now put together by exact alignment in time.

How much depends on the ridge weight? The search had to choose between 1e-6 and 0.01 with drives held
out of the training data, and chose 0.01, also for the strict choice. This table was computed afterwards, with the same two hops and four delays
for all rules:

| Ridge weight | Shared rule | Better than the shifted leader | Better than all reading the leader | Better than wrong orders |
|---|---|---|---|---|
| 1e-08 | 1.00 | 16% (7 to 24) | 5% (-12 to 16) | 13% (6 to 19) |
| 1e-06 | 0.99 | 17% (8 to 24) | 6% (-11 to 16) | 13% (6 to 19) |
| 0.0001 | 0.81 | 32% (20 to 42) | 23% (5 to 36) | 26% (19 to 35) |
| 0.001 | 0.83 | 31% (19 to 40) | 22% (4 to 34) | 26% (20 to 34) |
| 0.01 | 0.77 | 35% (23 to 45) | 29% (15 to 41) | 38% (30 to 44) |
| 0.1 | 0.89 | 26% (10 to 40) | 26% (11 to 39) | 37% (27 to 45) |

With all short platoons, criteria 7 to 9 are met from 1e-4 to 0.1. With less, the rule still beats the
shifted leader and wrong orders, but no longer clearly a rule in which all cars read the leader. The
default of `GraphDMDBaseline` is 1e-8, and `select_graph_dmd` tries 1e-8 and 1e-4 by itself. With 0.1,
the 90% intervals contain only 77% of the values.

The strict choice has fewer data and needs more ridge. All three criteria are met with 0.01, which the
search chose, and with 0.1. With 1e-6 or less, the shared rule is no better than the
shifted leader, and worse than a rule in which all cars read the leader and than wrong orders:

| Ridge weight | Shared rule | Better than the shifted leader | Better than all reading the leader | Better than wrong orders |
|---|---|---|---|---|
| 1e-08 | 1.24 | -3% (-11 to 5) | -17% (-33 to -8) | -12% (-22 to -1) |
| 1e-06 | 1.24 | -3% (-11 to 6) | -16% (-32 to -7) | -12% (-21 to -1) |
| 0.0001 | 0.99 | 18% (9 to 24) | 6% (-10 to 17) | 10% (0 to 16) |
| 0.001 | 0.96 | 20% (11 to 26) | 9% (-7 to 20) | 13% (4 to 19) |
| 0.01 | 0.86 | 28% (19 to 34) | 20% (8 to 29) | 26% (21 to 32) |
| 0.1 | 0.83 | 31% (15 to 44) | 27% (11 to 42) | 36% (25 to 46) |

## Results: other orders

Error of the last car, in m/s, for each held-out order. For five cars, two of the five random orders
are the same, so the median is one of four:

| Rule | 1-0-2-3-4 | 1-3-2-4-0 | 1-4-2-0-3 |
|---|---|---|---|
| nothing changes | 6.17 | 4.77 | 5.21 |
| own past only | 4.89 | 3.86 | 4.76 |
| shifted leader | 2.08 | 2.03 | 2.05 |
| all read the leader | 1.96 | 1.45 | 2.32 |
| wrong order (median of 5) | 1.89 | 1.67 | 2.46 |
| shared rule | 1.86 | 1.71 | 3.01 |
| rule for each car | 3.55 | 8.85 | 97 |
| shared rule fitted to the test drives | 1.36 | 1.08 | 1.99 |
| 90% intervals contain | 69% | 75% | 64% |

The same with one choice of settings for all rules (two hops, four delays), computed afterwards:

| Rule | 1-0-2-3-4 | 1-3-2-4-0 | 1-4-2-0-3 |
|---|---|---|---|
| nothing changes | 6.17 | 4.77 | 5.21 |
| own past only | 4.89 | 3.86 | 4.76 |
| shifted leader | 2.08 | 2.03 | 2.05 |
| all read the leader | 1.81 | 1.45 | 2.32 |
| wrong order (median of 5) | 1.89 | 1.67 | 2.46 |
| shared rule | 1.45 | 1.46 | 3.01 |
| rule for each car | 50 | 13 | 97 |
| shared rule fitted to the test drives | 1.36 | 1.11 | 1.67 |
| 90% intervals contain | 88% | 85% | 64% |

- **The test failed.** Against the shifted leader, the shared rule is 11% and 16% better on two
  orders and 47% worse on the third.
- **One drive decides the third order.** Its cars kept 2.4 to 3.5 s to the car ahead, all others 1.1 to
  1.3 s, so no training drive showed such behavior. On the other three drives of this order, the shared
  rule is best:

| Drive with order 1-4-2-0-3 | Time gaps of the followers (s) | Shared rule | Shifted leader | All read the leader | Wrong order |
|---|---|---|---|---|---|
| 1 | 2.6, 2.5, 3.5, 2.4 | 4.79 | 1.67 | 2.88 | 3.25 |
| 2 | 1.2, 1.1, 1.2, 1.2 | 1.57 | 2.23 | 1.96 | 1.97 |
| 3 | 1.3, 1.1, 1.2, 1.2 | 2.04 | 2.37 | 2.40 | 2.30 |
| 4 | 1.3, 1.1, 1.2, 1.2 | 1.29 | 1.99 | 1.57 | 1.64 |

- **The same drive misled the search on the other two orders.** It made the search prefer two delays.
  With four delays, the shared rule is 30% and 28% better than the shifted leader and clearly better
  than wrong orders. That is hindsight and does not change the verdict.
- **A rule for each car is worse than a shared one** on all three orders, probably because there are few
  drives per car and place. It was not computed for longer platoons, where cars change.
- *First version.* In a first run the leader was an input to the first follower and not a node, which gave
  that follower coefficients of its own, and a rule for each car had no meaning. The search also had more
  settings. That version had errors of 1.46, 1.49, and 3.21 m/s for the last car, 30% and 27% better
  than the shifted leader on two orders, and better than the best of five wrong orders on both (1.56 and
  1.55). It met criteria 1 and 2 there and failed on the third order. Its intervals contained 90, 87, and
  52%.

## Results: oscillators

Error over a quarter of a cycle relative to the spread of the readings, mean of the four held-out
networks. The last columns tell by how many percent the true wiring lowers the error on each of the
four networks:

| Coupling strength | True wiring | Without wiring | Wrong wiring | Fitted to the network itself | Against no wiring | Against wrong wiring |
|---|---|---|---|---|---|---|
| 0 | 0.082 | 0.085 | 0.082 | 0.082 | 3, 4, 3, 3 | 0, 1, 0, 0 |
| 5 | 0.071 | 0.074 | 0.072 | 0.071 | 4, 4, 4, 4 | 0, 1, 0, 0 |
| 10 | 0.066 | 0.068 | 0.066 | 0.064 | 1, 4, 4, 4 | 0, 1, 1, 0 |
| 15 | 0.060 | 0.062 | 0.061 | 0.059 | 2, 3, 3, 1 | 1, 1, 1, 1 |
| 20 | 0.059 | 0.060 | 0.060 | 0.058 | 1, 3, 3, -1 | 0, 2, 2, 0 |
| 25 | 0.057 | 0.058 | 0.058 | 0.056 | 3, 3, 2, -1 | 2, 1, 1, 1 |
| 30 | 0.057 | 0.057 | 0.057 | 0.053 | 4, 4, 2, -5 | 2, 2, 2, -3 |
| 40 | 0.058 | 0.058 | 0.057 | 0.053 | 4, 4, 4, -8 | 2, 1, 4, -6 |
| 50 | 0.055 | 0.056 | 0.055 | 0.051 | 5, 4, 4, -10 | 3, 1, 4, -11 |
| 60 | 0.055 | 0.056 | 0.055 | 0.051 | 6, 4, 5, -4 | 3, 1, 5, -5 |
| 80 | 0.054 | 0.057 | 0.055 | 0.051 | 8, 6, 7, -2 | 5, 2, 6, -5 |
| 100 | 0.055 | 0.058 | 0.056 | 0.051 | 9, 9, 8, -4 | 6, 3, 7, -8 |

- **Criterion 5 failed.** On three networks the true wiring lowers the error by 1 to 9% against no
  wiring and by at most 7% against wrong wiring, more with stronger coupling. On the fourth it makes
  forecasts worse from a coupling strength of 20 on, by up to 11%. We do not know why.
- **Part of the gain is not due to the neighbors.** Without coupling, 3 to 4% remain against no wiring,
  and wrong wiring gives the same, because the further terms also describe the circuit itself. Eight
  earlier readings of a circuit probably contain most of what its neighbors did to it.
- **The rule itself transfers to three networks.** Over a quarter of a cycle it loses at most 9% there
  against a rule fitted to the network itself, over half a cycle at most 12%. On the fourth network it
  loses up to 22% and 33%.

## Limits

- The platoon files do not say when a driver took over, and which drives used cruise control. The
  slowest stretches are left out.
- Short and long platoons share cars and tracks. If a pair of cars is missing from the files, one platoon
  can appear as two. Cars at the front do not react to those behind, and the strict choice leaves out all
  that could be later parts of a test platoon. Nine of its 17 recordings may still lack a first car: their
  order is that of the later part of the only platoon of 8 cars, which is in neither set.
- The orders were tested with eight drives only.
- The circuits have equal numbers of links in all wirings, and only one of three voltages is known.

## Repeat it

```bash
python benchmarks/measured_networks/platoons.py FOLDER   # hours of CPU time, uses 3 processes
python benchmarks/measured_networks/circuits.py FOLDER   # about 15 minutes, needs bsdtar
```

The recorded coverage of the intervals and the tables by ridge weight were computed after the rest, with
the same functions and a later version of the noise estimate. All errors were reproduced.

`FOLDER` holds the files named at the top of each script. They are not part of this repository. The
circuits are published under CC BY 4.0. The record with the platoons does not name a license; the
original OpenACC data may be reused with attribution (European Commission, Decision 2011/833/EU).
