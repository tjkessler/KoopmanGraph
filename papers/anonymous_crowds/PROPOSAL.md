# More people, more wrong: anonymous counts need another look, not a larger crowd

White paper proposal, accepted in review round 6 (2026-12-23; the reviewer's optional suggestions were added afterwards, see `REVIEWS.md`). Uses `koopman_graph.density` (KoopmanGraph 0.18.0). No biology.

## The question

Many sensors count individuals without knowing who is who: people in a hall, vehicles in a zone, colloidal particles in an image. From two such
counts, models such as `DensityModel` learn how one individual moves, and then forecast. The library's guide asks for at least two counts, and the
standard errors it reports shrink as the crowd grows. In a crowd that is close to balance, both mislead. What does help?

## The answer we propose to establish

**With two counts of a crowd, an error in the assumed steady density eventually wins, and counting more people makes the estimated pace worse and more
confident. The crowd size where this starts can be calculated. One more count of the same crowd is enough to find the pace, the steady density, and the
imbalance together. If the crowd is out of balance, more people then help again.**

1. **First trap (two counts).** A steady crowd tells about the pace only through its fluctuations, an amount that does not grow with the number of
   people N (known). An error in the model's steady density pulls on the fit with a force proportional to N: the pattern in the counts does not fade, and
   the model can explain that only by "nobody moves". If w is the true steady density and P(theta) the model's operator, the fit tends to the maximum of
   `-N KL(w || w P(theta)) + F(theta)`, with F independent of N. For small unevenness, bias and noise are equal at
   `N* = sqrt(sum_i x_i^2 s_i^2 (1 - s_i^2)) / sum_i a_i^2 x_i s_i (1 - s_i)` for the library's multinomial likelihood (Koopman modes of the model on the map,
   s_i = exp(-x_i) between counts, amplitudes a_i of w). Assuming balance instead has a trap of the opposite sign: a small imbalance looks like fast motion.
2. **Second trap (three counts, steady density still wrong).** The contrast `c = (n2 - n1 P0) - (n1 - n0 P0)` has mean zero for any static pattern and any departure
   d from balance that relaxes under the model's operator P0. If the true operator is P, its mean is `N d (P - I)(P - P0)`. So a third count alone moves the trap from
   first order in the density error to the *product* of density error and imbalance. That can still be bad: a crowd with a 16-fold dense center and
   10% extra people next to it, counted at a lag near the relaxation time of the pattern, looks seven times too fast. The same calculation as for
   the first trap (maximum of the expected likelihood with exact moments) predicts it.
3. **The remedy: solve for the steady density with the same three counts.** Near balance the covariance of c is 2N(W - P'WP), W = diag(w). We maximize the
   corrected Gaussian likelihood of c over the pace, a smooth steady density, and the share of people who are counted again. The steady density enters the
   operator through the library's own rates (exponential fitting), so the rule is "everybody spreads at one pace and gathers somewhere, we do not know where".

**Why two counts cannot and three can** (exact densities n, short lag, pace u, steady density w; suggested by a reviewer, to be written out as a theorem). The rule is
`dn/dt = u div(n grad log(n/w))`. For *every* u this is an elliptic equation for log w with n > 0 and no flux through the walls, so some steady density always explains two counts. The rate of change
y = dn/dt obeys the same equation and sums to zero, so it vanishes along some lines, and there the unknown attraction drops out: the integral of the positive part of y decreases at the rate u times the integral
of |grad y| along these lines. That fixes u, unless y = 0 everywhere, which is balance. Finite crowds add what exact densities lack: in balance, the size of the fluctuations.

## Pilot

Hall with a wall and a door, true diffusivity 0.25 (all numbers: fitted over true pace, one crowd, 12 repeats, `pilot/remedy.py`, output in `pilot/results.txt`).
The search starts at 0.08.

**More people, more wrong, twice.** Center 16 times as dense, 10% extra people next to it, lag 6:

| people | two counts | three, density wrong: median (mean +- scatter) | predicted | three, joint fit: median (mean +- scatter) |
|---|---|---|---|---|
| 10,000 | 0.08 | 1.1 (1.8 +- 1.9) | 1.4 | 0.71 (0.80 +- 0.27) |
| 30,000 | 0.08 | 1.4 (3.1 +- 3.9) | 1.7 | 0.82 (0.96 +- 0.33) |
| 300,000 | 0.08 | 2.2 (4.1 +- 3.0) | 6.2 | 0.97 (0.95 +- 0.09) |
| 3,000,000 | 0.08 | 7.1 (6.8 +- 1.4) | 7.1 | 1.00 (1.02 +- 0.03) |
| 30,000,000 | 0.08 | 7.3 (7.27 +- 0.20) | 7.3 | 1.00 (1.00 +- 0.01) |

Around 300,000 people the likelihood has two maxima (near 2 and near 7), single fits land on either, and the predicted value jumps. Outside the jump the median follows the prediction (reviewer, 60 repeats).

**Over unevenness, imbalance, and lag** (3 million people):

| density | extra people | lag | two counts | three, density wrong (predicted) | three, joint fit |
|---|---|---|---|---|---|
| 4-fold | 10% | 1 | 0.19 | 0.98 +- 0.03 (0.97) | 1.05 +- 0.04 |
| 4-fold | 10% | 6 | 0.10 | 1.14 +- 0.03 (1.12) | 1.02 +- 0.04 |
| 4-fold | 30% | 1 | 0.46 | 0.98 +- 0.01 (0.97) | 1.01 +- 0.02 |
| 4-fold | 30% | 6 | 0.32 | 1.11 +- 0.01 (1.12) | 1.00 +- 0.01 |
| 16-fold | 10% | 0.25 | 0.08 | 0.84 +- 0.12 (0.91) | 0.96 +- 0.11 |
| 16-fold | 10% | 3 | 0.08 | 1.45 +- 0.08 (1.51) | 0.99 +- 0.03 |
| 16-fold | 30% | 3 | 0.09 | 1.51 +- 0.04 (1.51) | 1.01 +- 0.01 |
| 16-fold | 30% | 6 | 0.08 | 7.2 +- 0.3 (7.3) | 1.00 +- 0.01 |
| 16-fold | 10% | 10 | 0.08 | 5.3 +- 0.2 (5.3) | 1.02 +- 0.04 |
| 4-fold, one quarter of the hall sees half of the people | 10% | 1 | 0.12 | 1.00 +- 0.04 | 1.05 +- 0.04 |
| 4-fold, 10% missed everywhere | 10% | 1 | 0.19 | 1.00 +- 0.05 | 1.04 +- 0.05 |
| 4-fold, half the pace left of the wall (a rule the fit does not know) | 10% | 3 | 0.14 | 1.06 +- 0.02 | 1.00 +- 0.02 (pace on the right) |

**Where the joint fit is weak.** (a) *Perfect balance:* one crowd gives 0.99 +- 0.20 and 1.03 +- 0.16 at lag 1, but only 0.68 to 0.88 +- 0.3 to 0.45 at lags of 3 and 6.
More people do not help there, more crowds or more counts do. (b) *Thousands instead of millions:* it runs low, median 0.71 to 0.82 for 10,000 to 30,000 people in the first table; with 10% missed
at 10,000 people 0.89 +- 0.30 (without the free share the fit runs away, 7.3 +- 11). (c) A first version that solved by simple iteration found a false solution in one setting; the present one only accepts
steps that raise the likelihood. The likelihood of the truth was the highest there. (d) The rule must be right in kind, and the steady density smooth: with
20 instead of 60 smooth modes the 16-fold center gives 1.16 (reviewer). (e) The tables simulate on the grid operator that is fitted. Walkers in continuous space add the blur of the cells: 1.02 to 1.20 with 20 by 20 cells (reviewer).
(f) Besides the pace, the steady density and the imbalance come out well with 30% extra people and roughly with 10%. The share recounted is coarse (0.85 to 1.0 for a true 0.9), a nuisance parameter and not a result (reviewer).

**The obvious baseline** is the library's own likelihood with a free smooth steady density. In a reviewer's test (4 repeats, indicative) two counts still fail with it, and get worse with more people (4-fold: 0.58 at 3 million, 0.39 at 30
million). Three counts work with it for large unbalanced crowds (0.99 to 1.00), but not near balance (69) or for 10,000 to 100,000 people (3.1, 1.8). So for a large unbalanced crowd "add an unknown attraction and count three times" is enough, and the
new estimator is needed near balance and for smaller crowds. We will report both.

**The other repairs of two counts fail.** `pilot/three.py`, 10% imbalance on a finer scale, 3 million people, true value 0.25: steady density estimated from the two counts 3.0 (end of search), change of the counts only 3.0.

**The library itself**, walkers in continuous space (`pilot/cure.py`): 0.289, 0.244, 0.195, 0.157, 0.122 for 1,000 to 100,000 people; the law predicts 0.262, 0.234, 0.194, 0.153, 0.113. At
100,000 the reported error is 0.013: ten standard errors wrong. The goodness of fit rises slowly (1.12 to 2.0, found by a reviewer). At short lags the wrong density is obvious long before the trap
closes, at lags near the relaxation time of the pattern it is not (`pilot/visible.py`).

**Hidden states** are one section. If individuals have h states that counters cannot tell apart, each mode of the map has 1 + h unknown numbers, so a single crowd needs h + 2 counts; M crowds counted
T times have M(T - h) - 1 free combinations per mode if they share the static pattern. Taxis that drive or stand, 10% extra, true pace 1 (`pilot/states.py`): three counts 3.15, four counts 1.02 +- 0.18.
Four counts need the share driving near balance (waiting two intervals suffices in the pilot) and have the second trap too (0.56 in a reviewer's test with a 17-fold center). Whether the joint fit carries over
to hidden states is open. If it does not, the section states the rule and its limits.

## The test on real data, rehearsed

San Francisco taxis (cabspotting, about 500 cabs, May and June 2008, occupied and empty; per the IEEE page 91 MB, CC BY, free account, which the person who runs the study must create). Positions 30 minutes apart, 12 start
times a day. We plan for half of the cabs being on duty.

Any rule for taxis is wrong in some way. So the tracks of one half of the days give the expected contrast likelihood of a simple rule, and its maximum is a **prediction for what the anonymous fit must return**,
written down before the other half is counted. For N taxis the expectation contains the products of the means (Bernstein and Sheldon 2016, eq. 5). Because taxis gather elsewhere at every hour, these are formed per hour and type of day.

Rehearsal: 144 whole moments of 500 taxis, extra zone moving with the hour, one-state rule although the taxis also stand (`pilot/moments.py`, two runs each):

| extra taxis | whole moments: predicted | found | if hours are ignored | mixed over hours: predicted | found |
|---|---|---|---|---|---|
| 0% | 0.137, 0.137 | 0.143, 0.135 | 0.140, 0.137 | 0.140, 0.137 | 0.137, 0.135 |
| 30% | 0.180, 0.190 | 0.194, 0.183 | 0.163, 0.166 | 0.163, 0.166 | 0.173, 0.170 |
| 100% | 0.302, 0.320 | 0.333, 0.302 | 0.206, 0.206 | 0.206, 0.206 | 0.206, 0.210 |

* **Test 1:** prediction and result agree within the scatter of the rehearsal (ten seeds; a reviewer found 4 to 7%), for whole moments and for taxis mixed over all times. If only whole moments fail, taxis depend on each
  other or days differ. If both fail, the noise is not that of a crowd, or the rule changes between the halves.
* **Test 2:** the joint fit is applied to the second half. It is judged against what the same fit returns for simulated independent taxis that follow the transition matrix of the first half, at the real density and
  imbalance, not against the pace of the tracks. Its distance from the pace of the tracks is reported as the error of the rule.
* The rule for hidden states is not tested on real data and rests on simulation. The two-count curve is a demonstration.

Main risk: the places where taxis gather change by the hour, while the joint fit assumes one steady density and no currents. Then test 2 reports a large error of the rule. Fallback: T-Drive (10,357 taxis in Beijing, one week, no occupancy). Without real data the paper rests on the simulations and the library's own failure. Ocean drifters were ruled out by a design calculation (`pilot/ocean.py`).

## What is known, and what is ours

* Known: covariance between unlinked counts is tied to the transition matrix, with an error that hardly depends on N, for many crowds or a long series (Bernstein and Sheldon 2016); information in aggregate Markov data (Lawless
  and McLeish 1984; background: Bai and Hsing 2005; Jiao, Wu, and Xu 2025). Count fluctuations give diffusivity for a uniform density (Countoscope, Mackay et al. 2024, and its successors of 2026). Differences of images cancel a static
  background (differential dynamic microscopy; Honkanen and Nobach 2005), which is our baseline "change only". Exact densities identify potential and diffusivity out of equilibrium, and three are enough (Guan et al. 2025);
  finite crowds are left open there. Potentials from population data: Terpin et al. (2024). More particles stop helping beyond a crossover set by the time step: Li, Cheng, and Wong (2026), the closest in spirit to (i), without a steady density or pace. Fixed effects need three periods in panel data (Anderson and Hsiao 1981). "The more the data, the surer we fool ourselves" (Meng 2018), for surveys.
* Used, not claimed: contrasts that cancel unknown states (Chow and Willsky 1984); the correction of the likelihood, half the trace of P (Lancaster 2002; Yang 2018; Li and Yang 2019).
* Ours, as far as 19 queries and six reviews show: (i) the law for the crowd size at which an error in the steady density takes over, for two counts (first order) and three (product with the imbalance); (ii) an estimator for one crowd
  and three counts that finds pace, steady density, imbalance, and share recounted together, also near balance and for moderate crowds, where a free attraction in the usual likelihood fails; (iii) predictions from tracks for what an anonymous fit returns, right rule or not.

We change the claim if (i) or (ii) is found in print, if the median of the fits misses a predicted bias by more than a third in new simulations with at least ten people in the emptiest cell and away from a jump of the prediction, or if both versions of test 1 fail.

## Plan

1. **Theory:** the two laws, conditions for the joint fit to be identified, the balanced case with several crowds or counts, hidden states.
2. **Simulations** in continuous space: hall and city; attraction, wrong wall, counters that see some places worse, currents.
3. **Real data** as above.
4. **Library:** `fit(..., use="contrast")` with free steady density and share, a warning beyond N*, a pace shared by drift and diffusion, a corrected guide. Grids with walls, hidden categories, rates, operators, and modes
   come from the library.

## Who would care

Anyone who fits movement to anonymous totals of a mostly closed crowd: halls and stations, fleets of shared vehicles, particles in images. The usual advice, "count more", is wrong for them, and the remedy is cheap: look once more, and do
not assume where people gather.

## Limits

Independent individuals who follow one rule that does not change between counts. The same crowd is counted each time, apart from a share that is fitted. The joint fit assumes motion without currents; the contrast itself does not. Not tested
for headings.
