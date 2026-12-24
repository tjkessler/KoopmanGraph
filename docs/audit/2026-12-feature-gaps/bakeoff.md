# Round 2 bake-off: can F1 + F2 (+ F11, sparsity, automatic choice) be one robust estimator?

2026-12-23. Everything here is simulated. Scripts, raw results and tables: `round2/bakeoff/`.

## 1. Answer

**One call: yes. One model: no.** A single function with defaults works if it holds *several* candidate models and picks by rollouts on
held-out recordings. The rate model with pairwise terms (F1 + F2) should be one candidate, the library's present step model with delays another.

- **Right variables, right graph, same rule for all nodes:** the automatic pairwise rate model beats the library's own model, tuned on held-out data,
  in 89% of 540 runs (median error 1.0e-4 against 1.3e-2). It also handles larger hubs, missing readings and purely linear networks.
- **Something hidden or wrong** (unequal nodes, 10-30% wrong edges, velocity not measured): it **loses**, in 88%, 77% and 100% of runs. The library with 4
  delays wins there, because delays absorb what is hidden.
- **Outside the training range the pairwise model is dangerous.** With start states 1.5 times larger, 6 of 10 swing forecasts were worse than holding the last value. The library had 0 of 10.
- Choosing by held-out error between the two gets close to the better one in every group (table 3.1).

**Linear rates alone (F1 without F2) are not a better forecaster than the tuned library.** They were better in only 28% of clean runs. Their value is as the base for F2,
for hubs, for missing readings, and for damping under strong noise.

## 2. What was tested

**Recipe, frozen before the test runs** (`gr_frozen.py`, hash in `frozen.sha`):
1. Scale channels. Channels that never change in time are treated as known constants.
2. Integral form: spline through the readings, change over a window of 2 steps = coefficients x integral of the terms. Missing readings are bridged by the spline; only windows whose own end points were observed are used.
3. Candidates: linear; node terms up to cubic; cubic terms in the difference; all terms up to cubic in (x_i, x_j - x_i). Each with summed or averaged neighbours, ridge 1e-7 / 1e-4 / 1e-2, threshold 0 / 0.02 / 0.1.
4. Score: log rollout error on held-out graphs (up to 6 folds; time blocks if there is only one recording).
5. Take the *simplest* family within one standard error of the best. So linear is the fallback.
6. Refit on all data; up to 2 corrections with paths that follow the model between readings.
7. Start state: last reading, or running average of model and last 4 readings, whichever wins on held-out data.
8. Limits: outside the training range + 10%, terms continue along their tangent; hard bound one range further out.

**Library:** `GraphDMDBaseline` with adjacency (3), hops 1-3, delays 1/2/4, affine or quadratic, ridge 1e-8/1e-4 (90 settings), chosen by the same kind of held-out rollouts.
The search uses a NumPy copy of its regression (coefficients agree to 7e-7); final fit and forecast are the library's.

**Data.** Default: 6 training graphs x 20 nodes x 25 snapshots, noise 1%, forecast 20 steps on an unseen 60-node graph from 4 noisy snapshots. Seeds 100-109, 10 per cell, 1,820 runs.
Development used Kuramoto, swing and a linear oscillator network with seeds 0-3. New systems: nonlinear diffusion, coupled double wells, a second linear network, and two whose coupling is **not** in the library: pipe flow (square root of the difference) and threshold coupling (d exp(-4 d^2)).

**Error** = squared error / variance of the truth around the training mean. **Failure** = worse than holding the last value, or not finite.

**Limits of this test.** I ran two smoke-test seeds (0, 1) on all eight systems before freezing. That run, partly on the "new" linear network, prompted step 7, and I changed the sampling interval of the threshold system. The warning thresholds in 3.6 and the switch rule in 3.5 were judged
on the test runs themselves. Cells share graphs across conditions, so they are not independent. Uneven time steps, inputs, directed or weighted graphs and real data were not tested.
Hubs reached a median of 2.4 times the training degree, far less than in the size-transfer paper.

## 3. Results

### 3.1 By situation

| Situation | Runs | Recipe beats library | Recipe >2x worse | Median: recipe | Median: library | Median: held-out choice* | Failures: recipe / library / choice |
|---|---|---|---|---|---|---|---|
| Clean, terms in library | 540 | 89% | 5% | 1.0e-4 | 1.3e-2 | 9.6e-5 | 1 / 14 / 1 |
| Clean, terms not in library | 180 | 28% | 17% | 5.2e-2 | 3.5e-2 | 2.8e-2 | 10 / 5 / 5 |
| Coarse sampling (x3, x6) | 160 | 51% | 34% | 1.5e-3 | 2.1e-2 | 9.4e-4 | 2 / 8 / 3 |
| Larger hubs | 160 | 89% | 0% | 3.1e-4 | 1.5e-1 | 3.1e-4 | 0 / **59** / 5 |
| Missing 20%, 50% | 160 | 84% | 1% | 5.7e-4 | 4.5e-2 | 5.7e-4 | 0 / 1 / 0 |
| Unequal nodes | 160 | **12%** | 48% | 1.5e-1 | 7.7e-2 | 7.1e-2 | 9 / 1 / 1 |
| Wrong graph | 400 | **23%** | 34% | 8.1e-2 | 8.9e-2 | 6.1e-2 | 2 / 0 / 0 |
| Hidden velocity, no delays in recipe | 60 | **0%** | 100% | 1.9 | 4.3e-3 | 4.3e-3 | 0 / 0 / 0 |

*Lower held-out error wins; the library model is not used when the new graph's largest degree is above 1.5x training and the recipe passes the refusal rule of 3.6. The degree guard was added after seeing the results.

On correct-model cells the recipe was better in 86% of runs on the development systems (new seeds) and 67% on the new systems, where two of five have terms outside the library.

### 3.2 Median error by cell (failures out of 10 in brackets)

Recipe:

| Cell | Kuramoto | swing | linear osc. | diffusion | wells | linear 2 | pipe | threshold |
|---|---|---|---|---|---|---|---|---|
| noise 0 | 2.1e-9 | 6.1e-4 | 3.3e-9 | 2.9e-11 | 4.1e-8 | 1.2e-11 | 1.4e-2 | 1.6e-1 |
| **noise 1% (default)** | 1.4e-4 | 7.5e-4 | 2.4e-5 | 1.3e-5 | 4.2e-5 | 9.2e-6 | 1.4e-2 | 1.6e-1 |
| noise 3% | 2.0e-3 | 1.7e-3 | 2.3e-4 | 1.2e-4 | 3.6e-4 | 8.3e-5 | 1.4e-2 | 1.7e-1 |
| noise 10% | 1.7e-2 | 4.6e-3 | 2.8e-3 | 1.4e-3 | 6.8e-3 | 1.1e-3 | 1.8e-2 | 1.8e-1 |
| interval / 4 | 4.9e-5 | 4.7e-4 | 2.8e-5 | 1.4e-5 | 1.8e-5 | 1.6e-5 | 9.7e-4 | 2.6e-2 |
| interval x 3 | 2.7e-2 | 1.1e-3 | 1.7e-4 | 1.2e-5 | 9.6e-5 | 7.2e-6 | 1.8e-1 | 7.6e-1 (1) |
| interval x 6 | 3.3e-1 | 5.5e-2 | 4.0e-2 | 3.8e-5 | 3.9e-4 | 9.3e-5 | 2.0e-1 | 7.3e-1 (1) |
| 1 graph x 8 snapshots | 2.9e-1 (1) | 1.5e-2 | 5.6e-4 | 2.5e-4 | 3.7e-4 | 1.9e-4 | 3.1e-2 | 2.9e-1 (6) |
| 2 graphs x 10 | 1.7e-3 | 5.6e-3 | 5.2e-5 | 4.6e-5 | 5.7e-5 | 3.0e-5 | 1.8e-2 | 1.7e-1 (4) |
| 10 graphs x 50 | 1.1e-4 | 4.2e-4 | 1.5e-5 | 9.9e-6 | 4.5e-5 | 4.4e-6 | 1.3e-2 | 1.6e-1 |
| hubs, noise 3% | 5.0e-3 | 1.8e-3 | 2.2e-4 | 1.1e-4 | 4.1e-4 | 9.5e-5 | 1.3e-2 | 1.4e-1 |
| hidden node offset | 2.9e-1 | 1.7e-1 | 3.9e-2 | 1.2e-1 | 1.9e-1 | 2.2e-1 | 1.0e-1 | 3.5e-1 (9) |
| hidden node gain | 2.9e-1 | 2.2e-1 | 2.5e-1 | 1.0e-2 | 2.1e-2 | 7.3e-2 | 3.7e-2 | 1.3e-1 |
| 50% missing | 1.6e-3 | 1.5e-3 | 3.2e-4 | 8.3e-5 | 5.3e-4 | 2.9e-5 | 1.7e-2 | 1.6e-1 |
| 10% of edges missing | 7.3e-2 | 1.2e-1 | 1.2e-1 | 9.2e-3 | 2.8e-2 | 1.2e-2 | 3.3e-2 | 1.6e-1 |
| 30% of edges missing | 1.5e-1 | 3.2e-1 | 3.3e-1 | 2.2e-2 | 9.6e-2 | 4.3e-2 | 8.7e-2 | 1.6e-1 |
| 30% false edges | 1.1e-1 | 2.0e-1 | 1.8e-1 | 1.6e-2 | 7.2e-2 | 1.9e-2 | 6.1e-2 | 1.6e-1 |
| 60 steps | 3.5e-3 | 3.4e-3 | 2.9e-5 | 2.0e-5 | 3.6e-5 | 1.1e-5 | 5.8e-2 | 6.3e-1 |

Library, tuned:

| Cell | Kuramoto | swing | linear osc. | diffusion | wells | linear 2 | pipe | threshold |
|---|---|---|---|---|---|---|---|---|
| noise 0 | 1.6e-1 | 1.3e-2 | 1.8e-9 | 9.8e-4 | 7.9e-2 | 2.9e-12 | 5.9e-3 | 1.3e-1 |
| **noise 1% (default)** | 1.4e-1 | 1.3e-2 | 3.2e-5 | 6.6e-3 | 1.0e-1 | 1.0e-5 | 7.1e-3 | 1.3e-1 |
| noise 3% | 1.7e-1 | 1.7e-2 | 2.6e-4 | 1.2e-2 | 1.2e-1 | 1.0e-4 | 1.2e-2 | 1.4e-1 |
| noise 10% | 2.0e-1 | 3.2e-2 (1) | 2.8e-3 | 2.4e-2 | 1.5e-1 | 1.2e-3 | 2.1e-2 | 1.6e-1 |
| interval / 4 | 1.4e-2 | 4.0e-3 | 3.3e-5 | 3.8e-3 | 1.2e-2 | 1.7e-5 | 2.0e-3 | 1.5e-2 |
| interval x 3 | 3.7e-1 | 3.3e-2 | 2.0e-5 | 7.6e-3 | 2.0e-1 (1) | 7.0e-6 | 1.8e-2 | 6.2e-1 |
| interval x 6 | 6.7e-1 | 9.3e-3 (1) | 7.5e-4 (2) | 7.1e-3 | 2.3e-1 (3) | 1.1e-5 | 9.2e-3 | 5.7e-1 (1) |
| 1 graph x 8 snapshots | 3.1e-1 | 3.6e-1 | 3.6e-4 | 3.0e-2 | 3.0e-1 (8) | 3.1e-4 | 4.4e-2 | 1.9e-1 (5) |
| 2 graphs x 10 | 2.6e-1 | 1.8e-2 | 8.7e-5 | 1.0e-2 | 1.2e-1 (3) | 6.4e-5 | 1.1e-2 | 1.1e-1 |
| 10 graphs x 50 | 1.2e-1 | 8.8e-3 | 2.0e-5 | 6.4e-3 | 1.0e-1 | 5.0e-6 | 7.8e-3 | 1.3e-1 |
| hubs, noise 3% | 2.1e-1 | diverged (9) | 1.3e+1 (5) | diverged (6) | 1.3e-1 | 1.2e-4 | diverged (9) | 1.5e-1 (2) |
| hidden node offset | 1.9e-1 | 8.7e-2 | 6.9e-4 | 4.6e-2 | 1.4e-1 | 5.6e-4 | 1.7e-2 | 1.8e-1 |
| hidden node gain | 1.9e-1 | 1.3e-1 | 1.0e-1 | 8.5e-3 | 1.0e-1 | 3.7e-2 | 1.5e-2 | 1.0e-1 (1) |
| 50% missing | 2.3e-1 | 6.7e-2 | 3.0e-2 | 4.0e-2 | 1.3e-1 (1) | 6.7e-3 | 3.1e-2 | 1.4e-1 |
| 10% of edges missing | 1.4e-1 | 8.8e-2 | 7.8e-2 | 8.0e-3 | 1.0e-1 | 4.7e-3 | 1.5e-2 | 1.4e-1 |
| 30% of edges missing | 1.6e-1 | 1.7e-1 | 1.4e-1 | 1.1e-2 | 1.1e-1 | 6.4e-3 | 2.7e-2 | 1.4e-1 |
| 30% false edges | 1.6e-1 | 1.3e-1 | 9.1e-2 | 8.8e-3 | 9.9e-2 | 4.8e-3 | 1.8e-2 | 1.3e-1 |
| 60 steps | 5.2e-1 | 6.3e-2 | 4.6e-5 | 2.3e-2 | 3.8e-1 (2) | 1.0e-5 | 1.6e-2 | 5.6e-1 |

Remaining cells, linear rates alone, the library with 1 hop and 1 delay, and persistence: `tables.txt`.

Notes.
- *Linear networks:* pairwise terms did not hurt. The recipe chose "linear" in 95-97% of runs on both linear networks. Over all eight systems it was more than 10% worse than its own linear version in 0-3% of runs (8% on the threshold system).
- *Hubs:* the library's failures come from **several hops**. On the four systems with summed coupling: 1 hop 0 of 12 failed, 2 hops 9 of 21, 3 hops 43 of 47. Forced to 1 hop and 1 delay it never failed in 80 runs, but was less accurate. Held-out graphs of the training size do not reveal this.
- *Missing readings:* the gain is partly due to F12. The library ran as documented (forward fill plus mask), so the filled values of neighbours enter the fit.
- *Coarse sampling:* report C's failure of edge terms is cured at x3 (swing: 1.1e-3 against 3.3e-2; fastest mode about 1.5 rad per sample). At x6 (about 3 rad, near aliasing) the library wins on the swing, linear and pipe systems by 5 to 70 times. For *linear* oscillators it already wins at x3 (8 times).

### 3.3 Hidden velocity

| Median error | Recipe, no delays | Recipe, 2 delays (velocity by differences) | Library, tuned | Library, 1 delay |
|---|---|---|---|---|
| swing, noise 0 / 1 / 3% | 1.8 / 1.8 / 1.8 | **1.1e-3 / 3.9e-3 / 1.5e-2** | 9.8e-3 / 2.3e-2 / 3.8e-2 | 1.5 |
| linear oscillators, noise 0 / 1 / 3% | 1.9 / 1.9 / 1.9 | 8.1e-4 / 1.6e-3 / 8.0e-3 | **2.9e-10 / 1.7e-4 / 1.8e-3** | 1.5 |

Held-out choice between 1 and 2 delays was right in every one of the 60 runs. Delays must not be the default: when nothing is hidden and noise is 10%, they made the recipe 4 to 460 times worse (medians per system), but the held-out choice rejected them in all 80 runs.

### 3.4 Unequal nodes: extra variant, not in the frozen recipe

Each node gets an unknown constant rate, removed in the fit and re-estimated from the 4 snapshots before the forecast.

| Median error | swing | linear osc. | diffusion | wells | linear 2 | pipe | threshold |
|---|---|---|---|---|---|---|---|
| Hidden offsets: shared rule | 1.7e-1 | 3.9e-2 | 1.2e-1 | 1.9e-1 | 2.2e-1 | 1.0e-1 | 3.5e-1 (9) |
| Hidden offsets: **node offsets** | 1.0e-2 (1) | 7.6e-4 | 2.0e-3 | 1.8e-3 | 7.9e-4 | 2.6e-2 | 1.8e-1 (2) |
| Hidden offsets: library | 8.7e-2 | 6.9e-4 | 4.6e-2 | 1.4e-1 | 5.6e-4 | 1.7e-2 | 1.8e-1 |
| No offsets present: node offsets | 8.5e-3 | 8.7e-4 | 2.4e-3 | 3.1e-3 | 8.1e-4 | 3.1e-2 | 2.5e-1 (7) |
| No offsets present: shared rule | 7.5e-4 | 2.4e-5 | 1.3e-5 | 4.2e-5 | 9.2e-6 | 1.4e-2 | 1.6e-1 |

Offsets are a strong candidate and a bad default. Held-out choice took the better one at the median in 13 of these 14 system/condition pairs. Offsets do **not** help with unequal *gains* (inertia, capacity) or wrong edges; they usually make both worse.

### 3.5 Which component is responsible (4 systems, 10 seeds)

Ratio of error to the frozen recipe, median of paired ratios:

| Change | noise 10% | interval x 3 | hubs, noise 3% | 2 graphs x 10 |
|---|---|---|---|---|
| **Steps instead of rates**, same terms | 0.9-7.8 | **1.8-560** | 1.1-25 | 1.1-160 |
| Straight Simpson, no spline, no correction | 1.0-1.1 | **1-79** | 1.0-1.3 | 1.0-1.7 |
| Last reading as start | 1.3-3.4 | 1.0-3.9 | 1.0-3.2 | 0.9-2.1 |
| No thresholding | 1.0 | 0.9-3.3 | 0.95-1.1 | 0.65-1.5 |
| No range limit | 1.0 | 1.0 | 1.0 | 1.0 |

So rates matter most, then the interpolation at coarse sampling, then the start state. Sparsity is minor once ridge is chosen by held-out rollouts. The range limit did nothing *inside* the training range.

**Outside the range** (start states scaled up, noise 3%, 10 seeds; failures in brackets):

| System, scale | Frozen (tangent + bound) | No limit | Clip to training range | Linear rates | Library |
|---|---|---|---|---|---|
| swing 1.5 | 4.3 (6) | diverged (6) | **2.4e-2 (1)** | 2.2e-1 | 1.3e-1 |
| swing 2.5 | 12 (10) | diverged (10) | 0.84 (9) | 1.3 (10) | 1.2 (10) |
| pipe 2.5 | 14 (10) | diverged (10) | 0.32 | **3.5e-2** | 5.5e-2 |
| linear osc. 2.5 | 5.3e-5 | 4.8e-5 | **1.1e-1** | 4.8e-5 | 6.5e-5 |
| linear 2, 2.5 | 2.3e-5 | 2.3e-5 | **3.2e-2** | 2.3e-5 | 2.6e-5 |
| diffusion 2.5 | 5.6e-4 | 6.5e-5 | 2.5e-3 | 1.8e-1 | 4.9e-2 |
| wells 2.5 | 2.2e-4 | 2.2e-4 | 2.4e-4 | 3.3e-1 (8) | 1.9e-1 (5) |

My tangent rule prevents infinity but not nonsense. Clipping helps some pairwise models and ruins linear ones (up to 2,000 times worse).
What works is a **flag**: "more than 1% of node-steps outside the training range" caught 33 of 34 bad pairwise forecasts with no false alarm in 52.
Switching to linear rates when it is raised (judged after the fact) cut failures from 34 to 14 of 86.

### 3.6 When to refuse or warn (1,820 test runs)

"Bad" = error above half of that of holding the last value (303 runs, 216 of them from the threshold system).

| Rule | Catches | False alarms |
|---|---|---|
| **Refuse:** held-out error above 1/3 of persistence | 297 of 303 | 26 of 1,517 |
| the same without the threshold system and hidden velocity | 21 of 27 | 22 of 1,513 |
| fastest rate x interval > 1 | 3% | 19% |
| new degree > 1.5x training | 9% | 10% |

**Warn, model incomplete:** correlation in time of the one-step residuals. Pure measurement noise gives about -0.5. With noise of 1% or more, a value above 0 appeared in
100% of runs with unequal nodes, wrong edges or a hidden velocity, in 81% of runs with coupling outside the library, and in 5% of clean runs. It says *that* something is missing, not *what*.
Without measurement noise it is useless (median +0.88 on clean data). On real data it will probably ring often; report its size next to the held-out error.

The degree and rate x interval checks do not predict failures of the *rate* recipe. The degree check is needed for the step model with 2 or more hops.

The held-out score is a fair but rough forecast of the test error: test / held-out has median 0.72, 5-95% range 0.06 to 5.8.

### 3.7 Modes at the operating point, unseen 60-node graph

Median error in frequency / damping over all graph modes, 10 seeds. For the library, the eigenvalue nearest to the truth is taken, which favours it.

| Case | Model | noise 1% | noise 3% | noise 10% |
|---|---|---|---|---|
| Small swings | recipe | -0.0 / -0.0% | -0.3 / -0.0% | -0.7 / -1.1% |
| | recipe + instruments | -0.2 / +0.0% | -0.2 / +0.1% | -0.1 / +0.5% |
| | library, 1 delay, 2 hops | -0.3 / +0.4% | -0.3 / +5.3% | -0.4 / **+56%** |
| | library, tuned (mostly 4 delays) | -0.2 / -0.0% | -0.2 / +0.5% | -0.1 / +6.0% |
| Large swings | recipe | **-1.3** / -0.9% | -1.4 / -0.4% | -2.2 / -0.7% |
| | linear rates | -11.6 / +1.2% | -11.6 / +1.0% | -12.0 / -1.0% |
| | library, tuned | -6.4 / -2.3% | -6.9 / -5.2% | -8.1 / +9.0% |
| Linear oscillators | recipe | 0.0 / -0.1% | 0.0 / -0.2% | -0.5 / -1.2% |
| | library, 1 delay, 2 hops | 0.0 / +0.7% | 0.0 / +6.3% | 0.0 / +72% |
| | library, tuned | 0.0 / +0.1% | 0.0 / +0.8% | -0.1 / +7.6% |
| Double wells at x = 1 (decay rate only) | recipe | -0.3% | -1.5% | **-12%** |
| | recipe + instruments | -0.1% | -0.0% | +1.1% |
| | library, tuned | -63% | -40% | -93% |

- Pairwise terms repair the **frequency** at large swings. Rates or delays repair the **damping**.
- `linearize` is what only F2 can offer: local modes of a nonlinear network. One global linear operator cannot give them (double wells).

## 4. What did not survive from round 1 and the draft list

1. **"Library best 0.26" and gains of a hundred times or more on Kuramoto.** The tuned library scores 0.14 here, thanks to delays. The gain of pairwise terms stays large at 1% noise (about 900 times), but is 12 times at 10%.
2. **"The step fit gets damping wrong by 95%."** True for one delay only. With the documented extra delays the error is under 1% up to 3% noise and 6-8% at 10%. Damping alone does not justify F1.
3. **"Rates by least squares" as a forecasting gain on their own.** Not seen: better in 28% of clean runs, 12% of coarse ones, 3% with unequal nodes. Report A compared with one-delay steps, mostly with uneven sampling, which I did not test.
4. **"Noise-robust by instruments" as part of the core.** The integral form is enough up to 3% noise. In development instruments gave no consistent forecast gain and failed in some runs. They help *modes* at 10% noise. Keep as an option of the modal report.
5. **"Re-lift with a range limit" (F11) as a safety device.** The limit had no effect inside the range and does not save forecasts outside it. Clipping harms linear systems. Not tested: re-lifting the library's own or neural models.
6. **"The pairwise fit diverges at 60 steps on noise-free data."** Not inherent. With rates and held-out choice, in the size of the library's benchmark, the error is 4.7e-8 (0 of 10 failed), and 2.3e-3 at 1% noise.
7. **"Pairwise terms help at hubs only with sparsity" (B).** Not at 2.4 times the training degree: removing thresholds changed the error by 0.95-1.1 times. B tested about 7 times; the paper's larger hubs remain open.
8. **"Clipping and a ridge chosen on a held-out graph removes all divergence" (C).** The held-out choice does the work. The clipping does not.
9. **"Steps break on larger hubs" (W3) needs a qualifier:** here it was steps with 2 or more *hops*.

## 5. Recommendation

| Item | Status | Default |
|---|---|---|
| **Held-out choice between candidates** (part of F5) | Ready. This is the real estimator. Build it first; it also improves the present library | graphs as folds, else time blocks; log rollout error; simplest within one standard error |
| **F2 on F1**: pairwise terms with rates, forecast by integration, `linearize` | Ready to specify, as *one candidate* | families linear / node3 / diff3 / gen3; sum and mean; spline + integral over 2 steps; ridge and threshold from the grid of section 2 |
| **F1 alone** (linear rates) | Ready, as fallback and as basis for modes and hubs. Do not sell as better forecasts | same code, family "linear" |
| **Start state from recent readings** | Ready, cheap | chosen on held-out data |
| **Node offsets** (small part of F10) | Ready as candidate, never as default; needs a few snapshots of the new network | off unless it wins |
| **Delays in the rate model** | Candidate only, for hidden velocities | off unless they win |
| **F11** | Drop the range limit as a cure. Keep the *flag* | warn if >1% of node-steps are outside; switch to linear rates |
| **F16** (stable rate fit) | No evidence of need here: linear rates never exceeded an error of 10 in 1,820 runs. Not a verdict for graphs far larger than in training, where the paper saw failures | postpone |
| **F12** (missing neighbours) | Fix now | bridge gaps in time, use observed end points |

**Refuse** when held-out error is above a third of persistence. **Warn** when residuals correlate in time, when a forecast leaves the training range, when a step model with 2+ hops meets a larger degree, and when only one short recording is available (Kuramoto with 1 x 8 snapshots: 0.29).

**Cost.** Median CPU 0.5 s for the recipe, 0.12 s for the library's search; up to about 3 s with three channels.

**Main risk.** All gains rest on simulated networks with identical nodes and an exact graph. As soon as either fails, the advantage of pairwise terms shrinks or reverses. Real networks probably fail both.
A test on measured data with a known graph should come before any public claim.

Compute: about 37 minutes wall time, 4 processes with one thread each (13 development, 24 test).

## 6. Files

`systems.py` simulators; `gr_frozen.py` recipe; `libw.py` tuned library; `dev.py`, `dev2.py` development; `run.py` test cells and ablation; `offsets.py`; `modes.py`; `stress.py`;
analysis: `analyze.py`, `arb.py`, `flags.py`, `refuse.py`, `f1.py`, `rule.py`, `an2.py`; raw results `*.jsonl`; outputs `*.txt`.
