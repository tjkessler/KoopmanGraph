# Hostile review of DRAFT.md

Reviewer: agent, 2026-12-23. Library read and run at 0.18.0 (worktree, unchanged). Paths are relative to the worktree. My scripts and outputs:
`round2/review/r1..r11` (`.py`, `.txt`). Everything I measured is **simulated** except r5 (PEMS07 raw flow, 98 days).
Bake-off numbers come from `round2/bakeoff.md` and from my own reading of its raw file (r6, r7b).

## Verdict

The list is pointed at the right place (the first model), but the draft is not ready.
- Its headline replacement, `test_coupling()` plus a placebo, repeats the mistake that it is meant to cure (objection 1).
- The proof data set does not test the identity claim (objection 2).
- The largest cheap gain is missing: choosing the settings and guarding the choice (objection 3).
- The must-haves do not work together as written, because delays break most of them (objection 4).

What survived: the facts about `GraphDMDBaseline` are true, instruments work in more settings than round 1 tested, and the growth check is good.
The bake-off, finished after I had written objections 3, 5, 6 and 9, reaches the same conclusions on its own: held-out choice "is the real estimator. Build it first"; linear rates are no better forecaster; instruments are an option for modes only; the stable fit can wait.

---

## 1. Objections

### 1. FATAL. `test_coupling()` and the shuffled placebo say "coupled" for independent nodes as soon as the shared driver has memory
Round 1 and the orchestrator's pilot drew the shared driver as white noise in time (`exp_e_tests.py`, `pilots/spurious_graph.py`: a new `randn(6)` at each step). Weather, demand and time of day are not white.
My check (r1, own code, 60 nodes, 400 steps, 200 seeds, **no coupling**, 80% of the driving shared by neighbours):

| Driver autocorrelation, sensor noise | instruments, 1-4 lags, clustered: "coupled" | true graph beats 19 shuffled graphs | nominal |
|---|---|---|---|
| 0.0, 5% | 7% | 40% | 5% |
| 0.0, 10% (the draft's case) | 4% | **63%** | 5% |
| 0.5, 0% | **51-72%** | **94%** | 5% |
| 0.5, 5% | **45-70%** | **99%** | 5% |
| 0.9, 0 or 5% | **99-100%** | **97-100%** | 5% |
| 0.0, 10%, noise autocorrelation 0.5 | 13% | 47% | 5% |

Directed graph: same picture (99-100% at 0.9). The placebo fails even in the draft's own setting, because a shuffled graph also destroys the regional driver.
The instrument removes *sensor noise*. It cannot remove a *common cause*. The draft names both as cured.
**Correction.** Ship it as "does the neighbours' past add information beyond the node's own past?", never as "do nodes influence each other". Drop the shuffled placebo.
A usable control compares linked nodes with *unlinked nodes at equal distance or equal correlation* (the control that removed the river effect in `real_data.md`, R2). It needs positions or a correlation match, and nobody has tested it here.
Until then: documentation only, no function called `test_coupling`.

### 2. FATAL for the storyline. Car platoons cannot prove the identity statement
The identity promises modes with intervals on an unseen graph and a warning before blow-up. A platoon is a directed chain. Its matrix is block triangular, so every follower has the same eigenvalues whatever the length.
My check with the library (r3, string-unstable law, 2 states per car, fitted on 5 cars):

| Cars | rho | growth check | true peak speed, largest car / first follower | distinct eigenvalues | rel. sq. error at 1% / 5% noise |
|---|---|---|---|---|---|
| 5 | 0.991 | silent | 1.0 | 2 of 10 | 0.0002 / 0.07 |
| 20 | 0.991 | silent | 3.8 | 2 of 40 | 0.002 / 0.28 |
| 40 | 0.991 | silent | 35 | 2 of 80 | 0.01 / 0.70 |
| 80 | 0.991 | silent | **4,581** | 2 of 160 | 0.05 / 1.0 |

- The **growth check is blind** to the one failure that matters in this domain. The project's own paper says so: "It does not detect transient growth" (`papers/size_transfer/discussion.tex`).
- The **modal table is meaningless**: two eigenvalues, defective matrix (condition above 1e84). Report H says that the interval formula must refuse exactly this case.
- `stable=True` covers undirected graphs only.
So the proof would exercise transfer of a forecast, and none of "modes", "honest intervals", "says beforehand". It also needs things that are not on the list: a node whose future is *given* (the leader), an offset, and a reaction delay (objection 4).
**Correction.** Keep platoons as the real test of *transfer*, with the pre-registered criteria, and say that it tests only that. Report head-to-tail gain (a singular value) instead of eigenvalues there. For modes use the PMU records, which have no graph.
State openly that **no real data set found so far tests the full sentence**. On directed graphs add the largest amplification over the horizon (norm of the propagated state from a few random starts, matrix-free) next to rho.

### 3. MAJOR, missing item. The defaults are wrong for physical networks, and choosing settings gains more than most listed features
Report H measured it (default 0.52, chosen on held-out graphs 0.005) and the draft dropped it. I tested the library class itself on the eight bake-off simulators (r4; 12 seeds, 20 steps, unseen 60-node graphs, noise 1%). Relative squared error:

| | kuramoto | swing | linosc | diffusion | wells | linrw | pipe | confid | geometric mean of ratio to "chosen" |
|---|---|---|---|---|---|---|---|---|---|
| **default** (`symmetric`, 1 hop) | 0.33 | 0.23 | 0.23 | 0.035 | 0.14 | 0.0046 | 0.063 | 0.125 | **7.2** |
| `random_walk`, 1 hop | 0.32 | 0.26 | 0.28 | 0.040 | 0.16 | 9e-5 | 0.061 | 0.127 | 4.7 |
| `laplacian`, 1 hop | 0.37 | 0.033 | 3e-4 | 0.034 | 0.14 | 0.025 | 0.025 | 0.127 | 2.7 |
| chosen on held-out graphs | 0.32 | 0.034 | 9e-5 | 0.035 | 0.14 | 4e-5 | 0.019 | 0.128 | 1 |

With hubs the ratios are 10.8 (default), 6.0, 3.4. The default was best in one of 16 columns, by under 2%.
Is `adjacency="symmetric"` with `filter_degree=1` sensible? **No, as a silent default.** It is a graph-network habit. On unequal degrees it does not keep a uniform state: the neighbour term of a constant 1.0 ranges from 0.38 to 2.08 on my hub graph, so equal voltages, temperatures or speeds
are not an equilibrium. No sum-of-differences or averaging law has this form. It is also undefined for one-way links (it warns), and it hides the size-transfer problem instead of solving it.

**Choice plus guard** (r7, new seeds; the bake-off's 90 settings searched on held-out graphs, then the best one whose growth check passes *on the target graph*; existing step models only):

| 60-node graphs with hubs, noise 1% | default | chosen | chosen + guard |
|---|---|---|---|
| swing | 0.64 | 1e18 | **0.11** |
| linosc | 0.63 | 0.32 | **0.0002** |
| diffusion | 0.059 | 1e10 | **0.009** |
| pipe | 0.061 | 0.46 | **0.008** |
| failures (worse than hold-last), 160 runs with 1% and 3% noise | | 61 | **3** |

Selection alone is dangerous: it picks 2-3 hops and 4 delays, which explode at hubs. Selection *with* the guard is the best value in the whole list. No new mathematics.
The bake-off library lost 59 of 160 hub runs for this reason, so part of the hub advantage of its new recipe is only the missing guard. It proposes a degree threshold (1.5 times training); the growth check is better, because degree alone flags 97% of good graphs (report H).
Add the bake-off's refusal rule: held-out error above a third of persistence (297 of 303 bad runs caught, 26 false alarms in 1,517, but judged on the same runs, and 276 of the 303 are two extreme groups; without them 21 of 27).
**Correction.** New must-have: `select_graph_dmd(...)` (coupling form, hops, delays, dictionary, ridge) on held-out graphs or time blocks, with the guard on the target graph.
For the default: `"random_walk"` keeps constants, accepts direction, and cannot explode merely because a hub is larger, so it is the safer silent value; better is to make `adjacency` explicit, with a FutureWarning first. 28 of the 35 notebooks that use the class seem to rely on the default in at least one call (text search),
but on regular rings nothing changes.

### 4. MAJOR. The must-haves do not combine, because everything breaks at `delays > 1`
Delays are the library's own remedy for noise and hidden states, and sensor data need them (12 in the traffic examples, 2 in the README example).

| Item | With delays |
|---|---|
| Observer | refuses (`adaptation/observer.py:225`) |
| Residual check | fails on shapes after I added the missing attributes (r9; `analysis/residuals.py:533`) |
| Conformal | states that a delay model starts from zeros, "so the widths do not fit forecasts that get `history`" (`uq/conformal.py`, `calibrate` docstring) |
| Rates | a stacked state has no simple rate form. Bake-off, 10% noise, swing: error 0.005 without, 0.12 with 2 delays |
| Instruments, *simulated* AR(2) with hidden velocity | **fine** (objection 5) |
| Instruments, *real* PEMS07 | **unstable operator**: largest root 1.02 to 9.5 in 11 of 12 fits with 3 to 12 delays (least squares: always below 1); at 1-2 delays 7 of 8 are fine (r5) |

And `stable=True` needs the rate fit (item 3) and is an iterative non-convex fit (two forms, several L-BFGS starts, `benchmarks/size_transfer/common.py:386-448, 666-702`), so it is **not closed form**, has no standard errors, and cannot come before item 3 as the draft orders it.
**Correction.** Give each feature a support line ("delays=1 only", "undirected only", "one adjacency matrix only") and refuse loudly elsewhere. Do delays for residuals and conformal first; they are what users have.
Write the identity as "one shared least-squares fit", and mention the stable variant separately.

### 5. MAJOR. Two cures for one disease in the must-haves: instruments *and* rates
On simulated swing data the integral-form rate fit already removes nearly all noise bias. Damping error at the highest noise of the bake-off mode test (`bakeoff/modes.txt`, small swings): documented step fit +56%, step fit with 4 lags +6%, **rates -1.1%**, rates + instruments +0.5%.
The orchestrator's own numbers agree (+95% against +0.1%). Instruments earn their place in step models with delays, and there I can *strengthen* the claim (r2, truth in the model class, 60-100 seeds):

| Setting that round 1 did not test | least squares | instruments |
|---|---|---|
| only the angle measured, `delays=2`, noise 3%: decay-rate error on an unseen 100-node graph | +121% (delays 4: +8%, delays 8: +0.8%) | 0.0 to +0.9% |
| same, noise 10% | +990% (4: +85%, 8: +9%) | -2 to +2%, but 10-90% range -30 to +41% with 2 lags |
| same, directed graph, noise 10% | -234% (8: -3%) | -0.4 to -1.8% |
| `dictionary="quadratic"`, noise 10%: error of the -0.15 coefficient | -0.151, i.e. twice the true value | below 0.001; interval covers in 93-96% |

So report H's worry about squares of noisy readings is unfounded for equal noise: the constant absorbs the mean of the squared noise and the spectrum does not move. But `delays=8` is a serious free competitor that nobody in round 1 tested.
**Correction.** Take one noise cure per release. If error bars come first: instruments for step models, `delays=1` and 2, with a weak-instrument refusal. If rates come first: no instruments. Quote autocorrelated noise as the limit (20-28% bias in report H).

### 6. MAJOR. Rates (item 3) are not a must-have on the evidence; inputs are
Bake-off, all cells except the hidden-state ones, 1,760 runs: *linear* rates beat the library's selected step model in **20%** of runs, median error 1.8 times *larger*. On the six nonlinear systems 2% of runs. At hubs 58%, only because unguarded selection explodes.
The bake-off report says 28% of clean runs. With the guard of objection 3 on the same data (r7b), the existing step model beats linear rates at hubs on 5 of 8 systems, loses on swing (0.13 against 0.03) and by up to 4 times on the two linear systems.
Rates matter for (a) uneven time steps, (b) reported damping, (c) the stable variant, (d) as carrier of pairwise terms. Real reasons, but "should", not "must".
Per-node inputs have the broadest demand (three trackers, 12 research groups), are additive to one function (`identification/graph_operator.py:_regressors`), and work in both forms.
**Correction.** Split item 3: inputs into release 1, rates into release 2. `ContinuousGraphKoopmanOperator` has no `"laplacian"` mode (`operators/continuous_graph.py:81,147`), so rates also need operator work that the draft does not mention.

### 7. MAJOR. "It says 'the graph helps' in 95-100% of cases" is the extreme corner
Report H, check K: the 95% and 100% hold for **one-step** error at **10%** noise with an 80% shared driver. At 5% noise it is 72-78%, without a shared driver 30-43%. The median gains are 0.39% and 1.5%. Scored at 10 steps with one delay it is 10-18%, i.e. mostly the right answer.
My replication with other dynamics (r1): 70% at one step, 43% at ten steps, and **0%** if a gain of 1% is required.
The docs sentence (`limitations.rst:98`, `README.md:161`) speaks of helping *on your data*, meaning forecasts. It is incomplete, not wrong.
**Correction.** "A lower one-step error with the graph is not evidence of influence: with noisy sensors and a common driver it occurred in most of our simulations, by less than 2%." Change the advice to: compare at your forecast horizon, require a margin, and remove the season first.

### 8. MAJOR. The growth check: rename the message, restate the scope
It is the best item in the draft, and it held up on settings nobody had tried (r7: delays up to 4, quadratic lifts, nonlinear systems): **61 of 61** failures on hub graphs found, 0 false alarms on 78 good forecasts with similar graphs (2 failures there were stable but wrong, and silent). But:
- **False alarms are not 1%.** On hub graphs 14 of 99 good forecasts were flagged (14%).
- **It flags correct growth.** For a reacting system that is unstable only on *large* networks (r3b), 72 of 72 forecasts were right and 60 were flagged (83%). Growth on the new graph and not in training is then the finding, not an error. Say "modes grow 100-fold on this graph and did not in training", not "will blow up".
- **It cannot fire for the default model.** Degree-normalised coupling has eigenvalues in [-1, 1] on every graph; the paper says such models "are not subject to the limit". The error at hubs is then bounded and silent (default: 0.64 on swing).
- **It is not "tested".** `git grep critical_eigenvalue` finds nothing in `tests/`; it is benchmark code for one Laplacian on undirected graphs, scanning a fixed grid of eigenvalues.
- **It is not free inside `predict`.** `spectrum()` on a grid with 9 observables per node: 1.1 s at 1,024 nodes, 39 s and 5.3 GB of eigenvectors at 2,025; `dual_random_walk` 59 s at 400 nodes, because it falls back to the dense matrix. It needs a Lanczos bound plus a scan of small matrices, and a matrix-free path for two-way coupling.
- The paper calls its 3,933 of 3,940 a confirmation of the algebra, not "an empirical discovery", and 92-94% near the limit. Quote it that way.

### 9. MAJOR. Unequal nodes and wrong links do far more damage than anything on the must list, and appear under "Later"
Bake-off, best rate recipe, median error against the clean case: unknown node offsets x1,800, unknown node gains x690, 10% missing links x540, 10% extra links x360, 3% noise x9, hubs x1.1. Real networks have all of the first four.
With unequal nodes the pairwise recipe loses to the current library in 88% of runs; with 30% wrong links in 87%.
Hidden offsets have a cheap cure: estimating one constant per node cut the error 4 to 280 times on six of seven systems (bake-off 3.4), and report B found a coupling of 0.42 instead of 1.0 without it. The tuned current library is as good or better on four of the seven. With equal nodes, offsets cost 2 to 190 times, so they must be a *candidate*, never the default.
**Correction.** (a) Node offsets become one candidate in the settings search, release 2. (b) A cheap check that nodes differ (report H, candidate 6) should precede any node-specific fit.
(c) Shrunk node matrices can stay "later": at most 3% on the one real data set.

### 10. MAJOR. Pairwise terms: the claim holds only for the right terms, equal nodes and a correct graph
Kuramoto 0.26 -> <0.01 is confirmed (0.14 -> 0.0001 on fresh seeds against the library's selected model). Where the true coupling is **not** in the term list, the recipe beats the library in 28% of runs and fails (worse than hold-last) in 10 of 180. At 10% noise the Kuramoto gain shrinks from about 900 to 12 times. With start states 1.5 times larger than in training, 6 of 10 swing forecasts are worse than hold-last (library: 0 of 10). With a hidden velocity it fails everywhere unless delays are added.
It is a different model class (no global operator), and the landscape report recommends a PySINDy recipe first.
**Correction.** Not in the first two releases. Publish the recipe page now. If built, always behind the same held-out choice between it and the plain model: that choice is what rescues the bad cells.

### 11. MAJOR. Season: right idea, overstated evidence, one trap
r5, all 883 sensors, 12 steps: MAE 33.4 without; weekly profile with 58 / 28 / 14 days of training 20.4 / 21.3 / **23.2** (second test period 21.3 / 22.1 / 23.8). So two weeks keep about three quarters of the gain. The number depends on training length and gap; quote a range.
- **Trap:** with one week the profile *equals* the training data, the residuals are exactly zero, and the fit is empty: MAE 31.6 and 35.1, in the second period worse than no season (32.7). A time-of-day profile gives 25.9. Refuse fewer than two full periods.
- "Without it the graph looks useful": by 1.1% (33.4 -> 33.1); after it 0.0 to -0.5%. The library's own benchmark (50 sensors, no season) already finds *no* gain from the graph. So this is no strong argument.
- One domain, one variable, one network. The cached METR-LA and PEMS-BAY sets hold one day, so nothing can be checked there. Power, water, buildings: untested.
- Report G has 21.4 for this model and 21.2 for a version with *node-specific* weights. Say "about 21".

### 12. MAJOR. Item 4 is seven items, and the "fix" for missing neighbours is a design decision
- It is **documented behaviour** (`docs/source/data.rst:85-87`), not an unknown defect. I reproduced the size: 2-6% error with zeros, 10-84% with an absurd filler of 5.
- Dropping rows with any missing neighbour leaves, with 10% gaps: 53% of rows at degree 4 and 1 delay, 11% at 4 delays, **0.2%** at 12 delays, 3% at a hub of degree 30 (r8). Report B measured that zero filling was nearly unbiased for averaged coupling while complete neighbourhoods kept 4-23% of the rows.
**Correction.** Reweight over observed neighbours for averages (GNAR's rule). For sums, bridge short gaps in time and use only windows with observed end points, as the bake-off recipe does (error x1.2 at 20% missing); drop the rest and report how many rows remain. Do the same in `predict`. Split item 4 (section 4).

### 13. MINOR. False or loose statements about today's code
| Draft | Fact |
|---|---|
| `GraphKoopmanEnv` "refuses coupled operators, steers the node average" | **False** on both counts. I built it on `koopman="graph"` and stepped it (r10). The reward is any user function (`env.py:44,206`). True: one action vector for all nodes. The refusal is `mpc/controller.py:86-91` only |
| "intervals on any graph" | only undirected graphs or one adjacency matrix with distinct eigenvalues |
| "memory ~1 GB per million rows" | with 12 lags and 1 hop. A 100-node network needs 10,000 steps to get there. Item 9 could be dropped without anyone noticing |
| "exists, tested" | see objection 8 |
| `GraphDMDBaseline` not exported, no `save`, rejected by residuals, mode shapes, conformal, observer | **True**; I reproduced each error |
| "No other tool offers this combination" | absence claim from reading docs; the landscape report gives 90% for Python, 75% for any language. Write "we found none" |

### 14. MINOR. Modal table and state-space export are cheaper than ranked
Damping ratio and participation follow from the stored eigenvectors; `effective_matrix` exists (`operators/graph.py:1140`). Both are small, need no evidence, and serve the one domain with visible demand. Without them item 1's intervals have no table to stand in.

---

## 2. Which numbers must be marked "simulated only"
Noise correction, interval coverage, false "graph helps" rates, growth check, stable fit, rates, pairwise terms, node corrections (2-5x), missing-neighbour bias, and every number for the platoon idea. Real data so far: PEMS07 (season; naive standard errors 6-10 times too small; node corrections at most 3%; graph gain about 1% or none), one day each of METR-LA and PEMS-BAY.
On that real data the noise-corrected fit was **unstable at the delays traffic needs** and no evidence shows that it helps. The transfer claim has **no** real evidence at all.

## 3. Removals
| Candidate | Who is hurt, what depends on it | My ruling |
|---|---|---|
| `TubeKoopmanMPC` (823 lines) | a few test files, no tutorial; its docstring admits the missing guarantee | **Deprecate now** |
| `KoopmanMPC`, `qp.py` (1,362) | tutorial 31, FAQ, reaction page, many test files, `[mpc]` extra | Deprecate **after** the matrix export and its recipe exist. The draft hides a conflict: report C counts 12 groups (most frequent purpose of Koopman-plus-network papers), report D says drop. Both agree on inputs and export |
| `GraphKoopmanEnv` (801) | tutorial 15, `[rl]` extra; works with coupled models | **Demote only**. The stated reason is false |
| Sheaf, cell, simplicial, cochain (2,849 source, about 1,500 test lines) | tutorials 43 and 52, exports at top level, `serialization.py`, `explain.py`, old checkpoints | Remove from top level and capability tables, mark experimental, delete at 1.0. Loading old files must keep working one release longer |
| **Hypergraph** (1,572 source, about 2,300 test lines) | 37 source files mention it, 35 test files, tutorials 27, 39, 43, consistency losses, matrix-free, export, Bayesian code | **Do not remove.** This is a core rewrite with risk and no user benefit. Move out of the first table |
| `analysis/sindy.py` (619) | tutorial 32, `identification/sparse_factors.py`, tests | Demote until the regression table exists; then deprecate |

Demoting is enough in 0.19. It costs little and removes the real harm: 37 top-level names with sheaves but without the recommended model. **Not mentioned in the draft but worse for a new user:** ten `koopman=` kinds (`operators/contract.py:28`), more operators beside them, and 15 classical baselines, with no decision table that starts from the user's problem.

## 4. Effort, from the code (source lines are my estimates; tests and docs about double them)
| Feature | Files | Lines | Hidden dependencies |
|---|---|---|---|
| Export, `repr`, `summary` without errors | `__init__.py`, `baselines/graph_dmd.py` | 80 | none |
| Accepted by residuals and mode shapes, `delays=1` | `graph_dmd.py` | 60 | attributes `training`, `encode`, `decoder`, `koopman`, `latent_dim`, `uses_*`. My 15-line adapter made both work (r9) |
| Same with delays | `analysis/residuals.py` | 60 | per-window lift |
| Conformal | `graph_dmd.predict`, `uq/conformal.py` | 60 | `is_continuous` is only the first error; next `predict(controls=, future_topologies=)`; then `history` for delays |
| Observer | `adaptation/observer.py`, `_evaluation.py` | 80 | six uses of `next(model.parameters())`, `model.modules()`. Delays: separate, medium |
| `save`/`load` | `graph_dmd.py` or `serialization.py` | 100 | the serializer **refuses** `adjacency="laplacian"` (`serialization.py:817`), the setting for physics |
| Table/graph input by name | new module, `data/containers.py` | 200 | edge direction is opposite to PyG here; state it |
| Settings search + guard | new module, `operators/graph.py` | 250 | cheap spectral bound; folds by graph or time block |
| Node inputs | `identification/graph_operator.py`, `graph_dmd.py` | 120 | containers already hold per-node inputs; `require_identifiable_graph_operator` rejects them (line 93) |
| Node offsets | same | 80 | needs a calibration call for new nodes |
| Instruments + clustered errors + mode intervals | new module, `spectrum_types.py` | 350 | row labels in `GraphRegression`; dynamic graphs give several filters |
| Damping ratio, participation, `(A,B,C,d)` | `spectrum_types.py`, `operators/graph.py` | 150 | left eigenvectors; none for defective matrices |
| Rates | `graph_operator.py`, `continuous_graph.py`, `gedmd`-like path | 300 | no Laplacian mode in the continuous operator; saving; uneven steps |
| `stable=True` | port of 150-200 benchmark lines | 250 | needs rates; undirected; no errors; iterative |
| Pairwise terms + `linearize` | new model class | 600+ | ODE solver, range limit, own selection |

**Order.** (0) Docs corrections and demotions, now. (1) Export, `repr`, residuals and modes. (2) Settings search with guard and the new default warning. (3) Node inputs, matrix export, damping ratio. (4) Table input by name. That is **one release** for one maintainer.
(5) Error bars with instruments, conformal and residuals with delays, missing-neighbour rule. (6) Rates, offsets, seasonal transform. Then the platoon test decides about the rest.

## 5. What a new user misses first, what a referee asks first, what nobody would miss
- **User with own data:** loading a table and graph without silent misalignment; which `adjacency`, hops and delays to use; a printed result; a plot of forecast against truth. The draft has the first and third. Plots are absent from the draft (all 58 tutorials draw by hand).
- **Referee:** (1) error bars, (2) comparison with the node's own past *and* a matched non-neighbour, (3) sensitivity to wrong links and unequal nodes, (4) one real example. The draft covers 1 and half of 4.
- **Droppable:** chunked fit, EM, re-lifting, shuffled placebo, the pairwise model as a built-in, a separate `stable=True` before rates.
- **Essential and missing:** defaults and settings choice; delays support; amplification on directed graphs; node offsets; a decision table for operators; known future graphs in `GraphDMDBaseline.predict` (it holds the graph fixed, `graph_dmd.py:339`, while its fit accepts changing ones).
- Reproducibility is fine: closed form, no seed. Refits agree.

## 6. My ranking
**Release 1 (must)**
1. First model as full member, part A: top-level export, readable summary, residuals, mode shapes, save, labelled table input.
2. Settings chosen on held-out graphs or time blocks, guarded on the target graph, refused when held-out error is no better than a third of persistence; end the silent `"symmetric"` default.
3. Growth check in `predict` and `spectrum`, worded as growth, with amplification for directed graphs.
4. Per-node inputs and known node constants in the step fit.
5. Damping ratio, participation, `(A,B,C,d)` export.
6. Docs: what "the graph helps" does and does not mean; operator decision table; demotions.

**Release 2 (should)**
7. Clustered errors and intervals with instruments; support limits stated. Do not publish intervals without the noise correction.
8. Delays in residuals, conformal and observer; reweighting for missing neighbours.
9. Node offsets as a candidate in the search, with a check whether nodes differ.
10. Seasonal transform (two full periods minimum) and a recipe.
11. Rates with uneven steps.

**After the platoon test**
12. Pairwise terms as a second candidate in the same search (this is where `linearize` pays: local modes at large swings), or only the PySINDy recipe. 13. Stable rates: the bake-off saw no need (no linear rate forecast exceeded an error of 10 in 1,820 runs), but its hubs are small. 14. Shrunk node matrices.

**Drop:** shuffled placebo, `test_coupling` under that name, chunked fit, EM, re-lifting as a feature, removal of hypergraphs.

## 7. Limits of this review
- Simulated evidence for objections 1-3, 5, 8-10. The bake-off simulators favour additive physical coupling; averaging systems are 2 of 8.
- In r1 a shared driver with memory does make neighbours *predictive*. The test is then right about prediction and wrong about influence. The objection is to the draft's wording and promise.
- r2 uses truths inside the model class and white sensor noise. PEMS07 shows that this does not carry over.
- r5 estimates the profile on the same days as the fit, which hurts short records.
- r7 and the bake-off use hubs of about 2-3 times the training degree. The size-transfer paper goes much further.
- Line counts are estimates from reading, not from writing the code.
