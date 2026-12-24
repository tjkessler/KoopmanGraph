# H. Statistical inference and trust for fitted linear dynamics on networks

Question: a researcher fits `K_self` and `K_nbr` and reports a mode, a damping, or a coupling. What must the library give
them so that the claim survives review?

**Short answer.** The point estimate comes with no error bar, no noise correction, and no check of the assumptions behind it.
In my simulations (settings in section 5) that produces wrong claims, not just missing decoration:

| Claim a user would publish today | What happens | With the proposed tool |
|---|---|---|
| "The decay rate is x" (noise 0.01, 8 recordings) | 9% too fast; no interval is given, and a textbook OLS interval contains the truth in 45% of cases (25% with 20 recordings) | instrumented fit, clustered by recording: bias 0.0%, coverage 95.3% |
| "Neighbors influence each other: held-out error is lower with the graph" (independent nodes, shared regional load, 10% noise) | the documented check says yes in 95% of recordings (100% with `delays=4`) | instrumented test says yes in 2% (nominal 5%) |
| "The system changed between two recordings" (it did not; 5% noise, regional load) | naive test: 74%; clustered but not noise-corrected: 71% | instrumented and clustered: 6.5% |
| "The operator transfers to this new graph" | silent divergence on graphs with large hubs | growth check: finds 98% of failures, 1% false alarms |
| "The graph is known" (5% of lines missing) | decay 12.5% off, frequency 2.3% off, one-step R2 still 0.997 | pair check restores 480 of 480 missing lines (ideal conditions) |

Zero occurrences of bootstrap, instrumental, standard error, p-value, confidence interval, or change point exist in
`src/koopman_graph` outside `density/` (grep, 2026-12-23). `density/` already has the right pattern
(`DensityFitReport.standard_errors`, `.covariance`, `.undetermined`, `density/model.py:72-111`). The recommended first model
does not.

Marks: [read full] = I read the relevant sections of the text; [read abstract]; [snippet only].
"My check" = script in `round1/`, output in the `.txt` of the same name.

---

## 1. Ranked candidates

### 1. Standard errors and intervals for the operator, its rates, and its frequencies

**Need.** Everyone who prints a number. Tutorial 02 of the library itself finds a mode "12% too fast" and asks "How typical is
that?"; it answers by simulating further recordings, which a user with one recording cannot do. In power systems, intervals for
damping from one ambient record have been a research topic for 20 years, because repeated experiments are "prohibitive"
[Zhou, Pierre, Trudnowski 2006, read abstract]; Ghasemi and Canizares derive them from the parameter covariance of one fit and
match Monte Carlo on two benchmark grids [read full, partly]. Structural engineers do the same with subspace identification
[Reynders 2008; Doehler and Mevel 2013: snippet only]. Statistics packages for the sister model class report them by default:
statsmodels' VAR (`bse`, `cov_params`, `test_causality`, `test_whiteness`) [read docs page], and GNAR in R through `lm`
[read full, partly].

**Method.** Stack all rows, `beta = (X'X)^-1 X'Y`. Sum the scores `x_n e_n'` within clusters (recording if there are enough of them,
otherwise time step or time block), sandwich them, and use `t(G-1)`. For an eigenvalue of `S(mu) = sum_h mu^h K_h` with left and
right eigenvectors `u, v`: `d lambda = u' dS v / (u'v)`, `d s = d lambda / (lambda dt)`. Closed form, milliseconds, no resampling.
The guide by MacKinnon, Nielsen and Webb recommends reporting the number of clusters, the jackknife variance (CV3), and a
wild cluster bootstrap [read full, partly].

**Measured.**
* My check D (300 seeds, 8 or 20 recordings on different grids, decay rate on an unseen 324-node grid), coverage of nominal 95%:

| Setting | naive OLS formula | clustered, t(G-1) | jackknife CV3 | percentile cluster bootstrap |
|---|---|---|---|---|
| G=8, noise 0.01, **uncorrected** fit (9% bias) | 45% | 8% | 10% | 4% |
| G=8, noise 0.01, instrumented fit | 100% (3.8 times too wide) | 95.3% | 95.7% | 87.7% |
| G=8, load noise with common share 80% | 77% | 93.9% | 94.6% | 86.1% |
| G=8, damping differs by 20% between recordings | 68% | 93.5% | 94.5% | 86.0% |
| G=20, noise 0.01, instrumented fit | 100% | 95.3% | 95.4% | 92.1% |

* My check C (200 seeds, one 30 s ambient recording, 60 nodes): with regional load noise the naive interval covers 49%, clustering
  by time step 97%, 30-step block bootstrap 93% (100 seeds). With independent load noise the naive interval is fine (97%).
* My check M, **real data** (PEMS07, 98 days, 883 sensors): the naive standard error of the neighbor coefficient is 6 to 10
  times too small compared with clustering by day. Fitting each of 14 weeks and comparing pairs at the 5% level, the naive formula
  calls 57 to 98% of the pairs different (1 to 12 delays); clustering by day calls 13% different at 12 delays (33 and 54% at 3 and 1). Some weeks may truly differ.
* Literature: asymptotic intervals for network autoregressions reach 0.949 to 0.951 at N=100, T=150 to 600, when the error covariance
  is modeled [Yin, Safikhani, Michailidis, Table 3, read full, partly].

**Bagging is not a substitute.** BOP-DMD reports the spread over random subsets. The paper shows no coverage [read full]. The spread
depends on the subset size the user picks (my check: 60% subsets give intervals about 20% too narrow, 88 to 93% coverage without
and 78 to 89% with regional load noise). A PyDMD maintainer opened issue 616 in November 2026: all eigenvalue uncertainty is turned into
growth or decay, and the behavior is "opaque to users" [read full]. `BayesianKoopmanUQ` here has the naive problem and says so in
its docstring ("Residuals are treated as independent across nodes and time"), needs a neural model, `filter_degree=1`, and no delays.

**Today.** `GraphDMDBaseline.fit` stores only the operator (`baselines/graph_dmd.py:285`); `identify_graph_operator` returns only
matrices (`identification/graph_operator.py:262-311`); `IdentificationReport` has errors and a radius.

**Also solves excitation.** My check J, with the library: a 36-node grid kicked along one graph mode. The fit forecasts its own
recording with error 1.3e-5 and another grid with error 2.4, and issues no warning. The neighbor coefficient was 0.034 +/- 0.049
against an exact -0.20; with random kicks -0.197 +/- 0.000. A field `undetermined`, as in the density report, would flag this.
(The interval misses the truth because noise bias is not in it: candidate 2 is needed as well.)

**Fit.** `model.fit(data, cluster="recording")`, then `model.report` (coefficients, `standard_errors`, `covariance`, clusters,
`undetermined`) and `model.spectrum(..., intervals=0.95)`, or `model.rates(mu)` with intervals along the dispersion curve.

**Effort** M. **Risks.** Few clusters: I tested 8 and 20 recordings; with fewer, fall back to time blocks and say so. The intervals hold for the model class;
they say nothing about nonlinearity or wrong edges. Ridge must stay negligible. Defective eigenvalues break the delta method: refuse there.

### 2. Noise-corrected fit: instruments from earlier readings

**Need.** Bias from sensor noise does not shrink with more data [Dawson et al. 2016, read full, partly; Hemati et al. 2017, read
abstract]. The library documents this and recommends `delays=4`. The TLS and forward-backward baselines exist only without a graph.

**Method.** The error of row t+1 contains the noise at t and t+1 only, so readings at t-1 and earlier are valid instruments:
`Xhat = W (W'W)^-1 W'X`, `beta = (Xhat'X)^-1 Xhat'Y`, with `W` = the same regressors (self and filtered) at t-1, ..., t-q.
Five lines on top of `graph_regression`. Pooling over nodes and graphs is unchanged, and no noise level is needed.
This is Algorithm 3 with Corollary 12 of Wanner and Mezic (2022), proved consistent for random dynamics with noisy observables
[read full]; subspace DMD (Takeishi et al. 2017) rests on the same idea [read abstract]. Zhang et al. (2025) prove a finite-sample
error of order sqrt((m+n)/T) for the instrumental and the bias-compensated estimator, the rate without observation noise
[read full, partly].

**Measured (my check A: 8 grids of 36 nodes, 40 steps, 10 seeds; error of the decay rate on an unseen 324-node grid; mean, sd over seeds).**

| Fit | docs setting, noise 0.01 | half amplitude | linear, noise 0.03 | linear, noise 0.10 |
|---|---|---|---|---|
| Least squares (today) | +10.6% (1.4) | +41.8% (3.9) | +95% (8) | +980% (76) |
| `delays=2` | +3.6% (0.7) | +12.6% (0.9) | +28.5% (1.9) | +312% (21) |
| `delays=4` (documented workaround) | +1.0% (0.5) | +3.1% (0.4) | +7.2% (0.9) | +78% (6) |
| **Instruments, 1 lag** | +0.8% (1.1) | -0.2% (1.3) | -0.3% (2.1) | -2.3% (15) |
| **Instruments, 4 lags** | +1.3% (1.0) | -0.3% (1.1) | -0.7% (1.7) | -1.9% (6) |
| Bias-compensated, noise level known | +0.2% (0.9) | -0.1% (1.5) | 0.0% (2.5) | +2.1% (20) |
| Output error (shared optimized DMD) | -1.5% (0.5) | -0.4% (0.3) | -0.1% (0.5) | -0.3% (1.5) |

So the workaround is adequate at the noise level of the docs and fails quietly above it; instruments keep the bias near zero and pay
with variance. Ambient data (check B, 40 seeds, 30 s, 10% noise): median damping error OLS +129%, `delays=4` +11%, instruments
+2 to +3%. There the workaround also costs accuracy in frequency (mean error 0.68% against 0.36 to 0.41%).

**Honest limits, all measured (check H).**
* *Forecasts:* it fixes the operator, not the noisy starting state. At noise 0.03 the error after 40 steps falls from 0.108 (OLS) to 0.005,
  but `delays=4` reaches 0.003, and at one step `delays=4` is four times better. At noise 0.10 the order turns after 40 steps
  (0.065 against 0.097). Advice: instruments for modes, rates, tests; delays for forecasts.
* *Colored noise breaks it.* With autocorrelation 0.3 one lag leaves +20%, lags 3-4 leave +0.5%; with 0.7 they leave +28% and +8%.
  Output error stays within 0.3% in both. An estimate that moves when the lag moves is the warning sign, so show several lags.
* *Weak instruments.* On real traffic data with 3 delays the standard errors explode (0.6 to 11 against 0.03 to 0.07).
  Offer it for `delays=1` first; report the smallest canonical correlation and refuse when it is weak.
* It reads any unmodeled memory as noise. Then the correction is wrong, not just imprecise.

**Today.** Nothing in `identification/` or `GraphDMDBaseline` (grep "instrument": 0 hits).

**Fit.** `GraphDMDBaseline(noise="white", instrument_lags=2)`; `fit` also reports the noise level it implies (from
`E[e_t y_t'] = -sum_a tr(L^a)/N K_a Sigma`), which `KoopmanObserver` takes as an input and does not estimate (`limitations.rst`).

**Effort** S (estimator), with candidate 1 M. **Risks**: above.

### 3. A growth check before a fitted operator is used on a new graph

**Need.** The library's selling point is transfer, and it neither checks nor warns (`baselines/graph_dmd.py:327` `predict`, `:382` `spectrum`).
The method is already written and tested in `benchmarks/size_transfer/common.py:775` (`critical_eigenvalue`) but not in the package.
The repository's own paper reports that it predicted 3933 of 3940 failures with 98 false alarms among 5360 good forecasts, and
recommends to report the critical eigenvalue together with a model (`papers/size_transfer/discussion.tex:4,16`) [read, partly].

**Method.** For each graph eigenvalue `mu` of the new graph, `rho(sum_h mu^h K_h)`; warn if `rho^steps > 10` and no such growth occurred
on the training graphs. One extreme eigenvalue of a sparse matrix plus a few small ones.

**Measured (my check G, 500 random graphs with hubs, 119 failures; own code, independent of the paper's).**

| Rule | failures found | false alarms on good graphs |
|---|---|---|
| a mode grows tenfold over the horizon | 98% | 1% |
| largest graph eigenvalue beyond the training range | 100% | 100% |
| largest degree beyond the training range | 100% | 97% |
| eigenvalue beyond 3 times the training range | 100% | 55% |

This refutes the obvious "outside the training spectrum" warning: the linear model often extrapolates well (median error 0.0014
at 2 to 3 times the training maximum). The predicted growth is the right quantity, not the distance from the data.

**Fit.** `GraphTransferWarning` in `predict`/`spectrum`, and `model.critical_eigenvalue(steps)` plus the training range in the report.

**Effort** S. Do it first. **Risks.** Finds divergence only, not stable but wrong forecasts; the paper says so and gives a nonlinear
example where it caught 5 of 52. Systems that truly grow need an off switch.

### 4. Tests that answer "does the graph matter?" and "are these two systems the same?"

**Need.** The docs tell users to fit `filter_degree=0` and compare (`limitations.rst:98`, `README.md:161`, tutorials 03 and 24).
That answers "does it forecast better", and users will read "nodes influence each other". The two differ when readings are noisy
and nodes share a driver: a neighbor's reading then carries information about the node's own true state. Known elsewhere: noise creates
spurious Granger causality and hides true causality [Nalatore, Rangarajan, Ding 2007, read full, partly]; peer regressions that instrument with group
membership exceed OLS through measurement error alone, which passes for social effects [Angrist 2014, read abstract].

**Method.** Wald statistic `b' V^-1 b` for `K_nbr = 0`, or for the difference of two fits, with `b` and `V` from candidates 1 and 2.
The same contrast tests symmetry of direction (`K_fwd = K_bwd` with `dual_random_walk`) and the number of hops.

**Measured (checks E and K).** *Independent* nodes, 80% of the load noise regional:

| Rate of "the graph matters" | noise 0% | 5% | 10% | true weak coupling, 5% noise |
|---|---|---|---|---|
| held-out one-step error, library, `delays=1` | 29% (own code) | 72% | 95% | 90% (own code, 2 hops) |
| held-out one-step error, library, `delays=4` | not run | 78% | 100% (median gain 1.5%) | not run |
| F-test with independent rows | 6.5% | 65% | 100% | 94% |
| **instrumented, clustered** | 4.0% | 3.5% | 2% | **92%** |

Without a common driver every rule except the held-out comparison is at 3 to 7%; the comparison says yes in about 30 to 43% by chance,
because it has no threshold. *Two recordings of one system* (5% noise, regional): naive 74%, clustered 71%, instrumented 6.5%;
power for 50% more damping: 87%. A likelihood-ratio test for equal VAR coefficients with unequal noise exists (DelSole and Tippett 2026),
but its size reached 20% at a nominal 5% in their simulations, and they suggest bootstrap calibration [read full, partly].
On the shipped day of METR-LA, PEMS07 and PEMS-Bay, one-delay neighbor coefficients fall from 0.19-0.20 (OLS) to 0.02-0.06 with
instruments. Noise is one explanation, unmodeled memory another; I cannot separate them, so treat this as a hint.

**Fit.** `model.test_coupling()`, `compare_fits(a, b)`, each returning statistic, degrees of freedom, p-value, clusters.
Change the docs sentence now, whatever else is built.

**Effort** S once 1 and 2 exist. **Risks.** p-values invite misuse; a rejected null is still not causal (unrecorded nodes, colored
noise). Many restrictions with few recordings are invalid: cap the number by the clusters.

### 5. Check the edge list against the residuals

**Need.** The model takes the graph as truth. Theory: errors in the network leave inference intact only if they vanish faster than
1/sqrt(T) [Yin et al., Prop. 3.10, read full, partly]; a few wrong links are harmless in large samples [Lewbel, Qu, Tang 2024, read abstract].

**Measured (check F, 20 seeds x 8 grids of 36 nodes).** One-step R2 cannot see the problem:

| Wrong lines | decay error | frequency error | one-step R2 |
|---|---|---|---|
| none | 0.6% | 0.0% | 0.9986 |
| 5% missing | 12.5% | +2.3% | 0.9969 |
| 5% spurious | 17.2% | -4.6% | 0.9952 |
| 10% rewired | 44% | -5.2% | 0.9888 |

**Method.** For each pair the score of one more unit of coupling, `z_ij = sum_t e_i' S^-1 K1 (x_j - x_i) + (i<->j)`, standardized.
Flip the worst pair per graph, refit, repeat until no |z| passes a Bonferroni limit.

**Measured (checks F2, F3).** Exact model: 5% missing, 480 of 480 restored and 0 correct pairs touched; 5% rewired, 958 of 960 with 2 wrong
changes, decay error 27% -> 0.7%; 10% rewired, 1862 of 1914 with 25 wrong changes. Correct graphs: 0 changes in 160.
Approximate model (sine coupling, inertia and line strength +/-20%): 253 of 288 with 29 wrong changes in 48 graphs. At +/-50% it breaks
down: 69 of 288, or 173 with 304 wrong changes, depending on the threshold. With sine coupling it also accuses about one correct pair in each
correct graph, so the output is a list of suspects, not a verdict.

**Fit.** `suspicious_edges(model, data)` returns a ranked table for the user to inspect. It must not rewrite the graph.

**Effort** M. **Risks.** Dense N x N scores; only for coupling through differences; heterogeneous nodes look like wrong edges
(run candidate 6 first). I found no published method in exactly this form, so the evidence for *accuracy* is mine alone, on simulations.
Overlaps with `learn_topology`, which replaces the graph instead of auditing it.

### 6. Do all nodes obey one rule?

**Need.** First item in the library's own list of limits, with no tool to test it. In econometrics this has a standard name (slope
homogeneity) and test [Pesaran and Yamagata 2008, read abstract]; pooling different dynamics biases the average
[Pesaran and Smith 1995, bibliographic record only].

**Method.** For every node regress its residual on its own regressors, instrumented; Wald test of the deviation; list the outliers.

**Measured (check I, 15 seeds x 8 grids, noise 0.01).** Two of 36 machines with 1.5 times the inertia: 96% found (40 steps), 100% (150 steps),
81% with load noise. False flags 0.0 to 0.2% of normal nodes, up to 1% when odd nodes are present. The estimated pull correlates
0.89 to 0.98 with the inverse inertia (0.73 with load noise), so it also suggests the feature to add.

**Fit.** `node_deviations(model, data)` -> estimate, error, p-value per node; hint in `report` if more than expected deviate.

**Effort** S to M. **Risks.** Needs tens of time steps per node. Speaks to W6: shows *whether* heterogeneity matters before one builds for it.

### 7. Choose coupling form, hops, and delays on held-out graphs

**Need.** The default settings are a poor guess for physical networks, and tutorial 57 writes the loop by hand.

**Measured (check J, library, 30 candidates, 8 seeds, 30-step error on an unseen 144-node grid).** Default settings 0.52; chosen by held-out
graphs 0.005 (best possible 0.005). At noise 0.05: 0.44 against 0.011. *Which* criterion hardly matters: BIC, held-out one-step error, and
held-out roll-out error came out equal, although BIC counts every row as independent.

**Fit.** `select_graph_dmd(data, adjacency=[...], filter_degree=[...], delays=[...])` leaving out whole graphs (time blocks if there is one).

**Effort** S. **Risks.** Convenience, not new capability; a short recipe in the docs gives most of the value. One system tested.

**Suggested order:** 3 (days), docs fix from 4, then 1 + 2 as one release ("error bars and noise correction for the graph fit"), then 4,
then 6, 5, 7. Items 1 to 4 share one covariance object. To pay for the added surface, `BayesianKoopmanUQ` could later take its
covariance from there, and the noise advice in three docs pages shrinks to one setting.

---

## 2. Considered and rejected

* **Porting BOP-DMD to graphs**: no calibrated coverage, slow, open design problems in PyDMD (issue 616); candidate 1 is closed form.
* **Output-error fit (shared optimized DMD)** as default: the most accurate for free decay (3 to 5 times less spread than instruments) and immune to
  colored noise, but nonlinear, needs a start value, and assumes no process noise. With process noise it fails completely:
  on ambient data it found no damping at all (error -98 to -106%, check N, 16 seeds). A good later option for ring-down records only.
* **Maximum likelihood with one Kalman filter per graph mode** (the efficient version of Kalman-EM): recovers the noise level (10.0% and 9.9% for a true 10%)
  but was no more accurate than instruments (mean damping error 9.0% against 9.1 to 9.4%, check N), takes 7 to 11 s instead of milliseconds, and needs a
  fixed undirected graph and equal noise at all nodes. Not worth a feature; useful as a test oracle.
* **Warning "graph outside the training spectrum"**: 97 to 100% false alarms (check G).
* **Naive cluster-percentile bootstrap**: 86 to 90% coverage with 8 recordings; closed-form `t(G-1)` is better and free.
* **Residual whiteness (AZ test; Zambon and Alippi 2022, read full, partly)**: elegant and distribution-free, but a sign test over edges in
  my check rejected 79% of recordings with a *correct* graph, because the residuals of a nearly deterministic system are filtered measurement noise, which neighbors share.
* **SIMEX, Frisch scheme, total least squares for graphs**: need the noise level or a noise ratio; the filtered regressors `L^h y` have
  correlated noise, so plain TLS is wrong here. Instruments need neither.
* **Change-point detection for network autoregressions** (Han and Lee 2024, metadata only; Enikeeva et al. 2023, read abstract; online DMD, Wadinger et
  al. 2024, Khamesi et al. 2024, snippet only): `detect_anomaly`, `monitor_critical_transition`, and RLS exist. The two-fit test of candidate 4 on
  adjacent windows gives `detect_anomaly` the calibrated threshold it lacks; no new module.
* **Sampling pseudospectrum** (Wormell 2026, read full, partly): rigorous test for eigenvalue locations, but an optimization per point of the
  plane and a Julia package; the shared operator has few coefficients, so the delta method suffices. Worth watching for large dictionaries.
* **Identifiability theory for networks** (van Waarde et al. 2019; Kivits and Van den Hof 2021; read abstract): concerns unknown graphs or
  partly measured nodes. With known graph and shared matrices, a large standard error is the practical answer.
* **Stabilization diagrams**: made for model order in subspace methods. With few shared coefficients, showing the rate against the number of
  delays or instrument lags does the same; a plot recipe, not a feature.
* **A leakage detector**: leakage affects 329 papers in 17 fields (Kapoor and Narayanan, preprint abstract), and weak baselines 60 of 76 papers on ML for
  fluid PDEs (McGreivy and Hakim 2024, read full, partly). Splits by whole graph (candidate 7) and the existing hold-last baseline cover our cases.

## 3. Not found or not verified

* No paper that measures *coverage* of intervals for DMD or Koopman eigenvalues with network data, and none that applies instruments to a graph
  operator shared by nodes. The combination in candidates 1, 2, and 4 is standard econometrics applied here, not a cited recipe.
* No study of false network effects from noise plus a common driver in *network autoregression*; the evidence is from bivariate Granger
  causality, peer effects, and my simulations.
* Reynders 2008, Doehler and Mevel 2013, Staudenmayer and Buonaccorsi 2005, Pesaran and Smith 1995: paywalled or blocked; title and data checked, not the text.
* User demand is indirect: PyDMD 616, pyOMA2 issue 19 (a user asks how to switch on uncertainties), statsmodels 3143. Nobody asked this library.
* All my checks except L and M are simulated, mostly with one physical system (swing equation), undirected graphs, and white noise.
  Directed graphs, quadratic dictionaries (where noise also biases products), and masks were not tested.

## 4. Questions for a second round

1. How should the correction work for `dictionary="quadratic"`, where squares of noisy readings have a biased mean? This matters for most
   nonlinear users, and instruments alone do not fix it.
2. Does the coupling on real traffic or grid data survive the instrumented test with enough lags and long records (PEMS07, 98 days), or is part of
   the reported gain of the graph (2 to 4% on METR-LA) denoising?
3. Can candidates 5 and 6 be separated when both occur, and do they hold on one real network with known errors in its map?

## 5. Settings of the checks

Swing equation on jittered 6x6 lattices as in tutorial 57 (damping 0.15, coupling 1, step 0.2, noise 0.01, starts 0.6 x (0.35, 1)), Laplacian
coupling with 2 hops; test grid 18x18. My least-squares numbers (10.6%, 3.6%, 1.0% for 1, 2, 4 delays) agree with the docs (11.5%, 2.5%, 1.2%).
Checks D and F use an exact degree-2 truth. Ambient checks (B, C, E, K, N): sparse 60-node graph, stiffness 40, damping 0.4, 20 Hz, 30 s, noise in
percent of the typical spread, regional noise from six smooth factors. Scripts: `exp_a_noise.py` (A), `exp_b_ambient.py` (B), `exp_c_coverage.py` (C),
`exp_d_multi.py` (D), `exp_e_tests.py` (E), `exp_f_graph.py`, `exp_f2_greedy.py`, `exp_f3_robust.py` (F), `exp_g_extrapolation.py`,
`exp_g2_extrapolation.py` (G), `exp_h_forecast.py` (H), `exp_i_nodes.py` (I), `exp_j_library.py` (J), `exp_k_spurious.py` (K),
`exp_l_traffic.py` (L), `exp_m_pems.py` (M), `exp_n_ml.py` (N).

## 6. Sources

* Algikar, Sharma, Netto, Mili 2024, moments of the DMD matrix under measurement noise, [2403.17318](https://arxiv.org/abs/2403.17318) [read full, partly]; power-system version [2403.17339](https://arxiv.org/abs/2403.17339) [read abstract]
* Angrist 2014, [The perils of peer effects](https://ideas.repec.org/a/eee/labeco/v30y2014icp98-108.html) [read abstract]
* Askham, Kutz 2017, optimized DMD, [1704.02343](https://arxiv.org/abs/1704.02343) [read abstract]
* Dawson, Hemati, Williams, Rowley 2016, [1507.02264](https://arxiv.org/abs/1507.02264) [read full, partly]; Hemati et al. 2017, [1502.03854](https://arxiv.org/abs/1502.03854) [read abstract]
* DelSole, Tippett 2026, equality of autoregressive parameters, [ASCMO 12, 73](https://ascmo.copernicus.org/articles/12/73/2026/) [read full, partly, through a summarizing reader]
* Doehler, Mevel 2013, [10.1016/j.ymssp.2013.01.012](https://doi.org/10.1016/j.ymssp.2013.01.012); Reynders, Pintelon, De Roeck 2008, [10.1016/j.ymssp.2007.10.009](https://doi.org/10.1016/j.ymssp.2007.10.009) [snippet only]
* Enikeeva, Klopp, Rousselot 2023, [2305.00311](https://arxiv.org/abs/2305.00311) [read abstract]; Han, Lee 2024, [10.1109/TNSE.2024.3398002](https://doi.org/10.1109/TNSE.2024.3398002) [snippet only]
* Ghasemi, Canizares 2008, [confidence intervals for electromechanical modes](https://www.math.uwaterloo.ca/~hwolkowi/henry/reports/Mprime/pdf/Claudio/Pub4.pdf) [read full, partly]
* Kapoor, Narayanan 2022, [2207.07048](https://arxiv.org/abs/2207.07048) [read abstract]; McGreivy, Hakim 2024, [2407.07218](https://arxiv.org/abs/2407.07218) [read full, partly]
* Kivits, Van den Hof 2021, [2106.01813](https://arxiv.org/abs/2106.01813); van Waarde, Tesi, Camlibel 2019, [1909.11054](https://arxiv.org/abs/1909.11054) [read abstract]
* Knight, Leeming, Nason, Nunes 2019, GNAR, [1912.04758](https://arxiv.org/abs/1912.04758) [read full, partly]
* Lewbel, Qu, Tang 2024, [Ignoring measurement errors in social networks](https://ideas.repec.org/a/oup/emjrnl/v27y2024i2p171-187..html) [read abstract]
* MacKinnon, Nielsen, Webb 2023, [2205.03285](https://arxiv.org/abs/2205.03285) [read full, partly]
* Nalatore, Rangarajan, Ding 2007, [0711.2855](https://arxiv.org/abs/0711.2855) [read full, partly]
* Pesaran, Yamagata 2008, [slope homogeneity](https://ideas.repec.org/a/eee/econom/v142y2008i1p50-93.html) [read abstract]; Pesaran, Smith 1995, [10.1016/0304-4076(94)01644-F](https://doi.org/10.1016/0304-4076(94)01644-F) [bibliographic record only]
* PyDMD [issue 616](https://github.com/PyDMD/PyDMD/issues/616), pyOMA2 [issue 19](https://github.com/dagghe/PyOMA2/issues/19), statsmodels [issue 3143](https://github.com/statsmodels/statsmodels/issues/3143) and [VARResults](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.html) [read]
* Sashidhar, Kutz 2021, BOP-DMD, [2107.10878](https://arxiv.org/abs/2107.10878) [read full, partly]
* Takeishi, Kawahara, Yairi 2017, subspace DMD, [1705.04908](https://arxiv.org/abs/1705.04908) [read abstract]
* Wadinger, Kvasnica, Kawahara 2024, [2407.05976](https://arxiv.org/abs/2407.05976); Khamesi et al. 2024, [2405.15576](https://arxiv.org/abs/2405.15576) [snippet only]
* Wanner, Mezic 2022, robust stochastic Koopman, [2011.00078](https://arxiv.org/abs/2011.00078) [read full, sections 5 to 7]
* Wormell 2026, sampling pseudospectrum, [2605.15234](https://arxiv.org/abs/2605.15234) [read full, partly]
* Yin, Safikhani, Michailidis 2021, network autoregression, [2110.09596](https://arxiv.org/abs/2110.09596) [read full, partly]
* Zambon, Alippi 2022, AZ-whiteness test, [2204.11135](https://arxiv.org/abs/2204.11135) [read full, partly]
* Zhang, Zhang, Liu, Li 2025, errors-in-variables identification, [2504.09057](https://arxiv.org/abs/2504.09057) [read full, partly]
* Zhou, Pierre, Trudnowski 2006, [bootstrap for mode estimation](https://www.pnnl.gov/publications/bootstrap-method-statistical-power-system-mode-estimation-and-probing-signal-selection) [read abstract]
