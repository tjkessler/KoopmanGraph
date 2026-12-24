# A. Koopman and DMD methodology 2024-2026: what does the library truly lack?

Searcher A, 2026-12-23. Library checked at 0.18.0.

**How to read the evidence.** Three kinds are kept apart.
- **[paper]**: numbers from papers. Read level after each link: [read full] = methods and results read in the HTML text, [read parts] = the
  passages used here, [read abstract], [snippet only].
- **[my pilot]**: small runs I made with the library's own classes or numpy. Scripts and outputs are in `scratchpad/work_A/`. They are
  simulations in which the dictionary (or the rate form) can represent the system, so they show what is possible, not what is typical.
- **[other pilot]**: outputs by another agent in `scratchpad/round1/exp_*.txt`. I read them, I did not rerun or audit them.

## Verdict in brief

| # | Candidate | Gain | Effort | Confidence |
|---|---|---|---|---|
| 1 | Re-lifted forecasts (decode and lift again every k steps), reported next to the linear forecast | very large on nonlinear networks, zero on linear ones | S | high |
| 2 | Least-squares fit of shared **rates** (generator), with uneven time steps | large; also removes most noise bias | M | high for linear networks |
| 3 | Instrumental variables as a noise option for the shared fit | large when noise is over about 3% of the signal | S | high |
| 4 | Standard errors and eigenvalue intervals, clustered by time | needed to report any decay rate | M | medium-high |
| 5 | Stable rate fit for any undirected graph (the authors' own port-Hamiltonian form) | fewer failures, some bias | M-L | medium |
| 6 | Which observable breaks closure (all principal angles, not only the largest) | diagnostic | S | medium |
| 7 | Missing neighbours in `GraphDMDBaseline` (a defect, not a feature) | small, exact fix | S | high |

Most other recent Koopman work (rigged DMD, RKHS spectra, finite-sample bounds, DPNets) does not pay off for a model with a handful of
shared coefficients. Reasons are in section 2.

---

## 1. Ranked candidates

### 1. Re-lifted forecasts: `relift_every=k`

**Need.** The same fitted matrix K defines two predictors. *Linear*: z(t+1) = K z(t), lift once. *Re-lifted*: read the state out, lift it again,
repeat. The library offers only the first and does not say so. `limitations.rst` presents "one linear operator cannot hold several
destinations" (W5) as final and Kuramoto oscillators as a hard case. Both statements hold for the linear predictor only.

**Method.** With read-out C and lift psi: x(t+1) = C K psi(x(t)). Coordinate reprojection every k steps; k = 1 is a nonlinear state map, k = infinity
is today's behaviour. No refit. The spectrum of K describes the linear predictor only, not the re-lifted one.

**Measured, [paper].**
- Boeger et al., Dec 2026, seven systems, same dictionary size, validation-based selection, code and data public. Test RMSE, linear -> re-lifted, for
  *fixed* dictionaries: double-well Duffing, Hermite 0.165 -> 0.0159; Van der Pol, Gaussian 0.268 -> 0.0192; Lorenz-63, Hermite
  5.34 -> 0.341; Roessler, Hermite 0.766 -> 0.0014; Kuramoto-Sivashinsky, Hermite 1.44 -> 0.907.
  Under the linear rule, learned dictionaries beat the best fixed ones by less than a factor of 2.
  **Negative results in the same paper:** Kuramoto-Sivashinsky with Gaussian features did not gain (1.20 -> 1.18); thin-plate splines on Thomas got worse
  (0.671 -> 2.03); outside the training region, up to 80% of re-lifted trajectories diverged. All data were noise-free.
  https://arxiv.org/abs/2612.06148 [read parts, incl. tables 1-2 and conclusion]
- van Goor et al. 2025: with re-lifting, the surrogate reproduces the equilibria, stability and attractors of a pitchfork bifurcation; without it, forecasts
  "converge to spurious equilibria or diverge". They also show that plain coordinate re-lifting can fail (Duffing with rare re-lifting collapses to a wrong
  equilibrium). https://arxiv.org/abs/2506.17817 [read parts]; first paper https://arxiv.org/abs/2307.16188 [read abstract]
- Fathi et al. (periodic re-encoding of Koopman autoencoders): re-encoding every k steps beats both never and always.
  https://arxiv.org/abs/2310.15386 [read parts]
- It is already the **default** in a peer library: `pykoop.KoopmanPipeline.predict_trajectory(relift_state=True)`.
  https://github.com/decargroup/pykoop (`pykoop/koopman_pipeline.py`, line 2429) [read source]

**Measured, [my pilot]** (`work_A/relift.py`, `clip.py`, `ridge_neural.py`). Train on 8 graphs of 15 nodes x 12 snapshots, test on 5 unseen 60-node graphs.
Relative squared error, median over 5 seeds (3 for neural).

| System | Model | Linear (today) | Re-lifted |
|---|---|---|---|
| Linear network, 20 steps | `GraphDMDBaseline`, linear | 0.00826 | 0.00826 (identical) |
| Coupled double wells, 80 steps | same, cubic dictionary | 1.46 | **0.054** (nodes in the wrong well: 17% -> 4%) |
| Same, noise 0.02 | same, cubic | 1.43 | **0.044** |
| Kuramoto (library benchmark), 20 steps | same, quadratic | 0.27 | **0.17**; 0.12 with a range limit |
| Kuramoto, 20 steps | neural, unconstrained | 1.26 | **0.12** (every 5 steps) |
| Kuramoto, 20 steps | neural, stable | 0.23 | 0.17 (every 5 steps) |
| Coupled double wells, 80 steps | neural, stable | 0.42 | **0.08** (every 5 steps) |
| Coupled double wells, 80 steps | neural, unconstrained | 1.8e4 | **0.09** (every 5 steps) |

*It also fails.* Quadratic features on the wells do not contain the cubic term: re-lifting made them worse (0.70 -> 1.3, some infinite). Cubic
features on noise-free Kuramoto diverged in every run, because cos^2 + sin^2 = 1 makes the fit arbitrary off the circle; ridge up to 1e-2 did not cure it.
Quadratic features with noise 0.02 also diverged in some runs. Limiting each re-lifted state to the range seen in training removed every
divergence to infinity, though cubic features on noise-free Kuramoto stayed worse than the linear rule (0.78 against 0.25). Choosing the rule by 11-step rollouts on the
*training* recordings was right in all seeds in 5 of 8 settings (Kuramoto scored at 20 steps); in the other 3 it mostly kept the linear rule although range-limited re-lifting was better in the median. Use held-out recordings instead.

**Library today.** `baselines/graph_dmd.py:377` and `baselines/edmd.py:385` advance the lifted state only; `GraphKoopmanModel.predict` rolls out in the latent
space. A search for relift / reproject / re-encode in `src` and `docs` finds nothing.

**Fit.**
`model.predict(graph, steps, relift_every=5)` for `GraphDMDBaseline`, `EDMDBaseline`, `GraphKoopmanModel`; `evaluate_forecast(..., relift_every=(None, 1, 5))`
prints both rows. Keep the linear rule as default, warn that spectrum and stability guarantees do not apply to the re-lifted one, and limit states to the
training range. The gap between the two rows is itself a closure test. **Effort S.**

**Reasons not to.** (a) It is no longer a linear Koopman model: modes, `"stable"` guarantees, MPC and the Kalman filter do not carry over. (b) It can diverge.
(c) The published neural results should be rerun, since both neural rows change. (d) Combined with pairwise observables (W2) it becomes network SINDy;
say so openly.

### 2. Shared rates by least squares, uneven time steps included

**Need.** Uneven timestamps are normal in sensor data. The discrete fit warns and then treats all steps as equal. The only
alternative is gradient training of a neural continuous model, or resampling. W3 (a step operator breaks at larger hubs) has the same cure.
PyDMD's authors list even spacing among the "relatively ideal" conditions that exact DMD needs (link under candidate 3).

**Method.** For dz/dt = L_self z + L_nbr (Lap z), integrate over each interval h_k:

    (z[k+1] - z[k]) / h_k  =  [z_bar, Lap z_bar] L ,    z_bar = (z[k] + z[k+1])/2 + h_k/12 * (dz[k] - dz[k+1]),   dz from the previous L

Start without the h/12 term, then repeat the solve about four times. Each pass is one small shared regression with the same unknowns as today.
Forecast with the matrix exponential (exists already). The symmetric form also cancels the leading noise bias: the noise in z[k+1]-z[k] is uncorrelated with that in z[k]+z[k+1].

**Measured, [my pilot]** (`work_A/rates.py`, `rates2.py`; linear second-order oscillator network, 8 graphs of 15 nodes x 30 snapshots, 10 seeds, spacing 0.05-0.35).
Error on an unseen 60-node graph / error with a 40-link hub added / median error of decay rates:

| Fit | noise 0 | noise 0.03 | noise 0.1 |
|---|---|---|---|
| step, spacing ignored (today, with a warning) | 0.044 / 0.060 / 25% | 0.052 / 0.067 / 31% | 0.15 / 0.17 / 91% |
| linear resampling, then step (better than cubic under noise) | 0.0014 / 0.012 / 1.0% | 0.0016 / 0.012 / 3.4% | 0.032 / 0.041 / 31% |
| **rates** | 1e-6 / 1.5e-6 / 0.0% | 8e-5 / 1e-4 / 0.7% | 0.0047 / 0.0048 / 3.1% |
| **rates + instruments (cand. 3)** | 7e-7 / 1e-6 / 0.0% | 6e-5 / 8e-5 / 0.5% | 6e-4 / 9e-4 / 1.3% |

With *even* spacing 0.2 the gain remains: 0.0028 (step) against 5.5e-5 (rates) at noise 0.03. The reason is that one hop of a rate equals many hops of a step.

**Measured, [paper].**
- Weak-DMD (Bennett et al. 2026) works on unevenly spaced snapshots. On a slab reactor benchmark (true leading eigenvalue 0.0376) its error was 0.013 / 0.111 / 0.022 for 1e4 / 1e5 / 1e6
  particles against 0.053 / 0.575 / 0.462 for bagged optimized DMD. But V-DMD was as good or better in the last two (0.028, 0.020), the error did not fall
  with more particles, the bases were tuned by hand, and one test was only "comparable" to optDMD. https://arxiv.org/abs/2604.14350 [read parts]
- Weak-form EDMD (Curtis and Bortz 2026): generator through test functions. Good forecasts at noise 0.1, but uniform sampling, two-dimensional systems, and **no comparison with
  any other method**. https://arxiv.org/abs/2607.25950 [read parts]
- Irregular sampling can *remove* aliasing; there, optimisation gave eigenvalues where gEDMD had spurious ones. https://arxiv.org/abs/2604.11715 [read parts]
- The same integral regression is used for lifted controlled models in https://arxiv.org/abs/2611.26559 [read abstract]; finite-sample theory for irregular
  sampling: https://arxiv.org/abs/2509.25000 [read abstract]
- Weak form with a graph Koopman model: https://arxiv.org/abs/2407.16779. Error against a neural ODE 0.013 vs 0.159 on the stiffest case, but that table is for the generic model, not the graph one. [read parts]

I recommend the interval form above, not test functions. It needs no choice of support, order and overlap, which is the open problem both weak-form papers name, and it works with short recordings.

**Library today.** `baselines/gedmd.py` needs supplied derivatives, a flat state and one graph. `operators/continuous_graph.py:48` is trained by gradient only.
`baselines/base.py:1069` only warns about uneven steps. The rate models of the authors' own size-transfer study live in `benchmarks/size_transfer/common.py:324`
(L-BFGS, even spacing) and are **not** importable from the library.

**Fit.** `GraphDMDBaseline(dynamics="rates")`, reading `timestamps` from the sequence, with `predict_at(graph, times)`; or a sibling `GraphRateBaseline`. Prefer the first. **Effort M.**

**Reasons not to.** Needs samples dense enough for the fastest mode (tested to spacing 0.4). With nonlinear lifts under random forcing the rate is that of the stochastic
(Ito) system. A linear rate has no hub limit but can still become unstable through small errors, as the authors' own paper reports, hence candidate 5.

### 3. Noise option: instrumental variables in the shared fit

**Need.** `spectral_diagnostics.rst` reports decay rates 11.5% too fast at noise 0.01 and 46% with half the swing, and that more data do not help. The remedy offered
is extra delays. PyDMD's 2024 paper says it plainly: "Avoid exact DMD for most applications" and recommends BOP-DMD for real data. `GraphDMDBaseline`, the recommended first model, *is* exact DMD with shared coefficients.

**Method.** Noise is independent between snapshots, so earlier states are valid instruments. With design D(t) = [z, A z] and W(t) = D(t-1): K = (W'D)^-1 W'Z(t+1), or two-stage least squares with
several lags. No noise level is needed. For the rate form use the states before *and* after the interval.

**Measured.**
- [other pilot] `round1/exp_a.txt`, `exp_b.txt`, swing-equation grids, error of decay rates:

  | Setting | least squares | delays=2 | delays=4 | instruments (1 lag) |
  |---|---|---|---|---|
  | docs setting | 10.6% | 3.6% | 1.0% | 0.8% |
  | linear, noise 0.03 | 95% | 29% | 7.2% | -0.3% |
  | linear, noise 0.10 | 980% | 312% | 78% | -2.3% (spread 15%) |
  | random load forcing, noise 10% of spread | 129% | 34% | 11% | 2.9% |

  At noise 3% and below under random forcing, spread dominates and all corrected methods agree. A shared optDMD (nonlinear least squares) was the most precise for noise-free dynamics (0.5% RMSE at noise 0.03) at about 20 times the time.
- [paper] Dawson et al. 2016: the bias grows with the noise variance and does not shrink with more snapshots; known-noise, forward-backward and total-least-squares corrections remove it. https://arxiv.org/abs/1507.02264 [read parts]
- [paper] Delay-coordinate DMD is itself biased when the dynamics are random. https://arxiv.org/abs/2011.00078 [read abstract]
- [paper] Instrumental variables are the established fix for sensor noise in *dynamic networks*: Dankers et al., Automatica 62 (2015), doi:10.1016/j.automatica.2015.09.021 [snippet only; both pages refused access]. Subspace identification, which uses the past as instruments, was brought to
  EDMD in https://arxiv.org/abs/2609.11292 (one benchmark family, no error table against EDMD in the parts I read) [read parts].
- [paper] Neural models have the same bias. On Van der Pol, forward-backward training had error 0.097 at 20 dB against 0.476 for an earlier noise-aware method and 0.127 for long-rollout training; at 40 dB rollout training was slightly better (0.054 against 0.058). https://arxiv.org/abs/2601.01971 [read parts]
- PyDMD practical advice: https://arxiv.org/abs/2402.07463 [read parts]

I found no paper that applies plain instrumental variables to DMD or EDMD by name. The method is standard econometrics and system identification, so cite those fields and claim no novelty.

**Library today.** None in the graph fit: `identification/graph_operator.py:262` is ridge least squares only. TLS and forward-backward exist for flat states only; `optdmd.py:4` states that bagging is not implemented.

**Fit.** `GraphDMDBaseline(noise="instruments")`. **Effort S.**

**Reasons not to.** Larger variance at low noise, and weak instruments when a mode dies out within a step or two. With nonlinear dictionaries noise also biases the products, which instruments do not fully repair. Do not add TLS, bagging *and* instruments: pick one.

### 4. Standard errors and eigenvalue intervals

**Need.** The library tells users to report decay rates and distance to instability, but gives no error bar for the least-squares fit. PyDMD users hit the same gap: issue #616 reports that BOP-DMD's
bagging spread books all uncertainty of complex eigenvalues as growth or decay and degrades forecasts. https://github.com/PyDMD/PyDMD/issues/616 [read full]

**Method.** The shared fit has few unknowns, so the sandwich covariance is cheap. Sum the scores **over all nodes at one time** before squaring, because neighbours share shocks. Carry it to eigenvalues of K_self + mu K_nbr with the left and right eigenvectors.
For single eigenvalues, Wormell's sampling pseudospectrum gives a chi-square test for "could lambda be a true eigenvalue?" and 95% regions for least-squares matrices, also for one dependent time series. https://arxiv.org/abs/2605.15234 [read parts]

**Measured.** [other pilot] `round1/exp_c.txt`, 200 seeds, nominal 95%: with regional shocks, naive intervals covered 49% and intervals clustered by time 97%; bagging 88%. With measurement noise 5% and plain least squares, **no** interval worked (42%),
because the estimate is biased. So candidate 3 comes first.

**Library today.** Standard errors exist only in `density/model.py`. `BayesianKoopmanUQ` treats a trained neural operator.

**Fit.** `model.standard_errors()`, `model.spectrum(..., intervals=0.95)`. **Effort M.** **Reasons not to.** Short recordings give few time clusters; intervals cover sampling error, not a wrong dictionary.

### 5. Stable rate fit that holds on every undirected graph

**Need and evidence.** From the abstract of the authors' own study (`papers/size_transfer/main.tex`): with 1% noise on real software networks, 1 of 200 forecasts failed for the port-Hamiltonian form, 45 of 200 for unconstrained rates (all swing equation), 200 of 200 for one-hop steps.
Users of the paper cannot call that model from the library.

**Counter-evidence.** Ehrhardt and Zinihi 2026: passive fits never created energy, but were *less accurate* than EDMD (0.32-0.37 against 0.22 in one benchmark) when the physical energy was imposed.
https://arxiv.org/abs/2611.27730 [read parts]. Simply clipping unstable eigenvalues after the fit matches constrained solvers and is orders of magnitude faster (https://arxiv.org/abs/2412.01168 [read parts]), but it acts on one assembled matrix.
Per graph mode it destroys the shared form, so it does not transfer.

**Library today.** `koopman_parameterization="stable"` covers neural operators only; least squares requires `"dense"` (`graph_operator.py:93`).

**Fit.** `GraphDMDBaseline(dynamics="rates", stable=True)`, started from candidate 2. **Effort M-L.** Do it after 2, together with a warning when a new graph's degree exceeds the critical degree of a step model (W3). **Reasons not to:** excludes systems that truly grow; adds bias.

### 6. Which observable breaks closure?

`subspace_invariance_report` returns one number, the sine of the *largest* principal angle (`identification/invariance.py:54`). It says the dictionary leaks, not where. The same SVD yields all angles and the leaking combinations.
- Conradie et al. 2026 (ResDMD group): truncating by principal angle reached near-full short-horizon accuracy on Lorenz-63 with roughly half as many modes, where SVD truncation needed almost all; on Duffing the long-time error was the same for both.
  https://arxiv.org/abs/2603.15091, code public [read parts]
- Shah and Cortes 2026: pruning from 928 terms in about 9 s (hybrid, rank-one updates) against 204 s for naive one-by-one pruning. https://arxiv.org/abs/2605.13135 [read parts]
- Neither tests noisy data in the parts I read. Noise raises every angle.

**Fit.** `report.angles`, `report.worst_observables(names)`. **Effort S.** Diagnostic only; do not add another automatic dictionary search.

### 7. Defect: missing neighbours leak into the least-squares fit

W1 says `GraphDMDBaseline` takes no missing data. **That is wrong**: it accepts masks (`graph_dmd.py:243`, `:290`). But only rows of the *missing node itself* are dropped (`graph_operator.py:249-256`).
A missing neighbour still enters `A z` with whatever filler the user chose, although `faq.rst` says that missing readings are skipped.

[my pilot] (`work_A/masks.py`, exact linear network): with 20% missing, K_nbr is off by 4.3% (filler 0) or 9.6% (last value) and the forecast error rises from 4e-15 to 0.004. Leaving out rows with a missing neighbour restores 4e-15.
**Fix:** drop those rows when enough remain, else warn. **Effort S.** At high degree this drops most rows, so report how many are left.

---

## 2. Considered and rejected

- **BOP-DMD bagging for the shared fit**: resampling reduces variance, not the bias of least squares; in [other pilot] bagged least squares under-covered (88%, and 29% under measurement noise), and PyDMD #616 criticises the BOP-DMD intervals. Candidates 3 and 4 do both jobs directly.
- **Test-function weak form**: many tuning choices, no convincing comparison yet; candidate 2 keeps its benefit.
- **Rigged DMD** (https://arxiv.org/abs/2405.00782 [read abstract]): generalized eigenfunctions for continuous spectra of measure-preserving systems. Damped networks do not have them.
- **SpecRKHS, residuals for transfer operators, adversarial limits** (2506.15782, 2507.16915, 2407.06312 [read abstracts]): strong theory for infinite-dimensional spectra. A shared operator of size 2-10 has a small known projection; ResDMD already covers the practical test.
- **ResDMD with fewer snapshots than observables** (2403.05891 [read abstract]): node pooling already gives many more samples than unknowns.
- **Residual-guided dictionary learning** (https://arxiv.org/abs/2606.29083 [read parts]): sensible, but learned lifts gain little under linear forecasting (2612.06148), and it adds one more loss.
- **Filtered EDMD** (2608.02661 [read abstract]): new, noise-free theory. Watch.
- **Finite-sample error bounds** (2609.31817, 2602.19943, 2512.20247 [first two: abstract; third: title only]): rates and constants that no user can evaluate. Candidate 4 gives usable numbers.
- **DPNets and self-supervised evolution operators** (2307.09912, 2505.18671 [read abstracts]): for slow processes in stochastic, mostly molecular data. The authors call their own evaluation mainly qualitative [snippet only]. kooplearn does this well (2512.21409); VAMP is already here.
- **Kernel scalability, reduced-rank regression**: solves a problem that sharing over nodes removes. Leave to kooplearn.
- **Equivariant EDMD** (2411.00905 [read abstract]): sharing over nodes already is the symmetry; orbit ties exist.
- **Multi-step least squares** (2601.11901 [read abstract]): one matrix per horizon, no spectrum, and more hops per horizon.
- **More parametric variants**: K(mu) exists, few users.
- **Deep Koopman in general**: a benchmark of seven methods on five systems found that linear latent evolution can stabilise short forecasts but does not consistently improve assimilation. https://arxiv.org/abs/2611.03916 [read abstract]. Supports "least squares first".

## 3. What I could not find or verify

- No independent benchmark of noise-corrected DMD variants on network data. All network numbers here come from pilots in this session.
- No study of re-lifting on networks or under noise; 2612.06148 names noise as untested. My pilot covers two simulated systems.
- Re-lifting on **real** data (traffic, power) is untested. Traffic is nearly linear with delays, so I expect little gain.
- Dankers et al. 2015 could not be opened. arXiv searches for "instrumental variable" with Koopman or DMD returned nothing; the arXiv API was rate-limited, so coverage of some queries is partial.
- I did not compare candidate 2 with the library's neural continuous model.
- User demand is indirect: issue lists of PyDMD, pykoopman, pykoop and kooplearn show questions about noise, several recordings, control inputs and uncertainty. I found no request for uneven time steps on a graph.

## 4. Questions for a second round

1. Does re-lifting (with range limit and the choice made on held-out rollouts) still help on PEMS, METR-LA and IEEE 118, and does it change the ranking of neural against least-squares models in the published benchmark tables?
2. Does the rate fit with instruments hold for nonlinear dictionaries, unmeasured inputs and real uneven timestamps, and how does it compare with the L-BFGS rate models of the size-transfer study?
3. Do re-lifting and pairwise observables (W2) together make a separate "network SINDy" path that is simpler than the mixture, switched and parametric operators, so that those could be retired?
