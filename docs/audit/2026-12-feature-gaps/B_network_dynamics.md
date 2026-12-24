# B. Learning dynamics on networks from data, 2023-2026

Searched 2026-12-23. Paths are relative to the worktree unless absolute.

**Read levels.** [read in part] = I downloaded the full text and read the abstract, method and main results.
[read abstract] and [snippet only] as in the brief. No cited work was read in full, so nothing is marked [read full].

**Pilots.** Numbers marked **PILOT** are my own small experiments, not published results. All are simulated, with 3-5 seeds unless stated.
Scripts: `B_work/tools/` (`edge.py`, `swing.py`, `swing2.py`, `hidden.py`, `hetero.py`, `report.py`, `dt.py`, `mask.py`).

## Verdict on the three weak spots

| | Verdict | Main reason |
|---|---|---|
| W2 no pairwise terms | **Confirmed, largest gap** | The standard model in this field is `dx_i/dt = F(x_i) + sum_j A_ij G(x_i, x_j)`. The library cannot fit a non-linear `G`. On its own Kuramoto benchmark a 3-6 coefficient least-squares fit replaces an error of 0.26 by less than 0.001 (PILOT) |
| W3 steps fail on larger hubs | **Confirmed** | Same fix as W2 if the model is fitted as rates. Sparsity is also needed: without it, pairwise terms gave no gain at hubs (PILOT) |
| W6 one rule for all nodes | **Confirmed for physical systems, weak for scaled traffic data** | Hidden node parameters bias the shared coupling from 1.0 to 0.42 (PILOT). But on the library's own PEMS07 benchmark, one autoregression per sensor gains only 0.7% (29.6 against 29.8) |

---

## 1. Ranked candidates

### 1. Rate model with node terms and pairwise terms, fitted by sparse least squares (W2 + W3)

**Need.**
- The model class is shared by nearly all work found here: Gao & Yan 2022 [1], LaGNA 2024 [2], LLC 2025 [3], SIGN 2026 [4], ASIND 2026 [5], interaction kernels on networks [6], neural ODE studies [7].
- Users of neighbouring tools ask for it. PySINDy issue 507 [8]: a user with 20-25 CO2 stations asks how to use an adjacency matrix, gets a library of 676 terms and one unreadable equation per station; the maintainer offers no shared-coefficient option. PyKoopman issue 57 [9]: a user wants the coupling terms from a Koopman fit; the answer ends by pointing to PySINDy.
- The library's own paper states the gap: "a nonlinear model of the coupling is needed if hubs are of interest" (`papers/size_transfer/discussion.tex`).

**Method.** With user-chosen node terms `f_k` and edge terms `g_m`,

    x_i(t2) - x_i(t0) = sum_k a_k ∫ f_k(x_i) dt + sum_m b_m ∫ sum_j A_ij g_m(x_i, x_j) dt + error

- Integrals by Simpson's rule over three snapshots, so no derivative of noisy data is taken. All nodes and times are rows; coefficients are shared; the size of the regression does not depend on the number of nodes.
- Sequential thresholding on scaled coefficients. Optional refinement by one-step shooting.
- Forecast by an ODE solver on any graph.
- **Link to the library's identity:** the Jacobian at a state is again a linear graph operator, with edge weights `dG/dx_j`. So `linearize(state, graph)` can return modes, spectrum and stability through existing tools. For a system near a fixed point these are the local modes.

**Measured evidence, literature.**
- SIGN [4]: coefficient error (sMAPE) at most 1%, against about 10% for the two-phase method and LaGNA; networks up to 1e5 nodes in a few hundred seconds. On 1,000 FitzHugh-Nagumo nodes it beat five graph neural forecasters (RMSE 0.0175 at 50 dB). Preprint; the equation class was known. (Neuronal test system, cited for the method only.)
- SINDyG [10]: using the graph in the sparse regression raised test R2 from 0.59 to 0.97 on 100 random graphs with 5 oscillators; coefficient error 0.032 to 0.011. Small systems only.
- Gao & Yan [1]: tolerates 25% spurious and 30% missing links; fails when nodes synchronize, because a node and its neighbours then look alike.
- **Critique:** LLC [3] reports that "the choice of function terms highly dominates" the two-phase method's results, and is accurate where a library lacks the terms. LaGNA [2] names pre-built libraries as a limitation too.

**Measured evidence, PILOT.**

Kuramoto, the library's own benchmark setup (`benchmarks/network_transfer/run.py`: 8 graphs of 15 nodes, tested on 5 unseen graphs of 60, 20 steps). Published values from `docs/source/benchmarks.rst`:

| Model | Relative squared error | Fit time |
|---|---|---|
| Least squares, measurements only (published) | 0.43 | |
| Least squares, quadratic (published) | 0.28 | |
| Neural, coupled, stable (published) | 0.26 | |
| Rates, no coupling | 0.35 | under 1 ms |
| Rates, sin and cos of the difference, two harmonics | 1.7e-10; 1.5e-4 with phase noise 0.05 rad | 1.5 ms |
| Rates, wrong library: cubic in the difference, no sine | 2.3e-3; 2.9e-3 with noise | 0.7 ms |

The 1e-10 is flattering: the forecast uses the same integrator as the simulator, and phases were unwrapped. The row to trust is the wrong library with noise.
Sampling up to dt = 2.0 kept the error at 1e-4 without noise and 5e-4 with noise.

Swing equation, 64-node training graphs (largest hub 33) to 4096 nodes (largest hub 220), 2% noise, 3 seeds:

| Model | Error, all nodes | Error, largest hub |
|---|---|---|
| Step, `GraphDMDBaseline` | 5e20 to 8e22 | - |
| Linear rates, dense | 0.021-0.032 | - |
| Linear rates, sparse | 0.006-0.023 | 0.050-0.075 |
| Pairwise rates, dense | 0.019-0.026 | - |
| **Pairwise rates, sparse** | **0.0007-0.0009** | **0.008-0.012** |
| Pairwise rates, threshold too high (damping removed) | 0.040-0.048 | 0.052-0.116 |

Pairwise terms help only together with sparsity: small false coefficients are multiplied by the degree.

**Today.**
- `src/koopman_graph/baselines/graph_dmd.py:158-191`: dictionaries, also callables, see one node's state only, never the graph.
- `docs/source/limitations.rst:80`: admits linear coupling.
- `src/koopman_graph/analysis/sindy.py:181-231`: the `"graph"` library uses monomials of `z` and, separately, of `L_sym z`. No products of a node with its neighbours, no function of a difference, and it needs a trained model.
- `src/koopman_graph/baselines/gedmd.py:223`: generator fit on a flat state. `docs/source/identification.rst:153`: closed-form fits exclude continuous time.
- Precedent for the interface: `src/koopman_graph/density/terms.py` already lets users write terms and returns coefficients with standard errors (`density/model.py:105`).

**Fit.**

    model = GraphRateModel(node=["1", "w"], edge=[lambda xi, xj: torch.sin(xj - xi)], threshold=0.02).fit(recordings)
    model.predict(new_graph, steps=20); model.linearize(state, graph).spectrum()

**Effort:** M. Regression, thresholding, sequences and spectra exist; new are edge terms, the integral form, the ODE forecast and `linearize`.

**Risks and reasons not to do it.**
- It is not a Koopman model. The scope statement "linear models" must be widened, or the class must be presented as the reference to beat, like the baselines.
- Overlap with PySINDy. The difference is one law for all nodes, any graph, and transfer.
- Users must guess terms. Offer a neutral default (harmonics for angles, powers of the difference otherwise) and choose by rollout error on held-out recordings.
- The threshold matters (table above). It must be chosen by held-out rollouts, not by a default.
- Needs the whole state: hidden variables (velocities) break the rate form. No remedy tested.
- To stay narrow, replace `library="graph"` in `sindy.py` instead of adding a second path.

### 2. Node effects with a shared coupling, and calibration on new nodes (W6)

**Need.**
- Gao & Yan [1] write that inferring a separate form for each node is "difficult, if not impossible" and fit one effective equation; accuracy falls as natural frequencies spread. SIGN [4] reports coefficient error growing about linearly with that spread.
- Statistics treats this as standard: GNAR has node-specific own-lag coefficients [11]; grouped versions [12]; partial pooling [13].
- Forecasting: Cini et al. [14] call it "local effects".

**Method.** Keep `K_nbr` shared. Give each node its own intercept, and optionally its own `K_self`. Intercepts are removed by subtracting each node's time mean from both sides of the regression, so the cost is unchanged. Own-lag coefficients are shrunk toward the common value by an empirical Bayes weight. For a new network, keep the coupling and estimate the node effects from a short recording.

**Measured evidence.**
- Cini et al. [14], synthetic data with local effects (GPVAR-L; best possible MAE 0.319): shared graph model 0.406, with node embeddings 0.320. Real data: METR-LA 3.34 to 3.08, PEMS-BAY 1.72 to 1.58, electricity 439 to 412. A shared model with 24 lags and more capacity nearly catches up on the synthetic data (0.325).
- PILOT, Kuramoto with unknown natural frequencies (spread 1.0): the shared law estimates the coupling as 0.42 instead of 1.0 and has error 1.3 on unseen networks (useless). With node intercepts: coupling 1.0, error 0.021 after calibrating on 6 noisy snapshots, 0.0015 after 21, but 0.17 after 3. At spread 0.3: 0.18 against 0.009 (6 snapshots).
- PILOT, linear network autoregression, 60 nodes, own-lag coefficients spread over ±0.4: excess one-step error over the true model at 300 snapshots 10.4% (`GraphDMDBaseline`), 8.9% (4 delays), 0.3% (partial pooling), 35% (plain DMD). With no spread, partial pooling costs 0.0-0.2%, and unpooled node coefficients up to 7.8% at 15 snapshots.
- **Against:** the library's PEMS07 benchmark gains 0.7% (`docs/source/benchmarks.rst`, per-node scaling already used). In the US election study [15] the fully shared model had the lowest prediction error. Bayesian GNAR with pooled node lags improves a wind-speed forecast only from 0.490 to 0.477 [13].

**Today.** `docs/source/limitations.rst:46` says to add properties as features or expect an average. `StandardScaler(per="node")` removes node means only. `koopman="hetero_graph"` needs known types.

**Fit.** `GraphDMDBaseline(node_effects="none" | "intercept" | "pooled")`, `model.calibrate(new_recording)`; the same argument in candidate 1.

**Effort:** S for intercepts, M with pooling and calibration.

**Risks.** Prediction on a new network needs a recording of it, which weakens "forecast an unseen network"; it must fail loudly without calibration. Fixed effects are biased for short recordings with lagged targets (known in econometrics; I did not look up a source). The spectrum no longer splits by graph eigenvalue when `K_self` differs by node.

### 3. Fit report: standard errors, order choice, "does the graph help", and residual checks

**Need.**
- This is what network autoregression offers and the library does not: asymptotic inference and order selection by information criteria or partial network autocorrelation [11, 16]. The R package GNAR has about 745 CRAN downloads a month and PNAR 671 (cranlogs, 2026-11-23 to 12-22). I found no Python counterpart; the PyPI package `gnar` is unrelated.
- The library's docs tell users to refit with `filter_degree=0` and compare by eye.

**Method.**
- Standard errors from the least-squares fit, clustered by time so that noise shared by neighbours is allowed for.
- BIC over delays and hops.
- AZ-whiteness test [17, 18]: sum of signs of residual products over the edges of the graph and over time, divided by the square root of their number; standard normal if nothing is left to explain. Needs no noise distribution, costs one pass over the edges, and separates "space" from "time".

**Measured evidence.**
- GNAR order selection by BIC gave wind forecasts of 0.490 against 0.541 for a Bayesian VAR [13]. Coverage 93% for the network model against 87% for the VAR.
- PILOT, 50 nodes, 100 snapshots: 95% intervals cover 93-96% with independent noise. With noise shared by neighbours, classical intervals for the coupling cover 90%, clustered ones 93%.
- PILOT, BIC: finds the true two lags always, but the weak second hop only in 6% / 40% / 99.5% of cases at 30 / 100 / 400 snapshots.
- PILOT, whiteness: a missing lag is found in 59% / 100% / 100%; a missing weak second hop in only 6% / 14% / 32%. False alarms at the right order 0.5-6.5%.

**Today.** No standard errors, information criteria or whiteness test in `src/koopman_graph` outside `density` (searched). `analysis/causal.py:32` has Granger scores without a significance level.

**Fit.** `print(model.report())`: coefficients ± standard error, table of BIC over lags and hops, test of `K_nbr = 0`, residual correlation over time and along edges.

**Effort:** S-M.

**Risks.** Correlated noise makes the spatial test reject always (100% in the pilot), so it cannot tell missing coupling from a common driver; say so in the output. Standard errors assume a correct model and do not remove the bias from measurement noise (`docs/source/spectral_diagnostics.rst`). Nonlinear dictionaries need care.

### 4. Transfer check before a forecast on a new graph (W3)

**Need.** Laber et al. [7]: neural ODEs trained on 64 nodes and tested on up to 8192 generalize when degrees are similar, but error grows with size for heterogeneous degrees in several systems. Their suspected cause is states of hubs outside the training range. The library's paper documents a second cause, unstable steps, and a check for it.

**Method.** At `predict` on a new graph, two tests: (a) step models: the largest graph eigenvalue against the critical one from the fitted matrices; (b) any model: share of nodes whose degree, neighbour sum or state leaves the range seen in training. Warn, and name the nodes.

**Measured evidence.** The library's own study: the eigenvalue check predicted 3933 of 3940 failures with 98 false alarms among 5360 good forecasts (`papers/size_transfer/discussion.tex`). For (b) I found the hypothesis in [7] but no measured detector.

**Today.** The check lives only in `benchmarks/size_transfer/critical.py`; a search of `src/koopman_graph` finds nothing. `GraphDMDBaseline.predict` (`graph_dmd.py:327`) gives no warning, also at an error of 1e22 (PILOT above).

**Fit.** `model.check_transfer(graph) -> TransferReport`, called by `predict` with a warning.

**Effort:** S. **Risks:** (a) covers linear steps with Laplacian coupling only; normalized coupling has no such limit. (b) needs thresholds that nobody has validated.

### 5. A measured dataset with many networks: 28 electronic oscillators on 20 graphs

**Need.** The library's claim is transfer between graphs, yet its own paper says "All dynamics in the present work are simulated" and asks for validation with measured data. The measured sets it ships (PEMS, METR-LA) have one graph each.

**Evidence.** Vera-Ávila et al. [19]: 28 Rössler circuits, 20 wirings, 101 coupling strengths, 3 repetitions, 30,000 samples at 30 kHz, wiring known exactly. CC-BY-4.0, 7,191 downloads (3,149 unique) on Zenodo. It tests four things at once on real hardware: unseen networks, unequal components (tolerances), one observed variable of three, and coupling strength as a parameter.

**Today.** `src/koopman_graph/datasets/` has no measured set with several graphs.

**Fit.** `datasets.OscillatorCircuits.load(networks=[1, 2, ...], coupling=0.1)`; ship a reduced copy (a few strengths, downsampled).

**Effort:** S-M. **Risks:** 1 GB per network, 20.6 GB in total. All 20 wirings share one degree sequence, so it says nothing about hubs. I read the data paper and the Zenodo record but did **not** download the data, so whether a linear or a pairwise model works on it is unknown.

### 6. Do less on higher-order interactions

**Evidence.**
- Higher-order effects often cannot be told from pairwise ones in time series. For linear consensus dynamics they are indistinguishable (prior result quoted in [20]). A 2026 review [21] separates mechanism, behaviour and representation, and notes that a hypergraph can be convenient without higher-order dynamics. "Is higher-order physics different?" [22] argues that the number of partners does not define a class of behaviour.
- **Against this item:** with weak synchrony, a known coupling form and long recordings, adaptive LASSO identified the interaction type in 20 of 20 populations [23].

**Today.** `docs/source/capabilities.rst:85` offers `"hypergraph"` in the main table of operators; hodge, cochain, sheaf, cell and simplicial tools are listed later, and `limitations.rst` calls most of them little used.

**Proposal.** Add nothing. Move hypergraph out of the first table and add one sentence: fit the pairwise model first, keep the hypergraph only if held-out error falls. **Effort:** S. **Risk:** small; I have no usage data for these modules.

---

## 2. Considered and rejected

- **Learning the graph jointly with the law** (ASIND, alternating least squares): the graph is weakly identifiable. ASIND predicts well but overlaps the true graph by 2-19% (Jaccard), and works up to about 100 nodes [5]. Alternating least squares needs about (N² + p) / (N L d) recordings [6]. `estimate_coupling_from_snapshots` covers the simple case.
- **Neural symbolic regression** (LLC [3]): needs a pretrained network, outside the library's identity; candidate 1 can use any terms it finds.
- **More neural graph forecasters or graph neural ODEs:** the library's benchmarks and [24, 25] show simple or linear models matching them on traffic.
- **Dimension reduction of network dynamics** (low-rank hypothesis [26], modular reduction [27]): needs known equations; no data-driven version with measured forecast gains found. `hierarchical` exists.
- **Partial observation, complete-neighbourhood option:** weak case on stochastic linear networks. PILOT with 20% / 40% of readings missing: the documented forward fill lowers the averaged coupling by 9% / 19%, zero filling leaves it nearly unbiased, and complete neighbourhoods keep only 23% / 4% of the rows. It matters for deterministic systems cut from a larger one (size-transfer paper). At most a small option.
- **Grouped or community NAR** [12, 15]: strong theory, but forecast gains on real data were small or absent; partial pooling (candidate 2) needs no number of groups.
- **Bayesian GNAR by Gibbs sampling** [13]: 0.477 against 0.490. Too little for a sampler.
- **Tuned distance weights** (GNARID [28]): users can pass edge weights and compare.
- **Network counts, GARCH, edge-valued series:** other audiences.
- **Modular Koopman generators** [29]: supports additive coupling and reuse of parts after topology changes, with error bounds; candidate 1 gives this for identical nodes.

## 3. Not found or not verified

- No published method combines a Koopman lift with pairwise edge terms and transfer to unseen graphs. My searches were not exhaustive: the arXiv API returned "too many requests" for most queries, so coverage relies on web search.
- No measured test, in any paper, of shared pairwise rate models on real non-biological networks with strong hubs. SIGN's sea-temperature example (3.6% error over two test years) has no seasonal or persistence baseline in the parts I read.
- ND2 (Nature Computational Science 2025) could not be opened; I use nothing from it.
- GNARID was read as an abstract only (PDF not readable here).
- Demand is thin evidence: two GitHub issues and R download counts. No survey of network modellers found.
- The pilots know the right variables and mostly the right terms. Neither hidden velocities nor real data were tried.

## 4. Questions for a second round

1. Does the pairwise rate model survive real data? Test on the 28-circuit set with one observed variable: train on some wirings, forecast others, against `GraphDMDBaseline` with delays. Needs permission to download about 1 GB per network.
2. Is there a simple condition, like the dissipative form for linear rates, that keeps a pairwise model stable on every graph (for example `dG/dx_j >= 0` and dissipative node terms)? What do contraction or passivity results offer for a least-squares fit?
3. How should the threshold and the terms be chosen automatically: held-out rollouts, BIC, or stability selection? This decides whether candidate 1 is usable by non-experts.

## References

1. Gao, Yan 2022, Nat. Comput. Sci., https://arxiv.org/abs/2202.04297 [read in part]
2. Gao, Barzel, Yan 2024, Nat. Commun. (LaGNA), https://doi.org/10.1038/s41467-024-50378-x [read in part, excerpts of the full text]
3. Hu, Cui, Yang 2025, Nat. Commun. (LLC), https://arxiv.org/abs/2411.06833 [read in part]
4. Shao et al. 2026 (SIGN), https://arxiv.org/abs/2604.00599 [read in part]
5. Kang et al. 2026 (ASIND), https://arxiv.org/abs/2605.21220 [read in part]
6. Lang, Wang, Lu, Maggioni, Interacting particle systems on networks, https://arxiv.org/abs/2402.08412 [read in part]
7. Laber, Eliassi-Rad, Klein 2026, https://arxiv.org/abs/2602.08980 [read in part]
8. PySINDy issue 507 (2024), https://github.com/dynamicslab/pysindy/issues/507 [read; the longest comment was cut off]
9. PyKoopman issue 57 (2025), https://github.com/dynamicslab/pykoopman/issues/57 [read; last comment cut off]
10. Basiri, Khanmohammadi (SINDyG), https://arxiv.org/abs/2409.04463 [read in part]
11. Knight et al., GNAR package, https://arxiv.org/abs/1912.04758 [read abstract]; node-specific form as described in [13]
12. Zhu, Xu, Fan, grouped network VAR, https://arxiv.org/abs/2209.12229 [read in part]
13. Bayesian GNAR 2026, https://arxiv.org/abs/2609.07257 [read in part]
14. Cini, Marisca, Zambon, Alippi, NeurIPS 2023, https://arxiv.org/abs/2302.04071 [read in part]
15. Nason et al. 2024, community GNAR, https://arxiv.org/abs/2401.09381 [read in part]
16. New tools for network time series (NACF, PNACF, Corbit plots), https://arxiv.org/abs/2312.00530 [read in part]
17. Zambon, Alippi 2022, AZ-whiteness test, https://arxiv.org/abs/2204.11135 [snippet only; formula taken from 18]
18. AZ-analysis, v3 2026, https://arxiv.org/abs/2302.01701 [read in part]
19. Vera-Ávila et al. 2020, Data in Brief, https://doi.org/10.5281/zenodo.3521009 [read in part; record metadata read]
20. Hypergraph reconstruction from dynamics, https://arxiv.org/abs/2402.00078 [read in part]
21. Higher-order interactions review 2026, https://arxiv.org/abs/2609.20142 [read in part]
22. Is higher-order physics different? 2026, https://arxiv.org/abs/2609.20759 [read abstract]
23. Pairwise vs higher-order in coupled oscillators 2025, https://arxiv.org/abs/2503.13244 [read in part, through a page summary]
24. Do we really need GNNs for traffic forecasting? (SimST), https://arxiv.org/abs/2301.12603 [read abstract]
25. STLinear, https://arxiv.org/abs/2308.10276 [read abstract]
26. Thibeault, Allard, Desrosiers, https://arxiv.org/abs/2208.04848 [read abstract]
27. Vegué et al., https://arxiv.org/abs/2206.11230 [read abstract]
28. GNARID 2026, https://arxiv.org/abs/2610.19921 [read abstract]
29. Guo et al., modularized Koopman generator, https://arxiv.org/abs/2408.12277 [read in part]
