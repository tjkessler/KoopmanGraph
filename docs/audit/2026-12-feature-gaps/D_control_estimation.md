# D. Control, state estimation, sensing

Repository read at version 0.18.0 and not changed. Paths are relative to
`.`.

**Read levels.** [read in part] = I opened the full text and read the method and result passages I cite, not every page.
[read abstract] = abstract page only. One remark (Sun and Motter, candidate 4) rests on a search result and is marked there.

**My own checks.** Five small scripts in `D_work/proto/`. They are quick tests
(3 to 8 seeds, one plant each), not benchmarks. I name their limits where I use them.

## Short answers

**Does control belong in the core?** Controller synthesis: no. Models with inputs: yes.

- *Fitting and forecasting with inputs* belongs in the core. The recommended first model cannot do it.
- *Designing controllers* (MPC, tube MPC, RL environment; 2,986 lines of source with `qp.py`) does not. Mature tools do it better, and
  the library's version ignores the network. A thin export (A, B, C, offset, time step) serves these users better.
- *State estimation* belongs in the core more than control does. Missing sensors are common in network data, the graph
  is what makes reconstruction possible, and I measured a gain on real data.

**W4: confirmed, and worse than stated.** `KoopmanMPC` rejects every operator that couples nodes
(`src/koopman_graph/mpc/controller.py:86-91`), so the network model cannot be controlled at all. It reduces the state to the mean
over nodes (line 113). `GraphKoopmanEnv` also has one action vector for the whole graph (`src/koopman_graph/env.py:426-430`). One part
of the library is fine: `GraphKoopmanModel(koopman="graph", control_dim=...)` trains and forecasts with per-node inputs. The docs admit
the MPC limits (`docs/source/limitations.rst:194`).

But W4 does not imply "build distributed MPC". See candidate 5 and the rejected list.

**W1, two corrections.** (a) `GraphDMDBaseline` does accept masks, and drops the masked node's own rows
(`identification/graph_operator.py:250`). Neighbours of a masked node still use its filled value; the docs say so
(`docs/source/data.rst:85-87`). (b) "No noise correction" is confirmed; delays are the documented remedy.

---

## 1. Ranked candidates

### 1. Fit the graph model from noisy, incomplete readings, and estimate the noise levels (EM)

**Need.** Sensors fail and readings are noisy. Today the user must choose both variances (`adaptation/observer.py:127`,
`limitations.rst:189`), and wrong values bias the operator (`joint_observer.py:256`).
- The 2025 survey of Koopman control lists input-output (partial) data as open challenge 1 and names noise-free data as a limiting
  assumption in challenge 4 [Strässer et al.].
- In dynamax (1,032 stars), missing data has been requested in open issues
  [399](https://github.com/probml/dynamax/issues/399) and [430](https://github.com/probml/dynamax/issues/430), with an unmerged pull
  request [406](https://github.com/probml/dynamax/pull/406). No package I checked shares parameters over a graph.

**Method.** State model `x+ = (I⊗K_self + S⊗K_nbr) x + w`, `y = x + v` at observed nodes.
E-step: Kalman smoother that skips missing entries. M-step: closed form. With `φ_i = [x_i ; Σ_j S_ij x_j]`,
`[K_self K_nbr] = (Σ E[x_i+ φ_iᵀ]) (Σ E[φ_i φ_iᵀ])⁻¹`; `Q` and `r` are the expected residual variances.
Both steps already exist for `GraphKoopmanModel` (`KoopmanObserver.smooth_moments`,
`JointStateTopologyObserver._fit_graph_factors`). Missing: updates for `Q` and `r`, and any path from `GraphDMDBaseline`.

**Evidence, literature.**
- Seattle loop detectors (147 detectors, one year of 5-minute speeds, 300 blackout windows): a plain linear dynamical system fitted by EM has RMSE 4.264 mph;
  modelling why sensors fail gives 4.177. That version beats 8 of 9 neural imputers and is within 1.22% of the best (TimesNet, 37.6
  million parameters, difference not resolved). No graph is used; the authors name graph-structured dynamics as future work
  [Sunesh et al. 2026].
- EM for bilinear Koopman generators from partial, noisy output, up to MPC of a fluid flow [Otto, Peitz, Rowley].
  A 2026 successor (NeurIPS) also estimates noise covariances [K-PWM].
- GraphEM: on four synthetic data sets with a sparse transition matrix, error 0.08 against 0.15 for plain EM (sets A and B) [Elvira, Chouzenoux].
- **Counter-evidence.** When filter assumptions are violated, estimating the noise is not the best route to accuracy. Tuning Q and R
  on the error itself beat variances computed from residuals in 20 of 20 comparisons, by about 20% on average [Greenberg et al., NeurIPS 2023]. So offer both, or
  at least report held-out error.

**Evidence, my checks.**

*Simulated, the plant is in the model class* (`b_em.py`, `b2.py`): 40 nodes, 150 steps, noise 0.05, 4 seeds. True mean decay rate on an unseen
60-node graph: −0.041.

| Missing | Library, last value filled in | Library, `delays=3`, zeros filled in (120 slowest modes) | EM | Relative error of matrices: library / EM |
|---|---|---|---|---|
| 0% | −0.066 | −0.043 | −0.041 | 0.015 / 0.008 |
| 20% | −0.071 | −0.069 | −0.041 | 0.045 / 0.008 |
| 50% | −0.089 | −0.063 | −0.041 | 0.139 / 0.007 |

So with complete data delays already fix the noise bias. EM is worth it when readings are missing. It took 5 to 8 s.

*Real speeds, one day each* (`c_real.py`): 20% of sensors get two artificial blackouts of 1 to 3 h, 3 draws. RMSE at hidden sensors, in
standard deviations per sensor. The model has only 2 coefficients and 2 variances.

| | METR-LA (207) | PEMS-BAY (325) |
|---|---|---|
| Mean of neighbours | 0.77 | 0.77 |
| Linear interpolation in time (uses the future) | 0.88 | 0.72 |
| Least squares + library default variances: filter / smoother | 0.84 / 0.78 | 0.79 / 0.73 |
| EM: filter / smoother | 0.73 / 0.71 | 0.72 / 0.63 |

With default variances the filter is *worse than averaging the neighbours* on both sets. With EM it is better.
Limits: my own implementation of both fits, artificial gaps, cached data already standardized with whole-day statistics (this favours no method in particular).

**Fit.** `GraphDMDBaseline(...).fit(seq, noise="em")`, then `model.noise_`, `model.smooth(seq)`, `model.impute(seq)`.
And `KoopmanObserver(model, process_noise="estimate")`.

**Effort.** M. The hard parts exist and are tested.

**Risks.** Dense covariance `(Nd)²` per time step: 14 s for 207 nodes, 69 s for 325 (15 iterations, 288 steps), so roughly `Nd ≤ 500` in practice.
(When every node reports, noise is equal, and the graph is undirected, the filter splits into N small filters in the graph's eigenbasis.
That is my derivation, not tested.) EM finds local optima. With `delays>1` the state repeats and `Q` is singular, which needs care.
Missingness that depends on the state biases the fit.

### 2. Inputs at nodes in the least-squares graph model

**Need.** `GraphDMDBaseline` ignores inputs with a warning (`baselines/base.py:1060-1066`). `DMDcBaseline` rejects per-node inputs (line 940) and cannot
change graphs. The closed-form fit of the neural model rejects `control_dim > 0` (`identification/graph_operator.py:93`). So nobody can fit
injections, tolls, weather, or demand at nodes by least squares. In PyDMD, the comparable issues are about exactly this:
forecasting with new inputs ([578](https://github.com/PyDMD/PyDMD/issues/578), open since May 2025),
a failing reconstruction with inputs ([464](https://github.com/PyDMD/PyDMD/issues/464)), and separate experiments
([603](https://github.com/PyDMD/PyDMD/pull/603)). Keyword searches for MPC, controller, and LQR in the PyDMD, PyKoopman, and kooplearn trackers returned
no request for a controller. (Known inputs also cover "exogenous" variables, which need no control at all.)

**Method.** Add columns: `x_i+ = K_self x_i + Σ S_ij K_nbr x_j + B_self u_i + Σ S_ij B_nbr u_j`. Same solver.

**Evidence.**
- Network DMDc: on ring networks with 50 states and 25 inputs, a fit that uses the graph recovers the dynamics from 3 snapshots, plain
  DMDc needs 75 [Heersink et al. 2017].
- Shared blocks for K *and* the input matrix transfer to systems of another size, with a quadratic program for control; lower control
  error than a polynomial Koopman model in all environments [Li et al., ICLR 2020].
- Hardware, 2026: a graph Koopman model with node inputs trained on a 10-node tether tracked shapes on a 16-node one without retraining. Prediction error at 16 nodes
  1.6e-4 against 0.046 and 0.106 for two graph baselines. No closed-loop error and no competing controller are reported [Jin et al. 2026].
- Modular EDMD learns subsystems separately, with neighbours entering bilinearly, and re-uses them after changes of topology [Guo et al. 2024].
- My check (`a_control.py`): nonlinear swing equations, 4 training graphs of 30 nodes, 60 steps each. On an unseen 100-node graph, relative squared error at 20
  steps is 0.034 with inputs and 0.191 when they are ignored as today.

**Fit.** `GraphDMDBaseline(inputs="self" | "neighbors").fit(seq)`; `predict(graph, steps, controls=...)`; optional products `u_i ψ(x_i)`.

**Effort.** S to M. **Risks.** Inputs that react to the state (feedback) are not identified; say so and check excitation. Additive inputs
fail when they multiply the state: on a simulated arm the linear model tracked more than 15 times worse than the bilinear one [Bruder et al.].
The library's tutorial 19 shows the same (321 against 9 ppm).

### 3. State-space export, and one way to use the first model everywhere

**Need.** Tools the audience already has take matrices. The library never hands out `B`, `C`, and the offset for a given graph; only `A`
(`GraphKoopmanOperator.effective_matrix`, `operators/graph.py:1140`). Its own tutorial 25 has to define a pass-through encoder and copy the
matrices of `GraphDMDBaseline` into a neural model by hand, because `KoopmanObserver` crashes on the recommended first model
(I ran it: `AttributeError: 'GraphDMDBaseline' object has no attribute 'parameters'`).

**What neighbours accept** (checked in source code, December 2026).

| Package (stars) | Input | Note |
|---|---|---|
| python-control (2,139) | `ss(A, B, C, D, dt)`, dense arrays | gives `dlqr`, `dlqe`, `gram`, `create_estimator_iosystem`, model reduction |
| do-mpc (1,491) | `LinearModel.setup(A, B, C, D)`, NumPy only | gives MPC, LQR, estimators |
| CVXPY (6,443), OSQP | any matrices, also sparse | best path for constrained network MPC |
| acados (1,553) | discrete dynamics as a CasADi expression, so `A@x + B@u` | |
| dynamax (1,032) | weights, input weights, covariances | EM included, missing data not supported |
| pykalman (1,347) | transition and observation matrices | supports masked data and EM; treats a partly masked time step as fully missing |
| PySensors 2.0 (124) | `basis.Custom(U, n_basis_modes)` | network modes fit directly |
| SIPPY (337), nfoursid (29) | input-output series; they *produce* A, B, C | not targets for an export; useful as baselines |
| PyKoopman (463) | exposes `.A .B .C .W` | the precedent for this feature |

**Method.** `A = I⊗K_self + Σ S^k⊗K_k`, `B = I⊗B_self + S⊗B_nbr`, `C` = selector for linear and polynomial dictionaries, decoder Jacobian and offset for
neural ones (code exists: `_linearize_output`, `mpc/controller.py:137`).

**Evidence.** In my check, LQR from the exported matrices was a few lines of SciPy (`solve_discrete_are`, 1.4 to 1.9 s for 200 states). Node-level MPC with sparse
OSQP was about 15 lines and 59 ms per solve (200 states, 20 inputs, horizon 15).

**Fit.** `ss = model.state_space(graph, inputs=nodes, outputs=nodes, sparse=True)` returns a small dataclass `A, B, C, d, dt, Q, R`; plus one page of recipes
(python-control, CVXPY, do-mpc, PySensors). Let `KoopmanObserver` accept `GraphDMDBaseline`.

**Effort.** S. **Risks.** Users take the linear model for the truth: put the held-out error next to it. Bilinear models have no LTI form; raise.
Lifted states can be uncontrollable, so a Riccati solver may fail; a delay or dictionary state needs a stabilizability note.

### 4. Which nodes matter: influence and participation

**Need.** "Which node drives this mode?" and "Where does a disturbance do most harm?" are standard questions about networks. The library
decodes mode *shapes* only (`analysis/spectrum.py:413`). A search for participation, Gramian, observability, left eigenvectors as a user function: nothing.
Amplitude can mislead: in a modified IEEE 39-bus case the two plants with the highest participation in the 10.4 Hz mode showed small
oscillations [Chen et al. 2025].

**Method.** Participation of node i in mode k: `p_ik = Σ_s φ_(i,s)k ξ_k(i,s)`, with right and left eigenvectors `φ`, `ξ`.
Influence of node i: energy that a pulse there causes everywhere, `J_i = tr(B_iᵀ W B_i)`, `W = AᵀWA + CᵀC`.
At a frequency ω: column norms of `C (e^{iω}I − A)⁻¹ B`.

**Evidence.**
- EDMD participation named the documented source in simulated 39-bus and 179-bus cases and in two real ISO New England events, including
  one whose source was outside the monitored area (it pointed at the right line) [Chen et al. 2025]. No failure rate over many events is given, and data were band-filtered around the mode first.
- Resolvent modes can be computed from DMD without equations [Herrmann et al. 2021]. Across all frequencies the answer is the eigenvectors of the Gramians
  [Herrmann et al. 2023].
- Placement by trace of the Gramian is a modular problem, so ranking nodes one by one is exact for that measure [Summers et al.].
- My check (`e_infl.py`): model learned on four 40-node directed graphs, applied to unseen graphs with 120 nodes, truth from 120 simulated pulses, 5 seeds.

| | Overlap of the top 10%, scale-free | random | Rank correlation, scale-free / random |
|---|---|---|---|
| Learned model (`J_i`) | 0.97 | 0.93 | 0.99 / 1.00 |
| PageRank | 0.88 | 0.72 | 0.97 / 0.93 |
| Out-degree | 0.55 | 0.62 | 0.82 / 0.89 |

The plant is weakly nonlinear and close to the model, so this is an upper bound. It is also the only place where I saw transfer between graphs give an answer that
topology alone does not.

**Fit.** `node_influence(model, graph, frequency=None)`, `mode_participation(spectrum)`.

**Effort.** S. **Risks.** For one state per node on an undirected graph, participation is only the squared amplitude: say so.
The trace is safe; energies from the *inverse* Gramian are not (Sun and Motter report failure for large networks; I saw this only in search results, so verify before citing).
It is influence in the model, not causation, and fails if the residual check fails.

### 5. Shrink built-in control instead of extending it

**Need.** Less code to maintain and no false promise. `controller.py`, `qp.py`, `tube.py`, and `env.py` are 2,986 lines. They control only the node average.

**Evidence.**
- The library's own tutorials find no benefit. Tutorial 31: a tuned PD controller has "the same tracking cost". Tutorial 15: the RL agent and a proportional rule
  have errors 0.0167 and 0.0165.
- My check on a 100-node nonlinear grid, 20 actuated nodes, 8 seeds, cost (standard error about 0.6): no control 18.3; one shared signal that follows the node average
  **18.0**; decentralized PD 15.2; LQR from exported matrices 14.9; node-level MPC with limits 14.9. So the present scheme does almost nothing here, node-level
  actuation helps, and the model-based controllers are not clearly better than a tuned local rule. (The PD gains were tuned on the true plant.)
- RL: agents trained only on a Koopman surrogate did worse than agents trained on the simulator; surrogates helped as pretraining and saved over 40% of the time
  [Plotzki, Peitz 2026].
- Guarantees need error bounds this library does not have. SafEDMD and its MPC variant assume input-state data, noise-free in current theory; the design is
  an LMI with cost of order M⁶ in the lifted dimension [Strässer et al.]. That rules out networks.
- `TubeKoopmanMPC` says itself that it lacks the feedback law and recursive feasibility (`mpc/tube.py:1-17`).

**Fit.** Two choices. (a) Preferred: deprecate `TubeKoopmanMPC`, `KoopmanMPC`, and `GraphKoopmanEnv` in 0.19 and replace tutorials 15 and 31 by one recipe on candidate 3.
(b) If a controller must stay: one class on `(A, B, C, d)` with sparse OSQP, per-node limits, and an output disturbance estimate for zero steady error
[Schimperna et al. 2025]; delete the mean-state path. About 300 lines, my estimate.

**Effort.** S for (a), M for (b). **Risks.** It breaks users we cannot see; conformal constraint tightening is a nice idea that would move to a recipe.
There is real application interest in Koopman MPC (below), so keep the recipe good.

---

## 2. Considered and rejected

- **Distributed MPC / system level synthesis.** It works: with an actuator at every node, talking to direct neighbours alone matched global MPC on 121 pendulums (largest
  cost difference 5.6e-6) [Li, Amo Alonso]; the data-driven form needs data that grow with the neighbourhood, not the network, and run time only doubled for 12 times more
  nodes [Amo Alonso et al.]. But the purpose is limited communication between controllers, which researchers fitting models on one computer do not have. Reference code has
  56 stars, last push 2023. A sparse central QP is enough at this size.
- **SafEDMD, robust LMI control, terminal sets.** Small state dimension, noise-free input-state data (candidate 5).
- **DeePC.** Uses raw trajectories, gives no operator, modes, or transfer. It does work on networks: in a Zürich traffic simulation it beat an MPC baseline on
  all reported measures [Rimoldi et al.]. On a pasteurization unit it tracked less tightly than Koopman MPC but with smoother inputs [Daráš et al.]. A different library.
- **Sensor placement as a feature.** Weak and mixed. My check (`d_sensors.py`, 60 nodes, 8 sensors, small-world graphs only): greedy choice on the learned model cut the error by 7%
  against random placement with equal noise, 34% when noise differs by node; QR pivoting gave 6% and 32%. In flow reconstruction QR pivoting was *worse* than random
  positions, which were redrawn for every frame [2605.14137]; for traffic counts it was about equal to random (RMSE 172 against 171, in one setting) [2608.13993]. Greedy has no guarantee
  for this problem [Ye et al.]. PySensors does it. Give a recipe after candidate 3.
- **Actuator placement by minimum energy, controllability scores.** Ill-conditioned for large networks; the influence score of candidate 4 answers the practical question.
- **Neural Kalman filters (GSP-KalmanNet and similar).** More than 10 dB better than classical filters on nonlinear simulations [Buchnik et al.], but the
  classical ones were not tuned the same way, which is the flaw Greenberg et al. describe. Tune Q and R first.
- **Subspace identification (N4SID).** Loses node identity, so no graph and no transfer. SIPPY and nfoursid exist.
- **Differentiable MPC, more RL environments.** No request found; mpc.pytorch and neuromancer cover it.
- **Offset-free MPC on its own.** Right method, but only useful if a controller stays (candidate 5b).
- **Missingness that depends on the state (MNAR).** Gain of 2% in RMSE on Seattle data for twice the training time.

---

## 3. What I could not find or verify

- No paper combines a least-squares *graph-shared* model, per-node inputs, and transfer, with a measured closed-loop comparison to a tuned simple controller. The closest
  (Jin et al. 2026) shows figures only.
- No study of EM with parameters shared over a graph and missing nodes. My numbers are the only ones I have; they need a proper experiment.
- The Seattle paper does not say that any compared method uses the road graph, so it does not show what the graph adds.
- Evidence of demand is indirect: issue trackers of similar packages, searched by keyword. I did not look at this library's own issues or users.
- Three arXiv searches returned nothing although papers exist (localized system level synthesis, distributed DeePC, sensor placement with DMD), probably rate limiting.
  I covered them by web search, so I may have missed 2026 work there.
- My sensor placement test ran on small-world graphs only; I stopped the scale-free and geometric cases, which were slow.
- I did not install any of the listed packages, so the export is checked against their source, not run.

## 4. Questions for a second round

1. Does EM improve *forecasts* on real networks (traffic, grid) or only reconstruction and decay rates? Test over weeks, natural gaps, with `delays`, against
   delays alone and against Q and R tuned on held-out error.
2. How far does the influence ranking hold when the dynamics are strongly nonlinear or the test graph has larger hubs than the training graphs (W3)?
   Compare a step fit with a rate fit. PageRank was close, so the margin matters.
3. Can the filter scale past about 500 states without dense covariances (graph eigenbasis for complete data, local or low-rank covariance otherwise)?

---

## References

Koopman and control
- Strässer, Worthmann, Mezić, Berberich, Schaller, Allgöwer. An overview of Koopman-based control. Annu. Rev. Control 61, 2026. https://arxiv.org/abs/2509.02839 [read in part]
- Strässer et al. SafEDMD. Automatica 185, 2026. https://arxiv.org/abs/2402.03145 [read abstract]
- Worthmann et al. Data-driven MPC with terminal conditions. CDC 2024. https://arxiv.org/abs/2408.12457 [read abstract]
- Schimperna, Bold, Worthmann. Offset-free nonlinear MPC with Koopman surrogates, 2025. https://arxiv.org/abs/2504.10954 [read abstract]
- Bruder, Fu, Vasudevan. Advantages of bilinear Koopman realizations. https://arxiv.org/abs/2010.09961 [read in part]
- Li, He, Wu, Katabi, Torralba. Compositional Koopman operators. ICLR 2020. https://arxiv.org/abs/1910.08264 [read in part]
- Jin, Ma, Huang, Zhang. Koopman-informed graphs for tethered space systems, 2026. https://arxiv.org/abs/2606.29825 [read in part]
- Heersink, Warren, Hoffmann. Network DMDc, 2017. https://arxiv.org/abs/1709.02883 [read in part]
- Guo, Schaller, Worthmann, Streif. Modularized EDMD, 2024. https://arxiv.org/abs/2408.12277 [read in part]
- Plotzki, Peitz. Koopman surrogates for RL of convection, 2026. https://arxiv.org/abs/2603.28074 [read in part]
- Also seen, showing application interest: grid voltage MPC https://arxiv.org/abs/2206.01272, microgrid voltage https://arxiv.org/abs/2208.13682, grid stabilization
  https://arxiv.org/abs/1803.10744, ramp metering https://arxiv.org/abs/2610.19442, robot fleets https://arxiv.org/abs/2609.27463 [all read abstract]

Distributed and data-driven control
- Li, Amo Alonso. Global performance guarantees for localized MPC, 2023. https://arxiv.org/abs/2303.11264 [read in part]
- Amo Alonso, Yang, Matni. Data-driven distributed and localized MPC, 2021. https://arxiv.org/abs/2112.12229 [read in part]
- Rimoldi et al. Data-driven generalized perimeter control: Zürich, 2026. https://arxiv.org/abs/2603.16599 [read in part]
- Daráš, Valábek, Klaučo. DeePC vs. Koopman MPC, 2026. https://arxiv.org/abs/2604.00524 [read abstract]

Estimation
- Sunesh, Ma, Nilol. Information blackouts in missing-not-at-random time series, 2026. https://arxiv.org/abs/2601.01480 [read in part]
- Otto, Peitz, Rowley. Bilinear models from partially observed trajectories. https://arxiv.org/abs/2209.09977 [read abstract]
- Rajkumar et al. K-PWM. NeurIPS 2026. https://arxiv.org/abs/2611.11521 [read in part]
- Elvira, Chouzenoux. GraphEM, 2022. https://arxiv.org/abs/2209.09969 [read in part]
- Greenberg, Yannay, Mannor. Optimization or architecture: how to hack Kalman filtering. NeurIPS 2023. https://arxiv.org/abs/2310.00675 [read in part]
- Buchnik et al. GSP-KalmanNet, 2023. https://arxiv.org/abs/2311.16602 [read in part]

Sensors, influence
- Chen, Bhattacharjee, Chaudhuri. Major contributors to low-frequency oscillations, 2025. https://arxiv.org/abs/2505.14267 [read in part]
- Herrmann et al. Data-driven resolvent analysis, 2021. https://arxiv.org/abs/2010.02181 [read abstract]
- Herrmann et al. From resolvent to Gramians, 2023. https://arxiv.org/abs/2301.13093 [read abstract]
- Summers, Cortesi, Lygeros. Submodularity and controllability in networks. https://arxiv.org/abs/1404.7665 [read abstract; it carries an addendum that corrects a proof]
- Ye, Roy, Sundaram. Sensor selection for Kalman filtering. https://arxiv.org/abs/1711.01920 [read abstract]
- Karnik et al. PySensors 2.0. JOSS 2026. https://arxiv.org/abs/2509.08017 [read in part]
- Flow field reconstruction with sensor placement policy, 2026. https://arxiv.org/abs/2605.14137 [read in part]
- Virtual sensing for traffic data, 2026. https://arxiv.org/abs/2608.13993 [read in part]
