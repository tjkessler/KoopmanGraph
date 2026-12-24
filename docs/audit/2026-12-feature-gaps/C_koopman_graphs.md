# C. Koopman operators combined with graphs, networks, and compositional systems

Date: 2026-12-23. Library checked: version 0.18.0 in the worktree (read-only).

**How the search was done.** arXiv listing search with 50 phrasings (907 records), OpenAlex title/abstract search with 17
phrasings from 2024 on (848 records), forward citations of 8 key papers from Semantic Scholar, and about 20 web searches.
About 60 papers are relevant after dropping biology.

**Read levels.** [read full] = I opened the full text and read the method and results sections, partly by targeted
extraction, not every line. [read abstract] = arXiv or OpenAlex abstract only. [snippet only] = search result only.

**Own tests.** I ran small checks with the library's own code and benchmark data. Scripts are in
`c_work/proto/`. They are prototypes with 5 seeds, not a study.

---

## 0. What recurs across independent papers

Counted by research group, not by paper. The library column is what I checked in the code.

| Capability | Independent groups | Groups that isolate its benefit with numbers | In the library? |
|---|---|---|---|
| Inputs at individual nodes or subsystems in the *identified* network model | at least 12 | Li 2020; AK-DMPC 2026 | Neural model only. Least squares ignores inputs |
| Predictive or optimal control on the network model | 12 (8 with inputs at several physically coupled nodes) | Li 2020; AK-DMPC 2026; Cheng 2025 | No. `KoopmanMPC` refuses coupled operators |
| Node-, type-, or subsystem-specific matrices | 11 | Mukherjee 2022; Wolf and Hans 2026 (not Koopman) | Typed operator in the neural model only |
| Interaction terms that depend on *both* ends of an edge | 5 explicitly, 6 more through an edge function in a GNN encoder | Peng 2026; Guo 2025 | No in least squares. Neural only as a custom `physics_lifting_fn` |
| Evaluated on other sizes or topologies | 6 | Li, Jin, Cheng, Guo | Yes, already the library's strength |
| Online update of a coupled model | 4 | AK-DMPC 2026; Matei 2026 | Per-node operators only |
| Re-lifting (reprojection) during a forecast | 3 | van Goor 2025/26; Peng 2026 | No |

The first four rows pass the "4+ independent papers" bar. The strongest measured evidence is for the edge terms. The most
frequent demand is control with local inputs.

---

**Your hypotheses, as far as this topic tests them.**

- **W1: partly wrong.** `GraphDMDBaseline` does handle masked readings, by leaving out incomplete rows
  (`graph_dmd.py`, `_complete_windows`). Inputs, online update, and node-specific terms are missing, as assumed.
- **W2: confirmed**, and the largest measured gap (candidate 1).
- **W3: not settled here.** Guo et al. show why rates are the natural form for networks: couplings add up exactly in the generator,
  only approximately in the step operator. They do not test hubs. See question 1 in section 4.
- **W4: confirmed** (candidate 3).
- **W5: weak evidence only.** One traffic paper selects operators by predicted driver intent.
- **W6: confirmed**, but the gain on real traffic is about 3% (candidate 4).

---

## 1. Ranked candidates

### 1. Edge terms in the least-squares graph fit (pairwise, bilinear coupling)

**Need.** W2 is confirmed, and it is the main accuracy limit of the library on nonlinear networks. Its own docs report a
relative squared error of 0.26 to 0.28 on unseen Kuramoto networks for the best neural and least-squares models, and list
"neighbor coupling is linear in the lifted state" as a limit.

There is now a proof that this cannot be repaired by a larger node dictionary. Peng et al. (2026), Proposition IV.1: if the
lift contains `x^2` and the coupling is `a x_j`, every model of the form
`psi(x_i)+ = F psi(x_i) + sum_j a_ij Gamma psi(x_j)`, with any dictionary size, has a residual of at least `2|a|` on
`[-1,1]^2`. That form is exactly `GraphDMDBaseline`. The missing term is the product `x_i x_j`.

**Method.** Two forms appear in the literature:

- Guo et al. (2025), exact for couplings `G(x_i) x_j`: the generator is
  `L_i = L_i^0 + sum_j sum_r x_jr (L_i^{e_r} - L_i^0)`. In library terms:
  `z_i+ = K_self z_i + sum_j a_ij [K_nbr z_j + sum_r x_jr N_r z_i]`. It stays linear in `z_i` for given neighbors, and the
  fit stays one linear regression shared by all nodes.
- Peng et al. (2026), general: `z_i+ = F z_i + sum_j a_ij B chi(x_i, x_j)` with a pair dictionary `chi`, for example
  `sin(x_j - x_i)`. Edge weights enter linearly, so transfer between graphs is kept.

**Measured evidence.**

- Peng et al., ablation A1 on Kuramoto networks: replacing the pair features by a node-separable lift worsens the topology
  error from -15.1 to -6.9 dB and F1 from 0.942 to 0.741. It is the largest loss in their ablation.
- Guo et al.: the bilinear variants beat linear-coupling EDMD and sparse EDMD on coupled Duffing systems (500 test runs,
  log-error plots, no table), and linear coupling gives "comparably huge errors" when a subsystem is replaced.
- Own test A, the library's `benchmarks/network_transfer` Kuramoto data (train 8 graphs of 15 nodes, forecast 20 steps on
  unseen graphs). Relative squared error, median (range) over 5 seeds:

| Model | unseen 60-node graphs | unseen 200-node graphs with hubs |
|---|---|---|
| Library, quadratic, today | 0.275 (0.24-0.30) | 0.40 (0.37-0.43) |
| The same fit, re-lifted at each step | 0.183 (0.17-0.21) | not run |
| Bilinear edge term, closed rollout | 0.192 (0.17-0.27) | 0.304 (0.25-0.39) |
| **Bilinear edge term, re-lifted** | **0.0040 (0.0033-0.0041)** | **0.0057 (0.0052-0.0061)** |

- Own test B, nonlinear swing equation (`theta, omega, P`), unseen 60-node grids, one user-given term `sin(x_j - x_i)`:
  0.0046 against 0.44 for the library's Laplacian fit (coupling 4, step 0.02), 0.0036 against 0.12 (coupling 1, step 0.05).

**Negative results that must shape the design.**

- *Coarse sampling:* swing equation with coupling 4 and step 0.1: the edge term is *worse* (0.248 against 0.195). One hop
  per step is not enough there.
- *Noise:* with measurement noise 0.01 to 0.1 and a fixed ridge, the generic cubic rollout diverged for some seeds, and on
  hub graphs for most. Clipping each forecast to the training range and choosing the ridge on a held-out graph removed all
  divergence: 0.0064 (noise 0.01), 0.024 (0.03), 0.13 (0.1), against 0.275, 0.271, 0.245 today.
- *Real traffic:* on PEMS07, products of neighboring flows change nothing (12-step MAE 43.840 against 43.839; 1-step 19.385
  against 19.376). The feature helps where the physics has pair terms, not in general.
- *It is the pair term, not the lift:* in a controlled comparison Peng et al. find that lifting does not improve accuracy
  over a physical-space model with the same pair features. Do not sell this as a Koopman gain.

**Library today.** `baselines/graph_dmd.py:42` allows only node-wise callables, `_lift` (line 166) never sees the graph, and
`predict` (line 377) advances linearly. `docs/source/limitations.rst:80` states the limit. In the neural model a
`physics_lifting_fn(Data)` (`observables.py:30`) can compute edge sums, but the operator still propagates them linearly and
does not recompute them.

**Fit.**
`GraphDMDBaseline(edge_terms="bilinear")` or `edge_terms=lambda xi, xj, e: torch.sin(xj - xi)`, with `clip=True` and
`ridge="cv"` as defaults when edge terms are on. Passing edge attributes `e` also covers edge types, directions, and distance
classes. Forecast is re-lifted. `spectrum(..., at=x_star)` linearizes at a chosen state, because global modes no longer exist.

**Effort:** M. **Risks:** the forecast is no longer a linear operator, so `spectrum`, stability guarantees, and `resdmd` need
a linearization or must refuse. The model overlaps with sparse regression of equations on graphs. Mitigation: keep it an
option, and report the gain against `edge_terms=None`.

**Citations.** Peng, Zhu, Shen, Zhu 2026, [arXiv:2606.17797](https://arxiv.org/abs/2606.17797) [read full]. Guo, Schaller,
Worthmann, Streif 2025, Physica D 476, [arXiv:2408.12277](https://arxiv.org/abs/2408.12277) [read full]. Jiang, Li, Huang 2024,
IEEE Trans. Smart Grid, [arXiv:2205.03214](https://arxiv.org/abs/2205.03214) (neighbor voltages as bilinear inputs) [read full].
Matei et al. 2026, [arXiv:2611.34976](https://arxiv.org/abs/2611.34976) (observables are own state times neighborhood average;
real wildfire maps) [read full]. Naoi, Ohkubo 2026, J. Phys. Soc. Jpn. 95,
[arXiv:2605.01835](https://arxiv.org/abs/2605.01835) (cross terms in a global dictionary) [read full].

### 2. Node inputs in the least-squares graph fit

**Need.** At least 12 independent groups identify a network model with local inputs. The library's recommended first model
drops them with a warning, and `DMDcBaseline` only takes inputs common to all nodes and has no graph. A user with loads,
ramp flows, dam discharge, or valve positions has no least-squares model that transfers.

**Method.** `Z+ = Z K_self^T + A Z K_nbr^T + U B_self^T + A U B_nbr^T`. The unknowns are still shared by all nodes, so this is
two more column blocks in the existing regression (Li et al. 2020, equation 8, solves the same block-shared problem).

**Measured evidence.** STG-DMDc on river networks reconstructs better "in most cases" than DMDc, time-delay DMDc, and the
version without inputs [read abstract; numbers not seen]. Li et al.: the block-shared matrices need 800 samples per new system
and fit in closed form (0.43 s against 180 s for Bayesian optimization of a known model). I found no paper that isolates the gain over ignoring inputs, because the gain is obvious
when inputs vary.

**Library today.** `identification/graph_operator.py:93` rejects `control_dim != 0`. `docs/source/limitations.rst:68`
documents that baselines ignore inputs. `GraphKoopmanOperator` already accepts per-node inputs `(num_nodes, control_dim)`
(`operators/graph.py:1510`), so prediction exists and only the fit is missing.

**Fit.** `GraphDMDBaseline(...).fit(sequence)` uses `sequence.controls` when present, with `input_hops=0|1`.
**Effort:** S. **Risks:** few. Inputs that are feedback of the state make `B` unidentifiable; warn when `U` is nearly
explained by `Z`. Without candidate 3, usefulness is limited to forecasts under known inputs.

**Citations.** Li et al. 2020, ICLR, [arXiv:1910.08264](https://arxiv.org/abs/1910.08264), code MIT, 96 stars [read full].
Mukherjee et al. 2022, LoG, [PMLR 198](https://proceedings.mlr.press/v198/mukherjee22a.html) [read full]. STG-DMDc 2025,
[doi:10.1109/apsipaasc65261.2025.11249330](https://doi.org/10.1109/apsipaasc65261.2025.11249330) [read abstract].
Tellez-Castro et al. 2022, Actuators 11(6) 151, [doi:10.3390/act11060151](https://doi.org/10.3390/act11060151) [read full, via
page summary]. Heersink et al. 2017, [arXiv:1709.02883](https://arxiv.org/abs/1709.02883) [read abstract].

### 3. Predictive control of the network, with inputs and limits at each node

**Need.** W4 is confirmed. Closed-loop control is the most common purpose of Koopman-plus-network papers in 2025-2026: 12
groups, in grids, microgrids, heating networks, tanks, trains, soft robots, and ropes. The library's controller moves the
*average* of all nodes with *one* input for all nodes and refuses every operator that couples nodes. Hence the two things that
define the library, the graph operator and the network, are both unavailable in control.

**Method.** One sparse quadratic program over the horizon:
`min sum ||C z_i(t) - r_i||^2_Q + ||u_i||^2_R` subject to `z(t+1) = K_eff z(t) + B u(t)`, `u_i` in `[lo_i, hi_i]`,
`y_i` in `[lo_i, hi_i]`, and an actuator mask. `K_eff` has the sparsity of the graph, so a sparse solver scales with the
number of edges.

**Measured evidence.**

- Li et al., rope, control error: shared blocks *with* coupling 0.854 (1.101 on longer, unseen ropes); shared blocks
  *without* coupling 2.337 (2.809); unstructured 1.522 (1.288). Dropping coupling, which is what the library's controller
  forces, is the worst choice.
- AK-DMPC on three interconnected tanks with a valve fault: tracking error 28% below a frozen Koopman controller and 58% below
  a decentralized linear one.
- Jin et al.: a model trained on 10 nodes controls a 16-node tether; prediction MSE at 20 nodes 8.3e-4 against 5.4e-2 for the
  best of the other networks.
- Cheng et al.: random grids with 100 to 150 nodes, control error 0.21 against 0.47 for Li et al. without noise; the advantage
  is gone at 10% noise (0.63 against 0.65).

**Library today.** `mpc/controller.py:88` raises for coupled operators; line 134 averages over nodes.
**Fit.** `NetworkMPC(model, edge_index, target=(N, F), input_limits=(N, m), actuated=mask).control(snapshot)`, accepting a
fitted `GraphDMDBaseline` from candidate 2 or a neural graph model.
**Effort:** M (sparse solver as optional dependency). **Risks:** control users are a different audience from the library's
network modelers, and grid or robotics users have their own toolchains. Most papers here are small simulations without code.
Consider *replacing* the mean-only controller and the tube version rather than adding a third one. A distributed solver is not
justified (see section 2).

**Citations.** Li 2020 (above). AK-DMPC 2026, AIMS Mathematics,
[doi:10.3934/math.20261088](https://www.aimspress.com/article/doi/10.3934/math.20261088) [read full, via page summary].
Jin et al. 2026, [arXiv:2606.29825](https://arxiv.org/abs/2606.29825) [read full]. Cheng et al. 2025,
[arXiv:2510.26344](https://arxiv.org/abs/2510.26344) [read full]. Toro et al. 2022,
[arXiv:2208.13682](https://arxiv.org/abs/2208.13682) [read full]. District heating 2026, IEEE TCST,
[doi:10.1109/tcst.2026.3714045](https://doi.org/10.1109/tcst.2026.3714045) (more than 10 times faster than nonlinear MPC)
[read abstract].

### 4. Node- or group-specific corrections, shrunk toward the shared rule

**Need.** W6 is confirmed. 11 groups give subsystems or node types their own matrices. The library's own benchmark says plain
DMD beats the shared operator on the recorded network and offers nothing in between "all nodes equal" and "every pair free".

**Method.** `K_i = K_shared + D_i`, with ridge penalty `lambda ||D_i||^2` and `lambda` chosen on held-out time. With
`lambda -> inf` it is today's model. A new graph uses `K_shared`. Groups replace `i` by a label. Naoi and Ohkubo use the same
algebra: ridge regression centered at a prior instead of zero.

**Measured evidence.**

- Mukherjee et al., IEEE 68-bus system: separate matrices for 5 areas, sparse by the graph, lower the forecast error by 66 to
  84% against one centralized model in five disturbance scenarios. On oscillators with random disturbances it was *worse*
  (4.1e-4 against 4.9e-5).
- Wolf and Hans 2026 (graph neural ODE, not Koopman), IEEE 9-bus: without node and edge embeddings the model "could not
  identify the heterogeneous dynamics" and had significantly larger errors.
- Naoi and Ohkubo: a prior-centered ridge beats the zero-centered one for small samples (20 seeds), but loses beyond about 70
  and 30 steps on their two systems.
- Own test C, PEMS07 traffic flow (883 sensors, 12 lags, 12 steps ahead, test MAE):

| Training data | shared | shrunk corrections | separate model per sensor |
|---|---|---|---|
| 1 day | 44.82 | 44.64 | 60.19 |
| 14 days | 44.41 | 43.75 | 46.56 |
| 68 days | 44.30 | **42.82** | 42.88 |

  The correction never hurt and gained 3.3% with 68 days. The graph itself gains 0.3 to 0.5% on these data, so node identity
  matters more than the graph here.
- Own test D, noise-free Kuramoto on one recorded network: corrections help (0.142 to 0.109 with 40 snapshots) but plain DMD
  stays better (0.033).

**Library today.** `koopman="hetero_graph"` has typed matrices in the neural model only; `identification/` has no typed fit
(no match for "hetero"). `docs/source/limitations.rst:46` states that all nodes share one rule.
**Fit.** `GraphDMDBaseline(node_effects="shrunk" | labels)`; `model.node_effect_size()` shows which nodes differ, which is
also a useful diagnostic. **Effort:** M. **Risks:** the corrections do not transfer; the docs must say so. Memory grows with
`N d^2`.

**Citations.** Mukherjee 2022, Naoi 2026 (above). Wolf, Hans 2026, [arXiv:2604.24210](https://arxiv.org/abs/2604.24210)
[read full]. Anantharaman, Mauroy 2025, Nonlinear Dynamics, [arXiv:2412.18492](https://arxiv.org/abs/2412.18492) [read full].
Schlosser, Korda 2022, SIADS, [arXiv:2112.10887](https://arxiv.org/abs/2112.10887) [read full]. Li, Yin et al. 2024,
[arXiv:2404.06746](https://arxiv.org/abs/2404.06746) [read full].

### 5. Re-lifting (reprojection) as a forecast option, with a drift diagnostic

**Need.** With a nonlinear dictionary, `(x, x^2)` drifts apart during a linear rollout: the forecast of `x^2` is no longer the
square of the forecast of `x`. The library never corrects or reports this. It is also required for candidate 1.

**Method.** After each step (or when the mismatch passes a threshold) replace `z` by `psi(P z)`.

**Measured evidence.** van Goor et al. (2025, revised 2026): predictions with reprojection reproduce equilibria and
attractors, and without it "converge to spurious equilibria or diverge" (pitchfork, Duffing, Lorenz). Peng et al., ablation A2:
no re-lifting costs 3.8 dB in topology error. Own test A: 0.275 to 0.183 on Kuramoto from this change alone, same fit. *No
effect* on the swing equation (0.44 to 0.44). *Harmful* with a noisy quadratic fit without clipping (it diverged).

**Library today.** No match for "relift", "reproject", or "re-encode" in `src/` or `docs/`.
**Fit.** `model.predict(x0, steps, relift=False)` and `model.lift_drift(x0, steps)`. **Effort:** S.
**Risks:** a re-lifted forecast is nonlinear, so modes and stability no longer describe it. Off by default, clip when on.
**Citation.** van Goor, Mahony, Schaller, Worthmann, [arXiv:2506.17817](https://arxiv.org/abs/2506.17817) [read full].

### 6. Incremental fit for the graph-coupled least-squares model

**Need.** 4 groups refit or update a coupled model online. The library's recursive adapter supports per-node dense operators
only (`adaptation/rls.py:71`), so a coupled network cannot be updated as data arrive.

**Method.** Keep `G = sum lambda^(T-t) X_t^T X_t` and `H = sum lambda^(T-t) X_t^T Y_t`. These are small (`q d` by `q d`),
independent of the number of nodes, and give exact weighted least squares. It also allows fitting recordings that do not fit in
memory.

**Measured evidence.** AK-DMPC: 28% lower tracking error than the frozen model after a fault. Matei et al.: refitting after
every new map lowers the 1-day MSE by 4.8% for per-fire models and by less than 0.5% for pooled ones. So the gain is
situation-dependent.
**Fit.** `GraphDMDBaseline.partial_fit(sequence, forgetting=1.0)`. **Effort:** S.
**Risks:** squaring the condition number loses accuracy compared with the present QR solve, which matters with delays.

### 7. Remove or demote the higher-order topology modules

**Need.** The brief counts simplification. In all arXiv abstracts that mention "Koopman", I found **no** relevant paper on
sheaves (1 hit), "cell complex" (0), simplicial (2), Hodge (2), or "heterogeneous graph" (0); the hits are a review, a
satellite simulator, and pure mathematics. For hypergraphs there is **one** (Wang et al. 2025, about 1% accuracy gain). By contrast, 12 groups needed node inputs.
**Library today.** `nn/{sheaf,cell_complex,simplicial,hypergraph}.py` and `operators/{cochain,hypergraph,hodge}.py`: 4,615 lines,
listed under "little-used modules" in the docs.
**Fit.** Move to a separate extra package or deprecate for one release; keep `"hetero_graph"`. **Effort:** S to M.
**Risks:** breaks tutorials 27, 43, 52. Absence of papers is weak evidence of absence of need, and nobody else offering it can
be seen as a niche. **Citation.** Wang et al. 2025, [arXiv:2510.09082](https://arxiv.org/abs/2510.09082) [read full].

**Suggested order.** 2, 5, 6 are small and prepare the rest. 1 has the largest measured effect. 3 needs 2. 4 is independent.

---

## 2. Considered and rejected

- **Distributed or consensus learning of one operator** (4 papers, e.g. [2509.20071](https://arxiv.org/abs/2509.20071)): solves
  split or private data, not accuracy. The authors report that the centralized fit is best at every horizon.
- **Distributed MPC solver:** 6 groups, but tests have 3 to 20 agents. A sparse central program covers that size.
- **State-dependent neighbor weights** (Cheng 2025): 0.47 to 0.21 without noise, no gain at 10 to 20% noise, and it gives up
  the fixed linear operator. GAT encoders and learned topology exist.
- **Joint state and topology filter:** a joint observer exists; the pair-feature part is candidate 1.
- **Reconstruction of missing nodes** (graph Koopman autoencoder, [2511.06493](https://arxiv.org/abs/2511.06493)): the Kalman
  observer covers it for known operators.
- **Koopman losses for temporal link prediction or node classification:** outside the library's aim. The authors of
  [2610.02990](https://arxiv.org/abs/2610.02990) set the Koopman weight to *zero* for classification because it hurts.
- **Weak-form training** (Yu et al., [2407.16779](https://arxiv.org/abs/2407.16779)): mean normalized error 0.034 against 0.58
  for bilinear DMDc on one aircraft system, but the comparison mixes graph, depth, and weak form. Relevant for a rate fit, see section 4.
- **Selective state-space (Mamba) graph models:** a nonlinear state-dependent update, no interpretable operator. Note the warning:
  in [2606.09432](https://arxiv.org/abs/2606.09432) the compositional Koopman baseline has 5 to 19 times the final-step error of the
  best model on rope, soft robot, and swimmer.
- **Symmetry-equivariant EDMD** (2 groups): orbit ties and isotypic operators exist.
- **Graph filter banks and directed Fourier transforms** (one group, 4 papers): `dual_random_walk` and `filter_degree` cover most.
- **Hypergraph dynamics:** one paper, about 1%.
- **Koopman analysis of LLM agent teams, finance, and covert communication:** single papers, off target.

---

## 3. What I could not find or verify

- No paper combines all of: least squares, shared coefficients, pair terms, and tests on unseen *sizes*. Own test A suggests a gap
  in the literature that the library could fill. I may have missed work under other names (graph SINDy, network NARX).
- No independent user reports asking for these features. Evidence of need is from papers only.
- The two graph-DMD papers with inputs and directions (APSIPA) were not reachable; I saw abstracts only. Same for the TCST, TSMC,
  TNNLS, TCE, and CoDIT papers. The microgrid paper on topology switching (EPSR 2026) has no public abstract.
- OpenReview showed a bot check, so I have not seen the reviews of the ICLR 2026 traffic paper.
- Guo et al. give error plots, not tables, so I cannot quote a factor.
- Few papers publish code: Li et al. (MIT, last push 2021), the ICLR 2026 traffic paper (no license), PNNL's grid prediction,
  and a repository linked by Guo et al. **That repository has the same name as this library.** I did not open it, because the
  brief forbids using the name in requests. The naming clash deserves a look by the owner.
- Own tests use simulated Kuramoto and swing data plus one traffic set. Pair terms are untested on real data where they should
  matter (measured grids, coupled mechanical systems).

---

## 4. Questions for a second round

1. **Can a rate fit remove the coarse-sampling failure of edge terms?** The swing test failed at a step of 0.1 with strong
   coupling. Does fitting rates (weak form, or a multi-step integrator) plus edge terms repair both that and W3 (large hubs)?
2. **Is there real network data where pair terms win?** Candidates: PMU ringdown recordings, coupled pendulum or metronome videos,
   district heating, freeway density. Without one, candidate 1 rests on simulations.
3. **Is "time to settle" with a guarantee worth adding to the conformal module?** Dey and Marchetti 2026
   ([arXiv:2610.28285](https://arxiv.org/abs/2610.28285)) calibrate only the constant in `C rho^k`: 500 of 500 runs met a 90%
   deadline that was 16% above the slowest run, while a linearized deadline was missed in up to 26%. One paper, but it needs
   little beyond what exists.

---

## 5. Table of relevant papers

"Evidence": A = numbers against fair baselines with ablation or several seeds; B = numbers, weaker design or one system;
C = plots or claims only; T = theory. "New" = what it does that the library cannot.

| Paper | Year | System | New compared with the library | Code | Evidence | Read |
|---|---|---|---|---|---|---|
| Peng et al., joint state and topology, [2606.17797](https://arxiv.org/abs/2606.17797) | 2026 | Kuramoto, traffic | Pair features, re-lifted filter, joint error bound | not found | A, T | full |
| Guo et al., modularized EDMD, [2408.12277](https://arxiv.org/abs/2408.12277) | 2025 | Duffing, Van der Pol | Bilinear coupling, own model per subsystem, data bounds | linked | C, T | full |
| Naoi, Ohkubo, subsystem priors, [2605.01835](https://arxiv.org/abs/2605.01835) | 2026 | 2 oscillator pairs | Ridge centered at known subsystem equations | not found | A, small | full |
| Matei et al., spatial EDMD, [2611.34976](https://arxiv.org/abs/2611.34976) | 2026 | 6 real wildfires | Own state times neighborhood average, 22 spatial filters, valid probabilities | baseline only | A (MSE 0.0703 vs 0.1262 CNN; overlap 0.374 vs 0.393) | full |
| Jin et al., tethered systems, [2606.29825](https://arxiv.org/abs/2606.29825) | 2026 | Tether, net | MPC with inputs at end nodes, size transfer | not found | B | full |
| Cheng et al., graph controllable embeddings, [2510.26344](https://arxiv.org/abs/2510.26344) | 2025 | Rope, robots, grids | Non-uniform neighbor weights, control on 100-150 nodes | promised | A | full |
| Zhang et al., safety-filtered distributed MPC, [2609.27463](https://arxiv.org/abs/2609.27463) | 2026 | 8-20 robots | Distributed MPC, collision guarantee (20/20 vs 1/20 runs) | not found | A | full |
| Dey, Marchetti, conformal certificates, [2610.28285](https://arxiv.org/abs/2610.28285) | 2026 | Consensus, 60 agents | Guaranteed time to agreement on switching graphs | not found | A | full |
| AK-DMPC, [AIMS Math.](https://www.aimspress.com/article/doi/10.3934/math.20261088) | 2026 | 3 tanks | Online subsystem models plus distributed MPC, stability proof | not found | B, T | full (summary) |
| Mustavee et al., traffic control, [2610.19442](https://arxiv.org/abs/2610.19442) | 2026 | One freeway | Bilinear ramp MPC; node-wise powers of density suffice here | not found | B | full |
| Yu et al., weak graph Koopman bilinear form, [2407.16779](https://arxiv.org/abs/2407.16779) | 2026 | Aircraft energy, 24 states | Weak-form training, bilinear input | not found | B | full |
| Micro-macro Koopman, [ICLR 2026](https://iclr.cc/virtual/2026/poster/10008214) | 2026 | NGSIM, HighD | Vehicle graph coupled to flow density | [yes](https://github.com/saltyfishxbr/MMCKM) | B | abstract |
| District heating MPC, [TCST](https://doi.org/10.1109/tcst.2026.3714045) | 2026 | Heating networks | Observables from topology and conservation, convex MPC | unknown | B | abstract |
| Economic MPC for microgrids, [TCE](https://doi.org/10.1109/tce.2026.3669368) | 2026 | Microgrids | Distributed economic MPC | unknown | C | abstract |
| Koopman NMPC for trains, [CoDIT](https://doi.org/10.1109/codit70676.2026.11630770) | 2026 | Train platoon | Distributed MPC over a communication graph | unknown | B | abstract |
| Graph-memory Koopman MPC, [IJMPC](https://doi.org/10.1142/s0129183127501610) | 2026 | 6 Rossler nodes | Graph features plus MPC (one-step error -63%) | unknown | B | abstract |
| GNN-Koopman space robot, [FASTA](https://doi.org/10.1109/fasta70174.2026.11549288) | 2026 | Dual-arm robot | MPC on a body graph | unknown | B | abstract |
| Graph-Koopman for switching microgrids, [EPSR](https://doi.org/10.1016/j.epsr.2026.113943) | 2026 | Microgrids | Control under topology switching | unknown | not seen | title only |
| Distributed fault detection in a swarm, [ASCC](https://doi.org/10.1109/ascc70886.2026.11701936) | 2026 | Quadrotors | Consensus on fault status | unknown | C | abstract |
| Directed graph DMD, [ATSIP](https://doi.org/10.1108/atsip-03-2026-0023) | 2026 | Rivers, real data | Directed graph Fourier filters | unknown | B | abstract |
| Time-delay graph DMD, [IEICE](https://doi.org/10.1587/transfun.2025eap1095) | 2025 | Rivers, real data | Graph filter bank with sparse coding | unknown | B | abstract |
| The same with inputs, [APSIPA](https://doi.org/10.1109/apsipaasc65261.2025.11249330) | 2025 | Tank model | Inputs in graph DMD | unknown | B | abstract |
| Graph Koopman autoencoder, [2511.06493](https://arxiv.org/abs/2511.06493) | 2026 | Traffic, sea temperature, UAV | Recovers missing nodes, changing graphs | not found | B (RMSE -5 to -52%) | full |
| The same for satellites, [2604.27478](https://arxiv.org/abs/2604.27478) | 2026 | Starlink simulation | Shell-wise hierarchy | not found | B | abstract |
| Connectivity of flying networks, [2511.01286](https://arxiv.org/abs/2511.01286) | 2025 | UAVs | Centralized and distributed variants | not found | C | abstract |
| KAIROS, [2610.02990](https://arxiv.org/abs/2610.02990) | 2026 | 9 dynamic graphs | Koopman residual as anomaly score (+13 AUC points on average) | not found | A | full |
| DMD-GNN, [2410.05593](https://arxiv.org/abs/2410.05593) | 2025 | Static graphs | DMD of feature propagation for classification and links | not found | A, off target | full |
| Interpreting temporal GNNs, [2410.13469](https://arxiv.org/abs/2410.13469) | 2024 | Temporal graphs | DMD and SINDy to explain other GNNs | not found | B | abstract |
| Hypergraph dynamics, [2510.09082](https://arxiv.org/abs/2510.09082) | 2025 | Social, supply chain | Dynamic hypergraph learning | not found | B (about 1%) | full |
| Critical transitions in networks, [ISWA](https://doi.org/10.1016/j.iswa.2025.200575) | 2025 | Traffic, grids | Forecast horizon collapse as a signal | unknown | C | abstract |
| Graph Mamba operator, [2606.09432](https://arxiv.org/abs/2606.09432) | 2026 | N-body, robots | State-dependent operator; beats compositional Koopman | not found | A | full |
| Morphology operator, [2608.20936](https://arxiv.org/abs/2608.20936) | 2026 | MuJoCo | Operator from known node parameters | not found | results not read | abstract |
| Final synchronization prediction, [TNNLS](https://doi.org/10.1109/tnnls.2025.3644299) | 2025 | Networked nonlinear agents | Final state from neighbor data only | unknown | B | abstract |
| The same with partial information, [TCSI](https://doi.org/10.1109/tcsi.2025.3587047) | 2025 | Multi-agent | Learns from local data | unknown | C | abstract |
| Distributed Koopman learning, [2509.20071](https://arxiv.org/abs/2509.20071), [2511.22368](https://arxiv.org/abs/2511.22368), [2412.07212](https://arxiv.org/abs/2412.07212), [2409.11586](https://arxiv.org/abs/2409.11586) | 2024-26 | Data split over agents | Consensus fit without sharing data | not found | B, centralized is better | full / abstract |
| Koopman and switching MPC for UAVs, [2511.17186](https://arxiv.org/abs/2511.17186) | 2025 | UAVs | Distributed switching MPC | not found | C | abstract |
| Multi-agent, multi-scale Koopman, [2506.15589](https://arxiv.org/abs/2506.15589) | 2025 | Games | Agents as terms of one operator | not found | C | abstract |
| Resilient formation, [TSMC](https://doi.org/10.1109/tsmc.2024.3445109) | 2024 | Mobile robots | Recovers signals lost in attacks | unknown | C | abstract |
| Network identification, [2412.18492](https://arxiv.org/abs/2412.18492) | 2025 | Random networks to 1,500 nodes (size from search result) | Topology plus node-specific dynamics with inputs | not found | A | full |
| DMD for coupled oscillators, [Nonlinear Dyn.](https://doi.org/10.1007/s11071-025-12146-4) | 2026 | Oscillators | Topology reconstruction in chaos | unknown | not seen | title only |
| Kuramoto meets Koopman, [2504.06248](https://arxiv.org/abs/2504.06248) | 2025 | Kuramoto | Conserved quantities from network motifs | yes (Zenodo) | T | abstract |
| Koopman and complex networks, [JPhys Complexity](https://doi.org/10.1088/2632-072x/ad9e60); graphons from data, [2507.18147](https://arxiv.org/abs/2507.18147) | 2024-26 | Random walks | Transfer operators on graphs and graphons | unknown | T | abstract |
| Temporal networks, [2509.03135](https://arxiv.org/abs/2509.03135) | 2026 | Sequences of adjacency matrices | DMD where the *graph* is the state | not found | B, synthetic | abstract |
| Group-convolutional EDMD, [2411.00905](https://arxiv.org/abs/2411.00905); dislocations, [JCP](https://doi.org/10.1016/j.jcp.2026.115107) | 2025-26 | Symmetric systems, crystals | Fast equivariant EDMD | unknown | B, T | abstract |
| Subsystem models with distributed estimation, [2404.06746](https://arxiv.org/abs/2404.06746) | 2024 | 4 reactors, soil | Distributed moving-horizon estimation | data in supplement | B | full |
| Modular bilinear microgrids, [2205.03214](https://arxiv.org/abs/2205.03214) | 2024 | Microgrid | Bilinear in neighbor signals, reusable device models | not found | B | full |
| Koopman plus graph convolution, highways, [CSF](https://doi.org/10.1016/j.chaos.2024.115437); PM2.5, [IJGIS](https://doi.org/10.1080/13658816.2024.2408749), [CUS](https://doi.org/10.1007/s43762-026-00250-z) | 2024-26 | Real sensor data | Forecast accuracy only | unknown | B | abstract |
| Koopman graph Mamba, [Vehicles](https://doi.org/10.3390/vehicles7040129); finance, [ICASSP](https://doi.org/10.1109/icassp55912.2026.11461257) | 2025-26 | Traffic, stocks | Selective state-space layers | partly | C | abstract |
| Reprojection, [2506.17817](https://arxiv.org/abs/2506.17817) | 2025-26 | Low-dimensional | Keeps lifted forecasts consistent | not found | B, T | full |
| Mukherjee et al., distributed geometric Koopman, [PMLR 198](https://proceedings.mlr.press/v198/mukherjee22a.html) | 2022 | Rope, oscillators, IEEE 68 | Area-specific, graph-sparse matrices | announced | A | full |
| Koopman message passing, [2305.09060](https://arxiv.org/abs/2305.09060) | 2023 | 5 network dynamics | Edge functions, per-node embeddings (one fixed graph) | not found | A, no transfer | full |
| GNN against Koopman for grids, [2202.08065](https://arxiv.org/abs/2202.08065) | 2022 | IEEE 68 | GNN is most accurate; robust DMD ignores the graph, varies less between cases, trains in 5 s instead of 50 min | yes (PNNL) | A | full |
| Grid voltage MPC, [2206.01272](https://arxiv.org/abs/2206.01272) | 2023 | IEEE 39 | MPC with inputs at buses, 35 times faster | not found | B | full |
| Microgrid voltage control, [2208.13682](https://arxiv.org/abs/2208.13682) | 2022 | 14-node grid | Distributed MPC | not found | B | full |
| Interconnected systems, [Actuators](https://doi.org/10.3390/act11060151) | 2022 | 2-3 subsystems | Decentralized MPC with neighbor terms | unknown | C | full (summary) |
| Sparsity structures, [2112.10887](https://arxiv.org/abs/2112.10887) | 2022 | Duffing | EDMD per subsystem | not found | C, T | full |
| Li et al., compositional Koopman, [1910.08264](https://arxiv.org/abs/1910.08264) | 2020 | Rope, soft robots | Relation-typed blocks, per-object inputs, closed-form fit | [yes, MIT](https://github.com/YunzhuLi/CompositionalKoopmanOperators) | A | full |
| Network DMDc, [1709.02883](https://arxiv.org/abs/1709.02883) | 2017 | Interconnected control | DMDc per subsystem | not found | C | abstract |
| Related, not Koopman: heterogeneous graph ODE, [2604.24210](https://arxiv.org/abs/2604.24210) | 2026 | IEEE 9 | Node and edge embeddings, node inputs | not found | B | full |
