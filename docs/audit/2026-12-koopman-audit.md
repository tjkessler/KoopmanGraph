# KoopmanGraph audit, December 2026

Audited at commit `7a49e59` (0.16.0 plus unreleased changes). Run
`python docs/audit/repro_findings.py` to print the findings marked **[R]** (about
20 seconds on a laptop CPU). At that commit it shows the defects; afterwards it
shows the corrected values.

## 0. Status after the fixes

Sections 1 to 9 describe the library **as audited** and are kept as a record.
Everything below was fixed in the same change set unless marked open. Each fix has
a test, most of them in `tests/known_answers/`.

| Finding | Status | After |
|---|---|---|
| F1 default loss | Fixed | README example, 29 steps: 29.4 → 0.10 after 20 epochs (hold-last 0.88). Known spectrum recovered to 0.002 |
| F2 encoder bottleneck | Fixed | R² 0.37 → 1.00. Also hypergraph, simplicial, sheaf, and cell encoders |
| F3 real-spectrum stable modes | Fixed | New `"stable"` mode; the old modes remain and say what they cannot do |
| F4 silent eigenvalue penalty | Fixed | Exact at any size for graph operators; others warn |
| F5 diagnostics | Fixed | 0 of 80 noise modes trusted; invariance is a principal angle |
| F6 control and uncertainty | Fixed | MPC tracks 1.00; adaptive coverage 0.90; observer error 1.96 → 0.05 |
| F7 per-node default | Documented | Still the default; the README explains when to use `koopman="graph"` |
| F8 snapshot-by-snapshot training | Mostly fixed | About 3× faster on CPU for fixed graphs, windows included; delay models and controls still run snapshot by snapshot |
| README traffic claim, leakage, outage | Fixed | Claim withdrawn and the text guarded by a test |
| Closed-form graph operator | Added | `GraphDMDBaseline` and `fit(identification=...)` |

Four further defects turned up while fixing these, all worse than most of the
originals:

- **A validation set froze the operator.** `K` was cached by parameter version
  only. A validation pass cached it without a graph, the next step reused it, and
  every non-dense operator stopped learning after one step. The README's traffic
  model was trained this way.
- **Continuous graph models predicted with old weights** after `fit`,
  `restore_best_weights`, or loading.
- **`DiffusionConv` used the wrong graph** when a new edge tensor reused a freed
  address: 168 of 200 random graphs in a probe.
- **Sheaf training diverged**, and `residual=True` had no effect on layers that
  change width.

A second round followed: two reviewers who had not seen this report examined the new
code and the modules the first round skipped. The defects they confirmed, all fixed
unless marked open:

| Found in round two | Effect before the fix |
|---|---|
| Distributed training | Gradients were never averaged. Extra processes did nothing |
| `koopman="hodge"`, orbit ties, one-way edges | Spectra and inverses described a different operator than the forward step |
| Hypergraph filter cache | 16 to 19 of 20 forecasts used another graph's filter in a loop over temporary graphs |
| Assembled-matrix caches | Stale after `param.data` writes, `vector_to_parameters`, or `functional_call` |
| Windows with no observed reading | Turned the model into NaN (METR-LA has such an outage) |
| `inverse_advance` of continuous graph operators in distributed mode | Stepped forward |
| GPU use | `predict` and `evaluate` failed after `fit(device=...)`; continuous models failed on Apple GPUs |
| HGT and geometric encoders | Explained 3% and 80% of node-signal variance (now 99%) |
| `GraphDMDBaseline` | Used masked lags; error depended on channel units |
| Hierarchical models | Coarse rows stood for different nodes at consecutive steps; forecasts were worse than predicting zero |
| Constraint decoders | Passed no gradient, so they could not learn |
| `NeighborWindowSampler` | Truncated neighborhoods biased the neighbor coupling by 20 to 50% |
| `export_inference_module` | Ignored edge weights (58% error on a weighted graph) |
| `GraphKoopmanEnv`, sparse topology head, SIR for `beta > 1`, wake builder, stiff reactions | Wrong topology, random forecasts, broken conservation, 15% amplitude error, NaN |

Still open, none of them silent:

- Lightning and Ray are not installed here, so the changed Fabric and Ray Train
  adapters were not run at all; CI covers them with one process. CUDA and the
  E(3)-equivariant encoder were not run either.
- Delay-embedding models and sampled subgraphs train one snapshot at a time, so they
  are slower than the batched path.
- On linear, epidemic, and traffic data, `GraphDMDBaseline` matches or beats the neural
  model. The library now says so and ships that baseline, but a case where the learned
  encoder clearly wins is still missing.
- `KoopmanGraph` remains broad. Modules outside the core have known-answer tests now,
  but few users have exercised them.

One expectation did not hold: with a learned encoder, closed-form operator updates
were **not** more accurate than gradient training. The advantage of least squares is
with a fixed dictionary.

## 1. Verdict

The engineering is sound: 3,515 tests pass, and the networked operator algebra
is exact to machine precision. The problem is what sits on top of it. The default
training objective does not learn a Koopman operator, the default encoder cannot
pass a node signal through, and several diagnostics that are meant to catch this
report success on noise. The tests miss these because most of them check shapes,
guards and identity-map cases, not recovery of a known answer.

The strongest opportunity is also the least developed. A graph-tied operator
`[K_self, K_nbr]` can be fitted in closed form from a handful of snapshots and
applied unchanged to a different graph. No flat Koopman library can do that, and
`fit(identification=...)` does not support it yet.

## 2. Priorities

| # | Change | Why | Effort |
|---|---|---|---|
| 1 | Make the default objective a Koopman objective | Default training gives arbitrary eigenvalues and divergent rollouts | Small |
| 2 | Give the default encoder and decoder a self/skip path | The GCN pair recovers R² 0.37 of a random node signal; GraphSAGE 1.00 | Small |
| 3 | Fix the trust diagnostics (F5) | They certify noise | Small to medium |
| 4 | Fix MPC offset, EKF innovation, adaptive conformal, RLS, Laplace (F6) | Silent wrong answers | Small each |
| 5 | Add a stable parameterization that allows oscillation | All certified modes force real eigenvalues | Small |
| 6 | Closed-form fit for the graph operator inside `fit` | Data efficiency, zero-shot transfer | Medium |
| 7 | Replace the README benchmark claim with an executed, multi-seed protocol | See section 5 | Medium |
| 8 | Freeze scope and add known-answer tests | 119k source lines; core defects went unseen | Ongoing |

## 3. Core modelling findings

### F1. The default loss does not identify a Koopman operator [R]

`LossWeights()` is `reconstruction=1` and zero elsewhere
(`training/history.py:76`). That term is the one-step prediction error
`dec(K enc(x_t))` against `x_{t+1}` (`training/pair_objectives.py`), not a
reconstruction. There is no `dec(enc(x)) ≈ x` term anywhere in `LossWeights`, and
nothing asks `enc(x_{t+1}) ≈ K enc(x_t)` by default.

Two consequences:

- **The spectrum is arbitrary.** Rescale the latents by any invertible `S` and
  absorb it in `K`: every one-step prediction is unchanged and every eigenvalue
  moves. On the trained README model, `rho(K)` goes from 1.115 to 2.230 with a
  prediction change of exactly 0.
- **Rollouts diverge.** `predict` applies `K` repeatedly, which was never trained.

README quickstart, same model, seed and 20 epochs:

| Loss | One-step MSE | 29-step MSE on the training sequence |
|---|---|---|
| Default | 0.0083 | 29.4 |
| Plus `forward=1, rollout=1` | 0.0166 | 0.0126 |
| Hold-last baseline | – | 0.880 |

More training makes the default worse: at 2,000 epochs one-step error falls to
5e-4 while the 29-step error reaches 1e18. In fairness, at the 5 steps the README
prints, the default does beat hold-last (0.27 against 0.62).

On a networked linear system with a known spectrum (8 nodes, GraphSAGE,
`koopman="graph"`, 3 seeds), the mean distance from each true eigenvalue to the
nearest learned one is 0.23–0.28 with the default loss and 0.002–0.003 with
forward and rollout terms.

This is a known failure. Time-lagged autoencoders, which this objective is, learn
a mixture of slow and high-variance modes [1].

**Fix.** Default to `prediction + autoencoding + forward + short rollout`. Add an
`autoencoding` weight, and rename `reconstruction` to `prediction` with a
deprecated alias. Normalize the forward term by latent variance so it cannot be
reduced by shrinking the latents. Make `spectrum()` warn if the model was trained
with `forward == rollout == 0`.

### F2. The default encoder/decoder is a low-pass bottleneck [R]

`GNNEncoder` and `GNNDecoder` are plain two-layer GCNs with no root weight, skip
or state-inclusive channel. GCN layers are low-pass graph filters [2], and
encode plus decode applies four. On a 20-node ring, 40% of graph modes are
attenuated by more than 100×.

| Pair | Held-out R², ring | Held-out R², 50-node random graph |
|---|---|---|
| GCN (default) | 0.38 | 0.17 |
| GAT | 0.46 | 0.28 |
| GraphSAGE | 1.00 | 1.00 |
| DiffConv | 1.00 | 1.00 |

In the known-spectrum test, GCN stalls at a one-step MSE of 0.08 under either
loss; GraphSAGE reaches 1e-4. Smooth signals hide this; sharp per-node signals
such as faults, incidents or species concentrations will not.

**Fix.** Add a root weight or residual to the default pair, or concatenate `x`
into the latent. A state-inclusive lift also makes the decoder linear and exact,
which MPC and the observer need.

### F3. Every certified-stable mode forbids oscillation [R]

`schur` uses a real triangular factor, and `lyapunov` and `dissipative` are
symmetric, so all eigenvalues are real. The continuous versions share this. The
quickstart recommends these modes for "200+ step rollouts".

| Mode | Relative error on a damped rotation (`|λ|`=0.98) |
|---|---|
| dense | 0.000 |
| schur | 0.335 |
| lyapunov, dissipative | 0.479 |

The `schur` docstring says "forces real eigenvalues"; the limitations page and the
quickstart table do not. Oscillation is the main reason to use Koopman methods on
grids, wakes and traffic.

**Fix.** Add the unconstrained parameterization of Fan et al. [3]:
`A = 2 (M11 + M22 + R − Rᵀ)⁻¹ M21` with `M = LLᵀ + εI`. The paper claims it covers
all Schur-stable matrices. In my test it fitted the rotation above to 1e-4 and
stayed inside the unit disk for 300 random draws.

Per-factor certificates also do not bound the network: `schur` factors at 0.995
gave `rho(K_eff) = 1.99`. The docs disclose this. A graph-level version is
available because the Kronecker pencil reduces stability to `B(μ) = K_self + μ
K_nbr` over the adjacency eigenvalues.

### F4. The eigenvalue penalty silently switches off [R]

Above `N·d = 4096`, `EigenvalueRegularizationLoss` returns 0 with no warning
(`losses/regularization.py:23`). METR-LA at `d=64` is 13,248. An operator with
`rho(K_eff) = 1.68` gets penalty 0.0000. The exact Kronecker spectrum for the same
operator takes 3.6 s with eigenvectors, and much less with batched `eigvals`.

**Fix.** Use the Kronecker pencil when eligible, and warn when the penalty is
skipped.

### F7. The per-node default limits what the spectrum can say

`koopman=None` gives `I_N ⊗ K`: `d` eigenvalues repeated `N` times. Network modes
exist only if the encoder happens to build them. In the known-spectrum test the
per-node operator had about 20× the eigenvalue error of the graph operator (0.046
against 0.002, one seed). It is a reasonable forecasting default but a poor one for the
"topology-aware spectral analysis" the README leads with. Consider
`koopman="graph"` as the default, or say so beside `spectrum()`.

### F8. Training runs one snapshot at a time

`fit` encodes and decodes snapshot by snapshot in Python. Encoding time as a batch
dimension gives the same loss 3.6–4.4× faster on CPU (207 nodes, 72–288 steps).
GPU gains should be larger, but I did not measure them. Also, `window_length=None`
means one optimizer step per epoch, so the default `epochs=100` is 100 steps.

## 4. Diagnostics, control and uncertainty

### F5. Trust diagnostics that certify the wrong thing [R]

| | Where | Defect | Evidence |
|---|---|---|---|
| a | `metrics.py:386`, `training/callbacks.py:317` | ResDMD on the flattened `N·d` state. With pairs ≤ `N·d` the fit is exact, so residuals are 0 | White noise, `N·d=80`, T=31: 80/80 modes trusted. T=400: 0/80 |
| b | `identification/invariance.py:263` | Projects `Kψ` onto the span of the encodings in `R^d`, which is all of `R^d` | Leakage 1e-16 for random `K`, and for a dictionary with a 28% residual |
| c | `analysis/residuals.py:295` | Continuous graph models return generator eigenvalues, used as step multipliers | Residual 1.0–1.8 on the model's own trajectory; truth is 0 |
| d | `analysis/dispersion.py:76` | Pairs sorted raw-adjacency eigenvalues with magnitude-sorted growth rates | Top wavenumber gets −4.12; truth −0.11 |
| e | `analysis/lmi.py:62` | Solves for `Kᵀ`, so the returned `P` is not a certificate for `K` | max eig(`KᵀPK − P`) = +372 |
| f | `analysis/similarity.py:59` | The "wasserstein" distance uses magnitudes only | Rotations of 0.1 and 2.5 rad are at distance 1e-16 |

Fixes: for (a), refuse when pairs ≤ rank, compress by SVD and score on held-out
data; for (b), use the sine of the largest principal angle between `span Ψ(X)` and
`span Ψ(Y)`, which is the closed form for invariance proximity [4].

### F6. Control, estimation and UQ defects

| | Where | Defect | Evidence |
|---|---|---|---|
| a [R] | `mpc/qp.py:206,276` | Drops the decoder's offset, using `y ≈ Cx` | Exact model, reference 1.0: settles at 3.00 |
| b [R] | `adaptation/observer.py:343` | Innovation is `y − Hx`, not `y − decode(x)` | Latent RMSE 1.96 against 0.048 |
| c [R] | `uq/conformal.py:815` | "Adaptive (ACI)" steps a quantile from 0 in data units, then freezes | Coverage 0.07 / 0.29 / 0.71 at 20 / 100 / 500 calibration sets; target 0.90 |
| d [R] | `adaptation/rls.py:490` | Forgets once per node, not per snapshot | At N=100 a factor of 0.99 remembers about 1.6 snapshots; `K` is non-finite at step 34 with synchronized nodes |
| e | `uq/bayesian.py:639` | Uses squared residual gradients as curvature, so better fits give wider posteriors | Noise-free data returns the prior variance |
| f | `mpc/controller.py:495` | Bilinear MPC freezes `A(u)` and omits the state term in `B` | Returns the opposite bound from the optimum |
| g | `operators/mixture.py:141`, `switched.py:194` | Per-mode bounds are reported for the combined system | Bound 0.87, actual `rho` 1.73 |
| h | `operators/switched.py:167` | A plain `fit` trains only mode 0 | Mode 1 and the gate do not move |

ACI [5] updates the miscoverage level online against observed errors; this code
does neither. Offset-free Koopman MPC [6] handles (a) and model mismatch together.
I confirmed (e) by reading the code; (f) to (h) rest on the control auditor's runs.

### Smaller confirmed defects

Found by the spectral and control auditors, each with a known-answer probe:

- `baselines/base.py:326`: truncated FBDMD inverts a rank-deficient matrix
  (`rho` ≈ 1e5).
- `baselines/base.py:492`: "optDMD" is not variable projection. At noise 0.1 its
  eigenvalue error is 0.041; true variable projection gives 0.001 [7].
- `baselines/transfer_operator.py:161`: unvisited Ulam cells add a false slow mode
  (0.898 where the truth is 0.5).
- `baselines/vamp2.py:48`: an absolute ridge makes VAMP-2 scale-dependent. Features
  scaled by 1e-3 score 0.26 instead of 4.0. This also biases the `vamp2` loss.
- `analysis/causal.py:67`: the Granger score omits the target's own past.
- `identification/rank.py:459`: `resdmd_elbow` picks rank 1 when the truth is 4.
- `identification/solvers.py:185`: TLS has no rank truncation (false λ = −5.3).
- `baselines/edmd.py:543`: no constant observable, so an affine map's fixed point
  cannot be recovered.
- `uq/conformal.py:914`: neighbor smoothing breaks coverage (0.20 to 0.81 against
  0.90).
- `mpc/qp.py:274`: a hard constraint at stage 0 makes recovery infeasible.
- `operators/stochastic.py`: learned process noise collapses under `fit`, because
  there is no likelihood term.

## 5. Evaluation validity

**The README's METR-LA claim does not hold up.** It says GraphKoopman "leads"
STGCN, DCRNN and Graph WaveNet (0.6551 against 0.7076, 1.0754 and 0.9036). The run
uses one day of data (288 steps, 59 of them test) and one seed. Its "40 epochs" for
the GNN baselines are 40 optimizer steps in total.

Aggregate RMSE at horizons 3, 6 and 12, same split and same evaluator:

| Model | RMSE | Note |
|---|---|---|
| Predict zero | 0.834 | Beats the README's DCRNN and Graph WaveNet |
| Hold-last | 0.758 | Also beats both |
| Damped persistence | 0.665 | One fitted scalar per horizon, no graph |
| Shared linear filter `a·x + b·Âx` | 0.642 | Two coefficients per horizon |
| GraphKoopman, README seed | 0.655 | Second best of 10 seeds |
| GraphKoopman, 10-seed mean | 0.680 | Range 0.648–0.717 |
| STGCN, mini-batches, 5-seed mean | 0.637 | 520 steps instead of 40 |
| DCRNN, mini-batches, 5-seed mean | 0.657 | 520 steps instead of 40 |
| Graph WaveNet, mini-batches, 2 seeds | 0.656, 0.671 | 520 steps instead of 40 |

With ordinary mini-batch training the baselines match or beat GraphKoopman, and the
two-coefficient filter beats it. On MAE, hold-last beats GraphKoopman in all 10
seeds. GraphKoopman did not improve when also given mini-batches (0.666, one seed).
On the PEMS-BAY sample, hold-last (0.595) and a one-lag linear model (0.536) both
beat GraphKoopman (0.627–0.649 over 3 seeds).

The caption discloses "unequal budgets", but "leads" is still the wrong word.
`test_docs.py:554` and `test_example_honesty.py:13` pin these numbers, so CI
currently enforces the claim. I ran the first three baselines; the evaluation
auditor ran the linear filter and the seed and budget sweeps.

**The cached day contains a sensor outage.** All 207 sensors are frozen from 04:20
to 08:30 and from 15:10 to 15:55: 59 of the 201 training steps, including the
morning peak. The fill step discards the mask. The auditor also found that notebook
42's test window lies wholly inside the outage, where hold-last has an error of
exactly 0.

**Normalization leaks.** `normalize_speeds` (`datasets/metr_la.py:311`) z-scores
each sensor over the whole cached series, test window included. Per-sensor means
over all 288 steps are zero to 1e-5; over the training steps they reach 0.40. The
cache does not store the means and scales, so errors cannot be reported in mph. The
auditor's refit with training-only statistics moved GraphKoopman from 0.655 to 0.720
(seed 0). The PEMS and contact-epidemic loaders use the same pattern.

**The protocol is not the standard one.** Published METR-LA results use about four
months of data, 12 input steps, masked metrics in mph and several seeds. The numbers
here are not comparable with any paper. The code cannot run that protocol yet either:
GNN `predict` takes one frame, not a 12-step history.

**The benchmark manifests are not benchmarks.** `benchmarks/v0.15` and `v0.16` are
hash and identity checks with `executed=False`. The docs say so, but no performance
or topology-transfer claim in the repository rests on an executed run.

**Fix.** Remove the figure and the word "leads" now, along with the two test pins.
Fit normalization on the training split, store the scales, keep the missing-data
mask and replace the cached day. Then build a real harness on PEMS07: the full raw
data (28,224 × 883) is already in the repository. The auditor's reference there, an
AR(12) model with a time-of-week mean, scores MAE 22.75 averaged over 12 steps. Use
at least five seeds and always list hold-last and a linear model. For headline
claims, choose problems where a linear operator should help, such as unseen graphs,
long horizons and few snapshots, rather than traffic leaderboards.

## 6. What checked out

- Splits are chronological, windows stay inside a split, and reaction data splits by
  trajectory.
- `GraphKoopmanOperator`: step, dense form and Kronecker spectrum agree to 1e-14 for
  all three adjacency modes and filter degrees 1 and 3; the inverse agrees at
  degree 1.
- Continuous operators: the zero-order-hold step matches RK4 to 1e-14.
- Row-stochastic, doubly stochastic and symplectic constraints hold.
- The `resdmd` formula and eigenvector side are right; only its use on short data is
  wrong. gEDMD, mpEDMD, Hankel DMD, HAVOK and `sparse_factors` are correct.
- Kalman filtering in `latent_encode` mode, split conformal, CRPS and energy scores,
  and QP matrices without a decoder offset are correct.
- Tests: 3,515 passed, 63 skipped, 1 failed. The failure is a console-script lookup
  in my environment, not a code defect.

## 7. Literature and what it implies

**Graph Koopman models.** Distributed geometric Koopman [8] and modular EDMD [9]
learn local operators tied to topology. Modular EDMD makes each node's operator
*bilinear* in its neighbors' states and claims adaptation to topology changes
without retraining. `K_nbr` here is linear in neighbor latents, so multiplicative
coupling such as Kuramoto or SIR must be built entirely by the encoder. That is the
most valuable missing operator. The library cites [9] but only for polynomial filters.

**Direct competitors.** GKAE [10] pools the graph to a single embedding with one
global `K`, and includes an autoencoding term. It reports METR-LA 60-minute RMSE
8.31 against 8.42 for DCRNN (read through a summary; check before citing). wGKBF
[11] uses a weak form with bilinear control for noisy, stiff networked systems.
Neither is cited.

**Learning invariant subspaces.** DPNets [12] and the encoder-only contrastive
objective [13] avoid the time-lagged autoencoder problem and need no decoder; the
operator comes from covariances afterwards. The existing `vamp2` loss flattens the
graph. A node-pooled version would fit this library well.

**Verification.** Colbrook et al. [14, 15] set out when Koopman spectra can be
learned at all, and make residuals on adequate data the standard check. F5a is the
gap.

**Limits to document.** A continuous finite-dimensional linear embedding of a system
with several limit sets must merge them, under mild conditions [16]. Epidemic
thresholds, grid instability and bistable chemistry are such systems. Point those
users to switched operators (after F6h) and say why.

**Reaction networks.** Spectral Koopman methods for stochastic networks [17] are the
closest work to the 0.16 datasets. I found no published graph-neural Koopman model
of stiff mass-action kinetics, so that direction still looks open.

## 8. Roadmap

**0.17: make the defaults trustworthy.** F1 to F6, plus a `tests/known_answers/`
suite built from `repro_findings.py`. This changes numerical defaults, so give it a
migration note and rerun the notebooks. Nothing else in this release.

**0.18: make the graph operator the headline.**

1. Closed-form `[K_self, K_nbr]` in `fit(identification=...)`. Regress `Z_{t+1}` on
   `[Z_t, ÂZ_t]`, pooled over nodes and time. `sparse_factors.py` already builds
   this design matrix. In a probe with 2% noise, 5 snapshots of a 20-node linear
   network gave 5e-4 relative 19-step error on new initial conditions, and the same
   on an unseen 40-node graph. Flat DMD on the same data scored about 1.0. That was
   a matched linear system, so treat it as an upper bound.
2. A stable graph parameterization over the Kronecker pencil.
3. A bilinear neighbor operator after [9], tested on Kuramoto and SIR.
4. Time-batched training.

**0.19: evidence.** Execute the v0.15 and v0.16 manifests, which are identity checks
today. Report topology transfer with seeds, and add standard traffic protocols.

**Scope.** The package has 119,139 source lines, 45% of them docstrings (about 500
are placeholders such as "Function result"), 42 constructor parameters and 33 `fit`
parameters. The defects cluster in the breadth: control, UQ, adaptation and
baselines. Mark those modules experimental until each has a known-answer test, and
delegate classical DMD to PyDMD and kooplearn.

**Paper.** `paper.md` calls the one-step term reconstruction and says the library
"learns a finite-dimensional Koopman-invariant subspace". With default settings that
is not true today. Fix F1 before submitting.

## 9. Method and limits

I read the operator, loss, training, inference and spectrum code, ran the test
suite and wrote known-answer probes. Three independent auditors covered spectral
analysis and baselines, control and UQ, and evaluation; I re-ran the headline
findings myself. Not covered: distributed training, serialization, the CLI, sheaf,
cell and equivariant modules, and hierarchical models. No GPU runs. Literature
claims come from abstracts and selected sections, not full proofs.

## References

1. Chen, Sidky, Ferguson (2019). Time-lagged autoencoders. [arXiv:1906.00325](https://arxiv.org/abs/1906.00325)
2. NT, Maehara (2019). All we have is low-pass filters. [arXiv:1905.09550](https://arxiv.org/abs/1905.09550)
3. Fan et al. (2024). Learning stable Koopman embeddings for identification and control. [arXiv:2401.08153](https://arxiv.org/abs/2401.08153)
4. Haseli, Cortés. Invariance proximity. [arXiv:2311.13033](https://arxiv.org/abs/2311.13033)
5. Gibbs, Candès (2021). Adaptive conformal inference. [arXiv:2106.00170](https://arxiv.org/abs/2106.00170)
6. Schimperna, Bold, Worthmann (2025). Offset-free nonlinear MPC with Koopman surrogates. [arXiv:2504.10954](https://arxiv.org/abs/2504.10954)
7. Askham, Kutz (2017). Optimized DMD. [arXiv:1704.02343](https://arxiv.org/abs/1704.02343); Sashidhar, Kutz (2021). BOP-DMD. [arXiv:2107.10878](https://arxiv.org/abs/2107.10878)
8. Mukherjee et al. (2022). Distributed geometric Koopman operator. [PMLR 198](https://proceedings.mlr.press/v198/mukherjee22a.html)
9. Guo, Schaller, Worthmann, Streif (2024). Modularized Koopman approximation. [arXiv:2408.12277](https://arxiv.org/abs/2408.12277)
10. Krishnan, Choi, Park (2025). Learning time-varying graph signals via Koopman. [arXiv:2511.06493](https://arxiv.org/abs/2511.06493)
11. Yu, Huang, Park, Pangborn (2024). Weak form and graph neural networks. [arXiv:2407.16779](https://arxiv.org/abs/2407.16779)
12. Kostic et al. (2024). DPNets. [arXiv:2307.09912](https://arxiv.org/abs/2307.09912)
13. Turri et al. (2025). Self-supervised evolution operator learning. [arXiv:2505.18671](https://arxiv.org/abs/2505.18671)
14. Colbrook, Mezić, Stepanenko (2024). Limits and powers of Koopman learning. [arXiv:2407.06312](https://arxiv.org/abs/2407.06312)
15. Colbrook, Drmač, Horning (2025). An introductory guide to Koopman learning. [arXiv:2510.22002](https://arxiv.org/abs/2510.22002)
16. Liu, Ozay, Sontag (2023). Immersions for systems with multiple limit sets. [arXiv:2312.17045](https://arxiv.org/abs/2312.17045)
17. Gupta, Khammash (2025). Spectral Koopman approximation for stochastic reaction networks. [arXiv:2511.23114](https://arxiv.org/abs/2511.23114)
