# Round 2: does an existing open tool already do F1, F2, F3, F4, F5, F8, F9, F16?

Checked 2026-12-23. "Read source" = I read the named file in the repository, not only the documentation.
I installed nothing, so **no third-party package was run**, except statsmodels 0.14.2, which was already on the machine.
Own checks are in `round2/landscape/checks/`.

## Answer

| | Exists elsewhere? | How good | Do |
|---|---|---|---|
| F1 rates, integral form | Yes: PySINDy weak form on reshaped data | As accurate as our integral form in my check | **Build small**, as an option of `GraphDMDBaseline`, not as a new model family |
| F2 pairwise terms | Fit: yes, PySINDy plus about 20 user lines. Modes, masks, hub check: no | Good fit; the graph part is left to the user | **Recipe first; then build narrow** (few terms, no term search) |
| F3 node inputs | R only (GNARX), scalar nodes | Good, for statisticians | **Build** (small) |
| F4 seasonal profile | Yes, many tools, all per series | Better than anything we would write | **Small transform + recipe.** No holidays, no trend |
| F5 fit report | Errors: statsmodels, linearmodels. Nothing for modes of an unseen graph | Works today through an existing public function | **Export the regression table + recipe; build** intervals on modes and the growth check |
| F8 modal report | Damping and response: python-control. Measured structures: pyOMA2. Known equations: NetworkDynamics.jl | Very good, each in its own setting | **Export matrices + build three columns.** Skip source location |
| F9 EM / Kalman | R package MARSS has this exact model class. Python: no | Correct; built for small systems | **Skip now**, fix F12, measure again |
| F16 stable on every graph | No, only for one fixed system | n/a | **Build**: move the existing benchmark code into the library |

**One small thing serves F1, F2, F5 and F10:** a public, labelled regression table (`model.regression_table(data)` with target,
own terms, neighbour terms, inputs, node, time, recording). It opens statsmodels, linearmodels, scikit-learn and PySINDy at once, with no new
dependency. `identification.graph_regression` (`identification/graph_operator.py:203`) already returns the rows; only names and row labels are missing.

**Two corrections to round 1**
1. "No Python counterpart of GNAR" (reports B and F) is wrong. [GNAR-Python](https://github.com/henrypalasciano/GNAR-Python) exists (details under F3).
   It is not on PyPI, which is why a PyPI search misses it.
2. Noise-robust rates are not a gap by themselves. PySINDy's weak form does it, once the data are reshaped.

---

## PySINDy: what a user can do today

Version 2.1.0 (January 2026), MIT, 1,941 stars; last commit on `main` 2026-03-24. Read source: `_core.py`, `_weak.py`, feature libraries, optimizers.

**One shared law for all nodes: yes.** Pass every node as a trajectory and the neighbour sums as control inputs.

```python
def nbr(X, W):                                   # X (T,N,d); W[i,j] = weight of j in the sum at node i
    D = X[:, None] - X[:, :, None]               # x_j - x_i
    return np.concatenate([np.einsum("ij,tijd->tid", W, g(D)) for g in (lambda d: d, lambda d: d**3)], -1)

x = [X[:, i] for X, W in runs for i in range(X.shape[1])]                       # d = 2 states per node
u = [U[:, i] for X, W in runs for U in [nbr(X, W)] for i in range(X.shape[1])]
terms = ps.GeneralizedLibrary([ps.PolynomialLibrary(3), ps.IdentityLibrary()], inputs_per_library=[[0, 1], [2, 3, 4, 5]])
weak = ps.WeakPDELibrary(function_library=terms, spatiotemporal_grid=t, K=200)  # leave out for finite differences
law = ps.SINDy(feature_library=weak, optimizer=ps.STLSQ(0.02)).fit(x, t=t, u=u); law.print()

# another graph: nodes are samples, so any N works; the user writes the integrator call
C = law.coefficients()                           # the weak model's own predict() returns integrals, not rates
rhs = lambda t, y: (terms.transform(np.hstack([Y := y.reshape(-1, 2), nbr(Y[None], W_new)[0]])) @ C.T).ravel()
```

This is written from the source of version 2.1.0 and **not run with PySINDy**. I tested the reshaping, the weak-form weights and the transfer step with a NumPy stand-in on
tutorial 57 (8 training grids of 36 nodes; unseen grid of 324 nodes; 75 steps; exact start; one draw), relative squared error:

| Reading noise | Centred differences (PySINDy default) | Weak form, window of 8 steps |
|---|---|---|
| 0 | 0.014 | 0.00001 |
| 0.01 | 0.016 | 0.00003 |
| 0.03 | 0.041 | 0.0006 |

Mode errors on the same grid, median of 5 draws, against the orchestrator's integral form (`weak_vs_integral2.py`):

| Noise | Centred differences: frequency / damping | Integral, 4 steps | Weak, 4 steps (PySINDy default width) | Weak, 8 steps |
|---|---|---|---|---|
| 0 | -3.0% / -7.7% | -0.1% / 0.0% | -0.1% / 0.0% | -0.1% / 0.0% |
| 0.03 | -4.8% / -12.8% | -0.8% / -2.7% | -0.9% / -3.6% | -0.6% / -2.9% |
| 0.1 | -20% / -31% | -7.4% / -20% | -7.7% / -24% | -5.7% / -18% |

So our integral form is no better than the released weak form. Neither survives noise 0.1: noise in the regressors, not only in the derivative, still biases the fit.

| Wanted | In PySINDy? |
|---|---|
| Several recordings, inputs, node constants | Yes. The released weak library takes one time grid, so all recordings need the same times |
| Sparsity, constraints, ensembles, Bayesian selection | Yes, better than we would build. But bagging draws single rows, so with this recipe it ignores that nodes share a time step |
| Uneven time steps | Yes with differences. Weak form: a user grid is accepted; I did not test it |
| Missing readings | **No.** `drop_nan_samples` drops a row only if *all* its values are NaN; partly missing rows reach a check that rejects NaN. The user must cut recordings at gaps |
| Graph, hops, direction, hub check, unseen graph | **No concept of a graph.** Works only through user code |
| Simulation on a graph | **No.** `simulate` integrates one node with given inputs, so neighbours do not respond |
| Modes, stability on a graph | **No** |
| Standard errors | No (posterior samples in the slow `SBR` option only) |

Traps for whoever writes the recipe:
- On `main` the new `WeakSINDy.fit` checks `u` and then **never uses it** (read source: `_weak.py`, `fit`). The recipe therefore fits version 2.1.0 only. Test it before
  publishing; workaround: pass the neighbour sums as extra states and ignore their equations.
- Several `WeakPDELibrary` objects in one `GeneralizedLibrary` draw their own random windows, while the target uses the first one's. Use one weak library around the terms, as above.
- A user asked for exactly this in [issue 507](https://github.com/dynamicslab/pysindy/issues/507) (20 stations, adjacency matrix). The answer did not contain the recipe. A docs page would be found.

**Bridge or own code?** Both, split along the graph. Leave term search, sparsity, ensembles and constraints to PySINDy. Own what needs the graph: sums over
neighbours and hops, masks, delays, prediction on a new graph, modes, stability. No hard dependency: it would add scikit-learn, and PySINDy needs Python 3.11 while this library supports 3.10.
The library's own `analysis/sindy.py` (619 lines) is a weaker copy of PySINDy and a candidate for removal once the table export exists.

---

## F by F

### F1. Rates by least squares
- **Elsewhere.** PySINDy (above). [DataDrivenDiffEq.jl](https://github.com/SciML/DataDrivenDiffEq.jl) (434 stars, active) smooths data and fits sparse laws, with inputs and several data sets; I found no graph in its docs.
  [NetworkDynamics.jl](https://github.com/JuliaDynamics/NetworkDynamics.jl) (164 stars, active) simulates networks; its docs list has no fitting tutorial.
  The related PowerDynamics.jl tunes parameters by gradient in one tutorial. ModelingToolkit is a modelling language; the user writes the equations first.
- **What would be better here.** The same call and data as the step model; matrix-valued `K_self`, `K_nbr`; modes on an unseen graph; no failure at hubs.
- **Smallest version.** `GraphDMDBaseline(fit="rates")`: same regressors, integrated with weak-form weights. Default window of 4 to 8 steps. No derivative options.
- Instruments (report H) are separate and correct the step fit too. They are not in PySINDy.

### F2. Pairwise terms
- **Research code** (GitHub metadata and file lists read; not run):

| Code | Licence | Last push | Tests / installable | Remark |
|---|---|---|---|---|
| Two-phase (Gao & Yan 2022) | Code Ocean capsule, not opened | | | a copy is zipped inside the next repository |
| [LaGNA](https://github.com/Ting-TingGao/Network-SDE-Inference) | MIT, 26 stars | 2025-10 | no / no | notebooks |
| [SIGN](https://github.com/SeuQiShao/sign-all) | MIT, 0 stars | 2026-12 | smoke checks / no | best documented; one equation at a time; PyTorch training. The paper's own link (`sign_all`) is dead |
| [LLC](https://github.com/csjtx1021/LLC-Learning-Law-of-Changes-) | none | 2025-07 | one file, code on Code Ocean | |
| [ND2](https://github.com/yuzhTHU/ND2) | MIT, 4 stars | 2025-06 | no / yes | symbolic regression |
| [SINDyG](https://github.com/3sigmalab/SINDyG) | MIT, 4 stars | 2025-11 | no / no | asks users to **overwrite files inside PySINDy 1.7.5**; one equation per node, no shared law |
| [ASIND](https://github.com/KMY-SEU/ASIND) | MIT, 0 stars | 2025-12 | scripts / no | graph unknown |
| Interaction kernels: [ips-graph](https://github.com/LearnDynamics/ips-graph), [LearningDynamics](https://github.com/mingjzhong/LearningDynamics) | MIT / none | 2024 | MATLAB | unknown kernel or graph |

  None is a library. Nothing to integrate. The idea to imitate is SIGN's: find the terms, then refit the coefficients.
- **Action.** First the PySINDy recipe page. Then `edge_terms=[...]` with at most a handful of user-named functions, forecast by an ODE solver, and `linearize(state, graph)`.
  No automatic search and no sparsity options.
- **Better than PySINDy because** `linearize` returns modes on any graph and the growth check applies. If those two are not built, **do not build F2**: the recipe is enough.
- **Risk.** The orchestrator saw divergence after 60 steps. PySINDy users have the same problem, so nobody else solves it for us.

### F3. Inputs and constants at nodes
- **GNAR** (R, GPL-2, 1.1.4, 2024-09): `GNARXfit` takes inputs per node with lags, `summary` and `vcov` come from `lm`, node groups via `fact.var`. One scalar per node, neighbours always averaged. [read manual]
- **PNAR** (R): Poisson counts with covariates; nonlinearity tests. No mention of missing data in the manual.
- **[GNAR-Python](https://github.com/henrypalasciano/GNAR-Python)**: MIT, 3 stars, last push 2026-02, with tests and CI; pandas and NetworkX; global, standard and local coefficients; AIC, BIC, simulation. **No** inputs, standard errors or
  missing values; one scalar per node. A new graph works only by handing over the coefficients. Paper code in Python also exists: two repositories by Liu and Nason, and one for *grouped* NAR whose README warns against relying on it.
- **Action.** Build: one more block of columns, `inputs="self" | "neighbors"`. GNARX is the model to imitate for lags.
- **Better because** nodes may have several states, coupling may be a sum over differences, and the fit transfers.

### F4. Season
- **Elsewhere, per series.** [statsforecast](https://github.com/Nixtla/statsforecast) (5,042 stars): `mstl_decomposition(df, model, freq, h)` returns trend and seasonal columns for training *and* for the future, made to feed another model [read source].
  Prophet: `add_seasonality(name, period, fourier_order, condition_name)`, holidays. darts (9,636): `add_encoders={"cyclic": ..., "datetime_attribute": ...}`, removal of seasonality.
- **How graph libraries expose it.** tsl: `datetime_encoded`, `datetime_onehot`, `holidays_onehot` as covariates, and a `trend` argument that subtracts any given array and adds it back [read source]. BasicTS: calendar embeddings inside models.
  GNAR and PNAR: nothing in the manuals. So the usual answer is "covariates for a neural model". I found no closed-form season plus graph model in one call.
- **Action.** `SeasonalProfile(period=2016).fit(train)`, `.transform`, `.inverse`, optional exponential update. It must learn from training times only, accept an array of slot labels
  (so a holiday can be labelled as a Sunday), and, like tsl's `trend`, let the user subtract any array of their own. About 100 lines (my estimate).
- **Leave out** Fourier terms, trends, holiday calendars; show the MSTL recipe instead. Leave out onboarding of new nodes until someone asks.
- **Better because** forecasts, masks and graphs stay in one object. That is convenience, not capability. The measured gain (33.4 to 21.2 on PEMS07) comes from the season, not from our code.

### F5. Fit report
- **The same model has another name.** In spatial econometrics `y_t = a y_(t-1) + b W y_(t-1) + X c + node effect` is the *time-space recursive* case of a
  dynamic spatial panel; a spatial Durbin model adds `W X`, which is F3 with neighbour inputs. [taxonomy: search summary only] The docs should say so in one sentence, because reviewers will know it.
- **What Python has.** [spreg](https://github.com/pysal/spreg) 1.9.2 (November 2026) got a new `panel.py`: pooled, fixed and random effects, lag and error models with neighbours *in the same period*, spatial tests. **No dynamic
  estimator and no bias correction** [read source]. `PooledOLS` accepts lagged values as ordinary regressors.
  [linearmodels](https://github.com/bashtage/linearmodels) 7.1 has what F5 needs: `PanelOLS` with errors clustered by time or Driscoll-Kraay, and `IV2SLS` with clustered errors for report H's instruments [read source].
- **What others have.** R: SDPDmod (GPL-3, active): static and dynamic spatial lag and Durbin panels. Julia: SpatialEconometrics.jl (MIT, 3 stars, December 2026): dynamic panels, bias correction, GMM. Not in Julia's registry.
- **What this field teaches.** Node intercepts plus a lagged target give a bias of order 1/T; the usual cures are analytic correction or lagged instruments [search summary only]. Relevant if F10 adds node effects; harmless for long recordings.
  It treats noise in readings less, which is our main problem.
- **Checked:** `identification.graph_regression` rows into statsmodels give the library's coefficients to 6 digits. Standard error of the neighbour coefficient, with a shared disturbance: 0.013 classical, **0.033** clustered by time,
  0.034 Driscoll-Kraay. Ten lines, works in 0.18.0.
- **Action.** (a) Labelled table plus recipe: days. (b) Build intervals for damping and frequency on a *given graph* and the growth check: nobody has them. (c) The ladder (season, lags, graph, inputs) as a recipe, not an automatic search. tsl already has the AZ residual test.
- **Order matters.** Report H shows that errors without noise correction cover the truth in 8% of cases. Ship (b) with instruments or not at all.

### F8. Modal report
- **python-control** (2,139 stars): `damp()` returns natural frequency, damping ratio, poles, also in discrete time; `frequency_response()` [read source]. Both are free once the library exports `A, B, C, d, dt`.
- **pyOMA2** 1.4.4 (17 December 2026, MIT, 74 stars): subspace and frequency-domain methods, stabilization diagrams, intervals, inputs, 3D shapes. **koma** (MIT, 38 stars): similar, smaller. Both identify *one measured structure*; no graph, no unseen structure.
- **NetworkDynamics.jl**: `linearize_network(s; in, out)` (A, B, C, D and transfer function), `participation_factors`, `show_participation_factors`, `eigenvalue_sensitivity` [read source]. For *known* equations.
  **This is the interface to imitate**, including the printed table and access by name.
- **Power grids.** Archive Walker (PNNL): Windows program on a MATLAB runtime, last push 2021. OBAT: no public repository found. RTE's OASIS locates sources of forced oscillations from SCADA data (MPL-2, 7 stars).
- **Action.** Export matrices; add damping ratio, participation and phase to `KoopmanSpectrum`; print one table. Skip source location and stabilization diagrams.
- **Better because** the table is for a graph nobody recorded. For a recorded structure, point users to pyOMA2 and use it as an independent check in the case study.

### F9. EM / Kalman
| Tool | EM | Partly missing time step | Coefficients shared over a graph |
|---|---|---|---|
| **MARSS** 3.11.10 (R, 2025-09) | yes | yes | **yes**: any entry of the matrices can be a linear function of shared parameters, so `a I + b A` fits |
| pykalman 0.11.2 | yes | **no**: one missing value discards the whole time step | no |
| dynamax 1.0.3 | yes | no; issues 399 and 430 and pull request 406 open | no; dense update for the whole matrix |
| statsmodels | only for factor models | yes | by writing a custom likelihood |

[pykalman, dynamax: read source; MARSS: read manual; statsmodels: read docstring]
- **Action: skip for now.** Report H found maximum likelihood no more accurate than instruments; report D found EM clearly better with 20 to 50% missing. Most of D's gap may be F12 (filler values), so fix that first.
  GNAR's rule is a good model: a missing neighbour gets weight zero and the others are rescaled [read paper]. That suits averaged coupling; for sums of differences, drop the row.
- **If the gap remains:** estimate two variances for `KoopmanObserver`, nothing more, and test it against MARSS. The state-space export already lets users filter with statsmodels.

### F16. Stable on every undirected graph
- PySINDy `StableLinearSR3` and PyDMD's `eig_constraints={"stable"}` constrain one fixed system. Neither says anything about another graph [read source]. A light web search found no package for shared matrices on all graphs.
- **Action.** Build by moving `Dissipative` / `LocalDissipative` and `critical_eigenvalue` out of `benchmarks/size_transfer/common.py`, as `stable=True` of F1. Keep it off by default and report how much accuracy it costs.
- **Strongest claim of the list:** small, already tested, and unique as far as I can see.

---

## What nobody offers

**One closed-form fit that (1) shares matrix-valued laws over all nodes, with inputs and missing readings, (2) moves to a graph it has not seen, (3) returns that graph's modes with
trustworthy intervals, and (4) says beforehand whether the forecast will blow up, or guarantees that it cannot.**

Every single part exists somewhere: the shared law in PySINDy after reshaping, inputs and errors in GNARX and linearmodels, modes in pyOMA2 and NetworkDynamics.jl, noise in MARSS. Parts (3) and (4) on an unseen graph exist nowhere I looked.

- No maintained **Python package** offers the combination: about 90% sure.
- No package in **any language**: about 75% sure. Julia moves fast, and SpatialEconometrics.jl and NetworkDynamics.jl each gained related features in 2026.
- Not a claim I would make: "first to learn one law for all nodes" or "first noise-robust fit". Both are taken.

**What this means for the list.** F16, the growth check and the intervals are the unique part and belong first. F1 and F3 are cheap because they reuse the regression. F2, F4 and F8 should stay thin. F9 can wait.

## Not verified
- PySINDy, GNAR, MARSS, linearmodels, spreg and all Julia tools were read, not run.
- Code Ocean capsules (two-phase, LLC) were not opened. One paper (modular Koopman, arXiv 2408.12277) links a repository with this library's name; I left it alone to respect the privacy rule. Round 1 flagged it too.
- GitHub's search is weak, and arXiv's interface returned nothing (rate limit), so recent small packages may be missing.
- My accuracy checks use one simulated system whose terms were known in advance.
