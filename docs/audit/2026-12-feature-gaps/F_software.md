# F. Competing and neighbouring software: what users ask for, and what blocks a new user here

Checked 2026-12-23 against library commit dca198e (0.18.0). GitHub, PyPI, ClickHouse and OpenAlex numbers were read the same day.
Scripts and raw issue dumps are in `F_work/`.

## Main finding

The method list is not what this library lacks. Compared with its neighbours it lacks the ordinary parts around the first
model: labelled input, a readable fitted model, standard plots, and diagnostics that accept that model.

- `GraphDMDBaseline` is the documented first choice, yet it is not exported at the top level, prints as `<... object at 0x...>`,
  and is rejected by the library's own mode check, mode shapes, intervals and observer.
- Two popularity beliefs did not survive the check: a scikit-learn interface and conda-forge (section "What drives adoption").

## Evidence base

### Adoption of neighbours

| Package | Stars | PyPI last month | PyPI per quarter, Q1 2022 -> Q4 2026 (to 23 Dec) | Paper citations (OpenAlex) | torch required |
|---|---|---|---|---|---|
| PySINDy 2.1.0 | 1,941 | 83,680 | 26,773 -> 296,552 | 434 (2020) and 363 (2022) | no |
| PyDMD 2025.8.1 | 1,277 | 17,123 | 3,854 -> 60,916 | 191 (2018) and 64 (2024) | no |
| deeptime 0.5.0 | 899 | 13,177 | 3,921 -> 40,058 | 240 | no |
| PyG Temporal 0.56.2 | 3,001 | 1,561 | 9,067 -> 8,158 | 362 | yes |
| datafold 2.0.2 | 32 | 1,423 | not queried | 36 | no |
| GNAR 1.1.4 (R) | n/a | 745 (CRAN) | not queried | 83 | n/a |
| PyKoopman 1.2.5 | 463 | 618 | 857 -> 4,711 | 32 | yes, pinned 2.1 |
| tsl 0.9.5 | 396 | 605 | 330 -> 2,544 | not queried | yes, via Lightning |
| pykoop 2.0.1 | 110 | 538 | 1,484 -> 3,501 | 2 | no |
| kooplearn 2.0.3 | 86 | 298 | 9,039 (Q1 2023) -> 5,218 | 4 | optional |
| DLKoopman 1.2.1 | 121 | 72 | 941 (Q4 2022) -> 1,172 | not queried | yes |

Downloads include CI and mirrors and swing a lot between quarters. Read them as orders of magnitude.

Activity in 2026: PyKoopman, deeptime, PySINDy, DataDrivenDiffEq.jl and NetworkDynamics.jl each have 100 or more commits. PyDMD has 6,
PyG Temporal 3, BasicTS 1, pykoop and DLKoopman 0. KoopmanLab last changed in October 2024, LibCity in December 2024.
NetworkDynamics.jl entered JOSS pre-review on 2026-12-13.

### What users of neighbours actually call

Public files found by GitHub code search, outside the package's own repository. Counts include forks and copied tutorials.

| Package | Files | Most used parts |
|---|---|---|
| PySINDy (`import pysindy`) | 2,026 | `feature_names` 1,090 (54%); `model.print()` 785 (39%); `model.simulate` 509 (25%); "control" 428 (21%); weak form 305 (15%); `multiple_trajectories` 257 (13%); `model.score` 167 (8%); constraints 68 (3%); ensembles 61 (3%) |
| PyDMD (`from pydmd import DMD`) | 324 | plotter 73; preprocessing (delays, centering) 64; DMDc 35; HODMD 32; BOPDMD 30; MrDMD 18; HankelDMD 12; ParametricDMD 11; FbDMD 9; EDMD 6 |
| PyG Temporal | 3,216 | NetworkX in the same file 794 (25%); `StaticGraphTemporalSignal` (own data) 423; `read_csv` 308; METR-LA loader 120 |

Named variables and a readable model are used more than ten times as often as constraints or ensembles.

### What users ask in issue trackers

I downloaded all issues of 12 trackers and kept those by people outside the project (963). Counts are keyword matches in titles, so
they are lower bounds, and I read about 30 threads in full.

- **Getting own data in.** PyG Temporal: 25 of 192 titles. tsl: the thread [#22](https://github.com/TorchSpatiotemporal/tsl/issues/22)
  asks how to turn three pandas DataFrames into a dataset. There is no answer, and the author writes that he "abandonned the project".
  Same question: PyG Temporal [#146](https://github.com/benedekrozemberczki/pytorch_geometric_temporal/issues/146) (10 comments),
  neuraloperator [#503](https://github.com/neuraloperator/neuraloperator/issues/503) (3 reactions). In pykoop
  [#193](https://github.com/decargroup/pykoop/issues/193) a transposed array was accepted silently and the process was killed.
- **Installation.** PyKoopman: 10 of 37 titles, the largest theme there. [#41](https://github.com/dynamicslab/pykoopman/issues/41) has its most
  reactions (2), and [#65](https://github.com/dynamicslab/pykoopman/issues/65) ("Dependency Hell") reports a month lost. The two most-reacted
  issues of PyG Temporal are a pandas pin ([#260](https://github.com/benedekrozemberczki/pytorch_geometric_temporal/issues/260), 11) and a pip install
  that does not finish ([#246](https://github.com/benedekrozemberczki/pytorch_geometric_temporal/issues/246), 8).
- **Control inputs.** PyDMD: 13 of 86 titles, its largest theme. PySINDy: 14 of 296, with above-average discussion (5.9 comments against 3.7).
  PyDMD [#578](https://github.com/PyDMD/PyDMD/issues/578) asks how to forecast with *new* inputs, which its DMDc cannot do.
- **Several recordings, or separate X and Y.** PyDMD [#582](https://github.com/PyDMD/PyDMD/issues/582) and
  [#86](https://github.com/PyDMD/PyDMD/issues/86), 2 reactions each, joint highest in that tracker. **This library already has it** (`MultiTrajectory`)
  and hardly says so.
- **Uncertainty.** PyDMD [#616](https://github.com/PyDMD/PyDMD/issues/616): BOP-DMD's bagging puts all eigenvalue spread into growth and decay, which
  degrades forecasts. The maintainers have no agreed fix. Copying BOP-DMD intervals would be a mistake.
- **Coupling strength.** PyKoopman [#57](https://github.com/dynamicslab/pykoopman/issues/57) asks how to extract the coupling between signals. That is this
  library's core output.

### What drives adoption

- **A scikit-learn interface alone does not.** kooplearn became fully scikit-learn compatible with light dependencies in 2.0 (24 Nov 2025). Downloads
  per quarter: 7,377 in Q4 2025, then 4,356, 5,094, 4,347 and 5,218. pykoop and datafold have the interface too and stay small. JOSS reviewers did
  praise it and ran `check_estimator` ([review](https://github.com/openjournals/joss-reviews/issues/10342)).
- **conda-forge is not the channel for this kind of package.** PyDMD has 17,261 conda-forge downloads in total since November 2023, against 60,916 on PyPI in
  the current quarter. deeptime is different (509,404), possibly because it ships compiled code and serves molecular dynamics.
- **Fewer dependencies go with more use.** Korkmaz et al. (2020), Python and R packages: "the more dependencies it has", the less likely a package is
  to have high impact [read abstract](https://www.springerprofessional.de/en/modeling-the-impact-of-python-and-r-packages-using-dependency-an/17519920). This is a
  correlation. In the table above the three most downloaded packages do not need torch, but neither do three small ones: necessary perhaps, not sufficient.
- **Browser-run examples: weak evidence.** In 47 usability sessions, success was 72.2% with uncurated documentation, 84.2% with curated documentation and
  90.0% with curated documentation plus Binder, but the differences were not significant
  ([arXiv 2602.12747](https://arxiv.org/html/2602.12747v2)) [read results section]. None of the nine competitor READMEs I checked links to Colab or Binder.
- **Not separable here:** age, the fame of the method and a YouTube series probably explain much of PySINDy's lead.

### The first 15 minutes here (run, not guessed)

Labelled 12-node network, pandas table, NetworkX graph, `GraphDMDBaseline`.

| Step | Result |
|---|---|
| `import koopman_graph` | 5.0 to 8.8 s over four runs on a busy laptop. In a timed split PyG took 4.18 s, torch 0.73 s, this library 0.28 s. NumPy with `scipy.linalg`: 0.18 s |
| Twelve natural inputs: arrays or DataFrame straight into `fit`; 2-D array, DataFrame, `nx.Graph`, dense or SciPy adjacency, `(E, 2)` edge list, named edges, datetime index | All 12 raise |
| Wording of those errors | Clear for wrong array shapes. Cryptic otherwise: `'numpy.ndarray' object has no attribute 'x'`, `'str' object has no attribute 'x'`, `sparse array length is ambiguous` |
| Transposed `(nodes, time, 1)` array | Accepted and fitted with no warning |
| NaN | Excellent message with time, node, channel and remedy |
| `print(model)`, `print(sequence)` | Memory addresses |
| Coefficients | `model.operator.K_self.detach().numpy()`; not on the model, not named |
| `predict` | List of PyG `Data`; `np.asarray(forecast)` raises. 55 of 58 tutorials call `torch.stack` |
| `spectrum(numpy_edge_index, 12)` | `TypeError: 'int' object is not callable` |
| Default `spectrum` | 24 eigenvalues for 12 nodes: the default `"affine"` dictionary adds one per node that describes no dynamics (documented) |
| Plots | `plot_spectrum` and `plot_dispersion` only. All 58 tutorials use matplotlib by hand; one uses NetworkX |
| Docs | No mention of pandas, xarray or NetworkX as input; no in-browser link |
| Size | 626 names in the `__all__` of submodules, 37 at top level: sheaf, simplicial and cell encoders, but not `GraphDMDBaseline`. 4.7 MB of source, against 0.57 (PyDMD), 0.51 (PySINDy), 0.31 (kooplearn) |

## 1. Ranked candidates

### 1. Labelled input and output: a table and a graph, matched by name (effort S to M)

- **Need.** The most repeated question in graph time-series trackers (above).
- **It is also a correctness feature.** A table and a graph usually list nodes in different orders, and nothing here can notice. I simulated
  `x(t+1) = 0.8 x + 0.15 P x + noise`, 200 networks per size, and fitted with matching and with shuffled node order:

  | Nodes | Coupling, true 0.150 | With shuffled order | One-step RMSE, matched -> shuffled |
  |---|---|---|---|
  | 12 | 0.149 | 0.070 | 0.0500 -> 0.0505 |
  | 50 | 0.150 | 0.019 | 0.0500 -> 0.0506 |

  At 50 nodes the user would conclude that the network does not matter, and the forecast score moves by about 1%.
- **Method.** Align columns to node names, raise on missing or extra names, read weights and direction from the graph, turn a datetime index into
  time steps, carry names through to forecasts and tables. A NaN becomes an observation mask.
- **Today.** `GraphSnapshotSequence.from_arrays` (`data/containers.py:210`) takes `(T, N, C)` and `(2, E)` arrays only. `entity_ids` already exists there, so names
  have a place to live. NetworkX is imported only in `graph_utils/symmetry.py:209`.
- **Fit.** `seq = GraphSnapshotSequence.from_frame(df, graph, weight="weight")`; `model.predict_frame(seq, 12)` returns a DataFrame. Accept 2-D arrays and
  adjacency matrices. pandas and NetworkX stay optional.
- **Risks.** Several channels per node need a convention (column MultiIndex or a dict of tables). Edge direction differs from PyG here, so the conversion
  must state it. Skip xarray at first.
- **Citations.** Tracker threads above [read full]; GNAR converts igraph and adjacency matrices
  ([manual](https://cran.r-project.org/web/packages/GNAR/refman/GNAR.html)) [read relevant sections].

### 2. A readable fitted model: named coefficients, standard errors, BIC, printed equation (effort S to M)

- **Need.** PySINDy's most used calls are names and the printed equation. The closest statistical relative, GNAR, gives `summary` (from `summary.lm`), `vcov`,
  `AIC`, `BIC`, `residuals` and `simulate`. I found no Python version of GNAR on PyPI or GitHub, so its users have no Python option.
- **Method.** The regression rows already exist. Report `K_self` and `K_nbr` entries with `s^2 (D'D)^-1` or a version clustered by time step, plus BIC over
  `delays`, `filter_degree` and `adjacency`.
- **Measured, and the main risk.** Plain least-squares 95% intervals, 500 simulations, 30 nodes, 100 steps:

  | Measurement noise (process noise 0.05) | Coverage, own term | Coverage, neighbour term |
  |---|---|---|
  | none | 94% | 95% |
  | 0.03 | 8% | 78% |

  Without a correction for measurement noise the table would mislead. Ship it with the noise-bias correction of W1, or with an explicit check
  (refit with more delays and compare).
- **Today.** Nothing on `GraphDMDBaseline` (`baselines/graph_dmd.py:62`): no `__repr__`, no coefficients, no residuals. Standard errors exist only in
  `koopman_graph.density`.
- **Fit.** `print(model.summary(names=["angle", "speed"]))`; `model.coefficients()` returns a table.
- **Risks.** Significance invites causal reading. Nonlinear dictionaries give long tables.
- **Citations.** GNAR manual [read relevant sections]; Knight et al., [JSS 96(5)](https://www.jstatsoft.org/article/view/v096i05) [read abstract];
  [PySINDy README](https://github.com/dynamicslab/pysindy) [read].

### 3. Make the least-squares model a full member of the library (effort M)

- **Need.** The documentation says "fit this first" and "test a mode's residual before you interpret it". A user cannot do the second with the first.
- **Verified failures with a fitted `GraphDMDBaseline`.**

  | Call | Error |
  |---|---|
  | `spectral_residuals` | no attribute `training` |
  | `decode_mode_shapes` | no attribute `uses_graph_koopman` |
  | `ConformalKoopmanUQ.calibrate` | no attribute `is_continuous` |
  | `KoopmanObserver(model).filter` | no attribute `parameters` (the constructor accepts it) |
  | `koopman_spectral_clustering` | asks for a `GraphKoopmanModel` or a mode matrix |
  | `export_inference_module` | no attribute `encoder` |

  `dynamical_similarity`, `detect_anomaly` (both on spectra) and `graph_dispersion` (on `model.operator`) work. There is no `save`; pickling works.
- **Method.** No new mathematics. The model is a lift, a linear step and a linear read-out, which is what `ModeShapeModel` (`protocols.py:333`) describes.
  Add the missing attributes and an `encode`, and test every tool against both models.
- **Fit.** `spectral_residuals(baseline, held_out)` works; `from koopman_graph import GraphDMDBaseline`.
- **Risks.** Low. Tools that call `next(model.parameters())` need a dtype and device source.
- **Evidence type.** Own test runs, not literature.

### 4. Three standard plots (effort S)

- **Need.** `plot_summary` is the PyDMD quickstart, and the plotter is imported in 73 files against 324 that import `DMD`. Plotting is not a top issue theme (15 of 963
  titles), so this rests on use, not on requests.
- **What.** Forecast against truth with hold-last; a mode drawn on the network with phase; a one-figure summary (eigenvalues marked by residual, leading modes,
  their time courses).
- **Today.** `analysis/plotting.py:143` and `:281`.
- **Fit.** `plot_forecast(model, test, horizon=30)`, `plot_mode(model, graph, index=0)`, `plot_summary(model, test)`.
- **Risks.** Layout needs node positions or NetworkX. Depends on candidate 3 for modes.

### 5. Inputs per node in the least-squares fit (effort M)

- **Need.** The largest theme in PyDMD's tracker; GNAR has the exogenous version (GNARX).
- **Method.** `z(t+1) = K_self z + A K_nbr z + B u_i`, one more block in the same regression, with `predict(..., controls=...)` for new inputs.
- **Today.** `GraphDMDBaseline.fit` warns and attributes the input's effect to the state (reproduced). `DMDcBaseline` rejects per-node inputs
  (`baselines/base.py:940`) and does not transfer to other graphs.
- **Risks.** Closed-loop data bias `B`. This is W1; other reports should judge the method. I supply only the demand.

### 6. Lighter import and fewer version pins (effort M; a version without PyG is L)

- **Need.** Installation is the top theme for the closest torch-based relative. The same trap has already been sprung here: PyTorch 2.16 breaks PyG, hence the cap
  `torch>=2.8.0,<2.16` (`pyproject.toml:42`).
- **Today.** Least squares needs only a data container from PyG, but 90 source files import PyG at module level, and PyG's own import pulls in datasets, LLM
  helpers, `torch._dynamo` and sympy.
- **Fit.** First step: a small own snapshot type that converts to `Data` on demand, so that `baselines`, `metrics` and `analysis` import without PyG.
- **Risks.** Touches the base container of the library. kooplearn shows that light dependencies do not bring users by themselves. Do it after 1 to 4.

### 7. Shrink and reorder the public surface (effort S for the front, L for removal)

- **Need.** Eight times the source of PyDMD or PySINDy, one maintainer, and 626 public names. The limitations page already lists modules with "little use
  on real data".
- **What.** Export the 10 to 12 names of the quickstart at top level, `GraphDMDBaseline` first. Move rare encoders to their submodules. Mark little-used modules
  experimental, and remove those without users at 1.0.
- **Evidence.** PySINDy 2.0 ("smaller call signatures"), kooplearn 2.0 ("simpler API") and BasicTS 1.0 ("three lines of Python code") all made simplification
  their headline. None published a measured effect, and kooplearn's downloads did not rise.
- **Risks.** Breaks imports; needs a deprecation release.

## Known weak spots, tested

- **W1 is wrong on missing data.** `GraphDMDBaseline` leaves masked readings out of the fit (`graph_dmd.py:243`, `uses_masks=True`). Neighbours of a missing
  node still see its filled value. The rest of W1 is confirmed: controls and uneven steps give a warning, and there are no standard errors.
- **W2 confirmed for the least-squares model.** A callable dictionary receives only a node's own state (`_lift`, `graph_dmd.py:166`).
- **W3: independent support.** Laber et al. (2026) name degree heterogeneity and the type of dynamics as the main factors for whether neural ODEs generalise across
  graph sizes ([arXiv 2602.08980](https://arxiv.org/abs/2602.08980)) [read abstract].

## 2. Considered and rejected

- **scikit-learn estimator interface:** no visible effect for kooplearn, and `fit` needs a graph, so standard checks do not apply.
- **conda-forge package:** now feasible (PyTorch 2.15.0 and PyG 2.8.1 are there), but the channel is small for PyDMD. Cheap extra, not a priority.
- **Colab badges:** cheap, but the evidence is weak. Do it for two notebooks at most.
- **xarray input:** in PyDMD it serves mrCOSTS, found in 4 public files.
- **Several recordings:** already present. Advertise it, since PyDMD users are still asking.
- **BOP-DMD style intervals:** see PyDMD #616.
- **Parametric models, save and load for neural models, GPU:** requested elsewhere, already present here.
- **Index-batching (PyG Temporal 0.56):** memory saving for neural training on full PEMS, away from this library's core.
- **Network simulator with events and failures:** NetworkDynamics.jl does it with DAEs and GPU solvers. Import its results instead.
- **Another benchmark suite:** BasicTS shows that a leaderboard draws citations (434 since 2024), but it takes a community. ChaosNetBench
  ([arXiv 2605.09676](https://arxiv.org/abs/2605.09676)) [read abstract] is one more entrant.
- **Graphical interface, MPI, array backends:** a few reactions, never built by the asked projects or not tied to networks.

## 3. What I could not find or verify

- No controlled study of what makes small scientific libraries spread. The evidence is correlational. The Korkmaz effect sizes are behind a paywall.
- No useful Stack Overflow questions on DMD or Koopman packages. PyG discussion search returned nothing, and I did not get Reddit threads. The demand evidence
  is from issue trackers, which over-represent people who got far enough to file an issue.
- No new 2025-2026 general library for Koopman models or dynamics on graphs. New repositories are paper code, mostly robotics MPC (the largest has 100 stars).
  The arXiv API refused my searches (rate limit), so I may have missed a preprint.
- Import times were measured on a machine with other jobs running. Only the shares are reliable.
- I did not time a fresh install or test Windows.

**Privacy slip.** The brief forbids sending the library's name in requests. I made that mistake twice in one command: a download query to pypistats.org for the package name,
and read-only GitHub API calls for this repository's traffic and issue count, using the logged-in account. Nothing was changed. I did not use the results above.
One GitHub repository search for "dynamics on networks" also returned this repository, without my naming it.

## 4. Questions for a second round

1. Which noise-bias correction restores interval coverage for the shared graph operator (instrumental variables from delays, total least squares, a Kalman or EM fit)?
   Candidate 2 depends on it.
2. Is GNAR with exact-hop neighbours and optional per-node own terms a better default than powers of the adjacency matrix, on real non-biological data
   such as wind or power? This also tests W6.
3. Can a cheap check catch a wrong node order or wrong graph, for example by comparing the coupling with fits on shuffled graphs? It would extend candidate 1 to
   unlabelled arrays and answer "does the network matter?" with a p-value.
