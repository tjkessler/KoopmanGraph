# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.22.0] - 2026-12-28

This release is for networks in which only some nodes have a sensor. Nodes without one now stay in
the graph, so that a least-squares fit gets the coupling right, and results tell how much of the
data could be used. It also corrects three results that such networks could spoil without a
warning.

### Migration

- Fit a `GraphRateBaseline` again if a node next to the recorded ones had no reading at all. Rates
  from version 0.20 or 0.21 can be far off then.
- Repeat `select_graph_dmd` if some nodes had no reading at all. It can choose other settings.
- `predict`, `spectrum`, and `growth` can now warn about models for which they were silent before,
  once you fit these again. The forecasts of `GraphDMDBaseline` have not changed.

### Fixed

- The growth check of `GraphDMDBaseline` and `GraphRateBaseline` stayed silent if the model
  exploded on its own training graphs. This happens if a hub has no readings, because nothing
  constrains the model there. Forecasts could then reach millions without a warning. `predict`,
  `spectrum`, and `growth` now also compare with how fast the observables grew in the recordings,
  and `select_graph_dmd(..., target=graph)` passes over such settings. In 1,816 test forecasts,
  the check noticed 218 of 223 that exploded, instead of 170, with 25 instead of 13 false alarms
  among 1,337 good ones. Models with control inputs are checked as before. So are models fitted
  mostly to recordings too short to show growth, such as pairs of snapshots, and those saved by an
  earlier version until you fit them again.
- `GraphRateBaseline` gave wrong rates if a node next to the recorded ones had no reading at all,
  because the values that filled its place entered the fit. For heat at a level of 300, filled with
  zeros, the coupling came out as -0.75 instead of -0.5. Fit such data again. The fit now guesses
  the values from the neighbors and ignores the fill. `GraphDMDBaseline` was right.
- `select_graph_dmd` compared settings also at nodes close to one that has no reading at all, which
  nobody can forecast, and often chose the wrong coupling. Such nodes now follow their readings,
  and the settings are compared on the others. The reported error still counts all measured nodes.
  In 40 simulated cases without large hubs, the squared forecast error for the whole network fell by
  a factor of 1.5 or more in 20. It rose by such a factor in 9, up to 40 times where both errors were
  small. If the others all have few links and some measured nodes have many, the search chooses as
  before and warns.
- The message of `GraphDMDBaseline` for data without a usable row no longer advises to remove nodes
  without data from the graph. That biases the coupling.

### Added

- `GraphSnapshotSequence.part(nodes)` cuts the recorded part out of a network and keeps its
  unrecorded neighbors as nodes without readings. If they are simply left out, nodes at the edge
  seem to have fewer links than they have, and the coupling comes out wrong. The
  [data page](https://koopmangraph.readthedocs.io/en/latest/data.html) shows an example.
- `GraphSnapshotSequence.from_frame(..., allow_unrecorded=True)` accepts a graph in which some nodes
  have no column in the table.
- `summary()` of the least-squares models tells how many measured nodes were left out because they
  depend on a node without any reading. `GraphDMDSelection.compared_share` is the share of the
  measured nodes on which the settings were compared.
- `GrowthReport.recorded_growth`, the largest growth per step in the training data, if it is
  known.

### Changed

- `JointForecastUQ.calibrate` starts nodes without any reading at the mean of the nodes around them,
  as `part` does, instead of the mean of all.

## [0.21.0] - 2026-12-27

This release says how sure it is. The least-squares model now estimates how strongly unknown
influences and sensor noise act, turns that into intervals for sensors, regions, and whole
networks, and passes it on to the observer. Nodes and edges of different kinds can follow
rules of their own, and data of any length can be fitted.

### Migration

- `KoopmanObserver` gives other estimates for a `GraphDMDBaseline`, because the defaults of
  `process_noise`, `observation_noise`, and `initial_covariance` now come from the fit instead
  of being 0.001, 0.01, and 1, which knew nothing about the data. With noise levels far from
  these numbers, the estimates could be several times worse than the raw readings. Nodes without
  a first reading start at the mean of the others instead of 0. This also changes estimates if
  you pass both noise levels. For the old estimates pass
  `process_noise=1e-3, observation_noise=1e-2, initial_covariance=1.0`. If the fit cannot tell the
  noise of the readings, as with few data or more delays than needed, the observer warns, takes
  the readings for exact, and no longer smooths them. Pass `observation_noise` then. Nothing
  changes for neural models.
- `LatentGaussianKoopmanUQ` refuses a `GraphDMDBaseline`. It used to accept it and then failed
  in `predict_interval`. Use `JointForecastUQ`.
- Files written by `GraphDMDBaseline.save` cannot be read by version 0.20 or earlier. This
  version reads theirs, but such models have no noise levels until you fit them again.

### Added

- `GraphDMDBaseline.noise_levels()` tells disturbances, which add up over a forecast, from
  measurement noise, which does not, and says how much of the disturbances all nodes share.
  Noise that is not clearly above zero gets an upper bound, and noise that the data cannot tell
  counts as unknown. `summary` shows it.
- `JointForecastUQ` gives intervals for nodes, regions, and the total of a network. If all nodes
  err together, intervals that treat them as independent are far too narrow for a total: on
  PEMS07 traffic, such 90% intervals contained 55 to 69% of the values. `JointForecastUQ`
  needs no further data for a `GraphDMDBaseline` and then covered 84 to 93%, or 76 to 85% if the
  seasonal profile came from the same weeks as the fit. It also works on
  networks that the model has not seen: on car platoons, 90% intervals contained 64 to 90% of
  the speeds of the last car. `calibrate` uses held-out data of the same network and works for
  any model with `predict`.
- `GraphDMDBaseline(node_kinds=True)` and `edge_kinds=True` fit one rule per kind of node or
  edge. The kinds are whole numbers in `node_type` and `edge_type`, which
  `GraphSnapshotSequence.from_arrays` and `from_frame` accept. `select_graph_dmd` tries them if
  the data have them, and warns if it cannot use them.
- `GraphDMDBaseline.fit` reads large data in pieces. The full PEMS07 record with 12 delays, for
  which a fit used to need roughly 57 GB, now takes less than 3 GB and one to three
  minutes.
- Python 3.13 and 3.14 are tested. The `msm` extra installs nothing on 3.14, because deeptime
  does not build there.
- `benchmarks/measured_networks` tests on measured data whether a rule transfers to other
  networks. Four of nine criteria set beforehand failed. From platoons of 3 to 7 cars to platoons of
  9 to 11 a rule does transfer. For five cars in another order it missed the mark on all three
  orders, and on electronic circuits knowing the wiring helps by a few percent on three networks and
  hurts on the fourth.

### Changed

- Forecast snapshots of the baselines keep `node_type` and `edge_type`.
- Fits of `GraphDMDBaseline` take longer, because each one estimates its noise levels. Small
  ones take about 20 milliseconds instead of 2, a fit to 240,000 rows about one second instead
  of half of one.

## [0.20.0] - 2026-12-26

This release adds what measured data need most often: the daily or weekly course of every
node, error bars for decay and damping, and fits to snapshots at uneven times. The observer
also works with delays. Only the estimates of the observers and the format of saved
least-squares models change for existing code, as listed under Migration.

### Migration

- `KoopmanObserver` gives other estimates for a `GraphDMDBaseline`. The constant observable of
  `"affine"` and `"quadratic"` dictionaries is known now. It used to start with the variance
  `initial_covariance` and to get process noise, which could spoil the estimates of nodes that
  do not report. With `"quadratic"` and own dictionaries, functions of a reading count as
  less certain than the reading if noise disturbs them more. Equal weights had made the filter
  worse than the raw readings if these are far from zero. `JointStateTopologyObserver` changes
  with it. It keeps the constant fixed. Nodes without a first reading start from their
  neighbors, and it finds the coupling better for data far from zero. For all models, its
  update now starts at the first snapshot with a reading.
- `GraphDMDBaseline` bridges missing readings by time if the data have timestamps. With uneven
  steps, coefficients change slightly.
- Files written by `GraphDMDBaseline.save` cannot be read by version 0.19 or earlier. This
  version reads theirs.

### Added

- `SeasonalProfile` learns the level and the daily or weekly course of every node, subtracts
  it, and adds it back to forecasts. A node with a short history borrows the shape of the
  network. On PEMS07 traffic with four weeks of history, the error over the next hour falls
  from 33.0 to 21.0 vehicles per five minutes. With one week it falls to 23.4. The best result
  without borrowing is then 25.3, from a daily course.
- `GraphDMDBaseline(correct_noise=True)` removes the bias of measurement noise, which makes
  modes seem to decay too fast, by using earlier readings as instruments. `mode_intervals`
  then gives confidence intervals of growth rates, frequencies, and damping ratios on any
  graph, and `standard_errors` those of the coefficients. The errors come from leaving out
  whole recordings or blocks of time. `fit` says so if the data do not allow this, for example
  if inputs react to the noisy readings or nodes rest at values of their own.
- `GraphRateBaseline` fits rates of change by least squares, for snapshots at any times. It
  has inputs, missing readings, changing graphs, `predict_at`, `mode_intervals`, `growth`,
  and `state_space` for steps of any length. Pauses in a recording do no harm.
- `KoopmanObserver` accepts models with delays. For a `GraphDMDBaseline` with a linear or
  affine dictionary, the estimates are the exact conditional means of the model.
- `KoopmanObserver` computes the steps of continuous-time graph models directly, which is
  faster.
- `ContinuousGraphKoopmanOperator(adjacency="laplacian")`.
- `interpolate_missing(..., times=...)` bridges gaps by time instead of position.
- `GraphSnapshotSequence.from_frame(..., origin=...)` gives several tables with dates the same
  clock.

### Fixed

- `predict_at` rounded times to single precision. Forecasts change by about 1e-7, and
  `query_times` far from zero may now lie close together.
- `KoopmanObserver` failed for single-precision inputs with a model in double precision, which
  is what least-squares models are.

### Changed

- `GraphDMDBaseline.load` no longer advances the random numbers of PyTorch.
- The warning about uneven time steps suggests `GraphRateBaseline`.
- `plot_forecast` warns if a continuous-time model meets unevenly spaced snapshots, because the
  forecast then has equal steps.

## [0.19.0] - 2026-12-24

This release is about the model that the documentation tells you to fit first. It is now
easier to configure, to check, and to use with the other tools. It also fixes a crash on
macOS 26, and least-squares fits that could be wrong without a warning, above all on Linux.
Some models should be fitted again, as listed under Migration.

### Migration

- `GraphDMDBaseline` uses the control inputs of its training data. It used to ignore them,
  with a warning. A model fitted to data with inputs needs `controls=` in `predict`. To
  ignore inputs, build the sequence without them.
- `GraphDMDBaseline()` without `adjacency` still means `"symmetric"`, but warns if nodes
  have different degrees, where this choice rarely fits a physical network. Pass
  `adjacency`, or use `select_graph_dmd`. A later release will change the default to
  `"random_walk"`.
- Refit `GraphDMDBaseline` if the data had `observation_masks`: the values used to fill the
  gaps entered the fit through the neighbors. With a fill far from the data, the coupling
  could be wrong by any amount. The same holds for `presence_masks` at the step in which a
  node returns.
- Refit `GraphDMDBaseline` if the data are far from zero compared with their movement, such as
  a frequency of 50 Hz +- 0.02, or if the nodes sit at very different levels, such as water
  levels. The ridge penalty was relative to the size of the data and could make the
  coefficients wrong. Results for other data change slightly.
- Refit models that were pickled by an older version. They still forecast, but `summary`,
  `save`, `growth`, and the growth check need to know the training data.
- Refit models if you fitted noise-free or low-rank data with more than about 150 nodes or
  latent coordinates on macOS 26, with `rank` set, with total least squares, or with
  `HAVOKBaseline`. The fit could be wrong without a warning.
- Refit `DMDBaseline` and other least-squares models that were fitted on the CPU to data
  without full rank, such as a node or channel that never changes, or two that are always
  equal. The fit could be wrong without a warning, above all on Linux.
- `predict` of a model with `delays > 1` warns if `history` is missing. Score such models
  with `evaluate_forecast(..., history_len=...)`; a single start without history can
  dominate the average.

### Added

- `select_graph_dmd` chooses the coupling, hops, delays, dictionary, and ridge weight of
  `GraphDMDBaseline` by forecasting recordings that it holds out. With `target=graph` it
  passes over settings whose modes explode on that graph and did not in training.
- `GraphDMDBaseline` warns with `GraphGrowthWarning` before it forecasts a graph on which
  modes grow that did not grow in training. `growth(graph)` reports the numbers, and the
  largest growth of a disturbance within the forecast, which can be large on graphs with
  one-way edges although every mode decays.
- `GraphDMDBaseline` fits control inputs per node or common to all nodes. `predict` accepts
  `controls`, `future_topologies`, and `future_presence`.
- `GraphDMDBaseline` works with `spectral_residuals`, `decode_mode_shapes`,
  `koopman_spectral_clustering`, `ConformalKoopmanUQ`, `KoopmanObserver` (without delays),
  and `export_inference_module` (without delays and inputs). It has `save` and `load`, a
  `summary` with the fitted equations, `coefficients`, and `regression_table` for statistics
  packages.
- `GraphDMDBaseline.state_space` returns the matrices of the whole network for one graph,
  for use in control and estimation packages.
- `GraphSnapshotSequence.from_frame` builds a sequence from pandas tables and a NetworkX
  graph or adjacency table, matched by node name. `snapshots_to_frame` turns a forecast
  back into a table.
- `KoopmanSpectrum.damping_ratios` and `KoopmanSpectrum.participation`.
- `plot_forecast` draws a forecast over the measured values.
- `scale_by_node` puts known constants of the nodes, such as inertia, into the edge weights.
- `interpolate_missing` bridges gaps in time.
- `ConformalKoopmanUQ.calibrate(history_len=...)` calibrates forecasts that start with a
  history.
- `GraphDMDBaseline` and `select_graph_dmd` can be imported from `koopman_graph`.

### Fixed

- `GraphDMDBaseline`: the fill of a missing reading or of an absent node no longer changes the
  fit through the neighbors. Gaps are interpolated in time, rows that use such a value count
  less if they fit worse, and rows are left out if a neighbor has no reading within 5 steps.
- `GraphDMDBaseline`: with a constant in the dictionary (`"affine"`, `"quadratic"`), the fit no
  longer depends on offsets of the data, and very different levels of the nodes no longer
  distort it. Without one, `fit` warns if they do.
- The documentation said that comparing with `filter_degree=0` shows whether the graph
  matters. It now says what the comparison can and cannot show.
- Fits to more than about 200 nodes or latent coordinates could crash Python on macOS 26,
  often later and in unrelated code. Apple's LAPACK writes past the end of a buffer in the
  QR, least-squares, and singular value routines of PyTorch, for example for a matrix of
  600 x 300. This affected the classical baselines, `GraphDMDBaseline` with a few hundred
  terms per node, `identify_operator` and the other closed-form fits,
  `RecursiveKoopmanAdapter`, and several analysis functions. They now avoid the faulty
  routines.
- On the same systems, singular vectors could be wrong, without a warning, when a matrix with
  more than about 150 rows and columns does not have full rank. In a test with 240 x 240
  matrices of rank 150, about 2% were wrong.
- Least-squares fits on the CPU could be wrong, without a warning, and differ between
  identical calls when the data do not have full rank, for example with a node that never
  changes. The default solver of PyTorch reads memory that it never sets, so the result
  depends on what was there before. This was seen on Linux; on macOS, small blocks of memory
  are usually zero, which is harmless. The library now uses another solver.

## [0.18.0] - 2026-12-23

### Added

- `koopman_graph.density` forecasts where many individuals are, from counts per cell.
  You describe the motion of one individual with `Drift`, `Diffusion`, and `Switch` terms on
  a `DensityGrid`, which may have hidden axes such as a heading. `DensityModel` learns the
  coefficients with standard errors, estimates the effect of the grid, forecasts on other
  maps, and answers questions about arrival, the long run, and slow modes. Counts may miss
  individuals, cells, or categories, or come from one counter per room. The guide is
  `docs/source/density.rst`, and notebook 58 follows 28,800 bath toys across a simulated
  Pacific. `long_run`, `spectrum`, and `mean_arrival_time` need the new `density` extra
  (SciPy).

## [0.17.1] - 2026-12-22

### Fixed

- `import koopman_graph` failed in new installations. They got PyTorch 2.16.0, released on
  2026-12-17, which PyTorch Geometric 2.8.1 cannot be imported with. The package now
  requires a PyTorch version below 2.16. Earlier releases have the same fault; with them,
  run `pip install "torch<2.16"`.
- The release workflow installs the package with its newest dependencies and imports it
  before publishing.

## [0.17.0] - 2026-12-22

This release corrects results. An audit against systems with known answers
(`docs/audit/2026-12-koopman-audit.md`) found that several defaults and
diagnostics gave misleading output. Numbers produced with 0.16 or earlier will
change, usually for the better. `tests/known_answers/` now guards the fixes. Saved models
still load (`FORMAT_VERSION` stays 1), but some should be trained again, as listed under
Migration.

### Migration

- `fit()` without weights trains a different objective. Pass
  `loss_weights=LossWeights()` for the old one-step loss.
- `GNNEncoder`, `GATEncoder`, `HypergraphEncoder`, `SimplicialEncoder`,
  `SheafGNNEncoder`, `CellComplexGNNEncoder` and their decoders have extra
  parameters. Pass `root_weight=False` for the old layers. Old checkpoints load
  unchanged.
- If you trained with a `validation_sequence` and an `odo`, `schur`, `lyapunov`,
  or `dissipative` operator, retrain: the operator had stopped learning after
  one step.
- If you used `dynamics_mode="continuous"` with `koopman="graph"` or
  `"hetero_graph"`, recompute forecasts: they could use weights from an earlier
  step or epoch.
- If you used `DiffConvEncoder` with sampled, batched, or changing graphs,
  rerun: layers could use another graph's edges.
- Conformal calibration at `alpha=0.1` needs at least nine sequences, and
  adaptive calibration files must be regenerated.
- The METR-LA ranking of GraphKoopman above STGCN, DCRNN, and Graph WaveNet is
  withdrawn.
- Refit `HierarchicalGraphKoopmanModel`. The default `pool_schedule` is now
  `"hold_perm"`, and `"per_snapshot"` refuses to fit when the kept nodes change.
- Retrain models that used `NeighborWindowSampler`, and check that `num_hops` covers
  the reach of the model.
- Retrain anything fitted with more than one process.
- Retrain models that used `bilinear_rank`: the bilinear factors never received a
  gradient.
- Recompute forecasts of continuous `koopman="graph"` or `"hetero_graph"` models with
  per-node controls, and retrain those with bilinear control and a backward loss.
- `IdentificationConfig(select_on=...)` is removed; it never had an effect.
- `MixtureKoopmanOperator` with more than one matrix refuses `inverse_advance`, so train
  it without a backward loss.
- If the edges of a sequence stay the same and only their weights change, refit: the
  weights of the first snapshot were used for every step.
- Retrain models with `learn_topology="self_adaptive"`. `fit` never trained the graph, so
  it stayed random, and it trained the linear step and the decoder on the edges in the
  data, while forecasts use the learned graph.
- Pass a function as `lr_scheduler`, such as `lambda opt: StepLR(opt, 30)`. A ready-made
  scheduler never had an effect and is now refused.

### Fixed: training and models

- The default objective left the eigenvalues of `K` undetermined and long
  rollouts diverged. `fit` now uses `default_loss_weights()`: one-step
  prediction, autoencoding, variance-normalized forward consistency, and a
  rollout of up to eight steps. On the quickstart of 0.16 the 29-step error falls
  from 29.4 to below 0.1 (holding the last value gives 0.88).
- A validation pass froze every non-dense operator, and low-rank bilinear
  control factors, after the first step.
- Continuous graph and hetero operators predicted with a stale generator after
  `fit`, `restore_best_weights`, or `load_state_dict`.
- `DiffusionConv` identified graphs by memory address and could reuse the
  supports of a freed graph.
- GCN, GAT, HGT, hypergraph, simplicial, sheaf, cell-complex, and geometric stacks could
  not carry an arbitrary node signal. Each layer now adds a linear map of the node's own
  features, and Laplacian layers are scaled by an eigenvalue bound.
- Dense operators started with growing modes at large `latent_dim`; bounded
  modes started where gradients vanish. Dense operators now start as small
  rotations on the unit circle, bounded ones just inside their bound.
- The eigenvalue penalty was silently zero above `N * d = 4096`. Graph operators
  now use an exact block form, or above 2048 nodes a grid for undirected graphs,
  and the penalty warns when it is skipped.
- Rollout loss for directed hypergraph operators passes the directed incidence.
- Gradient accumulation with structural operators no longer reuses a freed graph.
- Stochastic models learn their noise scale instead of shrinking it to zero, and
  `predict` follows the mean unless `sample=True`.
- `koopman="switched"` trains its gate and every mode. Mixture, parametric, and
  switched bounds hold under mixing and switching.
- `predict`, `predict_at`, `evaluate`, and `spectrum` failed after
  `fit(device="cuda")` unless you moved the data yourself. Inputs now follow the
  model. On Apple GPUs, spectra, eigenvalue penalties, and continuous-time models
  failed outright; they now fall back to the CPU for the missing operations.
- `fit(device=...)` moved the caller's `HeteroData` snapshots to the device in place.

- `koopman="hodge"` stepped with the graph Laplacian but reported spectra,
  stability, and inverses for the normalized adjacency. All now use the Laplacian,
  and `"stable"` is refused because its certificate does not hold there.
- With orbit ties, assembled matrices, spectra, and inverses used the first orbit's
  neighbor factor for every node. `koopman_auto_orbits` reused the first graph's
  symmetries on any other graph of the same size; that is now an error.
- Spectra of graph operators with one-way edges came from a solver for symmetric
  matrices. A directed 3-cycle now gives the cube roots of unity.
- The hypergraph filter was cached by memory address, so forecasts could use a
  previous graph's filter. Assembled matrices could also go stale after
  `param.data` writes, `vector_to_parameters`, or `torch.func.functional_call`.
  All caches now compare contents, and models can be copied at any time.
- `ContinuousGraphKoopmanOperator(sparsity="distributed").inverse_advance` stepped
  forward instead of back, and `sparsity="block_diagonal"` reported a spectrum with
  the coupling that its forward step ignores.
- The matrix-free spectrum could skip an unconverged leading eigenvalue. It now
  enlarges its search space until the leading ones converge.
- Training windows without any observed reading turned the model into NaN.
- Distributed training never averaged gradients. Each process trained on its own
  shard and rank 0's weights were kept, so extra processes had no effect. Two
  processes now match one process, including with uneven shards. The Fabric and
  Ray Train adapters share this fix.
- Default training of `koopman="parametric"` raised an error.

- Hierarchical models trained on coarse rows that stood for different nodes at
  consecutive steps, forecast from rescaled features, and returned one constant for
  all dropped nodes. Kept nodes now stay fixed and unscaled, and dropped nodes are
  interpolated from kept neighbors. `refine_unpool` now defaults to `False`, because
  the learned correction doubled the error on held-out data in example 23.
- `MassConservingDecoder` (affine) and `LinearConservingDecoder` passed no gradient,
  and `PositivityDecoder` (softplus) could not be trained. All of them now train
  inside `GraphKoopmanModel.fit`.
- `NeighborWindowSampler` counted nodes with truncated neighborhoods in the loss,
  which biased the neighbor coupling by 20 to 50% in our tests.
- `export_inference_module` ignored edge weights and exported process noise.
- Cluster subgraphs dropped edge weights.
- Forecasts with `topology_head="sparse_candidate"` changed from call to call.

### Fixed: diagnostics and classical baselines

- ResDMD reported every mode as reliable when transitions did not exceed the
  dictionary rank. It now truncates by rank, accepts held-out pairs, and marks
  such cases as vacuous. Per-node models pool nodes as samples.
- `subspace_invariance_report` was zero for every full-rank encoding. It is now
  the sine of the largest principal angle, with a separate `operator_error`.
- `spectral_residuals` used generator eigenvalues as step multipliers on
  continuous graph models.
- `graph_dispersion` paired wavenumbers with the wrong growth rates.
- `discrete_lyapunov_lmi` returned a certificate for the transposed operator.
- Granger scores condition on the target's own past.
- Spectral clustering of continuous models used the fastest-decaying modes.
- `OptDMDBaseline` implements Askham-Kutz variable projection. `FBDMDBaseline`
  and TLS handle rank-deficient data. The Ulam baseline no longer adds a false
  slow mode. Streaming DMD is accurate in single precision.
- The VAMP-2 score no longer depends on feature units.
- `evaluate_forecast` accepts any model with `predict(graph, steps)`.

- `vamp2_score` worked in single precision and could exceed its maximum on nearly
  collinear features (2.55 for an exact value of 0.88), which training then exploited.
- `evaluate_topology_transfer` rebuilt models without the template's operator
  settings.
- `GraphDMDBaseline` skips rows with a masked lag, does not depend on channel units,
  and gets its delays from `evaluate_forecast`.

### Fixed: control, estimation, and uncertainty

- `KoopmanMPC` ignored the decoder's offset, so references and output bounds were
  shifted. Bilinear MPC linearizes along the predicted trajectory. An initial
  output outside its box no longer makes the problem infeasible.
- `KoopmanObserver(observation_model="decoder_jacobian")` used the wrong
  innovation for any decoder with an offset or nonlinearity.
- Recursive least squares forgot once per node instead of once per snapshot and
  could diverge at steady state.
- `JointStateTopologyObserver` was biased toward its starting operator and
  ignored controls.
- `method="adaptive"` is adaptive conformal inference with an online `update`.
  Before, it covered 7 to 71 percent at a 90 percent target.
- Conformal calibration refuses sets too small for `alpha`. Neighbor smoothing
  keeps per-node scales.
- The Laplace posterior narrows with better fits and more data.
- Ensemble intervals use Student-t factors; `calibrate_residuals` adds noise.

- `GraphKoopmanEnv` ignored learned and predicted topologies, and creating it froze
  the caller's encoder and decoder for any later `fit`.

### Fixed: data and evaluation

- `EpidemicNetworkBenchmark` broke S + I + R = 1 for `beta > 1` and failed in
  float64.
- The cylinder-wake builder overstated the limit-cycle amplitude by 15%. The shipped
  cache is rebuilt.
- `integrate_reaction_system(method="auto")` returned NaN for stiff systems.
- `federated_average` rounded float64 parameters to float32.
- `StandardScaler.fit` returned NaN when masked entries were NaN.
- Hold-last references no longer score sensors that have no reading yet with the
  missing-value code, which had flattered model skill.
- `IEEE118DynamicBenchmark` control inputs were one step late. Loads never affect
  voltage in this benchmark, and its documentation now says so.
- Unseeded `NeighborWindowSampler` draws follow `torch.manual_seed`.
- `force=True` on dataset caches warns when no raw files were given.
- METR-LA, PEMS, and contact loaders normalized with held-out data. Statistics
  now come from the training split.
- The METR-LA teaching day contains a sensor outage (59 of 201 training steps).
  Those readings are masked, and unobserved targets are not scored.
- GNN teaching baselines took one optimizer step per epoch. They now train on
  mini-batches with history, early stopping, and a multi-step masked loss. The
  Graph WaveNet skip connection is taken from the gated output.
- One-way road links stay directed. PEMS03/04/07/08 use a 6:2:2 split.
- `run_ray_tune` selects on validation loss.

### Added

- `koopman_parameterization="stable"` for per-node and graph operators in
  discrete and continuous time. It covers every stable matrix, complex
  eigenvalues included. For graph operators the bound holds for the whole
  network on every undirected graph and under switching graphs. The older
  `schur`, `lyapunov`, and `dissipative` modes force real eigenvalues.
- `GraphDMDBaseline`: one least-squares operator shared by all nodes, with
  delays, a constant, and quadratic terms. It needs a few snapshots and applies
  to graphs it was not fitted on.
- `fit(identification=...)` for `koopman="graph"`, and
  `identify_graph_operator`, which pools trajectories on different graphs.
- `StandardScaler` and `scaled_temporal_split`. `evaluate_forecast` gains
  history, pooled aggregation, physical units, zero-masking, and batched
  origins, and always reports skill against holding the last value.
  `reference_forecasts` adds naive and linear rows.
- `LossWeights.autoencoding` and `LossWeights.normalize_forward`.
- Warnings for an undetermined spectrum, one-way edges on a symmetric operator,
  badly scaled features, and a skipped eigenvalue penalty.
- Executed benchmarks: `benchmarks/network_transfer` (forecast and spectrum on
  unseen graphs) and `benchmarks/pems07` (12-step traffic flow in physical
  units).

### Changed

- Training evaluates all snapshots of a fixed graph in one call, about three
  times faster on CPU for plain configurations. Results are identical.
- Generator spectra list the slowest-decaying mode first.
  `spectrum_distance("wasserstein")` compares complex eigenvalues; use
  `"magnitude"` for the old metric.
- Nonlinear EDMD dictionaries include the constant function. `constrained_ls`
  solves a constrained problem instead of rescaling `K`.
- `markov_closure_report` tests the residual vector; `statistic="energy"` keeps
  the old test.

### Fixed: silent failures

- NaN and infinite values raise in `fit`, for the neural model and the baselines: in the
  features of training and validation data, and in controls and edge weights that the
  model uses. They used to turn every weight into NaN.
- Discrete fits warn about uneven timestamps, and baselines warn when they ignore
  `control_inputs`.
- `fit` warns when learned edges meet `koopman_adjacency="symmetric"`, which is
  unbounded for one-way weights.
- A graph operator with `row_stochastic` or `doubly_stochastic` factors warns: its
  forecasts at least double at every step.
- `IdentificationConfig(gate_resdmd=True)` raises for graph operators instead of doing
  nothing.
- `GraphKoopmanOperator.effective_matrix` works with `parameterization="symplectic"`,
  and `leave_one_regime_out` accepts double precision.
- A failed `enable_online_adaptation` no longer leaves the encoder frozen.
- `GraphDMDBaseline` warns about one-way edges with `adjacency="symmetric"`, and
  `monitor_critical_transition` warns when an eigenvalue equal to 1 hides the margin.
- `KoopmanSparsityLoss` counted only the first orbit's self matrix and ignored higher
  hops.
- Baselines that fit one trajectory say so when they get a `MultiTrajectory`.
- Edge weights that change while the edges stay the same count as a changing graph.
- Timestamps are kept in double precision. In single precision, Unix times 60 seconds
  apart were rejected or rounded to other time steps.
- `fit(identification=...)` leaves out missing readings for per-node operators too, and
  so does its report.
- `fit` and the distributed loops train the graph of `learn_topology="self_adaptive"`. Its
  parameters were created after the optimizer, which therefore missed them.
  `KoopmanLightningModule` refuses such a model until its graph has a size, and one with
  `koopman_auto_orbits=True` until its node groups are known.
- With `learn_topology="self_adaptive"`, the loss terms, `KoopmanObserver`,
  `JointStateTopologyObserver`, `BayesianKoopmanUQ`, `KoopmanMPC`, `TubeKoopmanMPC`,
  `decode_mode_shapes`, and `identify_sparse_dynamics` use the learned graph, as forecasts
  do. They used the edges in the data. Physics features and known equations keep the edges
  in the data.
- `KoopmanObserver`, `JointStateTopologyObserver`, and `BayesianKoopmanUQ` use the graph
  after each step, as forecasts do. So does the decoder in one-step training, which used
  the graph before the step. Results change for graphs that vary over time. The three
  classes refuse models that predict their edges in every step
  (`recursive_training=True`).
- `BayesianKoopmanUQ` refuses `koopman="hodge"`, `koopman_filter_degree` other than 1, and
  node groups, and `JointStateTopologyObserver` refuses node groups and `koopman="hodge"`.
  They ignored part of these operators, and sampling forecasts overwrote the matrices of
  all groups.
- In full-batch training without validation data, `restore_best_weights` and
  `checkpoint_path` keep the weights that had the best loss. They kept the weights one
  update later, which could be much worse when training diverged.
- `save` refuses your own subclasses of built-in operators, encoders, and decoders. They
  were loaded as the built-in class.
- `evaluate(include_resdmd=True)` works with `n_delays > 1` and no longer depends on
  dropout. Mode residuals of delay models leave out the first states, whose history is
  padded with zeros.
- `KoopmanSparsityLoss` counts the neighbor matrices of continuous and typed graph
  operators, `K_bwd` of directed hypergraph operators, and every matrix of switched,
  mixture, and parametric ones. The eigenvalue penalty of these three averages over their
  matrices; it used one matrix or their average.
- Continuous operators treated a time step below 1e-8 as zero, and `predict_at` of
  discrete models accepted wrong steps when `time_step` was that small.
- `MpEDMDBaseline` no longer fails on data with small values.
- Classical baselines, the uncertainty tools, and `spectral_residuals` warn when they
  ignore masks. `evaluate` of a continuous model and `spectral_residuals` warn when they
  ignore timestamps that differ from the time step.
- `KoopmanObserver`, `BayesianKoopmanUQ`, `KoopmanMPC`, and `GraphKoopmanEnv` refuse
  models with `n_delays > 1` instead of failing later with an unrelated error.
- A download with the wrong checksum is deleted.
- `fit(batch_graphs=True)` sets missing readings to zero, as the default path does. It
  trained on whatever value was filled in.
- `bound_metric` covers the matrices of every node group. It read the first group only.
  Typed operators refuse node groups in a distributed spectrum, and skip the eigenvalue
  penalty there with a warning. Both had the same fault.
- Typed operators refuse `normalization="random_walk"` with different `latent_dims`: the
  coupling between node types was zero.
- `evaluate_topology_transfer` starts `DiffConvEncoder` and `SheafGNNEncoder` from new
  weights. They kept the trained ones. It also
  works with control inputs and on GPUs.
- The CSV and TensorBoard loggers write the `topology` and `presence` terms.
- `LeaderboardProtocol(zscore=False)` keeps the units. It standardized the data anyway.
- Benchmark manifests and summaries refuse a text where they need a list. They split it
  into letters.
- `estimate_coupling_from_snapshots` warns when it ignores masks.
- `set_dense_matrix`, `set_dense_matrices`, and `set_basis_factors` leave the operator as
  it was if an argument is wrong.
- `fit(checkpoint_path=...)` refuses a model that cannot be saved before training, not
  after.
- `CsvFitLogger(overwrite=False)` refuses a file with other columns.
- `HierarchicalGraphKoopmanModel.spectrum` with one node type and several relations gave
  wrong eigenvalues unless `koopman_edge_types` was sorted by name. Models now keep these
  relations sorted, so a matrix always belongs to the relation it is labeled with, and
  refuse an operator of your own in another order. Checkpoints with another order load
  with corrected labels and give the same forecasts as before. Unnamed relations are
  sorted too: `r10` comes before `r2`.
- `export_inference_module` refuses hypergraph encoders. It used the pairwise edges as
  hyperedges.
- Physics observables of models with `n_delays > 1` see zeros for missing readings, as
  without delays.
- `dense_hyperedge_normalized_adjacency` returns a copy. Changing the result in place
  changed later results.
- `receptive_field_hops` counts every step of diffusion layers, so `fit` now warns when
  they reach further than the operator.
- `ReactionNetworkBenchmark.generate_from_card` refuses unknown simulators, and
  `ReactionDataset.subset` accepts a boolean mask. It read the mask as indices.
- `prepare_ddp_model` raises an error when `WORLD_SIZE` is set and no process group is
  running. Each process would have trained alone.
- `koopman-graph train` checks `checkpoint.format` before training, not after.
- `koopman-graph` reports a missing PyYAML, a damaged data file, and an incomplete data
  section as an error message instead of a traceback.
- `export_inference_module` works for `koopman="graph"` with bounded matrices, such as
  `koopman_parameterization="stable"`. It raised an error.
- `save` refuses a `GraphKoopmanOperator` with `adjacency="laplacian"`, which could not be
  loaded again. On undirected graphs with one hop, `koopman="hodge"` is the same operator
  and can be saved.
- `mode_amplitudes` raises `DefectiveSpectrumError` when the modes are dependent to
  working precision. It returned amplitudes of any size with only a warning. Many
  defective matrices still give only the warning, because rounding hides the defect.
- `koopman-graph train` is reproducible: `fit.seed` defaults to 0.
- Removed `interop.topologicx.require_topologicx`, which imported a package that does
  not exist.

### Fixed: operators and inference calls

- `koopman_parameterization="stable"` could break its own guarantee in single precision.
  With large parameters, rounding pushed the spectral radius past the bound, in extreme
  cases by orders of magnitude, and continuous generators could get growing modes. The
  matrices are now measured in double precision and corrected when needed; all others are
  unchanged bit for bit.
- Low-rank bilinear control never trained, because both factors started at zero.
- Continuous graph and hetero operators counted per-node bilinear control twice,
  approximated per-node additive control, and ignored the bilinear term in
  `inverse_advance`. All are now exact.
- `ContinuousHeteroGraphKoopmanOperator(sparsity="block_diagonal")` reported a spectrum
  with the relations that its step ignores.
- `koopman_sparsity="distributed"` returned an identity matrix as eigenvectors. It now
  returns the computed modes, one column each.
- With orbit ties and `sparsity="distributed"`, the spectrum and the eigenvalue penalty
  used the first orbit's matrices for every node.
- `inverse_advance` did not undo the step for parametric operators with bilinear
  control, or for equivariant operators given `inverse_matrix`.
- `expm_action` of the matrix-free operators failed in single precision and was wrong
  for large norms; `rmatvec` was wrong for one-way edges.
- `koopman_spectral_clustering` failed for every model with a per-node operator.
- `koopman="hypergraph"` with `koopman_auto_orbits=True` could not be fitted.
- `run_ray_tune(storage_path=...)` failed with current versions of Ray, and changed URIs
  such as `s3://` into local paths.
- `leading_eigpairs` failed for operators with several hops.
- Training with an eigenvalue penalty and `koopman_sparsity="distributed"` failed for
  one-way graphs, node groups, and typed operators.
- `export_onnx` failed for the modules that `export_inference_module` returns. The files
  it writes have not been tested.
- `HierarchicalGraphKoopmanModel.predict` accepts future graphs without node features.
- `compute_card_oracle` works for reactor cards with one fixed input, and
  `integrate_reaction_system` accepts a single time with stiff methods.
- `koopman_parameterization="auxiliary_spectral"` failed with one latent coordinate, and
  with batches of states and controls per node.
- `HeteroGraphKoopmanOperator.reset_parameters` failed with different `latent_dims`.
- Node groups with bilinear control, a single snapshot passed to `fit`, and missing node
  features raise errors that name the problem.
- `save` refuses switched and mixture operators unless they have two matrices, which could
  not be loaded again.
- `compute_isotypic_decomposition` split repeated representations, and `multiplicities`
  repeated `dimensions`.
- `PersistenceRegularizer` passed no gradient.
- `identify_sparse_dynamics`, `KoopmanMPC`, `KoopmanObserver`, and `adapt_step` ran with
  dropout on when the model was in training mode.
- `explain_representation` ignored edge weights and unfroze frozen parameters.
- `fit` with observation masks failed for `HypergraphEncoder` and
  `InvariantGeometryEncoder`.
- `predict_at` drew noise for stochastic models with several edge types.
- `materialize_reverse_relation_edges` dropped edge weights.
- `DelayEmbeddingEncoder` refuses encoders that need hyperedges, faces, positions, or
  typed edges, and `export_inference_module` refuses models that predict their edges.

### Fixed: GPUs and several processes

- With the model on a GPU and the data on the CPU, `encode`, `spectral_residuals`,
  `adapt_step`, `explain_representation`, `decode_mode_shapes`, and the uncertainty tools
  failed. They now move their inputs.
- Operators with orbit ties kept their matrices on the CPU when trained on a GPU.
- On Apple GPUs, `mode_amplitudes` and `spectral_residuals` reported every spectrum as
  defective.
- On Apple GPUs, closed-form identification, conserving decoders, sparse regression, and
  several diagnostics failed for lack of double precision. Those steps now run on the CPU.
- Several processes match one when rollout starts are set and trajectories differ in
  length.
- `run_ray_train_fit_loop` works with `koopman_auto_orbits=True`, adds the rank to the
  seed once, and keeps the record that lets `spectrum` warn after one-step training.
- `average_gradients` can be imported from `koopman_graph.distributed`.
- `fit_with_fabric(devices=2)` stopped with an error because it never launched the other
  processes.
- `tests/known_answers/test_gpu.py` compares GPU and CPU results, and
  `tests/distributed/test_two_workers.py` compares two workers with one process for Ray
  Train, Lightning Fabric, and the Lightning `Trainer`.

### Added: coupling and controls

- `adjacency="laplacian"` for `GraphDMDBaseline` and `GraphKoopmanOperator`: a node
  responds to the sum of differences to its neighbors, as in diffusion, circuits, and
  the swing equation. Spectra are exact, and `"stable"` refuses it because the
  Laplacian has no bound that holds for every graph.
- `GraphDMDBaseline(filter_degree=0)` ignores the graph. Use it as a control.
- Graph-free autoregressions in the PEMS07 benchmark. They match the graph operator,
  so the graph does not help on that dataset, and the documentation says so.

### Documentation

- The transfer benchmark scores the cosine and sine of the oscillators only. It also
  counted their natural frequency, a constant that every model is given, so its errors
  were 5 to 10% too low. A new table compares models fitted to a recording of the
  network itself, where plain DMD is the most accurate on Kuramoto oscillators.
- New landing page and README, an animated forecast on an unseen power grid, and
  figures that come from the scripts in `docs/figures/`. Tests check the numbers
  quoted beside them.
- New page "Koopman operators on graphs": the idea, how to read a spectrum, and why
  learned frequencies and decay rates can differ from the exact ones.
- New notebook `57_grid_waves_unseen_network.ipynb`: fit on small grids, forecast a
  larger one, read its modes, and ask what happens when tie lines are lost.
- The tutorials page is a gallery with one figure per notebook. Notebook text was
  revised, and results are compared with a simple reference.
- The API reference is split into one page per topic with links between types.
- The quickstart, installation, data, FAQ, capabilities, limitations, and guide pages
  were rewritten. Tests run the code on them.
- `pip install "koopman-graph[examples]"` installs what the notebooks import, except the
  solver for notebook 31, which is in the `mpc` extra.
- Docstrings list the errors they raise, and tests compare the parameters and defaults
  that they state with the code.

### Added: reaction-network material

- Example `56_reaction_network_koopman.ipynb`: Michaelis-Menten forecasts with
  polynomial EDMD, DMD, and a neural species-graph model against holding the last
  value; a refitted operator; atom balance with a projection; and a `k_cat` shift.
- `docs/source/reaction.rst` guide page for
  `koopman_graph.datasets.reaction` (cards, encodings, oracles,
  recommended workflow, limitations), linked from the toctree and the
  tutorial gallery.
- FAIR dataset cards for the six reaction-network datasets in
  `docs/source/data.rst` (scope, size, format, units, oracle, source,
  license, limitations, version). The
  Cantera card names its mechanism source: Cantera 3.2.0's `h2o2.yaml`,
  a hydrogen-oxygen submechanism of GRI-Mech 3.0.
- `ReactionNetworkBenchmark.generate_from_card` generates a dataset from
  a card that is not packaged (for example a packaged card with other
  generator parameters); `generate` now calls it. CSTR cards may hold one
  input constant with `controls["fixed"]`.
- `benchmarks/v0.16/`: three reaction-network manifests with compact
  hashed payloads, FAIR cards, and identity-bound summaries
  (`executed=False`). `reaction_michaelis_menten_v1` and
  `reaction_van_de_vusse_dilution_v1` (isothermal CSTR, dilution-rate
  input) are `multiphysics`; `reaction_random_family_v1` (twelve random
  networks at 8, 12, and 16 species, bound through `index.json`) is
  `topology_transfer` with `unseen_n`, `rewire`, and `parameter_shift`.
  `scripts/build_reaction_payloads.py` writes the payloads and `--check`
  compares regenerations within `rtol=1e-5`. CI `benchmark-smoke`
  verifies the new manifests, and `tests/benchmark/test_smoke.py` covers
  both directories.

## [0.16.0] - 2026-10-15

Mass-action reaction-network datasets under
`koopman_graph.datasets.reaction`, with exact oracle references
(equilibria, conservation laws, Jacobian spectra and timescales) for
checking whether a learned latent operator recovers kinetic timescales
and respects conservation. `ReactionNetworkBenchmark` is the only new
name in `koopman_graph.datasets`; the root `__all__`, homogeneous
scientific defaults, and the linear latent operator contract are
unchanged (`koopman=None` still selects `"pernode"`). SciPy and Cantera
stay optional behind the new `[reaction]` / `[cantera]` extras.
`FORMAT_VERSION` stays 1.

### Added

- `koopman_graph.datasets.reaction` subpackage (pure PyTorch unless an
  optional extra is used) with the modules below and packaged FAIR cards
  under `reaction/data/`. Its names are exported from the subpackage;
  only `ReactionNetworkBenchmark` is added to `koopman_graph.datasets`,
  and the root `__all__` is unchanged.
- `koopman_graph.datasets.reaction.system`: frozen `ReactionSystem`
  (reactant / product stoichiometry, mass-action rates and right-hand side,
  stoichiometric matrix, linearity check, optional element matrix and
  per-reaction `ArrheniusParams`, `at_temperature`, dict round trip) and
  `check_element_balance`, which reports per-reaction element residuals
  (open-system source / sink reactions show up as unbalanced). Stored
  tensors are owned copies but not write-protected; treat them as
  read-only.
- `koopman_graph.datasets.reaction.transform`: `LogConcentrationTransform`
  (floored `log c`, its inverse, a below-floor mask, and a serializable
  record of the floor) and `element_balance_violation` for element-total
  drift from a reference state.
- `koopman_graph.datasets.reaction.graphs`: `species_influence_graph`
  (directed species graph matching the mass-action Jacobian's sparsity,
  weighted by linking-reaction count), `reaction_hyperedge_index` (one
  hyperedge per reaction), `reaction_directed_hyperedges` (reactant tail /
  product head incidences), and `species_reaction_bipartite` (PyG
  `HeteroData` with stoichiometric edge weights).
- `koopman_graph.datasets.reaction.integrate`: exact augmented
  matrix-exponential propagation for linear systems (`integrate_expm`,
  `linear_rate_equations`), batched and differentiable torch RK4
  (`integrate_rk4`), SciPy BDF / Radau / LSODA with an exact mass-action
  Jacobian behind a lazy `require_scipy()` guard (`integrate_stiff`;
  `[reaction]` extra), the `integrate_reaction_system` dispatcher
  (`method="auto"`), and `mass_action_jacobian`.
- `koopman_graph.datasets.reaction.catalog`: reference systems with frozen
  default parameters (`first_order_chain`, `reversible_dimerization`,
  `michaelis_menten`, `brusselator`, `lotka_volterra`). Closed systems carry
  an element matrix.
- `koopman_graph.datasets.reaction.oracles`: `conservation_laws` (orthonormal
  left nullspace of `N`), `stoichiometric_rank`, `equilibrium` (exact for
  linear systems, damped non-negative Newton within the compatibility
  class otherwise), and `oracle_spectrum` / `oracle_timescales` /
  `OracleSpectrum`. These give the Jacobian, dynamic eigenvalues with the
  conservation zero modes removed, timescales `-1/Re(λ)`, and flow-map
  eigenvalues `exp(λ Δt)` to compare with a learned discrete operator.
- `koopman_graph.datasets.reaction.random_network`: `sample_random_network`
  builds seeded, element-balanced mass-action networks. Species
  compositions are sampled first, so every candidate reaction conserves
  elements; reaction order is capped at 2 (`max_order=1` gives linear
  dissociation networks); rates are log-uniform. The returned
  `SampledReactionNetwork` records the seed and every sampler parameter.
- `koopman_graph.datasets.reaction.cstr`: `van_de_vusse_cstr` /
  `VanDeVusseCSTR`, a Van de Vusse CSTR with Klatt & Engell (1998)
  Arrhenius kinetics. Reactor temperature and dilution rate are inputs,
  either constant or piecewise-constant schedules. It provides the
  controlled right-hand side, RK4 simulation, and a Newton steady state; the
  nominal point (114.2 °C, `F/V = 14.19 1/h`) gives `c_A ≈ 2.14`,
  `c_B ≈ 1.09`.
- `koopman_graph.datasets.reaction.gillespie`: seeded Gillespie direct-method
  SSA (`gillespie_ssa`, `SSATrajectory`) with mass-action propensities
  (falling factorials, volume scaling) that match the ODE rates, plus
  last-value-hold binning onto a grid (`bin_to_grid`).
- `koopman_graph.datasets.reaction.cantera_io` (lazy `[cantera]` boundary):
  - `load_cantera_mechanism` converts a Cantera gas mechanism (default the
    bundled `h2o2.yaml`, read from the installed package) to a mass-action
    `ReactionSystem` at a reference `(T, P, X)`. Reversible reactions are
    split into forward and reverse. Elementary and mass-action three-body
    reactions convert exactly: `[M]` is expanded into one reaction per
    collider with rate `k ε_s`.
  - Falloff and other state-dependent rates are frozen at the reference
    state, skipped, or rejected (`state_dependent=`); frozen rates with a
    mass-action third body keep the per-collider `[M]` expansion.
    Reactions with non-mass-action `orders` are skipped or rejected
    (orders equal to the stoichiometry convert normally). Rate constants
    are read with Cantera's legacy rate-constant mode off, whatever the
    process setting. Duplicate reactions get unique names. Every frozen or
    skipped reaction is listed in `CanteraProvenance`, which also records
    the Cantera version, mechanism path and SHA-256, the reference state,
    the "illustration only" caveat, and the Cantera citation DOI.
  - `simulate_cantera_reactor` runs constant-pressure or constant-volume
    ideal-gas reactors, adiabatic or isothermal.
  - Also: `require_cantera`, `resolve_mechanism_path` (bare names prefer
    Cantera's bundled data over the working directory), and
    `mechanism_sha256`.
- `[reaction]` extra (`scipy>=1.11.0`) for stiff reaction-network solvers
  and `[cantera]` extra (`cantera>=3.2,<3.3`) for Cantera mechanisms.
- `cantera` pytest marker; marked tests are skipped automatically when the
  `[cantera]` extra is not installed.
- CI test jobs and the release verify job install `[reaction]` and
  `[cantera]`, so `cantera`-marked tests run there.
- `tests/test_import_hygiene.py`: `import koopman_graph` must not load
  SciPy, Cantera, or torchdiffeq.
- `ReactionNetworkBenchmark` (exported from `koopman_graph.datasets` and
  `koopman_graph.datasets.reaction`): card-defined, seeded reaction-network
  datasets.
  - Six packaged FAIR JSON cards under `reaction/data/`:
    `reaction_chain_v1`, `reaction_michaelis_menten_v1`,
    `reaction_brusselator_v1`, `reaction_random_network_v1`,
    `reaction_van_de_vusse_v1` (piecewise-constant temperature /
    dilution-rate controls), and `reaction_cantera_h2o2_v1` (`[cantera]`).
    Each card records the generator, simulator, time grid, seed,
    initial-condition ranges, log floor, graph encoding, oracle references
    (equilibrium, dynamic eigenvalues, timescales, conservation laws),
    units, license, limitations, and Cantera provenance.
  - `generate` returns a `ReactionDataset` (raw `float64` concentrations,
    optional controls, per-trajectory `GraphSnapshotSequence` with species
    nodes, `timestamps`, and global `control_inputs`), with an optional
    Gillespie `simulator="ssa"`. Also: deterministic trajectory `split`, and
    versioned `save` / `load` payloads (`weights_only` loading).
  - `compute_card_oracle` and `scripts/build_reaction_cards.py` (with
    `--check`) regenerate the oracle sections; tests recompute them to catch
    drift.
- Example `55_reaction_network_oracles.ipynb` compares estimators against the
  `ReactionNetworkBenchmark` oracles:
  - exact DMD recovers the chain's `exp(λ Δt)` (errors ~1e-7) and conserves
    mass in rollouts;
  - DMD on the card's log features misses by up to ~0.13;
  - a short `koopman="graph"` fit is approximate, and
    `element_balance_violation` flags its rollout drift;
  - a late-window DMD recovers the Michaelis-Menten slow mode against each
    trajectory's own equilibrium linearization.

  Registered in the PR notebook smoke set and the full `27-55` shard.
- `ReactionDataset.sequence(..., graph_encoding=)` overrides the card's
  encoding (e.g. drop `hyperedge_index` for `DMDBaseline`).
- `eigenvalue_timescales`: `-1/Re(λ)` with numerical zeros mapped to `inf`
  (an optional absolute `zero_tolerance`, else eigensolver round-off
  `100 · eps · max|λ|`); `OracleSpectrum.timescales` uses it with its own
  `zero_tolerance`. `ReactionNetworkBenchmark.generate` refuses a Cantera
  card whose recorded mechanism SHA-256 differs from the installed file.

### Changed

- `STGODEBaseline` now imports `torchdiffeq` on first fit / predict instead
  of at module import, so `import koopman_graph` with `[baselines-ode]`
  installed no longer loads SciPy. A missing `torchdiffeq` is no longer
  cached: installing the extra mid-session takes effect on the next call.
- `uv.lock` relocked; it was missing extras already declared in
  `pyproject.toml` (`export`, `control-lmi`, ...).

### Fixed

- `conservation_laws` returns a canonical basis (Gram-Schmidt in species
  order on the basis-independent projector) instead of whatever an SVD
  returns. With two or more conservation laws the SVD basis differed
  between LAPACK builds, so the Michaelis-Menten, random-network, and
  Cantera cards did not reproduce on Linux CI. Card oracle values change
  only at rounding level (<= 3e-14) apart from the rotated laws.

- `equilibrium` no longer returns a clamped Newton stall that is not
  stationary. It now requires `|dc_s/dt| <= 1e-6 · gross turnover_s +
  1e-12 · (peak initial turnover)` and otherwise raises `RuntimeError`.
  Previously the converted Cantera `h2o2` system could report a
  near-boundary point with one-way flux as its equilibrium.

## [0.15.0] - 2026-08-19

Integration increment on the 0.14 stack: opt-in closed-form
identification, identity-bound benchmark manifests, polynomial graph
filters, Nyquist / conditioning diagnostics, and labeled research MVPs
(graph-state closure, cochain dynamics, matrix-free algebra,
residual-tube MPC). Homogeneous scientific defaults and the linear
latent operator contract are unchanged (`koopman=None` still selects
`"pernode"`). `FORMAT_VERSION` stays 1.

### Added

- README Highlights for opt-in identification (closed-form $K$; default
  Adam `fit` unchanged; rank grid is not Ray Tune) and identity-bound
  benchmarks (`koopman-graph benchmark run` / `verify`; the runner does
  not train or invent MAE / RMSE; not a LibCity / BasicTS host). Featured
  tutorials list examples 47 and 48. Related software names PyDMD and
  kooplearn as flat-vector peers.
- `paper.bib` method keys for the post-0.14 catalog:
  `Guo2025ModularEDMD`, `LibCity2021`, `BasicTS2024`, `kooplearn2026`,
  `PyKoopman2024` (same work as `Pan2024`), and `PyDMD2018`. Existing
  method keys remain cited in source or Sphinx pages. No invented
  forecast numbers.
- Sphinx guides for identity-bound benchmarks, opt-in identification,
  spectral diagnostics, predicted graph dynamics, matrix-free linear
  operators, the spectral-gap criticality monitor, and time /
  parameter conditioning (`docs/source/benchmarks.rst`,
  `identification.rst`, `spectral_diagnostics.rst`,
  `graph_dynamics.rst`, `matrix_free.rst`, `criticality.rst`,
  `time_conditioning.rst`). Narrative only; defaults and
  `FORMAT_VERSION` stay 1. No telemetry download.
- Examples 48 and 51–54: identification report plus residual-aware
  reject of a polluted RMSE-only dictionary; non-normal / Nyquist
  `SpectralDiagnostics` toys; cycle Hodge harmonic split; latent-rank
  recovery on a linear Gaussian embedding; closing-gap criticality
  score (not a certificate). Teaching-thin; no METR-LA download.
- Optional `SpectralDiagnostics` on `KoopmanSpectrum` (`κ(V)` after
  column normalization, per-mode Wilkinson `κ_i`, Frobenius departure
  from normality and a scale-free relative variant, Nyquist frequency
  `1/(2Δt)` in cycles per unit time on discrete spectra, per-mode
  aliasing flags, and `sign(Re λ)`). Populated by `compute_spectrum` /
  `compute_generator_spectrum` (`nyquist_frequency` is `None` on
  generators). Discrete `compute_spectrum` emits one `UserWarning` when
  any mode is Nyquist-adjacent. `implied_timescales` carries the same
  flag without changing the `|λ|` validity window. Not a
  finite-horizon stability certificate, not a sampling-theorem
  identification result, and not on the root façade.
  `mode_amplitudes` warns when `κ(V)` exceeds `CONDITION_WARN`
  (`1e6`) and raises `DefectiveSpectrumError` (a `LinAlgError`) when
  `V` is singular, with a Schur-subspace hint rather than a bare
  `RuntimeError`. `matrix_log(..., defective="error")` (default) raises
  the same error on Jordan / singular eigenbases instead of inverting
  `V`; `defective="schur"` uses SciPy `logm` (CPU; Al-Mohy–Higham).
  Neither path claims that defectivity marks every critical regime.
  `monitor_critical_transition` scores sliding-window spectral-gap
  closure and near-defectivity on a sequence of spectra (positive rate
  means the gap shrank). Diagnostic only — not a Ghosh-grade
  topology-criticality certificate, and not on the root façade.
- Discrete `koopman="graph"` accepts `koopman_filter_degree` (default
  `1`, the one-tap `I⊗K_self + Â⊗K_nbr` map). `P=0` is self only;
  `P>1` is an opt-in monomial `sum_k Â^k ⊗ K_k` with globally shared
  extra hops. Dual random-walk remains an extra direction, not an extra
  hop. `P=1` checkpoints and forwards stay bit-identical. Block-diagonal
  inverse and distributed inverse / Arnoldi require `P=1`; dense inverse
  uses the assembled polynomial. Eligible discrete spectrum uses
  Kronecker `eig(B(λ_i))` with `B(λ)=Σ_k λ^k K_k` for any `P>=0`
  (not a sum of independent factor eigenvalues). Dual / orbit stay
  dense; continuous-graph Kronecker remains one-tap. The helper raises
  `ValueError` for dual adjacency; operator `.spectrum` still
  dense-routes. Kronecker still does not invert or cheapen
  eig-regularization. This does not
  attribute the example-38 path-diffusion gap (hold-out MSE approximately
  0.71 versus 0.019) to hop order.
- `GraphKoopmanModel.fit` warns
  (`ReceptiveFieldMismatchWarning`, off the root façade) when a
  topology-aware encoder mixes more hops than discrete graph
  `filter_degree`. GCN/GAT/SAGE/Transformer stacks count one hop per
  layer; DiffConv counts `num_layers * diffusion_steps`. Encoder
  neighborhood mixing does not compensate for a one-hop Koopman
  factor. The check is warn-only and skips operators without
  `receptive_field_hops`.
- Opt-in `GraphKoopmanModel.fit(..., batch_graphs=True)` collates
  independent homogeneous trajectories into one PyG `Batch` so shared
  `K` applies to the disconnected union with per-graph shifts.
  Reconstruction (and forward consistency when weighted) match the mean
  of the existing per-sequence `MultiTrajectory` loop on modest
  batches. The default Python loop is unchanged. This is vectorization,
  not a new multi-topology capability. Collate types stay off the root
  façade.
- Example 38 adds a hop-matched degree-`P` arm (`P` in `{0, 1, 2}`, 40
  epochs) on the same path-diffusion surrogate as the historical one-tap
  versus joint least-squares comparison (80 epochs, unchanged numbers).
  Example 49 checks Kronecker polynomial spectrum against dense `K_eff`
  on a tiny `P=2` path and exercises the hop-mismatch warning. Neither
  notebook attributes the historical hold-out MSE gap (approximately
  0.71 versus 0.019) to hop order.
- `koopman_graph.identification` closed-form ridge / TLS / constrained
  least-squares solvers and opt-in
  `GraphKoopmanModel.fit(..., identification=IdentificationConfig(...))`
  (off the root façade). Default `identification=None` keeps the Adam
  path and does not import the package. Alternating fit freezes the
  encoder, writes dense per-node `K`, then takes encoder/decoder Adam
  steps. Discrete dense `KoopmanOperator` only; graph / hetero /
  continuous / controlled / delay / windowed / DDP layouts raise.
  `solver="varpro"` raises `NotImplementedError`. After an
  identification fit, `model.identification_report` holds one-step and
  short-rollout latent mean squared error (MSE) plus `ρ(K)`. That
  record is not a Haseli–Cortés, ResDMD, or Lyapunov certificate, and
  is not ResKoopNet residual training.
- Finite-sample subspace invariance leakage `η` via
  `koopman_graph.identification.subspace_invariance_report` (off the
  root façade) and opt-in `evaluate(..., include_invariance=True)` /
  `GraphKoopmanModel.subspace_invariance_report`. Default evaluate
  MAE / RMSE / MAPE are unchanged. The ratio is a truncated-SVD
  projection residual on encoded samples, not a Haseli–Cortés
  invariance-proximity certificate (`HaseliCortes2023`). Discrete
  dense per-node `K` only; graph / hetero / continuous / delay /
  controlled layouts raise. Closed-form `fit` still does not fill
  `IdentificationReport.invariance`.
- Residual-aware dictionary selection
  (`koopman_graph.identification.select_resdmd_gated`, off the root
  façade) and opt-in `ResDMDFitCallback(mode="gate")`. Lowest train
  one-step mean squared error (MSE) wins unless the gate first drops
  candidates whose max finite-dictionary ResDMD residual exceeds
  `1e-2` (same default as `resdmd`).
  `IdentificationConfig.gate_resdmd=True` fills
  `IdentificationReport.spectral` on the final identification `fit`;
  it does not abort training. Default callback mode remains
  `"observe"`. This is not a certified infinite-dimensional residual
  bound.
- `MpEDMDBaseline` (off the root façade): measure-preserving EDMD via a
  Gram-weighted Procrustes polar factor of the dictionary map
  (`Colbrook2023mpEDMD`, doi:10.1137/22M1521407). Same dictionaries and
  Data-only `predict` surface as `EDMDBaseline`. Unitarity is in the
  Gram inner product; this does not obsolete Euclidean conditioning on
  a general directed `K_eff`.
- `GEDMDBaseline` (off the root façade): generator EDMD from supplied
  dictionary derivatives (`Klus2020gEDMD`,
  doi:10.1016/j.physd.2020.132416). `Data.dx_dt` or
  `fit(..., derivatives=)`; polynomial dictionaries only. `K` stores
  the generator `L`. Irregular timestamps do not create `L`. Distinct
  from `identify_sparse_dynamics(..., mode="derivative")`.
- `HankelDMDBaseline` and `HAVOKBaseline` (off the root façade):
  teaching delay-row solvers on flattened snapshots
  (`Arbabi2017HankelDMD`, doi:10.1137/17M1125236;
  `Brunton2017HAVOK`, doi:10.1038/s41467-017-00030-8). Distinct from
  `DelayEmbeddingEncoder`. Optional `history=` supplies older delays
  (oldest → newest); omitted slots are zeros. HAVOK `predict` uses
  forcing `u=0`. Default `n_delays=2`; HAVOK `havok_rank=3` must fit
  inside `min(num_windows, n_delays * state_dim)` at fit.
- `identify_sparse_graph_factors` (off the root façade): STLSQ or
  teaching group-lasso on frozen `K_self` / `K_nbr`, then an
  unpenalized refit (`Brunton2016SINDy`; related literature
  `Pan2021SparseSubspace`, doi:10.1017/jfm.2021.271, not that paper's
  multi-task EDMD pruning). Distinct from `identify_sparse_dynamics`
  and `KoopmanSparsityLoss`, which still ship. Dual random-walk and
  polynomial `P>1` maps are out of scope.
- `select_latent_rank` (off the root façade): VAMP-2, ResDMD elbow, or
  stability-penalized held-out MSE over a truncated-SVD candidate grid
  on frozen encodings (`Wu2020VAMP`; `deeptime2021`,
  doi:10.1088/2632-2153/ac3de0, optional `[msm]` cross-check). Distinct
  from Ray Tune / `koopman_graph.tuning` HPO for encoder `latent_dim`.
  Does not train a model per candidate and does not fill
  `IdentificationReport.selected_rank` on `fit`.
- `ExperimentManifest` (off the root façade): frozen
  `benchmark_manifest_v1` records with dataset SHA-256, ≥3 seeds,
  track-mandatory controls, and non-empty `deviations` for teaching GNN
  methods. JSON always; YAML needs PyYAML (`[cli]`). Distinct from
  LibCity / BasicTS leaderboard hosting. The `[benchmark]` extra is
  empty.
- `koopman-graph benchmark run` / `verify` (off the root façade):
  identity-bound `summary.json` (`benchmark_summary_v1`) with a
  canonical SHA-256. `run` requires `--data` and checks the dataset
  payload digest. `verify` fails on a tampered summary hash. This
  increment does not train models or invent RMSE. The CLI lazy-imports
  `koopman_graph.benchmark` inside handlers only.
- Tracked smoke fixtures under `benchmarks/v0.15/` (telemetry-like,
  multiphysics, topology transfer): hashed UTF-8 stand-ins, FAIR
  cards, and identity-bound summaries. CI job `benchmark-smoke` runs
  `koopman-graph benchmark verify` on those stubs. Not METR-LA
  training and not invented MAE / RMSE.
- Example 47 (`examples/47_benchmark_manifest.ipynb`): CLI walkthrough
  of identity-bound `benchmark run` / `verify` on tracked
  `benchmarks/v0.15/` smoke fixtures. Does not download METR-LA and
  does not invent MAE / RMSE.
- Opt-in `GraphDynamicsConfig` / `GraphStateSnapshot` (package `data`,
  off the root façade). Default `graph_dynamics=None` keeps 0.14 encode
  / decode / advance. When a config is passed, `topology_head` defaults
  to `sparse_candidate` (`candidate_k=8`) via
  `SparseCandidateTopologyHead` (logits on at most `N k` candidate
  pairs, not dense `N×N`). `dense_mlp` keeps `PredictedTopologyHead`
  with an `N` ceiling of 64. Distinct from
  `learn_topology="self_adaptive"` / `AdaptiveAdjacency`. Additive
  format-1 key `graph_dynamics` (absent ⇒ `None`); `FORMAT_VERSION`
  stays 1. When a head is attached and `recursive_training` is true,
  `fit` / `predict` / `evaluate` / UQ use predicted
  `Â_{t+1}=g_φ(z_t)` as sigmoid weights on the candidate COO unless
  `future_topologies` or `topology_policy="hold_last"` is set. Evaluate
  on dynamic sequences injects oracle futures only when that recursive
  path is off. Presence BCE uses a linear per-node head when masks
  exist. Topology / presence terms on `TrainingLossBreakdown` default
  to zero when `graph_dynamics` is unset (`LossWeights` is unchanged).
  `learn_topology="self_adaptive"` cannot be combined with a non-`none`
  topology head. `GraphStateSnapshot` is a supervision record, not a
  replacement for `GraphSnapshotSequence`.
- `JointStateTopologyObserver` (package `adaptation`, off the root
  façade): Kalman filter plus group-sparse `K_self` / `K_nbr` on the
  observed COO, or dense RLS on per-node `K`.
  `claim_homomorphism=True` raises unless the encoder is
  `SeparableDictionaryEncoder` (`encoder_kind="separable"`) and the
  operator is a one-tap graph Koopman operator (Peng, Shen & Zhu,
  arXiv:2606.17797, `Peng2026KoopmanGKFA`). Default GNN encoders mix
  neighbors and are not separable. The observer does not infer a new
  edge set, does not run ADMM on `A`, and does not certify a three-term
  MSE bound. Dual random-walk and `filter_degree != 1` graph maps raise. Class-only
  encoder (no factory `encoder="separable"`). No checkpoint key;
  `FORMAT_VERSION` stays 1. Importing `RecursiveKoopmanAdapter` /
  `KoopmanObserver` does not load `identification`.
- `EntityRemap` (package `data`, off the root façade): injective
  placement of source nodes into a caller-chosen finite `N_max`.
  `entity_ids` names union rows; `index` maps source rows onto that
  union. `apply_snapshot` remaps `x` and `edge_index`.
  `GraphSnapshotSequence` still refuses a changing node count;
  the error names `EntityRemap` and unbounded growth. This is not
  automatic entity resolution. Homogeneous `Data` only. No checkpoint
  key; `FORMAT_VERSION` stays 1.
- `estimate_graphon` / `GraphonEstimate` (package `operators`, off the
  root façade): dense teaching fit of constant, product, or low-rank
  kernels on aligned homogeneous graphs with a shared `N` (ceiling
  256). Constant recovery is the mean off-diagonal edge probability
  (dimensionless). Product recovery uses degree scores
  `û_i = 2 d_i / (N-1)`. Low-rank is a truncated SVD sketch without an
  oracle-quality claim. Sparse-graph graphon theory is refused.
  Recovering a teaching kernel is not a transferability certificate on
  arbitrary sparse sensor graphs (`Ruiz2023Transferability`). Optional
  `positions=` on `sample_graphon_adjacency` holds latents for the
  product oracle. No checkpoint key; `FORMAT_VERSION` stays 1.
- Example 50 (`examples/50_graph_state_closure.ipynb`): opt-in
  predicted topology versus hold-last on a seeded six-node directed
  $G(n,p)$ event.
  A dense stub that scores the post-event graph beats hold-last when
  the target is the model's own oracle one-step forecast. That is a
  wiring check, not a learned-forecast claim. Dense logits permute
  with node order; changing `N` still needs `EntityRemap`.
- Homogeneous `parameter_trajectory` and frozen `ConditioningContext`
  (package `data`, off the root façade): per-snapshot
  `(μ, t, u)` records with caller-defined regime coordinates
  (dimensionless if unspecified) and timestamps in the caller time
  unit. `koopman="switched"` / `"mixture"` remain latent-gated or
  piecewise LTI maps, not `K(μ)` (`Macesic2018Nonautonomous`).
  Carrying parameters does not change the default `koopman=None`
  operator. `FORMAT_VERSION` stays 1.
- Discrete `koopman="parametric"` interpolant `K(μ)=Σ_j α_j(μ) K_j`
  with RBF or simplex weights (`ParametricKoopmanOperator`, off the
  root façade). Distinct from latent-gated switched / mixture. Convex
  combinations preserve dense / row-stochastic / doubly-stochastic
  factors; symplectic / ODO / Schur / dissipative / Lyapunov /
  auxiliary-spectral mixes raise. Export refuses the interpolant.
  Additive checkpoint type string; `FORMAT_VERSION` stays 1.
  `leave_one_regime_out` compares the interpolant to pooled LTI on
  latent pairs.
- Time-of-day recipes `diurnal_control_features` and
  `diurnal_phase_index` (package `data`, off the root façade): Fourier
  sine/cosine columns for existing additive / bilinear control, and
  integer phase bins for a per-step switched `phase_index` that does
  not mutate `mode_index`. Not a calendar serializer and not a
  checkpoint key. Discrete `fit` / `predict_at` still reject
  non-uniform `Δt`; use `dynamics_mode="continuous"` or supply gEDMD
  derivatives (`Klus2020gEDMD`). Irregular timestamps do not create
  `L`.
- Opt-in `DriftDiffusionKoopman` (package `operators`, off the root
  façade): Euler–Maruyama or Yosida step for `dz = Lz dt + F dW`.
  `forward` is the conditional-expectation semigroup; `advance`
  samples a path. Not a factory kind.
  `dynamics_mode="stochastic"` stays diagonal process noise after
  discrete `K`. Not certified SDE theory and not SDMD
  (`Xu2025StochasticSemigroup`, `Zhou2025Yosida`). No checkpoint key;
  `FORMAT_VERSION` stays 1.
- `JointCoverageSpec` (package `uq`, off the root façade) names the
  conformal estimand. Default `target="per_node_marginal"`.
  Simultaneous / event targets and `block!="none"` raise.
  `ConformalKoopmanUQ.coverage` always names the target. Proper
  scores `gaussian_crps`, `gaussian_nll`, and `energy_score` evaluate
  forecasts and do not certify coverage (`Schlembach2025Conformal`).
- `CochainState` and `CochainKoopmanOperator` (package `operators`,
  off the root façade): degree-specific `k<=1` maps on a static
  signed `B_1`. Not a factory kind; default `koopman=None` stays
  `"pernode"`. Distinct from `koopman="hodge"`. Face latents are
  stored, not evolved. `boundary_nilpotency` flags `B_1 B_2 ≈ 0` at
  atol `1e-6` (`Lim2020Hodge`, `TopoX2024`). Feature-axis
  intertwining is a loss. No checkpoint key; `FORMAT_VERSION` stays 1.
- `markov_closure_report` and `FiniteMemoryKoopman` (package
  `analysis`, off the root façade): Ljung–Box-style residual-energy
  whiteness (lags in timesteps) and a convolution
  `z[t+1] = z[t] @ Omega.T + sum_s z[t-s] @ K_s.T`. Not a factory
  kind, not delay embedding, and not HAVOK (`Brunton2017HAVOK`). Not
  Mori–Zwanzig identification (`Lin2021MoriZwanzig`, `Ljung1978Box`).
  Memory-order selection is not implemented. No checkpoint key;
  `FORMAT_VERSION` stays 1.
- `hodge_decompose_modes` and `HodgeModeComponents` (package
  `analysis`, off the root façade): combinatorial Hodge split of
  stored eigenvector columns into gradient / curl / harmonic parts
  on a static signed `B_1` (`k` in `{0, 1}`). Analysis-only — not a
  factory kind, not physical circulation, not `koopman="hodge"`, and
  not TopologicX / sheaf parity (`Lim2020Hodge`, `TopoX2024`). Face
  curl is not shipped. `FORMAT_VERSION` stays 1.
- `order2_cochain_teaching` and `bind_cochain_operator` (package `nn`,
  off the root façade): order-2 filled triangle bound to
  `CochainKoopmanOperator`. `k=2` stored, not evolved. Cell-complex
  teaching ceiling remains `MAX_CELL_COMPLEX_DEGREE` (3). Sheaf
  restriction maps stay learned-optional (default diagonal). Not
  TopologicX / TDA ecosystem parity (`TopoX2024`).
  `FORMAT_VERSION` stays 1.
- `EquivariantKoopmanOperator` adds one `l=2` irrep (`n_tensors`;
  `scale * I_5`) beside the existing `scale * I_3` vector blocks.
  Not a factory kind. Default `E3EquivariantEncoder` still projects
  to invariant scalars. The operator leaf does not import `e3nn`;
  the rotation test uses `[equivariance]`. Not a molecular MD
  production stack (`Thomas2018TFN`, `Geiger2022e3nn`).
  `FORMAT_VERSION` stays 1.
- `MassConservingDecoder`, `PositivityDecoder`, and
  `LinearConservingDecoder` (package `nn`, off the root façade):
  opt-in decoded-space softmax / affine mass, positivity, and
  min-norm `C x = c_0` heads on named channels. Not a factory
  kind and not a checkpoint type string. Latent symplectic `K`
  alone does not conserve decoded mass (`Greydanus2019HNN`).
  IEEE-118 `generate` / `generate_typed` remain Laplacian
  diffusion plus a load ramp — not AC power flow.
  `FORMAT_VERSION` stays 1.
- `LinearOperatorProtocol` with
  `PolynomialGraphLinearOperator` and
  `MatrixFreeGraphLinearOperator` (package `operators`, off the
  root façade): common `matvec` / `rmatvec` / `solve` /
  `expm_action` / leading eigpairs / residual norms wrapping a
  degree-`P>=2` graph polynomial and the existing one-tap
  `matrix_free` path. Dense assembly is refused when `N·d`
  exceeds `MAX_DENSE_LINEAR_OPERATOR_SIZE` (4096). Trainer DDP
  does not shrink that representation. Kronecker exact spectrum
  remains a special case. Not a factory kind.
  `FORMAT_VERSION` stays 1.
- `TubeKoopmanMPC` and `TubeMPCReport` (package `mpc`, off the
  root façade): residual-tube tightening from conformal quantiles
  or ensemble residual radii on additive discrete plants.
  Closed-loop `evaluate` reports constraint-violation rate,
  feasibility rate, and quadratic stage cost against the nominal
  output boxes — not tracking MSE alone. Local decoder
  linearization is unchanged. Not a chance-constraint solver,
  not a recursive-feasibility or Lyapunov closed-loop
  certificate, and not Zhang et al. r-KMPC with an offline
  ancillary law (`Zhang2022TubeMPC`). Bilinear / networked /
  continuous plants raise. Not a factory kind.
  `FORMAT_VERSION` stays 1.
- Labeled synthetic SCM interventions (package `analysis`, off the
  root façade): `teaching_three_node_scm` and
  `recover_synthetic_interventional_edges` recover a known
  do-edge `0 → 1` on a three-node linear Gaussian fixture.
  `granger_latent_influence` remains **non-interventional**.
  Not a factory kind and not field-data causal discovery.
  `FORMAT_VERSION` stays 1.

### Changed

- Example 22 discussion, gallery caption, and `limitations.rst` cite the
  saved GraphKoopman-leading aggregate RMSE (0.6551 vs 0.7076 / 1.0754 /
  0.9036 for STGCN / DCRNN / Graph WaveNet) with unequal-budget and
  teaching-baseline caveats. Examples 37/38 keep negative transfer and
  the one-tap versus joint-LS gap as allowed outcomes, not SOTA.
- `limitations.rst` re-homes the post-0.14 honesty ceilings on one
  page: one-hop default versus polynomial opt-in; Nyquist and
  non-normal diagnostics; node versus cochain; uniform discrete
  `Δt`; identification versus Adam; graph-state fixed-union;
  mpEDMD versus `SpectralDiagnostics`; decoded constraint heads;
  matrix-free eligibility; criticality as a non-certificate;
  example 22 ranking; and the example-38 joint-LS gap not
  attributed to hop order. Neighbor-factor isotypic tying remains
  shipped. Negative transfer and null ablations stay allowed.
- CI and release workflows pin `astral-sh/setup-uv` 10.0.1 (v10
  disables the default cache on `release` events).

### Security

- Locked `aiohttp` 3.14.2 → 3.14.3 (indirect extra;
  `GHSA-cq5v-8q36-5273`, out-of-bounds heap read on a malformed
  chunked HTTP response).

### Fixed

- `markov_closure_report` imports SciPy inside the χ² evaluation so
  `import koopman_graph` no longer requires the `[dev]` / `[mpc]`
  extra. That unblocks the CLI-only benchmark-smoke job and the
  docs extra Sphinx build.
- `LinearConservingDecoder` projects onto `Cx = c_0` through the
  Gram system `C C^T` instead of a fat `lstsq`. On Linux CPU GELS
  the old path could leave an O(1) residual on later rows while
  the first equation looked exact.
- Example 48 compares rotation leakage to 1 within `1e-8` rather
  than requiring a bitwise `1.0`.

### Notes

- Factory defaults are unchanged vs 0.14.0 (`koopman=None` →
  `"pernode"`; `sparsity="dense"`; AMP off). `FORMAT_VERSION` stays 1.
- Zenodo version DOI:
  [10.5281/zenodo.22045904](https://doi.org/10.5281/zenodo.22045904).

## [0.14.0] - 2026-08-13

Remaining-limits close-out on the 0.13 stack: opt-in operator families,
analysis extras, scale helpers, protocol-matched evaluation, and restricted
export. Homogeneous scientific defaults and the linear latent operator
contract are unchanged (`koopman=None` still selects `"pernode"`).

### Added

- Discrete parameterizations `row_stochastic`, `doubly_stochastic`
  (finite Sinkhorn), and `symplectic` (even `latent_dim`). Constraints
  apply to parameterized `K`, not decoded `x`.
- Bilinear `KoopmanMPC` sequential-linearization (iterated QP) on per-node
  discrete operators; additive mode still solves one QP.
- Factory kinds `koopman="switched"`, `"mixture"`, and `"hodge"`, plus
  `PredictedTopologyHead` (AdaptiveAdjacency remains static Graph WaveNet).
- Equivariant block `K` (`EquivariantKoopmanOperator`) and
  `E3EquivariantEncoder(..., project_invariants=False)`; isotypic /
  orbit neighbor-factor tying.
- Cell-complex degree cap 3; `[tdl]` TopologicX incidence bridge;
  `[tda]` 0-d persistence and `PersistenceRegularizer`.
- Matrix-free hypergraph (Zhou-symmetric) and continuous-graph distributed
  paths; `scipy.sparse` helper; cluster subgraph sampler; injective
  `remap_node_features`; opt-in `KOOPMAN_GRAPH_MULTINODE=1` Ray recipe.
- `evaluate(..., include_resdmd=True)`, `ResDMDFitCallback`, Kronecker
  dispersion plots, Granger-style causal MVP, optional `[control-lmi]`.
- `LeaderboardProtocol` (distinct from teaching `ForecasterProtocol`),
  STAEformer-class and spatiotemporal SSM teaching ports, Fourier neural
  operator encoder, ERA5-slice card, alanine-dipeptide teaching card.
- Restricted `koopman_graph.export` (`torch.export` / TorchScript; ONNX
  behind `[export]`), SVD `K` compression, in-tree FedAvg, FDI feature
  corruption, and a `K^2` VAE MVP (`[probabilistic]`).
- Sphinx graphon page plus `sample_graphon_adjacency`.

### Changed

- `explain_representation` accepts delay embeddings and additive control
  when the explainer algebra is defined (hetero / hypergraph / adaptive
  remain rejected).
- README and Sphinx quickstart keep the default constructor and add a
  second `koopman="graph"` snippet.
- `limitations.rst` retires closed 0.13 bullets and records new ceilings
  (finite ResDMD, TDA extra, federated-not-DP, restricted export,
  leaderboard-not-SOTA, alanine-not-Folding@home).
- Tests live in subdirectories that follow `src/koopman_graph/` packages.
  Version-named coverage dump files were split into module-named tests.
- Orbit neighbor-factor tying reuses the representative `K_nbr` /
  `K_hedge` module so a one-orbit graph matches the shared parameter
  count. Dual `K_bwd` and hetero `K_r` stay globally shared.

### Notes

- New operator kinds round-trip `safetensors_v1`; custom injected modules
  remain non-round-trippable. `FORMAT_VERSION` stays 1.
- Export refuses hetero / hypergraph / control / switched. Federated
  averaging is not DP-SGD. Windows remains out of the CI matrix.

## [0.13.0] - 2026-08-12

Ops-and-trust release on the 0.12 stack: default safetensors checkpoints,
fit callbacks and tracking adapters, a config-driven CLI, thin Ray Tune
helpers, homogeneous representation-level explainability, and a broader CI
matrix. Homogeneous scientific defaults and the linear latent operator
contract are unchanged.

### Added

- Default checkpoint container ``safetensors_v1`` (directory or ``.kgckpt`` /
  ``.zip`` bundle) with ``meta.json`` / ``config.json`` /
  ``model.safetensors``. Core dependency ``safetensors>=0.4``. Load
  auto-detects the safe layout and legacy format-1 ``.pt`` pickles. See
  ``SECURITY.md`` and Sphinx serialization docs.
- Optional ``.kgckpt`` zip packaging of the safetensors directory layout.
- Fit callback protocol (``FitCallback`` / ``NoOpFitCallback``) wired through
  ``run_fit_loop`` and ``GraphKoopmanModel.fit(..., callbacks=)``. In-tree
  ``CsvFitLogger`` and optional ``TensorBoardFitLogger``; W&B / MLflow remain
  examples-only DIY (no cloud SDK pins).
- Console script ``koopman-graph`` with ``train`` / ``predict`` subcommands,
  JSON configs in core and optional YAML via ``[cli]`` (PyYAML). Sphinx
  ``cli`` page and ``examples/cli/`` smoke config.
- Power-user ``koopman_graph.tuning``: ``fit_history_metrics``, lazy
  ``run_ray_tune``, and example search-space scaffolds. Ray Tune example
  script migrated; Optuna stays examples-only.
- Homogeneous ``explain_representation`` /
  ``RepresentationExplanation`` (GNNExplainer by default; optional Captum
  integrated gradients via ``[explain]``). Interpretive / non-causal masks;
  not ResDMD and not ``ModeEnergyAttribution``. Tutorial
  ``examples/46_representation_explain.ipynb``. Bib keys
  ``Ying2019GNNExplainer``, ``Sundararajan2017IntegratedGradients``.
- CI: Ubuntu pytest on Python 3.10, 3.11, and 3.12 (coverage on 3.12);
  macOS core smoke on 3.12 with
  ``-m "not slow and not distributed and not ray"`` (hard-fail). Notebook
  push shards extended through ``46_*``.

### Changed

- **Behavior change:** ``Model.save`` / the default checkpoint path write
  ``safetensors_v1`` instead of a pickle-only format-1 ``.pt``. Pass
  ``format="legacy_pt"`` only when you intentionally need the legacy pickle
  layout. Prefer loading trusted ``legacy_pt`` files only (see
  ``SECURITY.md``).

### Notes

- Portable inference export (TorchScript / ``torch.export`` / ONNX) is
  **not** shipped in 0.13.0 (Phase 83 cut-candidate). Training checkpoints
  (``safetensors_v1``) remain the supported weight-sharing path; ONNX stays
  deferred.
- Windows is best-effort community support and is not in the CI matrix.
- Representation explain remains a homogeneous MVP (rejects hetero /
  RelGraph / hypergraph / adaptive topology / delays / controls).
- Homogeneous training defaults are unchanged relative to 0.12.0.

## [0.12.0] - 2026-08-05

Scale-and-honesty release on the 0.11 stack: Kronecker-sum exact spectrum
for eligible networked graph operators, and docs-only topology-criticality
honesty. Homogeneous scientific defaults and the linear latent operator
contract are unchanged.

### Added

- Exact Kronecker-sum spectrum path for eligible discrete and continuous
  graph operators (`koopman_graph.operators.kronecker_spectrum`;
  `GraphKoopmanOperator.spectrum` /
  `ContinuousGraphKoopmanOperator.spectrum`). Eligibility requires a
  shared self factor, `adjacency` in `{"symmetric", "random_walk"}`, and
  `sparsity` in `{"dense", "block_diagonal"}`. Eigenvalues and ambient
  eigenvectors match the dense assembly oracle within float tolerance on
  path/ring fixtures.
- Three-path spectrum contract: distributed leading-modulus Arnoldi
  (discrete / multiplex hetero), Kronecker-sum exact reduction when
  eligible, otherwise dense assembly. Continuous `distributed` has no
  Arnoldi spectrum path and uses dense `L_eff`.
- Sphinx Scale / architecture / FAQ prose distinguishing the three
  spectrum paths and residual dense ceilings for exact inverse, Jacobi /
  Richardson, and eig-regularization hinges. Tutorial
  `examples/29_large_graph_block_diagonal.ipynb` records a dense vs
  Kronecker spectrum timing probe at the existing probe \(N\).
- Topology-criticality honesty in limitations (cross-linked from
  architecture / capabilities), with `paper.bib` entry `Ghosh2025`.
  Tutorial `examples/18_networked_koopman_dynamic_topology.ipynb` notes
  that dynamic topology remains mechanical (no spectral-degeneracy /
  early-warning diagnostic API).

### Notes

- Kronecker reduction applies to **spectrum only**. Exact inverse /
  Jacobi / Richardson and eig-regularization hinges remain dense
  \((N\cdot d)\) ceilings.
- No Kronecker-style spectrum for hetero / hypergraph ambient operators
  in this release.
- Homogeneous training defaults are unchanged relative to 0.11.0.

## [0.11.0] - 2026-08-02

Domain-and-structure release on the 0.10 stack: measured topology transfer,
directed hypergraph incidence, Ray Train model DDP, fixed-union presence-mask
churn, teaching traffic forecaster ports, in-repo sheaf / cell-complex MVPs,
GraphVAMP + molecular teaching path, and exact-automorphism isotypic
self-block ties. Homogeneous scientific defaults and the linear latent
operator contract are unchanged.

### Added

- Public measured cross-topology transfer API
  (`koopman_graph.analysis.evaluate_topology_transfer` /
  `TopologyTransferReport`) with mandatory `pernode` control; negative
  transfer advantage is a valid outcome. Tutorial
  `examples/37_cross_topology_transfer.ipynb` calls the API.
- Directed hypergraph incidence modes on
  `HypergraphKoopmanOperator`: `zhou_symmetric` (default),
  `forward_random_walk`, `dual_random_walk` (factory
  `koopman_hypergraph_incidence_mode`). Forward walk follows Ducournau &
  Bretto (`Ducournau2014DirectedHypergraphs`); encode/advance orientations
  may differ by design.
- Optional Ray Train model-DDP fit path
  (`koopman_graph.distributed.run_ray_train_fit_loop`, `[ray]` /
  `[distributed]` with `ray[train]`). Distinct from
  `fit_ensemble_with_ray` (ensemble *members*). Native DDP / Fabric remain
  the recommended multi-GPU defaults; multi-node Ray Train is outside CI.
- Fixed-union node churn: `allow_node_churn` + `presence_masks` at capacity
  \(N_{\max}\) (typed hetero peers included). Losses ignore inactive nodes;
  matvecs stay at capacity. Tutorial
  `examples/41_node_churn_presence_masks.ipynb`.
- Teaching traffic forecaster ports with `ForecasterProtocol` deviation
  tables: `AGCRNBaseline` (`Bai2020AGCRN`), `MTGNNBaseline`
  (`Wu2020MTGNN`), `STGODEBaseline` (`Fang2021STGODE`; optional
  `[baselines-ode]`), `GraphCastBaseline` (`Lam2023GraphCast`; small-mesh
  weather teaching slice). Tutorial
  `examples/42_traffic_teaching_baselines.ipynb`.
- Sheaf and cell-complex encode/decode MVPs (`encoder="sheaf"` /
  `"cell_complex"`; `Hansen2020SheafNeuralNetworks`,
  `Bodnar2022NeuralSheaf`, `Bodnar2021CWNetworks` motivation). Same linear
  Koopman head as GNN / simplicial-1. Tutorial
  `examples/43_tdl_sheaf_cell_ablation.ipynb`.
- Contact-graph GraphVAMP teaching baseline (`GraphVAMPBaseline`) with
  synthetic molecular oracle under `koopman_graph.datasets.molecular` and
  optional deeptime interop (`koopman_graph.interop`, `[msm]` / `[md]`).
  Positioning relative to GraphVAMPnets (`Ghorbani2022GraphVAMPNet`) /
  VAMPnets (`Mardt2018VAMPnets`, `Wu2020VAMP`). Tutorial
  `examples/44_graphvamp_md.ipynb`.
- Exact-automorphism isotypic self-block ties
  (`koopman_symmetry="isotypic"`; `compute_isotypic_decomposition`;
  textbook \(K_n\) / \(C_n\) oracles — `Serre1977LinearRepresentations`).
  Tutorial `examples/45_isotypic_symmetry.ipynb`. Neighbor-factor
  (\(K_{\mathrm{nbr}}\)) isotypic tying was not included in 0.11.0; it
  shipped in 0.14.0.
- Sphinx: rewritten `limitations.rst` / `capabilities.rst`, architecture
  v0.11 map, FAQ (Ray Train choice, transfer honesty, teaching vs
  leaderboard), API / installation extras, molecular dataset card and
  presence-vs-observation mask semantics, tutorials 37 / 41–45.

### Notes

- Teaching baselines are **not** LibCity / BasicTS leaderboard reproductions.
  GraphCast is **not** a PEMS sensor-graph forecaster and **not** ERA5-scale
  production training.
- Presence-mask churn is a fixed-union \(N_{\max}\) MVP — not unbounded
  open-world graph growth.
- Sheaf / cell MVPs are **not** full TopologicX / cellular TDL parity. An
  optional richer external-complex bridge was **cut** for this release.
- GraphVAMP path is teaching / diagnostic — not Folding@home-scale MD, not
  a PyEMMA replacement. A public alanine-dipeptide loader was **cut**; CI
  uses the synthetic two-state oracle.
- Isotypic mode requires exact Aut (pynauty); WL methods are refused. Do
  not read orbit-label ties as isotypic reduction. Sample-efficiency wins
  are not guaranteed.
- Dense \(N\cdot d\) (or \(N_{\max}\cdot d\)) ceilings are unchanged by
  trainers or presence masks.
- Remaining honesty boundaries (leaderboard protocols, multi-node Ray Train,
  infinite-dimensional ResDMD, equivariant latent \(K\), full DPK /
  \(K^{2}\)VAE, etc.) are listed in Sphinx `limitations` without a deferred
  roadmap of the same shipped items.
- Zenodo version DOI:
  [10.5281/zenodo.21763908](https://doi.org/10.5281/zenodo.21763908).

## [0.10.0] - 2026-08-01

Heterogeneous-operator completion, matrix-free sparsity, ResDMD MVP,
classical DMD peers, and topology-blind VAMP-2 precursor. Homogeneous
defaults and the 0.9 RelGraph hetero path remain the baseline; shared-\(d\)
bit-compat is preserved where rectangular maps are not requested.

### Added

- Windowed hetero `fit`, opt-in reverse-relation synthesis
  (`synthesize_reverse_relations` / `synthesize_reverse_edge_types`), and
  continuous hetero dynamics (`dynamics_mode="continuous"`).
- Per-type latent widths \(d_\tau\) with rectangular relation maps \(K_r\);
  joint structural certificate on \(\rho(K_{\mathrm{eff}})\) (Gershgorin-style
  bound via `stability_certificate`, distinct from factor-wise proxies).
- Hetero parity for conformal UQ, `GraphKoopmanEnv`, hierarchical models
  (multiplex union-bank and typed per-type pooling; hetero ``fit`` uses
  ``hold_perm``), and evaluate paths; hetero orbit ties
  (`koopman_auto_orbits`).
- Operator flag `sparsity="distributed"`: matrix-free matvec path (Lanczos /
  Arnoldi spectrum with `num_modes`; multi-step Neumann / fixed-point
  inverse). Distinct from multi-GPU *trainer* extras.
- Finite-dictionary ResDMD MVP (`koopman_graph.analysis.resdmd`) and
  resolvent-norm grid (`pseudospectra`); tutorial
  `examples/40_resdmd_pseudospectra.ipynb`. Remains separate from
  diagnostic `spectral_residuals`.
- Bayesian Laplace UQ over operator factors (`koopman_graph.uq.bayesian`)
  and opt-in stochastic latent dynamics; Ulam-style transfer-operator
  baseline.
- Dask materialization helpers (`koopman_graph.distributed.dask_prep`,
  `[dask]` extra) — prep only; no Dask training loop.
- Classical DMD family peers: fbDMD, tlsDMD, optDMD, streaming DMD,
  depth-2 mrDMD; EDMD Nyström / random-feature approximations.
- Simplicial-1 / Hodge encode path (`encoder="simplicial"`); Tier A
  `InvariantGeometryEncoder` (rotation-invariant features; not equivariant
  \(K\)).
- Optional Tier B `E3EquivariantEncoder` via `e3nn` (`[equivariance]`
  extra): steerable encode to invariant scalar latents for linear \(K\)
  (still **not** an equivariant operator). Citations: `Thomas2018TFN`,
  `Geiger2022e3nn`.
- Topology-blind VAMP-2 precursor (`vamp2_score` / `LossWeights.vamp2`,
  optional `[msm]` deeptime oracles) — not GraphVAMPnets / MD toolchain.
- Sphinx: limitations **0.11 roadmap**, capabilities / architecture / FAQ /
  API / tutorials updates for the 0.10 surface.

### Notes

- Dense \(N\cdot d\) (or \(\sum_\tau N_\tau d_\tau\)) assembly ceilings still
  apply when spectrum / inverse require a dense effective matrix; the
  matrix-free path avoids assembly only under `sparsity="distributed"`.
- ResDMD MVP is finite-dictionary only (Colbrook & Townsend / related
  residual DMD literature; keys `ColbrookTownsend2023ResDMD`,
  `Colbrook2023ResidualDMD`). Do not treat `spectral_residuals` as ResDMD.
- VAMP-2 precursor cites Wu & Noé (`Wu2020VAMP`) and Mardt et al.
  (`Mardt2018VAMPnets`); it is not a GraphVAMPnets or MSM production stack.
- **0.11 targets (high level):** variable node cardinality / churn, directed
  hypergraph incidence modes, public cross-topology transfer API, sheaf /
  cell TDL, GraphVAMPnets + MD/MSM toolchains, Ray Train as model DDP,
  isotypic symmetry / equivariant \(K\).
- Zenodo version DOI:
  [10.5281/zenodo.21752937](https://doi.org/10.5281/zenodo.21752937).

## [0.9.0] - 2026-07-30

Opt-in heterogeneous / multiplex graph Koopman operators and RelGraph
encode/decode, composed with the 0.8 trainer adapters. Homogeneous defaults
unchanged.

### Added

- `HeteroGraphSnapshotSequence` and typed stacked latent layout helpers
  (`koopman_graph.data.hetero_layout`) for PyG `HeteroData` multiplex /
  multi-node-type sequences at a shared latent width \(d\).
- R-GCN-lite `RelGraphEncoder` / `RelGraphDecoder` and
  `HeteroGraphKoopmanOperator` via factory `koopman="hetero_graph"`
  (\(K_{\mathrm{eff}} = I\otimes K_{\mathrm{self}} + \sum_r \widehat{A}_r
  \otimes K_r\); optional `relation_tying="basis"`).
- Optional `HGTEncoder` / `HGTDecoder` under `koopman_graph.nn` (PyG
  `HGTConv`; not factory defaults).
- Hetero composition with native DDP (`strategy="ddp"`), Lightning Fabric,
  optional Lightning `Trainer`, and Ray ensemble helpers; exposed
  `find_unused_parameters` (default `True` for RelGraph hetero stacks).
- Interpretive `attribute_mode_energy` / `ModeEnergyAttribution` in
  `koopman_graph.analysis`.
- Typed IEEE-118 topology helpers and tutorial
  `examples/39_heterogeneous_relational_koopman.ipynb`.
- Sphinx: limitations / FAQ / capabilities / architecture / API updates for
  hetero and trainer composition.

### Notes

- Dense \(N\cdot d\) spectrum / inverse ceilings are unchanged by multi-GPU
  *trainer* orchestration. Do not confuse trainers with the unimplemented
  operator flag `sparsity="distributed"`.
- Factor-wise Schur / Lyapunov / dissipative modes do **not** certify
  \(\rho(K_{\mathrm{eff}})\). Relational factorization must earn its keep in
  ablations (negative results allowed).
- Deferred: per-type \(d_\tau\), auto reverse relations, continuous hetero
  operators, env / conformal / hierarchical hetero parity, joint structural
  certificates.
- Zenodo version DOI:
  [10.5281/zenodo.21711185](https://doi.org/10.5281/zenodo.21711185).

## [0.8.2] - 2026-07-28

Second patch re-release for Zenodo GitHub archival after tag `0.8.1` failed
with the same missing-zip ingest error (`KoopmanGraph-0.8.1.zip`, draft
`21656413`). No scientific API changes relative to 0.8.0.

### Notes

- Zenodo version DOI (manual upload after GitHub→Zenodo ingest failures):
  [10.5281/zenodo.21682959](https://doi.org/10.5281/zenodo.21682959).

## [0.8.1] - 2026-07-28

Patch re-release so Zenodo can archive the 0.8.0 software surface after the
GitHub→Zenodo webhook for tag `0.8.0` failed during Zenodo downtime (draft
ingest missing `KoopmanGraph-0.8.0.zip`). No scientific API changes relative
to 0.8.0.

### Notes

- Zenodo ingest for this tag later failed (missing `KoopmanGraph-0.8.1.zip`);
  see 0.8.2 for the follow-up archive retry.

## [0.8.0] - 2026-07-28

Optional multi-process / multi-GPU *trainer orchestration* around the same
scientific fit loop. No claimed wall-time percentages. Operator flag
`sparsity="distributed"` remains unimplemented and unrelated.

### Added

- Power-user package `koopman_graph.distributed`: rank / world-size helpers,
  `seed_everything`, `DistributedWindowSampler`,
  `shard_sequences_for_rank` (off root `__all__`).
- Native PyTorch DDP via `run_ddp_fit_loop` and
  `GraphKoopmanModel.fit(..., strategy="ddp")` (core install; typically
  `torchrun`). Example: `examples/scripts/ddp_fit_torchrun.py`.
- Lightning Fabric adapter `fit_with_fabric` (`[lightning]` extra).
- Optional Lightning `Trainer` sugar: `KoopmanLightningModule` with
  `export_format1_checkpoint` (`[lightning]`; prefer Fabric / DDP for
  full loss schedules and rank-aware sampling).
- Ray parallel ensemble member fits: `fit_ensemble_with_ray` and
  `EnsembleGraphKoopmanModel.fit(..., parallel_backend="ray",
  member_factory=...)` (`[ray]`; sequential ensemble fit remains the
  default). Does not change UQ coverage guarantees.
- Examples-only Ray Tune script
  `examples/scripts/ray_tune_koopman_example.py` (search space stays in
  the script; no library Tune / AutoML API).
- Optional extras `lightning`, `ray`, reserved `dask`, and meta
  `distributed` (Lightning + Ray + Dask pins).
- Sphinx: installation extras, capabilities (Distributed training),
  limitations / FAQ (multi-GPU, sparsity disambiguation, Dask pattern),
  architecture (`distributed/` layout and dependency rule), tutorials
  scripts pointer.

### Changed

- `GraphKoopmanModel.fit` accepts optional `strategy="ddp"` that
  delegates to `run_ddp_fit_loop` without importing Lightning into
  `model/`. Default `fit` / `run_fit_loop` remain single-process.
- Format-1 checkpoints from DDP / Trainer paths snapshot the unwrapped
  module (no `module.` prefix).

### Notes

- **Dask:** docs-only in 0.8.0; `[dask]` extra reserved; no library
  `dask_prep` API and no Dask training loop (offline materialization in
  user code only).
- **Ray Train** as a multi-GPU *model* DDP backend is out of scope; use
  native DDP or Fabric.
- Data-parallel training does **not** reduce dense \(N \cdot d\)
  operator ceilings.
- Multi-process smoke tests are opt-in
  (`KOOPMAN_GRAPH_DISTRIBUTED_TESTS=1`); default CI stays single-process.

## [0.7.1] - 2026-07-27

Performance and training-path reuse. Same public scientific defaults; no
claimed wall-time percentages.

### Added

- Opt-in CUDA automatic mixed precision on ``GraphKoopmanModel.fit`` /
  ``run_fit_loop`` (``use_amp``, ``amp_dtype``; FP32 fallback on CPU/MPS).
- Hierarchical ``pool_schedule="hold_perm"`` to amortize TopK / SAG
  pooling across a sequence (default remains ``"per_snapshot"``).
- ``clear_hyperedge_cache`` for the ephemeral Zhou ``Ĥ`` cache; DiffConv
  ``clear_support_cache`` for diffusion supports.

### Changed

- ``compute_training_loss`` shares sequence latents across pair terms
  (``SequenceLatentCache``); reconstruction / PDE / worst-case terms share
  one-step predictions when composed together.
- Networked dense inverse, continuous ``Φ`` / ``L_eff``, structural ``K`` /
  ``L``, and low-rank bilinear assemblies reuse ephemeral keyed buffers
  within an evaluation (not checkpointed).
- Self-adaptive topology materializes at most once per top-level
  ``forward`` / ``encode_rollout_origin``; multi-start rollout encodes each
  distinct origin once.
- Fit / epoch loops use ``zero_grad(set_to_none=True)``.
- Sphinx docs: Scale / Training performance / architecture contracts / FAQ
  entries for large-``N`` cost, ``block_diagonal``, AMP, hierarchical pool
  schedule, and hypergraph ``Ĥ`` caching.

## [0.7.0] - 2026-07-26

### Added

- Held-out data-driven spectral residuals
  (``koopman_graph.analysis.spectral_residuals``,
  ``SpectralResidualReport.trustworthy_mask``) and optional
  ``plot_spectrum(..., annotate_untrustworthy=True)`` overlay. Diagnostic
  in the learned latent / observable space — not a certified ResDMD bound.
- Pairwise graph / continuous-graph ``adjacency`` modes:
  ``"symmetric"`` (default), ``"random_walk"``, and ``"dual_random_walk"``,
  with factory ``koopman_adjacency`` and format-1 ``config.adjacency``.
  Row-walk normalization helpers live in ``koopman_graph.graph_utils``.
- Long-horizon statistics leaf ``koopman_graph.statistics`` (Welch PSD,
  ``spectral_distance``, ``invariant_measure_distance``, Rosenstein
  ``largest_lyapunov_exponent``, ``LongHorizonReport``). Power-user only;
  off root ``__all__``.
- Conformal ``score="node_wise"`` with optional ``neighbor_smoothing``;
  calibration payload kind ``ConformalKoopmanUQ.calibration.v2``. Legacy
  ``score="per_node"`` (max-pool) retained.
- Classical DMD-family ``rank="auto"`` (Gavish–Donoho median threshold) with
  recorded ``selected_rank``.
- Public scope page ``docs/source/limitations.rst`` (linked from README and
  the Sphinx toctree).
- Tutorials: residual / spurious-mode section on notebook 07; long-horizon
  PSD / W1 on notebook 24; ``37_cross_topology_transfer.ipynb``;
  ``38_operator_factorization_ablation.ipynb``.

### Changed

- Undirected-symmetric coupling is no longer the unconditional graph-operator
  contract; directed modes are first-class (see architecture / FAQ).
- JOSS ``paper.md`` wording: compositional / networked Koopman citations are
  inspiration for factorized self/neighbor blocks, not a demonstrated
  cross-``N`` transfer claim.
- Chaotic-benchmark guidance: report distributional statistics alongside
  short-horizon RMSE past the predictability horizon.
- Notebook ``24_nonlinear_chaotic_benchmarks.ipynb`` follows the nine-section
  scientific-notebook arc (Setup through Further reading), cites Li (2017) /
  Lorenz (1996) in Further reading, and documents CI-budget ranking caveats.

## [0.6.0] - 2026-07-25

### Added

- Hypergraph encode / decode / operator path: optional
  ``hyperedge_index`` / ``hyperedge_weight`` on
  ``GraphSnapshotSequence``, root ``HypergraphEncoder`` /
  ``HypergraphDecoder``, and ``HypergraphKoopmanOperator``
  (``koopman="hypergraph"``).
- Self-adaptive pairwise topology via ``AdaptiveAdjacency`` and
  ``learn_topology="self_adaptive"``.
- Large-graph training aids: ``sparsity="block_diagonal"`` for graph /
  hypergraph / continuous-graph operators and neighbor-sampling
  mini-batches (hypergraph shares the graph Jacobi approximate inverse
  via Zhou ``Ĥ``; forward advance unchanged vs ``dense``).
- ``GlobalLocalKoopmanOperator`` (``koopman="global_local"``) and
  ``ContinuousGraphKoopmanOperator`` (continuous networked generator;
  dense ``N·d`` cost caveat documented).
- Symmetry-adapted orbit ties for ``K_self``
  (``koopman_auto_orbits`` / ``koopman_orbit_partition``) behind the
  optional ``[symmetry]`` extra (``networkx``).
- Analysis helpers: SINDy sparse identification, Koopman spectral
  clustering, and DMD-style coupling estimation under
  ``koopman_graph.analysis``.
- Split / ACI conformal prediction via ``ConformalKoopmanUQ``.
- Receding-horizon ``KoopmanMPC`` under ``koopman_graph.mpc`` with the
  optional ``[mpc]`` (OSQP) extra and conformal constraint tightening.
- PEMS traffic and SocioPatterns contact-epidemic dataset loaders,
  download scripts, and FAIR dataset cards (``docs/source/data.rst``).
- Tutorials ``examples/27``–``36`` covering the surfaces above.
- Optional extras ``[mpc]`` and ``[symmetry]``; core
  ``import koopman_graph`` remains free of those dependencies
  (fail-at-call guided ``ImportError``).
- ``h5py`` in the ``[dev]`` extra so METR-LA / PEMS teaching-cache tests run
  in CI; ``[mpc]`` lists ``scipy`` directly (QP sparse matrices).

### Changed

- Extended format-1 checkpoint schema in place with keys for
  ``sparsity``, ``learn_topology``, ``topology_embedding_dim``,
  ``symmetry``, and global/local window fields. ``FORMAT_VERSION``
  stays ``1`` through 0.x (reject incomplete payloads; no migration).
- Expanded root ``__all__`` to twenty-five core-workflow names
  (hypergraph encoder/decoder plus the three new operator classes);
  other 0.6.0 surfaces remain capability-module imports.
- Documented [uv](https://docs.astral.sh/uv/) install paths alongside pip
  (README, CONTRIBUTING, installation guide, FAQ); added ``[tool.uv]`` CPU
  PyTorch index defaults, committed ``uv.lock``, and switched CI to
  ``astral-sh/setup-uv``.
- Speed up CI: path-filtered jobs (shell/`git` detection; no third-party
  filter action — repo Actions allowlist), separate Ruff/`uvx` lint job, drop
  the Python 3.11 matrix leg, parallelize pytest with ``-n auto``, collect
  coverage only on 3.12, use ``uv sync --frozen`` / ``uv run --no-sync``,
  pin BLAS/PyTorch thread counts under xdist, shard notebook jobs on ``main``,
  run a 10-notebook PR smoke subset (full suite on push to ``main``), and
  require the aggregator ``ci`` check instead of every leaf job.
- Moved ``discrete_spectrum_at_delta_t`` onto the neutral
  ``koopman_graph.spectrum_types`` leaf so the model façade no longer imports
  ``koopman_graph.analysis`` for spectrum assembly (still re-exported from
  ``koopman_graph.analysis``).
- Expanded ``docs/source/architecture.rst`` for the v0.6.0 capability map,
  peer inventories (``operators.orbit_ties``, ``data.sequence_types``,
  ``training.loop.bind_pending_orbit_ties``), and wrapper-local UQ /
  hierarchy persistence patterns.
- Regenerated ``uv.lock`` so ``[mpc]`` / ``[symmetry]`` resolve under
  ``uv sync --frozen``; CI and the release verify job install those extras.
- METR-LA / PEMS-BAY ``--fetch`` always verifies SHA256 (pinned digests for
  the default HuggingFace mirrors; ``--expected-sha256`` required for
  non-default ``--h5-url``).
- Release workflow runs lint, tests (coverage floor), and Sphinx ``-W`` before
  PyPI publish.
- ``SECURITY.md`` documents the trust boundary for ``torch.load`` checkpoints
  and ``*.pt`` teaching caches.

### Breaking

- **Checkpoints:** 0.5.0 (and earlier) format-1 saves that omit the new
  required keys are rejected with a clear re-save error. Retrain or
  re-save under 0.6.0; there is no silent migration while the package
  is pre-1.0. Historical format-2 payloads remain unsupported.


## [0.5.0] - 2026-07-18

### Added

- Deep-ensemble forecasting under ``koopman_graph.uq`` with empirical
  predictive intervals, coverage measurement, and format-1 member
  serialization.
- Linear-Gaussian latent uncertainty propagation with optional Kalman
  refinement via ``LatentGaussianKoopmanUQ``.
- Continuous ``koopman_parameterization="auxiliary_spectral"``: Lusch-style
  state-dependent block-diagonal generators via ``generator_at(z)`` /
  ``instantaneous_spectrum(z)``, configurable auxiliary-network depth, and
  controlled advance support.
- Physics-informed graph-gradient, graph-curvature, and polynomial observable
  presets; fit-time ``LieConsistencyLoss`` / ``PDEResidualLoss`` composition
  through ``ExtraLosses`` and ``LossWeights``.
- Drop-in ``SAGEEncoder`` / ``SAGEDecoder`` (GraphSAGE) and
  ``DiffConvEncoder`` / ``DiffConvDecoder`` (DCRNN-style bidirectional
  diffusion convolution) under ``koopman_graph.nn``, promoted to the root
  ``__all__`` façade with format-1 checkpoint types ``sage`` / ``diffconv``
  (default ``diffusion_steps=2``). See notebook
  ``examples/09_topology_ablation.ipynb`` encoder-zoo section and citations
  Hamilton2017GraphSAGE / Li2018DCRNN.
- ``GraphTransformerEncoder`` / ``GraphTransformerDecoder`` peers based on
  PyG ``TransformerConv``, including optional scalar edge conditioning and
  format-1 checkpoint reconstruction.
- RBF and kernel dictionaries for ``EDMDBaseline``, including Gaussian and
  polynomial Gram regression with documented quadratic scaling limits.
- ``KoopmanSparsityLoss`` and ``WorstCaseReconstructionLoss`` training terms;
  the latter is an empirical robust objective, not a generalization
  certificate.
- Hierarchical TopK/SAG forecasting under ``koopman_graph.hierarchical`` with
  coarse Koopman evolution, scatter unpooling, multi-resolution prediction,
  control pooling, and format-1 sidecar serialization.
- Tutorial coverage for auxiliary spectra, uncertainty
  quantification, hierarchical forecasting, and sparse latent operators.

### Changed

- **Breaking:** moved fifteen specialized root exports to capability modules
  (no root aliases). Root ``__all__`` retains exactly twenty core-workflow
  names (model, encoder/decoder family including delay, operators including
  graph, ``GraphSnapshotSequence`` / ``MultiTrajectory``, ``KoopmanSpectrum``
  / ``compute_spectrum``, ``__version__``). Import baselines, primary losses,
  ``FitHistory`` / ``LossWeights``, ``RecursiveKoopmanAdapter``,
  ``GraphKoopmanEnv``, temporal-split helpers, and ``evaluate_forecast`` /
  ``EvaluationResult`` from their capability packages.
- **Breaking (power-user):** ``TrainingLossBreakdown`` is no longer exported
  from ``koopman_graph.training``; import the internal frozen snapshot from
  ``koopman_graph.training.history`` when needed. ``FitHistory``,
  ``LossWeights``, and ``mean_training_loss_breakdown`` remain on the
  training package surface.
- Slimmed repository ``README.md`` into a JOSS-oriented landing page; detailed
  feature inventory, dataset catalog, and notebook gallery now live under
  Sphinx (`capabilities` / `tutorials`) with architecture and showcase figures
  in `docs/source/_static/`.
- `koopman_graph.graph_utils` is now a shallow capability package
  (`topology` / `propagation` peers) with the same import surface
  (`from koopman_graph.graph_utils import …`). No numerical or public-API
  signature changes.
- Symmetric normalized Laplacian now uses the pseudoinverse form
  `L_sym = P - Â` (Chung / Wikipedia): isolated nodes map to zeros under
  `graph_laplacian_features` and are unchanged under
  `normalized_step_operator`. On graphs with no isolates this matches the
  previous `I - Â` behavior. No checkpoint `FORMAT_VERSION` bump.
- Checkpoint schema reset: `FORMAT_VERSION` is now `1` for the current full
  architecture config. New saves write `format_version: 1`. Previously
  published format-2 checkpoints and sparse historical format-1 payloads are
  rejected (no silent migration). Future incompatible changes bump
  `FORMAT_VERSION` and add an explicit migration branch.
- Expanded the documented architecture contract for the v0.5.0 API tiers:
  SAGE/DiffConv/Transformer encoder-decoder pairs are root-façade peers, while
  uncertainty, hierarchy, physics-residual, and sparsity helpers remain
  capability-module or power-user APIs.

## [0.4.0] - 2026-07-17

### Added

- Networked discrete Koopman step via `GraphKoopmanOperator` (`koopman="graph"`) with self/neighbor coupling through `edge_index`
- Delay / Hankel encoder wrapper `DelayEmbeddingEncoder` and optional `GraphKoopmanModel(n_delays=...)` composition for partial observability
- Bilinear / control-affine Koopman terms (`control_mode="bilinear"`, optional `bilinear_rank`) on discrete, continuous, and graph operators
- Latent-space Kalman filtering and imputation with `KoopmanObserver` (`filter` / `smooth` / `impute`) under observation masks
- Nonlinear and chaotic graph benchmarks: epidemic network, Lorenz-96, Kuramoto–Sivashinsky, and cylinder-wake teaching cache
- Spatiotemporal GNN reference forecasters in `koopman_graph.baselines.gnn`: STGCN, DCRNN, and Graph WaveNet
- Tutorial notebooks for delay embeddings, networked operators, bilinear control, GNN baseline comparison, chaotic PDE benchmarks, and Kalman–Koopman estimation
- Bibliography and paper citations for Consistent KAEs, EDMD dictionary learning, Koopman–MPC predictors, compositional/networked Koopman, delay/HAVOK constructions, bilinear control, and Kalman–Koopman observers

### Changed

- v0.4.0 fields (`koopman_kind`, `control_mode`, `bilinear_rank`, `n_delays`) serialize as part of the checkpoint config (see Unreleased for the later format-1 schema reset)
- README, Sphinx docs, and JOSS paper draft updated for the expanded forecasting, control, and estimation surface

## [0.3.0] - 2026-07-16

### Added

- Structural stability parameterizations for the Koopman operator (`schur`, `dissipative`, `lyapunov`) with `stability_certificate()` for long-horizon rollouts
- Continuous-time dynamics via `ContinuousKoopmanOperator`, `dynamics_mode="continuous"`, irregular timestamps, and `predict_at`
- Online adaptation with `RecursiveKoopmanAdapter` and `GraphKoopmanModel.adapt_step` (RLS updates with a frozen encoder)
- Hybrid physics-informed observables (`physics_preset` / custom `physics_lifting_fn`) concatenated with GNN latents
- Dynamical similarity and anomaly helpers: `spectrum_distance`, `koopman_std`, `dynamical_similarity`, `detect_anomaly`, and `calibrate_anomaly_threshold`
- RL environment wrappers `GraphKoopmanEnv` / `to_latent_env` (optional `[rl]` extra for Gymnasium / Stable-Baselines3)
- Partial node observation masks on sequences with masked fit/evaluate losses
- Symmetric `GATDecoder` paired with `GATEncoder`
- Optional injectable Koopman operator (`koopman=`) for composition-style models
- Shared autoregressive latent rollout primitives used by the model, losses, and RL env
- Spectrum plotting helper `koopman_graph.analysis.plot_spectrum` with `limits="unit_disk"` or `limits="data"`
- Capability packages for power-user imports: `training`, `data`, `operators`, `nn`, `analysis`, and `baselines`

### Changed

- Checkpoint format version 2 with in-memory migration from v1 saves
- Continuous-time online adaptation write-back aligned with Van Loan integration
- `GraphSnapshotSequence.snapshots` is an immutable tuple (borrowed `Data` elements remain mutable)
- Classical baselines and the RL env reject dynamic topology; DMDc rejects per-node (3-D) controls
- Public root façade thinned: secondary metrics, analysis helpers, and data/adaptation/observables utilities import from their capability modules
- Removed compatibility shims for former top-level `encoder` / `decoder` / `gnn` / `operator` / `continuous` modules (use `nn` / `operators`)
- Frozen result types for fit/adaptation history and related training breakdowns
- EDMD reconstruction matrix renamed for clarity (`reconstruction_matrix`)
- Tutorial notebooks updated for continuous-time, stability, adaptation, physics-informed, RL, and spectrum workflows, with scoped findings for IEEE 118, METR-LA, epidemic, RL, and physics-informed examples

### Fixed

- Continuous structured-parameter eigenvalue regularization and related certificate/sign edge cases
- Invalid PyPI `Development Status` classifier that blocked the first 0.3.0 upload attempt

## [0.2.0] - 2026-07-12

### Added

- Spectral analysis API: `KoopmanSpectrum`, `compute_spectrum`, `decode_mode_shapes`, and `GraphKoopmanModel.spectrum()`
- Model persistence: `GraphKoopmanModel.save` / `load` with architecture config and optional best-epoch restoration in `fit`
- Temporal train/val/test splits and per-horizon MAE, RMSE, and MAPE via `evaluate_forecast` / `GraphKoopmanModel.evaluate`
- Soft operator stability via ODO parameterization, eigenvalue hinge regularization, and optimized backward-consistency inverse
- End-to-end `edge_weight` support through data containers, GCN encoder/decoder, model APIs, and the METR-LA benchmark
- Classical baselines: `DMDBaseline`, `EDMDBaseline`, and `DMDcBaseline`
- Koopman-with-control dynamics (`B` matrix), per-timestep controls on sequences, and control-aware `fit` / `predict` / `evaluate`
- Dynamic topology via optional per-snapshot `edge_index` with hold-last-known rollout
- Advanced training: LR schedulers, per-term loss history, multi-trajectory `fit`, rollout start indices, and windowed mini-batching

### Changed

- README, Sphinx docs, JOSS paper draft, and tutorial notebooks updated for the expanded public surface
- Version bumped to 0.2.0 across packaging and citation metadata

## [0.1.0] - 2026-07-11

### Added

- Initial public release of KoopmanGraph
- End-to-end `GraphKoopmanModel` encode → Koopman advance → decode pipeline with `fit` and `predict`
- Topology-aware `GNNEncoder` / `GNNDecoder` (GCN) and `GATEncoder`
- Learnable dense Koopman operator with forward and backward latent consistency losses
- `GraphSnapshotSequence` time-ordered container for PyTorch Geometric snapshots
- Built-in benchmarks: synthetic diffusion, 2D grid, IEEE 118-bus, and METR-LA traffic loaders
- Sphinx documentation, Jupyter tutorials, pytest suite with CI, and Apache-2.0 packaging for PyPI

[0.22.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.21.0...0.22.0
[0.21.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.20.0...0.21.0
[0.20.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.19.0...0.20.0
[0.19.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.18.0...0.19.0
[0.18.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.17.1...0.18.0
[0.17.1]: https://github.com/tjkessler/KoopmanGraph/compare/0.17.0...0.17.1
[0.17.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.16.0...0.17.0
[0.16.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.15.0...0.16.0
[0.15.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.14.0...0.15.0
[0.14.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.13.0...0.14.0
[0.13.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.12.0...0.13.0
[0.12.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.11.0...0.12.0
[0.11.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.10.0...0.11.0
[0.10.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.9.0...0.10.0
[0.9.0]: https://github.com/tjkessler/KoopmanGraph/compare/0.8.2...0.9.0
[0.8.2]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.8.2
[0.8.1]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.8.1
[0.8.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.8.0
[0.7.1]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.7.1
[0.7.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.7.0
[0.6.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.6.0
[0.5.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.5.0
[0.4.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.4.0
[0.3.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.3.0
[0.2.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.2.0
[0.1.0]: https://github.com/tjkessler/KoopmanGraph/releases/tag/0.1.0
