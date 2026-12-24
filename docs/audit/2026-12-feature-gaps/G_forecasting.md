# G. Spatiotemporal and long-horizon forecasting, seen from linear and Koopman models

Date: 2026-12-23. Library 0.18.0. Read marks: [read main text] = I read the body and the result tables that I quote;
[read sections] = only the sections and tables that I quote; [read abstract]; [snippet only]. arXiv unless stated.

## 0. Short answer and the evidence I produced

**What sensor-network forecasters rely on, and whether the library's least-squares graph model has it**

| Ingredient | In `GraphDMDBaseline`? | Worth on full PEMS07 (my pilot) |
|---|---|---|
| Seasonal profile per node | No. Only in a benchmark script and in `reference_forecasts` | **-36% MAE** (33.4 -> 21.4), -38% against the same direct fit if the profile is updated weekly |
| Exogenous inputs, calendar, known future values | No, ignored with a warning | not tested; literature -14% to +1.5% (section 1.3) |
| Offset and scale per node | Yes, by hand: `StandardScaler(per="node")` is the default | **0%** (33.43 -> 33.43) |
| Weights per node, shrunk to the shared ones | No | -1.6% (21.57 -> 21.22) |
| Direct fit per horizon | No in the model; yes in `LinearGraphFilter` | -3% without the profile, -0.4% with it |
| Robust (L1) loss | No | -0.4% |
| More lags (12 -> 24, 36) | Yes, `delays=` | -0.2% |
| Daily/weekly aligned lags on top of the profile | No | +1.8% (worse) |
| Graph, 1 hop | Yes | -2% without the profile, **+0.2% (worse) with it** |
| Automatic choice of lags, hops, ridge | No | tiny here, but see 1.2 |

**Pilot protocol.** PEMS07 from the repo's own raw file: all 883 sensors, 98 days, 6:2:2 in time, 12 steps in, 12 out, zeros
masked, MAE averaged over 12 horizons (rows with per-node weights, L1, lags: mean of steps 3, 6, 12). One dataset, one split,
deterministic fits. Scripts and logs: `g_work/pilot*.py`, `pilot*.log`.

| Model | MAE |
|---|---|
| Hold last / weekly average alone | 35.45 / 30.29 |
| Shared 12-lag least squares, no graph / 1 hop (what the library fits today) | 33.43 / 32.63 |
| The same on deviations from each sensor's weekly average, no graph / 1 hop | **21.41 / 21.46** |
| The same, weekly average updated each week (weight 0.2), direct fit, no graph / 1 hop | **20.02 / 20.06** |
| For orientation, published on this dataset (BasicTS+, copied in 2608.20980): DCRNN 21.16, Graph WaveNet 20.44, STID 19.61, D2STGNN 19.49 | |

The published models see 12 readings plus time of day (STID and D2STGNN also day of week); mine sees past weeks of the sensor. So this
is "in the same range", not "beats". The weight 0.2 was the best of four on the test period; validation would have picked the plain running mean of past
weeks, which is slightly worse there (20.39 instead of 20.23 on three horizons; the fixed average gives 21.57). I also ran the library class itself on 100 sensors: MAE 34.49 as it is, **21.68** after I
subtracted the weekly average by hand. The gain needs no new mathematics, only a place in the API.

**Do foundation models make small fitted models obsolete?** For point accuracy on ordinary traffic data, mostly yes; for
the library's purpose, no.
* Chronos-2, zero-shot with one week of context, beats "historical average + linear regression" (HA+LR) in MAE or RMSE on eight of the nine
  transport datasets where both are listed (PEMS04 MAE 18.83 vs 20.03; PEMS-BAY 60 min 1.95 vs 2.22). HA+LR wins on METR-LA (60 min 4.02 vs 4.72).
  HA+LR sees 12 lags, Chronos-2 sees 2016. [2602.24238, read sections]
* Under sensor faults it degrades most on two of four datasets: Traffic MSE 0.602 clean -> 1.150 in the worst scenario, DLinear
  0.684 -> 0.806. [2605.10822, abstract plus Table 4 through a page reader]
* On dynamical systems, copying the best-matching past segment beats them: Kuramoto MAE at 50 steps 0.004 vs 0.072 for
  Chronos (Moirai also reaches 0.004). [2505.11349, read sections]
* They give no operator, modes, coupling, or transfer to a changed network. The honest position: name them as the accuracy reference
  in the docs and compete on interpretation, transfer, and cost.

## 1. Ranked candidates

### 1.1 A seasonal term per node inside the least-squares model (strongest need)
**Need.** Anyone with readings from roads, power, water, or buildings. The strong simple baselines that I found all have it:
* HA+LR (weekly average, then regression on 12 lags of the deviations) on PEMS04: 20.03, against 21.22 DCRNN and 19.83 AGCRN,
  as reported there. [2203.02954, read sections; 2602.24238, Table V]
* Fourier terms cut a per-node AR(12) from 31.54 to 24.52 on PEMS07, 21.60 to 17.08 on PEMS03, 4.10 to 3.75 on METR-LA. [2608.20980, read main text]
* Daily and weekly lags cut per-sensor ridge from 20.14% to 15.47% MAPE on PEMS03. [2606.17613, read main text]

**Method.** x_i(t) = s_i(t mod P) + r_i(t), and r follows the shared graph operator. The clock advances linearly (a cyclic
shift with eigenvalues exp(2 pi i k/P)), so the model remains one linear operator and its spectrum remains meaningful.
Estimate s_i by averages per phase; update s <- (1-a) s + a x once per period. For a node with little data, shrink:
s_i = (sum of its readings + kappa * p_i)/(n + kappa), with p_i = a_i + b_i * (mean profile of the training network).

**Measured (pilot).** Table above, and transfer to 40% unseen sensors with weights from the other 60% (mean of 15/30/60 min):

| Data from the new sensors | MAE |
|---|---|
| none (zero-shot) | 33.69 |
| 1, 7, or 28 days, level and scale only | 33.68, 33.68, 33.66 |
| 1 day, network profile scaled to the node | 27.30 |
| 7 days, own profile / shrunk to the network profile | 25.81 / 24.23 |
| 14 days, own / shrunk | 22.98 / 22.97 |
| 28 days, own / shrunk | **21.17** / 21.62 |
| 59 days, own | 21.14 |

This fits the library's transfer story: *the operator transfers, the seasonal profile does not, and four weeks per new sensor
replace it.* Neural analogue: fitting only node embeddings on one week of a new district takes PEMS07 from 32.76 to 22.23.
[2302.04071, Table 5, read sections]
The simpler encodings are worse: 8 daily harmonics shared by all nodes 28.65, per node 26.63; 56 weekly harmonics per node 23.83;
table of phases 21.57 (same three horizons).

**Library today.** `GraphDMDBaseline.__init__` has no period (`baselines/graph_dmd.py:119`). The docs advise to "subtract the
average for each time of the week first" (`docs/source/time_conditioning.rst:31`), but the only code that does so is in
`benchmarks/pems07/run_pems07.py:698` and, for reference rows, `baselines/gnn/references.py:111`. The documented alternative,
`diurnal_control_features` as `control_inputs`, is ignored by this model with a warning (`baselines/base.py:1060`).

**API.** `GraphDMDBaseline(delays=12, period=2016)`; `fit(seq)` reads the phase from `timestamps`;
`predict(..., time=...)`; `model.adapt_nodes(recent)` for new sensors.
**Effort** S for the term, M with running updates and `adapt_nodes`.
**Against.** Needs a known period and at least two periods of data; holidays break it; useless for autonomous physics, so default off.
The phase must be tracked in `predict`, a new way to make mistakes. One dataset in my pilot, all flow data.

### 1.2 An honest ablation in one call: does the season, the graph, or the lag help here?
**Need.** The docs tell every user to fit once with `filter_degree=0` (`limitations.rst:98`, `benchmarks.rst:188`), by hand. The field's main
critique is that such controls are missing: local vs shared parameters, covariates, and preprocessing change results as much as the
architecture [2512.22702, read sections]; no model wins across datasets once baselines are tuned [2502.14045, read abstract];
temporal correlation dominates spatial correlation in nine common datasets [2608.20980].

**Why it must include seasonality.** In my pilot the graph seems to help by 1.8% (paired difference 0.583 +- 0.035 MAE over 20 test
days, 16 standard errors) when the season is left out, and *hurts* by 0.2% (-0.038 +- 0.004) once it is in. **The graph was a proxy for the missing
season.** The simple check in the docs would have given the wrong answer with high confidence.

**Method.** Fit a ladder on training data: hold last, season, season + lags, + graph (1..K hops, each normalization), + inputs, + weights per node.
Choose lags, hops, and ridge by rolling-origin validation. Report each step's held-out error difference with a standard error from blocks
of days. Closed-form fits make it cheap.
**Library today.** `reference_forecasts` (`metrics.py:1575`) scores four fixed references; `evaluate_forecast` gives no uncertainty for a difference;
nothing chooses `delays`, `filter_degree`, or `ridge`. `select_resdmd_gated` compares dictionaries by *training* error.
The closest statistical package, GNAR in R, has AIC/BIC and lag/hop ("Corbit") plots but no cross-validation in its manual. [CRAN manual, through a page reader]
**API.** `report = compare_couplings(train, test, delays=(3, 12), hops=(0, 1, 2), period=2016); print(report)`
**Effort** M. **Against.** Another report in a library with many. It is worth it only if it *replaces* the manual advice and is short. Day blocks are
not fully independent, so its errors are optimistic. Do not use p-values of a residual whiteness test instead: on PEMS-BAY the AZ test rejects the models with p < 0.001,
Graph WaveNet included [2204.11135, Table 3, read sections], so on large data it cannot rank them.

### 1.3 Inputs in the graph least-squares fit, per node and known in advance
**Need.** Weather, holidays, set points, prices. Users ask for it elsewhere: "How to forecast with new control input with DMDc"
([PyDMD 578](https://github.com/PyDMD/PyDMD/issues/578), open), "Add future covariates" ([tsl 33](https://github.com/TorchSpatiotemporal/tsl/issues/33)),
"How to use covariates" ([tsl 41](https://github.com/TorchSpatiotemporal/tsl/issues/41)). GNAR has it (`GNARXfit`).
**Method.** z(t+1) = z K_self^T + A z K_nbr^T + u B_self^T + A u B_nbr^T. The same regression with more columns.
**Measured.** Calendar inputs change a trained DLinear's MSE by -14% (Solar), -6% (Traffic), -1% (Electricity), +1.5% (Weather). [2512.22702, Table 2]
A linear latent rollout driven by future inputs (SLiDE, NeurIPS 2026) had the best average rank on electricity prices and sales, and 20% lower
MSE when inputs leave the training range; replacing the linear step by a nonlinear one made real data slightly worse. [2611.19586, read sections]
**Library today.** W1 confirmed: `check_training_data(...)` warns and drops them (`base.py:1060`). `DMDcBaseline` takes only inputs common to all nodes and has no
graph (`dmdc.py:31`). `GraphKoopmanModel(control_dim=)` can, but needs training.
**API.** `GraphDMDBaseline(use_controls=True).fit(seq)`; `predict(x0, steps, controls=future)`.
**Effort** S-M. **Against.** Inputs correlated with the state give a wrong B under feedback control; needs a sentence in the docs. Prefer 1.1 for clocks: shared
harmonic inputs were much worse than a profile per node (26.98 vs 21.57).

### 1.4 Make the recommended first model work with the rest of the library
**Need.** The docs say "First, always", but the result is an island. I tested: `ConformalKoopmanUQ(GraphDMDBaseline)` fails with
`AttributeError: ... no attribute 'is_continuous'` (`uq/conformal.py:874`). `KoopmanObserver` calls `model.encode` (`adaptation/observer.py:857`), which it lacks.
`RecursiveKoopmanAdapter` accepts per-node operators only (`rls.py:71`). It has no `save`; `pickle` works.
**Evidence that the pieces matter.**
* Online updates: recursive least squares lowered MAPE from 15.47% to 13.78% on PEMS03 and MAE from 21.99 to 20.86 on PEMS07. [2606.17613] Its rivals were
  frozen, so only the comparison with its own static fit is fair. My weekly update of the profile gives 5 to 6% (21.57 -> 20.39 or 20.23).
* Missing and faulty readings: W1 is **partly wrong**. The fit does use masks and drops incomplete windows (`graph_dmd.py:274, 290`). But with 12 lags a row needs 13
  readings, so 10% random gaps leave 25% of the rows and 25% leave 2%, and `predict` starts from whatever value was filled in. A Kalman filter on the fitted operator solves the second part.
* Saving: [pykoopman 47](https://github.com/dynamicslab/pykoopman/issues/47), open since 2024.
**API.** A small protocol (`encode`, `decode`, `koopman`, `time_step`, `is_continuous`), or `baseline.as_model()` returning a `GraphKoopmanModel` with identity lift.
**Effort** M. **Against.** Observers do not support delays (`limitations.rst:64`), and delays are what sensor data need; that must be solved first. Touches many modules.

### 1.5 Fit by accumulating the normal equations (thousands of sensors)
**Need.** `identify_graph_operator` concatenates every row and factorizes it (`identification/graph_operator.py:291-307`). Measured on random data (12 lags, 1 hop):
peak memory 0.6, 1.7, 2.2, 4.5 GB for 0.2, 1, 2, 4 million rows, about **1 GB per million rows**. Extrapolated: 15 GB for PEMS07 training data (15 M rows) and
some 180 GB for one year of 15-minute data from the 8,600 sensors of LargeST (60% for training). Yet only a 26 x 26 matrix is needed.
At that size six of the twelve LargeST baselines run out of memory on a 48 GB GPU, so a model that fits in minutes on a laptop would stand out. [2306.08259, read sections]
**Method.** G += X^T X, g += X^T Y per chunk, or a QR update per chunk to keep the conditioning that the present code protects on purpose.
Then lags, hops, and ridge can be compared from one pass (helps 1.2), and `partial_fit` follows (helps 1.4).
**Effort** S. **Against.** Plain normal equations square the condition number, and the default ridge is 1e-8: use the QR update.

### 1.6 Weights per node, shrunk to the shared operator (only after 1.2)
**Need.** W6. Evidence is mixed:
* For: on synthetic data with node-specific dynamics, node parameters cut one-step MAE from 0.406 to 0.320 (optimum 0.319) [2302.04071, Table 2]; heterogeneity lowers the
  accuracy of 11 GNNs [2608.20980]. Shrinkage (empirical Bayes) beat individual fits for 98% of 187 price series and was never the worst. [2404.11198, introduction, through a page reader]
* Against: closed-form linear models on real data split: local better on Weather (0.144 vs 0.174) and Electricity (0.134 vs 0.140), worse on Traffic (0.426 vs 0.410), equal on Solar.
  [2512.22702, Table 3] In my pilot: separate weights 21.95, shared 21.57, shrunk 21.22.
**Method.** min_i ||y_i - X_i w_i||^2/n_i + lambda ||w_i - w_shared||_D^2, lambda by validation; closed form per node. Neighbor weights stay shared, as in GNAR's `globalalpha=FALSE`.
**Effort** M. **Against.** 1.6% on the one real dataset I could test. New graphs still need the shared part. Heterogeneity that matters was seasonal, not dynamic.

### 1.7 Train the neural lift on what least squares leaves over
**Need.** The library's own traffic table shows neural Koopman models losing to least squares (33.4 vs 29.8, `benchmarks.rst`).
**Method.** forecast = least-squares forecast + decoder(K^h encoder(history, past residuals)); start at zero correction.
**Measured.** Graph WaveNet on top of AR + Fourier vs published Graph WaveNet: PEMS08 13.95 vs 14.67, PEMS04 18.46 vs 18.80, PEMS07 20.21 vs 20.44, PEMS03 14.38 vs 14.59, but METR-LA 3.06 vs 3.03
and PEMS-BAY 1.60 vs 1.59. [2608.20980, Table 2; the comparison mixes their runs with published ones]
**Library today.** No such option found in `model/`, `training/`, `losses/`.
**Effort** M-L. **Against.** The sum has no single operator, so spectrum and stability statements apply to neither part alone. Gains are 1-5%. Lowest priority; try it in a notebook first.

## 2. Considered and rejected
* **Direct fit per horizon as a model mode**: -0.4% once the season is in; theory finds no structural gap between recursive and direct for linear models [2511.11461, read sections]; it also destroys the operator and its spectrum. `LinearGraphFilter` covers it.
* **L1 or Huber loss**: -0.4% MAE. **Longer lag windows**: -0.2%. **Offsets per node**: 0%, the lags already carry the level.
* **Horizon-aligned daily/weekly lags**: good without a profile (23.11 vs 32.35), worse on top of it (21.71 vs 21.32).
* **DMD time embeddings** [2506.01212, read sections]: help GNNs without calendar data (PEMS04 12 steps 21.32 -> 20.23); a known period is simpler and usually known.
* **Neural Koopman forecasters** (Koopa, KNF, SKOLR, KGO): SKOLR beats Koopa on many rows of its own table, but on tasks with known inputs it has the worst average rank of the forecasters compared, behind DLinear [2611.19586]. No need for a port.
* **DLinear, RLinear, FITS ports**: they are linear regression in disguise; closed-form least squares beats them in 72% of the settings. [2403.14587, read sections]
* **AZ whiteness test**: see 1.2. The library already has a temporal Ljung-Box test (`analysis/memory.py`).
* **Graph conformal regions** [2502.09443, read sections; 2510.11049, read abstract]: marginal and node-wise conformal exist; first make them accept the least-squares model (1.4).
* **Foundation-model wrapper**: heavy, fast-moving dependency. Add a sentence and a benchmark row in the docs instead.
* **Valid prediction time, context-parroting reference**: standard for chaos [2409.15771, read sections; 2505.11349] and each a few lines, but chaos is not what this audience brings. `statistics.py` already has spectra, distribution distance, and Lyapunov exponent; valid prediction time is the one missing standard number.
* **KoopSTD**: compares dynamical systems, does not forecast [snippet only]. The library has `dynamical_similarity`.

## 3. What I could not find or verify
* No published test of a *graph* least-squares model with seasonal terms on many real networks. My pilot is one dataset of traffic flow. Speeds, power, water, and air quality are untested.
* 2606.17613 reports that neighbor features "consistently degraded" ridge regression but gives no table. Its RMSE values are far lower relative to its MAE than those of all other rows, so its RMSE may be defined differently. I use only MAE and MAPE.
* 2602.24238: I saw no check whether these public datasets were in the training data of Chronos-2. SensorFault-Bench, GNAR, and the panel-data study were read through a page reader, not line by line.
* Hierarchical reconciliation, holiday effects, and trends: not searched in depth. No reason found to add them.
* Most GNN numbers above are copied by the cited papers from other papers.

## 4. Questions for a second round
1. On which *public* sensor networks does the graph still help after a seasonal term per node? Candidates: city streets with true road links [2510.02278: linear 0.806, best GNN 0.673 MAE, but nonlinearity and graph are not separated], river gauges, district heating, power flows. This decides whether the library's identity holds on real data.
2. Does "the operator transfers, the profile needs about four weeks" hold *between* networks (PEMS03/04/08 -> 07) and beyond traffic? That would be a finding worth a paper and a flagship tutorial.
3. How should the profile adapt to holidays, regime changes, and new sensors: exponential update, Kalman filter on the phases, or shrinkage to the network?

## Sources
[2608.20980](https://arxiv.org/abs/2608.20980) Martin et al. 2026, audit ·
[2606.17613](https://arxiv.org/abs/2606.17613) online ridge regression 2026 ·
[2602.24238](https://arxiv.org/abs/2602.24238) Pulido, Rodrigues 2026 ·
[2203.02954](https://arxiv.org/abs/2203.02954) Rodrigues 2022 ·
[2302.04071](https://arxiv.org/abs/2302.04071) Cini et al., NeurIPS 2023 ·
[2512.22702](https://arxiv.org/abs/2512.22702) benchmarking position paper 2025 ·
[2502.14045](https://arxiv.org/abs/2502.14045) Brigato et al. ·
[2403.14587](https://arxiv.org/abs/2403.14587) Toner, Darlow 2024 ·
[2310.06119](https://arxiv.org/abs/2310.06119) BasicTS+ [read sections; it finds spatial modeling useful only where similar histories have different futures] ·
[2511.11461](https://arxiv.org/abs/2511.11461) recursive vs direct 2025 ·
[2611.19586](https://arxiv.org/abs/2611.19586) SLiDE ·
[2506.14113](https://arxiv.org/abs/2506.14113) SKOLR [read sections] ·
[2611.04760](https://arxiv.org/abs/2611.04760) KGO [read abstract] ·
[2506.01212](https://arxiv.org/abs/2506.01212) DMD embeddings ·
[2605.10822](https://arxiv.org/abs/2605.10822) SensorFault-Bench ·
[2404.11198](https://arxiv.org/abs/2404.11198) Pesaran et al. ·
[2204.11135](https://arxiv.org/abs/2204.11135) AZ test ·
[2502.09443](https://arxiv.org/abs/2502.09443) · [2510.11049](https://arxiv.org/abs/2510.11049) conformal on graphs ·
[2409.15771](https://arxiv.org/abs/2409.15771) · [2505.11349](https://arxiv.org/abs/2505.11349) chaos and foundation models ·
[2306.08259](https://arxiv.org/abs/2306.08259) LargeST ·
[2510.02278](https://arxiv.org/abs/2510.02278) city traffic ·
[GNAR manual](https://cran.r-project.org/web/packages/GNAR/refman/GNAR.html), [1912.04758](https://arxiv.org/abs/1912.04758) GNAR [read sections]
