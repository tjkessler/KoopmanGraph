# E. Application domains: what practitioners need from linear, modal and Koopman models on networks

Date 2026-12-23. Library 0.18.0 read at the worktree. Biology excluded.
Read levels: [read full] = methods and results read; [read part] = abstract plus the passages quoted here;
[read abstract]; [page read] = web page or docs read through a fetch tool; [snippet only].
"Pilot" = my own simulation, code in `scratchpad/work_E/` (ambient4.py, lib_check.py, pf_src.py, pf_src3.py).

## 0. Bottom line

1. **Electric power oscillations** is the domain where this library could be the best open tool. Demand is new and strong
   (data-center load, inverters, the 2025 Iberian blackout), Koopman/DMD methods have been validated on real events, and
   my GitHub searches found no established open Python tool for it (the hits have 0-7 stars). The library lacks almost every output that these users ask for.
2. **Multi-zone buildings** is the second one, and the only domain found with an open, real, multi-network data set
   (11 buildings). It is blocked by one gap: the least-squares graph model ignores inputs.
3. The shared needs reduce to five features: (a) fit rates, robust to noise, (b) accept inputs and known node constants,
   (c) error bars, (d) a modal report, (e) forced response and source location.
4. **Candid limits.** I found no public real transmission-level PMU set that comes with its network graph. I also found no
   paper that shows a *graph-shared* linear model beating unshared ones on real grid data. The case for sharing rests on economics
   (network autoregression) and on my pilot. In the pilot sharing helps a lot if node constants are known, and hurts
   if they differ and are ignored.

## 1. Ranked candidates

### 1. Graph generator fit: learn rates by least squares, robust to noise  (effort M)

**Need.** Damping is the number that operators act on, and it is the number that existing DMD gets wrong.
- A thesis on real Nordic PMU data calls its own DMD/SSI damping results "inconclusive": the methods agreed on frequency
  but spread widely in damping at low signal-to-noise ratio [T1, read part].
- Line switching changes damping by several points. On 10 Aug 1996 the 0.25 Hz mode fell from about 8% to 2% as two lines
  tripped. In Iberia, operator actions that included switching in 11 lines were followed by a rise from near 0 to 4-6%, and worsened the overvoltage
  [P1, read part]. Questions of the form "what if this line opens" need a model with the graph as an input.

**Method.** z' = (L_self + sum_j a_ij L_nbr) z. Work in the eigenbasis of the graph matrix, so every graph mode has a small
d x d generator G(mu) = L_self + mu L_nbr. Fit by (i) one-step least squares on exp(G dt), or (ii) matching lagged
covariances C(t0 + k t) = exp(G k t) C(t0) from a lag t0 > 0 on. White sensor noise drops out of (ii), as in
covariance-driven subspace identification. Start (ii) from (i): from a poor start it went to a wrong minimum in my test.

**Pilot evidence** (30 machines, random loads, 10 Hz, three slow modes with 3-9% damping; error in percentage points of damping ratio, RMSE):

| Data | library step operator, 2 hops | library, best of 12 settings | DMD, no graph | SSI-cov, plain | generator, one-step LS | generator, lagged covariances |
|---|---|---|---|---|---|---|
| no noise, 1 min | 2.9 | 2.5 | 2.8 | 4.0 | **0.9** | 1.3 |
| no noise, 10 min | 2.5 | 0.8 | 0.6 | 1.8 | **0.3** | **0.3** |
| 5% noise, 1 min | 3.7 | 2.6 | 3.3 | 3.9 | **1.1** | 1.3 |
| 5% noise, 10 min | 3.3 | 1.0 | 1.1 | 1.9 | 0.5 | **0.3** |
| 20% noise, 10 min | 15.5 | not run | 13.5 | 1.8 | 8.2 | **0.3** |
| correlated loads, 5% noise, 10 min | 24.0 | not run | 1.8 | 2.5 | 1.1 | **0.3** |

- SSI-cov is the better of two model orders. 24 runs per cell (5 for "best of 12").
- "2 hops" is my NumPy copy of the library's fit. The library itself gave 2.2-3.5 on the first four rows (5 runs), so they agree. "Best of 12" is the library itself.
- "Library, best of 12" is chosen with the truth in hand (hops 1-4; one delay, or four delays with two ridges). A user cannot do that.
- The step operator is biased *without noise* because exp(G dt) reaches farther than its few hops (W3 seen from another side).
- It confirms W1 (noise bias) and W3 (no least-squares generator).

**Today.** `GraphDMDBaseline` fits a step operator only (`baselines/graph_dmd.py:201`). `GEDMDBaseline` is flat-state
(`baselines/gedmd.py:220`). A continuous graph operator exists but is trained by gradient (`operators/continuous_graph.py`).
**Fit.** `GraphDMDBaseline(dynamics="rates", noise="lagged")` or `GraphGeneratorBaseline`, same `fit/predict/spectrum`.
**Risks.** Pilot is favourable: classical machines, exact graph and line weights, angle and speed measured everywhere.
The eigenbasis trick needs a symmetric or symmetrizable graph matrix. My SSI is lightly tuned.

### 2. Known inputs and known node constants in the least-squares graph model  (effort M)

**Need: inputs.**
- *Buildings:* zones are driven by HVAC, weather and sun. On three real zones over three days: linear RC 1.79 K, ARX 1.68,
  ARX with a Kalman filter 1.35, LSTM 1.27, physically consistent network 1.17 mean absolute error [B1, read part].
- *Economics:* GNARX, the network autoregression with external inputs, beat plain GNAR [G1, page read].
- *Time of day* in traffic is an input too.

**Need: node constants (W6 is real, and it matters most for modal outputs).**
- Pilot, inertia and damping spread by up to 40% and hidden: generator RMSE rises from 0.5 to 7.4 points (one-step) and to 3.5
  (lagged) at 10 min; DMD without a graph has 1.3, and the library's best setting (2 hops, 4 delays) 1.5. With inertia given, the generator is back at 0.5.
- Which machine participates most: right in 27-44% of modes with inertia hidden, 100% with inertia known, 83-94% with plain DMD.
- Network autoregression has a middle way: node-specific self-coefficients with shared neighbour coefficients. On
  purchasing-manager indices of 12 economies the mean squared error was 39.3 with node-specific and 40.7 with shared
  self-coefficients (same nearest-neighbour graph), and 57.3 for VAR(2) with 288 parameters [G1, page read]. The VAR was not regularized.

**Method.** z_i(t+1) = K_self z_i + s_i sum_j a_ij K_nbr z_j + B u_i + E w, with known scale s_i (1/inertia, 1/heat capacity).
B is shared by all nodes, so it transfers. Option `self="per_node"` for a node-specific K_self (it does not transfer).

**Today.** Controls are dropped with a warning (`graph_dmd.py:226`). `DMDcBaseline` takes inputs common to all nodes and no
graph (`baselines/dmdc.py:52`). No node scale exists (grep for inertia, node_scale, node_weight: only k-means hits).
`"random_walk"` divides by the degree only. A directed-weight workaround is possible for some modes but undocumented.
**Fit.** `GraphDMDBaseline(control_dim=2, node_scale="inv_inertia", self="shared"|"per_node")`.
**Risks.** Feedback control makes inputs and states collinear, so B is biased on closed-loop building data. Say so in the docs.

### 3. Modal report with error bars  (effort S-M)

**Need.** Power and structural engineers ask for the same table: frequency (Hz), **damping ratio** with interval, **mode shape
with magnitude and phase**, **participation factors**, and proof that the mode is stable across settings.
- Both EDMD papers on real grid events report frequency and participation, converted by hand [P2, P3, read full].
- pyOMA2 added modal uncertainty for its subspace methods in v1; users still ask for it in multi-setup use
  (issues 54 and 59, 2026) [O1, page read; issue titles only]. PyDMD has an open issue on bagging uncertainty (616, 2026, title only).
- GNAR in R returns standard errors, AIC, BIC and handles gaps, because the model is one linear regression [G2, read part].
- Critique to respect: Overbye and Kunkolienkar show, on one synthetic and two actual North American grid models, that
  frequency, damping and shape sometimes depend on the disturbance, so a "mode" may not exist [P4, read part].

**Method.** zeta = -Re(l)/|l|; participation p_ki = |v_ki w_ik| from right and left eigenvectors, summed per node; phase =
arg v relative to a reference node. Error bars: delete-one-block jackknife over time, refitting the few shared factors. Consistency:
the same mode matched by frequency and by shape (modal assurance criterion) across delays, lags, windows and recordings.

**Evidence.**
- Pilot coverage of nominal 95% intervals: 0.86-0.92 for 1 min and 1.00 for 10 min (12 runs, three correlated modes each,
  so rough) when the model form is right. **0.08-0.50 when node differences are hidden.** Error bars do not detect a wrong model.
- Treating every node as an independent sample gives 0.27-0.37 coverage if loads are correlated between nodes. Clustering by
  time restores 0.87-0.92. Naive standard errors would be worse than none.
- Pilot: the recipe in [P2, P3], a rank-2 fit whose left vectors are a pseudo-inverse, found the machine with the largest true participation in
  only 22% of 60 modes (speeds only, uneven machines). Left eigenvectors of a full operator are needed.

**Today.** `KoopmanSpectrum` has growth rates and frequencies, no damping ratio, participation, or intervals
(`spectrum_types.py:175-227`; grep for damping ratio and participation: none). `decode_mode_shapes` gives complex shapes but
only for neural models (`analysis/spectrum.py:413`). Residuals exist (`analysis/resdmd.py`).
**Fit.** `spectrum.damping_ratios`, `spectrum.participation(num_nodes)`, `modal_report(model, recording, blocks=20)` -> table.
**Risks.** Small. Damping ratio and participation are a day of work and should ship first.

### 4. Forced response and source location  (effort M)

**Need.** The clearest unmet demand found.
- ERCOT, Oct 2024: a large crypto-mining data center swung by 50 MW at about 23 Hz; the 30-per-second PMU showed 25 MW at 7.5 Hz [P5, read part].
- Four North American operators have proposed limits on load oscillations [P5]. A PNNL study found that 50 MW at a resonant frequency can violate
  security limits, and that no standard planning method exists [P6, page read].
- An IEEE PES task force on forced oscillations runs from 2024 to 2027 and plans new shared cases [P7, page read].
- A 2026 paper finds critical data-center locations from transfer functions, because trying every bus by simulation is
  "computationally demanding" [P8, read part].

**Method.** One resolvent, two questions. Forward: H(w) = (e^{iw dt} I - K)^-1 B; which node, forced at which frequency, moves
the network most. Backward: r_t = x_{t+1} - K x_t; the Fourier amplitude of r at the forcing frequency points at the source.
SALO is the maximum-likelihood form that estimates the model and the source together [P9, read part].

**Measured.**
- EDMD named the faulty plant in a blind test on a real 0.15 Hz event in Denmark (19 PMU sites); the dissipating-energy tool used by ISO New England
  pointed to two others [P3]. On two real ISO-NE events it agreed with the reported source areas [P2]. That is three events, by one group. A second group reports an ISO-NE case with a two-stage DMD [snippet only].
- SALO gave the same source on real US data a month apart, but the truth is unknown [P9].
- With responses learned from ambient data, source accuracy on the 68-bus system fell from 98% (governor, all rotors
  measured) to 31% (exciter, buses only), and rose to 97% if a *neighbouring set* counts [P10, read part].
- Pilot, forcing at a resonance, 144 events per setting: largest amplitude finds the source in 2-6%, the residual in 42-65%.
  **Sharing the operator did not help** when machines differ: plain DMD 53-59%, shared 42-56%, shared with known inertia 57-65%.

**Today.** `resolvent_norm_grid` gives a norm for pseudospectra, with no input or node (`analysis/pseudospectra.py:83`). No source location.
**Fit.** `frequency_response(model, graph, freqs, inputs)`; `locate_source(model, recording, frequency)` -> ranked nodes.
**Benchmarks.** 2021 IEEE-NASPI contest: 13 cases, 240-bus grid, solution key, model files [D1, page read]; six real ISO-NE events [D2, page read].
**Use beyond grids.** Plant-wide oscillation in chemical plants is the same question [snippet only]. Leak or congestion source
location looks similar, but I found no linear-model evidence there.
**Risks.** Needs near-full measurement; unmonitored sources give a wrong but confident answer. PMU rates hide fast oscillations.

### 5. Real-data path for buildings and one honest case study  (effort M)

**Need.** The library's grid data are simulated by diffusion (`datasets/ieee118.py`) and tutorial 57 is a simulation. Users in
both domains will ask for a real case. Only buildings offer many real networks at once.
- Smart Buildings Control Suite: 11 commercial buildings over 6 years, with zones, devices and set-points. The public
  TensorFlow copy that I could check lists 3 buildings; building 1 alone is 11 GB, in 5-minute steps [B2, read part; D3, page read].
- Linear models already win on it: NLinear 0.25 mean absolute error against 0.83 for a Transformer on the official test, with
  exogenous inputs only [B3, read part; the test set was cut short, and no graph model was compared].

**What to build.** Loader for one floor of several buildings; zone adjacency; fit on some buildings, forecast another; report against
persistence, per-zone ARX and unshared DMDc.
**Unknown.** Whether zone adjacency is in the public files. The paper derives it from floor plans. Check before any work.
**Risks.** Coupling between zones may be too weak to matter; the library's own traffic study shows that this happens.

### 6. Order selection and gaps, as in network autoregression  (effort S)

**Need.** GNAR is this library's linear model, developed in statistics, with an audience in economics and an R package.
What it has and `GraphDMDBaseline` lacks: standard errors, AIC/BIC for lags and hops, a different number of hops per lag, a
network autocorrelation plot, node-specific self terms, inputs [G2, G3 page read].
Real-data value: 33% lower error than VAR on 12 economies [G1]; up to 16% lower RMSE than an autoregressive benchmark for UK inflation (none at one month for single models), by averaging the
best of 10,000 *random* graphs [G4, read part], which means the graph acted as a regularizer, not as knowledge. For UK GDP the
network model was only "competitive" with a random walk once model choice was automatic [G5, read part].
**Today.** Masks are respected by dropping incomplete windows (`graph_dmd.py:290`), so W1's "no missing data" is too strong. Hops and lags are the
same for all, and nothing selects them.
**Fit.** `select_graph_dmd(recording, delays=..., hops=..., criterion="bic"|"blocks")`.
**Why it is cheap.** A Python equivalent is absent: GitHub shows only course and paper repositories with 0-2 stars.

### 7. Removal or de-emphasis: serve two domains, not ten  (effort S)

Domains that did not hold up (section 2) should not shape the API. Suggested front page: "modes, what-if and forecasts for
grids and buildings", with the rest under "specialized". Replace the diffusion-driven IEEE 118 set, which its own docstring
calls "not measurements", by the swing-equation grid of tutorial 57 or by the public contest cases.

## 2. Domain table

| Domain | Workflow and tools | Outputs demanded | Public real data | Shared linear model on real data? |
|---|---|---|---|---|
| Power oscillations | band-pass, Prony / matrix pencil / ERA / SSI; mode meters; energy-flow source tools. Open: OBAT and Archive Walker (PNNL), OSLp on request (ISO-NE), RTE script (7 stars), small student repos | frequency, damping, shape, participation, source | 6 ISO-NE events, no licence stated, area map only; PNNL library of 1,694 events, no topology mentioned; frequency database, few sites, 1 s | not found; unshared: 3 events |
| Buildings | RC grey-box, ARX, subspace; then MPC | multi-day forecast, response to inputs, time constants | 11 buildings (above); one 10-zone building at 1 min [snippet only] | linear yes, graph-shared not tested |
| Structures (OMA) | SSI/FDD, stabilization diagram; pyOMA2 (74 stars), koma, pyEMA | same modal table, with uncertainty | LUMO mast, CC BY, finite-element model [snippet only]; KW51 bridge, 45.6 GB, CC BY-NC-SA | no. A graph network was *less* accurate than FDD for frequency and shape, better for damping, on simulated trusses [O2] |
| Economics | GNAR (R) | standard errors, order, forecast | small panels in the R package | **yes** [G1, G4]; mixed [G5] |
| Traffic | neural forecasters | accuracy | PEMS, METR-LA, UTD19 | weak: transferring modes to Stuttgart improved MAE from 80.4 to 78.1 at best, N-BEATS 74.9 [R1] |
| Climate | linear inverse models; pyLIM (30 stars, idle since 2019) | modes, growth, skill | reanalysis | linear yes, and strong for short records [C1]; not graph-shared |

## 3. Considered and rejected

- **Inertia estimation as a feature.** Rates give coupling/inertia ratios only; absolute inertia needs known power. Document it instead.
- **Structural health monitoring as target.** pyOMA2 already covers the modal table well; each structure is its own system.
- **Traffic as target.** Neural and even simple non-graph models match graph models [R2, read abstract]; the library's own result is a 2-4% gain.
- **Climate as target.** Useful habits (compare fits at several lags), but fields are not networks with one shared rule.
- **Water, gas, district heating.** No real network data with dynamics and a published linear graph model found in one combined search; gas not searched.
- **Cloud and microservices.** Simple rules match published methods on four benchmarks, and 11 methods average 0.21 top-1 on a harder one [M1, read abstract]. No linear-dynamics evidence. Communication networks as such were not searched.
- **Chemical plants.** Real need for root cause of plant-wide oscillation, but no public real data with topology found.
- **Mesh simulation.** One 2026 graphics paper uses DMD across shapes [snippet only]; accuracy needs exceed a shared low-order model.
- **Air quality.** Coupling depends on wind at every step; no linear network baseline found.
- **Supply chains, opinion dynamics.** Supply chains appear only through [G5]; opinion dynamics was not searched.
- **Real-time PMU streaming or protocol support.** openPDC and pyPMU do this.

## 4. Could not find or verify

- A public real transmission PMU recording with the matching network graph. The PNNL library page does not state PMU count, rate, licence or topology; the paper itself was not reachable.
- The ORNL event library site returned errors, so its access terms are unchecked.
- The arXiv API was rate-limited throughout; I used web search plus arXiv pages, so recent preprints may be missing.
- Contest team scores, the ESIG practitioner guide (file too large) and the RATLLE code location.
- A tested claim that graph sharing improves damping estimates on *measured* data. My pilot is simulation.
- One real event on which independent groups agree about a DMD source location.

## 5. Questions for a second round

1. Does the generator fit keep its advantage on the 240-bus contest cases (detailed machines, partial measurement, unknown inertia), against tuned SSI and plain DMD? This decides candidates 1, 3 and 4.
2. Do the public building files contain zone adjacency, and does zone coupling reduce multi-day error over per-zone ARX on an unseen building?
3. Can node constants (inertia, heat capacity) be estimated together with the shared rates, for example as a low-dimensional random effect, without losing transfer?

## 6. Sources

Power
- [P1] Venkatasubramanian et al., Effect of Transmission Line Switching on Damping of Interarea Modes, 2026. https://arxiv.org/abs/2611.29106 [read part]
- [P2] Chen, Bhattacharjee, Chaudhuri, A Data-Driven Method to Identify Major Contributors to Low-Frequency Oscillations, 2025. https://arxiv.org/abs/2505.14267 [read full except parts of the simulated cases]
- [P3] Chen et al. with Energinet, Data-Driven Post-Event Analysis with Real-World Oscillation Data from Denmark, 2025. https://arxiv.org/abs/2511.20939 [read full]
- [P4] Overbye, Kunkolienkar, On the Existence of Distinct Inter-Area Electro-Mechanical Modes in North American Electric Grids, 2023. https://overbye.engr.tamu.edu/wp-content/uploads/sites/146/2023/04/Overbye_Final_Modes_KPEC23.pdf [read part]
- [P5] PNNL-39191, Measurement Adequacy for Monitoring Data Center Oscillations, 2026. https://naspi.org/sites/default/files/reference_documents/Measurement%20Adequacy%20for%20Monitoring%20Data%20Center%20Oscillations.pdf [read part]
- [P6] PNNL-39459, oscillations induced by large loads (RATLLE), 2026. https://www.pnnl.gov/publications/methodology-evaluate-grid-reliability-impact-oscillations-induced-large-loads [page read]
- [P7] IEEE PES Task Force on Forced Oscillations. https://web.eecs.utk.edu/~kaisun/FOTF/index.html [page read]
- [P8] Forced Oscillations in Power Systems Induced by Data Centers Hosting AI Workloads, 2026. https://arxiv.org/abs/2609.27698 [read part]
- [P9] Delabays, Lokhov, Tyloo, Vuffray, Locating the source of forced oscillations in transmission power grids, PRX Energy 2023. https://arxiv.org/abs/2211.16064 [read part]
- [P10] Liu, Zhu, Kekatos, Data-driven Forced Oscillation Localization using Inferred Impulse Responses. https://arxiv.org/abs/2310.01656 [read part]
- Netto, Susuki, Mili, Data-Driven Participation Factors for Nonlinear Systems, 2018. https://arxiv.org/abs/1806.01344 [read abstract]
- [T1] Chalmers thesis, DMD for oscillation tracking in Nordic PMU data. https://odr.chalmers.se/bitstreams/76babd8a-45e6-4bdc-9df2-0e63315edf13/download [read part: discussion]
- PNNL open suite with OBAT and Archive Walker, PNNL-30492. https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-30492.pdf [snippet only]
- RTE source-location script. https://github.com/rte-france/oscillation-analysis-with-scada-data [repository metadata only]

Data
- [D1] https://web.eecs.utk.edu/~kaisun/Oscillation/2021Contest/ and http://web.eecs.utk.edu/~kaisun/Oscillation/contestcases.html [page read; no terms of use stated]
- [D2] https://web.eecs.utk.edu/~kaisun/Oscillation/actualcases.html [page read]
- [D3] https://www.tensorflow.org/datasets/catalog/smart_buildings [page read]
- PNNL event library. https://www.pnnl.gov/publications/open-source-library-phasor-measurement-unit-data-capturing-real-bulk-power-systems [page read]
- Frequency database. https://arxiv.org/abs/2006.01771 [read abstract]
- KW51. https://zenodo.org/record/3745914 [page read]. LUMO. https://service.tib.eu/ldmservice/dataset/luh-lumo [snippet only]

Buildings
- [B1] Di Natale et al., Towards Scalable Physically Consistent Neural Networks. https://arxiv.org/abs/2212.12380 [read part]
- [B2] Goldfeder et al., The Smart Buildings Control Suite. https://arxiv.org/abs/2410.03756 [read part]
- [B3] UrbanAI 2025 Challenge: Linear vs Transformer Models. https://arxiv.org/abs/2512.10866 [read part]

Network autoregression
- [G1] Nason, Wei, JRSS A 185(4), 2022. https://academic.oup.com/jrsssa/article/185/4/1778/7069418 [page read]
- [G2] Knight et al., GNAR package paper. https://arxiv.org/abs/1912.04758 [read part]
- [G3] GNAR reference manual. https://ftp.fau.de/cran/web/packages/GNAR/refman/GNAR.html [page read]
- [G4] Nason, Palasciano, RaGNAR. https://arxiv.org/abs/2505.04423 [read part]
- [G5] Mantziou et al., GDP nowcasting. https://arxiv.org/abs/2411.02029 [read part]

Other
- [O1] pyOMA2. https://pyoma.readthedocs.io/en/main/ and https://github.com/dagghe/pyOMA2/issues [page read; issue titles only]
- [O2] Jian et al., Graph Neural Networks for Operational Modal Analysis of Populations. https://arxiv.org/abs/2407.06492 [read part]
- [R1] Yang et al., shared Koopman eigenmodes for traffic. https://arxiv.org/abs/2409.04728 [read part]
- [R2] Do We Really Need Graph Neural Networks for Traffic Forecasting? https://arxiv.org/abs/2301.12603 [read abstract]
- [C1] A Hybrid Deep-Learning Model for El Nino in the Low-Data Regime. https://arxiv.org/abs/2412.03743 [read part]
- [M1] Rethinking the Evaluation of Microservice RCA. https://arxiv.org/abs/2510.04711 [read abstract]
