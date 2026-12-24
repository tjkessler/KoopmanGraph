# Round 2. Real data in which network coupling drives the dynamics

Date 2026-12-23. No dataset was downloaded. I read landing pages, metadata, papers, file listings and READMEs. For two zip files I read only
the table of contents. Read marks: [full] = methods and results read; [part] = the passages used here; [abstract]; [page] = record or landing page;
[snippet] = search result only. **[mine]** = my own arithmetic or simulation. Helper scripts and the simulation: `round2/data/`.

## 0. Answer

1. **Yes, such data exist, in two places: car platoons and electronic oscillator circuits.** In both the graph is known by construction, the
   coupling is the main driver, there is no season, and the licence allows use.
2. **Platoons are the better first test.** On real cars a *linear* follow-the-leader law already beats small neural models. But every published fit is per
   car or per pair. I found nobody who fitted one shared law and tested it on another or longer chain. That is this library's claim, and it is untested.
3. **Rivers should not become the lead domain.** Two controlled tests found no value in the true river graph once a gauge's own past is known.
4. **Buildings and rail are weak** as evidence for coupling. For **grids**, a licensed real transmission PMU set now exists, but it has no graph.
5. Two round-1 statements need correcting (section 5).

## 1. Does the graph help on real data? Published tests with numbers

| Domain, data | Test | Result | Verdict |
|---|---|---|---|
| Rivers, LamaH-CE, hourly, 358 gauges, 6 h ahead [R1, full] | isolated gauges vs true graph, 3 networks, 3 directions, 6 edge types | NSE isolated 83.1-85.1%, best with any graph 85.6%, MLP 85.4%; standard deviation between folds 0.2-5 | **no gain** |
| Rivers, eastern US, daily, 183 basins [R2, abstract] | true upstream vs other gauges at equal distance | Upstream discharge adds 0.035 NSE, but an equally near non-upstream gauge adds as much. Once the basin's own previous day is known, neither adds a significant gain | **no gain from connectivity** |
| Rivers, Danube, daily, 530 gauges [R3, part] | routing layer vs none, *no* past discharge as input | mean NSE 0.46 -> 0.61, better at 78% of gauges, worse in headwaters | gain, but the baseline is denied its own past |
| Rivers, India, water level [R4, full] | **linear** model with shared part and river tree vs flat linear | better at 29 of 39 and 10 of 13 gauges; median gain in persistence-skill 0.012 and 0.029 **[mine]**; larger with little data | **small gain, linear model** |
| Rivers, US [R5, part] | river-graph module removed | NSE 0.86 -> 0.82 (short), 0.72 -> 0.62 (long) | gain, no persistence baseline reported |
| Rail, Belgium, 94.5 M events [T1, part] | graph network vs one-train LSTM | MAE 73.6 s vs 74.6 s; hold-last-delay 96.7 s | +1.3% |
| Rail, Netherlands [T2, part] | graph network vs hold-last-delay | MAE 1.09 vs **0.97** min | **loses** |
| Building, one floor, 2 days [B1, part] | air exchange between zones added | largest error about 6 F -> 3 F | gain, one building, no statistics |
| Traffic, PEMS07 (round 1) | graph after season is removed | +0.2% error | no gain |
| 28 circuits, 20 wirings [O2, part] | one **shared** coupling function vs separate ones | finds the true links better in all 20 networks, at two coupling strengths (figure only, no numbers printed) | **sharing helps**; link recovery, not forecasting |
| Cars, OpenACC, 236 encounters, 5 s ahead [C1, part] | leader-driven laws, all given the leader | speed RMSE: linear constant-time-headway law 0.345 m/s, IDM 0.359, LSTM 0.406, DNN 0.412, deep Koopman 0.721 | **linear wins among those tested** |

The pattern: the graph helps when a node's own past does *not* already contain the neighbour's effect. That needs a strong exogenous disturbance that
enters at one place and travels. Slow, smooth, commonly forced fields (daily rivers, traffic, rooms) fail this condition.

## 2. The best six

### D1. Car platoons: OpenACC, plus companions
- **System.** Cars in one lane. Each reacts to the car ahead: gap' = v_ahead - v, v' = k1 (gap - eta - th v) + k2 (v_ahead - v), with a delay.
  A disturbance grows along the chain: in a field test 6 mph at the leader became 25 mph at the last of 8 cars [C2, part].
- **Size.** 10 Hz. AstaZero: 5 cars, **7 recorded platoons in 3 different orders**, closed track, precision 0.02 m/s and 0.02 m [C3, part].
  ZalaZone: 10 different car models, two tracks. Vicolungo: 5 followers, and a two-car campaign, public motorway [C4, part].
- **Graphs.** Directed chains of 2 to 10 cars. No branching and no hubs.
- **Inputs.** Leader speed (enters at one node). Constants per car: time gap, model. Road slope exists for AstaZero.
- **Missing data.** Complete in follow mode as far as papers say; driver take-overs must be cut. Not checked in the files.
- **Licence.** European Commission reuse notice (Decision 2011/833/EU: reuse with attribution) [C5, page]. A cleaned copy as leader-follower
  pairs, including AstaZero (78 MB) and ZalaZone (290 MB), is on figshare under **CC0** [C6, page]. Attribute OpenACC in any case.
- **Access.** No registration. **The JRC server was down on 23 December, announced until 3 or 4 January**, so I could not see its file list.
- **Baselines.** Table above. Per-car linear delay model on 7 cars: test speed RMSE 0.09-0.76 m/s, gap 0.5-9.5 m [C2]. Of 90 models on AstaZero, Gipps types
  fit best, the linear controller with Gipps spacing was the best controller, IDM was the most robust on other platoons [C3].
  Six-car NGSIM platoons, position RMSE: deep Koopman 2.7 m, LSTM 3.3, IDM 5.2, DMD 13.1 [C7, part].
- **Companions.** Ring of 14 cars, 40 min, drone, **CC BY 4.0**, trajectories in one 49.8 GB zip with the videos [C8, page]. Ring of 22 cars, Arizona, 116 MB, *no
  licence stated* [C9, page]. Two-car tests plus the 8-car platoon, Vanderbilt, *no licence stated* [C10, page]: ask the authors.
- **Exercises.** F1, F2 (acceleration limits, spacing curve), F3, F5, F8 (amplification per link), F10 (cars differ).
- **Weak points.** A chain has one neighbour per node, so summing over neighbours and hubs are not tested. Few independent recordings.

### D2. 28 Rossler circuits on 20 wirings
- 30 kHz, 30,000 samples, 101 coupling strengths, 3 repeats, 20 undirected graphs, 16-bit, 1500 Hz low-pass [O1, part; record page]. Coupling is linear and
  diffusive, (v2_j - v2_i), known exactly. Part tolerances make nodes unequal.
- No inputs. No missing data reported. Only **one of three voltages** is recorded. Chaotic, so point forecasts have a short horizon.
- **CC BY 4.0**, 20 files of about 1.03 GB each, wiring in a separate 10 kB file. No smaller version exists.
- Baselines: link recovery only [O2]. **No published forecast on it found.** The degree sequence contains hubs but is the same in all 20 graphs: it tests
  rewiring, not larger hubs.
- Siblings by the same groups, CC BY 4.0: random and small-world wirings with 701 coupling levels (35 and 36 GB; coupling computed digitally), a 6-node star (6.8 GB) [O3, page].
- **Exercises.** F2 (is the learned coupling a straight line?), F5, F6 (delays), F10, F14. Not F3, F4.

### D3. River gauges: CausalRivers (small) and LamaH-CE (with rain)
- **CausalRivers.** 15 min, 2019-2023. East Germany 666 gauges and 651 edges, Bavaria 494 and 490, Elbe flood 42 and 42. **133 MB zip**, with the graphs as NetworkX
  pickles and the series as CSV (listing checked). Raw values, no gap filling. No rain in the zip; scripts fetch it from the weather service. Tides, dams and
  canals are included. Data licence Germany, attribution 2.0; the repository itself has no licence file [R6, part].
- **LamaH-CE.** 859 gauges, hourly and daily, 1981-2017, next-downstream id, river length and slope between gauges, 15 weather variables including rain,
  attributes for human impact. About 80% of gauges have no remaining gaps. 14.8 GB hourly, 1.5 GB daily. **Licence conflict:** the Zenodo field says CC BY 4.0, the
  description says CC **BY-SA** 4.0; Czech data may not be used for operational warnings [R7, part; page].
- **Baselines.** Linear Granger model finds the links with AUROC 0.80-0.82 on 3- and 5-node random or close subgraphs. "The larger river is downstream" gives 0.75-0.80 [R6]. No forecast benchmark found on CausalRivers.
- **Exercises.** F1, F3 (residence time per reach, rain), F4, F5, F10, F12, F13. A linear reservoir chain is exactly F1 with F3: Q' = (inflow + rain - Q)/K.

### D4. Rooms: ORNL two-storey test building, TwinHouses, Google SB1
- **ORNL.** 10 zones, 2 floors, 1 minute, seven tests of about one week, *unoccupied*, two of them with heating and cooling off, over 500 sensors, weather. 43 MB, **CC BY 4.0**,
  floor plan as a figure [B2, part]. The two free-floating weeks are where wall coupling should be visible.
- **TwinHouses.** Two identical real houses, 7 rooms each, 15 min, 15 months, raw data with gaps marked, about 15 MB, **CC BY-SA 4.0**, floor plan and door states [B3, part].
  The other 958 buildings of that set are *simulated*.
- **Google SB1.** 5 min; the 639 MB zip contains `floorplan.npy`, `device_layout_map.json` and `zone_info_dicts.pickle` (listing checked). So adjacency can be
  **derived**, for one building. Equivalent zips for buildings 2-4 do not exist at the same address. I found no data licence.
- **Baselines.** Section 1, and round 1 (single-building models, 1.17-1.79 K).
- **Exercises.** F3, F5, F7, F9, F12. Few graphs, so transfer is hardly testable.

### D5. Train delays: RIDE / Infrabel
- Belgium 2023-2025, 1,355 points, 1,797 links, 94.5 M events, weather, fixed splits. **CC BY 4.0**, source CC0 [T1]. A Polish set with topology, 80 days, 65 MB, CC BY 4.0 [T3, page].
- A *linear* diffusion model on this network exists: rates from the timetable, dD/dt = G D, no fitting. It reproduces the rank order of delays among about 3-17 regions,
  not at single stations, and has no comparison with a simple baseline [T4, part].
- **Exercises.** F1, F3, F5, F13. Expected outcome: failure, see section 1. Value: an honest negative example.

### D6. European transmission PMU recordings: for modes, not for coupling
- 88 cases from February 2023 to October 2026, up to 9 stations from Spain to Latvia, 10 samples/s and native 10 or 50, frequency and angle. Includes the 28 April 2025
  blackout, 25 ringdowns after trips, 39 poorly damped episodes. Damping and mode shape by a standard method for each case. 592 MB, **CC BY 4.0** [G1, page].
- **No network graph**, one distribution-level station for Iberia with a gap from May to December 2025, clock lags of 0.3-3 s.
- **Exercises.** F8, F5 (error bars), F1 (noise), F12. It cannot test graph sharing. It is the natural real tutorial for the modal report.

## 3. Rankings

### (a) Dataset to ship or load
1. **OpenACC platoons, as a loader** with a sample of a few MB. Small, physical units, both states measured, inputs, chains of different length and order, and the one domain
   where a linear coupled law is known to work on real data. Wait until the server is back and the reuse text can be shipped with it.
2. **Rossler circuits, as a reduced copy** (all 20 graphs, about 6 coupling strengths, one repeat, about 0.2 GB before compression **[mine]**). The only clean set with many graphs and
   several neighbours per node. Ship it *only after* a pilot shows a useful horizon from one voltage.
3. CausalRivers, loader only. PMU cases, tutorial only.

### (b) The single case study: "fit on short chains, forecast other chains"
**Question.** Does one shared linear rate law, fitted on some platoons, forecast cars in other orders and longer platoons from the leader alone?

- **Data.** AstaZero P1-P7. Leave one *order* out (P1-2, P3-5, P6-7), never random time splits. Then ZalaZone, 10 cars, as the length test.
- **Task.** Give the first 10 s of all cars and the leader's full speed. Forecast all followers open loop for 10, 30, 60 s. Score speed and gap, all cars and the last car,
  and the head-to-tail amplification.
- **Models.** Hold last; own past only; leader shifted in time (Newell); shared linear law (F1+F3); plus pairwise terms and acceleration limits (F2); shared law with shrunken
  per-car corrections from 60 s of that car (F10); per-car linear law and IDM as upper references.
- **Graph controls.** True order; shuffled order; everyone linked to the leader; nearest non-adjacent car. All cars carry the same signal, so this control is essential.
  It is the one that removed the river effect in [R2].
- **It counts as failure if any of these holds** (thresholds are my proposal, fix them before the data are opened):
  1. the shared law does not beat both own-past and shifted-leader by 20% in last-car speed error at 30 s on every held-out order;
  2. the true order does not beat the shuffled order: then there is no graph claim;
  3. shared error exceeds twice the per-car error, and per-car corrections do not close half of that gap: then "one rule for all nodes" is wrong for real devices;
  4. measured head-to-tail amplification lies outside the reported interval in more than 1 of 5 cases.
- **What to expect [mine, simulation only].** I drew cars from the published per-car parameters [C2], added noise, fitted on 4-follower chains and forecast 60 s open loop.
  Median over 20 runs of speed RMSE over all cars, m/s:

| Test chain | shared graph law | own speed only | shifted leader | per-car law |
|---|---|---|---|---|
| 7 followers, mixed models | 1.39 | 4.18 | 2.92 | 0.35 |
| 7 followers, one model, 10% spread | 0.42 | 2.79 | 2.03 | 0.37 |
| 14 followers, one model | 1.61 | 9.74 | 6.66 | 1.49 |
| 14 followers, mixed models | **13.6** | 14.1 | 9.6 | 8.7 |

  So the test can separate the models at 5 to 8 cars. **Criterion 3 is likely to be the one that fails** for mixed fleets. In long mixed chains all linear forecasts
  leave the physical range, because small gains per link multiply.
- **A lesson for F16.** The same law can be stable on an open road and unstable on a ring [C2]. A fit forced to be stable on *every* graph could not represent this. Stability must stay an option.
- **Second study, designed to be hard: rivers.** CausalRivers at 1 h. Train on East Germany, test on Bavaria. Ladder: hold last, own lags, plus rain, plus true upstream, plus
  *equally distant non-upstream* gauge. Group by travel time against lead time. Use m3/s, not per-gauge scaling, so that water is conserved. Failure: true upstream is not
  better than the matched gauge. My guess is a gain only on large rivers when travel time exceeds the lead time.
- **Third: circuits.** Train on 15 wirings, test on 5. Compare true, rewired and no graph.

### (c) Should rivers or another domain lead?
**No.** Rivers have the best graphs and sizes but the weakest evidence for the graph, and hydrology already has routing models with learned parameters. One of these beat both a
homogeneous machine-learning model and plain summing of runoff, but only above 2,000 km2 [R8, abstract via search]. Buildings should be demoted from "second domain" to an example. Proposal:
- **Proof domain: car-following chains.** Demand is visible: five Koopman papers since 2024 [C1, C7, C11-C13]. One criticises that current methods learn one operator
  "for a fixed platoon configuration" [C11, part], which is exactly what a graph-shared operator avoids.
- **Application domain: grids**, for the modal report (F8), now with real recordings. Do not claim that graph sharing helps there.
- **Stress test: rivers.** Report the result whichever way it goes.
- If the platoon test fails on criterion 2, the front page should not claim more than simulated evidence.

## 4. Considered and rejected
- **Sewers.** UWO Fehraltorf (124 sensors, 70 hydraulic, 1-5 min, 2019-2021, network data, SWMM model, **CC0**) and Bellinge (13 level meters, 1 min, 2010-2020, **CC BY 4.0**) [S1, S2, part]. The best reserve:
  rain-driven, pipes known, short travel times. No published test of the graph, pumps and weirs make it nonlinear, one graph each.
- **Water supply.** BattLeDIM / L-Town measurements are **simulated**; DiTEC-WDN too. Stockholm: real flow and pressure, CC BY 4.0, 30 MB, topology not mentioned [W1, page].
- **District heating.** Open sets are plant or substation level, no pipe graph found [snippet].
- **Gas.** A real 3-minute state set exists at a German operator, used in a research cooperation; no public copy found [part]. GasLib and SciGRID_gas are topology.
- **SoCal 28-bus** campus grid: real, circuit known, 1 s magnitudes, 10 s phasors, but over 10 TB, account approval needed, and loads drive it, not network dynamics [G2, page].
- **EPFL, LBNL, Cyprus PMU sets.** Real, 2-6 units, no graph with dynamics. NASPI 2021 contest: simulated. ISO-NE events: real, no licence stated, no graph (round 1).
- **Freeway with ramps.** Portland I-205, mainline and on-ramps, two months, CC BY-SA 3.0 [F1, page]. Seasonal like PEMS. Low priority.
- **Wind farms.** Kelmarsh and Penmanshiel, CC BY 4.0, 10 min. Coupling depends on wind direction, so the graph changes with the input. The one graph study read as snippet had no persistence baseline.
- **Traffic matrices.** Abilene, GEANT: loads follow demand, topology acts through static routing. No topology test with a linear baseline found; licence unverified.
- **Opinion experiments.** The averaging model is a graph-shared linear law, but only 3 rounds, and the public copy has a network *type* and no edge list in the columns that I saw [P1, page].
- **Economics (GNAR).** The round-2 citation check shows that AR(1) without a network has 39.1 against 38.4: no real evidence.
- **Pendulums, metronomes, electrochemical oscillators.** No public multi-node recording with a known coupling matrix found. The "Huygens" record holds simulation videos.
- **Irradiance and weather stations.** Advection is real, but the graph is the wind. Not pursued.

## 5. Corrections to round 1
- E, section 4: a public real transmission PMU set *does* exist now (D6), still without a network graph.
- E, question 2: zone adjacency is not listed as such, but it can be derived for building SB1 (D4).
- B, candidate 5: the circuits do have hubs. What is missing is variation of the degree sequence between graphs.

## 6. Not verified
- File lists, columns and gaps of OpenACC (server down). Whether the CC0 copy keeps car order: it stores pairs with car ids, so order must be rebuilt.
- Whether a linear or pairwise model forecasts the circuits at all from one voltage.
- [R2] was read as an abstract (workshop poster). [R8] and the sewer graph papers through search results only.
- [C1] is from the group that publishes one of its two datasets. All its models see the *true future leader speed*, and its neural models are fitted to 5-11 s of data, which favours physical laws.
- No study found that fits one shared law across different cars and tests longer chains. My search was broad, not exhaustive.

## 7. Next steps
1. After 4 January: open one AstaZero file (needs permission to download), check order and gaps, run the ladder. About one day of work for one person.
2. Ask the Vanderbilt authors for a licence: two-car tests plus an 8-car platoon *of the same car* is the cleanest size-transfer test found.
3. One circuit network (1 GB) as a go/no-go pilot for D2.

## Sources
Cars: [C1] https://arxiv.org/abs/2610.24588 · [C2] https://arxiv.org/abs/1905.02108 · [C3] https://arxiv.org/abs/2107.07832 · [C4] https://arxiv.org/abs/2105.05380 ·
[C5] https://data.europa.eu/data/datasets/9702c950-c80f-4d2f-982f-44d06ea0009f · [C6] https://doi.org/10.6084/m9.figshare.26339512, paper https://arxiv.org/abs/2406.00009 ·
[C7] https://arxiv.org/abs/2406.14696 · [C8] https://zenodo.org/records/15124431 · [C9] https://ir.vanderbilt.edu/handle/1803/9358 · [C10] https://acc-dataset.github.io/datasets ·
[C11] https://arxiv.org/abs/2502.00043 · [C12] https://arxiv.org/abs/2502.16466 [abstract] · [C13] https://arxiv.org/abs/2504.06240 [abstract]
Circuits: [O1] https://zenodo.org/records/3521009, paper https://pmc.ncbi.nlm.nih.gov/articles/PMC6961064/ · [O2] https://arxiv.org/abs/2310.15990 · [O3] https://zenodo.org/records/17451096, /17451530, /14146078
Rivers: [R1] https://arxiv.org/abs/2405.19836 · [R2] https://neurips.cc/virtual/2026/160446 · [R3] https://doi.org/10.5194/hess-30-2079-2026 · [R4] https://arxiv.org/abs/2007.00595 ·
[R5] https://arxiv.org/abs/2411.17937 · [R6] https://arxiv.org/abs/2503.17452, https://github.com/CausalRivers/causalrivers · [R7] https://zenodo.org/records/5153305, paper https://doi.org/10.5194/essd-13-4529-2021 ·
[R8] https://doi.org/10.1029/2023WR035337
A rebuttal of [R1] with densified graphs exists, https://arxiv.org/abs/2410.05536 [part]; its gains are shown in figures.
Buildings: [B1] https://www.iitg.ac.in/pbarooah/publications/SG_CL_PB_CDC_2011.pdf · [B2] https://doi.org/10.1038/s41597-022-01858-6, data https://doi.org/10.6084/m9.figshare.20520438 ·
[B3] https://arxiv.org/abs/2606.01994, data https://fordatis.fraunhofer.de/handle/fordatis/486 · SB1 https://github.com/google/sbsim
Rail: [T1] https://arxiv.org/abs/2606.05070 · [T2] https://arxiv.org/abs/2510.09350 · [T3] https://zenodo.org/records/23283780 · [T4] https://arxiv.org/abs/2105.06111
Grids: [G1] https://zenodo.org/records/23541810 · [G2] https://github.com/caltech-netlab/digital-twin-dataset
Other: [S1] https://doi.org/10.5194/essd-18-5187-2026 · [S2] https://doi.org/10.5194/essd-13-4779-2021 · [W1] https://zenodo.org/records/18500418 ·
[F1] https://catalog.data.gov/dataset/portland-oregon-test-data-set-freeway-loop-detector-data · [P1] https://github.com/amaatouq/task-dependence · gas: https://arxiv.org/abs/2106.05120
