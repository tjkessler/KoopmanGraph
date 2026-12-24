# What KoopmanGraph needs next

Literature and software review, 2026-12-23, for version 0.18.0. Biology was excluded.

**Status.** Items 1 to 6 were built on 2026-12-24 (see `CHANGELOG.md`). Building and reviewing them
changed two recommendations:

- Rescaling averages over the observed neighbors, suggested in item 6, was the worst of the rules
  tried and biased the coupling by 10 to 50%. Interpolating gaps in time, with less weight for rows
  that then fit worse, was best or close to it everywhere
  (`2026-12-feature-gaps/checks/missing_rules.py`).
- Item 1 says to refuse if the best held-out error exceeds a third of that of repeating the last
  value. The search warns instead, and refuses only if nothing beats repeating the last value. Noisy
  or driven systems can have no better model, and the user may still want the best one.

## Short answer

The library does not need more operators. It needs its recommended first model, `GraphDMDBaseline`,
to be **configured well, checked, and accepted by the rest of the library**. In our tests,
choosing the settings on held-out graphs gained more than almost any new method.

The most useful position is one that we found no other tool to hold: a single least-squares fit shared by all nodes
that moves to an unseen graph, gives that graph's modes with honest error bars, and warns when the
forecast will grow without reason. Most parts exist elsewhere (PySINDy, GNAR, pyOMA2, linearmodels).
The combination does not, as far as we could find.

One caution applies to everything below. **Transfer between graphs has never been shown on real data**, by this
library or in any paper found. On most real public data sets the graph adds little once a node's
own past is known.

## How this was done

Eight searches covered Koopman methods, network dynamics, Koopman on graphs, control, applications,
software, forecasting, and statistics. A second round ran a stress test (1,820 runs on eight
simulated systems), searched for real data, checked competing tools, verified 44 cited claims, and
reviewed the draft list critically. I repeated the decisive numbers with my own code; those are
marked **(repeated)**. All numbers are from simulations unless marked **real data**.

## Next release

| | Feature | Why | Size |
|---|---|---|---|
| 1 | Choose settings on held-out graphs, with a growth guard | Largest gain for the least code | about 250 lines |
| 2 | Make `GraphDMDBaseline` a full member of the library | Five of the library's own tools reject it | about 500 lines, in parts |
| 3 | Growth check on new graphs | Transfer fails silently today | small, shared with 1 |
| 4 | Inputs and known constants at each node | Most common need in related papers | about 120 lines |
| 5 | Damping ratio, participation, matrix export | Standard output in power and structural engineering | about 150 lines |
| 6 | Corrections to a fit and to the docs | Current behavior misleads | small |

Line counts are rough estimates for source code. Tests and docs about double them.

### 1. Choose settings on held-out graphs, with a growth guard

The default coupling, `adjacency="symmetric"` with one hop, is a habit from graph neural networks. It does
not leave equal values equal on a graph with unequal degrees, so it cannot represent diffusion,
circuits, or power grids exactly.

| Forecast error on unseen graphs | Default | Chosen on held-out graphs | Chosen, with guard |
|---|---|---|---|
| Tutorial 57 grid, 144 nodes **(repeated)** | 0.48 | 0.006 | not needed |
| Swing equation, 300 nodes with large hubs **(repeated)** | 0.55 | 0.035 | 0.027 |
| Runs worse than holding the last value, eight systems with hubs | not counted | 61 of 160 | 3 of 160 |

Choosing alone is risky: it can prefer several hops, which explode on graphs with larger hubs. The
guard skips any setting whose modes would grow on the target graph and did not in training. In my
check it caught all 80 failing fits and rejected 5 of 244 good ones.

**Smallest version:** `select_graph_dmd(recordings, target=graph)` over coupling form, hops, delays,
dictionary, and ridge. Hold out whole graphs, or blocks of time if there is only one recording.
Refuse if the best held-out error exceeds a third of that of holding the last value; this
threshold still needs a fresh test. Warn when `adjacency` is not set, then change the default later.

### 2. Make `GraphDMDBaseline` a full member

- **It fails** in `spectral_residuals`, `decode_mode_shapes`, `ConformalKoopmanUQ`,
  `KoopmanObserver`, and `export_inference_module`, and it has no `save` **(repeated)**. The docs say to
  fit it first and then check its residuals. It is also missing from the top-level package.
- **Own data are hard to load.** Twelve natural inputs, such as a DataFrame or a NetworkX graph, all raise errors.
- **A wrong node order goes unnoticed.** With shuffled nodes, a coupling of 0.150 was estimated as
  0.019 while the one-step error rose by 1%. Matching a table to a graph by name prevents this.

**Smallest version:** export it, print a readable summary, add `save`, make residuals and mode shapes
accept it, read a DataFrame with a NetworkX graph by name, return the regression as a labelled table, and
add one forecast plot. Conformal intervals, the observer, and support for delays can follow.

### 3. Growth check on new graphs

`critical_eigenvalue` exists only in `benchmarks/size_transfer/common.py`. The size-transfer study
predicted 3,933 of 3,940 failures with it. Put the check into `predict` and `spectrum`.

Word it as "modes grow on this graph and did not in training". Growth can be correct. It has
two blind spots: directed chains, where a disturbance can grow thousands of times while every
eigenvalue stays below 1, and stable forecasts that are simply wrong. For directed graphs, also report the largest
amplification over the forecast horizon.

### 4. Inputs and known constants at each node

At least 12 research groups fit network models with inputs at single nodes. Control is also the largest theme in
PyDMD's issue tracker. Today `GraphDMDBaseline` drops inputs with a warning, and `DMDcBaseline` has no
graph. On an unseen 100-node grid the error was 0.034 with inputs and 0.191 without.

**Smallest version:** add input columns to the existing regression, allow a known scale per node
(such as inertia), and accept `controls=` and `future_topologies=` in `predict`.

### 5. Damping ratio, participation, and matrix export

Engineers report frequency, damping ratio, mode shape with phase, and participation factors. The
library returns only growth rates, frequencies, and shapes. Add the missing columns to
`KoopmanSpectrum`, and return `A, B, C` and the offset for a given graph. That opens python-control, CVXPY,
and do-mpc without more control code here.

### 6. Corrections

- **Missing neighbors bias the fit.** A missing reading's filler value still enters its neighbors' sums. With 20%
  missing, the coupling was off by 6% with filler 0 and by 84% with filler 5 **(repeated)**. `data.rst` mentions this,
  but the fit should handle it: rescale averages over the observed neighbors, and bridge short gaps for sums.
- **"Does the graph help?" is answered too simply.** The docs say to fit once with `filter_degree=0` and compare. For nodes
  that do not influence each other but share a driver, noisy sensors made the graph look helpful in 71 to 99% of recordings
  **(repeated)**, usually by less than 2%. Say that a lower error is not evidence of influence, ask
  for a margin at the user's own horizon, and remove the season first.

## The release after

7. **Error bars for rates and frequencies.** Referees will ask for them first. Textbook intervals covered the true
   decay rate in 45% of cases; clustered by recording and corrected for noise, 95%. On **real** PEMS07
   data, naive standard errors were 6 to 10 times too small. Ship them only with the noise correction, and only for one or two
   delays: with 3 to 12 delays on PEMS07 the corrected fit was unstable in 11 of 12 cases.
8. **Delays in the residual check, conformal intervals, and observer.** Sensor data need delays, and these tools
   refuse or mishandle them.
9. **A seasonal profile per node.** On **real** PEMS07 traffic the 12-step error fell from 33.4 to 21.2 vehicles
   **(repeated)**; no other change came close. It needs at least two full periods of data: with one week it
   failed. It is one data set, so test power or water demand too.
10. **An offset per node**, as an option in the search of item 1. It cut errors 4 to 280 times in six of
    seven systems when nodes hid a constant, and did harm when they did not.
11. **Fitting rates instead of steps**, for uneven time steps and for damping under strong noise. It is
    not a better forecaster: linear rates beat well-chosen steps in 28% of clean runs.

## Only after a test on real data

12. **Pairwise coupling terms**, such as `sin(x_j - x_i)`, with `linearize(state, graph)` to recover modes. This is the
    largest accuracy gain found: it beat the tuned library in 89% of 540 clean runs, with a median error
    about 100 times lower. A 2026 paper proves that larger node dictionaries cannot replace such terms. But with
    unequal nodes it won only 12% of runs, and with wrong links 23%. Real networks have both. PySINDy can already fit such a law on
    reshaped data, so start with a docs page.
13. **Stable rate models for every undirected graph**, from the size-transfer study.
14. **Node-specific matrices shrunk toward the shared one.** At most 3% better on real traffic.

**The deciding test: car platoons.** Each car reacts to the one ahead, so the graph is known and coupling
drives the motion. On real cars a linear law already beats small neural models (speed error 0.345 against 0.406 m/s for an LSTM).
Nobody appears to have fitted one shared law and tested it on other or longer platoons. The proposed protocol
sets the failure criteria in advance. It tests transfer of forecasts, not modes. For modes, 88 real European grid recordings are
available under CC BY 4.0, without a graph. The platoon server is offline until about 4 January.

## Remove or demote

| Module | Action | Reason |
|---|---|---|
| `TubeKoopmanMPC` | Deprecate now | No tutorial uses it, and its own docs admit the missing guarantee |
| `KoopmanMPC` | Deprecate once item 5 exists | Refuses coupled operators and steers only the node average |
| `GraphKoopmanEnv` | Demote | Works with coupled models, but uses one input for all nodes |
| Sheaf, cell, simplicial, cochain | Move out of the top level | No Koopman paper found that uses them |
| Hypergraph | Keep, but move out of the main table | 37 source files mention it |

## Considered and rejected

- **A test for influence between nodes.** I first recommended one. If the shared driver has memory, as weather
  and demand do, it reported coupling that does not exist in 37 to 99% of cases **(repeated)**.
- **Re-lifting the state at every step.** It diverged with 1% noise **(repeated)**. Every five steps with a range limit it was
  safe, but only modestly better.
- **Distributed control, data-enabled predictive control, sensor placement:** other tools do these.
- **More neural forecasters, foundation-model wrappers, bagged DMD, rigged DMD, finite-sample bounds:** no gain
  for a model with a handful of shared coefficients.
- **EM for noise levels, fitting in chunks:** wait until someone needs them.

## What remains unknown

- Whether transfer between graphs works on any real network.
- Whether users want these features. The evidence is papers and other projects' issue trackers, not requests to this one.
- How the methods behave on weighted or directed real graphs, and with inputs that react to the state.
- Some recent preprints may be missing, because arXiv limited automated searches.

Also note: the code of a closely related paper ([Guo et al., arXiv 2408.12277](https://arxiv.org/abs/2408.12277)) is in
another GitHub repository that is also named KoopmanGraph.

## Key sources

- Pairwise terms: [Peng et al. 2026](https://arxiv.org/abs/2606.17797), Proposition IV.1. The bound concerns the observable x²,
  not the forecast of x.
- Noise correction with earlier readings: [Wanner and Mezić 2022](https://arxiv.org/abs/2011.00078).
  Noise bias: [Dawson et al. 2016](https://arxiv.org/abs/1507.02264).
- Seasonal baselines for traffic: [arXiv 2608.20980](https://arxiv.org/abs/2608.20980).
- Transfer and unequal degrees: [Laber et al. 2026](https://arxiv.org/abs/2602.08980).
- Inputs at nodes: [Li et al. 2020](https://arxiv.org/abs/1910.08264),
  [Heersink et al. 2017](https://arxiv.org/abs/1709.02883).
- Modes in real grid events: [arXiv 2505.14267](https://arxiv.org/abs/2505.14267),
  [arXiv 2511.20939](https://arxiv.org/abs/2511.20939).
- Platoons: [arXiv 2610.24588](https://arxiv.org/abs/2610.24588), [OpenACC](https://data.europa.eu/data/datasets/9702c950-c80f-4d2f-982f-44d06ea0009f).
  Grid recordings: [Zenodo 23541810](https://zenodo.org/records/23541810).
- Neighboring tools: [PySINDy](https://github.com/dynamicslab/pysindy), [GNAR](https://arxiv.org/abs/1912.04758),
  [pyOMA2](https://pyoma.readthedocs.io/en/main/).

The full reports, with their sources and how closely each was read, are in
[`2026-12-feature-gaps/`](2026-12-feature-gaps/), and my own scripts are in its `checks/` folder. Where they disagree with this page, this page is the
later judgment. Read `citations.md` there before quoting a number from a paper.
