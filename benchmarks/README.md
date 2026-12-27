# Benchmarks

Each folder holds a script, the settings it ran with, and the JSON record behind any
number quoted in the README or the documentation.

| Folder | Question | Runtime |
|---|---|---|
| `network_transfer/` | Does a model trained on small graphs forecast larger, unseen ones? | about 10 min, one CPU core |
| `size_transfer/` | Why do forecasts explode on larger networks with hubs, and can that be predicted? | see its README |
| `anonymous_crowds/` | Why does a fit to anonymous counts of a crowd get worse with more people, and what helps? | see its README |
| `measured_networks/` | Does a rule fitted to some measured networks forecast others? Car platoons and electronic circuits | hours, needs downloads |
| `pems07/` | How do the models compare on real traffic, against simple references? | see below |
| `v0.15/`, `v0.16/` | Protocol manifests and payload checks. They verify data and settings; they do not train or rank models. | seconds |

## Network transfer

```bash
python benchmarks/network_transfer/run.py           # results.json
python benchmarks/network_transfer/run.py --quick   # a few seconds, not a result
```

Eight 15-node training graphs with 12 snapshots each, five 60-node test graphs, 20
steps ahead, five seeds. The table is on the
[benchmarks page](https://koopmangraph.readthedocs.io/en/latest/benchmarks.html). In
short: the coupled operator transfers, one-step training does not work, and least squares
(`GraphDMDBaseline`) is exact on the linear system, which has the form it assumes, and
ties with the neural model on Kuramoto oscillators. On a network that was itself recorded,
plain DMD has a third of the error on Kuramoto oscillators.

## PEMS07 traffic

```bash
python benchmarks/pems07/run_pems07.py --quick      # smoke test
python benchmarks/pems07/run_pems07.py --num-nodes 50 --days 42 \
    --output benchmarks/pems07/results/pems07_50sensors.json
```

Traffic flow from 50 connected sensors over six weeks (6:2:2 split). Twelve
five-minute readings in, twelve out, 799 test windows. Every learned row sees
deviations from the training-set weekly average, which is the calendar information
the linear reference uses. This is a subset of the public dataset, so do not compare
the numbers with published leaderboards.

| Mean absolute error, vehicles per 5 min | 15 min | 30 min | 60 min | Mean of 12 steps | Training |
|---|---|---|---|---|---|
| Autoregression per sensor, no graph | 27.6 | 29.6 | 31.8 | 29.6 | 1 s |
| Shared autoregression, `filter_degree=0` | 27.8 | 29.9 | 32.0 | 29.8 | 1 s |
| `GraphDMDBaseline`, 12 delays | 28.0 | 30.0 | 32.1 | 29.9 | 1 s |
| STGCN, compact version | 29.3 | 31.0 | 32.9 | 31.0 ± 0.1 | 1011 s |
| Linear graph filter (reference) | 29.6 | 31.5 | 33.4 | 31.4 | – |
| `GraphKoopmanModel`, `koopman="graph"`, stable | 32.2 | 33.6 | 34.9 | 33.4 ± 0.7 | 429 s |
| `GraphKoopmanModel`, `koopman="pernode"`, dense | 32.0 | 33.7 | 35.3 | 33.5 ± 1.0 | 373 s |
| Weekly average | 34.8 | 34.8 | 34.7 | 34.9 | – |
| Hold last value | 38.5 | 49.4 | 71.9 | 51.4 | – |
| Damped persistence | 38.9 | 50.0 | 72.5 | 51.9 | – |

Three seeds, mean ± standard deviation. The record is
`pems07/results/pems07_50sensors.json`. Training times are from a busy laptop with two
threads per run; `--merge` combined runs that were split by model and seed.

What it shows:

- Least squares with twelve lags is best, and the graph does not add to it. Four kinds of
  coupling with one to three hops gave 29.9 to 30.1
  (`pems07/couplings.py`, `pems07/results/pems07_couplings.json`).
- Training an encoder and decoder around the same operator made it worse here, and
  the coupled and per-node operators are not distinguishable.
- The neural Koopman models beat holding the last value by a wide margin, but beat the
  weekly average only slightly.
- Two of the three STGCN seeds had their best epoch at 36 and 38 of 40, so longer
  training may lower its error.
- DCRNN, Graph WaveNet, and AGCRN are registered (`--models`) but were not run.

### Seasonal profiles

```bash
for days in 3 7 14 28; do python benchmarks/pems07/seasonal_profile.py --days $days; done
python benchmarks/pems07/seasonal_profile.py --collect
```

Shared least squares with twelve lags on every fourth sensor (221), trained on the last 3 to
28 days before each of two test periods of 14 days. Mean absolute error over the next twelve
steps, vehicles per 5 minutes (about a minute per history):

| History | Raw readings | Daily, own average | Daily | Weekly, own average | Weekly |
|---|---|---|---|---|---|
| 3 days | 33.5 | 29.1 | 27.9 | – | – |
| 7 days | 33.2 | 25.3 | 25.1 | 26.8 | 23.4 |
| 14 days | 33.1 | 24.7 | 24.6 | 23.4 | 22.3 |
| 28 days | 33.0 | 24.4 | 24.4 | 21.2 | 21.0 |

"Own average" does not borrow from other sensors (`borrow=0`). After one week, a weekly average
of one sensor repeats the training data and leaves nothing to fit, so that entry takes the
coefficients of the daily deviations. Holding the last value gives
35.2. The record is `pems07/results/pems07_seasonal_profile.json`.

`intervals.py` checks 90% intervals of the next hour on three groups of 50 sensors, after
training on four weeks. For the total of a group, they contain 55 to 69% of the values if
sensors are taken for independent, 84 to 93% with the common errors that the fit has found,
and 88 to 93% after calibration on one more week. If the weekly profile comes from the same
weeks as the fit, the second number drops to 76 to 85%. With `--full-fit` the script also
fits the whole record, 24.7 million rows, and reports time and memory.

```bash
python benchmarks/pems07/intervals.py --full-fit    # results/intervals.json, about 5 min
```
