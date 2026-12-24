# Why do larger crowds mislead, and what helps?

Experiments for the paper in [`papers/anonymous_crowds`](../../papers/anonymous_crowds). All crowds are simulated.

**In short:** counters report how many people are where, not who is who. If a crowd is close to its steady state and
the model is slightly wrong about where people gather, a fit to two counts gets *worse* with more people, and its
reported error shrinks. The crowd size at which this starts can be calculated. A third count makes it possible to
find the pace and the steady density together.

| Script | Question | Record |
|---|---|---|
| `trap.py` | Does `DensityModel.fit` get worse with more people, as predicted? | `results_trap.json`, `results_trap_law.json` |
| `laws.py` | Do the two laws predict what fits return? | `results_laws.json`, `results_sizes.json` |
| `remedy.py growth` | Which estimators improve with the size of the crowd? | `results_growth.json` |
| `remedy.py sweep`, `remedy.py sweep_small` | Does the joint fit hold over lags, imbalances, and densities, for 3 million and 100,000 people? | `results_sweep.json`, `results_sweep_small.json` |
| `remedy.py attraction` | Is it enough to free the steady density in the usual likelihood? | `results_attraction.json` |
| `zones.py` | Does it matter where the crowd is out of balance? | `results_zones.json`, `results_zones_law.json` |
| `limits.py` | Where does the joint fit struggle? Balance, imbalance in a large part of the hall, imperfect counters, turnover, wrong rule, resolution, and a single Gaussian likelihood for comparison | `results_limits.json` |
| `errors.py` | Can the joint fit report an honest error? | `results_errors.json` |
| `states.py counts` | How many counts are needed if people have hidden states? | `results_states.json` |
| `states.py tracks` | Can tracks predict what an anonymous fit returns? | `results_tracks.json` |
| `illustrate.py` | Data for the figures that explain (maps, hidden paths, both terms of the likelihood, the corridor, the errors of three counts); needs `results_growth.json` | `illustration.npz` |

`common.py` holds the hall, the crowds, both laws, and all estimators. Most scripts take one to ten
minutes, `remedy.py attraction` about 15 minutes, and `limits.py` about 20 minutes (`limits.py turnover` repeats only the
experiments of that name). They use half of the cores; set `WORKERS` to change that.

```bash
python benchmarks/anonymous_crowds/laws.py
python papers/anonymous_crowds/make_figures.py   # figures, tables, and quoted results
```
