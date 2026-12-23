# Why does a model fitted on small networks fail on large ones?

Experiments for the paper in [`papers/size_transfer`](../../papers/size_transfer).
All dynamics are simulated.

**In short:** a model that learns the next *step* has a hidden limit on the largest hub of
a network. Beyond it, forecasts explode. The limit can be computed from the fitted
matrices before forecasting. Models with a *bounded* factor, such as rates of change with
built-in dissipation, have no such limit, although they can still be wrong at the hubs.

| Script | Question | Record | CPU time |
|---|---|---|---|
| `run.py` | Can failure on larger graphs be predicted, and which models avoid it? | `results.json` | 9 min |
| `critical.py` | Is there a critical hub, and how does it depend on the sampling interval? | `results_critical.json` | 10 min |
| `variants.py` | Do normalized coupling, hubs in the training data, or a clamped factor solve it? | `results_variants.json` | 2 min |
| `topology.py` | Does it hold on the structure of real networks? | `results_topology.json` | 22 min |
| `baselines.py` | Do simpler models suffice on real networks, and what changes with more seeds or over 100 steps? | `results_baselines.json` | 56 min |
| `reference.py` | How accurate are the reference simulations, and why is the coupling of the swing equation underestimated in some fits? | `results_reference.json` | 5 min |
| `illustrate.py` | What do single forecasts look like? (data for the figures) | `illustration.npz` | 2 min |
| `noise.py` | Does it hold with 5 and 10% noise? | `results_noise.json` | 2 min |
| `horizon.py` | What changes over 100 steps, and where do rate models grow? | `results_horizon.json` | 3 min |
| `sensitivity.py` | How much noise and how long an interval does the local fit tolerate? | `results_sensitivity.json` | 30 min |
| `origin.py` | Why do plain rate models of the swing equation become unstable? | `results_origin.json` | 2 min |
| `neural.py` | Do neural simulators behave the same way? | `results_neural.json` | 40 min |
| `neural.py --mode sweep` | Do stronger noise or longer unrolling help them? | `results_sweep.json` | 45 min |
| `neural.py --mode update` | Does it hold if a second network acts on the summed messages? | `results_update.json` | 2 min |
| `neural.py --mode fine` | Where exactly does the error set in? | `results_fine.json` | 40 min |

CPU time is summed over processes. All scripts use half of the cores; set `WORKERS` to
change that. `common.py` holds the graphs, systems, and linear models. In the records,
`null` marks an error too large for a floating-point number, a solver that did not
converge, or a value that was not computed (such as clamped factors at 4096 nodes). Repeated runs agree to about
ten digits, because an eigenvalue solver starts from a random vector. In the code, the
two dissipative forms are called `energy` and `loss`; the paper calls the second one the
flow form. In `topology.py`, `local_...` marks fits at nodes with complete neighborhoods.

The records were made with Python 3.12.7, PyTorch 2.13.0, NumPy 2.4.6, and SciPy 1.18.0 on an Apple
computer. The neural results may differ slightly with other versions.

`networks/imports.npz` contains the module import graphs of four open-source Python
packages, extracted by `networks/extract.py`. Nodes are numbered, and names are not kept.

`illustrate.py` runs after `topology.py`: it repeats some of its fits to keep whole forecasts,
and reports any that differ from the record.

```bash
python benchmarks/size_transfer/run.py
python papers/size_transfer/make_figures.py   # figures, tables, and quoted results
```

## Main numbers

- Step models on synthetic graphs: 3933 of 3940 failures were predicted, with 98 false
  alarms among 5360 forecasts that did not fail. A trial forecast on the new graph is
  nearly as reliable, but the critical eigenvalue is known before a graph is chosen.
- Real structure: models were trained on eight overlapping 64-node pieces of a network and
  applied to the whole. If the pieces are recorded inside the network, unobserved
  neighbors bias the usual fit, and the check does not notice. Fitted only at nodes whose
  neighbors were all recorded, the dissipative rate model failed in none of 100 cases for
  five systems (median error 0.006, where 1 means predicting the mean) and in one of 100
  further cases for the swing equation. A plain rate model failed in 45 of these 200 cases,
  and an explicit step in all. Only the fit works with a partial recording: the forecasts
  start from a snapshot of all nodes.
- The recordings should cover the states of interest. Fitted to large random states, the
  models of the swing equation are poor if only the largest hub is disturbed (error above 1
  in 70 of 120 cases). Fitted to ten times smaller states, 15 cases remain.
- If the structure of the swing equation and the signs of its parameters are known, a model
  with three numbers does equally well. Sparse regression is similarly accurate, but some
  of its forecasts explode.
- At the largest hub itself, small errors of the fitted coupling are multiplied by the
  degree. For the circuit, the error there exceeds 1 in 9 of 20 cases, but in only 1 if
  the entries that are known to be zero are fixed. If you know which channels are coupled,
  say so in the fit.
- At the largest hub, forecasts for the swing equation are stable but often
  inaccurate (median error 0.6), and so is the exact linearization. The other errors
  quoted here are totals over all nodes. For the swing equation, about half of the total
  comes from the 1-5% of nodes with more than 50 links; for the other systems, little does.
- A plain rate model is not always safe: it fails on the swing equation in some cases, and
  with two hops it can explode as well.
- Additive neural simulators with a residual step degrade beyond the predicted degree if
  the coupling depends on the state of the receiving node, as in diffusion.
- Not solved: if hubs reach states never seen in training, step and rate models both lose
  accuracy, and the check does not notice.
