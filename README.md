<div align="center">

<a href="https://koopmangraph.readthedocs.io/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tjkessler/KoopmanGraph/main/docs/source/_static/logo-dark.png">
    <img src="https://raw.githubusercontent.com/tjkessler/KoopmanGraph/main/docs/source/_static/logo-light.png" alt="KoopmanGraph" width="420">
  </picture>
</a>

**Interpretable linear models of dynamics on networks**

[![PyPI version](https://img.shields.io/pypi/v/koopman-graph)](https://pypi.org/project/koopman-graph/)
[![Tests](https://github.com/tjkessler/KoopmanGraph/actions/workflows/ci.yml/badge.svg)](https://github.com/tjkessler/KoopmanGraph/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/koopmangraph/badge/?version=latest)](https://koopmangraph.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/tjkessler/KoopmanGraph/graph/badge.svg)](https://codecov.io/gh/tjkessler/KoopmanGraph)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25686969.svg)](https://doi.org/10.5281/zenodo.25686969)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

[Documentation](https://koopmangraph.readthedocs.io/) ·
[Concepts](https://koopmangraph.readthedocs.io/en/latest/concepts.html) ·
[Tutorials](https://koopmangraph.readthedocs.io/en/latest/tutorials.html) ·
[API](https://koopmangraph.readthedocs.io/en/latest/api.html) ·
[Benchmarks](https://koopmangraph.readthedocs.io/en/latest/benchmarks.html)

</div>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/tjkessler/KoopmanGraph/main/docs/source/_static/figures/hero.png">
    <img src="https://raw.githubusercontent.com/tjkessler/KoopmanGraph/main/docs/source/_static/figures/hero.gif" alt="A frequency disturbance spreads through a simulated 300-node power grid. In the forecast beside it, the main wave follows the same path." width="880">
  </picture>
</p>

<p align="center"><em>A disturbance crosses a simulated 300-node power grid with identical machines and lines. The forecast comes from an operator fitted by least squares to eight noisy 30-node grids. It has never seen this network and starts from one noisy snapshot. The frequencies shown have a relative squared error of 3.7% over 75 steps. <a href="https://github.com/tjkessler/KoopmanGraph/blob/main/examples/57_grid_waves_unseen_network.ipynb">Notebook with a similar experiment</a> · <a href="https://github.com/tjkessler/KoopmanGraph/tree/main/docs/figures">figure code</a>.</em></p>

KoopmanGraph fits linear models to dynamics on networks, such as power grids, epidemics, coupled oscillators, and reaction networks. You give it measurements at the nodes over time, and the graph. You get one small operator that forecasts, shows the network's modes with their frequencies and growth rates, and applies to a graph it has never seen.

You can fit that operator by least squares in a second, or let a graph neural network learn the coordinates in which the dynamics become linear. The neural version can also be constrained to be stable. Both use the same data format and evaluation, so you can check whether the training pays off.

In Koopman terms, this is extended dynamic mode decomposition (EDMD) on graphs: all nodes share one set of small matrices, so the size of the operator does not depend on the size of the network.

<p align="center">
  <img src="https://raw.githubusercontent.com/tjkessler/KoopmanGraph/main/docs/source/_static/figures/concept.png" alt="Node measurements and a graph go in. One linear step, built from a self matrix and a neighbor matrix shared by all nodes, gives forecasts, modes, transfer to other graphs, and with a neural lift a stability bound." width="880">
</p>

## Install

```bash
pip install git+https://github.com/tjkessler/KoopmanGraph.git
```

This page describes the next release. Version 0.21.0 on PyPI (`pip install koopman-graph`) does not warn if a model explodes on its own training graph, for example at a hub without a sensor, and has no tools for networks with sensors at some nodes only. It has [its own documentation](https://koopmangraph.readthedocs.io/en/stable/).

**Upgrading?** Earlier versions could give wrong results without a warning in some cases, for example for a node that never changes. The [changelog](https://github.com/tjkessler/KoopmanGraph/blob/main/CHANGELOG.md) lists what to fit again if you used 0.18, and what else to retrain or recompute if you used 0.16 or earlier.

Python 3.10 to 3.14. PyTorch and PyTorch Geometric are installed with it; for a specific CUDA build, [install PyTorch first](https://koopmangraph.readthedocs.io/en/latest/installation.html).

## Quickstart

Learn from four outbreaks on small contact networks, then forecast an outbreak on a larger network the model has not seen:

```python
from koopman_graph import GraphDMDBaseline, MultiTrajectory
from koopman_graph.datasets import EpidemicNetworkBenchmark
from koopman_graph.metrics import evaluate_forecast


def outbreak(num_nodes, patient_zero, seed):
    return EpidemicNetworkBenchmark.generate(
        topology="small_world",
        num_nodes=num_nodes,
        num_timesteps=40,
        patient_zero=patient_zero,
        seed=seed,
    )


train = MultiTrajectory(
    [outbreak(40, share, seed) for seed, share in enumerate((0.05, 0.1, 0.2, 0.3))]
)
test = outbreak(200, 0.15, seed=9)

model = GraphDMDBaseline(dictionary="quadratic", adjacency="random_walk", delays=2)
model.fit(train)

result = evaluate_forecast(model, test, horizons=(1, 5, 10), history_len=2)
for h in result.horizons:
    print(f"{h.horizon:2d} steps: RMSE {h.rmse:.4f}, last value held {h.hold_last_rmse:.4f}")
```

```text
 1 steps: RMSE 0.0001, last value held 0.0163
 5 steps: RMSE 0.0029, last value held 0.0931
10 steps: RMSE 0.0332, last value held 0.2079
```

When you do not know which observables to use, graph neural networks can learn them around the same kind of operator:

```python
import torch
from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel

torch.manual_seed(0)
neural = GraphKoopmanModel(
    encoder=GNNEncoder(3, 32, 16, num_layers=1),
    decoder=GNNDecoder(16, 32, 3, num_layers=1),
    latent_dim=16,
    time_step=1.0,
    koopman="graph",
    koopman_adjacency="random_walk",
    koopman_parameterization="stable",  # cannot diverge on an undirected graph
)
neural.fit(train, epochs=200, lr=3e-3)

result = evaluate_forecast(neural, test, horizons=(1, 5, 10), history_len=2)
for h in result.horizons:
    print(f"{h.horizon:2d} steps: RMSE {h.rmse:.4f}, last value held {h.hold_last_rmse:.4f}")
```

```text
 1 steps: RMSE 0.0269, last value held 0.0163
 5 steps: RMSE 0.0568, last value held 0.0931
10 steps: RMSE 0.1448, last value held 0.2079
```

`history_len=2` starts every forecast where both models have the two snapshots that `delays=2` needs. On this epidemic the least-squares model is far more accurate, because quadratic terms are what infection needs. The neural model does not even beat holding the last value at one step. Compare both on held-out data, as the [quickstart guide](https://koopmangraph.readthedocs.io/en/latest/quickstart.html) shows, and keep the simpler one unless the other wins.

Your own data goes in as arrays, `GraphSnapshotSequence.from_arrays(x, edge_index)` with `x` of shape `(time, nodes, channels)`, or as a pandas table and a NetworkX graph matched by node names, `GraphSnapshotSequence.from_frame(table, graph)`. The guide also covers scaling, splits, missing readings, and reading the spectrum.

## What the operator tells you

<p align="center">
  <img src="https://raw.githubusercontent.com/tjkessler/KoopmanGraph/main/docs/source/_static/figures/physics.png" alt="Top: learned oscillation frequencies and growth rates lie close to the exact curves for an unseen 300-node grid. Bottom: the shapes of three slow modes with learned and exact periods." width="820">
</p>

<p align="center"><em>Every third mode of the 300-node grid. Periods and decay times are learned; the shapes follow from the graph. The parameters are illustrative: in a real grid these modes are faster and less damped.</em></p>

For the grid above, the eigenvalues of the fitted operator are the grid's electromechanical modes. Their frequencies follow the exact dispersion relation of the linearized system on a network ten times larger than any in the training set. The learned frequencies are 2.5% low because the training transients are large enough to feel the softening of `sin`. Decay is about 12% too fast because measurement noise biases least squares; delay coordinates (`delays=4`) reduce that to 1%. With `correct_noise=True` it is 2%, within the 3% of its [confidence intervals](https://koopmangraph.readthedocs.io/en/latest/spectral_diagnostics.html).

How neighbors act matters. Here the coupling is the graph Laplacian (`adjacency="laplacian"`), as in circuits and diffusion. Averaging over neighbors instead raises the error of this forecast from 3.7% to more than 50%. The [notebook](https://github.com/tjkessler/KoopmanGraph/blob/main/examples/57_grid_waves_unseen_network.ipynb) lets a held-out grid decide.

Eigenvalues can also mislead, so the library helps you check them. [Residual diagnostics](https://koopmangraph.readthedocs.io/en/latest/spectral_diagnostics.html) test each mode on data the fit has not seen, and `spectrum()` warns when the training objective did not determine the eigenvalues.

## Is it for you?

**Good fit** if you have recordings from a network whose nodes follow the same rule, and want a model you can inspect: which modes exist, how fast they grow or decay, whether the fitted model is stable, and what happens on another graph. Control, state estimation, intervals for nodes and whole networks, irregular sampling, and changing or typed graphs are supported too; see [what you can do](https://koopmangraph.readthedocs.io/en/latest/capabilities.html).

**Look elsewhere** if

- there is no graph: use [PyDMD](https://pydmd.github.io/PyDMD/), [kooplearn](https://kooplearn.readthedocs.io/), or [deeptime](https://deeptime-ml.github.io/);
- you only want to forecast the one network you recorded: try plain DMD as well, here (`DMDBaseline`) or in PyDMD. On Kuramoto oscillators its error was a third of that of the shared operator fitted to the same recording ([benchmarks](https://koopmangraph.readthedocs.io/en/latest/benchmarks.html));
- you need the lowest error on a traffic leaderboard: use [BasicTS](https://github.com/GestaltCogTeam/BasicTS) or [LibCity](https://github.com/LibCity/Bigscity-LibCity).

## How well does it work?

<p align="center">
  <img src="https://raw.githubusercontent.com/tjkessler/KoopmanGraph/main/docs/source/_static/figures/transfer.png" alt="On unseen oscillator networks, the stable neural operator and quadratic least squares have the lowest forecast error. The unconstrained neural operator diverges." width="640">
</p>

<p align="center"><em>Trained on eight networks of 15 oscillators. Every model is given the natural frequency of each oscillator. Lines are medians over five unseen networks and three seeds, bands the range over seeds. Above 1, a forecast is worse than predicting zero.</em></p>

- **Unseen networks.** On nonlinear Kuramoto oscillators, trained on 15 nodes and tested on 60, the stable neural operator and least squares with quadratic features do equally well. Without the stability constraint, long forecasts blow up. On measured data the picture is mixed. A rule fitted to 28 recordings of platoons of 3 to 7 cars forecast 20 recordings of 9 to 11 cars better than simple rivals and about as well as a rule fitted to those. But for five cars in another order it missed the mark set beforehand on all three orders, mainly because of one drive with unusually long gaps. On coupled electronic circuits, knowing the wiring lowered the error by a few percent on three networks and raised it on the fourth ([tests, criteria, and failures](https://github.com/tjkessler/KoopmanGraph/tree/main/benchmarks/measured_networks)).
- **Real traffic.** On 50 PEMS07 sensors, least squares with twelve lags is hard to beat over the next hour: 29.6 to 29.9 vehicles per five minutes, with or without the graph. Our compact STGCN reaches 31.0, the neural Koopman model 33.4, the weekly average 34.9, and holding the last value 51.4. Neighboring sensors add nothing here that a sensor's own history does not already hold.
- **What we suggest.** Start with `select_graph_dmd`. It chooses the coupling, delays, and terms of the least-squares model on recordings that it holds out, with and without the graph, and avoids settings that explode on the graph you want to forecast. In our benchmarks a well-chosen dictionary matched or beat the neural models. Train one when you cannot guess the terms, or when you need what least squares does not offer: a stability guarantee.

Settings, seeds, and records are in the [benchmark guide](https://koopmangraph.readthedocs.io/en/latest/benchmarks.html).

## Learn more

| | |
|---|---|
| [Concepts](https://koopmangraph.readthedocs.io/en/latest/concepts.html) | Koopman operators on graphs in ten minutes, with pictures |
| [Tutorials](https://koopmangraph.readthedocs.io/en/latest/tutorials.html) | 58 notebooks: grids, crowds, epidemics, traffic, reaction networks, control, uncertainty |
| [What you can do](https://koopmangraph.readthedocs.io/en/latest/capabilities.html) | Operators, encoders, and tools by task |
| [Scope and limitations](https://koopmangraph.readthedocs.io/en/latest/limitations.html) | Facts to know before you rely on a result |
| [Changelog](https://github.com/tjkessler/KoopmanGraph/blob/main/CHANGELOG.md) | Changes and migration notes |

## Related software

[PyDMD](https://pydmd.github.io/PyDMD/), [PyKoopman](https://pykoopman.readthedocs.io/), [kooplearn](https://kooplearn.readthedocs.io/), and [DLKoopman](https://github.com/GaloisInc/dlkoopman) learn one operator for the whole state vector, which therefore belongs to one network. Sharing small matrices between nodes or objects goes back to [compositional Koopman operators](https://openreview.net/forum?id=H1ldzA4tPr) (Li et al., 2020). The R package [GNAR](https://www.jstatsoft.org/article/view/v096i05) fits network autoregressions, which are close relatives of our least-squares operator with delays. [PyTorch Geometric Temporal](https://pytorch-geometric-temporal.readthedocs.io/) and [Torch Spatiotemporal](https://torch-spatiotemporal.readthedocs.io/) offer many neural forecasters for graphs, but no linear operator or spectrum. [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) provides the graph neural networks used here.

## Contributing and support

Questions, bug reports, and contributions are welcome. See [CONTRIBUTING.md](https://github.com/tjkessler/KoopmanGraph/blob/main/CONTRIBUTING.md), the [FAQ](https://koopmangraph.readthedocs.io/en/latest/faq.html), and the [code of conduct](https://github.com/tjkessler/KoopmanGraph/blob/main/CODE_OF_CONDUCT.md). Report security problems privately, as described in [SECURITY.md](https://github.com/tjkessler/KoopmanGraph/blob/main/SECURITY.md).

## Citation

If KoopmanGraph helps your research, please cite it:

```bibtex
@software{koopmangraph2026,
  author       = {Travis Kessler},
  title        = {KoopmanGraph: Interpretable linear models of dynamics on networks},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25686969},
  url          = {https://github.com/tjkessler/KoopmanGraph},
  version      = {0.21.0},
}
```

## License

[Apache License 2.0](https://github.com/tjkessler/KoopmanGraph/blob/main/LICENSE). The files in `data/` keep the [licenses of their providers](https://koopmangraph.readthedocs.io/en/latest/data.html).
