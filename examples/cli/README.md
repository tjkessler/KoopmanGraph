# Command-line example

`synthetic_train.json` trains a small model on a simulated network of eight nodes. It takes
a few seconds, mostly for loading PyTorch. Run these commands from the repository root:

```bash
koopman-graph train --config examples/cli/synthetic_train.json --out runs
koopman-graph predict --checkpoint runs/model.kgckpt \
  --data examples/cli/synthetic_train.json --steps 5 --out runs/forecast.pt
```

The first command writes `runs/model.kgckpt`. The second forecasts five steps from the first
snapshot and writes `runs/forecast.pt`. Read it in Python with
`torch.load("runs/forecast.pt", weights_only=False)["forecasts"]`, a list with one graph per
step.

To use your own data, save a snapshot sequence with `torch.save` and point the config at it.
The [command-line guide](https://koopmangraph.readthedocs.io/en/latest/cli.html) shows how and
lists every setting. YAML configs need `pip install "koopman-graph[cli]"`.
