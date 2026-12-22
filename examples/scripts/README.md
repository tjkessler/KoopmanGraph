# Scripts

Two complete scripts for work that does not fit in a notebook. Run them from the repository
root.

## Train on several GPUs or processes

[`ddp_fit_torchrun.py`](ddp_fit_torchrun.py) trains one model with several processes using
PyTorch's `torchrun`. It needs no extra package:

```bash
python examples/scripts/ddp_fit_torchrun.py                   # one process
torchrun --standalone --nproc_per_node=2 examples/scripts/ddp_fit_torchrun.py
```

If the second command hangs at the start, which happens on some Macs, name the address
yourself:

```bash
torchrun --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29500 \
  examples/scripts/ddp_fit_torchrun.py
```

The script runs on the CPU. On a machine with several GPUs, remove `device="cpu"` from the
call to `fit`. Each process takes its share of the training windows, so `window_length` lets
you use several processes even with a single recording.

## Search for a learning rate

[`ray_tune_koopman_example.py`](ray_tune_koopman_example.py) trains one model per learning
rate with Ray Tune and picks the one with the lowest validation loss:

```bash
pip install "koopman-graph[ray]"
python examples/scripts/ray_tune_koopman_example.py --epochs 20 --num-samples 8
```

Copy it and change `_sequence`, `_build_model`, and the search space for your problem. Add
`--help` to either script for its options.
