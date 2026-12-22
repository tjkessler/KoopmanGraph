"""Print the headline findings of the December 2026 KoopmanGraph audit.

Run from the repository root (about one minute on a laptop CPU)::

    python docs/audit/repro_findings.py

Each check prints the library's value next to the known answer. At the audited
commit ``7a49e59`` it prints the defects; on later versions it shows what the
fixes changed. ``tests/known_answers/`` holds the same checks as assertions.
Finding numbers match ``docs/audit/2026-12-koopman-audit.md``.
"""

from __future__ import annotations

import copy
import math
import warnings

import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.adaptation import KoopmanObserver, RecursiveKoopmanAdapter
from koopman_graph.analysis import resdmd, spectral_residuals
from koopman_graph.analysis.dispersion import graph_dispersion
from koopman_graph.analysis.lmi import discrete_lyapunov_lmi
from koopman_graph.data import GraphSnapshotSequence
from koopman_graph.datasets import SyntheticDynamicGraphBenchmark
from koopman_graph.identification.invariance import subspace_invariance_report
from koopman_graph.losses import EigenvalueRegularizationLoss
from koopman_graph.nn import SAGEDecoder, SAGEEncoder
from koopman_graph.operators import GraphKoopmanOperator, KoopmanOperator
from koopman_graph.training import LossWeights
from koopman_graph.uq import ConformalKoopmanUQ

warnings.filterwarnings("ignore")


def ring(num_nodes: int) -> Tensor:
    """Return an undirected ring."""
    pairs = [[i, (i + 1) % num_nodes] for i in range(num_nodes)]
    return to_undirected(torch.tensor(pairs).T)


def drop_root_terms(*modules: nn.Module) -> None:
    """Zero the root weights that later versions add to GCN layers."""
    for module in modules:
        for layer in getattr(module, "root_lins", ()):
            nn.init.zeros_(layer.weight)


def f1_objective() -> None:
    """README quickstart: rollout error and spectrum under the default loss."""
    seq = SyntheticDynamicGraphBenchmark.generate(
        num_nodes=20, num_timesteps=30, in_channels=3, seed=42, noise_std=0.01
    )
    truth = torch.stack([seq[t].x for t in range(1, 30)])
    hold = ((seq[0].x[None] - truth) ** 2).mean()
    print(f"F1  hold-last 29-step MSE {hold:.3f}")
    model = None
    for label, weights in (
        ("default loss", None),
        ("+forward +rollout", LossWeights(1.0, 1.0, 0.0, 1.0)),
    ):
        torch.manual_seed(0)
        fitted = GraphKoopmanModel(
            encoder=GNNEncoder(3, 64, 64),
            decoder=GNNDecoder(64, 64, 3),
            latent_dim=64,
            time_step=0.1,
        )
        history = fitted.fit(seq, epochs=20, lr=1e-3, loss_weights=weights)
        pred = torch.stack([g.x for g in fitted.predict(seq[0], steps=29)])
        print(
            f"    {label:18s} one-step {history.reconstruction_loss[-1]:.4f}"
            f"  29-step MSE {((pred - truth) ** 2).mean():.4g}"
        )
        model = model or fitted
    # Latent rescaling: identical one-step predictions, different spectrum.
    scaled = copy.deepcopy(model)
    with torch.no_grad():
        if hasattr(scaled.encoder, "root_lins"):
            scaled.encoder.root_lins[-1].weight.mul_(0.5)
        scaled.encoder.convs[-1].lin.weight.mul_(0.5)
        scaled.encoder.convs[-1].bias.mul_(0.5)
        scaled.koopman.K.mul_(2.0)
        gap = max(float((model(seq[t]) - scaled(seq[t])).abs().max()) for t in range(9))
    print(
        f"    rescaled latents: max one-step prediction change {gap:.1e}, "
        f"rho(K) {model.spectrum().magnitudes.max():.3f} -> "
        f"{scaled.spectrum().magnitudes.max():.3f}"
    )


def f2_gcn_bottleneck() -> None:
    """Default GCN pair cannot carry a node signal through the latent space."""
    num_nodes, batch = 20, 16
    edges = ring(num_nodes)
    shift = torch.arange(batch).repeat_interleave(edges.shape[1]) * num_nodes
    batched = edges.repeat(1, batch) + shift
    for label, enc_cls, dec_cls in (
        ("GCN (default)", GNNEncoder, GNNDecoder),
        ("GraphSAGE", SAGEEncoder, SAGEDecoder),
    ):
        torch.manual_seed(0)
        enc, dec = enc_cls(3, 64, 64), dec_cls(64, 64, 3)
        opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=3e-3)
        for _ in range(800):
            x = torch.randn(batch * num_nodes, 3)
            loss = ((dec(enc(x, batched), batched) - x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        x = torch.randn(batch * num_nodes, 3)
        with torch.no_grad():
            r2 = 1 - ((dec(enc(x, batched), batched) - x) ** 2).mean() / x.var()
        print(f"F2  {label:14s} autoencoding R2 on random node signals {r2:.3f}")


def f3_stable_modes() -> None:
    """Certified-stable modes cannot represent a damped rotation."""
    rho, theta = 0.98, 0.5
    block = rho * torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    z = torch.randn(1024, 4)
    y = z @ torch.block_diag(block, block).T
    for mode in ("dense", "schur", "lyapunov", "dissipative"):
        torch.manual_seed(0)
        op = KoopmanOperator(4, parameterization=mode)
        opt = torch.optim.Adam(op.parameters(), lr=1e-2)
        for _ in range(2500):
            loss = ((op(z) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = (op(z) - y).norm() / y.norm()
        print(f"F3  {mode:12s} relative one-step error on a damped rotation {err:.3f}")


def f4_silent_eigreg() -> None:
    """The eigenvalue penalty returns zero above N*d = 4096, without a warning."""
    for num_nodes in (20, 207):
        op = GraphKoopmanOperator(64)
        with torch.no_grad():
            for param in op.parameters():
                param.mul_(1.5)
        edges = ring(num_nodes)
        loss = EigenvalueRegularizationLoss()(op, edge_index=edges, num_nodes=num_nodes)
        radius = op.spectrum(edges, num_nodes).magnitudes.max()
        print(f"F4  N={num_nodes:3d} d=64 rho(K_eff)={radius:.2f} penalty={loss:.4f}")


def f5_diagnostics() -> None:
    """Trust diagnostics that pass noise or are identically zero."""
    torch.manual_seed(0)
    for steps in (31, 400):
        z = torch.randn(steps, 80, dtype=torch.float64)
        res = resdmd(z[:-1], z[1:]).residuals
        print(f"F5a ResDMD on white noise, T={steps}: {(res < 1e-2).sum()}/80 trusted")
    x = torch.rand(400, 2, dtype=torch.float64) * 2 - 1
    y = torch.stack([0.9 * x[:, 0], 0.5 * x[:, 1] + 0.4 * x[:, 0] ** 2], 1)
    k = torch.linalg.lstsq(x, y).solution.T
    eta = subspace_invariance_report(x, k).leakage
    err = (x @ k.T - y).norm() / y.norm()
    print(f"F5b invariance leakage {eta:.1e} on a dictionary with {err:.0%} residual")

    class Passthrough(nn.Module):
        in_channels = latent_dim = hidden_channels = 2
        num_layers = 1

        def forward(self, x, edge_index=None, edge_weight=None):
            return x.x if isinstance(x, Data) else x

    edges = ring(6)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(2, 4, 2, num_layers=1),
        decoder=GNNDecoder(2, 4, 2, num_layers=1),
        latent_dim=2,
        time_step=0.1,
        dynamics_mode="continuous",
        koopman="graph",
    ).double()
    model.encoder = Passthrough()
    z = torch.randn(6, 2, dtype=torch.float64)
    states = [z]
    with torch.no_grad():
        for _ in range(12):
            z = model.koopman.advance(z, delta_t=0.1, edge_index=edges)
            states.append(z)
    seq = GraphSnapshotSequence([Data(x=s, edge_index=edges) for s in states])
    res = spectral_residuals(model, seq).residuals.max()
    print(f"F5c continuous-graph residual on the model's own trajectory {res:.2f} (0)")
    op = GraphKoopmanOperator(1).double()
    op.set_dense_matrices(
        torch.tensor([[0.2]], dtype=torch.float64),
        torch.tensor([[0.7]], dtype=torch.float64),
    )
    path = to_undirected(torch.tensor([[i, i + 1] for i in range(5)]).T)
    relation = graph_dispersion(op, path, 6)
    print(
        f"F5d dispersion top wavenumber {relation.wavenumbers[-1]:.2f} (1.00), "
        f"growth {relation.growth_rates[-1]:.2f} (-0.11)"
    )
    k = torch.tensor([[0.9, 2.0], [0.0, 0.5]], dtype=torch.float64)
    p = discrete_lyapunov_lmi(k).lyapunov_matrix
    top = torch.linalg.eigvalsh(k.T @ p @ k - p).max()
    print(f"F5e Lyapunov max eig(K'PK - P) {top:.1f} (must be < 0)")


def f6_control_uq() -> None:
    """Observer, conformal, and RLS defects on an exact affine scalar model."""
    edges = torch.zeros(2, 0, dtype=torch.long)
    model = GraphKoopmanModel(
        encoder=GNNEncoder(1, 4, 1, num_layers=1),
        decoder=GNNDecoder(1, 4, 1, num_layers=1),
        latent_dim=1,
        time_step=1.0,
    )
    drop_root_terms(model.encoder, model.decoder)
    with torch.no_grad():  # x = z + 2, z' = 0.9 z
        model.encoder.convs[0].lin.weight.fill_(1.0)
        model.encoder.convs[0].bias.fill_(-2.0)
        model.decoder.convs[0].lin.weight.fill_(1.0)
        model.decoder.convs[0].bias.fill_(2.0)
        model.koopman.K.fill_(0.9)
    try:
        import numpy as np

        from koopman_graph.mpc import KoopmanMPC

        plant = GraphKoopmanModel(
            encoder=copy.deepcopy(model.encoder),
            decoder=copy.deepcopy(model.decoder),
            latent_dim=1,
            time_step=1.0,
            control_dim=1,
        )
        with torch.no_grad():
            plant.koopman.K.fill_(0.9)
            plant.koopman.B.fill_(0.5)
        mpc = KoopmanMPC(plant, 10, np.eye(1) * 100, np.eye(1) * 1e-3)
        x = torch.zeros(1, 1)
        for _ in range(30):
            action = mpc.solve(Data(x=x, edge_index=edges), torch.tensor([1.0]))
            u = torch.as_tensor(action).float().reshape(-1)[:1]
            x = (x - 2.0) * 0.9 + 0.5 * u + 2.0
        print(f"F6a MPC with an exact model tracks reference 1.0 to {float(x):.2f}")
    except ImportError:
        print("F6a skipped (needs the [mpc] extra)")
    torch.manual_seed(0)
    z, latents, observed = torch.tensor(1.5), [], []
    for _ in range(200):
        latents.append(z.clone())
        observed.append((z + 2.0 + 0.05 * torch.randn(())).reshape(1, 1))
        z = 0.9 * z + 0.1 * torch.randn(())
    seq = GraphSnapshotSequence([Data(x=v, edge_index=edges) for v in observed])
    for mode in ("latent_encode", "decoder_jacobian"):
        observer = KoopmanObserver(
            model,
            process_noise=0.01,
            observation_noise=0.0025,
            observation_model=mode,
        )
        result = observer.filter(seq)
        means = next(
            value.reshape(-1)
            for value in vars(result).values()
            if isinstance(value, Tensor) and value.numel() == len(latents)
        )
        rmse = ((means - torch.stack(latents)) ** 2).mean().sqrt()
        print(f"F6b observer {mode:16s} latent RMSE {rmse:.3f}")
    calibration = []
    for _ in range(200):
        x0 = torch.randn(1, 1) + 2.0
        x1 = 0.9 * (x0 - 2.0) + 2.0 + torch.randn(1, 1)
        pair = [Data(x=x0, edge_index=edges), Data(x=x1, edge_index=edges)]
        calibration.append(GraphSnapshotSequence(pair))
    for method in ("split", "adaptive"):
        uq = ConformalKoopmanUQ(model, method=method)
        uq.calibrate(calibration, steps=1, alpha=0.1)
        width = float(uq.quantiles.reshape(-1)[0])
        coverage = math.erf(width / math.sqrt(2))
        print(f"F6c conformal {method:8s} true coverage {coverage:.2f} (target 0.90)")
    adapter = RecursiveKoopmanAdapter.from_operator(
        KoopmanOperator(4), mode="discrete", forgetting_factor=0.99
    )
    state = torch.randn(1, 4).repeat(100, 1)
    for step in range(200):
        adapter.update(state, state)
        if not torch.isfinite(adapter.discrete_matrix).all():
            print(f"F6d RLS, 100 synchronised nodes: K non-finite at step {step + 1}")
            break


if __name__ == "__main__":
    f1_objective()
    f2_gcn_bottleneck()
    f3_stable_modes()
    f4_silent_eigreg()
    f5_diagnostics()
    f6_control_uq()
