"""Tests for GlobalLocalKoopmanOperator (TASK-1306)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from koopman_graph import GlobalLocalKoopmanOperator, GraphKoopmanModel, KoopmanOperator
from koopman_graph.adaptation import RecursiveKoopmanAdapter
from koopman_graph.nn import GNNDecoder, GNNEncoder
from koopman_graph.operators.global_local import (
    DEFAULT_LOCAL_HIDDEN_DIMS,
    DEFAULT_LOCAL_RANK,
    DEFAULT_LOCAL_WINDOW,
    normalize_local_hidden_dims,
    pad_latent_window,
)


def _tiny_model(*, koopman: str, seed: int = 0) -> GraphKoopmanModel:
    torch.manual_seed(seed)
    encoder = GNNEncoder(in_channels=2, hidden_channels=8, latent_dim=4, num_layers=2)
    decoder = GNNDecoder(latent_dim=4, hidden_channels=8, out_channels=2, num_layers=2)
    return GraphKoopmanModel(
        encoder=encoder,
        decoder=decoder,
        latent_dim=4,
        time_step=1.0,
        koopman=koopman,  # type: ignore[arg-type]
    )


def test_global_local_defaults_and_exports() -> None:
    """Package export and constructor defaults match the approved plan."""
    operator = GlobalLocalKoopmanOperator(6)
    assert operator.local_window == DEFAULT_LOCAL_WINDOW
    assert operator.local_rank == DEFAULT_LOCAL_RANK
    assert operator.local_hidden_dims == DEFAULT_LOCAL_HIDDEN_DIMS
    assert GlobalLocalKoopmanOperator is not None


def test_advance_shape_and_cold_start() -> None:
    """Advance preserves shape; cold-start window matches padded z."""
    operator = GlobalLocalKoopmanOperator(5, local_window=3, local_rank=2)
    z = torch.randn(7, 5)
    z_next = operator.advance(z)
    assert z_next.shape == z.shape
    window = pad_latent_window(z, 3)
    z_next_explicit = operator.advance(z, latent_window=window)
    torch.testing.assert_close(z_next, z_next_explicit)


def test_matrix_and_spectrum_report_global_backbone() -> None:
    """matrix / spectral_radius / spectrum use K_g only."""
    operator = GlobalLocalKoopmanOperator(4, init_mode="identity")
    assert torch.allclose(operator.matrix, operator._global.K)
    radius = operator.spectral_radius()
    assert radius.ndim == 0
    spectrum = operator.spectrum()
    assert spectrum.eigenvalues.shape[0] == 4


def test_bound_metric_on_kg() -> None:
    """bound_metric delegates to the global backbone."""
    operator = GlobalLocalKoopmanOperator(3, parameterization="odo")
    torch.testing.assert_close(operator.bound_metric(), operator._global.bound_metric())


def test_approximate_inverse_rejects_inverse_matrix() -> None:
    """inverse_advance uses K_g and rejects inverse_matrix=."""
    operator = GlobalLocalKoopmanOperator(4, init_mode="identity")
    z = torch.randn(3, 4)
    recovered = operator.inverse_advance(z)
    assert recovered.shape == z.shape
    with pytest.raises(ValueError, match="inverse_matrix is not supported"):
        operator.inverse_advance(z, inverse_matrix=torch.eye(4))


def test_factory_global_local_and_continuous_reject() -> None:
    """Factory accepts global_local discrete; rejects continuous."""
    model = _tiny_model(koopman="global_local")
    assert model.koopman_kind == "global_local"
    assert isinstance(model.koopman, GlobalLocalKoopmanOperator)
    with pytest.raises(ValueError, match="requires dynamics_mode='discrete'"):
        GraphKoopmanModel(
            encoder=GNNEncoder(in_channels=2, hidden_channels=8, latent_dim=4),
            decoder=GNNDecoder(latent_dim=4, hidden_channels=8, out_channels=2),
            latent_dim=4,
            time_step=1.0,
            dynamics_mode="continuous",
            koopman="global_local",
        )


def test_factory_validates_local_config() -> None:
    """Non-default local kwargs require global_local; window/rank validated."""
    with pytest.raises(ValueError, match="require koopman='global_local'"):
        GraphKoopmanModel(
            encoder=GNNEncoder(in_channels=2, hidden_channels=8, latent_dim=4),
            decoder=GNNDecoder(latent_dim=4, hidden_channels=8, out_channels=2),
            latent_dim=4,
            time_step=1.0,
            koopman="pernode",
            koopman_local_window=8,
        )
    with pytest.raises(ValueError, match="local_window must be positive"):
        GlobalLocalKoopmanOperator(4, local_window=0)
    with pytest.raises(ValueError, match="local_rank must be positive"):
        GlobalLocalKoopmanOperator(4, local_rank=0)


def test_rls_rejects_global_local() -> None:
    """RLS adapter raises a clear TypeError for global/local operators."""
    operator = GlobalLocalKoopmanOperator(4, parameterization="dense")
    with pytest.raises(TypeError, match="does not support GlobalLocalKoopmanOperator"):
        RecursiveKoopmanAdapter.from_operator(operator, mode="discrete")


def test_format1_checkpoint_round_trip(tmp_path: Path) -> None:
    """Format-1 save/load preserves kind and local-network config."""
    model = GraphKoopmanModel(
        encoder=GNNEncoder(in_channels=2, hidden_channels=8, latent_dim=4),
        decoder=GNNDecoder(latent_dim=4, hidden_channels=8, out_channels=2),
        latent_dim=4,
        time_step=1.0,
        koopman="global_local",
        koopman_local_window=5,
        koopman_local_rank=3,
        koopman_local_hidden_dims=(16,),
    )
    path = tmp_path / "gl.pt"
    model.save(path)
    loaded = GraphKoopmanModel.load(path)
    assert loaded.koopman_kind == "global_local"
    assert isinstance(loaded.koopman, GlobalLocalKoopmanOperator)
    assert loaded.koopman.local_window == 5
    assert loaded.koopman.local_rank == 3
    assert loaded.koopman.local_hidden_dims == (16,)


def _rotation(angle: float) -> torch.Tensor:
    """Return the matrix that rotates the plane by ``angle``."""
    cos, sin = math.cos(angle), math.sin(angle)
    return torch.tensor([[cos, -sin], [sin, cos]])


def test_recent_history_reveals_the_regime() -> None:
    """History halves the smallest error that one fixed matrix can have.

    The state turns by 0.2 or by 1.2 per step, and the angle changes every 15 steps.
    The best fixed matrix is the average of the two rotations. It misses by
    ``sin((1.2 - 0.2) / 2)`` times the size of the state.
    """
    slow, fast, period, window = 0.2, 1.2, 15, 4

    def windows(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return histories within one regime, and the state after each."""
        generator = torch.Generator().manual_seed(seed)
        states = [torch.randn(16, 2, generator=generator)]
        for step in range(4 * period - 1):
            angle = fast if (step // period) % 2 else slow
            states.append(states[-1] @ _rotation(angle).T)
        series = torch.stack(states)
        ends = [
            step
            for step in range(window - 1, len(series) - 1)
            if step // period == (step - window + 1) // period
        ]
        histories = [series[end - window + 1 : end + 1] for end in ends]
        return torch.stack(histories, dim=1), series[[end + 1 for end in ends]]

    history, target = windows(0)
    new_history, new_target = windows(1)

    def relative_error(
        operator: KoopmanOperator | GlobalLocalKoopmanOperator,
    ) -> float:
        """Fit one-step forecasts and return the error on a new series."""

        def step(past: torch.Tensor) -> torch.Tensor:
            """Advance the last state of each history."""
            if isinstance(operator, GlobalLocalKoopmanOperator):
                return operator.advance(past[-1], latent_window=past)
            return operator.advance(past[-1])

        optimizer = torch.optim.Adam(operator.parameters(), lr=1e-2)
        for _ in range(300):
            optimizer.zero_grad()
            (step(history) - target).square().mean().backward()
            optimizer.step()
        with torch.no_grad():
            error = (step(new_history) - new_target).square().mean()
        return float((error / new_target.square().mean()).sqrt())

    torch.manual_seed(0)
    best_fixed = math.sin((fast - slow) / 2)
    assert relative_error(KoopmanOperator(2)) == pytest.approx(best_fixed, rel=0.01)
    with_history = GlobalLocalKoopmanOperator(2, local_window=window, local_rank=2)
    assert relative_error(with_history) < 0.5 * best_fixed


def test_local_correction_small_at_init() -> None:
    """Fresh local MLP yields a small gated correction (not an exact zero)."""
    operator = GlobalLocalKoopmanOperator(4, init_mode="identity")
    z = torch.randn(2, 4)
    window = pad_latent_window(z, operator.local_window)
    k_ell = operator.local_correction(window)
    assert torch.max(torch.abs(k_ell)) < 0.05
    global_only = KoopmanOperator(4, init_mode="identity")
    with torch.no_grad():
        global_only.K.copy_(operator.matrix)
    # Advance stays close to the global backbone at initialization.
    torch.testing.assert_close(
        operator.advance(z),
        global_only.advance(z),
        atol=5e-2,
        rtol=5e-2,
    )


def test_gradient_flows_through_local_mlp() -> None:
    """Loss on advance backprops into the local network."""
    operator = GlobalLocalKoopmanOperator(3, local_window=2, local_rank=1)
    z = torch.randn(5, 3, requires_grad=False)
    window = pad_latent_window(z, 2)
    z_next = operator.advance(z, latent_window=window)
    loss = z_next.square().mean()
    loss.backward()
    grads = [parameter.grad for parameter in operator._local_net.parameters()]
    assert any(grad is not None and torch.any(grad != 0) for grad in grads)
    assert operator._local_logit.grad is not None
    assert torch.any(operator._local_logit.grad != 0)


def test_normalize_local_hidden_dims_validation() -> None:
    """Hidden widths must be a non-empty tuple of positive integers."""
    assert normalize_local_hidden_dims(None) == DEFAULT_LOCAL_HIDDEN_DIMS
    assert normalize_local_hidden_dims((16, 8)) == (16, 8)
    with pytest.raises(ValueError, match="local_hidden_dims must be non-empty"):
        normalize_local_hidden_dims(())
    with pytest.raises(ValueError, match="local_hidden_dims must be positive integers"):
        normalize_local_hidden_dims((0,))


def test_global_local_rejects_auxiliary_spectral() -> None:
    """Discrete global/local cannot use continuous auxiliary_spectral K_g."""
    with pytest.raises(ValueError, match="auxiliary_spectral"):
        GlobalLocalKoopmanOperator(4, parameterization="auxiliary_spectral")


def test_k_property_aliases_global_matrix() -> None:
    """K is an alias of the global backbone matrix."""
    operator = GlobalLocalKoopmanOperator(4, init_mode="identity")
    assert torch.allclose(operator.K, operator.matrix)
    assert operator.B is None


def test_b_property_and_stability_certificate_with_control() -> None:
    """Controlled operators expose B and delegate stability_certificate."""
    operator = GlobalLocalKoopmanOperator(
        4,
        init_mode="identity",
        control_dim=2,
        parameterization="lyapunov",
    )
    assert operator.B is not None
    assert operator.B.shape == (2, 4)
    certificate = operator.stability_certificate()
    assert certificate is not None
    assert operator.B is operator._global.B


def test_reset_parameters_resets_global_control_and_local_mlp() -> None:
    """reset_parameters reinitializes K_g control and the local MLP."""
    operator = GlobalLocalKoopmanOperator(3, control_dim=1, init_mode="identity")
    with torch.no_grad():
        operator._global.K.fill_(2.0)
        operator._local_logit.fill_(1.0)
    operator.reset_parameters()
    assert torch.allclose(operator.matrix, torch.eye(3))
    assert operator._local_logit.item() == pytest.approx(-4.0)


def test_local_correction_and_resolve_window_validation() -> None:
    """local_correction and resolve_latent_window validate shapes."""
    operator = GlobalLocalKoopmanOperator(4, local_window=3)
    z = torch.randn(2, 4)
    with pytest.raises(ValueError, match="latent_window must have shape"):
        operator.local_correction(torch.randn(4))
    bad_window = pad_latent_window(z, 2)
    with pytest.raises(ValueError, match="latent_window length must be 3"):
        operator.local_correction(bad_window)
    with pytest.raises(ValueError, match="latent_window trailing dim must be 4"):
        operator.local_correction(pad_latent_window(torch.randn(2, 3), 3))
    with pytest.raises(
        ValueError, match="latent_window batch/feature shape must match z"
    ):
        operator.resolve_latent_window(z, pad_latent_window(torch.randn(2, 5), 3))
    with pytest.raises(ValueError, match="latent_window length must be 3"):
        operator.resolve_latent_window(z, pad_latent_window(z, 2))


def test_effective_matrix_adds_local_correction() -> None:
    """effective_matrix returns K_g + K_l for a supplied window."""
    operator = GlobalLocalKoopmanOperator(3, local_window=2, init_mode="identity")
    z = torch.randn(4, 3)
    window = pad_latent_window(z, 2)
    effective = operator.effective_matrix(window)
    expected = operator.matrix + operator.local_correction(window)
    torch.testing.assert_close(effective, expected)


def test_controlled_forward_applies_additive_control() -> None:
    """Forward with control uses the global B matrix and local correction."""
    operator = GlobalLocalKoopmanOperator(3, init_mode="identity", control_dim=2)
    z = torch.randn(2, 3)
    control = torch.ones(2, 2)
    window = pad_latent_window(z, operator.local_window)
    z_next = operator.forward(z, control=control, latent_window=window)
    global_only = operator._global.advance(z, control=control)
    local_delta = (
        z.unsqueeze(-2) @ operator.local_correction(window).transpose(-1, -2)
    ).squeeze(-2)
    torch.testing.assert_close(z_next, global_only + local_delta)
