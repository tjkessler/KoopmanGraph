"""Inputs that used to give a wrong result without an error."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from torch_geometric.data import Data, HeteroData

from koopman_graph import GNNDecoder, GNNEncoder, GraphKoopmanModel
from koopman_graph.adaptation import JointStateTopologyObserver, KoopmanObserver
from koopman_graph.analysis import (
    DefectiveSpectrumError,
    compute_spectrum,
    spectral_residuals,
)
from koopman_graph.baselines import DMDBaseline, GraphDMDBaseline
from koopman_graph.baselines.mpedmd import fit_mpedmd_row_operator
from koopman_graph.data import GraphSnapshotSequence, HeteroGraphSnapshotSequence
from koopman_graph.export import export_inference_module
from koopman_graph.graph_utils import dense_symmetric_normalized_adjacency
from koopman_graph.identification import IdentificationConfig
from koopman_graph.losses import EigenvalueRegularizationLoss, KoopmanSparsityLoss
from koopman_graph.metrics import evaluate_forecast
from koopman_graph.mpc import KoopmanMPC
from koopman_graph.operators import (
    ContinuousGraphKoopmanOperator,
    ContinuousKoopmanOperator,
    GraphKoopmanOperator,
    HeteroGraphKoopmanOperator,
    HodgeKoopmanOperator,
    KoopmanOperator,
)
from koopman_graph.training import LossWeights
from koopman_graph.training.pair_objectives import (
    compute_sequence_loss,
    one_step_prediction,
)
from koopman_graph.uq import BayesianKoopmanUQ, ConformalKoopmanUQ

_NODES = 6
_RING = torch.stack([torch.arange(_NODES), (torch.arange(_NODES) + 1) % _NODES])
_EDGES = torch.cat([_RING, _RING.flip(0)], dim=1)
_K_SELF = torch.tensor([[0.5, 0.2], [-0.2, 0.5]], dtype=torch.float64)
_K_NBR = torch.tensor([[0.3, 0.0], [0.1, 0.2]], dtype=torch.float64)


class _Identity(GNNEncoder):
    """Encoder that returns the features, so latent states are known."""

    def forward(self, x, *_args, **_kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
        return x.x if isinstance(x, Data) else x


class _IdentityDecoder(GNNDecoder):
    """Decoder that returns the latent states."""

    def forward(self, z, *_args, **_kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
        return z


def _identity_model(**kwargs: object) -> GraphKoopmanModel:
    return GraphKoopmanModel(
        _Identity(2, 4, 2),
        _IdentityDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        **kwargs,  # type: ignore[arg-type]
    ).double()


def _changing_weights(steps: int = 12) -> GraphSnapshotSequence:
    """Simulate a linear network whose edges stay and whose weights change."""
    generator = torch.Generator().manual_seed(3)
    state = torch.randn(_NODES, 2, dtype=torch.float64, generator=generator)
    snapshots = []
    for step in range(steps):
        weight = 0.2 + torch.rand(
            _EDGES.shape[1] // 2, dtype=torch.float64, generator=generator
        )
        weight = torch.cat([weight, weight])
        if step:
            coupling = dense_symmetric_normalized_adjacency(
                _EDGES, _NODES, edge_weight=weight, dtype=torch.float64
            )
            state = state @ _K_SELF.T + coupling @ state @ _K_NBR.T
        snapshots.append(Data(x=state, edge_index=_EDGES, edge_weight=weight))
    return GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)


def test_changing_edge_weights_are_used_at_every_step() -> None:
    sequence = _changing_weights()
    assert sequence.is_dynamic_topology
    fitted = GraphDMDBaseline(ridge=0.0, dictionary="linear").fit(sequence)
    torch.testing.assert_close(fitted.operator.K_self, _K_SELF, atol=1e-8, rtol=0)
    torch.testing.assert_close(fitted.operator.K_nbr, _K_NBR, atol=1e-8, rtol=0)


def test_changing_relation_weights_make_a_typed_graph_dynamic() -> None:
    def snapshot(weight: float) -> HeteroData:
        data = HeteroData()
        data["a"].x = torch.ones(2, 1)
        data["a", "to", "a"].edge_index = torch.tensor([[0, 1], [1, 0]])
        data["a", "to", "a"].edge_weight = torch.full((2,), weight)
        return data

    def is_dynamic(*weights: float) -> bool:
        return HeteroGraphSnapshotSequence(
            [snapshot(weight) for weight in weights], allow_dynamic_topology=True
        ).is_dynamic_topology

    assert is_dynamic(1.0, 2.0)
    assert not is_dynamic(1.0, 1.0)


def test_unix_times_keep_their_spacing() -> None:
    times = 1.7e9 + 60.0 * torch.arange(4, dtype=torch.float64)
    sequence = GraphSnapshotSequence.from_arrays(
        torch.randn(4, _NODES, 2), _EDGES, timestamps=times
    )
    assert [float(sequence.delta_t_at(step)) for step in range(3)] == [60.0] * 3


def test_least_squares_step_ignores_missing_readings() -> None:
    generator = torch.Generator().manual_seed(1)
    states = [torch.randn(_NODES, 2, dtype=torch.float64, generator=generator)]
    for _ in range(30):
        states.append(states[-1] @ _K_SELF.T)
    features = torch.stack(states)
    observed = torch.rand(31, _NODES, generator=generator) > 0.2
    observed[0] = True
    features[~observed] = 50.0
    sequence = GraphSnapshotSequence.from_arrays(
        features, _EDGES, observation_masks=observed, dtype=torch.float64
    )
    model = _identity_model()
    model.fit(
        sequence,
        epochs=1,
        lr=1e-12,
        loss_weights=LossWeights(forward=1.0),
        identification=IdentificationConfig(ridge=0.0),
    )
    torch.testing.assert_close(model.koopman.matrix, _K_SELF, atol=1e-6, rtol=0)
    report = model.identification_report
    assert report.one_step.mse < 1e-12
    assert report.rollout.mse < 1e-10


@pytest.mark.parametrize(
    "kwargs", [{"koopman_filter_degree": 2}, {"koopman": "hodge"}], ids=str
)
def test_bayesian_intervals_refuse_operators_they_do_not_describe(kwargs) -> None:
    model = _identity_model(**{"koopman": "graph", **kwargs})
    with pytest.raises(ValueError, match="one neighbor matrix"):
        BayesianKoopmanUQ(model)


def test_custom_subclasses_are_not_saved_as_their_base_class(tmp_path: Path) -> None:
    class Doubled(KoopmanOperator):
        def forward(self, z, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
            return 2.0 * super().forward(z, *args, **kwargs)

    model = GraphKoopmanModel(
        GNNEncoder(2, 4, 2), GNNDecoder(2, 4, 2), latent_dim=2, time_step=1.0
    )
    model.save(tmp_path / "plain")
    model.koopman = Doubled(2)
    with pytest.raises(TypeError, match="Doubled.*loaded as KoopmanOperator"):
        model.save(tmp_path / "doubled")
    with pytest.raises(TypeError, match="_Identity.*loaded as GNNEncoder"):
        _identity_model().save(tmp_path / "identity")


def test_observer_uses_the_graph_after_the_step() -> None:
    sequence = _changing_weights()
    model = _identity_model(koopman="graph")
    model.koopman.set_dense_matrices(_K_SELF, _K_NBR)
    observer = KoopmanObserver(model, observation_model="latent_encode")
    for step in range(3):
        torch.testing.assert_close(
            observer._advance_mean(sequence, step, sequence[step].x),
            sequence[step + 1].x,
        )
    matrices = observer._transition_matrices(sequence)
    torch.testing.assert_close(
        matrices[0] @ sequence[0].x.flatten(), sequence[1].x.flatten()
    )


def test_bayesian_noise_estimate_uses_the_graph_after_the_step() -> None:
    model = _identity_model(koopman="graph")
    model.koopman.set_dense_matrices(_K_SELF, _K_NBR)
    posterior = BayesianKoopmanUQ(model).fit_posterior([_changing_weights()])
    assert float(torch.as_tensor(posterior.noise_std).max()) < 1e-5


def test_best_weights_have_the_best_loss() -> None:
    torch.manual_seed(0)
    features = torch.randn(20, _NODES, 2)
    sequence = GraphSnapshotSequence.from_arrays(features, _EDGES)

    def model() -> GraphKoopmanModel:
        torch.manual_seed(0)
        return GraphKoopmanModel(
            GNNEncoder(2, 8, 2), GNNDecoder(2, 8, 2), latent_dim=2, time_step=1.0
        )

    best = model()
    # A step this large makes the loss explode after the best epoch.
    history = best.fit(sequence, epochs=6, lr=5.0, restore_best_weights=True)
    assert history.best_loss == min(history.loss)
    again = best.fit(sequence, epochs=1, lr=1e-9)
    assert again.loss[0] == pytest.approx(history.best_loss, rel=1e-4)


def test_mode_residuals_do_not_depend_on_dropout() -> None:
    from koopman_graph import GATDecoder, GATEncoder

    torch.manual_seed(0)
    model = GraphKoopmanModel(
        GATEncoder(2, 8, 2, dropout=0.5),
        GATDecoder(2, 8, 2, dropout=0.5),
        latent_dim=2,
        time_step=1.0,
    ).train()
    sequence = GraphSnapshotSequence.from_arrays(torch.randn(20, _NODES, 2), _EDGES)

    def residuals() -> torch.Tensor:
        result = evaluate_forecast(
            model, sequence, horizons=[1], include_resdmd=True
        ).resdmd
        return result.residuals

    first = residuals()
    assert model.training
    torch.testing.assert_close(first, residuals())


def test_mode_residuals_work_with_delays() -> None:
    model = GraphKoopmanModel(
        GNNEncoder(6, 8, 2),
        GNNDecoder(2, 8, 2),
        latent_dim=2,
        time_step=1.0,
        n_delays=3,
    )
    sequence = GraphSnapshotSequence.from_arrays(torch.randn(20, _NODES, 2), _EDGES)
    result = evaluate_forecast(model, sequence, horizons=[1], include_resdmd=True)
    assert result.resdmd is not None


@pytest.mark.parametrize("kind", ["continuous", "typed"])
def test_sparsity_penalty_counts_the_neighbor_matrices(kind: str) -> None:
    ones, zeros = torch.ones(2, 2), torch.zeros(2, 2)
    operator: nn.Module
    if kind == "continuous":
        operator = ContinuousGraphKoopmanOperator(2)
        operator.set_dense_matrices(zeros, ones)
    else:
        operator = HeteroGraphKoopmanOperator(2, num_relations=1)
        operator.set_dense_matrices(zeros, [ones])
    assert float(KoopmanSparsityLoss()(operator)) == pytest.approx(0.5)


def test_measure_preserving_fit_does_not_depend_on_units() -> None:
    # Points on a circle have a Gram matrix that rotations preserve.
    angles = 2.0 * math.pi * torch.arange(20, dtype=torch.float64) / 20
    left = 1e-7 * torch.stack([angles.cos(), angles.sin()], dim=1)
    cosine, sine = math.cos(0.3), math.sin(0.3)
    rotation = torch.tensor([[cosine, -sine], [sine, cosine]], dtype=torch.float64)
    fitted = fit_mpedmd_row_operator(left, left @ rotation.T, rank=None)
    torch.testing.assert_close(fitted, rotation)


def _small_model(**kwargs: object) -> GraphKoopmanModel:
    return GraphKoopmanModel(
        GNNEncoder(2, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        **kwargs,  # type: ignore[arg-type]
    )


def _random_sequence(**kwargs: object) -> GraphSnapshotSequence:
    return GraphSnapshotSequence.from_arrays(
        torch.randn(12, _NODES, 2),
        _EDGES,
        **kwargs,  # type: ignore[arg-type]
    )


def test_methods_that_ignore_masks_say_so() -> None:
    masked = _random_sequence(
        observation_masks=torch.rand(12, _NODES) > 0.2,
    )
    model = _small_model()
    with pytest.warns(UserWarning, match="ignores observation_masks"):
        DMDBaseline().fit(masked)
    with pytest.warns(UserWarning, match="ignores observation_masks"):
        BayesianKoopmanUQ(model).fit_posterior([masked])
    with pytest.warns(UserWarning, match="ignores observation_masks"):
        ConformalKoopmanUQ(model).calibrate([masked], steps=2, alpha=0.5)
    with pytest.warns(UserWarning, match="ignores observation_masks"):
        spectral_residuals(model, masked)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GraphDMDBaseline().fit(masked)
        # Masks without a gap do not matter.
        complete = torch.ones(12, _NODES, dtype=torch.bool)
        DMDBaseline().fit(_random_sequence(observation_masks=complete))


def test_continuous_models_warn_when_scoring_ignores_the_times() -> None:
    model = _small_model(dynamics_mode="continuous")
    uneven = _random_sequence(timestamps=torch.arange(12.0) ** 1.5)
    with pytest.warns(UserWarning, match="evaluate ignores timestamps"):
        model.evaluate(uneven, horizons=[1])
    with pytest.warns(UserWarning, match="spectral_residuals ignores timestamps"):
        spectral_residuals(model, uneven)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.evaluate(_random_sequence(timestamps=torch.arange(12.0)), horizons=[1])


def test_a_scheduler_without_effect_is_refused() -> None:
    model = _small_model()
    other = torch.optim.Adam(model.parameters())
    with pytest.raises(ValueError, match="belongs to another optimizer"):
        model.fit(_random_sequence(), epochs=1, lr_scheduler=StepLR(other, 1))
    with pytest.raises(ValueError, match="ReduceLROnPlateau"):
        model.fit(_random_sequence(), epochs=1, lr_scheduler=ReduceLROnPlateau)


def test_delay_models_are_refused_where_they_do_not_work() -> None:
    model = GraphKoopmanModel(
        GNNEncoder(4, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        n_delays=2,
    )
    with pytest.raises(ValueError, match="n_delays > 1"):
        BayesianKoopmanUQ(model)
    with pytest.raises(ValueError, match="n_delays > 1"):
        KoopmanMPC(model, 2, torch.eye(2), torch.eye(1))


@pytest.mark.parametrize(
    "parameterization", ["dense", "stable", "schur", "odo", "lyapunov", "dissipative"]
)
def test_graph_models_export_with_every_parameterization(parameterization: str) -> None:
    model = _small_model(koopman="graph", koopman_parameterization=parameterization)
    graph = _random_sequence()[0]
    exported = export_inference_module(model, graph)
    expected = model.predict(graph, 1)[0].x
    torch.testing.assert_close(exported(graph.x), expected)


def test_laplacian_operators_are_refused_when_saving(tmp_path: Path) -> None:
    laplacian = GraphKoopmanOperator(2, adjacency="laplacian")
    hodge = HodgeKoopmanOperator(2)
    hodge.load_state_dict(laplacian.state_dict())
    states = torch.randn(_NODES, 2)
    torch.testing.assert_close(laplacian(states, _EDGES), hodge(states, _EDGES))
    model = GraphKoopmanModel(
        GNNEncoder(2, 4, 2),
        GNNDecoder(2, 4, 2),
        latent_dim=2,
        time_step=1.0,
        koopman=laplacian,
    )
    with pytest.raises(TypeError, match="koopman='hodge'"):
        model.save(tmp_path / "model")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_amplitudes_of_a_defective_matrix_are_refused(dtype: torch.dtype) -> None:
    jordan = 0.9 * torch.eye(3, dtype=dtype) + torch.diag(torch.ones(2, dtype=dtype), 1)
    spectrum = compute_spectrum(jordan, time_step=1.0)
    with pytest.raises(DefectiveSpectrumError):
        spectrum.mode_amplitudes(torch.ones(3, dtype=dtype))


@pytest.mark.parametrize("kind", ["switched", "mixture", "parametric"])
def test_sparsity_penalty_counts_every_mode(kind: str) -> None:
    model = _small_model(koopman=kind)
    with torch.no_grad():
        first, second = model.koopman.modes
        first.K.fill_(1.0)
        second.K.fill_(-1.0)
    assert float(KoopmanSparsityLoss()(model.koopman)) == pytest.approx(1.0)


def test_training_error_is_the_forecast_error_on_a_changing_graph() -> None:
    sequence = _changing_weights()
    torch.manual_seed(0)
    model = _small_model(koopman="graph").double()
    total = 0.0
    for step in range(len(sequence) - 1):
        forecast = model.predict(
            sequence[step], 1, future_topologies=[sequence[step + 1]]
        )[0]
        trained = one_step_prediction(model, sequence, step)
        torch.testing.assert_close(trained, forecast.x)
        total += float((forecast.x - sequence[step + 1].x).square().mean())
    loss = compute_sequence_loss(model, sequence)
    assert float(loss) == pytest.approx(total / (len(sequence) - 1))


@pytest.mark.parametrize("option", ["koopman_orbit_partition", "koopman_auto_orbits"])
def test_node_groups_are_refused_by_methods_that_fit_one_pair_of_matrices(
    option: str,
) -> None:
    value = [[0, 1, 2], [3, 4, 5]] if option == "koopman_orbit_partition" else True
    model = _small_model(koopman="graph", **{option: value})
    with pytest.raises(ValueError, match="node groups"):
        BayesianKoopmanUQ(model)
    with pytest.raises(ValueError, match="node groups"):
        JointStateTopologyObserver(model)


def test_joint_observer_fits_on_the_graph_after_the_step() -> None:
    sequence = _changing_weights(steps=30)
    model = _identity_model(koopman="graph")
    model.koopman.set_dense_matrices(_K_SELF, _K_NBR)
    observer = JointStateTopologyObserver(
        model, process_noise=1e-8, observation_noise=1e-8, em_iterations=2
    )
    observer.filter_and_adapt(sequence)
    torch.testing.assert_close(model.koopman.K_nbr, _K_NBR, atol=1e-3, rtol=0)


def test_mode_residuals_of_delay_models_skip_the_padded_start() -> None:
    angle = 0.4 * torch.arange(40, dtype=torch.float64)
    features = angle.cos()[:, None, None].repeat(1, _NODES, 1) + 3.0
    sequence = GraphSnapshotSequence.from_arrays(features, _EDGES, dtype=torch.float64)
    model = GraphKoopmanModel(
        _Identity(3, 4, 3),
        _IdentityDecoder(3, 4, 3),
        latent_dim=3,
        time_step=1.0,
        n_delays=3,
    ).double()
    # x(t+1) = c x(t) - c x(t-1) + x(t-2) holds for a cosine with an offset.
    c = 1.0 + 2.0 * math.cos(0.4)
    states = torch.stack(
        [features[2:, 0, 0], features[1:-1, 0, 0], features[:-2, 0, 0]]
    )
    newest_first = torch.allclose(model.encode_at(sequence, 2)[0], states[:, 0])
    step = torch.tensor([[c, -c, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with torch.no_grad():
        model.koopman.K.copy_(step if newest_first else step.flip(0, 1))
    assert float(spectral_residuals(model, sequence).residuals.max()) < 1e-5


def test_very_small_time_steps_are_not_zero() -> None:
    operator = ContinuousKoopmanOperator(1).double()
    operator.set_dense_matrix(torch.tensor([[-1e8]], dtype=torch.float64))
    state = torch.ones(1, 1, dtype=torch.float64)
    after = operator.advance(state, 5e-9)
    assert float(after) == pytest.approx(math.exp(-0.5))
    model = GraphKoopmanModel(
        GNNEncoder(2, 4, 2), GNNDecoder(2, 4, 2), latent_dim=2, time_step=1e-9
    )
    with pytest.raises(ValueError, match="uniform increments"):
        model.predict_at(_random_sequence()[0], query_times=[5e-7])


@pytest.mark.parametrize("kind", ["switched", "mixture", "parametric"])
def test_eigenvalue_penalty_sees_every_mode(kind: str) -> None:
    model = _small_model(koopman=kind)
    with torch.no_grad():
        first, second = model.koopman.modes
        first.K.copy_(-3.0 * torch.eye(2))
        second.K.copy_(3.0 * torch.eye(2))
    assert float(EigenvalueRegularizationLoss()(model.koopman)) == pytest.approx(4.0)


def test_continuous_graph_penalty_accepts_changing_graphs() -> None:
    model = _small_model(koopman="graph", dynamics_mode="continuous").double()
    # Growth rates 0.5 + 2 mu for adjacency eigenvalues mu, so the graph matters.
    eye = torch.eye(2, dtype=torch.float64)
    model.koopman.set_dense_matrices(0.5 * eye, 2.0 * eye)
    one_link = _EDGES[:, [0, _NODES]]
    sequence = GraphSnapshotSequence(
        [
            Data(x=snapshot.x, edge_index=_EDGES if t % 2 else one_link)
            for t, snapshot in enumerate(_changing_weights())
        ],
        allow_dynamic_topology=True,
    )
    history = model.fit(
        sequence, epochs=1, loss_weights=LossWeights(reconstruction=0, eigenvalue=1.0)
    )
    fresh = _small_model(koopman="graph", dynamics_mode="continuous").double()
    fresh.load_state_dict(model.state_dict())
    penalty = EigenvalueRegularizationLoss()
    per_graph = [
        float(
            penalty(
                fresh.koopman,
                dynamics_mode="continuous",
                edge_index=snapshot.edge_index,
                num_nodes=_NODES,
            )
        )
        for snapshot in list(sequence)[1:]
    ]
    # One optimizer step was taken after the loss was measured.
    assert history.loss[0] == pytest.approx(sum(per_graph) / len(per_graph), rel=0.05)
    assert max(per_graph) > 1.2 * min(per_graph)


def test_uneven_times_are_judged_by_the_model() -> None:
    every_300 = _random_sequence(timestamps=300.0 * torch.arange(12))
    uneven = _random_sequence(timestamps=torch.arange(12.0) ** 1.5)
    # On Python 3.13, PyTorch Geometric causes a warning when a layer is created.
    model = _small_model()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spectral_residuals(model, every_300)
    with pytest.warns(UserWarning, match="ignores timestamps"):
        spectral_residuals(_small_model(), uneven)
    continuous = _small_model(dynamics_mode="continuous")
    with pytest.warns(UserWarning, match="calibrate ignores timestamps"):
        ConformalKoopmanUQ(continuous).calibrate([uneven], steps=2, alpha=0.5)
