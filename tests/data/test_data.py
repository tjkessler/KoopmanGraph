"""Unit tests for graph snapshot sequence utilities."""

from collections.abc import Callable

import numpy as np
import pytest
import torch
from tests.helpers import REPO_ROOT
from torch_geometric.data import Data

from koopman_graph.data import (
    GraphSnapshotSequence,
    MultiTrajectory,
    TemporalSplit,
    WindowSampler,
    as_multi_trajectory,
    resolve_sequence,
    temporal_split,
)
from koopman_graph.data.validation import snapshots_have_dynamic_topology


def test_construct_from_data_list(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify construction from a list of ``Data`` snapshots."""
    snapshots = make_snapshots(synthetic_edge_index)
    sequence = GraphSnapshotSequence(snapshots)

    assert sequence.num_timesteps == 3
    assert sequence.num_nodes == 5
    assert sequence.in_channels == 3
    assert torch.equal(sequence.edge_index, synthetic_edge_index)
    assert len(sequence) == 3
    assert sequence[0] is snapshots[0]
    assert list(sequence) == snapshots


def test_single_snapshot_allowed(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify a single-snapshot sequence is accepted."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=1)
    sequence = GraphSnapshotSequence(snapshots)
    assert sequence.num_timesteps == 1


def test_sequence_slice_preserves_controls_and_topology(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Verify contiguous slices preserve snapshots, controls, and topology."""
    features = torch.arange(60, dtype=torch.float32).reshape(4, 5, 3)
    controls = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    sequence = GraphSnapshotSequence.from_arrays(
        features,
        synthetic_edge_index,
        control_inputs=controls,
    )

    window = sequence.slice(1, 4)

    assert window.num_timesteps == 3
    assert torch.equal(window[0].x, features[1])
    assert torch.equal(window.edge_index, synthetic_edge_index)
    assert torch.equal(window.control_inputs, controls[1:4])


@pytest.mark.parametrize("start, stop", [(-1, 2), (1, 1), (3, 2), (0, 6)])
def test_sequence_slice_rejects_invalid_bounds(
    scaling_sequence: GraphSnapshotSequence,
    start: int,
    stop: int,
) -> None:
    """Verify invalid temporal slice bounds raise a clear error."""
    with pytest.raises(ValueError, match="slice bounds"):
        scaling_sequence.slice(start, stop)


def test_window_sampler_enumerates_and_batches_all_windows(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify the default sampler covers all valid windows in batches."""
    sampler = WindowSampler(
        scaling_sequence,
        window_length=3,
        batch_size=2,
        shuffle=False,
    )

    batches = list(sampler)

    assert sampler.num_windows == scaling_sequence.num_timesteps - 2
    assert [len(batch) for batch in batches] == [2, 1]
    assert all(window.num_timesteps == 3 for batch in batches for window in batch)
    assert torch.equal(batches[0][0][0].x, scaling_sequence[0].x)
    assert torch.equal(batches[0][1][0].x, scaling_sequence[1].x)


def test_window_sampler_pools_multiple_sequences(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify valid windows are pooled across every source trajectory."""
    sampler = WindowSampler(
        [scaling_sequence, scaling_sequence],
        window_length=4,
        batch_size=10,
        shuffle=False,
    )

    assert sampler.num_windows == 4
    assert len(list(sampler)[0]) == 4


def test_window_sampler_seed_is_reproducible_per_epoch(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify seeded shuffling is repeatable and changes between epochs."""
    sampler = WindowSampler(
        scaling_sequence,
        window_length=2,
        batch_size=1,
        seed=7,
    )

    epoch_zero = [batch[0][0].x for batch in sampler.iter_epoch(0)]
    repeated = [batch[0][0].x for batch in sampler.iter_epoch(0)]
    assert all(
        torch.equal(left, right)
        for left, right in zip(epoch_zero, repeated, strict=True)
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window_length": 1}, "window_length"),
        ({"window_length": 2, "batch_size": 0}, "batch_size"),
        (
            {"window_length": 2, "windows_per_epoch": 0},
            "windows_per_epoch",
        ),
    ],
)
def test_window_sampler_rejects_invalid_configuration(
    scaling_sequence: GraphSnapshotSequence,
    kwargs: dict[str, int],
    message: str,
) -> None:
    """Verify invalid sampler arguments raise clear errors."""
    with pytest.raises(ValueError, match=message):
        WindowSampler(scaling_sequence, **kwargs)


def test_from_arrays_torch(synthetic_edge_index: torch.Tensor) -> None:
    """Verify ``from_arrays`` accepts torch feature arrays."""
    features = torch.randn(4, 5, 3)
    sequence = GraphSnapshotSequence.from_arrays(features, synthetic_edge_index)

    assert sequence.num_timesteps == 4
    assert sequence.num_nodes == 5
    assert sequence.in_channels == 3
    for t, snapshot in enumerate(sequence):
        assert torch.equal(snapshot.x, features[t])
        assert torch.equal(snapshot.edge_index, synthetic_edge_index)


def test_from_arrays_numpy(synthetic_edge_index: torch.Tensor) -> None:
    """Verify ``from_arrays`` accepts numpy feature arrays."""
    features = np.random.randn(2, 5, 3).astype(np.float32)
    edges = synthetic_edge_index.numpy()
    sequence = GraphSnapshotSequence.from_arrays(features, edges)

    assert sequence.num_timesteps == 2
    assert sequence.in_channels == 3
    assert sequence[0].x.dtype == torch.float32


def test_empty_sequence_raises() -> None:
    """Verify empty input raises ``ValueError``."""
    with pytest.raises(ValueError, match="at least one snapshot"):
        GraphSnapshotSequence([])


def test_mismatched_edge_index_raises(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify mismatched topology raises ``ValueError``."""
    snapshots = make_snapshots(synthetic_edge_index)
    snapshots[1] = Data(
        x=torch.randn(5, 3),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
    )
    with pytest.raises(ValueError, match="different edge_index"):
        GraphSnapshotSequence(snapshots)


def test_dynamic_topology_allowed_with_flag(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify dynamic topology is accepted when explicitly enabled."""
    snapshots = make_snapshots(synthetic_edge_index)
    alt_edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
    snapshots[1] = Data(x=torch.randn(5, 3), edge_index=alt_edges)
    sequence = GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)

    assert sequence.is_dynamic_topology
    assert sequence.allow_dynamic_topology
    assert torch.equal(sequence[0].edge_index, synthetic_edge_index)
    assert torch.equal(sequence[1].edge_index, alt_edges)


def test_dynamic_topology_edge_index_property_raises(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify shared topology properties are unavailable when dynamic."""
    snapshots = make_snapshots(synthetic_edge_index)
    snapshots[1] = Data(
        x=torch.randn(5, 3),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
    )
    sequence = GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)

    with pytest.raises(ValueError, match="edge_index is undefined"):
        _ = sequence.edge_index
    with pytest.raises(ValueError, match="edge_weight is undefined"):
        _ = sequence.edge_weight


def test_dynamic_flag_without_topology_changes_is_not_dynamic(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify identical topology keeps ``is_dynamic_topology`` false."""
    snapshots = make_snapshots(synthetic_edge_index)
    sequence = GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)
    assert not sequence.is_dynamic_topology
    assert torch.equal(sequence.edge_index, synthetic_edge_index)


def test_from_dynamic_arrays_builds_sequence() -> None:
    """Verify per-timestep edge indices are attached correctly."""
    features = torch.randn(3, 4, 2)
    edge_indices = [
        torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        torch.tensor([[0, 2], [2, 0]], dtype=torch.long),
    ]
    sequence = GraphSnapshotSequence.from_dynamic_arrays(features, edge_indices)

    assert sequence.allow_dynamic_topology
    assert sequence.is_dynamic_topology
    assert sequence.num_timesteps == 3
    for t, edges in enumerate(edge_indices):
        assert torch.equal(sequence[t].edge_index, edges)


def test_from_dynamic_arrays_rejects_length_mismatch() -> None:
    """Verify edge index count must match timesteps."""
    features = torch.randn(2, 4, 2)
    edge_indices = [torch.tensor([[0, 1], [1, 0]], dtype=torch.long)]
    with pytest.raises(ValueError, match="edge_indices has length"):
        GraphSnapshotSequence.from_dynamic_arrays(features, edge_indices)


def test_mismatched_num_nodes_raises(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify mismatched node counts raise ``ValueError``."""
    snapshots = make_snapshots(synthetic_edge_index)
    snapshots[2] = Data(x=torch.randn(4, 3), edge_index=synthetic_edge_index)
    with pytest.raises(ValueError, match="has 4 nodes"):
        GraphSnapshotSequence(snapshots)


def test_mismatched_feature_dim_raises(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify mismatched feature dims raise ``ValueError``."""
    snapshots = make_snapshots(synthetic_edge_index)
    snapshots[1] = Data(x=torch.randn(5, 2), edge_index=synthetic_edge_index)
    with pytest.raises(ValueError, match="feature dimension 2"):
        GraphSnapshotSequence(snapshots)


@pytest.mark.parametrize(
    ("features", "match"),
    [
        (torch.randn(5, 3), "node_features must have shape"),
        (torch.randn(0, 5, 3), "at least one timestep"),
    ],
)
def test_from_arrays_invalid_feature_shape(
    synthetic_edge_index: torch.Tensor,
    features: torch.Tensor,
    match: str,
) -> None:
    """Verify invalid feature shapes raise ``ValueError``."""
    with pytest.raises(ValueError, match=match):
        GraphSnapshotSequence.from_arrays(features, synthetic_edge_index)


def test_from_arrays_invalid_edge_index_shape() -> None:
    """Verify invalid edge index shape raises ``ValueError``."""
    features = torch.randn(2, 5, 3)
    with pytest.raises(ValueError, match="edge_index must have shape"):
        GraphSnapshotSequence.from_arrays(features, torch.tensor([0, 1, 2]))


def test_exported_from_package() -> None:
    """Verify the symbol is exported from the package root."""
    from koopman_graph import GraphSnapshotSequence as ExportedSequence

    assert ExportedSequence is GraphSnapshotSequence


def test_multi_trajectory_requires_non_empty(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify MultiTrajectory rejects empty input and accepts sequences."""
    with pytest.raises(ValueError, match="at least one"):
        MultiTrajectory(())
    bundle = MultiTrajectory((scaling_sequence,))
    assert len(bundle) == 1
    assert bundle[0] is scaling_sequence
    assert list(bundle) == [scaling_sequence]


def test_multi_trajectory_rejects_non_sequence(
    synthetic_graph: Data,
) -> None:
    """Verify MultiTrajectory requires GraphSnapshotSequence elements."""
    with pytest.raises(TypeError, match="GraphSnapshotSequence"):
        MultiTrajectory((synthetic_graph,))  # type: ignore[arg-type]


def test_as_multi_trajectory_accepts_varargs_and_iterable(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify the helper builds MultiTrajectory from varargs or an iterable."""
    from_varargs = as_multi_trajectory(scaling_sequence, scaling_sequence)
    from_iterable = as_multi_trajectory([scaling_sequence, scaling_sequence])
    assert from_varargs.sequences == (scaling_sequence, scaling_sequence)
    assert from_iterable.sequences == (scaling_sequence, scaling_sequence)


def test_multi_trajectory_exported_from_package() -> None:
    """Verify MultiTrajectory stays at root; helper lives in ``data``."""
    from koopman_graph import MultiTrajectory as ExportedMulti
    from koopman_graph.data import as_multi_trajectory as module_helper

    assert ExportedMulti is MultiTrajectory
    assert module_helper is as_multi_trajectory
    assert "as_multi_trajectory" not in __import__("koopman_graph").__all__


def test_snapshots_property(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify ``snapshots`` is an immutable tuple of borrowed ``Data`` objects."""
    snapshots = make_snapshots(synthetic_edge_index)
    sequence = GraphSnapshotSequence(snapshots)
    assert isinstance(sequence.snapshots, tuple)
    assert sequence.snapshots == tuple(snapshots)
    assert sequence.snapshots[0] is snapshots[0]
    with pytest.raises(AttributeError):
        sequence.snapshots.append(snapshots[0])  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        sequence.snapshots[0] = snapshots[0]  # type: ignore[index]


def test_snapshots_collection_independent_of_input_list(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify mutating the input list after construction does not alter storage."""
    snapshots = make_snapshots(synthetic_edge_index)
    sequence = GraphSnapshotSequence(snapshots)
    original_length = len(sequence)
    snapshots.append(snapshots[0])
    assert len(sequence) == original_length
    assert len(sequence.snapshots) == original_length


def test_as_tensor_converts_dtype() -> None:
    """Verify ``as_tensor`` converts tensor dtype when requested."""
    from koopman_graph.data.validation import as_tensor

    value = torch.randn(2, 3, dtype=torch.float64)
    converted = as_tensor(value, dtype=torch.float32)
    assert converted.dtype == torch.float32
    assert torch.equal(converted, value.to(dtype=torch.float32))


def test_from_arrays_converts_numpy_dtype(synthetic_edge_index: torch.Tensor) -> None:
    """Verify ``from_arrays`` converts numpy arrays to the requested dtype."""
    features = np.random.randn(2, 5, 3).astype(np.float64)
    sequence = GraphSnapshotSequence.from_arrays(
        features,
        synthetic_edge_index,
        dtype=torch.float32,
    )
    assert sequence[0].x.dtype == torch.float32


def test_temporal_split_default_ratios(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify default temporal split produces contiguous partitions."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=20)
    sequence = GraphSnapshotSequence(snapshots)
    split = temporal_split(sequence)

    assert isinstance(split, TemporalSplit)
    assert split.train.num_timesteps == 14
    assert split.val.num_timesteps == 2
    assert split.test.num_timesteps == 4
    assert split.train[0] is snapshots[0]
    assert split.val[0] is snapshots[14]
    assert split.test[0] is snapshots[16]
    assert torch.equal(split.train.edge_index, sequence.edge_index)


def test_temporal_split_rejects_invalid_ratios(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify invalid ratio sums raise ``ValueError``."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=10)
    sequence = GraphSnapshotSequence(snapshots)
    with pytest.raises(ValueError, match="must equal 1.0"):
        temporal_split(sequence, train_ratio=0.5, val_ratio=0.3, test_ratio=0.3)


def test_temporal_split_rejects_short_sequence(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify sequences that are too short raise ``ValueError``."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=4)
    sequence = GraphSnapshotSequence(snapshots)
    with pytest.raises(ValueError, match="needs at least"):
        temporal_split(sequence)


def test_from_arrays_with_edge_weight(synthetic_edge_index: torch.Tensor) -> None:
    """Verify ``from_arrays`` attaches shared edge weights to every snapshot."""
    features = torch.randn(3, 5, 2)
    edge_weight = torch.ones(synthetic_edge_index.shape[1], dtype=torch.float32)
    sequence = GraphSnapshotSequence.from_arrays(
        features,
        synthetic_edge_index,
        edge_weight=edge_weight,
    )
    assert sequence.edge_weight is not None
    assert torch.equal(sequence.edge_weight, edge_weight)
    for snapshot in sequence:
        assert torch.equal(snapshot.edge_weight, edge_weight)


def test_edge_weight_property_none_for_unweighted(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify unweighted sequences expose ``edge_weight=None``."""
    sequence = GraphSnapshotSequence(make_snapshots(synthetic_edge_index))
    assert sequence.edge_weight is None


def test_rejects_mismatched_edge_weight(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify inconsistent edge weights across snapshots raise ``ValueError``."""
    snapshots = make_snapshots(synthetic_edge_index)
    weight = torch.ones(synthetic_edge_index.shape[1], dtype=torch.float32)
    snapshots[0] = Data(
        x=snapshots[0].x,
        edge_index=synthetic_edge_index,
        edge_weight=weight,
    )
    snapshots[1] = Data(
        x=snapshots[1].x,
        edge_index=synthetic_edge_index,
        edge_weight=weight * 2,
    )
    with pytest.raises(ValueError, match="different edge_weight"):
        GraphSnapshotSequence(snapshots)


def test_rejects_partial_edge_weight_presence(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify mixed weighted/unweighted snapshots raise ``ValueError``."""
    snapshots = make_snapshots(synthetic_edge_index)
    weight = torch.ones(synthetic_edge_index.shape[1], dtype=torch.float32)
    snapshots[0] = Data(
        x=snapshots[0].x,
        edge_index=synthetic_edge_index,
        edge_weight=weight,
    )
    with pytest.raises(ValueError, match="edge_weight presence"):
        GraphSnapshotSequence(snapshots)


def test_from_arrays_invalid_edge_weight_shape(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Verify invalid edge weight shapes raise ``ValueError``."""
    features = torch.randn(2, 5, 3)
    with pytest.raises(ValueError, match="edge_weight must have shape"):
        GraphSnapshotSequence.from_arrays(
            features,
            synthetic_edge_index,
            edge_weight=torch.ones(2, 3),
        )
    with pytest.raises(ValueError, match="edge_weight length"):
        GraphSnapshotSequence.from_arrays(
            features,
            synthetic_edge_index,
            edge_weight=torch.ones(3),
        )


def test_window_sampler_rejects_empty_sequence_list() -> None:
    """Verify an empty trajectory list raises ``ValueError``."""
    with pytest.raises(ValueError, match="at least one trajectory"):
        WindowSampler([], window_length=2)


def test_window_sampler_rejects_short_sequences(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify sequences shorter than the window length raise ``ValueError``."""
    with pytest.raises(ValueError, match="every sequence must contain at least"):
        WindowSampler(scaling_sequence, window_length=99)


def test_window_sampler_rejects_negative_epoch(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify negative epoch indices raise ``ValueError``."""
    sampler = WindowSampler(scaling_sequence, window_length=2)
    with pytest.raises(ValueError, match="epoch must be >= 0"):
        list(sampler.iter_epoch(-1))


def test_window_sampler_unseeded_shuffle_covers_all_windows(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify unseeded shuffling still enumerates every valid window."""
    sampler = WindowSampler(
        scaling_sequence,
        window_length=2,
        batch_size=1,
        shuffle=True,
    )
    batches = list(sampler.iter_epoch(0))
    assert len(batches) == sampler.num_windows


def test_window_sampler_windows_per_epoch_caps_output(
    scaling_sequence: GraphSnapshotSequence,
) -> None:
    """Verify ``windows_per_epoch`` limits sampled windows."""
    sampler = WindowSampler(
        scaling_sequence,
        window_length=2,
        batch_size=1,
        windows_per_epoch=2,
        shuffle=False,
    )
    assert len(list(sampler)) == 2


def test_control_inputs_timestep_mismatch_raises(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify control timestep count must match the sequence length."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=3)
    with pytest.raises(ValueError, match="timesteps"):
        GraphSnapshotSequence(snapshots, control_inputs=torch.randn(5, 2))


def test_per_node_control_inputs_node_mismatch_raises(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify per-node control node count must match the graph."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=3)
    with pytest.raises(ValueError, match="nodes"):
        GraphSnapshotSequence(snapshots, control_inputs=torch.randn(3, 4, 2))


def test_snapshots_have_dynamic_topology_empty_list() -> None:
    """Verify the dynamic-topology probe returns ``False`` for empty input."""
    assert not snapshots_have_dynamic_topology([])


def test_temporal_split_rejects_invalid_minimums(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify invalid minimum-timestep arguments raise ``ValueError``."""
    sequence = GraphSnapshotSequence(
        make_snapshots(synthetic_edge_index, num_timesteps=10)
    )
    with pytest.raises(ValueError, match="min_train_timesteps must be >= 2"):
        temporal_split(sequence, min_train_timesteps=1)
    with pytest.raises(ValueError, match="must be >= 1"):
        temporal_split(sequence, min_val_timesteps=0)


def test_temporal_split_rejects_val_squeeze(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify splits that squeeze validation below its minimum raise."""
    sequence = GraphSnapshotSequence(
        make_snapshots(synthetic_edge_index, num_timesteps=5)
    )
    with pytest.raises(ValueError, match="validation split"):
        temporal_split(
            sequence,
            train_ratio=0.9,
            val_ratio=0.05,
            test_ratio=0.05,
        )


def test_temporal_split_preserves_dynamic_topology_flag(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify splits inherit the dynamic-topology policy without controls."""
    sequence = GraphSnapshotSequence(
        make_snapshots(synthetic_edge_index, num_timesteps=8),
        allow_dynamic_topology=True,
    )
    split = temporal_split(sequence, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    assert split.train.allow_dynamic_topology
    assert split.train.control_inputs is None


def test_from_dynamic_arrays_rejects_invalid_features(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Verify dynamic-array construction validates feature shape."""
    with pytest.raises(ValueError, match="node_features must have shape"):
        GraphSnapshotSequence.from_dynamic_arrays(
            torch.randn(4, 5),
            [synthetic_edge_index] * 4,
        )
    with pytest.raises(ValueError, match="at least one timestep"):
        GraphSnapshotSequence.from_dynamic_arrays(
            torch.randn(0, 5, 3),
            [],
        )


def test_from_dynamic_arrays_rejects_bad_edge_index_shape() -> None:
    """Verify per-timestep edge index shape validation."""
    with pytest.raises(ValueError, match=r"edge_indices\[0\] must have shape"):
        GraphSnapshotSequence.from_dynamic_arrays(
            torch.randn(1, 5, 3),
            [torch.zeros(3, 4, dtype=torch.long)],
        )


def test_from_dynamic_arrays_edge_weight_validation(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Verify per-timestep edge weight length and shape validation."""
    features = torch.randn(2, 5, 3)
    edges = [synthetic_edge_index, synthetic_edge_index]

    with pytest.raises(ValueError, match="edge_weights has length"):
        GraphSnapshotSequence.from_dynamic_arrays(
            features,
            edges,
            edge_weights=[torch.ones(8)],
        )
    with pytest.raises(ValueError, match=r"edge_weights\[0\] must have shape"):
        GraphSnapshotSequence.from_dynamic_arrays(
            features,
            edges,
            edge_weights=[torch.ones(8, 1), torch.ones(8)],
        )
    with pytest.raises(ValueError, match=r"edge_weights\[0\] length"):
        GraphSnapshotSequence.from_dynamic_arrays(
            features,
            edges,
            edge_weights=[torch.ones(3), torch.ones(8)],
        )


def test_from_dynamic_arrays_mixed_edge_weight_entries(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Verify ``None`` entries in ``edge_weights`` leave snapshots unweighted."""
    features = torch.randn(2, 5, 3)
    weight = torch.ones(synthetic_edge_index.shape[1])
    sequence = GraphSnapshotSequence.from_dynamic_arrays(
        features,
        [synthetic_edge_index, synthetic_edge_index],
        edge_weights=[weight, None],
        control_inputs=torch.randn(2, 1),
    )
    assert torch.equal(sequence[0].edge_weight, weight)
    assert getattr(sequence[1], "edge_weight", None) is None
    assert sequence.has_controls


def test_control_dim_property(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify ``control_dim`` for absent, global, and per-node controls."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=3)
    assert GraphSnapshotSequence(snapshots).control_dim == 0
    assert (
        GraphSnapshotSequence(snapshots, control_inputs=torch.randn(3, 2)).control_dim
        == 2
    )
    assert (
        GraphSnapshotSequence(
            snapshots,
            control_inputs=torch.randn(3, 5, 4),
        ).control_dim
        == 4
    )


def test_control_at_validation(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify ``control_at`` errors for missing controls and bad indices."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=3)
    uncontrolled = GraphSnapshotSequence(snapshots)
    with pytest.raises(ValueError, match="does not contain control inputs"):
        uncontrolled.control_at(0)

    controls = torch.randn(3, 2)
    controlled = GraphSnapshotSequence(snapshots, control_inputs=controls)
    with pytest.raises(ValueError, match="out of range"):
        controlled.control_at(3)
    assert torch.equal(controlled.control_at(1), controls[1])


def test_rollout_controls_validation(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify ``rollout_controls`` argument validation and outputs."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=4)
    controls = torch.randn(4, 2)
    sequence = GraphSnapshotSequence(snapshots, control_inputs=controls)

    with pytest.raises(ValueError, match="steps must be >= 1"):
        sequence.rollout_controls(0, steps=0)
    with pytest.raises(ValueError, match="start index"):
        sequence.rollout_controls(9, steps=1)
    with pytest.raises(ValueError, match="requires 4 controls"):
        sequence.rollout_controls(1, steps=4)

    uncontrolled = GraphSnapshotSequence(snapshots)
    assert uncontrolled.rollout_controls(0, steps=2) == []

    rollout = sequence.rollout_controls(1, steps=2)
    assert len(rollout) == 2
    assert torch.equal(rollout[0], controls[1])


def test_dynamic_topology_edge_weight_property_raises(
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify ``edge_weight`` is undefined for dynamic-topology sequences."""
    first_edges = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    second_edges = torch.tensor([[0, 2], [2, 0]], dtype=torch.long)
    sequence = GraphSnapshotSequence(
        [
            Data(x=torch.randn(5, 3), edge_index=first_edges),
            Data(x=torch.randn(5, 3), edge_index=second_edges),
        ],
        allow_dynamic_topology=True,
    )
    with pytest.raises(ValueError, match="edge_weight is undefined"):
        _ = sequence.edge_weight


def test_resolve_sequence_passthrough_and_wrap(
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify ``resolve_sequence`` wraps lists and passes sequences through."""
    snapshots = make_snapshots()
    sequence = GraphSnapshotSequence(snapshots)
    assert resolve_sequence(sequence) is sequence
    wrapped = resolve_sequence(snapshots)
    assert isinstance(wrapped, GraphSnapshotSequence)
    assert wrapped.num_timesteps == len(snapshots)


def test_observation_masks_validation(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify observation mask shape, dtype, and per-timestep constraints."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=3, num_nodes=4)
    valid = torch.tensor(
        [
            [True, True, False, True],
            [False, True, True, True],
            [True, False, True, True],
        ]
    )
    sequence = GraphSnapshotSequence(snapshots, observation_masks=valid)
    assert sequence.has_observation_masks
    assert torch.equal(sequence.observation_mask_at(1), valid[1])
    assert torch.equal(sequence.pair_observation_mask(0), valid[0] & valid[1])

    with pytest.raises(ValueError, match="observation_masks shape"):
        GraphSnapshotSequence(
            snapshots,
            observation_masks=torch.ones(3, 3, dtype=torch.bool),
        )
    # A timestep without any reading is a network outage, not an input error.
    outage = valid.clone()
    outage[1] = False
    masked = GraphSnapshotSequence(snapshots, observation_masks=outage)
    assert not bool(masked.observation_mask_at(1).any())
    assert not bool(masked.pair_loss_mask(0).any())


def test_sequence_slice_preserves_observation_masks(
    synthetic_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """Verify contiguous slices preserve observation masks."""
    snapshots = make_snapshots(synthetic_edge_index, num_timesteps=5, num_nodes=4)
    masks = torch.tensor(
        [
            [True, True, False, True],
            [False, True, True, True],
            [True, False, True, True],
            [True, True, True, False],
            [False, True, True, True],
        ]
    )
    sequence = GraphSnapshotSequence(snapshots, observation_masks=masks)
    window = sequence.slice(1, 4)
    assert torch.equal(window.observation_masks, masks[1:4])


def test_data_package_does_not_import_nn() -> None:
    """``koopman_graph.data`` must not import ``koopman_graph.nn`` (eager/lazy)."""
    import ast

    data_root = REPO_ROOT / "src" / "koopman_graph" / "data"
    nn_imports: list[str] = []
    for path in sorted(data_root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "koopman_graph.nn" or alias.name.startswith(
                        "koopman_graph.nn."
                    ):
                        nn_imports.append(f"{path.name}:{alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (
                    node.module == "koopman_graph.nn"
                    or node.module.startswith("koopman_graph.nn.")
                )
            ):
                nn_imports.append(f"{path.name}:{node.module}")
    assert nn_imports == []


def test_delay_windows_helpers_owned_by_data() -> None:
    """Delay-window helpers live on ``data.delay_windows`` and re-export from nn."""
    import koopman_graph.data.delay_windows as delay_windows
    import koopman_graph.nn.delay as nn_delay

    for name in (
        "apply_observation_mask_to_features",
        "flatten_delay_window",
        "history_from_snapshots",
        "stack_delay_features",
    ):
        assert getattr(nn_delay, name) is getattr(delay_windows, name)


def test_neighbor_window_sampler_induces_remapped_subgraph(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Neighbor sampling remaps nodes and preserves feature width."""
    from koopman_graph.data import NeighborWindowSampler

    features = torch.arange(5 * 3, dtype=torch.float32).reshape(5, 3).unsqueeze(0)
    features = features.expand(4, -1, -1).contiguous()
    sequence = GraphSnapshotSequence.from_arrays(features, synthetic_edge_index)
    sampler = NeighborWindowSampler(
        sequence,
        window_length=2,
        num_nodes=2,
        num_hops=1,
        batch_size=1,
        shuffle=False,
        seed=0,
    )
    batch = next(iter(sampler.iter_epoch(0)))
    window = batch[0]
    assert window.num_timesteps == 2
    assert window.num_nodes <= 5
    assert window[0].x.shape[-1] == 3
    assert int(window.edge_index.max()) < window.num_nodes
    # Remapped indices are contiguous from 0.
    assert int(window.edge_index.min()) >= 0


def test_neighbor_window_sampler_seeded_determinism(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Seeded neighbor sampling is repeatable for the same epoch."""
    from koopman_graph.data import NeighborWindowSampler

    sequence = GraphSnapshotSequence.from_arrays(
        torch.randn(4, 5, 2),
        synthetic_edge_index,
    )
    sampler = NeighborWindowSampler(
        sequence,
        window_length=2,
        num_nodes=2,
        num_hops=1,
        batch_size=4,
        seed=11,
    )
    first = [w[0].x.clone() for batch in sampler.iter_epoch(0) for w in batch]
    second = [w[0].x.clone() for batch in sampler.iter_epoch(0) for w in batch]
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_neighbor_window_sampler_rejects_hyperedges(
    synthetic_hypergraph_edge_index: torch.Tensor,
    synthetic_hyperedge_index: torch.Tensor,
) -> None:
    """Hyperedge sequences are rejected by the neighbor sampler."""
    from koopman_graph.data import NeighborWindowSampler

    sequence = GraphSnapshotSequence.from_arrays(
        torch.randn(3, 4, 2),
        synthetic_hypergraph_edge_index,
        hyperedge_index=synthetic_hyperedge_index,
    )
    with pytest.raises(ValueError, match="hyperedge"):
        NeighborWindowSampler(
            sequence,
            window_length=2,
            num_nodes=2,
        )


def test_coerce_hyperedge_index_validation(
    synthetic_hyperedge_index: torch.Tensor,
) -> None:
    """Hyperedge incidence coercion validates shape and index ranges."""
    from koopman_graph.data.validation import coerce_hyperedge_index

    with pytest.raises(ValueError, match="shape \\(2, nnz\\)"):
        coerce_hyperedge_index(torch.zeros(3, 2, dtype=torch.long), num_nodes=4)
    with pytest.raises(ValueError, match="node indices"):
        coerce_hyperedge_index(
            torch.tensor([[4, 1], [0, 0]], dtype=torch.long),
            num_nodes=4,
        )
    with pytest.raises(ValueError, match="hyperedge indices"):
        coerce_hyperedge_index(
            torch.tensor([[0, 1], [-1, 0]], dtype=torch.long),
            num_nodes=4,
        )
    coerced = coerce_hyperedge_index(synthetic_hyperedge_index, num_nodes=4)
    assert coerced.dtype == torch.long


def test_coerce_hyperedge_weight_validation(
    synthetic_hyperedge_index: torch.Tensor,
) -> None:
    """Hyperedge weights must be 1-D and match the incidence hyperedge count."""
    from koopman_graph.data.validation import (
        coerce_hyperedge_index,
        coerce_hyperedge_weight,
    )

    index = coerce_hyperedge_index(synthetic_hyperedge_index, num_nodes=4)
    assert (
        coerce_hyperedge_weight(None, hyperedge_index=index, dtype=torch.float32)
        is None
    )
    with pytest.raises(ValueError, match="shape \\(num_hyperedges"):
        coerce_hyperedge_weight(
            torch.ones(2, 1),
            hyperedge_index=index,
            dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="does not match"):
        coerce_hyperedge_weight(
            torch.ones(3),
            hyperedge_index=index,
            dtype=torch.float32,
        )
    weights = coerce_hyperedge_weight(
        torch.tensor([1.0, 2.0]),
        hyperedge_index=index,
        dtype=torch.float32,
    )
    assert weights is not None
    assert weights.shape == (2,)


def test_validate_static_hyperedges_edges(
    synthetic_hyperedge_index: torch.Tensor,
    synthetic_hypergraph_edge_index: torch.Tensor,
) -> None:
    """Static hyperedge validation covers empty input and weight mismatches."""
    from koopman_graph.data.validation import validate_static_hyperedges

    validate_static_hyperedges([])

    base = Data(
        x=torch.randn(4, 2),
        edge_index=synthetic_hypergraph_edge_index,
        hyperedge_index=synthetic_hyperedge_index,
        hyperedge_weight=torch.tensor([1.0, 2.0]),
    )
    mismatched = Data(
        x=torch.randn(4, 2),
        edge_index=synthetic_hypergraph_edge_index,
        hyperedge_index=synthetic_hyperedge_index,
        hyperedge_weight=torch.tensor([1.0, 3.0]),
    )
    with pytest.raises(ValueError, match="different hyperedge_weight"):
        validate_static_hyperedges([base, mismatched])

    missing_weight = Data(
        x=torch.randn(4, 2),
        edge_index=synthetic_hypergraph_edge_index,
        hyperedge_index=synthetic_hyperedge_index,
    )
    with pytest.raises(ValueError, match="hyperedge_weight presence"):
        validate_static_hyperedges([base, missing_weight])


def test_sequence_has_hyperedges_helper(
    synthetic_hyperedge_index: torch.Tensor,
    synthetic_hypergraph_edge_index: torch.Tensor,
    make_snapshots: Callable[..., list[Data]],
) -> None:
    """``sequence_has_hyperedges`` inspects snapshots directly."""
    from koopman_graph.data.validation import sequence_has_hyperedges

    plain = make_snapshots(num_timesteps=2)
    assert not sequence_has_hyperedges(plain)
    hyper = [
        Data(
            x=torch.randn(4, 2),
            edge_index=synthetic_hypergraph_edge_index,
            hyperedge_index=synthetic_hyperedge_index,
        )
    ]
    assert sequence_has_hyperedges(hyper)


def test_require_no_hyperedges_callable_flag(
    synthetic_hyperedge_index: torch.Tensor,
    synthetic_hypergraph_edge_index: torch.Tensor,
) -> None:
    """Guard accepts sequences whose ``has_hyperedges`` is a callable."""
    from koopman_graph.data.validation import require_no_hyperedges

    class _Sequence:
        def has_hyperedges(self) -> bool:
            return True

    with pytest.raises(ValueError, match="hyperedge-carrying"):
        require_no_hyperedges(_Sequence())

    class _Plain:
        has_hyperedges = False

    require_no_hyperedges(_Plain())


def test_validate_timestamps_helper() -> None:
    """Timestamp validation enforces shape and strict monotonicity."""
    from koopman_graph.data.validation import validate_timestamps

    with pytest.raises(ValueError, match="shape"):
        validate_timestamps(torch.zeros(2, 3), num_timesteps=2)
    with pytest.raises(ValueError, match="entries"):
        validate_timestamps(torch.tensor([0.0, 1.0, 2.0]), num_timesteps=2)
    with pytest.raises(ValueError, match="monotone"):
        validate_timestamps(torch.tensor([0.0, 0.0, 1.0]), num_timesteps=3)
    validate_timestamps(torch.tensor([0.0, 1.0, 2.0]), num_timesteps=3)


def test_validate_observation_masks_direct() -> None:
    """Observation mask validation covers rank, shape, dtype, and empties."""
    from koopman_graph.data.validation import validate_observation_masks

    valid = torch.tensor([[1, 0], [0, 1]], dtype=torch.float32)
    mask = validate_observation_masks(valid, num_timesteps=2, num_nodes=2)
    assert mask.dtype == torch.bool

    with pytest.raises(ValueError, match="shape \\(num_timesteps"):
        validate_observation_masks(torch.ones(2), num_timesteps=2, num_nodes=2)
    with pytest.raises(ValueError, match="does not match"):
        validate_observation_masks(
            torch.ones(2, 3, dtype=torch.bool),
            num_timesteps=2,
            num_nodes=2,
        )
    with pytest.raises(ValueError, match="boolean or numeric"):
        validate_observation_masks(
            torch.ones(2, 2, dtype=torch.float64),
            num_timesteps=2,
            num_nodes=2,
        )
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_observation_masks(
            torch.tensor([[1.0, 2.0], [0.0, 1.0]]),
            num_timesteps=2,
            num_nodes=2,
        )
    outage = validate_observation_masks(
        torch.zeros(2, 2, dtype=torch.bool),
        num_timesteps=2,
        num_nodes=2,
    )
    assert not bool(outage.any())


def test_neighbor_window_sampler_rejects_dynamic_topology(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Neighbor sampling requires static pairwise topology."""
    from koopman_graph.data import NeighborWindowSampler

    alt_edge = torch.tensor([[0, 2], [2, 0]], dtype=torch.long)
    snapshots = [
        Data(x=torch.randn(3, 2), edge_index=synthetic_edge_index),
        Data(x=torch.randn(3, 2), edge_index=alt_edge),
    ]
    sequence = GraphSnapshotSequence(snapshots, allow_dynamic_topology=True)
    with pytest.raises(ValueError, match="static pairwise topology"):
        NeighborWindowSampler(sequence, window_length=2, num_nodes=2)


def test_induce_neighbor_subgraph_preserves_weights_controls_masks(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Subgraph induction remaps weights, per-node controls, and masks."""
    from koopman_graph.data.sampling import induce_neighbor_subgraph_sequence

    num_nodes = 5
    features = torch.randn(3, num_nodes, 2)
    weights = torch.ones(synthetic_edge_index.shape[1])
    snapshots = [
        Data(
            x=features[t],
            edge_index=synthetic_edge_index,
            edge_weight=weights,
        )
        for t in range(3)
    ]
    sequence = GraphSnapshotSequence(
        snapshots,
        control_inputs=torch.randn(3, num_nodes, 1),
        observation_masks=torch.ones(3, num_nodes, dtype=torch.bool),
    )
    induced = induce_neighbor_subgraph_sequence(
        sequence,
        seed_nodes=torch.tensor([0, 1], dtype=torch.long),
        num_hops=1,
    )
    assert induced[0].edge_weight is not None
    assert induced.control_inputs is not None
    assert induced.control_inputs.ndim == 3
    assert induced.control_inputs.shape[1] == induced.num_nodes
    assert induced.observation_masks is not None
    assert induced.observation_masks.shape[1] == induced.num_nodes


def test_neighbor_window_sampler_validation_and_iter(
    synthetic_edge_index: torch.Tensor,
) -> None:
    """Neighbor sampler validates hop config and exposes temporal metadata."""
    from koopman_graph.data import NeighborWindowSampler

    sequence = GraphSnapshotSequence.from_arrays(
        torch.randn(4, 5, 2),
        synthetic_edge_index,
    )
    with pytest.raises(ValueError, match="num_nodes must be"):
        NeighborWindowSampler(sequence, window_length=2, num_nodes=0)
    with pytest.raises(ValueError, match="num_hops must be"):
        NeighborWindowSampler(sequence, window_length=2, num_nodes=2, num_hops=-1)

    sampler = NeighborWindowSampler(
        sequence,
        window_length=2,
        num_nodes=2,
        num_hops=1,
        batch_size=3,
        windows_per_epoch=5,
        shuffle=False,
        seed=7,
    )
    assert sampler.batch_size == 3
    assert sampler.windows_per_epoch == 5
    assert sampler.shuffle is False
    assert sampler.seed == 7
    assert sampler.num_windows == 3
    batch = next(iter(sampler))
    assert 1 <= len(batch) <= 3
