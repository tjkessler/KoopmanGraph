"""Checks of modules, sequences, and controls before training and forecasting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.data import (
    HeteroGraphSnapshotSequence,
    SnapshotSequence,
)
from koopman_graph.data.validation import require_no_hyperedges
from koopman_graph.nn import (
    CellComplexGNNDecoder,
    CellComplexGNNEncoder,
    HypergraphDecoder,
    HypergraphEncoder,
    RelGraphDecoder,
    RelGraphEncoder,
    SheafGNNDecoder,
    SheafGNNEncoder,
    SimplicialDecoder,
    SimplicialEncoder,
)
from koopman_graph.training import (
    EarlyStoppingMonitor,
    TrainingInput,
    ValidationInput,
    resolve_early_stopping_monitor,
    resolve_training_sequences,
    resolve_validation_sequences,
)


def uses_relgraph_modules(encoder: nn.Module, decoder: nn.Module) -> bool:
    """Return whether the encoder and decoder are both relational.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.
    decoder : nn.Module
        Decoder of the model.

    Returns
    -------
    bool
        ``True`` for a ``RelGraphEncoder`` with a ``RelGraphDecoder``.

    Raises
    ------
    ValueError
        If only one of them is relational, or if they differ in ``num_relations`` or
        ``normalization``.
    """
    enc_rel = isinstance(encoder, RelGraphEncoder)
    dec_rel = isinstance(decoder, RelGraphDecoder)
    if enc_rel != dec_rel:
        msg = (
            "RelGraphEncoder and RelGraphDecoder must be used together "
            f"(got encoder={type(encoder).__name__}, "
            f"decoder={type(decoder).__name__})"
        )
        raise ValueError(msg)
    if not (enc_rel and dec_rel):
        return False
    if encoder.num_relations != decoder.num_relations:
        msg = (
            "RelGraphEncoder.num_relations "
            f"({encoder.num_relations}) must match "
            f"RelGraphDecoder.num_relations ({decoder.num_relations})"
        )
        raise ValueError(msg)
    if encoder.normalization != decoder.normalization:
        msg = (
            "RelGraphEncoder.normalization "
            f"({encoder.normalization!r}) must match "
            f"RelGraphDecoder.normalization ({decoder.normalization!r})"
        )
        raise ValueError(msg)
    return True


def uses_hypergraph_modules(encoder: nn.Module, decoder: nn.Module) -> bool:
    """Return whether the encoder and decoder both use hyperedges.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.
    decoder : nn.Module
        Decoder of the model.

    Returns
    -------
    bool
        ``True`` for a ``HypergraphEncoder`` with a ``HypergraphDecoder``.

    Raises
    ------
    ValueError
        If only one of them uses hyperedges.
    """
    enc_hyper = isinstance(encoder, HypergraphEncoder)
    dec_hyper = isinstance(decoder, HypergraphDecoder)
    if enc_hyper != dec_hyper:
        msg = (
            "HypergraphEncoder and HypergraphDecoder must be used together "
            f"(got encoder={type(encoder).__name__}, "
            f"decoder={type(decoder).__name__})"
        )
        raise ValueError(msg)
    return enc_hyper and dec_hyper


def uses_simplicial_modules(encoder: nn.Module, decoder: nn.Module) -> bool:
    """Return whether the encoder and decoder are both simplicial.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.
    decoder : nn.Module
        Decoder of the model.

    Returns
    -------
    bool
        ``True`` for a ``SimplicialEncoder`` with a ``SimplicialDecoder``.

    Raises
    ------
    ValueError
        If only one of them is simplicial.
    """
    enc_sim = isinstance(encoder, SimplicialEncoder)
    dec_sim = isinstance(decoder, SimplicialDecoder)
    if enc_sim != dec_sim:
        msg = (
            "SimplicialEncoder and SimplicialDecoder must be used together "
            f"(got encoder={type(encoder).__name__}, "
            f"decoder={type(decoder).__name__})"
        )
        raise ValueError(msg)
    return enc_sim and dec_sim


def uses_sheaf_modules(encoder: nn.Module, decoder: nn.Module) -> bool:
    """Return whether the encoder and decoder are both sheaf networks.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.
    decoder : nn.Module
        Decoder of the model.

    Returns
    -------
    bool
        ``True`` for a ``SheafGNNEncoder`` with a ``SheafGNNDecoder``.

    Raises
    ------
    ValueError
        If only one of them is a sheaf network.
    """
    enc_sheaf = isinstance(encoder, SheafGNNEncoder)
    dec_sheaf = isinstance(decoder, SheafGNNDecoder)
    if enc_sheaf != dec_sheaf:
        msg = (
            "SheafGNNEncoder and SheafGNNDecoder must be used together "
            f"(got encoder={type(encoder).__name__}, "
            f"decoder={type(decoder).__name__})"
        )
        raise ValueError(msg)
    return enc_sheaf and dec_sheaf


def uses_cell_complex_modules(encoder: nn.Module, decoder: nn.Module) -> bool:
    """Return whether the encoder and decoder both use cell complexes.

    Parameters
    ----------
    encoder : nn.Module
        Encoder of the model.
    decoder : nn.Module
        Decoder of the model.

    Returns
    -------
    bool
        ``True`` for a ``CellComplexGNNEncoder`` with a ``CellComplexGNNDecoder``.

    Raises
    ------
    ValueError
        If only one of them uses cell complexes.
    """
    enc_cell = isinstance(encoder, CellComplexGNNEncoder)
    dec_cell = isinstance(decoder, CellComplexGNNDecoder)
    if enc_cell != dec_cell:
        msg = (
            "CellComplexGNNEncoder and CellComplexGNNDecoder must be used "
            "together "
            f"(got encoder={type(encoder).__name__}, "
            f"decoder={type(decoder).__name__})"
        )
        raise ValueError(msg)
    return enc_cell and dec_cell


def validate_sequence_hyperedges(
    sequence: SnapshotSequence,
    *,
    allow_hyperedges: bool,
) -> None:
    """Check that a sequence has hyperedges exactly when the model needs them.

    Parameters
    ----------
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training or validation trajectory.
    allow_hyperedges : bool
        ``True`` requires hyperedges on the snapshots, ``False`` refuses them.
        Heterogeneous sequences have none.

    Raises
    ------
    ValueError
        If hyperedges are missing or not expected.
    """
    if isinstance(sequence, HeteroGraphSnapshotSequence):
        if allow_hyperedges:
            msg = (
                "HypergraphEncoder / HypergraphDecoder require a homogeneous "
                "hyperedge-carrying GraphSnapshotSequence, not "
                "HeteroGraphSnapshotSequence"
            )
            raise ValueError(msg)
        return
    if allow_hyperedges:
        if not sequence.has_hyperedges:
            msg = (
                "HypergraphEncoder / HypergraphDecoder require a "
                "hyperedge-carrying GraphSnapshotSequence "
                "(set hyperedge_index on each snapshot)"
            )
            raise ValueError(msg)
        return
    require_no_hyperedges(sequence)


@dataclass(frozen=True, slots=True)
class PreparedFitInputs:
    """Checked input of ``fit``.

    Attributes
    ----------
    train_sequences : list of SnapshotSequence
        Training trajectories.
    val_sequences : list of SnapshotSequence or None
        Validation trajectories.
    early_stopping_monitor : {"train", "val"}
        Loss that early stopping watches.
    """

    train_sequences: list[SnapshotSequence]
    val_sequences: list[SnapshotSequence] | None
    early_stopping_monitor: Literal["train", "val"]


def as_data(
    x_or_data: Tensor | Data,
    edge_index: Tensor,
    edge_weight: Tensor | None,
) -> Data:
    """Return a ``Data`` object, building one from tensors if needed.

    Parameters
    ----------
    x_or_data : Tensor or Data
        Snapshot or node features.
    edge_index : Tensor
        Edges with shape ``(2, num_edges)``. Ignored if ``x_or_data`` is ``Data``.
    edge_weight : Tensor or None
        Edge weights with shape ``(num_edges,)``. Ignored if ``x_or_data`` is ``Data``.

    Returns
    -------
    Data
        The snapshot. ``Data`` is returned as it is.
    """
    if isinstance(x_or_data, Data):
        return x_or_data
    data = Data(x=x_or_data, edge_index=edge_index)
    if edge_weight is not None:
        data.edge_weight = edge_weight
    return data


def validate_controls(
    *,
    control_dim: int,
    controls: Sequence[Tensor] | None,
    steps: int,
) -> None:
    """Check that controls match the model and the number of steps.

    Parameters
    ----------
    control_dim : int
        Number of control inputs of the model.
    controls : sequence of Tensor or None
        One control input per step.
    steps : int
        Number of steps.

    Raises
    ------
    ValueError
        If controls are missing, do not match ``steps``, or are given to a model without
        control.
    """
    if control_dim == 0:
        if controls is not None:
            msg = "controls provided to an uncontrolled model"
            raise ValueError(msg)
        return
    if controls is None:
        msg = "controls are required when control_dim > 0"
        raise ValueError(msg)
    if len(controls) != steps:
        msg = f"expected {steps} control inputs for rollout, got {len(controls)}"
        raise ValueError(msg)


def validate_sequence_controls(
    *,
    control_dim: int,
    sequence: SnapshotSequence,
) -> None:
    """Check that the controls of a sequence match the model.

    Parameters
    ----------
    control_dim : int
        Number of control inputs of the model.
    sequence : GraphSnapshotSequence or HeteroGraphSnapshotSequence
        Training or validation trajectory.

    Raises
    ------
    ValueError
        If controls are missing, unexpected, or of another width.
    """
    if control_dim == 0:
        if sequence.has_controls:
            msg = "sequence contains control inputs but model control_dim is 0"
            raise ValueError(msg)
        return
    if not sequence.has_controls:
        msg = "controlled model requires sequences with control inputs"
        raise ValueError(msg)
    if sequence.control_dim != control_dim:
        msg = (
            f"sequence control_dim ({sequence.control_dim}) must match "
            f"model control_dim ({control_dim})"
        )
        raise ValueError(msg)


def prepare_fit_inputs(
    *,
    control_dim: int,
    data_sequence: TrainingInput,
    validation_sequence: ValidationInput = None,
    epochs: int = 100,
    early_stopping_patience: int | None = None,
    early_stopping_monitor: EarlyStoppingMonitor = "auto",
    allow_hyperedges: bool = False,
) -> PreparedFitInputs:
    """Check the arguments of ``fit`` and resolve the trajectories.

    Parameters
    ----------
    control_dim : int
        Number of control inputs of the model.
    data_sequence : TrainingInput
        Training data as passed to :meth:`~koopman_graph.model.GraphKoopmanModel.fit`.
    validation_sequence : ValidationInput, optional
        Held-out data.
    epochs : int, optional
        Number of epochs, at least 1.
    early_stopping_patience : int or None, optional
        Epochs without improvement before stopping, at least 1.
    early_stopping_monitor : {"auto", "train", "val"}, optional
        Loss to watch. Default is ``"auto"``.
    allow_hyperedges : bool, optional
        ``True`` requires hyperedges on the snapshots, ``False`` (default) refuses them.

    Returns
    -------
    PreparedFitInputs
        Trajectories, and the loss that early stopping watches.

    Raises
    ------
    ValueError
        If ``epochs`` or the patience is below 1, controls or hyperedges do not match
        the model, a trajectory has fewer than two snapshots, the validation data have
        another number of trajectories, or ``early_stopping_monitor="val"`` comes
        without validation data.
    """
    if epochs < 1:
        msg = f"epochs must be >= 1, got {epochs}"
        raise ValueError(msg)
    if early_stopping_patience is not None and early_stopping_patience < 1:
        msg = (
            f"early_stopping_patience must be >= 1 when set, "
            f"got {early_stopping_patience}"
        )
        raise ValueError(msg)

    train_sequences = resolve_training_sequences(data_sequence)
    for sequence in train_sequences:
        validate_sequence_controls(
            control_dim=control_dim,
            sequence=sequence,
        )
        validate_sequence_hyperedges(
            sequence,
            allow_hyperedges=allow_hyperedges,
        )
        if sequence.num_timesteps < 2:
            msg = "data_sequence must contain at least 2 snapshots for training"
            raise ValueError(msg)

    val_sequences = resolve_validation_sequences(
        validation_sequence,
        num_training_sequences=len(train_sequences),
    )
    if val_sequences is not None:
        for sequence in val_sequences:
            validate_sequence_controls(
                control_dim=control_dim,
                sequence=sequence,
            )
            validate_sequence_hyperedges(
                sequence,
                allow_hyperedges=allow_hyperedges,
            )
            if sequence.num_timesteps < 2:
                msg = (
                    "validation_sequence must contain at least 2 snapshots "
                    "for validation"
                )
                raise ValueError(msg)

    monitor = resolve_early_stopping_monitor(
        early_stopping_monitor,
        has_validation=val_sequences is not None,
    )
    return PreparedFitInputs(
        train_sequences=train_sequences,
        val_sequences=val_sequences,
        early_stopping_monitor=monitor,
    )
