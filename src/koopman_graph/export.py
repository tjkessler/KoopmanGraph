"""Export of a trained model for one fixed graph."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph import _linalg
from koopman_graph.graph_utils import snapshot_edge_weight
from koopman_graph.model import GraphKoopmanModel
from koopman_graph.model.validation import uses_hypergraph_modules
from koopman_graph.nn.predicted_topology import recursive_training_enabled
from koopman_graph.operators.stochastic import suspend_process_noise


class _FixedTopologyModule(nn.Module):
    """One prediction step on a fixed graph, in a form that can be exported.

    Parameters
    ----------
    model : GraphKoopmanModel
        Discrete model.
    edge_index : Tensor
        Edges.
    edge_weight : Tensor or None, optional
        Edge weights.
    """

    edge_weight: Tensor | None

    def __init__(
        self,
        model: GraphKoopmanModel,
        edge_index: Tensor,
        edge_weight: Tensor | None = None,
    ) -> None:
        """Store the model and the graph.

        Parameters
        ----------
        model : GraphKoopmanModel
            Discrete model.
        edge_index : Tensor
            Edges.
        edge_weight : Tensor or None, optional
            Edge weights.
        """
        super().__init__()
        self.model = model
        self.register_buffer("edge_index", edge_index.clone())
        self.register_buffer(
            "edge_weight", None if edge_weight is None else edge_weight.detach().clone()
        )

    def forward(self, x: Tensor) -> Tensor:
        """Predict the node features after one step.

        Parameters
        ----------
        x : Tensor
            Node features ``(N, F)``.

        Returns
        -------
        Tensor
            Predicted node features.
        """
        encoded = self.model.encoder(x, self.edge_index, self.edge_weight)
        # Like ``predict``, export the mean step of a stochastic operator.
        with suspend_process_noise(self.model.koopman):
            advanced = self.model.koopman.advance(
                encoded,
                edge_index=self.edge_index,
                edge_weight=self.edge_weight,
            )
        return self.model.decoder(advanced, self.edge_index, self.edge_weight)


def _reject_unsupported_export(model: GraphKoopmanModel) -> None:
    """Raise an error for models that cannot be exported.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model to check.

    Raises
    ------
    ValueError
        If the model has control inputs, delays, physics observables, continuous time,
        hyperedges, several edge types, learned or predicted edges, or an operator that
        depends on the state or on a parameter.
    """
    if int(getattr(model, "control_dim", 0) or 0) > 0:
        raise ValueError("export_inference_module refuses control_dim > 0")
    if getattr(model, "is_continuous", False):
        raise ValueError("export_inference_module refuses continuous dynamics")
    if int(getattr(model, "physics_dim", 0) or 0) > 0:
        raise ValueError("export_inference_module refuses physics observables")
    if getattr(model, "n_delays", 1) != 1:
        raise ValueError("export_inference_module requires n_delays=1")
    if getattr(model, "uses_hetero_koopman", False) or getattr(
        model, "uses_hypergraph_koopman", False
    ):
        raise ValueError("export_inference_module refuses hetero/hypergraph models")
    if uses_hypergraph_modules(model.encoder, model.decoder):
        raise ValueError(
            "export_inference_module refuses hypergraph encoders and decoders"
        )
    if getattr(model, "learns_pairwise_topology", False):
        raise ValueError("export_inference_module refuses adaptive topology")
    if recursive_training_enabled(model):
        raise ValueError(
            "export_inference_module keeps the edges of the snapshot, but this model "
            "predicts its edges at every step (graph_dynamics with "
            "recursive_training=True), so the export would not match predict"
        )
    kind = type(model.koopman).__name__
    if kind in {"SwitchedKoopmanOperator", "MixtureKoopmanOperator"}:
        raise ValueError("export_inference_module refuses switched/mixture operators")
    if kind == "KindGraphOperator":
        raise ValueError("export_inference_module refuses node_kinds and edge_kinds")
    if kind == "ParametricKoopmanOperator":
        raise ValueError(
            "export_inference_module refuses parametric interpolants K(mu)"
        )


def export_inference_module(
    model: GraphKoopmanModel,
    example_graph: Data,
) -> Callable[[Tensor], Tensor]:
    """Turn a model into a function from node features to the next node features.

    The graph becomes part of the function, so it takes the same number of nodes each
    time. The model is switched to evaluation mode. ``torch.export`` is tried first,
    then TorchScript. For a forecast of several steps, the function decodes and encodes
    again at every step, so results differ from
    :meth:`~koopman_graph.model.GraphKoopmanModel.predict`, which stays in latent space.

    Parameters
    ----------
    model : GraphKoopmanModel
        Trained discrete model without control inputs, delays, physics observables,
        hyperedges, several edge types, or edges that it predicts itself.
    example_graph : Data
        Snapshot that supplies the graph and the shape of ``x``.

    Returns
    -------
    callable
        Function from node features ``(N, F)`` to those one step later.

    Raises
    ------
    ValueError
        If the model cannot be exported, or the snapshot has no ``x`` or ``edge_index``.
    """
    _reject_unsupported_export(model)
    if example_graph.x is None or example_graph.edge_index is None:
        raise ValueError("example_graph requires x and edge_index")
    module = _FixedTopologyModule(
        model.eval(), example_graph.edge_index, snapshot_edge_weight(example_graph)
    )
    example = example_graph.x.detach()
    # Tracing refuses constants that carry gradients, such as matrices with a bound.
    with torch.no_grad():
        try:
            exported = torch.export.export(module, (example,))
            return exported.module()
        except Exception:
            scripted = torch.jit.trace(module, example)
            return scripted  # type: ignore[return-value]


def compress_operator_svd(matrix: Tensor, rank: int) -> Tensor:
    """Approximate a matrix by one of lower rank.

    Parameters
    ----------
    matrix : Tensor
        Matrix ``K``, for example the operator of a model.
    rank : int
        Number of singular values to keep.

    Returns
    -------
    Tensor
        The best approximation of this rank, with the same shape.

    Raises
    ------
    ValueError
        If ``rank < 1``.
    """
    if rank < 1:
        raise ValueError(f"rank must be positive, got {rank}")
    u, s, vh = _linalg.svd(matrix)
    k = min(int(rank), int(s.shape[0]))
    return (u[:, :k] * s[:k]) @ vh[:k]


def export_onnx(
    module: nn.Module,
    example: Tensor,
    path: str,
) -> str:
    """Write a module to an ONNX file (``export`` extra).

    Compare the output of the file with the module before you rely on it: the tests of
    this package do not run ONNX files.

    Parameters
    ----------
    module : nn.Module
        Module from :func:`export_inference_module`, or another one that can be traced.
    example : Tensor
        Example input, usually node features.
    path : str
        File to write, ending in ``.onnx``.

    Returns
    -------
    str
        The path.

    Raises
    ------
    ImportError
        If the ONNX exporter of PyTorch cannot be imported.
    torch.onnx.OnnxExporterError
        If the ``onnx`` package is not installed.
    """
    try:
        import torch.onnx
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "ONNX export requires torch.onnx; install with: "
            "pip install 'koopman-graph[export]'"
        ) from exc
    if not isinstance(module, torch.jit.ScriptModule):
        # The exporter switches modes, which modules from ``torch.export`` refuse.
        with torch.no_grad():
            module = torch.jit.trace(module, example)
    torch.onnx.export(module, example, path, dynamo=False)
    return path
