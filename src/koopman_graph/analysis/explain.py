"""Which nodes, edges, and features a trained model relies on.

:func:`~koopman_graph.analysis.explain_representation` returns masks over nodes, edges,
and features, computed with GNNExplainer or integrated gradients. The masks are
interpretive and non-causal: a high value means that the model output depends on that
input, not that the input drives the real system.

Two related tools answer other questions.
:class:`~koopman_graph.analysis.ModeEnergyAttribution` says which node types and
relations carry a Koopman mode, and ResDMD (:func:`~koopman_graph.analysis.resdmd`) says
how accurate an eigenvalue is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from torch import Tensor, nn
from torch_geometric.data import Data, HeteroData

from koopman_graph._evaluation import evaluation_mode
from koopman_graph.graph_utils import snapshot_edge_weight
from koopman_graph.operators.stochastic import suspend_process_noise
from koopman_graph.training.device import inputs_to_device

if TYPE_CHECKING:
    from koopman_graph.model import GraphKoopmanModel

ExplanationTarget = Literal["latent", "one_step_forecast", "reconstruction"]
ExplanationAlgorithm = Literal["gnn_explainer", "integrated_gradients"]

_SUPPORTED_TARGETS: frozenset[str] = frozenset(
    {"latent", "one_step_forecast", "reconstruction"}
)
_EXPLAIN_INSTALL_HINT = 'pip install "koopman-graph[explain]"'


@dataclass(frozen=True)
class RepresentationExplanation:
    """Node, edge, and feature masks for one model output.

    The masks are interpretive and non-causal: they rank inputs by their effect on the
    model output under ``algorithm``. They do not measure the accuracy of modes (use
    ResDMD, :func:`~koopman_graph.analysis.resdmd`) or split mode energy over node types
    (use :class:`~koopman_graph.analysis.ModeEnergyAttribution`).

    Attributes
    ----------
    target : {"latent", "one_step_forecast", "reconstruction"}
        Model output that was explained.
    node_mask : Tensor or None
        Mask over nodes. Shape ``(num_nodes, 1)`` for GNNExplainer and ``(num_nodes,
        num_features)`` for integrated gradients.
    edge_mask : Tensor or None
        Mask over edges with shape ``(num_edges,)``. ``None`` for integrated gradients.
    feature_mask : Tensor or None
        Mask over features. For integrated gradients it is the same tensor as
        ``node_mask``. ``None`` for GNNExplainer.
    algorithm : str
        ``"gnn_explainer"`` or ``"integrated_gradients"``.
    index : int or None
        Node whose output was explained, or ``None`` for all nodes.
    """

    target: ExplanationTarget
    node_mask: Tensor | None
    edge_mask: Tensor | None
    feature_mask: Tensor | None
    algorithm: str
    index: int | None


class _HomogeneousExplainModule(nn.Module):
    """Expose one model output as ``forward(x, edge_index)`` for PyG explainers."""

    def __init__(
        self,
        model: GraphKoopmanModel,
        *,
        target: ExplanationTarget,
        edge_weight: Tensor | None = None,
        reduce_to_node_scalar: bool = False,
    ) -> None:
        """Store the model and the output to explain.

        Parameters
        ----------
        model : GraphKoopmanModel
            Model to explain, on a graph with one node type.
        target : {"latent", "one_step_forecast", "reconstruction"}
            Output returned by :meth:`forward`.
        edge_weight : Tensor or None, optional
            Weights of the edges passed to :meth:`forward`.
        reduce_to_node_scalar : bool, optional
            Sum over the last feature axis, because integrated gradients needs one
            scalar per node. Default is ``False``.
        """
        super().__init__()
        self.model = model
        self.target = target
        self.edge_weight = edge_weight
        self.reduce_to_node_scalar = reduce_to_node_scalar

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Return the selected output for one snapshot.

        Parameters
        ----------
        x : Tensor
            Node features, shape ``(num_nodes, num_features)``.
        edge_index : Tensor
            Edges, shape ``(2, num_edges)``.

        Returns
        -------
        Tensor
            Latent state, reconstruction, or one-step forecast, summed to one value per
            node when requested.

        Raises
        ------
        TypeError
            If the one-step forecast is explained and the model does not return a single
            tensor.
        """
        data = Data(x=x, edge_index=edge_index, edge_weight=self.edge_weight)
        if self.target == "latent":
            out = self.model.encode(data)
        elif self.target == "reconstruction":
            latent = self.model.encode(data)
            out = self.model.decoder(latent, edge_index, self.edge_weight)
        else:
            # one_step_forecast: encode → advance → decode
            decoded = self.model(data)
            if not isinstance(decoded, Tensor):
                msg = (
                    "one_step_forecast explanation requires a tensor decode; "
                    f"got {type(decoded).__name__}"
                )
                raise TypeError(msg)
            out = decoded
        if self.reduce_to_node_scalar:
            # Integrated gradients needs one scalar per node.
            return out.sum(dim=-1, keepdim=True)
        return out


def _reject_unsupported_model(model: GraphKoopmanModel) -> None:
    """Raise ``ValueError`` when the model type cannot be explained.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model to check.

    Raises
    ------
    ValueError
        If the model uses node or relation types, hyperedges, or learned topology.
    """
    if model.uses_hetero_koopman or model._uses_relgraph_encode():
        raise ValueError(
            "explain_representation needs a graph with one node type and one edge "
            "type; it does not support RelGraph or hetero_graph models"
        )
    if model.uses_hypergraph_koopman or model._uses_hypergraph_encode():
        raise ValueError(
            "explain_representation does not support hypergraph encoders or operators"
        )
    if model.learns_pairwise_topology or model.adaptive_topology is not None:
        raise ValueError(
            "explain_representation does not support models that learn their edges"
        )


def _reject_unsupported_data(data: Data | HeteroData) -> Data:
    """Check that ``data`` is a :class:`~torch_geometric.data.Data` snapshot.

    Parameters
    ----------
    data : Data or HeteroData
        Snapshot to check.

    Returns
    -------
    Data
        The same object.

    Raises
    ------
    TypeError
        If ``data`` is not a ``Data`` object.
    ValueError
        If ``data`` has no ``x`` or ``edge_index``.
    """
    if isinstance(data, HeteroData):
        raise TypeError(
            "explain_representation requires torch_geometric.data.Data; "
            "HeteroData is not supported"
        )
    if not isinstance(data, Data):
        raise TypeError(
            "explain_representation requires torch_geometric.data.Data, "
            f"got {type(data).__name__}"
        )
    if data.x is None or data.edge_index is None:
        raise ValueError("explain_representation requires Data.x and Data.edge_index")
    return data


def _run_gnn_explainer(
    model: GraphKoopmanModel,
    data: Data,
    *,
    target: ExplanationTarget,
    index: int | None,
    epochs: int,
    lr: float,
) -> RepresentationExplanation:
    """Compute node and edge masks with :class:`~torch_geometric.explain.GNNExplainer`.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model to explain.
    data : Data
        Snapshot with ``x`` and ``edge_index``.
    target : {"latent", "one_step_forecast", "reconstruction"}
        Quantity to attribute.
    index : int or None
        Node whose output is explained, or ``None`` for all nodes.
    epochs : int
        Optimization steps for the masks, at least 1.
    lr : float
        Learning rate for the masks, greater than 0.

    Returns
    -------
    RepresentationExplanation
        Node and edge masks.

    Raises
    ------
    ValueError
        If ``epochs`` is below 1, or ``lr`` is not positive.
    """
    from torch_geometric.explain import Explainer, GNNExplainer
    from torch_geometric.explain.config import ModelConfig

    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if lr <= 0:
        raise ValueError(f"lr must be > 0, got {lr}")

    wrapper = _HomogeneousExplainModule(
        model, target=target, edge_weight=snapshot_edge_weight(data)
    )
    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(epochs=epochs, lr=lr),
        explanation_type="model",
        model_config=ModelConfig(
            mode="regression",
            task_level="node",
            return_type="raw",
        ),
        node_mask_type="object",
        edge_mask_type="object",
    )
    explanation = explainer(
        data.x,
        data.edge_index,
        index=index,
    )
    feature_mask = getattr(explanation, "feature_mask", None)
    return RepresentationExplanation(
        target=target,
        node_mask=explanation.node_mask,
        edge_mask=explanation.edge_mask,
        feature_mask=feature_mask if isinstance(feature_mask, Tensor) else None,
        algorithm="gnn_explainer",
        index=index,
    )


def _import_captum_stack() -> tuple[type, type, type]:
    """Import Captum and the PyG classes that use it.

    Returns
    -------
    CaptumExplainer, Explainer, ModelConfig
        Classes needed for integrated gradients.

    Raises
    ------
    ImportError
        If Captum is not installed.
    """
    try:
        import captum  # noqa: F401
        from torch_geometric.explain import CaptumExplainer, Explainer
        from torch_geometric.explain.config import ModelConfig
    except ImportError as exc:
        msg = (
            "algorithm='integrated_gradients' requires Captum; "
            f"install with: {_EXPLAIN_INSTALL_HINT}"
        )
        raise ImportError(msg) from exc
    return CaptumExplainer, Explainer, ModelConfig


def _run_integrated_gradients(
    model: GraphKoopmanModel,
    data: Data,
    *,
    target: ExplanationTarget,
    index: int | None,
) -> RepresentationExplanation:
    """Compute node-feature masks with Captum's ``IntegratedGradients``.

    Parameters
    ----------
    model : GraphKoopmanModel
        Model to explain.
    data : Data
        Snapshot with ``x`` and ``edge_index``.
    target : {"latent", "one_step_forecast", "reconstruction"}
        Quantity to attribute.
    index : int or None
        Node whose output is explained. ``None`` means node ``0``.

    Returns
    -------
    RepresentationExplanation
        Node and feature masks.

    Raises
    ------
    ValueError
        If ``index`` is negative.
    """
    captum_explainer_cls, explainer_cls, model_config_cls = _import_captum_stack()

    node_index = 0 if index is None else int(index)
    if node_index < 0:
        raise ValueError(f"index must be >= 0, got {node_index}")

    wrapper = _HomogeneousExplainModule(
        model,
        target=target,
        edge_weight=snapshot_edge_weight(data),
        reduce_to_node_scalar=True,
    )
    explainer = explainer_cls(
        model=wrapper,
        algorithm=captum_explainer_cls("IntegratedGradients"),
        explanation_type="model",
        model_config=model_config_cls(
            mode="regression",
            task_level="node",
            return_type="raw",
        ),
        node_mask_type="attributes",
        edge_mask_type=None,
    )
    explanation = explainer(
        data.x,
        data.edge_index,
        index=node_index,
    )
    node_mask = explanation.node_mask
    feature_mask = node_mask if isinstance(node_mask, Tensor) else None
    edge_mask = getattr(explanation, "edge_mask", None)
    if edge_mask is not None and not isinstance(edge_mask, Tensor):
        edge_mask = None
    return RepresentationExplanation(
        target=target,
        node_mask=node_mask if isinstance(node_mask, Tensor) else None,
        edge_mask=edge_mask,
        feature_mask=feature_mask,
        algorithm="integrated_gradients",
        index=node_index,
    )


def explain_representation(
    model: GraphKoopmanModel,
    data: Data | HeteroData,
    *,
    target: ExplanationTarget = "one_step_forecast",
    algorithm: ExplanationAlgorithm = "gnn_explainer",
    index: int | None = None,
    epochs: int = 50,
    lr: float = 0.01,
) -> RepresentationExplanation:
    """Find which nodes, edges, and features a model output depends on.

    The masks are interpretive and non-causal: they describe the trained model, not the
    system it models. For the energy of modes per node type see
    :class:`~koopman_graph.analysis.ModeEnergyAttribution`; for the accuracy of
    eigenvalues see ResDMD (:func:`~koopman_graph.analysis.resdmd`).

    The explained forward pass uses ``data.x``, ``data.edge_index``, and
    ``data.edge_weight``, without dropout or process noise. The model is unchanged
    afterwards.

    Parameters
    ----------
    model : GraphKoopmanModel
        Trained model on a graph with one node type and fixed topology.
    data : Data
        Snapshot with ``x`` and ``edge_index``. For a delay model, ``x`` holds the
        stacked delays.
    target : {"latent", "one_step_forecast", "reconstruction"}, optional
        Output to explain. ``"latent"`` is the encoder output, ``"one_step_forecast"``
        (default) is encode, advance, decode, and ``"reconstruction"`` is encode,
        decode. The forecast is not available for models with control inputs.
    algorithm : {"gnn_explainer", "integrated_gradients"}, optional
        ``"gnn_explainer"`` (default) optimizes node and edge masks.
        ``"integrated_gradients"`` attributes the output to node features and needs
        ``pip install "koopman-graph[explain]"``.
    index : int or None, optional
        Node whose output is explained. ``None`` explains all nodes with GNNExplainer
        and node ``0`` with integrated gradients.
    epochs : int, optional
        Optimization steps for the GNNExplainer masks. Default is ``50``.
    lr : float, optional
        Learning rate for the GNNExplainer masks. Default is ``0.01``.

    Returns
    -------
    RepresentationExplanation
        Masks and the settings that produced them.

    Raises
    ------
    TypeError
        If ``data`` is not a :class:`~torch_geometric.data.Data` object.
    ValueError
        If the model has several node or edge types, hyperedges, or learned edges, if
        ``data`` has no ``x`` or ``edge_index``, if ``target``, ``algorithm``,
        ``epochs``, or ``lr`` is invalid, or if ``index`` is negative with integrated
        gradients.
    IndexError
        If ``index`` is not a node of ``data``.
    ImportError
        If ``algorithm="integrated_gradients"`` and Captum is not installed.
    """
    if target not in _SUPPORTED_TARGETS:
        allowed = ", ".join(sorted(_SUPPORTED_TARGETS))
        raise ValueError(f"Unsupported target {target!r}; allowed: {allowed}")
    if algorithm not in {"gnn_explainer", "integrated_gradients"}:
        raise ValueError(
            f"Unsupported algorithm {algorithm!r}; "
            "allowed: 'gnn_explainer', 'integrated_gradients'"
        )

    _reject_unsupported_model(model)
    snapshot = _reject_unsupported_data(data)
    snapshot = inputs_to_device(snapshot, next(model.parameters()).device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    with evaluation_mode(model), suspend_process_noise(model.koopman):
        try:
            for parameter in trainable:
                parameter.requires_grad_(False)
            if algorithm == "integrated_gradients":
                return _run_integrated_gradients(
                    model,
                    snapshot,
                    target=target,  # type: ignore[arg-type]
                    index=index,
                )
            return _run_gnn_explainer(
                model,
                snapshot,
                target=target,  # type: ignore[arg-type]
                index=index,
                epochs=epochs,
                lr=lr,
            )
        finally:
            for parameter in trainable:
                parameter.requires_grad_(True)
