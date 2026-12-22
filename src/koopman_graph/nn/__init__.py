"""Graph neural networks that map node features to latent coordinates and back.

Each encoder has a decoder of the same kind, which
:class:`~koopman_graph.model.GraphKoopmanModel` combines with a linear operator. Start
with :class:`~koopman_graph.nn.GNNEncoder` and :class:`~koopman_graph.nn.GNNDecoder`.
Other pairs suit other data:

* :class:`~koopman_graph.nn.GATEncoder` learns how much each neighbor counts;
* :class:`~koopman_graph.nn.DiffConvEncoder` treats the two directions of an edge
  separately, for example on roads;
* :class:`~koopman_graph.nn.RelGraphEncoder` handles several node and edge types;
* :class:`~koopman_graph.nn.HypergraphEncoder` handles edges that join many nodes;
* :class:`~koopman_graph.nn.SimplicialEncoder` uses differences between neighbors
  instead of averages, and :class:`~koopman_graph.nn.SheafGNNEncoder` learns how
  to compare them;
* :class:`~koopman_graph.nn.InvariantGeometryEncoder` uses node positions in space;
* :class:`~koopman_graph.nn.SeparableDictionaryEncoder` looks at each node alone.

:class:`~koopman_graph.nn.DelayEmbeddingEncoder` feeds several past snapshots to an
encoder. :class:`~koopman_graph.nn.MassConservingDecoder`,
:class:`~koopman_graph.nn.LinearConservingDecoder`, and
:class:`~koopman_graph.nn.PositivityDecoder` make forecasts respect a constraint.
:class:`~koopman_graph.nn.AdaptiveAdjacency` and
:class:`~koopman_graph.nn.SparseCandidateTopologyHead` learn or predict edges.
"""

from koopman_graph.nn.adaptive_topology import (
    DEFAULT_TOPOLOGY_EMBEDDING_DIM,
    AdaptiveAdjacency,
)
from koopman_graph.nn.cell_complex import (
    MAX_CELL_COMPLEX_DEGREE,
    CellComplex,
    CellComplexGNNDecoder,
    CellComplexGNNEncoder,
    Order2CochainTeaching,
    bind_cell_complex_decoder,
    bind_cochain_operator,
    boundary_incidence_b2,
    boundary_operator,
    cell_complex_boundary_nilpotency,
    hodge_laplacian,
    hodge_laplacian_matvec,
    order2_cochain_teaching,
    teaching_order2_triangle,
    teaching_order3_tetrahedron,
)
from koopman_graph.nn.constraint_decoders import (
    LinearConservingDecoder,
    MassConservingDecoder,
    PositivityDecoder,
)
from koopman_graph.nn.decoder import (
    DiffConvDecoder,
    GATDecoder,
    GNNDecoder,
    GraphTransformerDecoder,
    SAGEDecoder,
)
from koopman_graph.nn.delay import DelayEmbeddingEncoder
from koopman_graph.nn.encoder import (
    DiffConvEncoder,
    GATEncoder,
    GNNEncoder,
    GraphTransformerEncoder,
    SAGEEncoder,
)
from koopman_graph.nn.equivariant import (
    GEOM_CHANNELS,
    E3EquivariantEncoder,
    InvariantGeometryEncoder,
    invariant_geometry_features,
)
from koopman_graph.nn.gnn import (
    ActivationName,
    BaseGNNModule,
    DiffusionConv,
    build_diff_convs,
    build_gat_convs,
    build_gcn_convs,
    build_hypergraph_convs,
    build_sage_convs,
    build_transformer_convs,
    validate_diffusion_steps,
    validate_gat_attention,
    validate_optional_edge_dim,
    validate_positive_dims,
)
from koopman_graph.nn.heterogeneous import (
    HGTDecoder,
    HGTEncoder,
    RelGraphConv,
    RelGraphDecoder,
    RelGraphEncoder,
    build_hgt_convs,
    build_relgraph_convs,
)
from koopman_graph.nn.hypergraph import (
    HypergraphDecoder,
    HypergraphEncoder,
    bind_hypergraph_decoder,
)
from koopman_graph.nn.neural_operator import FourierNeuralOperatorEncoder
from koopman_graph.nn.predicted_topology import (
    DEFAULT_CANDIDATE_K,
    DENSE_TOPOLOGY_MAX_NODES,
    PredictedTopologyHead,
    PresenceHead,
    SparseCandidateTopologyHead,
    TopologyPolicy,
    build_candidate_index,
    build_supervision_index,
)
from koopman_graph.nn.receptive_field import (
    ReceptiveFieldMismatchWarning,
    ReceptiveFieldReport,
    check_encoder_operator_receptive_field,
)
from koopman_graph.nn.separable import (
    SeparableDictionaryDecoder,
    SeparableDictionaryEncoder,
    is_separable_dictionary,
)
from koopman_graph.nn.sheaf import (
    SheafGNNDecoder,
    SheafGNNEncoder,
    bind_sheaf_decoder,
)
from koopman_graph.nn.simplicial import (
    SimplicialDecoder,
    SimplicialEncoder,
    bind_simplicial_decoder,
)

__all__ = [
    "ActivationName",
    "AdaptiveAdjacency",
    "BaseGNNModule",
    "CellComplex",
    "CellComplexGNNDecoder",
    "CellComplexGNNEncoder",
    "DEFAULT_CANDIDATE_K",
    "DEFAULT_TOPOLOGY_EMBEDDING_DIM",
    "DENSE_TOPOLOGY_MAX_NODES",
    "DelayEmbeddingEncoder",
    "DiffConvDecoder",
    "DiffConvEncoder",
    "DiffusionConv",
    "E3EquivariantEncoder",
    "FourierNeuralOperatorEncoder",
    "GATDecoder",
    "GATEncoder",
    "GEOM_CHANNELS",
    "GNNDecoder",
    "GNNEncoder",
    "GraphTransformerDecoder",
    "GraphTransformerEncoder",
    "HGTDecoder",
    "HGTEncoder",
    "HypergraphDecoder",
    "HypergraphEncoder",
    "InvariantGeometryEncoder",
    "LinearConservingDecoder",
    "MAX_CELL_COMPLEX_DEGREE",
    "MassConservingDecoder",
    "Order2CochainTeaching",
    "PositivityDecoder",
    "PresenceHead",
    "PredictedTopologyHead",
    "ReceptiveFieldMismatchWarning",
    "ReceptiveFieldReport",
    "RelGraphConv",
    "RelGraphDecoder",
    "RelGraphEncoder",
    "SAGEDecoder",
    "SAGEEncoder",
    "SeparableDictionaryDecoder",
    "SeparableDictionaryEncoder",
    "SheafGNNDecoder",
    "SheafGNNEncoder",
    "SimplicialDecoder",
    "SimplicialEncoder",
    "SparseCandidateTopologyHead",
    "TopologyPolicy",
    "bind_cell_complex_decoder",
    "bind_cochain_operator",
    "bind_hypergraph_decoder",
    "bind_sheaf_decoder",
    "bind_simplicial_decoder",
    "boundary_incidence_b2",
    "boundary_operator",
    "cell_complex_boundary_nilpotency",
    "order2_cochain_teaching",
    "teaching_order2_triangle",
    "teaching_order3_tetrahedron",
    "build_candidate_index",
    "build_supervision_index",
    "check_encoder_operator_receptive_field",
    "hodge_laplacian",
    "hodge_laplacian_matvec",
    "invariant_geometry_features",
    "is_separable_dictionary",
    "build_diff_convs",
    "build_gat_convs",
    "build_gcn_convs",
    "build_hgt_convs",
    "build_hypergraph_convs",
    "build_relgraph_convs",
    "build_sage_convs",
    "build_transformer_convs",
    "validate_diffusion_steps",
    "validate_gat_attention",
    "validate_optional_edge_dim",
    "validate_positive_dims",
]
