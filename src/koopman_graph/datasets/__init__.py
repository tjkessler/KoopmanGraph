"""Benchmark datasets, simulated and measured.

Simulated systems have a ``generate`` method and need no download. Pass ``seed`` for a
reproducible run. Measured data (traffic, contacts) and precomputed data (the cylinder
wake) have ``load_topology`` and ``load_sequence``, which read a file from the
repository or explain how to download it. Both return a
:class:`~koopman_graph.GraphSnapshotSequence`.

To check a method against a known answer, start with
:class:`~koopman_graph.datasets.SyntheticDynamicGraphBenchmark`, whose dynamics are
linear, or with the reaction networks in :mod:`koopman_graph.datasets.reaction`, whose
equilibria and spectra are computed exactly.
"""

from koopman_graph.datasets.contact_epidemic import ContactEpidemicBenchmark
from koopman_graph.datasets.cylinder_wake import CylinderWakeBenchmark
from koopman_graph.datasets.epidemic import EpidemicNetworkBenchmark
from koopman_graph.datasets.era5 import (
    ERA5SliceCard,
    era5_slice_card,
    generate_tiny_era5_mesh,
)
from koopman_graph.datasets.grid import (
    AnisotropicAdvectionGridBenchmark,
    GridDynamicGraphBenchmark,
)
from koopman_graph.datasets.ieee118 import (
    IEEE118DynamicBenchmark,
    TypedIEEE118Topology,
)
from koopman_graph.datasets.kuramoto_sivashinsky import KuramotoSivashinskyBenchmark
from koopman_graph.datasets.lorenz96 import Lorenz96GraphBenchmark
from koopman_graph.datasets.metr_la import MetrLaTrafficBenchmark
from koopman_graph.datasets.pems import PemsBayTrafficBenchmark, PemsTrafficBenchmark
from koopman_graph.datasets.reaction.benchmark import ReactionNetworkBenchmark
from koopman_graph.datasets.synthetic import SyntheticDynamicGraphBenchmark
from koopman_graph.datasets.topology import TopologyPayload

__all__ = [
    "AnisotropicAdvectionGridBenchmark",
    "ContactEpidemicBenchmark",
    "CylinderWakeBenchmark",
    "ERA5SliceCard",
    "EpidemicNetworkBenchmark",
    "GridDynamicGraphBenchmark",
    "IEEE118DynamicBenchmark",
    "KuramotoSivashinskyBenchmark",
    "Lorenz96GraphBenchmark",
    "MetrLaTrafficBenchmark",
    "PemsBayTrafficBenchmark",
    "PemsTrafficBenchmark",
    "ReactionNetworkBenchmark",
    "SyntheticDynamicGraphBenchmark",
    "TopologyPayload",
    "TypedIEEE118Topology",
    "era5_slice_card",
    "generate_tiny_era5_mesh",
]
