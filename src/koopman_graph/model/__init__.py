"""The neural Koopman model.

:class:`~koopman_graph.model.GraphKoopmanModel` combines a graph encoder, a linear
operator, and a decoder. Train it with ``fit``, forecast with ``predict``, and read its
modes with ``spectrum``.
"""

from koopman_graph.model.estimator import GraphKoopmanModel
from koopman_graph.model.inference import UnidentifiedSpectrumWarning
from koopman_graph.protocols import DynamicsMode

__all__ = ["GraphKoopmanModel", "UnidentifiedSpectrumWarning"]
