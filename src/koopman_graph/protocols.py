"""Interfaces that forecasting models share.

They are Python protocols: a class satisfies one by having its methods, without
inheriting from it. Use them in type annotations, or as a list of what your own model
needs to work with :func:`~koopman_graph.metrics.evaluate_forecast` and
:func:`~koopman_graph.training.run_fit_loop`.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

from torch import Tensor, nn
from torch_geometric.data import Data

from koopman_graph.operators.contract import DynamicsMode, KoopmanOperatorContract
from koopman_graph.spectrum_types import KoopmanSpectrum

# ``DynamicsMode`` is imported from here by other modules.


@runtime_checkable
class ForecastModel(Protocol):
    """A model with ``fit``, ``predict``, and ``spectrum``.

    :class:`~koopman_graph.model.GraphKoopmanModel` and the forecasters in
    :mod:`koopman_graph.baselines` satisfy it. Their arguments differ:

    * ``fit`` returns the model itself for the baselines, and a
      :class:`~koopman_graph.training.FitHistory` for
      :class:`~koopman_graph.model.GraphKoopmanModel`.
    * ``predict(graph, steps)`` works for all of them except models with control
      inputs, such as :class:`~koopman_graph.baselines.DMDcBaseline`, which need
      ``controls``. Use :func:`accepts_uncontrolled_data_predict` to check.
    * ``spectrum`` raises an error for the neural forecasters in
      :mod:`koopman_graph.baselines.gnn`, which have no linear operator.

    ``isinstance`` checks only that the methods exist.
    """

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        """Fit the model to snapshot data.

        Parameters
        ----------
        *args, **kwargs
            Training data and options of the model.

        Returns
        -------
        Any
            The model, or a :class:`~koopman_graph.training.FitHistory`.
        """
        ...

    def predict(self, *args: Any, **kwargs: Any) -> list[Data]:
        """Forecast future snapshots.

        Parameters
        ----------
        *args, **kwargs
            Usually the last observed snapshot and the number of steps, followed by
            options of the model.

        Returns
        -------
        list of Data
            One forecast per step.
        """
        ...

    def spectrum(self, *args: Any, **kwargs: Any) -> KoopmanSpectrum:
        """Return the eigenvalues, growth rates, and frequencies of the operator.

        Parameters
        ----------
        *args, **kwargs
            Options of the model, such as ``edge_index`` or ``delta_t``.

        Returns
        -------
        KoopmanSpectrum
            The spectrum.
        """
        ...


@runtime_checkable
class SpectrumProvider(Protocol):
    """A model that can return its spectrum.

    :func:`~koopman_graph.analysis.dynamical_similarity` accepts such models.
    ``isinstance`` checks only that the method exists.
    """

    def spectrum(self, *args: Any, **kwargs: Any) -> KoopmanSpectrum:
        """Return the eigenvalues, growth rates, and frequencies of the operator.

        Parameters
        ----------
        *args, **kwargs
            Options of the model, such as ``edge_index`` or ``delta_t``.

        Returns
        -------
        KoopmanSpectrum
            The spectrum.
        """
        ...


@runtime_checkable
class UncontrolledForecastModel(Protocol):
    """A model that forecasts from a snapshot and a number of steps alone.

    All such models can be called in the same way::

        predictions = model.predict(initial_graph, steps)

    :class:`~koopman_graph.model.GraphKoopmanModel` without control and the baselines
    without control satisfy it. :class:`~koopman_graph.baselines.DMDcBaseline` does not,
    because it needs ``controls``. ``isinstance`` cannot see this difference, so use
    :func:`accepts_uncontrolled_data_predict`.
    """

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        """Fit the model to snapshot data.

        Parameters
        ----------
        *args, **kwargs
            Training data and options of the model.

        Returns
        -------
        Any
            The model, or a :class:`~koopman_graph.training.FitHistory`.
        """
        ...

    def predict(self, initial_graph: Data, steps: int) -> list[Data]:
        """Forecast future snapshots.

        Parameters
        ----------
        initial_graph : Data
            Last observed snapshot.
        steps : int
            Number of snapshots to forecast.

        Returns
        -------
        list of Data
            One forecast per step.
        """
        ...

    def spectrum(self, *args: Any, **kwargs: Any) -> KoopmanSpectrum:
        """Return the eigenvalues, growth rates, and frequencies of the operator.

        Parameters
        ----------
        *args, **kwargs
            Options of the model, such as ``edge_index`` or ``delta_t``.

        Returns
        -------
        KoopmanSpectrum
            The spectrum.
        """
        ...


def accepts_uncontrolled_data_predict(model: object) -> bool:
    """Return whether ``model.predict(graph, steps)`` works without controls.

    It is ``False`` if ``predict`` requires ``controls``, if the model has
    ``control_dim > 0``, or if ``fit``, ``predict``, or ``spectrum`` is missing. Other
    needs are not checked, such as ``parameters`` for ``koopman="parametric"``.

    Parameters
    ----------
    model : object
        The model to check.

    Returns
    -------
    bool
        ``True`` if the call needs no controls.
    """
    if not isinstance(model, ForecastModel):
        return False
    try:
        signature = inspect.signature(model.predict)
    except (TypeError, ValueError):
        return False
    controls = signature.parameters.get("controls")
    if controls is not None and controls.default is inspect.Parameter.empty:
        return False
    control_dim = getattr(model, "control_dim", None)
    return not (isinstance(control_dim, int) and control_dim > 0)


class TrainableKoopmanModel(ForecastModel, Protocol):
    """A model that ``run_fit_loop`` can train.

    :class:`~koopman_graph.model.GraphKoopmanModel` satisfies it. A class of your own
    needs:

    * ``fit``, ``predict``, and ``spectrum``;
    * ``encode``, and ``resolve_delta_t`` for the time interval;
    * the attributes ``encoder``, ``decoder``, ``koopman``, ``time_step``,
      ``dynamics_mode``, and ``control_dim``;
    * the usual methods of an ``nn.Module``.

    ``isinstance`` does not work with this protocol, because it cannot see the
    submodules of an ``nn.Module``.
    """

    encoder: nn.Module
    decoder: nn.Module
    koopman: KoopmanOperatorContract
    time_step: float
    dynamics_mode: DynamicsMode
    control_dim: int
    training: bool

    def encode(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map node features to latent coordinates.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot or node features.
        edge_index : Tensor or None, optional
            Edges. Required for tensor input.
        edge_weight : Tensor or None, optional
            Edge weights for tensor input.

        Returns
        -------
        Tensor
            Latent coordinates of the nodes.
        """
        ...

    def resolve_delta_t(
        self,
        delta_t: float | Tensor | None = None,
    ) -> float | Tensor:
        """Return the time interval to integrate over.

        Parameters
        ----------
        delta_t : float, Tensor, or None, optional
            Interval. ``None`` means the default of the model.

        Returns
        -------
        float or Tensor
            The interval.
        """
        ...

    def train(self, mode: bool = True) -> Any:
        """Switch between training and evaluation mode.

        Parameters
        ----------
        mode : bool, optional
            ``True`` (default) for training mode.

        Returns
        -------
        Any
            Usually the model.
        """
        ...

    def eval(self) -> Any:
        """Switch to evaluation mode.

        Returns
        -------
        Any
            Usually the model.
        """
        ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        """Return the parameters of the model.

        Parameters
        ----------
        recurse : bool, optional
            Whether to include submodules. Default is ``True``.

        Returns
        -------
        Iterator of Parameter
            The parameters.
        """
        ...

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Predict the next snapshot.

        Parameters
        ----------
        *args, **kwargs
            Snapshot, and control input or time interval if the model uses them.

        Returns
        -------
        Any
            Usually the predicted node features.
        """
        ...


# ``isinstance`` cannot see the submodules of an ``nn.Module``, so it is disabled.
TrainableKoopmanModel._is_runtime_protocol = False  # type: ignore[attr-defined]


@runtime_checkable
class ModeShapeModel(Protocol):
    """A model with an encoder, a decoder, and a spectrum.

    The functions that decode mode shapes and the observers in
    :mod:`koopman_graph.adaptation` accept such models.
    :class:`~koopman_graph.model.GraphKoopmanModel` satisfies it. A class of your own
    needs the methods below and the attributes ``decoder``, ``koopman``, ``training``,
    ``latent_dim``, ``time_step``, ``control_dim``, ``uses_graph_koopman``, and
    ``uses_continuous_graph_koopman``. ``isinstance`` does not work with this protocol.
    """

    decoder: nn.Module
    koopman: KoopmanOperatorContract
    training: bool
    latent_dim: int
    time_step: float
    control_dim: int
    uses_graph_koopman: bool
    uses_continuous_graph_koopman: bool

    def spectrum(self, *args: Any, **kwargs: Any) -> KoopmanSpectrum:
        """Return the eigenvalues, growth rates, and frequencies of the operator.

        Parameters
        ----------
        *args, **kwargs
            Options of the model, such as ``edge_index`` or ``delta_t``.

        Returns
        -------
        KoopmanSpectrum
            The spectrum.
        """
        ...

    def encode(
        self,
        x_or_data: Tensor | Data,
        edge_index: Tensor | None = None,
        edge_weight: Tensor | None = None,
    ) -> Tensor:
        """Map node features to latent coordinates.

        Parameters
        ----------
        x_or_data : Tensor or Data
            Snapshot or node features.
        edge_index : Tensor or None, optional
            Edges. Required for tensor input.
        edge_weight : Tensor or None, optional
            Edge weights for tensor input.

        Returns
        -------
        Tensor
            Latent coordinates of the nodes.
        """
        ...

    def resolve_delta_t(
        self,
        delta_t: float | Tensor | None = None,
    ) -> float | Tensor:
        """Return the time interval to integrate over.

        Parameters
        ----------
        delta_t : float, Tensor, or None, optional
            Interval. ``None`` means the default of the model.

        Returns
        -------
        float or Tensor
            The interval.
        """
        ...

    def train(self, mode: bool = True) -> Any:
        """Switch between training and evaluation mode.

        Parameters
        ----------
        mode : bool, optional
            ``True`` (default) for training mode.

        Returns
        -------
        Any
            Usually the model.
        """
        ...

    def eval(self) -> Any:
        """Switch to evaluation mode.

        Returns
        -------
        Any
            Usually the model.
        """
        ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        """Return the parameters of the model.

        Parameters
        ----------
        recurse : bool, optional
            Whether to include submodules. Default is ``True``.

        Returns
        -------
        Iterator of Parameter
            The parameters.
        """
        ...


ModeShapeModel._is_runtime_protocol = False  # type: ignore[attr-defined]
