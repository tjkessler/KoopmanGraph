"""Eigenvalues, growth rates, and frequencies of an operator.

:func:`~koopman_graph.analysis.compute_spectrum` returns them as a
:class:`~koopman_graph.spectrum_types.KoopmanSpectrum`. For a trained model, call its
``spectrum`` method instead.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from koopman_graph import _linalg

#: Angles this close to π (in radians) count as close to the sampling limit.
ALIASING_ARG_ATOL = 1e-3

#: Condition number of the eigenvectors above which
#: :meth:`KoopmanSpectrum.mode_amplitudes` warns; see
#: :attr:`SpectralDiagnostics.eigenvector_condition`.
CONDITION_WARN = 1e6

# Distance from 1 up to which an eigenvalue belongs to a mode that stays where it is.
_NEUTRAL = 1e-6

_DEFECTIVE_V_MESSAGE = (
    "Eigenvector matrix is singular (defective or numerically "
    "non-diagonalizable). Do not invert V; use a Schur invariant "
    "subspace or a well-conditioned subset of modes. "
    "mode_amplitudes does not compute a Schur form. Graph operators with only "
    "one-way edges and no cycles are always defective; "
    "koopman_adjacency='dual_random_walk' usually avoids that."
)


class DefectiveSpectrumError(torch.linalg.LinAlgError):
    """The eigenvectors do not form a basis, so amplitudes cannot be computed.

    The operator is defective, or so close to it that the matrix of eigenvectors
    :math:`V` cannot be inverted. Use an invariant subspace, a subset of modes with
    every critical regime.

    References
    ----------
    Wilkinson, J. H. (1965). *The Algebraic Eigenvalue Problem*. Clarendon
    Press. (``Wilkinson1965``)
    """


@dataclass(frozen=True)
class SpectralDiagnostics:
    """Signs that eigenvalues or eigenvectors should be read with care.

    Two things can mislead. If the eigenvectors are nearly parallel, small changes in
    the data move the eigenvalues a lot, and a system with decaying modes can grow
    before it decays. If a mode turns by about half a cycle per step, its true frequency
    may be higher than the one reported. To see how far eigenvalues can move, use
    :func:`~koopman_graph.analysis.resolvent_norm_grid`.

    Attributes
    ----------
    eigenvector_condition : float
        Condition number :math:`\\kappa(V)` of the eigenvectors, scaled to unit length.
        About 1 for a normal matrix, and ``inf`` if they are linearly dependent.
    eigenvalue_sensitivities : Tensor
        Condition number :math:`1/|w_i^H v_i|` of each eigenvalue, with shape
        ``(latent_dim,)``. It bounds how far the eigenvalue moves per unit change of the
        matrix.
    departure_from_normality : float
        Distance :math:`\\|KK^H - K^H K\\|_F` from a matrix with orthogonal
        eigenvectors.
    departure_from_normality_relative : float
        The same divided by :math:`\\|K\\|_F^2`.
    nyquist_frequency : float or None
        Largest frequency that the sampling can resolve, :math:`1/(2\\Delta t)`, in
        cycles per unit time. ``None`` for a generator.
    aliasing_warning : Tensor
        Modes whose angle is within ``0.001`` radians of :math:`\\pi`, with shape
        ``(latent_dim,)``. Negative real eigenvalues are among them. All ``False`` for a
        generator.
    sign_of_eigenvalue : Tensor
        Sign of the real part of each eigenvalue, with shape ``(latent_dim,)``.

    References
    ----------
    Wilkinson, J. H. (1965). *The Algebraic Eigenvalue Problem*. Clarendon
    Press. (``Wilkinson1965``)

    Trefethen, L. N. and Embree, M. (2005). *Spectra and Pseudospectra*.
    Princeton University Press. https://doi.org/10.1515/9780691213101
    (``TrefethenEmbree2005``)

    Zeng, Z., Yue, Z., Mauroy, A., Gonçalves, J., and Yuan, Y. (2022).
    A sampling theorem for exact identification of continuous-time
    nonlinear dynamical systems. *2022 IEEE 61st Conference on Decision
    and Control (CDC)*, 6686–6692.
    https://doi.org/10.1109/CDC51059.2022.9992482
    (``Zeng2022Sampling``)
    """

    eigenvector_condition: float
    eigenvalue_sensitivities: Tensor
    departure_from_normality: float
    departure_from_normality_relative: float
    nyquist_frequency: float | None
    aliasing_warning: Tensor
    sign_of_eigenvalue: Tensor

    def __post_init__(self) -> None:
        """Check the shapes and signs of the fields.

        Raises
        ------
        ValueError
            If the tensors do not match in length, or a value is negative or NaN.
        """
        sens = self.eigenvalue_sensitivities
        if sens.ndim != 1 or int(sens.numel()) == 0:
            msg = (
                "eigenvalue_sensitivities must be a nonempty 1-D tensor, "
                f"got shape {tuple(sens.shape)}"
            )
            raise ValueError(msg)
        if bool(torch.isnan(sens).any().item()):
            raise ValueError("eigenvalue_sensitivities must not contain NaN")
        if bool((sens < 0).any().item()):
            raise ValueError("eigenvalue_sensitivities must be non-negative")
        n = int(sens.numel())
        alias = self.aliasing_warning
        if alias.ndim != 1 or int(alias.numel()) != n:
            msg = (
                "aliasing_warning must have shape (latent_dim,), "
                f"got {tuple(alias.shape)} for latent_dim={n}"
            )
            raise ValueError(msg)
        if alias.dtype != torch.bool:
            raise ValueError("aliasing_warning must be a bool tensor")
        signs = self.sign_of_eigenvalue
        if signs.ndim != 1 or int(signs.numel()) != n:
            msg = (
                "sign_of_eigenvalue must have shape (latent_dim,), "
                f"got {tuple(signs.shape)} for latent_dim={n}"
            )
            raise ValueError(msg)
        if signs.is_complex():
            raise ValueError("sign_of_eigenvalue must be real")
        if bool(torch.isnan(signs).any().item()):
            raise ValueError("sign_of_eigenvalue must not contain NaN")
        allowed = (signs == -1) | (signs == 0) | (signs == 1)
        if not bool(allowed.all().item()):
            raise ValueError("sign_of_eigenvalue values must be in {-1, 0, 1}")
        nyquist = self.nyquist_frequency
        if nyquist is not None and (
            math.isnan(nyquist) or not math.isfinite(nyquist) or nyquist <= 0
        ):
            raise ValueError(
                f"nyquist_frequency must be a finite value > 0 when set, got {nyquist}"
            )
        for name, value in (
            ("eigenvector_condition", self.eigenvector_condition),
            ("departure_from_normality", self.departure_from_normality),
            (
                "departure_from_normality_relative",
                self.departure_from_normality_relative,
            ),
        ):
            if math.isnan(value):
                raise ValueError(f"{name} must not be NaN")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class KoopmanSpectrum:
    """Eigenvalues and eigenvectors of an operator, with their time scales.

    The slowest-decaying mode comes first. Frequencies are in cycles per unit time;
    multiply by ``2 * pi`` for the angular frequency.

    For a discrete operator with eigenvalues ``λ``, the growth rate is ``log(|λ|) /
    time_step`` and the frequency ``angle(λ) / (2π time_step)``. For a continuous
    generator with eigenvalues ``μ``, they are ``Re(μ)`` and ``Im(μ) / 2π``, and
    ``is_generator`` is ``True``.
    :func:`~koopman_graph.spectrum_types.discretize_generator_spectrum` converts the
    second kind to the first.

    A sampled signal cannot show frequencies above ``1 / (2 time_step)``. Faster
    oscillations appear at a lower frequency.

    Attributes
    ----------
    eigenvalues : Tensor
        Complex eigenvalues ``(latent_dim,)``.
    eigenvectors : Tensor
        Eigenvectors as columns, ``(latent_dim, latent_dim)``. For a network operator,
        ``latent_dim`` stands for ``N·d``, and the entries are ordered node by node.
        With ``koopman_sparsity="distributed"`` there is one column per computed mode,
        so the shape is ``(N·d, num_modes)``.
    magnitudes : Tensor
        Absolute values of the eigenvalues.
    growth_rates : Tensor
        Growth rates per unit time. Negative means decay.
    frequencies : Tensor
        Frequencies in cycles per unit time, with a sign.
    time_step : float
        Time per step. ``1.0`` for a generator.
    residuals : Tensor or None
        Error of each mode on data, from
        :func:`~koopman_graph.analysis.spectral_residuals`. ``inf`` marks a mode that
        the data cannot judge. ``None`` until computed.
    diagnostics : SpectralDiagnostics or None
        Warnings about the eigenvectors and the sampling. ``None`` if they were not
        computed.
    is_generator : bool
        Whether the eigenvalues belong to a continuous generator.
    """

    eigenvalues: Tensor
    eigenvectors: Tensor
    magnitudes: Tensor
    growth_rates: Tensor
    frequencies: Tensor
    time_step: float
    residuals: Tensor | None = None
    diagnostics: SpectralDiagnostics | None = None
    is_generator: bool = False

    def __post_init__(self) -> None:
        """Check the optional fields.

        Raises
        ------
        ValueError
            If their length does not match the number of modes, or a residual is
            negative or NaN.
        """
        latent_dim = int(self.eigenvalues.numel())
        if self.residuals is not None:
            if self.residuals.ndim != 1 or int(self.residuals.numel()) != latent_dim:
                msg = (
                    "residuals must have shape (latent_dim,), "
                    f"got {tuple(self.residuals.shape)} for latent_dim={latent_dim}"
                )
                raise ValueError(msg)
            if bool(torch.isnan(self.residuals).any().item()):
                msg = "residuals must be finite, or +inf for a mode not assessed"
                raise ValueError(msg)
            if bool((self.residuals < 0).any().item()):
                msg = "residuals must be non-negative"
                raise ValueError(msg)
        if self.diagnostics is None:
            return
        diag = self.diagnostics
        for name, tensor in (
            ("eigenvalue_sensitivities", diag.eigenvalue_sensitivities),
            ("aliasing_warning", diag.aliasing_warning),
            ("sign_of_eigenvalue", diag.sign_of_eigenvalue),
        ):
            if tensor.ndim != 1 or int(tensor.numel()) != latent_dim:
                msg = (
                    f"diagnostics.{name} must have shape (latent_dim,), "
                    f"got {tuple(tensor.shape)} for latent_dim={latent_dim}"
                )
                raise ValueError(msg)

    @property
    def damping_ratios(self) -> Tensor:
        """Damping ratio of every mode.

        For a mode ``exp(s t)`` the ratio is ``-Re(s) / |s|``. A mode that rings for
        ever has 0, one that dies out without swinging has 1, and a growing mode is
        negative. A ratio of 0.05 means that the amplitude falls by about 27% per cycle.
        A mode that neither moves nor decays, with an eigenvalue within ``1e-6`` of 1,
        counts as 0.

        Returns
        -------
        Tensor
            Ratios between -1 and 1, one per mode, in the order of the eigenvalues.
        """
        angular = 2 * math.pi * self.frequencies
        size = torch.hypot(self.growth_rates, angular)
        ratios = -self.growth_rates / torch.where(size > 0, size, 1.0)
        # Rounding must not decide how a mode that stays where it is gets classified.
        neutral = (self.eigenvalues - 1).abs() <= _NEUTRAL
        ratios = torch.where(neutral, 0.0, ratios)
        # An eigenvalue of 0 vanishes in one step.
        return torch.where(torch.isinf(self.growth_rates), 1.0, ratios)

    def participation(self, num_nodes: int | None = None) -> Tensor:
        """Return how much each node takes part in each mode.

        The participation of state ``k`` in mode ``i`` is ``|v_ki w_ik|``, with the
        right and left eigenvectors ``v`` and ``w``. Unlike the shape of a mode, it does
        not depend on the units of the states. The shares of all states add up to 1 for
        every mode, and those of the states of one node are summed.

        Modes with equal eigenvalues, which occur on symmetric graphs, can be combined
        in many ways. Read their participation only for the group as a whole.

        Parameters
        ----------
        num_nodes : int or None, optional
            Number of nodes of the network. ``None`` (default) returns the share of
            every single state.

        Returns
        -------
        Tensor
            Shares with shape ``(num_nodes, num_modes)``, or one row per state.

        Raises
        ------
        ValueError
            If the spectrum holds only some of the modes, or the number of states is not
            a multiple of ``num_nodes``.
        DefectiveSpectrumError
            If the eigenvectors are linearly dependent to working precision.
        """
        vectors = _linalg.on_solver_device(self.eigenvectors)
        size, count = vectors.shape
        if count != size:
            msg = f"participation needs all {size} modes, but this spectrum has {count}"
            raise ValueError(msg)
        if num_nodes is not None and (num_nodes < 1 or size % num_nodes):
            msg = f"{size} states cannot be divided among {num_nodes} nodes"
            raise ValueError(msg)
        if (
            not _column_normalized_condition(vectors)
            < 1 / torch.finfo(vectors.dtype).eps
        ):
            raise DefectiveSpectrumError(_DEFECTIVE_V_MESSAGE)
        left = torch.linalg.inv(vectors)
        shares = (vectors * left.T).abs()
        shares = shares / shares.sum(dim=0, keepdim=True)
        if num_nodes is not None:
            shares = shares.reshape(num_nodes, size // num_nodes, count).sum(dim=1)
        return shares.to(self.eigenvectors.device)

    def mode_amplitudes(self, latent_states: Tensor) -> Tensor:
        """Write latent states as combinations of the modes.

        For a state ``z`` the result ``a`` satisfies ``z = eigenvectors @ a``.

        Parameters
        ----------
        latent_states : Tensor
            States with shape ``(..., latent_dim)``.

        Returns
        -------
        Tensor
            Complex amplitude of each mode, with the same shape.

        Raises
        ------
        ValueError
            If the last dimension does not match the eigenvectors, or the spectrum holds
            only some of the modes.
        DefectiveSpectrumError
            If the eigenvectors are linearly dependent to working precision.

        Warns
        --------
        UserWarning
            If the eigenvectors are nearly dependent (:math:`\\kappa(V)` above
            ``CONDITION_WARN``), so that amplitudes are inaccurate.
        """
        latent_dim = self.eigenvectors.shape[0]
        if latent_states.ndim == 0 or latent_states.shape[-1] != latent_dim:
            msg = (
                f"Expected trailing dimension {latent_dim}, "
                f"got shape {tuple(latent_states.shape)}"
            )
            raise ValueError(msg)
        if self.eigenvectors.shape[1] != latent_dim:
            msg = (
                f"mode amplitudes need all {latent_dim} modes, but this spectrum holds "
                f"{self.eigenvectors.shape[1]}; use koopman_sparsity='dense'"
            )
            raise ValueError(msg)

        vectors = self.eigenvectors.to(device=latent_states.device)
        if self.diagnostics is not None:
            kappa = self.diagnostics.eigenvector_condition
        else:
            kappa = _column_normalized_condition(vectors)
        if not kappa < 1.0 / torch.finfo(vectors.dtype).eps:
            raise DefectiveSpectrumError(_DEFECTIVE_V_MESSAGE)
        if kappa > CONDITION_WARN:
            warnings.warn(
                f"Eigenvector condition kappa(V)={kappa:.3e} exceeds "
                f"CONDITION_WARN={CONDITION_WARN:.0e}. Mode amplitudes "
                "remain the solution of V a = z but are a poor "
                "coordinate; this is not a finite-horizon bound on "
                "||K^k||.",
                UserWarning,
                stacklevel=2,
            )
        states = latent_states.to(dtype=vectors.dtype)
        flat_states = states.reshape(-1, latent_dim)
        try:
            amplitudes = torch.linalg.solve(
                _linalg.on_solver_device(vectors),
                _linalg.on_solver_device(flat_states).T,
            ).T.to(flat_states.device)
        except torch.linalg.LinAlgError as exc:
            raise DefectiveSpectrumError(_DEFECTIVE_V_MESSAGE) from exc
        return amplitudes.reshape(latent_states.shape)


def _departure_from_normality(matrix: Tensor) -> tuple[float, float]:
    """Return how far a matrix is from having orthogonal eigenvectors.

    Parameters
    ----------
    matrix : Tensor
        Square matrix.

    Returns
    -------
    tuple of float
        :math:`\\|MM^H-M^H M\\|_F`, and the same divided by :math:`\\|M\\|_F^2`.
    """
    commutator = matrix @ matrix.mH - matrix.mH @ matrix
    departure = float(torch.linalg.matrix_norm(commutator, ord="fro").real.item())
    frobenius = float(torch.linalg.matrix_norm(matrix, ord="fro").real.item())
    if frobenius == 0.0:
        return departure, 0.0
    return departure, departure / (frobenius * frobenius)


def _real_dtype_for(vectors: Tensor) -> torch.dtype:
    """Return the real data type of the same precision.

    Parameters
    ----------
    vectors : Tensor
        Real or complex tensor.

    Returns
    -------
    torch.dtype
        ``float64`` or ``float32``.
    """
    if vectors.dtype in {torch.complex128, torch.float64}:
        return torch.float64
    return torch.float32


def _column_unit_eigenvectors(eigenvectors: Tensor) -> Tensor | None:
    """Scale eigenvectors to unit length.

    Parameters
    ----------
    eigenvectors : Tensor
        Eigenvectors as columns, with shape ``(n, n)``.

    Returns
    -------
    Tensor or None
        The scaled eigenvectors, or ``None`` if a column is zero or not finite.
    """
    col_norms = torch.linalg.vector_norm(eigenvectors, dim=0)
    if not bool(torch.isfinite(col_norms).all().item()) or bool(
        (col_norms <= 0).any().item()
    ):
        return None
    return eigenvectors / col_norms.to(dtype=eigenvectors.dtype)


def _column_normalized_condition(eigenvectors: Tensor) -> float:
    """Return the condition number of unit-length eigenvectors.

    Parameters
    ----------
    eigenvectors : Tensor
        Eigenvectors as columns, with shape ``(n, n)``.

    Returns
    -------
    float
        The condition number, or ``inf`` if they are linearly dependent.
    """
    vectors_unit = _column_unit_eigenvectors(eigenvectors)
    if vectors_unit is None:
        return math.inf
    try:
        condition = torch.linalg.cond(_linalg.on_solver_device(vectors_unit))
    except (RuntimeError, torch.linalg.LinAlgError):
        return math.inf
    condition_value = float(condition.real.item())
    if not math.isfinite(condition_value):
        return math.inf
    return condition_value


def aliasing_warning_mask(eigenvalues: Tensor) -> Tensor:
    """Mark eigenvalues whose frequency is close to the sampling limit.

    These have an angle within ``ALIASING_ARG_ATOL`` of :math:`\\pi`. Negative real
    eigenvalues are among them.

    Parameters
    ----------
    eigenvalues : Tensor
        Eigenvalues of any shape.

    Returns
    -------
    Tensor
        Boolean mask with the same shape.
    """
    values = (
        eigenvalues
        if eigenvalues.is_complex()
        else eigenvalues.to(dtype=torch.complex128)
    )
    return (math.pi - torch.angle(values).abs()) <= ALIASING_ARG_ATOL


def _nyquist_aliasing_fields(
    eigenvalues: Tensor,
    *,
    time_step: float | None,
) -> tuple[float | None, Tensor, Tensor]:
    """Return the sampling limit, the affected modes, and the sign of each mode.

    Parameters
    ----------
    eigenvalues : Tensor
        Eigenvalues with shape ``(n,)``.
    time_step : float or None
        Time per step, or ``None`` for a generator.

    Returns
    -------
    nyquist_frequency : float or None
        Largest frequency that the sampling can resolve, or ``None``.
    aliasing_warning : Tensor
        Modes close to it. All ``False`` for a generator.
    sign_of_eigenvalue : Tensor
        Sign of the real part of each eigenvalue.

    Raises
    ------
    ValueError
        If ``time_step`` is not positive and finite.
    """
    real_part = eigenvalues.real if eigenvalues.is_complex() else eigenvalues
    signs = torch.sign(real_part)
    n = int(eigenvalues.numel())
    if time_step is None:
        alias = torch.zeros(n, dtype=torch.bool, device=eigenvalues.device)
        return None, alias, signs
    dt = float(time_step)
    if not math.isfinite(dt) or dt <= 0.0:
        msg = f"time_step must be a finite value > 0 when set, got {time_step}"
        raise ValueError(msg)
    nyquist = 1.0 / (2.0 * dt)
    return nyquist, aliasing_warning_mask(eigenvalues), signs


def compute_spectral_diagnostics(
    matrix: Tensor,
    eigenvectors: Tensor,
    *,
    eigenvalues: Tensor,
    time_step: float | None = None,
) -> SpectralDiagnostics:
    """Judge how reliable the eigenvalues and eigenvectors of a matrix are.

    Parameters
    ----------
    matrix : Tensor
        The operator or generator, with shape ``(n, n)``.
    eigenvectors : Tensor
        Its eigenvectors as columns, with shape ``(n, n)``.
    eigenvalues : Tensor
        Its eigenvalues in the same order, with shape ``(n,)``.
    time_step : float or None, optional
        Time per step of an operator. ``None`` (default) for a generator.

    Returns
    -------
    SpectralDiagnostics
        The diagnostics.

    Raises
    ------
    ValueError
        If shapes do not match, or ``time_step`` is not positive and finite.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        msg = f"matrix must be square, got shape {tuple(matrix.shape)}"
        raise ValueError(msg)
    if eigenvectors.ndim != 2 or eigenvectors.shape[0] != eigenvectors.shape[1]:
        msg = f"eigenvectors must be square, got shape {tuple(eigenvectors.shape)}"
        raise ValueError(msg)
    if matrix.shape[0] != eigenvectors.shape[0]:
        msg = (
            "matrix and eigenvectors must share dimension, "
            f"got {tuple(matrix.shape)} vs {tuple(eigenvectors.shape)}"
        )
        raise ValueError(msg)
    if matrix.shape[0] == 0:
        raise ValueError("matrix must be non-empty")
    n = int(eigenvectors.shape[0])
    if eigenvalues.ndim != 1 or int(eigenvalues.numel()) != n:
        msg = (
            "eigenvalues must have shape (n,), "
            f"got {tuple(eigenvalues.shape)} for n={n}"
        )
        raise ValueError(msg)

    departure, relative = _departure_from_normality(matrix)
    nyquist, aliasing, signs = _nyquist_aliasing_fields(
        eigenvalues,
        time_step=time_step,
    )
    real_dtype = _real_dtype_for(eigenvectors)
    inf_sens = torch.full(
        (n,),
        math.inf,
        dtype=real_dtype,
        device=eigenvectors.device,
    )
    inf_diag = SpectralDiagnostics(
        eigenvector_condition=math.inf,
        eigenvalue_sensitivities=inf_sens,
        departure_from_normality=departure,
        departure_from_normality_relative=relative,
        nyquist_frequency=nyquist,
        aliasing_warning=aliasing,
        sign_of_eigenvalue=signs,
    )

    vectors_unit = _column_unit_eigenvectors(eigenvectors)
    if vectors_unit is None:
        return inf_diag
    try:
        solvable = _linalg.on_solver_device(vectors_unit)
        condition = torch.linalg.cond(solvable)
        inverse = torch.linalg.inv(solvable).to(vectors_unit.device)
    except (RuntimeError, torch.linalg.LinAlgError):
        return inf_diag
    condition_value = float(condition.real.item())
    if not math.isfinite(condition_value):
        return inf_diag
    sensitivities = torch.linalg.vector_norm(inverse, dim=1).real.to(dtype=real_dtype)
    return SpectralDiagnostics(
        eigenvector_condition=condition_value,
        eigenvalue_sensitivities=sensitivities,
        departure_from_normality=departure,
        departure_from_normality_relative=relative,
        nyquist_frequency=nyquist,
        aliasing_warning=aliasing,
        sign_of_eigenvalue=signs,
    )


def compute_spectrum(operator: Tensor, time_step: float) -> KoopmanSpectrum:
    """Compute the eigenvalues, growth rates, and frequencies of an operator.

    Parameters
    ----------
    operator : Tensor
        Matrix of one time step, with shape ``(latent_dim, latent_dim)``.
    time_step : float
        Time per step.

    Returns
    -------
    KoopmanSpectrum
        The spectrum, slowest-decaying mode first. A warning is raised if a frequency is
        close to the sampling limit ``1 / (2 time_step)``.

    Raises
    ------
    ValueError
        If the matrix is not square or empty, or ``time_step`` is not positive.
    TypeError
        If the entries are integers.

    Examples
    --------
    A rotation by 0.1 radians per step that shrinks by 1% per step:

    >>> import math
    >>> import torch
    >>> from koopman_graph import compute_spectrum
    >>> c, s = 0.99 * math.cos(0.1), 0.99 * math.sin(0.1)
    >>> spectrum = compute_spectrum(torch.tensor([[c, -s], [s, c]]), time_step=0.5)
    >>> [round(float(m), 3) for m in spectrum.magnitudes]
    [0.99, 0.99]
    >>> [round(float(g), 3) for g in spectrum.growth_rates]
    [-0.02, -0.02]
    """
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        msg = f"operator must be a square matrix, got shape {tuple(operator.shape)}"
        raise ValueError(msg)
    if operator.shape[0] == 0:
        raise ValueError("operator must be non-empty")
    if time_step <= 0:
        msg = f"time_step must be positive, got {time_step}"
        raise ValueError(msg)
    if not (operator.is_floating_point() or operator.is_complex()):
        msg = f"operator must be floating-point or complex, got {operator.dtype}"
        raise TypeError(msg)

    eigenvalues, eigenvectors = _linalg.eig(operator)
    magnitudes = eigenvalues.abs()
    order = torch.argsort(magnitudes, descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    magnitudes = magnitudes[order]

    growth_rates = torch.log(magnitudes) / time_step
    frequencies = torch.angle(eigenvalues) / (2 * torch.pi * time_step)
    diagnostics = compute_spectral_diagnostics(
        operator,
        eigenvectors,
        eigenvalues=eigenvalues,
        time_step=float(time_step),
    )
    _warn_if_aliased(diagnostics)
    return KoopmanSpectrum(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        magnitudes=magnitudes,
        growth_rates=growth_rates,
        frequencies=frequencies,
        time_step=float(time_step),
        diagnostics=diagnostics,
    )


def compute_generator_spectrum(generator: Tensor) -> KoopmanSpectrum:
    """Compute the eigenvalues, growth rates, and frequencies of a generator.

    A generator ``L`` describes continuous time: ``dz/dt = L z``.

    Parameters
    ----------
    generator : Tensor
        Matrix with shape ``(latent_dim, latent_dim)``.

    Returns
    -------
    KoopmanSpectrum
        The spectrum, slowest-decaying mode first, with ``is_generator=True``.

    Raises
    ------
    ValueError
        If the matrix is not square or empty.
    TypeError
        If the entries are integers.
    """
    if generator.ndim != 2 or generator.shape[0] != generator.shape[1]:
        msg = f"generator must be a square matrix, got shape {tuple(generator.shape)}"
        raise ValueError(msg)
    if generator.shape[0] == 0:
        raise ValueError("generator must be non-empty")
    if not (generator.is_floating_point() or generator.is_complex()):
        msg = f"generator must be floating-point or complex, got {generator.dtype}"
        raise TypeError(msg)

    eigenvalues, eigenvectors = _linalg.eig(generator)
    order = generator_mode_order(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    magnitudes = eigenvalues.abs()

    growth_rates = eigenvalues.real
    frequencies = eigenvalues.imag / (2 * torch.pi)
    return KoopmanSpectrum(
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        magnitudes=magnitudes,
        growth_rates=growth_rates,
        frequencies=frequencies,
        time_step=1.0,
        diagnostics=compute_spectral_diagnostics(
            generator,
            eigenvectors,
            eigenvalues=eigenvalues,
            time_step=None,
        ),
        is_generator=True,
    )


def generator_mode_order(eigenvalues: Tensor) -> Tensor:
    """Return the order that puts the slowest-decaying mode first.

    For a generator this is the order of decreasing real part.

    Parameters
    ----------
    eigenvalues : Tensor
        Eigenvalues of a generator, with shape ``(n,)``.

    Returns
    -------
    Tensor
        Indices with shape ``(n,)``. Equal values keep their order.
    """
    real_part = eigenvalues.real if eigenvalues.is_complex() else eigenvalues
    return torch.argsort(real_part, descending=True, stable=True)


def _warn_if_aliased(diagnostics: SpectralDiagnostics) -> None:
    """Warn if a frequency is close to the sampling limit.

    Parameters
    ----------
    diagnostics : SpectralDiagnostics
        Diagnostics of a discrete operator.
    """
    if bool(diagnostics.aliasing_warning.any().item()):
        warnings.warn(
            "One or more discrete-time eigenvalues have argument within "
            f"{ALIASING_ARG_ATOL} rad of pi (Nyquist phase). Reported "
            "frequencies are principal values in cycles per unit time; "
            "phase unwrapping does not recover aliases. log(|lambda|) "
            "discards sign(Re lambda).",
            UserWarning,
            stacklevel=3,
        )


def discretize_generator_spectrum(
    spectrum: KoopmanSpectrum,
    delta_t: float,
) -> KoopmanSpectrum:
    """Convert the spectrum of a generator to that of the map over one interval.

    Each eigenvalue ``μ`` becomes ``exp(μ Δt)``, and the eigenvectors stay the same.
    Growth rates are kept exactly. Frequencies above ``1 / (2 Δt)`` appear at a lower
    value, as in any sampled signal.

    Parameters
    ----------
    spectrum : KoopmanSpectrum
        Spectrum of a generator.
    delta_t : float
        Interval ``Δt``.

    Returns
    -------
    KoopmanSpectrum
        Spectrum of the map, slowest-decaying mode first.

    Raises
    ------
    ValueError
        If ``delta_t`` is not positive.
    """
    if delta_t <= 0:
        msg = f"delta_t must be positive, got {delta_t}"
        raise ValueError(msg)
    step = float(delta_t)
    order = generator_mode_order(spectrum.eigenvalues)
    generator_eigenvalues = spectrum.eigenvalues[order]
    eigenvalues = torch.exp(generator_eigenvalues * step)
    # Take the angle from Im(mu) dt. That of lambda is lost if lambda underflows.
    phase = generator_eigenvalues.imag * step
    diagnostics = spectrum.diagnostics
    if diagnostics is not None:
        nyquist, aliasing, signs = _nyquist_aliasing_fields(eigenvalues, time_step=step)
        diagnostics = SpectralDiagnostics(
            eigenvector_condition=diagnostics.eigenvector_condition,
            eigenvalue_sensitivities=diagnostics.eigenvalue_sensitivities[order],
            departure_from_normality=diagnostics.departure_from_normality,
            departure_from_normality_relative=(
                diagnostics.departure_from_normality_relative
            ),
            nyquist_frequency=nyquist,
            aliasing_warning=aliasing,
            sign_of_eigenvalue=signs,
        )
    return KoopmanSpectrum(
        eigenvalues=eigenvalues,
        eigenvectors=spectrum.eigenvectors[:, order],
        magnitudes=eigenvalues.abs(),
        growth_rates=generator_eigenvalues.real,
        frequencies=torch.atan2(phase.sin(), phase.cos()) / (2 * torch.pi * step),
        time_step=step,
        residuals=(None if spectrum.residuals is None else spectrum.residuals[order]),
        diagnostics=diagnostics,
    )


def discrete_spectrum_at_delta_t(
    generator: Tensor,
    delta_t: float,
) -> KoopmanSpectrum:
    """Compute the spectrum of the map ``exp(L Δt)`` of a generator ``L``.

    Parameters
    ----------
    generator : Tensor
        Matrix ``L``.
    delta_t : float
        Interval ``Δt``.

    Returns
    -------
    KoopmanSpectrum
        Spectrum of the map, slowest-decaying mode first.

    Raises
    ------
    ValueError
        If ``delta_t`` is not positive.
    """
    if delta_t <= 0:
        msg = f"delta_t must be positive, got {delta_t}"
        raise ValueError(msg)
    spectrum = discretize_generator_spectrum(
        compute_generator_spectrum(generator), delta_t
    )
    diagnostics = compute_spectral_diagnostics(
        _linalg.matrix_exp(generator * delta_t),
        spectrum.eigenvectors,
        eigenvalues=spectrum.eigenvalues,
        time_step=float(delta_t),
    )
    _warn_if_aliased(diagnostics)
    return replace(spectrum, diagnostics=diagnostics)
