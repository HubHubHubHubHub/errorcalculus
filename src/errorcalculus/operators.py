"""The bias operator L as an operator on functions, and its transport by a diffeomorphism.

For coefficients b (drift, m) and D (diffusion,
m × m, positive semidefinite), possibly depending on the point w,

    (L φ)(w) = Σ_k b_k ∂_k φ + ½ Σ_kl D_kl ∂_kl φ,        Γ(φ, ψ)(w) = Σ_kl D_kl ∂_k φ ∂_l ψ,

and Γ(φ, ψ) = L(φψ) − φ L(ψ) − ψ L(φ). In the language of Bouleau 2003 (chap. II–III), L is the generator A of an
error structure on R^m restricted to C² functions, and the formulas above are the functional calculus of that
generator. Each value is computed by the engine: a second-order model is built at the point, with inputs whose sharps
are the rows of a factor of D and whose biases are b; φ is evaluated on these inputs and A or Γ is read.

The transport θ_u(L) φ = L(φ ∘ u) ∘ u⁻¹ has, at w, the coefficients b′(w) = (A[u_k(V)]) and D′(w) = (Γ[u_k(V), u_l(V)]),
computed by the engine at v = u⁻¹(w) with the coefficients of L at v. Coherence: θ_{v∘u}(L) = θ_v(θ_u(L)).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _scope
from ._real import refuse_complex as _no_complex
from ._core import Model, Quantity, _factorize, _is_number, _symmetrise, covariance_matrix
from ._core import gamma as _gamma
from ._core import gamma_via_bias as _gamma_via_bias
from .errors import (
    CovarianceError,
    FirstOrderError,
    InputError,
    ModelMismatchError,
    NotAnInputError,
    TransportError,
)

__all__ = ["BiasOperator"]


def _symmetric_psd(D: np.ndarray, m: int) -> np.ndarray:
    D = np.asarray(_no_complex(D, "the diffusion", CovarianceError), dtype=float).copy("K")
    if D.shape != (m, m):
        raise CovarianceError(f"the diffusion must have shape ({m}, {m}), got {D.shape}")
    if not np.all(np.isfinite(D)):
        raise CovarianceError("the diffusion must be finite")
    scale = float(np.max(np.abs(D), initial=0.0))
    if float(np.max(np.abs(D - D.T), initial=0.0)) > 1e-12 * scale:
        raise CovarianceError("the diffusion is not symmetric (tolerance 1e-12 relative)")
    return _symmetrise(D)


def _drift(b, m: int) -> np.ndarray:
    b = np.asarray(_no_complex(b, "the drift"), dtype=float).copy("K")  # a copy: the same array may come back
    if b.shape != (m,):
        raise InputError(f"the drift must have shape ({m},), got {b.shape}")
    if not np.all(np.isfinite(b)):
        raise InputError("the drift must be finite")
    return b


class BiasOperator:
    """The operator L of coefficients ``drift`` (m) and ``diffusion`` (m × m), constant or callables ``w -> array``.

    ``apply``, ``gamma`` and ``gamma_via_bias`` take functions of m positional arguments written with the functions of
    errorcalculus; ``transport`` gives θ_u(L) for a diffeomorphism u of R^m with inverse ``inverse``.

    ``BiasOperator.from_inputs(xs)`` is the *theoretical* bias operator of the germ that perturbs the inputs additively:
    ``limits.emergence(F, limits.Germ.from_inputs(xs))`` recovers L F and Γ[F] as the limits of E[ΔF]/s and E[(ΔF)²]/s
    (guarantee G40). Another germ at the same point (Mehler, an asymmetric noise) can have the same Γ and another bias,
    and the practical, symmetric and singular biases are averages over a law of x: they are computed by
    ``errorcalculus.limits.weak_limits``, not by this class (see the page on the four biases).
    """

    def __init__(self, *, drift, diffusion, dimension: int) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)) or dimension < 1:
            raise InputError("dimension must be a positive integer")
        self._m = int(dimension)
        if not callable(drift):
            drift = _drift(drift, self._m)
        if not callable(diffusion):
            diffusion = _symmetric_psd(diffusion, self._m)
            _factorize(diffusion)  # raises CovarianceError if not positive semidefinite
        self._drift = drift
        self._diffusion = diffusion
        self._coef = None

    @classmethod
    def _from_coefficients(cls, coef, dimension: int) -> BiasOperator:
        op = cls.__new__(cls)
        op._m = dimension
        op._drift = op._diffusion = None
        op._coef = coef
        return op

    @classmethod
    def from_inputs(cls, inputs: Sequence[Quantity]) -> BiasOperator:
        """L with constant coefficients: drift = (A[x_i]), diffusion = covariance_matrix(inputs).

        The quantities must be declared inputs of one second-order model.
        """
        qs = list(inputs)
        if not qs:
            raise InputError("from_inputs needs at least one input")
        model = None
        for q in qs:
            if not isinstance(q, Quantity):
                raise NotAnInputError("from_inputs expects declared inputs of a model")
            if model is None:
                model = q._m
            elif q._m is not model:
                raise ModelMismatchError("these quantities belong to two different models")
        if model._order == 1:
            raise FirstOrderError("a first-order model has no bias operator: declare the model with order=2")
        for q in qs:
            if not q._inp:
                raise NotAnInputError("from_inputs expects declared inputs of the model, not derived quantities")
        return cls(drift=np.array([q._a for q in qs]), diffusion=covariance_matrix(qs), dimension=len(qs))

    @property
    def dimension(self) -> int:
        return self._m

    def _point(self, at) -> np.ndarray:
        w = np.atleast_1d(np.asarray(_no_complex(at, "the point"), dtype=float))
        if w.shape != (self._m,):
            raise InputError(f"the point must have {self._m} coordinates")
        if not np.all(np.isfinite(w)):
            raise InputError("the point must be finite")
        return w

    @_scope.entry
    def coefficients(self, *, at) -> tuple[np.ndarray, np.ndarray]:
        """(drift, diffusion) at the point ``at``."""
        with _scope.reading():
            return self._coefficients_impl(at=at)

    def _coefficients_impl(self, *, at) -> tuple[np.ndarray, np.ndarray]:
        w = self._point(at)
        if self._coef is not None:
            b, D = self._coef(w)
        else:
            # copies: the functions may write in their argument
            b = _drift(self._drift(w.copy()) if callable(self._drift) else self._drift, self._m)
            D = self._diffusion(w.copy()) if callable(self._diffusion) else self._diffusion
        return _drift(b, self._m), _symmetric_psd(D, self._m)

    def _inputs_at(self, w: np.ndarray) -> list:
        b, D = _scope.call(self, "coefficients", at=w)
        model = Model(order=2)
        return model._from_factor(w, _factorize(D), b)

    @_scope.entry
    def apply(self, phi, *, at) -> float:
        """(L φ)(at) = Σ drift_k ∂_k φ + ½ Σ diffusion_kl ∂_kl φ."""
        with _scope.reading():
            return self._apply_impl(phi, at=at)

    def _apply_impl(self, phi, *, at) -> float:
        xs = self._inputs_at(self._point(at))
        F = _own(phi(*xs), xs, "phi")
        if isinstance(F, Quantity):
            return F._a
        if _is_number(F):
            return 0.0
        raise InputError("phi must return a scalar")

    @_scope.entry
    def gamma(self, phi, psi=None, *, at) -> float:
        """Γ(φ, ψ)(at) = Σ diffusion_kl ∂_k φ ∂_l ψ (Γ(φ) with ψ omitted)."""
        with _scope.reading():
            return self._gamma_impl(phi, psi, at=at)

    def _gamma_impl(self, phi, psi=None, *, at) -> float:
        xs = self._inputs_at(self._point(at))
        F = _own(phi(*xs), xs, "phi")
        G = F if psi is None else _own(psi(*xs), xs, "psi")
        return _gamma(F, G)

    @_scope.entry
    def gamma_via_bias(self, phi, psi=None, *, at) -> float:
        """L(φψ) − φ L(ψ) − ψ L(φ) at the point: equal to Γ(φ, ψ)."""
        with _scope.reading():
            return self._gamma_via_bias_impl(phi, psi, at=at)

    def _gamma_via_bias_impl(self, phi, psi=None, *, at) -> float:
        xs = self._inputs_at(self._point(at))
        F = _own(phi(*xs), xs, "phi")
        G = F if psi is None else _own(psi(*xs), xs, "psi")
        return _gamma_via_bias(F, G)

    def transport(self, u, *, inverse, check_tol: float = 1e-10) -> BiasOperator:
        """θ_u(L): the operator φ ↦ L(φ ∘ u) ∘ u⁻¹, for a diffeomorphism u of R^m with inverse ``inverse``.

        At each evaluation, ‖u(u⁻¹(w)) − w‖ ≤ check_tol·(1 + ‖w‖) is checked (:class:`TransportError` otherwise);
        u and its inverse take m positional arguments and return m values.
        """
        with _scope.quiet():
            return self._transport_impl(u, inverse=inverse, check_tol=check_tol)

    def _transport_impl(self, u, *, inverse, check_tol: float = 1e-10) -> BiasOperator:
        if not callable(u) or not callable(inverse):
            raise TransportError("u and inverse must be callables")
        _no_complex(check_tol, "check_tol")
        parent = self
        m = self._m

        def coef(w: np.ndarray):
            v = _vector(inverse(*[float(t) for t in w]), m, "inverse")
            uv = _vector(u(*[float(t) for t in v]), m, "u")
            if np.linalg.norm(uv - w) > check_tol * (1.0 + np.linalg.norm(w)):
                raise TransportError("the inverse given is inconsistent with u: ‖u(inverse(w)) − w‖ = "
                                     f"{np.linalg.norm(uv - w):.3g}")
            xs = parent._inputs_at(v)
            U = u(*xs)
            if not isinstance(U, (list, tuple)) or len(U) != m:
                raise TransportError(f"u must map R^{m} to R^{m} (return a sequence of {m} values)")
            for q in U:
                _own(q, xs, "u")
            b = np.array([q._a if isinstance(q, Quantity) else 0.0 for q in U])
            return b, covariance_matrix(U)

        return BiasOperator._from_coefficients(coef, m)


def _own(F, xs, what: str):
    """F, after checking that a quantity returned by ``what`` belongs to the model of the inputs ``xs`` (a quantity
    captured from outside the arguments has its sharp indexed by the sources of another model)."""
    if isinstance(F, Quantity) and xs and F._m is not xs[0]._m:
        raise ModelMismatchError(f"{what} returned a quantity of another model (computed from quantities outside "
                                 "its arguments)")
    return F


def _vector(r, m: int, what: str) -> np.ndarray:
    _no_complex(r, what, TransportError)
    try:
        out = np.asarray(r, dtype=float).copy("K")  # a copy: u and its inverse may return the same array
    except (TypeError, ValueError) as exc:
        raise TransportError(f"{what} must return {m} numbers when called with numbers") from exc
    if out.shape != (m,):
        raise TransportError(f"{what} must map R^{m} to R^{m} (return {m} numbers)")
    return out
