"""Layer 3: error structures. A law, a closed quadratic error form with its carré du champ Γ, and its generator.

**Provisional API (0.3).** This module is new. Its diagnostics are numerical checks, not proofs. Until the API review
announced for 1.0, a minor version may change defaults, tolerances, the strings of statuses and methods, and the
exception raised for an unsupported combination; the changelog will say so.

An error structure is a probability law, a closed quadratic error form with carré du champ Γ, and therefore a domain;
its bias operator A is the generator of that form (Bouleau's structures are symmetric), not an independent datum. A
local formula is not a generator value, and a diagnostic is not a proof. Three objects are kept apart, for a function
f (Bouleau 2003, Remark III.5, p. 35–36):

- the interior differential expression ℒf(x) = a(x) f′(x) + ½ c(x) f″(x) (:meth:`ErrorStructure.local_bias`), defined
  wherever f is twice differentiable, with no claim about the domain;
- the weak form v ↦ −ℰ(f, v) = E[ℒf·v] − B + J (:meth:`ErrorStructure.check_generator`), where B is the outgoing
  boundary part ½[p c f′ v] and J the interior singular part at the kinks of f;
- the value Af of the generator, which exists only when f is in its domain (:meth:`ErrorStructure.bias`; otherwise
  :class:`~errorcalculus.BoundaryError`).

This version covers dimension 1: a law with a density p on an interval ]l, h[ (bounds may be infinite), Γ[u] = c u′²,
and the drift deduced from the law, a = (p c)′/(2p) (the generator is symmetric in L²(P)). In dimension 1, f is in the
domain of the generator if and only if f ∈ L²(P), ℰ[f] < ∞, the flux Q = p c f′ is absolutely continuous,
Q′/(2p) ∈ L²(P), and Q → 0 at every regular end (an end e is regular when ∫ dx/(p c) < ∞ near e); at an end that is
not regular, among them every infinite end, the flux condition follows from the others. :meth:`ErrorStructure.domain`
checks these conditions numerically, function by function.

Nothing here is called ``closable`` or ``is_dirichlet``: the hypotheses of each structure carry a status in
:attr:`ErrorStructure.assumptions` ("by construction", "checked", "declared", "not established", "refuted").
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ._core import Model, Quantity, _is_number
from .compare import _fsum
from .errors import (
    BoundaryError,
    DomainError,
    InputError,
    NonDifferentiableError,
    NonFiniteError,
    StructureError,
    StructureWarning,
)

__all__ = ["ErrorStructure", "OrnsteinUhlenbeck", "Assumption", "Integral", "DomainCheck", "GeneratorCheck",
           "DriftCheck", "STATUSES", "ornstein_uhlenbeck", "uniform", "jacobi", "multiplicative", "lognormal",
           "StructureError", "BoundaryError", "StructureWarning"]

#: The statuses of a hypothesis or of a condition, from the firmest to the gravest. "by construction" (a theorem
#: applies to the factory), "checked" (a numerical check concluded), "declared" (by the user), "not established" (no
#: check concluded), "refuted" (a check or a theorem shows that it fails).
STATUSES = ("by construction", "checked", "declared", "not established", "refuted")
_GRAVITY = {"by construction": 0, "checked": 1, "declared": 2, "not established": 3, "refuted": 4}

_U = 2.0 ** -53
_NODES = 64                 # nodes of the native rule; the check uses half of them
_PANEL = 16                 # nodes per panel of the composite rule (pieces between kinks); the check uses 8
_ZMAX = 13.0                # composite rule of a normal coordinate: |z| ≤ 13 (the rest has mass below 1e-37)
_QUAD_TOL = 1e-6            # relative gap between the rule and its half beyond which an integral is not established
_GAP_TOL = 1e-9             # relative gap of the weak identity, against the scale of its terms
_FLUX_TOL = 1e-10           # a flux below this fraction of p c max|f′| is zero
_REFUTE = 1e-6              # a residual of the weak form above this fraction of its scale refutes the domain
_ONE = np.ones((1, 1))
_ZERO = np.zeros(1)


# ======================================================================================================================
# Reports
# ======================================================================================================================
@dataclass(frozen=True)
class Assumption:
    """The status of one hypothesis: ``name``, ``status`` (one of :data:`STATUSES`), ``source`` (the theorem or the
    check that gives it), ``error`` (the estimated error of a numerical check, None otherwise), ``detail``."""

    name: str
    status: str
    source: str
    error: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class Integral:
    """An integral against the law: ``value``; ``error``, the gap between the rule and the rule with half the nodes
    (None if the rule is not checked); ``method``; ``evaluations`` (calls of the functions through the engine);
    ``status`` ("checked" when the gap is below 1e-6 relatively, beyond four rounding indicators; "not established"
    otherwise); ``message``. The error is an estimate, not a bound."""

    value: float
    error: float | None
    method: str
    evaluations: int
    status: str
    message: str = ""


@dataclass(frozen=True)
class DomainCheck:
    """Whether f is in the domain of the generator, condition by condition (:meth:`ErrorStructure.domain`):
    ``conditions`` (:class:`Assumption` objects named "in_L2", "finite_energy", "bias_in_L2",
    "no_interior_singular_part", "flux_low", "flux_high"), ``status`` (the gravest of their statuses),
    ``evaluations``, ``message``. "checked" is a numerical check, not a proof."""

    conditions: tuple
    status: str
    evaluations: int
    message: str = ""


@dataclass(frozen=True)
class GeneratorCheck:
    """The weak form of the generator tested on g (:meth:`ErrorStructure.check_generator`):
    −ℰ(f, g) = H − B + J, with ``energy`` ℰ(f, g) = ½E[c f′ g′] and ``interior`` H = E[ℒf·g] (two independent
    :class:`Integral` objects), ``boundary`` B = ½[p c f′ g] between the ends (outgoing; 0 at an end that is not
    regular), ``singular`` J = ½ Σ p c [f′] g at the declared ``kinks`` ([f′] = f′(x+) − f′(x−)), ``gap`` =
    ℰ + H − B + J, ``scale`` (the largest absolute value of ℰ, H, B and J), ``status`` ("identity holds", "identity fails", "not
    established") and ``message``."""

    energy: Integral
    interior: Integral
    boundary: float
    singular: float
    kinks: tuple
    gap: float
    scale: float
    status: str
    message: str = ""


@dataclass(frozen=True)
class DriftCheck:
    """A proposed drift b against the drift of the structure a = (p c)′/(2p) (:meth:`ErrorStructure.check_drift`):
    ``max_abs`` (the largest absolute gap b − a at the nodes) and ``at_max``, ``l2`` (‖b − a‖ in L²(P)), ``relative`` (l2/‖a‖, None if
    ‖a‖ = 0), ``error`` (estimated quadrature error of l2), ``status`` ("agrees", "differs", "not established"),
    ``evaluations``, ``message``."""

    max_abs: float
    at_max: float
    l2: float
    relative: float | None
    error: float | None
    status: str
    evaluations: int
    message: str = ""


# ======================================================================================================================
# Laws in dimension 1 (internal): density, native Gauss rule (weights of sum 1), composite rule split at breaks
# ======================================================================================================================
def _golub_welsch(diag, off):
    J = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    x, V = np.linalg.eigh(J)
    w = V[0] ** 2
    return x, w / w.sum()


def _gl_panels(a, b, n, width):
    """Composite Gauss–Legendre nodes and weights (summing to b − a) on [a, b], panels of at most ``width``."""
    k = max(1, int(math.ceil((b - a) / width - 1e-12)))
    t, w = np.polynomial.legendre.leggauss(n)
    edges = np.linspace(a, b, k + 1)
    xs, ws = [], []
    for u, v in zip(edges[:-1], edges[1:]):
        xs.append(0.5 * (u + v) + 0.5 * (v - u) * t)
        ws.append(0.5 * (v - u) * w)
    return np.concatenate(xs), np.concatenate(ws)


class _Normal:
    def __init__(self, m, s):
        self.m, self.s = float(m), float(s)
        self.low, self.high = -math.inf, math.inf
        self.closed = (False, False)
        self.pieces = True

    def density(self, x):
        z = (np.asarray(x, dtype=float) - self.m) / self.s
        return np.exp(-0.5 * z * z) / (self.s * math.sqrt(2.0 * math.pi))

    def log_density(self, x):
        z = (np.asarray(x, dtype=float) - self.m) / self.s
        return -0.5 * z * z - math.log(self.s) - 0.5 * math.log(2.0 * math.pi)

    def rule(self, n):
        z, w = np.polynomial.hermite_e.hermegauss(n)
        return self.m + self.s * z, w / w.sum()

    def piece_rule(self, breaks, n):
        zb = sorted({min(max((b - self.m) / self.s, -_ZMAX), _ZMAX) for b in breaks} | {-_ZMAX, _ZMAX})
        xs, ws = [], []
        for u, v in zip(zb[:-1], zb[1:]):
            if v > u:
                z, w = _gl_panels(u, v, n, 1.0)
                xs.append(z)
                ws.append(w * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi))
        z = np.concatenate(xs)
        return self.m + self.s * z, np.concatenate(ws)

    def describe(self, n):
        return f"Gauss–Hermite, {n} nodes"


class _Uniform:
    def __init__(self, low, high):
        self.low, self.high = float(low), float(high)
        self.closed = (True, True)
        self.pieces = True

    def density(self, x):
        x = np.asarray(x, dtype=float)
        return np.full(x.shape, 1.0 / (self.high - self.low))

    def log_density(self, x):
        x = np.asarray(x, dtype=float)
        return np.full(x.shape, -math.log(self.high - self.low))

    def rule(self, n):
        t, w = np.polynomial.legendre.leggauss(n)
        return 0.5 * (self.low + self.high) + 0.5 * (self.high - self.low) * t, w / w.sum()

    def piece_rule(self, breaks, n):
        pts = [self.low, *breaks, self.high]
        width = (self.high - self.low) / 4.0
        xs, ws = [], []
        for u, v in zip(pts[:-1], pts[1:]):
            x, w = _gl_panels(u, v, n, width)
            xs.append(x)
            ws.append(w / (self.high - self.low))
        return np.concatenate(xs), np.concatenate(ws)

    def describe(self, n):
        return f"Gauss–Legendre, {n} nodes"


class _Beta:
    def __init__(self, a, b):
        self.a, self.b = float(a), float(b)
        self.low, self.high = 0.0, 1.0
        self.closed = (True, True)
        self.pieces = False
        self.logB = math.lgamma(self.a) + math.lgamma(self.b) - math.lgamma(self.a + self.b)

    def density(self, x):
        with np.errstate(all="ignore"):
            return np.exp(self.log_density(x))

    def log_density(self, x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            lx = np.where(self.a == 1.0, 0.0, (self.a - 1.0) * np.log(x))
            l1 = np.where(self.b == 1.0, 0.0, (self.b - 1.0) * np.log1p(-x))
            return lx + l1 - self.logB

    def rule(self, n):
        # Gauss–Jacobi on [−1, 1], weight (1 − t)^α (1 + t)^β, α = b − 1, β = a − 1; x = (1 + t)/2
        al, be = self.b - 1.0, self.a - 1.0
        k = np.arange(n, dtype=float)
        s = 2.0 * k + al + be
        with np.errstate(all="ignore"):
            diag = (be * be - al * al) / (s * (s + 2.0))
        diag[0] = (be - al) / (al + be + 2.0)
        j = np.arange(1, n, dtype=float)
        sj = 2.0 * j + al + be
        with np.errstate(all="ignore"):
            off2 = 4.0 * j * (j + al) * (j + be) * (j + al + be) / (sj * sj * (sj + 1.0) * (sj - 1.0))
        off2[0] = 4.0 * (1.0 + al) * (1.0 + be) / ((2.0 + al + be) ** 2 * (3.0 + al + be))
        t, w = _golub_welsch(diag, np.sqrt(off2))
        return 0.5 * (1.0 + t), w

    def describe(self, n):
        return f"Gauss–Jacobi, {n} nodes"


class _Gamma:
    def __init__(self, k, theta):
        self.k, self.theta = float(k), float(theta)
        self.low, self.high = 0.0, math.inf
        self.closed = (True, False)
        self.pieces = False

    def density(self, x):
        with np.errstate(all="ignore"):
            return np.exp(self.log_density(x))

    def log_density(self, x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            lx = np.where(self.k == 1.0, 0.0, (self.k - 1.0) * np.log(x))
            return lx - x / self.theta - math.lgamma(self.k) - self.k * math.log(self.theta)

    def rule(self, n):
        al = self.k - 1.0
        i = np.arange(n, dtype=float)
        j = np.arange(1, n, dtype=float)
        x, w = _golub_welsch(2.0 * i + al + 1.0, np.sqrt(j * (j + al)))
        return self.theta * x, w

    def describe(self, n):
        return f"generalised Gauss–Laguerre, {n} nodes"


class _ExpImage:
    """Law of y = s₀ exp(σx + β), x under a normal law (internal)."""

    def __init__(self, source, s0, sigma, beta):
        self.src, self.s0, self.sig, self.beta = source, float(s0), float(sigma), float(beta)
        self.low, self.high = 0.0, math.inf
        self.closed = (False, False)
        self.pieces = True

    def phi(self, x):
        return self.s0 * np.exp(self.sig * np.asarray(x, dtype=float) + self.beta)

    def inverse(self, y):
        return (np.log(np.asarray(y, dtype=float) / self.s0) - self.beta) / self.sig

    def log_density(self, y):
        y = np.asarray(y, dtype=float)
        with np.errstate(all="ignore"):
            return self.src.log_density(self.inverse(y)) - np.log(self.sig * y)

    def density(self, y):
        with np.errstate(all="ignore"):
            return np.exp(self.log_density(y))

    def rule(self, n):
        x, w = self.src.rule(n)
        return self.phi(x), w

    def piece_rule(self, breaks, n):
        x, w = self.src.piece_rule([float(self.inverse(b)) for b in breaks], n)
        return self.phi(x), w

    def describe(self, n):
        return f"Gauss–Hermite in the normal source, {n} nodes"


# ======================================================================================================================
# Coefficients (internal; module-level classes so that structures pickle)
# ======================================================================================================================
class _OUCoef:
    def __init__(self, m, gam, k):
        self.m, self.gam, self.k = m, gam, k          # c = γ, a = −k(x − m)/2, k = γ/σ²

    def c(self, x):
        return np.full(np.shape(x), self.gam)

    def a(self, x):
        return -self.k * (np.asarray(x, dtype=float) - self.m) / 2.0


class _ConstCoef:
    def __init__(self, gam):
        self.gam = gam

    def c(self, x):
        return np.full(np.shape(x), self.gam)

    def a(self, x):
        return np.zeros(np.shape(x))


class _NoBoundaryCoef:
    def __init__(self, low, high):
        self.l, self.h = low, high

    def c(self, x):
        x = np.asarray(x, dtype=float)
        return (x - self.l) ** 2 * (self.h - x) ** 2 / (self.h - self.l) ** 2

    def a(self, x):
        x = np.asarray(x, dtype=float)
        return (x - self.l) * (self.h - x) * (self.l + self.h - 2.0 * x) / (self.h - self.l) ** 2


class _JacobiCoef:
    def __init__(self, a, b):
        self.pa, self.pb = a, b

    def c(self, x):
        x = np.asarray(x, dtype=float)
        return x * (1.0 - x)

    def a(self, x):
        return 0.5 * (self.pa - (self.pa + self.pb) * np.asarray(x, dtype=float))


class _GammaCoef:
    def __init__(self, alpha2, k, theta):
        self.al2, self.k, self.th = alpha2, k, theta

    def c(self, x):
        x = np.asarray(x, dtype=float)
        return self.al2 * x * x

    def a(self, x):
        x = np.asarray(x, dtype=float)
        return 0.5 * self.al2 * x * (self.k + 1.0 - x / self.th)


class _ExpImageCoef:
    """Coefficients of the image of a structure (c_X, a_X) by y = s₀ exp(σx + β): c_Y = φ′² c_X, a_Y = φ′ a_X + ½ c_X φ″
    at x = φ⁻¹(y), with φ′ = σy, φ″ = σ²y (internal)."""

    def __init__(self, src_coef, law):
        self.src, self.law = src_coef, law

    def c(self, y):
        y = np.asarray(y, dtype=float)
        x = self.law.inverse(y)
        return (self.law.sig * y) ** 2 * self.src.c(x)

    def a(self, y):
        y = np.asarray(y, dtype=float)
        x = self.law.inverse(y)
        s = self.law.sig
        return s * y * self.src.a(x) + 0.5 * self.src.c(x) * s * s * y


# ======================================================================================================================
# The engine at a point: f, f′, f″
# ======================================================================================================================
def _jet(f, x):
    """(f(x), f′(x), ½f″(x)) by one second-order input of error 1 and bias 0 (internal)."""
    m = Model(order=2)
    (q,) = m._from_factor(np.array([float(x)]), _ONE, _ZERO)
    F = f(q)
    if isinstance(F, Quantity):
        if F._m is not m:
            raise InputError("the function returned a quantity of another model (computed from quantities outside "
                             "its argument)")
        out = (float(F._v), float(sum(F._s.values())), float(F._a))
    elif _is_number(F):
        out = (float(F), 0.0, 0.0)
    else:
        raise InputError("the function must return a scalar (a number or a quantity) when called on a quantity")
    if not all(math.isfinite(v) for v in out):
        raise NonFiniteError(f"the function or its derivatives are not finite at {x!r}")
    return out


def _jets(f, xs):
    J = np.array([_jet(f, x) for x in xs])
    return J[:, 0], J[:, 1], J[:, 2]


def _number(v, name) -> float:
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise InputError(f"{name} must be a real number")
    v = float(v)
    if not math.isfinite(v):
        raise InputError(f"{name} must be finite")
    return v


def _quad_status(vn, vh, rnd):
    gap = abs(vn - vh)
    ok = gap <= _QUAD_TOL * max(abs(vn), abs(vh)) + 4.0 * rnd
    return gap, ("checked" if ok else "not established")


def _integral(h_n, w_n, h_h, w_h, method, evals, what) -> Integral:
    vn, vh = _fsum(w_n * h_n), _fsum(w_h * h_h)
    if not (math.isfinite(vn) and math.isfinite(vh)):
        return Integral(float(vn), None, method, evals, "not established", f"{what}: not finite at the nodes")
    rnd = 2.0 * _U * (_fsum(np.abs(w_n * h_n)) + _fsum(np.abs(w_h * h_h))) * max(len(h_n), 1) ** 0.5
    gap, status = _quad_status(vn, vh, rnd)
    msg = "" if status == "checked" else (f"{what}: the rule and the rule with half the nodes differ by {gap:.3g} "
                                          f"({gap / max(abs(vn), abs(vh), 1e-300):.2g} relatively): the integral may "
                                          "not converge, or the function is not smooth enough (declare its kinks)")
    return Integral(float(vn), float(gap), method, evals, status, msg)


# ======================================================================================================================
# ErrorStructure
# ======================================================================================================================
def _rebuild(cls, state):
    self = object.__new__(cls)
    for k, v in state.items():
        object.__setattr__(self, k, v)
    return self


class ErrorStructure:
    """A symmetric error structure of diffusion type in dimension 1: a law with a density p on ]l, h[, Γ[u] = c u′²,
    the drift a = (p c)′/(2p), the closure of the C¹ functions up to the boundary (reflecting; ``boundary="none"`` on
    ℝ), and the status of its hypotheses.

    Build it with the factories :func:`ornstein_uhlenbeck`, :func:`uniform`, :func:`jacobi`, :func:`multiplicative`,
    :func:`lognormal`. Functions are written with the functions of errorcalculus (their derivatives come from the
    engine, without finite differences) and take one argument. Γ and A are normalised (the gauge ε does not enter a
    structure); :meth:`scaled` multiplies Γ by a weight, kept in :attr:`weights`.
    """

    __slots__ = ("_law", "_coef", "_w", "_weights", "_regular", "_pc_ends", "_boundary", "_assumptions", "_name",
                 "_extra")

    def __init__(self, *args, **kwargs):
        raise TypeError("build an ErrorStructure with the factories of errorcalculus.structures")

    @classmethod
    def _make(cls, *, law, coef, regular, pc_ends, assumptions, name=None, weight=None, extra=None):
        self = object.__new__(cls)
        object.__setattr__(self, "_law", law)
        object.__setattr__(self, "_coef", coef)
        object.__setattr__(self, "_w", 1.0 if weight is None else float(weight))
        object.__setattr__(self, "_weights", None if weight is None else (float(weight),))
        object.__setattr__(self, "_regular", tuple(regular))
        object.__setattr__(self, "_pc_ends", tuple(pc_ends))
        object.__setattr__(self, "_boundary", "none" if (law.low, law.high) == (-math.inf, math.inf) else "reflecting")
        object.__setattr__(self, "_assumptions", dict(assumptions))
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_extra", extra)
        return self

    def __setattr__(self, name, value):
        raise AttributeError("an ErrorStructure is immutable")

    def __delattr__(self, name):
        raise AttributeError("an ErrorStructure is immutable")

    def __reduce__(self):
        return (_rebuild, (type(self), {k: getattr(self, k) for k in ErrorStructure.__slots__}))

    def __repr__(self) -> str:
        l, h = self.support[0]
        w = "" if self._weights is None else f", weights={self._weights}"
        return f"{type(self).__name__}({self._name or 'structure'} on ]{l:g}, {h:g}[{w})"

    # --- attributes -------------------------------------------------------------------------------------------------
    @property
    def dim(self) -> int:
        """Number of coordinates (1 in this version)."""
        return 1

    @property
    def support(self) -> tuple:
        """The interval of the law, as ((l, h),) (bounds may be infinite)."""
        return ((self._law.low, self._law.high),)

    @property
    def core(self) -> str:
        """The core, ``"C1_up_to_boundary"``: the form is the closure of the C¹ functions up to the boundary, without a
        trace condition."""
        return "C1_up_to_boundary"

    @property
    def boundary(self) -> str:
        """The boundary condition, ``"none"`` on ℝ and ``"reflecting"`` on an interval with a finite end (Neumann, no
        trace condition on the form)."""
        return self._boundary

    @property
    def weights(self):
        """The weight of :meth:`ErrorStructure.scaled`, as (w,), or None (Γ and A are multiplied by w), kept apart."""
        return self._weights

    @property
    def assumptions(self):
        """The hypotheses of the structure, a read-only mapping from their names to :class:`Assumption` objects."""
        return MappingProxyType(self._assumptions)

    @property
    def name(self):
        return self._name

    # --- points -----------------------------------------------------------------------------------------------------
    def _point(self, at, *, interior=False) -> float:
        if isinstance(at, bool) or not isinstance(at, numbers.Real):
            raise InputError("at must be a real number")
        x = float(at)
        l, h = self._law.low, self._law.high
        if not math.isfinite(x):
            raise InputError("at must be finite")
        if l < x < h:
            return x
        edge = (x == l and self._law.closed[0]) or (x == h and self._law.closed[1])
        if edge and not interior:
            return x
        if edge:
            raise InputError(f"at = {x!r} is on the boundary: the generator has no value at a point of the boundary "
                             "(use local_bias for the differential expression)")
        raise InputError(f"at = {x!r} is outside the support ]{l!r}, {h!r}[")

    def _c(self, x):
        return self._w * self._coef.c(x)

    def _a(self, x):
        return self._w * self._coef.a(x)

    def _pc(self, x):
        """p c at a point of the closed support; at a finite end, the limit of the product (internal)."""
        for k, e in enumerate((self._law.low, self._law.high)):
            if x == e and self._pc_ends[k] is not None:
                return self._w * self._pc_ends[k]
        return float(self._law.density(x) * self._c(x))

    # --- coefficients -----------------------------------------------------------------------------------------------
    def density(self, *, at) -> float:
        """p(x) (at a finite end of the support, its value or its limit, possibly 0 or infinite)."""
        with np.errstate(all="ignore"):
            return float(self._law.density(self._point(at)))

    def log_density(self, *, at) -> float:
        """log p(x)."""
        with np.errstate(all="ignore"):
            return float(self._law.log_density(self._point(at)))

    def diffusion(self, *, at) -> np.ndarray:
        """c(x) = Γ[I](x), shape (1, 1)."""
        return np.array([[float(self._c(self._point(at)))]])

    def drift(self, *, at) -> np.ndarray:
        """The coefficient a(x) = (p c)′(x)/(2p(x)), shape (1,). It is A[I](x) only if I is in the domain of the
        generator: see ``assumptions["coordinates_in_domain"]``."""
        v = float(self._a(self._point(at)))
        if not math.isfinite(v):
            raise NonFiniteError(f"the drift is not finite at {at!r}")
        return np.array([v])

    def flux(self, f, *, at) -> np.ndarray:
        """The flux p(x) c(x) f′(x), shape (1,); at a finite end, the product of the limit of p c and of f′(e)."""
        x = self._point(at)
        _, d1, _ = _jet(f, x)
        return np.array([self._pc(x) * d1])

    # --- the three objects ------------------------------------------------------------------------------------------
    def gamma(self, f, g=None, *, at) -> float:
        """Γ[f, g](x) = c(x) f′(x) g′(x) (Γ[f] with g omitted): the error variance (quadratic error) at the point."""
        x = self._point(at)
        _, f1, _ = _jet(f, x)
        g1 = f1 if g is None else _jet(g, x)[1]
        return float(self._c(x) * f1 * g1)

    def local_bias(self, f, *, at) -> float:
        """ℒf(x) = a(x) f′(x) + ½ c(x) f″(x): this is the interior differential expression, not the value of the
        generator unless f is in its domain (:meth:`bias`). It is defined where f is twice differentiable; at a kink,
        the engine raises :class:`~errorcalculus.NonDifferentiableError`."""
        x = self._point(at)
        _, f1, h2 = _jet(f, x)
        v = float(self._a(x) * f1 + self._c(x) * h2)
        if not math.isfinite(v):
            raise NonFiniteError(f"the bias expression is not finite at {x!r}")
        return v

    def bias(self, f, *, at, assume_in_domain=False) -> float:
        """Af(x), the value of the generator at an interior point, for f in its domain: f ∈ L²(P), ℰ[f] < ∞, ℒf ∈
        L²(P), no interior singular part, zero flux p c f′ at the regular ends. These conditions are checked
        numerically first (:meth:`domain`); a condition refuted or not established raises
        :class:`~errorcalculus.BoundaryError`. ``assume_in_domain=True`` declares f in the domain (status
        "declared") and skips the check. Then Af(x) = ℒf(x) (:meth:`local_bias`)."""
        x = self._point(at, interior=True)
        if not isinstance(assume_in_domain, bool):
            raise InputError("assume_in_domain must be True or False")
        if not assume_in_domain:
            chk = self.domain(f)
            if chk.status in ("refuted", "not established"):
                bad = [f"{a.name} is {a.status} ({a.detail})" for a in chk.conditions
                       if a.status in ("refuted", "not established")]
                raise BoundaryError("f is not in the domain of the generator, or its membership is not established: "
                                    + "; ".join(bad) + ". Its bias is then a measure, not a function: use "
                                    "local_bias for the interior expression, or check_generator for the weak form "
                                    "(assume_in_domain=True declares f in the domain)")
        return self.local_bias(f, at=x)

    # --- rules ------------------------------------------------------------------------------------------------------
    def _rules(self, nodes, kinks):
        if kinks:
            if not self._law.pieces:
                raise InputError("kinks are not supported on this structure in this version (its density is singular "
                                 "at an end, and the pieces would need a weighted rule)")
            xn, wn = self._law.piece_rule(kinks, _PANEL)
            xh, wh = self._law.piece_rule(kinks, _PANEL // 2)
            return xn, wn, xh, wh, f"composite Gauss–Legendre between the kinks, {_PANEL} nodes per panel ({len(xn)})"
        n = _NODES if nodes is None else nodes
        if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 4:
            raise InputError("nodes must be an integer of at least 4")
        n = int(n)
        xn, wn = self._law.rule(n)
        xh, wh = self._law.rule(n // 2)
        return xn, wn, xh, wh, self._law.describe(n)

    def _kinks(self, kinks):
        try:
            ks = tuple(float(k) for k in kinks)
        except (TypeError, ValueError) as exc:
            raise InputError("kinks must be a sequence of numbers") from exc
        l, h = self._law.low, self._law.high
        for k in ks:
            if not (math.isfinite(k) and l < k < h):
                raise InputError(f"a kink must be a finite interior point of ]{l!r}, {h!r}[, got {k!r}")
        if any(b <= a for a, b in zip(ks[:-1], ks[1:])):
            raise InputError("kinks must be strictly increasing")
        return ks

    # --- integrals --------------------------------------------------------------------------------------------------
    def energy(self, f, g=None, *, kinks=(), nodes=None) -> Integral:
        """ℰ(f, g) = ½ E[c f′ g′] (ℰ[f] with g omitted), by the Gauss rule of the law, checked with half the nodes;
        with ``kinks``, by a composite rule split at them."""
        ks = self._kinks(kinks)
        xn, wn, xh, wh, method = self._rules(nodes, ks)
        vals = []
        for X in (xn, xh):
            _, f1, _ = _jets(f, X)
            g1 = f1 if g is None else _jets(g, X)[1]
            vals.append(0.5 * self._c(X) * f1 * g1)
        ev = (len(xn) + len(xh)) * (1 if g is None else 2)
        return _integral(vals[0], wn, vals[1], wh, method, ev, "energy")

    def _flux_end(self, f, k, f1max):
        """Status of the flux condition at the end k (0: low, 1: high): (Assumption, Q or None) (internal)."""
        e = (self._law.low, self._law.high)[k]
        name = ("flux_low", "flux_high")[k]
        if not self._regular[k]:
            why = "infinite end" if not math.isfinite(e) else "∫ dx/(p c) = ∞ near it"
            return Assumption(name, "by construction", "end that is not regular: the flux condition follows from "
                              "f ∈ L², ℰ[f] < ∞ and ℒf ∈ L²", None, why), None
        pc = self._w * self._pc_ends[k]
        try:
            _, d1, _ = _jet(f, e)
        except (DomainError, NonFiniteError, NonDifferentiableError):
            d1 = None
        if d1 is not None:
            Q = pc * d1
            scale = pc * max(f1max, abs(d1))
            if Q == 0.0 or abs(Q) <= _FLUX_TOL * scale:
                return Assumption(name, "checked", "flux p·c·f′ at the end", None, f"p·c·f′ = {Q:.6g} at {e!r}"), 0.0
            return Assumption(name, "refuted", "flux p·c·f′ at the end", None,
                              f"the boundary flux p·c·f′ is {Q:.6g} at {e!r}, a regular end"), Q
        # f′ is not finite at the end: the limit of p c f′ along points tending to it
        width = (self._law.high - self._law.low)
        seq = []
        for j in range(4, 48, 4):
            x = e + (1 if k == 0 else -1) * width * 2.0 ** -j
            try:
                _, d, _ = _jet(f, x)
            except (DomainError, NonFiniteError, NonDifferentiableError):
                return Assumption(name, "not established", "limit of p·c·f′", None,
                                  f"f is not twice differentiable near {e!r}"), None
            seq.append(float(self._law.density(x) * self._c(x)) * d)
        big = max(abs(q) for q in seq)
        last = seq[-3:]
        if big == 0.0 or abs(last[-1]) <= _FLUX_TOL * big:
            return Assumption(name, "checked", "limit of p·c·f′", None, f"p·c·f′ → 0 at {e!r}"), 0.0
        if max(abs(q - last[-1]) for q in last) <= 1e-6 * abs(last[-1]):
            return Assumption(name, "refuted", "limit of p·c·f′", None,
                              f"the boundary flux p·c·f′ tends to {last[-1]:.6g} at {e!r}, a regular end"), last[-1]
        return Assumption(name, "not established", "limit of p·c·f′", None,
                          f"p·c·f′ does not settle near {e!r} (last values {last[-2]:.3g}, {last[-1]:.3g})"), None

    def domain(self, f, *, nodes=None) -> DomainCheck:
        """Checks numerically whether f is in the domain of the generator, condition by condition: f ∈ L²(P),
        ℰ[f] < ∞, ℒf ∈ L²(P) (Gauss rule of the law, checked with half the nodes), no interior singular part (the
        weak identity −ℰ(f, g) = E[ℒf·g] − B holds for g = 1 and g = the centred coordinate), zero flux p c f′ at
        each regular end (product of the limit of p c and of f′ at the end, or the limit of p c f′ along points
        tending to it). A kink of f whose mass vanishes against both test functions is not seen. "checked" is a
        numerical check, not a proof."""
        xn, wn, xh, wh, method = self._rules(nodes, ())
        conds, ev = [], len(xn) + len(xh)
        try:
            J = [_jets(f, X) for X in (xn, xh)]
        except (DomainError, NonDifferentiableError, NonFiniteError) as exc:
            msg = f"f, f′ or f″ is not defined at a node of the rule ({exc})"
            for nm in ("in_L2", "finite_energy", "bias_in_L2", "no_interior_singular_part"):
                conds.append(Assumption(nm, "not established", method, None, msg))
            f1max = 0.0
            J = None
        if J is not None:
            (f0n, f1n, h2n), (f0h, f1h, h2h) = J
            cn, ch = self._c(xn), self._c(xh)
            Ln = self._a(xn) * f1n + cn * h2n
            Lh = self._a(xh) * f1h + ch * h2h
            f1max = float(max(np.max(np.abs(f1n)), np.max(np.abs(f1h))))
            for nm, hn, hh in (("in_L2", f0n * f0n, f0h * f0h), ("finite_energy", 0.5 * cn * f1n * f1n,
                                                                  0.5 * ch * f1h * f1h),
                               ("bias_in_L2", Ln * Ln, Lh * Lh)):
                I = _integral(hn, wn, hh, wh, method, ev, nm)
                conds.append(Assumption(nm, I.status, f"{method}, checked with half the nodes", I.error,
                                        f"integral {I.value:.6g}" + (f"; {I.message}" if I.message else "")))
        ends = [self._flux_end(f, k, f1max) for k in (0, 1)]
        if J is not None:
            if any(a.status == "not established" for a, _ in ends):
                conds.append(Assumption("no_interior_singular_part", "not established", "weak identity", None,
                                        "the flux at an end is not established"))
            else:
                mean = _fsum(wn * xn)
                worst = None
                for g0n, g1n, g0h, g1h, ge in ((1.0, 0.0, 1.0, 0.0, (1.0, 1.0)),
                                               (xn - mean, 1.0, xh - mean, 1.0,
                                                (self._law.low - mean, self._law.high - mean))):
                    Bg = 0.0
                    for k in (0, 1):
                        Q = ends[k][1]
                        if Q:
                            Bg += (0.5 if k == 1 else -0.5) * Q * ge[k]
                    rn_terms = (0.5 * cn * f1n * g1n, Ln * g0n)
                    rh_terms = (0.5 * ch * f1h * g1h, Lh * g0h)
                    rn = _fsum(wn * rn_terms[0]) + _fsum(wn * rn_terms[1]) - Bg
                    rh = _fsum(wh * rh_terms[0]) + _fsum(wh * rh_terms[1]) - Bg
                    sc = _fsum(np.abs(wn * rn_terms[0])) + _fsum(np.abs(wn * rn_terms[1])) + abs(Bg)
                    rnd = 2.0 * _U * sc * len(xn) ** 0.5
                    if abs(rn) <= _GAP_TOL * sc + 4.0 * rnd and abs(rh) <= _QUAD_TOL * sc + 4.0 * rnd:
                        st_ = "checked"
                    elif abs(rn) > _REFUTE * sc and abs(rn - rh) <= 0.1 * abs(rn):
                        st_ = "refuted"
                    else:
                        st_ = "not established"
                    if worst is None or _GRAVITY[st_] > _GRAVITY[worst[0]]:
                        worst = (st_, rn, sc)
                st_, rn, sc = worst
                detail = (f"residual of the weak identity {rn:.3g} against a scale {sc:.3g}"
                          + ("" if st_ == "checked" else ": f may have a kink (its derivative jumps), or ℒf may not "
                             "converge"))
                conds.append(Assumption("no_interior_singular_part", st_, "weak identity for g = 1 and g = x − E[x]",
                                        abs(rn), detail))
        conds.extend(a for a, _ in ends)
        status = max((a.status for a in conds), key=_GRAVITY.__getitem__)
        msg = "; ".join(f"{a.name}: {a.status} ({a.detail})" for a in conds if a.status in ("refuted",
                                                                                            "not established"))
        return DomainCheck(tuple(conds), status, ev + 4, msg)

    def check_generator(self, f, g, *, kinks=(), nodes=None) -> GeneratorCheck:
        """The weak form of the generator, tested on g: −ℰ(f, g) = H − B + J, with ℰ(f, g) = ½E[c f′ g′],
        H = E[ℒf·g] (on the pieces between the kinks), B = ½[p c f′ g] between the ends (outgoing; taken as 0 at an
        end that is not regular), J = ½ Σ p c [f′] g at the declared ``kinks``. The two integrals are computed
        independently (Gauss rule of the law; with kinks, a composite rule split at them), each checked with half the
        nodes. A kink that is not declared shows in the gap, unless its mass vanishes against g."""
        ks = self._kinks(kinks)
        xn, wn, xh, wh, method = self._rules(nodes, ks)
        en, hn = [], []
        for X in (xn, xh):
            _, f1, h2 = _jets(f, X)
            g0, g1, _ = _jets(g, X)
            en.append(0.5 * self._c(X) * f1 * g1)
            hn.append((self._a(X) * f1 + self._c(X) * h2) * g0)
        ev = 2 * (len(xn) + len(xh))
        E = _integral(en[0], wn, en[1], wh, method, ev, "energy")
        H = _integral(hn[0], wn, hn[1], wh, method, ev, "interior part E[ℒf·g]")
        B, msgs = 0.0, []
        for k, sign in ((0, -0.5), (1, 0.5)):
            if not self._regular[k]:
                continue
            e = (self._law.low, self._law.high)[k]
            try:
                _, d1, _ = _jet(f, e)
                g0 = _jet(g, e)[0]
            except (DomainError, NonFiniteError, NonDifferentiableError) as exc:
                msgs.append(f"f or g is not defined at the regular end {e!r} ({exc}): boundary part not computed")
                continue
            B += sign * self._w * self._pc_ends[k] * d1 * g0
        J = 0.0
        for xk in ks:
            d = max(abs(xk), (self._law.high - self._law.low) if math.isfinite(self._law.high - self._law.low)
                    else 1.0) * 2.0 ** -26
            _, r1, r2 = _jet(f, xk + d)
            _, l1, l2 = _jet(f, xk - d)
            jump = (r1 - 2.0 * d * r2) - (l1 + 2.0 * d * l2)      # one-sided derivatives, first-order corrected
            J += 0.5 * self._pc(xk) * jump * _jet(g, xk)[0]
        gap = E.value + H.value - B + J
        scale = max(abs(E.value), abs(H.value), abs(B), abs(J))
        if msgs or E.status != "checked" or H.status != "checked":
            status = "not established"
            msgs += [m for m in (E.message, H.message) if m]
        elif abs(gap) <= _GAP_TOL * scale + 4.0 * ((E.error or 0.0) + (H.error or 0.0)):
            status = "identity holds"
        else:
            status = "identity fails"
            msgs.append(f"the weak identity −ℰ(f, g) = E[ℒf·g] − B + J fails by {gap:.3g} (scale {scale:.3g})")
        if status != "identity holds" and not ks:
            msgs.append("if f has kinks (points where its derivative jumps), declare them with kinks=(...)")
        return GeneratorCheck(E, H, float(B), float(J), ks, float(gap), float(scale), status, "; ".join(msgs))

    def check_drift(self, drift, *, nodes=None) -> DriftCheck:
        """Compares a proposed drift b (a function of the point, vectorised or not) with the drift of the structure,
        a = (p c)′/(2p), at the nodes of the Gauss rule of the law: the largest gap, and ‖b − a‖ in L²(P) (checked
        with half the nodes)."""
        if not callable(drift):
            raise InputError("drift must be a callable")
        xn, wn, xh, wh, method = self._rules(nodes, ())

        def values(X):
            try:
                b = np.asarray(drift(X), dtype=float)
            except Exception:   # noqa: BLE001 — a scalar function: called point by point below
                b = None
            if b is None or b.shape != X.shape:
                b = np.array([float(drift(float(x))) for x in X])
            if not np.all(np.isfinite(b)):
                raise NonFiniteError("the proposed drift is not finite at some nodes")
            return b

        bn, bh = values(xn), values(xh)
        an, ah = self._a(xn), self._a(xh)
        D = _integral((bn - an) ** 2, wn, (bh - ah) ** 2, wh, method, len(xn) + len(xh), "‖b − a‖²")
        Na = math.sqrt(max(_fsum(wn * an * an), 0.0))
        Nb = math.sqrt(max(_fsum(wn * bn * bn), 0.0))
        l2 = math.sqrt(max(D.value, 0.0))
        i = int(np.argmax(np.abs(bn - an)))
        err = None if D.error is None else math.sqrt(D.error)
        if D.status != "checked":
            status = "not established"
        elif l2 <= 1e-10 * max(Na, Nb) + (err or 0.0) or l2 == 0.0:
            status = "agrees"
        else:
            status = "differs"
        return DriftCheck(float(np.abs(bn - an)[i]), float(xn[i]), l2, (l2 / Na) if Na > 0 else None, err, status,
                          len(xn) + len(xh), D.message)

    # --- constructions ----------------------------------------------------------------------------------------------
    def scaled(self, weight) -> ErrorStructure:
        """(P, wΓ): Γ and the drift multiplied by w > 0, the law unchanged; the weight is kept in :attr:`weights`
        (multiplied when scaled again), never folded silently."""
        w = _number(weight, "weight")
        if not w > 0.0:
            raise InputError("the weight must be positive")
        new = _rebuild(type(self), {k: getattr(self, k) for k in ErrorStructure.__slots__})
        object.__setattr__(new, "_w", self._w * w)
        object.__setattr__(new, "_weights", (self._w * w,))
        return new


class OrnsteinUhlenbeck(ErrorStructure):
    """The Ornstein–Uhlenbeck structure on N(m, σ²) with Γ[I] = γ (Bouleau 2003, Example III.2, p. 34, for m = 0 and
    σ = γ = 1): drift −(γ/σ²)(x − m)/2, generator symmetric on ℝ. Built by :func:`ornstein_uhlenbeck`."""

    __slots__ = ()

    def semigroup(self, f, *, tau, at, nodes=None) -> float:
        """P_τ f(x), the semigroup of the structure: the Mehler formula of N(m, σ²) at the time τγ/σ² (times the
        weight of :meth:`ErrorStructure.scaled`), computed by :func:`errorcalculus.limits.ou_semigroup` (Gauss–Hermite, checked with
        half the nodes). ``f`` receives the points as an array."""
        from . import limits as _lim
        m, s, gam = self._extra
        t = _lim._tau_of(tau)
        return _lim.ou_semigroup(f, tau=t * ((self._w * gam) / (s * s)), at=at, mean=m, std=s, nodes=nodes)


# ======================================================================================================================
# Factories
# ======================================================================================================================
def _common(closable_source, in_domain, identity_energy="∫ p c < ∞"):
    return {
        "normalized": Assumption("normalized", "by construction", "parametric law"),
        "closable": Assumption("closable", "by construction", closable_source),
        "identity_energy_finite": Assumption("identity_energy_finite", "by construction", identity_energy),
        "reflecting_closure": Assumption("reflecting_closure", "by construction",
                                         "dimension 1: closure of the C¹ functions up to the boundary, no trace "
                                         "condition"),
        "coordinates_in_domain": in_domain,
    }


_HAMZA = ("p and c continuous, p > 0 inside (Hamza's criterion: Bouleau 2003, Proposition III.21 and Example III.22, "
          "p. 46–47)")


def _gamma_arg(gamma, default):
    if gamma is None:
        return default
    g = _number(gamma, "gamma")
    if g < 0.0:
        raise StructureError("Γ[I] = gamma must be non-negative (an error variance)")
    return g


def _warn_null(g, what):
    if g == 0.0:
        import warnings
        warnings.warn(f"{what}: Γ ≡ 0 on a diffuse law is admitted (the null form), but no error is carried",
                      StructureWarning, stacklevel=3)


def ornstein_uhlenbeck(*, mean=0.0, std=1.0, gamma=None) -> OrnsteinUhlenbeck:
    """The Ornstein–Uhlenbeck structure: the law N(mean, std²), Γ[I] = ``gamma`` (σ² by default, a separate parameter
    of the law: the log-normal structure needs Γ[I] = 1 on N(0, t)), drift a(x) = −(γ/σ²)(x − m)/2, generator
    Af = a f′ + (γ/2) f″ on ℝ (Bouleau 2003, Example III.2, p. 34: Af = ½f″ − ½x f′, 𝒟A = {f ∈ L²: f″ − x f′ ∈ L²}).
    I is in the domain of the generator. ``std = 0`` (a Dirac law) is refused."""
    m = _number(mean, "mean")
    s = _number(std, "std")
    if s < 0.0:
        raise InputError("std must be non-negative")
    gam = _gamma_arg(gamma, s * s)
    if s == 0.0:
        if gam > 0.0:
            raise StructureError("a Dirac law with Γ ≠ 0 is not an error structure (Bouleau 2003, Remark V.1, p. 74: "
                                 "an erroneous quantity is random)")
        raise StructureError("a Dirac law (with Γ = 0) is admissible, but laws with atoms are outside the perimeter "
                             "of this version")
    _warn_null(gam, "ornstein_uhlenbeck")
    indom = Assumption("coordinates_in_domain", "by construction", "Bouleau 2003, Example III.2, p. 34",
                       detail="I ∈ L², I″ − (x − m) I′/σ² ∈ L²")
    return OrnsteinUhlenbeck._make(law=_Normal(m, s), coef=_OUCoef(m, gam, gam / (s * s)), regular=(False, False),
                                   pc_ends=(None, None), name="ornstein_uhlenbeck",
                                   assumptions=_common("Bouleau 2003, Example III.2, p. 34 (Chapter II)", indom),
                                   extra=(m, s, gam))


def uniform(low, high, *, gamma=None) -> ErrorStructure:
    """The uniform law on [low, high] with one of two structures, which have the same law and different biases;
    ``gamma`` is required:

    - a number γ ≥ 0: Γ[u] = γ u′² (Bouleau 2003, Example III.3, p. 34), drift 0; the ends are regular, so that
      f ∈ 𝒟A needs f′(low) = f′(high) = 0 (Remark III.5, p. 36) — I is NOT in the domain: its bias is the measure
      (γ/2(h − l))(δ_low − δ_high);
    - ``"no_boundary"``: Γ[u] = (x − l)²(h − x)²u′²/(h − l)², the structure without border terms (Bouleau 2003,
      § VI.1.1, Lemma VI.2, p. 93–95, on [0, 1]): A[I] = (x − l)(h − x)(l + h − 2x)/(h − l)², and I is in the domain.
    """
    l = _number(low, "low")
    h = _number(high, "high")
    if gamma is None:
        raise InputError("uniform needs gamma: a number γ (Γ[u] = γ u′², Neumann: I is not in the domain of the "
                         "generator, its bias lives on the boundary) or gamma='no_boundary' (Γ[u] = (x − l)²(h − x)²"
                         "u′²/(h − l)², no border terms: A[I] = (x − l)(h − x)(l + h − 2x)/(h − l)²); the two have the "
                         "same law and different biases")
    if not h > l:
        raise StructureError("the support is empty: high must be larger than low")
    law = _Uniform(l, h)
    if isinstance(gamma, str):
        if gamma != "no_boundary":
            raise InputError("gamma must be a number or 'no_boundary'")
        indom = Assumption("coordinates_in_domain", "by construction", "Bouleau 2003, Lemma VI.2, p. 94",
                           detail="the ends are not regular (∫ dx/(p c) = ∞)")
        return ErrorStructure._make(law=law, coef=_NoBoundaryCoef(l, h), regular=(False, False), pc_ends=(0.0, 0.0),
                                    name="uniform without border terms",
                                    assumptions=_common("Bouleau 2003, § VI.1.1, p. 93–95", indom))
    g = _gamma_arg(gamma, None)
    _warn_null(g, "uniform")
    pc = g / (h - l)
    if g > 0.0:
        indom = Assumption("coordinates_in_domain", "refuted", "Bouleau 2003, Example III.3 and Remark III.5, p. 34–36",
                           detail=f"the flux p·c·I′ = {pc:.6g} at both ends, which are regular")
    else:
        indom = Assumption("coordinates_in_domain", "by construction", "null form")
    return ErrorStructure._make(law=law, coef=_ConstCoef(g), regular=(g > 0.0, g > 0.0), pc_ends=(pc, pc),
                                name="uniform", assumptions=_common("Bouleau 2003, Example III.3, p. 34", indom))


def jacobi(a, b) -> ErrorStructure:
    """The Jacobi (Wright–Fisher) structure: the law Beta(a, b) on [0, 1], Γ[I] = x(1 − x), drift
    ½(a − (a + b)x). p c = xᵃ(1 − x)ᵇ/B(a, b) → 0 at both ends, even where p diverges (a < 1 or b < 1), so that the
    flux of I vanishes and I is in the domain; the end 0 is regular when a < 1 (then f ∈ 𝒟A needs p c f′ → 0 there:
    √x under Beta(½, 1) has the flux ¼ and is refused), and likewise 1 when b < 1. ℰ[I] = ab/(2(a + b)(a + b + 1))."""
    pa, pb = _number(a, "a"), _number(b, "b")
    if not (pa > 0.0 and pb > 0.0):
        raise InputError("a and b must be positive")
    indom = Assumption("coordinates_in_domain", "by construction", "p c I′ = xᵃ(1 − x)ᵇ/B(a, b) → 0 at both ends",
                       detail="A[I] = (a − (a + b)x)/2 is bounded")
    return ErrorStructure._make(law=_Beta(pa, pb), coef=_JacobiCoef(pa, pb), regular=(pa < 1.0, pb < 1.0),
                                pc_ends=(0.0, 0.0), name=f"jacobi({pa:g}, {pb:g})",
                                assumptions=_common(_HAMZA, indom))


def multiplicative(law, *, alpha, shape=None, scale=1.0) -> ErrorStructure:
    """A constant proportional error, Γ[I] = α²x², on a law of durations on ]0, ∞[ (Bouleau 2003, § VII.1.1 d),
    p. 140): ``law="exponential"`` (scale θ) or ``law="gamma"`` (``shape`` k and ``scale`` θ). The drift deduced from
    the law is a(x) = ½α²x(k + 1 − x/θ) (α²x(2 − x)/2 for the exponential of mean 1). Both ends are not regular (p c
    ~ x^{k+1} at 0, exponentially small at ∞); I is in the domain."""
    if law == "exponential":
        if shape is not None:
            raise InputError("the exponential law has no shape parameter (use law='gamma')")
        k = 1.0
    elif law == "gamma":
        if shape is None:
            raise InputError("law='gamma' needs shape=")
        k = _number(shape, "shape")
        if not k > 0.0:
            raise InputError("shape must be positive")
    else:
        raise InputError("law must be 'exponential' or 'gamma' in this version")
    th = _number(scale, "scale")
    if not th > 0.0:
        raise InputError("scale must be positive")
    al = _number(alpha, "alpha")
    _warn_null(al, "multiplicative")
    indom = Assumption("coordinates_in_domain", "by construction", "ends not regular; a(x) polynomial, in L²",
                       detail="Bouleau 2003, § VII.1.1 d), p. 140")
    return ErrorStructure._make(law=_Gamma(k, th), coef=_GammaCoef(al * al, k, th), regular=(False, False),
                                pc_ends=(0.0, None), name=f"multiplicative({law})",
                                assumptions=_common(_HAMZA, indom))


def lognormal(*, s0, sigma, r, t) -> ErrorStructure:
    """The homogeneous log-normal structure of Bouleau 2003, § VII.1.1, p. 139–140: the image of the
    Ornstein–Uhlenbeck structure (N(0, t), Γ[I] = 1) — built as ``ornstein_uhlenbeck(std=√t).scaled(1/t)``, whose
    weight 1/t is kept in :attr:`ErrorStructure.weights` — by x ↦ s₀ exp(σx + (r − σ²/2)t). Γ[I](y) = σ²y² and
    A[I](y) = (y/2)(σ²/2 + r − log(y/s₀)/t) (p. 140 e)); the domain of the generator is transported (f is in it when
    f∘φ is in that of the source). σ = 0 (a Dirac law) is refused."""
    a0, sg, rr, tt = _number(s0, "s0"), _number(sigma, "sigma"), _number(r, "r"), _number(t, "t")
    if not (a0 > 0.0 and tt > 0.0):
        raise InputError("s0 and t must be positive")
    if sg == 0.0:
        raise StructureError("sigma = 0 makes the law a Dirac mass: laws with atoms are outside the perimeter of this "
                             "version")
    src = ornstein_uhlenbeck(std=math.sqrt(tt)).scaled(1.0 / tt)
    sg = abs(sg)                                           # the law and Γ depend on σ² only (the source is symmetric)
    law = _ExpImage(src._law, a0, sg, (rr - sg * sg / 2.0) * tt)
    coef = _ExpImageCoef(src._coef, law)                   # the weight 1/t of the source is the structure's weight
    indom = Assumption("coordinates_in_domain", "by construction", "Bouleau 2003, § VII.1.1 e), p. 140",
                       detail="the ends 0 and ∞ are not regular")
    return ErrorStructure._make(law=law, coef=coef, regular=(False, False), pc_ends=(None, None),
                                name="lognormal", weight=src._w,
                                assumptions=_common("image of the Ornstein–Uhlenbeck structure (p. 140 a))", indom))
