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
The ``evaluations`` of a report count the calls of the user's functions (a vectorised call counts once).
"""

from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import _densities as _dens
from ._core import Model, Quantity, _check_name, _is_number
from .compare import _fsum
from .errors import (
    BoundaryError,
    DomainError,
    FirstOrderError,
    InputError,
    NonDifferentiableError,
    NonFiniteError,
    StructureError,
    StructureWarning,
    UncertifiedError,
)
from .operators import BiasOperator

__all__ = ["ErrorStructure", "OrnsteinUhlenbeck", "ProductStructure", "Assumption", "Integral", "DomainCheck",
           "GeneratorCheck", "DriftCheck", "STATUSES", "ornstein_uhlenbeck", "uniform", "jacobi", "multiplicative",
           "lognormal", "product", "StructureError", "BoundaryError", "StructureWarning"]

#: The statuses of a hypothesis or of a condition, from the firmest to the gravest. "by construction" (a theorem
#: applies to the factory), "checked" (a numerical check concluded), "declared" (by the user), "not established" (no
#: check concluded), "refuted" (a check or a theorem shows that it fails).
STATUSES = ("by construction", "checked", "declared", "not established", "refuted")
_GRAVITY = {"by construction": 0, "checked": 1, "declared": 2, "not established": 3, "refuted": 4}

_U = 2.0 ** -53
_NODES = 64                 # nodes of the native rule; the check uses half of them
_PANEL = 16                 # nodes per panel of the composite rule (pieces between kinks); the check uses 8
_ZMAX = 13.0                # composite rule of a normal coordinate: |z| ≤ 13; its check covers |z| ≤ 26
_QUAD_TOL = 1e-6            # relative gap between the rule and its check beyond which an integral is not established
_GAP_TOL = 1e-9             # relative gap of the weak identity, against the scale of its terms
_FLUX_TOL = 1e-10           # a flux below this fraction of its scale is zero
_REFUTE = 1e-6              # a residual of the weak form above this fraction of its scale refutes the domain
_MOMENT_TOL = 1e-9          # relative error of a known moment beyond which a Gauss rule is not trusted
_KINK_ROUND = 2.0 ** 10     # ulps of the derivatives below which a gap of the kink search is rounding
_TINY_DERIV = 2.0 ** -960   # derivatives below this carry no relative accuracy (near the subnormal range)
_TAIL_TOL = 1e-8            # share of an integral at the outermost nodes of a density rule beyond which it may diverge
_ONE = np.ones((1, 1))
_ZERO = np.zeros(1)
_UNDEFINED = (DomainError, NonFiniteError, NonDifferentiableError)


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
    """An integral against the law: ``value``; ``error``, the gap between the rule and its check (the Gauss rule with
    half the nodes; with kinks, the composite rule with half the nodes on a window twice as wide for an unbounded
    support), None if not computed; ``method``; ``evaluations``; ``status`` ("checked" when the gap is below 1e-6
    relatively, beyond four rounding indicators, and the rule integrates a known moment of the law; "not established"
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
    ℰ + H − B + J, ``scale`` (the largest absolute value of ℰ, H, B and J), ``status`` ("identity holds", "identity
    fails", "not established") and ``message``. A part that could not be computed is NaN (and the status is "not
    established"): it is never replaced by 0."""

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
    ``max_abs`` (the largest absolute gap b − a at the nodes) and ``at_max``, ``l2`` (‖b − a‖ in L²(P)), ``relative``
    (l2/‖a‖, None if ‖a‖ = 0), ``error`` (estimated quadrature error of l2), ``status`` ("agrees", "differs", "not
    established"), ``evaluations``, ``message``."""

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


def _bounded_pieces(law, breaks, n, scale):
    """Composite rule on [low, high] split at the breaks, weighted by the density (internal)."""
    pts = [law.low, *breaks, law.high]
    width = (law.high - law.low) / 4.0
    xs, ws = [], []
    for u, v in zip(pts[:-1], pts[1:]):
        x, w = _gl_panels(u, v, n, width)
        xs.append(x)
        ws.append(w * scale(x))
    return np.concatenate(xs), np.concatenate(ws)


class _Normal:
    moment_exact = None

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

    def piece_rule(self, breaks, n, wide=False):
        zm = 2.0 * _ZMAX if wide else _ZMAX
        zb = sorted({min(max((b - self.m) / self.s, -zm), zm) for b in breaks} | {-zm, zm})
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
    moment_exact = None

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

    def piece_rule(self, breaks, n, wide=False):
        return _bounded_pieces(self, breaks, n, lambda x: np.full(x.shape, 1.0 / (self.high - self.low)))

    def describe(self, n):
        return f"Gauss–Legendre, {n} nodes"


class _Beta:
    def __init__(self, a, b):
        self.a, self.b = float(a), float(b)
        self.low, self.high = 0.0, 1.0
        self.closed = (True, True)
        self.pieces = self.a >= 1.0 and self.b >= 1.0         # bounded density: a composite rule is accurate
        self.logB = math.lgamma(self.a) + math.lgamma(self.b) - math.lgamma(self.a + self.b)
        s = self.a + self.b
        self.moment_exact = (self.a / s) * (self.b / (s + 1.0))  # E[x(1 − x)], ratios first (no underflow)

    def moment_fn(self, x):
        return x * (1.0 - x)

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
        # Gauss–Jacobi on [−1, 1], weight (1 − t)^α (1 + t)^β, α = b − 1, β = a − 1, x = (1 + t)/2; the recurrence is
        # written with a, b and a + b so that small parameters are not lost in a − 1, b − 1
        a, b = self.a, self.b
        ab = a + b
        k = np.arange(1, n, dtype=float)
        s = 2.0 * (k - 1.0) + ab                       # 2k + α + β
        diag = np.empty(n)
        diag[0] = (a - b) / ab
        diag[1:] = ((a - b) / s) * ((ab - 2.0) / (s + 2.0))
        off2 = np.empty(n - 1)
        off2[0] = 4.0 * (a / ab) * (b / ab) / (ab + 1.0)
        j = np.arange(2, n, dtype=float)
        sj = 2.0 * (j - 1.0) + ab
        off2[1:] = 4.0 * j * (j - 1.0 + b) * (j - 1.0 + a) * (j - 2.0 + ab) / (sj * sj * (sj + 1.0) * (sj - 1.0))
        t, w = _golub_welsch(diag, np.sqrt(off2))
        return 0.5 * (1.0 + t), w

    def piece_rule(self, breaks, n, wide=False):
        return _bounded_pieces(self, breaks, n, self.density)

    def describe(self, n):
        return f"Gauss–Jacobi, {n} nodes"


class _Gamma:
    def __init__(self, k, theta):
        self.k, self.theta = float(k), float(theta)
        self.low, self.high = 0.0, math.inf
        self.closed = (True, False)
        self.pieces = self.k >= 1.0                             # density bounded at 0
        self.moment_exact = self.k * self.theta                 # E[x]

    def moment_fn(self, x):
        return x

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

    def piece_rule(self, breaks, n, wide=False):
        X = self.theta * (self.k + 40.0 + 10.0 * math.sqrt(self.k))
        top = 2.0 * X if wide else X
        pts = [0.0, *[b for b in breaks if b < top], top]
        xs, ws = [], []
        for u, v in zip(pts[:-1], pts[1:]):
            x, w = _gl_panels(u, v, n, X / 32.0)
            xs.append(x)
            ws.append(w * self.density(x))
        return np.concatenate(xs), np.concatenate(ws)

    def describe(self, n):
        return f"generalised Gauss–Laguerre, {n} nodes"


class _ExpImage:
    """Law of y = s₀ exp(σx + β), x under a normal law (internal)."""

    moment_exact = None

    def __init__(self, source, s0, sigma, beta):
        self.src, self.s0, self.sig, self.beta = source, float(s0), float(sigma), float(beta)
        self.low, self.high = 0.0, math.inf
        self.closed = (True, False)                     # coefficients have limits at 0; the generator has no value
        self.pieces = True

    def phi(self, x):
        return self.s0 * np.exp(self.sig * np.asarray(x, dtype=float) + self.beta)

    def inverse(self, y):
        with np.errstate(all="ignore"):
            return (np.log(np.asarray(y, dtype=float) / self.s0) - self.beta) / self.sig

    def log_density(self, y):
        y = np.asarray(y, dtype=float)
        with np.errstate(all="ignore"):
            out = self.src.log_density(self.inverse(y)) - np.log(self.sig * y)
        return np.where(y == 0.0, -np.inf, out)

    def density(self, y):
        with np.errstate(all="ignore"):
            return np.exp(self.log_density(y))

    def rule(self, n):
        x, w = self.src.rule(n)
        return self.phi(x), w

    def piece_rule(self, breaks, n, wide=False):
        x, w = self.src.piece_rule([float(self.inverse(b)) for b in breaks], n, wide)
        return self.phi(x), w

    def describe(self, n):
        return f"Gauss–Hermite in the normal source, {n} nodes"


def _moments(law):
    """(mean, variance, nodes) of an internal law, by its rule of 64 nodes (internal, for the flags of a Law)."""
    x, w = law.rule(64)
    m1 = _fsum(w * x)
    return m1, _fsum(w * (x - m1) ** 2), x


_Normal.sample = lambda self, rng, size: self.m + self.s * rng.standard_normal(size)
_Uniform.sample = lambda self, rng, size: rng.uniform(self.low, self.high, size)
_Beta.sample = lambda self, rng, size: rng.beta(self.a, self.b, size)
_Gamma.sample = lambda self, rng, size: rng.gamma(self.k, self.theta, size)
_ExpImage.sample = lambda self, rng, size: self.phi(self.src.sample(rng, size))
for _cls in (_Normal, _Uniform, _Beta, _Gamma, _ExpImage):
    _cls.moments = _moments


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
        return ((x - self.l) * (self.h - x) / (self.h - self.l)) ** 2

    def a(self, x):
        x = np.asarray(x, dtype=float)
        L = self.h - self.l
        return ((x - self.l) / L) * ((self.h - x) / L) * (self.l + self.h - 2.0 * x)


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
    at x = φ⁻¹(y), with φ′ = σy, φ″ = σ²y; both tend to 0 at y = 0 (internal)."""

    def __init__(self, src_coef, law):
        self.src, self.law = src_coef, law

    def c(self, y):
        y = np.asarray(y, dtype=float)
        with np.errstate(all="ignore"):
            out = (self.law.sig * y) ** 2 * self.src.c(self.law.inverse(y))
        return np.where(y == 0.0, 0.0, out)

    def a(self, y):
        y = np.asarray(y, dtype=float)
        x = self.law.inverse(y)
        s = self.law.sig
        with np.errstate(all="ignore"):
            out = s * y * self.src.a(x) + 0.5 * self.src.c(x) * s * s * y
        return np.where(y == 0.0, 0.0, out)


class _UserGamma:
    """c = Γ[I] given by the user (internal): values on arrays (one vectorised call, or point by point)."""

    def __init__(self, gamma):
        self.gamma = gamma

    def c(self, x):
        X = np.asarray(x, dtype=float)
        return _dens._evaluate(self.gamma, X.reshape(-1)).reshape(X.shape)


class _DensityCoef(_UserGamma):
    """c = gamma(x), a = ½c′ + ½c (log p)′ for a law given by its density (internal): c′ and (log p)′ by the engine,
    point by point (an input of error 1), memoised on the last arrays of nodes."""

    def __init__(self, gamma, q, is_log, ends):
        super().__init__(gamma)
        self.q, self.is_log, self.ends = q, is_log, tuple(ends)
        self._memo = {}

    def __getstate__(self):
        return {"gamma": self.gamma, "q": self.q, "is_log": self.is_log, "ends": self.ends}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._memo = {}

    def _a1(self, t):
        # first derivatives only (a first-order input): f″ of a density singular at an end overflows long before f′
        c0, c1 = _d1(_Calls(self.gamma, "gamma"), t)
        try:
            if self.is_log:
                l1 = _d1(_Calls(self.q, "density"), t)[1]
            else:
                q0, q1 = _d1(_Calls(self.q, "density"), t)
                if not q0 > 0.0:
                    raise NonFiniteError(f"the density is {q0!r} at {t!r}, inside the support: its logarithmic "
                                         "derivative is not defined (if it underflows, give log p with log=True)")
                l1 = q1 / q0
        except NonFiniteError as exc:
            raise NonFiniteError(f"the drift is not computable at {t!r}: {exc} (giving log p with log=True avoids the "
                                 "overflow of p′ near a singular end)") from exc
        return _finite(0.5 * c1 + 0.5 * c0 * l1, "the drift", t)

    def a(self, x):
        X = np.asarray(x, dtype=float)
        key = X.tobytes() if X.size > 8 else None
        if key is not None and key in self._memo:
            return self._memo[key].copy()
        out = np.array([self._a1(float(t)) for t in X.reshape(-1)]).reshape(X.shape)
        if key is not None:
            if len(self._memo) >= 8:
                self._memo.pop(next(iter(self._memo)))
            self._memo[key] = out.copy()
        return out


class _DriftCoef(_UserGamma):
    """c = gamma(x), a = drift(x), both given by the user (internal)."""

    def __init__(self, gamma, drift):
        super().__init__(gamma)
        self.drift = drift

    def a(self, x):
        X = np.asarray(x, dtype=float)
        return _dens._evaluate(self.drift, X.reshape(-1)).reshape(X.shape)


class _Square:
    """x ↦ α²x² (internal; Γ[I] of the multiplicative structure on a law with a density)."""

    def __init__(self, al2):
        self.al2 = al2

    def __call__(self, x):
        return self.al2 * x * x


class _Potential:
    """log q = V − log c, V(x) = ∫_{x₀}^x 2a/c, for a structure given by its drift (internal). V by Gauss–Legendre
    (``order`` nodes per panel) on panels whose width doubles away from x₀ towards an infinite end, and halves towards
    a finite end (each panel as wide as its distance to x₀, or to the end); the cumulated values at the panel ends are
    computed once. Beyond a panel where 2a/c is not finite, V is unknown: there the density is taken as 0 if it has
    fallen below e⁻⁸⁰⁰ of its value at x₀ at the last panel end, and as not finite otherwise."""

    def __init__(self, gamma, drift, low, high, x0, scale, order=16):
        self.gamma, self.drift = gamma, drift
        self.low, self.high, self.x0, self.s, self.order = low, high, x0, scale, order
        self._tab = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_tab"] = None
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _g(self, X):
        c = _dens._evaluate(self.gamma, X)
        a = _dens._evaluate(self.drift, X)
        with np.errstate(all="ignore"):
            return 2.0 * a / c

    def _log_c(self, X):
        c = _dens._evaluate(self.gamma, X)
        with np.errstate(all="ignore"):
            return np.where(c > 0.0, np.log(np.where(c > 0.0, c, 1.0)), np.nan)

    def _table(self):
        if self._tab is not None:
            return self._tab
        t, w = np.polynomial.legendre.leggauss(self.order)
        sides = []
        for e, sgn in ((self.high, 1.0), (self.low, -1.0)):
            B = [self.x0]
            if math.isfinite(e):
                D = e - self.x0
                for k in range(1, 1101):
                    b = e - D * 2.0 ** -k
                    if b == B[-1] or b == e:
                        break
                    B.append(b)
            else:
                for k in range(1, 1024):
                    b = self.x0 + sgn * self.s * (2.0 ** k - 1.0)
                    if not abs(b) < 1e300:
                        break
                    B.append(b)
            B = np.array(B)
            u, v = B[:-1], B[1:]
            X = 0.5 * (u + v)[:, None] + 0.5 * (v - u)[:, None] * t[None, :]
            G = self._g(X.reshape(-1)).reshape(X.shape)
            with np.errstate(all="ignore"):
                I = 0.5 * (v - u) * (G @ w)
            bad = np.nonzero(~np.isfinite(I))[0]
            cut = bool(bad.size) or not math.isfinite(e)
            if bad.size:
                j = bad[0]
                B, I = list(B[:j + 1]), list(I[:j])
                step = 0.5 * (v[j] - u[j])
                for _ in range(400):                     # creep towards the first non-finite value of 2a/c
                    b = B[-1] + step
                    if b == B[-1] or abs(step) <= 1e-12 * abs(B[-1]):
                        break
                    P = 0.5 * (B[-1] + b) + 0.5 * (b - B[-1]) * t
                    with np.errstate(all="ignore"):
                        Ip = 0.5 * (b - B[-1]) * float(self._g(P) @ w)
                    if math.isfinite(Ip):
                        B.append(b)
                        I.append(Ip)
                    else:
                        step *= 0.5
                B, I = np.array(B), np.array(I)
            with np.errstate(all="ignore"):
                V = np.concatenate([[0.0], np.cumsum(I)])
            sides.append((B, V, cut))
        lq0 = float(-self._log_c(np.array([self.x0]))[0])
        self._tab = (sides, lq0, t, w)
        return self._tab

    def V(self, x):
        X = np.asarray(x, dtype=float).reshape(-1)
        (right, left), lq0, t, w = self._table()
        out = np.full(X.shape, np.nan)
        for (B, Vc, cut), sel, sg in ((right, X >= self.x0, 1.0), (left, X < self.x0, -1.0)):
            if not np.any(sel):
                continue
            Y = X[sel]
            k = np.clip(np.searchsorted(sg * B, sg * Y, side="right") - 1, 0, B.size - 1)
            Bk = B[k]
            P = 0.5 * (Bk + Y)[:, None] + 0.5 * (Y - Bk)[:, None] * t[None, :]
            G = self._g(P.reshape(-1)).reshape(P.shape)
            with np.errstate(all="ignore"):
                v = Vc[k] + 0.5 * (Y - Bk) * (G @ w)
            beyond = cut & (k == B.size - 1) & (sg * Y > sg * B[-1])
            if np.any(beyond):
                last = Vc[-1] - float(self._log_c(B[-1:])[0])
                v = np.where(beyond, -np.inf if last < lq0 - 800.0 else np.nan, v)
            out[sel] = v
        return out

    def __call__(self, x):
        X = np.asarray(x, dtype=float)
        v = self.V(X).reshape(X.shape)
        with np.errstate(all="ignore"):
            return np.where(v == -np.inf, -np.inf, v - self._log_c(X.reshape(-1)).reshape(X.shape))


# ======================================================================================================================
# The user's functions: calls counted, values and jets
# ======================================================================================================================
class _Calls:
    """A user's function with the count of its calls (internal)."""

    __slots__ = ("f", "n")

    def __init__(self, f, name="f"):
        if not callable(f):
            raise InputError(f"{name} must be a callable")
        self.f, self.n = f, 0

    def __call__(self, *x):
        self.n += 1
        return self.f(*x)


def _d1(f, x):
    """(f(x), f′(x)) by one first-order input of error 1 (internal)."""
    m = Model(order=1)
    (q,) = m._from_factor(np.array([float(x)]), _ONE, _ZERO)
    F = f(q)
    if isinstance(F, Quantity):
        if F._m is not m:
            raise InputError("the function returned a quantity of another model")
        out = (float(F._v), float(sum(F._s.values())))
    elif _is_number(F):
        out = (float(F), 0.0)
    else:
        raise InputError("the function must return a scalar (a number or a quantity) when called on a quantity")
    if not all(math.isfinite(v) for v in out):
        raise NonFiniteError(f"the function or its derivative is not finite at {x!r}")
    return out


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


def _value(f, x) -> float:
    """f(x) on a plain number, without derivatives (internal)."""
    v = f(float(x))
    if isinstance(v, Quantity):
        raise InputError("the function returned a quantity on a plain number")
    try:
        v = float(np.asarray(v, dtype=float).reshape(-1)[0]) if np.size(v) == 1 else None
    except (TypeError, ValueError):
        v = None
    if v is None:
        raise InputError("the function must return one real number")
    if not math.isfinite(v):
        raise NonFiniteError(f"the function is not finite at {x!r}")
    return v


def _number(v, name) -> float:
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise InputError(f"{name} must be a real number")
    try:
        v = float(v)
    except OverflowError as exc:
        raise InputError(f"{name} must be finite (it is beyond the floats)") from exc
    if not math.isfinite(v):
        raise InputError(f"{name} must be finite")
    return v


def _finite(v, what, x):
    if not math.isfinite(v):
        raise NonFiniteError(f"{what} is not finite at {x!r} (not representable in floating point)")
    return v


def _scaled_squares(vn, vh):
    """(v/s)² on both rules, s = max |v| (squares that cannot underflow to a spurious 0) (internal)."""
    s = max(float(np.max(np.abs(vn))), float(np.max(np.abs(vh))))
    if s == 0.0:
        return np.zeros_like(vn), np.zeros_like(vh)
    return (vn / s) ** 2, (vh / s) ** 2


def _tail_share(h, w, idx):
    a = np.abs(w * h)
    tot = _fsum(a)
    return _fsum(a[idx]) / tot if tot > 0.0 else 0.0


def _mass_message(tot):
    """Why a rule of a law with a density is not trusted: its mass before renormalisation is not 1 (internal)."""
    if abs(tot - 1.0) <= _QUAD_TOL:
        return None
    return (f"the rule carries a mass {tot:.6g} of the law before renormalisation, not 1: it is too coarse for the law "
            "(a smaller budget, or fewer nodes, than the law needs)")


def _rule_moment(law, X, W):
    """Why a Gauss rule is not trusted: it does not integrate the known moment of its law (internal)."""
    ex = law.moment_exact
    if ex is None:
        return None
    with np.errstate(all="ignore"):
        v = _fsum(W * law.moment_fn(X))
    if abs(v - ex) <= _MOMENT_TOL * abs(ex):
        return None
    return (f"the rule does not integrate a known moment of the law ({v:.6g} for {ex:.6g}): the law is too "
            "concentrated near an end for a Gauss rule in floating point")


def _law_rule(law, n):
    """(nodes, weights, reason not to trust the rule or None) of the rule of order n of a law (internal)."""
    if isinstance(law, _dens.DensityLaw):
        x, w, tot = law.rule(n, mass=True)
        return x, w, _mass_message(tot)
    x, w = law.rule(n)
    return x, w, _rule_moment(law, x, w)


def _integral(h_n, w_n, h_h, w_h, method, evals, what, bad=None, tails=None) -> Integral:
    vn, vh = _fsum(w_n * h_n), _fsum(w_h * h_h)
    if not (math.isfinite(vn) and math.isfinite(vh)):
        return Integral(float(vn), None, method, evals, "not established", f"{what}: not finite at the nodes")
    rnd = 2.0 * _U * (_fsum(np.abs(w_n * h_n)) + _fsum(np.abs(w_h * h_h))) * max(len(h_n), 1) ** 0.5
    gap = abs(vn - vh)
    ok = gap <= _QUAD_TOL * max(abs(vn), abs(vh)) + 4.0 * rnd
    if bad:
        return Integral(float(vn), float(gap), method, evals, "not established", f"{what}: {bad}")
    if ok and tails is not None:
        share = max(_tail_share(h_n, w_n, tails[0]), _tail_share(h_h, w_h, tails[1]))
        if share > _TAIL_TOL:
            return Integral(float(vn), float(gap), method, evals, "not established",
                            f"{what}: the outermost nodes of the rule carry {share:.3g} of the integral, where the "
                            "density underflows: the integral may diverge")
    if ok:
        return Integral(float(vn), float(gap), method, evals, "checked", "")
    msg = (f"{what}: the rule and its check differ by {gap:.3g} ({gap / max(abs(vn), abs(vh), 1e-300):.2g} "
           "relatively): the integral may not converge, the function may grow too fast for the rule, or it is not "
           "smooth enough (declare its kinks)")
    return Integral(float(vn), float(gap), method, evals, "not established", msg)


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
    :func:`lognormal`, or from a density (:meth:`from_density`) or a drift (:meth:`from_drift`). Functions are written with the functions of errorcalculus (their derivatives come from the
    engine, without finite differences) and take one argument. Γ and A are normalised (the gauge ε does not enter a
    structure); :meth:`scaled` multiplies Γ by a weight, kept in :attr:`weights`.
    """

    __slots__ = ("_law", "_coef", "_w", "_weights", "_regular", "_pc_ends", "_boundary", "_assumptions", "_name",
                 "_extra", "_null")

    def __init__(self, *args, **kwargs):
        raise TypeError("build an ErrorStructure with the factories of errorcalculus.structures, or with "
                        "ErrorStructure.from_density or ErrorStructure.from_drift")

    @classmethod
    def _make(cls, *, law, coef, regular, pc_ends, assumptions, name=None, weight=None, extra=None, null=False):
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
        object.__setattr__(self, "_null", bool(null))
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
        """The name of the factory that built the structure."""
        return self._name

    # --- points -----------------------------------------------------------------------------------------------------
    def _point(self, at, *, interior=False) -> float:
        if isinstance(at, bool) or not isinstance(at, numbers.Real):
            raise InputError("at must be a real number (this structure has dimension 1)")
        try:
            x = float(at)
        except OverflowError as exc:
            raise InputError("at must be finite (it is beyond the floats)") from exc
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

    def _interior(self, x) -> bool:
        return self._law.low < x < self._law.high

    def _c(self, x):
        return self._w * self._coef.c(x)

    def _a(self, x):
        return self._w * self._coef.a(x)

    def _pc(self, x):
        """p c at a point of the closed support, as exp(log p + log c) (no 0·∞); at a finite end, the limit of the
        product (internal)."""
        for k, e in enumerate((self._law.low, self._law.high)):
            if x == e and self._pc_ends[k] is not None:
                return self._w * self._pc_ends[k]
        with np.errstate(all="ignore"):
            c = float(self._c(x))
            if c == 0.0:
                return 0.0
            return float(np.exp(self._law.log_density(x) + math.log(c)))

    # --- coefficients -----------------------------------------------------------------------------------------------
    def density(self, *, at) -> float:
        """p(x) (at a finite end of the support, its value or its limit, possibly 0 or infinite)."""
        x = self._point(at)
        with np.errstate(all="ignore"):
            v = float(self._law.density(x))
        return _finite(v, "p", x) if self._interior(x) else v

    def log_density(self, *, at) -> float:
        """log p(x) (at a finite end, possibly infinite)."""
        x = self._point(at)
        with np.errstate(all="ignore"):
            v = float(self._law.log_density(x))
        return _finite(v, "log p", x) if self._interior(x) else v

    def diffusion(self, *, at) -> np.ndarray:
        """c(x) = Γ[I](x), shape (1, 1)."""
        x = self._point(at)
        with np.errstate(all="ignore"):
            return np.array([[_finite(float(self._c(x)), "Γ[I]", x)]])

    def drift(self, *, at) -> np.ndarray:
        """The coefficient a(x) = (p c)′(x)/(2p(x)), shape (1,). It is A[I](x) only if I is in the domain of the
        generator: see ``assumptions["coordinates_in_domain"]``."""
        x = self._point(at)
        with np.errstate(all="ignore"):
            return np.array([_finite(float(self._a(x)), "the drift", x)])

    def flux(self, f, *, at) -> np.ndarray:
        """The flux p(x) c(x) f′(x), shape (1,); at a finite end, the product of the limit of p c and of f′(e)."""
        x = self._point(at)
        _, d1, _ = _jet(_Calls(f), x)
        pc = self._pc(x)
        return np.array([_finite(0.0 if pc == 0.0 else pc * d1, "the flux", x)])

    # --- the three objects ------------------------------------------------------------------------------------------
    def gamma(self, f, g=None, *, at) -> float:
        """Γ[f, g](x) = c(x) f′(x) g′(x) (Γ[f] with g omitted): the error variance (quadratic error) at the point."""
        x = self._point(at)
        cf = _Calls(f)
        _, f1, _ = _jet(cf, x)
        g1 = f1 if g is None else _jet(_Calls(g, "g"), x)[1]
        with np.errstate(all="ignore"):
            return _finite(float(self._c(x) * f1 * g1), "Γ", x)

    def local_bias(self, f, *, at) -> float:
        """ℒf(x) = a(x) f′(x) + ½ c(x) f″(x): this is the interior differential expression, not the value of the
        generator unless f is in its domain (:meth:`bias`). It is defined where f is twice differentiable; at a kink,
        the engine raises :class:`~errorcalculus.NonDifferentiableError`."""
        x = self._point(at)
        _, f1, h2 = _jet(_Calls(f), x)
        with np.errstate(all="ignore"):
            return _finite(float(self._a(x) * f1 + self._c(x) * h2), "the bias expression", x)

    def bias(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        """Af(x), the value of the generator at an interior point, for f in its domain: f ∈ L²(P), ℰ[f] < ∞, ℒf ∈
        L²(P), no interior singular part, zero flux p c f′ at the regular ends. These conditions are first checked
        numerically (:meth:`domain`, with the declared ``kinks``). A refuted condition raises
        :class:`~errorcalculus.BoundaryError`, whatever ``assume_in_domain``; a condition that is not established raises
        it too, unless ``assume_in_domain=True``, which declares the undecided conditions (status "declared"). Then
        Af(x) = ℒf(x) (:meth:`local_bias`; at a kink itself the engine refuses the derivative); for the null form
        (Γ ≡ 0), Af = 0 on all of L²."""
        x = self._point(at, interior=True)
        if not isinstance(assume_in_domain, bool):
            raise InputError("assume_in_domain must be True or False")
        chk = self.domain(f, kinks=kinks)
        refuted = [f"{a.name} ({a.detail})" for a in chk.conditions if a.status == "refuted"]
        undecided = [f"{a.name} ({a.detail})" for a in chk.conditions if a.status == "not established"]
        if refuted:
            raise BoundaryError("f is not in the domain of the generator: refuted " + "; ".join(refuted) + ". Its "
                                "weak bias has a boundary or singular part: use local_bias for the interior "
                                "expression, or check_generator for the weak form (a declaration does not override "
                                "a refuted condition)")
        if undecided and not assume_in_domain:
            raise BoundaryError("the membership of f in the domain of the generator is not established (a numerical "
                                "check did not conclude, which does not show that f is outside): " + "; ".join(undecided)
                                + ". assume_in_domain=True declares these conditions; local_bias gives the interior "
                                "expression")
        if self._null:
            return 0.0
        return self.local_bias(f, at=x)

    # --- rules ------------------------------------------------------------------------------------------------------
    def _rules(self, nodes, kinks):
        """(nodes, weights, check nodes, check weights, method, reason not to trust the rule or None) (internal)."""
        if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 4):
            raise InputError("nodes must be an integer of at least 4")
        if kinks:
            if not self._law.pieces:
                raise InputError("kinks are not supported on this law in this version (its density is unbounded at an "
                                 "end, and the pieces would need a weighted rule)")
            if isinstance(self._law, _dens.DensityLaw):
                xn, wn, mn = self._law.piece_rule(kinks, _PANEL, mass=True)
                xh, wh, mh = self._law.piece_rule(kinks, _PANEL // 2, wide=True, mass=True)
                lost = _mass_message(mn) or _mass_message(mh)
            else:
                xn, wn = self._law.piece_rule(kinks, _PANEL)
                xh, wh = self._law.piece_rule(kinks, _PANEL // 2, wide=True)
                lost = None
            ka = np.asarray(kinks, dtype=float)
            if np.any(np.isin(xn, ka)) or np.any(np.isin(xh, ka)):
                raise InputError("kinks are too close to one another (or to an end) for the composite rule: a node "
                                 "falls on a kink in floating point; merge them or rescale the variable")
            method = (f"composite Gauss–Legendre between the kinks, {_PANEL} nodes per panel ({len(xn)})"
                      if not isinstance(self._law, _dens.DensityLaw) else
                      f"double exponential rule on each piece between the kinks ({len(xn)} nodes)")
        else:
            n = getattr(self._law, "default_nodes", _NODES) if nodes is None else int(nodes)
            xn, wn, bn = _law_rule(self._law, n)
            xh, wh, bh = _law_rule(self._law, n // 2)
            method = self._law.describe(n)
            return xn, wn, xh, wh, method, bn or bh
        bad = lost or _rule_moment(self._law, xn, wn) or _rule_moment(self._law, xh, wh)
        return xn, wn, xh, wh, method, bad

    def _tails(self, xn, xh):
        """Indices of the two outermost nodes on each side, for a law with a density (internal; None otherwise)."""
        if not isinstance(self._law, _dens.DensityLaw):
            return None
        return _outer_nodes(xn, xh)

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
    def energy(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        """ℰ(f, g) = ½ E[c f′ g′] (ℰ[f] with g omitted), by the Gauss rule of the law, checked with half the nodes;
        with ``kinks``, by a composite rule split at them.

        ``method``: "auto" (= "quadrature") or "sampling" (the mean of ½ c f′ g′ over exact draws of the law, its
        ``error`` the standard error, its status "sampled": an estimate, not a check). ``budget``: the largest number
        of nodes of the rule and its check together (quadrature, with n + n/2 ≤ budget) or the number of draws
        (sampling, default 10 000); ``seed``: sampling only. ``nodes`` and ``budget`` exclude each other."""
        cf = _Calls(f)
        cg = None if g is None else _Calls(g, "g")
        half = budget is not None and g is f and method != "sampling" and not isinstance(budget, bool) and \
            isinstance(budget, numbers.Integral) and budget >= 1
        mode, nodes, N = _energy_args(method, max(1, budget // 2) if half else budget, seed, nodes)
        if mode == "sampling":
            if tuple(kinks):
                raise InputError("kinks do not enter the sampled energy")
            z = self.sample(N, seed=seed)[0]
            return _sampled_energy(lambda X, n: [_jets(cf, X[0])[1]] + ([] if cg is None else [_jets(cg, X[0])[1]]),
                                   [self._c], z[None, :], N, cf, cg)
        ks = self._kinks(kinks)
        xn, wn, xh, wh, method, bad = self._rules(nodes, ks)
        if budget is not None:
            k = 2 if g is f else 1                        # f given twice: two calls of f per node
            while k * (xn.size + xh.size) > budget and not ks and nodes > 4:
                nodes -= 2
                xn, wn, xh, wh, method, bad = self._rules(nodes, ks)
            if k * (xn.size + xh.size) > budget:
                raise InputError(f"budget {budget} is too small: the rule and its check need "
                                 f"{k * (xn.size + xh.size)} calls of f"
                                 + (" (the composite rule between the kinks)" if ks else ""))
        vals = []
        for X in (xn, xh):
            _, f1, _ = _jets(cf, X)
            g1 = f1 if cg is None else _jets(cg, X)[1]
            vals.append(0.5 * self._c(X) * f1 * g1)
        return _integral(vals[0], wn, vals[1], wh, method, cf.n + (cg.n if cg else 0), "energy", bad,
                         self._tails(xn, xh))

    def _end_flux(self, f, k, f1max=0.0):
        """The flux at the end k (0: low, 1: high): (state, Q, scale, detail), state "not regular", "known",
        "estimated" or "unknown" (internal). The flux is the product of the limit of p c and of f′(e) when f′(e) is
        finite ("known"); otherwise the limit of p c f′ along points tending to e, accepted only when its differences
        shrink geometrically: 0 ("known") or a non-zero value ("estimated", never a proof)."""
        e = (self._law.low, self._law.high)[k]
        if not self._regular[k]:
            why = "infinite end" if not math.isfinite(e) else "∫ dx/(p c) = ∞ near it"
            return "not regular", 0.0, 0.0, why
        pc = None if self._pc_ends[k] is None else self._w * self._pc_ends[k]
        try:
            _, d1, _ = _jet(f, e)
        except _UNDEFINED:
            d1 = None
        if d1 is not None and pc is not None:
            Q = 0.0 if pc == 0.0 else pc * d1
            if math.isfinite(Q):
                return "known", Q, pc * max(f1max, abs(d1)), f"p·c·f′ = {Q:.6g} at {e!r}"
        width = self._law.high - self._law.low
        width = width if math.isfinite(width) else 1.0
        seq = []
        for j in range(4, 48, 4):
            x = e + (1.0 if k == 0 else -1.0) * width * 2.0 ** -j
            try:
                _, d, _ = _jet(f, x)
            except _UNDEFINED:
                return "unknown", None, 0.0, f"f is not twice differentiable near {e!r}"
            pcx = self._pc(x)
            seq.append(0.0 if pcx == 0.0 else pcx * d)
        q = np.array(seq)
        if not np.all(np.isfinite(q)):
            return "unknown", None, 0.0, f"p·c·f′ is not finite near {e!r}"
        big = float(np.max(np.abs(q)))
        if big == 0.0:
            return "known", 0.0, 0.0, f"p·c·f′ → 0 at {e!r}"
        d = np.abs(np.diff(q))[-3:]
        noise = 16.0 * _U * big
        if d[1] <= max(0.5 * d[0], noise) and d[2] <= max(0.5 * d[1], noise):
            last, prev = float(q[-1]), float(q[-2])
            r = d[2] / d[1] if d[1] > noise else 0.0
            L = last + (last - prev) * r / (1.0 - r) if 0.0 < r < 1.0 else last
            if abs(L) <= 1e-8 * big:
                return "known", 0.0, big, f"p·c·f′ → 0 at {e!r}"
            if abs(L) >= _REFUTE * big:
                return "estimated", L, big, (f"p·c·f′ seems to tend to {L:.6g} at {e!r} (a limit along points cannot "
                                             "tell a constant from a slow decay such as x^ε: not a proof)")
            return "unknown", None, big, f"p·c·f′ tends to a small limit {L:.3g} at {e!r}, neither 0 nor clearly not"
        if abs(q[-1]) <= _FLUX_TOL * big and abs(q[-1]) <= abs(q[-2]) <= abs(q[-3]):
            return "known", 0.0, big, f"p·c·f′ → 0 at {e!r}"
        return "unknown", None, big, (f"p·c·f′ does not settle near {e!r} (last values {q[-2]:.3g}, {q[-1]:.3g}): "
                                      "the check cannot tell its limit")

    def _flux_condition(self, end, name):
        state, Q, scale, detail = end
        if state == "not regular":
            return Assumption(name, "by construction", "end that is not regular: the flux condition follows from "
                              "f ∈ L², ℰ[f] < ∞ and ℒf ∈ L²", None, detail)
        if state in ("unknown", "estimated"):
            return Assumption(name, "not established", "flux p·c·f′ at a regular end", None, detail)
        if Q == 0.0 or abs(Q) <= _FLUX_TOL * scale:
            return Assumption(name, "checked", "flux p·c·f′ at a regular end", None, detail)
        return Assumption(name, "refuted", "flux p·c·f′ at a regular end", None,
                          f"the boundary flux is not zero: {detail}, a regular end")

    def _domain_null(self, f, nodes):
        cf = _Calls(f)
        xn, wn, xh, wh, method, bad = self._rules(nodes, ())
        try:
            vn = np.array([_value(cf, x) for x in xn])
            vh = np.array([_value(cf, x) for x in xh])
            hn, hh = _scaled_squares(vn, vh)
            I = _integral(hn, wn, hh, wh, method, cf.n, "in_L2", bad)
            c0 = Assumption("in_L2", I.status, f"{method}, checked with half the nodes", I.error, I.message)
        except _UNDEFINED as exc:
            c0 = Assumption("in_L2", "not established", method, None, f"f is not defined at a node ({exc})")
        null = "null form: Γ ≡ 0, A = 0 and the domain of the generator is L²"
        conds = [c0] + [Assumption(nm, "by construction", null) for nm in
                        ("finite_energy", "bias_in_L2", "no_interior_singular_part", "flux_low", "flux_high")]
        return DomainCheck(tuple(conds), c0.status, cf.n, "" if c0.status == "checked" else f"in_L2: {c0.detail}")

    def _kink_jumps(self, cf, ks, scale=0.0):
        """[(x_k, [f′](x_k) or None, the largest |f′| probed, message)] at the declared kinks (internal): the one-sided
        derivatives are probed at d = min(max(|x_k|, span)·2⁻²⁶, ¼ of the room to the neighbours and the ends) and at
        d/2 (corrected by the curvature), and the two jumps must agree (to 1e-6, beyond 64 ulps of the derivatives
        probed; with ``scale`` > 0, the largest |f′| elsewhere, beyond 2¹⁰ ulps of it)."""
        out = []
        l, h = self._law.low, self._law.high
        for i, xk in enumerate(ks):
            lo = ks[i - 1] if i else l
            hi = ks[i + 1] if i + 1 < len(ks) else h
            room = min(xk - lo, hi - xk)
            span = (h - l) if math.isfinite(h - l) else 1.0
            d = min(max(abs(xk), span) * 2.0 ** -26, 0.25 * room)
            if not (xk - d < xk < xk + d and xk - d / 2 < xk < xk + d / 2):
                out.append((xk, None, 0.0, f"the kink at {xk!r} cannot be probed: its neighbours are too close in "
                                           "floating point"))
                continue
            jumps, mag = [], 0.0
            try:
                for dd in (d, d / 2):
                    _, r1, r2 = _jet(cf, xk + dd)
                    _, l1, l2 = _jet(cf, xk - dd)
                    jumps.append((r1 - 2.0 * dd * r2) - (l1 + 2.0 * dd * l2))
                    mag = max(mag, abs(r1), abs(l1))
            except _UNDEFINED as exc:
                out.append((xk, None, mag, f"f is not differentiable next to the kink at {xk!r} ({exc})"))
                continue
            rounding = 64.0 * _U * mag if not scale else _KINK_ROUND * _U * max(mag, scale)
            if abs(jumps[0] - jumps[1]) > 1e-6 * max(abs(jumps[1]), mag) + rounding:
                out.append((xk, None, mag, f"the jump of f′ at {xk!r} does not settle ({jumps[0]:.6g}, "
                                           f"{jumps[1]:.6g}): another kink may be next to it"))
                continue
            out.append((xk, jumps[1], mag, ""))
        return out

    def _find_kink(self, f, X, jet, skip=()):
        """A jump of f′ between the nodes X, located by bisection: (x, [f′]) or None (internal). On [u, v], the gap
        f′(v) − f′(u) − ∫f″ (trapezoid) is the jump of f′ in [u, v] plus a term that shrinks like (v − u)³ for a
        smooth function. An interval is a candidate when its gap is above 2¹⁰ ulps of the derivatives at its ends (plus
        one ulp of the largest |f′| at the nodes, times 16) and one of its halves keeps at least half of it (a smooth gap drops to an eighth); the three largest candidates are
        searched: the half with the larger gap is kept, down to adjacent floating-point numbers or to a width 2⁻⁶⁰ of
        the span of the nodes, within 200 steps. A jump is reported only when the gaps of the last three steps agree
        with it to 1e-3 and the trapezoid term of the last interval is below 1e-3 of it. Intervals that contain a
        point of ``skip`` (declared kinks) are not searched; derivatives below 2⁻⁹⁶⁰ (near the subnormal range, where
        they carry no relative accuracy) are not searched. A located jump cannot be told from a smooth layer narrower
        than the resolution: the caller never refutes on it."""
        _, d1, h2 = jet
        order = np.argsort(X)
        X, d1, h2 = X[order], d1[order], h2[order]
        scale = float(np.max(np.abs(d1)))
        if not scale >= _TINY_DERIV:
            return None
        floor = 2.0 ** -60 * float(X[-1] - X[0])
        sk = np.asarray(skip, dtype=float)

        def rnd(fu, hu, fv, hv, w):
            # plus one ulp of the largest |f′| at the nodes: where f′ is computed by cancellation (x/√(1 + x²) far
            # out), its rounding follows the cancelled terms, not its own value
            return _KINK_ROUND * _U * (abs(fu) + abs(fv) + (abs(hu) + abs(hv)) * w) + _U * scale

        def gap(fu, hu, fv, hv, w):
            return abs(fv - fu - (hu + hv) * w)

        cands = []
        for i in range(len(X) - 1):
            u, v = float(X[i]), float(X[i + 1])
            if sk.size and np.any((sk >= u) & (sk <= v)):
                continue
            fu, hu, fv, hv = float(d1[i]), float(h2[i]), float(d1[i + 1]), float(h2[i + 1])
            g = gap(fu, hu, fv, hv, v - u)
            if not g > 16.0 * rnd(fu, hu, fv, hv, v - u):
                continue
            m = 0.5 * (u + v)
            try:
                _, fm, hm = _jet(f, m)
            except _UNDEFINED:
                cands.append((g, u, v, fu, hu, fv, hv))
                continue
            half = max(gap(fu, hu, fm, hm, m - u), gap(fm, hm, fv, hv, v - m))
            if half >= 0.5 * g:
                cands.append((g, u, v, fu, hu, fv, hv))
        cands.sort(key=lambda c: -c[0])
        for _, u, v, fu, hu, fv, hv in cands[:3]:
            kept = []

            def settled(u, v, fu, hu, fv, hv):
                curv = (hu + hv) * (v - u)
                jump = fv - fu - curv
                if (abs(jump) > 16.0 * rnd(fu, hu, fv, hv, v - u) and abs(curv) <= 1e-3 * abs(jump)
                        and len(kept) >= 3 and all(abs(g - abs(jump)) <= 1e-3 * abs(jump) for g in kept[-3:])):
                    return 0.5 * (u + v), jump
                return None

            for _ in range(200):
                m = 0.5 * (u + v)
                if not u < m < v or v - u <= floor:
                    found = settled(u, v, fu, hu, fv, hv)
                    if found:
                        return found
                    break
                try:
                    _, fm, hm = _jet(f, m)
                except _UNDEFINED:
                    m = u + (v - u) * (0.5 + 2.0 ** -7)       # the engine refuses m itself: a point beside it
                    try:
                        if not u < m < v:
                            raise InputError("no point beside")
                        _, fm, hm = _jet(f, m)
                    except (InputError, *_UNDEFINED):
                        found = settled(u, v, fu, hu, fv, hv)  # the same test as at the end of the search
                        if found:
                            return found
                        break                                 # undecided
                gl = gap(fu, hu, fm, hm, m - u)
                gr = gap(fm, hm, fv, hv, v - m)
                if max(gl, gr) <= 16.0 * max(rnd(fu, hu, fm, hm, m - u), rnd(fm, hm, fv, hv, v - m)):
                    break
                kept.append(max(gl, gr))
                if gl >= gr:
                    v, fv, hv = m, fm, hm
                else:
                    u, fu, hu = m, fm, hm
        return None

    def domain(self, f, *, kinks=(), nodes=None) -> DomainCheck:
        """Checks numerically whether f is in the domain of the generator, condition by condition: f ∈ L²(P),
        ℰ[f] < ∞, ℒf ∈ L²(P) (Gauss rule of the law, checked with half the nodes, on f scaled to its largest value at
        the nodes, values and derivatives apart, so that no square underflows; with ``kinks``, a composite rule split at
        them), no interior singular part, zero flux p c f′ at each regular end (product of the limit of p c and of f′
        at the end; a limit of p c f′ along points tending to the end shows a zero flux, but a non-zero limit so found
        is "not established", since it cannot be told from a slow decay).

        The interior singular part: at a declared kink, the jump of f′ is measured (as in :meth:`check_generator`) and
        a non-zero jump refutes the membership (the weak bias has the mass ½ p c [f′] there). Between the nodes, a jump
        of f′ located by bisection leaves it "not established" (it cannot be told from a smooth layer narrower than the
        floating-point resolution; declare the kink to decide), and otherwise the weak identity −ℰ(f, g) = E[ℒf·g] − B
        is checked for g = 1 and g = the centred coordinate. Kinks that no node separates, and whose masses vanish
        against these two functions, are not seen: declare them. "checked" is a numerical check, not a proof; "not
        established" means that a check did not conclude."""
        if self._null:
            self._kinks(kinks)
            return self._domain_null(f, nodes)
        cf = _Calls(f)
        ks = self._kinks(kinks)
        xn, wn, xh, wh, method, bad = self._rules(nodes, ks)
        conds = []
        try:
            J = [_jets(cf, X) for X in (xn, xh)]
        except _UNDEFINED as exc:
            msg = f"f, f′ or f″ is not defined at a node of the rule ({exc})"
            for nm in ("in_L2", "finite_energy", "bias_in_L2", "no_interior_singular_part"):
                conds.append(Assumption(nm, "not established", method, None, msg))
            J = None
            f1max = 0.0
        if J is not None:
            (f0n, f1n, h2n), (f0h, f1h, h2h) = J
            f1max = float(max(np.max(np.abs(f1n)), np.max(np.abs(f1h))))
            # derivatives scaled apart from the values: a large constant in f must not flush f′ to zero
            S = float(max(np.max(np.abs(f1n)), np.max(np.abs(h2n)), np.max(np.abs(f1h)), np.max(np.abs(h2h)))) or 1.0
            f1n, h2n, f1h, h2h = (v / S for v in (f1n, h2n, f1h, h2h))
            cn, ch = self._c(xn), self._c(xh)
            Ln = self._a(xn) * f1n + cn * h2n
            Lh = self._a(xh) * f1h + ch * h2h
            for nm, (hn, hh) in (("in_L2", _scaled_squares(f0n, f0h)),
                                 ("finite_energy", tuple(0.5 * c * v for c, v in zip((cn, ch),
                                                                                    _scaled_squares(f1n, f1h)))),
                                 ("bias_in_L2", _scaled_squares(Ln, Lh))):
                I = _integral(hn, wn, hh, wh, method, cf.n, nm, bad, self._tails(xn, xh))
                conds.append(Assumption(nm, I.status, f"{method}, checked with half the nodes", I.error,
                                        I.message or "the rule and its check agree (f scaled to its largest value)"))
        ends = [self._end_flux(cf, k, f1max) for k in (0, 1)]
        declared = self._kink_jumps(cf, ks, max(f1max, _TINY_DERIV)) if (ks and J is not None) else []
        if J is not None:
            kink = self._find_kink(cf, xn, J[0], skip=ks)
            nonzero = [(xk, jp) for xk, jp, mag, _ in declared
                       if jp is not None and self._pc(xk) != 0.0 and abs(jp) > _KINK_ROUND * _U * max(mag, f1max)]
            undecided = [msg for _, jp, _, msg in declared if jp is None]
            if nonzero:
                conds.append(Assumption(
                    "no_interior_singular_part", "refuted", "jump of f′ at a declared kink", None,
                    "; ".join(f"f′ jumps by {jp:.6g} at the declared kink {xk!r}: the weak bias has the mass "
                              f"½·p·c·[f′] = {0.5 * self._pc(xk) * jp:.6g} there" for xk, jp in nonzero)))
            elif undecided:
                conds.append(Assumption("no_interior_singular_part", "not established", "declared kinks", None,
                                        "; ".join(undecided)))
            elif kink is not None:
                xk, jump = kink
                conds.append(Assumption(
                    "no_interior_singular_part", "not established", "a jump of f′ located by bisection", None,
                    f"f′ seems to jump by {jump:.6g} at x ≈ {xk:.17g} (a weak-bias mass ½·p·c·[f′] = "
                    f"{0.5 * self._pc(xk) * jump:.6g} there); a jump located between floating-point numbers cannot be "
                    f"told from a smooth layer narrower than the resolution: declare kinks=({xk:.17g},) to decide"))
            elif any(e[0] in ("unknown", "estimated") for e in ends):
                conds.append(Assumption("no_interior_singular_part", "not established", "weak identity", None,
                                        "the flux at a regular end is not established"))
            elif bad:
                conds.append(Assumption("no_interior_singular_part", "not established", "weak identity", None, bad))
            else:
                mean = _fsum(wn * xn)
                worst = None
                for g0n, g1n, g0h, g1h, ge in ((1.0, 0.0, 1.0, 0.0, (1.0, 1.0)),
                                               (xn - mean, 1.0, xh - mean, 1.0,
                                                (self._law.low - mean, self._law.high - mean))):
                    Bg = 0.0
                    for k in (0, 1):
                        if ends[k][0] == "known" and ends[k][1]:
                            Bg += (0.5 if k == 1 else -0.5) * (ends[k][1] / S) * ge[k]
                    tn = (0.5 * cn * f1n * g1n, Ln * g0n)
                    th = (0.5 * ch * f1h * g1h, Lh * g0h)
                    rn = _fsum(wn * tn[0]) + _fsum(wn * tn[1]) - Bg
                    rh = _fsum(wh * th[0]) + _fsum(wh * th[1]) - Bg
                    sc = _fsum(np.abs(wn * tn[0])) + _fsum(np.abs(wn * tn[1])) + abs(Bg)
                    rnd = 2.0 * _U * sc * len(xn) ** 0.5
                    ok = abs(rn) <= _GAP_TOL * sc + 4.0 * rnd and abs(rh) <= _QUAD_TOL * sc + 4.0 * rnd
                    st_ = "checked" if ok else "not established"
                    if worst is None or _GRAVITY[st_] > _GRAVITY[worst[0]]:
                        worst = (st_, rn, sc)
                st_, rn, sc = worst
                detail = (f"relative residual of the weak identity {abs(rn) / max(sc, 1e-300):.3g}"
                          + ("" if st_ == "checked" else ": no jump of f′ was located; the rule may miss a thin layer "
                             "of f, or ℒf may not converge (a residual alone does not show a kink)"))
                conds.append(Assumption("no_interior_singular_part", st_, "weak identity for g = 1 and g = x − E[x]",
                                        abs(rn) / max(sc, 1e-300), detail))
        conds.extend(self._flux_condition(e, nm) for e, nm in zip(ends, ("flux_low", "flux_high")))
        status = max((a.status for a in conds), key=_GRAVITY.__getitem__)
        msg = "; ".join(f"{a.name}: {a.status} ({a.detail})" for a in conds if a.status in ("refuted",
                                                                                            "not established"))
        return DomainCheck(tuple(conds), status, cf.n, msg)

    def check_generator(self, f, g, *, kinks=(), nodes=None) -> GeneratorCheck:
        """The weak form of the generator, tested on g: −ℰ(f, g) = H − B + J, with ℰ(f, g) = ½E[c f′ g′],
        H = E[ℒf·g] (on the pieces between the kinks), B = ½[p c f′ g] between the ends (outgoing; 0 at an end that is
        not regular; the limit of the flux where f′ is not finite at the end), J = ½ Σ p c [f′] g at the declared
        ``kinks`` (the one-sided derivatives are probed closer to the kink than to its neighbours and to the ends, at
        two distances that must agree). The two integrals are computed independently, each checked as in
        :class:`Integral`. Only the value of g enters at the ends and at the kinks. A kink that is not declared shows
        in the gap, unless its mass vanishes against g."""
        cf, cg = _Calls(f), _Calls(g, "g")
        ks = self._kinks(kinks)
        xn, wn, xh, wh, method, bad = self._rules(nodes, ks)
        en, hn = [], []
        for X in (xn, xh):
            _, f1, h2 = _jets(cf, X)
            g0, g1, _ = _jets(cg, X)
            en.append(0.5 * self._c(X) * f1 * g1)
            hn.append((self._a(X) * f1 + self._c(X) * h2) * g0)
        E = _integral(en[0], wn, en[1], wh, method, 0, "energy", bad)
        H = _integral(hn[0], wn, hn[1], wh, method, 0, "interior part E[ℒf·g]", bad)
        msgs = []
        B = 0.0
        for k, sign in ((0, -0.5), (1, 0.5)):
            state, Q, _, detail = self._end_flux(cf, k)
            if state == "not regular":
                continue
            e = (self._law.low, self._law.high)[k]
            if state == "unknown":
                B = math.nan
                msgs.append(f"boundary part not computed at {e!r}: {detail}")
                continue
            if state == "estimated":
                msgs.append(f"boundary part from an estimated limit: {detail}")
            try:
                B += sign * Q * _value(cg, e)
            except _UNDEFINED as exc:
                B = math.nan
                msgs.append(f"g is not defined at the regular end {e!r} ({exc}): boundary part not computed")
        J = 0.0
        for xk, jump, _, msg in self._kink_jumps(cf, ks):
            if jump is None:
                J = math.nan
                msgs.append(msg)
                continue
            J += 0.5 * self._pc(xk) * jump * _value(cg, xk)
        ev = cf.n + cg.n
        E = Integral(E.value, E.error, E.method, ev, E.status, E.message)
        H = Integral(H.value, H.error, H.method, ev, H.status, H.message)
        gap = E.value + H.value - B + J
        scale = max(abs(v) for v in (E.value, H.value, B, J) if math.isfinite(v))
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
        cd = _Calls(drift, "drift")
        xn, wn, xh, wh, method, bad = self._rules(nodes, ())

        def values(X):
            try:
                b = np.asarray(cd(X), dtype=float)
            except Exception:   # noqa: BLE001 — a scalar function: called point by point below
                b = None
            if b is None or b.shape != X.shape:
                b = np.array([float(cd(float(x))) for x in X])
            if not np.all(np.isfinite(b)):
                raise NonFiniteError("the proposed drift is not finite at some nodes")
            return b

        bn, bh = values(xn), values(xh)
        an, ah = self._a(xn), self._a(xh)
        D = _integral((bn - an) ** 2, wn, (bh - ah) ** 2, wh, method, cd.n, "‖b − a‖²", bad)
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
                          cd.n, D.message)

    # --- constructions ----------------------------------------------------------------------------------------------
    def scaled(self, weight) -> ErrorStructure:
        """(P, wΓ): Γ and the drift multiplied by w > 0, the law unchanged; the weight is kept in :attr:`weights`
        (multiplied when scaled again), never folded silently."""
        w = _number(weight, "weight")
        if not w > 0.0:
            raise InputError("the weight must be positive")
        nw = self._w * w
        if not (math.isfinite(nw) and nw > 0.0):
            raise InputError(f"the cumulated weight {self._w!r} × {w!r} is not representable")
        new = _rebuild(type(self), {k: getattr(self, k) for k in ErrorStructure.__slots__})
        object.__setattr__(new, "_w", nw)
        object.__setattr__(new, "_weights", (nw,))
        return new


    # --- bridge to layer 1 ---------------------------------------------------------------------------------------
    def _bridge_points(self, at):
        return [self._point(at, interior=True)]

    def _bridge_coefs(self, pts, drift=True):
        x = pts[0]
        return [float(self.diffusion(at=x)[0, 0])], ([float(self.drift(at=x)[0])] if drift else [None])

    def _at_of(self, w):
        return float(w[0])

    def _op_coef(self, w):
        at = self._at_of(w)
        return np.atleast_1d(self.drift(at=at)), self.diffusion(at=at)

    def _require_domain(self, what):
        a = self.assumptions["coordinates_in_domain"]
        if a.status not in ("by construction", "checked", "declared"):
            raise BoundaryError(f"{what}: the coordinates are not established in the domain of the generator "
                                f"(coordinates_in_domain: {a.status}; {a.detail}): A[I] has no value, and no bias can "
                                "be declared (first_order=True declares inputs without bias)")

    def inputs(self, model, *, at, names=None, first_order=False) -> list:
        """Declares in ``model`` one input per coordinate, of value ``at``, variance c(at) = Γ[I](at) and bias
        a(at) = A[I](at) (one group per factor: ``model.input``), and returns them as a list (also in dimension 1).

        Checks, in this order: a certified model is refused (:class:`~errorcalculus.UncertifiedError`; structures are
        not certified); the arguments (``at`` inside the support, ``names`` one distinct name per coordinate, default
        the free names x0, x1, … of the model); a first-order model needs ``first_order=True``
        (:class:`~errorcalculus.FirstOrderError` otherwise), which declares inputs without bias and does not need the
        coordinates in the domain (only c(at) is used), while ``first_order=True`` with a second-order model is an
        :class:`~errorcalculus.InputError`; at order 2, the coordinates must be in the domain of the generator
        (``assumptions["coordinates_in_domain"]`` "by construction", "checked" or "declared"; :class:`~errorcalculus.BoundaryError`
        otherwise). Everything is prepared and checked before any input is created: a failure leaves the model
        unchanged. A factor with c(at) = 0 and a(at) = 0 gives an exact constant, and with c(at) = 0, a(at) ≠ 0 an
        input without source (the rules of ``model.input``). Two calls give two independent families: reuse the inputs
        for two functions of the same X."""
        if isinstance(model, Model) and model.certified:
            raise UncertifiedError("structures are not certified in this version: inputs refuses a certified model")
        if not isinstance(model, Model):
            raise InputError("model must be an errorcalculus Model")
        if not isinstance(first_order, bool):
            raise InputError("first_order must be True or False")
        pts = self._bridge_points(at)
        d = len(pts)
        if names is None:
            nms, k = [], 0
            while len(nms) < d:
                if f"x{k}" not in model._names:
                    nms.append(f"x{k}")
                k += 1
        else:
            seq = _seq(names)
            if seq is None or len(seq) != d:
                raise InputError(f"names must be a sequence of {d} names, one per coordinate")
            nms = [_check_name(n) for n in seq]
            if len(set(nms)) != d:
                raise InputError("names must be distinct")
        model._reserve(nms)                                   # DuplicateNameError with the arguments, before any creation
        if model._order == 1 and not first_order:
            raise FirstOrderError("a first-order model has no biases: give first_order=True to declare the inputs "
                                  "without bias (only Γ[I] is used), or declare the model with order=2")
        if first_order and model._order != 1:
            raise InputError("first_order=True is for a first-order model; this model has order 2")
        if not first_order:
            self._require_domain("inputs")
        c, a = self._bridge_coefs(pts, not first_order)      # order 1: Γ only, the drift is not computed
        for v in c:
            if not v >= 0.0:
                raise StructureError(f"Γ[I] = {v!r} at the point: not a variance")
        out = []
        for x, cn, an, nm in zip(pts, c, a, nms):
            if first_order:
                out.append(model.input(x, variance=cn, name=nm))
            else:
                out.append(model.input(x, variance=cn, bias=an, name=nm))
        return out

    def bias_operator(self) -> BiasOperator:
        """The bias operator of the structure as a :class:`~errorcalculus.BiasOperator` of dimension d: its ``apply``
        and ``gamma`` go through :meth:`local_bias` and :meth:`gamma` themselves (the same values, to the bit), its
        ``coefficients(at)`` are (drift, diffusion). Same prerequisite as :meth:`inputs` at order 2 (the coordinates in
        the domain). ``apply`` checks no domain: it is the interior expression ℒ, equal to the generator only on its
        domain (:meth:`bias` checks it); ``gamma_via_bias`` and ``transport`` use the general path of the class."""
        self._require_domain("bias_operator")
        return _StructureOperator(self)

    # --- the law -------------------------------------------------------------------------------------------------
    @property
    def law(self):
        """The law of the structure, as a :class:`errorcalculus.limits.Law` of dimension 1 (normal and uniform: the
        laws of that name; otherwise a law with a density, which carries the rule and the draws of the structure)."""
        from . import limits as _lim
        L = self._law
        if isinstance(L, _Normal):
            return _lim.Law.normal(mean=L.m, std=L.s)
        if isinstance(L, _Uniform):
            return _lim.Law.uniform(low=L.low, high=L.high)
        return _lim.Law._from_internal(L)

    def sample(self, size, *, seed=None) -> np.ndarray:
        """``size`` independent draws of the law, shape (1, size), as :meth:`errorcalculus.limits.Law.sample` (a law
        with a density is drawn by inverting its distribution function, computed by quadrature). ``seed``: a seed or a
        numpy Generator."""
        return self.law.sample(size, rng=seed)

    # --- constructors from a density or a drift ---------------------------------------------------------------
    @classmethod
    def from_density(cls, density, gamma, *, support, log=False, location=None, scale=None, normalize=True,
                     name=None) -> ErrorStructure:
        """The structure of dimension 1 with the law of density p ∝ ``density`` on the interval ``support`` = (low,
        high) (bounds may be infinite) and Γ[I] = c = ``gamma``(x), with the drift deduced from the law,
        a = (p c)′/(2p) = ½c′ + ½c (log p)′ (c′ and (log p)′ by the engine: both functions are written with the
        functions of errorcalculus). With ``log=True``, ``density`` gives log p (up to a constant). The density is
        normalised by a double exponential rule (:meth:`errorcalculus.limits.Law.from_density`, with ``location`` and
        ``scale`` on an infinite support); a density that cannot be normalised raises :class:`~errorcalculus.StructureError`, and
        ``normalize=False`` declares it normalised.

        p > 0 and c ≥ 0 are checked at the nodes of the rule (not a proof; a node where the density underflows is
        dropped). A finite end e is classed by the exponent α of p c ~ K·dist^α, estimated at 2⁻²⁰ and 2⁻⁴⁰ of the
        width: α ≥ 1.5, not regular; otherwise treated as regular (then the flux condition is checked, which refutes
        no function of the domain). ``closable`` is declared (Hamza's criterion needs p and c continuous, which a
        callable does not show); ``coordinates_in_domain`` is the status of :meth:`domain` for I."""
        if not callable(gamma):
            raise InputError("gamma must be a callable")
        law = _dens.build(density, support, log, location, scale, normalize, StructureError)
        return _from_density_law(law, density, log, gamma, _name_arg(name, "from_density"))

    @classmethod
    def from_drift(cls, gamma, drift, *, support=(-math.inf, math.inf), location=None, scale=None,
                   name=None) -> ErrorStructure:
        """The structure of dimension 1 with Γ[I] = c = ``gamma``(x) and A[I] = a = ``drift``(x) on ``support``
        (Bouleau 2003, § V.1.3, lemma p. 72–73, with its conditions corrected): with f = exp(V), V = ∫_{x₀}^x 2a/c,
        the law is p ∝ f/c, and the structure needs ∫(1 + x²) f/c < ∞ (``normalizable``: the law and I ∈ L²),
        ∫ f < ∞ (``identity_energy_finite``) and ∫ a² f/c < ∞ (``drift_in_L2``: a ∈ L²(P)). The lemma as printed omits
        the last condition: with c = e^{x²}, a = −x e^{x²}, its hypotheses hold and a ∉ L²(P).

        V is computed by Gauss–Legendre (16 nodes per panel, the panels growing geometrically away from x₀ =
        ``location``: 0 on ℝ, the middle of a bounded support, the finite end plus ``scale`` on a half-line), checked
        with 8 nodes at the nodes of the rule of the law. A potential that the panels do not resolve, or a law that
        cannot be normalised, raises :class:`~errorcalculus.StructureError` (condition ``normalizable``); a condition that is not
        established gives a :class:`~errorcalculus.StructureWarning`, the structure is built, and ``bias(I)``, :meth:`inputs` and
        :meth:`bias_operator` refuse (:class:`~errorcalculus.BoundaryError`). c > 0 is checked at the nodes. The drift of the
        structure is ``drift`` itself."""
        for fn, nm in ((gamma, "gamma"), (drift, "drift")):
            if not callable(fn):
                raise InputError(f"{nm} must be a callable")
        l, h = _dens.support_of(support, StructureError)
        _dens.hints(location, scale)
        sc = 1.0 if scale is None else float(scale)
        if location is not None:
            x0 = float(location)
            if not l < x0 < h:
                raise InputError("location must be inside the support")
        elif math.isfinite(l) and math.isfinite(h):
            x0 = 0.5 * l + 0.5 * h
        elif math.isfinite(l):
            x0 = l + sc
        elif math.isfinite(h):
            x0 = h - sc
        else:
            x0 = 0.0
        probe, _, _ = _dens._de(l, h, 64, x0, sc)
        with np.errstate(all="ignore"):
            cp = _dens._evaluate(gamma, probe)
        if np.any(np.isnan(cp) | (cp <= 0.0)):
            i = int(np.argmax(np.isnan(cp) | (cp <= 0.0)))
            raise StructureError(f"Γ[I] = gamma(x) must be positive inside the support (the potential divides by it): "
                                 f"gamma({probe[i]!r}) = {cp[i]!r}")
        pot = _Potential(gamma, drift, l, h, x0, sc, 16)
        law = _dens.DensityLaw(pot, l, h, location=x0, scale=sc, normalize=True, what="density exp(V)/c")
        if law.norm_status != "checked":
            raise StructureError(f"normalizable: the law exp(V)/c cannot be normalised ({law.norm_detail})")
        xr, _ = law.rule(law.default_nodes)
        v16, v8 = pot.V(xr), _Potential(gamma, drift, l, h, x0, sc, 8).V(xr)
        with np.errstate(all="ignore"):
            gap = np.abs(v16 - v8) / (1.0 + np.abs(v16))
        if not (np.all(np.isfinite(gap)) and float(np.max(gap)) <= 1e-8):
            worst = float(np.nanmax(gap)) if np.any(np.isfinite(gap)) else math.inf
            raise StructureError(f"normalizable: the potential V = ∫ 2a/c is not resolved by the panels (16 and 8 "
                                 f"nodes per panel differ by {worst:.3g} relatively at the nodes of the rule): the "
                                 "drift may vary faster than the panels, and the law is not established")
        coef = _DriftCoef(gamma, drift)
        n = law.default_nodes
        xn, wn = law.rule(n)
        xh, wh = law.rule(n // 2)
        tails = _outer_nodes(xn, xh)
        method = f"double exponential rule, {n} intervals, checked with {n // 2}"
        conds = {}
        for nm, fn, what in (("normalizable", lambda X: 1.0 + X * X, "∫(1 + x²) f/c < ∞"),
                             ("identity_energy_finite", coef.c, "∫ f < ∞ (ℰ[I] = ½E[c])"),
                             ("drift_in_L2", lambda X: coef.a(X) ** 2, "∫ a² f/c < ∞ (a ∈ L²(P))")):
            with np.errstate(all="ignore"):
                I = _integral(fn(xn), wn, fn(xh), wh, method, 0, nm, None, tails)
            src = f"{what}: Bouleau 2003, lemma p. 72–73, corrected"
            conds[nm] = Assumption(nm, I.status, src, I.error, I.message or f"{method}: the rule and its check agree")
        if conds["normalizable"].status != "checked":
            raise StructureError(f"normalizable: {conds['normalizable'].detail}")
        S = _density_structure(law, coef, _name_arg(name, "from_drift"), conds, check_c=False)
        weak = [nm for nm in ("identity_energy_finite", "drift_in_L2") if conds[nm].status != "checked"]
        if weak:
            S._assumptions["coordinates_in_domain"] = Assumption(
                "coordinates_in_domain", "not established", "the conditions of the corrected lemma", None,
                "; ".join(f"{nm}: {conds[nm].detail}" for nm in weak))
            warnings.warn("from_drift: " + ", ".join(weak) + " not established (" +
                          "; ".join(conds[nm].detail for nm in weak) + "): I may not be in the domain of the "
                          "generator; bias(I), inputs and bias_operator refuse", StructureWarning, stacklevel=2)
        return S


class OrnsteinUhlenbeck(ErrorStructure):
    """The Ornstein–Uhlenbeck structure on N(m, σ²) with Γ[I] = γ (Bouleau 2003, Example III.2, p. 34, for m = 0 and
    σ = γ = 1): drift −(γ/σ²)(x − m)/2, generator symmetric on ℝ. Built by :func:`ornstein_uhlenbeck`."""

    __slots__ = ()

    def semigroup(self, f, *, tau, at, nodes=None) -> float:
        """P_τ f(x), the semigroup of the structure: the Mehler formula of N(m, σ²) at the time τγ/σ² (times the
        weight of :meth:`ErrorStructure.scaled`), computed by :func:`errorcalculus.limits.ou_semigroup` (Gauss–Hermite,
        checked with half the nodes). ``f`` receives the points as an array. For the null form (γ = 0), P_τ = Id."""
        from . import limits as _lim
        x = self._point(at)
        t = _lim._tau_of(tau)
        if self._null:
            if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2):
                raise InputError("nodes must be an integer of at least 2 (per coordinate)")
            try:
                v = np.asarray(_Calls(f)(np.array([x])), dtype=float)
            except (TypeError, ValueError) as exc:
                raise InputError("f must return real numbers") from exc
            if v.shape not in ((), (1,)):
                raise InputError(f"f must return one value per point (shape (1,), got {v.shape})")
            return _finite(float(v.reshape(-1)[0]), "f", x)
        m, s, k = self._extra
        return _lim.ou_semigroup(f, tau=t * (self._w * k), at=x, mean=m, std=s, nodes=nodes)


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


def _identity(x):
    return x


class _StructureOperator(BiasOperator):
    """A BiasOperator whose apply and gamma are those of a structure (internal)."""

    def __init__(self, S):
        self._m = S.dim
        self._drift = self._diffusion = None
        self._coef = S._op_coef
        self._S = S

    def apply(self, phi, *, at) -> float:
        return self._S.local_bias(phi, at=self._S._at_of(self._point(at)))

    def gamma(self, phi, psi=None, *, at) -> float:
        return self._S.gamma(phi, psi, at=self._S._at_of(self._point(at)))


def _energy_args(method, budget, seed, nodes):
    """(mode, nodes, number of draws) of energy (internal)."""
    if method not in ("auto", "quadrature", "sampling"):
        raise InputError("method must be 'auto', 'quadrature' or 'sampling'")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, numbers.Integral) or budget < 1):
        raise InputError("budget must be a positive integer")
    if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 4):
        raise InputError("nodes must be an integer of at least 4")
    if method == "sampling":
        if nodes is not None:
            raise InputError("nodes is for the quadrature")
        return "sampling", None, 10000 if budget is None else int(budget)
    if seed is not None:
        raise InputError("seed is for method='sampling'")
    if budget is not None:
        if nodes is not None:
            raise InputError("give nodes or budget, not both")
        n = (2 * int(budget)) // 3
        n -= n % 2
        if n < 4:
            raise InputError("budget must allow at least 4 + 2 nodes")
        return "quadrature", n, None
    return "quadrature", nodes, None


def _sampled_energy(derivs, coefs, Z, N, cf, cg):
    """½ Σ cₙ ∂ₙf ∂ₙg averaged over the draws Z (d, N) (internal): derivs(X) gives [∂f per coordinate] (+ ∂g)."""
    d = Z.shape[0]
    vals = np.zeros(N)
    for n in range(d):
        D = derivs(Z, n)
        f1 = D[0]
        g1 = f1 if cg is None else D[1]
        vals = vals + 0.5 * coefs[n](Z[n]) * f1 * g1
    m = _fsum(vals) / N
    if N < 2:
        return Integral(float(m), None, "sampling, 1 draw", cf.n + (cg.n if cg else 0), "sampled",
                        "an estimate from one draw: no standard error (give a budget of at least 2 draws)")
    se = math.sqrt(max(_fsum((vals - m) ** 2) / (N - 1), 0.0) / N)
    return Integral(float(m), float(se), f"sampling, {N} draws", cf.n + (cg.n if cg else 0), "sampled",
                    "an estimate from draws, with its standard error: not a check")


class _Section:
    """t ↦ f(x₀, …, t (coordinate n), …, x_{d−1}) (internal)."""

    __slots__ = ("f", "pts", "n")

    def __init__(self, f, pts, n):
        self.f, self.pts, self.n = f, pts, n

    def __call__(self, t):
        return self.f(*[t if k == self.n else self.pts[k] for k in range(len(self.pts))])


class ProductStructure(ErrorStructure):
    """The product of structures of dimension 1, with weights (Bouleau 2003, § IV.2, Propositions IV.5–IV.6): the
    product law, Γ = Σ wₙ Γₙ on the coordinates, drift (wₙ aₙ). Built by :func:`product`; nested products are
    flattened. Functions take d positional arguments and points are sequences of d numbers. In this version
    ``domain``, ``check_generator``, ``check_drift`` and ``flux`` are for dimension 1; :meth:`bias` checks the
    sections of f through each factor and needs ``assume_in_domain=True``."""

    __slots__ = ("_factors", "_ew", "_fnames", "_pname")

    @classmethod
    def _of(cls, factors, ew, fnames):
        self = object.__new__(cls)
        object.__setattr__(self, "_factors", tuple(factors))
        object.__setattr__(self, "_ew", tuple(float(w) for w in ew))
        object.__setattr__(self, "_fnames", tuple(fnames))
        object.__setattr__(self, "_pname", "product(" + ", ".join(f.name or "structure" for f in factors) + ")")
        return self

    def __reduce__(self):
        return (_rebuild_product_ew, (self._factors, self._ew, self._fnames))

    def __repr__(self) -> str:
        return f"ProductStructure({self._pname}, weights={self.weights})"

    @property
    def dim(self) -> int:
        """Number of coordinates (one per factor)."""
        return len(self._factors)

    @property
    def support(self) -> tuple:
        """The box of the law, as ((l₀, h₀), …)."""
        return tuple(f.support[0] for f in self._factors)

    @property
    def boundary(self) -> str:
        """``"none"`` if every factor lives on ℝ, ``"reflecting"`` otherwise."""
        return "none" if all(f.boundary == "none" for f in self._factors) else "reflecting"

    @property
    def weights(self):
        """The effective weights, one per factor, the weights of the product times the factors' own weights
        (:meth:`scaled`)."""
        return self._ew

    @property
    def factors(self) -> tuple:
        """The factors, structures of dimension 1, without the product's weights."""
        return self._factors

    @property
    def factor_names(self) -> tuple:
        """One name per factor (default f0, f1, …)."""
        return self._fnames

    @property
    def name(self):
        return self._pname

    @property
    def assumptions(self):
        """The conjunction of the hypotheses of the factors, for each name the gravest status, with the factors'
        details (the coordinates are in the domain of the product if and only if each is in that of its factor:
        Bouleau 2003, Propositions IV.5–IV.6)."""
        keys = []
        for f in self._factors:
            keys += [k for k in f.assumptions if k not in keys]
        out = {}
        for k in keys:
            items = [(nm, f.assumptions[k]) for nm, f in zip(self._fnames, self._factors) if k in f.assumptions]
            st_ = max((a.status for _, a in items), key=_GRAVITY.__getitem__)
            out[k] = Assumption(k, st_, "conjunction of the factors",
                                None, "; ".join(f"{nm}: {a.status} ({a.detail or a.source})" for nm, a in items))
        return MappingProxyType(out)

    # --- points and coefficients ----------------------------------------------------------------------------------
    def _pts(self, at, *, interior=False):
        seq = _seq(at)
        if seq is None or len(seq) != self.dim:
            raise InputError(f"at must be a sequence of {self.dim} numbers (one per coordinate)")
        return [f._point(t, interior=interior) for f, t in zip(self._factors, seq)]

    def _cn(self, n, x):
        return self._ew[n] * self._factors[n]._coef.c(x)

    def _an(self, n, x):
        return self._ew[n] * self._factors[n]._coef.a(x)

    def _single(self):
        """A product of one factor as the factor with its effective weight (internal)."""
        f, w = self._factors[0], self._ew[0]
        if w == f._w:
            return f
        new = _rebuild(type(f), {k: getattr(f, k) for k in ErrorStructure.__slots__})
        object.__setattr__(new, "_w", w)
        object.__setattr__(new, "_weights", (w,))
        return new

    def density(self, *, at) -> float:
        """The product of the densities of the factors."""
        pts = self._pts(at)
        out = 1.0
        for f, x in zip(self._factors, pts):
            out *= f.density(at=x)
        return out

    def log_density(self, *, at) -> float:
        """The sum of the log-densities of the factors."""
        pts = self._pts(at)
        return float(_fsum([f.log_density(at=x) for f, x in zip(self._factors, pts)]))

    def diffusion(self, *, at) -> np.ndarray:
        """diag(wₙ cₙ(xₙ)), shape (d, d)."""
        pts = self._pts(at)
        with np.errstate(all="ignore"):
            return np.diag([_finite(float(self._cn(n, x)), "Γ[I]", x) for n, x in enumerate(pts)])

    def drift(self, *, at) -> np.ndarray:
        """(wₙ aₙ(xₙ)), shape (d,)."""
        pts = self._pts(at)
        with np.errstate(all="ignore"):
            return np.array([_finite(float(self._an(n, x)), "the drift", x) for n, x in enumerate(pts)])

    def _jets_at(self, f, pts, name="f"):
        cf = _Calls(f, name)
        return [_jet(cf, x) if self.dim == 1 else _jet(_Calls(_Section(cf, pts, n), name), x)
                for n, x in enumerate(pts)]

    def gamma(self, f, g=None, *, at) -> float:
        """Γ[f, g](x) = Σ wₙ cₙ(xₙ) ∂ₙf ∂ₙg (Γ[f] with g omitted)."""
        pts = self._pts(at)
        jf = self._jets_at(f, pts)
        jg = jf if g is None else self._jets_at(g, pts, "g")
        with np.errstate(all="ignore"):
            tot = float(self._cn(0, pts[0]) * jf[0][1] * jg[0][1])
            for n in range(1, self.dim):
                tot += float(self._cn(n, pts[n]) * jf[n][1] * jg[n][1])
        return _finite(tot, "Γ", tuple(pts))

    def local_bias(self, f, *, at) -> float:
        """ℒf(x) = Σ wₙ (aₙ ∂ₙf + ½ cₙ ∂ₙₙf): the interior differential expression."""
        pts = self._pts(at)
        jf = self._jets_at(f, pts)
        with np.errstate(all="ignore"):
            tot = float(self._an(0, pts[0]) * jf[0][1] + self._cn(0, pts[0]) * jf[0][2])
            for n in range(1, self.dim):
                tot += float(self._an(n, pts[n]) * jf[n][1] + self._cn(n, pts[n]) * jf[n][2])
        return _finite(tot, "the bias expression", tuple(pts))

    def bias(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        """Af(x) for f in the domain of the generator. The membership is not checked at the nodes in dimension ≥ 2:
        each section t ↦ f(…, t, …) through the point goes through the :meth:`ErrorStructure.domain` of its factor; a
        refuted section raises :class:`~errorcalculus.BoundaryError` even with ``assume_in_domain=True`` (f continuous: a section
        refuted at a point is refuted on a neighbourhood), and otherwise the membership is "not established": it
        raises unless ``assume_in_domain=True``, which declares it. Then Af(x) = :meth:`local_bias`."""
        pts = self._pts(at, interior=True)
        if self.dim == 1:
            return self._single().bias(f, at=pts[0], kinks=kinks, assume_in_domain=assume_in_domain)
        if not isinstance(assume_in_domain, bool):
            raise InputError("assume_in_domain must be True or False")
        if tuple(kinks):
            raise InputError("kinks are for dimension 1 in this version")
        refuted = []
        for n, (fac, nm) in enumerate(zip(self._factors, self._fnames)):
            chk = fac.domain(_Section(f, pts, n))
            refuted += [f"section {nm}: {a.name} ({a.detail})" for a in chk.conditions if a.status == "refuted"]
        if refuted:
            raise BoundaryError("f is not in the domain of the generator: refuted " + "; ".join(refuted))
        if not assume_in_domain:
            raise BoundaryError("the membership of f in the domain of the generator is not established in dimension "
                                f"{self.dim} (the sections through the point pass the checks of their factors, which "
                                "does not decide it): assume_in_domain=True declares it; local_bias gives the "
                                "interior expression")
        if all(f._null for f in self._factors):
            return 0.0
        return self.local_bias(f, at=pts)

    # --- energy ---------------------------------------------------------------------------------------------------
    def energy(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        """ℰ(f, g) = ½ E[Σ wₙ cₙ ∂ₙf ∂ₙg] by the tensor product of the rules of the factors (at most 20 000 nodes:
        fewer nodes per factor otherwise), checked with half the nodes per factor; ``method``, ``budget`` and ``seed``
        as for dimension 1 (``budget``: calls of f by the tensor rule and its check together, one per node and
        coordinate). When the smallest tensor rule exceeds 20 000 nodes, the quadrature is refused
        (:class:`~errorcalculus.InputError`): use ``method="sampling"``. A product of one factor is its factor, with its
        effective weight (every argument, ``kinks`` included). With a factor whose law has a density, the share of the
        integral at the outermost nodes of its rule is checked as in dimension 1."""
        if self.dim == 1:
            return self._single().energy(f, g, kinks=kinks, nodes=nodes, method=method, budget=budget, seed=seed)
        if tuple(kinks):
            raise InputError("kinks are for dimension 1 in this version")
        cf = _Calls(f)
        cg = None if g is None else _Calls(g, "g")
        mode, nodes, N = _energy_args(method, None if budget is None else budget, seed, nodes)
        d = self.dim

        def derivs(X, n):
            out = [np.array([_jet(_Calls(_Section(cf, list(X[:, i]), n)), X[n, i])[1] for i in range(X.shape[1])])]
            if cg is not None:
                out.append(np.array([_jet(_Calls(_Section(cg, list(X[:, i]), n)), X[n, i])[1]
                                     for i in range(X.shape[1])]))
            return out

        coefs = [(lambda X, n=n: self._cn(n, X)) for n in range(d)]
        if mode == "sampling":
            Z = self.sample(N, seed=seed)
            return _sampled_energy(derivs, coefs, Z, N, cf, cg)
        if budget is not None:
            per = max(4, int(nodes ** (1.0 / d)))
            per -= per % 2
            ns = [per] * d
        else:
            ns = [int(nodes) if nodes is not None else getattr(fac._law, "default_nodes", _NODES)
                  for fac in self._factors]
        cache = {}
        calls = d * (2 if g is f else 1)                  # calls of f per node of the tensor rule

        def rule(j, n):
            if (j, n) not in cache:
                cache[(j, n)] = _law_rule(self._factors[j]._law, n)
            return cache[(j, n)]

        def build(ns):
            allr = [[rule(j, n // k) for j, n in enumerate(ns)] for k in (1, 2)]
            return allr, math.prod(len(x) for x, _, _ in allr[0]), calls * sum(math.prod(len(x) for x, _, _ in r)
                                                                               for r in allr)

        smallest = math.prod(len(rule(j, 4)[0]) for j in range(d))
        if smallest > 20000:
            raise InputError(f"the smallest tensor rule has {smallest} nodes, beyond 20 000: use method='sampling'")
        allr, size, need = build(ns)
        while size > 20000 or (budget is not None and need > budget):
            if all(n <= 4 for n in ns):
                if size > 20000:
                    raise InputError(f"the smallest tensor rule has {size} nodes, beyond 20 000: use method='sampling'")
                raise InputError(f"budget {budget} is too small: the tensor rule and its check need {need} calls of f "
                                 f"({calls} per node)")
            i = int(np.argmax(ns))
            ns[i] = max(4, ns[i] // 2 if size > 20000 else ns[i] - 2)
            allr, size, need = build(ns)
        dens = [isinstance(fac._law, _dens.DensityLaw) for fac in self._factors]
        bad = next((f"factor {j}: {b}" for rules in allr for j, (_, _, b) in enumerate(rules) if b), None)
        allr = [[(x, w) for x, w, _ in rules] for rules in allr]
        tails = []
        grids = []
        for rules in allr:
            if any(dens):
                marks = []
                for j, (x, _) in enumerate(rules):
                    mk = np.zeros(len(x), dtype=bool)
                    if dens[j]:
                        o = np.argsort(x, kind="stable")
                        mk[np.concatenate([o[:2], o[-2:]])] = True
                    marks.append(mk)
                Mk = np.meshgrid(*marks, indexing="ij")
                tails.append(np.nonzero(np.any(np.stack([m_.ravel() for m_ in Mk]), axis=0))[0])
            G = np.meshgrid(*[x for x, _ in rules], indexing="ij")
            W = np.meshgrid(*[w for _, w in rules], indexing="ij")
            X = np.stack([g_.ravel() for g_ in G])
            Wt = np.prod(np.stack([w_.ravel() for w_ in W]), axis=0)
            vals = np.zeros(X.shape[1])
            for n in range(d):
                D = derivs(X, n)
                vals = vals + 0.5 * coefs[n](X[n]) * D[0] * (D[0] if cg is None else D[1])
            grids.append((vals, Wt))
        method_ = f"tensor product of the rules of the factors ({' × '.join(str(n) for n in ns)})"
        return _integral(grids[0][0], grids[0][1], grids[1][0], grids[1][1], method_, cf.n + (cg.n if cg else 0),
                         "energy", bad, tuple(tails) if tails else None)

    # --- what is for dimension 1 ------------------------------------------------------------------------------------
    def _one_dim(self, what):
        raise InputError(f"{what} is for structures of dimension 1 in this version (this product has dimension "
                         f"{self.dim}): apply it to a factor, or to a section")

    def domain(self, f, *, kinks=(), nodes=None):
        if self.dim == 1:
            return self._single().domain(f, kinks=kinks, nodes=nodes)
        self._one_dim("domain")

    def check_generator(self, f, g, *, kinks=(), nodes=None):
        if self.dim == 1:
            return self._single().check_generator(f, g, kinks=kinks, nodes=nodes)
        self._one_dim("check_generator")

    def check_drift(self, drift, *, nodes=None):
        if self.dim == 1:
            return self._single().check_drift(drift, nodes=nodes)
        self._one_dim("check_drift")

    def flux(self, f, *, at):
        if self.dim == 1:
            return self._single().flux(f, at=self._pts(at)[0])
        self._one_dim("flux")

    # --- constructions, law, bridge -----------------------------------------------------------------------------------
    def scaled(self, weight) -> ProductStructure:
        """Every weight of the product multiplied by w > 0."""
        w = _number(weight, "weight")
        if not w > 0.0:
            raise InputError("the weight must be positive")
        ew = [v * w for v in self._ew]
        _check_weights(ew)
        return ProductStructure._of(self._factors, ew, self._fnames)

    @property
    def law(self):
        """The product law as a :class:`errorcalculus.limits.Law`, when every factor is normal (or every factor
        uniform); otherwise :class:`~errorcalculus.InputError` (use :meth:`sample`)."""
        from . import limits as _lim
        Ls = [f._law for f in self._factors]
        if all(isinstance(L, _Normal) for L in Ls):
            return _lim.Law.normal(dim=self.dim, mean=[L.m for L in Ls], std=[L.s for L in Ls])
        if all(isinstance(L, _Uniform) for L in Ls):
            return _lim.Law.uniform(dim=self.dim, low=[L.low for L in Ls], high=[L.high for L in Ls])
        raise InputError("the law of this product is not a Law of limits in this version (its factors are not all "
                         "normal or all uniform): sample gives its draws")

    def sample(self, size, *, seed=None) -> np.ndarray:
        """``size`` independent draws, shape (d, size): the factors drawn independently, in order."""
        if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 1:
            raise InputError("size must be a positive integer")
        rng = np.random.default_rng(seed)
        return np.stack([np.asarray(f._law.sample(rng, int(size)), dtype=float) for f in self._factors])

    def _bridge_points(self, at):
        return self._pts(at, interior=True)

    def _bridge_coefs(self, pts, drift=True):
        D = self.diffusion(at=pts)
        b = self.drift(at=pts) if drift else [None] * self.dim
        return [float(D[n, n]) for n in range(self.dim)], [None if v is None else float(v) for v in b]

    def _at_of(self, w):
        return tuple(float(t) for t in w)

    def _op_coef(self, w):
        at = self._at_of(w)
        return self.drift(at=at), self.diffusion(at=at)


def _seq(obj):
    """A list from a sequence given by the user, None when it is not one (a string, a 0-d array, a number) (internal)."""
    if isinstance(obj, (str, bytes)):
        return None
    try:
        return list(obj)
    except TypeError:
        return None


def _check_weights(ew):
    """The effective weights of a product positive and finite (internal)."""
    for w in ew:
        if not (math.isfinite(w) and w > 0.0):
            raise InputError(f"a cumulated weight is not representable ({w!r})")


def _rebuild_product(factors, pw, fnames):
    """Pickles of the first format: weights of the product, applied to the factors' own weights."""
    ew = [w * f._w for w, f in zip(pw, factors)]
    _check_weights(ew)
    return ProductStructure._of(factors, ew, fnames)


def _rebuild_product_ew(factors, ew, fnames):
    return ProductStructure._of(factors, ew, fnames)


def product(*structures, weights=None, names=None) -> ProductStructure:
    """The product of error structures (Bouleau 2003, § IV.2): independent coordinates, Γ = Σ wₙ Γₙ, drift (wₙ aₙ).
    Factors are structures of dimension 1 or products (flattened: their factors enter with the product of the
    weights). ``weights``: one positive finite number per argument (default 1), kept in
    :attr:`ProductStructure.weights` together with
    the factors' own weights (:meth:`ErrorStructure.scaled`); ``names``: one distinct name per flattened factor
    (default f0, f1, …). A product of one factor is admitted."""
    if not structures:
        raise InputError("product needs at least one structure")
    for S in structures:
        if not isinstance(S, ErrorStructure):
            raise InputError("product takes error structures")
    if weights is None:
        ws = [1.0] * len(structures)
    else:
        seq = _seq(weights)
        if seq is None or len(seq) != len(structures):
            raise InputError(f"weights must give one weight per structure ({len(structures)})")
        ws = [_number(w, "weight") for w in seq]
        if not all(w > 0.0 for w in ws):
            raise InputError("the weights must be positive")
    factors, ew = [], []
    for S, w in zip(structures, ws):
        if isinstance(S, ProductStructure):
            factors += list(S._factors)
            ew += [w * v for v in S._ew]
        else:
            factors.append(S)
            ew.append(w * S._w)
    _check_weights(ew)
    if names is None:
        fn = [f"f{i}" for i in range(len(factors))]
    else:
        seq = _seq(names)
        if seq is None or len(seq) != len(factors):
            raise InputError(f"names must give one name per factor ({len(factors)})")
        fn = [_check_name(n) for n in seq]
        if len(set(fn)) != len(fn):
            raise InputError("names must be distinct")
    return ProductStructure._of(factors, ew, fn)


def _name_arg(name, default):
    if name is None:
        return default
    if not isinstance(name, str):
        raise InputError("name must be a string")
    return name


def _outer_nodes(xn, xh):
    out = []
    for X in (xn, xh):
        o = np.argsort(X, kind="stable")
        out.append(np.concatenate([o[:2], o[-2:]]))
    return tuple(out)


def _classify_ends(law, coef):
    """(regular, limits of p c, details) at the two ends (internal): an infinite end is not regular; a finite end e
    is classed by the exponent α of p c ~ K·dist^α, estimated at 2⁻²⁰ and 2⁻⁴⁰ of the width (α ≥ 1.5: not regular;
    otherwise treated as regular). The limit of p c is its value at e when p and c are finite there, 0 when α ≥ 0.1
    and p c decreases towards e, unknown (None) otherwise."""
    regular, pcs, details = [], [], []
    width = law.high - law.low
    for e, sgn in ((law.low, 1.0), (law.high, -1.0)):
        if not math.isfinite(e):
            regular.append(False)
            pcs.append(None)
            details.append(f"{e!r}: infinite end")
            continue
        W = width if math.isfinite(width) else law.scale
        lp = []
        for d in (W * 2.0 ** -20, W * 2.0 ** -40):
            x = e + sgn * d
            with np.errstate(all="ignore"):
                c = float(coef.c(x))
                lp.append(float(law.log_density(x)) + (math.log(c) if c > 0.0 else -math.inf))
        l1, l2 = lp
        if math.isfinite(l1) and math.isfinite(l2):
            alpha = (l1 - l2) / (20.0 * math.log(2.0))
        elif l2 == -math.inf and (math.isfinite(l1) or l1 == -math.inf):
            alpha = math.inf
        else:
            alpha = math.nan
        reg = not alpha >= 1.5
        pc = None
        try:
            with np.errstate(all="ignore"):
                lpe, ce = float(law.log_density(e)), float(coef.c(e))
        except Exception:   # noqa: BLE001 — the user's functions may refuse the end itself
            lpe, ce = math.nan, math.nan
        if math.isfinite(lpe) and math.isfinite(ce) and ce >= 0.0:
            pc = 0.0 if ce == 0.0 else math.exp(lpe + math.log(ce))
            pc = pc if math.isfinite(pc) else None
        if pc is None and alpha >= 0.1 and (l2 < l1 or l2 == -math.inf):
            pc = 0.0
        regular.append(reg)
        pcs.append(pc)
        details.append(f"{e!r}: α ≈ {alpha:.3g}, " + ("not regular" if not reg else "treated as regular")
                       + ("" if pc is None else f", p·c → {pc:.6g}"))
    return tuple(regular), tuple(pcs), "; ".join(details)


def _density_structure(law, coef, name, extra, check_c=True):
    """A structure on an internal law with a density (internal): c checked at the nodes, ends classed, the energy
    and the domain of I computed."""
    x, _ = law.rule(law.default_nodes)
    with np.errstate(all="ignore"):
        c = coef.c(x)
    if check_c and not np.all(np.isfinite(c) & (c >= 0.0)):
        i = int(np.argmax(~(np.isfinite(c) & (c >= 0.0))))
        raise StructureError(f"Γ[I] = gamma(x) must be finite and non-negative inside the support: gamma({x[i]!r}) = "
                             f"{c[i]!r}")
    null = False                                      # Γ ≡ 0 is never concluded from the nodes of a callable
    if np.all(c == 0.0):
        warnings.warn(f"{name}: gamma vanishes at every node of the rule: the integrals do not see the error it "
                      "carries (it is not taken as the null form)", StructureWarning, stacklevel=3)
    regular, pcs, ends = _classify_ends(law, coef)
    nrm = Assumption("normalized", law.norm_status, "double exponential rule (Takahasi–Mori)", law.norm_error,
                     law.norm_detail)
    a = {"normalized": nrm, **extra,
         "closable": Assumption("closable", "declared", _HAMZA, None,
                                "the continuity of p and c is not checked on a callable"),
         "reflecting_closure": Assumption("reflecting_closure", "by construction",
                                          "dimension 1: closure of the C¹ functions up to the boundary, no trace "
                                          "condition"),
         "regular_ends": Assumption("regular_ends", "checked", "exponent of p c estimated at 2⁻²⁰ and 2⁻⁴⁰ of the "
                                    "width", None, ends)}
    S = ErrorStructure._make(law=law, coef=coef, regular=regular, pc_ends=pcs, assumptions=a, name=name, null=null)
    if "identity_energy_finite" not in extra:
        E = S.energy(_identity)
        S._assumptions["identity_energy_finite"] = Assumption(
            "identity_energy_finite", E.status, "∫ p c < ∞ (the energy of I, by the rule of the law)", E.error,
            E.message or "the rule and its check agree")
    D = S.domain(_identity)
    S._assumptions["coordinates_in_domain"] = Assumption(
        "coordinates_in_domain", D.status, "domain(I): the conditions of the domain, checked numerically", None,
        D.message or "I passes the checks of domain")
    return S


def _from_density_law(law, q, is_log, gamma, name):
    return _density_structure(law, _DensityCoef(gamma, q, is_log, (law.low, law.high)), name, {})


def _gamma_arg(gamma):
    g = _number(gamma, "gamma")
    if g < 0.0:
        raise StructureError("Γ[I] = gamma must be non-negative (an error variance)")
    return g


def _warn_null(g, what):
    if g == 0.0:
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
    gam = None if gamma is None else _gamma_arg(gamma)
    if s == 0.0:
        if gam is not None and gam > 0.0:
            raise StructureError("a Dirac law with Γ ≠ 0 is not an error structure (Bouleau 2003, Remark V.1, p. 74: "
                                 "an erroneous quantity is random)")
        raise StructureError("a Dirac law (with Γ = 0) is admissible, but laws with atoms are outside the perimeter "
                             "of this version")
    if gam is None:
        gam, k = s * s, 1.0
        if not (math.isfinite(gam) and gam > 0.0):
            raise InputError(f"std² = Γ[I] is not representable for std = {s!r}: rescale the variable")
    else:
        k = (gam / s) / s
        if not math.isfinite(k) or (gam > 0.0 and k == 0.0):
            raise InputError(f"γ/σ² is not representable for gamma = {gam!r}, std = {s!r}: rescale the variable")
    _warn_null(gam, "ornstein_uhlenbeck")
    indom = Assumption("coordinates_in_domain", "by construction", "Bouleau 2003, Example III.2, p. 34",
                       detail="I ∈ L², I″ − (x − m) I′/σ² ∈ L²")
    return OrnsteinUhlenbeck._make(law=_Normal(m, s), coef=_OUCoef(m, gam, k), regular=(False, False),
                                   pc_ends=(None, None), name="ornstein_uhlenbeck",
                                   assumptions=_common("Bouleau 2003, Example III.2, p. 34 (Chapter II)", indom),
                                   extra=(m, s, k), null=gam == 0.0)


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
    if not (math.isfinite(h - l) and 1.0 / (h - l) > 0.0):
        raise InputError("the width high − low is not representable: rescale the variable")
    law = _Uniform(l, h)
    if isinstance(gamma, str):
        if gamma != "no_boundary":
            raise InputError("gamma must be a number or 'no_boundary'")
        indom = Assumption("coordinates_in_domain", "by construction", "Bouleau 2003, Lemma VI.2, p. 94",
                           detail="the ends are not regular (∫ dx/(p c) = ∞)")
        return ErrorStructure._make(law=law, coef=_NoBoundaryCoef(l, h), regular=(False, False), pc_ends=(0.0, 0.0),
                                    name="uniform without border terms",
                                    assumptions=_common("Bouleau 2003, § VI.1.1, p. 93–95", indom))
    g = _gamma_arg(gamma)
    _warn_null(g, "uniform")
    pc = g / (h - l)
    if g > 0.0 and not (math.isfinite(pc) and pc > 0.0):
        raise InputError("gamma/(high − low) is not representable: rescale the variable")
    if g > 0.0:
        indom = Assumption("coordinates_in_domain", "refuted", "Bouleau 2003, Example III.3 and Remark III.5, p. 34–36",
                           detail=f"the flux p·c·I′ = {pc:.6g} at both ends, which are regular")
    else:
        indom = Assumption("coordinates_in_domain", "by construction", "null form")
    return ErrorStructure._make(law=law, coef=_ConstCoef(g), regular=(g > 0.0, g > 0.0), pc_ends=(pc, pc),
                                name="uniform", assumptions=_common("Bouleau 2003, Example III.3, p. 34", indom),
                                null=g == 0.0)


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
    ~ x^{k+1} at 0, exponentially small at ∞); I is in the domain. ``law`` may also be a law built by
    :meth:`errorcalculus.limits.Law.from_density` on (0, ∞): then the drift is α²x + ½α²x²(log p)′, and the hypotheses
    are those of :meth:`ErrorStructure.from_density`."""
    from . import limits as _lim
    if isinstance(law, _lim.Law):
        if law._kind != "density" or law._coords[0][1][1] is None:
            raise InputError("law must be 'exponential', 'gamma', or a Law built by Law.from_density")
        if shape is not None or scale != 1.0:
            raise InputError("shape and scale belong to the law: give them to Law.from_density, not here")
        dl = law._coords[0][1][0]
        if not (dl.low >= 0.0 and dl.high == math.inf):
            raise InputError("the law of a multiplicative structure must live on ]0, ∞[ (support (0, inf))")
        al = _number(alpha, "alpha")
        al2 = al * al
        if al != 0.0 and not (math.isfinite(al2) and al2 > 0.0):
            raise InputError("alpha² is not representable")
        q, is_log = law._coords[0][1][1]
        return _from_density_law(dl, q, is_log, _Square(al2), "multiplicative(law)")
    if isinstance(law, str) and law == "exponential":
        if shape is not None:
            raise InputError("the exponential law has no shape parameter (use law='gamma')")
        k = 1.0
    elif isinstance(law, str) and law == "gamma":
        if shape is None:
            raise InputError("law='gamma' needs shape=")
        k = _number(shape, "shape")
        if not k > 0.0:
            raise InputError("shape must be positive")
    else:
        raise InputError("law must be 'exponential', 'gamma', or a Law built by Law.from_density")
    th = _number(scale, "scale")
    if not th > 0.0:
        raise InputError("scale must be positive")
    al = _number(alpha, "alpha")
    al2 = al * al
    if al != 0.0 and not (math.isfinite(al2) and al2 > 0.0):
        raise InputError("alpha² is not representable")
    _warn_null(al, "multiplicative")
    indom = Assumption("coordinates_in_domain", "by construction", "ends not regular; a(x) polynomial, in L²",
                       detail="Bouleau 2003, § VII.1.1 d), p. 140")
    return ErrorStructure._make(law=_Gamma(k, th), coef=_GammaCoef(al2, k, th), regular=(False, False),
                                pc_ends=(0.0, None), name=f"multiplicative({law})",
                                assumptions=_common(_HAMZA, indom), null=al == 0.0)


def lognormal(*, s0, sigma, r, t) -> ErrorStructure:
    """The homogeneous log-normal structure of Bouleau 2003, § VII.1.1, p. 139–140: the image of the
    Ornstein–Uhlenbeck structure (N(0, t), Γ[I] = 1) — built as ``ornstein_uhlenbeck(std=√t).scaled(1/t)``, whose
    weight 1/t is kept in :attr:`ErrorStructure.weights` — by x ↦ s₀ exp(σx + (r − σ²/2)t). Γ[I](y) = σ²y² and
    A[I](y) = (y/2)(σ²/2 + r − log(y/s₀)/t) (p. 140 e)); the domain of the generator is transported (f is in it when
    f∘φ is in that of the source). The coefficients have the limit 0 at y = 0. σ = 0 (a Dirac law) is refused."""
    a0, sg, rr, tt = _number(s0, "s0"), _number(sigma, "sigma"), _number(r, "r"), _number(t, "t")
    if not (a0 > 0.0 and tt > 0.0):
        raise InputError("s0 and t must be positive")
    if sg == 0.0:
        raise StructureError("sigma = 0 makes the law a Dirac mass: laws with atoms are outside the perimeter of this "
                             "version")
    src = ornstein_uhlenbeck(std=math.sqrt(tt)).scaled(1.0 / tt)
    sg = abs(sg)                                           # the law and Γ depend on σ² only (the source is symmetric)
    beta = (rr - sg * sg / 2.0) * tt
    if not math.isfinite(beta):
        raise InputError("(r − σ²/2)t is not representable")
    law = _ExpImage(src._law, a0, sg, beta)
    coef = _ExpImageCoef(src._coef, law)                   # the weight 1/t of the source is the structure's weight
    indom = Assumption("coordinates_in_domain", "by construction", "Bouleau 2003, § VII.1.1 e), p. 140",
                       detail="the ends 0 and ∞ are not regular")
    return ErrorStructure._make(law=law, coef=coef, regular=(False, False), pc_ends=(0.0, None),
                                name="lognormal", weight=src._w,
                                assumptions=_common("image of the Ornstein–Uhlenbeck structure (p. 140 a))", indom))
