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
not regular the flux condition follows from the others. This version treats every infinite end as not regular, which
holds for the factories but not for every density: with p = 1/(π(1 + x²)) and c = (1 + x²)², ∫ dx/(p c) < ∞ at ±∞
(such an end is outside the perimeter of this version, and the flux there is not checked). :meth:`ErrorStructure.domain`
checks these conditions numerically, function by function.

Beyond dimension 1: products of structures (Bouleau 2003, § IV.2), images by a map (§ IV.1: a diffeomorphism onto a
box, finitely many inverse branches, the affine image of a Gaussian structure; :class:`ImageStructure`), and a density
on a bounded box in dimension d ≥ 2 (:meth:`ErrorStructure.from_density`, with the conormal boundary term of the weak
form). :meth:`ErrorStructure.germ` gives the germ of a structure for layer 2 (:mod:`errorcalculus.limits`).

Diagnostics of closability, without a verdict: :func:`hamza_report` (dimension 1, the local exponents of p·c at its zeros)
and :class:`FormEvaluation` (the norms and the energies of a declared form, and those of the differences, along finitely many
terms of a sequence). Whether a function is in the domain of the generator, or its bias has a singular part, is the question of
:meth:`ErrorStructure.domain` and :meth:`ErrorStructure.check_generator`; whether a function is in the domain of the closed
form has no tool here.

Nothing here is called ``closable`` or ``is_dirichlet``: the hypotheses of each structure carry a status in
:attr:`ErrorStructure.assumptions` ("by construction", "checked", "declared", "not established", "refuted").
The ``evaluations`` of a report count the calls of the user's functions (a vectorised call counts once).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, replace as _dc_replace
from fractions import Fraction
from types import MappingProxyType

import numpy as np

from . import _scope
from . import _densities as _dens
from . import _rounding as _rnd
from . import _ties
from ._diagnostics import (
    FormEvaluation,
    HamzaPoint,
    HamzaReport,
    HamzaSide,
    Measure,
    WitnessTable,
    _regular_rows,
    _side,
    hamza_report,
)
from ._core import Model, Quantity, _by_name, _check_name, _is_number
from ._real import complex_message as _complex_message, has_complex as _has_complex, refuse_complex as _no_complex
from .compare import _fsum
from .errors import (
    BoundaryError,
    DomainError,
    FirstOrderError,
    GermError,
    InputError,
    NonDifferentiableError,
    NonFiniteError,
    StructureError,
    StructureWarning,
    TieWarning,
    TransportError,
    UncertifiedError,
)
from .operators import BiasOperator

__all__ = ["ErrorStructure", "OrnsteinUhlenbeck", "ProductStructure", "ImageStructure", "Assumption", "Integral",
           "DomainCheck",
           "GeneratorCheck", "DriftCheck", "STATUSES", "ornstein_uhlenbeck", "uniform", "jacobi", "multiplicative",
           "lognormal", "product", "hamza_report", "HamzaReport", "HamzaPoint", "HamzaSide", "Measure",
           "FormEvaluation", "WitnessTable", "StructureError", "BoundaryError", "StructureWarning"]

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
        c0, c1 = _d1(_Calls(self.gamma, "gamma"), t, "the coefficient Γ")
        try:
            if self.is_log:
                l1 = _d1(_Calls(self.q, "density"), t, "the density")[1]
            else:
                q0, q1 = _d1(_Calls(self.q, "density"), t, "the density")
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


def _jet_model(order: int) -> Model:
    """A model of the engine for the jets of a user's function at a point (internal). Layer 3 checks the ties of these
    functions itself (``_no_tie``, the two sides of an interface): the TieWarning of layer 1 is not given there; the
    model records that a tie was met, for :func:`_tie_sides`."""
    m = Model(order=order)
    m._quiet_ties = True
    m._declared_errors = False
    return m


def _uncounted(f):
    """The user's function under its wrappers, without the count of calls (internal)."""
    if isinstance(f, _Calls):
        return _uncounted(f.f)
    if isinstance(f, _Section):
        return _Section(_uncounted(f.f), f.pts, f.n)
    return f


def _tie_sides(m, f, x, what="a function") -> None:
    """After a run of the user's function f on the jets of the model m at the point x: when the engine met a tie there
    (a comparison of equal values whose errors differ), the two sides of the interface are compared at the first order
    (:mod:`._ties`, as ``_no_tie``). The TieWarning of G55 is given when they differ (a corner at the point), and when
    the check cannot follow f on its jets (a function of ``math``, a ``wrap``…): only a check that was made keeps it
    silent (internal). Nothing is computed when no tie was met or inside an integral, a check or a construction (the
    innermost block of :mod:`._scope` is quiet), and the values are unchanged."""
    if not m._tie_met or _scope.is_quiet():
        return
    pt = tuple(float(t) for t in np.ravel(np.asarray(x, dtype=float)))
    where = repr(pt[0]) if len(pt) == 1 else repr(pt)
    try:
        if _ties.check(_uncounted(f), pt, 1, powers=True):
            return
        why = ("the check of its two sides cannot follow the function (it does not run on the jets of the check), so "
               "the branch is not shown to be harmless")
    except NonDifferentiableError as e:
        why = ("the check cannot follow the branch the floats take at the point itself"
               if "cannot be followed" in str(e) else "its two sides differ there (a corner)")
    _scope.warn(f"layer 3: {what} decides a branch at a tie at {where} (a comparison of equal values, as max(x, c) "
                f"at x = c), and {why}: the derivative used is that of the branch the floats select, so the result at "
                "this point may depend on how the comparison is written; move the point, or write the function without "
                "the branch", TieWarning)


def _d1(f, x, what="a function", sides=True):
    """(f(x), f′(x)) by one first-order input of error 1 (internal); ``sides=False``: no check of a tie (the probes of
    an energy, which only read the terms)."""
    m = _jet_model(1)
    (q,) = m._from_factor(np.array([float(x)]), _ONE, _ZERO)
    F = f(q)
    if sides:
        _tie_sides(m, f, x, what)
    if isinstance(F, Quantity):
        if F._m is not m:
            raise InputError("the function returned a quantity of another model")
        out = (float(F._v), float(sum(F._s.values())))
    elif _is_number(F):
        out = (float(F), 0.0)
    else:
        _no_complex(F, "the function")
        raise InputError("the function must return a scalar (a number or a quantity) when called on a quantity")
    if not all(math.isfinite(v) for v in out):
        raise NonFiniteError(f"the function or its derivative is not finite at {x!r}")
    return out


def _jet(f, x, sides=True):
    """(f(x), f′(x), ½f″(x)) by one second-order input of error 1 and bias 0 (internal). ``sides=False`` at an end of
    the support, where the side outside does not count (no TieWarning there)."""
    m = _jet_model(2)
    (q,) = m._from_factor(np.array([float(x)]), _ONE, _ZERO)
    F = f(q)
    if sides:
        _tie_sides(m, f, x, "the function")
    if isinstance(F, Quantity):
        if F._m is not m:
            raise InputError("the function returned a quantity of another model (computed from quantities outside "
                             "its argument)")
        out = (float(F._v), float(sum(F._s.values())), float(F._a))
    elif _is_number(F):
        out = (float(F), 0.0, 0.0)
    else:
        _no_complex(F, "the function")
        raise InputError("the function must return a scalar (a number or a quantity) when called on a quantity")
    if not all(math.isfinite(v) for v in out):
        raise NonFiniteError(f"the function or its derivatives are not finite at {x!r}")
    return out


def _prod3(a, b, c) -> float:
    """a·b·c by mantissas and exponents: the same bits as (a·b)·c where no partial product leaves the normal range,
    and no intermediate underflow or overflow when the result is representable (internal)."""
    (ma, ea), (mb, eb), (mc, ec) = (math.frexp(float(t)) if math.isfinite(t) else (float(t), 0) for t in (a, b, c))
    with np.errstate(all="ignore"):
        m = float(np.float64(ma) * mb * mc)
    if not math.isfinite(m) or m == 0.0:
        return m
    try:
        return math.ldexp(m, ea + eb + ec)
    except OverflowError:
        return math.copysign(math.inf, m)


def _no_tie(f, x, d=1, order=1):
    """Refuses the point x when f, run on jets of order 2, decides a branch there at a tie of a quantity that depends
    on the point and the two sides of the interface differ up to ``order`` (x if x >= 0 else -x, max(x, 0) at 0; a
    plateau joined by a C² polynomial passes): :class:`~errorcalculus.NonDifferentiableError` (internal, see
    :mod:`._ties`). The engine compares values only; a function that does not run on these jets is not checked here."""
    _ties.check(f, tuple(float(t) for t in np.ravel(np.asarray(x, dtype=float)))[:d] if d > 1 else
                (float(np.ravel(np.asarray(x, dtype=float))[0]),), order)


def _jets(f, xs):
    J = np.array([_jet(f, x) for x in xs])
    return J[:, 0], J[:, 1], J[:, 2]


def _value(f, x) -> float:
    """f(x) on a plain number, without derivatives (internal)."""
    v = f(float(x))
    if isinstance(v, Quantity):
        raise InputError("the function returned a quantity on a plain number")
    _no_complex(v, "the function")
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


def _at_advice(name):
    """What to write when the point of ``name`` is not given by name (internal)."""
    return lambda *args: (f"the point is given by name: write {name}(at={float(args[0])!r})" if len(args) == 1 and _is_number(args[0]) else
                          f"the point is given by name: write {name}(at=y), y the point")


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

    def _c_at(self, x) -> float:
        """c at one point read by a public method, refused when negative (the nodes of the construction do not show
        c ≥ 0 between them) (internal)."""
        with np.errstate(all="ignore"):
            c = float(self._c(x))
        if c < 0.0:
            raise StructureError(f"Γ[I] = gamma(x) must be non-negative: gamma({x!r}) = {c!r}")
        return c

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
    @_scope.entry
    @_by_name(_at_advice("density"), 0, "at")
    def density(self, *, at) -> float:
        """p(x) (at a finite end of the support, its value or its limit, possibly 0 or infinite)."""
        with _scope.reading():
            return self._density_impl(at=at)

    def _density_impl(self, *, at) -> float:
        x = self._point(at)
        with np.errstate(all="ignore"):
            v = float(self._law.density(x))
        return _finite(v, "p", x) if self._interior(x) else v

    @_scope.entry
    @_by_name(_at_advice("log_density"), 0, "at")
    def log_density(self, *, at) -> float:
        """log p(x) (at a finite end, possibly infinite)."""
        with _scope.reading():
            return self._log_density_impl(at=at)

    def _log_density_impl(self, *, at) -> float:
        x = self._point(at)
        with np.errstate(all="ignore"):
            v = float(self._law.log_density(x))
        return _finite(v, "log p", x) if self._interior(x) else v

    @_scope.entry
    def diffusion(self, *, at) -> np.ndarray:
        """c(x) = Γ[I](x), shape (1, 1)."""
        with _scope.reading():
            return self._diffusion_impl(at=at)

    def _diffusion_impl(self, *, at) -> np.ndarray:
        x = self._point(at)
        return np.array([[_finite(self._c_at(x), "Γ[I]", x)]])

    @_scope.entry
    def drift(self, *, at) -> np.ndarray:
        """The coefficient a(x) = (p c)′(x)/(2p(x)), shape (1,). It is A[I](x) only if I is in the domain of the
        generator: see ``assumptions["coordinates_in_domain"]``."""
        with _scope.reading():
            return self._drift_impl(at=at)

    def _drift_impl(self, *, at) -> np.ndarray:
        x = self._point(at)
        with np.errstate(all="ignore"):
            return np.array([_finite(float(self._a(x)), "the drift", x)])

    @_scope.entry
    def flux(self, f, *, at) -> np.ndarray:
        """The flux p(x) c(x) f′(x), shape (1,); at a finite end, the product of the limit of p c and of f′(e)."""
        with _scope.reading():
            return self._flux_impl(f, at=at)

    def _flux_impl(self, f, *, at) -> np.ndarray:
        x = self._point(at)
        _no_tie(f, x)
        _, d1, _ = _jet(_Calls(f), x)
        pc = self._pc(x)
        return np.array([_finite(0.0 if pc == 0.0 else pc * d1, "the flux", x)])

    # --- the three objects ------------------------------------------------------------------------------------------
    @_scope.entry
    def gamma(self, f, g=None, *, at) -> float:
        """Γ[f, g](x) = c(x) f′(x) g′(x) (Γ[f] with g omitted): the error variance (quadratic error) at the point."""
        with _scope.reading():
            return self._gamma_impl(f, g, at=at)

    def _gamma_impl(self, f, g=None, *, at) -> float:
        x = self._point(at)
        _no_tie(f, x)
        _no_tie(g, x)
        cf = _Calls(f)
        _, f1, _ = _jet(cf, x)
        g1 = f1 if g is None else _jet(_Calls(g, "g"), x)[1]
        return _finite(_prod3(self._c_at(x), f1, g1), "Γ", x)

    @_scope.entry
    def local_bias(self, f, *, at) -> float:
        """ℒf(x) = a(x) f′(x) + ½ c(x) f″(x): this is the interior differential expression, not the value of the
        generator unless f is in its domain (:meth:`bias`). It is defined where f is twice differentiable; at a kink,
        the engine raises :class:`~errorcalculus.NonDifferentiableError` (np.abs, np.maximum…), and so does this method
        when f, run on dual numbers, decides a branch at a tie there (x if x >= 0 else -x, max(x, 0) at 0)."""
        with _scope.reading():
            return self._local_bias_impl(f, at=at)

    def _local_bias_impl(self, f, *, at) -> float:
        x = self._point(at)
        _no_tie(f, x, order=2)
        _, f1, h2 = _jet(_Calls(f), x)
        c = self._c_at(x)
        with np.errstate(all="ignore"):
            return _finite(float(self._a(x) * f1 + c * h2), "the bias expression", x)

    @_scope.entry
    def bias(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        """Af(x), the value of the generator at an interior point, for f in its domain: f ∈ L²(P), ℰ[f] < ∞, ℒf ∈
        L²(P), no interior singular part, zero flux p c f′ at the regular ends. These conditions are first checked
        numerically (:meth:`domain`, with the declared ``kinks``). A refuted condition raises
        :class:`~errorcalculus.BoundaryError`, whatever ``assume_in_domain``; a condition that is not established raises
        it too, unless ``assume_in_domain=True``, which declares the undecided conditions (status "declared"). Then
        Af(x) = ℒf(x) (:meth:`local_bias`; at a kink itself the engine refuses the derivative); for the null form
        (Γ ≡ 0), Af = 0 on all of L²."""
        with _scope.reading():
            return self._bias_impl(f, at=at, kinks=kinks, assume_in_domain=assume_in_domain)

    def _bias_impl(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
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
        return _scope.call(self, "local_bias", f, at=x)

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
        if isinstance(kinks, (list, tuple, np.ndarray)):
            _no_complex(kinks, "kinks")
        try:
            ks = tuple(float(_no_complex(k, "kinks", TypeError)) for k in kinks)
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
        of calls of f and g together (quadrature: the rule and its check, one call of f per node and one of g when g is
        given, and the calls that look for a jump between nodes) or the number of draws (sampling, default 10 000);
        ``seed``: sampling only. ``nodes`` and ``budget`` exclude each other.

        Sampling assumes a finite variance of the terms. An estimated heavy tail of the terms at a finite end of the
        support, where they keep growing between the nearest draw and the end (an infinite energy, as the length of a
        random chord near the circle), gives a :class:`~errorcalculus.StructureWarning`. A heavy tail that is not at
        one finite end (an infinite end, two ends at once, an interior point, a product of structures) gives one too
        when its estimated exponent is below 1.2, as for exp(x²/4) under the normal law, whose energy is infinite:
        the estimate is finite, its standard error has no meaning, and the quadrature says "not established". Between
        1.2 and 1.5 such a tail is not reported (the terms of x⁴ under the normal law, of finite variance, are mostly
        estimated there for about half of the seeds at 10 000 draws; at 400 draws the estimate is rough, and they are often reported): the
        warning is an estimate, and a silent result is not a check of the variance. A jump of f (or g)
        between two neighbouring draws, where the derivatives at the draws see nothing (where p c does not vanish, the
        energy of a function with a jump is infinite), or a layer thinner than the draws, is looked for as the
        quadrature looks for it between its nodes (a change that the slopes of f at the two draws allow, as at a
        corner, is not one), with calls of f that are not counted: it gives a :class:`~errorcalculus.StructureWarning`,
        the status "not established", and the ``message`` says so; the value and the error are unchanged (no value
        replaces the estimate). An error of f during this search gives a warning, the status unchanged."""
        with _scope.quiet():
            return self._energy_impl(f, g, kinks=kinks, nodes=nodes, method=method, budget=budget, seed=seed)

    def _energy_impl(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        cf = _Calls(f)
        cg = None if g is None else _Calls(g, "g")
        half = budget is not None and g is not None and method != "sampling" and not isinstance(budget, bool) and \
            isinstance(budget, numbers.Integral) and budget >= 1
        mode, nodes, N = _energy_args(method, max(1, budget // 2) if half else budget, seed, nodes)
        if mode == "sampling":
            if tuple(kinks):
                raise InputError("kinks do not enter the sampled energy")
            z = self.sample(N, seed=seed)[0]

            def probe(pts):
                """½ c f′ g′ at interior points ``pts`` (calls not counted), or None (internal, G58). No filter of
                warnings: the user's code runs here (a reading it makes reports, a warning made an error propagates)."""
                try:
                    with np.errstate(all="ignore"):
                        f1 = np.array([_d1(_uncounted(cf), p, sides=False)[1] for p in pts])   # f′ only
                        g1 = f1 if cg is None else np.array([_d1(_uncounted(cg), p, sides=False)[1] for p in pts])
                        t = 0.5 * np.asarray(self._c(np.asarray(pts, dtype=float)), dtype=float) * f1 * g1
                except Warning:
                    raise                                   # a warning the user's filters turn into an error
                except Exception:  # noqa: BLE001 — not computable near the end: the tail is reported
                    return None
                return t

            jets = {}

            def derivs(X, n):
                jets["f"] = _jets(cf, X[0])
                if cg is not None:
                    jets["g"] = _jets(cg, X[0])
                return [jets["f"][1]] + ([] if cg is None else [jets["g"][1]])

            I = _sampled_energy(derivs, [self._c], z[None, :], N, cf, cg, (self._law.low, self._law.high), probe)
            if self._null:                                # Γ ≡ 0 by construction: every f of L² has energy 0
                return I
            return self._sampled_jump(I, z, jets, cf, cg)
        ks = self._kinks(kinks)
        xn, wn, xh, wh, method, bad = self._rules(nodes, ks)
        probes = 0 if self._null else 4 * len(ks) * (1 if cg is None else 2)   # the values on both sides of each kink
        if budget is not None:
            k = 1 if g is None else 2                     # a bilinear energy: a call of f and one of g per node
            while k * (xn.size + xh.size) + probes > budget and not ks and nodes > 4:
                nodes -= 2
                xn, wn, xh, wh, method, bad = self._rules(nodes, ks)
            if k * (xn.size + xh.size) + probes > budget:
                raise InputError(f"budget {budget} is too small: the rule and its check need "
                                 f"{k * (xn.size + xh.size) + probes} calls of f" + ("" if g is None else " and g")
                                 + (" (the composite rule between the kinks, and the values beside them)" if ks
                                    else ""))
        vals, jn = [], None
        for X in (xn, xh):
            jf = _jets(cf, X)
            jg = jf if cg is None else _jets(cg, X)
            vals.append(0.5 * self._c(X) * jf[1] * jg[1])
            jn = (jf, jg) if jn is None else jn
        I = _integral(vals[0], wn, vals[1], wh, method, cf.n + (cg.n if cg else 0), "energy", bad,
                      self._tails(xn, xh))
        if self._null:                                    # Γ ≡ 0 by construction: every f of L² has energy 0
            return I
        notes = []
        for c_, nm in ((cf, "f"),) + (((cg, "g"),) if cg is not None else ()):
            notes += [m.replace("f itself", f"{nm} itself", 1) for xk, jp, _, m in self._kink_jumps(c_, ks)
                      if jp is None and m.startswith("f itself jumps")]
        for c_, j_, nm in ((cf, jn[0], "f"),) + (((cg, jn[1], "g"),) if cg is not None else ()):
            if notes:
                break
            used = cf.n + (cg.n if cg else 0)
            lim = None if budget is None else c_.n + max(0, budget - used)
            unres = self._unexplained(c_, xn, j_, skip=ks, limit=lim)
            if unres is not None:
                notes.append(self._unexplained_detail(unres).replace("f changes", f"{nm} changes", 1))
        if notes:
            return Integral(I.value, I.error, I.method, cf.n + (cg.n if cg else 0), "not established", "; ".join(notes))
        return Integral(I.value, I.error, I.method, cf.n + (cg.n if cg else 0), I.status, I.message)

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
            _, d1, _ = _jet(f, e, sides=False)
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
            jumps, vjumps, mag, vmag = [], [], 0.0, 0.0
            try:
                for dd in (d, d / 2):
                    r0, r1, r2 = _jet(cf, xk + dd)
                    l0, l1, l2 = _jet(cf, xk - dd)
                    jumps.append((r1 - 2.0 * dd * r2) - (l1 + 2.0 * dd * l2))
                    vjumps.append((r0 - l0) - dd * (r1 + l1))      # f itself: its change beyond ∫f′ across the kink
                    mag = max(mag, abs(r1), abs(l1))
                    vmag = max(vmag, abs(r0), abs(l0))
            except _UNDEFINED as exc:
                out.append((xk, None, mag, f"f is not differentiable next to the kink at {xk!r} ({exc})"))
                continue
            vround = _KINK_ROUND * _U * (vmag + (d + abs(xk)) * mag)      # values, and the rounding of x ± d itself
            if min(abs(vjumps[0]), abs(vjumps[1])) > 16.0 * vround and \
                    abs(vjumps[0] - vjumps[1]) <= 1e-3 * abs(vjumps[1]):
                out.append((xk, None, mag, f"f itself jumps by {vjumps[1]:.6g} at the kink {xk!r}: a function with a "
                                           "jump is not in the domain of the form"))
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

    def _unexplained(self, f, X, jet, skip=(), limit=None, slopes=False):
        """A change of f between two neighbouring nodes that its derivatives at the nodes do not account for — a jump
        of f, or a layer thinner than the rule — as (u, v, change, x) or None (internal). On [u, v] of width w, the gap
        f(v) − f(u) − w(f′(u) + f′(v))/2 of the trapezoid is, for a smooth f, w³|f‴|/12 ≈ w²|f″(v) − f″(u)|/12, and the
        gap of the corrected trapezoid (the same minus w²(f″(u) − f″(v))/12, exact on cubics) is of a higher order. The
        interval is a candidate when the first gap exceeds 12 times that prediction, or else when the second exceeds
        half of the correction w²|f″(u) − f″(v)|/12 (the correction does not account for the change), the gap t so
        chosen exceeding 1e-6 of the range of f at the nodes and 2¹⁰ ulps of the values and of the points (no call of f;
        a smaller jump is not looked for); it is kept when one half of [u, v] keeps at least t/2 of the same gap at the
        midpoint (a resolved smooth gap drops to an eighth for the trapezoid, to a thirty-second for the corrected one);
        a candidate of the corrected trapezoid is kept only if, at the end of the halvings, its gap on the last interval
        still exceeds 16 times the rounding of that interval and 1e-6 of the range of f (a jump keeps its size; a smooth
        f under nodes too coarse for it ends resolved, down to the rounding; a halving stopped where f is not defined
        keeps the candidate). A heuristic: a jump can still hide where both gaps stay within these margins. x: the point found by up to 60
        halvings towards the larger half gap (None when ``limit``, the largest count of calls of f, stops the search before a
        candidate is decided: then the candidate is reported, undecided). Intervals that contain a point of ``skip``
        (declared kinks, whose jumps of f are measured there) are not searched. With ``slopes`` (the search between
        draws), an interval is a candidate only if its gap also exceeds twice its width times the larger of |f′| at its
        ends: a corner of f (|x|, a smoothed |x|) changes f no more than its slopes allow, and its energy is finite;
        a jump or a layer thinner than the interval does; the final check of the corrected trapezoid is not made (a
        layer with a draw in it ends resolved by the halvings, while the draws miss its energy)."""
        f0, d1, h2 = (np.asarray(t, dtype=float) for t in jet)
        order = np.argsort(X)
        X, f0, d1, h2 = X[order], f0[order], d1[order], h2[order]
        scale = float(np.max(np.abs(f0)))
        span = float(np.max(f0) - np.min(f0))     # a value computed by cancellation carries the rounding of its terms
        sk = np.asarray(skip, dtype=float)

        def gap(fu, du, fv, dv, w):
            return abs(fv - fu - 0.5 * (du + dv) * w)

        def gapc(fu, du, hu, fv, dv, hv, w):                     # Hermite: minus w²(f″(u) − f″(v))/12
            return abs(fv - fu - 0.5 * (du + dv) * w - w * w * (hu - hv) / 6.0)

        def rnd(fu, du, fv, dv, w, at):
            # the values, the trapezoid, and the rounding of the points themselves (an ulp of x times f′)
            return _KINK_ROUND * _U * (abs(fu) + abs(fv) + (abs(du) + abs(dv)) * (w + at)) + _U * scale

        for i in range(len(X) - 1):
            u, v = float(X[i]), float(X[i + 1])
            if sk.size and np.any((sk >= u) & (sk <= v)):
                continue
            w = v - u
            fu, du, fv, dv = float(f0[i]), float(d1[i]), float(f0[i + 1]), float(d1[i + 1])
            g = gap(fu, du, fv, dv, w)
            hu, hv = float(h2[i]), float(h2[i + 1])
            allowed = 2.0 * w * w * abs(hv - hu)                  # 12 × w²|f″(v) − f″(u)|/12, f″ = 2·h2
            gc = gapc(fu, du, hu, fv, dv, hv, w)
            r = 16.0 * (rnd(fu, du, fv, dv, w, max(abs(u), abs(v))) + _KINK_ROUND * _U * w * w * (abs(hu) + abs(hv)))
            if g > allowed and g > 1e-6 * span and g > r:
                pick, t = (lambda a, b, c, d, e, f_, ww: gap(a, b, d, e, ww)), g     # the trapezoid
            elif gc > w * w * abs(hu - hv) / 12.0 and gc > 1e-6 * span and gc > r:
                pick, t = gapc, gc                                # the corrected trapezoid: more than half its correction
            else:
                continue
            if slopes and not t > 2.0 * w * max(abs(du), abs(dv)):
                continue                                  # a corner: the slopes at the ends account for the change
            if limit is not None and f.n >= limit:
                return u, v, fv - fu, None
            m = 0.5 * (u + v)
            try:
                fm, dm, hm = _jet(f, m)
            except _UNDEFINED:
                if slopes:
                    raise                                 # the search between draws says it stopped on an error
                return u, v, fv - fu, m
            hm = float(hm)
            if max(pick(fu, du, hu, fm, dm, hm, m - u), pick(fm, dm, hm, fv, dv, hv, v - m)) < 0.5 * t:
                continue
            budget_out = undefined = False
            for _ in range(60):
                m = 0.5 * (u + v)
                if not u < m < v:
                    break
                if limit is not None and f.n >= limit:
                    budget_out = True
                    break
                try:
                    fm, dm, hm = _jet(f, m)
                except _UNDEFINED:
                    if slopes:
                        raise
                    undefined = True
                    break
                hm = float(hm)
                if pick(fu, du, hu, fm, dm, hm, m - u) >= pick(fm, dm, hm, fv, dv, hv, v - m):
                    v, fv, dv, hv = m, fm, dm, hm
                else:
                    u, fu, du, hu = m, fm, dm, hm
            if pick is gapc and not slopes:
                # a jump keeps its gap down to the last halving; a smooth f, however coarse its nodes, ends resolved:
                # the last gap is compared with the rounding of the last interval (the smooth part of the first gap
                # does not set the threshold), and with the smallest jump looked for
                if budget_out:
                    return float(X[i]), float(X[i + 1]), float(f0[i + 1] - f0[i]), None
                wl = v - u
                last = pick(fu, du, hu, fv, dv, hv, wl)
                floor = 16.0 * (rnd(fu, du, fv, dv, wl, max(abs(u), abs(v)))
                                + _KINK_ROUND * _U * wl * wl * (abs(hu) + abs(hv)))
                if not undefined and not (last > floor and last > 1e-6 * span):
                    continue
            return float(X[i]), float(X[i + 1]), float(f0[i + 1] - f0[i]), 0.5 * (u + v)
        return None

    def _sampled_jump(self, I, z, jets, cf, cg):
        """The energy by sampling ``I``, with a warning when f (or g) changes between two neighbouring draws more than
        its derivatives at the draws allow (G61): the search of :meth:`_unexplained` on the sorted draws, with the jets
        already computed there; its calls of f (halvings, only where an interval is a candidate) are not counted, as
        those of the probe of a heavy tail (G58). A change found makes the status "not established"; the value and
        the error are unchanged (internal)."""
        for c_, nm in ((cf, "f"),) + (((cg, "g"),) if cg is not None else ()):
            try:
                found = self._unexplained(_uncounted(c_), z, jets[nm], slopes=True)
            except Warning:
                raise                                       # a warning the user's filters turn into an error
            except Exception as e:  # noqa: BLE001 — the search stops where f fails: said, the status kept
                text = (f"the search for a change of {nm} between the draws that its derivatives there do not allow "
                        f"stopped on an error of {nm} ({type(e).__name__}: {e}); a jump there is not excluded")
                _scope.warn(f"energy by sampling: {text}", StructureWarning)
                return Integral(I.value, I.error, I.method, I.evaluations, I.status, f"{I.message}; {text}")
            if found is None:
                continue
            u, v, change, x = found
            near = "" if x is None else f" (near x ≈ {x:.17g})"
            text = (f"{nm} changes by {change:.6g} between the draws {u:.6g} and {v:.6g} more than its derivatives "
                    f"there allow{near}: a jump of {nm}, which the derivatives at the draws do not see (where p c does "
                    f"not vanish, a function with a jump has an infinite energy), or a layer thinner than the "
                    "draws")
            _scope.warn(f"energy by sampling: {text}; the estimate {I.value:.6g} does not account for it, and its "
                        "status is \"not established\"", StructureWarning)
            return Integral(I.value, I.error, I.method, I.evaluations, "not established", f"{I.message}; {text}")
        return I

    @staticmethod
    def _unexplained_detail(found):
        u, v, change, x = found
        if x is None:
            return (f"f changes by {change:.6g} between the nodes {u:.6g} and {v:.6g} more than its derivatives there "
                    "allow, and the budget leaves no call to tell a jump of f or a thin layer from a smooth change")
        return (f"f changes by {change:.6g} between the nodes {u:.6g} and {v:.6g} more than its derivatives there "
                f"allow (near x ≈ {x:.17g}): a jump of f (not in the domain of the form) or a layer thinner than the "
                "rule; declare kinks=(x,) at a jump to have it measured, or use more nodes for a thin layer")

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
        with _scope.quiet():
            return self._domain_impl(f, kinks=kinks, nodes=nodes)

    def _domain_impl(self, f, *, kinks=(), nodes=None) -> DomainCheck:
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
            unres = self._unexplained(cf, xn, J[0], skip=ks)
            if unres is not None:                         # the rule does not see what f does between the nodes
                conds = [Assumption(a.name, "not established", "values of f against its derivatives at the nodes",
                                    None, self._unexplained_detail(unres))
                         if a.name in ("finite_energy", "bias_in_L2") else a for a in conds]
        else:
            unres = None
        ends = [self._end_flux(cf, k, f1max) for k in (0, 1)]
        declared = self._kink_jumps(cf, ks, max(f1max, _TINY_DERIV)) if (ks and J is not None) else []
        vjump = [m for _, jp, _, m in declared if jp is None and m.startswith("f itself jumps")]
        if vjump:                                         # f is not in the domain of the form there
            conds = [Assumption(a.name, "not established", "values of f beside a declared kink", None, "; ".join(vjump))
                     if a.name in ("finite_energy", "bias_in_L2") else a for a in conds]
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
            elif unres is not None:
                conds.append(Assumption("no_interior_singular_part", "not established",
                                        "values of f against its derivatives at the nodes", None,
                                        self._unexplained_detail(unres)))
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
        with _scope.quiet():
            return self._check_generator_impl(f, g, kinks=kinks, nodes=nodes)

    def _check_generator_impl(self, f, g, *, kinks=(), nodes=None) -> GeneratorCheck:
        cf, cg = _Calls(f), _Calls(g, "g")
        ks = self._kinks(kinks)
        xn, wn, xh, wh, method, bad = self._rules(nodes, ks)
        en, hn, jn = [], [], None
        for X in (xn, xh):
            jf = _jets(cf, X)
            jg = _jets(cg, X)
            _, f1, h2 = jf
            g0, g1, _ = jg
            en.append(0.5 * self._c(X) * f1 * g1)
            hn.append((self._a(X) * f1 + self._c(X) * h2) * g0)
            jn = (jf, jg) if jn is None else jn
        E = _integral(en[0], wn, en[1], wh, method, 0, "energy", bad)
        H = _integral(hn[0], wn, hn[1], wh, method, 0, "interior part E[ℒf·g]", bad)
        msgs = []
        for c_, j_, nm in ((cf, jn[0], "f"), (cg, jn[1], "g")):
            unres = self._unexplained(c_, xn, j_, skip=ks)
            if unres is not None:
                msgs.append(self._unexplained_detail(unres).replace("f changes", f"{nm} changes", 1))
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
        msgs += [m.replace("f itself", "g itself", 1) for _, jp, _, m in self._kink_jumps(cg, ks)
                 if jp is None and m.startswith("f itself jumps")]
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
        with _scope.quiet():
            return self._check_drift_impl(drift, nodes=nodes)

    def _check_drift_impl(self, drift, *, nodes=None) -> DriftCheck:
        cd = _Calls(drift, "drift")
        xn, wn, xh, wh, method, bad = self._rules(nodes, ())

        def values(X):
            r, complex_ = None, False
            try:
                r = cd(X.copy())                      # a copy: drift may write in its argument
                complex_ = _has_complex(r)
                b = None if complex_ else np.asarray(r, dtype=float).copy("K")  # a copy: the same array may come back
            except Warning:
                raise
            except Exception:   # noqa: BLE001 — a scalar function: called point by point below
                b = None
            if complex_:                              # outside the block, which would swallow the refusal
                _no_complex(r, "the proposed drift")
            if b is None or b.shape != X.shape:
                b = np.array([float(_no_complex(cd(float(x)), "the proposed drift")) for x in X])
            if not np.all(np.isfinite(b)):
                raise NonFiniteError("the proposed drift is not finite at some nodes")
            return b

        bn, bh = values(xn), values(xh)
        an, ah = self._a(xn), self._a(xh)
        # scaled to the largest value before any square (a drift of order 1e-200 must not square to 0), then rescaled
        top = float(max(np.max(np.abs(bn)), np.max(np.abs(an)), np.max(np.abs(bh)), np.max(np.abs(ah))))
        Sd = math.ldexp(1.0, math.frexp(top)[1] - 1) if top > 0.0 else 1.0  # 2^e ≤ top: exact, always representable
        un, uh, vn, vh = an / Sd, ah / Sd, bn / Sd, bh / Sd
        D = _integral((vn - un) ** 2, wn, (vh - uh) ** 2, wh, method, cd.n, "‖b − a‖²", bad)
        Na = Sd * math.sqrt(max(_fsum(wn * un * un), 0.0))
        Nb = Sd * math.sqrt(max(_fsum(wn * vn * vn), 0.0))
        l2 = Sd * math.sqrt(max(D.value, 0.0))
        i = int(np.argmax(np.abs(bn - an)))
        err = None if D.error is None else Sd * math.sqrt(D.error)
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
        with _scope.quiet():
            return self._scaled_impl(weight)

    def _scaled_impl(self, weight) -> ErrorStructure:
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
        return [float(_scope.call(self, "diffusion", at=x)[0, 0])], ([float(_scope.call(self, "drift", at=x)[0])]
                                                                     if drift else [None])

    def _bridge_full(self, pts, drift=True):
        """(c(x) as a matrix (d, d), a(x) as a list or None) at the point (internal)."""
        c, a = self._bridge_coefs(pts, drift)
        return np.diag(np.array(c, dtype=float)), (a if drift else None)

    def _at_of(self, w):
        return float(w[0])

    def _op_coef(self, w):
        at = self._at_of(w)
        return np.atleast_1d(_scope.call(self, "drift", at=at)), _scope.call(self, "diffusion", at=at)

    def _require_domain(self, what):
        a = self.assumptions["coordinates_in_domain"]
        if a.status not in ("by construction", "checked", "declared"):
            raise BoundaryError(f"{what}: the coordinates are not established in the domain of the generator "
                                f"(coordinates_in_domain: {a.status}; {a.detail}): A[I] has no value, and no bias can "
                                "be declared (first_order=True declares inputs without bias)")

    @_scope.entry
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
        with _scope.reading():
            return self._inputs_impl(model, at=at, names=names, first_order=first_order)

    def _inputs_impl(self, model, *, at, names=None, first_order=False) -> list:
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
        C, a = self._bridge_full(pts, not first_order)        # order 1: Γ only, the drift is not computed
        if d > 1 and np.any(C - np.diag(np.diag(C))):
            # an image or a density of dimension ≥ 2: Γ[I] is a full matrix, one correlated group
            lam = np.linalg.eigvalsh(0.5 * (C + C.T))
            if not (np.all(np.isfinite(C)) and float(np.min(lam)) >= -1e-12 * float(np.max(np.abs(C)))):
                raise StructureError(f"Γ[I] at the point is not a covariance (smallest eigenvalue {float(np.min(lam)):.3g})")
            return list(model.correlated(pts, cov=0.5 * (C + C.T), bias=None if first_order else list(a), names=nms))
        c = [float(C[n, n]) for n in range(d)]
        for v in c:
            if not v >= 0.0:
                raise StructureError(f"Γ[I] = {v!r} at the point: not a variance")
        out = []
        for x, cn, an, nm in zip(pts, c, a if a is not None else [None] * d, nms):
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
        with _scope.quiet():
            return self._bias_operator_impl()

    def _bias_operator_impl(self) -> BiasOperator:
        self._require_domain("bias_operator")
        return _StructureOperator(self)

    # --- images, germs ----------------------------------------------------------------------------------------------
    def image(self, func, *, inverse=None, branches=None, support=None, shift=None):
        """The image of the structure by a map (Bouleau 2003, § IV.1, p. 51–56): Γ_X[u](y) = E[Γ[u∘X] | X = y].

        - ``image(func, inverse=φ⁻¹)``: a diffeomorphism onto its image, which must be a box: a map acting coordinate
          by coordinate (support computed from the images of the ends, "by construction"), or a map of ℝ^d onto ℝ^d
          (``support=((-inf, inf), …)`` declared); otherwise :class:`~errorcalculus.StructureError` ("the image support
          is not a box"). The domain is transported.
        - ``image(func, branches=(x₁(y), …), support=…)``: finitely many inverse branches, the support declared;
          ``assumptions["branches_exhaustive"]`` is "declared" (checked at the nodes of the source only).
        - ``image(matrix, shift=b)``: y = M x + b of a Gaussian structure (Ornstein–Uhlenbeck or a product of them),
          M of shape (1, d) in this version: an :class:`OrnsteinUhlenbeck` structure in closed form.

        φ(x_b(y)) = y, the presence of each check node among the preimages of its image, distinct preimages and a
        Jacobian that does not vanish are checked at the check nodes of the source (:class:`~errorcalculus.TransportError`
        otherwise); the functions are written with the functions of errorcalculus. Returns an :class:`ImageStructure`
        (or an :class:`OrnsteinUhlenbeck` structure for an affine image)."""
        with _scope.quiet():
            return self._image_impl(func, inverse=inverse, branches=branches, support=support, shift=shift)

    def _image_impl(self, func, *, inverse=None, branches=None, support=None, shift=None):
        if not callable(func):
            if inverse is not None or branches is not None or support is not None:
                raise InputError("an affine image takes a matrix and shift= only")
            return _affine_image(self, func, shift)
        if shift is not None:
            raise InputError("shift is for an affine image (a matrix)")
        return _image(self, func, inverse, branches, support)

    def germ(self, *, kind="tangent", extend=False):
        """The germ of the structure for layer 2, a :class:`errorcalculus.limits.Germ` that pickles.

        ``kind="tangent"``: x̃ = x + s a(x) + √s L(x) z, z ~ N(0, I), L Lᵀ = c(x), whose emergence gives Γ and ℒ at x (the
        interior expression, not the generator: the boundary is not seen). A Gaussian step leaves a support with a
        finite end: :class:`~errorcalculus.GermError` unless ``extend=True``, which declares that the functions are
        extended beyond it. ``kind="mehler"``: an Ornstein–Uhlenbeck structure with Γ[I] = σ² (weight included), the
        germ of :func:`errorcalculus.limits.mehler` in the time gauge, to the bit."""
        with _scope.quiet():
            return self._germ_impl(kind=kind, extend=extend)

    def _germ_impl(self, *, kind="tangent", extend=False):
        return _germ_of(self, kind, extend)

    def points_function(self, f):
        """f, which takes d positional arguments (the convention of the structures), as a function of one array X of
        shape (d, N) (d = 1: (N,)), the axis of the points last (the convention of layer 2); it pickles when f does."""
        with _scope.quiet():
            return self._points_function_impl(f)

    def _points_function_impl(self, f):
        if not callable(f):
            raise InputError("f must be a callable")
        return _PointsFunction(f, self.dim)

    def _check_nodes(self):
        """The nodes of the source at which an image is checked: the interior nodes of a rule with 16 nodes, (1, N)
        (internal)."""
        x, _ = self._law.rule(16)
        x = np.asarray(x, dtype=float)
        return x[(x > self._law.low) & (x < self._law.high)][None, :]

    def _inside(self, x):
        return self._law.low < x[0] < self._law.high

    # --- the law -------------------------------------------------------------------------------------------------
    @property
    def law(self):
        """The law of the structure, as a :class:`errorcalculus.limits.Law` of dimension 1 (normal and uniform: the
        laws of that name; otherwise a law with a density, which carries the rule and the draws of the structure)."""
        with _scope.quiet():
            return self._law_impl()

    def _law_impl(self):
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
        with _scope.quiet():
            return self._sample_impl(size, seed=seed)

    def _sample_impl(self, size, *, seed=None) -> np.ndarray:
        return self.law.sample(size, rng=seed)

    # --- constructors from a density or a drift ---------------------------------------------------------------
    @classmethod
    def from_density(cls, density, gamma, *, support, log=False, location=None, scale=None, normalize=True,
                     name=None, assume=()) -> ErrorStructure:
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
        no function of the domain). For 1 ≤ α < 1.5 (estimated), and p c without a positive limit at e, ∫ dx/(p c) = ∞
        near e if p c ~ K·dist^α holds: the end is then not regular in Feller's sense, and the label of
        ``regular_ends`` says "probably not regular"; the flux condition imposed there holds for every function of the
        domain of the generator, so the classing changes no result.
        ``closable`` is declared (Hamza's criterion needs p and c continuous, which a
        callable does not show); ``coordinates_in_domain`` is the status of :meth:`domain` for I.

        **Dimension d ≥ 2** (``support`` a sequence of d pairs, a bounded box in this version): ``density`` and
        ``gamma`` take d arguments, ``gamma`` returns a symmetric positive semidefinite matrix d × d, and the drift is
        aⱼ = ½ Σᵢ (∂ᵢcᵢⱼ + cᵢⱼ ∂ᵢ log p). The integrals use a tensor composite Gauss–Legendre rule (4 panels of 8 nodes
        per coordinate), checked with fewer nodes and, near the sides, with a graded rule along two normals of each side:
        a layer along a side refuses the density (:class:`~errorcalculus.StructureError`) or leaves an integral "not
        established". A variation narrower than a panel inside the box, or on a part of a side, is not seen (the
        normalization is then wrong although "checked"). Γ[I] is checked
        positive semidefinite in its own units (its correlation matrix) at the nodes. The closure is the minimal one by
        default (core ``"C1_compact"``: the
        functions of the domain vanish on the boundary, Bouleau 2003, Example III.25, p. 48);
        ``assume=("reflecting_closure",)`` declares the closure of the C¹ functions up to the boundary, whose generator
        asks a conormal flux p nᵀc∇f equal to 0 on the boundary (not ∂ₙf = 0), and ``"coordinates_in_domain"`` declares
        the coordinates in its domain (refused if their conormal flux is not 0 at the nodes of the sides).
        :meth:`check_generator` gives −ℰ = H − B with the conormal boundary term; :meth:`bias` needs
        ``assume_in_domain=True``; draws, ``law``, ``domain`` and ``check_drift`` are for dimension 1."""
        with _scope.quiet():
            return cls._from_density_impl(density, gamma, support=support, log=log, location=location, scale=scale,
                                          normalize=normalize, name=name, assume=assume)

    @classmethod
    def _from_density_impl(cls, density, gamma, *, support, log=False, location=None, scale=None, normalize=True,
                     name=None, assume=()) -> ErrorStructure:
        seq = _seq(support)
        if seq is not None and len(seq) >= 2 and all(_seq(s) is not None for s in seq):
            if not callable(gamma):
                raise InputError("gamma must be a callable")
            return _box_density(density, gamma, seq, log, location, scale, normalize, assume, name)
        if _seq(assume) is None or tuple(assume):
            raise InputError("assume is for a density in dimension ≥ 2 in this version")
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
        with _scope.quiet():
            return cls._from_drift_impl(gamma, drift, support=support, location=location, scale=scale, name=name)

    @classmethod
    def _from_drift_impl(cls, gamma, drift, *, support=(-math.inf, math.inf), location=None, scale=None,
                   name=None) -> ErrorStructure:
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
            _scope.warn("from_drift: " + ", ".join(weak) + " not established (" +
                        "; ".join(conds[nm].detail for nm in weak) + "): I may not be in the domain of the "
                        "generator; bias(I), inputs and bias_operator refuse", StructureWarning)
        return S


class OrnsteinUhlenbeck(ErrorStructure):
    """The Ornstein–Uhlenbeck structure on N(m, σ²) with Γ[I] = γ (Bouleau 2003, Example III.2, p. 34, for m = 0 and
    σ = γ = 1): drift −(γ/σ²)(x − m)/2, generator symmetric on ℝ. Built by :func:`ornstein_uhlenbeck`."""

    __slots__ = ()

    def semigroup(self, f, *, tau, at, nodes=None) -> float:
        """P_τ f(x), the semigroup of the structure: the Mehler formula of N(m, σ²) at the time τγ/σ² (times the
        weight of :meth:`ErrorStructure.scaled`), computed by :func:`errorcalculus.limits.ou_semigroup` (Gauss–Hermite,
        checked with half the nodes). ``f`` receives the points as an array. For the null form (γ = 0), P_τ = Id."""
        with _scope.quiet():
            return self._semigroup_impl(f, tau=tau, at=at, nodes=nodes)

    def _semigroup_impl(self, f, *, tau, at, nodes=None) -> float:
        from . import limits as _lim
        x = self._point(at)
        t = _lim._tau_of(tau)
        if self._null:
            if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2):
                raise InputError("nodes must be an integer of at least 2 (per coordinate)")
            try:
                r = _Calls(f)(np.array([x]))
                v = None if _has_complex(r) else np.asarray(r, dtype=float)
            except (TypeError, ValueError) as exc:
                raise InputError("f must return real numbers") from exc
            if v is None:
                _no_complex(r, "f")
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


_HAMZA = ("p and c continuous, p·c ≥ 0, which may vanish at points inside (Hamza's criterion: Bouleau 2003, "
          "Proposition III.21 and Example III.22, p. 46–47)")


def _identity(x):
    return x


class _StructureOperator(BiasOperator):
    """A BiasOperator whose apply and gamma are those of a structure (internal)."""

    def __init__(self, S):
        self._m = S.dim
        self._drift = self._diffusion = None
        self._coef = S._op_coef
        self._S = S

    @_scope.entry
    def apply(self, phi, *, at) -> float:
        with _scope.reading():
            return self._apply_impl(phi, at=at)

    def _apply_impl(self, phi, *, at) -> float:
        return _scope.call(self._S, "local_bias", phi, at=self._S._at_of(self._point(at)))

    @_scope.entry
    def gamma(self, phi, psi=None, *, at) -> float:
        with _scope.reading():
            return self._gamma_impl(phi, psi, at=at)

    def _gamma_impl(self, phi, psi=None, *, at) -> float:
        return _scope.call(self._S, "gamma", phi, psi, at=self._S._at_of(self._point(at)))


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


_LOOSE_TAIL = 1.2   # the tail exponent below which a heavy tail that is not at one finite end is reported (G63)


def _hill(vals):
    """(mean of log(term / base) on the k = ⌊√N⌋ largest |terms|, their indices), or None with fewer than 400 terms,
    a base that is 0 or a term that is not finite (internal). Hill's estimator of the tail exponent is the inverse of
    that mean."""
    N = vals.size
    if N < 400:
        return None
    k = math.isqrt(N)
    a = np.abs(vals)
    idx = np.argpartition(a, N - k - 1)
    base = float(a[idx[N - k - 1]])                # the (k+1)-th largest
    big = idx[N - k:]                              # the k largest
    if not base > 0.0 or not np.all(np.isfinite(a[big])):
        return None
    with np.errstate(over="ignore"):
        ratio = a[big] / base
    if np.all(np.isfinite(ratio)):
        return float(np.mean(np.log(ratio))), big
    return float(np.mean(np.log(a[big]) - math.log(base))), big   # a ratio beyond the largest float


def _heavy_end(vals, z, ends):
    """The finite end at which the terms of a sampled energy have a heavy tail (G58), or None (internal).

    With N ≥ 400 draws and k = ⌊√N⌋, Hill's estimator α̂ of the tail exponent of |terms| on the k largest; a heavy
    tail is α̂ < 1.5 AND the k draws of the largest terms all lie in the decile of draws nearest to one finite end e
    (the caller then asks whether the terms keep growing toward e: bounded terms are not reported). A term in
    dist^(−β) near an end where the density behaves as dist^a (a > −1) has the tail exponent (a + 1)/β: an infinite
    energy for (a + 1)/β ≤ 1, an infinite variance for (a + 1)/β ≤ 2 (the chord of Bertrand: a = 0, β = 1, α̂ ≈ 1;
    an estimate, not a proof of either). The terms of a polynomial under a law with an infinite end also have a small
    α̂ at this depth, but they come from that infinite end: they are not reported here. A tail that is not at one
    finite end is reported by the caller below α̂ = 1.2 only (:func:`_sampled_energy`)."""
    h = _hill(vals)
    if h is None or not h[0] > 1.0 / 1.5:          # α̂ = 1/mean_log ≥ 1.5 (α̂ = ∞ when the terms are equal)
        return None
    N, big = vals.size, h[1]
    for e in ends:
        if not math.isfinite(e):
            continue
        dist = np.abs(z - e)
        cut = float(np.partition(dist, N // 10)[N // 10])
        if np.all(dist[big] <= cut):
            return e
    return None


def _toward(e, z, probe):
    """How the terms behave toward the finite end e beyond the nearest draw (internal, G58): "settle", "grow" or
    "unknown". ``probe(pts)`` gives the terms at interior points by first derivatives only (None when they cannot be
    computed). The points lie between the nearest draw and e, at distances divided by 2¹⁶ at each step, as long as
    they differ from e. Terms that have reached their limit before the first point settle: no probe exceeds twice the
    first. A term in dist^(−β) grows by 2^(16β) at each step; bounded terms still growing beyond the nearest draw
    (−1/(x + 10⁻¹²) near 0) grow too, and are reported: the sample has not reached them, and the estimate may be far
    from the energy. A heuristic, not a proof: a divergence below the resolution of the floats, or hidden under a much
    larger bounded term at every point, is not seen. Fewer than two points, a term not computed or not finite:
    "unknown" (the tail is reported)."""
    dist = np.abs(z - e)
    pos = dist[dist > 0.0]
    if pos.size == 0:
        return "unknown"
    side = 1.0 if float(np.median(z)) > e else -1.0
    h, pts = float(pos.min()), []
    while len(pts) < 64:
        h /= 65536.0
        p = e + side * h
        if p == e or h == 0.0:
            break
        pts.append(p)
    if len(pts) < 2:
        return "unknown"
    t = probe(pts)
    if t is None:
        return "unknown"
    t = np.abs(np.asarray(t, dtype=float))
    if not np.all(np.isfinite(t)):
        return "unknown"
    return "settle" if bool(np.all(t <= 2.0 * t[0])) else "grow"


def _sampled_energy(derivs, coefs, Z, N, cf, cg, ends=None, probe=None):
    """½ Σ cₙ ∂ₙf ∂ₙg averaged over the draws Z (d, N) (internal): derivs(X) gives [∂f per coordinate] (+ ∂g).
    ``ends`` (dimension 1): the ends of the law, for the warning of a heavy tail at a finite end (G58); ``probe``: the
    terms at interior points between the nearest draw and that end (see :func:`_toward`): terms that settle there are
    taken as bounded, and nothing is said."""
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
    message = "an estimate from draws, with its standard error: not a check"
    e = None if ends is None or d != 1 else _heavy_end(vals, Z[0], ends)
    how = "unknown" if e is None or probe is None else _toward(e, Z[0], probe)
    if how == "settle":
        e = None                                   # terms that settle toward the end: taken as bounded
    elif e is None:
        # No finite end carries the largest terms (an infinite end, two ends, an interior point, dimension ≥ 2): the
        # tail is reported when its estimated exponent is below 1.2. Between 1.2 and 1.5 nothing is said: the terms of
        # a polynomial of degree 4 under the normal law fall there at 10⁴ draws, with a finite variance.
        h = _hill(vals)
        if h is not None and h[0] > 1.0 / _LOOSE_TAIL:
            message += ("; heavy tail of the terms, not at one finite end of the law sampled: the standard error "
                        "assumes a finite variance, and the energy itself may be infinite")
            _scope.warn("energy by sampling: the terms seem to have a heavy tail that is not at one finite end of the "
                        f"law sampled (estimated tail exponent below {_LOOSE_TAIL}; an infinite end, several ends, an "
                        "interior point, or several coordinates); the standard error, which assumes a finite "
                        "variance, is probably not reliable, and the energy may be infinite or far from the estimate "
                        "(the quadrature gives its status)", StructureWarning)
    if e is not None:
        seen = ("the terms keep growing between the nearest draw and the end" if how == "grow" else
                "the terms between the nearest draw and the end could not be computed")
        message += (f"; heavy tail at the end {e!r} of the law sampled: the standard error assumes a finite variance, "
                    "and the energy itself may be infinite")
        _scope.warn(f"energy by sampling: the terms seem to have a heavy tail at the end {e!r} of the law sampled "
                    f"(estimated tail exponent below 1.5, largest terms all near that end, and {seen}); the standard "
                    "error, which assumes a finite variance, is probably not reliable, and the energy may be "
                    "infinite or far from the estimate (the quadrature gives its status)", StructureWarning)
    return Integral(float(m), float(se), f"sampling, {N} draws", cf.n + (cg.n if cg else 0), "sampled", message)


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

    def _cn_at(self, n, x) -> float:
        """wₙ cₙ at one point read by a public method, refused when negative (internal)."""
        with np.errstate(all="ignore"):
            c = float(self._cn(n, x))
        if c < 0.0:
            raise StructureError(f"Γ[I] of factor {n} must be non-negative: {c!r} at {x!r}")
        return c

    def _an(self, n, x):
        return self._ew[n] * self._factors[n]._coef.a(x)

    def _check_nodes(self):
        """The tensor grid of at most 6 check nodes per factor, (d, N), and at most 6⁶ nodes in all: fewer per factor
        beyond 6 factors (at least 2), and beyond 16 factors 6⁶ nodes of that grid drawn with a fixed seed (internal)."""
        axes = []
        d = len(self._factors)
        cap = _BOX_NODES ** 6
        per = _BOX_NODES if d <= 6 else max(2, int(_BOX_NODES ** (6.0 / d)))
        for f in self._factors:
            x = f._check_nodes()[0]
            if x.size > per:
                x = x[np.unique(np.round(np.linspace(0, x.size - 1, per)).astype(int))]
            axes.append(x)
        if math.prod(a.size for a in axes) > cap:
            rng = np.random.default_rng(0)
            return np.stack([a[rng.integers(0, a.size, size=cap)] for a in axes])
        G = np.meshgrid(*axes, indexing="ij")
        return np.stack([g.ravel() for g in G])

    def _inside(self, x):
        return all(f._inside((v,)) for f, v in zip(self._factors, x))

    def _single(self):
        """A product of one factor as the factor with its effective weight (internal)."""
        f, w = self._factors[0], self._ew[0]
        if w == f._w:
            return f
        new = _rebuild(type(f), {k: getattr(f, k) for k in ErrorStructure.__slots__})
        object.__setattr__(new, "_w", w)
        object.__setattr__(new, "_weights", (w,))
        return new

    @_scope.entry
    @_by_name(_at_advice("density"), 0, "at")
    def density(self, *, at) -> float:
        """The product of the densities of the factors."""
        with _scope.reading():
            return self._density_impl(at=at)

    def _density_impl(self, *, at) -> float:
        pts = self._pts(at)
        out = 1.0
        for f, x in zip(self._factors, pts):
            out *= _scope.call(f, "density", at=x)
        return out

    @_scope.entry
    @_by_name(_at_advice("log_density"), 0, "at")
    def log_density(self, *, at) -> float:
        """The sum of the log-densities of the factors."""
        with _scope.reading():
            return self._log_density_impl(at=at)

    def _log_density_impl(self, *, at) -> float:
        pts = self._pts(at)
        return float(_fsum([_scope.call(f, "log_density", at=x) for f, x in zip(self._factors, pts)]))

    @_scope.entry
    def diffusion(self, *, at) -> np.ndarray:
        """diag(wₙ cₙ(xₙ)), shape (d, d)."""
        with _scope.reading():
            return self._diffusion_impl(at=at)

    def _diffusion_impl(self, *, at) -> np.ndarray:
        pts = self._pts(at)
        with np.errstate(all="ignore"):
            return np.diag([_finite(self._cn_at(n, x), "Γ[I]", x) for n, x in enumerate(pts)])

    @_scope.entry
    def drift(self, *, at) -> np.ndarray:
        """(wₙ aₙ(xₙ)), shape (d,)."""
        with _scope.reading():
            return self._drift_impl(at=at)

    def _drift_impl(self, *, at) -> np.ndarray:
        pts = self._pts(at)
        with np.errstate(all="ignore"):
            return np.array([_finite(float(self._an(n, x)), "the drift", x) for n, x in enumerate(pts)])

    def _no_tie(self, f, pts, order=1):
        _no_tie(f, [float(x) for x in pts], self.dim, order)

    def _jets_at(self, f, pts, name="f"):
        cf = _Calls(f, name)
        return [_jet(cf, x) if self.dim == 1 else _jet(_Calls(_Section(cf, pts, n), name), x)
                for n, x in enumerate(pts)]

    @_scope.entry
    def gamma(self, f, g=None, *, at) -> float:
        """Γ[f, g](x) = Σ wₙ cₙ(xₙ) ∂ₙf ∂ₙg (Γ[f] with g omitted)."""
        with _scope.reading():
            return self._gamma_impl(f, g, at=at)

    def _gamma_impl(self, f, g=None, *, at) -> float:
        pts = self._pts(at)
        self._no_tie(f, pts)
        self._no_tie(g, pts)
        jf = self._jets_at(f, pts)
        jg = jf if g is None else self._jets_at(g, pts, "g")
        with np.errstate(all="ignore"):
            tot = _prod3(self._cn_at(0, pts[0]), jf[0][1], jg[0][1])
            for n in range(1, self.dim):
                tot += _prod3(self._cn_at(n, pts[n]), jf[n][1], jg[n][1])
        return _finite(tot, "Γ", tuple(pts))

    @_scope.entry
    def local_bias(self, f, *, at) -> float:
        """ℒf(x) = Σ wₙ (aₙ ∂ₙf + ½ cₙ ∂ₙₙf): the interior differential expression."""
        with _scope.reading():
            return self._local_bias_impl(f, at=at)

    def _local_bias_impl(self, f, *, at) -> float:
        pts = self._pts(at)
        self._no_tie(f, pts, order=2)
        jf = self._jets_at(f, pts)
        with np.errstate(all="ignore"):
            tot = float(self._an(0, pts[0]) * jf[0][1] + self._cn_at(0, pts[0]) * jf[0][2])
            for n in range(1, self.dim):
                tot += float(self._an(n, pts[n]) * jf[n][1] + self._cn_at(n, pts[n]) * jf[n][2])
        return _finite(tot, "the bias expression", tuple(pts))

    @_scope.entry
    def bias(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        """Af(x) for f in the domain of the generator. The membership is not checked at the nodes in dimension ≥ 2:
        each section t ↦ f(…, t, …) through the point goes through the :meth:`ErrorStructure.domain` of its factor; a
        refuted section raises :class:`~errorcalculus.BoundaryError` even with ``assume_in_domain=True`` (f continuous: a section
        refuted at a point is refuted on a neighbourhood), and otherwise the membership is "not established": it
        raises unless ``assume_in_domain=True``, which declares it. Then Af(x) = :meth:`local_bias`."""
        with _scope.reading():
            return self._bias_impl(f, at=at, kinks=kinks, assume_in_domain=assume_in_domain)

    def _bias_impl(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        pts = self._pts(at, interior=True)
        if self.dim == 1:
            return _scope.call(self._single(), "bias", f, at=pts[0], kinks=kinks, assume_in_domain=assume_in_domain)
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
        return _scope.call(self, "local_bias", f, at=pts)

    # --- energy ---------------------------------------------------------------------------------------------------
    def energy(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        """ℰ(f, g) = ½ E[Σ wₙ cₙ ∂ₙf ∂ₙg] by the tensor product of the rules of the factors (at most 20 000 nodes:
        fewer nodes per factor otherwise), checked with half the nodes per factor; ``method``, ``budget`` and ``seed``
        as for dimension 1 (``budget``: calls of f and g by the tensor rule and its check together, one of each per node
        and coordinate). When the smallest tensor rule exceeds 20 000 nodes, the quadrature is refused
        (:class:`~errorcalculus.InputError`): use ``method="sampling"``. A product of one factor is its factor, with its
        effective weight (every argument, ``kinks`` included). With a factor whose law has a density, the share of the
        integral at the outermost nodes of its rule is checked as in dimension 1."""
        with _scope.quiet():
            return self._energy_impl(f, g, kinks=kinks, nodes=nodes, method=method, budget=budget, seed=seed)

    def _energy_impl(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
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
        calls = d * (1 if g is None else 2)               # calls of f (and of g) per node of the tensor rule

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
                raise InputError(f"budget {budget} is too small: the tensor rule and its check need {need} calls of f"
                                 + ("" if g is None else " and g") + f" ({calls} per node)")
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
        with _scope.quiet():
            return self._domain_impl(f, kinks=kinks, nodes=nodes)

    def _domain_impl(self, f, *, kinks=(), nodes=None):
        if self.dim == 1:
            return self._single().domain(f, kinks=kinks, nodes=nodes)
        self._one_dim("domain")

    def check_generator(self, f, g, *, kinks=(), nodes=None):
        with _scope.quiet():
            return self._check_generator_impl(f, g, kinks=kinks, nodes=nodes)

    def _check_generator_impl(self, f, g, *, kinks=(), nodes=None):
        if self.dim == 1:
            return self._single().check_generator(f, g, kinks=kinks, nodes=nodes)
        self._one_dim("check_generator")

    def check_drift(self, drift, *, nodes=None):
        with _scope.quiet():
            return self._check_drift_impl(drift, nodes=nodes)

    def _check_drift_impl(self, drift, *, nodes=None):
        if self.dim == 1:
            return self._single().check_drift(drift, nodes=nodes)
        self._one_dim("check_drift")

    @_scope.entry
    def flux(self, f, *, at):
        with _scope.reading():
            return self._flux_impl(f, at=at)

    def _flux_impl(self, f, *, at):
        if self.dim == 1:
            return _scope.call(self._single(), "flux", f, at=self._pts(at)[0])
        self._one_dim("flux")

    # --- constructions, law, bridge -----------------------------------------------------------------------------------
    def scaled(self, weight) -> ProductStructure:
        """Every weight of the product multiplied by w > 0."""
        with _scope.quiet():
            return self._scaled_impl(weight)

    def _scaled_impl(self, weight) -> ProductStructure:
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
        with _scope.quiet():
            return self._law_impl()

    def _law_impl(self):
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
        with _scope.quiet():
            return self._sample_impl(size, seed=seed)

    def _sample_impl(self, size, *, seed=None) -> np.ndarray:
        if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 1:
            raise InputError("size must be a positive integer")
        rng = np.random.default_rng(seed)
        return np.stack([np.asarray(f._law.sample(rng, int(size)), dtype=float) for f in self._factors])

    def _bridge_points(self, at):
        return self._pts(at, interior=True)

    def _bridge_coefs(self, pts, drift=True):
        D = _scope.call(self, "diffusion", at=pts)
        b = _scope.call(self, "drift", at=pts) if drift else [None] * self.dim
        return [float(D[n, n]) for n in range(self.dim)], [None if v is None else float(v) for v in b]

    def _at_of(self, w):
        return tuple(float(t) for t in w)

    def _op_coef(self, w):
        at = self._at_of(w)
        return _scope.call(self, "drift", at=at), _scope.call(self, "diffusion", at=at)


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
    with _scope.quiet():
        return _product_impl(*structures, weights=weights, names=names)


def _product_impl(*structures, weights=None, names=None) -> ProductStructure:
    if not structures:
        raise InputError("product needs at least one structure")
    for S in structures:
        if not isinstance(S, ErrorStructure):
            raise InputError("product takes error structures")
        if isinstance(S, (ImageStructure, _BoxDensityStructure)):
            raise InputError("product takes structures of dimension 1 given by a law, and products, in this version "
                             "(not an image, nor a density of dimension ≥ 2)")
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
    otherwise treated as regular; for 1 ≤ α < 1.5, unless p c has a positive limit at e, the label says "probably not
    regular": ∫ dx/(p c) = ∞ near e if the estimate holds, and the flux condition imposed holds for every function of
    the domain of the generator). The limit of p c is its value at e when p and c are finite
    there, 0 when α ≥ 0.1 and p c decreases towards e, unknown (None) otherwise."""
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
        except Warning:
            raise
        except Exception:   # noqa: BLE001 — the user's functions may refuse the end itself
            lpe, ce = math.nan, math.nan
        if math.isfinite(lpe) and math.isfinite(ce) and ce >= 0.0:
            pc = 0.0 if ce == 0.0 else math.exp(lpe + math.log(ce))
            pc = pc if math.isfinite(pc) else None
        if pc is None and alpha >= 0.1 and (l2 < l1 or l2 == -math.inf):
            pc = 0.0
        regular.append(reg)
        pcs.append(pc)
        if not reg:
            label = "not regular"
        elif alpha >= 1.0 - 1e-6 and not (pc is not None and pc > 0.0):
            # by the probes ∫ dx/(p c) = ∞ near e (unless p c has a positive limit there): the class is unchanged, the
            # label says so, as an estimate (G58)
            label = ("probably not regular (by the probes p·c ~ K·dist^α with α ≥ 1, so ∫ dx/(p c) = ∞ near this "
                     "end), treated here as regular: the flux condition p·c·f′ → 0 is imposed, which every function of "
                     "the domain of the generator satisfies at such an end")
        else:
            label = "treated as regular"
        details.append(f"{e!r}: α ≈ {alpha:.3g}, " + label + ("" if pc is None else f", p·c → {pc:.6g}"))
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
        _scope.warn(f"{name}: gamma vanishes at every node of the rule: the integrals do not see the error it "
                    "carries (it is not taken as the null form)", StructureWarning)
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
        _scope.warn(f"{what}: Γ ≡ 0 on a diffuse law is admitted (the null form), but no error is carried",
                    StructureWarning)


def ornstein_uhlenbeck(*, mean=0.0, std=1.0, gamma=None) -> OrnsteinUhlenbeck:
    """The Ornstein–Uhlenbeck structure: the law N(mean, std²), Γ[I] = ``gamma`` (σ² by default, a separate parameter
    of the law: the log-normal structure needs Γ[I] = 1 on N(0, t)), drift a(x) = −(γ/σ²)(x − m)/2, generator
    Af = a f′ + (γ/2) f″ on ℝ (Bouleau 2003, Example III.2, p. 34: Af = ½f″ − ½x f′, 𝒟A = {f ∈ L²: f″ − x f′ ∈ L²}).
    I is in the domain of the generator. ``std = 0`` (a Dirac law) is refused."""
    with _scope.quiet():
        return _ornstein_uhlenbeck_impl(mean=mean, std=std, gamma=gamma)


def _ornstein_uhlenbeck_impl(*, mean=0.0, std=1.0, gamma=None) -> OrnsteinUhlenbeck:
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
        # the null form first (σ·σ may underflow to 0 = γ); then γ given as the float σ·σ is the variance, k = 1 exactly
        # (the two divisions would round it, by 1e-5 on the subnormal grid)
        k = 0.0 if gam == 0.0 else 1.0 if gam == s * s else (gam / s) / s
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
      f ∈ 𝒟A needs f′(low) = f′(high) = 0 (Remark III.5, p. 36, prints the inclusion of the C² functions with
      f′(0) = f′(1) = 0; the necessity is the boundary part of :meth:`ErrorStructure.check_generator`) — I is NOT in the domain: its bias is the measure
      (γ/2(h − l))(δ_low − δ_high);
    - ``"no_boundary"``: Γ[u] = (x − l)²(h − x)²u′²/(h − l)², the structure without border terms (Bouleau 2003,
      § VI.1.1, Lemma VI.2, p. 93–95, on [0, 1]): A[I] = (x − l)(h − x)(l + h − 2x)/(h − l)², and I is in the domain.
    """
    with _scope.quiet():
        return _uniform_impl(low, high, gamma=gamma)


def _uniform_impl(low, high, *, gamma=None) -> ErrorStructure:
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
    with _scope.quiet():
        return _jacobi_impl(a, b)


def _jacobi_impl(a, b) -> ErrorStructure:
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
    with _scope.quiet():
        return _multiplicative_impl(law, alpha=alpha, shape=shape, scale=scale)


def _multiplicative_impl(law, *, alpha, shape=None, scale=1.0) -> ErrorStructure:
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
    with _scope.quiet():
        return _lognormal_impl(s0=s0, sigma=sigma, r=r, t=t)


def _lognormal_impl(*, s0, sigma, r, t) -> ErrorStructure:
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


# ======================================================================================================================
# Maps of d coordinates (internal): values, Jacobians, compositions
# ======================================================================================================================
_MAP_TOL = 1e-9             # error of an inverse, relative to the local scale of the source (seen through J)
_P_SMALL = 2.0 ** -20       # a density on a side below this part of its maximum may vanish there: read along the normal
_MAP_CAP = 1e-2             # a rounding beyond this fraction of the spread of the source explains nothing
_SAFE = 4.0                 # safety factor of the traced rounding bounds (first order)
_BOX_NODES = 6              # nodes per coordinate of the check grid of a structure of dimension ≥ 2


def _as_tuple(v, d, what):
    """The value of a map of d coordinates as a tuple of d entries (numbers or quantities) (internal)."""
    if d == 1 and not isinstance(v, (list, tuple, np.ndarray)):
        return (v,)
    seq = _seq(v)
    if seq is None or len(seq) != d:
        raise InputError(f"{what} must return {d} value{'s' if d > 1 else ''} (one per coordinate)")
    return tuple(seq)


class _Composed:
    """f∘φ as a function of d positional arguments (internal; picklable when f and φ are)."""

    __slots__ = ("f", "phi", "d")

    def __init__(self, f, phi, d):
        self.f, self.phi, self.d = f, phi, d

    def __call__(self, *x):
        return self.f(*_as_tuple(self.phi(*x), self.d, "the map"))


class _Coord:
    """x ↦ φᵢ(x) (internal)."""

    __slots__ = ("phi", "i", "d")

    def __init__(self, phi, i, d):
        self.phi, self.i, self.d = phi, i, d

    def __call__(self, *x):
        return _as_tuple(self.phi(*x), self.d, "the map")[self.i]


def _float_map(phi, x, d, what):
    """φ(x) on plain numbers, as a tuple of d floats; a failure of φ is a TransportError (internal)."""
    try:
        with np.errstate(all="ignore"):
            v = _as_tuple(phi(*[float(t) for t in x]), d, what)
        out = None if _has_complex(v) else tuple(float(t) for t in v)
    except _UNDEFINED as exc:
        raise TransportError(f"{what} is not defined at {tuple(x)!r}: {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} must return real numbers on real numbers") from exc
    if out is None:
        _no_complex(v, what)
    if not all(math.isfinite(t) for t in out):
        raise TransportError(f"{what} is not finite at {tuple(x)!r}")
    return out


def _jacobian(phi, x, d, what="the map"):
    """The Jacobian matrix of φ at x by a first-order model of the engine (internal)."""
    m = _jet_model(1)
    xs = m._from_factor(np.array(x, dtype=float), np.eye(d), None)
    ids = m._grp_sources[0]
    try:
        Y = _as_tuple(phi(*xs), d, what)
    except _UNDEFINED as exc:
        raise TransportError(f"{what} is not differentiable at {tuple(x)!r}: {exc}") from exc
    if m._tie_met:                                  # the sides of each output, as a function of d numbers
        for i in range(d):
            _tie_sides(m, lambda *t, i=i: _as_tuple(phi(*t), d, what)[i], x, what)
    J = np.zeros((d, d))
    for i, q in enumerate(Y):
        if isinstance(q, Quantity):
            if q._m is not m:
                raise InputError(f"{what} returned a quantity of another model")
            J[i] = [q._s.get(k, 0.0) for k in ids]
        elif not _is_number(q):
            raise InputError(f"{what} must return numbers or quantities")
    if not np.all(np.isfinite(J)):
        raise TransportError(f"the Jacobian of {what} is not finite at {tuple(x)!r}")
    return J


def _null_of(S):
    """Γ ≡ 0 (a structure built with the null form) (internal)."""
    return bool(getattr(S, "_null", False))


def _logdet(J):
    """(sign, log abs det J) of the floats of J, exactly (integers, Bareiss elimination), rounded once: no unit of a row
    or of a column is rounded to 0 or ∞ (internal)."""
    d = J.shape[0]
    if d == 1:
        v = float(J[0, 0])
        return (math.copysign(1.0, v), math.log(abs(v))) if v != 0.0 else (0.0, -math.inf)
    A, shift = [], 0
    for i in range(d):
        r = [float(v).as_integer_ratio() for v in J[i]]
        den = max(q for _, q in r)                             # a power of 2
        shift += den.bit_length() - 1
        A.append([p * (den // q) for p, q in r])
    sign, prev = 1, 1
    for k in range(d - 1):
        piv = next((i for i in range(k, d) if A[i][k]), None)
        if piv is None:
            return 0.0, -math.inf
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        for i in range(k + 1, d):
            for j in range(k + 1, d):
                A[i][j] = (A[i][j] * A[k][k] - A[i][k] * A[k][j]) // prev
        prev = A[k][k]
    det = sign * A[-1][-1]
    if det == 0:
        return 0.0, -math.inf
    n = abs(det)
    e = max(n.bit_length() - 64, 0)
    m, x = math.frexp(float(n >> e))
    return (1.0 if det > 0 else -1.0), math.log(m) + (x + e - shift) * math.log(2.0)


def _spreads(S):
    """The spread of each coordinate of the source: the gap of the quantiles 35 % and 65 % of its check nodes
    (internal)."""
    q = np.quantile(S._check_nodes(), [0.35, 0.65], axis=1)
    return tuple(float(v) for v in q[1] - q[0])


def _local_scales(S, x, spr):
    """min(spread, distance to a finite end of the support), coordinate by coordinate (internal)."""
    out = []
    for v, s, (lo, hi) in zip(x, spr, S.support):
        out.append(min([s] + [abs(v - e) for e in (lo, hi) if math.isfinite(e)]))
    return np.array(out)


def _inverse(J):
    """J⁻¹ as fractions, exactly, for an invertible J (internal)."""
    d = J.shape[0]
    A = [[Fraction(float(v)) for v in J[i]] + [Fraction(int(i == j)) for j in range(d)] for i in range(d)]
    for k in range(d):
        p = next(i for i in range(k, d) if A[i][k])
        A[k], A[p] = A[p], A[k]
        A[k] = [v / A[k][k] for v in A[k]]
        for i in range(d):
            if i != k and A[i][k]:
                A[i] = [v - A[i][k] * w for v, w in zip(A[i], A[k])]
    return [row[d:] for row in A]


def _pull(Ji, r, absolute=False):
    """J⁻¹ r, or abs(J⁻¹) r, with floats r; ∞ where r is not finite or the result is beyond the floats (internal)."""
    if not np.all(np.isfinite(r)):
        return np.full(len(r), math.inf)
    q = [Fraction(float(v)) for v in r]
    return np.array([_to_float(sum((abs(a) if absolute else a) * v for a, v in zip(row, q))) for row in Ji])


def _roundtrip_rounding(spr, phi, b, y, xb, yb, J, Ji, d):
    """The rounding bound of φ(x_b(y)), coordinate by coordinate: traced through x_b and φ; where a function cannot be
    traced, a few units of the sizes of its argument, of its value at the point and of the spread of the source (its
    intermediate results are not seen: those larger than the spread are not covered) (internal)."""
    with np.errstate(all="ignore"):
        ax, ay = np.abs(np.array(xb)) + np.array(spr), np.abs(np.array(yb))
        xt = _rnd.trace(b, _rnd.inputs(y), d)
        if xt is None:
            xt = _rnd.inputs(xb, 8.0 * _U * (ax + _pull(Ji, np.abs(np.array(y)), True)))
        out = _rnd.trace(phi, xt, d)
        if out is not None:
            return np.array([t.e for t in out])
        return np.abs(J) @ np.array([t.e for t in xt]) + 64.0 * _U * (ay + np.abs(J) @ ax)


def _within(gap, tol, cap, E):
    """abs(gap) ≤ tol + the rounding margin, coordinate by coordinate; a margin beyond ``cap`` or not finite explains
    nothing (internal)."""
    with np.errstate(all="ignore"):
        R = _SAFE * E
        R = np.where(np.isfinite(R) & (R <= cap), R, 0.0)
        m = tol + R
        return bool(np.all(np.isfinite(m)) and np.all(np.abs(gap) <= m))


def _inverts(S, spr, phi, b, y, xb, yb, J, d, trace):
    """φ(x_b) agrees with y: the residual, brought back to the source by J⁻¹ at x_b, is at most 1e-9 of the local scale of
    each coordinate of the source, plus the rounding of the evaluation. Neither the size of y nor that of the image enters.
    Returns (verdict, rounding bound of φ(x_b)); the evaluation is traced only if ``trace`` (several branches) or if the
    first term does not suffice (internal)."""
    if not trace and tuple(yb) == tuple(y):
        return True, None
    tol, cap = _MAP_TOL * _local_scales(S, xb, spr), _MAP_CAP * np.array(spr)
    Ji = _inverse(J)
    with np.errstate(all="ignore"):
        gap = _pull(Ji, np.array(yb) - np.array(y))
    if not trace and _within(gap, tol, cap, np.zeros(d)):
        return True, None
    E = _roundtrip_rounding(spr, phi, b, y, xb, yb, J, Ji, d)
    return _within(gap, tol, cap, _pull(Ji, E, True)), E


def _gives_back(S, spr, phi, b, x, xb, y, J, d):
    """The branch b gives back the node x of the source from y = φ(x) (internal)."""
    with np.errstate(all="ignore"):
        gap, tol, cap = np.array(xb) - np.array(x), _MAP_TOL * _local_scales(S, x, spr), _MAP_CAP * np.array(spr)
    if _within(gap, tol, cap, np.zeros(d)):
        return True
    yt = _rnd.trace(phi, _rnd.inputs(x), d)
    xt = None if yt is None else _rnd.trace(b, yt, d)
    if xt is not None:
        return _within(gap, tol, cap, np.array([t.e for t in xt]))
    E = 64.0 * _U * (np.abs(np.array(x)) + np.array(spr) + _pull(_inverse(J), np.abs(np.array(y)), True))
    return _within(gap, tol, cap, E)


def _distinct(p, q):
    """Two preimages p, q = (x, φ(x), J, rounding bound of φ(x)) are distinct solutions: for one coordinate, the
    displacement J δ is beyond the rounding and φ does not show it. Otherwise they are two writings of one branch, or
    branches that meet (internal)."""
    with np.errstate(all="ignore"):
        move = np.abs(p[2] @ (np.array(q[0]) - np.array(p[0])))
        seen = np.abs(np.array(q[1]) - np.array(p[1]))
        return bool(np.any((move > _SAFE * (p[3] + q[3])) & (seen <= 0.5 * move)))


def _box_arg(support, d):
    """The box ((l, h), …) of dimension d given by the user (d = 1: also (l, h)) (internal)."""
    seq = _seq(support)
    if seq is None:
        raise InputError("support must be a pair (l, h) or a sequence of pairs, one per coordinate")
    if d == 1 and len(seq) == 2 and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in seq):
        seq = [seq]
    if len(seq) != d:
        raise InputError(f"support must give one interval per coordinate ({d})")
    out = []
    for pair in seq:
        p = _seq(pair)
        if p is None or len(p) != 2:
            raise InputError("each side of the support must be a pair (l, h)")
        lo, hi = (float(v) if isinstance(v, numbers.Real) and not isinstance(v, bool) else None for v in p)
        if lo is None or hi is None or math.isnan(lo) or math.isnan(hi) or not lo < hi:
            raise InputError("each side of the support must be a pair of numbers l < h (infinite bounds admitted)")
        out.append((lo, hi))
    return tuple(out)


def _map_array(phi, Z, d):
    """φ applied to the points Z (d, N): a vectorised call, or point by point (internal)."""
    N = Z.shape[1]
    V, complex_ = None, False
    try:
        with np.errstate(all="ignore"):
            V = _as_tuple(phi(*Z.copy("K")), d, "the map")            # a copy: phi may write in its arguments
        complex_ = _has_complex(V)
        if not complex_:
            out = np.stack([np.broadcast_to(np.asarray(v, dtype=float), (N,)) for v in V])
            if out.shape == (d, N):
                return np.array(out)
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — a map written for numbers (min, max, branches in Python): point by point
        pass
    if complex_:                                      # outside the block, which would swallow the refusal
        _no_complex(V, "the map")
    return np.array([_float_map(phi, Z[:, i], d, "the map") for i in range(N)]).T.reshape(d, N)


class _ImageLaw:
    """The law of a bijective image of dimension 1 (internal): the rule and the draws of the source, mapped."""

    moment_exact = None
    closed = (False, False)
    pieces = False

    def __init__(self, S):
        self.S = S
        self.low, self.high = S._box[0]

    def rule(self, n):
        X, W = self.S._src.law._package_nodes(n)
        return _map_array(self.S._phi, X, 1)[0], W

    def coarse(self, n):
        """The check of a coarse rule of :meth:`~errorcalculus.limits.Law.nodes` for the rule this one maps: that of
        the source as its ``nodes`` resolves (None when it is redefined, or has no density) (internal)."""
        return self.S._src.law._coarse(n, resolved=True)

    def sample(self, rng, size):
        return _map_array(self.S._phi, self.S._src.law.sample(size, rng=rng), 1)[0]

    def log_density(self, y):
        Y = np.asarray(y, dtype=float).reshape(-1)
        out = np.full(Y.shape, -np.inf)
        for i, v in enumerate(Y):
            if self.low < v < self.high:
                out[i] = _scope.call(self.S, "log_density", at=float(v))
        return out.reshape(np.shape(y))

    def moments(self):
        return _moments(self)


# ======================================================================================================================
# Images
# ======================================================================================================================
def _rebuild_image(src, phi, brs, kind, box, asm, diag, sign, spr):
    return ImageStructure._of(src, phi, brs, kind, box, asm, diag, sign, spr)


class ImageStructure(ErrorStructure):
    """The image of an error structure by a map (Bouleau 2003, § IV.1, p. 51–56): Γ_X[u](y) = E[Γ[u∘X] | X = y].
    Built by :meth:`ErrorStructure.image`.

    For a bijection (``inverse=``), the image is the structure transported: its domain is that of the source (f is in
    the domain of the image generator if and only if f∘φ is in that of the source), and every value goes through the
    source at x = φ⁻¹(y). For finitely many branches (``branches=``), with ``r_b = p(x_b) / abs(det J(x_b))`` and
    w_b = r_b/Σ r: the density is Σ r_b, Γ_X[f, g](y) = Σ w_b Γ[f∘φ, g∘φ](x_b) (the mean of Γ, never that of a
    gradient: under N(0, 1), the image by ``abs`` has Γ[I] = 1 although ``E[sgn(X) | abs(X)] = 0``), the coefficients are Σ w_b c_φ(x_b) and
    Σ w_b ℒφᵢ(x_b), and the bias is Σ w_b A(f∘φ)(x_b) when f∘φ is in the domain of the source (Bouleau–Hirsch 1991,
    chap. V, Proposition 1.1.7, p. 189: an inclusion, not a characterisation; otherwise the membership is "not
    established"). Points are inside the support (an image is not evaluated on its boundary)."""

    __slots__ = ("_src", "_phi", "_brs", "_kind", "_box", "_asm", "_diag", "_sign", "_spr")

    @classmethod
    def _of(cls, src, phi, brs, kind, box, asm, diag, sign, spr):
        self = object.__new__(cls)
        for k in ErrorStructure.__slots__:
            object.__setattr__(self, k, None)
        for k, v in (("_src", src), ("_phi", phi), ("_brs", tuple(brs)), ("_kind", kind), ("_box", tuple(box)),
                     ("_asm", dict(asm)), ("_diag", bool(diag)), ("_sign", sign), ("_spr", tuple(spr))):
            object.__setattr__(self, k, v)
        object.__setattr__(self, "_null", _null_of(src))
        return self

    def __reduce__(self):
        return (_rebuild_image, (self._src, self._phi, self._brs, self._kind, self._box, self._asm, self._diag,
                                 self._sign, self._spr))

    def __repr__(self) -> str:
        return f"ImageStructure({self.name}, {self._kind}, dim={self.dim})"

    # --- attributes -------------------------------------------------------------------------------------------------
    @property
    def dim(self) -> int:
        return self._src.dim

    @property
    def support(self) -> tuple:
        """The box of the image."""
        return self._box

    @property
    def core(self) -> str:
        return self._src.core

    @property
    def boundary(self) -> str:
        """``"none"`` when the image is the whole space; otherwise that of the source (``"reflecting"`` for a source
        on ℝ^d mapped onto a box with a finite side)."""
        if all(lo == -math.inf and hi == math.inf for lo, hi in self._box):
            return "none"
        return "reflecting" if self._src.boundary == "none" else self._src.boundary

    @property
    def weights(self):
        return self._src.weights

    @property
    def assumptions(self):
        """The hypotheses of the source, and ``image_support``, ``coordinates_in_domain`` (of the image) and, for
        branches, ``branches_exhaustive`` (declared: checked at the nodes of the source only)."""
        return MappingProxyType(self._asm)

    @property
    def name(self):
        return f"image of {self._src.name or 'structure'}"

    @property
    def source(self) -> ErrorStructure:
        """The structure whose image this is."""
        return self._src

    def _is_null(self):
        return _null_of(self._src)

    # --- points -----------------------------------------------------------------------------------------------------
    def _ypt(self, at):
        d = self.dim
        if d == 1:
            if isinstance(at, bool) or not isinstance(at, numbers.Real):
                raise InputError("at must be a real number (this structure has dimension 1)")
            seq = [at]
        else:
            seq = _seq(at)
            if seq is None or len(seq) != d:
                raise InputError(f"at must be a sequence of {d} numbers (one per coordinate)")
        y = []
        for t, (lo, hi) in zip(seq, self._box):
            v = _number(t, "at")
            if not lo < v < hi:
                raise InputError(f"at = {v!r} is not inside ]{lo!r}, {hi!r}[ (an image is evaluated inside its "
                                 "support)")
            y.append(v)
        return tuple(y)

    def _sx(self, x):
        return x[0] if self.dim == 1 else tuple(x)

    def _pre(self, y):
        """The preimages x_b of y, their weights w_b and log Σ r_b (internal)."""
        d = self.dim
        xs, lr, seen = [], [], []
        for b in self._brs:
            xb = _float_map(b, y, d, "a branch")
            if not self._src._inside(xb):
                raise TransportError(f"a branch gives a point outside the support of the source ({xb!r}) for "
                                     f"y = {y!r}")
            J = _jacobian(self._phi, xb, d)
            sgn, ld = _logdet(J)
            if not (sgn != 0.0 and math.isfinite(ld)):
                raise InputError(f"at = {y!r} is an interface of the image (the Jacobian of the map vanishes at "
                                 f"the preimage {xb!r}): the image has no value there")
            yb = _float_map(self._phi, xb, d, "func")
            ok, E = _inverts(self._src, self._spr, self._phi, b, y, xb, yb, J, d, len(self._brs) > 1)
            if not ok:
                raise TransportError(f"a branch does not invert the map at y = {y!r}: φ(x_b(y)) = {yb!r}")
            sol = (xb, yb, J, E)
            if not all(_distinct(o, sol) for o in seen):
                raise InputError(f"at = {y!r} is an interface of the image (two branches meet at {xb!r})")
            seen.append(sol)
            xs.append(xb)
            lr.append(float(_scope.call(self._src, "log_density", at=self._sx(xb))) - ld)
        top = max(lr)
        r = [math.exp(v - top) for v in lr]
        tot = math.fsum(r)
        return xs, [v / tot for v in r], top + math.log(tot)

    def _mean(self, vals, ws):
        if len(vals) == 1:
            return float(vals[0])
        return float(math.fsum(w * v for w, v in zip(ws, vals)))

    # --- coefficients -----------------------------------------------------------------------------------------------
    @_scope.entry
    @_by_name(_at_advice("density"), 0, "at")
    def density(self, *, at) -> float:
        """p_X(y) = Σ_b r_b, ``r_b = p(x_b) / abs(det J(x_b))``."""
        with _scope.reading():
            return self._density_impl(at=at)

    def _density_impl(self, *, at) -> float:
        return _finite(math.exp(self._pre(self._ypt(at))[2]), "p", at)

    @_scope.entry
    @_by_name(_at_advice("log_density"), 0, "at")
    def log_density(self, *, at) -> float:
        with _scope.reading():
            return self._log_density_impl(at=at)

    def _log_density_impl(self, *, at) -> float:
        return _finite(self._pre(self._ypt(at))[2], "log p", at)

    @_scope.entry
    def diffusion(self, *, at) -> np.ndarray:
        """c_X(y) = Σ_b w_b J c Jᵀ(x_b), shape (d, d)."""
        with _scope.reading():
            return self._diffusion_impl(at=at)

    def _diffusion_impl(self, *, at) -> np.ndarray:
        xs, ws, _ = self._pre(self._ypt(at))
        d = self.dim
        out = np.zeros((d, d))
        for x, w in zip(xs, ws):
            J = _jacobian(self._phi, x, d)
            C = np.atleast_2d(_scope.call(self._src, "diffusion", at=self._sx(x)))
            out = out + w * (J @ C @ J.T) if len(xs) > 1 else J @ C @ J.T
        if not np.all(np.isfinite(out)):
            raise NonFiniteError(f"Γ[I] of the image is not finite at {at!r}")
        return out

    @_scope.entry
    def drift(self, *, at) -> np.ndarray:
        """The coefficients a_X(y) = Σ_b w_b ℒφᵢ(x_b), shape (d,) (= (J a + ½ tr(c∇²φ))∘φ⁻¹ for a bijection). They are
        A_X[yᵢ] only if the coordinates are in the domain (``assumptions["coordinates_in_domain"]``)."""
        with _scope.reading():
            return self._drift_impl(at=at)

    def _drift_impl(self, *, at) -> np.ndarray:
        xs, ws, _ = self._pre(self._ypt(at))
        d = self.dim
        return np.array([self._mean([_scope.call(self._src, "local_bias", _Coord(self._phi, i, d), at=self._sx(x))
                                     for x in xs], ws)
                         for i in range(d)])

    @_scope.entry
    def flux(self, f, *, at) -> np.ndarray:
        """Dimension 1, bijection: p_X c_X f′ at y (the flux of f∘φ in the source, times the sign of φ′)."""
        with _scope.reading():
            return self._flux_impl(f, at=at)

    def _flux_impl(self, f, *, at) -> np.ndarray:
        if self.dim != 1 or self._kind != "bijection":
            raise InputError("flux is for the image of a structure of dimension 1 by a bijection in this version")
        xs, _, _ = self._pre(self._ypt(at))
        return self._sign * _scope.call(self._src, "flux", _Composed(f, self._phi, 1), at=xs[0][0])

    @_scope.entry
    def gamma(self, f, g=None, *, at) -> float:
        """Γ_X[f, g](y) = Σ_b w_b Γ[f∘φ, g∘φ](x_b)."""
        with _scope.reading():
            return self._gamma_impl(f, g, at=at)

    def _gamma_impl(self, f, g=None, *, at) -> float:
        xs, ws, _ = self._pre(self._ypt(at))
        d = self.dim
        fc = _Composed(f, self._phi, d)
        gc = None if g is None else _Composed(g, self._phi, d)
        return self._mean([_scope.call(self._src, "gamma", fc, gc, at=self._sx(x)) for x in xs], ws)

    @_scope.entry
    def local_bias(self, f, *, at) -> float:
        """Σ_b w_b ℒ(f∘φ)(x_b): the interior differential expression of the image (for branches, its coefficients
        at the interior points; at an interface the image may carry a singular part, which this does not show)."""
        with _scope.reading():
            return self._local_bias_impl(f, at=at)

    def _local_bias_impl(self, f, *, at) -> float:
        xs, ws, _ = self._pre(self._ypt(at))
        fc = _Composed(f, self._phi, self.dim)
        return self._mean([_scope.call(self._src, "local_bias", fc, at=self._sx(x)) for x in xs], ws)

    @_scope.entry
    def bias(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        """A_X f(y). Bijection: the bias of f∘φ in the source at φ⁻¹(y), with its checks and refusals (the domain is
        transported; ``kinks`` of dimension 1 are mapped by the inverse). Branches: Σ_b w_b A(f∘φ)(x_b) when f∘φ is in
        the domain of the source; otherwise the membership of f is not established (that inclusion is only
        sufficient), :class:`~errorcalculus.BoundaryError` unless ``assume_in_domain=True``, which declares it and
        gives the interior expression."""
        with _scope.reading():
            return self._bias_impl(f, at=at, kinks=kinks, assume_in_domain=assume_in_domain)

    def _bias_impl(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        y = self._ypt(at)
        if not isinstance(assume_in_domain, bool):
            raise InputError("assume_in_domain must be True or False")
        xs, ws, _ = self._pre(y)
        fc = _Composed(f, self._phi, self.dim)
        if self._kind == "bijection":
            return _scope.call(self._src, "bias", fc, at=self._sx(xs[0]), kinks=self._kinks_src(kinks),
                               assume_in_domain=assume_in_domain)
        if tuple(kinks):
            raise InputError("kinks are for an image by a bijection in this version")
        try:
            vals = [_scope.call(self._src, "bias", fc, at=self._sx(x)) for x in xs]
        except BoundaryError as exc:
            if not assume_in_domain:
                raise BoundaryError("the membership of f in the domain of the image generator is not established: "
                                    f"f∘φ is not established in the domain of the source ({exc}); that inclusion is "
                                    "only sufficient (Bouleau–Hirsch 1991, chap. V, Proposition 1.1.7). "
                                    "assume_in_domain=True declares it; local_bias gives the interior "
                                    "expression") from exc
            vals = [_scope.call(self._src, "local_bias", fc, at=self._sx(x)) for x in xs]
        return self._mean(vals, ws)

    def _kinks_src(self, kinks):
        ks = tuple(kinks)
        if not ks:
            return ()
        if self.dim != 1 or self._kind != "bijection":
            raise InputError("kinks are for an image of dimension 1 by a bijection in this version")
        pts = sorted(_float_map(self._brs[0], (self._ypt(k)[0],), 1, "the inverse")[0] for k in ks)
        return tuple(pts)

    # --- integrals and checks ---------------------------------------------------------------------------------------
    def domain(self, f, *, kinks=(), nodes=None) -> DomainCheck:
        """Bijection: the conditions of f∘φ in the source. Branches: the same, with "refuted" read as "not
        established" (a refutation in the source does not refute f in the image)."""
        with _scope.quiet():
            return self._domain_impl(f, kinks=kinks, nodes=nodes)

    def _domain_impl(self, f, *, kinks=(), nodes=None) -> DomainCheck:
        chk = self._src.domain(_Composed(f, self._phi, self.dim), kinks=self._kinks_src(kinks), nodes=nodes)
        if self._kind == "bijection":
            return chk
        conds = tuple(Assumption(a.name, "not established" if a.status == "refuted" else a.status, a.source,
                                 a.error, ("in the source, refuted: " + a.detail) if a.status == "refuted" else
                                 a.detail) for a in chk.conditions)
        st_ = max((a.status for a in conds), key=_GRAVITY.__getitem__)
        return DomainCheck(conds, st_, chk.evaluations, "conditions of f∘φ in the source; for an image by "
                           "branches they are sufficient, not necessary" + (f" ({chk.message})" if chk.message else ""))

    def energy(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        """ℰ_X(f, g) = ℰ(f∘φ, g∘φ) in the source (exact for every image)."""
        with _scope.quiet():
            return self._energy_impl(f, g, kinks=kinks, nodes=nodes, method=method, budget=budget, seed=seed)

    def _energy_impl(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        d = self.dim
        fc = _Composed(f, self._phi, d)
        gc = None if g is None else (fc if g is f else _Composed(g, self._phi, d))
        return self._src.energy(fc, gc, kinks=self._kinks_src(kinks), nodes=nodes, method=method, budget=budget,
                                seed=seed)

    def check_generator(self, f, g, *, kinks=(), nodes=None) -> GeneratorCheck:
        """Dimension 1, bijection: the weak form of f∘φ, g∘φ in the source (the identity −ℰ = H − B + J is invariant)."""
        with _scope.quiet():
            return self._check_generator_impl(f, g, kinks=kinks, nodes=nodes)

    def _check_generator_impl(self, f, g, *, kinks=(), nodes=None) -> GeneratorCheck:
        if self.dim != 1 or self._kind != "bijection":
            raise InputError("check_generator is for the image of a structure of dimension 1 by a bijection in this "
                             "version")
        fc = _Composed(f, self._phi, 1)
        ks = tuple(kinks)                                  # read once (an iterator is consumed)
        r = self._src.check_generator(fc, _Composed(g, self._phi, 1), kinks=self._kinks_src(ks), nodes=nodes)
        # the values are those of the source (the identity is invariant); the kinks are those given, on the image
        return _dc_replace(r, kinks=tuple(sorted(self._ypt(k)[0] for k in ks)))

    def check_drift(self, drift, *, nodes=None) -> DriftCheck:
        with _scope.quiet():
            return self._check_drift_impl(drift, nodes=nodes)

    def _check_drift_impl(self, drift, *, nodes=None) -> DriftCheck:
        raise InputError("check_drift is not available for an image in this version")

    # --- constructions, law, bridge ---------------------------------------------------------------------------------
    def scaled(self, weight) -> ImageStructure:
        """The image of the source scaled by w (Γ and A multiplied by w)."""
        with _scope.quiet():
            return self._scaled_impl(weight)

    def _scaled_impl(self, weight) -> ImageStructure:
        return ImageStructure._of(self._src.scaled(weight), self._phi, self._brs, self._kind, self._box, self._asm,
                                  self._diag, self._sign, self._spr)

    @property
    def law(self):
        """The image law as a :class:`errorcalculus.limits.Law`, in dimension 1 for a bijection (its rule and draws
        are those of the source, mapped); otherwise :class:`~errorcalculus.InputError` (use :meth:`sample`)."""
        with _scope.quiet():
            return self._law_impl()

    def _law_impl(self):
        from . import limits as _lim
        if self.dim != 1 or self._kind != "bijection":
            raise InputError("the law of this image is not a Law of limits in this version: sample gives its draws")
        return _lim.Law._from_internal(_ImageLaw(self))

    def sample(self, size, *, seed=None) -> np.ndarray:
        """The draws of the source, mapped: shape (d, size)."""
        with _scope.quiet():
            return self._sample_impl(size, seed=seed)

    def _sample_impl(self, size, *, seed=None) -> np.ndarray:
        return _map_array(self._phi, np.atleast_2d(self._src.sample(size, seed=seed)), self.dim)

    def _inside(self, x):
        return all(lo < v < hi for v, (lo, hi) in zip(x, self._box))

    def _check_nodes(self):
        return _map_array(self._phi, self._src._check_nodes(), self.dim)

    def _bridge_points(self, at):
        return list(self._ypt(at))

    def _bridge_full(self, pts, drift=True):
        at = pts[0] if self.dim == 1 else tuple(pts)
        return _scope.call(self, "diffusion", at=at), (list(_scope.call(self, "drift", at=at)) if drift else None)

    def _bridge_coefs(self, pts, drift=True):
        C, a = self._bridge_full(pts, drift)
        return [float(C[n, n]) for n in range(self.dim)], (a if drift else [None] * self.dim)

    def _at_of(self, w):
        return float(w[0]) if self.dim == 1 else tuple(float(t) for t in w)

    def _op_coef(self, w):
        at = self._at_of(w)
        return np.atleast_1d(_scope.call(self, "drift", at=at)), _scope.call(self, "diffusion", at=at)


def _image(S, func, inverse, branches, support):
    """S.image(func, inverse=…) or S.image(func, branches=…) (internal)."""
    d = S.dim
    if not callable(func):
        raise InputError("func must be a callable (or a matrix k × d for an affine image)")
    if (inverse is None) == (branches is None):
        raise InputError("give exactly one of inverse (the inverse of a bijection) and branches (a finite sequence "
                         "of the inverse branches y ↦ x_b(y))")
    if inverse is not None:
        if not callable(inverse):
            raise InputError("inverse must be a callable")
        brs, kind = (inverse,), "bijection"
    else:
        seq = None if callable(branches) else _seq(branches)
        if not seq or not all(callable(b) for b in seq):
            raise InputError("branches must be a non-empty sequence of callables y ↦ x_b(y), one per branch")
        brs, kind = tuple(seq), "branches"
    box = None if support is None else _box_arg(support, d)
    if kind == "branches" and box is None:
        raise InputError("an image by branches needs its support, declared with support= (a box)")
    X = S._check_nodes()
    nodes = [tuple(float(t) for t in X[:, i]) for i in range(X.shape[1])]
    ys = [_float_map(func, x, d, "func") for x in nodes]
    spr = _spreads(S)
    pts, imgs, Js, skipped = [], [], [], 0
    for x, y in zip(nodes, ys):
        J = _jacobian(func, x, d, "func")
        if not _logdet(J)[0] != 0.0:
            if kind == "branches":
                skipped += 1                              # a node on an interface (a null set): not a check
                continue
            raise TransportError(f"the Jacobian of the map vanishes at the node {x!r} of the source")
        pre, sols = [_float_map(b, y, d, "a branch") for b in brs], []
        for b, xb in zip(brs, pre):
            if not S._inside(xb):
                raise TransportError(f"a branch gives a point outside the support of the source ({xb!r}) for the "
                                     f"image {y!r} of the node {x!r}")
            yb = _float_map(func, xb, d, "func")
            Jb = _jacobian(func, xb, d, "func")
            ok, E = _inverts(S, spr, func, b, y, xb, yb, Jb, d, len(brs) > 1)
            if not ok:
                raise TransportError(f"a branch does not invert the map: φ(x_b(y)) = {yb!r} for y = {y!r}")
            sols.append((xb, yb, Jb, E))
        if not any(_gives_back(S, spr, func, b, x, xb, y, J, d) for b, xb in zip(brs, pre)):
            raise TransportError(f"the branches do not give back the node {x!r} of the source from its image {y!r}: "
                                 "a branch is missing or wrong")
        for i in range(len(pre)):
            for j in range(i):
                if not _distinct(sols[j], sols[i]):
                    raise TransportError(f"two branches give the same preimage {pre[i]!r} of {y!r}")
        pts.append(x)
        imgs.append(y)
        Js.append(J)
    if not pts:
        raise TransportError("the Jacobian of the map vanishes at every check node of the source")
    sign = None
    if kind == "bijection" and d == 1:
        signs = {math.copysign(1.0, J[0, 0]) for J in Js}
        if len(signs) > 1:
            raise TransportError("the map is not monotone on the support (its derivative changes sign at the nodes "
                                 "of the source): give branches= for a map with several branches")
        sign = signs.pop()
    diag = all(not np.any(J - np.diag(np.diag(J))) for J in Js)
    src_box = S.support
    whole = all(lo == -math.inf and hi == math.inf for lo, hi in src_box)
    if kind == "bijection" and d >= 2 and not diag:
        if not whole:
            raise StructureError("the image support is not a box: the map mixes the coordinates of a support that is "
                                 "not the whole space (0.3 admits maps that act coordinate by coordinate, and maps of "
                                 "ℝ^d onto ℝ^d)")
        if box is None or not all(lo == -math.inf and hi == math.inf for lo, hi in box):
            raise StructureError("the image support is not a box unless the map is onto ℝ^d: declare it with "
                                 "support=((-inf, inf), …)")
    if box is not None:
        status, detail = "declared", "support given by the user"
    elif d >= 2:
        raise InputError("an image of dimension ≥ 2 needs its support, declared with support= (a box): a map that "
                         "looks diagonal at the check nodes may mix the coordinates between them, and its image is "
                         "then not a box")
    else:
        box = _end_box(func, src_box, pts[0], d)
        status, detail = "by construction", "images of the ends of a monotone map, coordinate by coordinate"
    for y, x in zip(imgs, pts):
        if not all(lo < v < hi for v, (lo, hi) in zip(y, box)):
            raise TransportError(f"the image {y!r} of the node {x!r} of the source is outside the support {box!r}")
    asm = dict(S.assumptions)
    asm["image_support"] = Assumption("image_support", status, "Bouleau 2003, § IV.1", None, detail)
    if kind == "branches":
        asm["branches_exhaustive"] = Assumption(
            "branches_exhaustive", "declared", "the branches given by the user", None,
            f"each of the {len(pts)} check nodes of the source is found among the branches of its image"
            + (f" ({skipped} nodes on an interface, where the Jacobian vanishes, are not checks)" if skipped else "")
            + "; exhaustiveness is not decidable at nodes")
    asm["coordinates_in_domain"] = _image_coordinates(S, func, kind, d, pts[0])
    return ImageStructure._of(S, func, brs, kind, box, asm, diag, sign, spr)


def _end_box(func, src_box, x0, d):
    out = []
    for i in range(d):
        vals = []
        for e in src_box[i]:
            x = list(x0)
            x[i] = e
            r = None
            try:
                with np.errstate(all="ignore"):
                    r = _as_tuple(func(*x), d, "func")[i]
                    v = math.nan if _has_complex(r) else float(r)
            except Warning:
                raise
            except Exception as exc:  # noqa: BLE001 — any failure at an end: the user gives the support
                raise InputError(f"the image of the end {e!r} cannot be computed ({exc}): give support=") from exc
            _no_complex(r, "func")
            if math.isnan(v):
                raise InputError(f"the image of the end {e!r} is not a number: give support=")
            vals.append(v)
        lo, hi = min(vals), max(vals)
        if not lo < hi:
            raise InputError("the images of the ends do not span an interval: give support=")
        out.append((lo, hi))
    return tuple(out)


def _image_coordinates(S, func, kind, d, x0):
    src = "Bouleau–Hirsch 1991, chap. V, Proposition 1.1.7 (f∘X in the domain ⇒ f in the domain of the image)"
    if d == 1:
        try:
            chk = S.domain(func)
        except InputError as exc:
            return Assumption("coordinates_in_domain", "not established", src, None, str(exc))
        if kind == "bijection":
            return Assumption("coordinates_in_domain", chk.status, "the domain of the source, transported", None,
                              chk.message or "the conditions of φ in the source")
        if chk.status in ("by construction", "checked"):
            return Assumption("coordinates_in_domain", chk.status, src, None, "φ is in the domain of the source")
        return Assumption("coordinates_in_domain", "not established", src, None,
                          f"φ is {chk.status} in the domain of the source, and the inclusion is only sufficient")
    if kind == "bijection" and isinstance(S, ProductStructure) and _rnd.separable(func, x0):
        # φ acts coordinate by coordinate (its program, without comparison, gives yᵢ from xᵢ alone): yᵢ is in the domain
        # of the product if and only if φᵢ is in that of its factor
        items = []
        for i, (fac, nm) in enumerate(zip(S._factors, S._fnames)):
            try:
                chk = fac.domain(_Section(_Coord(func, i, d), x0, i))
                items.append((chk.status, f"{nm}: {chk.status}" + (f" ({chk.message})" if chk.message else "")))
            except (InputError, *_UNDEFINED) as exc:
                items.append(("not established", f"{nm}: not established ({exc})"))
        return Assumption("coordinates_in_domain", max((t for t, _ in items), key=_GRAVITY.__getitem__),
                          "the map acts coordinate by coordinate: domain of each φᵢ in its factor (Bouleau 2003, "
                          "Propositions IV.5–IV.6)", None, "; ".join(t for _, t in items))
    return Assumption("coordinates_in_domain", "not established", src, None,
                      f"dimension {d}: the membership of the coordinates is not checked (assume_in_domain=True for "
                      "bias; inputs and bias_operator refuse at order 2)")


def _affine_image(S, matrix, shift):
    """The image of a Gaussian structure (Ornstein–Uhlenbeck, or a product of them) by y = M x + b, k = 1 (internal)."""
    _no_complex(matrix, "the matrix of an affine image")
    try:
        M = np.array(matrix, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("an affine image takes a matrix of numbers (k × d)") from exc
    d = S.dim
    if M.ndim != 2 or M.shape[1] != d:
        raise InputError(f"the matrix of an affine image must have shape (k, {d})")
    if not np.all(np.isfinite(M)):
        raise InputError("the matrix must be finite")
    if M.shape[0] != 1:
        raise InputError("an affine image with k ≥ 2 rows is for a later version (it needs a full covariance)")
    b = 0.0 if shift is None else _number(shift, "shift")
    if isinstance(S, ProductStructure):
        facs = list(zip(S._factors, S._ew))
    else:
        facs = [(S, S._w)]
    terms = []
    for F, w in facs:
        if not isinstance(F, OrnsteinUhlenbeck):
            raise InputError("an affine image is computed in closed form for Ornstein–Uhlenbeck structures and their "
                             "products only")
        m, sd, _ = F._extra
        terms.append((Fraction(m), Fraction(sd), Fraction(0) if F._null else Fraction(w) * Fraction(F._coef.gam)))
    row = [Fraction(float(a)) for a in M[0]]
    # exact sums of the stored data (mean, σ, Γ[I] = w γ of each factor), rounded once
    mu = sum((a * m for a, (m, _, _) in zip(row, terms)), Fraction(b))
    var = sum((a * a * sd * sd for a, (_, sd, _) in zip(row, terms)), Fraction(0))
    gam = sum((a * a * g for a, (_, _, g) in zip(row, terms)), Fraction(0))
    if var == 0:
        raise StructureError("the affine image is a Dirac law (variance 0): a Dirac law with Γ = 0 is admissible, but "
                             "laws with atoms are outside the perimeter of this version")
    fmu, fstd, fgam = _to_float(mu), _sqrt_fraction(var), _to_float(gam)
    if not all(math.isfinite(v) for v in (fmu, fstd, fgam)) or fstd == 0.0 or (gam > 0 and fgam == 0.0):
        raise InputError("the affine image is not representable (its mean, standard deviation or Γ[I] is beyond the "
                         "floats): rescale the variable")
    return ornstein_uhlenbeck(mean=fmu, std=fstd, gamma=fgam)


def _to_float(q):
    """The float nearest to a fraction, ±∞ beyond the largest (internal)."""
    try:
        return float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.inf


def _sqrt_fraction(q):
    """√q for a positive fraction whose value may be beyond the floats (internal)."""
    e = (q.numerator.bit_length() - q.denominator.bit_length()) // 2
    r = math.sqrt(float(q / Fraction(4) ** e))
    try:
        return math.ldexp(r, e)
    except OverflowError:
        return math.inf


# ======================================================================================================================
# The bridge to layer 2: germs and the adapter of functions (internal classes at module level: they pickle)
# ======================================================================================================================
class _IncrementPerturb:
    """x̃ = x + D(x, z, s) in the layout of the germs (internal)."""

    __slots__ = ("inc", "d")

    def __init__(self, inc, d):
        self.inc, self.d = inc, d

    def __call__(self, x, z, s):
        X = np.asarray(x, dtype=float)
        return (X.reshape(self.d, -1) + self.inc(X, z, s)).reshape(X.shape)


def _sqrt_psd(C):
    """A symmetric square root of a semi-definite matrix (negative rounding of eigenvalues set to 0) (internal)."""
    if C.shape == (1, 1):
        return np.sqrt(np.maximum(C, 0.0))
    if not np.any(C - np.diag(np.diag(C))):
        return np.diag(np.sqrt(np.maximum(np.diag(C), 0.0)))
    lam, V = np.linalg.eigh(0.5 * (C + C.T))
    return (V * np.sqrt(np.maximum(lam, 0.0))) @ V.T


class _TangentIncrement:
    """D = s·a(x) + √s·L(x) z, L Lᵀ = c(x), for the tangent germ of a structure (internal)."""

    __slots__ = ("S",)

    def __init__(self, S):
        self.S = S

    def __call__(self, x, z, s):
        S = self.S
        d = S.dim
        X = np.asarray(x, dtype=float).reshape(d, -1)
        Z = np.asarray(z, dtype=float).reshape(d, -1)
        r = math.sqrt(s)
        with np.errstate(all="ignore"):
            if type(S) in (ErrorStructure, OrnsteinUhlenbeck):
                if S._null:
                    return np.zeros_like(X)
                c, a = S._c(X[0]), S._a(X[0])
                if not (np.all(np.isfinite(c)) and np.all(c >= 0.0) and np.all(np.isfinite(a))):
                    raise NonFiniteError("the coefficients of the structure are not finite (or Γ[I] < 0) at a point "
                                         "of the germ")
                return s * a[None, :] + r * np.sqrt(c)[None, :] * Z
            if isinstance(S, ProductStructure):
                D = np.empty_like(X)
                for n in range(d):
                    c, a = S._cn(n, X[n]), S._an(n, X[n])
                    if not (np.all(np.isfinite(c)) and np.all(c >= 0.0) and np.all(np.isfinite(a))):
                        raise NonFiniteError("the coefficients of the structure are not finite (or Γ[I] < 0) at a "
                                             "point of the germ")
                    D[n] = s * a + r * np.sqrt(c) * Z[n]
                return D
        D = np.empty_like(X)
        for i in range(X.shape[1]):
            at = float(X[0, i]) if d == 1 else tuple(float(t) for t in X[:, i])
            C = np.atleast_2d(_scope.call(S, "diffusion", at=at))
            a = np.atleast_1d(_scope.call(S, "drift", at=at))
            D[:, i] = s * a + r * (_sqrt_psd(C) @ Z[:, i])
        return D


class _MehlerIncrement:
    """The increment of the Mehler germ in the time gauge, the arithmetic of limits.mehler (internal)."""

    __slots__ = ("m", "sd")

    def __init__(self, m, sd):
        self.m, self.sd = np.array([float(m)]), np.array([float(sd)])

    def __call__(self, x, z, s):
        X = np.asarray(x, dtype=float)
        Z = np.asarray(z, dtype=float).reshape(1, -1)
        Xr = X.reshape(1, -1)
        drift = math.expm1(-0.5 * s) * (Xr - self.m[:, None])
        amp = math.sqrt(-math.expm1(-s))
        return drift + amp * self.sd[:, None] * Z


class _PointsFunction:
    """F(X) = f(*X) with the axis of the points last (d = 1: f(X)) (internal)."""

    __slots__ = ("f", "d")

    def __init__(self, f, d):
        self.f, self.d = f, d

    def __call__(self, X):
        if self.d == 1:
            return self.f(X)
        return self.f(*X)


def _germ_of(S, kind, extend):
    from . import limits as _lim
    if kind not in ("tangent", "mehler"):
        raise InputError("kind must be 'tangent' or 'mehler'")
    if not isinstance(extend, bool):
        raise InputError("extend must be True or False")
    if kind == "mehler":
        if not isinstance(S, OrnsteinUhlenbeck):
            raise GermError("the Mehler germ is that of an Ornstein–Uhlenbeck structure (use kind='tangent')")
        m, s, k = S._extra
        if S._null or not abs(S._w * k - 1.0) <= 1e-12:  # γ/σ² is 1 up to the rounding of the division
            raise GermError("the Mehler germ of N(m, σ²) has Γ[I] = σ²: this structure has Γ[I] = "
                            f"{S._w * k * s * s!r} (weight included) for σ² = {s * s!r}; use kind='tangent'")
        inc = _MehlerIncrement(m, s)
        g = _lim.Germ(_IncrementPerturb(inc, 1), noise=_lim.Law.normal(), dim=1, expansion="scale",
                      name="mehler (time gauge) of the structure")
        g._increment = inc
        g._mehler = (inc.m.copy(), inc.sd.copy())
        return g
    if not extend and any(math.isfinite(b) for side in S.support for b in side):
        raise GermError("the tangent germ moves the point by a Gaussian step, which leaves a support with a finite "
                        "end with a positive probability: give extend=True to declare that the functions are "
                        "extended beyond the support")
    d = S.dim
    inc = _TangentIncrement(S)
    g = _lim.Germ(_IncrementPerturb(inc, d), noise=_lim.Law.normal(dim=d), dim=d, expansion="scale",
                  name="tangent germ of the structure")
    g._increment = inc
    return g


# ======================================================================================================================
# Dimension d ≥ 2: a law with a density on a bounded box (internal class, built by ErrorStructure.from_density)
# ======================================================================================================================
_ND_PANELS = 4              # panels per coordinate of the tensor rule
_ND_NODES = 8               # Gauss–Legendre nodes per panel (the check uses 4)
_ND_ROUND = 64.0 * _U       # rounding floor of a flux or of a trace, relative to its size in the box
_ND_MASS_TOL = 1e-9         # gap of the graded rule along a normal beyond which the mass near a side is not resolved
_ND_LINES = (5, 26)         # transverse nodes (per coordinate) of the normals on which the layers are looked for
_ND_ASSUME = ("reflecting_closure", "coordinates_in_domain")


def _gl_box(box, m):
    """Tensor composite Gauss–Legendre nodes (d, N) and volume weights (N,) on a bounded box (internal)."""
    axes = [_gl_panels(lo, hi, m, (hi - lo) / _ND_PANELS) for lo, hi in box]
    G = np.meshgrid(*[x for x, _ in axes], indexing="ij")
    W = np.meshgrid(*[w for _, w in axes], indexing="ij")
    return np.stack([g.ravel() for g in G]), np.prod(np.stack([w.ravel() for w in W]), axis=0)


def _side_rules(box, m):
    """For each side (i, end, outward sign): its nodes (d, M) and (d − 1)-volume weights (internal)."""
    out = []
    d = len(box)
    for i in range(d):
        others = [box[j] for j in range(d) if j != i]
        Y, V = _gl_box(others, m)
        for e, sgn in ((box[i][0], -1.0), (box[i][1], 1.0)):
            X = np.insert(Y, i, e, axis=0)
            out.append((i, sgn, X, V))
    return out


def _graded(h):
    """Nodes and weights on ]0, h[ graded toward 0: 8 nodes on [h/2, h] and [h/16, h/2], then 3 nodes per factor 8 down to
    h·2⁻⁴⁹ (internal)."""
    cuts = [(h / 2, h, 8), (h / 16, h / 2, 8)] + [(h * 2.0 ** -(7 + 3 * k), h * 2.0 ** -(4 + 3 * k), 3)
                                                  for k in range(15)]
    xs, ws = [], []
    for a, b, m in cuts:
        t, w = np.polynomial.legendre.leggauss(m)
        xs.append(0.5 * (a + b) + 0.5 * (b - a) * t)
        ws.append(0.5 * (b - a) * w)
    return np.concatenate(xs), np.concatenate(ws)


def _side_lines(box):
    """The normals on which a layer near a side is looked for: (label, index of the line in the tensor rule, slice of its
    first panel, weights of the rule on the line, graded points (d, M), graded weights) (internal)."""
    d, n = len(box), _ND_PANELS * _ND_NODES
    axes = [_gl_panels(lo, hi, _ND_NODES, (hi - lo) / _ND_PANELS) for lo, hi in box]
    out = []
    for i, (lo, hi) in enumerate(box):
        s, w = _graded((hi - lo) / _ND_PANELS)
        inside = (math.nextafter(lo, hi), math.nextafter(hi, lo))
        for e, pts, first in ((lo, lo + s, slice(0, _ND_NODES)), (hi, hi - s, slice(n - _ND_NODES, n))):
            pts = np.clip(pts, *inside)                        # lo + s may round to lo: the node moves, its weight stays
            for k in _ND_LINES:
                X = np.array([np.full(len(pts), axes[j][0][k]) for j in range(d)])
                X[i] = pts
                idx = tuple(slice(None) if j == i else k for j in range(d))
                out.append((f"x{i} = {e!r}", idx, first, axes[i][1], X, w))
    return out


def _unresolved(lines, vals, total, graded, tol):
    """The first side near which the rule misses a layer, as a message, or "" (internal). ``vals``: the integrand (with the
    density) at the nodes of the tensor rule; ``total``: ∫ abs(integrand) over the box divided by the area of each side;
    ``graded``: the integrand at the graded points of each line."""
    n = _ND_PANELS * _ND_NODES
    V = vals.reshape((n,) * len(total))
    for (label, idx, first, w, _, wg), g in zip(lines, graded):
        line = V[idx]
        i = next(j for j, t in enumerate(idx) if isinstance(t, slice))
        with np.errstate(all="ignore"):
            gap = abs(_fsum(wg * g) - _fsum(w[first] * line[first])) if np.all(np.isfinite(g)) else math.inf
            scale = max(_fsum(w * np.abs(line)), total[i])
        if not gap <= tol * scale:
            return (f"near the side {label} the integrand varies faster than the rule (a graded rule along the normal "
                    f"differs by {gap / scale if scale > 0.0 else math.inf:.3g} of the integral)")
    return ""


def _eval_points(fn, X, what):
    """fn(*X) at the points X (d, N), one value per point: one vectorised call, or point by point (internal)."""
    N = X.shape[1]
    r, complex_ = None, False
    try:
        with np.errstate(all="ignore"):
            r = fn(*X.copy("K"))                        # a copy: fn may write in its arguments
            complex_ = _has_complex(r)
            v = None if complex_ else np.asarray(r, dtype=float).copy("K")  # a copy: the same array may come back
        if v is not None and v.shape == (N,):
            return v
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — written for numbers: point by point below
        pass
    if complex_:                                      # outside the block, which would swallow the refusal
        _no_complex(r, what)
    out = np.empty(N)
    for i in range(N):
        try:
            with np.errstate(all="ignore"):
                r = fn(*[float(t) for t in X[:, i]])
                complex_ = _has_complex(r)
                r = None if complex_ else np.asarray(r, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputError(f"{what} must return one real number per point") from exc
        if complex_:
            raise InputError(_complex_message(what))
        if r.size != 1:
            raise InputError(f"{what} must return one real number per point")
        out[i] = float(r.reshape(-1)[0])
    return out


def _eval_matrices(fn, X, d, what):
    """fn(*X) as matrices (d, d, N) (internal)."""
    N = X.shape[1]
    r, complex_ = None, False
    try:
        with np.errstate(all="ignore"):
            r = fn(*X.copy("K"))                        # a copy: fn may write in its arguments
            complex_ = _has_complex(r)
            v = np.empty(0) if complex_ else np.asarray(r, dtype=float).copy("K")
        if v.shape == (d, d, N):
            return v
        if v.shape == (d, d):
            return np.repeat(v[:, :, None], N, axis=2)
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — written for numbers: point by point below
        pass
    if complex_:                                      # outside the block, which would swallow the refusal
        _no_complex(r, what)
    out = np.empty((d, d, N))
    for i in range(N):
        try:
            with np.errstate(all="ignore"):
                r = fn(*[float(t) for t in X[:, i]])
                complex_ = _has_complex(r)
                r = None if complex_ else np.array(r, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputError(f"{what} must return a matrix {d} × {d} of real numbers") from exc
        if complex_:
            raise InputError(_complex_message(what))
        if r.shape != (d, d):
            raise InputError(f"{what} must return a matrix {d} × {d} (got the shape {r.shape})")
        out[:, :, i] = r
    return out


def _val_grad(F, m, ids, name):
    if isinstance(F, Quantity):
        if F._m is not m:
            raise InputError(f"{name} returned a quantity of another model")
        v, g = float(F._v), np.array([F._s.get(k, 0.0) for k in ids])
    elif _is_number(F):
        v, g = float(F), np.zeros(len(ids))
    else:
        raise InputError(f"{name} must return a scalar (a number or a quantity) when called on quantities")
    if not (math.isfinite(v) and np.all(np.isfinite(g))):
        raise NonFiniteError(f"{name} or its gradient is not finite at the point")
    return v, g


def _grad(f, x, name="f"):
    """(f(x), ∇f(x)) by a first-order model of the engine (internal)."""
    d = len(x)
    m = _jet_model(1)
    xs = m._from_factor(np.array(x, dtype=float), np.eye(d), None)
    F = f(*xs)
    _tie_sides(m, f, x, "the function" if name == "f" else name)
    return _val_grad(F, m, m._grp_sources[0], name)


def _schur_cut(M, i, others):
    """vᵀB⁻¹v for the matrices M (K, d, d), v = M[i, others], B = M[others, others] (internal)."""
    v, B = M[:, i, others], M[:, others][:, :, others]
    if not np.any(v):
        return np.zeros(len(M))
    if len(others) == 1:
        b = B[:, 0, 0]
        return np.where(b > 0.0, (v[:, 0] / np.sqrt(np.where(b > 0.0, b, 1.0))) ** 2, 0.0)
    sd = np.sqrt(np.einsum("kii->ki", B))                      # in units of the diagonal
    w = np.where(sd > 0.0, 1.0 / np.where(sd > 0.0, sd, 1.0), 0.0)
    v, B = v * w, B * w[:, :, None] * w[:, None, :]
    if len(others) == 2:
        c = B[:, 0, 1]
        det = 1.0 - c * c
        if np.all(sd > 0.0) and np.all(det > 1e-8):
            return (v[:, 0] ** 2 - 2.0 * c * v[:, 0] * v[:, 1] + v[:, 1] ** 2) / det
    return np.einsum("ki,kij,kj->k", v, np.linalg.pinv(B), v)


def _schur_exact(a, v, B):
    """a − vᵀB⁻¹v in rationals from the stored floats, rounded once; None when B is singular (internal)."""
    k = len(v)
    R = [[Fraction(float(B[r, c])) for c in range(k)] + [Fraction(float(v[r]))] for r in range(k)]
    for c in range(k):
        piv = next((r for r in range(c, k) if R[r][c] != 0), None)
        if piv is None:
            return None
        R[c], R[piv] = R[piv], R[c]
        for r in range(k):
            if r != c and R[r][c] != 0:
                q = R[r][c] / R[c][c]
                R[r] = [s - q * t for s, t in zip(R[r], R[c])]
    return float(Fraction(float(a)) - sum(Fraction(float(v[r])) * R[r][k] / R[r][r] for r in range(k)))


def _schur_complement(M, i, others):
    """s = Mᵢᵢ − vᵀB⁻¹v for the matrices M (K, d, d), v = M[i, others], B = M[others, others] (internal): in floating
    point, and in rationals where the floating-point value does not show s > 2⁻²⁶ Mᵢᵢ (a cancellation, or a sign that is not
    shown) or where B has a condition number ≥ 2²⁶ (the error of B⁻¹v is then not bounded by that comparison); never a
    negative s replaced by 0."""
    a = M[:, i, i]
    with np.errstate(all="ignore"):
        s = a - _schur_cut(M, i, others)
        doubt = ~(s > 2.0 ** -26 * a)
        if len(others) >= 2:
            B = M[:, others][:, :, others]
            fin = np.all(np.isfinite(B), axis=(1, 2))
            cond = np.full(len(M), np.inf)
            if np.any(fin):
                cond[fin] = np.linalg.cond(B[fin])
            doubt |= ~(cond < 2.0 ** 26)
    for k in np.flatnonzero(doubt):
        if np.all(np.isfinite(M[k])):
            e = _schur_exact(M[k, i, i], M[k, i, others], M[k][np.ix_(others, others)])
            if e is not None:
                s[k] = e
    return s


class _BoxDensityStructure(ErrorStructure):
    """A structure of dimension d ≥ 2 given by a density on a bounded box (internal; built by
    :meth:`ErrorStructure.from_density`)."""

    __slots__ = ("_q", "_islog", "_gam", "_bx", "_lz", "_r1", "_r2", "_s1", "_s2", "_refl", "_asm", "_nm", "_wt",
                 "_nul", "_lines", "_pn", "_pl", "_tr")

    def __reduce__(self):
        return (_rebuild, (type(self), {k: getattr(self, k) for k in ErrorStructure.__slots__ + self.__slots__}))

    def __repr__(self) -> str:
        sides = " × ".join(f"[{lo:g}, {hi:g}]" for lo, hi in self._bx)
        return f"ErrorStructure({self._nm} on {sides}, {'reflecting' if self._refl else 'minimal'} closure)"

    @property
    def dim(self) -> int:
        return len(self._bx)

    @property
    def support(self) -> tuple:
        return self._bx

    @property
    def core(self) -> str:
        """``"C1_up_to_boundary"`` for the declared reflecting closure, ``"C1_compact"`` for the minimal one."""
        return "C1_up_to_boundary" if self._refl else "C1_compact"

    @property
    def boundary(self) -> str:
        """``"reflecting"`` (declared) or ``"dirichlet"`` (the minimal closure: functions of the domain vanish on the
        boundary)."""
        return "reflecting" if self._refl else "dirichlet"

    @property
    def weights(self):
        return None if self._wt == 1.0 else (self._wt,)

    @property
    def assumptions(self):
        return MappingProxyType(self._asm)

    @property
    def name(self):
        return self._nm

    def _is_null(self):
        return self._nul

    # --- points and coefficients ------------------------------------------------------------------------------------
    def _pt(self, at, *, interior=False):
        d = self.dim
        seq = _seq(at)
        if seq is None or len(seq) != d:
            raise InputError(f"at must be a sequence of {d} numbers (one per coordinate)")
        out = []
        for t, (lo, hi) in zip(seq, self._bx):
            v = _number(t, "at")
            if interior and not lo < v < hi:
                raise InputError(f"at = {v!r} is not inside ]{lo!r}, {hi!r}[: the generator has no value on the "
                                 "boundary (use local_bias for the differential expression)")
            if not lo <= v <= hi:
                raise InputError(f"at = {v!r} is outside the support [{lo!r}, {hi!r}]")
            out.append(v)
        return tuple(out)

    def _inside(self, x):
        return all(lo < v < hi for v, (lo, hi) in zip(x, self._bx))

    def _cmat(self, x):
        X = np.array(x, dtype=float)[:, None]
        C3 = _eval_matrices(self._gam, X, self.dim, "gamma")
        if not np.all(np.isfinite(C3)):
            raise NonFiniteError(f"Γ[I] is not finite at {x!r}")
        _check_psd(C3, X)                     # the nodes of the construction do not show it between them
        return self._wt * C3[:, :, 0]

    def _lq_grad(self, xs, m, ids):
        """(log q, ∇ log q) at the point of the inputs xs (internal)."""
        v, g = _val_grad(self._q(*xs), m, ids, "the density")
        if self._islog:
            return v, g
        if not v > 0.0:
            raise NonFiniteError(f"the density is {v!r} inside the support: its logarithmic derivative is not defined")
        return math.log(v), g / v

    def _avec(self, x):
        """a_j = ½ Σᵢ (∂ᵢ c_ij + c_ij ∂ᵢ log p), times the weight (internal)."""
        d = self.dim
        m = _jet_model(1)
        xs = m._from_factor(np.array(x, dtype=float), np.eye(d), None)
        ids = m._grp_sources[0]
        _, gl = self._lq_grad(xs, m, ids)
        rows = _seq(self._gam(*xs))
        if rows is None or len(rows) != d:
            raise InputError(f"gamma must return a matrix {d} × {d}")
        a = np.zeros(d)
        for i in range(d):
            row = _seq(rows[i])
            if row is None or len(row) != d:
                raise InputError(f"gamma must return a matrix {d} × {d}")
            for j in range(d):
                cij, gij = _val_grad(row[j], m, ids, "gamma")
                a[j] += 0.5 * (gij[i] + cij * gl[i])
        if m._tie_met:                              # the density and each entry of Γ, as functions of d numbers
            _tie_sides(m, self._q, x, "the density")
            for i in range(d):
                for j in range(d):
                    _tie_sides(m, lambda *t, i=i, j=j: _seq(_seq(self._gam(*t))[i])[j], x, "the coefficient Γ")
        if not np.all(np.isfinite(a)):
            raise NonFiniteError(f"the drift is not finite at {x!r}")
        return self._wt * a

    @_scope.entry
    @_by_name(_at_advice("density"), 0, "at")
    def density(self, *, at) -> float:
        with _scope.reading():
            return self._density_impl(at=at)

    def _density_impl(self, *, at) -> float:
        with np.errstate(all="ignore"):
            return float(np.exp(_scope.call(self, "log_density", at=at)))

    @_scope.entry
    @_by_name(_at_advice("log_density"), 0, "at")
    def log_density(self, *, at) -> float:
        """log p(x) = log q(x) − log Z, read directly (without the density, which may underflow)."""
        with _scope.reading():
            return self._log_density_impl(at=at)

    def _log_density_impl(self, *, at) -> float:
        x = self._pt(at)
        lq = _eval_points(self._q, np.array(x)[:, None], "the density")[0]
        if not self._islog and lq < 0.0:
            raise StructureError(f"the density must be non-negative: it is {lq!r} at {tuple(x)!r}")
        top, lz1 = self._lz
        return float(((lq if self._islog else math.log(lq) if lq > 0.0 else -math.inf) - top) - lz1)

    @_scope.entry
    def diffusion(self, *, at) -> np.ndarray:
        """c(x), shape (d, d)."""
        with _scope.reading():
            return self._diffusion_impl(at=at)

    def _diffusion_impl(self, *, at) -> np.ndarray:
        return self._cmat(self._pt(at))

    @_scope.entry
    def drift(self, *, at) -> np.ndarray:
        """a(x) = (1/2p) div(p c), shape (d,); A[xᵢ] only if the coordinates are in the domain."""
        with _scope.reading():
            return self._drift_impl(at=at)

    def _drift_impl(self, *, at) -> np.ndarray:
        return self._avec(self._pt(at, interior=True))

    @_scope.entry
    def flux(self, f, *, at) -> np.ndarray:
        """The flux p c ∇f at a point of the closed box, shape (d,)."""
        with _scope.reading():
            return self._flux_impl(f, at=at)

    def _flux_impl(self, f, *, at) -> np.ndarray:
        x = self._pt(at)
        _no_tie(f, x, self.dim)
        _, g = _grad(_Calls(f), x)
        return _scope.call(self, "density", at=x) * (self._cmat(x) @ g)

    @_scope.entry
    def gamma(self, f, g=None, *, at) -> float:
        """Γ[f, g](x) = ∇fᵀ c ∇g."""
        with _scope.reading():
            return self._gamma_impl(f, g, at=at)

    def _gamma_impl(self, f, g=None, *, at) -> float:
        x = self._pt(at)
        _no_tie(f, x, self.dim)
        _no_tie(g, x, self.dim)
        _, gf = _grad(_Calls(f), x)
        gg = gf if g is None else _grad(_Calls(g, "g"), x, "g")[1]
        return _finite(float(gf @ self._cmat(x) @ gg), "Γ", x)

    @_scope.entry
    def local_bias(self, f, *, at) -> float:
        """ℒf(x) = a·∇f + ½ tr(c ∇²f), by a second-order model of the engine with inputs of covariance c(x) and bias
        a(x) (the path of :meth:`inputs` and :meth:`bias_operator`)."""
        with _scope.reading():
            return self._local_bias_impl(f, at=at)

    def _local_bias_impl(self, f, *, at) -> float:
        x = self._pt(at)
        _no_tie(f, x, self.dim, order=2)
        return self._lb(f, x)

    def _lb(self, f, x):
        from ._core import _factorize
        C = self._cmat(x)
        a = self._avec(x) if self._inside(x) else self._avec_edge(x)
        if not np.any(C):
            _, g = _grad(_Calls(f), x)
            return _finite(float(a @ g), "the bias expression", x)
        m = _jet_model(2)
        xs = m._from_factor(np.array(x, dtype=float), _factorize(C), a)
        F = _Calls(f)(*xs)
        _tie_sides(m, f, x, "the function")
        if isinstance(F, Quantity):
            if F._m is not m:
                raise InputError("the function returned a quantity of another model")
            return _finite(float(F._a), "the bias expression", x)
        if _is_number(F):
            return 0.0
        raise InputError("the function must return a scalar (a number or a quantity) when called on quantities")

    def _avec_edge(self, x):
        return self._avec(x)

    def _c_rounding(self, x, floor):
        """The rounding bound of c(x), traced; ``floor`` where gamma cannot be traced (internal)."""
        d = self.dim
        out = _rnd.trace(self._gam, _rnd.inputs(x), d * d)
        if out is None:
            return floor
        return self._wt * np.array([t.e for t in out]).reshape(d, d)                         # finite (trace)

    def _geometry(self, X):
        """(x, c(x), p(x)) at the points X (d, N), c and p evaluated on arrays when they can be (internal)."""
        C = _eval_matrices(self._gam, X, self.dim, "gamma")
        if not np.all(np.isfinite(C)):
            k = int(np.argmin(np.all(np.isfinite(C), axis=(0, 1))))
            raise NonFiniteError(f"Γ[I] is not finite at {tuple(float(t) for t in X[:, k])!r}")
        with np.errstate(all="ignore"):
            q = _eval_points(self._q, X, "the density")
            p = np.exp(((q if self._islog else np.log(q)) - self._lz[0]) - self._lz[1])
        return [(tuple(float(t) for t in X[:, k]), self._wt * C[:, :, k], float(p[k])) for k in range(X.shape[1])]

    def _has_trace(self, i, sgn, x, C, p, floor):
        """The functions of the minimal closure have the trace 0 near the node x of a side normal to eᵢ: p and the normal
        diffusion are positive there, or p s varies as a power t^α, α < 1, of the distance, with s = 1/(c⁻¹)ᵢᵢ ≤ cᵢᵢ
        (∇uᵀc∇u ≥ s (∂ᵢu)²): u² ≤ ∫p s (∂ᵢu)² dt ∫dt/(p s). The power is read at the distances of the floats and assumed to
        hold closer to the side. False when it is not shown. It does not depend on a function, and is kept (internal)."""
        out = self._tr.get((i, sgn, x))
        if out is None:
            out = self._p_positive(x, p) and bool(C[i, i] > _SAFE * self._c_rounding(x, floor)[i, i])
            if not out:
                if (i, sgn) not in self._tr:
                    self._tr[i, sgn] = self._side_traces(i, sgn)
                out = self._tr[i, sgn].get(x, False)
            self._tr[i, sgn, x] = out
        return out

    def _p_positive(self, x, p):
        """The density is positive at x beyond the rounding of its evaluation, traced; only when it cannot be traced, it
        is more than 2⁻²⁰ of its maximum (internal)."""
        if p == 0.0 and not self._islog:
            return False
        t = _rnd.trace(self._q, _rnd.inputs(x), 1)
        if t is None:
            return p > _P_SMALL * float(np.max(self._pn))
        return self._islog or t[0].v > _SAFE * t[0].e

    def _p_readable(self, Y, q, N, m):
        """Where the values q of the density at the points Y (d, N·m) are above 4 times their traced rounding, value by
        value (all of them for a log-density, or a density that cannot be traced): traced on arrays, or point by point
        where the density compares (internal)."""
        if self._islog:
            return np.ones(N * m, dtype=bool)
        tv = _rnd.trace_values(self._q, Y)
        if tv is not None:
            return (q > 0.0) & (q > _SAFE * tv[1])
        ok = np.zeros(N * m, dtype=bool)
        for k in range(N * m):
            if q[k] > 0.0:
                t = _rnd.trace_value(self._q, tuple(float(v) for v in Y[:, k]))
                if t is None:
                    return np.ones(N * m, dtype=bool)
                ok[k] = t[0] > _SAFE * t[1]
        return ok

    def _side_traces(self, i, sgn):
        """{node: p s is a power below 1 of the distance} for the nodes of a side, in one evaluation; it does not depend on
        a function and is kept (internal)."""
        X = next(X for j, g, X, _ in self._s1 if j == i and g == sgn)
        lo, hi = self._bx[i]
        e, reach, N = float(X[i, 0]), 0.25 * (hi - lo), X.shape[1]
        seen = []

        def points(t):
            seen.append(t)
            return np.ones(t.size)

        _side(points, e, -sgn, reach, 0.0)
        if not seen:
            return {}
        m = seen[0].size
        Y = np.repeat(X, m, axis=1)
        Y[i] = np.tile(seen[0], N)
        others = [j for j in range(self.dim) if j != i]
        with np.errstate(all="ignore"):
            M = np.moveaxis(_eval_matrices(self._gam, Y, self.dim, "gamma"), 2, 0)
            q = _eval_points(self._q, Y, "the density")
            p = np.exp(((q if self._islog else np.log(q)) - self._lz[0]) - self._lz[1])
            ok = np.all(np.isfinite(M), axis=(1, 2))
            M = np.where(ok[:, None, None], M, 0.0)
            if np.all(M == M[0]):                              # the same matrix at all these points
                sc = np.full(len(M), _schur_complement(M[:1], i, others)[0])
            else:
                sc = _schur_complement(M, i, others)
            ok &= self._p_readable(Y, q, N, m)                       # a value under its rounding is not read
            a = np.where(ok, p * sc, np.nan).reshape(N, m)
        good = _regular_rows(a, seen[0], e)
        return {tuple(float(t) for t in X[:, k]): bool(good[k]) for k in range(N)}

    def _side_check(self, f, which):
        """The conormal flux of f on the sides (``"flux"``) or its trace (``"trace"``), read against its rounding: None, or
        (value, margin, label of the side) where it is not 0 (internal).

        Flux: at a node of a side normal to eᵢ, p Σⱼ cᵢⱼ ∂ⱼf is 0 only if the rounding of this very contraction
        explains it (the traced bounds of ∂f and c at the node, and 64u of the largest contraction of the same
        direction in the box): no other direction enters. Trace: f is read only where the form has one
        (:meth:`_has_trace`)."""
        with _scope.quiet():
            return self._side_check_impl(f, which)

    def _side_check_impl(self, f, which):
        cf = _Calls(f)
        inner = []
        for x, C, p in self._geometry(self._r2[0]):
            inner.append((_value_nd(cf, x), None, C, p) if which == "trace" else (0.0, _grad(cf, x)[1], C, p))
        faces = []
        for i, sgn, X, _ in self._s1:
            for x, C, p in self._geometry(X):
                v, g = (_value_nd(cf, x), None) if which == "trace" else (0.0, _grad(cf, x)[1])
                faces.append((i, sgn, x, v, g, C, p))
        cfloor = _ND_ROUND * np.max([np.abs(t[2]) for t in inner] + [np.abs(t[5]) for t in faces], axis=0)
        L = np.array([hi - lo for lo, hi in self._bx])
        worst = None
        with np.errstate(all="ignore"):
            if which == "trace":
                size = max([abs(t[0]) for t in inner] + [abs(t[3]) for t in faces])
            else:
                S = np.max([p * (np.abs(C) @ np.abs(g)) for _, g, C, p in inner]
                           + [p * (np.abs(C) @ np.abs(g)) for _, _, _, _, g, C, p in faces], axis=0)
                var = max([float(np.max(L * np.abs(t[1]))) for t in inner]
                          + [float(np.max(L * np.abs(t[4]))) for t in faces])
            for i, sgn, x, v, g, C, p in faces:
                if which == "trace":
                    if v == 0.0 or (worst is not None and abs(v) <= worst[0]):
                        continue
                    t = _rnd.trace(f, _rnd.inputs(x), 1)
                    F, tol = abs(v), _SAFE * (_ND_ROUND * size if t is None else t[0].e) + _ND_ROUND * size
                    if F <= tol or not self._has_trace(i, sgn, x, C, p, cfloor):
                        continue
                else:
                    F = abs(p * float(C[i] @ g))
                    if F == 0.0:
                        continue
                    t = _rnd.trace(f, _rnd.inputs(x), 1)
                    if t is None or not np.all(np.isfinite(t[0].eg)):
                        eg = _ND_ROUND * (np.abs(g) + var / L)
                    else:
                        eg = t[0].eg
                    ec = self._c_rounding(x, cfloor)[i]
                    N = p * float(np.sum(np.abs(C[i]) * eg + ec * np.abs(g) + 4.0 * _U * np.abs(C[i] * g)))
                    tol = _SAFE * N + _ND_ROUND * float(S[i])
                if not F <= tol and (worst is None or F > worst[0]):       # a tolerance that is not a number refutes
                    worst = (F, tol, f"x{i} = {self._bx[i][0 if sgn < 0 else 1]!r}")
        return worst

    @_scope.entry
    def bias(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        """Af(x) for f in the domain of the generator. In dimension ≥ 2 the membership is not checked at the nodes:
        ``assume_in_domain=True`` declares it, and is required. Whatever the declaration, a refutation at the nodes of
        the sides raises :class:`~errorcalculus.BoundaryError`: for the reflecting closure, a conormal flux p nᵀc∇f
        that is not 0 (the normal derivative alone is not the condition: with c = [[1, ρ], [ρ, 1]] on the square,
        cos(πy) has ∂ₙf = 0 and the flux ±ρπ sin(πy) on the vertical sides); for the minimal closure, a trace of f that
        is not 0. Then Af(x) = :meth:`local_bias`."""
        with _scope.reading():
            return self._bias_impl(f, at=at, kinks=kinks, assume_in_domain=assume_in_domain)

    def _bias_impl(self, f, *, at, kinks=(), assume_in_domain=False) -> float:
        x = self._pt(at, interior=True)
        if not isinstance(assume_in_domain, bool):
            raise InputError("assume_in_domain must be True or False")
        if tuple(kinks):
            raise InputError("kinks are for dimension 1 in this version")
        if self._nul:
            if not assume_in_domain:
                raise BoundaryError("the membership of f in L² (the domain of the null form) is not established: the "
                                    "nodes of a rule do not decide it; assume_in_domain=True declares it (then Af = 0)")
            return 0.0
        try:
            bad = self._side_check(f, "flux" if self._refl else "trace")
        except (ArithmeticError, *_UNDEFINED) as exc:            # f (or ∇f) cannot be read on a side (1/x at x = 0)
            if not assume_in_domain:
                raise BoundaryError(f"the membership of f in the domain of the generator is not established: f cannot "
                                    f"be read at a node of a side ({type(exc).__name__}: {exc}); assume_in_domain=True "
                                    "declares it; local_bias gives the interior expression") from None
            bad = None
        if bad is not None:
            what = ("its conormal flux p nᵀc∇f on the boundary is not 0" if self._refl else
                    "its trace on the boundary is not 0 (the minimal closure)")
            raise BoundaryError(f"f is not in the domain of the generator: {what} ({bad[0]:.3g} at a node of the side "
                                f"{bad[2]}, rounding margin {bad[1]:.3g}); a declaration does not override it; use "
                                "local_bias for the interior expression, or check_generator for the weak form")
        if not assume_in_domain:
            raise BoundaryError(f"the membership of f in the domain of the generator is not established in dimension "
                                f"{self.dim} (the {'conormal flux' if self._refl else 'trace'} vanishes at the nodes "
                                "of the sides, which does not decide it): assume_in_domain=True declares it; "
                                "local_bias gives the interior expression")
        return self._lb(f, x)

    def _checked(self, I, vals, graded):
        """The integral I, "not established" when a layer near a side is not resolved by the rule (internal)."""
        h = vals * self._pn
        with np.errstate(all="ignore"):
            tot = _fsum(np.abs(vals) * self._r1[1])
        area = [tot / math.prod(hi - lo for j, (lo, hi) in enumerate(self._bx) if j != i) for i in range(self.dim)]
        msg = _unresolved(self._lines, h, area, [g * p for g, p in zip(graded, self._pl)], _QUAD_TOL)
        if not msg:
            return I
        return _dc_replace(I, status="not established", message="; ".join(t for t in (I.message, msg) if t))

    # --- integrals --------------------------------------------------------------------------------------------------
    def energy(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        """ℰ(f, g) = ½ E[∇fᵀ c ∇g] by the tensor rule of the box (composite Gauss–Legendre, 4 panels of 8 nodes per
        coordinate), checked with 4 nodes per panel and with a graded rule near the sides. ``method="sampling"`` is not
        available (no sampler of a
        density in dimension ≥ 2); ``nodes`` is fixed; ``budget`` bounds the calls of f."""
        with _scope.quiet():
            return self._energy_impl(f, g, kinks=kinks, nodes=nodes, method=method, budget=budget, seed=seed)

    def _energy_impl(self, f, g=None, *, kinks=(), nodes=None, method="auto", budget=None, seed=None) -> Integral:
        if tuple(kinks):
            raise InputError("kinks are for dimension 1 in this version")
        if method not in ("auto", "quadrature"):
            raise InputError("method must be 'auto' or 'quadrature' for a density in dimension ≥ 2 (no sampler)")
        if nodes is not None or seed is not None:
            raise InputError("nodes and seed are not available for a density in dimension ≥ 2 in this version")
        cf = _Calls(f)
        cg = None if g is None else (cf if g is f else _Calls(g, "g"))
        n = self._r1[0].shape[1] + self._r2[0].shape[1] + sum(t[4].shape[1] for t in self._lines)
        need = n * (2 if g is f else 1)
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, numbers.Integral)
                                   or need > budget):
            raise InputError(f"budget must be an integer of at least {need} (the tensor rule and its checks)")
        vals = []
        for X in (self._r1[0], self._r2[0], *[t[4] for t in self._lines]):
            v = np.empty(X.shape[1])
            for k in range(X.shape[1]):
                x = tuple(float(t) for t in X[:, k])
                gf = _grad(cf, x)[1]
                gg = gf if cg is None else _grad(cg, x, "g")[1]
                v[k] = 0.5 * float(gf @ self._cmat(x) @ gg)
            vals.append(v)
        I = _integral(vals[0], self._r1[1], vals[1], self._r2[1], self._method(),
                      cf.n + (cg.n if cg is not None and cg is not cf else 0), "energy")
        return self._checked(I, vals[0], vals[2:])

    def _method(self):
        n = _ND_PANELS * _ND_NODES
        return (f"tensor composite Gauss–Legendre, {_ND_PANELS} panels of {_ND_NODES} nodes per coordinate "
                f"({n}^{self.dim}), checked with {_ND_NODES // 2}")

    def check_generator(self, f, g, *, kinks=(), nodes=None) -> GeneratorCheck:
        """−ℰ(f, g) = H − B in dimension d ≥ 2: ``energy`` ℰ(f, g), ``interior`` H = E[ℒf·g], ``boundary``
        B = ½∮ p g nᵀc∇f dσ (conormal, outgoing, by Gauss–Legendre on each side), ``gap`` = ℰ + H − B; J = 0 (no
        interior kink in dimension ≥ 2 in this version). Green's formula: the identity holds for smooth f and g,
        whatever the closure; the reflecting generator needs B = 0 for every g (conormal flux 0), the minimal one
        f = 0 on the boundary."""
        with _scope.quiet():
            return self._check_generator_impl(f, g, kinks=kinks, nodes=nodes)

    def _check_generator_impl(self, f, g, *, kinks=(), nodes=None) -> GeneratorCheck:
        if tuple(kinks):
            raise InputError("kinks are for dimension 1 in this version")
        if nodes is not None:
            raise InputError("nodes is not available for a density in dimension ≥ 2 in this version")
        cf, cg = _Calls(f), _Calls(g, "g")
        E = self.energy(f, g)
        his = []
        for X in (self._r1[0], self._r2[0], *[t[4] for t in self._lines]):
            h = np.empty(X.shape[1])
            for k in range(X.shape[1]):
                x = tuple(float(t) for t in X[:, k])
                h[k] = self._lb(cf, x) * _value_nd(cg, x)
            his.append(h)
        Hi = self._checked(_integral(his[0], self._r1[1], his[1], self._r2[1], self._method(), cf.n + cg.n, "E[ℒf·g]"),
                           his[0], his[2:])
        bs = []
        for rules in (self._s1, self._s2):
            parts = []
            for i, sgn, X, V in rules:
                for k in range(X.shape[1]):
                    x = tuple(float(t) for t in X[:, k])
                    _, gf = _grad(cf, x)
                    parts.append(0.5 * sgn * V[k] * _scope.call(self, "density", at=x) * float(self._cmat(x)[i] @ gf)
                                 * _value_nd(cg, x))
            bs.append(_fsum(parts))
        B, B2 = float(bs[0]), float(bs[1])
        b_err = abs(B - B2)
        gap = E.value + Hi.value - B
        scale = max(abs(E.value), abs(Hi.value), abs(B))
        errs = (E.error or 0.0) + (Hi.error or 0.0) + b_err
        if E.status != "checked" or Hi.status != "checked" or b_err > _QUAD_TOL * max(abs(B), 1e-300) + 1e-15 * scale:
            st_ = "not established"
            msg = "; ".join(["an integral is not established"] + sorted({t.message for t in (E, Hi) if t.message}))
        elif abs(gap) <= _GAP_TOL * scale + 4.0 * errs:
            st_, msg = "identity holds", ""
        else:
            st_, msg = "identity fails", ("−ℰ(f, g) ≠ H − B: f or g may not be smooth enough on the box, or the "
                                          "density may vary faster than the rule")
        return GeneratorCheck(E, Hi, B, 0.0, (), float(gap), float(scale), st_, msg)

    def domain(self, f, *, kinks=(), nodes=None):
        with _scope.quiet():
            return self._domain_impl(f, kinks=kinks, nodes=nodes)

    def _domain_impl(self, f, *, kinks=(), nodes=None):
        raise InputError("domain is for dimension 1 in this version: in dimension ≥ 2, bias checks the trace or the "
                         "conormal flux at the nodes of the sides and needs assume_in_domain=True")

    def check_drift(self, drift, *, nodes=None):
        with _scope.quiet():
            return self._check_drift_impl(drift, nodes=nodes)

    def _check_drift_impl(self, drift, *, nodes=None):
        raise InputError("check_drift is for dimension 1 in this version")

    def scaled(self, weight) -> ErrorStructure:
        with _scope.quiet():
            return self._scaled_impl(weight)

    def _scaled_impl(self, weight) -> ErrorStructure:
        w = _number(weight, "weight")
        if not w > 0.0:
            raise InputError("the weight must be positive")
        nw = self._wt * w
        if not (math.isfinite(nw) and nw > 0.0):
            raise InputError(f"the cumulated weight {self._wt!r} × {w!r} is not representable")
        new = _rebuild(type(self), {k: getattr(self, k) for k in ErrorStructure.__slots__ + self.__slots__})
        object.__setattr__(new, "_wt", nw)
        return new

    @property
    def law(self):
        with _scope.quiet():
            return self._law_impl()

    def _law_impl(self):
        raise InputError("the law of a density in dimension ≥ 2 is not a Law of limits in this version (no sampler, "
                         "no MCMC)")

    def sample(self, size, *, seed=None) -> np.ndarray:
        with _scope.quiet():
            return self._sample_impl(size, seed=seed)

    def _sample_impl(self, size, *, seed=None) -> np.ndarray:
        raise InputError("draws of a density in dimension ≥ 2 are not available in this version (no MCMC)")

    def _check_nodes(self):
        return _gl_box(self._bx, 2)[0][:, ::1]

    def _bridge_points(self, at):
        return list(self._pt(at, interior=True))

    def _bridge_full(self, pts, drift=True):
        x = tuple(pts)
        return self._cmat(x), (list(self._avec(x)) if drift else None)

    def _bridge_coefs(self, pts, drift=True):
        C, a = self._bridge_full(pts, drift)
        return [float(C[n, n]) for n in range(self.dim)], (a if drift else [None] * self.dim)

    def _at_of(self, w):
        return tuple(float(t) for t in w)

    def _op_coef(self, w):
        at = self._at_of(w)
        return self._avec(self._pt(at, interior=True)), self._cmat(self._pt(at))


def _value_nd(f, x):
    """f(x) on plain numbers (d arguments) (internal)."""
    v = f(*[float(t) for t in x])
    if isinstance(v, Quantity):
        raise InputError("the function returned a quantity on plain numbers")
    _no_complex(v, "the function")
    try:
        r = np.asarray(v, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("the function must return one real number") from exc
    if r.size != 1:
        raise InputError("the function must return one real number")
    out = float(r.reshape(-1)[0])
    if not math.isfinite(out):
        raise NonFiniteError(f"the function is not finite at {tuple(x)!r}")
    return out


def _box_density(density, gamma, support, log, location, scale, normalize, assume, name):
    """ErrorStructure.from_density in dimension d ≥ 2 (internal)."""
    if not callable(density):
        raise InputError("density must be a callable")
    if location is not None or scale is not None:
        raise InputError("location and scale are for dimension 1")
    if not isinstance(log, bool) or not isinstance(normalize, bool):
        raise InputError("log and normalize must be True or False")
    d = len(support)
    box = _box_arg(support, d)
    if not all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in box):
        raise InputError("a density in dimension ≥ 2 needs a bounded box in this version (unbounded sides come later)")
    asm_in = _assume_arg(assume)
    X1, V1 = _gl_box(box, _ND_NODES)
    X2, V2 = _gl_box(box, _ND_NODES // 2)
    X3, V3 = _gl_box(box, _ND_NODES - 1)
    lines = _side_lines(box)
    lqs = []
    for X in (X1, X2, X3, *[t[4] for t in lines]):
        v = _eval_points(density, X, "density")
        bad = ~np.isfinite(v) if log else ~(np.isfinite(v) & (v > 0.0))
        with np.errstate(all="ignore"):
            lq = v if log else np.log(np.where(bad, 1.0, v))
        if np.any(bad):
            k = int(np.argmax(bad))
            raise StructureError(f"the density must be positive and finite inside the support: at "
                                 f"{tuple(X[:, k])!r} it is {v[k]!r}" + (" (log)" if log else ""))
        lqs.append(lq)
    top = float(max(np.max(v) for v in lqs))
    Z1 = _fsum(V1 * np.exp(lqs[0] - top))
    if not Z1 > 0.0:
        raise StructureError("normalizable: the density is concentrated between the nodes of the rule: not established")
    gapz = abs(Z1 - _fsum(V3 * np.exp(lqs[2] - top))) / Z1        # 7 nodes per panel against 8
    layer = _unresolved(lines, np.exp(lqs[0] - top),
                        [Z1 / math.prod(hi - lo for j, (lo, hi) in enumerate(box) if j != i) for i in range(d)],
                        [np.exp(v - top) for v in lqs[3:]], _ND_MASS_TOL)
    if normalize:
        if not gapz <= 1e-10:
            raise StructureError(f"normalizable: the rule and its check differ by {gapz:.3g} relatively on the mass "
                                 "of the density: not established")
        if layer:
            raise StructureError(f"normalizable: not established: {layer}")
        lz = (top, math.log(Z1))             # kept apart: top + log Z1 would lose log Z1 when top is large
        norm = Assumption("normalized", "checked", "numerical check", float(gapz),
                          "tensor composite Gauss–Legendre, 8 nodes per panel checked with 7 (error: the relative gap "
                          "of the mass), and a graded rule on two normals of each side (a layer inside the box between "
                          "the nodes, or on a part of a side, is not seen)")
    else:
        lz = (0.0, 0.0)
        norm = Assumption("normalized", "declared", "the user (normalize=False)")
    W1 = V1 * np.exp((lqs[0] - lz[0]) - lz[1])
    W2 = V2 * np.exp((lqs[1] - lz[0]) - lz[1])
    Cs = []
    for X in (X1, X2, *[t[4] for t in lines]):
        C = _eval_matrices(gamma, X, d, "gamma")
        if not np.all(np.isfinite(C)):
            raise StructureError("Γ[I] = gamma(x) must be finite inside the support")
        _check_psd(C, X)
        Cs.append(C)
    null = False                                      # Γ ≡ 0 is never concluded from the nodes of a callable
    if not any(np.any(C) for C in Cs):
        _scope.warn("from_density: gamma vanishes at every node of the rules: the integrals do not see the error "
                    "it carries (it is not taken as the null form)", StructureWarning)
    refl = "reflecting_closure" in asm_in
    S = object.__new__(_BoxDensityStructure)
    for k in ErrorStructure.__slots__:
        object.__setattr__(S, k, None)
    for k, v in (("_q", density), ("_islog", log), ("_gam", gamma), ("_bx", box), ("_lz", lz), ("_r1", (X1, W1)),
                 ("_r2", (X2, W2)), ("_s1", _side_rules(box, _ND_NODES)), ("_s2", _side_rules(box, _ND_NODES // 2)),
                 ("_refl", refl), ("_nm", _name_arg(name, "from_density")), ("_wt", 1.0), ("_nul", null),
                 ("_null", null), ("_lines", lines), ("_pn", np.exp((lqs[0] - lz[0]) - lz[1])),
                 ("_pl", [np.exp((v - lz[0]) - lz[1]) for v in lqs[3:]]), ("_tr", {})):
        object.__setattr__(S, k, v)
    tr = [np.einsum("iik->k", C) for C in Cs]
    I = S._checked(_integral(tr[0], W1, tr[1], W2, S._method(), 0, "E[tr c]"), tr[0], tr[2:])
    asm = {
        "normalized": norm,
        "closable": Assumption("closable", "declared", "Bouleau 2003, Example III.23 and Lemma III.24, p. 47–48: "
                               "p > 0 and p cᵢⱼ of class C¹ inside (not shown by a callable)"),
        "identity_energy_finite": Assumption("identity_energy_finite", I.status, "∫ p tr c < ∞ (numerical check)",
                                             I.error, I.message),
    }
    if refl:
        asm["reflecting_closure"] = Assumption("reflecting_closure", "declared", "the user (assume=)", None,
                                               "closure of the C¹ functions up to the boundary, declared")
    else:
        asm["reflecting_closure"] = Assumption(
            "reflecting_closure", "not established", "Bouleau 2003, Example III.25, p. 48", None,
            "the minimal closure (C¹ functions with compact support, H¹₀ on a bounded box) is used; "
            "assume=('reflecting_closure',) declares the reflecting one")
    object.__setattr__(S, "_asm", asm)
    asm["coordinates_in_domain"] = _box_coordinates(S, "coordinates_in_domain" in asm_in)
    return S


def _check_psd(C, X):
    """Each matrix C[:, :, k] symmetric positive semidefinite in its own units: the correlation matrix
    cᵢⱼ/√(cᵢᵢcⱼⱼ) has no eigenvalue below −1e-10, and a zero variance has a zero row (internal)."""
    dg = np.einsum("iik->ik", C)
    if np.any(dg < 0.0):
        k = int(np.argmax(np.any(dg < 0.0, axis=0)))
        raise StructureError(f"Γ[I] = gamma(x) must be positive semidefinite: at {tuple(X[:, k])!r} a diagonal "
                             "entry is negative")
    s = np.sqrt(dg)
    si, sj = s[:, None, :], s[None, :, :]
    eye = np.eye(C.shape[0], dtype=bool)[:, :, None]
    with np.errstate(all="ignore"):
        zero = (si == 0.0) | (sj == 0.0)
        if np.any(zero & (C != 0.0) & ~eye):
            k = int(np.argmax(np.any(zero & (C != 0.0) & ~eye, axis=(0, 1))))
            raise StructureError(f"Γ[I] = gamma(x) must be positive semidefinite: at {tuple(X[:, k])!r} a zero "
                                 "variance has a nonzero covariance")
        # divided before any sum (cᵢⱼ/sᵢ/sⱼ: no intermediate overflow), then symmetrized
        Rn = np.where(zero, 0.0, C / np.where(si == 0.0, 1.0, si) / np.where(sj == 0.0, 1.0, sj))
        if np.any(np.abs(Rn - Rn.transpose(1, 0, 2)) > 1e-12 * np.maximum(1.0, np.abs(Rn))):
            raise StructureError("Γ[I] = gamma(x) must be a symmetric matrix")
        R = np.where(zero & eye, 1.0, 0.5 * Rn + 0.5 * Rn.transpose(1, 0, 2))
    if not np.all(np.isfinite(R)):
        raise StructureError("Γ[I] = gamma(x) must be positive semidefinite: its correlation matrix is not finite")
    lam = np.linalg.eigvalsh(np.moveaxis(R, 2, 0))
    if not np.all(np.isfinite(lam)) or np.min(lam) < -1e-10:
        k = int(np.argmin(np.min(lam, axis=1)))
        raise StructureError(f"Γ[I] = gamma(x) must be positive semidefinite: at {tuple(X[:, k])!r} its correlation "
                             f"matrix has the eigenvalue {float(np.min(lam[k])):.3g}")


def _assume_arg(assume):
    seq = _seq(assume)
    if seq is None or not all(isinstance(a, str) for a in seq):
        raise InputError("assume must be a sequence of names")
    for a in seq:
        if a not in _ND_ASSUME:
            raise InputError(f"assume accepts {', '.join(_ND_ASSUME)}; got {a!r}")
    return tuple(seq)


class _Coordinate:
    """x ↦ x_k (internal)."""

    __slots__ = ("k",)

    def __init__(self, k):
        self.k = k

    def __call__(self, *x):
        return x[self.k]


def _box_coordinates(S, declared):
    src = "dimension ≥ 2: conormal flux at the nodes of the sides (reflecting closure: Bouleau 2003, Example III.6, p. 36)"
    if S._nul:
        return Assumption("coordinates_in_domain", "by construction", "the null form", None,
                          "Γ ≡ 0: the form norm is that of L², every function of L² is in the domain, the generator is 0")
    which = "flux" if S._refl else "trace"
    bad = next((b for b in (S._side_check(_Coordinate(kc), which) for kc in range(S.dim)) if b is not None), None)
    if not S._refl:
        src = "Bouleau 2003, Example III.25, p. 48"
        if bad is not None:
            return Assumption("coordinates_in_domain", "refuted", src, None,
                              f"a coordinate does not vanish on the side {bad[2]}, where the functions of the minimal "
                              "closure have the trace 0 (where p c vanishes on it, as a power below 1 of the distance, "
                              "assumed to hold closer than the distances read): it is not in its domain")
        if declared:
            return Assumption("coordinates_in_domain", "declared", "the user (assume=)", None,
                              "no trace is shown at the nodes of the sides, where p c vanishes; declared")
        return Assumption("coordinates_in_domain", "not established", src, None,
                          "p c vanishes at the nodes of the sides, and no trace is shown there (∫ dt/(p c) along the normal is "
                          "not shown finite): the minimal closure may contain the coordinates; "
                          "assume=('coordinates_in_domain',) declares it")
    if bad is not None:
        return Assumption("coordinates_in_domain", "refuted", src, None,
                          f"the conormal flux p nᵀc eₖ of a coordinate is {bad[0]:.3g} at a node of the side {bad[2]} "
                          f"(rounding margin {bad[1]:.3g}): a coordinate is not in the domain of the reflecting generator")
    if declared:
        return Assumption("coordinates_in_domain", "declared", "the user (assume=)", None,
                          "the conormal flux of the coordinates vanishes at the nodes of the sides; declared")
    return Assumption("coordinates_in_domain", "not established", src, None,
                      "the conormal flux of the coordinates vanishes at the nodes of the sides, which does not decide "
                      "it: assume=('coordinates_in_domain',) declares it")
