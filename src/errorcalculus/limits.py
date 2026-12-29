"""Layer 2: limits. From an error germ to (Γ, A).

**Provisional API, since 0.2.** Its indicators are estimates and numerical
diagnostics, not certified bounds. Until the API review announced for 1.0, a minor version may change exception types
for unsupported combinations, default values, the strings of ``method``, which conditions are notes and which are
warnings, and the thresholds of :func:`check_germ` and of the rejection of an extrapolation; the changelog will say so,
with a migration note. Germs are not picklable in this version. Numerical results are covered by the guarantees
G25–G40; names of functions and of result fields are not expected to change.

A germ is given (a law of the error, or a perturbed simulator); the scale goes to 0; the result is (Γ, A), with a
measured order of convergence.

The germ perturbs a point x into x̃ at a scale s = ε² (the gauge of :func:`~errorcalculus.compare_methods`): for
the additive germ, x̃ = x + s·b + √s·L z. Then, with Δ = F(x̃) − F(x),

    E[Δ]/s → A[F](x)   and   E[Δ²]/s → Γ[F](x)   as s → 0,

the bias (generator) and the error variance of F at x (Bouleau 2003, chap. I, § 2.1, p. 3, and chap. II, p. 26–27,
eq. (10) and (13)). :func:`emergence` computes the two quotients at several scales, by Gauss quadrature of the noise
or by sampling (antithetic pairs, a linear control variate, or plain means, with standard errors), measures the order
of convergence (:func:`fit_order`), extrapolates to s = 0, and returns an indicator of the error of the limit. It also
takes a random simulator F(x, ω) (:class:`RandomFunction`), and a germ given as a black box
(:meth:`Germ.from_sampler`). :func:`check_germ` checks numerically, at a point, the three conditions that this library
asks of an error germ, and tells its regime.

**The method is Bouleau's.** N. Bouleau, *The Mathematics of Errors*, Springer, 2021, section 11.1 "The Bias Simulated
by Clusters", p. 249–251: draw points in a neighbourhood of x, average F(X) − F(x) (and, for Γ, its square), and take
the equivalent as the radius of the neighbourhood goes to 0. Bouleau suggests drawing the points under several laws to
see whether the choice matters (p. 250); section 18.2.1, "The Cluster-Based Simulation Method", p. 406, leaves open
"what distribution to take for the cluster". Here that distribution is an argument (a :class:`Germ`, with its noise a
:class:`Law`); what this module adds is the germ as an argument of a function, the measured order, the extrapolation,
the standard errors and the error indicators. A centred noise of any law gives only the curvature part ½ tr(C ∇²F) of
A, plus the drift of the germ: Γ depends on the noise only through its covariance, A also through its mean at order s,
so that two germs with the same Γ may have different biases (the Ornstein–Uhlenbeck germ :func:`mehler` adds the drift
−x/2). Averaged over a law of x, this is Bouleau 2021, Propositions 10.18–10.20, p. 223–224, for
Y + εZ + √ε T G with ε the scale s: the theoretical bias involves E[Z | Y] and E[T² | Y], the symmetric bias only T.

Averaged over a law of x, the brackets may converge where the limits at a point do not (a graduation; Bouleau 2021,
Theorem 4.1, p. 44): :func:`weak_limits` gives the four biases of φ against a test function χ (theoretical, practical,
symmetric, singular), the energy ℰ[φ, χ] and the weighted variances, after N. Bouleau, *The Mathematics of Errors*,
Springer, 2021, chap. 10, section 10.1, p. 209–216. :func:`finite_form` and :func:`ou_semigroup` give the finite forms ℰ_τ
and the semigroup P_τ of the Ornstein–Uhlenbeck structure on a normal law, and :class:`MehlerGauge` the three
parametrisations of a Mehler coupling (time, quadratic gauge, correlation).

A number is not a proof: a convergent quotient does not show that the limit exists for every function, nor that the
error structure is closable. Nothing here is called ``closable`` or ``is_dirichlet``.
"""

from __future__ import annotations

import math
import numbers
import types
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, fields

import numpy as np

from . import _scope
from ._array import QuantityArray
from ._core import Quantity, _asymmetric, _asymmetry, _symmetrise
from ._real import _check_arguments, has_complex as _has_complex, refuse_complex as _no_complex
from .compare import _fsum, _Inputs, _paired_variance
from .errors import GermError, InputError, LimitWarning, NonFiniteError

__all__ = ["Law", "Germ", "additive", "mehler", "check_germ", "GermReport", "RandomFunction", "emergence",
           "Emergence", "ScaleResult", "fit_order", "OrderFit", "weak_limits", "WeakLimits", "MehlerGauge",
           "finite_form", "FiniteFormResult", "ou_semigroup", "GermError", "LimitWarning"]

_U = 2.0 ** -53                 # unit roundoff of binary64
_MIN_SUB = 2.0 ** -1074         # smallest positive subnormal: the absolute rounding of a result in the subnormal range
_MAX_NODES = 100_000            # largest number of quadrature nodes (tensor product)
_DEFAULT_NODES = 20             # nodes per dimension in dimension 1
_MIN_NODES = 3                  # nodes per dimension at least (degree 5 exact)
_MIN_CHECKED_NODES = 4          # the check with half the nodes needs at least 2 of them
_ORDER_MARGIN = 0.1             # an observed order below that of the expansion by more than this is warned
_LOST_FLOOR = 2.0 ** -26        # increments below this fraction of the largest of their coordinate: not checked for loss
_FLAG_TOL = 1e-12               # tolerance of the computed properties of a discrete law
_COARSE_RULE = 1e-10            # relative gap of mass beyond which Law.nodes of a density law warns (as its normalisation)
_GEOMETRIC_TOL = 1e-9           # relative tolerance on the ratio of geometric scales
_SECOND_SEQUENCE = 0.618        # factor of the second sequence of scales (germs without a declared expansion)
_RELIABLE = 2.0 ** -20          # relative size of an error indicator above which a "constant" sequence is suspect
_ABSURD = 1e3                   # under quadrature, an extrapolation whose spread (its gap to the extrapolations over
                                # fewer scales) exceeds max(this, 3 R*) times the first-order Richardson step at the
                                # smallest scale is rejected and warned (R*: the same ratio for a pure power; _limit_of)
_CHUNK = 1 << 18                # points per vectorised call of func
_MEHLER_DRIFT = 1.0             # Mehler germ: s·(x − m)²/σ² at the largest scale above this is warned (drift beyond noise);
                                # weak_limits: s·E[(X − m)²]/σ², the same number for a law of one point


def _drift_text(q) -> str:
    """q for a message: three digits, or all of them when three would read as the threshold (internal)."""
    t = f"{q:.3g}"
    return t if float(t) != _MEHLER_DRIFT else f"{q:.17g}"


def _drift_note(exc, drift) -> None:
    """Appends to a NonFiniteError raised under a germ of mehler far from the point or the law (its drift check above
    the threshold) that possible cause, in the same exception object; nothing else changes (internal)."""
    if not drift or len(exc.args) != 1 or not isinstance(exc.args[0], str):
        return
    q, s0, kind = drift[0]
    if not np.any(q > _MEHLER_DRIFT):
        return
    qm = float(np.max(q))
    what, formula = (("the point x is", "s·(x − m)²/σ²") if kind == "point" else
                     ("the law of X is", "s·E[(X − m)²]/σ²"))
    hint = s0 / qm
    advice = (f"use largest scales below {hint:.3g}" if 0.0 < hint < math.inf else "use much smaller scales")
    exc.args = (f"{exc.args[0]} (possible cause, not a diagnosis: {what} far from the mean of the Mehler germ, "
                f"{formula} = {_drift_text(qm)} > {_MEHLER_DRIFT:g} at the largest scale {s0:.3g}, so that its drift "
                f"s·(x − m)/2 carries the perturbed points far away; {advice}, or check that mean and std of the germ "
                "describe the model)",)


# ======================================================================================================================
# Laws
# ======================================================================================================================
def _check_dim(dim, name="dim") -> int:
    if isinstance(dim, bool) or not isinstance(dim, numbers.Integral) or dim < 1:
        raise InputError(f"{name} must be a positive integer")
    return int(dim)


def _params(value, dim, name, *, positive=False) -> np.ndarray:
    """A scalar or a vector of length dim, finite (and positive), as a float vector of length dim."""
    _no_complex(value, name)
    try:
        a = np.asarray(value, dtype=float).copy("K")     # a copy: the germs keep it
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a number or a vector of {dim} numbers") from exc
    if a.ndim == 0:
        a = np.full(dim, float(a))
    if a.shape != (dim,):
        raise InputError(f"{name} must be a number or a vector of {dim} numbers, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise InputError(f"{name} must be finite")
    if positive and not np.all(a > 0.0):
        raise InputError(f"{name} must be positive")
    return a


def _rule_1d(kind, p, n):
    """Gauss rule of n nodes for one coordinate, weights normalised to sum 1."""
    if kind == "normal":
        x, w = np.polynomial.hermite_e.hermegauss(n)
        z = p[0] + p[1] * x
    elif kind == "uniform":
        x, w = np.polynomial.legendre.leggauss(n)
        z = 0.5 * (p[0] + p[1]) + 0.5 * (p[1] - p[0]) * x
    elif kind == "exponential":
        with np.errstate(all="ignore"):  # beyond 180 nodes the rule is not finite: refused below
            x, w = np.polynomial.laguerre.laggauss(n)
        z = x - 1.0
    else:  # signs: the law itself, two points
        z, w = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
    if not (np.all(np.isfinite(z)) and np.all(np.isfinite(w))):
        raise InputError(f"the Gauss rule of {n} nodes of this law is not finite in double precision (Gauss–Laguerre: "
                         "at most 180 nodes); use fewer nodes")
    return z, w / w.sum()


class Law:
    """Law of a noise z (of a germ), or of a quantity X: independent coordinates, unless built from points or from a
    sampler.

    Build it with :meth:`normal`, :meth:`uniform`, :meth:`exponential`, :meth:`signs`, :meth:`sigma_points`,
    :meth:`discrete` or :meth:`from_sampler`. ``centred`` (E z = 0), ``symmetric`` (z and −z have the same law) and
    ``reduced`` (Cov z = I) are known by construction, computed for a discrete law (tolerance 1e-12), and declared for
    a sampler. ``nodes(n)`` returns a Gauss rule (tensor product over the coordinates; a discrete law is its own,
    exact, rule) and ``sample(size, rng=...)`` draws values; both put the coordinates first, shape (dim, m).

    Gauss–Hermite at 20 nodes reaches z = ±7.6 and Gauss–Laguerre z = 65.5: at a scale s the germ moves x by √s times
    that, which may leave the domain of F (log or √ near 0). If the domain of F is bounded, E F(x̃) does not exist for a
    normal noise, and the quadrature returns an asymptotic expansion.
    """

    __slots__ = ("_dim", "_kind", "_coords", "_points", "_weights", "_sampler", "_centred", "_symmetric", "_reduced")

    def __init__(self, *args, **kwargs):
        raise TypeError("build a Law with Law.normal, Law.uniform, Law.exponential, Law.signs, Law.sigma_points, "
                        "Law.discrete or Law.from_sampler")

    @classmethod
    def _make(cls, dim, kind, *, coords=None, points=None, weights=None, sampler=None, centred, symmetric, reduced):
        self = object.__new__(cls)
        for a in (points, weights):
            if a is not None:
                a.setflags(write=False)
        object.__setattr__(self, "_dim", dim)
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_coords", coords)
        object.__setattr__(self, "_points", points)
        object.__setattr__(self, "_weights", weights)
        object.__setattr__(self, "_sampler", sampler)
        object.__setattr__(self, "_centred", bool(centred))
        object.__setattr__(self, "_symmetric", bool(symmetric))
        object.__setattr__(self, "_reduced", bool(reduced))
        return self

    def __setattr__(self, name, value):
        raise AttributeError("a Law is immutable")

    def __delattr__(self, name):
        raise AttributeError("a Law is immutable")

    def __reduce__(self):
        return (_rebuild_law, (self._dim, self._kind, self._coords, self._points, self._weights, self._sampler,
                               self._centred, self._symmetric, self._reduced))

    # --- properties -----------------------------------------------------------------------------------------------
    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return self._dim

    @property
    def centred(self) -> bool:
        """E z = 0."""
        return self._centred

    @property
    def symmetric(self) -> bool:
        """z and −z have the same law."""
        return self._symmetric

    @property
    def reduced(self) -> bool:
        """Cov z = I."""
        return self._reduced

    @property
    def has_quadrature(self) -> bool:
        """True unless the law is given by a sampler."""
        return self._kind != "sampler"

    @property
    def is_discrete(self) -> bool:
        """True if the law has finitely many points (``signs``, ``sigma_points``, ``discrete``): its rule is exact."""
        return self._kind in ("discrete", "signs")

    def __repr__(self) -> str:
        flags = ", ".join(n for n in ("centred", "symmetric", "reduced") if getattr(self, n))
        kind = self._kind
        if kind == "discrete" and self._is_sigma_points():
            kind = "sigma_points"
        return f"Law({kind}, dim={self._dim}{', ' + flags if flags else ''})"

    def _is_sigma_points(self) -> bool:
        d = self._dim
        P = math.sqrt(d) * np.hstack([np.eye(d), -np.eye(d)])
        return (self._points.shape == P.shape and bool(np.array_equal(self._points, P))
                and bool(np.all(self._weights == 1.0 / (2 * d))))

    # --- constructors ---------------------------------------------------------------------------------------------
    @classmethod
    def normal(cls, *, dim=1, mean=0.0, std=1.0) -> Law:
        """Independent normal coordinates N(mean, std²)."""
        dim = _check_dim(dim)
        m = _params(mean, dim, "mean")
        sd = _params(std, dim, "std", positive=True)
        coords = tuple(("normal", (float(a), float(b))) for a, b in zip(m, sd))
        centred = bool(np.all(m == 0.0))
        return cls._make(dim, "normal", coords=coords, centred=centred, symmetric=centred,
                         reduced=bool(np.all(sd == 1.0)))

    @classmethod
    def uniform(cls, *, dim=1, low=None, high=None) -> Law:
        """Independent uniform coordinates on [low, high]; by default [−√3, √3], centred and reduced."""
        dim = _check_dim(dim)
        if (low is None) != (high is None):
            raise InputError("give both low and high, or neither (the default is [−√3, √3])")
        r = math.sqrt(3.0)
        lo = _params(-r if low is None else low, dim, "low")
        hi = _params(r if high is None else high, dim, "high")
        if not np.all(hi > lo):
            raise InputError("high must be larger than low")
        coords = tuple(("uniform", (float(a), float(b))) for a, b in zip(lo, hi))
        var = (hi - lo) ** 2 / 12.0
        centred = bool(np.all(np.abs(lo + hi) <= _FLAG_TOL * (hi - lo)))
        return cls._make(dim, "uniform", coords=coords, centred=centred, symmetric=bool(np.all(lo == -hi)),
                         reduced=bool(np.all(np.abs(var - 1.0) <= _FLAG_TOL)))

    @classmethod
    def exponential(cls, *, dim=1) -> Law:
        """Independent coordinates u − 1, u ~ Exp(1): centred, reduced, asymmetric (third moment 2)."""
        dim = _check_dim(dim)
        coords = tuple(("exponential", ()) for _ in range(dim))
        return cls._make(dim, "exponential", coords=coords, centred=True, symmetric=False, reduced=True)

    @classmethod
    def signs(cls, *, dim=1) -> Law:
        """Independent coordinates ±1 with probability ½ (2^dim points)."""
        dim = _check_dim(dim)
        coords = tuple(("signs", ()) for _ in range(dim))
        return cls._make(dim, "signs", coords=coords, centred=True, symmetric=True, reduced=True)

    @classmethod
    def sigma_points(cls, *, dim) -> Law:
        """The 2·dim points ±√dim·e_j, of weight 1/(2·dim): centred, reduced, symmetric."""
        dim = _check_dim(dim)
        P = math.sqrt(dim) * np.hstack([np.eye(dim), -np.eye(dim)])
        return cls._make(dim, "discrete", points=P, weights=np.full(2 * dim, 1.0 / (2 * dim)), centred=True,
                         symmetric=True, reduced=True)

    @classmethod
    def discrete(cls, points, *, weights) -> Law:
        """The law of finitely many points: ``points`` of shape (dim, m) (or (m,) in dimension 1), ``weights`` ≥ 0 of
        sum 1; points of weight 0 are dropped. Its properties are computed, with tolerance 1e-12 relative to the
        identity (``reduced``: each entry Cov(zᵢ, zⱼ) of Cov z = I within 1e-12·rᵢrⱼ; ``centred``: each E zᵢ = 0
        within 1e-12·rᵢ; rᵢ = max(1, √E zᵢ²), coordinate by coordinate)."""
        _no_complex(points, "points")
        _no_complex(weights, "weights")
        try:
            P = np.array(points, dtype=float)
            w = np.array(weights, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputError("points and weights must be arrays of numbers") from exc
        if P.ndim == 1:
            P = P[None, :]
        if P.ndim != 2 or P.shape[1] == 0:
            raise InputError("points must have shape (dim, m), or (m,) in dimension 1, with m ≥ 1")
        if w.shape != (P.shape[1],):
            raise InputError(f"weights must have shape ({P.shape[1]},), one per point")
        if not (np.all(np.isfinite(P)) and np.all(np.isfinite(w))):
            raise InputError("points and weights must be finite")
        if np.any(w < 0.0) or abs(math.fsum(w) - 1.0) > _FLAG_TOL:
            raise InputError("weights must be non-negative and sum to 1")
        keep = w > 0.0
        P, w = np.ascontiguousarray(P[:, keep]), w[keep].copy()
        scale = max(float(np.max(np.abs(P))), 1.0)
        mean = np.array([math.fsum(w * row) for row in P])
        # tolerances coordinate by coordinate (entry by entry for the covariance)
        r2 = np.sqrt(np.maximum(1.0, np.array([math.fsum(w * row * row) for row in P])))
        centred = bool(np.all(np.abs(mean) <= _FLAG_TOL * r2))
        C = (P - mean[:, None]) * w @ (P - mean[:, None]).T
        reduced = bool(np.all(np.abs(C - np.eye(P.shape[0])) <= _FLAG_TOL * np.outer(r2, r2)))
        return cls._make(P.shape[0], "discrete", points=P, weights=w, centred=centred,
                         symmetric=_is_symmetric(P, w, scale), reduced=reduced)

    @classmethod
    def from_sampler(cls, sampler, *, dim=1, centred=False, symmetric=False, reduced=False) -> Law:
        """A law given by ``sampler(rng, shape) -> z``, shape (dim, size); its properties are declared, not computed.
        It has no quadrature rule."""
        if not callable(sampler):
            raise InputError("sampler must be a callable (rng, shape) -> z")
        dim = _check_dim(dim)
        for name, v in (("centred", centred), ("symmetric", symmetric), ("reduced", reduced)):
            if not isinstance(v, bool):
                raise InputError(f"{name} must be True or False")
        return cls._make(dim, "sampler", sampler=sampler, centred=centred, symmetric=symmetric, reduced=reduced)

    @classmethod
    def from_density(cls, density, *, support, log=False, location=None, scale=None, normalize=True) -> Law:
        """The law of dimension 1 with the density ``density`` (≥ 0, up to a constant: it is normalised) on the
        interval ``support`` = (low, high), bounds possibly infinite; with ``log=True``, ``density`` gives log p (up to
        an additive constant), which avoids underflows. ``density`` takes an array of floats (or a float). Its rule
        (``nodes``) is a double exponential rule, of about ``n`` intervals for ``nodes(n)`` (nodes where the density
        vanishes in floating point are dropped), and its draws come from the inversion of the distribution function,
        computed by quadrature (``sample``). ``location`` and ``scale`` say where the mass is on an infinite support
        (defaults: 0 and 1 on ℝ, the finite end and 1 on a half-line). ``centred``, ``symmetric`` and ``reduced`` are
        computed by quadrature (tolerance 1e-10; ``symmetric`` compares the density at x and −x at the nodes); a
        moment that the rule does not establish (a heavy tail: E|X| or E[X²] infinite or not resolved) leaves
        ``centred`` or ``reduced`` False.
        A density whose mass the rule cannot establish (not integrable, or not where the rule looks) raises
        :class:`~errorcalculus.InputError`; ``normalize=False`` takes the density as normalised (declared)."""
        from ._densities import build
        law = build(density, support, log, location, scale, normalize, InputError)
        return cls._from_internal(law, density=(density, log))

    @classmethod
    def _from_internal(cls, law, density=None) -> Law:
        """A Law of dimension 1 that carries an internal law of the structures (rule, draws), and the function and
        flag of the density when it was given by the user (internal)."""
        m1, var, x = law.moments()
        r = max(1.0, math.sqrt(var + m1 * m1))
        centred = abs(m1) <= 1e-10 * r
        reduced = abs(var - 1.0) <= 1e-10
        symmetric = False
        if law.low == -law.high:
            with np.errstate(all="ignore"):
                a, b = law.log_density(x), law.log_density(-x)
            symmetric = bool(np.all((a == b) | (np.abs(a - b) <= 1e-12 * np.maximum(1.0, np.abs(a)))))
        return cls._make(1, "density", coords=(("density", (law, density)),), centred=centred, symmetric=symmetric,
                         reduced=reduced)

    # --- rules and draws ------------------------------------------------------------------------------------------
    def nodes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Nodes (dim, m) and weights (m,), of sum 1: the Gauss rule of n nodes per coordinate (Hermite, Legendre,
        Laguerre), tensor product over the coordinates; a discrete law returns its own points (n is ignored); a law
        with a density (:meth:`from_density`), its double exponential rule of n intervals on each piece of its support
        (one piece, or two when the support is split at ``location``; the nodes of negligible weight are dropped, so
        that a piece keeps at most n + 1 of them, often about n/2), renormalised to a sum of 1.

        A law with a density has a reference rule of ``k`` intervals (64 to 1024: the number its normalisation
        needed when it was checked at construction; the first one tried when the normalisation is declared). A rule of fewer intervals can be too coarse for the density: the mass it finds before
        renormalisation is then not that of the checked rule, and the expectations taken with it can be wrong by much
        more (on [−π, π] with the density e^{cos t}, ``nodes(4)`` puts a weight of 1 − 2·10⁻¹³ at 0). When the two
        masses differ by more than 1e-10 relatively, a :class:`~errorcalculus.LimitWarning` says so; the nodes and
        weights are those of the rule asked."""
        x, w = self._nodes(n)
        chk = self._coarse(n)
        if chk is not None and not chk[0] <= _COARSE_RULE:
            gap, k, ref = chk
            _scope.warn(f"Law.nodes: the double exponential rule of {k} intervals ({w.size} nodes) is too coarse for "
                        f"this density: its mass before renormalisation differs by {gap:.2g} relatively from that of "
                        f"its reference rule of {ref} intervals, and the expectations taken with it may be wrong by "
                        f"more than that gap; use nodes({ref}) or more", LimitWarning)
        return x, w

    def _package_nodes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """The rule of the law for a computation of the package: :meth:`nodes` as it resolves when a subclass or the
        instance redefines it (its result is unchanged; it may warn), otherwise the rule without the check of a
        coarse rule, which a computation that takes a rule of its own choice does not report (internal)."""
        bound = self.nodes                                # resolved once: a property is read once per rule taken
        if self._is_native(bound):
            return self._nodes(n)
        return bound(n)

    def _native(self) -> bool:
        """Whether :meth:`nodes` resolves to the method of this class bound to this very law (internal)."""
        return self._is_native(self.nodes)

    def _is_native(self, bound) -> bool:
        """Whether ``bound``, the resolved :meth:`nodes`, is the method of this class bound to this very law
        (internal)."""
        return type(bound) is types.MethodType and bound.__func__ is Law.nodes and bound.__self__ is self

    def _coarse(self, n, resolved=False):
        """(gap, k, ref) of the check of a coarse rule for the rule of n intervals of a law with a density, None when
        there is nothing to check (n ≥ ref, no density). With ``resolved`` (the source of an image), None also when
        :meth:`nodes` is redefined: the rule it gives is not the native one (internal)."""
        if resolved and not self._native():
            return None
        if self._kind != "density":
            return None
        law = self._coords[0][1][0]
        up = getattr(law, "coarse", None)
        if up is not None:                                # the law of an image: the rule of its source
            return up(n)
        k, ref = int(n), int(getattr(law, "default_nodes", 0))
        if not k < ref:
            return None
        mass, checked = law.rule(k, mass=True)[2], law.rule(ref, mass=True)[2]
        return abs(mass - checked) / checked, k, ref

    def _nodes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """The rule of :meth:`nodes`, without the check of a coarse rule of a law with a density (internal)."""
        if self._kind == "sampler":
            raise InputError("a law given by a sampler has no quadrature rule")
        if self._kind == "discrete":
            return self._points.copy(), self._weights.copy()
        if self._kind == "density":
            if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 2:
                raise InputError("the number of intervals must be an integer of at least 2")
            x, w = self._coords[0][1][0].rule(int(n))
            return x[None, :], w
        if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 1:
            raise InputError("the number of nodes must be a positive integer")
        rules = [_rule_1d(kind, p, int(n)) for kind, p in self._coords]
        size = math.prod(len(z) for z, _ in rules)
        if size > _MAX_NODES:
            raise InputError(f"{size} nodes in the tensor product (at most {_MAX_NODES}): use fewer nodes per "
                             "coordinate")
        grids = np.meshgrid(*[z for z, _ in rules], indexing="ij")
        wgrids = np.meshgrid(*[w for _, w in rules], indexing="ij")
        Z = np.stack([g.ravel() for g in grids])
        W = np.prod(np.stack([g.ravel() for g in wgrids]), axis=0)
        return Z, W

    def sample(self, size: int, *, rng) -> np.ndarray:
        """``size`` independent draws, shape (dim, size). ``rng``: a numpy Generator, or a seed."""
        if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 1:
            raise InputError("size must be a positive integer")
        size = int(size)
        rng = np.random.default_rng(rng)
        if self._kind == "sampler":
            z = _no_complex(self._sampler(rng, (self._dim, size)), "the sampler", GermError)
            try:
                z = np.asarray(z, dtype=float).copy("K")  # a copy: the sampler may return the same array at each call
            except (TypeError, ValueError) as exc:
                raise GermError("the sampler must return real numbers") from exc
            if z.shape != (self._dim, size) or not np.all(np.isfinite(z)):
                raise GermError(f"the sampler must return finite values of shape {(self._dim, size)}")
            return z
        if self._kind == "discrete":
            idx = rng.choice(self._weights.size, size=size, p=self._weights / self._weights.sum())
            return self._points[:, idx].copy()
        if self._kind == "density":
            return np.asarray(self._coords[0][1][0].sample(rng, size), dtype=float)[None, :]
        out = np.empty((self._dim, size))
        for i, (kind, p) in enumerate(self._coords):
            if kind == "normal":
                out[i] = p[0] + p[1] * rng.standard_normal(size)
            elif kind == "uniform":
                out[i] = rng.uniform(p[0], p[1], size)
            elif kind == "exponential":
                out[i] = rng.exponential(size=size) - 1.0
            else:
                out[i] = 2.0 * rng.integers(0, 2, size) - 1.0
        return out


def _rebuild_law(dim, kind, coords, points, weights, sampler, centred, symmetric, reduced):
    return Law._make(dim, kind, coords=coords, points=points, weights=weights, sampler=sampler, centred=centred,
                     symmetric=symmetric, reduced=reduced)


def _is_symmetric(P, w, scale) -> bool:
    """True if the law of the points P (dim, m) with weights w is that of −z (equal points merged first)."""
    U, inv = np.unique(P, axis=1, return_inverse=True)
    wu = np.zeros(U.shape[1])
    np.add.at(wu, np.ravel(inv), w)
    keep = wu > 0.0
    U, wu = U[:, keep], wu[keep]
    tol = _FLAG_TOL * scale
    for j in range(U.shape[1]):
        k = np.argmin(np.max(np.abs(U + U[:, j:j + 1]), axis=0))
        if np.max(np.abs(U[:, k] + U[:, j])) > tol or abs(wu[k] - wu[j]) > _FLAG_TOL:
            return False
    return True


# ======================================================================================================================
# Germs
# ======================================================================================================================
_EXPANSIONS = ("scale", "sqrt", None)


class Germ:
    """An error germ: how a point x is perturbed into x̃ at the scale s.

    ``perturb(x, z, scale)`` receives x of shape (N,) if ``dim == 1``, (dim, N) otherwise, the noise z of shape
    (noise.dim, N) (or (N,) if noise.dim == 1), the axis of the points last, and a number ``scale``; it returns x̃, of
    the shape of x. The noise is a :class:`Law`, independent of x and of s: that is what allows quadrature (and, by
    sampling, the same draws at every scale). A germ without noise is written ``noise=None`` (explicitly) and its
    callable is then ``perturb(x, scale)``; for example the graduation of step a, with s = a²/12:
    ``Germ(lambda x, s: np.sqrt(12*s) * np.round(x / np.sqrt(12*s)), noise=None)``.

    ``expansion`` declares in which powers the moments divided by s expand for a smooth F: ``"scale"`` (1, s, s², …),
    ``"sqrt"`` (1, √s, s, …), or ``None`` (unknown: no extrapolation, and a second sequence of scales checks that the
    limit is the same). The factories :func:`additive` and :func:`mehler` set it.

    Germs are not picklable in this version (those of the factories, of :meth:`from_inputs` and of
    :meth:`from_sampler` hold closures, even with numerical parameters or a sampler defined at module level): for
    separate processes, pass the parameters and the seed, and rebuild the germ in each process. That laws and results
    pickle does not mean that germs do. The germs of :meth:`errorcalculus.structures.ErrorStructure.germ` pickle (their
    parts are classes defined at module level).
    """

    def __init__(self, perturb, *, noise, dim: int = 1, expansion=None, name: str | None = None) -> None:
        if not callable(perturb):
            raise InputError("perturb must be a callable")
        if noise is not None and not isinstance(noise, Law):
            raise InputError("noise must be a Law, or None for a germ without noise")
        if expansion not in _EXPANSIONS:
            raise InputError("expansion must be 'scale', 'sqrt' or None")
        if name is not None and not isinstance(name, str):
            raise InputError("name must be a string")
        self._perturb = perturb
        self._noise = noise
        self._dim = _check_dim(dim)
        self._expansion = expansion
        self._name = name
        self._inputs = None          # _Inputs, for a germ built by from_inputs
        # for the germs of the factories, x̃ = x + D: the increment D, of shape (dim, N), as increment(x, z, s), or
        # increment(x, s) without noise; emergence compares it with x̃ − x to detect increments lost in the addition
        self._increment = None
        self._sampler = None         # sampler(rng, x, scale) -> x̃, for a germ built by from_sampler (a black box)
        self._mehler = None          # (mean, std), arrays of shape (dim,), for a germ built by mehler

    def _perturb_and_increment(self, X, z, s):
        """x̃ and, for a germ of the factories, its increment D (None otherwise), from one evaluation of D."""
        if self._increment is None:
            # a copy: perturb may write in x, and x − x̃ would then be lost (z is the caller's: a new array, or a copy)
            return self._perturbed(np.array(X, dtype=float), z, s), None
        X = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            D = self._increment(X, s) if self._noise is None else self._increment(X, np.asarray(z, dtype=float), s)
            Xt = (X.reshape(D.shape[0], -1) + D).reshape(X.shape)
        return Xt, D

    @property
    def noise(self) -> Law | None:
        """The law of the noise, or None."""
        return self._noise

    @property
    def dim(self) -> int:
        """Dimension of x."""
        return self._dim

    @property
    def expansion(self) -> str | None:
        """``"scale"``, ``"sqrt"`` or None (see the class)."""
        return self._expansion

    @property
    def name(self) -> str | None:
        return self._name

    def __repr__(self) -> str:
        if self._sampler is not None:
            return f"Germ({self._name or 'sampler'}, dim={self._dim}, black box, expansion={self._expansion!r})"
        return (f"Germ({self._name or 'user'}, dim={self._dim}, noise={self._noise!r}, "
                f"expansion={self._expansion!r})")

    @classmethod
    def from_sampler(cls, sampler, *, dim=1, name=None) -> Germ:
        """A germ given as a black box, ``sampler(rng, x, scale) -> x̃``: it receives a numpy Generator, N points x
        (shape (N,) if dim == 1, (dim, N) otherwise) and a number ``scale``, and returns N perturbed points, one per
        draw. This is the entry of the couplings that are not "x plus a noise": for example the empirical
        approximation of Glivenko–Cantelli, Y = Bin(n, y)/n with s = 1/n (Bouleau 2021, section 10.2, p. 221–222).

        Such a germ loses what the separation of the noise allows: no quadrature, no antithetic pairs, no control
        variate (:func:`emergence` samples it by plain means, and the standard error of the bias then grows as
        1/√s). The sampler receives a generator of the same seed at every scale, but nothing makes its draws the same
        across scales. Its expansion is unknown: no extrapolation, and a second sequence of scales checks the limit.
        The germ is not picklable, even with a sampler defined at module level (see :class:`Germ`).
        """
        if not callable(sampler):
            raise InputError("sampler must be a callable (rng, x, scale) -> x̃")

        def perturb(x, s):           # never called: perturb() refuses a black box first
            raise GermError("a germ given by a sampler draws its own noise")

        g = cls(perturb, noise=None, dim=dim, expansion=None, name=name)
        g._sampler = sampler
        return g

    def _draw(self, X, s, seed):
        """x̃ = sampler(rng, X, s) for a black box, rng a generator of the given seed (or SeedSequence)."""
        rng = np.random.default_rng(seed)
        with np.errstate(all="ignore"):
            out = self._sampler(rng, X.copy(), s)       # a copy: the sampler may modify x in place
        _no_complex(out, "the sampler", GermError)
        try:
            out = np.asarray(out, dtype=float).copy("K")  # a copy: the sampler may return the same array at each call
        except (TypeError, ValueError) as exc:
            raise GermError("the sampler must return real numbers") from exc
        if out.shape != X.shape:
            raise GermError(f"the sampler must return the shape of x, {X.shape}, got {out.shape}")
        return out

    @classmethod
    def from_inputs(cls, inputs, *, noise=None) -> Germ:
        """The additive germ x̃ = x + s·b + √s·L z of the inputs of a model: x their values, b their biases (0 in a
        first-order model), L their sharps, z a centred reduced noise on their k sources (normal by default).

        ``inputs`` is a list of arguments, each an input or an array of inputs of one model, as for
        :func:`~errorcalculus.compare_methods`; the function given to :func:`emergence` then receives one argument per
        element of ``inputs``, as numbers or arrays with the axis of the points last, and ``at`` is not given. The germ
        is not picklable (see :class:`Germ`).
        """
        inp = _Inputs(inputs)
        n, k = inp.n, inp.k
        b = inp.b.copy()
        has_b = bool(np.any(b != 0.0))
        if k == 0:
            if noise is not None:
                raise GermError("these inputs carry no error source: the germ is a shift by s·b, without noise")
            increment = None
            if has_b:
                def increment(x, s):
                    X = np.asarray(x, dtype=float)
                    return np.broadcast_to(s * b[:, None], X.reshape(n, -1).shape)

                def perturb(x, s):
                    X = np.asarray(x, dtype=float)
                    return (X.reshape(n, -1) + increment(X, s)).reshape(X.shape)
            else:
                def perturb(x, s):
                    return np.array(x, dtype=float)
            g = cls(perturb, noise=None, dim=n, expansion="scale", name="inputs")
            g._increment = increment
        else:
            noise = Law.normal(dim=k) if noise is None else noise
            _check_noise(noise, k)
            L = inp.L.copy()

            def increment(x, z, s):
                Z = np.asarray(z, dtype=float).reshape(k, -1)
                D = math.sqrt(s) * (L @ Z)
                if has_b:
                    D = s * b[:, None] + D
                return D

            def perturb(x, z, s):
                X = np.asarray(x, dtype=float)
                return (X.reshape(n, -1) + increment(X, z, s)).reshape(X.shape)

            g = cls(perturb, noise=noise, dim=n, expansion="scale" if noise.symmetric else "sqrt", name="inputs")
            g._increment = increment
        g._inputs = inp
        return g

    def perturb(self, x, z, scale) -> np.ndarray:
        """x̃ for the points x and the noise z (None for a germ without noise), at the scale ``scale``."""
        if self._sampler is not None:
            raise GermError("a germ given by a sampler draws its own noise: use sample(x, scale=..., size=..., "
                            "seed=...)")
        # copies: the function of the user may write in its arguments
        X = np.asarray(_no_complex(x, "x"), dtype=float).copy("K")
        s = float(_no_complex(scale, "scale"))
        if self._noise is not None:
            z = np.asarray(_no_complex(z, "z"), dtype=float).copy("K")
        return self._perturbed(X, z, s)

    def _perturbed(self, X, z, s) -> np.ndarray:
        with np.errstate(all="ignore"):
            if self._noise is None:
                if z is not None:
                    raise GermError("this germ has no noise: z must be None")
                out = self._perturb(X, s)
            else:
                out = self._perturb(X, np.asarray(z, dtype=float), s)
        _no_complex(out, "perturb", GermError)
        try:
            out = np.asarray(out, dtype=float).copy("K")  # a copy: perturb may return the same array at each call
        except (TypeError, ValueError) as exc:
            raise GermError("perturb must return real numbers") from exc
        if out.shape != X.shape:
            raise GermError(f"perturb must return the shape of x, {X.shape}, got {out.shape}")
        return out

    def sample(self, x, *, scale, size, seed=None) -> np.ndarray:
        """``size`` perturbed points x̃ of x at the scale ``scale``: shape (size,) if dim == 1, (dim, size) otherwise."""
        if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 1:
            raise InputError("size must be a positive integer")
        X = _replicate(_point(x, self._dim), int(size))
        s = _check_one_scale(scale)
        if self._sampler is not None:
            return self._draw(X, s, seed)
        if self._noise is None:
            return self.perturb(X, None, s)
        z = self._noise.sample(int(size), rng=np.random.default_rng(seed))
        return self.perturb(X, z[0] if self._noise.dim == 1 else z, s)


def _check_noise(noise, k) -> None:
    if not isinstance(noise, Law):
        raise InputError("noise must be a Law")
    if noise.dim != k:
        raise GermError(f"the noise has dimension {noise.dim}, and the germ needs {k} (one per error source)" + (
            f". The dimension of a sampler is declared: Law.from_sampler(..., dim={k})" if not noise.has_quadrature else ""))
    if not noise.centred:
        raise GermError("the noise of an additive germ must be centred (the bias belongs to b, not to the noise)")
    if not noise.reduced:
        raise GermError("the noise of an additive germ must be reduced, Cov z = I (the scale belongs to the sharp)")


def _check_one_scale(scale) -> float:
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise InputError("scale must be a positive number")
    s = float(scale)
    if not (math.isfinite(s) and s > 0.0):
        raise InputError("scale must be positive and finite")
    return s


def _point(at, dim, sampler=False) -> np.ndarray:
    """The point x as a float vector of length dim, that of a germ; ``sampler``: this germ was built by Germ.from_sampler."""
    if isinstance(at, bool) or isinstance(at, (Quantity, QuantityArray)):
        raise InputError("the point must be a number (dimension 1) or a vector of numbers")
    _no_complex(at, "the point")
    try:
        x = np.array(at, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("the point must be a number (dimension 1) or a vector of numbers") from exc
    if dim == 1 and x.ndim == 0:
        x = x.reshape(1)
    if x.shape != (dim,):
        raise InputError(f"the point must be {'a number' if dim == 1 else f'a vector of {dim} numbers'}, got shape "
                         f"{x.shape}" + (f". For a point of {x.size} numbers, give the dimension to the germ: Germ.from_sampler(..., dim={x.size})"
                                         if sampler and x.ndim == 1 and x.size > 1 else ""))
    if not np.all(np.isfinite(x)):
        raise InputError("the point must be finite")
    return x


def _replicate(x, N) -> np.ndarray:
    """N copies of the point x (dim,), in the layout of the germs: (N,) if dim == 1, (dim, N) otherwise."""
    if x.size == 1:
        return np.full(N, x[0])
    return np.repeat(x[:, None], N, axis=1)


def additive(*, std=None, sharp=None, bias=None, noise=None, dim=None, n_sources=None) -> Germ:
    """The additive germ x̃ = x + s·b(x) + √s·L(x) z.

    Give exactly one of ``std`` (the diagonal of L: one source per coordinate) and ``sharp`` (the matrix L, n × k).
    ``bias``, ``std`` and ``sharp`` may be numbers or arrays, or functions of x (the germs a and γ of an error that
    depends on the point); ``bias(x)`` and ``std(x)`` then return the shape of x, and ``sharp(x)`` the shape
    (n, k, N). If ``std`` or ``sharp`` is a function, ``dim`` is required, and ``n_sources`` too for ``sharp``.
    ``noise`` is a centred reduced :class:`Law` of dimension k, normal by default (L carries the scale).

    Limits: Γ[F] = ∇Fᵀ L Lᵀ ∇F and A[F] = ∇F·b + ½ tr(L Lᵀ ∇²F). The moments divided by s expand in powers of s if the
    noise is symmetric, of √s otherwise (``expansion`` is set accordingly). The germ is not picklable, even with
    numerical parameters (see :class:`Germ`).
    """
    if (std is None) == (sharp is None):
        raise InputError("give exactly one of std (diagonal) and sharp (matrix n × k)")
    if dim is not None:
        dim = _check_dim(dim)
    if n_sources is not None:
        n_sources = _check_dim(n_sources, "n_sources")
    fun_std = callable(std)
    fun_sharp = callable(sharp)
    if fun_std or fun_sharp:
        if dim is None:
            raise InputError("dim is required when std or sharp is a function of x")
        n = dim
        if fun_sharp:
            if n_sources is None:
                raise InputError("n_sources is required when sharp is a function of x")
            k = n_sources
        else:
            if n_sources is not None and n_sources != n:
                raise InputError("with std, there is one source per coordinate: n_sources must equal dim")
            k = n
        Lc = None
    elif std is not None:
        _no_complex(std, "std")
        try:
            sd = np.asarray(std, dtype=float).copy("K")
        except (TypeError, ValueError) as exc:
            raise InputError("std must be a number, a vector or a function of x") from exc
        if sd.ndim == 0:
            n = dim if dim is not None else 1
            sd = np.full(n, float(sd))
        elif sd.ndim == 1:
            n = sd.size
        else:
            raise InputError("std must be a number or a vector (the diagonal of L); for a matrix use sharp")
        if dim is not None and dim != n:
            raise InputError(f"std has {n} entries and dim is {dim}")
        if n_sources is not None and n_sources != n:
            raise InputError("with std, there is one source per coordinate: n_sources must equal dim")
        if not (np.all(np.isfinite(sd)) and np.all(sd >= 0.0)):
            raise InputError("std must be finite and non-negative")
        k = n
        Lc = ("diag", sd)
    else:
        _no_complex(sharp, "sharp")
        try:
            Lm = np.asarray(sharp, dtype=float).copy("K")
        except (TypeError, ValueError) as exc:
            raise InputError("sharp must be a matrix n × k or a function of x") from exc
        if Lm.ndim == 0:
            Lm = Lm.reshape(1, 1)
        if Lm.ndim != 2 or Lm.shape[0] == 0 or Lm.shape[1] == 0:
            raise InputError("sharp must be a matrix n × k (for a diagonal, use std)")
        n, k = Lm.shape
        if dim is not None and dim != n:
            raise InputError(f"sharp has {n} rows and dim is {dim}")
        if n_sources is not None and n_sources != k:
            raise InputError(f"sharp has {k} columns and n_sources is {n_sources}")
        if not np.all(np.isfinite(Lm)):
            raise InputError("sharp must be finite")
        Lc = ("matrix", Lm)
    if bias is None:
        bc = None
    elif callable(bias):
        bc = bias
    else:
        bv = _params(bias, n, "bias")
        bc = None if np.all(bv == 0.0) else bv
    noise = Law.normal(dim=k) if noise is None else noise
    _check_noise(noise, k)

    def increment(x, z, s):
        X = np.asarray(x, dtype=float)
        Z = np.asarray(z, dtype=float).reshape(k, -1)
        N = Z.shape[1]
        if Lc is not None and Lc[0] == "diag":
            D = Lc[1][:, None] * Z
        elif Lc is not None:
            D = Lc[1] @ Z
        elif fun_std:
            sd_x = _function_value(std, X, X.shape, "std(x)")
            D = sd_x.reshape(n, N) * Z
        else:
            L_x = _function_value(sharp, X, (n, k, N), "sharp(x)")
            D = np.einsum("ikN,kN->iN", L_x, Z)
        D = math.sqrt(s) * D
        if bc is not None:
            if callable(bc):
                b_x = _function_value(bc, X, X.shape, "bias(x)").reshape(n, N)
            else:
                b_x = bc[:, None]
            D = s * b_x + D
        return D

    def perturb(x, z, s):
        X = np.asarray(x, dtype=float)
        D = increment(X, z, s)
        return (X.reshape(n, D.shape[1]) + D).reshape(X.shape)

    g = Germ(perturb, noise=noise, dim=n, expansion="scale" if noise.symmetric else "sqrt", name="additive")
    g._increment = increment
    return g


def _function_value(f, X, shape, what) -> np.ndarray:
    try:
        r = f(X.copy("K"))                                # a copy: f may write in its argument
        v = None if _has_complex(r) else np.asarray(r, dtype=float).copy("K")
    except (TypeError, ValueError) as exc:
        raise GermError(f"{what} must return real numbers") from exc
    if v is None:
        _no_complex(r, what, GermError)
    if v.shape != tuple(shape):
        raise GermError(f"{what} must return the shape {tuple(shape)}, got {v.shape}")
    return v


def mehler(*, dim=1, mean=0.0, std=1.0, gauge="quadratic") -> Germ:
    """The Ornstein–Uhlenbeck (Mehler) germ x̃ = m + r(x − m) + σ√(1 − r²) z, z normal, which keeps the law N(m, σ²).

    ``gauge="quadratic"``: r = 1 − s/2, so that E(x̃ − x)² = σ² s per coordinate under that law; it requires s < 2.
    ``gauge="time"``: r = e^{−s/2}, s being the time of the semigroup. Both have the same limits,
    Γ[F] = Σ σᵢ² (∂ᵢF)² and A[F] = ½ Σ (σᵢ² ∂ᵢᵢF − (xᵢ − mᵢ) ∂ᵢF) (Bouleau 2003, chap. II, p. 26–27, eq. (10)–(13),
    for the law N(0, 1) in dimension 1; the form above follows by the affine change x ↦ m + σx and by products), since
    the time is s + s²/4 + O(s³) in the quadratic gauge. The moments divided by s expand in powers of s. 1 − r² is
    computed as s(1 − s/4) (quadratic) or −expm1(−s) (time), without passing through r. The germ is not picklable
    (see :class:`Germ`). Far from the mean, the drift s(x − m)/2 dominates the noise σ√s and the moments expand in
    powers of s·(x − m): :func:`emergence` warns when s·(x − m)²/σ² > 1 at its largest scale, and
    :func:`weak_limits` when s·E[(X − m)²]/σ² > 1 over the law of X.
    """
    dim = _check_dim(dim)
    m = _params(mean, dim, "mean")
    sd = _params(std, dim, "std", positive=True)
    if gauge not in ("quadratic", "time"):
        raise InputError("gauge must be 'quadratic' or 'time'")
    noise = Law.normal(dim=dim)

    def increment(x, z, s):
        X = np.asarray(x, dtype=float)
        Z = np.asarray(z, dtype=float).reshape(dim, -1)
        Xr = X.reshape(dim, -1)
        if gauge == "quadratic":
            if not s < 2.0:
                raise GermError(f"the quadratic gauge of the Mehler germ needs a scale below 2 (r = 1 − s/2), got {s}")
            drift = -0.5 * s * (Xr - m[:, None])
            amp = math.sqrt(s * (1.0 - 0.25 * s))
        else:
            drift = math.expm1(-0.5 * s) * (Xr - m[:, None])
            amp = math.sqrt(-math.expm1(-s))
        return drift + amp * sd[:, None] * Z

    def perturb(x, z, s):
        X = np.asarray(x, dtype=float)
        return (X.reshape(dim, -1) + increment(X, z, s)).reshape(X.shape)

    g = Germ(perturb, noise=noise, dim=dim, expansion="scale", name=f"mehler ({gauge} gauge)")
    g._increment = increment
    g._mehler = (m, sd)
    return g


# ======================================================================================================================
# Order of convergence
# ======================================================================================================================
@dataclass(frozen=True, eq=False)
class OrderFit:
    """An order of convergence, in s (order 1 in s = slope 2 in ε).

    ``order`` is None when the data do not resolve it, with the ``reason``: ``"below rounding"``, ``"noise"``,
    ``"sign change"`` or ``"constant"`` (every difference is below the rounding: the values agree at every scale).
    ``local`` holds the order between successive scales (without a limit: between successive differences); an entry
    is nan where that pair is not resolved. ``order_stderr`` is given when a covariance of the values is.
    """

    order: float | None
    order_stderr: float | None
    local: np.ndarray
    resolved: bool
    reason: str

    def __post_init__(self):
        _freeze_fields(self)

    def __reduce__(self):
        return _reduce_frozen(self)


def _freeze_fields(obj) -> None:
    """Make the arrays held by the fields of a result read-only (internal)."""
    for f in fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, np.ndarray):
            v.setflags(write=False)


def _reduce_frozen(obj):
    # rebuilt by its constructor, so that the arrays are read-only again after pickling
    return (_rebuild_frozen, (type(obj), tuple((f.name, getattr(obj, f.name)) for f in fields(obj))))


def _rebuild_frozen(cls, items):
    return cls(**dict(items))


def _vector(v, name) -> np.ndarray:
    _no_complex(v, name)
    try:
        a = np.array(v, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a vector of numbers") from exc
    if a.ndim != 1:
        raise InputError(f"{name} must be a vector of numbers")
    return a


def _check_scales(scales, *, least, geometric) -> np.ndarray:
    s = _vector(scales, "scales")
    if s.size < least:
        raise InputError(f"at least {least} scales are needed")
    if not (np.all(np.isfinite(s)) and np.all(s > 0.0)):
        raise InputError("the scales must be positive and finite")
    if not np.all(s[:-1] > s[1:]):
        raise InputError("the scales must be strictly decreasing")
    if geometric:
        rho = s[:-1] / s[1:]
        if np.max(np.abs(rho / rho[0] - 1.0)) > _GEOMETRIC_TOL:
            raise InputError("the scales must be geometric (a constant ratio between successive scales): the order is "
                             "read from successive differences")
    return s


def fit_order(scales, values, *, limit=None, covariance=None, rounding=None) -> OrderFit:
    """Observed order of convergence of ``values`` (one per scale, scales strictly decreasing), in s.

    With ``limit``: the least-squares slope of log abs(vᵢ − limit) against log sᵢ, over the values that are resolved.
    Without: from the successive differences dᵢ = vᵢ − vᵢ₊₁ (the scales must be geometric, of ratio ρ); the local order
    of a pair of differences is log(dᵢ/dᵢ₊₁)/log ρ, and ``order`` is that of the last resolved pair, the closest to the
    limit (the order is not constant: it reaches its limit only as s → 0).

    A difference (or a gap to the limit) is resolved if it exceeds 4 times its rounding (``rounding``: one indicator
    per value, or a number; 2u times the absolute value of each value is always added, the rounding of the values
    themselves) and 4 standard errors (from ``covariance``, the covariance of the values); if the resolved
    ones change sign, the order is not resolved. ``order_stderr``: delta method on ``covariance``.
    """
    s = _check_scales(scales, least=2 if limit is not None else 3, geometric=limit is None)
    v = _vector(values, "values")
    m = s.size
    if v.shape != (m,):
        raise InputError(f"values must have one entry per scale ({m})")
    if not np.all(np.isfinite(v)):
        raise InputError("values must be finite")
    if rounding is None:
        rnd = np.zeros(m)
    else:
        _no_complex(rounding, "rounding")
        try:
            r0 = np.asarray(rounding, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputError("rounding must be a number or one number per value") from exc
        if r0.ndim == 0:
            r0 = np.full(m, float(r0))
        if r0.shape != (m,):
            raise InputError(f"rounding must be a number or one number per value ({m})")
        rnd = r0.copy()
        if not (np.all(np.isfinite(rnd)) and np.all(rnd >= 0.0)):
            raise InputError("rounding must be finite and non-negative")
    # the values are themselves rounded: twice their unit roundoff (representation, and the last operation)
    rnd = rnd + 2.0 * _U * np.abs(v)
    if covariance is None:
        C = None
    else:
        C = np.array(_no_complex(covariance, "covariance"), dtype=float)
        if C.shape != (m, m) or not np.all(np.isfinite(C)):
            raise InputError(f"covariance must be a finite matrix {m} × {m}")
        if _asymmetric(C):
            raise InputError(f"covariance is not symmetric{_asymmetry(C)[0]}")
        C = _symmetrise(C)
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, numbers.Real) or not math.isfinite(limit):
            raise InputError("limit must be a finite number")
        return _fit_to_limit(s, v, float(limit), rnd, C)
    return _fit_by_differences(s, v, rnd, C)


def _resolved(gaps, rnd, se):
    below = np.abs(gaps) <= 4.0 * rnd
    noisy = np.abs(gaps) <= 4.0 * se
    return ~(below | noisy), below, noisy


def _unresolved(m_local, reason) -> OrderFit:
    return OrderFit(order=None, order_stderr=None, local=np.full(m_local, np.nan), resolved=False, reason=reason)


def _reason(sig, below):
    if not np.any(sig) and np.all(below):
        return "constant"
    bad = ~sig
    return "below rounding" if np.any(below & bad) else "noise"


def _fit_by_differences(s, v, rnd, C) -> OrderFit:
    m = s.size
    d = v[:-1] - v[1:]
    rd = rnd[:-1] + rnd[1:]
    if C is None:
        sd = np.zeros(m - 1)
    else:
        var = np.diag(C)[:-1] + np.diag(C)[1:] - 2.0 * np.diag(C, 1)
        sd = np.sqrt(np.maximum(var, 0.0))
    sig, below, _ = _resolved(d, rd, sd)
    n_local = m - 2
    if not np.any(sig):
        return _unresolved(n_local, _reason(sig, below))
    if len(set(np.sign(d[sig]))) > 1:
        return _unresolved(n_local, "sign change")
    log_rho = math.log(s[0] / s[1])
    local = np.full(n_local, np.nan)
    for i in range(n_local):
        if sig[i] and sig[i + 1]:
            local[i] = math.log(d[i] / d[i + 1]) / log_rho
    ok = np.flatnonzero(np.isfinite(local))
    if ok.size == 0:
        return _unresolved(n_local, _reason(sig, below))
    i = int(ok[-1])
    stderr = None
    if C is not None:
        g = np.zeros(m)
        g[i] += 1.0 / d[i]
        g[i + 1] -= 1.0 / d[i]
        g[i + 1] -= 1.0 / d[i + 1]
        g[i + 2] += 1.0 / d[i + 1]
        g /= log_rho
        stderr = float(math.sqrt(max(float(g @ C @ g), 0.0)))
    return OrderFit(order=float(local[i]), order_stderr=stderr, local=local, resolved=True, reason="")


def _fit_to_limit(s, v, limit, rnd, C) -> OrderFit:
    m = s.size
    e = v - limit
    se = np.zeros(m) if C is None else np.sqrt(np.maximum(np.diag(C), 0.0))
    sig, below, _ = _resolved(e, rnd, se)
    if not np.any(sig):
        return _unresolved(m - 1, _reason(sig, below))
    if len(set(np.sign(e[sig]))) > 1:
        return _unresolved(m - 1, "sign change")
    local = np.full(m - 1, np.nan)
    for i in range(m - 1):
        if sig[i] and sig[i + 1]:
            local[i] = math.log(e[i] / e[i + 1]) / math.log(s[i] / s[i + 1])
    idx = np.flatnonzero(sig)
    if idx.size < 2:
        return _unresolved(m - 1, _reason(sig, below))
    ls = np.log(s[idx])
    le = np.log(np.abs(e[idx]))
    a = (ls - ls.mean()) / np.sum((ls - ls.mean()) ** 2)
    order = float(np.sum(a * le))
    stderr = None
    if C is not None:
        g = np.zeros(m)
        g[idx] = a / e[idx]
        stderr = float(math.sqrt(max(float(g @ C @ g), 0.0)))
    return OrderFit(order=order, order_stderr=stderr, local=local, resolved=True, reason="")


# ======================================================================================================================
# Extrapolation
# ======================================================================================================================
def _lagrange_at_zero(t) -> np.ndarray:
    """Weights wᵢ of the value at 0 of the polynomial through the points tᵢ: Σ wᵢ = 1, Σ wᵢ tᵢ^j = 0 (0 < j < m)."""
    m = t.size
    w = np.ones(m)
    for i in range(m):
        for k in range(m):
            if k != i:
                w[i] *= t[k] / (t[k] - t[i])
    return w


def _extrapolation_weights(s, expansion) -> np.ndarray:
    return _lagrange_at_zero(s if expansion == "scale" else np.sqrt(s))


def _pure_power_ratio(s, expansion) -> float:
    """R*: the ratio spread / first-order step at the smallest scale (as in :func:`_limit_of`) of the pure power
    t^(m−1) on the scales s (t = s or √s, m scales), which the extrapolation through m points reproduces exactly; it
    depends only on the ratios of the scales (internal)."""
    t = s if expansion == "scale" else np.sqrt(s)
    t = t / t[0]
    v = t ** (t.size - 1)
    ext = _fsum(_lagrange_at_zero(t) * v)
    fine = _fsum(_lagrange_at_zero(t[1:]) * v[1:])
    coarse = _fsum(_lagrange_at_zero(t[:-1]) * v[:-1])
    step = abs(v[-2] - v[-1]) / (t[-2] / t[-1] - 1.0)
    return max(abs(ext - fine), abs(ext - coarse)) / step


def _limit_of(name, vals, rnd, quad_gap, C, s, expansion, notes, kept_se, apart=True, warn=None):
    """The limit of the values ``vals`` at the scales ``s``: (extrapolated value or None, retained value, indicator).
    ``rnd``: rounding per value; ``quad_gap``: the quadrature check at the largest scale; ``C``: covariance between
    scales under sampling (None under quadrature). Appends to ``notes`` (and to ``warn``, an absurd extrapolation
    under quadrature) and records the standard error of the retained value in ``kept_se[name]`` (internal)."""
    se = (lambda w: math.sqrt(max(float(w @ C @ w), 0.0))) if C is not None else (lambda w: 0.0)
    last = np.zeros(vals.size)
    last[-1] = 1.0
    rho = float(s[-2]) / float(s[-1])
    if expansion is None:
        # the value at the smallest scale; for a convergence of order p its error is |d|/(ρ^p − 1), which exceeds the
        # last difference |d| when p < log 2/log ρ (0.5 for ρ = 4): then the observed order sets the indicator
        step = abs(vals[-1] - vals[-2])
        o = fit_order(s, vals, rounding=rnd, covariance=C)
        if o.resolved and o.order > 0.0 and rho ** o.order - 1.0 < 1.0:
            step = step / (rho ** o.order - 1.0)
            notes.append(f"{name}: slow convergence, observed order {o.order:.3g} in s: the indicator is the last "
                         f"difference divided by ρ^p − 1 = {rho ** o.order - 1.0:.3g} (the error of the value at the "
                         "smallest scale for a convergence of that order)")
        err = step + rnd[-1] + quad_gap + se(last)
        kept_se[name] = se(last)
        return None, float(vals[-1]), err
    w = _extrapolation_weights(s, expansion)
    ext = _fsum(w * vals)
    # the gap to the extrapolation over all scales but the largest estimates the error of that one; the gap to the
    # extrapolation over all scales but the smallest is t₀/t_{m−1} times it, for any values (t = s or √s:
    # (t₀ − t_{m−1})E = t₀E_fine − t_{m−1}E_coarse, Lagrange), so their max is that gap enlarged by a fixed factor
    # (64 for 4 scales in s, 8 for 4 in √s, 32 for 6 in √s): a margin of safety, measured, not a second
    # independent check; both vanish together when the leading neglected coefficient nearly vanishes
    fine = _fsum(_extrapolation_weights(s[1:], expansion) * vals[1:])
    coarse = _fsum(_extrapolation_weights(s[:-1], expansion) * vals[:-1])
    aw = float(np.sum(np.abs(w)))
    spread = max(abs(ext - fine), abs(ext - coarse))
    err = spread + _fsum(np.abs(w) * rnd) + aw * quad_gap        # the same sum as before, to the bit
    p = 1.0 if expansion == "scale" else 0.5
    if C is None:
        # quadrature: the extrapolation is kept, unless its spread exceeds max(_ABSURD, 3 R*) times the first-order
        # Richardson step at the smallest scale (with its rounding), R* the same ratio for a pure power t^(m−1) on
        # these scales: an empirical criterion of stability, invariant under the set of scales (a remainder that the
        # extrapolation reproduces exactly gives at most R*), and the same as a fixed 10³ on the default scales in s
        # (R* = 195). Typical triggers: terms beyond the degree m − 1 that are not small on these scales, a moment of
        # the germ infinite at the largest ones (which the Gauss rule turns into a huge finite number; the rounding
        # indicators and the gap of the quadrature check at the largest scale are then huge too, and are left out of
        # this comparison), increments lost at the smallest; a last difference small by cancellation may trigger it
        # on an exact extrapolation, which no finite threshold excludes. Measured on 2 000 random exponential
        # polynomials under four germs: ratio at most 4.1, no rejection
        step_fin = abs(vals[-2] - vals[-1]) / (rho ** p - 1.0) + rnd[-1]
        err_fin = step_fin + quad_gap
        threshold = max(_ABSURD, 3.0 * _pure_power_ratio(s, expansion))
        if spread > threshold * step_fin:
            m = vals.size
            var = "s" if expansion == "scale" else "√s"
            msg = (f"{name}: the extrapolation to s = 0 ({ext:.3g}) is rejected by an empirical criterion of "
                   f"stability: it differs from the extrapolations over fewer scales by {spread:.3g}, more than "
                   f"{threshold:.4g} times the first-order Richardson error of the value at the smallest scale "
                   f"({step_fin:.3g}). Possible causes: terms of the expansion beyond degree {m - 1} in {var} that are "
                   "not small on these scales (scales too large for this function, or F flat at x to a high order), a "
                   "moment of the germ infinite at the largest scales, increments of the germ lost at the smallest, "
                   "or a last difference small by cancellation; this does not prove that the expansion is invalid. "
                   "The limit is the value at the smallest scale, with an indicator that also covers the rejected "
                   "extrapolation (given apart): use smaller scales (or centre the point if increments are lost)")
            (warn if warn is not None else notes).append(msg)
            # the rejection changes the value kept, never narrows the indicator: it covers both readings
            last = float(vals[-1])
            return ext, last, max(err_fin, abs(ext - last) + err)
        return ext, ext, err
    # sampling: the extrapolation is kept only if it reduces the estimated error; the value at the smallest scale
    # has the error of a first-order Richardson step, |d|/(ρ^p − 1), plus its rounding and standard error
    err += se(w)
    err_fin = abs(vals[-2] - vals[-1]) / ((s[-2] / s[-1]) ** p - 1.0) + rnd[-1] + se(last)
    if err < err_fin:
        notes.append(f"{name}: the extrapolation to s = 0 is kept (estimated error {err:.3g}, against {err_fin:.3g} "
                     "for the value at the smallest scale)")
        kept_se[name] = se(w)
        return ext, ext, err
    notes.append(f"{name}: the limit is the value at the smallest scale (estimated error {err_fin:.3g}); the "
                 f"extrapolation to s = 0 would not reduce it ({err:.3g})" + (": it is given apart" if apart else ""))
    kept_se[name] = se(last)
    return ext, float(vals[-1]), err_fin


# ======================================================================================================================
# Results
# ======================================================================================================================
@dataclass(frozen=True, eq=False)
class ScaleResult:
    """The estimates at one scale s. The suffix ``_rate`` means "divided by s" (in :class:`~errorcalculus.MethodResult`
    the variance and the bias are at scale s).

    ``bias_rate`` = E[Δ]/s, ``second_moment_rate`` = E[Δ²]/s (the non-centred moment, whose limit is Γ),
    ``variance_rate`` = Var F(x̃)/s (centred, as in ``compare``; it differs from the former by s·bias_rate²),
    ``fourth_rate`` = E[Δ⁴]/s (→ 0 for a local error), ``square_bias_rate`` = (E[F(x̃)²] − F(x)²)/s, the bias of F²;
    Δ = F(x̃) − F(x). ``square_bias_rate − 2·F(x)·bias_rate == second_moment_rate`` at every finite scale (an algebraic
    identity, hence a check of the code, not of the germ; in the limit, Γ[F] = A[F²] − 2F A[F]).

    ``rounding`` bounds, indicatively, the rounding error of ``bias_rate``: u·(M_F + M_x·M_Δ/M_δ)/s, u = 2⁻⁵³, with
    M_F the largest absolute value of F(x̃), M_x that of the coordinates of x, M_Δ that of ΔF and M_δ that of the
    coordinates of x̃ − x (the rounding of F, and that of x̃ passed through F). It counts F as computed with one
    rounding: a function computed through a cancellation (1 − cos t near 0), or composed at points far from 0, can
    have a rounding error larger by orders of magnitude; the warning on the observed order then usually catches the
    consequence. The standard errors are None under quadrature.
    ``samples`` holds every evaluation F(x̃) and ``weights`` the quadrature weights, in the same order (if
    ``keep_samples``); ``noise``, ``reference``, ``plus`` and ``minus`` belong to the sampling estimators.

    Under sampling: the standard errors are those of the means of the independent units (a pair, or a draw), that of
    ``variance_rate`` from 20 batches; ``samples`` holds F(x̃), under pairs the values at +z then at −z, ``plus`` and
    ``minus`` the same two halves, ``noise`` the draws z (shape (k, n)). For a :class:`RandomFunction`, Δ = F(x̃, ω) −
    F(x, ω) with the same ω, ``variance_rate`` is Var Δ/s, ``square_bias_rate`` is None, ``reference`` holds F(x, ω)
    and ``samples`` the evaluations at the first ω (under ``"mean"``, which uses two independent ω per unit, the
    variance and the fourth moment are None).
    """

    scale: float
    bias_rate: float
    second_moment_rate: float
    variance_rate: float | None
    fourth_rate: float | None
    square_bias_rate: float | None
    bias_rate_stderr: float | None
    second_moment_rate_stderr: float | None
    variance_rate_stderr: float | None
    rounding: float
    samples: np.ndarray | None = None
    weights: np.ndarray | None = None
    noise: np.ndarray | None = None
    reference: np.ndarray | None = None
    plus: np.ndarray | None = None
    minus: np.ndarray | None = None

    def __post_init__(self):
        _freeze_fields(self)

    def __reduce__(self):
        return _reduce_frozen(self)


@dataclass(frozen=True, eq=False)
class Emergence:
    """The result of :func:`emergence`: estimates per scale, estimated limits, error indicators and observed orders.

    ``bias`` is the **theoretical** bias A[F](x), the limit of E[Δ]/s seen from x: other biases (practical,
    symmetric) are averaged quantities, and the bias depends on the germ (two germs of the same Γ may differ in A).
    ``gamma`` is the limit of the non-centred second moment E[Δ²]/s. Without a declared expansion each limit is the
    value at the smallest scale (``*_finest``). When the germ declares its expansion, the extrapolation to s = 0
    (``*_extrapolated``) is computed, and it is the limit, except: under quadrature, when it is rejected by the
    empirical criterion of stability (a ``LimitWarning`` says so), and under sampling, when it does not reduce the
    estimated error; the limit is then the value at the smallest scale (``*_finest`` and ``*_extrapolated`` are given
    in either case, and :meth:`table` says which is kept).
    ``gamma_error`` and ``bias_error`` are indicators, not proven bounds: the larger gap between the extrapolation
    over all scales and those over all but the largest or all but the smallest, plus the rounding and the quadrature
    error carried by the weights; without a declared expansion, the gap between the two smallest scales, the rounding,
    the quadrature error and the gap to the smallest scale of a second sequence; after a rejection, an indicator that
    covers both the value kept and the rejected extrapolation. Under sampling they add one standard error of the
    retained value (not a confidence bound: about two times in three it covers the noise alone).

    ``limit_stderrs`` (a read-only mapping, empty under quadrature; keys ``"gamma"`` and ``"bias"`` under sampling)
    gives the standard error of the value retained as each limit: it is conditional on the choice between the value at
    the smallest scale and the extrapolation, does not include the error of discretisation nor that of quadrature, and
    is not a confidence interval after selection.
    """

    value: float
    results: tuple
    gamma: float
    bias: float
    gamma_finest: float
    gamma_extrapolated: float | None
    bias_finest: float
    bias_extrapolated: float | None
    gamma_error: float
    bias_error: float
    gamma_order: OrderFit
    bias_order: OrderFit
    method: str
    n_evaluations: int
    notes: tuple = ()
    _gamma_rounding: tuple = field(default=(), repr=False)
    # under sampling: {"gamma": (covariance between scales, standard error of the limit), "bias": (...)}
    _sampling: dict | None = field(default=None, repr=False)

    @property
    def scales(self) -> np.ndarray:
        return np.array([r.scale for r in self.results])

    @property
    def limit_stderrs(self) -> Mapping:
        """The standard errors of the retained limits under sampling (``"gamma"``, ``"bias"``); empty under
        quadrature."""
        return _FrozenMap({} if self._sampling is None else
                          {name: float(data[1]) for name, data in self._sampling.items()})

    def against(self, *, gamma=None, bias=None) -> dict:
        """Convergence towards known limits (a closed form, or the error calculus of layer 1): the observed order of
        the gap to each target (``gamma_order``, ``bias_order``, :class:`OrderFit`; under sampling, with the
        covariance of the samples between scales) and the gap of the estimated limit (``gamma_gap``, ``bias_gap``);
        under sampling, also that gap in standard errors of the limit (``gamma_z``, ``bias_z``). A key is present only
        for a target given."""
        if gamma is None and bias is None:
            raise InputError("give gamma, bias or both")
        out = {}
        s = self.scales
        for name, target, values, rnd in (
                ("gamma", gamma, [r.second_moment_rate for r in self.results], self._gamma_rounding),
                ("bias", bias, [r.bias_rate for r in self.results], [r.rounding for r in self.results])):
            if target is None:
                continue
            if isinstance(target, bool) or not isinstance(target, numbers.Real) or not math.isfinite(target):
                raise InputError(f"{name} must be a finite number")
            C, se = self._sampling[name] if self._sampling is not None else (None, None)
            out[f"{name}_order"] = fit_order(s, values, limit=float(target), rounding=list(rnd), covariance=C)
            gap = getattr(self, name) - float(target)
            out[f"{name}_gap"] = gap
            if se is not None:
                out[f"{name}_z"] = gap / se if se > 0.0 else (0.0 if gap == 0.0 else math.copysign(math.inf, gap))
        return out

    def table(self) -> str:
        """One line per scale, then the limits, their error indicators and the observed orders (in s)."""
        head = (f"{'scale':>11} {'bias_rate':>16} {'second_moment':>16} {'variance_rate':>16} {'fourth_rate':>12} "
                f"{'rounding':>10}")
        lines = [head, "-" * len(head)]
        for r in self.results:
            lines.append(f"{r.scale:>11.4g} {r.bias_rate:>16.10g} {r.second_moment_rate:>16.10g} "
                         f"{_fmt(r.variance_rate, 16, '.10g')} {_fmt(r.fourth_rate, 12, '.4g')} {r.rounding:>10.2g}")
        def kept(value, ext):
            return "extrapolated" if ext is not None and value == ext else "finest"

        lines.append(f"limit: A = {self.bias:.12g} ± {self.bias_error:.2g}   Γ = {self.gamma:.12g} ± "
                     f"{self.gamma_error:.2g}   (A {kept(self.bias, self.bias_extrapolated)}, Γ "
                     f"{kept(self.gamma, self.gamma_extrapolated)})")
        lines.append(f"order in s: A {_fmt_order(self.bias_order)}   Γ {_fmt_order(self.gamma_order)}")
        return "\n".join(lines)


def _fmt(v, width, spec) -> str:
    return f"{'-':>{width}}" if v is None else f"{v:>{width}{spec}}"


def _fmt_order(o: OrderFit) -> str:
    return f"{o.order:.3f}" if o.resolved else f"not resolved ({o.reason})"


# ======================================================================================================================
# Evaluation of func
# ======================================================================================================================
def _evaluate(func, germ: Germ, X: np.ndarray, vectorized: bool, offer: bool = True) -> np.ndarray:
    """F at the points X (layout of the germ: (N,) or (dim, N)), one value per point. ``offer``: the caller has
    a parameter ``vectorized`` that a message may suggest (internal)."""
    with np.errstate(all="ignore"):
        if germ._inputs is not None:
            inp = germ._inputs
            X2 = X.reshape(inp.n, -1)
            return _call(lambda A: func(*inp.args_from_values(A)), X2, X2.shape[1], vectorized,
                         lambda A, t: func(*[(float(a) if np.ndim(a) == 0 else a)
                                             for a in inp.args_from_values(A[:, t])]), offer)
        N = X.shape[-1]
        if X.ndim == 1:
            return _call(func, X, N, vectorized, lambda A, t: func(float(A[t])), offer)
        return _call(func, X, N, vectorized, lambda A, t: func(A[:, t].copy()), offer)


def _call(vec, X, N, vectorized, one, offer=True) -> np.ndarray:
    out = np.empty(N)
    if vectorized:
        for start in range(0, N, _CHUNK):
            stop = min(start + _CHUNK, N)
            r = vec(X[..., start:stop])
            out[start:stop] = _as_values(r, stop - start, offer)
    else:
        for t in range(N):
            out[t] = _as_values(one(X, t), 1)[0]
    return out


def _as_values(r, n, offer=True) -> np.ndarray:
    if isinstance(r, (Quantity, QuantityArray)):
        raise InputError("func returned a quantity on plain numbers: write it with NumPy or with the functions of "
                         "errorcalculus, which return plain NumPy results on numbers")
    _no_complex(r, "func")
    try:
        a = np.asarray(r, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("func must return real numbers") from exc
    if a.ndim == 0 and n == 1:
        return a.reshape(1)
    if a.ndim == 0:
        raise InputError(f"func returned a single number for {n} points; it must keep the axis of the points (the "
                         "last one)" + (", or pass vectorized=False" if offer else ""))
    if a.shape != (n,):
        raise InputError(f"func must return one value per point (shape ({n},), got {a.shape}); a vector output is not "
                         "supported")
    return a


# ======================================================================================================================
# Random functions
# ======================================================================================================================
class RandomFunction:
    """A random simulator F(x, ω), for :func:`emergence` and :func:`errorcalculus.packets.packet`: ``func(x, rng)`` returns F
    at the points x (as for a function, the axis of the points last if there are several) for a randomness ω drawn from the numpy
    Generator ``rng``.

    ``estimand`` is required, for the two targets differ. For :func:`emergence`, x̃ being x with its error at the scale s:

    - ``"path"``: E[(F(x̃, ω) − F(x, ω))²]/s, the error along a trajectory, with the same ω in x and x̃;
    - ``"mean"``: E_z[(m(x̃) − m(x))²]/s with m(x) = E F(x, ω), the error of the mean function, estimated without bias
      by the product of two differences at independent ω₁, ω₂ (it can be negative, and is kept as it is).

    For :func:`~errorcalculus.packets.packet`, ``"path"`` is the variance of F(x + W, ω) − F(x, ω), and ``"mean"`` that of m(x + W). There ``"path"`` needs
    the common randomness described below; ``"mean"`` does not need it.

    Common randomness, for :func:`emergence`: ``func`` is called at x and at x̃ with two generators of the same seed, and must draw the same
    values whatever x (one draw per point, in the order of the points, for example ``rng.standard_normal(x.shape)``);
    two calls at the same points are compared, and a simulator that does not reproduce itself is refused
    (:class:`~errorcalculus.GermError`). Without common randomness the quotient would diverge as 1/s. With a germ
    built by :meth:`Germ.from_inputs`, ``func`` receives the arguments in the structure of the inputs, then ``rng``.
    In :func:`emergence`, only the sampling estimators accept it.
    """

    __slots__ = ("_func", "_estimand")

    def __init__(self, func, *, estimand) -> None:
        if not callable(func):
            raise InputError("func must be a callable (x, rng) -> F(x, ω)")
        if estimand not in ("path", "mean"):
            raise InputError("estimand must be 'path' or 'mean'")
        self._func = func
        self._estimand = estimand

    @property
    def func(self):
        return self._func

    @property
    def estimand(self) -> str:
        return self._estimand

    def __repr__(self) -> str:
        return f"RandomFunction(estimand={self._estimand!r})"


def _evaluate_random(rf, germ, X, vectorized, seed) -> np.ndarray:
    """F(X, ω) for a RandomFunction, ω drawn from a fresh generator of the given seed (shared by the chunks)."""
    rng = np.random.default_rng(seed)
    f = rf.func
    with np.errstate(all="ignore"):
        if germ._inputs is not None:
            inp = germ._inputs
            X2 = X.reshape(inp.n, -1)
            return _call(lambda A: f(*inp.args_from_values(A), rng), X2, X2.shape[1], vectorized,
                         lambda A, t: f(*[(float(a) if np.ndim(a) == 0 else a)
                                          for a in inp.args_from_values(A[:, t])], rng))
        N = X.shape[-1]
        if X.ndim == 1:
            return _call(lambda A: f(A, rng), X, N, vectorized, lambda A, t: f(float(A[t]), rng))
        return _call(lambda A: f(A, rng), X, N, vectorized, lambda A, t: f(A[:, t].copy(), rng))


# ======================================================================================================================
# emergence
# ======================================================================================================================
_METHODS = ("auto", "quadrature", "sampling")
_REDUCTIONS = ("auto", "pairs", "control", "none")
_MIN_SAMPLES_LIGHT = 400        # samples per scale at least, for the symmetric laws of the library
_MIN_SAMPLES = 10_000           # at least, for any other law, a black box or a random function (tails of Δ²)
_CONTROL_PER_SOURCE = 100       # control variate: at least 100 samples per source of noise
_BATCHES = 20                   # batches for the standard error of the variance
_TAIL = 0.5                     # √((κ − 1)/n) above this: the standard error is not reliable (kurtosis κ)
_DECLARED = 4.0                 # standard errors beyond which a declared property of a sampler law is refused


def _default_nodes(k) -> int:
    return min(_DEFAULT_NODES, max(_MIN_NODES, int(math.floor(_MAX_NODES ** (1.0 / k) + 1e-9))))


def _sum_or_inf(a) -> float:
    """The correctly rounded sum of ``a``, or inf if its terms or the sum overflow (never an exception)."""
    try:
        return _fsum(a)
    except (ValueError, OverflowError):
        return math.inf


def _light_law(noise) -> bool:
    """A symmetric law of the library (normal, uniform, signs, sigma points): light tails, 400 samples suffice."""
    if noise is None or not noise.symmetric:
        return False
    return noise._kind in ("normal", "uniform", "signs") or (noise._kind == "discrete" and noise._is_sigma_points())


class _Scale:
    """The raw numbers of one scale, under quadrature (internal)."""

    sampled = False

    def __init__(self, F0, Fv, W, s, xnorm, delta):
        with np.errstate(over="ignore", invalid="ignore"):
            D = Fv - F0
            WD = W * D
            mean = _sum_or_inf(WD)
            self.bias = mean / s
            self.second = _sum_or_inf(WD * D) / s
            self.variance = _sum_or_inf(W * (D - mean) ** 2) / s
            self.fourth = _sum_or_inf(WD * D * D * D) / s
            self.square = _sum_or_inf(WD * (Fv + F0)) / s
        if not all(math.isfinite(v) for v in (self.bias, self.second, self.variance, self.fourth, self.square)):
            raise NonFiniteError(f"the moments of F(x̃) − F(x) overflow at scale {s:.3g}: the values of func are too "
                                 "large there for double precision; rescale func, or use smaller scales")
        self.F = Fv
        self.W = W
        _set_rounding(self, s, float(np.max(np.abs(Fv))), float(np.max(np.abs(D))), delta, xnorm)


def _set_rounding(r, s, MF, Dmax, delta, xnorm) -> None:
    """The rounding indicators of one scale: u·R/s for the bias, R = M_F + ‖x‖∞·M_Δ/M_δ (the rounding of F, and that of
    x̃ passed through F), and (2u·R·M_Δ + (u·R)²)/s for the second moment: the second term keeps the indicator honest
    when the variation of F is below the spacing of the floats near F(x) (every F(x̃) − F(x) then rounds to 0)."""
    dmax = float(np.max(np.abs(delta))) if delta.size else 0.0
    r.Dmax, r.dmax = Dmax, dmax
    r.x_sens = xnorm * Dmax / dmax if dmax > 0.0 else 0.0
    R = MF + r.x_sens
    r.rounding = _U * R / s
    try:
        r.gamma_rounding = (2.0 * _U * R * Dmax + (_U * R) ** 2) / s
    except OverflowError:
        raise NonFiniteError(f"the rounding indicators overflow at scale {s:.3g}: the values of func are too large "
                             "there for double precision; rescale func") from None


class _Control:
    """The linear control variate on the noise z (k, n), E z = 0 known: a unit value y becomes c = y − zᵀβ, β the
    least-squares coefficient of y on z, so that the mean of c is the intercept of the regression (internal)."""

    def __init__(self, Z):
        self.Z = Z
        self.Zc = (Z - Z.mean(axis=1, keepdims=True)).T          # (n, k)
        self.k = Z.shape[0]

    def __call__(self, y):
        beta = np.linalg.lstsq(self.Zc, y - np.mean(y), rcond=None)[0]
        return y - self.Z.T @ beta


class _Sampled:
    """The numbers of one scale under sampling (internal): means, standard errors and the values per independent
    unit (a pair, or a draw), divided by s."""

    sampled = True

    def __init__(self, s, units, *, variance, variance_batches, ddof, F_all, D_all, delta, xnorm, keep):
        self.W = None
        self.ddof = ddof
        n = units["b"].size
        sums = {}
        with np.errstate(over="ignore", invalid="ignore"):
            for key, u in units.items():
                sums[key] = None if u is None else _sum_or_inf(u) / n / s
        self.bias, self.second = sums["b"], sums["q"]
        self.fourth, self.square = sums["f"], sums["sq"]
        self.variance = variance
        vals = [self.bias, self.second] + [v for v in (self.fourth, self.square, self.variance) if v is not None]
        if not all(math.isfinite(v) for v in vals):
            raise NonFiniteError(f"the moments of F(x̃) − F(x) overflow at scale {s:.3g}: the values of func are too "
                                 "large there for double precision; rescale func, or use smaller scales")
        with np.errstate(over="ignore", invalid="ignore"):
            self.ub = units["b"] / s
            self.uq = units["q"] / s
            self.bias_se = _stderr(self.ub, ddof)
            self.second_se = _stderr(self.uq, ddof)
        self.variance_se = None if variance_batches is None else float(np.std(variance_batches, ddof=1)
                                                                      / math.sqrt(len(variance_batches)))
        self.tail = (_tail(self.ub), _tail(self.uq))
        self.F = F_all
        _set_rounding(self, s, float(np.max(np.abs(F_all))), float(np.max(np.abs(D_all))), delta, xnorm)
        self.keep = keep


def _seed_sequence(seed) -> np.random.SeedSequence:
    """The SeedSequence of ``seed``: None, a non-negative integer, a sequence of them, or a SeedSequence. A Generator
    is refused: the draws are rebuilt from the seed at every scale (the same noise at every scale), which a generator,
    whose state moves, cannot give. A SeedSequence is cloned (its children are spawned from the clone): the same
    SeedSequence gives the same draws at every call, as the same integer does."""
    if isinstance(seed, np.random.SeedSequence):
        return np.random.SeedSequence(entropy=seed.entropy, spawn_key=seed.spawn_key, pool_size=seed.pool_size)
    try:
        return np.random.SeedSequence(seed)
    except (TypeError, ValueError) as exc:
        raise InputError("seed must be None, a non-negative integer, a sequence of them, or a numpy SeedSequence (not "
                         "a Generator: the same draws are rebuilt from the seed at every scale)") from exc


def _stderr(u, ddof) -> float:
    n = u.size
    d = u - np.mean(u)
    return float(math.sqrt(max(float(np.sum(d * d)), 0.0) / max(n - ddof, 1) / n))


def _tail(u) -> float:
    """√((κ − 1)/n), κ the kurtosis of the unit values: the relative standard error of their empirical variance. The
    values are scaled by their largest deviation first (κ does not change), so that d⁴ does not overflow."""
    with np.errstate(over="ignore", invalid="ignore"):
        d = u - np.mean(u)
        m = float(np.max(np.abs(d))) if d.size else 0.0
        if not m > 0.0 or not math.isfinite(m):
            return 0.0
        d = d / m
        v = float(np.mean(d * d))
        kappa = float(np.mean((d * d) ** 2)) / (v * v)
    return math.sqrt(max(kappa - 1.0, 0.0) / u.size)


def _check_declared(noise, Z, reduction, what="noise") -> None:
    """A law given by a sampler has declared properties: check them on the draws (a check, not a proof). ``what``: its name in the messages."""
    if noise is None or noise.has_quadrature:
        return
    n = Z.shape[1]
    for j, z in enumerate(Z):
        se = float(np.std(z, ddof=1)) / math.sqrt(n)
        if noise.centred and abs(float(np.mean(z))) > _DECLARED * se:
            raise GermError(f"the {what} is declared centred, but the empirical mean of coordinate {j} is "
                            f"{float(np.mean(z)):.3g}, more than {_DECLARED:g} standard errors from 0")
        if reduction == "pairs":
            z3 = z ** 3
            se3 = float(np.std(z3, ddof=1)) / math.sqrt(n)
            if abs(float(np.mean(z3))) > _DECLARED * se3:
                raise GermError(f"the {what} is declared symmetric, but the empirical third moment of coordinate {j} "
                                f"is {float(np.mean(z3)):.3g}, more than {_DECLARED:g} standard errors from 0: antithetic "
                                "pairs would simulate the symmetrised law")


def _reduction_of(noise, variance_reduction, *, black_box) -> str:
    if black_box or noise is None:
        if variance_reduction not in ("auto", "none"):
            raise GermError("a germ given by a sampler, or without noise, has no noise to pair or regress on: "
                            "variance_reduction must be 'auto' or 'none'" if black_box else
                            "a germ without noise has no variance reduction")
        return "none"
    if variance_reduction == "auto":
        return "pairs" if noise.symmetric else ("control" if noise.centred else "none")
    if variance_reduction == "pairs" and not noise.symmetric:
        raise GermError("antithetic pairs need a symmetric noise (z and −z of the same law); use 'control' for a "
                        "centred noise")
    if variance_reduction == "control" and not noise.centred:
        raise GermError("the control variate needs a centred noise (E z = 0 known)")
    return variance_reduction


def _min_samples(noise, reduction, *, random, black_box) -> int:
    light = _light_law(noise) and not random and not black_box
    m = _MIN_SAMPLES_LIGHT if light else _MIN_SAMPLES
    if reduction == "control":
        m = max(m, _CONTROL_PER_SOURCE * noise.dim)
    return m


def _lost_check(D, delta, lost, sc) -> None:
    """Record the coordinates where an increment D of a germ of the factories is kept at less than half by x̃ − x."""
    if D is None:
        return
    # only the increments that are not negligible beside the largest of their coordinate count: one that is 0 in exact
    # arithmetic can come out of a matrix product as a rounding residue (≈ 2⁻⁵³ of the others), and x + D = x then loses
    # nothing
    with np.errstate(invalid="ignore"):
        aD = np.abs(D)
        big = aD > _LOST_FLOOR * np.max(aD, axis=1, keepdims=True)
        gone = big & ~(np.abs(delta.reshape(D.shape) - D) <= 0.5 * aD)
    for i in np.nonzero(np.any(gone, axis=1))[0]:
        lost.setdefault(int(i), set()).add(float(sc))


def emergence(func, germ, *, at=None, scales=None, method="auto", nodes=None, n_samples=200_000, seed=None,
              variance_reduction="auto", keep_samples=False, vectorized=True) -> Emergence:
    """(Γ, A) of ``func`` at the point ``at``, as the limits of E[Δ²]/s and E[Δ]/s when the scale s of ``germ`` goes
    to 0 (Δ = F(x̃) − F(x)), with the observed orders of convergence and error indicators.

    ``func`` is a function of x, or a :class:`RandomFunction` F(x, ω). ``at``: a number, or a vector for a germ of
    dimension > 1 (not given for a germ built by :meth:`Germ.from_inputs`, whose inputs carry the point).
    ``scales``: at least 3, positive, strictly decreasing and geometric; by default 1e-2/4^k, k = 0…3, and k = 0…5 for
    a germ whose expansion is in √s (an asymmetric noise: its moments grow fast, and the largest nodes reach far).
    They are in the units of the germ: √s·L must be small compared with the scale on which F varies. This default is
    empirical: it guarantees neither the domain of F nor the asymptotic regime.

    ``method="quadrature"`` integrates the noise by its Gauss rule (``nodes`` per coordinate, at least 2: 20 up
    to dimension 3, fewer beyond, 3 in dimensions 9 and 10, at most 10⁵ nodes in all), and checks it at the largest
    scale with half the nodes (from 4 nodes on; below, a ``LimitWarning`` says that the rule is not checked; a discrete
    noise has its exact rule). ``method="sampling"`` draws ``n_samples`` perturbed
    points per scale (``seed``: the same draws at every scale), at least 400 for the symmetric laws of the library
    and 10⁴ for any other law, a germ given by a sampler, or a random function (and 100 per source of noise under the
    control variate). ``"auto"`` chooses the quadrature whenever the noise has a rule of at most 10⁵ nodes and
    ``func`` is a function, the sampling otherwise. A germ without noise is evaluated once per scale for a function,
    ``n_samples`` times (one per draw of ω) for a random function. ``seed`` is None, an integer, a sequence of
    integers or a numpy SeedSequence, not a Generator: the draws are rebuilt from it at every scale.

    Under sampling, ``variance_reduction`` removes the term of order √s from the bias, whose standard error is
    otherwise of order 1/√s: ``"pairs"`` (antithetic pairs (z, −z), for a symmetric noise), ``"control"`` (the
    residual of the regression of each moment on z, for a centred noise, E z = 0 being known: the same regression for
    every moment, so that the identity of the bias of the square still holds; its estimated coefficient biases the
    means by O(1/n)), ``"none"`` (plain means), or ``"auto"`` (pairs if the noise is symmetric, else control if it is
    centred, else none). The standard errors (``*_stderr`` of :class:`ScaleResult`) are those of the independent units
    (a pair, or a draw); the standard error of the variance comes from batches. A ``LimitWarning`` says when the
    kurtosis of the units makes a standard error unreliable. The declared properties of a law given by a sampler are
    checked on the draws (mean, and third moment for the pairs, within 4 standard errors of 0).

    The limits are extrapolated to s = 0 when the germ declares its expansion (in powers of s or of √s); the error
    indicators add the larger gap between the extrapolation over all scales and those over all but one end (the gap
    without the smallest scale is a fixed multiple of the gap without the largest, t₀/t_{m−1} with t = s or √s: the
    indicator is that gap enlarged by a margin, not two independent checks, and it is not a bound), the rounding
    (:class:`ScaleResult`), the quadrature error carried by the weights, and, under sampling, the standard error of
    the extrapolation. The extrapolation is not always the limit. Under quadrature it is rejected, with a
    ``LimitWarning``, when that gap exceeds max(10³, 3 R*) times the first-order Richardson step at the smallest
    scale, R* the same ratio for a pure power t^(m−1) on the given scales (an empirical criterion of stability,
    invariant under the set of scales; 10³ on the default scales in s): the limit is then the value at the smallest
    scale, with an indicator that also covers the rejected extrapolation. It is typically triggered by terms beyond the
    degree m − 1 that are not small on these scales, by a moment of the germ infinite at the largest scales, or by
    increments lost at the smallest; a last difference small by cancellation may trigger it on an exact
    extrapolation, so it does not prove that the expansion is invalid. Under sampling the extrapolation is kept only
    if its estimated error is smaller than that of the value at the smallest scale. ``gamma_finest``,
    ``gamma_extrapolated`` (and those of the bias) are given in either case, and the statistical statements hold for
    them, not for the choice; ``Emergence.limit_stderrs`` gives the standard error of the value retained.

    ``keep_samples=True`` keeps every evaluation (and, under sampling, the draws) in the :class:`ScaleResult` of each
    scale; by default they are not kept (the values and the indicators are the same).

    Warnings (:class:`~errorcalculus.LimitWarning`): increments of a germ of :func:`additive`, :func:`mehler` or
    :meth:`Germ.from_inputs` lost in x + increment (x too large for them in double precision); a germ of
    :func:`mehler` far from its mean (s·(x − m)²/σ² > 1 at the largest scale on a coordinate: its drift is not small
    beside its noise, and Γ and A can be wrong with small indicators); the last difference
    between scales not resolved against the rounding while an earlier one is (the floor of double precision: below
    about s = 1e-8 in the units of the germ the error of the bias grows again); values of A that agree within rounding
    at every scale while their rounding is not small beside the natural size of A (``max(|A|, N)``, N the
    smallest of ``|Γ|/|F(x)|`` and ``|Γ|/(‖x‖∞·max|ΔF|/max|δ|)`` when Γ is not negligible, and of ``max|ΔF|/s`` at
    the largest scale; each the same under a change of unit of x); an observed order
    below the order of the declared expansion by more than 0.1 (or not positive, without an expansion); an
    extrapolated Γ negative beyond its indicator; an extrapolation rejected under quadrature; a quadrature rule that is
    not checked (2 or 3 nodes per coordinate of a continuous noise). A function constant on the perturbed points (every F(x̃) − F(x)
    exactly 0) is not warned: a note says so, and the indicators keep the rounding of F. These diagnostics can warn
    on a bias that is exactly 0, and their silence does not certify the limit. ``func`` receives the perturbed points
    with the axis of the points last (``vectorized=True``) or one point at a time, and returns a scalar per point.

    An overflow raises :class:`~errorcalculus.NonFiniteError`; under a germ of :func:`mehler` far from its mean
    (the check above), its message adds that possible cause.
    """
    with _scope.quiet():
        return _emergence_impl(func, germ, at=at, scales=scales, method=method, nodes=nodes, n_samples=n_samples,
                               seed=seed, variance_reduction=variance_reduction, keep_samples=keep_samples,
                               vectorized=vectorized)


def _emergence_impl(func, germ, *, at=None, scales=None, method="auto", nodes=None, n_samples=200_000, seed=None,
              variance_reduction="auto", keep_samples=False, vectorized=True) -> Emergence:
    drift = []
    try:
        return _emergence(func, germ, at=at, scales=scales, method=method, nodes=nodes, n_samples=n_samples, seed=seed,
                          variance_reduction=variance_reduction, keep_samples=keep_samples, vectorized=vectorized,
                          drift=drift)
    except NonFiniteError as exc:
        _drift_note(exc, drift)
        raise


def _emergence(func, germ, *, at, scales, method, nodes, n_samples, seed, variance_reduction, keep_samples, vectorized,
               drift):
    """The body of :func:`emergence` (internal); ``drift`` receives the drift check of a germ of :func:`mehler` as
    soon as the point and the scales are known, for the message of a NonFiniteError."""
    rf = func if isinstance(func, RandomFunction) else None
    if rf is None and not callable(func):
        raise InputError("func must be a callable, or a RandomFunction")
    if not isinstance(germ, Germ):
        raise InputError("germ must be a Germ (see additive, mehler, Germ.from_inputs, Germ.from_sampler)")
    if rf is None and germ._inputs is None:              # with inputs, F receives one argument per input
        _check_arguments(func)
    if method not in _METHODS:
        raise InputError(f"method must be one of {', '.join(_METHODS)}")
    if variance_reduction not in _REDUCTIONS:
        raise InputError(f"variance_reduction must be one of {', '.join(_REDUCTIONS)}")
    if not isinstance(keep_samples, bool) or not isinstance(vectorized, bool):
        raise InputError("keep_samples and vectorized must be True or False")
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral) or n_samples < 1:
        raise InputError("n_samples must be a positive integer")
    noise = germ.noise
    black_box = germ._sampler is not None
    if noise is None and not black_box and variance_reduction not in ("auto", "none"):
        raise GermError("a germ without noise has no variance reduction")
    if germ._inputs is not None:
        if at is not None:
            raise InputError("a germ built from inputs carries the point (their values): do not give at")
        x = germ._inputs.x.copy()
    else:
        if at is None:
            raise InputError("at is required (the point x)")
        x = _point(at, germ.dim, germ._sampler is not None)
    s = _check_scales(_default_scales(germ.expansion) if scales is None else scales, least=3, geometric=True)
    if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2):
        raise InputError("nodes must be an integer of at least 2 (per coordinate): one node puts every point at the "
                         "mean of the noise")
    if germ._mehler is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            q_point = float(s[0]) * ((np.asarray(x, dtype=float).reshape(-1) - germ._mehler[0]) / germ._mehler[1]) ** 2
        drift.append((q_point, float(s[0]), "point"))

    notes = list(germ._inputs.notes()) if germ._inputs is not None else []
    # --- choice of the method -----------------------------------------------------------------------------------
    n = None
    Z = W = None
    if black_box:
        if method == "quadrature":
            raise InputError("a germ given by a sampler has no quadrature rule (method='sampling')")
        chosen = "sampling"
    elif noise is None:
        if rf is not None:
            if method == "quadrature":
                raise InputError("a RandomFunction is estimated by sampling only (method='sampling' or 'auto')")
            chosen = "sampling"
        else:
            chosen = "quadrature"
            notes.append("germ without noise: one evaluation per scale")
            if method == "sampling":
                notes.append("method='sampling' has no effect on a germ without noise")
    else:
        if noise.has_quadrature:
            n = None if noise.is_discrete else (nodes if nodes is not None else _default_nodes(noise.dim))
            size = noise._weights.size if noise._kind == "discrete" else (
                2 ** noise.dim if noise._kind == "signs" else n ** noise.dim)
        else:
            size = None
        if rf is not None and method == "quadrature":
            raise InputError("a RandomFunction is estimated by sampling only (method='sampling' or 'auto')")
        if method == "auto":
            chosen = "quadrature" if rf is None and size is not None and size <= _MAX_NODES else "sampling"
        else:
            chosen = method
        if chosen == "quadrature":
            if not noise.has_quadrature:
                raise InputError("this noise is given by a sampler: it has no quadrature rule (method='sampling')")
            Z, W = noise._package_nodes(n if n is not None else 1)
            if noise.is_discrete:
                notes.append(f"quadrature: the noise is discrete, its {W.size} points (exact)")
            else:
                notes.append(f"quadrature: Gauss rule, {n} nodes per coordinate ({W.size} in all)")
            if variance_reduction not in ("auto", "none"):
                notes.append(f"variance_reduction={variance_reduction!r} has no effect under quadrature")
    xnorm = float(np.max(np.abs(x)))
    lost = {}            # coordinate -> scales at which an increment of the germ was lost in x + D
    n_eval = 0

    if chosen == "quadrature":
        F0 = _evaluate(func, germ, _replicate(x, 1), vectorized)[0]
        n_eval += 1
        if not math.isfinite(F0):
            raise NonFiniteError("func is not finite at the point x")

        def one_scale(sc, Zq, Wq):
            nonlocal n_eval
            if Zq is None:
                X0 = _replicate(x, 1)
                Xt, D = germ._perturb_and_increment(X0, None, sc)
                Wq = np.ones(1)
            else:
                X0, Zq = _replicate(x, Wq.size), Zq.copy()              # a copy: the nodes serve at every scale
                Xt, D = germ._perturb_and_increment(X0, Zq[0] if Zq.shape[0] == 1 else Zq, sc)
            delta = Xt - X0
            if not np.all(np.isfinite(Xt)):
                raise NonFiniteError(f"the germ is not finite at scale {sc:.3g}")
            _lost_check(D, delta, lost, sc)
            Fv = _evaluate(func, germ, Xt, vectorized)
            n_eval += Fv.size
            if not np.all(np.isfinite(Fv)):
                amp = float(np.max(np.abs(delta)))
                raise NonFiniteError(f"func is not finite at some perturbed points, at scale {sc:.3g} (largest move "
                                     f"|x̃ − x| = {amp:.3g}): they may leave its domain; use fewer nodes, a smaller "
                                     "scale, or a bounded noise")
            return _Scale(F0, Fv, Wq, sc, xnorm, delta)

        value = F0
        reduction = None
    else:
        reduction = _reduction_of(noise, variance_reduction, black_box=black_box)
        m_min = _min_samples(noise, reduction, random=rf is not None, black_box=black_box)
        if n_samples < m_min:
            raise InputError(f"n_samples must be at least {m_min} under sampling for this "
                             f"{'random function' if rf is not None else 'germ'} ({_MIN_SAMPLES_LIGHT} for the "
                             f"symmetric laws of the library, {_MIN_SAMPLES} otherwise: the tails of Δ² make the "
                             "standard errors unreliable below)")
        units = int(n_samples) // 2 if reduction == "pairs" else int(n_samples)
        s_z, s_w1, s_w2, s_bb = _seed_sequence(seed).spawn(4)
        Zs = None
        if noise is not None:
            Zs = noise.sample(units, rng=np.random.default_rng(s_z))
            _check_declared(noise, Zs, reduction)
        control = _Control(Zs) if reduction == "control" else None
        ddof = 1 + (control.k if control is not None else 0)
        X0 = _replicate(x, units)
        # references: F(x) for a function; F(x, ω₁) (and F(x, ω₂) for "mean") for a random function, the same at
        # every scale, and computed twice to check that the simulator reproduces itself
        if rf is None:
            F0 = _evaluate(func, germ, _replicate(x, 1), vectorized)[0]
            n_eval += 1
            if not math.isfinite(F0):
                raise NonFiniteError("func is not finite at the point x")
            refs = (F0,)
            value = F0
        else:
            r1 = _evaluate_random(rf, germ, X0.copy(), vectorized, s_w1)
            n_eval += units
            if not np.all(np.isfinite(r1)):
                raise NonFiniteError("func is not finite at the point x for some draws of ω")
            again = _evaluate_random(rf, germ, X0.copy(), vectorized, s_w1)
            n_eval += units
            if not np.array_equal(r1, again):
                raise GermError("the simulator is not reproducible: two calls at the same points with generators of "
                                "the same seed differ; it must draw all its randomness from the generator it "
                                "receives, the same draws whatever x")
            refs = (r1,)
            if rf.estimand == "mean":
                r2 = _evaluate_random(rf, germ, X0.copy(), vectorized, s_w2)
                n_eval += units
                refs = (r1, r2)
                if not np.all(np.isfinite(r2)):
                    raise NonFiniteError("func is not finite at the point x for some draws of ω")
            value = _fsum(np.concatenate(refs)) / (units * len(refs))
            F0 = value
        streams = (s_w1, s_w2)

        def points(sc, sign):
            if black_box:
                Xt, D = germ._draw(X0, sc, s_bb), None
            elif Zs is None:
                Xt, D = germ._perturb_and_increment(X0, None, sc)
            else:
                Zq = sign * Zs
                Xt, D = germ._perturb_and_increment(X0, Zq[0] if Zq.shape[0] == 1 else Zq, sc)
            if not np.all(np.isfinite(Xt)):
                raise NonFiniteError(f"the germ is not finite at scale {sc:.3g}")
            delta = Xt - X0
            _lost_check(D, delta, lost, sc)
            return Xt, delta

        def values(Xt, sc, k):
            nonlocal n_eval
            if rf is None:
                Fv = _evaluate(func, germ, Xt, vectorized)
            else:
                X = Xt if k == len(refs) - 1 else Xt.copy()                   # Xt serves once for each stream
                Fv = _evaluate_random(rf, germ, X, vectorized, streams[k])
            n_eval += Fv.size
            if not np.all(np.isfinite(Fv)):
                raise NonFiniteError(f"func is not finite at some perturbed points, at scale {sc:.3g}: they may leave "
                                     "its domain; use a smaller scale, or a bounded noise")
            return Fv

        def one_scale(sc, _z=None, _w=None):
            signs = (1.0, -1.0) if reduction == "pairs" else (1.0,)
            pts = [points(sc, g) for g in signs]
            delta = np.concatenate([d.reshape(germ.dim, -1) for _, d in pts], axis=1)
            n_streams = len(refs)
            # F[k][j]: F at the points of sign j for the stream k (ω₁, ω₂); Δ likewise
            Fs = [[values(Xt, sc, k) for Xt, _ in pts] for k in range(n_streams)]
            Ds = [[Fv - refs[k] for Fv in Fs[k]] for k in range(n_streams)]
            with np.errstate(over="ignore", invalid="ignore"):
                if rf is not None and rf.estimand == "mean":
                    if reduction == "pairs":
                        ub = 0.25 * (Ds[0][0] + Ds[0][1] + Ds[1][0] + Ds[1][1])
                        uq = 0.5 * (Ds[0][0] * Ds[1][0] + Ds[0][1] * Ds[1][1])
                    else:
                        ub = 0.5 * (Ds[0][0] + Ds[1][0])
                        uq = Ds[0][0] * Ds[1][0]
                    uf = usq = None
                else:
                    Dl, Fl = Ds[0], Fs[0]
                    usq = None
                    if reduction == "pairs":
                        Dp, Dm = Dl
                        ub = 0.5 * (Dp + Dm)
                        uq = 0.5 * (Dp * Dp + Dm * Dm)
                        uf = 0.5 * (Dp ** 4 + Dm ** 4)
                        if rf is None:
                            usq = 0.5 * (Dp * (Fl[0] + F0) + Dm * (Fl[1] + F0))
                    else:
                        D = Dl[0]
                        ub, uq, uf = D, D * D, D ** 4
                        if rf is None:
                            usq = D * (Fl[0] + F0)
            raw_units = {"b": ub, "q": uq, "f": uf, "sq": usq}
            if control is not None:
                raw_units = {k: (None if u is None else control(u)) for k, u in raw_units.items()}
            # the centred variance of Δ (of F(x̃) for a function), from all the units and from batches of them
            var = vb = None
            if not (rf is not None and rf.estimand == "mean"):
                edges = np.linspace(0, units, _BATCHES + 1).astype(int)
                if reduction == "pairs":
                    def var_of(lo, hi):
                        return _paired_variance(Ds[0][0][lo:hi], Ds[0][1][lo:hi]) / sc
                elif reduction == "control":
                    cb, cq = raw_units["b"] / sc, raw_units["q"] / sc

                    def var_of(lo, hi):
                        return float(np.mean(cq[lo:hi]) - sc * np.mean(cb[lo:hi]) ** 2)
                else:
                    def var_of(lo, hi):
                        return float(np.var(Ds[0][0][lo:hi], ddof=1)) / sc
                with np.errstate(over="ignore", invalid="ignore"):
                    if reduction == "control":
                        b_all = _sum_or_inf(raw_units["b"]) / units / sc
                        var = _sum_or_inf(raw_units["q"]) / units / sc - sc * b_all * b_all
                    else:
                        var = var_of(0, units)
                    vb = [var_of(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
            F_all = np.concatenate([np.concatenate(Fk) for Fk in Fs] + ([] if rf is None else list(refs)))
            D_all = np.concatenate([np.concatenate(Dk) for Dk in Ds])
            keep = None
            if keep_samples:
                keep = {"samples": np.concatenate(Fs[0]), "noise": None if Zs is None else Zs.copy(),
                        "plus": Fs[0][0].copy() if reduction == "pairs" else None,
                        "minus": Fs[0][1].copy() if reduction == "pairs" else None,
                        "reference": None if rf is None else refs[0].copy()}
            return _Sampled(sc, raw_units, variance=var, variance_batches=vb, ddof=ddof, F_all=F_all,
                            D_all=D_all, delta=delta, xnorm=xnorm, keep=keep)

        if reduction == "pairs":
            notes.append(f"sampling: {units} antithetic pairs (z, −z) per scale, the same draws at every scale; "
                         "standard errors from the pair means (the pairs are not free for Γ: for as many evaluations, "
                         "independent draws give it a smaller standard error)")
        elif reduction == "control":
            notes.append(f"sampling: {units} draws per scale, the same at every scale, with the linear control "
                         "variate on z (E z = 0 known; the estimated coefficient biases the means by O(1/n))")
        else:
            what = ("a germ given by a sampler (the same seed at every scale)" if black_box else
                    "the same draws at every scale" if Zs is not None else "the same draws of ω at every scale")
            notes.append(f"sampling: {units} draws per scale, {what}, plain means: the standard error of the bias "
                         "grows as 1/√s")
        if rf is not None:
            notes.append(f"random function, estimand {rf.estimand!r}: common randomness, the same ω in x and x̃"
                         + (", two independent ω per unit" if rf.estimand == "mean" else ""))

    raw = [one_scale(float(sc), Z, W) for sc in s]
    expansion = germ.expansion
    warn = []
    sampled = chosen == "sampling"

    # quadrature check at the largest scale, with half the nodes
    quad_gap_b = quad_gap_g = 0.0
    if not sampled and noise is not None and not noise.is_discrete and n < _MIN_CHECKED_NODES:
        warn.append(f"quadrature: {n} nodes per coordinate, not checked (the check with half the nodes needs at "
                    f"least {_MIN_CHECKED_NODES}); the limits may be wrong by much: use more nodes")
    elif not sampled and noise is not None and not noise.is_discrete:
        n2 = n // 2
        if n2 < n:
            Z2, W2 = noise._package_nodes(n2)
            half = one_scale(float(s[0]), Z2, W2)
            quad_gap_b = abs(half.bias - raw[0].bias)
            quad_gap_g = abs(half.second - raw[0].second)
            for name, gap, a, b, rnd in (("A", quad_gap_b, raw[0].bias, raw[1].bias, raw[0].rounding),
                                         ("Γ", quad_gap_g, raw[0].second, raw[1].second, raw[0].gamma_rounding)):
                if gap > max(abs(a - b), 4.0 * rnd):
                    warn.append(f"quadrature of {name}: {n} and {n2} nodes differ by {gap:.3g} at the largest scale, "
                                "more than the gap between the first two scales; use more nodes, or a smoother "
                                "function")

    bias_vals = np.array([r.bias for r in raw])
    gam_vals = np.array([r.second for r in raw])
    bias_rnd = np.array([r.rounding for r in raw])
    gam_rnd = np.array([r.gamma_rounding for r in raw])
    for v, name in ((bias_vals, "bias"), (gam_vals, "gamma")):
        if not np.all(np.isfinite(v)):
            raise NonFiniteError(f"the {name} quotient is not finite (overflow); rescale the problem")
    cov_b = cov_g = None
    if sampled:
        # covariance of the values between scales, from the units (the same draws at every scale)
        UB = np.array([r.ub for r in raw])
        UQ = np.array([r.uq for r in raw])
        # the same degrees of freedom as the standard errors (n − 1 − k under the control variate)
        with np.errstate(over="ignore", invalid="ignore"):
            cov_b = np.cov(UB, ddof=raw[0].ddof) / UB.shape[1]
            cov_g = np.cov(UQ, ddof=raw[0].ddof) / UQ.shape[1]
        cov_b, cov_g = 0.5 * (cov_b + cov_b.T), 0.5 * (cov_g + cov_g.T)
        if not (np.all(np.isfinite(cov_b)) and np.all(np.isfinite(cov_g))):
            raise NonFiniteError("the covariance of the samples overflows; rescale the problem")
    bias_order = fit_order(s, bias_vals, rounding=bias_rnd, covariance=cov_b)
    gamma_order = fit_order(s, gam_vals, rounding=gam_rnd, covariance=cov_g)

    # --- limits -------------------------------------------------------------------------------------------------
    kept_se = {}             # the standard error of the value retained as the limit, under sampling
    b_ext, bias, bias_err = _limit_of("A", bias_vals, bias_rnd, quad_gap_b, cov_b, s, expansion, notes, kept_se,
                                      warn=warn)
    g_ext, gamma, gamma_err = _limit_of("Γ", gam_vals, gam_rnd, quad_gap_g, cov_g, s, expansion, notes, kept_se,
                                        warn=warn)

    if expansion is None:
        notes.append("the germ declares no expansion: no extrapolation, the limits are the values at the smallest "
                     "scale; the smallest scale of a second sequence (× 0.618) checks them")
        last2 = one_scale(float(s[-1]) * _SECOND_SEQUENCE, Z, W)
        for name, vals, rnd, other, oth_rnd, C, oth_se in (
                ("A", bias_vals, bias_rnd, last2.bias, last2.rounding, cov_b,
                 last2.bias_se if sampled else 0.0),
                ("Γ", gam_vals, gam_rnd, last2.second, last2.gamma_rounding, cov_g,
                 last2.second_se if sampled else 0.0)):
            gap = abs(vals[-1] - other)
            noise_tol = 4.0 * math.hypot(math.sqrt(max(C[-1, -1], 0.0)), oth_se) if C is not None else 0.0
            if gap > 2.0 * abs(vals[-1] - vals[-2]) + 4.0 * (rnd[-1] + oth_rnd) + noise_tol:
                warn.append(f"{name}: the two sequences of scales disagree ({vals[-1]:.6g} and {other:.6g}): the limit "
                            "may not exist at this point")
            if name == "A":
                bias_err += gap
            else:
                gamma_err += gap

    # --- increments lost in x + D -------------------------------------------------------------------------------
    if lost:
        coords = sorted(lost)
        at_s = sorted(set().union(*lost.values()), reverse=True)
        which = (f"coordinate {coords[0]}" if len(coords) == 1 else
                 "coordinates " + ", ".join(str(c) for c in coords))
        warn.append(f"increments of the germ are lost in x + increment ({which}, at scale(s) "
                    f"{', '.join(f'{v:.3g}' for v in at_s)}): x is too large for them in double precision (they are "
                    "below about the spacing of the floats near x), so F(x̃) − F(x) misses them; Γ, A and their "
                    "indicators are not reliable; centre the point (work with x − x₀) or use larger scales")

    # --- drift of the Mehler germ far from its mean ----------------------------------------------------------------
    if germ._mehler is not None:
        mean_, std_ = germ._mehler
        q = float(s[0]) * ((np.asarray(x, dtype=float).reshape(-1) - mean_) / std_) ** 2
        far = [int(i) for i in np.nonzero(q > _MEHLER_DRIFT)[0]]
        if far:
            which = (f"coordinate {far[0]}" if len(far) == 1 else
                     "coordinates " + ", ".join(str(i) for i in far))
            warn.append(f"Mehler germ far from its mean: at the largest scale ({float(s[0]):.3g}) its drift "
                        f"s·|x − m|/2 is not small beside its noise σ√s (s·(x − m)²/σ² = {float(np.max(q)):.3g} > "
                        f"{_MEHLER_DRIFT:g}, {which}): the scales are not in the asymptotic regime, and Γ, A and their "
                        "indicators can be wrong without any other warning; use scales with s·(x − m)²/σ² below 1, "
                        "above the floor of rounding, or check that mean and std describe the law of x")

    # --- rounding -----------------------------------------------------------------------------------------------
    flat = all(r.Dmax == 0.0 for r in raw)
    if flat:
        # every F(x̃) − F(x) is exactly 0: Γ = A = 0 within the rounding of F, which the indicators keep (a variation
        # of F below the spacing of the floats near F(x) is not seen); no rounding warning
        moved = any(r.dmax > 0.0 for r in raw)
        notes.append("F(x̃) = F(x) at every perturbed point: Γ = A = 0, within the rounding of F that the indicators "
                     "keep (a variation of F below the spacing of the floats near F(x) would not be seen)" if moved
                     else "the germ does not move x at these scales (x̃ = x): Γ = A = 0")
    else:
        for name, o, vals, rnd in (("A", bias_order, bias_vals, bias_rnd), ("Γ", gamma_order, gam_vals, gam_rnd)):
            eff = rnd + 2.0 * _U * np.abs(vals)          # the rounding of fit_order: that of the values included
            d = np.abs(vals[:-1] - vals[1:])
            under = d <= 4.0 * (eff[:-1] + eff[1:])
            if under[-1] and not np.all(under):
                warn.append(f"{name}: the differences between the smallest scales are not resolved against the rounding "
                            "indicator, while a larger one is: those scales may be below the floor of double "
                            "precision, where a smaller scale makes the estimate worse (this does not prove the limit "
                            "inaccurate); compare with larger scales")
            if o.reason == "constant":
                notes.append(f"{name}: the values agree at every scale, within rounding (exact at every scale, as for "
                             "a quadratic F under a symmetric noise, or scales all below the rounding floor)")
        # natural size of A, A ~ F″·Γ_x: max(|A|, the smallest defined reference), each invariant under a change of
        # unit of x: |Γ|/|F(x)| and |Γ|/R_x (R_x = ‖x‖∞·max|ΔF|/max|δ|, the rounding of x̃ passed through F), when Γ is
        # not negligible (F′(x) = 0 makes them vanish), and max|ΔF|/s at the largest scale (the size of the terms of
        # the quotient of the bias); never infinite
        refs = []
        if abs(gamma) > _RELIABLE * float(np.max(np.abs(gam_vals))):
            if F0 != 0.0:
                refs.append(abs(gamma) / abs(F0))
            if raw[-1].x_sens > 0.0:
                refs.append(abs(gamma) / raw[-1].x_sens)
        if raw[0].Dmax > 0.0:
            refs.append(raw[0].Dmax / float(s[0]))
        natural = max(abs(bias), min(refs)) if refs else abs(bias)
        propagated = (_fsum(np.abs(_extrapolation_weights(s, expansion)) * bias_rnd) if expansion is not None
                      else float(bias_rnd[-1]))
        if bias_order.reason == "constant" and propagated > _RELIABLE * natural:
            warn.append(f"A: the values agree within rounding at every scale, but the rounding indicator "
                        f"({propagated:.3g}) is not small beside the natural size of A ({natural:.3g}): the scales may "
                        "all be below the floor of double precision; use larger scales")

    # --- order against the expansion ---------------------------------------------------------------------------
    expected = {"scale": 1.0, "sqrt": 0.5}.get(expansion, 0.0)
    for name, o in (("A", bias_order), ("Γ", gamma_order)):
        if not o.resolved:
            continue
        if (o.order < expected - _ORDER_MARGIN) if expansion is not None else (o.order <= 0.0):
            what = (f"below the order {expected:g} of the declared expansion" if expansion is not None
                    else "not positive: the values do not converge")
            warn.append(f"{name}: the observed order {o.order:.3g} is {what}; the scales may not yet be in the "
                        "asymptotic regime, F may not be smooth enough at x, or rounding noise may pass for a difference "
                        "(F computed with a cancellation); the limit and its indicator are not reliable")
    negative_ok = rf is not None and rf.estimand == "mean"
    if g_ext is not None and gamma == g_ext and gamma + gamma_err < 0.0 and not negative_ok:
        warn.append(f"Γ: the extrapolated value {gamma:.3g} is negative beyond its indicator ({gamma_err:.3g}), although "
                    "Γ is a limit of second moments: the extrapolation is not reliable here (see the order); use "
                    "smaller scales")

    # --- tails of the samples -----------------------------------------------------------------------------------
    if sampled:
        for i, name in ((0, "A"), (1, "Γ")):
            bad = [float(sc) for sc, r in zip(s, raw) if r.tail[i] > _TAIL]
            if bad:
                warn.append(f"{name}: the kurtosis of the samples is large at scale(s) "
                            f"{', '.join(f'{v:.3g}' for v in bad)} (the relative error of their empirical variance, "
                            f"√((κ − 1)/n), exceeds {_TAIL:g}): the standard error is not reliable; use more samples, "
                            "smaller scales, or a noise with lighter tails")

    for msg in warn:
        _scope.warn(msg, LimitWarning)        # the caller of emergence
    notes.extend(f"warning: {msg}" for msg in warn)

    results = []
    for sc, r in zip(s, raw):
        if r.sampled:
            k = r.keep or {}
            results.append(ScaleResult(
                scale=float(sc), bias_rate=float(r.bias), second_moment_rate=float(r.second),
                variance_rate=None if r.variance is None else float(r.variance),
                fourth_rate=None if r.fourth is None else float(r.fourth),
                square_bias_rate=None if r.square is None else float(r.square),
                bias_rate_stderr=r.bias_se, second_moment_rate_stderr=r.second_se,
                variance_rate_stderr=r.variance_se, rounding=float(r.rounding), samples=k.get("samples"),
                weights=None, noise=k.get("noise"), reference=k.get("reference"), plus=k.get("plus"),
                minus=k.get("minus")))
        else:
            results.append(ScaleResult(
                scale=float(sc), bias_rate=float(r.bias), second_moment_rate=float(r.second),
                variance_rate=float(r.variance), fourth_rate=float(r.fourth), square_bias_rate=float(r.square),
                bias_rate_stderr=None, second_moment_rate_stderr=None, variance_rate_stderr=None,
                rounding=float(r.rounding), samples=r.F.copy() if keep_samples else None,
                weights=r.W.copy() if keep_samples else None))
    results = tuple(results)
    for r in results:
        for name in ("variance_rate", "fourth_rate", "square_bias_rate", "rounding"):
            v = getattr(r, name)
            if v is not None and not math.isfinite(v):
                raise NonFiniteError(f"the {name.replace('_', ' ')} at scale {r.scale:.3g} is not finite (overflow)")
    for name, v in (("gamma", gamma), ("bias", bias), ("gamma error", gamma_err), ("bias error", bias_err)):
        if not math.isfinite(v):
            raise NonFiniteError(f"the {name} is not finite (overflow); rescale the problem")
    return Emergence(value=float(value), results=results, gamma=float(gamma), bias=float(bias),
                     gamma_finest=float(gam_vals[-1]), gamma_extrapolated=None if g_ext is None else float(g_ext),
                     bias_finest=float(bias_vals[-1]), bias_extrapolated=None if b_ext is None else float(b_ext),
                     gamma_error=float(gamma_err), bias_error=float(bias_err), gamma_order=gamma_order,
                     bias_order=bias_order, method=chosen, n_evaluations=n_eval, notes=tuple(notes),
                     _gamma_rounding=tuple(float(v) for v in gam_rnd),
                     _sampling=None if not sampled else {"gamma": (cov_g.copy(), float(kept_se["Γ"])),
                                                         "bias": (cov_b.copy(), float(kept_se["A"]))})


def _default_scales(expansion=None) -> np.ndarray:
    """1e-2/4^k: 4 scales (a factor 64 in s), 6 for an expansion in √s (a factor 32 in √s; with 4, the asymmetric
    noises were not yet in the asymptotic regime at the largest scales)."""
    return 1e-2 / 4.0 ** np.arange(6 if expansion == "sqrt" else 4)


# ======================================================================================================================
# check_germ
# ======================================================================================================================
_WEAK_ORDER = 0.5        # Var δ/s → 0 with at least this order in s: Var δ of order ≥ 1.5 when E δ is of order 1
_WEAK_BAND = 0.1         # an order of Var δ/s in [0.1, 0.5[: a decrease too slow to call, said in a note


@dataclass(frozen=True, eq=False)
class GermReport:
    """The result of :func:`check_germ`: the moments of δ = x̃ − x divided by s, per scale, their orders, the regime.

    ``drift`` = E[δ]/s, shape (m, dim); ``covariance`` = E[δ δᵀ]/s (non-centred), shape (m, dim, dim); ``fourth`` =
    E|δ|⁴/s, shape (m,). ``drift_order`` is the order of convergence of the coordinate of the drift largest at the
    smallest scale, ``drift_orders`` those of every coordinate, ``covariance_order`` that of the trace of the
    covariance (all from successive differences), and ``fourth_order`` that of E|δ|⁴/s towards 0. ``drift_limit`` is
    the estimated limit of each coordinate of E[δ]/s (a Richardson step at its observed order), shape (dim,), and
    ``drift_limit_radius`` its **decision radius**: 4 times the rounding and the standard error of that step, plus its
    gap to the step one scale earlier (at the order fitted without the smallest scale); a radius conditional on the
    fitted orders, not a bound (infinite when the earlier step is not available). ``regime`` is
    ``"not resolved"`` when a limit of (T1) (for some coordinate) or of (T2) (the trace, or some diagonal entry) is
    not seen, when (T3) is not seen (the germ may not be local), when the second sequence of scales disagrees with the
    first, when increments of the germ are lost in x + increment (a :class:`~errorcalculus.LimitWarning` says so), or
    when the two Richardson steps of a drift that would otherwise be negligible disagree; otherwise
    ``"negligible"`` when Var δ/s goes to 0 and every ``drift_limit`` is within its radius of 0, ``"weakly random"``
    when Var δ/s goes to 0 while E[δ]/s has a non-zero limit (the bias dominates: a sensitivity calculus suffices),
    and ``"strongly random"`` when Var δ/s does not go to 0. Under sampling, "negligible" means that the drift limit is
    not distinguished from 0 at 4 standard errors, not that it is 0: with n draws and a noise σ·s, a drift limit below
    about 4σ/√n is read negligible. The regimes are diagnostics on the scales and the draws given. ``notes`` give the
    reasons; :meth:`table` prints them. The arrays are read-only.
    """

    scales: np.ndarray
    drift: np.ndarray
    covariance: np.ndarray
    fourth: np.ndarray
    drift_order: OrderFit
    covariance_order: OrderFit
    fourth_order: OrderFit
    regime: str
    method: str
    notes: tuple = ()
    drift_orders: tuple = ()
    drift_limit: np.ndarray | None = None
    drift_limit_radius: np.ndarray | None = None

    def __post_init__(self):
        _freeze_fields(self)

    def __reduce__(self):
        return _reduce_frozen(self)

    def table(self) -> str:
        """One line per scale (first coordinate of the drift and of the covariance, trace, E|δ|⁴/s), then the orders,
        the drift limit and its decision radius, the regime and the notes."""
        head = f"{'scale':>11} {'drift[0]':>16} {'cov[0,0]':>16} {'trace cov':>16} {'fourth':>12}"
        lines = [head, "-" * len(head)]
        for i, sc in enumerate(self.scales):
            lines.append(f"{sc:>11.4g} {self.drift[i, 0]:>16.10g} {self.covariance[i, 0, 0]:>16.10g} "
                         f"{float(np.trace(self.covariance[i])):>16.10g} {self.fourth[i]:>12.4g}")
        lines.append(f"order in s: drift {_fmt_order(self.drift_order)}   covariance "
                     f"{_fmt_order(self.covariance_order)}   fourth to 0 {_fmt_order(self.fourth_order)}")
        if self.drift_limit is not None:
            lines.append("drift limit (decision radius): " + ", ".join(
                f"{a:.6g} (± {r:.2g})" for a, r in zip(self.drift_limit, self.drift_limit_radius)))
        lines.append(f"regime: {self.regime}")
        lines.extend(f"note: {n}" for n in self.notes)
        return "\n".join(lines)


def _germ_scale(germ, x, sc, *, Z, W, reduction, Zs, units, seed_bb, control, lost):
    """The moments of δ at one scale: (m1, m2, m4) divided by s, the unit values (sampling) of the drift coordinates,
    of the trace and of |δ|⁴ divided by s, and the rounding indicators; records in ``lost`` the increments of a germ of
    the factories lost in x + increment (internal)."""
    dim = germ.dim
    w = None
    if germ._sampler is not None:
        X0 = _replicate(x, units)
        pts = [(germ._draw(X0, sc, seed_bb), None)]
    elif Zs is not None:
        X0 = _replicate(x, units)
        signs = (1.0, -1.0) if reduction == "pairs" else (1.0,)
        pts = []
        for g in signs:
            Zq = g * Zs
            pts.append(germ._perturb_and_increment(X0, Zq[0] if Zq.shape[0] == 1 else Zq, sc))
    elif Z is None:
        X0 = _replicate(x, 1)
        pts = [germ._perturb_and_increment(X0, None, sc)]
        w = np.ones(1)
    else:
        X0, Z = _replicate(x, W.size), Z.copy()                         # a copy: the nodes serve at every scale
        pts = [germ._perturb_and_increment(X0, Z[0] if Z.shape[0] == 1 else Z, sc)]
        w = W
    for Xt, _ in pts:
        if not np.all(np.isfinite(Xt)):
            raise NonFiniteError(f"the germ is not finite at scale {sc:.3g}")
    for Xt, D in pts:
        _lost_check(D, Xt - X0, lost, sc)
    pts = [Xt for Xt, _ in pts]
    ds = [(Xt - X0).reshape(dim, -1) for Xt in pts]
    with np.errstate(over="ignore", invalid="ignore"):
        d1 = sum(ds) / len(ds)                                                 # (dim, U)
        d2 = sum(d[:, None, :] * d[None, :, :] for d in ds) / len(ds)        # (dim, dim, U)
        d4 = sum(np.sum(d * d, axis=0) ** 2 for d in ds) / len(ds)            # (U,)
    if control is not None:
        d1 = np.array([control(r) for r in d1])
        d2 = np.array([[control(d2[i, j]) for j in range(dim)] for i in range(dim)])
        d4 = control(d4)
    if w is not None:
        m1 = np.array([_sum_or_inf(w * r) for r in d1]) / sc
        m2 = np.array([[_sum_or_inf(w * d2[i, j]) for j in range(dim)] for i in range(dim)]) / sc
        m4 = _sum_or_inf(w * d4) / sc
        unit_values = (None, None, None, None)
    else:
        U = d1.shape[1]
        m1 = np.array([_sum_or_inf(r) for r in d1]) / U / sc
        m2 = np.array([[_sum_or_inf(d2[i, j]) for j in range(dim)] for i in range(dim)]) / U / sc
        m4 = _sum_or_inf(d4) / U / sc
        with np.errstate(over="ignore", invalid="ignore"):
            unit_values = (d1 / sc, np.trace(d2) / sc, d4 / sc, d2 / sc)
    if not (np.all(np.isfinite(m1)) and np.all(np.isfinite(m2)) and math.isfinite(m4)):
        raise NonFiniteError(f"the moments of x̃ − x overflow at scale {sc:.3g}")
    maxx = max(float(np.max(np.abs(Xt))) for Xt in pts)
    dmax = max(float(np.max(np.abs(d))) if d.size else 0.0 for d in ds)
    r1 = _U * maxx / sc
    try:
        r2 = dim * (2.0 * _U * maxx * dmax + (_U * maxx) ** 2) / sc
        r4 = 4.0 * dim * dim * _U * maxx * dmax ** 3 / sc
    except OverflowError:
        raise NonFiniteError(f"the rounding indicators of the moments of x̃ − x overflow at scale {sc:.3g}: the point "
                             "is too large for double precision; centre the point (work with x − x₀)") from None
    return m1, 0.5 * (m2 + m2.T), m4, unit_values, (r1, r2, r4)


def _limit_seen(o: OrderFit) -> bool:
    """A sequence that converges, as far as the data say: a positive resolved order, or differences all within the
    rounding or the noise."""
    if o.resolved:
        return o.order > 0.0
    return o.reason in ("constant", "below rounding", "noise")


def _cov_between_scales(us, ddof=1):
    if us[0] is None:
        return None
    A = np.array(us)
    C = np.cov(A, ddof=ddof) / A.shape[1]
    return 0.5 * (C + C.T)


def check_germ(germ, *, at=None, scales=None, n_samples=200_000, nodes=None, seed=None) -> GermReport:
    """Numerical check, at a point x, of the three conditions that this library asks of an error germ (δ = x̃ − x):
    (T1) E[δ]/s has a limit, (T2) E[δ δᵀ]/s has a limit, (T3) E|δ|⁴ = O(s²), hence E|δ|⁴/s → 0 (locality; compare the
    fourth-moment condition of Bouleau 2021, Theorem 10.3 (d), p. 211); and the regime (Bouleau 2021, chap. 4, § 4.1,
    p. 41–43, who compares the conditional bias and variance of the error; reading them at the gauge s, and the classes
    "negligible" and "not resolved", are this library's): **weakly random** when Var δ/s → 0 while E[δ]/s has a
    non-zero limit (the bias dominates the variance; a sensitivity calculus suffices), **strongly random** when Var δ/s
    does not go to 0, **negligible** when Var δ/s goes to 0 and the limit of E[δ]/s is 0 within its decision radius
    (numerically Γ = 0 and A = 0 at this scale: a germ that vanishes at order s, such as δ = s², or a germ that
    vanishes at the point x; its regime in Bouleau's sense, the variance against the bias, is read at another gauge,
    and a note gives the observed orders), **not resolved** when a limit of (T1) or (T2) is not seen, when (T3) is not
    seen (a germ that is not local is not an error germ), when increments of the germ are lost in x + increment (x too
    large for them in double precision; a :class:`~errorcalculus.LimitWarning` says so), or when the drift would be
    negligible but its two Richardson steps disagree. The regime is read in that order: first the conditions, then
    the regime. (T1) is checked on every coordinate of the drift, (T2) on the trace and on every diagonal entry. Var
    δ/s → 0 is read as an order of at least 0.5 in s (Var δ of order at least 1.5 times that of E δ), or values within
    rounding of 0: the order 0.5 is a sharp frontier (a variance of order exactly s^1.5 is read on one side or the
    other by its rounding); an order between 0.1 and 0.5 is read as not going to 0, with a note (four scales do not
    tell a slow decrease from a small positive limit). The limit of each coordinate of E[δ]/s
    (``GermReport.drift_limit``) is estimated by a Richardson step at its observed order on the two smallest scales;
    the error of that step is estimated by its gap to the step one scale earlier, at the order fitted without the
    smallest scale (at the order fitted on the last three values the two steps would coincide by construction), and
    the two must agree within 4 times their rounding and standard errors, else the regime is "not resolved" (also
    with three scales only, where that earlier fit is not available). The limit is called 0 when it is within its
    decision radius (``GermReport.drift_limit_radius``): 4 times the rounding and the standard error of the step plus
    the gap between the two steps.

    Under sampling, "negligible" means that the drift limit is not distinguished from 0 at 4 standard errors, not
    that it is 0: with n draws and a noise σ·s, a drift limit below about 4σ/√n is read negligible (the germ may then
    be weakly random, A ≠ 0), and the notes say so; more draws lower the radius as 1/√n. The regimes are diagnostics on
    the scales and the draws given, not proofs.

    A constant sequence does not suffice: a drift that oscillates in log s, such as δ = s·(1 + ½ sin(2π log₄(s/0.01))),
    is exactly s on the default scales 1e-2/4^k, a false limit; so the check is redone on a second sequence of scales,
    the first × 0.618, and a regime is given only if the two agree at their smallest scales. That is a filter, not a
    proof. A graduation (x̃ the multiple of a step a = √(12 s) nearest to x) has no limit at a point: E[δ]/s diverges,
    and (T1) already refuses it; such a germ may still have averaged limits, against the law of X.

    The moments are computed by the Gauss rule of the noise when it has one (``nodes`` per coordinate), by sampling
    otherwise (``n_samples`` draws, ``seed``; antithetic pairs for a symmetric noise, the control variate for a
    centred one, plain means for a germ given by a sampler), once per scale for a germ without noise. ``at`` is
    required, except for a germ built by :meth:`Germ.from_inputs`; ``scales`` as for :func:`emergence` (at least 3,
    decreasing, geometric).
    """
    with _scope.quiet():
        return _check_germ_impl(germ, at=at, scales=scales, n_samples=n_samples, nodes=nodes, seed=seed)


def _check_germ_impl(germ, *, at=None, scales=None, n_samples=200_000, nodes=None, seed=None) -> GermReport:
    if not isinstance(germ, Germ):
        raise InputError("germ must be a Germ (see additive, mehler, Germ.from_inputs, Germ.from_sampler)")
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral) or n_samples < 1:
        raise InputError("n_samples must be a positive integer")
    if germ._inputs is not None:
        if at is not None:
            raise InputError("a germ built from inputs carries the point (their values): do not give at")
        x = germ._inputs.x.copy()
    else:
        if at is None:
            raise InputError("at is required (the point x)")
        x = _point(at, germ.dim, germ._sampler is not None)
    s = _check_scales(_default_scales(germ.expansion) if scales is None else scales, least=3, geometric=True)
    if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2):
        raise InputError("nodes must be an integer of at least 2 (per coordinate)")
    noise = germ.noise
    black_box = germ._sampler is not None
    notes = []
    Z = W = Zs = None
    reduction = control = units = None
    s_z, s_bb = _seed_sequence(seed).spawn(2)
    method = None
    if not black_box and noise is not None and noise.has_quadrature:
        n = None if noise.is_discrete else (nodes if nodes is not None else _default_nodes(noise.dim))
        size = noise._weights.size if noise._kind == "discrete" else (
            2 ** noise.dim if noise._kind == "signs" else n ** noise.dim)
        if size <= _MAX_NODES:
            Z, W = noise._package_nodes(n if n is not None else 1)
            method = "quadrature"
            notes.append(f"quadrature of the noise: {W.size} nodes")
    if method is None and not black_box and noise is None:
        method = "quadrature"            # a degenerate quadrature, of one point
        notes.append("germ without noise: one evaluation per scale")
    elif method is None:
        method = "sampling"
        reduction = _reduction_of(noise, "auto", black_box=black_box)
        m_min = _min_samples(noise, reduction, random=False, black_box=black_box)
        if n_samples < m_min:
            raise InputError(f"n_samples must be at least {m_min} under sampling for this germ")
        units = int(n_samples) // 2 if reduction == "pairs" else int(n_samples)
        if not black_box:
            Zs = noise.sample(units, rng=np.random.default_rng(s_z))
            _check_declared(noise, Zs, reduction)
            if reduction == "control":
                control = _Control(Zs)
        kind = {"pairs": "antithetic pairs", "control": "draws, control variate on z"}.get(reduction,
                                                                                         "draws, plain means")
        notes.append(f"sampling: {units} {kind}, the same draws at every scale")

    lost = {}            # coordinate -> scales at which an increment of the germ was lost in x + increment
    # degrees of freedom of the units: n − 1, and n − 1 − k under the control variate (as in emergence)
    ddof = 1 + (control.k if control is not None else 0)

    def sequence(sc_all):
        rows = [_germ_scale(germ, x, float(sc), Z=Z, W=W, reduction=reduction, Zs=Zs, units=units, seed_bb=s_bb,
                            control=control, lost=lost) for sc in sc_all]
        # the units of every entry of δδᵀ are kept at the smallest scale only (they serve the second sequence); those
        # of the diagonal at every scale
        us = [r[3][:3] + (None if r[3][3] is None else np.einsum("iiu->iu", r[3][3]),) for r in rows]
        return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
                us, np.array([r[4] for r in rows]), rows[-1][3])

    m1, m2, m4, us, rnd, last1 = sequence(s)
    j = int(np.argmax(np.abs(m1[-1])))
    tr = np.array([float(np.trace(c)) for c in m2])
    C1s = [_cov_between_scales([u[0][i] if u[0] is not None else None for u in us], ddof) for i in range(germ.dim)]
    Ctr = _cov_between_scales([u[1] for u in us], ddof)
    C4 = _cov_between_scales([u[2] for u in us], ddof)
    # (T1) on every coordinate of the drift; drift_order is that of the coordinate largest at the smallest scale
    drift_orders = tuple(fit_order(s, m1[:, i], rounding=rnd[:, 0], covariance=C1s[i]) for i in range(germ.dim))
    drift_order = drift_orders[j]
    cov_order = fit_order(s, tr, rounding=rnd[:, 1], covariance=Ctr)
    # (T2) on the trace and, in dimension ≥ 2, on every diagonal entry
    diag_orders = () if germ.dim == 1 else tuple(
        fit_order(s, m2[:, i, i], rounding=rnd[:, 1],
                  covariance=_cov_between_scales([u[3][i] if u[3] is not None else None for u in us], ddof))
        for i in range(germ.dim))
    fourth_order = fit_order(s, m4, limit=0.0, rounding=rnd[:, 2], covariance=C4)

    # the second sequence, × 0.618: it must agree with the first at its smallest scale, within the standard error of
    # the difference of the two estimates, computed unit by unit (draws common to both sequences or not)
    n1, n2, _, _, rnd2, last2 = sequence(s * _SECOND_SEQUENCE)

    def se_of(u):
        return _stderr(u, ddof) if u is not None else 0.0

    checks = [(m1[:, i], n1[:, i], rnd[:, 0], rnd2[:, 0],
               None if last1[0] is None else last1[0][i] - last2[0][i]) for i in range(germ.dim)]
    checks += [(m2[:, a, b], n2[:, a, b], rnd[:, 1], rnd2[:, 1],
                None if last1[3] is None else last1[3][a, b] - last2[3][a, b])
               for a in range(germ.dim) for b in range(germ.dim)]
    agree = True
    with np.errstate(over="ignore", invalid="ignore"):
        for v1, v2, ra, rb, ud in checks:
            tol = 2.0 * abs(v1[-1] - v1[-2]) + 4.0 * (ra[-1] + rb[-1]) + 4.0 * se_of(ud)
            if not abs(v1[-1] - v2[-1]) <= tol:
                agree = False
    if not agree:
        notes.append("the second sequence of scales (× 0.618) disagrees with the first at its smallest scale: the "
                     "limits of E[δ]/s or E[δ δᵀ]/s are not seen at this point")
    bad1 = [i for i, o in enumerate(drift_orders) if not _limit_seen(o)]
    t1 = not bad1
    t2 = _limit_seen(cov_order) and all(_limit_seen(o) for o in diag_orders)
    t3 = _limit_seen(fourth_order) and (not fourth_order.resolved or fourth_order.order > 0.0)
    if not t1:
        notes.append("(T1) not seen: E[δ]/s does not converge on these scales" + (
            "" if germ.dim == 1 else f" (coordinate{'s' if len(bad1) > 1 else ''} {', '.join(map(str, bad1))})"))
    if not t2:
        notes.append("(T2) not seen: E[δ δᵀ]/s does not converge on these scales")
    if not t3:
        notes.append("(T3) not seen: E|δ|⁴/s does not go to 0 on these scales (the germ may not be local: it is then "
                     "not an error germ, and no regime is given)")
    if lost:
        coords = sorted(lost)
        at_s = sorted(set().union(*lost.values()), reverse=True)
        which = (f"coordinate {coords[0]}" if len(coords) == 1 else
                 "coordinates " + ", ".join(str(c) for c in coords))
        msg = (f"increments of the germ are lost in x + increment ({which}, at scale(s) "
               f"{', '.join(f'{v:.3g}' for v in at_s)}): x is too large for them in double precision, so x̃ − x misses "
               "them; no regime is given; centre the point (work with x − x₀) or use larger scales")
        notes.append(msg)
        _scope.warn(msg, LimitWarning)
    # the limit of E[δ]/s, coordinate by coordinate: a Richardson step at the observed order of that coordinate (1 if
    # not resolved) on the last two scales. Its error is estimated by its gap to the step one scale earlier; when the
    # order is fitted, that earlier step takes the order fitted without the smallest scale (at the order fitted on the
    # last three values, the two steps coincide by construction, whatever the values: their gap would say nothing),
    # and the two steps must agree within 4 times their rounding and the standard error of their difference, else the
    # limit is not resolved (also when that earlier fit is not available: fewer than four scales). The decision radius
    # is 4 times (rounding + standard error) of the step, plus the gap between the two steps.
    drift_limit = np.zeros(germ.dim)
    drift_radius = np.zeros(germ.dim)
    drift_se = np.zeros(germ.dim)
    steps_disagree = False
    for i in range(germ.dim):
        oi = drift_orders[i]
        v, Ci = m1[:, i], C1s[i]
        fitted = oi.resolved and oi.order > 0.0
        r = (float(s[-2]) / float(s[-1])) ** (oi.order if fitted else 1.0) - 1.0
        lim_a = float(v[-1]) - float(v[-2] - v[-1]) / r
        wa = np.zeros(s.size)
        wa[-1], wa[-2] = 1.0 + 1.0 / r, -1.0 / r
        se_lim = 0.0 if Ci is None else math.sqrt(max(float(wa @ Ci @ wa), 0.0))
        rnd_lim = float(rnd[-1, 0]) * (1.0 + 1.0 / r) + float(rnd[-2, 0]) / r
        ob = None
        if fitted and s.size >= 4:
            ob = fit_order(s[:-1], v[:-1], rounding=rnd[:-1, 0], covariance=None if Ci is None else Ci[:-1, :-1])
            if not (ob.resolved and ob.order > 0.0):
                ob = None
        if fitted and ob is None:
            gap = math.inf
            steps_disagree = True
        else:
            rb = (float(s[-3]) / float(s[-2])) ** ob.order - 1.0 if fitted else r
            lim_b = float(v[-2]) - float(v[-3] - v[-2]) / rb
            gap = abs(lim_a - lim_b)
            if fitted:
                wb = np.zeros(s.size)
                wb[-2], wb[-3] = 1.0 + 1.0 / rb, -1.0 / rb
                rnd_b = float(rnd[-2, 0]) * (1.0 + 1.0 / rb) + float(rnd[-3, 0]) / rb
                dw = wa - wb
                se_d = 0.0 if Ci is None else math.sqrt(max(float(dw @ Ci @ dw), 0.0))
                if gap > 4.0 * (rnd_lim + rnd_b + se_d):
                    steps_disagree = True
        drift_limit[i] = lim_a
        drift_radius[i] = 4.0 * (rnd_lim + se_lim) + gap
        drift_se[i] = se_lim
    drift_zero = bool(np.all(np.abs(drift_limit) <= drift_radius))
    under_draws = bool(np.any(drift_se > 0.0))

    if not (t1 and t2 and t3 and agree) or lost:
        regime = "not resolved"
        if not (t1 and t2 and agree):
            notes.append("a germ without a limit at a point may still have averaged limits, against the law of X "
                         "(weak limits)")
    else:
        # Var δ/s = trace E[δδᵀ]/s − s·|E δ/s|² goes to 0 while E[δ]/s has a non-zero limit: weakly random
        vr = tr - s * np.sum(m1 * m1, axis=1)
        rvr = rnd[:, 1] + 2.0 * s * np.max(np.abs(m1), axis=1) * rnd[:, 0] * germ.dim
        o = fit_order(s, vr, limit=0.0, rounding=rvr, covariance=Ctr)
        to_zero = (o.resolved and o.order >= _WEAK_ORDER) or (not o.resolved and o.reason in ("constant",
                                                                                              "below rounding"))
        R = float(np.max(drift_radius))
        if to_zero and drift_zero and steps_disagree:
            regime = "not resolved"
            notes.append("E[δ δᵀ]/s goes to 0 and E[δ]/s is 0 within its decision radius, but the Richardson step of the "
                         "drift at the order fitted on the smallest scales and the step one scale earlier at the order "
                         "fitted without the smallest scale disagree beyond their rounding and standard errors (or the "
                         "second is not available: fewer than four scales): the limit of the drift is not resolved; "
                         "smaller scales would tell")
        elif to_zero and drift_zero:
            regime = "negligible"
            if under_draws:
                notes.append(f"E[δ δᵀ]/s goes to 0 and E[δ]/s is 0 within its uncertainty: |lim E[δ]/s| ≤ {R:.3g} "
                             f"(decision radius: 4 times the rounding and the standard error of the Richardson step, "
                             f"plus the gap between two steps; {units} draws); a drift below that radius is not "
                             "excluded (the germ would then be weakly random, A ≠ 0); more draws lower the radius as "
                             "1/√n")
            else:
                notes.append(f"E[δ]/s and E[δ δᵀ]/s both go to 0 (|lim E[δ]/s| ≤ {R:.3g}: rounding and the gap between "
                             "two Richardson steps): numerically, at this scale the germ carries no error (Γ = 0 and "
                             "A = 0; a diagnostic on these scales, not a proof); its regime in the sense of the bias "
                             "against the variance is read at another gauge")
            if not np.any(m1) and not np.any(m2) and not np.any(n1) and not np.any(n2):
                notes.append("x̃ = x at every scale")
            elif o.resolved and drift_order.resolved:
                p, q = drift_order.order, o.order
                notes.append(f"observed: E[δ] of order s^{1.0 + p:.3g}, Var δ of order s^{1.0 + q:.3g}; at the gauge "
                             f"s^{1.0 + min(p, q):.3g} the germ is "
                             + ("weakly random (the variance is negligible beside the bias)" if q > p + 0.1 else
                                "strongly random (the variance is not negligible beside the bias)"))
            elif not o.resolved and drift_order.resolved:
                notes.append(f"Var δ/s is 0 within rounding: the germ is deterministic on these scales, E[δ] of order "
                             f"s^{1.0 + drift_order.order:.3g} (weakly random at that gauge)")
            elif o.resolved and not drift_order.resolved:
                if under_draws:
                    notes.append(f"Var δ is of order s^{1.0 + o.order:.3g}; E[δ]/s does not resolve from 0 on these "
                                 "scales and draws: the regime at another gauge is not resolved (the drift is below "
                                 "its standard error)")
                else:
                    notes.append(f"E[δ]/s does not resolve from 0 on these scales, Var δ is of order "
                                 f"s^{1.0 + o.order:.3g} (strongly random at that gauge: the bias is negligible beside "
                                 "the variance)")
        else:
            regime = "weakly random" if to_zero else "strongly random"
            if not to_zero and o.resolved and _WEAK_BAND <= o.order < _WEAK_ORDER:
                notes.append(f"Var δ/s decreases at order {o.order:.3g}, below the threshold {_WEAK_ORDER}: read as "
                             "not going to 0 (strongly random); smaller scales would tell")
    return GermReport(scales=s.copy(), drift=m1, covariance=m2, fourth=m4, drift_order=drift_order,
                      covariance_order=cov_order, fourth_order=fourth_order, regime=regime, method=method,
                      notes=tuple(notes), drift_orders=drift_orders, drift_limit=drift_limit,
                      drift_limit_radius=drift_radius)


# ======================================================================================================================
# weak_limits: the averaged limits
# ======================================================================================================================
_WEAK_NAMES = ("theoretical", "practical", "symmetric", "singular", "energy", "theoretical_variance",
               "practical_variance", "fourth")
# the internal keys of the brackets computed point by point (the symmetric bias is −energy)
_WEAK_KEYS = {"theoretical": "th", "practical": "pr", "energy": "en", "singular": "sg", "theoretical_variance": "tv",
              "practical_variance": "pv", "fourth": "fo"}
_INNER_MAX = 1_000              # nodes of the noise integrated for each draw of Y (asymmetric noise, under sampling)
_LAW_NODES = 200                # nodes per coordinate of the law of X at most, by default (within 10⁵ points in all)
_LAW_NODES_KIND = {"exponential": 150}   # Gauss–Laguerre: NaN weights from 190 nodes on
_FAST_ORDER = 2.0               # an observed order above that of the expansion by more than this is warned
_WEAK_MIN_SAMPLES_LIGHT = 400   # draws of Y at least, for light laws of Y and of the noise (pairs or inner quadrature)
_WEAK_PRINCIPAL = ("theoretical", "practical", "energy")


def _freeze(v):
    """Make an array, or the local orders of an OrderFit, read-only (internal)."""
    if isinstance(v, np.ndarray):
        v.setflags(write=False)
    elif isinstance(v, OrderFit) and isinstance(v.local, np.ndarray):
        v.local.setflags(write=False)


class _FrozenMap(Mapping):
    """A read-only mapping that pickles (internal); its arrays (and the local orders of its OrderFit) are read-only."""

    __slots__ = ("_d",)

    def __init__(self, d):
        for v in d.values():
            _freeze(v)
        object.__setattr__(self, "_d", dict(d))

    def __getitem__(self, k):
        return self._d[k]

    def __iter__(self):
        return iter(self._d)

    def __len__(self):
        return len(self._d)

    def __repr__(self):
        return repr(self._d)

    def __reduce__(self):
        return (_FrozenMap, (self._d,))


@dataclass(frozen=True, eq=False)
class WeakLimits:
    """The result of :func:`weak_limits`: the averaged brackets per scale, their estimated limits, error indicators,
    observed orders (in s) and, under sampling, standard errors.

    With Y ~ ``law``, Ỹ the point perturbed by the germ at the scale s, Δφ = φ(Ỹ) − φ(Y) and Δχ likewise, the limits are
    those of (N. Bouleau, *The Mathematics of Errors*, Springer, 2021, chap. 10, p. 209–211 and 215–216: hypotheses
    (H1)–(H3), Theorem 10.3, the singular operator and Proposition 10.8), in Bouleau's notation, where Ā is the
    theoretical bias operator (the A of the first layer, for the germ of the inputs) and A̲ the practical one:

    - ``theoretical`` = lim E[Δφ χ(Y)]/s = E_Y[Ā[φ] χ], the theoretical bias (seen from the limit model);
    - ``practical`` = lim E[(φ(Y) − φ(Ỹ)) χ(Ỹ)]/s = E_Y[A̲[φ] χ], the practical bias (seen from the approximating model);
    - ``symmetric`` = −½ lim E[Δφ Δχ]/s = E_Y[Ã[φ] χ], Ã = (Ā + A̲)/2;
    - ``singular`` = lim ½(E[Δφ χ(Y)] + E[Δφ χ(Ỹ)])/s = E_Y[A\\[φ] χ], A\\ = (Ā − A̲)/2: half the difference of the two
      brackets above, scale by scale;
    - ``energy`` = ½ lim E[Δφ Δχ]/s = −symmetric, the bilinear form ℰ[φ, χ];
    - ``theoretical_variance`` = lim E[Δφ Δχ ψ(Y)]/s and ``practical_variance`` = lim E[Δφ Δχ ψ(Ỹ)]/s, ψ the
      ``weight`` (None without one);
    - ``fourth`` = lim E[(Δφ)⁴]/s, which is 0 for every φ if and only if the form is local (one φ can disprove the
      locality, not prove it).

    These are numbers (one element of a matrix), not operators. The identities symmetric = (theoretical + practical)/2,
    singular = (theoretical − practical)/2 and energy = −symmetric hold at every scale (the first two up to rounding,
    the third exactly); each limit is estimated from its own sequence, as in :func:`emergence`, so that under sampling
    the first two hold for the limits only within their indicators. ``table_values``, ``errors``, ``orders``,
    ``stderrs`` (per scale) and ``limit_stderrs`` are keyed by these names (no key for a limit that is None; no
    standard error under quadrature). ``limit_stderrs``: the sampling standard error of the value retained as the
    limit, from the independent units, with the covariance between scales for an extrapolation; the variance of the
    branch retained is used without correcting for the choice between the value at the smallest scale and the
    extrapolation, and it covers neither the bias of the approximation nor the numerical error (no coverage is
    guaranteed after that choice). The mappings, their arrays and the arrays of the orders are read-only, also after
    pickling. ``at_scale(i)`` returns the points of the i-th scale when
    ``keep_samples=True``.
    """

    scales: np.ndarray
    table_values: Mapping
    theoretical: float
    practical: float
    symmetric: float
    singular: float
    energy: float
    theoretical_variance: float | None
    practical_variance: float | None
    fourth: float
    errors: Mapping
    orders: Mapping
    stderrs: Mapping
    limit_stderrs: Mapping
    method: str
    n_evaluations: int
    notes: tuple = ()
    _kept: tuple | None = field(default=None, repr=False)

    def at_scale(self, i) -> dict:
        """The points of the i-th scale (``keep_samples=True``): ``y`` and ``y_tilde`` (or, under antithetic pairs,
        ``y_plus`` and ``y_minus``), ``weights`` (quadrature, or the noise integrated for each draw: the weight of each
        point in the mean; None otherwise), and ``scale``; the points in the layout of the germ."""
        if self._kept is None:
            raise InputError("the points are kept only with keep_samples=True")
        if isinstance(i, bool) or not isinstance(i, numbers.Integral) or not 0 <= i < len(self._kept):
            raise InputError(f"i must be an integer in [0, {len(self._kept)})")
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self._kept[int(i)].items()}

    def __post_init__(self):
        _freeze(self.scales)

    def __reduce__(self):
        # rebuilt by its constructor, so that the arrays are read-only again after pickling
        return (_rebuild_weak_limits, (tuple((f.name, getattr(self, f.name)) for f in fields(self)),))


    def table(self) -> str:
        """One line per scale (the brackets divided by s), then the limits, their indicators and their orders."""
        cols = [n for n in ("theoretical", "practical", "symmetric", "singular", "energy", "fourth")]
        head = f"{'scale':>11} " + " ".join(f"{n:>14}" for n in cols)
        lines = [head, "-" * len(head)]
        for i, sc in enumerate(self.scales):
            lines.append(f"{sc:>11.4g} " + " ".join(f"{self.table_values[n][i]:>14.8g}" for n in cols))
        for n in _WEAK_NAMES:
            v = getattr(self, n)
            if v is None:
                continue
            lines.append(f"{n:>20}: {v:.12g} ± {self.errors[n]:.2g}   order in s {_fmt_order(self.orders[n])}")
        return "\n".join(lines)


def _rebuild_weak_limits(items):
    return WeakLimits(**dict(items))


class _WeakPlan:
    """The points of :func:`weak_limits` (internal): base points Y (dim, U) and, for each, the list of the noises z
    with their weight ω in the unit (quadrature: one point per unit, weighted by W; pairs: z and −z, ½ each; the noise
    integrated for each Y: its nodes; plain means: one draw)."""

    def __init__(self, Y, *, Z=None, W=None, mode, inner=None, seeds=None):
        self.Y, self.Z, self.W, self.mode, self.inner, self.seeds = Y, Z, W, mode, inner, seeds
        self.U = Y.shape[1]
        self.law_rule = None        # quadrature: the rule of the law alone (its nodes and weights)

    def points(self, lo, hi):
        if self.mode in ("quadrature", "plain"):
            return [(None if self.Z is None else self.Z[:, lo:hi].copy(), 1.0)]        # copies: Z serves at every scale
        if self.mode == "pairs":
            Zc = self.Z[:, lo:hi]
            return [(Zc.copy(), 0.5), (-Zc, 0.5)]
        Zn, Wz = self.inner
        return [(np.repeat(Zn[:, j:j + 1], hi - lo, axis=1), float(Wz[j])) for j in range(Wz.size)]


def _layout(A, dim):
    """(dim, N) → the layout of the germs: (N,) if dim == 1."""
    return A[0] if dim == 1 else A


def _finite_or_raise(v, what, sc):
    if not np.all(np.isfinite(v)):
        raise NonFiniteError(f"{what} is not finite at some perturbed points, at scale {sc:.3g}: they may leave its "
                             "domain; use a smaller scale, fewer nodes, or a bounded noise")


def _abs_dim(A, d):
    """|A| per point: the absolute value (d == 1) or the largest absolute coordinate (internal)."""
    return np.abs(A) if d == 1 else np.max(np.abs(A), axis=0)


def _weak_scale(plan, sc, *, germ, phi, chi, psi, base, vectorized, lost, keep, chunk):
    """The brackets at one scale: the unit values (not divided by s) of each internal key, the unit values of their
    rounding indicators (``rac``, same keys), the number of evaluations and the kept points (internal).

    The rounding indicator of a point is that of :class:`ScaleResult` at that point: with R_φ = max(|φ(Y)|, |φ(Ỹ)|) +
    |Y|·|Δφ|/|δ| (the rounding of φ, and that of Ỹ passed through it), the theoretical and practical brackets get
    u(R_φ|χ| + |Δφ|R_χ), the energy ½u(R_φ|Δχ| + R_χ|Δφ| + uR_φR_χ), the variances twice that times |ψ|, the fourth
    4uR_φ|Δφ|³; they are averaged with the weights of the brackets, so that the nodes of negligible weight (the far
    nodes of Gauss–Hermite, where φ may be huge) do not count."""
    d = germ.dim
    U = plan.U
    keys = ("th", "pr", "en", "fo") + (("tv", "pv") if psi is not None else ())
    acc = {k: np.zeros(U) for k in keys}
    rac = {k: np.zeros(U) for k in ("th", "en", "en1", "fo") + (("tv",) if psi is not None else ())}
    n_eval = 0
    kept = {"y": [], "t": [[] for _ in range(2)], "w": []}
    black_box = germ._sampler is not None
    for ci, lo in enumerate(range(0, U, chunk)):
        hi = min(lo + chunk, U)
        Yl = _layout(plan.Y[:, lo:hi], d)
        pY, cY = base["phi"][lo:hi], base["chi"][lo:hi]
        sY = None if psi is None else base["psi"][lo:hi]
        aY = _abs_dim(Yl, d)
        for j, (zc, om) in enumerate(plan.points(lo, hi)):
            if black_box:
                Xt, D = germ._draw(Yl, sc, plan.seeds[ci]), None
            elif germ.noise is None:
                Xt, D = germ._perturb_and_increment(Yl, None, sc)
            else:
                Xt, D = germ._perturb_and_increment(Yl, zc[0] if zc.shape[0] == 1 else zc, sc)
            if not np.all(np.isfinite(Xt)):
                raise NonFiniteError(f"the germ is not finite at scale {sc:.3g}")
            delta = Xt - Yl
            _lost_check(D, delta, lost, sc)
            # each function receives its own copy of the points: one that changes its argument cannot change the others
            pT = _evaluate(phi, germ, Xt.copy(), vectorized)
            cT = _evaluate(chi, germ, Xt.copy(), vectorized)
            n_eval += 2 * (hi - lo)
            _finite_or_raise(pT, "phi", sc)
            _finite_or_raise(cT, "chi", sc)
            sT = None
            if psi is not None:
                sT = _evaluate(psi, germ, Xt.copy(), vectorized)
                n_eval += hi - lo
                _finite_or_raise(sT, "the weight", sc)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                dp = pT - pY
                dc = cT - cY
                pq = dp * dc
                acc["th"][lo:hi] += om * (dp * cY)
                acc["pr"][lo:hi] -= om * (dp * cT)
                acc["en"][lo:hi] += om * (0.5 * pq)
                acc["fo"][lo:hi] += om * (dp * dp * dp * dp)
                if psi is not None:
                    acc["tv"][lo:hi] += om * (pq * sY)
                    acc["pv"][lo:hi] += om * (pq * sT)
                # rounding, point by point
                ad = _abs_dim(delta, d)
                adp, adc = np.abs(dp), np.abs(dc)
                ratio = np.where(ad > 0.0, aY / np.where(ad > 0.0, ad, 1.0), 0.0)
                Rp = np.maximum(np.abs(pY), np.abs(pT)) + ratio * adp
                Rc = np.maximum(np.abs(cY), np.abs(cT)) + ratio * adc
                ac = np.maximum(np.abs(cY), np.abs(cT))
                en_r = 0.5 * (_U * (Rp * adc + Rc * adp) + _U * _U * Rp * Rc)
                rac["th"][lo:hi] += om * (_U * (Rp * ac + adp * Rc))
                rac["en"][lo:hi] += om * en_r
                rac["en1"][lo:hi] += om * (0.5 * _U * (Rp * adc + Rc * adp))
                rac["fo"][lo:hi] += om * (4.0 * _U * Rp * adp * adp * adp)
                if psi is not None:
                    rac["tv"][lo:hi] += om * (2.0 * en_r * np.maximum(np.abs(sY), np.abs(sT)))
            if keep:
                if j == 0:
                    kept["y"].append(np.array(Yl, dtype=float))
                if plan.mode == "inner":
                    kept["t"][0].append(np.array(Xt))
                    kept["w"].append(np.full(hi - lo, om / U))
                    if j > 0:
                        kept["y"].append(np.array(Yl, dtype=float))
                else:
                    kept["t"][j].append(np.array(Xt))
    acc["sg"] = 0.5 * (acc["th"] - acc["pr"])
    rac["pr"] = rac["sg"] = rac["th"]
    if psi is not None:
        rac["pv"] = rac["tv"]
    keep_out = None
    if keep:
        cat = (lambda parts: np.concatenate(parts, axis=-1))
        keep_out = {"scale": float(sc), "y": cat(kept["y"])}
        if plan.mode == "pairs":
            keep_out["y_plus"], keep_out["y_minus"] = cat(kept["t"][0]), cat(kept["t"][1])
        else:
            keep_out["y_tilde"] = cat(kept["t"][0])
        keep_out["weights"] = (plan.W.copy() if plan.mode == "quadrature" else
                               cat(kept["w"]) if plan.mode == "inner" else None)
    return acc, rac, n_eval, keep_out


def weak_limits(phi, chi, germ, *, law, weight=None, scales=None, method="auto", nodes=None, n_samples=1_000_000,
                seed=None, keep_samples=False, vectorized=True) -> WeakLimits:
    """The averaged limits of a germ under the law of X: the four biases (theoretical, practical, symmetric,
    singular) of φ against the test function χ, the energy ℰ[φ, χ], the two variances weighted by ψ = ``weight``, and
    the fourth moment of Δφ (see :class:`WeakLimits`), each as the limit when the scale s goes to 0 of a bracket
    averaged over Y ~ ``law`` and the noise of the germ.

    They may exist where the limits at a point (:func:`emergence`) do not: a graduation of step a has no limit at a
    point, but E[(Δ(x²))²]/s → 4 under X ~ N(0, 1) (s = a²/12; Bouleau 2021, Theorem 4.1, p. 44). The theoretical bias
    depends on the germ (the additive and Mehler germs have the same energy and different theoretical biases); hence
    the four names, after N. Bouleau, *The Mathematics of Errors*, Springer, 2021, chap. 10 (section 10.1; Propositions
    10.18–10.20 for the dependence on the germ, Remark 10.17 for a symmetric semigroup, where the four biases reduce
    to two).

    ``phi``, ``chi`` and ``weight`` are functions of x (the axis of the points last, or one point at a time with
    ``vectorized=False``); ``law`` is a :class:`Law` of the dimension of the germ. ``scales`` as for
    :func:`emergence` (at least 3, decreasing, geometric; by default 1e-2/4^k, 4 scales, 6 for an expansion in √s).

    ``method="quadrature"``: the tensor product of the Gauss rules of the law and of the noise (``nodes`` per
    coordinate of both, at least 2; by default, the noise has the nodes of :func:`emergence` for the total dimension,
    20 up to three dimensions and fewer beyond, and the law as many more as 10⁵ points in all allow, up to 200 per
    coordinate (150 for the exponential law): the integral over the law dominates the error, and Gauss–Hermite
    converges slowly for functions with poles near the real axis, such as tanh), checked at the largest scale with
    half the nodes (from 4 nodes per coordinate on; below, a warning says that the rule is not checked). **The
    quadrature assumes φ, χ and ψ smooth**: on a function with a corner or a jump (``abs``, an indicator) it is wrong
    without a warning of the check, because once √s times the noise falls below the spacing of the nodes of the law
    the rule no longer sees the corner and the brackets fall to 0 (an observed order far above that of the expansion
    is then warned); use the sampling for such functions.

    ``method="sampling"``: ``n_samples`` draws of Y (``seed``: the same draws at every scale; with pairs,
    2·``n_samples`` perturbed points), with antithetic pairs (z, −z) for a symmetric noise, the noise integrated by
    its Gauss rule for each Y for an asymmetric noise that has one (the term of order √s of the theoretical bracket has
    a random coefficient, which a regression on z cannot remove; ``nodes`` of the noise, by default 20 in dimension 1,
    at most 1 000 nodes in all, else plain means; this rule is not checked with half the nodes), and plain means
    otherwise (a noise given by a sampler, a germ given by a sampler, a germ without noise: the standard error of the
    biases then grows as 1/√s). At least 400 draws for the normal, uniform, signs and discrete laws of Y with a
    symmetric noise of the library, the noise integrated for each Y, or no noise; 10⁴ otherwise. The standard errors
    of ``fourth`` are not reliable at small numbers of draws (heavy tails). ``"auto"`` chooses the quadrature whenever
    the law and the noise have rules of at most 10⁵ points in all and of at least 4 nodes per coordinate (so that the
    check can run; a discrete law keeps its exact rule), the sampling otherwise, whose result depends on ``seed``
    (``method`` and ``notes`` say which was chosen; ``nodes`` alone does not force the quadrature, and the check is a
    precaution, not a proof of accuracy). A germ without noise and without a declared expansion (a discontinuous
    one, such as a graduation) is sampled only; so is a germ given by a sampler (:meth:`Germ.from_sampler`). A
    :class:`RandomFunction` is not accepted. φ, χ and ψ receive copies of the points: one that changes its argument
    changes nothing else.

    The limits are extrapolated, their indicators computed, and the extrapolation kept or not as in :func:`emergence`
    (so that a limit is not always the extrapolation: under quadrature it can be rejected by the empirical criterion
    of stability, with a warning, and under sampling it is kept only when it lowers the estimated error;
    ``limit_stderrs`` gives the standard error of the value retained); without a declared expansion, the smallest
    scale of a second sequence (× 0.618) checks the limits. Warnings (:class:`~errorcalculus.LimitWarning`): the
    quadrature check, a rule not checked, the increments lost in x + increment, a floor of rounding, an observed order
    below that of the expansion or far above it, an extrapolation rejected, and the kurtosis of the samples, for the
    theoretical and practical biases and the energy; and, for a germ of :func:`mehler`, a law of X far from its mean
    in mean square: s·E[(X − m)²]/σ² > 1 at the largest scale on a coordinate, E computed by the rule of the law under
    quadrature and estimated on the draws under sampling (the check of :func:`emergence` at a point, with the same
    number for a law of one point; the values are unchanged). That check is a precaution, not a bound: a small mass
    very far away can carry the brackets while the second moment stays below 1, and draws may miss it. A number is
    not a proof: a bracket that converges for some φ, χ does not show (H1)–(H3), nor that the form is closable.

    An overflow raises :class:`~errorcalculus.NonFiniteError` (also when only the rounding indicators of the brackets
    overflow); under a germ of :func:`mehler` with the check above exceeded, its message adds that possible cause.
    """
    with _scope.quiet():
        return _weak_limits_impl(phi, chi, germ, law=law, weight=weight, scales=scales, method=method, nodes=nodes,
                                 n_samples=n_samples, seed=seed, keep_samples=keep_samples, vectorized=vectorized)


def _weak_limits_impl(phi, chi, germ, *, law, weight=None, scales=None, method="auto", nodes=None, n_samples=1_000_000,
                seed=None, keep_samples=False, vectorized=True) -> WeakLimits:
    drift = []
    try:
        return _weak_limits(phi, chi, germ, law=law, weight=weight, scales=scales, method=method, nodes=nodes,
                            n_samples=n_samples, seed=seed, keep_samples=keep_samples, vectorized=vectorized,
                            drift=drift)
    except NonFiniteError as exc:
        _drift_note(exc, drift)
        raise


def _mehler_law_drift(germ, s0, Y, W=None):
    """s0·E[((X_i − m_i)/σ_i)²] per coordinate under a germ of :func:`mehler`, None under any other germ (internal):
    Y (dim, U) the points of the law, W the weights of its rule, or None for draws. Reduced before it is squared, so
    that it does not depend on the unit; nodes of weight 0 are left out; the same number as the drift check of
    :func:`emergence`, to the bit, for a law of one point."""
    if germ._mehler is None:
        return None
    m, sd = germ._mehler
    with np.errstate(all="ignore"):
        z2 = ((np.asarray(Y, dtype=float) - m[:, None]) / sd[:, None]) ** 2
        e = z2.mean(axis=1) if W is None else np.where(W > 0.0, W * z2, 0.0).sum(axis=1)
        return s0 * e


def _law_drift_warning(q, s0, sampled) -> str:
    """The warning of :func:`weak_limits` for a law of X far from the mean of a Mehler germ (internal)."""
    far = [int(i) for i in np.nonzero(q > _MEHLER_DRIFT)[0]]
    which = f"coordinate {far[0]}" if len(far) == 1 else "coordinates " + ", ".join(str(i) for i in far)
    qm = float(np.max(q))
    hint = s0 / qm
    advice = (f"use largest scales below {hint:.3g}" if 0.0 < hint < math.inf else "use much smaller scales")
    how = "E[(X − m)²] estimated on the draws" if sampled else "E[(X − m)²] by the rule of the law"
    return (f"Mehler germ far from the law of X: at the largest scale ({s0:.3g}) s·E[(X − m)²]/σ² = {_drift_text(qm)} "
            f"> {_MEHLER_DRIFT:g} ({which}; {how}): in mean square the law lies far from the mean of the germ, where "
            "its drift s·|x − m|/2 is not small beside its noise σ√s at small scales; the scales may not be in the "
            "asymptotic regime, and the limits and their indicators can be wrong without any other warning (the "
            f"absence of a warning does not certify them); {advice}, above the floor of rounding, or check that mean "
            "and std of the germ describe the law of X")


def _weak_limits(phi, chi, germ, *, law, weight, scales, method, nodes, n_samples, seed, keep_samples, vectorized,
                 drift):
    """The body of :func:`weak_limits` (internal); ``drift`` receives the drift check of a germ of :func:`mehler` as
    soon as the points of the law are known, for the message of a NonFiniteError."""
    if isinstance(phi, RandomFunction) or isinstance(chi, RandomFunction):
        raise InputError("weak_limits does not take a RandomFunction (use emergence for a random simulator)")
    if not callable(phi) or not callable(chi):
        raise InputError("phi and chi must be callables")
    if weight is not None and not callable(weight):
        raise InputError("weight must be a callable, or None")
    if not isinstance(germ, Germ):
        raise InputError("germ must be a Germ (see additive, mehler, Germ.from_inputs, Germ.from_sampler)")
    if not isinstance(law, Law):
        raise InputError("law must be a Law (the law of X)")
    if law.dim != germ.dim:
        raise InputError(f"the law has dimension {law.dim} and the germ {germ.dim}")
    if method not in _METHODS:
        raise InputError(f"method must be one of {', '.join(_METHODS)}")
    if not isinstance(keep_samples, bool) or not isinstance(vectorized, bool):
        raise InputError("keep_samples and vectorized must be True or False")
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral) or n_samples < 1:
        raise InputError("n_samples must be a positive integer")
    if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2):
        raise InputError("nodes must be an integer of at least 2 (per coordinate)")
    s = _check_scales(_default_scales(germ.expansion) if scales is None else scales, least=3, geometric=True)
    noise = germ.noise
    black_box = germ._sampler is not None
    expansion = germ.expansion
    notes = []

    # --- choice of the method -----------------------------------------------------------------------------------
    why_not = None
    if black_box:
        why_not = "a germ given by a sampler has no quadrature rule"
    elif noise is None and expansion is None:
        why_not = ("a germ without noise and without a declared expansion (a discontinuous germ, such as a "
                   "graduation) is averaged by sampling only: Gauss quadrature assumes a smooth integrand")
    elif not law.has_quadrature:
        why_not = "the law of X is given by a sampler: it has no quadrature rule"
    elif noise is not None and not noise.has_quadrature:
        why_not = "the noise is given by a sampler: it has no quadrature rule"

    def sizes(nx, nz):
        size_l = law._weights.size if law._kind == "discrete" else (2 ** law.dim if law._kind == "signs"
                                                                     else nx ** law.dim)
        size_z = 1 if noise is None else (noise._weights.size if noise._kind == "discrete" else
                                         (2 ** noise.dim if noise._kind == "signs" else nz ** noise.dim))
        return size_l, size_z

    def rule_size(n):
        """Nodes per coordinate of the law and of the noise, the number of points, and the number of continuous
        coordinates. By default the noise has the nodes of emergence for the total dimension, and the law as many
        more as the budget of 10⁵ points allows, up to _LAW_NODES: the integral over the law dominates the error
        (Gauss–Hermite converges slowly for functions with poles near the real axis), while the noise enters at the
        small scale √s."""
        cont = (0 if law.is_discrete else law.dim) + (0 if noise is None or noise.is_discrete else noise.dim)
        if n is not None:
            nx = nz = int(n)
        else:
            nx = nz = _default_nodes(cont) if cont else 1
            if not law.is_discrete:
                _, size_z = sizes(nx, nz)
                more = int(math.floor((_MAX_NODES / size_z) ** (1.0 / law.dim) + 1e-9))
                nx = max(nx, min(_LAW_NODES_KIND.get(law._kind, _LAW_NODES), more))
        size_l, size_z = sizes(nx, nz)
        return (nx, nz), size_l * size_z, cont

    if why_not is not None:
        if method == "quadrature":
            raise InputError(why_not + " (method='sampling')")
        chosen = "sampling"
    else:
        n_rule, size, cont = rule_size(nodes)
        checked = all(n >= _MIN_CHECKED_NODES for n, c in zip(n_rule, (not law.is_discrete,
                                                                      noise is not None and not noise.is_discrete))
                      if c)
        if method == "auto":
            # a rule that the check with half the nodes cannot test (3 nodes per coordinate from dimension 5 on) may
            # be wrong by a large amount with a tiny indicator: sample instead
            chosen = "quadrature" if size <= _MAX_NODES and checked else "sampling"
            if size <= _MAX_NODES and not checked:
                notes.append("auto: the quadrature would have fewer than 4 nodes per coordinate, which the check with "
                             "half the nodes cannot test: sampling instead")
        else:
            chosen = method
        if chosen == "quadrature" and size > _MAX_NODES:
            raise InputError(f"{size} points in the tensor product of the rules of the law and of the noise (at most "
                             f"{_MAX_NODES}): use fewer nodes, or method='sampling'")

    lost = {}
    n_eval = 0
    psi = weight
    ss = _seed_sequence(seed)

    def base_values(plan):
        nonlocal n_eval
        Yl = _layout(plan.Y, germ.dim)
        b = {"phi": _evaluate(phi, germ, Yl.copy(), vectorized), "chi": _evaluate(chi, germ, Yl.copy(), vectorized)}
        n_eval += 2 * plan.U
        if psi is not None:
            b["psi"] = _evaluate(psi, germ, Yl.copy(), vectorized)
            n_eval += plan.U
        for k, v in b.items():
            if not np.all(np.isfinite(v)):
                raise NonFiniteError(f"{ {'phi': 'phi', 'chi': 'chi', 'psi': 'the weight'}[k]} is not finite at some "
                                     "points of the law of X")
        return b

    def quadrature_plan(nn):
        nx, nz = nn
        Yn, Wy = law._package_nodes(nx)
        if noise is None:
            pl = _WeakPlan(Yn, W=Wy, mode="quadrature")
        else:
            Zn, Wz = noise._package_nodes(nz)
            my, mz = Wy.size, Wz.size
            pl = _WeakPlan(np.repeat(Yn, mz, axis=1), Z=np.tile(Zn, (1, my)), W=np.repeat(Wy, mz) * np.tile(Wz, my),
                           mode="quadrature")
        pl.law_rule = (Yn, Wy)
        return pl

    if chosen == "quadrature":
        plan = quadrature_plan(n_rule)
        parts = []
        if not law.is_discrete:
            parts.append(f"{n_rule[0]} nodes per coordinate of X")
        if noise is not None and not noise.is_discrete:
            parts.append(f"{n_rule[1]} per coordinate of the noise")
        notes.append(f"quadrature: the rules of the law of X and of the noise, {plan.U} points in all"
                     + (f" ({', '.join(parts)})" if parts else " (exact: discrete laws)"))
        if n_samples != 1_000_000 or seed is not None:
            notes.append("n_samples and seed have no effect under quadrature")
    else:
        s_y, s_z, s_bb = ss.spawn(3)
        U = int(n_samples)
        light_x = law._kind in ("normal", "uniform", "signs", "discrete")
        if black_box or noise is None:
            mode = "plain"
        elif noise.symmetric:
            mode = "pairs"
        elif noise.has_quadrature:
            n_in = nodes if nodes is not None else min(_DEFAULT_NODES, max(_MIN_NODES, int(math.floor(
                _INNER_MAX ** (1.0 / noise.dim) + 1e-9))))
            m_in = (noise._weights.size if noise._kind == "discrete" else n_in ** noise.dim)
            mode = "inner" if m_in <= _INNER_MAX else "plain"
        else:
            mode = "plain"
        light = (not black_box and light_x and (noise is None or mode == "inner" or
                                                (mode == "pairs" and _light_law(noise))))
        min_units = _WEAK_MIN_SAMPLES_LIGHT if light else _MIN_SAMPLES
        if U < min_units:
            raise InputError(f"n_samples must be at least {min_units} under sampling here ({_WEAK_MIN_SAMPLES_LIGHT} for "
                             f"light laws of X and of the noise, {_MIN_SAMPLES} otherwise: the tails of the brackets "
                             "make the standard errors unreliable below)")
        Y = law.sample(U, rng=np.random.default_rng(s_y))
        Z = inner = None
        if mode in ("pairs", "plain") and noise is not None:
            Z = noise.sample(U, rng=np.random.default_rng(s_z))
            _check_declared(noise, Z, "pairs" if mode == "pairs" else "none")
        if mode == "inner":
            inner = noise._package_nodes(n_in)
        n_chunks = -(-U // _CHUNK)
        plan = _WeakPlan(Y, Z=Z, mode=mode, inner=inner, seeds=s_bb.spawn(n_chunks) if black_box else None)
        notes.append({"pairs": f"sampling: {U} draws of X, each with an antithetic pair (z, −z) of the noise, the same "
                               "at every scale",
                      "inner": f"sampling: {U} draws of X, the noise integrated for each by its Gauss rule "
                               f"({inner[1].size if inner is not None else 0} nodes), the same at every scale",
                      "plain": f"sampling: {U} draws of X"
                               + ("" if noise is None and not black_box else
                                  " and of the noise" if not black_box else ", the germ drawn by its sampler")
                               + ", the same at every scale, plain means"
                               + ("" if noise is None and not black_box and expansion is not None else
                                  ": the standard error of the biases grows as 1/√s")}[mode])
    # the drift of a Mehler germ over the law, from the points of the rule of the law or the draws (no evaluation)
    q_law = _mehler_law_drift(germ, float(s[0]), *(plan.law_rule if chosen == "quadrature" else (plan.Y,)))
    if q_law is not None:
        drift.append((q_law, float(s[0]), "law"))
    base = base_values(plan)
    sampled = chosen == "sampling"
    # the chunks hold _CHUNK points: a unit of the inner quadrature has one point per node
    chunk = _CHUNK if plan.mode != "inner" else max(1, _CHUNK // plan.inner[1].size)

    def run(sc, pl=plan, bs=None, keep=False):
        nonlocal n_eval
        acc, rac, ne, kp = _weak_scale(pl, sc, germ=germ, phi=phi, chi=chi, psi=psi, base=base if bs is None else bs,
                                       vectorized=vectorized, lost=lost, keep=keep, chunk=chunk)
        n_eval += ne
        if pl.mode == "quadrature":
            mean = (lambda u: _sum_or_inf(pl.W * u) / sc)
        else:
            mean = (lambda u: _sum_or_inf(u) / pl.U / sc)
        means = {k: mean(u) for k, u in acc.items()}
        rnd = {k: mean(u) for k, u in rac.items() if k != "en1"}
        if not all(math.isfinite(v) for v in means.values()):
            raise NonFiniteError(f"the brackets overflow at scale {sc:.3g}: rescale phi or chi, or use smaller scales")
        return means, acc, rnd, kp

    rows = [run(float(sc), keep=keep_samples) for sc in s]
    keys = ["th", "pr", "en", "sg", "fo"] + (["tv", "pv"] if psi is not None else [])
    vals = {k: np.array([r[0][k] for r in rows]) for k in keys}
    rnds = {k: np.array([r[2][k] for r in rows]) for k in keys}
    # a rounding indicator that overflows while the brackets are finite (huge φ, χ): an overflow, not an argument that
    # fit_order would refuse; only the principal scales (the check with half the nodes ignores its rounding, and the
    # second sequence tolerates an infinite one)
    for k in keys:
        bad = np.flatnonzero(~np.isfinite(rnds[k]))
        if bad.size:
            name = next(n for n, kk in _WEAK_KEYS.items() if kk == k)
            raise NonFiniteError(f"the rounding indicators of the {name.replace('_', ' ')} brackets are not finite at "
                                 f"scale {float(s[int(bad[0])]):.3g} (overflow): phi or chi are too large there for "
                                 "double precision; rescale phi or chi, or use smaller scales")

    # quadrature check at the largest scale, with half the nodes
    quad_gap = {k: 0.0 for k in keys}
    warn = []
    if chosen == "quadrature":
        n_min = min(n for n, c in zip(n_rule, (not law.is_discrete, noise is not None and not noise.is_discrete)) if c) \
            if cont else 0
        if cont and n_min < _MIN_CHECKED_NODES:
            warn.append(f"quadrature: {n_min} nodes per coordinate, not checked (the check with half the nodes needs "
                        f"at least {_MIN_CHECKED_NODES}); the integral over the law may be wrong by much more than "
                        "the indicator: use more nodes, or method='sampling'")
        elif cont:
            half_plan = quadrature_plan((n_rule[0] // 2, n_rule[1] // 2))
            half, _, _, _ = run(float(s[0]), pl=half_plan, bs=base_values(half_plan))
            for k in keys:
                quad_gap[k] = abs(half[k] - vals[k][0])
            # the gap between the first two scales, as in emergence, with a relative floor: an averaged bracket can be
            # nearly constant in s (Mehler, tanh against y + y²: 3e-11), while the rule with half the nodes, whose
            # error the check measures, is only good to about 1e-6 relatively
            bad = [n for n in _WEAK_PRINCIPAL
                   if quad_gap[_WEAK_KEYS[n]] > max(abs(vals[_WEAK_KEYS[n]][0] - vals[_WEAK_KEYS[n]][1]),
                                                    4.0 * rnds[_WEAK_KEYS[n]][0],
                                                    _FINITE_CHECK * max(abs(vals[_WEAK_KEYS[n]][0]),
                                                                        abs(vals[_WEAK_KEYS[n]][1])))]
            if bad:
                warn.append(f"quadrature of {', '.join(bad)}: the rules with all and with half the nodes differ at the "
                            "largest scale by more than the gap between the first two scales; use more nodes, "
                            "smoother functions, or method='sampling'")

    # covariances between scales and standard errors, under sampling
    covs, ses = {}, {}
    if sampled:
        for k in keys:
            Uk = np.array([r[1][k] / float(sc) for r, sc in zip(rows, s)])
            with np.errstate(over="ignore", invalid="ignore"):
                C = np.cov(Uk, ddof=1) / Uk.shape[1]
                C = 0.5 * (C + C.T)
            if not np.all(np.isfinite(C)):
                raise NonFiniteError("the covariance of the samples overflows; rescale the problem")
            covs[k] = C
            ses[k] = np.array([_stderr(u, 1) for u in Uk])
        for n in _WEAK_PRINCIPAL:
            k = _WEAK_KEYS[n]
            bad = [float(sc) for sc, r in zip(s, rows) if _tail(r[1][k] / float(sc)) > _TAIL]
            if bad:
                warn.append(f"{n}: the kurtosis of the samples is large at scale(s) {', '.join(f'{v:.3g}' for v in bad)}"
                            f" (√((κ − 1)/n) > {_TAIL:g}): the standard error is not reliable; use more samples, "
                            "smaller scales, or lighter tails")

    # --- limits, orders ------------------------------------------------------------------------------------------
    kept_se = {}
    limits, errors, orders = {}, {}, {}
    for name, k in _WEAK_KEYS.items():
        if k not in keys:
            continue
        C = covs.get(k)
        _, limits[name], errors[name] = _limit_of(name, vals[k], rnds[k], quad_gap[k], C, s, expansion, notes, kept_se,
                                                   apart=False, warn=warn if name in _WEAK_PRINCIPAL else None)
        orders[name] = fit_order(s, vals[k], rounding=rnds[k], covariance=C)

    if expansion is None:
        notes.append("the germ declares no expansion: no extrapolation, the limits are the values at the smallest "
                     "scale; the smallest scale of a second sequence (× 0.618) checks them")
        last2, acc2, rnd2, _ = run(float(s[-1]) * _SECOND_SEQUENCE)
        for name, k in _WEAK_KEYS.items():
            if k not in keys:
                continue
            gap = abs(vals[k][-1] - last2[k])
            tol = 2.0 * abs(vals[k][-1] - vals[k][-2]) + 4.0 * (rnds[k][-1] + rnd2[k])
            if sampled:
                # the same draws at both scales: the standard error of the difference, unit by unit
                diff = rows[-1][1][k] / float(s[-1]) - acc2[k] / (float(s[-1]) * _SECOND_SEQUENCE)
                tol += 4.0 * _stderr(diff, 1)
            if name in _WEAK_PRINCIPAL and gap > tol:
                warn.append(f"{name}: the two sequences of scales disagree ({vals[k][-1]:.6g} and {last2[k]:.6g}): the "
                            "limit may not exist")
            errors[name] += gap

    if lost:
        coords = sorted(lost)
        which = (f"coordinate {coords[0]}" if len(coords) == 1 else
                 "coordinates " + ", ".join(str(c) for c in coords))
        warn.append(f"increments of the germ are lost in x + increment ({which}): the points of the law are too large "
                    "for them in double precision, so the brackets miss them; centre the law, or use larger scales")

    # a law of X far from the mean of a Mehler germ, in mean square (the check of emergence, over the law)
    if q_law is not None and np.any(q_law > _MEHLER_DRIFT):
        warn.append(_law_drift_warning(q_law, float(s[0]), sampled))

    # floor of rounding, and the order against the expansion, for the principal brackets
    expected = {"scale": 1.0, "sqrt": 0.5}.get(expansion, 0.0)
    for name in _WEAK_PRINCIPAL:
        k = _WEAK_KEYS[name]
        v = vals[k]
        eff = rnds[k] + 2.0 * _U * np.abs(v)
        dd = np.abs(v[:-1] - v[1:])
        under = dd <= 4.0 * (eff[:-1] + eff[1:])
        if under[-1] and not np.all(under):
            warn.append(f"{name}: the differences between the smallest scales are not resolved against the rounding "
                        "indicator, while a larger one is: those scales may be below the floor of double precision; "
                        "compare with larger scales")
        o = orders[name]
        if o.resolved and ((o.order < expected - _ORDER_MARGIN) if expansion is not None else (o.order <= 0.0)):
            what = (f"below the order {expected:g} of the declared expansion" if expansion is not None
                    else "not positive: the values do not converge")
            warn.append(f"{name}: the observed order {o.order:.3g} is {what}; the scales may not yet be in the "
                        "asymptotic regime, or φ, χ may not be smooth enough; the limit is not reliable")
        elif o.resolved and expansion is not None and o.order > expected + _FAST_ORDER:
            hint = (" Under quadrature, a corner or a jump of φ or χ is no longer seen by the rule of the law once "
                    "√s times the noise falls below the spacing of its nodes, and the brackets fall to 0: use "
                    "method='sampling'." if chosen == "quadrature" else "")
            warn.append(f"{name}: the observed order {o.order:.3g} is far above the order {expected:g} of the declared "
                        f"expansion; the brackets fall faster than the germ allows, and the limit is not reliable."
                        + hint)

    for msg in warn:
        _scope.warn(msg, LimitWarning)        # the caller of weak_limits
    notes.extend(f"warning: {msg}" for msg in warn)

    # the symmetric bias is −energy, exactly, at every scale and in the limit
    table_values = {n: vals[_WEAK_KEYS[n]].copy() for n in _WEAK_KEYS if _WEAK_KEYS[n] in keys}
    table_values["symmetric"] = -table_values["energy"]
    limits["symmetric"] = -limits["energy"]
    errors["symmetric"] = errors["energy"]
    orders["symmetric"] = orders["energy"]
    stderrs, limit_stderrs = {}, {}
    if sampled:
        stderrs = {n: ses[_WEAK_KEYS[n]].copy() for n in _WEAK_KEYS if _WEAK_KEYS[n] in keys}
        stderrs["symmetric"] = stderrs["energy"].copy()
        limit_stderrs = {n: float(kept_se[n]) for n in _WEAK_KEYS if _WEAK_KEYS[n] in keys}
        limit_stderrs["symmetric"] = limit_stderrs["energy"]
    errors = {n: float(v) for n, v in errors.items()}
    order_names = [n for n in _WEAK_NAMES if n in table_values]
    for n in order_names:
        if not (math.isfinite(limits[n]) and math.isfinite(errors[n])):
            raise NonFiniteError(f"the {n} limit or its indicator is not finite (overflow); rescale the problem")
    for d_ in (table_values, errors, orders, stderrs, limit_stderrs):
        for k in list(d_):
            if k not in order_names:
                del d_[k]
    ordered = (lambda d_: _FrozenMap({n: d_[n] for n in order_names if n in d_}))
    scales_out = s.copy()
    return WeakLimits(scales=scales_out, table_values=ordered(table_values), theoretical=float(limits["theoretical"]),
                      practical=float(limits["practical"]), symmetric=float(limits["symmetric"]),
                      singular=float(limits["singular"]), energy=float(limits["energy"]),
                      theoretical_variance=(float(limits["theoretical_variance"]) if psi is not None else None),
                      practical_variance=(float(limits["practical_variance"]) if psi is not None else None),
                      fourth=float(limits["fourth"]), errors=ordered(errors), orders=ordered(orders),
                      stderrs=ordered(stderrs), limit_stderrs=ordered(limit_stderrs), method=chosen, n_evaluations=int(n_eval), notes=tuple(notes),
                      _kept=tuple(r[3] for r in rows) if keep_samples else None)


# ======================================================================================================================
# Finite forms and the Ornstein–Uhlenbeck semigroup
# ======================================================================================================================
_FINITE_NODES = 80              # Gauss–Hermite nodes per coordinate of finite_form in dimension 1 (fewer beyond)
_OU_NODES = 40                  # Gauss–Hermite nodes per coordinate of ou_semigroup up to dimension 3 (fewer beyond)
_FINITE_CHECK = 1e-6            # relative gap between n and n/2 nodes above which finite_form warns
_TINY = 2.0 ** -1022            # the smallest normal number: the time of a Mehler coupling is at least this


def _positive(value, name) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise InputError(f"{name} must be a positive number")
    v = float(value)
    if not (math.isfinite(v) and v > 0.0):
        raise InputError(f"{name} must be positive and finite")
    return v


class MehlerGauge:
    """One Mehler coupling (X, X̃) of reduced normals, X̃ = r X + √(1 − r²) Z, under its three parametrisations: the
    time ``tau`` = −2 log r of the Ornstein–Uhlenbeck semigroup (the value stored), the quadratic gauge ``scale`` =
    2(1 − r) = E(X̃ − X)², and the correlation ``r``.

    Build it with :meth:`from_scale`, :meth:`from_tau` or :meth:`from_noise` ("add a noise of variance η², then
    rescale": r = 1/√(1 + η²), τ = log(1 + η²)). The composition of two couplings multiplies the correlations, so that
    the times add (:meth:`compose`), not the quadratic gauges: two couplings at s = 0.04 give τ = 2 × 0.040405 and a
    quadratic gauge 0.0792, not 0.08. The conversions go through ``log1p`` and ``expm1``: ``scale``, ``one_minus_r``
    and ``tau`` keep their relative accuracy down to s = 1e-15; ``r`` = e^{−τ/2} is computed from the stored τ, so that
    its relative error is about 1 + τ/2 units in its last place (two at s = 1.99, τ = 10.6), and it carries no accuracy
    on 1 − r (there is no constructor from r for that reason). The time gauge of :func:`mehler` is ``tau``, its
    quadratic gauge ``scale``.
    """

    __slots__ = ("_tau",)

    def __init__(self, *args, **kwargs):
        raise TypeError("build a MehlerGauge with MehlerGauge.from_scale, from_tau or from_noise")

    @classmethod
    def _make(cls, tau) -> MehlerGauge:
        if not (math.isfinite(tau) and tau >= _TINY):
            raise InputError(f"the coupling is degenerate: its time τ = {tau!r} is not a positive normal number "
                             "(the scale, the time or the noise variance is too small, or infinite)")
        self = object.__new__(cls)
        object.__setattr__(self, "_tau", float(tau))
        return self

    def __setattr__(self, name, value):
        raise AttributeError("a MehlerGauge is immutable")

    def __delattr__(self, name):
        raise AttributeError("a MehlerGauge is immutable")

    def __reduce__(self):
        return (MehlerGauge.from_tau, (self._tau,))

    def __eq__(self, other):
        if not isinstance(other, MehlerGauge):
            return NotImplemented
        return other._tau == self._tau

    def __hash__(self):
        return hash(("MehlerGauge", self._tau))

    def __repr__(self) -> str:
        return f"MehlerGauge(tau={self._tau!r}, scale={self.scale!r})"

    @classmethod
    def from_scale(cls, scale) -> MehlerGauge:
        """The coupling of quadratic gauge s = E(X̃ − X)² = 2(1 − r), 0 < s < 2 (s = 2 is r = 0, an independent draw)."""
        s = _positive(scale, "scale")
        if not s < 2.0:
            raise InputError("the quadratic gauge of a Mehler coupling is below 2 (s = 2 is r = 0, τ = ∞)")
        return cls._make(-2.0 * math.log1p(-0.5 * s))

    @classmethod
    def from_tau(cls, tau) -> MehlerGauge:
        """The coupling of time τ > 0, r = e^{−τ/2}."""
        return cls._make(_positive(tau, "tau"))

    @classmethod
    def from_noise(cls, noise_variance) -> MehlerGauge:
        """The coupling of "add a noise of variance η², then rescale to variance 1": r = 1/√(1 + η²), τ = log(1 + η²)."""
        return cls._make(math.log1p(_positive(noise_variance, "noise_variance")))

    @property
    def tau(self) -> float:
        """The time −2 log r (the value stored)."""
        return self._tau

    @property
    def scale(self) -> float:
        """The quadratic gauge 2(1 − r) = −2 expm1(−τ/2)."""
        return -2.0 * math.expm1(-0.5 * self._tau)

    @property
    def one_minus_r(self) -> float:
        """1 − r = −expm1(−τ/2)."""
        return -math.expm1(-0.5 * self._tau)

    @property
    def r(self) -> float:
        """The correlation e^{−τ/2}, from the stored τ (relative error about 1 + τ/2 units in its last place; no
        accuracy on 1 − r)."""
        return math.exp(-0.5 * self._tau)

    def compose(self, other) -> MehlerGauge:
        """The coupling of this one followed, independently, by ``other``: r₁₂ = r₁r₂, τ₁₂ = τ₁ + τ₂."""
        if not isinstance(other, MehlerGauge):
            raise InputError("other must be a MehlerGauge")
        return MehlerGauge._make(self._tau + other._tau)


def _tau_of(tau) -> float:
    if isinstance(tau, MehlerGauge):
        return tau.tau
    return _positive(tau, "tau")


@dataclass(frozen=True)
class FiniteFormResult:
    """The result of :func:`finite_form` with ``full_output=True``: ``value`` (the float returned by default),
    ``method`` (``"quadrature"`` or ``"sampling"``), ``stderr`` (the standard error under sampling, None under
    quadrature), ``quadrature_error`` (the absolute gap between the rule and the rule with half the nodes; None under
    sampling or when the rule is not checked), ``rounding`` (the rounding indicator of the value) and ``notes`` (the
    method, and the text of every warning emitted)."""

    value: float
    method: str
    stderr: float | None
    quadrature_error: float | None
    rounding: float
    notes: tuple = ()


def finite_form(f, g=None, *, tau, dim=1, mean=0.0, std=1.0, method="auto", nodes=None, n_samples=1_000_000,
                seed=None, full_output=False):
    """The finite form of the Ornstein–Uhlenbeck semigroup of N(mean, std²): ℰ_τ[f, g] = ⟨f − P_τ f, g⟩/τ =
    E[(f(X̃) − f(X))(g(X̃) − g(X))]/(2τ), with X ~ N(m, σ²) and X̃ = m + r(X − m) + σ√(1 − r²) Z, r = e^{−τ/2}
    (``g=None``: g = f). ``tau`` is a positive number (the time of the semigroup) or a :class:`MehlerGauge`.

    It is computed by the second expression, so that ℰ_τ[f] ≥ 0 by construction. Properties (for f in L²): ℰ_τ[f]
    increases as τ decreases (to the Dirichlet form, ½ E|∇f|² σ², when f is in its domain); ℰ_τ[f] ≤ ‖f‖²/τ;
    ℰ_τ[T∘f] ≤ ℰ_τ[f] for T 1-Lipschitz, at every τ; on the normalised Hermite polynomials,
    ℰ_τ[h_q] = (1 − e^{−qτ/2})/τ. A sup over a finite grid of τ does not decide whether f is in the domain.

    ``method="quadrature"``: Gauss–Hermite in X and Z (``nodes`` per coordinate: 80 in dimension 1, fewer beyond, at
    most 10⁵ points), recomputed with half the nodes (from 4 nodes on; below, a ``LimitWarning`` says that the rule is
    not checked): a ``LimitWarning`` when the two differ by more than 1e-6 relatively, beyond the rounding. Gauss
    quadrature assumes a smooth f: on ``abs`` it is wrong by about 1 to 2.3 % with 80 nodes (−1 % at τ = 2, −2.2 % at τ = 0.03,
    +2.3 % at τ = 0.003), and the check does not always see it (at τ = 0.001, 20, 40 and 80 nodes agree on a
    value 1.4 % too large). A jump or a steep layer between the nodes that the increments of the coupling do not
    reach is seen in two cases: the value is below the exact lower bound ℰ_τ[f] ≥ (1 − e^{−τ/2}) Var f / τ, Var f on
    the same nodes (tanh(x/10⁻³) at τ = 10⁻⁴: 7.7·10⁻⁷¹, the bound being about 0.5), or every difference vanishes at
    the points of the rule while f (and g) is not constant on them (1{x > 0} at τ = 10⁻⁴: 0 instead of 15.9, both
    rules agreeing); a ``LimitWarning`` says so. Use ``method="sampling"``
    (``n_samples`` draws of (X, Z), ``seed``) for a function with a corner. ``"auto"``: the quadrature, when it has at
    most 10⁵ points and at least 4 nodes per coordinate (up to dimension 4 by default); the sampling otherwise, with a
    ``LimitWarning`` that gives its standard error. A ``LimitWarning`` also when the increments of the coupling are
    lost in x + increment, or when the rounding indicator of the differences is not small against the value (a τ too
    small for the points of the law in double precision). ``f`` and ``g`` receive the points with their axis last
    ((N,) in dimension 1, (dim, N) otherwise).

    Returns a float; with ``full_output=True``, a :class:`FiniteFormResult` that also gives the method, the standard
    error under sampling, the gap of the check with half the nodes under quadrature, the rounding indicator and the
    notes (the value is the same float).
    """
    with _scope.quiet():
        return _finite_form_impl(f, g, tau=tau, dim=dim, mean=mean, std=std, method=method, nodes=nodes,
                                 n_samples=n_samples, seed=seed, full_output=full_output)


def _finite_form_impl(f, g=None, *, tau, dim=1, mean=0.0, std=1.0, method="auto", nodes=None, n_samples=1_000_000,
                seed=None, full_output=False):
    if not callable(f) or (g is not None and not callable(g)):
        raise InputError("f and g must be callables")
    if not isinstance(full_output, bool):
        raise InputError("full_output must be True or False")
    t = _tau_of(tau)
    dim = _check_dim(dim)
    if method not in _METHODS:
        raise InputError(f"method must be one of {', '.join(_METHODS)}")
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral) or n_samples < 1:
        raise InputError("n_samples must be a positive integer")
    if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2):
        raise InputError("nodes must be an integer of at least 2 (per coordinate)")
    law = Law.normal(dim=dim, mean=mean, std=std)
    germ = mehler(dim=dim, mean=mean, std=std, gauge="time")
    gg = f if g is None else g
    n = nodes if nodes is not None else min(_FINITE_NODES, max(_MIN_NODES, int(math.floor(
        _MAX_NODES ** (1.0 / (2 * dim)) + 1e-9))))
    size = n ** (2 * dim)
    why_sampled = None
    if method == "auto":
        if size > _MAX_NODES:
            why_sampled = f"{size} points in the tensor product of {n} nodes per coordinate, more than {_MAX_NODES}"
        elif n < _MIN_CHECKED_NODES:
            why_sampled = (f"{n} nodes per coordinate, which the check with half the nodes cannot test (dimension "
                           f"{dim})")
        chosen = "sampling" if why_sampled else "quadrature"
    else:
        chosen = method

    def energy(plan):
        Yl = _layout(plan.Y, dim)
        base = {"phi": _evaluate(f, germ, Yl.copy(), True, offer=False),
                "chi": _evaluate(gg, germ, Yl.copy(), True, offer=False)}
        for v in base.values():
            if not np.all(np.isfinite(v)):
                raise NonFiniteError("f or g is not finite at some points of the law")
        lost = {}
        acc, rac, _, _ = _weak_scale(plan, t, germ=germ, phi=f, chi=gg, psi=None, base=base, vectorized=True,
                                     lost=lost, keep=False, chunk=_CHUNK)
        if plan.W is not None:
            mean_ = (lambda a: _sum_or_inf(plan.W * a))
        else:
            mean_ = (lambda a: _sum_or_inf(a) / plan.U)
        u = acc["en"]
        v = mean_(u) / t
        if not math.isfinite(v):
            raise NonFiniteError("the finite form overflows: rescale f or g")
        se = None if plan.W is not None else _stderr(u / t, 1)
        # every difference vanishes at the points while f (and g) is not constant on them: f changes between the
        # points, where the increments of the coupling do not reach (G60)
        blind = not np.any(u) and all(float(np.max(b)) > float(np.min(b)) for b in base.values())
        # the exact lower bound ℰ_τ[f] ≥ (1 − e^{−τ/2}) Var f / τ (each Hermite chaos q ≥ 1 contributes
        # (1 − e^{−qτ/2}) c_q²/τ), Var f on the same rule, with its rounding (G60); g given: no bound. Everything is
        # kept at the scale of f scaled to 1 (bound, rounding, and the value divided by s²): no square overflows,
        # whatever the amplitude of f; a function constant at the nodes has no bound
        low = None
        if plan.W is not None and g is None:
            ph = base["phi"]
            s = float(np.max(np.abs(ph))) if ph.size else 0.0
            if 0.0 < s < math.inf and float(np.max(ph)) > float(np.min(ph)):
                q = ph / s
                m_ = float(np.sum(plan.W * q))
                var = float(np.sum(plan.W * (q - m_) ** 2))
                c = -math.expm1(-0.5 * t) / t
                if math.isfinite(var) and math.isfinite(c) and var > 0.0:
                    low = (c * var, c * 8.0 * _U * float(np.sum(plan.W * q * q)), s)
        return v, mean_(rac["en"]) / t, mean_(rac["en1"]) / t, lost, se, blind, low

    def rounding(v, rnd1, lost):
        if lost:
            return (f"finite_form: increments of the coupling are lost in x + increment at τ = {t:.3g}: the points "
                    "of the law are too large for them in double precision, and the form misses them; use a larger "
                    "τ, or centre the law")
        if rnd1 > _FINITE_CHECK * abs(v):
            return (f"finite_form: the rounding indicator {rnd1:.3g} is not small against the value {v:.6g} at "
                    f"τ = {t:.3g}: the differences f(X̃) − f(X) keep few digits in double precision; use a larger τ, "
                    "or centre the law")
        return None

    def plan_of(k):
        Yn, Wy = law._package_nodes(k)
        Zn, Wz = Law.normal(dim=dim).nodes(k)
        my, mz = Wy.size, Wz.size
        return _WeakPlan(np.repeat(Yn, mz, axis=1), Z=np.tile(Zn, (1, my)), W=np.repeat(Wy, mz) * np.tile(Wz, my),
                         mode="quadrature")

    msgs = []
    se = quad_error = None
    if chosen == "quadrature":
        if size > _MAX_NODES:
            raise InputError(f"{size} points in the tensor product (at most {_MAX_NODES}): use fewer nodes, or "
                             "method='sampling'")
        val, rnd, rnd1, lost, _, blind, low = energy(plan_of(n))
        about = f"quadrature: Gauss–Hermite, {n} nodes per coordinate of X and of Z ({size} points)"
        msg = rounding(val, rnd1, lost)
        if msg:
            msgs.append(msg)
        if blind and not lost:                           # increments lost in x + increment: that warning says it
            who, diff = ("f is", "(f(X̃) − f(X))²") if g is None else ("f and g are", "(f(X̃) − f(X))(g(X̃) − g(X))")
            reach = float(np.max(np.atleast_1d(np.asarray(std, dtype=float)))) * math.sqrt(-math.expm1(-t))
            msgs.append(f"finite_form: every product {diff} vanishes at the {size} points of the quadrature, but "
                        f"{who} not constant on them: the function changes between the nodes, where the increments of "
                        f"the coupling (σ√(1 − e^(−τ)) = {reach:.3g}) do not reach it (a jump, or a layer thinner "
                        "than the nodes), and the value 0 is not established; use method='sampling'")
        elif low is not None and not lost and low[0] - val / low[2] / low[2] > (
                _FINITE_CHECK * low[0] + 4.0 * (rnd / low[2] / low[2] + low[1])):
            reach = float(np.max(np.atleast_1d(np.asarray(std, dtype=float)))) * math.sqrt(-math.expm1(-t))
            bound = low[0] * low[2] * low[2]
            shown = f"{bound:.6g}" if math.isfinite(bound) else f"{low[0] * low[2]:.6g} × {low[2]:.6g}"
            msgs.append(f"finite_form: the value {val:.6g} is below the exact lower bound (1 − e^(−τ/2)) Var f / τ = "
                        f"{shown} (Var f on the same nodes): the quadrature does not resolve the changes of f at "
                        f"the scale of the increments of the coupling (σ√(1 − e^(−τ)) = {reach:.3g}); use "
                        "method='sampling'")
        if n < _MIN_CHECKED_NODES:
            msgs.append(f"finite_form: {n} nodes per coordinate, not checked (the check with half the nodes needs at "
                        f"least {_MIN_CHECKED_NODES}); the value may be wrong by much: use more nodes, or "
                        "method='sampling'")
        else:
            half, rnd_h, _, _, _, _, _ = energy(plan_of(n // 2))
            gap = abs(half - val)
            quad_error = float(gap)
            if gap > _FINITE_CHECK * max(abs(val), abs(half)) + 4.0 * (rnd + rnd_h):
                msgs.append(f"finite_form: {n} and {n // 2} nodes per coordinate differ by {gap:.3g} "
                            f"({gap / max(abs(val), abs(half)):.2g} relatively): f or g may not be smooth enough for "
                            "Gauss quadrature; use method='sampling'")
    else:
        if n_samples < _WEAK_MIN_SAMPLES_LIGHT:
            raise InputError(f"n_samples must be at least {_WEAK_MIN_SAMPLES_LIGHT} under sampling")
        s_y, s_z = _seed_sequence(seed).spawn(2)
        U = int(n_samples)
        Y = law.sample(U, rng=np.random.default_rng(s_y))
        Z = Law.normal(dim=dim).sample(U, rng=np.random.default_rng(s_z))
        val, rnd, rnd1, lost, se, _, _ = energy(_WeakPlan(Y, Z=Z, mode="plain"))
        about = f"sampling: {U} draws of (X, Z), plain means"
        if why_sampled:
            msgs.append(f"finite_form: sampling instead of the quadrature ({why_sampled}): the value has a standard "
                        f"error of {se:.3g}" + (f" ({se / abs(val):.2g} relatively)" if val != 0 else "")
                        + "; give method='sampling' to silence this warning")
        msg = rounding(val, rnd1, lost)
        if msg:
            msgs.append(msg)
    for m in msgs:
        _scope.warn(m, LimitWarning)
    if full_output:
        return FiniteFormResult(value=float(val), method=chosen, stderr=None if se is None else float(se),
                                quadrature_error=quad_error, rounding=float(rnd),
                                notes=(about,) + tuple(f"warning: {m}" for m in msgs))
    return float(val)


def ou_semigroup(f, *, tau, at, mean=0.0, std=1.0, nodes=None) -> float:
    """P_τ f(x) = E f(e^{−τ/2} x + √(1 − e^{−τ}) Z), Z ~ N(0, I), the Ornstein–Uhlenbeck (Mehler) semigroup of the
    reduced normal law, at the point ``at`` (a number, or a vector), by Gauss–Hermite quadrature (``nodes`` per
    coordinate, at least 2: by default 40 up to dimension 3, fewer beyond, 3 in dimensions 9 and 10; at most 10⁵
    points in all, so that beyond dimension 10 the default is refused and ``nodes=2`` is possible up to dimension 16).
    ``tau``: a positive number or a :class:`MehlerGauge`. On the normalised Hermite polynomials P_τ h_q = e^{−qτ/2}
    h_q. ``f`` receives the points with their axis last.

    The rule is checked with half the nodes (from 4 nodes per coordinate on): a ``LimitWarning`` when the two values
    differ by more than 1e-6 relatively, beyond 4 times their rounding indicators (2u Σ|wᵢ f(xᵢ)|, which does not
    bound the error of f itself); with 2 or 3 nodes, a ``LimitWarning`` says that the rule is not checked (t⁴ at
    τ = 1 with 2 nodes is wrong by 67 %). The check costs the evaluations of the half rule, and it is a precaution,
    not a proof of accuracy.

    With ``mean`` m and ``std`` σ (numbers, or vectors of the dimension of ``at``; σ > 0), the semigroup of the
    normal law N(m, σ²) with independent coordinates and Γ[xᵢ] = σᵢ²: P_τ f(x) = E f(m + e^{−τ/2}(x − m) +
    σ√(1 − e^{−τ}) Z), with the centre written x + (1 − e^{−τ/2})(m − x) when e^{−τ/2} ≥ ½ and m + e^{−τ/2}(x − m)
    otherwise (no cancellation at short or long times), and the same rule and check; a ``LimitWarning`` when the
    centre still cancels between large terms (x and m large and opposite), which the check cannot see. The defaults
    (0 and 1) take the reduced path itself, unchanged."""
    with _scope.quiet():
        return _ou_semigroup_impl(f, tau=tau, at=at, mean=mean, std=std, nodes=nodes)


def _ou_semigroup_impl(f, *, tau, at, mean=0.0, std=1.0, nodes=None) -> float:
    if not callable(f):
        raise InputError("f must be a callable")
    t = _tau_of(tau)
    if isinstance(at, bool):
        raise InputError("at must be a number or a vector of numbers")
    _no_complex(at, "at")
    try:
        x = np.array(at, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("at must be a number or a vector of numbers") from exc
    if x.ndim > 1:
        raise InputError("at must be a number or a vector of numbers (one point)")
    x = x.reshape(-1)
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise InputError("at must be finite (a number, or a vector of numbers)")
    d = x.size
    m_ = _params(mean, d, "mean")
    sd_ = _params(std, d, "std", positive=True)
    affine = not (np.all(m_ == 0.0) and np.all(sd_ == 1.0))
    if nodes is None:
        nodes = min(_OU_NODES, max(_MIN_NODES, int(math.floor(_MAX_NODES ** (1.0 / d) + 1e-9))))
    if isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2:
        raise InputError("nodes must be an integer of at least 2 (per coordinate)")
    if int(nodes) ** d > _MAX_NODES:
        raise InputError(f"{int(nodes) ** d} points (at most {_MAX_NODES}): use fewer nodes")
    if affine:
        with np.errstate(all="ignore"):
            al = -math.expm1(-0.5 * t)                      # 1 − e^{−τ/2}
            if al <= 0.5:
                centre = x + al * (m_ - x)
                t1, t2 = np.abs(x), np.abs(al * (m_ - x))
            else:
                centre = m_ + math.exp(-0.5 * t) * (x - m_)
                t1, t2 = np.abs(m_), np.abs(math.exp(-0.5 * t) * (x - m_))
            spread = sd_ * math.sqrt(-math.expm1(-t))
            # rounding of the centre, 2u(t1 + 2 t2) plus two absolute subnormal roundings, compared with
            # 1e-8·max(|centre|, spread) after a common scaling (no overflow of the sum, no underflow of the bounds)
            M = np.maximum(np.maximum(t1, t2), np.maximum(np.abs(centre), spread))
            M = np.where(M > 0.0, M, 1.0)
            rel = 2.0 * _U * (t1 / M + 2.0 * (t2 / M)) + 2.0 * _MIN_SUB / M
            lost = rel > 1e-8 * (np.maximum(np.abs(centre), spread) / M)
            cerr = rel * M
        if np.any(lost):
            _scope.warn("ou_semigroup: the centre m + e^{−τ/2}(x − m) of the points cancels between large terms; "
                        f"its rounding (up to {float(np.max(cerr)):.3g}) is not small beside the centre and the spread "
                        "of the points, and the check with half the nodes does not see it: rescale the variable",
                        LimitWarning)

    def rule(k):
        Z, W = Law.normal(dim=d).nodes(k)
        with np.errstate(all="ignore"):
            if affine:
                Xt = centre[:, None] + spread[:, None] * Z
            else:
                Xt = math.exp(-0.5 * t) * x[:, None] + math.sqrt(-math.expm1(-t)) * Z
            v = _call(f, _layout(Xt, d), W.size, True, None, offer=False)
        if not np.all(np.isfinite(v)):
            raise NonFiniteError("f is not finite at some points of the quadrature")
        out = _sum_or_inf(W * v)
        if not math.isfinite(out):
            raise NonFiniteError("P_τ f overflows: rescale f")
        return out, 2.0 * _U * _fsum(np.abs(W * v))

    n = int(nodes)
    out, rnd = rule(n)
    if n < _MIN_CHECKED_NODES:
        _scope.warn(f"ou_semigroup: {n} nodes per coordinate, not checked (the check with half the nodes needs at "
                    f"least {_MIN_CHECKED_NODES}); the value may be wrong by much: use more nodes", LimitWarning)
    else:
        half, rnd_h = rule(n // 2)
        gap = abs(out - half)
        if gap > _FINITE_CHECK * max(abs(out), abs(half)) + 4.0 * (rnd + rnd_h):
            _scope.warn(f"ou_semigroup: {n} and {n // 2} nodes per coordinate differ by {gap:.3g} "
                        f"({gap / max(abs(out), abs(half)):.2g} relatively): f may not be smooth enough for Gauss "
                        "quadrature at this point; use more nodes", LimitWarning)
    return float(out)
