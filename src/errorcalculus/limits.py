"""Layer 2: limits. From an error germ to (Γ, A).

A germ is given (a law of the error, or a perturbed simulator); the scale goes to 0; the result is (Γ, A), with a
measured order of convergence.

The germ perturbs a point x into x̃ at a scale s = ε² (the gauge of :func:`~errorcalculus.compare_methods`): for
the additive germ, x̃ = x + s·b + √s·L z. Then, with Δ = F(x̃) − F(x),

    E[Δ]/s → A[F](x)   and   E[Δ²]/s → Γ[F](x)   as s → 0,

the bias (generator) and the error variance of F at x (Bouleau 2003, chap. I § 2.1, p. 3, and chap. II, eq. (13),
p. 27). :func:`emergence` computes the two quotients at several scales, by Gauss quadrature of the noise, measures the
order of convergence (:func:`fit_order`), extrapolates to s = 0, and returns an indicator of the error of the limit.

**The method is Bouleau's.** N. Bouleau, *The Mathematics of Errors*, Springer, 2021, section 11.1 "The Bias Simulated
by Clusters", p. 249–251: draw points in a neighbourhood of x, average F(X) − F(x), and take the equivalent as the size
of the neighbourhood goes to 0; section 18.2.1, p. 406, leaves open which distribution to take for the points. Here that
distribution is an input (a :class:`Germ`, with its noise a :class:`Law`); what this module adds is the germ as an
argument, the measured order, the extrapolation and the error indicators. A centred noise of any law gives only the
curvature part ½ tr(C ∇²F) of A, plus the drift of the germ: Γ depends on the noise only through its covariance, A
also through its mean at order s, so that two germs with the same Γ may have different biases (the Ornstein–Uhlenbeck
germ :func:`mehler` adds the drift −x/2).

A number is not a proof: a convergent quotient does not show that the limit exists for every function, nor that the
error structure is closable. Nothing here is called ``closable`` or ``is_dirichlet``.

This module is in development: the sampling estimators, the averaged limits and the finite forms of the
Ornstein–Uhlenbeck semigroup come later.
"""

from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass, field

import numpy as np

from ._array import QuantityArray
from ._core import Quantity
from .compare import _fsum, _Inputs
from .errors import GermError, InputError, LimitWarning, NonFiniteError

__all__ = ["Law", "Germ", "additive", "mehler", "emergence", "Emergence", "ScaleResult", "fit_order", "OrderFit",
           "GermError", "LimitWarning"]

_U = 2.0 ** -53                 # unit roundoff of binary64
_MAX_NODES = 100_000            # largest number of quadrature nodes (tensor product)
_DEFAULT_NODES = 20             # nodes per dimension in dimension 1
_MIN_NODES = 3                  # nodes per dimension at least (degree 5 exact)
_MIN_CHECKED_NODES = 4          # the check with half the nodes needs at least 2 of them
_ORDER_MARGIN = 0.1             # an observed order below that of the expansion by more than this is warned
_LOST_FLOOR = 2.0 ** -26        # increments below this fraction of the largest of their coordinate: not checked for loss
_FLAG_TOL = 1e-12               # tolerance of the computed properties of a discrete law
_GEOMETRIC_TOL = 1e-9           # relative tolerance on the ratio of geometric scales
_SECOND_SEQUENCE = 0.618        # factor of the second sequence of scales (germs without a declared expansion)
_RELIABLE = 2.0 ** -20          # relative size of an error indicator above which a "constant" sequence is suspect
_CHUNK = 1 << 18                # points per vectorised call of func


# ======================================================================================================================
# Laws
# ======================================================================================================================
def _check_dim(dim, name="dim") -> int:
    if isinstance(dim, bool) or not isinstance(dim, numbers.Integral) or dim < 1:
        raise InputError(f"{name} must be a positive integer")
    return int(dim)


def _params(value, dim, name, *, positive=False) -> np.ndarray:
    """A scalar or a vector of length dim, finite (and positive), as a float vector of length dim."""
    try:
        a = np.asarray(value, dtype=float)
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
        x, w = np.polynomial.laguerre.laggauss(n)
        z = x - 1.0
    else:  # signs: the law itself, two points
        z, w = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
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
        identity (``reduced``: Cov z = I within 1e-12·max(1, E zᵢ²); ``centred``: E z = 0 within
        1e-12·max(1, √E zᵢ²))."""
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
        m2 = max(1.0, max(math.fsum(w * row * row) for row in P))
        centred = bool(np.all(np.abs(mean) <= _FLAG_TOL * math.sqrt(m2)))
        C = (P - mean[:, None]) * w @ (P - mean[:, None]).T
        reduced = bool(np.max(np.abs(C - np.eye(P.shape[0]))) <= _FLAG_TOL * m2)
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

    # --- rules and draws ------------------------------------------------------------------------------------------
    def nodes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Nodes (dim, m) and weights (m,), of sum 1: the Gauss rule of n nodes per coordinate (Hermite, Legendre,
        Laguerre), tensor product over the coordinates; a discrete law returns its own points (n is ignored)."""
        if self._kind == "sampler":
            raise GermError("a law given by a sampler has no quadrature rule")
        if self._kind == "discrete":
            return self._points.copy(), self._weights.copy()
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
            z = np.asarray(self._sampler(rng, (self._dim, size)), dtype=float)
            if z.shape != (self._dim, size) or not np.all(np.isfinite(z)):
                raise GermError(f"the sampler must return finite values of shape {(self._dim, size)}")
            return z
        if self._kind == "discrete":
            idx = rng.choice(self._weights.size, size=size, p=self._weights / self._weights.sum())
            return self._points[:, idx].copy()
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

    def _perturb_and_increment(self, X, z, s):
        """x̃ and, for a germ of the factories, its increment D (None otherwise), from one evaluation of D."""
        if self._increment is None:
            return self.perturb(X, z, s), None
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
        return (f"Germ({self._name or 'user'}, dim={self._dim}, noise={self._noise!r}, "
                f"expansion={self._expansion!r})")

    @classmethod
    def from_inputs(cls, inputs, *, noise=None) -> Germ:
        """The additive germ x̃ = x + s·b + √s·L z of the inputs of a model: x their values, b their biases (0 in a
        first-order model), L their sharps, z a centred reduced noise on their k sources (normal by default).

        ``inputs`` is a list of arguments, each an input or an array of inputs of one model, as for
        :func:`~errorcalculus.compare_methods`; the function given to :func:`emergence` then receives one argument per
        element of ``inputs``, as numbers or arrays with the axis of the points last, and ``at`` is not given.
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
        X = np.asarray(x, dtype=float)
        s = float(scale)
        with np.errstate(all="ignore"):
            if self._noise is None:
                if z is not None:
                    raise GermError("this germ has no noise: z must be None")
                out = self._perturb(X, s)
            else:
                out = self._perturb(X, np.asarray(z, dtype=float), s)
        try:
            out = np.asarray(out, dtype=float)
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
        if self._noise is None:
            return self.perturb(X, None, s)
        z = self._noise.sample(int(size), rng=np.random.default_rng(seed))
        return self.perturb(X, z[0] if self._noise.dim == 1 else z, s)


def _check_noise(noise, k) -> None:
    if not isinstance(noise, Law):
        raise InputError("noise must be a Law")
    if noise.dim != k:
        raise GermError(f"the noise has dimension {noise.dim}, and the germ needs {k} (one per error source)")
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


def _point(at, dim) -> np.ndarray:
    """The point x as a float vector of length dim."""
    if isinstance(at, bool) or isinstance(at, (Quantity, QuantityArray)):
        raise InputError("the point must be a number (dimension 1) or a vector of numbers")
    try:
        x = np.array(at, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("the point must be a number (dimension 1) or a vector of numbers") from exc
    if dim == 1 and x.ndim == 0:
        x = x.reshape(1)
    if x.shape != (dim,):
        raise InputError(f"the point must be {'a number' if dim == 1 else f'a vector of {dim} numbers'}, got shape "
                         f"{x.shape}")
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
    noise is symmetric, of √s otherwise (``expansion`` is set accordingly).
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
        try:
            sd = np.asarray(std, dtype=float)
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
        try:
            Lm = np.asarray(sharp, dtype=float)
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
        v = np.asarray(f(X), dtype=float)
    except (TypeError, ValueError) as exc:
        raise GermError(f"{what} must return real numbers") from exc
    if v.shape != tuple(shape):
        raise GermError(f"{what} must return the shape {tuple(shape)}, got {v.shape}")
    return v


def mehler(*, dim=1, mean=0.0, std=1.0, gauge="quadratic") -> Germ:
    """The Ornstein–Uhlenbeck (Mehler) germ x̃ = m + r(x − m) + σ√(1 − r²) z, z normal, which keeps the law N(m, σ²).

    ``gauge="quadratic"``: r = 1 − s/2, so that E(x̃ − x)² = σ² s per coordinate under that law; it requires s < 2.
    ``gauge="time"``: r = e^{−s/2}, s being the time of the semigroup. Both have the same limits,
    Γ[F] = Σ σᵢ² (∂ᵢF)² and A[F] = ½ Σ (σᵢ² ∂ᵢᵢF − (xᵢ − mᵢ) ∂ᵢF) (Bouleau 2003, chap. II, eq. (10)–(13), p. 27), since
    the time is s + s²/4 + O(s³) in the quadratic gauge. The moments divided by s expand in powers of s. 1 − r² is
    computed as s(1 − s/4) (quadratic) or −expm1(−s) (time), without passing through r.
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


def _vector(v, name) -> np.ndarray:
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
        C = np.array(covariance, dtype=float)
        if C.shape != (m, m) or not np.all(np.isfinite(C)):
            raise InputError(f"covariance must be a finite matrix {m} × {m}")
        if np.max(np.abs(C - C.T)) > 1e-12 * max(float(np.max(np.abs(C))), 1e-300):
            raise InputError("covariance must be symmetric")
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


@dataclass(frozen=True, eq=False)
class Emergence:
    """The result of :func:`emergence`: estimates per scale, estimated limits, error indicators and observed orders.

    ``bias`` is the **theoretical** bias A[F](x), the limit of E[Δ]/s seen from x: other biases (practical,
    symmetric) are averaged quantities, and the bias depends on the germ (two germs of the same Γ may differ in A).
    ``gamma`` is the limit of the non-centred second moment E[Δ²]/s. Each limit is the extrapolation to s = 0 when the
    germ declares its expansion (``*_extrapolated``), otherwise the value at the smallest scale (``*_finest``).
    ``gamma_error`` and ``bias_error`` are indicators, not proven bounds: the larger gap between the extrapolation
    over all scales and those over all but the largest or all but the smallest, plus the rounding and the quadrature
    error carried by the weights; without a declared expansion, the gap between the two smallest scales, the rounding,
    the quadrature error and the gap to the smallest scale of a second sequence.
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

    @property
    def scales(self) -> np.ndarray:
        return np.array([r.scale for r in self.results])

    def against(self, *, gamma=None, bias=None) -> dict:
        """Convergence towards known limits (a closed form, or the error calculus of layer 1): the observed order of
        the gap to each target (``gamma_order``, ``bias_order``, :class:`OrderFit`) and the gap of the estimated limit
        (``gamma_gap``, ``bias_gap``). A key is present only for a target given."""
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
            out[f"{name}_order"] = fit_order(s, values, limit=float(target), rounding=list(rnd))
            out[f"{name}_gap"] = getattr(self, name) - float(target)
        return out

    def table(self) -> str:
        """One line per scale, then the limits, their error indicators and the observed orders (in s)."""
        head = (f"{'scale':>11} {'bias_rate':>16} {'second_moment':>16} {'variance_rate':>16} {'fourth_rate':>12} "
                f"{'rounding':>10}")
        lines = [head, "-" * len(head)]
        for r in self.results:
            lines.append(f"{r.scale:>11.4g} {r.bias_rate:>16.10g} {r.second_moment_rate:>16.10g} "
                         f"{_fmt(r.variance_rate, 16, '.10g')} {_fmt(r.fourth_rate, 12, '.4g')} {r.rounding:>10.2g}")
        lines.append(f"limit: A = {self.bias:.12g} ± {self.bias_error:.2g}   Γ = {self.gamma:.12g} ± "
                     f"{self.gamma_error:.2g}   ({'extrapolated' if self.gamma_extrapolated is not None else 'finest'})")
        lines.append(f"order in s: A {_fmt_order(self.bias_order)}   Γ {_fmt_order(self.gamma_order)}")
        return "\n".join(lines)


def _fmt(v, width, spec) -> str:
    return f"{'-':>{width}}" if v is None else f"{v:>{width}{spec}}"


def _fmt_order(o: OrderFit) -> str:
    return f"{o.order:.3f}" if o.resolved else f"not resolved ({o.reason})"


# ======================================================================================================================
# Evaluation of func
# ======================================================================================================================
def _evaluate(func, germ: Germ, X: np.ndarray, vectorized: bool) -> np.ndarray:
    """F at the points X (layout of the germ: (N,) or (dim, N)), one value per point."""
    with np.errstate(all="ignore"):
        if germ._inputs is not None:
            inp = germ._inputs
            X2 = X.reshape(inp.n, -1)
            return _call(lambda A: func(*inp.args_from_values(A)), X2, X2.shape[1], vectorized,
                         lambda A, t: func(*[(float(a) if np.ndim(a) == 0 else a)
                                             for a in inp.args_from_values(A[:, t])]))
        N = X.shape[-1]
        if X.ndim == 1:
            return _call(func, X, N, vectorized, lambda A, t: func(float(A[t])))
        return _call(func, X, N, vectorized, lambda A, t: func(A[:, t].copy()))


def _call(vec, X, N, vectorized, one) -> np.ndarray:
    out = np.empty(N)
    if vectorized:
        for start in range(0, N, _CHUNK):
            stop = min(start + _CHUNK, N)
            r = vec(X[..., start:stop])
            out[start:stop] = _as_values(r, stop - start)
    else:
        for t in range(N):
            out[t] = _as_values(one(X, t), 1)[0]
    return out


def _as_values(r, n) -> np.ndarray:
    if isinstance(r, (Quantity, QuantityArray)):
        raise InputError("func returned a quantity on plain numbers: write it with NumPy or with the functions of "
                         "errorcalculus, which return plain NumPy results on numbers")
    try:
        a = np.asarray(r, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("func must return real numbers") from exc
    if a.ndim == 0 and n == 1:
        return a.reshape(1)
    if a.ndim == 0:
        raise InputError(f"with vectorized=True, func returned a single number for {n} points; it must keep the axis "
                         "of the points (the last one), or pass vectorized=False")
    if a.shape != (n,):
        raise InputError(f"func must return one value per point (shape ({n},), got {a.shape}); a vector output is not "
                         "supported")
    return a


# ======================================================================================================================
# emergence
# ======================================================================================================================
_METHODS = ("auto", "quadrature", "sampling")
_REDUCTIONS = ("auto", "pairs", "control", "none")


def _default_nodes(k) -> int:
    return min(_DEFAULT_NODES, max(_MIN_NODES, int(math.floor(_MAX_NODES ** (1.0 / k) + 1e-9))))


def _sum_or_inf(a) -> float:
    """The correctly rounded sum of ``a``, or inf if its terms or the sum overflow (never an exception)."""
    try:
        return _fsum(a)
    except (ValueError, OverflowError):
        return math.inf


class _Scale:
    """The raw numbers of one scale (internal)."""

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
        dmax = float(np.max(np.abs(delta))) if delta.size else 0.0
        Dmax = float(np.max(np.abs(D)))
        R = float(np.max(np.abs(Fv)))
        if dmax > 0.0:
            R += xnorm * Dmax / dmax
        self.rounding = _U * R / s
        self.gamma_rounding = 2.0 * _U * R * Dmax / s
        self.F = Fv
        self.W = W


def emergence(func, germ, *, at=None, scales=None, method="auto", nodes=None, n_samples=200_000, seed=None,
              variance_reduction="auto", keep_samples=True, vectorized=True) -> Emergence:
    """(Γ, A) of ``func`` at the point ``at``, as the limits of E[Δ²]/s and E[Δ]/s when the scale s of ``germ`` goes
    to 0 (Δ = F(x̃) − F(x)), with the observed orders of convergence and error indicators.

    ``at``: a number, or a vector for a germ of dimension > 1 (not given for a germ built by
    :meth:`Germ.from_inputs`, whose inputs carry the point). ``scales``: at least 3, positive, strictly decreasing and
    geometric; by default 1e-2/4^k, k = 0…3, and k = 0…5 for a germ whose expansion is in √s (an asymmetric noise:
    its moments grow fast, and the largest nodes reach far). They are in the units of the germ: √s·L must be small
    compared with the scale on which F varies.

    ``method="quadrature"`` integrates the noise by its Gauss rule (``nodes`` per coordinate, at least 2: 20 in
    dimension 1, fewer beyond, at most 10⁵ nodes in all), and checks it at the largest scale with half the nodes (from
    4 nodes on; below, a note says that the rule is not checked); ``"auto"`` chooses it
    whenever the noise has a rule of at most 10⁵ nodes. The sampling estimators (``n_samples``, ``seed``,
    ``variance_reduction``) are not implemented in this version. A germ without noise is evaluated once per scale.

    The limits are extrapolated to s = 0 when the germ declares its expansion (in powers of s or of √s); the error
    indicators add the larger gap between the extrapolation over all scales and those over all but one end (the gap
    without the smallest scale is a fixed multiple of the gap without the largest, t₀/t_{m−1} with t = s or √s: the
    indicator is that gap enlarged by a margin, not two independent checks, and it is not a bound), the rounding
    (:class:`ScaleResult`), and the quadrature error carried by the weights. For a germ of :func:`additive`,
    :func:`mehler` or :meth:`Germ.from_inputs`, a ``LimitWarning`` says when increments are lost in x + increment
    (x too large for them in double precision). In double precision the error of the bias
    has a floor: decreasing s below about 1e-8 (in the units of the germ) makes it worse, and a
    :class:`~errorcalculus.LimitWarning` says so. A ``LimitWarning`` also says when an observed order is below the
    order of the declared expansion by more than 0.1 (or is not positive, without an expansion): the scales are then
    not in the asymptotic regime, F is not smooth enough at x, or rounding passes for a difference; and when an
    extrapolated Γ is negative beyond its indicator. ``func`` receives the perturbed points with the axis of the points
    last (``vectorized=True``) or one point at a time, and returns a scalar per point.
    """
    if not callable(func):
        raise InputError("func must be a callable")
    if not isinstance(germ, Germ):
        raise InputError("germ must be a Germ (see additive, mehler, Germ.from_inputs)")
    if method not in _METHODS:
        raise InputError(f"method must be one of {', '.join(_METHODS)}")
    if variance_reduction not in _REDUCTIONS:
        raise InputError(f"variance_reduction must be one of {', '.join(_REDUCTIONS)}")
    if not isinstance(keep_samples, bool) or not isinstance(vectorized, bool):
        raise InputError("keep_samples and vectorized must be True or False")
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral) or n_samples < 1:
        raise InputError("n_samples must be a positive integer")
    noise = germ.noise
    if noise is None and variance_reduction not in ("auto", "none"):
        raise GermError("a germ without noise has no variance reduction")
    if germ._inputs is not None:
        if at is not None:
            raise InputError("a germ built from inputs carries the point (their values): do not give at")
        x = germ._inputs.x.copy()
    else:
        if at is None:
            raise InputError("at is required (the point x)")
        x = _point(at, germ.dim)
    s = _check_scales(_default_scales(germ.expansion) if scales is None else scales, least=3, geometric=True)
    if nodes is not None and (isinstance(nodes, bool) or not isinstance(nodes, numbers.Integral) or nodes < 2):
        raise InputError("nodes must be an integer of at least 2 (per coordinate): one node puts every point at the "
                         "mean of the noise")

    notes = list(germ._inputs.notes()) if germ._inputs is not None else []
    # --- choice of the method -----------------------------------------------------------------------------------
    if noise is None:
        chosen = "quadrature"
        notes.append("germ without noise: one evaluation per scale")
        if method == "sampling":
            notes.append("method='sampling' has no effect on a germ without noise")
        Z = W = None
        n = None
    else:
        if noise.has_quadrature:
            n = None if noise.is_discrete else (nodes if nodes is not None else _default_nodes(noise.dim))
            size = noise._weights.size if noise._kind == "discrete" else (
                2 ** noise.dim if noise._kind == "signs" else n ** noise.dim)
        else:
            n, size = None, None
        if method == "auto":
            chosen = "quadrature" if size is not None and size <= _MAX_NODES else "sampling"
        else:
            chosen = method
        if chosen == "quadrature":
            if not noise.has_quadrature:
                raise GermError("this noise is given by a sampler: it has no quadrature rule (method='sampling')")
            Z, W = noise.nodes(n if n is not None else 1)
            if noise.is_discrete:
                notes.append(f"quadrature: the noise is discrete, its {W.size} points (exact)")
            else:
                notes.append(f"quadrature: Gauss rule, {n} nodes per coordinate ({W.size} in all)")
        else:
            raise NotImplementedError("the sampling estimators are not implemented in this version: use "
                                      "method='quadrature' with a noise that has a quadrature rule")
    if noise is not None and variance_reduction not in ("auto", "none"):
        notes.append(f"variance_reduction={variance_reduction!r} has no effect under quadrature")

    # --- evaluations --------------------------------------------------------------------------------------------
    n_eval = 0
    F0 = _evaluate(func, germ, _replicate(x, 1), vectorized)[0]
    n_eval += 1
    if not math.isfinite(F0):
        raise NonFiniteError("func is not finite at the point x")
    xnorm = float(np.max(np.abs(x)))
    lost = {}            # coordinate -> scales at which an increment of the germ was lost in x + D

    def one_scale(sc, Zq, Wq):
        nonlocal n_eval
        if Zq is None:
            X0 = _replicate(x, 1)
            Xt, D = germ._perturb_and_increment(X0, None, sc)
            Wq = np.ones(1)
        else:
            X0 = _replicate(x, Wq.size)
            Xt, D = germ._perturb_and_increment(X0, Zq[0] if Zq.shape[0] == 1 else Zq, sc)
        delta = Xt - X0
        if not np.all(np.isfinite(Xt)):
            raise NonFiniteError(f"the germ is not finite at scale {sc:.3g}")
        if D is not None:
            # an increment D of which x̃ − x keeps less than half: x is too large for it in double precision. Only the
            # increments that are not negligible beside the largest of their coordinate count: one that is 0 in exact
            # arithmetic can come out of a matrix product as a rounding residue (≈ 2⁻⁵³ of the others), and x + D = x
            # then loses nothing
            with np.errstate(invalid="ignore"):
                aD = np.abs(D)
                big = aD > _LOST_FLOOR * np.max(aD, axis=1, keepdims=True)
                gone = big & ~(np.abs(delta.reshape(D.shape) - D) <= 0.5 * aD)
            for i in np.nonzero(np.any(gone, axis=1))[0]:
                lost.setdefault(int(i), set()).add(float(sc))
        Fv = _evaluate(func, germ, Xt, vectorized)
        n_eval += Fv.size
        if not np.all(np.isfinite(Fv)):
            amp = float(np.max(np.abs(delta)))
            raise NonFiniteError(f"func is not finite at some perturbed points, at scale {sc:.3g} (largest move "
                                 f"|x̃ − x| = {amp:.3g}): they may leave its domain; use fewer nodes, a smaller "
                                 "scale, or a bounded noise")
        return _Scale(F0, Fv, Wq, sc, xnorm, delta)

    raw = [one_scale(float(sc), Z, W) for sc in s]
    expansion = germ.expansion
    warn = []

    # quadrature check at the largest scale, with half the nodes
    quad_gap_b = quad_gap_g = 0.0
    if noise is not None and not noise.is_discrete and n < _MIN_CHECKED_NODES:
        notes.append(f"quadrature: {n} nodes per coordinate, not checked (the check with half the nodes needs at "
                     f"least {_MIN_CHECKED_NODES})")
    elif noise is not None and not noise.is_discrete:
        n2 = n // 2
        if n2 < n:
            Z2, W2 = noise.nodes(n2)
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
    bias_order = fit_order(s, bias_vals, rounding=bias_rnd)
    gamma_order = fit_order(s, gam_vals, rounding=gam_rnd)

    # --- limits -------------------------------------------------------------------------------------------------
    def limit_of(vals, rnd, quad_gap):
        if expansion is None:
            err = abs(vals[-1] - vals[-2]) + rnd[-1] + quad_gap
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
        err = max(abs(ext - fine), abs(ext - coarse)) + _fsum(np.abs(w) * rnd) + aw * quad_gap
        return ext, ext, err

    b_ext, bias, bias_err = limit_of(bias_vals, bias_rnd, quad_gap_b)
    g_ext, gamma, gamma_err = limit_of(gam_vals, gam_rnd, quad_gap_g)

    if expansion is None:
        notes.append("the germ declares no expansion: no extrapolation, the limits are the values at the smallest "
                     "scale; the smallest scale of a second sequence (× 0.618) checks them")
        last2 = one_scale(float(s[-1]) * _SECOND_SEQUENCE, Z, W)
        for name, vals, rnd, other, oth_rnd in (
                ("A", bias_vals, bias_rnd, last2.bias, last2.rounding),
                ("Γ", gam_vals, gam_rnd, last2.second, last2.gamma_rounding)):
            gap = abs(vals[-1] - other)
            if gap > 2.0 * abs(vals[-1] - vals[-2]) + 4.0 * (rnd[-1] + oth_rnd):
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

    # --- rounding -----------------------------------------------------------------------------------------------
    for name, o, vals, rnd in (("A", bias_order, bias_vals, bias_rnd), ("Γ", gamma_order, gam_vals, gam_rnd)):
        d = np.abs(vals[:-1] - vals[1:])
        under = d <= 4.0 * (rnd[:-1] + rnd[1:])
        if under[-1] and not np.all(under):
            warn.append(f"{name}: the differences between the smallest scales are below the rounding indicator: those "
                        "scales are below the floor of double precision, and a smaller scale makes the estimate worse; "
                        "use larger scales")
        if o.reason == "constant":
            notes.append(f"{name}: the values agree at every scale, within rounding (exact at every scale, as for a "
                         "quadratic F under a symmetric noise, or scales all below the rounding floor)")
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
    if g_ext is not None and gamma + gamma_err < 0.0:
        warn.append(f"Γ: the extrapolated value {gamma:.3g} is negative beyond its indicator ({gamma_err:.3g}), although "
                    "Γ is a limit of second moments: the extrapolation is not reliable here (see the order); use "
                    "smaller scales")

    # natural size of the bias, A ~ F″Γ_x and Γ ~ F′²Γ_x, without a spurious dimension: max(|A|, Γ/|F(x)|, √Γ/|x|)
    # (the smaller of the last two: the rounding of x̃ near x is that of x)
    if gamma == 0.0:
        natural = abs(bias)
    else:
        refs = ([abs(gamma) / abs(F0)] if F0 != 0.0 else []) + ([math.sqrt(abs(gamma)) / xnorm] if xnorm > 0.0 else [])
        natural = max(abs(bias), min(refs)) if refs else math.inf
    if bias_order.reason == "constant" and bias_err > _RELIABLE * natural:
        warn.append(f"A: the values agree within rounding at every scale, but the rounding indicator ({bias_err:.3g}) "
                    "is not small: the scales may all be below the floor of double precision; use larger scales")

    for msg in warn:
        warnings.warn(msg, LimitWarning, stacklevel=2)
    notes.extend(f"warning: {msg}" for msg in warn)

    results = tuple(
        ScaleResult(scale=float(sc), bias_rate=float(r.bias), second_moment_rate=float(r.second),
                    variance_rate=float(r.variance), fourth_rate=float(r.fourth), square_bias_rate=float(r.square),
                    bias_rate_stderr=None, second_moment_rate_stderr=None, variance_rate_stderr=None,
                    rounding=float(r.rounding), samples=r.F.copy() if keep_samples else None,
                    weights=r.W.copy() if keep_samples else None)
        for sc, r in zip(s, raw))
    for r in results:
        for name in ("variance_rate", "fourth_rate", "square_bias_rate", "rounding"):
            if not math.isfinite(getattr(r, name)):
                raise NonFiniteError(f"the {name.replace('_', ' ')} at scale {r.scale:.3g} is not finite (overflow)")
    for name, v in (("gamma", gamma), ("bias", bias), ("gamma error", gamma_err), ("bias error", bias_err)):
        if not math.isfinite(v):
            raise NonFiniteError(f"the {name} is not finite (overflow); rescale the problem")
    return Emergence(value=float(F0), results=results, gamma=float(gamma), bias=float(bias),
                     gamma_finest=float(gam_vals[-1]), gamma_extrapolated=None if g_ext is None else float(g_ext),
                     bias_finest=float(bias_vals[-1]), bias_extrapolated=None if b_ext is None else float(b_ext),
                     gamma_error=float(gamma_err), bias_error=float(bias_err), gamma_order=gamma_order,
                     bias_order=bias_order, method=chosen, n_evaluations=n_eval, notes=tuple(notes),
                     _gamma_rounding=tuple(float(v) for v in gam_rnd))


def _default_scales(expansion=None) -> np.ndarray:
    """1e-2/4^k: 4 scales (a factor 64 in s), 6 for an expansion in √s (a factor 32 in √s; with 4, the asymmetric
    noises were not yet in the asymptotic regime at the largest scales)."""
    return 1e-2 / 4.0 ** np.arange(6 if expansion == "sqrt" else 4)
