"""The packet method: the variance of F(x + W) at the actual size of the error W, without a derivative.

**Provisional API.** Names, defaults and the conditions of the warnings may change in a minor version.

F is evaluated at pairs of points x + W and x − W, where W has mean 0, a given covariance and a symmetric distribution
(W and −W have the same distribution). Half the difference and half the sum of the two values,

    O = (F(x + W) − F(x − W))/2   and   E = (F(x + W) + F(x − W))/2,

are the odd and the even part of F about x. O has mean 0 and is not correlated with E (O·E changes sign when W is replaced
by −W), and F(x + W) = O + E, so that

    Var F(x + W) = E[O²] + Var(E):   the variance is the sum of an odd part and an even part,

and the bias, the mean of F(x + W) − F(x), is that of E − F(x). A linear function has only an odd part, equal to the error
variance Γ = ∇Fᵀ C ∇F of the error calculus; the curvature is in the even part, which Γ leaves out. :func:`packet`
estimates the two parts and the bias from independent pairs, with their standard errors; :func:`scan` does it for the
same error made smaller and smaller, to see from which size on Γ is enough; :func:`from_pairs` takes values computed
elsewhere.

**What is exact and what is not.** The estimates of the odd part, of the even part, of the variance and of the bias are
unbiased for every number of pairs N ≥ 3, if the pairs are independent, the distribution of W is the one given and the
variance of F(x + W) is finite: the mean of N independent O² and of N independent E − F(x), and the empirical variance of
N independent E, of divisor N − 1. The standard errors describe the draws of the pairs, and nothing else. They do not
cover a covariance or a distribution of W that is badly known, nor an error of F itself, nor, in a comparison with a limit,
the finite size of the error.

**An even part of zero does not mean that F is linear**: x³ about 0 has none. ``affine_defect``, the variance that the
best affine function leaves, sees it.

The method, drawing points around x and averaging, is Bouleau's (N. Bouleau, *The Mathematics of Errors*, Springer, 2021,
section 11.1, p. 249–251), for a radius that goes to 0; :func:`errorcalculus.limits.emergence` computes these limits. The
split of a variance into its odd and even parts is classical in antithetic sampling (A. B. Owen, *Monte Carlo Theory,
Methods and Examples*, section 8.2, p. 7).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _scope
from ._array import QuantityArray
from ._core import Quantity, _factorize, _float_array, _not_symmetric, _symmetrise
from ._real import refuse_complex as _no_complex
from .errors import CovarianceError, GermError, InputError, NonFiniteError, PacketWarning
from .limits import (Law, RandomFunction, _check_declared, _check_one_scale, _check_scales, _freeze_fields, _FrozenMap,
                     _params, _point, _reduce_frozen, _seed_sequence)

__all__ = ["packet", "scan", "from_pairs", "Packet", "Scan"]

_PARTS = ("odd", "even", "variance", "bias", "affine_defect")
_UNKNOWN = 0.3               # a standard error above this fraction of the variance is warned
_DECLARED_DRAWS = 10_000     # draws (no evaluation of F) that check the declared properties of a noise given by a sampler
_SHOWN = 10                  # outputs printed


# ======================================================================================================================
# Results
# ======================================================================================================================
@dataclass(frozen=True, eq=False, repr=False)
class Packet:
    """The result of :func:`packet`; ``print`` shows it as a table. For an F that returns an array, each field below has
    the shape of the output, every output being treated on its own.

    ``odd`` estimates E[O²], ``even`` Var(E), ``variance`` (their sum) Var F(x + W), and ``bias`` the mean of F(x + W) − F(x),
    for the error W at this ``scale``. ``value`` is F(x). ``first_order`` is ∇Fᵀ C ∇F, C the covariance of W at this scale,
    if ``gradient`` was given.

    ``affine_defect`` estimates the variance that the best affine function of z leaves in F(x + W), W = √scale·L z:
    Var F(x + W) − cᵀc with c = E[O z], since the components of z have mean 0, variance 1 and no correlation (orthogonal
    projection). cᵀc is estimated by the mean of (Oᵢ zᵢ)·(Oⱼ zⱼ) over the pairs i ≠ j, which are independent: this estimate too is
    unbiased. It can be negative, and is, about one time in two, when F is affine.

    ``stderr`` holds the standard errors, under the same names: those of a mean for ``odd`` and ``bias``, and the
    delete-one jackknife over the pairs for the others.

    ``evaluations`` counts the calls of F, a point of a vectorised call counting for one (0 for :func:`from_pairs`). ``plus`` and
    ``minus`` are the values F(x + W) and F(x − W), the pairs on the last axis, and ``noise`` the draws z, of shape
    (k, pairs). ``estimand`` is that of a random simulator, None for a function; under ``"mean"``, ``plus`` and ``minus``
    have a first axis more, for the two runs of the simulator, and ``value`` is the mean of the runs at x.
    """

    odd: Any
    even: Any
    variance: Any
    bias: Any
    affine_defect: Any
    stderr: Any
    value: Any
    first_order: Any
    scale: float
    pairs: int
    evaluations: int
    estimand: str | None
    plus: np.ndarray
    minus: np.ndarray
    noise: np.ndarray | None
    _normal: bool = False

    def __post_init__(self):
        _freeze_fields(self)

    def __reduce__(self):
        return _reduce_frozen(self)

    def __repr__(self) -> str:
        shape = np.shape(self.variance)
        what = f"outputs of shape {shape}" if shape else f"variance={self.variance:.6g}, bias={_text(self.bias)}"
        return f"Packet({what}, pairs={self.pairs}, scale={self.scale:.6g})"

    def __str__(self) -> str:
        rows = [("first order", self.first_order, None)]
        rows += [(name.replace("_", " "), getattr(self, name), self.stderr.get(name)) for name in _PARTS]
        rows = [r for r in rows if r[1] is not None]

        def block(i):
            return [f"{name:<13} {np.asarray(v)[i]:>13.6g} {'' if se is None else format(np.asarray(se)[i], '.2g'):>14}".rstrip()
                    for name, v, se in rows]

        return "\n".join([*_target(self), f"packet of {self.pairs} pairs, scale {self.scale:.6g}, {self.evaluations} evaluations of F",
                          f"{'':<13} {'estimate':>13} {'standard error':>14}", *_by_output(np.shape(self.variance), block)])

    def gradient_matrix(self) -> np.ndarray:
        """½(M − tr(M)/(k + 2)·I), with M the mean of O² z zᵀ: a k × k matrix (for each output), for a normal noise only.

        For an affine function and independent pairs, it is an unbiased estimate of g gᵀ, where g = √scale·Lᵀ∇F is the
        gradient with respect to z: then O = g·z and, for a normal z, E[(g·z)² z zᵀ] = gᵀg I + 2 g gᵀ, of trace
        (k + 2) gᵀg. For a random simulator that is affine in x, it estimates the mean of g gᵀ over the runs
        (``"path"``), or g gᵀ for the mean gradient (``"mean"``). For any other function it is only an
        approximation of g gᵀ, better at a small scale if F is smooth. It can have negative eigenvalues."""
        if not self._normal:
            raise InputError("gradient_matrix needs the draws of a normal noise: its formula uses the fourth moments of the "
                             "normal distribution")
        z, k = self.noise, len(self.noise)
        O = _runs(0.5 * (self.plus - self.minus), self.estimand)
        M = np.einsum("...n,in,jn->...ij", O[0] * O[-1], z, z, optimize=True) / self.pairs
        return 0.5 * (M - np.trace(M, axis1=-2, axis2=-1)[..., None, None] / (k + 2) * np.eye(k))


@dataclass(frozen=True, eq=False, repr=False)
class Scan:
    """The result of :func:`scan`; ``print`` shows it as a table. ``packets`` holds one :class:`Packet` per scale.

    ``odd_rate``, ``even_rate``, ``variance_rate`` and ``bias_rate`` are the estimates divided by the scale, the scales on
    the first axis, and ``stderr`` (names ``"odd"``, ``"even"``, ``"variance"``, ``"bias"``) their standard errors, divided
    by the scale too. ``first_order`` is Γ = ∇Fᵀ C ∇F at the scale 1, if ``gradient`` was given: what ``odd_rate`` and
    ``variance_rate`` tend to when F is smooth. ``evaluations`` counts all the calls of F: what is computed at x serves at
    every scale, and is counted once here, and in each of ``packets``.

    The draws are the same at every scale: the estimates of two scales are strongly correlated, and the standard error of
    their difference is not √(a² + b²)."""

    packets: tuple
    first_order: Any
    evaluations: int

    def _rate(self, name, stderr=False) -> np.ndarray:
        return np.stack([np.asarray((r.stderr if stderr else vars(r))[name]) / r.scale for r in self.packets])

    @property
    def scales(self) -> np.ndarray:
        return np.array([r.scale for r in self.packets])

    @property
    def odd_rate(self) -> np.ndarray:
        """The odd part divided by the scale, one entry per scale."""
        return self._rate("odd")

    @property
    def even_rate(self) -> np.ndarray:
        """The even part divided by the scale."""
        return self._rate("even")

    @property
    def variance_rate(self) -> np.ndarray:
        """The variance divided by the scale."""
        return self._rate("variance")

    @property
    def bias_rate(self) -> np.ndarray:
        """The bias divided by the scale."""
        return self._rate("bias")

    @property
    def stderr(self) -> dict:
        """The standard errors of the four rates."""
        return {name: self._rate(name, True) for name in _PARTS[:4]}

    def __repr__(self) -> str:
        return f"Scan(scales={self.scales.tolist()}, pairs={self.packets[0].pairs})"

    def __str__(self) -> str:
        se = self.stderr
        columns = [(getattr(self, name + "_rate"), se[name]) for name in _PARTS[:4]]

        def block(i):
            lines = [f"{r.scale:>10.4g} " + " ".join(f"{format(v[(m, *i)], '.5g') + ' ± ' + format(e[(m, *i)], '.2g'):>20}"
                                                     for v, e in columns) for m, r in enumerate(self.packets)]
            return lines + ([] if self.first_order is None else [f"first order: {np.asarray(self.first_order)[i]:.6g}"])

        return "\n".join([*_target(self.packets[0]), f"{self.packets[0].pairs} pairs, the same at every scale, {self.evaluations} evaluations of F",
                          f"{'scale':>10} " + " ".join(f"{name + '/s':>20}" for name in _PARTS[:4]),
                          *_by_output(columns[0][0].shape[1:], block)])


def _target(p) -> list:
    """The line that says what a random simulator was asked for (internal)."""
    return [] if p.estimand is None else [
        "random simulator, estimand 'mean': the variance of m(x + W), m(x) = E F(x, ω)" if p.estimand == "mean" else
        "random simulator, estimand 'path': the variance of F(x + W, ω) − F(x, ω), the same ω in both"]


def _text(v) -> str:
    return "None" if v is None else f"{v:.6g}"


def _by_output(shape, block) -> list:
    """The lines of ``block(index)`` for the first outputs, each under its index (internal)."""
    if not shape:
        return block(())
    lines, size = [], math.prod(shape)
    for i in list(np.ndindex(*shape))[:_SHOWN]:
        lines += [f"output [{', '.join(map(str, i))}]", *block(i)]
    return lines + ([f"... and {size - _SHOWN} more outputs"] if size > _SHOWN else [])


# ======================================================================================================================
# Estimates
# ======================================================================================================================
def _runs(a, estimand) -> np.ndarray:
    """``a`` with a first axis for the runs of the simulator: 2 under "mean", 1 otherwise."""
    return a if estimand == "mean" else a[None]


def _mean_stderr(u) -> np.ndarray:
    return np.std(u, axis=-1, ddof=1) / math.sqrt(u.shape[-1])


def _estimates(O, E, z) -> tuple[dict, dict]:
    """The estimates and their standard errors, from the odd and even parts, of shape (runs, ..., N).

    With two independent runs per pair, a square becomes a product of the two runs, and a variance their covariance: the
    internal noise, independent between the runs, then has mean 0 in each term. With one run, both are that run.

    The jackknife is written as the standard error of a mean: deleting the pair i changes Σ(E − Ē)² by n/(n − 1)·(Eᵢ − Ē)²,
    hence the deleted values of ``even`` are, up to a constant, −wᵢ/(n − 1) with wᵢ = n/(n − 2)·(Eᵢ − Ē)²; those of
    ``odd`` are −uᵢ/(n − 1) with uᵢ = Oᵢ²; those of |c|² come from the same computation on its double sum."""
    n = O.shape[-1]
    centred = E - np.mean(E, axis=-1, keepdims=True)
    u, v = O[0] * O[-1], centred[0] * centred[-1]
    e, w = np.mean(E, axis=0), n / (n - 2) * v
    est = {"odd": np.mean(u, axis=-1), "even": np.sum(v, axis=-1) / (n - 1), "bias": np.mean(e, axis=-1)}
    est["variance"] = est["odd"] + est["even"]
    se = {"odd": _mean_stderr(u), "even": _mean_stderr(w), "variance": _mean_stderr(u + w), "bias": _mean_stderr(e)}
    if z is not None:
        o = np.mean(O, axis=0)
        total = o @ z.T                                              # Σ aᵢ, aᵢ = Oᵢ zᵢ
        own = o * o * np.sum(z * z, axis=0)                          # |aᵢ|²
        c2 = (np.sum(total * total, axis=-1) - np.sum(own, axis=-1)) / (n * (n - 1))
        est["affine_defect"] = est["variance"] - c2
        se["affine_defect"] = _mean_stderr(u + w - 2 / (n - 2) * (o * (total @ z) - own))
    return est, se


def _packet(plus, minus, at_x, z, *, scale, value, first_order, evaluations, estimand=None, normal=False) -> Packet:
    """``at_x``: what the bias is counted from, broadcast against ``plus`` (None: no bias)."""
    with np.errstate(over="ignore", invalid="ignore"):
        ref = 0.0 if at_x is None else at_x
        O, E = (_runs(a, estimand) for a in (0.5 * (plus - minus), 0.5 * ((plus - ref) + (minus - ref))))
        est, se = _estimates(O, E, z)
    if at_x is None:
        del est["bias"], se["bias"]
    if not all(np.all(np.isfinite(a)) for a in (*est.values(), *se.values())):
        raise NonFiniteError("the squares of the values of F overflow: rescale F")
    _warn(est, se, scale)

    def out(a):
        return float(a) if np.ndim(a) == 0 else a

    return Packet(**{name: out(est[name]) if name in est else None for name in _PARTS},
                  stderr=_FrozenMap({name: out(se[name]) for name in _PARTS if name in se}),
                  value=None if value is None else out(value), first_order=None if first_order is None else out(first_order),
                  scale=scale, pairs=plus.shape[-1], evaluations=evaluations, estimand=estimand, plus=plus, minus=minus,
                  noise=z, _normal=normal)


def _warn(est, se, scale) -> None:
    def some(bad):
        return f" for {np.count_nonzero(bad)} of the {bad.size} outputs" if bad.ndim else ""

    negative = [name for name in ("odd", "even", "variance") if np.any(est[name] < 0)]
    unknown = np.asarray(se["variance"] > _UNKNOWN * np.abs(est["variance"]))
    text = []
    if negative:
        text.append(f"a negative estimate ({', '.join(negative)}), returned as it is: the correction of the internal noise of the "
                    "simulator is right on average, and this part is smaller than its standard error, or close to it")
    if np.any(unknown):
        text.append(f"the variance is known to ± {_UNKNOWN * 100:.0f} % or worse{some(unknown)}: take more pairs. If this remains with many "
                    "pairs, the variance may not exist, for example when a denominator comes near 0")
    if text:
        _scope.warn(f"packet at scale {scale:.6g}: " + "; ".join(text), PacketWarning)


# ======================================================================================================================
# Evaluation of F
# ======================================================================================================================
def _real(r, what: str) -> np.ndarray:
    """An array of its own of the real numbers ``r`` (internal)."""
    _no_complex(r, what, advice="Give the real part and the imaginary part as two real outputs, np.array([y.real, y.imag])")
    try:
        return np.array(r, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} must be real numbers, in an array of a fixed shape") from exc


class _Calls:
    """F as this module calls it: on copies of the points, every output of one shape, finite and copied (internal)."""

    def __init__(self, F, vectorized):
        self.f = F.func if isinstance(F, RandomFunction) else F
        self.vectorized, self.shape, self.count = vectorized, None, 0

    def __call__(self, X, stream=None) -> np.ndarray:
        """F at the points X, on the last axis, as its outputs are. ``stream``: the SeedSequence of the randomness of a
        simulator, the same draws for the same place on the last axis."""
        n = X.shape[-1]
        self.count += n
        if self.vectorized:
            y = self._output(X.copy(), stream)
            if self.shape is None:
                self.shape = y.shape[:-1]
            if y.shape != (*self.shape, n):
                raise InputError(f"with vectorized=True, F receives several points, on the last axis, and must keep this axis: for {n} "
                                 f"point(s), it returned the shape {y.shape} instead of {(*self.shape, n)}. With vectorized=False, F "
                                 "receives one point at a time")
            bad = ~np.all(np.isfinite(y.reshape(-1, n)), axis=0)
            if np.any(bad):
                raise _not_finite(X[..., np.argmax(bad)])
            return y
        out = None
        for i in range(n):
            x = X[..., i]
            y = self._output(x.copy() if x.ndim else float(x), None if stream is None else np.random.SeedSequence(
                stream.entropy, spawn_key=(*stream.spawn_key, i), pool_size=stream.pool_size))
            if self.shape is None:
                self.shape = y.shape
            if y.shape != self.shape:
                raise InputError(f"F returned an output of shape {y.shape}, after outputs of shape {self.shape}")
            if not np.all(np.isfinite(y)):
                raise _not_finite(x)
            if out is None:
                out = np.empty((*y.shape, n))
            out[..., i] = y
        return out

    def _output(self, x, stream) -> np.ndarray:
        r = self.f(x) if stream is None else self.f(x, np.random.default_rng(stream))
        if r is None:
            raise InputError("F returned None: is a return statement missing?")
        if isinstance(r, (Quantity, QuantityArray)):
            raise InputError("F returned a quantity on plain numbers: write it with numbers only")
        return _real(r, "the output of F")


def _not_finite(x) -> NonFiniteError:
    where = float(x) if x.ndim == 0 else x.tolist() if x.size <= _SHOWN else np.array2string(x, threshold=_SHOWN)
    return NonFiniteError(f"F is not finite at the point {where}. If the error carries x out of the domain of F, the variance of "
                          "F(x + W) does not exist for this distribution: give a bounded noise, or change F")


def _spread(cov, std, d) -> np.ndarray:
    """L, with W = L z: the vector of the standard deviations, or a matrix d × k with cov = L Lᵀ, k its rank."""
    if (cov is None) == (std is None):
        raise InputError("give either cov= or std=, the covariance matrix or the standard deviations of the error of x")
    if std is not None:
        L = _params(std, d, "std")
        if np.any(L < 0):
            raise InputError("std must be non-negative")
    else:
        C = np.array(_float_array(_no_complex(cov, "cov"), "cov must be finite", CovarianceError))
        if C.ndim == 0 and d == 1:
            C = C.reshape(1, 1)
        if C.shape != (d, d):
            raise CovarianceError(f"cov must have shape ({d}, {d}), got {C.shape}; for independent errors, give their standard "
                                  "deviations, std=")
        if not np.all(np.isfinite(C)):
            raise CovarianceError("cov must be finite")
        if np.max(np.abs(C - C.T)) > 1e-12 * np.max(np.abs(C)):
            raise _not_symmetric(C, "cov", "1e-12 of the largest entry")
        L = _factorize(_symmetrise(C))
    if not np.any(L):
        raise InputError("x has no error: every variance is 0")
    return L


def _noise(noise, k) -> Law:
    if noise is None:
        return Law.normal(dim=k)
    if not isinstance(noise, Law):
        raise InputError("noise must be a Law, as errorcalculus.limits.Law.uniform(dim=2)")
    if noise.dim != k:
        raise InputError(f"the noise has dimension {noise.dim}, and the error of x needs {k}: one component per coordinate with std=, "
                         "as many as the rank of the matrix with cov=")
    if not noise.symmetric:
        raise InputError("the noise must be symmetric (z and −z of the same distribution): otherwise F(x − W) is not a value of the "
                         "simulation, and the odd and even parts do not add up to the variance. For another distribution, "
                         "compare_methods, with distribution=, simulates the variance and the bias")
    if not noise.reduced:
        raise InputError("the noise must be reduced (mean 0, variance 1, no correlation): its size belongs to cov= or std=")
    return noise


def _first_order(gradient, x, number, L, shape) -> np.ndarray:
    """∇Fᵀ L Lᵀ ∇F for each output."""
    g = _real(gradient(float(x[0]) if number else x.copy()) if callable(gradient) else gradient, "gradient")
    expected = shape if number else (*shape, x.size)
    if g.shape != expected:
        raise InputError(f"gradient must have the shape {expected}, the outputs of F, then the coordinates of x, got {g.shape}")
    if not np.all(np.isfinite(g)):
        raise NonFiniteError("the gradient is not finite")
    g = g.reshape(*shape, x.size)
    return np.sum((g * L if L.ndim == 1 else g @ L) ** 2, axis=-1)


def _packets(F, at, cov, std, noise, scales, pairs, gradient, seed, vectorized):
    """The packets at each of the scales, from the same draws, Γ at the scale 1 and the number of evaluations."""
    estimand = F.estimand if isinstance(F, RandomFunction) else None
    if estimand is None and not callable(F):
        raise InputError("F must be a callable, or a RandomFunction")
    if not isinstance(vectorized, bool):
        raise InputError("vectorized must be True or False")
    if isinstance(pairs, bool) or not isinstance(pairs, numbers.Integral) or pairs < 3:
        raise InputError("pairs must be an integer of at least 3")
    number, n = np.ndim(at) == 0, int(pairs)
    x = _point(at, max(np.size(at), 1))
    L = _spread(cov, std, x.size)
    noise = _noise(noise, L.shape[-1])
    s_z, s_check, *streams = _seed_sequence(seed).spawn(4)
    if not noise.has_quadrature:
        _check_declared(noise, noise.sample(_DECLARED_DRAWS, rng=np.random.default_rng(s_check)), "pairs")
    z = noise.sample(n, rng=np.random.default_rng(s_z))
    W = L[:, None] * z if L.ndim == 1 else L @ z
    streams = [None] if estimand is None else streams[:2 if estimand == "mean" else 1]
    calls = _Calls(F, vectorized)

    def values(X):
        X = X[0] if number else X
        return np.stack([calls(X, s) for s in streams]) if estimand == "mean" else calls(X, streams[0])

    x0 = x[:, None]
    if estimand == "path":
        one, again = (values(x0) for _ in range(2))
        if not np.array_equal(one, again):
            raise GermError("the simulator is not reproducible: two runs at the same point, with generators of the same seed, differ. "
                            "With estimand='path', it must draw all its randomness from the generator that it receives; "
                            "estimand='mean' does not need it")
    if estimand is not None:
        x0 = np.repeat(x0, n, axis=1)
    ref = values(x0)
    value = np.mean(ref, axis=(0, -1) if estimand == "mean" else -1)
    g = None if gradient is None else _first_order(gradient, x, number, L, calls.shape)
    base, out = calls.count, []
    for s in scales:
        D = math.sqrt(s) * W
        plus, minus = values(x[:, None] + D), values(x[:, None] - D)
        out.append(_packet(plus, minus, ref, z, scale=s, value=value, first_order=None if g is None else s * g,
                           evaluations=base + 2 * n * len(streams), estimand=estimand, normal=noise._kind == "normal"))
    return out, g, calls.count


# ======================================================================================================================
# Public functions
# ======================================================================================================================
def packet(F, *, at, cov=None, std=None, noise=None, scale=1.0, pairs=1000, gradient=None, seed=None,
           vectorized=False) -> Packet:
    """The variance of F(x + W), split into its odd and even parts, and the bias, from ``pairs`` pairs of values of F.

    ``at`` is the point x, a number or a vector of d numbers. The error W = √scale·L z has mean 0; give either ``cov``, its
    covariance matrix L Lᵀ (d × d, singular or not), or ``std``, the standard deviations of independent errors (one number serves for all).
    ``noise`` is the distribution of z, a :class:`~errorcalculus.limits.Law` that is symmetric and reduced (mean 0,
    variance 1, no correlation), normal by default; its dimension is d with ``std``, the rank of the matrix with ``cov``.
    With ``cov`` and a noise that is not normal, the distribution of W depends on L, which is the Cholesky factor of ``cov`` (for a
    singular matrix, or nearly so, a factor from its eigenvectors): with ``std``, each coordinate has the distribution of its own component.
    A distribution that is not symmetric is refused: see :func:`~errorcalculus.compare_methods`.

    F receives one point at a time, a number if ``at`` is a number, otherwise an array of shape (d,), and returns a number
    or an array of real numbers, always of the same shape. With ``vectorized=True`` it receives all the points at once, on the
    last axis (shape (m,) or (d, m)), and must keep this axis. A value that is not finite raises
    :class:`~errorcalculus.NonFiniteError`, with the point; no draw is ever left out. ``pairs`` pairs cost 2·pairs + 1 evaluations.

    ``gradient``, the gradient of F at x (an array, or a function of x; for an output of shape q, the shape is q, then d),
    gives the first-order variance for comparison; for a random simulator, give the gradient of its mean, to compare with
    ``"mean"`` only. ``seed``: None, an integer, a sequence of integers or a numpy SeedSequence.

    ``scale`` multiplies the covariance: that of W is scale·cov. To ask for the variance of F for the error given, leave it at 1.

    **A random simulator** F(x, ω) is given as a :class:`~errorcalculus.limits.RandomFunction`, whose ``estimand`` says what is
    asked. ``"mean"``: the variance of m(x + W), where m(x) = E F(x, ω) is the mean of the simulator. The internal noise is
    not counted: each pair is run twice, with independent ω₁ and ω₂, and a square is replaced by the product of the two runs, whose mean is
    the square of the mean. The estimates are unbiased, also for a noisy simulator; an even or odd part
    smaller than its standard error can come out negative, and is returned so, with a :class:`~errorcalculus.PacketWarning`.
    ``"path"``: the variance of F(x + W, ω) − F(x, ω), with the same ω in both. The result and its table say which was asked.

    F is run at x too, once per run, so that the standard error of the bias counts the noise on F(x): the cost is 6·pairs
    evaluations, or 3·pairs + 2 for ``"path"``. The three points of a run receive generators of the same seed. If the simulator draws the same
    numbers whatever x, much of the internal noise cancels in the differences. ``"path"`` has a meaning only then; ``"mean"`` does not
    need it, nor that the simulator uses the generator at all: its estimates are unbiased as soon as the two runs are
    independent. With ``vectorized=True`` one generator serves for all the points: if the number of draws depends on x, the points
    x + W and x − W of different pairs can share draws, the pairs are not quite independent, and the estimates and their standard errors
    are only approximate. One point at a time has not this defect.

    A :class:`~errorcalculus.PacketWarning` is also given when the standard error of the variance exceeds 30 % of it."""
    return _packets(F, at, cov, std, noise, [_check_one_scale(scale)], pairs, gradient, seed, vectorized)[0][0]


def scan(F, *, at, scales, cov=None, std=None, noise=None, pairs=1000, gradient=None, seed=None, vectorized=False) -> Scan:
    """:func:`packet` for the error W made smaller, at each of the ``scales`` (at least two, decreasing: [1, 0.25, 0.0625] divides W by 1, 2
    and 4), with the same draws. The other arguments are those of :func:`packet`.

    Divided by the scale, the odd part and the variance of a smooth F tend to Γ, the even part to 0 and the bias to ½ tr(C ∇²F). A
    scale at which the variance divided by the scale is already Γ, within the standard errors, is one where the first order is enough
    for the variance. This describes the scales asked for; :func:`errorcalculus.limits.emergence` estimates the limits themselves."""
    s = _check_scales(scales, least=2, geometric=False).tolist()
    return Scan(*_packets(F, at, cov, std, noise, s, pairs, gradient, seed, vectorized))


def from_pairs(plus, minus, scale=1.0) -> Packet:
    """The result of :func:`packet` from values computed elsewhere: ``plus`` holds F(x + Wᵢ) and ``minus`` F(x − Wᵢ), arrays
    of one shape with **the pairs on the last axis**: (N,) for a number, (q, N) for q outputs. The Wᵢ must be independent draws of
    one symmetric distribution. ``scale`` is recorded.

    Without F(x) there is no ``bias``, and without the draws no ``affine_defect``: these fields are None."""
    p, m = _real(plus, "plus"), _real(minus, "minus")
    if p.shape != m.shape or p.ndim == 0:
        raise InputError(f"plus and minus must be arrays of the same shape, the pairs on the last axis; got the shapes {p.shape} and {m.shape}")
    if p.shape[-1] < 3:
        raise InputError(f"at least 3 pairs are needed, got {p.shape[-1]} on the last axis")
    bad = ~np.all(np.isfinite(np.stack([p, m]).reshape(-1, p.shape[-1])), axis=0)
    if np.any(bad):
        raise NonFiniteError(f"the values of pair {np.argmax(bad)} are not finite")
    return _packet(p, m, None, None, scale=_check_one_scale(scale), value=None, first_order=None, evaluations=0)
