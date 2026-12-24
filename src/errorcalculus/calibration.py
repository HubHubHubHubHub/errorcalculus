"""The variance of F over one measurement, from a few measurements of its input.

**Provisional API.** The input of a function F has been measured n times: n vectors of d numbers, taken as independent
normal vectors with the same unknown mean and the same covariance. The covariance is unknown (``Calibration(X)``), or
known up to a factor (``Calibration(X, shape=C)``: it is σ²C with C given and σ² unknown). The target is Var F(X), X one
measurement: the variance of the output *over one measurement*. It is not the variance of F at the mean of the n
measurements, which decreases as 1/n: for that one, declare the mean with :meth:`errorcalculus.Model.readings` and
propagate it.

The sample variance of the n outputs F(X₁), …, F(Xₙ) (``method="direct"``) has this target as its mean, whatever the
distribution of the measurements. When they are normal, the measurements can be drawn again given their mean and their
estimated covariance, whose joint distribution does not depend on the unknown parameters: averaging the sample variance
over such draws keeps its mean and reduces its spread. This costs further evaluations of F: two (``"pair"``), three
(``"triplet"``), or n for each complete draw (``"blocks"``).

A usual alternative, which draws from the normal distribution fitted to the measurements and takes the variance of the
outputs, is biased: for F = |x|² in two dimensions, a true variance of 6 and six measurements, its mean is 8.13.

*Sources.* A sample drawn given its mean and its covariance matrix: R. C. H. Cheng, *J. Statist. Comput. Simul.* 21
(1985) 39–49, and Ø. Langsrud, *Statistics and Computing* 15 (2005) 53–60, eq. (1)–(4) and (12)–(17) (random rotations,
any rank); given its mean and one scale: B. H. Lindqvist and G. Taraldsen, *Biometrika* 92 (2005) 451–464, example 1.
Averaging an estimator over such draws: J. E. Angus (1993). The three measurements reflected by ``"triplet"`` are a
rotation restricted to a subspace (Langsrud 2005, eq. (43)–(45)); ``"pair"`` is one step of the random walk of M. Kac on
a sphere (E. A. Carlen, J. S. Geronimo and M. Loss, 2008, eq. (1.1)).
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass

import numpy as np

from . import _scope
from ._array import QuantityArray
from ._core import Quantity
from ._real import real_array, refuse_complex
from .errors import CalibrationWarning, InputError, NonFiniteError
from .limits import _freeze_fields, _reduce_frozen, _seed_sequence

__all__ = ["Calibration", "VarianceEstimate", "Options", "MethodOption", "CalibrationWarning"]

_TARGET = "variance of F over one measurement (not of the mean of the n measurements)"
_NORMAL = "for independent normal measurements "
_ONLY = '. Outside this normal model, only "direct" keeps its guarantee'
_KNOWN = "of covariance σ²C, C the given shape"
_GUARANTEE = {
    "direct": "unbiased for independent measurements with the same distribution, whatever this distribution (if the "
              "variance of F is finite)",
    "pair": f"unbiased {_NORMAL}{_KNOWN}; its risk is never above that of \"direct\", and it is below if F is not almost "
            f"everywhere constant (if F has a finite fourth moment){_ONLY}",
    "triplet": f"unbiased {_NORMAL}of any covariance; its risk is never above that of \"direct\", and it is below if F "
               f"is not almost everywhere affine (if F has a finite fourth moment){_ONLY}",
    "blocks": f"unbiased {_NORMAL}{{model}}; its risk is never above that of \"direct\" (if F has a finite fourth "
              f"moment){_ONLY}",
}
_CONDITIONS = {                                          # the same conditions in a few words, for the table of the options
    "direct": "independent measurements, any distribution",
    "pair": "normal measurements, covariance known up to a factor",
    "triplet": "normal measurements; no effect if F is affine",
    "blocks": "normal measurements",
}
_METHODS = tuple(_GUARANTEE)
_SETTINGS = {"blocks": ("blocks",)}                      # the settings that each method uses


# ======================================================================================================================
# The estimators. X has the shape (..., n, d): one calibration, or many with leading axes. f takes points (..., k, d) and
# returns values (..., k); y = f(X). L is the Cholesky factor of the shape, None for a free covariance.
# ======================================================================================================================
def _s2(y):
    return np.var(y, axis=-1, ddof=1)


def _centred(X):
    c = X.mean(-2, keepdims=True)
    return c, X - c


def _norm(R, L):
    """√tr(R C⁻¹ Rᵀ), C = L Lᵀ, shape (..., 1, 1)."""
    return np.sqrt(np.sum(np.linalg.solve(L, np.swapaxes(R, -1, -2))**2, (-2, -1), keepdims=True))


def _contrasts(n):
    """n − 1 orthonormal rows, orthogonal to (1, …, 1)."""
    i = np.arange(1, n)[:, None]
    return (np.tri(n - 1, n) - i * np.eye(n - 1, n, 1)) / np.sqrt(i * (i + 1))


def _haar(many, k, rng):
    """Uniform random orthogonal matrices (the signs of the diagonal of R make the QR factor unique)."""
    q, r = np.linalg.qr(rng.standard_normal((*many, k, k)))
    return q * np.sign(np.diagonal(r, axis1=-2, axis2=-1))[..., None, :]


def _draw(X, L, rng):
    """New measurements drawn given the mean and the estimated covariance of X, both unchanged by the draw."""
    c, R = _centred(X)
    if L is None:
        H = _contrasts(X.shape[-2])
        return c + H.T @ (_haar(X.shape[:-2], len(H), rng) @ (H @ R))
    Y = _centred(rng.standard_normal(X.shape))[1]
    return c + Y @ L.T * (_norm(R, L) / _norm(Y, np.eye(len(L))))


def _average(W):
    """The mean of variances W (last axis) independent and with the same distribution given what the draws keep, the
    first one being "direct"; and an unbiased estimate of the decrease of risk: E s²(W) is the mean conditional variance
    of W, of which the average keeps the share 1/k."""
    k = W.shape[-1]
    return W.mean(-1), (1 - 1 / k) * _s2(W)


def _pair(f, X, y, L, rng):
    w = rng.standard_normal((*X.shape[:-2], 1, X.shape[-1]))
    w /= np.linalg.norm(w, axis=-1, keepdims=True)
    A, B = X[..., :1, :], X[..., 1:2, :]
    step = _norm(A - B, L) / 2 * w @ L.T
    new = f((A + B) / 2 + np.concatenate([step, -step], -2))
    return _average(np.stack([_s2(y), _s2(np.concatenate([new, y[..., 2:]], -1))], -1))


def _triplet(f, X, y):
    new = f(2 * X[..., :3, :].mean(-2, keepdims=True) - X[..., :3, :])
    return _average(np.stack([_s2(y), _s2(np.concatenate([new, y[..., 3:]], -1))], -1))


def _blocks(f, X, y, L, rng, m):
    """The variances to average: that of the measurements, then those of m complete draws."""
    return np.stack([_s2(y)] + [_s2(f(_draw(X, L, rng))) for _ in range(m)], -1)


def _scatter(W):
    """The relative spread that the draws leave in the average of the variances W: s(W)/√k over the average."""
    v = W.mean(-1)
    return np.sqrt(_s2(W) / W.shape[-1]) / np.where(v > 0, v, 1.0)


# ======================================================================================================================
# The interface
# ======================================================================================================================
@dataclass(frozen=True)
class VarianceEstimate:
    """An estimate of the variance of F over one measurement (:meth:`Calibration.variance`).

    ``value`` is a number, or an array when F has several outputs; ``evaluations`` counts the evaluations of F made by
    the call; ``guarantee`` gives the conditions under which the estimate is unbiased, which the program does not check;
    ``target`` recalls what is estimated; ``outputs`` holds the values of F at the measurements, one per row of X (first
    axis; None if the method does not use them).

    ``gain`` is an unbiased estimate of the decrease of the risk E(value − target)² with respect to ``"direct"``, in the
    squared unit of the variance, under the conditions of the guarantee: (W − W′)²/4 for the two variances averaged by
    ``"pair"`` and ``"triplet"``, m/(m + 1) times the sample variance of the m + 1 variances averaged by ``"blocks"``;
    None for the other methods. It is itself very uncertain: it describes a method, not one estimate.

    ``spread`` is, for ``"blocks"``, the sample standard deviation of the variances of the m fresh blocks (None for one
    block, and for the other methods).

    An estimate may be negative: it is returned as it is, with a :class:`~errorcalculus.CalibrationWarning`; replacing it
    by 0 would create a bias."""

    value: float | np.ndarray
    method: str
    evaluations: float
    gain: float | np.ndarray | None
    guarantee: str
    outputs: np.ndarray | None
    spread: float | np.ndarray | None = None
    target: str = _TARGET

    def __post_init__(self):
        _freeze_fields(self)

    def __reduce__(self):
        return _reduce_frozen(self)

    def __str__(self) -> str:
        v = f"{self.value:.6g}" if np.ndim(self.value) == 0 else "\n" + np.array2string(self.value, precision=6)
        return (f"{self.target}: {v}\nmethod {self.method!r}, {self.evaluations:g} evaluations of F\n"
                f"{self.guarantee}")


@dataclass(frozen=True)
class MethodOption:
    """One line of :class:`Options`: a method, the number of evaluations of F it needs with these ``settings`` (those at
    the measurements included), whether it is available, and a ``note`` that says what it requires or what is missing."""

    method: str
    evaluations: float | None
    available: bool
    settings: dict
    note: str


@dataclass(frozen=True)
class Options:
    """The methods of :meth:`Calibration.variance` for a calibration (:meth:`Calibration.options`), in ``rows``."""

    rows: tuple[MethodOption, ...]

    def __str__(self) -> str:
        lines = [f"{'method':15s}{'evaluations':>12s}  settings, conditions"]
        for r in self.rows:
            cost = "—" if not r.available else f"{r.evaluations:g}"
            settings = "".join(f"{k}={v}, " for k, v in r.settings.items()) if r.available else "not available: "
            lines.append(f"{r.method:15s}{cost:>12s}  {settings}{r.note}")
        return "\n".join(lines)


def _count(value, name, least=1) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
        raise InputError(f"{name} must be an integer, at least {least}")
    return int(value)


def _values(r, name) -> np.ndarray:
    """A copy of what a function of the user returned."""
    if isinstance(r, (Quantity, QuantityArray)):
        raise InputError(f"{name} returned a quantity on plain numbers: it must return real numbers")
    refuse_complex(r, name)
    try:
        return np.array(r, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must return real numbers, or arrays of them of a fixed shape") from exc


class Calibration:
    """n measurements of the input of a function, one per row of ``X`` (n rows, d columns; a sequence of n numbers for a
    single coordinate, and F then receives a number).

    They are taken as independent normal vectors with the same mean and the same covariance, both unknown. If the
    covariance is known up to a factor (equal and independent noises on every coordinate: ``shape=np.eye(d)``), give it as
    ``shape``, a symmetric positive definite matrix (a number in dimension 1): only its factor is then estimated, with
    d(n − 1) degrees of freedom instead of n − 1. A wrong shape makes the estimates of the methods that use it wrong.

    ``mean`` is the mean of the measurements and ``cov`` the estimated covariance of *one measurement*. To propagate the
    mean of the n measurements, use :meth:`errorcalculus.Model.readings`.

    :meth:`variance` estimates the variance of F over one measurement; :meth:`options` lists the methods and their cost
    without evaluating F."""

    def __init__(self, X, *, shape=None):
        try:
            X = real_array(X, "X").copy()
        except (TypeError, ValueError) as exc:
            raise exc if isinstance(exc, InputError) else InputError(
                "X must be an array of numbers, one measurement per row") from exc
        self._number = X.ndim == 1                       # F receives a number
        X = X[:, None] if self._number else X
        if X.ndim != 2 or X.shape[1] == 0:
            raise InputError(f"X must have n rows (measurements) and d columns, got the shape {X.shape}")
        if len(X) < 2:
            raise InputError("at least 2 measurements are needed (one per row of X)")
        if not np.all(np.isfinite(X)):
            raise InputError("the measurements must be finite")
        X.setflags(write=False)
        self.X, (self.n, self.d) = X, X.shape
        self._L = None if shape is None else self._factor(shape)
        c, R = _centred(X)
        self.mean = c[0]
        self.cov = (R.T @ R / (self.n - 1) if shape is None else
                    _norm(R, self._L)**2 / (self.d * (self.n - 1)) * (self._L @ self._L.T))
        self.mean.setflags(write=False)
        self.cov.setflags(write=False)

    def _factor(self, shape):
        d = self.d
        C = real_array(shape, "shape")
        C = C.reshape(1, 1) if C.ndim == 0 else C
        if C.shape != (d, d):
            raise InputError(f"shape must be a matrix {d} × {d}, got the shape {C.shape}")
        s = np.sqrt(np.abs(np.diag(C)))
        if (np.all(np.isfinite(C)) and np.all(np.diag(C) > 0) and np.allclose(C, C.T, rtol=1e-12, atol=0)
                and np.linalg.eigvalsh(C / np.outer(s, s))[0] > 8 * d * np.finfo(float).eps):
            return np.linalg.cholesky(C)
        raise InputError("shape must be symmetric and positive definite: a coordinate without noise, or a combination of "
                         "coordinates without noise, has to be removed from the input first")

    def __repr__(self) -> str:
        return (f"Calibration({self.n} measurements, dimension {self.d}, "
                f"{'covariance unknown' if self._L is None else 'covariance known up to a factor'})")

    def _missing(self, method) -> str | None:
        """What prevents a method, for :meth:`options` and :meth:`variance`."""
        if method != "direct" and self.n < 3:
            return 'at least 3 measurements are needed (with 2, use "direct")'
        if method == "pair":
            if self._L is None:
                return ("the covariance must be known up to a factor (shape=): with a free covariance, a pair cannot "
                        'move; use "triplet" or "blocks"')
            if self.d == 1:
                return 'in dimension 1 a renewed pair only exchanges its members; use "triplet" or "blocks"'
        return None

    def _cost(self, method, blocks=0) -> int:
        return self.n + {"direct": 0, "pair": 2, "triplet": 3, "blocks": blocks * self.n}[method]

    def options(self, budget=None) -> Options:
        """The methods available for this calibration, with their number of evaluations of F: a table to choose a method
        from *before* evaluating F, which is not an argument here. The estimates are unbiased for a method chosen
        without looking at the values of F; choosing it from the values at the measurements would create a bias.

        With a ``budget`` (a number of evaluations, those at the n measurements included), the settings are the largest
        that it allows, and the methods that exceed it are not available."""
        if budget is not None:
            budget = _count(budget, "budget")
        rows = []
        for method in _METHODS:
            settings, note = {}, self._missing(method)
            if note is None:
                if method == "blocks":
                    settings["blocks"] = 1 if budget is None else max(1, budget // self.n - 1)
                cost = self._cost(method, **settings)
                if budget is None or cost <= budget:
                    rows.append(MethodOption(method, cost, True, settings, _CONDITIONS[method]))
                    continue
                note = f"needs {cost} evaluations, more than the budget"
            rows.append(MethodOption(method, None, False, {}, note))
        return Options(tuple(rows))

    def _guarantee(self, method) -> str:
        return _GUARANTEE[method].format(model="of any covariance" if self._L is None else _KNOWN)

    def variance(self, F, method="direct", *, blocks=None, outputs=None, vectorized=False, seed=None) -> VarianceEstimate:
        """An estimate of the variance of F over one measurement (not over the mean of the n measurements: see
        :meth:`errorcalculus.Model.readings` for the mean).

        ``method``, to be chosen without looking at the values of F (:meth:`options` lists the costs):

        - ``"direct"``: the sample variance of the n outputs F(X₁), …, F(Xₙ). No assumption on the distribution.
        - ``"pair"`` (``shape`` given, d ≥ 2, n ≥ 3; n + 2 evaluations): two measurements, chosen at random, are replaced
          by two others with the same mean, at the same distance (in the metric of the shape) in a random direction; the
          two sample variances are averaged.
        - ``"triplet"`` (any covariance, n ≥ 3; n + 3 evaluations): three measurements, chosen at random, are reflected
          through their mean. It changes nothing if F is affine: no unbiased estimate then has a smaller risk than
          ``"direct"`` when the covariance is unknown.
        - ``"blocks"`` (n ≥ 3; (m + 1)·n evaluations, m = ``blocks``, 1 by default): all the measurements are drawn again
          m times given their mean and their estimated covariance; the m + 1 sample variances are averaged. The part of
          the risk that such draws can remove is divided by m + 1. The variance of the measurements themselves counts for
          1/(m + 1) of the average: when it is λ times the others, it shifts the average by about λ/(m + 1), and for a
          function with a very spread output (an exponential, a power) thousands of blocks may be needed before the
          average is stable. A :class:`~errorcalculus.CalibrationWarning` says when it is not, for m ≥ 2; the value is
          unchanged.

        The choices at random do not look at the measurements, so that their order in X (sorted, for instance) creates no
        bias.

        Under the conditions written in the field ``guarantee`` of the result (normal measurements for all but
        ``"direct"``), the mean of the estimate is the target, for the mean over the measurements and over the draws.

        F receives one point, an array of d numbers (a number if X is a sequence of numbers), and returns a number or an
        array of a fixed shape, whose elements are treated one by one. With ``vectorized=True``, F receives several points
        at once, on the last axis (shape (d, k), or (k,)), and returns its values with the points on the last axis.
        ``outputs`` gives the values of F at the measurements when they are already known, one per row of X (first axis);
        they are not computed again, nor counted. ``seed`` (None, an integer, a sequence of integers or a NumPy
        ``SeedSequence``) fixes the draws; in a simulation over many calibrations, give a different one to each."""
        if not callable(F):
            raise InputError("F must be a callable: F(x) -> number, or array of a fixed shape")
        if method not in _METHODS:
            raise InputError(f"method must be one of {', '.join(map(repr, _METHODS))}, got {method!r}")
        missing = self._missing(method)
        if missing:
            raise InputError(f"method {method!r}: {missing}")
        for name, value in (("blocks", blocks),):
            if value is not None and name not in _SETTINGS.get(method, ()):
                raise InputError(f"{name}= is not used by method {method!r}")
        m = 1 if blocks is None else _count(blocks, "blocks")
        if isinstance(seed, (np.random.Generator, np.random.RandomState)):
            raise InputError("seed must be an integer, a sequence of integers or a numpy SeedSequence, not a generator: "
                             "the same seed gives the same estimate")
        rng = np.random.default_rng(_seed_sequence(seed))
        f = _Function(F, "F", self._number, vectorized)
        y = f(self.X) if outputs is None else self._given(outputs)
        X, L, gain, spread = self.X, self._L, None, None
        if method == "direct":
            value = _s2(y)
        elif method in ("pair", "triplet"):
            i = rng.permutation(self.n)                  # the first rows of X[i] move: a uniform choice, whatever the order
            value, gain = (_pair(f, X[i], y[..., i], L, rng) if method == "pair" else _triplet(f, X[i], y[..., i]))
        else:
            W = _blocks(f, X, y, L, rng, m)
            value, gain = _average(W)
            if m > 1:
                spread = np.std(W[..., 1:], axis=-1, ddof=1)
                # the threshold is the relative spread of the sample variance of n normal outputs, which no draw removes
                if np.max(_scatter(W)) > np.sqrt(2 / (self.n - 1)):
                    _scope.warn(f"the average over the {m + 1} blocks is not stable: their variances are so different that "
                                f"other draws would change it by about {100 * np.max(_scatter(W)):.0f} % (.spread gives the "
                                "standard deviation of the variances of the fresh blocks). The value is returned as it "
                                "is; for a stable average, start again with many more blocks", CalibrationWarning)
        return VarianceEstimate(_number(value), method, f.count, _number(gain), self._guarantee(method),
                                np.moveaxis(y, -1, 0), _number(spread))

    def _given(self, outputs):
        y = _values(outputs, "outputs")
        if y.ndim == 0 or len(y) != self.n:
            raise InputError(f"outputs must hold the values of F at the {self.n} measurements, one per row of X, got the "
                             f"shape {y.shape}")
        if not np.all(np.isfinite(y)):
            raise NonFiniteError("outputs must be finite")
        return np.moveaxis(y, 0, -1)


def _number(v):
    return float(v) if v is not None and np.ndim(v) == 0 else v


class _Function:
    """A function of the user at points (k, d), its values with the points on the last axis; the points are copies, and
    they are counted."""

    def __init__(self, func, name, number, vectorized):
        self.func, self.name, self.number, self.vectorized = func, name, number, vectorized
        self.count, self.shape = 0, None

    def __call__(self, P):
        with np.errstate(all="ignore"):
            if self.vectorized:
                y = _values(self.func(P[:, 0].copy() if self.number else P.T.copy()), self.name)
                if y.ndim == 0 or y.shape[-1] != len(P):
                    raise InputError(f"{self.name} received {len(P)} points on the last axis of its argument and returned "
                                     f"the shape {y.shape}: the points must be on the last axis of its result too")
                self._check(y.shape[:-1])
            else:
                y = []
                for p in P:
                    y.append(_values(self.func(float(p[0]) if self.number else p.copy()), self.name))
                    self._check(y[-1].shape)
                y = np.stack(y, -1)
        self.count += len(P)
        bad = ~np.isfinite(y)
        if np.any(bad):
            k = int(np.argmax(bad.reshape(-1, len(P)).any(0)))
            value = y.reshape(-1, len(P))[:, k]
            raise NonFiniteError(f"{self.name} is not finite ({value[~np.isfinite(value)][0]}) at the point {P[k]}: no "
                                 "draw is left out, since this would change the target; F must be defined wherever the "
                                 "normal distribution of the measurements puts them")
        return y

    def _check(self, shape):
        if self.shape is None:
            self.shape = shape
        if shape != self.shape:
            raise InputError(f"{self.name} must return arrays of the same shape at every point, got {self.shape} and "
                             f"{shape}")
