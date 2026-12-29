"""The variance of F over one measurement, from a few measurements of its input.

**Provisional API.** The input of a function F has been measured n times: n vectors of d numbers, taken as independent
normal vectors with the same unknown mean and the same covariance. The covariance is unknown (``Calibration(X)``), or
known up to a factor (``Calibration(X, shape=C)``: it is σ²C with C given and σ² unknown). The target is Var F(X), X one
measurement: the variance of the output *over one measurement*. It is not the variance of F at the mean of the n
measurements (n times smaller if F is nearly linear): for that one, declare the mean, of covariance ``cov``/n, with
:meth:`errorcalculus.Model.correlated` (:meth:`errorcalculus.Model.readings` in dimension 1) and propagate it.

The sample variance of the n outputs F(X₁), …, F(Xₙ) (``method="direct"``) has this target as its mean, whatever the
distribution of the measurements. When they are normal, the distribution of the measurements given their mean and their
estimated covariance does not depend on the unknown parameters. They can then be drawn again: averaging the sample variance
over such draws keeps its mean and never increases its spread. This costs further evaluations of F: two (``"pair"``), three
(``"triplet"``), or n for each complete draw (``"blocks"``).

A usual alternative, which draws from the normal distribution fitted to the measurements and takes the variance of the
outputs, is biased: for ``F = |x|²`` in two dimensions, a true variance of 6 and six measurements, its mean is 8.13.

If F is *known* to be a polynomial of degree at most 2, the mean of the sample variance over all such draws is computed
exactly from a few values of F (``"interpolation"``): no unbiased estimate has a smaller risk. ``"simplex"`` and
``"reflection"`` are cheaper in high dimension. :func:`plan` gives the risks before any measurement. ``"control"`` and
``"gradient"`` use such a polynomial as a control for a function that is not quadratic.

Quantities read separately, each a number of times of its own, have no common measurement: :meth:`Calibration.from_series`
takes one series of readings per quantity. The target is still the variance of F over one measurement, one reading of each quantity.

*Sources.* A sample drawn given its mean and its covariance matrix: R. C. H. Cheng, *J. Statist. Comput. Simul.* 21
(1985) 39–49, doi:10.1080/00949658508810795; D. T. Pham, *Mon. Weather Rev.* 129 (2001) 1194–1207; Ø. Langsrud,
*Statistics and Computing* 15 (2005) 53–60, doi:10.1007/s11222-005-4789-5, eq. (1)–(4) and (12)–(17) (random rotations,
any rank); given its mean and one scale: B. H. Lindqvist and G. Taraldsen, *Biometrika* 92 (2005) 451–464,
doi:10.1093/biomet/92.2.451, example 1. Averaging an estimator over such draws: J. E. Angus, *Math. Comput. Simulation* 35
(1993) 1–13, doi:10.1016/0378-4754(93)90033-Q; K. Y. F. Chan, S. M. S. Lee and K. W. Ng, *Stat. Comput.* 16 (2006) 267–277,
doi:10.1007/s11222-006-8078-8. The three measurements reflected by ``"triplet"`` are a
rotation restricted to a subspace (Langsrud 2005, eq. (43)–(45)); ``"pair"`` is one step of the random walk of M. Kac on
a sphere (E. A. Carlen, J. S. Geronimo and M. Loss, *SIAM J. Math. Anal.* 40 (2008) 327–364, doi:10.1137/070695423,
eq. (1.1)). The points of ``"simplex"`` are those of S. J.
Julier, *Proc. American Control Conference* (2003) 2430–2434, doi:10.1109/ACC.2003.1243439, turned at random as in A. Genz
and J. Monahan, *SIAM J. Sci. Comput.* 19 (1998) 426–439, doi:10.1137/S1064827595286803. The best unbiased estimate for a
polynomial in one dimension: M. H. Hoyle, *Ann. Math. Statist.* 39 (1968) 1125–1143; unbiased estimates for a normal vector:
S. G. Ghurye and I. Olkin, *Ann. Math. Statist.* 40 (1969) 1261–1271, doi:10.1214/aoms/1177697501. A control whose mean given
the estimated parameters is known: J. E. Angus (1993); a quadratic control for a variance under a prescribed distribution:
P. Chen, U. Villa and O. Ghattas, *J. Comput. Phys.* 385 (2019) 163–186, doi:10.1016/j.jcp.2019.01.047. The check of ``shape``:
D. J. Finney, *Biometrika* 30 (1938) 190–192, doi:10.1093/biomet/30.1-2.190; J. W. Mauchly, *Ann. Math. Statist.* 11 (1940) 204–209,
doi:10.1214/aoms/1177731915. For separate series, ``"direct"`` is a U-statistic of several samples, in the sense of W. Hoeffding,
*Ann. Math. Statist.* 19 (1948) 293–325, doi:10.1214/aoms/1177730196.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
import numbers
from dataclasses import dataclass

import numpy as np

from . import _scope
from ._array import QuantityArray
from ._core import Quantity, _asymmetric, _by_name, _not_symmetric, _symmetrise
from ._real import _check_arguments, real_array, refuse_complex
from .errors import CalibrationWarning, InputError, NonFiniteError
from .limits import RandomFunction, _freeze_fields, _FrozenMap, _reduce_frozen, _seed_sequence

__all__ = ["Calibration", "VarianceEstimate", "Options", "MethodOption", "plan", "Plan", "PlanRow", "CalibrationWarning"]

_TWICE, _FROM = 5, 100                                   # F is evaluated again at 5 points, from 100 evaluations on; at 1 below
_ROUNDING = 8 * np.finfo(float).eps                      # a relative gap between two values of F that is not a noise
_CONTRADICTED = 1e-4                                     # the largest rate of false alarms of the check of the shape
_SERIES, _CONFIRMED = 3000, 0.004                        # rounded readings: the series simulated, and the largest share as extreme
_PILOT = 4                                               # the default number of blocks of a pilot
_KEY = 6513004                                           # the module's own draws (:func:`_draws`)
_TARGET = "variance of F over one measurement (not of the mean of the {} measurements of {})"
_NORMAL = "for independent normal measurements with the same distribution, "
_ONLY = '. Outside this normal model, only "direct" keeps its guarantee'
_KNOWN = "of covariance σ²C, C the given shape"
_DEGREE = " and F a polynomial of degree at most 2 (declared, not checked)"
_GUARANTEE = {
    "direct": "unbiased for independent measurements with the same distribution, whatever this distribution (if the "
              "variance of F is finite)",
    "pair": f"unbiased {_NORMAL}{_KNOWN}; its risk is never above that of \"direct\", and it is below if F is not almost "
            f"everywhere constant (if F has a finite fourth moment){_ONLY}",
    "triplet": f"unbiased {_NORMAL}of any covariance; its risk is never above that of \"direct\", and it is below if F "
               f"is not almost everywhere affine (if F has a finite fourth moment){_ONLY}",
    "blocks": f"unbiased {_NORMAL}{{model}}; its risk is never above that of \"direct\" (if F has a finite fourth "
              f"moment){_ONLY}",
    "interpolation": f"unbiased, and of smallest risk among the unbiased estimates, {_NORMAL}{{model}}{_DEGREE}{_ONLY}",
    "simplex": f"unbiased {_NORMAL}{{model}}{_DEGREE}; equal to \"interpolation\" if the second derivatives of F are "
               f"proportional to C⁻¹{_ONLY}",
    "reflection": f"unbiased {_NORMAL}{{model}}{_DEGREE}; with few pairs, its risk is often above that of \"direct\"{_ONLY}",
    "control": f"unbiased {_NORMAL}{{model}} if F has a finite fourth moment (not checked), whatever its degree; its risk "
               f"may be above that of \"blocks\" for the same cost, or of \"direct\"{_ONLY}",
    "gradient": f"unbiased {_NORMAL}of any covariance, if F has a finite fourth moment and the gradient given, "
                f"even wrong, is at most a power of 1 + |x| (not checked); its risk may be above that of \"blocks\" for the same cost, or of \"direct\"{_ONLY}",
}
_CONDITIONS = {                                          # the same conditions in a few words, for the table of the options
    "direct": "independent measurements, any distribution",
    "pair": "normal measurements, covariance known up to a factor",
    "triplet": "normal measurements; no effect if F is affine",
    "blocks": "normal measurements",
    "interpolation": "normal measurements, F known to be quadratic (quadratic=True)",
    "simplex": "normal measurements, covariance known up to a factor, F known to be quadratic (quadratic=True)",
    "reflection": "normal measurements, F known to be quadratic (quadratic=True)",
    "control": "normal measurements, F nearly quadratic; look at .residual_ratio",
    "gradient": "normal measurements, F nearly quadratic; look at .residual_ratio",
}
_METHODS = tuple(_GUARANTEE)
_BUDGET = 10_000                                         # the evaluations that "direct" may make for separate series, without budget=
_ADVISED = 10**6                                         # the largest budget that a message advises: beyond, the grid may not fit in the memory
_STILL = 1e-12                                           # a relative range below which a quantity does not vary: the rounding errors of a difference
_SERIES_TARGET = "variance of F over one measurement, one reading of each of the {} quantities (not of F at their means)"
_READINGS = "unbiased for independent readings, whatever the distribution of each quantity (if the variance of F is finite)"
_NORMAL_READINGS = "for independent normal readings, with the same distribution in each series"
_ONLY_READINGS = '. Outside this normal model, only "direct" and "rows" keep their guarantee'
_SERIES_GUARANTEE = {
    "direct": f"{_READINGS}. If they are normal and F is affine in each quantity (a product), no unbiased estimate has a smaller risk",
    "rows": f"{_READINGS}; its risk is never below that of \"direct\"",
    "blocks": f"unbiased {_NORMAL_READINGS}; its risk is never above that of \"rows\" with one block (if F has a finite fourth "
              f"moment){_ONLY_READINGS}",
    "interpolation": f"unbiased, and of smallest risk among the unbiased estimates, {_NORMAL_READINGS}{_DEGREE}{_ONLY_READINGS}",
}
_SERIES_METHODS = tuple(_SERIES_GUARANTEE)
_SERIES_CONDITIONS = {
    "direct": "independent readings, any distribution",
    "rows": "independent readings, any distribution; for a grid too large for \"direct\"",
    "blocks": "normal readings",
    "interpolation": "normal readings, F known to be quadratic (quadratic=True)",
}
_DEGREE_CHECK = {"interpolation": 1, "simplex": 2, "reflection": 2}      # the evaluations that check the degree of F
_QUADRATIC = tuple(_DEGREE_CHECK)                        # they evaluate F at chosen points, not at the measurements
_CONTROLS = ("control", "gradient")
_SETTINGS = {"direct": ("outputs",), "pair": ("outputs",), "triplet": ("outputs",), "blocks": ("outputs", "blocks"),
             "interpolation": ("outputs",), "reflection": ("pairs",), "control": ("outputs", "blocks", "pilot"),
             "gradient": ("outputs", "blocks", "pilot", "gradient", "gradient_cost")}    # the settings that each method uses


def _missing(method, n, d, known) -> str | None:
    """What prevents a method, for n measurements in dimension d."""
    if method != "direct" and n < 3:
        return ('at least 3 measurements are needed (with 2, use "direct")'
                + (f". X is read as {n} measurements of {d} quantities, one per row" if n < d else ""))
    if method in ("pair", "simplex", "control") and not known:
        return ("the covariance must be known up to a factor (shape=)"
                + {"pair": ': with a free covariance, a pair cannot move; use "triplet" or "blocks"',
                   "simplex": '; use "interpolation" or "reflection"', "control": '; use "blocks" or "gradient"'}[method])
    if method == "pair" and d == 1:
        return 'in dimension 1 a renewed pair only exchanges its members; use "triplet" or "blocks"'
    return None


def _again(method, cost) -> int:
    """The number of evaluations that check F, for an estimate of this cost: :meth:`Calibration._check_degree` for a function
    declared quadratic, :meth:`_Function.check` otherwise."""
    return _DEGREE_CHECK.get(method) or (_TWICE if cost >= _FROM else 1)


def _total(method, cost):
    """The evaluations of a call, the check included: a method is available if this number is within the budget."""
    return cost + _again(method, cost)


def _room(method, budget):
    """The largest cost, the check left out, that a budget allows, to choose the settings: the largest x with :func:`_total` ≤ budget
    (a cost need not be a whole number, because of ``gradient_cost``)."""
    if budget is None:
        return None
    if method in _QUADRATIC:
        return budget - _again(method, 0)
    return budget - _TWICE if budget - _TWICE >= _FROM else min(budget - 1, np.nextafter(_FROM, 0))


def _cost(method, n, d, known, rank, gradient_cost=0, blocks=0, pairs=0, pilot=0):
    """The number of evaluations of F, without those that check F (:func:`_again`); ``rank`` is the number of
    directions that the measurements span."""
    r = d if known else rank
    polynomial = (r + 1) * (r + 2) // 2
    return {"direct": n, "pair": n + 2, "triplet": n + 3, "blocks": (blocks + 1) * n, "interpolation": polynomial,
            "simplex": d + 2, "reflection": 2 * pairs, "control": polynomial + (pilot + blocks + 1) * n,
            "gradient": (rank + 1) * (1 + gradient_cost) + (pilot + blocks + 1) * n}[method]


def _fitting(method, n, budget, fixed=0) -> dict:
    """The settings of a method: the default ones, or the largest that a budget allows; ``fixed`` is the cost without any
    fresh block."""
    if method == "reflection":
        return {"pairs": 2 * n if budget is None else max(2, int(budget // 2))}
    pilot = {"pilot": _PILOT} if method in _CONTROLS else {}
    if method == "blocks" or pilot:
        return {"blocks": 1 if budget is None else max(1, int((budget - fixed) // n)), **pilot}
    return {}


# ======================================================================================================================
# The estimators. X has the shape (..., n, d): one calibration, or many with leading axes. f takes points (..., k, d) and
# returns values (..., k); y = f(X). L is the Cholesky factor of the shape, None for a free covariance.
# ======================================================================================================================
def _s2(y):
    return np.var(y, axis=-1, ddof=1)


def _centred(X):
    c = X.mean(-2, keepdims=True)
    return c, X - c


def _whiten(R, L):
    """R L⁻ᵀ, by one linear system for all the rows."""
    return np.linalg.solve(L, R.reshape(-1, len(L)).T).T.reshape(R.shape)


def _norm(R, L):
    """√tr(R C⁻¹ Rᵀ), C = L Lᵀ, shape (..., 1, 1)."""
    return np.sqrt(np.sum(_whiten(R, L)**2, (-2, -1), keepdims=True))


def _scale(R, L):
    """The estimate s of σ, shape (..., 1, 1), for a covariance σ²C."""
    return _norm(R, L) / np.sqrt(R.shape[-1] * (R.shape[-2] - 1))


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


def _reduced(X):
    """The mean, the residuals in units of the size t of each column, and t. A column that does not vary gives zeros, not the
    rounding error of its mean."""
    c, R = _centred(X)
    R = np.where(np.ptp(X, axis=-2, keepdims=True) > 0, R, 0.0)
    t = np.sqrt(np.sum(R**2, -2, keepdims=True))
    t = np.where(t > 0, t, 1.0)
    return c, R / t, t


def _axes(R, rank):
    """Orthonormal directions of the space spanned by the residuals, shape (..., d, rank), and the singular values: they
    depend on R through RᵀR only (the largest coordinate of each direction is made positive: the first one if several are
    equal, up to the rounding errors)."""
    s, V = np.linalg.svd(R, full_matrices=False)[1:]
    V = V[..., :rank, :]
    size = np.abs(V)
    V = V * np.sign(np.take_along_axis(V, np.argmax(size > (1 - 1e-6) * size.max(-1, keepdims=True), -1)[..., None], -1))
    return np.swapaxes(V, -1, -2), s[..., :rank]


def _polynomial(f, c, M):
    """The slope β and the second derivatives D at 0 of the polynomial of degree 2 equal to z ↦ F(c + M z) at 0, ±eᵢ and
    eᵢ + eⱼ, i < j: (r + 1)(r + 2)/2 points, r the number of columns of M."""
    r = M.shape[-1]
    I, (i, j) = np.eye(r), np.triu_indices(r, 1)
    y = f(c + np.concatenate([np.zeros((1, r)), I, -I, I[i] + I[j]]) @ np.swapaxes(M, -1, -2))
    centre, p, q = y[..., :1], y[..., 1:r + 1], y[..., r + 1:2 * r + 1]
    D = (p + q - 2 * centre)[..., None] * I
    D[..., i, j] = D[..., j, i] = y[..., 2 * r + 1:] - p[..., i] - p[..., j] + centre
    return (p - q) / 2, D


def _weight(n, d):
    """(1 − 2/n)·ν/(ν + 2), ν = d(n − 1): the weight that corrects the part of the second derivatives."""
    return (1 - 2 / n) * d * (n - 1) / (d * (n - 1) + 2)


def _mean_direct(beta, D, n, known):
    """The mean of the direct variance over the draws, for a polynomial of slope β and second derivatives D in the
    coordinates z of :func:`_frame`."""
    b, t = np.sum(beta**2, -1), np.sum(D**2, (-2, -1))
    if known:
        return b + _weight(n, D.shape[-1]) * t / 2
    k = n - 1
    return b + k * (k * t - np.trace(D, axis1=-2, axis2=-1)**2) / (2 * n * (n + 1))


def _frame(X, L, rank):
    """Coordinates z whose unit is one standard deviation: the mean c, M with x = c + M z and M Mᵀ the estimated covariance, and
    N that gives them, z = Nᵀ(x − c)."""
    if L is None:                                        # in reduced units: the result does not depend on the units of x
        c, R, t = _reduced(X)
        B, s = _axes(R, rank)
        t, s = np.swapaxes(t, -1, -2), s[..., None, :] / np.sqrt(X.shape[-2] - 1)
        return c, t * B * s, B / t / s
    c, R = _centred(X)
    s = _scale(R, L)
    return c, s * L, np.linalg.inv(L).T / np.where(s > 0, s, 1.0)


def _interpolation(f, X, L, rank):
    return _mean_direct(*_polynomial(f, *_frame(X, L, rank)[:2]), X.shape[-2], L is not None)


def _simplex(f, X, L, rng):
    n, d = X.shape[-2:]
    c, M, _ = _frame(X, L, d)
    w = _weight(n, d)
    r = np.sqrt(w * (d + 2))
    V = np.sqrt((d + 1) / d) * _contrasts(d + 1).T @ _haar(X.shape[:-2], d, rng)          # d + 1 unit vectors of sum 0
    y = f(np.concatenate([c, c + r * V @ np.swapaxes(M, -1, -2)], -2))
    a = y[..., 1:] - y[..., :1]
    slope = d / (r * (d + 1)) * np.sum(a[..., None] * V, -2)
    trace = 2 * d / (r**2 * (d + 1)) * a.sum(-1)
    return np.sum(slope**2, -1) + w * trace**2 / (2 * d)


def _reflection(f, X, L, rng, N):
    n, d = X.shape[-2:]
    c, R = _centred(X)
    if L is None:
        w = rng.standard_normal((*X.shape[:-2], N, n - 1))
        step = w / np.linalg.norm(w, axis=-1, keepdims=True) @ (_contrasts(n) @ R)
    else:
        step = rng.standard_normal((*X.shape[:-2], N, d)) @ np.swapaxes(_frame(X, L, d)[1], -1, -2)
    y = f(np.concatenate([c + step, c - step], -2))
    odd, even = (y[..., :N] - y[..., N:]) / 2, (y[..., :N] + y[..., N:]) / 2
    return np.mean(odd**2, -1) + ((n - 1) / n if L is None else _weight(n, d)) * _s2(even)


def _surrogate(beta, D, Z):
    """The polynomial of slope β and second derivatives D (0 at 0) at the points Z, shape (..., k, r)."""
    return np.einsum("...kr,...r->...k", Z, beta) + np.einsum("...ki,...ij,...kj->...k", Z, D, Z) / 2


def _slope(ab, bb):
    return np.clip(ab / np.where(bb > 0, bb, 1.0), 0.0, 1.0)


def _corrected(f, q, mean, X, y, L, rng, m, pilot, coefficient):
    """γ·``mean`` + the average of W_F − γ·W_q over the measurements and m new blocks, W the sample variances of f and q on
    a block, ``mean`` the exact mean of W_q over the draws; γ and the ratio Var(W_F − γ W_q)/Var(W_F).

    γ is 1, or estimated on ``pilot`` other blocks and brought into [0, 1]. The pilot depends on the measurements through
    their mean and estimated covariance only, and never on y, so that γ creates no bias. For the ratio, each block of the
    pilot is judged with the mean and the coefficient of the others: fitted on it too, they would leave too little."""
    Y = [_draw(X, L, rng) for _ in range(pilot + m)]
    V = [f(P) for P in Y]
    F = np.stack([_s2(v) for v in V + [y]], -1)
    size = np.max(np.abs(np.stack(V[:pilot], -1)), (-2, -1))
    Q = np.stack([_s2(q(P)) for P in Y + [X]], -1)
    a, b = F[..., :pilot], Q[..., :pilot]
    v = a.mean(-1)                                       # below: nothing to remove, only the rounding errors of F
    varies = np.sqrt(_s2(a)) > 1e-9 * v + _ROUNDING * size * np.sqrt(v)
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    gamma, others = np.ones(a.shape[:-1]), 1.0
    if coefficient:
        ab, bb = np.sum(a * b, -1, keepdims=True), np.sum(b * b, -1, keepdims=True)
        gamma, w = _slope(ab, bb)[..., 0], pilot / (pilot - 1)
        others = _slope(ab - w * a * b, bb - w * b * b)  # the same sums without one block
    rest = F - gamma[..., None] * Q
    ratio = np.where(varies, np.sum((a - others * b)**2, -1) / np.where(varies, np.sum(a * a, -1), 1.0), np.nan)
    return gamma * mean + rest[..., pilot:].mean(-1), gamma, ratio


def _control(f, X, y, L, rng, m, pilot):
    c, M, N = _frame(X, L, None)
    beta, D = _polynomial(f, c, M)
    return _corrected(f, lambda Y: _surrogate(beta, D, (Y - c) @ N),
                      _mean_direct(beta, D, X.shape[-2], True), X, y, L, rng, m, pilot, True)


def _step(s):
    """How far from the mean the gradient is taken, along each direction; s: the singular values of the residuals. No step is
    the best one for all functions. This one is √(n − 1) standard deviations in one dimension, exact for a polynomial of degree 2."""
    return np.sqrt(np.sum(s**2, -1) / s.shape[-1])


def _gradient(f, g, X, y, rng, rank, m, pilot):
    """g takes points (..., k, d) and returns the gradients (..., k, d). The points are on axes in the units of x; the
    polynomial is then written in the coordinates of :func:`_frame`, precise whatever these units."""
    c, M, N = _frame(X, None, rank)
    B, s = _axes(_centred(X)[1], rank)
    h = _step(s)[..., None, None]
    G = g(np.concatenate([c, c + h * np.swapaxes(B, -1, -2)], -2))
    K = (G[..., 1:, :] - G[..., :1, :]) @ M / h          # the derivatives of the slope in z along the axes, then in z
    K = np.swapaxes(M, -1, -2) @ B @ K
    beta, D = (G[..., :1, :] @ M)[..., 0, :], (K + np.swapaxes(K, -1, -2)) / 2
    value, _, ratio = _corrected(f, lambda Y: _surrogate(beta, D, (Y - c) @ N),
                                 _mean_direct(beta, D, X.shape[-2], False), X, y, None, rng, m, pilot, False)
    return value, ratio


def _scatter(W):
    """The relative spread that the draws leave in the average of the variances W: s(W)/√k over the average."""
    v = W.mean(-1)
    return np.sqrt(_s2(W) / W.shape[-1]) / np.where(v > 0, v, 1.0)


def _misfit(C, S, k):
    """For each pair of coordinates of normal vectors of covariance σ²C, S the sum of the products of their residuals and k its
    degrees of freedom: two bounds of the probability of a gap as large between S and σ²C, σ unknown. No unknown parameter is left.

    Sizes: the ratio of the two variances, over that of C. With T = (u − 1)/√((u + 1)² − 4ρ²u), u this ratio and ρ the
    correlation in C, (1 − |T|)/2 is the lower of B and 1 − B, B of distribution Beta(k/2, k/2) (Finney 1938); the bound of its tail is the
    first term of the series over 1 − 2x. Sizes and correlation together: the criterion W of sphericity (Mauchly 1940), for which P(W < w) = w^((k − 1)/2) in dimension 2."""
    s = np.sqrt(np.diag(C))
    r, S, h = C / np.outer(s, s), S / np.outer(s, s), k / 2
    v = np.diagonal(S, axis1=-2, axis2=-1)
    a, b, w = v[..., None], v[..., None, :], 1 - r**2
    with np.errstate(all="ignore"):
        T = np.abs(a - b) / np.sqrt((a + b)**2 - 4 * r**2 * a * b)
        x = np.maximum(1 - T, 0) / 2
        sizes = 2 * np.exp(h * np.log(x * (1 - x)) + math.lgamma(2 * h) - 2 * math.lgamma(h)) / (h * (1 - 2 * x))
        W = 4 * w * (a * b - S**2) / (a + b - 2 * r * S)**2
        both = np.clip(W, 1e-13, 1) ** (h - 0.5)         # the same probability for all points on one line, whatever their rounding errors
    return tuple(np.where(np.isnan(p) | (np.eye(len(C)) > 0), 1.0, np.minimum(p, 1.0)) for p in (sizes, both))


def _improbable(C, S, n):
    """The lower of the two bounds of :func:`_misfit`; 1 for a coordinate that does not vary, on which nothing is judged."""
    v = np.diagonal(S, axis1=-2, axis2=-1)
    still = np.minimum(v[..., None], v[..., None, :]) == 0
    return np.where(still, 1.0, np.minimum(*_misfit(C, S, n - 1)))


def _proportional(C, S):
    """Whether S is proportional to C, to 1e-6 on the sizes and on the correlations."""
    s, t = np.sqrt(np.diag(C)), np.sqrt(np.diagonal(S, axis1=-2, axis2=-1))
    with np.errstate(all="ignore"):                      # a coordinate that does not vary: never
        gap = np.abs(S / (t[..., None] * t[..., None, :]) - C / np.outer(s, s))
    return (np.ptp(t / s, axis=-1) < 1e-6 * np.max(t / s, axis=-1)) & np.all(gap <= 1e-6, (-2, -1))


def _step_of_the_readings(x):
    """The largest step of which all the gaps between the readings x of a quantity are multiples, to 1e-6 of their range (algorithm of
    Euclid). For readings that are not rounded, it is 0 or very small."""
    u = np.unique(x)
    gaps, tiny = np.diff(u), 1e-6 * (u[-1] - u[0])
    gaps = gaps[gaps > tiny]
    while len(gaps):
        g = gaps.min()
        rest = np.abs(gaps - g * np.round(gaps / g))
        rest = rest[rest > tiny]
        if len(rest) == 0:
            return g
        gaps = np.append(np.unique(rest), g)
    return 0.0


def _confirmed(X, C, seen_in):
    """Whether readings rounded like those of X would show what was seen in X in less than a share ``_CONFIRMED`` of the cases if C were
    right; and whether they are rounded. ``seen_in`` receives the sums of the products of the residuals of many series, and tells for
    each one whether it shows it. With few readings, or a step as large as the errors, points on a line, equal readings and simple
    correlations such as 1/2 are ordinary, and the distributions of :func:`_misfit` do not hold.

    The series have the size and the mean of X, normal errors of covariance s²C, and each quantity is rounded to its step. s² comes
    from the variances alone: the rounding would make it much too large through the inverse of a C with strong correlations. The draws are
    always the same; F and the seed of the user play no part."""
    n, d = X.shape
    size = np.sqrt(np.mean(X.var(0, ddof=1) / np.diag(C)))
    step = np.array([_step_of_the_readings(x) for x in X.T])
    step = np.where(step > 1e-3 * size * np.sqrt(np.diag(C)), step, 0.0)
    if not np.any(step):
        return True, False
    rng, on = np.random.default_rng(_KEY), step > 0
    L, c = size * np.linalg.cholesky(C).T, X.mean(0) - X[0]
    many = min(_SERIES, max(250, 4_000_000 // (n * d)))  # fewer series for many readings, in groups of at most about 10⁶ numbers
    group = min(500, max(1, 1_000_000 // (n * d)))
    seen = 0
    for k in range(0, many, group):
        Z = c + rng.standard_normal((min(group, many - k), n, d)) @ L
        Z[..., on] = step[on] * np.round(Z[..., on] / step[on])
        R = _centred(Z - Z[:, :1])[1]                    # exactly 0 for a column of equal readings
        seen += np.count_nonzero(seen_in(np.swapaxes(R, 1, 2) @ R))
        if seen >= _CONFIRMED * many:
            return False, True
    return True, True


def _unstable(W, n):
    """Whether this spread is above that of the sample variance of n normal outputs, which no draw removes; the threshold is
    raised for few blocks, whose spread is badly known (by measurement: |x|² then gives an alarm in less than 1 % of the cases)."""
    return _scatter(W) > (1 + 2 / (W.shape[-1] - 1)) * np.sqrt(2 / (n - 1))


# ======================================================================================================================
# Quantities read separately: a list of series, the readings on the last axis, with the same leading axes
# ======================================================================================================================
def _grid(series):
    """All the combinations of one reading of each quantity, one per row; the last quantity varies fastest."""
    return np.stack([g.ravel() for g in np.meshgrid(*series, indexing="ij")], -1)


def _complete(y, sizes):
    """The mean of (y − y′)²/2 over the pairs of combinations that differ by the reading of *every* quantity, y the values on the
    grid (last axis). The sum of y′ over the partners of a combination is made one quantity after the other."""
    y = y - y[..., :1]                                   # exactly 0 for a constant; then the mean, against the cancellations
    y = (y - y.mean(-1, keepdims=True)).reshape(*y.shape[:-1], *sizes)
    axes, others = tuple(range(-len(sizes), 0)), y
    for k in axes:
        others = others.sum(k, keepdims=True) - others
    return np.maximum(np.mean(y**2, axes) - np.mean(y * others, axes) / math.prod(m - 1 for m in sizes), 0.0)


def _rows(series, rng):
    """As many measurements as the shortest series: readings chosen at random in each one, none twice, in a random order. Their values play no part."""
    n = min(x.shape[-1] for x in series)
    return np.stack([x[..., rng.permutation(x.shape[-1])[:n]] for x in series], -1)


def _redrawn(x, rng):
    """New readings of one quantity, drawn given the mean and the variance of x, both unchanged by the draw."""
    first = x[..., :1]
    c = (x - first).mean(-1, keepdims=True)
    size = np.max(np.abs(x - first), -1, keepdims=True)
    size = np.where(size > 0, size, 1.0)
    g = rng.standard_normal(x.shape)
    g -= g.mean(-1, keepdims=True)
    return first + c + size * g * (np.linalg.norm((x - first - c) / size, axis=-1, keepdims=True) / np.linalg.norm(g, axis=-1, keepdims=True))


def _mean_over_series(beta, D, sizes):
    """The mean of the variance over all the draws of :func:`_redrawn`, for a polynomial of slope β and second derivatives D at the means, in units
    of the standard deviation of each quantity."""
    n = np.asarray(sizes, float)
    w = 1 - 1 / n[:, None] - 1 / n
    w[np.diag_indices(len(n))] = (1 - 2 / n) * (n - 1) / (n + 1)
    return np.sum(beta**2, -1) + np.sum(w * D**2, (-2, -1)) / 2


# ======================================================================================================================
# The interface
# ======================================================================================================================
@dataclass(frozen=True)
class VarianceEstimate:
    """An estimate of the variance of F over one measurement (:meth:`Calibration.variance`).

    ``variance`` is the estimate, a number, or an array when F has several outputs; ``std`` is its square root, a standard
    deviation, and NaN if the estimate is negative. The variance is unbiased; its square root is too small on average: for ``"direct"`` and
    ``|x|²`` in the example of the page, 0.80 times the standard deviation for n = 3 and 0.89 times for n = 6. ``evaluations`` counts the
    evaluations of F made by the call; ``guarantee`` gives the conditions under which the estimate is unbiased, which the program does not check;
    ``target`` recalls what is estimated; ``outputs`` holds the values of F at the measurements, one per row of X (first
    axis; None if the call does not have them).

    ``gain`` is an unbiased estimate of the decrease of the risk E(variance − target)² with respect to ``"direct"``, in the
    squared unit of the variance, under the conditions of the guarantee: (W − W′)²/4 for the two variances averaged by
    ``"pair"`` and ``"triplet"``, m/(m + 1) times the sample variance of the m + 1 variances averaged by ``"blocks"``;
    None for the other methods. It is itself very uncertain: it describes a method, not one estimate.

    ``stderr`` holds, for ``"direct"``, the standard errors of ``"variance"`` and ``"std"`` by the delete-one jackknife (NaN
    for two measurements; 0, with a warning, if the outputs are all at the same distance of their mean). With a few measurements they are themselves rough, and most often too small: compare the methods with
    :func:`plan` instead. It is None for the other methods: the dispersion of their draws does not contain the error that comes
    from the measurements themselves, and no estimate of it is proved here. It is None too for quantities read separately
    (:meth:`Calibration.from_series`), as ``gain``; for them ``outputs`` holds, for ``"direct"``, the values of F at all the combinations, one axis per
    quantity, and ``spread`` exists for ``"rows"`` too.

    ``spread`` is, for ``"blocks"``, the sample standard deviation of the variances of the m fresh blocks (None for one
    block, and for the other methods).

    ``residual_ratio`` is, for ``"control"`` and ``"gradient"``, the diagnostic of the pilot: the variance over the draws of
    what the polynomial leaves, over that of a block without control. The control is worth its cost when this ratio is below
    (m + 1)·n/evaluations (those that check F left out); a :class:`~errorcalculus.CalibrationWarning` says when it is not. It is estimated
    on a few blocks, each judged with the mean and the coefficient of the others, hence uncertain, and rather too large than too
    small for ``"control"``. With the 4 blocks of the default pilot the warning is a rough judge: in simulations it came in about 1 case out
    of 10 where the control did help (up to 4 near the limit), and in 8 out of 10 where it did not;
    ``pilot=16`` gave 1 out of 30 and 9 out of 10. No warning is not a proof that the control helps. The comparison is with ``"blocks"`` for the same
    covariance: ``"gradient"`` does not use ``shape``, and if it is given, ``"blocks"``, which uses it, may be better without any
    warning. NaN if the variance does not change from a block to another. ``coefficient`` is the
    coefficient γ of ``"control"``.

    An estimate may be negative: it is returned as it is, with a :class:`~errorcalculus.CalibrationWarning`; replacing it
    by 0 would create a bias."""

    variance: float | np.ndarray
    std: float | np.ndarray
    stderr: dict | None
    method: str
    evaluations: float
    gain: float | np.ndarray | None
    guarantee: str
    outputs: np.ndarray | None
    spread: float | np.ndarray | None = None
    coefficient: float | np.ndarray | None = None
    residual_ratio: float | np.ndarray | None = None
    target: str = "variance of F over one measurement"

    def __post_init__(self):
        _freeze_fields(self)

    def __reduce__(self):
        return _reduce_frozen(self)

    def __str__(self) -> str:
        def show(a):
            return f"{a:.6g}" if np.ndim(a) == 0 else "\n" + np.array2string(a, precision=6)
        return (f"{self.target}: {show(self.variance)}\nstandard deviation (the square root, too small on average): {show(self.std)}\n"
                f"method {self.method!r}, {self.evaluations} evaluations of F\n{self.guarantee}")


@dataclass(frozen=True)
class MethodOption:
    """One line of :class:`Options`: a method, the number of evaluations of F it needs with these ``settings`` (those at
    the measurements, and those that check F, included), whether it is available, and a ``note`` that says what it requires or what is missing."""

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
            cost = "—" if not r.available else str(r.evaluations)
            settings = "".join(f"{k}={v}, " for k, v in r.settings.items()) if r.available else "not available: "
            lines.append(f"{r.method:15s}{cost:>12s}  {settings}{r.note}")
        return "\n".join(lines)


def _draws(seed) -> np.random.Generator:
    """The generator of the module for a seed. Its key makes its draws independent of those that the same seed gives to
    ``default_rng``, with which the measurements may have been simulated, or to another module."""
    if isinstance(seed, (np.random.Generator, np.random.RandomState)):
        raise InputError("seed must be an integer, a sequence of integers or a numpy SeedSequence, not a generator: "
                         "the same seed gives the same estimate")
    s = _seed_sequence(seed)
    return np.random.default_rng(np.random.SeedSequence(s.entropy, spawn_key=(*s.spawn_key, _KEY), pool_size=s.pool_size))


def _count(value, name, least=1) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
        raise InputError(f"{name} must be an integer, at least {least}")
    return int(value)


def _gradient_cost(value) -> float:
    try:
        c = float(refuse_complex(value, "gradient_cost"))
    except (TypeError, ValueError):
        c = np.nan
    if isinstance(value, bool) or not 0 <= c < np.inf:
        raise InputError("gradient_cost must be given for \"gradient\": what a gradient costs in addition to a value of F, "
                         "in evaluations of F (0 if it comes with the value, d for forward differences)")
    return c


def _errors(y, value):
    """The standard deviation, and the standard errors of ``"direct"`` (y its outputs; None for another method)."""
    std = np.sqrt(np.where(value >= 0, value, np.nan))
    if y is None:
        return std, None
    n = y.shape[-1]
    if n < 3:
        se = np.full(np.shape(value), np.nan)
    else:                                                # the jackknife: s² without yᵢ is linear in (yᵢ − mean)²
        se = np.std((y - y.mean(-1, keepdims=True))**2, axis=-1, ddof=1) * np.sqrt(n) / (n - 2)
    return std, {"variance": se, "std": np.where(se == 0, 0.0, se / np.where(std > 0, 2 * std, 1.0))}


def _values(r, name) -> np.ndarray:
    """A copy of what a function of the user returned."""
    if isinstance(r, (Quantity, QuantityArray)):
        raise InputError(f"{name} returned a quantity on plain numbers: it must return real numbers")
    if r is None:
        raise InputError(f"{name} returned None: it has no return statement, or one without a value")
    refuse_complex(r, name)
    try:
        r = np.array(r, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must return real numbers, or arrays of them of a fixed shape") from exc
    if r.size == 0:
        raise InputError("outputs is an empty array: it must hold at least one number per measurement" if name == "outputs" else
                         f"{name} returned an empty array: it must return at least one number")
    return r


class Calibration:
    """n measurements of the input of a function, one per row of ``X`` (n rows, d columns; a sequence of n numbers for a
    single coordinate, and F then receives a number). With one sequence per quantity, give ``np.column_stack([U, I])``, not
    ``[U, I]`` or ``np.array([U, I])``, as to ``np.cov``: they are read as two measurements. A :class:`~errorcalculus.CalibrationWarning`
    says it for a list with n ≤ d, and for an array without ``shape`` with n < d.
    In the other cases, only the words "n measurements of d quantities" in the result tell how X was read. If X is right, silence the warning by
    ``warnings.filterwarnings("ignore", "X is read as")``.

    They are taken as independent normal vectors with the same mean and the same covariance, both unknown. If the
    covariance is known up to a factor (equal and independent noises on every coordinate: ``shape=np.eye(d)``), give it as
    ``shape``, a symmetric (to 1e-9 on the correlations) positive definite matrix of variances and covariances, not standard deviations
    (a number in dimension 1): only its factor is then estimated, with d(n − 1) degrees of freedom instead of n − 1. A wrong shape makes the
    estimates of the methods that use it wrong, by any factor: ``np.eye(d)`` with two different units, for instance. A :class:`~errorcalculus.CalibrationWarning` comes when the variances
    or the correlation of two coordinates of X would be so far from C less than once in 10 000 for normal measurements. If the
    readings are rounded (all the gaps between those of a quantity are multiples of one step), the warning comes only if a simulation of
    normal readings of covariance proportional to C, rounded in the same way, gives such a gap less than 4 times in 1000. For
    3 to 20 measurements of 2 to 5 quantities, correlations up to 0.9 and steps up to twice the error, false alarms stayed below 1 in 200.
    One step per quantity is assumed: with one more digit on one reading of each quantity, or a display that changes its range, they
    reached 10 in 100. The price: with few rounded readings, a wrong correlation is seldom seen. With 3 measurements of 19 quantities or more, it never is. For errors far from normal (exponential, Student), false alarms
    can reach several in 100.
    Another warning, with or without ``shape``, names a quantity that does not vary in X. No warning proves
    nothing: for d = 2 and n = 6, ``np.eye(2)`` is seen in 37 % of the cases when one error is 10 times the other, and nearly always when it is 100 times.
    C must not be computed from these measurements: neither their covariance (a warning says
    it, but not with a few rounded readings, whose covariance is often that of a right C by chance) nor the diagonal matrix of their
    variances (nothing says it). Without another source for C, give ``Calibration(X)``.

    ``mean`` is the mean of the measurements and ``cov`` the estimated covariance of *one measurement*. To propagate the
    mean of the n measurements of ``Calibration(X)``, use :meth:`errorcalculus.Model.correlated`, with ``cov=c.cov / n`` and ``df=n - 1``
    (:meth:`errorcalculus.Model.readings` in dimension 1).

    If each quantity was read separately, a number of times of its own, use :meth:`from_series`.

    :meth:`variance` estimates the variance of F over one measurement; :meth:`options` lists the methods and their cost
    without evaluating F."""

    def __init__(self, X, *, shape=None):
        try:
            rows = [len(r) for r in X if np.ndim(r) == 1] if isinstance(X, (list, tuple)) else []
            if len(set(rows)) > 1:
                raise InputError(f"the rows of X have different lengths ({', '.join(map(str, sorted(set(rows))))}): a row holds the d quantities "
                                 "of one measurement. If each row holds the readings of one quantity, read separately, give Calibration.from_series(X) for "
                                 "the variance of F over one measurement; for the error of F at the means, declare each one with Model.readings")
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
        if rows and self.n <= self.d or shape is None and self.n < self.d:
            _scope.warn(f"X is read as {self.n} measurements of {self.d} quantities, one per row. If each row holds the measurements of one "
                        "quantity, as for np.cov, give X.T (np.column_stack(X) for a list), or Calibration.from_series(list(np.asarray(X))) if each one was read separately. If X is right, silence this warning: "
                        "`warnings.filterwarnings(\"ignore\", \"X is read as\")`", CalibrationWarning)
        C = None if shape is None else self._matrix(shape)
        self._L = None if shape is None else np.linalg.cholesky(C)
        c, R = _centred(X)
        R = np.where(np.ptp(X, axis=0) > 0, R, 0.0)
        if self._L is not None:
            varies = np.where(np.ptp(X, axis=0) > _STILL * np.max(np.abs(X), axis=0), R, 0.0)
            self._check_shape(C, varies.T @ varies)
        if self._L is None or self.d == 1:               # with a shape, the check above names them
            self._warn_still(X.T, ("in X", "in X"))
        self.mean = c[0]
        self._equal = not np.any(R)
        self._rank = min(self.n - 1, int(np.linalg.matrix_rank(_reduced(X)[1])))        # n − 1: the residuals have the sum 0
        self.cov = (R.T @ R / (self.n - 1) if shape is None else
                    _scale(R, self._L)[0]**2 * (self._L @ self._L.T))
        self.mean.setflags(write=False)
        self.cov.setflags(write=False)

    _series = None                                       # also for an object pickled by 0.9.0

    @classmethod
    @_by_name(lambda *_: "from_series takes one argument, the list of the series: write Calibration.from_series([U, I])")
    def from_series(cls, series) -> Calibration:
        """Quantities read separately: ``Calibration.from_series([U, I])``, one sequence of readings per quantity, of any lengths (2 at least).

        The target is the variance of F over **one measurement**, one reading of each quantity: how much F(x) changes if every quantity is read again
        *once*. It is not the error of F at the means of the series, which is much smaller: for that one, declare each series with
        :meth:`errorcalculus.Model.readings`, which declares its *mean*, and propagate.

        The readings are taken as independent, in each series and from a series to another. If the quantities were read *together* (U and I at
        the same instants), their errors may be correlated, and nothing detects it here, even if the lengths are equal:
        give ``Calibration(np.column_stack([U, I]))``.

        F receives an array of K numbers, one per quantity, in the order of the list. ``n`` is the tuple of the lengths, ``X`` that of the series,
        ``mean`` holds the means and ``cov`` the diagonal matrix of the variances of one reading. The methods of :meth:`variance` are then:

        - ``"direct"``: F at **all the combinations** of the readings, n₁·n₂·…·n_K evaluations, and the mean of (y − y′)²/2 over the pairs of combinations that
          differ by the reading of every quantity. No draw, and no assumption on the distributions. F must be defined at all the combinations, even if
          they were never observed together. Above ``budget`` evaluations (10 000 by default, the check included), it is refused before any evaluation.
        - ``"rows"`` (``blocks``·min n evaluations, 1 block by default): measurements made up at random, each reading used once at most
          in a block; the mean of the sample variances of ``blocks`` such blocks, which approaches ``"direct"``. No assumption on the distributions.
          If F is not defined at a combination, most seeds may not meet it: to change the seed until none does would create a bias.
        - ``"blocks"`` (normal readings; (m + 1)·min n evaluations, m = ``blocks``, 1 by default): one block of ``"rows"``, and m others
          whose series are drawn again given their mean and their variance. At least one series must have 3 readings.
        - ``"interpolation"`` (normal readings, ``quadratic=True``; (K + 1)(K + 2)/2 evaluations, less if a series does not vary): the mean of ``"direct"`` over all
          these draws, computed exactly for a polynomial of degree at most 2.

        One to five more evaluations check F. No standard error is given (``stderr`` is None). For an F nearly affine at the scale of the errors, all this
        brings nothing: the first order gives the same variance of one measurement, with ``x = m.correlated(c.mean, cov=c.cov)`` in a
        :class:`~errorcalculus.Model` m, and ``F(x).std**2``.

        A :class:`~errorcalculus.CalibrationWarning` comes if the series, of equal lengths, look like the rows of a table, which would be read in the
        wrong direction: the readings of a series are then more scattered, relative to their size, than from one series to the next. If the two scatters are alike,
        it comes if the list has as many series as readings in each one, or more. Another one names a series whose readings are all equal, to 1e-12. ``shape``, ``outputs`` and the other methods are not available for separate series, and :func:`plan` does not treat them."""
        if getattr(series, "ndim", 1) == 2:
            raise InputError("from_series takes one sequence of readings per quantity, and this is a table. If each row is one measurement of all the "
                             "quantities, read together, give Calibration(X); if its columns are quantities read separately, "
                             "Calibration.from_series(list(np.asarray(X).T)); if its rows are, Calibration.from_series(list(np.asarray(X)))")
        if isinstance(series, Mapping):
            raise InputError("from_series takes a list of series, not a dict: for a dict d, give list(d.values()). F then receives the quantities as "
                             "x[0], x[1], ..., in this order")
        try:
            series = [] if isinstance(series, (str, bytes)) else list(series)
        except TypeError as exc:
            raise InputError("from_series takes a sequence of series: a sequence of readings for each quantity") from exc
        if series and all(np.ndim(x) == 0 for x in series):
            raise InputError("from_series takes a sequence of readings for each quantity, as [U, I], not numbers; for the readings x of "
                             "a single quantity, give Calibration(x)")
        if len(series) < 2:
            raise InputError("from_series needs at least 2 quantities; for the readings x of a single one, give Calibration(x)")
        self = cls.__new__(cls)
        self._series = tuple(cls._readings(k, x) for k, x in enumerate(series))
        self.X, self.n, self.d = self._series, tuple(map(len, self._series)), len(series)
        self._number, self._L = False, None
        self.mean = np.array([x[0] + np.mean(x - x[0]) for x in self.X])
        width = [np.ptp(x) or 1.0 for x in self.X]       # in units of the range: the squares of very small readings would vanish
        self._std = np.array([w * np.std((x - x[0]) / w, ddof=1) for x, w in zip(self.X, width)])
        self.cov = np.diag(self._std**2)
        self._rank = int(np.count_nonzero(self._std))
        if len(set(self.n)) == 1 and self._like_rows(np.array(self.X)):
            _scope.warn(f"the list is read as {self.d} quantities, each read {self.n[0]} times. If each of its elements is one measurement of all the "
                        "quantities, as the rows of a table, give Calibration(np.array(x)) for quantities read together, or "
                        "Calibration.from_series(list(np.array(x).T)) for quantities read separately, x being this list. If it is right, silence this warning: "
                        "`warnings.filterwarnings(\"ignore\", \"the list is read as\")`", CalibrationWarning)
        self._warn_still(self.X, ("in its series", "in their series"))
        for a in (*self.X, self.mean, self.cov):
            a.setflags(write=False)
        return self

    @staticmethod
    def _like_rows(X) -> bool:
        """Whether a list of series of equal lengths looks like the rows of a table, one measurement of all the quantities in each. The readings of one quantity
        are close to each other, those of several quantities are not: the relative scatter inside the elements of the list is compared with that from one
        to the next, in root mean square. If the two are alike (readings around 0, or 2 or 3 of them), only the numbers of rows and columns are left."""
        inside, across = (np.sqrt(np.mean(np.var(a / np.where(top > 0, top, 1.0), axis=1, ddof=1)))
                          for a, top in ((a, np.max(np.abs(a), axis=1, keepdims=True)) for a in (X, X.T)))
        return bool(inside > 2 * across or X.shape[1] <= X.shape[0] and across <= 2 * inside)

    def _warn_still(self, series, where):
        """Warns for the quantities that do not vary in the measurements, or by rounding errors only: a difference of two readings, for example."""
        width, size = (np.array([f(x) for x in series]) for f in (np.ptp, lambda x: np.max(np.abs(x))))
        still = np.flatnonzero(width <= _STILL * size)
        if len(still):
            one = len(still) == 1
            if few := self.d <= 8:
                v = f"[{', '.join(('d' if one else f'd{k}') + '**2 / 12' if k in still else '0' for k in range(self.d))}]"
            else:
                v = f"np.isin(range({self.d}), {still.tolist()}) * d**2 / 12"
            alone = self.d == 1 and not width[0]                              # nothing measured to count beside the step
            write = (f"m.input({float(series[0][0])!r}, std=d / np.sqrt(12))" if alone else "m.input(c.mean[0], std=np.sqrt(c.cov[0, 0] + d**2 / 12))" if self.d == 1
                     else f"m.correlated(c.mean, cov=c.cov + np.diag({v}))")
            write = f"[{write}]" if self.d == 1 and not self._number else write            # F reads x[0]
            names = "x" if self._number else ", ".join(f"x[{k}]" for k in still[:4]) + (f" and {len(still) - 4} other{'s' * (len(still) > 5)}" if len(still) > 4 else "")
            its = "its" if one else "their"
            count = (f"{its} scatter may be rounding errors only" if np.any(width[still]) else f"{its} error{' is' if one else 's are'} counted as 0")
            _scope.warn(f"{names} do{'es' * one} not vary {where[not one]}{f', or by less than {_STILL:.0e} of {its} value' if np.any(width[still]) else ''}: {count}. "
                        f"The display of the instrument may be too coarse to show {'it' if one else 'them'}. Its step d{'' if one else f' (d{still[0]} for x[{still[0]}])' if few else f' (or an array of {self.d} steps)'} "
                        "gives an error too: to count it, at the first order and for one "
                        f"measurement, propagate x = {write}, m being a Model{'' if alone else ' and c this Calibration'}. If there is no error, silence this "
                        "warning: `warnings.filterwarnings(\"ignore\", r\"x.*not vary\")`", CalibrationWarning)

    @staticmethod
    def _readings(k, x) -> np.ndarray:
        try:
            x = real_array(x, f"the series of x[{k}]").copy()
        except (TypeError, ValueError) as exc:
            raise exc if isinstance(exc, InputError) else InputError(f"the series of x[{k}] must hold numbers") from exc
        if x.ndim != 1:
            raise InputError(f"the series of x[{k}] must be a sequence of numbers, the readings of one quantity, got the shape {x.shape}")
        if len(x) < 2:
            raise InputError(f"the series of x[{k}] has {len(x)} reading{'s' * (len(x) != 1)}: at least 2 are needed. If its error is known from another "
                             "source, declare each quantity in a Model, this one with Model.input(value, std=...), and propagate")
        if not np.all(np.isfinite(x)):
            raise InputError(f"the readings of x[{k}] must be finite: leave out the others, x[np.isfinite(x)] for an array x")
        return x

    def _matrix(self, shape):
        """The shape, checked, and made symmetric to the last bit."""
        d = self.d
        C = real_array(shape, "shape")
        C = C.reshape(1, 1) if C.ndim == 0 else C
        if C.shape != (d, d):
            raise InputError(f"shape must be a matrix {d} × {d}, got the shape {C.shape}" + (
                "; for independent errors, give np.diag(v), v the variances, not the standard deviations" if C.shape == (d,) else
                f". X has one measurement per row: if its {d} columns are the measurements, give X.T" if C.shape == (self.n, self.n) else ""))
        s = np.sqrt(np.abs(np.diag(C)))
        if np.all(np.isfinite(C)) and np.all(np.diag(C) > 0):
            if _asymmetric(C):
                raise _not_symmetric(C, "shape")
            C = _symmetrise(C)
            if np.linalg.eigvalsh(C / np.outer(s, s))[0] > 8 * d * np.finfo(float).eps:
                return C
        raise InputError("shape must be symmetric and positive definite: a coordinate without noise, or a combination of "
                         "coordinates without noise, has to be removed from the input first" + (
                             f". The covariance computed from {self.n} measurements of {d} quantities is singular: if C comes from them, give "
                             "Calibration(X), without shape" if self.n <= d else ""))

    def _check_shape(self, C, S):
        """Warns if C is proportional to the covariance of the measurements (a diagonal C is left out: measurements in a cross have
        such a covariance), or if they contradict it; for rounded readings, if this is rare. S: the sum of the products of the residuals."""
        s, t = np.sqrt(np.diag(C)), np.sqrt(np.diag(S))
        if np.any(C != np.diag(np.diag(C))) and _proportional(C, S) and _confirmed(self.X, C, lambda S: _proportional(C, S))[0]:
            _scope.warn("shape= is proportional to the covariance of the measurements in X. C must not be computed from these measurements: "
                        "it is then taken as known, and the estimates that use it are too large on average (12.3 instead of 8 for |x|², 6 "
                        "measurements in dimension 4). If it was, give Calibration(X), without shape; a C known from another source can be kept",
                        CalibrationWarning)
        elif self.d > 1:
            if len(still := np.flatnonzero(t == 0)):
                its = "its" if len(still) == 1 else "their"
                little = np.any(np.ptp(self.X[:, still], axis=0))
                _scope.warn(f"{', '.join(f'x[{i}]' for i in still)} do{'es' * (len(still) == 1)} not vary in X"
                            f"{f', or by less than {_STILL:.0e} of {its} value' if little else ': the variance in X is 0'}, though shape= gives an error. "
                            f"{'What varies may be rounding errors only, or the' if little else 'The'} display of the instrument may be too coarse to show it. "
                            "The shape is not checked there. A quantity without error must not be in X", CalibrationWarning)
            p = _improbable(C, S, self.n)
            varies = np.flatnonzero(t > 0)
            Cv, least = C[np.ix_(varies, varies)], np.min(p) * (1 + 1e-6)              # equal cases count, whatever the rounding errors
            if self.d * (self.d - 1) * np.min(p) < _CONTRADICTED and (                 # two bounds for each of d(d − 1)/2 pairs
                    told := _confirmed(self.X[:, varies], Cv, lambda S: np.min(_improbable(Cv, S, self.n), (1, 2)) <= least))[0]:
                i, j = np.unravel_index(np.argmin(p), p.shape)
                i, j = (i, j) if S[i, i] / C[i, i] <= S[j, j] / C[j, j] else (j, i)
                q = S[i, j] / (t[i] * t[j])
                _scope.warn(f"shape= does not match the measurements: in X, the variance of x[{i}] is {S[i, i] / S[j, j]:.3g} times that of "
                            f"x[{j}], and their correlation is {q:.3g}; with this C, {C[i, i] / C[j, j]:.3g} times and {C[i, j] / (s[i] * s[j]):.3g}. "
                            "For independent normal measurements such a gap comes less than "
                            f"{'4 times in 1000 for readings rounded as these' if told[1] else 'once in 10 000'}; it is less rare for errors far from "
                            "normal. The estimates that use C may be wrong by any factor. np.eye(d) says: the same unit and the same error for every quantity, "
                            "and no correlation. Give the covariance of the errors up to a factor (variances, not standard deviations), from "
                            "another source, or Calibration(X) without shape", CalibrationWarning)

    def __repr__(self) -> str:
        if self._series:
            return (f"Calibration({self.d} quantities read separately, {', '.join(map(str, self.n[:-1]))} and {self.n[-1]} readings)")
        return (f"Calibration({self.n} measurements, dimension {self.d}, "
                f"{'covariance unknown' if self._L is None else 'covariance known up to a factor'})")

    def _cost(self, method, gradient_cost=0, **settings):
        return _cost(method, self.n, self.d, self._L is not None, self._rank, gradient_cost, **settings)

    def options(self, budget=None, *, gradient_cost=None) -> Options:
        """The methods available for this calibration, with their number of evaluations of F: a table to choose a method
        from *before* evaluating F, which is not an argument here. The estimates are unbiased for a method chosen
        without looking at the values of F; choosing it from the values at the measurements would create a bias.

        With a ``budget`` (a number of evaluations, those at the n measurements included), the settings are the largest
        that it allows, and the methods that exceed it are not available. ``gradient_cost`` is that of :meth:`variance`;
        without it, the line of ``"gradient"`` is not available. If the values at the measurements are already known (``outputs=`` of
        :meth:`variance`), n evaluations fewer remain to be made, but one fewer for ``"interpolation"``, and as many for ``"simplex"``
        and ``"reflection"``, which do not evaluate F at the measurements and refuse ``outputs``.

        This table does not recommend a method: it cannot know whether F is quadratic or nearly so."""
        budget = None if budget is None else _count(budget, "budget")
        if self._series:
            if gradient_cost is not None:
                raise InputError("gradient_cost= is not used for quantities read separately (Calibration.from_series)")
            return Options(tuple(self._option(method, budget) for method in _SERIES_METHODS))
        cost_g = 0 if gradient_cost is None else _gradient_cost(gradient_cost)
        rows = []
        for method in _METHODS:
            note = _missing(method, self.n, self.d, self._L is not None)
            if note is None and method == "gradient" and gradient_cost is None:
                note = "give gradient_cost= (and gradient= to variance)"
            if note is None and method in _CONTROLS and self._equal:
                note = "the measurements are all equal, there is nothing to control"
            if note is None:
                pilot = {"pilot": _PILOT} if method in _CONTROLS else {}
                settings = _fitting(method, self.n, _room(method, budget), self._cost(method, cost_g, **pilot))
                total = _whole(_total(method, self._cost(method, cost_g, **settings)))
                if budget is None or total <= budget:
                    rows.append(MethodOption(method, total, True, settings, _CONDITIONS[method]))
                    continue
                note = f"needs {total} evaluations, more than the budget"
            rows.append(MethodOption(method, None, False, {}, note))
        return Options(tuple(rows))

    def _guarantee(self, method) -> str:
        g = _GUARANTEE[method].format(model="of any covariance" if self._L is None else _KNOWN)
        return g + ". The given shape is not used: \"blocks\" uses it, and may be more precise for the same cost even if there is no warning" * (
            method == "gradient" and self._L is not None)

    def _slopes(self, gradient, F, vectorized):
        """The gradient as a function of points (k, d), its values with the shape (..., k, d), and its counter."""
        g = _Function(gradient, "gradient", self._number, vectorized)
        c, _, N = _frame(self.X, None, self._rank)

        def reason(p):
            return (f"this is a point where the method takes the gradient, {np.linalg.norm((p - c[0]) @ N):.2g} standard deviations of the "
                    "measurements away from their mean, and not one that the normal distribution of the measurements often gives. \"blocks\" does "
                    "not need such points")

        def slopes(P):
            g.far = np.max(np.linalg.norm((P - c[0]) @ N, axis=-1))
            return g(P)[..., None] if self._number else np.swapaxes(g(P), -1, -2)
        g.reason = reason
        g.shape = F.shape if self._number else (*F.shape, self.d)
        return slopes, g

    def variance(self, F, method="direct", *, quadratic=False, blocks=None, pairs=None, pilot=None, gradient=None,
                 gradient_cost=None, outputs=None, vectorized=False, seed=None, budget=None) -> VarianceEstimate:
        """An estimate of the variance of F over one measurement (not of F at the mean of the n measurements: see
        :class:`Calibration`). For quantities read separately, the methods are those of :meth:`from_series`, and ``budget`` is the largest number of
        evaluations that ``"direct"`` may make (10 000 by default); it is not used otherwise.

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
          average is stable. A :class:`~errorcalculus.CalibrationWarning` can say when it is not, for m ≥ 2; the value is
          unchanged. With few measurements it hardly ever comes, and its absence proves nothing: compare two seeds, or look at
          ``spread``/√m. F must be defined far from the measurements too, wherever their normal distribution puts a point.

        Three methods are for a function *known* to be a polynomial of degree at most 2 in x, from its formula. No number
        of values of F can establish it, so that it has to be declared with ``quadratic=True``; if it is false, the
        estimate may be wrong by any factor. They do not need F at the measurements (n ≥ 3):

        - ``"interpolation"`` ((r + 1)(r + 2)/2 evaluations, r = d for a known shape, min(d, n − 1) otherwise, less if a
          coordinate does not vary): the mean of
          ``"direct"`` over all the draws, computed exactly from the coefficients of the polynomial. No draw.
          F is read at most √2 standard deviations away from the mean, and at a measurement for the check.
        - ``"simplex"`` (``shape`` given; d + 2 evaluations): the values at the mean and at d + 1 points around it, turned at
          random. It equals ``"interpolation"`` when the second derivatives of F are proportional to C⁻¹.
        - ``"reflection"`` (2N evaluations, N = ``pairs`` ≥ 2, 2n by default): N random pairs symmetric about the mean. With few pairs, it
          is often less precise than ``"direct"``, for more evaluations: :func:`plan` tells for a known shape. It is for a large d and an
          unknown covariance.

        A check compares F with a polynomial of degree 2, and a :class:`~errorcalculus.CalibrationWarning` gives the gap if it is above
        1 % of the standard deviation found; the value is unchanged. ``"interpolation"`` compares its polynomial with F at the
        measurement farthest from the mean (one evaluation), or at all the measurements if ``outputs`` is given (no evaluation). ``"simplex"``
        and ``"reflection"`` have too few values to define the polynomial: two evaluations give four points on one line through the
        mean, where three values define it. A warning refutes the declaration, or shows a noise of F; no warning proves nothing.

        Two methods are for a function *nearly* quadratic, at the scale of the errors (n ≥ 3). A polynomial of degree 2 is
        subtracted, whose mean over the draws is known exactly; the rest is averaged over the measurements and m = ``blocks``
        fresh blocks (1 by default). The estimate is unbiased even if the polynomial is a poor approximation, but the risk
        can then be larger than that of ``"direct"``, for a larger cost. ``pilot`` other blocks (4 by default; at least 2, or 3 for ``"control"``),
        counted in the cost, tell: see ``residual_ratio`` in :class:`VarianceEstimate`. A warning advises ``"blocks"`` when
        the control is not worth its cost; read it before using the result.

        - ``"control"`` (``shape`` given; (d + 1)(d + 2)/2 + (``pilot`` + m + 1)·n evaluations): the polynomial equal to F at
          (d + 1)(d + 2)/2 points; the pilot also gives the
          coefficient γ, in [0, 1], that multiplies it.
        - ``"gradient"`` (any covariance; (r + 1)(1 + ``gradient_cost``) + (``pilot`` + m + 1)·n evaluations): the polynomial comes from ``gradient``, the gradient of F, at the mean and at r
          points around it, r = min(d, n − 1): cheaper than ``"control"`` in high dimension. ``gradient`` receives a point as
          F does, and returns an array of the shape of F(x) with a last axis of length d (the derivative itself if X is a
          sequence of numbers); with ``vectorized=True``, the points are on the last axis, after that of the d
          coordinates. ``gradient_cost`` is what a gradient costs in addition to a value of F, in evaluations of F:
          each gradient is counted 1 + ``gradient_cost``. A wrong gradient creates no bias, but makes the estimate less precise in general; one
          that grows as an exponential can create one, since it is taken far from the measurements along an axis with small errors. The
          second derivatives come from differences on one side of the mean, with the same step for all the directions, √(n − 1)
          standard deviations of the measurements (their root mean square over the directions): 2.2 for n = 6, 7 for n = 50. This is
          true for errors of similar sizes only: with K and Pa, for instance, the step is that of the largest error, and it can be hundreds of
          standard deviations along another direction. The gradient must exist there. The method is for errors that are small compared with the scale
          over which the curvature of F changes; for larger errors its risk can be several times that of ``"direct"``. The
          risk (not the mean) also depends on the orientation and on the units of the axes: give coordinates whose errors are of
          similar sizes.

        F must give the same value twice at the same point: a noise of its own (a random code, the tolerance of a solver) would be
        counted in the variance. The numbers of evaluations above are those of the estimate. For the methods that do not need
        ``quadratic=True`` (they ignore it), F is evaluated again at one of its points, or at five in another order from 100 evaluations on. All the
        evaluations that check F are counted in the result. A
        :class:`~errorcalculus.CalibrationWarning` gives the gap if two values differ by more than 1 % of the standard deviation
        of F. An error that is the same at each call is not seen (a solver that always starts from the same
        point); a smaller noise, or a noise that seldom acts, can escape. One point misses a large noise about 1 time in 100 if it
        is normal, but far more often if F takes separate values (counts, rounded numbers): 1 time in 2 for two values that come
        equally often. Another one says when F has the same value at all the points, or when the estimate is 0: this is not a proof that the variance is 0.

        The choices at random do not look at the measurements, so that their order in X (sorted, for instance) creates no
        bias.

        Under the conditions written in the field ``guarantee`` of the result (normal measurements for all but
        ``"direct"``), the mean of the estimate is the target, for the mean over the measurements and over the draws.

        F receives one point, an array of d numbers (a number if X is a sequence of numbers), and returns a number or an
        array of a fixed shape, whose elements are treated one by one. With ``vectorized=True``, F receives several points
        at once, on the last axis (shape (d, k), or (k,)), and returns its values with the points on the last axis.
        ``outputs`` gives the values of F at the measurements when they are already known, one per row of X (first axis), with all
        their digits; they are not computed again, nor counted, except for the check, which sees the last row (or five, see above) and not the
        order of the others. ``"direct"`` accepts ``None`` for F, and then evaluates and checks nothing, not even that the rows of ``outputs`` are the measurements; ``"simplex"`` and ``"reflection"`` refuse
        ``outputs``. ``seed`` (None, an integer, a sequence of integers or a NumPy
        ``SeedSequence``) fixes the draws; in a simulation over many calibrations, give a different one to each. After a warning, start
        again with another seed: the same one gives the same draws, those that caused the warning. But an F that is not defined at a drawn
        point needs ``"direct"``, not other seeds until no such point comes: this would create a bias."""
        if isinstance(F, RandomFunction):
            raise InputError("F is a RandomFunction: its own noise would be counted in the variance. Give a function without noise, for "
                             "example the average of enough runs")
        if not callable(F) and not (F is None and method == "direct" and outputs is not None):
            raise InputError("F must be a callable: F(x) -> number, or array of a fixed shape (None for \"direct\" with outputs= only)")
        if F is not None:
            _check_arguments(F)
        if self._series:
            for name, value in (("pairs", pairs), ("pilot", pilot), ("gradient", gradient), ("gradient_cost", gradient_cost), ("outputs", outputs),
                                ("blocks", None if method in ("rows", "blocks") else blocks), ("budget", None if method == "direct" else budget)):
                if value is not None and method in _SERIES_METHODS:
                    raise InputError(f"{name}= is not used by method {method!r} for quantities read separately (Calibration.from_series)")
            return self._variance_of_series(F, method, quadratic, blocks, budget, vectorized, seed)
        if method not in _METHODS:
            raise InputError(f"method must be one of {', '.join(map(repr, _METHODS))}, got {method!r}" + (
                '. "rows" is for quantities read separately: Calibration.from_series' if method == "rows" else ""))
        if budget is not None:
            raise InputError("budget= is used by variance for quantities read separately only (Calibration.from_series); here, options(budget=...) gives the "
                             "settings that a budget allows")
        missing = _missing(method, self.n, self.d, self._L is not None)
        if missing:
            raise InputError(f"method {method!r}: {missing}")
        for name, value in (("blocks", blocks), ("pairs", pairs), ("pilot", pilot), ("gradient", gradient),
                            ("gradient_cost", gradient_cost), ("outputs", outputs)):
            if value is not None and name not in _SETTINGS.get(method, ()):
                raise InputError(f"{name}= is not used by method {method!r}" + (
                    ", which does not evaluate F at the measurements" if name == "outputs" else ""))
        if method in _QUADRATIC and not (isinstance(quadratic, (bool, np.bool_)) and quadratic):
            raise InputError(f"method {method!r} is for a polynomial of degree at most 2. This cannot be established from "
                             "values of F: if the formula of F shows it, declare it with quadratic=True; otherwise use "
                             '"triplet" or "blocks"')
        m = 1 if blocks is None else _count(blocks, "blocks")
        N = 2 * self.n if pairs is None else _count(pairs, "pairs", 2)
        k = _PILOT if pilot is None else _count(pilot, "pilot", 3 if method == "control" else 2)
        cost_g = 0
        if method == "gradient":
            if not callable(gradient):
                raise InputError('method "gradient" needs gradient=, a callable that returns the gradient of F at a point')
            cost_g = _gradient_cost(gradient_cost)
        if method in _CONTROLS and self._equal:
            raise InputError(f'method {method!r}: the measurements are all equal, there is nothing to control; use "direct"')
        rng = _draws(seed)
        f = _Function(F, "F", self._number, vectorized, self.X)
        X, L, y, gain, spread, gamma, ratio, evaluations = self.X, self._L, None, None, None, None, None, 0
        if outputs is not None:
            y = self._given(outputs)
            f.shape, f.given = y.shape[:-1], True
            f.note(X, y)
        elif method not in _QUADRATIC:
            y = f(X)
        if method == "interpolation":
            value = _interpolation(f, X, L, self._rank)
        elif method == "simplex":
            value = _simplex(f, X, L, rng)
        elif method == "reflection":
            value = _reflection(f, X, L, rng, N)
        elif method == "control":
            value, gamma, ratio = _control(f, X, y, L, rng, m, k)
        elif method == "gradient":
            slopes, g = self._slopes(gradient, f, vectorized)
            value, ratio = _gradient(f, slopes, X, y, rng, self._rank, m, k)
            evaluations = g.count * (1 + cost_g)
        elif method == "direct":
            value = _s2(y)
        elif method in ("pair", "triplet"):
            i = rng.permutation(self.n)                  # the first rows of X[i] move: a uniform choice, whatever the order
            value, gain = (_pair(f, X[i], y[..., i], L, rng) if method == "pair" else _triplet(f, X[i], y[..., i]))
        else:
            W = _blocks(f, X, y, L, rng, m)
            value, gain = _average(W)
            if m > 1:
                spread = np.std(W[..., 1:], axis=-1, ddof=1)
                if np.any(bad := _unstable(W, self.n)):
                    _scope.warn(f"the average over the {m + 1} blocks is not stable{_some(bad)}: their variances are so different that "
                                f"other draws would change it by about {100 * np.max(np.where(bad, _scatter(W), 0)):.0f} % (.spread gives the "
                                "standard deviation of the variances of the fresh blocks). The value is returned as it "
                                "is; for a stable average, start again with many more blocks and another seed", CalibrationWarning)
        if method in _QUADRATIC:
            self._check_degree(f, method, np.sqrt(np.maximum(value, 0)), y)
        elif F is not None:
            f.check(_again(method, self._cost(method, cost_g, blocks=m, pilot=k)), np.sqrt(_s2(y)))
        self._no_variation(f, value)
        if method in _CONTROLS:
            limit = (m + 1) * self.n / self._cost(method, cost_g, blocks=m, pilot=k)
            if np.any(ratio > limit):
                worst = np.nanmax(ratio)
                _scope.warn(f"on the pilot, the polynomial leaves {'more than 10 times' if worst > 10 else f'{100 * worst:.0f} % of'} the variance of the draws; "
                            f"for this cost it should leave less than {100 * limit:.0f} %: \"blocks\" with the same number of "
                            f"evaluations, and another seed, may be more precise. A pilot of {k} blocks is a rough judge; a larger pilot= is a "
                            "better one. " + (f"The gradient was taken up to {g.far:.2g} standard deviations from the mean: if this is far above "
                                              f"√(n − 1) = {np.sqrt(self.n - 1):.2g}, give coordinates whose errors have similar sizes, as x/σ. "
                                              if method == "gradient" else "")
                            + "The value is returned as it is (choose the method on the pilot, not on the values)", CalibrationWarning)
            if np.any(value < 0):
                _scope.warn("the estimate of the variance is negative: the correction of the polynomial is larger than its "
                            "own part. The value is returned as it is: replacing it by 0 would create a bias, and so would "
                            "another method chosen because of this value (a method is chosen before evaluating F, or on "
                            "the pilot, not because of this value)", CalibrationWarning)
        std, stderr = _errors(y if method == "direct" else None, value)
        if stderr and self.n > 2 and np.any(stderr["variance"] < 1e-9 * value):
            _scope.warn("the standard error is 0 although the variance is not: the outputs are all at the same distance of their mean (two "
                        "values, as often one as the other), and the jackknife, which compares these distances, sees no dispersion. The "
                        "variance is not exact for all that", CalibrationWarning)
        return VarianceEstimate(_number(value), _number(std), None if stderr is None else _FrozenMap(
                                    {k: _number(v) for k, v in stderr.items()}), method, _whole(f.count + evaluations), _number(gain), self._guarantee(method),
                                None if y is None else np.moveaxis(y, -1, 0), _number(spread), _number(gamma),
                                _number(ratio), _TARGET.format(self.n, f"{self.d} quantit{'y' if self.d == 1 else 'ies'}"))

    def _series_cost(self, method, blocks=1) -> int:
        """The number of evaluations of F, without those that check it, for quantities read separately."""
        r, n = self._rank, min(self.n)
        return {"direct": math.prod(self.n), "rows": blocks * n, "blocks": (blocks + 1) * n, "interpolation": (r + 1) * (r + 2) // 2}[method]

    def _any_function(self) -> str:
        """The methods for any F, for quantities read separately; with 2 readings in each series, "blocks" has nothing to draw."""
        return '"direct" or "blocks"' if max(self.n) > 2 else '"direct"'

    def _option(self, method, budget) -> MethodOption:
        """The line of a method in :meth:`options`, for quantities read separately; without a budget, that of ``"direct"`` is the default of :meth:`variance`."""
        if method == "blocks" and max(self.n) < 3:
            return MethodOption(method, None, False, {}, 'at least one series of 3 readings is needed: use "direct", which has here the smallest risk')
        settings = {}
        if method in ("rows", "blocks"):
            room = 0 if budget is None else int(_room(method, budget) // min(self.n))
            settings = {"blocks": max(1, room - (method == "blocks"))}
        total = _total(method, self._series_cost(method, **settings))
        if total > (np.inf if budget is None and method != "direct" else budget or _BUDGET):
            return MethodOption(method, None, False, {}, f"needs {total} evaluations, more than the budget" if budget else
                                f"needs {total} evaluations, more than the {_BUDGET} allowed by default" + (f": give budget={total}" if total <= _ADVISED else ': take "rows"'))
        if method == "direct" and total > _BUDGET:
            settings = {"budget": total}
        return MethodOption(method, total, True, settings, _SERIES_CONDITIONS[method])

    def _variance_of_series(self, F, method, quadratic, blocks, budget, vectorized, seed) -> VarianceEstimate:
        """:meth:`variance` for quantities read separately."""
        if method not in _SERIES_METHODS:
            raise InputError(f"for quantities read separately (Calibration.from_series), method must be one of "
                             f"{', '.join(map(repr, _SERIES_METHODS))}, got {method!r}")
        if method == "interpolation" and not (isinstance(quadratic, (bool, np.bool_)) and quadratic):
            raise InputError('method "interpolation" is for a polynomial of degree at most 2. This cannot be established from values of F: if the '
                             'formula of F shows it, declare it with quadratic=True; otherwise use ' + self._any_function())
        m, budget = 1 if blocks is None else _count(blocks, "blocks"), _BUDGET if budget is None else _count(budget, "budget")
        if method == "blocks" and max(self.n) < 3:
            raise InputError('method "blocks": at least one series of 3 readings is needed. With 2 readings in each one, a draw only exchanges them: use "direct", '
                             "which has then the smallest risk among the unbiased estimates for normal readings")
        cost = self._series_cost(method, m)
        if method == "direct" and (total := _total(method, cost)) > budget:
            ways = [f"budget={total} accepts them"] if total <= _ADVISED else []
            if (most := int(_room("rows", budget) // min(self.n))) >= 1:
                ways.append(f'"rows", blocks={most} without budget= makes no more than {budget}, with no assumption on the distributions either')
            ways = "; ".join(ways) or "take \"rows\", without budget="
            raise InputError(f'method "direct" evaluates F at all the combinations of the readings, {" × ".join(map(str, self.n))}: {total} evaluations with the '
                             f"check, more than the budget of {budget}. {ways}")
        rng, f = _draws(seed), _Function(F, "F", False, vectorized)
        outputs = spread = None
        other = ("this method evaluates F at points chosen from the means and the standard deviations of the series. If F is defined at all the combinations of the "
                 "readings, use \"direct\"")
        f.reason = lambda p: ("this point combines one reading of each quantity. The estimate needs F at such combinations, even if they were never "
                              "observed together, and none can be left out"
                              + (": to change the seed until this one does not come would create a bias" if method in ("rows", "blocks") else "")
                              if all(np.any(a == x) for a, x in zip(p, self.X)) else other if method == "interpolation" else _Function.reason(f, p))
        if method == "direct":
            y = f(_grid(self.X))
            value, std = _complete(y, self.n), np.std(y, axis=-1)
            outputs = np.moveaxis(y, -1, 0).reshape(*self.n, *y.shape[:-1])
        elif method == "interpolation":
            varies = np.flatnonzero(self._std)
            c, M = self.mean[None], np.diag(self._std)[:, varies]
            beta, D = _polynomial(f, c, M)
            value = _mean_over_series(beta, D, np.array(self.n)[varies])
            far = np.array([x[np.argmax(np.abs(x - a))] for x, a in zip(self.X, self.mean)])[None]
            z = (far - c)[:, varies] / self._std[varies]
            v = f.last[1]
            self._compare(far, v[..., :1] + _surrogate(beta, D, z), f(far), np.sqrt(value), (1 + np.sum(np.abs(z)))**2 * np.max(np.abs(v), -1, keepdims=True),
                          self._any_function())
        else:
            y = [f(_rows(self.X if k == 0 or method == "rows" else [_redrawn(x, rng) for x in self.X], rng)) for k in range(m + (method == "blocks"))]
            W = np.stack([_s2(v) for v in y], -1)
            value, std = W.mean(-1), np.std(np.concatenate(y, -1), axis=-1)
            if m > 1:
                spread = np.std(W[..., method == "blocks":], axis=-1, ddof=1)
        if method != "interpolation":
            f.check(_again(method, cost), std)
        self._no_variation(f, value)
        return VarianceEstimate(_number(value), _number(np.sqrt(value)), None, method, f.count, None, _SERIES_GUARANTEE[method], outputs, _number(spread),
                                target=_SERIES_TARGET.format(self.d))

    @staticmethod
    def _no_variation(f, value):
        near = f.high - f.low <= 8 * np.finfo(float).eps * np.maximum(np.abs(f.low), np.abs(f.high))        # the rounding errors of F
        if np.any(null := ~near & (value == 0)):
            _scope.warn(f"the estimate is 0 although F varies{_some(null)}: the values that it compares are equal by chance, or the squares of their "
                        "differences are too small to be represented. This is not a proof that the variance is 0", CalibrationWarning)
        if np.any(same := (f.low == f.high) | near & (value == 0)):
            some = f" for {np.count_nonzero(same)} of the {same.size} outputs" if np.ndim(same) else ""
            _scope.warn(f"F has the same value at the points where it was evaluated{some}, or nearly: either it does not depend on x, or it "
                        "changes too rarely to be seen with so few points. An estimate of 0 is not a proof that the variance is "
                        "0", CalibrationWarning)

    @staticmethod
    def _compare(X, expected, y, std, size, advice, given=False):
        """Warns if F, of values y at the points X, is not the polynomial of degree 2 that gives ``expected`` there; ``size``: that of the values, for their rounding errors."""
        if found := _largest_gap(expected, y, std, _ROUNDING * size):
            w, gap = found
            _scope.warn(f"F is not the polynomial of degree 2 that quadratic=True declares: at the point {X[w[-1]]}, the polynomial gives "
                        f"{expected[w]:.8g} and F {y[w]:.8g}, a gap of {gap}. The estimate may then be wrong by any factor: use {advice}. "
                        "If the formula of F is of degree 2, it has a noise of its own (a random code, the tolerance of a solver)"
                        + (", or outputs= does not hold the values of F at the rows of X, in their order and with all their digits" if given else ""), CalibrationWarning)

    def _check_degree(self, f, method, std, y):
        """Compares F with the polynomial of degree 2 that its values define, and warns if the gap is more than 1 % of ``std``: for
        "interpolation", at all the measurements if their values ``y`` are given, at the farthest one otherwise; for "simplex" and
        "reflection", whose values do not define the polynomial, on one line through the mean, where three values do."""
        (P, v), X, c = f.last, self.X, self.mean
        size = 1.0
        if method == "interpolation":
            c, M, N = _frame(X, self._L, self._rank)
            Z = (X - c) @ N
            if y is None:
                i = np.argmax(np.sum(Z**2, 1))
                X, Z = X[i:i + 1], Z[i:i + 1]
                y = f(X)
            expected = v[..., :1] + _surrogate(*_polynomial(lambda points: v, c, M), Z)
            size = (1 + np.sum(np.abs(Z), 1))**2         # how much the polynomial amplifies the rounding errors of F
        else:
            i = 1 if method == "simplex" else np.argmax(np.sum((P[:len(P) // 2] - c)**2, 1))        # the farthest pair
            h = P[i] - c                                 # F at c − h, c, c + h, then c + h/2
            X = c + h[None] / 2
            if method == "simplex":
                low, y = np.split(f(np.stack([c - h, X[0]])), 2, -1)
                centre, high = v[..., :1], v[..., i:i + 1]
            else:
                centre, y = np.split(f(np.stack([c, X[0]])), 2, -1)
                high, low = v[..., i:i + 1], v[..., len(P) // 2 + i:len(P) // 2 + i + 1]
            expected = (6 * centre + 3 * high - low) / 8
        self._compare(X, expected, y, std, size * np.max(np.abs(v), -1, keepdims=True), '"triplet" or "blocks"', f.given)

    def _given(self, outputs):
        y = _values(outputs, "outputs")
        if y.ndim == 0 or len(y) != self.n:
            raise InputError(f"outputs must hold the values of F at the {self.n} measurements, one per row of X, got the "
                             f"shape {y.shape}")
        if not np.all(np.isfinite(y)):
            raise NonFiniteError("outputs must be finite")
        return np.moveaxis(y, 0, -1)


def _largest_gap(first, again, std, rounding):
    """The largest gap |again − first| above 1 % of ``std`` and the rounding errors: its index and its size in words, or None."""
    std = np.broadcast_to(np.asarray(std)[..., None], np.shape(first))
    gap = np.abs(again - first)
    seen = gap > 0.01 * std + rounding
    if not np.any(seen):
        return None
    w = np.unravel_index(np.argmax(np.where(seen, gap / np.where(std > 0, std, 1.0), 0.0)), gap.shape)
    return w, (f"{100 * gap[w] / std[w]:.3g} % of the standard deviation found" if std[w] > 0 else f"{gap[w]:.3g} for a standard deviation of 0")


def _whole(v):
    """A number of evaluations: an int, unless a gradient has a cost that is not one."""
    return int(v) if v == int(v) else float(v)


def _some(bad) -> str:
    """The outputs that a warning is about."""
    return f" for {np.count_nonzero(bad)} of the {bad.size} outputs (the first: [{', '.join(map(str, np.argwhere(bad)[0]))}])" if np.ndim(bad) else ""


def _number(v):
    return float(v) if v is not None and np.ndim(v) == 0 else v


class _Function:
    """A function of the user at points (k, d), its values with the points on the last axis; the points are copies, and
    they are counted."""

    def __init__(self, func, name, number, vectorized, measured=()):
        self.func, self.name, self.number, self.vectorized, self.measured = func, name, number, vectorized, measured
        self.count, self.shape, self.points, self.values, self.last, self.given = 0, None, [], [], None, False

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
            raise NonFiniteError(f"{self.name} is not finite ({value[~np.isfinite(value)][0]}) at the point {P[k]}: {self.reason(P[k])}")
        self.note(P, y)
        self.last = P, y
        return y

    def reason(self, p) -> str:
        if any(np.array_equal(p, x) for x in self.measured):
            return "this is one of the measurements, and none can be left out"
        return ("this point was not measured. All the methods but \"direct\" evaluate F at other points, wherever the normal distribution of the "
                "measurements puts them. If F is not defined there, use \"direct\"; to change the seed until no such point comes would create a bias")

    def note(self, P, y):
        """Keeps the smallest and the largest value of each output, and a few points with their values: the last measurements, then,
        if there are fewer than five, other points."""
        low, high = y.min(-1), y.max(-1)
        if not self.points:
            self.low, self.high = low, high
        k = min(_TWICE - len(self.points), len(P))
        self.points += [P[-1 - i].copy() for i in range(k)]
        self.values += [y[..., -1 - i].copy() for i in range(k)]
        self.low, self.high = np.minimum(self.low, low), np.maximum(self.high, high)

    def check(self, k, std):
        """Evaluates F again at the first k of these points, which begin with the last measurement, and warns if a value has changed by
        more than 1 % of ``std``."""
        P, first = np.array(self.points[:k]), np.stack(self.values[:k], -1)
        again = self(P)
        if found := _largest_gap(first, again, std, _ROUNDING * np.abs(first)):
            w, gap = found
            _scope.warn(f"F gave two different values at the same point {P[w[-1]]}: {first[w]:.8g}, then {again[w]:.8g}, a gap of {gap}. "
                        + ("Either outputs= does not hold the values of F at the rows of X, in their order and with all their digits, or F has a noise "
                           "of its own, which" if self.given else "Its own noise") + " is counted in the variance: it comes from a random code (average "
                        "more runs), or from the tolerance of a solver (reduce it)", CalibrationWarning)

    def _check(self, shape):
        if self.shape is None:
            self.shape = shape
        if self.given and shape == () and self.shape == (1,):
            raise InputError("outputs= has the shape (n, 1), and F returns a number: give one number per row, outputs[:, 0]")
        if shape != self.shape:
            raise InputError(f"{self.name} must return arrays of the same shape at every point: {self.shape} expected, "
                             f"{shape} received")


# ======================================================================================================================
# Before the measurements
# ======================================================================================================================
@dataclass(frozen=True)
class PlanRow:
    """One line of :class:`Plan`: ``covariance`` is "known" (up to a factor) or "free"; ``risk`` is the mean square error of
    the estimate, over the square of the true variance."""

    covariance: str
    method: str
    evaluations: int
    settings: dict
    risk: float


@dataclass(frozen=True)
class Plan:
    """The exact risks of the methods for n measurements in dimension d (:func:`plan`), in ``rows``."""

    n: int
    d: int
    ratio: float
    rows: tuple[PlanRow, ...]

    def __str__(self) -> str:
        lines = [f"error on the variance of F over one measurement: {self.n} normal measurements in dimension {self.d},",
                 f"F quadratic with an isotropic curvature, first-order part over curvature part = {self.ratio:g}",
                 f"{'covariance':12s}{'method':15s}{'evaluations':>12s}{'rms error':>11s}  settings"]
        for r in self.rows:
            lines.append(f"{r.covariance:12s}{r.method:15s}{r.evaluations:12d}{100 * np.sqrt(r.risk):9.0f} %  "
                         + ", ".join(f"{k}={v}" for k, v in r.settings.items()))
        if not self.rows:
            lines.append("no method within this budget: without budget=, the table is complete")
        return "\n".join(line.rstrip() for line in lines)


def plan(n, d, *, ratio, budget=None) -> Plan:
    """The exact risks of the methods of :meth:`Calibration.variance`, *before* any measurement, for a reference function:
    n normal measurements in dimension d, and F quadratic with an isotropic curvature (second derivatives proportional to
    the inverse of the covariance), like ``|x|²`` for independent coordinates of the same variance.

    For such an F, the variance is G + V: G is that of the linear part of F at the true mean (the first-order variance),
    V that of its curvature. ``ratio`` is G/V: 0 at a stationary point, large when F is nearly affine. For ``F = |x|²`` and
    the covariance σ²I, ``G = 4σ²|q|²`` and ``V = 2dσ⁴``, q the mean. For your own F, declare a guess of its input and of its error
    in a :class:`~errorcalculus.Model` (without bias): G is the first-order variance ``f.std**2``, and G + V that of
    :func:`errorcalculus.compare.taylor2_variance`, for any F of degree 2 at most; V = 0 then means that F is
    affine. For another F this V can be 0 while the curvature matters (x³ about 0). The table itself supposes a curvature of
    comparable size and of the same sign in all the directions.

    The risk is E(estimate − variance)²/variance²; its square root, printed in %, says how far the estimate typically is
    from the true variance: with few measurements it is large for every method, and no number of evaluations of F brings
    it below that of ``"interpolation"``. With a ``budget``, the settings are the largest that it allows, and the methods
    that exceed it are left out. ``"reflection"`` is given for a known shape only (no closed form is used here for a free
    covariance), and ``"control"`` and ``"gradient"`` are not, since they are for functions that are not quadratic. For
    another function the risks differ: the table compares the methods, it does not predict an error."""
    n, d = _count(n, "n", 2), _count(d, "d")
    budget = None if budget is None else _count(budget, "budget")
    try:
        r = float(refuse_complex(ratio, "ratio"))
    except (TypeError, ValueError) as exc:
        raise exc if isinstance(exc, InputError) else InputError("ratio must be a number") from exc
    if not 0 <= r < np.inf:
        raise InputError("ratio must be finite and not negative")
    rows = []
    for known in (True, False):
        for method in _METHODS:
            if _missing(method, n, d, known) or method in _CONTROLS or (method == "reflection" and not known):
                continue
            settings = _fitting(method, n, _room(method, budget), n)
            total = _total(method, _cost(method, n, d, known, min(d, n - 1), **settings))
            if budget is None or total <= budget:
                rows.append(PlanRow("known" if known else "free", method, total, settings,
                                    _risk(method, n, d, r, known, **settings) / (r + 1)**2))
    return Plan(n, d, r, tuple(rows))


def _risk(method, n, d, r, known, blocks=0, pairs=0):
    """The risk in units of V², for G = r, V = 1, χ = uᵀM²u = 2r/d and τ = tr M⁴ = 4/d (u the scaled gradient and M the
    scaled second derivatives, G = |u|², V = tr M²/2)."""
    chi, tau = 2 * r / d, 4 / d
    direct = 2 * (r + 1)**2 / (n - 1) + (12 * chi + 3 * tau) / n
    if method == "direct":
        return direct
    if method == "pair":
        return direct - (d - 1) / (d * (n - 1)**2) * ((r + 1)**2 + (2 + 4 * r) / d)
    if method == "triplet":
        return direct - 4 / (n - 1)**2 * (2 / 3 * (r + chi) + 2 / 9 * (2 + tau))
    if known:
        nu, w = d * (n - 1), _weight(n, d)
        m2 = 1 + 2 / nu                                  # moments of the estimated factor: m_j = E(s²)ʲ/σ²ʲ
        m3 = m2 * (1 + 4 / nu)
        m4 = m3 * (1 + 6 / nu)
        g2 = (r + 2 / n)**2 + 4 * chi / n + 2 * tau / n**2                          # E of the squared G at the mean
        least = m2 * g2 + 2 * w * m3 * (r + 2 / n) + w**2 * m4 - (r + 1)**2
    else:
        c = n**2 * (n - 1) * (n + 1)
        least = (2 * r**2 / (n - 1) + 8 * r / (n * (n - 1)) + 4 * (2 * n - 1) * chi / (n * (n - 1))
                 + 4 * (n**2 - n + 4) / c + (2 * n**3 + n**2 - 5 * n + 8) * tau / c)
    if method == "blocks":
        return least + (direct - least) / (blocks + 1)
    if method == "reflection":
        return (least + (2 * m2 * g2 + 4 * w * m3 * (chi + tau / n) + 3 * w**2 * m4 * tau) / pairs
                + 2 * w**2 * m4 / (pairs - 1))
    return least                                         # interpolation, and simplex since the curvature is isotropic
