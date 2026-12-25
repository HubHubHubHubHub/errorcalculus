"""The magnitude of a noisy complex signal, as in the images of magnetic resonance (provisional API).

A complex signal of magnitude ν is measured with a noise whose real and imaginary parts are independent, normal, of mean 0
and standard deviation σ each. Its magnitude R has the distribution of Rice. With t = ν/σ, the signal-to-noise ratio,

    mean of R = σ f(t),   f(t) = √(π/2) [(1 + t²/2) I₀(t²/4) + (t²/2) I₁(t²/4)] exp(−t²/4),
    mean of R² = ν² + 2σ²,   variance of R = σ² (2 + t² − f(t)²),

where I₀ and I₁ are modified Bessel functions (Xie et al. 2026, eq. (4) to (7); see the references of the documentation).
Without signal the mean is σ√(π/2) = 1.25 σ, not 0, and the variance (2 − π/2) σ² = 0.43 σ². For a large t they tend to
ν + σ²/(2ν), which the bias A of the calculus gives, and to σ², which Γ gives: the page *Examples: the magnitude of an MRI signal* of
the documentation shows from which t on this is enough.

Everywhere σ is the standard deviation of ONE part. That of the complex noise, the root of its mean square, is √2 σ.

NumPy is enough: f and its derivatives are computed to better than 1e-13 (relative) for every t.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np

from .._array import QuantityArray, _as_qa, _contains_quantity, _engine, _model_of, array
from .._core import Quantity
from .._functions import wrap
from .._real import _has_text, real_array
from ..errors import DomainError, InputError, NonDifferentiableError, UnsupportedOperationError

__all__ = ["rice_mean", "rice_second_moment", "rice_variance", "signal_from_mean", "fitted_variance", "FittedVariance"]

_ROOT = math.sqrt(math.pi / 2)                   # f(0)
_FAR = 10.0                                      # above it, f is the sum of its asymptotic series
_SERIES = [1.0]                                  # f(t) ~ t Σ c_k t^(−2k)
for _k in range(24):
    _SERIES.append(_SERIES[-1] * 2 * (_k - 0.5) ** 2 / (_k + 1))


def _mean(t) -> tuple:
    """f(t), f′(t), f″(t) and the variance 2 + t² − f(t)², for an array t ≥ 0.

    With y = t²/4 and Jₖ = Iₖ(y) exp(−y): f′ = √(π/2) (t/2) (J₀ + J₁) and f″ = √(π/2) (J₀ − J₁)/2. Jₖ is the mean of
    exp(−y (1 − cos θ)) cos kθ over a half-turn: 32 steps of the trapezoidal rule, exact to rounding for y ≤ 25."""
    far = t > _FAR
    near = np.where(far, 0.0, t)
    y = near * near / 4
    J0 = J1 = 0.0
    for j in range(33):
        c = math.cos(math.pi * j / 32)
        e = np.exp(-y * (1 - c)) / (64 if j in (0, 32) else 32)
        J0, J1 = J0 + e, J1 + c * e
    f = _ROOT * ((1 + 2 * y) * J0 + 2 * y * J1)
    t = np.where(far, t, 1.0)
    u = t ** -2.0
    a = b = c = 0.0                              # f = t (1 + u a), f′ = 1 + u b, f″ = u c/t
    for k in range(len(_SERIES) - 1, 0, -1):
        a, b, c = (s + u * r for s, r in zip(_SERIES[k] * np.array([1, 1 - 2 * k, 2 * k * (2 * k - 1)]), (a, b, c)))
    return (np.where(far, t * (1 + u * a), f), np.where(far, 1 + u * b, _ROOT * near / 2 * (J0 + J1)),
            np.where(far, u * c / t, _ROOT / 2 * (J0 - J1)), np.where(far, 2 - 2 * a - u * a * a, 2 + 4 * y - f * f))


def _signal(r) -> tuple:
    """The solution t of f(t) = r ≥ f(0) and its first two derivatives. As f is an increasing concave function of t², Newton's
    method on t², started below the solution (f² ≤ t² + π/2), goes up to it."""
    square = np.maximum(r * r - _ROOT * _ROOT, 0.0)
    for _ in range(8):
        t = np.sqrt(square)
        f, f1, f2, _ = _mean(t)
        slope = np.where(t > 0, f1 / np.where(t > 0, 2 * t, 1.0), _ROOT / 4)
        square = np.maximum(square + (r - f) / slope, 0.0)
    t = np.sqrt(square)
    with np.errstate(divide="ignore", invalid="ignore"):
        return t, 1 / f1, -f2 / f1 ** 3


def _numbers(x, sigma, what="signal") -> tuple:
    """The two arguments as arrays of real numbers, checked."""
    if _contains_quantity(x) or _contains_quantity(sigma):
        raise UnsupportedOperationError("numbers are expected here, not quantities: take .value of a quantity, or .values of an array")
    for v, name in ((x, what), (sigma, "sigma")):
        if _has_text(v):
            raise InputError(f"{name} must be a number or an array of numbers, not a text")
    x, sigma = real_array(x, what), real_array(sigma, "sigma")
    for v, name, valid, rule, sign in ((x, what, x >= 0, "non-negative", ">="), (sigma, "sigma", sigma > 0, "positive", ">")):
        finite = np.isfinite(v)
        wrong = np.count_nonzero(~(finite & valid))
        if wrong:
            ok = f"{name} {sign} 0" if np.all(finite) else f"np.isfinite({name}) & ({name} {sign} 0)"
            raise InputError(f"{name} must be finite and {rule}" + (f", got {float(v)!r}" if v.ndim == 0 else
                             f": {wrong} of {v.size} values are not. Leave them out with a mask, ok = {ok}"))
    try:
        np.broadcast_shapes(x.shape, sigma.shape)
    except ValueError:
        raise InputError(f"{what} and sigma have shapes that do not broadcast: {x.shape} and {sigma.shape}") from None
    return x, sigma


def _arguments(x, sigma, what="signal") -> tuple:
    """The two arguments, a sequence of quantities being made an array of quantities and numbers being converted to float64 (the
    square of a short integer overflows); their values, checked; is one a quantity?"""
    def ready(v):
        o = v.tolist() if isinstance(v, np.ndarray) and v.dtype == object else v
        return array(o) if isinstance(o, (list, tuple)) and _contains_quantity(o) else v
    pair = [ready(v) for v in (x, sigma)]
    values = _numbers(*(v.value if isinstance(v, Quantity) else v.values if isinstance(v, QuantityArray) else v for v in pair), what)
    pair = [v if isinstance(v, (Quantity, QuantityArray)) else _plain(w) for v, w in zip(pair, values)]
    return *pair, values, any(isinstance(v, (Quantity, QuantityArray)) for v in pair)


def _plain(x):
    return float(x) if np.ndim(x) == 0 else x


def _propagated(function, F, x, sigma, values):
    """function(x, σ) = σ F(x/σ) by its exact first and second derivatives, where an argument is a quantity or an array of them."""
    def derivatives(x, s):
        r = x / s
        value, first, second = F(r)[:3]
        c = second / s
        return s * value, first, value - r * first, c, -r * c, r * r * c
    if np.ndim(values[0]) or np.ndim(values[1]):
        m = _model_of((x, sigma))
        return _engine(_as_qa(x, m), _as_qa(sigma, m), *derivatives(*values))
    _, a, b, c, d, e = derivatives(*values)
    return wrap(function, gradient=lambda *_: [a, b], hessian=lambda *_: [[c, d], [d, e]])(x, sigma)


def rice_mean(signal, sigma):
    """The mean of the magnitude of a signal of magnitude ``signal``, σ being the standard deviation of the noise of each part.

    Numbers, quantities, or arrays of them that broadcast. The errors of the signal and of σ are propagated, with their
    correlations: an image with one uncertain σ gives an array of quantities whose errors have a common part.

    N quantities with independent errors take at least 8 N² bytes, 34 GB for 256 × 256 pixels: take the mean of a region, or
    declare and treat the image row by row."""
    signal, sigma, (x, s), quantities = _arguments(signal, sigma)
    if quantities:
        return _propagated(rice_mean, _mean, signal, sigma, (x, s))
    return _plain(s * _mean(x / s)[0])


def rice_second_moment(signal, sigma):
    """The mean of the square of the magnitude, signal² + 2σ², for the arguments of :func:`rice_mean`.

    Hence, for n independent magnitudes, (mean of the squares) − 2σ² is an unbiased estimate of signal² (σ known). Its
    square root is not one of the signal."""
    signal, sigma, (x, s), quantities = _arguments(signal, sigma)
    return signal * signal + 2 * sigma * sigma if quantities else _plain(x * x + 2 * s * s)


def rice_variance(signal, sigma):
    """The variance of the magnitude (numbers or arrays): from (2 − π/2) σ² without signal to σ² for a large one."""
    x, s = _numbers(signal, sigma)
    return _plain(s * s * _mean(x / s)[3])


def signal_from_mean(mean, sigma, *, below="raise"):
    """The signal whose magnitude has this mean: the inverse of :func:`rice_mean`, for the same arguments.

    Exact if ``mean`` is the exact mean. For the average of n measured magnitudes the result has a bias of order 1/n, which
    a second-order model gives, and which grows when the signal vanishes. Near σ√(π/2), the mean of the noise alone, the derivative has no
    limit, and the two orders are not enough: for σ = 1, a mean of 1.2534 ± 0.01 gives 0.02 ± 0.96 with a bias of −28. Use the
    result only for a mean above σ√(π/2) by several of its standard deviations. The equation is that of the correction of Koay and
    Basser, as written by St-Jean et al. (2020, eq. (B.1) and (B.5), N = 1); it is solved here by Newton's method.

    No signal gives a mean below σ√(π/2), that of the noise alone. An average with little or no signal falls there by chance.
    By default it is a :class:`~errorcalculus.DomainError`, which says how many values are concerned. With ``below="nan"``
    the result is NaN for these values, the others are unchanged, and their mean is biased, upwards if many are missing. An
    argument that is not valid (not finite, a negative mean, σ ≤ 0) is an error whatever ``below``.

    A quantity cannot be NaN: if the mean or σ is one, a value below σ√(π/2) is an error, even with ``below="nan"``. At
    σ√(π/2), where the derivative is infinite, it is a :class:`~errorcalculus.NonDifferentiableError`."""
    if not isinstance(below, str) or below not in ("raise", "nan"):
        raise InputError(f'below must be "raise" or "nan", got {below!r}')
    mean, sigma, (x, s), quantities = _arguments(mean, sigma, "mean")
    low = x / s < _ROOT * (1 - 1e-15)
    if np.any(low) and (quantities or below == "raise"):
        raise DomainError(f"{np.count_nonzero(low)} of {np.size(low)} value(s) of the mean below that of the noise without signal, "
                          "σ√(π/2) = 1.2533 σ: no signal gives them. The signal is too small to be seen, or σ is too large"
                          + (" (a quantity cannot be NaN: leave these values out, with a mask for an array)" if quantities
                             else '. With below="nan", the result is NaN for them'))
    if quantities:
        def inverse(r):
            t, first, second = _signal(r)
            if not np.all(np.isfinite(second)):
                raise NonDifferentiableError("the signal is not a differentiable function of the mean where it vanishes")
            return t, first, second
        return _propagated(signal_from_mean, inverse, mean, sigma, (x, s))
    return _plain(np.where(low, np.nan, s * _signal(x / s)[0]))


@dataclass(frozen=True)
class FittedVariance:
    """Two variances of a magnitude, averaged over the calibrations (made by :func:`fitted_variance`): ``fitted``, under the
    distribution centred at the mean of the scans, and ``actual``, under the true one."""

    fitted: float
    actual: float

    @property
    def ratio(self) -> float:
        """The quotient of ``fitted`` by ``actual``; above 1, the fitted distribution gives too large a variance on average."""
        return self.fitted / self.actual


def fitted_variance(signal, sigma, n, *, coils=1) -> FittedVariance:
    """What a noise model centred at the mean of n scans gives, on average, for the variance of a magnitude.

    A complex signal is measured n times by ``coils`` channels. The mean of the n scans, a complex vector, is taken as the
    signal: divided by its norm it gives the weights that combine the channels, and the centre of the normal distribution that is
    propagated, by a simulation for instance, to the magnitude of the combined image. The variance obtained is ``fitted``.
    That of a new scan with the same weights is ``actual``. They differ since this mean contains the noise of the n scans: the
    signal seems larger than it is, and the weights are not the best ones. More draws of the simulation change nothing to it.

    Parameters
    ----------
    signal : float
        The magnitude of the signal combined with the best weights: the norm of the vector of the channels, √coils times the
        signal of one channel if all are equal.
    sigma : float
        The standard deviation of the noise of each part of each channel, equal and independent (channels made so by a
        linear transformation, if they are not). It is taken as known.
    n : int
        The number of scans averaged.
    coils : int
        The number of channels. With one, the weight is a phase: ``actual`` is :func:`rice_variance`.

    Notes
    -----
    Under these hypotheses the two averages are integrals over that mean, computed by Gauss rules of 32 nodes, to
    2e-4 (relative) or better: the largest errors are those of two channels and very few scans. With h the variance for σ = 1 and
    t = signal/σ, fitted − actual = σ² [h″(t) + (4 coils − 3) h′(t)/t]/(2n) + O(1/n²), for a fixed t > 0.

    Not counted: the error of σ. If σ is estimated from the same n scans, both the mean and the scatter of the variance found
    change. For one channel, a signal of σ and 5 scans, the ratio is 1.03 instead of 1.05, if the estimate of σ² has the divisor
    n − 1, and the variance found has a scatter of 44 % from one series of scans to the other.

    With one channel, the sample variance of the n magnitudes themselves is unbiased and needs no model.
    """
    if any(np.ndim(v) for v in (signal, sigma) if not isinstance(v, Quantity)):
        raise InputError("signal and sigma must be one number each")
    x, s = _numbers(signal, sigma)
    for v in (n, coils):
        if not isinstance(v, numbers.Integral) or isinstance(v, bool) or v < 1:
            raise InputError(f"n and coils must be positive integers, got {v!r}")
    t, step = x / s, 1 / math.sqrt(n)
    g, w = np.polynomial.hermite_e.hermegauss(32)
    w = w / np.sum(w)
    along = np.add.outer((t + step * g) ** 2, (step * g) ** 2)[..., None]      # the part of |c|² along the signal
    across, v = np.zeros(1), np.ones(1)
    if coils > 1:                                # n/2 times the rest of |c|² is a gamma variable of exponent coils − 1
        k = np.arange(32)
        off = np.sqrt(k[1:] * (k[1:] + coils - 2.0))
        across, vectors = np.linalg.eigh(np.diag(2.0 * k + coils - 1) + np.diag(off, 1) + np.diag(off, -1))
        across, v = 2 * across / n, vectors[0] ** 2
    square = along + across

    def average(ratio) -> float:
        return float(s * s * (w @ (_mean(ratio)[3] @ v) @ w))
    actual = average(t * np.sqrt(along / square)) if coils > 1 else rice_variance(x, s)
    return FittedVariance(average(np.sqrt(square)), actual)
