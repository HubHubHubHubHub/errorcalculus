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
from ._array import QuantityArray, _contains_quantity
from ._core import Quantity, _asymmetric, _factorize, _float_array, _not_symmetric, _symmetrise
from ._distributions import Distribution
from ._real import _check_arguments, _has_text
from ._real import refuse_complex as _no_complex
from .errors import CovarianceError, GermError, InputError, NonFiniteError, PacketWarning
from .limits import (Law, RandomFunction, _check_declared, _check_one_scale, _check_scales, _freeze_fields, _FrozenMap,
                     _params, _point, _reduce_frozen, _seed_sequence)

__all__ = ["packet", "scan", "from_pairs", "Packet", "Scan"]

_PARTS = ("odd", "even", "variance", "std", "bias", "affine_defect")
_RATES = ("odd", "even", "variance", "bias")
_UNKNOWN = 0.3               # a standard error above this fraction of the variance is warned
_DECLARED_DRAWS = 10_000     # draws (no evaluation of F) that check the declared properties of a distribution given by a sampler
_SHOWN = 10                  # outputs printed
_REPEATS = 10                # points at the same x that show whether a vectorised simulator shares its draws, or uses its generator
_TWICE, _FROM = 5, 100       # points where a function is evaluated twice, from this number of pairs on; below, x only
_SEEN = 0.01                 # two values that should be equal are different beyond this fraction of the standard deviation of F(x + W) − F(x)
_CONSTANT = "A constant output must be extended to all the points, for example np.full(x.shape[-1], 20.0)"
_DRAWS = {"triangular": "6**0.5 * (rng.random(shape) + rng.random(shape) - 1)",       # the distributions of Model.input, as a Law
          "u_shaped": "2**0.5 * np.sin(2 * np.pi * rng.random(shape))", "student": "{}**0.5 * rng.standard_t({}, shape)"}
_DOMAIN = "give a bounded distribution, or, for a positive quantity, write F as a function of log x"


# ======================================================================================================================
# Results
# ======================================================================================================================
@dataclass(frozen=True, eq=False, repr=False)
class Packet:
    """The result of :func:`packet`; ``print`` shows it as a table. For an F that returns an array, each field below has
    the shape of the output, every output being treated on its own.

    ``odd`` estimates E[O²], ``even`` Var(E), ``variance`` (their sum) Var F(x + W), and ``bias`` the mean of F(x + W) − F(x),
    for the error W at this ``scale``. ``std`` is √variance, a standard deviation, and NaN if the estimate of the variance is negative, which only a
    random simulator can give. ``value`` is F(x). ``first_order`` is ∇Fᵀ C ∇F, C the covariance of W at this scale,
    if ``gradient`` was given.

    ``affine_defect`` estimates the variance that the best affine function of z leaves in F(x + W), W = √scale·L z:
    Var F(x + W) − cᵀc with c = E[O z], since the components of z have mean 0, variance 1 and no correlation (orthogonal
    projection). cᵀc is estimated by the mean of (Oᵢ zᵢ)·(Oⱼ zⱼ) over the pairs i ≠ j, which are independent: this estimate too is
    unbiased. For an affine F it varies around 0, is often negative, and is more than 2 standard errors above 0 in about 12 % of the
    packets of 100 pairs with a normal error, and 5 % for 1000.

    ``stderr`` holds the standard errors, under the same names: those of a mean for ``odd`` and ``bias``, and the
    delete-one jackknife over the pairs for the others. That of ``std`` is that of the variance, divided by 2·std (first order).

    The standard error of the variance needs a finite fourth moment of F(x + W); that of the bias, a finite variance. With few pairs, a standard
    error is itself badly known, and ± 2 standard errors often contain the exact value less often than 95 %: for instance, for
    the variance of x₁·exp(x₂) at (1, 0), with standard deviations 0.1 and 0.3: 81 % of the packets of 10 pairs, 88 % for 30, 92 % for 100, 95 % for 1000. This is worst for
    ``even`` when F is nearly linear: it is then most often too small, and its standard error too. For exp(x) at 0, with a standard deviation 0.2:
    59 % of the packets of 10 pairs, 83 % for 100, 93 % for 1000.

    ``evaluations`` counts the calls of F, a point of a vectorised call counting for one (0 for :func:`from_pairs`). ``plus`` and
    ``minus`` are the values F(x + W) and F(x − W), the pairs on the last axis and in the same order, and ``draws`` the values of z, of shape
    (k, pairs). ``estimand`` is that of a random simulator, None for a function; under ``"mean"``, ``plus`` and ``minus``
    have a first axis more, for the two runs of the simulator, and ``value`` is the mean of the runs at x.
    """

    odd: Any
    even: Any
    variance: Any
    std: Any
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
    draws: np.ndarray | None

    def __post_init__(self):
        _freeze_fields(self)

    def __reduce__(self):
        return _reduce_frozen(self)

    def __repr__(self) -> str:
        shape = np.shape(self.variance)
        what = f"outputs of shape {shape}" if shape else f"variance={self.variance:.6g}, bias={_text(self.bias)}"
        return f"Packet({what}, pairs={self.pairs}, scale={self.scale:.6g})"

    def __str__(self) -> str:
        rows = [("F(x)", self.value, None), ("first order", self.first_order, None)]
        rows += [(name.replace("_", " "), getattr(self, name), self.stderr.get(name)) for name in _PARTS]
        rows = [r for r in rows if r[1] is not None]

        def block(i):
            return [f"{name:<13} {np.asarray(v)[i]:>13.6g} {'' if se is None else format(np.asarray(se)[i], '.2g'):>14}".rstrip()
                    for name, v, se in rows]

        return "\n".join([*_target(self), f"packet of {self.pairs} pairs, scale {self.scale:.6g}, {self.evaluations} evaluations of F",
                          f"{'':<13} {'estimate':>13} {'standard error':>14}", *_by_output(np.shape(self.variance), block)])


@dataclass(frozen=True, eq=False, repr=False)
class Scan:
    """The result of :func:`scan`; ``print`` shows it as a table. ``packets`` holds one :class:`Packet` per scale.

    ``odd_rate``, ``even_rate``, ``variance_rate`` and ``bias_rate`` are the estimates divided by the scale, the scales on
    the first axis, and ``stderr`` (names ``"odd"``, ``"even"``, ``"variance"``, ``"bias"``) their standard errors, divided
    by the scale too. ``first_order`` is Γ = ∇Fᵀ C ∇F at the scale 1, if ``gradient`` was given: what ``odd_rate`` and
    ``variance_rate`` tend to when F is smooth, up to their standard errors. ``evaluations`` counts all the calls of F: what is computed at x serves at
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
        return {name: self._rate(name, True) for name in _RATES}

    def __repr__(self) -> str:
        return f"Scan(scales={self.scales.tolist()}, pairs={self.packets[0].pairs})"

    def __str__(self) -> str:
        se = self.stderr
        columns = [(getattr(self, name + "_rate"), se[name]) for name in _RATES]

        def block(i):
            lines = [f"{r.scale:>10.4g} " + " ".join(f"{format(v[(m, *i)], '.5g') + ' ± ' + format(e[(m, *i)], '.2g'):>20}"
                                                     for v, e in columns) for m, r in enumerate(self.packets)]
            return lines + ([] if self.first_order is None else [f"first order: {np.asarray(self.first_order)[i]:.6g}"])

        return "\n".join([*_target(self.packets[0]), f"{self.packets[0].pairs} pairs, the same at every scale, {self.evaluations} evaluations of F",
                          f"{'scale':>10} " + " ".join(f"{name + '/s':>20}" for name in _RATES),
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


def _packet(plus, minus, at_x, z, *, scale, value, first_order, evaluations, estimand=None, twice="") -> Packet:
    """``at_x``: what the bias is counted from, broadcast against ``plus`` (None: no bias). ``twice``: the text on two values that should be equal, or different."""
    with np.errstate(over="ignore", invalid="ignore"):
        ref = 0.0 if at_x is None else at_x
        O, E = (_runs(a, estimand) for a in (0.5 * (plus - minus), 0.5 * ((plus - ref) + (minus - ref))))
        est, se = _estimates(O, E, z)
    if at_x is None:
        del est["bias"], se["bias"]
    if not all(np.all(np.isfinite(a)) for a in (*est.values(), *se.values())):
        raise NonFiniteError("the squares of the values of F overflow: rescale F")
    with np.errstate(invalid="ignore", divide="ignore"):                # no root of a negative estimate: NaN
        est["std"] = np.sqrt(est["variance"])
        se["std"] = np.where(se["variance"] == 0, 0.0, se["variance"] / (2 * est["std"]))
    zero = (est["variance"] == 0) & (se["variance"] == 0)
    if estimand is None:                                                # also when a mean of equal values is rounded
        zero = zero | (np.ptp(np.concatenate([plus, minus], axis=-1), axis=-1) == 0)
    _warn(est, se, scale, np.asarray(zero), 2 * plus.shape[-1], estimand, twice)

    def out(a):
        return float(a) if np.ndim(a) == 0 else a

    return Packet(**{name: out(est[name]) if name in est else None for name in _PARTS},
                  stderr=_FrozenMap({name: out(se[name]) for name in _PARTS if name in se}),
                  value=None if value is None else out(value), first_order=None if first_order is None else out(first_order),
                  scale=scale, pairs=plus.shape[-1], evaluations=evaluations, estimand=estimand, plus=plus, minus=minus,
                  draws=z)


def _some(bad) -> str:
    """The outputs a warning is about (internal)."""
    if not bad.ndim:
        return ""
    return f" for {np.count_nonzero(bad)} of the {bad.size} outputs (the first: output [{', '.join(map(str, np.argwhere(bad)[0]))}])"


def _warn(est, se, scale, zero, n, estimand, twice) -> None:
    negative = [name for name in ("odd", "even", "variance") if np.any(est[name] < 0)]
    unknown = np.asarray(se["variance"] > _UNKNOWN * np.abs(est["variance"]))
    text = [twice] if twice else []
    if np.any(zero):
        what = {None: f"F has the same value at the {n} points{_some(zero)}",
                "mean": f"the variance and its standard error are 0{_some(zero)}: no event was seen in both runs of one pair",
                "path": f"the variance and its standard error are 0{_some(zero)}: F(x + W, ω) − F(x, ω) is the same in all the pairs"}[estimand]
        text.append(f"{what}. Either F does not depend on this error, or it changes too rarely to be seen with this number of pairs, and the "
                    "standard error 0 does not say so")
    if negative:
        text.append(f"a negative estimate ({', '.join(negative)}), returned as it is: the correction of the internal noise of the "
                    "simulator is right on average, and this part is probably small compared with that noise")
    if np.any(unknown):
        text.append(f"the variance is known to ± {_UNKNOWN * 100:.0f} % or worse{_some(unknown)}: " + (
            "take more pairs" if estimand is None else "the internal noise of the simulator may be large compared with the effect of the error: "
            "take more pairs, or make each run longer") +
            ". If this remains with many pairs, the variance may not exist, for example when a denominator comes near 0")
    if text:
        _scope.warn(f"packet at scale {scale:.6g}: " + "; ".join(text), PacketWarning)


# ======================================================================================================================
# Evaluation of F
# ======================================================================================================================
def _real(r, what: str, power: str = "", shape: str = "") -> np.ndarray:
    """An array of its own of the real numbers ``r``; ``power`` and ``shape`` complete the messages (internal)."""
    if _contains_quantity(r):
        raise InputError(f"{what} must hold numbers, not quantities: write .value of a quantity, or .values of an array")
    _no_complex(r, what, advice=(power or "Give") + " the real part and the imaginary part as two real outputs, np.array([y.real, y.imag])")
    try:
        if _has_text(r):
            raise TypeError
        return np.array(r, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} must be real numbers, not a text, in an array of a fixed shape{shape}") from exc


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
                                 f"point(s), it returned the shape {y.shape} instead of {(*self.shape, n)}: one value per point. "
                                 f"{_CONSTANT}. With vectorized=False, F receives one point at a time")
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
        y = _real(r, "the output of F" if self.vectorized else f"the output of F at the point {_shown(x)}",
                     "In Python a non-integer power of a negative number is complex: if the error carries x below 0, " + _DOMAIN + ". If F is "
                     "complex by nature, give", f": with vectorized=True, one value per point for each output. {_CONSTANT}" if self.vectorized else "")
        if y.size == 0:
            raise InputError("F returned an empty array: it must return at least one number")
        return y


def _shown(x):
    return float(x) if np.ndim(x) == 0 else x.tolist() if x.size <= _SHOWN else np.array2string(x, threshold=_SHOWN)


def _not_finite(x) -> NonFiniteError:
    return NonFiniteError(f"F is not finite at the point {_shown(x)} (a division by 0, a logarithm or a non-integer power of a negative number?). "
                          "If the error carries x out of the domain of F, the variance of F(x + W) does not exist for this distribution: " + _DOMAIN)


def _apart(gap, std) -> np.ndarray:
    """``gap`` as a fraction of the standard deviation of the effect, and 0 for no gap (internal). |F| plays no part: a constant added to F
    changes nothing."""
    with np.errstate(all="ignore"):
        return np.where(gap > 0, gap / std, 0.0)


def _difference(first, second, std) -> str:
    """The difference between two evaluations at the same points, on the last axis, if it exceeds 1 % of ``std``, or "" (internal). For an
    array, the numbers are those of the output where this fraction is the largest."""
    with np.errstate(all="ignore"):
        gap = np.max(np.abs(first - second), axis=-1)
    part = _apart(gap, std)
    i = np.unravel_index(np.argmax(part), part.shape)
    if not part[i] > _SEEN:
        return ""
    where = f"for the output [{', '.join(map(str, i))}], " if i else ""
    found = f"that is {100 * part[i]:.1f} % of the standard deviation found" if std[i] > 0 else "and the standard deviation found is 0"
    return f"{where}they differ by {gap[i]:.3g}, {found}"


def _same_runs(ref, std) -> str:
    """The warning for a simulator whose two runs at x, on the first axis, are equal though the values change from one point to another, or "" (internal).
    At least 3 values must differ from the median: two equal runs of N independent values, 1 with probability p and else 0, then have a
    probability Σ C(N, m) p^2m (1 − p)^2(N − m), 3 ≤ m ≤ N − 3, below 1e-3 at N = 10 and 1e-6 at N = 100, whatever p."""
    changes = _apart(np.abs(ref[0] - np.median(ref[0], axis=-1, keepdims=True)), std[..., None]) > _SEEN
    same = np.all(ref[0] == ref[1], axis=-1) & (np.sum(changes, axis=-1) >= 3)
    if not np.any(same):
        return ""
    return (f"the two runs of the simulator gave the same values at x{_some(np.asarray(same))}, and these values change from one point to another: F does not use "
            "the generator that it receives, for example because a seed is fixed inside it. Its internal noise can then be counted in the variance and in the bias")


def _check_shared(runs, call, x, seed, std) -> None:
    """Refuses a vectorised simulator that uses the same draws for all its points (internal). At the same x, repeated, the values of
    each run are then all equal, and those of some runs differ, if the noise changes F at the point x. ``runs``: the values already known, one array per run.

    Eight runs of 10 points are added only if every run known is constant, within 1 % of ``std``; the refusal asks that some runs differ by
    more than that, and by more than 10 times what changes inside each. If the points are independent, with values of probabilities
    p₁, p₂, … (the values of all the outputs together), two given runs of at least n points are constant and different with probability at
    most Σ_{i≠j} (pᵢ pⱼ)ⁿ ≤ 4^(1 − n), since pᵢ pⱼ ≤ 1/4 and Σ pᵢ pⱼ ≤ 1. For n = 10 and the at most 17 pairs of runs that hold a known
    one, a wrong refusal has a probability below 1e-4."""
    def inside(runs):
        return np.max([np.ptp(a, axis=-1) for a in runs], axis=0)

    if runs[0].shape[-1] < _REPEATS or np.any(_apart(inside(runs), std) > _SEEN):
        return
    runs = [*runs, *(call(np.repeat(x, _REPEATS, axis=-1), s) for s in seed.spawn(8))]
    between = np.ptp([a[..., 0] for a in runs], axis=0)
    if np.all(_apart(inside(runs), std) <= _SEEN) and np.any((_apart(between, std) > _SEEN) & (between > 10 * inside(runs))):
        raise InputError("the simulator uses the same random numbers for all the points of a call, and the pairs would not be independent. With "
                         "vectorized=True, x holds one point per element of its last axis: draw for each of them, for example "
                         "rng.random((50, x.shape[-1])) instead of rng.random(50)[:, None]")


def _refuse_distribution(std, distribution, d) -> None:
    """A distribution as :meth:`Model.input` takes it, refused with the code to write (internal)."""
    items = list(std) if isinstance(std, (list, tuple)) else [std]
    found = [a for a in (*items, distribution) if isinstance(a, Distribution)]
    if not found:
        return
    first = found[0]
    if any(a.name != first.name or a.args[1:] != first.args[1:] for a in found):
        raise InputError("std= takes numbers here, and distribution= one Law: draw each component in the function of errorcalculus.limits.Law.from_sampler")
    size = [a.std if isinstance(a, Distribution) else a for a in items] if len(items) > 1 else first.std
    if first.name == "rectangular":
        law = f"errorcalculus.limits.Law.uniform(dim={d})"
    else:
        nu = first.args[-1]
        law = (f"errorcalculus.limits.Law.from_sampler(lambda rng, shape: {_DRAWS[first.name].format((nu - 2) / nu, nu)}, "
               f"dim={d}, symmetric=True, reduced=True)")
    raise InputError(f"std= takes numbers here, and distribution= a Law of variance 1. For {first!r}, write std={size!r}, distribution={law}")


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
        if _asymmetric(C):
            raise _not_symmetric(C, "cov", fit="; if it was computed from a fit, centre the variable of the fit, x - mean, and compute it again")
        L = _factorize(_symmetrise(C))
    if not np.any(L):
        raise InputError("x has no error: every variance is 0")
    return L


def _reduced_law(distribution, k) -> Law:
    if distribution is None:
        return Law.normal(dim=k)
    if not isinstance(distribution, Law):
        raise InputError(f"distribution must be a Law, as errorcalculus.limits.Law.uniform(dim={k}); a function (rng, shape) -> z is given as "
                         f"Law.from_sampler(function, dim={k}, symmetric=True, reduced=True). The names, as \"uniform\", are those of compare_methods")
    if distribution.dim != k:
        raise InputError(f"the distribution has dimension {distribution.dim}, and the error of x needs {k}: one component per coordinate with std=, "
                         f"as many as the rank of the matrix with cov=. Write dim={k}")
    if not distribution.symmetric:
        raise InputError("the distribution must be symmetric (z and −z of the same distribution): otherwise F(x − W) is not a value of the "
                         "simulation, and the odd and even parts do not add up to the variance. If it is, declare symmetric=True in Law.from_sampler. For another distribution, "
                         "compare_methods simulates the variance and the bias from quantities of a Model: with law this distribution, give it "
                         "distribution=lambda rng, shape: law.sample(shape[1], rng=rng)")
    if not distribution.reduced:
        raise InputError("the distribution must be reduced (mean 0, variance 1, no correlation): its size belongs to cov= or std=. If it is, declare reduced=True in Law.from_sampler")
    return distribution


def _check_reduced(Z) -> None:
    """A distribution declared reduced: the empirical covariance of its draws, on the last axis, against the identity (internal). An entry
    is refused if it is both more than 0.1 and more than 6 of its standard errors away: a check, not a proof."""
    n, z2 = Z.shape[1], Z * Z
    C = Z @ Z.T / n
    gap, se = np.abs(C - np.eye(len(Z))), np.sqrt(np.maximum(z2 @ z2.T / n - C * C, 0) / n)
    wrong = (gap > 0.1) & (gap > 6 * se)
    if np.any(wrong):
        i, j = np.unravel_index(np.argmax(np.where(wrong, gap, 0)), C.shape)
        raise GermError(f"the distribution is declared reduced, but its empirical covariance has the entry {C[i, j]:.3g} at [{i}, {j}], instead of {int(i == j)}: "
                        "give draws of variance 1 without correlation, and put the size and the correlations in std= or cov=")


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


def _packets(F, at, cov, std, distribution, scales, pairs, gradient, seed, vectorized):
    """The packets at each of the scales, from the same draws, Γ at the scale 1 and the number of evaluations."""
    estimand = F.estimand if isinstance(F, RandomFunction) else None
    if estimand is None and not callable(F):
        raise InputError("F must be a callable, or a RandomFunction")
    _check_arguments(F if estimand is None else F.func, estimand is not None)
    if not isinstance(vectorized, bool):
        raise InputError("vectorized must be True or False")
    if isinstance(pairs, bool) or not isinstance(pairs, numbers.Integral) or pairs < 3:
        raise InputError("pairs must be an integer of at least 3")
    if isinstance(at, np.ndarray) and at.dtype == object:
        at = at.tolist()
    if not _contains_quantity(at) and _has_text(at):
        raise InputError("at must be a number or a vector of numbers, not a text")
    if _contains_quantity(at):
        raise InputError("at must hold numbers, not quantities: write .value of a quantity, or .values of an array, and give the errors as std= or cov=")
    number, n = np.ndim(at) == 0, int(pairs)
    x = _point(at, max(np.size(at), 1))
    if cov is None:
        _refuse_distribution(std, distribution, x.size)
    L = _spread(cov, std, x.size)
    law = _reduced_law(distribution, L.shape[-1])
    s_z, s_check, *streams = _seed_sequence(seed).spawn(5)
    if not law.has_quadrature:
        draws = law.sample(_DECLARED_DRAWS, rng=np.random.default_rng(s_check))
        try:
            _check_declared(law, draws, "pairs", "distribution")
            _check_reduced(draws)
        except GermError as exc:
            raise GermError(f"{exc}. This can happen by chance: the declaration is wrong if another seed is refused too") from None
    z = law.sample(n, rng=np.random.default_rng(s_z))
    W = L[:, None] * z if L.ndim == 1 else L @ z
    other, streams = streams[2], [None] if estimand is None else streams[:2 if estimand == "mean" else 1]
    calls = _Calls(F, vectorized)

    def values(X):
        X = X[0] if number else X
        return np.stack([calls(X, s) for s in streams]) if estimand == "mean" else calls(X, streams[0])

    x0 = x[:, None]
    if estimand == "path":
        one, again = (values(x0) for _ in range(2))
    if estimand is not None:
        x0 = np.repeat(x0, n, axis=1)
    ref = values(x0)
    value = np.mean(ref, axis=(0, -1) if estimand == "mean" else -1)
    g = None if gradient is None else _first_order(gradient, x, number, L, calls.shape)
    at_x = calls.count
    sides = [(values(x[:, None] + D), values(x[:, None] - D)) for D in (math.sqrt(s) * W for s in scales)]
    # Checks of F at the smallest scale, against the standard deviation of F(x + W) − F(x) and not against |F|, which a constant changes
    done, (plus, minus), text = calls.count, sides[-1], ""
    with np.errstate(over="ignore", invalid="ignore"):
        std = np.asarray(np.std(np.concatenate([plus - ref, minus - ref], axis=-1), axis=(0, -1) if estimand == "mean" else -1))
    if estimand is None:            # x and the first points x + W. Last, for a function that has a memory, and in the reverse order, for a
        k = _TWICE - 1 if n >= _FROM else 0                             # value that depends on the place of the point in a vectorised call
        points = np.concatenate([x0, (x0 + math.sqrt(scales[-1]) * W)[:, :k]], axis=-1)
        gap = _difference(np.concatenate([ref, plus[..., :k]], axis=-1), values(points[:, ::-1])[..., ::-1], std)
        if gap:
            text = (f"F gave two different values at the same point: {gap}. This noise is counted in the variance and in the bias. For a random "
                    "code, use limits.RandomFunction(lambda x, rng: F(x), estimand=\"mean\"); for an iterative solver, a smaller tolerance; if it is the rounding of a "
                    "large F, write F without its large constant")
    elif estimand == "path":
        gap = _difference(one, again, std)
        if gap:
            raise GermError(f"the simulator is not reproducible: two runs at the same point, with generators of the same seed, give two values: {gap}. "
                            "With estimand='path', it must draw all its randomness from the generator that it receives; "
                            "estimand='mean' does not need it")
    elif n >= _REPEATS:
        text = _same_runs(ref, std)
    if vectorized and estimand is not None:
        _check_shared(list(ref) if estimand == "mean" else [ref], calls, x if number else x[:, None], other, std)
    at_x += calls.count - done
    out = [_packet(plus, minus, ref, z, scale=s, value=value, first_order=None if g is None else s * g,
                   evaluations=at_x + 2 * n * len(streams), estimand=estimand, twice=text if s == scales[-1] else "")
           for s, (plus, minus) in zip(scales, sides)]
    return out, g, calls.count


# ======================================================================================================================
# Public functions
# ======================================================================================================================
def packet(F, *, at, cov=None, std=None, distribution=None, scale=1.0, pairs=1000, gradient=None, seed=None,
           vectorized=False) -> Packet:
    """The variance of F(x + W), split into its odd and even parts, and the bias, from ``pairs`` pairs of values of F.

    ``at`` is the point x, a number or a vector of d numbers. The error W = √scale·L z has mean 0; give either ``cov``, its
    covariance matrix L Lᵀ (d × d, singular or not), or ``std``, the standard deviations of independent errors (one number serves for all).
    ``distribution`` is that of z, a :class:`~errorcalculus.limits.Law` that is symmetric and reduced (mean 0,
    variance 1, no correlation), normal by default. What a sampler declares is checked on 10 000 separate draws, and an error of
    less than 10 % on a variance is not seen; a distribution with very heavy tails can be refused wrongly (Student with 3 degrees of freedom, in dimension 20: about 6 % of the seeds). The dimension of the distribution is d with ``std``, the rank of the matrix with ``cov``.
    With ``cov`` and a distribution that is not normal, the distribution of W depends on L, which is the Cholesky factor of ``cov`` (for a
    singular matrix, or nearly so, a factor from its eigenvectors): with ``std``, each coordinate has the distribution of its own component.
    A distribution that is not symmetric is refused: see :func:`~errorcalculus.compare_methods`.

    F receives one point at a time, a number if ``at`` is a number, otherwise an array of shape (d,), and returns a number
    or an array of real numbers, always of the same shape. With ``vectorized=True`` it receives all the points at once, on the
    last axis (shape (m,) or (d, m)), and must keep this axis. A value that is not finite raises
    :class:`~errorcalculus.NonFiniteError`, with the point; no draw is ever left out. The cost is
    2·pairs + 6 evaluations: F is evaluated at x, and evaluated again at x and at four of the points x + W (at x only below 100 pairs, hence
    2·pairs + 2). If two values at one point differ by more than 1 % of the standard deviation found (that of the smallest scale in a
    scan), a :class:`~errorcalculus.PacketWarning` gives the difference: this noise is counted in the variance and in the bias. It comes from a
    random code, from an iterative solver with a coarse tolerance, or from a rounding that depends on the order of the points. A smaller noise gives no warning, nor one that rarely changes the output. The four points
    are taken in another order: a noise with a fixed seed is seen with ``vectorized=True``, where it depends on the place of the point, and not with one point at a time.
    The rounding of an F much larger than its changes is usually the same each time, and is not seen: write F without its large constant. To subtract it from the value of F comes too late.

    ``gradient``, the gradient of F at x (an array, or a function of x; for an output of shape q, the shape is q, then d),
    gives the first-order variance for comparison; for a random simulator, give the gradient of its mean, to compare with
    ``"mean"`` only. ``seed``: None, an integer, a sequence of integers or a numpy SeedSequence.

    ``scale`` multiplies the covariance: that of W is scale·cov. To ask for the variance of F for the error given, leave it at 1.

    **A random simulator** F(x, ω) is given as a :class:`~errorcalculus.limits.RandomFunction`, whose ``estimand`` says what is
    asked. ``"mean"``: the variance of m(x + W), where m(x) = E F(x, ω) is the mean of the simulator. The internal noise is
    not counted: each pair is run twice, with independent ω₁ and ω₂, and a square is replaced by the product of the two runs, whose mean is
    the square of the mean. The estimates are unbiased, also for a noisy simulator; a small even or odd part
    can come out negative, and is returned so, with a :class:`~errorcalculus.PacketWarning`. From 10 pairs on, another one is given if the two runs have the same values at x, and
    at least 3 values differ from their median: the simulator then ignores the generator, for example because a seed is fixed inside it, and its noise is
    counted. For an output with two possible values, this happens by chance with a probability below 1e-3 at 10 pairs, and 1e-6 at 100.
    ``"path"``: the variance of F(x + W, ω) − F(x, ω), with the same ω in both. The result and its table say which was asked. Two runs at x with
    generators of the same seed must give the same value, within 1 % of the standard deviation of the result, or the simulator is refused. Two values equal by chance, as is common for a discrete output, escape this check.

    F is run at x too, once per run, so that the standard error of the bias counts the noise on F(x): the cost is 6·pairs
    evaluations, or 3·pairs + 2 for ``"path"``. The three points of a run receive generators of the same seed. If the simulator draws the same
    numbers whatever x, much of the internal noise cancels in the differences. ``"path"`` has a meaning only then; ``"mean"`` does not
    need it, nor that the simulator uses the generator at all: its estimates are unbiased if the two runs are independent and if
    the pairs are independent of each other.

    With ``vectorized=True`` one generator serves for all the points of a call, and F must draw separate numbers for each: ``rng.random((50, x.shape[-1]))``,
    not ``rng.random(50)[:, None]``. From 10 pairs on, a simulator that uses the same numbers for all the points is refused,
    if its noise changes F at the point x itself (80 more evaluations, made only if all the values at x are equal, within 1 % of the standard deviation found). One that shares
    only a part of them is not detected, and its standard errors are wrong. If the number of draws depends on x, the values at x + W, x − W and x of
    different pairs can share draws too, and the standard errors are only approximate. One point at a time has none of these defects.

    A :class:`~errorcalculus.PacketWarning` is also given when the standard error of the variance exceeds 30 % of it, and
    when the variance and its standard error are both 0: F has the same value at every point, or, under ``"mean"``, no event was seen in both runs
    of one pair. The absence of a warning does not prove that the variance exists.

    2·pairs independent draws of F(x + W) cost the same, and often give a more precise variance: for many pairs, the standard error from the
    pairs is about √2 times larger at most, which a linear F reaches. That of the bias is smaller if ``even`` is smaller than ``odd``."""
    return _packets(F, at, cov, std, distribution, [_check_one_scale(scale)], pairs, gradient, seed, vectorized)[0][0]


def scan(F, *, at, scales, cov=None, std=None, distribution=None, pairs=1000, gradient=None, seed=None, vectorized=False) -> Scan:
    """:func:`packet` for the error W made smaller, at each of the ``scales`` (at least two, decreasing: [1, 0.25, 0.0625] divides W by 1, 2
    and 4), with the same draws. The other arguments are those of :func:`packet`.

    Divided by the scale, the odd part and the variance of a smooth F tend to Γ, the even part to 0 and the bias to ½ tr(C ∇²F). For the odd
    part, the variance and the bias, this holds up to the standard error, which does not decrease with the scale: only more pairs reduce it. A
    scale at which the variance divided by the scale is already Γ, within the standard errors, is one where the first order is enough
    for the variance. This describes the scales asked for; :func:`errorcalculus.limits.emergence` estimates the limits themselves."""
    s = _check_scales(scales, least=2, geometric=False).tolist()
    return Scan(*_packets(F, at, cov, std, distribution, s, pairs, gradient, seed, vectorized))


def from_pairs(plus, minus, value=None, scale=1.0) -> Packet:
    """The result of :func:`packet` from values computed elsewhere: ``plus`` holds F(x + Wᵢ) and ``minus`` F(x − Wᵢ), arrays
    of one shape with **the pairs on the last axis**: (N,) for a number, (q, N) for q outputs. A table with one line per computation
    must be transposed: its columns would be taken for the pairs, without any error. **The two arrays must be in the same order**, the same
    Wᵢ at the same place: another order leaves the bias right, but moves the odd part and the even part, and nothing can detect it. The Wᵢ must be
    independent draws of one symmetric distribution. ``scale`` is recorded. If the values come from a random code, its internal noise is counted
    in the variance: :func:`packet` removes it, with a :class:`~errorcalculus.limits.RandomFunction`.

    ``value`` is F(x), of the shape of one output, and gives the ``bias``. It is taken as exact: if it is itself an estimate, as the mean of
    some runs of a random code, its error adds to that of the bias, and ``stderr`` does not count it. Without ``value``, ``bias`` is None.
    ``affine_defect``, which needs the draws, is always None."""
    p, m = _real(plus, "plus"), _real(minus, "minus")
    if p.shape != m.shape or p.ndim == 0:
        raise InputError(f"plus and minus must be arrays of the same shape, the pairs on the last axis; got the shapes {p.shape} and {m.shape}")
    if p.shape[-1] < 3:
        raise InputError(f"at least 3 pairs are needed, got {p.shape[-1]} on the last axis")
    bad = ~np.all(np.isfinite(np.stack([p, m]).reshape(-1, p.shape[-1])), axis=0)
    if p.size == 0:
        raise InputError(f"plus and minus hold no output: got the shape {p.shape}")
    if np.any(bad):
        raise NonFiniteError(f"the values of pair {np.argmax(bad)} are not finite")
    if value is not None:
        value = _real(value, "value")
        if value.ndim == 0 and p.shape[:-1] == (1,):
            value = value.reshape(1)
        if value.shape != p.shape[:-1]:
            raise InputError(f"value must have the shape of one output, {p.shape[:-1]}, got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise NonFiniteError("value is not finite")
    return _packet(p, m, None if value is None else value[..., None], None, scale=_check_one_scale(scale), value=value, first_order=None,
                   evaluations=0)
