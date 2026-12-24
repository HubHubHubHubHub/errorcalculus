"""The distribution of the error of an input, given in place of its standard deviation (private; the public names live in
``calculus``). The calculus reads the standard deviation only; the simulations of ``compare`` draw the distribution."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import InputError

__all__ = ["rectangular", "triangular", "u_shaped", "student"]


@dataclass(frozen=True)
class Distribution:
    """A distribution of mean 0, symmetric, made by one of the four functions below. Not a number: ``2 * d`` raises
    TypeError, rather than giving a standard deviation whose distribution would be forgotten."""

    name: str
    args: tuple
    std: float

    def __repr__(self) -> str:
        return f"{self.name}({', '.join(map(repr, self.args))})"

    def draw(self, rng, n: int) -> np.ndarray:
        """n independent draws divided by ``std`` (JCGM 101, 6.4)."""
        if self.name == "rectangular":
            return rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), n)
        if self.name == "triangular":
            return math.sqrt(6.0) * (rng.random(n) + rng.random(n) - 1.0)
        if self.name == "u_shaped":
            return math.sqrt(2.0) * np.sin(2.0 * math.pi * rng.random(n))
        df = self.args[1]
        return math.sqrt((df - 2.0) / df) * rng.standard_t(df, n)


ONE_BY_ONE = ("one distribution holds for one input, or for all the elements of input_array; for different ones, declare the inputs one "
              "by one and gather them: errorcalculus.array([m.input(v, std=rectangular(a)) for v, a in zip(values, half_widths)])")


def first_three(items) -> str:
    """"a, b, c and 2 more", for the notes and the messages; all of them up to four."""
    return ", ".join(items[:3] if len(items) > 4 else items) + (f" and {len(items) - 3} more" if len(items) > 4 else "")


def _positive(x, what: str) -> float:
    from ._core import _finite_real

    if isinstance(x, (list, tuple)) or getattr(x, "shape", ()):
        raise InputError(f"{what} must be one number: {ONE_BY_ONE}")
    v = _finite_real(x, what)
    if v < 0:
        raise InputError(f"{what} must be non-negative, got {v!r}")
    return v


def rectangular(half_width):
    """The rectangular distribution between limits ± ``half_width``, all values equally probable, to be given as the ``std`` of
    an input: ``m.input(11.5e-6, std=ec.rectangular(2e-6))``. The argument is the half-width a, not the standard deviation, which
    is a/√3 (GUM, 4.3.7): 1.15e-6 here.

    The error calculus uses the standard deviation only (attribute ``std``); ``repr`` of the input shows the distribution. By default,
    :func:`compare_methods` and :func:`errorcalculus.compare.monte_carlo` simulate each input with the distribution of its declaration."""
    a = _positive(half_width, "half_width")
    return Distribution("rectangular", (a,), a / math.sqrt(3.0))


def triangular(half_width):
    """The symmetric triangular distribution between limits ± ``half_width``, for the ``std`` of an input (see
    :func:`rectangular`). Its standard deviation is ``half_width``/√6 (GUM, 4.3.9)."""
    a = _positive(half_width, "half_width")
    return Distribution("triangular", (a,), a / math.sqrt(6.0))


def u_shaped(half_width):
    """The arcsine, or U-shaped, distribution between limits ± ``half_width``, that of a sinusoidal cycle of this amplitude seen
    at a random time, for the ``std`` of an input (see :func:`rectangular`). Its standard deviation is ``half_width``/√2
    (JCGM 101, 6.4.6)."""
    a = _positive(half_width, "half_width")
    return Distribution("u_shaped", (a,), a / math.sqrt(2.0))


def student(scale, df):
    """``scale`` times Student's t with ``df`` degrees of freedom, for the ``std`` of an input (see :func:`rectangular`): the
    distribution that JCGM 101 (6.4.9) gives to the mean of n readings of standard deviation s, with ``scale`` = s/√n and
    ``df`` = n − 1.

    Its standard deviation is ``scale``·√(``df``/(``df`` − 2)), larger than the s/√n of the GUM, which counts the degrees of
    freedom apart. It exists only for ``df`` > 2, that is from four readings on. Below ``df`` = 5 the simulated variance
    converges slowly, and near 2, where the exact one becomes infinite, it has no meaning; the ends of :meth:`MethodResult.interval`
    are right for every ``df``. The standard error of a simulated variance has a meaning only for ``df`` > 4 if the function is
    linear. If it contains the square of the input, its variance exists only for ``df`` > 4, and the standard error for ``df`` > 8.

    This declaration is for a simulation. :meth:`Quantity.interval` does not count ``df`` here, and gives an
    :class:`~errorcalculus.IntervalWarning` when it is too narrow: for it, declare ``std=scale, df=df``."""
    s, nu = _positive(scale, "scale"), _positive(df, "df")
    if nu <= 2.0:
        raise InputError(f"df must be greater than 2, got {nu:g}: with fewer degrees of freedom, Student's t has no standard "
                         "deviation (the mean of n readings has n - 1: take four readings at least)")
    return Distribution("student", (s, nu), s * math.sqrt(nu / (nu - 2.0)))
