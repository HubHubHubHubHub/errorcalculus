"""Degrees of freedom and coverage intervals (internal; ``Quantity.df`` and ``Quantity.interval`` read them here).

A standard deviation that is estimated from data has a number ν of degrees of freedom. A model keeps, for each group of
error sources whose variances were estimated, the pair (e, ν), e naming the estimate: groups with the same e share one
estimate. For u² = Σ_e u_e², u_e² being the part of the variance that comes from the estimate e, the Welch–Satterthwaite formula
(JCGM 100:2008, G.4.1) gives the effective number ν = u⁴ / Σ_e u_e⁴/ν_e.

The parts u_e² must come from independent estimates, each distributed as a multiple of χ²_ν/ν. This is why a group of
correlated inputs is one part: if S is the empirical covariance matrix of n = ν + 1 normal readings of a vector x, cᵀSc is
the empirical variance of the n numbers cᵀx, whatever c.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from . import _scope
from ._core import _finite_real
from ._distributions import first_three
from ._format import format_quantity
from .errors import InputError, IntervalWarning, UnsupportedOperationError


def student_factor(level: float, nu: float) -> float:
    """t with P(|T| < t) = level, T of Student's distribution with ν ≥ 1 degrees of freedom (normal if ν is infinite).

    With t = √ν sinh u, the density is proportional to g(u) = cosh(u)^-ν, so that P(|T| < t) = F(u)/F(∞), F(u) = ∫₀ᵘ g. g
    is analytic and decreasing on [0, ∞): F(u) is computed by the rule of Gauss and Legendre, F(∞) by the trapezoidal rule
    (g is even: no error at the end 0), up to the point where g = e^-40. F is concave, so that Newton's method started at 0
    increases to the solution."""
    if nu == math.inf:
        return NormalDist().inv_cdf(0.5 + 0.5 * level)

    def g(u):
        return np.exp(-0.5 * nu * np.log1p(np.sinh(u) ** 2))

    end = math.asinh(math.sqrt(math.expm1(80.0 / nu)))
    values = g(np.linspace(0.0, end, 201))
    target = level * (np.sum(values) - 0.5 * values[0]) * end / 200
    nodes, weights = np.polynomial.legendre.leggauss(60)
    u = 0.0
    for _ in range(100):
        step = (target - 0.5 * u * np.sum(weights * g(0.5 * u * (nodes + 1.0)))) / g(u)
        u += step
        if step <= 1e-13 * u:
            break
    return float(math.sqrt(nu) * np.sinh(u))


@dataclass(frozen=True)
class CoverageInterval:
    """The interval ``value ± half_width`` of :meth:`Quantity.interval` (a record, not a computation).

    ``half_width`` = ``k``·``std`` (the expanded uncertainty U of the GUM), k being the factor of Student's t for ``level``
    and ``df`` degrees of freedom; ``low`` and ``high`` are its ends. ``bias`` is that of the quantity (``None`` at order 1): it
    is in none of the other fields.

    It prints with two digits of ``half_width``; ``f"{i:.3f}"`` and the other codes of a quantity apply to ``half_width``
    (``f"{i:.2uL}"`` for LaTeX), except the short form ``S``. ``low, high = i`` gives the ends.
    """

    value: float
    std: float
    df: float
    level: float
    k: float
    half_width: float
    low: float
    high: float
    bias: float | None

    def __iter__(self):
        return iter((self.low, self.high))

    def __str__(self) -> str:
        return format(self, ".2u")

    def __format__(self, spec: str) -> str:
        return format_quantity(self, spec, (self.value, self.half_width, self.bias),
                               f" ({100 * self.level:g} %, k = {self.k:.2f}, df = {round(self.df, 1):g})")


NEGLIGIBLE = 1.01               # a factor k larger by less than 1 % is less than 0.3 point of coverage at 95 % for a linear F


def widening(level: float, inverse_df: float, counted: float = 0.0) -> float:
    """The factor by which k grows when 1/ν goes from ``counted`` to ``inverse_df``."""
    k, k0 = (student_factor(level, 1.0 / min(t, 1.0) if t > 0.0 else math.inf) for t in (inverse_df, counted))
    return k / k0


def effective_df(q) -> float:
    """The degrees of freedom of the standard deviation of a scalar quantity."""
    if not q._s:
        if q._d:
            raise UnsupportedOperationError("the first order gives the standard deviation 0 to this quantity, which depends on "
                                            "inputs with errors, and does not tell why. Either the errors cancel, as in x - x: "
                                            "the value has no error. Or their effect starts at the second order, as in x ** 2 at "
                                            "0: simulate, or see errorcalculus.compare_methods. Or only a bias was declared, with "
                                            "std=0: read .bias. No degrees of freedom and no interval")
        return math.inf
    m, u = q._m, q._std_norm()
    parts: dict[int, list] = {}
    for k, c in q._s.items():
        known = m._df.get(m._src_group[k])
        if known:
            parts.setdefault(known, []).append((c / u) ** 2)
    total = math.fsum(math.fsum(p) ** 2 / nu for (_, nu), p in parts.items())
    return 1.0 / total if total else math.inf


def warn_of_student(q, level: float) -> None:
    """The warning for the inputs of q declared with ``std=student(s, df)``, when Student's interval, on the declaration ``std=s, df=df``,
    is wider by more than 1 %. Its standard deviation is smaller, s for s·√(ν/(ν − 2)), and its factor k larger."""
    m = q._m
    found = [(k, m._distributions[k]) for k in sorted(q._s) if k in m._distributions and m._distributions[k].name == "student"]
    if not found:
        return
    u = q._std_norm()
    parts = [((q._s[k] / u) ** 2 * (1.0 - 2.0 / d.args[1]), d.args[1]) for k, d in found]
    left = 1.0 - math.fsum(2.0 * p / (nu - 2.0) for p, nu in parts)              # the variance, in units of u²
    terms, counted = [p ** 2 / nu for p, nu in parts], 1.0 / effective_df(q)
    wider = math.sqrt(left) * widening(level, (math.fsum(terms) + counted) / left ** 2, counted)
    if wider > NEGLIGIBLE:
        found = [(m._src_names[k], d) for (k, d), p in zip(found, terms) if p >= 0.1 * max(terms)]
        name, (s, nu) = found[0][0], found[0][1].args
        array = f" (in input_array, one std for each element: std=np.full(np.shape(values), {s!r}))" if re.search(r"\[[0-9, ]+\]$", name) else ""
        _scope.warn(f"the degrees of freedom of {first_three([f'{n} {d!r}' for n, d in found])} are not counted here: "
                    f"std=student(s, df) is for the simulations. Student's interval at {100 * level:g} % is {100 * (wider - 1):.1f} % wider: "
                    f"for it, declare std=s, df=df, that is, for {name}, std={s!r}, df={nu:g}{array}", IntervalWarning)


def interval(q, level, k) -> CoverageInterval:
    if k is not None:
        raise UnsupportedOperationError(f"interval computes k from the level: for the expanded uncertainty at k = {k}, write "
                                        f"{k} * q.std")
    level = _finite_real(level, "level")
    if not 0.0 < level <= 0.999999:                                     # beyond, the factor for ν = 1 loses its digits
        raise InputError(f"level must be positive and at most 0.999999 (0.95 for 95 %), got {level!r}")
    df, s = effective_df(q), q.summary()                                # summary warns of a doubtful first order
    warn_of_student(q, level)
    k = student_factor(level, df)
    U = k * s.std
    return CoverageInterval(s.value, s.std, df, level, k, U, s.value - U, s.value + U, s.bias)


class _NotForThisClass(UnsupportedOperationError, AttributeError):
    """So that ``hasattr(a, "df")`` is False."""


def refused(what: str, advice: str) -> tuple:
    """``df`` and ``interval`` of a class that does not have them."""
    def refuse(self, *args, **kwargs):
        """Refused, as it exists for one real quantity only."""
        raise _NotForThisClass(f"df and interval exist for one real quantity, not for {what}: {advice}")

    return property(refuse), refuse
