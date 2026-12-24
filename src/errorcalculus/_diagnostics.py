"""Diagnostics of closability of layer 3 (private; the public names are exported by :mod:`errorcalculus.structures`).

Nothing here decides whether a form is closable. :func:`hamza_report` gives local exponents and conditional statements in
dimension 1; :class:`FormEvaluation` computes norms and energies of a declared form along a sequence."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np

from . import _scope
from . import _rules
from ._real import has_complex as _has_complex, refuse_complex as _no_complex
from ._rounding import _UFUNC
from .errors import DomainError, InputError, NonDifferentiableError, StructureError

_U = 2.0 ** -53
_FAR = 2.0                  # "far" pairs: m ≥ 2n
_GRID = 257                 # points of the default grid of hamza_report
_OCTAVES = 48               # halvings of the distance to a point, at most
_LAST = 8                   # octaves on which the slope must be constant
_DRIFT_TOL = 1e-5           # drift of the slope beyond which it is not that of a power
_ALPHA_GAP = 1e-3           # distance of the exponent to 1 beyond which its side of 1 is read
_LOG_DRIFT = 2.4            # |x| log^β(1/|x|), 0 < β ≤ 1, has the drift 7 log 2 (1 − α)²/β ≥ 4.8 (1 − α)²: half of it
_ZERO_SLOPE = 0.02          # a minimum whose slope at the smallest distances is below this is not a zero
_TINY = 2.0 ** -1000        # values below are read as an underflow
_MASS_TOL = 1e-6            # distance of the total mass to 1 beyond which a measure is not a probability


def _s():
    from . import structures
    return structures


# ======================================================================================================================
# Hamza's criterion in dimension 1
# ======================================================================================================================
@dataclass(frozen=True)
class HamzaSide:
    """One side of a point x₀: ``exponent``, the slope α of log a against log|x − x₀| at the smallest distances read;
    ``drift``, the range of that slope over the last 8 halvings of the distance; ``distances``, the smallest and the largest
    distance read; ``if_power_law`` ("regular", "not regular", "indeterminate")."""

    exponent: float
    drift: float
    distances: tuple
    if_power_law: str


@dataclass(frozen=True)
class HamzaPoint:
    """A point examined by :func:`hamza_report`: ``x``; ``source`` ("declared" or "detected"); ``left`` and ``right``
    (:class:`HamzaSide`, None when a side is not read); ``if_power_law``, what the exponents would say **if** a were a
    power near the point: "regular" (α < 1 on both sides), "not regular" (α ≥ 1 on one side), "indeterminate" (the slope
    is not constant, or too close to 1 to be told from a power with a logarithm, or it says "not regular" while a is
    positive at the point) or "not
    isolated" (a evaluates to 0 at neighbouring points of the grid and between them); ``statement``, the conditional
    sentence; ``value``, a(x) as evaluated (None when it is not finite)."""

    x: float
    source: str
    left: HamzaSide | None
    right: HamzaSide | None
    if_power_law: str
    statement: str
    value: float | None = None


@dataclass(frozen=True)
class HamzaReport:
    """The report of :func:`hamza_report`: ``support``, ``points`` (:class:`HamzaPoint`) and ``notes``."""

    support: tuple
    points: tuple
    notes: tuple

    def table(self) -> str:
        """One line per point and side, the conditional statements, then the notes."""
        head = f"{'x0':>14} {'side':>6} {'exponent':>12} {'drift':>9} {'distances':>21}  if a is a power near x0"
        lines = [head, "-" * len(head)]
        for p in self.points:
            for nm, s in (("left", p.left), ("right", p.right)):
                if s is not None:
                    lines.append(f"{p.x:>14.8g} {nm:>6} {s.exponent:>12.7g} {s.drift:>9.2g} "
                                 f"{s.distances[0]:>10.3g}–{s.distances[1]:<10.3g}  {s.if_power_law}")
            if p.left is None and p.right is None:
                lines.append(f"{p.x:>14.8g} {'':>6} {'':>12} {'':>9} {'':>21}  {p.if_power_law}")
        if not self.points:
            lines.append("no isolated zero of a = p·c was found on the grid, and no point was declared")
        lines += [p.statement for p in self.points]
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


_HAMZA_NOTES = (
    "Hamza's criterion for the form ½∫a u′² dx, a = p·c, asks a = 0 almost everywhere outside the open set of the regular "
    "points of a (Bouleau 2003, Definition III.20 and Proposition III.21, p. 46–47); every continuous a ≥ 0 satisfies it "
    "(Example III.22, p. 47), and an isolated point that is not regular does not contradict it",
    "values on a grid show neither the continuity of a, nor a zero narrower than the grid, nor an atom of the law",
    "the ends of the support are not examined (the regular ends of a structure are another notion)",
)


def _a_values(density, gamma, x):
    """a = p·c at the points x (1-d array), one float per point (internal)."""
    ev = _s()._eval_points
    with np.errstate(all="ignore"):
        return ev(density, x[None, :], "density") * ev(gamma, x[None, :], "gamma")


def _a_prime(density, gamma, x):
    """The sign of a′(x) by the engine, or None (internal)."""
    jet = _s()._jet
    try:
        p, p1, _ = jet(density, x)
        c, c1, _ = jet(gamma, x)
        return float(np.sign(p1 * c + p * c1))
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — not differentiable by the engine: located from the values
        return None


def _locate(density, gamma, lo, hi):
    """The minimum of a in the bracket [lo, hi], with the uncertainty of its place: bisection on the sign of a′, or on the
    values (golden section) (internal)."""
    a, b = lo, hi
    for _ in range(200):
        m = a + 0.5 * (b - a)
        if not a < m < b:
            return m, 0.0
        s = _a_prime(density, gamma, m)
        if s is None:
            v = float(_a_values(density, gamma, np.array([m]))[0])
            if v == 0.0:
                return m, 0.0
            break
        if s == 0.0:
            return m, 0.0
        a, b = (m, b) if s < 0.0 else (a, m)
    else:
        return 0.5 * (a + b), 0.0
    r = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    for _ in range(200):
        w = b - a
        x1, x2 = b - r * w, a + r * w
        if not a < x1 < x2 < b:
            break
        v = _a_values(density, gamma, np.array([x1, x2]))
        a, b = (a, x2) if v[0] <= v[1] else (x1, b)
    x = 0.5 * (a + b)
    return x, 2.0 ** -20 * (hi - lo)


def _side(a, x0, sgn, reach, blur):
    """The slopes of a (a function of an array) on one side of x₀, at the distances reach·2^{−k} (internal)."""
    floor = max(2.0 ** 20 * math.ulp(x0), 2.0 ** 10 * blur, 2.0 ** -960)
    d = reach * 2.0 ** -np.arange(1.0, _OCTAVES + 1)
    d = d[d >= floor]
    x = x0 + sgn * d
    d = np.abs(x - x0)                                         # the distances of the rounded points, exact
    v = a(x) if d.size else np.array([])
    ok = np.isfinite(v) & (v > _TINY)
    n = int(np.argmin(ok)) if not np.all(ok) else len(v)
    d, v = d[:n], v[:n]
    if n < _LAST + 2:
        return None
    s = np.diff(np.log(v)) / np.diff(np.log(d))
    last = s[-_LAST:]
    alpha, drift = float(last[-1]), float(np.ptp(last))
    noise = _slope_noise(alpha, x0, float(d[-1]))
    if not drift <= _DRIFT_TOL + noise:
        st = "indeterminate"
    elif alpha <= 1.0 - _ALPHA_GAP and drift <= _LOG_DRIFT * (1.0 - alpha) ** 2 + noise:
        st = "regular"
    elif alpha >= 1.0 + _ALPHA_GAP or abs(alpha - 1.0) <= drift + noise:
        st = "not regular"
    else:
        st = "indeterminate"
    return HamzaSide(alpha, drift, (float(d[-1]), float(d[0])), st)


def _regular_rows(a, t, x0):
    """For each row of a (N, m), the values of :func:`_side` at the points t: the side would be read "regular" (internal)."""
    ok = np.all(np.isfinite(a) & (a > _TINY), axis=1)
    out = np.zeros(len(a), dtype=bool)
    if t.size < _LAST + 2:
        return out
    d = np.abs(t - x0)
    with np.errstate(all="ignore"):
        last = np.diff(np.log(a[:, -_LAST - 1:]), axis=1) / np.diff(np.log(d[-_LAST - 1:]))
    alpha, drift = last[:, -1], np.ptp(last, axis=1)
    noise = _slope_noise(alpha, x0, float(d[-1]))
    out[ok] = ((drift <= _DRIFT_TOL + noise) & (alpha <= 1.0 - _ALPHA_GAP)
               & (drift <= _LOG_DRIFT * (1.0 - alpha) ** 2 + noise))[ok]
    for k in np.flatnonzero(~ok):                              # some values are not usable: one by one
        s = _side(lambda x, k=k: a[k], x0, math.copysign(1.0, t[0] - x0), 2.0 * float(d[0]), 0.0)
        out[k] = s is not None and s.if_power_law == "regular"
    return out


def _slope_noise(alpha, x0, d):
    """The rounding of a slope read at the distance d: that of x₀ (not a float in general) and of the values (internal)."""
    if x0 == 0.0:
        return 512.0 * _U
    return 4.0 * (abs(alpha) * math.ulp(x0) / d + 64.0 * _U) / math.log(2.0)


def _statement(x0, left, right, positive):
    """(the status of the point, the conditional sentence); ``positive``: a(x₀) when it is beyond what the rounding of x₀
    explains at a zero, else None (internal)."""
    sides = [s for s in (left, right) if s is not None]
    al = ", ".join(f"{nm} α = {s.exponent:.9g} read at the distances {s.distances[0]:.3g} to {s.distances[1]:.3g}"
                   for nm, s in (("left", left), ("right", right)) if s is not None)
    if not sides:
        return "indeterminate", f"at x₀ = {x0!r}: a could not be read close enough to the point"
    sts = [s.if_power_law for s in sides]
    if "not regular" in sts and positive is not None:
        return "indeterminate", (f"at x₀ = {x0!r} ({al}): a(x₀) = {positive:.3g} is positive: a positive minimum (and then a "
                                 "regular point of a continuous a), or a zero hidden by the rounding of a")
    if "not regular" in sts:
        return "not regular", (f"at x₀ = {x0!r} ({al}): if a(x) ~ K|x − x₀|^α with this α, then x₀ is not a regular point "
                               "of a (1/a is integrable near x₀ if and only if α < 1 on both sides)")
    if "indeterminate" in sts or len(sides) < 2:
        return "indeterminate", (f"at x₀ = {x0!r} ({al}): the slope is not constant, or too close to 1: it may be that of a "
                                 "power with a logarithm, |x − x₀| log^β(1/|x − x₀|), regular if and only if β > 1")
    return "regular", (f"at x₀ = {x0!r} ({al}): if a(x) ~ K|x − x₀|^α with this α, then x₀ is a regular point of a (1/a is "
                       "integrable near x₀ if and only if α < 1 on both sides)")


def _value_at(density, gamma, x):
    """a(x), None when it is not finite or not defined (internal)."""
    try:
        v = float(_a_values(density, gamma, np.array([x]))[0])
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — a declared singular point
        return None
    return v if math.isfinite(v) else None


def _positive(density, gamma, x, a0, sides, blur):
    """a(x) = a0 when it is more than 16 times what the slopes give at the uncertainty of x, else None (internal)."""
    if a0 is None or not a0 > 0.0:
        return None
    top = 0.0
    for sg, s in zip((-1.0, 1.0), sides):
        if s is not None:
            d = s.distances[0]
            v = _value_at(density, gamma, x + sg * d)
            top = max(top, (v or 0.0) * (max(math.ulp(x), blur) / d) ** s.exponent)
    return a0 if a0 > 16.0 * top else None


def _fades(density, gamma, zero, other):
    """Between a point where a evaluates to 0 and a neighbour where it does not, a goes through the values of an underflow
    (internal)."""
    v = _a_values(density, gamma, zero + (other - zero) * np.arange(1.0, 257.0) / 256.0)
    return bool(np.any((v > 0.0) & (v <= _TINY)))


def hamza_report(density, gamma, *, support, grid=None, singular_points=()) -> HamzaReport:
    """The zeros of a = p·c in dimension 1, read against Hamza's criterion (Bouleau 2003, Definition III.20 and
    Proposition III.21, p. 46–47), for the form ½∫a u′² dx with the law of density p ∝ ``density`` on the interval
    ``support`` (bounds may be infinite) and Γ[u] = c u′², c given by ``gamma``.

    The report decides nothing about the form. For each point of ``singular_points`` (declared, inside the support) and
    each isolated zero of a detected on ``grid`` (a sorted sequence of points; 257 by default), it gives on each side the
    local exponent α of a ~ K|x − x₀|^α, and what it would say **if** a were such a power: x₀ is a regular point of a (1/a
    integrable near x₀) if and only if α < 1. What is checked is that the slope is constant over the 8 smallest halvings
    of the distance: the slope alone does not tell ``|x|^0.9`` (regular) from ``|x| log(1/|x|)`` (not regular, with a slope
    below 1 at every distance), and a slope that drifts, or is within 1e-3 of 1 without being 1 to the rounding, is
    "indeterminate". The exponent is that of the distances read (given in the report): another regime may hold closer to
    the point."""
    with _scope.quiet():
        return _hamza_report_impl(density, gamma, support=support, grid=grid, singular_points=singular_points)


def _hamza_report_impl(density, gamma, *, support, grid=None, singular_points=()) -> HamzaReport:
    st = _s()
    for fn, nm in ((density, "density"), (gamma, "gamma")):
        if not callable(fn):
            raise InputError(f"{nm} must be a callable")
    from . import _densities as _dens
    lo, hi = _dens.support_of(support, StructureError)
    decl = st._seq(singular_points)
    if decl is None:
        raise InputError("singular_points must be a sequence of numbers")
    decl = sorted({st._number(t, "a singular point") for t in decl})
    if not all(lo < t < hi for t in decl):
        raise InputError("the singular points must be inside the support")
    if grid is None:
        t = np.linspace(-1.0, 1.0, _GRID + 2)[1:-1]
        if math.isfinite(lo) and math.isfinite(hi):
            g = 0.5 * (lo + hi) + 0.5 * (hi - lo) * t
        elif math.isfinite(lo):
            g = lo + (1 + t) / (1 - t)
        elif math.isfinite(hi):
            g = hi - (1 - t) / (1 + t)
        else:
            g = 4.0 * t / (1 - t * t)
    else:
        seq = st._seq(grid)
        if seq is None or len(seq) < 3:
            raise InputError("grid must be a sequence of at least 3 numbers")
        g = np.array([st._number(t, "a point of the grid") for t in seq])
        if not (np.all(np.diff(g) > 0.0) and lo < g[0] and g[-1] < hi):
            raise InputError("grid must be increasing and inside the support")
    g = g[(g > lo) & (g < hi) & ~np.isin(g, decl)]
    v = _a_values(density, gamma, g)
    if not np.all(np.isfinite(v)):
        raise StructureError(f"a = p·c is not finite at {float(g[int(np.argmin(np.isfinite(v)))])!r}: declare its poles "
                             "with singular_points")
    if np.any(v < 0.0):
        raise StructureError(f"a = p·c is negative at {float(g[int(np.argmax(v < 0.0))])!r}")

    spots = [(x, "declared", 0.0, 0.0) for x in decl]          # x, source, uncertainty of x, a at the neighbours
    flat, notes = [], list(_HAMZA_NOTES)
    tail = v <= _TINY                                          # underflow of the density: not a zero
    n, i = len(g), 0
    while i < n:
        j = i
        while j + 1 < n and v[j + 1] == v[i] and (v[i] != 0.0 or _value_at(density, gamma, float(
                g[j] + 0.5 * (g[j + 1] - g[j]))) == 0.0):
            j += 1
        edge = i == 0 or j == n - 1
        if v[i] == 0.0 and (j > i or edge):
            far = (i == 0 and lo == -math.inf) or (j == n - 1 and hi == math.inf)
            near = [(float(g[i]), float(g[i - 1]))] if i > 0 else []
            near += [(float(g[j]), float(g[j + 1]))] if j < n - 1 else []
            if not far and edge and any(_fades(density, gamma, a, b) for a, b in near):
                notes.append(f"a underflows from {float(g[i])!r} to {float(g[j])!r}: no zero is read there")
            elif not far and j > i:
                flat.append((float(g[i]), float(g[j])))
            elif not far:
                spots.append((float(g[i]), "detected", 0.0, math.inf))
        elif v[i] == 0.0 or (not edge and v[i - 1] > v[i] < v[j + 1] and not (tail[i - 1] and tail[j + 1])):
            x, blur = (float(g[i]), 0.0) if v[i] == 0.0 else _locate(density, gamma, float(g[i - 1]), float(g[j + 1]))
            if not any(float(g[i - 1]) < t < float(g[j + 1]) for t in decl):
                spots.append((x, "detected", blur, float(min(v[i - 1], v[j + 1]))))
        i = j + 1
    spots.sort()

    marks = sorted({t for t in (lo, hi) if math.isfinite(t)} | {s[0] for s in spots} | {t for f in flat for t in f})
    points = []
    for x, src, blur, ref in spots:
        left = [x - t for t in marks if t < x]
        right = [t - x for t in marks if t > x]
        rl, rr = min(left + [1.0]), min(right + [1.0])
        sl, sr = (_side(lambda t: _a_values(density, gamma, t), x, sg, r, blur) for sg, r in ((-1.0, rl), (1.0, rr)))
        a0 = _value_at(density, gamma, x)
        if src == "detected" and a0 != 0.0:                    # a positive minimum: flat slopes, or no slope and a0 not small
            read = [s for s in (sl, sr) if s is not None]
            if not any(s.exponent > _ZERO_SLOPE for s in read) and (read or a0 is None or a0 > 2.0 ** -20 * ref):
                continue
        status, text = _statement(x, sl, sr, _positive(density, gamma, x, a0, (sl, sr), blur))
        points.append(HamzaPoint(x, src, sl, sr, status, text, a0))
    for a, b in flat:
        points.append(HamzaPoint(a, "detected", None, None, "not isolated",
                                 f"a evaluates to 0 at the points of the grid from {a!r} to {b!r} and between them (an interval "
                                 "where a = 0, or an underflow): no exponent; the criterion asks nothing where a = 0", 0.0))
    points.sort(key=lambda p: p.x)
    return HamzaReport((lo, hi), tuple(points), tuple(notes))


# ======================================================================================================================
# First-order forward differentiation on arrays
# ======================================================================================================================
class _Tie(Exception):
    """A branch decided at a tie of a quantity that depends on the inputs (internal)."""


def _term(fx, x):
    """The term fx·∂x of a chain rule: none when x does not depend on the inputs, whatever fx (internal)."""
    return np.where(x.dep, fx * x.g, 0.0)


class _Dual:
    """Values (N,), gradients (d, N) and dependencies (N,) at N points, through the operators and the ufuncs (internal).
    The derivatives are those of the engine (:mod:`_rules`). An operand that does not depend on the inputs adds no term
    to a chain rule, even where its partial derivative overflows; a product by an exact zero (a constant 0, or a result
    that is 0 by an exact rule, never by an underflow) depends on nothing. ``z``: the value is an exact zero; ``nn``, ``np_``:
    the value is ≥ 0, ≤ 0 near the point (by continuity where it is not 0, by structure at 0), used only at the cut of
    arctan2. A comparison is refused on arrays (the caller then goes point by point); at one point it gives a bool, and a
    tie of a quantity that depends on the inputs raises :class:`_Tie`: the branch is decided at an interface."""

    __slots__ = ("v", "g", "dep", "z", "nn", "np_")
    __array_priority__ = 1000.0
    __hash__ = None

    def __init__(self, v, g, dep, z=None, nn=None, np_=None):
        self.v, self.g, self.dep = v, g, dep
        f = np.zeros(np.shape(v), dtype=bool)
        self.z = f if z is None else z
        self.nn = (v > 0.0) | (f if nn is None else nn)
        self.np_ = (v < 0.0) | (f if np_ is None else np_)

    def _lift(self, o):
        if isinstance(o, _Dual):
            return o
        o = np.asarray(_no_complex(o, "an operand of the function"), dtype=float)
        if o.shape not in ((), self.v.shape):
            raise TypeError("operand of another shape")
        v = np.broadcast_to(o, self.v.shape)
        zero = v == 0.0
        return _Dual(v, np.zeros_like(self.g), np.zeros(self.v.shape, dtype=bool), zero, zero, zero)

    def __add__(self, o):
        o = self._lift(o)
        return _Dual(self.v + o.v, self.g + o.g, self.dep | o.dep, self.z & o.z, self.nn & o.nn, self.np_ & o.np_)

    __radd__ = __add__

    def __neg__(self):
        return _Dual(-self.v, -self.g, self.dep, self.z, self.np_, self.nn)

    def __pos__(self):
        return self

    def __sub__(self, o):
        o = self._lift(o)
        return _Dual(self.v - o.v, self.g - o.g, self.dep | o.dep, self.z & o.z, self.nn & o.np_, self.np_ & o.nn)

    def __rsub__(self, o):
        return self._lift(o) - self

    def _sign_product(self, o):
        if o is self:
            return np.ones(self.v.shape, dtype=bool), self.z
        return (self.nn & o.nn) | (self.np_ & o.np_), (self.nn & o.np_) | (self.np_ & o.nn)

    def __mul__(self, o):
        o = self._lift(o)
        zero_a, zero_o = ~self.dep & self.z, ~o.dep & o.z
        nn, np_ = self._sign_product(o)
        return _Dual(self.v * o.v, _term(o.v, self) + _term(self.v, o), (self.dep & ~zero_o) | (o.dep & ~zero_a),
                     self.z | o.z, nn, np_)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        f, fx, fy = _rules.div(self.v, o.v)[:3]
        nn, np_ = self._sign_product(o)
        return _Dual(f, _term(fx, self) + _term(fy, o), self.dep | o.dep, self.z & (o.v != 0.0), nn, np_)

    def __rtruediv__(self, o):
        return self._lift(o) / self

    def __pow__(self, o):
        if isinstance(o, _Dual):
            x = np.where(self.v > 0.0, self.v, np.nan)         # y x^(y − 1): x^y may underflow before its derivative
            return _Dual(self.v ** o.v, _term(o.v * x ** (o.v - 1.0), self) + _term(x ** o.v * np.log(x), o),
                         self.dep | o.dep, None, np.ones(self.v.shape, dtype=bool))
        if np.ndim(o) != 0:
            raise TypeError("an exponent must be a number")
        p = float(_no_complex(o, "an exponent of the function"))
        f, f1, f2 = _rules.pow_number(self.v, p)
        if p != 0.0 and p != 1.0 and np.any(self.v[np.abs(f1) <= max(abs(p), 1.0) * _rules.UNARY_BOUND]):
            # x^(p − 1) may be zero or subnormal at x ≠ 0 where p·x^(p − 1) is not
            f1 = _rules.pow_number_scaled(self.v, p, original=(f, f1, np.ones_like(f2)))[1]     # (f″ is not used)
        even, odd = p == math.floor(p) and p % 2 == 0, p == math.floor(p) and p % 2 == 1
        nn = np.full(self.v.shape, even) | self.nn
        np_ = self.np_ & odd
        return _Dual(np.asarray(f), _term(f1, self), self.dep, self.z & (p > 0), nn, np_)

    def __rpow__(self, o):
        return self._lift(o) ** self

    def __abs__(self):
        return self._unary("abs")

    def _unary(self, name):
        one = np.ones(self.v.shape, dtype=bool)
        if name == "abs":
            return _Dual(np.abs(self.v), _term(np.where(self.v == 0.0, np.nan, np.sign(self.v)), self), self.dep, self.z,
                         one)
        f, f1, _ = _rules.UNARY[name][0](self.v)
        if name in _ODD:                                       # f(0) = 0, increasing: the sign is kept
            if name in _NEAR_ZERO:                             # … only near 0 for sin and tan
                at0 = self.v == 0.0
                return _Dual(f, _term(f1, self), self.dep, self.z, self.nn & at0, self.np_ & at0)
            return _Dual(f, _term(f1, self), self.dep, self.z, self.nn, self.np_)
        if name in _NONNEG:
            return _Dual(f, _term(f1, self), self.dep, self.z & (name == "sqrt"), one)
        return _Dual(f, _term(f1, self), self.dep)

    def _compare(self, o, op):
        if self.v.shape != (1,):
            raise TypeError("a comparison: point by point")
        o = self._lift(o)
        if self.v[0] == o.v[0] and (self.dep[0] or o.dep[0]):
            raise _Tie
        return bool(op(self.v[0], o.v[0]))

    def __lt__(self, o):
        return self._compare(o, lambda a, b: a < b)

    def __le__(self, o):
        return self._compare(o, lambda a, b: a <= b)

    def __gt__(self, o):
        return self._compare(o, lambda a, b: a > b)

    def __ge__(self, o):
        return self._compare(o, lambda a, b: a >= b)

    def __eq__(self, o):
        return self._compare(o, lambda a, b: a == b)

    def __ne__(self, o):
        return self._compare(o, lambda a, b: a != b)

    def __bool__(self):
        return self._compare(0.0, lambda a, b: a != b)

    def _refuse(self, *a):
        raise TypeError("float() of a dual number")

    __float__ = _refuse

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if len(inputs) == 1:
            if ufunc in (np.negative, np.positive):
                return -self if ufunc is np.negative else self
            if ufunc is np.square:
                return self * self
            if ufunc is np.reciprocal:
                return 1.0 / self
            name = _UFUNC.get(ufunc)
            return NotImplemented if name is None else self._unary(name)
        if len(inputs) != 2:
            return NotImplemented
        if ufunc in (np.power, np.float_power) and not isinstance(inputs[1], _Dual):
            return self ** inputs[1]
        a, b = (self._lift(t) for t in inputs)
        if ufunc in _BINARY:
            return _BINARY[ufunc](a, b)
        if ufunc in _COMPARE:
            return a._compare(b, _COMPARE[ufunc])
        if ufunc in (np.arctan2, np.hypot):
            f, fa, fb = (_rules.atan2 if ufunc is np.arctan2 else _rules.hypot)(a.v, b.v)[:3]
            d = _term(fa, a) + _term(fb, b)
            if ufunc is np.hypot:
                return _Dual(f, d, a.dep | b.dep, a.z & b.z, np.ones(f.shape, dtype=bool))
            neg = np.signbit(a.v)                              # the cut: y = ±0, x < 0, y may change side
            one_side = (a.nn & ~neg) | (a.np_ & neg)
            d = np.where((a.v == 0.0) & (b.v < 0.0) & a.dep & ~one_side, np.nan, d)
            return _Dual(f, d, a.dep | b.dep)
        if ufunc in (np.maximum, np.minimum, np.fmax, np.fmin):
            big = ufunc in (np.maximum, np.fmax)
            first = a.v > b.v if big else a.v < b.v
            second = b.v > a.v if big else b.v < a.v
            g = np.where(first, a.g, b.g)
            tie = (a.v == b.v) & np.any(a.g != b.g, axis=0)    # no derivative at a tie of two different slopes
            dep = np.where(first, a.dep, np.where(second, b.dep, a.dep | b.dep))
            z = np.where(first, a.z, np.where(second, b.z, a.z & b.z))
            nn, np_ = ((a.nn | b.nn), (a.np_ & b.np_)) if big else ((a.nn & b.nn), (a.np_ | b.np_))
            return _Dual(ufunc(a.v, b.v), np.where(tie, np.nan, g), dep, z, nn, np_)
        return NotImplemented


_BINARY = {np.add: lambda a, b: a + b, np.subtract: lambda a, b: a - b, np.multiply: lambda a, b: a * b,
           np.divide: lambda a, b: a / b, np.power: lambda a, b: a ** b, np.float_power: lambda a, b: a ** b}
_COMPARE = {np.less: lambda a, b: a < b, np.less_equal: lambda a, b: a <= b, np.greater: lambda a, b: a > b,
            np.greater_equal: lambda a, b: a >= b, np.equal: lambda a, b: a == b, np.not_equal: lambda a, b: a != b}
_ODD = frozenset(("sin", "tan", "sinh", "tanh", "atan", "asinh", "asin", "atanh", "expm1", "log1p", "erf"))
_NEAR_ZERO = frozenset(("sin", "tan"))               # increasing near 0 only: the sign is kept where the argument is 0
_NONNEG = frozenset(("sqrt", "exp", "cosh"))


class _Function:
    """A function u as a form receives it (internal): ``u(x)`` and ``u.grad(x)`` at points x of shape (d, N) ((N,) when
    d = 1) or at one point; what is computed at the nodes of the rule is kept. ``u(x)`` asks no derivative. The form
    receives copies, of the nodes (:meth:`show`) and of the values kept: it may write in them."""

    __slots__ = ("f", "d", "calls", "_kept", "_nodes", "_shown")

    def __init__(self, f, d, nodes, name="u"):
        if not callable(f):
            raise InputError(f"{name} must be a callable")

        def counted(*x):
            self.calls += 1
            return f(*x)

        self.f, self.d, self._nodes, self._kept, self.calls = counted, d, nodes, {}, 0
        self._shown = list(nodes)

    def show(self, k, x):
        """x: the copy of the nodes of the rule k that the form receives."""
        self._shown[k] = x

    def _at(self, x, compute):
        for k, n in enumerate(self._nodes):
            if x is n or x is self._shown[k] and x.tobytes() == n.tobytes():         # not if the form moved it
                if (k, compute) not in self._kept:
                    self._kept[k, compute] = getattr(self, compute)(np.atleast_2d(n))
                return self._kept[k, compute], False
        a = np.asarray(_no_complex(x, "the point"), dtype=float)
        one = a.ndim == 0 if self.d == 1 else a.ndim == 1
        X = a.reshape(self.d, 1) if one else a.reshape(self.d, -1)
        return getattr(self, compute)(X), one

    def _values(self, X):
        return _s()._eval_points(self.f, X, "the function")

    def _dual(self, X):
        """f on dual numbers at the points X (d, N): a :class:`_Dual`, or None when f is not written for them (internal)."""
        from ._form_dual import _FormDual, _PowerRefusal

        d, N = X.shape
        complex_ = False
        try:
            with np.errstate(all="ignore"):
                r = self.f(*[_FormDual(X[i], np.repeat(np.eye(d)[:, i:i + 1], N, axis=1), np.ones(N, dtype=bool))
                             for i in range(d)])
                if not isinstance(r, _Dual):
                    complex_ = _has_complex(r)
                    r = None if complex_ else _Dual(np.broadcast_to(np.asarray(r, dtype=float), (N,)),
                                                    np.zeros((d, N)), np.zeros(N, dtype=bool))
        except _PowerRefusal as refusal:
            raise refusal.error from None
        except _Tie:
            x = tuple(float(t) for t in X[:, 0])
            raise NonDifferentiableError(f"the function is not shown differentiable at {x!r}: a branch is decided there at "
                                         "a tie of a quantity that depends on the point (as x if x >= 0 else -x at 0), and "
                                         "a branch cannot be differentiated across its interface; write it with np.abs or "
                                         "np.maximum, or move the point") from None
        except Warning:
            raise
        except Exception:  # noqa: BLE001 — not written for dual numbers
            return None
        if complex_:
            _no_complex(1j, "the function")
        return r if r.v.shape == (N,) and r.g.shape == (d, N) else None

    def _checked(self, r, X):
        """The gradients of r, refused where the chain rule met an infinite or undefined derivative (internal)."""
        ok = np.isfinite(r.v) & np.all(np.isfinite(r.g), axis=0)
        if np.all(ok):
            return r.g
        x = tuple(float(t) for t in X[:, np.flatnonzero(~ok)[0]])  # 0·∞ in the chain rule: the engine says why, or
        try:                                                          # the first order does not tell √(x²) from √(x⁴)
            _s()._grad(self.f, x, "the function")
        except DomainError as e:
            if not getattr(e, "_null_jet", False):     # a null jet (√(x⁴) at 0): our message, with its advice
                raise
        except Warning:
            raise
        except Exception:  # noqa: BLE001 — the engine cannot run this function (maximum…): our message
            pass
        raise NonDifferentiableError(f"the function is not shown differentiable at {x!r}: the chain rule meets an infinite "
                                     "or undefined derivative there, as for the square root of x² (a corner) and of x⁴ "
                                     "(smooth) at 0; if the function is smooth, write it without this step (x² for the "
                                     "square root of x⁴)")

    def _gradients(self, X):
        """On arrays of dual numbers; point by point where the function compares (a tie of a quantity that depends on
        the point is refused); with the engine of layer 1 only where dual numbers cannot run (``float``, ``math``)."""
        d, N = X.shape
        r = self._dual(X)
        if r is not None:
            return self._checked(r, X)
        g = np.empty((d, N))
        for k in range(N):
            x = X[:, k:k + 1]
            r = self._dual(x) if N > 1 else None
            g[:, k] = (self._checked(r, x)[:, 0] if r is not None
                       else _s()._grad(self.f, tuple(float(t) for t in x[:, 0]), "the function")[1])
        return g

    def __call__(self, x):
        v, one = self._at(x, "_values")
        return float(v[0]) if one else v.copy()

    def grad(self, x):
        g, one = self._at(x, "_gradients")
        if self.d == 1:
            return float(g[0, 0]) if one else g[0].copy()
        return g[:, 0] if one else g.copy("K")


class _Difference:
    """u − v, from the values of u and v (internal)."""

    __slots__ = ("u", "v")

    def __init__(self, u, v):
        self.u, self.v = u, v

    @property
    def calls(self):
        return self.u.calls + self.v.calls

    def show(self, k, x):
        self.u.show(k, x)
        self.v.show(k, x)

    def __call__(self, x):
        return self.u(x) - self.v(x)

    def grad(self, x):
        return self.u.grad(x) - self.v.grad(x)


# ======================================================================================================================
# Measures
# ======================================================================================================================
class Measure:
    """A law given by its parts, for :class:`FormEvaluation`: a finite sum (``+``) of weighted atoms
    (:meth:`Measure.atoms`), of densities on a bounded box, possibly carried by a curve or a surface
    (:meth:`Measure.density`), and of laws of the library (:meth:`Measure.law`)."""

    __slots__ = ("_parts", "_d")

    def __init__(self):
        raise TypeError("a Measure is built by Measure.atoms, Measure.density or Measure.law")

    @classmethod
    def _of(cls, parts, d):
        self = object.__new__(cls)
        self._parts, self._d = tuple(parts), d
        return self

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        return self._d

    def __repr__(self) -> str:
        return f"Measure({' + '.join(p[0] for p in self._parts)}, dim={self._d})"

    def __add__(self, other):
        if not isinstance(other, Measure):
            return NotImplemented
        if other._d != self._d:
            raise InputError(f"two measures of dimensions {self._d} and {other._d} cannot be added")
        return Measure._of(self._parts + other._parts, self._d)

    @classmethod
    def atoms(cls, points, weights, *, remainder=0.0) -> Measure:
        """Σ wₖ δ at ``points`` (numbers, or sequences of d numbers). ``remainder``: the mass of the atoms left out of an
        infinite sum, or a bound of it, declared; it is reported, not integrated (the values are those of the part
        kept)."""
        with _scope.quiet():
            return cls._atoms_impl(points, weights, remainder=remainder)

    @classmethod
    def _atoms_impl(cls, points, weights, *, remainder=0.0) -> Measure:
        st = _s()
        ps, ws = st._seq(points), st._seq(weights)
        if ps is None or ws is None or not ps or len(ps) != len(ws):
            raise InputError("atoms needs as many weights as points")
        rows = []
        for p in ps:
            c = st._seq(p)
            rows.append([st._number(t, "a coordinate") for t in ([p] if c is None else c)])
        d = len(rows[0])
        if d == 0 or any(len(r) != d for r in rows):
            raise InputError("the atoms must have the same number of coordinates")
        w = np.array([st._number(t, "a weight") for t in ws])
        if np.any(w <= 0.0):
            raise InputError("the weights must be positive")
        r = st._number(remainder, "remainder")
        if r < 0.0:
            raise InputError("remainder must be a mass (≥ 0)")
        return cls._of([("atoms", np.array(rows).T, w, r)], d)

    @classmethod
    def density(cls, density, support, *, weight=1.0, breaks=None, path=None) -> Measure:
        """``weight`` · density(t) dt on a bounded box ``support`` ((low, high), or a sequence of pairs), carried by
        ``path``: t ↦ the point (a number or a sequence of d numbers; the identity by default), so that a curve, a surface
        or a part of the space cut along the kinks of the functions can be given. ``density`` and ``path`` take one
        argument per pair, arrays included (a path that returns an array returns the shape (d, N); a tuple may mix arrays
        and numbers). ``breaks``: the ends of the panels of the rule (one increasing sequence from
        low to high, or one per pair)."""
        with _scope.quiet():
            return cls._density_impl(density, support, weight=weight, breaks=breaks, path=path)

    @classmethod
    def _density_impl(cls, density, support, *, weight=1.0, breaks=None, path=None) -> Measure:
        st = _s()
        if not callable(density) or (path is not None and not callable(path)):
            raise InputError("density and path must be callables")
        seq = st._seq(support)
        if seq is None or len(seq) == 0:
            raise InputError("support must be a pair (low, high) or a sequence of pairs")
        single = st._seq(seq[0]) is None
        box = [seq] if single else [st._seq(s) for s in seq]
        ends = []
        for b in box:
            if b is None or len(b) != 2:
                raise InputError("support must be a pair (low, high) or a sequence of pairs")
            lo, hi = (st._number(t, "support") for t in b)
            if not lo < hi:
                raise InputError("support must satisfy low < high")
            ends.append((lo, hi))
        if breaks is None:
            cuts = [list(e) for e in ends]
        else:
            cuts = [breaks] if single else st._seq(breaks)
            if cuts is None or len(cuts) != len(ends):
                raise InputError("breaks must give one sequence per pair of the support")
            out = []
            for c, (lo, hi) in zip(cuts, ends):
                c = st._seq(c)
                c = None if c is None else [st._number(t, "a break") for t in c]
                if c is None or len(c) < 2 or c[0] != lo or c[-1] != hi or not all(a < b for a, b in zip(c, c[1:])):
                    raise InputError("breaks must increase from low to high")
                out.append(c)
            cuts = out
        w = st._number(weight, "weight")
        if not w > 0.0:
            raise InputError("the weight must be positive")
        part = ("density", density, tuple(tuple(c) for c in cuts), w, path)
        if path is None:
            return cls._of([part], len(ends))
        mid = np.array([[0.5 * (c[0] + c[1])] for c in cuts])
        return cls._of([part], _path_points(path, mid).shape[0])

    @classmethod
    def law(cls, law, *, weight=1.0) -> Measure:
        """``weight`` times a law with a quadrature rule: a :class:`errorcalculus.limits.Law`, or the law of a structure of
        dimension 1 or of a product."""
        with _scope.quiet():
            return cls._law_impl(law, weight=weight)

    @classmethod
    def _law_impl(cls, law, *, weight=1.0) -> Measure:
        from . import limits as _lim
        st = _s()
        w = st._number(weight, "weight")
        if not w > 0.0:
            raise InputError("the weight must be positive")
        if isinstance(law, st.ProductStructure):
            laws = tuple(f.law for f in law.factors)
        elif isinstance(law, st.ErrorStructure) and law.dim == 1:
            laws = (law.law,)
        elif isinstance(law, _lim.Law):
            laws = (law,)
        else:
            raise InputError("law must be a Law of limits, a structure of dimension 1 or a product of them")
        return cls._of([("law", laws, w)], sum(L.dim for L in laws))

    def _rule(self, n):
        """Nodes (d, N) and weights (N,) with n nodes per panel or coordinate, and the reason not to trust the rule of a
        law, or None (its weights are renormalised: its own mass does not show in their sum) (internal)."""
        X, W, bad = [], [], None
        for p in self._parts:
            if p[0] == "atoms":
                X.append(p[1])
                W.append(p[2])
                continue
            if p[0] == "law":
                rules = []
                for L in p[1]:
                    if L._kind == "density":
                        x, w, why = _s()._law_rule(L._coords[0][1][0], n)
                        rules.append((x[None, :], w))
                        bad = bad or why
                    else:
                        rules.append(L._package_nodes(n))
            else:
                t, w = np.polynomial.legendre.leggauss(n)
                rules = [(np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * t for a, b in zip(c, c[1:])])[None, :],
                          np.concatenate([0.5 * (b - a) * w for a, b in zip(c, c[1:])])) for c in p[2]]
            if math.prod(len(w) for _, w in rules) > 2_000_000:
                raise InputError("more than 2 000 000 nodes in a tensor rule: lower quadrature")
            idx = np.meshgrid(*[np.arange(len(w)) for _, w in rules], indexing="ij")
            T = np.concatenate([x[:, i.ravel()] for (x, _), i in zip(rules, idx)])
            w = np.prod([w[i.ravel()] for (_, w), i in zip(rules, idx)], axis=0)
            if p[0] == "law":
                X.append(T)
                W.append(p[2] * w)
                continue
            q = _s()._eval_points(p[1], T, "density")
            if not np.all(np.isfinite(q) & (q >= 0.0)):
                raise StructureError("a density of the measure must be finite and nonnegative at the nodes")
            X.append(T if p[4] is None else _path_points(p[4], T))
            W.append(p[3] * w * q)
        return np.concatenate(X, axis=1), np.concatenate(W), bad

    @property
    def _remainder(self):
        return math.fsum(p[3] for p in self._parts if p[0] == "atoms")

    @property
    def _has_density_law(self):
        return any(p[0] == "law" and any(L._kind == "density" for L in p[1]) for p in self._parts)


def _path_points(path, T):
    """The points path(*t) as an array (d, N) (internal)."""
    N = T.shape[1]
    try:
        r = path(*T)
        rows = list(r) if isinstance(r, (list, tuple)) or (isinstance(r, np.ndarray) and r.ndim == 2) else [r]
        X = None if _has_complex(rows) else np.stack([np.broadcast_to(np.asarray(c, dtype=float), (N,)) for c in rows])
    except (TypeError, ValueError) as exc:
        raise InputError("path must give a point from arrays of parameters: a number, a tuple of d arrays (N,) or numbers, or "
                         "an array (d, N)") from exc
    if X is None:
        _no_complex(rows, "path")
    if not np.all(np.isfinite(X)):
        raise InputError("path must give finite points")
    return X


# ======================================================================================================================
# Forms along a sequence
# ======================================================================================================================
@dataclass(frozen=True)
class WitnessTable:
    """The result of :meth:`FormEvaluation.along`: ``ns``; ``norms`` ‖uₙ‖ and ``energies`` ℰ[uₙ]; ``pairs`` (n, m),
    ``difference_norms`` ‖uₙ − u_m‖ and ``difference_energies`` ℰ[uₙ − u_m] (all
    :class:`~errorcalculus.structures.Integral` objects); ``bounds``, the analytic bound of ℰ[uₙ − u_m] given by the user
    (None without one); ``windows``, for each tail n ≥ n₀ the triple (n₀, largest ‖uₙ − u_m‖, largest ℰ[uₙ − u_m]) over the
    pairs computed; ``name``, ``core``, ``quadrature``; ``remainder``, the mass left out of the law, as declared. The
    ``evaluations`` of a quantity count the new calls of the functions (their values at the nodes are kept)."""

    ns: tuple
    norms: tuple
    energies: tuple
    pairs: tuple
    difference_norms: tuple
    difference_energies: tuple
    bounds: tuple | None
    windows: tuple
    name: str
    core: str
    quadrature: int
    remainder: float = 0.0

    def table(self) -> str:
        """The values, the status of their quadrature, the tail windows, and what they do not show."""
        lines = [f"{self.name}; core: {self.core}; {self.quadrature} nodes per panel or coordinate, checked with "
                 f"{max(self.quadrature // 2, 1)}",
                 f"{'n':>8} {'norm':>16} {'energy':>16}  quadrature (norm, energy)"]
        if self.remainder > 0.0:
            lines.insert(1, f"atoms of total mass {self.remainder:.3g} are left out, as declared: the values are those of the "
                            "part kept")
        for n, a, e in zip(self.ns, self.norms, self.energies):
            lines.append(f"{n:>8} {a.value:>16.10g} {e.value:>16.10g}  {a.status}, {e.status}")
        lines.append(f"{'n':>8} {'m':>8} {'norm of diff.':>16} {'energy of diff.':>16}"
                     + (f" {'bound':>12}" if self.bounds else "") + "  quadrature (norm, energy)")
        for k, ((n, m), a, e) in enumerate(zip(self.pairs, self.difference_norms, self.difference_energies)):
            lines.append(f"{n:>8} {m:>8} {a.value:>16.10g} {e.value:>16.10g}"
                         + (f" {self.bounds[k]:>12.6g}" if self.bounds else "") + f"  {a.status}, {e.status}")
        for n0, a, e in self.windows:
            ks = [k for k, (n, _) in enumerate(self.pairs) if n >= n0]
            said = [f"largest {nm} {t:.6g}" + ("" if all(I[k].status == "checked" for k in ks) else " (not established)")
                    for nm, t, I in (("norm", a, self.difference_norms), ("energy", e, self.difference_energies))]
            lines.append(f"pairs with n ≥ {n0}: {', '.join(said)}")
        lines.append("the pattern of a form that does not close: norms → 0, energies of the differences → 0 (over all far "
                     "pairs), energies not → 0; finitely many values do not show a limit, and another sequence may behave "
                     "otherwise")
        return "\n".join(lines)


class FormEvaluation:
    """Norms and energies of a **declared** quadratic form ℰ(u, v) = ½ E[Γ[u, v]] by quadrature against its own law (the
    measure is not replaced by another one: a form with pointwise derivatives is in general not defined on the L² of a
    discretised law).

    - ``law``: a :class:`Measure` (atoms, densities, curves, laws of the library) of mass 1;
    - ``form``: ``form(u, v, x)`` gives Γ[u, v] at the points x, an array (N,) in dimension 1 and (d, N) otherwise; u and v
      are called there as ``u(x)`` and ``u.grad(x)`` (the derivative (N,), or the gradient (d, N)), also at another point
      (``u.grad(0.0)``: a form that is not local). Γ is symmetric and bilinear, by declaration;
    - ``core``: the functions on which the form is declared, in words (required: the same formula on two cores may give two
      different closures);
    - ``quadrature``: nodes per panel of the densities and per coordinate of the laws (at least 4 for a structure or a law
      given by a density), checked with half of them.

    The functions take d positional arguments and are written with the functions of errorcalculus (or NumPy ufuncs). A
    function whose chain rule meets an infinite or undefined derivative at a node is refused
    (:class:`~errorcalculus.NonDifferentiableError`), even if it is smooth: write x², not the square root of x⁴. At the
    cut of arctan2 (first argument 0, second negative), the side follows the sign of the first argument, known by
    structure only (squares, absolute values, odd increasing functions of an argument of known sign; sin and tan only
    where their argument is 0): sin a − sin b has no known sign, write it −2 cos((a + b)/2) sin((b − a)/2)."""

    __slots__ = ("_law", "_form", "_core", "_n", "_name", "_rules", "_bad")

    def __init__(self, law, form, *, core, quadrature, name=None):
        with _scope.quiet():
            return self._init_impl(law, form, core=core, quadrature=quadrature, name=name)

    def _init_impl(self, law, form, *, core, quadrature, name=None):
        if not isinstance(law, Measure):
            raise InputError("law must be a Measure (Measure.law for a law of the library)")
        if not callable(form):
            raise InputError("form must be a callable form(u, v, x)")
        if not isinstance(core, str) or not core.strip():
            raise InputError("core must say, in words, on which functions the form is declared")
        if isinstance(quadrature, bool) or not isinstance(quadrature, numbers.Integral) or quadrature < 2:
            raise InputError("quadrature must be an integer of at least 2")
        n = int(quadrature)
        if n < 4 and law._has_density_law:
            raise InputError("quadrature must be at least 4 with a structure or a law given by a density (checked with half)")
        self._law, self._form, self._core, self._n = law, form, core, n
        self._name = _s()._name_arg(name, "form")
        rules, self._bad = [], None
        for k in (n, max(n // 2, 1)):
            X, W, bad = law._rule(k)
            rules.append((X[0] if law.dim == 1 else X, W))
            self._bad = self._bad or bad
        self._rules = tuple(rules)
        mass, r = math.fsum(rules[0][1]), law._remainder
        if not -_MASS_TOL - r <= mass - 1.0 <= _MASS_TOL:       # a mass left out explains a deficit, not an excess
            raise StructureError(f"the parts of the law have the total mass {mass!r}, not 1"
                                 + (f" (at most {r:.3g} is declared left out)" if r > 0.0 else ""))

    def __repr__(self) -> str:
        return f"FormEvaluation({self._name}, dim={self._law.dim}, core={self._core!r}, quadrature={self._n})"

    @property
    def core(self) -> str:
        """The core of the form, as declared."""
        return self._core

    @property
    def measure(self) -> Measure:
        """The law of the form."""
        return self._law

    def _function(self, u, name="u"):
        return _Function(u, self._law.dim, [x for x, _ in self._rules], name)

    def _int(self, values, calls, what):
        method = f"{self._n} nodes per panel or coordinate, checked with {max(self._n // 2, 1)}"
        I = _s()._integral(values[0], self._rules[0][1], values[1], self._rules[1][1], method, calls, what,
                            bad=self._bad)
        r = self._law._remainder
        if r > 0.0:
            msg = f"atoms of total mass {r:.3g} are left out, as declared"
            I = type(I)(I.value, I.error, I.method, I.evaluations, I.status, "; ".join(t for t in (I.message, msg) if t))
        return I

    def _norm(self, u):
        calls, vals = u.calls, []
        for x, _ in self._rules:
            vals.append(np.broadcast_to(np.asarray(u(x), dtype=float), (self._size(x),)))
        big = max(float(np.max(np.abs(v))) for v in vals)
        if big == 0.0 or not math.isfinite(big):
            big = 1.0
        I = self._int([(v / big) ** 2 for v in vals], u.calls - calls, "norm")
        r = math.sqrt(max(I.value, 0.0))
        err = None if I.error is None else big * (I.error / (2.0 * r) if r > 0.0 else math.sqrt(I.error))
        return type(I)(big * r, err, I.method, I.evaluations, I.status, I.message)

    def _size(self, x):
        return x.shape[-1]

    def _energy(self, u, v):
        def count():
            return u.calls + (v.calls if v is not u else 0)

        calls, vals = count(), []
        for k, (nodes, _) in enumerate(self._rules):
            x = nodes.copy("K")                            # a copy: the form may write in its argument
            u.show(k, x)
            v.show(k, x)
            with np.errstate(all="ignore"):
                g = np.asarray(_no_complex(self._form(u, v, x), "form"), dtype=float)
            if g.shape not in ((), (self._size(x),)):
                raise InputError(f"form must return one number per point: an array of shape ({self._size(x)},), got "
                                 f"{g.shape}")
            vals.append(0.5 * np.broadcast_to(g, (self._size(x),)))
        return self._int(vals, count() - calls, "energy")

    def norm(self, u):
        """‖u‖ in L²(P), as an :class:`~errorcalculus.structures.Integral`."""
        with _scope.quiet():
            return self._norm_impl(u)

    def _norm_impl(self, u):
        return self._norm(self._function(u))

    def energy(self, u, v=None):
        """ℰ(u, v) = ½ E[Γ[u, v]] (ℰ[u] with v omitted), as an :class:`~errorcalculus.structures.Integral`."""
        with _scope.quiet():
            return self._energy_impl(u, v)

    def _energy_impl(self, u, v=None):
        f = self._function(u)
        return self._energy(f, f if v is None or v is u else self._function(v, "v"))

    def along(self, sequence, *, ns, pairs="far", bound=None) -> WitnessTable:
        """The norms and the energies along uₙ = ``sequence``(n), n in ``ns`` (increasing positive numbers), and those of
        the differences uₙ − u_m over the ``pairs``: "far" (m ≥ 2n, the default) or "all". Differences of consecutive
        terms alone say nothing of a Cauchy sequence: for the maximum M_N of N uniform variables with Γ[f] = ‖∇f‖²,
        ℰ[M_N − M_{N+1}] = 1/(N + 1) → 0 while ℰ[M_N − M_{2N}] = ½ for every N. ``bound``: an analytic bound of
        ℰ[uₙ − u_m], called as bound(n, m) and reported beside the values. The table draws no conclusion."""
        with _scope.quiet():
            return self._along_impl(sequence, ns=ns, pairs=pairs, bound=bound)

    def _along_impl(self, sequence, *, ns, pairs="far", bound=None) -> WitnessTable:
        st = _s()
        if not callable(sequence) or (bound is not None and not callable(bound)):
            raise InputError("sequence and bound must be callables")
        seq = st._seq(ns)
        if seq is None or len(seq) < 2:
            raise InputError("ns must be a sequence of at least two numbers")
        for t in seq:
            st._number(t, "n")
        if not seq[0] > 0 or not all(a < b for a, b in zip(seq, seq[1:])):
            raise InputError("ns must be positive and increasing")
        if not isinstance(pairs, str) or pairs not in ("far", "all"):
            raise InputError("pairs must be 'far' or 'all'")
        idx = [(i, j) for i in range(len(seq)) for j in range(i + 1, len(seq))
               if pairs == "all" or seq[j] >= _FAR * seq[i]]
        if not idx:
            raise InputError("ns has no far pair (m ≥ 2n): extend it, or ask pairs='all'")
        us = [self._function(sequence(n), f"sequence({n!r})") for n in seq]
        norms = tuple(self._norm(u) for u in us)
        energies = tuple(self._energy(u, u) for u in us)
        dn, de = [], []
        for i, j in idx:
            w = _Difference(us[i], us[j])
            dn.append(self._norm(w))
            de.append(self._energy(w, w))
        windows = []
        for i0 in sorted({i for i, _ in idx}):
            ks = [k for k, (i, _) in enumerate(idx) if i >= i0]
            windows.append((seq[i0], max(dn[k].value for k in ks), max(de[k].value for k in ks)))
        bs = None if bound is None else tuple(st._number(bound(seq[i], seq[j]), "bound(n, m)") for i, j in idx)
        return WitnessTable(tuple(seq), norms, energies, tuple((seq[i], seq[j]) for i, j in idx), tuple(dn), tuple(de), bs,
                            tuple(windows), self._name, self._core, self._n, self._law._remainder)

