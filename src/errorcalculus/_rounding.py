"""Running error analysis of a user function (private).

A :class:`Traced` number carries the floating-point value of an evaluation, a bound of its rounding error, and the
gradient with respect to d inputs with a bound of its rounding. An operation adds its own rounding to the variation of its
function, and of its derivative, over the interval of its argument: read at the ends of the interval and at 0 (the only
interior extremum of the functions of the table, periodic ones apart), from a Lipschitz constant for sin, cos, hypot and
arctan2. It goes through the arithmetic operators and the NumPy ufuncs, hence through the functions of errorcalculus. It
also records the inputs on which a
result depends, and whether a comparison took place: without one, the program is the same at every point, and so are
its dependencies. A comparison that the rounding may have changed leaves no bound (:func:`trace` gives None).

The bounds say how far a computed value may be from the value in exact arithmetic; they are used as margins (is this
residual explained by the rounding of this evaluation?), never to change a value. A function that cannot be traced
(``math.exp``, a wrapped function, ``float(x)``) gives None: the caller has its own fallback.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from . import _rules

U = 2.0 ** -53
TINY = 2.0 ** -1074
_FUNC = 8.0 * U             # rounding of an elementary function, relative to its value
_UFUNC = {getattr(np, n): k for n, k in (
    ("exp", "exp"), ("expm1", "expm1"), ("log", "log"), ("log1p", "log1p"), ("log2", "log2"), ("log10", "log10"),
    ("sqrt", "sqrt"), ("sin", "sin"), ("cos", "cos"), ("tan", "tan"), ("arcsin", "asin"), ("arccos", "acos"),
    ("arctan", "atan"), ("sinh", "sinh"), ("cosh", "cosh"), ("tanh", "tanh"), ("arcsinh", "asinh"),
    ("arccosh", "acosh"), ("arctanh", "atanh"), ("absolute", "abs"), ("fabs", "abs"))}
if _rules.ERF_UFUNCS:
    _UFUNC[_rules.ERF_UFUNCS[0]], _UFUNC[_rules.ERF_UFUNCS[1]] = "erf", "erfc"


class _Context:
    __slots__ = ("d", "compared", "unsure")

    def __init__(self, d):
        self.d, self.compared, self.unsure = d, False, False


def _const_error(c):
    """The rounding of a constant written by the user: 0 for a short dyadic number, u·abs(c) otherwise."""
    if abs(c) <= 2.0 ** 53 and (c * 1024.0) == math.floor(c * 1024.0):
        return 0.0
    return U * abs(c)


def _rest(p):
    """The rounding of p − 1: 0 when it is exact (internal)."""
    if 0.5 <= p <= 2.0 ** 53 or (p == math.floor(p) and abs(p) < 2.0 ** 53):
        return 0.0
    return U * abs(p - 1.0)


def _times(a, b):
    """a·b, 0 where b = 0 (an infinite derivative of a constant counts for 0) (internal)."""
    return np.where(b == 0.0, 0.0, a * b)


def _dpow(x, y, f):
    """The derivative y·x^(y − 1) of x^y = f: as this product where it is finite (x^y may underflow before a division by
    x), otherwise as (y·f)/x (x^(y − 1) may overflow before the product by y) (internal)."""
    d = y * np.power(x, y - 1.0)
    if np.ndim(d) == 0:
        return d if (np.isfinite(d) or not np.isfinite(f)) else (y * f) / x
    return np.where(np.isfinite(d) | ~np.isfinite(f), d, (y * f) / x)


def _pow_xy(x, y):
    """x ** y, its derivatives in x and in y (internal)."""
    f = np.power(x, y)
    return f, _dpow(x, y, f), f * np.log(x)


def _gap(f, g):
    """abs(f − g), ∞ when it is not a number (internal)."""
    v = abs(f - g)
    return v if v == v else math.inf


class Traced:
    """A traced number (internal): value ``v``, rounding bound ``e``, gradient ``g`` and its bound ``eg`` (arrays of
    length d; both None in a trace of values only, of dimension 0: the bound of a value does not depend on them),
    ``dep`` (the inputs it depends on)."""

    __slots__ = ("c", "v", "e", "g", "eg", "dep")
    __array_priority__ = 1000.0

    def __init__(self, c, v, e, g, eg, dep):
        self.c, self.v, self.e, self.g, self.eg, self.dep = c, float(v), float(e), g, eg, dep

    # --- rules --------------------------------------------------------------------------------------------------------
    def _lift(self, o):
        if isinstance(o, Traced):
            if o.c is not self.c:
                raise TypeError("two traces are mixed")
            return o
        if isinstance(o, np.ndarray) and o.ndim == 0:
            o = o.item()
        if isinstance(o, (bool, np.bool_)) or not isinstance(o, numbers.Real):
            raise TypeError("a traced number meets an operand that is not a real number")
        z = np.zeros(self.c.d) if self.c.d else None
        return Traced(self.c, float(o), _const_error(float(o)), z, z, frozenset())

    def _chain(self, v, ev, parts, rel, dep):
        """The value v, of propagated error ev, with parts = [(x, f_x, error of f_x), …]; rel: the rounding of v and of
        the derivatives, relative to them (internal)."""
        if self.g is None:
            return Traced(self.c, v, rel * abs(v) + TINY + ev, None, None, dep)
        g, eg = np.zeros(self.c.d), np.zeros(self.c.d)
        for x, fx, efx in parts:
            t = _times(fx, x.g)
            g = g + t
            eg = (eg + _times(abs(fx) + efx, x.eg) + _times(rel * abs(fx) + efx, np.abs(x.g)) + 2.0 * U * np.abs(t)
                  + np.where(x.g == 0.0, 0.0, TINY))                # the product fx·∂x may underflow
        if len(parts) > 1:
            eg = eg + 2.0 * U * np.abs(g)
        return Traced(self.c, v, rel * abs(v) + TINY + ev, g, eg, dep)

    def _one(self, rule, rel, under=1.0):
        """f(self) with rule(v) = (f, f′, f″) (internal). f′ computed in floating point may underflow: an absolute error
        4·2⁻¹⁰⁷⁴·under (under = max(1, |p|) for a power p)."""
        with np.errstate(all="ignore"):
            f, f1, f2 = (float(t) for t in rule(np.float64(self.v)))
            ev = ef1 = 0.0
            if self.e:
                ev, ef1 = abs(f1) * self.e, abs(f2) * self.e
                for w in (self.v + self.e, self.v - self.e) + ((0.0,) if 0.0 < abs(self.v) < self.e else ()):
                    h, h1, _ = (float(t) for t in rule(np.float64(w)))
                    ev, ef1 = max(ev, _gap(h, f)), max(ef1, _gap(h1, f1))
            return self._chain(f, ev, [(self, f1, ef1 + 4.0 * TINY * under)], rel, self.dep)

    def _two(self, o, rule, rel, under_b=1.0):
        """f(self, o) with rule(a, b) = (f, f_a, f_b, …) (internal); f_b computed in floating point may underflow: an
        absolute error 4·2⁻¹⁰⁷⁴·under_b, part of the error of f_b (it multiplies both |∂b| and its bound)."""
        a, b = self, o
        with np.errstate(all="ignore"):
            f, fa, fb = (float(t) for t in rule(np.float64(a.v), np.float64(b.v))[:3])
            ev = ea = eb = 0.0
            if a.e or b.e:
                for s in ((a.e, b.e), (a.e, -b.e), (-a.e, b.e), (-a.e, -b.e)):
                    h, ha, hb = (float(t) for t in rule(np.float64(a.v + s[0]), np.float64(b.v + s[1]))[:3])
                    ev, ea, eb = max(ev, _gap(h, f)), max(ea, _gap(ha, fa)), max(eb, _gap(hb, fb))
            ea, eb = ea + 4.0 * TINY * max(1.0, abs(b.v)), eb + 4.0 * TINY * under_b    # underflow of the derivatives
            return self._chain(f, ev, [(a, fa, ea), (b, fb, eb)], rel, a.dep | b.dep)

    def _polar(self, o, angle):
        """hypot(self, o) or arctan2(self, o): the derivatives of order k are at most 1/ρ^(k − 1), or 1/ρ^k for the angle, ρ
        the distance of the box of the arguments to 0 (internal)."""
        a, b, e = self, o, self.e + o.e
        with np.errstate(all="ignore"):
            f, fa, fb = (float(t) for t in (_rules.atan2 if angle else _rules.hypot)(np.float64(a.v), np.float64(b.v))[:3])
            ev = eg = 0.0
            if e:
                rho = float(np.hypot(max(abs(a.v) - a.e, 0.0), max(abs(b.v) - b.e, 0.0)))     # as on arrays
                ev = eg = e / rho if rho > 0.0 else math.inf
                if angle:
                    eg = ev / rho if rho > 0.0 else math.inf
                    if a.e and abs(a.v) <= a.e and b.v - b.e < 0.0:    # across the cut
                        ev = math.inf
                else:
                    ev, eg = e, min(eg, 2.0)
            return self._chain(f, ev, [(a, fa, eg), (b, fb, eg)], _FUNC, a.dep | b.dep)

    def _add(self, o, sign):
        o = self._lift(o)
        v = self.v + sign * o.v
        if self.g is None:
            return Traced(self.c, v, self.e + o.e + U * abs(v), None, None, self.dep | o.dep)
        g = self.g + sign * o.g
        return Traced(self.c, v, self.e + o.e + U * abs(v), g, self.eg + o.eg + U * np.abs(g), self.dep | o.dep)

    def __add__(self, o):
        return self._add(o, 1.0)

    __radd__ = __add__

    def __sub__(self, o):
        return self._add(o, -1.0)

    def __rsub__(self, o):
        return self._lift(o)._add(self, -1.0)

    def __mul__(self, o):
        o = self._lift(o)
        ev = abs(self.v) * o.e + abs(o.v) * self.e + self.e * o.e
        return self._chain(self.v * o.v, ev, [(self, o.v, o.e), (o, self.v, self.e)], U, self.dep | o.dep)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        out = self._two(o, _rules.div, 2.0 * U)
        if o.e >= abs(o.v):                                    # the divisor may be 0
            out.e = math.inf
        return out

    def __rtruediv__(self, o):
        return self._lift(o).__truediv__(self)

    def __neg__(self):
        return Traced(self.c, -self.v, self.e, None if self.g is None else -self.g, self.eg, self.dep)

    def __pos__(self):
        return self

    def __abs__(self):
        return self._unary("abs")

    def __pow__(self, o):
        if isinstance(o, Traced):
            # ∂_y = f·log x: a subnormal f has an absolute error 4·2⁻¹⁰⁷⁴·|log x|, part of the error of ∂_y
            under = 1.0 + max(1.0, abs(math.log(self.v))) if self.v > 0.0 else 1.0
            out = self._two(o, _pow_xy, _FUNC, under)
            if self.v > 0.0 and _rest(o.v) and self.g is not None:     # the rounding of y − 1 in y·x^(y − 1)
                with np.errstate(all="ignore"):
                    x = np.float64(self.v)
                    q = abs(float(_dpow(x, o.v, x ** o.v)) * math.log(self.v)) * _rest(o.v)
                out.eg = out.eg + _times(q, np.abs(self.g))
            return out
        p = self._lift(o)
        out = self._one(lambda v: _rules.pow_number(v, p.v), _FUNC, max(1.0, abs(p.v)))
        if self.v > 0.0 and (p.e or _rest(p.v)):
            lg = math.log(self.v)
            out.e += abs(out.v * lg) * p.e
            if self.g is None:
                return out
            with np.errstate(all="ignore"):                    # the exponent p, and the rounding of p − 1
                w = float(np.float64(self.v) ** (p.v - 1.0))
                q = w * (abs(1.0 + p.v * lg) * p.e + abs(p.v * lg) * _rest(p.v))
                out.eg = out.eg + _times(q, np.abs(self.g))
        return out

    def __rpow__(self, o):
        return self._lift(o).__pow__(self)

    def _unary(self, name):
        if name == "abs":
            s = math.copysign(1.0, self.v)
            if self.g is None:
                return Traced(self.c, abs(self.v), self.e, None, None, self.dep)
            eg = self.eg + 2.0 * np.abs(self.g) if abs(self.v) <= self.e else self.eg       # the sign may be the other one
            return Traced(self.c, abs(self.v), self.e, s * self.g, eg, self.dep)
        if name in ("sin", "cos"):
            f, f1, _ = (float(t) for t in _rules.UNARY[name][0](np.float64(self.v)))
            e = min(self.e, 2.0)
            return self._chain(f, e, [(self, f1, e)], _FUNC, self.dep)
        out = self._one(_rules.UNARY[name][0], _FUNC)
        if name == "tan" and self.e and (2.0 * self.e >= math.pi
                                         or math.cos(self.v + self.e) * math.cos(self.v - self.e) <= 0.0):
            out.e = math.inf                                   # a pole
        if name == "sqrt" and self.e:                          # √(v + e) − √v ≤ √e, also where v − e < 0
            out.e = min(out.e, math.sqrt(self.e) + _FUNC * out.v + TINY)
        return out

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if len(inputs) == 1:
            if ufunc is np.negative:
                return -self
            if ufunc is np.positive:
                return self
            if ufunc is np.square:
                return self * self
            if ufunc is np.reciprocal:
                return 1.0 / self
            name = _UFUNC.get(ufunc)
            return NotImplemented if name is None else self._unary(name)
        if len(inputs) != 2:
            return NotImplemented
        a, b = (self._lift(t) for t in inputs)
        if ufunc in _ARITHMETIC:
            return _ARITHMETIC[ufunc](a, b)
        if ufunc in (np.power, np.float_power):
            return a ** (inputs[1] if not isinstance(inputs[1], Traced) else b)
        if ufunc in (np.arctan2, np.hypot):
            return a._polar(b, ufunc is np.arctan2)
        if ufunc in (np.maximum, np.minimum, np.fmax, np.fmin):
            v = float(ufunc(a.v, b.v))
            pick = a if a.v == v else b
            if a.g is None:
                return Traced(self.c, v, max(a.e, b.e), None, None, a.dep | b.dep)
            eg = np.maximum(a.eg, b.eg) + np.abs(a.g - b.g) if abs(a.v - b.v) <= a.e + b.e else pick.eg
            return Traced(self.c, v, max(a.e, b.e), pick.g, eg, a.dep | b.dep)
        if ufunc in _COMPARE:
            return _COMPARE[ufunc](a, b)
        return NotImplemented

    # --- comparisons: by value, and recorded -------------------------------------------------------------------------
    def _cmp(self, o):
        self.c.compared = True
        w, e = (o.v, self.e + o.e) if isinstance(o, Traced) else (o, self.e)
        if e and not abs(self.v - w) > e:                      # the rounding may have changed the answer
            self.c.unsure = True
        return w

    def __lt__(self, o):
        return self.v < self._cmp(o)

    def __le__(self, o):
        return self.v <= self._cmp(o)

    def __gt__(self, o):
        return self.v > self._cmp(o)

    def __ge__(self, o):
        return self.v >= self._cmp(o)

    def __eq__(self, o):
        return self.v == self._cmp(o)

    def __ne__(self, o):
        return self.v != self._cmp(o)

    __hash__ = None

    def __bool__(self):
        self.c.compared = True
        if self.e and not abs(self.v) > self.e:
            self.c.unsure = True
        return self.v != 0.0


_ARITHMETIC = {np.add: lambda a, b: a + b, np.subtract: lambda a, b: a - b, np.multiply: lambda a, b: a * b,
               np.divide: lambda a, b: a / b}
_COMPARE = {np.less: lambda a, b: a < b, np.less_equal: lambda a, b: a <= b, np.greater: lambda a, b: a > b,
            np.greater_equal: lambda a, b: a >= b, np.equal: lambda a, b: a == b, np.not_equal: lambda a, b: a != b}


def inputs(x, e=None):
    """d traced inputs of values x, rounding bounds e (0 by default) and unit gradients (internal)."""
    d = len(x)
    c = _Context(d)
    I = np.eye(d)
    z = np.zeros(d)
    return [Traced(c, x[i], 0.0 if e is None else e[i], I[i], z, frozenset((i,))) for i in range(d)]


def trace_value(f, x):
    """(v, e): the value of f at the point x and the bound of its rounding, by :func:`trace` without gradients; None
    where :func:`trace` gives None (internal)."""
    c = _Context(0)
    out = trace(f, [Traced(c, float(t), 0.0, None, None, frozenset((i,))) for i, t in enumerate(x)], 1)
    return None if out is None else (out[0].v, out[0].e)


def _flat(r):
    """The entries of a nested sequence, in order."""
    if isinstance(r, (list, tuple)) or (isinstance(r, np.ndarray) and r.ndim > 0):
        out = []
        for t in r:
            out += _flat(t)
        return out
    return [r]


def trace(f, xs, n):
    """The n traced results of f(*xs), or None when f cannot be traced, when the rounding may have changed a comparison, or
    when a bound of a value is not finite (internal; the bounds of the gradients may be infinite). ``xs``: traced
    numbers."""
    try:
        with np.errstate(all="ignore"):
            out = _flat(f(*xs))
        if len(out) != n:
            return None
        out = [t if isinstance(t, Traced) else xs[0]._lift(t) for t in out]
        if xs[0].c.unsure or not all(math.isfinite(t.v) and math.isfinite(t.e) for t in out):
            return None
        return out
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — any failure of the user's code on a traced number: not traceable
        return None


class _Values:
    """Traced values on arrays (internal): the values ``v`` (N,) and their rounding bounds ``e``, by the rules of
    :class:`Traced` for the bound of a value (the same operations in the same order). A comparison, a truth value or a
    conversion raises TypeError: the caller then traces point by point."""

    __slots__ = ("v", "e")
    __array_priority__ = 1000.0
    __hash__ = None

    def __init__(self, v, e):
        self.v, self.e = v, e

    def _lift(self, o):
        if isinstance(o, _Values):
            return o
        if isinstance(o, np.ndarray) and o.ndim == 0:
            o = o.item()
        if isinstance(o, (bool, np.bool_)) or not isinstance(o, numbers.Real):
            raise TypeError("a traced value meets an operand that is not a real number")
        c = float(o)
        return _Values(np.full(self.v.shape, c), np.full(self.v.shape, _const_error(c)))

    @staticmethod
    def _out(v, ev, rel):
        return _Values(v, rel * np.abs(v) + TINY + ev)

    def _one(self, rule, rel):
        with np.errstate(all="ignore"):
            v, e = self.v, self.e
            f, f1, _ = rule(v)
            f, f1 = np.asarray(f, dtype=float), np.asarray(f1, dtype=float)
            on = e != 0.0
            ev = np.where(on, np.abs(f1) * e, 0.0)
            for w, use in ((v + e, on), (v - e, on), (np.zeros_like(v), on & (0.0 < np.abs(v)) & (np.abs(v) < e))):
                h = np.asarray(rule(w)[0], dtype=float)
                gap = np.abs(h - f)
                gap = np.where(gap == gap, gap, np.inf)
                ev = np.where(use, np.maximum(ev, gap), ev)
            return self._out(f, ev, rel)

    def _two(self, o, rule, rel):
        a, b = self, o
        with np.errstate(all="ignore"):
            f = np.asarray(rule(a.v, b.v)[0], dtype=float)
            on = (a.e != 0.0) | (b.e != 0.0)
            ev = np.zeros_like(f)
            for sa, sb in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
                h = np.asarray(rule(a.v + sa * a.e, b.v + sb * b.e)[0], dtype=float)
                gap = np.abs(h - f)
                gap = np.where(gap == gap, gap, np.inf)
                ev = np.where(on, np.maximum(ev, gap), ev)
            return self._out(f, ev, rel)

    def _polar(self, o, angle):
        a, b = self, o
        e = a.e + b.e
        with np.errstate(all="ignore"):
            f = np.asarray((_rules.atan2 if angle else _rules.hypot)(a.v, b.v)[0], dtype=float)
            rho = np.hypot(np.maximum(np.abs(a.v) - a.e, 0.0), np.maximum(np.abs(b.v) - b.e, 0.0))
            ev = np.where(rho > 0.0, e / np.where(rho > 0.0, rho, 1.0), np.inf)
            if angle:
                cut = (a.e != 0.0) & (np.abs(a.v) <= a.e) & (b.v - b.e < 0.0)
                ev = np.where(cut, np.inf, ev)
            else:
                ev = e
            ev = np.where(e != 0.0, ev, 0.0)
            return self._out(f, ev, _FUNC)

    def _add(self, o, sign):
        o = self._lift(o)
        v = self.v + sign * o.v
        return _Values(v, self.e + o.e + U * np.abs(v))

    def __add__(self, o):
        return self._add(o, 1.0)

    __radd__ = __add__

    def __sub__(self, o):
        return self._add(o, -1.0)

    def __rsub__(self, o):
        return self._lift(o)._add(self, -1.0)

    def __mul__(self, o):
        o = self._lift(o)
        ev = np.abs(self.v) * o.e + np.abs(o.v) * self.e + self.e * o.e
        return self._out(self.v * o.v, ev, U)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        out = self._two(o, _rules.div, 2.0 * U)
        out.e = np.where(o.e >= np.abs(o.v), np.inf, out.e)
        return out

    def __rtruediv__(self, o):
        return self._lift(o).__truediv__(self)

    def __neg__(self):
        return _Values(-self.v, self.e)

    def __pos__(self):
        return self

    def __abs__(self):
        return _Values(np.abs(self.v), self.e)

    def __pow__(self, o):
        if isinstance(o, _Values):
            return self._two(o, _pow_xy, _FUNC)
        p = self._lift(o)
        pv, pe = float(p.v.flat[0]) if p.v.size else 0.0, float(p.e.flat[0]) if p.e.size else 0.0
        out = self._one(lambda v: _rules.pow_number(v, pv), _FUNC)
        if pe or _rest(pv):
            with np.errstate(all="ignore"):
                lg = np.log(np.where(self.v > 0.0, self.v, 1.0))
                out.e = out.e + np.where(self.v > 0.0, np.abs(out.v * lg) * pe, 0.0)
        return out

    def __rpow__(self, o):
        return self._lift(o).__pow__(self)

    def _unary(self, name):
        if name == "abs":
            return abs(self)
        if name in ("sin", "cos"):
            with np.errstate(all="ignore"):
                f = np.asarray(_rules.UNARY[name][0](self.v)[0], dtype=float)
            return self._out(f, np.minimum(self.e, 2.0), _FUNC)
        out = self._one(_rules.UNARY[name][0], _FUNC)
        v, e = self.v, self.e
        if name == "tan":
            with np.errstate(all="ignore"):
                pole = (e != 0.0) & ((2.0 * e >= math.pi) | (np.cos(v + e) * np.cos(v - e) <= 0.0))
            out.e = np.where(pole, np.inf, out.e)
        if name == "sqrt":
            with np.errstate(all="ignore"):
                out.e = np.where(e != 0.0, np.minimum(out.e, np.sqrt(e) + _FUNC * out.v + TINY), out.e)
        return out

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if len(inputs) == 1:
            if ufunc is np.negative:
                return -self
            if ufunc is np.positive:
                return self
            if ufunc is np.square:
                return self * self
            if ufunc is np.reciprocal:
                return 1.0 / self
            name = _UFUNC.get(ufunc)
            return NotImplemented if name is None else self._unary(name)
        if len(inputs) != 2:
            return NotImplemented
        a, b = (self._lift(t) for t in inputs)
        if ufunc in _ARITHMETIC:
            return _ARITHMETIC[ufunc](a, b)
        if ufunc in (np.power, np.float_power):
            return a ** (inputs[1] if not isinstance(inputs[1], _Values) else b)
        if ufunc in (np.arctan2, np.hypot):
            return a._polar(b, ufunc is np.arctan2)
        if ufunc in (np.maximum, np.minimum, np.fmax, np.fmin):
            return _Values(ufunc(a.v, b.v), np.maximum(a.e, b.e))
        return NotImplemented

    def _refuse(self, *a):
        raise TypeError("a traced value on arrays: point by point")

    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = __bool__ = __float__ = __int__ = __index__ = _refuse


def trace_values(f, X):
    """(v, e): the values of f at the points X (d, N) and the bounds of their rounding, traced on arrays, e = ∞ where the
    bound is not finite; None when f cannot be traced on arrays (a comparison, ``math``…) (internal)."""
    d, N = X.shape
    try:
        with np.errstate(all="ignore"):
            r = f(*[_Values(np.array(X[i], dtype=float), np.zeros(N)) for i in range(d)])
        if not isinstance(r, _Values):
            if isinstance(r, np.ndarray) and r.ndim == 0:
                r = r.item()
            if isinstance(r, (bool, np.bool_)) or not isinstance(r, numbers.Real):
                return None
            c = float(r)
            r = _Values(np.full(N, c), np.full(N, _const_error(c)))
        if r.v.shape != (N,):
            return None
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — not written for arrays of traced values
        return None
    ok = np.isfinite(r.v) & np.isfinite(r.e)
    return r.v, np.where(ok, r.e, np.inf)


def separable(f, x):
    """True when the program f, traced at x, gives its output i from its input i alone and compares nothing: the same
    program, hence the same dependencies, at every point (internal)."""
    xs = inputs(x)
    out = trace(f, xs, len(x))
    return out is not None and not xs[0].c.compared and all(t.dep <= {i} for i, t in enumerate(out))
