"""Running error analysis of a user function (private).

A :class:`Traced` number carries the floating-point value of an evaluation, a first-order bound of its rounding error,
and optionally the gradient with respect to d inputs and a bound of its rounding. It goes through the arithmetic
operators and the NumPy ufuncs, hence through the functions of errorcalculus. It also records the inputs on which a
result depends, and whether a comparison took place: without one, the program is the same at every point, and so are
its dependencies.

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
    __slots__ = ("d", "compared")

    def __init__(self, d):
        self.d, self.compared = d, False


def _const_error(c):
    """The rounding of a constant written by the user: 0 for a short dyadic number, u·abs(c) otherwise."""
    if abs(c) <= 2.0 ** 53 and (c * 1024.0) == math.floor(c * 1024.0):
        return 0.0
    return U * abs(c)


class Traced:
    """A traced number (internal): value ``v``, rounding bound ``e``, gradient ``g`` and its bound ``eg`` (arrays of
    length d), ``dep`` (the inputs it depends on)."""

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
        z = np.zeros(self.c.d)
        return Traced(self.c, float(o), _const_error(float(o)), z, z, frozenset())

    def _chain(self, v, parts, rel, dep):
        """The value v with partial derivatives: parts = [(x, f_x, [(y, f_xy), …]), …]; rel: the rounding of v and of
        each term of the gradient, relative to them (internal)."""
        e = rel * abs(v) + TINY
        g, eg = np.zeros(self.c.d), np.zeros(self.c.d)
        for x, fx, second in parts:
            if x.e:
                e += abs(fx) * x.e
            t = fx * x.g
            g = g + t
            efx = rel * abs(fx) + sum(abs(fxy) * y.e for y, fxy in second if y.e)
            eg = eg + abs(fx) * x.eg + efx * np.abs(x.g) + 2.0 * U * np.abs(t)
        if len(parts) > 1:
            eg = eg + 2.0 * U * np.abs(g)
        return Traced(self.c, v, e, g, eg, dep)

    def _add(self, o, sign):
        o = self._lift(o)
        v = self.v + sign * o.v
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
        return self._chain(self.v * o.v, [(self, o.v, [(o, 1.0)]), (o, self.v, [(self, 1.0)])], U, self.dep | o.dep)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        with np.errstate(all="ignore"):
            f, fx, fy, _, fxy, fyy = (float(t) for t in _rules.div(np.float64(self.v), np.float64(o.v)))
        return self._chain(f, [(self, fx, [(o, fxy)]), (o, fy, [(self, fxy), (o, fyy)])], 2.0 * U, self.dep | o.dep)

    def __rtruediv__(self, o):
        return self._lift(o).__truediv__(self)

    def __neg__(self):
        return Traced(self.c, -self.v, self.e, -self.g, self.eg, self.dep)

    def __pos__(self):
        return self

    def __abs__(self):
        return self._unary("abs")

    def __pow__(self, o):
        if isinstance(o, Traced):
            with np.errstate(all="ignore"):
                f, fx, fy, fxx, fxy, fyy = (float(t) for t in _rules.pow_qq(np.float64(self.v), np.float64(o.v)))
            return self._chain(f, [(self, fx, [(self, fxx), (o, fxy)]), (o, fy, [(self, fxy), (o, fyy)])], _FUNC,
                               self.dep | o.dep)
        p = self._lift(o)
        with np.errstate(all="ignore"):
            f, f1, f2 = (float(t) for t in _rules.pow_number(self.v, p.v))
        out = self._chain(f, [(self, f1, [(self, f2)])], _FUNC, self.dep)
        if p.e and self.v > 0.0:
            out.e += abs(f * math.log(self.v)) * p.e
        return out

    def __rpow__(self, o):
        return self._lift(o).__pow__(self)

    def _unary(self, name):
        with np.errstate(all="ignore"):
            f, f1, f2 = (float(t) for t in _rules.UNARY[name][0](np.float64(self.v)))
        if name == "abs":
            s = math.copysign(1.0, self.v)
            return Traced(self.c, abs(self.v), self.e, s * self.g, self.eg, self.dep)
        out = self._chain(f, [(self, f1, [(self, f2)])], _FUNC, self.dep)
        if name == "sqrt" and self.e:                          # √(v + e) − √v ≤ √e, also where the slope is infinite
            out.e = min(out.e if math.isfinite(out.e) else math.inf, math.sqrt(self.e) + _FUNC * f)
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
            with np.errstate(all="ignore"):
                rule = _rules.atan2 if ufunc is np.arctan2 else _rules.hypot
                f, fa, fb, faa, fab, fbb = (float(t) for t in rule(np.float64(a.v), np.float64(b.v)))
            return self._chain(f, [(a, fa, [(a, faa), (b, fab)]), (b, fb, [(a, fab), (b, fbb)])], _FUNC, a.dep | b.dep)
        if ufunc in (np.maximum, np.minimum, np.fmax, np.fmin):
            pick = a if (a.v >= b.v) == (ufunc in (np.maximum, np.fmax)) else b
            return Traced(self.c, pick.v, max(a.e, b.e), pick.g, pick.eg, a.dep | b.dep)
        if ufunc in _COMPARE:
            return _COMPARE[ufunc](a, b)
        return NotImplemented

    # --- comparisons: by value, and recorded -------------------------------------------------------------------------
    def _cmp(self, o):
        self.c.compared = True
        if isinstance(o, Traced):
            return o.v
        return o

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


def _flat(r):
    """The entries of a nested sequence, in order."""
    if isinstance(r, (list, tuple)) or (isinstance(r, np.ndarray) and r.ndim > 0):
        out = []
        for t in r:
            out += _flat(t)
        return out
    return [r]


def trace(f, xs, n):
    """The n traced results of f(*xs), or None when f cannot be traced (internal). ``xs``: traced numbers."""
    try:
        with np.errstate(all="ignore"):
            out = _flat(f(*xs))
        if len(out) != n:
            return None
        return [t if isinstance(t, Traced) else xs[0]._lift(t) for t in out]
    except Exception:  # noqa: BLE001 — any failure of the user's code on a traced number: not traceable
        return None


def separable(f, x):
    """True when the program f, traced at x, gives its output i from its input i alone and compares nothing: the same
    program, hence the same dependencies, at every point (internal)."""
    xs = inputs(x)
    out = trace(f, xs, len(x))
    return out is not None and not xs[0].c.compared and all(t.dep <= {i} for i, t in enumerate(out))
