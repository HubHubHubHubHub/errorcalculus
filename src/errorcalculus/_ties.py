"""Branches decided at a tie: the two sides of an interface compared at the order a form needs (internal).

A function written with comparisons (``x if x >= 0 else -x``, ``max(x, 0)``, a plateau joined by a polynomial) is run
once at the point on jets of order 2 (value, gradient, Hessian). Where a comparison meets a tie of a quantity that
depends on the point, its branch is decided as on the side s = ±1 of the point along a fixed direction v (by the sign of
the first-order difference along v, or of the second-order one where the first vanishes); the function is then run on
the other side, and once more at the point itself with every tie decided as the floats decide it (the branch an
ordinary run takes there). The three jets must agree at the order asked (1: value and gradient; 2: and the Hessian),
each component within 2⁻³⁶ of the sum of the moduli of the terms that make it (followed operation by operation, as a
bound of rounding is: a cancellation keeps its scale, a value never sets the tolerance of a derivative, nor one
component that of another). The two sides are compared first; a run at the point that these jets cannot follow refuses
the point (its branch is not checked). Otherwise the function is not shown differentiable there at that order:
:class:`~errorcalculus.NonDifferentiableError`. The check compares the two sides along one direction only; it does not
look at the pieces that meet the point elsewhere. A function that does not run on these jets is not checked here."""
import math

import numpy as np

from . import _rules
from ._array import _UNARY_UFUNCS
from .errors import NonDifferentiableError

_TOL = 2.0 ** -36


class _Undecided(Exception):
    """A tie whose side cannot be decided at order 2 (internal)."""


class _Unsupported(Exception):
    """An operation this check does not follow (internal): the point is not checked."""


class _Run:
    """The state of one run (internal): the direction, the side, and whether a tie was met."""

    __slots__ = ("v", "s", "tied", "d")

    def __init__(self, d, s):
        self.d, self.s, self.tied = d, s, False
        self.v = np.array([1.0 + ((k + 1) * 0.6180339887498949) % 1.0 for k in range(d)]) if d > 1 else 1.0


def _outer(a, b, d):
    return a * b if d == 1 else np.multiply.outer(a, b)


class _J:
    """A value with its gradient and Hessian at one point (internal)."""

    __slots__ = ("x", "g", "h", "dep", "r", "m")
    __array_priority__ = 1000.0
    __hash__ = None

    def __init__(self, x, g, h, dep, r, m=None):
        self.x, self.g, self.h, self.dep, self.r = float(x), g, h, dep, r
        # m: the sums of the moduli of the terms of the value, of each component of the gradient and of the Hessian
        self.m = (abs(self.x), np.abs(g), np.abs(h)) if m is None else m

    def _lift(self, o):
        if isinstance(o, _J):
            return o
        try:
            v = float(np.asarray(o, dtype=float).reshape(-1)[0]) if np.size(o) == 1 else None
        except (TypeError, ValueError):
            v = None
        if v is None:
            raise _Unsupported
        z = 0.0 if self.r.d == 1 else np.zeros(self.r.d)
        return _J(v, z, 0.0 if self.r.d == 1 else np.zeros((self.r.d, self.r.d)), False, self.r)

    def _zero(self):
        d = self.r.d
        return (0.0, 0.0) if d == 1 else (np.zeros(d), np.zeros((d, d)))

    def _un(self, f, f1, f2):
        if not self.dep:
            g, h = self._zero()
            return _J(f, g, h, False, self.r)
        d = self.r.d
        _, mg, mh = self.m
        a1, a2 = abs(f1), abs(f2)
        return _J(f, f1 * self.g, f1 * self.h + f2 * _outer(self.g, self.g, d), True, self.r,
                  (abs(f), a1 * mg, a1 * mh + a2 * _outer(mg, mg, d)))

    def _bin(self, o, f, fx, fy, fxx, fxy, fyy, mx=None):
        g, h = self._zero()
        mg, mh = self._zero()
        d = self.r.d
        (_, ag, ah), (_, bg, bh) = self.m, o.m
        if self.dep:
            g = g + fx * self.g
            h = h + fx * self.h + fxx * _outer(self.g, self.g, d)
            mg = mg + abs(fx) * ag
            mh = mh + abs(fx) * ah + abs(fxx) * _outer(ag, ag, d)
        if o.dep:
            g = g + fy * o.g
            h = h + fy * o.h + fyy * _outer(o.g, o.g, d)
            mg = mg + abs(fy) * bg
            mh = mh + abs(fy) * bh + abs(fyy) * _outer(bg, bg, d)
        if self.dep and o.dep:
            h = h + fxy * (_outer(self.g, o.g, d) + _outer(o.g, self.g, d))
            mh = mh + abs(fxy) * (_outer(ag, bg, d) + _outer(bg, ag, d))
        return _J(f, g, h, self.dep or o.dep, self.r, (abs(f) if mx is None else mx, mg, mh))

    def __add__(self, o):
        o = self._lift(o)
        return self._bin(o, self.x + o.x, 1.0, 1.0, 0.0, 0.0, 0.0, self.m[0] + o.m[0])

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        return self._bin(o, self.x - o.x, 1.0, -1.0, 0.0, 0.0, 0.0, self.m[0] + o.m[0])

    def __rsub__(self, o):
        return self._lift(o) - self

    def __neg__(self):
        return _J(-self.x, -self.g, -self.h, self.dep, self.r, self.m)

    def __pos__(self):
        return self

    def __mul__(self, o):
        o = self._lift(o)
        return self._bin(o, self.x * o.x, o.x, self.x, 0.0, 1.0, 0.0)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        if o.x == 0.0:
            raise _Unsupported
        return self._bin(o, *(float(t) for t in _rules.div(self.x, o.x)))

    def __rtruediv__(self, o):
        return self._lift(o) / self

    def __pow__(self, o):
        if isinstance(o, _J):
            if not o.dep:
                return self ** o.x
            if self.x <= 0.0:
                raise _Unsupported
            return self._bin(o, *(float(t) for t in _rules.pow_qq(self.x, o.x)))
        p = float(np.asarray(o, dtype=float))
        if self.dep and self.x == 0.0 and p != math.floor(p):
            raise _Unsupported
        with np.errstate(all="ignore"):
            f, f1, f2 = (float(t) for t in _rules.pow_number(self.x, p))
        return self._un(f, f1, f2)

    def __rpow__(self, o):
        return self._lift(o) ** self

    def __abs__(self):
        if self.x == 0.0 and self.dep:                 # |x| at 0: the branch x ≥ 0 decided at a tie
            return self if self._side(self) >= 0 else -self
        return self if self.x >= 0.0 else -self

    def _side(self, diff):
        """+1 or −1: the side of 0 on which diff lies near the point, on the side s of the run (internal)."""
        r = self.r
        r.tied = True
        if r.s == 0.0:                                 # the run at the point: the tie stays a tie, as for floats
            return 0.0
        v = r.v
        first = float(np.dot(diff.g, v)) if r.d > 1 else diff.g * v
        if first != 0.0:
            return math.copysign(1.0, r.s * first)
        second = float(v @ diff.h @ v) if r.d > 1 else diff.h * v * v
        if second != 0.0:
            return math.copysign(1.0, second)
        raise _Undecided

    def _cmp(self, o, op):
        o = self._lift(o)
        if self.x == o.x and (self.dep or o.dep):
            diff = self - o
            sgn = self._side(diff)
            return bool(op(sgn, 0.0))
        return bool(op(self.x, o.x))

    def __lt__(self, o):
        return self._cmp(o, lambda a, b: a < b)

    def __le__(self, o):
        return self._cmp(o, lambda a, b: a <= b)

    def __gt__(self, o):
        return self._cmp(o, lambda a, b: a > b)

    def __ge__(self, o):
        return self._cmp(o, lambda a, b: a >= b)

    def __eq__(self, o):
        return self._cmp(o, lambda a, b: a == b)

    def __ne__(self, o):
        return self._cmp(o, lambda a, b: a != b)

    def __bool__(self):
        return self._cmp(0.0, lambda a, b: a != b)

    def _refuse(self, *a):
        raise _Unsupported

    __float__ = __int__ = __index__ = _refuse

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            raise _Unsupported
        if len(inputs) == 1:
            if ufunc is np.negative:
                return -self
            if ufunc is np.positive:
                return self
            if ufunc is np.square:
                return self * self
            if ufunc is np.reciprocal:
                return 1.0 / self
            if ufunc is np.absolute:
                return abs(self)
            name = _UNARY_UFUNCS.get(ufunc)
            if name is None:
                raise _Unsupported
            if name == "abs":
                return abs(self)
            derivs, domain, nondiff = _rules.UNARY[name]
            if (domain is not None and bool(domain(self.x))) or (nondiff is not None and self.dep and bool(nondiff(self.x))):
                raise _Unsupported
            with np.errstate(all="ignore"):
                f, f1, f2 = (float(t) for t in derivs(self.x))
            return self._un(f, f1, f2)
        if len(inputs) != 2:
            raise _Unsupported
        a, b = (self._lift(t) for t in inputs)
        if ufunc is np.add:
            return a + b
        if ufunc is np.subtract:
            return a - b
        if ufunc is np.multiply:
            return a * b
        if ufunc in (np.divide, np.true_divide):
            return a / b
        if ufunc in (np.power, np.float_power):
            return a ** (b if b.dep else b.x)
        if ufunc in (np.less, np.less_equal, np.greater, np.greater_equal, np.equal, np.not_equal):
            ops = {np.less: lambda u, w: u < w, np.less_equal: lambda u, w: u <= w, np.greater: lambda u, w: u > w,
                   np.greater_equal: lambda u, w: u >= w, np.equal: lambda u, w: u == w,
                   np.not_equal: lambda u, w: u != w}
            return a._cmp(b, ops[ufunc])
        if ufunc in (np.maximum, np.minimum, np.fmax, np.fmin):
            if math.isnan(a.x) or math.isnan(b.x):
                if ufunc in (np.maximum, np.minimum):
                    raise _Unsupported
                return b if math.isnan(a.x) else a
            big = ufunc in (np.maximum, np.fmax)
            return (a if a >= b else b) if big else (a if a <= b else b)
        if ufunc is np.hypot:
            if a.x == 0.0 and b.x == 0.0:
                raise _Unsupported
            return a._bin(b, *(float(t) for t in _rules.hypot(a.x, b.x)))
        if ufunc is np.arctan2:
            if a.x == 0.0 and b.x <= 0.0:              # on the cut or at the origin: not followed here
                raise _Unsupported
            return a._bin(b, *(float(t) for t in _rules.atan2(a.x, b.x)))
        raise _Unsupported


def _run(f, x, s):
    d = len(x)
    r = _Run(d, s)
    args = []
    for k in range(d):
        g = 1.0 if d == 1 else np.eye(d)[k].copy()
        h = 0.0 if d == 1 else np.zeros((d, d))
        args.append(_J(x[k], g, h, True, r))
    with np.errstate(all="ignore"):
        out = f(*args)
    if not isinstance(out, _J):
        try:
            v = float(np.asarray(out, dtype=float).reshape(-1)[0]) if np.size(out) == 1 else None
        except (TypeError, ValueError):
            v = None
        if v is None:
            raise _Unsupported
        z = (0.0, 0.0) if d == 1 else (np.zeros(d), np.zeros((d, d)))
        out = _J(v, z[0], z[1], False, r)
    return out, r.tied


def check(f, x, order) -> None:
    """Refuses the point x (a tuple of d floats) when f, run on jets, decides a branch there at a tie and the two sides
    do not agree up to ``order`` (1 or 2): :class:`~errorcalculus.NonDifferentiableError` (internal)."""
    if not callable(f):
        return
    try:
        plus, tied = _run(f, x, 1.0)
        if not tied:
            return
        minus, _ = _run(f, x, -1.0)
    except _Undecided:
        raise NonDifferentiableError(f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at "
                                     "a tie that its first two orders do not resolve") from None
    except NonDifferentiableError:
        raise
    except Exception:  # noqa: BLE001 — not written for these jets, or an operation not followed: no check here
        return
    attrs = [("x", 0, "value"), ("g", 1, "first derivative")] + ([("h", 2, "second derivative")] if order >= 2 else [])

    def differs(runs):
        for attr, k, what in attrs:
            vals = [np.ravel(np.asarray(getattr(j, attr), dtype=float)) for j in runs]
            mags = [np.ravel(np.asarray(j.m[k], dtype=float)) for j in runs]
            if not all(np.all(np.isfinite(c)) for c in vals + mags):
                return None
            tol = _TOL * np.maximum.reduce(mags)
            if any(np.any(np.abs(c - vals[0]) > tol) for c in vals[1:]):
                return what
        return None

    what = differs((plus, minus))
    if what is not None:
        raise NonDifferentiableError(
            f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at a tie, and its "
            f"{what} differs on the two sides of the interface (as x if x >= 0 else -x at 0); write it with np.abs "
            "or np.maximum, or move the point")
    try:
        point, _ = _run(f, x, 0.0)
    except NonDifferentiableError:
        raise
    except Exception:  # noqa: BLE001 — the branch taken at the point is not followed on these jets
        raise NonDifferentiableError(
            f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at a tie, and the branch "
            "taken at the point itself cannot be followed on jets (its derivatives are not checked against the two "
            "sides); move the point") from None
    what = differs((plus, minus, point))
    if what is not None:
        raise NonDifferentiableError(
            f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at a tie, and its "
            f"{what} differs at the point and beside it (a branch reserved to the point, as x if x != 0 else 0.0); "
            "write it without the special case, or move the point")


def _pt(x):
    return repr(x[0]) if len(x) == 1 else repr(tuple(x))
