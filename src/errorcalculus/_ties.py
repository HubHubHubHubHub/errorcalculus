"""Branches decided at a tie: the two sides of an interface compared at the order a form needs (internal).

A function written with comparisons (``x if x >= 0 else -x``, ``max(x, 0)``, a plateau joined by a polynomial) is run
once at the point on jets of order 2 (value, gradient, Hessian). Where a comparison meets a tie of a quantity that
depends on the point, its branch is decided as on the side s = ±1 of the point along a fixed direction v (by the sign of
the first-order difference along v, or of the second-order one where the first vanishes); the function is then run on
the other side, and once more at the point itself with every tie decided as the floats decide it (the branch an
ordinary run takes there). The three jets must agree at the order asked (1: value and gradient; 2: and the Hessian),
component by component, within 2⁶ times a running bound of their rounding (first order, followed operation by operation:
the rounding of each result, and the errors of the operands carried by the partial derivatives of the operation; a
library function and its derivatives are taken correct to two ulps, every rounding that may underflow (a product of
non-zero factors, a value or a derivative of a function) may also lose 2⁻¹⁰⁷⁴, a factor exactly 0 gives an exact 0,
and the error a third derivative would carry into the Hessian is not followed). A value never sets the tolerance of a derivative, nor one component that of another; a component whose bound
is not finite agrees only when its values are equal. The two sides are compared first; a run at the point that these
jets cannot follow refuses the point (its branch is not checked). Limit: a kink smaller than the rounding of the jets
(after a cancellation of much larger terms, as 1e15·x − 1e15·x + |x|) is not seen. Otherwise the function is not shown differentiable there at that order:
:class:`~errorcalculus.NonDifferentiableError`. The check compares the two sides along one direction only; it does not
look at the pieces that meet the point elsewhere. A function that does not run on these jets is not checked here."""
import math

import numpy as np

from . import _rules
from ._array import _UNARY_UFUNCS
from .errors import NonDifferentiableError

_ETOL = 2.0 ** -47          # 2⁶ · 2⁻⁵³: the running bounds are counted in units of the rounding of one operation
_FLOOR = 2.0 ** -1021       # 2⁻¹⁰⁷⁴ (an underflow) in those units: the absolute floor of every rounding


class _Undecided(Exception):
    """A tie whose side cannot be decided at order 2 (internal)."""


class _Unsupported(Exception):
    """An operation this check does not follow (internal): the point is not checked."""


class _Run:
    """The state of one run (internal): the direction, the side, and whether a tie was met."""

    __slots__ = ("v", "s", "tied", "d", "track")

    def __init__(self, d, s, track=True):
        self.d, self.s, self.tied, self.track = d, s, False, track
        self.v = np.array([1.0 + ((k + 1) * 0.6180339887498949) % 1.0 for k in range(d)]) if d > 1 else 1.0


def _outer(a, b, d):
    return a * b if d == 1 else np.multiply.outer(a, b)


def _nn(t):
    """An array bound with 0·∞ read as 0 (a factor exactly 0 carries no error) (internal)."""
    return np.nan_to_num(t, nan=0.0, posinf=np.inf)


def _mul(a, b):
    """The product of two bounds (≥ 0), 0·∞ read as 0 (internal)."""
    if isinstance(a, float) and isinstance(b, float):
        return 0.0 if a == 0.0 or b == 0.0 else a * b
    with np.errstate(all="ignore"):
        return _nn(np.multiply(a, b))


def _eprod(c, ec, P, eP):
    """The running bound of c·P (c a scalar of bound ec, P of bound eP): |c|eP + ec|P| + |cP|, and the floor of an
    underflow where both factors are non-zero (a factor exactly 0 gives an exact 0) (internal)."""
    if isinstance(P, float):
        return _mul(abs(c), eP) + _mul(ec, abs(P)) + abs(c * P) + (_FLOOR if c != 0.0 and P != 0.0 else 0.0)
    with np.errstate(all="ignore"):
        return (_mul(abs(c), eP) + _mul(ec, np.abs(P)) + np.abs(c * P)
                + (np.where(P != 0.0, _FLOOR, 0.0) if c != 0.0 else 0.0))


def _eouter(p, ep, q, eq, d):
    """The running bound of the outer product of p and q (internal)."""
    if d == 1:
        return _mul(ep, abs(q)) + _mul(abs(p), eq) + abs(p * q) + (_FLOOR if p != 0.0 and q != 0.0 else 0.0)
    with np.errstate(all="ignore"):
        pq = _outer(p, q, d)
        return (_nn(_outer(ep, np.abs(q), d)) + _nn(_outer(np.abs(p), eq, d)) + np.abs(pq)
                + np.where(pq != 0.0, _FLOOR, 0.0))


class _J:
    """A value with its gradient and Hessian at one point (internal), and, when the run tracks them, the running bounds
    e = (value, gradient, Hessian) of their rounding, in units of the rounding of one operation."""

    __slots__ = ("x", "g", "h", "dep", "r", "e")
    __array_priority__ = 1000.0
    __hash__ = None

    def __init__(self, x, g, h, dep, r, e=None):
        self.x, self.g, self.h, self.dep, self.r = float(x), g, h, dep, r
        if e is None and r.track:
            e = (0.0, np.zeros_like(g, dtype=float) if np.ndim(g) else 0.0,
                 np.zeros_like(h, dtype=float) if np.ndim(h) else 0.0)   # an input, or a constant, is exact
        self.e = e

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
        g, h = f1 * self.g, f1 * self.h + f2 * _outer(self.g, self.g, d)
        e = None
        if self.r.track:
            ex, eg, eh = self.e
            e1 = _mul(abs(f2), ex) + 2.0 * abs(f1) + _FLOOR           # f′ read at x̃, and its own rounding
            e2 = 2.0 * abs(f2) + _FLOOR
            gg, egg = _outer(self.g, self.g, d), _eouter(self.g, eg, self.g, eg, d)
            e = (_mul(abs(f1), ex) + 2.0 * abs(f) + _FLOOR,
                 _eprod(f1, e1, self.g, eg) + abs(g),
                 _eprod(f1, e1, self.h, eh) + _eprod(f2, e2, gg, egg) + abs(h))
        return _J(f, g, h, True, self.r, e)

    def _bin(self, o, f, fx, fy, fxx, fxy, fyy, efx=None, efy=None, ef=None, exact2=False):
        """f(self, o) from its partial derivatives at the point; efx, efy: bounds of fx, fy (default: carried by the
        second partials, plus two roundings and the floor of an underflow); ef: the own rounding of f, floor included
        (default two roundings and the floor); exact2: the second partials are exact constants."""
        g, h = self._zero()
        d = self.r.d
        if self.dep:
            g = g + fx * self.g
            h = h + fx * self.h + fxx * _outer(self.g, self.g, d)
        if o.dep:
            g = g + fy * o.g
            h = h + fy * o.h + fyy * _outer(o.g, o.g, d)
        if self.dep and o.dep:
            h = h + fxy * (_outer(self.g, o.g, d) + _outer(o.g, self.g, d))
        e = None
        if self.r.track:
            (ax, ag, ah), (bx, bg, bh) = self.e, o.e
            efx = _mul(abs(fxx), ax) + _mul(abs(fxy), bx) + 2.0 * abs(fx) + _FLOOR if efx is None else efx
            efy = _mul(abs(fxy), ax) + _mul(abs(fyy), bx) + 2.0 * abs(fy) + _FLOOR if efy is None else efy
            ex = _mul(abs(fx), ax) + _mul(abs(fy), bx) + (2.0 * abs(f) + _FLOOR if ef is None else ef)
            exx, exy, eyy = (0.0, 0.0, 0.0) if exact2 else (2.0 * abs(fxx) + _FLOOR, 2.0 * abs(fxy) + _FLOOR,
                                                             2.0 * abs(fyy) + _FLOOR)
            eg, eh = self._zero()
            if self.dep:
                eg = eg + _eprod(fx, efx, self.g, ag)
                eh = eh + _eprod(fx, efx, self.h, ah) + _eprod(fxx, exx, _outer(self.g, self.g, d),
                                                               _eouter(self.g, ag, self.g, ag, d))
            if o.dep:
                eg = eg + _eprod(fy, efy, o.g, bg)
                eh = eh + _eprod(fy, efy, o.h, bh) + _eprod(fyy, eyy, _outer(o.g, o.g, d),
                                                            _eouter(o.g, bg, o.g, bg, d))
            if self.dep and o.dep:
                cross = _outer(self.g, o.g, d) + _outer(o.g, self.g, d)
                ecross = _eouter(self.g, ag, o.g, bg, d) + _eouter(o.g, bg, self.g, ag, d) + np.abs(cross)
                eh = eh + _eprod(fxy, exy, cross, ecross)
            e = (ex, eg + abs(g), eh + abs(h))
        return _J(f, g, h, self.dep or o.dep, self.r, e)

    def __add__(self, o):
        o = self._lift(o)
        f = self.x + o.x                                    # a sum is exact when it underflows: no floor
        return self._bin(o, f, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, abs(f), True)

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        f = self.x - o.x
        return self._bin(o, f, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, abs(f), True)

    def __rsub__(self, o):
        return self._lift(o) - self

    def __neg__(self):
        return _J(-self.x, -self.g, -self.h, self.dep, self.r, self.e)

    def __pos__(self):
        return self

    def __mul__(self, o):
        o = self._lift(o)
        f = self.x * o.x
        if not self.r.track:
            return self._bin(o, f, o.x, self.x, 0.0, 1.0, 0.0)
        own = abs(f) + (_FLOOR if self.x != 0.0 and o.x != 0.0 else 0.0)     # a factor exactly 0: an exact 0
        return self._bin(o, f, o.x, self.x, 0.0, 1.0, 0.0, o.e[0], self.e[0], own, True)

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


def _run(f, x, s, track=True):
    d = len(x)
    r = _Run(d, s, track)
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
        _, tied = _run(f, x, 1.0, track=False)          # the common path: no tie met, no bound computed
        if not tied:
            return
        plus, _ = _run(f, x, 1.0)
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
        """The first order whose components differ beyond the rounding of the jets, as (name, resolved), or None."""
        for attr, k, what in attrs:
            vals = [np.ravel(np.asarray(getattr(j, attr), dtype=float)) for j in runs]
            errs = [np.ravel(np.asarray(j.e[k], dtype=float)) for j in runs]
            ok = np.logical_and.reduce([np.isfinite(c) for c in vals])     # a component not finite is not compared
            for c, ec in zip(vals[1:], errs[1:]):
                with np.errstate(all="ignore"):
                    gap = np.abs(c - vals[0])
                    bound = _ETOL * ec + _ETOL * errs[0]                  # scaled first: the sum alone may overflow
                finite = np.isfinite(ec) & np.isfinite(errs[0]) & np.isfinite(bound)
                bad = ok & (gap > 0.0) & (~finite | (gap > bound))       # a bound not finite resolves no difference
                if np.any(bad):
                    return what, bool(np.all(finite[bad]))
        return None

    def refuse(found, where):
        what, resolved = found
        raise NonDifferentiableError(
            f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at a tie, and its "
            f"{what} differs {where}" + ("" if resolved else " (or its rounding is not bounded)") + "; write it "
            "without the branch (np.abs, np.maximum), or move the point")

    found = differs((plus, minus))
    if found is not None:
        refuse(found, "on the two sides of the interface (as x if x >= 0 else -x at 0)")
    try:
        point, _ = _run(f, x, 0.0)
    except NonDifferentiableError:
        raise
    except Exception:  # noqa: BLE001 — the branch taken at the point is not followed on these jets
        raise NonDifferentiableError(
            f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at a tie, and the branch "
            "taken at the point itself cannot be followed on jets (its derivatives are not checked against the two "
            "sides); move the point") from None
    found = differs((plus, minus, point))
    if found is not None:
        refuse(found, "at the point and beside it (a branch reserved to the point, as x if x != 0 else 0.0)")


def _pt(x):
    return repr(x[0]) if len(x) == 1 else repr(tuple(x))
