"""Branches decided at a tie: the two sides of an interface compared at the order a form needs (internal).

A function written with comparisons (``x if x >= 0 else -x``, ``max(x, 0)``, a plateau joined by a polynomial) is run
once at the point on jets of order 2 (value, gradient, Hessian). Where a comparison meets a tie of a quantity that
depends on the point, its branch is decided as on the side s = ±1 of the point along a fixed direction v (by the sign of
the first-order difference along v, or of the second-order one where the first vanishes); the function is then run on
the other side, and once more at the point itself with every tie decided as the floats decide it (the branch an
ordinary run takes there). The three jets must agree at the order asked (1: value and gradient; 2: and the Hessian),
component by component, within 2⁶ times a running bound of their rounding (first order, followed operation by operation:
the rounding of each result, and the errors of the operands carried by the partial derivatives of the operation). One
rule per operation: each partial derivative of an operation, and each derivative of a library function, is computed by
the formula of ``_rules`` itself on terms that carry their bounds, so that the floor of an intermediate is carried by
the factors that follow it; a constant of the formula is an exact structural zero or one; a product of non-zero factors
(read on the factors, never on the rounded product) and a quotient may lose 2⁻¹⁰⁷⁴ to an underflow, a sum is exact when
it underflows, a library function is taken correct to two ulps and to 2⁻¹⁰²² below the smallest normal; bounds round
upward (a non-zero bound never underflows to 0); a product keeps the product of the two uncertainties (two computed
zeros do not make an exact one); a term that is not resolved (its value or its bound not finite, or a denominator whose
error may reach its value, as cosh² overflowing under 1/cosh²) makes every bound computed from it infinite, except
through an exact zero; the error a third derivative would carry into the Hessian is not followed. A value never sets
the tolerance of a derivative, nor one component that of another, and a coefficient of value 0 adds no term to the
value of a jet, whatever its bound (a bound NaN stays NaN); a compared component whose value or bound is not
finite resolves nothing, and the point is refused even when its values agree (so a function written by branches at
scales beyond about 1e306, where the bounds overflow, is refused at a tie). The two sides are compared first; a run at the
point that these jets cannot follow refuses the point (its branch is not checked). Limit: a kink smaller than the rounding of the jets
(after a cancellation of much larger terms, as 1e15·x − 1e15·x + |x|) is not seen. Otherwise the function is not shown differentiable there at that order:
:class:`~errorcalculus.NonDifferentiableError`. The check compares the two sides along one direction only; it does not
look at the pieces that meet the point elsewhere. A function that does not run on these jets is not checked here."""
import math

import numpy as np

from . import _rules
from ._real import has_complex as _has_complex
from ._array import _UNARY_UFUNCS
from .errors import NonDifferentiableError

_ETOL = 2.0 ** -47          # 2⁶ · 2⁻⁵³: the running bounds are counted in units of the rounding of one operation
_FLOOR = 2.0 ** -1021       # 2⁻¹⁰⁷⁴ (an underflow) in those units: the absolute floor of every rounding
_LIBFLOOR = 2.0 ** -969     # 2⁻¹⁰²² (the smallest normal): a library function may flush a subnormal value (erfc(27))
_U = 2.0 ** -53             # one unit: the product of two bounds counted in units is e_a·e_b·u units


class _Undecided(Exception):
    """A tie whose side cannot be decided at order 2 (internal)."""


class _Unsupported(Exception):
    """An operation this check does not follow (internal): the point is not checked."""


class _Run:
    """The state of one run (internal): the direction, the side, and whether a tie was met."""

    __slots__ = ("v", "s", "tied", "d", "track", "powers")

    def __init__(self, d, s, track=True, powers=0):
        self.d, self.s, self.tied, self.track, self.powers = d, s, False, track, powers
        self.v = np.array([1.0 + ((k + 1) * 0.6180339887498949) % 1.0 for k in range(d)]) if d > 1 else 1.0


def _outer(a, b, d):
    return a * b if d == 1 else np.multiply.outer(a, b)


_TINY = 5e-324               # a bound rounds upward: a product of non-zero bounds never underflows to 0


def _mul(a, b):
    """The product of two bounds (≥ 0), 0·∞ read as 0, rounded upward; a bound NaN stays NaN, never a finite floor
    (P.3 ter; internal)."""
    if isinstance(a, float) and isinstance(b, float):
        return 0.0 if a == 0.0 or b == 0.0 else max(a * b, _TINY)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)    # under the errstate of _run
    return np.where((a != 0.0) & (b != 0.0), np.maximum(np.multiply(a, b), _TINY), 0.0)   # NaN propagated


def _cm(c, X):
    """c·X in the value of a jet: a coefficient of value 0 adds no term, so a non-finite entry of X reads 0 there, and
    every finite entry gives the product bit for bit (P.1 bis; internal)."""
    r = c * X
    if c != 0.0:
        return r
    if isinstance(r, float):
        return r if r == r else c * 0.0                        # 0·±∞ = NaN only where X is not finite
    if not r.any():                                            # every entry ±0: X finite (the usual path, P.4)
        return r
    return c * np.where(np.isfinite(X), X, 0.0)


def _eprod(c, ec, P, eP):
    """The running bound of c·P (c a scalar of bound ec, P of bound eP): |c|eP + ec|P| + ec·eP·u + |cP|, and the floor
    of an underflow where both factors are non-zero (a factor exactly 0 gives an exact 0); an exact zero c (value and
    bound 0) gives 0, whatever P, so that 0 times an overflowing square is not NaN (internal)."""
    if c == 0.0 and ec == 0.0:
        return 0.0 if isinstance(P, float) else np.zeros(np.shape(P))
    if isinstance(P, float):
        return (_mul(abs(c), eP) + _mul(ec, abs(P)) + _mul(_mul(ec, _U), eP) + abs(c * P)
                + (_FLOOR if c != 0.0 and P != 0.0 else 0.0))
    return (_mul(abs(c), eP) + _mul(ec, np.abs(P)) + _mul(_mul(ec, _U), eP) + np.abs(c * P)
            + (np.where(P != 0.0, _FLOOR, 0.0) if c != 0.0 else 0.0))


def _eouter(p, ep, q, eq, d):
    """The running bound of the outer product of p and q, the product of their uncertainties included; the floor of an
    underflow is read on the factors (p_i ≠ 0 and q_j ≠ 0), never on the rounded product; in d ≥ 2 a column times a
    row, by broadcasting (internal)."""
    if d == 1:
        return (_mul(ep, abs(q)) + _mul(abs(p), eq) + _mul(_mul(ep, _U), eq) + abs(p * q)
                + (_FLOOR if p != 0.0 and q != 0.0 else 0.0))
    P, Q, EP, EQ = p[:, None], q[None, :], np.asarray(ep, dtype=float)[:, None], np.asarray(eq, dtype=float)[None, :]
    return (_mul(EP, np.abs(Q)) + _mul(np.abs(P), EQ) + _mul(_mul(EP, _U), EQ) + np.abs(P * Q)
            + np.where((P != 0.0) & (Q != 0.0), _FLOOR, 0.0))


def _fmul(a, b):
    """a·b for two bounds or magnitudes (≥ 0), 0·∞ read as 0, rounded upward (internal)."""
    return 0.0 if a == 0.0 or b == 0.0 else max(a * b, _TINY)


def _exact_const(c):
    """A constant of a derivative formula is exact when it is an integer or a power of two; otherwise it rounds a real
    number (log 2, 2/√π) and carries one rounding (internal)."""
    return c == 0.0 or not math.isfinite(c) or float(c).is_integer() or math.frexp(c)[0] == 0.5


def _slope(ufunc, a, v):
    """|φ′(a)| for a library function φ of value v at a (internal); None when φ is not followed."""
    ln2, ln10 = math.log(2.0), math.log(10.0)
    with np.errstate(all="ignore"):
        if ufunc is np.exp:
            return abs(v)
        if ufunc is np.expm1:
            return float(np.exp(a))
        if ufunc is np.log:
            return abs(1.0 / a)
        if ufunc is np.log1p:
            return abs(1.0 / (1.0 + a))
        if ufunc is np.log2:
            return abs(1.0 / a) / ln2
        if ufunc is np.log10:
            return abs(1.0 / a) / ln10
        if ufunc is np.sqrt:
            return 0.5 / abs(v) if v != 0.0 else math.inf
        if ufunc is np.sin:
            return abs(float(np.cos(a)))
        if ufunc is np.cos:
            return abs(float(np.sin(a)))
        if ufunc is np.tan:
            return 1.0 + v * v
        if ufunc in (np.arcsin, np.arccos):
            w = (1.0 - a) * (1.0 + a)
            return 1.0 / math.sqrt(w) if w > 0.0 else math.inf
        if ufunc is np.arctan:
            return 1.0 / (1.0 + a * a) if abs(a) < 1e154 else 1.0 / a / a
        if ufunc is np.sinh:
            return float(np.cosh(a))
        if ufunc is np.cosh:
            return abs(float(np.sinh(a)))
        if ufunc is np.tanh:
            return abs((1.0 - v) * (1.0 + v)) + 2.0 ** -52     # 1 − tanh² rounds to 0 where sech² does not
        if ufunc is np.arcsinh:
            return 1.0 / float(np.hypot(1.0, a))
        if ufunc is np.arccosh:
            w = math.sqrt(a - 1.0) * math.sqrt(a + 1.0) if a > 1.0 else 0.0
            return 1.0 / w if w > 0.0 else math.inf
        if ufunc is np.arctanh:
            w = abs((1.0 - a) * (1.0 + a))
            return 1.0 / w if w > 0.0 else math.inf
        if ufunc in _rules.ERF_UFUNCS:
            return float(_rules._TWO_OVER_SQRT_PI * np.exp(-a * a))
    return None


class _T:
    """A scalar of a derivative formula with the running bound e of its rounding (in units of the rounding of one
    operation): the partial derivatives of an operation are computed by the formula of ``_rules`` itself on these, so
    that the floor of an intermediate is carried by the factors that follow it (internal)."""

    __slots__ = ("v", "e")
    __array_priority__ = 1001.0

    def __init__(self, v, e=0.0):
        self.v, self.e = float(v), e

    @staticmethod
    def _t(o):
        if isinstance(o, _T):
            return o
        c = float(o)
        return _T(c, 0.0 if _exact_const(c) else abs(c))

    def __mul__(self, o):
        o = self._t(o)
        v = self.v * o.v                        # P.1: the product of the two uncertainties is kept
        return _T(v, _fmul(abs(self.v), o.e) + _fmul(abs(o.v), self.e) + _fmul(_fmul(self.e, _U), o.e) + abs(v)
                  + (_FLOOR if self.v != 0.0 and o.v != 0.0 else 0.0))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._t(o)
        with np.errstate(all="ignore"):         # IEEE semantics, as in the formulas on NumPy floats
            v = float(np.float64(self.v) / o.v)
            ib = float(np.float64(1.0) / abs(o.v))
        if not (math.isfinite(o.v) and math.isfinite(o.e) and _ETOL * o.e < abs(o.v)):
            return _T(v, math.inf)              # P.2: a denominator not resolved (1/cosh² with cosh² overflowing)
        e = _fmul(self.e, ib) + _fmul(_fmul(abs(v), o.e), ib) + abs(v) + (_FLOOR if self.v != 0.0 else 0.0)
        return _T(v, e)

    def __rtruediv__(self, o):
        return self._t(o) / self

    def __add__(self, o):
        o = self._t(o)
        v = self.v + o.v
        b = v - self.v                          # TwoSum (Knuth): the sum is exact when its error is 0
        exact = math.isfinite(v) and (self.v - (v - b)) + (o.v - b) == 0.0
        return _T(v, self.e + o.e + (0.0 if exact else abs(v)))

    __radd__ = __add__

    def __sub__(self, o):
        return self + (-self._t(o))

    def __rsub__(self, o):
        return self._t(o) + (-self)

    def __neg__(self):
        return _T(-self.v, self.e)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        args = [self._t(t) for t in inputs]
        with np.errstate(all="ignore"):
            v = float(ufunc(*(t.v for t in args)))
        if ufunc is not np.negative and not all(math.isfinite(t.v) and math.isfinite(t.e) for t in args):
            return _T(v, math.inf)                  # P.2: a function of a term that is not resolved
        if len(args) == 1:
            a = args[0]
            if ufunc is np.negative:
                return -a
            s = _slope(ufunc, a.v, v)
            if s is None:
                raise _Unsupported
            if a.e == 0.0 and a.v in (0.0, 1.0) and v in (0.0, 1.0):
                return _T(v, 0.0)                   # sin 0, exp 0, log 1, sqrt 1...: exact in any libm, no floor
            return _T(v, _fmul(s, a.e) + 2.0 * abs(v) + _LIBFLOOR)
        a, b = args
        with np.errstate(all="ignore"):
            if ufunc is np.power:                   # |b a^b / a| e_a + |a^b log a| e_b
                if a.e == 0.0 and b.e == 0.0 and ((a.v == 0.0 and b.v > 0.0) or a.v == 1.0 or b.v == 0.0):
                    return _T(v, 0.0)               # 0^p (p > 0), 1^b, a^0: exact, no floor
                ca = _fmul(abs(b.v) * float(np.power(abs(a.v), b.v - 1.0)), a.e) if a.e else 0.0
                lg = abs(math.log(abs(a.v))) if a.v != 0.0 else math.inf
                cb = _fmul(_fmul(abs(v), lg), b.e) if b.e else 0.0
                return _T(v, ca + cb + 2.0 * abs(v) + _LIBFLOOR)
            if ufunc is np.hypot:
                if v == 0.0:
                    raise _Unsupported
                # normalised before the products, so that a bound does not overflow when the result does not
                return _T(v, _fmul(abs(a.v) / v, a.e) + _fmul(abs(b.v) / v, b.e) + 2.0 * abs(v) + _LIBFLOOR)
            if ufunc is np.arctan2:                 # arctan2(a, b): a is y
                h = float(np.hypot(a.v, b.v))
                if h == 0.0:
                    raise _Unsupported
                return _T(v, _fmul(abs(b.v) / h, a.e) / h + _fmul(abs(a.v) / h, b.e) / h + 2.0 * abs(v) + _LIBFLOOR)
        raise _Unsupported


def _vb(t):
    """(value, bound) of a term of a derivative formula: a constant of the formula is exact (internal)."""
    if isinstance(t, _T):
        return t.v, t.e
    return float(t), 0.0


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
        if _has_complex(o):
            raise _Unsupported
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
        """φ(self) from (φ, φ′, φ″) at the point: floats, or, when the run tracks bounds, terms of the formula (``_T``)
        that carry theirs, the error of the operand included (internal)."""
        (f, ef), (f1, e1), (f2, e2) = _vb(f), _vb(f1), _vb(f2)
        if not self.dep:
            g, h = self._zero()
            return _J(f, g, h, False, self.r, (ef, g, h) if self.r.track else None)
        d = self.r.d
        tr = self.r.track                    # the first pass (no bound) keeps its plain products: P.4
        g = _cm(f1, self.g) if tr else f1 * self.g
        # P.1 bis: a value 0 adds no term
        h = (_cm(f1, self.h) if tr else f1 * self.h) + (0.0 if f2 == 0.0 else f2 * _outer(self.g, self.g, d))
        e = None
        if self.r.track:
            _, eg, eh = self.e
            gg, egg = _outer(self.g, self.g, d), _eouter(self.g, eg, self.g, eg, d)
            e = (ef,
                 _eprod(f1, e1, self.g, eg) + abs(g),
                 _eprod(f1, e1, self.h, eh) + _eprod(f2, e2, gg, egg) + abs(h))
        return _J(f, g, h, True, self.r, e)

    def _t(self):
        """The value as a term of a derivative formula, with its bound (internal)."""
        return _T(self.x, self.e[0])

    def _bin(self, o, f, fx, fy, fxx, fxy, fyy):
        """f(self, o) from its partial derivatives at the point: floats, or, when the run tracks bounds, terms of the
        formula (``_T``) that carry theirs, the errors of the operands included; a constant of the formula (0 of
        ∂²(x/y)/∂x²) is an exact structural zero (internal)."""
        (f, ef), (fx, efx), (fy, efy), (fxx, exx), (fxy, exy), (fyy, eyy) = (_vb(t) for t in (f, fx, fy, fxx, fxy, fyy))
        g, h = self._zero()
        d = self.r.d
        # P.1 bis: a coefficient of value 0 adds no term to the value (0·g², g² overflowing, is not NaN), whatever its
        # bound; its uncertainty is carried by the bound below
        tr = self.r.track                    # the first pass (no bound) keeps its plain products: P.4
        if self.dep:
            g = g + (_cm(fx, self.g) if tr else fx * self.g)
            h = h + (_cm(fx, self.h) if tr else fx * self.h) + (0.0 if fxx == 0.0 else fxx * _outer(self.g, self.g, d))
        if o.dep:
            g = g + (_cm(fy, o.g) if tr else fy * o.g)
            h = h + (_cm(fy, o.h) if tr else fy * o.h) + (0.0 if fyy == 0.0 else fyy * _outer(o.g, o.g, d))
        if self.dep and o.dep and fxy != 0.0:
            h = h + fxy * (_outer(self.g, o.g, d) + _outer(o.g, self.g, d))
        e = None
        if self.r.track:
            (_, ag, ah), (_, bg, bh) = self.e, o.e
            ex = ef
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
        f = self._t() + o._t() if self.r.track else self.x + o.x      # exact when it underflows: no floor
        return self._bin(o, f, 1.0, 1.0, 0.0, 0.0, 0.0)

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        f = self._t() - o._t() if self.r.track else self.x - o.x
        return self._bin(o, f, 1.0, -1.0, 0.0, 0.0, 0.0)

    def __rsub__(self, o):
        return self._lift(o) - self

    def __neg__(self):
        return _J(-self.x, -self.g, -self.h, self.dep, self.r, self.e)

    def __pos__(self):
        return self

    def __mul__(self, o):
        o = self._lift(o)
        if not self.r.track:
            return self._bin(o, self.x * o.x, o.x, self.x, 0.0, 1.0, 0.0)
        a, b = self._t(), o._t()
        return self._bin(o, a * b, b, a, 0.0, 1.0, 0.0)      # a factor exactly 0: an exact 0

    __rmul__ = __mul__

    def _formula(self, o, rule):
        """f(self, o) by a two-argument rule of ``_rules``, on floats or, when tracking, on terms with bounds
        (internal)."""
        if self.r.track:
            return self._bin(o, *rule(self._t(), o._t()))
        return self._bin(o, *(float(t) for t in rule(self.x, o.x)))

    def __truediv__(self, o):
        o = self._lift(o)
        if o.x == 0.0:
            raise _Unsupported
        return self._formula(o, _rules.div)

    def __rtruediv__(self, o):
        return self._lift(o) / self

    def __pow__(self, o):
        if isinstance(o, _J):
            if not o.dep:
                return self ** o.x
            if self.x <= 0.0:
                raise _Unsupported
            with np.errstate(all="ignore"):
                return self._formula(o, _rules.pow_qq)
        if _has_complex(o):
            raise _Unsupported
        p = float(np.asarray(o, dtype=float))
        if self.dep and self.x == 0.0 and p != math.floor(p) and not (self.r.powers and p > self.r.powers):
            raise _Unsupported           # (with ``powers``: x^p at 0 for p above the order, a one-sided jet)
        if self.x < 0.0 and (2.0 ** 53 < p < math.inf or -math.inf < p < 2.0 - 2.0 ** 53):
            # an integer whose p − 1 or p − 2 would be rounded to the other parity (_rules.pow_far_negative): x^p is
            # (−x)^p or −(−x)^p. The engine refuses these powers, but only on the branch that it runs
            q = (-self) ** p
            return q if p % 2.0 == 0.0 else -q
        with np.errstate(all="ignore"):
            if not self.r.track:
                return self._un(*(float(t) for t in _rules.pow_number(self.x, p)))
            x, P = self._t(), _T(p)                     # the exponent is a number of the user: exact
            if p == 0.0:
                return self._un(1.0, 0.0, 0.0)
            if p == 1.0:
                return self._un(x, 1.0, 0.0)
            # _rules.pow_number, term by term: p·x^(p−1), p(p−1)·x^(p−2)
            return self._un(np.power(x, P), P * np.power(x, P - 1.0), P * (P - 1.0) * np.power(x, P - 2.0))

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
                if self.r.track:
                    return self._un(*derivs(self._t()))     # the formula of _rules on terms with bounds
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
            with np.errstate(all="ignore"):
                return a._formula(b, _rules.hypot)
        if ufunc is np.arctan2:
            if a.x == 0.0 and b.x <= 0.0:              # on the cut or at the origin: not followed here
                raise _Unsupported
            with np.errstate(all="ignore"):
                return a._formula(b, _rules.atan2)
        raise _Unsupported


def _run(f, x, s, track=True, powers=0):
    d = len(x)
    r = _Run(d, s, track, powers)
    args = []
    for k in range(d):
        g = 1.0 if d == 1 else np.eye(d)[k].copy()
        h = 0.0 if d == 1 else np.zeros((d, d))
        args.append(_J(x[k], g, h, True, r))
    with np.errstate(all="ignore"):
        out = f(*args)
    if not isinstance(out, _J):
        if _has_complex(out):
            raise _Unsupported
        try:
            v = float(np.asarray(out, dtype=float).reshape(-1)[0]) if np.size(out) == 1 else None
        except (TypeError, ValueError):
            v = None
        if v is None:
            raise _Unsupported
        z = (0.0, 0.0) if d == 1 else (np.zeros(d), np.zeros((d, d)))
        out = _J(v, z[0], z[1], False, r)
    return out, r.tied


def check(f, x, order, powers=False) -> bool:
    """Refuses the point x (a tuple of d floats) when f, run on jets, decides a branch there at a tie and the two sides
    do not agree up to ``order`` (1 or 2): :class:`~errorcalculus.NonDifferentiableError` (internal). Returns True when
    f was followed on these jets (no tie, or two sides that agree), False when it could not be (no check made).
    ``powers`` (the check of a warning only, never of a refusal): x^p of a jet of value 0 for a non-integer p above
    ``order`` is followed, by its one-sided derivatives (0 up to that order), as on a plateau joined by x^2.5."""
    if not callable(f):
        return False
    pw = order if powers else 0
    try:
        _, tied = _run(f, x, 1.0, track=False, powers=pw)   # the common path: no tie met, no bound computed
        if not tied:
            return True
        plus, _ = _run(f, x, 1.0, powers=pw)
        minus, _ = _run(f, x, -1.0, powers=pw)
    except _Undecided:
        raise NonDifferentiableError(f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at "
                                     "a tie that its first two orders do not resolve") from None
    except NonDifferentiableError:
        raise
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — not written for these jets, or an operation not followed: no check here
        return False
    attrs = [("x", 0, "value"), ("g", 1, "first derivative")] + ([("h", 2, "second derivative")] if order >= 2 else [])

    def differs(runs):
        """The first order whose components differ beyond the rounding of the jets, as (name, resolved), or None."""
        if len(x) == 1:                    # scalars: the same rule in Python floats (P.4)
            for attr, k, what in attrs:
                vals = [float(getattr(j, attr)) for j in runs]
                errs = [float(j.e[k]) for j in runs]
                if not all(math.isfinite(c) for c in vals):           # P.3 bis: a value not finite resolves nothing
                    return what, False
                for c, ec in zip(vals[1:], errs[1:]):
                    bound = _ETOL * ec + _ETOL * errs[0]
                    finite = math.isfinite(ec) and math.isfinite(errs[0]) and math.isfinite(bound)
                    if not finite or abs(c - vals[0]) > bound:       # P.3: a bound not finite resolves nothing
                        return what, finite
            return None
        for attr, k, what in attrs:
            vals = [np.ravel(np.asarray(getattr(j, attr), dtype=float)) for j in runs]
            errs = [np.ravel(np.asarray(j.e[k], dtype=float)) for j in runs]
            ok = np.logical_and.reduce([np.isfinite(c) for c in vals])     # P.3 bis: a value not finite: refused
            for c, ec in zip(vals[1:], errs[1:]):
                with np.errstate(all="ignore"):
                    gap = np.abs(c - vals[0])
                    bound = _ETOL * ec + _ETOL * errs[0]                  # scaled first: the sum alone may overflow
                finite = np.isfinite(ec) & np.isfinite(errs[0]) & np.isfinite(bound)
                bad = ~ok | ~finite | (gap > bound)       # P.3: a bound not finite resolves nothing, equal values too
                if np.any(bad):
                    return what, bool(np.all(finite[bad] & ok[bad]))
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
        point, _ = _run(f, x, 0.0, powers=pw)
    except NonDifferentiableError:
        raise
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — the branch taken at the point is not followed on these jets
        raise NonDifferentiableError(
            f"the function is not shown differentiable at {_pt(x)}: a branch is decided there at a tie, and the branch "
            "taken at the point itself cannot be followed on jets (its derivatives are not checked against the two "
            "sides); move the point") from None
    found = differs((plus, minus, point))
    if found is not None:
        refuse(found, "at the point and beside it (a branch reserved to the point, as x if x != 0 else 0.0)")
    return True


def _pt(x):
    return repr(x[0]) if len(x) == 1 else repr(tuple(x))
