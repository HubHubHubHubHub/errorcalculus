"""Derivatives with an unbounded exponent, and their propagation (private).

A second derivative such as 2x/y³ or −1/x² can underflow although its product with two sharps does not: 1/x² is zero in
floating point for x = 1e200, while the bias −σ²/(2x²) of log x is 5e-101 for σ = 1e150. Where a derivative computed by
``_rules`` leaves the normal floats, the *same formula* is evaluated here on :class:`Wide` numbers (arrays of
mantissas and integer exponents, one float rounding per operation, no overflow and no underflow) and contracted with
the sharps before anything is rounded to a float. Only the outputs of the ordinary engine that are wrong are replaced
(``merge``); nothing here is reached when every derivative is an ordinary float.
"""

from __future__ import annotations

import math

import numpy as np

from . import _rules

SMALL = 2.0 ** -1000   # a derivative below this may be inaccurate, or come from an intermediate that is
_LN2_HI, _LN2_LO = 6.93147180369123816490e-01, 1.90821492927058770002e-10   # n·_LN2_HI is exact for |n| < 2^20


def _ldexp(m, e):
    return np.ldexp(m, np.clip(e, -5000, 5000).astype(np.intc))


def _frexp(v):
    m, e = np.frexp(np.asarray(v, dtype=float))
    return m, np.asarray(e, dtype=np.int64)


class Wide:
    """m·2^e, element by element (0.5 ≤ |m| < 1, or m = 0, ±inf, nan with e = 0)."""

    __slots__ = ("m", "e")

    def __init__(self, m, e=0):
        self.m, k = _frexp(m)
        self.e = np.where((self.m == 0.0) | ~np.isfinite(self.m), 0, k + e)

    def value(self):
        """The nearest float, element by element."""
        return _ldexp(self.m, self.e)

    def __mul__(self, o):
        o = _wide(o)
        return Wide(self.m * o.m, self.e + o.e)

    def __truediv__(self, o):
        o = _wide(o)
        return Wide(self.m / o.m, self.e - o.e)

    def __add__(self, o):
        m, e, _ = total([self, _wide(o)])
        return Wide(m, e)

    def __neg__(self):
        return Wide(-self.m, self.e)

    def __sub__(self, o):
        return self + -_wide(o)

    __rmul__, __radd__ = __mul__, __add__

    def __rtruediv__(self, o):
        return _wide(o) / self

    def __rsub__(self, o):
        return _wide(o) - self

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        a = [_wide(t) for t in args]
        if ufunc is np.multiply:
            return a[0] * a[1]
        if ufunc is np.true_divide:
            return a[0] / a[1]
        if ufunc is np.add:
            return a[0] + a[1]
        if ufunc is np.subtract:
            return a[0] - a[1]
        if ufunc is np.negative:
            return -a[0]
        if ufunc is np.sqrt:
            odd = a[0].e % 2
            return Wide(np.sqrt(_ldexp(a[0].m, odd)), (a[0].e - odd) // 2)
        if ufunc is np.hypot:
            e = np.maximum(np.where(a[0].m == 0.0, a[1].e, a[0].e), np.where(a[1].m == 0.0, a[0].e, a[1].e))
            return Wide(np.hypot(_ldexp(a[0].m, a[0].e - e), _ldexp(a[1].m, a[1].e - e)), e)
        if ufunc is np.exp:
            return _exp(a[0].value())
        if ufunc is np.cosh:                       # the other hyperbolic functions are bounded or never used in a rule
            x = a[0].value()                       # that underflows
            big = np.abs(x) > 700.0
            h = _exp(np.where(big, np.abs(x), 0.0))
            return Wide(np.where(big, 0.5 * h.m, np.cosh(np.where(big, 0.0, x))), np.where(big, h.e, 0))
        if ufunc is np.power:
            return _power(a[0].value(), a[1].value())
        return Wide(ufunc(*(t.value() for t in a)))


def _wide(o):
    return o if isinstance(o, Wide) else Wide(o)


def _exp(x):
    """exp(x) with an unbounded exponent: np.exp itself inside its range, exp(x − n·log 2)·2^n outside (0 below
    2^-4300, where no product with the largest floats is a float)."""
    x = np.asarray(x, dtype=float)
    out = (np.abs(x) > 700.0) & (np.abs(x) < 3000.0)
    n = np.where(out, np.rint(np.where(out, x, 0.0) / math.log(2.0)), 0.0)
    r = np.where(out, (np.where(out, x, 0.0) - n * _LN2_HI) - n * _LN2_LO, x)
    return Wide(np.exp(r), n.astype(np.int64))


def _power(x, y):
    """x ** y for x > 0 with an unbounded exponent (np.power itself inside its range)."""
    f = np.power(x, y)
    g = Wide(np.power(x, 0.125 * y))                       # y/8 is exact; f = g^8 is not lost above 2^-8000
    for _ in range(3):
        g = g * g
    small = f < SMALL
    return Wide(np.where(small, g.m, f), np.where(small, g.e, 0))


def derivatives(name, *at):
    """([first derivatives], {(i, j): second derivative}) of a rule at the floats ``at`` (N,), as Wide numbers."""
    at = [Wide(v) for v in at]
    with np.errstate(all="ignore"):
        d = _RULES[name](*at) if name in _RULES else _rules.UNARY[name][0](*at)
    d = [_wide(t) for t in d[1:]]                           # the value itself is not used
    n = at[0].m.shape
    d = [Wide(np.broadcast_to(t.m, n), np.broadcast_to(t.e, n)) for t in d]
    if len(d) == 2:
        return d[:1], {(0, 0): d[1]}
    return d[:2], {(0, 0): d[2], (0, 1): d[3], (1, 1): d[4]}


def contract(s, p):
    """Σ_k s_k·p_k over the last axis of two Wide arrays, and the same sum of absolute values."""
    w = s * p
    e = np.max(np.where(w.m == 0.0, -(1 << 40), w.e), axis=-1, initial=-(1 << 40))
    e = np.where(e == -(1 << 40), 0, e)
    m = _ldexp(w.m, w.e - e[..., None])
    return Wide(np.sum(m, axis=-1), e), Wide(np.sum(np.abs(m), axis=-1), e)


def _erf(x, sign=1.0):
    """``_rules._erf`` without the value (its function may not be a ufunc)."""
    g = sign * _rules._TWO_OVER_SQRT_PI * np.exp(-x * x)
    return None, g, -2.0 * x * g


def _powers(x, p):
    """The derivatives of x ** p, p a number (an integer where x < 0); the value is not used."""
    x, q = x.value(), p.value()
    odd = np.where((x < 0.0) & (np.fmod(q, 2.0) != 0.0), -1.0, 1.0)            # the sign of x^p and of x^(p − 2)
    a = np.abs(x)
    return None, p * _power(a, q - 1.0) * (odd * np.sign(x)), p * (p - 1.0) * _power(a, q - 2.0) * odd


_RULES = {"powers": _powers, "div": _rules.div, "pow": _rules.pow_qq, **_rules.BINARY, "erf": _erf, "erfc": lambda x: _erf(x, -1.0)}


def total(terms, sizes=None):
    """(m, e, size): the sum m·2^e of Wide terms, and the sum size·2^e of their absolute values (of ``sizes`` where
    the terms are themselves sums)."""
    n = len(terms)
    terms = [*terms, *(sizes or ())]
    es = [np.where(t.m == 0.0, -(1 << 40), t.e) for t in terms]
    e = es[0]
    for k in es[1:]:
        e = np.maximum(e, k)
    e = np.where(e == -(1 << 40), 0, e)
    parts = [_ldexp(t.m, t.e - e) for t in terms]
    return sum(parts[:n]), e, sum(np.abs(p) for p in (parts[n:] if sizes else parts))


def merge(old, terms, sizes=None):
    """``old`` where it is the sum of the terms to 2^-46 of the sum of their absolute values (or to 2^-1074, but for a
    zero in place of a non-zero sum); that sum
    elsewhere, infinite where it exceeds the floats (the caller then refuses) and ``old`` is not that close. A sum
    that is not a number (a derivative that the formula does not define) keeps ``old``."""
    m, e, size = total(terms, sizes)
    new = _ldexp(m, e)
    gap = np.abs(old - new)
    good = np.isfinite(new) & ((gap <= _ldexp(size, e - 46))
                               | (gap <= 2.0 ** -1074) & ((old != 0.0) | (new == 0.0)))
    if np.any(np.isinf(new)):                              # there, the same test on 2^-64 times the values
        m = _ldexp(m, e - 64)
        good |= np.isinf(new) & np.isfinite(m) & (np.abs(_ldexp(old, np.array(-64)) - m) <= _ldexp(size, e - 110))
    return np.where(good | np.isnan(new), old, new)


def propagate(d1, d2, S, P, A, B, K, old):
    """The outputs (S, A, B, K) of a rule, from its Wide derivatives.

    ``d1``: first derivatives, one Wide (N,) per operand; ``d2``: {(i, j): Wide (N,)} for i ≤ j; ``S``, ``P``: sharps
    of the operands (N, k) and their partners in the form (``_array._partner``); ``A``: biases (N,); ``B``, ``K``: the
    breakdowns. ``old``: the outputs of the ordinary engine; each is None when it is not asked for."""
    with np.errstate(all="ignore"):
        return _propagate(d1, d2, S, P, A, B, K, old)


def _propagate(d1, d2, S, P, A, B, K, old):
    def col(d):
        return Wide(d.m[:, None], d.e[:, None])

    oS, oA, oB, oK = old
    n = range(len(d1))
    WS = [Wide(s) for s in S]
    nS = merge(oS, [col(d1[i]) * WS[i] for i in n])
    if oA is None:
        return nS, None, None, None
    terms = [d1[i] * Wide(A[i]) for i in n]
    sizes = list(terms)
    for (i, j), d in d2.items():                            # half a diagonal term, twice half a cross term
        half = Wide(d.m, d.e - (i == j))
        for out, g in zip((terms, sizes), contract(WS[i], Wide(P[j]))):
            out.append(half * g)
    nA = merge(oA, terms, sizes)
    if oB is None:
        return nS, nA, None, None
    nB = merge(oB, [col(d1[i]) * Wide(B[i]) for i in n])
    nK = merge(oK, [col(d1[i]) * Wide(K[i]) for i in n]
               + [Wide(t.m, t.e - (i == j)) for (i, j), d in d2.items() for t in [col(d) * WS[i] * WS[j]]])
    return nS, nA, nB, nK
