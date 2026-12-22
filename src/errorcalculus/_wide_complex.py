"""Derivatives of holomorphic functions with an unbounded exponent, and their contraction (private).

The complex counterpart of ``_wide``. The second derivative −1/z² of log z is zero in floating point at |z| = 5e200,
although its products with two sharps near 1e150 are floats. Where a component of φ′ or φ″ is below 2^-1000
(``small``), ``derivatives`` computes them again as pairs (m, e) standing for m·2^e (``_ext``), and ``part`` contracts
them exactly with the sharps and the biases, each output being rounded once. Only the outputs of the ordinary
calculus that are wrong are replaced.
"""

from __future__ import annotations

import math

from . import _ext
from ._ext import _int53, xdiv, xf, xmul, xsum, xval

SMALL = 2.0 ** -1000
_LN2_HI, _LN2_LO = 6.93147180369123816490e-01, 1.90821492927058770002e-10   # n·_LN2_HI is exact for |n| < 2^20

# The components of (Re φ′, Im φ′, Re φ″, Im φ″) that are exactly zero on the imaginary axis (u = 0).
_AXIS = {**dict.fromkeys(("log", "cos", "cosh"), (0, 3)), **dict.fromkeys(("sin", "sinh", "tan", "tanh"), (1, 2))}


def small(name: str, z: complex, f1: complex, f2, *others) -> bool:
    """Whether a component of φ′, φ″ (``f2`` None at order 1), or of an intermediate result ``others``, may be
    inaccurate because it lies below 2^-1000, or a non-zero part of z does (an intermediate such as Im √z is then
    subnormal); the components that vanish by symmetry are left out. ``name``: that of the function, or "power" (a
    complex exponent) and "real power"."""
    if 0.0 < abs(z.imag) < SMALL or 0.0 < abs(z.real) < SMALL:
        return True
    for w in (f1, *others) if f2 is None else (f1, f2, *others):
        if abs(w.real) < SMALL or abs(w.imag) < SMALL:
            break
    else:
        return False
    d = (f1.real, f1.imag) if f2 is None else (f1.real, f1.imag, f2.real, f2.imag)
    for w in others:
        d += (w.real, w.imag)
    zero = set()
    if z.imag == 0.0 and (name not in ("power", "real power") or name == "real power" and z.real > 0.0):
        # a real function on the real axis (z^c is not one for z < 0)
        zero.update((1, 3, 5, 7, 9))
        if z.real == 0.0:
            zero.update(_AXIS.get(name, ()))
    elif z.real == 0.0:
        zero.update(_AXIS.get(name, ()))
    elif name == "log" and abs(z.real) == abs(z.imag):
        zero.add(2)
    return any(-SMALL < c < SMALL and i not in zero for i, c in enumerate(d))


# --- arithmetic on pairs, and on complex numbers made of two pairs -----------------------------------------------------
def _neg(a):
    return -a[0], a[1]


def _div(a, b):
    m, e = math.frexp(a[0] / b[0])
    return m, a[1] - b[1] + e


def _half(a):
    return a[0], a[1] - 1


def _cmul(a, b):
    return xsum([xmul(a[0], b[0]), xmul(_neg(a[1]), b[1])]), xsum([xmul(a[0], b[1]), xmul(a[1], b[0])])


def _scale(a, r):
    return xmul(a[0], r), xmul(a[1], r)


def _exp(x: float):
    """e^x as a pair (0 below e^-8000 = 2^-11541: a power divides it by z², at most 2^2148, and multiplies it by two
    exponents and two sharps, at most 2^4096: nothing is left above 2^-1074)."""
    if abs(x) <= 700.0:
        return xf(math.exp(x))
    if x < -8000.0:
        return 0.0, 0
    x = min(x, 1e5)                                        # its inverse square is then far below the floats
    n = round(x / math.log(2.0))
    m, e = math.frexp(math.exp((x - n * _LN2_HI) - n * _LN2_LO))
    return m, e + n


def _cosh_sinh(x: float):
    if abs(x) <= 700.0:
        return xf(math.cosh(x)), xf(math.sinh(x))
    h = _half(_exp(abs(x)))
    return h, (h if x > 0.0 else _neg(h))


def _sech2(x: float, y: float):
    """sech²ζ and −2 tanh ζ sech²ζ at ζ = x + iy, from |cosh ζ|² = sinh²x + cos²y (no cancellation)."""
    c, s = xf(math.cos(y)), xf(math.sin(y))
    ch, sh = _cosh_sinh(x)
    a, b = xmul(ch, c), xmul(sh, s)                        # cosh ζ = a + ib
    n = xsum([xmul(sh, sh), xmul(c, c)])
    n2 = xmul(n, n)
    g = _div(xmul(xsum([a, _neg(b)]), xsum([a, b])), n2), _div(xmul((-1.0, 1), a, b), n2)
    t = _div(xmul(sh, ch), n), _div(xmul(s, c), n)
    return g, _scale(_cmul(t, g), (-1.0, 1))


def _sqrt(u: float, v: float):
    """√(u + iv) as pairs, and |u + iv|."""
    k = math.frexp(max(abs(u), abs(v)))[1]
    a, b = math.ldexp(u, -k), math.ldexp(v, -k)
    r = math.hypot(a, b)
    m, e = math.frexp(abs(a) + r)
    e += k - 1
    m, e = (m, e) if e % 2 == 0 else (2.0 * m, e - 1)
    p = xmul((math.sqrt(m), e // 2))                       # the larger part, √((|u| + |z|)/2)
    q = _half(_div(xf(abs(v)), p))
    s, t = (p, q) if u >= 0.0 else (q, p)
    return (s, t if math.copysign(1.0, v) > 0.0 else _neg(t)), xmul((r, k))


def derivatives(name: str, z: complex):
    """φ′(z) and φ″(z) of a function of ``_complex.HOLOMORPHIC``, each a couple of pairs."""
    u, v = z.real, z.imag
    if name == "log":                                      # 1/z = z̄/|z|², −1/z² = −z̄²/|z|⁴
        U, V = xf(u), xf(v)
        n = xsum([xmul(U, U), xmul(V, V)])
        n2 = xmul(n, n)
        return ((_div(U, n), _div(_neg(V), n)),
                (_div(xmul(xsum([V, _neg(U)]), xsum([U, V])), n2), _div(xmul((1.0, 1), U, V), n2)))
    if name == "sqrt":                                     # 1/(2√z), −φ′/(2z)
        (s, t), r = _sqrt(u, v)
        r2 = r[0], r[1] + 1
        f1 = _div(s, r2), _div(_neg(t), r2)
        w = xmul((-0.5, 0), _div(xf(1.0), r), _div(xf(1.0), r))
        return f1, _scale(_cmul(f1, (xf(u), xf(-v))), w)
    if name == "exp":
        e = _exp(u)
        f = xmul(e, xf(math.cos(v))), xmul(e, xf(math.sin(v)))
        return f, f
    if name in ("sin", "cos"):
        c, s = xf(math.cos(u)), xf(math.sin(u))
        ch, sh = _cosh_sinh(v)
        fc, fs = (xmul(c, ch), xmul(_neg(s), sh)), (xmul(s, ch), xmul(c, sh))        # cos z, sin z
        g = _neg(fs[0]), _neg(fs[1])
        return (fc, g) if name == "sin" else (g, (_neg(fc[0]), _neg(fc[1])))
    if name in ("sinh", "cosh"):
        c, s = xf(math.cos(v)), xf(math.sin(v))
        ch, sh = _cosh_sinh(u)
        fc, fs = (xmul(ch, c), xmul(sh, s)), (xmul(sh, c), xmul(ch, s))              # cosh z, sinh z
        return (fc, fs) if name == "sinh" else (fs, fc)
    if name == "tanh":
        return _sech2(u, v)
    f1, (a, b) = _sech2(-v, u)                             # tan z = −i tanh(iz)
    return f1, (_neg(b), a)


def power_derivatives(z: complex, c: complex, f: complex, log_modulus: float):
    """(φ′, φ″) = (cφ/z, (c − 1)φ′/z) and the float φ, for φ = z^c. φ is the float ``f`` unless a component of it, or the
    argument of z, is below 2^-1000: then exp(c log z) with an unbounded exponent, which also gives Im φ near the
    positive axis for a real c."""
    u, v = z.real, z.imag
    F = xf(f.real), xf(f.imag)
    t = math.atan2(v, u)
    near = abs(t) < SMALL
    if near or min(abs(f.real), abs(f.imag)) < SMALL:
        t = _div(xf(v), xf(u)) if near else xf(t)
        q = xsum([xmul(xf(c.real), t), xmul(xf(c.imag), xf(log_modulus))])           # the argument of z^c
        y = xval(q)
        e = _exp(c.real * log_modulus - c.imag * xval(t))
        F = xmul(e, xf(math.cos(y))), xmul(e, xf(math.sin(y)) if abs(y) >= SMALL else q)
        if near and v and not c.imag:
            f = complex(f.real, xval(F[1]))
    U, V = xf(u), xf(v)
    r = _div(xf(1.0), xsum([xmul(U, U), xmul(V, V)]))
    w = _scale((U, _neg(V)), r)                            # 1/z
    f1 = _cmul(_cmul((xf(c.real), xf(c.imag)), F), w)
    return (f1, _cmul(_cmul((xf(c.real - 1.0), xf(c.imag)), f1), w)), f


def small_power(z: complex, f: complex) -> bool:
    """Whether an intermediate power of z may be below 2^-1000 in the product that gives ``f`` = z^k: |f| is then small,
    or a part of z or of f is, but for a zero by symmetry."""
    if 0.0 < abs(z.imag) < SMALL or 0.0 < abs(z.real) < SMALL:
        return True
    a, b = abs(f.real), abs(f.imag)
    if a >= SMALL and b >= SMALL:
        return False
    if (a == 0.0 or b == 0.0) and max(a, b) >= SMALL:
        return not (z.real == 0.0 or z.imag == 0.0 or abs(z.real) == abs(z.imag))
    return True


def integer_power_derivatives(z: complex, k: int):
    """kz^(k−1) and k(k − 1)z^(k−2), by iterated squaring (of 1/z for k < 0)."""
    w = xf(z.real), xf(z.imag)
    n = k - 2
    if k < 0:
        d = _div(xf(1.0), xsum([xmul(w[0], w[0]), xmul(w[1], w[1])]))
        w, n = _scale((w[0], _neg(w[1])), d), 1 - k
    p, s, low = (xf(1.0), (0.0, 0)), w, n                  # z^(k−2) = w^(1 + |k|)·w for k < 0
    while low:
        if low & 1:
            p = _cmul(p, s)
        low >>= 1
        if low:
            s = _cmul(s, s)
    q = _cmul(p, w)                                        # w^n and w^(n+1)
    lo, hi = (p, q) if k > 0 else (q, p)                   # z^(k−2), z^(k−1)
    return _scale(hi, xf(float(k))), _scale(lo, xmul(xf(float(k)), xf(float(k - 1))))


# --- contraction -------------------------------------------------------------------------------------------------------
def _settle(old, terms) -> float:
    """``old`` where it is Σ n·2^e (``terms``: couples of integers) to 2^-46 of the sum of the absolute values, or to
    2^-1074 but for a zero in place of a non-zero sum; that sum, rounded once, elsewhere (infinite beyond the floats).
    ``old`` is None where the ordinary calculus gave no number."""
    terms = [t for t in terms if t[0]]
    o, eo = _int53(old, 0) if old else (0, 0)
    lo = min([e for _, e in terms], default=0)
    if o:
        lo = min(lo, eo)
    n = sum(k << (e - lo) for k, e in terms)
    if old is not None:
        gap, size = abs((o << (eo - lo) if o else 0) - n), sum(abs(k) << (e - lo) for k, e in terms)
        if gap << 46 <= size or ((old != 0.0 or n == 0) and xval(xdiv(gap, 1, lo)) <= 2.0 ** -1074):
            return old
    return xval(xdiv(n, 1, lo))


def _factor(p):
    """A pair as (integer, exponent); 0 below 2^-6000, whose product with two sharps is below 2^-3900. This bounds the
    integers of the sums (z^(10^18) has an exponent of that order)."""
    return _int53(*p) if p[1] > -6000 else (0, 0)


def part(x, y, q, a, b, p, r):
    """(S, A, β, κ) of one part of φ(x + iy): the linear part a·dx + b·dy and the half curvature
    ½p·(Γ[x] − Γ[y]) + r·Γ[x, y], from the pairs a, b, p, r (p and r None at order 1). ``q``: the result of the
    ordinary calculus, whose right outputs are kept, or None. A is None at order 1, β and κ without the breakdown."""
    (na, ea), (nb, eb) = _factor(a), _factor(b)

    def linear(dx, dy, k):
        out = []
        for n, e, d in ((na, ea, dx), (nb, eb, dy)):
            c = d.get(k)
            if n and c:
                i, j = _int53(c, 0)
                out.append((n * i, e + j))
        return out

    def keys(dx, dy):
        return dict.fromkeys([*dx, *dy])

    def settle(old, terms):
        out = {k: _settle(None if old is None else old.get(k, 0.0), t) for k, t in terms.items()}
        return {k: c for k, c in out.items() if c}

    old_s, old_a, old_beta, old_kappa = (None,) * 4 if q is None else (q._s, q._a, q._beta, q._kappa)
    sx, sy = x._s, y._s
    S = settle(old_s, {k: linear(sx, sy, k) for k in keys(sx, sy)})
    if p is None:
        return S, None, None, None
    (n2, e2), (n3, e3) = _factor(p), _factor(r)
    curv = {}
    for k in keys(sx, sy):
        (i, ei), (j, ej) = _int53(sx.get(k, 0.0), 0), _int53(sy.get(k, 0.0), 0)
        curv[k] = [(n2 * i * i, e2 + 2 * ei - 1), (-n2 * j * j, e2 + 2 * ej - 1), (n3 * i * j, e3 + ei + ej)]
    A = _settle(old_a, linear({0: x._a}, {0: y._a}, 0) + [t for c in curv.values() for t in c])
    if x._beta is None:
        return S, A, None, None
    beta = settle(old_beta, {k: linear(x._beta, y._beta, k) for k in keys(x._beta, y._beta)})
    kappa = settle(old_kappa, {k: linear(x._kappa, y._kappa, k) + curv.get(k, [])
                                    for k in keys(x._kappa, {**y._kappa, **curv})})
    return S, A, beta, kappa
