"""Derivative tables of the supported functions (private).

Each table entry computes, at the nominal values, the value f and the first and second partial derivatives needed by
the propagation rules. Every formula is written with NumPy operations, so that the same code serves the
scalar engine (Python floats) and the array engine (``ndarray``): this is what makes the dense and the sparse storage
agree (guarantee G16). Domain predicates return ``True`` where the argument is outside the domain (``DomainError``);
``nondiff`` predicates return ``True`` where the function is defined but not C², or has an infinite derivative
(``NonDifferentiableError`` unless the error there is exactly zero).
"""

from __future__ import annotations

import math

import numpy as np

from . import _ext

try:  # SciPy is optional
    from scipy import special as _special

    _erf_np = _special.erf
    _erfc_np = _special.erfc
    ERF_UFUNCS = (_special.erf, _special.erfc)
except ImportError:  # pragma: no cover - exercised only without SciPy
    _erf_np = np.vectorize(math.erf, otypes=[float])
    _erfc_np = np.vectorize(math.erfc, otypes=[float])
    ERF_UFUNCS = ()

_LN2 = math.log(2.0)
_LN10 = math.log(10.0)
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


# --- one argument: name -> (derivs(x) -> (f, f1, f2), domain(x), nondiff(x)) --------------------------------------
def _exp(x):
    e = np.exp(x)
    return e, e, e


def _expm1(x):
    e = np.exp(x)
    return np.expm1(x), e, e


# Formulas are written so that no intermediate overflows or underflows when the result is representable
# (1/x then squared, rather than 1/(x·x); hypot rather than 1 + x²).
def _log(x):
    inv = 1.0 / x
    return np.log(x), inv, -inv * inv


def _log1p(x):
    inv = 1.0 / (1.0 + x)
    return np.log1p(x), inv, -inv * inv


def _log2(x):
    inv = 1.0 / x
    return np.log2(x), inv / _LN2, -inv * inv / _LN2


def _log10(x):
    inv = 1.0 / x
    return np.log10(x), inv / _LN10, -inv * inv / _LN10


def _sqrt(x):
    r = np.sqrt(x)
    return r, 0.5 / r, -0.25 / (r * x)


def _sin(x):
    s = np.sin(x)
    c = np.cos(x)
    return s, c, -s


def _cos(x):
    s = np.sin(x)
    c = np.cos(x)
    return c, -s, -c


def _tan(x):
    t = np.tan(x)
    sec2 = 1.0 + t * t
    return t, sec2, 2.0 * t * sec2


def _asin(x):
    w = (1.0 - x) * (1.0 + x)
    r = np.sqrt(w)
    return np.arcsin(x), 1.0 / r, x / (w * r)


def _acos(x):
    w = (1.0 - x) * (1.0 + x)
    r = np.sqrt(w)
    return np.arccos(x), -1.0 / r, -x / (w * r)


def _atan(x):
    ir = 1.0 / np.hypot(1.0, x)          # 1/√(1 + x²)
    return np.arctan(x), ir * ir, -2.0 * (x * ir) * ir * ir * ir


def _sinh(x):
    return np.sinh(x), np.cosh(x), np.sinh(x)


def _cosh(x):
    return np.cosh(x), np.sinh(x), np.cosh(x)


def _tanh(x):
    t = np.tanh(x)
    c = np.cosh(x)
    sech2 = 1.0 / (c * c)
    return t, sech2, -2.0 * t * sech2


def _asinh(x):
    ir = 1.0 / np.hypot(1.0, x)          # 1/√(1 + x²)
    return np.arcsinh(x), ir, -(x * ir) * ir * ir


def _acosh(x):
    ir = 1.0 / (np.sqrt(x - 1.0) * np.sqrt(x + 1.0))   # 1/√(x² − 1)
    return np.arccosh(x), ir, -(x * ir) * ir * ir


def _atanh(x):
    w = (1.0 - x) * (1.0 + x)
    return np.arctanh(x), 1.0 / w, 2.0 * x / (w * w)


def _erf(x):
    g = _TWO_OVER_SQRT_PI * np.exp(-x * x)
    return _erf_np(x), g, -2.0 * x * g


def _erfc(x):
    g = _TWO_OVER_SQRT_PI * np.exp(-x * x)
    return _erfc_np(x), -g, 2.0 * x * g


def _abs(x):
    return np.abs(x), np.sign(x), np.zeros_like(np.asarray(x, dtype=float))


def _pos(x):
    return x <= 0.0


def _ge_minus_one(x):
    return x <= -1.0


UNARY = {
    # name: (derivs, domain, nondiff)
    "exp": (_exp, None, None),
    "expm1": (_expm1, None, None),
    "log": (_log, _pos, None),
    "log1p": (_log1p, _ge_minus_one, None),
    "log2": (_log2, _pos, None),
    "log10": (_log10, _pos, None),
    "sqrt": (_sqrt, lambda x: x < 0.0, lambda x: x == 0.0),
    "sin": (_sin, None, None),
    "cos": (_cos, None, None),
    "tan": (_tan, None, None),
    "asin": (_asin, lambda x: np.abs(x) > 1.0, lambda x: np.abs(x) == 1.0),
    "acos": (_acos, lambda x: np.abs(x) > 1.0, lambda x: np.abs(x) == 1.0),
    "atan": (_atan, None, None),
    "sinh": (_sinh, None, None),
    "cosh": (_cosh, None, None),
    "tanh": (_tanh, None, None),
    "asinh": (_asinh, None, None),
    "acosh": (_acosh, lambda x: x < 1.0, lambda x: x == 1.0),
    "atanh": (_atanh, lambda x: np.abs(x) >= 1.0, None),
    "erf": (_erf, None, None),
    "erfc": (_erfc, None, None),
    "abs": (_abs, None, lambda x: x == 0.0),
}

# Plain value of each function (used for exact operands and for numbers).
VALUE = {
    "exp": np.exp, "expm1": np.expm1, "log": np.log, "log1p": np.log1p, "log2": np.log2, "log10": np.log10,
    "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos,
    "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh,
    "acosh": np.arccosh, "atanh": np.arctanh, "erf": _erf_np, "erfc": _erfc_np, "abs": np.abs,
    "atan2": np.arctan2, "hypot": np.hypot,
}


# --- two arguments: derivs(x, y) -> (f, fx, fy, fxx, fxy, fyy) ------------------------------------------------------
def mul(x, y):
    return x * y, y, x, 0.0, 1.0, 0.0


def div(x, y):
    f = x / y
    inv = 1.0 / y
    return f, inv, -f * inv, 0.0, -inv * inv, 2.0 * f * inv * inv


def pow_qq(x, y):
    """x ** y with both arguments carrying errors (x > 0)."""
    f = np.power(x, y)
    lx = np.log(x)
    fx = y * f / x
    return f, fx, f * lx, (y - 1.0) * fx / x, f / x * (1.0 + y * lx), f * lx * lx


def atan2(y, x):
    """atan2(y, x): the first argument is y (NumPy and math order)."""
    ir = 1.0 / np.hypot(x, y)
    c, s = x * ir, y * ir                # cos and sin of the angle
    ir2 = ir * ir
    f = np.arctan2(y, x)
    return f, c * ir, -s * ir, -2.0 * c * s * ir2, (s * s - c * c) * ir2, 2.0 * c * s * ir2


def hypot(x, y):
    r = np.hypot(x, y)
    c, s = x / r, y / r
    return r, c, s, s * s / r, -c * s / r, c * c / r


BINARY = {"atan2": atan2, "hypot": hypot}


def pow_number(x, p):
    """x ** p for a number p (array-compatible). Returns (f, f1, f2); the caller has applied the domain rules."""
    p = np.asarray(p, dtype=float)
    x = np.asarray(x, dtype=float)
    p0 = p == 0.0
    p1 = p == 1.0
    f = np.where(p0, 1.0, np.power(x, p))
    f1 = np.where(p0, 0.0, np.where(p1, 1.0, p * np.power(x, p - 1.0)))
    f2 = np.where(p0 | p1, 0.0, p * (p - 1.0) * np.power(x, p - 2.0))
    return f, f1, f2


# --- extreme scales ------------------------------------------------------------------------------------------------
# The formulas above are evaluated in floating point. Outside the ranges below, one of their intermediate results can
# underflow or overflow (1/x² for a large x, cosh² beyond 355, e^x below -708, a derivative ≈ x for a subnormal x
# whose half would be rounded) while the products that the propagation forms with them (f′ x♯, ½ f″ Γ) are normal
# numbers. There, each derivative is computed instead as a pair (mantissa, exponent) by the functions ``*_ext``
# (module ``_ext``); inside the ranges, the formulas above are used unchanged. ``fast_ok`` takes arrays.
_SMALL = 2.0**-1000     # below it, a derivative of order of x can be subnormal
_BIG = 2.0**300         # above it, a power x^-2 or x^-3 of the argument can underflow


#: The range checks take a Python float (scalar engine: plain comparisons, no NumPy scalar) or an array (dense engine);
#: ``abs`` and the operators ``&``, ``|`` work on both.
def _ok_small(x):
    a = abs(x)
    return (a == 0.0) | (a >= _SMALL)


def _ok_bounded(x):
    a = abs(x)
    return (a == 0.0) | ((a >= _SMALL) & (a <= _BIG))


def _pairs(*vals):
    return tuple(math.frexp(float(v)) for v in vals)


def _generic_ext(derivs):
    """The formula itself, split exactly into pairs: right where its only fault is a subnormal derivative (≈ x)."""
    def ext(x):
        with np.errstate(all="ignore"):
            _, f1, f2 = derivs(np.float64(x))
        return _pairs(f1, f2)
    return ext


def _exp_ext(x):
    e = _ext.exp_ext(x)
    return e, e


def _log_like_ext(scale):
    def ext(x):
        m, e = math.frexp(x)
        im = 1.0 / m
        return (math.frexp(im / scale)[0], math.frexp(im / scale)[1] - e), _shift(math.frexp(-im * im / scale), -2 * e)
    return ext


def _shift(p, k):
    return p[0], p[1] + k


def _log1p_ext(x):
    return _log_like_ext(1.0)(1.0 + x)


def _sqrt_ext(x):
    m, e = math.frexp(x)
    if e % 2:
        m, e = 2.0 * m, e - 1
    r = math.sqrt(m)
    return _shift(math.frexp(0.5 / r), -e // 2), _shift(math.frexp(-0.25 / (r * m)), -3 * e // 2)


def _hypot_one(x):
    """(m, e, ih) with x = m 2^e and 1/√(1 + x²) = ih 2^-e, for |x| > 1."""
    m, e = math.frexp(x)
    return m, e, 1.0 / math.hypot(math.ldexp(1.0, -e), m)


def _atan_ext(x):
    if abs(x) <= 1.0:
        return _generic_ext(_atan)(x)
    m, e, ih = _hypot_one(x)
    return _shift(math.frexp(ih * ih), -2 * e), _shift(math.frexp(-2.0 * (m * ih) * ih * ih * ih), -3 * e)


def _asinh_ext(x):
    if abs(x) <= 1.0:
        return _generic_ext(_asinh)(x)
    m, e, ih = _hypot_one(x)
    return _shift(math.frexp(ih), -e), _shift(math.frexp(-(m * ih) * ih * ih), -2 * e)


def _acosh_ext(x):
    if x <= 2.0:
        return _generic_ext(_acosh)(x)
    m, e = math.frexp(x)
    t = math.ldexp(1.0, -e)
    ih = 1.0 / (math.sqrt(m - t) * math.sqrt(m + t))
    return _shift(math.frexp(ih), -e), _shift(math.frexp(-(m * ih) * ih * ih), -2 * e)


def _tanh_ext(x):
    if abs(x) <= 1.0:
        return _generic_ext(_tanh)(x)
    em, ek = _ext.exp_ext(-2.0 * abs(x))            # sech² x = 4 E / (1 + E)², E = e^(-2|x|)
    s2 = _shift(math.frexp(4.0 * em / (1.0 + _ext.xval((em, ek))) ** 2), ek)
    t = math.tanh(x)
    return s2, _shift(math.frexp(-2.0 * t * s2[0]), s2[1])


def _erf_like_ext(sign):
    def ext(x):
        # f′ = ± (2/√π) e^(−x²), f″ = −2x f′: the product −2x·f′ is formed with extended exponents (x can be
        # subnormal, or e^(−x²) far below the range while x is large)
        em, ek = _ext.exp_ext(-(x * x)) if abs(x) < 2.0**500 else (0.0, 0)
        g = _shift(math.frexp(sign * _TWO_OVER_SQRT_PI * em), ek)
        return g, (_ext.xmul(_ext.xf(-x), _shift(g, 1)) if g[0] else (0.0, 0))
    return ext


EXT_UNARY = {
    # name: (fast_ok(x) -> mask, ext(x) -> ((m1, k1), (m2, k2)))
    "exp": (lambda x: x >= -708.0, _exp_ext),
    "expm1": (lambda x: x >= -708.0, _exp_ext),
    "log": (lambda x: (x >= 2.0**-500) & (x <= 2.0**500), _log_like_ext(1.0)),
    "log1p": (lambda x: x <= 2.0**500, _log1p_ext),
    "log2": (lambda x: (x >= 2.0**-500) & (x <= 2.0**500), _log_like_ext(_LN2)),
    "log10": (lambda x: (x >= 2.0**-500) & (x <= 2.0**500), _log_like_ext(_LN10)),
    "sqrt": (lambda x: (x >= 2.0**-600) & (x <= 2.0**600), _sqrt_ext),
    "sin": (_ok_small, _generic_ext(_sin)),
    "cos": (_ok_small, _generic_ext(_cos)),
    "tan": (_ok_small, _generic_ext(_tan)),
    "asin": (_ok_small, _generic_ext(_asin)),
    "acos": (_ok_small, _generic_ext(_acos)),
    "atan": (_ok_bounded, _atan_ext),
    "sinh": (_ok_small, _generic_ext(_sinh)),
    "cosh": (_ok_small, _generic_ext(_cosh)),
    "tanh": (lambda x: _ok_small(x) & (abs(x) <= 300.0), _tanh_ext),
    "asinh": (_ok_bounded, _asinh_ext),
    "acosh": (lambda x: x <= _BIG, _acosh_ext),
    "atanh": (_ok_small, _generic_ext(_atanh)),
    "erf": (lambda x: _ok_small(x) & (abs(x) <= 26.0), _erf_like_ext(1.0)),
    "erfc": (lambda x: _ok_small(x) & (abs(x) <= 26.0), _erf_like_ext(-1.0)),
}


def _ok_args(x, y):
    """Both arguments 0 or in [2^-200, 2^200]: then every intermediate of div, hypot and atan2 stays in range."""
    ax, ay = abs(x), abs(y)
    lo, hi = 2.0**-200, 2.0**200
    return (((ax == 0.0) | ((ax >= lo) & (ax <= hi))) & ((ay == 0.0) | ((ay >= lo) & (ay <= hi))))


def div_ok(x, y):
    return _ok_args(x, y)


def div_ext(x, y):
    """(fx, fy, fxx, fxy, fyy) of x / y as pairs, for y ≠ 0 (the formulas of ``div`` on the mantissas)."""
    mx, ex = math.frexp(x)
    my, ey = math.frexp(y)
    q = mx / my
    iy = 1.0 / my
    return (_shift(math.frexp(iy), -ey), _shift(math.frexp(-q * iy), ex - 2 * ey), (0.0, 0),
            _shift(math.frexp(-iy * iy), -2 * ey), _shift(math.frexp(2.0 * q * iy * iy), ex - 3 * ey))


def _polar(x, y):
    """(cx, sx, r) for (x, y) ≠ 0: x/r = cx, y/r = sx and r as pairs."""
    mx, ex = math.frexp(x)
    my, ey = math.frexp(y)
    top = max(ex if x else -10**6, ey if y else -10**6)
    rs = math.hypot(math.ldexp(x, -top), math.ldexp(y, -top))
    c = _shift(math.frexp(mx / rs), ex - top) if x else (0.0, 0)
    s = _shift(math.frexp(my / rs), ey - top) if y else (0.0, 0)
    return c, s, _shift(math.frexp(rs), top)


def hypot_ext(x, y):
    c, s, r = _polar(x, y)
    ir = (1.0 / r[0], -r[1])
    return (c, s, _ext.xmul(s, s, ir), _ext.xmul((-c[0], c[1]), s, ir), _ext.xmul(c, c, ir))


def atan2_ext(y, x):
    """Derivatives of atan2(y, x) (y first, as in ``atan2``)."""
    c, s, r = _polar(x, y)
    ir = (1.0 / r[0], -r[1])
    ir2 = _ext.xmul(ir, ir)
    cs = _ext.xmul(c, s)
    d = _ext.xsum([_ext.xprod(s, s), _ext.xprod((-c[0], c[1]), c)])
    return (_ext.xmul(c, ir), _ext.xmul((-s[0], s[1]), ir), _ext.xmul((-2.0 * cs[0], cs[1]), ir2),
            _ext.xmul(d, ir2), _ext.xmul((2.0 * cs[0], cs[1]), ir2))


EXT_BINARY = {"atan2": (_ok_args, atan2_ext), "hypot": (_ok_args, hypot_ext)}


def _normal(v):
    """|v| is a finite float at least 2^-1020 (no intermediate rounded as a subnormal): the guard of the engine on
    derivatives, so that the plain formulas are kept wherever 0.1.3 kept them with every intermediate normal."""
    a = abs(v)
    return (a >= 2.0**-1020) & (a < math.inf)


_window = _normal       # the value and the derivatives: the products by sharps and forms are checked by the engine


def pow_number_ok(x, p, d=None):
    """x ** p by the formulas of ``pow_number``: the value and every derivative used (f′ unless p = 0, f″ unless
    p ∈ {0, 1}) normal (``_normal``), and every intermediate of the formulas (x^(p−1), x^(p−2), p(p − 1)) a normal
    number; or x = 0. No bound on x or p themselves: (1 − 2^-28) ** 2^28 keeps the plain formulas, as before.
    ``d``: (f, f′, f″) already computed by ``pow_number``."""
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float)
    with np.errstate(all="ignore"):
        if d is None:
            d = pow_number(x, p)
        g1 = np.power(x, p - 1.0)
        g2 = np.power(x, p - 2.0)
        pp = p * (p - 1.0)
    f, f1, f2 = d
    p0, p1 = p == 0.0, p == 1.0
    ok = _window(f)
    ok &= p0 | (_window(f1) & (p1 | _normal(g1)))
    ok &= p0 | p1 | (_window(f2) & _normal(g2) & _normal(pp))
    return ok | (abs(x) == 0.0)


def pow_number_ext(x, p):
    """(f′, f″) of x ** p as pairs (x ≠ 0)."""
    if p == 0.0:
        return (0.0, 0), (0.0, 0)
    d1 = (1.0, 0) if p == 1.0 else _ext.xmul(math.frexp(p), _ext.pow_ext(x, p - 1.0, f"x ** {p!r}"))
    d2 = (0.0, 0) if p == 1.0 else _ext.xmul(math.frexp(p * (p - 1.0)), _ext.pow_ext(x, p - 2.0, f"x ** {p!r}"))
    return d1, d2


def pow_qq_ok(x, y, d=None):
    """x ** y by the formulas of ``pow_qq``: the value and every derivative (``d``, the result of ``pow_qq`` if already
    computed) normal (``_normal``), and every intermediate of the formulas (log x, y f, (y − 1) f_x, f/x, 1 + y log x)
    a normal number; or exactly 0 where the formula gives an exact 0 (f_x for y = 0, f_xx for y ∈ {0, 1}, f_y and
    f_yy for x = 1, f_xy where 1 + y log x = 0). Then no intermediate of the formulas leaves the normal range, and a
    derivative that underflowed to 0 is never taken for an exact 0. No bound on x or y themselves: x = 1 − 2^-28,
    y = 2^28 + 1 keeps the plain formulas, as before."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    with np.errstate(all="ignore"):
        if d is None:
            d = pow_qq(x, y)
        lx = np.log(x)
        yf = y * d[0]
        fox = d[0] / x
        c = 1.0 + y * lx
    f, fx, fy, fxx, fxy, fyy = d
    y0, y1, one = y == 0.0, y == 1.0, x == 1.0
    with np.errstate(all="ignore"):
        ym1fx = (y - 1.0) * fx
    ok = _window(f) & _normal(fox)
    ok &= y0 | (_window(fx) & _normal(yf))
    ok &= y0 | y1 | (_window(fxx) & _normal(ym1fx))
    ok &= one | (_window(fy) & _normal(lx) & _window(fyy))
    ok &= (c == 0.0) | (_window(fxy) & _normal(c))
    return ok


def pow_qq_ext(x, y):
    """(fx, fy, fxx, fxy, fyy) of x ** y (x > 0) as pairs, from the formulas of ``pow_qq``."""
    f = _ext.pow_ext(x, y, "x ** y")
    xm = math.frexp(x)
    ixm = (1.0 / xm[0], -xm[1])
    lx = math.log(x)
    fx = _ext.xmul(math.frexp(y), f, ixm)
    fxx = _ext.xmul(math.frexp(y - 1.0), fx, ixm)
    fxy = _ext.xmul(f, ixm, math.frexp(1.0 + y * lx))
    lxp = math.frexp(lx)
    return fx, _ext.xmul(f, lxp), fxx, fxy, _ext.xmul(f, lxp, lxp)


def rpow_ok(b, y, f=None):
    """b ** y for a number b > 0, by the formulas f′ = f log b, f″ = f′ log b: the value (``f``, if already computed)
    and both derivatives normal (``_normal``), or b = 1."""
    if f is None:
        with np.errstate(all="ignore"):
            f = np.power(b, y)
    lb = math.log(b)
    with np.errstate(all="ignore"):
        f1 = f * lb
        f2 = f1 * lb
    return _normal(f) & ((lb == 0.0) | (_normal(f1) & _normal(f2)))


def rpow_ext(b, y):
    """(f′, f″) of b ** y as pairs."""
    f = _ext.pow_ext(b, y, "b ** y")
    lb = math.frexp(math.log(b))
    return _ext.xmul(f, lb), _ext.xmul(f, lb, lb)


def pow_number_masks(x, p):
    """Classification of x ** p.

    Returns (domain, nondiff, exact_zero_ok): ``domain`` where the operation is refused whatever the error;
    ``nondiff`` where it is refused if the operand carries an error (otherwise the result is exactly 0 when
    ``exact_zero_ok``, and a DomainError otherwise).
    """
    p = np.asarray(p, dtype=float)
    x = np.asarray(x, dtype=float)
    integer = p == np.floor(p)
    domain = (integer & (p < 0.0) & (x == 0.0)) | (~integer & (x < 0.0))
    nondiff = ~integer & (x == 0.0)
    exact_zero_ok = p > 0.0
    return domain, nondiff, exact_zero_ok
