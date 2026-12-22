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
    """atan2(y, x): the first argument is y (NumPy and math order).

    Where the radius √(x² + y²) overflows although x and y are finite, x and y are first scaled by the same power of
    two (R4: the derivatives no longer vanish there); elsewhere the formulas are those of 0.3.2, bit for bit."""
    r = np.hypot(x, y)
    ir = 1.0 / r
    c, s = x * ir, y * ir                # cos and sin of the angle
    ir2 = ir * ir
    # floats only: the rule also runs on the bounded terms of _ties, which keep their own rule of overflow
    if isinstance(r, (float, np.floating, np.ndarray)) and np.any(np.isinf(r)):
        over = np.isinf(r)
        xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        e = np.frexp(np.maximum(np.abs(xa), np.abs(ya)))[1]
        e = np.where(over, e, 0)
        xs, ys = np.ldexp(xa, -e), np.ldexp(ya, -e)
        rs = np.hypot(xs, ys)                        # in [1/2, √2] where the radius overflows
        irs = 1.0 / rs
        c = np.where(over, xs * irs, c)
        s = np.where(over, ys * irs, s)
        ir = np.where(over, np.ldexp(irs, -e), ir)   # 1/r = 2^-e / rs, exactly scaled (may be subnormal)
        ir2 = np.where(over, np.ldexp(irs * irs, -2 * e), ir2)
    f = np.arctan2(y, x)
    return f, c * ir, -s * ir, -2.0 * c * s * ir2, (s * s - c * c) * ir2, 2.0 * c * s * ir2


def hypot(x, y):
    r = np.hypot(x, y)
    c, s = x / r, y / r
    return r, c, s, s * s / r, -c * s / r, c * c / r


BINARY = {"atan2": atan2, "hypot": hypot}


# --- derivatives that may leave the normal floats although their products with the sharps do not (``_wide``) ---------
# One comparison per operation tells the ordinary case: every subnormal derivative, and every normal one
# formed from an intermediate that is, comes with a second derivative below the bound given here (its last one for a
# function of one argument and for x/y, the first one for atan2). For x ** y, the bounds are on f, x and y
# (``pow_ordinary``); for hypot, on two numbers (``hypot_ordinary``).
_SMALL = 2.0 ** -1000
UNARY_BOUND, DIV_BOUND, ATAN2_BOUND = _SMALL, 2.0 ** -474, 2.0 ** -900    # x/y: |y| > 2^500, |fyy| < 2^-475
HYPOT_BOUNDS = 2.0 ** -480, 2.0 ** -500
POW_BOUNDS = 2.0 ** -400, 2.0 ** -200, 2.0 ** 200, 2.0 ** -100


def hypot_ordinary(fx, fy, fxy):
    """True where no square of c = fx or s = fy is below 2^-960 (one of them is at least 0.7), nor any derivative c²/r,
    s²/r below 2^-1000: s²/r < 2^-1000 and s > 2^-480 give cs/r < 2^-520."""
    return (abs(fx * fy) > HYPOT_BOUNDS[0]) & (abs(fxy) > HYPOT_BOUNDS[1])


def pow_ordinary(x, y, f):
    """True where no derivative of f = x ** y (x > 0) can be below 2^-1000, but for the zeros of the formula: log x and
    y − 1 are zero or at least 2^-53 in modulus."""
    return (f > POW_BOUNDS[0]) & (x > POW_BOUNDS[1]) & (x < POW_BOUNDS[2]) & (abs(y) > POW_BOUNDS[3])


def small_binary(name, x, y, f, fx, fy, fxx, fxy, fyy, ux=True, uy=True):
    """Where a derivative of x/y, x ** y, hypot or atan2 may be below 2^-1000 or formed from a number that is, apart
    from the zeros of the formula itself (array-compatible). ``ux``, ``uy``: where x and y carry an error: the
    derivatives with respect to a constant are not used. The answer depends on the element alone, and implies the one
    comparison that tells the ordinary case."""
    def small(*ds):
        out = np.abs(ds[0]) < _SMALL
        for d in ds[1:]:
            out = out | (np.abs(d) < _SMALL)
        return out

    x, y = np.asarray(x), np.asarray(y)
    any_, both = np.logical_or(ux, uy), np.logical_and(ux, uy)
    if name == "div":
        return (np.abs(fyy) < DIV_BOUND) & ((ux & small(fx)) | (both & small(fxy))
                                            | (uy & (x != 0.0) & small(f, fy, fyy)))
    if name == "pow":
        return ~pow_ordinary(x, y, f) & ((any_ & small(f)) | (ux & small(fx, fxx)) | (uy & small(fy, fyy))
                                         | (both & small(fxy)))
    inside = (x != 0.0) & (y != 0.0) & any_
    if name == "hypot":
        return inside & ~hypot_ordinary(fx, fy, fxy)
    # on the diagonals fxy is an exact zero
    return (np.abs(fxx) < ATAN2_BOUND) & (inside | (both & (np.abs(x) != np.abs(y)) & small(fxy)))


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


_P53 = 2.0 ** 53
_TINY = 2.0 ** -1022


def small_power(p, f1, f2):  # the scalar engine writes the same test on floats (_core._pow_number)
    """Where a derivative of x ** p (p a number other than 0 and 1) may be zero or subnormal, or formed from a power
    that is."""
    return ((np.abs(f1) <= np.maximum(np.abs(p), 1.0) * _SMALL)
            | (np.abs(f2) <= np.maximum(np.abs(p * (p - 1.0)), 1.0) * _SMALL))


def _scaled_power_derivative(base, power, shift):
    """One power evaluation, with guard digits before binary normalization.

    Only zero or subnormal powers reach this slow path. The logarithm selects
    a scale, never a significand. Beyond this range even two maximal float
    coefficients cannot recover a derivative; the historical zero is kept.
    Powers of two with integer exponents use exact binary scaling throughout.
    """
    magnitude = math.log2(abs(base)) * (power - shift)
    if magnitude < -4300.:
        return None
    binary_base, binary_exponent = math.frexp(abs(base))
    if binary_base == .5 and power.is_integer():
        exponent = (binary_exponent - 1) * (int(power) - shift)
        coefficient = int(power)
        if shift == 2:
            coefficient *= int(power) - 1
        mantissa, ce = math.frexp(coefficient)
        exponent += ce
    else:
        from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

        # A recoverable exponent is bounded here: the nearest float to one
        # differs by 2**-53. Eighty digits leave ample guard digits even there.
        # The -4300 binary cutoff needs about 1295 decimal exponent places;
        # +/-999999 also covers normalization and the two power coefficients.
        # Set every field: neither caller settings nor DefaultContext may leak
        # into this fresh context, including its traps and status flags.
        with localcontext(Context(prec=80, rounding=ROUND_HALF_EVEN,
                                  Emin=-999999, Emax=999999, capitals=1,
                                  clamp=0, flags=[], traps=[])):
            p = Decimal(power)
            pm, pe = math.frexp(power)           # power may be subnormal: only its mantissa enters the float below
            exponent = math.floor(magnitude)
            value = Decimal(abs(base)) ** (p - shift)
            value *= Decimal(2) ** -exponent
            value *= Decimal(pm)
            if shift == 2:
                value *= p - 1
            mantissa, ce = math.frexp(float(value))
            exponent += ce + pe
    if base < 0. and (int(power) - shift) % 2:
        mantissa = -mantissa
    return mantissa, exponent


def pow_number_scaled(x, p, *, original=None, scaled=None):
    """Keep the historical powers; recover only derivatives that are zero or subnormal, or formed from a power that
    is.

    Guard digits retain ordinary derivative precision before exact binary scaling.
    Public real paths and the dual numbers of ``_diagnostics`` only: internal bounded arithmetic keeps
    ``pow_number``.
    If supplied, ``scaled`` receives normalized mantissa/exponent pairs before
    subnormal rounding, keyed by flat position and derivative order.
    """
    f, f1, f2 = pow_number(x, p) if original is None else original
    x, p = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(p, dtype=float))
    out = []
    for shift, derivative in ((1., f1), (2., f2)):
        exponent = p - shift
        lost = (x != 0.) & (p != 0.) & (p != 1.)
        if shift == 2.:
            lost &= p != 2.
        if np.any(lost):
            lost &= (np.abs(np.power(x, exponent)) < _TINY) | (np.abs(derivative) < _TINY)
        if not np.any(lost):
            out.append(derivative)
            continue
        derivative = np.array(derivative, copy=True)
        for i in np.flatnonzero(lost):
            base, power = float(x.flat[i]), float(p.flat[i])
            pair = _scaled_power_derivative(base, power, int(shift))
            if pair is None:
                continue
            mantissa, e = pair
            try:
                recovered = math.ldexp(mantissa, e)
            except OverflowError:
                recovered = math.copysign(math.inf, mantissa)
            if recovered != 0.:  # true underflows keep their historical signed zero
                derivative.flat[i] = recovered
                if scaled is not None and abs(recovered) < _TINY:
                    scaled.setdefault(int(i), {})[int(shift)] = (mantissa, e)
            elif scaled is not None:
                # it rounds to zero before a large sharp or bias makes its product representable: keep the pair
                scaled.setdefault(int(i), {})[int(shift)] = (mantissa, e)
        out.append(derivative)
    return f, *out


def pow_far_negative(x, p):
    """Where x ** p (p an integer) is refused (0.3.4): x < 0 (−0.0 is not) and p < 2 − 2^53 or p > 2^53. There p − 1
    or p − 2, formed by pow_number, is rounded to a float of the other parity (every float of modulus ≥ 2^53 is even),
    and x^(p−1) or x^(p−2) takes the wrong sign. Within the interval both are exact."""
    p = np.asarray(p, dtype=float)
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        return (x < 0.0) & (p == np.floor(p)) & ((p < 2.0 - _P53) | (p > _P53))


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
