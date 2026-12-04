"""Numbers with an extended exponent (private).

A pair ``(m, k)`` stands for m·2^k, with m a float (0.5 ≤ |m| < 1 after normalisation, or 0, inf, nan) and k a Python
integer. The propagation uses these pairs only where an intermediate result would leave the floating-point range while
the result does not: a factor that underflows loses its digits, and a later factor scales the loss back up (a squared
sharp multiplied by a second derivative, a derivative that is the product of several factors, an entry of a matrix scaled
by its row). A product of pairs (``xmul``) multiplies the mantissas, one rounding per factor, and adds the exponents.
Where products are summed, they are formed exactly (``xprod``: integers) and the sum is rounded once (``xsum``): a sum of
rounded products is not the sum of the products. Where no intermediate leaves the range, the result is the plain product:
scaling by a power of 2 is exact.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction

from .errors import NonFiniteError

TINY = sys.float_info.min
#: below this magnitude a derivative is not used as such: ½ f″ could be rounded (subnormal), and it is first split
#: into a mantissa and an exponent.
LOW = 2.0**-1020
_INF = math.inf
_SQRT_HALF = math.sqrt(0.5)
# Cody and Waite's split of log 2 (as in fdlibm): k·LN2_HI is exact for |k| < 2^20.
_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_INV_LN2 = 1.44269504088896338700e+00


def regular(v: float) -> bool:
    """0, or a finite number far enough from the subnormal range to be multiplied without losing digits."""
    return v == 0.0 or LOW <= abs(v) < _INF


def normal(v: float) -> bool:
    return TINY <= abs(v) < _INF


def xf(v: float) -> tuple:
    """A float as a pair (exact)."""
    return math.frexp(v)


def xmul(*pairs) -> tuple:
    """Product of pairs (one rounding per factor in the mantissa, none in the exponent)."""
    m, k = 1.0, 0
    for a, e in pairs:
        m *= a
        k += e
        if m == 0.0 or not math.isfinite(m):
            return m, 0
        m, e2 = math.frexp(m)
        k += e2
    return m, k


def xval(p) -> float:
    """The float nearest to the pair (gradual underflow below the normal range, inf above it); an exact pair (integer
    mantissa) is first rounded to 53 bits."""
    m, k = p
    if isinstance(m, int):
        m, k = _round(m, k) if m else (0.0, 0)
    if m == 0.0 or not math.isfinite(m):
        return m
    k = max(min(k, 4000), -4000)
    try:
        return math.ldexp(m, k)
    except OverflowError:
        return math.copysign(_INF, m)


def _round(n: int, e: int) -> tuple:
    """The pair nearest to the integer multiple n·2^e (round to nearest even, once): the integer is cut to 60 bits
    with a sticky bit, which float() rounds correctly to 53."""
    if n == 0:
        return 0.0, 0
    neg = n < 0
    n = -n if neg else n
    cut = n.bit_length() - 60
    if cut > 0:
        q = n >> cut
        if n & ((1 << cut) - 1):
            q |= 1
        n, e = q, e + cut
    m, e2 = math.frexp(float(n))
    return (-m if neg else m), e + e2


def _exact_sum(terms) -> tuple:
    """Σ n_i 2^(e_i) for integers n_i, summed exactly and rounded once."""
    terms = [(n, e) for n, e in terms if n]
    if not terms:
        return 0.0, 0
    lo = min(e for _, e in terms)
    return _round(sum(n << (e - lo) for n, e in terms), lo)


def _int53(m: float, k: int) -> tuple:
    """m·2^k as (integer, exponent), exactly."""
    mm, e = math.frexp(m)
    return int(math.ldexp(mm, 53)), k + e - 53


def xprod(*pairs) -> tuple:
    """Product of pairs, exactly: (n, e) with n a Python integer (53 bits per factor) and the product n·2^e, for ``xsum``.
    A product of pairs rounded to a pair (``xmul``) loses the low half of the product of the mantissas: two such
    products that differ by less than their rounding, c·v − h·h with c, v, h near 2^550, cancel to 0 instead of 2^996.
    A factor may itself be exact (an integer mantissa: ``xsq_exact``, ``xdot_exact``, ``xsum_exact``, ``xfrac_exact``).
    A zero, infinite or nan factor gives the rounded product (``xmul``), a float pair."""
    n, e = 1, 0
    for a, k in pairs:
        if isinstance(a, int):
            if not a:
                break
            n *= a
            e += k
        elif a and math.isfinite(a):
            na, ea = _int53(a, k)
            n *= na
            e += ea
        else:
            break
    else:
        return n, e
    return xmul(*[(_round(a, k) if a else (0.0, 0)) if isinstance(a, int) else (a, k) for a, k in pairs])


def _exact_terms(pairs) -> tuple:
    """The non-zero terms of pairs as (integer, exponent), and the non-finite ones apart."""
    terms = []
    bad = []
    for m, k in pairs:
        if isinstance(m, int):
            if m:
                terms.append((m, k))
        elif m != 0.0:
            if math.isfinite(m):
                terms.append(_int53(m, k))
            else:
                bad.append(m)
    return terms, bad


def xsum_exact(pairs) -> tuple:
    """Sum of pairs, exactly, NOT rounded: (n, e) with n an integer (0 for an empty or null sum), for a later ``xprod``
    or ``xsum``; a float pair (the sum of the non-finite terms) when one is not finite."""
    terms, bad = _exact_terms(pairs)
    if bad:
        return sum(bad), 0
    if not terms:
        return 0, 0
    lo = min(e for _, e in terms)
    return sum(n << (e - lo) for n, e in terms), lo


def xsum(pairs) -> tuple:
    """Sum of pairs, computed exactly (integers) and rounded once: a cancellation between large terms leaves the small
    ones intact. A term may also be an exact product from ``xprod`` (an integer and an exponent)."""
    terms, bad = _exact_terms(pairs)
    if bad:
        return sum(bad), 0
    if not terms:
        return 0.0, 0
    return _exact_sum(terms)


def xscale(c: tuple, d: dict) -> dict:
    """c·d for a pair c and a sparse vector d, with exact zeros pruned."""
    out = {}
    for k, v in d.items():
        w = xval(xmul(c, xf(v)))
        if w:
            out[k] = w
    return out


def xsq_exact(values) -> tuple:
    """Σ v², exactly (an integer and an exponent, not rounded), for a product or a sum that follows: rounded to 53 bits,
    σ² = (1 + 2^-52)² 2^1100 loses its last term 2^-104, and A/x − σ²/(2x²) then cancels to 0 instead of −2^795."""
    terms = []
    for v in values:
        if v:
            n, e = _int53(v, 0)
            terms.append((n * n, 2 * e))
    return xsum_exact(terms)


def xsq(values) -> tuple:
    """Σ v², as a pair: the squares and their sum are exact (integers), rounded once, as in ``xdot``. Both forms must
    round the same way: the bias of a slow path can subtract a form Γ[x, x] from a form Γ[x, y] with y♯ = x♯."""
    n, e = xsq_exact(values)
    return _round(n, e) if n else (0.0, 0)


def xdot_exact(da: dict, db: dict) -> tuple:
    """Σ_k da[k]·db[k] over the common keys, exactly (an integer and an exponent, not rounded)."""
    terms = []
    for k, a in da.items():
        b = db.get(k, 0.0)
        if a and b:
            na, ea = _int53(a, 0)
            nb, eb = _int53(b, 0)
            terms.append((na * nb, ea + eb))
    return xsum_exact(terms)


def xdot(da: dict, db: dict) -> tuple:
    """Σ_k da[k]·db[k] over the common keys, as a pair: every product and the sum are exact (integers), rounded once.
    No common scaling of either vector, so that entries at very different scales keep their cross products."""
    n, e = xdot_exact(da, db)
    return _round(n, e) if n else (0.0, 0)


def xfrac_exact(r) -> tuple:
    """A rational number whose denominator is a power of 2 as (integer, exponent), exactly; any other as the pair
    nearest to it (``xfrac``)."""
    n, d = r.numerator, r.denominator
    if d & (d - 1):
        return xfrac(r)
    return (n, 1 - d.bit_length()) if n else (0, 0)


def xfrac(r) -> tuple:
    """A rational number (fractions.Fraction) as the pair nearest to it."""
    n, d = r.numerator, r.denominator
    if n == 0:
        return 0.0, 0
    neg = n < 0
    n = -n if neg else n
    sh = 62 - (n.bit_length() - d.bit_length())
    q, rem = divmod(n << sh, d) if sh >= 0 else divmod(n, d << -sh)
    if rem:
        q |= 1
    m, e = _round(q, -sh)
    return (-m if neg else m), e


def exp_ext(x: float) -> tuple:
    """e^x as a pair, for any finite x (reduction x = k log 2 + r, |r| ≤ ½ log 2, then exp(r))."""
    if x != x:
        return x, 0
    if x < -1.0e6:
        return 0.0, 0
    if x > 1.0e6:
        return _INF, 0
    k = int(round(x * _INV_LN2))
    r = (x - k * _LN2_HI) - k * _LN2_LO
    m, e = math.frexp(math.exp(r))
    return m, k + e


def pow_ext(x: float, p: float, what: str = "x ** p") -> tuple:
    """|x|^p (with the sign of x for an odd integer p) as a pair, for x ≠ 0 finite and p finite (x < 0 only for an
    integer p). x = μ·2^e with μ in [√½, √2): x^p = μ^p · 2^(e p), the exponent e p being split exactly into an integer
    and a fraction. NonFiniteError if μ^p itself leaves the floating-point range (|p log₂ μ| > 1021): the digits of
    the power cannot be kept by this method."""
    mu, e = math.frexp(abs(x))
    if mu < _SQRT_HALF:
        mu *= 2.0
        e -= 1
    if p == math.floor(p) and abs(p) < 2.0**53:
        n = int(p)
        k = e * n
        frac = 1.0
        sign = -1.0 if (x < 0.0 and n % 2) else 1.0
    else:
        q = Fraction(p) * e
        k = math.floor(q)
        frac = 2.0 ** float(q - k)
        sign = 1.0
    try:
        mm = math.pow(mu, p)
    except (OverflowError, ValueError):
        mm = _INF
    if not (TINY <= mm < _INF):
        raise NonFiniteError(f"{what}: the power of the mantissa of the argument, an intermediate of the derivative, "
                             "leaves the floating-point range; the result cannot be formed with its digits")
    m, e2 = math.frexp(sign * mm * frac)
    return m, k + e2
