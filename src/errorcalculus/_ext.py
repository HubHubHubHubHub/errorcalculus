"""Numbers with an extended exponent (private).

A pair ``(m, k)`` stands for m·2^k, with m a float (0.5 ≤ |m| < 1 after normalisation, or 0, inf, nan) and k a Python
integer. They are used where an intermediate result would leave the floating-point range while the result does not:
the exact residual of the iterative refinement of ``linalg.solve`` (products of entries summed exactly, as integers,
and rounded once), and the readings of a quantity whose Γ lies beyond the range while s·Γ does not (``summary``), or
whose partial sums overflow while their sum does not (contributions). Where no intermediate leaves the range, nothing
here is used: scaling by a power of 2 is exact.
"""

from __future__ import annotations

import math
import sys

TINY = sys.float_info.min
_INF = math.inf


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
    """The float nearest to the pair (gradual underflow below the normal range, inf above it)."""
    m, k = p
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
    """m·2^k as (integer, exponent), exactly (m finite)."""
    mm, e = math.frexp(m)
    return int(math.ldexp(mm, 53)), k + e - 53


def xsum(pairs) -> tuple:
    """Sum of pairs, computed exactly (integers) and rounded once: a cancellation between large terms leaves the small
    ones intact. A non-finite term makes the sum the plain sum of the non-finite terms."""
    terms = []
    bad = []
    for m, k in pairs:
        if m != 0.0:
            if math.isfinite(m):
                terms.append(_int53(m, k))
            else:
                bad.append(m)
    if bad:
        return sum(bad), 0
    return _exact_sum(terms)


def xsq(values) -> tuple:
    """Σ v² for finite floats v, as a pair: the squares and their sum are exact (integers), rounded once."""
    terms = []
    for v in values:
        if v:
            n, e = _int53(v, 0)
            terms.append((n * n, 2 * e))
    return _exact_sum(terms)


def xdiv(n: int, d: int, e: int = 0) -> tuple:
    """The pair nearest to (n/d)·2^e, for integers n and d ≠ 0 (rounded once, to nearest even). Below 2^-1022 the
    pair is chosen so that its float (``math.ldexp``) is also the float nearest to (n/d)·2^e: rounded to 53 bits and
    then to the subnormal grid, a pair on a tie of that grid would be rounded twice ((2^50 + 0.6)·2^-1074 → 2^50·2^-1074,
    2^-1075 (1 + 2^-66) → 0); it is then moved by one unit of its last bit towards (n/d)·2^e."""
    if d < 0:
        n, d = -n, -d
    if n == 0:
        return 0.0, 0
    neg = n < 0
    n = -n if neg else n
    sh = 62 - (n.bit_length() - d.bit_length())
    q, rem = divmod(n << sh, d) if sh >= 0 else divmod(n, d << -sh)
    if rem:
        q |= 1
    m, k = _round(q, e - sh)
    if k <= -1022:
        # the float nearest to (n/d)·2^e on the subnormal grid (multiples of 2^-1074), rounded once
        s = e + 1074
        num, den = (n << s, d) if s >= 0 else (n, d << -s)
        g, r = divmod(num, den)
        if 2 * r > den or (2 * r == den and g & 1):
            g += 1
        f = math.ldexp(float(g), -1074) if g < 1 << 53 else math.inf
        if f < math.inf and math.ldexp(m, k) != f:
            m = math.nextafter(m, math.inf if f > math.ldexp(m, k) else 0.0)
    return (-m if neg else m), k
