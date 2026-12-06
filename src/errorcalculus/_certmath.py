"""The certified rule of the elementary functions, the powers, atan2, hypot and ``wrap`` (private; certified mode).

Each output of f at the nominal values (value, x♯_s, A, β_g, κ_s) is a sum Σ_j c_j B_j: the c_j are exact rationals
(polynomials in the floats of the operands, times rational functions of the nominal values: the rational factors of
the derivatives, such as 1/(1 + x²)), and the B_j are a few real numbers attached to f at the point (its *basis*):
e^x for exp; sin x and cos x; √(1 − x²) for the derivatives of asin; x^y, x^y ln x, x^y ln² x for a power; 1 for a
derivative that is rational in x; the value itself where it is not in the basis of the derivatives.

Each B_j is either known exactly (a rational: x = 0, a perfect square, a rational power, log2 of a power of 2...), or
bounded by integers: lo·2^-P ≤ B_j ≤ hi·2^-P, from series whose truncation and rounding errors are bounded as integers
alongside the computation (no floating-point operation). An output is then the float nearest to Σ_j c_j B_j as soon as
the lower and the upper bound of that sum round to the same float (sign of zero included); otherwise P grows (Ziv's
loop). The loop ends: away from the exact cases, a rational combination of the non-exact elements of a basis with a
non-zero coefficient is irrational (Hermite–Lindemann–Weierstrass: e^q, sin q, cos q, tan q, ln q, atan q... are
transcendental for a rational q ≠ 0 (q ≠ 1 for ln), and so are the combinations used here; x^y is algebraic for a
rational y, and x^y·P(ln x) is transcendental for a non-constant P; √w is irrational unless w is the square of a
rational), hence neither a float nor halfway between two. The irrationality of erf(q) and of e^(−q²)/√π for a rational
q ≠ 0 is not known: for erf and erfc the loop stops at 2^16 bits with ``UncertifiedError``.

Fixed-point intervals: a pair of integers (lo, hi) at a precision P stands for [lo·2^-P, hi·2^-P].
"""

from __future__ import annotations

import functools
import math
from fractions import Fraction

import numpy as np

from .errors import NonFiniteError, UncertifiedError

_PMAX = 1 << 16                    # precision beyond which an output is refused (UncertifiedError)
_TINY = 1 << 16                    # a factor below 2^-_TINY enters by its sign only
_HUGE = 1 << 14                    # an element beyond 2^_HUGE makes every output that uses it overflow
_LN2F = math.log(2.0)
_ONE = Fraction(1)
_ZERO = Fraction(0)


class _Huge(Exception):
    """An element beyond 2^_HUGE (its outputs overflow)."""


class _Wide(Exception):
    """A denominator interval contains 0 at this precision: try a higher one."""


def _g(P: int) -> int:
    """Guard bits for a computation at precision P (its truncation errors are of the order of P units)."""
    return P.bit_length() + 10


def _shrink(iv: tuple, s: int) -> tuple:
    """An interval at precision Q as an interval at Q − s (outward rounding)."""
    lo, hi = iv
    if s <= 0:
        return lo << -s, hi << -s
    return lo >> s, -((-hi) >> s)


def _ffl(q: Fraction, P: int) -> int:
    """floor(q·2^P)."""
    return (q.numerator << P) // q.denominator


def _fcl(q: Fraction, P: int) -> int:
    """ceil(q·2^P)."""
    return -((-q.numerator << P) // q.denominator)


def _fix(q: Fraction, P: int) -> tuple:
    return _ffl(q, P), _fcl(q, P)


def _imul(a: tuple, b: tuple, P: int) -> tuple:
    c = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(c) >> P, -((-max(c)) >> P)


def _idiv(a: tuple, b: tuple, P: int) -> tuple:
    if b[0] <= 0 <= b[1]:
        raise _Wide
    lo = min((x << P) // y for x in a for y in b)
    hi = max(-((-(x << P)) // y) for x in a for y in b)
    return lo, hi


def _ineg(a: tuple) -> tuple:
    return -a[1], -a[0]


def _iscale(a: tuple, q: Fraction) -> tuple:
    """q·[a] for an exact rational q."""
    n, d = q.numerator, q.denominator
    if n >= 0:
        return (a[0] * n) // d, -((-a[1] * n) // d)
    return (a[1] * n) // d, -((-a[0] * n) // d)


# ======================================================================================================================
# Series with bounded errors
# ======================================================================================================================
def _exp_series(t: int, Q: int) -> tuple:
    """Bounds of 2^Q e^r, r = t·2^-Q, |r| ≤ 1. The terms τ_k = 2^Q r^k/k! are formed by T_k = trunc(T_{k−1} r/k), with
    |T_k − τ_k| ≤ E_k, E_k = ⌊E_{k−1}/k⌋ + 2 (≥ E_{k−1}|r|/k + 1); once T_K = 0, |τ_K| ≤ E_K and the tail
    Σ_{k≥K} |τ_k| ≤ 2E_K (ratio ≤ 1/2)."""
    one = 1 << Q
    S = T = one
    E = err = 0
    k = 1
    while True:
        num = T * t
        d = k << Q
        T = num // d if num >= 0 else -((-num) // d)
        E = E // k + 2
        if T == 0:
            err += 2 * E
            break
        S += T
        err += E
        k += 1
    return S - err, S + err


def _sincos_series(t: int, Q: int) -> tuple:
    """(sin, cos, err): 2^Q sin r and 2^Q cos r up to ±err, r = t·2^-Q, |r| ≤ 1 (terms as in ``_exp_series``)."""
    s, c = 0, 1 << Q
    T = 1 << Q
    E = err = 0
    k = 1
    while True:
        num = T * t
        d = k << Q
        T = num // d if num >= 0 else -((-num) // d)
        E = E // k + 2
        if T == 0:
            err += 2 * E
            break
        sg = 1 if (k // 2) % 2 == 0 else -1          # r^k/k! enters with sign + for k = 0, 1, 4, 5, ...
        if k % 2:
            s += sg * T
        else:
            c += sg * T
        err += E
        k += 1
    return s, c, err


def _ath(u: int, w: int, Q: int, alt: bool = False) -> tuple:
    """Bounds of 2^Q atanh(z) (alt: atan(z)), z = u/w, 0 ≤ u, 2u ≤ w. N_k = ⌊N_{k−1} z²⌋ bounds 2^Q z^(2k+1) within 2
    (|z²| ≤ 1/4), T_k = ⌊N_k/(2k+1)⌋ within 3; once N_K = 0 the tail is below 3: the error is at most 3K + 3."""
    if u == 0:
        return 0, 0
    N = (u << Q) // w
    u2, w2 = u * u, w * w
    S = 0
    k = 0
    while N:
        T = N // (2 * k + 1)
        S += -T if (alt and k % 2) else T
        k += 1
        N = N * u2 // w2
    err = 3 * k + 3
    return S - err, S + err


@functools.lru_cache(maxsize=256)
def _ln2(P: int) -> tuple:
    """Bounds of 2^P ln 2 = 2^(P+1) atanh(1/3)."""
    G = _g(P)
    lo, hi = _ath(1, 3, P + G)
    return _shrink((2 * lo, 2 * hi), G)


@functools.lru_cache(maxsize=256)
def _pi(P: int) -> tuple:
    """Bounds of 2^P π = 2^P (16 atan(1/5) − 4 atan(1/239)) (Machin)."""
    G = _g(P) + 4
    a = _ath(1, 5, P + G, alt=True)
    b = _ath(1, 239, P + G, alt=True)
    return _shrink((16 * a[0] - 4 * b[1], 16 * a[1] - 4 * b[0]), G)


@functools.lru_cache(maxsize=256)
def _ln10(P: int) -> tuple:
    """Bounds of 2^P ln 10 = 2^P (3 ln 2 + 2 atanh(1/9))."""
    G = _g(P) + 2
    l2 = _ln2(P + G)
    a = _ath(1, 9, P + G)
    return _shrink((3 * l2[0] + 2 * a[0], 3 * l2[1] + 2 * a[1]), G)


@functools.lru_cache(maxsize=64)
def _two_over_sqrt_pi(P: int) -> tuple:
    """Bounds of 2^P · 2/√π."""
    G = _g(P)
    Q = P + G
    p = _pi(2 * Q)
    s0 = math.isqrt(p[0])
    s1 = math.isqrt(p[1]) + 1                       # 2^Q √π ∈ [s0, s1]
    num = 1 << (2 * Q + 1)
    return _shrink((num // s1, -((-num) // s0)), G)


def _ln_dy(n: int, e: int, P: int) -> tuple:
    """Bounds of 2^P ln(n·2^e), n > 0: n·2^e = (n/2^K)·2^(e+K) with n/2^K in [1/√2, √2), ln = 2 atanh((n − 2^K)/(n +
    2^K)) + (e + K) ln 2, |(n − 2^K)/(n + 2^K)| < 0.18."""
    K = n.bit_length()
    if 2 * n * n < 1 << (2 * K):
        K -= 1
    E1 = e + K
    u, w = n - (1 << K), n + (1 << K)
    if u == 0 and E1 == 0:
        return 0, 0
    G = _g(P) + E1.bit_length() if E1 else _g(P)
    Q = P + G
    a = _ath(abs(u), w, Q)
    if u < 0:
        a = _ineg(a)
    lo, hi = 2 * a[0], 2 * a[1]
    if E1:
        l0, l1 = _ln2(Q)
        lo += E1 * (l0 if E1 > 0 else l1)
        hi += E1 * (l1 if E1 > 0 else l0)
    return _shrink((lo, hi), G)


def _ln_fr(q: Fraction, P: int) -> tuple:
    """Bounds of 2^P ln q for a positive dyadic q."""
    d = q.denominator
    return _ln_dy(q.numerator, -(d.bit_length() - 1), P)


def _exp_fr(y: Fraction, P: int) -> tuple:
    """Bounds of 2^P e^y for an exact rational y: y = k ln 2 + r (|r| ≤ 0.35), e^y = 2^k e^r. (0, 1) where e^y is below
    2^-P; ``_Huge`` beyond 2^_HUGE."""
    if y == 0:
        return 1 << P, 1 << P
    num, den = y.numerator, y.denominator
    if num.bit_length() - den.bit_length() > 20:          # |y| > 2^19
        if y > 0:
            raise _Huge
        return 0, 1
    k = round((num / den) / _LN2F)
    if k + 2 <= -P:                                       # e^y < 2^(k+1) ≤ 2^(-P-1)
        return 0, 1
    if k > _HUGE:
        raise _Huge
    Q = max(P + k, 0) + _g(P)
    Q2 = Q + abs(k).bit_length() + _g(Q)
    l0, l1 = _ln2(Q2)
    yl = (num << Q2) // den
    yh = -((-num << Q2) // den)
    if k >= 0:
        rl, rh = yl - k * l1, yh - k * l0
    else:
        rl, rh = yl - k * l0, yh - k * l1
    rl, rh = _shrink((rl, rh), Q2 - Q)
    one = 1 << Q
    if not (-one <= rl and rh <= one):                    # pragma: no cover - |r| ≤ ln 2 / 2 + a rounding of k
        raise _Wide
    lo = _exp_series(rl, Q)[0]
    hi = _exp_series(rh, Q)[1]
    return _shrink((max(lo, 0), hi), Q - P - k)


def _sqrt_fr(W: Fraction, P: int) -> tuple:
    """Bounds of 2^P √W, W ≥ 0."""
    c0 = (W.numerator << (2 * P)) // W.denominator
    c1 = -((-W.numerator << (2 * P)) // W.denominator)
    s = math.isqrt(c1)
    return math.isqrt(c0), (s if s * s == c1 else s + 1)


def _square_root(W: Fraction):
    """√W if W is the square of a rational, else None."""
    if W < 0:
        return None
    a, b = math.isqrt(W.numerator), math.isqrt(W.denominator)
    if a * a == W.numerator and b * b == W.denominator:
        return Fraction(a, b)
    return None


def _atan_fr(q: Fraction, P: int) -> tuple:
    """Bounds of 2^P atan q: atan q = π/2 − atan(1/q) for q > 1, atan(1/2) + atan((2q − 1)/(2 + q)) for 1/2 < q ≤ 1,
    the series for q ≤ 1/2."""
    if q == 0:
        return 0, 0
    if q < 0:
        return _ineg(_atan_fr(-q, P))
    G = _g(P) + 2
    Q = P + G
    if q > 1:
        a = _atan_fr(1 / q, Q)
        p = _pi(Q)
        return _shrink(((p[0] >> 1) - a[1], -((-p[1]) >> 1) - a[0]), G)
    if 2 * q > 1:
        z = (2 * q - 1) / (2 + q)
        h = _ath(1, 2, Q, alt=True)
        a = _ath(z.numerator, z.denominator, Q, alt=True)
        return _shrink((h[0] + a[0], h[1] + a[1]), G)
    return _shrink(_ath(q.numerator, q.denominator, Q, alt=True), G)


def _atan_iv(lo: Fraction, hi: Fraction, P: int) -> tuple:
    """Bounds of 2^P atan over [lo, hi] (increasing)."""
    return _atan_fr(lo, P)[0], _atan_fr(hi, P)[1]


@functools.lru_cache(maxsize=4096)
def _sincos(x: float, P: int) -> tuple:
    """Bounds of 2^P sin x and 2^P cos x: x = k π/2 + r with π known to the precision that |x| requires, the series at
    the lower end of the interval of r, widened by its width (|sin′|, |cos′| ≤ 1)."""
    X = Fraction(x)
    G = _g(P) + 4
    Q = P + G
    Q2 = Q + max(math.frexp(x)[1], 0) + 8
    p = _pi(Q2 + 1)
    h0, h1 = p                                           # 2^Q2 π/2 ∈ [h0/2, h1/2]: work at Q2 + 1
    xl, xh = _fix(X, Q2 + 1)
    k = round(Fraction(xl + xh, h0 + h1) * 2)            # nearest integer to x/(π/2) (up to the width of π)
    if k >= 0:
        rl, rh = 2 * xl - k * h1, 2 * xh - k * h0
    else:
        rl, rh = 2 * xl - k * h0, 2 * xh - k * h1         # r·2^(Q2+2)
    rl, rh = _shrink((rl, rh), Q2 + 2 - Q)
    if not (-(1 << Q) <= rl and rh <= 1 << Q):           # pragma: no cover - |r| ≤ π/4 + a rounding
        raise _Wide
    s, c, err = _sincos_series(rl, Q)
    w = err + (rh - rl)
    S, C = (s - w, s + w), (c - w, c + w)
    q = k % 4
    if q == 1:
        S, C = C, _ineg(S)
    elif q == 2:
        S, C = _ineg(S), _ineg(C)
    elif q == 3:
        S, C = _ineg(C), S
    return _shrink(S, G), _shrink(C, G)


def _erf_series(a: Fraction, P: int) -> tuple:
    """Bounds of 2^P erf a, a > 0: erf a = (2/√π) e^(−a²) S, S = Σ_n 2^n a^(2n+1)/(2n+1)!! (positive terms, ratio
    ρ_n = 2a²/(2n+1)); T_n = ⌊T_{n−1} ρ_n⌋ within E_n = ⌈E_{n−1} ρ_n⌉ + 1; stopped once T_n = 0 and ρ ≤ 1/2 from there
    (tail ≤ 2E_n). S grows to about e^(a²): the precision is raised by 1.45 a² bits."""
    a2 = a * a
    A, D = a2.numerator, a2.denominator
    extra = int(1.45 * float(a2)) + 8
    G = _g(P) + extra
    Q = P + G
    T = _ffl(a, Q)
    E = 1
    S, err = T, E
    n = 0
    while True:
        n += 1
        d = D * (2 * n + 1)
        T = (T * 2 * A) // d
        E = (E * 2 * A + d - 1) // d + 1
        if T == 0 and 4 * A <= D * (2 * n + 1):
            err += 2 * E
            break
        S += T
        err += E
    sv = (max(S - err, 0), S + err)
    ev = _exp_fr(-a2, Q)
    tv = _two_over_sqrt_pi(Q)
    lo = (sv[0] * ev[0] * tv[0]) >> (2 * Q)
    hi = -((-(sv[1] * ev[1] * tv[1])) >> (2 * Q))
    return _shrink((lo, hi), G)


def _erfc_bound(a: Fraction, P: int) -> int:
    """An integer ≥ 2^P erfc a for a > 0: erfc a < e^(−a²)/(a√π) < e^(−a²)/a."""
    e = _exp_fr(-a * a, P + 4)[1]
    return -((-(e * a.denominator)) // (a.numerator << 4)) + 1


def _erf_pos(a: Fraction, P: int) -> tuple:
    if a >= 6:                                           # erfc a < e^(−36)/6 < 2^-54: [1 − bound, 1]
        b = _erfc_bound(a, P)
        return (1 << P) - b, 1 << P
    return _erf_series(a, P)


def _erfc_pos(a: Fraction, P: int) -> tuple:
    if a >= 1 and a * a > Fraction(6932, 10000) * (P + 8):    # erfc a < e^(−a²) < 2^-(P+8) (ln 2 < 0.6932)
        return 0, 1
    b = _erfc_bound(a, P)
    if b <= 1:
        return 0, 1
    e = _erf_series(a, P)
    return (1 << P) - e[1], (1 << P) - e[0]


# ======================================================================================================================
# Exact rational powers
# ======================================================================================================================
def _root(n: int, F: int):
    """The integer w with w^(2^F) = n, if any (n ≥ 1)."""
    for _ in range(F):
        r = math.isqrt(n)
        if r * r != n:
            return None
        n = r
    return n


def rational_power(B: float, a: float):
    """B^a as a Fraction when it is rational and of moderate size, else None (B > 0, a a float). B = n·2^e (n odd),
    a = p/2^F (p odd): B^a is rational iff n is a 2^F-th power w^(2^F) and 2^F divides e·p; then B^a = w^p·2^(ep/2^F).
    None also when |p|·bitlen(w) or |e·a| exceed 2^16 (B^a may then be rational, of a numerator or a denominator too
    large to form; it is computed as a transcendental power, from bounds, which also end since it is not a float)."""
    qa = Fraction(a)
    p, q = qa.numerator, qa.denominator
    F = q.bit_length() - 1
    qb = Fraction(B)
    nb, db = qb.numerator, qb.denominator
    eb = -(db.bit_length() - 1)
    t = (nb & -nb).bit_length() - 1
    nb >>= t
    eb += t
    if (eb * p) % q:
        return None
    w = _root(nb, F) if F <= 64 else (1 if nb == 1 else None)
    if w is None:
        return None
    ex = eb * p // q
    if abs(ex) > 1 << 16 or (w != 1 and abs(p) * w.bit_length() > 1 << 16):
        return None
    v = Fraction(w) ** p
    return v * (Fraction(2) ** ex)


# ======================================================================================================================
# Elements of a basis, and the correctly rounded sum Σ c_j B_j
# ======================================================================================================================
class _El:
    """One real number B = 2^shift · B̃: exact (a Fraction, shift 0), or B̃ bounded at any precision by ``fn(P) -> (lo,
    hi)``; ``mag``: an estimate of log2|B̃| (only for the starting precision); ``shift``: an exact integer scale, so that
    a factor such as e^y is bounded relative to its own size; ``sgn``: the sign of B (used only when |B| < 2^-(2^16),
    where B is never bounded: its sign and that bound suffice)."""

    __slots__ = ("exact", "fn", "mag", "shift", "sgn", "_cache")

    def __init__(self, exact=None, fn=None, mag=0, shift=0, sgn=1):
        self.exact = exact
        self.fn = fn
        self.mag = mag
        self.shift = shift
        self.sgn = sgn
        self._cache = {}

    def bounds(self, P: int) -> tuple:
        b = self._cache.get(P)
        if b is None:
            b = self.fn(P)
            self._cache[P] = b
        return b


def _exact_el(q) -> _El:
    return _El(exact=Fraction(q))


def _lg(q: Fraction) -> int:
    return q.numerator.bit_length() - q.denominator.bit_length()


def _rn_fr(q: Fraction) -> float:
    if q == 0:
        return 0.0
    from ._certified import _rn1

    return _rn1(q.numerator, q.denominator, 0)


def _mag(f) -> int:
    try:
        f = float(f)
    except (OverflowError, ValueError):
        return 0
    if f == 0.0 or not math.isfinite(f):
        return 0
    return math.frexp(f)[1]


def _pow2(k: int) -> Fraction:
    return Fraction(1 << k) if k >= 0 else Fraction(1, 1 << -k)


_TINY_BOUNDED = 1 << 19        # below 2^-(2^19), the bounds of a factor are not formed (their exponent itself is huge)


def _tiny_sign(tiny: list, what: str) -> int:
    """The sign of Σ c_j B_j over terms below 2^-(2^16) (``tiny``: (c_j·sign B_j, c_j, B_j)): the common sign of the
    terms if they have one; else that of the sum S̃ of the terms of the largest scale 2^k (S̃ = Σ c_j B̃_j over them,
    bounded at growing precision until its bounds exclude 0), when |S̃| exceeds the bound Σ |c_j| 2^(24 − (k − k_j))
    of the others; else ``UncertifiedError``."""
    if all(t > 0 for t, _, _ in tiny):
        return 1
    if all(t < 0 for t, _, _ in tiny):
        return -1
    top = max(e.shift for _, _, e in tiny)
    group = [(c, e) for _, c, e in tiny if e.shift == top]
    rest = _ZERO
    for _, c, e in tiny:
        if e.shift != top:
            rest += abs(c) * _pow2(24 - min(top - e.shift, _TINY))
    if top >= -_TINY_BOUNDED:
        P = 64
        while P <= _PMAX:
            try:
                L = H = _ZERO
                for c, e in group:
                    lo, hi = e.bounds(P)
                    if c > 0:
                        L += c * lo
                        H += c * hi
                    else:
                        L += c * hi
                        H += c * lo
                L, H = L / (1 << P), H / (1 << P)
                if L > rest:
                    return 1
                if H < -rest:
                    return -1
            except _Wide:
                pass
            P += P // 2 + 16
    raise UncertifiedError(f"certified mode: {what} could not be rounded correctly (terms far below the smallest "
                           "float, of opposite signs, whose sum did not separate from zero)")


def round_sum(els: list, coefs: list, est=None, what: str = "this operation") -> float:
    """The float nearest to Σ_j c_j B_j (c_j exact rationals). Exact elements enter exactly; for the others, c_j 2^shift
    times the bounds of B̃_j at precision P, until both bounds of the sum round to the same float (sign of zero
    included). When no term is above 2^-(2^16), the terms enter by their sign and the bound |B̃| < 2^24 only (the
    coefficients that the rules form are far above 2^-(2^15)); next to a term above that scale, the terms down to
    2^-(2^19) are bounded like it, those below by |B̃| < 2^24 at 2^-(2^19). When terms below 2^-(2^16) alone have
    opposite signs, the sign of their sum
    is that of the terms of the largest scale, decided from their bounds, provided they outweigh the others. A term
    beyond 2^(2^14) makes the output overflow."""
    Fe = _ZERO
    inex = []
    tlo = thi = _ZERO
    tiny = []
    for c, e in zip(coefs, els):
        if not c:
            continue
        if e.exact is not None:
            if e.exact:
                Fe += c * e.exact
        elif e.shift > _HUGE:
            raise NonFiniteError(f"certified mode: {what} overflows (a factor beyond 2^{_HUGE})")
        elif e.shift < -_TINY:
            tiny.append((c * e.sgn, c, e))
        else:
            inex.append((c * _pow2(e.shift), e))
    if tiny and inex:
        # next to a bounded term (scale ≥ 2^-(2^16)), a term just below the threshold is bounded too: its crude bound
        # |c| 2^(24 − 2^16) could exceed the bounded term and hide the sign of a result far below the smallest float
        for t, c, e in tiny:
            if e.shift >= -_TINY_BOUNDED:
                inex.append((c * _pow2(e.shift), e))
            else:
                b = abs(t) * _pow2(24 - _TINY_BOUNDED)      # |c B| < |c| 2^(24 − 2^19)
                if t > 0:
                    thi += b
                else:
                    tlo -= b
    elif tiny:
        for t, _, _ in tiny:
            b = abs(t) * _pow2(24 - _TINY)                  # |c B| < |c| 2^(24 − 2^16)
            if t > 0:
                thi += b
            else:
                tlo -= b
        # Fe plus terms of one sign s and total size below thi − tlo: the same float as Fe + s·2^-d as soon as no
        # rounding boundary (a multiple of 2^-1076) lies within thi − tlo of Fe, which holds when thi − tlo < 2^-d,
        # d = bits of the denominator of Fe + 1080
        sg = _tiny_sign(tiny, what)
        d = Fe.denominator.bit_length() + 1080
        if thi - tlo >= _pow2(-d):                              # pragma: no cover - coefficients beyond 2^60000
            raise UncertifiedError(f"certified mode: {what} could not be rounded correctly")
        if Fe == 0:
            return math.copysign(0.0, sg)
        return _rn_fr(Fe + sg * _pow2(-d))
    if not inex:
        return _rn_fr(Fe)
    lc = max(_lg(c) for c, _ in inex)
    out = est if est is not None else max(_lg(c) + e.mag for c, e in inex)
    P = min(max(64 + lc - out, 64), 4096)
    while True:
        try:
            dens = [c.denominator for c, _ in inex]
            D = 1
            for d in set(dens):
                D *= d
            Ln = Hn = 0
            for c, e in inex:
                lo, hi = e.bounds(P)
                m = c.numerator * (D // c.denominator)
                if m > 0:
                    Ln += m * lo
                    Hn += m * hi
                else:
                    Ln += m * hi
                    Hn += m * lo
            den = D << P
            L = Fe + Fraction(Ln, den) + tlo
            H = Fe + Fraction(Hn, den) + thi
            rl, rh = _rn_fr(L), _rn_fr(H)
            if rl == rh and math.copysign(1.0, rl) == math.copysign(1.0, rh):
                return rl
        except _Wide:
            pass
        except _Huge:
            raise NonFiniteError(f"certified mode: {what} overflows (an intermediate value beyond 2^{_HUGE})") from None
        P += P // 2 + 16
        if P > _PMAX:
            raise UncertifiedError(f"certified mode: {what} could not be rounded correctly (its bounds did not "
                                   f"separate at {_PMAX} bits)")


# ======================================================================================================================
# Points: the basis of a function at the nominal values, and the rows of its value and its derivatives
# ======================================================================================================================
class Point:
    """``els``: the basis; ``v``: the value (coefficients on the basis); ``g``: one row per operand (first
    derivatives); ``h``: {(i, j): row} for i ≤ j, the coefficient of Γ[x_i, x_j] in A (½ f_ii, f_ij); ``vest``:
    log2|value| (estimate), ``name``: for the messages; ``zero``: the signed zero that IEEE 754 gives to the
    operation, used when the value is an exact zero (None: +0)."""

    __slots__ = ("els", "v", "g", "h", "vest", "name", "zero")

    def __init__(self, els, v, g, h, vest=None, name="this function"):
        self.els, self.v, self.g, self.h, self.vest, self.name = els, v, g, h, vest, name
        self.zero = None


def _with_zero(pt: Point, ieee) -> Point:
    """``pt`` with the signed zero of the IEEE value ``ieee`` of the operation, when that value is a zero."""
    try:
        z = float(ieee)
    except (OverflowError, ValueError, TypeError):
        return pt
    if z == 0.0:
        pt.zero = z
    return pt


def _value_is_exact_zero(pt: Point) -> bool:
    """The value Σ v_j B_j is exactly 0 by its exact elements alone (not a value that underflows)."""
    total = _ZERO
    for c, e in zip(pt.v, pt.els):
        if c:
            if e.exact is None:
                return False
            total += c * e.exact
    return total == 0


def _F(v) -> Fraction:
    return Fraction(v)


def _zero_rows(J: int, n: int):
    z = [_ZERO] * J
    h = {(i, j): z for i in range(n) for j in range(i, n)}
    return [z] * n, h


def _odd_el(x: float, fn_pos, mag):
    """An element f(x) of an odd f, from the bounds of f(|x|)."""
    a = Fraction(abs(x))
    if x > 0:
        return _El(fn=lambda P: fn_pos(a, P), mag=mag)
    return _El(fn=lambda P: _ineg(fn_pos(a, P)), mag=mag)


def _est(f, *args):
    with np.errstate(all="ignore"):
        try:
            return _mag(f(*args))
        except (OverflowError, ValueError):
            return 0


def _exp_shift(y: Fraction) -> int:
    """An integer k near y/ln 2 (e^y = 2^k e^r, |r| ≤ 1): the scale of e^y; ±2^40 beyond (never bounded)."""
    if _lg(abs(y)) > 40:
        return (1 << 40) if y > 0 else -(1 << 40)
    return round(float(y) / _LN2F)


def _exp_el(y: Fraction) -> _El:
    """e^y as 2^k · (e^y 2^-k)."""
    if y == 0:
        return _exact_el(1)
    k = _exp_shift(y)
    return _El(fn=lambda P: _exp_fr(y, P - k), mag=0, shift=k)


def _sincos_els(x: float):
    if x == 0.0:
        return _exact_el(0), _exact_el(1)
    S = _El(fn=lambda P: _sincos(x, P)[0], mag=_est(math.sin, x))
    C = _El(fn=lambda P: _sincos(x, P)[1], mag=_est(math.cos, x))
    return S, C


def _sqrt_el(W: Fraction) -> _El:
    r = _square_root(W)
    if r is not None:
        return _El(exact=r)
    return _El(fn=lambda P: _sqrt_fr(W, P), mag=_lg(W) // 2)


def _value_point(name: str, els, v, n=1, vest=None) -> Point:
    g, h = _zero_rows(len(els), n)
    return Point(els, v, g, h, vest, name)


def point(name: str, x: float, singular: bool = False) -> Point:
    """The point of a one-argument function at x (``singular``: a point where it is not differentiable and the
    argument is errorless: the value only, the derivatives taken as 0). An exact zero value carries the sign that
    IEEE 754 gives to the function at x (f(±0) = ±0 for an odd f, sqrt(−0) = −0)."""
    with np.errstate(all="ignore"):
        try:
            ieee = _VALUE[name](x)
        except (OverflowError, ValueError):
            ieee = None
    return _with_zero(_point(name, x, singular), ieee)


def _point(name: str, x: float, singular: bool) -> Point:
    X = Fraction(x)
    Z = _ZERO
    vest = _est(_VALUE[name], x)
    if singular:
        if name in ("sqrt", "abs", "acosh") or (name == "acos" and x == 1.0):
            return _value_point(name, [_exact_el(0)], [_ONE])
        if name == "acos":                                 # x = −1: π
            return _value_point(name, [_El(fn=_pi, mag=2)], [_ONE])
        if name == "asin":                                 # ±π/2
            return _value_point(name, [_El(fn=_pi, mag=2)], [Fraction(1 if x > 0 else -1, 2)])
        raise AssertionError(name)                          # pragma: no cover
    if name == "exp":
        E = _exp_el(X)
        return Point([E], [_ONE], [[_ONE]], {(0, 0): [Fraction(1, 2)]}, vest, name)
    if name == "expm1":
        E = _exp_el(X)
        return Point([E, _exact_el(1)], [_ONE, -_ONE], [[_ONE, Z]], {(0, 0): [Fraction(1, 2), Z]}, vest, name)
    if name in ("sin", "cos"):
        S, C = _sincos_els(x)
        if name == "sin":
            return Point([S, C], [_ONE, Z], [[Z, _ONE]], {(0, 0): [Fraction(-1, 2), Z]}, vest, name)
        return Point([S, C], [Z, _ONE], [[-_ONE, Z]], {(0, 0): [Z, Fraction(-1, 2)]}, vest, name)
    if name == "tan":
        if x == 0.0:
            els = [_exact_el(0), _exact_el(1), _exact_el(0)]
        else:
            def tan(P, k):
                G = _g(P)
                S, C = _sincos(x, P + G)
                Q = P + G
                if k == 0:
                    r = _idiv(S, C, Q)
                elif k == 1:
                    r = _idiv((1 << Q, 1 << Q), _imul(C, C, Q), Q)
                else:
                    r = _idiv(S, _imul(_imul(C, C, Q), C, Q), Q)
                return _shrink(r, G)
            t = _est(math.tan, x)
            els = [_El(fn=lambda P: tan(P, 0), mag=t), _El(fn=lambda P: tan(P, 1), mag=max(2 * t, 0)),
                   _El(fn=lambda P: tan(P, 2), mag=t + max(2 * t, 0))]
        return Point(els, [_ONE, Z, Z], [[Z, _ONE, Z]], {(0, 0): [Z, Z, _ONE]}, vest, name)
    if name in ("sinh", "cosh"):
        if x == 0.0:
            els = [_exact_el(0), _exact_el(1)]
        else:
            def hyp(P, sgn):
                a, b = _exp_fr(X, P + 1), _exp_fr(-X, P + 1)
                if sgn > 0:
                    return _shrink((a[0] + b[0], a[1] + b[1]), 2)
                return _shrink((a[0] - b[1], a[1] - b[0]), 2)
            mg = int(abs(x) / _LN2F) - 1
            sm = _est(math.sinh, x) if abs(x) < 700 else mg
            els = [_El(fn=lambda P: hyp(P, -1), mag=sm), _El(fn=lambda P: hyp(P, 1), mag=max(mg, 0))]
        if name == "sinh":
            return Point(els, [_ONE, Z], [[Z, _ONE]], {(0, 0): [Fraction(1, 2), Z]}, vest, name)
        return Point(els, [Z, _ONE], [[_ONE, Z]], {(0, 0): [Z, Fraction(1, 2)]}, vest, name)
    if name == "tanh":
        if x == 0.0:
            els = [_exact_el(0), _exact_el(1), _exact_el(0)]
        else:
            sg = 1 if x > 0 else -1
            y2 = -2 * abs(X)                               # E = e^(−2|x|) ≤ 1; sech² = 4E/(1 + E)², scaled by 2^k
            ks = _exp_shift(y2)
            k4 = _exp_shift(2 * y2)                        # W = sech² (1 − tanh|x|) = 8E²/(1 + E)³, scaled by 2^k4

            def th(P, k):
                G = _g(P) + 2
                Q = P + G
                e = _exp_fr(y2, Q)
                one = 1 << Q
                t = _idiv((one - e[1], one - e[0]), (one + e[0], one + e[1]), Q)      # tanh |x|
                if k == 0:
                    r = t if sg > 0 else _ineg(t)
                else:
                    d2 = _imul((one + e[0], one + e[1]), (one + e[0], one + e[1]), Q)       # (1 + E)²
                    if k == 1:
                        es = _exp_fr(y2, Q - ks)
                        r = _idiv((4 * es[0], 4 * es[1]), d2, Q)
                    else:
                        es = _exp_fr(2 * y2, Q - k4)
                        r = _idiv((8 * es[0], 8 * es[1]), _imul(d2, (one + e[0], one + e[1]), Q), Q)
                return _shrink(r, G)
            els = [_El(fn=lambda P: th(P, 0), mag=_est(math.tanh, x)), _El(fn=lambda P: th(P, 1), mag=2, shift=ks),
                   _El(fn=lambda P: th(P, 2), mag=3, shift=k4)]
            # ½ f″ = −tanh x sech² x = −sg (sech² − W): the cancellation of A sech² − Γ tanh sech² is exact on the basis
            return Point(els, [_ONE, Z, Z], [[Z, _ONE, Z]], {(0, 0): [Z, -sg * _ONE, sg * _ONE]}, vest, name)
        return Point(els, [_ONE, Z, Z], [[Z, _ONE, Z]], {(0, 0): [Z, Z, -_ONE]}, vest, name)
    if name in ("asin", "acos"):
        w = (1 - X) * (1 + X)
        SQ = _sqrt_el(w)
        if name == "asin":
            if x == 0.0:
                V = _exact_el(0)
            else:
                def asin_pos(a, P):
                    G = _g(P) + 8
                    s = _sqrt_fr((1 - a) * (1 + a), P + G)          # 2^(P+G) √(1 − a²) ∈ s, s[0] > 0
                    if s[0] == 0:
                        raise _Wide
                    return _atan_iv(a * (1 << (P + G)) / s[1], a * (1 << (P + G)) / s[0], P)
                V = _odd_el(x, asin_pos, vest)
            sgn = _ONE
        else:
            def acos_v(P):
                G = _g(P) + 8
                s = _sqrt_fr((1 - X) / (1 + X), P + G)
                a = _atan_iv(Fraction(s[0], 1 << (P + G)), Fraction(s[1], 1 << (P + G)), P)
                return 2 * a[0], 2 * a[1]
            V = _El(fn=acos_v, mag=vest)
            sgn = -_ONE
        return Point([V, SQ], [_ONE, Z], [[Z, sgn / w]], {(0, 0): [Z, sgn * X / (2 * w * w)]}, vest, name)
    if name == "atan":
        V = _exact_el(0) if x == 0.0 else _El(fn=lambda P: _atan_fr(X, P), mag=vest)
        d = 1 + X * X
        return Point([V, _exact_el(1)], [_ONE, Z], [[Z, 1 / d]], {(0, 0): [Z, -X / (d * d)]}, vest, name)
    if name in ("asinh", "acosh"):
        W = X * X + 1 if name == "asinh" else X * X - 1
        SQ = _sqrt_el(W)

        def arc_pos(a, P, W1):
            G = _g(P) + 8
            Q = P + G
            s = _sqrt_fr(W1, Q)
            lo = _ln_dy(_ffl(a, Q) + s[0], -Q, P)[0]
            hi = _ln_dy(_fcl(a, Q) + s[1], -Q, P)[1]
            return lo, hi
        if name == "asinh":
            V = _exact_el(0) if x == 0.0 else _odd_el(x, lambda a, P: arc_pos(a, P, a * a + 1), vest)
            c2 = -X / (2 * W * W)
        else:
            V = _El(fn=lambda P: arc_pos(X, P, W), mag=vest)
            c2 = -X / (2 * W * W)
        return Point([V, SQ], [_ONE, Z], [[Z, 1 / W]], {(0, 0): [Z, c2]}, vest, name)
    if name == "atanh":
        w = 1 - X * X
        if x == 0.0:
            V = _exact_el(0)
        else:
            def atanh_pos(a, P):
                if 2 * a <= 1:
                    G = _g(P)
                    return _shrink(_ath(a.numerator, a.denominator, P + G), G)
                G = _g(P) + 2
                u = _ln_fr(1 + a, P + G)
                v = _ln_fr(1 - a, P + G)
                return _shrink((u[0] - v[1], u[1] - v[0]), G + 1)
            V = _odd_el(x, atanh_pos, vest)
        return Point([V, _exact_el(1)], [_ONE, Z], [[Z, 1 / w]], {(0, 0): [Z, X / (w * w)]}, vest, name)
    if name == "log1p":
        V = _exact_el(0) if x == 0.0 else _El(fn=lambda P: _ln_fr(1 + X, P), mag=vest)
        d = 1 + X
        return Point([V, _exact_el(1)], [_ONE, Z], [[Z, 1 / d]], {(0, 0): [Z, -1 / (2 * d * d)]}, vest, name)
    if name in ("log2", "log10"):
        lnb = _ln2 if name == "log2" else _ln10
        b = 2 if name == "log2" else 10
        k = _exact_log(X, b)
        if k is not None:
            V = _exact_el(k)
        else:
            def lg(P):
                G = _g(P) + 4
                Q = P + G
                return _shrink(_idiv(_ln_fr(X, Q), lnb(Q), Q), G)
            V = _El(fn=lg, mag=vest)

        def inv(P):
            G = _g(P) + 2
            Q = P + G
            return _shrink(_idiv((1 << Q, 1 << Q), lnb(Q), Q), G)
        IL = _El(fn=inv, mag=0 if b == 2 else -1)
        return Point([V, IL], [_ONE, Z], [[Z, 1 / X]], {(0, 0): [Z, -1 / (2 * X * X)]}, vest, name)
    if name == "sqrt":
        R = _sqrt_el(X)
        return Point([R], [_ONE], [[1 / (2 * X)]], {(0, 0): [-1 / (8 * X * X)]}, vest, name)
    if name in ("erf", "erfc"):
        if x == 0.0:
            V = _exact_el(0 if name == "erf" else 1)
        elif name == "erf":
            V = _odd_el(x, _erf_pos, vest)
        else:
            a = abs(X)
            if x > 0:
                V = _El(fn=lambda P: _erfc_pos(a, P), mag=vest)
            else:
                V = _El(fn=lambda P: (lambda e: ((1 << P) + e[0], (1 << P) + e[1]))(_erf_pos(a, P)), mag=1)
        x2 = X * X

        kg = _exp_shift(-x2)

        def gfn(P):
            G = _g(P) + 2
            Q = P + G
            return _shrink(_imul(_exp_fr(-x2, Q - kg), _two_over_sqrt_pi(Q), Q), G)
        Gel = _El(fn=gfn, mag=1, shift=kg)
        s = _ONE if name == "erf" else -_ONE
        return Point([V, Gel], [_ONE, Z], [[Z, s]], {(0, 0): [Z, -s * X]}, vest, name)
    if name == "abs":
        return Point([_exact_el(1)], [abs(X)], [[Fraction(1 if x > 0 else -1)]], {(0, 0): [Z]}, vest, name)
    raise AssertionError(name)                              # pragma: no cover


def _exact_log(X: Fraction, b: int):
    """log_b X if it is an integer (X = b^k), else None."""
    if X.numerator == 1 or X.denominator == 1:
        if b == 2:
            n, d = X.numerator, X.denominator
            if n == 1 and d & (d - 1) == 0:
                return -(d.bit_length() - 1)
            if d == 1 and n & (n - 1) == 0:
                return n.bit_length() - 1
            return None
        if X.denominator == 1:
            n, k = X.numerator, 0
            while n % 10 == 0:
                n //= 10
                k += 1
            return k if n == 1 else None
    return None


def point2(name: str, a: float, b: float, origin: bool = False) -> Point:
    """atan2(a, b) (a the ordinate) or hypot(a, b); ``origin``: both are 0 and errorless (value only). An exact zero
    value carries the sign that IEEE 754 gives (atan2(±0, x > 0) = ±0, atan2(±0, +0) = ±0)."""
    with np.errstate(all="ignore"):
        ieee = _VALUE[name](a, b)
    return _with_zero(_point2(name, a, b, origin), ieee)


def _point2(name: str, a: float, b: float, origin: bool) -> Point:
    A, B = Fraction(a), Fraction(b)
    Z = _ZERO
    if origin:                                            # atan2: ±0 or ±π (the signs of the zeros, as IEEE 754)
        v = float(np.arctan2(a, b)) if name == "atan2" else 0.0
        if v == 0.0:
            return _value_point(name, [_exact_el(0)], [_ONE], n=2)
        return _value_point(name, [_El(fn=_pi, mag=2)], [Fraction(1 if v > 0 else -1)], n=2)
    W = A * A + B * B
    vest = _est(_VALUE[name], a, b)
    if name == "atan2":
        if a == 0.0 and b > 0:
            V = _exact_el(0)
        elif b == 0.0:
            V = _El(fn=lambda P: _shrink(_pi(P + 1), 2) if a > 0 else _ineg(_shrink(_pi(P + 1), 2)), mag=1)
        else:
            q = A / B

            def ang(P):
                G = _g(P) + 2
                Q = P + G
                t = _atan_fr(q, Q)
                if b < 0:                                  # + π above the cut (a ≥ +0), − π below (a ≤ −0)
                    p = _pi(Q)
                    t = (t[0] + p[0], t[1] + p[1]) if math.copysign(1.0, a) > 0 else (t[0] - p[1], t[1] - p[0])
                return _shrink(t, G)
            V = _El(fn=ang, mag=vest)
        W2 = W * W
        return Point([V, _exact_el(1)], [_ONE, Z], [[Z, B / W], [Z, -A / W]],
                     {(0, 0): [Z, -A * B / W2], (0, 1): [Z, (A * A - B * B) / W2], (1, 1): [Z, A * B / W2]},
                     vest, name)
    R = _sqrt_el(W)
    W2 = W * W
    return Point([R], [_ONE], [[A / W], [B / W]],
                 {(0, 0): [B * B / (2 * W2)], (0, 1): [-A * B / W2], (1, 1): [A * A / (2 * W2)]}, vest, name)


def _pow_els(Bf: float, af: float):
    """[B^a, B^a ln B, B^a ln² B] for B > 0."""
    if Bf == 1.0:
        return [_exact_el(1), _exact_el(0), _exact_el(0)]
    B, a = Fraction(Bf), Fraction(af)
    t = af * math.log2(Bf)
    sh = round(t) if math.isfinite(t) and abs(t) < 2.0**40 else ((1 << 40) if t > 0 else -(1 << 40))
    r = rational_power(Bf, af)
    lmag = _mag(math.log(Bf))
    lsg = 1 if Bf > 1.0 else -1

    def lnb(P):
        return _ln_fr(B, P)

    def V(P):                                               # B^a 2^-sh = e^(a ln B) 2^-sh
        G = _g(P) + 4
        Qe = P + G
        QL = Qe + max(_lg(abs(a)), 0) + 4
        y = _iscale(lnb(QL), a)                             # a ln B at QL, within |a| 2^-QL
        lo = _exp_fr(Fraction(y[0], 1 << QL), Qe - sh)[0]
        hi = _exp_fr(Fraction(y[1], 1 << QL), Qe - sh)[1]
        return _shrink((lo, hi), G)
    Vel = _El(exact=r) if r is not None else _El(fn=V, mag=0, shift=sh)

    def VL(P, k):
        G = _g(P) + 4
        Q = P + G
        v = (_fix(r * _pow2(-sh), Q) if r is not None else Vel.bounds(Q))
        L = lnb(Q)
        out = _imul(v, L, Q)
        if k == 2:
            out = _imul(out, L, Q)
        return _shrink(out, G)
    return [Vel, _El(fn=lambda P: VL(P, 1), mag=lmag, shift=sh, sgn=lsg),
            _El(fn=lambda P: VL(P, 2), mag=2 * lmag, shift=sh)]


def point_qpow(x: float, y: float) -> Point:
    """x ** y, both operands (x > 0): f_x = (y/x) V, f_y = V ln x, ½f_xx = y(y − 1)/(2x²) V, f_xy = V/x + (y/x) V ln x,
    ½f_yy = ½ V ln² x, V = x^y."""
    X, Y = Fraction(x), Fraction(y)
    Z = _ZERO
    els = _pow_els(x, y)
    vest = _est(np.power, x, y)
    return Point(els, [_ONE, Z, Z], [[Y / X, Z, Z], [Z, _ONE, Z]],
                 {(0, 0): [Y * (Y - 1) / (2 * X * X), Z, Z], (0, 1): [1 / X, Y / X, Z], (1, 1): [Z, Z, Fraction(1, 2)]},
                 vest, "x ** y")


def point_fpow(x: float, p: float, singular: bool = False) -> Point:
    """x ** p for a number p (x > 0; x < 0 for an integer p, by (−1)^p |x|^p; x = 0 errorless: 0):
    f′ = (p/x) x^p, ½f″ = p(p − 1)/(2x²) x^p."""
    if singular:                                         # x = ±0: the zero of pow (−0 for an odd integer p > 0;
        # math.pow, not np.power, which takes p = 0.5 as sqrt and gives sqrt(−0) = −0)
        return _with_zero(_value_point("x ** p", [_exact_el(0)], [_ONE]), math.pow(x, p))
    X, Pp = Fraction(x), Fraction(p)
    s = _ONE
    if x < 0:                                            # an integer p (the domain has been checked)
        s = _ONE if int(p) % 2 == 0 else -_ONE
    els = _pow_els(abs(x), p)[:1]
    return Point(els, [s], [[s * Pp / X]], {(0, 0): [s * Pp * (Pp - 1) / (2 * X * X)]}, _est(np.power, x, p),
                 "x ** p")


def point_wrap(f: float, g: list, H) -> Point:
    """A function given by its value, gradient and (order 2) Hessian, all taken as exact."""
    n = len(g)
    one = [_exact_el(1)]
    h = {}
    for i in range(n):
        for j in range(i, n):
            if H is None:
                h[i, j] = [_ZERO]
            elif i == j:
                h[i, j] = [Fraction(H[i][i]) / 2]
            else:
                h[i, j] = [(Fraction(H[i][j]) + Fraction(H[j][i])) / 2]
    return _with_zero(Point(one, [Fraction(f)], [[Fraction(c)] for c in g], h, None, "the wrapped function"), f)


_VALUE = {
    "exp": np.exp, "expm1": np.expm1, "log1p": np.log1p, "log2": np.log2, "log10": np.log10, "sqrt": np.sqrt,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "erf": math.erf, "erfc": math.erfc, "abs": np.abs, "atan2": np.arctan2, "hypot": np.hypot,
}


# ======================================================================================================================
# The rule, element by element
# ======================================================================================================================
def _dy_rows(M: np.ndarray):
    """A float array (n, k) as Python integers N (n lists) and one exponent E: M = N·2^E, exactly."""
    from ._certified import ints

    if M.size == 0:
        return [[] for _ in range(M.shape[0])], 0
    x = ints(M)
    return x.N.tolist(), x.E


def _comb(rows: list, coefs: list) -> list:
    """Σ_i coefs[i]·rows[i] (rows: lists of Fractions; coefs: Fractions, zeros skipped)."""
    J = len(rows[0])
    out = [_ZERO] * J
    for c, r in zip(coefs, rows):
        if c:
            for j in range(J):
                if r[j]:
                    out[j] += c * r[j]
    return out


def apply(points: list, ops: list, order2: bool, bb: bool) -> list:
    """The certified rule of the points (one per element) applied to the operands ops: for each operand, (value, sharp
    (n, k), bias (n,), β (n, G), κ (n, k)) as float arrays (sharps and κ on one support, β on one list of groups).
    Returns the floats (value (n,), sharp (n, k), bias, β, κ) (None where not tracked)."""
    n = len(points)
    k = ops[0][1].shape[-1]
    nop = len(ops)
    Sint = [_dy_rows(np.asarray(o[1], dtype=float).reshape(n, k)) for o in ops]
    vals = np.zeros(n)
    S = np.zeros((n, k))
    A = np.zeros(n) if order2 else None
    B = K = None
    if bb:
        Gn = ops[0][3].shape[-1]
        B = np.zeros((n, Gn))
        K = np.zeros((n, k))
    pairs = [(i, j) for i in range(nop) for j in range(i, nop)]
    for e in range(n):
        pt = points[e]
        els = pt.els
        vals[e] = round_sum(els, pt.v, pt.vest, f"the value of {pt.name}")
        if pt.zero is not None and vals[e] == 0.0 and _value_is_exact_zero(pt):
            vals[e] = pt.zero                        # an exact zero: the sign that IEEE 754 gives to the operation
        g = pt.g
        rowsS = [[Fraction(c) for c in np.asarray(o[1][e], dtype=float).tolist()] for o in ops]
        live_g = any(any(r) for r in g)
        if live_g:
            for s in range(k):
                cs = [rowsS[i][s] for i in range(nop)]
                if any(cs):
                    S[e, s] = round_sum(els, _comb(g, cs), None, f"the sharp of {pt.name}")
        live_h = any(any(r) for r in pt.h.values())
        if order2:
            coefs, rows = [], []
            for i in range(nop):
                a = ops[i][2][e]
                if a:
                    coefs.append(Fraction(float(a)))
                    rows.append(g[i])
            if live_h:
                for (i, j) in pairs:
                    hr = pt.h[i, j]
                    if not any(hr):
                        continue
                    Ni, Ei = Sint[i][0][e], Sint[i][1]
                    Nj, Ej = Sint[j][0][e], Sint[j][1]
                    gam = sum(u * w for u, w in zip(Ni, Nj) if u and w)
                    if gam:
                        coefs.append(Fraction(gam) * Fraction(2) ** (Ei + Ej))
                        rows.append(hr)
            if coefs:
                A[e] = round_sum(els, _comb(rows, coefs), None, f"the bias of {pt.name}")
        if bb:
            for gi in range(B.shape[1]):
                cs = [Fraction(float(ops[i][3][e, gi])) for i in range(nop)]
                if any(cs):
                    B[e, gi] = round_sum(els, _comb(g, cs), None, f"the bias breakdown of {pt.name}")
            for s in range(k):
                coefs = [Fraction(float(ops[i][4][e, s])) for i in range(nop)]
                rows = list(g)
                if live_h:
                    for (i, j) in pairs:
                        hr = pt.h[i, j]
                        if any(hr) and rowsS[i][s] and rowsS[j][s]:
                            coefs.append(rowsS[i][s] * rowsS[j][s])
                            rows.append(hr)
                if any(coefs):
                    K[e, s] = round_sum(els, _comb(rows, coefs), None, f"the bias breakdown of {pt.name}")
    return [vals, S, A, B, K]
