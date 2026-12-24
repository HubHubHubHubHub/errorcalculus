"""Exact linear algebra (private): the certified mode of ``linalg``, and the exact path of ``det``.

Every float is an integer times a power of 2. An array of such numbers is held as an array of Python integers (NumPy
objects) N, one exponent E and a power k of the integer determinant d of the matrix at hand: its entries are
N·2^E / d^k (``_X``). Products and sums are exact. The inverse of the matrix enters through the adjugate of its
integer form (``linalg._Equilibrated``: a = diag(2^(lo − er)) Z diag(2^-ec), Z an integer matrix, factorised without
fractions, T = d Z⁻¹ an integer matrix), so that every result is a polynomial in the data divided by a power of d:
the determinant itself and its sharp need no division at all, its bias one. Each result is then rounded once, to the
nearest float (``_X`` → ``_Mat.round``, the only way out): the certified results, which do not depend on the
floating-point arithmetic of the platform (BLAS, processor).

``solve`` (x = a⁻¹b): x♯_s = a⁻¹(b♯_s − a♯_s x); A[x] = a⁻¹(A[b] − A[a] x − g), g_i = Σ_j Σ_s a♯_ijs x♯_js; with the
bias breakdown, B[x]_g = a⁻¹(B[b]_g − B[a]_g x) and K[x]_s = a⁻¹(K[b]_s − K[a]_s x − Σ_j a♯_ijs x♯_js). x enters the
later right-hand sides exactly (not rounded).

``det`` (U = d·a⁻¹, det a = ε d with ε = ± a power of 2): d♯_s = ε tr(U a♯_s);
A[det a] = ε [tr(U A[a]) + ½ Σ_s (tr(U a♯_s) tr(U a♯_s') − tr(U a♯_s U a♯_s')) / d] (s' = s, or its partner in the
paired form); β_g = ε tr(U B[a]_g); κ_s = ε [tr(U K[a]_s) + ½ (tr(U a♯_s)² − tr(U a♯_s U a♯_s)) / d].

The rational rules and log (``rule``, ``reduce``, ``matmul``) work the same way, element by element: each output is a
polynomial in the floats of the operands (an exact integer times a power of 2, ``_D``), divided by a power of one of
them for a quotient, a negative power or log, and rounded once (``_rnd``). With Γ[x, y] = Σ_s x♯_s y♯_s:

- x·y: (y x♯ + x y♯, y A[x] + x A[y] + Γ[x, y], y β_x + x β_y, y κ_x + x κ_y + x♯_s y♯_s);
- x/y: ((y x♯ − x y♯)/y², (y² A[x] − x y A[y] − y Γ[x, y] + x Γ[y])/y³, (y β_x − x β_y)/y²,
  (y² κ_x − x y κ_y − y x♯_s y♯_s + x y♯_s²)/y³);
- x^k (k an integer, k ∉ {0, 1}), P = x^(k−2) and Q = 1 for k ≥ 2, P = 1 and Q = x^(2−k) for k < 0:
  value P x²/Q, (k P x x♯/Q, (2k P x A[x] + k(k−1) P Γ[x])/(2Q), k P x β_x/Q, (2k P x κ_x + k(k−1) P x♯_s²)/(2Q));
- log x: (x♯/x, (2x A[x] − Γ[x])/(2x²), β_x/x, (2x κ_x − x♯_s²)/(2x²)); the value is the float nearest to ln x,
  from integer bounds of 2 atanh((m − 1)/(m + 1)) + e ln 2 tightened until both round to the same float (``log_rn``);
- sums, means (one division by the count) and matrix products: sums of the terms of the product rule.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from . import _ext
from .errors import UncertifiedError


class _X:
    """Entries N·2^E / d^k (N: integers, dtype object)."""

    __slots__ = ("N", "E", "k")

    def __init__(self, N, E: int, k: int):
        self.N, self.E, self.k = N, E, k


def _obj(shape) -> np.ndarray:
    out = np.empty(shape, dtype=object)
    out.fill(0)
    return out


def ints(V) -> _X:
    """A finite float array as integers times one power of 2, exactly (k = 0)."""
    V = np.asarray(V, dtype=float)
    if V.size < 64:                                   # small arrays: a loop costs less than the vectorized form
        terms = []
        E = None
        for v in V.ravel().tolist():
            if v:
                n, e = _ext._int53(v, 0)
                t = (n & -n).bit_length() - 1         # trailing zero bits: the integers stay small
                terms.append((n >> t, e + t))
                if E is None or e + t < E:
                    E = e + t
            else:
                terms.append((0, 0))
        if E is None:
            return _X(_obj(V.shape), 0, 0)
        N = _obj(len(terms))
        N[:] = [n << (e - E) if n else 0 for n, e in terms]
        return _X(N.reshape(V.shape), E, 0)
    n, e = _odd(V)
    nz = n != 0
    if not nz.any():
        return _X(_obj(V.shape), 0, 0)
    E = int(e[nz].min())
    sh = np.where(nz, e - E, 0).astype(object)
    return _X(np.left_shift(n.astype(object), sh), E, 0)


def _odd(V: np.ndarray):
    """Each finite float of V as n·2^e, n an odd int64 (0 for 0), vectorized and exact: frexp gives |m| in [1/2, 1),
    m·2^53 is an integer below 2^53."""
    m, e = np.frexp(V)
    n = (m * 2.0**53).astype(np.int64)
    e = e.astype(np.int64) - 53
    low = n & -n                                       # lowest set bit (0 for 0)
    t = np.where(n != 0, np.frexp(low.astype(float))[1] - 1, 0)
    return n >> t, e + t


def _pow2_column(v: list, ndim: int):
    """(the powers 2^(v_i − min v) as a column for axis 0 of an array of ndim axes, min v)."""
    mn = min(v)
    fac = _obj(len(v))
    fac[:] = [1 << (vi - mn) for vi in v]
    return fac.reshape((len(v),) + (1,) * (ndim - 1)), mn


class _Mat:
    """The integer form of a matrix a (from ``linalg._Equilibrated``): T = d Z⁻¹ (the adjugate of Z, up to the sign
    of d), d (the last pivot of the fraction-free factorisation), and the exponents of a = diag(2^(lo − er)) Z
    diag(2^-ec)."""

    def __init__(self, eq):
        Z, lo, _ = eq._zform()
        _, perm, d = eq._lu()
        cols = eq._adjt()
        n = eq.n
        T = _obj((n, n))
        for j in range(n):
            T[:, j] = cols[j]
        self.n, self.d, self.T = n, d, T
        self.er = [int(v) for v in eq.er]
        self.ec = [int(v) for v in eq.ec]
        self.lo = [int(v) for v in lo]
        # det Z = sign(perm)·d (the factorisation exchanged rows); det a = ε d, ε = sign·2^(Σlo − Σer − Σec)
        seen, sign = [False] * n, 1
        for i in range(n):
            if not seen[i]:
                j, length = i, 0
                while not seen[j]:
                    seen[j] = True
                    j = perm[j]
                    length += 1
                if length % 2 == 0:
                    sign = -sign
        self.sign = sign
        self.eshift = sum(self.lo) - sum(self.er) - sum(self.ec)
        self._dp = {0: 1, 1: d}

    def dpow(self, k: int) -> int:
        if k not in self._dp:
            self._dp[k] = self.d ** k
        return self._dp[k]

    # --- exact arithmetic on _X -----------------------------------------------------------------------------------
    def _common(self, a: _X, b: _X) -> tuple:
        k = max(a.k, b.k)
        E = min(a.E, b.E)
        Na = a.N if a.k == k else a.N * self.dpow(k - a.k)
        Nb = b.N if b.k == k else b.N * self.dpow(k - b.k)
        if a.E != E:
            Na = Na * (1 << (a.E - E))
        if b.E != E:
            Nb = Nb * (1 << (b.E - E))
        return Na, Nb, E, k

    def add(self, a: _X, b: _X) -> _X:
        Na, Nb, E, k = self._common(a, b)
        return _X(Na + Nb, E, k)

    def sub(self, a: _X, b: _X) -> _X:
        Na, Nb, E, k = self._common(a, b)
        return _X(Na - Nb, E, k)

    @staticmethod
    def rows(X: _X, v: list) -> _X:
        """diag(2^v) X (axis 0)."""
        fac, mn = _pow2_column(v, X.N.ndim)
        return _X(X.N * fac, X.E + mn, X.k)

    def inv(self, R: _X) -> _X:
        """a⁻¹ R (axis 0 of R): diag(2^ec) (T/d) diag(2^(er − lo)) R, exactly."""
        n = self.n
        R1 = self.rows(R, [e - lo for e, lo in zip(self.er, self.lo)])
        shape = R1.N.shape
        N = np.dot(self.T, R1.N.reshape(n, -1)).reshape(shape)
        return self.rows(_X(N, R1.E, R1.k + 1), self.ec)

    def adjugate(self) -> _X:
        """U = d·a⁻¹ = diag(2^ec) T diag(2^(er − lo)), exactly (k = 0)."""
        v = [e - lo for e, lo in zip(self.er, self.lo)]
        fac, mn = _pow2_column(v, 1)
        U = self.T * fac.reshape(1, -1)
        return self.rows(_X(U, mn, 0), self.ec)

    # --- the only way out: one rounding per entry ----------------------------------------------------------------
    def round(self, X: _X) -> np.ndarray:
        """Each entry N·2^E / d^k rounded once to the nearest float (to the subnormal grid below 2^-1022; inf beyond
        the largest float: refused by the caller)."""
        den = self.dpow(X.k)
        flat = X.N.ravel().tolist()
        out = np.zeros(len(flat))
        for i, v in enumerate(flat):
            if v:
                out[i] = _ext.xval(_ext.xdiv(v, den, X.E))
        return out.reshape(X.N.shape)


def _partner_obj(m, X: np.ndarray, sup) -> np.ndarray:
    """``_array._partner`` on an integer array (trailing axis: sources)."""
    if m._pair is None:
        return X
    u, v = m._pair
    pos = {int(s): j for j, s in enumerate(np.asarray(sup).tolist())}
    out = _obj(X.shape)
    for s, j in pos.items():
        p = v if s == u else (u if s == v else None)
        if p is not None and p in pos:
            out[..., j] = X[..., pos[p]]
    return out


def solve(eq, m, av, Sa, bv, Sb, Aa=None, Ab=None, Ba=None, Bb=None, Ka=None, Kb=None, sup=None):
    """The exact solution of a x = b and of the systems of its sharp and bias, each entry rounded once. a: (n, n);
    b: (n, p) (a vector as p = 1); sharps (…, k); Aa, Ab: biases (second order); Ba, Bb (…, G), Ka, Kb (…, k): the bias
    breakdown. Returns the floats (x, x♯, A[x], B[x], K[x]) (None where not asked), in the shapes of b."""
    M = _Mat(eq)
    n, p = bv.shape
    k = Sa.shape[-1]
    X = M.inv(ints(bv))                                                     # x: k = 1
    aS = ints(Sa)
    # a♯_s x: (n, n, k) · (n, p) → (n, k, p) → (n, p, k)
    aSx = _X(np.tensordot(aS.N, X.N, axes=([1], [0])).transpose(0, 2, 1), aS.E + X.E, X.k)
    Xs = M.inv(M.sub(ints(Sb), aSx))                                        # x♯: k = 2
    out = [M.round(X), M.round(Xs), None, None, None]
    if Aa is None:
        return out
    XsP = _partner_obj(m, Xs.N, sup)
    # an empty sum over the sources (k = 0) is written as zeros: NumPy < 1.25 fills an object product over an empty
    # axis with None
    gN = np.tensordot(aS.N, XsP, axes=([1, 2], [0, 2])) if k else _obj((n, p))
    g = _X(gN, aS.E + Xs.E, Xs.k)                                           # (n, p): k = 2
    aA = ints(Aa)
    AaX = _X(np.dot(aA.N, X.N), aA.E + X.E, X.k)
    out[2] = M.round(M.inv(M.sub(M.sub(ints(Ab), AaX), g)))              # A[x]: k = 3
    if Ba is None:
        return out
    aB = ints(Ba)
    BaX = _X(np.tensordot(aB.N, X.N, axes=([1], [0])).transpose(0, 2, 1), aB.E + X.E, X.k)
    out[3] = M.round(M.inv(M.sub(ints(Bb), BaX)))                         # B[x]: k = 2
    aK = ints(Ka)
    KaX = _X(np.tensordot(aK.N, X.N, axes=([1], [0])).transpose(0, 2, 1), aK.E + X.E, X.k)
    # Σ_j a♯_ijs x♯_jps, source by source: (k, n, n) @ (k, n, p) → (k, n, p) → (n, p, k)
    if k:
        sx = np.matmul(aS.N.transpose(2, 0, 1), Xs.N.transpose(2, 0, 1)).transpose(1, 2, 0)
    else:
        sx = _obj((n, p, 0))
    SX = _X(sx, aS.E + Xs.E, Xs.k)
    out[4] = M.round(M.inv(M.sub(M.sub(ints(Kb), KaX), SX)))              # K[x]: k = 3
    return out


def _tr_uu(U: np.ndarray, X: np.ndarray, Y: np.ndarray, same: bool = False) -> int:
    """tr(U X U Y) for integer matrices, from the non-zero entries of X and Y when they are few (a source that enters
    a few entries of the matrix), else by two matrix products."""
    n = U.shape[0]
    ix, jx = np.nonzero(X)
    iy, jy = np.nonzero(Y)
    if len(ix) * len(iy) <= n ** 3:
        tot = 0
        ey = [(int(k_), int(l_), Y[k_, l_]) for k_, l_ in zip(iy, jy)]
        for i, j in zip(ix.tolist(), jx.tolist()):
            xij = X[i, j]
            for k_, l_, ykl in ey:
                u1 = U[l_, i]
                u2 = U[j, k_]
                if u1 and u2:
                    tot += u1 * xij * u2 * ykl
        return tot
    V = np.dot(U, X)
    W = V if same else np.dot(U, Y)
    return int((V * W.T).sum())


def _traces(Ut: np.ndarray, X: np.ndarray) -> np.ndarray:
    """tr(U X_s) = Σ_ij U_ji X_ijs for each s of X (n, n, k): Ut = Uᵀ; integers (k,)."""
    return (Ut[:, :, None] * X).sum(axis=(0, 1)) if X.shape[-1] else _obj(0)


def det(eq, m, Sa, Aa=None, Ba=None, Ka=None, sup=None):
    """The determinant and the rules of its sharp and bias, exactly, each rounded once. Sa: a♯ (n, n, k); Aa: A[a];
    Ba (n, n, G), Ka (n, n, k): the bias breakdown. Returns the floats (d, d♯ (k,), A[d], β (G,), κ (k,)) (None where
    not asked)."""
    M = _Mat(eq)
    k = Sa.shape[-1]
    U = M.adjugate()
    sgn = M.sign
    es = M.eshift
    dv = _obj(1)
    dv[0] = sgn * M.d
    dval = M.round(_X(dv, es, 0))[0]
    aS = ints(Sa)
    Ut = U.N.T
    tr = _traces(Ut, aS.N)                                                 # tr(U a♯_s): (k,)
    Et = U.E + aS.E
    ds = M.round(_X(tr * sgn, Et + es, 0))
    out = [dval, ds, None, None, None, abs(M.d).bit_length() + es]     # its binary exponent, for a refusal
    if Aa is None:
        return out
    # the curvature of each source, ½ (tr_s tr_s' − tr(U a♯_s U a♯_s')): integers of exponent 2 Et − 1, over d
    if m._pair is None:
        part = list(range(k))
    else:
        pos = {int(s): j for j, s in enumerate(np.asarray(sup).tolist())}
        u, v = m._pair
        part = []
        for s in np.asarray(sup).tolist():
            q = v if s == u else (u if s == v else None)
            part.append(pos.get(q) if q is not None else None)
    C = _obj(k)
    for s in range(k):
        q = part[s]
        if q is None or (not np.any(aS.N[:, :, s]) or not np.any(aS.N[:, :, q])):
            continue
        C[s] = tr[s] * tr[q] - _tr_uu(U.N, aS.N[:, :, s], aS.N[:, :, q], same=q == s)
    curv = _X(C, 2 * Et - 1, 1)
    aA = ints(Aa)
    trA = _obj(1)
    trA[0] = _traces(Ut, aA.N[:, :, None])[0]
    csum = _obj(1)
    csum[0] = sum(C.tolist())
    tot = M.add(_X(trA, U.E + aA.E, 0), _X(csum, curv.E, 1))
    out[2] = M.round(_X(tot.N * sgn, tot.E + es, tot.k))[0]
    if Ba is None:
        return out
    aB = ints(Ba)
    out[3] = M.round(_X(_traces(Ut, aB.N) * sgn, U.E + aB.E + es, 0))
    aK = ints(Ka)
    trK = _X(_traces(Ut, aK.N), U.E + aK.E, 0)
    kap = M.add(trK, curv)
    out[4] = M.round(_X(kap.N * sgn, kap.E + es, kap.k))
    return out


# ======================================================================================================================
# The rational rules and log, element by element (each output rounded once)
# ======================================================================================================================
_POW_BUDGET = 1 << 24          # bits of the integers x^|k| that a power forms, all elements together


class _D:
    """Entries N·2^E (N: integers, dtype object; E: one exponent)."""

    __slots__ = ("N", "E")

    def __init__(self, N, E: int):
        self.N, self.E = N, E


def _dy(V) -> _D:
    """A float array as an exact _D."""
    x = ints(V)
    return _D(x.N, x.E)


def _m(*ds: _D) -> _D:
    """Product of _D (exact; NumPy broadcasting)."""
    N, E = ds[0].N, ds[0].E
    for d in ds[1:]:
        N = N * d.N
        E += d.E
    return _D(N, E)


def _s(*terms) -> _D:
    """Σ c·d for pairs (c, d), c a Python integer (exact; NumPy broadcasting)."""
    E = min(d.E for _, d in terms)
    N = 0
    for c, d in terms:
        t = d.N if d.E == E else d.N * (1 << (d.E - E))
        N = N + (t if c == 1 else (-t if c == -1 else t * c))
    return _D(N, E)


def _x(d: _D) -> _D:
    """d with a trailing axis of length 1 (against a sharp, a β or a κ)."""
    return _D(np.asarray(d.N, dtype=object)[..., None], d.E)


def _phi(a: _D, b: _D) -> _D:
    """Σ_s a_s b_s over the trailing axis (Γ[x, y] from the sharps)."""
    return _D(np.asarray((a.N * b.N).sum(axis=-1), dtype=object), a.E + b.E)


def _rn1(n: int, d: int, e: int) -> float:
    """The float nearest to (n/d)·2^e (d ≠ 0; 0 for n = 0 and e ≤ 1025): inf beyond the largest float, 0 below half
    the smallest one."""
    t = n.bit_length() - abs(d).bit_length() + e
    neg = (n < 0) != (d < 0)
    if t >= 1025:                                   # |n/d|·2^e > 2^(t−1) ≥ 2^1024
        return -math.inf if neg else math.inf
    if t <= -1076:                                  # |n/d|·2^e < 2^(t+1) ≤ 2^-1075: rounds to 0
        return -0.0 if neg else 0.0
    return _ext.xval(_ext.xdiv(n, d, e))


def _rnd(num: _D, den: _D | None = None, shift=None) -> np.ndarray:
    """Each entry of num / den · 2^shift (shift: integers, element by element) rounded once."""
    shapes = [np.shape(num.N)]
    if den is not None:
        shapes.append(np.shape(den.N))
    if shift is not None:
        shapes.append(np.shape(shift))
    shape = np.broadcast_shapes(*shapes)
    nn = np.broadcast_to(np.asarray(num.N, dtype=object), shape).ravel().tolist()
    dd = None if den is None else np.broadcast_to(np.asarray(den.N, dtype=object), shape).ravel().tolist()
    sh = None if shift is None else np.broadcast_to(np.asarray(shift, dtype=object), shape).ravel().tolist()
    e0 = num.E - (0 if den is None else den.E)
    out = np.zeros(len(nn))
    for i, n in enumerate(nn):
        if n:
            out[i] = _rn1(n, 1 if dd is None else dd[i], e0 + (0 if sh is None else sh[i]))
    return out.reshape(shape)


def _parts(p, order2: bool, bb: bool):
    """(value, sharp, bias, β, κ) of an operand as _D (None where not tracked)."""
    v, S, A, B, K = p
    return (_dy(v), _dy(S), _dy(A) if order2 else None, _dy(B) if bb else None, _dy(K) if bb else None)


def _signed_zeros(val: np.ndarray, zero, ieee) -> np.ndarray:
    """The value ``val`` with, where it is an exact zero (``zero``), the signed zero ``ieee`` that IEEE 754 gives to
    the operation on the same operands (the exclusive or of the signs for a product or a quotient, the sign of the
    base for an odd power). A value that underflows already carries the sign of its exact value."""
    zero = np.broadcast_to(zero, val.shape)
    if not zero.any():
        return val
    out = np.array(val, dtype=float)
    out[zero] = np.broadcast_to(ieee, val.shape)[zero]
    return out


def mul(x, y, order2: bool, bb: bool):
    """x·y element by element; x, y: (value, sharp, bias, β, κ) float arrays broadcast to one shape (sharps, β and κ on
    common supports). Returns the floats (value, sharp, bias, β, κ) (None where not tracked)."""
    X, SX, AX, BX, KX = _parts(x, order2, bb)
    Y, SY, AY, BY, KY = _parts(y, order2, bb)
    Xc, Yc = _x(X), _x(Y)
    xv, yv = np.asarray(x[0], dtype=float), np.asarray(y[0], dtype=float)
    with np.errstate(all="ignore"):
        p = xv * yv
    out = [_signed_zeros(_rnd(_m(X, Y)), (xv == 0.0) | (yv == 0.0), p),
           _rnd(_s((1, _m(Yc, SX)), (1, _m(Xc, SY)))), None, None, None]
    if order2:
        out[2] = _rnd(_s((1, _m(Y, AX)), (1, _m(X, AY)), (1, _phi(SX, SY))))
    if bb:
        out[3] = _rnd(_s((1, _m(Yc, BX)), (1, _m(Xc, BY))))
        out[4] = _rnd(_s((1, _m(Yc, KX)), (1, _m(Xc, KY)), (1, _m(SX, SY))))
    return out


def div(x, y, order2: bool, bb: bool):
    """x/y element by element (y ≠ 0), as ``mul``."""
    X, SX, AX, BX, KX = _parts(x, order2, bb)
    Y, SY, AY, BY, KY = _parts(y, order2, bb)
    Xc, Yc = _x(X), _x(Y)
    Y2 = _m(Y, Y)
    Y3 = _m(Y2, Y)
    xv, yv = np.asarray(x[0], dtype=float), np.asarray(y[0], dtype=float)
    with np.errstate(all="ignore"):
        q = xv / yv
    out = [_signed_zeros(_rnd(X, Y), xv == 0.0, q), _rnd(_s((1, _m(Yc, SX)), (-1, _m(Xc, SY))), _x(Y2)), None, None,
           None]
    if order2:
        out[2] = _rnd(_s((1, _m(Y2, AX)), (-1, _m(X, Y, AY)), (-1, _m(Y, _phi(SX, SY))), (1, _m(X, _phi(SY, SY)))), Y3)
    if bb:
        out[3] = _rnd(_s((1, _m(Yc, BX)), (-1, _m(Xc, BY))), _x(Y2))
        out[4] = _rnd(_s((1, _m(_x(Y2), KX)), (-1, _m(Xc, Yc, KY)), (-1, _m(Yc, SX, SY)), (1, _m(Xc, SY, SY))),
                      _x(Y3))
    return out


def power_bits(v, k: int) -> int:
    """Bits of the integers n^j that x ** k forms (n the odd integer of each element, j = |k − 2|), for the floats v:
    the measure of the power budget, counted over the whole operation."""
    j = k - 2 if k >= 2 else 2 - k
    total = 0
    for t in np.asarray(v, dtype=float).ravel().tolist():
        if t:
            n = abs(_ext._int53(t, 0)[0])
            total += (n >> ((n & -n).bit_length() - 1)).bit_length()
    return j * total


def check_power_budget(bits: int, what: str) -> None:
    if bits > _POW_BUDGET:
        raise UncertifiedError(f"certified mode: {what} forms integers of more than {_POW_BUDGET} bits, beyond the "
                               "budget of the mode")


def power(x, k: int, order2: bool, bb: bool):
    """x^k element by element, k an integer other than 0 and 1 (x ≠ 0 when k < 0). With P = x^(k−2), Q = 1 (k ≥ 2), or
    P = 1, Q = x^(2−k) (k < 0), each output is an exact polynomial times P/Q: P (or Q) is formed per element from the odd
    integer n and the exponent e of x = n·2^e, so that the integers stay as short as x^|k| itself."""
    v = np.asarray(x[0], dtype=float)
    j = k - 2 if k >= 2 else 2 - k
    terms = []
    for t in v.ravel().tolist():
        if t:
            n, e = _ext._int53(t, 0)
            z = (n & -n).bit_length() - 1
            terms.append((n >> z, e + z))
        else:
            terms.append((0, 0))
    check_power_budget(sum(abs(n).bit_length() for n, _ in terms) * j, f"x ** {k}")
    F = _obj(len(terms))
    F[:] = [n**j for n, _ in terms]
    sh = np.array([e * j for _, e in terms], dtype=object).reshape(v.shape)
    if k < 0:
        sh = -sh
    fac = _D(F.reshape(v.shape), 0)

    def out_of(num: _D, half: bool = False, trailing: bool = False) -> np.ndarray:
        f = _x(fac) if trailing else fac
        s = np.asarray(sh, dtype=object)            # (a 0-d object array: arithmetic on it gives a Python int)
        if trailing:
            s = s[..., None]
        if half:
            s = np.asarray(s - 1, dtype=object)
        if k >= 2:
            return _rnd(_m(num, f), None, s)
        return _rnd(num, f, s)

    X, SX, AX, BX, KX = _parts(x, order2, bb)
    Xc = _x(X)
    neg_zero = np.signbit(v) if k % 2 else np.zeros(v.shape, dtype=bool)      # (−0)^k = −0 for an odd k > 0
    res = [_signed_zeros(out_of(_m(X, X)), v == 0.0, np.where(neg_zero, -0.0, 0.0)),
           out_of(_s((k, _m(Xc, SX))), trailing=True), None, None, None]
    c2 = k * (k - 1)
    if order2:
        res[2] = out_of(_s((2 * k, _m(X, AX)), (c2, _phi(SX, SX))), half=True)
    if bb:
        res[3] = out_of(_s((k, _m(Xc, BX))), trailing=True)
        res[4] = out_of(_s((2 * k, _m(Xc, KX)), (c2, _m(SX, SX))), half=True, trailing=True)
    return res


def log(x, order2: bool, bb: bool):
    """log x element by element (x > 0), as ``mul``."""
    X, SX, AX, BX, KX = _parts(x, order2, bb)
    v = np.asarray(x[0], dtype=float)
    vals = np.array([log_rn(t) for t in v.ravel().tolist()], dtype=float).reshape(v.shape)
    X2 = _s((2, _m(X, X)))                                       # 2x²
    out = [vals, _rnd(SX, _x(X)), None, None, None]
    if order2:
        out[2] = _rnd(_s((2, _m(X, AX)), (-1, _phi(SX, SX))), X2)
    if bb:
        out[3] = _rnd(BX, _x(X))
        out[4] = _rnd(_s((2, _m(_x(X), KX)), (-1, _m(SX, SX))), _x(X2))
    return out


def reduce(parts, axes: tuple, count: int | None = None):
    """Sum over the leading axes ``axes`` of each part (value, sharp, bias, β, κ; None kept), divided by ``count``
    if given (the mean), each output rounded once."""
    den = None
    if count is not None:
        c = _obj(())
        c[()] = int(count)
        den = _D(c, 0)
    out = []
    for P in parts:
        out.append(None if P is None else _sparse_sum(np.asarray(P, dtype=float), axes, 1 if count is None else count))
    return out


def cumulate(P: np.ndarray, axis: int) -> np.ndarray:
    """The partial sums of P along ``axis``, each the float nearest to its exact value; only the nonzero entries are
    read."""
    P = np.moveaxis(P, axis, -1)
    out = np.zeros(P.shape)
    for ix in map(tuple, np.argwhere(P.any(axis=-1)).tolist()):
        js = np.flatnonzero(P[ix])
        n, e = (t.tolist() for t in _odd(P[ix][js]))
        s, E = 0, min(e)
        for j, a, b in zip(js.tolist(), n, e):
            s += a << (b - E)
            out[ix][j:] = _rn1(s, 1, E)
    return np.moveaxis(out, -1, axis)


def _sparse_sum(P: np.ndarray, axes: tuple, count: int) -> np.ndarray:
    """Σ over ``axes`` of P, divided by ``count``, each output the float nearest to the exact value; only the nonzero
    entries are read (a sharp of n inputs on n sources is n² entries, n of them nonzero)."""
    keep = tuple(a for a in range(P.ndim) if a not in axes)
    shape = tuple(P.shape[a] for a in keep)
    out = np.zeros(int(np.prod(shape)))
    P = np.atleast_1d(P)                                     # an array of dimension 0: its only element
    idx = np.nonzero(P)
    if idx[0].size:
        key = np.ravel_multi_index(tuple(idx[a] for a in keep), shape) if keep else np.zeros(idx[0].size, dtype=np.intp)
        n, e = _odd(P[idx])
        order = np.argsort(key, kind="stable")
        key, n, e = key[order], n[order].tolist(), e[order].tolist()
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]).tolist() + [len(n)]
        for a, b in zip(starts[:-1], starts[1:]):
            E = min(e[a:b])
            s = sum(n[i] << (e[i] - E) for i in range(a, b))
            if s:
                out[int(key[a])] = _rn1(s, count, E)
    return out.reshape(shape)


def _omatmul(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """np.matmul of integer (object) arrays; an empty inner axis gives zeros (NumPy < 1.25 gives None there)."""
    if P.shape[-1] == 0:
        return _obj(np.broadcast_shapes(P.shape[:-2], Q.shape[:-2]) + (P.shape[-2], Q.shape[-1]))
    return np.matmul(P, Q)


def matmul(a, b, order2: bool, bb: bool):
    """a @ b for a (n, m) and b (m, p): (value, sharp, bias, β, κ) of each, sharps and κ on a common support, β on
    common groups; the sums over m of the terms of the product rule, each output rounded once."""
    V, SA, AA, BA, KA = _parts(a, order2, bb)
    W, SB, AB, BB, KB = _parts(b, order2, bb)

    def left(T: _D) -> _D:                 # Σ_m T[i, m, s] w[m, j]
        return _D(_omatmul(T.N.transpose(2, 0, 1), W.N).transpose(1, 2, 0), T.E + W.E)

    def right(T: _D) -> _D:                # Σ_m v[i, m] T[m, j, s]
        return _D(_omatmul(V.N, T.N.transpose(2, 0, 1)).transpose(1, 2, 0), V.E + T.E)

    out = [_rnd(_D(_omatmul(V.N, W.N), V.E + W.E)), _rnd(_s((1, left(SA)), (1, right(SB)))), None, None, None]
    if order2 or bb:
        pair = _omatmul(SA.N.transpose(2, 0, 1), SB.N.transpose(2, 0, 1))    # (s, i, j): Σ_m a♯_ims b♯_mjs
    if order2:
        cross = _D(np.asarray(pair.sum(axis=0), dtype=object) if pair.shape[0] else _obj(pair.shape[1:]),
                   SA.E + SB.E)
        out[2] = _rnd(_s((1, _D(_omatmul(AA.N, W.N), AA.E + W.E)), (1, _D(_omatmul(V.N, AB.N), V.E + AB.E)),
                         (1, cross)))
    if bb:
        out[3] = _rnd(_s((1, left(BA)), (1, right(BB))))
        out[4] = _rnd(_s((1, left(KA)), (1, right(KB)), (1, _D(pair.transpose(1, 2, 0), SA.E + SB.E))))
    return out


# --- the value of log ---------------------------------------------------------------------------------------------------
def _atanh_bounds(u: int, w: int, P: int) -> tuple:
    """Integers lo ≤ 2^P atanh(u/w) ≤ hi, for integers 0 < u < w/2. The terms (u/w)^(2k+1)/(2k+1) are rounded down
    (each by less than 1) until (u/w)^(2K+1)·2^P < 1; the remainder is then below 1/(1 − (u/w)²) < 2."""
    lo = K = 0
    un, wn, u2, w2 = u, w, u * u, w * w
    while True:
        num = un << P
        if num < wn:
            break
        lo += num // (wn * (2 * K + 1))
        K += 1
        un *= u2
        wn *= w2
    return lo, lo + K + 2


@functools.lru_cache(maxsize=64)
def _ln2_half_bounds(P: int) -> tuple:
    """Bounds of 2^P atanh(1/3) = 2^P (ln 2)/2."""
    return _atanh_bounds(1, 3, P)


def log_rn(x: float) -> float:
    """The float nearest to ln x, for a finite x > 0. x = m·2^e with m in [1/√2, √2) (an exact ratio a/2^53),
    ln x = 2 atanh((a − 2^53)/(a + 2^53)) + 2e atanh(1/3), each bounded by integers at a precision 2^-P; P grows until
    both bounds round to the same float. ln x is irrational for x ≠ 1 (e^q is transcendental for a rational q ≠ 0),
    hence never a float nor halfway between two: the loop ends."""
    if x == 1.0:
        return 0.0
    mm, e = math.frexp(x)                          # x = mm·2^e, 1/2 ≤ mm < 1
    M = int(math.ldexp(mm, 53))
    if M * M < 1 << 105:                           # mm < 1/√2: m = 2 mm
        a, e = 2 * M, e - 1
    else:
        a = M
    u, w = a - (1 << 53), a + (1 << 53)            # z = u/w, |z| ≤ (√2 − 1)/(√2 + 1) < 0.18
    P = 72 + (w.bit_length() - abs(u).bit_length() if e == 0 else 0)
    while True:
        if u:
            zl, zh = _atanh_bounds(abs(u), w, P)
            if u < 0:
                zl, zh = -zh, -zl
        else:
            zl = zh = 0
        lo, hi = 2 * zl, 2 * zh
        if e:
            ll, lh = _ln2_half_bounds(P)
            lo += 2 * e * (ll if e > 0 else lh)
            hi += 2 * e * (lh if e > 0 else ll)
        rl = _rn1(lo, 1, -P) if lo else 0.0
        rh = _rn1(hi, 1, -P) if hi else 0.0
        if rl == rh:
            return rl
        if P > 1 << 16:                            # pragma: no cover - unreachable (ln x is irrational)
            raise UncertifiedError("certified mode: log could not be rounded")
        P += P // 2 + 16
