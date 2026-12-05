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
"""

from __future__ import annotations

import numpy as np

from . import _ext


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
    flat = V.ravel().tolist()
    terms = []
    E = None
    for v in flat:
        if v:
            n, e = _ext._int53(v, 0)
            t = (n & -n).bit_length() - 1             # trailing zero bits: the integers stay small
            n >>= t
            e += t
            terms.append((n, e))
            if E is None or e < E:
                E = e
        else:
            terms.append((0, 0))
    if E is None:
        return _X(_obj(V.shape), 0, 0)
    N = _obj(len(flat))
    N[:] = [n << (e - E) if n else 0 for n, e in terms]
    return _X(N.reshape(V.shape), E, 0)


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
    g = _X(np.tensordot(aS.N, XsP, axes=([1, 2], [0, 2])), aS.E + Xs.E, Xs.k)     # (n, p): k = 2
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
