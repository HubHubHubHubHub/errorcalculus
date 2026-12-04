"""Linear algebra on arrays of quantities: ``solve``, ``inv``, ``det`` (implicit differentiation, no global Hessian).

* ``solve``: x = a⁻¹b; x♯ = a⁻¹(b♯ − a♯ x); at order 2, applying A to the identity (a x)_i = b_i with the product
  rule, A[x] = a⁻¹(A[b] − A[a] x − g), g_i = Σ_j Γ[a_ij, x_j].
* ``inv(a)`` = ``solve(a, I)``.
* ``det``: d = det a; d♯_s = d · tr(a⁻¹ a♯_s); at order 2,
  A[d] = d · [tr(a⁻¹ A[a]) + ½ Σ_s ((tr a⁻¹ a♯_s)² − tr(a⁻¹ a♯_s a⁻¹ a♯_s))].

**Singular matrices.** The nominal matrix is first equilibrated by powers of 2, which is exact in floating point:
S = D₁ a D₂, with D₁ from the maxima of the rows of a, then D₂ from the maxima of the columns of D₁ a. ``solve``,
``inv`` and ``det`` raise :class:`~errorcalculus.DomainError` if a row or a column of a is zero, if S cannot be factorised, or if
the scaled condition number ::

    κ_s(a) = ρ(|a⁻¹| |a|) = ρ(|S⁻¹| |S|)

exceeds 1/(100 ε_mach) ≈ 4.5e13 (the message gives κ_s). κ_s does not depend on the units of the rows or columns
(``|(D₁aD₂)⁻¹| |D₁aD₂| = D₂⁻¹ |a⁻¹| |a| D₂`` is similar to ``|a⁻¹| |a|``), and it is a lower bound of
κ_∞(D₁ a D₂) for all diagonal D₁, D₂ (ρ(N) ≤ ‖N‖_∞ ≤ ‖S⁻¹‖_∞ ‖S‖_∞), indeed their minimum (F. L. Bauer, Optimally
scaled matrices, Numer. Math. 5, 1963, Theorem Ia): an exactly invertible matrix in badly chosen units, such as
diag(1e9, 1e-9), is accepted (κ_s = 1). Below the threshold nothing is refused: as for any linear solve, the error
of each component of a result is typically of order ``n ε (|a⁻¹| |a| |x|)_i``, that is, about log₁₀ κ_s digits for
a component of the size of the others, and more for a much smaller component; the componentwise bound of an LU
factorisation with partial pivoting holds with ``|L| |U|`` in place of ``|a|``, which can be larger, so that a
backward error up to 2^-30 is accepted as it is (the result of 0.1.3, bit for bit). Each solve is checked by its
componentwise backward error against a as given: where it exceeds 2^-30 (a factorisation that lost a component,
entries of S that underflowed, a right-hand side out of range), the solution is refined from an exact residual
(``_Equilibrated._refine``). Near the
threshold the decision can depend on the BLAS library (κ_s is computed in floating point). Every computation
(value, sharp, bias) is done on S and scaled back
(a⁻¹R = D₂ S⁻¹ D₁ R; det through the exponents): without that, a = [[1, 1e20], [1, 1]] (κ_s = 1) would be solved
wrongly by a direct elimination. A non-finite result raises :class:`~errorcalculus.NonFiniteError`.

For ``det``, refusing a singular matrix is a limitation of version 0.1 (det is C² everywhere; a cofactor version
valid at d = 0 will come later).
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from . import _ext
from ._array import (
    QuantityArray,
    _as_qa,
    _contains_quantity,
    _EMPTY_IDX,
    _expand,
    _model_of,
    _partner,
    _union,
    array,
)
from ._core import _new
from .errors import DomainError, InputError, NonFiniteError

__all__ = ["solve", "inv", "det"]

_EPS = float(np.finfo(float).eps)
_KAPPA_MAX = 1.0 / (100.0 * _EPS)
_OMEGA = 2.0**-30           # componentwise backward error of a solve above which it is refined (below: the LU
                            # result, bit for bit as in 0.1.3)
_SETTLED = 2.0**-50         # a componentwise backward error this small ends the refinement
_REFINE_STEPS = 8
_EXACT_N = 8              # up to this order, a correction of the refinement is a⁻¹ r in rational arithmetic
_GROUP = 64               # width (in binary orders of magnitude) of a group of rows of a residual solved together


def _lift(o):
    """A (nested) list or tuple holding quantities as a QuantityArray, as the elementwise functions accept it."""
    if isinstance(o, (list, tuple)) and _contains_quantity(o):
        return array(o)
    if isinstance(o, np.ndarray) and o.dtype == object and _contains_quantity(o.tolist()):
        return array(o.tolist())
    return o


def _square(a: QuantityArray) -> int:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise InputError(f"expected a square matrix, got shape {a.shape}")
    return a.shape[0]


def _split26(m: np.ndarray) -> tuple:
    """m = hi + lo exactly, hi and lo with at most 26 significant bits each (Veltkamp), for |m| < 1 (mantissas): the
    product of two halves is exact in floating point."""
    hi = np.ldexp(np.rint(np.ldexp(m, 26)), -26)
    return hi, m - hi


class _Prod(tuple):
    """A term (sign, mantissas, exponents, axes) of ``_Equilibrated.product``: its mantissas are the products of the
    mantissas of two factors, rounded, for the floating-point sums. ``_exact_rows`` uses the products themselves, as
    four exact products of halves of 26 bits (``factors``): two rounded products c·v and h·h (c, v, h near 2^550) can be
    equal while c v − h² = −2^996."""

    factors: tuple

    def exact_terms(self) -> list:
        mM, mV, spec = self.factors
        if not (np.all(np.isfinite(mM)) and np.all(np.isfinite(mV))):
            return [tuple(self)]
        sign, _, expo, axes = self
        hM, lM = _split26(mM)
        hV, lV = _split26(mV)
        return [(sign, np.einsum(spec, u, w), expo, axes) for u in (hM, lM) for w in (hV, lV)]


class _Equilibrated:
    """S = D₁ a D₂ (powers of 2), S⁻¹, and the singularity checks."""

    def __init__(self, av: np.ndarray):
        if av.size == 0:
            raise DomainError("empty matrix")
        absa = np.abs(av)
        rmax = absa.max(axis=1)
        if np.any(rmax == 0.0):
            raise DomainError("the matrix is singular (a row is zero)")
        if np.any(absa.max(axis=0) == 0.0):
            raise DomainError("the matrix is singular (a column is zero)")
        # exponents: |x| ∈ [2^(e-1), 2^e) for x = m·2^e, 0.5 ≤ |m| < 1. The column exponents are computed from the
        # exponents of the entries (exact integers), and S is formed by ONE ldexp with the total exponent er_i + ec_j:
        # no intermediate matrix that could pass through subnormals (two successive ldexp lost bits
        # for entries 2^1022 times smaller than their row maximum). Every row of S has its maximum in [1/2, 1] and
        # every column in [1/2, 1), so an entry of S can underflow only if it is below 2^-1022 times its row
        # maximum, far below the rounding of the row.
        self.er = -np.frexp(rmax)[1]
        e = np.frexp(av)[1] + self.er[:, None]               # exponent of each entry of D₁ a (exact)
        # maximum over the non-zero entries of each column (every column has one, checked above). No sentinel value:
        # an int64 sentinel in np.where is cast to the int32 of the exponents under NumPy 2 and becomes 0, which
        # disabled the scaling of every column holding a zero.
        self.ec = -np.max(e, axis=0, where=(av != 0.0), initial=np.iinfo(e.dtype).min)
        S = np.ldexp(av, self.er[:, None] + self.ec[None, :])
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError as exc:
            raise DomainError("the matrix is singular (the factorisation fails)") from exc
        if not np.all(np.isfinite(Si)):
            raise DomainError("the matrix is singular (the inverse is not finite)")
        N = np.abs(Si) @ np.abs(S)
        if not np.all(np.isfinite(N)):
            raise DomainError("the matrix is singular to working precision (|S⁻¹||S| is not finite)")
        # ρ(N) ≤ ‖N‖_∞: the eigenvalues are computed only when the cheap bound exceeds the threshold
        kappa = float(N.sum(axis=1).max())
        if kappa > _KAPPA_MAX:
            kappa = float(np.max(np.abs(np.linalg.eigvals(N))))
        if not np.isfinite(kappa) or kappa > _KAPPA_MAX:
            raise DomainError(f"the matrix is singular to working precision: its scaled condition number "
                              f"ρ(|a⁻¹||a|) = {kappa:.3g} exceeds 1/(100 ε) = {_KAPPA_MAX:.3g}")
        self.kappa = kappa
        self.a = av
        self.S = S
        self.Si = Si
        self.n = av.shape[0]
        # an entry of a whose entry of S is beyond 2^-1000 (a row spanning more than the range): S is not D₁aD₂, and
        # the residual of a solve is then always computed exactly (_refine)
        self.lost = bool(np.any((av != 0.0) & (np.abs(S) < 2.0**-1000)))
        aS = np.abs(S)
        self.smin = float(np.min(aS, where=aS != 0.0, initial=1.0))   # smallest non-zero |S_ij|
        aSi = np.abs(Si)
        self.simin = float(np.min(aSi, where=aSi != 0.0, initial=1.0))   # smallest non-zero |(S⁻¹)_ij|

    def plain(self, R: np.ndarray) -> tuple:
        """The term D₁ R (R of shape (n, ...)), for ``solve_terms``."""
        mR, eR = np.frexp(R)
        return 1.0, mR, eR + self.er.reshape((-1,) + (1,) * (R.ndim - 1)).astype(eR.dtype), ()

    def product(self, M: np.ndarray, V: np.ndarray, spec: str, axes: tuple, sign: float = -1.0) -> tuple:
        """The term ± D₁ (Σ M ⋆ V): the products M_i… V_… of ``spec`` (an einsum that keeps every index, i first), as
        products of mantissas and sums of exponents (row scaling included), summed over ``axes`` by ``solve_terms``."""
        mM, eM = np.frexp(M)
        mV, eV = V if isinstance(V, tuple) else np.frexp(V)      # V as a float array, or as pairs (mantissa, exponent)
        mant = np.einsum(spec, mM, mV)
        expo = np.einsum(spec, eM, np.ones_like(eV)) + np.einsum(spec, np.ones_like(eM), eV)
        expo += self.er.reshape((-1,) + (1,) * (expo.ndim - 1)).astype(expo.dtype)
        t = _Prod((sign, mant, expo, axes))
        t.factors = (mM, mV, spec)           # the exact products, for the exact sums (``_exact_rows``)
        return t

    def solve_terms(self, *terms, pairs: bool = False):
        """a⁻¹ R = D₂ S⁻¹ D₁ R (``_solve_once``), then checked and refined (``_refine``). With ``pairs``, the solution
        as pairs (mantissas, exponents): an entry beyond the range keeps its digits for the terms formed from it (the
        sharp −a⁻¹ a♯ x of a solution x = 2^-1600, say, and from it the curvature)."""
        st: dict = {}
        X = self._solve_once(*terms, stats=st)
        if X.size == 0:
            return (X, np.zeros(X.shape, dtype=np.int64)) if pairs else X
        XM, XE = self._refine(terms, X, st)
        if pairs:
            return XM, XE
        return np.ldexp(XM, np.clip(XE, -4000, 4000).astype(np.int32))

    def _refine(self, terms, X: np.ndarray, st: dict) -> tuple:
        """Iterative refinement where the solve lost digits. The factorisation of S has its own pivots, which can differ
        from those of a in its own units: an entry of the right-hand side can then be swamped by those of other rows,
        and a component of the solution (the largest one in the units of a, say) loses all its digits, while the
        residual stays small next to |S||y| only in the norm. And an entry of S far below its row can underflow, so that
        S is no longer D₁ a D₂. The residual is therefore taken against a itself: r = D₁R − (D₁aD₂) y, y = D₂⁻¹X, each
        product formed from the mantissas and exponents of a_ij and X_j, each product of mantissas as four exact
        products of halves (``_split26``): the residual of the right-hand side as formed is exact. Its componentwise backward error,
        ω_i = |r_i| / (|D₁aD₂||y| + |D₁R|)_i, is first estimated in floating point, from the plain sums of D₁R and
        from S y (one matrix product): where it is at most 2^-30, no term, entry of y or product S_ij y_j lies beyond
        2^±1000, and no entry of S underflowed (``lost``), as for every ordinary input, X is returned as it is (bit
        for bit). Elsewhere the residual
        and the denominators of ω are computed exactly (integers, ``_exact_rows``), the solution of the residual is
        added to X, and so on (the iterative refinement of LAPACK's xGERFS, with an exact residual). The correction is
        a⁻¹ r in rational arithmetic up to order 8 (``_solve_exact``: an approximate S⁻¹ need not contract where
        entries of S underflowed), else S⁻¹ r with the rows of r grouped by scale (``_solve_by_scales``). X is kept as
        pairs (mantissas, exponents), and returned as such. The refinement stops when ω ≤ 2^-50, when the correction
        no longer changes X, or when ω ≤ 2^-30 no longer halves; a correction that leaves X unchanged while
        ω > 2^-30, or 8 steps without stopping, raise :class:`~errorcalculus.NonFiniteError`."""
        rest = X.ndim - 1
        ecs = self.ec.astype(np.int64).reshape((-1,) + (1,) * rest)
        mS, eS = np.frexp(self.a)                    # D₁ a D₂ from the entries of a: exact, even where S underflowed
        eS = (eS.astype(np.int64) + self.er.astype(np.int64)[:, None] + self.ec.astype(np.int64)[None, :])
        eS = eS.reshape(eS.shape + (1,) * rest)

        hS, lS = _split26(mS)

        def sy(XM, XE):                             # the terms −(D₁aD₂) y, y = D₂⁻¹ X: each product of two mantissas
            hX, lX = _split26(XM)                   # as four products of halves of 26 bits, each exact
            ex = eS + (XE - ecs)[None]
            return [(-1.0, np.einsum("ij,j...->ij...", u, v), ex, (1,)) for u in (hS, lS) for v in (hX, lX)]

        XM, XE = np.frexp(X)
        XE = XE.astype(np.int64)
        XM0, XE0 = XM, XE                            # the solution as it is, as pairs (exact)
        # the float check: ω from the plain sums of D₁R and from S y (one matrix product); a column with a term or an
        # entry of y beyond 2^±1000, or a matrix whose S lost entries, goes to the exact check
        n = self.n
        with np.errstate(all="ignore"):
            Y = np.ldexp(X, np.clip(-ecs, -4000, 4000).astype(np.int32))
            Y2 = Y.reshape(n, -1)
            num = st["R1"].reshape(n, -1) - self.S @ Y2
            den = np.abs(st["R1"]).reshape(n, -1) + np.abs(self.S) @ np.abs(Y2)   # |D₁R| + |S||y|, as in LAPACK
            aY = np.abs(Y2)
            # an entry of y, or a product S_ij y_j, beyond 2^±1000
            inr = (aY * self.smin >= 2.0**-1000) & (aY <= 2.0**1000)
            farY = np.any((X.reshape(n, -1) != 0.0) & np.logical_not(inr), axis=0)
            # R1 itself is rounded, by up to N ε Σ|entries| (2^800 + 2^-600 − 2^800 formed as 0): the check holds only
            # where that bound is small next to the denominator; elsewhere the exact check decides
            # This bound is applied to the columns with an entry out of the normal range in the units of a (a product
            # a_01 x_1 = 2^-1200, absorbed once scaled): an ordinary cancellation (the sharp of solve(a, a), say) is
            # left to the floating-point result, as in earlier versions
            Tn = st["T"].reshape(n, -1) if st["T"] is not None else np.zeros(den.shape)
            wild = np.asarray(st["wild"]).reshape(1, -1)
            formed = ((st["N"] + 1) * 2.0**-53 * Tn <= _OMEGA * den) | ~wild
            ok = ((np.abs(num) <= _OMEGA * den) & formed) | ((den == 0.0) & ((Tn == 0.0) | ~wild))
        bad = (~np.all(ok, axis=0) | farY | np.asarray(st["out"]).reshape(-1) | self.lost).reshape(X.shape[1:])
        if not np.any(bad):
            return XM0, XE0
        allt = list(terms) + sy(XM, XE)
        nt = len(terms)
        # the denominator of ω: |D₁R| + |D₁aD₂||y|, with D₁R the right-hand side as formed, summed exactly once (the
        # absolute values of its terms would overstate it where they cancel: ω ≈ 1 accepted as ω ≈ 2^-400)
        RM, RE = self._exact_rows(list(terms), bad)
        rabs = (1.0, np.abs(RM), RE, ())

        def asy(XM, XE):                            # the terms |D₁aD₂||y| (rounded products: a denominator)
            return (1.0, np.abs(np.einsum("ij,j...->ij...", mS, XM)), eS + (XE - ecs)[None], (1,))
        # X is refined as pairs (mantissa, exponent): an entry of the solution beyond the range (x₃ = −2^-1219, say)
        # is kept, so that the entries that depend on it (x₁ = −2^1010 x₃ = 2^-209) come out right; the floats are
        # formed at the end
        first = bad.copy()
        last = np.full(bad.shape, math.inf)        # per column: each column of X settles on its own
        for _ in range(_REFINE_STEPS):
            EM, EE = self._exact_rows(allt, bad)
            DM, DE = self._exact_rows([rabs, asy(XM, XE)], bad)
            with np.errstate(all="ignore"):
                om = np.where(DM != 0.0, np.ldexp(np.abs(EM) / np.where(DM != 0.0, DM, 1.0),
                                                  np.clip(EE - DE, -4000, 4000).astype(np.int32)), 0.0)
            omega = np.max(om, axis=0)              # (columns)
            bad = bad & ~(omega <= _SETTLED)
            if not np.any(bad):
                break
            parts: list = []
            if self.n <= _EXACT_N and self._inv_exact() is not None:
                self._solve_exact(EM, EE, bad, ecs, parts)
            else:
                self._solve_by_scales(EM, EE, parts)
            XMn, XEn = self._add_parts(XM, XE, parts, bad)
            if not np.all(np.isfinite(XMn)):
                return np.where(first[None], XMn, XM0), XE0   # refused by the caller (not finite)
            if np.any(bad & ~np.any((XMn != XM) | (XEn != XE), axis=0) & (omega > _OMEGA)):
                # the correction no longer moves a column whose residual is not small: the approximate inverse does
                # not contract (entries of S underflowed), and the column is not settled
                raise NonFiniteError("the solution does not settle to working precision (iterative refinement)")
            # a column is settled when the correction no longer moves it (its entries are then exact to the last
            # digit of the pairs), or when it is accurate and no longer improving; a correction that moves only
            # entries far beyond the range (their floats unchanged) goes on only while the residual shrinks (an
            # approximate S⁻¹ need not contract there: the entries of S that underflowed are missing from it), or while
            # the residual is above 2^-30: such a column cannot be returned as it is, so going on can only settle it
            # (the exact correction, rounded entry by entry, can need two steps: x₀ = −2^-900 + 2^-900 = 0, then
            # x₀ = −2^-1100, its float 0 in both)
            fl, fln = (np.ldexp(XM, np.clip(XE, -4000, 4000).astype(np.int32)),
                       np.ldexp(XMn, np.clip(XEn, -4000, 4000).astype(np.int32)))
            moved = np.any(fln != fl, axis=0)
            deep = np.any((XMn != XM) | (XEn != XE), axis=0) & ((omega <= 0.5 * last) | (omega > _OMEGA))
            still = (moved | deep) & ~((omega <= _OMEGA) & (omega > 0.5 * last))
            upd = (bad & still)[None]
            XM, XE = np.where(upd, XMn, XM), np.where(upd, XEn, XE)
            bad = bad & still
            if not np.any(bad):
                break
            last = omega
            allt[nt:] = sy(XM, XE)
        else:
            raise NonFiniteError("the solution does not settle to working precision (iterative refinement)")
        # the solution returned is checked once more, exactly: a column whose refinement stopped (no longer moving, or
        # moving only beyond the range) with a backward error above 2^-30 is refused, not returned
        allt[nt:] = sy(XM, XE)
        EM, EE = self._exact_rows(allt, first)
        DM, DE = self._exact_rows([rabs, asy(XM, XE)], first)
        with np.errstate(all="ignore"):
            om = np.where(DM != 0.0, np.ldexp(np.abs(EM) / np.where(DM != 0.0, DM, 1.0),
                                              np.clip(EE - DE, -4000, 4000).astype(np.int32)),
                          np.where(EM != 0.0, np.inf, 0.0))
        if np.any(first & ~(np.max(om, axis=0) <= _OMEGA)):
            raise NonFiniteError("the solution does not settle to working precision (iterative refinement)")
        return np.where(first[None], XM, XM0), np.where(first[None], XE, XE0)

    def _add_parts(self, XM, XE, parts, cols) -> tuple:
        """X + Σ parts, entry by entry of the columns ``cols``, as exact sums rounded once (pairs)."""
        n = self.n
        XM2, XE2 = XM.reshape(n, -1).copy(), XE.reshape(n, -1).copy()
        flat = [(Y.reshape(n, -1), np.asarray(sh).reshape(n, -1), None if mk is None else np.asarray(mk).reshape(n, -1))
                for Y, sh, mk in parts]
        for r in np.flatnonzero(cols.ravel()).tolist():
            for i in range(n):
                lst = []
                bad_ = None
                m0 = float(XM2[i, r])
                if not math.isfinite(m0):
                    bad_ = m0
                elif m0:
                    lst.append(_ext._int53(m0, int(XE2[i, r])))
                for Y, sh, mk in flat:
                    if mk is not None and not mk[i, r]:
                        continue
                    y = float(Y[i, r])
                    if not math.isfinite(y):
                        bad_ = y
                    elif y:
                        lst.append(_ext._int53(y, int(sh[i, r])))
                if bad_ is not None:
                    XM2[i, r], XE2[i, r] = bad_, 0
                elif lst:
                    XM2[i, r], XE2[i, r] = _ext._exact_sum(lst)
                else:
                    XM2[i, r], XE2[i, r] = 0.0, 0
        return XM2.reshape(XM.shape), XE2.reshape(XE.shape)

    def _inv_exact(self):
        """a⁻¹ in rational arithmetic (Gauss–Jordan on the exact entries of a), computed once; None if a is singular."""
        if not hasattr(self, "_ainv"):
            n = self.n
            M = [[Fraction(float(v)) for v in row] + [Fraction(int(i == j)) for j in range(n)]
                 for i, row in enumerate(self.a)]
            self._ainv = None
            for c in range(n):
                piv = next((r for r in range(c, n) if M[r][c] != 0), None)
                if piv is None:
                    return None
                M[c], M[piv] = M[piv], M[c]
                pv = M[c][c]
                M[c] = [v / pv for v in M[c]]
                for r in range(n):
                    if r != c and M[r][c] != 0:
                        f = M[r][c]
                        M[r] = [v - f * w for v, w in zip(M[r], M[c])]
            self._ainv = [row[n:] for row in M]
        return self._ainv

    def _solve_exact(self, EM, EE, bad, ecs, parts) -> None:
        """X-units correction a⁻¹ D₁⁻¹ r for r = EM·2^EE (D₁ units), in rational arithmetic, rounded once per entry
        (pairs, left in ``parts``). Used by the refinement up to order ``_EXACT_N``: an approximate S⁻¹ need not
        contract where entries of S = D₁aD₂ underflowed (a row of a spanning more than the range), the exact one
        does, in one step."""
        Ai = self._inv_exact()
        n = self.n
        EMf, EEf = EM.reshape(n, -1), EE.reshape(n, -1)
        DM = np.zeros(EMf.shape)
        DE = np.zeros(EMf.shape, dtype=np.int64)
        for r in np.flatnonzero(bad.ravel()).tolist():
            col = EMf[:, r]
            if not np.all(np.isfinite(col)):           # a residual that is not finite: so is the correction
                DM[:, r] = np.nan
                continue
            rhs = []
            for i in range(n):
                m_ = float(EMf[i, r])
                rhs.append(Fraction(m_) * Fraction(2) ** int(EEf[i, r] - self.er[i]) if m_ else Fraction(0))
            for i in range(n):
                v = sum((Ai[i][j] * rhs[j] for j in range(n) if rhs[j]), Fraction(0))
                if v:
                    DM[i, r], DE[i, r] = _ext.xfrac(v)
        parts.append((DM.reshape(EM.shape), DE.reshape(EE.shape), None))

    def _solve_by_scales(self, EM, EE, parts) -> None:
        """D₂ S⁻¹ r for r = EM·2^EE (D₁ units): the rows of r are grouped by order of magnitude (windows of 2^64 below
        the largest of each column), each group solved on its own (linearity), and the solutions added. Solved at
        once, a residual 2^-701 next to 2^799 is swamped by the elimination, as the right-hand side was, and the
        refinement stalls. The solution is left in ``parts`` (see ``_solve_once``)."""
        live = EM != 0.0
        lo = np.iinfo(np.int64).min
        top = np.max(EE, axis=0, where=live, initial=lo)
        grp = np.where(live, (top[None] - EE) // _GROUP, -1)
        for g in range(int(np.max(grp, initial=-1)) + 1):
            m_ = grp == g
            if np.any(m_):
                self._solve_once((1.0, np.where(m_, EM, 0.0), np.where(m_, EE, 0), ()), parts=parts)

    def _solve_once(self, *terms, parts=None, stats=None) -> np.ndarray:
        """a⁻¹ R = D₂ S⁻¹ D₁ R, for D₁ R given as a sum of terms (sign, mantissas, exponents, axes summed); every entry
        of a term is mantissa·2^exponent, formed by one scaling. Where every entry of a column of D₁ R lies within
        2^±1000, the column is summed and solved in floating point, as before. A column with an entry beyond 2^±1000 (a
        right-hand side in units far below or above the row of a that holds it) is summed exactly, row by row
        (integers, one rounding: the terms can cancel beyond the range), then split by linearity into bands of 2^1000
        (its rows within 2^1000 of the largest, the next 2^1000, and so on); each band is scaled by the power of 2
        closest to 1 that brings it within 2^±1000, solved, scaled back, and the solutions are added. A small entry next to a large one keeps its
        digits. Without it, a right-hand side 2^-1070 times smaller than its row was solved from a subnormal number."""
        rest = terms[0][1].ndim - 1 - len(terms[0][3])
        tops, bots = [], []
        wild = None         # per column: an entry out of the normal range in the units of a (before the scaling D₁)
        for _, mant, expo, axes in terms:
            red = (0,) + tuple(axes)
            nz = mant != 0.0
            tops.append(np.max(expo, axis=red, where=nz, initial=np.iinfo(expo.dtype).min))
            bots.append(np.min(expo, axis=red, where=nz, initial=np.iinfo(expo.dtype).max))
        top = np.max(np.stack(tops), axis=0) if len(tops) > 1 else tops[0]
        bot = np.min(np.stack(bots), axis=0) if len(bots) > 1 else bots[0]
        top64, bot64 = top.astype(np.int64), bot.astype(np.int64)
        out = (top != np.iinfo(top.dtype).min) & ((top64 > 1000) | (bot64 < -1000))
        live_c = top != np.iinfo(top.dtype).min
        er64 = self.er.astype(np.int64)
        # (an entry is mantissa·2^exponent with a mantissa in [1/4, 1) for a product of two: margin of 2 below)
        if stats is not None and er64.size and np.any(live_c & ((top64 - int(er64.min()) > 1024)
                                                                 | (bot64 - int(er64.max()) < -1019))):
            for _, mant, expo, axes in terms:      # only where an entry can be out of range in the units of a
                red = (0,) + tuple(axes)
                eo = (expo.astype(np.int64) + np.frexp(mant)[1].astype(np.int64)    # the exponent of the entry itself
                      - er64.reshape((-1,) + (1,) * (expo.ndim - 1)))
                w = np.any((mant != 0.0) & ((eo < -1021) | (eo > 1024)), axis=red)
                wild = w if wild is None else wild | w
        if wild is None:
            wild = np.zeros(top.shape, dtype=bool)
        R1 = None                                     # the plain sums (every column; kept where out is False)
        T, N = None, 0                                # Σ |entries| and their number per row: the rounding of R1
        for sign, mant, expo, axes in terms:
            v = np.ldexp(mant, np.clip(expo, -4000, 4000).astype(np.int32))
            tt = v.sum(axis=axes) if axes else v     # a sum over no axis would turn −0 into +0
            if R1 is None:
                R1 = tt if sign > 0 else -tt
            else:
                R1 = R1 + tt if sign > 0 else R1 - tt
            if stats is not None and np.any(wild):
                av = np.abs(v).sum(axis=axes) if axes else np.abs(v)
                T = av if T is None else T + av
                N += int(np.prod([mant.shape[a] for a in axes], dtype=np.int64)) if axes else 1
        if stats is not None:
            stats.update(R1=R1, out=out, T=T, N=N, wild=wild)
        if R1.size == 0:
            return np.zeros(R1.shape)
        ecs = self.ec.reshape((-1,) + (1,) * rest)
        if not np.any(out):
            Y = np.linalg.solve(self.S, R1.reshape(self.n, -1)).reshape(R1.shape)
            if parts is not None:
                parts.append((Y, np.broadcast_to(ecs, Y.shape), None))
            return np.ldexp(Y, ecs)
        EM, EE = self._exact_rows(terms, out)
        live = EM != 0.0
        lo = np.iinfo(np.int64).min
        top2 = np.max(EE, axis=0, where=live, initial=lo)
        bot2 = np.min(EE, axis=0, where=live, initial=np.iinfo(np.int64).max)
        has = out & (top2 != lo)
        nb = int(np.max(np.where(has, (top2 - bot2) // 1000, 0), initial=0)) + 1     # number of bands
        X = None
        hi_ = np.iinfo(np.int64).max
        for band in range(nb):
            keep = has[None] & live & ((top2[None] - EE) // 1000 == band)
            # the band is shifted only as far as needed to bring it within 2^±1000 (not at all if it is there): a
            # component of the solution far below the top of the band keeps its digits
            bt = np.max(EE, axis=0, where=keep, initial=lo)
            bb_ = np.min(EE, axis=0, where=keep, initial=hi_)
            some = bt != lo
            c = np.where(some & (bt > 1000), 1000 - bt,
                         np.where(some & (bb_ < -1000), np.minimum(-1000 - bb_, 1000 - bt), 0))   # (columns)
            Rb = np.ldexp(np.where(keep, EM, 0.0), np.clip(EE + c[None], -4000, 4000).astype(np.int32))
            if band == 0:
                Rb = np.where(out[None], Rb, R1)
            elif not np.any(Rb):
                continue
            Y = np.linalg.solve(self.S, Rb.reshape(self.n, -1)).reshape(Rb.shape)
            if parts is not None:
                parts.append((Y, np.broadcast_to(ecs - c[None], Y.shape), None if X is None else
                              np.broadcast_to(out[None], Y.shape)))
            Yb = np.ldexp(Y, np.clip(ecs - c[None], -4000, 4000).astype(np.int32))
            X = Yb if X is None else np.where(out[None], X + Yb, X)
        return X

    def _exact_rows(self, terms, out) -> tuple:
        """(mantissas, exponents) of Σ_terms ± Σ_axes mantissa·2^exponent, row by row, for the columns of ``out``:
        summed exactly (integers) and rounded once (0 elsewhere). A term of ``product`` enters as its exact products."""
        n, size = self.n, out.size
        cols = np.flatnonzero(out.ravel())
        acc: dict = {}
        nonfinite: dict = {}      # an inf or nan already in a term (an overflow refused by name further on): kept as is
        terms = [u for t in terms for u in (t.exact_terms() if isinstance(t, _Prod) else [t])]
        for sign, mant, expo, axes in terms:
            k = len(axes)
            if k:
                dest = tuple(range(mant.ndim - k, mant.ndim))
                mt, ex = np.moveaxis(mant, tuple(axes), dest), np.moveaxis(expo, tuple(axes), dest)
            else:
                mt, ex = mant[..., None], expo[..., None]
            mt = mt.reshape(n, size, -1)
            ex = ex.reshape(n, size, -1)
            for r in cols.tolist():
                for i in range(n):
                    row = mt[i, r]
                    for j in np.flatnonzero(row).tolist():
                        f = float(row[j])
                        if not math.isfinite(f):
                            nonfinite[(i, r)] = nonfinite.get((i, r), 0.0) + (f if sign > 0 else -f)
                            continue
                        v, e = _ext._int53(f, int(ex[i, r, j]))
                        acc.setdefault((i, r), []).append((v if sign > 0 else -v, e))
        EM = np.zeros((n, size))
        EE = np.zeros((n, size), dtype=np.int64)
        for (i, r), lst in acc.items():
            EM[i, r], EE[i, r] = _ext._exact_sum(lst)
        for (i, r), f in nonfinite.items():
            EM[i, r], EE[i, r] = f, 0
        return EM.reshape((n,) + out.shape), EE.reshape((n,) + out.shape)

    def scaled(self, M: np.ndarray) -> np.ndarray:
        """D₁ M D₂ on the first two axes of M (n, n, ...)."""
        tail = (1,) * (M.ndim - 2)
        return np.ldexp(M, (self.er[:, None] + self.ec[None, :]).reshape((self.n, self.n) + tail))

    def scaled_shifted(self, M: np.ndarray, limit: int = 1000, exact_far: bool = False) -> tuple:
        """(D₁ M_s D₂ 2^c_s, c, wide) for M of shape (n, n, k): the slice s is scaled by one power of 2 per entry, and
        by 2^c_s. c_s = 0 when every non-zero scaled entry lies in [2^(-limit-1), 2^limit) (limit 500 for a slice
        whose traces are squared, so that every product of two entries is normal); otherwise c_s centres the
        exponents of its non-zero entries, which keeps them in that range when they span at most 2^(2 limit - 2).
        A slice that spans more (two scales of one source) cannot be scaled by one power: its index is in ``wide``,
        its entries are 0 in the result, and the caller computes its traces exactly (``exact_slice``). With
        ``exact_far``, every slice out of range is so (the sharp of det: its curvature ½(tr² − tr(PP)) is a difference
        of squares, which cancels)."""
        E = (self.er[:, None] + self.ec[None, :])[:, :, None]
        k = M.shape[2]
        with np.errstate(all="ignore"):
            S = np.ldexp(M, E)                       # exact wherever the scaled entry is normal
            a = np.abs(S)
            nz = M != 0.0
            mx = np.max(a, axis=(0, 1)) if M.size else np.zeros(k)
            low = np.any(nz & (a < 2.0 ** (-limit - 1)), axis=(0, 1)) if M.size else np.zeros(k, dtype=bool)
        far = (low | ~(mx < 2.0**limit)) & (np.any(nz, axis=(0, 1)) if M.size else np.zeros(k, dtype=bool))
        c = np.zeros(k, dtype=np.int32)
        wide = _EMPTY_IDX
        if np.any(far):
            idx = np.flatnonzero(far)
            mM, eM = np.frexp(M[:, :, idx])
            e = (eM + E.astype(eM.dtype)).astype(np.int64)
            w = M[:, :, idx] != 0.0
            hi = np.max(e, axis=(0, 1), where=w, initial=np.iinfo(np.int64).min)
            lo = np.min(e, axis=(0, 1), where=w, initial=np.iinfo(np.int64).max)
            fits = (hi - lo <= 2 * limit - 2) & (not exact_far)
            cs = -((hi + lo) // 2)
            S = np.array(S)
            S[:, :, idx[fits]] = np.ldexp(mM[:, :, fits], (e[:, :, fits] + cs[fits][None, None, :]).astype(np.int32))
            c[idx[fits]] = cs[fits]
            wide = idx[~fits]
            S[:, :, wide] = 0.0
        if M.size:
            # products of the traces below the range, although every factor is normal (after the shift): a product
            # (S⁻¹)_ji (D₁ M_s D₂ 2^c)_ij of tr(S⁻¹ X) (S⁻¹_01 = −2^-899 times 2^-501), or, for a slice whose curvature is
            # formed (limit 500), a product of P = S⁻¹ X whose square can leave the range in tr(PP): such a slice is
            # computed exactly (``exact_slice``), as a wide one
            aR = a if (wide.size == 0 and not np.any(c)) else np.abs(S)
            thr = 2.0**-500 if limit <= 500 else 2.0**-1000
            if float(np.min(aR, where=aR != 0.0, initial=np.inf)) * self.simin < thr:
                live = aR != 0.0
                mn = np.min(aR, axis=(0, 1), where=live, initial=np.inf)
                risky = mn * self.simin < thr
            else:
                risky = np.zeros(k, dtype=bool)
            if np.any(risky):
                if limit > 500:     # the trace only: the products of its diagonal
                    with np.errstate(all="ignore"):
                        Q = np.abs(self.Si.T)[:, :, None] * aR
                    risky &= np.any(live & (self.Si.T != 0.0)[:, :, None] & (Q < thr), axis=(0, 1))
                new = np.setdiff1d(np.flatnonzero(risky), wide)
                if new.size:
                    S = np.array(S)
                    S[:, :, new] = 0.0
                    c[new] = 0
                    wide = np.union1d(wide, new).astype(_EMPTY_IDX.dtype)
        return S, c, wide

    def exact_slice(self, M_s: np.ndarray) -> tuple:
        """(tr(S⁻¹ X), S⁻¹ X) with X = D₁ M_s D₂, in exact rational arithmetic (S⁻¹ as computed), for a slice that no
        single power of 2 brings into range."""
        if not hasattr(self, "_Sif"):
            self._Sif = [[Fraction(float(v)) for v in row] for row in self.Si]
        Mi = self._Sif
        n = self.n
        X = [[Fraction(float(M_s[i, j])) * Fraction(2) ** int(self.er[i] + self.ec[j]) if M_s[i, j] else Fraction(0)
              for j in range(n)] for i in range(n)]
        P = [[sum((Mi[i][l] * X[l][j] for l in range(n) if X[l][j]), Fraction(0)) for j in range(n)] for i in range(n)]
        return sum((P[i][i] for i in range(n)), Fraction(0)), P


def _ftrace2(P: list, Q: list) -> Fraction:
    """tr(P Q) for square matrices of rationals."""
    n = len(P)
    return sum((P[i][l] * Q[l][i] for i in range(n) for l in range(n)), Fraction(0))


def _as_shifted(r: Fraction) -> tuple:
    """A rational as (y, c) with r ≈ y 2^-c (the convention of _times_d)."""
    m, e = _ext.xfrac(r)
    return m, -e


def _times_d(d: float, parts: list) -> np.ndarray:
    """d · Σ_t y_t 2^-c_t for parts [(y_t, c_t)] or [(y_t, c_t, x_t)] (arrays of one shape; x_t a dict index → exact
    rational, used in place of y_t 2^-c_t at those indices): d·(y_1 + y_2 + …) where every c_t is 0 and no exact
    rational is given (the plain formula); elsewhere the terms are summed exactly and multiplied by d with extended
    exponents, rounded once, so that neither the sum nor its product with d leaves the range (or cancels) before the
    end."""
    ys = [np.asarray(p[0], dtype=float) for p in parts]
    cs = [np.asarray(p[1]) for p in parts]
    xs = [p[2] if len(p) > 2 else {} for p in parts]
    with np.errstate(all="ignore"):
        plain = ys[0]
        for y in ys[1:]:
            plain = plain + y
        plain = d * plain
    shifted = np.zeros(plain.shape, dtype=bool)
    for c in cs:
        shifted |= np.broadcast_to(c != 0, plain.shape)
    for x in xs:
        for j in x:
            shifted[np.unravel_index(j, plain.shape) if plain.ndim else ()] = True
    if not np.any(shifted):
        return plain
    out = np.array(plain, dtype=float)
    dp = _ext.xf(d)
    ysb = [np.broadcast_to(y, plain.shape) for y in ys]
    csb = [np.broadcast_to(c, plain.shape) for c in cs]
    for ix in map(tuple, np.argwhere(shifted)):
        terms = []
        for y, c, x in zip(ysb, csb, xs):
            j = int(np.ravel_multi_index(ix, plain.shape)) if plain.ndim else 0
            if j in x:
                terms.append(_ext.xfrac_exact(x[j]))
                continue
            v = float(y[ix])
            if v:
                mv, ev = math.frexp(v)
                terms.append((mv, ev - int(c[ix])))
        out[ix] = _ext.xval(_ext.xprod(dp, _ext.xsum_exact(terms))) if terms else 0.0
    return out


def _det_rescaled(S: np.ndarray) -> tuple[float, int]:
    """(δ, p) with det S = δ 2^p and δ of order 1, when det S itself is not a normal number although det a can be one:
    each factor of an equilibrated matrix of size n can be 1/2 or less, so that det S goes down to 2^-n and below
    (subnormal, hence without its digits, or 0), or up beyond the largest float for a large dense matrix. The columns
    of S are scaled by powers of 2 whose exponents sum to −p, and the pivots of the factorisation are the same. The
    scaling is exact except for subnormal entries of S, far below the rounding of their row."""
    n = S.shape[0]
    sign, logdet = np.linalg.slogdet(S)
    if sign == 0.0 or not np.isfinite(logdet):  # pragma: no cover - S was inverted and its κ_s checked
        raise DomainError("the matrix is singular (its determinant is zero)")
    p = int(round(float(logdet) / float(np.log(2.0))))
    q, r = divmod(-p, n)
    cols = np.full(n, q)
    cols[:r] += 1
    return float(np.linalg.det(np.ldexp(S, cols[None, :]))), p


def solve(a, b):
    """Solution x of a x = b (a: n × n; b: n or n × p), with the rules of the module documentation."""
    a, b = _lift(a), _lift(b)
    m = _model_of((a, b))
    if m is None:
        return np.linalg.solve(a, b)
    A_ = _as_qa(a, m)
    B_ = _as_qa(b, m)
    n = _square(A_)
    if B_.ndim not in (1, 2) or B_.shape[0] != n:
        raise InputError(f"b must have shape ({n},) or ({n}, p), got {B_.shape}")
    av, bv = A_._v, B_._v
    eq = _Equilibrated(av)
    with np.errstate(all="ignore"):
        xp = eq.solve_terms(eq.plain(bv), pairs=True)
        x = np.ldexp(xp[0], np.clip(xp[1], -4000, 4000).astype(np.int32))
    if not np.all(np.isfinite(x)):
        raise NonFiniteError("the solution is not finite (overflow)")
    vec = B_.ndim == 1
    sup = _union(A_._sup, B_._sup)
    k = len(sup)
    # Every right-hand side is D₁ R, with D₁ R = D₁ (r − Σ_j M_ij v_j): the terms of b are scaled by their row, and each
    # product M_ij v_j is formed with ONE scaling (mantissas multiplied, exponents of both factors and of the row
    # added), so that it cannot underflow or overflow before its row scaling, whether the row is in tiny units (the
    # product of two small factors) or in huge units (a small factor times a large one); a column of the result far
    # below or above the range is solved after a power-of-2 scaling (solve_terms).
    lsolve, plain, prod = eq.solve_terms, eq.plain, eq.product
    Sa = _expand(A_._S, A_._sup, sup)                     # a♯ (n, n, k)
    Sb = plain(_expand(B_._S, B_._sup, sup))              # D₁ b♯ (n, [p,] k)

    # x, and the sharp of x for the curvature, enter the next terms as pairs: a component of the solution below the
    # range (x = 2^-1600) is a factor of terms that are normal (its sharp a⁻¹ a♯ x, then a♯ Γ[a, x])
    with np.errstate(all="ignore"):
        if vec:
            Xsp = lsolve(Sb, prod(Sa, xp, "ijk,j->ijk", (1,)), pairs=True)
        else:
            Xsp = lsolve(Sb, prod(Sa, xp, "ijk,jp->ijpk", (1,)), pairs=True)
        Xs = np.ldexp(Xsp[0], np.clip(Xsp[1], -4000, 4000).astype(np.int32))
    A = Z = B = K = None
    zg = bg = _EMPTY_IDX
    if m._order == 1:
        Z = np.zeros(x.shape + (0,), dtype=bool)
        return QuantityArray._make(m, x, Xs, sup, None, Z, zg, None, bg, None)
    Px = (_partner(m, Xsp[0], sup), _partner(m, Xsp[1], sup).astype(np.int64))   # Γ[a_ij, x_j] (or paired), as pairs
    Ab = plain(B_._A)                                      # D₁ A[b]
    with np.errstate(all="ignore"):
        if vec:
            Ax = lsolve(Ab, prod(A_._A, xp, "ij,j->ij", (1,)), prod(Sa, Px, "ijk,jk->ijk", (1, 2)))
        else:
            Ax = lsolve(Ab, prod(A_._A, xp, "ij,jp->ijp", (1,)), prod(Sa, Px, "ijk,jpk->ijpk", (1, 3)))
    zg = _union(A_._zg, B_._zg)
    dep = (_expand(A_._Z, A_._zg, zg, bool).reshape(A_.size, len(zg)).any(axis=0)
           | _expand(B_._Z, B_._zg, zg, bool).reshape(B_.size, len(zg)).any(axis=0))
    Z = np.broadcast_to(dep, x.shape + (len(zg),)).copy()
    if m._bb:
        bg = _union(A_._bg, B_._bg)
        Ba = _expand(A_._B, A_._bg, bg)
        Bb = plain(_expand(B_._B, B_._bg, bg))
        Ka = _expand(A_._K, A_._sup, sup)
        Kb = plain(_expand(B_._K, B_._sup, sup))
        with np.errstate(all="ignore"):
            if vec:
                B = lsolve(Bb, prod(Ba, xp, "ijg,j->ijg", (1,)))
                K = lsolve(Kb, prod(Ka, xp, "ijk,j->ijk", (1,)), prod(Sa, Xsp, "ijk,jk->ijk", (1,)))
            else:
                B = lsolve(Bb, prod(Ba, xp, "ijg,jp->ijpg", (1,)))
                K = lsolve(Kb, prod(Ka, xp, "ijk,jp->ijpk", (1,)), prod(Sa, Xsp, "ijk,jpk->ijpk", (1,)))
    return QuantityArray._make(m, x, Xs, sup, Ax, Z, zg, B, bg, K)


def inv(a):
    """Inverse of a square matrix: ``solve(a, I)``."""
    a = _lift(a)
    m = _model_of((a,))
    if m is None:
        return np.linalg.inv(a)
    n = _square(_as_qa(a, m))
    return solve(a, np.eye(n))


def det(a):
    """Determinant of a square matrix (a :class:`~errorcalculus.Quantity`), with the rules of the module documentation."""
    a = _lift(a)
    m = _model_of((a,))
    if m is None:
        return np.linalg.det(a)
    A_ = _as_qa(a, m)
    _square(A_)
    eq = _Equilibrated(A_._v)
    # det a = det S · 2^-(Σ er + Σ ec); tr(a⁻¹ X) = tr(S⁻¹ D₁ X D₂): everything on the scaled matrix
    shift = -int(eq.er.sum() + eq.ec.sum())
    try:
        with np.errstate(all="ignore"):
            dS = float(np.linalg.det(eq.S))
            if not np.finfo(float).tiny <= abs(dS) < np.inf:
                dS, p = _det_rescaled(eq.S)
                shift += p
    except np.linalg.LinAlgError as exc:  # pragma: no cover - S was inverted above
        raise DomainError("the matrix is singular") from exc
    with np.errstate(all="ignore"):
        d = float(np.ldexp(dS, shift))
    if not np.isfinite(d) or abs(d) < np.finfo(float).tiny:
        e2 = int(np.frexp(dS)[1]) + shift
        raise NonFiniteError(f"the determinant overflows or is subnormal (|det| ≈ 2^{e2}): a subnormal determinant "
                             "would lose its digits silently; rescale the matrix")
    M = eq.Si
    sup = A_._sup
    # Every slice (a source s, a group g, the bias) of D₁ X D₂ whose largest entry is not a normal number is scaled by a
    # power of 2, 2^c, before the traces; the factor 2^-c (2^-2c for a curvature term, quadratic in a♯_s) is applied
    # with d at the end (_times_d), so that a sharp far below or above the entries of a keeps its digits. Where no
    # slice needs it (c = 0), the formulas are the plain ones.
    with np.errstate(all="ignore"):
        Sa, c, wide = eq.scaled_shifted(A_._S, 500, exact_far=True)   # D₁ a♯_s D₂, (n, n, k)
        tr = np.einsum("ij,jik->k", M, Sa)                # tr(a⁻¹ a♯_s) 2^c_s
    exact = {}                                            # slice → (trace, S⁻¹ X), exact, for the wide slices
    if wide.size:
        tr = np.array(tr)
        for j in wide.tolist():
            exact[j] = eq.exact_slice(A_._S[:, :, j])
            tr[j], c[j] = _as_shifted(exact[j][0])
    ds = _times_d(d, [(tr, c, {j: e[0] for j, e in exact.items()})])
    s = {int(sup[j]): float(ds[j]) for j in np.flatnonzero(ds)}
    if m._order == 1:
        return _new(m, d, s, None, frozenset(), None, None)
    with np.errstate(all="ignore"):
        P = np.einsum("ij,jlk->ilk", M, Sa)               # a⁻¹ a♯_s (similar, same traces)
        trPP = np.einsum("ilk,lik->k", P, P)              # tr(a⁻¹ a♯_s a⁻¹ a♯_s)
        curv = 0.5 * (tr * tr - trPP)                     # per source, times 2^(2 c_s)
        c2 = 2 * c
        if m._pair is not None:                           # paired form: ½ Σ_s (tr_s tr_s' − tr(P_s P_s'))
            Pp = _partner(m, P, sup)
            curv_a = 0.5 * (tr * _partner(m, tr, sup) - np.einsum("ilk,lik->k", P, Pp))
            ca = c + _partner(m, c.astype(float), sup).astype(c.dtype)
        else:
            curv_a = curv
            ca = c2
        SA, cA, wA = eq.scaled_shifted(np.asarray(A_._A, dtype=float)[:, :, None])
        trA = float(np.einsum("ij,ji->", M, SA[:, :, 0]))
    xA = None           # the exact trace of the bias slice, when it is wide
    if wA.size:
        xA = eq.exact_slice(np.asarray(A_._A, dtype=float))[0]
        trA, cA0 = _as_shifted(xA)
        cA = np.array([cA0])
    xcurv = {}          # j → exact curvature of a wide slice
    xcurv_a = xcurv     # the same in the paired mode
    if exact:
        # the curvature of a wide slice (and, in the paired mode, of a pair that holds one), exactly: kept as a rational
        # up to the sum over the sources (rounded one by one, two of them can cancel: c v − h² = −2^996 gave 0)
        curv, c2 = np.array(curv), np.array(c2)
        for j, (tj, Pj) in exact.items():
            xcurv[j] = (tj * tj - _ftrace2(Pj, Pj)) / 2
            curv[j], c2[j] = _as_shifted(xcurv[j])
        if m._pair is None:
            curv_a, ca = curv, c2
        else:
            xcurv_a = {}
            curv_a, ca = np.array(curv_a), np.array(ca)
            pos = {int(s): j for j, s in enumerate(sup.tolist())}
            u, v = m._pair
            for src, j in pos.items():
                pj = pos.get(v if src == u else (u if src == v else None))
                if pj is not None and (j in exact or pj in exact):
                    for i in (j, pj):
                        if i not in exact:
                            exact[i] = eq.exact_slice(A_._S[:, :, i])
                    (tj, Pj), (tp, Pp) = exact[j], exact[pj]
                    xcurv_a[j] = (tj * tp - _ftrace2(Pj, Pp)) / 2
                    curv_a[j], ca[j] = _as_shifted(xcurv_a[j])
    Ad = _times_d_sum(d, trA, int(cA[0]), curv_a, ca, xA, xcurv_a)
    z = frozenset(int(g) for g in A_._zg[A_._Z.reshape(A_.size, len(A_._zg)).any(axis=0)])
    beta = kappa = None
    if m._bb:
        with np.errstate(all="ignore"):
            SB, cB, wB = eq.scaled_shifted(A_._B)
            SK, cK, wK = eq.scaled_shifted(A_._K)
            trB = np.einsum("ij,jig->g", M, SB)
            trK = np.einsum("ij,jik->k", M, SK)
        xB, xK = {}, {}
        for T, C, W, src, X in ((trB, cB, wB, A_._B, xB), (trK, cK, wK, A_._K, xK)):
            for j in W.tolist():
                X[j] = eq.exact_slice(src[:, :, j])[0]
                T[j], C[j] = _as_shifted(X[j])
        bterm = _times_d(d, [(trB, cB, xB)])
        kterm = _times_d(d, [(trK, cK, xK), (curv, c2, xcurv)])
        beta = {int(A_._bg[j]): float(bterm[j]) for j in np.flatnonzero(bterm)}
        kappa = {int(sup[j]): float(kterm[j]) for j in np.flatnonzero(kterm)}
    return _new(m, d, s, Ad, z, beta, kappa)


def _times_d_sum(d: float, a: float, ca: int, v: np.ndarray, cv: np.ndarray, xa=None, xv=None) -> float:
    """d · (a 2^-ca + Σ_k v_k 2^-cv_k): the plain d·(a + Σ v) when no shift is used; otherwise the terms are summed
    exactly (a cancellation leaves the small ones intact) and multiplied by d, rounded once. xa (a rational) and xv
    (index → rational) are exact values used in place of a 2^-ca and of v_k 2^-cv_k."""
    xv = xv or {}
    if ca == 0 and not np.any(cv) and xa is None and not xv:
        return d * (a + float(np.sum(v)))
    pairs = [_ext.xfrac_exact(xa)] if xa is not None else []
    terms = [] if xa is not None else [(a, ca)]
    for k, (y, cy) in enumerate(zip(np.asarray(v).ravel(), np.asarray(cv).ravel())):
        if k in xv:
            pairs.append(_ext.xfrac_exact(xv[k]))
        else:
            terms.append((float(y), int(cy)))
    for y, cy in terms:
        if y:
            my, ey = math.frexp(y)
            pairs.append((my, ey - cy))
    if not pairs:
        return 0.0
    return _ext.xval(_ext.xprod(_ext.xf(d), _ext.xsum_exact(pairs)))
