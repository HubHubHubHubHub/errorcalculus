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
(``_Equilibrated._refine``). Up to order 8, and above while the exact elimination stays cheap (sparse integer
matrices up to order 96 or so), such a column is replaced by the exact solution of the system as formed, rounded once
per entry: each entry is the floating-point number nearest to it (subnormal numbers included), an exact zero is +0.
Beyond, it is refined by the factorisation; a column that does not settle is then solved exactly as well, up to order
32 (16 if a column that does not settle has an entry, a term or a product out of range, or if entries of the matrix
underflow once scaled), whatever the cost; above, it is refused by
:class:`~errorcalculus.NonFiniteError` unless it has an exact componentwise backward error of at most 2^-30 against
the right-hand side as formed, or, for a matrix of ordinary scale, an exact normwise one (a solution accepted by the
floating-point check carries an estimated ω).
Near the
threshold the decision can depend on the BLAS library (κ_s is computed in floating point). Every computation
(value, sharp, bias) is done on S and scaled back
(a⁻¹R = D₂ S⁻¹ D₁ R; det through the exponents): without that, a = [[1, 1e20], [1, 1]] (κ_s = 1) would be solved
wrongly by a direct elimination. A non-finite result raises :class:`~errorcalculus.NonFiniteError`.

**Exact paths.** ``det`` computes its derivatives in floating point on S, unless one of the intermediate results
its outputs use is not a normal number (an entry of S⁻¹, a scaled sharp or bias, a product of a trace judged by the
exponents of its factors, a trace, the curvature, a product by d, or the terms an exact zero of S⁻¹ could hide below
2^-1022, when they may exceed 2^-60 of a trace): the outputs concerned are then computed exactly from the integer
adjugate of the matrix (no inverse: d♯_s = ε tr(U a♯_s) with U the adjugate, det a = ε d) and rounded once. In the
certified mode (``Model(certified=True)``) every output of ``solve``, ``inv`` and ``det`` is computed so, from the
integer form of the matrix (module ``_certified``), within a budget beyond which
:class:`~errorcalculus.UncertifiedError` is raised; the refusals of singular matrices above (κ_s) are the same in
both modes, and so may depend on the BLAS library near the threshold.

For ``det``, refusing a singular matrix is a limitation of version 0.1 (det is C² everywhere; a cofactor version
valid at d = 0 will come later).
"""

from __future__ import annotations

import math

import numpy as np

from . import _certified, _ext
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
from .errors import DomainError, InputError, NonFiniteError, UncertifiedError

__all__ = ["solve", "inv", "det"]

_EPS = float(np.finfo(float).eps)
_KAPPA_MAX = 1.0 / (100.0 * _EPS)
_OMEGA = 2.0**-30           # componentwise backward error of a solve above which it is refined (below: the LU
                            # result, bit for bit as in 0.1.3)
_SETTLED = 2.0**-50         # a componentwise backward error this small ends the refinement
_REFINE_STEPS = 8
_EXACT_N = 8              # up to this order, a column sent to the refinement is solved exactly, whatever the cost
_EXACT_BUDGET = 4.0e6     # above it, solved exactly while n³ (1 + (L/1000)²) stays below this (L: the bit size bound
#                           of det S, ``_Equilibrated._exact_affordable``): a few seconds at most for the exact
#                           elimination (sparse integer matrices up to order 96 or so, dense ones up to about 60);
#                           else refined in floating point
_RETRY_N = (32, 16)       # a column that the floating-point refinement does not settle is then solved exactly up to
#                           these orders (all such columns in range; a column with an entry, a term or a product out of
#                           range, or a matrix whose entries underflow once scaled, ``lost``), whatever the cost, as
#                           earlier versions did in rational arithmetic
_GROUP = 64               # width (in binary orders of magnitude) of a group of rows of a residual solved together
_CERT_BUDGET = 2.0e8      # certified mode: computed exactly while n³ (1 + (L/1000)²) + n² C (1 + L/1000) stays below
#                           this (C: the number of right-hand sides or traces, sources included); else UncertifiedError
_TINY = float(np.finfo(float).tiny)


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


def _outer(spec: str, A: np.ndarray, B: np.ndarray, op=np.multiply) -> np.ndarray:
    """``np.einsum(spec, A, B)`` for a spec that keeps every index (no sum), by broadcasting: each entry is then one
    product A·B (or, with ``op=np.add``, one sum A + B), at a fraction of its cost on integers and on large arrays.
    The bits are those of einsum for every product that does not underflow, which covers every use in this module
    (products of mantissas of ``np.frexp``, |m| ≥ 1/2, or of their halves of 26 bits, whose only zero products have a
    zero factor). A zero product is +0 here; einsum can return −0 for a negative product that underflows."""
    ins, out = spec.split("->")
    sa, sb = ins.split(",")
    if "." in spec or not set(sa + sb) <= set(out) or len(set(sa)) < len(sa) or len(set(sb)) < len(sb):
        if op is np.multiply:
            return np.einsum(spec, A, B)
        raise ValueError(spec)                         # pragma: no cover - every spec of this module keeps its indices

    def place(X, s):
        order = sorted(s, key=out.index)
        Xt = np.transpose(X, [s.index(c) for c in order])
        return Xt.reshape([Xt.shape[order.index(c)] if c in s else 1 for c in out])

    r = op(place(A, sa), place(B, sb))
    return r + 0.0 if op is np.multiply else r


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
        return [(sign, _outer(spec, u, w), expo, axes) for u in (hM, lM) for w in (hV, lV)]


class _Retry(Exception):
    """The floating-point refinement does not settle a column, and the exact solution is within ``_RETRY_N``."""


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

    def plain(self, R: np.ndarray) -> tuple:
        """The term D₁ R (R of shape (n, ...)), for ``solve_terms``."""
        mR, eR = np.frexp(R)
        return 1.0, mR, eR + self.er.reshape((-1,) + (1,) * (R.ndim - 1)).astype(eR.dtype), ()

    def product(self, M: np.ndarray, V: np.ndarray, spec: str, axes: tuple, sign: float = -1.0) -> tuple:
        """The term ± D₁ (Σ M ⋆ V): the products M_i… V_… of ``spec`` (an einsum that keeps every index, i first), as
        products of mantissas and sums of exponents (row scaling included), summed over ``axes`` by ``solve_terms``."""
        mM, eM = np.frexp(M)
        mV, eV = V if isinstance(V, tuple) else np.frexp(V)      # V as a float array, or as pairs (mantissa, exponent)
        mant = _outer(spec, mM, mV)
        expo = _outer(spec, eM, eV, np.add)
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
        """Refinement where the solve lost digits. The factorisation of S has its own pivots, which can differ
        from those of a in its own units: an entry of the right-hand side can then be swamped by those of other rows,
        and a component of the solution (the largest one in the units of a, say) loses all its digits, while the
        residual stays small next to |S||y| only in the norm. And an entry of S far below its row can underflow, so that
        S is no longer D₁ a D₂. The residual is therefore taken against a itself: r = D₁R − (D₁aD₂) y, y = D₂⁻¹X, each
        product formed from the mantissas and exponents of a_ij and X_j, each product of mantissas as four exact
        products of halves (``_split26``): the residual of the right-hand side as formed is exact. Its componentwise
        backward error, ω_i = |r_i| / (|D₁aD₂||y| + |D₁R|)_i, is first estimated in floating point, from the plain sums
        of D₁R and from S y (one matrix product): where it is at most 2^-30, no term, entry of y or product S_ij y_j
        lies beyond 2^±1000, and no entry of S underflowed (``lost``), as for most ordinary inputs, X is returned as it
        is (bit for bit). Elsewhere the residual and the denominators of ω are computed exactly (integers,
        ``_exact_rows``).

        **Exact path** (``_exact_affordable``: always up to order 8, and above while the exact elimination is cheap
        enough): each column sent here is replaced by the exact solution a⁻¹ R of the system as formed (R summed
        exactly), a⁻¹ applied in integers (``_lu``: fraction-free LU factorisation of the integer form of S, done once
        per matrix; ``_zsolve`` for each column, or the adjugate built from it, ``_zadj``, when the columns are many),
        rounded once per entry (``_exact_columns``). Each entry is then the floating-point number nearest to it
        (also below 2^-1022: ``_ext.xdiv``; as a pair, beyond the range), an exact zero included (+0): no residual and
        no further check are needed.

        **Floating-point path** (otherwise): the solution of the residual by the factorisation, the rows of r
        grouped by scale (``_solve_by_scales``), is added to X, and so on (the iterative refinement of LAPACK's xGERFS,
        with an exact residual), X kept as pairs (mantissas, exponents). The refinement stops when ω ≤ 2^-50, when the
        correction no longer changes X, or when ω ≤ 2^-30 no longer halves. A column that does not settle (a
        correction that leaves it unchanged while ω > 2^-30, 8 steps without stopping, or a final exact check above
        2^-30) sends every column of this solve that was sent here to the exact path, whatever its cost, up to order 32
        (16 if a column that does not settle has an entry, a term or a product out of range, or if entries of S
        underflowed, ``lost``: ``_RETRY_N``); above, it
        raises :class:`~errorcalculus.NonFiniteError`, unless it was sent here by the floating-point check alone
        (no entry, term or product out of range) and either the result of the factorisation has an exact ω of at most
        2^-30 (that result is then returned as it is, as in earlier versions), or the matrix is of ordinary scale (its
        non-zero entries within a factor 2^100 of each other) and the refined column has an exact normwise backward
        error max_i |r_i| / max_i (|D₁R| + |S||y|)_i of at most 2^-30 (it is then returned: a normwise backward error of
        at most 2^-30 is guaranteed; the correction by the factorisation is rounded to 53 bits, and a component that is
        exactly 0 can come out as a noise far below the others)."""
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
        # the columns sent to the refinement by the floating-point check alone (no term, entry or product out of range)
        soft = (~(farY | np.asarray(st["out"]).reshape(-1) | np.asarray(st["wild"]).reshape(-1) | self.lost)
                ).reshape(X.shape[1:])

        om0: list = []                              # the exact ω of the factorisation's result (first step)

        def give_up(cols, first, bad):
            # columns the refinement cannot settle: refused, unless each was sent here by the floating-point check alone
            # and the factorisation's result is accurate (exact ω ≤ 2^-30), and then returned as the factorisation gave
            # them (a column in range can still be wrong: entries of S that underflowed in their row, or the growth of
            # the factorisation)
            fail = cols & ~(soft & (om0[0] <= _OMEGA))
            if np.any(fail) and self.n <= (_RETRY_N[0] if not np.any(fail & ~soft) else _RETRY_N[1]):
                raise _Retry                        # solved exactly instead (below), whatever the cost
            # above order 32 (no exact correction), a column in range of a matrix of ordinary scale: kept as refined
            # where its normwise backward error is small (an exact 0 computed as 1e-17 keeps ω near 1 in its row)
            nw = np.zeros(fail.shape, dtype=bool)
            if np.any(fail & soft) and self.n > _RETRY_N[0] and self._plain():
                nw = normwise_ok(fail & soft)
            if np.any(fail & ~nw):
                raise NonFiniteError("the solution does not settle to working precision (iterative refinement)")
            keep0 = cols & ~fail                    # returned as the factorisation gave them
            return first & ~keep0, bad & ~cols

        def normwise_ok(cols):
            # max_i |r_i| ≤ 2^-30 max_i (|D₁R| + |S||y|)_i, residual and denominators summed exactly, for the current X
            EMc, EEc = self._exact_rows(list(terms) + sy(XM, XE), cols)
            DMc, DEc = self._exact_rows([rabs, asy(XM, XE)], cols)
            with np.errstate(all="ignore"):
                r = np.abs(np.ldexp(EMc, np.clip(EEc, -4000, 4000).astype(np.int32)))
                d = np.ldexp(DMc, np.clip(DEc, -4000, 4000).astype(np.int32))
            fin = np.all(np.isfinite(r), axis=0) & np.all(np.isfinite(d), axis=0)
            return cols & fin & (np.max(r, axis=0) <= _OMEGA * np.max(d, axis=0))

        allt = list(terms) + sy(XM, XE)
        nt = len(terms)
        # the right-hand side as formed, D₁R, summed exactly (``xr``: the exact sums), once: the denominator of ω,
        # |D₁R| + |D₁aD₂||y| (the absolute values of its terms would overstate it where they cancel: ω ≈ 1 accepted as
        # ω ≈ 2^-400), and the exact path
        xr: dict = {}
        RM, RE = self._exact_rows(list(terms), bad, keep=xr)
        rabs = (1.0, np.abs(RM), RE, ())
        bad0 = bad.copy()
        if self._exact_affordable():
            # the exact path: each column sent here is replaced by the exact solution a⁻¹R of the system as formed,
            # rounded once per entry: the floating-point number nearest to it, an exact zero included (no residual,
            # no further check)
            XMn, XEn = self._exact_columns(RM, xr, bad)
            return np.where(bad[None], XMn.reshape(XM0.shape), XM0), np.where(bad[None], XEn.reshape(XE0.shape), XE0)

        def asy(XM, XE):                            # the terms |D₁aD₂||y| (rounded products: a denominator)
            return (1.0, np.abs(np.einsum("ij,j...->ij...", mS, XM)), eS + (XE - ecs)[None], (1,))

        try:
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
                if not om0:
                    om0.append(np.where(bad, omega, 0.0))
                bad = bad & ~(omega <= _SETTLED)
                if not np.any(bad):
                    break
                parts: list = []
                self._solve_by_scales(EM, EE, parts)
                XMn, XEn = self._add_parts(XM, XE, parts, bad)
                if not np.all(np.isfinite(XMn)):
                    return np.where(first[None], XMn, XM0), XE0   # refused by the caller (not finite)
                stuck = bad & ~np.any((XMn != XM) | (XEn != XE), axis=0) & (omega > _OMEGA)
                if np.any(stuck):
                    # the correction no longer moves a column whose residual is not small: the approximate inverse does
                    # not contract (entries of S underflowed), and the column is not settled
                    first, bad = give_up(stuck, first, bad)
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
                first, bad = give_up(bad, first, bad)
            # the solution returned is checked once more, exactly: a column whose refinement stopped (no longer moving, or
            # moving only beyond the range) with a backward error above 2^-30 is refused, not returned
            allt[nt:] = sy(XM, XE)
            EM, EE = self._exact_rows(allt, first)
            DM, DE = self._exact_rows([rabs, asy(XM, XE)], first)
            with np.errstate(all="ignore"):
                om = np.where(DM != 0.0, np.ldexp(np.abs(EM) / np.where(DM != 0.0, DM, 1.0),
                                                  np.clip(EE - DE, -4000, 4000).astype(np.int32)),
                              np.where(EM != 0.0, np.inf, 0.0))
            first, _ = give_up(first & ~(np.max(om, axis=0) <= _OMEGA), first, first)
            return np.where(first[None], XM, XM0), np.where(first[None], XE, XE0)
        except _Retry:
            # a column that the floating-point refinement does not settle, within ``_RETRY_N``: all the columns sent
            # here are solved exactly, whatever the cost (as the rational retry of earlier versions)
            XMn, XEn = self._exact_columns(RM, xr, bad0)
            return (np.where(bad0[None], XMn.reshape(XM0.shape), XM0),
                    np.where(bad0[None], XEn.reshape(XE0.shape), XE0))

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

    def _plain(self) -> bool:
        """Whether the non-zero entries of a lie within a factor 2^100 of each other (a matrix of ordinary scale)."""
        av = np.abs(self.a[self.a != 0])
        return bool(av.size) and bool(av.max() <= 2.0**100 * av.min())

    def _zform(self) -> tuple:
        """S = D₁aD₂ exactly, as integers: S = diag(2^lo) Z, Z an integer matrix (each entry of a is an integer times a
        power of 2; each row is brought to its lowest power), computed once; with the bit length of the largest entry
        of each row of Z. Exact even where the floats of S underflowed."""
        if not hasattr(self, "_z"):
            n = self.n
            mS, eS = np.frexp(self.a)
            eS = eS.astype(np.int64) + self.er.astype(np.int64)[:, None] + self.ec.astype(np.int64)[None, :]
            Z, lo, w = [], [], []
            for i in range(n):
                ents = []
                for j in np.flatnonzero(mS[i]).tolist():
                    s, t = _ext._int53(float(mS[i, j]), int(eS[i, j]))
                    tz = (s & -s).bit_length() - 1             # trailing zero bits: an integer matrix stays small
                    ents.append((j, s >> tz, t + tz))
                low = min(t for _, _, t in ents)
                row = [0] * n
                for j, s, t in ents:
                    row[j] = s << (t - low)
                Z.append(row)
                lo.append(low)
                w.append(max(abs(v).bit_length() for v in row))
            self._z = (Z, lo, w)
        return self._z

    def _exact_affordable(self) -> bool:
        """Whether the columns sent to the refinement are solved exactly at once (``_exact_columns``): always up to
        order ``_EXACT_N``; above it, while the estimated cost of the exact elimination stays within ``_EXACT_BUDGET``:
        n³ (1 + (L/1000)²), L = Σ_i (bits of row i of Z) + n log₂ n bounding the bits of det Z (Hadamard), the size of
        the integers of the elimination. Otherwise they are refined in floating point first (``_refine``)."""
        n = self.n
        if n <= _EXACT_N:
            return True
        _, _, w = self._zform()
        L = sum(w) + n * n.bit_length()
        return float(n) ** 3 * (1.0 + (L / 1000.0) ** 2) <= _EXACT_BUDGET

    def _certified_affordable(self, cols: int) -> bool:
        """Whether the certified mode computes this matrix exactly: the estimated cost of the exact elimination,
        n³ (1 + (L/1000)²) (``_exact_affordable``), plus that of applying the integer adjugate to ``cols`` columns,
        n² cols (1 + L/1000), within ``_CERT_BUDGET``."""
        n = self.n
        _, _, w = self._zform()
        L = sum(w) + n * n.bit_length()
        cost = float(n) ** 3 * (1.0 + (L / 1000.0) ** 2) + float(n) ** 2 * cols * (1.0 + L / 1000.0)
        return cost <= _CERT_BUDGET

    def _lu(self) -> tuple:
        """(M, perm, d): the fraction-free LU factorisation of Z (Bareiss: each step divides exactly by the previous
        pivot, so that the integers stay of the size of the minors of Z, without any greatest common divisor), computed
        once per matrix. Rows are exchanged to take, in each column, the non-zero pivot of fewest bits; ``perm`` lists
        the rows of Z in their final order. On and above the diagonal, M holds the eliminated rows (row k as it is after
        step k − 1; M[k][k] is the k-th pivot, d = M[n−1][n−1] = ± det Z); below it, the multiplier of each row at each
        step, for the right-hand sides (``_zsolve``). About n³/3 operations on integers of the size of det Z, where the
        Gauss–Jordan elimination of [Z | I] (the adjugate) takes 2n³. :class:`~errorcalculus.DomainError` if Z is
        singular: its floating-point condition number was accepted, but the exact matrix has no inverse."""
        if not hasattr(self, "_lud"):
            Z, _, _ = self._zform()
            n = self.n
            M = [row[:] for row in Z]
            perm = list(range(n))
            prev = 1
            for k in range(n):
                piv, best = -1, 0
                for r in range(k, n):
                    v = M[r][k]
                    if v and (piv < 0 or abs(v).bit_length() < best):
                        piv, best = r, abs(v).bit_length()
                if piv < 0:
                    raise DomainError("the matrix is singular (exactly: its exact elimination finds no pivot)")
                if piv != k:                           # whole rows, multipliers included (as LAPACK's getrf)
                    M[k], M[piv] = M[piv], M[k]
                    perm[k], perm[piv] = perm[piv], perm[k]
                Mk = M[k]
                pk = Mk[k]
                tail = Mk[k + 1:]
                for i in range(k + 1, n):
                    Mi = M[i]
                    f = Mi[k]                          # kept in M[i][k]: the multiplier of row i at step k
                    if f:
                        Mi[k + 1:] = [(pk * u - f * v) // prev for u, v in zip(Mi[k + 1:], tail)]
                    elif pk != prev:
                        Mi[k + 1:] = [(pk * u) // prev for u in Mi[k + 1:]]
                prev = pk
            self._lud = (M, perm, prev)
        return self._lud

    def _zsolve(self, c: list) -> tuple:
        """(t, d) with Z t = d c exactly, for an integer vector c (d = ± det Z, from ``_lu``): t = d Z⁻¹ c is an integer
        vector (Cramer). The steps of the factorisation applied to c (each division exact: every entry is a minor of
        [Z | c]), then the back substitution d y_i = (d c'_i − Σ_{j>i} M_ij d y_j) / M_ii, an exact division, since
        the result is the integer t_i. About n² operations."""
        M, perm, d = self._lu()
        n = self.n
        c = [c[p] for p in perm]
        prev = 1
        for k in range(n - 1):
            pk = M[k][k]
            ck = c[k]
            for i in range(k + 1, n):
                f = M[i][k]
                if f and ck:
                    c[i] = (pk * c[i] - f * ck) // prev
                elif pk != prev:
                    c[i] = (pk * c[i]) // prev
            prev = pk
        t = [0] * n
        for i in range(n - 1, -1, -1):
            Mi = M[i]
            s = d * c[i] - sum(Mi[j] * t[j] for j in range(i + 1, n) if t[j] and Mi[j])
            if s:
                t[i] = s // Mi[i]
        return t, d

    def _adjt(self) -> list:
        """The columns of d Z⁻¹ (± the adjugate of Z, an integer matrix), each the ``_zsolve`` of a unit vector:
        computed once per matrix, for the matrices whose refinement solves many columns exactly (``_exact_columns``).
        About n³/2 exact divisions (measured: the time of 0.7 to 0.9 n solves of dense columns), where the
        Gauss–Jordan elimination of [Z | I] takes 2n³."""
        if not hasattr(self, "_adjd"):
            n = self.n
            self._adjd = [self._zsolve([int(i == j) for i in range(n)])[0] for j in range(n)]
        return self._adjd

    def _zadj(self, c: list) -> tuple:
        """(t, d) as ``_zsolve``, through the adjugate: t = Σ_j c_j (d Z⁻¹ e_j), n·nnz(c) products without division
        (each step of ``_zsolve`` divides integers of the size of det Z, which costs as many products as they have
        digits). The same integers t, since Z t = d c has one solution."""
        T = self._adjt()
        n = self.n
        t = [0] * n
        for j, cj in enumerate(c):
            if cj:
                Tj = T[j]
                for i in range(n):
                    if Tj[i]:
                        t[i] += Tj[i] * cj
        return t, self._lu()[2]

    def _exact_columns(self, RM, xr, cols) -> tuple:
        """For the columns ``cols``: the exact solution a⁻¹R as pairs, rounded once per entry, from the right-hand side
        as formed D₁R (``xr`` maps (row, column) to its exact sum, an integer times a power of 2; ``RM``, its rounding,
        flags a sum that is not finite). a⁻¹R = D₂ S⁻¹ (D₁R), S⁻¹ = Z⁻¹ diag(2^-lo): with c the integer vector of
        diag(2^-lo) D₁R (times 2^-F), Z⁻¹c = t / d, on the factorisation (``_zsolve``) or through the adjugate
        (``_zadj``), the same pair (t, d) either way. The refinement of a quantity with many sources can solve
        thousands of columns of one matrix, and each ``_zsolve`` makes about n²/2 divisions of integers of the size of
        det Z, where a ``_zadj`` column makes n·nnz(c) products; the adjugate costs about 0.8 n solves to build. It is
        built (once) when the columns solved directly for this matrix, over all calls, reach max(2, 4n/5), or when this
        call has that many columns left to solve (zero and non-finite right-hand sides are not solved, and do not
        count). On a sparse factorisation with a small determinant, a dense column can be up to about 2 times slower
        through the adjugate than on the factorisation (measured on Laplacians and tridiagonal matrices). A column
        whose right-hand side is not finite comes out not finite (refused by the caller); a zero entry is +0."""
        _, lo, _ = self._zform()
        n = self.n
        RMf = RM.reshape(n, -1)
        XM = np.zeros(RMf.shape)
        XE = np.zeros(RMf.shape, dtype=np.int64)
        ec = [int(v) for v in self.ec]
        live = []
        for c in np.flatnonzero(cols.ravel()).tolist():
            if not np.all(np.isfinite(RMf[:, c])):
                XM[:, c] = np.nan
                continue
            rs = [(j, xr[(j, c)][0], int(xr[(j, c)][1]) - lo[j]) for j in range(n) if (j, c) in xr]
            if not rs:
                continue                                   # a zero right-hand side: x = 0
            F = min(e for _, _, e in rs)
            cv = [0] * n
            for j, s, e in rs:
                cv[j] = s << (e - F)
            live.append((c, F, cv))
        T = max(2, 4 * n // 5)
        for k, (c, F, cv) in enumerate(live):
            if not hasattr(self, "_adjd") and (getattr(self, "_ndirect", 0) >= T or len(live) - k >= T):
                self._adjt()
            if hasattr(self, "_adjd"):
                t, d = self._zadj(cv)
            else:
                t, d = self._zsolve(cv)
                self._ndirect = getattr(self, "_ndirect", 0) + 1
            for i in range(n):
                if t[i]:
                    XM[i, c], XE[i, c] = _ext.xdiv(t[i], d, F + ec[i])   # its float rounded once, even below 2^-1022
        return XM, XE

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

    def _exact_rows(self, terms, out, keep=None) -> tuple:
        """(mantissas, exponents) of Σ_terms ± Σ_axes mantissa·2^exponent, row by row, for the columns of ``out``:
        summed exactly (integers) and rounded once (0 elsewhere). A term of ``product`` enters as its exact products.
        With a dict ``keep``, the exact sums themselves are also left there, (row, column) → (integer, exponent), for
        the finite non-zero ones."""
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
            if keep is not None:
                nz = [(v, e) for v, e in lst if v]
                if nz:
                    lo = min(e for _, e in nz)
                    s = sum(v << (e - lo) for v, e in nz)
                    if s:
                        keep[(i, r)] = (s, lo)
        for (i, r), f in nonfinite.items():
            EM[i, r], EE[i, r] = f, 0
            if keep is not None:
                keep.pop((i, r), None)
        return EM.reshape((n,) + out.shape), EE.reshape((n,) + out.shape)

    def scaled(self, M: np.ndarray) -> np.ndarray:
        """D₁ M D₂ on the first two axes of M (n, n, ...)."""
        tail = (1,) * (M.ndim - 2)
        return np.ldexp(M, (self.er[:, None] + self.ec[None, :]).reshape((self.n, self.n) + tail))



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
    if m._cert:
        return _solve_certified(m, eq, A_, B_)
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


def _certify_cost(eq, cols: int) -> None:
    if not eq._certified_affordable(cols):
        raise UncertifiedError(f"certified mode: the exact computation for this matrix of order {eq.n} exceeds the "
                               "budget of the certified mode (its integer form has too many bits); not certified")


def _solve_certified(m, eq, A_, B_):
    """``solve`` in the certified mode: every output is the exact solution of its system (x, x♯, A[x], B, K: the
    rules of the module documentation, with x exact in the later right-hand sides), rounded once."""
    vec = B_.ndim == 1
    sup = _union(A_._sup, B_._sup)
    p = 1 if vec else B_.shape[1]
    G = len(_union(A_._bg, B_._bg)) if m._bb else 0
    _certify_cost(eq, p * (1 + len(sup) + (0 if m._order == 1 else 1 + G + len(sup) * (2 if m._bb else 0))))
    Sa = _expand(A_._S, A_._sup, sup)
    Sb = _expand(B_._S, B_._sup, sup)

    def col(X):                                  # a vector right-hand side as one column
        return None if X is None else (X[:, None] if vec else X)

    order2 = m._order == 2
    Aa = Ab = Ba = Bb = Ka = Kb = None
    bg = _EMPTY_IDX
    if order2:
        Aa, Ab = A_._A, col(B_._A)
        if m._bb:
            bg = _union(A_._bg, B_._bg)
            Ba, Bb = _expand(A_._B, A_._bg, bg), col(_expand(B_._B, B_._bg, bg))
            Ka, Kb = _expand(A_._K, A_._sup, sup), col(_expand(B_._K, B_._sup, sup))
    x, Xs, Ax, B, K = _certified.solve(eq, m, A_._v, Sa, col(B_._v), col(Sb), Aa, Ab, Ba, Bb, Ka, Kb, sup)
    if vec:
        x, Xs = x[:, 0], Xs[:, 0]
        Ax = None if Ax is None else Ax[:, 0]
        B = None if B is None else B[:, 0]
        K = None if K is None else K[:, 0]
    if not np.all(np.isfinite(x)):
        raise NonFiniteError("the solution is not finite (overflow)")
    zg = _EMPTY_IDX
    if m._order == 1:
        Z = np.zeros(x.shape + (0,), dtype=bool)
        return QuantityArray._make(m, x, Xs, sup, None, Z, zg, None, bg, None, exact=True)
    zg = _union(A_._zg, B_._zg)
    dep = (_expand(A_._Z, A_._zg, zg, bool).reshape(A_.size, len(zg)).any(axis=0)
           | _expand(B_._Z, B_._zg, zg, bool).reshape(B_.size, len(zg)).any(axis=0))
    Z = np.broadcast_to(dep, x.shape + (len(zg),)).copy()
    return QuantityArray._make(m, x, Xs, sup, Ax, Z, zg, B, bg, K, exact=True)


def inv(a):
    """Inverse of a square matrix: ``solve(a, I)``."""
    a = _lift(a)
    m = _model_of((a,))
    if m is None:
        return np.linalg.inv(a)
    n = _square(_as_qa(a, m))
    return solve(a, np.eye(n))


def _nonnormal(x) -> np.ndarray:
    """Non-zero and not a normal number (subnormal, inf or nan), element by element."""
    x = np.asarray(x, dtype=float)
    with np.errstate(all="ignore"):
        return (x != 0.0) & ~((np.abs(x) >= _TINY) & np.isfinite(x))


def _exponents(X: np.ndarray, axes) -> tuple:
    """(min, max) of the binary exponents (``frexp``) of the non-zero finite entries of X over ``axes`` (an empty set
    gives (+big, −big), which no check below flags)."""
    X = np.asarray(X, dtype=float)
    e = np.frexp(X)[1].astype(np.int64)
    nz = (X != 0.0) & np.isfinite(X)
    big = np.iinfo(np.int64).max // 4
    return np.min(e, axis=axes, where=nz, initial=big), np.max(e, axis=axes, where=nz, initial=-big)


def _products_leave(lo1, hi1, lo2, hi2):
    """Whether a product of two non-zero floats of exponents in [lo1, hi1] and [lo2, hi2] can be other than a normal
    number (|x y| ∈ [2^(e1 + e2 − 2), 2^(e1 + e2)))."""
    return (lo1 + lo2 < -1020) | (hi1 + hi2 > 1024)


def _hidden_zeros(eq, M: np.ndarray, elog: int):
    """The exact zeros of S⁻¹ (computed) that may hide a non-zero entry below 2^-1022, as a 0/1 float matrix (None if
    there are none). A cofactor of S = diag(2^lo) Z without row i is an integer times 2^(Σ lo − lo_i): a non-zero entry
    of column i of S⁻¹ is at least 2^(Σ lo − lo_i − elog), with |det S| < 2^elog."""
    if eq.n == 1 or not np.any(M == 0.0):
        return None
    _, lo, _ = eq._zform()
    lo = np.asarray(lo, dtype=np.int64)
    cols = (int(lo.sum()) - lo - elog) < -1021
    if not np.any(cols):
        return None
    hz = ((M == 0.0) & cols[None, :]).astype(float)
    return hz if np.any(hz) else None


def _loss_matters(L: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Whether a loss of at most 2^-1022 L can exceed 2^-60 |value| (L > 2^962 |value|, without underflow)."""
    with np.errstate(all="ignore"):
        return np.asarray(L, dtype=float) > np.ldexp(np.abs(np.asarray(value, dtype=float)), 962)


def _scaled_lost(raw: np.ndarray, scaled: np.ndarray) -> np.ndarray:
    """Entries of D₁ X D₂ that are not normal numbers although the entry of X is not zero."""
    with np.errstate(all="ignore"):
        return (raw != 0.0) & ((scaled == 0.0) | _nonnormal(scaled))


def det(a):
    """Determinant of a square matrix (a :class:`~errorcalculus.Quantity`), with the rules of the module documentation.

    The formulas of the module documentation are computed in floating point on the equilibrated matrix (the results of
    earlier versions, bit for bit), unless one of their intermediate results that an output uses is not a normal
    number: an entry of S⁻¹, an entry of the scaled sharp, bias or breakdown, a product of the traces (checked by the
    exponents of their factors), a trace, the curvature, a product by d. The outputs concerned (the sharp source by
    source; the bias and its breakdown together) are then computed exactly, from the integer adjugate of the matrix
    (a polynomial in its entries: no inverse), and rounded once: each is the floating-point number nearest to the
    exact value of its rule. In the certified mode (``Model(certified=True)``) every output is computed so."""
    a = _lift(a)
    m = _model_of((a,))
    if m is None:
        return np.linalg.det(a)
    A_ = _as_qa(a, m)
    _square(A_)
    eq = _Equilibrated(A_._v)
    sup = A_._sup
    order2 = m._order == 2
    bb = m._bb
    if m._cert:
        _certify_cost(eq, len(sup) * (1 if not order2 else (3 if bb else 2)) + (len(A_._bg) if bb else 0))
        ex = _certified.det(eq, m, A_._S, A_._A if order2 else None, A_._B if bb else None, A_._K if bb else None, sup)
        d = float(ex[0])
        if not np.isfinite(d) or abs(d) < _TINY:
            raise NonFiniteError(f"the determinant overflows or is subnormal (|det| ≈ 2^{ex[5]}): a subnormal "
                                 "determinant would lose its digits silently; rescale the matrix")
        s = {int(sup[j]): float(ex[1][j]) for j in np.flatnonzero(ex[1])}
        if not order2:
            return _new(m, d, s, None, frozenset(), None, None, exact=True)
        z = frozenset(int(g) for g in A_._zg[A_._Z.reshape(A_.size, len(A_._zg)).any(axis=0)])
        beta = kappa = None
        if bb:
            beta = {int(A_._bg[j]): float(ex[3][j]) for j in np.flatnonzero(ex[3])}
            kappa = {int(sup[j]): float(ex[4][j]) for j in np.flatnonzero(ex[4])}
        return _new(m, d, s, float(ex[2]), z, beta, kappa, exact=True)
    # det a = det S · 2^-(Σ er + Σ ec); tr(a⁻¹ X) = tr(S⁻¹ D₁ X D₂): everything on the scaled matrix
    shift = -int(eq.er.sum() + eq.ec.sum())
    pr = 0
    try:
        with np.errstate(all="ignore"):
            dS = float(np.linalg.det(eq.S))
            if not np.finfo(float).tiny <= abs(dS) < np.inf:
                dS, pr = _det_rescaled(eq.S)
                shift += pr
    except np.linalg.LinAlgError as exc:  # pragma: no cover - S was inverted above
        raise DomainError("the matrix is singular") from exc
    with np.errstate(all="ignore"):
        d = float(np.ldexp(dS, shift))
    if not np.isfinite(d) or abs(d) < np.finfo(float).tiny:
        e2 = int(np.frexp(dS)[1]) + shift
        raise NonFiniteError(f"the determinant overflows or is subnormal (|det| ≈ 2^{e2}): a subnormal determinant "
                             "would lose its digits silently; rescale the matrix")
    M = eq.Si
    Sa = eq.scaled(A_._S)                                 # D₁ a♯_s D₂, (n, n, k)
    with np.errstate(all="ignore"):
        tr = np.einsum("ij,jik->k", M, Sa)                # tr(a⁻¹ a♯_s)
        ds = d * tr
    # the strict trigger. Everywhere: an entry of S lost to underflow (``lost``), an entry of S⁻¹ that is subnormal.
    # Source by source: a product of the trace, an entry of the scaled sharp, the trace or d·trace not normal; or the
    # terms that an exact 0 of S⁻¹ may hide, if it hides an entry below 2^-1022, more than 2^-60 times the trace.
    glob = eq.lost or bool(np.any(_nonnormal(M)))
    hz = None if glob else _hidden_zeros(eq, M, int(np.frexp(dS)[1]) + pr)
    eMl, eMh = _exponents(M, None)
    eSl, eSh = _exponents(Sa, (0, 1))
    fs = (_products_leave(eMl, eMh, eSl, eSh) | np.any(_scaled_lost(A_._S, Sa), axis=(0, 1)) | _nonnormal(tr)
          | _nonnormal(ds) | glob)
    if hz is not None:
        aSa = np.abs(Sa)
        with np.errstate(all="ignore"):
            Ls = np.einsum("ji,ijk->k", hz, aSa)          # the terms of tr_s a hidden zero may carry, in units of 2^-1022
        fs = fs | _loss_matters(Ls, tr)
    if not order2:
        if np.any(fs):
            ex = _det_exact(eq, m, A_, sup)
            ds = np.where(fs, ex[1], ds)
        s = {int(sup[j]): float(ds[j]) for j in np.flatnonzero(ds)}
        return _new(m, d, s, None, frozenset(), None, None)
    with np.errstate(all="ignore"):
        P = np.einsum("ij,jlk->ilk", M, Sa)               # a⁻¹ a♯_s (similar, same traces)
        trPP = np.einsum("ilk,lik->k", P, P)              # tr(a⁻¹ a♯_s a⁻¹ a♯_s)
        curv = 0.5 * (tr * tr - trPP)                     # per source
        if m._pair is not None:                           # paired form: ½ Σ_s (tr_s tr_s' − tr(P_s P_s'))
            Pp = _partner(m, P, sup)
            trp = _partner(m, tr, sup)
            curv_a = 0.5 * (tr * trp - np.einsum("ilk,lik->k", P, Pp))
        else:
            trp = tr
            curv_a = curv
        sA = eq.scaled(A_._A)
        tA = float(np.einsum("ij,ji->", M, sA))
        cs = float(np.sum(curv_a))
        Ad = d * (tA + cs)
    # the bias (and its breakdown) uses every source: any flag above, or a non-normal intermediate of its own
    dcurv = dcurv_a = None
    if hz is not None:                                    # the bounds of what hidden zeros may carry (units of 2^-1022)
        with np.errstate(all="ignore"):
            HP = np.einsum("ij,jlk->ilk", hz, aSa)       # |ΔP_s| ≤ 2^-1022 HP_s

            def dcv(Lp, HPp, trq, Pq):
                return 0.5 * (np.abs(trq) * Ls + np.abs(tr) * Lp + np.ldexp(Ls * Lp, -1022)
                              + np.einsum("ilk,lik->k", HP, np.abs(Pq)) + np.einsum("ilk,lik->k", np.abs(P), HPp)
                              + np.ldexp(np.einsum("ilk,lik->k", HP, HPp), -1022))

            dcurv = dcv(Ls, HP, tr, P)
            dcurv_a = dcurv if m._pair is None else dcv(_partner(m, Ls, sup), _partner(m, HP, sup), trp, Pp)
            LA = float(np.einsum("ji,ij->", hz, np.abs(sA)))
    ePl, ePh = _exponents(P, None)
    eAl, eAh = _exponents(sA, None)
    with np.errstate(all="ignore"):
        f2 = bool(np.any(fs) or np.any(_nonnormal(P)) or _products_leave(ePl, ePh, ePl, ePh)
                  or np.any(_nonnormal(trPP)) or np.any(_nonnormal(tr * trp)) or np.any(_nonnormal(curv))
                  or np.any(_nonnormal(curv_a)) or np.any(_scaled_lost(A_._A, sA)) or _products_leave(eMl, eMh, eAl, eAh)
                  or np.any(_nonnormal([tA, cs, tA + cs, Ad])))
        if hz is not None and not f2:
            f2 = bool(_loss_matters(np.array([LA + float(np.sum(dcurv_a))]), np.array([tA + cs]))[0])
    z = frozenset(int(g) for g in A_._zg[A_._Z.reshape(A_.size, len(A_._zg)).any(axis=0)])
    beta = kappa = None
    if bb:
        sB = eq.scaled(A_._B)
        sK = eq.scaled(A_._K)
        with np.errstate(all="ignore"):
            tB = np.einsum("ij,jig->g", M, sB)
            tK = np.einsum("ij,jik->k", M, sK)
            bterm = d * tB
            kterm = d * (tK + curv)
        if not f2:
            eBl, eBh = _exponents(sB, None)
            eKl, eKh = _exponents(sK, None)
            with np.errstate(all="ignore"):
                tKc = tK + curv
            f2 = bool(np.any(_scaled_lost(A_._B, sB)) or np.any(_scaled_lost(A_._K, sK))
                      or _products_leave(eMl, eMh, eBl, eBh) or _products_leave(eMl, eMh, eKl, eKh)
                      or np.any(_nonnormal(tB)) or np.any(_nonnormal(tK)) or np.any(_nonnormal(tKc))
                      or np.any(_nonnormal(bterm)) or np.any(_nonnormal(kterm)))
        if hz is not None and not f2:
            with np.errstate(all="ignore"):
                LB = np.einsum("ji,ijg->g", hz, np.abs(sB))
                LK = np.einsum("ji,ijk->k", hz, np.abs(sK)) + dcurv
            f2 = bool(np.any(_loss_matters(LB, tB)) or np.any(_loss_matters(LK, tK + curv)))
    if np.any(fs) or f2:
        ex = _det_exact(eq, m, A_, sup)
        ds = np.where(fs, ex[1], ds)
        if f2:
            Ad = float(ex[2])
            if bb:
                bterm, kterm = ex[3], ex[4]
    s = {int(sup[j]): float(ds[j]) for j in np.flatnonzero(ds)}
    if bb:
        beta = {int(A_._bg[j]): float(bterm[j]) for j in np.flatnonzero(bterm)}
        kappa = {int(sup[j]): float(kterm[j]) for j in np.flatnonzero(kterm)}
    return _new(m, d, s, Ad, z, beta, kappa)


def _det_exact(eq, m, A_, sup) -> list:
    """The exact outputs of ``det`` (``_certified.det``) for the strict trigger, up to order 32 whatever the cost, and
    above while the exact elimination stays cheap; otherwise :class:`~errorcalculus.NonFiniteError` (an intermediate
    out of range, which the floating-point formulas would turn into a result without its digits)."""
    if eq.n > _RETRY_N[0] and not eq._exact_affordable():
        raise NonFiniteError("det: an intermediate result of the derivatives leaves the floating-point range, and the "
                             f"exact computation is beyond its budget at order {eq.n}")
    o2 = m._order == 2
    return _certified.det(eq, m, A_._S, A_._A if o2 else None, A_._B if m._bb else None,
                          A_._K if m._bb else None, sup)
