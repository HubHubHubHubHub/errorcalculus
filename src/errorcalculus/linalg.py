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
a component of the size of the others, and more for a much smaller component (the componentwise bound of an LU
factorisation with partial pivoting holds with ``|L| |U|`` in place of ``|a|``, which can be larger). Near the
threshold the decision can depend on the BLAS library (κ_s is computed in floating point). Every computation
(value, sharp, bias) is done on S and scaled back
(a⁻¹R = D₂ S⁻¹ D₁ R; det through the exponents): without that, a = [[1, 1e20], [1, 1]] (κ_s = 1) would be solved
wrongly by a direct elimination. A non-finite result raises :class:`~errorcalculus.NonFiniteError`.

For ``det``, refusing a singular matrix is a limitation of version 0.1 (det is C² everywhere; a cofactor version
valid at d = 0 will come later).
"""

from __future__ import annotations

import functools

import numpy as np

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
        self.S = S
        self.Si = Si
        self.n = av.shape[0]

    def row(self, R: np.ndarray) -> np.ndarray:
        """D₁ R (R of shape (n, ...))."""
        return np.ldexp(R, self.er.reshape((-1,) + (1,) * (R.ndim - 1)))

    def lsolve(self, R: np.ndarray) -> np.ndarray:
        """a⁻¹ R = D₂ S⁻¹ D₁ R, R of shape (n, ...), solved on S."""
        return self.lsolve_rows(self.row(R))

    def lsolve_rows(self, R1: np.ndarray) -> np.ndarray:
        """a⁻¹ R from R1 = D₁ R already scaled by rows: D₂ S⁻¹ R1. A right-hand side built from products (a♯x,
        A[a]x, …) is formed from the row-scaled factors, so that a row of a in subnormal units does not make the
        products lose bits before the scaling."""
        if R1.size == 0:
            return np.zeros(R1.shape)
        Y = np.linalg.solve(self.S, R1.reshape(self.n, -1)).reshape(R1.shape)
        return np.ldexp(Y, self.ec.reshape((-1,) + (1,) * (R1.ndim - 1)))

    def scaled(self, M: np.ndarray) -> np.ndarray:
        """D₁ M D₂ on the first two axes of M (n, n, ...)."""
        tail = (1,) * (M.ndim - 2)
        return np.ldexp(M, (self.er[:, None] + self.ec[None, :]).reshape((self.n, self.n) + tail))


def _row_scaled_products(er: np.ndarray, M: np.ndarray, V: np.ndarray, spec: str, axes: tuple) -> np.ndarray:
    """D₁ (Σ M ⋆ V): the products M_i… V_… of ``spec`` (an einsum that keeps every index, i first), each formed with a
    single scaling by 2^(e_M + e_V + er_i) of the product of the mantissas, then summed over ``axes``. The product of
    the mantissas lies in [1/4, 1), so a product is lost only if the row-scaled product itself is not representable."""
    mM, eM = np.frexp(M)
    mV, eV = np.frexp(V)
    mant = np.einsum(spec, mM, mV)
    expo = np.einsum(spec, eM, np.ones_like(eV)) + np.einsum(spec, np.ones_like(eM), eV)
    expo += er.reshape((-1,) + (1,) * (expo.ndim - 1)).astype(expo.dtype)
    return np.ldexp(mant, expo).sum(axis=axes)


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
    lsolve = eq.lsolve
    with np.errstate(all="ignore"):
        x = lsolve(bv)
    if not np.all(np.isfinite(x)):
        raise NonFiniteError("the solution is not finite (overflow)")
    vec = B_.ndim == 1
    sup = _union(A_._sup, B_._sup)
    k = len(sup)
    # Every right-hand side is D₁ R, with D₁ R = D₁ (r − Σ_j M_ij v_j): the terms of b are scaled by their row, and each
    # product M_ij v_j is formed with ONE scaling (mantissas multiplied, exponents of both factors and of the row
    # added), so that it cannot underflow or overflow before its row scaling, whether the row is in tiny units (the
    # product of two small factors) or in huge units (a small factor times a large one).
    row, lsolve1 = eq.row, eq.lsolve_rows
    prod = functools.partial(_row_scaled_products, eq.er)
    Sa = _expand(A_._S, A_._sup, sup)                     # a♯ (n, n, k)
    Sb = row(_expand(B_._S, B_._sup, sup))                # D₁ b♯ (n, [p,] k)

    if vec:
        Xs = lsolve1(Sb - prod(Sa, x, "ijk,j->ijk", (1,)))
    else:
        Xs = lsolve1(Sb - prod(Sa, x, "ijk,jp->ijpk", (1,)))
    A = Z = B = K = None
    zg = bg = _EMPTY_IDX
    if m._order == 1:
        Z = np.zeros(x.shape + (0,), dtype=bool)
        return QuantityArray._make(m, x, Xs, sup, None, Z, zg, None, bg, None)
    Px = _partner(m, Xs, sup)                              # Γ[a_ij, x_j] (or the paired form)
    Ab = row(B_._A)                                        # D₁ A[b]
    if vec:
        Ax = lsolve1(Ab - prod(A_._A, x, "ij,j->ij", (1,)) - prod(Sa, Px, "ijk,jk->ijk", (1, 2)))
    else:
        Ax = lsolve1(Ab - prod(A_._A, x, "ij,jp->ijp", (1,)) - prod(Sa, Px, "ijk,jpk->ijpk", (1, 3)))
    zg = _union(A_._zg, B_._zg)
    dep = (_expand(A_._Z, A_._zg, zg, bool).reshape(A_.size, len(zg)).any(axis=0)
           | _expand(B_._Z, B_._zg, zg, bool).reshape(B_.size, len(zg)).any(axis=0))
    Z = np.broadcast_to(dep, x.shape + (len(zg),)).copy()
    if m._bb:
        bg = _union(A_._bg, B_._bg)
        Ba = _expand(A_._B, A_._bg, bg)
        Bb = row(_expand(B_._B, B_._bg, bg))
        Ka = _expand(A_._K, A_._sup, sup)
        Kb = row(_expand(B_._K, B_._sup, sup))
        if vec:
            B = lsolve1(Bb - prod(Ba, x, "ijg,j->ijg", (1,)))
            K = lsolve1(Kb - prod(Ka, x, "ijk,j->ijk", (1,)) - prod(Sa, Xs, "ijk,jk->ijk", (1,)))
        else:
            B = lsolve1(Bb - prod(Ba, x, "ijg,jp->ijpg", (1,)))
            K = lsolve1(Kb - prod(Ka, x, "ijk,jp->ijpk", (1,)) - prod(Sa, Xs, "ijk,jpk->ijpk", (1,)))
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
    Sa = eq.scaled(A_._S)                                 # D₁ a♯_s D₂, (n, n, k)
    tr = np.einsum("ij,jik->k", M, Sa)                    # tr(a⁻¹ a♯_s)
    ds = d * tr
    s = {int(sup[j]): float(ds[j]) for j in np.flatnonzero(ds)}
    if m._order == 1:
        return _new(m, d, s, None, frozenset(), None, None)
    P = np.einsum("ij,jlk->ilk", M, Sa)                   # a⁻¹ a♯_s (similar, same traces)
    trPP = np.einsum("ilk,lik->k", P, P)                  # tr(a⁻¹ a♯_s a⁻¹ a♯_s)
    curv = 0.5 * (tr * tr - trPP)                         # per source
    if m._pair is not None:                               # paired form: ½ Σ_s (tr_s tr_s' − tr(P_s P_s'))
        Pp = _partner(m, P, sup)
        curv_a = 0.5 * (tr * _partner(m, tr, sup) - np.einsum("ilk,lik->k", P, Pp))
    else:
        curv_a = curv
    Ad = d * (float(np.einsum("ij,ji->", M, eq.scaled(A_._A))) + float(np.sum(curv_a)))
    z = frozenset(int(g) for g in A_._zg[A_._Z.reshape(A_.size, len(A_._zg)).any(axis=0)])
    beta = kappa = None
    if m._bb:
        bterm = d * np.einsum("ij,jig->g", M, eq.scaled(A_._B))
        kterm = d * (np.einsum("ij,jik->k", M, eq.scaled(A_._K)) + curv)
        beta = {int(A_._bg[j]): float(bterm[j]) for j in np.flatnonzero(bterm)}
        kappa = {int(sup[j]): float(kterm[j]) for j in np.flatnonzero(kterm)}
    return _new(m, d, s, Ad, z, beta, kappa)
