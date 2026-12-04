"""Models, scalar quantities and the sparse propagation engine (private; the public names live in ``calculus``).

A quantity carries its nominal value, its *sharp* (a sparse vector: source -> coefficient) and, in a second-order
model, its bias A. With Γ[x, y] = <x♯, y♯>, the rule for a C² function f of two arguments, at the nominal values, is

    (f(x, y))♯ = f_x x♯ + f_y y♯
    A[f(x, y)] = f_x A[x] + f_y A[y] + ½ (f_xx Γ[x] + 2 f_xy Γ[x, y] + f_yy Γ[y]),

and functions of one argument are the case f_y = 0 (Bouleau 2003, *Error Calculus for Finance and Physics*, chap. I
for the second-order rule; chap. V § 2, p. 78-80, for the gradient and the sharp). The recursion is the one of the
Forward Laplacian (Li et al. 2023): it is cited here, not claimed.

The sharp of a quantity is the finite-dimensional realisation of Bouleau's sharp (2003, V.2.2, p. 80): each source s
is an element ĝ_s of L²(P̂) and these elements are orthonormal, so that q♯ = Σ_s q.sharp[s] ĝ_s and
Γ[q] = Σ_s q.sharp[s]². It is a gradient with values in H = R^k (V.2.1), isometrically embedded in L²(P̂).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

import numpy as np

from . import _ext, _rules
from .errors import (
    CovarianceError,
    DomainError,
    DuplicateNameError,
    FirstOrderError,
    InputError,
    MissingBiasError,
    ModelError,
    ModelMismatchError,
    NonDifferentiableError,
    NonFiniteError,
    NotTrackedError,
    UnsupportedOperationError,
)

_EMPTY = frozenset()
_isfinite = math.isfinite


# ======================================================================================================================
# Sparse helpers
# ======================================================================================================================
def _scale(c: float, d: dict) -> dict:
    """c·d, with exact zeros pruned. The dict is shared when c == 1 (quantities are immutable)."""
    if c == 1.0:
        return d
    if not c or not d:
        return {}
    out = {}
    for k, v in d.items():
        w = c * v
        if w:
            out[k] = w
    return out


def _comb(a: float, da: dict, b: float, db: dict) -> dict:
    """a·da + b·db, with exact zeros pruned."""
    if not b or not db:
        return _scale(a, da)
    if not a or not da:
        return _scale(b, db)
    out = {}
    for k, v in da.items():
        w = a * v
        if w:
            out[k] = w
    for k, v in db.items():
        w = out.get(k, 0.0) + b * v
        if w:
            out[k] = w
        else:
            out.pop(k, None)
    return out


def _dot(da: dict, db: dict) -> float:
    """<da, db>, exactly rounded (math.fsum over the intersection of the supports): exactly symmetric."""
    if len(da) > len(db):
        da, db = db, da
    pairs = [(v, db[k]) for k, v in da.items() if k in db]
    try:
        r = math.fsum([a * b for a, b in pairs])
    except (OverflowError, ValueError) as exc:
        raise NonFiniteError("Γ is not finite (overflow)") from exc
    if not _isfinite(r):
        raise NonFiniteError("Γ is not finite (overflow)")
    if _lost_products(r, pairs):
        r = _ext.xval(_ext.xdot(da, db))
    return r


def _lost_products(r: float, pairs: list) -> bool:
    """A sum r of products a·b that may have lost digits: one product of non-zero factors underflowed, and r is small
    enough (below n·2^-1000 for n products) for the rounding of the underflowed products to show in it."""
    if not abs(r) < len(pairs) * _SMALL_SUM:
        return False
    for a, b in pairs:
        if a and b and abs(a * b) < _ext.TINY:
            return True
    return False


def _lost_squares(r: float, values) -> bool:
    """_lost_products for a sum of squares."""
    if not r < len(values) * _SMALL_SUM:
        return False
    for v in values:
        if v and abs(v) < _HALF_TINY:
            return True
    return False


_SMALL_SUM = 2.0**-1000
_HALF_TINY = 2.0**-511       # |v| below it: v² is subnormal or 0


def _sq(d: dict) -> float:
    """<d, d>, exactly rounded: exactly non-negative."""
    values = list(d.values())
    try:
        r = math.fsum([v * v for v in values])
    except (OverflowError, ValueError) as exc:
        raise NonFiniteError("Γ is not finite (overflow)") from exc
    if not _isfinite(r):
        raise NonFiniteError("Γ is not finite (overflow)")
    if _lost_squares(r, values):
        r = _ext.xval(_ext.xsq(values))
    return r


def _form_sq(m: Model, d: dict) -> float:
    """The form that feeds A, on a sharp with itself: Γ = <d, d>, or 2 d_u d_v in the paired mode (see _pdot)."""
    if m._pair is None:
        return _sq(d)
    u, v = m._pair
    return 2.0 * d.get(u, 0.0) * d.get(v, 0.0)


def _form_dot(m: Model, da: dict, db: dict) -> float:
    """The form that feeds A: Γ[x, y] = <x♯, y♯>, or, in the private paired mode of a model with two sources u, v,
    the indefinite form <s, t>_P = s_u t_v + s_v t_u (used by ``sensitivities`` and ``compare``: with inputs of
    sharps (u_i, v_i) and zero biases, A[F] = uᵀ ∇²F v, without subtraction between diagonal terms). Every contraction of sharps that feeds A goes through this function (sparse engine)
    or through ``_array._partner`` (dense engine, linalg)."""
    if m._pair is None:
        return _dot(da, db)
    u, v = m._pair
    return da.get(u, 0.0) * db.get(v, 0.0) + da.get(v, 0.0) * db.get(u, 0.0)


def _add_curvature(kappa: dict, sx: dict, sy: dict | None, hxx: float, hxy: float, hyy: float) -> dict:
    """κ + ½(f_xx (x♯_s)² + 2 f_xy x♯_s y♯_s + f_yy (y♯_s)²) source by source; hxx = ½ f_xx, ...

    The coefficients are 0 or normal (callers check it), so that h·v·v cannot lose digits before its last factor
    (an intermediate h·v below the normal range would need |h| below it, or a last factor |v| < 1, which only makes the
    term smaller). The cross term 2 h u w has two different factors: if 2 h u leaves the range, the term is formed
    with an extended exponent (also when it underflows to 0)."""
    out = dict(kappa)
    if sy is None:
        if hxx:
            for k, v in sx.items():
                out[k] = out.get(k, 0.0) + hxx * v * v
    else:
        for k in sx.keys() | sy.keys():
            u = sx.get(k, 0.0)
            w = sy.get(k, 0.0)
            p = 2.0 * hxy * u
            if hxy and u and w and not _ext.normal(p):
                cross = _ext.xval(_ext.xmul(_ext.xf(2.0 * hxy), _ext.xf(u), _ext.xf(w)))
            else:
                cross = p * w
            out[k] = out.get(k, 0.0) + (hxx * u * u + cross + hyy * w * w)
    return {k: v for k, v in out.items() if v}


# ======================================================================================================================
# Extreme scales: forms checked, and the slow path with extended exponents (module _ext)
# ======================================================================================================================
def _sq_raw(d: dict) -> float:
    """<d, d> as _sq, but inf instead of an exception on overflow."""
    values = list(d.values())
    try:
        r = math.fsum([v * v for v in values])
    except (OverflowError, ValueError):
        return math.inf
    if math.isfinite(r) and _lost_squares(r, values):
        r = _ext.xval(_ext.xsq(values))
    return r


def _form_sq_checked(m: Model, d: dict) -> tuple[float, bool]:
    """(form of d with itself, trusted). Not trusted when it left the normal range although d is not empty (a sum of
    squares below the smallest normal number has lost its digits; the paired form 2 d_u d_v is 0 legitimately only
    when d_u or d_v is)."""
    if m._pair is None:
        g = _sq_raw(d)
        return g, _ext.normal(g)
    u, v = m._pair
    du, dv = d.get(u, 0.0), d.get(v, 0.0)
    g = 2.0 * du * dv
    return g, (not du or not dv or _ext.normal(g))


def _dot_checked(pairs: list) -> tuple[float, bool]:
    """(Σ a·b over the pairs, trusted): not trusted if it overflows, or if it is below the normal range while one of its
    products underflowed (a sum of normal products that cancels to a subnormal number is exact)."""
    prods = [a * b for a, b in pairs]
    try:
        r = math.fsum(prods)
    except (OverflowError, ValueError):
        return math.inf, False
    if not math.isfinite(r):
        return r, False
    if _lost_products(r, pairs):
        return r, False
    return r, True


def _form_dot_checked(m: Model, da: dict, db: dict) -> tuple[float, bool]:
    if m._pair is None:
        if len(da) > len(db):
            da, db = db, da
        return _dot_checked([(v, db[k]) for k, v in da.items() if k in db])
    u, v = m._pair
    pairs = [(da.get(u, 0.0), db.get(v, 0.0)), (da.get(v, 0.0), db.get(u, 0.0))]
    return _dot_checked([(a, b) for a, b in pairs if a and b])


def _xform_sq(m: Model, d: dict) -> tuple:
    """Γ[x, x] (or its paired form), exactly: an integer and an exponent, for the products and the sum that follow."""
    if m._pair is None:
        return _ext.xsq_exact(d.values())
    u, v = m._pair
    du, dv = d.get(u, 0.0), d.get(v, 0.0)
    if not du or not dv:
        return 0, 0
    return _ext.xprod((0.5, 2), _ext.xf(du), _ext.xf(dv))


def _xform_dot(m: Model, da: dict, db: dict) -> tuple:
    """Γ[x, y] (or its paired form), exactly: an integer and an exponent, for the products and the sum that follow."""
    if m._pair is None:
        return _ext.xdot_exact(da, db)
    u, v = m._pair
    terms = [_ext.xprod(_ext.xf(a), _ext.xf(b)) for a, b in ((da.get(u, 0.0), db.get(v, 0.0)),
                                                            (da.get(v, 0.0), db.get(u, 0.0))) if a and b]
    return _ext.xsum_exact(terms)


def _half(p: tuple) -> tuple:
    return (0.5 * p[0], p[1]) if p[0] else p


def _xcomb(Da: tuple, da: dict, Db: tuple | None, db: dict | None) -> dict:
    """Da·da + Db·db (pairs times sparse vectors), each coefficient rounded once."""
    if Db is None or not db or not Db[0]:
        return _ext.xscale(Da, da) if Da[0] else {}
    if not Da[0] or not da:
        return _ext.xscale(Db, db)
    out = {}
    for k in da.keys() | db.keys():
        terms = [_ext.xprod(Da, _ext.xf(da[k]))] if k in da else []
        if k in db:
            terms.append(_ext.xprod(Db, _ext.xf(db[k])))
        w = _ext.xval(_ext.xsum(terms))
        if w:
            out[k] = w
    return out


def _xadd_curvature(kappa: dict, sx: dict, sy: dict | None, Hxx, Hxy, Hyy) -> dict:
    """_add_curvature with pairs H = ½ f″ (or None for zero)."""
    out = dict(kappa)
    keys = sx.keys() if sy is None else (sx.keys() | sy.keys())
    for k in keys:
        u = sx.get(k, 0.0)
        w = sy.get(k, 0.0) if sy is not None else 0.0
        terms = []
        if Hxx is not None and Hxx[0] and u:
            terms.append(_ext.xprod(Hxx, _ext.xf(u), _ext.xf(u)))
        if Hxy is not None and Hxy[0] and u and w:
            terms.append(_ext.xprod((Hxy[0], Hxy[1] + 1), _ext.xf(u), _ext.xf(w)))
        if Hyy is not None and Hyy[0] and w:
            terms.append(_ext.xprod(Hyy, _ext.xf(w), _ext.xf(w)))
        if terms:
            out[k] = out.get(k, 0.0) + _ext.xval(_ext.xsum(terms))
    return {k: v for k, v in out.items() if v}


def _xkappa(Dx: tuple, xk: dict, Dy: tuple | None, yk: dict | None, sx: dict, sy: dict | None, Hxx, Hxy, Hyy) -> dict:
    """κ_s = Dx·xκ_s + Dy·yκ_s + Hxx x♯_s² + 2 Hxy x♯_s y♯_s + Hyy y♯_s² (H = ½ f″ as pairs, or None), every product
    formed exactly and each κ_s rounded once: its linear part and its curvature can cancel beyond the range (two terms
    near 2^899 whose difference is −2^795: rounded one by one, they gave no contribution at all)."""
    keys = set(xk) | set(sx)
    if yk:
        keys |= set(yk)
    if sy:
        keys |= set(sy)
    out = {}
    for k in keys:
        terms = []
        if Dx[0] and xk.get(k):
            terms.append(_ext.xprod(Dx, _ext.xf(xk[k])))
        if Dy is not None and Dy[0] and yk and yk.get(k):
            terms.append(_ext.xprod(Dy, _ext.xf(yk[k])))
        u = sx.get(k, 0.0)
        w = sy.get(k, 0.0) if sy is not None else 0.0
        if Hxx is not None and Hxx[0] and u:
            terms.append(_ext.xprod(Hxx, _ext.xf(u), _ext.xf(u)))
        if Hxy is not None and Hxy[0] and u and w:
            terms.append(_ext.xprod((Hxy[0], Hxy[1] + 1), _ext.xf(u), _ext.xf(w)))
        if Hyy is not None and Hyy[0] and w:
            terms.append(_ext.xprod(Hyy, _ext.xf(w), _ext.xf(w)))
        v = _ext.xval(_ext.xsum(terms)) if terms else 0.0
        if v:
            out[k] = v
    return out


def _slow_parts(m: Model, X: tuple, Y: tuple | None, Dx, Dy, Dxx, Dxy, Dyy) -> tuple:
    """(sharp, A, β, κ) of f(x, y) from the derivatives as pairs; X, Y = (sharp, A, β, κ) of the operands (Y None for a
    function of one argument). Every product of derivatives, sharps, forms and biases is formed with extended exponents
    and rounded once."""
    xs, xa, xb, xk = X
    if Y is None:
        s = _ext.xscale(Dx, xs) if Dx[0] else {}
    else:
        ys, ya, yb, yk = Y
        s = _xcomb(Dx, xs, Dy, ys)
    if m._order == 1:
        return s, None, None, None
    terms = []
    if xa and Dx[0]:
        terms.append(_ext.xprod(Dx, _ext.xf(xa)))
    if Dxx[0] and xs:
        terms.append(_ext.xprod(_half(Dxx), _xform_sq(m, xs)))
    if Y is not None:
        if ya and Dy[0]:
            terms.append(_ext.xprod(Dy, _ext.xf(ya)))
        if Dxy[0] and xs and ys:
            terms.append(_ext.xprod(Dxy, _xform_dot(m, xs, ys)))
        if Dyy[0] and ys:
            terms.append(_ext.xprod(_half(Dyy), _xform_sq(m, ys)))
    a = _ext.xval(_ext.xsum(terms))
    beta = kappa = None
    if m._bb:
        if Y is None:
            beta = _xcomb(Dx, xb, None, None)
            if Dxx[0] and xs:
                kappa = _xkappa(Dx, xk, None, None, xs, None, _half(Dxx), None, None)
            else:
                kappa = _xcomb(Dx, xk, None, None)
        else:
            beta = _xcomb(Dx, xb, Dy, yb)
            if Dxx[0] or Dxy[0] or Dyy[0]:
                kappa = _xkappa(Dx, xk, Dy, yk, xs, ys, _half(Dxx), _half(Dxy), _half(Dyy))
            else:
                kappa = _xcomb(Dx, xk, Dy, yk)
    return s, a, beta, kappa


_ZERO = (0.0, 0)
_LOW = _ext.LOW
_INF = math.inf
_TINY = _ext.TINY


def _unary_slow(x: Quantity, f, D1: tuple, D2: tuple) -> Quantity:
    m = x._m
    s, a, beta, kappa = _slow_parts(m, (x._s, x._a, x._beta, x._kappa), None, D1, _ZERO, D2, _ZERO, _ZERO)
    return _new(m, f, s, a, x._z if m._order == 2 else _EMPTY, beta, kappa)


def _binary_slow(x: Quantity, y: Quantity, f, Dx, Dy, Dxx, Dxy, Dyy) -> Quantity:
    m = x._m
    if y._m is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    s, a, beta, kappa = _slow_parts(m, (x._s, x._a, x._beta, x._kappa), (y._s, y._a, y._beta, y._kappa),
                                    Dx, Dy, Dxx, Dxy, Dyy)
    return _new(m, f, s, a, _zunion(x, y) if m._order == 2 else _EMPTY, beta, kappa)


def _inert_parts(p: tuple) -> bool:
    s, a, beta, kappa = p
    return not s and not a and not beta and not kappa


def _inert(x) -> bool:
    """Nothing to propagate: a number, or a quantity with an empty sharp, a zero bias and no bias breakdown."""
    return (not isinstance(x, Quantity)) or (not x._s and not x._a and not x._beta and not x._kappa)


def _ext_or_none(fn, *args, operands=()):
    """The derivatives as pairs, or None when fn refuses (NonFiniteError) and every operand is inert (the
    derivatives then multiply nothing, and the formulas in floating point give the same exact result)."""
    try:
        return fn(*args)
    except NonFiniteError:
        if all(_inert(o) for o in operands):
            return None
        raise


# ======================================================================================================================
# Validation helpers
# ======================================================================================================================
def _finite_real(x, what: str) -> float:
    if isinstance(x, (Quantity, bool)) or not (isinstance(x, numbers.Real) or (isinstance(x, np.ndarray)
                                                                               and x.ndim == 0)):
        raise InputError(f"{what} must be a real number, got {type(x).__name__}")
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{what} must be a real number") from exc
    if not _isfinite(v):
        raise InputError(f"{what} must be finite, got {v!r}")
    return v


def _check_name(name) -> str:
    if not isinstance(name, str) or not name:
        raise InputError("a name must be a non-empty string")
    if ":" in name:
        raise InputError("a name may not contain ':' (reserved for the keys '<group>:bias' of contributions)")
    return name


def _is_number(o) -> bool:
    if isinstance(o, numbers.Real):
        return not isinstance(o, Quantity)
    return isinstance(o, np.ndarray) and o.ndim == 0 and o.dtype.kind in "biuf"


def _is_arraylike(o) -> bool:
    from ._array import QuantityArray

    return isinstance(o, (np.ndarray, QuantityArray))


# ======================================================================================================================
# Model
# ======================================================================================================================
class Model:
    """A registry of error sources, and the order of the calculus.

    ``order=1``: first order, error variances only (Gauss). ``order=2``: second order, error variances and biases
    (Γ and A). The argument is mandatory. Quantities of two different models never combine
    (:class:`ModelMismatchError`).

    Parameters
    ----------
    order : 1 or 2
    require_bias : bool
        Second order only: every input must declare ``bias=`` (otherwise :class:`MissingBiasError`). By default an
        undeclared bias is taken as 0 and the input's group is marked "assumed zero bias", which every result that
        depends on it reports (the field ``assumed_zero_bias`` of :class:`ErrorSummary`).
    bias_breakdown : bool
        Second order only: track the decomposition of A by group and by source (``contributions(kind="bias")``);
        about twice the cost.
    name : str, optional
        A label for the model.
    """

    # Private paired mode: None, or the two source ids (u, v) whose indefinite form replaces Γ in the
    # contractions that feed A. Only internal models of sensitivities and compare set it (never with bias_breakdown).
    _pair = None

    def __init__(self, *, order: Literal[1, 2], require_bias: bool = False, bias_breakdown: bool = False,
                 name: str | None = None) -> None:
        if isinstance(order, bool) or not isinstance(order, numbers.Integral) or order not in (1, 2):
            raise ModelError(f"order must be 1 or 2, got {order!r}")
        order = int(order)
        if order == 1 and require_bias:
            raise FirstOrderError("require_bias concerns biases, which a first-order model does not propagate; "
                                  "declare the model with order=2")
        if order == 1 and bias_breakdown:
            raise FirstOrderError("bias_breakdown concerns biases, which a first-order model does not propagate; "
                                  "declare the model with order=2")
        self._order = order
        self._require_bias = bool(require_bias)
        self._bb = bool(bias_breakdown)
        self._name = name
        self._names: set[str] = set()
        self._inputs: list[Quantity] = []
        self._src_names: list[str] = []
        self._src_group: list[int] = []
        self._grp_names: list[str] = []
        self._grp_sources: list[tuple[int, ...]] = []
        self._grp_factor: list[np.ndarray] = []
        self._grp_assumed: list[bool] = []

    # --- read-only attributes -----------------------------------------------------------------------------------
    @property
    def order(self) -> int:
        return self._order

    @property
    def require_bias(self) -> bool:
        return self._require_bias

    @property
    def bias_breakdown(self) -> bool:
        return self._bb

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def inputs(self) -> tuple:
        """Declared inputs, scalar, in order of creation (an input array is flattened)."""
        return tuple(self._inputs)

    @property
    def sources(self) -> tuple:
        """Names of the error sources (the columns of the sharp)."""
        return tuple(self._src_names)

    @property
    def groups(self) -> Mapping[str, tuple]:
        """Group -> names of its sources. An independent input is a group of one source."""
        return MappingProxyType({g: tuple(self._src_names[s] for s in srcs)
                                 for g, srcs in zip(self._grp_names, self._grp_sources)})

    def factor(self, group: str) -> np.ndarray:
        """The factor L (n × r) of a group: the covariance of its inputs is L Lᵀ."""
        try:
            gid = self._grp_names.index(group)
        except ValueError:
            raise InputError(f"unknown group {group!r}") from None
        return self._grp_factor[gid].copy()

    def __repr__(self) -> str:
        label = f", name={self._name!r}" if self._name is not None else ""
        return (f"Model(order={self._order}{label}, inputs={len(self._inputs)}, sources={len(self._src_names)}, "
                f"groups={len(self._grp_names)})")

    # --- registry -----------------------------------------------------------------------------------------------
    def _new_name(self, prefix: str) -> str:
        i = 0
        while f"{prefix}{i}" in self._names:
            i += 1
        return f"{prefix}{i}"

    def _reserve(self, names: list[str]) -> None:
        seen = set()
        for n in names:
            if n in self._names or n in seen:
                raise DuplicateNameError(f"the name {n!r} is already used in this model")
            seen.add(n)

    def _add_group(self, gname: str, factor: np.ndarray, src_names: list[str], assumed: bool) -> tuple[int, list[int]]:
        gid = len(self._grp_names)
        first = len(self._src_names)
        ids = list(range(first, first + len(src_names)))
        self._src_names.extend(src_names)
        self._src_group.extend([gid] * len(src_names))
        self._grp_names.append(gname)
        self._grp_sources.append(tuple(ids))
        f = np.array(factor, dtype=float)
        f.setflags(write=False)
        self._grp_factor.append(f)
        self._grp_assumed.append(assumed)
        self._names.add(gname)
        self._names.update(src_names)
        return gid, ids

    def _bias_arg(self, bias, n: int | None):
        """Returns (biases, declared). ``n`` is None for a scalar input."""
        if self._order == 1:
            if bias is not None:
                raise FirstOrderError("a first-order model does not propagate biases; declare the model with order=2 "
                                      "to give an input a bias")
            return (None if n is None else [None] * n), False
        if bias is None:
            if self._require_bias:
                raise MissingBiasError("this model was built with require_bias=True: declare bias= for every input")
            return (0.0 if n is None else [0.0] * n), False
        if n is None:
            return _finite_real(bias, "bias"), True
        b = np.asarray(bias, dtype=float)
        if b.ndim == 0:
            b = np.full(n, float(b))
        if b.shape != (n,):
            raise InputError(f"bias must be a number or have {n} elements")
        if not np.all(np.isfinite(b)):
            raise InputError("bias must be finite")
        return [float(v) for v in b], True

    # --- inputs -------------------------------------------------------------------------------------------------
    def input(self, value, *, std=None, variance=None, bias=None, name=None) -> Quantity:
        """Declare an independent input: its own group, with one source of coefficient ``std``.

        Exactly one of ``std`` (≥ 0) and ``variance`` (≥ 0) is given; quantities are declared in physical units,
        at gauge 1 (Γ[X] = std², A[X] = bias; see :meth:`Quantity.summary` for the scale). With ``std == 0`` and no
        (or a zero) bias, the input is an exact constant; with ``std == 0`` and a non-zero bias, a group without
        source (a purely systematic error).
        """
        v = _finite_real(value, "value")
        sigma = _std_arg(std, variance)
        b, declared = self._bias_arg(bias, None)
        name = self._new_name("x") if name is None else _check_name(name)
        self._reserve([name])
        return self._make_input(v, sigma, b, declared, name)

    def _make_input(self, v: float, sigma: float, b, declared: bool, name: str) -> Quantity:
        bb = {} if self._bb else None
        if sigma == 0.0 and not b:
            self._names.add(name)
            q = _new_input(self, v, {}, b, _EMPTY, bb, {} if self._bb else None)
        elif sigma == 0.0:
            gid, _ = self._add_group(name, np.zeros((1, 0)), [], assumed=False)
            q = _new_input(self, v, {}, b, _EMPTY, {gid: b} if self._bb else None, {} if self._bb else None)
        else:
            assumed = self._order == 2 and not declared
            gid, ids = self._add_group(name, np.array([[sigma]]), [name], assumed=assumed)
            beta = ({gid: b} if b else {}) if self._bb else None
            q = _new_input(self, v, {ids[0]: sigma}, b, frozenset((gid,)) if assumed else _EMPTY, beta,
                           {} if self._bb else None)
        self._inputs.append(q)
        return q

    def input_array(self, values, *, std=None, variance=None, bias=None, name=None):
        """Declare an array of independent inputs (n groups of one source each, named ``name[i]``).

        ``std`` / ``variance`` / ``bias`` are numbers or arrays of the shape of ``values``. The elements of the
        returned :class:`QuantityArray` are the registered inputs themselves.
        """
        from ._array import QuantityArray

        vals = _real_array(values, "values")
        if not np.all(np.isfinite(vals)):
            raise InputError("values must be finite")
        if (std is None) == (variance is None):
            raise InputError("give exactly one of std= and variance=")
        spread = _real_array(std if std is not None else variance, "std / variance", vals.shape)
        if not np.all(np.isfinite(spread)) or np.any(spread < 0):
            raise InputError("std / variance must be finite and non-negative")
        sig = spread if std is not None else np.sqrt(spread)
        if self._order == 1:
            if bias is not None:
                raise FirstOrderError("a first-order model does not propagate biases; declare the model with "
                                      "order=2 to give an input a bias")
            bs, declared = np.zeros(vals.shape), False
        elif bias is None:
            if self._require_bias:
                raise MissingBiasError("this model was built with require_bias=True: declare bias= for every input")
            bs, declared = np.zeros(vals.shape), False
        else:
            bs = _real_array(bias, "bias", vals.shape)
            if not np.all(np.isfinite(bs)):
                raise InputError("bias must be finite")
            declared = True
        base = self._new_name("x") if name is None else _check_name(name)
        idxs = list(np.ndindex(vals.shape))
        names = [f"{base}[{','.join(str(i) for i in ix)}]" if ix else f"{base}[()]" for ix in idxs]
        self._reserve([base, *names])
        self._names.add(base)  # the base name of the array is reserved too
        objs = np.empty(vals.shape, dtype=object)
        for ix, nm in zip(idxs, names):
            b = None if self._order == 1 else float(bs[ix])
            objs[ix] = self._make_input(float(vals[ix]), float(sig[ix]), b, declared, nm)
        return QuantityArray._from_quantities(objs, self)

    def correlated(self, values, *, cov=None, std=None, corr=None, bias=None, names=None, group=None,
                   as_array=False):
        """Declare correlated inputs: one group, whose sources are the columns of a factor L, cov = L Lᵀ.

        Give either ``cov`` (n × n), or ``std`` (n) and ``corr`` (n × n). The matrix must be symmetric (to 1e-12
        relative) and positive semidefinite; it is symmetrised, then factorised on its correlation matrix: by
        Cholesky (the sparsest sharps) when every pivot² exceeds 1e-8, otherwise by the spectral decomposition, which
        decides the rank r ≤ n (the eigenvalues greater than m·1e-15 are kept, m inputs of non-zero variance). The
        sources are named ``group[0]``, ..., ``group[r-1]``.
        """
        from ._array import QuantityArray

        vals = np.asarray(values, dtype=float)
        if vals.ndim != 1:
            raise InputError("values must be one-dimensional")
        n = vals.shape[0]
        if not np.all(np.isfinite(vals)):
            raise InputError("values must be finite")
        if cov is not None:
            if std is not None or corr is not None:
                raise InputError("give either cov=, or std= and corr=, not both")
            C = np.array(cov, dtype=float)
            if C.shape != (n, n):
                raise CovarianceError(f"cov must have shape ({n}, {n}), got {C.shape}")
        else:
            if std is None or corr is None:
                raise InputError("give either cov=, or std= and corr=")
            sd = np.asarray(std, dtype=float)
            R = np.asarray(corr, dtype=float)
            if sd.shape != (n,):
                raise InputError(f"std must have {n} elements")
            if not np.all(np.isfinite(sd)) or np.any(sd < 0):
                raise InputError("std must be finite and non-negative")
            if R.shape != (n, n):
                raise CovarianceError(f"corr must have shape ({n}, {n}), got {R.shape}")
            if not np.all(np.isfinite(R)):
                raise CovarianceError("corr must be finite")
            if np.any(np.abs(np.diag(R) - 1.0) > 1e-12):
                raise CovarianceError("the diagonal of corr must be 1")
            C = sd[:, None] * R * sd[None, :]
        if not np.all(np.isfinite(C)):
            raise CovarianceError("the covariance matrix must be finite")
        scale = np.max(np.abs(C)) if C.size else 0.0
        if np.max(np.abs(C - C.T), initial=0.0) > 1e-12 * scale:
            raise CovarianceError("the covariance matrix is not symmetric (tolerance 1e-12 relative)")
        C = 0.5 * (C + C.T)
        L = _factorize(C)
        bs, declared = self._bias_arg(bias, n)
        gname = self._new_name("c") if group is None else _check_name(group)
        if names is None:
            inames = []
            for _ in range(n):
                i = 0
                while f"x{i}" in self._names or f"x{i}" in inames:
                    i += 1
                inames.append(f"x{i}")
        else:
            inames = [_check_name(nm) for nm in names]
            if len(inames) != n:
                raise InputError(f"names must have {n} elements")
        r = L.shape[1]
        snames = [f"{gname}[{j}]" for j in range(r)]
        self._reserve([gname, *snames, *inames])
        assumed = self._order == 2 and not declared and r > 0
        gid, ids = self._add_group(gname, L, snames, assumed=assumed)
        out = []
        for i in range(n):
            s = {ids[j]: float(L[i, j]) for j in range(r) if L[i, j] != 0.0}
            b = bs[i]
            z = frozenset((gid,)) if (assumed and s) else _EMPTY
            beta = ({gid: b} if b else {}) if self._bb else None
            q = _new_input(self, float(vals[i]), s, b, z, beta, {} if self._bb else None)
            self._names.add(inames[i])
            self._inputs.append(q)
            out.append(q)
        if as_array:
            objs = np.empty(n, dtype=object)
            for i, q in enumerate(out):
                objs[i] = q
            return QuantityArray._from_quantities(objs, self)
        return out

    def _from_factor(self, values, L, bias) -> list:
        """Private: inputs with prescribed sharps (rows of L) and declared biases, in a fresh group.

        Used by :func:`sensitivities`, :class:`BiasOperator` and ``compare``.
        """
        L = np.asarray(L, dtype=float)
        n, r = L.shape
        gname = self._new_name("_g")
        snames = [f"{gname}[{j}]" for j in range(r)]
        gid, ids = self._add_group(gname, L, snames, assumed=False)
        out = []
        for i in range(n):
            s = {ids[j]: float(L[i, j]) for j in range(r) if L[i, j] != 0.0}
            b = None if self._order == 1 else float(bias[i])
            beta = ({gid: b} if b else {}) if self._bb else None
            q = _new_input(self, float(values[i]), s, b, _EMPTY, beta, {} if self._bb else None)
            self._inputs.append(q)
            out.append(q)
        return out


def _std_arg(std, variance) -> float:
    if (std is None) == (variance is None):
        raise InputError("give exactly one of std= and variance=")
    if std is not None:
        s = _finite_real(std, "std")
        if s < 0:
            raise InputError("std must be non-negative")
        return s
    v = _finite_real(variance, "variance")
    if v < 0:
        raise InputError("variance must be non-negative")
    return math.sqrt(v)


def _real_array(o, what: str, shape=None) -> np.ndarray:
    """Real array (optionally broadcast to ``shape``); InputError otherwise (never a bare ValueError)."""
    try:
        raw = np.asarray(o)
        if raw.dtype.kind not in "biuf":
            raise TypeError
        a = raw.astype(float)
        return a if shape is None else np.broadcast_to(a, shape)
    except (TypeError, ValueError) as exc:
        target = "" if shape is None else f" of a shape compatible with {shape}"
        raise InputError(f"{what} must be an array of real numbers{target}") from exc


_CHOL_MIN = 1e-8      # smallest Cholesky pivot² of the correlation matrix for the Cholesky factor to be kept


def _factorize(C: np.ndarray) -> np.ndarray:
    """L with C = L Lᵀ: Cholesky, or the spectral decomposition for a singular matrix.

    The factorisation is done on the correlation matrix R = D^-1/2 C D^-1/2 (D = diag C), then rescaled:
    L = D^1/2 L_R. The tolerances are therefore relative to each variance, not to the largest one, and inputs in
    different units (ratio of standard deviations below 1e-8) keep their errors.
    """
    n = C.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    diag = np.diag(C)
    if np.any(diag < 0):
        raise CovarianceError("the covariance matrix has a negative variance")
    pos = diag > 0
    if np.any(C[~pos][:, pos] != 0.0) or np.any(C[~pos][:, ~pos] != 0.0):
        raise CovarianceError("the covariance matrix is not positive semidefinite (a zero variance with a non-zero "
                              "covariance)")
    out = np.zeros((n, 0))
    if not np.any(pos):
        return out
    d = np.sqrt(diag[pos])
    R = C[np.ix_(pos, pos)] / np.outer(d, d)
    m = R.shape[0]
    tol = m * 1e-15
    LR = None
    try:
        L = np.linalg.cholesky(R)
        # Cholesky "succeeds" in floating point on some singular matrices, with tiny pivots. A pivot² bounds the
        # smallest eigenvalue from above only (it was found 50 times larger, and on either side of tol depending on
        # the BLAS library), so the rank is never decided on the pivots: Cholesky is kept only when its smallest
        # pivot² is far above the rounding (> _CHOL_MIN), and the spectral decomposition decides otherwise.
        if np.all(np.isfinite(L)) and np.min(np.diag(L)) ** 2 > _CHOL_MIN:
            LR = L
    except np.linalg.LinAlgError:
        pass
    if LR is None:
        w, V = np.linalg.eigh(R)
        if np.any(w < -tol):
            raise CovarianceError("the covariance matrix is not positive semidefinite (eigenvalue "
                                  f"{w.min():.3g} of the correlation matrix)")
        keep = w > tol
        LR = V[:, keep] * np.sqrt(w[keep])
    L = np.zeros((n, LR.shape[1]))
    L[pos] = d[:, None] * LR
    return L


# ======================================================================================================================
# Quantity
# ======================================================================================================================
_set = object.__setattr__


def _new(m: Model, v, s: dict, a, z: frozenset, beta, kappa) -> Quantity:
    """Create a quantity, after checking that everything is finite (never return nan or inf silently)."""
    v = float(v)
    if not _isfinite(v):
        raise NonFiniteError(f"the value is not finite ({v!r})")
    for c in s.values():
        if not _isfinite(c):
            raise NonFiniteError("a coefficient of the sharp is not finite (overflow)")
    if a is not None:
        a = float(a)
        if not _isfinite(a):
            raise NonFiniteError("the bias is not finite (overflow)")
    if beta is not None:
        for c in beta.values():
            if not _isfinite(c):
                raise NonFiniteError("a term of the bias breakdown is not finite (overflow)")
        for c in kappa.values():
            if not _isfinite(c):
                raise NonFiniteError("a term of the bias breakdown is not finite (overflow)")
    q = object.__new__(Quantity)
    _set(q, "_m", m)
    _set(q, "_v", v)
    _set(q, "_s", s)
    _set(q, "_a", a)
    _set(q, "_z", z)
    _set(q, "_beta", beta)
    _set(q, "_kappa", kappa)
    _set(q, "_inp", False)
    return q


def _new_input(m, v, s, b, z, beta, kappa) -> Quantity:
    q = _new(m, v, s, b, z, beta, kappa)
    _set(q, "_inp", True)
    return q


def _const(m: Model, v, z: frozenset) -> Quantity:
    """An exact result (empty sharp, A = 0), still carrying the structural dependency z."""
    bb = m._bb
    return _new(m, v, {}, None if m._order == 1 else 0.0, z, {} if bb else None, {} if bb else None)


def _is_exact(x: Quantity) -> bool:
    """Exact zero error: empty sharp and, at order 2, zero bias (the rule of == and bool)."""
    return not x._s and not x._a


def _errorless(x) -> bool:
    """Empty sharp (numbers included): the criterion of the domain rules, identical at both orders."""
    return not isinstance(x, Quantity) or not x._s


def _singular_exact(name: str, m: Model, value, z: frozenset, *operands) -> Quantity:
    """Exact result at a point where the function is not C², for operands with an empty sharp.

    At order 2, an operand with an empty sharp but a non-zero bias (a purely systematic error) cannot be
    propagated there (infinite or undefined derivative): NonFiniteError. The refusal concerns A only, so the domain
    refusals stay identical at both orders.
    """
    if any(isinstance(o, Quantity) and o._a for o in operands):
        raise NonFiniteError(f"{name}: the bias of the argument cannot be propagated at this point (the derivative "
                             "is infinite or undefined there)")
    return _const(m, value, z)


def _zunion(x: Quantity, y: Quantity) -> frozenset:
    if not y._z:
        return x._z
    if not x._z:
        return y._z
    return x._z | y._z


def _unary(x: Quantity, f, f1, f2) -> Quantity:
    """f(x), with f1 = f′(x), f2 = f″(x) at the nominal value (f2 unused at order 1).

    A derivative that is not 0 or normal, or a form Γ that left the normal range, sends the computation to the slow
    path (extended exponents); otherwise the plain floating-point formulas are used."""
    m = x._m
    f1 = float(f1)
    f2 = float(f2) if m._order == 2 else 0.0
    if (f1 and not _LOW <= abs(f1) < _INF) or (f2 and not _LOW <= abs(f2) < _INF):   # not _ext.regular
        return _unary_slow(x, f, _ext.xf(f1), _ext.xf(f2))
    s = _scale(f1, x._s)
    if m._order == 1:
        return _new(m, f, s, None, _EMPTY, None, None)
    a = f1 * x._a if x._a else 0.0
    if f2 and x._s:
        g, ok = _form_sq_checked(m, x._s)
        if not ok:
            return _unary_slow(x, f, _ext.xf(f1), _ext.xf(f2))
        a += 0.5 * f2 * g
    beta = kappa = None
    if m._bb:
        beta = _scale(f1, x._beta)
        kappa = _scale(f1, x._kappa)
        if f2 and x._s:
            kappa = _add_curvature(kappa, x._s, None, 0.5 * f2, 0.0, 0.0)
    return _new(m, f, s, a, x._z, beta, kappa)


def _binary(x: Quantity, y: Quantity, f, fx, fy, fxx, fxy, fyy) -> Quantity:
    """f(x, y) for two quantities of the same model."""
    m = x._m
    if y._m is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    fx = float(fx)
    fy = float(fy)
    if m._order == 2:
        fxx, fxy, fyy = float(fxx), float(fxy), float(fyy)
    else:
        fxx = fxy = fyy = 0.0
    for d in (fx, fy, fxx, fxy, fyy):
        if d and not _LOW <= abs(d) < _INF:                                              # not _ext.regular
            return _binary_slow(x, y, f, *(_ext.xf(d) for d in (fx, fy, fxx, fxy, fyy)))
    s = _comb(fx, x._s, fy, y._s)
    if m._order == 1:
        return _new(m, f, s, None, _EMPTY, None, None)
    gx = gxy = gy = 0.0
    ok = True
    if fxx and x._s:
        gx, o = _form_sq_checked(m, x._s)
        ok &= o
    if fxy and x._s and y._s:
        gxy, o = _form_dot_checked(m, x._s, y._s)
        ok &= o
    if fyy and y._s:
        gy, o = _form_sq_checked(m, y._s)
        ok &= o
    if not ok:
        return _binary_slow(x, y, f, *(_ext.xf(d) for d in (fx, fy, fxx, fxy, fyy)))
    a = 0.0
    if x._a:
        a += fx * x._a
    if y._a:
        a += fy * y._a
    curv = 0.0
    if fxx and x._s:
        curv += fxx * gx
    if fxy and x._s and y._s:
        curv += 2.0 * fxy * gxy
    if fyy and y._s:
        curv += fyy * gy
    a += 0.5 * curv
    beta = kappa = None
    if m._bb:
        beta = _comb(fx, x._beta, fy, y._beta)
        kappa = _comb(fx, x._kappa, fy, y._kappa)
        if (fxx and x._s) or (fxy and x._s and y._s) or (fyy and y._s):
            kappa = _add_curvature(kappa, x._s, y._s, 0.5 * fxx, 0.5 * fxy, 0.5 * fyy)
    return _new(m, f, s, a, _zunion(x, y), beta, kappa)


def _linear(x: Quantity, y: Quantity, sign: float) -> Quantity:
    """x + sign·y (sign = ±1): exact, no curvature."""
    m = x._m
    if y._m is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    s = _comb(1.0, x._s, sign, y._s)
    if m._order == 1:
        return _new(m, x._v + sign * y._v, s, None, _EMPTY, None, None)
    beta = kappa = None
    if m._bb:
        beta = _comb(1.0, x._beta, sign, y._beta)
        kappa = _comb(1.0, x._kappa, sign, y._kappa)
    return _new(m, x._v + sign * y._v, s, x._a + sign * y._a, _zunion(x, y), beta, kappa)


def _shift(x: Quantity, c: float) -> Quantity:
    """x + c, c a number."""
    return _new(x._m, x._v + c, x._s, x._a, x._z, x._beta, x._kappa)


def _times(x: Quantity, c: float) -> Quantity:
    """c·x, c a number: exact, no curvature."""
    m = x._m
    s = _scale(c, x._s)
    if m._order == 1:
        return _new(m, c * x._v, s, None, _EMPTY, None, None)
    beta = kappa = None
    if m._bb:
        beta = _scale(c, x._beta)
        kappa = _scale(c, x._kappa)
    return _new(m, c * x._v, s, c * x._a if x._a else 0.0, x._z, beta, kappa)


def _apply_unary(name: str, x: Quantity) -> Quantity:
    """One-argument elementary function of a scalar quantity, with its domain rules."""
    derivs, domain, nondiff = _rules.UNARY[name]
    v = x._v
    if domain is not None and domain(v):
        raise DomainError(f"{name}({v!r}): the argument is outside the domain of the function")
    if nondiff is not None and nondiff(v):
        if _errorless(x):
            return _singular_exact(name, x._m, float(_rules.VALUE[name](v)), x._z, x)
        raise NonDifferentiableError(f"{name} is not twice differentiable at {v!r} (or has an infinite derivative) "
                                     "and the argument carries an error there")
    with np.errstate(all="ignore"):  # NumPy floats: an overflow gives inf, caught by _new (never ZeroDivisionError)
        f, f1, f2 = derivs(np.float64(v))
    ext = _rules.EXT_UNARY.get(name)
    if ext is not None and not ext[0](v):
        D1, D2 = ext[1](v)
        return _unary_slow(x, f, D1, D2)
    return _unary(x, f, f1, f2)


def _apply_binary(name: str, x, y) -> Quantity:
    """atan2(x, y) or hypot(x, y) with at least one scalar quantity."""
    xq, yq = isinstance(x, Quantity), isinstance(y, Quantity)
    if xq and yq and x._m is not y._m:
        raise ModelMismatchError("these quantities belong to two different models")
    xv = x._v if xq else float(x)
    yv = y._v if yq else float(y)
    ex = _errorless(x)
    ey = _errorless(y)
    if name == "atan2":  # x is the ordinate, y the abscissa
        at_origin = xv == 0.0 and yv == 0.0
        singular = (at_origin and not (ex and ey)) or (xv == 0.0 and yv < 0.0 and not ex)
    else:
        singular = xv == 0.0 and yv == 0.0 and not (ex and ey)
    if singular:
        raise NonDifferentiableError(f"{name} is not differentiable at ({xv!r}, {yv!r}) and the arguments carry an "
                                     "error there")
    q = x if xq else y
    if ex and ey and xv == 0.0 and yv == 0.0:
        z = _zunion(x, y) if (xq and yq) else q._z
        return _singular_exact(name, q._m, float(_rules.VALUE[name](xv, yv)), z, x, y)
    if name == "atan2" and xv == 0.0 and yv < 0.0 and xq and x._a:
        raise NonFiniteError("atan2: the bias of the ordinate cannot be propagated on the cut (the function is "
                             "discontinuous there)")
    with np.errstate(all="ignore"):
        f, fx, fy, fxx, fxy, fyy = _rules.BINARY[name](np.float64(xv), np.float64(yv))
    fast_ok, ext = _rules.EXT_BINARY[name]
    if not fast_ok(xv, yv):
        D = ext(xv, yv)
        if xq and yq:
            return _binary_slow(x, y, f, *D)
        if xq:
            return _unary_slow(x, f, D[0], D[2])
        return _unary_slow(y, f, D[1], D[4])
    if xq and yq:
        return _binary(x, y, f, fx, fy, fxx, fxy, fyy)
    if xq:
        return _unary(x, f, fx, fxx)
    return _unary(y, f, fy, fyy)


def _pow_number(x: Quantity, p: float) -> Quantity:
    if not _isfinite(p):
        raise DomainError("the exponent must be finite")
    if p == 0.0:
        return _const(x._m, 1.0, x._z)
    if p == 1.0:
        return x
    domain, nondiff, zero_ok = (bool(t) for t in _rules.pow_number_masks(x._v, p))
    if domain:
        raise DomainError(f"{x._v!r} ** {p!r} is outside the domain of the power function")
    if nondiff:
        if _errorless(x):
            if zero_ok:
                return _singular_exact("pow", x._m, 0.0, x._z, x)
            raise DomainError(f"0 ** {p!r} is not defined")
        raise NonDifferentiableError(f"x ** {p!r} is not differentiable at x = 0 (boundary of the domain [0, ∞)) and "
                                     "the argument carries an error there")
    with np.errstate(all="ignore"):
        f, f1, f2 = _rules.pow_number(x._v, p)
    if not _rules.pow_number_ok(x._v, p, (f, f1, f2)):
        D = _ext_or_none(_rules.pow_number_ext, x._v, p, operands=(x,))
        if D is not None:
            return _unary_slow(x, f, *D)
    return _unary(x, f, f1, f2)


def _unsupported(what: str):
    def method(self, *args, **kwargs):
        raise UnsupportedOperationError(f"{what} is not supported on quantities with errors: it is not "
                                        "differentiable, or would lose the error silently (use .value for the "
                                        "nominal value)")
    method.__name__ = what
    return method


class Quantity:
    """A scalar quantity with errors: nominal value, sharp, and (second order) bias.

    Quantities are immutable, created by a :class:`Model` or by operations, never by hand.

    Attributes
    ----------
    model : Model
    value : float
        Nominal value.
    gamma : float
        Γ[q] = <q♯, q♯>: the error variance (quadratic error) of q, at gauge 1. This is the variance of the *error*
        made on q, never the variance of q.
    std : float
        √Γ[q].
    bias : float
        A[q] (second order only; :class:`FirstOrderError` at order 1).
    sharp : Mapping[str, float]
        Source name -> coefficient of q♯ (sparse support). See the module documentation for the link with
        Bouleau's sharp (2003, V.2.2).
    """

    __slots__ = ("_m", "_v", "_s", "_a", "_z", "_beta", "_kappa", "_inp")
    __hash__ = None  # == is the exact-zero rule of uncertainties: not hashable
    __array_priority__ = 1000

    def __init__(self, *args, **kwargs):
        raise TypeError("Quantity objects are created by a Model (Model.input, Model.correlated, ...) or by "
                        "operations, never by hand")

    def __setattr__(self, name, value):
        raise AttributeError("Quantity objects are immutable")

    def __delattr__(self, name):
        raise AttributeError("Quantity objects are immutable")

    def __getstate__(self):
        return (self._m, self._v, self._s, self._a, self._z, self._beta, self._kappa, self._inp)

    def __setstate__(self, state):
        for k, v in zip(Quantity.__slots__, state):
            _set(self, k, v)

    # --- readings -----------------------------------------------------------------------------------------------
    @property
    def model(self) -> Model:
        return self._m

    @property
    def value(self) -> float:
        return self._v

    @property
    def gamma(self) -> float:
        return _sq(self._s)

    @property
    def std(self) -> float:
        """The square root of Γ, computed as a scaled norm, hence correct even where Γ itself over- or underflows.
        :class:`~errorcalculus.NonFiniteError` when √Γ exceeds the largest float (``summary`` at a smaller scale gives
        √(s·Γ))."""
        r = self._std_norm()
        if not _isfinite(r):
            raise NonFiniteError("the standard deviation is not finite (overflow): use summary(scale=...) at a smaller "
                                 "scale")
        return r

    def _std_norm(self) -> float:
        """√Γ as a scaled norm (inf where it exceeds the largest float)."""
        if not self._s:
            return 0.0
        M = max(abs(c) for c in self._s.values())
        return M * math.sqrt(math.fsum([(c / M) ** 2 for c in self._s.values()]))

    @property
    def bias(self) -> float:
        if self._a is None:
            raise FirstOrderError("a first-order model does not propagate biases: declare the model with order=2 "
                                  "to obtain A")
        return self._a

    @property
    def sharp(self) -> Mapping[str, float]:
        names = self._m._src_names
        return MappingProxyType({names[k]: c for k, c in sorted(self._s.items())})

    def summary(self, *, scale: float = 1.0) -> ErrorSummary:
        """The error at scale s = ε² (Bouleau's gauge): variance s·Γ, std √(s·Γ), bias s·A, value + s·A."""
        s = _finite_real(scale, "scale")
        if s < 0:
            raise InputError("scale must be non-negative")
        g = _sq_raw(self._s)
        if not s:
            var = s * g                              # ±0 (and the overflow refusal of an infinite Γ), as before
        elif self._s and not _ext.normal(g):        # Γ itself out of range: s·Γ formed with extended exponents
            var = _ext.xval(_ext.xmul(_ext.xf(s), _ext.xsq(self._s.values())))
        else:
            var = s * g
        b = None if self._a is None else s * self._a
        if not _isfinite(var) or (b is not None and not (_isfinite(b) and _isfinite(self._v + b))):
            raise NonFiniteError(f"summary at scale {s!r} overflows")
        sd = math.sqrt(s) * self._std_norm()   # scaled norm: no underflow of √(s·Γ), and equal to .std at s = 1
        if not _isfinite(sd) or 0.0 < self._std_norm() < 2.0**-1022:
            # the norm itself overflowed (σ beyond the range, s·Γ in it), or was rounded as a subnormal number before
            # s brought it back (σ = √3·2^-1074, s = 2^1000): √ of the extended s·Γ
            m_, k_ = _ext.xmul(_ext.xf(s), _ext.xsq(self._s.values()))
            if k_ % 2:
                m_, k_ = 2.0 * m_, k_ - 1
            sd = _ext.xval((math.sqrt(m_), k_ // 2))
        if self._a is None:
            return ErrorSummary(self._v, s, 1, var, sd, None, None, ())
        names = self._m._grp_names
        return ErrorSummary(self._v, s, 2, var, sd, b, self._v + b,
                            tuple(names[g] for g in sorted(self._z)))

    def __repr__(self) -> str:
        if self._a is None:
            return f"Quantity(value={self._v!r}, std={self._std_norm()!r})"
        return f"Quantity(value={self._v!r}, std={self._std_norm()!r}, bias={self._a!r})"

    def __str__(self) -> str:
        if self._a is None:
            return f"{self._v!r} ± {self._std_norm()!r}"
        return f"{self._v!r} ± {self._std_norm()!r} [bias {self._a!r}]"

    # --- arithmetic ---------------------------------------------------------------------------------------------
    def _delegate(self, ufunc, *operands):
        from ._array import apply_ufunc

        return apply_ufunc(ufunc, operands)

    def __add__(self, o):
        if isinstance(o, Quantity):
            return _linear(self, o, 1.0)
        if _is_number(o):
            return _shift(self, float(o))
        if _is_arraylike(o):
            return self._delegate(np.add, self, o)
        return NotImplemented

    def __radd__(self, o):
        if _is_number(o):
            return _shift(self, float(o))
        if _is_arraylike(o):
            return self._delegate(np.add, o, self)
        return NotImplemented

    def __sub__(self, o):
        if isinstance(o, Quantity):
            return _linear(self, o, -1.0)
        if _is_number(o):
            return _shift(self, -float(o))
        if _is_arraylike(o):
            return self._delegate(np.subtract, self, o)
        return NotImplemented

    def __rsub__(self, o):
        if _is_number(o):
            return _shift(_times(self, -1.0), float(o))
        if _is_arraylike(o):
            return self._delegate(np.subtract, o, self)
        return NotImplemented

    def __mul__(self, o):
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            f, fx, fy, fxx, fxy, fyy = _rules.mul(self._v, o._v)
            return _binary(self, o, f, fx, fy, fxx, fxy, fyy)
        if _is_number(o):
            return _times(self, float(o))
        if _is_arraylike(o):
            return self._delegate(np.multiply, self, o)
        return NotImplemented

    def __rmul__(self, o):
        if _is_number(o):
            return _times(self, float(o))
        if _is_arraylike(o):
            return self._delegate(np.multiply, o, self)
        return NotImplemented

    def __truediv__(self, o):
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            if o._v == 0.0:
                raise DomainError("division by a quantity of nominal value 0")
            with np.errstate(all="ignore"):
                d = _rules.div(self._v, o._v)
            if not _rules.div_ok(self._v, o._v):
                return _binary_slow(self, o, d[0], *_rules.div_ext(self._v, o._v))
            return _binary(self, o, *d)
        if _is_number(o):
            c = float(o)
            if c == 0.0:
                raise DomainError("division by zero")
            return _new_div_number(self, c)
        if _is_arraylike(o):
            return self._delegate(np.true_divide, self, o)
        return NotImplemented

    def __rtruediv__(self, o):
        if _is_number(o):
            if self._v == 0.0:
                raise DomainError("division by a quantity of nominal value 0")
            c = float(o)
            with np.errstate(all="ignore"):
                f, _, fy, _, _, fyy = _rules.div(c, self._v)
            if not _rules.div_ok(c, self._v):
                D = _rules.div_ext(c, self._v)
                return _unary_slow(self, f, D[1], D[4])
            return _unary(self, f, fy, fyy)
        if _is_arraylike(o):
            return self._delegate(np.true_divide, o, self)
        return NotImplemented

    def __pow__(self, o, mod=None):
        if mod is not None:
            raise UnsupportedOperationError("pow with a modulus is not supported on quantities")
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            if not self._v > 0.0:
                raise DomainError("x ** y with an exponent carrying errors requires x > 0")
            with np.errstate(all="ignore"):
                d = _rules.pow_qq(self._v, o._v)
            if not _rules.pow_qq_ok(self._v, o._v, d):
                D = _ext_or_none(_rules.pow_qq_ext, self._v, o._v, operands=(self, o))
                if D is not None:
                    return _binary_slow(self, o, d[0], *D)
            return _binary(self, o, *d)
        if _is_number(o):
            return _pow_number(self, float(o))
        if _is_arraylike(o):
            return self._delegate(np.power, self, o)
        return NotImplemented

    def __rpow__(self, o):
        if _is_number(o):
            b = float(o)
            if not b > 0.0 or not _isfinite(b):
                raise DomainError("b ** y with an exponent carrying errors requires b > 0")
            lb = math.log(b)
            with np.errstate(all="ignore"):
                f = np.power(b, self._v)
            if not _rules.rpow_ok(b, self._v, f):
                D = _ext_or_none(_rules.rpow_ext, b, self._v, operands=(self,))
                if D is not None:
                    return _unary_slow(self, f, *D)
            return _unary(self, f, f * lb, f * lb * lb)
        if _is_arraylike(o):
            return self._delegate(np.power, o, self)
        return NotImplemented

    def __neg__(self):
        return _times(self, -1.0)

    def __pos__(self):
        return self

    def __abs__(self):
        return _apply_unary("abs", self)

    # --- comparisons --------------------------------------------------------------------------------------------
    def __eq__(self, o):
        # Values are compared first, so that == never overflows; then the difference must
        # carry exactly zero error.
        if isinstance(o, Quantity):
            if o._m is not self._m or o._v != self._v:
                return False
            try:
                d = _linear(self, o, -1.0)
            except NonFiniteError:
                return False
        elif _is_number(o):
            c = float(o)
            if not _isfinite(c) or c != self._v:
                return False
            return _is_exact(self)
        elif _is_arraylike(o):
            return self._delegate(np.equal, self, o)
        else:
            return NotImplemented
        return _is_exact(d)

    def __ne__(self, o):
        r = self.__eq__(o)
        if r is NotImplemented:
            return r
        if isinstance(r, np.ndarray):
            return ~r
        return not r

    def _cmp_value(self, o, op):
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            return op(self._v, o._v)
        if _is_number(o):
            return op(self._v, float(o))
        if _is_arraylike(o):
            from ._array import QuantityArray

            other = o.values if isinstance(o, QuantityArray) else o
            if isinstance(o, QuantityArray) and o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            return op(self._v, other)
        return NotImplemented

    def __lt__(self, o):
        return self._cmp_value(o, lambda a, b: a < b)

    def __le__(self, o):
        return self._cmp_value(o, lambda a, b: a <= b)

    def __gt__(self, o):
        return self._cmp_value(o, lambda a, b: a > b)

    def __ge__(self, o):
        return self._cmp_value(o, lambda a, b: a >= b)

    def __bool__(self):
        return not (self._v == 0.0 and _is_exact(self))

    # --- refused conversions and non-differentiable operations --------------------------------------------------
    __float__ = _unsupported("float()")
    __int__ = _unsupported("int()")
    __index__ = _unsupported("index conversion")
    __complex__ = _unsupported("complex()")
    __round__ = _unsupported("round()")
    round = _unsupported("round()")  # np.round(q) calls q.round(...)
    __round__ = _unsupported("round()")
    __floor__ = _unsupported("floor()")
    __ceil__ = _unsupported("ceil()")
    __trunc__ = _unsupported("trunc()")
    __mod__ = _unsupported("%")
    __rmod__ = _unsupported("%")
    __floordiv__ = _unsupported("//")
    __rfloordiv__ = _unsupported("//")
    __divmod__ = _unsupported("divmod()")
    __rdivmod__ = _unsupported("divmod()")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        from ._array import array_ufunc

        return array_ufunc(ufunc, method, inputs, kwargs)


def _new_div_number(x: Quantity, c: float) -> Quantity:
    """x / c, c a non-zero number: exact, no curvature. The value is computed as x.value / c (not x.value·(1/c))."""
    m = x._m
    inv = 1.0 / c
    if not _ext.normal(inv):  # c beyond 2^1022 or subnormal: 1/c would lose digits or overflow; divide instead
        div = lambda d: {k: w for k, w in ((k, v / c) for k, v in d.items()) if w}  # noqa: E731
        s = div(x._s)
        if m._order == 1:
            return _new(m, x._v / c, s, None, _EMPTY, None, None)
        return _new(m, x._v / c, s, x._a / c if x._a else 0.0, x._z, div(x._beta) if m._bb else None,
                    div(x._kappa) if m._bb else None)
    s = _scale(inv, x._s)
    if m._order == 1:
        return _new(m, x._v / c, s, None, _EMPTY, None, None)
    beta = kappa = None
    if m._bb:
        beta = _scale(inv, x._beta)
        kappa = _scale(inv, x._kappa)
    return _new(m, x._v / c, s, inv * x._a if x._a else 0.0, x._z, beta, kappa)


# ======================================================================================================================
# Error summary
# ======================================================================================================================
@dataclass(frozen=True)
class ErrorSummary:
    """The error of a quantity at a given scale s = ε² (a record, not a computation).

    ``variance`` = s·Γ, ``std`` = √(s·Γ), ``bias`` = s·A and ``corrected_value`` = value + s·A (the "mean" of soerp
    and R propagate); ``bias`` and ``corrected_value`` are ``None`` at order 1. ``assumed_zero_bias`` lists
    the groups on which the quantity depends and whose bias was assumed to be zero.
    """

    value: float
    scale: float
    order: int
    variance: float
    std: float
    bias: float | None
    corrected_value: float | None
    assumed_zero_bias: tuple

    def __str__(self) -> str:
        text = f"{self.value!r} ± {self.std!r}"
        if self.scale != 1.0:
            text += f" (scale {self.scale!r})"
        if self.bias is not None:
            text += f" [bias {self.bias!r}, corrected value {self.corrected_value!r}]"
        if self.assumed_zero_bias:
            text += f" (bias assumed zero for: {', '.join(self.assumed_zero_bias)})"
        return text


# ======================================================================================================================
# Readings
# ======================================================================================================================
def gamma(f, g=None):
    """Γ[f] (``g`` omitted) or Γ[f, g]: the error variance, or error covariance, at gauge 1.

    Numbers are exact (Γ = 0). Quantity arrays are read element by element.
    """
    from ._array import QuantityArray, elementwise_gamma

    if isinstance(f, QuantityArray) or isinstance(g, QuantityArray):
        return elementwise_gamma(f, g)
    if g is None:
        if isinstance(f, Quantity):
            return _sq(f._s)
        if _is_number(f):
            return 0.0
        raise InputError("gamma expects quantities or numbers")
    if isinstance(f, Quantity) and isinstance(g, Quantity):
        if f._m is not g._m:
            raise ModelMismatchError("these quantities belong to two different models")
        return _dot(f._s, g._s)
    for q in (f, g):
        if not (isinstance(q, Quantity) or _is_number(q)):
            raise InputError("gamma expects quantities or numbers")
    return 0.0


def gamma_via_bias(f, g=None) -> float:
    """A[f·g] − f·A[g] − g·A[f], which is Γ[f, g] by the product rule (second order only).

    This exposes the identity Γ(F, G) = L(FG) − F L(G) − G L(F) (the carré du champ formula); with
    ``g=None``, Γ[f] = A[f²] − 2 f A[f].
    """
    if g is None:
        g = f
    for q in (f, g):
        if isinstance(q, Quantity):
            if q._m._order == 1:
                raise FirstOrderError("gamma_via_bias uses the bias operator A, which a first-order model does not "
                                      "propagate: declare the model with order=2")
        elif not _is_number(q):
            raise InputError("gamma_via_bias expects scalar quantities or numbers")
    if not isinstance(f, Quantity) and not isinstance(g, Quantity):
        return 0.0
    p = f * g
    fv, fa = (f._v, f._a) if isinstance(f, Quantity) else (float(f), 0.0)
    gv, ga = (g._v, g._a) if isinstance(g, Quantity) else (float(g), 0.0)
    t1, t2 = fv * ga, gv * fa
    r = p._a - t1 - t2
    if _isfinite(r) and _ext.regular(t1) and _ext.regular(t2):
        return r
    # a product beyond the range (f A[g] = −2^1200 and g A[f] = 2^1200 cancel): the three terms with their exponents,
    # summed exactly
    r = _ext.xval(_ext.xsum([_ext.xf(p._a), _ext.xprod(_ext.xf(-fv), _ext.xf(ga)), _ext.xprod(_ext.xf(-gv), _ext.xf(fa))]))
    if not _isfinite(r):
        raise NonFiniteError("gamma_via_bias is not finite (overflow)")
    return r


def _collect(seq) -> tuple[Model | None, list]:
    from ._array import QuantityArray

    if isinstance(seq, QuantityArray):
        seq = seq._tolist_flat()
    items = list(seq)
    model = None
    sharps = []
    for q in items:
        if isinstance(q, Quantity):
            if model is None:
                model = q._m
            elif q._m is not model:
                raise ModelMismatchError("these quantities belong to two different models")
            sharps.append(q._s)
        elif _is_number(q):
            sharps.append({})
        else:
            raise InputError("expected a sequence of quantities (or numbers)")
    return model, sharps


def _sharp_matrix(sharps: list) -> np.ndarray:
    support = sorted(set().union(*sharps)) if sharps else []
    col = {k: j for j, k in enumerate(support)}
    S = np.zeros((len(sharps), len(support)))
    for i, s in enumerate(sharps):
        for k, c in s.items():
            S[i, col[k]] = c
    return S


def covariance_matrix(seq) -> np.ndarray:
    """Matrix of Γ[q_i, q_j] (the covariance of the errors), symmetrised explicitly."""
    _, sharps = _collect(seq)
    S = _sharp_matrix(sharps)
    with np.errstate(all="ignore"):
        M = S @ S.T
        M = 0.5 * (M + M.T)
    if not np.all(np.isfinite(M)):
        raise NonFiniteError("the covariance matrix is not finite (overflow)")
    return _exact_small_entries(M, S, sharps)


def _rows_as_sharps(S: np.ndarray) -> list:
    """The rows of a dense matrix of sharps as sparse sharps (column index → coefficient), for ``_exact_small_entries``."""
    return [{int(j): float(row[j]) for j in np.flatnonzero(row)} for row in S]


def _exact_small_entries(M: np.ndarray, S: np.ndarray, sharps: list) -> np.ndarray:
    """Γ[q_i, q_j] recomputed exactly (module _ext) where it is below k·2^-1000 (k sources) while the sharps have
    entries below 2^-511, whose products can have underflowed (a normal sum of subnormal products)."""
    if S.size == 0:
        return M
    a = np.abs(S)
    if not np.any((a > 0.0) & (a < _HALF_TINY)):
        return M
    small = np.argwhere(np.abs(M) < S.shape[1] * _SMALL_SUM)
    if small.size == 0:
        return M
    M = np.array(M)
    for i, j in small:
        if i <= j:
            M[i, j] = M[j, i] = _ext.xval(_ext.xdot(sharps[i], sharps[j]))
    return M


def correlation_matrix(seq) -> np.ndarray:
    """Matrix of correlations of the errors. A quantity without error gives nan on its row (NumPy RuntimeWarning)."""
    _, sharps = _collect(seq)
    S = _sharp_matrix(sharps)
    with np.errstate(all="ignore"):
        C = S @ S.T
        C = 0.5 * (C + C.T)
    d = np.sqrt(np.diag(C))
    nz = np.any(S != 0.0, axis=1)
    aS = np.abs(S)
    small = float(np.min(aS, where=aS != 0.0, initial=np.inf))
    if np.any(nz & ~((d >= 2.0**-480) & (d <= 2.0**480))) or small < 2.0**-480:
        # errors whose Γ, a product d_i d_j, or a product of two sharps S_ik S_jk (a cross term of the covariance,
        # which can underflow while the correlation is normal) leaves the normal range: the rows of the sharps are
        # normalised first (scaled norms, as for std), which gives the same correlations without any intermediate
        # out of range
        M = np.max(np.abs(S), axis=1, keepdims=True)
        Sn = S / np.where(M > 0, M, 1.0)
        Sn = Sn / np.where(nz, np.sqrt(np.sum(Sn * Sn, axis=1)), 1.0)[:, None]
        R = Sn @ Sn.T
        R = 0.5 * (R + R.T)
        R = _exact_small_entries(R, Sn, _rows_as_sharps(Sn))   # a normal sum of products that underflowed one by one
        R[~nz, :] = np.nan
        R[:, ~nz] = np.nan
    else:
        if not np.all(np.isfinite(C)):
            raise NonFiniteError("the covariance matrix is not finite (overflow)")
        R = _exact_small_entries(C, S, sharps) / np.outer(d, d)
    idx = np.flatnonzero(nz)
    R[idx, idx] = 1.0
    return R


def contributions(q, *, by: Literal["group", "source"] = "group",
                  kind: Literal["variance", "bias"] = "variance") -> dict:
    """Breakdown of Γ[q] (``kind="variance"``) or of A[q] (``kind="bias"``) by group or by source.

    Variance: by source s, (q♯_s)²; by group g, Σ_{s∈g} (q♯_s)² = ∇Fᵀ C_g ∇F. The sum is Γ[q]. The split by group
    does not depend on the factorisation of a correlated group; the split by source does.

    Bias (second order, ``bias_breakdown=True``): the keys ``"<group>:bias"`` carry the input-bias terms β_g, the
    other keys (``"<group>"`` by group, the source names by source) the curvature terms κ. The sum is A[q].
    """
    from ._array import QuantityArray, elementwise_contributions

    if by not in ("group", "source"):
        raise InputError("by must be 'group' or 'source'")
    if kind not in ("variance", "bias"):
        raise InputError("kind must be 'variance' or 'bias'")
    if isinstance(q, QuantityArray):
        return elementwise_contributions(q, by=by, kind=kind)
    if _is_number(q):
        return {}
    if not isinstance(q, Quantity):
        raise InputError("contributions expects a quantity")
    m = q._m
    if kind == "bias":
        if m._order == 1:
            raise FirstOrderError("a first-order model does not propagate biases: declare the model with order=2")
        if not m._bb:
            raise NotTrackedError("the bias breakdown is tracked only in a model built with bias_breakdown=True")
        out = _bias_breakdown(m, q._beta, q._kappa, by)
    else:
        out = _variance_breakdown(m, q._s, by)
    if not all(math.isfinite(v) for v in out.values()):
        raise NonFiniteError(f"a contribution to the {kind} is not finite (overflow)")
    return out


def _variance_breakdown(m: Model, s: dict, by: str) -> dict:
    if by == "source":
        return {m._src_names[k]: c * c for k, c in sorted(s.items())}
    per: dict[int, list] = {}
    for k, c in s.items():
        per.setdefault(m._src_group[k], []).append(c)
    out = {}
    for g, cs in sorted(per.items()):
        try:
            r = math.fsum(c * c for c in cs)
        except OverflowError:               # the partial sums leave the range: the sum itself does (squares)
            r = math.inf
        if _lost_squares(r, cs):            # a normal sum of squares that underflowed one by one
            r = _ext.xval(_ext.xsq(cs))
        out[m._grp_names[g]] = r
    return out


def _fsum_ext(v: list) -> float:
    """math.fsum, or the exact sum where its partial sums leave the range (the sum itself may not)."""
    try:
        return math.fsum(v)
    except OverflowError:
        return _ext.xval(_ext.xsum([_ext.xf(c) for c in v]))


def _bias_breakdown(m: Model, beta: dict, kappa: dict, by: str) -> dict:
    out = {f"{m._grp_names[g]}:bias": c for g, c in sorted(beta.items())}
    if by == "source":
        out.update({m._src_names[k]: c for k, c in sorted(kappa.items())})
        return out
    per: dict[int, list] = {}
    for k, c in kappa.items():
        per.setdefault(m._src_group[k], []).append(c)
    out.update({m._grp_names[g]: _fsum_ext(v) for g, v in sorted(per.items())})
    return out
