"""Complex quantities (private; the public names live in ``calculus``).

A complex quantity F = U + iV is a pair of real quantities U and V of the same model, which may share their sources.
The model stays real: Γ is extended by complex bilinearity and A by complex linearity, so that

    A[F] = A[U] + i A[V],
    G = Γ(F, F̄) = Γ[U] + Γ[V] ≥ 0                       (the hermitian variance),
    P = Γ(F, F) = Γ[U] − Γ[V] + 2i Γ[U, V]               (the pseudo-variance),
    real covariance of (U, V) = ½ [[G + Re P, Im P], [Im P, G − Re P]],

and |P| ≤ G (the positivity of Γ). Every reading is computed from the real engine, so that Γ and A of a complex
quantity are those of the real map x ↦ (U, V).
"""

from __future__ import annotations

import cmath
import math
import numbers
import sys
from dataclasses import dataclass

import numpy as np

from . import _ext, _real
from ._core import (
    _EMPTY,
    ErrorSummary,
    Model,
    Quantity,
    _apply_binary,
    _binary,
    _check_name,
    _const,
    _finite_real,
    _is_number,
    _new,
    _new_input,
    _std_arg,
    _times,
)
from .errors import (
    CovarianceError,
    DomainError,
    FirstOrderError,
    InputError,
    MissingBiasError,
    ModelMismatchError,
    NonFiniteError,
    UncertifiedError,
    UnsupportedOperationError,
)

_set = object.__setattr__
_isfinite = math.isfinite
_EPS = 2.0 ** -52
_TOL = 4.0 * _EPS            # tolerance of |p| ≤ G, relative to G (rounding of a declaration made from readings)

_AMBIGUOUS = ("{what} is ambiguous for a complex quantity: use hermitian_gamma (Γ(F, F̄)), pseudo_gamma (Γ(F, F)) or "
              "real_cov() (the covariance of the real and imaginary parts)")


def _ambiguous(what: str) -> UnsupportedOperationError:
    return UnsupportedOperationError(_AMBIGUOUS.format(what=what))


def _refused(what: str):
    def method(self, *args, **kwargs):
        raise UnsupportedOperationError(f"{what} is not supported for complex quantities: read .value for the nominal "
                                        "value, .real and .imag for the two real quantities")
    method.__name__ = what
    return method



# ======================================================================================================================
# Bilinear readings: Σ w·a_k·b_k over the common support, rounded once
# ======================================================================================================================
def _form(parts) -> float:
    """Σ over ``parts`` = [(w, da, db), ...] (w = ±1 or ±2) of w·<da, db>.

    As the real engine (``_dot``): one ``math.fsum`` of the rounded products, so that a reading of a part equals the
    real reading bit for bit. Where a product or a partial sum leaves the range, the same sum is computed again
    exactly, on integers, and rounded once (to the float nearest, subnormals included): the terms are the same rounded
    products (a product beyond the largest float is its 53-bit rounding with an unbounded exponent), so the two ways
    agree wherever both exist. A reading that is finite (Γ[U] − Γ[V] with Γ[U] = Γ[V] beyond the largest float) is
    returned; one that is not raises :class:`NonFiniteError`."""
    terms = []
    for w, da, db in parts:
        a, b = (da, db) if len(da) <= len(db) else (db, da)
        terms += [w * (v * b[k]) for k, v in a.items() if k in b]
    try:
        r = math.fsum(terms)
        if _isfinite(r):
            return r
    except (OverflowError, ValueError):
        pass
    exact = []
    for w, da, db in parts:
        a, b = (da, db) if len(da) <= len(db) else (db, da)
        for k, v in a.items():
            if k in b:
                p = v * b[k]
                if _isfinite(p):
                    if p:
                        n, e = _ext._int53(p, 0)
                        exact.append((w * n, e))
                else:                                   # the product rounded to 53 bits, its exponent unbounded
                    mm, e = _ext.xmul(_ext.xf(v), _ext.xf(b[k]))
                    if mm:
                        n, e2 = _ext._int53(mm, e)
                        exact.append((w * n, e2))
    exact = [(n, e) for n, e in exact if n]
    if not exact:
        return 0.0
    lo = min(e for _, e in exact)
    r = _ext.xval(_ext.xdiv(sum(n << (e - lo) for n, e in exact), 1, lo))   # rounded once, subnormals included
    if not _isfinite(r):
        raise NonFiniteError("Γ is not finite (overflow)")
    return r


def _hermitian(u: dict, v: dict, x: dict, y: dict) -> complex:
    """Γ(U + iV, conj(X + iY)) = Γ[U, X] + Γ[V, Y] + i(Γ[V, X] − Γ[U, Y]), each part rounded once."""
    return complex(_form([(1, u, x), (1, v, y)]), _form([(1, v, x), (-1, u, y)]))


def _pseudo(u: dict, v: dict, x: dict, y: dict) -> complex:
    """Γ(U + iV, X + iY) = Γ[U, X] − Γ[V, Y] + i(Γ[U, Y] + Γ[V, X]), each part rounded once."""
    return complex(_form([(1, u, x), (-1, v, y)]), _form([(1, u, y), (1, v, x)]))


# ======================================================================================================================
# The class
# ======================================================================================================================
class ComplexQuantity:
    """A scalar complex quantity F = U + iV with errors: two real quantities of the same model (``.real``, ``.imag``),
    which may share their sources.

    Created by :func:`complex_quantity` or :meth:`Model.complex_input`, never by hand; immutable. ``gamma``, ``std``
    and ``sharp`` are ambiguous for a complex quantity and refused (:class:`UnsupportedOperationError`), as are the
    conversions to a number and the order comparisons.

    Attributes
    ----------
    value : complex
        The nominal value, assembled from the two parts (a signed zero is kept).
    real, imag : Quantity
        U and V.
    bias : complex
        A[F] = A[U] + i A[V] (second order only; :class:`FirstOrderError` at order 1).
    hermitian_gamma : float
        G = Γ(F, F̄) = Γ[U] + Γ[V].
    pseudo_gamma : complex
        P = Γ(F, F) = Γ[U] − Γ[V] + 2i Γ[U, V], with abs(P) ≤ G.
    """

    __slots__ = ("_u", "_v")
    __hash__ = None
    __array_priority__ = 1001
    _ec_complex = True

    def __init__(self, *args, **kwargs):
        raise TypeError("ComplexQuantity objects are created by complex_quantity or Model.complex_input, never by hand")

    def __setattr__(self, name, value):
        raise AttributeError("ComplexQuantity objects are immutable")

    def __delattr__(self, name):
        raise AttributeError("ComplexQuantity objects are immutable")

    def __getstate__(self):
        return (self._u, self._v)

    def __setstate__(self, state):
        _set(self, "_u", state[0])
        _set(self, "_v", state[1])

    # --- readings -----------------------------------------------------------------------------------------------
    @property
    def model(self) -> Model:
        return self._u._m

    @property
    def real(self) -> Quantity:
        return self._u

    @property
    def imag(self) -> Quantity:
        return self._v

    @property
    def value(self) -> complex:
        return complex(self._u._v, self._v._v)

    @property
    def bias(self) -> complex:
        if self._u._a is None:
            raise FirstOrderError("a first-order model does not propagate biases: declare the model with order=2 "
                                  "to obtain A")
        return complex(self._u._a, self._v._a)

    @property
    def hermitian_gamma(self) -> float:
        u, v = self._u._s, self._v._s
        return _form([(1, u, u), (1, v, v)])

    @property
    def pseudo_gamma(self) -> complex:
        u, v = self._u._s, self._v._s
        return complex(_form([(1, u, u), (-1, v, v)]), _form([(2, u, v)]))

    def real_cov(self) -> np.ndarray:
        """The 2 × 2 covariance of the errors of (U, V): [[Γ[U], Γ[U, V]], [Γ[U, V], Γ[V]]]."""
        u, v = self._u._s, self._v._s
        c = _form([(1, u, v)])
        return np.array([[_form([(1, u, u)]), c], [c, _form([(1, v, v)])]])

    @property
    def gamma(self):
        """Refused, as ambiguous for a complex quantity."""
        raise _ambiguous("gamma")

    @property
    def std(self):
        """Refused, as ambiguous for a complex quantity."""
        raise _ambiguous("std")

    @property
    def sharp(self):
        """Refused, as ambiguous for a complex quantity (``.real.sharp`` and ``.imag.sharp`` are the sharps of U and V)."""
        raise _ambiguous("sharp")

    def cov(self, *args, **kwargs):
        raise _ambiguous("cov")

    def __repr__(self) -> str:
        return f"ComplexQuantity(real={self._u!r}, imag={self._v!r})"

    def __str__(self) -> str:
        return f"({self._u}) + i({self._v})"

    def summary(self, *, scale: float = 1.0) -> "ComplexErrorSummary":
        """The error at scale s = ε² (Bouleau's gauge): s·G, s·P (with its modulus and its phase), s·A and the corrected
        value F + s·A, the summaries of the two parts (each with its own checks, DegenerateFirstOrderWarning included)
        and the groups whose bias was assumed to be zero. See :class:`ComplexErrorSummary`."""
        return _summary(self, scale)

    # --- equality: the propagated data (value, sharp, bias) of each part ----------------------------------------
    def __eq__(self, o):
        return equal(self, o)

    def __ne__(self, o):
        r = equal(self, o)
        return r if r is NotImplemented else not r

    # --- refused: order comparisons, conversions ----------------------------------------------------------------
    __lt__ = _refused("an order comparison (<)")
    __le__ = _refused("an order comparison (<=)")
    __gt__ = _refused("an order comparison (>)")
    __ge__ = _refused("an order comparison (>=)")
    __bool__ = _refused("bool()")
    __float__ = _refused("float()")
    __int__ = _refused("int()")
    __index__ = _refused("index conversion")
    __complex__ = _refused("complex()")
    __round__ = _refused("round()")
    __array__ = _refused("conversion to a NumPy array")

    # --- arithmetic: each part computed by the real engine ------------------------------------------------------
    def __add__(self, o):
        return arith("add", self, o)

    def __radd__(self, o):
        return arith("add", o, self)

    def __sub__(self, o):
        return arith("sub", self, o)

    def __rsub__(self, o):
        return arith("sub", o, self)

    def __mul__(self, o):
        return arith("mul", self, o)

    def __rmul__(self, o):
        return arith("mul", o, self)

    def __truediv__(self, o):
        return arith("div", self, o)

    def __rtruediv__(self, o):
        return arith("div", o, self)

    def __pow__(self, o, mod=None):
        if mod is not None:
            raise UnsupportedOperationError("pow with a modulus is not supported on quantities")
        return arith("pow", self, o)

    def __rpow__(self, o):
        return arith("pow", o, self)

    def __neg__(self):
        return _pair(-self._u, -self._v)

    def __pos__(self):
        return self

    def __abs__(self) -> Quantity:
        """|F| = hypot(U, V), a real quantity, computed by the real engine (with its rules at the origin)."""
        return _apply_binary("hypot", self._u, self._v)

    def conjugate(self) -> "ComplexQuantity":
        """F̄ = U − iV (G and the sign of a zero imaginary part change: P and A are conjugated)."""
        return _pair(self._u, -self._v)

    def __matmul__(self, o):
        raise _array_refusal()

    __rmatmul__ = __matmul__
    __floordiv__ = __rfloordiv__ = _refused("//")
    __mod__ = __rmod__ = _refused("%")
    __divmod__ = __rdivmod__ = _refused("divmod()")
    def __format__(self, spec: str) -> str:
        if spec:
            raise UnsupportedOperationError("format() with a format specification is not supported for complex "
                                            "quantities: format .value, or .real and .imag")
        return str(self)

    __lshift__ = __rlshift__ = __rshift__ = __rrshift__ = _refused("a shift")
    __and__ = __rand__ = __or__ = __ror__ = __xor__ = __rxor__ = _refused("a bitwise operator")
    __invert__ = _refused("~")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__":
            raise UnsupportedOperationError(f"{ufunc.__name__}.{method} is not supported on quantities with errors")
        if kwargs:
            raise UnsupportedOperationError(f"keyword arguments of {ufunc.__name__} ({', '.join(kwargs)}) are not "
                                            "supported on quantities with errors")
        if any(_is_array(o) for o in inputs):
            raise _array_refusal()
        return apply_ufunc_scalar(ufunc, inputs)


def _same(a: Quantity, b: Quantity) -> bool:
    """The same propagated data: value, sharp (coefficient by coefficient) and bias; no subtraction."""
    return a._v == b._v and a._s == b._s and a._a == b._a


def _pair(u: Quantity, v: Quantity) -> ComplexQuantity:
    q = object.__new__(ComplexQuantity)
    _set(q, "_u", u)
    _set(q, "_v", v)
    return q


# ======================================================================================================================
# Arithmetic
# ======================================================================================================================
# A part is a Quantity or a float (a number); the imaginary part of a real operand is None (absent). Every operation on
# parts is an operation of the real engine (or of floats), so that Γ and A of a result are those of the real map
# x ↦ (U, V) (G64). A real operand is not promoted to a complex number with a +0 imaginary part (the rule of C99,
# Annex G): x·F = xU + i xV, F + r = (U + r) + iV, r − F = (r − U) − iV. Between two complex operands, the formulas
# of Python's complex arithmetic, in its order: (a + ib)(c + id) = (ac − bd) + i(ad + bc).
def _array_refusal() -> UnsupportedOperationError:
    return UnsupportedOperationError("arrays of complex quantities are not supported in this version: operate on the "
                                     "complex quantities one by one")


def _is_array(o) -> bool:
    from ._array import QuantityArray

    return isinstance(o, QuantityArray) or (isinstance(o, np.ndarray) and o.ndim > 0)


def _complex_scalar(o) -> bool:
    """A complex number (Python, NumPy, a 0-d array of complex kind) or a complex quantity."""
    return (isinstance(o, (complex, np.complexfloating, ComplexQuantity))
            or (isinstance(o, np.ndarray) and o.ndim == 0 and o.dtype.kind == "c"))


def _operand(o):
    """(re, im, model) of a scalar operand: a complex quantity (two Quantity), a real quantity (im None), a real number
    (a float, im None, as the real engine converts it), a complex number (two floats); None for anything else."""
    if isinstance(o, ComplexQuantity):
        return o._u, o._v, o._u._m
    if isinstance(o, Quantity):
        return o, None, o._m
    if _is_number(o):
        return float(o), None, None
    if isinstance(o, (complex, np.complexfloating)) or (isinstance(o, np.ndarray) and o.ndim == 0
                                                       and o.dtype.kind == "c"):
        c = complex(o[()] if isinstance(o, np.ndarray) else o)
        return c.real, c.imag, None
    return None


def _model(pa, pb) -> Model:
    """The model of two operands (at least one quantity): certified first, then two models (B15)."""
    ms = [p[2] for p in (pa, pb) if p[2] is not None]
    for m in ms:
        if m._cert:
            raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; "
                                   "declare the model without certified=True")
    if len(ms) == 2 and ms[0] is not ms[1]:
        raise ModelMismatchError("these quantities belong to two different models")
    return ms[0]


def _is_const(q) -> bool:
    """A quantity that depends on no source of error (E1): an empty sharp, no bias, no dependency."""
    return not q._d and not q._s and not q._a


def _prod(p, q):
    """p·q for two parts. A constant factor (a number, or a quantity that depends on no source) multiplies as a
    number: 0·x is the constant 0 (not a quantity that depends on x), as in the real engine for a number; the
    groups of an assumed zero bias that the constant carries are kept."""
    pq, qq = isinstance(p, Quantity), isinstance(q, Quantity)
    if not pq and not qq:
        return p * q
    if pq and qq:
        if _is_const(q):
            return _with_groups(_times(p, q._v), q)
        if _is_const(p):
            return _with_groups(_times(q, p._v), p)
        return p * q
    return _times(p, q) if pq else _times(q, p)


def _with_groups(r: Quantity, c: Quantity) -> Quantity:
    if c._z and r._a is not None and not c._z <= r._z:
        _set(r, "_z", r._z | c._z)             # r is new (_times creates it)
    return r


def _neg(p):
    return -p


def _part(m: Model, p) -> Quantity:
    """A part as a Quantity: a number becomes an exact constant (its sign of zero kept)."""
    return p if isinstance(p, Quantity) else _const(m, float(p), _EMPTY)


def _value(p) -> float:
    return p._v if isinstance(p, Quantity) else p


def _mul_parts(ar, ai, br, bi):
    if ai is None:
        return _prod(ar, br), (None if bi is None else _prod(ar, bi))
    if bi is None:
        return _prod(ar, br), _prod(ai, br)
    return _prod(ar, br) - _prod(ai, bi), _prod(ar, bi) + _prod(ai, br)


# --- division --------------------------------------------------------------------------------------------------------
_OV = sys.float_info.max
_BE = 2.0 ** 105                       # 2/ε², ε = 2^-52
_SMALL = 2.0 ** -969                   # 2·(the smallest normal float)/ε


def _compreal(a: float, b: float, c: float, d: float, r: float, t: float) -> float:
    if r != 0.0:
        br = b * r
        if br != 0.0:
            return (a + br) * t
        return a * t + (b * t) * r
    return (a + d * (b / c)) * t


def _smith(a: float, b: float, c: float, d: float):
    r = d / c
    t = 1.0 / (c + d * r)
    return _compreal(a, b, c, d, r, t), _compreal(b, -a, c, d, r, t)


def _cdiv(a: float, b: float, c: float, d: float) -> complex:
    """(a + ib)/(c + id), c + id ≠ 0: the robust division of Baudin and Smith (2012), Smith's method with a scaling
    of both operands by powers of two and an order of the operations that avoids the underflow of d/c
    ((0 + 10³⁰⁸i)/(10²⁰⁰ + 10⁻²⁰⁰i) = 10⁻²⁹² + 10¹⁰⁸i, where Smith's method alone gives a zero real part)."""
    ab, cd, s = max(abs(a), abs(b)), max(abs(c), abs(d)), 1.0
    if ab >= _OV / 2:
        a, b, s = a / 2, b / 2, s * 2
    if cd >= _OV / 2:
        c, d, s = c / 2, d / 2, s / 2
    if ab <= _SMALL:
        a, b, s = a * _BE, b * _BE, s / _BE
    if cd <= _SMALL:
        c, d, s = c * _BE, d * _BE, s * _BE
    if abs(d) <= abs(c):
        e, f = _smith(a, b, c, d)
    else:
        e, f = _smith(b, a, d, c)
        f = -f
    return complex(e * s, f * s)


def _scale(p, k: int):
    """p·2^k, exact for a power of two (but for an underflow), in steps that move the magnitude one way."""
    if not k:
        return p
    if not isinstance(p, Quantity):
        try:
            return math.ldexp(p, k)
        except OverflowError:
            return math.copysign(math.inf, p)
    while k:
        step = max(-1000, min(1000, k))
        p = _times(p, math.ldexp(1.0, step))
        k -= step
    return p


def _with_value(m: Model, p, v: float) -> Quantity:
    if not isinstance(p, Quantity):
        return _const(m, v, _EMPTY)
    return _new(m, v, p._s, p._a, p._z, p._beta, p._kappa, d=p._d)


def _inverse(m: Model, x, y):
    """1/(x + iy) as two parts, for |x + iy| in [1/2, √2) (the caller scales): a holomorphic function of the two
    parts, by the binary rule of the real engine (φ = 1/z, φ′ = −φ², φ″ = 2φ³)."""
    w = _cdiv(1.0, 0.0, _value(x), _value(y))
    if not isinstance(x, Quantity) and not isinstance(y, Quantity):
        return w.real, w.imag
    return _holomorphic(_part(m, x), _part(m, y), w, -w * w, 2.0 * w * w * w)


def _holomorphic(x: Quantity, y: Quantity, f: complex, f1: complex, f2: complex):
    """The two parts of φ(x + iy), φ holomorphic, from φ, φ′, φ″ at the nominal value: ∂/∂x = φ′, ∂/∂y = iφ′,
    ∂²/∂x² = φ″, ∂²/∂x∂y = iφ″, ∂²/∂y² = −φ″ (the real engine's rule of two arguments, for each part)."""
    re = _binary(x, y, f.real, f1.real, -f1.imag, f2.real, -f2.imag, -f2.real)
    im = _binary(x, y, f.imag, f1.imag, f1.real, f2.imag, f2.real, -f2.imag)
    return re, im


def _is_zero_const(p) -> bool:
    """A part that is the constant 0: the number 0, or a quantity of value 0 that depends on no source."""
    return (not isinstance(p, Quantity) or _is_const(p)) and _value(p) == 0.0


def _quot(p, q):
    """p/q for a part p and a real divisor q (the real engine's division); a constant 0 over a quantity is the
    constant 0 (0/y is identically 0: the rule of ``_prod``), of the sign of the quotient of the values."""
    if isinstance(q, Quantity) and _is_zero_const(p):
        return _prod(p, 1.0 / q)
    return p / q


def _keep_groups(m: Model, r, c):
    """r as a part that keeps the groups of an assumed zero bias of the constant c (as ``_prod`` does)."""
    if isinstance(c, Quantity) and c._z:
        return _with_groups(_part(m, r), c)
    return r


def _divide(m: Model, ar, ai, br, bi):
    """(ar + i ai)/(br + i bi). A divisor of constant imaginary part 0: part by part (the real engine's division; the
    groups of an assumed zero bias of that 0 are kept). Otherwise the value is the robust division of the nominal
    values (``_cdiv``), and the jets are (F·2^-b)·(1/H′), H′ = H·2^-b of modulus in [1/2, √2): one power of two for
    both operands, so that F·2^-b lies at the scale of the quotient (halved once more, and doubled at the end, where
    a part of F·2^-b would reach the largest float). Within an operand, a term of a jet that lies more than 2^-1074
    below its leading term in the scaled frame is lost to an underflow."""
    fu, fv = _value(ar), (0.0 if ai is None else _value(ai))
    hx, hy = _value(br), _value(bi)
    if hx == 0.0 and hy == 0.0:
        raise DomainError("division by a complex number or quantity of nominal value 0")
    if _is_zero_const(bi):                          # Im(1/H) = -d/c² with d = ±0: a constant 0 of the sign of -d
        re = _quot(ar, br)
        im = _prod(ar, math.copysign(0.0, -_value(bi))) if ai is None else _quot(ai, br)
        return _keep_groups(m, re, bi), _keep_groups(m, im, bi)
    q = _cdiv(fu, fv, hx, hy)
    b = math.frexp(max(abs(hx), abs(hy)))[1]
    h = 1 if max(abs(fu), abs(fv)) >= math.ldexp(1.0, min(1023, 1022 + b)) else 0
    wr, wi = _inverse(m, _scale(br, -b), _scale(bi, -b))
    re, im = _mul_parts(_scale(ar, -b - h), None if ai is None else _scale(ai, -b - h), wr, wi)
    return _with_value(m, _scale(re, h), q.real), _with_value(m, _scale(im, h), q.imag)


# --- powers ----------------------------------------------------------------------------------------------------------
def _integer_exponent(e):
    """k for a constant exponent of integer value (int, an integral float, a complex number of zero imaginary part and
    integral real part, NumPy scalars); None for another constant number; ``False`` for anything else."""
    if isinstance(e, (bool, np.bool_, int, np.integer)):
        return int(e)
    if _is_number(e) or isinstance(e, (complex, np.complexfloating)) or (
            isinstance(e, np.ndarray) and e.ndim == 0 and e.dtype.kind == "c"):
        c = complex(e[()] if isinstance(e, np.ndarray) else e)
        if not (_isfinite(c.real) and _isfinite(c.imag)):
            raise DomainError("the exponent must be finite")
        if c.imag == 0.0 and c.real == math.floor(c.real):
            return int(c.real)
        return None
    return False


def _power(m: Model, base, k: int) -> ComplexQuantity:
    """base ** k, k an integer: iterated squaring (products of the real engine); for k < 0, the jets of (1/base)^|k|
    (the values of its intermediates lie between 1/base and the result), and the value of Python's complex power
    where it is finite and not zero; the constant 1 for k = 0 (also at 0); base itself for k = 1. A real base, or a
    base of constant imaginary part 0, gives the real engine's power, with a constant 0 imaginary part."""
    br, bi = base
    if bi is None:
        return _pair(br ** k, _const(m, 0.0, _EMPTY))
    if k == 0:
        z = br._z | bi._z if (br._z or bi._z) else _EMPTY
        return _pair(_const(m, 1.0, z, exact=True), _const(m, 0.0, z, exact=True))
    if k < 0 and br._v == 0.0 and bi._v == 0.0:
        raise DomainError(f"0 ** {k} is not defined (a complex quantity of nominal value 0 to a negative power)")
    try:
        z = complex(br._v, bi._v) ** k
        if not (_isfinite(z.real) and _isfinite(z.imag)) or (z.real == 0.0 and z.imag == 0.0):
            z = None
    except (OverflowError, ZeroDivisionError):
        z = None
    if _is_zero_const(bi):                                 # the real axis: the real engine's power
        im = _const(m, 0.0 if z is None else math.copysign(0.0, z.imag), _EMPTY)
        return _pair(_keep_groups(m, br ** k, bi), _keep_groups(m, im, bi))
    n = abs(k)
    r, p = None, ((br, bi) if k > 0 else _divide(m, 1.0, 0.0, br, bi))
    while True:
        if n & 1:
            r = p if r is None else _mul_parts(*r, *p)
        n >>= 1
        if not n:
            break
        p = _mul_parts(*p, *p)
    if k < 0 and z is not None:
        r = (_with_value(m, r[0], z.real), _with_value(m, r[1], z.imag))
    return _pair(_part(m, r[0]), _part(m, r[1]))


def _pow(pa, pb, a, b):
    m = _model(pa, pb)                                     # B15: certified first, then two models
    if not isinstance(a, (ComplexQuantity, Quantity)):
        raise UnsupportedOperationError("a power of a number to a quantity, one of them complex (exp(H log c)), is not "
                                        "supported in this version")
    if isinstance(b, (ComplexQuantity, Quantity)):
        raise UnsupportedOperationError("a power whose exponent is a quantity (exp(H log F)) is not supported for "
                                        "complex quantities in this version")
    k = _integer_exponent(b)
    if k is None:
        raise UnsupportedOperationError("a power of a complex quantity to a non-integer exponent (exp(c log F)) is not "
                                        "supported in this version; integer powers are")
    if k is False:
        return NotImplemented
    if k == 1 and pa[1] is not None:
        return a
    return _power(m, (pa[0], pa[1]), k)


def arith(op: str, a, b):
    """a op b for scalar operands, one of them complex (a complex quantity or a complex number) and one a quantity.
    ``NotImplemented`` for an operand that is not ours; an array is refused by name."""
    pa, pb = _operand(a), _operand(b)
    if pa is None or pb is None:
        if _is_array(a) or _is_array(b):
            raise _array_refusal()
        return NotImplemented
    if op == "pow":
        return _pow(pa, pb, a, b)
    m = _model(pa, pb)
    ar, ai, _ = pa
    br, bi, _ = pb
    for p in (ar, ai, br, bi):
        if p is not None and not isinstance(p, Quantity) and not _isfinite(p):
            raise NonFiniteError(f"an operand is not finite ({p!r})")
    if op == "add":
        re = ar + br
        im = bi if ai is None else (ai if bi is None else ai + bi)
    elif op == "sub":
        re = ar - br
        im = _neg(bi) if ai is None else (ai if bi is None else ai - bi)
    elif op == "mul":
        re, im = _mul_parts(ar, ai, br, bi)
    elif bi is None:                                       # by a real: part by part (the real engine's division)
        re, im = _quot(ar, br), _quot(ai, br)
    else:
        re, im = _divide(m, ar, ai, br, bi)
    return _pair(_part(m, re), _part(m, im))


def abs2(f):
    """The squared modulus U² + V² (U·U + V·V by the real engine): a real quantity, smooth everywhere, also at 0,
    where its bias is G.
    A real quantity x gives x·x; a number, its squared modulus; a real array, its elementwise square."""
    from ._array import QuantityArray

    if isinstance(f, ComplexQuantity):
        return _prod(f._u, f._u) + _prod(f._v, f._v)
    if isinstance(f, (Quantity, QuantityArray)):
        return _prod(f, f) if isinstance(f, Quantity) else f * f
    if _is_number(f):
        x = float(f)
        return x * x
    if isinstance(f, (complex, np.complexfloating)):
        c = complex(f)
        return c.real * c.real + c.imag * c.imag
    if isinstance(f, np.ndarray) and f.dtype.kind in "biufc" and f.dtype != object:
        return f.real * f.real + f.imag * f.imag if f.dtype.kind == "c" else f * f
    raise InputError("abs2 expects a quantity, a complex quantity, a number or an array of numbers")


# --- equality --------------------------------------------------------------------------------------------------------
def _same_part(p, q) -> bool:
    pq, qq = isinstance(p, Quantity), isinstance(q, Quantity)
    if pq and qq:
        return _same(p, q)
    if not pq and not qq:
        return _isfinite(p) and p == q
    x, c = (p, q) if pq else (q, p)
    return _isfinite(c) and x._v == c and not x._s and not x._a


def equal(a, b):
    """a == b, one of them complex: the propagated data (value, sharp, bias) of each part, compared case by case,
    without subtraction; False between two models; a real operand has an exact zero imaginary part."""
    pa, pb = _operand(a), _operand(b)
    if pa is None or pb is None:
        return NotImplemented
    if pa[2] is not None and pb[2] is not None and pa[2] is not pb[2]:
        return False
    return _same_part(pa[0], pb[0]) and _same_part(0.0 if pa[1] is None else pa[1], 0.0 if pb[1] is None else pb[1])


# --- NumPy functions -------------------------------------------------------------------------------------------------
_UFUNC_ARITH = {np.add: "add", np.subtract: "sub", np.multiply: "mul", np.true_divide: "div", np.power: "pow"}
_UFUNC_ORDER = (np.less, np.less_equal, np.greater, np.greater_equal)


def apply_ufunc_scalar(ufunc, operands):
    """A NumPy function of scalar operands, one of them complex: the arithmetic, the conjugate, the modulus, ==, !=."""
    name = ufunc.__name__
    if ufunc in _UFUNC_ARITH:
        r = arith(_UFUNC_ARITH[ufunc], *operands)
    elif ufunc in (np.equal, np.not_equal):
        r = equal(*operands)
        if r is not NotImplemented and ufunc is np.not_equal:
            r = not r
    elif ufunc in _UFUNC_ORDER:
        raise UnsupportedOperationError("an order comparison is not supported for complex quantities")
    elif len(operands) == 1 and isinstance(operands[0], ComplexQuantity):
        F = operands[0]
        if ufunc is np.negative:
            return -F
        if ufunc is np.positive:
            return F
        if ufunc is np.conjugate:
            return F.conjugate()
        if ufunc is np.absolute:
            return abs(F)
        if ufunc is np.square:
            return F ** 2
        if ufunc is np.reciprocal:
            return 1.0 / F
        r = None
    else:
        r = None
    if r is None or r is NotImplemented:
        raise UnsupportedOperationError(f"the NumPy function {name} is not supported for complex quantities in this "
                                        "version")
    return r


# --- summary ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ComplexErrorSummary:
    """The error of a complex quantity at a given scale s = ε² (a record, not a computation).

    ``hermitian_variance`` = s·G, ``pseudo_variance`` = s·P, with ``pseudo_modulus`` = abs(s·P) ≤ s·G and ``pseudo_phase``
    = arg(s·P) in (−π, π] (0 where s·P is 0, also for s = 0); ``bias`` = s·A and ``corrected_value`` = F + s·A (``None`` at order 1);
    ``real`` and ``imag`` are the summaries of the two parts (:class:`ErrorSummary`), at the same scale;
    ``assumed_zero_bias`` lists the groups on which the quantity depends and whose bias was assumed to be zero.
    """

    value: complex
    scale: float
    order: int
    hermitian_variance: float
    pseudo_variance: complex
    pseudo_modulus: float
    pseudo_phase: float
    bias: complex | None
    corrected_value: complex | None
    real: ErrorSummary
    imag: ErrorSummary
    assumed_zero_bias: tuple

    def __str__(self) -> str:
        text = (f"{self.value!r}: hermitian variance {self.hermitian_variance!r}, pseudo-variance "
                f"{self.pseudo_variance!r} (modulus {self.pseudo_modulus!r}, phase {self.pseudo_phase!r})")
        if self.scale != 1.0:
            text += f" (scale {self.scale!r})"
        if self.bias is not None:
            text += f" [bias {self.bias!r}, corrected value {self.corrected_value!r}]"
        if self.assumed_zero_bias:
            text += f" (bias assumed zero for: {', '.join(self.assumed_zero_bias)})"
        return text


def _scaled_form(parts, s: float) -> float:
    """s·Σ w·<da, db>: s times the reading (one more rounding), or, where the reading or the product leaves the range,
    the exact sum of the rounded products times s, rounded once."""
    try:
        r = _form(parts)
        v = s * r
        if _isfinite(v) and abs(v) >= 2.0 ** -1022:        # a zero or subnormal one: exactly, below
            return v
    except NonFiniteError:
        pass
    exact = []
    for w, da, db in parts:
        x, y = (da, db) if len(da) <= len(db) else (db, da)
        for k, c in x.items():
            if k in y:
                mm, e = _ext.xmul(_ext.xf(c), _ext.xf(y[k]))
                if mm:
                    n, e2 = _ext._int53(mm, e)
                    exact.append((w * n, e2))
    if not exact or s == 0.0:
        return 0.0 * s
    ns, es = _ext._int53(*math.frexp(s))
    lo = min(e for _, e in exact)
    r = _ext.xval(_ext.xdiv(sum(n << (e - lo) for n, e in exact) * ns, 1, lo + es))
    if not _isfinite(r):
        raise NonFiniteError(f"summary at scale {s!r} overflows")
    return r


def _summary(F: ComplexQuantity, scale) -> ComplexErrorSummary:
    s = _finite_real(scale, "scale")
    if s < 0:
        raise InputError("scale must be non-negative")
    re, im = F._u.summary(scale=s), F._v.summary(scale=s)
    u, v = F._u._s, F._v._s
    g = _scaled_form([(1, u, u), (1, v, v)], s)
    p = complex(_scaled_form([(1, u, u), (-1, v, v)], s) + 0.0, _scaled_form([(2, u, v)], s) + 0.0)
    mod = math.hypot(p.real, p.imag)
    if not _isfinite(mod):
        raise NonFiniteError(f"summary at scale {s!r} overflows")
    phase = math.atan2(p.imag, p.real)
    m = F._u._m
    if re.bias is None:
        return ComplexErrorSummary(F.value, s, 1, g, p, mod, phase, None, None, re, im, ())
    names = m._grp_names
    groups = tuple(names[k] for k in sorted(F._u._z | F._v._z))
    return ComplexErrorSummary(F.value, s, 2, g, p, mod, phase, complex(re.bias, im.bias),
                               complex(re.corrected_value, im.corrected_value), re, im, groups)


# ======================================================================================================================
# Construction
# ======================================================================================================================
def _real_number(o, what: str) -> float:
    """A real number (bool and complex refused), finite."""
    return _finite_real(o, what)


def complex_quantity(re, im) -> ComplexQuantity:
    """F = re + i·im, from two real quantities of the same model, or one real quantity and a real number.

    A number is an exact constant (its sign of zero is kept: ``complex_quantity(u, -0.0)`` lies on the lower side of the
    cut of ``log``). The two parts may share their sources. Refused: two numbers (:class:`InputError`), a complex
    argument (:class:`InputError`), two models (:class:`ModelMismatchError`), a certified model
    (:class:`UncertifiedError`).
    """
    from ._array import QuantityArray

    parts = (re, im)
    for p in parts:                                      # the priority of the refusals: certified first
        if isinstance(p, Quantity) and p._m._cert:
            raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; "
                                   "declare the model without certified=True")
    for p, what in zip(parts, ("re", "im")):
        if isinstance(p, (ComplexQuantity, complex, np.complexfloating)) or _real.has_complex(p):
            raise InputError(f"complex_quantity: {what} must be a real quantity or a real number, got a complex "
                             "number")
    qs = [p for p in parts if isinstance(p, Quantity)]
    if len(qs) == 2 and qs[0]._m is not qs[1]._m:
        raise ModelMismatchError("these quantities belong to two different models")
    for p in parts:
        if isinstance(p, QuantityArray) or (isinstance(p, np.ndarray) and p.ndim > 0):
            raise UnsupportedOperationError("complex_quantity: arrays of complex quantities are not supported in "
                                            "this version")
    if not qs:
        raise InputError("complex_quantity needs at least one real quantity (two numbers make a complex number)")
    m = qs[0]._m
    u, v = (p if isinstance(p, Quantity) else _const(m, _real_number(p, what), _EMPTY)
            for p, what in zip(parts, ("re", "im")))
    return _pair(u, v)


def _complex_number(o, what: str) -> complex:
    """A finite real or complex number (bool, quantities and arrays of more than one element refused)."""
    if isinstance(o, np.ndarray):
        if o.ndim != 0:
            raise InputError(f"{what} must be a number, not an array")
        o = o[()]
    if isinstance(o, (bool, np.bool_)) or not isinstance(o, (numbers.Number, np.number)):
        raise InputError(f"{what} must be a real or complex number, got {type(o).__name__}")
    try:
        c = complex(o) if isinstance(o, (complex, np.complexfloating)) else complex(float(o), 0.0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{what} must be a real or complex number") from exc
    if not (_isfinite(c.real) and _isfinite(c.imag)):
        raise InputError(f"{what} must be finite, got {c!r}")
    return c


def _ldexp(x: float, k: int) -> float:
    """x·2^k, inf on overflow (math.ldexp raises)."""
    try:
        return math.ldexp(x, k)
    except OverflowError:
        return math.copysign(math.inf, x)


def _spread(std, variance):
    """(scaled G, k): G = Gs·2^k with k even and Gs in [1/4, 1), or (0.0, 0) for G = 0. With ``std``, G = std² may
    exceed the largest float (as Γ of a real input of the same std): it is kept scaled."""
    if (std is None) == (variance is None):
        raise InputError("give exactly one of std= and variance=")
    if std is not None:
        s = _std_arg(std, None)
        if s == 0.0:
            return 0.0, 0
        mant, e = math.frexp(s)
        return mant * mant, 2 * e
    g = _finite_real(variance, "variance")
    if g < 0:
        raise InputError("variance must be non-negative")
    if g == 0.0:
        return 0.0, 0
    mant, e = math.frexp(g)
    if e % 2:
        return mant / 2.0, e + 1
    return mant, e


def _factor(gs: float, k: int, p: complex) -> list:
    """The columns (each a pair (c_U, c_V)) of a real factor L, 2 × r, of the covariance ½[[G + a, b], [b, G − a]]
    (G = gs·2^k, p = a + ib): L = [√λ₊ e₊, √λ₋ e₋], λ± = (G ± |p|)/2, e₊ = (cos φ/2, sin φ/2), e₋ = (−sin φ/2, cos φ/2),
    φ = arg p. Computed at the scale 2^-k (no overflow, no underflow of G ± |p|), the columns scaled by 2^(k/2) at
    the end; |p| ≤ G tested without squares, within 4ε relative (|p| is then brought back to G: rank 1)."""
    a, b = p.real, p.imag
    if gs == 0.0:
        if a or b:
            raise CovarianceError("the pseudo-variance must satisfy |pseudo_variance| ≤ variance (here variance = 0)")
        return []
    # |p| at the scale of G: hypot of the scaled parts (exact powers of two; a part far below G may underflow, which
    # changes |p| by less than the rounding of G)
    rs = math.hypot(_ldexp(a, -k), _ldexp(b, -k))
    if rs > gs:
        if not _isfinite(rs) or rs - gs > _TOL * gs:
            raise CovarianceError("the pseudo-variance must satisfy |pseudo_variance| ≤ variance (the covariance of "
                                  "the real and imaginary parts is then positive semidefinite); here |p| exceeds G by "
                                  f"{(rs - gs) / gs:.3g} relative (tolerance 4ε)")
        rs = gs
    lp, lm = 0.5 * (gs + rs), 0.5 * (gs - rs)
    if rs == 0.0:
        c, s = 1.0, 0.0
    else:
        # the direction e^{iφ/2} = √(p/|p|), p normalised by its own power of two (no loss for a p far below G)
        kp = math.frexp(max(abs(a), abs(b)))[1]
        pa, pb = math.ldexp(a, -kp), math.ldexp(b, -kp)
        w = cmath.sqrt(complex(pa, pb) / math.hypot(pa, pb))
        c, s = w.real, w.imag
    h = k // 2
    sc = [(math.sqrt(lam) * x, math.sqrt(lam) * y) for lam, (x, y) in ((lp, (c, s)), (lm, (-s, c))) if lam != 0.0]
    # verification at the scale 2^-k, before the columns are scaled back: G and p rebuilt from the factor
    g_back = math.fsum([x * x + y * y for x, y in sc])
    p_back = complex(math.fsum([x * x - y * y for x, y in sc]), 2.0 * math.fsum([x * y for x, y in sc]))
    pa_s, pb_s = _ldexp(a, -k), _ldexp(b, -k)
    if abs(g_back - gs) > 1e-14 * gs or abs(p_back - complex(pa_s, pb_s)) > 1e-14 * gs + _TOL * gs:
        raise CovarianceError("the factor of the complex input does not rebuild its variance and pseudo-variance "
                              "(internal check)")
    cols = []
    for x, y in sc:
        col = (_ldexp(x, h), _ldexp(y, h))       # subnormal coefficients are kept, as the std of a real input
        if not (col[0] or col[1]):
            raise CovarianceError("the factor of the complex input loses a direction (underflow below the smallest "
                                  "float): a requested rank cannot be kept")
        if not (_isfinite(col[0]) and _isfinite(col[1])):
            raise CovarianceError("the factor of the complex input is not finite (overflow)")
        cols.append(col)
    return cols


def complex_input(m: Model, value, *, std=None, variance=None, pseudo_variance, bias=None, name=None):
    """Declare a complex input: a group of two real components (``name.re``, ``name.im``), of rank r ≤ 2.

    The covariance of the errors of the real and imaginary parts is ½ [[G + Re p, Im p], [Im p, G − Re p]], with
    G = ``variance`` (or ``std``²) the hermitian variance and p = ``pseudo_variance`` (mandatory: 0 means isotropy at
    second order, not a circular law). The sources are the columns of a real factor 2 × r, built directly and scaled
    (r = 0 for G = 0; r = 1 when |p|, rounded by ``hypot``, reaches G: a direction of variance (G − |p|)/2 below that
    rounding, about ε·G, is not kept; r = 2 otherwise), named ``name[0]``, ``name[1]``. Refused (and nothing is
    registered): abs(p) > G beyond 4ε relative (:class:`CovarianceError`), non-finite numbers, a certified model, a bias
    at order 1.
    """
    if m._cert:
        raise UncertifiedError("certified mode: the sharps of a complex input come from a floating-point factor of its "
                               "covariance and are not certified; declare the model without certified=True")
    z = _complex_number(value, "value")
    gs, k = _spread(std, variance)
    p = _complex_number(pseudo_variance, "pseudo_variance")
    if m._order == 1:
        if bias is not None:
            raise FirstOrderError("a first-order model does not propagate biases; declare the model with order=2 to "
                                  "give an input a bias")
        bz, declared = None, False
    elif bias is None:
        if m._require_bias:
            raise MissingBiasError("this model was built with require_bias=True: declare bias= for every input")
        bz, declared = 0j, False
    else:
        bz, declared = _complex_number(bias, "bias"), True
    cols = _factor(gs, k, p)
    if name is None:
        i = 0
        while any(n in m._names for n in (f"z{i}", f"z{i}.re", f"z{i}.im", f"z{i}[0]", f"z{i}[1]")):
            i += 1
        gname = f"z{i}"
    else:
        gname = _check_name(name)
    inames = [f"{gname}.re", f"{gname}.im"]
    r = len(cols)
    snames = [f"{gname}[{j}]" for j in range(r)]
    m._reserve([gname, *snames, *inames])
    biases = (None, None) if bz is None else (bz.real, bz.imag)
    bb = m._bb
    if r == 0 and not (biases[0] or biases[1]):
        m._names.update([gname, *inames])
        u, v = (_new_input(m, val, {}, b, _EMPTY, {} if bb else None, {} if bb else None)
                for val, b in zip((z.real, z.imag), biases))
    else:
        L = np.array([[col[0] for col in cols], [col[1] for col in cols]]).reshape(2, r)
        assumed = m._order == 2 and not declared and r > 0
        gid, ids = m._add_group(gname, L, snames, assumed=assumed)
        m._names.update(inames)
        parts = []
        for i, (val, b) in enumerate(zip((z.real, z.imag), biases)):
            s = {ids[j]: float(L[i, j]) for j in range(r) if L[i, j] != 0.0}
            zz = frozenset((gid,)) if (assumed and s) else _EMPTY
            beta = ({gid: b} if b else {}) if bb else None
            parts.append(_new_input(m, val, s, b, zz, beta, {} if bb else None))
        u, v = parts
    m._inputs.extend((u, v))
    return _pair(u, v)


# ======================================================================================================================
# Readings of the module
# ======================================================================================================================
def _parts(o, m_box: list):
    """(U sharp, V sharp, is complex) of a quantity, a complex quantity or a number; the model checked."""
    if isinstance(o, ComplexQuantity):
        m = o._u._m
        u, v, cx = o._u._s, o._v._s, True
    elif isinstance(o, Quantity):
        m = o._m
        u, v, cx = o._s, {}, False
    elif _is_number(o):
        return {}, {}, False
    elif isinstance(o, (complex, np.complexfloating)) or (isinstance(o, np.ndarray) and o.ndim == 0
                                                         and o.dtype.kind == "c"):
        c = complex(o[()] if isinstance(o, np.ndarray) else o)
        if not (_isfinite(c.real) and _isfinite(c.imag)):
            raise InputError("a number must be finite")
        return {}, {}, True
    else:
        raise InputError("expected quantities, complex quantities or numbers")
    if m_box[0] is None:
        m_box[0] = m
    elif m_box[0] is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    return u, v, cx


def _is_complex_number(o) -> bool:
    return isinstance(o, (complex, np.complexfloating)) or (isinstance(o, np.ndarray) and o.ndim == 0
                                                            and o.dtype.kind == "c")


def _is_real_thing(o) -> bool:
    from ._array import QuantityArray

    return isinstance(o, (Quantity, QuantityArray)) or _is_number(o) or isinstance(o, np.ndarray)


def hermitian_gamma(f, g=None):
    """G = Γ(F, F̄) (``g`` omitted), a float ≥ 0, or the hermitian covariance Γ(F, Ḡ) of two quantities (linear in F,
    hermitian: Γ(G, F̄) is its conjugate), a complex number. For real quantities it is :func:`gamma` (with its
    refusals: a partial sum beyond the largest float is refused there, while a complex reading computes such a sum
    exactly); a number (real or complex) is exact (0)."""
    from ._core import gamma

    if not isinstance(f, ComplexQuantity) and not isinstance(g, ComplexQuantity):
        if _is_complex_number(f) or _is_complex_number(g):
            box = [None]
            _parts(f, box)
            if g is not None:
                _parts(g, box)
            return 0.0 if g is None else 0j
        if _is_real_thing(f) and (g is None or _is_real_thing(g)):
            return gamma(f, g)
    box = [None]
    u, v, _ = _parts(f, box)
    if g is None:
        return _form([(1, u, u), (1, v, v)])
    x, y, _ = _parts(g, box)
    return _hermitian(u, v, x, y)


def pseudo_gamma(f, g=None):
    """P = Γ(F, F) (``g`` omitted), a complex number with abs(P) ≤ G, or the pseudo-covariance Γ(F, G) of two quantities
    (bilinear, symmetric). For real quantities it is :func:`gamma` (with its refusals, as for :func:`hermitian_gamma`);
    a number is exact (0, and 0j for a complex number)."""
    from ._core import gamma

    if not isinstance(f, ComplexQuantity) and not isinstance(g, ComplexQuantity):
        if _is_complex_number(f) or _is_complex_number(g):
            box = [None]
            _parts(f, box)
            if g is not None:
                _parts(g, box)
            return 0j
        if _is_real_thing(f) and (g is None or _is_real_thing(g)):
            return gamma(f, g)
    box = [None]
    u, v, _ = _parts(f, box)
    x, y, _ = (u, v, None) if g is None else _parts(g, box)
    return _pseudo(u, v, x, y)


def _pairs_of(seq) -> list:
    box = [None]
    if isinstance(seq, (Quantity, ComplexQuantity)) or _is_number(seq):
        raise InputError("expected a sequence of quantities, complex quantities or numbers")
    try:
        items = list(seq)
    except TypeError as exc:
        raise InputError("expected a sequence of quantities, complex quantities or numbers") from exc
    return [_parts(o, box)[:2] for o in items]


def hermitian_covariance(seq) -> np.ndarray:
    """The hermitian matrix of Γ(F_i, F̄_j) of a sequence of (complex) quantities and numbers. Each entry is the
    reading :func:`hermitian_gamma` (F_i, F_j), bit for bit (its diagonal is G); the matrix is hermitian exactly."""
    pairs = _pairs_of(seq)
    n = len(pairs)
    out = np.zeros((n, n), dtype=complex)
    for i in range(n):
        u, v = pairs[i]
        out[i, i] = _form([(1, u, u), (1, v, v)])
        for j in range(i + 1, n):
            x, y = pairs[j]
            h = _hermitian(u, v, x, y)
            out[i, j] = h
            out[j, i] = h.conjugate()
    return out


def pseudo_covariance(seq) -> np.ndarray:
    """The symmetric matrix of Γ(F_i, F_j) of a sequence of (complex) quantities and numbers. Each entry is the
    reading :func:`pseudo_gamma` (F_i, F_j), bit for bit (its diagonal is P)."""
    pairs = _pairs_of(seq)
    n = len(pairs)
    out = np.zeros((n, n), dtype=complex)
    for i in range(n):
        u, v = pairs[i]
        for j in range(i, n):
            x, y = pairs[j]
            out[i, j] = out[j, i] = _pseudo(u, v, x, y)
    return out


_real.COMPLEX_CLASSES = (ComplexQuantity,)
