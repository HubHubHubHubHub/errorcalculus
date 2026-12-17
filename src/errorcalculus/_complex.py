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

import numpy as np

from . import _ext, _real
from ._core import (
    _EMPTY,
    Model,
    Quantity,
    _check_name,
    _const,
    _finite_real,
    _is_number,
    _new_input,
    _std_arg,
)
from .errors import (
    CovarianceError,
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


def _refused_arithmetic(what: str):
    def method(self, *args, **kwargs):
        raise UnsupportedOperationError(f"{what}: the arithmetic of complex quantities is not supported in this version "
                                        "(compute with .real and .imag, two real quantities)")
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

    # --- equality: the propagated data (value, sharp, bias) of each part ----------------------------------------
    def __eq__(self, o):
        if isinstance(o, ComplexQuantity):
            if o._u._m is not self._u._m:
                return False
            return _same(self._u, o._u) and _same(self._v, o._v)
        if isinstance(o, Quantity):
            if o._m is not self._u._m:
                return False
            return _same(self._u, o) and _is_zero(self._v)
        if _is_number(o) or isinstance(o, (complex, np.complexfloating)):
            c = complex(o)
            if not (_isfinite(c.real) and _isfinite(c.imag)):
                return False
            return (self._u._v == c.real and self._v._v == c.imag and not self._u._s and not self._u._a
                    and not self._v._s and not self._v._a)
        return NotImplemented

    def __ne__(self, o):
        r = self.__eq__(o)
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

    __add__ = __radd__ = _refused_arithmetic("+")
    __sub__ = __rsub__ = _refused_arithmetic("-")
    __mul__ = __rmul__ = _refused_arithmetic("*")
    __truediv__ = __rtruediv__ = _refused_arithmetic("/")
    __pow__ = __rpow__ = _refused_arithmetic("**")
    __matmul__ = __rmatmul__ = _refused_arithmetic("@")
    __neg__ = _refused_arithmetic("-")
    __pos__ = _refused_arithmetic("+")
    __abs__ = _refused_arithmetic("abs()")
    conjugate = _refused_arithmetic("conjugate()")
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
        raise UnsupportedOperationError(f"the NumPy function {ufunc.__name__} is not supported for complex "
                                        "quantities in this version")


def _same(a: Quantity, b: Quantity) -> bool:
    """The same propagated data: value, sharp (coefficient by coefficient) and bias; no subtraction."""
    return a._v == b._v and a._s == b._s and a._a == b._a


def _is_zero(a: Quantity) -> bool:
    return a._v == 0.0 and not a._s and not a._a


def _pair(u: Quantity, v: Quantity) -> ComplexQuantity:
    q = object.__new__(ComplexQuantity)
    _set(q, "_u", u)
    _set(q, "_v", v)
    return q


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
