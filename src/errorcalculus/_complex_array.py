"""Arrays of complex quantities (private; the public names live in ``calculus``).

A :class:`ComplexQuantityArray` is a pair (U, V) of real :class:`QuantityArray` of the same shape and model: the array
F = U + iV, element by element. Its structure (indexing, reshaping, transposition without conjugation, stacking), its
reductions (``sum``, ``mean``), ``cumsum`` and the matrix product (four real products) are those of the two parts. Its
arithmetic, powers and functions are computed element by element by the scalar complex calculus (``_complex``), so that
every element of a computed array is the :class:`ComplexQuantity` computed alone (parity G68): the same value, sharps and bias,
bit for bit, and the same refusals (cuts, poles, singular points), element by element. When every element is ordinary,
the holomorphic functions and ``+``, ``-``, ``*`` take a vectorised path (end of this module), by the same rules: the
same values, the sharps and biases up to the roundings.
"""

from __future__ import annotations

import math
import numbers
import operator

import numpy as np

from . import _complex as _c
from . import _real, _wide_complex
from ._array import (
    QuantityArray,
    _as_qa,
    _combine,
    _EMPTY_IDX,
    _expand,
    _instead,
    _model_of,
    _ro,
    _union,
)
from ._array import _dep_mask, _engine
from ._array import array as _real_array
from ._array import matmul as _real_matmul
from ._core import Quantity, _EMPTY, _check_integer_exponents, _const, _is_number, _new, _scaled_half, _symmetrise
from ._core import _refuse_signaling_nan
from ._intervals import refused
from .errors import (
    DomainError,
    ErrorCalculusError,
    FirstOrderError,
    InputError,
    MissingBiasError,
    ModelMismatchError,
    NonFiniteError,
    UncertifiedError,
    UnsupportedOperationError,
)

ComplexQuantity = _c.ComplexQuantity
_pair = _c._pair


def _cpair(u: QuantityArray, v: QuantityArray) -> "ComplexQuantityArray":
    a = object.__new__(ComplexQuantityArray)
    object.__setattr__(a, "_u", u)
    object.__setattr__(a, "_v", v)
    return a


def _refused(what: str):
    def method(self, *args, **kwargs):
        raise UnsupportedOperationError(f"{what} is not supported for arrays of complex quantities: read .values for "
                                        "the nominal values, .real and .imag for the two real arrays")
    method.__name__ = what
    return method


class ComplexQuantityArray:
    """An array of complex quantities F = U + iV: two real :class:`QuantityArray` of the same shape and model
    (``.real``, ``.imag``), which may share their sources.

    Created by :func:`array` (from complex quantities, quantities and numbers), :func:`complex_quantity` (from arrays),
    :meth:`Model.complex_input_array` or by operations; immutable. Every element of a computed array is the
    :class:`ComplexQuantity` that the same computation gives on the elements alone (with its refusals at the cuts,
    poles and singular points). ``gamma``, ``std``, ``sharp`` and ``cov()`` are ambiguous and refused, as are the
    conversions and the order comparisons.

    Readings: ``values`` (read-only, complex, assembled part by part: a signed zero is kept), ``real`` and ``imag``
    (U and V), ``bias`` (A[F] element by element, second order only), ``hermitian_gamma`` (G = Γ(F, F̄) element by
    element), ``pseudo_gamma`` (P = Γ(F, F) element by element), and the methods :meth:`hermitian_cov` and
    :meth:`pseudo_cov`.
    """

    __slots__ = ("_u", "_v")
    __hash__ = None
    __array_priority__ = 1002
    _ec_complex = True
    _ec_complex_array = True

    def __init__(self, *args, **kwargs):
        raise TypeError("ComplexQuantityArray objects are created by errorcalculus.array, complex_quantity, "
                        "Model.complex_input_array or by operations, never by hand")

    def __setattr__(self, name, value):
        raise AttributeError("ComplexQuantityArray objects are immutable")

    def __delattr__(self, name):
        raise AttributeError("ComplexQuantityArray objects are immutable")

    def __getstate__(self):
        return (self._u, self._v)

    def __setstate__(self, state):
        object.__setattr__(self, "_u", state[0])
        object.__setattr__(self, "_v", state[1])

    # --- readings -----------------------------------------------------------------------------------------------
    @property
    def model(self):
        return self._u._m

    @property
    def real(self) -> QuantityArray:
        return self._u

    @property
    def imag(self) -> QuantityArray:
        return self._v

    @property
    def shape(self) -> tuple:
        return self._u.shape

    @property
    def ndim(self) -> int:
        return self._u.ndim

    @property
    def size(self) -> int:
        return self._u.size

    @property
    def values(self) -> np.ndarray:
        out = np.empty(self.shape, dtype=np.complex128)
        out.real = self._u._v                      # by parts: a signed zero is kept (never u + 1j*v)
        out.imag = self._v._v
        return _ro(out)

    @property
    def bias(self) -> np.ndarray:
        if self._u._A is None:
            raise FirstOrderError("a first-order model does not propagate biases: declare the model with order=2 "
                                  "to obtain A")
        out = np.empty(self.shape, dtype=np.complex128)
        out.real = self._u._A
        out.imag = self._v._A
        return _ro(out)

    def _sharps(self):
        """(S_U, S_V, sup): the sharps of the two parts on the union of their sources."""
        sup = _union(self._u._sup, self._v._sup)
        return _expand(self._u._S, self._u._sup, sup), _expand(self._v._S, self._v._sup, sup), sup

    def _exact(self, i: int, which: str):
        F = self._element(i)
        return getattr(F, which)

    def _readings(self, pseudo: bool) -> np.ndarray:
        """G or P of each element as the scalar forms it: one ``math.fsum`` of the rounded products (the same value,
        bit for bit, as the reading of the element alone); an element whose sum leaves the range is the exact
        reading of the scalar, refused only when that reading is not finite."""
        SU, SV, _ = self._sharps()
        n = self.size
        k = SU.shape[-1] if SU.ndim else 0
        SU, SV = SU.reshape(n, k), SV.reshape(n, k)
        with np.errstate(all="ignore"):
            uu, vv = SU * SU, SV * SV
            uv2 = 2.0 * (SU * SV)
        out = np.empty(n, dtype=np.complex128 if pseudo else float)
        for i in range(n):
            ok = bool(np.all(np.isfinite(uu[i])) and np.all(np.isfinite(vv[i])))
            r = 0.0
            if ok:
                try:
                    if pseudo:
                        ok = bool(np.all(np.isfinite(uv2[i])))
                        r = complex(math.fsum(uu[i].tolist() + (-vv[i]).tolist()), math.fsum(uv2[i].tolist()))
                        ok = ok and math.isfinite(r.real) and math.isfinite(r.imag)
                    else:
                        r = math.fsum(uu[i].tolist() + vv[i].tolist())
                        ok = math.isfinite(r)
                except (OverflowError, ValueError):
                    ok = False
            out[i] = r if ok else self._exact(i, "pseudo_gamma" if pseudo else "hermitian_gamma")
        return _ro(out.reshape(self.shape))

    @property
    def hermitian_gamma(self) -> np.ndarray:
        """G = Γ[U] + Γ[V] element by element, the reading of each element alone, bit for bit."""
        return self._readings(False)

    @property
    def pseudo_gamma(self) -> np.ndarray:
        """P = Γ[U] − Γ[V] + 2iΓ[U, V] element by element, the reading of each element alone, bit for bit."""
        return self._readings(True)

    def _flat_sharps(self) -> np.ndarray:
        SU, SV, sup = self._sharps()
        n = self.size
        S = np.empty((n, len(sup)), dtype=np.complex128)
        S.real = SU.reshape(n, len(sup))
        S.imag = SV.reshape(n, len(sup))
        return S

    def hermitian_cov(self) -> np.ndarray:
        """The hermitian matrix Γ(F_i, F̄_j) of the flattened array (C order), N × N: S S*, with S = S_U + iS_V on the
        union of the sources (one matrix product); hermitian exactly, its diagonal the readings ``hermitian_gamma``."""
        S = self._flat_sharps()
        with np.errstate(all="ignore"):
            M = S @ S.conj().T
            M = np.where(np.isfinite(M + M.conj().T), 0.5 * (M + M.conj().T), 0.5 * M + 0.5 * M.conj().T)
        if not np.all(np.isfinite(M)):
            raise NonFiniteError("the hermitian covariance matrix is not finite (overflow)")
        M[np.diag_indices_from(M)] = self.hermitian_gamma.reshape(-1)
        return M

    def pseudo_cov(self) -> np.ndarray:
        """The symmetric matrix Γ(F_i, F_j) of the flattened array (C order), N × N: S Sᵀ (one matrix product), its
        diagonal the readings ``pseudo_gamma``."""
        S = self._flat_sharps()
        with np.errstate(all="ignore"):
            M = S @ S.T
            M = _symmetrise(M)
        if not np.all(np.isfinite(M)):
            raise NonFiniteError("the pseudo-covariance matrix is not finite (overflow)")
        M[np.diag_indices_from(M)] = self.pseudo_gamma.reshape(-1)
        return M

    def summary(self, *, scale: float = 1.0) -> list:
        """The :class:`ComplexErrorSummary` of each element, in C order."""
        return [self._element(i).summary(scale=scale) for i in range(self.size)]

    @property
    def gamma(self):
        """Refused, as ambiguous for complex quantities."""
        raise _c._ambiguous("gamma")

    @property
    def std(self):
        """Refused, as ambiguous for complex quantities."""
        raise _c._ambiguous("std")

    @property
    def sharp(self):
        """Refused, as ambiguous for complex quantities."""
        raise _c._ambiguous("sharp")

    def cov(self, *args, **kwargs):
        raise _c._ambiguous("cov()")

    df, interval = refused("a complex array", "read those of the elements of .real and .imag")

    def __repr__(self) -> str:
        return f"ComplexQuantityArray(real={self._u!r}, imag={self._v!r})"

    # --- elements and structure ---------------------------------------------------------------------------------
    def _element(self, i: int) -> ComplexQuantity:
        return _pair(self._u._element(i), self._v._element(i))

    def _objects(self) -> np.ndarray:
        out = np.empty(self.shape, dtype=object)
        flat = out.reshape(-1)
        for i in range(self.size):
            flat[i] = self._element(i)
        return out

    @staticmethod
    def _wrap(u, v):
        if isinstance(u, Quantity):
            return _pair(u, v)
        return _cpair(u, v)

    def __getitem__(self, idx):
        if isinstance(idx, (Quantity, QuantityArray, ComplexQuantity, ComplexQuantityArray)):
            raise UnsupportedOperationError("a quantity cannot be used as an index")
        return self._wrap(self._u[idx], self._v[idx])

    def __len__(self) -> int:
        if self.ndim == 0:
            raise UnsupportedOperationError("len() of a 0-d ComplexQuantityArray")
        return self.shape[0]

    def __iter__(self):
        if self.ndim == 0:
            raise UnsupportedOperationError("iteration over a 0-d ComplexQuantityArray")
        for i in range(self.shape[0]):
            yield self[i]

    def tolist(self):
        """Nested lists of :class:`ComplexQuantity` (a 0-d array gives its element)."""
        if self.ndim == 0:
            return self._element(0)
        if self.ndim == 1:
            return [self._element(i) for i in range(self.size)]
        return [self[i].tolist() for i in range(self.shape[0])]

    @property
    def T(self):
        """The transposition, without conjugation (as NumPy's ``.T``)."""
        return self._wrap(self._u.T, self._v.T)

    def transpose(self, *axes):
        return self._wrap(self._u.transpose(*axes), self._v.transpose(*axes))

    def reshape(self, *shape):
        """The array reshaped (C order); the shape () gives the element, as for the real arrays."""
        return self._wrap(self._u.reshape(*shape), self._v.reshape(*shape))

    def ravel(self):
        return self._wrap(self._u.ravel(), self._v.ravel())

    def conjugate(self):
        """F̄ = U − iV element by element (the sign of a zero imaginary part changes)."""
        return _cpair(self._u, -self._v)

    conj = conjugate

    def sum(self, axis=None, keepdims=False):
        """Sum (linear, exact rule) over the given axes (all by default), part by part; a zero value of a part has the
        sign of the sum of the terms in order (−0 only when every term is −0), as F + H + … gives it."""
        self._u._no_keepdims("sum", axis, keepdims)
        return self._wrap(*(_signed_zeros(p.sum(axis=axis), p._v, axis) for p in (self._u, self._v)))

    def mean(self, axis=None, keepdims=False):
        """Mean (linear, exact rule) over the given axes (all by default), part by part; the sign of a zero value as
        for ``sum``."""
        self._u._no_keepdims("mean", axis, keepdims)
        out = []
        for p in (self._u, self._v):
            s = _signed_zeros(p.sum(axis=axis), p._v, axis)
            r = p.mean(axis=axis)
            rv = np.array(r._v, dtype=float)
            zero = rv == 0
            if np.any(zero):                           # s/n: the sign of the signed sum (an underflow keeps it)
                r = _with_values(r, np.where(zero, np.where(np.signbit(np.asarray(s._v)), -0.0, 0.0), rv))
            out.append(r)
        return self._wrap(*out)

    def cumsum(self, axis=None):
        """Cumulative sum (linear, exact rule) along ``axis``, part by part; of the flattened array (C order) by
        default."""
        return _cpair(self._u.cumsum(axis), self._v.cumsum(axis))

    max = _refused("max (no order on complex numbers)")
    min = _refused("min (no order on complex numbers)")

    def __format__(self, spec: str) -> str:
        if spec:
            raise UnsupportedOperationError(
                f'a format code applies to a real quantity, not to an array: for an array a, write '
                f'[(f"{{q.real:{spec}}}", f"{{q.imag:{spec}}}") for q in a], or a.ravel() in place of a for a matrix')
        return str(self)

    # --- arithmetic: element by element, by the scalar calculus -------------------------------------------------
    def __add__(self, o):
        return arith_array("add", self, o)

    def __radd__(self, o):
        return arith_array("add", o, self)

    def __sub__(self, o):
        return arith_array("sub", self, o)

    def __rsub__(self, o):
        return arith_array("sub", o, self)

    def __mul__(self, o):
        return arith_array("mul", self, o)

    def __rmul__(self, o):
        return arith_array("mul", o, self)

    def __truediv__(self, o):
        return arith_array("div", self, o)

    def __rtruediv__(self, o):
        return arith_array("div", o, self)

    def __pow__(self, o, mod=None):
        if mod is not None:
            raise UnsupportedOperationError("pow with a modulus is not supported on quantities")
        return arith_array("pow", self, o)

    def __rpow__(self, o):
        return arith_array("pow", o, self)

    def __neg__(self):
        return _cpair(-self._u, -self._v)

    def __pos__(self):
        return self

    def __abs__(self):
        """|F| element by element: a real :class:`QuantityArray` (the scalar hypot(U, V), with its rules at 0)."""
        return _elementwise(abs, (self,), complex_result=False, keep0d=True)

    def __matmul__(self, o):
        return matmul(self, o)

    def __rmatmul__(self, o):
        return matmul(o, self)

    def __eq__(self, o):
        return _equal_array(self, o)

    def __ne__(self, o):
        return ~_equal_array(self, o)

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
    __floordiv__ = __rfloordiv__ = _refused("//")
    __mod__ = __rmod__ = _refused("%")
    __divmod__ = __rdivmod__ = _refused("divmod()")
    __lshift__ = __rlshift__ = __rshift__ = __rrshift__ = _refused("a shift")
    __and__ = __rand__ = __or__ = __ror__ = __xor__ = __rxor__ = _refused("a bitwise operator")
    __invert__ = _refused("~")

    def __array__(self, dtype=None, copy=None):
        raise UnsupportedOperationError("an array of complex quantities does not convert to a NumPy array (use "
                                        ".values for the nominal values)")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__":
            raise UnsupportedOperationError(f"{ufunc.__name__}.{method} is not supported on quantities with errors")
        if kwargs:
            raise UnsupportedOperationError(f"keyword arguments of {ufunc.__name__} ({', '.join(kwargs)}) are not "
                                            "supported on quantities with errors")
        return apply_ufunc_array(ufunc, inputs)

    def __array_function__(self, func, types, args, kwargs):
        impl = _HANDLED.get(func)
        if impl is None:
            name = getattr(func, "__name__", str(func))
            if getattr(func, "__module__", "").startswith("numpy.linalg"):
                raise UnsupportedOperationError(f"np.linalg.{name} is not supported for complex quantities in this "
                                                "version")
            hint = "; " + _instead(name, len(args) + len(kwargs) > 1) if name in _SAME_ADVICE else ""
            raise UnsupportedOperationError(f"the NumPy function {name} is not supported for complex quantities in "
                                            f"this version{hint}")
        return impl(*args, **kwargs)


_SAME_ADVICE = ("diff", "trapezoid", "trapz", "polyval")    # the expression for real arrays holds for complex ones


# ======================================================================================================================
# Operands
# ======================================================================================================================
def is_complex_array_operand(o) -> bool:
    """Whether an operand of a quantity calls for the complex arrays: an array of complex quantities, or an array (or a
    sequence) that holds a complex number or a complex quantity, with at least one dimension."""
    if isinstance(o, ComplexQuantityArray):
        return True
    if isinstance(o, np.ndarray):
        return o.ndim > 0 and (o.dtype.kind == "c" or (o.dtype == object and _real.has_complex(o)))
    if isinstance(o, (list, tuple)):
        return _real.has_complex(o)
    return False


def _is_complex_thing(o) -> bool:
    return (isinstance(o, (ComplexQuantity, complex, np.complexfloating)) or is_complex_array_operand(o)
            or (isinstance(o, np.ndarray) and o.ndim == 0 and o.dtype.kind == "c"))


def _objects(o, complex_call: bool = True) -> np.ndarray:
    """An operand as an array of scalar operands of the complex calculus (complex quantities, quantities, floats,
    complex numbers). A complex call keeps each sequence leaf's nature and model; an explicit ``array`` call alone
    promotes its real leaves. Calls without anything complex keep the conversion of the real arrays."""
    if isinstance(o, ComplexQuantityArray):
        return o._objects()
    if isinstance(o, QuantityArray):
        out = np.empty(o.shape, dtype=object)
        flat = out.reshape(-1)
        for i in range(o.size):
            flat[i] = o._element(i)
        return out
    if isinstance(o, (Quantity, ComplexQuantity)):
        out = np.empty((), dtype=object)
        out[()] = o
        return out
    if isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object):
        if not complex_call and _holds_quantity(o):
            return _objects(array(o))
        shape, leaves = _walk(o)                       # each number kept as it is: a real one is not promoted
        out = np.empty(shape, dtype=object)
        for i, e in enumerate(leaves):
            out.reshape(-1)[i] = e if isinstance(e, (Quantity, ComplexQuantity)) else _leaf_number(e)
        return out
    if o is None or isinstance(o, (str, bytes)):
        raise UnsupportedOperationError(f"unsupported operand of type {type(o).__name__}")
    _check_range(o)                                    # an integer beyond the floats: refused by name
    raw = np.asarray(o)
    if raw.dtype == object and not isinstance(o, np.ndarray):
        if not isinstance(o, numbers.Real):            # a Decimal, say: refused, as in a sequence
            raise UnsupportedOperationError(f"unsupported operand of type {type(o).__name__} (numbers only)")
        # a Python real number that NumPy keeps as an object (an integer beyond int64, a Fraction): a float, as in a
        # sequence and as the scalar calculus reads it
        raw = np.asarray(_to_float(o))
    if raw.dtype.kind not in "biufc":
        raise UnsupportedOperationError(f"unsupported operand of dtype {raw.dtype} (numbers only)")
    raw = raw.astype(np.complex128 if raw.dtype.kind == "c" else float)
    out = np.empty(raw.shape, dtype=object)
    out.reshape(-1)[:] = list(raw.reshape(-1).tolist())    # Python floats and complex numbers (signs of zero kept)
    return out


_beyond_floats = _c._beyond_floats


def _to_float(e, exc=UnsupportedOperationError) -> float:
    """float(e) for a real number of the user; one beyond the range of the floats (an integer of more than 1024 bits,
    say) raises ``exc``, a class of the library, with a message that names the cause (never a bare OverflowError)."""
    try:
        return float(e)
    except OverflowError:
        raise exc(_beyond_floats(e)) from None


def _check_range(o, exc=UnsupportedOperationError, depth: int = 0) -> None:
    """Raise ``exc`` for an integer (or another real number) beyond the range of the floats in a number or a sequence
    of numbers (read without conversion), InputError for a masked element; anything else is left to the caller."""
    if isinstance(o, (bool, np.bool_)) or depth > 64:
        return
    if isinstance(o, np.ndarray):
        _real.unmasked(o)
    if isinstance(o, numbers.Real) and not isinstance(o, (float, np.floating, Quantity)):
        _to_float(o, exc)
    elif isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object):
        for e in (o.reshape(-1) if isinstance(o, np.ndarray) else o):
            _check_range(e, exc, depth + 1)


def _check_named(o, what: str) -> None:
    """``_check_range`` for an argument of a constructor: :class:`InputError` whose message names the argument, as the
    scalar constructors do (``im: an integer of ... bits ...``)."""
    try:
        _check_range(o, InputError)
    except InputError as e:
        raise InputError(f"{what}: {e}") from None


def _leaf_number(e):
    """A number of a sequence, as an operand of the scalar calculus: a complex number stays complex, a real one (a
    boolean included, as NumPy reads it) is a float; one beyond the range of the floats is refused by name."""
    if isinstance(e, (complex, np.complexfloating)):
        return complex(e)
    if _is_number(e) or isinstance(e, (bool, np.bool_)):
        return _to_float(e)
    if e is None or isinstance(e, (str, bytes)):
        raise UnsupportedOperationError(f"unsupported operand of type {type(e).__name__}")
    raise UnsupportedOperationError(f"unsupported element of type {type(e).__name__} (numbers only)")


def _holds_quantity(o) -> bool:
    if isinstance(o, (Quantity, QuantityArray, ComplexQuantity, ComplexQuantityArray)):
        return True
    if isinstance(o, (list, tuple)):
        return any(_holds_quantity(e) for e in o)
    if isinstance(o, np.ndarray) and o.dtype == object:
        return any(_holds_quantity(e) for e in o.reshape(-1))
    return False


def _model_of_all(operands):
    m = None
    for o in operands:
        for q in _quantities(o):
            if m is None:
                m = q
            elif q is not m:
                raise ModelMismatchError("these quantities belong to two different models")
    return m


def _quantities(o):
    """The models met in an operand (without converting it)."""
    if isinstance(o, (Quantity, QuantityArray)):
        return [o._m]
    if isinstance(o, (ComplexQuantity, ComplexQuantityArray)):
        return [o._u._m]
    if isinstance(o, (list, tuple)):
        return [m for e in o for m in _quantities(e)]
    if isinstance(o, np.ndarray) and o.dtype == object:
        return [m for e in o.reshape(-1) for m in _quantities(e)]
    return []


def _assemble(res: np.ndarray, m, complex_result: bool, keep0d: bool = False):
    """An array of scalar results (all complex quantities, or all quantities) as an array of the library; a 0-d
    array gives its element, unless ``keep0d`` (an operation on a 0-d array, which stays a 0-d array as in the real
    arrays)."""
    if res.ndim == 0 and not keep0d:
        return res[()]
    flat = res.reshape(-1)
    if flat.size == 0:
        z = np.zeros(res.shape)
        e = _as_qa(z, m)
        return _cpair(e, e) if complex_result else e
    if isinstance(flat[0], ComplexQuantity) or (complex_result and any(isinstance(q, ComplexQuantity)
                                                                       for q in flat)):
        U = np.empty(res.shape, dtype=object)
        V = np.empty(res.shape, dtype=object)
        uf, vf = U.reshape(-1), V.reshape(-1)
        for i, q in enumerate(flat):
            if isinstance(q, ComplexQuantity):
                uf[i], vf[i] = q._u, q._v
            else:                                      # a real result (two real elements): imaginary part +0
                uf[i], vf[i] = q, 0.0
        return _cpair(QuantityArray._from_quantities(U, m), QuantityArray._from_quantities(V, m))
    if isinstance(flat[0], Quantity):
        return QuantityArray._from_quantities(res, m)
    return np.array(flat.tolist(), dtype=bool).reshape(res.shape)


def _elementwise(fn, operands, complex_result=None, keep0d: bool = False):
    """fn applied to the elements of the broadcast operands (each a scalar operand of the complex calculus); a 0-d
    result is a 0-d array when ``keep0d`` (the operators and the NumPy functions), its element otherwise."""
    m = _model_of_all(operands)
    cx = any(_is_complex_thing(o) for o in operands)
    objs = [_objects(o, cx) for o in operands]
    try:
        objs = np.broadcast_arrays(*objs)
    except ValueError:
        shapes = " and ".join(str(np.shape(a)) for a in objs)
        raise InputError(f"operands of shapes {shapes} cannot be broadcast together") from None
    shape = objs[0].shape
    res = np.empty(shape, dtype=object)
    rf = res.reshape(-1)
    flats = [np.asarray(a).reshape(-1) if a.ndim else a.reshape(1) for a in objs]
    for i in range(rf.size):
        r = fn(*[f[i] for f in flats])
        if r is NotImplemented:
            raise UnsupportedOperationError("unsupported operand for complex quantities")
        rf[i] = r
    if complex_result is None:
        complex_result = True                          # an empty result: complex unless the caller says it is real
    if m is None:  # pragma: no cover - a complex array always holds a quantity
        raise InputError("no quantity among the operands")
    return _assemble(res, m, complex_result, keep0d)


def elementwise_reading(fn, f, g=None):
    """``hermitian_gamma`` or ``pseudo_gamma`` of arrays: one array (its reading, element by element), or two
    operands broadcast together (the scalar reading of each pair: Γ(F_i, Ḡ_i), resp. Γ(F_i, G_i))."""
    if g is None:
        a = array(f) if not isinstance(f, (ComplexQuantityArray, QuantityArray)) else f
        if isinstance(a, QuantityArray):
            return a.gamma
        return a.hermitian_gamma if fn.__name__ == "hermitian_gamma" else a.pseudo_gamma
    _model_of_all((f, g))
    cx = _is_complex_thing(f) or _is_complex_thing(g)
    objs = [_objects(o, cx) for o in (f, g)]
    try:
        x, y = np.broadcast_arrays(*objs)
    except ValueError:
        raise InputError(f"operands of shapes {objs[0].shape} and {objs[1].shape} cannot be broadcast "
                         "together") from None
    out = np.empty(x.shape, dtype=np.complex128)
    of, xf, yf = out.reshape(-1), np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
    for i in range(of.size):
        of[i] = fn(xf[i], yf[i])
    return _ro(out) if out.ndim else complex(out[()])


def arith_array(op: str, a, b):
    """a op b, one operand an array and one of them complex: element by element, by the scalar calculus (``arith``)."""
    for o in (a, b):
        if isinstance(o, ComplexQuantityArray) or isinstance(o, (Quantity, QuantityArray, ComplexQuantity)):
            if o.model._cert if not isinstance(o, Quantity) else o._m._cert:
                raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; "
                                       "declare the model without certified=True")
    if op == "pow":
        _check_integer_exponents(b, complex_call=True)  # before conversion can lose an integer's parity
    if VECTORISED and op in ("add", "sub", "mul"):
        r = _fast_arith(op, a, b)
        if r is not None:
            return r
    real_op = _REAL_OPS[op]

    def one(x, y):
        if isinstance(x, (ComplexQuantity, complex)) or isinstance(y, (ComplexQuantity, complex)):
            return _c.arith(op, x, y)
        return real_op(x, y)                           # two real elements: the real engine (a real result)

    return _elementwise(one, (a, b), keep0d=True)


_REAL_OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
             "pow": operator.pow}


# --- NumPy functions -------------------------------------------------------------------------------------------------
_UFUNC_ARITH = {np.add: "add", np.subtract: "sub", np.multiply: "mul", np.true_divide: "div", np.power: "pow"}
_UFUNC_ORDER = (np.less, np.less_equal, np.greater, np.greater_equal)
_UNARY_OK = {np.negative, np.positive, np.conjugate, np.absolute, np.square, np.reciprocal}


def apply_ufunc_array(ufunc, operands):
    """A NumPy function of operands, one of them an array and one of them complex."""
    if ufunc is np.matmul:
        return matmul(*operands)
    if ufunc in _UFUNC_ORDER:
        raise UnsupportedOperationError("an order comparison is not supported for complex quantities")
    if ufunc in _UFUNC_ARITH:
        return arith_array(_UFUNC_ARITH[ufunc], *operands)
    if ufunc in (np.equal, np.not_equal):
        r = _equal_array(*operands)
        return r if ufunc is np.equal else ~r
    if len(operands) == 1:
        x = operands[0]
        if ufunc is np.negative and isinstance(x, ComplexQuantityArray):
            return -x
        if ufunc is np.positive and isinstance(x, ComplexQuantityArray):
            return x
        if ufunc is np.conjugate and isinstance(x, ComplexQuantityArray):
            return x.conjugate()
        if VECTORISED and ufunc.__name__ in _c._UFUNC_HOLOMORPHIC:
            X = _as_complex(x)
            r = _fast_function(_c._UFUNC_HOLOMORPHIC[ufunc.__name__], X)
            if r is not None:
                return r
        if ufunc in _UNARY_OK or ufunc.__name__ in _c._UFUNC_HOLOMORPHIC:
            return _elementwise(lambda q: _c.apply_ufunc_scalar(ufunc, (q,)), (_as_complex(x),),
                                complex_result=ufunc is not np.absolute, keep0d=True)
    raise UnsupportedOperationError(f"the NumPy function {ufunc.__name__} is not supported for complex quantities "
                                    "in this version")


def _as_complex(o):
    """A single operand of a unary function: an array of complex quantities (a sequence is converted)."""
    if isinstance(o, ComplexQuantityArray):
        return o
    if isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object):
        r = array(o)
        if isinstance(r, ComplexQuantityArray):
            return r
    raise UnsupportedOperationError("expected an array of complex quantities")


def _equal_leaf(e):
    """An element of a sequence compared by ==: a quantity or a number as an operand of the scalar calculus; anything
    else (None, a string, an integer beyond the floats...) as it is, which compares False."""
    if isinstance(e, (Quantity, ComplexQuantity)):
        return e
    try:
        return _leaf_number(e)
    except (UnsupportedOperationError, InputError):
        return e


def _equal_objects(o):
    """An operand of == as an array of scalar operands. A sequence whose elements the calculus does not all take (an
    unsupported element, quantities of another model, a number that is not finite, a complex number beside a quantity
    of a certified model) is compared element by element, each element as it is, as the scalar == compares it; a
    ragged sequence raises :class:`InputError` (it has no shape)."""
    try:
        return _objects(o)
    except (UnsupportedOperationError, ModelMismatchError, InputError, NonFiniteError):   # UncertifiedError included
        if not (isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object)):
            raise
    shape, leaves = _walk(o)
    out = np.empty(shape, dtype=object)
    flat = out.reshape(-1)
    for i, e in enumerate(leaves):                     # one by one: a list would call the refused conversions
        flat[i] = _equal_leaf(e)
    return out


def _equal_scalar(x, y) -> bool:
    """x == y for two elements, by the scalar calculus; False for an element that it does not take."""
    try:
        r = _c.equal(x, y)
        if r is NotImplemented:
            r = _c._operand(x) is not None and _c._operand(y) is not None and x == y
    except UnsupportedOperationError:              # an integer beyond the floats, say: never equal to a float
        return False
    return bool(r)


def _equal_array(a, b):
    """== element by element (the propagated data of each part, without subtraction), each element compared as the
    scalar calculus compares it: False between two models and for an unsupported operand or element; a 0-d result is
    a NumPy boolean, as for the real arrays; a shape that does not broadcast raises :class:`InputError`."""
    try:
        objs = [_equal_objects(o) for o in (a, b)]
    except (UnsupportedOperationError, ModelMismatchError):
        # an operand that is not a number (an array of strings, say): False element by element, as the scalar ==
        # compares it, when the shapes broadcast; InputError otherwise
        sa, sb = _shape(a), _shape(b)
        try:
            shape = np.broadcast_shapes(sa, sb)
        except ValueError:
            raise InputError(f"operands of shapes {sa} and {sb} cannot be broadcast together") from None
        out = np.zeros(shape, dtype=bool)
        return out[()] if out.ndim == 0 else out
    try:
        x, y = np.broadcast_arrays(*objs)
    except ValueError:
        raise InputError(f"operands of shapes {objs[0].shape} and {objs[1].shape} cannot be broadcast "
                         "together") from None
    out = np.zeros(x.shape, dtype=bool)
    of, xf, yf = out.reshape(-1), np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
    for i in range(of.size):
        of[i] = _equal_scalar(xf[i], yf[i])
    return out[()] if out.ndim == 0 else out


def _shape(o):
    if isinstance(o, (ComplexQuantityArray, QuantityArray)):
        return o.shape
    if isinstance(o, (Quantity, ComplexQuantity)):
        return ()
    if isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object):
        return _walk(o)[0]                             # read without converting (the conversions are refused)
    try:
        return np.shape(o)
    except Exception:  # noqa: BLE001
        return ()


# ======================================================================================================================
# Matrix product, combinations
# ======================================================================================================================
def _split(o, m):
    """(re, im, absent) of a matrix operand: two QuantityArray, a QuantityArray and None (real), or two float arrays
    (a complex numerical matrix; im None for a real one). ``absent``: for a sequence of numbers that mixes real and
    complex ones (read without promotion), the mask of its real elements, whose imaginary part is absent (0 in the
    products, no term for the sign of a zero); None otherwise."""
    if isinstance(o, ComplexQuantityArray):
        return o._u, o._v, None
    if isinstance(o, QuantityArray):
        return o, None, None
    if isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object):
        if not _holds_quantity(o):
            shape, leaves = _walk(o)
            if not shape:
                raise UnsupportedOperationError("matmul: scalar operands are not allowed (use *)")
            vals = [_leaf_number(e) for e in leaves]
            cx = np.array([isinstance(v, complex) for v in vals], dtype=bool).reshape(shape)
            re = np.array([v.real if isinstance(v, complex) else v for v in vals], dtype=float).reshape(shape)
            if not cx.any():
                return re, None, None
            im = np.array([v.imag if isinstance(v, complex) else 0.0 for v in vals], dtype=float).reshape(shape)
            return re, im, (None if cx.all() else ~cx)
    if isinstance(o, (Quantity, ComplexQuantity)) or _is_number(o) or isinstance(o, (complex, np.complexfloating)):
        raise UnsupportedOperationError("matmul: scalar operands are not allowed (use *)")
    if isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object):
        if _holds_quantity(o):
            _check_range(o)                            # an integer beyond the floats: refused by name, as an operand
            objects = _objects(o)
            re = np.empty(objects.shape, dtype=object)
            im = np.empty(objects.shape, dtype=object)
            absent = np.empty(objects.shape, dtype=bool)
            for ix in np.ndindex(objects.shape):
                e = objects[ix]
                cx = isinstance(e, (ComplexQuantity, complex))
                re[ix] = e.real if cx else e
                im[ix] = e.imag if cx else 0.0
                absent[ix] = not cx
            return (_as_qa(re, m), None if absent.all() else _as_qa(im, m),
                    absent if absent.any() and not absent.all() else None)
    raw = np.asarray(_real.unmasked(o))
    if raw.dtype.kind not in "biufc":
        raise UnsupportedOperationError(f"unsupported operand of dtype {raw.dtype} (numbers only)")
    if raw.ndim == 0:
        raise UnsupportedOperationError("matmul: scalar operands are not allowed (use *)")
    if raw.dtype.kind == "c":
        return np.ascontiguousarray(raw.real, dtype=float), np.ascontiguousarray(raw.imag, dtype=float), None
    return raw.astype(float), None, None


def _mm(a, b):
    if a is None or b is None:
        return None
    if isinstance(a, QuantityArray) or isinstance(b, QuantityArray):
        return _real_matmul(a, b)
    return a @ b


def _add(p, q, sign=1.0):
    if p is None:
        return q if (q is None or sign > 0) else -q
    if q is None:
        return p
    return p + q if sign > 0 else p - q


def _as_part(p, m, shape):
    if isinstance(p, (Quantity, QuantityArray)):
        return p
    if p is None:
        z = np.zeros(shape)
        return _as_qa(z, m) if shape else _const(m, 0.0, _EMPTY)
    p = np.asarray(p, dtype=float)
    return _as_qa(p, m) if p.ndim else _const(m, float(p), _EMPTY)


def matmul(a, b):
    """a @ b, one of them complex, dimensions 1 and 2 (as the real arrays), without conjugation: (A + iB)(U + iV) =
    (AU − BV) + i(AV + BU), each product by the real matrix product (its covariance and bias terms)."""
    m = _model_of_all((a, b))
    if m is None:  # pragma: no cover - dispatch happens only with one of our types
        return np.matmul(a, b)
    if m._cert:
        raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; declare "
                               "the model without certified=True")
    ar, ai, am = _split(a, m)
    br, bi, bm = _split(b, m)
    re = _add(_mm(ar, br), _mm(ai, bi), -1.0)
    im = _add(_mm(ar, bi), _mm(ai, br))
    shape = np.shape(re.values if isinstance(re, QuantityArray) else (re._v if isinstance(re, Quantity) else re))
    re, im = _as_part(re, m, shape), _as_part(im, m, shape)
    re, im = _matmul_zero_signs(re, im, *(_values_of(p) for p in (ar, ai, br, bi)), am, bm)
    if isinstance(re, Quantity):
        return _pair(re, im)
    return _cpair(re, im)


def _values_of(p):
    if p is None:
        return None
    if isinstance(p, QuantityArray):
        return np.asarray(p._v)
    if isinstance(p, Quantity):
        return np.asarray(p._v, dtype=float)
    return np.asarray(p, dtype=float)


def _with_values(p, v):
    """The part p (a Quantity or a QuantityArray) with the values v (the same up to the signs of zeros)."""
    if isinstance(p, Quantity):
        if math.copysign(1.0, p._v) == math.copysign(1.0, float(v)):
            return p
        return _new(p._m, float(v), p._s, p._a, p._z, p._beta, p._kappa, exact=True, d=p._d)
    v = np.asarray(v, dtype=float).reshape(p.shape)
    if np.array_equal(np.signbit(v), np.signbit(p._v)):
        return p
    return QuantityArray._make(p._m, v, p._S, p._sup, p._A, p._Z, p._zg, p._B, p._bg, p._K, exact=True, D=p._D)


def _signed_zeros(r, terms: np.ndarray, axis):
    """A reduction r of the values ``terms`` over ``axis``: where its value is zero, the sign of the sum in order of
    the terms (IEEE: −0 only when every term is −0)."""
    neg = np.all(np.signbit(terms) & (terms == 0), axis=axis)
    count = terms.size if axis is None else np.sum(np.ones_like(terms, dtype=np.intp), axis=axis)
    neg = neg & (np.asarray(count) > 0)                # an empty sum is +0
    rv = np.array(r._v, dtype=float)
    zero = rv == 0
    if not np.any(zero):
        return r
    rv = np.where(zero, np.where(neg, -0.0, 0.0), rv)
    return _with_values(r, rv)


def _matmul_zero_signs(re, im, ar, ai, br, bi, am=None, bm=None):
    """The signs of the zero values of a product (A + iB)(C + iD): those of the sum in order of the terms
    a_k·c_k (− b_k·d_k), a_k·d_k (+ b_k·c_k) that the scalar calculus forms (a real operand is not promoted: a real
    element, marked in ``am`` or ``bm``, has no imaginary part, and a product of two real elements no imaginary
    term)."""
    rv = np.array(re._v, dtype=float)
    iv = np.array(im._v, dtype=float)
    if not (np.any(rv == 0) or np.any(iv == 0)):
        return re, im
    a2, b2 = (ar[None, :], None if ai is None else ai[None, :]) if ar.ndim == 1 else (ar, ai)
    c2, d2 = (br[:, None], None if bi is None else bi[:, None]) if br.ndim == 1 else (br, bi)
    ma = None if am is None else (am[None, :] if am.ndim == 1 else am)
    mc = None if bm is None else (bm[:, None] if bm.ndim == 1 else bm)
    R, I = rv.reshape(a2.shape[0], c2.shape[1]), iv.reshape(a2.shape[0], c2.shape[1])
    with np.errstate(all="ignore"):
        for i, j in zip(*np.nonzero((R == 0) | (I == 0))):
            a, c = a2[i], c2[:, j]
            ra = np.ones(a.shape, bool) if b2 is None else (np.zeros(a.shape, bool) if ma is None else ma[i])
            rc = np.ones(c.shape, bool) if d2 is None else (np.zeros(c.shape, bool) if mc is None else mc[:, j])
            b = np.zeros(a.shape) if b2 is None else b2[i]
            d = np.zeros(c.shape) if d2 is None else d2[:, j]
            tr = np.where(ra | rc, a * c, a * c - b * d)
            ti = np.where(ra, a * d, np.where(rc, b * c, a * d + b * c))
            present = ~(ra & rc)
            if R[i, j] == 0:
                R[i, j] = -0.0 if np.all(np.signbit(tr) & (tr == 0)) else 0.0
            if I[i, j] == 0:
                t = ti[present]
                I[i, j] = -0.0 if (t.size and np.all(np.signbit(t) & (t == 0))) else 0.0
    return _with_values(re, R.reshape(rv.shape)), _with_values(im, I.reshape(iv.shape))


def _pair_parts(o, m):
    """(U, V) of an operand of stack / concatenate, as two QuantityArray of model m (a real one has V = +0)."""
    if isinstance(o, ComplexQuantityArray):
        return o._u, o._v
    if isinstance(o, QuantityArray):
        return o, _as_qa(np.zeros(o.shape), m)
    if isinstance(o, ComplexQuantity):
        return _as_qa_scalar(o._u, m), _as_qa_scalar(o._v, m)
    if isinstance(o, Quantity):
        return _as_qa_scalar(o, m), _as_qa(np.zeros(()), m)
    _check_range(o)                                    # an integer beyond the floats: refused by name
    if _holds_quantity(o):
        return _pair_parts(array(o), m)
    raw = np.asarray(o)
    if raw.dtype.kind not in "biufc":
        raise UnsupportedOperationError(f"unsupported operand of dtype {raw.dtype} (numbers only)")
    if raw.dtype.kind == "c":                          # np.array, not ascontiguousarray: a 0-d part stays 0-d
        return _as_qa(np.array(raw.real, dtype=float), m), _as_qa(np.array(raw.imag, dtype=float), m)
    return _as_qa(raw.astype(float), m), _as_qa(np.zeros(raw.shape), m)


def _as_qa_scalar(q: Quantity, m):
    obj = np.empty((), dtype=object)
    obj[()] = q
    return QuantityArray._from_quantities(obj, m)


def _combine_complex(arrays, how: str, axis: int):
    arrays = list(arrays)
    if not arrays:
        raise InputError(f"np.{how} needs at least one array")
    m = _model_of_all(arrays)
    if m._cert:
        raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; declare "
                               "the model without certified=True")
    parts = [_pair_parts(o, m) for o in arrays]
    return _cpair(_combine([p[0] for p in parts], how, axis), _combine([p[1] for p in parts], how, axis))


def _np_stack(arrays, axis=0, out=None, **kwargs):
    if out is not None or kwargs:
        raise UnsupportedOperationError("np.stack on quantities supports only the argument axis")
    return _combine_complex(arrays, "stack", axis)


def _np_concatenate(arrays, axis=0, out=None, **kwargs):
    if out is not None or kwargs or axis is None:
        raise UnsupportedOperationError("np.concatenate on quantities supports only an integer axis")
    return _combine_complex(arrays, "concatenate", axis)


def _np_sum(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if dtype is not None or out is not None or kwargs:
        raise UnsupportedOperationError("np.sum on quantities supports only the argument axis")
    return a.sum(axis=axis, keepdims=keepdims)


def _np_mean(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if dtype is not None or out is not None or kwargs:
        raise UnsupportedOperationError("np.mean on quantities supports only the argument axis")
    return a.mean(axis=axis, keepdims=keepdims)


def _np_cumsum(a, axis=None, dtype=None, out=None):
    if dtype is not None or out is not None:
        raise UnsupportedOperationError("np.cumsum on quantities supports only the argument axis")
    return a.cumsum(axis=axis)


def _np_dot(a, b, out=None):
    if out is not None:
        raise UnsupportedOperationError("np.dot on quantities does not support out=")
    if np.ndim(_probe(a)) == 0 or np.ndim(_probe(b)) == 0:
        return arith_array("mul", a, b)
    return matmul(a, b)


def _probe(o):
    return np.empty(_shape(o))


def _np_reshape(a, *args, **kwargs):
    shape = kwargs.pop("shape", kwargs.pop("newshape", None))
    if shape is None:
        shape = args[0] if args else None
    if kwargs.get("order", "C") != "C" or shape is None:
        raise UnsupportedOperationError("np.reshape on quantities supports only a shape, in C order")
    return a.reshape(shape)


def _np_transpose(a, axes=None):
    return a.transpose(axes)


def _np_size(a, axis=None):
    from ._array import _np_size as real_size

    return real_size(a, axis=axis)


_HANDLED = {
    np.sum: _np_sum, np.mean: _np_mean, np.cumsum: _np_cumsum, np.max: ComplexQuantityArray.max,
    np.amax: ComplexQuantityArray.max, np.min: ComplexQuantityArray.min, np.amin: ComplexQuantityArray.min,
    np.dot: _np_dot, np.stack: _np_stack, np.concatenate: _np_concatenate,
    np.reshape: _np_reshape, np.transpose: _np_transpose, np.ndim: lambda a: a.ndim, np.shape: lambda a: a.shape,
    np.size: _np_size, np.conjugate: lambda a: a.conjugate(),
}


# ======================================================================================================================
# Construction
# ======================================================================================================================
def _walk(seq, depth: int = 0):
    """(shape, flat leaves) of a nested sequence (lists, tuples, arrays of numbers or objects), read before any
    ``np.array(..., dtype=object)`` (which would call the refused conversions of the complex quantities)."""
    if depth > 64:
        raise InputError("errorcalculus.array: the sequence is nested too deeply")
    if isinstance(seq, (QuantityArray, ComplexQuantityArray)):
        raise InputError("errorcalculus.array expects quantities and numbers, not arrays of quantities (use np.stack "
                         "or np.concatenate)")
    if isinstance(seq, np.ndarray) and type(seq) is not np.ndarray:
        # a subclass (np.matrix, a masked array...): read as NumPy reads it in a sequence, as the real ``array`` does,
        # without its subclass (a row of a matrix is a matrix again); a masked element is refused
        seq = np.asarray(_real.unmasked(seq))
    if isinstance(seq, np.ndarray) and seq.dtype.kind == "b":
        # the booleans of a boolean array: Python booleans, the numbers 1 and 0, as the real ``array`` reads them (a
        # NumPy boolean alone in a sequence stays refused, as there)
        return seq.shape, [bool(x) for x in seq.reshape(-1).tolist()]
    if isinstance(seq, np.ndarray) and seq.ndim == 0:
        return (), [seq[()]]
    if isinstance(seq, (list, tuple, np.ndarray)):
        items = list(seq)
        if not items:
            return (0,), []
        subs = [_walk(e, depth + 1) for e in items]
        shape0 = subs[0][0]
        if any(s[0] != shape0 for s in subs):
            raise InputError("errorcalculus.array: the sequence is ragged (its elements have different shapes)")
        return (len(items),) + shape0, [x for s in subs for x in s[1]]
    return (), [seq]


def _complex_array(seq) -> ComplexQuantityArray:
    """``array`` of a sequence that holds a complex number or a complex quantity: the parts separated first, each an
    exact constant where it is a number (a real quantity or number has the imaginary part +0)."""
    shape, leaves = _walk(seq)
    m = None
    for e in leaves:
        for mm in _quantities(e):
            if m is None:
                m = mm
            elif mm is not m:
                raise ModelMismatchError("these quantities belong to two different models")
    if m is None:
        raise InputError("no quantity in the sequence, only numbers, which belong to no model: keep them in a NumPy array, "
                         "np.array([...]), which combines with quantities as exact constants, or declare their errors, "
                         "m.complex_input_array(values, std=..., pseudo_variance=...)")
    if m._cert:
        raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; declare "
                               "the model without certified=True")
    U = np.empty(len(leaves), dtype=object)
    V = np.empty(len(leaves), dtype=object)
    for i, e in enumerate(leaves):
        if isinstance(e, ComplexQuantity):
            U[i], V[i] = e._u, e._v
        elif isinstance(e, Quantity):
            U[i], V[i] = e, _const(m, 0.0, _EMPTY)
        elif isinstance(e, (complex, np.complexfloating)) and not isinstance(e, bool):
            c = complex(e)
            if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                raise NonFiniteError(f"a number is not finite ({c!r})")
            U[i], V[i] = c.real, c.imag
        elif _is_number(e):                            # the numbers of the real ``array``: True and False are 1 and 0
            x = _to_float(e, InputError)
            if not math.isfinite(x):
                raise NonFiniteError(f"a number is not finite ({x!r})")
            U[i], V[i] = x, 0.0
        else:
            raise InputError("an array of complex quantities may contain only complex quantities, quantities and "
                             "numbers")
    return _cpair(QuantityArray._from_quantities(U.reshape(shape), m),
                  QuantityArray._from_quantities(V.reshape(shape), m))


def array(seq):
    """A :class:`QuantityArray` from a (nested) sequence of quantities and numbers, or a :class:`ComplexQuantityArray`
    when the sequence holds a complex quantity or a complex number. A number is an exact constant, and one element at
    least must be a quantity."""
    if issubclass(type(seq), ComplexQuantityArray):
        return seq
    if not issubclass(type(seq), QuantityArray) and _real._stored_complex(seq):
        return _complex_array(seq)
    return _real_array(seq)


def _broadcast_qa(x: QuantityArray, shape: tuple) -> QuantityArray:
    if x.shape == shape:
        return x
    return x._gather(np.broadcast_to(x._positions(), shape))


def complex_quantity_array(re, im) -> ComplexQuantityArray:
    """``complex_quantity`` when a part is an array: the two parts broadcast together; numbers are exact constants
    (signs of zero kept)."""
    for p, what in ((re, "re"), (im, "im")):
        if isinstance(p, (ComplexQuantity, ComplexQuantityArray, complex, np.complexfloating)) or _real.has_complex(p):
            raise InputError(f"complex_quantity: {what} must be real quantities or real numbers, got a complex number")
    m = _model_of_all((re, im))
    if m is None:
        raise InputError("complex_quantity needs at least one real quantity (two arrays of numbers make a complex "
                         "array)")
    if m._cert:
        raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; declare "
                               "the model without certified=True")
    for p, what in ((re, "re"), (im, "im")):
        _check_named(p, what)                          # an integer beyond the floats: refused by name
    def part(p, what):
        _refuse_signaling_nan(p)
        try:
            if isinstance(p, (list, tuple)) and not _holds_quantity(p):
                p = np.asarray(p, dtype=float)
            return _as_qa(p, m)
        except ErrorCalculusError:
            raise
        except (TypeError, ValueError, OverflowError):
            raise InputError(f"{what} must be an array of real numbers") from None

    u, v = part(re, "re"), part(im, "im")
    try:
        shape = np.broadcast_shapes(u.shape, v.shape)
    except ValueError:
        raise InputError(f"complex_quantity: parts of shapes {u.shape} and {v.shape} cannot be broadcast "
                         "together") from None
    for x in (u, v):
        if not np.all(np.isfinite(x._v)):
            raise NonFiniteError("complex_quantity: a number is not finite")
    return _cpair(_broadcast_qa(u, shape), _broadcast_qa(v, shape))


def complex_input_array(m, values, *, std=None, variance=None, pseudo_variance, bias=None, name=None):
    """n independent complex inputs (one group of rank ≤ 2 per element, named ``name[i,j]``), the parameters broadcast
    to the shape of ``values``; every element is checked before anything is registered (atomic). Booleans are the
    numbers 1 and 0, as for the real ``input_array``."""
    if m._cert:
        raise UncertifiedError("certified mode: the sharps of a complex input come from a floating-point factor of its "
                               "covariance and are not certified; declare the model without certified=True")
    if (std is None) == (variance is None):
        raise InputError("give exactly one of std= and variance=")
    vals = _numbers(values, "values")
    shape = vals.shape

    def spread(p, what):
        a = _numbers(p, what, real=True)
        try:
            return np.broadcast_to(a, shape)
        except ValueError:
            raise InputError(f"{what} of shape {a.shape} does not broadcast to the shape {shape} of values") from None

    sd = spread(std, "std") if std is not None else None
    var = spread(variance, "variance") if variance is not None else None
    pv = _numbers(pseudo_variance, "pseudo_variance")
    try:
        pv = np.broadcast_to(pv, shape)
    except ValueError:
        raise InputError(f"pseudo_variance of shape {pv.shape} does not broadcast to the shape {shape} of "
                         "values") from None
    if bias is not None:
        if m._order == 1:
            raise FirstOrderError("a first-order model does not propagate biases; declare the model with order=2 to "
                                  "give an input a bias")
        bz = _numbers(bias, "bias")
        try:
            bz = np.broadcast_to(bz, shape)
        except ValueError:
            raise InputError(f"bias of shape {bz.shape} does not broadcast to the shape {shape} of values") from None
    elif m._order == 2 and m._require_bias:
        raise MissingBiasError("this model was built with require_bias=True: declare bias= for every input")
    idxs = list(np.ndindex(shape))
    # every element checked first (the factor included): nothing is registered when one of them is refused
    plans = []
    for ix in idxs:
        z = _c._complex_number(vals[ix], "values")
        gs, k = _c._spread(None if sd is None else float(sd[ix]), None if var is None else float(var[ix]))
        p = _c._complex_number(pv[ix], "pseudo_variance")
        _c._factor(gs, k, p)
        b = None if bias is None else _c._complex_number(bz[ix], "bias")
        plans.append((ix, z, b))
    def derived(base):
        names = [f"{base}[{','.join(str(i) for i in ix)}]" if ix else f"{base}[()]" for ix in idxs]
        every = [base]
        for nm in names:
            every += [nm, f"{nm}.re", f"{nm}.im", f"{nm}[0]", f"{nm}[1]"]
        return names, every

    if name is None:                                   # the first free z<i> whose derived names are free too
        i = 0
        while True:
            names, every = derived(f"z{i}")
            if not any(n in m._names for n in every):
                break
            i += 1
        base = f"z{i}"
    else:
        base = _c._check_name(name)
        names, every = derived(base)
    m._reserve(every)
    m._names.add(base)
    U = np.empty(shape, dtype=object)
    V = np.empty(shape, dtype=object)
    for (ix, z, b), nm in zip(plans, names):
        F = _c.complex_input(m, z, std=None if sd is None else float(sd[ix]),
                             variance=None if var is None else float(var[ix]), pseudo_variance=complex(pv[ix]),
                             bias=b, name=nm)
        U[ix], V[ix] = F._u, F._v
    if not idxs:
        e = _as_qa(np.zeros(shape), m)
        return _cpair(e, e)
    return _cpair(QuantityArray._from_quantities(U, m), QuantityArray._from_quantities(V, m))


def _numbers(o, what: str, real: bool = False) -> np.ndarray:
    """An array of finite numbers (complex allowed unless ``real``); quantities refused; booleans are 1 and 0, as for
    the real ``input_array``; an integer beyond the floats is refused by name."""
    if isinstance(o, (Quantity, QuantityArray, ComplexQuantity, ComplexQuantityArray)) or _holds_quantity(o):
        raise InputError(f"{what} must be numbers, not quantities")
    _check_named(o, what)
    try:
        a = np.asarray(o)
    except (TypeError, ValueError, OverflowError):
        kind = "real numbers" if real else "numbers"
        raise InputError(f"{what} must be an array of {kind}") from None
    if a.dtype.kind == "b":
        a = a.astype(float)
    if a.dtype.kind not in ("iuf" if real else "iufc"):
        if real and a.dtype.kind == "c":
            raise InputError(f"{what} must be real numbers")
        raise InputError(f"{what} must be numbers")
    if not np.all(np.isfinite(a)):
        raise InputError(f"{what} must be finite")
    if real and np.any(a < 0):
        raise InputError(f"{what} must be non-negative")
    return a


_real.COMPLEX_CLASSES = (ComplexQuantity, ComplexQuantityArray)


# ======================================================================================================================
# Vectorised paths (S35): the same rules as the scalar calculus, computed on the whole array; parity G68 up to the
# roundings (values bit for bit, sharps and biases to the last bits). Taken only when every element is ordinary; any
# other call goes element by element (the scalar calculus, which stays the reference).
# ======================================================================================================================
VECTORISED = True


class _Fallback(Exception):
    """An element that the vectorised path does not treat: the call goes element by element."""


def _const_mask(x: QuantityArray) -> np.ndarray:
    """The elements that depend on no source (the scalar ``_is_const``: no dependency, empty sharp, no bias)."""
    c = ~_dep_mask(x) & ~np.any(x._S != 0.0, axis=-1)
    if x._A is not None:
        c = c & (x._A == 0.0)
    return c


def _remake(q: QuantityArray, A=None, K=None, D=None) -> QuantityArray:
    """q with its bias, its curvature terms by source or its dependency replaced (finiteness checked)."""
    return QuantityArray._make(q._m, q._v, q._S, q._sup, q._A if A is None else A, q._Z, q._zg, q._B, q._bg,
                               q._K if K is None else K, D=q._D if D is None else D)


def _wide_engine(x: QuantityArray, y: QuantityArray, f, fx, fy, fxx, fxy) -> QuantityArray:
    """A part of a holomorphic function of x + iy, element by element (the scalar ``_binary`` with ``wide``): the
    linear terms by the real engine, then the half curvature ½fxx(Γ[x] − Γ[y]) + fxy·Γ[x, y] on the bias, and its
    terms by source under ``bias_breakdown``."""
    q = _engine(x, y, f, fx, fy, 0.0, 0.0, 0.0, linear=True)
    m = q._m
    if m._order == 1:
        return q
    shape = q.shape
    sup = q._sup
    k = len(sup)
    Sx = np.broadcast_to(_expand(x._S, x._sup, sup), shape + (k,))
    Sy = np.broadcast_to(_expand(y._S, y._sup, sup), shape + (k,))
    fxx = np.broadcast_to(fxx, shape)
    fxy = np.broadcast_to(fxy, shape)
    with np.errstate(all="ignore"):
        dd = Sx * Sx - Sy * Sy
        cc = Sx * Sy
        d = np.sum(dd, axis=-1)
        c = np.sum(cc, axis=-1)
        t1 = np.where(d != 0.0, 0.5 * fxx * d, 0.0)
        t2 = np.where(c != 0.0, fxy * c, 0.0)
        hc = t1 + t2
        # the elements where these sums may lose bits (cancellation, or squares, products below the normal floats):
        # the exact computation of the scalar (``_core._scaled_half``) for them
        tol = 2.0 ** -44
        e = (k + 2) * 2.0 ** -53
        # the error of each dd_k is that of two rounded squares, of the order of u(Sx_k² + Sy_k²), not of |dd_k|
        loose = ((e * np.sum(Sx * Sx + Sy * Sy, axis=-1) * np.abs(0.5 * fxx)
                  + e * np.sum(np.abs(cc), axis=-1) * np.abs(fxy)
                  + 2.0 ** -53 * (np.abs(t1) + np.abs(t2))) > tol * np.abs(hc))
        small = np.any((np.abs(Sx) < 2.0 ** -480) & (Sx != 0.0), axis=-1) | np.any(
            (np.abs(Sy) < 2.0 ** -480) & (Sy != 0.0), axis=-1)
        for tt in (hc, t1, t2):                        # a term exactly zero is not an underflow
            small |= (tt != 0.0) & (np.abs(tt) < 2.0 ** -960)
        # φ″ outside [2^-480, 2^480] (½φ″ of a subnormal loses bits), as the scalar ``_float_half``
        fbad = np.zeros(shape, dtype=bool)
        for ff in (fxx, fxy):
            fbad |= (ff != 0.0) & ((np.abs(ff) < 2.0 ** -480) | (np.abs(ff) > 2.0 ** 480))
        small |= fbad
        live = np.any(Sx != 0.0, axis=-1) | np.any(Sy != 0.0, axis=-1)
        redo = live & (loose | small) & ((fxx != 0.0) | (fxy != 0.0))
        # an exact zero (circular inputs): no shared source and the same moduli of the sharps in x and y, so that
        # Γ[x] − Γ[y] and Γ[x, y] are exactly 0, as the scalar computes them
        cand = redo & (hc == 0.0) & ~small & np.all(cc == 0.0, axis=-1)
        if np.any(cand):
            same = np.all(np.sort(np.abs(Sx[cand]), axis=-1) == np.sort(np.abs(Sy[cand]), axis=-1), axis=-1)
            exact0 = np.zeros(redo.shape, dtype=bool)
            exact0[cand] = same
            redo = redo & ~exact0
        K = None
        if m._bb:
            k1 = np.where(dd != 0.0, 0.5 * fxx[..., None] * dd, 0.0)
            k2 = np.where(cc != 0.0, fxy[..., None] * cc, 0.0)
            kt = k1 + k2
            # a term by source as the scalar computes it (within 2^-44): where the float form may lose bits
            kerr = (2.0 ** -52 * (np.abs(0.5 * fxx[..., None]) * (Sx * Sx + Sy * Sy) + np.abs(fxy[..., None] * cc))
                    + 2.0 ** -53 * (np.abs(k1) + np.abs(k2)))
            ksmall = ((np.abs(Sx) < 2.0 ** -480) & (Sx != 0.0)) | ((np.abs(Sy) < 2.0 ** -480) & (Sy != 0.0)) | (
                (np.abs(Sx) > 2.0 ** 480) | (np.abs(Sy) > 2.0 ** 480))
            for tt in (kt, k1, k2):
                ksmall |= (tt != 0.0) & (np.abs(tt) < 2.0 ** -960)
            ksmall |= fbad[..., None]
            kredo = ((Sx != 0.0) | (Sy != 0.0)) & ((kerr > 2.0 ** -44 * np.abs(kt)) | ksmall) & (
                (fxx[..., None] != 0.0) | (fxy[..., None] != 0.0))
            K = q._K + kt
    if np.any(redo):
        hc = np.array(hc)
        for i in zip(*np.nonzero(redo)):
            sx = {j: float(Sx[i][j]) for j in np.nonzero(Sx[i])[0]}
            sy = {j: float(Sy[i][j]) for j in np.nonzero(Sy[i])[0]}
            hc[i] = _scaled_half(float(fxx[i]), float(fxy[i]), sx, sy)
    if K is not None and np.any(kredo):
        K = np.array(K)
        for ij in zip(*np.nonzero(kredo)):
            i = ij[:-1]
            K[ij] = q._K[ij] + _scaled_half(float(fxx[i]), float(fxy[i]), {0: float(Sx[ij])}, {0: float(Sy[ij])})
    with np.errstate(all="ignore"):
        A = q._A + hc
    if not np.all(np.isfinite(A)) or (K is not None and not np.all(np.isfinite(K))):
        raise _Fallback
    return _remake(q, A=A, K=K)


def _dense_enough(*parts) -> bool:
    """The vectorised path pays every source of the support for every element: it is taken when the supports are
    small (at most 256 sources) or the sharps dense (a quarter of non-zero coefficients at least)."""
    k = len(set().union(*(p._sup for p in parts if isinstance(p, QuantityArray))))
    if k <= 256:
        return True
    nnz = sum(int(np.count_nonzero(p._S)) for p in parts if isinstance(p, QuantityArray))
    size = max((p.size for p in parts if isinstance(p, QuantityArray)), default=0)
    return nnz >= 0.25 * size * k


def _fast_function(name: str, A: ComplexQuantityArray):
    """φ(A), φ holomorphic, when no element lies on the real axis (a non-zero imaginary part: off the cuts and the
    rule of the real axis) nor at a pole of tan or tanh, with φ, φ′, φ″ finite and φ′, φ″ far above the smallest
    floats; None otherwise."""
    m = A._u._m
    if m._pair is not None or m._cert or A.ndim == 0 or A.size == 0 or not _dense_enough(A._u, A._v):
        return None
    u, v = A._u._v.reshape(-1), A._v._v.reshape(-1)
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v)) and np.all(v != 0.0)):
        return None
    n = A.size
    f = np.empty(n, dtype=np.complex128)
    f1 = np.empty(n, dtype=np.complex128)
    f2 = np.empty(n, dtype=np.complex128)
    for i in range(n):
        z = complex(float(u[i]), float(v[i]))
        if name in ("tan", "tanh"):
            yy, xx = (z.real, -z.imag) if name == "tan" else (z.imag, z.real)
            if _c._near_pole(yy, xx):
                return None
        try:
            f[i], f1[i], f2[i] = _c._finite_derivs(name, z, m._order)
        except NonFiniteError:
            return None
        if _wide_complex.small(name, z, complex(f1[i]), None if m._order == 1 else complex(f2[i])):
            return None                                # a derivative that may be inaccurate: element by element
    s = A.shape
    f, f1, f2 = f.reshape(s), f1.reshape(s), f2.reshape(s)
    if m._order == 2 and not (np.all(np.isfinite(f2.real)) and np.all(np.isfinite(f2.imag))):
        return None
    if m._order == 1:
        f2 = np.zeros(s, dtype=np.complex128)
    try:
        re = _wide_engine(A._u, A._v, f.real, f1.real, -f1.imag, f2.real, -f2.imag)
        im = _wide_engine(A._u, A._v, f.imag, f1.imag, f1.real, f2.imag, f2.real)
    except (_Fallback, NonFiniteError):
        return None
    return _cpair(re, im)


def _fast_parts(o, m):
    """(re, im) of an operand of the vectorised arithmetic: QuantityArray or float ndarray; im None for a real operand;
    _Fallback for an operand that goes element by element (a sequence, an object array, a non-finite number)."""
    if isinstance(o, ComplexQuantityArray):
        return o._u, o._v
    if isinstance(o, QuantityArray):
        return o, None
    if isinstance(o, ComplexQuantity):
        return _as_qa_scalar(o._u, m), _as_qa_scalar(o._v, m)
    if isinstance(o, Quantity):
        return _as_qa_scalar(o, m), None
    if isinstance(o, (complex, np.complexfloating)):
        c = complex(o)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise _Fallback
        return np.array(c.real), np.array(c.imag)
    if isinstance(o, (bool, np.bool_)):
        raise _Fallback
    if isinstance(o, int) and not -2 ** 63 <= o < 2 ** 63:
        raise _Fallback                                # an object array element by element (refused there)
    if isinstance(o, (float, int, np.floating, np.integer)):
        x = float(o)
        if not math.isfinite(x):
            raise _Fallback
        return np.array(x), None
    if isinstance(o, np.ndarray) and o.dtype.kind in "iufc":
        if not np.all(np.isfinite(_real.unmasked(o))):
            raise _Fallback
        if o.dtype.kind == "c":                        # np.array, not ascontiguousarray: a 0-d part stays 0-d
            return np.array(o.real, dtype=float), np.array(o.imag, dtype=float)
        return o.astype(float), None
    raise _Fallback


def _qa_scale(x: QuantityArray, c: np.ndarray) -> QuantityArray:
    """c·x element by element, c numbers (the scalar ``_times``): exact; 0·x is the constant 0."""
    with np.errstate(all="ignore"):
        f = x._v * c
    q = _engine(x, None, f, np.broadcast_to(c, f.shape), 0.0, 0.0, 0.0, 0.0, linear=True)
    zero = np.broadcast_to(c == 0.0, q.shape)
    if np.any(zero):
        q = _remake(q, D=q._D & ~zero)
    return q


def _qa_mul(x: QuantityArray, y: QuantityArray) -> QuantityArray:
    """x·y element by element (the scalar ``_prod``: a constant factor multiplies as a number, 0·x is the constant 0)."""
    q = x * y
    zero = np.broadcast_to((_const_mask(x) & (x._v == 0.0)), q.shape) | np.broadcast_to(
        (_const_mask(y) & (y._v == 0.0)), q.shape)
    if np.any(zero):
        q = _remake(q, D=q._D & ~zero)
    return q


def _P(p, q):
    if isinstance(p, QuantityArray) and isinstance(q, QuantityArray):
        return _qa_mul(p, q)
    if isinstance(p, QuantityArray):
        return _qa_scale(p, q)
    if isinstance(q, QuantityArray):
        return _qa_scale(q, p)
    raise _Fallback                                    # a product of two numbers: element by element


def _lin(p, q, sign: float):
    """p ± q for parts (QuantityArray or numbers): the scalar ``_linear`` / ``_shift``."""
    if isinstance(p, QuantityArray) and isinstance(q, QuantityArray):
        return p + q if sign > 0 else p - q
    if isinstance(p, QuantityArray):
        return p + q if sign > 0 else p - q
    if isinstance(q, QuantityArray):
        return p + q if sign > 0 else p - q
    raise _Fallback


def _fast_arith(op: str, a, b):
    """a op b (add, sub, mul) part by part on whole arrays; None when an operand or an element is not ordinary."""
    try:
        m = _model_of_all((a, b))
        if m is None or m._pair is not None or m._cert:
            return None
        ar, ai = _fast_parts(a, m)
        br, bi = _fast_parts(b, m)
        if not _dense_enough(ar, ai, br, bi):
            return None
        shape = np.broadcast_shapes(np.shape(ar.values if isinstance(ar, QuantityArray) else ar),
                                    np.shape(br.values if isinstance(br, QuantityArray) else br))
        if not shape:
            return None
        if op == "mul":
            if ai is None:
                re, im = _P(ar, br), (None if bi is None else _P(ar, bi))
            elif bi is None:
                re, im = _P(ar, br), _P(ai, br)
            else:
                re, im = _P(ar, br) - _P(ai, bi), _P(ar, bi) + _P(ai, br)
        else:
            sign = 1.0 if op == "add" else -1.0
            re = _lin(ar, br, sign)
            if ai is None:
                im = bi if sign > 0 else (None if bi is None else -bi)
            elif bi is None:
                im = ai
            else:
                im = _lin(ai, bi, sign)
        if im is None:
            return None
        parts = []
        for p in (re, im):
            if not isinstance(p, QuantityArray):
                p = _as_qa(np.array(np.broadcast_to(p, shape), dtype=float), m)
            parts.append(_broadcast_qa(p, shape))
        return _cpair(*parts)
    except (_Fallback, ValueError, NonFiniteError, DomainError):
        return None
