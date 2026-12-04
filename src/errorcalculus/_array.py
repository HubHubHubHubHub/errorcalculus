"""Arrays of quantities with dense storage, and the NumPy protocols (private module).

A :class:`QuantityArray` stores its sharp densely, ``(*shape, k)`` on a local support of k sources, its bias
``(*shape,)`` (second order), and the same structural information as scalar quantities (groups whose bias was assumed
to be zero; bias breakdown). The propagation rules are those of the scalar engine, element by element,
with NumPy broadcasting; results agree with the scalar (sparse) engine to rounding (guarantee G16).
"""

from __future__ import annotations

import numbers
import operator
import weakref

import numpy as np

from . import _ext, _rules
from ._core import (
    Model,
    Quantity,
    _apply_binary,
    _apply_unary,
    _is_number,
    _new,
    contributions,
)
from .errors import (
    DomainError,
    FirstOrderError,
    InputError,
    ModelMismatchError,
    NonDifferentiableError,
    NonFiniteError,
    UnsupportedOperationError,
)

_EMPTY_IDX = np.zeros(0, dtype=np.intp)


def _ro(a):
    a = np.asarray(a)
    if a.flags.writeable:
        a.setflags(write=False)
    return a


def _expand(M: np.ndarray, sup_from: np.ndarray, sup_to: np.ndarray, dtype=float) -> np.ndarray:
    """Re-express the trailing axis of M (indexed by sup_from) on the larger support sup_to."""
    if sup_from.shape == sup_to.shape and np.array_equal(sup_from, sup_to):
        return M
    out = np.zeros(M.shape[:-1] + (len(sup_to),), dtype=dtype)
    if len(sup_from):
        out[..., np.searchsorted(sup_to, sup_from)] = M
    return out


def _partner(m: Model, T: np.ndarray, sup: np.ndarray) -> np.ndarray:
    """T, or, in the private paired mode of the model (sources u, v; see ``_core._form_dot``), T with its trailing
    axis re-indexed so that position j holds the coefficient of the partner of sup[j] (0 if the partner is not in
    sup). Then Σ_j S[..., j]·_partner(T)[..., j] is the form <S, T>_P = S_u T_v + S_v T_u that feeds A. Every dense
    contraction of sharps that feeds A goes through this function (engine, matmul, linalg)."""
    if m._pair is None:
        return T
    u, v = m._pair
    pos = {int(s): j for j, s in enumerate(np.asarray(sup).tolist())}
    out = np.zeros(T.shape)
    for s, j in pos.items():
        p = v if s == u else (u if s == v else None)
        if p is not None and p in pos:
            out[..., j] = T[..., pos[p]]
    return out


def _union(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape == b.shape and np.array_equal(a, b):
        return a
    return np.union1d(a, b).astype(np.intp)


def _m0(d, X, nonzero=None):
    """d·X, with 0 where the operand is exactly zero (``nonzero`` False; by default X == 0) or the derivative is
    exactly zero, so that inf·0 never gives nan. The mask mirrors the scalar engine, which skips exactly the same
    terms (zero derivatives, pruned coefficients, zero bias, empty sharp)."""
    with np.errstate(all="ignore"):
        r = d * X
    if not np.all(np.isfinite(r)):
        r = np.where((X != 0 if nonzero is None else nonzero) & (d != 0), r, 0.0)
    return r


def _check_finite(v, S, A, B, K):
    if not np.all(np.isfinite(v)):
        raise NonFiniteError("a value is not finite (overflow)")
    if not np.all(np.isfinite(S)):
        raise NonFiniteError("a coefficient of the sharp is not finite (overflow)")
    if A is not None and not np.all(np.isfinite(A)):
        raise NonFiniteError("a bias is not finite (overflow)")
    if B is not None and (not np.all(np.isfinite(B)) or not np.all(np.isfinite(K))):
        raise NonFiniteError("a term of the bias breakdown is not finite (overflow)")


class QuantityArray:
    """An array of quantities with errors (same semantics as :class:`Quantity`, element by element).

    Attributes ``values``, ``gamma``, ``std`` and ``bias`` are read-only ``ndarray`` (``bias`` raises
    :class:`FirstOrderError` at order 1). Arithmetic, the elementary functions, ``@``, ``sum``, ``mean`` and the
    NumPy functions ``np.sum, np.mean, np.dot, np.matmul, np.stack, np.concatenate, np.reshape, np.transpose,
    np.linalg.solve, np.linalg.inv, np.linalg.det`` are supported; any other NumPy function raises
    :class:`UnsupportedOperationError` (never a silent conversion to float).
    """

    __slots__ = ("_m", "_v", "_S", "_sup", "_A", "_Z", "_zg", "_B", "_bg", "_K", "_objs")
    __hash__ = None
    __array_priority__ = 1000

    def __init__(self, *args, **kwargs):
        raise TypeError("QuantityArray objects are created by Model.input_array, Model.correlated(as_array=True), "
                        "errorcalculus.array or by operations")

    def __setattr__(self, name, value):
        raise AttributeError("QuantityArray objects are immutable")

    def __getstate__(self):
        return tuple(getattr(self, k) for k in QuantityArray.__slots__)

    def __setstate__(self, state):
        for k, v in zip(QuantityArray.__slots__, state):
            if isinstance(v, np.ndarray) and v.dtype != object:
                v = _ro(v)
            object.__setattr__(self, k, v)

    # --- construction -------------------------------------------------------------------------------------------
    @staticmethod
    def _make(m: Model, v, S, sup, A, Z, zg, B, bg, K, objs=None, check=True) -> QuantityArray:
        v = np.asarray(v, dtype=float)
        if check:
            _check_finite(v, S, A, B, K)
        qa = object.__new__(QuantityArray)
        st = object.__setattr__
        st(qa, "_m", m)
        st(qa, "_v", _ro(v))
        st(qa, "_S", _ro(S))
        st(qa, "_sup", _ro(np.asarray(sup, dtype=np.intp)))
        st(qa, "_A", None if A is None else _ro(np.asarray(A, dtype=float)))
        st(qa, "_Z", _ro(Z))
        st(qa, "_zg", _ro(np.asarray(zg, dtype=np.intp)))
        st(qa, "_B", None if B is None else _ro(B))
        st(qa, "_bg", _ro(np.asarray(bg, dtype=np.intp)))
        st(qa, "_K", None if K is None else _ro(K))
        st(qa, "_objs", objs)
        return qa

    @staticmethod
    def _from_quantities(objs: np.ndarray, model: Model | None = None) -> QuantityArray:
        """Dense array from an object array of quantities (and numbers, taken as exact)."""
        flat = list(objs.ravel())
        for q in flat:
            if isinstance(q, Quantity):
                if model is None:
                    model = q._m
                elif q._m is not model:
                    raise ModelMismatchError("these quantities belong to two different models")
            elif not _is_number(q):
                raise InputError("an array of quantities may contain only quantities and numbers")
        if model is None:
            raise InputError("no quantity in the sequence: use a NumPy array")
        qs = [q for q in flat if isinstance(q, Quantity)]
        sup = np.array(sorted(set().union(*[q._s.keys() for q in qs],
                                          *[(q._kappa or {}).keys() for q in qs])), dtype=np.intp)
        zg = np.array(sorted(set().union(*[q._z for q in qs])), dtype=np.intp)
        col = {k: j for j, k in enumerate(sup.tolist())}
        zcol = {g: j for j, g in enumerate(zg.tolist())}
        N = len(flat)
        v = np.empty(N)
        S = np.zeros((N, len(sup)))
        Z = np.zeros((N, len(zg)), dtype=bool)
        order2 = model._order == 2
        A = np.zeros(N) if order2 else None
        bb = model._bb
        if bb:
            bg = np.array(sorted(set().union(*[q._beta.keys() for q in qs])), dtype=np.intp)
            bcol = {g: j for j, g in enumerate(bg.tolist())}
            B = np.zeros((N, len(bg)))
            K = np.zeros((N, len(sup)))
        else:
            bg, B, K = _EMPTY_IDX, None, None
        for i, q in enumerate(flat):
            if not isinstance(q, Quantity):
                v[i] = float(q)
                continue
            v[i] = q._v
            for k, c in q._s.items():
                S[i, col[k]] = c
            for g in q._z:
                Z[i, zcol[g]] = True
            if order2:
                A[i] = q._a
            if bb:
                for g, c in q._beta.items():
                    B[i, bcol[g]] = c
                for k, c in q._kappa.items():
                    K[i, col[k]] = c
        shape = objs.shape
        keep = objs if all(isinstance(q, Quantity) for q in flat) else None
        if keep is not None:
            keep = keep.copy()
            keep.setflags(write=False)
        return QuantityArray._make(
            model, v.reshape(shape), S.reshape(shape + (len(sup),)), sup,
            None if A is None else A.reshape(shape), Z.reshape(shape + (len(zg),)), zg,
            None if B is None else B.reshape(shape + (len(bg),)), bg,
            None if K is None else K.reshape(shape + (len(sup),)), objs=keep)

    # --- readings -----------------------------------------------------------------------------------------------
    @property
    def model(self) -> Model:
        return self._m

    @property
    def shape(self) -> tuple:
        return self._v.shape

    @property
    def ndim(self) -> int:
        return self._v.ndim

    @property
    def size(self) -> int:
        return self._v.size

    @property
    def values(self) -> np.ndarray:
        return self._v

    @property
    def gamma(self) -> np.ndarray:
        with np.errstate(over="ignore", under="ignore"):
            g = np.sum(self._S * self._S, axis=-1)
        if not np.all(np.isfinite(g)):
            raise NonFiniteError("Γ is not finite (overflow)")
        if not _tame(self._S):
            # a normal sum of squares below the normal range lost their digits: recomputed exactly there
            k = self._S.shape[-1]
            a = np.abs(self._S)
            lost = (g < k * 2.0**-1000) & np.any((a > 0.0) & (a < 2.0**-511), axis=-1)
            if np.any(lost):
                g = np.array(g)
                for ix in map(tuple, np.argwhere(lost)):
                    g[ix] = _ext.xval(_ext.xsq([float(v) for v in self._S[ix] if v]))
        return _ro(g)

    @property
    def std(self) -> np.ndarray:
        """√Γ entry by entry, as scaled norms (correct even where Γ over- or underflows);
        :class:`~errorcalculus.NonFiniteError` where √Γ exceeds the largest float."""
        r = self._std_norm()
        if not np.all(np.isfinite(r)):
            raise NonFiniteError("a standard deviation is not finite (overflow)")
        return r

    def _std_norm(self) -> np.ndarray:
        # scaled norm: representable even where Γ over- or underflows (inf beyond the largest float)
        M = np.max(np.abs(self._S), axis=-1, initial=0.0)
        safe = np.where(M > 0, M, 1.0)
        with np.errstate(over="ignore"):
            r = M * np.sqrt(np.sum((self._S / safe[..., None]) ** 2, axis=-1))
        return _ro(r)

    @property
    def bias(self) -> np.ndarray:
        if self._A is None:
            raise FirstOrderError("a first-order model does not propagate biases: declare the model with order=2 "
                                  "to obtain A")
        return self._A

    def cov(self) -> np.ndarray:
        """Matrix of Γ of the flattened array (N × N), symmetrised explicitly."""
        S = self._S.reshape(self.size, -1)
        with np.errstate(all="ignore"):
            M = S @ S.T
            M = 0.5 * (M + M.T)
        if not np.all(np.isfinite(M)):
            raise NonFiniteError("the covariance matrix is not finite (overflow)")
        from ._core import _exact_small_entries, _rows_as_sharps
        return _exact_small_entries(M, S, _rows_as_sharps(S))    # a normal sum of products that underflowed one by one

    def summary(self, *, scale: float = 1.0) -> list:
        return [q.summary(scale=scale) for q in self._tolist_flat()]

    def __repr__(self) -> str:
        if self._A is None:
            return f"QuantityArray(values={self._v.tolist()!r}, std={self._std_norm().tolist()!r})"
        return (f"QuantityArray(values={self._v.tolist()!r}, std={self._std_norm().tolist()!r}, "
                f"bias={self._A.tolist()!r})")

    # --- elements -----------------------------------------------------------------------------------------------
    def _element(self, i: int) -> Quantity:
        """The flat element i, as a scalar quantity (the registered object when the array is made of them)."""
        if self._objs is not None:
            return self._objs.ravel()[i]
        n = self.size
        S = self._S.reshape(n, -1)[i]
        sup = self._sup
        s = {int(sup[j]): float(S[j]) for j in np.flatnonzero(S)}
        a = None if self._A is None else float(self._A.ravel()[i])
        Z = self._Z.reshape(n, -1)[i]
        z = frozenset(int(g) for g in self._zg[Z])
        beta = kappa = None
        if self._B is not None:
            B = self._B.reshape(n, -1)[i]
            K = self._K.reshape(n, -1)[i]
            beta = {int(self._bg[j]): float(B[j]) for j in np.flatnonzero(B)}
            kappa = {int(sup[j]): float(K[j]) for j in np.flatnonzero(K)}
        return _new(self._m, float(self._v.ravel()[i]), s, a, z, beta, kappa)

    def _gather(self, pos: np.ndarray):
        """Array (or quantity, for a 0-d pos) of the flat elements at positions pos."""
        pos = np.asarray(pos)
        if pos.ndim == 0:
            return self._element(int(pos))
        n = self.size
        take = lambda C: None if C is None else C.reshape((n,) + C.shape[self.ndim:])[pos]  # noqa: E731
        objs = None
        if self._objs is not None:
            objs = self._objs.ravel()[pos]
            objs.setflags(write=False)
        return QuantityArray._make(self._m, self._v.ravel()[pos], take(self._S), self._sup, take(self._A),
                                   take(self._Z), self._zg, take(self._B), self._bg, take(self._K), objs=objs,
                                   check=False)

    def _positions(self) -> np.ndarray:
        return np.arange(self.size).reshape(self.shape)

    def __getitem__(self, idx):
        if isinstance(idx, QuantityArray) or isinstance(idx, Quantity):
            raise UnsupportedOperationError("a quantity cannot be used as an index")
        return self._gather(self._positions()[idx])

    def __len__(self) -> int:
        if self.ndim == 0:
            raise UnsupportedOperationError("len() of a 0-d QuantityArray")
        return self.shape[0]

    def __iter__(self):
        if self.ndim == 0:
            raise UnsupportedOperationError("iteration over a 0-d QuantityArray")
        for i in range(self.shape[0]):
            yield self[i]

    def tolist(self):
        """Nested lists of :class:`Quantity` (the registered objects for an array of inputs)."""
        if self.ndim == 0:
            return self._element(0)
        if self.ndim == 1:
            return [self._element(i) for i in range(self.size)]
        return [self[i].tolist() for i in range(self.shape[0])]

    def _tolist_flat(self) -> list:
        return [self._element(i) for i in range(self.size)]

    @property
    def T(self):
        return self._gather(self._positions().T)

    def transpose(self, *axes):
        if len(axes) == 1 and (axes[0] is None or isinstance(axes[0], (tuple, list))):
            axes = axes[0]
        return self._gather(self._positions().transpose(axes or None))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return self._gather(self._positions().reshape(shape))

    def ravel(self):
        return self._gather(np.arange(self.size))

    # --- reductions ---------------------------------------------------------------------------------------------
    def _axes(self, axis) -> tuple:
        nd = self.ndim
        if axis is None:
            return tuple(range(nd))
        if isinstance(axis, numbers.Integral):
            axis = (axis,)
        out = []
        for a in axis:
            a = int(a)
            if not -nd <= a < nd:
                raise InputError(f"axis {a} is out of bounds for an array of dimension {nd}")
            out.append(a % nd)
        return tuple(sorted(set(out)))

    def sum(self, axis=None):
        """Sum (linear, exact rule) over the given axes (all by default)."""
        ax = self._axes(axis)
        red = lambda C: None if C is None else C.sum(axis=ax)  # noqa: E731
        v = self._v.sum(axis=ax)
        res = QuantityArray._make(self._m, v, red(self._S), self._sup, red(self._A), self._Z.any(axis=ax), self._zg,
                                  red(self._B), self._bg, red(self._K))
        return res._element(0) if res.ndim == 0 else res

    def mean(self, axis=None):
        """Mean (linear, exact rule) over the given axes (all by default)."""
        ax = self._axes(axis)
        count = int(np.prod([self.shape[a] for a in ax])) if ax else 1
        if count == 0:
            raise DomainError("mean of an empty array")
        red = lambda C: None if C is None else C.sum(axis=ax) / count  # noqa: E731
        v = self._v.sum(axis=ax) / count
        res = QuantityArray._make(self._m, v, red(self._S), self._sup, red(self._A), self._Z.any(axis=ax), self._zg,
                                  red(self._B), self._bg, red(self._K))
        return res._element(0) if res.ndim == 0 else res

    # --- operators ----------------------------------------------------------------------------------------------
    def __add__(self, o):
        return apply_ufunc(np.add, (self, o))

    def __radd__(self, o):
        return apply_ufunc(np.add, (o, self))

    def __sub__(self, o):
        return apply_ufunc(np.subtract, (self, o))

    def __rsub__(self, o):
        return apply_ufunc(np.subtract, (o, self))

    def __mul__(self, o):
        return apply_ufunc(np.multiply, (self, o))

    def __rmul__(self, o):
        return apply_ufunc(np.multiply, (o, self))

    def __truediv__(self, o):
        return apply_ufunc(np.true_divide, (self, o))

    def __rtruediv__(self, o):
        return apply_ufunc(np.true_divide, (o, self))

    def __pow__(self, o, mod=None):
        if mod is not None:
            raise UnsupportedOperationError("pow with a modulus is not supported on quantities")
        return apply_ufunc(np.power, (self, o))

    def __rpow__(self, o):
        return apply_ufunc(np.power, (o, self))

    def __matmul__(self, o):
        return matmul(self, o)

    def __rmatmul__(self, o):
        return matmul(o, self)

    def __neg__(self):
        return apply_ufunc(np.negative, (self,))

    def __pos__(self):
        return self

    def __abs__(self):
        return apply_ufunc(np.absolute, (self,))

    def __eq__(self, o):
        return apply_ufunc(np.equal, (self, o))

    def __ne__(self, o):
        return apply_ufunc(np.not_equal, (self, o))

    def __lt__(self, o):
        return apply_ufunc(np.less, (self, o))

    def __le__(self, o):
        return apply_ufunc(np.less_equal, (self, o))

    def __gt__(self, o):
        return apply_ufunc(np.greater, (self, o))

    def __ge__(self, o):
        return apply_ufunc(np.greater_equal, (self, o))

    def __bool__(self):
        if self.size != 1:
            raise UnsupportedOperationError("the truth value of an array with more than one element is ambiguous")
        return bool(self._element(0))

    def _refuse(self, *args, **kwargs):
        raise UnsupportedOperationError("this conversion is not supported on quantities with errors (use .values "
                                        "for the nominal values)")

    __float__ = __int__ = __index__ = __complex__ = _refuse
    __floor__ = __ceil__ = __round__ = __trunc__ = _refuse
    __mod__ = __rmod__ = __floordiv__ = __rfloordiv__ = __divmod__ = __rdivmod__ = _refuse

    def __array__(self, dtype=None, copy=None):
        raise UnsupportedOperationError("a QuantityArray does not convert to a NumPy array (use .values for the "
                                        "nominal values)")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return array_ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(self, func, types, args, kwargs):
        impl = _HANDLED.get(func)
        if impl is None:
            raise UnsupportedOperationError(f"the NumPy function {getattr(func, '__name__', func)} is not supported "
                                            "on quantities with errors")
        return impl(*args, **kwargs)


# ======================================================================================================================
# Conversion of operands
# ======================================================================================================================
def _model_of(operands) -> Model:
    m = None
    for o in operands:
        if isinstance(o, (Quantity, QuantityArray)):
            if m is None:
                m = o._m
            elif o._m is not m:
                raise ModelMismatchError("these quantities belong to two different models")
    return m


def _as_qa(o, m: Model) -> QuantityArray:
    """Any operand as a QuantityArray of model m (numbers and ndarray: exact, no source)."""
    if isinstance(o, QuantityArray):
        return o
    if isinstance(o, Quantity):
        return QuantityArray._from_quantities(_obj0(o), m)
    if isinstance(o, np.ndarray) and o.dtype == object:
        return QuantityArray._from_quantities(o, m)
    if isinstance(o, (list, tuple)) and _contains_quantity(o):
        return array(o)
    if o is None or isinstance(o, (str, bytes)):
        raise UnsupportedOperationError(f"unsupported operand of type {type(o).__name__}")
    raw = np.asarray(o)
    if raw.dtype.kind not in "biuf":  # complex, strings, objects: not supported, never truncated
        raise UnsupportedOperationError(f"unsupported operand of dtype {raw.dtype} (real numbers only)")
    v = raw.astype(float)
    sh = v.shape
    bb = m._bb
    return QuantityArray._make(m, v, np.zeros(sh + (0,)), _EMPTY_IDX, np.zeros(sh) if m._order == 2 else None,
                               np.zeros(sh + (0,), dtype=bool), _EMPTY_IDX,
                               np.zeros(sh + (0,)) if bb else None, _EMPTY_IDX, np.zeros(sh + (0,)) if bb else None,
                               check=False)


def _contains_quantity(o) -> bool:
    if isinstance(o, (Quantity, QuantityArray)):
        return True
    if isinstance(o, (list, tuple)):
        return any(_contains_quantity(e) for e in o)
    return False


def _obj0(q: Quantity) -> np.ndarray:
    a = np.empty((), dtype=object)
    a[()] = q
    return a


def _has_sources(x: QuantityArray) -> bool:
    return x._S.shape[-1] > 0


def _exact_mask(x: QuantityArray) -> np.ndarray:
    """Exact zero error (empty sharp and zero bias): the rule of ==."""
    ex = ~np.any(x._S != 0.0, axis=-1)
    if x._A is not None:
        ex &= x._A == 0.0
    return ex


def _errorless_mask(x: QuantityArray) -> np.ndarray:
    """Empty sharp: the criterion of the domain rules, identical at both orders."""
    return ~np.any(x._S != 0.0, axis=-1)


def _check_bias_at(name: str, where, *xs: QuantityArray) -> None:
    """NonFiniteError if an operand carries a bias where the function is not C² (scalar `_singular_exact`)."""
    for x in xs:
        if x._A is not None and np.any(np.broadcast_to(where, np.broadcast_shapes(np.shape(where), x._A.shape))
                                       & (x._A != 0.0)):
            raise NonFiniteError(f"{name}: the bias of an element cannot be propagated at a point where the "
                                 "derivative is infinite or undefined")


# ======================================================================================================================
# Dense engine
# ======================================================================================================================
def _engine(x: QuantityArray, y: QuantityArray | None, f, fx, fy, fxx, fxy, fyy, linear=False, slow=None,
            ext=None) -> QuantityArray:
    """f(x, y) element by element (y None: one argument), with the propagation rules of the sharp and the bias (and of
    its breakdown).

    ``slow`` (a mask, or None) marks the elements where the derivatives given are not to be trusted (outside the ranges
    of ``_rules``); ``ext(index)`` then returns them as pairs (Dx, Dy, Dxx, Dxy, Dyy). Those elements, and the ones
    whose derivatives or forms Γ leave the normal range, are recomputed by the slow path of the scalar engine."""
    m = x._m
    f = np.asarray(f, dtype=float)
    shape = f.shape
    fx = np.asarray(fx, dtype=float)
    two = y is not None and (_has_sources(y) or (y._A is not None and np.any(y._A != 0.0))
                             or (y._B is not None and y._B.shape[-1] > 0) or y._Z.shape[-1] > 0)
    if y is not None and y._m is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    if two:
        fy = np.asarray(fy, dtype=float)
        sup = _union(x._sup, y._sup)
        k = len(sup)
        Sx = np.broadcast_to(_expand(x._S, x._sup, sup), shape + (k,))
        Sy = np.broadcast_to(_expand(y._S, y._sup, sup), shape + (k,))
        S = _m0(fx[..., None], Sx) + _m0(fy[..., None], Sy)
    else:
        sup = x._sup
        k = len(sup)
        Sx = np.broadcast_to(x._S, shape + (k,))
        Sy = None
        S = _m0(fx[..., None], Sx)
    if m._order == 1:
        Zs = np.zeros(shape + (0,), dtype=bool)
        bad = np.zeros(shape, dtype=bool) if slow is None else np.broadcast_to(slow, shape).copy()
        bad |= _irregular(fx, shape)
        if two:
            bad |= _irregular(fy, shape)
        if np.any(bad):
            S, _, _, _ = _patch(m, bad, slow, ext, (fx, fy, fxx, fxy, fyy), sup, _EMPTY_IDX, S, None, None, None,
                                (Sx, None, None, None), (Sy, None, None, None) if two else None)
        return QuantityArray._make(m, f, S, sup, None, Zs, _EMPTY_IDX, None, _EMPTY_IDX, None)
    Ax = np.broadcast_to(x._A, shape)
    A = _m0(fx, Ax)
    Ay = None
    if two:
        Ay = np.broadcast_to(y._A, shape)
        with np.errstate(all="ignore"):         # inf − inf where both terms overflow: recomputed by _patch
            A = A + _m0(fy, Ay)
    forms = None
    if not linear:
        fxx = np.asarray(fxx, dtype=float)
        nzx = np.any(Sx != 0.0, axis=-1)
        Px = _partner(m, Sx, sup)
        with np.errstate(all="ignore"):
            gx = np.sum(Sx * Px, axis=-1)
            curv = _m0(fxx, gx, nzx)
            forms = [(fxx, gx, nzx, Sx, Px, Sx)]
            if two:
                fxy = np.asarray(fxy, dtype=float)
                fyy = np.asarray(fyy, dtype=float)
                nzy = np.any(Sy != 0.0, axis=-1)
                Py = _partner(m, Sy, sup)
                gxy = np.sum(Sx * Py, axis=-1)
                gy = np.sum(Sy * Py, axis=-1)
                curv = curv + 2.0 * _m0(fxy, gxy, nzx & nzy) + _m0(fyy, gy, nzy)
                forms += [(fxy, gxy, nzx & nzy, Sx, Py, Sy), (fyy, gy, nzy, Sy, Py, Sy)]
        A = A + 0.5 * curv
    # structural dependency on groups with an assumed zero bias
    if two:
        zg = _union(x._zg, y._zg)
        Z = (np.broadcast_to(_expand(x._Z, x._zg, zg, bool), shape + (len(zg),))
             | np.broadcast_to(_expand(y._Z, y._zg, zg, bool), shape + (len(zg),)))
    else:
        zg = x._zg
        Z = np.broadcast_to(x._Z, shape + (len(zg),))
    B = K = Bx = By = Kx = Ky = None
    bg = _EMPTY_IDX
    if m._bb:
        Kx = np.broadcast_to(_expand(x._K, x._sup, sup), shape + (k,))
        if two:
            bg = _union(x._bg, y._bg)
            Bx = np.broadcast_to(_expand(x._B, x._bg, bg), shape + (len(bg),))
            By = np.broadcast_to(_expand(y._B, y._bg, bg), shape + (len(bg),))
            B = _m0(fx[..., None], Bx) + _m0(fy[..., None], By)
            Ky = np.broadcast_to(_expand(y._K, y._sup, sup), shape + (k,))
            K = _m0(fx[..., None], Kx) + _m0(fy[..., None], Ky)
        else:
            bg = x._bg
            Bx = np.broadcast_to(x._B, shape + (len(bg),))
            B = _m0(fx[..., None], Bx)
            K = _m0(fx[..., None], Kx)
        if not linear:
            with np.errstate(all="ignore"):
                curvK = _m0(fxx[..., None], Sx * Sx, Sx != 0.0)
                if two:
                    curvK = (curvK + 2.0 * _m0(fxy[..., None], Sx * Sy, (Sx != 0.0) & (Sy != 0.0))
                             + _m0(fyy[..., None], Sy * Sy, Sy != 0.0))
            K = K + 0.5 * curvK
    tame = _tame(x._S) and (not two or _tame(y._S))
    bad = _slow_mask(m, shape, two, slow, fx, fy, forms, tame)
    if np.any(bad):
        S, A, B, K = _patch(m, bad, slow, ext, (fx, fy, fxx, fxy, fyy), sup, bg, S, A, B, K, (Sx, Ax, Bx, Kx),
                            (Sy, Ay, By, Ky) if two else None)
    return QuantityArray._make(m, f, S, sup, A, np.ascontiguousarray(Z), zg, B, bg, K)


def _irregular(d, shape) -> np.ndarray:
    a = np.abs(np.broadcast_to(np.asarray(d, dtype=float), shape))
    return ~((a == 0.0) | ((a >= _ext.LOW) & (a < np.inf)))


_TAME_LO, _TAME_HI = 2.0**-511, 2.0**511


_TAME_CACHE: dict = {}


def _tame(S) -> bool:
    """Every non-zero entry of the sharps in [2^-511, 2^511]: then no product of two entries leaves the normal range.

    The answer is kept for read-only arrays (the sharps of a QuantityArray are), keyed by identity and checked through a
    weak reference, so that an operand used by several operations is scanned once."""
    if S.size == 0:
        return True
    key = id(S)
    hit = _TAME_CACHE.get(key)
    if hit is not None and hit[0]() is S:
        return hit[1]
    a = np.abs(S)
    r = bool(a.max() <= _TAME_HI and np.min(a, where=a > 0.0, initial=np.inf) >= _TAME_LO)
    if not S.flags.writeable:
        try:
            _TAME_CACHE[key] = (weakref.ref(S, lambda _, k=key: _TAME_CACHE.pop(k, None)), r)
        except TypeError:
            pass
    return r


def _form_bad(U, V) -> np.ndarray:
    """Elements whose form Σ U·V (last axis) cannot be trusted: it overflows, or it is below n·2^-1000 (n products)
    while one of its products underflowed (the scalar engine's _dot_checked, element by element)."""
    with np.errstate(all="ignore"):
        P = U * V
        g = P.sum(axis=-1)
    under = np.any((U != 0.0) & (V != 0.0) & (np.abs(P) < _ext.TINY), axis=-1)
    return ~np.isfinite(g) | ((np.abs(g) < U.shape[-1] * 2.0**-1000) & under)


def _prod_bad(U, V) -> np.ndarray:
    """Elements where a product U·V of non-zero factors (a squared sharp of the bias breakdown) leaves the normal range."""
    with np.errstate(all="ignore"):
        P = np.abs(U * V)
    return np.any((U != 0.0) & (V != 0.0) & ((P < _ext.TINY) | ~np.isfinite(P)), axis=-1)


def _slow_mask(m, shape, two, slow, fx, fy, forms, tame) -> np.ndarray:
    """Elements to recompute by the slow path of the scalar engine. ``forms``: [(second derivative, form Γ, operands
    with errors, U, V of the form Σ U·V, W of the products U·W of the bias breakdown)] at order 2 (None for a linear
    map). With tame sharps (_tame), a form can only leave the range by overflowing, and no product of the bias
    breakdown can; otherwise the products are checked one by one."""
    bad = np.zeros(shape, dtype=bool) if slow is None else np.broadcast_to(slow, shape).copy()
    bad |= _irregular(fx, shape)
    if two:
        bad |= _irregular(fy, shape)
    if forms is None:
        return bad
    for d2, g, nz, U, V, W in forms:
        d2 = np.broadcast_to(d2, shape)
        bad |= _irregular(d2, shape)
        live = (d2 != 0.0) & nz
        if tame:
            bad |= live & ~np.isfinite(g)
        elif np.any(live):
            bad |= live & _form_bad(U, V)
            if m._bb:
                bad |= live & _prod_bad(U, W)
    return bad


def _parts(row, a, brow, krow, sup, bg) -> tuple:
    """(sharp, A, β, κ) of one element of a dense array, as the scalar engine stores them."""
    s = {int(sup[j]): float(row[j]) for j in np.flatnonzero(row)}
    beta = kappa = None
    if brow is not None:
        beta = {int(bg[j]): float(brow[j]) for j in np.flatnonzero(brow)}
        kappa = {int(sup[j]): float(krow[j]) for j in np.flatnonzero(krow)}
    return s, None if a is None else float(a), beta, kappa


def _patch(m, bad, slow, ext, derivs, sup, bg, S, A, B, K, X, Y):
    """Recompute the elements of ``bad`` with the slow path of the scalar engine (extended exponents); the other
    elements keep the results of the dense formulas, bit for bit."""
    from ._core import _inert_parts, _slow_parts

    shape = bad.shape
    S = np.array(S, dtype=float)
    A = None if A is None else np.array(np.broadcast_to(A, shape), dtype=float)
    B = None if B is None else np.array(B, dtype=float)
    K = None if K is None else np.array(K, dtype=float)
    col = {int(s): j for j, s in enumerate(np.asarray(sup).tolist())}
    bcol = {int(g): j for j, g in enumerate(np.asarray(bg).tolist())}
    d = [np.broadcast_to(np.asarray(v, dtype=float), shape) for v in derivs]
    rows = lambda T, ix: None if T is None else T[ix]  # noqa: E731
    Sx, Ax, Bx, Kx = X
    Ax = None if Ax is None else np.broadcast_to(Ax, shape)
    if Y is not None:
        Sy, Ay, By, Ky = Y
        Ay = None if Ay is None else np.broadcast_to(Ay, shape)
    for ix in map(tuple, np.argwhere(bad)):
        px = _parts(Sx[ix], rows(Ax, ix), rows(Bx, ix), rows(Kx, ix), sup, bg)
        py = _parts(Sy[ix], rows(Ay, ix), rows(By, ix), rows(Ky, ix), sup, bg) if Y is not None else None
        D = None
        if slow is not None and np.broadcast_to(slow, shape)[ix]:
            try:
                D = ext(ix)
            except NonFiniteError:
                if not (_inert_parts(px) and (py is None or _inert_parts(py))):
                    raise
        if D is None:
            D = tuple(_ext.xf(float(v[ix])) for v in d)
        s, a, beta, kappa = _slow_parts(m, px, py, *D)
        S[ix] = 0.0
        for k, v in s.items():
            S[ix + (col[k],)] = v
        if A is not None:
            A[ix] = a
        if B is not None:
            B[ix] = 0.0
            for g, v in beta.items():
                B[ix + (bcol[g],)] = v
            K[ix] = 0.0
            for k, v in kappa.items():
                K[ix + (col[k],)] = v
    return S, A, B, K


def _unary_array(name: str, x: QuantityArray) -> QuantityArray:
    derivs, domain, nondiff = _rules.UNARY[name]
    v = x._v
    if domain is not None and np.any(domain(v)):
        raise DomainError(f"{name}: an argument is outside the domain of the function")
    with np.errstate(all="ignore"):
        f, f1, f2 = derivs(v)
    f = np.broadcast_to(np.asarray(f, dtype=float), v.shape)
    f1 = np.broadcast_to(np.asarray(f1, dtype=float), v.shape)
    f2 = np.broadcast_to(np.asarray(f2, dtype=float), v.shape)
    nd = np.zeros(v.shape, dtype=bool)
    if nondiff is not None:
        nd = np.asarray(nondiff(v))
        if np.any(nd):
            if np.any(nd & ~_errorless_mask(x)):
                raise NonDifferentiableError(f"{name} is not twice differentiable (or has an infinite derivative) "
                                             "at an element that carries an error")
            _check_bias_at(name, nd, x)
            with np.errstate(all="ignore"):
                f = np.where(nd, _rules.VALUE[name](v), f)
            f1 = np.where(nd, 0.0, f1)
            f2 = np.where(nd, 0.0, f2)
    rule = _rules.EXT_UNARY.get(name)
    slow = ext = None
    if rule is not None:
        slow = ~np.asarray(rule[0](v), dtype=bool) & ~nd
        if np.any(slow):
            ext = lambda ix: _unary_pairs(rule[1](float(v[ix])))  # noqa: E731
        else:
            slow = None
    return _engine(x, None, f, f1, 0.0, f2, 0.0, 0.0, slow=slow, ext=ext)


_Z2 = (0.0, 0)


def _unary_pairs(d) -> tuple:
    """(D1, D2) of a function of one argument as the five pairs of the engine."""
    return d[0], _Z2, d[1], _Z2, _Z2


def _binary_fn_array(name: str, x: QuantityArray, y: QuantityArray) -> QuantityArray:
    """atan2 / hypot element by element (x: first argument)."""
    xv, yv = np.broadcast_arrays(x._v, y._v)
    ex = np.broadcast_to(_errorless_mask(x), xv.shape)
    ey = np.broadcast_to(_errorless_mask(y), xv.shape)
    origin = (xv == 0.0) & (yv == 0.0)
    if name == "atan2":
        singular = (origin & ~(ex & ey)) | ((xv == 0.0) & (yv < 0.0) & ~ex)
    else:
        singular = origin & ~(ex & ey)
    if np.any(singular):
        raise NonDifferentiableError(f"{name} is not differentiable at an element where the arguments carry an error")
    _check_bias_at(name, origin, x, y)
    if name == "atan2":
        _check_bias_at(name, (xv == 0.0) & (yv < 0.0), x)
    with np.errstate(all="ignore"):
        f, fx, fy, fxx, fxy, fyy = _rules.BINARY[name](xv, yv)
        if np.any(origin):
            f = np.where(origin, _rules.VALUE[name](xv, yv), f)
            fx, fy, fxx, fxy, fyy = (np.where(origin, 0.0, d) for d in (fx, fy, fxx, fxy, fyy))
    fast_ok, rule = _rules.EXT_BINARY[name]
    slow = ~np.asarray(fast_ok(xv, yv), dtype=bool) & ~origin
    return _engine(x, y, f, fx, fy, fxx, fxy, fyy, **_slow_args(slow, lambda ix: rule(float(xv[ix]), float(yv[ix]))))


def _slow_args(slow, ext) -> dict:
    return {"slow": slow, "ext": ext} if np.any(slow) else {}


def _is_exact_operand(o) -> bool:
    return not isinstance(o, (Quantity, QuantityArray))


def _pow_array(xo, yo, m: Model) -> QuantityArray:
    x = _as_qa(xo, m)
    if _is_exact_operand(yo):
        p = np.asarray(yo, dtype=float)
        if not np.all(np.isfinite(p)):
            raise DomainError("the exponent must be finite")
        xv, pv = np.broadcast_arrays(x._v, p)
        domain, nondiff, zero_ok = _rules.pow_number_masks(xv, pv)
        if np.any(domain):
            raise DomainError("an element is outside the domain of the power function")
        ex = np.broadcast_to(_errorless_mask(x), xv.shape)
        if np.any(nondiff & ~ex):
            raise NonDifferentiableError("x ** p is not differentiable at x = 0 (boundary of the domain [0, ∞)) "
                                         "and an element carries an error there")
        if np.any(nondiff & ~zero_ok):
            raise DomainError("0 ** p is not defined for p < 0")
        _check_bias_at("pow", nondiff, x)
        with np.errstate(all="ignore"):
            f, f1, f2 = _rules.pow_number(xv, pv)
        f1 = np.where(nondiff, 0.0, f1)
        f2 = np.where(nondiff, 0.0, f2)
        f = np.where(nondiff, 0.0, f)
        # p == 0 gives an exact 1 and p == 1 the operand itself: f1, f2 are exact there (pow_number).
        slow = ~np.asarray(_rules.pow_number_ok(xv, pv), dtype=bool) & ~nondiff
        ext = lambda ix: _unary_pairs(_rules.pow_number_ext(float(xv[ix]), float(pv[ix])))  # noqa: E731
        return _engine(x, None, f, f1, 0.0, f2, 0.0, 0.0, **_slow_args(slow, ext))
    y = _as_qa(yo, m)
    if not np.all(x._v > 0.0):
        raise DomainError("x ** y with an exponent carrying errors requires x > 0")
    xv, yv = np.broadcast_arrays(x._v, y._v)
    with np.errstate(all="ignore"):
        d = _rules.pow_qq(xv, yv)
    slow = ~np.asarray(_rules.pow_qq_ok(xv, yv, d), dtype=bool)
    return _engine(x, y, *d, **_slow_args(slow, lambda ix: _rules.pow_qq_ext(float(xv[ix]), float(yv[ix]))))


# ======================================================================================================================
# Ufunc dispatch
# ======================================================================================================================
_UNARY_UFUNCS = {
    np.exp: "exp", np.expm1: "expm1", np.log: "log", np.log1p: "log1p", np.log2: "log2", np.log10: "log10",
    np.sqrt: "sqrt", np.sin: "sin", np.cos: "cos", np.tan: "tan", np.arcsin: "asin", np.arccos: "acos",
    np.arctan: "atan", np.sinh: "sinh", np.cosh: "cosh", np.tanh: "tanh", np.arcsinh: "asinh",
    np.arccosh: "acosh", np.arctanh: "atanh", np.absolute: "abs",
}
if _rules.ERF_UFUNCS:
    _UNARY_UFUNCS[_rules.ERF_UFUNCS[0]] = "erf"
    _UNARY_UFUNCS[_rules.ERF_UFUNCS[1]] = "erfc"
_BINARY_FN_UFUNCS = {np.arctan2: "atan2", np.hypot: "hypot"}
_ARITH = {np.add: operator.add, np.subtract: operator.sub, np.multiply: operator.mul,
          np.true_divide: operator.truediv, np.power: operator.pow}
_CMP = {np.less: operator.lt, np.less_equal: operator.le, np.greater: operator.gt,
        np.greater_equal: operator.ge}


def array_ufunc(ufunc, method, inputs, kwargs):
    if method != "__call__":
        raise UnsupportedOperationError(f"{ufunc.__name__}.{method} is not supported on quantities with errors")
    if kwargs:
        raise UnsupportedOperationError(f"keyword arguments of {ufunc.__name__} ({', '.join(kwargs)}) are not "
                                        "supported on quantities with errors")
    return apply_ufunc(ufunc, inputs)


def _scalar_operand(o):
    if isinstance(o, Quantity):
        return o
    if _is_number(o):
        return float(o)
    return None


def apply_ufunc(ufunc, operands):
    """Apply a supported ufunc to operands among quantities, quantity arrays, ndarray and numbers."""
    if ufunc is np.matmul:
        return matmul(*operands)
    scal = [_scalar_operand(o) for o in operands]
    if all(s is not None for s in scal):
        return _apply_scalar(ufunc, scal)
    if ufunc in (np.equal, np.not_equal):
        return _equal(ufunc, *operands)
    m = _model_of(operands)
    if m is None:  # pragma: no cover - dispatch happens only with one of our types
        return ufunc(*operands)
    if ufunc in _UNARY_UFUNCS:
        return _unary_array(_UNARY_UFUNCS[ufunc], _as_qa(operands[0], m))
    if ufunc in _BINARY_FN_UFUNCS:
        return _binary_fn_array(_BINARY_FN_UFUNCS[ufunc], _as_qa(operands[0], m), _as_qa(operands[1], m))
    if ufunc is np.negative:
        x = _as_qa(operands[0], m)
        return _engine(x, None, -x._v, -1.0, 0.0, 0.0, 0.0, 0.0, linear=True)
    if ufunc is np.positive:
        return _as_qa(operands[0], m)
    if ufunc is np.square:
        return _pow_array(operands[0], 2.0, m)
    if ufunc in (np.add, np.subtract):
        x, y = (_as_qa(o, m) for o in operands)
        sign = 1.0 if ufunc is np.add else -1.0
        with np.errstate(all="ignore"):
            f = x._v + y._v if sign > 0 else x._v - y._v
        return _engine(x, y, f, 1.0, sign, 0.0, 0.0, 0.0, linear=True)
    if ufunc is np.multiply:
        x, y = (_as_qa(o, m) for o in operands)
        xv, yv = np.broadcast_arrays(x._v, y._v)
        with np.errstate(all="ignore"):
            f, fx, fy, fxx, fxy, fyy = _rules.mul(xv, yv)
        linear = not (_has_sources(x) and _has_sources(y))
        return _engine(x, y, f, fx, fy, fxx, fxy, fyy, linear=linear)
    if ufunc is np.true_divide:
        x, y = (_as_qa(o, m) for o in operands)
        if np.any(y._v == 0.0):
            raise DomainError("division by an element of nominal value 0")
        xv, yv = np.broadcast_arrays(x._v, y._v)
        with np.errstate(all="ignore"):
            d = _rules.div(xv, yv)
        slow = ~np.asarray(_rules.div_ok(xv, yv), dtype=bool)
        return _engine(x, y, *d, linear=not _has_sources(y) and not _has_sources(x),
                       **_slow_args(slow, lambda ix: _rules.div_ext(float(xv[ix]), float(yv[ix]))))
    if ufunc is np.power:
        return _pow_array(operands[0], operands[1], m)
    if ufunc in _CMP:
        a, b = operands
        av = a.values if isinstance(a, QuantityArray) else (a._v if isinstance(a, Quantity) else np.asarray(a))
        bv = b.values if isinstance(b, QuantityArray) else (b._v if isinstance(b, Quantity) else np.asarray(b))
        return _CMP[ufunc](av, bv)
    raise UnsupportedOperationError(f"the NumPy function {ufunc.__name__} is not supported on quantities with "
                                    "errors")


def _equal(ufunc, a, b):
    """== element by element with the exact-zero rule; False between two models."""
    ours = (Quantity, QuantityArray)
    ma = a._m if isinstance(a, ours) else None
    mb = b._m if isinstance(b, ours) else None
    m = ma or mb
    try:
        if ma is not None and mb is not None and ma is not mb:
            raise _Unequal
        qa_, qb_ = _as_qa(a, m), _as_qa(b, m)  # None, complex, strings: never equal
        try:
            d = _as_qa(apply_ufunc(np.subtract, (a, b)), m)
            eq = (d._v == 0.0) & _exact_mask(d)
        except NonFiniteError:  # the difference overflows: certainly not an exact zero (equal values subtract to 0)
            eq = np.zeros(np.broadcast_shapes(qa_._v.shape, qb_._v.shape), dtype=bool)
    except (_Unequal, UnsupportedOperationError):
        shape = np.broadcast_shapes(np.shape(_shape_probe(a)), np.shape(_shape_probe(b)))
        eq = np.zeros(shape, dtype=bool)
    return eq if ufunc is np.equal else ~eq


class _Unequal(Exception):
    """Internal signal: operands of different models, or an unsupported operand (== is then False)."""


def _apply_scalar(ufunc, scal):
    """All operands are scalar (Quantity or Python float): the scalar engine."""
    if ufunc in _UNARY_UFUNCS:
        x = scal[0]
        if isinstance(x, Quantity):
            return _apply_unary(_UNARY_UFUNCS[ufunc], x)
        return ufunc(x)
    if ufunc in _BINARY_FN_UFUNCS:
        return _apply_binary(_BINARY_FN_UFUNCS[ufunc], scal[0], scal[1])
    if ufunc in _ARITH:
        return _ARITH[ufunc](*scal)
    if ufunc is np.negative:
        return -scal[0]
    if ufunc is np.positive:
        return scal[0]
    if ufunc is np.square:
        return scal[0] ** 2
    if ufunc in _CMP:
        return _CMP[ufunc](*scal)
    if ufunc is np.equal:
        return scal[0] == scal[1] if isinstance(scal[0], Quantity) else scal[1] == scal[0]
    if ufunc is np.not_equal:
        return scal[0] != scal[1] if isinstance(scal[0], Quantity) else scal[1] != scal[0]
    raise UnsupportedOperationError(f"the NumPy function {ufunc.__name__} is not supported on quantities with "
                                    "errors")


# ======================================================================================================================
# Matrix product, readings, NumPy functions
# ======================================================================================================================
def matmul(a, b):
    """a @ b for dimensions ≤ 2: (ab)♯_ij = Σ_k (a♯_ik b_kj + a_ik b♯_kj); A[(ab)_ij] = Σ_k (A[a_ik] b_kj +
    a_ik A[b_kj] + Γ[a_ik, b_kj])."""
    m = _model_of((a, b))
    if m is None:  # pragma: no cover
        return np.matmul(a, b)
    if _is_number(a) or _is_number(b) or isinstance(a, Quantity) or isinstance(b, Quantity):
        raise UnsupportedOperationError("matmul: scalar operands are not allowed (use *)")
    x, y = _as_qa(a, m), _as_qa(b, m)
    if not (1 <= x.ndim <= 2 and 1 <= y.ndim <= 2):
        raise UnsupportedOperationError("matmul is supported for dimensions 1 and 2 only")
    xa = x if x.ndim == 2 else x.reshape(1, x.shape[0])
    yb = y if y.ndim == 2 else y.reshape(y.shape[0], 1)
    if xa.shape[1] != yb.shape[0]:
        raise InputError(f"matmul: shapes {x.shape} and {y.shape} are not aligned")
    sup = _union(xa._sup, yb._sup)
    Sa = _expand(xa._S, xa._sup, sup)
    Sb = _expand(yb._S, yb._sup, sup)
    av, bv = xa._v, yb._v
    v = av @ bv
    S = np.einsum("imk,mp->ipk", Sa, bv) + np.einsum("im,mpk->ipk", av, Sb)
    S = _exact_contraction(S, [(Sa, bv), (av, Sb)])
    A = B = K = None
    bg = _EMPTY_IDX
    if m._order == 1:
        zg = _EMPTY_IDX
        Z = np.zeros(v.shape + (0,), dtype=bool)
    else:
        curv = np.einsum("imk,mpk->ip", Sa, _partner(m, Sb, sup))
        A = xa._A @ bv + av @ yb._A + curv
        A = _exact_contraction(A[:, :, None], [(xa._A[:, :, None], bv), (av, yb._A[:, :, None])],
                               curv[:, :, None])[:, :, 0]
        zg = _union(xa._zg, yb._zg)
        za = _expand(xa._Z, xa._zg, zg, bool).any(axis=1)
        zb = _expand(yb._Z, yb._zg, zg, bool).any(axis=0)
        Z = za[:, None, :] | zb[None, :, :]
        if m._bb:
            bg = _union(xa._bg, yb._bg)
            Ba = _expand(xa._B, xa._bg, bg)
            Bb = _expand(yb._B, yb._bg, bg)
            B = np.einsum("img,mp->ipg", Ba, bv) + np.einsum("im,mpg->ipg", av, Bb)
            B = _exact_contraction(B, [(Ba, bv), (av, Bb)])
            Ka = _expand(xa._K, xa._sup, sup)
            Kb = _expand(yb._K, yb._sup, sup)
            ck = np.einsum("imk,mpk->ipk", Sa, Sb)
            K = np.einsum("imk,mp->ipk", Ka, bv) + np.einsum("im,mpk->ipk", av, Kb) + ck
            K = _exact_contraction(K, [(Ka, bv), (av, Kb)], ck)
    res = QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg, K)
    if x.ndim == 1 and y.ndim == 1:
        return res[0, 0]
    if x.ndim == 1:
        return res[0]
    if y.ndim == 1:
        return res[:, 0]
    return res


def _exact_contraction(R: np.ndarray, parts: list, extra: np.ndarray | None = None) -> np.ndarray:
    """R[i, p, t] = Σ_parts Σ_m X·Y (+ extra), each part a pair (X, Y) with X (i, m, t) and Y (m, p), or X (i, m) and
    Y (m, p, t): the entries where a product of non-zero factors underflowed, while |R| is below (number of terms)·2^-1000
    (a normal sum of subnormal products, which lost their digits one by one), are recomputed with extended products and
    an exact sum (module _ext); ``extra`` (a curvature term, in floating point) is added to them as it is."""
    risky = False
    for X, Y in parts:
        ax, ay = np.abs(X), np.abs(Y)
        mx = float(np.min(ax, where=ax != 0.0, initial=np.inf))
        my = float(np.min(ay, where=ay != 0.0, initial=np.inf))
        risky |= mx * my < _ext.TINY
    if not risky or R.size == 0:
        return R
    nterms = sum(X.shape[1] for X, _ in parts) + 1
    with np.errstate(all="ignore"):
        cand = np.argwhere(np.abs(R) < nterms * 2.0**-1000)
    if cand.size == 0:
        return R
    R = np.array(R)
    for i, p, t in cand.tolist():
        pairs, lost = [], False
        for X, Y in parts:
            xs, ys = (X[i, :, t], Y[:, p]) if X.ndim == 3 else (X[i, :], Y[:, p, t])
            for j in np.flatnonzero((xs != 0.0) & (ys != 0.0)).tolist():
                a, b = float(xs[j]), float(ys[j])
                lost |= abs(a * b) < _ext.TINY
                pairs.append(_ext.xprod(_ext.xf(a), _ext.xf(b)))
        if lost:
            if extra is not None and extra[i, p, t]:
                pairs.append(_ext.xf(float(extra[i, p, t])))
            R[i, p, t] = _ext.xval(_ext.xsum(pairs))
    return R


def elementwise_gamma(f, g=None):
    m = _model_of((f, g))
    x = _as_qa(f, m)
    if g is None:
        return x.gamma
    y = _as_qa(g, m)
    sup = _union(x._sup, y._sup)
    U, V = np.broadcast_arrays(_expand(x._S, x._sup, sup), _expand(y._S, y._sup, sup))
    with np.errstate(all="ignore"):
        g = np.sum(U * V, axis=-1)
    if not np.all(np.isfinite(g)):
        raise NonFiniteError("Γ is not finite (overflow)")
    if not (_tame(U) and _tame(V)):
        # a normal sum of products that underflowed one by one: recomputed exactly there (the scalar engine's rule)
        lost = _form_bad(U, V)
        if np.any(lost):
            g = np.array(g)
            for ix in map(tuple, np.argwhere(lost)):
                du = {j: float(v) for j, v in enumerate(U[ix]) if v}
                dv = {j: float(v) for j, v in enumerate(V[ix]) if v}
                g[ix] = _ext.xval(_ext.xdot(du, dv))
    return g


def elementwise_contributions(qa: QuantityArray, *, by: str, kind: str) -> dict:
    dicts = [contributions(q, by=by, kind=kind) for q in qa._tolist_flat()]
    keys = []
    for d in dicts:
        for key in d:
            if key not in keys:
                keys.append(key)
    out = {}
    for key in keys:
        out[key] = np.array([d.get(key, 0.0) for d in dicts]).reshape(qa.shape)
    return out


def array(seq) -> QuantityArray:
    """A :class:`QuantityArray` from a (nested) sequence of quantities (numbers are taken as exact)."""
    if isinstance(seq, QuantityArray):
        return seq
    objs = np.empty(np.shape(np.array(seq, dtype=object)), dtype=object)
    src = np.array(seq, dtype=object)
    for ix in np.ndindex(src.shape):
        e = src[ix]
        if isinstance(e, QuantityArray):
            raise InputError("errorcalculus.array expects quantities and numbers, not arrays of quantities "
                             "(use np.stack or np.concatenate)")
        objs[ix] = e
    return QuantityArray._from_quantities(objs)


def _np_sum(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if dtype is not None or out is not None or keepdims or kwargs:
        raise UnsupportedOperationError("np.sum on quantities supports only the argument axis")
    return _as_qa(a, _model_of((a,))).sum(axis=axis)


def _np_mean(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if dtype is not None or out is not None or keepdims or kwargs:
        raise UnsupportedOperationError("np.mean on quantities supports only the argument axis")
    return _as_qa(a, _model_of((a,))).mean(axis=axis)


def _np_dot(a, b, out=None):
    if out is not None:
        raise UnsupportedOperationError("np.dot on quantities does not support out=")
    if np.ndim(_shape_probe(a)) == 0 or np.ndim(_shape_probe(b)) == 0:
        return apply_ufunc(np.multiply, (a, b))
    return matmul(a, b)


def _shape_probe(o):
    if isinstance(o, QuantityArray):
        return o.values
    if isinstance(o, Quantity):
        return o._v
    return np.empty(np.shape(o))


def _combine(arrays, how: str, axis: int):
    arrays = list(arrays)
    m = _model_of(arrays)
    qs = [_as_qa(a, m) for a in arrays]
    if not qs:
        raise InputError(f"np.{how} needs at least one array")
    nd = qs[0].ndim
    if how == "stack":
        ax = axis % (nd + 1)
        op = np.stack
    else:
        if nd == 0:
            raise InputError("zero-dimensional arrays cannot be concatenated")
        ax = axis % nd
        op = np.concatenate
    sup = qs[0]._sup
    zg = qs[0]._zg
    bg = qs[0]._bg
    for q in qs[1:]:
        sup, zg, bg = _union(sup, q._sup), _union(zg, q._zg), _union(bg, q._bg)
    v = op([q._v for q in qs], axis=ax)
    S = op([_expand(q._S, q._sup, sup) for q in qs], axis=ax)
    A = None if m._order == 1 else op([q._A for q in qs], axis=ax)
    Z = op([_expand(q._Z, q._zg, zg, bool) for q in qs], axis=ax)
    B = K = None
    if m._bb:
        B = op([_expand(q._B, q._bg, bg) for q in qs], axis=ax)
        K = op([_expand(q._K, q._sup, sup) for q in qs], axis=ax)
    else:
        bg = _EMPTY_IDX
    return QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg, K, check=False)


def _np_stack(arrays, axis=0, out=None, **kwargs):
    if out is not None or kwargs:
        raise UnsupportedOperationError("np.stack on quantities supports only the argument axis")
    return _combine(arrays, "stack", axis)


def _np_concatenate(arrays, axis=0, out=None, **kwargs):
    if out is not None or kwargs or axis is None:
        raise UnsupportedOperationError("np.concatenate on quantities supports only an integer axis")
    return _combine(arrays, "concatenate", axis)


def _np_reshape(a, *args, **kwargs):
    shape = kwargs.pop("shape", kwargs.pop("newshape", None))
    if shape is None:
        shape = args[0] if args else None
    if kwargs.get("order", "C") != "C" or shape is None:
        raise UnsupportedOperationError("np.reshape on quantities supports only a shape, in C order")
    return _as_qa(a, _model_of((a,))).reshape(shape)


def _np_transpose(a, axes=None):
    return _as_qa(a, _model_of((a,))).transpose(axes)


def _linalg(name):
    def impl(*args, **kwargs):
        from . import linalg

        return getattr(linalg, name)(*args, **kwargs)
    return impl


_HANDLED = {
    np.sum: _np_sum, np.mean: _np_mean, np.dot: _np_dot, np.stack: _np_stack, np.concatenate: _np_concatenate,
    np.reshape: _np_reshape, np.transpose: _np_transpose,
    np.linalg.solve: _linalg("solve"), np.linalg.inv: _linalg("inv"), np.linalg.det: _linalg("det"),
}
