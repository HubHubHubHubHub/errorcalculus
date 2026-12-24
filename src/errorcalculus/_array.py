"""Arrays of quantities with dense storage, and the NumPy protocols (private module).

A :class:`QuantityArray` stores its sharp densely, ``(*shape, k)`` on a local support of k sources, its bias
``(*shape,)`` (second order), and the same structural information as scalar quantities (groups whose bias was assumed
to be zero; bias breakdown). The propagation rules are those of the scalar engine, element by element,
with NumPy broadcasting; results agree with the scalar (sparse) engine to rounding (guarantee G16).
"""

from __future__ import annotations

import math
import numbers
import operator

import numpy as np

from . import _rules, _scope, _wide
from ._real import refuse_complex as _no_complex, unmasked as _unmasked
from ._core import (
    _UNCERTIFIED,
    _num,
    Model,
    Quantity,
    _apply_binary,
    _apply_unary,
    _beyond_floats,
    _check_integer_exponents,
    _has_unchecked_exponent_sequence,
    _is_complex_quantity,
    _is_number,
    _isfinite,
    _EMPTY,
    _new,
    _null_jet_determined,
    _null_jet_error,
    _not_integer_mask,
    _pow_number,
    _power_recovered,
    _refuse_far_negative_power,
    _refuse_signaling_nan,
    _rescaled_sharp_curvature,
    _symmetrise,
    _tie,
    contributions,
)
from ._intervals import refused
from .errors import (
    DomainError,
    FirstOrderError,
    InputError,
    ModelMismatchError,
    NonDifferentiableError,
    NonFiniteError,
    TieWarning,
    UncertifiedError,
    UnsupportedOperationError,
)

_EMPTY_IDX = np.zeros(0, dtype=np.intp)
_NEAREST = 16                # the pairs of values that max and min examine, besides one for each line (_errors_decide)
_BLOCK = 2 ** 15             # the numbers of the sharp that it reads at a time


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
    :class:`FirstOrderError` at order 1). Arithmetic, the elementary functions, ``@``, ``sum``, ``mean``, ``cumsum``,
    ``max``, ``min`` and the NumPy functions ``np.sum, np.mean, np.cumsum, np.max, np.min, np.dot, np.matmul, np.stack,
    np.concatenate, np.reshape, np.transpose, np.ndim, np.shape, np.size, np.linalg.solve, np.linalg.inv,
    np.linalg.det`` are supported; any other NumPy function raises :class:`UnsupportedOperationError` (never a silent
    conversion to float), with what to write instead. ``std`` is the array of the standard deviations of the errors, not
    a method: that of the elements themselves is ``ec.sqrt(((a - a.mean()) ** 2).mean())``.
    """

    __slots__ = ("_m", "_v", "_S", "_sup", "_A", "_Z", "_zg", "_B", "_bg", "_K", "_objs", "_D")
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
        if len(state) < len(QuantityArray.__slots__):  # a state of 0.3.2 or earlier: the sharp decides
            object.__setattr__(self, "_D", None)

    # --- construction -------------------------------------------------------------------------------------------
    @staticmethod
    def _make(m: Model, v, S, sup, A, Z, zg, B, bg, K, objs=None, check=True, exact=False, D=None) -> QuantityArray:
        # certified mode: only the callers that pass exact=True (see _core._new) may create an array
        # D: the elements that depend on a source of error (see _core._new); None: the sharp decides (_dep_mask)
        if m._cert and not exact:
            raise UncertifiedError(_UNCERTIFIED)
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
        st(qa, "_D", None if D is None else _ro(np.array(np.broadcast_to(np.asarray(D, dtype=bool), v.shape))))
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
            elif not (_is_number(q) or isinstance(q, np.bool_)):
                raise InputError("an array of quantities may contain only quantities and numbers, got "
                                 + type(q).__name__ + " (rows of different lengths?)" * isinstance(q, (list, tuple))
                                 + " (m.input reads a text such as '1.23(4)')" * isinstance(q, str))
        if model is None and not flat:
            raise InputError("the sequence is empty: an array of quantities belongs to a model, and no quantity gives it")
        if model is None:
            raise InputError("no quantity in the sequence, only numbers, which belong to no model: keep them in a NumPy array, "
                             "np.array([...]), which combines with quantities as exact constants, or declare their errors, "
                             "m.input_array(values, std=...)")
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
        D = np.zeros(N, dtype=bool)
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
                v[i] = _num(model, q)
                continue
            v[i] = q._v
            D[i] = q._d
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
            None if K is None else K.reshape(shape + (len(sup),)), objs=keep, exact=True, D=D.reshape(shape))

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
        with np.errstate(over="ignore"):
            g = np.sum(self._S * self._S, axis=-1)
        if not np.all(np.isfinite(g)):
            raise NonFiniteError("Γ is not finite (overflow)")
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
        M =np.max(np.abs(self._S), axis=-1, initial=0.0)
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

    df, interval = refused("an array", "read them for each element, as in [q.interval() for q in a.ravel()]")

    def cov(self) -> np.ndarray:
        """Matrix of Γ of the flattened array (N × N), symmetrised explicitly."""
        S = self._S.reshape(self.size, -1)
        with np.errstate(all="ignore"):
            M = _symmetrise(S @ S.T)
        if not np.all(np.isfinite(M)):
            raise NonFiniteError("the covariance matrix is not finite (overflow)")
        return M

    def summary(self, *, scale: float = 1.0) -> list:
        return [q.summary(scale=scale) for q in self._tolist_flat()]

    def __repr__(self) -> str:
        bias = "" if self._A is None else f", bias={self._A.tolist()!r}"
        shapes = [] if self._objs is None else [q._declared() for q in self._objs.ravel()]           # of inputs declared with one
        said = "" if not any(shapes) else f", distribution={shapes[0]!r}" if len(set(shapes)) == 1 else (
            f", distribution={np.array(shapes, dtype=object).reshape(self.shape).tolist()!r}")
        return f"QuantityArray(values={self._v.tolist()!r}, std={self._std_norm().tolist()!r}{bias}{said})"

    def __format__(self, spec: str) -> str:
        if spec:
            raise UnsupportedOperationError(f'a format code applies to a quantity, not to an array: for an array a, write '
                                            f'[f"{{q:{spec}}}" for q in a], or a.ravel() in place of a for a matrix')
        return str(self)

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
        d = None if self._D is None else bool(self._D.ravel()[i])
        return _new(self._m, float(self._v.ravel()[i]), s, a, z, beta, kappa, exact=True, d=d)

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
                                   check=False, exact=True, D=take(self._D))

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
        if not axes:
            axes = None
        elif len(axes) == 1 and (axes[0] is None or isinstance(axes[0], (tuple, list, np.ndarray))):
            axes = axes[0]
        try:
            positions = self._positions().transpose(axes)
        except (TypeError, ValueError, IndexError, OverflowError) as exc:
            raise InputError(f"transpose: invalid axes ({exc})") from None
        return self._gather(positions)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return self._gather(self._positions().reshape(shape))

    def ravel(self):
        return self._gather(np.arange(self.size))

    # --- reductions ---------------------------------------------------------------------------------------------
    def _axes(self, axis, what="sum/mean") -> tuple:
        nd = self.ndim
        if axis is None:
            return tuple(range(nd))
        if not isinstance(axis, tuple):
            axis = (axis,)
        out = []
        for a in axis:
            a = _axis_index(a, what)
            if not -nd <= a < nd:
                raise InputError(f"axis {a} is out of bounds for an array of dimension {nd}")
            a %= nd
            if a in out:
                raise InputError(f"{what}: duplicate axis")
            out.append(a)
        return tuple(sorted(out))

    def _no_keepdims(self, name, axis, keepdims):
        """Refuses ``keepdims=True``; the message gives the indexing that puts the axes back."""
        if keepdims:
            ax = self._axes(axis)
            r = f"a.{name}({'' if axis is None else f'axis={axis!r}'})"
            r = r if len(ax) < self.ndim else f"ec.array({r})"
            index = ", ".join("None" if d in ax else ":" for d in range(self.ndim)) or "..."
            raise UnsupportedOperationError(f"keepdims is not supported on quantities with errors: {r}[{index}] keeps "
                                            "the axes")

    def sum(self, axis=None, keepdims=False):
        """Sum (linear, exact rule) over the given axes (all by default)."""
        self._no_keepdims("sum", axis, keepdims)
        ax = self._axes(axis)
        if self._m._cert:
            res = _cert_reduce(self, ax, None)
            return res._element(0) if res.ndim == 0 else res
        red = lambda C: None if C is None else C.sum(axis=ax)  # noqa: E731
        v = self._v.sum(axis=ax)
        res = QuantityArray._make(self._m, v, red(self._S), self._sup, red(self._A), self._Z.any(axis=ax), self._zg,
                                  red(self._B), self._bg, red(self._K), D=_dep_mask(self).any(axis=ax))
        return res._element(0) if res.ndim == 0 else res

    def mean(self, axis=None, keepdims=False):
        """Mean (linear, exact rule) over the given axes (all by default)."""
        self._no_keepdims("mean", axis, keepdims)
        ax = self._axes(axis)
        count = int(np.prod([self.shape[a] for a in ax])) if ax else 1
        if count == 0:
            raise DomainError("mean of an empty array")
        if self._m._cert:
            res = _cert_reduce(self, ax, count)
            return res._element(0) if res.ndim == 0 else res
        red = lambda C: None if C is None else C.sum(axis=ax) / count  # noqa: E731
        v = self._v.sum(axis=ax) / count
        res = QuantityArray._make(self._m, v, red(self._S), self._sup, red(self._A), self._Z.any(axis=ax), self._zg,
                                  red(self._B), self._bg, red(self._K), D=_dep_mask(self).any(axis=ax))
        return res._element(0) if res.ndim == 0 else res

    def cumsum(self, axis=None):
        """Cumulative sum (linear, exact rule) along ``axis``; of the flattened array (C order) by default. The elements
        are added one after the other: the last partial sum equals ``sum`` up to rounding (in a certified model, where
        each partial sum is rounded once, its value, its sharps and its bias are those of ``sum``). ``np.cumsum`` of a
        list p of quantities gives a plain NumPy array of objects: write ``np.cumsum(ec.array(p))``, or declare the
        inputs with ``as_array=True``."""
        if axis is None:
            return self.ravel().cumsum(0)
        (ax,) = self._axes((axis,), "cumsum")
        if self._m._cert:
            from ._certified import cumulate

            _cert_check(self._m)
        else:
            cumulate = np.cumsum
        run = lambda C: None if C is None else cumulate(C, ax)  # noqa: E731
        return QuantityArray._make(self._m, run(self._v), run(self._S), self._sup, run(self._A),
                                   np.logical_or.accumulate(self._Z, axis=ax), self._zg, run(self._B), self._bg,
                                   run(self._K), exact=True, D=np.logical_or.accumulate(_dep_mask(self), axis=ax))

    def max(self, axis=None, keepdims=False):
        """The element of largest value over the given axes (all by default), with all its errors. Among elements of
        equal value, the first one (C order), with a :class:`~errorcalculus.TieWarning` when their errors differ. The
        bias is that of the element: where several values lie within their errors, the largest of them is too large on
        average, by an amount that no local calculus gives (see *Concepts*). The same warning says so, once for all the lines
        along ``axis``, when one other value is enough to move the average by more than a tenth of the standard deviation.
        The function ``max`` of Python, on a list of quantities, warns of equal values only."""
        return self._extremum("max", axis, keepdims)

    def min(self, axis=None, keepdims=False):
        """The element of smallest value over the given axes (all by default): the rules of ``max``."""
        return self._extremum("min", axis, keepdims)

    def _extremum(self, name: str, axis, keepdims):
        self._no_keepdims(name, axis, keepdims)
        ax = self._axes(axis, name)
        keep = tuple(a for a in range(self.ndim) if a not in ax)
        count = math.prod(self.shape[a] for a in ax)
        if count == 0:
            raise DomainError(f"{name} of an empty array")
        pos = self._positions().transpose(keep + ax).reshape(tuple(self.shape[a] for a in keep) + (count,))
        flat = self._v.ravel()
        v = flat[pos]
        first = np.asarray(getattr(np, "arg" + name)(v, axis=-1))[..., None]
        pick = np.take_along_axis(pos, first, axis=-1)
        skip = v == flat[pick]                           # the pairs that _errors_decide leaves out: the ties
        tied = skip & (pos != pick)
        if tied.any():                                   # equal values: the errors compared as by a scalar < (G55)
            i, j = pos[tied], np.broadcast_to(pick, pos.shape)[tied]
            S = self._S.reshape(self.size, -1)
            differ = np.any(S[i] != S[j], axis=1)
            if self._A is not None:
                differ |= self._A.ravel()[i] != self._A.ravel()[j]
            if differ.any():
                _tie(self._m, float(flat[j[differ][0]]))
                skip[tuple(ix[differ] for ix in np.nonzero(tied)[:-1])] = True            # and the lines of those reported
        result = self._gather(pick[..., 0])
        if self._m._declared_errors and not _scope.is_quiet() and self._errors_decide(name, pos, pick, skip, result):
            what, side = ("largest", "above") if name == "max" else ("smallest", "below")
            _scope.warn(
                f"{name} of close values: the errors can change which one is the {what}. On average, the {what} is then {side} the "
                "one returned, which the result does not show. See Concepts, 'The largest of several close values'. To simulate, with "
                f"import errorcalculus as ec: ec.compare_methods(lambda v: np.{name}(v, axis=0), [a], methods=('calculus', "
                "'monte_carlo'), n_samples=100_000), for a one-dimensional array a of inputs, or a line a[i] of a table; for an array "
                f"f(a) computed from it, with np.{name}(f(v), axis=0)", TieWarning)
        return result

    def _errors_decide(self, name: str, pos, pick, skip, result) -> bool:
        """Whether the errors move the mean of the largest (or smallest) of a line by more than a tenth of its standard
        deviation, judged on pairs. Let σ be the standard deviation of the element chosen, d the difference between its mean
        (value + bias) and that of another one, and θ the standard deviation of the error of this difference. The largest
        of all is at least the larger of the two, whose mean is θ φ(d/θ) − d Φ(−d/θ) above that of the element chosen, for
        Gaussian errors: this must exceed σ/10, with d < 2 θ (a value almost without error would otherwise count a move
        that is nothing beside the other errors), or d < θ when errors declared rectangular, triangular or U-shaped make
        more than a quarter of θ² (their distribution has no tail: the formula would count a move that is not there).
        Examined: the pair of smallest d of each line, and the _NEAREST pairs of smallest d/σ of the array (of smallest d
        where σ = 0). At equal θ, the nearest value gives the largest move. The rows of the sharp are read by blocks: the
        cost is of the order of that of the result, whatever the size of the array."""
        lines, count, k = pick.size, pos.shape[-1], self._S.shape[-1]
        mean = (self._v if self._A is None else self._v + self._A).ravel()
        gap = mean[pick] - mean[pos] if name == "max" else mean[pos] - mean[pick]
        gap[skip] = math.inf
        gap, pos, S = gap.reshape(lines, count), pos.ravel(), self._S.reshape(self.size, k)
        own = S[pick.ravel()] if lines == 1 else result._S.reshape(lines, k)
        shapes = self._m._distributions
        flat = [j for j, s in enumerate(self._sup.tolist()) if s in shapes and shapes[s].name != "student"] if shapes else []
        with np.errstate(all="ignore"):
            sd = np.sqrt(np.einsum("ij,ij->i", own, own))
            rank = (gap / np.where(sd > 0.0, sd, 1.0)[:, None]).ravel()
            near = np.argpartition(rank, _NEAREST)[:_NEAREST] if rank.size > _NEAREST else np.arange(rank.size)
            if lines > 1:
                near = np.concatenate([np.arange(lines) * count + gap.argmin(axis=1), near])
            gap = gap.ravel()
            near = near[gap[near] < math.inf]
            block = max(1, _BLOCK // max(1, k))
            for n in range(0, near.size, block):
                i = near[n:n + block]
                d, line = gap[i], i // count
                diff = own[line] - S[pos[i]]
                theta = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                r = d / theta
                move = theta * np.exp(-0.5 * r * r) / math.sqrt(2.0 * math.pi) - 0.5 * d * _rules._erfc_np(r / math.sqrt(2.0))
                limit = 2.0 if not flat else np.where(np.einsum("ij,ij->i", diff[:, flat], diff[:, flat]) > 0.25 * theta ** 2, 1.0, 2.0)
                if np.any((d < limit * theta) & (move > 0.1 * sd[line])):
                    return True
        return False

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
        raise UnsupportedOperationError("this conversion is not supported on quantities with errors (.values are the "
                                        "nominal values, without their errors)")

    def __float__(self):
        raise UnsupportedOperationError("float() is not supported on an array of quantities with errors. For a function of "
                                        "the module math, write that of errorcalculus, ec.exp(a) for math.exp(a); for "
                                        "another differentiable function f of numbers, " + _ELEMENTS + _VALUES)

    __int__ = __index__ = __complex__ = _refuse
    __floor__ = __ceil__ = __round__ = __trunc__ = _refuse
    __mod__ = __rmod__ = __floordiv__ = __rfloordiv__ = __divmod__ = __rdivmod__ = _refuse

    def __array__(self, dtype=None, copy=None):
        raise UnsupportedOperationError("a QuantityArray does not convert to a NumPy array: it would lose the errors "
                                        "silently. For a differentiable function f of the values (SciPy, your own), write "
                                        "ec.wrap(f, array_input=True)(a.ravel()), with n_outputs=k if it returns k numbers; "
                                        "if f has other arguments, ec.wrap(lambda v: f(v, x), array_input=True)(a.ravel()); "
                                        "to fit a curve to a, whose errors are independent, write m.fitted(*curve_fit(f, x, "
                                        "a.values, sigma=a.std, absolute_sigma=True)), see 'From a fit to a result'" + _VALUES)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return array_ufunc(ufunc, method, inputs, kwargs)

    def __array_function__(self, func, types, args, kwargs):
        if any(getattr(t, "_ec_complex_array", False) is True for t in types):
            return NotImplemented                   # an array of complex quantities takes the call
        if func in (np.stack, np.concatenate, np.dot):
            from ._complex_array import _HANDLED as _COMPLEX_HANDLED
            from ._real import _stored_complex

            held = args[0] if func is not np.dot and args and issubclass(type(args[0]), (list, tuple)) else args[:2]
            if _stored_complex(held):
                return _COMPLEX_HANDLED[func](*args, **kwargs)
        impl = _HANDLED.get(func)
        if impl is None:
            name = getattr(func, "__name__", str(func))
            raise UnsupportedOperationError(f"the NumPy function {name} is not supported on quantities with errors; "
                                            + _instead(name, len(args) + len(kwargs) > 1))
        return impl(*args, **kwargs)


def _instead(name: str, others: bool) -> str:
    """What the refusal of the NumPy function ``name`` says to write, for an array a of any dimension (each expression
    is run by G76); ``others``: the call has other arguments than the array."""
    if name not in _INSTEAD:
        return _MOVE if name in _MOVES else _WRAP
    return _INSTEAD[name] + ("; the other arguments of this call are not read: adapt the expression"
                             if others and name != "polyval" else "")


_WRAP = ("for a differentiable function f of the values, write ec.wrap(f, array_input=True)(a.ravel()): f receives a "
         "one-dimensional array and returns a number, or k numbers with n_outputs=k; at order 2, for a function that "
         "is piecewise linear (np.median, np.percentile), give hessian=lambda v: np.zeros((v.size, v.size)), or "
         "np.zeros((k, v.size, v.size)) for k numbers; in a certified model, give gradient= (and hessian= at order 2)")
_ELEMENTS = "ec.array([ec.wrap(f)(q) for q in a.ravel()]).reshape(a.shape)"
_EACH = "; for a differentiable function f of numbers, write ec.wrap(f)(q), or, for the elements of an array, " + _ELEMENTS
_STEPS = {np.floor, np.ceil, np.rint, np.trunc, np.sign, np.signbit, np.heaviside, np.floor_divide, np.isnan, np.isinf, np.isfinite,
          np.spacing}
_STEP = ("; it is not differentiable, and its derivative between the jumps is 0: its result would have no error. Apply it to the "
         "numbers without their errors, a.values, or q.value for one quantity")
_PAIRS = {np.modf: "; for the fractional part, write a - np.trunc(a.values), with q and q.value for one quantity; the integer part, "
                   "np.trunc(a.values), has no error",
          np.frexp: "; for the mantissa, write a / 2.0 ** np.frexp(a.values)[1], with q and q.value for one quantity; the exponent, "
                    "np.frexp(a.values)[1], has no error"}
_VALUES = ". a.values are the numbers without their errors, for a plot or a display"
_MOVE = ("it only moves the elements: use a.ravel(), a.reshape, a.transpose or an index; for any such function f, with "
         "its other arguments, a.ravel()[f(np.arange(a.size).reshape(a.shape))]")
_MOVES = set("ravel squeeze expand_dims flip flipud fliplr roll rot90 take copy swapaxes moveaxis rollaxis broadcast_to "
             "atleast_2d atleast_3d repeat tile delete".split())
_LINE = ("the line fitted to quantities x and y is ec.linalg.solve(A.T @ A, A.T @ y) with A = ec.array([[q, 1.0] for q in x]), "
         "see 'From a fit to a result'")
_INSTEAD = {
    "atleast_1d": _MOVE + ". If a function of SciPy called it (curve_fit and least_squares do, on abscissae that are quantities): " + _LINE,
    "polyfit": "for ordinates a whose errors are independent, and abscissae x that are numbers, write m.fitted(*np.polyfit(x, "
               "a.values, 1, w=1 / a.std, cov='unscaled')); otherwise, " + _LINE,
    "argmax": "a.values.argmax() is the index in the flattened array, a.ravel()[a.values.argmax()] the element",
    "argmin": "a.values.argmin() is the index in the flattened array, a.ravel()[a.values.argmin()] the element",
    "argsort": "a.values.argsort() gives the indices along the last axis",
    "sort": "a.ravel()[a.values.argsort(axis=None)] gives all the elements in increasing order (equal values are not "
            "reported)",
    "ptp": "write a.max() - a.min(), over all the elements",
    "diff": "write a[..., 1:] - a[..., :-1], along the last axis",
    "trapezoid": "write ((a[..., 1:] + a[..., :-1]) / 2 * np.diff(t)).sum(axis=-1), along the last axis, with a the "
                 "ordinates and t the abscissae",
    "polyval": "with a the coefficients, highest degree first, write a @ x ** np.arange(len(a) - 1, -1, -1.0) for one "
               "x, x[:, None] ** np.arange(len(a) - 1, -1, -1.0) @ a for a one-dimensional array x",
    "std": "a.std holds the standard deviations of the errors; that of the values themselves, over all the elements, "
           "with ddof=0, is ec.sqrt(((a - a.mean()) ** 2).mean())",
    "var": "a.gamma holds the variances of the errors; that of the values themselves, over all the elements, "
           "with ddof=0, is ((a - a.mean()) ** 2).mean()",
}
_INSTEAD["trapz"] = _INSTEAD["trapezoid"]                 # its name before NumPy 2
_INSTEAD.update(dict.fromkeys(("hstack", "vstack", "dstack", "column_stack", "row_stack", "append"),
                              "write np.concatenate([a, b], axis=0) along an axis of the arrays, "
                              "np.stack([a, b], axis=0) along a new one"))
_INSTEAD.update(dict.fromkeys(("round", "around", "round_", "fix"),
                              "its derivative is zero almost everywhere, and would drop the errors; round the nominal "
                              "values for display, np.round(a.values, 2)"))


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


def _broadcast_shape(*shapes) -> tuple:
    """``np.broadcast_shapes``; InputError (never a bare ValueError) for operands whose shapes do not broadcast."""
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError:
        raise InputError(f"operands of shapes {' and '.join(str(tuple(s)) for s in shapes)} cannot be broadcast "
                         "together") from None


def _as_qa(o, m: Model, *, equality=False) -> QuantityArray:
    """Any operand as a QuantityArray of model m (numbers and ndarray: exact, no source)."""
    if isinstance(o, QuantityArray):
        return o
    if isinstance(o, Quantity):
        return QuantityArray._from_quantities(_obj0(o), m)
    if not equality:
        _refuse_signaling_nan(o)
    if isinstance(o, np.ndarray) and o.dtype == object:
        _no_complex(o, "an operand of a quantity", UnsupportedOperationError)
        return QuantityArray._from_quantities(o, m)
    if isinstance(o, (list, tuple)) and _contains_quantity(o):
        res = array(o)
        if m is not None and res._m is not m:  # R3: never merge the sources of two models
            raise ModelMismatchError("these quantities belong to two different models")
        return res
    if o is None or isinstance(o, (str, bytes)):
        raise UnsupportedOperationError(f"unsupported operand of type {type(o).__name__}")
    _no_complex(o, "an operand of a quantity", UnsupportedOperationError)
    raw = np.asarray(o)
    if raw.dtype == object and isinstance(o, numbers.Real) and not equality:
        raw = np.asarray(_num(m, o))
    if raw.dtype.kind not in "biuf":  # complex, strings, objects: not supported, never truncated
        raise UnsupportedOperationError(f"unsupported operand of dtype {raw.dtype} (real numbers only)")
    v = raw.astype(float)
    if m._cert and v.size:
        if raw.dtype.kind in "iu" and not np.all(np.abs(v) < 2.0**53):  # 2^53 + 1 rounds to 2^53: strict bound
            for f, i in zip(v.ravel().tolist(), raw.ravel().tolist()):
                if f != i:
                    raise UncertifiedError(f"certified mode: the operand {i!r} is not a floating-point number; it "
                                           "would be rounded twice")
        if raw.dtype.kind == "f" and raw.dtype.itemsize > 8 and not np.all(v.astype(raw.dtype) == raw):
            raise UncertifiedError("certified mode: an operand of extended precision is not a floating-point number "
                                   "of double precision; it would be rounded twice")
        if not np.all(np.isfinite(v)):
            raise NonFiniteError("certified mode: an operand is not finite")
    sh = v.shape
    bb = m._bb
    return QuantityArray._make(m, v, np.zeros(sh + (0,)), _EMPTY_IDX, np.zeros(sh) if m._order == 2 else None,
                               np.zeros(sh + (0,), dtype=bool), _EMPTY_IDX,
                               np.zeros(sh + (0,)) if bb else None, _EMPTY_IDX, np.zeros(sh + (0,)) if bb else None,
                               check=False, exact=True)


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


def _dep_mask(x: QuantityArray) -> np.ndarray:
    """The elements that depend on an error (``_core._new``): the stored mask, else a non-empty sharp or a non-zero
    bias."""
    if x._D is not None:
        return x._D
    dm = np.any(x._S != 0.0, axis=-1)
    return dm if x._A is None else dm | (x._A != 0.0)


def _check_null_jet(name: str, where, *xs: QuantityArray, cut: str = "", p=None) -> None:
    """NonDifferentiableError where the function is not smooth and an errorless element is not a constant (R1),
    unless its null jet determines the result there (``_core._null_jet_determined``)."""
    if not xs:
        return
    ok = _null_jet_determined(name, xs[0]._m, p)
    for x in xs:
        dm = _dep_mask(x)
        shape = np.broadcast_shapes(np.shape(where), dm.shape, np.shape(ok))
        if np.any(np.broadcast_to(where, shape) & np.broadcast_to(dm, shape) & ~np.broadcast_to(ok, shape)):
            raise _null_jet_error(name, cut)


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
def _fit(a, shape):
    """``np.broadcast_to``, without its cost where the shape is already the one asked for."""
    return a if a.shape == shape else np.broadcast_to(a, shape)


def _carries_mask(x: QuantityArray) -> np.ndarray:
    """The elements with a sharp, a bias or a term of the breakdown (``_core._carries``)."""
    m = np.any(x._S != 0.0, axis=-1)
    if x._A is not None:
        m = m | (x._A != 0.0)
    return m if x._B is None else m | np.any(x._B != 0.0, axis=-1) | np.any(x._K != 0.0, axis=-1)


def _small_lanes(name: str, at: tuple, operands: tuple, *d):
    """The rule of ``_engine`` for a function whose derivatives ``d`` = (f, fx, ...) are partly below 2^-1000:
    (name, nominal values, positions, where a derivative is infinite), or None in the ordinary case, told by one pass
    over a second derivative."""
    if not at[0].size:
        return None
    if len(at) == 1:
        if np.abs(d[2]).min() >= _rules.UNARY_BOUND or name == "abs":
            return None
        small = (np.abs(d[2]) < _rules.UNARY_BOUND) & (at[0] != 0.0)
    else:
        if name == "div" and np.abs(d[5]).min() >= _rules.DIV_BOUND:
            return None
        if name == "hypot" and np.all(_rules.hypot_ordinary(d[1], d[2], d[4])):
            return None
        if name == "pow" and np.all(_rules.pow_ordinary(*at, d[0])):
            return None
        if name == "atan2" and np.abs(d[3]).min() >= _rules.ATAN2_BOUND:
            return None
        small = np.broadcast_to(_rules.small_binary(name, *at, *d, *(_carries_mask(o) for o in operands)), at[0].shape)
    return _rule_lanes(name, at, small, d)


def _rule_lanes(name, at, small, d):
    lanes = np.flatnonzero(small)
    if not len(lanes):
        return None
    finite = np.ones(small.shape, dtype=bool)
    for t in d:
        finite = finite & np.isfinite(t)
    return name, at, lanes, ~finite.reshape(-1)[lanes]


def _wide_lanes(m: Model, rule, sup, operands, old, changed=None):
    """The outputs (S, A, B, K) of ``_engine`` with those of the positions of ``rule`` recomputed from derivatives of
    unbounded exponent (``_wide``) and replaced where they are wrong. ``operands``: (S, A, B, K) of each operand, in
    the shape and the supports of the result. An output refused because a derivative is infinite stays refused."""
    name, at, lanes, infinite = rule
    N = old[0].size // old[0].shape[-1] if old[0].size else int(np.prod(old[0].shape[:-1]))

    def rows(t, vector):
        if t is None:
            return None
        return np.asarray(t).reshape((N, t.shape[-1]) if vector else (N,))[lanes]

    parts = [[rows(t, i != 1) for i, t in enumerate(o)] for o in operands]
    d1, d2 = _wide.derivatives(name, *(np.ravel(v)[lanes] for v in at))
    n = len(parts)
    d2 = {k: d for k, d in d2.items() if k[1] < n}
    S, A, B, K = ([p[i] for p in parts] for i in range(4))
    new = _wide.propagate(d1[:n], d2, S, [_partner(m, s, sup) for s in S], A, B, K,
                          [rows(t, i != 1) for i, t in enumerate(old)])
    if changed is not None:
        differ = np.zeros(len(lanes), dtype=bool)
        for i, r in enumerate(new):
            if r is not None:
                d = r != rows(old[i], i != 1)
                differ |= d if i == 1 else d.any(axis=1)
        changed.append(lanes[differ])
    out = []
    for i, (t, r) in enumerate(zip(old, new)):
        if t is not None:
            shape = t.shape
            t = np.array(t).reshape((N, shape[-1]) if i != 1 else (N,))
            if np.any(infinite):
                w = infinite[:, None] if i != 1 else infinite
                r = np.where(w & ~np.isfinite(t[lanes]), t[lanes], r)
            t[lanes] = r
            t = t.reshape(shape)
        out.append(t)
    return out


def wide_scalar(name: str, operands: tuple, at: tuple, f, q: Quantity | None, error) -> Quantity:
    """``_core._wide_rule``: the scalar result ``q`` of the ordinary engine (None where it raised ``error``) with its
    wrong outputs replaced."""
    keep = [i for i, o in enumerate(operands) if isinstance(o, Quantity)]
    qs = [operands[i] for i in keep]
    m = qs[0]._m
    two, bb = m._order == 2, m._bb
    sup = sorted(set().union(*[o._s for o in qs], *[o._kappa or () for o in qs]))
    bg = sorted(set().union(*[o._beta or () for o in qs]))
    supa = np.array(sup, dtype=np.intp)

    def row(d, keys):
        return np.array([[d.get(k, 0.0) for k in keys]], dtype=float).reshape(1, len(keys))

    d1, d2 = _wide.derivatives(name, *(np.array([float(v)]) for v in at))
    d2 = {(keep.index(i), keep.index(j)): d for (i, j), d in d2.items() if i in keep and j in keep}
    S = [row(o._s, sup) for o in qs]
    bb = bb and two

    def rows(o):
        return row(o._s, sup), np.array([o._a]) if two else None, *(
            (row(o._beta, bg), row(o._kappa, sup)) if bb else (None, None))

    old = rows(q) if q is not None else [None if t is None else np.full(t.shape, np.nan) for t in rows(qs[0])]
    new = _wide.propagate([d1[i] for i in keep], d2, S, [_partner(m, s, supa) for s in S],
                          [np.array([o._a]) for o in qs] if two else None,
                          [row(o._beta, bg) for o in qs] if bb else None,
                          [row(o._kappa, sup) for o in qs] if bb else None, old)
    if q is not None and all(a is None or np.array_equal(a, b) for a, b in zip(old, new)):
        return q
    if error is not None and any(t is not None and np.any(np.isnan(t)) for t in new):
        raise error
    nS, nA, nB, nK = new
    s, beta, kappa = ({k: v for k, v in zip(keys, t[0].tolist()) if v} if t is not None else None
                      for keys, t in ((sup, nS), (bg, nB), (sup, nK)))
    try:
        return _new(m, f, s, float(nA[0]) if two else None, frozenset().union(*[o._z for o in qs]) if two else _EMPTY,
                    beta, kappa, d=any(o._d for o in qs))
    except NonFiniteError:
        if error is not None:
            raise error
        raise


def _engine(x: QuantityArray, y: QuantityArray | None, f, fx, fy, fxx, fxy, fyy, linear=False,
            exact=False, rule=None, changed=None) -> QuantityArray:
    """f(x, y) element by element (y None: one argument), with the propagation rules of the sharp and the bias (and of its breakdown).
    ``exact``: every output is one rounding of an exact sum or product (certified mode; see ``apply_ufunc``);
    ``rule``: the positions where a derivative may be inaccurate (``_small_lanes``); ``changed`` receives those where
    an output was replaced."""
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
        Sx = _fit(_expand(x._S, x._sup, sup), shape + (k,))
        Sy = _fit(_expand(y._S, y._sup, sup), shape + (k,))
        S = _m0(fx[..., None], Sx) + _m0(fy[..., None], Sy)
    else:
        sup = x._sup
        k = len(sup)
        Sx = _fit(x._S, shape + (k,))
        Sy = None
        S = _m0(fx[..., None], Sx)
    D = _fit(_dep_mask(x), shape)
    if y is not None:
        D = D | _fit(_dep_mask(y), shape)
    if m._order == 1:
        Zs = np.zeros(shape + (0,), dtype=bool)
        if rule is not None:
            S = _wide_lanes(m, rule, sup, [(t, None, None, None) for t in ((Sx, Sy) if two else (Sx,))],
                            (S, None, None, None), changed)[0]
        return QuantityArray._make(m, f, S, sup, None, Zs, _EMPTY_IDX, None, _EMPTY_IDX, None, exact=exact, D=D)
    Ax = _fit(x._A, shape)
    A = _m0(fx, Ax)
    if two:
        A = A + _m0(fy, _fit(y._A, shape))
    if not linear:
        fxx = np.asarray(fxx, dtype=float)
        nzx = np.any(Sx != 0.0, axis=-1)
        Px = _partner(m, Sx, sup)
        with np.errstate(all="ignore"):
            curv = _m0(fxx, np.sum(Sx * Px, axis=-1), nzx)
            if two:
                fxy = np.asarray(fxy, dtype=float)
                fyy = np.asarray(fyy, dtype=float)
                nzy = np.any(Sy != 0.0, axis=-1)
                Py = _partner(m, Sy, sup)
                curv = curv + 2.0 * _m0(fxy, np.sum(Sx * Py, axis=-1), nzx & nzy) + _m0(fyy, np.sum(Sy * Py, axis=-1),
                                                                                         nzy)
        half = 0.5 * curv
        lost = None
        if y is not None:
            lost = ~np.isfinite(curv)
            if np.any(lost):
                half = _recover_curvature(curv, fxx, fxy if two else 0., fyy if two else 0.,
                                          Sx, Sy, Px, Py if two else None)
            else:
                lost = None
        if lost is not None:
            # Preserve the curvature sign only when the linear zero is exact.
            exact_zero = (A == 0.0) & ((fx == 0.0) | (Ax == 0.0))
            if two:
                exact_zero &= (fy == 0.0) | (_fit(y._A, shape) == 0.0)
            A = np.where(lost & exact_zero, half, A + half)
        else:
            A = A + half
    # structural dependency on groups with an assumed zero bias
    if two:
        zg = _union(x._zg, y._zg)
        Z = (_fit(_expand(x._Z, x._zg, zg, bool), shape + (len(zg),))
             | _fit(_expand(y._Z, y._zg, zg, bool), shape + (len(zg),)))
    else:
        zg = x._zg
        Z = _fit(x._Z, shape + (len(zg),))
    B = K = None
    bg = _EMPTY_IDX
    if m._bb:
        Kx = _fit(_expand(x._K, x._sup, sup), shape + (k,))
        if two:
            bg = _union(x._bg, y._bg)
            Bx = _fit(_expand(x._B, x._bg, bg), shape + (len(bg),))
            By = _fit(_expand(y._B, y._bg, bg), shape + (len(bg),))
            B = _m0(fx[..., None], Bx) + _m0(fy[..., None], By)
            Ky = _fit(_expand(y._K, y._sup, sup), shape + (k,))
            K = _m0(fx[..., None], Kx) + _m0(fy[..., None], Ky)
        else:
            bg = x._bg
            B = _m0(fx[..., None], _fit(x._B, shape + (len(bg),)))
            K = _m0(fx[..., None], Kx)
        if not linear:
            recovering = y is not None and np.any(~np.isfinite(curv))
            with np.errstate(**({"all": "ignore"} if recovering or rule is not None else {})):
                curvK = _m0(fxx[..., None], Sx * Sx, Sx != 0.0)
                if two:
                    curvK = (curvK + 2.0 * _m0(fxy[..., None], Sx * Sy, (Sx != 0.0) & (Sy != 0.0))
                             + _m0(fyy[..., None], Sy * Sy, Sy != 0.0))
            halfK = 0.5 * curvK
            recover = (~np.isfinite(curv))[..., None] | ~np.isfinite(curvK)
            if y is not None and np.any(recover):
                halfK = _recover_curvature(curvK, fxx[..., None], fxy[..., None] if two else 0.,
                                          fyy[..., None] if two else 0., Sx[..., None],
                                          Sy[..., None] if two else None, Sx[..., None],
                                          Sy[..., None] if two else None, recover=recover)
            K = np.where(recover & (K == 0.0), halfK, K + halfK) if y is not None else K + halfK
    if rule is not None:
        if not m._bb:
            Bx = Kx = By = Ky = None
        elif not two:
            Bx = _fit(x._B, shape + (len(bg),))
        S, A, B, K = _wide_lanes(m, rule, sup, [(Sx, Ax, Bx, Kx)]
                                 + ([(Sy, _fit(y._A, shape), By, Ky)] if two else []), (S, A, B, K), changed)
    return QuantityArray._make(m, f, S, sup, A, np.ascontiguousarray(Z), zg, B, bg, K, exact=exact, D=D)


def _recover_curvature(curv, fxx, fxy, fyy, sx, sy, px, py, *, recover=None):
    """Keep every finite element's original bits; rescale only overflowing binary curvatures."""
    out = np.array(0.5 * curv)
    args = [np.broadcast_to(v, out.shape) for v in (fxx, fxy, fyy)]
    if recover is None:
        recover = ~np.isfinite(curv)
    for ix in zip(*np.nonzero(np.asarray(recover).reshape(-1))):
        j = ix[0]
        index = np.unravel_index(j, out.shape)
        xx = zip(sx[index], px[index])
        xy = zip(sx[index], py[index]) if py is not None else ()
        yy = zip(sy[index], py[index]) if sy is not None else ()
        out.flat[j] = _rescaled_sharp_curvature(*(v.flat[j] for v in args), xx, xy, yy)
    return out


# ======================================================================================================================
# Certified engine (Model(certified=True)): the rational rules and log, computed exactly and rounded once per output
# ======================================================================================================================
def _cert_parts(x: QuantityArray, shape: tuple, sup: np.ndarray, bg: np.ndarray) -> tuple:
    """(value, sharp, bias, β, κ) of x broadcast to shape, the sharp and κ on the support sup, β on the groups bg."""
    v = np.broadcast_to(x._v, shape)
    S = np.broadcast_to(_expand(x._S, x._sup, sup), shape + (len(sup),))
    A = None if x._A is None else np.broadcast_to(x._A, shape)
    B = K = None
    if x._B is not None:
        B = np.broadcast_to(_expand(x._B, x._bg, bg), shape + (len(bg),))
        K = np.broadcast_to(_expand(x._K, x._sup, sup), shape + (len(sup),))
    return v, S, A, B, K


def _cert_zstruct(m: Model, xs: list, shape: tuple) -> tuple:
    """(Z, zg) of a result that depends on the operands xs, as in ``_engine``."""
    if m._order == 1:
        return np.zeros(shape + (0,), dtype=bool), _EMPTY_IDX
    zg = xs[0]._zg
    for q in xs[1:]:
        zg = _union(zg, q._zg)
    Z = np.zeros(shape + (len(zg),), dtype=bool)
    for q in xs:
        Z = Z | np.broadcast_to(_expand(q._Z, q._zg, zg, bool), shape + (len(zg),))
    return np.ascontiguousarray(Z), zg


def _cert_check(m: Model) -> None:
    if m._pair is not None:  # pragma: no cover - the paired mode belongs to internal models, never certified
        raise UncertifiedError(_UNCERTIFIED)


def _cert_engine(kind: str, x: QuantityArray, y: QuantityArray | None = None, k: int | None = None) -> QuantityArray:
    """kind 'mul', 'div' (two operands), 'pow' (k an integer other than 0 and 1) or 'log', element by element, each
    output the float nearest to the exact value of the rule (``_certified``)."""
    from . import _certified

    m = x._m
    _cert_check(m)
    if y is not None and y._m is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    xs = [x] if y is None else [x, y]
    shape = np.broadcast_shapes(*[q._v.shape for q in xs])
    sup, bg = x._sup, x._bg
    if y is not None:
        sup, bg = _union(sup, y._sup), _union(bg, y._bg)
    order2, bb = m._order == 2, m._bb
    px = _cert_parts(x, shape, sup, bg)
    if kind == "mul":
        out = _certified.mul(px, _cert_parts(y, shape, sup, bg), order2, bb)
    elif kind == "div":
        out = _certified.div(px, _cert_parts(y, shape, sup, bg), order2, bb)
    elif kind == "pow":
        out = _certified.power(px, k, order2, bb)
    else:
        out = _certified.log(px, order2, bb)
    v, S, A, B, K = out
    Z, zg = _cert_zstruct(m, xs, shape)
    return QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg if bb else _EMPTY_IDX, K, exact=True,
                               D=_dep_union(xs, shape))


def _cert_pow(x: QuantityArray, p: np.ndarray, singular=None) -> QuantityArray:
    """x ** p for an array p of exponents (floats, exactly): each distinct exponent on its elements; an integer by the
    rational rule (_certified.power), another float by the rule of x^p (_certmath; singular: x = 0, errorless, where
    the result is an exact 0)."""
    m = x._m
    _cert_check(m)
    shape = np.broadcast_shapes(x._v.shape, p.shape)
    sup, bg = x._sup, x._bg
    order2, bb = m._order == 2, m._bb
    parts = _cert_parts(x, shape, sup, bg)
    n = int(np.prod(shape))
    flat = [None if P is None else P.reshape((n,) + P.shape[len(shape):]) for P in parts]
    kf = np.broadcast_to(p, shape).reshape(n)
    sg = np.zeros(n, dtype=bool) if singular is None else np.broadcast_to(singular, shape).reshape(n)
    out = [None if P is None else np.zeros(P.shape) for P in flat]
    from . import _certified, _certmath

    ks = [int(k) if k == math.floor(k) else k for k in np.unique(kf).tolist()]
    for k in ks:
        idx = np.flatnonzero(kf == k)
        sub = [None if P is None else P[idx] for P in flat]
        if k == 0:                       # an exact 1: no sharp, no bias, no breakdown
            res = [np.ones(len(idx))] + [None if P is None else np.zeros(P.shape) for P in sub[1:]]
        elif k == 1:                     # x itself
            res = sub
        elif isinstance(k, int):
            res = _cert_int_pow(sub, k, order2, bb)
        else:
            pts = [_certmath.point_fpow(float(t), k, bool(z)) for t, z in zip(sub[0].tolist(), sg[idx].tolist())]
            res = _certmath.apply(pts, [sub], order2, bb)
        for o, r in zip(out, res):
            if o is not None:
                o[idx] = r
    v, S, A, B, K = (None if o is None else o.reshape(shape + o.shape[1:]) for o in out)
    Z, zg = _cert_zstruct(m, [x], shape)
    D = np.broadcast_to(_dep_mask(x), shape)       # as in the default mode (x ** 0 of an array depends on x)
    return QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg if bb else _EMPTY_IDX, K, exact=True, D=D)


_EXACT_POW_BITS = 4096           # an element whose exact x^|k| would be longer takes the bounds of e^(k ln|x|)


def _cert_int_pow(sub: list, k: int, order2: bool, bb: bool) -> list:
    """x ** k for an integer k (not 0, 1) on the flat parts sub: from the exact integer x^|k| (_certified.power) on the
    elements where it stays short, in parts within the budget of one exact computation; elsewhere by the bounds of
    _certmath (x^k is then a rational whose odd part has far more than 54 bits: neither a float nor halfway between
    two, so its bounds separate)."""
    from . import _certified, _certmath

    vals = sub[0].tolist()
    bits = [_certified.power_bits([t], k) for t in vals]
    res = [None if P is None else np.zeros(P.shape) for P in sub]
    chunk, total = [], 0
    chunks = []
    for i, b in enumerate(bits):
        if b <= _EXACT_POW_BITS:
            if total + b > _certified._POW_BUDGET:
                chunks.append(chunk)
                chunk, total = [], 0
            chunk.append(i)
            total += b
    chunks.append(chunk)
    for c in chunks:
        if c:
            idx = np.asarray(c)
            r = _certified.power([None if P is None else P[idx] for P in sub], k, order2, bb)
            for o, t in zip(res, r):
                if o is not None:
                    o[idx] = t
    far = np.asarray([i for i, b in enumerate(bits) if b > _EXACT_POW_BITS], dtype=int)
    if far.size:
        pts = [_certmath.point_fpow(vals[i], float(k)) for i in far.tolist()]
        r = _certmath.apply(pts, [[None if P is None else P[far] for P in sub]], order2, bb)
        for o, t in zip(res, r):
            if o is not None:
                o[far] = t
    return res


def _exact_exponents(m: Model, yo) -> np.ndarray:
    """The exponents of a power as floats; in the certified mode only numbers that are floats exactly (otherwise
    UncertifiedError: the exponent would be rounded before the power)."""
    _no_complex(yo, "an exponent", UnsupportedOperationError)
    _refuse_signaling_nan(yo, exponent=True)
    try:
        if not m._cert:
            return np.asarray(yo, dtype=float)
        if isinstance(yo, numbers.Real) or (isinstance(yo, np.ndarray) and yo.dtype.kind in "biuf"):
            raw = np.asarray(yo)
        else:
            raw = np.asarray(yo, dtype=object)
        p = raw.astype(float)
    except OverflowError:                 # distinguish numeric overflow from an unchecked user conversion
        if _has_unchecked_exponent_sequence(yo):
            raise                         # customised sequences keep their conversion exceptions from 0.3.3
        raise UnsupportedOperationError(f"an exponent: {_beyond_floats()}") from None
    for f, i in zip(p.ravel().tolist(), raw.ravel().tolist()):
        if not np.isfinite(f):
            raise DomainError("the exponent must be finite")
        if f != i:
            raise UncertifiedError(f"certified mode: the exponent {i!r} is not a floating-point number; it would be "
                                   "rounded twice")
    if raw.dtype.kind == "f" and raw.dtype.itemsize > 8 and not np.all(p.astype(raw.dtype) == raw):
        raise UncertifiedError("certified mode: an exponent of extended precision is not a floating-point number of "
                               "double precision; it would be rounded twice")
    return p


def cert_scalar(kind: str, a, b=None, k: int | None = None) -> Quantity:
    """The certified engine on scalar operands (quantities and numbers): one implementation of each rule for both
    storages."""
    m = _model_of((a, b))
    x = _as_qa(a, m)
    y = None if b is None else _as_qa(b, m)
    if kind == "pow":
        return _cert_pow(x, np.asarray(float(k)))._element(0)
    return _cert_engine(kind, x, y, k)._element(0)


def _cert_apply(points: list, xs: list, shape: tuple) -> QuantityArray:
    """The certified rule of one point per element (_certmath) applied to the operands xs (one or two arrays of one
    model, broadcast to shape)."""
    from . import _certmath

    m = xs[0]._m
    _cert_check(m)
    for q in xs[1:]:
        if q._m is not m:
            raise ModelMismatchError("these quantities belong to two different models")
    sup, bg = xs[0]._sup, xs[0]._bg
    for q in xs[1:]:
        sup, bg = _union(sup, q._sup), _union(bg, q._bg)
    order2, bb = m._order == 2, m._bb
    n = int(np.prod(shape))
    ops = []
    for q in xs:
        P = _cert_parts(q, shape, sup, bg)
        ops.append([None if t is None else np.asarray(t).reshape((n,) + np.shape(t)[len(shape):]) for t in P])
    v, S, A, B, K = _certmath.apply(points, ops, order2, bb)
    v = v.reshape(shape)
    S = S.reshape(shape + (len(sup),))
    if A is not None:
        A = A.reshape(shape)
    if bb:
        B = B.reshape(shape + (len(bg),))
        K = K.reshape(shape + (len(sup),))
    Z, zg = _cert_zstruct(m, xs, shape)
    return QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg if bb else _EMPTY_IDX, K, exact=True,
                               D=_dep_union(xs, shape))


def _cert_unary(name: str, x: QuantityArray) -> QuantityArray:
    """A one-argument function in the certified mode (its domain already checked): log by its rational rule, the
    others by _certmath; at a point where the function is not differentiable, an errorless element gets the value and
    zero derivatives, as in the default mode."""
    from . import _certmath

    if name == "log":
        return _cert_engine("log", x)
    _, _, nondiff = _rules.UNARY[name]
    v = x._v
    nd = np.zeros(v.shape, dtype=bool) if nondiff is None else np.broadcast_to(np.asarray(nondiff(v), dtype=bool),
                                                                               v.shape)
    if np.any(nd):
        if np.any(nd & ~_errorless_mask(x)):
            raise NonDifferentiableError(f"{name} is not twice differentiable (or has an infinite derivative) "
                                         "at an element that carries an error")
        _check_null_jet(name, nd, x)
        _check_bias_at(name, nd, x)
    pts = [_certmath.point(name, t, z) for t, z in zip(v.ravel().tolist(), nd.ravel().tolist())]
    return _cert_apply(pts, [x], v.shape)


def _cert_reduce(x: QuantityArray, ax: tuple, count: int | None):
    from . import _certified

    _cert_check(x._m)
    parts = (x._v, x._S, x._A, x._B, x._K)
    v, S, A, B, K = _certified.reduce(parts, ax, count)
    return QuantityArray._make(x._m, v, S, x._sup, A, x._Z.any(axis=ax), x._zg, B, x._bg, K, exact=True,
                               D=_dep_mask(x).any(axis=ax))


def _unary_array(name: str, x: QuantityArray) -> QuantityArray:
    derivs, domain, nondiff = _rules.UNARY[name]
    v = x._v
    if domain is not None and np.any(domain(v)):
        raise DomainError(f"{name}: an argument is outside the domain of the function")
    if x._m._cert:
        return _cert_unary(name, x)
    with np.errstate(all="ignore"):
        f, f1, f2 = derivs(v)
    f, f1, f2 = (_fit(np.asarray(t, dtype=float), v.shape) for t in (f, f1, f2))
    if nondiff is not None:
        nd = np.asarray(nondiff(v))
        if np.any(nd):
            if np.any(nd & ~_errorless_mask(x)):
                raise NonDifferentiableError(f"{name} is not twice differentiable (or has an infinite derivative) "
                                             "at an element that carries an error")
            _check_null_jet(name, nd, x)
            _check_bias_at(name, nd, x)
            with np.errstate(all="ignore"):
                f = np.where(nd, _rules.VALUE[name](v), f)
            f1 = np.where(nd, 0.0, f1)
            f2 = np.where(nd, 0.0, f2)
    return _engine(x, None, f, f1, 0.0, f2, 0.0, 0.0, rule=_small_lanes(name, (v,), (x,), f, f1, f2))


def _binary_fn_array(name: str, x: QuantityArray, y: QuantityArray) -> QuantityArray:
    """atan2 / hypot element by element (x: first argument)."""
    _broadcast_shape(x._v.shape, y._v.shape)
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
    _check_null_jet(name, origin, x, y)
    if name == "atan2":
        _check_null_jet(name, (xv == 0.0) & (yv < 0.0), x, cut=" (on the cut, where atan2 is discontinuous)")
    _check_bias_at(name, origin, x, y)
    if name == "atan2":
        _check_bias_at(name, (xv == 0.0) & (yv < 0.0), x)
    if x._m._cert or y._m._cert:
        from . import _certmath

        pts = [_certmath.point2(name, a, b, o) for a, b, o in zip(xv.ravel().tolist(), yv.ravel().tolist(),
                                                                  origin.ravel().tolist())]
        return _cert_apply(pts, [x, y], xv.shape)
    with np.errstate(all="ignore"):
        f, fx, fy, fxx, fxy, fyy = _rules.BINARY[name](xv, yv)
        if np.any(origin):
            f = np.where(origin, _rules.VALUE[name](xv, yv), f)
            fx, fy, fxx, fxy, fyy = (np.where(origin, 0.0, d) for d in (fx, fy, fxx, fxy, fyy))
    return _engine(x, y, f, fx, fy, fxx, fxy, fyy, rule=_small_lanes(name, (xv, yv), (x, y), f, fx, fy, fxx, fxy, fyy))


def _is_exact_operand(o) -> bool:
    return not isinstance(o, (Quantity, QuantityArray))


def _is_constant(x: QuantityArray) -> bool:
    """No source, no bias and no bias breakdown: every term an operation forms from x is an exact 0 or an exact
    product of its values."""
    return (not _has_sources(x) and (x._A is None or not np.any(x._A))
            and (x._B is None or not np.any(x._B)) and (x._K is None or not np.any(x._K)))


def _power_recovered_array(x, result, original, at, lanes):
    """Among the positions ``lanes``, those with an output that differs from the ordinary engine's: compute them exactly
    from derivatives of guarded precision (``_core._power_recovered``), preserving dense broadcasting and structure."""
    S, A, B, K = [None if v is None else v.copy() for v in (result._S, result._A, result._B, result._K)]
    positions = np.broadcast_to(np.arange(x.size).reshape(x.shape), result.shape)
    scaled = {}
    f, f1, f2 = (np.broadcast_to(t, result.shape).reshape(-1)[lanes] for t in original)
    _, f1, f2 = _rules.pow_number_scaled(*(v.reshape(-1)[lanes] for v in at), original=(f, f1, f2), scaled=scaled)
    for j, derivatives in scaled.items():
        i = int(lanes[j])
        q = _power_recovered(x._element(int(positions.flat[i])), result._element(i), f1[j], f2[j], derivatives)
        S.reshape(result.size, len(result._sup))[i] = [q._s.get(int(k), 0.) for k in result._sup]
        if A is not None:
            A.flat[i] = q._a
        if B is not None:
            B.reshape(result.size, len(result._bg))[i] = [q._beta.get(int(k), 0.) for k in result._bg]
            K.reshape(result.size, len(result._sup))[i] = [q._kappa.get(int(k), 0.) for k in result._sup]
    return QuantityArray._make(x._m, result._v, S, result._sup, A, result._Z, result._zg,
                               B, result._bg, K, D=result._D)


def _pow_array(xo, yo, m: Model, marked: bool = False) -> QuantityArray:
    """xo ** yo. ``marked``: an exponent as given (yo) is not an integer but its float is one (``_read_exponent``)."""
    x = _as_qa(xo, m)
    if _is_exact_operand(yo):
        p = _exact_exponents(m, yo)
        if not np.all(np.isfinite(p)):
            raise DomainError("the exponent must be finite")
        _broadcast_shape(x._v.shape, p.shape)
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
        _check_null_jet("pow", nondiff, x, p=pv)
        _check_bias_at("pow", nondiff, x)
        if m._cert:
            return _cert_pow(x, pv, nondiff)
        # after the refusals of 0.3.3, before the computation: an exponent that is not an integer (its float is one)
        # with a negative base is outside the domain; then a negative base with an integer exponent out of [2 − 2^53,
        # 2^53]
        if marked and np.any(np.broadcast_to(_not_integer_mask(yo, p.shape), xv.shape) & (xv < 0.0)):
            raise DomainError("an element is outside the domain of the power function: its base is negative and its "
                              "exponent is not an integer (only its float is one)")
        _refuse_far_negative_power(xv, pv)
        with np.errstate(all="ignore"):
            original = _rules.pow_number(xv, pv)
            f, f1, f2 = original
            small = _rules.small_power(p, f1, f2) if not (p.ndim == 0 and (p == 0. or p == 1.)) else np.False_
            if small.any():
                # the derivatives are exact for the exponents 0, 1 and 2
                small = small & (xv != 0.) & (pv != 0.) & (pv != 1.) & (pv != 2.) & ~nondiff
                rule, changed = _rule_lanes("powers", (xv, pv), small, original), []
                result = _engine(x, None, *(np.where(nondiff, 0., t) for t in (f, f1)), 0., np.where(nondiff, 0., f2),
                                 0., 0., rule=rule, changed=changed)
                if changed and len(changed[0]):
                    return _power_recovered_array(x, result, original, (xv, pv), changed[0])
                return result
        f1 = np.where(nondiff, 0.0, f1)
        f2 = np.where(nondiff, 0.0, f2)
        f = np.where(nondiff, 0.0, f)
        # p == 0 gives an exact 1 and p == 1 the operand itself: f1, f2 are exact there (pow_number).
        return _engine(x, None, f, f1, 0.0, f2, 0.0, 0.0)
    y = _as_qa(yo, m)
    if not np.all(x._v > 0.0):
        raise DomainError("x ** y with an exponent carrying errors requires x > 0")
    _broadcast_shape(x._v.shape, y._v.shape)
    xv, yv = np.broadcast_arrays(x._v, y._v)
    if m._cert:
        from . import _certmath

        pts = [_certmath.point_qpow(a, b) for a, b in zip(xv.ravel().tolist(), yv.ravel().tolist())]
        return _cert_apply(pts, [x, y], xv.shape)
    with np.errstate(all="ignore"):
        d = _rules.pow_qq(xv, yv)
    return _engine(x, y, *d, rule=_small_lanes("pow", (xv, yv), (x, y), *d))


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


_METHODS = {"add.accumulate": "cumsum", "add.reduce": "sum", "maximum.reduce": "max", "minimum.reduce": "min"}


def array_ufunc(ufunc, method, inputs, kwargs):
    if method != "__call__":
        call = f"{ufunc.__name__}.{method}"
        name = _METHODS.get(call)
        hint = (f"; write ec.array(x).{name}(), for x a quantity or an array" if isinstance(inputs[0], Quantity) else
                f"; write a.{name}(axis=0), with the axis of this call (0 by default)") if name else ""
        raise UnsupportedOperationError(f"{call} is not supported on quantities with errors{hint}")
    if kwargs:
        raise UnsupportedOperationError(f"keyword arguments of {ufunc.__name__} ({', '.join(kwargs)}) are not "
                                        "supported on quantities with errors")
    return apply_ufunc(ufunc, inputs)


def _scalar_operand(o, cert: bool = False, equality: bool = False):
    """A scalar operand of a ufunc: a Quantity, or a number as a float. When ``cert`` (an arithmetic ufunc of a
    certified model), the number must be a floating-point number already (no rounding before the operation), and
    finite. A number beyond the range of the floats: UnsupportedOperationError, or, for ``==`` and ``!=``
    (``equality``), the number itself, which the scalar ``==`` finds unequal to every value."""
    if isinstance(o, Quantity):
        return o
    if _is_number(o):
        v = _unmasked(o).item() if isinstance(o, (np.ndarray, np.generic)) else o
        try:
            f = float(v)
        except OverflowError:
            if equality:
                return v
            raise UnsupportedOperationError(_beyond_floats(v)) from None
        if cert:
            if not _isfinite(f):
                raise NonFiniteError(f"certified mode: the operand {o!r} is not finite")
            if f != v:
                raise UncertifiedError(f"certified mode: the operand {o!r} is not a floating-point number; it would "
                                       "be rounded twice")
        return f
    if isinstance(o, np.ndarray) and o.ndim == 0 and o.dtype == object and _is_number(o.item()):
        return _scalar_operand(_unmasked(o).item(), cert, equality)
    return None


def _complex_scalar(o) -> bool:
    return (issubclass(type(o), (complex, np.complexfloating))
            or (_is_complex_quantity(o) and getattr(type(o), "_ec_complex_array", False) is not True)
            or (issubclass(type(o), np.ndarray) and o.ndim == 0 and o.dtype.kind == "c"))


def _complex_route(operands) -> bool:
    """Whether operands that are not all scalars hold something complex (a complex number or quantity, an array of
    complex kind or of complex quantities, a sequence that holds one): the arrays of complex quantities take them."""
    from ._real import _stored_complex

    return any(_stored_complex(o) for o in operands)


def apply_ufunc(ufunc, operands):
    """Apply a supported ufunc to operands among quantities, quantity arrays, ndarray and numbers."""
    if ufunc is np.matmul:
        return matmul(*operands)
    equality = ufunc in (np.equal, np.not_equal)
    cert = ufunc not in _CMP and not equality and any(
        isinstance(o, (Quantity, QuantityArray)) and o._m._cert for o in operands)
    marked = False
    if (ufunc is np.power and len(operands) == 2 and not issubclass(type(operands[1]), (Quantity, QuantityArray))
            and not cert):
        marked = _check_integer_exponents(operands[1])    # the exponent as given, before any conversion to floats
    scal = [_scalar_operand(o, cert, equality) for o in operands]
    if all(s is not None for s in scal):
        if marked and isinstance(scal[0], Quantity):   # an exponent that is not an integer, whose float is one
            return _pow_number(scal[0], scal[1], operands[1])
        return _apply_scalar(ufunc, scal)
    # scalar operands, one of them complex (a complex number, a 0-d complex array, a complex quantity): the complex
    # arithmetic (reached only when the real scalar path above does not apply; an order comparison keeps the refusal
    # of the real path, below)
    cx = [s is None and _complex_scalar(o) for o, s in zip(operands, scal)]
    if any(cx) and ufunc not in _CMP and all(c or s is not None for c, s in zip(cx, scal)):
        from ._complex import apply_ufunc_scalar

        return apply_ufunc_scalar(ufunc, operands)
    if ufunc not in _CMP and _complex_route(operands):          # an order comparison keeps the real refusal
        from ._complex_array import apply_ufunc_array

        return apply_ufunc_array(ufunc, operands)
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
        return _engine(x, None, -x._v, -1.0, 0.0, 0.0, 0.0, 0.0, linear=True, exact=True)
    if ufunc is np.positive:
        return _as_qa(operands[0], m)
    if ufunc is np.square:
        return _pow_array(operands[0], 2.0, m)
    if ufunc in (np.add, np.subtract):
        x, y = (_as_qa(o, m) for o in operands)
        sign = 1.0 if ufunc is np.add else -1.0
        _broadcast_shape(x._v.shape, y._v.shape)
        with np.errstate(all="ignore"):
            f = x._v + y._v if sign > 0 else x._v - y._v
        # every output is one sum of two floats (the factors ±1 are exact): certified
        return _engine(x, y, f, 1.0, sign, 0.0, 0.0, 0.0, linear=True, exact=True)
    if ufunc is np.multiply:
        x, y = (_as_qa(o, m) for o in operands)
        _broadcast_shape(x._v.shape, y._v.shape)
        xv, yv = np.broadcast_arrays(x._v, y._v)
        with np.errstate(all="ignore"):
            f, fx, fy, fxx, fxy, fyy = _rules.mul(xv, yv)
        linear = not (_has_sources(x) and _has_sources(y))
        # by an exact constant (no sharp, no bias): every output is one product of two floats, added to an exact 0
        # (certified)
        exact = _is_constant(x) or _is_constant(y)
        if m._cert and not exact:
            return _cert_engine("mul", x, y)
        return _engine(x, y, f, fx, fy, fxx, fxy, fyy, linear=linear, exact=exact)
    if ufunc is np.true_divide:
        x, y = (_as_qa(o, m) for o in operands)
        if np.any(y._v == 0.0):
            raise DomainError("division by an element of nominal value 0")
        _broadcast_shape(x._v.shape, y._v.shape)
        if m._cert:
            return _cert_engine("div", x, y)
        xv, yv = np.broadcast_arrays(x._v, y._v)
        with np.errstate(all="ignore"):
            d = _rules.div(xv, yv)
        return _engine(x, y, *d, linear=not _has_sources(y) and not _has_sources(x),
                       rule=_small_lanes("div", (xv, yv), (x, y), *d))
    if ufunc is np.power:
        return _pow_array(operands[0], operands[1], m, marked)
    if ufunc in _CMP:
        a, b = map(_unmasked, operands)
        av = a.values if isinstance(a, QuantityArray) else (a._v if isinstance(a, Quantity) else np.asarray(a))
        bv = b.values if isinstance(b, QuantityArray) else (b._v if isinstance(b, Quantity) else np.asarray(b))
        _no_complex(av, "an operand of a comparison", UnsupportedOperationError)
        _no_complex(bv, "an operand of a comparison", UnsupportedOperationError)
        _refuse_signaling_nan(av)
        _refuse_signaling_nan(bv)
        _broadcast_shape(np.shape(av), np.shape(bv))
        warn_ties(a, b, av, bv)
        return _CMP[ufunc](av, bv)
    raise _unsupported_ufunc(ufunc)


def _real_values(v):
    """The values of an operand as an ndarray of real numbers, or None when they are not real numbers (objects such as
    quantities inside an object array, strings, complex): the comparison itself then decides, as in 0.3.0 (internal).
    An object array of numbers stays an object array: its == is Python's, exact between an integer and a float (no
    rounding of 2**53 + 1, no overflow of 2**10000)."""
    v = np.asarray(v)
    if v.dtype.kind in "biuf":
        return v
    if v.dtype.kind != "O" or not all(_is_number(e) for e in v.ravel().tolist()):
        return None
    return v


def _tied_errors(o, pos, shape):
    """The errors of the operand o at the tied positions ``pos`` (index arrays in the broadcast shape): (sharps (n, k),
    biases (n,), source ids (k,)), read without any arithmetic (no conversion, no certified rule) (internal)."""
    n = len(pos[0])
    if isinstance(o, QuantityArray):
        sh = o._v.shape
        idx = tuple(np.zeros_like(p) if s == 1 else p for s, p in zip(sh, pos[len(shape) - len(sh):]))
        S = np.broadcast_to(o._S[idx], (n, len(o._sup)))
        A = np.zeros(n) if o._A is None else np.broadcast_to(o._A[idx], (n,))
        return S, A, o._sup
    if isinstance(o, Quantity):
        sup = np.array(sorted(o._s), dtype=np.intp)
        S = np.broadcast_to(np.array([o._s[k] for k in sup.tolist()], dtype=float), (n, len(sup)))
        return S, np.full(n, o._a or 0.0), sup
    return np.zeros((n, 0)), np.zeros(n), _EMPTY_IDX              # numbers: exact


def warn_ties(a, b, av, bv) -> None:
    """TieWarning when an ordering comparison of arrays meets a tie (G55): an element pair of equal values whose errors
    differ (the rule of ==: the sharps or the biases differ). The errors are read only at the tied pairs, without any
    arithmetic: the comparison is never refused or changed by this check."""
    av, bv = _real_values(av), _real_values(bv)
    if av is None or bv is None:
        return                                       # not real numbers: the comparison itself decides (as in 0.3.0)
    with np.errstate(invalid="ignore"):
        tie = np.asarray(av == bv, dtype=bool)
    if not tie.any():
        return
    if tie.ndim == 0:                                # 0-d operands: one pair
        tie = tie.reshape(1)
    ours = (Quantity, QuantityArray)
    if isinstance(a, ours) and isinstance(b, ours) and a._m is not b._m:
        return                                       # two models: the comparison itself decides (as in 0.3.0)
    m = a._m if isinstance(a, ours) else b._m
    pos = np.nonzero(tie)
    Sa, Aa, sa = _tied_errors(a, pos, tie.shape)
    Sb, Ab, sb = _tied_errors(b, pos, tie.shape)
    union = np.union1d(sa, sb)
    Da, Db = np.zeros((len(Aa), len(union))), np.zeros((len(Ab), len(union)))
    Da[:, np.searchsorted(union, sa)] = Sa
    Db[:, np.searchsorted(union, sb)] = Sb
    differ = np.any(Da != Db, axis=1) | (Aa != Ab)
    if np.any(differ):
        v = np.broadcast_to(av if isinstance(a, ours) else bv, tie.shape)[pos][differ][0]   # a float of the engine
        _tie(m, float(v))


def _equal(ufunc, a, b):
    """== element by element with the exact-zero rule; False between two models."""
    ours = (Quantity, QuantityArray)
    ma = a._m if isinstance(a, ours) else None
    mb = b._m if isinstance(b, ours) else None
    m = ma or mb
    try:
        if ma is not None and mb is not None and ma is not mb:
            raise _Unequal
        qa_, qb_ = _as_qa(a, m, equality=True), _as_qa(b, m, equality=True)  # historical equality refusals
        # element by element, without arithmetic (R2: a difference that overflows elsewhere in the array no longer
        # makes every element unequal): equal values, equal sharps on the union of the supports, equal biases; the
        # same answer as "the difference is an exact zero" wherever that difference is finite (x − y = 0 ⇔ x = y)
        try:
            shape = np.broadcast_shapes(qa_._v.shape, qb_._v.shape)
        except ValueError:
            raise InputError(f"operands of shapes {qa_._v.shape} and {qb_._v.shape} cannot be broadcast together") from None
        sup = _union(qa_._sup, qb_._sup)
        eq = np.broadcast_to(qa_._v, shape) == np.broadcast_to(qb_._v, shape)
        Sa = np.broadcast_to(_expand(qa_._S, qa_._sup, sup), shape + (len(sup),))
        Sb = np.broadcast_to(_expand(qb_._S, qb_._sup, sup), shape + (len(sup),))
        eq = eq & np.all(Sa == Sb, axis=-1)
        if m._order == 2:
            eq = eq & (np.broadcast_to(qa_._A, shape) == np.broadcast_to(qb_._A, shape))
    except _Unequal:
        shape = _broadcast_shape(np.shape(_shape_probe(a)), np.shape(_shape_probe(b)))
        eq = np.zeros(shape, dtype=bool)
    except (InputError, NonFiniteError, ModelMismatchError, UnsupportedOperationError) as exc:
        # An object array without quantities is compared leaf by leaf with scalar equality, as a list of the same
        # leaves (lists keep their own path below). Certified conversion refusals, mixed models, and leaves whose
        # comparison raises or is not a single truth value (an array) keep the historical refusal.
        if not isinstance(exc, ModelMismatchError) and not (m._cert and isinstance(exc, NonFiniteError)):
            for o in (a, b):
                q = b if o is a else a
                if not (isinstance(o, np.ndarray) and o.dtype == object and isinstance(q, ours)
                        and not any(isinstance(e, ours) for e in o.flat)):
                    continue
                qobj = (np.asarray(q.tolist(), dtype=object).reshape(q.shape)
                        if isinstance(q, QuantityArray) else _obj0(q))
                shape = _broadcast_shape(np.shape(_shape_probe(a)), np.shape(_shape_probe(b)))
                left, right = (o, qobj) if o is a else (qobj, o)
                left, right = np.broadcast_to(left, shape), np.broadcast_to(right, shape)
                eq = np.empty(shape, dtype=bool)
                for ix in np.ndindex(shape):
                    try:
                        r = left[ix] == right[ix] if ufunc is np.equal else left[ix] != right[ix]
                    except Exception:
                        r = None
                    # a leaf of NumPy (a datetime64, say) answers == by a 0-d array of one boolean, and != by a scalar
                    if not (isinstance(r, (bool, np.bool_))
                            or (type(r) is np.ndarray and r.ndim == 0 and r.dtype == bool)):
                        raise exc from None
                    if eq.ndim == 0:
                        return r                 # 0-d: the scalar comparison itself
                    eq[ix] = r
                return eq
        # A mixed sequence may contain an unsupported or non-finite leaf. Compare each leaf by scalar equality,
        # without requiring the whole sequence to be a valid array of quantities. Shape failures remain InputError.
        # Numeric scalars keep their refusals; object scalars extend the fallback.
        # Mixed quantities retain the leaf comparison already present in 0.4.0.
        if not any((isinstance(o, numbers.Real) and np.asarray(o).dtype == object)
                   or (isinstance(exc, UnsupportedOperationError)
                       and (isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object)))
                   or (isinstance(o, (list, tuple)) and _contains_quantity(o))
                   or (isinstance(o, np.ndarray) and o.dtype == object
                       and any(isinstance(e, Quantity) for e in o.flat)) for o in (a, b)):
            if not isinstance(exc, UnsupportedOperationError):
                raise
            shape = _broadcast_shape(np.shape(_shape_probe(a)), np.shape(_shape_probe(b)))
            eq = np.zeros(shape, dtype=bool)
            return eq if ufunc is np.equal else ~eq
        from ._complex_array import _equal_array

        eq = _equal_array(a, b)
    except ValueError:
        # the conversion of a sequence by NumPy: a ragged one is refused by name; any other error is not ours
        if _is_ragged(a) or _is_ragged(b):
            raise InputError("an operand of == or != is a ragged sequence (its elements have different shapes)") from None
        raise
    return eq if ufunc is np.equal else ~eq


def _is_ragged(o) -> bool:
    """Whether a list or a tuple has no shape: at some level, two of its elements have different shapes. Called only
    after NumPy refused to convert it; an element whose shape cannot be read decides nothing (internal)."""
    def shape(e):
        if not isinstance(e, (list, tuple)):
            return np.shape(e)
        subs = {shape(x) for x in e}
        if len(subs) > 1:
            raise _Ragged
        return (len(e),) + (subs.pop() if subs else ())

    if not isinstance(o, (list, tuple)):
        return False
    try:
        shape(o)
    except _Ragged:
        return True
    except Exception:  # noqa: BLE001 — an element that fails to be read
        return False
    return False


class _Ragged(Exception):
    """Internal signal: a sequence without a shape."""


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
    raise _unsupported_ufunc(ufunc)


def _unsupported_ufunc(ufunc) -> UnsupportedOperationError:
    name = {np.maximum: "max", np.fmax: "max", np.minimum: "min", np.fmin: "min"}.get(ufunc)
    hint = (f"; use {name}(x, y) for two quantities, np.stack([a, b]).{name}(axis=0) for two arrays of the same shape, "
            f"np.stack([a, np.full(a.shape, c)]).{name}(axis=0) for an array and a number or a quantity c") if name else (
        _STEP if ufunc in _STEPS else _PAIRS.get(ufunc, _EACH))
    return UnsupportedOperationError(f"the NumPy function {ufunc.__name__} is not supported on quantities with "
                                     f"errors{hint}")


# ======================================================================================================================
# Matrix product, readings, NumPy functions
# ======================================================================================================================
def matmul(a, b):
    """a @ b for dimensions ≤ 2: (ab)♯_ij = Σ_k (a♯_ik b_kj + a_ik b♯_kj); A[(ab)_ij] = Σ_k (A[a_ik] b_kj +
    a_ik A[b_kj] + Γ[a_ik, b_kj])."""
    if _complex_route((a, b)):
        from ._complex_array import matmul as complex_matmul

        return complex_matmul(a, b)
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
    if m._cert:
        res = _cert_matmul(xa, yb, sup)
    else:
        res = _matmul_float(m, xa, yb, sup)
    if x.ndim == 1 and y.ndim == 1:
        return res[0, 0]
    if x.ndim == 1:
        return res[0]
    if y.ndim == 1:
        return res[:, 0]
    return res


def _cert_matmul(xa: QuantityArray, yb: QuantityArray, sup: np.ndarray) -> QuantityArray:
    """The certified matrix product (``_certified.matmul``): each output rounded once."""
    from . import _certified

    m = xa._m
    _cert_check(m)
    bg = _union(xa._bg, yb._bg)
    order2, bb = m._order == 2, m._bb
    v, S, A, B, K = _certified.matmul(_cert_parts(xa, xa._v.shape, sup, bg), _cert_parts(yb, yb._v.shape, sup, bg),
                                      order2, bb)
    if order2:
        zg = _union(xa._zg, yb._zg)
        za = _expand(xa._Z, xa._zg, zg, bool).any(axis=1)
        zb = _expand(yb._Z, yb._zg, zg, bool).any(axis=0)
        Z = za[:, None, :] | zb[None, :, :]
    else:
        zg, Z = _EMPTY_IDX, np.zeros(v.shape + (0,), dtype=bool)
    return QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg if bb else _EMPTY_IDX, K, exact=True,
                               D=_dep_matmul(xa, yb))


def _matmul_float(m: Model, xa: QuantityArray, yb: QuantityArray, sup: np.ndarray) -> QuantityArray:
    Sa = _expand(xa._S, xa._sup, sup)
    Sb = _expand(yb._S, yb._sup, sup)
    av, bv = xa._v, yb._v
    v = av @ bv
    S = np.einsum("imk,mp->ipk", Sa, bv) + np.einsum("im,mpk->ipk", av, Sb)
    A = B = K = None
    bg = _EMPTY_IDX
    if m._order == 1:
        zg = _EMPTY_IDX
        Z = np.zeros(v.shape + (0,), dtype=bool)
    else:
        A = xa._A @ bv + av @ yb._A + np.einsum("imk,mpk->ip", Sa, _partner(m, Sb, sup))
        zg = _union(xa._zg, yb._zg)
        za = _expand(xa._Z, xa._zg, zg, bool).any(axis=1)
        zb = _expand(yb._Z, yb._zg, zg, bool).any(axis=0)
        Z = za[:, None, :] | zb[None, :, :]
        if m._bb:
            bg = _union(xa._bg, yb._bg)
            Ba = _expand(xa._B, xa._bg, bg)
            Bb = _expand(yb._B, yb._bg, bg)
            B = np.einsum("img,mp->ipg", Ba, bv) + np.einsum("im,mpg->ipg", av, Bb)
            Ka = _expand(xa._K, xa._sup, sup)
            Kb = _expand(yb._K, yb._sup, sup)
            K = (np.einsum("imk,mp->ipk", Ka, bv) + np.einsum("im,mpk->ipk", av, Kb)
                 + np.einsum("imk,mpk->ipk", Sa, Sb))
    return QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg, K, D=_dep_matmul(xa, yb))


def _dep_matmul(xa: QuantityArray, yb: QuantityArray) -> np.ndarray:
    """(ab)_ij depends on a source when an element of the row i of a or of the column j of b does."""
    return _dep_mask(xa).any(axis=1)[:, None] | _dep_mask(yb).any(axis=0)[None, :]


def _dep_union(xs: list, shape: tuple) -> np.ndarray:
    D = np.zeros(shape, dtype=bool)
    for q in xs:
        D = D | np.broadcast_to(_dep_mask(q), shape)
    return D


def elementwise_gamma(f, g=None):
    m = _model_of((f, g))
    x = _as_qa(f, m)
    if g is None:
        return x.gamma
    y = _as_qa(g, m)
    _broadcast_shape(x._v.shape, y._v.shape)
    sup = _union(x._sup, y._sup)
    with np.errstate(all="ignore"):
        g = np.sum(_expand(x._S, x._sup, sup) * _expand(y._S, y._sup, sup), axis=-1)
    if not np.all(np.isfinite(g)):
        raise NonFiniteError("Γ is not finite (overflow)")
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
    _unmasked(seq)
    try:
        src = np.array(seq, dtype=object)
    except UnsupportedOperationError:                       # an array of quantities does not convert: .values is not the way
        shapes = {e.shape if isinstance(e, QuantityArray) else None for e in seq}
        use = "unpack a one-dimensional array, ec.array([x, *a])" if None in shapes else (
            "use np.concatenate" if len(shapes) > 1 else "use np.stack or np.concatenate")
        raise UnsupportedOperationError("errorcalculus.array expects quantities and numbers, not arrays of quantities "
                                        f"({use})") from None
    objs = np.empty(src.shape, dtype=object)
    for ix in np.ndindex(src.shape):
        e = src[ix]
        if isinstance(e, QuantityArray):
            raise InputError("errorcalculus.array expects quantities and numbers, not arrays of quantities "
                             "(use np.stack or np.concatenate)")
        objs[ix] = e
    return QuantityArray._from_quantities(objs)


def _np_sum(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if dtype is not None or out is not None or kwargs:
        raise UnsupportedOperationError("np.sum on quantities supports only the argument axis")
    return _as_qa(a, _model_of((a,))).sum(axis=axis, keepdims=keepdims)


def _np_mean(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if dtype is not None or out is not None or kwargs:
        raise UnsupportedOperationError("np.mean on quantities supports only the argument axis")
    return _as_qa(a, _model_of((a,))).mean(axis=axis, keepdims=keepdims)


def _np_cumsum(a, axis=None, dtype=None, out=None):
    if dtype is not None or out is not None:
        raise UnsupportedOperationError("np.cumsum on quantities supports only the argument axis")
    return _as_qa(a, _model_of((a,))).cumsum(axis=axis)


def _np_extremum(name):
    def impl(a, axis=None, out=None, keepdims=False, **kwargs):
        if out is not None or kwargs:
            raise UnsupportedOperationError(f"np.{name} on quantities supports only the argument axis")
        return getattr(_as_qa(a, _model_of((a,))), name)(axis=axis, keepdims=keepdims)
    return impl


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
    if how == "concatenate" and nd == 0:
        raise InputError("zero-dimensional arrays cannot be concatenated")
    # the axis is checked before it is reduced (an axis out of bounds was brought back into them by the modulo in
    # 0.3.3): an integer (a boolean only where NumPy takes one: np.stack), within the bounds of NumPy
    if isinstance(axis, (bool, np.bool_)) and how == "concatenate":
        raise InputError("np.concatenate: the axis must be an integer, not a boolean")
    try:
        axis = operator.index(axis)
    except TypeError:
        raise InputError(f"np.{how}: the axis must be an integer, got {type(axis).__name__}") from None
    if how == "stack":
        if not -(nd + 1) <= axis <= nd:
            raise InputError(f"np.stack: axis {axis} is out of bounds for arrays of dimension {nd} (the result has "
                             f"dimension {nd + 1})")
        ax = axis % (nd + 1)
        op = np.stack
    else:
        if not -nd <= axis <= nd - 1:
            raise InputError(f"np.concatenate: axis {axis} is out of bounds for arrays of dimension {nd}")
        ax = axis % nd
        op = np.concatenate
    sup = qs[0]._sup
    zg = qs[0]._zg
    bg = qs[0]._bg
    for q in qs[1:]:
        sup, zg, bg = _union(sup, q._sup), _union(zg, q._zg), _union(bg, q._bg)
    try:
        v = op([q._v for q in qs], axis=ax)
    except ValueError as exc:             # shapes that do not combine: refused by name, never a bare ValueError
        raise InputError(f"np.{how}: the arrays have shapes {', '.join(str(q._v.shape) for q in qs)}, which do not "
                         f"combine along axis {axis} ({exc})") from None
    S = op([_expand(q._S, q._sup, sup) for q in qs], axis=ax)
    A = None if m._order == 1 else op([q._A for q in qs], axis=ax)
    Z = op([_expand(q._Z, q._zg, zg, bool) for q in qs], axis=ax)
    B = K = None
    if m._bb:
        B = op([_expand(q._B, q._bg, bg) for q in qs], axis=ax)
        K = op([_expand(q._K, q._sup, sup) for q in qs], axis=ax)
    else:
        bg = _EMPTY_IDX
    D = op([_dep_mask(q) for q in qs], axis=ax)
    return QuantityArray._make(m, v, S, sup, A, Z, zg, B, bg, K, exact=True, D=D)  # a number given inf: refused (R3)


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


def _np_ndim(a):
    return a.ndim


def _np_shape(a):
    return a.shape


def _np_size(a, axis=None):
    """The number of elements, or the length along one axis (an integer); no value is read."""
    if axis is None:
        return a.size
    if isinstance(axis, (tuple, list)):
        raise UnsupportedOperationError("np.size on quantities supports only axis=None or an integer axis")
    axis = _axis_index(axis, "np.size")
    if not -a.ndim <= axis < a.ndim:
        raise InputError(f"np.size: axis {axis} is out of bounds for an array of dimension {a.ndim}")
    return a.shape[axis]


def _axis_index(axis, what):
    if isinstance(axis, (bool, np.bool_)):
        raise InputError(f"{what}: the axis must be an integer, not a boolean")
    try:
        return operator.index(axis)
    except TypeError:
        raise InputError(f"{what}: the axis must be an integer, got {type(axis).__name__}") from None


_HANDLED = {
    np.sum: _np_sum, np.mean: _np_mean, np.cumsum: _np_cumsum, np.max: _np_extremum("max"),
    np.amax: _np_extremum("max"), np.min: _np_extremum("min"), np.amin: _np_extremum("min"),
    np.dot: _np_dot, np.stack: _np_stack, np.concatenate: _np_concatenate,
    np.reshape: _np_reshape, np.transpose: _np_transpose, np.ndim: _np_ndim, np.shape: _np_shape, np.size: _np_size,
    np.linalg.solve: _linalg("solve"), np.linalg.inv: _linalg("inv"), np.linalg.det: _linalg("det"),
}
