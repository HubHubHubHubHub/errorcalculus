"""Models, scalar quantities and the sparse propagation engine (private; the public names live in ``calculus``).

A quantity carries its nominal value, its *sharp* (a sparse vector: source -> coefficient) and, in a second-order
model, its bias A. With Γ[x, y] = <x♯, y♯>, the rule for a C² function f of two arguments, at the nominal values, is

    (f(x, y))♯ = f_x x♯ + f_y y♯
    A[f(x, y)] = f_x A[x] + f_y A[y] + ½ (f_xx Γ[x] + 2 f_xy Γ[x, y] + f_yy Γ[y]),

and functions of one argument are the case f_y = 0 (Bouleau 2003, *Error Calculus for Finance and Physics*, chap. I
for the second-order rule; chap. V § 2, p. 78-80, for the gradient and the sharp). The recursion is the one of the
Forward Laplacian (Li et al. 2024).

The sharp of a quantity is the finite-dimensional realisation of Bouleau's sharp (2003, V.2.2, p. 80): each source s
is an element ĝ_s of L²(P̂) and these elements are orthonormal, so that q♯ = Σ_s q.sharp[s] ĝ_s and
Γ[q] = Σ_s q.sharp[s]². It is a gradient with values in H = R^k (V.2.1), isometrically embedded in L²(P̂).
"""

from __future__ import annotations

import array as _pyarray
import collections
import decimal
import functools
import inspect
import math
import numbers
import struct
from collections.abc import Iterator, ValuesView
from dataclasses import MISSING, dataclass, fields
from types import MappingProxyType
from typing import Callable, Literal, Mapping, TypeVar

import numpy as np

from . import _ext, _rules, _scope
from ._distributions import ONE_BY_ONE, Distribution
from ._format import format_quantity, read_quantity
from ._real import COMPLEX_INPUT_ADVICE, complex_message as _complex_message, refuse_complex as _no_complex
from ._real import unmasked as _unmasked
from .errors import (
    CovarianceError,
    DegenerateFirstOrderWarning,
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
    TieWarning,
    UncertifiedError,
    UnsupportedOperationError,
)

_EMPTY = frozenset()
_isfinite = math.isfinite
_SMALL, _DIV_BOUND, _ATAN2 = _rules.UNARY_BOUND, _rules.DIV_BOUND, _rules.ATAN2_BOUND
_HYPOT_CS, _HYPOT_XY = _rules.HYPOT_BOUNDS
_POW_F, _POW_LO, _POW_HI, _POW_Y = _rules.POW_BOUNDS
_NO_BIAS = "a first-order model does not propagate biases: leave out bias= if it is 0, or declare the model with order=2"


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
    try:
        r = math.fsum([v * db[k] for k, v in da.items() if k in db])
    except (OverflowError, ValueError) as exc:
        raise NonFiniteError("Γ is not finite (overflow)") from exc
    if not _isfinite(r):
        raise NonFiniteError("Γ is not finite (overflow)")
    return r


def _sq(d: dict) -> float:
    """<d, d>, exactly rounded: exactly non-negative."""
    try:
        r = math.fsum([v * v for v in d.values()])
    except (OverflowError, ValueError) as exc:
        raise NonFiniteError("Γ is not finite (overflow)") from exc
    if not _isfinite(r):
        raise NonFiniteError("Γ is not finite (overflow)")
    return r


def _sq_raw(d: dict) -> float:
    """<d, d> as _sq, but inf instead of an exception on overflow (``summary`` then forms s·Γ with extended exponents)."""
    try:
        return math.fsum([v * v for v in d.values()])
    except (OverflowError, ValueError):
        return math.inf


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


_MIN_NORMAL = 2.0 ** -1022  # the smallest positive normal float


def _add_curvature(kappa: dict, sx: dict, sy: dict | None, hxx: float, hxy: float, hyy: float,
                   *, derivatives=None, recover=False) -> dict:
    """κ + ½(f_xx (x♯_s)² + 2 f_xy x♯_s y♯_s + f_yy (y♯_s)²) source by source; hxx = ½ f_xx, ..."""
    out = dict(kappa)
    # A half-derivative that is inexact (an odd subnormal derivative) or subnormal (its products with the sharps
    # round among the subnormals before a sharp amplifies them) gives a contracted term to recompute exactly.
    lost_half = derivatives is not None and (hxx + hxx != derivatives[0]
                                             or hxy + hxy != derivatives[1]
                                             or hyy + hyy != derivatives[2]
                                             or 0.0 < abs(hxx) < _MIN_NORMAL
                                             or 0.0 < abs(hxy) < _MIN_NORMAL
                                             or 0.0 < abs(hyy) < _MIN_NORMAL)
    if sy is None:
        if hxx:
            for k, v in sx.items():
                out[k] = out.get(k, 0.0) + hxx * v * v
    else:
        for k in sx.keys() | sy.keys():
            u = sx.get(k, 0.0)
            w = sy.get(k, 0.0)
            curv = hxx * u * u + 2.0 * hxy * u * w + hyy * w * w
            recovered = recover or not _isfinite(curv)
            if recovered:
                if derivatives is None:
                    curv = _rescaled_curvature(2.0 * hxx, 2.0 * hxy, 2.0 * hyy, u * u, u * w, w * w)
                else:
                    curv = _rescaled_sharp_curvature(*derivatives, ((u, u),), ((u, w),), ((w, w),))
            elif lost_half:
                # Recompute the complete term: adding the lost half-bit to an
                # already rounded curvature can double-round or lose cancellation.
                # A term whose exact value rounds beyond the floats keeps its ordinary value.
                exact = _rescaled_sharp_curvature(*derivatives, ((u, u),), ((u, w),), ((w, w),))
                if _isfinite(exact):
                    curv = exact
            previous = out.get(k, 0.0)
            out[k] = curv if recovered and previous == 0.0 else previous + curv
    return {k: v for k, v in out.items() if v}


# ======================================================================================================================
# Validation helpers
# ======================================================================================================================
def _beyond_floats(e=None) -> str:
    """The message for a number of the user that lies beyond the range of the floats (``e`` None: an element of an
    array or of a sequence)."""
    if isinstance(e, np.ndarray) and e.ndim == 0:
        e = e[()]
    if isinstance(e, numbers.Integral) and not isinstance(e, bool):
        return (f"an integer of {int(e).bit_length()} bits lies beyond the range of the floats (about 1.8e308): it "
                "cannot be converted to a float")
    if e is None:
        return ("an element lies beyond the range of the floats (about 1.8e308): it cannot be converted to a float")
    return (f"a number of type {type(e).__name__} lies beyond the range of the floats (about 1.8e308): it cannot be "
            "converted to a float")


def _float_array(o, what: str, error: type = InputError) -> np.ndarray:
    """``np.asarray(o, dtype=float)``; an element beyond the range of the floats is refused by ``error`` (never a bare
    OverflowError)."""
    try:
        return np.asarray(o, dtype=float)
    except OverflowError:
        raise error(f"{what}: {_beyond_floats()}") from None
    except ValueError as exc:                               # a text, rows of different lengths
        raise error(f"{what.split(' must')[0]} must be an array of real numbers: {exc}") from None


def _finite_real(x, what: str, *, complex_input=False) -> float:
    _no_complex(x, what, advice=COMPLEX_INPUT_ADVICE if complex_input else "")
    if isinstance(x, (Quantity, bool)) or not (isinstance(x, numbers.Real) or (isinstance(x, np.ndarray)
                                                                               and x.ndim == 0)):
        raise InputError(f"{what} must be a real number, got {type(x).__name__}")
    try:
        v = float(x)
    except OverflowError:                 # an integer beyond the floats: refused as a non-finite number is
        raise InputError(f"{what} must be finite: {_beyond_floats(x)}") from None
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


def _not_ours(o):
    """``NotImplemented`` for an operand that the arithmetic of a quantity does not take; a complex number is
    refused by name first (Python would raise a bare TypeError after NotImplemented)."""
    if type(o) is decimal.Decimal and o.is_snan():
        raise DomainError("a signaling NaN operand is not finite")
    _no_complex(o, "an operand of a quantity", UnsupportedOperationError)
    return NotImplemented


def _is_complex_quantity(o) -> bool:
    return getattr(type(o), "_ec_complex", False) is True


def _complex_operand(o) -> bool:
    """A complex number (Python or NumPy scalar) or a complex quantity: the operand of a real quantity that the
    arithmetic of the complex quantities takes (tested only after the real operands, in the fallback branch); a list
    or a tuple that holds one goes to the arrays of complex quantities."""
    if issubclass(type(o), (list, tuple)):
        from ._real import _stored_complex

        return _stored_complex(o)
    return issubclass(type(o), (complex, np.complexfloating)) or _is_complex_quantity(o)


def _complex_op(op: str, a, b):
    from ._complex import arith

    return arith(op, a, b)


_COMPLEX_READING = ("{what} of a complex quantity is ambiguous: use hermitian_gamma (Γ(F, F̄)) or pseudo_gamma "
                    "(Γ(F, F)), hermitian_covariance or pseudo_covariance, or real_cov() (the covariance of the real and "
                    "imaginary parts)")


def _is_arraylike(o) -> bool:
    from ._array import QuantityArray

    return isinstance(o, (np.ndarray, QuantityArray))


# ======================================================================================================================
# Model
# ======================================================================================================================
_F = TypeVar("_F", bound=Callable)


_LARGE = 2**30                    # the bytes from which Model.input_array warns of the size of an array


def _by_name(advice, most: int = 1, needs: str | None = None) -> Callable[[_F], _F]:
    """Decorator of a method that takes ``most`` arguments by position: beyond, or without the argument ``needs``, the TypeError is the
    text ``advice(*args)``, which says what to write. ``help`` and ``inspect.signature`` show the method itself."""
    def decorate(method):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            if len(args) > most or needs and needs not in kwargs:
                raise TypeError(advice(*args))
            return method(self, *args, **kwargs)

        return call

    return decorate


def _shown(x, name: str) -> str:
    """An argument in a message: the number, or a name that stands for it."""
    return repr(x.item() if hasattr(x, "item") else x) if _is_number(x) else name


def _input_advice(method: str, first: str, value, std, *_) -> str:
    return (f"by position, give only the {first}: write m.{method}({_shown(value, first)}, std={_shown(std, 'std')}), one standard deviation "
            "(or variance=); df=, bias= and name= are given by name too")


def _readings_advice(*args) -> str:
    if _is_number(args[0]):
        given = ", ".join(_shown(x, "...") for x in args[:3]) + ", ..." * (len(args) > 3)
        return f"the readings are given in one list: write m.readings([{given}])"
    return (f"by position, give only the readings: write m.readings(values, resolution={_shown(args[1], 'resolution')}) if this is the step "
            "of the display; bias= and name= are given by name too")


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
    certified : bool
        Certified mode: every result of an operation (its value, each coefficient of its sharp, its bias and, with
        ``bias_breakdown``, each term of the breakdown) is the floating-point number nearest to the exact value of
        the rule of that operation, its operands taken as exact; otherwise :class:`UncertifiedError` is raised
        (never a result of unknown accuracy). Certified in this version: the independent inputs (``input``,
        ``input_array``; not ``correlated``); ``-x``, ``x + y``, ``x - y``, ``x * y``, ``x / y``, the same with a number
        or an array of numbers that are floats exactly; ``x ** p`` for any float ``p``, ``x ** y`` and ``c ** y`` with
        a quantity exponent; the functions of the package (``exp``, ``expm1``, ``log``, ``log1p``, ``log2``,
        ``log10``, ``sqrt``, ``sin``, ``cos``, ``tan``, ``asin``, ``acos``, ``atan``, ``sinh``, ``cosh``, ``tanh``,
        ``asinh``, ``acosh``, ``atanh``, ``erf``, ``erfc``, ``abs``, ``atan2``, ``hypot``) and their NumPy ufuncs;
        ``wrap`` given its gradient (and, at order 2, its Hessian), whose numbers are taken as exact; ``sum``,
        ``mean``, ``@`` (``np.matmul``, ``np.dot``), on quantities and on arrays; the structural operations on arrays
        (indexing, ``array``, ``reshape``, ``transpose``, ``stack``, ``concatenate``); :func:`linalg.solve`,
        :func:`linalg.inv`, :func:`linalg.det`. The rational rules are computed exactly on integers and rounded once;
        the transcendental ones from integer bounds of e^x, ln x, π, atan, sin and cos, erf..., tightened until both
        bounds of each output round to the same float. ``wrap`` without its derivatives (numerical derivatives),
        correlated inputs, and a number that is not exactly a float raise :class:`UncertifiedError` in this mode, as
        does an output of ``erf`` or ``erfc`` whose bounds would not separate at 2^16 bits (none is known). The
        readings (Γ, ``std``, the covariance matrix, ``contributions``) are computed from the certified quantities as
        in the default mode.
    """

    # Private paired mode: None, or the two source ids (u, v) whose indefinite form replaces Γ in the
    # contractions that feed A. Only internal models of sensitivities and compare set it (never with bias_breakdown).
    _pair = None
    # Internal models of sensitivities and of the paired mode: the standard deviations are not those of the user (1 by
    # convention), and wrap does not call the function at one standard deviation.
    _conventional = False
    _cert = False
    # Internal models of layer 3 set it: their user functions are run on jets at the point, and layer 3 checks the
    # ties itself (the two sides of an interface, structures._no_tie), so the TieWarning of G55 is not given there;
    # such a model only records that a tie was met (_tie_met), and layer 3 compares the two sides where it has not.
    _quiet_ties = False
    _tie_met = False
    # False in the internal models, whose errors are not those that the user declared (see QuantityArray._near_tie)
    _declared_errors = True
    # group -> (first group of the estimate, degrees of freedom), for the groups declared with df (see _intervals)
    _df: Mapping = MappingProxyType({})
    # source -> the distribution declared with it, if any, for the simulations of compare
    _distributions: Mapping = MappingProxyType({})

    @_by_name(lambda *_: "the order of the calculus is given by name: write ec.Model(order=1) for the standard deviations alone, or "
              "ec.Model(order=2) for the biases too, that is the mean error that a curved function adds", most=0, needs="order")
    def __init__(self, *, order: Literal[1, 2], require_bias: bool = False, bias_breakdown: bool = False,
                 name: str | None = None, certified: bool = False) -> None:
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
        self._cert = bool(certified)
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
    def certified(self) -> bool:
        return self._cert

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

    @property
    def members(self) -> Mapping[str, tuple]:
        """Group -> names of its inputs, in the order of their declaration, as ``{'c0': ('a', 'b')}``. The keys are those of
        :attr:`groups` and of :func:`contributions`. ``()`` stands for the names that are not known: a model saved by a version
        without this attribute."""
        names = vars(self).get("_members", {})
        return MappingProxyType({g: names.get(g, ()) for g in self._grp_names})

    def factor(self, group: str) -> np.ndarray:
        """The factor L (n × r) of a group: the covariance of its inputs is L Lᵀ."""
        try:
            gid = self._grp_names.index(group)
        except ValueError:
            raise InputError(f"unknown group {group!r}") from None
        return self._grp_factor[gid].copy()

    def __repr__(self) -> str:
        label = f", name={self._name!r}" if self._name is not None else ""
        if self._cert:
            label += ", certified=True"
        return (f"Model(order={self._order}{label}, inputs={len(self._inputs)}, sources={len(self._src_names)}, "
                f"groups={len(self._grp_names)})")

    # --- registry -----------------------------------------------------------------------------------------------
    def _new_name(self, prefix: str, suffixes=("",), key=None) -> str:
        """The first of prefix0, prefix1, ... that is free with each suffix. No name is ever freed: the search starts from
        the last one found with the same suffixes (``key`` tells them apart, for one prefix)."""
        last = vars(self).setdefault("_last_names", {})     # absent from the models pickled before 0.7
        i = last.get((prefix, key), 0)
        while any(f"{prefix}{i}{s}" in self._names for s in suffixes):
            i += 1
        last[prefix, key] = i
        return f"{prefix}{i}"

    def _reserve(self, names: list[str]) -> None:
        seen = set()
        for n in names:
            if n in self._names or n in seen:
                raise DuplicateNameError(self._taken(n))
            seen.add(n)

    def _taken(self, name: str) -> str:
        text, of = f"the name {name!r} is already used in this model", Model.members.fget(self).get(name, ())
        if of and of[0] not in (name, f"{name}.re"):        # c0, a default name that the user did not write
            text += (f": it names the group of the inputs {', '.join(of[:3])}{', ...' * (len(of) > 3)}; group=..., where they "
                     "are declared, gives this group another name")
        return text

    def _add_group(self, gname: str, factor: np.ndarray, src_names: list[str], assumed: bool,
                   members=None) -> tuple[int, list[int]]:
        gid = len(self._grp_names)
        vars(self).setdefault("_members", {})[gname] = (gname,) if members is None else tuple(members)   # absent from an older pickle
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
                raise FirstOrderError(_NO_BIAS)
            return (None if n is None else [None] * n), False
        if bias is None:
            if self._require_bias:
                raise MissingBiasError("this model was built with require_bias=True: declare bias= for every input")
            return (0.0 if n is None else [0.0] * n), False
        if n is None:
            return _finite_real(bias, "bias"), True
        b = _float_array(_no_complex(bias, "bias"), "bias must be finite")
        if b.ndim == 0:
            b = np.full(n, float(b))
        if b.shape != (n,):
            raise InputError(f"bias must be a number or have {n} elements")
        if not np.all(np.isfinite(b)):
            raise InputError("bias must be finite")
        return [float(v) for v in b], True

    # --- inputs -------------------------------------------------------------------------------------------------
    @_by_name(functools.partial(_input_advice, "input", "value"))
    def input(self, value, *, std=None, variance=None, df=math.inf, bias=None, name=None) -> Quantity:
        """Declare an independent input: its own group, with one source of coefficient ``std``.

        Exactly one of ``std`` (≥ 0) and ``variance`` (≥ 0) is given; quantities are declared in physical units,
        at gauge 1 (Γ[X] = std², A[X] = bias; see :meth:`Quantity.summary` for the scale). ``bias`` is the mean of the
        error, measured value minus true value. With ``std == 0`` and no
        (or a zero) bias, the input is an exact constant; with ``std == 0`` and a non-zero bias, a group without
        source (a purely systematic error), which is not a constant at a singular point (G17).

        ``value`` may also be a text that gives the standard deviation, which is then not given again: ``"1.23(4)"``,
        ``"1.23 ± 0.04"``, ``"1.23+/-0.04"``, ``"1.23(4)e-5"``, ``"(1.23 ± 0.04)e-5"``, ``"6.674 30(15)e-11"``. It is read as **one**
        standard deviation. A bias in brackets, ``"1.23(4) [bias 0.01]"``, as ``format(q, "S")`` writes it, declares ``bias``;
        without it, the bias is not declared. A text with two possible readings, such as ``"1.23 ± 0.04e-5"``, or with a
        standard deviation of zero, is refused, and the message says what to write. ``format(q, "S")`` writes a text that is
        read again, unless the standard deviation of ``q`` is zero.

        ``df``: the degrees of freedom of ``std``, a number ≥ 1, when it is itself an estimate: n − 1 for the mean of n
        readings and ``std`` = s/√n (:meth:`readings` computes the three). By default ``std`` is known. Only :attr:`Quantity.df` and
        :meth:`Quantity.interval` read it: a simulation takes ``std`` as known, and its interval warns. One call is one
        estimate: if the same s is given to several calls, nothing shows it and the result has too many degrees of freedom. Use :meth:`input_array` with one number ``std``, or :meth:`correlated`.

        ``std`` may be a distribution, :func:`rectangular`, :func:`triangular`, :func:`u_shaped` or :func:`student`: its
        standard deviation is taken, and :func:`compare_methods` simulates the input with it, instead of a normal one. For readings,
        ``std=student(s/√n, n − 1)`` serves the interval of a simulation, ``std=s/√n, df=n − 1`` that of :meth:`Quantity.interval`.
        """
        if isinstance(value, str):
            if std is not None or variance is not None:
                raise InputError(_text_and_spread(str(value), std, variance))
            value, std, read = read_quantity(value)
            if read is not None and bias is not None:
                raise InputError("the bias is given twice, in the text and by bias=")
            if read and self._order == 1:
                raise FirstOrderError("a first-order model does not propagate biases: write the text without its [bias …], or declare the "
                                      "model with order=2")
            bias = read if read or self._order == 2 and read is not None else bias      # [bias 0] at order 1: nothing is lost
        v = _finite_real(value, "value", complex_input=True)
        std, shape = _split(std, variance)
        sigma = _std_arg(std, variance)
        nu = _df_arg(df)
        _once(shape, nu)
        b, declared = self._bias_arg(bias, None)
        name = self._new_name("x") if name is None else _check_name(name)
        self._reserve([name])
        q = self._make_input(v, sigma, b, declared, name, shape)
        self._estimated([q], nu)
        return q

    @_by_name(_readings_advice)
    def readings(self, values, *, resolution=None, bias=None, name=None) -> Quantity:
        """Declare the mean of n ≥ 2 repeated readings of one quantity: :meth:`input` with the mean, its standard deviation s/√n and
        ``df`` = n − 1, s² = Σ (vᵢ − v̄)²/(n − 1).

        The errors of the readings are supposed independent: a drift, or readings too close in time, make s/√n too small, and
        nothing detects it. An error common to all the readings (calibration) is not in s: add it as another input.

        ``resolution``: the step d of the display. Give it when the readings take only a few different values; equal
        readings are refused without it. The known variance d²/12 of a rounding is added to s²/n, and
        ``df`` is then larger than n − 1 (Welch–Satterthwaite). For normal readings, the
        interval at 95 % then holds the true value in at least 91 % of cases for 3 to 100 readings (81 % for two), on the steps
        tried, of 0.1 to 8 times their scatter. It is too wide for many readings: 98 % for 20 readings on a step of half their
        scatter. Without it, 20 readings on a step of 5 times their scatter, when they are not all equal, give an interval that
        holds the true value in as few as 35 % of cases, according to its place in the step.

        ``bias`` and ``name`` are those of :meth:`input`.
        """
        if isinstance(values, (Iterator, ValuesView)):
            raise InputError(f"the readings are not in an array nor in a list, but in an object of type {type(values).__name__}, which is read "
                             "one value at a time: write m.readings(list(values))")
        if np.ma.is_masked(values):
            raise InputError("some readings are masked, and a model does not read masks: give values.compressed()")
        v = _real_array(_no_complex(values, "values"), "the readings")
        n = v.size
        if v.ndim > 1 and n == max(v.shape):
            raise InputError(f"the readings are in an array of shape {v.shape}: give values.ravel()")
        if v.ndim > 1:
            raise InputError("readings takes the readings of one quantity. For quantities read together, one row each, write "
                             "`m.correlated(data.mean(axis=1), cov=np.cov(data) / data.shape[1], df=data.shape[1] - 1)`; for "
                             "quantities read separately, `[m.readings(row) for row in data]`. Here data is values; if each row "
                             "is instead one measurement of all the quantities, as in Calibration, data is values.T")
        if n < 2:
            raise InputError(f"at least two readings are needed to estimate a standard deviation, got {n}: for one reading, write "
                             "input(value, std=...), with the standard deviation of a certificate or of earlier readings")
        if not np.all(np.isfinite(v)):
            raise InputError("the readings must be finite: remove the missing ones")
        d = 0.0 if resolution is None else _finite_real(resolution, "resolution")
        if resolution is not None and d <= 0:
            raise InputError(f"resolution must be positive, got {d!r}: the step of the display")
        equal = np.all(v == v[0])
        if equal and not d:
            raise InputError(f"the {n} readings are all equal to {float(v[0])!r}, but their scatter is not zero. Take more readings: a few "
                             "can be equal by chance. If the scatter is surely below the step d of the display, give resolution=d. If "
                             "the standard deviation s of one reading is known, write "
                             f"`m.input({float(v[0])!r}, std=math.hypot(s / {n} ** 0.5, d / 12 ** 0.5))`")
        a = 0.0 if equal else v.std(ddof=1) / math.sqrt(n)
        u = math.hypot(a, d / math.sqrt(12))
        share = (a / u) ** 4 if a else 0.0                  # Welch–Satterthwaite, d²/12 being known
        return self.input(v[0] if equal else v.mean(), std=u, df=(n - 1) / share if share else math.inf, bias=bias, name=name)

    def _make_input(self, v: float, sigma: float, b, declared: bool, name: str, shape: Distribution | None = None) -> Quantity:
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
            if shape is not None:
                self.__dict__.setdefault("_distributions", {})[ids[0]] = shape
            beta = ({gid: b} if b else {}) if self._bb else None
            q = _new_input(self, v, {ids[0]: sigma}, b, frozenset((gid,)) if assumed else _EMPTY, beta,
                           {} if self._bb else None)
        self._inputs.append(q)
        return q

    def _estimated(self, inputs, df) -> None:
        """Record that the variances of these inputs come from one estimate, with ``df`` degrees of freedom."""
        if df == math.inf:
            return
        groups = {self._src_group[k] for q in inputs for k in q._s}
        if groups:
            self.__dict__.setdefault("_df", {}).update(dict.fromkeys(groups, (min(groups), float(df))))

    @_by_name(functools.partial(_input_advice, "input_array", "values"))
    def input_array(self, values, *, std=None, variance=None, df=math.inf, bias=None, name=None):
        """Declare an array of independent inputs (n groups of one source each, named ``name[i]``).

        ``std`` / ``variance`` / ``bias`` are numbers or arrays of the shape of ``values``. The elements of the
        returned :class:`QuantityArray` are the registered inputs themselves. ``std`` may be one distribution (see :meth:`input`),
        that of each element.

        ``df``: the degrees of freedom of ``std`` (see :meth:`input`). One number ``std`` is one estimate, shared by the
        elements: the mean of n readings of the same estimated ``std`` has the same ``df``. An array ``std`` holds one estimate
        per element, independent of the others, and ``df`` is then a number or an array: the same s repeated in an array would
        give too many degrees of freedom to the results.

        An array of n values, and each array computed from it, takes 8 n² bytes, 800 MB for n = 10 000;
        twice as much with ``bias_breakdown=True``, three times if a bias is not 0. A ``UserWarning`` says so above 1 GiB, that is
        from 11 586 values on (8 193 with
        ``bias_breakdown=True``, 6 690 if a bias is not 0 too). For a large image, declare
        one model for each block of pixels, or one error that serves for all the pixels: see *Arrays and linear algebra* in the page
        *Getting started*.
        """
        from ._array import QuantityArray

        from ._real import _stored_complex

        if _stored_complex(values):
            _no_complex(values, "values", advice=COMPLEX_INPUT_ADVICE)
        vals = _real_array(values, "values")
        if not np.all(np.isfinite(vals)):
            raise InputError("values must be finite")
        std, shape = _split(std, variance)
        if (std is None) == (variance is None):
            raise InputError("give exactly one of std= and variance=")
        if _holds_distribution(std):
            raise InputError(f"std is a list: {ONE_BY_ONE}")
        spread = _real_array(std if std is not None else variance, "std / variance", vals.shape)
        if not np.all(np.isfinite(spread)) or np.any(spread < 0):
            raise InputError("std / variance must be finite and non-negative")
        sig = spread if std is not None else np.sqrt(spread)
        shared = np.ndim(std if std is not None else variance) == 0
        if shared and np.ndim(df):
            raise InputError("one std has one df: give an array of standard deviations if each element has its own "
                             "estimate")
        nu = _df_arg(df, None if shared else vals.shape)
        _once(shape, nu)
        if self._order == 1:
            if bias is not None:
                raise FirstOrderError(_NO_BIAS)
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
        size = 8 * vals.size**2 * (1 if not self._bb else 3 if np.any(bs) else 2)
        if size > _LARGE:
            _scope.warn(f"an array of {vals.size} independent errors takes {size / 2**30:.3g} GiB, and so does each array computed from it. For a large "
                        "image, declare one model for each block of pixels, or one error that serves for all the pixels: see 'Arrays and linear "
                        "algebra' in the page Getting started", UserWarning)
        base = self._new_name("x") if name is None else _check_name(name)
        idxs = list(np.ndindex(vals.shape))
        names = [f"{base}[{','.join(str(i) for i in ix)}]" if ix else f"{base}[()]" for ix in idxs]
        self._reserve([base, *names])
        self._names.add(base)  # the base name of the array is reserved too
        objs = np.empty(vals.shape, dtype=object)
        for ix, nm in zip(idxs, names):
            b = None if self._order == 1 else float(bs[ix])
            objs[ix] = self._make_input(float(vals[ix]), float(sig[ix]), b, declared, nm, shape)
            if not shared:
                self._estimated([objs[ix]], nu[ix])
        if shared:
            self._estimated(objs.ravel(), nu)
        return QuantityArray._from_quantities(objs, self)

    def complex_input(self, value, *, std=None, variance=None, pseudo_variance, bias=None, name=None):
        """Declare a complex input F = U + iV: a group of two real components (named ``name.re`` and ``name.im``),
        of rank r ≤ 2, whose sources are the columns of a real factor 2 × r, named ``name[0]``, ``name[1]``.

        ``variance`` (or ``std`` = √G) is the hermitian variance G = Γ(F, F̄) and ``pseudo_variance`` the
        pseudo-variance p = Γ(F, F), mandatory (0 means isotropy at second order, not a circular law): the
        covariance of the errors of (U, V) is ½ [[G + Re p, Im p], [Im p, G − Re p]], positive semidefinite exactly
        when abs(p) ≤ G. The factor is built directly, at a power-of-two scale, and checked by rebuilding G and p; r = 0
        for G = 0; r = 1 when abs(p), rounded, reaches G (a direction of variance (G − abs(p))/2 below that rounding,
        about ε·G, is not kept); r = 2 otherwise; no other direction is removed. abs(p) ≤ G is tested without
        squares, within 4ε relative to G (abs(p) is then brought back to G). ``bias`` (order 2) is a real or complex
        number, A[F]; ``bias=None`` follows the model (assumed zero, or :class:`MissingBiasError` under
        ``require_bias``). Refused, with nothing registered: abs(p) > G (:class:`CovarianceError`), a number that is not
        finite (:class:`InputError`), a bias at order 1 (:class:`FirstOrderError`), a certified model
        (:class:`UncertifiedError`). Returns a :class:`ComplexQuantity`.
        """
        from ._complex import complex_input

        return complex_input(self, value, std=std, variance=variance, pseudo_variance=pseudo_variance, bias=bias,
                             name=name)

    def complex_input_array(self, values, *, std=None, variance=None, pseudo_variance, bias=None, name=None):
        """Declare an array of independent complex inputs: one group of rank r ≤ 2 per element (named
        ``name[i,j]``, with the components ``name[i,j].re``, ``name[i,j].im`` and the sources ``name[i,j][0]``,
        ``name[i,j][1]``), each as :meth:`complex_input`. ``std`` or ``variance``, ``pseudo_variance`` (mandatory) and
        ``bias`` are numbers or arrays broadcast to the shape of ``values``. Every element is checked first: nothing
        is registered when one of them is refused. Inputs correlated with each other go through :meth:`correlated`
        (dimension 2n) and :func:`complex_quantity`. Returns a :class:`ComplexQuantityArray`.
        """
        from ._complex_array import complex_input_array

        return complex_input_array(self, values, std=std, variance=variance, pseudo_variance=pseudo_variance,
                                   bias=bias, name=name)

    @_by_name(lambda *_: "by position, give only the values: write m.correlated(values, cov=cov), cov being their covariance matrix, or "
              "m.correlated(values, std=std, corr=corr); the other arguments are given by name too")
    def correlated(self, values, *, cov=None, std=None, corr=None, df=math.inf, bias=None, names=None, group=None,
                   as_array=False):
        """Declare correlated inputs: one group, whose sources are the columns of a factor L, cov = L Lᵀ.

        Give either ``cov`` (n × n), or ``std`` (n) and ``corr`` (n × n). The matrix must be symmetric (up to 1e-9 on the correlations,
        which leaves room for the rounding errors of most computations; for a matrix C rounded as in a table, give (C + C.T) / 2) and positive semidefinite; it is symmetrised, then factorised on its correlation matrix: by Cholesky
        (the sparsest sharps) when every pivot² exceeds 1e-8, otherwise by the spectral decomposition, which
        decides the rank r ≤ n (the eigenvalues greater than m·1e-15 are kept, m inputs of non-zero variance; one below
        -m·1e-15 is refused with :class:`CovarianceError`). An eigenvalue between the two is taken as 0: a combination of the
        inputs has no error. This is right for inputs linked by an equation (fractions of sum 1, ``np.cov`` of n readings
        or fewer), and wrong when the variance of that combination was lost in the rounding of the floats; the matrix does
        not tell which. If the inputs are not linked, ``len(m.groups[group])``, which is r, must be n; for the parameters
        of a fit, :meth:`fitted` refuses such a matrix. The
        sources are named ``group[0]``, ..., ``group[r-1]``. ``names`` are labels, in the order of ``values``; the
        contributions and the summaries name the group (by default ``c0``, or ``c1``, ... if this name is taken), whose inputs
        :attr:`members` gives; or give ``group`` a name that recalls them.
        A simulation draws them jointly normal: a distribution (see :meth:`input`) is refused in ``std``.

        ``df``: the degrees of freedom of the matrix, one number, when it is estimated as a whole (see :meth:`input`): n − 1
        for the means of n simultaneous readings of all the inputs.
        """
        from ._array import QuantityArray

        if self._cert:
            raise UncertifiedError("certified mode: the sharps of correlated inputs come from a floating-point "
                                   "factorisation of the covariance and are not certified; declare independent inputs "
                                   "(input, input_array), or the model without certified=True")
        vals = _float_array(_no_complex(values, "values", advice=COMPLEX_INPUT_ADVICE), "values must be finite")
        if vals.ndim != 1:
            raise InputError("values must be one-dimensional")
        n, nu = vals.shape[0], _df_arg(df)
        if not np.all(np.isfinite(vals)):
            raise InputError("values must be finite")
        if isinstance(cov, Distribution) or _holds_distribution(std):
            raise InputError("correlated inputs are taken as jointly normal: a standard deviation and a correlation do not define "
                             "another joint distribution. Give numbers in std= (the attribute std of a distribution), or "
                             "write the common effect as an independent input of its own")
        if cov is not None:
            if std is not None or corr is not None:
                raise InputError("give either cov=, or std= and corr=, not both")
            C = np.array(_float_array(_no_complex(cov, "cov"), "the covariance matrix must be finite",
                                      CovarianceError))
            if C.shape != (n, n):
                raise CovarianceError(f"cov must have shape ({n}, {n}), got {C.shape}")
        else:
            if std is None or corr is None:
                raise InputError("give either cov=, or std= and corr=")
            sd = _float_array(_no_complex(std, "std"), "std must be finite and non-negative")
            R = _float_array(_no_complex(corr, "corr"), "corr must be finite", CovarianceError)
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
        if _asymmetric(C):
            raise _not_symmetric(C, "corr" if cov is None else "cov")
        C = _symmetrise(C)
        L = _factorize(C)
        bs, declared = self._bias_arg(bias, n)
        if names is None:
            inames, i = [], int(self._new_name("x")[1:])
            while len(inames) < n:
                if f"x{i}" not in self._names:
                    inames.append(f"x{i}")
                i += 1
        else:
            inames = [_check_name(nm) for nm in names]
            if len(inames) != n:
                raise InputError(f"names must have {n} elements")
        r = L.shape[1]
        if group is None:                                   # c0, or the first that is free, of the names given here too
            given, i = set(inames), vars(self).get("_next_c", 0)
            while f"c{i}" in self._names:                   # a name is never freed: the search starts from the last one
                i += 1
            self._next_c = i
            while any(nm in self._names or nm in given for nm in (f"c{i}", *(f"c{i}[{j}]" for j in range(r)))):
                i += 1
        gname = f"c{i}" if group is None else _check_name(group)
        snames = [f"{gname}[{j}]" for j in range(r)]
        self._reserve([gname, *snames, *inames])
        assumed = self._order == 2 and not declared and r > 0
        gid, ids = self._add_group(gname, L, snames, assumed=assumed, members=inames)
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
        self._estimated(out, nu)
        if as_array:
            objs = np.empty(n, dtype=object)
            for i, q in enumerate(out):
                objs[i] = q
            return QuantityArray._from_quantities(objs, self)
        return out

    def fitted(self, popt, pcov=None, *, df=math.inf, names=None, bias=None, group=None, as_array=False):
        """Declare the parameters given by a least-squares fit: :meth:`correlated` on ``popt`` and ``pcov``, the
        estimates and their covariance matrix (``scipy.optimize.curve_fit``, ``np.polyfit(..., cov=True)``).

        ``popt`` may also be the result of a fit by lmfit, or any object with its attributes ``params``,
        ``var_names`` and ``covar``: the inputs are then the parameters that were varied, in the order of ``var_names``,
        with their names. A fixed parameter is a number (``result.params["b"].value``), and a parameter tied by an
        expression is to be computed from the others.

        ``names`` are labels, in the order of ``popt``: nothing can tell that they are in another order. They are read again
        in the name of the group, by default ``fit(a, k)`` for the names a and k (``fit0`` without names), which
        :func:`contributions`, ``summary().assumed_zero_bias`` and :attr:`groups` give; ``group`` replaces it. Two fits in
        one model need different names. ``bias`` is the mean of the errors of the estimates (estimate minus true value).
        ``as_array=True`` returns a :class:`QuantityArray` instead of a list; ``np.cumsum`` needs it, or
        ``np.cumsum(ec.array(p))`` for a list p (NumPy makes of the list itself a plain array of objects).
        ``df`` (see :meth:`input`) is ν, the number of points minus the number of parameters, when the matrix was
        multiplied by χ²/ν, as ``np.polyfit(..., cov=True)`` and ``curve_fit`` without ``absolute_sigma=True`` do, or
        n(r − 1) when the σᵢ come from the scatter of r readings at each of the n points, in one estimate common to them.
        Leave it out when the σᵢ are known. Forgotten, it makes :meth:`Quantity.interval` too narrow, and nothing tells it:
        k = 1.96 instead of 3.18 for a line through 5 points.

        The matrix is taken as it is, never rescaled: whether it was multiplied by χ²/ν depends on the tool and on its
        options (see the page *From a fit to a result*, which also lists the wrong matrices that pass unseen). A variance of
        0 is accepted: a parameter without error. An asymmetry left by the rounding errors of an inversion is averaged out,
        up to 1e-4 on the correlation matrix. In a matrix copied by hand, a wrong digit below this limit is not seen, and
        it can change by a factor the variance of a combination whose errors nearly cancel: copy all the digits. Refused with :class:`CovarianceError`: a matrix that is not finite, not
        symmetric, has a negative variance, or is so close to a singular one that the precision of the floats could spoil
        the variance of a combination of the parameters (the limit is approximate). Refused with :class:`InputError`: a
        missing matrix, and a parameter of a result that ended at its bound, that is, within 1e-4 of its standard deviation
        (in two arrays, the bounds are not known, and nothing is checked).
        """
        bounds = []
        if hasattr(popt, "params") and hasattr(popt, "var_names"):
            result, names = popt, popt.var_names if names is None else names
            try:
                params = [result.params[name] for name in result.var_names]
                popt = [p.value for p in params]
            except (AttributeError, KeyError, TypeError) as exc:
                raise InputError("the object given to fitted has attributes params and var_names, but is not one of lmfit: "
                                 "params must give, for each name of var_names, an object with the attribute value; give "
                                 "two arrays, fitted(popt, pcov)") from exc
            bounds = [(name, getattr(p, "min", None), getattr(p, "max", None)) for name, p in zip(result.var_names, params)]
            pcov = getattr(result, "covar", None) if pcov is None else pcov
            if pcov is None:
                raise InputError("the fit gave no covariance matrix (covar is None): a parameter ended at its bound or has "
                                 "no effect on the model (fix it, vary=False), the fit was stopped before its end, or the "
                                 "method does not estimate the matrix (fit again from this result, method='leastsq')")
        elif pcov is None:
            raise InputError("the covariance matrix of the parameters is missing: give two arrays, fitted(popt, pcov), "
                             "as curve_fit(...) or np.polyfit(..., cov=True) return them, or the result of a fit by lmfit "
                             f"(params, var_names, covar); got one argument of type {type(popt).__name__}")
        popt = _real_array(popt, "popt")
        if popt.ndim != 1:
            raise InputError(f"popt must be the one-dimensional array of the estimates, got shape {popt.shape} "
                             "(np.polyfit returns the matrix as a second array only with cov=True)")
        if not np.all(np.isfinite(popt)):
            raise InputError(f"popt is not finite, {popt.tolist()}: the fit failed; look for a reading that is not finite, "
                             "or fit again from other initial values")
        C, n = _real_array(pcov, "pcov"), len(popt)
        if C.shape != (n, n):
            raise CovarianceError(f"pcov must have shape ({n}, {n}) for {n} parameter{'s' * (n != 1)}, got {C.shape}: give the "
                                  "covariance matrix" + (", not the standard deviations" if C.shape == (n,) else
                                                         " of the parameters"))
        var = np.diag(C)
        if np.any(var < 0):
            raise CovarianceError("pcov has a negative variance: the fit did not stop at a minimum, or the rounding "
                                  "errors have spoilt the matrix; fit again from other initial values, or centre and "
                                  "scale the variable of the fit, (x - mean) / range")
        for (name, *ends), value, std in zip(bounds, popt, np.sqrt(var)):
            for bound in ends:
                if bound is not None and abs(value - bound) <= 1e-4 * std < math.inf:
                    raise InputError(f"the parameter {name!r} ended at its bound {bound:g}, or the points do not determine it "
                                     f"({value:g} ± {std:.2g}): the covariance matrix does not describe its errors; widen "
                                     "the bound, or fix the parameter (vary=False) and fit the others again")
        if not np.all(np.isfinite(C)):
            raise CovarianceError("pcov is not finite: the fit could not estimate it, with as many parameters as "
                                  "points, or a parameter that has no effect on the model; add points, or remove that "
                                  "parameter")
        d = np.sqrt(np.where(var == 0, 1.0, var))
        R = C / np.outer(d, d) + np.diag(1.0 * (var == 0))      # correlations; 1 for a parameter without error
        if _asymmetric(C, _SYMMETRY_FIT):
            raise _not_symmetric(C, "pcov", _SYMMETRY_FIT, "; if a fit gave it, the rounding errors have spoilt it: centre and scale "
                                 "the variable of the fit, (x - mean) / range")
        # Rounding each entry of R changes the variance of a combination by nε/λ at most, relative to it (λ the smallest
        # eigenvalue of R): beyond 10 %, the covariances that should cancel in that combination are lost.
        least = np.min(np.linalg.eigvalsh(_symmetrise(R)), initial=1.0)
        if least < 10 * n * np.finfo(float).eps:
            raise CovarianceError("pcov is singular, or not positive, within the precision of the floats (smallest "
                                  f"eigenvalue of the correlation matrix: {least:.1e}): the points do not determine "
                                  "every parameter separately, or the rounding errors have spoilt the matrix; centre "
                                  "and scale the variable of the fit, (x - mean) / range, choose units where the "
                                  "parameters are of order 1, or fit fewer parameters; if it was copied from a "
                                  "table, take more digits")
        if names is not None:
            names = [_check_name(name) for name in names]
            for name in names:
                if name in self._names:
                    raise DuplicateNameError(f"{self._taken(name)}; give other names to the parameters of this fit, "
                                             "names=[...]")
        if group is None:
            group = self._new_name("fit") if names is None else f"fit({', '.join(names)})"
        return self.correlated(popt, cov=_symmetrise(C), df=df, names=names, bias=bias, group=group, as_array=as_array)

    def _from_factor(self, values, L, bias) -> list:
        """Private: inputs with prescribed sharps (rows of L) and declared biases, in a fresh group.

        Used by :func:`sensitivities`, :class:`BiasOperator` and ``compare``.
        """
        self._declared_errors = False
        L = np.asarray(L, dtype=float)
        n, r = L.shape
        gname = self._new_name("_g")
        snames = [f"{gname}[{j}]" for j in range(r)]
        gid, ids = self._add_group(gname, L, snames, assumed=False, members=())
        out = []
        for i in range(n):
            s = {ids[j]: float(L[i, j]) for j in range(r) if L[i, j] != 0.0}
            b = None if self._order == 1 else float(bias[i])
            beta = ({gid: b} if b else {}) if self._bb else None
            q = _new_input(self, float(values[i]), s, b, _EMPTY, beta, {} if self._bb else None)
            self._inputs.append(q)
            out.append(q)
        return out


def _text_and_spread(text: str, std, variance) -> str:
    """The message for a text given with std= or variance=: a quantity, or a number that was not converted."""
    try:
        read_quantity(text)
        return f"the text gives the standard deviation: input({text!r}) without std= or variance="
    except InputError:
        why, key = f"value must be a real number, got the text {text!r}", "variance" if std is None else "std"
    try:
        return f"{why}: write input({_finite_real(float(text), 'value')}, {key}={float(variance if std is None else std)})"
    except (TypeError, ValueError, OverflowError):
        return why


def _split(std, variance):
    """(standard deviation, distribution or None) of the argument ``std`` of an independent input."""
    if isinstance(variance, Distribution):
        raise InputError(f"variance= takes a number; a distribution gives the standard deviation too: write std=ec.{variance!r}")
    return (std.std, std) if isinstance(std, Distribution) else (std, None)


def _once(shape, nu) -> None:
    """Refuse degrees of freedom given twice: in the distribution and by ``df``."""
    if shape is not None and shape.name == "student" and np.any(np.isfinite(nu)):
        s, own = shape.args
        raise InputError(f"the degrees of freedom are given twice, by {shape!r} and by df=. For the interval of Student's t, write std={s!r}, "
                         f"df={own:g}; for a simulation, write std=student({s!r}, {own:g}) without df=")


def _holds_distribution(std) -> bool:
    """Whether ``std``, one distribution or a sequence, contains a distribution."""
    if isinstance(std, np.ndarray):
        std = std.ravel() if std.dtype == object else ()
    return isinstance(std, Distribution) or isinstance(std, (list, tuple, np.ndarray)) and any(isinstance(u, Distribution) for u in std)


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


def _df_arg(df, shape=None) -> np.ndarray:
    """Degrees of freedom: one number, or an array broadcast to ``shape``."""
    if df is None or np.asarray(df).dtype.kind in "bUS":
        raise InputError(f"df must be a number (leave it out for a standard deviation that is known), got {df!r}")
    nu = _real_array(df, "df", shape)
    if shape is None and nu.ndim:
        raise InputError("df must be one number: it is that of one estimate")
    if not np.all(nu >= 1.0):
        raise InputError(f"df must be at least 1, got {df!r}: a standard deviation is estimated from two readings at least "
                         "(leave df out for one that is known)")
    return nu


def _real_array(o, what: str, shape=None) -> np.ndarray:
    """Real array (optionally broadcast to ``shape``); InputError otherwise (never a bare ValueError)."""
    _unmasked(o)
    raw = np.empty(0)
    try:
        raw = np.asarray(o)
        if raw.dtype.kind not in "biuf":
            raise TypeError
        a = raw.astype(float)
        return a if shape is None else np.broadcast_to(a, shape)
    except (TypeError, ValueError) as exc:
        target = "" if shape is None else f" of a shape compatible with {shape}"
        if what in ("values", "the readings") and any(isinstance(e, str) for e in raw.flat):
            try:
                raw.astype(float)
                target = "; for numbers written as texts, give np.array(texts, dtype=float)"
            except (TypeError, ValueError) as bad:
                bad = str(bad).replace("np.str_(", "").rstrip(")")
                spread = [str(e) for e in raw.flat if any(c in str(e) for c in ("(", "±", "+/-"))]
                target = f": {bad}" if not spread else (
                    f"; {spread[0]!r} already gives a standard deviation: m.input({spread[0]!r})") if what != "values" else (
                    "; for texts such as '1.23(4)', write ec.array([m.input(t) for t in " + (
                        "texts])" if raw.ndim == 1 else "np.ravel(texts)]).reshape(np.shape(texts))"))
        raise InputError(f"{what} must be an array of real numbers{target}") from exc


_CHOL_MIN = 1e-8      # smallest Cholesky pivot² of the correlation matrix for the Cholesky factor to be kept


# Two opposite correlations may differ by this. Rounding leaves 4e-11 for the predictions of a line on calendar years; a matrix copied with a few
# digits is above. A gap of 1e-4 can double the variance of a sum of three quantities, even if no two of them are nearly proportional.
_SYMMETRY = 1e-9
_SYMMETRY_FIT = 1e-4  # for the matrix of a fit: np.polyfit leaves up to 2.2e-5 in a right matrix (degree 8, x from 20 to 80)


def _asymmetric(C: np.ndarray, tol: float = _SYMMETRY) -> bool:
    """Whether two opposite correlations of a covariance matrix differ by more than ``tol``: |Cᵢⱼ − Cⱼᵢ| is compared with √(Cᵢᵢ Cⱼⱼ), not
    with the largest entry, beside which a covariance between quantities in small units would not be seen."""
    u = np.sqrt(np.maximum(np.diag(C), 0))
    return bool(np.any(np.abs(C - C.T) > tol * np.outer(u, u)))


def _asymmetry(C: np.ndarray, tol: float = _SYMMETRY) -> tuple[str, float]:
    """What follows "is not symmetric" in a refusal, and the largest gap of two opposite correlations (inf without a correlation)."""
    v = np.diag(C)
    if np.any(v < 0):
        return ", nor positive semidefinite (a negative variance)", math.inf
    if np.any(C[v == 0]) or np.any(C[:, v == 0]):
        return ", nor positive semidefinite (a zero variance with a non-zero covariance)", math.inf
    d = np.sqrt(np.where(v > 0, v, 1.0))
    R = C / d[:, None] / d
    gap = float(np.max(np.abs(R - R.T)))
    return f": two opposite correlations differ by {gap:.1e} (tolerance {tol:.0e})", gap


def _not_symmetric(C: np.ndarray, name: str, tol: float = _SYMMETRY, fit: str = "") -> CovarianceError:
    """The refusal of a matrix, given as the argument ``name``, with the matrix to give when one can be told.

    A triangle of zeros was not given: the average would divide the covariances by two. The average is advised below 0.015
    only: two roundings to two decimals of one correlation differ by 0.01 at most (0.02 is the next difference), and an
    average taken wrongly then changes a correlation by less than 0.0075."""
    why, gap = _asymmetry(C, tol)
    if gap == math.inf:
        return CovarianceError(f"{name} is not symmetric{why}")
    if np.any(np.triu(C, 1)) != np.any(np.tril(C, -1)):
        return CovarianceError(f"{name} is not symmetric: one of its triangles is zero; if only the other was printed, give "
                               f"C + C.T - np.diag(np.diag(C)), with C = np.array({name})")
    if gap < 0.015:
        why += f"; if it was rounded, as in a table, give (C + C.T) / 2, with C = np.array({name})"
        if name == "cov" and not fit:
            why += "; if it was computed, as for the predictions of a fit, declare the parameters (m.fitted) and compute the predictions from them"
    return CovarianceError(f"{name} is not symmetric{why}{fit}")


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
                                  f"{w.min():.3g} of the correlation matrix): a combination of these errors would have a "
                                  "negative variance. Either a covariance is wrong, or the errors are linked by an equation "
                                  "and the matrix was rounded to a few digits: take more digits, all its digits if you can, or declare the "
                                  "independent ones and compute the others by that equation, as in c = 1 - a - b")
        keep = w > tol
        LR = V[:, keep] * np.sqrt(w[keep])
    L = np.zeros((n, LR.shape[1]))
    L[pos] = d[:, None] * LR
    return L


# ======================================================================================================================
# Quantity
# ======================================================================================================================
_set = object.__setattr__


_UNCERTIFIED = ("certified mode: the accuracy of this operation is not certified in this version (certified: the "
                "independent inputs, the arithmetic operations and the powers, the elementary functions, atan2, hypot, "
                "wrap with its derivatives, sum, mean, matmul, dot, the structural operations on arrays, and "
                "linalg.solve, inv and det); declare the model without certified=True to compute it")


def _num(m: Model, o) -> float:
    """A number operand as a float; in the certified mode only if the conversion is exact (an integer beyond 2^53 or a
    fraction would be rounded before the operation, which rounds again). An integer beyond the floats:
    UnsupportedOperationError (never a bare OverflowError)."""
    try:
        f = float(o)
    except OverflowError:
        raise UnsupportedOperationError(_beyond_floats(o)) from None
    if f != f:                                             # the float of a masked element is nan
        _unmasked(o)
    if m._cert:
        if not _isfinite(f):
            raise NonFiniteError(f"certified mode: the operand {o!r} is not finite")
        # the number itself (a 0-d array too: compared as an array, its integer would be rounded to a float first)
        v = o.item() if isinstance(o, (np.generic, np.ndarray)) else o
        if f != v:
            raise UncertifiedError(f"certified mode: the operand {o!r} is not a floating-point number; it would be "
                                   "rounded twice")
    return f


# --- exponents of a power: the rules of 0.3.4 (not in the certified mode, which reads its operands exactly) ----------
_P53 = 2.0 ** 53


def _inexact_exponent_refusal(k: int, *, complex_call=False) -> UnsupportedOperationError:
    return UnsupportedOperationError(
        f"an integer exponent of {k.bit_length()} bits that the floats do not hold exactly (float(k) != k, as for "
        "2**53 + 1; 2**60 is held) is refused: read as a float, it would lose its parity ((-1.0) ** (2**53 + 1) would "
        "give +1)")


def _float_is_integer(e) -> bool:
    """The float of a number that is not an integer is an integer: every float of modulus ≥ 2^52 is one, a tiny e
    is read as 0.0 (``Fraction(1, 10**400)``), and an e within half an ulp of an integer is read as that integer
    (``Fraction(10**17 + 1, 10**17)`` as 1.0)."""
    try:
        f = float(e)
    except (OverflowError, TypeError, ValueError):     # refused, or not a number, by the conversion that follows
        return False
    return _isfinite(f) and f == math.floor(f)


def _read_exponent(e, *, complex_call=False) -> bool:
    """One exponent as given, read before its conversion to a float (not in the certified mode, which reads it
    exactly). A number whose value is an integer and that is not a binary float already (``int``, a NumPy integer, a
    rational number of denominator 1 such as ``Fraction(2**64 + 1)``, an integral ``Decimal``, a float of extended
    precision; a 0-d array of one of them) is refused by UnsupportedOperationError if its float overflows, is not
    finite or differs from it: read as a float, it would lose its parity. Returns True for a number that is not an
    integer but whose float is one (``Fraction(2**53 + 1, 2)``): its power is refused where the base is negative. A
    float, a NumPy float of 64 bits at most and a boolean pass (False)."""
    t = type(e)
    if not issubclass(t, (numbers.Rational, decimal.Decimal, np.generic)) or t is float:
        return False
    if t is int and -9007199254740992 <= e <= 9007199254740992:
        return False
    if issubclass(t, np.generic) and e.dtype.kind not in "biuf":
        return False                                    # durations, dates, structures: conversion of 0.3.3
    if isinstance(e, (bool, np.bool_, float, Quantity)) or (isinstance(e, np.floating) and e.dtype.itemsize <= 8):
        return False
    k = None
    if isinstance(e, (int, np.integer)):
        k = int(e)
    elif isinstance(e, numbers.Rational):
        if e.denominator != 1:
            return _float_is_integer(e)
        k = int(e.numerator)
    if k is not None:
        try:
            f = float(k)
        except OverflowError:
            raise UnsupportedOperationError(_beyond_floats(k)) from None
        if not _isfinite(f) or int(f) != k:
            raise _inexact_exponent_refusal(k, complex_call=complex_call)
        return False
    if isinstance(e, decimal.Decimal):
        if not e.is_finite():                             # NaN, infinity: refused as in 0.3.3
            return False
        parts = e.as_tuple()                             # no context operation, even under all decimal traps
        if parts.exponent < 0 and any(parts.digits[parts.exponent:]):
            return _float_is_integer(e)
        f = float(e)                                      # an integral Decimal: compared exactly with its float
        if not _isfinite(f):
            raise UnsupportedOperationError(_beyond_floats(e))
        if decimal.Decimal.from_float(f) != e:
            raise _inexact_exponent_refusal(int(e), complex_call=complex_call)
        return False
    if isinstance(e, np.floating):                        # extended precision
        if not np.isfinite(e):
            return False
        if e != np.floor(e):
            return _float_is_integer(e)
        with np.errstate(all="ignore"):
            f = float(e)
        if not _isfinite(f):
            raise UnsupportedOperationError(_beyond_floats(e))
        if type(e)(f) != e:
            raise _inexact_exponent_refusal(int(e), complex_call=complex_call)
        return False
    return False


_ARRAY_PROTOCOLS = ("__array_struct__", "__array_interface__", "__array__")
_P53_INT = 9007199254740992


def _refuse_signaling_nan(o, *, exponent=False, _ancestors=(), _scalar=False):
    """Read ordinary numeric storage without invoking user conversions or decimal arithmetic.

    Equality bypasses this check. Custom numeric types and sequence protocols retain their historical reading;
    exponent overflow remains the responsibility of the existing exact-exponent checks and conversion.
    """
    t = type(o)
    if t is decimal.Decimal and o.is_snan():
        raise DomainError("the exponent must be finite" if exponent else "a signaling NaN operand is not finite")
    if issubclass(t, (list, tuple, collections.deque)):
        if _scalar or _unchecked_exponent_sequence(o):
            return
        elements = o
    elif issubclass(t, np.ndarray):
        if _scalar and inspect.getattr_static(t, "__float__") is not np.ndarray.__float__:
            return                        # an object slot may have its own scalar conversion
        a = np.asarray(o)
        if a.dtype.kind != "O" or (_scalar and a.ndim != 0):
            return
        elements = a.reshape(-1)
        _scalar = True                     # an object slot converts its value as a scalar, not as a sequence
    else:
        return
    if id(o) in _ancestors:
        return
    for e in elements:
        _refuse_signaling_nan(e, exponent=exponent, _ancestors=_ancestors + (id(o),), _scalar=_scalar)


def _unchecked_exponent_sequence(o) -> bool:
    """Inspect list, tuple and deque subclasses statically, without evaluating descriptors: an object whose array
    protocol or attribute lookup is customised is converted as in 0.3.3, without the check.
    A declared protocol counts even if its descriptor would raise AttributeError; overridden sequence methods
    also disable the check, so no additional user method is called."""
    t = type(o)
    if t in (list, tuple, collections.deque):
        return False
    missing = object()
    for name in _ARRAY_PROTOCOLS:
        if (inspect.getattr_static(o, name, missing) is not missing
                or inspect.getattr_static(t, name, missing) is not missing):
            return True
    base = next(b for b in (list, tuple, collections.deque) if issubclass(t, b))
    for name in ("__getattr__", "__getattribute__", "__iter__", "__len__", "__getitem__"):
        if inspect.getattr_static(t, name, missing) is not inspect.getattr_static(base, name, missing):
            return True
    return False


def _has_unchecked_exponent_sequence(o) -> bool:
    """Whether a nested exponent contains a sequence whose user code must be left to the conversion."""
    t = type(o)
    if issubclass(t, (list, tuple, collections.deque)):
        return _unchecked_exponent_sequence(o) or any(_has_unchecked_exponent_sequence(e) for e in o)
    if issubclass(t, np.ndarray):
        a = np.asarray(o)
        return a.dtype.kind == "O" and any(_has_unchecked_exponent_sequence(e) for e in a.reshape(-1).tolist())
    return False


def _far_parts_of_range(r: range):
    """The parts of the range r whose elements have a modulus > 2^53, as ranges, in the order of r; computed from its
    start, stop and step, without reading its elements (empty for a range within [−2^53, 2^53])."""
    start, stop, step = r.start, r.stop, r.step
    if step > 0:
        below = range(start, min(stop, -_P53_INT), step)               # the elements < −2^53, first
        first = start if start > _P53_INT else start + step * -(-(_P53_INT + 1 - start) // step)
        return below, range(first, stop, step)                         # then those > 2^53
    above = range(start, max(stop, _P53_INT), step)                    # the elements > 2^53, first
    first = start if start < -_P53_INT else start + step * -(-(start + _P53_INT + 1) // -step)
    return above, range(first, stop, step)                             # then those < −2^53


def _other_exponent_container(o):
    """The elements of a container of exponents in a closed list, read as the conversion of 0.3.3 reads them, to be
    checked as a list or an array is: an uncustomised ``collections.deque`` by ``list(o)``; an ``array.array``
    (subclasses and protocols included) through ``memoryview(o)``, never its iterator; a ``memoryview`` through
    NumPy only for a simple struct integer format, with optional byte order, matching itemsize and at least 8 bytes.
    Other formats and unreadable buffers are left to the conversion of 0.3.3 without extra warnings."""
    t = type(o)
    if not issubclass(t, (collections.deque, _pyarray.array, memoryview)):
        return None
    if issubclass(t, collections.deque) and _unchecked_exponent_sequence(o):
        return None
    try:
        if issubclass(t, collections.deque):
            return list(o)
        if issubclass(t, _pyarray.array):
            o = memoryview(o)
        fmt = o.format
        code = fmt[1:] if fmt[:1] in ("@", "=", "<", ">", "!") else fmt
        if len(code) != 1 or code not in "bBhHiIlLqQnN" or o.itemsize < 8:
            return None
        if struct.calcsize(fmt) != o.itemsize:
            return None
        return np.asarray(o)
    except (NotImplementedError, OverflowError, MemoryError, TypeError, ValueError, RuntimeError, BufferError,
            struct.error):
        return None                     # not read (a released memoryview…): no check, as in 0.3.3


def _check_integer_exponents(o, _ancestors=(), *, complex_call=False) -> bool:
    """The exponents of a power as given (a number, or the elements of a list, a tuple or an array, ``np.matrix`` and
    other subclasses read as arrays, of an uncustomised ``collections.deque`` read as a list, of an ``array.array``
    or ``memoryview`` of simple integers of at least 8 bytes read from its buffer: ``_other_exponent_container``;
    of a ``range``, only its elements of modulus > 2^53, one after the other), each read by ``_read_exponent`` before
    any conversion: integer arrays read
    one by one only their elements of modulus ≥ 2^53. A customised list, tuple or deque
    (``_unchecked_exponent_sequence``) is not read, as any other object that is not a number:
    ``_read_exponent`` passes it. True if an element is not an integer but its float is one (a range never is)."""
    t = type(o)
    if issubclass(t, (list, tuple, collections.deque)) and _unchecked_exponent_sequence(o):
        return False
    if issubclass(t, (list, tuple, collections.deque, np.ndarray)):
        if id(o) in _ancestors:
            return False                                # leave cyclic containers to the historical conversion
        _ancestors += (id(o),)
    if t is range:                            # Python integers: read as _read_exponent reads them, one by one
        for part in _far_parts_of_range(o):
            for k in part:
                try:
                    f = float(k)
                except OverflowError:
                    raise UnsupportedOperationError(_beyond_floats(k)) from None
                if int(f) != k:
                    raise _inexact_exponent_refusal(k, complex_call=complex_call)
        return False
    other = _other_exponent_container(o)
    if other is not None:
        o = other
    elif issubclass(t, _pyarray.array):
        return False
    if issubclass(type(o), np.ndarray):
        o = np.asarray(o)                                 # a subclass of ndarray (np.matrix): its elements, flat
        kind = o.dtype.kind
        if kind in "iu":
            if o.size:
                far = np.abs(o.astype(float)) >= _P53       # int64 / uint64: no overflow
                if np.any(far):
                    for k in o[far].tolist():
                        _read_exponent(k, complex_call=complex_call)
            return False
        if kind == "O" or (kind == "f" and o.dtype.itemsize > 8):
            marked = False
            for e in (o.reshape(-1).tolist() if kind == "O" else o.reshape(-1)):
                marked = _check_integer_exponents(e, _ancestors, complex_call=complex_call) or marked
            return marked
        return False                                    # non-numeric dtypes keep the conversion of 0.3.3
    if issubclass(type(o), (list, tuple)):
        marked = False
        for e in o:
            marked = _check_integer_exponents(e, _ancestors, complex_call=complex_call) or marked
        return marked
    return _read_exponent(o, complex_call=complex_call)


def _not_integer_mask(o, shape) -> np.ndarray:
    """Where the exponent ``o`` as given is not an integer but its float is one (``_read_exponent``), broadcast to
    ``shape`` (the shape of the exponents as floats); every element if the two readings do not align."""
    if _has_unchecked_exponent_sequence(o):
        # The converted shape is already known. Mark ordinary elements in place without converting a protocol
        # again, even when it shares a list with a fraction whose float is an integer.
        mask = np.zeros(shape, dtype=bool)

        def mark(e, index):
            t = type(e)
            if issubclass(t, (list, tuple, collections.deque)):
                if not _unchecked_exponent_sequence(e):
                    for i, v in enumerate(e):
                        mark(v, index + (i,))
            elif issubclass(t, np.ndarray):
                a = np.asarray(e)
                for i in np.ndindex(a.shape):
                    mark(a[i], index + i)
            else:
                mask[index] = _check_integer_exponents(e)

        mark(o, ())
        return mask
    other = _other_exponent_container(o)
    if other is not None:                         # deque, array.array, memoryview: their elements, as checked
        o = other
    obj = np.asarray(np.asarray(o) if isinstance(o, np.ndarray) else o, dtype=object)
    flat = [_check_integer_exponents(e) for e in obj.reshape(-1).tolist()]
    mask = np.array(flat, dtype=bool).reshape(obj.shape)
    if mask.shape != tuple(shape):
        try:
            return np.broadcast_to(mask, shape)
        except ValueError:
            return np.ones(shape, dtype=bool)
    return mask


def _far_negative_refusal(xv: float, pv: float) -> UnsupportedOperationError:
    return UnsupportedOperationError(
        f"x ** p with x < 0 and an integer exponent outside [2 - 2**53, 2**53] is refused ({xv!r} ** {pv!r}): "
        "p - 1 and p - 2 are not all floats there, and rounded to the other parity they would give the derivatives "
        "x ** (p - 1) and x ** (p - 2) the wrong sign")


def _refuse_far_negative_power(x, p) -> None:
    """UnsupportedOperationError where x < 0 (−0.0 is not) and the integer exponent p lies outside [2 − 2^53, 2^53]
    (broadcast): there p − 1 or p − 2 is rounded to a float of the other parity, which gives the first or the second
    derivative the wrong sign."""
    bad = _rules.pow_far_negative(x, p)
    if np.any(bad):
        i = int(np.flatnonzero(np.ravel(bad))[0])
        xv = float(np.ravel(np.broadcast_to(x, np.shape(bad)))[i])
        pv = float(np.ravel(np.broadcast_to(p, np.shape(bad)))[i])
        raise _far_negative_refusal(xv, pv)


def _new(m: Model, v, s: dict, a, z: frozenset, beta, kappa, exact: bool = False, d=None) -> Quantity:
    """Create a quantity, after checking that everything is finite (never return nan or inf silently). In the
    certified mode, only the callers that pass ``exact=True`` (operations whose every output is the floating-point
    number nearest to the exact value of their rule, and structural operations) may create one.

    ``d``: the quantity depends on a source of error (an operand of the operation did), even if its sharp is empty
    (x³ at 0, x − x); ``None``: the sharp decides (a caller that does not follow the dependency). A quantity with an
    empty sharp that does not depend on a source is a constant; one that does is refused where a function is not
    smooth (R1, G17)."""
    if m._cert and not exact:
        raise UncertifiedError(_UNCERTIFIED)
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
    _set(q, "_d", bool(s) or bool(d))
    return q


def _new_input(m, v, s, b, z, beta, kappa) -> Quantity:
    # an input depends on an error when it has a source, or, at order 2, a non-zero bias: X = x + ε²b with std=0 is not
    # a constant (sqrt(X*X) at x = 0 has the bias |b|)
    q = _new(m, v, s, b, z, beta, kappa, exact=True, d=bool(b))
    _set(q, "_inp", True)
    return q


def _const(m: Model, v, z: frozenset, exact: bool = False) -> Quantity:
    """An exact result (empty sharp, A = 0), still carrying the structural dependency z (``exact``: v is the exact
    value, certified)."""
    bb = m._bb
    return _new(m, v, {}, None if m._order == 1 else 0.0, z, {} if bb else None, {} if bb else None, exact=exact)


def _is_exact(x: Quantity) -> bool:
    """Exact zero error: empty sharp and, at order 2, zero bias (the rule of == and bool)."""
    return not x._s and not x._a


def _symmetrise(M: np.ndarray) -> np.ndarray:
    """½(M + Mᵀ) without overflow: the halves are added where the sum overflows (R6: a variance near the largest
    float keeps its error); elsewhere the floats of 0.3.2, bit for bit (both forms round the same exact value). An
    entry of M that is not finite stays so (internal)."""
    with np.errstate(over="ignore", invalid="ignore"):
        twice = M + M.T
        return np.where(np.isfinite(twice), 0.5 * twice, 0.5 * M + 0.5 * M.T)


def _errorless(x) -> bool:
    """Empty sharp (numbers included): the criterion of the domain rules, identical at both orders."""
    return not isinstance(x, Quantity) or not x._s


def _singular_exact(name: str, m: Model, value, z: frozenset, *operands, p=None) -> Quantity:
    """Exact result at a point where the function is not C², for operands with an empty sharp.

    An operand with an empty sharp that depends on a source of error (x³ or x − x at 0) or, at order 2, on the bias
    of an input of std=0 is refused at both orders (NonDifferentiableError, R1), unless ``_null_jet_determined``
    (abs and hypot only): its error beyond the first order is not known. The NonFiniteError below, for a bias that
    does not come with a dependency, is kept as a guard.
    """
    dep = any(isinstance(o, Quantity) and o._d for o in operands)
    if dep and not bool(_null_jet_determined(name, m, p)):
        raise _null_jet_error(name)
    if any(isinstance(o, Quantity) and o._a for o in operands):
        raise NonFiniteError(f"{name}: the bias of the argument cannot be propagated at this point (the derivative "
                             "is infinite or undefined there)")
    r = _const(m, value, z)
    if dep:
        _set(r, "_d", True)                        # |x**3| at 0 still depends on x
    return r


def _null_jet_determined(name: str, m: Model, p=None) -> bool:
    """Whether a null jet that depends on a source of error determines the jet of ``name`` at its singular point (R1).

    A null jet means g′ = 0, so g = O(|x|²); at order 2 in a model with a single input and a single source it means
    g″ = 0 as well (A[g] = ½ g″ Γ), so g = O(|x|³); write k for this order. |g| and hypot(g, h) (h of the same kind)
    are then O(|x|^k) as well, so their jet of the model's order is null when k exceeds that order: at order 1 always,
    at order 2 in a model with a single input and a single source (|x**3| at 0). The result is again O(|x|^k): the
    invariant that every quantity depending on a source is a smooth function plus O(|x|^k) holds after the step, as a
    later step assumes.

    Refused otherwise. At order 2 a second input, even of std=0 with a bias, or a correlated group whose biases leave
    the span of its factor, opens a direction of perturbation that a single source does not see (s − x**2 with s of
    bias 1 has a null jet, and |s − x²| the bias E|1 − ξ²| ≈ 0.968); with two sources, x² − y² of equal variances has
    a null jet and |x² − y²| a bias. sqrt and the fractional powers lower the order of vanishing (sqrt(x**4) = x**2
    has a bias; (|x|**2.4) ** 0.6 = |x|**1.44 an infinite one), and a null jet does not give the sign of the base of a power. atan2
    is discontinuous on its cut and at the origin; asin, acos, acosh are at an end of their domains. ``p`` is unused
    (the signature is shared with the arrays)."""
    if name not in ("abs", "hypot"):
        return False
    return m._order == 1 or (len(m._src_names) == 1 and len(m._inputs) == 1)


def _null_jet_message(name: str) -> str:
    """The refusal of an argument with an empty sharp that is not a constant, at a point where the function is not
    smooth (R1), at both orders."""
    return (f"{name}: the argument has no error at the first order (an empty sharp) but depends on a source of "
            "error (x**3 or x - x at 0, for instance), or on the bias of an input of std=0, at a point where the function is not smooth; the error it "
            "carries beyond the first order cannot be propagated there (sqrt(x**4) = x**2 has a bias, sqrt(x**2) = |x| "
            "a variance) and is not known to vanish; pass a number for a constant")


def _null_jet_error(name: str, where: str = "") -> NonDifferentiableError:
    """The NonDifferentiableError of R1, marked ``_null_jet`` (layer 3 then gives its own advice)."""
    e = NonDifferentiableError(_null_jet_message(name) + where)
    e._null_jet = True
    return e


def _zunion(x: Quantity, y: Quantity) -> frozenset:
    if not y._z:
        return x._z
    if not x._z:
        return y._z
    return x._z | y._z


def _unary(x: Quantity, f, f1, f2, *, recover_binary=False) -> Quantity:
    """f(x), with f1 = f′(x), f2 = f″(x) at the nominal value (f2 unused at order 1)."""
    m = x._m
    f1 = float(f1)
    s = _scale(f1, x._s)
    if m._order == 1:
        return _new(m, f, s, None, _EMPTY, None, None, d=x._d)
    f2 = float(f2)
    a = f1 * x._a if x._a else 0.0
    recovered = False
    original_error = None
    if f2 and x._s:
        if recover_binary:
            try:
                half = 0.5 * f2 * _form_sq(m, x._s)
            except NonFiniteError as error:
                original_error = error
                half = math.nan
            if not _isfinite(half):
                recovered = True
                half = _rescaled_sharp_curvature(f2, 0., 0., _form_products(m, x._s, x._s), (), ())
                if original_error is not None and not _isfinite(half):
                    raise original_error
            a = half if recovered and a == 0.0 and (not f1 or not x._a) else a + half
        else:
            a += 0.5 * f2 * _form_sq(m, x._s)
    beta = kappa = None
    if m._bb:
        beta = _scale(f1, x._beta)
        kappa = _scale(f1, x._kappa)
        if f2 and x._s:
            if recovered:
                kappa = _add_curvature(kappa, x._s, {}, 0.5 * f2, 0.0, 0.0,
                                       derivatives=(f2, 0., 0.), recover=True)
            else:
                kappa = _add_curvature(kappa, x._s, None, 0.5 * f2, 0.0, 0.0)
    try:
        return _new(m, f, s, a, x._z, beta, kappa, d=x._d)
    except NonFiniteError:
        if original_error is not None:
            raise original_error
        raise


def _carries(x) -> bool:
    """x is a quantity with a sharp, a bias or a term of the breakdown."""
    return isinstance(x, Quantity) and bool(x._s or x._a or x._beta or x._kappa)


def _wide_rule(name: str, operands: tuple, at: tuple, f, ordinary, *args) -> Quantity:
    """The result of a rule of which a derivative is below 2^-1000: that of the ordinary engine, ``ordinary(*args)``,
    whose outputs are replaced where they are wrong (``_array.wide_scalar``). ``operands``: quantities or numbers, of
    nominal values ``at``; ``f``: the value."""
    from ._array import wide_scalar

    try:
        q, error = ordinary(*args), None
    except NonFiniteError as exc:
        if not all(isinstance(t, Quantity) or _isfinite(t) for t in args):
            raise                                            # a derivative beyond the floats is refused, as elsewhere
        q, error = None, exc
    return wide_scalar(name, operands, at, f, q, error)


def _half_curvature(m: Model, x: Quantity, y: Quantity, fxx: float, fxy: float) -> float:
    """½fxx·(Γ[x] − Γ[y]) + fxy·Γ[x, y] = ½ Re(φ″P) for a part of a holomorphic φ (fyy = −fxx), within 2^-44 of the
    exact value (``_scaled_half``), so that nothing overflows or underflows before the bias does (``_binary`` with
    ``wide``)."""
    if m._pair is not None:                 # the private paired mode (two sources, indefinite form): as before
        d = (_form_sq(m, x._s) if x._s else 0.0) - (_form_sq(m, y._s) if y._s else 0.0)
        h = 0.5 * fxx * d if fxx and d else 0.0
        if fxy and x._s and y._s:
            h += fxy * _form_dot(m, x._s, y._s)
        return h
    return _scaled_half(fxx, fxy, x._s, y._s)


def _scaled_half(fxx: float, fxy: float, sx: dict, sy: dict) -> float:
    """½fxx·Σ(x♯_k² − y♯_k²) + fxy·Σ x♯_k y♯_k (k over the sources of sx, sy), within 2^-44 of the exact value
    (relative): in floats (the squares and products rounded, their sums exact by ``fsum``) where a bound of the error
    proves it and nothing leaves the normal floats, exactly otherwise (``_exact_half``), so that nothing overflows or
    underflows before the result does (±inf where it exceeds the floats)."""
    if not (_isfinite(fxx) and _isfinite(fxy)):            # not reached (φ″ is checked before): no term at d = 0
        d = math.fsum([c * c for c in sx.values()] + [-(c * c) for c in sy.values()])
        c = math.fsum([v * sy[k] for k, v in sx.items() if k in sy])
        return (0.5 * fxx * d if fxx and d else 0.0) + (fxy * c if fxy and c else 0.0)
    h = _float_half(fxx, fxy, sx, sy)
    return _exact_half(fxx, fxy, sx, sy) if h is None else h


_LO, _HI = 2.0 ** -480, 2.0 ** 480


def _float_half(fxx: float, fxy: float, sx: dict, sy: dict):
    """The half curvature in floats, or None where the bound of its error exceeds 2^-44 of it (cancellation) or a
    square, a product or a term may leave the normal floats."""
    for f in (fxx, fxy):
        if f and not _LO <= abs(f) <= _HI:
            return None
    sq, pr = [], []
    for sgn, s in ((1.0, sx), (-1.0, sy)):
        for c in s.values():
            if c:
                if not _LO <= abs(c) <= _HI:
                    return None
                sq.append(sgn * (c * c))
    if fxy:
        pr = [v * sy[k] for k, v in sx.items() if v and sy.get(k)]
    d = math.fsum(sq) if fxx else 0.0
    c = math.fsum(pr) if fxy else 0.0
    t1 = 0.5 * fxx * d if d else 0.0
    t2 = fxy * c if c else 0.0
    h = t1 + t2
    err = (2.0 ** -52 * (abs(0.5 * fxx) * math.fsum(map(abs, sq)) + abs(fxy) * math.fsum(map(abs, pr)))
           + 2.0 ** -53 * (abs(t1) + abs(t2)))
    if not ((fxx and sq) or (fxy and pr)):
        return 0.0                                         # no term: exactly zero
    if h == 0.0:
        return None                                        # cancellation or underflow: the sign of a zero, exactly
    if not _isfinite(h) or err > 2.0 ** -44 * abs(h):
        return None
    for t in (t1, t2, h):
        if t and abs(t) < 2.0 ** -960:
            return None
    return h


def _exact_half(fxx: float, fxy: float, sx: dict, sy: dict) -> float:
    """The half curvature computed exactly (every float is an integer times a power of two: the squares, the products
    and their sum are exact integers) and rounded once to the nearest float, subnormals included; ±inf where it exceeds
    the floats."""
    terms = []
    if fxx:
        mf, ef = _mant(fxx)
        for sgn, s in ((1, sx), (-1, sy)):
            for c in s.values():
                if c:
                    mc, ec = _mant(c)
                    terms.append((sgn * mf * mc * mc, ef + 2 * ec - 1))
    if fxy:
        mg, eg = _mant(fxy)
        for k, v in sx.items():
            w = sy.get(k, 0.0)
            if v and w:
                mv, ev = _mant(v)
                mw, ew = _mant(w)
                terms.append((mg * mv * mw, eg + ev + ew))
    if not terms:
        return 0.0
    e0 = min(e for _, e in terms)
    n = sum(t << (e - e0) for t, e in terms)
    if n == 0:
        return 0.0
    from fractions import Fraction

    q = Fraction(n << e0) if e0 >= 0 else Fraction(n, 1 << -e0)
    try:
        return float(q)
    except OverflowError:
        return math.inf if n > 0 else -math.inf


def _mant(x: float) -> tuple:
    """x = m·2^e exactly, m an integer of at most 53 bits."""
    f, e = math.frexp(x)
    return int(f * 9007199254740992.0), e - 53


def _add_half_curvature(kappa: dict, sx: dict, sy: dict, fxx: float, fxy: float) -> dict:
    """κ + ½fxx(x♯_k² − y♯_k²) + fxy x♯_k y♯_k source by source (a part of a holomorphic function, fyy = −fxx), each
    term by ``_scaled_half`` on that source alone (no intermediate overflow)."""
    out = dict(kappa)
    for k in sx.keys() | sy.keys():
        u, w = sx.get(k, 0.0), sy.get(k, 0.0)
        out[k] = out.get(k, 0.0) + _scaled_half(fxx, fxy, {k: u} if u else {}, {k: w} if w else {})
    return {k: v for k, v in out.items() if v}


def _binary(x: Quantity, y: Quantity, f, fx, fy, fxx, fxy, fyy, *, wide: bool = False) -> Quantity:
    """f(x, y) for two quantities of the same model. ``wide`` (a part of a holomorphic function, fyy = −fxx, from
    ``_complex._holomorphic`` only): the half curvature is ½fxx·(Γ[x] − Γ[y]) + fxy·Γ[x, y] (``_half_curvature``);
    the real engine keeps its original arithmetic unless the curvature overflows."""
    m = x._m
    if y._m is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    fx = float(fx)
    fy = float(fy)
    s = _comb(fx, x._s, fy, y._s)
    d = x._d or y._d
    if m._order == 1:
        return _new(m, f, s, None, _EMPTY, None, None, d=d)
    fxx, fxy, fyy = float(fxx), float(fxy), float(fyy)
    a = 0.0
    if x._a:
        a += fx * x._a
    if y._a:
        a += fy * y._a
    recovered = False
    if wide:
        a += _half_curvature(m, x, y, fxx, fxy)
    else:
        curv = 0.0
        try:
            if fxx and x._s:
                curv += fxx * _form_sq(m, x._s)
            if fxy and x._s and y._s:
                curv += 2.0 * fxy * _form_dot(m, x._s, y._s)
            if fyy and y._s:
                curv += fyy * _form_sq(m, y._s)
        except NonFiniteError:
            curv = math.nan
        if _isfinite(curv):
            a += 0.5 * curv
        else:
            recovered = True
            half = _rescaled_sharp_curvature(fxx, fxy, fyy,
                                          _form_products(m, x._s, x._s),
                                          _form_products(m, x._s, y._s),
                                          _form_products(m, y._s, y._s))
            a = half if a == 0.0 and (not fx or not x._a) and (not fy or not y._a) else a + half
    beta = kappa = None
    if m._bb:
        beta = _comb(fx, x._beta, fy, y._beta)
        kappa = _comb(fx, x._kappa, fy, y._kappa)
        if wide and m._pair is None:
            if (fxx and (x._s or y._s)) or (fxy and x._s and y._s):
                kappa = _add_half_curvature(kappa, x._s, y._s, fxx, fxy)
        elif (fxx and x._s) or (fxy and x._s and y._s) or (fyy and y._s):
            kappa = _add_curvature(kappa, x._s, y._s, 0.5 * fxx, 0.5 * fxy, 0.5 * fyy,
                                   derivatives=(fxx, fxy, fyy), recover=recovered)
    return _new(m, f, s, a, _zunion(x, y), beta, kappa, d=d)


def _rescaled_curvature(fxx, fxy, fyy, gxx, gxy, gyy):
    """Exactly rounded half curvature for contractions supplied as floats (private diagnostic helper)."""
    return _rescaled_sharp_curvature(fxx, fxy, fyy, ((gxx, 1.),), ((gxy, 1.),), ((gyy, 1.),))


def _form_products(m, sx, sy):
    """Unmultiplied factors of the form, including its private paired variant."""
    if m._pair is None:
        return ((v, sy[k]) for k, v in sx.items() if k in sy)
    u, v = m._pair
    return ((sx.get(u, 0.), sy.get(v, 0.)), (sx.get(v, 0.), sy.get(u, 0.)))


def _rescaled_sharp_curvature(fxx, fxy, fyy, xx, xy, yy):
    """Half curvature from unrounded sharp products, only after historical overflow.

    Each contraction is an iterable of pairs of finite sharp coefficients. Keep all three factors and the half
    in the integer exponent until the final rounding; a zero derivative never evaluates its contraction.
    """
    terms = []
    for f, products, half in ((fxx, xx, -1), (fxy, xy, 0), (fyy, yy, -1)):
        if not _isfinite(f):
            return math.nan
        if f:
            n, e = _ext._int53(float(f), 0)
            for u, v in products:
                if not (_isfinite(u) and _isfinite(v)):
                    return math.nan
                if u and v:
                    p, k = _ext._int53(float(u), 0)
                    q, j = _ext._int53(float(v), 0)
                    terms.append((n * p * q, e + k + j + half))
    if not terms:
        return 0.0
    lo = min(e for _, e in terms)
    return _ext.xval(_ext.xdiv(sum(n << (e - lo) for n, e in terms), 1, lo))


def _linear(x: Quantity, y: Quantity, sign: float) -> Quantity:
    """x + sign·y (sign = ±1): exact, no curvature."""
    m = x._m
    if y._m is not m:
        raise ModelMismatchError("these quantities belong to two different models")
    s = _comb(1.0, x._s, sign, y._s)
    d = x._d or y._d
    if m._order == 1:
        return _new(m, x._v + sign * y._v, s, None, _EMPTY, None, None, exact=True, d=d)
    beta = kappa = None
    if m._bb:
        beta = _comb(1.0, x._beta, sign, y._beta)
        kappa = _comb(1.0, x._kappa, sign, y._kappa)
    # every output is one sum of two floats (sign·y is exact): the float nearest to the exact sum (certified)
    return _new(m, x._v + sign * y._v, s, x._a + sign * y._a, _zunion(x, y), beta, kappa, exact=True, d=d)


def _shift(x: Quantity, c: float) -> Quantity:
    """x + c, c a number."""
    return _new(x._m, x._v + c, x._s, x._a, x._z, x._beta, x._kappa, exact=True, d=x._d)


def _times(x: Quantity, c: float) -> Quantity:
    """c·x, c a number: exact, no curvature."""
    m = x._m
    s = _scale(c, x._s)
    d = x._d and c != 0.0  # 0·x is the constant 0
    if m._order == 1:
        return _new(m, c * x._v, s, None, _EMPTY, None, None, exact=True, d=d)
    beta = kappa = None
    if m._bb:
        beta = _scale(c, x._beta)
        kappa = _scale(c, x._kappa)
    # every output is one product of two floats: the float nearest to the exact product (certified)
    return _new(m, c * x._v, s, c * x._a if x._a else 0.0, x._z, beta, kappa, exact=True, d=d)


def _apply_unary(name: str, x: Quantity) -> Quantity:
    """One-argument elementary function of a scalar quantity, with its domain rules."""
    derivs, domain, nondiff = _rules.UNARY[name]
    v = x._v
    if domain is not None and domain(v):
        raise DomainError(f"{name}({v!r}): the argument is outside the domain of the function")
    if x._m._cert:
        return _cert_array("unary", name, x)
    if nondiff is not None and nondiff(v):
        if _errorless(x):
            return _singular_exact(name, x._m, float(_rules.VALUE[name](v)), x._z, x)
        raise NonDifferentiableError(f"{name} is not twice differentiable at {v!r} (or has an infinite derivative) "
                                     "and the argument carries an error there")
    with np.errstate(all="ignore"):  # NumPy floats: an overflow gives inf, caught by _new (never ZeroDivisionError)
        f, f1, f2 = derivs(np.float64(v))
    f2 = float(f2)
    if -_SMALL < f2 < _SMALL and v and name != "abs":
        return _wide_rule(name, (x,), (v,), f, _unary, x, f, f1, f2)
    return _unary(x, f, f1, f2)


def _apply_binary(name: str, x, y) -> Quantity:
    """atan2(x, y) or hypot(x, y) with at least one scalar quantity."""
    xq, yq = isinstance(x, Quantity), isinstance(y, Quantity)
    if xq and yq and x._m is not y._m:
        raise ModelMismatchError("these quantities belong to two different models")
    if (x if xq else y)._m._cert:
        return _cert_array("binary", name, x, y)
    try:
        xv = x._v if xq else float(x)
        yv = y._v if yq else float(y)
    except OverflowError:
        raise UnsupportedOperationError(_beyond_floats(y if xq else x)) from None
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
    if name == "atan2" and xv == 0.0 and yv < 0.0 and xq and x._d:
        raise _null_jet_error("atan2", " (on the cut, where atan2 is discontinuous)")
    if name == "atan2" and xv == 0.0 and yv < 0.0 and xq and x._a:
        raise NonFiniteError("atan2: the bias of the ordinate cannot be propagated on the cut (the function is "
                             "discontinuous there)")
    with np.errstate(all="ignore"):
        f, fx, fy, fxx, fxy, fyy = _rules.BINARY[name](np.float64(xv), np.float64(yv))
    fxx, fxy = float(fxx), float(fxy)
    # hypot: _rules.hypot_ordinary, on floats
    if ((abs(float(fx) * float(fy)) <= _HYPOT_CS or abs(fxy) <= _HYPOT_XY if name == "hypot" else abs(fxx) < _ATAN2)
            and _rules.small_binary(name, xv, yv, f, fx, fy, fxx, fxy, fyy, _carries(x), _carries(y))):
        return _wide_rule(name, (x, y), (xv, yv), f, _binary_or_unary, x, y, f, fx, fy, fxx, fxy, fyy)
    return _binary_or_unary(x, y, f, fx, fy, fxx, fxy, fyy)


def _binary_or_unary(x, y, f, fx, fy, fxx, fxy, fyy) -> Quantity:
    """The rule of a function of two arguments, one of them possibly a number."""
    if not isinstance(y, Quantity):
        return _unary(x, f, fx, fxx, recover_binary=True)
    if not isinstance(x, Quantity):
        return _unary(y, f, fy, fyy, recover_binary=True)
    return _binary(x, y, f, fx, fy, fxx, fxy, fyy)


def _cert(kind: str, a, b=None, k: int | None = None) -> Quantity:
    """The certified engine (``_array.cert_scalar``): x·y, x/y, x^k, log x, each output rounded once."""
    from ._array import cert_scalar

    return cert_scalar(kind, a, b, k)


def _cert_array(kind: str, name, a, b=None) -> Quantity:
    """A function of scalar operands in the certified mode, by the engine of the arrays (0-d): one implementation
    for both storages. kind 'unary' (name), 'binary' (atan2, hypot) or 'pow' (a ** b, b a number or a quantity)."""
    from . import _array

    q = a if isinstance(a, Quantity) else b
    m = q._m
    if kind == "unary":
        return _array._unary_array(name, _array._as_qa(a, m))._element(0)
    if kind == "binary":
        return _array._binary_fn_array(name, _array._as_qa(a, m), _array._as_qa(b, m))._element(0)
    return _array._pow_array(a, b, m)._element(0)


def _power_recovered(x, result, f1, f2, scaled):
    """Propagate recovered subnormal derivatives before rounding their products.

    ``result`` gives the value and the structure only. The integer products
    retain the scaled floating mantissas, not an already rounded subnormal
    derivative, and each output is rounded once; ordinary powers never enter
    this path.
    """
    def exact(v):
        return _ext._int53(float(v), 0)

    def rounded(*terms):
        """Σ n 2^e of the products of (n, e) pairs, nearest float (infinite beyond them: refused by _new)."""
        out = []
        for factors in terms:
            n, e = 1, 0
            for m, k in factors:
                n, e = n * m, e + k
            if n:
                out.append((n, e))
        if not out:
            return 0.0
        lo = min(e for _, e in out)
        return _ext.xval(_ext.xdiv(sum(n << (e - lo) for n, e in out), 1, lo))

    d1, d2 = (_ext._int53(*scaled[order]) if order in scaled else exact(v) for order, v in ((1, f1), (2, f2)))
    s = {k: rounded((d1, exact(v))) for k, v in x._s.items()}
    s = {k: v for k, v in s.items() if v}
    a = beta = kappa = None
    if x._m._order == 2:
        half = d2[0], d2[1] - 1
        a = rounded((d1, exact(x._a)), *((half, exact(u), exact(v)) for u, v in _form_products(x._m, x._s, x._s)))
        if x._m._bb:
            beta = {k: rounded((d1, exact(v))) for k, v in x._beta.items()}
            kappa = {}
            for k in x._kappa.keys() | x._s.keys():
                c = exact(x._s.get(k, 0.))
                kappa[k] = rounded((d1, exact(x._kappa.get(k, 0.))), (half, c, c))
            beta = {k: v for k, v in beta.items() if v}
            kappa = {k: v for k, v in kappa.items() if v}
    return _new(x._m, result._v, s, a, result._z, beta, kappa, d=result._d)


def _pow_number(x: Quantity, p: float, not_integer=None) -> Quantity:
    """x ** p. ``not_integer``: the exponent as given, when it is not an integer but its float p is one (a negative
    base is then outside the domain, as for any exponent that is not an integer)."""
    if not _isfinite(p):
        raise DomainError("the exponent must be finite")
    if not_integer is not None and x._v < 0.0:
        e = not_integer[()] if isinstance(not_integer, np.ndarray) else not_integer
        raise DomainError(f"{x._v!r} ** {p!r} is outside the domain of the power function: the exponent, a "
                          f"{type(e).__name__}, is not an integer (only its float is one)")
    if p == 0.0:
        return _const(x._m, 1.0, x._z, exact=True)
    if p == 1.0:
        return x
    if x._m._cert and p == math.floor(p):
        if p < 0.0 and x._v == 0.0:
            raise DomainError(f"{x._v!r} ** {p!r} is outside the domain of the power function")
        return _cert("pow", x, None, int(p))
    if x._m._cert:
        return _cert_array("pow", None, x, p)
    domain, nondiff, zero_ok = (bool(t) for t in _rules.pow_number_masks(x._v, p))
    if domain:
        raise DomainError(f"{x._v!r} ** {p!r} is outside the domain of the power function")
    if nondiff:
        if _errorless(x):
            if zero_ok:
                return _singular_exact("pow", x._m, 0.0, x._z, x, p=p)
            raise DomainError(f"0 ** {p!r} is not defined")
        raise NonDifferentiableError(f"x ** {p!r} is not differentiable at x = 0 (boundary of the domain [0, ∞)) and "
                                     "the argument carries an error there")
    if x._v < 0.0 and (p > _P53 or p < 2.0 - _P53):    # after the refusals of 0.3.3, before the computation
        raise _far_negative_refusal(float(x._v), float(p))   # (every float of modulus ≥ 2^52 is an integer)
    with np.errstate(all="ignore"):
        original = _rules.pow_number(x._v, p)
        f, f1, f2 = original
        # the test of _rules.small_power, on floats
        if (p != 2.0 and (abs(float(f1)) <= max(abs(p), 1.0) * _SMALL or abs(float(f2)) <= max(abs(p * (p - 1.0)), 1.0) * _SMALL)
                and x._v and (x._s or x._a or x._beta or x._kappa)):
            ordinary = []

            def historical(*args):
                ordinary.append(_unary(*args))
                return ordinary[0]

            q = _wide_rule("powers", (x, p), (x._v, p), f, historical, x, f, f1, f2)
            if ordinary and q is ordinary[0]:
                return q
            # an output was wrong: each one is computed exactly from derivatives of guarded precision, rounded once
            scaled = {}
            f, f1, f2 = _rules.pow_number_scaled(x._v, p, original=original, scaled=scaled)
            return _power_recovered(x, q, f1, f2, scaled[0]) if scaled else q
    return _unary(x, f, f1, f2)


def _tie_message(v) -> str:
    """The text of TieWarning (G55)."""
    return (f"comparison at a tie: the two operands have the same value ({v!r}) but different errors; the branch that "
            "the comparison selects (max, min, sorted, an if) keeps the error of one operand only, which need not be "
            "the error of the result: at a tie, max(x, y) can have a bias of order ε, not ε² (E max(X, Y) − x = ε/√π "
            "for two independent centred Gaussian errors of standard deviation ε). Compare away from the tie, or treat "
            "it explicitly")


def _tie(m: Model, v) -> None:
    """A tie met by a comparison of quantities of the model m (G55): TieWarning, or, in an internal model of layer 3,
    the record of it (layer 3 then compares the two sides of the interface itself)."""
    if m._quiet_ties:
        m._tie_met = True
    else:
        _scope.warn(_tie_message(v), TieWarning)


def _unsupported(what: str, why: str = "it is not differentiable, or would lose the error silently (.value is the "
                                       "nominal value, without its error)"):
    def method(self, *args, **kwargs):
        raise UnsupportedOperationError(f"{what} is not supported on quantities with errors: {why}")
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

    __slots__ = ("_m", "_v", "_s", "_a", "_z", "_beta", "_kappa", "_inp", "_d")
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
        return (self._m, self._v, self._s, self._a, self._z, self._beta, self._kappa, self._inp, self._d)

    def __setstate__(self, state):
        for k, v in zip(Quantity.__slots__, state):
            _set(self, k, v)
        if len(state) < len(Quantity.__slots__):  # a state of 0.3.2 or earlier: the sharp decides
            _set(self, "_d", bool(self._s))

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

    @property
    def df(self) -> float:
        """The effective degrees of freedom of :attr:`std` (Welch–Satterthwaite formula: GUM, G.4.1), from the ``df`` declared
        with the inputs; ``math.inf`` if every standard deviation is known. The variances estimated must be independent of
        each other, except in one declaration, which counts as one estimate: ``correlated``, ``fitted``, or ``input_array`` with
        one number ``std``. Those of a distribution ``std=student(s, df)`` are not counted.
        :class:`~errorcalculus.UnsupportedOperationError` where the first order gives no error to a quantity
        that depends on inputs with errors (x² at 0, but also x - x: the first order does not tell them apart)."""
        from ._intervals import effective_df

        return effective_df(self)

    def interval(self, level: float = 0.95, *, k=None) -> CoverageInterval:
        """The interval ``value`` ± k·``std`` that holds the true value with the probability ``level``, approximately: k is the
        factor of Student's t for :attr:`df` degrees of freedom, 1.96 at 95 % if every standard deviation is known.

        It supposes that the errors are normal, or that several of comparable size add up, and that the function is
        nearly linear over them. The interval is too wide when one rectangular distribution dominates, and often too short when
        an estimate with 1 or 2 degrees of freedom is added to other errors (88 % instead of 95 % for the means of 2 and of 20
        readings): the formula of :attr:`df` is an approximation.

        The interval is centred on ``value``. The bias is returned beside, neither added nor subtracted: when it is not small
        compared with ``std``, the interval does not hold the true value with the probability ``level``. Subtract a bias that
        you know.

        When the function is curved at the scale of the error, the interval is wrong: simulate. Near a point where the
        derivative is 0 (x² near 0), a model of ``order=2`` gives the warning of :meth:`summary`; at order 1, nothing shows it.
        At the point itself, the interval is refused as in :attr:`df`. For an input declared with ``std=student(s, df)``, whose degrees
        of freedom only the simulations read, an :class:`~errorcalculus.IntervalWarning` says what to declare when the interval is too
        narrow by more than 1 %.

        Returns a :class:`CoverageInterval`, which prints as ``10.2 ± 1.1 (95 %, k = 2.78, df = 4)``. ``k`` is not an
        argument (it is refused): the expanded uncertainty at k = 2 is ``2 * q.std``."""
        from ._intervals import interval

        return interval(self, level, k)

    def summary(self, *, scale: float = 1.0) -> ErrorSummary:
        """The error at scale s = ε², ε being Bouleau's gauge: variance s·Γ, std √(s·Γ), bias s·A, value + s·A (see
        :class:`~errorcalculus.ErrorSummary`)."""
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
        sd = math.sqrt(s) * self._std_norm()   # scaled norm: no underflow of √(s·Γ); equal to .std at s = 1 where
        #                                        the norm is normal (below, the correctly rounded value is formed)
        if not _isfinite(sd) or 0.0 < self._std_norm() < 2.0**-1022:
            # the norm itself overflowed (σ beyond the range, s·Γ in it), or was rounded as a subnormal number before
            # s brought it back (σ = √3·2^-1074, s = 2^1000): √ of the extended s·Γ
            m_, k_ = _ext.xmul(_ext.xf(s), _ext.xsq(self._s.values()))
            if k_ % 2:
                m_, k_ = 2.0 * m_, k_ - 1
            sd = _ext.xval((math.sqrt(m_), k_ // 2))
        if self._a is None:
            return ErrorSummary(self._v, s, 1, var, sd, None, None, (), not self._s and self._d)
        if s and (self._kappa is not None or (self._a and (not _ext.normal(b) or sd < 1.5 * abs(b)))):   # G57
            _degenerate_first_order(self, s, sd)        # the cheap test first (n ≥ 1; b = 0 or subnormal: no margin)
        names = self._m._grp_names
        return ErrorSummary(self._v, s, 2, var, sd, b, self._v + b,
                            tuple(names[g] for g in sorted(self._z)))

    def _declared(self):
        """The distribution of an input declared with one, else None."""
        return self._m._distributions.get(next(iter(self._s), None)) if self._inp else None

    def __repr__(self) -> str:
        bias = "" if self._a is None else f", bias={self._a!r}"
        shape = self._declared()
        return f"Quantity(value={self._v!r}, std={self._std_norm()!r}{bias}{'' if shape is None else f', distribution={shape!r}'})"

    def __str__(self) -> str:
        s = self._std_norm()
        if _isfinite(s):
            return format_quantity(self, ".2u")
        return f"{self._v!r} ± {s!r}" + ("" if self._a is None else f" [bias {self._a!r}]")    # beyond the floats: no digit to keep

    def __format__(self, spec: str) -> str:
        """``f"{q}"`` is ``str(q)``, the text that ``print`` writes, rounded as by ``.2u``: 2.70 ± 0.15. ``repr(q)`` has every
        digit. A format code chooses them:

        - ``.3f``, ``.3e``: three decimals; with ``e``, one power of ten for the value and the standard deviation.
        - ``.2u``: the decimals that leave two digits to the standard deviation. ``u``: one or two digits, by the rule of
          the Particle Data Group (two if its first three digits are 100 to 354, one for 355 to 949; 950 to 999 become
          1000, written with two). ``f`` or ``e`` can follow, as in ``.2ue``.
        - ``S``, at the end: the short form 2.70(15) of 2.70 ± 0.15. ``S`` alone is ``uS``.
        - ``L``, at the end: the same digits for LaTeX, ``1.23(4) \\times 10^{3}`` with ``SL``. Put the text in math mode,
          between two ``$``; no package is needed. ``L`` alone is ``uL``.

        At the second order the bias follows, as in ``2.70(15) [bias 0.01]``. It is the mean of the error: if the values
        declared for the inputs are the true values, the mean of the results computed from the measurements is value +
        bias, to the second order. It is rounded at the decimal place of the standard deviation. Where this would write
        0 for a bias that is not zero, it is given with one significant digit, even beyond the decimals asked for:
        ``0.051 ± 0.000 [bias 1e-05]``. A standard deviation that is rounded to zero is written ``0.000`` or ``0.``, one
        that is zero ``0``.

        An alignment and a width come first and apply to the whole text, brackets included: ``>30S``. For columns, format
        the numbers one by one: ``f"{q.value:12.3f} ± {q.std:8.3f} {q.bias:+10.3f}"`` (no bias at the first order).

        With a standard deviation of zero, ``.2u`` writes the whole value, or keeps two digits of the bias if there is one.

        A rounded text loses digits: to store a result, write the numbers ``q.value``, ``q.std`` and ``q.bias``, since ``csv``,
        ``pandas``, ``np.savetxt``, ``json`` and ``logging`` call ``str``. Arrays and ``q.summary()`` print every digit. Until 0.8,
        ``str(q)`` had every digit: it was ``f"{q.value!r} ± {q.std!r}"``, and at the second order
        ``f"{q.value!r} ± {q.std!r} [bias {q.bias!r}]"``.

        Any other code raises :class:`~errorcalculus.InputError`, a ``ValueError``."""
        return format_quantity(self, spec) if spec else str(self)

    # --- arithmetic ---------------------------------------------------------------------------------------------
    def _delegate(self, ufunc, *operands):
        from ._array import apply_ufunc

        return apply_ufunc(ufunc, operands)

    def __add__(self, o):
        if isinstance(o, Quantity):
            return _linear(self, o, 1.0)
        if _is_number(o):
            return _shift(self, _num(self._m, o))
        if _is_arraylike(o):
            return self._delegate(np.add, self, o)
        if _complex_operand(o):
            return _complex_op("add", self, o)
        return _not_ours(o)

    def __radd__(self, o):
        if _is_number(o):
            return _shift(self, _num(self._m, o))
        if _is_arraylike(o):
            return self._delegate(np.add, o, self)
        if _complex_operand(o):
            return _complex_op("add", o, self)
        return _not_ours(o)

    def __sub__(self, o):
        if isinstance(o, Quantity):
            return _linear(self, o, -1.0)
        if _is_number(o):
            return _shift(self, -_num(self._m, o))
        if _is_arraylike(o):
            return self._delegate(np.subtract, self, o)
        if _complex_operand(o):
            return _complex_op("sub", self, o)
        return _not_ours(o)

    def __rsub__(self, o):
        if _is_number(o):
            return _shift(_times(self, -1.0), _num(self._m, o))
        if _is_arraylike(o):
            return self._delegate(np.subtract, o, self)
        if _complex_operand(o):
            return _complex_op("sub", o, self)
        return _not_ours(o)

    def __mul__(self, o):
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            if self._m._cert:
                return _cert("mul", self, o)
            f, fx, fy, fxx, fxy, fyy = _rules.mul(self._v, o._v)
            return _binary(self, o, f, fx, fy, fxx, fxy, fyy)
        if _is_number(o):
            return _times(self, _num(self._m, o))
        if _is_arraylike(o):
            return self._delegate(np.multiply, self, o)
        if _complex_operand(o):
            return _complex_op("mul", self, o)
        if isinstance(o, (list, tuple)):
            raise UnsupportedOperationError("multiplication of a quantity by a Python sequence is not supported; "
                                            "use a NumPy array for elementwise multiplication")
        return _not_ours(o)

    def __rmul__(self, o):
        if _is_number(o):
            return _times(self, _num(self._m, o))
        if _is_arraylike(o):
            return self._delegate(np.multiply, o, self)
        if _complex_operand(o):
            return _complex_op("mul", o, self)
        if isinstance(o, (list, tuple)):
            raise UnsupportedOperationError("multiplication of a quantity by a Python sequence is not supported; "
                                            "use a NumPy array for elementwise multiplication")
        return _not_ours(o)

    def __truediv__(self, o):
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            if o._v == 0.0:
                raise DomainError("division by a quantity of nominal value 0")
            if self._m._cert:
                return _cert("div", self, o)
            with np.errstate(all="ignore"):
                d = _rules.div(self._v, o._v)
            if -_DIV_BOUND < d[5] < _DIV_BOUND and (
                    abs(d[1]) < _SMALL or abs(d[4]) < _SMALL
                    or self._v and (abs(d[0]) < _SMALL or abs(d[2]) < _SMALL or abs(d[5]) < _SMALL)
                    ) and _rules.small_binary("div", self._v, o._v, *d, _carries(self), _carries(o)):
                return _wide_rule("div", (self, o), (self._v, o._v), d[0], _binary, self, o, *d)
            return _binary(self, o, *d)
        if _is_number(o):
            c = _num(self._m, o)
            if c == 0.0:
                raise DomainError("division by zero")
            if self._m._cert:
                return _cert("div", self, c)
            return _new_div_number(self, c)
        if _is_arraylike(o):
            return self._delegate(np.true_divide, self, o)
        if _complex_operand(o):
            return _complex_op("div", self, o)
        return _not_ours(o)

    def __rtruediv__(self, o):
        if _is_number(o):
            if self._v == 0.0:
                raise DomainError("division by a quantity of nominal value 0")
            c = _num(self._m, o)
            if self._m._cert:
                return _cert("div", c, self)
            with np.errstate(all="ignore"):
                f, _, fy, _, _, fyy = _rules.div(c, self._v)
            if -_DIV_BOUND < fyy < _DIV_BOUND and c and (abs(f) < _SMALL or abs(fy) < _SMALL or abs(fyy) < _SMALL):
                return _wide_rule("div", (c, self), (c, self._v), f, _unary, self, f, fy, fyy)
            return _unary(self, f, fy, fyy)
        if _is_arraylike(o):
            return self._delegate(np.true_divide, o, self)
        if _complex_operand(o):
            return _complex_op("div", o, self)
        return _not_ours(o)

    def __pow__(self, o, mod=None):
        if mod is not None:
            raise UnsupportedOperationError("pow with a modulus is not supported on quantities")
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            if not self._v > 0.0:
                raise DomainError("x ** y with an exponent carrying errors requires x > 0")
            if self._m._cert:
                return _cert_array("pow", None, self, o)
            with np.errstate(all="ignore"):
                d = _rules.pow_qq(self._v, o._v)
            f = float(d[0])
            if (not (f > _POW_F and _POW_LO < self._v < _POW_HI and abs(o._v) > _POW_Y)     # _rules.pow_ordinary
                    and _isfinite(f)
                    and _rules.small_binary("pow", self._v, o._v, *d, _carries(self), _carries(o))):
                return _wide_rule("pow", (self, o), (self._v, o._v), d[0], _binary, self, o, *d)
            return _binary(self, o, *d)
        if _is_number(o):
            # the exponent itself, before its conversion to a float (the certified mode reads it exactly)
            marked = not self._m._cert and _check_integer_exponents(o)
            return _pow_number(self, _num(self._m, o), o if marked else None)
        if _is_arraylike(o):
            return self._delegate(np.power, self, o)
        if type(o) is decimal.Decimal and o.is_snan():
            raise DomainError("the exponent must be finite")
        if _complex_operand(o):
            return _complex_op("pow", self, o)
        return _not_ours(o)

    def __rpow__(self, o):
        if _is_number(o):
            b = _num(self._m, o)
            if not b > 0.0 or not _isfinite(b):
                raise DomainError("b ** y with an exponent carrying errors requires b > 0")
            if self._m._cert:
                return _cert_array("pow", None, b, self)
            lb = math.log(b)
            with np.errstate(all="ignore"):
                f = np.power(b, self._v)
                f1 = f * lb
                f2 = f1 * lb
                f = float(f)
            if (not (f > _POW_F and _POW_LO < b < _POW_HI and abs(self._v) > _POW_Y) and _isfinite(f)
                    and _rules.small_binary("pow", b, self._v, f, 0.0, f1, 0.0, 0.0, f2, False, _carries(self))):
                return _wide_rule("pow", (b, self), (b, self._v), f, _unary, self, f, f1, f2)
            return _unary(self, f, f * lb, f2)
        if _is_arraylike(o):
            return self._delegate(np.power, o, self)
        if _complex_operand(o):
            return _complex_op("pow", o, self)
        return _not_ours(o)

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
            try:
                c = float(o)
            except OverflowError:                # beyond the floats: unequal to every value, as an infinity is
                return False
            if not _isfinite(c) or c != self._v:
                return False
            return _is_exact(self)
        elif _is_arraylike(o):
            return self._delegate(np.equal, self, o)
        elif _complex_operand(o):
            from ._complex import equal

            return equal(self, o)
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
        # The comparison reads the nominal values. At a tie (equal values, errors that differ in the sense of ==),
        # the branch it selects is not the error of the result: TieWarning (G55). The test of the errors runs only
        # at equal values.
        if isinstance(o, Quantity):
            if o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            if self._v == o._v and (self._s != o._s or self._a != o._a):
                _tie(self._m, self._v)
            return op(self._v, o._v)
        if _is_number(o):
            try:
                c = float(o)
            except OverflowError:
                raise UnsupportedOperationError(_beyond_floats(o)) from None
            if c != c:
                _unmasked(o)
            if self._v == c and not _is_exact(self):
                _tie(self._m, self._v)
            return op(self._v, c)
        if _is_arraylike(o):
            from ._array import QuantityArray, warn_ties

            other = o.values if isinstance(o, QuantityArray) else _no_complex(
                o, "an operand of a comparison", UnsupportedOperationError)
            if isinstance(o, QuantityArray) and o._m is not self._m:
                raise ModelMismatchError("these quantities belong to two different models")
            _refuse_signaling_nan(other)
            warn_ties(self, o, self._v, other)
            return op(self._v, other)
        return _not_ours(o)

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
    __float__ = _unsupported("float()", "it would lose the error silently. For a function of the module math, write that of "
                             "errorcalculus, ec.exp(q) for math.exp(q); for another differentiable function f of numbers "
                             "(SciPy, your own), ec.wrap(f)(q). To print, f'{q:.3f}'. q.value is the number without its "
                             "error: what is computed from it has no error either")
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
    s = _scale(inv, x._s)
    if m._order == 1:
        return _new(m, x._v / c, s, None, _EMPTY, None, None, d=x._d)
    beta = kappa = None
    if m._bb:
        beta = _scale(inv, x._beta)
        kappa = _scale(inv, x._kappa)
    return _new(m, x._v / c, s, inv * x._a if x._a else 0.0, x._z, beta, kappa, d=x._d)


# ======================================================================================================================
# Error summary
# ======================================================================================================================
def _no_attribute(self, name: str):
    """``__getattr__`` of the summaries, for a name that they do not have: the one of ``mean_value`` until 0.8 gives what to write."""
    text = f"{type(self).__name__!r} object has no attribute {name!r}"
    if name == "corrected_value":
        text = "corrected_value was removed in 0.9.0: write mean_value, the same number, which is value + bias. "
        text += ("It is None here: the bias needs Model(order=2)" if self.__dict__.get("bias") is None else
                 "To correct a result computed from measurements, subtract the bias, both read on the summary s: s.value - s.bias")
    raise AttributeError(text)


def _set_summary_state(self, state) -> None:
    """``__setstate__`` of the summaries: reads also the pickles of 0.6 and before, which hold the former name, and those
    without the fields added since, which take their default values."""
    self.__dict__.update({f.name: f.default for f in fields(self) if f.default is not MISSING})
    self.__dict__.update({"mean_value" if k == "corrected_value" else k: v for k, v in state.items()})


@dataclass(frozen=True)
class ErrorSummary:
    """The error of a quantity at a given scale s = ε² (a record, not a computation).

    ``variance`` = s·Γ, ``std`` = √(s·Γ), ``bias`` = s·A and ``mean_value`` = value + s·A (the "mean" of soerp
    and R propagate): the mean of the results computed from measurements, when the values declared are the true ones. To
    correct a result computed from measurements, for a summary s, subtract the bias: ``s.value - s.bias``.
    ``bias`` and ``mean_value`` are ``None`` at order 1. ``assumed_zero_bias`` lists the groups on which the quantity
    depends and whose bias was assumed to be zero. ``first_order_zero`` is true at order 1 when the standard deviation is 0
    although the quantity depends on inputs with errors: they cancel (x - x), or their effect starts beyond the first
    order (x ** 2 at 0), which the first order does not tell apart.
    """

    value: float
    scale: float
    order: int
    variance: float
    std: float
    bias: float | None
    mean_value: float | None
    assumed_zero_bias: tuple
    first_order_zero: bool = False
    __getattr__ = _no_attribute
    __setstate__ = _set_summary_state

    def __str__(self) -> str:
        text = f"{self.value!r} ± {self.std!r}"
        if self.scale != 1.0:
            text += f" (scale {self.scale!r})"
        if self.first_order_zero:
            text += (" (no error at the first order: the errors cancel, as in x - x, or their effect starts beyond it, as in "
                     "x ** 2 at 0: see errorcalculus.compare_methods)")
        if self.bias is not None:
            text += f" [bias {self.bias!r}, value + bias = {self.mean_value!r}]"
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

    if _is_complex_quantity(f) or _is_complex_quantity(g):
        raise UnsupportedOperationError(_COMPLEX_READING.format(what="gamma"))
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
    if _is_complex_quantity(f) or _is_complex_quantity(g):
        raise UnsupportedOperationError(_COMPLEX_READING.format(what="gamma_via_bias"))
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
    return p._a - fv * ga - gv * fa


def _collect(seq) -> tuple[Model | None, list]:
    from ._array import QuantityArray

    if isinstance(seq, QuantityArray):
        seq = seq._tolist_flat()
    items = list(_unmasked(seq))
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
        elif _is_complex_quantity(q):
            raise UnsupportedOperationError(_COMPLEX_READING.format(what="a covariance matrix"))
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
        M = _symmetrise(S @ S.T)
    if not np.all(np.isfinite(M)):
        raise NonFiniteError("the covariance matrix is not finite (overflow)")
    return M


def correlation_matrix(seq) -> np.ndarray:
    """Matrix of correlations of the errors. A quantity without error gives nan on its row (NumPy RuntimeWarning)."""
    C = covariance_matrix(seq)
    d = np.sqrt(np.diag(C))
    R = C / np.outer(d, d)
    idx = np.flatnonzero(d > 0)
    R[idx, idx] = 1.0
    return R


def contributions(q, *, by: Literal["group", "source"] = "group",
                  kind: Literal["variance", "bias"] = "variance") -> dict:
    """Breakdown of Γ[q] (``kind="variance"``) or of A[q] (``kind="bias"``) by group or by source.

    Variance: by source s, (q♯_s)²; by group g, Σ_{s∈g} (q♯_s)² = ∇Fᵀ C_g ∇F. The sum is Γ[q]. The split by group
    does not depend on the factorisation of a correlated group; the split by source does. The inputs of a group, such as
    ``c0``, are given by ``q.model.members``.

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
    if _is_complex_quantity(q):
        raise UnsupportedOperationError("contributions of a complex quantity are not supported in this version: read "
                                        "those of its real and imaginary parts (.real, .imag)")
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
        per.setdefault(m._src_group[k], []).append(c * c)
    out = {}
    for g, v in sorted(per.items()):
        try:
            r = math.fsum(v)
        except OverflowError:               # the partial sums leave the range: the sum itself does (squares)
            r = math.inf
        out[m._grp_names[g]] = r
    return out


def _fsum_ext(v: list) -> float:
    """math.fsum, or the exact sum where its partial sums leave the range (the sum itself may not)."""
    try:
        return math.fsum(v)
    except OverflowError:
        return _ext.xval(_ext.xsum([_ext.xf(c) for c in v]))


def _degenerate_first_order(q: Quantity, s: float, sd: float) -> None:
    """DegenerateFirstOrderWarning (G57) when the first-order standard deviation √(s·Γ) is below √(2/n)·|s·A_c|, A_c the
    curvature part of the bias (the sum of the curvature terms with the bias breakdown; without it, the whole bias A
    when no input of the model carries a declared bias; otherwise A_c is not known and nothing is said) and n the number
    of error sources of the model (a bound of the rank of M below). For Gaussian input errors of covariance s·C, the
    second-order term ½ δᵀHδ
    has the variance ½ s² tr(M²), M = C^½ H C^½, and tr(M²) ≥ (tr M)²/n with tr M = 2 A_c (Cauchy–Schwarz on the n
    eigenvalues, whatever their signs): so 2 (s·A_c)²/n is a lower bound of the variance the first order leaves out.
    A_c is the correctly rounded sum of the terms (``math.fsum``, or a sum of integers when a partial sum overflows: a
    cancellation of large terms keeps a small one), and the test n·sd² < 2·(s·A_c)² is decided exactly, on integers:
    no underflow, no overflow, no rounding of a square or of √(2/n) near the threshold."""
    if q._kappa is not None:
        ks = list(q._kappa.values())
    elif any(i._a for i in q._m._inputs):
        return
    else:
        ks = [q._a]
    if not ks or not all(_isfinite(k) for k in ks):
        return
    try:
        a = math.fsum(ks)
    except OverflowError:
        a = math.inf
    pa = math.frexp(a) if _isfinite(a) else _ext.xsum([_ext.xf(k) for k in ks])
    if not pa[0]:
        return
    n = len(q._m._src_names) or 1               # the sources of the model: a bound of the rank of M
    ps = math.frexp(abs(s))
    ns_, es_ = _ext._int53(*ps)
    na_, ea_ = _ext._int53(abs(pa[0]), pa[1])
    right, er = 2 * (ns_ * na_) ** 2, 2 * (es_ + ea_)           # 2·(s·A_c)² = right·2^er
    if sd:
        nd_, ed_ = _ext._int53(sd, 0)
        left, el = n * nd_ * nd_, 2 * ed_                        # n·sd² = left·2^el
        lo = min(el, er)
        if not (left << (el - lo)) < (right << (er - lo)):
            return
    p = _ext.xmul(_ext.xf(math.sqrt(2.0 / n)), ps, (abs(pa[0]), pa[1]))   # √(2/n)·|s·A_c|, for the text
    bound = _ext.xval(p)
    bound = repr(bound) if bound and _isfinite(bound) else f"about 2^{p[1] + math.log2(p[0]):.6g}"
    shift = f"; the bias is s·A = {s * q._a!r}"
    if q._v:
        shift += f", {abs(s * q._a / q._v):.3g} times |value|"
    _scope.warn(
        f"summary at scale {s!r}: the first-order standard deviation √(s·Γ) = {sd!r} is smaller than √(2/n)·|s·A_c| = "
        f"{bound} (A_c the curvature part of the bias, n = {n} error sources of the model), a lower bound of the "
        "standard "
        "deviation of the second-order term that the first order leaves out, for Gaussian input errors: a critical "
        "point, or an error that is not small against the curvature. The first order is then not a description of "
        f"the error{shift}. Compare with errorcalculus.compare_methods", DegenerateFirstOrderWarning)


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
