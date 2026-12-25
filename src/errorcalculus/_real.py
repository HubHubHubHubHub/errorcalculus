"""The refusal of complex numbers on the real paths (private; no real value depends on it).

The calculus of this version is real. A complex number given where a real one is expected (a value, a covariance, a
point, a step, the result of a function of the user, a derivative given) was converted by NumPy to its real part,
with the ``ComplexWarning`` of NumPy as the only signal (an array, a NumPy scalar), or refused by a bare ``TypeError``
(a Python ``complex``). Both are refused here by a named error, before the conversion, by the type alone: a complex
number whose imaginary part is zero is refused too (``1 + 0j``; take ``.real``). Nothing is converted here: the
conversions of the callers are unchanged.

``unmasked`` refuses a masked array of NumPy with a masked element, on every path: the conversions drop the mask, and
the number under it would enter the calculus.
"""

from __future__ import annotations

import collections
import inspect
from collections.abc import Mapping, Sequence
from itertools import islice

import numpy as np

from .errors import InputError

__all__ = ["has_complex", "refuse_complex", "real_array", "real_float", "complex_message", "unmasked"]

_FLOAT64 = np.float64
_PLAIN = frozenset((float, int, np.float64, np.int64))        # nothing to read in them
_ATOMS = (float, int, np.floating, np.integer, str, bytes, bytearray, range, collections.UserString)
_DEPTH = 64                                        # NumPy converts no sequence nested deeper
COMPLEX_CLASSES: tuple = ()                        # the complex quantities (set by _complex): complex, wherever met


def has_complex(o) -> bool:
    """Whether ``o`` is a complex number or holds one: a Python or NumPy complex scalar, an array or a buffer of
    complex kind, with a complex field or with a complex element (object arrays, object fields), an object whose
    ``dtype`` is complex, a list, a tuple or another sequence (by ``collections.abc.Sequence`` or by ``__len__`` and
    ``__getitem__``, as NumPy reads them) with such an element, nested ones too. A list or a tuple (subclasses
    included) is read by its storage, as NumPy reads it: neither a ``dtype`` attribute nor a redefined ``__len__``
    changes what is read. A sequence of another kind is read once here and once more by the conversion that follows:
    one that changes between two readings is not covered. Each container is read at most once from each depth, and a
    dtype once per detection. A complex quantity (or an array of them) is complex too, nested ones included."""
    t = type(o)
    if t is float or t is int or t is _FLOAT64:
        return False
    if t is np.ndarray and o.dtype.kind in "fiub":
        return False
    return _holds(o, 0, {}, {})


def _holds(o, depth: int, seen: dict, dtypes: dict) -> bool:
    t = type(o)
    if t is float or t is int or t is _FLOAT64:
        return False
    if isinstance(o, (complex, np.complexfloating)) or issubclass(t, COMPLEX_CLASSES):
        return True
    if isinstance(o, _ATOMS):
        return False                               # a real scalar, subclasses included: none of its attributes is read
    if depth >= _DEPTH:
        return False                               # a cut, never recorded: a shorter path reads the container again
    read = seen.get(id(o))
    if read is not None and read[1] <= depth:
        return False                               # read already from this depth or a smaller one (a cycle, a share)
    seen[id(o)] = (o, depth)                       # the object itself kept alive: its id is not reused meanwhile
    if isinstance(o, (memoryview, np.ndarray, np.void)):
        try:
            a = np.asarray(o)                      # a buffer by its dtype, not the letters of its format; the data
        except Exception:  # noqa: BLE001         # that a conversion reads (a mask, a subclass set aside)
            return False                           # a buffer that NumPy does not read is refused by the conversion
        return _array_holds(a, depth, seen, dtypes)
    if isinstance(o, (list, tuple)):               # the storage, as NumPy reads a list or a tuple
        try:
            return any(_holds(v, depth + 1, seen, dtypes) for v in (list.__iter__(o) if isinstance(o, list)
                                                                     else tuple.__iter__(o)))
        except Exception:  # noqa: BLE001
            return False
    try:
        dt = getattr(o, "dtype", None)
    except Exception:  # noqa: BLE001 — a property that fails says nothing of a complex number
        dt = None
    if dt is not None:
        try:
            if _complex_dtype(dt, dtypes):
                return True
        except Exception:  # noqa: BLE001
            pass
        if isinstance(dt, np.dtype) and not dt.hasobject:
            return False                           # a real dtype of NumPy is trusted: the elements are not read
    if isinstance(o, Mapping) or t.__module__.partition(".")[0] == "errorcalculus":
        return False
    if isinstance(o, Sequence) or (hasattr(t, "__len__") and hasattr(t, "__getitem__")):
        try:
            return any(_holds(v, depth + 1, seen, dtypes) for v in islice(o, len(o)))
        except Exception:  # noqa: BLE001 — a sequence that cannot be read is refused by the conversion
            return False
    return False


def _stored_complex(o, depth=0, seen=None) -> bool:
    """Additional complex dispatch, without reading user attributes or sequence methods on the real path.

    Inspect scalar types and the storage of built-in containers only; leave other objects to the existing real
    validation and conversion. In particular, do not add an iteration of a custom deque or an array.array buffer.
    """
    t = type(o)
    if issubclass(t, (complex, np.complexfloating) + COMPLEX_CLASSES):
        return True
    if depth >= _DEPTH:
        return False
    if seen is None:
        seen = {}
    previous = seen.get(id(o))
    if previous is not None and previous[1] <= depth:
        return False
    seen[id(o)] = (o, depth)
    if t is memoryview:
        return o.format in ("Zf", "Zd", "Zg")
    if issubclass(t, (np.ndarray, np.void)):
        a = np.asarray(o)
        if _complex_dtype(a.dtype):
            return True
        if a.dtype.names and a.dtype.hasobject:
            return any(_stored_complex(a[n], depth + 1, seen) for n in a.dtype.names)
        items = a.reshape(-1) if a.dtype.hasobject else ()
    elif issubclass(t, list):
        items = list.__iter__(o)
    elif issubclass(t, tuple):
        items = tuple.__iter__(o)
    elif issubclass(t, collections.deque):
        items = collections.deque.__iter__(o)
    else:
        return False
    return any(_stored_complex(x, depth + 1, seen) for x in items)


def _array_holds(a, depth: int, seen: dict, dtypes: dict) -> bool:
    dt = a.dtype
    if dt.kind == "O":
        # one dimension: the iterator ``flat`` stops at 32 dimensions in some versions of NumPy
        return any(_holds(v, depth + 1, seen, dtypes) for v in a.reshape(-1))
    if dt.kind == "V":
        if _complex_dtype(dt, dtypes):
            return True
        if dt.hasobject and dt.names:
            return any(_array_holds(a[n], depth + 1, seen, dtypes) for n in dt.names if dt.fields[n][0].hasobject)
        return False
    return dt.kind == "c"


def _complex_dtype(dt, memo: dict | None = None) -> bool:
    """Whether a dtype is complex, or a structured (or sub-array) dtype with a complex field. Each dtype is read once
    (``memo``, by identity): a dtype shared by several fields is not read again."""
    if memo is None:
        memo = {}
    known = memo.get(id(dt))
    if known is not None:
        return known[1]
    k = getattr(dt, "kind", None)
    r = False
    if k == "c":
        r = True
    elif k == "V":
        names = getattr(dt, "names", None)
        if names:                                  # by name: a title is a second key of ``fields`` for the same field
            r = any(_complex_dtype(dt.fields[n][0], memo) for n in names)
        else:
            sub = getattr(dt, "subdtype", None)
            r = sub is not None and _complex_dtype(sub[0], memo)
    memo[id(dt)] = (dt, r)                         # the dtype kept alive with its answer
    return r


COMPLEX_INPUT_ADVICE = ("Declare a complex input with Model.complex_input, or build a complex quantity from two real "
                        "ones with complex_quantity")


def complex_message(what: str, *, advice: str = "") -> str:
    message = f"{what}: complex numbers are not supported here (this path is real; no real part is taken silently)."
    return message + (" " + advice if advice else "")


def unmasked(o):
    """``o`` unchanged, or InputError when it is a masked array with a masked element (``np.ma.masked`` is one), or
    holds one in lists, tuples or object arrays, nested ones too (each read once, by its type and its storage: no
    attribute of an object of the user is read)."""
    t = type(o)
    if not issubclass(t, (np.ndarray, list, tuple)) or (t is np.ndarray and o.dtype.kind != "O"):
        return o                                     # the usual operands: no mask, nothing to go through
    todo, seen = [o], set()
    while todo:
        e = todo.pop()
        t = type(e)
        if issubclass(t, np.ndarray):
            if t is not np.ndarray and issubclass(t, np.ma.MaskedArray) and 1 in e.mask.tobytes():    # fields too
                raise InputError("a masked array (np.ma) with a masked element: the number under the mask would be "
                                 "used. Remove the masked elements from every array of the declaration: with a the "
                                 "masked array, keep = ~np.ma.getmaskarray(a), then values[keep], std[keep], "
                                 "bias[keep], cov[keep][:, keep]; for a masked matrix, a is the array of the values")
            items = np.asarray(e).reshape(-1).tolist() if e.dtype.kind == "O" else ()
        elif issubclass(t, (list, tuple)):
            items = list.__iter__(e) if issubclass(t, list) else tuple.__iter__(e)
        else:
            continue
        if id(e) not in seen:
            seen.add(id(e))
            todo.extend(x for x in items if issubclass(type(x), (np.ndarray, list, tuple)))
    return o


def refuse_complex(o, what: str, error: type = InputError, *, advice: str = ""):
    """``o`` unchanged, or ``error`` when it is complex or holds a complex number (InputError for a masked element)."""
    if has_complex(o):
        raise error(complex_message(what, advice=advice))
    return o if type(o) in _PLAIN else unmasked(o)


def real_array(o, what: str, error: type = InputError) -> np.ndarray:
    """``np.asarray(o, dtype=float)``, a complex refused first."""
    return np.asarray(refuse_complex(o, what, error), dtype=float)


def real_float(o, what: str, error: type = InputError) -> float:
    """``float(o)``, a complex refused first."""
    return float(refuse_complex(o, what, error))


def _check_arguments(f, simulator: bool = False) -> None:
    """Refuses, before any call, a function that cannot be called as f(x), or f(x, rng) for a simulator (internal). A function
    whose signature Python does not know is accepted."""
    try:
        signature = inspect.signature(f)
    except (TypeError, ValueError):
        return
    try:
        signature.bind(*(None,) * (1 + simulator))
    except TypeError:
        if simulator:
            raise InputError("the function of a RandomFunction receives two arguments, the point x and a numpy Generator: write def F(x, rng)") from None
        n = sum(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in signature.parameters.values())
        raise InputError("F receives one argument, the point x" + ("" if n < 2 else
                         f", and this function asks for {n}: write lambda x: F({', '.join(f'x[{i}]' for i in range(n))})")) from None


def _has_text(v) -> bool:
    """Does ``v`` hold a text, also in an array of objects? NumPy would read "3" as the number 3 (internal)."""
    try:
        a = np.asarray(v)
    except ValueError:                                                      # lists of different lengths: refused by the conversion
        return False
    return a.dtype.kind in "US" or a.dtype == object and any(isinstance(x, (str, bytes)) for x in a.flat)
