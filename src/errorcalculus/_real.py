"""The refusal of complex numbers on the real paths (private; no real value depends on it).

The calculus of this version is real. A complex number given where a real one is expected (a value, a covariance, a
point, a step, the result of a function of the user, a derivative given) was converted by NumPy to its real part,
with the ``ComplexWarning`` of NumPy as the only signal (an array, a NumPy scalar), or refused by a bare ``TypeError``
(a Python ``complex``). Both are refused here by a named error, before the conversion, by the type alone: a complex
number whose imaginary part is zero is refused too (``1 + 0j``; take ``.real``). Nothing is converted here: the
conversions of the callers are unchanged.
"""

from __future__ import annotations

import collections
from collections.abc import Mapping, Sequence
from itertools import islice

import numpy as np

from .errors import InputError

__all__ = ["has_complex", "refuse_complex", "real_array", "real_float", "complex_message"]

_FLOAT64 = np.float64
_ATOMS = (float, int, np.floating, np.integer, str, bytes, bytearray, range, collections.UserString)
_DEPTH = 64                                        # NumPy converts no sequence nested deeper


def has_complex(o) -> bool:
    """Whether ``o`` is a complex number or holds one: a Python or NumPy complex scalar, an array or a buffer of
    complex kind, with a complex field or with a complex element (object arrays, object fields), an object whose
    ``dtype`` is complex, a list, a tuple or another sequence (by ``collections.abc.Sequence`` or by ``__len__`` and
    ``__getitem__``, as NumPy reads them) with such an element, nested ones too. A sequence is read once here and once
    more by the conversion that follows: one that changes between two readings is not covered."""
    t = type(o)
    if t is float or t is int or t is _FLOAT64:
        return False
    if t is np.ndarray and o.dtype.kind in "fiub":
        return False
    return _holds(o, 0, {})


def _holds(o, depth: int, seen: dict) -> bool:
    t = type(o)
    if t is float or t is int or t is _FLOAT64:
        return False
    if isinstance(o, (complex, np.complexfloating)):
        return True
    if isinstance(o, _ATOMS):
        return False                               # a real scalar, subclasses included: none of its attributes is read
    if depth >= _DEPTH or id(o) in seen:
        return False                               # a container already read, or one that holds itself
    if isinstance(o, memoryview):
        try:
            o = np.asarray(o)                      # a view of the buffer: its dtype, not the letters of its format
        except Exception:  # noqa: BLE001 — a buffer that NumPy does not read is refused by the conversion
            return False
    if isinstance(o, (np.ndarray, np.void)):
        try:
            a = np.asarray(o)                      # the data that a conversion reads (a mask, a subclass set aside)
        except Exception:  # noqa: BLE001
            return False
        seen[id(o)] = o
        return _array_holds(a, depth, seen)
    try:
        dt = getattr(o, "dtype", None)
    except Exception:  # noqa: BLE001 — a property that fails says nothing of a complex number
        dt = None
    if dt is not None:
        try:
            if _complex_dtype(dt):
                return True
        except Exception:  # noqa: BLE001
            pass
        if isinstance(dt, np.dtype) and not dt.hasobject:
            return False                           # a real dtype of NumPy is trusted: the elements are not read
    if isinstance(o, Mapping) or t.__module__.partition(".")[0] == "errorcalculus":
        return False
    if isinstance(o, Sequence) or (hasattr(t, "__len__") and hasattr(t, "__getitem__")):
        seen[id(o)] = o                            # kept alive: an id is not reused during the reading
        try:
            return any(_holds(v, depth + 1, seen) for v in islice(o, len(o)))
        except Exception:  # noqa: BLE001 — a sequence that cannot be read is refused by the conversion
            return False
    return False


def _array_holds(a, depth: int, seen: dict) -> bool:
    dt = a.dtype
    if dt.kind == "O":
        return any(_holds(v, depth + 1, seen) for v in a.flat)
    if dt.kind == "V":
        if _complex_dtype(dt):
            return True
        if dt.hasobject and dt.names:
            return any(_array_holds(a[n], depth + 1, seen) for n in dt.names if dt.fields[n][0].hasobject)
        return False
    return dt.kind == "c"


def _complex_dtype(dt) -> bool:
    """Whether a dtype is complex, or a structured (or sub-array) dtype with a complex field."""
    k = getattr(dt, "kind", None)
    if k == "c":
        return True
    if k == "V":
        names = getattr(dt, "names", None)
        if names:                                  # by name: a title is a second key of ``fields`` for the same field
            return any(_complex_dtype(dt.fields[n][0]) for n in names)
        sub = getattr(dt, "subdtype", None)
        return sub is not None and _complex_dtype(sub[0])
    return False


def complex_message(what: str) -> str:
    return (f"{what}: complex numbers are not supported (the calculus is real; no real part is taken silently). "
            "Carry the real and the imaginary parts as two real quantities")


def refuse_complex(o, what: str, error: type = InputError):
    """``o`` unchanged, or ``error`` when it is complex or holds a complex number."""
    if has_complex(o):
        raise error(complex_message(what))
    return o


def real_array(o, what: str, error: type = InputError) -> np.ndarray:
    """``np.asarray(o, dtype=float)``, a complex refused first."""
    if has_complex(o):
        raise error(complex_message(what))
    return np.asarray(o, dtype=float)


def real_float(o, what: str, error: type = InputError) -> float:
    """``float(o)``, a complex refused first."""
    if has_complex(o):
        raise error(complex_message(what))
    return float(o)
