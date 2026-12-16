"""The refusal of complex numbers on the real paths (private; no real value depends on it).

The calculus of this version is real. A complex number given where a real one is expected (a value, a covariance, a
point, a step, the result of a function of the user, a derivative given) was converted by NumPy to its real part,
with the ``ComplexWarning`` of NumPy as the only signal (an array, a NumPy scalar), or refused by a bare ``TypeError``
(a Python ``complex``). Both are refused here by a named error, before the conversion, by the type alone: a complex
number whose imaginary part is zero is refused too (``1 + 0j``; take ``.real``). Nothing is converted here: the
conversions of the callers are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .errors import InputError

__all__ = ["has_complex", "refuse_complex", "real_array", "real_float", "complex_message"]

_FLOAT64 = np.float64


def has_complex(o) -> bool:
    """Whether ``o`` is a complex number or holds one: a Python or NumPy complex scalar, an array (or any object
    with a ``dtype``) of complex kind or with a complex field, a buffer of complex numbers, a list, a tuple, another
    sequence or an object array with such an element (nested ones too)."""
    t = type(o)
    if t is float or t is int or t is _FLOAT64:
        return False
    if t is np.ndarray:
        dt = o.dtype
        if dt.kind == "O":
            return any(has_complex(v) for v in o.flat)
        return _complex_dtype(dt)
    if isinstance(o, (complex, np.complexfloating)):
        return True
    if isinstance(o, (float, int, np.floating, np.integer, str, bytes)):
        return False                               # a real scalar, subclasses included: none of its attributes is read
    if isinstance(o, (list, tuple)):
        return any(has_complex(v) for v in o)
    if isinstance(o, memoryview):
        return "Z" in o.format                     # the buffer codes of the complex types: Zf, Zd, Zg
    try:
        dt = getattr(o, "dtype", None)
    except Exception:  # noqa: BLE001 — a property that fails says nothing of a complex number
        dt = None
    if dt is not None:
        if isinstance(o, np.ndarray) and dt.kind == "O":
            return any(has_complex(v) for v in o.flat)
        try:
            return _complex_dtype(dt)
        except Exception:  # noqa: BLE001
            return False
    if isinstance(o, Sequence):                    # collections.UserList, array.array, range…
        try:
            return any(has_complex(v) for v in o)
        except Exception:  # noqa: BLE001
            return False
    return False


def _complex_dtype(dt) -> bool:
    """Whether a dtype is complex, or a structured (or sub-array) dtype with a complex field."""
    k = getattr(dt, "kind", None)
    if k == "c":
        return True
    if k == "V":
        fields = getattr(dt, "fields", None)
        if fields:
            return any(_complex_dtype(f[0]) for f in fields.values())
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
