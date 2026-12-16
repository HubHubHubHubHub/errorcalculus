"""The refusal of complex numbers on the real paths (private; no real value depends on it).

The calculus of this version is real. A complex number given where a real one is expected (a value, a covariance, a
point, a step, the result of a function of the user, a derivative given) was converted by NumPy to its real part,
with the ``ComplexWarning`` of NumPy as the only signal (an array, a NumPy scalar), or refused by a bare ``TypeError``
(a Python ``complex``). Both are refused here by a named error, before the conversion, by the type alone: a complex
number whose imaginary part is zero is refused too (``1 + 0j``; take ``.real``). Nothing is converted here: the
conversions of the callers are unchanged.
"""

from __future__ import annotations

import numpy as np

from .errors import InputError

__all__ = ["has_complex", "refuse_complex", "real_array", "real_float", "complex_message"]

_FLOAT64 = np.float64


def has_complex(o) -> bool:
    """Whether ``o`` is a complex number or holds one: a Python or NumPy complex scalar, an array (or any object
    with a ``dtype``) of complex kind, a list, a tuple or an object array with such an element (nested ones too)."""
    t = type(o)
    if t is float or t is int or t is _FLOAT64:
        return False
    if t is np.ndarray:
        k = o.dtype.kind
        if k == "c":
            return True
        if k != "O":
            return False
        return any(has_complex(v) for v in o.flat)
    if isinstance(o, (complex, np.complexfloating)):
        return True
    if isinstance(o, (list, tuple)):
        return any(has_complex(v) for v in o)
    dt = getattr(o, "dtype", None)
    if dt is None:
        return False
    k = getattr(dt, "kind", None)
    if k == "c":
        return True
    if k == "O" and isinstance(o, np.ndarray):
        return any(has_complex(v) for v in o.flat)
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
