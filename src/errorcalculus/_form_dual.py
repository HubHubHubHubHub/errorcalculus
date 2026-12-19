"""Power validation for the public FormEvaluation path; the internal _Dual stays unchanged."""
from __future__ import annotations

import numpy as np

from ._core import _check_integer_exponents, _refuse_far_negative_power
from ._diagnostics import _Dual
from .errors import DomainError, UnsupportedOperationError


class _PowerRefusal(Exception):
    """Carry a public power refusal through the dual evaluator's unsupported-function fallback."""

    def __init__(self, error):
        self.error = error


def _wrap(result):
    if type(result) is _Dual:
        out = object.__new__(_FormDual)
        for field in _Dual.__slots__:
            setattr(out, field, getattr(result, field))
        return out
    return result


class _FormDual(_Dual):
    """The same arithmetic and stored arrays as _Dual, with the public real power checks."""

    __slots__ = ()

    def __pow__(self, exponent):
        if not isinstance(exponent, _Dual) and np.ndim(exponent) == 0:
            try:
                marked = _check_integer_exponents(exponent)
                if marked and np.any(self.v < 0.):
                    raise DomainError("a negative base requires an integer exponent (only its float is one)")
                # Other conversions and domain refusals retain the internal evaluator's existing fallback.
                p = float(exponent)
                _refuse_far_negative_power(self.v, p)
            except (DomainError, UnsupportedOperationError) as error:
                raise _PowerRefusal(error) from None
        return _wrap(super().__pow__(exponent))


def _preserving(method):
    def call(self, *args, **kwargs):
        return _wrap(method(self, *args, **kwargs))
    return call


# Every arithmetic boundary keeps the adapter, including a power of an intermediate result. No extra arithmetic,
# user-function evaluation or global substitution of _Dual is performed.
for _name in ("_lift", "_unary", "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__",
              "__truediv__", "__rtruediv__", "__neg__", "__pos__", "__abs__", "__rpow__", "__array_ufunc__"):
    setattr(_FormDual, _name, _preserving(getattr(_Dual, _name)))
