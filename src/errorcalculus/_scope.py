"""The scope of the diagnostics of a tie in layer 3 (internal; no value depends on it).

A context variable holds REPORT (the default) or QUIET. Each public method of layer 3 classed a reading or quiet
declares what it is (the others, descriptions, results, germs, laws, open no block and inherit the state): a reading
at a point (``with reading():``, REPORT: a tie met by its own evaluations is reported, G55) or an integral, a check, a
search or a construction (``with quiet():``, QUIET: the ties met at its nodes are not reported, its rules look for
corners and jumps themselves). The innermost block decides; outside all of them, REPORT. When the package needs one
of its public readings, it calls it through :func:`call`: the reading runs as an ordinary call runs it (its arguments,
their defaults, the computation it delegates to), but its block keeps the state of the caller instead of setting its
own. No frame, file or module is read to decide the scope.

The variable is created once: ``importlib.reload`` of this module keeps it (its identity is the state).
"""

from __future__ import annotations

import contextvars
import os
import sys
import types
import warnings

import numpy as np

REPORT = False
QUIET = True

if "_STATE" not in globals():                         # importlib.reload keeps the variable and the entries
    _STATE = contextvars.ContextVar("errorcalculus_layer3_tie_scope", default=REPORT)
    _PASS = contextvars.ContextVar("errorcalculus_layer3_tie_pass", default=False)   # set by call, taken by one block
    _ENTRIES: set = set()                             # the public readings of the package, by identity of the function

# the package, NumPy, and the dispatcher of NumPy before 1.25
_INSIDE = (os.path.dirname(os.path.abspath(__file__)) + os.sep, os.path.dirname(os.path.abspath(np.__file__)) + os.sep,
           "<__array_function__ internals>")


class _Block:
    """``with`` block that sets the state and restores it by its token, also on an exception (internal)."""

    __slots__ = ("_value", "_token")

    def __init__(self, value: bool) -> None:
        self._value = value
        self._token = None

    def __enter__(self) -> None:
        if _PASS.get():                               # the reading called by the package through call: it inherits
            _PASS.set(False)
            self._token = _STATE.set(_STATE.get())
        else:
            self._token = _STATE.set(self._value)

    def __exit__(self, *exc) -> bool:
        _STATE.reset(self._token)
        return False


def reading() -> _Block:
    """The block of a public reading at a point: its ties are reported."""
    return _Block(REPORT)


def quiet() -> _Block:
    """The block of an integral, a check, a search or a construction: the ties met at its nodes are not reported."""
    return _Block(QUIET)


def is_quiet() -> bool:
    """Whether the innermost block is one of :func:`quiet`."""
    return _STATE.get()


def entry(fn):
    """Records ``fn`` as a public reading of the package and returns it unchanged (no wrapper, no frame)."""
    _ENTRIES.add(fn)
    return fn


def call(obj, name: str, *args, **kwargs):
    """The reading ``name`` of ``obj`` for a computation of the package. The attribute is resolved on ``obj`` and
    called as an ordinary call would (instance attributes, descriptors, ``__getattribute__``, the arguments and their
    defaults). When it is a bound method of one of the package's readings, its block keeps the state of the caller:
    the reading opens its block as its first statement and takes the mark set here, before any code of the user can
    run. Otherwise (an override of the user, or an object that only looks like a method, as a wrapper forwarding
    ``__func__``, whose own code would run before the block and could take the mark) it runs as it is, and may report:
    noise, never a silence."""
    bound = getattr(obj, name)
    try:
        ours = type(bound) is types.MethodType and bound.__func__ in _ENTRIES
    except TypeError:                                 # an unhashable callable bound by the user: not ours
        ours = False
    if not ours:
        return bound(*args, **kwargs)
    token = _PASS.set(True)
    try:
        return bound(*args, **kwargs)
    finally:
        _PASS.reset(token)


def warn(message: str, category: type) -> None:
    """A warning attributed to the first line outside the package and NumPy (the line of the user). Only the
    place of the warning depends on the frames, never whether it is given."""
    if sys.version_info >= (3, 12):
        warnings.warn(message, category, skip_file_prefixes=_INSIDE)
        return
    level, f = 1, sys._getframe(0)
    while f is not None and f.f_code.co_filename.startswith(_INSIDE):
        f = f.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)
