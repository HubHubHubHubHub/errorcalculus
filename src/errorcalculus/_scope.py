"""The scope of the diagnostics of a tie in layer 3 (internal; no value depends on it).

A context variable holds REPORT (the default) or QUIET. Each public method of layer 3 classed a reading or quiet
declares what it is (the others, descriptions, results, germs, laws, open no block and inherit the state): a reading
at a point (``with reading():``, REPORT: a tie met by its own evaluations is reported, G55) or an integral, a check, a
search or a construction (``with quiet():``, QUIET: the ties met at its nodes are not reported, its rules look for
corners and jumps themselves). The innermost block decides; outside all of them, REPORT. The package never calls its
public readings for itself: it calls their private twins through :func:`call`, which inherit the state of their
caller. No frame, file or module is read to decide the scope.

The variable is created once: ``importlib.reload`` of this module keeps it (its identity is the state).
"""

from __future__ import annotations

import contextvars
import os
import sys
import warnings

REPORT = False
QUIET = True

if "_STATE" not in globals():                         # importlib.reload keeps the variable and the entries
    _STATE = contextvars.ContextVar("errorcalculus_layer3_tie_scope", default=REPORT)
    _ENTRIES: set = set()                             # the public readings of the package, by identity of the function

_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


class _Block:
    """``with`` block that sets the state and restores it by its token, also on an exception (internal)."""

    __slots__ = ("_value", "_token")

    def __init__(self, value: bool) -> None:
        self._value = value
        self._token = None

    def __enter__(self) -> None:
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
    """The reading ``name`` of ``obj`` for a computation of the package. The attribute is resolved on ``obj`` once, as
    an ordinary call would resolve it (instance attributes, descriptors, ``__getattribute__``). When it is one of the
    package's readings bound to ``obj``, the twin that this reading runs (``_<its own name>_impl``, resolved on
    ``obj``, also under another name the user gave it) runs without its block, inheriting the state of the caller;
    otherwise (an override of the user, on the instance or in a subclass) the resolved attribute is called as it is
    (it may report: noise, never a silence)."""
    bound = getattr(obj, name)
    fn = getattr(bound, "__func__", None)
    try:
        ours = getattr(bound, "__self__", None) is obj and fn in _ENTRIES
    except TypeError:                                 # an unhashable attribute of a subclass: not ours
        ours = False
    if ours:
        return getattr(obj, f"_{fn.__name__}_impl")(*args, **kwargs)
    return bound(*args, **kwargs)


def warn(message: str, category: type) -> None:
    """A warning attributed to the first line outside the package (the line of the user that called it). Only the
    place of the warning depends on the frames, never whether it is given."""
    if sys.version_info >= (3, 12):
        warnings.warn(message, category, skip_file_prefixes=(_PACKAGE,))
        return
    level, f = 1, sys._getframe(0)
    while f is not None and f.f_code.co_filename.startswith(_PACKAGE):
        f = f.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)
