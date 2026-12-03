"""errorcalculus: Bouleau's error calculus (error variances Γ and biases A) for Python.

Layer 1 (finite dimension): :mod:`errorcalculus.calculus` (exported here), :mod:`errorcalculus.linalg` and
:mod:`errorcalculus.compare` (other cells of Bouleau's table; :func:`compare_methods` is exported here).
"""

from __future__ import annotations

from . import compare, linalg
from .calculus import *  # noqa: F401,F403
from .calculus import __all__ as _calculus_all

__version__ = "0.1.0.dev0"

__all__ = [*_calculus_all, "linalg", "compare", "__version__"]
