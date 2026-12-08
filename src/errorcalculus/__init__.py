"""errorcalculus: Bouleau's error calculus (error variances Γ and biases A) for Python.

Layer 1 (finite dimension): :mod:`errorcalculus.calculus` (exported here), :mod:`errorcalculus.linalg` and
:mod:`errorcalculus.compare` (other cells of Bouleau's table; :func:`compare_methods` is exported here).
Layer 2 (provisional API): :mod:`errorcalculus.limits`, from an error germ to (Γ, A) as the scale goes to 0.
"""

from __future__ import annotations

from . import compare, limits, linalg
from .calculus import *  # noqa: F401,F403
from .calculus import __all__ as _calculus_all
from .errors import GermError, LimitWarning

__version__ = "0.2.1"

__all__ = [*_calculus_all, "GermError", "LimitWarning", "linalg", "compare", "limits", "__version__"]
