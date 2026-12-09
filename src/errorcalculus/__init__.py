"""errorcalculus: Bouleau's error calculus (error variances Γ and biases A) for Python.

Layer 1 (finite dimension): :mod:`errorcalculus.calculus` (exported here), :mod:`errorcalculus.linalg` and
:mod:`errorcalculus.compare` (other cells of Bouleau's table; :func:`compare_methods` is exported here).
Layer 2 (provisional API): :mod:`errorcalculus.limits`, from an error germ to (Γ, A) as the scale goes to 0.
Layer 3 (provisional API): :mod:`errorcalculus.structures`, error structures (a law, Γ, the generator, its domain).
"""

from __future__ import annotations

from . import compare, limits, linalg, structures
from .calculus import *  # noqa: F401,F403
from .calculus import __all__ as _calculus_all
from .errors import BoundaryError, GermError, LimitWarning, StructureError, StructureWarning, SymbolicTraceError

__version__ = "0.2.1"

__all__ = [*_calculus_all, "GermError", "LimitWarning", "StructureError", "BoundaryError", "SymbolicTraceError",
           "StructureWarning", "linalg", "compare", "limits", "structures", "__version__"]
