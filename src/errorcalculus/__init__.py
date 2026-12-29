"""errorcalculus: Bouleau's error calculus (error variances Γ and biases A) for Python.

Layer 1 (finite dimension): :mod:`errorcalculus.calculus` (exported here), :mod:`errorcalculus.linalg` and
:mod:`errorcalculus.compare` (other cells of Bouleau's table; :func:`compare_methods` is exported here).
Layer 2 (provisional API): :mod:`errorcalculus.limits`, from an error germ to (Γ, A) as the scale goes to 0.
Layer 3 (provisional API): :mod:`errorcalculus.structures`, error structures (a law, Γ, the generator, its domain).
Beside the layers (provisional API): :mod:`errorcalculus.calibration`, the variance of a function over one measurement
from a few measurements of its input.
At finite amplitude (provisional API): :mod:`errorcalculus.packets`, the variance and the bias of a function for an error of
a given size, from pairs of its values.
"""

from __future__ import annotations

from . import calibration, compare, limits, linalg, packets, structures
from .calculus import *  # noqa: F401,F403
from .calculus import __all__ as _calculus_all
from .errors import (BoundaryError, CalibrationWarning, GermError, LimitWarning, PacketWarning, StructureError,
                     StructureWarning, SymbolicTraceError)

__version__ = "0.10.0"

__all__ = [*_calculus_all, "GermError", "LimitWarning", "StructureError", "BoundaryError", "SymbolicTraceError",
           "StructureWarning", "PacketWarning", "CalibrationWarning", "linalg", "compare", "limits", "structures", "packets",
           "calibration", "__version__"]
