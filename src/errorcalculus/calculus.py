"""Layer 1 of errorcalculus: the error calculus in finite dimension (public names, also exported at the root).

Propagation of the error variance Γ and, in a second-order model, of the bias A, through compositions of C²
functions evaluated at the nominal values (Bouleau's error calculus). The engine is
the Forward Laplacian recursion (Li et al. 2024).
"""

from __future__ import annotations

from ._array import QuantityArray
from ._budget import Budget, BudgetLine, budget
from ._core import (
    ErrorSummary,
    Model,
    Quantity,
    contributions,
    correlation_matrix,
    covariance_matrix,
    gamma,
    gamma_via_bias,
)
from ._distributions import rectangular, student, triangular, u_shaped
from ._complex import (
    ComplexErrorSummary,
    ComplexQuantity,
    abs2,
    angle,
    complex_quantity,
    hermitian_covariance,
    hermitian_gamma,
    pseudo_covariance,
    pseudo_gamma,
)
from ._complex_array import ComplexQuantityArray, array
from ._intervals import CoverageInterval
from .compare import ComplexMethodResult, Comparison, MethodResult, compare_methods
from ._functions import (
    acos,
    acosh,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    cos,
    cosh,
    erf,
    erfc,
    exp,
    expm1,
    hypot,
    log,
    log1p,
    log2,
    log10,
    sensitivities,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    wrap,
)
from ._supplied import DerivativeCheck, check_derivatives, error_directions, from_derivatives
from .errors import (
    ComparisonError,
    CovarianceError,
    DomainError,
    DuplicateNameError,
    ErrorCalculusError,
    FirstOrderError,
    InputError,
    MissingBiasError,
    ModelError,
    ModelMismatchError,
    NonDifferentiableError,
    NonFiniteError,
    NotAnInputError,
    NotTrackedError,
    NumericalDerivativeError,
    DegenerateFirstOrderWarning,
    IntervalWarning,
    NumericalDerivativeWarning,
    SuppliedDerivativeError,
    SuppliedDerivativeWarning,
    OrderError,
    TieWarning,
    TransportError,
    UncertifiedError,
    UnsupportedDistributionError,
    UnsupportedOperationError,
)
from .operators import BiasOperator

__all__ = [
    # classes
    "Model", "Quantity", "QuantityArray", "ErrorSummary", "CoverageInterval", "Budget", "BudgetLine", "BiasOperator", "Comparison",
    "MethodResult", "ComplexMethodResult",
    "ComplexQuantity", "ComplexQuantityArray", "ComplexErrorSummary",
    # distributions of an input
    "rectangular", "triangular", "u_shaped", "student",
    # readings and tools
    "gamma", "gamma_via_bias", "covariance_matrix", "correlation_matrix", "contributions", "budget", "sensitivities", "array",
    # complex quantities: construction and readings
    "complex_quantity", "hermitian_gamma", "pseudo_gamma", "hermitian_covariance", "pseudo_covariance", "abs2", "angle",
    # elementary functions (23)
    "exp", "expm1", "log", "log1p", "log2", "log10", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "hypot", "erf", "erfc",
    # user functions, and the derivatives that the user supplies
    "wrap", "check_derivatives", "DerivativeCheck", "from_derivatives", "error_directions",
    # comparison of methods (module errorcalculus.compare)
    "compare_methods",
    # exceptions and warnings (25)
    "ErrorCalculusError", "ModelError", "ModelMismatchError", "DuplicateNameError", "NotAnInputError", "OrderError",
    "FirstOrderError", "InputError", "CovarianceError", "MissingBiasError", "DomainError", "NonDifferentiableError",
    "NonFiniteError", "UncertifiedError", "UnsupportedOperationError", "NotTrackedError", "NumericalDerivativeError",
    "SuppliedDerivativeError", "TransportError",
    "ComparisonError", "UnsupportedDistributionError", "NumericalDerivativeWarning",
    "SuppliedDerivativeWarning", "TieWarning",
    "DegenerateFirstOrderWarning", "IntervalWarning",
]
