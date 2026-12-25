"""Exceptions and warnings of errorcalculus.

Every exception derives from :class:`~errorcalculus.ErrorCalculusError` and, where it makes sense, from the standard exception that
Python code already catches (``ValueError``, ``ArithmeticError``, ``TypeError``), so that ``except ValueError`` keeps
working.
"""

from __future__ import annotations

__all__ = [
    "ErrorCalculusError",
    "ModelError",
    "ModelMismatchError",
    "DuplicateNameError",
    "NotAnInputError",
    "OrderError",
    "FirstOrderError",
    "InputError",
    "CovarianceError",
    "MissingBiasError",
    "DomainError",
    "NonDifferentiableError",
    "NonFiniteError",
    "UncertifiedError",
    "UnsupportedOperationError",
    "NotTrackedError",
    "NumericalDerivativeError",
    "SuppliedDerivativeError",
    "TransportError",
    "ComparisonError",
    "UnsupportedDistributionError",
    "GermError",
    "StructureError",
    "BoundaryError",
    "SymbolicTraceError",
    "NumericalDerivativeWarning",
    "SuppliedDerivativeWarning",
    "TieWarning",
    "DegenerateFirstOrderWarning",
    "IntervalWarning",
    "LimitWarning",
    "StructureWarning",
    "CalibrationWarning",
    "PacketWarning",
]


class ErrorCalculusError(Exception):
    """Base class of every exception raised by errorcalculus."""


class ModelError(ErrorCalculusError, ValueError):
    """Invalid model, or invalid use of a model (``order`` not in {1, 2}, ...)."""


class ModelMismatchError(ModelError):
    """Quantities that belong to two different models were combined."""


class DuplicateNameError(ModelError):
    """A name (input, group or source) is already taken in the model."""


class NotAnInputError(ModelError):
    """A declared input was expected, and a derived quantity was given."""


class OrderError(ErrorCalculusError):
    """The requested quantity does not exist at the order of the model."""


class FirstOrderError(OrderError):
    """Biases (the operator A) are refused in a first-order model."""


class InputError(ErrorCalculusError, ValueError):
    """Invalid declaration of an input or invalid argument."""


class CovarianceError(InputError):
    """Covariance matrix of wrong shape, not symmetric, or not positive semidefinite."""


class MissingBiasError(InputError):
    """``require_bias=True`` and an input of a second-order model declares no bias."""


class DomainError(ErrorCalculusError, ValueError, ArithmeticError):
    """Argument outside the domain of a function, division by zero, singular matrix."""


class NonDifferentiableError(DomainError):
    """The function is not C² (or has an infinite derivative) at the point, and the error there is not zero."""


class NonFiniteError(ErrorCalculusError, ArithmeticError):
    """A value, a coefficient of the sharp or a bias is not finite (overflow)."""


class UncertifiedError(NonFiniteError):
    """Certified mode (``Model(certified=True)``): the accuracy of a result cannot be certified, because the operation
    is not one whose every output is the nearest floating-point number to the exact value of its rule (the operands
    taken as exact), or because the exact computation would exceed its budget. Nothing is returned rather than a
    result of unknown accuracy."""


class UnsupportedOperationError(ErrorCalculusError, TypeError):
    """Operation not supported on quantities with errors (``float(q)``, ``floor``, an unsupported NumPy function...)."""


class NotTrackedError(ErrorCalculusError):
    """The bias breakdown was requested from a model built without ``bias_breakdown=True``."""


class NumericalDerivativeError(ErrorCalculusError, ArithmeticError):
    """A numerical derivative failed its step-halving check (``strict=True``)."""


class SuppliedDerivativeError(ErrorCalculusError, ArithmeticError):
    """:func:`~errorcalculus.check_derivatives` with ``strict=True``: the derivatives supplied are incompatible with the
    differences of the function."""


class TransportError(ErrorCalculusError, ValueError):
    """Transport of an operator by a map that is not a diffeomorphism of R^m, or an inconsistent inverse."""


class ComparisonError(ErrorCalculusError, ValueError):
    """Unknown comparison method, or unsupported output."""


class UnsupportedDistributionError(ComparisonError):
    """The comparison method does not support the requested error distribution."""


class GermError(ErrorCalculusError, ValueError):
    """An inconsistent error germ or law (:mod:`errorcalculus.limits`): a noise that is not centred or not reduced in
    an additive germ, a perturbed point of the wrong shape, declared properties of a law that its draws contradict.

    The rule: a germ or a law that is ill-formed, inconsistent with what it declares, or whose declared properties
    do not allow what is asked of its noise (antithetic pairs of a noise not declared symmetric, a control variate on a
    noise not declared centred) raises ``GermError``; a method that a valid object does not have at all (a quadrature
    asked of a law or of a germ given by a sampler) raises :class:`InputError`, like any other invalid argument."""


class NumericalDerivativeWarning(UserWarning):
    """A numerical derivative failed its step-halving check (``check=True``), or the derivatives on the right and on the
    left of a point differ by a jump that does not shrink with the step (a corner of the function, or a bend sharper
    than the step can resolve)."""


class SuppliedDerivativeWarning(UserWarning):
    """:func:`~errorcalculus.check_derivatives`: the derivatives supplied are incompatible with the differences of the
    function."""


class TieWarning(UserWarning):
    """An ordering comparison (``<``, ``<=``, ``>``, ``>=``, hence ``max``, ``min``, ``sorted``, and ``max``, ``min`` of
    an array) of two operands of equal value whose errors differ: the branch it selects keeps the error of one operand,
    which need not be the error of the result at a tie. The comparison itself is unchanged (it compares the nominal
    values).

    Also ``max`` and ``min`` of an array, for close values: the mean of the larger of the element returned and of one other
    is above that of the element returned by more than a tenth of its standard deviation, for errors of the size declared
    (*Concepts*, "The largest of several close values", gives the rule and its limits). The result is unchanged. The
    message starts with "max of close values" or "min of close values":
    ``warnings.filterwarnings("ignore", "(max|min) of close values")`` silences it alone."""


class DegenerateFirstOrderWarning(UserWarning):
    """``summary``: the first-order standard deviation ``√(s·Γ)`` is smaller than ``√(2/n)·|s·A_c|`` (A_c the curvature
    part of the bias, n the number of error sources), a lower bound of the standard deviation of the second-order term
    that the first order leaves out, for Gaussian input errors: a critical point, or an error that is not small against
    the curvature. The values are unchanged."""


class IntervalWarning(UserWarning):
    """An interval that does not count declared degrees of freedom, and is too narrow: that of a simulation, for an input declared with
    ``std=s, df=df``, whose standard deviation is taken as known; or :meth:`Quantity.interval`, for ``std=student(s, df)``. There is no
    warning for less than 1 % (of the factor k of Student, or of the width), nor for an interval that is too wide.
    Each interval has its own declaration, which the message gives. The numbers are unchanged."""


class LimitWarning(UserWarning):
    """An estimated limit is doubtful (:mod:`errorcalculus.limits`): scales below the rounding floor, a quadrature
    that is not accurate enough, two sequences of scales that disagree, an observed order of convergence below the
    order of the declared expansion (or not positive), an extrapolated Γ negative beyond its indicator, an
    extrapolation rejected under quadrature, increments of the germ lost in x + increment, a Mehler germ far from the
    point or from the law of X, a large kurtosis of the samples, brackets that fall faster than the declared
    expansion, a quadrature rule that is not checked, the rounding of :func:`~errorcalculus.limits.finite_form`. An order that the data do not resolve is reported (in the
    order fits and the notes), not warned."""


class StructureError(ErrorCalculusError, ValueError):
    """An error structure that is ill-formed or outside the perimeter of :mod:`errorcalculus.structures`: a Dirac law
    with Γ ≠ 0 (Bouleau 2003, Remark V.1, p. 74: an erroneous quantity is random), a law with atoms (a choice of this
    version, not an impossibility), a negative error variance, an empty support; or an operation that needs a
    hypothesis that is refuted or not established for the structure."""


class BoundaryError(StructureError):
    """The value of the generator (the bias A f) was asked for a function f whose membership of the domain of the
    generator is refuted or not established: a non-zero flux p·c·f′ at a regular end, an interior singular part (a
    kink), a bias or an energy that is not square integrable. The interior differential expression is
    ``local_bias``; the weak form, with its boundary and singular parts, is ``check_generator``."""


class SymbolicTraceError(ErrorCalculusError, TypeError):
    """The tracer of the formal layer (:func:`errorcalculus.symbolic.expression`) met a path outside its closed list of
    primitives: a comparison or a branch, a conversion to a number, a function of :mod:`math`, a wrapped function."""


class StructureWarning(UserWarning):
    """A doubtful structure (:mod:`errorcalculus.structures`): Γ ≡ 0 on a diffuse law (admitted: the null form), a
    hypothesis that is not established at construction, a quadrature that is not checked."""


class CalibrationWarning(UserWarning):
    """An estimate of a variance from a few measurements to be read with care (:mod:`errorcalculus.calibration`): an
    average over fresh draws that is not stable, a control that is not worth its cost according to its pilot, a function
    that gives two values at the same point, or the same value at every point, or that is not the polynomial declared, a
    ``shape`` computed from the same measurements or contradicted by them, measurements that seem to be given one quantity per row, or
    a negative estimate. The value is returned as it is."""


class PacketWarning(UserWarning):
    """An estimate of :mod:`errorcalculus.packets` to read with care: a variance whose standard error exceeds 30 % of it (too
    few pairs, or a variance that does not exist), a function that has the same value at every point, or a negative estimate of a part of the variance, for a random simulator
    whose internal noise is corrected (returned as it is: setting it to 0 would create a bias)."""


# The public name of every exception is at the root of the package (``errorcalculus.DomainError``): tracebacks, the
# documentation and pickle use it. Consequence: inspect.getsource does not find their source, and raises OSError.
for _name in __all__:
    globals()[_name].__module__ = "errorcalculus"
del _name
