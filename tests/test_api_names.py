"""Inventory of the public names of layer 1."""

import errorcalculus as ec
import errorcalculus.calculus as calc
import errorcalculus.compare as cmp
import errorcalculus.errors as errs

CLASSES = ["Model", "Quantity", "QuantityArray", "ErrorSummary", "BiasOperator", "Comparison", "MethodResult"]
TOOLS = ["gamma", "gamma_via_bias", "covariance_matrix", "correlation_matrix", "contributions", "sensitivities",
         "array"]
FUNCTIONS = ["exp", "expm1", "log", "log1p", "log2", "log10", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan",
             "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "hypot", "erf", "erfc"]
EXCEPTIONS = ["ErrorCalculusError", "ModelError", "ModelMismatchError", "DuplicateNameError", "NotAnInputError",
              "OrderError", "FirstOrderError", "InputError", "CovarianceError", "MissingBiasError", "DomainError",
              "NonDifferentiableError", "NonFiniteError", "UnsupportedOperationError", "NotTrackedError",
              "NumericalDerivativeError", "TransportError", "ComparisonError", "UnsupportedDistributionError",
              "NumericalDerivativeWarning"]


def test_names():
    assert len(FUNCTIONS) == 23 and len(EXCEPTIONS) == 20
    assert len(CLASSES) == 7
    for n in CLASSES + TOOLS + FUNCTIONS + ["wrap", "compare_methods"] + EXCEPTIONS:
        assert hasattr(ec, n), n
        assert getattr(calc, n) is getattr(ec, n)
    assert len(CLASSES + TOOLS + FUNCTIONS + ["wrap", "compare_methods"] + EXCEPTIONS) + 1 == 60  # + __version__
    for n in EXCEPTIONS:
        assert getattr(errs, n) is getattr(ec, n)
    assert set(ec.linalg.__all__) == {"solve", "inv", "det"}
    # errorcalculus.compare: the three names of the root, plus three elementary functions
    assert set(cmp.__all__) == {"compare_methods", "Comparison", "MethodResult", "sigma_points", "monte_carlo",
                                "taylor2_variance"}
    for n in ("compare_methods", "Comparison", "MethodResult"):
        assert getattr(cmp, n) is getattr(ec, n)
    assert ec.compare is cmp
    assert isinstance(ec.__version__, str)


def test_hierarchy():
    assert issubclass(ec.ModelMismatchError, ec.ModelError) and issubclass(ec.ModelError, ValueError)
    assert issubclass(ec.FirstOrderError, ec.OrderError)
    assert issubclass(ec.DomainError, ValueError) and issubclass(ec.DomainError, ArithmeticError)
    assert issubclass(ec.NonDifferentiableError, ec.DomainError)
    assert issubclass(ec.UnsupportedOperationError, TypeError)
    assert issubclass(ec.UnsupportedDistributionError, ec.ComparisonError)
    assert issubclass(ec.NumericalDerivativeWarning, UserWarning)
    for n in EXCEPTIONS[:-1]:
        assert issubclass(getattr(ec, n), ec.ErrorCalculusError)


def test_exceptions_carry_their_public_name():
    """Tracebacks, the documentation and pickle name an exception by its public path, errorcalculus.<Name>."""
    import pickle

    for n in EXCEPTIONS:
        cls = getattr(ec, n)
        assert cls.__module__ == "errorcalculus" and cls.__qualname__ == n
        e = pickle.loads(pickle.dumps(cls("message")))
        assert type(e) is cls and e.args == ("message",)


def test_quantity_not_constructible():
    import pytest

    with pytest.raises(TypeError):
        ec.Quantity(1.0)
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1)
    with pytest.raises(AttributeError):
        x.value = 2.0
    assert repr(x) == "Quantity(value=1.0, std=0.1, bias=0.0)"
    assert str(x) == "1.0 ± 0.1 [bias 0.0]"
