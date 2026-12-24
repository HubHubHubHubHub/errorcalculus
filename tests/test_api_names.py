"""Inventory of the public names of layer 1, and of their documentation."""

import inspect
import pathlib
import re

import pytest

import errorcalculus as ec
import errorcalculus.calculus as calc
import errorcalculus.compare as cmp
import errorcalculus.errors as errs

CLASSES = ["Model", "Quantity", "QuantityArray", "ErrorSummary", "BiasOperator", "Comparison", "MethodResult",
           "ComplexQuantity", "ComplexMethodResult", "DerivativeCheck", "CoverageInterval", "Budget", "BudgetLine"]
TOOLS = ["gamma", "gamma_via_bias", "covariance_matrix", "correlation_matrix", "contributions", "budget",
         "sensitivities", "array", "complex_quantity", "hermitian_gamma", "pseudo_gamma", "hermitian_covariance", "pseudo_covariance",
         "check_derivatives", "from_derivatives", "error_directions",
         "rectangular", "triangular", "u_shaped", "student"]
FUNCTIONS = ["exp", "expm1", "log", "log1p", "log2", "log10", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan",
             "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "hypot", "erf", "erfc"]
EXCEPTIONS = ["ErrorCalculusError", "ModelError", "ModelMismatchError", "DuplicateNameError", "NotAnInputError",
              "OrderError", "FirstOrderError", "InputError", "CovarianceError", "MissingBiasError", "DomainError",
              "NonDifferentiableError", "NonFiniteError", "UncertifiedError", "UnsupportedOperationError",
              "NotTrackedError",
              "NumericalDerivativeError", "SuppliedDerivativeError", "TransportError", "ComparisonError", "UnsupportedDistributionError",
              "NumericalDerivativeWarning", "SuppliedDerivativeWarning", "TieWarning", "DegenerateFirstOrderWarning", "IntervalWarning"]
WARNINGS = 5                                            # the last five names of EXCEPTIONS
LIMITS_EXCEPTIONS = ["GermError", "LimitWarning"]      # layer 2, at the root too
STRUCTURES_EXCEPTIONS = ["StructureError", "BoundaryError", "SymbolicTraceError", "StructureWarning"]   # layer 3
CALIBRATION_EXCEPTIONS = ["CalibrationWarning"]
LAYER_EXCEPTIONS = LIMITS_EXCEPTIONS + STRUCTURES_EXCEPTIONS + ["PacketWarning"] + CALIBRATION_EXCEPTIONS


def test_names():
    assert len(FUNCTIONS) == 23 and len(EXCEPTIONS) == 26
    assert len(CLASSES) == 13
    for n in CLASSES + TOOLS + FUNCTIONS + ["wrap", "compare_methods"] + EXCEPTIONS:
        assert hasattr(ec, n), n
        assert getattr(calc, n) is getattr(ec, n)
    assert len(CLASSES + TOOLS + FUNCTIONS + ["wrap", "compare_methods"] + EXCEPTIONS) + 1 == 85  # + __version__
    for n in EXCEPTIONS + LAYER_EXCEPTIONS:
        assert getattr(errs, n) is getattr(ec, n)
    assert set(errs.__all__) == set(EXCEPTIONS + LAYER_EXCEPTIONS)
    assert set(ec.__all__) == set(calc.__all__) | set(LAYER_EXCEPTIONS) | {"linalg", "compare", "limits",
                                                                           "structures", "packets", "calibration",
                                                                           "__version__"}
    for n in LIMITS_EXCEPTIONS:
        assert getattr(ec.limits, n) is getattr(ec, n)
    for n in STRUCTURES_EXCEPTIONS[:2] + STRUCTURES_EXCEPTIONS[3:]:
        assert getattr(ec.structures, n) is getattr(ec, n)
    assert ec.calibration.CalibrationWarning is ec.CalibrationWarning
    assert set(ec.linalg.__all__) == {"solve", "inv", "det"}
    # errorcalculus.compare: the four names of the root, plus three elementary functions and an interval
    assert set(cmp.__all__) == {"compare_methods", "Comparison", "MethodResult", "ComplexMethodResult",
                                "SimulatedInterval", "sigma_points", "monte_carlo", "taylor2_variance"}
    for n in ("compare_methods", "Comparison", "MethodResult", "ComplexMethodResult"):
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
    assert issubclass(ec.SuppliedDerivativeError, ArithmeticError)
    assert issubclass(ec.UncertifiedError, ec.NonFiniteError)
    for n in EXCEPTIONS[:-WARNINGS]:
        assert issubclass(getattr(ec, n), ec.ErrorCalculusError)
    for n in EXCEPTIONS[-WARNINGS:]:
        assert issubclass(getattr(ec, n), UserWarning) and not issubclass(getattr(ec, n), ec.ErrorCalculusError)
    assert issubclass(ec.GermError, ec.ErrorCalculusError) and issubclass(ec.GermError, ValueError)
    assert issubclass(ec.LimitWarning, UserWarning)
    assert issubclass(ec.BoundaryError, ec.StructureError) and issubclass(ec.StructureError, ValueError)
    assert issubclass(ec.StructureError, ec.ErrorCalculusError)
    assert issubclass(ec.SymbolicTraceError, TypeError) and issubclass(ec.SymbolicTraceError, ec.ErrorCalculusError)
    assert issubclass(ec.StructureWarning, UserWarning)


def test_exceptions_carry_their_public_name():
    """Tracebacks, the documentation and pickle name an exception by its public path, errorcalculus.<Name>."""
    import pickle

    for n in EXCEPTIONS + LAYER_EXCEPTIONS:
        cls = getattr(ec, n)
        assert cls.__module__ == "errorcalculus" and cls.__qualname__ == n
        e = pickle.loads(pickle.dumps(cls("message")))
        assert type(e) is cls and e.args == ("message",)


def test_source_of_an_exception_is_never_wrong():
    """Their __module__ is the package root, not the file that defines them: inspect.getsource does not find the
    source (documented in CONTRIBUTING.md). It must then raise, never return unrelated lines of __init__.py."""
    for n in EXCEPTIONS + LAYER_EXCEPTIONS:
        try:
            source = inspect.getsource(getattr(ec, n))
        except OSError:
            continue
        assert source.startswith(f"class {n}(")


API_PAGE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "api.md"


def test_documentation_lists_every_exception():
    """docs/api.md names the exceptions one by one: the list is errors.__all__, in the same order."""
    page = API_PAGE.read_text(encoding="utf-8")
    section = page.split("## Exceptions and warnings", 1)[1]
    listed = re.findall(r"^\.\. auto(?:exception|class):: errorcalculus\.(\w+)$", section, flags=re.MULTILINE)
    assert listed == errs.__all__
    assert [n for n in listed if n not in LAYER_EXCEPTIONS] == EXCEPTIONS


def test_documentation_names_every_public_name():
    """Every name exported at the root appears in docs/api.md, as an autodoc directive or, for the elementary
    functions, in the list of the section."""
    page = API_PAGE.read_text(encoding="utf-8")
    directives = set(re.findall(r"^\.\. auto\w+:: errorcalculus\.(\w+)", page, flags=re.MULTILINE))
    elementary = set(re.findall(r"`(\w+)`", page.split("## Elementary functions", 1)[1].split("Each accepts", 1)[0]))
    assert elementary == set(FUNCTIONS)
    missing = set(ec.__all__) - directives - elementary - {"__version__", "compare", "limits", "structures", "packets",
                                                           "calibration"}
    assert not missing, missing
    for n in set(ec.limits.__all__) - set(LIMITS_EXCEPTIONS):
        assert re.search(rf"^\.\. auto\w+:: errorcalculus\.limits\.{n}$", page, flags=re.MULTILINE), n
    for n in set(ec.structures.__all__) - set(STRUCTURES_EXCEPTIONS):
        assert re.search(rf"^\.\. auto\w+:: errorcalculus\.structures\.{n}$", page, flags=re.MULTILINE), n
    for n in set(ec.calibration.__all__) - set(CALIBRATION_EXCEPTIONS):
        assert re.search(rf"^\.\. auto\w+:: errorcalculus\.calibration\.{n}$", page, flags=re.MULTILINE), n
    for n in ec.packets.__all__:
        assert re.search(rf"^\.\. auto\w+:: errorcalculus\.packets\.{n}$", page, flags=re.MULTILINE), n
    members = re.search(r"automodule:: errorcalculus\.linalg\n   :members: (.+)$", page, flags=re.MULTILINE).group(1)
    assert set(members.split(", ")) == set(ec.linalg.__all__)
    for n in cmp.__all__:
        assert re.search(rf"^\.\. auto\w+:: errorcalculus\.(?:compare\.)?{n}$", page, flags=re.MULTILINE), n


def test_quantity_not_constructible():
    with pytest.raises(TypeError):
        ec.Quantity(1.0)
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1)
    with pytest.raises(AttributeError):
        x.value = 2.0
    assert repr(x) == "Quantity(value=1.0, std=0.1, bias=0.0)"
    assert str(x) == "1.0 ± 0.1 [bias 0.0]"
