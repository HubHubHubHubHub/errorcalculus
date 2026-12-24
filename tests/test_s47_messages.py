"""What the refusals of a function of ordinary numbers say to write: ``ec.exp`` or ``ec.wrap`` first, never ``.value`` as the
remedy (it loses the error); ``compare_methods`` on a function that holds arrays: ``vectorized=False``. The expressions that
the messages give are run, against closed forms."""

import inspect
import math

import numpy as np
import pytest

import errorcalculus as ec


@pytest.fixture
def q():
    return ec.Model(order=1).input(1.3, std=0.1, name="q")


@pytest.fixture
def a():
    return ec.Model(order=1).input_array([1.0, 2.0, 4.0], std=0.1, name="a")


def message(call, error=ec.UnsupportedOperationError):
    with pytest.raises(error) as caught:
        call()
    return str(caught.value)


@pytest.mark.parametrize("call", [lambda q: math.exp(q), lambda q: math.hypot(q, 1.0), lambda q: float(q), lambda q: "%.2f" % q,
                                  lambda q: np.array([q, q], dtype=float)])
def test_a_function_of_floats_on_a_quantity(q, call):
    text = message(lambda: call(q))
    assert text.startswith("float() is not supported on quantities with errors")
    assert text.index("ec.exp(q)") < text.index("ec.wrap(f)(q)") < text.index("q.value")
    assert "q.value is the number without its error" in text


def test_what_the_message_says_to_write(q):
    assert ec.exp(q).std == pytest.approx(0.1 * math.exp(1.3), rel=1e-14)
    assert ec.wrap(math.gamma)(q).std == pytest.approx(0.1 * abs(math.gamma(1.301) - math.gamma(1.299)) / 0.002, rel=1e-5)


@pytest.mark.parametrize("name, call", [("int()", lambda q: int(q)), ("round()", lambda q: round(q, 2)), ("%", lambda q: q % 2),
                                        ("floor()", lambda q: math.floor(q)), ("complex()", lambda q: complex(q))])
def test_the_other_conversions_do_not_present_value_as_the_remedy(q, name, call):
    """No derivative to give: ``wrap`` is not named (it would find 0)."""
    text = message(lambda: call(q))
    assert text.startswith(f"{name} is not supported on quantities with errors") and "wrap" not in text
    assert text.endswith("(.value is the nominal value, without its error)")


def test_a_function_of_floats_on_an_array(a):
    for call in (lambda: math.exp(a), lambda: float(a[:1])):
        text = message(call)
        assert text.startswith("float() is not supported on an array of quantities with errors")
        assert text.index("ec.exp(a)") < text.index("ec.array([ec.wrap(f)(q) for q in a.ravel()]).reshape(a.shape)") < text.index("a.values")
        assert "write ec.wrap(f)(q)" not in text                            # there is no q here
    each = ec.array([ec.wrap(math.gamma)(q) for q in a.ravel()])
    assert each.values.tolist() == [1.0, 1.0, 6.0] and each.std[0] == pytest.approx(0.1 * np.euler_gamma, rel=1e-8)
    np.testing.assert_allclose(ec.exp(a).std, 0.1 * np.exp([1.0, 2.0, 4.0]), rtol=1e-14)
    text = message(lambda: int(a[:1]))
    assert text == "this conversion is not supported on quantities with errors (.values are the nominal values, without their errors)"


def test_the_elements_of_a_matrix_keep_its_shape(a):
    special = pytest.importorskip("scipy.special")
    A = np.stack([a, 2 * a])
    assert "ec.array([ec.wrap(f)(q) for q in a.ravel()]).reshape(a.shape)" in message(lambda: special.gamma(A))
    each = ec.array([ec.wrap(math.gamma)(q) for q in A.ravel()]).reshape(A.shape)
    assert each.shape == (2, 3) and each.values.tolist() == [[1.0, 1.0, 6.0], [1.0, 6.0, 5040.0]]


@pytest.mark.parametrize("f, args", [(np.floor, ()), (np.ceil, ()), (np.rint, ()), (np.trunc, ()), (np.sign, ()), (np.signbit, ()),
                                     (np.spacing, ()), (np.isnan, ()), (np.isfinite, ()), (np.isinf, ()), (np.heaviside, (0.5,)), (np.floor_divide, (2.0,))])
def test_a_step_function_is_not_sent_to_wrap(q, a, f, args):
    """``ec.wrap`` finds a derivative of 0 between the jumps: a result without error."""
    for x in (q, a):
        text = message(lambda: f(x, *args))
        assert text.startswith(f"the NumPy function {f.__name__} is not supported on quantities with errors; it is not differentiable")
        assert "wrap" not in text and "its result would have no error" in text and "a.values" in text and "q.value" in text


def test_why_a_step_function_is_not_sent_to_wrap(q):
    assert ec.wrap(math.floor)(q).std == 0.0
    text = message(lambda: np.remainder(q, 1.0))                             # its derivative is 1 between the jumps
    assert "ec.wrap(f)(q)" in text and ec.wrap(lambda x: x % 1.0)(q).std == pytest.approx(0.1, rel=1e-8)


def test_the_two_functions_that_return_a_step_function_and_another_result(q):
    """np.modf and np.frexp: ``ec.wrap(f)`` would refuse a pair; the expressions printed, for a quantity and for an array."""
    a = ec.Model(order=1).input_array([[1.3, -2.6], [0.4, 40.0]], std=0.1)
    for x, name in ((a, "a"), (q, "q")):
        v = a.values if name == "a" else q.value
        for f, expression, slope in ((np.modf, "a - np.trunc(a.values)", 1.0),
                                     (np.frexp, "a / 2.0 ** np.frexp(a.values)[1]", 0.5 ** np.frexp(v)[1])):
            text = message(lambda: f(x))
            assert text.startswith(f"the NumPy function {f.__name__} is not supported on quantities with errors; ")
            assert "ec.wrap" not in text and expression in text and "with q and q.value for one quantity" in text
            got = eval(expression.replace("a.values", "q.value").replace("a ", "q ") if name == "q" else expression,
                       {"np": np, "a": a, "q": q})
            np.testing.assert_allclose(got.values if name == "a" else got.value, f(v)[0], rtol=1e-15)
            np.testing.assert_allclose(got.std, 0.1 * np.broadcast_to(slope, np.shape(v)), rtol=1e-15)


def test_a_conversion_to_an_array_of_numbers(a):
    text = message(lambda: np.asarray(a))
    assert text.startswith("a QuantityArray does not convert to a NumPy array")
    assert text.index("ec.wrap(f, array_input=True)(a.ravel())") < text.index("lambda v: f(v, x)") < text.index("a.values")
    x = np.array([0.0, 1.0, 3.0])

    def f(v, x):                                    # refuses anything but numbers, as the functions of SciPy
        v = np.asarray(v, dtype=float)
        return np.sum((v[1:] + v[:-1]) / 2 * np.diff(x))

    assert message(lambda: f(a, x)) == text
    area = ec.wrap(lambda v: f(v, x), array_input=True)(a.ravel())
    assert area.value == 7.5 and area.std == pytest.approx(0.1 * math.sqrt(0.5 ** 2 + 1.5 ** 2 + 1.0), rel=1e-9)


def test_scipy_as_the_messages_say(q, a):
    integrate, special = pytest.importorskip("scipy.integrate"), pytest.importorskip("scipy.special")
    x = np.array([0.0, 1.0, 3.0])
    assert "ec.wrap(f, array_input=True)" in message(lambda: integrate.trapezoid(a, x))
    area = ec.wrap(lambda v: integrate.trapezoid(v, x), array_input=True)(a.ravel())
    assert area.std == pytest.approx(0.1 * math.sqrt(0.5 ** 2 + 1.5 ** 2 + 1.0), rel=1e-9)
    text = message(lambda: special.gamma(q))
    assert text.startswith("the NumPy function gamma is not supported on quantities with errors; ") and "ec.wrap(f)(q)" in text
    assert ec.wrap(special.gamma)(q).std == pytest.approx(0.1 * abs(special.gamma(1.3) * special.digamma(1.3)), rel=1e-8)
    assert "ec.wrap" not in message(lambda: np.maximum(q, 1.0))             # its own remedy, max(x, y)


# --- compare_methods ----------------------------------------------------------------------------------------------------
X = np.array([0.0, 1.0, 3.0])


@pytest.mark.parametrize("f, kind", [(lambda v: (v * X).sum() / v.sum(), "ValueError"),
                                     (lambda v: v[np.array([0, 1])][:, 5000] + v[0], "IndexError"),
                                     (lambda v: v[0] * (math.exp(v[1]) if isinstance(v, np.ndarray) else ec.exp(v[1])), "TypeError")])
def test_a_function_that_holds_arrays(a, f, kind):
    """The function is right for one set of values, not for an array of samples."""
    methods = ("sigma_points",)
    with pytest.raises(ec.ComparisonError) as caught:
        ec.compare_methods(f, [a], methods=methods)
    text = str(caught.value)
    assert type(caught.value.__cause__).__name__ == kind and f"func raised {kind}: {caught.value.__cause__}" in text
    assert text.startswith("sigma_points: with vectorized=True, ") and "arrays of shape (3, 7)" in text
    assert "vectorized=False" in text


def test_vectorized_false_is_the_remedy(a):
    r = ec.compare_methods(lambda v: (v * X).sum() / v.sum(), [a], vectorized=False, n_samples=4000, seed=1).results
    gradient = X / 7 - 14 / 49                                              # of Σ v x / Σ v, at Σ v = 7, Σ v x = 14
    std = 0.1 * np.linalg.norm(gradient)
    assert r["calculus"].variance ** 0.5 == pytest.approx(std, rel=1e-12)
    assert r["monte_carlo"].variance ** 0.5 == pytest.approx(std, rel=0.05)
    text = message(lambda: ec.compare_methods(lambda x, v: (v * X).sum() * x, [a[0], a]), ec.ComparisonError)
    assert "arrays of shape (7,), (3, 7)" in text                           # one shape per argument


@pytest.mark.parametrize("vectorized, error", [(True, ec.DomainError), (True, ZeroDivisionError), (False, ValueError)])
def test_other_exceptions_of_the_function_pass(a, vectorized, error):
    """An error of the library, one that the arrays do not explain, and any error with ``vectorized=False``."""
    def f(v):
        if isinstance(v, np.ndarray):
            raise error("mine")
        return v[0]

    with pytest.raises(error, match="^mine$") as caught:
        ec.compare_methods(f, [a], methods=("sigma_points",), vectorized=vectorized)
    assert type(caught.value) is error


def test_a_complex_output_too(a):
    text = message(lambda: ec.compare_methods(lambda v: (v * X).sum() * (1 + 1j), [a], methods=("sigma_points",), complex_output=True),
                   ec.ComparisonError)
    assert "vectorized=False" in text and "func raised ValueError" in text


def test_the_help_names_the_option():
    doc = " ".join(inspect.getdoc(ec.compare_methods).split())
    assert "``vectorized=False``" in doc and "one sample at a time" in doc
