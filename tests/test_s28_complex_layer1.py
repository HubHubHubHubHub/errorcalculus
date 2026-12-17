"""Version 0.3.2, layer 1: a complex number on a real path is refused by a named error.

Version 0.3.1 kept the real part of a complex array (or NumPy scalar), with the ``ComplexWarning`` of NumPy as the
only signal, and refused a Python ``complex`` by a bare ``TypeError``. Each case below is run twice: with every
warning filtered (0.3.1 then returned a number), and with every warning made an error (0.3.1 then raised the warning
of NumPy, not an error of the library). No real value changes: the real twin of each case is compared with 0.3.1.
"""

import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus.compare import compare_methods

Z = 1 + 2j
NZ = np.complex128(1 + 2j)
AZ = np.array([1 + 2j, 3 - 1j])
FORMS = {"complex": Z, "complex128": NZ, "zero imaginary part": 1 + 0j, "complex64": np.complex64(1 + 2j)}


def _refused(fn, error=ec.InputError, match="complex numbers are not supported"):
    """``fn`` raises the named error whether the warnings are filtered or made errors, and never a bare TypeError."""
    for action in ("ignore", "error"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            with pytest.raises(error, match=match) as info:
                fn()
        assert isinstance(info.value, ec.ErrorCalculusError)


def _model():
    m = ec.Model(order=2)
    return m, m.input(0.3, std=0.5, name="x"), m.input(-0.2, std=0.5, name="y")


# ---------------------------------------------------------------------------------------------------------------------
# compare_methods (the case that was found first)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["monte_carlo", "sigma_points", "calculus", "gauss", "sensitivity"])
@pytest.mark.parametrize("vectorized", [True, False])
def test_compare_methods_refuses_a_complex_valued_function(method, vectorized):
    _, x, y = _model()
    _refused(lambda: compare_methods(lambda a, b: (a + 1j * b) ** 2, [x, y], methods=(method,), n_samples=2000,
                                     seed=1, vectorized=vectorized), error=ec.ErrorCalculusError)


@pytest.mark.parametrize("method", ["monte_carlo", "sigma_points"])
def test_compare_methods_refuses_a_complex_result_with_zero_imaginary_part(method):
    _, x, y = _model()
    _refused(lambda: compare_methods(lambda a, b: (a + b) * (1 + 0j), [x, y], methods=(method,), n_samples=2000,
                                     seed=1), error=ec.ComparisonError)
    _refused(lambda: compare_methods(lambda a, b: complex(a + b), [x, y], methods=(method,), n_samples=2000,
                                     seed=1, vectorized=False), error=ec.ComparisonError)


def test_compare_methods_refuses_complex_draws_of_a_distribution():
    _, x, y = _model()
    _refused(lambda: compare_methods(lambda a, b: a + b, [x, y], methods=("monte_carlo",), n_samples=2000, seed=1,
                                     distribution=lambda rng, shape: rng.standard_normal(shape) + 0j))


# ---------------------------------------------------------------------------------------------------------------------
# Declarations of inputs
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("form", sorted(FORMS))
def test_input_refuses_a_complex_value_std_variance_or_bias(form):
    z = FORMS[form]
    _refused(lambda: ec.Model(order=2).input(z, std=0.1))
    _refused(lambda: ec.Model(order=2).input(1.0, std=z))
    _refused(lambda: ec.Model(order=2).input(1.0, variance=z))
    _refused(lambda: ec.Model(order=2).input(1.0, std=0.1, bias=z))


@pytest.mark.parametrize("values", [AZ, [Z, 3.0], [NZ, 3.0], (1.0, 3 + 0j), np.array([1 + 0j, 3.0])],
                         ids=["ndarray", "list of complex", "list of complex128", "zero imaginary part",
                              "ndarray, zero imaginary parts"])
def test_correlated_refuses_complex_values(values):
    _refused(lambda: ec.Model(order=2).correlated(values, cov=[[0.01, 0.0], [0.0, 0.04]]))
    _refused(lambda: ec.Model(order=2).correlated(values, std=[0.1, 0.2], corr=np.eye(2)))


def test_correlated_refuses_a_complex_covariance_std_corr_or_bias():
    cov = np.array([[0.01, 0.005j], [-0.005j, 0.04]])
    _refused(lambda: ec.Model(order=2).correlated([1.0, 3.0], cov=cov))
    _refused(lambda: ec.Model(order=2).correlated([1.0, 3.0], cov=[[0.01, 0j], [0j, 0.04]]))
    _refused(lambda: ec.Model(order=2).correlated([1.0, 3.0], std=np.array([0.1, 0.2j]), corr=np.eye(2)))
    _refused(lambda: ec.Model(order=2).correlated([1.0, 3.0], std=[0.1, 0.2], corr=np.eye(2) + 0j))
    _refused(lambda: ec.Model(order=2).correlated([1.0, 3.0], cov=np.diag([0.01, 0.04]), bias=np.array([0j, 0.1])))
    _refused(lambda: ec.Model(order=2).correlated([1.0, 3.0], cov=np.diag([0.01, 0.04]), bias=NZ))


def test_input_array_refuses_complex_arrays():
    named = "must be an array of real numbers"                       # already refused by name in 0.3.1
    _refused(lambda: ec.Model(order=2).input_array(AZ, std=0.1), match="complex_input")   # the common message
    _refused(lambda: ec.Model(order=2).input_array(AZ, std=0.1))
    _refused(lambda: ec.Model(order=2).input_array([1.0, 3.0], std=np.array([0.1, 0.2j])), match=named)
    _refused(lambda: ec.Model(order=2).input_array([1.0, 3.0], std=0.1, bias=AZ), match=named)


# ---------------------------------------------------------------------------------------------------------------------
# wrap
# ---------------------------------------------------------------------------------------------------------------------
def _x():
    return ec.Model(order=2).input(1.0, std=0.1, name="x")


@pytest.mark.parametrize("out", [lambda t: np.array([t, t * 1j]), lambda t: [t, t * 1j], lambda t: (t, NZ * t),
                                 lambda t: np.array([t, t]) + 0j],
                         ids=["ndarray", "list", "tuple of complex128", "zero imaginary parts"])
def test_wrap_refuses_complex_outputs(out):
    _refused(lambda: ec.wrap(out, n_outputs=2)(_x()))


@pytest.mark.parametrize("out", [lambda t: t * (1 + 1j), lambda t: np.complex128(t), lambda t: np.array(t * 1j),
                                 lambda t: complex(t)], ids=["complex", "complex128", "0-d array", "zero imaginary part"])
def test_wrap_refuses_a_complex_scalar_output(out):
    _refused(lambda: ec.wrap(out)(_x()))
    _refused(lambda: ec.wrap(out, gradient=lambda t: [1.0], hessian=lambda t: [[0.0]])(_x()))


def test_wrap_refuses_complex_derivatives_given():
    f = lambda t: t * t                                                           # noqa: E731
    _refused(lambda: ec.wrap(f, gradient=lambda t: [2 * t + 1j])(_x()))
    _refused(lambda: ec.wrap(f, gradient=lambda t: np.array([2 * t + 0j]))(_x()))
    _refused(lambda: ec.wrap(f, gradient=lambda t: [2 * t], hessian=lambda t: np.array([[2.0 + 1j]]))(_x()))
    _refused(lambda: ec.wrap(f, gradient=lambda t: [2 * t], hessian=lambda t: [[2.0 + 0j]], strict=True)(_x()))
    _refused(lambda: ec.wrap(f, step=np.array([1e-4 + 1j]))(_x()))
    _refused(lambda: ec.wrap(f, step=1e-4 + 0j)(_x()))


def test_wrap_refuses_a_complex_plain_argument_next_to_a_quantity():
    f = ec.wrap(lambda t, u: t * u)
    _refused(lambda: f(_x(), NZ))
    _refused(lambda: f(_x(), Z))


# ---------------------------------------------------------------------------------------------------------------------
# The real twins: the values of 0.3.1
# ---------------------------------------------------------------------------------------------------------------------
def test_the_real_twins_keep_the_values_of_031():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = ec.Model(order=2)
        qs = m.correlated(np.array([1.0, 3.0]), cov=np.array([[0.01, 0.005], [0.005, 0.04]]))
        assert [q.value for q in qs] == [1.0, 3.0] and [q.std for q in qs] == pytest.approx([0.1, 0.2], rel=1e-14)
        a, b = ec.wrap(lambda t: np.array([t, 2 * t]), n_outputs=2)(_x())
        assert (a.value, a.std, b.value, b.std) == pytest.approx((1.0, 0.1, 2.0, 0.2), rel=1e-9)
        _, x, y = _model()
        r = compare_methods(lambda a, b: (a + b) ** 2, [x, y], methods=("sigma_points",))
        assert np.isfinite(r.results["sigma_points"].value)
