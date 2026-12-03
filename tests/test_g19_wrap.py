"""G19: wrap without derivatives, homogeneous scales: gradient to 1e-7, Hessian to 1e-4 of the exact values; the check
warns on a heterogeneous case (√(x² + y² + z²) at (1, 2, 200))."""

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec

CASES = [
    # (f on floats, same f on quantities, point)
    (lambda x, y: x * math.sin(y) + y**2, lambda x, y: x * ec.sin(y) + y**2, (1.2, 0.7)),
    (lambda x, y, z: math.exp(x * y) / (1 + z**2), lambda x, y, z: ec.exp(x * y) / (1 + z**2), (0.3, 1.1, 0.5)),
    (lambda x, y: math.atan2(y, x) * math.log(x), lambda x, y: ec.atan2(y, x) * ec.log(x), (1.5, 0.4)),
    (lambda x: math.cosh(x) ** 0.5, lambda x: ec.cosh(x) ** 0.5, (0.8,)),
]


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


@pytest.mark.parametrize("f,fq,pt", CASES)
def test_g19_numerical_derivatives(f, fq, pt):
    m = ec.Model(order=2)
    xs = [m.input(v, std=0.1, bias=0.01 * (i + 1)) for i, v in enumerate(pt)]
    wrapped = ec.wrap(f)
    got = wrapped(*xs)
    exact = fq(*xs)
    g_exact = np.array([exact.sharp.get(s, 0.0) for s in m.sources])
    g_got = np.array([got.sharp.get(s, 0.0) for s in m.sources])
    assert np.max(np.abs(g_got - g_exact)) <= 1e-7 * np.max(np.abs(g_exact))
    # A = ∇F·b + ½ tr(H C): the Hessian part is ½ Σ H_ii σ² ; compare the curvature term at 1e-4
    curv_exact = exact.bias - sum(g_exact[i] / 0.1 * 0.01 * (i + 1) for i in range(len(pt)))
    curv_got = got.bias - sum(g_got[i] / 0.1 * 0.01 * (i + 1) for i in range(len(pt)))
    assert rel(curv_got, curv_exact) <= 1e-4
    assert got.value == f(*pt)
    assert wrapped(*pt) == f(*pt)  # numbers: plain call


@pytest.mark.parametrize("f,fq,pt", CASES)
def test_g19_full_hessian(f, fq, pt):
    """The whole numerical Hessian, off-diagonal terms included, entry by entry within 1e-4 of the largest entry of
    the exact Hessian (the propagated one, itself checked against sympy by G20); the gradient within 1e-7."""
    wrapped = ec.wrap(f)
    g, H = ec.sensitivities(wrapped, at=pt, hessian=True)
    g_exp, H_exp = ec.sensitivities(fq, at=pt, hessian=True)
    assert np.max(np.abs(g - g_exp)) <= 1e-7 * np.max(np.abs(g_exp))
    assert np.max(np.abs(H - H_exp)) <= 1e-4 * np.max(np.abs(H_exp))
    if len(pt) > 1:
        assert np.max(np.abs(H_exp - np.diag(np.diag(H_exp)))) > 0.1 * np.max(np.abs(H_exp))   # off-diagonal tested


def test_g19_given_derivatives_and_outputs():
    m = ec.Model(order=2)
    x, y = m.input(1.0, std=0.1, bias=0.0), m.input(2.0, std=0.2, bias=0.0)
    f = ec.wrap(lambda a, b: a * b, gradient=lambda a, b: [b, a], hessian=lambda a, b: [[0.0, 1.0], [1.0, 0.0]])
    assert f(x, y) == x * y
    g = ec.wrap(lambda a, b: (a + b, a * b), n_outputs=2)
    s, p = g(x, y)
    assert abs(s.gamma - (x + y).gamma) <= 1e-9 * s.gamma
    assert abs(p.bias - (x * y).bias) <= 1e-6 * p.gamma  # the Hessian enters A through ½ tr(H C)
    with pytest.raises(ec.InputError):
        ec.wrap(lambda a, b: a * b, hessian=lambda a, b: [[0.0, 1.0], [0.0, 0.0]])(x, y)


def test_g19_heterogeneous_scales_warn():
    m = ec.Model(order=2)
    xs = [m.input(v, std=0.1, bias=0.0) for v in (1.0, 2.0, 200.0)]
    f = ec.wrap(lambda a, b, c: math.sqrt(a * a + b * b + c * c))
    with pytest.warns(ec.NumericalDerivativeWarning):
        f(*xs)
    with pytest.raises(ec.NumericalDerivativeError):
        ec.wrap(lambda a, b, c: math.sqrt(a * a + b * b + c * c), strict=True)(*xs)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ec.wrap(lambda a, b, c: math.sqrt(a * a + b * b + c * c), check=False)(*xs)
        ec.wrap(lambda a, b, c: math.sqrt(a * a + b * b + c * c), step=[1e-4, 1e-4, 1e-2])(*xs)


def test_g19_first_order_no_hessian():
    calls = []

    def hess(a, b):
        calls.append(1)
        return np.zeros((2, 2))

    m = ec.Model(order=1)
    x, y = m.input(1.0, std=0.1), m.input(2.0, std=0.2)
    r = ec.wrap(lambda a, b: a * b, hessian=hess)(x, y)
    assert not calls and abs(r.gamma - (x * y).gamma) <= 1e-9 * r.gamma
