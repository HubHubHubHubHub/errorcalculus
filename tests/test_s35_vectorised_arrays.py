"""The vectorised path of the arrays of complex quantities (holomorphic functions; +, -, * part by part): against the
element-by-element path (the scalar calculus), values bit for bit, sharps, biases and their terms by source to the last
bits, the same groups of an assumed zero bias, the same dependency; the calls it does not take."""
import math
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _complex_array as CA


def both(f):
    CA.VECTORISED = True
    try:
        fast = f()
    finally:
        CA.VECTORISED = False
    try:
        slow = f()
    finally:
        CA.VECTORISED = True
    return fast, slow


def close_parts(R, S, rtol=1e-12):
    for p, q in ((R.real, S.real), (R.imag, S.imag)) if isinstance(R, ec.ComplexQuantityArray) else ((R, S),):
        assert p.shape == q.shape
        for i in range(p.size):
            a, b = p._element(i), q._element(i)
            assert a._v == b._v and math.copysign(1, a._v) == math.copysign(1, b._v)
            assert a._d == b._d and a._z == b._z
            assert a._s.keys() == b._s.keys()
            for k in a._s:
                assert a._s[k] == pytest.approx(b._s[k], rel=1e-14, abs=1e-300)
            if a._a is not None:
                assert a._a == pytest.approx(b._a, rel=rtol, abs=1e-300)
            for k in set(a._kappa or {}) | set(b._kappa or {}):
                assert (a._kappa or {}).get(k, 0.0) == pytest.approx((b._kappa or {}).get(k, 0.0), rel=rtol, abs=1e-300)


def model_and_arrays(order=2, bb=False, n=5, seed=0):
    rng = np.random.default_rng(seed)
    m = ec.Model(order=order, bias_breakdown=True) if bb else ec.Model(order=order)
    srcs = [m.input(0.0, std=0.1, **({} if order == 1 else {"bias": 0.02})) for _ in range(3)]
    A = ec.array([ec.complex_quantity(float(rng.uniform(-2, 2)) + sum(float(c) * s for c, s in
                                                                       zip(rng.normal(size=3), srcs)),
                                      float(rng.choice([-1, 1]) * rng.uniform(0.2, 1.5))
                                      + sum(float(c) * s for c, s in zip(rng.normal(size=3), srcs)))
                  for _ in range(n)])
    return m, srcs, A


@pytest.mark.parametrize("order,bb", [(2, False), (2, True), (1, False)])
@pytest.mark.parametrize("name", ["exp", "log", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh"])
def test_functions_vectorised_match_the_scalar_calculus(name, order, bb):
    m, srcs, A = model_and_arrays(order, bb, seed=hash(name) % 1000)
    fast, slow = both(lambda: getattr(np, name)(A))
    close_parts(fast, slow)


@pytest.mark.parametrize("order,bb", [(2, False), (2, True), (1, False)])
def test_arithmetic_vectorised_matches_the_scalar_calculus(order, bb):
    m, srcs, A = model_and_arrays(order, bb, seed=1)
    B = A * 0.5 + 1j
    q = m.input_array(np.linspace(0.5, 1.5, 5), std=0.1, **({} if order == 1 else {"bias": 0.01}))
    nc = np.array([1 + 2j, 0j, -1j, 2.0, 0.5 - 0.5j])
    for f in (lambda: A + B, lambda: A - B, lambda: A * B, lambda: B * A, lambda: A * (2 - 1j), lambda: 1j * A,
              lambda: A * nc, lambda: nc - A, lambda: q * 1j, lambda: q * nc, lambda: A * q, lambda: q - A,
              lambda: A + srcs[0], lambda: srcs[1] * A, lambda: A * np.array([0.0, 1.0, 2.0, -3.0, 0.5])):
        fast, slow = both(f)
        close_parts(fast, slow)


def test_a_zero_factor_gives_the_constant_zero_and_keeps_the_groups():
    m = ec.Model(order=2)
    a = m.input(1.0, std=0.1)                                   # no bias: an assumed zero bias
    q = ec.array([a + 1, a + 2])
    fast, slow = both(lambda: q * np.array([0j, 1j]))
    close_parts(fast, slow)
    assert not fast.real._element(0)._d and fast.real._element(0)._z == slow.real._element(0)._z
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(fast.real[0] * 0 + a - 1)                       # a dependent quantity at 0: still refused


def test_calls_the_vectorised_path_does_not_take():
    m = ec.Model(order=2)
    u = m.input_array([-1.0, 2.0], std=0.1, bias=0.0)
    on_axis = ec.complex_quantity(u, 0.0)                       # the rule of the real axis and of the cut
    assert CA._fast_function("log", on_axis) is None
    fast, slow = both(lambda: ec.log(on_axis))
    close_parts(fast, slow)
    pole = ec.complex_quantity(m.input_array([math.pi / 2, 1.0], std=0.1, bias=0.0), 1e-300)
    assert CA._fast_function("tan", pole) is None
    for f in (lambda: ec.tan(pole), lambda: ec.log(ec.complex_quantity(u * 0.0, 0.0))):
        CA.VECTORISED = True
        with pytest.raises((ec.DomainError, ec.NonDifferentiableError)):
            f()
    assert CA._fast_arith("mul", ec.array([u[0] + 1j]), [1j, 2.0]) is None     # a sequence: element by element
    assert CA._fast_function("exp", ec.complex_quantity(u, 1.0)) is not None


def test_overflow_goes_element_by_element():
    m = ec.Model(order=2)
    e = m.input(0.0, std=1.0)
    c, s = 4 * math.cos(math.pi / 16), 4 * math.sin(math.pi / 16)
    u0 = math.log(2.875e307)
    A = ec.array([ec.complex_quantity(u0 + c * e, math.pi / 8 + s * e), ec.complex_quantity(1 + e, 1 - e)])
    fast, slow = both(lambda: ec.exp(A))
    close_parts(fast, slow, rtol=4e-16)


# --- review of the vectorised path ----------------------------------------------------------------------------------

def _both(f):
    CA.VECTORISED = True
    try:
        fast = f()
    finally:
        CA.VECTORISED = False
    try:
        slow = f()
    finally:
        CA.VECTORISED = True
    return fast, slow


@pytest.mark.parametrize("std", [1e-8, 1e-9])
def test_a_cancelling_curvature_is_exact_in_the_vectorised_path(std):
    m = ec.Model(order=2)
    x = m.input(0.0, std=std, bias=0.0)
    Z = m.complex_input_array([1 + 1j, 2 - 1j], std=0.1, pseudo_variance=0)
    fast, slow = _both(lambda: np.exp(Z + x))
    for a, b in zip(np.ravel(fast.bias), np.ravel(slow.bias)):
        assert a.real == pytest.approx(b.real, rel=1e-13) and a.imag == pytest.approx(b.imag, rel=1e-13)


def test_squares_below_the_floats_in_the_vectorised_path():
    m = ec.Model(order=2)
    e = m.input(0.0, std=1e-170)
    Z = ec.array([ec.complex_quantity(300.0 + e, 1.0), ec.complex_quantity(300.0 + e, 2.0)])
    fast, slow = _both(lambda: np.exp(Z))
    assert np.all(np.ravel(slow.bias) != 0)
    for a, b in zip(np.ravel(fast.bias), np.ravel(slow.bias)):
        assert a.real == pytest.approx(b.real, rel=1e-13) and a.imag == pytest.approx(b.imag, rel=1e-13)


@pytest.mark.parametrize("c", [10 ** 400])
def test_numbers_refused_element_by_element_are_refused(c):
    m = ec.Model(order=2)
    Z = m.complex_input_array([1 + 1j, 2 - 1j], std=0.1, pseudo_variance=0)
    for f in (lambda: Z * c, lambda: Z + c, lambda: c - Z):
        with pytest.raises(ec.UnsupportedOperationError):
            f()


@pytest.mark.parametrize("c", [2 ** 70, Fraction(1, 3)])
def test_python_numbers_kept_as_objects_go_element_by_element_as_their_float(c):
    m = ec.Model(order=2)
    Z = m.complex_input_array([1 + 1j, 2 - 1j], std=0.1, pseudo_variance=0)
    for f in (lambda x: x * c, lambda x: x + c, lambda x: c - x):
        assert f(Z).values.tolist() == [complex(f(Z[i]).value) for i in range(2)]


def test_independent_inputs_take_the_element_path():
    m = ec.Model(order=2)
    Z = m.complex_input_array(np.full(300, 1 + 1j), std=0.1, pseudo_variance=0)
    assert CA._fast_function("exp", Z) is None and CA._fast_arith("mul", Z, Z) is None


def test_a_sharp_close_to_its_conjugate_part_is_recomputed():
    """x♯ ≈ y♯ on one source: Γ[U] − Γ[V] cancels; the bound of its error uses Sx² + Sy², not |Sx² − Sy²|."""
    import cmath
    m = ec.Model(order=2)
    e = m.input(0.0, std=1.0)
    w = cmath.exp(1j * math.pi / 4)
    fast, slow = _both(lambda: np.exp(ec.array([complex(0.25, math.pi / 2) + e * w])))
    assert fast.imag.bias[0] == pytest.approx(slow.imag.bias[0], rel=1e-13)


def test_zero_terms_are_not_recomputed(monkeypatch):
    """Circular inputs (no shared source, Γ[U] = Γ[V]): the exact zeros of the half curvature are not underflows."""
    calls = []
    real = CA._scaled_half
    monkeypatch.setattr(CA, "_scaled_half", lambda *a: calls.append(1) or real(*a))
    m = ec.Model(order=2)
    Z = m.complex_input_array(np.full(50, 1 + 1j), std=0.1, pseudo_variance=0)
    np.exp(Z)
    assert len(calls) < 5
