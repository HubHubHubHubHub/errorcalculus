"""The vectorised path of the arrays of complex quantities (holomorphic functions; +, -, * part by part): against the
element-by-element path (the scalar calculus), values bit for bit, sharps, biases and their terms by source to the last
bits, the same groups of an assumed zero bias, the same dependency; the calls it does not take."""
import math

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
