"""G73: wrap with a complex output and with an array argument gives what the engine gives for the same function, and is
unchanged without these options."""

import math

import numpy as np
import pytest

import errorcalculus as ec

COV = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, -0.02], [0.0, -0.02, 0.01]])
AT = [0.3, -0.7, 1.1]


def inputs(order=2, **kw):
    m = ec.Model(order=order, **kw)
    return m, m.correlated(AT, cov=COV, bias=[0.01, 0.0, -0.02] if order == 2 else None)


def same(p, q, rtol):
    assert abs(p.value - q.value) <= 1e-15 * max(1, abs(q.value))
    keys = set(p.sharp) | set(q.sharp)
    size = max(abs(v) for v in q.sharp.values())
    assert all(abs(p.sharp.get(k, 0.0) - q.sharp.get(k, 0.0)) <= rtol * size for k in keys)
    if p.model.order == 2:
        assert abs(p.bias - q.bias) <= 100 * rtol * (abs(q.bias) + q.gamma)


Q = np.array([1.0, 2.0, -0.5])


def F(x, y, z):
    return np.exp(1j * (Q[0] * x + Q[1] * y + Q[2] * z)) * z


def dF(x, y, z):
    e = np.exp(1j * (Q[0] * x + Q[1] * y + Q[2] * z))
    return 1j * Q * e * z + e * np.array([0, 0, 1.0])


def d2F(x, y, z):
    e = np.exp(1j * (Q[0] * x + Q[1] * y + Q[2] * z))
    u = np.array([0, 0, 1.0])
    return -np.outer(Q, Q) * e * z + 1j * e * (np.outer(Q, u) + np.outer(u, Q))


def engine(x, y, z):
    p = Q[0] * x + Q[1] * y + Q[2] * z
    return ec.complex_quantity(ec.cos(p) * z, ec.sin(p) * z)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("given", ["both", "gradient", "none"])
@pytest.mark.parametrize("array_input", [False, True])
def test_complex_output(order, given, array_input):
    m, xs = inputs(order)
    f, g, h = F, dF, d2F
    if array_input:
        f, g, h = (lambda v: F(*v)), (lambda v: dF(*v)), (lambda v: d2F(*v))
    kw = {"both": dict(gradient=g, hessian=h), "gradient": dict(gradient=g), "none": {}}[given]
    w = ec.wrap(f, complex_output=True, array_input=array_input, **kw)
    r = w(ec.array(xs)) if array_input else w(*xs)
    e = engine(*xs)
    assert type(r) is ec.ComplexQuantity
    rtol = {"both": 1e-13, "gradient": 1e-13, "none": 1e-8}[given]
    if given == "both" or order == 1:
        same(r.real, e.real, rtol)
        same(r.imag, e.imag, rtol)
    else:
        same(r.real, e.real, 1e-6)
        same(r.imag, e.imag, 1e-6)
    assert abs(r.pseudo_gamma - e.pseudo_gamma) <= 1e-7 * e.hermitian_gamma


def test_complex_output_of_a_real_value_and_of_several_outputs():
    m, xs = inputs()
    r = ec.wrap(lambda x, y, z: x, gradient=lambda x, y, z: [1, 0, 0], hessian=lambda x, y, z: np.zeros((3, 3)),
                complex_output=True)(*xs)
    assert type(r) is ec.ComplexQuantity and r.imag.value == 0 and not r.imag.sharp and r.real.sharp == xs[0].sharp
    p, q = ec.wrap(lambda x, y, z: (F(x, y, z), x * 1j), gradient=lambda x, y, z: [dF(x, y, z), [1j, 0, 0]],
                   hessian=lambda x, y, z: [d2F(x, y, z), np.zeros((3, 3))], n_outputs=2, complex_output=True)(*xs)
    same(p.real, engine(*xs).real, 1e-13)
    assert q.imag.sharp == xs[0].sharp and not q.real.sharp


def test_complex_is_still_refused_without_the_option():
    m, xs = inputs()
    with pytest.raises(ec.InputError):
        ec.wrap(F)(*xs)
    with pytest.raises(ec.InputError):
        ec.wrap(lambda x, y, z: x, gradient=dF)(*xs)
    with pytest.raises(ec.InputError):
        ec.wrap(lambda x, y, z: x, gradient=lambda x, y, z: [1, 0, 0], hessian=d2F)(*xs)
    z = m.complex_input(1 + 1j, std=0.1, pseudo_variance=0.0, bias=0.0)
    with pytest.raises(ec.UnsupportedOperationError):          # complex inputs are not taken, with or without it
        ec.wrap(lambda x: x, complex_output=True)(z)
    with pytest.raises(ec.UnsupportedOperationError):
        ec.wrap(lambda x: x.sum(), complex_output=True, array_input=True)(ec.array([z, z]))
    with pytest.raises(ec.UnsupportedOperationError):
        ec.wrap(lambda x: x.sum(), complex_output=True, array_input=True)([z, 1.0])


def test_complex_output_forgotten_or_misshapen():
    m, xs = inputs()
    for f in (lambda *x: None, lambda *x: [1j], lambda *x: "1", lambda *x: [1j, 2j]):
        with pytest.raises(ec.InputError):
            ec.wrap(f, complex_output=True)(*xs)


def test_complex_output_of_a_certified_model_is_refused():
    m = ec.Model(order=1, certified=True)
    x = m.input(1.0, std=0.5)
    with pytest.raises(ec.UncertifiedError):
        ec.wrap(lambda t: 1j * t, gradient=lambda t: [1j], complex_output=True)(x)


def test_numbers_call_the_function():
    assert ec.wrap(F, complex_output=True)(*AT) == F(*AT)
    v = np.array(AT)
    w = ec.wrap(lambda x: np.sum(x), array_input=True)
    assert w(v) == w(AT) == w(np.array(AT, dtype=object)) == v.sum()
    seen = []
    w = ec.wrap(lambda x: (seen.append(x), float((x + x)[1]))[1], gradient=lambda x: [0, 2.0, 0],
                hessian=lambda x: np.zeros((3, 3)), array_input=True)
    m, xs = inputs()
    assert w(AT) == w(tuple(AT)) == w([1, -0.7, 2]) == w(xs).value == -1.4     # a list is an array for the function
    assert all(type(x) is np.ndarray and x.dtype == float for x in seen)
    c = ec.compare_methods(lambda *a: w(list(a)), xs, methods=("calculus", "sigma_points"), vectorized=False)
    assert c.results["sigma_points"].variance == pytest.approx(c.results["calculus"].variance, rel=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_array_input(order):
    m, xs = inputs(order)
    seen = []

    def f(v):
        seen.append(v)
        return v[0] * v[1] + v[2] ** 2

    g = lambda v: np.array([v[1], v[0], 2 * v[2]])                                                         # noqa: E731
    h = lambda v: np.array([[0, 1, 0], [1, 0, 0], [0, 0, 2.0]])                                            # noqa: E731
    by_name = ec.wrap(lambda a, b, c: a * b + c ** 2, gradient=lambda a, b, c: g([a, b, c]),
                      hessian=lambda a, b, c: h(None))(*xs)
    for arg in (ec.array(xs), xs, tuple(xs)):
        r = ec.wrap(f, gradient=g, hessian=h, array_input=True)(arg)
        assert (r.value, dict(r.sharp)) == (by_name.value, dict(by_name.sharp))
        assert order == 1 or r.bias == by_name.bias
    assert all(isinstance(v, np.ndarray) and v.shape == (3,) and v.dtype == float for v in seen)
    same(ec.wrap(f, array_input=True)(ec.array(xs)), by_name, 1e-6)           # numerical derivatives
    a, b = ec.wrap(lambda v: v[:2], gradient=lambda v: np.eye(3)[:2], hessian=lambda v: np.zeros((2, 3, 3)),
                   n_outputs=2, array_input=True)(ec.array(xs))
    assert a.sharp == xs[0].sharp and b.sharp == xs[1].sharp
    mixed = ec.wrap(f, gradient=g, hessian=h, array_input=True)([xs[0], -0.7, xs[2]])     # a number among them
    assert mixed.value == by_name.value and mixed.gamma < by_name.gamma + 1


def test_a_function_that_writes_in_its_argument():
    m, xs = inputs()

    def f(v):
        v *= 2
        return v.sum()

    r = ec.wrap(f, gradient=lambda v: np.full(3, 2.0), hessian=lambda v: np.zeros((3, 3)), array_input=True)(ec.array(xs))
    assert r.value == 2 * sum(AT) or math.isclose(r.value, 2 * sum(AT), rel_tol=1e-15)
    s = 2 * (xs[0] + xs[1] + xs[2])
    same(ec.wrap(f, array_input=True)(ec.array(xs)), s, 1e-6)


def test_array_input_refusals():
    m, xs = inputs()
    w = ec.wrap(lambda v: v.sum(), array_input=True)
    v = ec.array(xs)
    for call in (lambda: w(xs[0]), lambda: w(v, v), lambda: w(v.reshape(3, 1)), lambda: w([[xs[0]]]), lambda: w([v, xs[0]]),
                 lambda: w(iter(xs)), lambda: w(3.0), lambda: w([[xs[0], 1.0], [2.0, 3.0]])):
        with pytest.raises((ec.InputError, ec.UnsupportedOperationError)):
            call()
    with pytest.raises(ec.UnsupportedOperationError, match="array_input"):
        ec.wrap(lambda v: v.sum())(v)
    other = ec.Model(order=2).input(1.0, std=0.1)
    with pytest.raises(ec.ModelMismatchError):
        w([xs[0], other])


def test_array_input_certified():
    m = ec.Model(order=2, certified=True)
    v = m.input_array([0.5, 0.25], std=0.5, bias=0.0)
    r = ec.wrap(lambda x: x[0] * x[1], gradient=lambda x: x[::-1], hessian=lambda x: [[0.0, 1.0], [1.0, 0.0]],
                array_input=True)(v)
    e = v[0] * v[1]
    assert (r.value, dict(r.sharp), r.bias) == (e.value, dict(e.sharp), e.bias)


def test_array_input_in_sensitivities_and_compare():
    f = ec.wrap(lambda v: v[0] * v[1], gradient=lambda v: v[::-1], hessian=lambda v: [[0.0, 1.0], [1.0, 0.0]],
                array_input=True)
    g, h = ec.sensitivities(lambda a, b: f([a, b]), at=[2.0, 3.0], hessian=True)
    assert g.tolist() == [3.0, 2.0] and h.tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_complex_output_in_compare_methods():
    m, xs = inputs()
    w = ec.wrap(F, gradient=dF, hessian=d2F, complex_output=True)
    c = ec.compare_methods(w, xs, methods=("calculus", "sigma_points"), scale=1e-6, complex_output=True)
    a, b = c.results["calculus"], c.results["sigma_points"]
    assert abs(a.bias - b.bias) <= 1e-3 * abs(a.bias)
    assert np.allclose(a.real_cov, b.real_cov, rtol=1e-3, atol=1e-12)


@pytest.mark.parametrize("complex_output", [False, True])
@pytest.mark.parametrize("k, first, second", [(None, "(2,)", "(2, 2)"), (1, "(2,)", "(2, 2)"), (3, "(3, 2)", "(3, 2, 2)")])
def test_the_errors_name_one_shape_which_is_accepted(complex_output, k, first, second):
    """A gradient or a Hessian of a wrong shape: (n,) and (n, n) for one output, (k, n) and (k, n, n) for k."""
    x = ec.Model(order=2).input_array([1.0, 2.0], std=0.1, bias=0.0)

    def call(**derivatives):
        f = (lambda v: v[0]) if k is None else (lambda v: np.full(k, v[0]))
        return ec.wrap(f, array_input=True, complex_output=complex_output, n_outputs=k, **derivatives)(x)

    good = {"gradient": lambda v: np.zeros(eval(first)), "hessian": lambda v: np.zeros(eval(second))}
    for name, shape in (("gradient", first), ("hessian", second)):
        with pytest.raises(ec.InputError) as e:
            call(**{**good, name: lambda v: np.zeros((5, 2, 2))})
        assert str(e.value) == f"{name} must return an array of shape {shape}"
    q = call(**good)
    assert all(p.bias == 0.0 for p in (q if k else [q]))
