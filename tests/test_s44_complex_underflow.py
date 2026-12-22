"""Functions of a complex quantity whose derivatives leave the normal floats although their products with the sharps do
not (0.4.3). Oracles: rational arithmetic for log z, mpmath (300 bits) elsewhere, the sharps contracted exactly."""
import math
from fractions import Fraction as F

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _complex_array, _wide_complex

ENGINES = pytest.mark.parametrize("engine", ["scalar", "array"])


def _leaves(op, engine, z):
    if engine == "scalar":
        return [op(z)]
    q = op(ec.array([z, z]))
    return [q[0], q[1]]


def _close(got, terms, rel=2.0 ** -44):
    """got = Σ terms (Fractions or mpf) to ``rel`` of Σ |terms|, or to one step of the subnormal floats."""
    exact, size = sum(terms), sum(abs(t) for t in terms)
    assert abs(type(exact)(got) - exact) <= max(size * rel, type(exact)(2.0 ** -1073)), (got, float(exact))


@ENGINES
@pytest.mark.parametrize("u,v,a,b", [(3e200, 4e200, 1e150, 2e150), (-3e200, 4e200, 1e150, 2e150), (0., 5e200, 1e150, 0.),
                                     (5e200, -5e200, 1e150, 3e140), (2. ** 1000, 2. ** -1000, 2. ** 510, 2. ** 400),
                                     (2. ** -400, 2. ** 400, 0., 2. ** 300)])
def test_logarithm_far_from_the_origin(engine, u, v, a, b):
    U, V, A, B = map(F, (u, v, a, b))
    n = U * U + V * V
    f1, f2 = (U / n, -V / n), ((V * V - U * U) / n ** 2, 2 * U * V / n ** 2)
    m = ec.Model(order=2, bias_breakdown=True)
    z = ec.complex_quantity(m.input(u, std=a, bias=0., name="u"), m.input(v, std=b, bias=0., name="v"))
    for q in _leaves(ec.log, engine, z):
        for part, d, h in ((q.real, (f1[0], -f1[1]), f2[0]), (q.imag, (f1[1], f1[0]), f2[1])):
            _close(part.sharp.get("u", 0.), [d[0] * A])
            _close(part.sharp.get("v", 0.), [d[1] * B])
            _close(part.bias, [h * A * A / 2, -h * B * B / 2])
            terms = ec.contributions(part, kind="bias", by="source")
            _close(terms.get("u", 0.), [h * A * A / 2])
            _close(terms.get("v", 0.), [-h * B * B / 2])


def _functions(mp):
    def tanh(z):
        s = 1 / mp.cosh(z) ** 2
        return s, -2 * mp.tanh(z) * s

    def tan(z):
        s = 1 / mp.cos(z) ** 2
        return s, 2 * mp.tan(z) * s

    return {"exp": lambda z: (mp.exp(z), mp.exp(z)), "log": lambda z: (1 / z, -1 / z ** 2), "tan": tan, "tanh": tanh,
            "sqrt": lambda z: (1 / (2 * mp.sqrt(z)), -1 / (4 * z * mp.sqrt(z))),
            "sin": lambda z: (mp.cos(z), -mp.sin(z)), "cos": lambda z: (-mp.sin(z), -mp.cos(z)),
            "sinh": lambda z: (mp.cosh(z), mp.sinh(z)), "cosh": lambda z: (mp.sinh(z), mp.cosh(z))}


POINTS = {"exp": [(-800., 1.), (-720., -4.), (-2., 3e-310), (-1400., 2.)],
          "log": [(-1.33e-322, -1.54e-11), (1e155, -3e160), (1e300, 1e-20)],
          "sqrt": [(1.13e-16, 5e-324), (3e210, 4e210), (-1e250, 1e240), (1e300, -1e-300), (-1e300, 1e-300), (0., 1e220)],
          "tanh": [(-1.2e-322, -1.5707963509593417), (400., 1.), (-500., -2.), (0.5, 1e-315), (1e-310, 0.7), (1100., .3)],
          "tan": [(-1.5707964866815742, 5.4e-322), (1., 400.), (-2., -500.), (1e-315, 0.5), (0.7, 1e-310)],
          "sin": [(1e-200, 2e-200), (2., 1e-320), (0., 1e-310)], "cos": [(1e-200, 2e-200), (1e-320, 2.), (1e-310, 1e-310)],
          "sinh": [(1e-200, 2e-200), (1e-320, 2.)], "cosh": [(1e-200, 2e-200), (2., 1e-320)]}


@ENGINES
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name,u,v", [(n, *p) for n, ps in POINTS.items() for p in ps])
def test_each_function_where_a_derivative_underflows(engine, order, name, u, v):
    mp = pytest.importorskip("mpmath")
    with mp.workprec(300):
        f1, f2 = _functions(mp)[name](mp.mpc(u, v))
        _check(mp, engine, order, u, v, f1, f2, getattr(ec, name), 2.0 ** -44)


def _check(mp, engine, order, u, v, f1, f2, op, rel, scale=1.):
    for a, b, c, bu, bv in ((1e140, 0., 3e100, 0., 0.), (0., 2e130, 0., 0., 0.), (1e120, -2e120, 1e80, 1e200, -3e190)):
        a, b, c, bu, bv = (scale * x for x in (a, b, c, bu, bv))
        m = ec.Model(order=order, **({"bias_breakdown": True} if order == 2 else {}))
        s, t = (m.input(0., std=1., name=n, **({"bias": 0.} if order == 2 else {})) for n in "st")
        x, y = s * a + u, s * b + t * c + v
        if order == 2:
            e = m.input(0., std=0., bias=1., name="e")
            x, y = x + bu * e, y + bv * e
        for q in _leaves(op, engine, ec.complex_quantity(x, y)):
            for part, g in ((q.real, lambda w: w.real), (q.imag, lambda w: w.imag)):
                d1, d2, h, k = g(f1), g(1j * f1), g(f2), g(1j * f2)
                _close(part.sharp.get("s", 0.), [d1 * mp.mpf(a), d2 * mp.mpf(b)], rel)
                _close(part.sharp.get("t", 0.), [d2 * mp.mpf(c)], rel)
                if order == 2:
                    A, B, C_ = map(mp.mpf, (a, b, c))
                    curv = {"s": [h * A * A / 2, -h * B * B / 2, k * A * B], "t": [-h * C_ * C_ / 2]}
                    _close(part.bias, [d1 * mp.mpf(bu), d2 * mp.mpf(bv), *curv["s"], *curv["t"]], rel)
                    terms = ec.contributions(part, kind="bias", by="source")
                    for n in "st":
                        _close(terms.get(n, 0.), curv[n], rel)


@ENGINES
@pytest.mark.parametrize("u,v,c", [(1e-200, 2e-200, 1.7), (1e-212, -9e-213, 1.7 + 0.5j), (-3e-250, 1e-250, 2.5),
                                   (1e260, 7e259, .5), (3e200, -1e200, -1.3), (1e200, 1e-200, .5), (2e180, 1e180, 1e-3)])
def test_power_whose_value_or_derivatives_underflow(engine, u, v, c):
    # (1e-200 + 2e-200i)^1.7 is zero in floating point, its second derivative is of order 1e60
    mp = pytest.importorskip("mpmath")
    with mp.workprec(300):
        z, e = mp.mpc(u, v), mp.mpc(c)
        f = mp.exp(e * mp.log(z))
        _check(mp, engine, 2, u, v, e * f / z, e * (e - 1) * f / z ** 2, lambda q: q ** c, 2.0 ** -40,
               1e-100 if abs(u) < 1. else 1.)


@ENGINES
@pytest.mark.parametrize("u,v,c,s", [(1e60, 3e-263, 2.5, 1e50), (5., 3e-323, 100.5, 1e-3), (1e10, 1e-305, 4.5, 1e5),
                                     (1e200, 1e-150, 1.5, 1e180)])
def test_power_at_a_point_whose_argument_underflows(engine, u, v, c, s):
    # Im φ = |z|^c sin(cθ), θ = v/u subnormal or zero in floating point
    U, V, C_ = F(u), F(v), F(c)
    p = F(math.sqrt(u)) if c != int(c) else F(1)                          # u^c to 2^-50, enough for 2^-44
    p *= U ** int(c - 0.5)
    m = ec.Model(order=2)
    z = ec.complex_quantity(m.input(u, std=s, bias=0., name="x"), m.input(v, std=0., bias=0., name="y"))
    for q in _leaves(lambda w: w ** c, engine, z):
        _close(q.imag.value, [p * C_ * V / U])
        _close(q.imag.sharp["x"], [p * C_ * (C_ - 1) * V / U ** 2 * F(s)])
        _close(q.imag.bias, [p * C_ * (C_ - 1) * (C_ - 2) * V / U ** 3 * F(s) ** 2 / 2])


def test_an_element_does_not_depend_on_its_neighbours():
    m = ec.Model(order=2)
    pts = [.7 + .3j, 3e200 + 4e200j, -2. + 1j, 1.2 + 5e-324j]
    A = m.complex_input_array(pts, std=[.1, 1e150, .2, .3], pseudo_variance=[0.] * 4, bias=0.)
    B = ec.log(A)
    for i in range(4):
        q = ec.log(A[i])
        assert B[i] == q                                                  # value, sharps and bias, bit for bit
    alone = ec.log(A[::2])                                                # the vectorised path, without them
    assert np.array_equal(alone.values, B.values[::2]) and np.allclose(alone.bias, B.bias[::2], rtol=1e-13, atol=1e-18)


def test_circular_errors_keep_an_exact_zero():
    m = ec.Model(order=2)
    q = ec.log(m.complex_input(3e200 + 4e200j, std=1e150, pseudo_variance=0., bias=0.))
    assert q.bias == 0


def test_real_nominal_value_with_an_error_on_the_imaginary_part():
    m = ec.Model(order=2)
    z = ec.complex_quantity(m.input(1e200, std=1e150, bias=0., name="u"), m.input(0., std=3e150, bias=0., name="v"))
    q = ec.log(z)
    _close(q.real.bias, [-F(1e150) ** 2 / F(1e200) ** 2 / 2, F(3e150) ** 2 / F(1e200) ** 2 / 2])
    assert q.imag.bias == 0


def test_a_bias_beyond_the_floats_is_refused_and_a_finite_one_given():
    m = ec.Model(order=2)
    u, v = m.input(3e200, std=1e160, bias=0., name="u"), m.input(4e200, std=1., bias=0., name="v")
    q = ec.log(ec.complex_quantity(u, v))                            # the square of 1e160 overflows, the bias does not
    n = F(3e200) ** 2 + F(4e200) ** 2
    _close(q.real.bias, [(F(4e200) ** 2 - F(3e200) ** 2) / n ** 2 * F(1e160) ** 2 / 2])
    w = m.input(-700., std=1e308, bias=0., name="w")
    with pytest.raises(ec.NonFiniteError):
        ec.exp(ec.complex_quantity(w, m.input(1., std=0., bias=0., name="x")))


@pytest.mark.parametrize("name", list(POINTS))
def test_exact_zeros_are_not_underflows(name, monkeypatch):
    """The zeros given by a symmetry (on the axes, and on the diagonals for log) leave the ordinary path."""
    def refuse(*args):
        raise AssertionError("ordinary point treated as an underflow")

    monkeypatch.setattr(_wide_complex, "derivatives", refuse)
    m = ec.Model(order=2)
    pts = [0.7j, -1.3j, 1 + 1j, 1 - 1j, 0.4 - 2j]
    A = m.complex_input_array(pts, std=.1, pseudo_variance=[.001] * 5, bias=0.)
    q = _complex_array._fast_function(name, A)
    assert q is not None                                              # the vectorised path is kept
    f = getattr(ec, name)
    assert np.allclose(q.bias, [f(a).bias for a in A], rtol=1e-13, atol=1e-18)
    f(ec.complex_quantity(m.input(.5, std=.1, bias=0.), m.input(0., std=.2, bias=0.)))
    if name not in ("log", "sqrt"):
        f(ec.complex_quantity(m.input(0., std=.1, bias=0.), m.input(0., std=.2, bias=0.)))


def test_the_ordinary_result_is_kept_where_it_is_right():
    # an imaginary part of 1e-310 in the point: only the components that it governs change
    m = ec.Model(order=2)
    x, y = m.input(-2., std=.1, bias=0., name="x"), m.input(3e-310, std=.1, bias=0., name="y")
    z, w = ec.exp(ec.complex_quantity(x, y)), ec.exp(x)
    assert z.real.sharp["x"] == w.sharp["x"] and math.isclose(z.imag.sharp["y"], w.sharp["x"], rel_tol=1e-15)
