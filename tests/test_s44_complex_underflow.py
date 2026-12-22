"""Functions of a complex quantity whose derivatives leave the normal floats although their products with the sharps do
not (0.5.0). Oracles: rational arithmetic for log z, mpmath (300 bits) elsewhere, the sharps contracted exactly."""
import math
from fractions import Fraction as F

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _complex, _complex_array, _wide_complex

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
@pytest.mark.parametrize("u,v,c", [(1e-200, 2e-200, 1.7), (1e-207, 2e-207, 1.5), (1e-212, -9e-213, 1.7 + 0.5j), (-3e-250, 1e-250, 2.5),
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


@ENGINES
@pytest.mark.parametrize("u,v,k,s", [(1e-170, 2e-170, 3, 1e120), (1e-170, 2e-170, 4, 1e120), (1e-161, 2e-161, 4, 1e100),
                                     (3e-150, -1e-150, 7, 1e150), (1e200, -2e200, -3, 1e220), (4e160, 1e160, -1, 1e200),
                                     (0., 1e-170, 5, 1e150), (1.5, 1e-310, 5, 1e130), (7e-300, 7e-300, 6, 1e150),
                                     (1.5, 5e-324, 20, .1), (1000., 5e-324, 9, .1), (1e-100, 1e-250, 3, 1e-20),
                                     (-2.952562984642752e-293, 1.4277539569967584e-43, -1, 1e-85)])
def test_integer_powers_whose_intermediate_powers_underflow(engine, u, v, k, s):
    def power(n):
        a, b = (F(u), F(v)) if n >= 0 else (F(u) / (F(u) ** 2 + F(v) ** 2), -F(v) / (F(u) ** 2 + F(v) ** 2))
        p = F(1), F(0)
        for _ in range(abs(n)):
            p = p[0] * a - p[1] * b, p[0] * b + p[1] * a
        return p

    f1, f2 = [k * t for t in power(k - 1)], [k * (k - 1) * t for t in power(k - 2)]
    m = ec.Model(order=2, bias_breakdown=True)
    S, T, B = F(s), F(3 * s), F(s) / 2
    z = ec.complex_quantity(m.input(u, std=s, bias=s / 2, name="x"), m.input(v, std=3 * s, bias=0., name="y"))
    for q in _leaves(lambda w: w ** k, engine, z):
        for part, a, b, h in ((q.real, f1[0], -f1[1], f2[0]), (q.imag, f1[1], f1[0], f2[1])):
            _close(part.sharp.get("x", 0.), [a * S])
            _close(part.sharp.get("y", 0.), [b * T])
            _close(part.bias, [a * B, h * S * S / 2, -h * T * T / 2])


@pytest.mark.parametrize("z,k", [(.5 + .1j, 2 ** 60), (.5 + .1j, 10 ** 18), (.5 + .1j, 2 ** 1000), (2 + 1j, -2 ** 60),
                                 (.5 + .1j, 10 ** 6), (.999 + .001j, 10 ** 9)])
def test_huge_integer_exponents(z, k):
    m = ec.Model(order=2, bias_breakdown=True)
    for q in _leaves(lambda w: w ** k, "scalar", m.complex_input(z, std=.1, pseudo_variance=0., bias=1.)):
        assert q.value == 0 and q.bias == 0 and not q.real.sharp and not q.imag.sharp


def test_symmetric_integer_powers_stay_ordinary(monkeypatch):
    monkeypatch.setattr(_wide_complex, "integer_power_derivatives", lambda *a: 1 / 0)
    m = ec.Model(order=2)
    for z in (1j, -2j, 1 + 1j, 3 - 3j, .5 + 2j):
        for k in (3, 4, 5, -1, -2, -4):
            m.complex_input(z, std=.1, pseudo_variance=0., bias=0.) ** k


@ENGINES
@pytest.mark.parametrize("name,u,v", [("tanh", 710., .3), ("tan", -.7, -720.), ("exp", -1400., 2.)])
def test_derivatives_far_below_the_smallest_float(engine, name, u, v):
    mp = pytest.importorskip("mpmath")
    with mp.workprec(300):
        f1, f2 = _functions(mp)[name](mp.mpc(u, v))
        assert abs(f1) < mp.mpf(2) ** -1500
        assert abs(f2) * mp.mpf(10) ** 480 > mp.mpf(2) ** -1000          # the bias is an ordinary float
        _check(mp, engine, 2, u, v, f1, f2, getattr(ec, name), 2.0 ** -44, 1e100)


def test_power_far_below_the_smallest_float():
    mp = pytest.importorskip("mpmath")                                   # |z|^4.5 = 1e-1348, φ″ = 1e-748
    with mp.workprec(300):
        z = mp.mpc(1e-300, 2e-300)
        d2 = 4.5 * 3.5 * mp.exp(2.5 * mp.log(z))
        m = ec.Model(order=2)
        q = ec.complex_quantity(m.input(1e-300, std=1e250, bias=0., name="x"), 2e-300) ** 4.5
        _close(q.real.bias, [d2.real * mp.mpf(1e250) ** 2 / 2], 2. ** -40)
        assert q.real.bias != 0


@ENGINES
def test_curved_inputs_with_declared_and_assumed_biases(engine):
    """The breakdown sums to the bias, group by group, and the groups of an assumed zero bias are kept."""
    m = ec.Model(order=2, bias_breakdown=True)
    a, b = m.input(1., std=.1, bias=.3, name="a"), m.input(2., std=.2, bias=-.7, name="b")
    c = m.input(1., std=.1, name="c")
    x, y = 3e200 * a * a, 4e200 * a * b * c
    A, B, one = F(.1), F(.2), F(1)
    # jets: x = 3e200 a², y = 4e200 a b c at (1, 2, 1)
    sx, sy = {"a": 2 * F(3e200) * A}, {"a": 2 * F(4e200) * A, "b": F(4e200) * B, "c": 2 * F(4e200) * A}
    lx = {"a": 2 * F(3e200) * F(.3)}
    ly = {"a": 2 * F(4e200) * F(.3), "b": F(4e200) * F(-.7)}
    U, V = F(x.value), F(y.value)
    n = U * U + V * V
    f1, f2 = (U / n, -V / n), ((V * V - U * U) / n ** 2, 2 * U * V / n ** 2)
    for q in _leaves(ec.log, engine, ec.complex_quantity(x, y)):
        for part, d, e, h, k in ((q.real, f1[0], -f1[1], f2[0], -f2[1]), (q.imag, f1[1], f1[0], f2[1], f2[0])):
            assert part.summary().assumed_zero_bias == ("c",)
            terms = ec.contributions(part, kind="bias")
            for s in "abc":
                X, Y = sx.get(s, 0 * one), sy.get(s, 0 * one)
                _close(terms.get(s + ":bias", 0.), [d * lx.get(s, 0 * one), e * ly.get(s, 0 * one)], 2. ** -40)
                curved = 3 * F(1e200) * A * A if s == "a" else 0 * one                    # half of x'' Γ[a]
                _close(terms.get(s, 0.), [d * curved, h * (X * X - Y * Y) / 2, k * X * Y], 2. ** -40)


def test_right_outputs_keep_their_bits():
    settle = _wide_complex._settle
    exact = [(3, 0), (1, -60)]                                            # 3 + 2^-60
    near = math.nextafter(3., 4.)
    assert settle(near, exact) == near and settle(None, exact) == 3. and settle(3. + 2. ** -40, exact) == 3.
    assert settle(0., [(1, -1074)]) == 5e-324 and settle(1e-323, [(1, -1074)]) == 1e-323       # a zero is replaced
    assert math.copysign(1., settle(-0., [(1, 5), (-1, 5)])) == -1.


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


def test_power_with_a_large_imaginary_exponent():
    # φ/z² is subnormal, and c(c − 1) of order 1e22 brings φ″ back above 2^-1000
    mp = pytest.importorskip("mpmath")
    x, y, c, s = 1.2524944456942247e23, 482030695534200.2, 165619606654.6965j, 1e150
    with mp.workprec(300):
        z, e = mp.mpc(x, y), mp.mpc(c)
        d2 = e * (e - 1) * mp.exp(e * mp.log(z)) / z ** 2
        m = ec.Model(order=2)
        b = (ec.complex_quantity(m.input(x, std=s, bias=0., name="x"), y) ** c).bias
        exact = d2 * mp.mpf(s) ** 2 / 2
        assert abs(mp.mpc(b) - exact) < 0.01 * abs(exact)                 # |c log z| = 9e12 ulps: 0.2%


def test_power_on_the_negative_axis_with_a_tiny_exponent():
    # z^c = |z|^c (cos πc + i sin πc): Im φ′, Im φ″ are πc times the real parts, and not 0 by symmetry
    m = ec.Model(order=2)
    q = ec.complex_quantity(m.input(-1e70, std=1e150, bias=0., name="x"), 0.) ** 1e-100
    _close(q.real.bias, [-F(1e-100) * F(1e150) ** 2 / F(1e70) ** 2 / 2])
    _close(q.imag.bias, [-F(math.pi) * F(1e-100) ** 2 * F(1e150) ** 2 / F(1e70) ** 2 / 2])
    q = ec.complex_quantity(m.input(-1e87, std=6.5e112, bias=0., name="y"), 0.) ** -5e-127
    _close(q.imag.sharp["y"], [F(math.pi) * F(5e-127) ** 2 * F(6.5e112) / F(-1e87)])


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
    q = ec.complex_quantity(x, y)
    z, d = ec.exp(q), _complex._derivs("exp", q.value)[1]                # the derivative that the ordinary calculus uses
    assert z.real.sharp["x"] == d.real * x.sharp["x"] and z.imag.sharp["y"] == d.real * y.sharp["y"]
