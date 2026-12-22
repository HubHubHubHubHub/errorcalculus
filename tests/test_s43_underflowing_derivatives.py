"""Derivatives that leave the normal floats although their products with the sharps do not (0.4.2).

The oracle takes the exact derivatives (rational where the function is, 60 digits of ``decimal`` elsewhere) and
contracts them exactly.
"""
import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec

F = Fraction
STEP = 2.0 ** -1073


def _close(got, exact, rel=2.0 ** -44):
    assert abs(F(float(got)) - exact) <= max(F(rel) * abs(exact), F(STEP)), (got, float(exact))


def _leaves(op, engine, *operands):
    if engine == "scalar":
        return [op(*operands)]
    arrays = [ec.array([o, o]) if isinstance(o, ec.Quantity) else np.array([o, o]) for o in operands]
    q = op(*arrays)
    return [q[0], q[1]]


def _rational(name, x):
    """(f', f'') at x > 0, the square root by an exact square."""
    if name == "log":
        return 1 / F(x), -1 / F(x) ** 2
    r = math.isqrt(int(x))
    assert r * r == int(x)
    return F(1, 2 * r), F(-1, 4 * r ** 3)


ENGINES = pytest.mark.parametrize("engine", ["scalar", "array"])
BB = pytest.mark.parametrize("bb", [False, True])


@ENGINES
@BB
def test_quotient_whose_second_derivative_underflows(engine, bb):
    # 2x/y^3 = 2^-1499 is zero in floating point
    m = ec.Model(order=2, bias_breakdown=bb)
    u = m.input(0., std=1., bias=0., name="u")
    s, y0, sy = 2.0 ** -20, 2.0 ** 500, 2.0 ** 450
    for q in _leaves(lambda a, b: a / b, engine, 1. + u * s, y0 + sy * u):
        exact = F(sy) ** 2 / F(y0) ** 3 - F(s) * F(sy) / F(y0) ** 2
        _close(q.bias, exact)
        assert F(sy) ** 2 / F(y0) ** 3 / abs(exact) > F(1, 10 ** 10)
        if bb:
            _close(ec.contributions(q, kind="bias")["u"], exact)


@ENGINES
@pytest.mark.parametrize("c,y0,sy,by", [(1., 2. ** 520, 2. ** 500, 0.), (-3., 1.3 * 2. ** 700, 1.7 * 2. ** 505, 2. ** 600),
                                        (2. ** -1060, 1.5, 2. ** 400, 2. ** 300), (2. ** 900, 2. ** 1010, 2. ** 510, 0.),
                                        (7. * 2. ** -1074, 3. * 2. ** -20, 2. ** 300, -2. ** 500)])
def test_number_over_quantity(engine, c, y0, sy, by):
    m = ec.Model(order=2, bias_breakdown=True)
    y = m.input(y0, std=sy, bias=by, name="y")
    d1, d2 = -F(c) / F(y0) ** 2, 2 * F(c) / F(y0) ** 3
    for q in _leaves(lambda b: c / b, engine, y):
        _close(q.sharp.get("y", 0.), d1 * F(sy))
        _close(q.bias, d1 * F(by) + d2 * F(sy) ** 2 / 2)
        _close(sum(ec.contributions(q, kind="bias").values()), d1 * F(by) + d2 * F(sy) ** 2 / 2, 2. ** -40)


@ENGINES
@pytest.mark.parametrize("name", ["log", "sqrt"])
@pytest.mark.parametrize("x,s", [(2. ** 600, 2. ** 500), (9. * 2. ** 1000, 2. ** 505), (2. ** 800, 1.1 * 2. ** 480)])
def test_logarithm_and_square_root_of_large_values(engine, name, x, s):
    d1, d2 = _rational(name, x)
    m = ec.Model(order=2, bias_breakdown=True)
    for q in _leaves(getattr(ec, name), engine, m.input(x, std=s, bias=0., name="x")):
        _close(q.sharp["x"], d1 * F(s))
        _close(q.bias, d2 * F(s) ** 2 / 2)
        _close(ec.contributions(q, kind="bias")["x"], d2 * F(s) ** 2 / 2)


@ENGINES
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name,x,s", [("exp", -800., 1e100), ("expm1", -745.2, 1e60), ("tanh", 380., 1e90),
                                      ("atan", 1e170, 1e100), ("asinh", 1e250, 1e150), ("acosh", 1e250, 1e150)])
def test_functions_whose_derivatives_vanish_at_large_arguments(engine, order, name, x, s):
    with localcontext() as ctx:
        ctx.prec = 60
        e = Decimal(x).exp() if x < 0 else (-2 * Decimal(x)).exp() if name == "tanh" else None
    # leading terms: the next ones are below 1e-300 of them (x^-2, exp(-2x)) or exact
    X = F(x)
    d1, d2 = {"exp": lambda: (F(e), F(e)), "expm1": lambda: (F(e), F(e)), "tanh": lambda: (4 * F(e), -8 * F(e)),
              "atan": lambda: (1 / X ** 2, -2 / X ** 3), "asinh": lambda: (1 / X, -1 / X ** 2),
              "acosh": lambda: (1 / X, -1 / X ** 2)}[name]()
    m = ec.Model(order=order)
    q0 = m.input(x, std=s, name="x", **({"bias": 0.} if order == 2 else {}))
    for q in _leaves(getattr(ec, name), engine, q0):
        _close(q.sharp["x"], d1 * F(s))
        if order == 2:
            _close(q.bias, d2 * F(s) ** 2 / 2)


@ENGINES
def test_hypot_and_atan2_far_from_the_origin(engine):
    m = ec.Model(order=2, bias_breakdown=True)
    a, b, s = 3. * 2. ** 600, 4. * 2. ** 600, 2. ** 505
    r = 5 * F(2) ** 600
    x, y = m.input(a, std=s, bias=0., name="x"), m.input(b, std=2. * s, bias=0., name="y")
    for q in _leaves(ec.atan2, engine, x, y):                     # first argument: the ordinate
        fxx, fyy = -2 * F(a) * F(b) / r ** 4, 2 * F(a) * F(b) / r ** 4
        _close(q.bias, (fxx * F(s) ** 2 + fyy * F(2. * s) ** 2) / 2)
        _close(ec.contributions(q, kind="bias")["x"], fxx * F(s) ** 2 / 2)
    x, y = m.input(2. ** 600, std=2. ** 10, bias=0., name="x2"), m.input(2. ** 90, std=2. ** 70, bias=0., name="y2")
    for q in _leaves(ec.hypot, engine, x, y):                     # (y/r)²/r = 2^-1620 with x♯ = 2^10; x²/r³ = 2^-600
        _close(q.bias, F(2) ** 140 / F(2) ** 600 / 2)


@ENGINES
def test_power_of_two_quantities(engine):
    m = ec.Model(order=2, bias_breakdown=True)
    x, y = m.input(2., std=0., bias=0., name="x"), m.input(-1060., std=2. ** 500, bias=0., name="y")
    with localcontext() as ctx:
        ctx.prec = 60
        l2 = F(Decimal(2).ln())
    f = F(1, 2 ** 1060)
    for op in (lambda a, b: a ** b, lambda a, b: 2. ** b):
        for q in _leaves(op, engine, x, y):
            _close(q.sharp["y"], f * l2 * F(2) ** 500)
            _close(q.bias, f * l2 ** 2 * F(2) ** 1000 / 2)


@ENGINES
@pytest.mark.parametrize("x,p", [(2. ** -270, 6), (1.3 * 2. ** -262, 6), (.5, 1200), (3. * 2. ** -400, 5), (2. ** 300, -2),
                                 (-1.7 * 2. ** -350, 5)])
def test_power_whose_intermediate_powers_are_subnormal_or_zero(engine, x, p):
    s, b = 2. ** 500, 2. ** 450
    d1, d2 = p * F(x) ** (p - 1), p * (p - 1) * F(x) ** (p - 2)
    m = ec.Model(order=2, bias_breakdown=True)
    for q in _leaves(lambda t: t ** p, engine, m.input(x, std=s, bias=b, name="x")):
        _close(q.sharp.get("x", 0.), d1 * F(s))
        _close(q.bias, d1 * F(b) + d2 * F(s) ** 2 / 2)


@pytest.mark.parametrize("k", [1, 3, 5, 2 ** 40 + 1])
def test_unary_half_of_an_odd_subnormal_derivative(k):
    # sin'' = -sin x = -x at a subnormal x: its half is not a float
    x = k * 2. ** -1074
    m = ec.Model(order=2, bias_breakdown=True)
    q = ec.sin(m.input(x, std=2. ** 500, bias=0., name="x"))
    exact = -F(x) * F(2) ** 1000 / 2
    assert q.bias == float(exact)
    assert ec.contributions(q, kind="bias")["x"] == float(exact)


@ENGINES
def test_exact_output_beyond_the_floats_is_refused_not_zero(engine):
    # f'' is subnormal; half of its product with the square of the two sharps exceeds the largest float
    m = ec.Model(order=2)
    x = m.input(.5, std=1.9 * 2. ** 1023, bias=0.) + m.input(0., std=1.9 * 2. ** 1023, bias=0.)
    with pytest.raises(ec.NonFiniteError):
        _leaves(lambda t: t ** 1045, engine, x)
    y = m.input(.5, std=2. ** 512, bias=0.)                       # the square of the sharp overflows, the bias does not
    for q in _leaves(lambda t: t ** 1077, engine, y):
        _close(q.bias, 1077 * 1076 * F(1, 2) ** 1075 * F(2) ** 1024 / 2)


@pytest.mark.parametrize("op,at", [(ec.sin, 0.), (ec.tanh, 0.), (ec.atan, 0.), (ec.exp, -690.), (ec.log, 1e140),
                                   (abs, 3.), (lambda t: 0. / t, 2.), (lambda t: t ** 3, 0.), (lambda t: t ** 2, 5e-324)])
def test_ordinary_derivatives_never_reach_the_wide_numbers(monkeypatch, op, at):
    from errorcalculus import _wide

    def unexpected(*args, **kwargs):
        pytest.fail("ordinary derivatives must not enter the recovery")
    monkeypatch.setattr(_wide, "derivatives", unexpected)
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(at, std=.1, bias=.2)
    op(x)
    op(ec.array([x, x]))


def test_other_elements_of_an_array_keep_their_bits():
    m = ec.Model(order=2, bias_breakdown=True)
    x = [m.input(v, std=s, bias=.3, name=f"x{i}") for i, (v, s) in enumerate([(2., .1), (2. ** 700, 2. ** 500), (.7, .2)])]
    q = ec.log(ec.array(x))
    r = ec.log(ec.array([x[0], x[0], x[2]]))
    for i in (0, 2):
        assert q[i].bias.hex() == r[i].bias.hex() and dict(q[i].sharp) == dict(r[i].sharp)
        assert ec.contributions(q[i], kind="bias") == ec.contributions(r[i], kind="bias")
    _close(q[1].bias, F(3, 10) / F(2) ** 700 - F(2) ** 1000 / F(2) ** 1400 / 2)


def test_wide_numbers_follow_the_floats_inside_their_range():
    from errorcalculus import _rules, _wide
    rng = np.random.default_rng(5)
    x, y = np.exp(rng.uniform(-40, 40, 500)), np.exp(rng.uniform(-40, 40, 500))
    for name in ("div", "atan2"):
        d1, d2 = _wide.derivatives(name, x, y)
        ref = {"div": _rules.div, "atan2": _rules.atan2}[name](x, y)[1:]
        for w, r in zip([*d1, *d2.values()], ref):
            np.testing.assert_allclose(w.value(), np.broadcast_to(r, x.shape), rtol=1e-14, atol=0.)
    for name in ("log", "sqrt", "atan", "asinh", "tanh", "exp"):
        t = np.minimum(x, 300.)
        d1, d2 = _wide.derivatives(name, t)
        with np.errstate(all="ignore"):
            ref = _rules.UNARY[name][0](t)[1:]
        for w, r in zip([d1[0], d2[0, 0]], ref):
            np.testing.assert_allclose(w.value(), r, rtol=1e-14, atol=0.)


@ENGINES
def test_cross_product_of_two_small_components(engine):
    # the only shared source is small in both sharps: its product must not be scaled by the large ones
    m = ec.Model(order=2, bias_breakdown=True)
    a, b, c = (m.input(0., std=1., bias=0., name=n) for n in "abc")
    x = 2. ** 1000 * a + 2. ** 460 * b
    y = 2. ** 505 + 2. ** 460 * b + 2. ** 1000 * c
    # the curvature in c is 0 here (nominal value 0 of x); fxy = -2^-1010
    for q in _leaves(lambda s, t: s / t, engine, x, y):
        _close(q.bias, -F(1, 2 ** 90))


@ENGINES
def test_bias_far_beyond_the_floats_is_refused(engine):
    m = ec.Model(order=2)
    x, y = m.input(2. ** -1000, std=2. ** 700, bias=0.), m.input(2., std=0., bias=0.)
    with pytest.raises(ec.NonFiniteError):
        _leaves(lambda s, t: s ** t, engine, x, y)


@ENGINES
@pytest.mark.parametrize("x,s,y", [(2. ** -300, 2. ** 300, 2. ** -840), (1e-100, 1e200, 1e-270)])
def test_hypot_of_lengths_of_very_different_sizes(engine, x, s, y):
    m = ec.Model(order=2)
    exact = F(y) ** 2 / F(x) ** 3 * F(s) ** 2 / 2                 # to 2^-1000 in relative terms
    for q in _leaves(lambda t: ec.hypot(t, y), engine, m.input(x, std=s, bias=0.)):
        _close(q.bias, exact)


@ENGINES
def test_power_with_a_tiny_exponent(engine):
    m = ec.Model(order=2)
    d2 = F(-1e-200) * (F(-1e-200) - 1) / F(1.2e60) ** 2            # x**p is 1 to 1e-198
    for q in _leaves(lambda t: t ** -1e-200, engine, m.input(1.2e60, std=1.2e59, bias=0.)):
        _close(q.bias, d2 * F(1.2e59) ** 2 / 2)


@ENGINES
@pytest.mark.parametrize("name", ["erf", "erfc"])
def test_error_function_without_a_ufunc(monkeypatch, engine, name):
    from errorcalculus import _rules
    monkeypatch.setattr(_rules, "_erf_np", np.vectorize(math.erf, otypes=[float]))
    monkeypatch.setattr(_rules, "_erfc_np", np.vectorize(math.erfc, otypes=[float]))
    m = ec.Model(order=2, bias_breakdown=True)
    with localcontext() as ctx:
        ctx.prec = 60
        g = F((-Decimal(900)).exp()) * F(2 / math.sqrt(math.pi))
    for q in _leaves(getattr(ec, name), engine, m.input(30., std=1e150, bias=0., name="x")):
        _close(abs(q.sharp["x"]), g * F(1e150), 1e-14)
        _close(abs(q.bias), 30 * g * F(1e150) ** 2, 1e-14)


@ENGINES
def test_subnormal_value_with_a_sharp_whose_square_overflows(engine):
    m = ec.Model(order=2)
    for q in _leaves(ec.sin, engine, m.input(5e-310, std=1e200, bias=0.)):
        _close(q.bias, -F(5e-310) * F(1e200) ** 2 / 2)


def test_underflowing_powers_of_a_large_array_are_vectorised(monkeypatch):
    from errorcalculus import _rules
    monkeypatch.setattr(_rules, "_scaled_power_derivative", lambda *a: pytest.fail("element by element"))
    m = ec.Model(order=1)
    q = 2. ** (ec.array([m.input(-1100., std=1e100)] * 3) - np.arange(3.))
    np.testing.assert_allclose(q.std, math.log(2.) * 1e100 * 2. ** -1000 * 2. ** (-100. - np.arange(3.)), rtol=1e-13)


@ENGINES
@pytest.mark.parametrize("p", [5e-324, 1.5e-323, 1e-320, 1e-310])
@pytest.mark.parametrize("order", [1, 2])
def test_power_with_a_subnormal_exponent(engine, p, order):
    x, s = .7e-10, 1e290 if order == 1 else 1e150
    m = ec.Model(order=order)
    for q in _leaves(lambda t: t ** p, engine, m.input(x, std=s, name="x", **({"bias": 0.} if order == 2 else {}))):
        _close(q.sharp["x"], F(p) / F(x) * F(s))                  # x**p is 1 to 1e-300


def test_powers_that_are_right_keep_their_bits_without_a_loop(monkeypatch):
    from errorcalculus import _rules
    monkeypatch.setattr(_rules, "_scaled_power_derivative", lambda *a: pytest.fail("element by element"))
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(1e-160, std=1e-165, bias=0., name="x")
    for q in [x ** 3, (ec.array([x] * 3) ** 3)[1]]:
        assert q.sharp == {} or abs(q.sharp["x"]) <= 2. ** -1074


@ENGINES
def test_no_new_warning_and_no_new_answer_where_a_derivative_is_infinite(engine):
    import warnings
    m = ec.Model(order=2, bias_breakdown=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, y = m.input(2., std=1e160, bias=0.), m.input(3., std=1., bias=0.)
        q = ec.array([x, y]) ** np.array([1., 2.])
        assert q.bias.tolist() == [0., 1.]
        warnings.simplefilter("ignore")
        with pytest.raises(ec.NonFiniteError):                    # f·log b overflows, as in 0.4.1
            _leaves(lambda t: 1e306 ** t, engine, m.input(1., std=1e-3, bias=0.))


@ENGINES
def test_breakdown_term_at_the_largest_float_is_not_refused(engine):
    # the term of a is the largest float in the ordinary arithmetic; its exact value rounds just beyond
    h = float.fromhex
    m = ec.Model(order=2, bias_breakdown=True)
    a, b = m.input(0., std=1., bias=0., name="a"), m.input(0., std=1., bias=0., name="b")
    x = 2. ** -1074 + h("-0x1.b4a456321ab75p+514") * a + h("0x1.86d47dcd51c56p+516") * b
    y = h("0x1.bf54b96ea767ap+0") + h("0x1.ca48195026a02p+510") * a + 2. ** 509 * b
    for q in _leaves(lambda s, t: s / t, engine, x, y):
        assert math.isclose(ec.contributions(q, kind="bias")["a"], 1.7976931348623157e308, rel_tol=1e-13)
    # the other elements of the array are judged on their own scale
    q = (ec.array([1. + 0. * a, x]) / ec.array([2. ** 600 + 2. ** 394 * a, y]))[0]
    assert ec.contributions(q, kind="bias") == {"a": 2. ** -1012}


@ENGINES
def test_smallest_float_is_not_left_at_zero(engine):
    m = ec.Model(order=1)
    for q in _leaves(lambda t: t ** 502, engine, m.input(0.22445942807224398, std=0.1233084782264899, name="x")):
        assert dict(q.sharp) == {"x": 5e-324}


def test_exact_cancellation_keeps_its_zero():
    # the ordinary scalar arithmetic gives the exact 0 here (the array sums its squares in another order)
    h = float.fromhex
    m = ec.Model(order=2)
    x = m.input(2. ** 505, std=0., bias=h("0x1.ea3c80001c775p+493"))
    for c in ("0x1.95p-24", "0x1.f5p-6", "0x1.07p-24"):
        x = x + 2. ** 505 * h(c) * m.input(0., std=1., bias=0.)
    assert ec.log(x).bias == 0.


def test_power_of_an_element_does_not_depend_on_its_neighbours():
    m = ec.Model(order=2, bias_breakdown=True)
    x, y = m.input(1., std=1e-170, bias=0.), m.input(1e40, std=0., bias=0.)      # log x is an exact zero
    v, d = m.input(2. ** -600, std=1., bias=0.), m.input(2., std=0., bias=0.)
    alone, beside = (ec.array([x]) ** ec.array([y]))[0], (ec.array([x, v]) ** ec.array([y, d]))[0]
    assert alone.bias == beside.bias == (x ** y).bias


def test_scalar_element_and_neighbours_are_told_apart_alike():
    m = ec.Model(order=2, bias_breakdown=True)
    far = m.input(1., std=1., bias=0.)
    y, c = m.input(2. ** -200 * (2 - 2. ** -52), std=2. ** -540, bias=0.), 2. ** -200 * (2 - 2. ** -51)
    assert ec.atan2(y, c).bias == ec.atan2(ec.array([y, far]), np.array([c, 2. ** 600]))[0].bias
    e = m.input(.9, std=2. ** -540, bias=0.)
    b = 2. ** 1000
    results = [(b ** e), (b ** ec.array([e]))[0], (np.array([b, 2.]) ** ec.array([e, far - 1100.]))[0],
               (m.input(b, std=0., bias=0.) ** e)]
    assert len({q.bias for q in results}) == 1


def test_detection_is_implied_by_its_first_comparison():
    """The one comparison of the ordinary case never hides an element that the full test would retain."""
    from errorcalculus import _rules
    rng = np.random.default_rng(43)
    x = rng.choice([-1., 1.], 200000) * np.ldexp(rng.uniform(1, 2, 200000), rng.integers(-1074, 1024, 200000))
    y = rng.choice([-1., 1.], 200000) * np.ldexp(rng.uniform(1, 2, 200000), rng.integers(-1074, 1024, 200000))
    with np.errstate(all="ignore"):
        d = _rules.div(x, y)
        finite = np.isfinite(d[0]) & np.isfinite(d[1]) & np.isfinite(d[2]) & np.isfinite(d[4]) & np.isfinite(d[5])
        tiny = 2. ** -1022
        lost = (np.abs(d[1]) < tiny) | (np.abs(d[4]) < tiny) | (np.abs(d[0]) < tiny) | (np.abs(d[2]) < tiny) \
            | (np.abs(d[5]) < tiny)
        seen = _rules.small_binary("div", x, y, *d)
    assert np.all(seen[finite & lost])
