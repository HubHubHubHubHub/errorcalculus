"""G80: the steps of the numerical derivatives of ``wrap`` for an argument smaller than 1. The standard deviation and the
bias are those of the closed form (1 %), or a warning is given; the results and the calls are unchanged for arguments of
modulus 1 and above and with ``step=``. The rule is in the docstring of ``two_scales``."""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import errorcalculus as ec

EPS = float(np.finfo(float).eps)
P1, P2 = EPS ** (1 / 3), EPS ** 0.25


def approx(value, rel):
    """Without the absolute tolerance of pytest (1e-12): the biases here are often smaller."""
    return pytest.approx(value, rel=rel, abs=0.0)


def silent(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()


def warned(fn):
    """(result, messages of the NumericalDerivativeWarning)."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = fn()
    return r, [str(w.message) for w in rec if w.category is ec.NumericalDerivativeWarning]


def sech2(u):
    return 1 / math.cosh(u) ** 2


# name: F(u), F'(u), F''(u); the functions tested are F(x/L)
SHAPES = {
    "tanh": (math.tanh, sech2, lambda u: -2 * math.tanh(u) * sech2(u)),
    "Langmuir": (lambda u: u / (1 + u), lambda u: (1 + u) ** -2, lambda u: -2 * (1 + u) ** -3),
    "decay": (lambda u: math.exp(-u), lambda u: -math.exp(-u), lambda u: math.exp(-u)),
    "peak": (lambda u: math.exp(-u * u), lambda u: -2 * u * math.exp(-u * u), lambda u: (4 * u * u - 2) * math.exp(-u * u)),
    "line": (lambda u: 1 / (1 + u * u), lambda u: -2 * u / (1 + u * u) ** 2, lambda u: (6 * u * u - 2) / (1 + u * u) ** 3),
    "log": (math.log, lambda u: 1 / u, lambda u: -1 / u ** 2),
    "sqrt": (math.sqrt, lambda u: 0.5 / math.sqrt(u), lambda u: -0.25 * u ** -1.5),
    "inverse cube": (lambda u: u ** -3, lambda u: -3 * u ** -4, lambda u: 12 * u ** -5),
    "Lennard-Jones": (lambda u: 4 * (u ** -12 - u ** -6), lambda u: 4 * (6 * u ** -7 - 12 * u ** -13),
                      lambda u: 4 * (156 * u ** -14 - 42 * u ** -8)),
}


def one(f, x, sd, order=2, **kw):
    m = ec.Model(order=order)
    return ec.wrap(f, **kw)(m.input(x, std=sd, **({"bias": 0.0} if order == 2 else {})))


def recorded(f, seen):
    def g(*x):
        seen.append(x)
        return f(*x)
    return g


def test_a_length_in_metres():
    """The case that revealed the defect: the bias was 0, without a warning, also with strict=True."""
    L, d, sd = 5e-8, 5e-8, 2.5e-9
    q = silent(lambda: one(lambda d: math.tanh(d / L), d, sd, gradient=lambda d: [sech2(d / L) / L], strict=True))
    assert q.bias == approx(-math.tanh(1) * sech2(1) * 0.05 ** 2, rel=1e-6)          # -7.996e-4
    assert round(q.bias, 7) == -7.996e-4


@pytest.mark.parametrize("name", SHAPES)
@pytest.mark.parametrize("rel", [1e-6, 1e-3, 0.05, 0.3])
def test_small_arguments(name, rel):
    """From 1e-12 to 1e-2: right to 1e-3 and silent, with and without the gradient. A curvature that an error of 5 % makes
    sensible (Lennard-Jones, and 1/x³ at 30 %) can give a warning on a right result."""
    F, dF, d2F = SHAPES[name]
    for x in 3.0 * 10.0 ** np.arange(-12, -2):
        for u in (0.4, 1.3):                                                 # x in units of the scale L of the function
            x, L = float(x), float(x) / u
            sd = rel * x
            std, bias = abs(dF(u)) * sd / L, 0.5 * d2F(u) * (sd / L) ** 2
            f, g = (lambda t: F(t / L)), (lambda t: [dF(t / L) / L])
            for order, kw in ((1, {}), (2, {}), (2, {"gradient": g})):
                q, texts = warned(lambda: one(f, x, sd, order, **kw))
                steep = name == "Lennard-Jones" and (rel >= 0.05 or x > 1e-3) or name == "inverse cube" and rel == 0.3
                assert not texts or steep, (x, u, order, texts)
                assert q.std == approx(std, rel=1e-6 if not texts else 1e-2)
                if order == 2:
                    # without the gradient, the second differences of values rounded to ε have an error ε/(h h')
                    size = 0.5 * (sd / L) ** 2 * (abs(d2F(u)) + (0.0 if kw else 0.1 * abs(F(u)) / u ** 2))
                    tol = 1e-3
                    assert abs(q.bias - bias) <= (tol if not texts else 1e-2) * size, (x, u, kw)


# ---------------------------------------------------------------------------------------------------------------------
# An argument that is small by accident: |x| is not the scale of the function
# ---------------------------------------------------------------------------------------------------------------------
def old_rule(f, g, x):
    """(first, second derivative) by the rule for arguments of modulus 1 and above, step for step."""
    def slope(F, t, h):
        return (F(t + h) - F(t - h)) / ((t + h) - (t - h))
    first = slope(f, x, P1) if g is None else g(x)
    return first, slope(g if g is not None else (lambda t: slope(f, t, P1)), x, P2)


ORDINARY = {
    "1 + x": (lambda t: 1 + t, lambda t: 1.0),
    "exp": (math.exp, math.exp),
    "cos": (math.cos, lambda t: -math.sin(t)),
    "sin": (math.sin, math.cos),
    "x**2 + 3 x + 2": (lambda t: t * t + 3 * t + 2, lambda t: 2 * t + 3),
}


@pytest.mark.parametrize("name", ORDINARY)
@pytest.mark.parametrize("x, sd", [(1e-12, 5e-14), (1e-12, 1e-3), (1e-9, 1e-11), (1e-17, 1e-9), (0.0, 1e-9), (0.0, 1e-3),
                                   (-1e-9, 1e-9), (1e-6, 1e-8), (1e-4, 1e-5), (0.0, 0.1)])
def test_functions_of_scale_one_keep_their_results(name, x, sd):
    """1 + x or cos x near 0: a step proportional to |x| is lost in the rounding. The result is that of the former rule,
    bit for bit, without a warning; or, where the former step goes beyond 0 and the small ones agree, near to it."""
    f, g = ORDINARY[name]
    for given in (None, g):
        first, second = old_rule(f, given, x)
        q = silent(lambda: one(f, x, sd, gradient=None if given is None else lambda t: [g(t)], strict=True))
        beyond = sd < abs(x) <= P2
        assert q.std == (approx(abs(first * sd), rel=1e-7) if beyond else abs(first * sd))
        assert q.bias == pytest.approx(0.5 * second * sd * sd, rel=2e-4 if beyond else 1e-15, abs=1e-5 * sd * sd if beyond else 0.0)


LINEAR = {
    "a c": (1, lambda a, b, c: a * c),
    "a c / 7.3": (1, lambda a, b, c: a * c / 7.3),
    "a c + b": (1, lambda a, b, c: a * c + b),
    "a c + a / 3e6": (1, lambda a, b, c: a * c + a / 3e6),
    "d / b": (1, lambda a, b, c: c / b),
    "1e6 (d1 + d2)": (2, lambda a, b, c, d: (c + d) * 1e6),
    "1e6 (d1 - d2)": (2, lambda a, b, c, d: (c - d) * 1e6),
    "a d1 - b d2": (2, lambda a, b, c, d: a * c - b * d),
}


@pytest.mark.parametrize("name", LINEAR)
@pytest.mark.parametrize("decade", [1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-3])
def test_a_linear_function_of_a_small_argument(name, decade):
    """Q = C U for C = 100 nF: the second derivative is 0, and the differences read only the rounding of the values at the
    displaced points, far larger than the value at the point. No warning, and the noise in the bias is negligible."""
    n, f = LINEAR[name]
    rng = np.random.default_rng(3)
    for _ in range(40):
        a, b = rng.uniform(1, 20, 2)
        x = [float(v) for v in decade * rng.uniform(1, 9.9, n)]
        s = [float(r) * v for r, v in zip(rng.uniform(0.005, 0.1, n), x)]
        m = ec.Model(order=2)
        q = silent(lambda: ec.wrap(lambda *t: f(a, b, *t), strict=True)(*[m.input(v, std=e, bias=0.0) for v, e in zip(x, s)]))
        slopes = [f(a, b, *[float(i == j) for j in range(n)]) - f(a, b, *[0.0] * n) for i in range(n)]
        assert q.std == approx(math.hypot(*[g * e for g, e in zip(slopes, s)]), rel=1e-6) and abs(q.bias) < 1e-9 * q.std


@pytest.mark.parametrize("x", [1e-12, 3e-11, 1e-9, 1e-7, 1e-5])
def test_a_slope_and_a_curvature_of_order_one(x):
    """a x + b x²: silent as before, and the error on the bias is negligible."""
    for a, b in ((3.0, 7.0), (12.0, 1.3), (5.7, -4.1)):
        q = silent(lambda: one(lambda t: a * t + b * t * t, x, 0.05 * x, strict=True))
        assert abs(q.bias - b * (0.05 * x) ** 2) < 1e-9 * q.std


@pytest.mark.parametrize("x", [1e-12, 3.7e-11, 1e-9])
def test_the_noise_far_from_a_small_argument_does_not_hide_its_scale(x):
    """A polynomial in t/x with an error of 1e-7 x: the values at the large steps are huge, and so is their rounding; the
    two scales are compared without it."""
    p = lambda u: 2 + 3 * u - u ** 2 / 3 + u ** 3 / 4  # noqa: E731
    q = silent(lambda: one(lambda t: p(t / x), x, 1e-7 * x))
    assert q.std == approx(1e-7 * (3 - 2 / 3 + 3 / 4), rel=1e-6) and q.bias == approx(0.5e-14 * (3 / 2 - 2 / 3), rel=1e-3)


@pytest.mark.parametrize("x", [0.0, 1e-17, -3e-13, 1e-12])
@pytest.mark.parametrize("name", ["tanh", "peak", "line", "decay"])
def test_zero_and_almost_zero_take_the_scale_of_the_error(x, name):
    """F(x/L + 1) at x = 0 or almost, with L = 2e-8 and an error of 1e-9: |x| gives no scale, the error does."""
    F, dF, d2F = SHAPES[name]
    L, sd = 2e-8, 1e-9
    for kw in ({}, {"gradient": lambda t: [dF(t / L + 1) / L]}):
        q = silent(lambda: one(lambda t: F(t / L + 1), x, sd, **kw))
        assert q.std == approx(abs(dF(1 + x / L)) * sd / L, rel=1e-6)
        assert q.bias == approx(0.5 * d2F(1 + x / L) * (sd / L) ** 2, rel=1e-3)


@pytest.mark.parametrize("period, sd, silent_", [(1e-4, 1e-9, True), (5e-7, 5e-9, False)])
def test_a_structure_narrower_than_the_argument(period, sd, silent_):
    """Fringes of 0.1 mm or 0.5 µm at 0.1 m: the steps are of the size of the error. An error of 5 nm is one sixteenth of the
    scale of the cosine, too much for the tolerance of the check: the result is right to 3 %, and a warning is given."""
    k, x = 2 * math.pi / period, 0.1
    for kw in ({}, {"gradient": lambda t: [-k * math.sin(k * t + 1)]}):
        q, texts = warned(lambda: one(lambda t: 1 + math.cos(k * t + 1), x, sd, **kw))
        assert q.std == approx(abs(k * math.sin(k * x + 1)) * sd, rel=1e-3 if silent_ else 2e-2)
        assert q.bias == approx(-0.5 * k * k * math.cos(k * x + 1) * sd ** 2, rel=1e-2 if silent_ else 3e-2)
        assert bool(texts) != silent_


# ---------------------------------------------------------------------------------------------------------------------
# Several inputs, several outputs
# ---------------------------------------------------------------------------------------------------------------------
def test_a_small_argument_is_not_hidden_by_the_others():
    L = 5e-8
    f = lambda u, d: 1e6 * math.cos(u) + math.tanh(d / L)  # noqa: E731
    g = lambda u, d: [-1e6 * math.sin(u), sech2(d / L) / L]  # noqa: E731
    m = ec.Model(order=2)
    u, d = m.input(1.3, std=1e-9, bias=0.0), m.input(L, std=0.1 * L, bias=0.0)
    q, _ = warned(lambda: ec.wrap(f, gradient=g)(u, d))
    assert q.bias == approx(-math.tanh(1) * sech2(1) * 0.1 ** 2, rel=1e-5)
    m = ec.Model(order=2)                                                     # correlated: the mixed derivative as well
    a, b = m.correlated([1.5, L], std=[0.1, 0.1 * L], corr=[[1.0, 0.5], [0.5, 1.0]], bias=0.0)
    want = 1.5 * -math.tanh(1) * sech2(1) * 0.01 + sech2(1) * 0.5 * 0.1 * 0.1
    for kw in ({}, {"gradient": lambda x, y: [math.tanh(y / L), x * sech2(y / L) / L]}):
        assert silent(lambda: ec.wrap(lambda x, y: x * math.tanh(y / L), **kw)(a, b)).bias == approx(want, rel=1e-4)


def test_outputs_of_different_scales():
    """1 + x needs the former step, tanh(x/L) the small one: each output takes its own."""
    L = 1e-12
    f = lambda t: (1 + t, math.tanh(t / L), 1e9 * math.cos(t))  # noqa: E731
    g = lambda t: [[1.0], [sech2(t / L) / L], [-1e9 * math.sin(t)]]  # noqa: E731
    for kw in ({}, {"gradient": g}):
        m = ec.Model(order=2)
        (a, b, c), texts = warned(lambda: ec.wrap(f, n_outputs=3, **kw)(m.input(L, std=0.1 * L, bias=0.0)))
        assert not texts or kw
        assert a.std == approx(0.1 * L, rel=1e-9) and abs(a.bias) < 1e-30
        assert b.std == approx(0.1 * sech2(1), rel=1e-6)
        assert b.bias == approx(-math.tanh(1) * sech2(1) * 0.01, rel=1e-4)
        assert c.bias == approx(-0.5e9 * 0.01 * L * L, rel=1e-3)


def test_a_small_output_is_not_hidden_by_another():
    """The second output is undecided (noise), the first is 1e9 times larger; and each output keeps its own steps."""
    L = 1e-6
    noise = lambda t: 1e-3 * math.sin(1e12 * t / 3e-5)  # noqa: E731
    f = lambda t: (1e12 * math.exp(t), math.tanh(t / L) + noise(t))  # noqa: E731
    _, texts = warned(lambda: ec.wrap(f, n_outputs=2)(ec.Model(order=1).input(L, std=0.05 * L)))
    assert texts
    f = lambda t: (math.tanh(t / L), 1.3 * math.exp(t / 3))  # noqa: E731
    for h in (f, lambda t: f(t)[::-1]):
        x = ec.Model(order=2).input(L, std=0.05 * L, bias=0.0)
        a, b = sorted(silent(lambda: ec.wrap(h, n_outputs=2)(x)), key=lambda q: q.value)
        assert a.bias == approx(-math.tanh(1) * sech2(1) * 0.05 ** 2, rel=1e-3)
        assert b.bias == approx(0.5 * 1.3 / 9 * (0.05 * L) ** 2, rel=1e-3)


def test_complex_output_and_array_input():
    w, R, C = 1000.0, 1e9, 1e-12
    f = lambda v: 1 / (1 + 1j * w * v[0] * v[1])  # noqa: E731
    m = ec.Model(order=2)
    x = [m.input(R, std=0.02 * R, bias=0.0), m.input(C, std=0.05 * C, bias=0.0)]
    q, _ = warned(lambda: ec.wrap(f, complex_output=True, array_input=True)(x))      # the imaginary part is stationary
    z = 1 / (1 + 1j)
    second = -2 * z ** 3 * (0.02 ** 2 + 0.05 ** 2) / 2                        # u = w R C = 1: d²z/du² = (1j)² 2 z³
    assert q.bias == approx(second, rel=1e-3)


def test_an_ordinary_argument_is_not_hidden_by_a_small_one():
    """The derivative with respect to the small argument is 1e9 times larger, in other units: the corner of |u − 0.5| and
    the sharp bend in u are reported all the same."""
    f = lambda u, d: math.sin(u / 1e-5) + 1e11 * d  # noqa: E731
    m = ec.Model(order=1)
    for x in (0.5, 1.5):
        u, d = m.input(x, std=0.1), m.input(1e-9, std=1e-12)
        q, texts = warned(lambda: ec.wrap(f)(u, d))
        assert texts
        with pytest.raises(ec.NumericalDerivativeError):
            ec.wrap(f, strict=True)(u, d)
    # the same for the second derivatives, given the gradient
    f, g = (lambda u, d: math.sin(u / 1e-4) + 1e20 * d * d), (lambda u, d: [1e4 * math.cos(u / 1e-4), 2e20 * d])
    m = ec.Model(order=2)
    u, d = m.input(1.5, std=0.1, bias=0.0), m.input(1e-9, std=1e-12, bias=0.0)
    assert warned(lambda: ec.wrap(f, gradient=g)(u, d))[1]


def test_a_mixed_derivative_alone():
    """d sin((u − 1.5)/s) at u = 1.5: only the mixed second derivative is not 0, and it is wrong for the step of u."""
    s = 1e-4
    f, g = (lambda u, d: d * math.sin((u - 1.5) / s)), (lambda u, d: [d * math.cos((u - 1.5) / s) / s, math.sin((u - 1.5) / s)])
    a, b = ec.Model(order=2).correlated([1.5, 1e-9], std=[1e-5, 1e-10], corr=[[1.0, 0.5], [0.5, 1.0]], bias=0.0)
    assert warned(lambda: ec.wrap(f, gradient=g)(a, b))[1]
    # not hidden by another output, whose mixed derivative is 1e16 times larger
    f2, g2 = (lambda u, d: (f(u, d), 1e20 * u * d)), (lambda u, d: [g(u, d), [1e20 * d, 1e20 * u]])
    assert warned(lambda: ec.wrap(f2, gradient=g2, n_outputs=2)(a, b))[1]


def test_the_check_of_ordinary_arguments_is_that_of_all_outputs():
    """For arguments of modulus 1 and above nothing changes, not even this limit: the second output is wrong, silently."""
    f, g = (lambda t: (1e20 * t * t, math.sin(t / 1e-4))), (lambda t: [[2e20 * t], [1e4 * math.cos(t / 1e-4)]])
    silent(lambda: ec.wrap(f, gradient=g, n_outputs=2, strict=True)(ec.Model(order=2).input(1.5, std=1e-6, bias=0.0)))


# ---------------------------------------------------------------------------------------------------------------------
# The domain of the function, noise, corners
# ---------------------------------------------------------------------------------------------------------------------
def test_displaced_points_outside_the_domain():
    """log at 1e-6: x − h was negative, and the call failed with a ValueError; np.log gave a nan."""
    for f in (math.log, np.log, lambda t: math.sqrt(t), lambda t: t ** 2.5):  # a float to the power 2.5: complex below 0
        silent(lambda: one(f, 1e-6, 1e-8, strict=True))
    q = silent(lambda: one(math.log, 1e-9, 1e-10))
    assert q.std == approx(0.1, rel=1e-8) and q.bias == approx(-0.005, rel=1e-4)
    with pytest.raises(ValueError):                                          # undefined on the small scale as well
        one(math.sqrt, 0.0, 1e-9)


def test_any_error_of_the_function_outside_its_domain():
    """math.sqrt of a complex number is a TypeError; a solver has its own exceptions. The small steps stay inside."""
    class Diverged(Exception):
        pass

    def solver(t):
        if t <= 0:
            raise Diverged
        return math.sqrt(t)
    for f in (lambda t: math.sqrt(t ** 1.5), solver):
        silent(lambda: one(f, 1e-6, 1e-8, strict=True))
    with pytest.raises(Diverged):                                            # at the point itself, it is not hidden
        one(solver, -1e-6, 1e-8)


@pytest.mark.parametrize("sd", [5e-13, 5e-12])
def test_the_top_of_a_narrow_resonance(sd):
    """A line of 1 nm at 500 nm: at the top the slopes of every step are 0 and agree, but the curvature needs the
    gradient around the top, thus the small steps. A line so narrow is a corner for the former step: a warning can be
    given on this right result."""
    a, w = 5e-7, 1e-9
    f = lambda t: 1 / (1 + ((t - a) / w) ** 2)  # noqa: E731
    for check in (True, False):
        q, _ = warned(lambda: one(f, a, sd, check=check))
        assert q.std < 1e-6 * sd / w
        assert q.bias == approx(-(sd / w) ** 2, rel=1e-2)


def test_a_function_small_by_cancellation():
    """1 − cos near 0: the values are tiny, and rounded to ε, not to ε times themselves. The former step reads it well."""
    for x, rel in ((3.7e-7, 0.05), (3.7e-6, 1e-9), (1e-5, 0.05), (1e-3, 0.05)):
        q, _ = warned(lambda: one(lambda t: 1 - math.cos(t), x, rel * x))
        assert q.std == approx(rel * x * x, rel=1e-2) and q.bias == approx(0.5 * (rel * x) ** 2, rel=1e-2)
    for x in map(float, np.geomspace(1e-6, 0.3, 160)):
        q, texts = warned(lambda: one(lambda t: 1 - math.cos(t), x, 1e-9 * x))
        assert texts or q.bias == approx(0.5e-18 * x * x * math.cos(x), rel=1e-2), x
    for x, rel in ((1e-12, 0.05), (1e-8, 0.05), (3.7e-5, 1e-6)):
        q, _ = warned(lambda: one(lambda t: math.exp(t) - 1, x, rel * x))        # math.expm1 gives no warning
        silent(lambda: one(math.expm1, x, rel * x))
        assert q.std == approx(rel * x, rel=1e-4) and q.bias == approx(0.5 * (rel * x) ** 2, rel=1e-2)


def test_a_boltzmann_factor():
    """An energy in joules: at the former step the exponent is 1e15, and the values are 0 or do not exist."""
    kT = 1.380649e-23 * 300
    E, sd = 4e-21, 4e-23
    want = 0.5 * math.exp(-E / kT) * (sd / kT) ** 2
    for kw in ({}, {"gradient": lambda t: [-np.exp(-t / kT) / kT]}):
        with np.errstate(over="ignore"):
            assert silent(lambda: one(lambda t: np.exp(-t / kT), E, sd, **kw)).bias == approx(want, rel=1e-3)


def test_a_small_peak_on_a_background_with_a_tiny_error():
    """1 + 0.001 exp(−(x/L)²), relative error 1e-9: a step equal to the error alone sees the rounding only. The bias, 1e-9
    standard deviation, can be lost."""
    quiet = 0
    for x in map(float, np.geomspace(1e-12, 0.3, 80)):
        q, texts = warned(lambda: one(lambda t: 1 + math.exp(-(t / x) ** 2) / 1000, x, 1e-9 * x))
        assert texts or q.std == approx(2e-12 / math.e, rel=1e-5) and abs(q.bias - 1e-21 / math.e) < 1e-9 * q.std
        quiet += not texts
    assert quiet >= 60                                    # the others are those of the former step, with its warning


@pytest.mark.parametrize("name", ["Langmuir", "t/(K + t)", "peak"])
def test_rounded_values_without_the_gradient(name):
    """Second differences of values rounded to 1e-8 or 1e-10, at the scale of the argument: right, or warned."""
    F, _, d2F = SHAPES.get(name, SHAPES["Langmuir"])
    for digits in (8, 10):
        for x in map(float, np.geomspace(1e-12, 0.3, 160)):
            f = (lambda t: t / (x + t)) if name not in SHAPES else (lambda t: F(t / x))
            for rel in (1e-9, 1e-7, 1e-6, 1e-5):
                q, texts = warned(lambda: one(lambda t: round(f(t), digits), x, rel * x))
                assert texts or q.bias == approx(0.5 * d2F(1.0) * rel ** 2, rel=1e-2), (digits, x, rel)


@pytest.mark.parametrize("digits", [8, 10])
@pytest.mark.parametrize("x", [1e-12, 1e-8, 1e-5])
def test_values_rounded_by_a_solver(digits, x):
    """A gradient rounded to 1e-8 or 1e-10: exp is read with the former step (the small one sees the rounding only),
    tanh(x/L) with the small one."""
    q, texts = warned(lambda: one(math.exp, x, 0.1 * x, gradient=lambda t: [round(math.exp(t), digits)]))
    assert not texts or (x, digits) == (1e-5, 8)
    assert q.bias == approx(0.005 * x * x, rel=1e-2)
    scale = 1 / x
    q, texts = warned(lambda: one(lambda t: math.tanh(t / x), x, 0.1 * x,
                                  gradient=lambda t: [round(sech2(t / x), digits) * scale]))
    assert q.bias == approx(-math.tanh(1) * sech2(1) * 0.01, rel=1e-2 if not texts else 0.1)


@pytest.mark.parametrize("digits", [8, 10, 12])
def test_rounded_values_are_never_wrong_and_silent(digits):
    """Values, or gradients, rounded to 1e-8 .. 1e-12: the result is within 1 %, or a warning is given."""
    table = {n: (F, dF, d2F, True) for n, (F, dF, d2F) in SHAPES.items() if n in ("tanh", "Langmuir", "decay", "peak", "line")}
    table["exp"] = math.exp, math.exp, math.exp, False
    table["cos + 3 x"] = lambda t: math.cos(t) + 3 * t, lambda t: 3 - math.sin(t), lambda t: -math.cos(t), False
    quiet = 0
    for name, (F, dF, d2F, scaled) in table.items():
        for x in [float(m * 10.0 ** e) for e in range(-12, -1) for m in (1.0, 3.7)]:
            L = x / 0.9 if scaled else 1.0
            std, bias = abs(dF(x / L)) / L, 0.5 * d2F(x / L) / L ** 2
            f, g = (lambda t: round(F(t / L), digits)), (lambda t: [round(dF(t / L), digits) / L])
            for rel in (1e-6, 1e-3, 0.05, 0.3):
                sd = rel * x
                q, texts = warned(lambda: one(f, x, sd, 1))
                assert texts or q.std == approx(std * sd, rel=1e-2), (name, x, rel)
                q, texts = warned(lambda: one(f, x, sd, 2, gradient=g))
                assert texts or q.bias == approx(bias * sd * sd, rel=1e-2), (name, x, rel)
                quiet += not texts
    assert quiet > (0.7 if digits == 8 else 0.95) * len(table) * 88          # at 1e-8, the smallest errors see the rounding


def test_undecided_is_warned():
    """A gradient of noise 1e-3: the differences of the small scale are noise, those of the former step read 0."""
    L = 5e-8
    noise = lambda t: 1e-3 * math.sin(1e12 * t / 3e-5)  # noqa: E731
    g = lambda t: [(sech2(t / L) + noise(t)) / L]  # noqa: E731
    _, texts = warned(lambda: one(lambda t: math.tanh(t / L), L, 0.05 * L, gradient=g))
    assert len(texts) == 1 and "Hessian" in texts[0] and "step=" in texts[0]
    with pytest.raises(ec.NumericalDerivativeError, match="Hessian"):
        one(lambda t: math.tanh(t / L), L, 0.05 * L, gradient=g, strict=True)
    silent(lambda: one(lambda t: math.tanh(t / L), L, 0.05 * L, gradient=g, check=False))
    f = lambda t: math.tanh(t / L) + noise(t)  # noqa: E731
    assert warned(lambda: one(f, L, 0.05 * L, order=1))[1]


def test_corners():
    with pytest.warns(ec.NumericalDerivativeWarning, match="corner"):         # at the point, on the small scale too
        one(lambda t: abs(t - 1e-8), 1e-8, 1e-9, order=1)
    q = silent(lambda: one(abs, 1e-8, 1e-10, order=1))                        # a corner far away, at this scale
    assert q.std == approx(1e-10, rel=1e-9)


# ---------------------------------------------------------------------------------------------------------------------
# Values that do not change over the steps: rounded outputs, solvers of loose tolerance, plateaus
# ---------------------------------------------------------------------------------------------------------------------
def acid_ph(tol):
    """pH of a weak acid by bisection; c and Ka in µmol/L."""
    def ph(c, ka):
        lo, hi = 0.0, 14.0
        while hi - lo > tol:
            mid = (lo + hi) / 2
            t = 10.0 ** (6 - mid)
            lo, hi = (mid, hi) if t * t > ka * (c - t) else (lo, mid)
        return (lo + hi) / 2
    return ph


FROZEN = {
    "3 decimals, 0.41 V": (lambda v: round(math.sqrt(v), 3), [0.41234], [0.0041234]),
    "3 decimals, 0.077 V": (lambda v: round(math.sqrt(v), 3), [0.077], [0.00077]),
    "3 decimals, 41 V": (lambda v: round(math.sqrt(v), 3), [41.234], [0.41234]),
    "bisection": (acid_ph(1e-3), [100.0, 18.0], [2.0, 0.9]),
    "deflection in 0.01 mm": (lambda F, L, E: round(F * L ** 3 / (48 * E * 8e3) * 1e3, 2),
                              [1200.0, 2.5, 210.0], [20.0, 0.005, 4.0]),
}


@pytest.mark.parametrize("name", FROZEN)
def test_a_value_that_does_not_change_over_the_steps(name):
    """The value is the same at every displaced point, and differs at one standard deviation: the standard deviation
    found is 0, or lacks this argument. The result is the former one; a warning says what is seen."""
    f, x, sds = FROZEN[name]
    for order in (1, 2):
        m = ec.Model(order=order)
        q = [m.input(v, std=s, **({"bias": 0.0} if order == 2 else {})) for v, s in zip(x, sds)]
        r, texts = warned(lambda: ec.wrap(f)(*q))
        assert r.std == 0 and (len(texts) == 1 or order == 2)
        for word in ("lost in the rounding", "one standard deviation", "rounds", "tolerance", "step=", "gradient"):
            assert word in texts[0]
        with pytest.raises(ec.NumericalDerivativeError, match="lost in the rounding"):
            ec.wrap(f, strict=True)(*q)
        seen = []
        silent(lambda: ec.wrap(recorded(f, seen), check=False)(*q))
        assert all(abs(t - v) < 0.5 * s for z in seen for t, v, s in zip(z, x, sds))


def test_the_calls_at_one_standard_deviation():
    """Two calls more, for the arguments of which nothing is seen only; none for a number or without an error. Where the
    value moves (b), three more at most show that it is not on a plateau."""
    f = lambda a, b, c: math.exp(a) + round(b, 2)  # noqa: E731                  # c is not used
    m = ec.Model(order=1)
    for std_c, more in ((0.5, 2), (0.0, 0)):
        seen = []
        x = m.input(1.5, std=0.1), m.input(3.0, std=0.25), m.input(7.0, std=std_c)
        _, texts = warned(lambda: ec.wrap(recorded(f, seen))(*x))
        assert seen[13:16] == [(1.5, 3.25, 7.0), (1.5, 2.75, 7.0), (1.5, 3.25, 7.0)] and len(seen) == 18 + more
        assert all(a == 1.5 and c == 7.0 and abs(b - 3.0) < 1.24 * 0.25 for a, b, c in seen[13:18])
        assert seen[18:] == [(1.5, 3.0, 7.5), (1.5, 3.0, 6.5)][:more]
        assert len(texts) == 1 and "number 2," in texts[0]                       # the argument ignored is not accused
    seen = []
    silent(lambda: ec.wrap(recorded(f, seen))(m.input(1.5, std=0.1), 3.0, 7.0))
    assert len(seen) == 13


def test_a_frozen_output_among_others():
    """Each output is looked at: the second one is printed with two decimals."""
    f = lambda t: (math.exp(t), round(math.exp(t), 2))  # noqa: E731
    x = ec.Model(order=1).input(1.0, std=0.1)
    (a, b), texts = warned(lambda: ec.wrap(f, n_outputs=2)(x))
    assert a.std == approx(0.1 * math.e, rel=1e-8) and b.std == 0 and len(texts) == 1
    z, texts = warned(lambda: ec.wrap(lambda t: complex(math.exp(t), round(math.exp(t), 2)), complex_output=True)(x))
    assert z.imag.std == 0 and len(texts) == 1
    silent(lambda: ec.wrap(lambda t: (math.exp(t), 2.0), n_outputs=2)(x))      # the constant is not accused for the other


def test_an_output_already_confirmed_keeps_its_steps():
    """The steps tried again for a narrow line of one output do not change the other output, where the first confirm."""
    f = lambda t: math.tanh(t / 1e-7)  # noqa: E731
    line = lambda t: 1 / (1 + ((t - 1e-7) / 1e-12) ** 2)  # noqa: E731
    x = lambda: ec.Model(order=1).input(1.0000001e-7, std=1e-15)  # noqa: E731
    (a, _), _ = warned(lambda: ec.wrap(lambda t: (f(t), line(t)), n_outputs=2)(x()))
    assert a.std == silent(lambda: ec.wrap(f)(x())).std


def test_a_small_derivative_is_judged_against_the_value():
    """At the foot of a plateau, the relative gap of the derivative at h and h/2 is above 1e-6, but far below |f|/σ."""
    r = silent(lambda: one(lambda t: math.tanh(5 * t / 0.01), 0.01, 0.0005, order=1))
    assert r.std == approx(500 * sech2(5.0) * 0.0005, rel=1e-4)


def test_an_error_of_the_function_at_one_standard_deviation():
    """It does not come out; the range of the errors is then not looked at, as before G80."""
    def f(t):
        if t < 1:
            raise RuntimeError
        return round(t, 3)
    assert one(f, 1.2, 0.5, order=1).std == 0
    _, texts = warned(lambda: one(f, 1.7, 0.5, order=1))
    assert len(texts) == 1
    silent(lambda: one(lambda t: 3.0 if t >= 1 else math.nan, 1.2, 0.5, order=1))
    silent(lambda: one(lambda t: 1 / (t >= 1), 1.2, 0.5, order=1))


@pytest.mark.parametrize("name, f", [("x**2", lambda t: t * t), ("x**4", lambda t: t ** 4), ("cos", math.cos), ("7", lambda t: 7.0),
                                     ("1 - cos", lambda t: 1 - math.cos(t))])
def test_no_accusation_at_a_stationary_point(name, f):
    """At 0 the first derivative is 0 but the values change; a constant does not change at all."""
    for sd in (1e-12, 1e-9, 1e-6, 1e-4, 1e-2, 0.5, 3.0):
        for order in (1, 2):
            q, texts = warned(lambda: one(f, 0.0, sd, order))
            assert q.std <= 1e-9 * sd and (not texts or name in ("x**4", "1 - cos"))


@pytest.mark.parametrize("sd", [3e-10, 3e-8, 1.5e-7])
def test_a_plateau(sd):
    """A photodiode clipped at 2 µA, a saturated tanh: far on the plateau the derivatives are 0; the former steps, larger
    than the distance to the bend, gave a slope. The values are those of a rounded output: a warning says so, except if
    the plateau is wider than the former steps."""
    for f, wide in ((lambda t: min(t, 2e-6) * 1e5, 0), (lambda t: math.tanh(t / 1e-7), 0),
                    (lambda t: max(t - 1e-3, 0.0) * 50.0, 1)):
        q, texts = warned(lambda: one(f, 3e-6, sd))
        assert q.std == 0 and q.bias == 0
        assert not texts if wide else "a derivative 0 is right" in texts[0]


@pytest.mark.parametrize("steps", [1e3, 1e4, 1e6])
def test_a_staircase_is_not_a_plateau(steps):
    """A converter of step V/1000 or finer: flat on the small scale as well, but not over one standard deviation."""
    for V in (2.345e-5, 3.1234e-3):
        q0 = V / steps
        q, texts = warned(lambda: one(lambda v: math.floor(v / q0) * q0 * 100, V, 0.01 * V, order=1))
        assert texts or q.std == approx(V, rel=1e-2)


@pytest.mark.parametrize("check", [True, False])
def test_a_function_undefined_beyond_zero(check):
    """Michaelis, K = 1.7 µM, refused for a negative constant: the former steps go beyond 0, as before G80, and the error
    does not come out. For a solver that never returns there, ``step=0.01*std`` keeps every point within the errors."""
    def f(v, K, s):
        assert v > 0 and K > 0 and s > 0
        return v * s / (K + s)
    x, sds = (1e-6, 1.7e-6, 2e-6), (2e-8, 3e-8, 4e-8)
    for order in (1, 2):
        m, seen = ec.Model(order=order), []
        q, texts = warned(lambda: ec.wrap(recorded(f, seen), check=check)(*[m.input(v, std=s) for v, s in zip(x, sds)]))
        assert not texts or order == 2 and check                    # the second derivative in v is 0, and nothing confirms it
        d = 1 / (x[1] + x[2])
        want = [x[2] * d, -x[0] * x[2] * d * d, x[0] * x[1] * d * d]
        assert q.std == approx(math.hypot(*[g * s for g, s in zip(want, sds)]), rel=1e-7)
        seen.clear()
        q = silent(lambda: ec.wrap(recorded(f, seen), check=check, step=[0.01 * s for s in sds])(
            *[ec.Model(order=1).input(x[0], std=sds[0]), *x[1:]]))
        assert min(map(min, seen)) > 0 and q.std == approx(want[0] * sds[0], rel=1e-7)


def test_the_message_gives_the_gap_and_the_threshold():
    L = 5e-8
    noise = lambda t: 1e-3 * math.sin(1e12 * t / 3e-5)  # noqa: E731
    for order, kw, rtol in ((1, {}, "1e-06"), (2, {"gradient": lambda t: [(sech2(t / L) + noise(t)) / L]}, "0.001")):
        _, texts = warned(lambda: one(lambda t: math.tanh(t / L) + noise(t), L, 0.05 * L, order, **kw))
        gap, threshold = texts[0].split("relative gap ")[1].split(" (")[0].split(" > ")
        assert float(gap) > float(threshold) and threshold == rtol
        for word in ("argument(s) number 1", "scale over which it varies", "tolerance", "explicitly"):
            assert word in texts[0]
    m = ec.Model(order=1)                                                    # the largest gap, not that of the argument 1
    f = ec.wrap(lambda u, t: u + math.tanh(t / L) + noise(t))
    _, texts = warned(lambda: f(m.input(0.01, std=1e-3), m.input(L, std=0.05 * L)))
    assert "argument(s) number 2," in texts[0] and float(texts[0].split("relative gap ")[1].split(" > ")[0]) > 1e-6


def test_the_solver_is_named_before_the_step():
    """A smaller step on a solver of loose tolerance gives a wrong bias without a message: it is not the first advice."""
    values = lambda t: math.exp(-t) + 1e-5 * math.sin(3e6 * t)  # noqa: E731    (a solver of tolerance 1e-5)
    slope = lambda t: [-math.exp(-t) + 1e-3 * math.sin(3e6 * t)]  # noqa: E731
    for kw in ({}, {"gradient": slope}):
        _, texts = warned(lambda: one(values, 1.2, 0.01, 2, **kw))
        text = [s for s in texts if s.startswith("numerical Hessian")][0]
        assert text.index("solver") < text.index("tolerance") < text.index("step=")
        assert ("or give gradient=" in text) == (not kw) and ("If gradient is a solver" in text) == bool(kw)
        assert "scale over which it varies" in text


def test_the_corner_message_names_the_rounding_and_a_larger_step():
    """U²/R printed with 6 decimals has no corner; a smaller step makes it worse, a larger one is right."""
    f = lambda u, r: round(u * u / r, 6)  # noqa: E731
    q = lambda **kw: (lambda m: ec.wrap(f, **kw)(m.input(12.0, std=0.06), m.input(47.0, std=0.47)))(ec.Model(order=1))  # noqa: E731
    exact = 144 / 47 * math.hypot(0.01, 0.01)
    _, texts = warned(q)
    text = [s for s in texts if "one-sided" in s][0]
    assert text.index("If func rounds") < text.index("larger step=") < text.index("corner within")
    assert "only then" in text
    assert warned(lambda: q(step=[0.06, 0.47]))[0].std == approx(exact, rel=1e-3)
    assert abs(warned(lambda: q(step=1e-7))[0].std / exact - 1) > 0.5


@pytest.mark.parametrize("x", [1e-6, 5.0])
def test_sensitivities_have_no_standard_deviation(x):
    """The errors of ``sensitivities`` are 1 by convention: no call at x ± 1, and no message about them."""
    for f in (lambda t: round(1e3 * t, 1) if t < 1 else 7.0, lambda t: max(t, 5.5)):
        for hessian in (False, True):
            seen = []
            g = silent(lambda: ec.sensitivities(ec.wrap(recorded(f, seen)), at=[x], hessian=hessian))
            assert np.all(np.array(g[0] if hessian else g) == 0) and max(abs(t - x) for t, in seen) < 1e-3 * max(x, 1)
    _, texts = warned(lambda: one(lambda t: round(t), 5.0, 1.0, order=1))         # an error of 1 of the user is one
    assert len(texts) == 1
    assert silent(lambda: one(lambda t: max(t, 5.5), 5.0, 1.0, order=1)).std == 0  # a plateau, up to 5.5


def test_the_message_allows_for_a_stationary_point():
    _, texts = warned(lambda: one(lambda t: 1 + t ** 4, 0.0, 0.01, order=1))
    assert len(texts) == 1 and "stationary at the point, a derivative 0 is right" in texts[0]


def test_an_error_at_a_displaced_point_says_where():
    """√(4 − x²) at 1.9999 ± 2e-6: the step of the Hessian, 2.4e-4, goes beyond 2. The error is that of the function, with
    a note (from Python 3.11 on). √(1 − β²) at 0.99995 takes the small steps as well: right to 1 %, with a warning."""
    f = lambda b: math.sqrt(1 - b * b)  # noqa: E731
    q, texts = warned(lambda: one(f, 0.99995, 1e-6))
    assert texts and q.std == approx(0.99995e-6 / f(0.99995), rel=1e-2)
    assert q.bias == approx(-0.5e-12 * (1 - 0.99995 ** 2) ** -1.5, rel=1e-2)
    f = lambda b: math.sqrt(4 - b * b)  # noqa: E731
    df = lambda b: [-b / math.sqrt(4 - b * b)]  # noqa: E731
    for kw in ({}, {"gradient": df}):
        with pytest.raises(ValueError) as info:
            warned(lambda: one(f, 1.9999, 2e-6, 2, **kw))
        assert type(info.value) is ValueError
        notes = getattr(info.value, "__notes__", [])
        assert len(notes) == hasattr(info.value, "add_note")
        for note in notes:
            at = float(note.split("number 1 at ")[1].split()[0])
            assert at >= 2 and "instead of 1.9999" in note and "step=" in note and "0.01*std" in note
    q = silent(lambda: one(f, 1.9999, 2e-6, 2, step=2e-8))
    assert q.bias == approx(-0.5 * 4e-12 * 4 * (4 - 1.9999 ** 2) ** -1.5, rel=1e-3)
    with pytest.raises(ValueError) as info:                                  # at order 1 as well
        one(lambda t: math.sqrt(2 - t), 2 - 1e-6, 1e-8, order=1)
    assert len(getattr(info.value, "__notes__", [])) == hasattr(info.value, "add_note")
    with pytest.raises(ValueError) as info:                                  # at the point itself, nothing is added
        one(f, 2.5, 0.1)
    assert not getattr(info.value, "__notes__", [])
    with pytest.raises(ValueError) as info:                                  # two arguments displaced at the same time
        warned(lambda: ec.wrap(lambda a, b: math.sqrt(2.00005 - a - b))(*[ec.Model(order=2).input(1.0, std=1e-6)] * 2))
    assert all("number 1 at" in n or "number 2 at" in n for n in getattr(info.value, "__notes__", []))


def test_the_help():
    """The example of the docstring gives the value written, and the help is short enough to be read."""
    text = ec.wrap.__doc__
    m = ec.Model(order=2)
    r, c = m.input(1e3, std=10.0, bias=0.0), m.input(1e-6, std=2e-8, bias=0.0)
    gain = silent(lambda: ec.wrap(lambda r, c: 1 / math.hypot(1, 1e3 * r * c))(r, c))
    assert f"{gain.value:.5f} ± {gain.std:.5f}, bias {gain.bias:.3g}" in text and "1 / math.hypot(1, 1e3 * r * c)" in text
    assert len(text.split()) < 600


# ---------------------------------------------------------------------------------------------------------------------
# What does not change
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("x", [(1.0, -2.0), (0.8, 300.0), (-1e6, 1.0)])
@pytest.mark.parametrize("rel", [0.02, 1e-7])
def test_the_calls_for_arguments_of_order_one_and_above(x, rel):
    if rel < 1e-3 and min(map(abs, x)) < 1:
        x = (1.8, 300.0)                                                     # 0.8 with a tiny error is below 1: compared
    seen, seen_g = [], []
    f = lambda a, b: math.log(abs(a)) * math.exp(-abs(b) / 1e3)  # noqa: E731
    g = lambda a, b: [math.exp(-abs(b) / 1e3) / a, -math.copysign(1e-3, b) * f(a, b)]  # noqa: E731
    m = ec.Model(order=2)
    ec.wrap(recorded(f, seen), gradient=recorded(g, seen_g), check=True)(*[m.input(v, std=rel * abs(v), bias=0.0) for v in x])
    assert seen == [x]
    h = [P2 * max(abs(v), 1.0) for v in x]
    want = [x]
    for k in (1.0, 0.5):
        want += [(x[0] + k * h[0], x[1]), (x[0] - k * h[0], x[1]), (x[0], x[1] + k * h[1]), (x[0], x[1] - k * h[1])]
    assert seen_g == want


def test_step_is_used_as_given():
    seen = []
    q = one(recorded(lambda t: math.exp(t / 1e-8), seen), 1e-8, 1e-9, order=1, step=1e-13)
    assert seen == [(1e-8,), (1e-8 + 1e-13,), (1e-8 - 1e-13,), (1e-8 + 5e-14,), (1e-8 - 5e-14,)]
    assert q.std == approx(0.1 * math.e, rel=1e-6)
    for kw in ({}, {"gradient": lambda t: [recorded(math.exp, seen)(t)]}):   # large steps are not compared either
        seen.clear()
        one(recorded(math.exp, seen), 1e-8, 1e-9, order=2 if kw else 1, step=1e-4, **kw)
        assert seen == [(1e-8,)] * (1 + bool(kw)) + [(1e-8 + s,) for s in (1e-4, -1e-4, 5e-5, -5e-5)]
    # and judged as before, relatively to the largest derivative of all
    d = ec.Model(order=1).input(1e-9, std=1e-12)
    silent(lambda: ec.wrap(lambda u, d: 1e9 * (u - 1) + math.tanh(d / 1e-3), step=[1e-6, 1e-4], strict=True)(1.0, d))


def test_the_number_of_calls():
    """With the gradient, one call at the point and, by argument, 4 calls, 6 when the small step is compared and agrees, 8
    when it does not."""
    for f, g, x, calls in ((math.exp, math.exp, 0.8, 5), (math.exp, math.exp, 1e-3, 7),
                           (lambda t: t ** 3, lambda t: 3 * t * t, 1e-3, 7),
                           (SHAPES["peak"][0], lambda t: SHAPES["peak"][1](t / 1e-3) / 1e-3, 1e-3, 9),
                           (SHAPES["peak"][0], lambda t: SHAPES["peak"][1](t / 1e-8) / 1e-8, 1e-8, 9)):
        seen = []
        silent(lambda: one(f, x, 0.05 * x, gradient=lambda t: [recorded(g, seen)(t)]))
        assert len(seen) == calls


def test_a_tiny_error():
    """An error of 1e-20 |x| cannot be a step."""
    q = silent(lambda: one(lambda t: math.tanh(t / 3e-7), 3e-7, 3e-27))
    assert q.std == approx(1e-20 * sech2(1), rel=1e-6)


def test_values_that_are_not_numbers():
    """The result is refused, never a nan."""
    for x in (2.0, 2e-3):
        for kw, error in (({}, ec.NonFiniteError), ({"check": False}, ec.NonFiniteError),
                          ({"strict": True}, ec.NumericalDerivativeError)):
            with pytest.raises(error) as info:
                warned(lambda: one(lambda t: 1.0 if t == x else math.nan, x, 0.1 * x, order=1, **kw))
            assert type(info.value) is error
    with np.errstate(all="ignore"):
        with pytest.raises(ec.NonFiniteError, match="overflow"):
            warned(lambda: one(lambda t: 1e308 * math.tanh((t - 1) * 1e6), 1.0, 0.1, order=1))
        with pytest.raises(ec.NonFiniteError, match="the value is not finite"):      # at the point itself
            warned(lambda: one(lambda t: math.inf, 2.0, 0.1))
        with pytest.raises(ec.NonFiniteError, match="overflow"):
            warned(lambda: one(math.exp, 2.0, 0.1, gradient=lambda t: [math.inf]))


@pytest.mark.parametrize("given", [False, True])
def test_a_numpy_function_outside_its_domain(given):
    """√(x − 5) at 5.0001: math.sqrt raises an error with a note; numpy.sqrt returns nan, and the result is refused."""
    f = lambda t: float(np.sqrt(t - 5))  # noqa: E731
    kw = {"gradient": lambda t: [0.5 / f(t)]} if given else {}
    with np.errstate(all="ignore"):
        with pytest.raises(ec.NonFiniteError):
            warned(lambda: one(f, 5.0001, 1e-5, 2, **kw))
    q = silent(lambda: one(f, 5.0001, 1e-5, 2, step=1e-7, **kw))
    assert q.std == approx(5e-4, rel=1e-6) and q.bias == approx(-1.25e-5, rel=1e-3)
    with np.errstate(all="ignore"):                                          # among two arguments; a bare number
        with pytest.raises(ec.NonFiniteError):
            m = ec.Model(order=1)
            warned(lambda: ec.wrap(lambda a, b: a + f(b))(m.input(7.0, std=0.1), m.input(5.000001, std=1e-7)))
        a, _ = warned(lambda: ec.wrap(lambda a, b: a + f(b))(ec.Model(order=1).input(7.0, std=0.1), 5.000001))
    assert a.std == approx(0.1, rel=1e-8)


def test_the_advice_followed_to_the_letter():
    """The thresholds that the messages and the help give: tolerance, units of the last digit."""
    def solve(e, tol):                                                       # E − e sin E = 1 by bisection
        lo, hi = 0.0, 3.0
        while hi - lo > tol:
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if mid - e * math.sin(mid) < 1 else (lo, mid)
        return (lo + hi) / 2
    slope = lambda e, tol: (lambda u: math.sin(u) / (1 - e * math.cos(u)))(solve(e, tol))  # noqa: E731
    for e in np.linspace(0.21, 0.79, 15).tolist():
        s, u = 0.05 * e, solve(e, 1e-15)
        d, q = slope(e, 1e-15), 1 - e * math.cos(u)
        std, bias = d * s, 0.5 * s * s * (2 * math.cos(u) * d - e * math.sin(u) * d * d) / q
        assert warned(lambda: one(lambda t: solve(t, 1e-9), e, s, order=1))[0].std == approx(std, rel=1e-2)
        for kw, tol in (({}, 1e-12), ({"gradient": lambda t: [slope(t, 1e-9)]}, 1e-3)):
            r, _ = warned(lambda: one(lambda t: solve(t, tol), e, s, 2, **kw))
            assert r.std == approx(std, rel=1e-3) and abs(r.bias - bias) < 1e-2 * abs(bias) + 1e-4 * std
        for f, df in ((math.exp, math.exp), (lambda t: 1 / t, lambda t: 1 / t ** 2)):
            s = 100 * 1e-6 / df(e)                                           # 100 units of the sixth decimal
            assert warned(lambda: one(lambda t: round(f(t), 6), e, s, order=1, step=s))[0].std == approx(1e-4, rel=1e-2)
    _, texts = warned(lambda: one(lambda t: round(math.exp(t), 3), 0.5, 0.05, order=1))
    f = lambda t: math.sin(t) + 1e-7 * math.sin(1e9 * t)  # noqa: E731
    texts += warned(lambda: one(f, 2.0, 0.1))[1]                             # plateau, halving, corner, Hessian
    assert len(texts) == 4
    for text in texts + [" ".join(ec.wrap.__doc__.split())]:
        assert "about 1e-12 (1e-9 may do at order 1)" in text and "at least 1000 units of its last digit (100 at order 1)" in " ".join(text.split())
        assert "before the rounding" in text and "right result" in text
    for text in texts:
        assert text.count("\n- ") >= 3 and max(len(line.split()) for line in text.split("\n")) < 60   # one cause by line


def test_a_number_among_the_arguments():
    """Its derivative is not used, but its displaced points can be outside the domain, and its steps give a warning."""
    m = ec.Model(order=2)
    q = silent(lambda: ec.wrap(lambda a, b: a * math.log(b / 1e-9))(m.input(2.0, std=0.1, bias=0.0), 1e-8))
    assert q.std == approx(0.1 * math.log(10), rel=1e-8) and abs(q.bias) < 1e-6 * q.std


@pytest.mark.parametrize("name", ["tanh", "peak", "log"])
def test_the_values_do_not_depend_on_check(name):
    F, dF, _ = SHAPES[name]
    for x in (1e-9, 3e-4, 0.05):
        for kw in ({}, {"gradient": lambda t: [dF(t / x) / x]}):
            a, b = (silent(lambda: one(lambda t: F(t / x), x, 0.05 * x, check=c, **kw)) for c in (True, False))
            assert (a.std, a.bias) == (b.std, b.bias)


def test_sensitivities_of_a_wrapped_function():
    """Inputs of error 1 there, a convention: the scale is |x|."""
    L = 5e-8
    f = ec.wrap(lambda t: math.tanh(t / L), gradient=lambda t: [sech2(t / L) / L])
    g, H = silent(lambda: ec.sensitivities(f, at=[L], hessian=True))
    assert H[0, 0] == approx(-2 * math.tanh(1) * sech2(1) / L ** 2, rel=1e-6)
    m = ec.Model(order=2)
    both = silent(lambda: ec.compare_methods(f, [m.input(L, std=0.05 * L, bias=0.0)], methods=("calculus", "taylor2")))
    assert both.results["taylor2"].bias == approx(both.results["calculus"].bias, rel=1e-6)


EVEN = {"cos": (math.cos, -1.0), "1 - cos": (lambda u: 1 - math.cos(u), 1.0), "gauss": (lambda u: math.exp(-u * u / 2), -1.0),
        "Lorentz": (lambda u: 1 / (1 + u * u), -2.0), "hypot": (lambda u: math.hypot(1.0, u), 1.0)}


@pytest.mark.parametrize("name", EVEN)
@pytest.mark.parametrize("w", [1e-10, 1e-8, 3e-8, 1e-6, 1e-5, 3e-5, 1e-4, 1e-3])
def test_an_even_function_at_zero(name, w):
    """Fringes at a path difference 0, a centred beam: the central difference is 0 at any step, and says nothing of the
    step that the second derivative needs."""
    g, c = EVEN[name]
    for r in (0.2, 0.01, 1e-3):
        q, texts = warned(lambda: one(lambda t: g(t / w), 0.0, r * w))
        assert q.std == 0 and (texts or q.bias == approx(c * r * r / 2, rel=1e-2))
        # near the limit of the rounding; and at 1e-10, the former step sees a corner
        assert not texts or r == 1e-3 or (name, r) == ("1 - cos", 0.01) or w == 1e-10
        assert r == 1e-3 or q.bias == approx(c * r * r / 2, rel=1e-2)


@pytest.mark.parametrize("period", range(1, 41))
def test_fringes_of_value_zero(period):
    """2 sin², 0 at the centre, of period P1/n: the former step can see nothing, and the small ones see the curvature. For an
    odd n half the former step is on a top: a corner for the check, and a warning on a right result."""
    a = P1 / period / (2 * math.pi)
    for r in (0.02, 0.1):
        q, texts = warned(lambda: one(lambda t: 2 * math.sin(t / a / 2) ** 2, 0.0, r * a))
        assert q.bias == approx(r * r / 2, rel=1e-2) and (period % 2 or not texts)


def test_an_even_function_at_zero_beside_others():
    lam, sd = 5e-7, 2e-8
    want = -0.5 * (2 * math.pi * sd / lam) ** 2
    m = ec.Model(order=2)
    d, wave = m.input(0.0, std=sd, bias=0.0), m.input(lam, std=1e-9, bias=0.0)
    assert silent(lambda: ec.wrap(lambda d, v: math.cos(2 * math.pi * d / v))(d, wave)).bias == approx(want, rel=1e-3)
    a, b = silent(lambda: ec.wrap(lambda d: (math.cos(2 * math.pi * d / lam), math.sin(2 * math.pi * d / lam)), n_outputs=2)(d))
    assert a.bias == approx(want, rel=1e-3) and a.std == 0
    assert b.std == approx(2 * math.pi * sd / lam, rel=1e-6) and abs(b.bias) < 1e-6 * b.std
    x, y = m.input(0.0, std=1e-6, bias=0.0), m.input(0.0, std=1e-6, bias=0.0)
    q = silent(lambda: ec.wrap(lambda x, y: math.exp(-2 * (x * x + y * y) / 2e-5 ** 2))(x, y))
    assert q.bias == approx(-0.01, rel=1e-3)


@pytest.mark.parametrize("name", ["cos", "gauss", "Lorentz"])
@pytest.mark.parametrize("r", [1e-6, 1e-5, 1e-4])
def test_the_exact_top_of_a_narrow_resonance(name, r):
    """The same at x ≠ 0: a width near the small step 6e-6 |x| itself; the curvatures of the two small steps are compared."""
    g, c = EVEN[name]
    for x in (0.1, 5e-7):
        w = x * r
        for q in (1e-3, 0.01):
            for base in (0.0, 100.0):
                z, texts = warned(lambda: one(lambda t: base + g((t - x) / w), x, q * w))
                assert texts or z.bias == approx(c * q * q / 2, rel=1e-2)


@pytest.mark.parametrize("q", [1e-4, 1e-2])
def test_a_rounded_value_does_not_choose_a_smaller_step(q):
    """Values rounded to 1e-7: the standard deviation is right, and the bias is right or in doubt."""
    c = 1 - math.tanh(1) ** 2
    for g, x, s, b in ((lambda u: math.exp(-u * u), 1e-4, 2 / math.e, 1 / math.e), (math.tanh, 3.7e-5, c, -c * math.tanh(1)),
                       (lambda u: 1 / u, 1e-4, 1.0, 1.0)):
        z, texts = warned(lambda: one(lambda t: round(g(t / x), 7), x, q * x))
        assert texts and z.std == approx(s * q, rel=1e-2)
        assert z.bias == approx(b * q * q, rel=2e-2) or any("Hessian" in t for t in texts)


@pytest.mark.parametrize("period", [1, 2, 3, 7])
def test_fringes_whose_period_divides_the_step(period):
    """The former step sees a constant function: the small steps see its curvature."""
    lam = P1 / period
    for f, sign in ((lambda t: math.cos(2 * math.pi * t / lam), -1), (lambda t: 1 - math.cos(2 * math.pi * t / lam), 1)):
        q, texts = warned(lambda: one(f, 0.0, 0.02 * lam))
        assert texts or q.bias == approx(sign * 0.5 * (0.04 * math.pi) ** 2, rel=1e-2)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("x0", [1e-9, 1e-6, 5e-6, 2e-5])
def test_a_corner_at_a_small_argument(x0, order):
    """G56 for σ < |x| ≤ 6e-6, where the former step is not tried: the jump was compared with a rounding error."""
    for f in (lambda t: min(t, x0), lambda t: max(t - x0, 0.0), lambda t: abs(t - x0),
              lambda t: x0 + (t - x0) * (3 if t > x0 else 1)):
        for r in (1e-3, 0.01, 0.1):
            _, texts = warned(lambda: one(f, x0, r * x0, order))
            assert any("one-sided" in s for s in texts)
    m = ec.Model(order=order)
    _, texts = warned(lambda: ec.wrap(max)(m.input(x0, std=0.01 * x0), m.input(x0, std=0.01 * x0)))
    assert any("one-sided" in s for s in texts)


@pytest.mark.parametrize("r", [1e-6, 1e-5, 1e-4])
def test_a_curvature_lost_in_the_rounding(r):
    """An argument far below the scale of the function: the bias is right to 1e-6 standard deviation, or a warning is given."""
    for f, c in ((lambda u: (1 + u) ** 3, 3.0), (lambda u: math.sqrt(1 + u * u), 0.5), (math.cos, -0.5),
                 (lambda u: 1 / (1 + u), 1.0)):
        for a in (1e-8, 1e-6):
            q, texts = warned(lambda: one(lambda t: f(t / a), r * a, 0.3 * r * a))
            assert texts or abs(q.bias - c * (0.3 * r) ** 2) <= 1e-2 * abs(c) * (0.3 * r) ** 2 + 1e-6 * q.std


def test_a_rounded_output_seen_by_the_former_step_only():
    """The pH with 3 decimals: the small steps see a constant, and the former step leaves the domain of the logarithm."""
    q, texts = warned(lambda: one(lambda c: round(-math.log10(c), 3), 3e-6, 3e-9, order=1))
    assert texts or q.std == approx(1e-3 / math.log(10), rel=1e-2)
    q, texts = warned(lambda: one(lambda t: round(1e3 * t, 2), 1e-6, 1e-8, order=1))
    assert q.std == 0 and "rounds its result" in texts[0]


def test_a_narrow_plateau_and_a_narrow_line():
    """The message names the plateau; and silence where only the comparison of the two small steps differs a little."""
    _, texts = warned(lambda: one(lambda t: max(abs(t - 1e-5) - 1e-8, 0.0), 1e-5, 1e-9, order=1))      # a narrow plateau
    assert "a derivative 0 is right" in texts[0] and any("one-sided" in t for t in texts)
    q = silent(lambda: one(lambda t: 1 / (1 + ((t - 5e-7) / 5e-9 + 1) ** 2), 5e-7, 5e-12, order=1))
    assert q.std == approx(5e-4, rel=1e-6)


def test_a_step_of_a_rounded_output_centred_on_the_point():
    """The Kelvin equation to 3 digits: for the volume, the former step crosses two steps of the output, one on each side,
    and the small ones none. The standard deviation is wrong by 4 %."""
    m = ec.Model(order=1)
    x = [m.input(v, std=s) for v, s in ((0.04852993193276051, 0.001691624519777031), (1.8548222561135627e-05, 1.1183e-06),
                                        (1.5211712694673046e-08, 2.2927e-10))]
    _, texts = warned(lambda: ec.wrap(lambda g, V, r: float(f"{math.exp(2 * g * V / (r * 8.314 * 298.0)):.3g}"))(*x))
    assert texts


def test_no_doubt_about_a_negligible_term():
    """The doubt on a term that cannot move the result is not told; it is for the same term alone."""
    m = ec.Model(order=2)
    x = [m.input(v, std=s, bias=0.0) for v, s in ((5.6e-9, 1e-11), (-2.9e8, 3e5), (460.0, 1.0))]
    q = silent(lambda: ec.wrap(lambda a, b, c: a * b * c)(*x))
    assert q.std == approx(5.6e-9 * 2.9e8 * 460 * math.hypot(1e-11 / 5.6e-9, 3e5 / 2.9e8, 1 / 460), rel=1e-6)
    m = ec.Model(order=1)
    a, b, c = m.input(8.3e-8, std=3e-10), m.input(460.0, std=1.0), m.input(3.8e7, std=4e4)
    assert silent(lambda: ec.wrap(lambda a, b, c: a * b + c)(a, b, c)).std == approx(4e4, rel=1e-9)
    assert silent(lambda: one(lambda t: math.exp(-t / 1e-4), 1e-10, 1e-13)).std == approx(1e-9, rel=1e-4)
    m = ec.Model(order=2)                                           # the halving of a tiny second derivative
    silent(lambda: ec.wrap(lambda p, q, T: 0.34 + 8.314 * T / (2 * 96485.0) * math.log(p / q))(
        *[m.input(v, std=0.1 * v, bias=0.0) for v in (1e-3, 5e-2, 298.0)]))
    m = ec.Model(order=1)
    _, texts = warned(lambda: ec.wrap(lambda b: 8.3e-8 * b + 3.8e7)(m.input(460.0, std=1.0)))
    assert len(texts) == 1 and "lost in the rounding" in texts[0]


def test_the_advice_on_the_hessian_ends():
    _, texts = warned(lambda: one(lambda t: round(math.sin(t), 8), 0.7, 0.01))
    assert any("Hessian" in s and "if this warning persists" in s for s in texts)


# ---------------------------------------------------------------------------------------------------------------------
# The range x ± σ, that the error calculus is about, confirms the small step kept
# ---------------------------------------------------------------------------------------------------------------------
def weak_acid(tol):
    """pH = -log10(y √(Ka c)), the reduced unknown y by a bisection of relative tolerance ``tol``."""
    def ph(Ka, c):
        s = math.sqrt(Ka * c)
        lo, hi = 1e-9, 1.0
        while hi - lo > tol * hi:
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if mid * mid * c + s * mid - c > 0 else (mid, hi)
        return -math.log10(0.5 * (lo + hi) * s)
    return ph


def weak_acid_std(Ka, c, rel):
    """Closed form: h = (√(Ka² + 4 Ka c) - Ka)/2."""
    r = math.sqrt(Ka * Ka + 4 * Ka * c)
    h = (r - Ka) / 2
    return math.hypot(((Ka + 2 * c) / r - 1) / 2 * Ka, Ka / r * c) * rel / h / math.log(10)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("Ka, c, rel, tol", [(6.5e-4, 1e-3, 1e-3, 1e-4), (6.5e-4, 1e-3, 1e-3, 1e-3), (1.8e-4, 2e-4, 1e-2, 1e-4)])
def test_a_solver_that_stops_at_the_same_unknown(Ka, c, rel, tol, order):
    """At the small steps the bisection gives the same y, and the differences see the explicit √(Ka c) only: they confirm
    each other, 6 to 8 % off. The former step, or the range of the errors, sees the unknown move: a warning."""
    m = ec.Model(order=order)
    x = [m.input(v, std=rel * v) for v in (Ka, c)]
    _, texts = warned(lambda: ec.wrap(weak_acid(tol))(*x))
    assert any(t.startswith("numerical gradient: along") for t in texts)
    with pytest.raises(ec.NumericalDerivativeError):
        ec.wrap(weak_acid(tol), strict=True)(*x)
    q, _ = warned(lambda: ec.wrap(weak_acid(1e-13))(*x))                     # the remedy of the message
    assert q.std == approx(weak_acid_std(Ka, c, rel), rel=1e-3)


def test_loose_solvers_are_seldom_wrong_and_silent():
    """300 of them: the unknown can stay the same over the range of the errors as well, nothing can tell it then."""
    rng, wrong = np.random.default_rng(11), 0
    for _ in range(300):
        Ka, c, tol, rel = (10 ** float(rng.uniform(*b)) for b in ((-5, -2), (-5, -2), (-6, -2.5), (-3, -1)))
        m = ec.Model(order=1)
        q, texts = warned(lambda: ec.wrap(weak_acid(tol))(m.input(Ka, std=rel * Ka), m.input(c, std=rel * c)))
        wrong += not texts and abs(q.std / weak_acid_std(Ka, c, rel) - 1) > 1e-2
    assert wrong <= 6


@pytest.mark.parametrize("x, rel", [(3e-9, 0.05), (3e-6, 0.3), (2e-3, 1e-4)])
def test_the_range_of_the_errors_does_not_accuse_a_curvature(x, rel):
    """The slope over x ± σ of a power differs from the derivative by (p-1)(p-2)/6·(σ/x)²: no warning for -3 ≤ p ≤ 6."""
    for p in (-3, -1, 0.5, 1.5, 3, 6):
        q = silent(lambda: one(lambda t: (t / x) ** p, x, rel * x, order=1))
        assert q.std == approx(abs(p) * rel, rel=1e-6)


def test_the_small_steps_are_small():
    """No displaced point beyond the former step, but those at one standard deviation; |a| at 1e-3 ± 0.1 is not a corner."""
    for x, sd in ((1e-3, 0.1), (0.0, 0.1), (0.0, 1e-3), (0.5, 0.4)):
        seen = []
        one(recorded(lambda t: 1 + t, seen), x, sd)
        assert max(min(abs(t - x), abs(abs(t - x) - sd)) for t, in seen) <= 1.001 * (P1 + P2)


def test_a_half_life_in_other_units():
    """5 (1 - exp(-t/a)), a far smaller or far larger than 1: right, with or without a warning."""
    for a in map(float, np.geomspace(1e-12, 1e3, 31)):
        for u in (1e-3, 0.1, 1.0, 3.0):
            for rel in (1e-4, 0.01):
                q, texts = warned(lambda: one(lambda t: 5 * (1 - math.exp(-t / a)), u * a, rel * u * a, order=1))
                assert q.std == approx(5 * math.exp(-u) * u * rel, rel=1e-2), (a, u, rel, texts)


def test_a_small_effect_on_a_large_value():
    """1 + a tanh(t/L), L = 1e-8: the small steps read the slope with the rounding of 1. An error of 1 % is never silent,
    also when the two small steps are close to each other within this rounding; at order 2 the Hessian is named,
    or the bias is lost, 0, with the warning on the gradient."""
    quiet = 0
    for a in map(float, np.geomspace(1e-10, 10, 111)):
        for x in (1e-8, 1.7e-8):
            q, texts = warned(lambda: one(lambda t: 1 + a * math.tanh(t / 1e-8), x, 5e-10, order=1))
            assert texts or q.std == approx(0.05 * a * sech2(x / 1e-8), rel=1e-2), (a, x)
            quiet += not texts and a > 0.09                # between two points of the grid: 0.1 can be rounded below 0.1
            q, texts = warned(lambda: one(lambda t: 1 + a * math.tanh(t / 1e-8), x, 5e-10))
            bias = -a * math.tanh(x / 1e-8) * sech2(x / 1e-8) * 0.0025
            assert any("Hessian" in t for t in texts) or q.bias == approx(bias, rel=1e-2) or texts and q.bias == 0, (a, x)
    assert quiet == 42                                                       # all, for an effect of the size of the value


# ---------------------------------------------------------------------------------------------------------------------
# The advice with its figures, a scale shorter than the argument, and the other options of wrap


@pytest.mark.parametrize("x, sd", [(2e-4, 6e-6), (1e-3, 3e-5), (5e-3, 1.5e-4)])
def test_a_scale_a_few_times_shorter_than_the_argument(x, sd):
    """The curvature over ±σ (3 % of x) is that of the steps h, h/2 and K: a right result, and no warning."""
    q = silent(lambda: one(lambda t: math.tanh(t / (0.3 * x)), x, sd, 1))
    assert q.std == approx(sech2(1 / 0.3) * sd / (0.3 * x), rel=1e-6)
    q = silent(lambda: one(lambda t: math.exp(-t / (0.1 * x)), x, sd, 1))
    assert q.std == approx(math.exp(-10) * sd / (0.1 * x), rel=1e-6)


@pytest.mark.parametrize("Ka, c, rel, tol", [(9.105e-4, 4.996e-3, 1.687e-2, 1.533e-3), (3.006e-3, 6.015e-3, 2.994e-2, 1.124e-3)])
def test_a_curvature_that_the_steps_do_not_follow_keeps_its_warning(Ka, c, rel, tol):
    """The values of a loose bisection do not follow the law in h²: the same allowance would hide a wrong result."""
    m = ec.Model(order=1)
    q, texts = warned(lambda: ec.wrap(weak_acid(tol))(m.input(Ka, std=rel * Ka), m.input(c, std=rel * c)))
    assert texts and abs(q.std / weak_acid_std(Ka, c, rel) - 1) > 1e-2


def test_the_step_advised_for_a_formula():
    """A line of half-width 5e-4 at 0.49975: warned without a step; 1/1000 of the width gives the result without a warning."""
    f = lambda t: 1 / (1 + ((t - 0.49975) / 5e-4) ** 2)  # noqa: E731
    _, texts = warned(lambda: one(f, 0.5, 5e-5, 1))
    assert "about 1/1000 of the scale over which it varies" in texts[0] and "not the error of the result" in texts[0]
    assert silent(lambda: one(f, 0.5, 5e-5, 1, step=5e-7)).std == approx(0.064, rel=1e-5)
    assert warned(lambda: one(f, 0.5, 5e-5, 1, step=5e-6))[1]
    for name in SHAPES:
        F, F1, F2 = SHAPES[name]
        for L in (1e-9, 1e-4, 0.1):                                           # a warning can remain: r^-12 varies over r/12
            q, texts = warned(lambda: one(lambda t: F(t / L), 1.3 * L, 0.02 * L, step=1e-3 * L))
            assert not texts or name in ("inverse cube", "Lennard-Jones")
            assert q.std == approx(abs(F1(1.3)) * 0.02, rel=1e-3) and q.bias == approx(0.5 * F2(1.3) * 4e-4, rel=1e-2)


def test_the_step_advised_for_a_table():
    """An index tabulated every 10 nm, the wavelength in metres: right, except at a node, where the table has a corner. A
    line tabulated every 0.001 nm near 632.8 nm: the step goes over several points, and the advice gives the slope."""
    grid = np.arange(400, 701, 10) * 1e-9
    index = 1.5 + 5e-15 / grid ** 2
    f = lambda t: float(np.interp(t, grid, index))  # noqa: E731
    slope = (index[19] - index[18]) / 1e-8                                    # between 580 and 590 nm
    for kw in ({}, {"step": 1e-11}):
        assert silent(lambda: one(f, 5.83e-7, 1e-9, 1, **kw)).std == approx(abs(slope) * 1e-9, rel=1e-6)
        assert "one-sided derivatives differ" in warned(lambda: one(f, 5.8e-7, 1e-9, 1, **kw))[1][0]
    fine = 632.8 + 1e-3 * np.arange(-30, 31)
    line = 1 / (1 + ((fine - 632.8) / 5e-3) ** 2)
    f, slope = (lambda t: float(np.interp(t, fine, line))), (line[34] - line[33]) / 1e-3  # noqa: E731
    q, texts = warned(lambda: one(f, 632.8033, 1e-4, 1))
    assert "interpolates a table" in texts[0] and "cubic spline" in texts[0] and abs(q.std / abs(slope) / 1e-4 - 1) > 0.05
    assert silent(lambda: one(f, 632.8033, 1e-4, 1, step=1e-6)).std == approx(abs(slope) * 1e-4, rel=1e-6)


L6 = 5e-8                                                                     # a length in metres


@pytest.mark.parametrize("n", [5, 8])
def test_more_than_four_arguments(n):
    """The rule is applied to each argument: a small one, among ordinary ones or among others of its size."""
    w = 1.0 + np.arange(n) / 7
    for small in ([2], [0, n - 1], list(range(n))):
        x = np.array([L6 if i in small else 1.0 + 0.1 * i for i in range(n)])
        unit = np.where(np.isin(np.arange(n), small), L6, 1.0)
        f = lambda *t: math.tanh(sum(a * b / u for a, b, u in zip(w, t, unit)) / 10)  # noqa: E731
        m = ec.Model(order=2)
        q = silent(lambda: ec.wrap(f)(*[m.input(v, std=0.02 * v, bias=0.0) for v in x]))
        u, s = float(w @ (x / unit)) / 10, 0.02 * x / unit * w / 10
        assert q.std == approx(sech2(u) * math.hypot(*s), rel=1e-6)
        assert q.bias == approx(-math.tanh(u) * sech2(u) * float(s @ s), rel=1e-3)


def test_one_array_with_a_small_element():
    f = lambda v: v[0] * math.tanh(v[1] / L6)  # noqa: E731
    m = ec.Model(order=2)
    x = [m.input(2.0, std=0.02, bias=0.0), m.input(0.7 * L6, std=0.03 * L6, bias=0.0)]
    a, b = silent(lambda: ec.wrap(f, array_input=True)(x)), silent(lambda: ec.wrap(lambda u, v: f([u, v]))(*x))
    assert (a.value, a.std, a.bias) == (b.value, b.std, b.bias)               # the same steps as with two arguments
    assert a.std == approx(math.hypot(0.02 * math.tanh(0.7), 2 * 0.03 * sech2(0.7)), rel=1e-6)


def test_strict_raises_where_the_check_warns_and_nowhere_else():
    noise = lambda t: math.tanh(t / L6) + 1e-3 * math.sin(1e12 * t / 3e-5)  # noqa: E731
    clean = lambda t: math.tanh(t / L6)  # noqa: E731
    for order in (1, 2):
        assert warned(lambda: one(noise, L6, 0.05 * L6, order))[1]
        with pytest.raises(ec.NumericalDerivativeError):
            one(noise, L6, 0.05 * L6, order, strict=True)
        a, b = one(clean, L6, 0.05 * L6, order, strict=True), one(clean, L6, 0.05 * L6, order)
        assert a.std == b.std == approx(sech2(1) * 0.05, rel=1e-6)


def test_without_check_a_wrong_result_gives_no_warning():
    """``check=False`` keeps the comparison of the steps, and so the numbers, right or wrong; it removes the warnings."""
    f = lambda t: round(math.tanh(t / L6), 4)  # noqa: E731
    for g in (f, lambda t: math.tanh(t / L6)):
        q, _ = warned(lambda: one(g, L6, 0.05 * L6))
        r = silent(lambda: one(g, L6, 0.05 * L6, check=False))
        assert (q.std, q.bias) == (r.std, r.bias)
    assert warned(lambda: one(f, L6, 0.05 * L6))[1]


def test_a_given_hessian_and_a_small_argument():
    """With ``hessian=`` alone, the gradient takes the small steps; with both derivatives, func is called once."""
    f, seen = (lambda t: math.tanh(t / L6)), []
    df, d2f = (lambda t: [sech2(t / L6) / L6]), (lambda t: [[-2 * math.tanh(t / L6) * sech2(t / L6) / L6 ** 2]])
    for kw, calls in (({"hessian": d2f}, None), ({"gradient": df, "hessian": d2f}, 1)):
        seen.clear()
        q = silent(lambda: one(recorded(f, seen), L6, 0.05 * L6, **kw))
        assert q.std == approx(sech2(1) * 0.05, rel=1e-6)
        assert q.bias == approx(-math.tanh(1) * sech2(1) * 0.05 ** 2, rel=1e-12)
        assert calls is None or len(seen) == calls


def test_the_certified_mode_takes_no_difference():
    """A small argument changes nothing there: without its derivatives, func is refused, and never differentiated."""
    m, seen = ec.Model(order=1, certified=True), []
    x = m.input(L6, std=0.05 * L6)
    with pytest.raises(ec.UncertifiedError, match="numerical derivatives are not certified"):
        ec.wrap(recorded(lambda t: t * t, seen))(x)
    q = ec.wrap(recorded(lambda t: t * t, seen), gradient=lambda t: [2 * t])(x)
    assert {t for t, in seen} == {L6} and q.std == approx(2 * L6 * 0.05 * L6, rel=1e-12)


@pytest.mark.parametrize("beta", [1e-10, -2e-9])
def test_the_bias_of_a_small_input(beta):
    """E[f(X)] − f(x) = f' β + f'' σ²/2: the bias β of the argument goes through the gradient, with no part in the steps."""
    m, s = ec.Model(order=2), 0.05 * L6
    q = silent(lambda: ec.wrap(lambda t: math.tanh(t / L6))(m.input(L6, std=s, bias=beta)))
    assert q.std == approx(sech2(1) * 0.05, rel=1e-6)
    assert q.bias == approx(sech2(1) * beta / L6 - math.tanh(1) * sech2(1) * 0.05 ** 2, rel=1e-3)


# ---------------------------------------------------------------------------------------------------------------------
# A constant around the point: an exact plateau, or values that are rounded or not converged
# ---------------------------------------------------------------------------------------------------------------------
def dead_zone(t):
    return 3 * (max(t - 1.03, 0.0) + min(t - 0.98, 0.0))


# a plateau of a piecewise linear function with a corner within one standard deviation, 0.1: f(u), u, derivatives
PLATEAUS = {
    "clip": (lambda u: float(np.clip(u, 1.05, 3.0)), [1.0], [0]),
    "min": (lambda u: 2.0 * min(u, 0.93), [1.0], [0]),
    "max of two": (lambda u, v: max(u, v), [1.0, 1.04], [0, 1]),
    "abs": (lambda u: max(abs(u - 1.0), 0.07), [1.0], [0]),
    "dead zone": (dead_zone, [1.0], [0]),
    "median": (lambda *u: float(np.median(u)), [1.0, 1.07, 0.91], [1, 0, 0]),
    "percentile": (lambda *u: float(np.percentile(u, 25)), [1.0, 1.06, 0.7, 1.4, 1.8], [1, 0, 0, 0, 0]),
    "table": (lambda u: float(np.interp(u, [0.0, 0.98, 1.04, 2.0], [0.0, 5.0, 5.0, 7.0])), [1.0], [0]),
}


@pytest.mark.parametrize("name", PLATEAUS)
@pytest.mark.parametrize("unit", [2e-3, 0.4, 1.0, 293.16])
def test_an_exact_plateau_gives_no_warning(name, unit):
    f, u, d = PLATEAUS[name]
    m = ec.Model(order=1)
    g = lambda *t: unit * f(*[v / unit for v in t])  # noqa: E731
    q = silent(lambda: ec.wrap(g)(*[m.input(v * unit, std=0.1 * unit) for v in u]))
    assert q.std == approx(0.1 * unit * math.hypot(*d), rel=1e-7)


def test_the_median_of_closer_values_keeps_a_warning():
    """A known limit: 1.03 - σ goes beyond 0.96 as well, the second corner, and the values there are not on a line that
    meets the constant. The result is right."""
    m = ec.Model(order=1)
    q, texts = warned(lambda: ec.wrap(lambda *u: float(np.median(u)))(*[m.input(v, std=0.1) for v in (1.0, 1.03, 0.96)]))
    assert q.std == approx(0.1, rel=1e-9) and len(texts) == 1


def frozen(f, stop):
    """An iteration that starts from the solution at u = 1, 1e-3 off, and returns it when ``stop`` accepts its residual."""
    start = f(1.0) + 1e-3
    return lambda u: start if stop(f(u) - start) else f(u)


# the derivative at u = 1 is not 0, but the values are constant around it
WRONG = {
    "2 decimals": lambda u: round(math.exp(u), 2),
    "1 decimal": lambda u: round(3 * u, 1),
    "floor": lambda u: math.floor(70 * u + 0.5) / 70,
    "single unit": lambda u: round(4.4 * u, 0),
    "started from the solution": frozen(math.exp, lambda r: abs(r) < 1e-2),
    "started, linear": frozen(lambda u: 2 * u, lambda r: abs(r) < 5e-3),
    "started, tight": frozen(lambda u: 2 * u, lambda r: abs(r) < 1.1e-3),
    "started, odd": frozen(lambda u: math.sinh(20 * (u - 1)), lambda r: abs(r) < 2e-2),
    "stops on one side": frozen(lambda u: 2 * u, lambda r: r < 5e-3),
    "stops on one side, tight": frozen(lambda u: 2 * u, lambda r: r < 1.1e-3),
    "stops on the other side": frozen(lambda u: -math.exp(u), lambda r: r < 1.5e-3),
}


@pytest.mark.parametrize("name", WRONG)
@pytest.mark.parametrize("unit", [0.4, 1.0, 293.16])
def test_a_constant_that_is_not_a_plateau_keeps_its_warning(name, unit):
    f = WRONG[name]
    q, texts = warned(lambda: one(lambda t: f(t / unit), unit, 0.1 * unit, 1))
    assert q.std == 0 and len(texts) == 1 and "lost in the rounding" in texts[0]


def test_the_corner_is_read_at_half_a_step():
    """A constant up to 1.85 steps from x, then, after a jump, a line that meets it at 1.1 steps. Half a step beyond this
    point the value is still the constant: no plateau. One step beyond, it would be on the line."""
    h = float(np.finfo(float).eps ** (1 / 3))
    q, texts = warned(lambda: one(lambda t: 1.0 if t - 1.0 < 1.85 * h else t - 1.1 * h, 1.0, 0.1, 1))
    assert q.std == 0 and len(texts) == 1


def test_a_plateau_does_not_hide_the_doubt_on_a_small_step():
    """The first output takes the small steps, which the range of the errors contradicts; the second is on a plateau."""
    Ka, c, rel = 9.105e-4, 4.996e-3, 1.687e-2
    edge = 1 + rel / 2
    flat = lambda a, b: max(a / Ka, edge) + max(b / c, edge)  # noqa: E731
    x = lambda: [m.input(v, std=rel * v) for m in [ec.Model(order=1)] for v in (Ka, c)]  # noqa: E731
    silent(lambda: ec.wrap(flat)(*x()))
    (q, _), texts = warned(lambda: ec.wrap(lambda a, b: (weak_acid(1.533e-3)(a, b), flat(a, b)), n_outputs=2)(*x()))
    assert len(texts) == 1 and abs(q.std / weak_acid_std(Ka, c, rel) - 1) > 1e-2


def test_a_plateau_does_not_hide_a_rounded_output():
    f = lambda t: (float(np.clip(t, 1.05, 3.0)), round(math.exp(t), 2))  # noqa: E731
    _, texts = warned(lambda: ec.wrap(f, n_outputs=2)(ec.Model(order=1).input(1.0, std=0.1)))
    assert len(texts) == 1
    silent(lambda: ec.wrap(lambda t: (f(t)[0], 2 * f(t)[0]), n_outputs=2)(ec.Model(order=1).input(1.0, std=0.1)))


def test_an_error_beyond_one_standard_deviation_is_no_confirmation():
    def f(t):
        if t > 1.2:
            raise ValueError("outside")
        return max(t, 1.05)
    assert len(warned(lambda: one(f, 1.0, 0.19, 1))[1]) == 1
    silent(lambda: one(f, 1.0, 0.1, 1))


def dip(t):
    return 1.0 if abs(t - 1.0) < 0.05 else 0.9 + 0.01 * t


def bump(t):
    return 1.0 if abs(t - 1.0) < 0.05 else 1.1 + 0.01 * t


@pytest.mark.parametrize("f, calls", [(lambda t: max(t, 1.05), 11), (dead_zone, 13), (lambda t: round(t, 1), 9), (dip, 9),
                                      (bump, 9), (lambda t: round(4 * t, 1), 10), (lambda t: 7.0, 7)])
def test_the_calls_when_the_value_does_not_change(f, calls):
    """5 without this check; 2 at x ± σ; then at most 3 on each side, 1 if the value does not change there. A line that
    does not meet the constant between h and σ stops the search: no point is far from x."""
    for kw, n in (({}, calls), ({"check": False}, 3)):
        seen = []
        warned(lambda: one(recorded(f, seen), 1.0, 0.1, 1, **kw))
        assert len(seen) == n and max(abs(t - 1.0) for t, in seen) < 0.125


# ---------------------------------------------------------------------------------------------------------------------
# What the checks do not see, with the remedies that the documentation gives
# ---------------------------------------------------------------------------------------------------------------------
def page(name):
    return " ".join((Path(__file__).resolve().parents[1] / "docs" / name).read_text(encoding="utf-8").split())


def relaxed(tol, alpha=0.03):
    """y = 3 t by an under-relaxed iteration that starts from the solution at t = 2."""
    def f(t):
        y = 6.0
        while abs(3 * t - y) >= tol * 6.0:
            y += alpha * (3 * t - y)
        return y
    return f


def test_a_slow_iteration_started_from_the_solution_looks_like_a_plateau():
    """It stops as soon as it enters its tolerance: a constant, then the line shifted by the tolerance."""
    assert silent(lambda: one(relaxed(1e-5), 2.0, 0.05, 1)).std == 0                             # wrong: 0.15
    assert silent(lambda: one(relaxed(1e-5), 2.0, 0.05, 2)).std == 0
    assert silent(lambda: one(relaxed(1e-12), 2.0, 0.05, 1)).std == approx(0.15, rel=1e-6)
    assert silent(lambda: one(relaxed(1e-5), 2.0, 0.05, 1, gradient=lambda t: [3.0])).std == approx(0.15, rel=1e-12)
    q, texts = warned(lambda: one(relaxed(1e-5, 0.5), 2.0, 0.05, 1))                             # a faster one is warned
    assert q.std == 0 and len(texts) == 1
    text = page("external-solver.md")                                        # the loop of the page, run as it is written
    loop = re.search(r"computed from y = 6 by `(while [^`]*)`, the standard deviation at t = 2 ± 0.05 is 0 instead of 0.15", text)[1]
    other = re.search(r"With the relative tolerance `([^`]*)` it is 0 as well, but with a warning", text)[1]

    def written(loop):
        def f(t):
            names = {"t": t, "y": 6.0}
            exec(loop, names)
            return names["y"]
        return f
    assert silent(lambda: one(written(loop), 2.0, 0.05, 1)).std == 0
    assert silent(lambda: one(written(loop.replace("6e-5", "1e-12")), 2.0, 0.05, 1)).std == approx(0.15, rel=1e-6)
    q, texts = warned(lambda: one(written(loop.replace("6e-5", other)), 2.0, 0.05, 1))
    assert q.std == 0 and len(texts) == 1


def test_a_small_term_on_a_large_one():
    """The second differences read the rounding of the sum: the bias, 0, comes out larger than the standard deviation."""
    f, T, sd = (lambda T: 1e7 * (1 + 1e-10 * T)), 0.4, 0.09
    q = silent(lambda: one(f, T, sd, 2))
    assert q.bias > 20 * q.std and 1.05 < q.std / 9e-5 < 1.1
    assert silent(lambda: one(f, T, sd, 1)).std == q.std                                         # wrong at order 1 as well
    assert f"{q.std:.1e} and a bias of {q.bias:.1e}, instead of 9.0e-05 and 0" in page("external-solver.md")
    q = silent(lambda: one(f, T, sd, 2, gradient=lambda T: [1e-3]))
    assert q.std == approx(9e-5, rel=1e-12) and q.bias == 0
    q = 1e7 + silent(lambda: one(lambda T: 1e-3 * T, T, sd, 2))                                  # the two terms apart
    assert q.std == approx(9e-5, rel=1e-9) and abs(q.bias) < 1e-8 * q.std


@pytest.mark.parametrize("f, slope", [(math.cos, math.sin), (lambda t: t * t + 1, lambda t: 2 * t)])
def test_a_standard_deviation_far_below_the_rounding_of_the_value(f, slope):
    """The limit of the guarantee: cos x and x² + 1 below 1e-9, where the error moves the value by less than 1e-18."""
    for order in (1, 2):
        assert silent(lambda: one(f, 1e-12, 1e-13, order)).std == 0
        for x in (1e-9, 1e-8, 1e-6):
            assert silent(lambda: one(f, x, 0.1 * x, order)).std == approx(0.1 * x * slope(x), rel=1e-2)
    assert "for x below 10⁻⁹" in page("GUARANTEES.md")
    assert "at x = 1e-12 ± 1e-13, it is 0 instead of 1e-25 or 2e-25" in page("external-solver.md")
    assert 1e-13 * slope(1e-12) == approx(2e-25 if f(2.0) == 5 else 1e-25, rel=1e-9)


@pytest.mark.parametrize("x", [1.0, 0.4, 1e-3])
def test_the_points_where_a_constant_is_read(x):
    """x ± the former step, and x ± the smallest one where small steps are tried; not x ± half of the former step."""
    seen, sd = [], 0.1 * x
    f = lambda t: 7.0 + (abs(abs(t - x) - 0.5 * P1) < 1e-3 * P1) + (abs(t - x) > 0.9 * sd)  # noqa: E731
    warned(lambda: one(recorded(f, seen), x, sd, 1))
    assert (x + sd,) in seen and (x - sd,) in seen


def rounded(f, unit):
    return lambda t: round(f(t) / unit) * unit


def test_a_rounded_output_that_one_standard_deviation_moves_too_little():
    """The advice of the message: a step larger than σ, which moves the result by 100 units (1000 at order 2), and stays
    below 1/10 of the scale of the function. Beyond this scale it is wrong."""
    f = lambda t: round(2.633 + 1.172e-4 * t, 10)  # noqa: E731
    x, sd, true = 4.103e-5, 1.07e-5, 1.172e-4 * 1.07e-5
    q, texts = warned(lambda: one(f, x, sd, 1))
    assert q.std == 0 and len(texts) == 1 and abs(f(x + sd) - f(x)) < 100e-10 < abs(f(x + 1e-4) - f(x))
    assert "If one standard deviation moves it less" in texts[0] and "below 1/10 of the scale" in texts[0]
    q = silent(lambda: one(f, x, sd, 1, step=1e-4))
    assert q.std == approx(true, rel=1e-2) and "`step=1e-4` gives the right 1.25e-9, instead of 0" in page("external-solver.md")
    assert f"{q.std:.2e}" == f"{true:.2e}" == "1.25e-09"
    for x in (2e-6, 0.03, 5.0):                                              # exp(u) at u = 0.8: the scale is L = x / 0.8
        L, sd, e = x / 0.8, 1e-3 * x, math.exp(0.8)
        s1, b2 = 0.8e-3 * e, 0.5 * e * 0.8e-3 ** 2
        for order, units in ((1, 100), (2, 1000)):
            f = rounded(lambda t: math.exp(t / L), 0.09 * e / units / 1.1)
            assert abs(f(x + sd) - f(x)) < 0.02 * abs(f(x + 0.09 * L) - f(x))
            q, _ = warned(lambda: one(f, x, sd, order, step=0.09 * L))
            assert q.std == approx(s1, rel=1e-2) and (order == 1 or abs(q.bias - b2) < 0.01 * s1)
            if order == 2:                                                   # a rounded gradient: its own units
                g = rounded(lambda t: math.exp(t / L) / L, 0.09 * e / L / 1100)
                q, _ = warned(lambda: one(f, x, sd, 2, gradient=lambda t: [g(t)], step=0.09 * L))
                assert abs(q.bias - b2) < 0.01 * b2
            q, _ = warned(lambda: one(f, x, sd, order, step=0.75 * L))
            assert abs(q.std / s1 - 1) > 0.05


def test_the_two_numbers_of_a_warning_are_written_differently():
    """1e-06 > 1e-06 said nothing: as many digits as it takes."""
    x = 5.00001
    seen = []
    for sd in (4e-7 * x, 2e-6, 2.1e-6, 3e-6, 1e-5):
        q, texts = warned(lambda: one(lambda t: math.log(t - 5), x, sd, 1, step=0.01 * sd))
        assert q.std == approx(sd / 1e-5, rel=1e-4) and len(texts) == 1
        gap, rtol = re.search(r"relative gap (\S+) > (\S+) ", texts[0]).groups()
        assert gap != rtol and float(gap) > float(rtol) == 1e-6
        seen.append(len(gap))
    assert min(seen) <= len("2.25e-06") < max(seen)                          # 3 digits where they are enough


@pytest.mark.parametrize("f", [math.sin, math.exp, math.log, lambda t: 1 / t, lambda t: 1e3 + t * t], ids=["sin", "exp", "log", "1/t", "1000 + t²"])
@pytest.mark.parametrize("x", [(1.7,), (5.485,), (19.5,), (2.4, 74.0), (0.3, 12.0), (0.3, 1e-3)])
def test_a_smooth_function_gives_no_warning_at_order_two(f, x):
    """Large arguments, small ones, and both: the gap between two steps is not a doubt for a large argument."""
    m = ec.Model(order=2)
    x = [v / 10 if f is math.exp and v > 10 else v for v in x]
    q = silent(lambda: ec.wrap(lambda *t: sum(map(f, t)))(*[m.input(v, std=0.02 * v, bias=0.0) for v in x]))
    assert q.std > 0


def test_two_outputs_keep_their_own_steps_in_the_mixed_derivatives():
    """The first output needs the small steps, the second keeps the former one: each has its own row."""
    u, sd, rho = 5e-8, 2.5e-9, 0.6
    m = ec.Model(order=2)
    a, b = m.correlated([u, u], std=[sd, sd], corr=[[1, rho], [rho, 1]], bias=0.0)
    p, q = ec.wrap(lambda a, b: [math.tanh(a / u) * math.tanh(b / u), 1 + a + 2 * b], n_outputs=2)(a, b)
    t1, d1 = math.tanh(1), 1 - math.tanh(1) ** 2
    assert p.bias == approx((sd / u) ** 2 * (-2 * t1 * d1 * t1 + rho * d1 * d1), rel=1e-4)
    assert abs(q.bias) < 1e-6 * q.std and q.std == approx(sd * math.sqrt(5 + 4 * rho), rel=1e-6)


def test_the_shortcuts_of_the_usual_case_refuse_what_was_refused():
    """A float where a sequence is expected, and a list of gradients with a complex number in it."""
    a = ec.Model(order=1).input(2.0, std=0.1)
    with pytest.raises(ec.InputError):
        ec.wrap(lambda t: 2.0 * t, n_outputs=1)(a)
    for bad in ([1j], [2.0 + 0j]):
        with pytest.raises(ec.InputError, match="complex"):
            ec.wrap(lambda t: 2.0 * t, gradient=lambda t: bad)(a)


@pytest.mark.parametrize("scale", [1e-307, 1e-312])
def test_the_gap_of_a_warning_exceeds_its_threshold_for_tiny_values(scale):
    """The relative gap was divided by 1e-300 at least: 3e-15 > 0.001 for a derivative below 1e-300."""
    x = ec.Model(order=1).input(2.0, std=0.1)
    _, texts = warned(lambda: ec.wrap(lambda t: scale * math.tanh((t - 2) / 1e-5))(x))
    gaps = [re.search(r"relative gap (\S+) > (\S+) ", t) for t in texts]
    assert any(gaps) and all(0.01 < float(g[1]) < 10 for g in gaps if g)
