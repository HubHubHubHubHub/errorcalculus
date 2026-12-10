"""The thresholds of layer 3, fourth list of witnesses (0.3): a small positive density far from the origin, corners under a
smooth term, smooth functions at another scale or far from the origin. The expected values are exact."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding as rnd
from errorcalculus import structures as st
from errorcalculus.structures import FormEvaluation, Measure


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("a", [0.0, 1e3, 1e6, 1.7e9])
def test_small_positive_density_keeps_the_trace_after_a_translation(a, d, log):
    # p > 0 on the closed box, c elliptic: the minimal closure is H¹₀, and f is y(1 − y)… on the side x = a + 1
    if d == 3 and a not in (0.0, 1e3):
        pytest.skip("one translation is enough in dimension 3")
    lz = math.log(-math.expm1(-20.0) / 20.0)

    def p(x, *y):
        return -20 * (x - a) - lz if log else ec.exp(-20 * (x - a) - lz)

    def f(x, *y):
        out = (x - a) ** 2
        for t in y:
            out = out * t * (1 - t)
        return out

    c = [[1.0 if i == j else 0.3 for j in range(d)] for i in range(d)]
    S = st.ErrorStructure.from_density(p, lambda *x: c, support=((a, a + 1),) + ((0.0, 1.0),) * (d - 1), log=log,
                                       normalize=False)
    with pytest.raises(ec.BoundaryError, match="trace"):
        S.bias(f, at=(a + 0.3,) + (0.4,) * (d - 1), assume_in_domain=True)


def _form(points, weights):
    d = np.ndim(points[0]) and len(points[0])
    return FormEvaluation(Measure.atoms(points, weights),
                          (lambda u, v, x: np.sum(u.grad(x) * v.grad(x), axis=0)) if d else (lambda u, v, x: u.grad(x) * v.grad(x)),
                          core="C¹", quadrature=2)


@pytest.mark.parametrize("smooth", [lambda t: 0 * t, lambda t: 4096 * t * t, lambda t: -4096 * t * t, lambda t: 1e9 * t * t,
                                    lambda t: -16 * t * t, lambda t: ec.exp(10 * t), lambda t: 1e12 + 0 * t,
                                    lambda t: 1e5 * t, lambda t: ec.sin(1000 * t)])
def test_corner_under_a_smooth_term_is_refused(smooth):
    one, three = _form([0.0], [1.0]), _form([-10.0, 0.0, 10.0], [0.25, 0.5, 0.25])
    for F in (one, three):
        with pytest.raises(ec.NonDifferentiableError):
            F.energy(lambda x: np.sqrt(x * x) + smooth(x))
    with pytest.raises(ec.NonDifferentiableError):
        _form([(0.0, 0.0)], [1.0]).energy(lambda x, y: np.sqrt(x * x + y * y) + smooth(x) + smooth(y))


@pytest.mark.parametrize("a", [0.0, 1.0, 1e5, -3e7])
@pytest.mark.parametrize("width", [1e-5, 1.0, 1e3])
def test_smooth_through_a_square_root_at_any_place_and_scale(a, width):
    # √(t⁴/(1 + t²)) = t²/√(1 + t²), t = (x − a)/w: of class C^∞, of slope 0 at a
    if abs(a) * 2.0 ** -52 > 1e-4 * width:
        pytest.skip("the floats near a do not resolve the width")

    def f(x):
        t = (x - a) / width
        return np.sqrt(t ** 4 / (t * t + 1))

    I = _form([a], [1.0]).energy(f)
    assert I.value == 0.0 and I.status == "checked"
    J = _form([a], [1.0]).energy(lambda x: 1 + 3 * (x - a) + f(x))
    assert J.value == pytest.approx(4.5, rel=1e-12)


@pytest.mark.parametrize("f", [lambda x: 1e8 + np.sqrt(x ** 4), lambda x: 1e8 + np.sqrt(x * x)])
def test_not_shown_under_a_large_constant(f):
    # a limit: the rounding of 1e8 hides the small steps, the smooth function and the corner are both refused
    with pytest.raises(ec.NonDifferentiableError, match="not shown"):
        _form([0.0], [1.0]).energy(f)


def test_smooth_in_dimension_2():
    def f(x, y):
        r2 = (x - 1000) ** 2 + y * y
        return np.sqrt(r2 * r2 / (1 + r2)) + 2 * y

    assert _form([(1000.0, 0.0)], [1.0]).energy(f).value == pytest.approx(2.0, rel=1e-12)


def test_rounding_of_the_exponent_of_a_derivative():
    t = rnd.trace(lambda x: x ** 0.0001, rnd.inputs([1e-200]), 1)[0]
    assert t.eg[0] >= 4.8044e181                               # the error for the exponent 1/10000, with 100 digits


@pytest.mark.parametrize("edge", [0.0, 1e-9])
def test_the_traces_of_the_sides_are_read_once(edge):
    # the verdict does not depend on f: the calls of the density do not grow with the number of functions
    calls = [0]

    def p(x, y):
        calls[0] += 1
        return (x * (1 - x) + edge) * (y * (1 - y) + edge) / (1 / 6 + edge) ** 2

    S = st.ErrorStructure.from_density(p, lambda x, y: [[1.0, 0.3], [0.3, 1.0]], support=((0.0, 1.0),) * 2, normalize=False)

    def bias(k):
        n = calls[0]
        try:
            S.bias(lambda x, y: k + 0 * x, at=(0.3, 0.4), assume_in_domain=True)
        except ec.BoundaryError:
            pass
        return calls[0] - n

    bias(1.0)
    assert bias(2.0) <= 20
