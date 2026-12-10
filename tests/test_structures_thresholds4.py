"""The thresholds of layer 3, fourth list of witnesses (0.3): a small positive density far from the origin, corners under a
smooth term, large diffusions. The expected values are exact."""

import math
from fractions import Fraction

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
                                    lambda t: 1e5 * t, lambda t: 2e6 * t, lambda t: 1e12 * t,
                                    lambda t: ec.sin(1000 * t)])
def test_corner_under_a_smooth_term_is_refused(smooth):
    one, three = _form([0.0], [1.0]), _form([-10.0, 0.0, 10.0], [0.25, 0.5, 0.25])
    for F in (one, three):
        with pytest.raises(ec.NonDifferentiableError):
            F.energy(lambda x: np.sqrt(x * x) + smooth(x))
    with pytest.raises(ec.NonDifferentiableError):
        _form([(0.0, 0.0)], [1.0]).energy(lambda x, y: np.sqrt(x * x + y * y) + smooth(x) + smooth(y))


def test_singular_step_costs_no_extra_evaluation():
    calls = [0]

    def f(x):
        calls[0] += 1
        return np.sqrt(x ** 4)

    with pytest.raises(ec.NonDifferentiableError):
        _form([0.0], [1.0]).energy(f)
    assert calls[0] <= 4


@pytest.mark.parametrize("scale", [1e-160, 1.0, 1e160])
def test_trace_does_not_depend_on_the_scale_of_the_diffusion(scale):
    # p ~ √t on the sides, c elliptic: 1 is not in the closure of C¹_c, whatever the unit of c
    S = st.ErrorStructure.from_density(lambda x, y: np.sqrt(x * (1 - x) * y * (1 - y)) / (math.pi / 8) ** 2,
                                       lambda x, y: [[scale, scale / 2], [scale / 2, scale]], support=((0.0, 1.0),) * 2,
                                       normalize=False)
    assert S.assumptions["coordinates_in_domain"].status == "refuted"


@pytest.mark.parametrize("p, slope", [(0, 0.0), (1, 1.0)])
def test_exact_powers_of_a_subnormal_have_a_finite_bound(p, slope):
    t = rnd.trace(lambda x: x ** p, rnd.inputs([1e-310]), 1)[0]
    assert t.g[0] == slope and math.isfinite(t.eg[0])


@pytest.mark.parametrize("p", [2.0 ** 54, -2.0 ** 54, 0.1, 1e-4, -1.3, 0.5, 1.1, 3.7, 1e6 + 0.1, -5.0, 2.0 ** 53, 0.0])
def test_rounding_of_p_minus_1(p):
    assert abs(Fraction(p) - 1 - Fraction(p - 1.0)) <= Fraction(rnd._rest(p))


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
