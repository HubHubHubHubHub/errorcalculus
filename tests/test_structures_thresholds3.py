"""The thresholds of layer 3, third list of witnesses (0.3): singular steps of the chain rule, inverses that oscillate, densities that vanish on a side, functions that are not monotone on the interval of their argument. The expected
values are exact (closed forms in the comments)."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding as rnd
from errorcalculus import structures as st
from errorcalculus.limits import Law
from errorcalculus.structures import FormEvaluation, Measure

INF = math.inf
SQ = ((0.0, 1.0), (0.0, 1.0))


def _form(P, q=6):
    return FormEvaluation(P, lambda u, v, x: u.grad(x) * v.grad(x), core="C¹, polynomials included", quadrature=q)


# --- the chain rule through √ at 0 --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f, same, energy", [
    (lambda x: np.sqrt(x ** 4), lambda x: x * x, 2.0), (lambda x: np.hypot(x * x, 0 * x), lambda x: x * x, 2.0),
    (lambda x: x + np.sqrt(0 * x), lambda x: x, 0.5), (lambda x: 3 * x + ec.sqrt(x ** 4), lambda x: 3 * x + x * x, 6.5)])
def test_smooth_through_a_singular_step_is_refused_with_advice(f, same, energy):
    # a limit: u = 0 and du = 0 at 0 for x⁴ as for x²; ½E[4X²] = 2 and ½E[(3 + 2X)²] = 6.5 under N(0, 1)
    F = _form(Measure.law(Law.normal()))                       # the check rule of 3 nodes has the node 0
    with pytest.raises(ec.NonDifferentiableError, match="write it without this step"):
        F.energy(f)
    I = F.energy(same)
    assert I.status == "checked" and I.value == pytest.approx(energy, rel=1e-13)


@pytest.mark.parametrize("f", [lambda x: np.sqrt(x * x), lambda x: 1e8 + np.sqrt(x * x), lambda x: x + ec.sqrt(x * x),
                               lambda x: 1e-9 * np.sqrt(x * x), lambda x: np.sqrt(x * x + x ** 4)])
def test_corner_written_as_a_square_root_is_refused(f):
    with pytest.raises(ec.NonDifferentiableError):
        _form(Measure.law(Law.normal())).energy(f)


# --- inverses that cannot be traced ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("amplitude, pulsation", [(1e-3, 1e6), (1e-6, 1e9), (1e-8, 1e12)])
def test_inverse_that_oscillates_is_refused(amplitude, pulsation):
    y = math.pi / (2 * pulsation)
    with pytest.raises(ec.TransportError):
        S = st.ornstein_uhlenbeck().image(lambda x: x, inverse=lambda t: t + amplitude * math.sin(pulsation * t),
                                          support=(-INF, INF))
        S.density(at=y)


@pytest.mark.parametrize("y", [1e-14, 1e-12, 1e-10, 1e-8, 1e-3, 2.0])
def test_inverse_with_a_hidden_cancellation_near_the_end(y):
    S = st.multiplicative("exponential", alpha=1.0).image(ec.log1p, inverse=lambda t: math.exp(t) - 1, support=(0.0, INF))
    assert S.density(at=y) == pytest.approx(math.exp(y - math.expm1(y)), rel=1e-10)


# --- the trace where the density vanishes -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("rho", [0.0, 0.5])
@pytest.mark.parametrize("power, refuted", [(0.5, True), (1.0, False), (1.5, False)])
def test_trace_where_the_density_vanishes_on_the_side(power, refuted, rho):
    # p ~ t^α, c elliptic: ∫dt/p < ∞ if and only if α < 1; then 1 is not in the closure of C¹_c
    Z = (math.gamma(power + 1) ** 2 / math.gamma(2 * power + 2)) ** 2
    S = st.ErrorStructure.from_density(lambda x, y: (x * (1 - x) * y * (1 - y)) ** power / Z,
                                       lambda x, y: [[1.0, rho], [rho, 1.0]], support=SQ, normalize=False)
    assert S.assumptions["coordinates_in_domain"].status == ("refuted" if refuted else "not established")
    if refuted:
        with pytest.raises(ec.BoundaryError, match="trace"):
            S.bias(lambda x, y: 1.0 + 0 * x, at=(0.3, 0.4), assume_in_domain=True)
    else:
        assert S.bias(lambda x, y: 1.0 + 0 * x, at=(0.3, 0.4), assume_in_domain=True) == 0.0


def test_trace_where_the_density_is_zero_up_to_the_rounding():
    # sin(πx) is 1.2e-16 at x = 1, not 0: p ~ t there too, no trace
    S = st.ErrorStructure.from_density(lambda x, y: ec.sin(math.pi * x) * ec.sin(math.pi * y),
                                       lambda x, y: [[1.0, 0.0], [0.0, 1.0]], support=SQ)
    assert S.assumptions["coordinates_in_domain"].status == "not established"


def test_small_density_on_a_side_keeps_the_trace():
    Z = -math.expm1(-20.0) / 20.0                              # p(1, y) = 2e-9 p(0, y): small, and not 0
    S = st.ErrorStructure.from_density(lambda x, y: ec.exp(-20 * x) / Z, lambda x, y: [[1.0, 0.0], [0.0, 1.0]], support=SQ,
                                       normalize=False)
    with pytest.raises(ec.BoundaryError, match="x0 = 1.0"):
        S.bias(lambda x, y: x ** 2 * y * (1 - y), at=(0.3, 0.4), assume_in_domain=True)


# --- bounds -----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f, value, slope", [
    (np.cos, math.cos(2.0), -math.sin(2.0)), (np.sin, math.sin(2.0), math.cos(2.0)),
    (np.tanh, math.tanh(2.0), 1 - math.tanh(2.0) ** 2), (np.arctan, math.atan(2.0), 0.2),
    (np.cosh, math.cosh(2.0), math.sinh(2.0)), (lambda t: np.hypot(t, 1.0), math.sqrt(5.0), 2 / math.sqrt(5.0)),
    (lambda t: np.arctan2(1.0, t), math.atan2(1.0, 2.0), -0.2), (lambda t: t ** 4, 16.0, 32.0)])
def test_bounds_of_functions_that_are_not_monotone(f, value, slope):
    out = rnd.trace(lambda x: f((x + 2.0 ** 54) - 2.0 ** 54), rnd.inputs([2.0]), 1)      # the argument is 0, or 4, for 2
    assert out is not None
    assert abs(out[0].v - value) <= out[0].e and abs(out[0].g[0] - slope) <= out[0].eg[0]


def test_no_bound_across_a_pole():
    assert rnd.trace(lambda x: np.tan((x + 2.0 ** 54) - 2.0 ** 54), rnd.inputs([2.0]), 1) is None


def test_rounding_of_a_constant_exponent_enters_the_gradient():
    t = rnd.trace(lambda x: x ** 1.1, rnd.inputs([1e-100]), 1)[0]
    assert t.eg[0] >= 2.2542e-24                               # the slope for the exponent 11/10, with 80 digits
