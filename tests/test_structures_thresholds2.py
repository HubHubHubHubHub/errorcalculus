"""The thresholds of the images and of the boxes, second list of witnesses (0.3): rounding bounds after a cancellation,
bounds that are not finite, the trace of a form whose diffusion vanishes on a side, functions that cannot be traced, boxes
far from the origin, sheared images. The expected values are exact (closed forms in the comments)."""

import math
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding as rnd
from errorcalculus import structures as st

INF = math.inf
SQ = ((0.0, 1.0), (0.0, 1.0))


def _one(x, y):
    return 1.0 + 0.0 * x


def _eye(x, y):
    return [[1.0, 0.0], [0.0, 1.0]]


def _trace(f, *x):
    out = rnd.trace(f, rnd.inputs(list(x)), 1)
    return None if out is None else out[0]


# --- the bounds ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f, value, slope", [
    (lambda x: ((x + 1) - 1) * ((x + 1) - 1), lambda x: x * x, lambda x: 2 * x),
    (lambda x: ((x + 1) - 1) ** 2, lambda x: x * x, lambda x: 2 * x),
    (lambda x: ((x + 1) - 1) ** 3, lambda x: x ** 3, lambda x: 3 * x * x),
    (lambda x: ((x + 1) - 1) / (2 + x), lambda x: x / (2 + x), lambda x: 2 / (2 + x) ** 2),
    (lambda x: abs((x + 1) - 1), abs, lambda x: Fraction(1 if x > 0 else -1)),
    (lambda x: np.maximum((x + 1) - 1, 1 - (x + 1)), abs, lambda x: Fraction(1 if x > 0 else -1))])
@pytest.mark.parametrize("x", [2.0 ** -54, -(2.0 ** -54), 3 * 2.0 ** -53])
def test_bounds_after_a_cancellation(f, value, slope, x):
    t, q = _trace(f, x), Fraction(x)
    assert abs(Fraction(t.v) - value(q)) <= Fraction(t.e)
    assert abs(Fraction(float(t.g[0])) - slope(q)) <= Fraction(float(t.eg[0]))


def test_a_comparison_within_the_rounding_gives_no_bound():
    assert _trace(lambda x: 1.0 if x + 1 > 1 else 0.0, 2.0 ** -54) is None
    assert _trace(lambda x: 1.0 * x if x + 1 > 1 else 0.0, 0.5).v == 0.5


def test_traced_values_are_those_of_the_ufuncs():
    t = _trace(lambda x: np.arctan2(np.maximum(x, 0.0), -1.0), -0.0)
    assert t is None or t.v == float(np.arctan2(np.maximum(-0.0, 0.0), -1.0))


# --- flux ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [lambda x, y: x, lambda x, y: x + ec.sqrt(y - y), lambda x, y: x + ec.sqrt(0 * y),
                               lambda x, y: x + ec.hypot(y - y, y - y)])
def test_flux_with_a_bound_that_is_not_finite(f):
    S = st.ErrorStructure.from_density(_one, _eye, support=SQ, assume=("reflecting_closure",))
    with pytest.raises((ec.BoundaryError, ec.DomainError)):
        S.bias(f, at=(0.3, 0.4), assume_in_domain=True)


# --- trace --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("power, refuted", [(0.5, True), (0.9, True), (1.0, False), (2.0, False)])
def test_trace_where_the_diffusion_vanishes_on_the_side(power, refuted):
    # c = t^α near the side: ∫ dt/c < ∞ if and only if α < 1, and then |u|² ≤ ∫c u′² ∫1/c: 1 is not in the closure of C¹_c
    S = st.ErrorStructure.from_density(_one, lambda x, y: [[(x * (1 - x)) ** power, 0.0], [0.0, (y * (1 - y)) ** power]],
                                       support=SQ)
    assert S.assumptions["coordinates_in_domain"].status == ("refuted" if refuted else "not established")
    if refuted:
        with pytest.raises(ec.BoundaryError, match="trace"):
            S.bias(lambda x, y: 1.0 + 0 * x, at=(0.3, 0.4), assume_in_domain=True)
    else:
        assert S.bias(lambda x, y: 1.0 + 0 * x, at=(0.3, 0.4), assume_in_domain=True) == 0.0


# --- functions that cannot be traced ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("inverse", [lambda y: math.exp(y) - 1, lambda y: float(np.exp(float(y)) - 1), math.expm1,
                                     lambda y: ec.exp(y) - 1])
def test_inverse_with_a_hidden_cancellation(inverse):
    S = st.multiplicative("exponential", alpha=1.0).image(ec.log1p, inverse=inverse, support=(0.0, INF))
    for y in (1e-10, 3e-9, 0.7):                              # p_Y(y) = exp(y − expm1(y))
        assert S.density(at=y) == pytest.approx(math.exp(y - math.expm1(y)), rel=1e-5 if y < 1e-8 else 1e-12)


def test_wrong_inverse_that_cannot_be_traced():
    E = st.multiplicative("exponential", alpha=1.0)
    with pytest.raises(ec.TransportError):
        E.image(ec.log1p, inverse=lambda y: math.exp(y) - 1 + 1e-6, support=(0.0, INF))
    S = E.image(ec.log1p, inverse=lambda y: math.exp(y) - 1 + (1e-6 if y == 0.25 else 0.0), support=(0.0, INF))
    with pytest.raises(ec.TransportError):
        S.density(at=0.25)


# --- sheared images ------------------------------------------------------------------------------------------------------------
def test_inversion_is_read_in_the_directions_of_the_source():
    P = st.product(st.ornstein_uhlenbeck(), st.ornstein_uhlenbeck())
    k = 1e8

    def image(err):
        return P.image(lambda x, y: (x + k * y, y),
                       inverse=lambda u, v: (u - k * v + (err if u == 0 and v == 0 else 0.0), v),
                       support=((-INF, INF), (-INF, INF)))

    with pytest.raises(ec.TransportError):
        image(0.1).density(at=(0.0, 0.0))
    assert image(0.0).density(at=(0.0, 0.0)) == pytest.approx(1 / (2 * math.pi), rel=1e-12)      # det J = 1
    assert image(0.0).density(at=(k / 4, 0.25)) == pytest.approx(math.exp(-1 / 32) / (2 * math.pi), rel=1e-7)


# --- boxes far from the origin ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("t0", [0.0, 1e5, 1e8, 1.7e9, -1.7e9])
def test_uniform_density_far_from_the_origin(t0):
    S = st.ErrorStructure.from_density(_one, _eye, support=((t0, t0 + 1), (0.0, 1.0)), assume=("reflecting_closure",))
    assert S.density(at=(t0 + 0.5, 0.5)) == pytest.approx(1.0, rel=1e-12)
    assert S.energy(lambda x, y: x).value == pytest.approx(0.5, rel=1e-12)
    assert S.energy(lambda x, y: x).status == "checked"


def test_null_form_message():
    # Γ ≡ 0 is never concluded from the nodes of a callable, in dimension 2 as in dimension 1
    with pytest.warns(ec.StructureWarning, match="not taken as the null form"):
        S = st.ErrorStructure.from_density(_one, lambda x, y: [[0.0, 0.0], [0.0, 0.0]], support=SQ)
    assert "every function of L²" not in S.assumptions["coordinates_in_domain"].detail
