"""The thresholds of layer 3, sixth list of witnesses (0.3): the cut of arctan2 next to a quantity of known sign, comparisons
written with ufuncs, an exact zero against an underflow, a Schur complement whose block is ill conditioned, the derivative of
a power with a traced exponent, the reading of a density along a normal value by value. The expected values are exact."""

import math
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding as rnd
from errorcalculus import structures as st
from errorcalculus.structures import FormEvaluation, Measure


def _atom(point):
    return FormEvaluation(Measure.atoms([point], [1.0]), lambda u, v, x: u.grad(x) * v.grad(x), core="C1", quadrature=2)


# --- the cut of arctan2 ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f, at", [
    (lambda x: x + np.arctan2(x * x, -1.0), 0.0),                # π − arctan(x²) near 0: slope 1
    (lambda x: x + np.arctan2(np.maximum(x, 0.0), -1.0), -1.0),  # x + π near −1
    (lambda x: x + np.arctan2(x * x * np.exp(x), -1.0), 0.0),
    (lambda x: x + np.arctan2(np.sin(x * x), -1.0), 0.0),
    (lambda x: x + np.arctan2(-(x * x), -1.0), 0.0),            # −0.0 and below: −π + arctan(x²), continuous
])
def test_arctan2_next_to_its_cut_from_one_side(f, at):
    E = _atom(at).energy(f)
    assert E.status == "checked" and E.value == pytest.approx(0.5, rel=1e-15)


@pytest.mark.parametrize("f", [lambda x: x + np.arctan2(x ** 3, -1.0), lambda x: x + np.arctan2(0.0 - x * x, -1.0),
                               lambda x: x + np.arctan2(x, -1.0)])            # +0.0 then below: a jump of 2π
def test_arctan2_across_its_cut_is_refused(f):
    with pytest.raises(ec.NonDifferentiableError):
        _atom(0.0).energy(f)


def test_a_strictly_inactive_operand_of_maximum_adds_nothing():
    E = _atom(-1.0).energy(lambda x: x + np.sqrt(np.maximum(x, 0.0)))   # √0 of the constant branch
    assert E.status == "checked" and E.value == 0.5
    with pytest.raises(ec.NonDifferentiableError):
        _atom(0.0).energy(lambda x: np.maximum(x, 0.0))


# --- comparisons written with ufuncs ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [lambda x: x if np.greater_equal(x, 0) else -x,
                               lambda x: x if np.greater_equal(x ** 3, 0) else -x,
                               lambda x: -x if np.less(x, 0) else x,
                               lambda x: x if np.not_equal(x, 0) else 1.0])
def test_a_ufunc_comparison_at_a_tie_is_refused(f):
    with pytest.raises(ec.NonDifferentiableError, match="tie"):
        _atom(0.0).energy(f)


def test_a_ufunc_comparison_away_from_a_tie():
    E = _atom(-2.0).energy(lambda x: x if np.greater_equal(x, 0) else -x)
    assert E.status == "checked" and E.value == 0.5


# --- an exact zero against an underflow --------------------------------------------------------------------------------------
def test_an_underflow_is_not_an_exact_zero():
    a, b = Fraction(1e200), Fraction(1e-200)
    exact = float((a * b) ** 2 / 8)                              # the energy of a·b·√x at 1
    try:
        E = _atom(1.0).energy(lambda x: 1e200 * np.sqrt(x * ((0 * x + 1e-200) * 1e-200)))
    except ec.ErrorCalculusError:
        return                                                   # a refusal is allowed
    assert E.value == pytest.approx(exact, rel=1e-12)


# --- a Schur complement whose block is ill conditioned ------------------------------------------------------------------------
@pytest.mark.parametrize("m00, expected", [(Fraction(3, 2), Fraction(-1, 2)), (Fraction(2), Fraction(0))])
def test_an_ill_conditioned_block(m00, expected):
    dl, ep = 2.0 ** -26, 2.0 ** -52
    M = np.array([[float(m00), 1.0, 1.0 + dl], [1.0, 1.0, 1.0], [1.0 + dl, 1.0, 1.0 + ep]])
    F = [[Fraction(t) for t in r] for r in M]
    det_B = F[1][1] * F[2][2] - F[1][2] * F[2][1]
    v = (F[0][1], F[0][2])
    quad = (v[0] * v[0] * F[2][2] - 2 * v[0] * v[1] * F[1][2] + v[1] * v[1] * F[1][1]) / det_B
    assert F[0][0] - quad == expected                            # the oracle
    assert st._schur_complement(M[None], 0, [1, 2])[0] == float(expected)


# --- the derivative of a power with a traced exponent ------------------------------------------------------------------------
def test_a_power_with_a_traced_exponent_is_bounded_after_an_underflow():
    t = rnd.trace(lambda x: 1e200 * x ** (0 * x + 2), rnd.inputs([1e-200]), 1)[0]
    exact = Fraction(1e200) * 2 * Fraction(1e-200)               # 1e200·2x at x = 1e-200
    assert abs(Fraction(float(t.g[0])) - exact) <= Fraction(float(t.eg[0]))


# --- the reading of a density along a normal ---------------------------------------------------------------------------------
def test_every_value_read_along_a_normal_is_above_its_rounding():
    T0, K = 2.0 ** -50, 2.0 ** 25

    def p(x, y):                                                 # 2x, through cancellations
        h = 1e40 * (x - T0) ** 2
        r = np.sqrt(x)
        return (2 / K) * (r + ((h + (K * x - r)) - h))

    # in floating point, p is (2/K)√x wherever 1e40 (x − T0)² absorbs Kx: its values are under their rounding except at
    # T0; no power is read on the side x = 0, and no trace is shown there (the values computed are not a power of 2x)
    I = [[1.0, 0.0], [0.0, 1.0]]
    S = st.ErrorStructure.from_density(p, lambda x, y: I, support=((0.0, 1.0),) * 2, normalize=False)
    assert not any(S._side_traces(0, -1).values())
    S.bias(lambda x, y: (1 - x * x) * y * (1 - y), at=(0.3, 0.4), assume_in_domain=True)      # no BoundaryError


def test_the_readable_values_of_a_cancellation():
    def q(x, y):
        return np.sqrt(x * (1 - x)) + (1e36 * x * x - 1e36 * x * x)

    x = 0.25 * 2.0 ** -np.arange(1.0, 49.0)
    Y = np.array([x, np.full_like(x, 0.5)])
    S = object.__new__(st._BoxDensityStructure)
    object.__setattr__(S, "_q", q)
    object.__setattr__(S, "_islog", False)
    mask = S._p_readable(Y, q(*Y), 1, Y.shape[1])
    for k in range(len(x)):
        t = rnd.trace(q, rnd.inputs(Y[:, k]), 1)[0]
        assert mask[k] == (t.v > 4.0 * t.e)


@pytest.mark.parametrize("f", [
    lambda x, y: np.sqrt(x * (1 - x)) + (1e36 * x * x - 1e36 * x * x),
    lambda x, y: np.exp(-x * y) / (1 + x ** 2.5) * np.cosh(y - 0.3),
    lambda x, y: np.log1p(x) * np.arctan2(y, x + 0.1) + np.hypot(x, y) ** 0.5,
    lambda x, y: 36 * ((x * (1 - x) + 1e10 + 0.1) - 1e10 - 0.1) * y * (1 - y),
    lambda x, y: np.tanh(x) * np.sin(3 * y) ** 2 + x ** (y + 0.5),
])
def test_the_vectorized_bound_is_the_scalar_bound(f):
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, size=(2, 40))
    X[0, :8] = 2.0 ** -np.arange(10.0, 50.0, 5.0)
    v, e = rnd.trace_values(f, X)
    for k in range(X.shape[1]):
        t = rnd.trace(f, rnd.inputs(tuple(X[:, k])), 1)[0]
        assert v[k] == t.v and e[k] == t.e
