"""The thresholds of layer 3, fifth list of witnesses (0.3): branches decided at a tie, contributions of operands that do
not depend on the inputs, the sign of a Schur complement next to a singular matrix, underflow in the bound of a gradient, a
density computed through a cancellation. The expected values are exact."""

import math
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding as rnd
from errorcalculus import structures as st
from errorcalculus.structures import FormEvaluation, Measure


def _atom(point, d=1):
    def form(u, v, x):
        return u.grad(x) * v.grad(x) if d == 1 else np.sum(u.grad(x) * v.grad(x), axis=0)

    return FormEvaluation(Measure.atoms([point], [1.0]), form, core="C1", quadrature=2)


# --- a branch decided at a tie ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f, d", [
    (lambda x: np.sqrt(x * x) + (x * x if x >= 0 else 0), 1),
    (lambda x, y: np.sqrt(x * x + y * y) + (x * x if x >= 0 else 0), 2),
    (lambda x: x if x >= 0 else -x, 1),
    (lambda x: x if x ** 3 >= 0 else -x, 1),                   # the slope of x³ is 0 at 0: the branch is still a corner
    (lambda x: -x if x < 0 else x, 1),
    (lambda x: x if x else 1.0, 1),                            # a truth value is a comparison with 0
])
def test_a_branch_decided_at_a_tie_is_refused(f, d):
    with pytest.raises(ec.NonDifferentiableError, match="tie"):
        _atom(0.0 if d == 1 else (0.0, 0.0), d).energy(f)


@pytest.mark.parametrize("f, at, expected", [
    (lambda x: x if x >= 0 else -x, 1.0, 0.5),
    (lambda x: x if x >= 0 else -x, -2.0, 0.5),
    (lambda x: x * x if x > 0.5 else x, 0.0, 0.5),
    (lambda x: 3 * x if x * x > 1e-30 else x, 1e-20, 0.5),   # not a tie: inside the second branch
])
def test_a_branch_away_from_a_tie_is_differentiated(f, at, expected):
    E = _atom(at).energy(f)
    assert E.status == "checked" and E.value == expected


def test_branches_on_arrays_go_point_by_point():
    F = FormEvaluation(Measure.atoms([-1.0, 0.5, 2.0], [0.25, 0.25, 0.5]), lambda u, v, x: u.grad(x) * v.grad(x),
                       core="C1", quadrature=2)
    E = F.energy(lambda x: 2 * x if x > 0 else -x)             # slopes −1, 2, 2: ½ (¼·1 + ¼·4 + ½·4)
    assert E.status == "checked" and E.value == 0.5 * (0.25 + 1.0 + 2.0)


# --- operands that do not depend on the inputs --------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [lambda x: x / 1e-200 * 1e-200, lambda x: x + np.log(1e-310 + 0 * x),
                               lambda x: x + np.sqrt(0 * x), lambda x: x + np.arcsin(0 * x + 1.0)])
def test_an_operand_that_does_not_depend_on_the_inputs_adds_no_term(f):
    E = _atom(1.0).energy(f)
    assert E.status == "checked" and E.value == pytest.approx(0.5, rel=1e-14)


@pytest.mark.parametrize("f", [lambda x: np.sqrt(x * x), lambda x: np.sqrt(x ** 4), lambda x: np.sqrt(x * x * x * x),
                               lambda x: np.sqrt(x * x + 0 * x)])
def test_an_infinite_derivative_of_a_dependent_operand_is_still_refused(f):
    with pytest.raises(ec.ErrorCalculusError):
        _atom(0.0).energy(f)


# --- the sign of a Schur complement next to a singular matrix ---------------------------------------------------------------
def _sqrt_density(x, y):
    return np.sqrt(x * (1 - x) * y * (1 - y)) / (math.pi / 8) ** 2


@pytest.mark.parametrize("C", [[[float(np.nextafter(1 / 3, math.inf)), 1.0], [1.0, 3.0]],
                               [[3.0000000000000004, 3.0], [3.0, 3.0]]])
def test_a_schur_complement_next_to_a_singular_matrix_keeps_its_sign(C):
    a, v, b = (Fraction(t) for t in (C[0][0], C[0][1], C[1][1]))
    assert a * b - v * v > 0                                   # positive definite, as stored
    S = st.ErrorStructure.from_density(_sqrt_density, lambda x, y: C, support=((0.0, 1.0),) * 2, normalize=False)
    with pytest.raises(ec.BoundaryError, match="trace"):
        S.bias(lambda x, y: y * (1 - y), at=(0.3, 0.4), assume_in_domain=True)


def test_the_exact_schur_complement():
    C = np.array([[float(np.nextafter(1 / 3, math.inf)), 1.0], [1.0, 3.0]])
    s = st._schur_complement(C[None], 0, [1])[0]
    a = Fraction(C[0, 0])
    assert s == float(a - Fraction(1, 3)) and s > 0.0       # 2⁻⁵³/3, rounded once


@pytest.mark.parametrize("scale", [1e-160, 1.0, 1e160])
def test_a_schur_complement_at_extreme_scales_still_refutes(scale):
    C = [[scale, 0.5 * scale], [0.5 * scale, scale]]
    S = st.ErrorStructure.from_density(_sqrt_density, lambda x, y: C, support=((0.0, 1.0),) * 2, normalize=False)
    with pytest.raises(ec.BoundaryError, match="trace"):
        S.bias(lambda x, y: y * (1 - y), at=(0.3, 0.4), assume_in_domain=True)


# --- underflow in the bound of a gradient ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("f, x, exact", [
    (lambda x: x ** 3, 1e-162, lambda x: 3 * x ** 2),
    (lambda x: 1e200 * x ** 3, 1e-162, lambda x: Fraction(1e200) * 3 * x ** 2),
    (lambda x: x * x * x, 1e-162, lambda x: 3 * x ** 2),
    (lambda x: x ** 3.1, 1e-200, None),
])
def test_an_underflow_in_a_gradient_is_bounded(f, x, exact):
    t = rnd.trace(f, rnd.inputs([x]), 1)[0]
    assert t.eg[0] > 0.0
    if exact is None:                                          # 0 < 3.1 x^2.1 ≈ 3e-420 < 2⁻¹⁰⁷⁴
        assert t.g[0] == 0.0 and t.eg[0] >= 2.0 ** -1074
    else:
        assert abs(Fraction(float(t.g[0])) - exact(Fraction(x))) <= Fraction(float(t.eg[0]))


# --- a density computed through a cancellation -------------------------------------------------------------------------------------
def test_a_density_computed_through_a_cancellation_is_not_read_beyond_its_rounding():
    def p(x, y):
        return 36 * ((x * (1 - x) + 1e10 + 0.1) - 1e10 - 0.1) * y * (1 - y)

    def ref(x, y):
        return 36 * x * (1 - x) * y * (1 - y)

    I = [[1.0, 0.0], [0.0, 1.0]]
    for q in (ref, p):                                          # p ~ t at the sides: the constant is in the domain
        S = st.ErrorStructure.from_density(q, lambda x, y: I, support=((0.0, 1.0),) * 2, normalize=False)
        assert S.bias(lambda x, y: 1.0, at=(0.3, 0.4), assume_in_domain=True) == 0.0
