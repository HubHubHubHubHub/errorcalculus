"""G52, witnesses of the review of the formal layer: exact numbers, conditions carried by every input, simultaneous
substitutions, assumptions of symbols, conversion, statuses of an image, gradients on a box, exact decisions. The expected
values are written by hand or computed with fractions."""

import math
from fractions import Fraction

import numpy as np
import pytest

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
from errorcalculus import symbolic as ecs  # noqa: E402

x, y, z = sp.symbols("x y z", real=True)


# --- H.1 exact numbers --------------------------------------------------------------------------------------------------------
def test_floats_of_a_matrix_keep_their_exact_values():
    C = [[1.0, 1 / 3], [1 / 3, 1 / 9]]
    L = ecs.LocalOperator((x, y), diffusion=C, drift=(0, 0))
    F = [[Fraction(t) for t in r] for r in C]
    exact = F[0][0] - 6 * F[0][1] + 9 * F[1][1]                  # ∇(x − 3y) = (1, −3)
    assert exact == Fraction(1, 2 ** 54)
    assert L.gamma(x - 3 * y).evaluate(x=1, y=1) == float(exact)
    assert L.local_bias((x - 3 * y) ** 2).evaluate(x=1, y=1) == float(exact)


def test_equal_with_sympy_floats():
    assert ecs.equal(x + sp.Float(1), x + 1 + sp.Rational(1, 10 ** 20), domain=()) is False
    assert ecs.equal(x + sp.Float(0.1), x + sp.Rational(1, 10), domain=()) is False
    assert ecs.equal(x + sp.Float(0.5), x + sp.Rational(1, 2), domain=()) is True
    assert ecs.equal(sp.Integer(1), sp.Integer(2), domain=()) is False
    assert ecs.equal(sp.sqrt(4), 2, domain=()) is True


def test_a_fraction_is_exact_and_a_decimal_is_refused():
    from decimal import Decimal
    q = Fraction(10 ** 20 + 1, 10 ** 20)
    assert ecs.expression(lambda t: q * t, x).expr == sp.Rational(10 ** 20 + 1, 10 ** 20) * x
    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(lambda t: Decimal("0.1") * t, x)


def test_an_integral_float_exponent_is_an_integer():
    assert ecs.LocalOperator(x, diffusion=1, drift=0).gamma(x ** 2.0).evaluate(x=-2) == 16.0


# --- H.2 conditions carried by every input --------------------------------------------------------------------------------------
def test_a_formula_built_by_hand_collects_its_tree():
    with pytest.raises(ec.DomainError):
        ecs.LocalOperator(x, diffusion=1, drift=0).gamma(ecs.Formula(sp.log(x))).evaluate(x=-1)


def test_formulas_as_coefficients_and_density_keep_their_conditions():
    F = ecs.expression(lambda t: t / t, x)
    with pytest.raises(ec.DomainError):
        ecs.LocalOperator(x, diffusion=F, drift=0).gamma(x).evaluate(x=0)
    with pytest.raises(ec.DomainError):
        ecs.LocalOperator(x, diffusion=1, drift=F).local_bias(x).evaluate(x=0)
    with pytest.raises(ec.DomainError):
        ecs.structure_from_density(F, 1, x, support=(-1, 1)).gamma(x).evaluate(x=0)


def test_an_unevaluated_tree_is_read_as_received():
    p = sp.Add(1, sp.Mul(0, sp.log(x), evaluate=False), evaluate=False)
    with pytest.raises(ec.DomainError):
        ecs.structure_from_density(p, 1, x, support=(-1, 1)).gamma(x).evaluate(x=-0.5)


def test_an_image_keeps_the_traced_conditions_of_phi_and_psi():
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1))
    with pytest.raises(ec.DomainError):
        S.image(lambda t: t + 0 / t, inverse=y, coords=y).gamma(y).evaluate(y=0)
    with pytest.raises(ec.DomainError):
        S.image(x, inverse=lambda u: u + 0 / u, coords=y).gamma(y).evaluate(y=0)


@pytest.mark.parametrize("f", [lambda t: t * (1 / x), lambda t: sp.log(x), lambda t: 0 * sp.log(t) + 1])
def test_the_tracer_refuses_a_nonconstant_sympy_expression(f):
    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(f, x)


# --- H.3 simultaneous substitutions -------------------------------------------------------------------------------------------
def test_an_image_whose_coordinates_overlap_the_source():
    S = ecs.structure_from_density(1 + x, [[1 + x, 0], [0, 1]], (x, y), support=((0, 1), (0, 1)))
    I = S.image((2 * x, 3 * y), inverse=(y / 2, z / 3), coords=(y, z))
    assert ecs.equal(I.density, (1 + y / 2) / 6, domain=()) is True
    assert ecs.equal(I.diffusion[0, 0], 4 + 2 * y, domain=()) is True and I.diffusion[1, 1] == 9
    assert I.gamma(y).evaluate(y=1, z=1) == 6.0
    assert I.to_numeric().gamma(lambda a, b: a, at=(1.0, 1.0)) == pytest.approx(6.0, rel=1e-14)


# --- H.4 assumptions of the symbols -------------------------------------------------------------------------------------------
def test_the_assumptions_of_a_symbol_are_checked():
    t = sp.Symbol("t", positive=True)
    with pytest.raises(ec.DomainError):
        ecs.expression(lambda a: abs(a), t).evaluate(t=-2)
    with pytest.raises(ec.DomainError):
        ecs.LocalOperator(t, diffusion=1, drift=1).local_bias(lambda a: abs(a)).evaluate(t=-2)
    assert ecs.expression(lambda a: abs(a), t).evaluate(t=2) == 2.0
    n = sp.Symbol("n", integer=True)
    L = ecs.LocalOperator(x, diffusion=n, drift=0, parameters=(n,))
    with pytest.raises(ec.DomainError):
        L.gamma(x).evaluate(x=1, n=0.5)


# --- H.5 conversion and constructor -------------------------------------------------------------------------------------------
def test_to_numeric_refuses_a_declared_domain_it_cannot_carry():
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), domain=(x > 0,))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric()
    T = ecs.structure_from_density(1, 1, x, support=(0, 1), domain=(x > -1,))   # shown on the box: kept
    assert T.to_numeric().gamma(lambda u: u, at=0.5) == 1.0


def test_symbolic_structure_is_built_by_its_factories():
    with pytest.raises(TypeError):
        ecs.SymbolicStructure(x, density=1, diffusion=1, drift=2, support=(0, 1))


@pytest.mark.parametrize("p, expected", [(2 + sp.erf(x), 1 / (2 * math.sqrt(math.pi))),
                                         (2 + sp.erfc(x), -1 / (3 * math.sqrt(math.pi)))])
def test_to_numeric_with_erf(p, expected):
    S = ecs.structure_from_density(p, 1, x, support=(-1, 1))
    assert S.local_bias(x).evaluate(x=0) == pytest.approx(expected, rel=1e-15)
    assert S.to_numeric().local_bias(lambda u: u, at=0.0) == pytest.approx(expected, rel=1e-12)


# --- H.6 statuses of an image -------------------------------------------------------------------------------------------------
def test_an_image_recomputes_the_statuses_of_its_coordinate():
    S = ecs.structure_from_drift(1, 0, x, support=(0, 1))
    I = S.image(1 / (1 - x), inverse=1 - 1 / y, coords=y)
    # on (1, ∞): p_Y = y⁻², C_Y = y⁴, b_Y = y³: ∫(1 + y²)p_Y, ∫C_Y p_Y, ∫b_Y² p_Y diverge
    assert I.assumptions["normalizable"] == "refuted"
    assert I.assumptions["identity_energy_finite"] == "refuted"
    assert I.assumptions["drift_in_L2"] == "refuted"


# --- H.7 a gradient on a box --------------------------------------------------------------------------------------------------
def test_a_closed_field_with_a_singularity_in_the_box_is_refused():
    r2 = x * x + y * y
    with pytest.raises(ec.InputError, match="box"):
        ecs.structure_from_drift([[1, 0], [0, 1]], [-y / (2 * r2), x / (2 * r2)], (x, y), support=((-2, 2), (-2, 2)))


# --- H.8 the tracer --------------------------------------------------------------------------------------------------------------
def test_code_made_of_traced_operations_is_traced():
    assert ecs.expression(lambda t: math.prod([t, t]), x).expr == x ** 2
    w = ec.wrap(lambda a: a * a, gradient=lambda a: [2 * a], hessian=lambda a: [[2.0]])
    assert ecs.expression(lambda t: w(t), x).expr == x ** 2


def test_the_inner_value_of_the_tracer_is_private():
    def f(t):
        return t.e

    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(f, x)


# --- H.10 miscellaneous ----------------------------------------------------------------------------------------------------------
def test_group_names_are_distinct_texts():
    L = ecs.LocalOperator((x, y), diffusion=[[1, 0], [0, 1]], drift=(0, 0))
    with pytest.raises(ec.InputError):
        L.by_group(x + y, {1: [x], "1": [y]})


def test_a_sympy_vector_is_a_drift():
    S = ecs.structure_from_density(1 + x + y, [[1, 0], [0, 1]], (x, y), support=((0, 1), (0, 1)))
    T = ecs.structure_from_drift(S.diffusion, S.drift, S.coords, support=S.support)
    assert ecs.equal(T.drift[0], S.drift[0], domain=()) is True


def test_a_permutation_of_coordinates():
    u, v = sp.symbols("u v", real=True)
    S = ecs.structure_from_density(1, [[1, 0], [0, 1]], (x, y), support=((0, 1), (0, 2)))
    I = S.image((y, x), inverse=(v, u), coords=(u, v))
    assert I.support == ((0, 2), (0, 1))
    assert I.gamma(u * v).evaluate(u=1, v=0.5) == 0.5 ** 2 + 1.0


def test_a_formula_refuses_deletion():
    F = ecs.expression(lambda t: t / t, x)
    with pytest.raises(AttributeError):
        del F._conditions


def test_the_number_of_target_coordinates_is_checked_first():
    S = ecs.structure_from_density(1, 1, x, support=(0, 1))
    with pytest.raises(ec.InputError, match="coordinate"):
        S.image(x, inverse=y, coords=(y, z))
