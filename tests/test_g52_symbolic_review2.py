"""G52, second round: strict reading of a Formula, conditions that to_numeric must show on the box, decisions on both
members of a relation, admissible counterexamples, real finite values, a real potential on the box."""

from decimal import Decimal

import pytest

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
import errorcalculus.symbolic as ecs  # noqa: E402

x, y = sp.symbols("x y", real=True)


# --- a Formula written by hand is read strictly ---------------------------------------------------------------------
def test_a_formula_with_a_branch_is_refused():
    with pytest.raises(ec.InputError):
        ecs.Formula(1 + sp.Max(x, 0))


def test_a_formula_refuses_a_decimal():
    with pytest.raises(ec.InputError):
        ecs.Formula(Decimal("0.1"))


def test_a_formula_cannot_be_initialised_again():
    F = ecs.expression(lambda t: t / t, x)
    with pytest.raises(AttributeError):
        F.__init__(sp.Integer(7))
    assert F.conditions


# --- to_numeric: every condition shown on the box ---------------------------------------------------------------------
def test_to_numeric_refuses_a_density_condition_not_shown_on_the_box():
    S = ecs.structure_from_density(ecs.expression(lambda t: t / t, x), 1, x, support=(-1, 1))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric()


def test_to_numeric_refuses_a_condition_of_the_map():
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1))
    I = S.image(ecs.Formula(x, (x > 0,)), inverse=y, coords=y)
    with pytest.raises(ec.InputError, match="support"):
        I.to_numeric()


def test_to_numeric_accepts_a_domain_equal_to_the_box():
    S = ecs.structure_from_density(1, 1, x, support=(0, 1), domain=sp.And(x > 0, x < 1))
    assert S.to_numeric().gamma(lambda t: t, at=0.5) == 1.0


def test_to_numeric_accepts_the_semicircle():
    S = ecs.structure_from_density(sp.sqrt(1 - x ** 2), 1, x, support=(-1, 1))
    S.to_numeric()


# --- decisions ------------------------------------------------------------------------------------------------------
def test_a_condition_is_decided_on_both_members():
    c = sp.Gt(1 / x, 1 / x - 1, evaluate=False)
    with pytest.raises(ec.DomainError):
        ecs.Formula(1, (c,)).evaluate(x=0)


def test_equal_false_needs_an_admissible_point():
    assert ecs.equal(1, 2, domain=(sp.false,)) is None
    n = sp.Symbol("n", integer=True)
    assert ecs.equal(sp.Abs(n * n - n), n * n - n, domain=()) is not False


@pytest.mark.parametrize("v", [sp.I, sp.oo, sp.nan])
def test_a_value_must_be_real_and_finite(v):
    L = ecs.LocalOperator(x, diffusion=1, drift=0)
    with pytest.raises(ec.DomainError):
        L.gamma(x * x).evaluate(x=v)
    with pytest.raises(ec.DomainError):
        L.gamma(x * x).holds(x=v)


# --- a real potential on the box ------------------------------------------------------------------------------------
def test_a_logarithm_of_a_negative_argument_on_the_box():
    S = ecs.structure_from_drift([[1, 0], [0, 1]], [1 / x, 0], (x, y), support=((-2, -1), (0, 1)))
    assert ecs.equal(S.density / x ** 2, S.density.subs(x, -1), domain=(x < 0,)) is True
    assert S.local_bias(x).evaluate(x=sp.Rational(-3, 2), y=sp.Rational(1, 2)) == pytest.approx(-2 / 3, rel=1e-15)


# --- symbols of the conditions --------------------------------------------------------------------------------------
def test_a_condition_with_an_undeclared_symbol_is_refused():
    a = sp.Symbol("a", real=True)
    with pytest.raises(ec.InputError):
        ecs.LocalOperator(x, diffusion=ecs.Formula(1, (a > 0,)), drift=0)
