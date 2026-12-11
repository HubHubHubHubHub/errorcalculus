"""G52, third round: declared conditions are never exempted at the conversion, the closed grammar of received trees,
conditions of definition of the members of a relation on the box, non-finite Python values."""

import pytest

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
import errorcalculus.symbolic as ecs  # noqa: E402

x, t = sp.symbols("x t", real=True)


def test_a_declared_condition_equal_to_p_positive_is_not_exempted():
    S = ecs.structure_from_density(x * x, x * x, x, support=(-1, 1), domain=(x * x > 0,))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric()


@pytest.mark.parametrize("e", [sp.Integral(sp.exp(t), (t, x, sp.oo)), sp.Sum(x ** t, (t, 0, 3)),
                               sp.Derivative(sp.exp(x * t), t), x + sp.I, x * sp.oo])
def test_the_grammar_of_a_received_tree_is_closed(e):
    with pytest.raises(ec.InputError):
        ecs.Formula(e)


def test_pi_and_e_are_constants_of_the_grammar():
    F = ecs.Formula(sp.pi * x + sp.E)
    assert F.evaluate(x=1) == pytest.approx(float(sp.pi + sp.E), rel=1e-15)


def test_a_member_with_an_unknown_domain_is_not_shown_on_the_box():
    c = sp.Gt(sp.cot(x), sp.cot(x) - 1, evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), domain=(c,))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric()


def test_the_absolute_value_is_defined_everywhere_in_a_condition():
    c = sp.Ge(sp.Abs(x), 0, evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), domain=(c,))
    assert S.to_numeric().gamma(lambda u: u, at=0.5) == 1.0


@pytest.mark.parametrize("v", [float("inf"), float("nan"), -float("inf")])
def test_a_non_finite_python_value_is_a_domain_error(v):
    with pytest.raises(ec.DomainError):
        ecs.Formula(x).holds(x=v)
