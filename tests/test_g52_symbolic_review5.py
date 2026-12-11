"""G52, fifth round: the constants of the tracer and the conditions shown on the box are read on the trees as received."""

import pytest

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
import errorcalculus.symbolic as ecs  # noqa: E402

x = sp.Symbol("x", real=True)


@pytest.mark.parametrize("k", [
    sp.Mul(sp.Float(0), sp.Pow(-1, sp.Rational(1, 2), evaluate=False), evaluate=False),
    sp.Mul(sp.Float(0), sp.Integral(sp.exp(x), (x, 0, 1)), evaluate=False),
    sp.log(sp.Float(2), sp.Float(10), evaluate=False),
])
def test_a_constant_of_the_tracer_is_read_as_received(k):
    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(lambda u: u + k, x)
    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(lambda u: k, x)


def test_exact_and_float_constants_still_enter_the_trace():
    F = ecs.expression(lambda u: u * sp.Float(0.5) + sp.log(2), x)
    assert F.evaluate(x=2) == pytest.approx(1 + float(sp.log(2)), rel=1e-15)


def test_a_condition_is_shown_before_the_parameters_are_substituted():
    a = sp.Symbol("a", positive=True)
    h = sp.log(a, 1 + sp.Abs(x), evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(a,),
                                   domain=(sp.Gt(h, h - 1, evaluate=False),))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric(a=1)


def test_a_parametric_condition_true_on_the_box_is_shown():
    a = sp.Symbol("a", positive=True)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(a,), domain=(x + a > -2,))
    assert S.to_numeric(a=1).gamma(lambda u: u, at=0.5) == 1.0
    with pytest.raises(ec.InputError, match="support"):
        ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(a,), domain=(x + a > 0.5,)).to_numeric(a=1)
