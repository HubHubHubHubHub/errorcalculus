"""G52, fourth round: provenance of the received conditions, functions of several arguments, the grammar of the inputs
of equal and of the constants of the tracer, named constants."""

import pytest

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
import errorcalculus.symbolic as ecs  # noqa: E402

x, t = sp.symbols("x t", real=True)


@pytest.mark.parametrize("which", ["c", "p", "traced"])
def test_a_received_condition_is_never_exempted(which):
    if which == "c":
        S = ecs.structure_from_density(x ** 2, ecs.Formula(x ** 2, (x ** 2 > 0,)), x, support=(-1, 1))
    elif which == "p":
        S = ecs.structure_from_density(ecs.Formula(x ** 2, (x ** 2 > 0,)), x ** 2, x, support=(-1, 1))
    else:
        S = ecs.structure_from_density(x ** 2, ecs.expression(lambda u: u ** 4 / u ** 2, x), x, support=(-1, 1))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric()


def test_the_positivity_added_by_the_structure_is_still_exempted():
    S = ecs.structure_from_density(2 + sp.erf(x), 1, x, support=(-1, 1))     # p > 0 and p ≠ 0 added, then exempted
    assert S.to_numeric().gamma(lambda u: u, at=0.5) == 1.0


def test_an_image_keeps_the_provenance_of_the_conditions():
    S = ecs.structure_from_density(ecs.Formula(x ** 2, (x ** 2 > 0,)), 1, x, support=(-1, 1))
    with pytest.raises(ec.InputError, match="support"):
        S.image(2 * x, inverse=lambda y: y / 2).to_numeric()


def test_a_logarithm_with_a_base_is_refused():
    with pytest.raises(ec.InputError):
        ecs.Formula(sp.log(2, 1 + x ** 2, evaluate=False) * x)
    h = sp.log(2, 1 + sp.Abs(x), evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), domain=(sp.Gt(h, h - 1, evaluate=False),))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric()


def test_equal_reads_its_inputs_by_the_grammar():
    integral = sp.Integral(sp.exp(t), (t, x, sp.oo))
    with pytest.raises(ec.InputError):
        ecs.equal(integral, integral + 1, domain=())
    assert ecs.equal(sp.sin(x) ** 2 + sp.cos(x) ** 2, 1, domain=()) is True


@pytest.mark.parametrize("f", [lambda u: sp.oo, lambda u: u + sp.oo, lambda u: u + sp.zoo,
                               lambda u: u + sp.Integral(sp.exp(t), (t, 0, sp.oo)), lambda u: u * sp.I,
                               lambda u: u + sp.log(-1, evaluate=False)])
def test_a_constant_of_the_tracer_follows_the_grammar(f):
    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(f, x)


def test_pi_and_sqrt2_constants_of_the_tracer():
    F = ecs.expression(lambda u: u * sp.pi + sp.sqrt(2), x)
    assert F.evaluate(x=1) == pytest.approx(float(sp.pi + sp.sqrt(2)), rel=1e-15)


@pytest.mark.parametrize("k", [sp.EulerGamma, sp.Catalan, sp.GoldenRatio])
def test_named_constants_other_than_pi_and_e_are_refused(k):
    with pytest.raises(ec.InputError):
        ecs.Formula(k * x)
