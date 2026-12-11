"""Narrow cases, second round: a member of unknown definition is kept as received; the floor of the derivative of x**y in
y is part of the error of that partial derivative."""

import numpy as np
import pytest

from errorcalculus import _rounding as rnd

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
import errorcalculus.symbolic as ecs  # noqa: E402

x, b = sp.symbols("x b", real=True)


@pytest.mark.parametrize("which", ["cot", "log2"])
def test_a_member_of_unknown_definition_is_kept_as_received(which):
    t = sp.cot(x) if which == "cot" else sp.log(2, 1 + sp.Abs(x), evaluate=False)
    h = sp.Add(b, sp.Mul(sp.Float(0), t, evaluate=False), evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,), domain=(sp.Gt(h, 0, evaluate=False),))
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric(b=1)
    with pytest.raises(ec.DomainError):
        S.gamma(x).evaluate(x=0, b=1)
    assert S.gamma(x).evaluate(x=0.5, b=1) == 1.0


def test_the_floor_of_the_derivative_in_y_follows_the_chain_rule():
    mp = pytest.importorskip("mpmath")
    c = float(np.cos(1.0))

    def f(z):
        q = 1e300 * z
        return 1e300 * 1e-300 ** (np.sin(q) - c * q + 0.778)

    with np.errstate(all="ignore"):
        t = rnd.trace(f, rnd.inputs((1e-300,)), 1)[0]
    with mp.workdps(150):
        K, a, d, C, z = (mp.mpf(v) for v in (1e300, 1e-300, 0.778, c, 1e-300))
        s = mp.sin(K * z) - C * K * z + d
        exact = K * K * a ** s * mp.log(a) * (mp.cos(K * z) - C)
    assert abs(mp.mpf(float(t.g[0])) - exact) <= mp.mpf(float(t.eg[0]))


def _kept(which, s):
    t = sp.cot(s) if which == "cot" else sp.log(2, 1 + sp.Abs(s), evaluate=False)
    return sp.Gt(sp.Add(b, sp.Mul(sp.Float(0), t, evaluate=False), evaluate=False), 0, evaluate=False)


@pytest.mark.parametrize("which", ["cot", "log2"])
def test_an_image_keeps_a_condition_of_unknown_definition(which):
    y = sp.Symbol("y", real=True)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,))
    T = S.image(ecs.Formula(x, (_kept(which, x),)), inverse=y, coords=y)
    with pytest.raises(ec.DomainError):
        T.gamma(y).evaluate(y=0, b=1)
    with pytest.raises(ec.InputError):
        T.to_numeric(b=1)
    assert T.gamma(y).evaluate(y=0.5, b=1) == 1.0
    S2 = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,), domain=(_kept(which, x),))
    T2 = S2.image(x, inverse=y, coords=y)
    with pytest.raises(ec.DomainError):
        T2.gamma(y).evaluate(y=0, b=1)


def test_a_constant_pole_in_a_condition_gives_a_domain_error():
    c = sp.Gt(sp.Add(b, sp.Mul(sp.Float(0), sp.cot(0, evaluate=False), evaluate=False), evaluate=False), 0,
              evaluate=False)
    F = ecs.Formula(x, (c,))
    with pytest.raises(ec.DomainError):
        F.evaluate(x=1, b=1)


@pytest.mark.parametrize("which", ["cot", "log2"])
@pytest.mark.parametrize("connective", ["implies", "xor", "equivalent"])
def test_other_connectives_keep_the_pole(which, connective):
    y = sp.Symbol("y", real=True)
    inner = _kept(which, x)
    c = {"implies": sp.Implies(x < 1, inner, evaluate=False), "xor": sp.Xor(x > 5, inner, evaluate=False),
         "equivalent": sp.Equivalent(x < 1, inner, evaluate=False)}[connective]
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,))
    T = S.image(ecs.Formula(x, (c,)), inverse=y, coords=y)
    with pytest.raises(ec.DomainError):
        T.gamma(y).evaluate(y=0, b=1)
    assert T.gamma(y).evaluate(y=0.5, b=1) == 1.0


def test_an_image_keeps_the_bound_variable_of_a_sum():
    y = sp.Symbol("y", real=True)
    k = sp.Sum(x, (x, 1, 3))                           # = 6, its index bound
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), domain=(sp.Gt(k, k - 1, evaluate=False),))
    T = S.image(2 * x, inverse=y / 2, coords=y)
    assert T.gamma(y).evaluate(y=0.5) == 4.0           # Γ[2x] = 4 Γ[x] = 4


def test_the_message_of_to_numeric_never_evaluates_a_pole():
    c = sp.Gt(sp.Add(b, sp.Mul(sp.Float(0), sp.cot(0, evaluate=False), evaluate=False), evaluate=False), 0,
              evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,), domain=(c,))
    with pytest.raises(ec.InputError):
        S.to_numeric(b=1)


def test_a_plain_condition_is_read_quickly():
    F = ecs.Formula(x, (x > 0,))
    assert F.conditions == (x > 0,)
