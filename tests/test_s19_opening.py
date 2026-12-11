"""Narrow cases left at the end of the formal layer: the negation of a relation, a declared condition read as received,
the bound of the derivative of x**y in y when x**y is subnormal, the scalar path of the derivative of a power."""

import numpy as np
import pytest

from errorcalculus import _rounding as rnd

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
import errorcalculus.symbolic as ecs  # noqa: E402

x, b = sp.symbols("x b", real=True)


def test_the_negation_of_a_relation_is_its_contrary():
    c = sp.Not(sp.Eq(b, 0), evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,), domain=(c,))
    assert S.to_numeric(b=1).gamma(lambda u: u, at=0.0) == 1.0
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric(b=0)


@pytest.mark.parametrize("zero", [sp.Float(0), sp.Integer(0)])
@pytest.mark.parametrize("which", ["div", "log"])
def test_a_declared_condition_is_read_as_received(zero, which):
    t = sp.Pow(x, -1, evaluate=False) if which == "div" else sp.log(x, evaluate=False)
    h = sp.Add(b, sp.Mul(zero, t, evaluate=False), evaluate=False)
    S = ecs.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,), domain=(sp.Gt(h, 0, evaluate=False),))
    with pytest.raises(ec.DomainError):
        S.gamma(x).evaluate(x=0 if which == "div" else -0.5, b=1)
    with pytest.raises(ec.InputError, match="support"):
        S.to_numeric(b=1)
    assert S.gamma(x).evaluate(x=0.5, b=1) == 1.0


def test_the_bound_of_the_derivative_in_y_covers_a_subnormal_power():
    mp = pytest.importorskip("mpmath")
    t = rnd.trace(lambda u, v: 1e308 * u ** v, rnd.inputs((1e-100, 3.1)), 1)[0]
    with mp.workdps(100):
        X, Y = mp.mpf(1e-100), mp.mpf(3.1)
        exact = mp.mpf(1e308) * X ** Y * mp.log(X)
    assert abs(mp.mpf(float(t.g[1])) - exact) <= mp.mpf(float(t.eg[1]))


@pytest.mark.parametrize("xv,yv", [(0.3, 0.7), (2.0, 3.0), (1e-300, 0.5), (1e300, 1.5), (0.5, -2.0)])
def test_the_scalar_derivative_of_a_power_is_the_array_one(xv, yv):
    with np.errstate(all="ignore"):
        f = np.power(np.float64(xv), np.float64(yv))
        s = rnd._dpow(np.float64(xv), np.float64(yv), f)
        a = rnd._dpow(np.array([xv]), np.array([yv]), np.array([f]))[0]
    assert np.ndim(s) == 0
    assert (s == a) or (s != s and a != a)
