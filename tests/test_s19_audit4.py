"""Layer 3: the tolerance of each component at an interface, the two sides compared before the point, a disjunction
with an undefined member at conversion, bound variables of a multiple sum."""
import math

import pytest

import errorcalculus as ec
from errorcalculus import structures as st
from errorcalculus.errors import NonDifferentiableError

O = st.ornstein_uhlenbeck()


@pytest.mark.parametrize("width", [7.0, 0.07, 0.7, 11.0, 0.123, 1.0])
def test_quintic_plateau_joins_in_c2(width):
    # q(u) = 10u³ − 15u⁴ + 6u⁵, u = x/width: (q, q′, q″) = (1, 0, 0) at u = 1, as the constant branch
    def plateau(x):
        if x <= 0:
            return 0.0
        if x >= width:
            return 1.0
        u = x / width
        return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5

    assert O.gamma(plateau, at=width) == 0.0
    assert O.local_bias(plateau, at=width) == 0.0
    assert O.gamma(plateau, at=0.0) == 0.0


def test_one_component_does_not_hide_another():
    P = st.product(O, O)
    with pytest.raises(NonDifferentiableError):
        P.gamma(lambda x, y: 1e12 * x + (y if y >= 0 else -y), lambda x, y: y, at=(0.0, 0.0))


def test_sides_compared_before_an_unfollowed_point_branch():
    w = ec.wrap(math.sin, gradient=lambda t: [math.cos(t)], hessian=lambda t: [[-math.sin(t)]])

    def f(x):
        return x if x > 0 else (-x if x < 0 else w(x))

    for call in (lambda: O.gamma(f, at=0.0), lambda: O.local_bias(f, at=0.0), lambda: O.flux(f, at=0.0)):
        with pytest.raises(NonDifferentiableError):
            call()


sp = pytest.importorskip("sympy")
sy = pytest.importorskip("errorcalculus.symbolic")


def test_disjunction_with_an_undefined_member_is_not_converted():
    x = sp.Symbol("x", real=True)
    h = sp.Gt(sp.Add(1, sp.Mul(0, sp.cot(x), evaluate=False), evaluate=False), 0, evaluate=False)
    S = sy.structure_from_density(1, 1, x, support=(-1, 1), domain=(sp.Or(x < 1, h, evaluate=False),))
    with pytest.raises(ec.DomainError):
        S.gamma(x).evaluate(x=0)
    with pytest.raises(ec.InputError):
        S.to_numeric()


def test_disjunction_with_defined_members_is_converted():
    x = sp.Symbol("x", real=True)
    S = sy.structure_from_density(1, 1, x, support=(-1, 1), domain=(sp.Or(x < 1, x > 5, evaluate=False),))
    assert S.to_numeric().gamma(lambda u: u, at=0.0) == pytest.approx(1.0)


def test_multiple_sum_keeps_the_scope_of_its_indices():
    x = sp.Symbol("x", real=True)
    i, j = sp.symbols("i j", real=True)
    k = sp.Sum(i, (i, 1, j), (j, 1, 3))                          # 1 + 3 + 6 = 10
    c = sp.Gt(k, k - 1, evaluate=False)
    assert float(sy.Formula(x, (c,)).evaluate(x=0)) == 0.0
