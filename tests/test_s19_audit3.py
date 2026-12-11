"""Layer 3: the branch reserved to a point, the tolerance of each order, a jump beside a cubic, the undefined member of a
connector, a bound variable named as a coordinate, the budget of a bilinear energy."""
import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st
from errorcalculus.errors import NonDifferentiableError

O = st.ornstein_uhlenbeck()


def identity_with_point(x):
    return x if x > 0 else (x if x < 0 else 0.0)


def square_with_point(x):
    return x * x if x * x > 0 else 0.0


@pytest.mark.parametrize("call", [
    lambda: O.gamma(identity_with_point, at=0.0),
    lambda: O.flux(identity_with_point, at=0.0),
    lambda: O.local_bias(square_with_point, at=0.0),
    lambda: O.gamma(lambda x: x if x * x > 0 else 1.0, at=0.0),
    lambda: st.product(O, O).gamma(lambda x, y: identity_with_point(x), at=(0.0, 0.0)),
])
def test_branch_reserved_to_the_point_is_refused(call):
    # the two sides agree (x, or x²), the point itself takes a constant: its derivatives would be 0
    with pytest.raises(NonDifferentiableError):
        call()


def test_branches_that_agree_everywhere_are_accepted():
    assert O.gamma(lambda x: x if x >= 0 else x, at=0.0) == pytest.approx(1.0)
    assert O.local_bias(lambda x: x * x if x >= 0 else x * x, at=0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("call", [
    lambda: O.gamma(lambda x: 1e12 + (x if x >= 0 else -x), at=0.0),
    lambda: O.local_bias(lambda x: 1e12 + (x * x if x >= 0 else -x * x), at=0.0),
])
def test_a_constant_does_not_hide_a_kink(call):
    # f′(0±) = ±1, g″(0±) = ±2: a value of 1e12 must not set the tolerance of a derivative
    with pytest.raises(NonDifferentiableError):
        call()


def test_jump_beside_a_cubic_is_not_checked():
    f = lambda x: x ** 3 + (0.1 if x > 0 else 0.0)  # noqa: E731
    e = O.energy(f)
    assert e.status != "checked"
    assert O.check_generator(f, lambda x: x).status != "identity holds"
    conds = {c.name: c.status for c in O.domain(f).conditions}
    assert conds["finite_energy"] != "checked"


@pytest.mark.parametrize("f", [lambda x: x, lambda x: x ** 3, lambda x: x ** 4 - 3 * x, ec.sin,
                               lambda x: ec.sin(2 * x), ec.cos, lambda x: ec.exp(x / 2),
                               lambda x: x * ec.exp(-x * x / 4)])
def test_smooth_functions_keep_their_status(f):
    assert O.energy(f).status == "checked"


def test_bilinear_budget_counts_f_and_g():
    n = {"f": 0, "g": 0}

    def f(x):
        n["f"] += 1
        return x

    def g(x):
        n["g"] += 1
        return 2 * x

    e = O.energy(f, g, budget=96)
    assert e.evaluations <= 96 and n["f"] + n["g"] <= 96
    assert e.value == pytest.approx(1.0)


sp = pytest.importorskip("sympy")
sy = pytest.importorskip("errorcalculus.symbolic")


@pytest.mark.parametrize("which", ["antecedent false", "consequent true"])
def test_implies_with_an_undefined_member_is_undecided(which):
    x, y, b = sp.symbols("x y b", real=True)
    h = sp.Gt(sp.Add(b, sp.Mul(0, sp.cot(x), evaluate=False), evaluate=False), 0, evaluate=False)
    c = sp.Implies(x < -1, h, evaluate=False) if which == "antecedent false" else sp.Implies(h, x < 1, evaluate=False)
    S = sy.structure_from_density(1, 1, x, support=(-1, 1), parameters=(b,))
    T = S.image(sy.Formula(x, (c,)), inverse=y, coords=y)
    with pytest.raises(ec.DomainError):
        T.gamma(y).evaluate(y=0, b=1)


def test_bound_variable_named_as_the_target_coordinate():
    x = sp.symbols("x", real=True)
    k = sp.Sum(x, (x, 1, 3))
    S = sy.structure_from_density(1, 1, x, support=(-1, 1), domain=(sp.Gt(k, k - 1, evaluate=False),))
    T = S.image(2 * x, inverse=x / 2, coords=x)
    assert float(T.gamma(x).evaluate(x=0.5)) == pytest.approx(4.0)
