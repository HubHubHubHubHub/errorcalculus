"""Layer 3: the running bound of rounding at an interface (cancellations, products, compositions, bounds that are not
finite), and a disjunction holding other connectors at conversion."""
import numpy as np
import pytest

from errorcalculus import structures as st
from errorcalculus.errors import NonDifferentiableError

O = st.ornstein_uhlenbeck()
W = 0.9


def _pow(x, n):
    r = 1.0
    for _ in range(n):
        r = r * x
    for _ in range(n):
        r = r / W
    return r


def _q(x):
    return 10 * _pow(x, 3) - 15 * _pow(x, 4) + 6 * _pow(x, 5) - 1


@pytest.mark.parametrize("inner", [_q, lambda x: 2 * _q(x), lambda x: np.sin(_q(x)), lambda x: (x - W) * _q(x)])
def test_c2_join_through_products_and_compositions(inner):
    def f(x):
        return inner(x) if x < W else 0.0

    assert O.gamma(f, at=W) == pytest.approx(0.0, abs=1e-24)
    assert O.local_bias(f, at=W) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("call", [
    lambda: O.gamma(lambda x: 1e12 * x - 1e12 * x + (x if x >= 0 else -x), at=0.0),
    lambda: O.local_bias(lambda x: 1e12 * x - 1e12 * x + (x if x >= 0 else -x), at=0.0),
    lambda: st.product(O, O).gamma(lambda x, y: 1e308 * x - 1e308 * x + (y if y >= 0 else -y), lambda x, y: y,
                                   at=(0.0, 0.0)),
])
def test_a_cancellation_does_not_hide_a_kink(call):
    with pytest.raises(NonDifferentiableError):
        call()


sp = pytest.importorskip("sympy")
sy = pytest.importorskip("errorcalculus.symbolic")


@pytest.mark.parametrize("kind", ["implies", "xor", "equivalent"])
def test_disjunction_holding_other_connectors_is_converted(kind):
    x = sp.Symbol("x", real=True)
    half = sp.Rational(1, 2)
    inner = {"implies": sp.Implies(x < 0, x < half, evaluate=False),
             "xor": sp.Xor(x < 0, x < half, evaluate=False),
             "equivalent": sp.Equivalent(x < 0, x < half, evaluate=False)}[kind]
    S = sy.structure_from_density(1, 1, x, support=(-1, 1), domain=(sp.Or(x < 1, inner, evaluate=False),))
    assert S.to_numeric().gamma(lambda u: u, at=0.0) == pytest.approx(1.0)
