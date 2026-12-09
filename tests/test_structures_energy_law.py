"""energy(method, budget, seed), the law of a structure, multiplicative(law=Law).

Exact values: ℰ[I] = γ/2 under OU (Γ[I] = γ); ℰ[x²] = ½E[4x²] = 2 under N(0, 1), Γ[I] = 1; for Beta(2, 3) with
c = x(1 − x), ℰ[I] = ½E[x(1 − x)] = ½·(2·3)/(5·6) = 1/10; the multiplicative structure on Gamma(k, θ) with Γ[I] = α²x²
has the drift ½α²x(k + 1 − x/θ)."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck()
J = st.jacobi(2.0, 3.0)


def test_default_energy_is_unchanged():
    a = O.energy(lambda x: x * x)
    b = O.energy(lambda x: x * x, method="auto")
    c = O.energy(lambda x: x * x, method="quadrature")
    assert a == b == c and a.value == pytest.approx(2.0, rel=1e-14)


def test_budget_of_the_quadrature():
    e = J.energy(lambda x: x, budget=30)                    # n + n/2 ≤ 30: n = 20
    assert e.status == "checked" and e.value == pytest.approx(0.1, rel=1e-13) and "20" in e.method


def test_sampled_energy():
    e = J.energy(lambda x: x, method="sampling", budget=20000, seed=4)
    assert e.status == "sampled" and "20000" in e.method
    assert abs(e.value - 0.1) < 5 * e.error and e.error < 1e-3
    e2 = J.energy(lambda x: x, method="sampling", budget=20000, seed=4)
    assert e2.value == e.value                              # a seed fixes the draws
    P = st.product(O, J, weights=(1.0, 0.25))
    ep = P.energy(lambda x, y: x * y, method="sampling", budget=4000, seed=1)
    assert ep.status == "sampled" and abs(ep.value - 0.125) < 5 * ep.error


@pytest.mark.parametrize("kw", [dict(method="exact"), dict(seed=3), dict(nodes=8, budget=20), dict(budget=0),
                                dict(budget=5), dict(method="sampling", nodes=8), dict(method="sampling", kinks=(0.5,))])
def test_energy_arguments(kw):
    with pytest.raises(ec.InputError):
        J.energy(lambda x: x, **kw)


def test_law_of_the_factories():
    assert repr(O.law) == repr(lim.Law.normal())
    assert repr(st.uniform(0.0, 2.0, gamma=1.0).law) == repr(lim.Law.uniform(low=0.0, high=2.0))
    L = J.law
    assert L.dim == 1 and L.has_quadrature
    X, W = L.nodes(16)
    assert abs(math.fsum(W * X[0]) - 0.4) < 1e-14          # Gauss–Jacobi: the mean of Beta(2, 3) exactly


def test_multiplicative_on_a_law_with_a_density():
    L = lim.Law.from_density(lambda x: x ** 1.5 * ec.exp(-x / 2.0), support=(0.0, math.inf), scale=5.0)
    S = st.multiplicative(L, alpha=0.3)
    R = st.multiplicative("gamma", alpha=0.3, shape=2.5, scale=2.0)
    for x in (0.4, 3.0, 9.0):
        assert S.drift(at=x)[0] == pytest.approx(R.drift(at=x)[0], rel=1e-12)
        assert S.gamma(lambda t: t, at=x) == pytest.approx(R.gamma(lambda t: t, at=x), rel=1e-15)
    assert S.assumptions["coordinates_in_domain"].status == "checked"
    with pytest.raises(ec.InputError):
        st.multiplicative(lim.Law.normal(), alpha=0.3)
    with pytest.raises(ec.InputError):
        st.multiplicative(L, alpha=0.3, shape=2.0)
    with pytest.raises(ec.InputError):
        st.multiplicative(lim.Law.from_density(lambda x: ec.exp(-x * x), support=(-math.inf, math.inf)), alpha=0.3)
