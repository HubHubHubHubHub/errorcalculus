"""G42: the Ornstein–Uhlenbeck structure on N(m, σ²) with Γ[I] = γ.

Bouleau 2003, Example III.2, p. 34 (m = 0, σ = γ = 1): Γ[u] = u′², Af = ½f″ − ½ I·f′, 𝒟A = {f ∈ L²: f″ − x f′ ∈ L²}.
For N(m, σ²) and Γ[I] = γ, the drift deduced from the law is a(x) = (pc)′/(2p) = −(γ/σ²)(x − m)/2, and the energy of
the normalised Hermite polynomial h_q = He_q((x − m)/σ)/√q! is γq/(2σ²) (q/2 only when γ = σ²). Expected values are
closed forms, or exact values computed with sympy outside the library (written next to each literal).
"""

import math
import pickle

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim
from errorcalculus import structures as st


def he(q):
    """Probabilists' Hermite polynomial He_q, written with the operators of the engine."""
    def f(x):
        a, b = 1.0, x
        if q == 0:
            return a + 0.0 * x
        for k in range(1, q):
            a, b = b, x * b - k * a
        return b
    return f


def test_pointwise_gamma_and_bias_of_the_book():
    ou = st.ornstein_uhlenbeck()
    assert ou.gamma(lambda x: x ** 2, at=0.5) == pytest.approx(1.0, rel=1e-15, abs=0)       # (2x)² at 0.5
    assert ou.local_bias(lambda x: x ** 2, at=0.5) == pytest.approx(0.75, rel=1e-15, abs=0)  # 1 − x²
    assert ou.bias(lambda x: x ** 2, at=0.5) == pytest.approx(0.75, rel=1e-15, abs=0)
    # Af = ½f″ − ½x f′ for f = sin: −½ sin x − ½ x cos x
    x = 1.3
    assert ou.bias(ec.sin, at=x) == pytest.approx(-0.5 * math.sin(x) - 0.5 * x * math.cos(x), rel=1e-14, abs=0)


@pytest.mark.parametrize("m,s,g", [(0.0, 1.0, None), (1.0, 2.0, 3.0), (-3.0, 0.5, 1.0), (1e3, 1e-2, 2e-4)])
def test_coefficients_and_pointwise_calculus(m, s, g):
    ou = st.ornstein_uhlenbeck(mean=m, std=s, gamma=g)
    gam = s * s if g is None else g
    for x in (m - 2 * s, m, m + 0.7 * s):
        assert ou.diffusion(at=x).shape == (1, 1) and ou.drift(at=x).shape == (1,)
        assert ou.diffusion(at=x)[0, 0] == pytest.approx(gam, rel=1e-15, abs=0)
        assert ou.drift(at=x)[0] == pytest.approx(-(gam / s ** 2) * (x - m) / 2, rel=1e-14, abs=1e-15 * gam / s)
        dens = math.exp(-((x - m) / s) ** 2 / 2) / (s * math.sqrt(2 * math.pi))
        assert ou.density(at=x) == pytest.approx(dens, rel=1e-14, abs=0)
        assert ou.log_density(at=x) == pytest.approx(math.log(dens), rel=1e-14, abs=1e-14)
        f = lambda u: u ** 3                              # f′ = 3x², f″ = 6x
        assert ou.gamma(f, at=x) == pytest.approx(gam * 9 * x ** 4, rel=1e-14, abs=0)
        expected = -(gam / s ** 2) * (x - m) / 2 * 3 * x ** 2 + 0.5 * gam * 6 * x
        assert ou.local_bias(f, at=x) == pytest.approx(expected, rel=1e-12, abs=1e-12 * gam * abs(x) * (1 + x * x / s ** 2))


@pytest.mark.parametrize("m,s,g", [(0.0, 1.0, None), (1.0, 2.0, 3.0), (2.0, 0.5, 1.0)])
@pytest.mark.parametrize("q", [1, 2, 3, 4, 5, 6])
def test_energy_of_hermite_polynomials(m, s, g, q):
    ou = st.ornstein_uhlenbeck(mean=m, std=s, gamma=g)
    gam = s * s if g is None else g
    h = he(q)
    hq = lambda x: h((x - m) / s) / math.sqrt(math.factorial(q))
    E = ou.energy(hq)
    assert isinstance(E, st.Integral) and E.status == "checked"
    assert E.value == pytest.approx(gam * q / (2 * s * s), rel=1e-13, abs=0)


def test_energy_matches_the_exact_oracle():
    ou = st.ornstein_uhlenbeck(mean=1.0, std=2.0, gamma=3.0)
    # sympy: ℰ(x³, x²) = 117 ; ℰ(e^{x/3}, x) = exp(5/9)/2 ; ℰ(x², e^{−x/2}) = 3/2
    assert ou.energy(lambda x: x ** 3, lambda x: x ** 2).value == pytest.approx(117.0, rel=1e-13, abs=0)
    assert ou.energy(lambda x: ec.exp(x / 3), lambda x: x).value == pytest.approx(math.exp(5 / 9) / 2, rel=1e-13,
                                                                                   abs=0)
    assert ou.energy(lambda x: x ** 2, lambda x: ec.exp(-x / 2)).value == pytest.approx(1.5, rel=1e-13, abs=0)


@pytest.mark.parametrize("m,s,g,lam,tau,x0", [
    (1.0, 2.0, None, 0.5, 0.3, 1.75),
    (1.0, 2.0, 3.0, 0.5, 0.3, 1.75),
    (-2.0, 0.5, 1.0, -1.5, 2.0, 0.0),
    (0.0, 1.0, None, 1.0, 0.05, -1.0),
    (0.0, 1.0, 2.5, 0.25, 5.0, 3.0),
])
def test_semigroup_is_mehler(m, s, g, lam, tau, x0):
    """P_t e^{λx}(x0) = exp(λ(m + r(x0 − m)) + λ²σ²(1 − r²)/2), r = e^{−θ/2}, θ = tγ/σ² (time change of the
    generator −(γ/σ²)(x − m)/2 ∂ + (γ/2) ∂²)."""
    ou = st.ornstein_uhlenbeck(mean=m, std=s, gamma=g)
    gam = s * s if g is None else g
    r = math.exp(-0.5 * tau * gam / s ** 2)
    exact = math.exp(lam * (m + r * (x0 - m)) + lam ** 2 * s ** 2 * (1 - r * r) / 2)
    val = ou.semigroup(lambda x: np.exp(lam * x), tau=tau, at=x0)
    assert val == pytest.approx(exact, rel=1e-12, abs=0)


def test_semigroup_oracle_value():
    # sympy: exp(1/2 (1 + e^{−3/20}·3/4) + (1/4)·4·(1 − e^{−3/10})/2) = 2.5918097602171605...
    ou = st.ornstein_uhlenbeck(mean=1.0, std=2.0)
    assert ou.semigroup(lambda x: np.exp(0.5 * x), tau=0.3, at=1.75) == pytest.approx(2.5918097602171605, rel=1e-13,
                                                                                         abs=0)


@pytest.mark.parametrize("q", [1, 2, 3, 4])
def test_semigroup_on_hermite(q):
    """P_τ h_q = e^{−qτ/2} h_q on the reduced coordinate (γ = σ²)."""
    m, s, tau, x0 = 0.5, 1.5, 0.7, 1.1
    ou = st.ornstein_uhlenbeck(mean=m, std=s)
    h = he(q)
    val = ou.semigroup(lambda x: h((x - m) / s), tau=tau, at=x0)
    assert val == pytest.approx(math.exp(-q * tau / 2) * h((x0 - m) / s), rel=1e-12, abs=1e-14)


def test_semigroup_is_ou_semigroup_bit_for_bit():
    """Same code path (an implementation property): the structure's semigroup is ou_semigroup at the time τγ/σ²."""
    f = lambda x: np.cos(x) + x ** 3
    for m, s, g, tau in ((0.0, 1.0, None, 0.4), (1.0, 2.0, None, 1.3), (1.0, 2.0, 3.0, 0.4)):
        ou = st.ornstein_uhlenbeck(mean=m, std=s, gamma=g)
        gam = s * s if g is None else g
        a = ou.semigroup(f, tau=tau, at=0.3)
        b = lim.ou_semigroup(f, tau=tau * (gam / (s * s)), at=0.3, mean=m, std=s)
        assert a == b


def test_identity_in_domain_and_assumptions():
    ou = st.ornstein_uhlenbeck(mean=1.0, std=2.0, gamma=3.0)
    A = ou.assumptions
    for k in ("normalized", "closable", "identity_energy_finite", "reflecting_closure", "coordinates_in_domain"):
        assert isinstance(A[k], st.Assumption)
        assert A[k].status == "by construction"
    assert ou.boundary == "none" and ou.support == ((-math.inf, math.inf),) and ou.dim == 1 and ou.weights is None
    assert ou.bias(lambda x: x, at=0.0) == pytest.approx(0.375, rel=1e-15, abs=0)     # −(3/4)(0 − 1)/2


def test_picklable():
    ou = st.ornstein_uhlenbeck(mean=1.0, std=2.0, gamma=3.0)
    ou2 = pickle.loads(pickle.dumps(ou))
    assert ou2.drift(at=0.3)[0] == ou.drift(at=0.3)[0]
    assert ou2.assumptions["closable"] == ou.assumptions["closable"]
