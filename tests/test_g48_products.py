"""G48: products of structures — Γ = Σ wₙ cₙ ∂ₙf ∂ₙg, ℒ = Σ wₙ (aₙ ∂ₙf + ½ cₙ ∂ₙₙf), the energy of a tensor by
sections (ℰ[f ⊗ g] = w₁ℰ₁[f]E[g²] + w₂E[f²]ℰ₂[g]), weights kept, nested products flattened.

Exact values (sympy, independently of the module) for OU(0, 1) ⊗ Jacobi(2, 3) with weights (1, ¼), F = x²y,
G = x + y², at (½, 3/10): Γ[F] = 597/6400, Γ[F, G] = 2463/8000, ℒF = 77/320; ℰ[xy] = 1/8, ℰ[F] = 19/40."""

import math
import pickle

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck()
J = st.jacobi(2.0, 3.0)
P = st.product(O, J, weights=(1.0, 0.25))
PT = (0.5, 0.3)


def F(x, y):
    return x * x * y


def G(x, y):
    return x + y * y


def test_pointwise_against_exact_values():
    assert P.dim == 2 and P.weights == (1.0, 0.25)
    assert P.gamma(F, at=PT) == pytest.approx(597 / 6400, rel=1e-13)
    assert P.gamma(F, G, at=PT) == pytest.approx(2463 / 8000, rel=1e-13)
    assert P.local_bias(F, at=PT) == pytest.approx(77 / 320, rel=1e-13)
    assert np.allclose(P.diffusion(at=PT), np.diag([1.0, 0.25 * 0.21]), rtol=1e-15, atol=0)
    assert np.allclose(P.drift(at=PT), [-0.25, 0.25 * 0.5 * (2 - 1.5)], rtol=1e-15, atol=0)


def test_energy_by_sections():
    e = P.energy(lambda x, y: x * y)
    assert e.status == "checked" and e.value == pytest.approx(1 / 8, rel=1e-12)
    assert P.energy(F).value == pytest.approx(19 / 40, rel=1e-12)


def test_density_is_the_product():
    assert P.density(at=PT) == pytest.approx(O.density(at=0.5) * J.density(at=0.3), rel=1e-15)
    assert P.log_density(at=PT) == pytest.approx(O.log_density(at=0.5) + J.log_density(at=0.3), rel=1e-15)


def test_weights_compose_with_scaled_and_nesting():
    Q = st.product(st.product(O.scaled(2.0), J, weights=(1.0, 3.0)), O, weights=(0.5, 1.0))
    assert Q.dim == 3 and Q.weights == (1.0, 1.5, 1.0)                  # 0.5·1·2, 0.5·3, 1
    assert Q.scaled(2.0).weights == (2.0, 3.0, 2.0)
    assert Q.factor_names == ("f0", "f1", "f2")
    assert st.product(O, J, names=("x", "y")).factor_names == ("x", "y")
    # the d = 1 restriction of a product is the factor with its weight
    one = st.product(J, weights=(0.25,))
    assert one.dim == 1 and one.gamma(lambda y: y * y, at=(0.3,)) == pytest.approx(J.gamma(lambda y: y * y, at=0.3) / 4,
                                                                                   rel=1e-15)


def test_bias_by_sections():
    """d ≥ 2: membership is not checked at the nodes: not established, unless declared; a refuted section raises even
    when declared (the uniform with constant Γ: the section y ↦ y has the boundary flux)."""
    with pytest.raises(st.BoundaryError, match="not established"):
        P.bias(F, at=PT)
    assert P.bias(F, at=PT, assume_in_domain=True) == pytest.approx(77 / 320, rel=1e-13)
    U = st.product(O, st.uniform(0.0, 1.0, gamma=1.0))
    with pytest.raises(st.BoundaryError, match="refuted"):
        U.bias(lambda x, y: x + y, at=(0.1, 0.5), assume_in_domain=True)


def test_assumptions_are_the_conjunction():
    U = st.product(O, st.uniform(0.0, 1.0, gamma=1.0))
    assert U.assumptions["coordinates_in_domain"].status == "refuted"
    assert P.assumptions["coordinates_in_domain"].status == "by construction"


@pytest.mark.parametrize("call", [
    lambda: P.domain(F), lambda: P.check_generator(F, G), lambda: P.check_drift(lambda x: x),
    lambda: P.flux(F, at=PT),
])
def test_one_dimensional_diagnostics_refuse(call):
    with pytest.raises(ec.InputError, match="dimension"):
        call()


@pytest.mark.parametrize("bad", [
    dict(weights=(1.0,)), dict(weights=(1.0, -1.0)), dict(weights=(1.0, math.inf)), dict(names=("a", "a")),
    dict(names=("a",)),
])
def test_product_arguments(bad):
    with pytest.raises(ec.InputError):
        st.product(O, J, **bad)


def test_product_refuses_non_structures():
    with pytest.raises(ec.InputError):
        st.product(O, "J")
    with pytest.raises(ec.InputError):
        st.product()


def test_points():
    with pytest.raises(ec.InputError):
        P.gamma(F, at=0.5)
    with pytest.raises(ec.InputError):
        P.gamma(F, at=(0.5, 1.3))                       # outside [0, 1]


def test_sample_and_pickle():
    z = P.sample(1000, seed=2)
    assert z.shape == (2, 1000) and np.all((z[1] >= 0) & (z[1] <= 1))
    Q = pickle.loads(pickle.dumps(P))
    assert Q.gamma(F, at=PT) == P.gamma(F, at=PT)
