"""The bridge to layer 2 (G50): the tangent germ of a structure, the Mehler germ of an Ornstein–Uhlenbeck structure,
the adapter of functions, pickles.

Exact values: under N(0, 1) with Γ[I] = 1 (drift −x/2), Γ[x²](½) = 1 and ℒx²(½) = 1 − ¼ = ¾; with φ = χ = x²,
T = E[(ℒφ)χ] = E[(1 − x²)x²] = −2 and ℰ(φ, χ) = ½E[4x²] = 2, so that for φ in the domain the four averaged limits are
(theoretical, practical, symmetric, singular) = (−ℰ, −T − 2ℰ, −ℰ, T + ℰ) = (−2, −2, −2, 0). Outside the domain (the
uniform law on [0, 1] with Γ[I] = 1, φ = χ = I, under the external additive germ of standard deviation 1):
(0, −1, −½, ½). Product N(0, 1) ⊗ N(0, 1), weights (1, ¼), F = xy at (½, 1): Γ = 1·1 + ¼·¼ = 1.0625,
ℒ = −¼·1 + ¼·(−½·1)·½ = −0.3125."""

import math
import pickle

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck()


def within(est, err, target, slack=1e-12):
    return abs(est - target) <= err + slack * max(1.0, abs(target))


def test_tangent_germ_of_ou():
    g = O.germ()
    assert isinstance(g, lim.Germ) and g.dim == 1 and g.expansion == "scale"
    em = lim.emergence(lambda u: u * u, g, at=0.5)
    assert within(em.gamma, em.gamma_error, 1.0) and within(em.bias, em.bias_error, 0.75)
    assert abs(em.gamma - 1.0) < 1e-8 and abs(em.bias - 0.75) < 1e-8


def test_tangent_germ_of_a_product():
    P = st.product(O, O, weights=(1.0, 0.25))
    g = P.germ()
    assert g.dim == 2
    F = P.points_function(lambda x, y: x * y)
    em = lim.emergence(F, g, at=[0.5, 1.0])
    assert within(em.gamma, em.gamma_error, 1.0625) and within(em.bias, em.bias_error, -0.3125)


def test_mehler_germ_when_gamma_over_variance_rounds_below_one():
    # 0.01 / 0.1² = 0.9999999999999999 in floating point: Γ[I] = σ² all the same
    S = st.ornstein_uhlenbeck(std=0.1, gamma=0.01)
    g = S.germ(kind="mehler")
    ref = lim.mehler(std=0.1, gauge="time")
    x, z = np.array([0.03, -0.2]), np.array([0.5, 1.5])
    assert np.array_equal(g.perturb(x, z, 0.01), ref.perturb(x, z, 0.01))


def test_weak_limits_in_the_domain():
    r = lim.weak_limits(lambda X: X * X, lambda X: X * X, O.germ(), law=O.law)
    for name, target in (("theoretical", -2.0), ("practical", -2.0), ("symmetric", -2.0), ("singular", 0.0)):
        assert within(getattr(r, name), r.errors[name], target, 1e-9), name
    assert abs(r.energy - 2.0) < 1e-8


def test_weak_limits_outside_the_domain_under_an_external_germ():
    U = st.uniform(0.0, 1.0, gamma=1.0)
    r = lim.weak_limits(lambda X: X, lambda X: X, lim.additive(std=1.0), law=U.law)
    for name, target in (("theoretical", 0.0), ("practical", -1.0), ("symmetric", -0.5), ("singular", 0.5)):
        assert within(getattr(r, name), r.errors[name], target, 1e-9), name


def test_germ_refused_off_the_whole_space():
    U = st.uniform(0.0, 1.0, gamma="no_boundary")
    with pytest.raises(ec.GermError):
        U.germ()
    g = U.germ(extend=True)                                     # the user declares the functions extended
    em = lim.emergence(lambda u: u * u, g, at=0.5)
    c = float(U.diffusion(at=0.5)[0, 0])
    a = float(U.drift(at=0.5)[0])
    assert within(em.gamma, em.gamma_error, c) and within(em.bias, em.bias_error, a + c)
    with pytest.raises(ec.InputError):
        O.germ(extend=1)
    with pytest.raises(ec.InputError):
        O.germ(kind="other")


def test_mehler_germ_of_ou():
    g = O.germ(kind="mehler")
    ref = lim.mehler(gauge="time")
    x = np.array([-1.0, 0.5, 3.0])
    z = np.array([0.3, -1.2, 0.7])
    assert np.array_equal(g.perturb(x, z, 0.01), ref.perturb(x, z, 0.01))
    with pytest.raises(ec.GermError):
        st.ornstein_uhlenbeck(gamma=2.0).germ(kind="mehler")
    with pytest.raises(ec.GermError):
        st.uniform(0.0, 1.0, gamma=1.0).germ(kind="mehler")


def test_germs_of_structures_pickle():
    x = np.array([-1.0, 0.5, 3.0])
    z = np.array([0.3, -1.2, 0.7])
    for S in (O, st.jacobi(2.0, 3.0), O.image(ec.exp, inverse=ec.log)):
        g = S.germ(extend=True)
        xs = x if S.support[0][0] == -math.inf else np.array([0.2, 0.5, 0.7])
        g2 = pickle.loads(pickle.dumps(g))
        assert np.array_equal(g2.perturb(xs, z, 0.01), g.perturb(xs, z, 0.01))
    P = st.product(O, O, weights=(1.0, 0.25))
    g = P.germ()
    X = np.array([[0.1, 0.2], [0.3, -0.4]])
    Z = np.array([[1.0, -1.0], [0.5, 0.25]])
    assert np.array_equal(pickle.loads(pickle.dumps(g)).perturb(X, Z, 0.1), g.perturb(X, Z, 0.1))
    gm = O.germ(kind="mehler")
    assert np.array_equal(pickle.loads(pickle.dumps(gm)).perturb(x, z, 0.1), gm.perturb(x, z, 0.1))


def test_tangent_germ_values():
    g = O.germ()
    x = np.array([0.5])
    z = np.array([1.0])
    s = 0.04
    assert g.perturb(x, z, s)[0] == pytest.approx(0.5 + s * (-0.25) + math.sqrt(s) * 1.0, rel=1e-15)


def test_points_function():
    P = st.product(O, O)
    F = P.points_function(lambda x, y: x * y)
    assert np.array_equal(F(np.array([[1.0, 2.0], [3.0, 4.0]])), np.array([3.0, 8.0]))
    G = O.points_function(lambda x: x + 1.0)
    assert np.array_equal(G(np.array([1.0, 2.0])), np.array([2.0, 3.0]))
    assert pickle.loads(pickle.dumps(O.points_function(math.fabs)))(-2.0) == 2.0
    with pytest.raises(ec.InputError):
        O.points_function(3.0)
