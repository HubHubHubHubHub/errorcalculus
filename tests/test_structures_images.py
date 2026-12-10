"""Images of error structures (G46, G47): diffeomorphisms that keep a box, finite branches, the affine image of a
Gaussian structure.

Expected values, computed exactly outside the library (sympy):
- N(0, 1), Γ[I] = 1, image by exp (and by exp(−x)): at y = 2, c = 4, a = 1 − log 2, p = φ(log 2)/2,
  Γ[y³] = 576, ℒy³ = 36 − 12 log 2;
- Beta(2, 3) with c = x(1 − x) (Jacobi), image by 1/(1 + x) (decreasing, onto (½, 1)): at y = 0.8, c = 48/625,
  a = −18/125, p = 675/256; ℰ[y²] = 167/10 − 24 log 2;
- the shear (x, y + x²) of N(0, 1)⊗N(0, 1), Γ = |∇u|²: at (u, v) = (½, 1), c = [[1, 1], [1, 2]], a = (−¼, ⅜),
  Γ[uv] = 5/2, ℒ[uv] = 15/16;
- Bouleau 2003, Example IV.2, p. 53–54 (read on the page image): two independent Exp(1) with Γ = g(u_x² + u_y²),
  U = (min, max − min): U*P = 2e^{−2s}e^{−t}, Γ_U = ḡ[[1, −1], [−1, 2]] (here g = 1); with Γ = h(x)u_x² + h(y)u_y²,
  h = 1 + x², Γ_U = [[h(s), −h(s)], [−h(s), h(s) + h(s + t)]] ([[5/4, −5/4], [−5/4, 9/2]] at (½, 1)); interior drift
  of the image (−½, 0);
- |x| under N(0, 1): Γ_X[I] = 1 (the mean of Γ, not of a gradient: E[sgn | |x|] = 0), a_X = −y/2, density 2φ(y),
  ℒ_X y² = 1 − y² (x² is in the domain of the source);
- the affine image 2X₁ − 3X₂ + ½ of N(1, 4) (Γ = 3) ⊗ N(−1, ¼) (Γ = 0.7): N(11/2, 73/4), Γ = 183/10, drift at 1
  equal to 1647/730.
"""

import math
import pickle

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

INF = math.inf
LOG2 = math.log(2.0)
O = st.ornstein_uhlenbeck()
J = st.jacobi(2.0, 3.0)


def close(a, b, rel=1e-13):
    return abs(a - b) <= rel * max(abs(b), 1e-300)


# ---------------------------------------------------------------------------------------------- diffeomorphisms, d = 1
@pytest.mark.parametrize("func,inverse", [(ec.exp, ec.log), (lambda x: ec.exp(-x), lambda y: -ec.log(y))])
def test_exp_image(func, inverse):
    E = O.image(func, inverse=inverse)
    assert isinstance(E, st.ImageStructure) and E.dim == 1
    assert E.support == ((0.0, INF),)
    assert close(float(E.diffusion(at=2.0)[0, 0]), 4.0)
    assert close(float(E.drift(at=2.0)[0]), 1.0 - LOG2)
    assert close(E.density(at=2.0), math.exp(-LOG2 ** 2 / 2.0) / math.sqrt(2.0 * math.pi) / 2.0)
    assert close(E.gamma(lambda y: y ** 3, at=2.0), 576.0)
    assert close(E.local_bias(lambda y: y ** 3, at=2.0), 36.0 - 12.0 * LOG2)
    assert close(E.bias(lambda y: y, at=2.0), 1.0 - LOG2)        # e^{±x} is in the domain of the source


def test_exp_image_agrees_with_lognormal():
    L = st.lognormal(s0=1.0, sigma=1.0, r=0.5, t=1.0)          # s₀ exp(σx + (r − σ²/2)t), x ~ N(0, 1): exp(x)
    E = O.image(ec.exp, inverse=ec.log)
    for y in (0.3, 1.0, 2.0, 7.0):
        assert close(float(E.drift(at=y)[0]), float(L.drift(at=y)[0]), 1e-13)
        assert close(float(E.diffusion(at=y)[0, 0]), float(L.diffusion(at=y)[0, 0]), 1e-13)


def test_decreasing_image_of_jacobi():
    Ji = J.image(lambda x: 1.0 / (1.0 + x), inverse=lambda y: 1.0 / y - 1.0)
    assert Ji.support == ((0.5, 1.0),)
    assert close(float(Ji.diffusion(at=0.8)[0, 0]), 48.0 / 625.0)
    assert close(float(Ji.drift(at=0.8)[0]), -18.0 / 125.0)
    assert close(Ji.density(at=0.8), 675.0 / 256.0)
    e = Ji.energy(lambda y: y * y)
    assert e.status == "checked" and close(e.value, 16.7 - 24.0 * LOG2, 1e-12)


def test_domain_is_transported():
    U = st.uniform(0.0, 1.0, gamma=1.0)
    Q = U.image(lambda x: x * x, inverse=ec.sqrt)
    assert Q.domain(lambda y: y).status == "refuted"             # x² has the flux 2x ≠ 0 at 1
    with pytest.raises(ec.BoundaryError):
        Q.bias(lambda y: y, at=0.5)
    with pytest.raises(ec.BoundaryError):
        Q.bias(lambda y: y, at=0.5, assume_in_domain=True)


def test_inverse_checked():
    with pytest.raises(ec.TransportError):
        O.image(lambda x: x * x, inverse=ec.sqrt)              # not injective on ℝ: sqrt(x²) = |x|
    with pytest.raises(ec.TransportError):
        O.image(ec.exp, inverse=lambda y: ec.log(y) + 1e-3)


@pytest.mark.parametrize("kw", [dict(), dict(inverse=ec.log, branches=(ec.log,)), dict(inverse=3.0),
                                dict(branches=()), dict(branches=ec.log)])
def test_image_arguments(kw):
    with pytest.raises(ec.InputError):
        O.image(ec.exp, **kw)


def test_image_pickles_and_scales():
    E = O.image(ec.exp, inverse=ec.log)
    E2 = pickle.loads(pickle.dumps(E))
    assert E2.drift(at=2.0)[0] == E.drift(at=2.0)[0]
    W = E.scaled(0.25)
    assert close(float(W.diffusion(at=2.0)[0, 0]), 1.0) and W.weights == (0.25,)


def test_image_sample_and_law():
    E = O.image(ec.exp, inverse=ec.log)
    z = E.sample(2000, seed=3)
    assert z.shape == (1, 2000) and np.all(z > 0.0)
    assert np.array_equal(z, np.exp(O.sample(2000, seed=3)))
    L = E.law
    X, W = L.nodes(32)
    assert abs(math.fsum(W * X[0]) - math.exp(0.5)) < 1e-12        # E e^X = e^{1/2}


# ---------------------------------------------------------------------------------------------- diffeomorphisms, d = 2
SHEAR = dict(inverse=lambda u, v: (u, v - u * u), support=((-INF, INF), (-INF, INF)))


def test_shear_of_a_gaussian_product():
    P = st.product(O, O)
    S = P.image(lambda x, y: (x, y + x * x), **SHEAR)
    at = (0.5, 1.0)
    assert S.dim == 2 and S.support == ((-INF, INF), (-INF, INF))
    assert S.assumptions["image_support"].status == "declared"
    C = S.diffusion(at=at)
    assert np.allclose(C, [[1.0, 1.0], [1.0, 2.0]], rtol=1e-13, atol=0.0)
    a = S.drift(at=at)
    assert close(a[0], -0.25) and close(a[1], 0.375)
    assert close(S.density(at=at), math.exp(-13.0 / 32.0) / (2.0 * math.pi))
    assert close(S.gamma(lambda u, v: u * v, at=at), 2.5)
    assert close(S.local_bias(lambda u, v: u * v, at=at), 0.9375)
    # the same values by the pointwise calculus of layer 1 with c and a at the point
    m = ec.Model(order=2)
    u, v = m.correlated(list(at), cov=C, bias=list(a))
    F = u * v
    assert close(F.gamma, 2.5, 1e-13) and close(F.bias, 0.9375, 1e-13)


def test_shear_needs_a_declared_support():
    P = st.product(O, O)
    with pytest.raises(st.StructureError):
        P.image(lambda x, y: (x, y + x * x), inverse=lambda u, v: (u, v - u * u))
    B = st.product(st.uniform(0.0, 1.0, gamma=1.0), st.uniform(0.0, 1.0, gamma=1.0))
    with pytest.raises(st.StructureError):                     # a parallelogram is not a box
        B.image(lambda x, y: (x, y + x), inverse=lambda u, v: (u, v - u), support=((0.0, 1.0), (0.0, 2.0)))


def test_coordinatewise_image_of_a_product():
    P = st.product(O, J)
    # dimension 2: the support is declared (a map diagonal at the nodes may mix the coordinates between them)
    S = P.image(lambda x, y: (ec.exp(x), 1.0 / (1.0 + y)), inverse=lambda u, v: (ec.log(u), 1.0 / v - 1.0),
                support=((0.0, INF), (0.5, 1.0)))
    assert S.support == ((0.0, INF), (0.5, 1.0)) and S.assumptions["image_support"].status == "declared"
    C = S.diffusion(at=(2.0, 0.8))
    assert close(C[0, 0], 4.0) and C[0, 1] == 0.0 and close(C[1, 1], 48.0 / 625.0)


# ---------------------------------------------------------------------------------------------- branches
def _exp1(gamma):
    return st.ErrorStructure.from_density(lambda x: ec.exp(-x), gamma, support=(0.0, INF))


def _one(x):
    return 1.0 + 0.0 * x


def _h(x):
    return 1.0 + x * x


IV2 = dict(branches=(lambda s, t: (s, s + t), lambda s, t: (s + t, s)), support=((0.0, INF), (0.0, INF)))


@pytest.mark.parametrize("gam,expected", [(_one, [[1.0, -1.0], [-1.0, 2.0]]), (_h, [[1.25, -1.25], [-1.25, 4.5]])])
def test_bouleau_example_iv2(gam, expected):
    X = _exp1(gam)
    U = st.product(X, X).image(lambda x, y: (min(x, y), max(x, y) - min(x, y)), **IV2)
    at = (0.5, 1.0)
    assert np.allclose(U.diffusion(at=at), expected, rtol=1e-13, atol=0.0)
    assert close(U.density(at=at), 2.0 * math.exp(-2.0), 1e-12)
    assert U.assumptions["branches_exhaustive"].status == "declared"
    if gam is _one:
        a = U.drift(at=at)
        assert close(a[0], -0.5, 1e-12) and abs(a[1]) <= 1e-12


def test_absolute_value_of_a_normal():
    A = O.image(abs, branches=(lambda y: y, lambda y: -y), support=(0.0, INF))
    assert A.gamma(lambda y: y, at=0.7) == 1.0                  # Γ averaged, not a gradient
    assert close(float(A.drift(at=0.7)[0]), -0.35)
    assert close(A.density(at=0.7), 2.0 * math.exp(-0.245) / math.sqrt(2.0 * math.pi))
    assert close(A.local_bias(lambda y: y * y, at=0.7), 0.51)
    assert close(A.bias(lambda y: y * y, at=0.7), 0.51)          # x² in the domain of the source
    with pytest.raises(ec.BoundaryError):                       # |x| is not established in the domain of the source
        A.bias(lambda y: y, at=0.7)


def test_branches_checked():
    with pytest.raises(ec.TransportError):                       # a missing branch: the negative nodes are not found
        O.image(abs, branches=(lambda y: y,), support=(0.0, INF))
    with pytest.raises(ec.TransportError):                       # a wrong branch
        O.image(abs, branches=(lambda y: y, lambda y: -2.0 * y), support=(0.0, INF))
    with pytest.raises(ec.TransportError):                       # the same preimage twice
        O.image(abs, branches=(lambda y: y, lambda y: y, lambda y: -y), support=(0.0, INF))
    with pytest.raises(ec.InputError):                           # branches need a declared support
        O.image(abs, branches=(lambda y: y, lambda y: -y))


# ---------------------------------------------------------------------------------------------- affine Gaussian image
def test_affine_image_of_a_gaussian_product():
    P = st.product(st.ornstein_uhlenbeck(mean=1.0, std=2.0, gamma=3.0),
                   st.ornstein_uhlenbeck(mean=-1.0, std=0.5, gamma=0.7))
    Y = P.image([[2.0, -3.0]], shift=0.5)
    assert isinstance(Y, st.OrnsteinUhlenbeck) and Y.support == ((-INF, INF),)
    assert close(float(Y.diffusion(at=1.0)[0, 0]), 18.3)
    assert close(float(Y.drift(at=1.0)[0]), 1647.0 / 730.0)
    L = Y.law
    X, W = L.nodes(8)
    m = math.fsum(W * X[0])
    assert close(m, 5.5, 1e-14) and close(math.fsum(W * (X[0] - m) ** 2), 18.25, 1e-13)
    Z = O.image([[2.0]], shift=1.0)
    # 2X + 1 of N(0, 1) with Γ = 1: N(1, 4), c = 4, a(y) = −½ (4/4)(y − 1) = −1 at y = 3
    assert close(float(Z.diffusion(at=0.0)[0, 0]), 4.0) and close(float(Z.drift(at=3.0)[0]), -1.0)


def test_affine_image_refusals():
    P = st.product(O, O)
    with pytest.raises(ec.InputError):
        P.image([[1.0, 0.0], [0.0, 1.0]])                        # k ≥ 2: a later version
    with pytest.raises(st.StructureError):
        P.image([[0.0, 0.0]])                                    # a Dirac law
    with pytest.raises(ec.InputError):
        st.product(O, J).image([[1.0, 1.0]])                     # not Gaussian
    with pytest.raises(ec.InputError):
        P.image([[1.0, 1.0, 1.0]])
