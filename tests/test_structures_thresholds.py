"""The thresholds of the images and of the boxes, one rule each, with every witness found so far (0.3). Each expected
value is exact (elementary, given in the comments).

- inversion: 1e-9 of the source seen through the Jacobian at the point, plus the traced rounding of the evaluation;
- branches: two preimages are distinct when their displacement should be seen in φ and is not;
- Jacobian: the sign and the logarithm of the determinant of the floats, exactly;
- conormal flux: direction by direction, 0 only if the rounding of that contraction explains it;
- trace: only on a side where the normal diffusion is positive;
- null form in dimension ≥ 2: the domain is L², which nodes do not decide: declared;
- affine Gaussian image: exact sums of the stored data, rounded once;
- layers near a side of a box: a graded rule along the normals;
- coordinates of a separable image of a product: factor by factor."""

import math
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

INF = math.inf
SQ = ((0.0, 1.0), (0.0, 1.0))
R2 = ((-INF, INF), (-INF, INF))
PI = math.pi


def _one(x, y):
    return 1.0 + 0.0 * x


def _identity(x):
    return x


def _box(c, density=_one, support=SQ, reflecting=True, **kw):
    if reflecting:
        kw.setdefault("assume", ("reflecting_closure",))
    return st.ErrorStructure.from_density(density, c, support=support, **kw)


# --- inversion --------------------------------------------------------------------------------------------------------
def test_inverse_wrong_after_a_translation_of_the_source_or_of_the_image():
    with pytest.raises(ec.TransportError):
        st.ornstein_uhlenbeck(mean=1e12).image(lambda x: x - 1e12, inverse=lambda y: y + 1e12 + 100.0)
    with pytest.raises(ec.TransportError):
        st.ornstein_uhlenbeck().image(lambda x: x + 1e12, inverse=lambda y: y - 1e12 + 100.0)


def test_exact_inverse_after_a_translation():
    S = st.ornstein_uhlenbeck(mean=1e12).image(lambda x: x - 1e12, inverse=lambda y: y + 1e12)
    assert S.density(at=0.0) == pytest.approx(1.0 / math.sqrt(2.0 * PI), rel=1e-12)
    T = st.ornstein_uhlenbeck().image(lambda x: x + 1e12, inverse=lambda y: y - 1e12)
    assert T.density(at=1e12) == pytest.approx(1.0 / math.sqrt(2.0 * PI), rel=1e-12)


def test_size_of_the_image_does_not_widen_the_inversion():
    def inverse(y):
        return math.log(y) / 3 + (0.1 if y == 1e-6 else 0.0)

    S = st.ornstein_uhlenbeck().image(lambda x: ec.exp(3 * x), inverse=inverse, support=(0.0, INF))
    with pytest.raises(ec.TransportError):
        S.density(at=1e-6)
    x = math.log(2e-6) / 3                                 # p_Y = p(x)/(3y), c_Y = 9y²
    assert S.density(at=2e-6) == pytest.approx(math.exp(-x * x / 2) / math.sqrt(2 * PI) / 6e-6, rel=1e-12)
    assert float(S.diffusion(at=2e-6)[0, 0]) == pytest.approx(3.6e-11, rel=1e-12)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_margin_that_overflows_does_not_accept():
    O = st.ornstein_uhlenbeck(mean=1.1e308, std=1e307, gamma=1e308)

    def inverse(y):
        return 1.2e308 if y == 0.0 else y + 1.1e308

    S = O.image(lambda x: x - 1.1e308, inverse=inverse)
    with pytest.raises(ec.TransportError):
        S.density(at=0.0)


def test_rounding_of_a_large_intermediate():
    # φ(x) = x − ½ in exact arithmetic; at y = 0 the evaluation through 1e4 leaves 3.6e-13
    S = st.ornstein_uhlenbeck().image(lambda x: x + 1e4 + 0.1 - 1e4 - 0.1 - 0.5, inverse=lambda y: y + 0.5)
    assert S.density(at=0.0) == pytest.approx(math.exp(-0.125) / math.sqrt(2 * PI), rel=1e-12)
    assert float(S.diffusion(at=0.0)[0, 0]) == 1.0


def test_source_near_a_finite_end():
    # exp(−x) dx on ]0, ∞[ seen by log: an inverse wrong by 1e-10 at x = 1e-20 is wrong by ten orders of magnitude
    E = st.multiplicative("exponential", alpha=1.0)

    def inverse(y):
        return ec.exp(y) + (1e-10 if y == math.log(1e-20) else 0.0)

    S = E.image(ec.log, inverse=inverse, support=(-INF, INF))
    with pytest.raises(ec.TransportError):
        S.density(at=math.log(1e-20))
    assert float(S.diffusion(at=-30.0)[0, 0]) == pytest.approx(1.0, rel=1e-12)      # Γ[log x] = x²/x²


# --- branches ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("second", [2.0 ** -50, 1e-10, -1e-10, 0.0])
def test_two_writings_of_one_branch_are_refused(second):
    with pytest.raises(ec.TransportError):
        st.ornstein_uhlenbeck().image(_identity, branches=(_identity, lambda y: y * (1.0 + second)),
                                      support=(-INF, INF))


@pytest.mark.parametrize("y", [2.0 ** -45, 1e-10, 0.5])
def test_close_branches_stay_distinct(y):
    S = st.ornstein_uhlenbeck(mean=1.0).image(lambda x: abs(x - 1.0), branches=(lambda t: 1 + t, lambda t: 1 - t),
                                              support=(0.0, INF))
    assert S.gamma(_identity, at=y) == pytest.approx(1.0, rel=1e-14)
    assert S.density(at=y) == pytest.approx(2 * math.exp(-y * y / 2) / math.sqrt(2 * PI), rel=1e-12)


def test_branches_of_a_discontinuous_map():
    # x ↦ 2x mod 1 on [0, 1]: two branches of the same slope; the image of the uniform law is uniform, Γ = 4
    S = st.uniform(0.0, 1.0, gamma=1.0).image(lambda x: 2 * x if x < 0.5 else 2 * x - 1,
                                              branches=(lambda y: y / 2, lambda y: (y + 1) / 2), support=(0.0, 1.0))
    assert S.density(at=0.3) == pytest.approx(1.0, rel=1e-14)
    assert S.gamma(_identity, at=0.3) == pytest.approx(4.0, rel=1e-14)


# --- Jacobian ---------------------------------------------------------------------------------------------------------
def test_jacobian_with_columns_of_very_different_units():
    P = st.product(st.ornstein_uhlenbeck(std=1e-200, gamma=1e-200), st.ornstein_uhlenbeck(std=1e200, gamma=1e200))
    S = P.image(lambda x, y: (1e200 * x + 1e-200 * y, 1e200 * x + 2e-200 * y),
                inverse=lambda u, v: ((2 * u - v) / 1e200, (v - u) / 1e-200), support=R2)
    assert S.density(at=(0.0, 0.0)) == pytest.approx(1.0 / (2.0 * PI), rel=1e-12)     # det J = 1


# --- conormal flux ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("c, f", [
    (lambda x, y: [[1.0, 0.0], [0.0, 1e8 * y * (1 - y)]], lambda x, y: x + y),
    (lambda x, y: [[1e8 * x * (1 - x), 0.0], [0.0, 1.0]], lambda x, y: y),
    (lambda x, y: [[1.0, 0.0], [0.0, 1.0]], lambda x, y: x + 1e7 * x ** 2 * (1 - x) ** 2),
    (lambda x, y: [[1.0 + 1e8 * x * (1 - x), 0.0], [0.0, 1.0]], lambda x, y: x),
    (lambda x, y: [[1.0, 0.3], [0.3, 1.0]], lambda x, y: ec.cos(PI * y)),
])
def test_flux_is_read_in_its_own_direction(c, f):
    with pytest.raises(ec.BoundaryError, match="conormal flux"):
        _box(c).bias(f, at=(0.4, 0.45), assume_in_domain=True)


@pytest.mark.parametrize("w", [1e-100, 1.0, 1e100])
def test_flux_explained_by_rounding_is_zero(w):
    S = _box(lambda x, y: [[w, 0.0], [0.0, w]])
    x, y = 0.3, 0.4
    value = PI ** 2 * (math.cos(2 * PI * x) * math.sin(PI * y) ** 2 + math.sin(PI * x) ** 2 * math.cos(2 * PI * y))
    assert S.bias(lambda x, y: ec.sin(PI * x) ** 2 * ec.sin(PI * y) ** 2, at=(x, y),
                  assume_in_domain=True) == pytest.approx(w * value, rel=1e-12)


def test_flux_killed_by_the_coefficient():
    S = _box(lambda x, y: [[x * (1 - x), 0.0], [0.0, 1e8 * y * (1 - y)]])
    # ½(c₁₁)′ + ½(c₂₂)′ = ½(1 − 2x) + ½·1e8(1 − 2y)
    assert S.bias(lambda x, y: x + y, at=(0.3, 0.4), assume_in_domain=True) == pytest.approx(0.2 + 1e7, rel=1e-12)


# --- trace ------------------------------------------------------------------------------------------------------------
def test_trace_hidden_by_a_large_interior():
    S = _box(lambda x, y: [[1.0, 0.0], [0.0, 1.0]], reflecting=False)
    with pytest.raises(ec.BoundaryError, match="trace"):
        S.bias(lambda x, y: 1.0 + 1e7 * ec.sin(PI * x) * ec.sin(PI * y), at=(0.3, 0.4), assume_in_domain=True)
    v = S.bias(lambda x, y: ec.sin(PI * x) * ec.sin(PI * y), at=(0.3, 0.4), assume_in_domain=True)
    assert v == pytest.approx(-PI ** 2 * math.sin(0.3 * PI) * math.sin(0.4 * PI), rel=1e-12)


def test_no_trace_where_the_normal_diffusion_vanishes():
    S = _box(lambda x, y: [[x ** 2 * (1 - x) ** 2, 0.0], [0.0, y ** 2 * (1 - y) ** 2]], reflecting=False)
    assert S.assumptions["coordinates_in_domain"].status == "not established"
    with pytest.raises(ec.BoundaryError, match="not established"):
        S.bias(lambda x, y: 1.0 + 0 * x, at=(0.3, 0.4))
    assert S.bias(lambda x, y: 1.0 + 0 * x, at=(0.3, 0.4), assume_in_domain=True) == 0.0


# --- null form --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [lambda x, y: 1 / x, lambda x, y: 1000 + 1 / x, lambda x, y: 1e-160 / x,
                               lambda x, y: 1e160 + 0 * x, lambda x, y: 1.0 + x])
def test_null_form_needs_the_declaration(f):
    S = _box(lambda x, y: [[0.0, 0.0], [0.0, 0.0]], reflecting=False)
    with pytest.raises(ec.BoundaryError, match="not established"):
        S.bias(f, at=(0.5, 0.5))
    assert S.bias(f, at=(0.5, 0.5), assume_in_domain=True) == 0.0


# --- Ornstein–Uhlenbeck and affine images -------------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore::errorcalculus.StructureWarning")
def test_null_gamma_with_a_variance_that_underflows():
    S = st.ornstein_uhlenbeck(std=1e-200, gamma=0.0)
    assert float(S.drift(at=1.0)[0]) == 0.0 and S.local_bias(_identity, at=1.0) == 0.0


def test_affine_image_uses_the_stored_gamma():
    s = 1e-160
    Y = st.ornstein_uhlenbeck(std=s, gamma=s * s).image([[1e160]])
    expected = float(Fraction(s * s) * Fraction(1e160) ** 2)
    assert float(Y.diffusion(at=0.0)[0, 0]) == pytest.approx(expected, rel=1e-15)     # 0.99998886718268…


def test_affine_image_sums_before_rounding():
    a, g = 0.3, 2e-323
    O = st.ornstein_uhlenbeck(gamma=g)
    Y = st.product(O, O).image([[a, a]])
    assert float(Y.diffusion(at=0.0)[0, 0]) == float(2 * Fraction(a) ** 2 * Fraction(g)) == 5e-324
    b = 1.5e-162                                             # variance 2b² = 4.5e-324, standard deviation √2 b
    N = st.ornstein_uhlenbeck(gamma=1.0)
    with pytest.raises(ec.InputError):
        st.product(N, N).image([[1e-170, 1e-170]])           # Γ = 2e-340 is not representable: not the null form
    Z = st.product(N, N).image([[b, b]])
    assert Z.density(at=0.0) == pytest.approx(1 / (math.sqrt(2.0) * b * math.sqrt(2 * PI)), rel=1e-13)


# --- layers near a side ---------------------------------------------------------------------------------------------------
def _layer(x):
    return 1.0 + 1e4 * ec.exp(-1e8 * x * x)


@pytest.mark.parametrize("q", [lambda x, y: _layer(x), lambda x, y: _layer(1.0 - x), lambda x, y: _layer(y)])
def test_layer_of_the_density_near_a_side_is_refused(q):
    # mass 1 + √π/2 = 1.886…; the two rules both give 1
    with pytest.raises(st.StructureError, match="near the side"):
        _box(lambda x, y: [[1.0, 0.0], [0.0, 1.0]], density=q)


def test_layer_of_gamma_or_of_the_function_is_not_established():
    S = _box(lambda x, y: [[_layer(x), 0.0], [0.0, 1.0]])
    assert S.assumptions["identity_energy_finite"].status == "not established"
    assert S.energy(lambda x, y: x).status == "not established"
    T = _box(lambda x, y: [[1.0, 0.0], [0.0, 1.0]])
    E = T.energy(lambda x, y: ec.exp(-1e4 * x))               # ℰ = ½·1e8·(1/2e4) = 2500
    assert E.status == "not established" and "near the side" in E.message


# the last column: the energy is checked with 4 nodes per panel, which do not resolve sin(20x) to 1e-6
@pytest.mark.parametrize("q, z, status", [
    (lambda x, y: ec.exp(5 * x), math.expm1(5.0) / 5.0, "checked"),
    (lambda x, y: 2.0 + ec.sin(20 * x), 2.0 + (1 - math.cos(20.0)) / 20.0, "not established"),
    (lambda x, y: 1.0 + x * y, 1.25, "checked")])
def test_smooth_densities_pass_the_graded_rule(q, z, status):
    S = _box(lambda x, y: [[1.0, 0.0], [0.0, 1.0]], density=q)
    assert S.density(at=(0.3, 0.6)) == pytest.approx(float(q(0.3, 0.6)) / z, rel=1e-11)
    assert S.energy(lambda x, y: x).value == pytest.approx(0.5, rel=1e-11)
    assert S.energy(lambda x, y: x).status == status


# --- separable images of products ---------------------------------------------------------------------------------------
def test_identity_image_of_a_product_keeps_the_coordinates():
    P = st.product(st.ornstein_uhlenbeck(), st.jacobi(2, 3))
    S = P.image(lambda x, y: (x, y), inverse=lambda u, v: (u, v), support=((-INF, INF), (0.0, 1.0)))
    assert S.assumptions["coordinates_in_domain"].status == "checked"
    at = (0.2, 0.3)
    x, y = S.inputs(ec.Model(order=2), at=at)
    a, b = P.inputs(ec.Model(order=2), at=at)
    assert (x * y).bias == pytest.approx((a * b).bias, rel=1e-13)
    assert S.bias_operator().apply(lambda u, v: u * v, at=at) == pytest.approx(
        P.bias_operator().apply(lambda u, v: u * v, at=at), rel=1e-13)


def test_separable_image_by_factors():
    P = st.product(st.ornstein_uhlenbeck(), st.uniform(0.0, 1.0, gamma=1.0))
    S = P.image(lambda x, y: (ec.exp(x), 2 * y), inverse=lambda u, v: (ec.log(u), v / 2),
                support=((0.0, INF), (0.0, 2.0)))
    assert S.assumptions["coordinates_in_domain"].status == "refuted"     # flux of 2y: 2 at both ends
    Q = st.product(st.ornstein_uhlenbeck(), st.ornstein_uhlenbeck(mean=1.0, std=2.0))
    T = Q.image(lambda x, y: (ec.exp(x), -y), inverse=lambda u, v: (ec.log(u), -v), support=((0.0, INF), (-INF, INF)))
    assert T.assumptions["coordinates_in_domain"].status == "checked"
    u, v = T.inputs(ec.Model(order=2), at=(math.e, 0.5))
    # A[eˣ] = eˣ(1 − x)/2 at x = 1; A[−y] = (y − 1)/2 at y = −½
    assert u.bias == pytest.approx(0.0, abs=1e-15) and v.bias == pytest.approx(-0.75, rel=1e-13)


def test_a_map_that_branches_is_not_taken_as_separable():
    def b(x):
        t = (x - 0.5) / 0.02
        return (1 - t * t) ** 3 if -1 < t < 1 else 0.0

    P = st.product(st.uniform(0.0, 1.0, gamma="no_boundary"), st.ornstein_uhlenbeck())
    S = P.image(lambda x, y: (x, y + 0.2 * b(x)), inverse=lambda u, v: (u, v - 0.2 * b(u)),
                support=((0.0, 1.0), (-INF, INF)))
    assert S.assumptions["coordinates_in_domain"].status == "not established"


def test_tracing_changes_no_value():
    S = st.ornstein_uhlenbeck().image(ec.exp, inverse=ec.log, support=(0.0, INF))
    y = 1.7
    assert float(S.diffusion(at=y)[0, 0]) == float(np.exp(np.log(y))) ** 2
