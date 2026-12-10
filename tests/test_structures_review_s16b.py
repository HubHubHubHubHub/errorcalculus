"""Second review of the images, the boxes and the germs (0.3, third part). Each expected value is exact (elementary,
given in the comments).

- the inversion is checked with a rounding margin of the scales of φ, not 1e-9 of them (an inverse wrong by 100
  after a translation of 1e12 is refused; an inverse right up to 5.6e-17 at y = 0 is accepted);
- branches meet only where their preimages coincide (1 ± 2⁻⁴⁵ are distinct);
- a large Jacobian is not taken for a null one (rows balanced before slogdet);
- Γ[I] is divided by its scales before it is symmetrized (no intermediate overflow hides a negative eigenvalue);
- a large constant of a log-density keeps the log of the mass (1e16 on a box of volume 2: density ½);
- the affine image forms its terms from logarithms at extreme scales (w k = 1e-324 or 1e400);
- the null form gives 0 only for a function established in L²;
- the conormal flux of a direction whose derivative is rounding noise is read against the whole contraction;
- an Ornstein–Uhlenbeck structure with gamma = std*std has k = 1 (subnormal variance);
- the kinks of a report of an image are read once."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

SQ = ((0.0, 1.0), (0.0, 1.0))


def test_translated_inverse_wrong_by_100_is_refused():
    with pytest.raises(ec.TransportError):
        S = st.ornstein_uhlenbeck(mean=1e12, std=1.0).image(lambda x: x - 1e12, inverse=lambda y: y + 1e12 + 100.0)
        S.density(at=0.0)


def test_inverse_right_up_to_rounding_at_zero():
    S = st.ornstein_uhlenbeck().image(lambda x: x + 0.1 + 0.2 - 0.3, inverse=lambda y: y - 0.1 - 0.2 + 0.3)
    assert float(S.diffusion(at=0.0)[0, 0]) == pytest.approx(1.0, rel=1e-14)


def test_branches_with_distinct_close_preimages():
    S = st.ornstein_uhlenbeck(mean=1.0, std=1.0).image(lambda x: abs(x - 1.0),
                                                       branches=(lambda y: 1 + y, lambda y: 1 - y),
                                                       support=(0.0, math.inf))
    assert S.gamma(lambda y: y, at=2.0 ** -45) == pytest.approx(1.0, rel=1e-14)


def test_large_jacobian_is_not_an_interface():
    O = st.ornstein_uhlenbeck(std=1e-155)
    S = st.product(O, O).image(lambda x, y: (1e308 * x + 1e308 * y, -1e308 * x + 1e308 * y),
                               inverse=lambda u, v: ((u / 1e308 - v / 1e308) / 2, (u / 1e308 + v / 1e308) / 2),
                               support=((-math.inf, math.inf),) * 2)
    C = S.diffusion(at=(0.0, 0.0))
    # J = 1e308 [[1, 1], [−1, 1]], c = 1e-310 I: J c Jᵀ = 2e306 I
    assert C[0, 0] == pytest.approx(2e306, rel=1e-12) and C[1, 1] == pytest.approx(2e306, rel=1e-12)
    assert abs(C[0, 1]) <= 1e-12 * 2e306


def test_indefinite_matrix_at_large_scale_is_refused():
    C = [[8e307, 1e308], [1e308, 8e307]]                  # (1, −1) C (1, −1)ᵀ = −4e307 < 0
    with pytest.raises(st.StructureError):
        st.ErrorStructure.from_density(lambda x, y: 1.0 + 0.0 * x, lambda x, y: C, support=SQ)


def test_large_log_constant_keeps_the_mass():
    S = st.ErrorStructure.from_density(lambda x, y: 1e16 + 0 * x, lambda x, y: [[1.0, 0.0], [0.0, 1.0]],
                                       support=((0.0, 2.0), (0.0, 1.0)), log=True)
    assert S.density(at=(1.0, 0.5)) == pytest.approx(0.5, rel=1e-14)
    assert S.log_density(at=(1.0, 0.5)) == pytest.approx(-math.log(2.0), rel=1e-14)


def test_affine_image_with_a_tiny_weight():
    P = st.product(st.ornstein_uhlenbeck(std=1e100, gamma=1.0), st.ornstein_uhlenbeck(gamma=1e-123),
                   weights=(1e-124, 1.0))
    Y = P.image([[1.0, 1.0]])
    assert float(Y.diffusion(at=0.0)[0, 0]) == pytest.approx(1.1e-123, rel=1e-13)


def test_affine_image_with_a_huge_weight():
    P = st.product(st.ornstein_uhlenbeck(std=1e-100, gamma=1e100), st.ornstein_uhlenbeck(), weights=(1e100, 1.0))
    Y = P.image([[1e-50, 1.0]])
    # Γ = 1e-100·1e100·1e100 + 1 ≈ 1e100, variance 1e-300 + 1 ≈ 1
    assert float(Y.diffusion(at=0.0)[0, 0]) == pytest.approx(1e100, rel=1e-13)


def test_null_form_refuses_a_function_outside_L2():
    S = st.ErrorStructure.from_density(lambda x, y: 1.0 + 0 * x, lambda x, y: [[0.0, 0.0], [0.0, 0.0]], support=SQ)
    with pytest.raises(ec.BoundaryError):
        S.bias(lambda x, y: 1.0 / x, at=(0.5, 0.5))           # ∫∫ x⁻² = ∞
    assert S.bias(lambda x, y: 1.0 / x, at=(0.5, 0.5), assume_in_domain=True) == 0.0
    assert S.bias(lambda x, y: abs(x - 0.3) + y, at=(0.5, 0.5), assume_in_domain=True) == 0.0


def test_flux_of_a_derivative_that_is_rounding_noise():
    S = st.ErrorStructure.from_density(lambda x, y: 1.0 + 0 * x, lambda x, y: [[1.0, 0.0], [0.0, 1.0]],
                                       support=((0.1, 0.9), (0.0, 1.0)), assume=("reflecting_closure",))

    def f(x, y):                                          # = cos(πy): ½Δf = −½π² cos(πy)
        return (x + 1) ** 3 - (x ** 3 + 3 * x * x + 3 * x + 1) + ec.cos(math.pi * y)

    assert S.bias(f, at=(0.5, 0.4), assume_in_domain=True) == pytest.approx(
        -0.5 * math.pi ** 2 * math.cos(0.4 * math.pi), rel=1e-10)


def test_mehler_with_a_subnormal_variance():
    s = 1e-160
    S = st.ornstein_uhlenbeck(std=s, gamma=s * s)
    S.germ(kind="mehler")
    assert float(S.drift(at=s)[0]) == float(st.ornstein_uhlenbeck(std=s).drift(at=s)[0])


def test_kinks_given_by_an_iterator():
    S = st.uniform(0.0, 1.0, gamma=1.0).image(lambda x: x, inverse=lambda y: y)
    r = S.check_generator(lambda y: abs(y - 0.3), lambda y: 1.0 + 0 * y, kinks=iter((0.3,)))
    assert r.kinks == (0.3,) and r.status == "identity holds"
