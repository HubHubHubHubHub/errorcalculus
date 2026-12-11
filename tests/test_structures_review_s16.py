"""Review of the images, the densities of dimension d ≥ 2 and the germs (0.3, third part). Each expected value is
exact (elementary, given in the comments).

- a matrix Γ[I] that is not positive in its own units is refused (det [[1e20, 2], [2, 1e-20]] = −3);
- the conormal flux of a function is read against the scale of that contraction, not against a large coefficient of
  another direction (f = y with c = diag(1e8 x(1 − x), 1): flux ±1 on the horizontal sides), and a function whose
  gradient vanishes on the boundary is not refuted by its rounding (sin²(πx) sin²(πy): ½Δf);
- the affine image keeps a representable diffusion (σ = 1e150, M = 1e-200: Γ = 1e-100);
- the support of an image in dimension ≥ 2 is declared (a shear hidden between the nodes would be a wrong box);
- log_density is read without the round trip through the density;
- the null form: every function is in the domain, the generator is 0;
- an inverse that is wrong at the point asked is refused there;
- the mass of a log-density is not exponentiated (log q = 1000);
- branches that are distinct but close (±1e-10), and structures in small or large units (Jacobian 1e-340);
- the kinks of a report of an image are those of the image."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

SQ = ((0.0, 1.0), (0.0, 1.0))
O = st.ornstein_uhlenbeck()


def _one(x, y):
    return 1.0 + 0.0 * x


def test_matrix_not_positive_in_its_units_is_refused():
    with pytest.raises(st.StructureError):
        st.ErrorStructure.from_density(_one, lambda x, y: [[1e20, 2.0], [2.0, 1e-20]], support=SQ)


def test_tangential_coefficient_does_not_hide_a_normal_flux():
    S = st.ErrorStructure.from_density(_one, lambda x, y: [[1e8 * x * (1 - x), 0.0 * x], [0.0 * y, 1.0 + 0.0 * y]],
                                       support=SQ, assume=("reflecting_closure", "coordinates_in_domain"))
    assert S.assumptions["coordinates_in_domain"].status == "refuted"
    with pytest.raises(ec.BoundaryError):
        S.bias(lambda x, y: y, at=(0.3, 0.4), assume_in_domain=True)


def test_vanishing_gradient_on_the_boundary_is_not_refuted_by_rounding():
    S = st.ErrorStructure.from_density(_one, lambda x, y: [[1.0 + 0 * x, 0.0 * x], [0.0 * y, 1.0 + 0 * y]],
                                       support=SQ, assume=("reflecting_closure",))

    def f(x, y):
        return ec.sin(math.pi * x) ** 2 * ec.sin(math.pi * y) ** 2

    # ½Δf = π²[cos(2πx) sin²(πy) + sin²(πx) cos(2πy)]
    x, y = 0.3, 0.4
    expected = math.pi ** 2 * (math.cos(2 * math.pi * x) * math.sin(math.pi * y) ** 2
                               + math.sin(math.pi * x) ** 2 * math.cos(2 * math.pi * y))
    assert S.bias(f, at=(x, y), assume_in_domain=True) == pytest.approx(expected, rel=1e-12)


def test_affine_image_keeps_a_small_diffusion():
    Y = st.ornstein_uhlenbeck(std=1e150).image([[1e-200]])
    assert float(Y.diffusion(at=1e-50)[0, 0]) == pytest.approx(1e-100, rel=1e-13)
    assert float(Y.drift(at=1e-50)[0]) == pytest.approx(-5e-51, rel=1e-13)
    Z = st.ornstein_uhlenbeck(std=1e-150).image([[1e200]])
    assert float(Z.diffusion(at=1e50)[0, 0]) == pytest.approx(1e100, rel=1e-13)


def test_support_of_an_image_of_dimension_two_is_declared():
    U = st.uniform(0.0, 1.0, gamma=1.0)
    P = st.product(U, U)
    with pytest.raises(ec.InputError, match="support"):
        P.image(lambda x, y: (x, 2.0 * y), inverse=lambda u, v: (u, 0.5 * v))
    S = P.image(lambda x, y: (x, 2.0 * y), inverse=lambda u, v: (u, 0.5 * v), support=((0.0, 1.0), (0.0, 2.0)))
    assert S.assumptions["image_support"].status == "declared"


def test_log_density_without_round_trip():
    S = st.ErrorStructure.from_density(lambda x, y: math.log(1000.0) - 1000.0 * x, lambda x, y: [[1.0, 0.0],
                                                                                                  [0.0, 1.0]],
                                       support=SQ, log=True, normalize=False)
    assert S.log_density(at=(0.9, 0.5)) == pytest.approx(math.log(1000.0) - 900.0, rel=1e-15)


def test_null_form_coordinates_in_the_domain():
    # a callable that vanishes at the nodes is not taken as the null form (a warning)
    with pytest.warns(ec.StructureWarning, match="not taken as the null form"):
        S = st.ErrorStructure.from_density(_one, lambda x, y: [[0.0, 0.0], [0.0, 0.0]], support=SQ)
    assert S.assumptions["coordinates_in_domain"].status != "by construction"
    assert S.bias(lambda x, y: 1.0 + x, at=(0.2, 0.3), assume_in_domain=True) == 0.0


def test_inverse_wrong_at_the_point_is_refused():
    U = st.uniform(0.0, 1.0, gamma=1.0)

    def bump(y):
        t = (y - 0.5) / 0.02
        return (1 - t * t) ** 3 if -1 < t < 1 else 0.0

    J = U.image(lambda x: x, inverse=lambda y: y + 0.1 * bump(y))       # passes at the 16 nodes
    with pytest.raises(ec.TransportError):
        J.gamma(lambda y: y * y, at=0.5)
    assert J.gamma(lambda y: y * y, at=0.2) == pytest.approx(0.16, rel=1e-14)


@pytest.mark.parametrize("c", [0.0, 700.0, 1000.0, -1000.0])
def test_log_density_constant_normalises(c):
    S = st.ErrorStructure.from_density(lambda x, y: c + 0.0 * x, lambda x, y: [[1.0, 0.0], [0.0, 1.0]], support=SQ,
                                       log=True)
    assert S.density(at=(0.3, 0.4)) == pytest.approx(1.0, rel=1e-13)


def test_close_branches_are_distinct():
    A = O.image(abs, branches=(lambda y: y, lambda y: -y), support=(0.0, math.inf))
    assert A.gamma(lambda y: y, at=1e-10) == 1.0
    small = st.ornstein_uhlenbeck(std=1e-10)
    B = small.image(abs, branches=(lambda y: y, lambda y: -y), support=(0.0, math.inf))
    assert B.gamma(lambda y: y, at=1e-10) == pytest.approx(1e-20, rel=1e-14)


def test_units_far_from_one():
    P = st.product(st.ornstein_uhlenbeck(std=1e150), st.ornstein_uhlenbeck(std=1e150))
    S = P.image(lambda x, y: (1e-170 * x, 1e-170 * y), inverse=lambda u, v: (u / 1e-170, v / 1e-170),
                support=((-math.inf, math.inf), (-math.inf, math.inf)))
    C = S.diffusion(at=(1e-20, 2e-20))
    assert C[0, 0] == pytest.approx(1e-40, rel=1e-13) and C[1, 1] == pytest.approx(1e-40, rel=1e-13)


def test_mehler_germ_with_gamma_written_as_the_variance():
    sd = 0.1
    st.ornstein_uhlenbeck(std=sd, gamma=sd * sd).germ(kind="mehler")


def test_kinks_of_a_report_of_an_image():
    U = st.uniform(0.0, 1.0, gamma=1.0)
    I = U.image(lambda x: -2.0 * x, inverse=lambda y: -0.5 * y)
    r = I.check_generator(lambda y: abs(y + 0.6), lambda y: 1.0 + 0.0 * y, kinks=(-0.6,))
    assert r.kinks == (-0.6,) and r.status == "identity holds"
