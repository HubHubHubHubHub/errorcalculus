"""Layer 3, audit of the whole layer: jumps of f between the nodes, branches decided at a tie, the null form, the
coefficients read at a point, underflow in Γ and in check_drift, the check grid of a product, a refusal message."""

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st


def step(x):
    return 1.0 if x > 0 else 0.0


def sign(x):
    return 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)


@pytest.mark.parametrize("f", [step, sign])
def test_a_function_with_a_jump_is_not_taken_in_the_domain(f):
    O = st.ornstein_uhlenbeck()
    assert O.domain(f).status == "not established"
    assert O.domain(f, kinks=(0.0,)).status == "not established"
    with pytest.raises(ec.BoundaryError):
        O.bias(f, at=1.0)
    assert O.energy(f).status == "not established"
    assert O.check_generator(f, lambda x: x).status == "not established"


def test_a_layer_thinner_than_the_rule_is_not_checked():
    O = st.ornstein_uhlenbeck()
    assert O.energy(lambda x: ec.tanh(1000 * x)).status == "not established"


@pytest.mark.parametrize("f", [ec.sin, lambda x: ec.sin(2 * x), lambda x: x ** 3, lambda x: x ** 4 - 3 * x,
                               lambda x: x * ec.exp(-x * x / 4)])
def test_smooth_functions_keep_their_statuses(f):
    O = st.ornstein_uhlenbeck()
    assert O.energy(f).status == "checked"
    assert O.domain(f).status == "checked"
    assert O.check_generator(f, lambda x: x).status == "identity holds"
    assert O.check_generator(f, ec.cos).status == "identity holds"


@pytest.mark.parametrize("f", [lambda x: x if x >= 0 else -x, lambda x: max(x, 0)])
def test_a_branch_decided_at_a_tie_is_refused_at_the_point(f):
    O = st.ornstein_uhlenbeck()
    with pytest.raises(ec.NonDifferentiableError):
        O.local_bias(f, at=0.0)
    with pytest.raises(ec.NonDifferentiableError):
        O.gamma(f, at=0.0)
    assert O.gamma(f, at=1.0) == 1.0
    assert O.local_bias(f, at=1.0) == -0.5
    P = st.product(O, O)
    with pytest.raises(ec.NonDifferentiableError):
        P.local_bias(lambda x, y: f(x) + y, at=(0.0, 1.0))


def test_the_null_form_is_never_concluded_from_the_nodes_in_dimension_2():
    def bump(x):
        t = (x - 0.51) / 0.001
        return (1 - t * t) ** 4 if abs(t) < 1 else 0.0

    with pytest.warns(ec.StructureWarning, match="not taken as the null form"):
        S = st.ErrorStructure.from_density(lambda x, y: 1.0, lambda x, y: [[bump(x), 0.0], [0.0, 0.0]],
                                           support=((0.0, 1.0), (0.0, 1.0)), assume=("reflecting_closure",))
    at = (0.5105, 0.4)
    t = (0.5105 - 0.51) / 0.001
    expected = -4 * t * (1 - t * t) ** 3 / 0.001          # c′(x)/2, c = (1 − t²)⁴, t = (x − 0.51)/0.001
    lb = S.local_bias(lambda x, y: x, at=at)
    assert lb == pytest.approx(expected, rel=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert S.bias(lambda x, y: x, at=at, assume_in_domain=True) == pytest.approx(expected, rel=1e-9)


def test_a_negative_coefficient_read_at_a_point_is_refused():
    S = st.ErrorStructure.from_density(lambda x: 1.0, lambda x: (x - 0.2) ** 2 - 1e-6, support=(0.0, 1.0))
    for call in (lambda: S.diffusion(at=0.2), lambda: S.gamma(lambda x: x, at=0.2),
                 lambda: S.local_bias(lambda x: x, at=0.2)):
        with pytest.raises(ec.StructureError, match="non-negative"):
            call()
    assert S.gamma(lambda x: x, at=0.9) == pytest.approx(0.49 - 1e-6)


def test_a_negative_density_read_at_a_point_is_refused_in_dimension_2():
    S = st.ErrorStructure.from_density(lambda x, y: (x - 0.2) ** 2 - 1e-6, lambda x, y: [[1.0, 0.0], [0.0, 1.0]],
                                       support=((0.0, 1.0), (0.0, 1.0)))
    with pytest.raises(ec.StructureError, match="non-negative"):
        S.density(at=(0.2, 0.3))


def test_gamma_is_symmetric_under_underflow():
    S = st.ornstein_uhlenbeck(gamma=1e-300)
    a = S.gamma(lambda x: 1e-50 * x, lambda x: 1e300 * x, at=0.0)
    b = S.gamma(lambda x: 1e300 * x, lambda x: 1e-50 * x, at=0.0)
    assert a == pytest.approx(b, rel=4e-16, abs=0.0)   # the order of the factors: one ulp at most, as in the normal range
    assert a == pytest.approx(1e-50, rel=1e-14, abs=0.0)


def test_check_drift_does_not_square_a_small_drift_to_zero():
    S = st.ornstein_uhlenbeck(gamma=1e-200)
    r = S.check_drift(lambda x: 1e-200 * x / 2)
    assert r.status == "differs"
    assert r.l2 == pytest.approx(1e-200, rel=1e-10, abs=0.0)
    assert S.check_drift(lambda x: -1e-200 * x / 2).status == "agrees"


def test_the_check_grid_of_a_product_is_capped():
    P = st.product(*[st.ornstein_uhlenbeck()] * 10)
    assert P._check_nodes().shape[1] <= 6 ** 6


def test_the_constant_affine_image_names_the_perimeter():
    with pytest.raises(ec.StructureError, match="outside the perimeter"):
        st.ornstein_uhlenbeck().image([[0.0]])


def test_gamma_keeps_its_bits_in_the_normal_range():
    S = st.ornstein_uhlenbeck(mean=0.3, std=1.7, gamma=2.0)
    for x in (-3.0, -0.4, 0.0, 0.9, 2.5):
        f1 = float(np.cos(x)) * 3.0          # the cosine the library uses (math.cos may differ by an ulp)
        assert S.gamma(lambda t: 3.0 * ec.sin(t), at=x) == (2.0 * f1) * f1
    assert np.isfinite(S.gamma(lambda t: t * t, at=1e150))
