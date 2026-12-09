"""Regressions found by the review of the laws with a density, the products and the bridge: each test reproduces a
case (expected values exact: elementary integrals, closed forms)."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _densities
from errorcalculus import limits as lim
from errorcalculus import structures as st

INF = math.inf
O = st.ornstein_uhlenbeck()


# --- laws with a density -------------------------------------------------------------------------------------------
def test_non_integrable_density_at_a_far_end_is_refused():
    """∫ dx/(1e12 + 1 − x) over (1e12, 1e12 + 1) = ∫₀¹ dt/t = ∞: refused, never "checked"."""
    with pytest.raises(ec.StructureError, match="normalizable"):
        st.ErrorStructure.from_density(lambda x: 1 / (1e12 + 1 - x), lambda x: 1 + 0 * x, support=(1e12, 1e12 + 1))
    with pytest.raises(ec.InputError, match="normali"):
        lim.Law.from_density(lambda x: 1 / (1e12 + 1 - x), support=(1e12, 1e12 + 1))


def test_non_integrable_density_at_a_resolved_end_is_detected():
    """∫ dx/(6 − x) over (5, 6) = ∞, at an end the floats resolve (ulp(6) = 8.9e-16): the fitted exponent is −1."""
    with pytest.raises(ec.StructureError, match="not integrable"):
        st.ErrorStructure.from_density(lambda x: 1 / (6 - x), lambda x: 1 + 0 * x, support=(5.0, 6.0))


def test_arcsine_normalisation_to_the_end():
    """Z = ∫₀¹ dx/√(x(1 − x)) = π; the density at ½ is 2/π."""
    S = st.ErrorStructure.from_density(lambda x: 1 / ec.sqrt(x * (1 - x)), lambda x: x * (1 - x),
                                       support=(0.0, 1.0))
    assert S.density(at=0.5) == pytest.approx(2 / math.pi, rel=1e-12)


def test_arcsine_far_from_zero():
    """The same law on (5, 6): Z = π, to the tolerance of the normalisation (1e-10): near 5 and 6, x − 5 and 6 − x
    carry a rounding error of ulp(5)/2 relative to a distance that may be 1e-9."""
    S = st.ErrorStructure.from_density(lambda x: 1 / ec.sqrt((x - 5) * (6 - x)), lambda x: (x - 5) * (6 - x),
                                       support=(5.0, 6.0))
    assert S.assumptions["normalized"].status == "checked"
    assert S.density(at=5.5) == pytest.approx(2 / math.pi, rel=1e-10)


def test_inversion_near_a_singular_end_without_normalisation():
    """Beta(0.05, 1), declared normalised (exactly): F(x) = x^0.05; draws by inversion match u to 4e-12 u."""
    law = _densities.build(lambda x: 0.05 * x ** -0.95, (0.0, 1.0), False, None, None, False, ec.InputError)
    z = law.sample(np.random.default_rng(741), 20000)
    u = np.random.default_rng(741).random(20000)
    assert float(np.max(np.abs(z ** 0.05 - u) / u)) < 4e-12


def test_inversion_near_a_singular_end_normalised():
    """Beta(0.1, 1): F(x) = x^0.1."""
    law = _densities.build(lambda x: x ** -0.9, (0.0, 1.0), False, None, None, True, ec.InputError)
    z = law.sample(np.random.default_rng(5), 20000)
    u = np.random.default_rng(5).random(20000)
    assert float(np.max(np.abs(z ** 0.1 - u) / u)) < 4e-12


def test_inversion_far_end():
    """Arcsine on (5, 6): F(x) = (2/π) asin √(x − 5); a draw is a float, so F(z) is known to p(z)·ulp(z)/2 only."""
    law = _densities.build(lambda x: 1 / np.sqrt((x - 5) * (6 - x)), (5.0, 6.0), False, None, None, True,
                           ec.InputError)
    z = law.sample(np.random.default_rng(3), 20000)
    u = np.random.default_rng(3).random(20000)
    p = 1 / (math.pi * np.sqrt((z - 5) * (6 - z)))
    assert np.all(np.abs(2 / math.pi * np.arcsin(np.sqrt(z - 5)) - u) < 1e-12 + p * np.spacing(z))


def test_unresolved_inversion_is_refused():
    """A declared density whose mass the rule does not see (x^-0.999 on (0, 1)) cannot be drawn by inversion."""
    law = _densities.build(lambda x: 0.001 * x ** -0.999, (0.0, 1.0), False, None, None, False, ec.InputError)
    with pytest.raises(ec.NonFiniteError, match="inversion"):
        law.sample(np.random.default_rng(1), 10)


def test_cauchy_is_symmetric_not_centred():
    L = lim.Law.from_density(lambda x: 1 / (1 + x * x), support=(-INF, INF))
    assert L.symmetric and not L.centred
    N = lim.Law.from_density(lambda x: ec.exp(-x * x / 2), support=(-INF, INF))
    assert N.centred and N.symmetric


def test_subnormal_constant_density():
    S = st.ErrorStructure.from_density(lambda x: 1e-310 + 0 * x, lambda x: 1 + 0 * x, support=(0.0, 1.0))
    assert S.density(at=0.5) == pytest.approx(1.0, rel=1e-14)


def test_location_on_a_half_line():
    """N(100, 0.01²) truncated to (0, ∞) (the lost mass is below e^{-5·10⁷}): density at 100 = 1/(0.01√(2π))."""
    S = st.ErrorStructure.from_density(lambda x: ec.exp(-0.5 * ((x - 100.0) / 0.01) ** 2), lambda x: 1 + 0 * x,
                                       support=(0.0, INF), location=100.0, scale=0.01)
    assert S.density(at=100.0) == pytest.approx(1 / (0.01 * math.sqrt(2 * math.pi)), rel=1e-10)


@pytest.mark.parametrize("q", [lambda x: [], lambda x: np.array([1.0, 2.0])])
def test_density_returning_a_wrong_shape(q):
    with pytest.raises(ec.InputError, match="one number"):
        lim.Law.from_density(q, support=(0.0, 1.0))


# --- the null form --------------------------------------------------------------------------------------------------
def test_gamma_vanishing_at_the_nodes_is_not_the_null_form():
    e = 1e-5
    with pytest.warns(st.StructureWarning, match="not taken as the null form"):
        S = st.ErrorStructure.from_density(lambda x: ec.exp(-x * x / 2), lambda x: ec.exp(-((x - 0.25) / e) ** 2),
                                           support=(-INF, INF))
    z = 0.250005
    a = (-(z - 0.25) / e ** 2 - z / 2) * math.exp(-((z - 0.25) / e) ** 2)
    assert S.local_bias(lambda x: x, at=z) == pytest.approx(a, rel=1e-9)
    f = lambda x: abs(x - 0.25)                                         # noqa: E731
    assert S.domain(f, kinks=(0.25,)).status == "refuted"
    with pytest.raises(ec.BoundaryError):
        S.bias(f, at=0.3, kinks=(0.25,))


# --- products ---------------------------------------------------------------------------------------------------------
def test_effective_weights_applied_once():
    O2 = st.ornstein_uhlenbeck(gamma=1e-200)
    P = st.product(O2.scaled(1e-200), weights=(1e200,))
    assert P.weights == (1.0,)
    assert float(P.diffusion(at=(1.0,))[0, 0]) == pytest.approx(1e-200, rel=1e-14, abs=0)
    assert float(P.drift(at=(1.0,))[0]) == pytest.approx(-5e-201, rel=1e-14, abs=0)


@pytest.mark.parametrize("fw,pw", [(1e-300, 1e-100), (1e308, 10.0)])
def test_effective_weights_must_be_representable(fw, pw):
    with pytest.raises(ec.InputError, match="weight"):
        st.product(O.scaled(fw), weights=(pw,))


def test_energy_of_eight_factors_terminates():
    P = st.product(*([O] * 8))
    with pytest.raises(ec.InputError, match="sampling"):
        P.energy(lambda *xs: sum(xs))
    E = P.energy(lambda *xs: sum(xs), method="sampling", budget=200, seed=1)
    assert E.value == pytest.approx(4.0, rel=1e-12)                      # ½ Σ c (∂ₙf)² = 8/2, exactly per draw


def test_product_of_one_factor():
    P = st.product(O)
    E = P.energy(lambda x: x, method="sampling", budget=8, seed=1)
    assert E.value == pytest.approx(0.5, rel=1e-15) and E.status == "sampled"
    assert P.domain(lambda x: x).status == "checked"
    assert P.bias(lambda x: x, at=(0.2,)) == pytest.approx(-0.1, rel=1e-15)


def test_product_energy_arguments():
    P = st.product(O, O)
    for bad in (0, 4.7, True):
        with pytest.raises(ec.InputError):
            P.energy(lambda x, y: x + y, nodes=bad)


# --- energy: budget and one draw -----------------------------------------------------------------------------------
def test_one_draw_has_no_standard_error():
    E = O.energy(lambda x: x * x, method="sampling", budget=1, seed=1)
    assert E.error is None and E.status == "sampled"


class _Count:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *x):
        self.n += 1
        return self.f(*x)


def test_budget_too_small_for_the_kinks_is_refused():
    U = st.uniform(0.0, 1.0, gamma=1.0)
    with pytest.raises(ec.InputError, match="budget"):
        U.energy(lambda x: abs(x - 0.5), kinks=(0.5,), budget=6)


def test_budget_of_a_product_counts_its_nodes():
    P = st.product(O, O)
    with pytest.raises(ec.InputError, match="budget"):
        P.energy(lambda x, y: x + y, budget=6)
    f = _Count(lambda x, y: x + y)
    P.energy(f, budget=300)
    assert f.n <= 300                                                      # calls of f, one per node and coordinate


def test_budget_of_a_density_law():
    S = st.ErrorStructure.from_density(lambda x: ec.exp(-x * x / 2), lambda x: 1 + 0 * x, support=(-INF, INF))
    f = _Count(lambda x: x * x)
    S.energy(f, budget=60)
    assert f.n <= 60


# --- bridge -------------------------------------------------------------------------------------------------------------
def test_order_one_does_not_compute_the_drift():
    S = st.ErrorStructure.from_density(lambda x: ec.exp(-x * x / 2), lambda x: 1 + 0 * x, support=(-INF, INF))
    m = ec.Model(order=1)
    (x,) = S.inputs(m, at=40.0, first_order=True)
    assert ec.gamma(x) == pytest.approx(1.0, rel=1e-15)


def test_names_checked_with_the_arguments():
    m = ec.Model(order=2)
    with pytest.raises(ec.InputError, match="names"):
        O.inputs(m, at=0.5, names=4)
    m1 = ec.Model(order=1)
    m1.input(1.0, std=1.0, name="occupé")
    with pytest.raises(ec.DuplicateNameError):
        O.inputs(m1, at=0.5, names=["occupé"])
    m2 = ec.Model(order=2)
    m2.input(1.0, std=1.0, name="occupé")
    with pytest.raises(ec.DuplicateNameError):
        st.uniform(0.0, 1.0, gamma=1.0).inputs(m2, at=0.5, names=["occupé"])
