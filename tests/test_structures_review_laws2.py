"""Regressions found by the second review of the laws with a density and the products: each test reproduces a case
(expected values exact: elementary integrals and distribution functions)."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _densities
from errorcalculus import limits as lim
from errorcalculus import structures as st

INF = math.inf
O = st.ornstein_uhlenbeck()


def _build(q, sup, normalize=True, log=False, location=None, scale=None):
    return _densities.build(q, sup, log, location, scale, normalize, ec.InputError)


# --- the extrapolation at an end must be validated by the values that can be read ------------------------------------
def test_a_layer_inside_the_band_is_not_extrapolated_away():
    """1 + e^{−(x−1)/ε}/ε on (1, 2), ε = 2⁻⁴⁰: Z = 2 − e^{−2⁴⁰}; refused or normalised."""
    q = lambda x: 1 + ec.exp(-(x - 1) / 2.0 ** -40) / 2.0 ** -40                    # noqa: E731
    try:
        S = st.ErrorStructure.from_density(q, lambda x: 1 + 0 * x, support=(1.0, 2.0))
    except ec.StructureError:
        return
    assert S.density(at=1.5) == pytest.approx(0.5, rel=1e-10, abs=0)


def test_a_divergent_layer_is_refused():
    """1 + e^{−(x−1)/ε}/(x − 1) on (1, 2): ∫ dx/(x − 1) = ∞ near 1, at distances the floats resolve."""
    with pytest.raises(ec.StructureError):
        st.ErrorStructure.from_density(lambda x: 1 + ec.exp(-(x - 1) / 2.0 ** -40) / (x - 1), lambda x: 1 + 0 * x,
                                       support=(1.0, 2.0))


def test_a_bounded_layer_is_not_called_non_integrable():
    eps = 2.0 ** -32
    try:
        S = st.ErrorStructure.from_density(lambda x: 1 + ec.exp(-(x - 1) / eps) / eps, lambda x: 1 + 0 * x,
                                           support=(1.0, 2.0))
    except ec.StructureError as exc:
        assert "not integrable" not in str(exc)
        return
    assert S.density(at=1.5) == pytest.approx(1 / (2 - math.exp(-1 / eps)), rel=1e-10)


@pytest.mark.parametrize("k", [700, 780, 850, 950])
def test_arcsine_at_any_unit(k):
    """Z = πL for 1/√((x/L)(1 − x/L)) on (0, L)."""
    L = 2.0 ** -k
    law = _build(lambda x: 1 / np.sqrt((x / L) * (1 - x / L)), (0.0, L))
    assert math.exp(law.logZ) / (math.pi * L) == pytest.approx(1.0, rel=1e-10, abs=0)


# --- the inversion table ------------------------------------------------------------------------------------------------
def test_narrow_truncated_normal_declared():
    """N(½, s²) truncated to (0, 1), declared normalised: either exact draws or a named refusal."""
    s = 0.001
    Z = s * math.sqrt(2 * math.pi) * math.erf(0.5 / (s * math.sqrt(2)))
    law = _build(lambda x: np.exp(-0.5 * ((x - 0.5) / s) ** 2) / Z, (0.0, 1.0), normalize=False)
    z = law.sample(np.random.default_rng(741), 20000)
    u = np.random.default_rng(741).random(20000)
    # F = ½ erfc(−y)/erf(a), y = (z − ½)/(s√2), a = ½/(s√2) (erfc(a) < e^{−10⁵} is 0): relative in the lower tail,
    # where ½ + ½ erf(y)/erf(a) cancels
    F = 0.5 * np.vectorize(math.erfc)(-(z - 0.5) / (s * math.sqrt(2))) / math.erf(0.5 / (s * math.sqrt(2)))
    # within the rule the table is accurate in absolute value (documented): 5e-16 at u = 4e-4 on one Linux node
    assert bool(np.all(np.abs(F - u) <= np.maximum(1e-12 * u, 2e-15)))


def test_a_wrong_declaration_is_refused_at_the_draws():
    law = _build(lambda x: 2.0 + 0 * x, (0.0, 1.0), normalize=False)
    with pytest.raises(ec.InputError, match="integrates"):
        law.sample(np.random.default_rng(1), 10)


def test_mass_within_a_float_of_the_end_is_refused():
    """Beta(1, 0.05): the mass within half a float of 1 is (2⁻⁵⁴)^0.05 ≈ 0.154."""
    law = _build(lambda x: 0.05 * (1 - x) ** -0.95, (0.0, 1.0), normalize=False)
    with pytest.raises(ec.NonFiniteError, match="float"):
        law.sample(np.random.default_rng(1), 10)


def test_tiny_scale_normal_draws():
    """N(0, s²), s = 1e-309, given by its logarithm: F(x) = Φ(x/s)."""
    s = 1e-309
    L = lim.Law.from_density(lambda x: -0.5 * (x / s) ** 2, support=(-INF, INF), log=True, scale=s)
    z = L.sample(5000, rng=741)[0]
    u = np.random.default_rng(741).random(5000)
    F = 0.5 * (1 + np.vectorize(math.erf)(z / s / math.sqrt(2)))
    assert float(np.max(np.abs(F - u))) < 1e-12


def test_inversion_relative_to_u():
    """Beta(0.05, 1): |F(z) − u| relative to u (measured: 1.03e-12 at u = 3.6e-5, where the mass beyond the rule,
    1.7e-14, is estimated by its decay to 4e-17)."""
    law = _build(lambda x: 0.05 * x ** -0.95, (0.0, 1.0), normalize=False)
    z = law.sample(np.random.default_rng(741), 20000)
    u = np.random.default_rng(741).random(20000)
    assert float(np.max(np.abs(z ** 0.05 - u) / u)) < 1e-12


# --- 1/Z ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("q,sup,p", [(5e-324, (0.0, 3.0), 1 / 3), (5e-324, (0.0, 10.0), 0.1), (1e-323, (0.0, 3.0), 1 / 3),
                                     (1.7e308, (0.0, 0.5), 2.0)])
def test_extreme_constant_densities(q, sup, p):
    S = st.ErrorStructure.from_density(lambda x: q + 0 * x, lambda x: 1 + 0 * x, support=sup)
    assert S.density(at=0.5 * sup[1]) == pytest.approx(p, rel=1e-12, abs=0)


# --- location on a half-line --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mu,s", [(1e6, 1e-5), (1e12, 0.01), (100.0, 1e-5), (100.0, 0.01)])
def test_location_on_a_half_line_is_checked_or_refused(mu, s):
    """N(μ, s²) on (0, ∞): Z = s√(2π) (the mass below 0 is far below any precision here)."""
    try:
        law = _build(lambda x: np.exp(-0.5 * ((x - mu) / s) ** 2), (0.0, INF), location=mu, scale=s)
    except ec.InputError:
        return
    assert math.exp(law.logZ) / (s * math.sqrt(2 * math.pi)) == pytest.approx(1.0, rel=1e-8, abs=0)


# --- products ---------------------------------------------------------------------------------------------------------------
def test_product_of_one_factor_keeps_the_tail_control_and_the_kinks():
    S = st.ErrorStructure.from_density(lambda x: (1 - x) ** -0.7, lambda x: 1 + 0 * x, support=(0.0, 1.0))
    E = st.product(S).energy(lambda x: x * x)
    assert E.status == S.energy(lambda x: x * x).status == "not established"
    assert E.value == pytest.approx(400 / 299, rel=1e-4)                # ½ E[(2X)²] = 2 E X², X ~ Beta(1, 0.3)
    U = st.uniform(0.0, 1.0, gamma=1.0)
    assert st.product(U).energy(lambda x: abs(x - 0.5), kinks=(0.5,)).value == pytest.approx(0.5, rel=1e-12)


def test_tensor_energy_keeps_the_tail_control(monkeypatch):
    """The share of the outermost nodes of a factor with a density reaches the integral (no natural case was found
    where the check rule agrees while that share is large: the wiring is tested)."""
    S = st.ErrorStructure.from_density(lambda x: (1 - x) ** -0.7, lambda x: 1 + 0 * x, support=(0.0, 1.0))
    seen = []
    real = st._integral

    def spy(*args):
        seen.append(args[-1])
        return real(*args)

    monkeypatch.setattr(st, "_integral", spy)
    st.product(S, O).energy(lambda x, y: x * x + y, nodes=32)
    assert seen and seen[-1] is not None and all(len(t) > 0 for t in seen[-1])
    seen.clear()
    st.product(O, O).energy(lambda x, y: x * x + y, nodes=32)
    assert seen[-1] is None


def test_effective_weights_through_extreme_intermediates():
    P = st.product(O.scaled(1e-200), weights=(1e200,))
    Q = P.scaled(1e200)
    assert Q.weights == (1e200,)
    assert float(Q.diffusion(at=(1.0,))[0, 0]) == pytest.approx(1e200, rel=1e-14, abs=0)
    assert float(st.product(P, weights=(1e200,)).drift(at=(1.0,))[0]) == pytest.approx(-5e199, rel=1e-14, abs=0)
    R = st.product(O.scaled(1e200), weights=(1e-200,)).scaled(1e-200)
    assert R.weights == (1e-200,)


def test_tensor_cap_counts_the_nodes_built():
    S = st.ErrorStructure.from_density(lambda x: 1 / (1 + x * x), lambda x: 1 + 0 * x, support=(-INF, INF))
    with pytest.raises(ec.InputError, match="sampling"):
        st.product(*([S] * 7)).energy(lambda *xs: 0.0, nodes=4)


class _Count:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *x):
        self.n += 1
        return self.f(*x)


@pytest.mark.parametrize("d,b", [(2, 300), (3, 1000), (4, 3000)])
def test_budget_counts_the_calls(d, b):
    f = _Count(lambda *xs: sum(xs))
    st.product(*([O] * d)).energy(f, budget=b)
    assert f.n <= b


# --- arguments ----------------------------------------------------------------------------------------------------------------
def test_names_and_results_that_are_not_what_they_should_be():
    with pytest.raises(ec.InputError, match="names"):
        O.inputs(ec.Model(order=2), at=0.5, names=np.array("nom"))
    with pytest.raises(ec.InputError, match="number"):
        lim.Law.from_density(lambda x: "non", support=(0.0, 1.0))
