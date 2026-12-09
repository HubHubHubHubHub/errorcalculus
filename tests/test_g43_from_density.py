"""G43: ErrorStructure.from_density in dimension 1 — the drift a = (p c)′/(2p) of a law given by its density, against
exact values (computed symbolically from p and c, independently of the module), and against the factories.

Exact values: p ∝ 1/(1 + x²)² on ℝ (normalising constant π/2), p ∝ e^{−x}/(1 + x) on ]0, ∞[ (constant e·E₁(1)),
p ∝ exp(−x⁴/4 + x) on ℝ, p ∝ x^{−4/5}(1 − x)² on ]0, 1[ (Beta(1/5, 3), constant 125/33)."""

import math
import pickle

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim
from errorcalculus import structures as st

INF = math.inf
E1_1 = 0.21938393439552027368                     # E₁(1) = Γ(0, 1)


def student(x):
    return 1.0 / (1.0 + x * x) ** 2


def student_c(x):
    return 1.0 + x * x


def expover(x):
    return ec.exp(-x) / (1.0 + x)


def square(x):
    return x * x


def quartic_log(x):
    return -x ** 4 / 4.0 + x


def quartic_c(x):
    return 2.0 + ec.cos(x)


def beta02(x):
    return x ** -0.8 * (1.0 - x) ** 2


def jac_c(x):
    return x * (1.0 - x)


S_ST = st.ErrorStructure.from_density(student, student_c, support=(-INF, INF))
S_EX = st.ErrorStructure.from_density(expover, square, support=(0.0, INF))
S_QU = st.ErrorStructure.from_density(quartic_log, quartic_c, support=(-INF, INF), log=True)
S_BE = st.ErrorStructure.from_density(beta02, jac_c, support=(0.0, 1.0))


@pytest.mark.parametrize("S,x0,a,c,Lf,Gf,f", [
    # a = (pc)′/(2p) = −x; ℒx³ = −3x³ + 3x(1 + x²) = 3x; Γ[x³] = 9x⁴(1 + x²)
    (S_ST, 0.5, -0.5, 1.25, 1.5, 0.703125, lambda x: x ** 3),
    (S_ST, -1.4, 1.4, 2.96, -4.2, 102.340224, lambda x: x ** 3),
    # a = x + ½x²(−1 − 1/(1 + x)): 1057/3400 at 0.7, −2/3 at 2; ℒx² = 2a x + c
    (S_EX, 0.7, 1057 / 3400, 0.49, 15729 / 17000, 0.9604, lambda x: x * x),
    (S_EX, 2.0, -2.0 / 3.0, 4.0, 4.0 / 3.0, 64.0, lambda x: x * x),
    # a = −sin(x)/2 + (2 + cos x)(1 − x³)/2, f = sin
    (S_QU, 0.3, 1.29001109862893754100, 2.95533648912560601964, 0.79571384888713664921, 2.69724047382154892609,
     ec.sin),
    (S_QU, -1.0, 2.96103779827208797073, 2.54030230586813971740, 2.66865089168344559565, 0.74158176870385103674,
     ec.sin),
    # Jacobi drift ½(a − (a + b)x) with (a, b) = (1/5, 3): −3/10 at ¼
    (S_BE, 0.25, -0.3, 0.1875, 0.0375, 0.046875, lambda x: x * x),
])
def test_drift_and_local_formulas_against_exact_values(S, x0, a, c, Lf, Gf, f):
    assert S.drift(at=x0)[0] == pytest.approx(a, rel=1e-12, abs=1e-14)
    assert S.diffusion(at=x0)[0, 0] == pytest.approx(c, rel=1e-14)
    assert S.local_bias(f, at=x0) == pytest.approx(Lf, rel=1e-12, abs=1e-14)
    assert S.gamma(f, at=x0) == pytest.approx(Gf, rel=1e-13)


@pytest.mark.parametrize("S,x0,p", [
    (S_ST, 0.5, 32 / (25 * math.pi)), (S_ST, -1.4, 625 / (2738 * math.pi)),
    (S_EX, 0.7, 10 * math.exp(-1.7) / (17 * E1_1)), (S_EX, 2.0, math.exp(-3.0) / (3 * E1_1)),
    (S_BE, 0.25, 297 * 2 ** 0.6 / 1000),
])
def test_normalised_density(S, x0, p):
    assert S.density(at=x0) == pytest.approx(p, rel=1e-10)
    assert S.assumptions["normalized"].status == "checked"


def test_quartic_normalising_constant():
    """∫ exp(−x⁴/4 + x) dx = 3.5445633984104893375 (quadrature at 40 digits): p(0) = 1/that."""
    assert S_QU.density(at=0.0) == pytest.approx(1 / 3.54456339841048933747, rel=1e-10)


@pytest.mark.parametrize("S,EI", [(S_ST, 1.0), (S_EX, 0.5), (S_BE, 5 / 224)])
def test_energy_of_the_identity(S, EI):
    """ℰ[I] = ½E[c]: 1 (Student-like), ½ (∫x²e^{−x}/(1+x)/(2 e E₁(1)) = ½), 5/224 (Beta(1/5, 3))."""
    e = S.energy(lambda x: x)
    assert e.status == "checked"
    assert e.value == pytest.approx(EI, rel=1e-9)


@pytest.mark.parametrize("make,factory,points", [
    (lambda: st.ErrorStructure.from_density(lambda x: ec.exp(-0.5 * (x - 1.0) ** 2 / 4.0), lambda x: 0.5 + 0 * x,
                                            support=(-INF, INF), location=1.0, scale=2.0),
     lambda: st.ornstein_uhlenbeck(mean=1.0, std=2.0, gamma=0.5), (-3.0, 0.2, 1.0, 4.5)),
    (lambda: st.ErrorStructure.from_density(lambda x: x * (1.0 - x) ** 2, jac_c, support=(0.0, 1.0)),
     lambda: st.jacobi(2.0, 3.0), (0.1, 0.5, 0.93)),
    (lambda: st.ErrorStructure.from_density(lambda x: x ** 1.5 * ec.exp(-x / 2.0), lambda x: 0.09 * x * x,
                                            support=(0.0, INF), scale=5.0),
     lambda: st.multiplicative("gamma", alpha=0.3, shape=2.5, scale=2.0), (0.3, 4.0, 11.0)),
])
def test_from_density_reproduces_the_factories(make, factory, points):
    S, F = make(), factory()
    for x in points:
        assert S.drift(at=x)[0] == pytest.approx(F.drift(at=x)[0], rel=1e-12, abs=1e-14)
        assert S.gamma(lambda t: t * t, at=x) == pytest.approx(F.gamma(lambda t: t * t, at=x), rel=1e-14)
        assert S.density(at=x) == pytest.approx(F.density(at=x), rel=1e-10)
        assert S.bias(lambda t: t * t, at=x) == pytest.approx(F.bias(lambda t: t * t, at=x), rel=1e-11, abs=1e-13)


def test_invariance_under_a_multiple_of_the_density():
    """p ↦ λp changes nothing (normalisation), the drift in particular (it is (log p)′-based)."""
    S2 = st.ErrorStructure.from_density(lambda x: 1e-200 * student(x), student_c, support=(-INF, INF))
    for x in (-2.0, 0.3, 7.0):
        assert S2.drift(at=x)[0] == pytest.approx(S_ST.drift(at=x)[0], rel=1e-13, abs=1e-15)
        assert S2.density(at=x) == pytest.approx(S_ST.density(at=x), rel=1e-12)


def test_log_density_avoids_underflow():
    """log p = −x²/2·10⁴: p underflows at |x| > 0.4 but log p does not; the drift is −x·10⁴·c/2 with c = 1."""
    S = st.ErrorStructure.from_density(lambda x: -0.5e4 * x * x, lambda x: 1.0 + 0 * x, support=(-INF, INF),
                                       log=True, scale=1e-2)
    assert S.drift(at=0.5)[0] == pytest.approx(-0.5e4 * 0.5, rel=1e-13)


def test_assumptions_of_a_density_structure():
    a = S_ST.assumptions
    assert a["closable"].status == "declared"          # continuity of a callable is not checked
    assert a["identity_energy_finite"].status == "checked"
    assert a["coordinates_in_domain"].status == "checked"
    assert S_ST.support == ((-INF, INF),) and S_ST.boundary == "none"
    assert S_BE.boundary == "reflecting"


def test_regular_ends_of_a_density_structure():
    """Beta(1/5, 3) with c = x(1 − x): p c ~ x^{1/5} at 0, regular (∫ dx/(pc) < ∞); I has the flux p c → 0 there, so
    it is in the domain; √x has the flux ~ ½x^{−1/2}·x^{1/5}... → ∞: not in the domain."""
    chk = S_BE.domain(lambda x: x)
    assert {a.name: a.status for a in chk.conditions}["flux_low"] in ("checked", "by construction")
    with pytest.raises(st.BoundaryError):
        S_BE.bias(ec.sqrt, at=0.5)


def test_uniform_with_constant_gamma_by_density():
    """p = 1 on [0, 1], c = 1: the ends are regular, the flux of I is 1: I is not in the domain (Bouleau 2003,
    Example III.3, Remark III.5, p. 34–36)."""
    S = st.ErrorStructure.from_density(lambda x: 1.0 + 0 * x, lambda x: 1.0 + 0 * x, support=(0.0, 1.0))
    assert S.domain(lambda x: x).status == "refuted"
    with pytest.raises(st.BoundaryError):
        S.bias(lambda x: x, at=0.5)
    assert S.bias(lambda x: x * x / 2 - x ** 3 / 3, at=0.5) == pytest.approx(0.5 * (1 - 2 * 0.5), abs=1e-14)


@pytest.mark.parametrize("density,support,exc", [
    (lambda x: 1.0 / (1.0 + x * x) ** 0.4, (-INF, INF), st.StructureError),     # not normalisable
    (lambda x: x - 0.5, (0.0, 1.0), st.StructureError),                         # negative inside
    (lambda x: x, (1.0, 0.0), st.StructureError),                               # empty support
    ("p", (0.0, 1.0), ec.InputError),                                           # not a callable
])
def test_refusals(density, support, exc):
    with pytest.raises(exc):
        st.ErrorStructure.from_density(density, lambda x: 1.0 + 0 * x, support=support)


def test_negative_gamma_is_refused():
    with pytest.raises(st.StructureError):
        st.ErrorStructure.from_density(student, lambda x: x, support=(-INF, INF))


def test_normalize_false_declares():
    S = st.ErrorStructure.from_density(lambda x: ec.exp(-x * x / 2) / math.sqrt(2 * math.pi), lambda x: 1.0 + 0 * x,
                                       support=(-INF, INF), normalize=False)
    assert S.assumptions["normalized"].status == "declared"
    assert S.density(at=0.0) == 1 / math.sqrt(2 * math.pi)


def test_pickles_with_module_level_functions():
    S = pickle.loads(pickle.dumps(S_ST))
    assert S.drift(at=0.5)[0] == S_ST.drift(at=0.5)[0]


def test_far_mass_needs_hints():
    """N(10⁴, 10⁻⁴) without location and scale: the rule does not see the mass → not normalisable (refused, with
    a message that names the hints); with them, accepted. N(10⁶, 10⁻⁴) is narrower than the floats near 10⁶ resolve
    (16 u·10⁶/10⁻² = 1.8e-7 > 1e-8): refused, the variable must be shifted."""
    q = lambda x: ec.exp(-0.5 * ((x - 1e4) / 1e-2) ** 2)
    with pytest.raises(st.StructureError, match="location"):
        st.ErrorStructure.from_density(q, lambda x: 1.0 + 0 * x, support=(-INF, INF))
    S = st.ErrorStructure.from_density(q, lambda x: 1.0 + 0 * x, support=(-INF, INF), location=1e4, scale=1e-2)
    assert S.density(at=1e4) == pytest.approx(1 / (1e-2 * math.sqrt(2 * math.pi)), rel=1e-9)
    with pytest.raises(st.StructureError, match="shift"):
        st.ErrorStructure.from_density(lambda x: ec.exp(-0.5 * ((x - 1e6) / 1e-2) ** 2), lambda x: 1.0 + 0 * x,
                                       support=(-INF, INF), location=1e6, scale=1e-2)


# --- Law.from_density (layer 2) ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("q,support,Z", [
    (lambda x: x ** -0.5 * (1 - x) ** -0.5, (0.0, 1.0), math.pi),
    (lambda x: x ** -0.8 * (1 - x) ** 2, (0.0, 1.0), 125 / 33),
    (lambda x: x ** -0.5 * ec.exp(-x), (0.0, INF), math.sqrt(math.pi)),
    (lambda x: 1 / (1 + x * x), (-1.0, 1.0), math.pi / 2),
    (lambda x: 1 / (1 + x * x) ** 2, (-INF, INF), math.pi / 2),
    (lambda x: ec.exp(-x) / (1 + x), (0.0, INF), math.e * E1_1),
])
def test_law_from_density_normalises(q, support, Z):
    L = lim.Law.from_density(q, support=support)
    Xn, W = L.nodes(64)
    assert Xn.shape[0] == 1 and abs(math.fsum(W) - 1.0) <= 1e-14
    # E[1/q · q/Z] = (h − l)/Z on a bounded support: checks the constant
    if math.isfinite(support[1] - support[0]):
        v = math.fsum(W * np.array([1.0 / float(q(x)) for x in Xn[0]]))
        assert v == pytest.approx((support[1] - support[0]) / Z, rel=1e-6)


def test_law_from_density_flags_and_draws():
    L = lim.Law.from_density(lambda x: ec.exp(-x * x / 2), support=(-INF, INF))
    assert L.dim == 1 and L.centred and L.symmetric and L.reduced and L.has_quadrature
    z = L.sample(20000, rng=1)
    assert z.shape == (1, 20000)
    assert abs(z.mean()) < 4 / math.sqrt(20000)
    assert abs(z.var() - 1.0) < 4 * math.sqrt(2 / 20000)


def test_law_from_density_draws_follow_the_law():
    """Beta(½, ½) by inversion: the distribution function is (2/π) asin √x; Kolmogorov–Smirnov at 10⁴ draws."""
    L = lim.Law.from_density(lambda x: x ** -0.5 * (1 - x) ** -0.5, support=(0.0, 1.0))
    z = np.sort(L.sample(10000, rng=7)[0])
    F = 2 / math.pi * np.arcsin(np.sqrt(z))
    n = z.size
    D = max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n))
    assert D < 1.63 / math.sqrt(n)                     # p ≈ 0.01


def test_law_from_density_pickles():
    L = lim.Law.from_density(student, support=(-INF, INF))
    L2 = pickle.loads(pickle.dumps(L))
    assert np.array_equal(L2.nodes(32)[0], L.nodes(32)[0])


def test_structure_law_and_sample():
    assert repr(st.ornstein_uhlenbeck(mean=1.0, std=2.0).law) == repr(lim.Law.normal(mean=1.0, std=2.0))
    for S in (S_ST, st.jacobi(2.0, 3.0), st.multiplicative("exponential", alpha=0.2), st.uniform(0, 2, gamma=1.0)):
        z = S.sample(5000, seed=3)
        assert z.shape == (1, 5000)
        lo, hi = S.support[0]
        assert np.all((z >= lo) & (z <= hi))
    z = st.jacobi(2.0, 3.0).sample(40000, seed=5)[0]
    assert abs(z.mean() - 0.4) < 4 * math.sqrt(0.04 / 40000)          # Beta(2, 3): mean 2/5, variance 1/25
