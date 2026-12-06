"""G29 and G30: the finite forms of the Ornstein–Uhlenbeck semigroup, and the gauges of a Mehler coupling.

ℰ_τ[f, g] = ⟨f − P_τ f, g⟩/τ = E[(f(X̃) − f(X))(g(X̃) − g(X))]/(2τ), X ~ N(m, σ²), X̃ = m + r(X − m) + σ√(1 − r²) Z,
r = e^{−τ/2}. On the normalised Hermite polynomials h_q, ℰ_τ[h_q] = (1 − e^{−qτ/2})/τ; on |x|,
ℰ_τ[|x|] = (1 − (2/π)(√(1 − r²) + r asin r))/τ; on e^{ax}, ℰ_τ = (e^{2a²} − e^{a²(1 + r)})/τ. P_τ h_q = e^{−qτ/2} h_q and
P_τ e^{ax} = exp(a r x + a²(1 − r²)/2). A Mehler coupling has three parametrisations: the time τ = −2 log r, the
quadratic gauge s = 2(1 − r) = E(X̃ − X)², and the noise η² of "add a noise, then rescale" (r = 1/√(1 + η²)).
"""

import math
import warnings

import mpmath
import numpy as np
import pytest

from errorcalculus import limits as lim
from errorcalculus.errors import InputError, NonFiniteError

# the precision of the oracles is set locally (mpmath.workdps): another module may change the global one
DPS = 80


def hermite(q):
    """The normalised Hermite polynomial h_q of N(0, 1) (orthonormal), vectorised."""
    c = np.zeros(q + 1)
    c[q] = 1.0 / math.sqrt(math.factorial(q))
    return lambda x: np.polynomial.hermite_e.hermeval(x, c)


def ulps(value, exact):
    return abs(mpmath.mpf(value) - exact) / math.ulp(float(exact))


# ----------------------------------------------------------------------------------------------------------------------
# G30: MehlerGauge
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("s", [1e-16, 1e-15, 3e-13, 1e-9, 1e-6, 1e-3, 0.04, 0.3, 1.0, 1.7, 1.99])
def test_g30_from_scale(s):
    g = lim.MehlerGauge.from_scale(s)
    with mpmath.workdps(DPS):
        S = mpmath.mpf(s)
        r = 1 - S / 2
        tau = -2 * mpmath.log(r)
        assert ulps(g.tau, tau) <= 4
        assert ulps(g.scale, S) <= 4
        assert ulps(g.one_minus_r, S / 2) <= 4
        # r = e^{−τ/2} inherits the absolute error of τ: 1 + τ/2 units in its last place (2 at s = 1.99)
        assert ulps(g.r, r) <= 1 + g.tau / 2


@pytest.mark.parametrize("tau", [1e-16, 1e-12, 1e-6, 0.01, 0.5, 1.0, 5.0, 40.0])
def test_g30_from_tau(tau):
    g = lim.MehlerGauge.from_tau(tau)
    assert g.tau == tau
    with mpmath.workdps(DPS):
        T = mpmath.mpf(tau)
        assert ulps(g.scale, -2 * mpmath.expm1(-T / 2)) <= 4
        assert ulps(g.one_minus_r, -mpmath.expm1(-T / 2)) <= 4
        assert ulps(g.r, mpmath.exp(-T / 2)) <= 1


@pytest.mark.parametrize("eta2", [1e-16, 1e-10, 1e-4, 0.04, 1.0, 1e6])
def test_g30_from_noise(eta2):
    g = lim.MehlerGauge.from_noise(eta2)
    with mpmath.workdps(DPS):
        E = mpmath.mpf(eta2)
        assert ulps(g.tau, mpmath.log(1 + E)) <= 4
        assert ulps(g.r, 1 / mpmath.sqrt(1 + E)) <= 1
        assert ulps(g.scale, 2 * (1 - 1 / mpmath.sqrt(1 + E))) <= 4


def test_g30_numbers_of_the_composition():
    """ε = 0.2 twice: τ₁ = 0.040405, τ₁₂ = 0.080811 = 2 τ₁, while the quadratic gauge of the composition is 0.0792 ≠ 0.08;
    adding a noise of variance 0.04 and rescaling is a coupling of r = 0.98058."""
    g = lim.MehlerGauge.from_scale(0.04)
    assert f"{g.tau:.6f}" == "0.040405"
    c = g.compose(g)
    assert c.tau == g.tau + g.tau
    assert f"{c.tau:.6f}" == "0.080811"
    assert f"{c.scale:.4f}" == "0.0792"
    assert f"{lim.MehlerGauge.from_noise(0.04).r:.5f}" == "0.98058"
    # the time gauge of the mehler germ is the time τ
    assert lim.MehlerGauge.from_tau(0.3).tau == 0.3


def test_g30_refusals_and_immutability():
    for bad in (0.0, 2.0, 2.5, -1.0, math.nan, math.inf, True, "0.1"):
        with pytest.raises(InputError):
            lim.MehlerGauge.from_scale(bad)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(InputError):
            lim.MehlerGauge.from_tau(bad)
    for bad in (0.0, -0.5, math.inf):
        with pytest.raises(InputError):
            lim.MehlerGauge.from_noise(bad)
    g = lim.MehlerGauge.from_tau(0.1)
    with pytest.raises(InputError):
        g.compose(0.1)
    with pytest.raises(AttributeError):
        g.tau = 0.2
    assert "0.1" in repr(g)


# ----------------------------------------------------------------------------------------------------------------------
# G29: finite_form
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("q", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("tau", [0.5, 0.1, 0.01])
def test_g29_hermite_eigenvalues(q, tau):
    exact = -math.expm1(-q * tau / 2.0) / tau
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        v = lim.finite_form(hermite(q), tau=tau)
    assert abs(v - exact) <= 1e-12 * exact


def test_g29_hermite_at_a_tiny_time():
    """At τ = 1e-6 the differences f(X̃) − f(X) lose about 1e-13 of their relative accuracy."""
    for q in (1, 2, 4):
        exact = -math.expm1(-q * 1e-6 / 2.0) / 1e-6
        assert abs(lim.finite_form(hermite(q), tau=1e-6) - exact) <= 1e-9 * exact


def test_g29_table_of_the_eigenvalues():
    """ℰ_τ[h_q] at τ = 0.5, 0.1, 0.01: 0.4424, 0.4877, 0.4988 (q = 1); 0.7869, 0.9516, 0.9950 (q = 2); 1.2642, 1.8127,
    1.9801 (q = 4)."""
    table = {1: ("0.4424", "0.4877", "0.4988"), 2: ("0.7869", "0.9516", "0.9950"), 4: ("1.2642", "1.8127", "1.9801")}
    for q, row in table.items():
        assert tuple(f"{lim.finite_form(hermite(q), tau=t):.4f}" for t in (0.5, 0.1, 0.01)) == row


def test_g29_gauge_object_mean_std_and_dimension_two():
    g = lim.MehlerGauge.from_scale(0.04)
    exact = -math.expm1(-2 * g.tau / 2.0) / g.tau
    assert abs(lim.finite_form(hermite(2), tau=g) - exact) <= 1e-12 * exact
    m, sd = 1.5, 0.3
    v = lim.finite_form(lambda x: hermite(3)((x - m) / sd), tau=0.2, mean=m, std=sd)
    assert abs(v - (-math.expm1(-0.3)) / 0.2) <= 1e-12
    # a product h_1(x₀) h_2(x₁) is an eigenfunction of degree 3
    v2 = lim.finite_form(lambda x: hermite(1)(x[0]) * hermite(2)(x[1]), tau=0.2, dim=2)
    assert abs(v2 - (-math.expm1(-0.3)) / 0.2) <= 1e-12


def test_g29_bilinear_and_symmetric():
    assert abs(lim.finite_form(hermite(1), hermite(2), tau=0.3)) <= 1e-14
    a = lim.finite_form(np.tanh, np.sin, tau=0.3)
    b = lim.finite_form(np.sin, np.tanh, tau=0.3)
    assert a == b
    # polarisation: ℰ[f + g] = ℰ[f] + 2ℰ[f, g] + ℰ[g]
    fg = lim.finite_form(lambda x: np.tanh(x) + np.sin(x), tau=0.3)
    assert abs(fg - (lim.finite_form(np.tanh, tau=0.3) + 2 * a + lim.finite_form(np.sin, tau=0.3))) <= 1e-13


@pytest.mark.parametrize("a", [-2.0, -0.5, 0.7, 1.5])
@pytest.mark.parametrize("tau", [0.05, 0.5, 2.0])
def test_g29_exponential(a, tau):
    r = math.exp(-tau / 2.0)
    exact = (math.exp(2 * a * a) - math.exp(a * a * (1.0 + r))) / tau
    assert abs(lim.finite_form(lambda x: np.exp(a * x), tau=tau) - exact) <= 1e-12 * exact


def test_g29_increases_as_tau_decreases_and_is_bounded():
    taus = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01, 1e-3, 1e-4]
    x, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    for f in (np.tanh, np.sin, lambda t: np.exp(t / 2), lambda t: t ** 3 - t):
        vals = [lim.finite_form(f, tau=t) for t in taus]
        assert all(b >= a * (1 - 1e-12) for a, b in zip(vals, vals[1:])), vals
        norm2 = math.fsum(w * f(x) ** 2)
        for t, v in zip(taus, vals):
            assert 0.0 <= v <= norm2 / t * (1 + 1e-12)


@pytest.mark.filterwarnings("ignore:finite_form:errorcalculus.LimitWarning")
def test_g29_contraction():
    """ℰ_τ[T∘f] ≤ ℰ_τ[f] for T 1-Lipschitz; |·| and the clip have corners, hence the warnings of the quadrature check
    (the inequality holds for the rule itself: it is a weighted sum of (T(a) − T(b))² ≤ (a − b)²)."""
    lipschitz = (np.sin, np.abs, lambda u: np.clip(u, -0.5, 0.5), lambda u: np.tanh(u))
    for f in (lambda t: t ** 3, lambda t: np.exp(t) / 3, np.tanh):
        for T in lipschitz:
            for tau in (0.01, 0.3, 2.0):
                assert lim.finite_form(lambda t: T(f(t)), tau=tau) <= lim.finite_form(f, tau=tau) * (1 + 1e-13)


def test_g29_absolute_value_quadrature_warns():
    """|x| has a corner at 0: Gauss–Hermite is wrong by about 1 to 5 %, and the check with half the nodes says so."""
    r = math.exp(-0.5)
    exact = (1 - 2 / math.pi * (math.sqrt(1 - r * r) + r * math.asin(r))) / 1.0
    with pytest.warns(lim.LimitWarning, match="nodes"):
        v = lim.finite_form(np.abs, tau=1.0)
    assert 0.005 < abs(v - exact) / exact < 0.1


def test_g29_absolute_value_by_sampling():
    tau = 1.0
    r = math.exp(-tau / 2)
    exact = (1 - 2 / math.pi * (math.sqrt(1 - r * r) + r * math.asin(r))) / tau
    vals = np.array([lim.finite_form(np.abs, tau=tau, method="sampling", n_samples=100_000, seed=k) for k in range(12)])
    se = vals.std(ddof=1) / math.sqrt(vals.size)
    assert abs(vals.mean() - exact) <= 4 * se
    assert se < 2e-3


def test_g29_refusals():
    for bad in (0.0, -1.0, math.nan, math.inf, "1"):
        with pytest.raises(InputError):
            lim.finite_form(np.sin, tau=bad)
    with pytest.raises(InputError):
        lim.finite_form(np.sin, tau=0.1, method="other")
    with pytest.raises(InputError):
        lim.finite_form(np.sin, tau=0.1, method="sampling", n_samples=10)
    with pytest.raises(NonFiniteError):
        lim.finite_form(np.log, tau=0.1)
    with pytest.raises(InputError):
        lim.finite_form(lambda x: 1.0, tau=0.1)
    with pytest.raises(InputError):
        lim.finite_form(np.sin, tau=0.1, std=0.0)
    with pytest.raises(InputError):
        lim.finite_form(np.sin, tau=0.1, nodes=1)


# ----------------------------------------------------------------------------------------------------------------------
# ou_semigroup
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("q", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("x", [-1.3, 0.0, 0.7, 2.5])
def test_ou_semigroup_hermite(q, x):
    tau = 0.4
    h = hermite(q)
    exact = math.exp(-q * tau / 2) * float(h(np.array([x]))[0])
    assert abs(lim.ou_semigroup(h, tau=tau, at=x) - exact) <= 1e-13 * max(1.0, abs(float(h(np.array([abs(x) + 3]))[0])))


@pytest.mark.parametrize("a", [-2.0, -0.3, 1.0, 2.0])
@pytest.mark.parametrize("x", [-1.0, 0.4, 3.0])
def test_ou_semigroup_exponential(a, x):
    tau = 0.7
    r = math.exp(-tau / 2)
    exact = math.exp(a * r * x + a * a * (1 - r * r) / 2)
    assert abs(lim.ou_semigroup(lambda t: np.exp(a * t), tau=tau, at=x) - exact) <= 1e-13 * exact


def test_ou_semigroup_dimension_two_and_gauge():
    g = lim.MehlerGauge.from_scale(0.1)
    r = g.r
    v = lim.ou_semigroup(lambda x: x[0] * x[1] + x[1], tau=g, at=[0.5, -2.0])
    assert abs(v - (r * 0.5 * r * -2.0 + r * -2.0)) <= 1e-14
    with pytest.raises(InputError):
        lim.ou_semigroup(np.sin, tau=0.0, at=0.1)
    with pytest.raises(InputError):
        lim.ou_semigroup(np.sin, tau=0.1, at=math.nan)
    with pytest.raises(NonFiniteError):
        lim.ou_semigroup(np.log, tau=0.1, at=0.5)
