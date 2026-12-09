"""Regressions found by the third review of the laws with a density and the products: each test reproduces a case
(expected values exact: Gaussian and power integrals, distribution functions of Beta and normal laws)."""

import math
import pickle
import time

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


# --- values read inside the band near an end ------------------------------------------------------------------------------
def test_a_bump_between_the_probes_is_seen():
    """1 + N(1 + c, s²) on (1, 2), s = 2⁻⁴¹ (2 048 ulp of 1): Z = 2 (the cut mass is below e^{−6000})."""
    c, s = 5.036104866462665e-11, 2.0 ** -41
    q = lambda x: 1 + ec.exp(-0.5 * ((x - 1 - c) / s) ** 2) / (s * math.sqrt(2 * math.pi))     # noqa: E731
    try:
        S = st.ErrorStructure.from_density(q, lambda x: 1 + 0 * x, support=(1.0, 2.0))
    except ec.StructureError:
        return
    assert S.density(at=1.5) == pytest.approx(0.5, rel=1e-10, abs=0)


def test_a_step_inside_the_band_is_read():
    """(1 − x)^(a−1)(1 + A·max(1 − (1 − x)/ε, 0)) on (0, 1): Z = (1 + A ε^a/(a + 1))/a; "checked" means within
    1e-10 (the error reported is the gap to the check rule, an estimate: measured 1.9e-11 for a true 4.2e-11)."""
    a, eps, A = 0.3, 2.0 ** -34, 3e-6
    try:
        law = _build(lambda x: (1 - x) ** (a - 1) * (1 + A * np.maximum(1 - (1 - x) / eps, 0)), (0.0, 1.0))
    except ec.InputError:
        return
    Z = (1 + A * eps ** a / (a + 1)) / a
    assert abs(math.exp(law.logZ) / Z - 1) <= 1e-10


# --- inversion table ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("s", [0.0005222219590590984, 0.012, 0.01])
def test_mixture_draws(s):
    """½ U(0, 1) + ½ N(½, s²) truncated to (0, 1), declared normalised: F(z) against the uniforms."""
    Zs = s * math.sqrt(2 * math.pi) * math.erf(0.5 / (s * math.sqrt(2)))
    L = lim.Law.from_density(lambda x: 0.5 + 0.5 * np.exp(-0.5 * ((x - 0.5) / s) ** 2) / Zs, support=(0.0, 1.0),
                             normalize=False)
    z = L.sample(20000, rng=741)[0]
    u = np.random.default_rng(741).random(20000)
    F = 0.5 * z + 0.25 * (1 + np.vectorize(math.erf)((z - 0.5) / (s * math.sqrt(2))) / math.erf(0.5 / (s * math.sqrt(2))))
    assert float(np.max(np.abs(F - u))) < 1e-12


@pytest.mark.parametrize("end", ["high", "low"])
def test_half_float_at_a_large_end(end):
    """Beta(1, 0.05) (or Beta(0.05, 1)) moved to (2⁵⁴, 2⁵⁴ + 2⁴⁰): the mass within half a float (2) of the singular end
    is (2/2⁴⁰)^0.05 = 0.259: draws refused."""
    e, w = 2.0 ** 54, 2.0 ** 40
    h = e + w
    q = (lambda x: 0.05 * ((h - x) / w) ** -0.95 / w) if end == "high" else (lambda x: 0.05 * ((x - e) / w) ** -0.95 / w)
    L = lim.Law.from_density(q, support=(e, h), normalize=False)
    with pytest.raises(ec.NonFiniteError, match="float"):
        L.sample(10, rng=741)


class _Fixed:
    def __init__(self, u):
        self.u = np.asarray(u, dtype=float)

    def random(self, size):
        return self.u[:size]


@pytest.mark.parametrize("b", [0.05, 0.045])
def test_small_u_inverted_relatively(b):
    """Beta(b, 1): F(x) = x^b; small uniforms (down to 9·2⁻⁵³, while u^(1/b) is a normal float) inverted to 1e-12
    relative (z = u^(1/b) exactly)."""
    law = _build(lambda x: b * x ** (b - 1), (0.0, 1.0), normalize=False)
    u = np.array([v for v in (9 * 2.0 ** -53, 9e-15, 1e-13, 1e-12, 1e-9, 1e-6, 1e-3)
                  if v ** (1 / b) >= 1e3 * 2.2250738585072014e-308])     # the quantile u^(1/b) a normal float
    z = law.sample(_Fixed(u), u.size)
    assert float(np.max(np.abs(z ** b - u) / u)) < 1e-12
    z = law.sample(np.random.default_rng(741), 20000)
    v = np.random.default_rng(741).random(20000)
    assert float(np.max(np.abs(z ** b - v) / v)) < 1e-12


# --- tiny units -------------------------------------------------------------------------------------------------------
def test_arcsine_at_a_tiny_unit():
    L = 2.0 ** -990
    law = _build(lambda x: 1 / np.sqrt((x / L) * (1 - x / L)), (0.0, L))
    assert math.exp(law.logZ) / (math.pi * L) == pytest.approx(1.0, rel=1e-10, abs=0)


def test_draws_of_a_declared_log_density_at_a_tiny_unit():
    L = 2.0 ** -1000
    logp = lambda x: -0.5 * np.log(x / L) - 0.5 * np.log1p(-x / L) - math.log(math.pi * L)   # noqa: E731
    try:
        z = lim.Law.from_density(logp, support=(0.0, L), log=True, normalize=False).sample(2000, rng=741)[0]
    except (ec.NonFiniteError, ec.InputError):
        return
    u = np.random.default_rng(741).random(2000)
    F = 2 / math.pi * np.arcsin(np.sqrt(z / L))
    assert float(np.max(np.abs(F - u))) < 1e-10


# --- location on a half-line ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mu", [2.0, 1.01, 5.0])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_truncated_normal_with_its_location(mu, side):
    """N(±μ, 1) truncated to (0, ∞) (or (−∞, 0)): Z = √(2π) Φ(μ)."""
    sup = (0.0, INF) if side > 0 else (-INF, 0.0)
    law = _build(lambda x: np.exp(-0.5 * (x - side * mu) ** 2), sup, location=side * mu, scale=1.0)
    Z = math.sqrt(2 * math.pi) * 0.5 * (1 + math.erf(mu / math.sqrt(2)))
    assert math.exp(law.logZ) / Z == pytest.approx(1.0, rel=1e-12, abs=0)


# --- products ---------------------------------------------------------------------------------------------------------
def test_pickles_of_the_first_format():
    """The first format kept the weights of the product, relative to the factors' own (here 5 × 3 = 15)."""
    P = st._rebuild_product((O.scaled(3.0),), (5.0,), ("f0",))
    assert P.weights == (15.0,)
    assert float(P.diffusion(at=(1.0,))[0, 0]) == pytest.approx(15.0, rel=1e-15, abs=0)
    Q = pickle.loads(pickle.dumps(st.product(O.scaled(3.0), weights=(5.0,))))
    assert Q.weights == (15.0,)


def test_tensor_cap_decided_before_building_large_rules():
    t0 = time.perf_counter()
    with pytest.raises(ec.InputError, match="sampling"):
        st.product(*([O] * 8)).energy(lambda *xs: 0.0, nodes=1024)
    assert time.perf_counter() - t0 < 2.0


def test_conversions_named():
    with pytest.raises(ec.InputError, match="names"):
        st.product(O, names=np.array("nom"))
    with pytest.raises(ec.InputError, match="weights"):
        st.product(O, weights=np.array(1.0))
    with pytest.raises(ec.InputError, match="at"):
        st.product(O, O).diffusion(at=np.array(1.0))
    with pytest.raises(ec.ErrorCalculusError):
        lim.Law.from_density(lambda x: 10 ** 400, support=(0.0, 1.0))


class _Count:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *x):
        self.n += 1
        return self.f(*x)


def test_budget_when_g_is_f():
    f = _Count(lambda x, y: x + y)
    st.product(O, O).energy(f, f, budget=300)
    assert f.n <= 300
    f1 = _Count(lambda x: x * x)
    O.energy(f1, f1, budget=60)
    assert f1.n <= 60
