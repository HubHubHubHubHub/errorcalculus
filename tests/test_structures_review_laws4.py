"""Regressions found by the fourth review of the laws with a density and the products: each test reproduces a case
(expected values exact: power and triangular integrals, arcsine, Beta prime and uniform distribution functions)."""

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


class _Fixed:
    def __init__(self, u):
        self.u = np.asarray(u, dtype=float)

    def random(self, size):
        return self.u[:size]


@pytest.mark.parametrize("a,k", [(0.25, 38), (0.3, 34), (0.25, 36), (0.5, 40)])
def test_a_layer_below_the_last_floats_is_counted(a, k):
    """(1 − x)^(a−1)(1 + A·max(1 − (1 − x)/ε, 0)) on (0, 1), A = 3e-6: Z = (1 + A ε^a/(a + 1))/a; within 1e-10 or
    refused."""
    eps, A = 2.0 ** -k, 3e-6
    try:
        law = _build(lambda x: (1 - x) ** (a - 1) * (1 + A * np.maximum(1 - (1 - x) / eps, 0)), (0.0, 1.0))
    except ec.InputError:
        return
    Z = (1 + A * eps ** a / (a + 1)) / a
    assert abs(math.exp(law.logZ) / Z - 1) <= 1e-10


@pytest.mark.parametrize("k", [990, 1000, 1010, 1011, 1020])
def test_arcsine_at_tiny_units_checked_or_refused(k):
    """Z = πL; the mass below the smallest float, √(5e-324/L)·2/π, is not seen by any node."""
    L = 2.0 ** -k
    try:
        law = _build(lambda x: 1 / np.sqrt((x / L) * (1 - x / L)), (0.0, L))
    except ec.InputError:
        assert k > 1000
        return
    assert math.exp(law.logZ) / (math.pi * L) == pytest.approx(1.0, rel=1e-10, abs=0)


def test_states_of_earlier_versions():
    law = _build(lambda x: 1.0 + 0 * x, (0.0, 1.0))
    state = law.__getstate__()
    for key in ("split", "center"):
        state.pop(key, None)
    state["_ext"] = tuple(d[:4] if isinstance(d, tuple) else d for d in state["_ext"])
    old = object.__new__(_densities.DensityLaw)
    old.__setstate__(state)
    z = old.sample(np.random.default_rng(741), 100)
    assert float(np.max(np.abs(z - np.random.default_rng(741).random(100)))) < 1e-14


def test_beta_prime_small_u():
    """Beta prime (0.1, 1): F(x) = (x/(1 + x))^0.1, quantile v/(1 − v), v = u^10."""
    b = 0.1
    law = _build(lambda x: b * x ** (b - 1) / (1 + x) ** (b + 1), (0.0, INF), normalize=False)
    u = np.array([901 * 2.0 ** -53, 1e-12, 1e-9, 1e-6])
    z = law.sample(_Fixed(u), u.size)
    F = (z / (1 + z)) ** b
    assert float(np.max(np.abs(F - u) / u)) < 1e-12


@pytest.mark.parametrize("w", [2.0 ** -200, 2.0 ** -500, 2.0 ** -990])
def test_uniform_on_a_tiny_interval(w):
    z = lim.Law.from_density(lambda x: 1.0 + 0 * x, support=(0.0, w)).sample(2000, rng=741)[0]
    u = np.random.default_rng(741).random(2000)
    assert float(np.max(np.abs(z / w - u))) < 1e-14


@pytest.mark.parametrize("mu", [40.1, 50.0, 100.0])
def test_declared_cauchy_far_on_a_half_line(mu):
    """Cauchy at μ truncated to (0, ∞), declared normalised: Z = π/2 + atan μ; F(z) = (atan(z − μ) + atan μ)/Z."""
    Z = math.pi / 2 + math.atan(mu)
    L = lim.Law.from_density(lambda x: 1 / (Z * (1 + (x - mu) ** 2)), support=(0.0, INF), location=mu, scale=1.0,
                             normalize=False)
    z = L.sample(2000, rng=741)[0]
    u = np.random.default_rng(741).random(2000)
    F = (np.arctan(z - mu) + math.atan(mu)) / Z
    assert float(np.max(np.abs(F - u))) < 1e-12


class _Count:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *x):
        self.n += 1
        return self.f(*x)


def test_budget_with_g_is_f_chooses_its_rule_first():
    f = _Count(lambda x: x * x)
    t0 = time.perf_counter()
    E = O.energy(f, f, budget=1000)
    assert f.n <= 1000 and time.perf_counter() - t0 < 3.0
    assert E.value == pytest.approx(2.0, rel=1e-12)                      # ½ E[(2X)²], X ~ N(0, 1)


def test_numbers_beyond_the_floats_are_named():
    with pytest.raises(ec.InputError):
        st.product(O, weights=(10 ** 400,))
    with pytest.raises(ec.InputError):
        st.product(O, O).diffusion(at=(10 ** 400, 1.0))
    with pytest.raises(ec.InputError):
        lim.Law.from_density(lambda x: 1.0, support=(0, 10 ** 400))
    with pytest.raises(ec.InputError):
        lim.Law.from_density(lambda x: np.exp(-x * x), support=(-INF, INF), location=10 ** 400)
