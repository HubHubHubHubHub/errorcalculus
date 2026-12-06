"""G27 and G28: averaged limits on the Euler scheme of the Ornstein–Uhlenbeck process and on a Gaussian quantity.

The Euler scheme X_{k+1} = X_k (1 − h/2) + √h ξ_{k+1}, X_0 = x, h = T/N, is affine in the draws ξ: X_N = m_N + Σ b_k ξ_k,
m_N = (1 − h/2)^N x, b_k = √h (1 − h/2)^{N−k}, v_N = Σ b_k². When the draws are perturbed by a germ at the scale s = ε²,
e(x²) = E[(X̃_N² − X_N²)²] has the closed forms below for e(x²)/s, with L = 4(m_N² + v_N) v_N, c₃ = Σ b_k³,
c₄ = Σ b_k⁴:

- additive Gaussian germ: L + 3 v_N² s;
- additive centred exponential germ: L + 8 √s m_N c₃ + s (3 v_N² + 6 c₄);
- Mehler germ (quadratic gauge): L − v_N² s.

``weak_limits`` with φ = χ = x² returns e(x²)/(2s) as the energy at every scale. At N = 3 the six-dimensional
quadrature is exact on these polynomials; at N = 100 the Gaussian and Mehler germs reduce to dimension 1 (the output is
N(m_N, v_N) and the transported germ is the same germ on it), and the exponential one is sampled. The table of the
values at ε = 0.2, 0.05 and ε → 0 (T = 1, x = 1, N = 100) is retrieved to four decimals.
"""

import math
import warnings

import numpy as np
import pytest

from errorcalculus import limits as lim

SCALES = np.array([0.04, 0.01, 0.0025])          # ε = 0.2, 0.1, 0.05


def euler(N, T=1.0, x=1.0):
    h = T / N
    q = 1.0 - h / 2.0
    b = np.array([math.sqrt(h) * q ** (N - k) for k in range(1, N + 1)])
    m = q ** N * x
    v = math.fsum(b ** 2)
    c3 = math.fsum(b ** 3)
    c4 = math.fsum(b ** 4)
    return m, b, v, c3, c4, 4.0 * (m * m + v) * v


def closed(germ, s, N):
    m, _, v, c3, c4, L = euler(N)
    if germ == "additive":
        return L + 3.0 * v * v * s
    if germ == "exponential":
        return L + 8.0 * math.sqrt(s) * m * c3 + s * (3.0 * v * v + 6.0 * c4)
    return L - v * v * s


def germ_of(name, dim, **kw):
    if name == "additive":
        return lim.additive(std=np.ones(dim))
    if name == "exponential":
        return lim.additive(std=np.ones(dim), noise=lim.Law.exponential(dim=dim))
    return lim.mehler(dim=dim)


@pytest.mark.parametrize("name", ["additive", "exponential", "mehler"])
def test_g27_three_draws_by_quadrature(name):
    m, b, *_ = euler(3)

    def phi(xi):
        out = m + b @ xi
        return out * out

    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        w = lim.weak_limits(phi, phi, germ_of(name, 3), law=lim.Law.normal(dim=3), scales=SCALES)
    assert w.method == "quadrature"
    for i, s in enumerate(SCALES):
        target = closed(name, s, 3)
        assert abs(2.0 * w.table_values["energy"][i] - target) <= 1e-12 * target, (name, s)
    # the values are polynomials of degree 1 in s (in √s for the exponential noise): the extrapolation is exact
    assert abs(2.0 * w.energy - euler(3)[5]) <= 1e-12 * euler(3)[5]


EPS_CRITERION = np.array([0.4, 0.2, 0.1, 0.05])


@pytest.mark.parametrize("name", ["additive", "exponential", "mehler"])
def test_end_criterion_euler_three_draws(name):
    """The numerical end criterion of the averaged limits, point 2: at N = 3 on ε = 0.4, 0.2, 0.1, 0.05, twice the energy
    equals its closed form at every scale and its limit L, within 1e-12 relatively; the order of the energy in s is
    resolved and in [0.95, 1.05] for the additive Gaussian and Mehler germs. For the exponential noise the gap to L is
    c₁ε + c₂ε² (c₁ = 8 m c₃ ≠ 0): not a straight line on this grid, its local orders in ε decrease towards 1 (1.31,
    1.19, 1.10), and no order ½ in s is required."""
    m, b, v, c3, c4, L = euler(3)

    def phi(xi):
        out = m + b @ xi
        return out * out

    scales = EPS_CRITERION**2
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        w = lim.weak_limits(phi, phi, germ_of(name, 3), law=lim.Law.normal(dim=3), scales=scales)
    q = 2.0 * np.asarray(w.table_values["energy"])
    for i, s in enumerate(scales):
        assert abs(q[i] - closed(name, s, 3)) <= 1e-12 * L, (name, s)
    assert abs(2.0 * w.energy - L) <= 1e-12 * L
    if name == "exponential":
        gap = q - L
        exact = 8.0 * EPS_CRITERION * m * c3 + EPS_CRITERION**2 * (3.0 * v * v + 6.0 * c4)
        assert np.max(np.abs(gap - exact)) <= 1e-12 * L
        local = np.log(gap[:-1] / gap[1:]) / np.log(EPS_CRITERION[:-1] / EPS_CRITERION[1:])
        assert np.all(np.diff(local) < 0) and 1.0 < local[-1] < 1.15 and local[0] > 1.25, local
    else:
        o = w.orders["energy"]
        assert o.resolved and 0.95 <= o.order <= 1.05, (name, o)


@pytest.mark.parametrize("name", ["additive", "mehler"])
def test_g27_hundred_draws_by_reduction_to_dimension_one(name):
    m, _, v, *_ = euler(100)
    law = lim.Law.normal(mean=m, std=math.sqrt(v))
    germ = lim.additive(std=math.sqrt(v)) if name == "additive" else lim.mehler(mean=m, std=math.sqrt(v))
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        w = lim.weak_limits(lambda y: y * y, lambda y: y * y, germ, law=law, scales=SCALES)
    for i, s in enumerate(SCALES):
        target = closed(name, s, 100)
        assert abs(2.0 * w.table_values["energy"][i] - target) <= 1e-12 * target, (name, s)
    L = euler(100)[5]
    assert abs(2.0 * w.energy - L) <= 1e-12 * L


def test_euler_table_to_four_decimals():
    """The table of ε⁻² e(x²) at N = 100: 2.5909, 2.5456 (additive Gaussian), 2.5264, 2.5415 (Mehler), 2.5425 in the
    limit, by the code; the exponential column 2.6424, 2.5583 by the closed form, which the code confirms below."""
    m, _, v, *_ = euler(100)
    law = lim.Law.normal(mean=m, std=math.sqrt(v))
    rows = {"additive": (lim.additive(std=math.sqrt(v)), "2.5909", "2.5456"),
            "mehler": (lim.mehler(mean=m, std=math.sqrt(v)), "2.5264", "2.5415")}
    for name, (germ, at_02, at_005) in rows.items():
        w = lim.weak_limits(lambda y: y * y, lambda y: y * y, germ, law=law, scales=SCALES)
        assert f"{2.0 * w.table_values['energy'][0]:.4f}" == at_02, name
        assert f"{2.0 * w.table_values['energy'][2]:.4f}" == at_005, name
        assert f"{2.0 * w.energy:.4f}" == "2.5425", name
    assert f"{closed('exponential', 0.04, 100):.4f}" == "2.6424"
    assert f"{closed('exponential', 0.0025, 100):.4f}" == "2.5583"


def test_g27_hundred_draws_exponential_by_sampling():
    m, b, *_ = euler(100)

    def phi(xi):
        out = m + b @ xi
        return out * out

    germ = lim.additive(std=np.ones(100), noise=lim.Law.exponential(dim=100))
    w = lim.weak_limits(phi, phi, germ, law=lim.Law.normal(dim=100), scales=SCALES, n_samples=20_000, seed=11)
    assert w.method == "sampling"
    for i, s in enumerate(SCALES):
        target = closed("exponential", s, 100)
        se = 2.0 * w.stderrs["energy"][i]
        assert 0.0 < se < 0.1
        assert abs(2.0 * w.table_values["energy"][i] - target) <= 4.0 * se, (s, se)


@pytest.mark.parametrize("name, slope", [("additive", 3.0), ("exponential", 9.0), ("mehler", -1.0)])
def test_g28_gaussian_atom(name, slope):
    """X ~ N(0, 1): e(x²)/s = 4 + 3s (additive), 4 + 9s (exponential), 4 − s (Mehler), at every scale ≥ 1e-4."""
    scales = np.array([1e-2, 1e-3, 1e-4])
    germ = {"additive": lim.additive(std=1.0), "exponential": lim.additive(std=1.0, noise=lim.Law.exponential()),
            "mehler": lim.mehler()}[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        w = lim.weak_limits(lambda y: y * y, lambda y: y * y, germ, law=lim.Law.normal(), scales=scales)
    for i, s in enumerate(scales):
        assert abs(2.0 * w.table_values["energy"][i] - (4.0 + slope * s)) <= 1e-12 * 8.0, (name, s)
    assert abs(2.0 * w.energy - 4.0) <= 1e-12 * 8.0
    assert abs(w.symmetric + w.energy) == 0.0
