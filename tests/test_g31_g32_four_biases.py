"""G31 and G32: the four biases (theoretical, practical, symmetric, singular) as averaged limits.

For a germ ỹ = y + s z(y) + √s T(y) G with θ = T Tᵀ and ∂(θ P_Y) = ρ P_Y (N. Bouleau, *The Mathematics of Errors*,
2021, Prop. 10.18–10.20, p. 223–224; Bouleau's notation), the theoretical bias is Ā[φ] = z φ′ + ½ θ φ″, the
symmetric one Ã[φ] = ½ θ φ″ + ½ ρ φ′, the practical one A̲ = 2Ã − Ā and the singular one A\\ = Ā − Ã; ``weak_limits``
returns E_Y[Ā[φ] χ] and the others. Under Y ~ N(0, 1): additive germ (z = 0, θ = 1, ρ = −y), the same for a centred reduced
exponential noise; Mehler germ (z = −y/2, θ = 1): the four are ½(φ″ − yφ′), singular 0. Oracle: sympy derivatives,
mpmath quadrature against the Gaussian density. For the empirical approximation of Glivenko–Cantelli, Ỹ = Bin(n, Y)/n,
s = 1/n, Y uniform on [0, 1] (2021, section 10.2, p. 221–222), the four brackets at each n are computed exactly from the
binomial law.
"""

import math
import warnings

import mpmath
import numpy as np
import pytest
import sympy as sp

from errorcalculus import limits as lim

y = sp.symbols("y", real=True)

PAIRS = {
    "y^2, y^2 + y^3": (y**2, y**2 + y**3),
    "sin, cos(y/2)": (sp.sin(y), sp.cos(y / 2)),
    "tanh, y + y^2": (sp.tanh(y), y + y**2),
    "exp(y/2), 1/(1 + y^2)": (sp.exp(y / 2), 1 / (1 + y**2)),
}
NAMES = ("theoretical", "practical", "symmetric", "singular")


def oracle(phi, chi, germ):
    """E_Y[op[φ] χ] for the four operators, Y ~ N(0, 1)."""
    d1, d2 = sp.diff(phi, y), sp.diff(phi, y, 2)
    if germ == "mehler":
        ops = {k: (d2 - y * d1) / 2 for k in NAMES[:3]}
        ops["singular"] = sp.Integer(0)
    else:
        ops = {"theoretical": d2 / 2, "practical": d2 / 2 - y * d1, "symmetric": (d2 - y * d1) / 2,
               "singular": y * d1 / 2}
    out = {}
    with mpmath.workdps(30):           # local: the global precision of mpmath is shared by every test module
        for k, op in ops.items():
            f = sp.lambdify(y, op * chi, "mpmath")
            out[k] = float(mpmath.quad(lambda t: f(t) * mpmath.exp(-t * t / 2), [-mpmath.inf, 0, mpmath.inf])
                           / mpmath.sqrt(2 * mpmath.pi))
    return out


def germ_of(name):
    return {"additive": lim.additive(std=1.0), "exponential": lim.additive(std=1.0, noise=lim.Law.exponential()),
            "mehler": lim.mehler()}[name]


@pytest.mark.parametrize("pair", list(PAIRS))
@pytest.mark.parametrize("name", ["additive", "exponential", "mehler"])
def test_g31_four_biases(pair, name):
    phi, chi = PAIRS[pair]
    target = oracle(phi, chi, name)
    f, g = sp.lambdify(y, phi, "numpy"), sp.lambdify(y, chi, "numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        w = lim.weak_limits(f, g, germ_of(name), law=lim.Law.normal())
    assert w.method == "quadrature"
    for k in NAMES:
        got = getattr(w, k)
        if name == "exponential":
            assert abs(got - target[k]) <= 10.0 * w.errors[k] + 1e-12, (k, got, target[k], w.errors[k])
        else:
            assert abs(got - target[k]) <= 1e-6, (k, got, target[k])
    # the energy is ½ lim E[Δφ Δχ]/s, minus the symmetric bias
    assert w.energy == -w.symmetric


@pytest.mark.parametrize("pair", list(PAIRS))
@pytest.mark.parametrize("name", ["additive", "exponential", "mehler"])
def test_g31_identities_at_every_scale(pair, name):
    phi, chi = PAIRS[pair]
    f, g = sp.lambdify(y, phi, "numpy"), sp.lambdify(y, chi, "numpy")
    w = lim.weak_limits(f, g, germ_of(name), law=lim.Law.normal(), scales=[1e-1, 1e-2, 1e-3, 1e-4])
    t = w.table_values
    for i in range(len(w.scales)):
        size = abs(t["theoretical"][i]) + abs(t["practical"][i]) + 1.0
        assert abs(t["symmetric"][i] - 0.5 * (t["theoretical"][i] + t["practical"][i])) <= 1e-12 * size
        assert t["energy"][i] == -t["symmetric"][i]
        assert abs(t["singular"][i] - 0.5 * (t["theoretical"][i] - t["practical"][i])) <= 1e-12 * size


def test_g31_mehler_is_reversible_at_every_scale():
    """The Mehler coupling is exchangeable: theoretical = practical and singular = 0 at every finite scale (exactly, up
    to rounding, for polynomials, on which the quadrature is exact)."""
    w = lim.weak_limits(lambda t: t**3 - t, lambda t: t**2 + 2 * t, lim.mehler(), law=lim.Law.normal(),
                        scales=[0.5, 0.25, 0.125])
    for i in range(3):
        assert abs(w.table_values["singular"][i]) <= 1e-12
        assert abs(w.table_values["theoretical"][i] - w.table_values["practical"][i]) <= 1e-12


def test_g31_theoretical_bias_depends_on_the_germ():
    """The additive and Mehler germs have the same energy (the same Γ) and different theoretical biases: −2 against 1
    for φ = y², χ = y² + y³ (1, −5, −2, 3 and −2, −2, −2, 0)."""
    a = lim.weak_limits(lambda t: t * t, lambda t: t * t + t**3, lim.additive(std=1.0), law=lim.Law.normal())
    m = lim.weak_limits(lambda t: t * t, lambda t: t * t + t**3, lim.mehler(), law=lim.Law.normal())
    for w, expected in ((a, (1.0, -5.0, -2.0, 3.0)), (m, (-2.0, -2.0, -2.0, 0.0))):
        for k, e in zip(NAMES, expected):
            assert abs(getattr(w, k) - e) <= 1e-10, (k, getattr(w, k), e)
    assert abs(a.energy - m.energy) <= 1e-10


# ----------------------------------------------------------------------------------------------------------------------
# G32: Glivenko–Cantelli as a black box
# ----------------------------------------------------------------------------------------------------------------------
def binomial_sampler(rng, x, scale):
    n = int(round(1.0 / scale))
    return rng.binomial(n, x) / n


def exact_brackets(n, f1, f2, nodes=60):
    """The four brackets at s = 1/n, Y uniform on [0, 1], Ỹ = Bin(n, Y)/n, by Gauss–Legendre in y and the exact
    binomial law."""
    yl, wy = np.polynomial.legendre.leggauss(nodes)
    yl, wy = (yl + 1) / 2, wy / 2
    k = np.arange(n + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in k])
    W = np.exp(lg[None, :] + k * np.log(yl)[:, None] + (n - k) * np.log1p(-yl)[:, None]) * wy[:, None]
    X, Xt = yl[:, None], (k / n)[None, :]
    d = f1(Xt) - f1(X)
    th = n * np.sum(W * d * f2(X))
    pr = -n * np.sum(W * d * f2(Xt))
    return {"theoretical": th, "practical": pr, "symmetric": (th + pr) / 2, "singular": (th - pr) / 2}


def test_g32_glivenko_cantelli_black_box():
    f1 = lambda t: np.cos(2 * np.pi * t)            # noqa: E731
    f2 = lambda t: t * t                            # noqa: E731
    ns = np.array([20, 40, 80, 160])
    germ = lim.Germ.from_sampler(binomial_sampler, name="Glivenko–Cantelli")
    w = lim.weak_limits(f1, f2, germ, law=lim.Law.uniform(low=0.0, high=1.0), scales=1.0 / ns, n_samples=200_000,
                        seed=5)
    assert w.method == "sampling"
    for i, n in enumerate(ns):
        exact = exact_brackets(int(n), f1, f2)
        for k in NAMES:
            se = w.stderrs[k][i]
            assert se > 0.0
            assert abs(w.table_values[k][i] - exact[k]) <= 4.0 * se, (n, k, w.table_values[k][i], exact[k], se)
    # the operators of the book, ½(y − y²)φ″ and its practical, symmetric, singular forms, are approached at order 1
    # in 1/n. Without a declared expansion the limit retained is the value at n = 160: it is within 4 standard errors
    # of the exact bracket at n = 160 (the binomial oracle), and within 4 standard errors plus that known finite bias
    # of the operator of the book (1e-12 for the rounding of the oracle, stable to 8e-15 between 60 and 80 nodes)
    finite160 = exact_brackets(160, f1, f2)
    yl, wy = np.polynomial.legendre.leggauss(60)
    yl, wy = (yl + 1) / 2, wy / 2
    d1 = -2 * np.pi * np.sin(2 * np.pi * yl)
    d2 = -4 * np.pi**2 * np.cos(2 * np.pi * yl)
    a = yl * (1 - yl) / 2
    book = {"theoretical": np.sum(wy * a * d2 * f2(yl)), "practical": np.sum(wy * (a * d2 + (1 - 2 * yl) * d1) * f2(yl)),
            "symmetric": np.sum(wy * (a * d2 + (1 - 2 * yl) / 2 * d1) * f2(yl)),
            "singular": np.sum(wy * (yl - 0.5) * d1 * f2(yl))}
    for k in NAMES:
        se = w.limit_stderrs[k]
        bias_finite = abs(finite160[k] - book[k])
        assert abs(getattr(w, k) - finite160[k]) <= 4.0 * se + 1e-12, (k, getattr(w, k), finite160[k], se)
        assert abs(getattr(w, k) - book[k]) <= 4.0 * se + bias_finite + 1e-12, (k, getattr(w, k), book[k], se)
