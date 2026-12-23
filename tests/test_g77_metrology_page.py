"""G77. The page of uncertainty budgets (docs/examples-metrology.md): every block runs and every printed value is the one written.

The numbers published in JCGM 100:2008 (GUM), H.1, and in JCGM 101:2008 (Supplement 1), 9.4, 9.5 and F.1, were read in the
documents and are written here as constants. Oracles, without the library: SymPy (gradient and Hessian of the model of the gauge
block, moments of the distributions), the closed forms of F.1 and simulations with NumPy."""

import math
import re
import warnings
from statistics import NormalDist

import numpy as np
import pytest
from _pages import DOCS, FENCE, run, text

import errorcalculus as ec

PAGE = "examples-metrology.md"
R3 = math.sqrt(3)

# The inputs of H.1 (estimates and standard uncertainties; nm, °C), and the published components of Table H.1 (nm)
VALUES = dict(ls=50_000_623.0, d_mean=215.0, d1=0.0, d2=0.0, alpha_s=11.5e-6, theta_mean=-0.1, cycle=0.0, d_alpha=0.0, d_theta=0.0)
STD = dict(ls=75 / 3, d_mean=13 / math.sqrt(5), d1=10 / 2.57, d2=20 / 3, alpha_s=2e-6 / R3, theta_mean=0.2,
           cycle=0.5 / math.sqrt(2), d_alpha=1e-6 / R3, d_theta=0.05 / R3)
TABLE_H1 = dict(ls=25, d_mean=5.8, d1=3.9, d2=6.7, alpha_s=0, theta_mean=0, cycle=0, d_alpha=2.9, d_theta=16.6)
DEGREES = dict(ls=18, d_mean=24, d1=5, d2=8, d_alpha=50, d_theta=2)
# Tables 8 (r = 0) and 9 (r = 0.9), in 1e-6: (x1, r): analytical estimate and u, first-order estimate and u
TABLES_8_9 = {(0.0, 0.0): (50, 50, 0, 0), (0.010, 0.0): (150, 112, 100, 100), (0.050, 0.0): (2550, 502, 2500, 500),
              (0.0, 0.9): (50, 67, 0, 0), (0.010, 0.9): (150, 121, 100, 100), (0.050, 0.9): (2550, 505, 2500, 500)}


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run(PAGE)


def _block(start):
    """The text block of the page that begins by this word."""
    return next(b for kind, b in FENCE.findall((DOCS / PAGE).read_text(encoding="utf-8")) if kind == "text" and b.split()[0] == start)


def test_every_printed_value_is_the_one_written(page):
    assert page[1] == 11


# --- the gauge block ----------------------------------------------------------------------------------------------------
def test_the_budget_against_the_gum_and_sympy(page):
    sp = pytest.importorskip("sympy")
    ns = page[0]
    x = dict(zip(VALUES, sp.symbols(" ".join(VALUES))))
    l, (ls, alpha, d_alpha, d_theta) = sp.Symbol("l"), (x[k] for k in ("ls", "alpha_s", "d_alpha", "d_theta"))
    d, theta = x["d_mean"] + x["d1"] + x["d2"], x["theta_mean"] + x["cycle"]
    # equation (H.1), solved for l
    f = sp.solve(d - l * (1 + (alpha + d_alpha) * theta) + ls * (1 + alpha * (theta - d_theta)), l)[0]
    at = {x[k]: sp.Float(repr(v), 40) for k, v in VALUES.items()}
    u = [sp.Float(repr(v), 40) for v in STD.values()]
    names = list(VALUES)
    apart = {k: 1.0 + 0.1 * i for i, k in enumerate(names)}                      # far from the estimates that are 0
    assert ns["gauge"](**apart) == pytest.approx(float(f.subs({x[k]: v for k, v in apart.items()})), rel=1e-12)
    g = [sp.diff(f, x[k]).subs(at) * s for k, s in zip(names, u)]
    H = [[sp.diff(f, x[a], x[b]).subs(at) * s * t for b, t in zip(names, u)] for a, s in zip(names, u)]
    first, second = float(sum(c ** 2 for c in g)), float(sum(h ** 2 for row in H for h in row) / 2)
    q = ns["length"]
    assert q.value == pytest.approx(float(f.subs(at)), rel=1e-15) and q.gamma == pytest.approx(first, rel=1e-10)
    assert q.bias == pytest.approx(float(sum(H[i][i] for i in range(9)) / 2), rel=1e-6, abs=1e-12)
    parts = ec.contributions(q)
    for name, c in zip(names, g):
        assert parts[name] == pytest.approx(float(c) ** 2, rel=1e-6, abs=1e-9)
        assert round(math.sqrt(parts[name]), 1) == TABLE_H1[name]
    results = ns["check"].results
    assert results["taylor2"].variance == pytest.approx(first + second, rel=1e-9)
    # published: l = 50,000 838 mm and u_c = 32 nm (H.1.4, H.1.5); 34 nm with the terms of the second order (H.1.7)
    assert round(q.value) == 50_000_838 and round(q.std) == 32
    assert round(results["taylor2"].variance ** 0.5) == round(results["monte_carlo"].variance ** 0.5) == 34


def test_the_second_order_terms_by_simulation():
    """The simulation of equation (H.1) solved for l, with the distributions that the GUM states: rectangular, U-shaped, normal."""
    rng, n = np.random.default_rng(7), 1_000_000
    u = {k: rng.standard_normal(n) for k in ("ls", "d_mean", "d1", "d2", "theta_mean")}
    u |= {k: rng.uniform(-R3, R3, n) for k in ("alpha_s", "d_alpha", "d_theta")}
    u["cycle"] = math.sqrt(2) * np.sin(rng.uniform(0, 2 * math.pi, n))
    X = {k: VALUES[k] + STD[k] * u[k] for k in VALUES}
    theta = X["theta_mean"] + X["cycle"]
    l = ((X["ls"] * (1 + X["alpha_s"] * (theta - X["d_theta"])) + X["d_mean"] + X["d1"] + X["d2"])
         / (1 + (X["alpha_s"] + X["d_alpha"]) * theta)) - 50_000_838.0
    assert l.std() == pytest.approx(33.80, abs=0.1) and abs(l.mean()) < 5 * 33.8 / math.sqrt(n)


def test_the_cases_without_a_warning(page):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        page[0]["length"].summary()
        m = ec.Model(order=2)
        page[0]["loss"](m.input(0.010, std=0.005, bias=0.0), m.input(0.0, std=0.005, bias=0.0)).summary()
    assert "No warning announces this case" in text(PAGE)


def test_the_numbers_of_the_gauge_block_in_the_text():
    t = text(PAGE)
    assert "l = 50.000 838 mm and u_c(l) = 32 nm (H.1.5)" in t
    listed = re.search(r"Table H\.1 of the GUM: ([\d., ]+) and ([\d.]+) nm", t)
    assert [float(v) for v in (*listed.group(1).split(","), listed.group(2))] == list(
        v for k, v in TABLE_H1.items() if k != "cycle")
    products = [VALUES["ls"] * STD["d_alpha"] * math.hypot(STD["theta_mean"], STD["cycle"]),
                VALUES["ls"] * STD["alpha_s"] * STD["d_theta"]]
    assert "the 34 nm of the GUM, which adds the two terms l_s u(δα) u(θ) = {:.1f} nm and l_s u(α_s) u(δθ) = {:.1f} nm (H.1.7)".format(
        *products) in t
    assert [round(p, 1) for p in products] == [11.7, 1.7]                       # published in H.1.7


def test_the_standard_deviations_of_the_table():
    sp = pytest.importorskip("sympy")
    x, a, phi = sp.symbols("x a phi", positive=True)
    variances = {"rectangular": sp.integrate(x ** 2 / (2 * a), (x, -a, a)),
                 "triangular": 2 * sp.integrate(x ** 2 * (a - x) / a ** 2, (x, 0, a)),
                 "U-shaped": sp.integrate((a * sp.sin(phi)) ** 2, (phi, 0, 2 * sp.pi)) / (2 * sp.pi)}
    rows = [r.split("|") for r in (DOCS / PAGE).read_text(encoding="utf-8").splitlines() if r.startswith("|")]
    for word, variance in variances.items():
        divisor = sp.simplify(a ** 2 / variance)
        assert [r[2].strip() for r in rows if word in r[1]] == [f"a/√{divisor}"]
    assert [r[2].strip() for r in rows if "95 %" in r[1]] == [f"U/{NormalDist().inv_cdf(0.975):.2f}"]


# --- the comparison loss ------------------------------------------------------------------------------------------------
def test_the_comparison_loss_against_tables_8_and_9(page):
    rows = {}
    for line in _block("x1").splitlines()[1:]:
        x, r, value, mean, first, second = map(float, line.split())
        rows[x, r] = (mean, second, value, first)
    assert rows == TABLES_8_9
    u = 0.005
    for (x, r), (mean, second, value, first) in rows.items():                    # the closed forms of F.1
        assert mean == round(1e6 * (x ** 2 + 2 * u ** 2)) and value == round(1e6 * x ** 2)
        assert second == round(1e6 * 2 * math.sqrt(x ** 2 + (1 + r ** 2) * u ** 2) * u) and first == round(1e6 * 2 * x * u)


@pytest.mark.parametrize("x, r", TABLES_8_9)
def test_the_exact_moments_by_simulation(x, r):
    z = np.random.default_rng(3).standard_normal((2, 1_000_000))
    x1, x2 = x + 0.005 * z[0], 0.005 * (r * z[0] + math.sqrt(1 - r * r) * z[1])
    loss = 1e6 * (x1 ** 2 + x2 ** 2)
    mean, u = TABLES_8_9[x, r][:2]
    assert loss.mean() == pytest.approx(mean, abs=5 * loss.std() / 1000) and loss.std() == pytest.approx(u, abs=0.5 + 0.01 * u)


def test_the_ratios_and_the_interval_in_the_text():
    t = text(PAGE)
    u = 0.005
    assert 2 * u ** 2 / (2 * 0.010 * u) == pytest.approx(0.5) and "the bias is half the standard deviation" in t
    assert 2 * u ** 2 / (2 * 0.050 * u) == pytest.approx(0.1) and "At x₁ = 0.050 it is a tenth of it" in t
    assert "its mean is 50·10⁻⁶, the published value (Table 8)" in t
    assert "the first order gives 100 ± 100 and no warning, where the mean is 150" in t
    # equation (F.4) of the Supplement with α = 0; Table 8 rounds it to [0, 150]
    assert "[0, {:.0f}·10⁻⁶] (Table 8)".format(-2e6 * u ** 2 * math.log(0.05)) in t


# --- the sign ------------------------------------------------------------------------------------------------------------
def test_the_two_readings_of_the_bias():
    """x is the estimate and x + h the true value: the mean of f is value + bias. x is the true value and x + h the measurement: the
    mean of the results is value + bias, and the true value is that mean minus the bias. The GUM adds it in F.2.4.4."""
    t = text(PAGE)
    assert "If x is your estimate and x + h the true value" in t and "the mean of the quantity is value + bias: **add** it" in t
    assert "If x + h is your measurement and x the fixed true value" in t
    assert "is too large by the bias, on average: **subtract** it" in t
    m = ec.Model(order=2)
    f = m.input(1.3, std=0.2, bias=0.0) ** 3
    h = 0.2 * np.random.default_rng(5).standard_normal(1_000_000)
    x = 1.3
    assert ((x + h) ** 3).mean() == pytest.approx(f.value + f.bias, abs=0.01)                   # first reading: add
    assert ((x + h) ** 3).mean() - f.bias == pytest.approx(x ** 3, abs=0.01)                    # second reading: subtract
    assert f.bias == pytest.approx(3 * 1.3 * 0.2 ** 2) and f.summary().corrected_value == f.value + f.bias
    # equation (F.6a), d = 1: the estimate of l cos β is l (1 − u²(β)/2)
    height = 1000.0 * ec.cos(m.input(0.0, std=0.01, bias=0.0))
    assert height.value + height.bias == pytest.approx(1000 * (1 - 0.01 ** 2 / 2), rel=1e-14)
    assert "takes l (1 − u²(β)/2) (F.2.4.4)" in t


# --- the limits ----------------------------------------------------------------------------------------------------------
def test_the_coverage_factor_and_the_degrees_of_freedom(page):
    c = [1, 1, 1, 1, 50e6 * 0.1, 50e6 * 11.5e-6]                                 # |∂f/∂x| of (H.5)
    parts = [(k * STD[name]) ** 2 for k, name in zip(c, DEGREES)]
    nu = sum(parts) ** 2 / sum(p ** 2 / n for p, n in zip(parts, DEGREES.values()))
    assert round(nu, 1) == round(page[0]["effective"], 1) == 16.7                 # published in H.1.6
    assert page[0]["effective"] == pytest.approx(nu, rel=1e-4)
    assert page[0]["degrees"] == DEGREES and round(2.92 * 32) == 93              # t99(16) = 2.92, U99 = 93 nm in H.1.6
    assert "finds 16.7 as well, reads t₉₉(16) = 2.92 in its Table G.2, and gives U₉₉ = 93 nm, from the rounded u_c = 32 nm" in text(PAGE)


def test_the_convention_of_the_supplement_for_the_gauge_block(page):
    """Table 11: 36 nm. Student's t for the inputs with ν degrees of freedom (variance × ν/(ν − 2)), and rectangular distributions of
    uncertain limits (variance (b − a)²/12 + d²/9, 6.4.3.3) for δα and δθ."""
    wide = dict(STD)
    for k in ("ls", "d_mean", "d1", "d2"):
        wide[k] *= math.sqrt(DEGREES[k] / (DEGREES[k] - 2))
    wide["d_alpha"] = 1e-6 * math.sqrt(2 ** 2 / 12 + 0.1 ** 2 / 9)
    wide["d_theta"] = math.sqrt(0.1 ** 2 / 12 + 0.025 ** 2 / 9)
    m = ec.Model(order=2)
    r = ec.compare_methods(page[0]["gauge"], [m.input(VALUES[k], std=wide[k], bias=0.0, name=k) for k in VALUES],
                           methods=("taylor2",)).results["taylor2"]
    assert round(r.variance ** 0.5) == 36
    assert "The Supplement gives 36 nm, not 34, for the gauge block (Table 11)" in text(PAGE)
    assert "whose standard deviations are √(ν/(ν − 2)) times larger for ν degrees of freedom" in text(PAGE)
