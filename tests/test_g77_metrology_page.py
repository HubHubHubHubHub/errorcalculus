"""G77. The page of uncertainty budgets (docs/examples-metrology.md): every block runs and every printed value is the one written.

The numbers published in JCGM 100:2008 (GUM), H.1, and in JCGM 101:2008 (Supplement 1), 9.4, 9.5 and F.1, were read in the
documents and are written here as constants. Oracles, without the library: SymPy (gradient and Hessian of the model of the gauge
block, moments of the distributions), the closed forms of F.1 and simulations with NumPy."""

import inspect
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
# What the comments of the code say besides the printed values: the data of H.1.3.1 to H.1.3.6, read in the GUM
STATED = ("certificate: U = 75 nm, k = 3", "5 readings; s = 13 nm, from 25 others", "10 nm at 95 %, t-factor of 6 readings",
          "20 nm at three standard deviations", "rectangular, ± 2e-6 per °C", "19.9 °C, standard uncertainty 0.2 °C",
          "U-shaped, amplitude 0.5 °C", "rectangular, ± 1e-6 per °C", "rectangular, ± 0.05 °C")
# The rules that a reader applies, word for word: a change of one of them is a decision, not a correction of style
RULES = (
    "It is not the bias of an instrument: a known systematic error is corrected before the budget",
    "The blocks are not at 20 °C, the temperature at which lengths are defined",
    "d = l (1 + (α_s + δα) θ) − l_s (1 + α_s (θ − δθ)). The length l at 20 °C follows.",
    "An effect whose best estimate is 0 is an input of value 0.",
    "take their square roots to read them in nm, and add their squares, not the roots.",
    "Three lines have a share of 0, that of α_s and the two parts of θ, although these inputs have an uncertainty.",
    "it sees neither a product of two of them nor the effect of a square on the variance, so its agreement proves nothing.",
    "`\"taylor2\"` gives the standard deviation, exactly: the function is quadratic and the errors are normal.",
    "The columns `value+bias` and `taylor2` are the analytical results of Tables 8 and 9 of the Supplement; `value` and `std` are those of the GUM "
    "at the first order.",
    "**Compare the bias with the standard deviation**: when it is not small, neither the value nor the first-order standard deviation can be "
    "reported alone.",
    "`bias` is the mean of f(x + h) − f(x), x being the declared value and h its error.",
    "for a quadratic function it is the same everywhere.",
    "a correlation of 0.8, because the two readings share the errors of the balance",
    "**Correlated inputs share one line of the budget**, that of their group",
    "`balance` has no line: its error cancels.",
    "The first order and the bias depend on the standard deviations and the correlations, not on the shape of the distributions. **The second "
    "order of the variance depends on the shape** when the effect of an input is not linear",
    "Without the distributions, `\"taylor2\"` and the simulation suppose normal errors; the right simulation is written by hand:",
    "**A coverage interval always depends on the shape.**",
    "An input declared with a number is simulated as normal, and correlated inputs as jointly normal.",
    "`interval(0.95)` holds 95 % of the simulated values, with as many values below it as above it (7.7 of the Supplement). Its ends are "
    "estimates: `low_stderr` and `high_stderr` say how much another seed would move them.",
    "| the square uᵢ²(y) of the component uᵢ(y) = \\|∂f/∂xᵢ\\| u(xᵢ), for independent inputs | an entry of `ec.contributions(y)` |",
    "It can fall outside the possible values: for a measured coefficient 0, value − bias is −50·10⁻⁶, and a loss is never negative",
    "Say in the report which one is used.",
    "1. Write the function on ordinary numbers and test it, with consistent units.",
    "2. Declare one input per independent effect, including those estimated at 0, with the table of the second section; inputs that share a cause "
    "(the same instrument, the same standard) are correlated: use `m.correlated`, or write the common effect as an input of its own.",
    "3. Print `ec.budget`: the largest line says what to improve; correlated inputs share one.",
    "4. In every case, run `compare_methods` with `\"calculus\"` and `\"monte_carlo\"`, and with `\"taylor2\"` if every input is normal (it is "
    "refused otherwise). A gap that matters between `\"calculus\"` and the others means that the first order is not enough. An input declared "
    "with a number is simulated as normal: if there is a gap and the input is not normal, declare its distribution (see \"A distribution for "
    "each input\") and simulate again. Where the simulation differs from `\"taylor2\"` by more than its own error (`variance_stderr`, "
    "`bias_stderr`), keep the simulation.",
    "5. Compare the bias with the standard deviation, and choose its sign by the question that you answer.",
    "6. For an interval, give `df=` for each standard deviation that comes from a few readings, and read `interval` only if step 4 shows no "
    "gap that matters.",
    "**One estimate counts once.** The formula supposes that the standard deviations were estimated independently of each other.",
    "Nothing shows that the same s was given to two calls of `m.input`: the result would then have too many degrees of freedom.",
    "The loss comes from the formula of Welch and Satterthwaite, which is an approximation, bad when an estimate with 1 or 2 degrees of "
    "freedom is neither dominant nor negligible.",
    "One cause of error is declared once",
    "The interval is centred on the value, not on the value corrected",
    "Subtract a bias that you know before you read the interval.",
    "it is printed beside the interval, `[bias …]`, and is neither added nor subtracted")


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run(PAGE, stated=STATED)


def _block(start):
    """The text block of the page that begins by this word."""
    return next(b for kind, b in FENCE.findall((DOCS / PAGE).read_text(encoding="utf-8")) if kind == "text" and b.split()[0] == start)


def test_every_printed_value_is_the_one_written(page):
    assert page[1] == 21                                                        # outputs, not calls of print: a block with a text has one


@pytest.mark.parametrize("rule", RULES)
def test_the_rules_word_for_word(rule):
    assert rule in text(PAGE)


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


def test_the_cases_with_and_without_a_warning(page):
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        m = ec.Model(order=2)
        page[0]["loss"](m.input(0.0, std=0.005, bias=0.0), m.input(0.0, std=0.005, bias=0.0)).summary()
    assert "`dy.summary()` warns that the standard deviation is not to be used here (`DegenerateFirstOrderWarning`)" in text(PAGE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        page[0]["length"].summary()
        m = ec.Model(order=2)
        page[0]["loss"](m.input(0.010, std=0.005, bias=0.0), m.input(0.0, std=0.005, bias=0.0)).summary()
    assert "**No warning announces this case, and the budget does not show it reliably. Run this comparison for every budget.**" in text(PAGE)


def _simplified(ls, d_mean, d1, d2, alpha_s, theta_mean, cycle, d_alpha, d_theta):
    """Equation (H.3) of the GUM."""
    return ls + d_mean + d1 + d2 - ls * (d_alpha * (theta_mean + cycle) + alpha_s * d_theta)


def test_the_budget_does_not_show_what_the_first_order_leaves_out(page):
    """A sensitivity that is exactly 0 has no line, a small one a negligible line. Oracle: H.1.7, with the two estimates that are not 0
    (l_s, α_s and θ then have the sensitivities 1, l_s δθ and l_s δα)."""
    t = text(PAGE)

    def budget(f, **moved):
        m = ec.Model(order=2)
        x = [m.input(moved.get(k, v), std=STD[k], bias=0.0, name=k) for k, v in VALUES.items()]
        q = f(*x)
        return q, ec.budget(q), ec.compare_methods(f, x, methods=("taylor2",)).results["taylor2"].variance ** 0.5

    q, table, second = budget(_simplified)
    parts = {r.group: r.component for r in table.lines}
    assert {k: round(parts.get(k, 0.0), 1) for k in STD} == TABLE_H1
    assert set(STD) - set(parts) == {"alpha_s", "theta_mean", "cycle"}
    assert "`alpha_s`, `theta_mean` and `cycle` are missing. Look for the inputs that you declared and that the table does not show." in t
    products = [VALUES["ls"] * STD["d_alpha"] * math.hypot(STD["theta_mean"], STD["cycle"]), VALUES["ls"] * STD["alpha_s"] * STD["d_theta"]]
    assert (round(q.std, 1), round(second, 1)) == (31.7, 33.8) and second == pytest.approx(math.hypot(q.std, *products), rel=1e-6)
    q, table, second = budget(page[0]["gauge"], d_alpha=0.05e-6, d_theta=0.002)
    lines = [r.component for r in table.lines if r.group in ("alpha_s", "theta_mean", "cycle")]
    ls = VALUES["ls"]
    assert lines == pytest.approx([ls * 0.002 * STD["alpha_s"], ls * 0.05e-6 * STD["theta_mean"], ls * 0.05e-6 * STD["cycle"]], rel=1e-2)
    assert ("with the estimates δα = 0.05·10⁻⁶ and δθ = 0.002, the three lines are {:.1f}, {:.1f} and {:.1f} nm, and `std` is still {:.1f} nm "
            "where `\"taylor2\"` gives {:.1f}").format(*lines, q.std, second) in t


def test_the_budget_with_correlated_and_exact_inputs():
    """A resistance V/I (1 + a T): V and I, correlated, give one line; the squares of the components add up to the variance."""
    m = ec.Model(order=1)
    V, I = m.correlated([5.0, 0.02], std=[0.005, 4e-5], corr=[[1, 0.6], [0.6, 1]], names=["V", "I"])
    T, a = m.input(1.5, std=0.1, name="T"), m.input(4e-3, std=0.0, name="a")
    q = V / I * (1 + a * T)
    lines = ec.budget(q).lines
    assert [r.group for r in lines] == ["c0", "T"]
    assert math.hypot(*(r.component for r in lines)) == pytest.approx(q.std, rel=1e-12)


def test_the_printed_budget_against_table_h1(page):
    """The columns of the page: the published components and degrees of freedom, and 16.7 for the total (H.1.6)."""
    _, _, *lines, total = _block("result:").splitlines()
    rows = {s.split()[0]: s.split() for s in lines}
    assert list(rows) == list(TABLE_H1)
    for k, (_, std, slope, component, df, share, _) in rows.items():
        assert float(std) == pytest.approx(STD[k], rel=5e-3) and round(float(component), 1) == TABLE_H1[k]
        assert float(df) == DEGREES.get(k, math.inf) and float(share) == pytest.approx(100 * (TABLE_H1[k] / 31.7) ** 2, abs=0.4)
        assert abs(float(slope)) * float(std) == pytest.approx(float(component), rel=1e-2)
    assert total.split() == ["total", "31.7", "16.7", "100.0", "%"]


def test_taylor2_is_not_the_whole_second_order():
    """x³ at 1 ± 0.1. Oracle: E x³ and E x⁶ of a normal variable."""
    q = ec.Model(order=2).input(1.0, std=0.1, bias=0.0)
    second = ec.compare_methods(lambda x: x ** 3, [q], methods=("taylor2",)).results["taylor2"].variance
    s = 0.01
    exact = 1 + 15 * s + 45 * s ** 2 + 15 * s ** 3 - (1 + 3 * s) ** 2
    assert "For x³ at x = 1 ± 0.1, the variance is {:.4f} at the first order, {:.4f} by `\"taylor2\"` and {:.4f} in truth".format(
        (q ** 3).gamma, second, exact) in text(PAGE)


def test_the_numbers_of_the_gauge_block_in_the_text():
    t = text(PAGE)
    assert "l = 50.000 838 mm and u_c(l) = 32 nm (H.1.5)" in t
    listed = re.search(r"Table H\.1 of the GUM: ([\d., ]+) and ([\d.]+) nm", t)
    assert "three parts of d in one component, {:.1f} nm".format(math.hypot(*(STD[k] for k in ("d_mean", "d1", "d2")))) in t
    assert "gauge block of nominal length 50 mm" in t and round(VALUES["ls"], -6) == 50e6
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
    rows = [r.replace("\\|", "").split("|") for r in (DOCS / PAGE).read_text(encoding="utf-8").splitlines() if r.startswith("|")]
    for word, variance in variances.items():
        divisor = sp.simplify(a ** 2 / variance)
        assert [r[2].strip() for r in rows if word in r[1] and len(r) == 6] == [f"a/√{divisor}"]
    assert [r[2].strip() for r in rows if "95 %" in r[1]] == [f"U/{NormalDist().inv_cdf(0.975):.2f}"]
    # the other rows, and the paragraph of each: read in the two documents
    table = {r[1].strip(): tuple(c.strip() for c in r[2:5]) for r in rows if len(r) == 6 and "/" in r[2]}
    assert table == {
        "n repeated readings of standard deviation s, their mean being used": ("s/√n", "n − 1", "GUM 4.2.3"),
        "the same, s being known from other, more numerous readings": ("s/√n", "that of s: N − 1 for N readings", "GUM 4.2.4"),
        "an uncertainty U equal to k standard deviations": ("U/k", "ν, if the certificate gives it", "GUM 4.3.3"),
        "limits ±U said to hold at 95 %, for normal errors": ("U/1.96", "", "GUM 4.3.4"),
        "the same, U being computed from n readings only": ("U/t₉₅(n − 1)", "n − 1", "GUM G.3.2, Table G.2"),
        "limits ±a, all values between them equally probable (rectangular distribution)": ("a/√3", "", "GUM 4.3.7"),
        "limits ±a, values near the centre more probable (triangular distribution)": ("a/√6", "", "GUM 4.3.9"),
        "a sinusoidal cycle of amplitude a (arcsine, or U-shaped, distribution)": ("a/√2", "", "JCGM 101, 6.4.6")}


def test_the_paragraphs_cited():
    """Each citation of the text, as it was read in the documents."""
    t = text(PAGE)
    for cited in ("the calibration of a gauge block (the [GUM](references.md), H.1)", "([JCGM 101](references.md), Supplement 1 to the GUM, 9.4)",
                  "first order (5.1.2, equation (10))", "is corrected before the budget, as the GUM assumes (3.2.4)", "in its equation (H.3)",
                  "from what H.1.3 says of it", "u_c(l) = 32 nm (H.1.5)", "= 1.7 nm (H.1.7)", "the GUM (5.1.2, note) also has terms with third derivatives",
                  "δY = X₁² + X₂² (JCGM 101, 9.4.1)", '"incorrectly", as the Supplement says (9.4.2.2.1)', "the published value (Table 8)",
                  "analytical results of Tables 8 and 9 of the Supplement", "the GUM has no formula of the second order (9.4.3.1.1)",
                  "takes l (1 − u²(β)/2) (F.2.4.4)", "the GUM takes ν = 1/(2r²) (G.4.2)", "degrees of freedom of the GUM (G.4.1)", "in its Table G.2", "u_c = 32 nm (H.1.6)",
                  "is [0, 150·10⁻⁶] (Table 8)", "for the gauge block (Table 11)"):
        assert cited in t, cited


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
    assert "with a standard uncertainty of 0.005 on each part" in t
    assert "three values of x₁, with x₂ = 0, and a correlation r of the two errors of 0 or 0.9." in t
    assert "For the loss of the power meter with x₁ = x₂ = 0 and r = 0, it is [0, 150·10⁻⁶]" in t
    assert "the first order gives 100 ± 100 and no warning, where the mean is 150" in t
    # equation (F.4) of the Supplement with α = 0; Table 8 rounds it to [0, 150]
    assert "[0, {:.0f}·10⁻⁶] (Table 8)".format(-2e6 * u ** 2 * math.log(0.05)) in t
    assert "the exact ends are {:.1f} and {:.1f} for the first interval, 0 and {:.1f} for the second".format(
        *(-2e6 * u ** 2 * math.log(p) for p in (0.975, 0.025, 0.05))) in t
    # the printed intervals against the quantiles of that exponential distribution
    symmetric, shortest = (tuple(map(float, line.strip("[]").split(", "))) for line in _block("[1,").splitlines())
    assert np.allclose(symmetric, [-2e6 * u ** 2 * math.log(p) for p in (0.975, 0.025)], atol=0.7) and np.allclose(shortest, (0, 149.8), atol=0.7)


# --- the sign ------------------------------------------------------------------------------------------------------------
def test_the_two_questions_and_the_bias(page):
    """The declared value is the true value: the mean of the results is value + bias. It is a measurement: value − bias is right on
    average over repeated measurements, value + bias is the mean of the distribution of Supplement 1. The GUM adds it in F.2.4.4."""
    t = text(PAGE)
    first, second = t.index("**The declared value is the true value: what is the mean of the results?**"), t.index(
        "**The declared value is a measurement: what is the true value?**")
    m = ec.Model(order=2)
    q = page[0]["loss"](m.input(0.010, std=0.005, bias=0.0), m.input(0.0, std=0.005, bias=0.0))
    plus, minus = (round(1e6 * (q.value + s * q.bias)) for s in (1, -1))
    assert (f"Their mean is value + bias: for a true coefficient 0.010, the true loss is 100·10⁻⁶ and the computed losses are {plus}·10⁻⁶ on "
            "average. The result computed from a measurement is too large by the bias, on average.") in t[first:second]
    assert (f"- value − bias = {minus}·10⁻⁶ is the estimate that is right on average over repeated measurements: **subtract** the bias to remove the "
            "excess of the first question.") in t[second:]
    assert (f"- value + bias = {plus}·10⁻⁶ is the mean of the distribution that Supplement 1 gives to the true value, centred on the measurement: "
            "**add** the bias in a budget that follows it.") in t[second:]
    assert "`mean_value`, in a summary, is always value + bias." in t
    # value − bias out of the domain; simulations: 10⁶ measurements of a true coefficient, then 10⁶ true values around a measurement
    at_0 = page[0]["loss"](m.input(0.0, std=0.005, bias=0.0), m.input(0.0, std=0.005, bias=0.0))
    assert f"for a measured coefficient 0, value − bias is −{round(-1e6 * (at_0.value - at_0.bias))}·10⁻⁶, and a loss is never negative" in t
    z = 0.005 * np.random.default_rng(8).standard_normal((2, 1_000_000))
    loss = 1e6 * ((0.010 + z[0]) ** 2 + z[1] ** 2)
    assert (loss - 1e6 * q.bias).mean() == pytest.approx(100, abs=1) and loss.mean() == pytest.approx(plus, abs=1)
    assert ("the true coefficient is 0.010, it is measured a million times" in t and "The mean of the computed losses is too large by the bias, and "
            "stays so however many are averaged" in t)
    assert "simulates a million sets of normal errors" in t                     # the default of compare_methods
    assert inspect.signature(ec.compare_methods).parameters["n_samples"].default == 1_000_000
    # a function whose bias depends on the point
    f = m.input(1.3, std=0.2, bias=0.0) ** 3
    x = 1.3
    h = 0.2 * np.random.default_rng(5).standard_normal(1_000_000)
    assert ((x + h) ** 3).mean() == pytest.approx(f.value + f.bias, abs=0.01)
    assert ((x + h) ** 3 - 3 * (x + h) * 0.2 ** 2).mean() == pytest.approx(x ** 3, abs=0.01)         # the bias computed at the measurement
    assert f.bias == pytest.approx(3 * 1.3 * 0.2 ** 2) and f.summary().mean_value == f.value + f.bias
    # equation (F.6a), d = 1: the estimate of l cos β is l (1 − u²(β)/2)
    height = 1000.0 * ec.cos(m.input(0.0, std=0.01, bias=0.0))
    assert height.value + height.bias == pytest.approx(1000 * (1 - 0.01 ** 2 / 2), rel=1e-14)
    assert "The GUM itself reports f(x), without the bias (4.1.4), except in a case such as" in t and "it takes l (1 − u²(β)/2) (F.2.4.4)" in t


def test_the_correlated_weighings(page):
    t, u, r = text(PAGE), 0.005, 0.8
    assert "full bottle 78.000 g, empty bottle 68.000 g, each with a standard deviation of 0.005 g and a correlation of 0.8" in t
    assert page[0]["liquid"].std == pytest.approx(u * math.sqrt(2 - 2 * r), rel=1e-12)
    assert f"Independent errors would give {u * math.sqrt(2):.4f} g" in t
    m = ec.Model(order=2)
    balance = m.input(0.0, std=u * math.sqrt(r), name="balance")
    full, empty = (v + balance + m.input(0.0, std=u * math.sqrt(1 - r), name=k) for v, k in ((78.0, "full"), (68.0, "empty")))
    assert ec.correlation_matrix([full, empty])[0, 1] == pytest.approx(r) and full.std == pytest.approx(u)
    assert (full - empty).std == pytest.approx(page[0]["liquid"].std) and set(ec.contributions(full - empty)) == {"full", "empty"}
    assert "standard deviation 0.005 √0.8, added to both readings, and an error of 0.005 √0.2 for each" in t


# --- the shape of the distributions --------------------------------------------------------------------------------------
def test_the_second_order_of_the_variance_depends_on_the_shape(page):
    """l cos β: var(cos β) is β₀⁴/45 for a rectangular tilt, σ⁴/2 for a normal one (F.2.4.4, read in the GUM), β₀⁴/32 for a U-shaped one. The
    bias is −l σ²/2 for the three."""
    sp = pytest.importorskip("sympy")
    t, ns = text(PAGE), page[0]
    x, phi = sp.symbols("x phi", positive=True)
    uniform = sp.integrate(x ** 4, (x, -1, 1)) / 2 / (sp.integrate(x ** 2, (x, -1, 1)) / 2) ** 2 - 1
    arcsine = [sp.integrate(sp.sin(phi) ** n, (phi, 0, 2 * sp.pi)) / (2 * sp.pi) for n in (2, 4)]
    assert ("the square of an error of mean 0 has the variance 2σ⁴ if the error is normal, {:.1f}σ⁴ if it is rectangular, {:.1f}σ⁴ if it is "
            "U-shaped").format(float(uniform), float(arcsine[1] / arcsine[0] ** 2 - 1)) in t
    b0, l, u = math.radians(2), 2500.0, 0.3
    rectangular, normal = math.hypot(u, l * b0 ** 2 / math.sqrt(45)), math.hypot(u, l * (b0 ** 2 / 3) / math.sqrt(2))
    assert ns["own"].std() == pytest.approx(rectangular, rel=3e-3)
    with_rectangular = ec.compare_methods(ns["projected"], ns["inputs"], methods=("monte_carlo",), seed=1).results["monte_carlo"]
    assert with_rectangular.variance ** 0.5 == pytest.approx(rectangular, rel=3e-3)
    assert ns["normal"].variance ** 0.5 == pytest.approx(normal, rel=1e-2)
    second = ec.compare_methods(ns["projected"], ns["inputs"], methods=("taylor2",), distribution="normal").results["taylor2"]
    assert second.variance ** 0.5 == pytest.approx(normal, rel=1e-3)
    assert f"The right value is {rectangular:.2f} (F.2.4.4 gives the variance of the rectangular case); `\"taylor2\"` gives {normal:.2f} as well" in t
    assert "with l = 2500.0 ± 0.3 mm (normal) and a tilt β between −2° and 2° (rectangular)" in t
    for simulated in (ns["own"].mean() - l, with_rectangular.bias, ns["normal"].bias):
        assert simulated == pytest.approx(second.bias, rel=2e-2)                 # the bias depends on the variance only
    # a U-shaped tilt: "uniform" is wrong, the simulation with its distribution is right
    z = np.random.default_rng(2)
    own = ns["projected"](l + u * z.standard_normal(1_000_000), b0 * np.sin(z.uniform(0, 2 * math.pi, 1_000_000)))
    m = ec.Model(order=2)
    tilted = [m.input(l, std=u, bias=0.0), m.input(0.0, std=b0 / math.sqrt(2), bias=0.0)]
    wrong = ec.compare_methods(ns["projected"], tilted, methods=("monte_carlo",), distribution="uniform", seed=1).results["monte_carlo"]
    exact = math.hypot(u, l * b0 ** 2 / math.sqrt(32))
    assert own.std() == pytest.approx(exact, rel=3e-3) and wrong.variance ** 0.5 > 1.15 * exact
    with pytest.raises(ec.UnsupportedDistributionError):
        ec.compare_methods(ns["projected"], ns["inputs"], methods=("taylor2",))
    # with its distribution declared
    tilted[1] = m.input(0.0, std=ec.u_shaped(b0), bias=0.0)
    right = ec.compare_methods(ns["projected"], tilted, methods=("monte_carlo",), seed=1).results["monte_carlo"]
    assert right.variance ** 0.5 == pytest.approx(exact, rel=3e-3)


def test_the_interval_of_the_page(page):
    """The exact quantiles of l cos β: P(l cos β ≤ y) is the mean over β of Φ((y/cos β − 2500)/0.3)."""
    integrate, optimize = pytest.importorskip("scipy.integrate"), pytest.importorskip("scipy.optimize")
    ns, b0, cdf = page[0], math.radians(2), NormalDist().cdf

    def below(y):
        return integrate.quad(lambda b: cdf((y / math.cos(b) - 2500) / 0.3), 0, b0, epsabs=1e-12)[0] / b0

    for p, end, stderr in ((0.025, ns["low"], ns["coverage"].low_stderr), (0.975, ns["high"], ns["coverage"].high_stderr)):
        exact = optimize.brentq(lambda y: below(y) - p, 2490, 2510)
        assert abs(end - exact) < 4 * stderr and stderr < 0.002


def test_the_distributions_of_the_page():
    t = text(PAGE)
    for make, divisor in ((ec.rectangular, 3), (ec.triangular, 6), (ec.u_shaped, 2)):
        assert make(1.0).std == pytest.approx(1 / math.sqrt(divisor)) and f"`std=ec.{make.__name__}(a)`" in t
    assert ec.student(25, 18).std == pytest.approx(25 * math.sqrt(18 / 16)) and ec.student(25, 18).std > 25
    assert "its standard deviation is larger than s/√n, and exists from four readings on" in t                # ν = n − 1 > 2
    with pytest.raises(ec.InputError):
        ec.student(1.0, 3 - 1)
    ec.student(1.0, 4 - 1)
    # the moment of order k of Student's t exists for ν = n − 1 > k: 4 for the variance of a square, 8 for the standard error of this variance
    assert "its variance exists from six readings on, and the simulated variance has a standard error from ten on" in t
    sp = pytest.importorskip("sympy")
    u = sp.symbols("u", positive=True)
    for k, first in ((4, 6), (8, 10)):
        assert [sp.integrate(u ** (k - nu - 1), (u, 1, sp.oo)).is_finite for nu in (first - 2, first - 1)] == [False, True]       # density ~ u^(-ν - 1)
    assert "`ec.student(25, 18)` for l_s has the scale and the degrees of freedom of that table" in t


# --- the limits ----------------------------------------------------------------------------------------------------------
def test_which_interval(page):
    """The two declarations of five readings, against SciPy; the gauge block with the distributions of Table 10, against a simulation without
    the library, and with the inexact limits of the Supplement (Table 11: 36 nm, [745, 932] at 99 %)."""
    t, ns = text(PAGE), page[0]
    student = pytest.importorskip("scipy.stats").t
    x = ns["x"].interval(0.95)
    assert f"[{x.low:.2f}, {x.high:.2f}]" == "[9.84, 10.56]" and x.half_width == pytest.approx(student.ppf(0.975, 4) * ns["x"].std)
    first, second = 2 * student.cdf(NormalDist().inv_cdf(0.975), 4) - 1, 2 * student.cdf(NormalDist().inv_cdf(0.995) * math.sqrt(2), 4) - 1
    assert f"an interval at 95 % that holds the true value in {100 * first:.0f} % of cases, the second one at 99 % that holds it in {100 * second:.0f} %" in t
    rng, n = np.random.default_rng(11), 1_000_000
    X = {k: VALUES[k] + s * rng.standard_t(DEGREES[k], n) for k, s in dict(ls=25, d_mean=6, d1=4, d2=7).items()}
    X["theta_mean"] = -0.1 + 0.2 * rng.standard_normal(n)
    one = lambda: rng.uniform(-1, 1, n)  # noqa: E731
    X["alpha_s"], X["cycle"] = 11.5e-6 + 2e-6 * one(), 0.5 * np.sin(math.pi * one())
    for wide, u, high in ((0, 35.5, 931), (1, 36, 932)):
        X["d_alpha"], X["d_theta"] = (1e-6 + wide * 1e-7 * one()) * one(), (0.05 + wide * 0.025 * one()) * one()
        y = np.sort(ns["gauge"](**X)) - 50e6
        width = y[990_000:] - y[:10_000]
        i = np.argmin(width)
        assert y.std() == pytest.approx(u, abs=0.3 if wide else 0.1) and (y[i], y[i + 990_000]) == pytest.approx((745, high), abs=2.0)
        if not wide:
            assert ns["result"].variance ** 0.5 == pytest.approx(y.std(), abs=0.15)
    assert "The Supplement gives [50 000 745, 50 000 932] (Table 11)" in t and "the error is (a + d·e)·v, with e and v rectangular between −1 and 1" in t


def test_the_coverage_factor_and_the_degrees_of_freedom(page):
    c = [1, 1, 1, 1, 50e6 * 0.1, 50e6 * 11.5e-6]                                 # |∂f/∂x| of (H.5)
    parts = [(k * STD[name]) ** 2 for k, name in zip(c, DEGREES)]
    nu = sum(parts) ** 2 / sum(p ** 2 / n for p, n in zip(parts, DEGREES.values()))
    assert round(nu, 1) == round(page[0]["length"].df, 1) == 16.7                  # published in H.1.6
    assert page[0]["length"].df == pytest.approx(nu, rel=1e-4) and round(2.92 * 32) == 93      # t99(16) = 2.92, U99 = 93 nm in H.1.6
    assert "finds 16.7 as well, truncates it to 16, reads t₉₉(16) = 2.92 in its Table G.2, and gives U₉₉ = 93 nm, from u_c = 32 nm" in text(PAGE)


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
    assert "and widens two rectangular ones, whose limits are themselves inexact. To follow it, declare the distributions" in text(PAGE)
    assert "whose standard deviations are √(ν/(ν − 2)) times larger for ν degrees of freedom" in text(PAGE)
