"""G78. The page on a differential equation (docs/examples-differential-equation.md): every block runs and every printed value is
the one written.

Oracles, without the library: SymPy on the closed form of the logistic equation (value, gradient, Hessian), differences at 40 digits
(mpmath) of the same integrator for a finite step, and simulations of the closed form with NumPy."""

import math
import re
import warnings

import numpy as np
import pytest
from _pages import run, text

import errorcalculus as ec

PAGE = "examples-differential-equation.md"
P0, STD, HOURS = (0.8, 1000.0, 20.0), (0.04, 50.0, 2.0), (2, 4, 6, 8, 12)
# What the comments of the code say besides the printed values (checked below: 25 values, t = 6 h)
STATED = ("at t = 6 h", "a list of 25 quantities, one every half hour", "wrong: as if the two errors were independent",
          "the derivatives of f in r, K, N0", "the same function on numbers")


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run(PAGE, stated=STATED)


@pytest.fixture(scope="module")
def exact():
    """At each time: value, gradient times the standard deviations, bias, from the closed form."""
    sp = pytest.importorskip("sympy")
    r, K, n, t = sp.symbols("r K n t", positive=True)
    N = K / (1 + (K / n - 1) * sp.exp(-r * t))
    assert sp.simplify(sp.diff(N, t) - r * N * (1 - N / K)) == 0 and sp.simplify(N.subs(t, 0) - n) == 0
    p, s = (r, K, n), [sp.nsimplify(v) for v in STD]
    at = dict(zip(p, (sp.nsimplify(v) for v in P0)))
    out = []
    for hour in HOURS:
        here = {**at, t: hour}
        out.append((float(N.subs(here)), [float((sp.diff(N, x) * u).subs(here)) for x, u in zip(p, s)],
                    float(sum(sp.diff(N, x, 2) * u ** 2 for x, u in zip(p, s)).subs(here)) / 2))
    return np.array([v for v, _, _ in out]), np.array([g for _, g, _ in out]), np.array([b for _, _, b in out])


def test_every_printed_value_is_the_one_written(page):
    assert page[1] == 19
    assert len(page[0]["path"]) == 25 and 12 * 0.5 == 6


def test_the_solver_with_scipy(exact):
    pytest.importorskip("scipy")
    ns, checked = run(PAGE, "py", run(PAGE, stated=STATED)[0])              # a namespace of its own: the block replaces the solver
    assert checked == 1
    value, sharp = exact[:2]
    np.testing.assert_allclose(ns["solution"](P0), value, rtol=1e-8)
    np.testing.assert_allclose(ns["jacobian"](P0) * STD, sharp, rtol=1e-7, atol=1e-7)
    q = ec.array(ec.wrap(ns["solution"], gradient=ns["jacobian"], n_outputs=5, array_input=True)([ns["r"], ns["K"], ns["N0"]]))
    np.testing.assert_allclose(q.bias, exact[2], atol=2e-5)


def test_values_standard_deviations_and_biases_against_the_closed_form(page, exact):
    value, sharp, bias = exact
    std = np.sqrt((sharp ** 2).sum(axis=1))
    for q, tol in ((page[0]["N_ext"], (1e-6, 1e-6, 2e-5)), (page[0]["N"], (3e-4, 5e-4, 2e-3))):        # h = 0.1, h = 0.5
        np.testing.assert_allclose(q.values, value, rtol=tol[0])
        np.testing.assert_allclose(q.std, std, rtol=tol[1])
        np.testing.assert_allclose(q.bias, bias, atol=tol[2])
        np.testing.assert_allclose(ec.correlation_matrix(q), (sharp @ sharp.T) / np.outer(std, std), atol=1e-3)
        for part, i in zip(ec.contributions(q).values(), range(3)):
            np.testing.assert_allclose(part / q.gamma, sharp[:, i] ** 2 / std ** 2, atol=1e-3)
    # what the page prints is what the exact solution would print
    assert [f"{v:.1f}" for v in value] == [f"{v:.1f}" for v in page[0]["N"].values]
    assert [f"{v:.1f}" for v in std] == [f"{v:.1f}" for v in page[0]["N"].std]
    assert [f"{v:.2f}" for v in bias] == [f"{v:.2f}" for v in page[0]["N"].bias]


def test_the_growth_between_two_instants(page, exact):
    sharp = exact[1]
    assert page[0]["growth"].std == pytest.approx(np.linalg.norm(sharp[2] - sharp[1]), rel=1e-3)
    assert (page[0]["N_ext"][2] - page[0]["N_ext"][1]).std == pytest.approx(np.linalg.norm(sharp[2] - sharp[1]), rel=1e-6)


@pytest.mark.parametrize("steps", [6, 12, 24, 48])
def test_the_derivatives_are_those_of_the_numerical_solution(page, steps):
    """Standard deviation and bias, for a finite step, against differences at 40 digits of the integrator of the page."""
    mpmath = pytest.importorskip("mpmath")
    ns = page[0]
    q = ns["population"](ns["r"], ns["K"], ns["N0"], h=12 / steps, steps=steps)[steps // 2]
    with mpmath.workdps(40):
        x, u = [mpmath.mpf(v) for v in P0], [mpmath.mpf(v) for v in STD]

        def f(p):
            return ns["population"](*p, h=mpmath.mpf(12) / steps, steps=steps)[steps // 2]

        e, g, b = mpmath.mpf(10) ** -10, [], []
        for i in range(3):
            up, down = ([v + s * e * u[i] * (j == i) for j, v in enumerate(x)] for s in (1, -1))
            g.append((f(up) - f(down)) / (2 * e))
            b.append((f(up) - 2 * f(x) + f(down)) / e ** 2 / 2)
        value, std, bias = float(f(x)), float(mpmath.sqrt(sum(c ** 2 for c in g))), float(sum(b))
    assert q.value == pytest.approx(value, rel=1e-13)
    assert q.std == pytest.approx(std, rel=1e-12) and q.bias == pytest.approx(bias, rel=1e-10)


def test_the_simulation_of_the_closed_form(exact):
    value, sharp, bias = exact
    z = np.random.default_rng(11).standard_normal((3, 400_000))
    r, K, n = (p + s * np.concatenate([w, -w]) for p, s, w in zip(P0, STD, z))
    for i, t in enumerate(HOURS):
        x = K / (1 + (K / n - 1) * np.exp(-r * t))
        assert x.std() == pytest.approx(np.linalg.norm(sharp[i]), rel=0.02)
        assert x.mean() - value[i] == pytest.approx(bias[i], abs=0.12)           # terms of higher order: 0.1 at most


def test_the_equation_and_the_parameters_as_written(page):
    t = text(PAGE)
    assert "N′ = r N (1 − N/K), N(0) = N₀" in t
    written = re.search(r"with the solution N\(t\) = (.*?)\. The three", t).group(1)
    code = written.replace("−", "-").replace("N₀", "n").replace(" e^(-rt)", " * exp(-r*t)")
    for hour in HOURS:
        value = eval(code, {"exp": math.exp, "K": P0[1], "n": P0[2], "r": P0[0], "t": hour})
        assert value == pytest.approx(page[0]["closed_form"](hour), rel=1e-14)
        assert value == pytest.approx(page[0]["N_ext"].values[HOURS.index(hour)], rel=1e-6)
    given = re.search(r"r = ([\d.]+) ± ([\d.]+) per hour, K = (\d+) ± (\d+), N₀ = (\d+) ± (\d+)", t).groups()
    declared = [v for name in ("r", "K", "N0") for v in (page[0][name].value, page[0][name].std)]
    assert [float(v) for v in given] == pytest.approx(declared) == [v for pair in zip(P0, STD) for v in pair]


def test_the_numbers_in_the_text(page, exact):
    t, (value, sharp, bias) = text(PAGE), exact
    assert "mean population at 6 h is about {:.0f}, not {:.0f}".format(value[2] + bias[2], value[2]) in t
    std = np.linalg.norm(sharp, axis=1)
    fine = page[0]["population"](page[0]["r"], page[0]["K"], page[0]["N0"], h=0.1, steps=120)
    assert 50 < max(range(121), key=lambda i: fine[i].std) < 60 and round(std[-1]) == STD[1]
    assert "a maximum between 5 and 6 h" in t and "then settles at 50, that of the capacity" in t
    # twice the errors: Γ and A are multiplied by 4
    m = ec.Model(order=2)
    q = [m.input(p, std=2 * s, bias=0.0) for p, s in zip(P0, STD)]
    assert page[0]["at_six"](*q).bias == pytest.approx(4 * page[0]["path"][12].bias, rel=1e-12)
    assert page[0]["at_six"](*q).std == pytest.approx(2 * page[0]["path"][12].std, rel=1e-12)
    assert "four times larger for errors twice as large, and the standard deviation twice larger" in t
    # the gap with the simulation
    calculus, simulated = (ec.compare_methods(page[0]["at_six"], [page[0][k] for k in ("r", "K", "N0")], methods=("calculus", "monte_carlo"),
                                              n_samples=200_000, seed=1).results[k] for k in ("calculus", "monte_carlo"))
    gap = abs(simulated.bias - calculus.bias)
    assert round(100 * gap / abs(calculus.bias)) == 2 and "The two agree to 2 % on the bias" in t
    assert round(gap / simulated.bias_stderr) == 5 and "With this seed, the gap is five times the statistical error" in t
    others = [ec.compare_methods(page[0]["at_six"], [page[0][k] for k in ("r", "K", "N0")], methods=("monte_carlo",), n_samples=200_000,
                                 seed=s).results["monte_carlo"] for s in (2, 3, 4, 5)]
    assert {round(abs(o.bias - calculus.bias) / o.bias_stderr) for o in others} == {3, 5} and "with the seeds 2 to 5, three to five times" in t


def _ball(rk4, g, h, located):
    """The height at 0.8 s of the ball of the page; the bounce at a step, or at an instant that is a quantity."""
    def f(y):
        return np.array([y[1], -g + 0 * y[0]])

    y = np.array([1.0, 0.0])
    for _ in range(round(0.8 / h)):
        new = rk4(f, y, h, 1)[-1]
        if new[0] < 0 and located:
            part = y[0] / (y[0] - new[0])
            hit = rk4(f, y, part * h, 1)[-1]
            new = rk4(f, np.array([0.0 * hit[0], -0.8 * hit[1]]), (1 - part) * h, 1)[-1]
        elif new[0] < 0:
            new = np.array([-new[0], -0.8 * new[1]])
        y = new
    return y[0]


def test_the_events_lose_their_error(page):
    """Oracles: the closed forms of the height after one bounce and of the time at which the population reaches 500."""
    sp = pytest.importorskip("sympy")
    t, ns = text(PAGE), page[0]
    g = sp.symbols("g", positive=True)
    fall, after = sp.sqrt(2 / g), sp.Rational(4, 5) - sp.sqrt(2 / g)
    height = sp.Rational(4, 5) * g * fall * after - g * after ** 2 / 2
    value, slope, second = (float(sp.diff(height, g, n).subs(g, 9.81)) for n in (0, 1, 2))
    std, bias = 0.1 * abs(slope), 0.1 ** 2 / 2 * second
    for h in (0.01, 0.001):
        G = ec.Model(order=2).input(9.81, std=0.1, bias=0.0)
        lost, kept = _ball(ns["rk4"], G, h, False), _ball(ns["rk4"], G, h, True)
        assert round(lost.std, 3) == 0.017 and lost.std / std == pytest.approx(33, abs=1.1)
        assert kept.std == pytest.approx(std, rel=0.1) and 1 - kept.bias / bias == pytest.approx(0.2, abs=0.03)
    assert lost.value == pytest.approx(value, abs=4e-3) and kept.value == pytest.approx(value, rel=1e-5) and kept.std == pytest.approx(std, rel=1e-3)
    assert "a ball dropped from 1 m, with g = 9.81 ± 0.10 m/s², whose velocity is multiplied by −0.8 at the first step" in t
    assert (f"The height at 0.8 s converges to the right value, {value:.3f} m, but its standard deviation stays near 0.017 m instead of {std:.4f} m, "
            "**33 times too large, however small the step**") in t and "not its bias (wrong by about a fifth): simulate for the bias" in t
    # the time at which the population reaches 500, by the formula of the page
    r, K, n = sp.symbols("r K n", positive=True)
    when = sp.log((K / n - 1) / (K / 500 - 1)) / r
    at = dict(zip((r, K, n), P0))
    std = math.sqrt(sum(float(sp.diff(when, v).subs(at) * s) ** 2 for v, s in zip((r, K, n), STD)))
    written = re.search(r"if i is the first step where the population exceeds 500, `(.*?)` gives ([\d.]+) ± ([\d.]+) h", t)
    path = ns["path"]
    q = eval(written.group(1), {"h": 0.5, "path": path, "i": next(i for i, N in enumerate(path) if N > 500)})
    assert [f"{v:.2f}" for v in (q.value, q.std)] == [f"{v:.2f}" for v in (float(when.subs(at)), std)] == list(written.groups()[1:])


def test_the_largest_value_over_the_times(page):
    """The largest amount of B is (k1/k2)^(k2/(k2 − k1))."""
    sp = pytest.importorskip("sympy")
    ns = page[0]
    k = sp.symbols("k1 k2", positive=True)
    top = (k[0] / k[1]) ** (k[1] / (k[1] - k[0]))
    at = dict(zip(k, (0.7, 0.3)))
    C = np.array([[0.05 ** 2, 0.4 * 0.05 * 0.04], [0.4 * 0.05 * 0.04, 0.04 ** 2]])
    grad = np.array([float(sp.diff(top, a).subs(at)) for a in k])
    bias = 0.5 * sum(float(sp.diff(top, a, b).subs(at)) * C[i, j] for i, a in enumerate(k) for j, b in enumerate(k))
    std = math.sqrt(grad @ C @ grad)
    q = max(y[1] for y in ns["reactions"](ns["k1"], ns["k2"], h=0.02, steps=400))
    assert q.value == pytest.approx(float(top.subs(at)), rel=1e-5) and q.std == pytest.approx(std, rel=2e-3)
    assert f"the last section, {std:.4f}, and −{-q.bias:.4f} instead of +{bias:.4f}." in text(PAGE)


def test_a_long_duration(page):
    """cos(ωt), ω normal: exact moments. The Lorenz equations: a simulation with the integrator of the page."""
    t, computed, true = text(PAGE), [], []
    for T in (10, 100, 1000):
        computed.append(ec.cos(ec.Model(order=2).input(2.0, std=0.01, bias=0.0) * T).std)
        s, phi = 0.01 * T, 2.0 * T
        true.append(math.sqrt((1 + math.cos(2 * phi) * math.exp(-2 * s * s)) / 2 - (math.cos(phi) * math.exp(-s * s / 2)) ** 2))
    assert "the standard deviation of the phase is 0.01 t: 0.1, 1 and 10 at t = 10, 100 and 1000" in t
    assert "The standard deviation computed is {:.3f}, {:.2f} and {:.1f}, the true one {:.3f}, {:.2f} and {:.2f}".format(*computed, *true) in t

    def x(rho):
        return page[0]["rk4"](lambda y: np.array([10 * (y[1] - y[0]), y[0] * (rho - y[2]) - y[1], y[0] * y[1] - 8 / 3 * y[2]]),
                              np.array([1.0 + 0.0 * rho] * 3), 0.005, 5000)

    q, sample = x(ec.Model(order=1).input(28.0, std=0.01)), x(28.0 + 0.01 * np.random.default_rng(3).standard_normal(4000))
    assert q[2000][0].std == pytest.approx(sample[2000][0].std(), rel=0.05)
    assert 70 < q[5000][0].std / sample[5000][0].std() < 140
    assert "for the Lorenz equations (10, 8/3, ρ = 28 ± 0.01, from (1, 1, 1)), the standard deviation of x is right at t = 10, and a hundred times" in t


def test_the_advice_on_the_code(page):
    """`undetermined` and `scale=`; an array of numbers, `y += …` and the stopping test; a system and `vectorized=False`."""
    t, ns = text(PAGE), page[0]
    f, slope = (lambda w: math.cos(100 * w)), (lambda w: np.array([-100 * math.sin(100 * w)]))
    unsure = ec.check_derivatives(f, slope, at=[2.0], converged=True)
    assert unsure.verdict == "undetermined" and "scale=" in unsure.notes[0]
    assert ec.check_derivatives(f, slope, at=[2.0], converged=True, scale=[0.01]).verdict == "agreement"
    assert "give `scale=` the standard deviations of the parameters" in t
    q = ns["r"]
    with pytest.raises(ec.UnsupportedOperationError):
        np.zeros(3)[0] = q
    y = np.zeros(2)
    with pytest.raises(TypeError):
        y += np.array([q, q])
    with pytest.raises(ec.NonDifferentiableError):
        abs(q - q.value) < 1e-3
    assert "an array made by `np.zeros` refuses quantities, and so does `y += …`" in t and "`abs(dx.value) < tol`" in t
    k = [ns["k1"], ns["k2"]]
    with pytest.raises(ec.ComparisonError, match="vectorized=False"):
        ec.compare_methods(ns["amount_of_B"], k, methods=("monte_carlo",), n_samples=400, seed=1)
    assert "A system needs `vectorized=False`" in t


def test_the_simulation_of_the_system(page):
    """The last block of the page, against a simulation of the closed form of B with NumPy."""
    results = page[0]["check"].results
    C = [[0.05 ** 2, 0.4 * 0.05 * 0.04], [0.4 * 0.05 * 0.04, 0.04 ** 2]]
    a, b = np.random.default_rng(4).multivariate_normal([0.7, 0.3], C, 1_000_000).T
    B = a / (b - a) * (np.exp(-4 * a) - np.exp(-4 * b))
    simulated, nominal = results["monte_carlo"], 0.7 / -0.4 * (math.exp(-2.8) - math.exp(-1.2))
    assert abs(B.std() / results["taylor2"].variance ** 0.5 - 1) < 0.01
    assert abs(simulated.variance ** 0.5 / B.std() - 1) < 0.04 and abs(simulated.bias - (B.mean() - nominal)) < 5 * simulated.bias_stderr
    assert "With 5000 samples, the simulated standard deviation is known to about 2 %" in text(PAGE)
    assert 0.01 < simulated.variance_stderr / simulated.variance / 2 < 0.025


def test_the_discretisation_error(page, exact):
    ns, t = page[0], text(PAGE)
    q = ns["population"](ns["r"], ns["K"], ns["N0"], h=2.0, steps=6)[3]
    gap = abs(q.value - exact[0][2])
    assert f"the value is wrong by {gap:.1f}: less than the standard deviation, but twice the bias" in t
    assert gap < q.std and round(gap / abs(q.bias)) == 2
    assert abs(q.std / np.linalg.norm(exact[1][2]) - 1) < 0.0115 and "the standard deviation is right to 1 %" in t
    early = ns["population"](ns["r"], ns["K"], ns["N0"], h=2.0, steps=6)[2]
    assert round(100 * (1 - early.std / np.linalg.norm(exact[1][1]))) == 4 and early.bias < 0 < exact[2][1]
    assert "at 4 h, the standard deviation is wrong by 4 %, and the bias has the wrong sign" in t
    errors = [ns["population"](*P0, h=12 / n, steps=n)[n // 2] - exact[0][2] for n in (6, 12, 24, 48, 96, 192)]
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    assert [round(v) for v in ratios[:3]] == [10, 13, 14] and ratios[-1] == pytest.approx(16, abs=0.6)
    assert "divided by 16 when the step is small (by 10, 13 and 14 in the table at 6 h), and 16/15 of the difference estimates it" in t


def test_the_number_of_calls(page):
    ns, t = page[0], text(PAGE)
    calls = []

    def f(N):
        calls.append(1)
        return ns["r"] * N * (1 - N / ns["K"])

    ns["rk4"](f, ns["N0"], 0.5, 24)
    assert len(calls) == 4 * 24 and "4 times per step" in t
    runs = []

    def jacobian(p):
        runs.append(1)
        return ns["jacobian"](p)

    ec.wrap(ns["solution"], gradient=jacobian, n_outputs=5, array_input=True)([ns["r"], ns["K"], ns["N0"]])
    assert len(runs) == 1 + 12 and re.search(r"here 12 more times for the bias \(two runs per parameter, and as many to check", t)
    assert "it runs {} times: for the value, for the derivatives".format(1 + len(runs)) in t
    count = ec.check_derivatives(ns["solution"], jacobian, at=ns["p0"], array_input=True, converged=True).evaluations + len(runs) - 13
    assert f"`check_derivatives` ran it {count} times" in t
    # a bias of σ/10 seen with a statistical error of 10 % of the bias, σ/√n: n = 10 000
    assert round(1 / (0.1 * 0.1) ** 2) == 10_000 and "about 10 000 independent runs" in t


def test_a_wrong_sensitivity_equation_is_seen(page):
    ns = page[0]
    with pytest.warns(ec.SuppliedDerivativeWarning):
        wrong = ec.check_derivatives(ns["solution"], lambda p: ns["jacobian"](p) * [1, -1, 1], at=ns["p0"], array_input=True,
                                     converged=True)
    assert wrong.verdict == "incompatible"


def test_the_system_of_the_last_section(page):
    """The kinetics A → B → C against the closed form of B."""
    sp = pytest.importorskip("sympy")
    q = page[0]["B"]
    k1, k2 = sp.symbols("k1 k2")
    B = k1 / (k2 - k1) * (sp.exp(-4 * k1) - sp.exp(-4 * k2))
    at = {k1: 0.7, k2: 0.3}
    C = np.array([[0.05 ** 2, 0.4 * 0.05 * 0.04], [0.4 * 0.05 * 0.04, 0.04 ** 2]])
    g = np.array([float(sp.diff(B, k).subs(at)) for k in (k1, k2)])
    H = np.array([[float(sp.diff(B, k, l).subs(at)) for l in (k1, k2)] for k in (k1, k2)])
    exact = float(B.subs(at)), math.sqrt(g @ C @ g), 0.5 * (H * C).sum()
    assert (q.value, q.std, q.bias) == pytest.approx(exact, rel=2e-5)
    assert [round(v, 4) for v in exact] == [round(v, 4) for v in (q.value, q.std, q.bias)]


def test_a_right_hand_side_that_depends_on_the_time(page):
    """y'' + 2ζω y' + ω² y = cos t, the time being the third unknown and ω uncertain: value and standard deviation at t = 10."""
    mpmath = pytest.importorskip("mpmath")

    def exact(w, z=mpmath.mpf("0.1"), t=10):
        """The forced solution a cos t + b sin t, and the free one, from y(0) = 1, y'(0) = 0."""
        d = (w ** 2 - 1) ** 2 + (2 * z * w) ** 2
        a, b, wd = (w ** 2 - 1) / d, 2 * z * w / d, w * mpmath.sqrt(1 - z ** 2)
        free = (1 - a) * mpmath.cos(wd * t) + (z * w * (1 - a) - b) / wd * mpmath.sin(wd * t)
        return a * mpmath.cos(t) + b * mpmath.sin(t) + mpmath.exp(-z * w * t) * free

    w = ec.Model(order=2).input(2.0, std=0.05, bias=0.0)
    y = page[0]["rk4"](lambda y: np.array([y[1], np.cos(y[2]) - 0.2 * w * y[1] - w * w * y[0], 1.0]), np.array([1.0, 0.0, 0.0]),
                       0.02, 500)[-1][0]
    with mpmath.workdps(30):
        z = mpmath.mpf(1) / 10
        value, slope, second = (float(mpmath.diff(lambda v: exact(v, z), 2, n)) for n in (0, 1, 2))
    assert y.value == pytest.approx(value, rel=1e-5) and y.std == pytest.approx(0.05 * abs(slope), rel=1e-4)
    assert y.bias == pytest.approx(0.05 ** 2 / 2 * second, rel=1e-3)
