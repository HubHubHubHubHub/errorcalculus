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


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run(PAGE)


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
    assert page[1] == 18


def test_the_solver_with_scipy(exact):
    pytest.importorskip("scipy")
    ns, checked = run(PAGE, "py", run(PAGE)[0])              # a namespace of its own: the block replaces the solver
    assert checked == 1
    value, sharp = exact[:2]
    np.testing.assert_allclose(ns["solution"](P0), value, rtol=1e-8)
    np.testing.assert_allclose(ns["jacobian"](P0) * STD, sharp, rtol=1e-7, atol=1e-7)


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
    path = page[0]["path"]
    assert max(range(25), key=lambda i: path[i].std) in (11, 12, 13) and round(std[-1]) == STD[1]
    assert "a maximum near 6 h" in t and "then settles at 50, that of the capacity" in t
    # twice the errors: Γ and A are multiplied by 4
    m = ec.Model(order=2)
    q = [m.input(p, std=2 * s, bias=0.0) for p, s in zip(P0, STD)]
    assert page[0]["at_six"](*q).bias == pytest.approx(4 * page[0]["path"][12].bias, rel=1e-12)
    assert "four times larger for errors twice as large" in t
    # the gap with the simulation
    calculus, simulated = (page[0]["check"].results[k] for k in ("calculus", "monte_carlo"))
    gap = abs(simulated.bias - calculus.bias)
    assert round(100 * gap / abs(calculus.bias)) == 2 and "The two agree to 2 % on the bias" in t
    assert round(gap / simulated.bias_stderr) == 5 and "five times the statistical error" in t


def test_the_discretisation_error(page, exact):
    ns, t = page[0], text(PAGE)
    q = ns["population"](ns["r"], ns["K"], ns["N0"], h=2.0, steps=6)[3]
    gap = abs(q.value - exact[0][2])
    assert f"the value is wrong by {gap:.1f}: less than the standard deviation, but twice the bias" in t
    assert gap < q.std and round(gap / abs(q.bias)) == 2
    assert abs(q.std / np.linalg.norm(exact[1][2]) - 1) < 0.0115 and "the standard deviation is right to 1 %" in t
    errors = [ns["population"](*P0, h=12 / n, steps=n)[n // 2] - exact[0][2] for n in (24, 48, 96, 192)]
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    assert all(13 < v < 17 for v in ratios) and ratios[-1] == pytest.approx(16, abs=0.6)
    assert "divided by about 16, and 16/15 of the difference estimates it" in t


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
