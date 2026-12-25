"""The fit of data that are quantities: the section of *From a fit to a result* against simulations of its own (NumPy only), and
the refusals met on the way, whose advice is run. The other texts: the summary, the refusal of ``bias=`` at order 1, the first
lines of the README, the API reference."""

import contextlib
import io
import re
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pytest
from _pages import run, text

import errorcalculus as ec

ROOT = Path(__file__).resolve().parents[1]
T = np.arange(0.0, 50.0, 10.0)
READ = np.array([6.02, 3.61, 2.25, 1.32, 0.83])                            # the readings of the page
LINE = "ec.linalg.solve(A.T @ A, A.T @ y) with A = ec.array([[q, 1.0] for q in x])"


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run("from-a-fit.md", stated=PROSE)[0]


# the comments of the page that hold a digit and are not outputs
PROSE = {"Σ C ∂²f; ∂²f/∂a² = 0", "u = 1"}


def message(call, error=ec.UnsupportedOperationError):
    with pytest.raises(error) as caught:
        call()
    return str(caught.value)


def line(x, y, w):
    """Slope and intercept of the weighted least squares, by the means, one line per row."""
    S = np.sum(w, axis=-1, keepdims=True)
    dx, dy = x - np.sum(w * x, axis=-1, keepdims=True) / S, y - np.sum(w * y, axis=-1, keepdims=True) / S
    slope = np.sum(w * dx * dy, axis=-1) / np.sum(w * dx * dx, axis=-1)
    return slope, (np.sum(w * y, axis=-1) - slope * np.sum(w * x, axis=-1)) / S[..., 0]


def simulate(reading=0.02, time=0.0, clock=0.0, gain=0.0, n=400_000, sign=1):
    """The two parameters of ln U = start + slope t, for n sets of readings, with the weights of the page."""
    e = sign * np.random.default_rng(48).standard_normal((n, 12))
    U = (READ + reading * e[:, :5]) * (1 + gain * e[:, 10:11])
    return line((T + time * e[:, 5:10]) * (1 + clock * e[:, 11:]), np.log(U), np.broadcast_to(READ**2, (n, 5)))


# --- the section of the page --------------------------------------------------------------------------------------------
def test_independent_errors_on_y(page):
    slope, start = simulate()
    first = page["independent"]
    assert first.std == pytest.approx(np.std(-1 / slope), rel=0.005) and first.std == pytest.approx(0.122, abs=5e-4)
    q = ec.Model(order=1).input_array(READ, std=0.02)
    s, b = ec.Model(order=1).fitted(*np.polyfit(T, ec.log(q).values, 1, w=1 / ec.log(q).std, cov="unscaled"))
    assert (s.std, b.std) == (pytest.approx(slope.std(), rel=0.005), pytest.approx(start.std(), rel=0.005))


def test_errors_on_the_abscissae_and_an_error_common_to_them(page):
    slope, start = simulate(time=0.3, clock=0.01)
    assert page["tau"].std == pytest.approx(np.std(-1 / slope), rel=0.005)
    assert page["slope"].std == pytest.approx(slope.std(), rel=0.005)
    assert page["start"].std == pytest.approx(start.std(), rel=0.005)
    assert 3.1 < page["tau"].std / page["independent"].std < 3.3 and "more than three times" in text("from-a-fit.md")
    share = ec.contributions(page["tau"])
    assert share["clock"] / page["tau"].gamma == pytest.approx((0.01 * page["tau"].value) ** 2 / page["tau"].gamma, rel=1e-9)


def test_a_common_error_left_in_the_first_way():
    """The two numbers of the page, for a gain known to 5 %: the slope does not depend on it, the intercept takes it whole."""
    assert ("the standard deviation of the slope comes out more than five times that of the right fit, and that of the intercept 22 % too "
            "small") in text("from-a-fit.md")
    m = ec.Model(order=1)
    y = ec.log(m.input_array(READ, std=0.02) * m.input(1.0, std=0.05))
    wrong = m.fitted(*np.polyfit(T, y.values, 1, w=1 / y.std, cov="unscaled"))
    slope, start = simulate(gain=0.05)
    assert 5.3 < wrong[0].std / slope.std() < 5.6
    assert wrong[1].std / start.std() == pytest.approx(0.78, abs=0.005)


def test_the_bias_at_the_second_order():
    """Opposite draws: the mean of the slopes moves by the bias that a model of order 2 gives; the errors of the abscissae
    alone flatten the line."""
    for time, clock in ((0.3, 0.01), (0.3, 0.0)):
        reading = 0.02 if clock else 1e-9
        m = ec.Model(order=2)
        y = ec.log(m.input_array(READ, std=reading, bias=0.0, name="U")) * READ
        x = m.input_array(T, std=time, bias=0.0, name="t") * m.input(1.0, std=clock, bias=0.0, name="clock")
        A = ec.array([[q, 1.0] for q in x]) * READ[:, None]
        slope = ec.linalg.solve(A.T @ A, A.T @ y)[0]
        pairs = sum(simulate(reading, time, clock, sign=s)[0] for s in (1, -1)) / 2
        assert abs(pairs.mean() - slope.value - slope.bias) < 4 * pairs.std() / len(pairs) ** 0.5 < abs(slope.bias) / 4
    assert slope.value < 0 < slope.bias


def test_a_curve_through_wrap():
    """The expression of the page for a model that is not a line, with curve_fit inside: y = a·exp(−x/τ), errors on both."""
    optimize = pytest.importorskip("scipy.optimize")
    assert "ec.wrap(fit, array_input=True, n_outputs=k)(np.concatenate([x, y]))" in text("from-a-fit.md")

    def fit(v):
        return optimize.curve_fit(lambda t, a, k: a * np.exp(-k * t), v[:5], v[5:], p0=[6.0, 0.05])[0]

    m = ec.Model(order=1)
    x, y = m.input_array(T, std=0.3, name="t"), m.input_array(READ, std=0.02, name="U")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.NumericalDerivativeWarning)
        got = ec.wrap(fit, array_input=True, n_outputs=2)(np.concatenate([x, y]))
    e = np.random.default_rng(5).standard_normal((100_000, 10))
    t, u, a, k = T + 0.3 * e[:, :5], READ + 0.02 * e[:, 5:], np.full(100_000, 6.0), np.full(100_000, 0.05)
    for _ in range(25):                                                       # Gauss–Newton, 2 × 2 by hand
        E = np.exp(-k[:, None] * t)
        r, d = u - a[:, None] * E, -a[:, None] * t * E
        A, B, D, p, q = (np.sum(z, axis=1) for z in (E * E, E * d, d * d, E * r, d * r))
        a, k = a + (D * p - B * q) / (A * D - B * B), k + (A * q - B * p) / (A * D - B * B)
    assert [g.std for g in got] == pytest.approx([a.std(), k.std()], rel=0.01)


def test_the_bias_of_a_curve_through_wrap(page):
    """The step that the page advises, at order 2, on its first example: the bias is that of a Gauss-Newton iterated until it no longer moves; with
    the default step it is not."""
    optimize = pytest.importorskip("scipy.optimize")
    said = text("from-a-fit.md")
    assert "`step=np.concatenate([x.std, y.std])`" in said and "`step=y.std`" in said
    t = np.arange(8.0)
    read = np.array([10.31, 5.81, 4.02, 2.05, 1.62, 0.93, 0.20, 0.61])

    def fit(y):
        return optimize.curve_fit(lambda t, a, k: a * np.exp(-k * t), t, y, p0=[10, 0.5])[0]

    y = ec.Model(order=2).input_array(read, std=0.5, bias=0.0)
    a, k = fit(read)
    e = np.exp(-k * t)
    J = np.stack([e, -a * t * e], axis=1)
    C = np.linalg.inv(J.T @ J) * 0.25

    def newton(y):
        p = np.array([a, k])
        for _ in range(60):
            e = np.exp(-p[1] * t)
            J = np.stack([e, -p[0] * t * e], axis=1)
            p = p + np.linalg.lstsq(J, y - p[0] * e, rcond=None)[0]
        return p

    exact = [q.bias for q in ec.wrap(newton, array_input=True, n_outputs=2)(y)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.NumericalDerivativeWarning)
        advised = ec.wrap(fit, array_input=True, n_outputs=2, step=y.std)(y)
        default = ec.wrap(fit, array_input=True, n_outputs=2)(y)
    assert [q.bias for q in advised] == pytest.approx(exact, rel=0.05)
    assert [q.std for q in advised] == pytest.approx(np.sqrt(np.diag(C)), rel=0.1)
    assert abs(default[0].bias / exact[0] - 1) > 1
    with warnings.catch_warnings():                                                      # the fit at the top of the page needs no step
        warnings.simplefilter("error")
        assert [q.bias for q in ec.wrap(page["fit"], array_input=True, n_outputs=2)(y)] == pytest.approx(exact, rel=0.01)


# --- many sources of error ----------------------------------------------------------------------------------------------
def test_sigma_points_with_many_sources():
    """500 readings at 2.5 to 5 %: each point moves one of them by √500 = 22 standard deviations, out of the domain of log."""
    x = ec.Model(order=1).input_array(np.linspace(1.0, 2.0, 500), std=0.05)

    def f(x):
        return np.mean(np.log(x), axis=0) if isinstance(x, np.ndarray) else ec.log(x).mean()

    said = message(lambda: ec.compare_methods(f, [x], n_samples=4000, seed=1), ec.NonFiniteError)
    assert "sigma_points" in said and "leave out \"sigma_points\"" in said and "22 standard deviations" in said and "500 sources" in said
    ok = ec.compare_methods(f, [x], methods=("calculus", "monte_carlo"), n_samples=4000, seed=1)
    assert ok["monte_carlo"].variance == pytest.approx(ok["calculus"].variance, rel=0.15)


def test_the_note_on_many_sources():
    """Present from 10 sources on; below, the notes are those of 0.7."""
    def f(x):
        return (x * x).sum(axis=0) if isinstance(x, np.ndarray) else (x * x).sum()

    for k, there in ((9, False), (10, True), (100, True)):
        x = ec.Model(order=1).input_array(np.full(k, 2.0), std=0.05)
        notes = " ".join(ec.compare.sigma_points(f, [x]).notes)
        assert ("standard deviations" in notes) is there, k
    assert "with 100 sources, each point is 10 standard deviations away" in notes
    # the scale counts, and the complex outputs have the note and the advice too
    assert "is 5 standard deviations away" in " ".join(ec.compare.sigma_points(f, [x], scale=0.25).notes)
    assert not any("standard deviations" in n for n in ec.compare.sigma_points(f, [x], scale=0.05).notes)
    assert any("is 10 standard deviations away" in n for n in ec.compare.sigma_points(f, [x], complex_output=True).notes)
    said = message(lambda: ec.compare.sigma_points(lambda x: np.log(x - 1.8).sum(axis=0), [x], complex_output=True), ec.NonFiniteError)
    assert "with 100 sources, each point moves one of them by 10 standard deviations; leave out" in said


def test_a_comparison_is_read_by_the_name_of_the_method():
    """``results["monte_carlo"]``, as the README, the help and two pages write it."""
    x = ec.Model(order=1).input(2.0, std=0.1)
    results = ec.compare_methods(lambda x: x * x, [x], methods=("monte_carlo", "calculus"), n_samples=4000, seed=1)
    assert results["monte_carlo"] is results.results["monte_carlo"] and results["monte_carlo"].interval(0.95).level == 0.95
    assert list(results) == ["monte_carlo", "calculus"] and "calculus" in results and "taylor2" not in results
    assert len(results) == 2 and dict(results) == dict(results.results) and list(results.keys()) == list(results)
    for name in ("taylor2", 0):
        with pytest.raises(KeyError, match="has the methods monte_carlo, calculus"):
            results[name]
    assert 'results["monte_carlo"].interval(0.95)' in (ROOT / "README.md").read_text(encoding="utf-8")


# --- the refusals -------------------------------------------------------------------------------------------------------
@pytest.fixture
def data():
    m = ec.Model(order=1)
    x = m.input_array(np.arange(1.0, 7.0), std=0.05, name="x")
    y = m.input_array([3.1, 4.9, 7.05, 8.97, 11.02, 12.94], std=0.1, name="y")
    return m, x, y


def expected(errors_of_x):
    """The standard deviations of the line, from the simulation of its formula."""
    e = np.random.default_rng(6).standard_normal((400_000, 12))
    x = np.arange(1.0, 7.0) + 0.05 * errors_of_x * e[:, :6]
    y = np.array([3.1, 4.9, 7.05, 8.97, 11.02, 12.94]) + 0.1 * e[:, 6:]
    return [pytest.approx(v.std(), rel=0.01) for v in line(x, y, np.ones((1, 6)))]


def test_curve_fit_on_ordinates_that_are_quantities(data):
    curve_fit = pytest.importorskip("scipy.optimize").curve_fit
    m, x, a = data

    def f(x, slope, start):
        return slope * x + start

    said = message(lambda: curve_fit(f, x.values, a))
    advice = "m.fitted(*curve_fit(f, x, a.values, sigma=a.std, absolute_sigma=True))"
    assert f"to fit a curve to a, whose errors are independent, write {advice}" in said and "'From a fit to a result'" in said
    got = eval(advice, {"m": m, "curve_fit": curve_fit, "f": f, "x": x.values, "a": a})
    assert [q.std for q in got] == expected(False)


def test_abscissae_that_are_quantities(data):
    optimize = pytest.importorskip("scipy.optimize")
    m, x, y = data
    for call in (lambda: optimize.curve_fit(lambda x, a, b: a * x + b, x, y.values),
                 lambda: optimize.least_squares(lambda p: p[0] * x + p[1] - y.values, [1.0, 1.0])):
        said = message(call)
        assert "the NumPy function atleast_1d is not supported" in said and "curve_fit" in said and LINE in said
        assert "a.ravel()[f(np.arange(a.size).reshape(a.shape))]" in said                   # for who wrote np.atleast_1d
    solve, matrix = LINE.split(" with A = ")
    A = eval(matrix, {"ec": ec, "x": x})
    assert eval(solve, {"ec": ec, "A": A, "y": y}).std.tolist() == expected(True)


def test_polyfit_on_quantities(data):
    m, x, a = data
    advice = "m.fitted(*np.polyfit(x, a.values, 1, w=1 / a.std, cov='unscaled'))"
    for call in (lambda: np.polyfit(x.values, a, 1), lambda: np.polyfit(x, a.values, 1)):
        said = message(call)
        assert advice in said and LINE in said and "'From a fit to a result'" in said and "ec.wrap" not in said
    got = eval(advice, {"m": m, "np": np, "x": x.values, "a": a})
    assert [q.std for q in got] == expected(False)


@pytest.mark.parametrize("declare", [lambda m: m.input(2.0, std=0.1, bias=0.0), lambda m: m.input_array([2.0], std=0.1, bias=0.0),
                                     lambda m: m.input("2.0(1)", bias=0.01),
                                     lambda m: m.correlated([1.0, 2.0], cov=np.eye(2), bias=[0.0, 0.0]),
                                     lambda m: m.complex_input(1j, std=0.1, pseudo_variance=0.0, bias=0.0),
                                     lambda m: m.complex_input_array([1j], std=0.1, pseudo_variance=0.0, bias=0.0)])
def test_a_bias_at_the_first_order_says_what_to_write(declare):
    """Still refused, whatever its value; the message gives the two ways out."""
    m = ec.Model(order=1)
    assert message(lambda: declare(m), ec.FirstOrderError) == (
        "a first-order model does not propagate biases: leave out bias= if it is 0, or declare the model with order=2")
    assert m.inputs == () and m.input(2.0, std=0.1).std == 0.1 and declare(ec.Model(order=2)) is not None


# --- the summary --------------------------------------------------------------------------------------------------------
def test_the_summary_says_the_computation_and_not_mean():
    m = ec.Model(order=2)
    q = m.input(2.0, std=0.5, bias=0.0, name="side") ** 2
    assert str(q.summary()) == "4.0 ± 2.0 [bias 0.25, value + bias = 4.25]"
    z = ec.complex_quantity(q, m.input(1.0, std=0.1, bias=0.0)).summary()
    assert str(z).endswith(" [bias (0.25+0j), value + bias = (4.25+1j)]")
    assert (q.summary().mean_value, z.mean_value) == (4.25, 4.25 + 1j)


# --- the last refusals and limits ----------------------------------------------------------------------------------------
def test_a_simulated_complex_output_has_no_interval_and_the_advice_works():
    x = ec.Model(order=1).input(1.0, std=0.1)
    kw = dict(methods=("monte_carlo",), n_samples=4000, seed=5)
    z = ec.compare_methods(lambda x: np.exp(1j * x), [x], complex_output=True, **kw)["monte_carlo"]
    said = message(lambda: z.interval(0.95))
    assert "not for a complex output" in said and "lambda x: f(x).real" in said
    part = ec.compare_methods(lambda x: np.exp(1j * x).real, [x], **kw)["monte_carlo"].interval(0.95)
    assert part.low < np.cos(1.0) < part.high


def test_the_memory_of_an_array_is_the_one_written():
    page_ = text("getting-started.md")
    assert "8 n² bytes" in page_ and "8 MB for 1000 values, 800 MB for 10 000" in page_
    n = 600
    tracemalloc.start()
    try:
        a = ec.Model(order=1).input_array(np.linspace(1, 3, n), std=0.1)
        kept = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert 8 * n**2 <= kept < 12 * n**2
    blocks = [np.exp(ec.Model(order=1).input_array(v, std=0.1)).std for v in np.split(np.linspace(1, 3, n), 6)]
    assert np.array_equal(np.exp(a).std, np.concatenate(blocks))


# --- the README and the API reference -----------------------------------------------------------------------------------
def test_the_readme_begins_with_uncertainty_propagation():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    body = readme.split("\n", 1)[1]
    assert "uncertainty propagation" in body.split(".")[0].lower()
    before = body[:min(body.index(w) for w in ("Γ", "Bouleau", "Dirichlet", "sharp"))]
    for word in ("standard deviation", "correlat", "bias", "```python"):
        assert word in before, word
    out = io.StringIO()
    with contextlib.redirect_stdout(out):                                     # (10 + h)²: 20·0.5 and 0.5², by hand
        exec(re.search(r"```python\n(.*?)```", readme, re.S)[1], {})
    printed = out.getvalue().splitlines()
    assert printed == ["100 ± 10 [bias 0.2]", "100.0 10.0 0.25"] and all(f"# {line}\n" in readme for line in printed)


def test_the_api_reference_describes_the_present_version():
    """What a former version did belongs to the changelog."""
    api = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    pages = {"api.md": api, "linalg": ec.linalg.__doc__}
    for name, said in pages.items():
        found = re.findall(r"as in 0\.\d|of 0\.\d\.\d|\bnow keep|this public correction|historical|as\s+before|\boriginal (?:arithmetic|evaluation)", said)
        assert not found, (name, found)
