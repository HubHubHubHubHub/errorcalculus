"""The page *From a fit to a result*: every block runs and prints what it says (those of SciPy and lmfit when they are
installed); its bias, and the direction of the correction, against a simulation of its own and the other parametrisation."""

import ast
import contextlib
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from test_s46_docs import _agree

import errorcalculus as ec

PAGE = (Path(__file__).resolve().parents[1] / "docs" / "from-a-fit.md").read_text(encoding="utf-8")


def run(language, ns):
    """Runs the blocks of a language; returns the number of printed values, each equal to its comment."""
    checked = 0
    for block in re.findall(rf"```{language}\n(.*?)```", PAGE, re.S):
        for node in ast.parse(block).body:
            line = block.splitlines()[node.end_lineno - 1]
            comment = line.encode()[node.end_col_offset:].decode().strip().lstrip("#").strip()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(ast.Module([node], []), "from-a-fit.md", "exec"), ns)
            if out.getvalue() and comment:
                assert _agree(out.getvalue(), comment), (line, out.getvalue())
                checked += 1
            elif out.getvalue():
                assert out.getvalue().strip() in PAGE
    return checked


@pytest.fixture(scope="module")
def page():
    ns = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run("python", ns) == 15
    return ns


@pytest.mark.parity
def test_the_blocks_of_scipy_and_lmfit(page):
    pytest.importorskip("scipy")
    pytest.importorskip("lmfit")
    assert run("py", dict(page)) == 2


def test_the_words_of_the_page(page):
    h = page["half_life"]
    assert 550 < (h.std / h.bias) ** 2 < 650 and round(100 * h.bias / h.std) == 4
    assert 1.9 < page["without"].bias / h.bias < 2.1
    assert h.summary().assumed_zero_bias == () and page["without"].summary().assumed_zero_bias
    s = h.summary()
    assert s.mean_value == pytest.approx(h.value + h.bias, rel=1e-14)       # not the correction of the page


def test_the_bias_does_not_depend_on_the_parametrisation(page):
    """Fitted with (a, T) as parameters, T = ln 2 / k, the bias of the estimate of T is the one that errorcalculus finds
    from (a, k): the derivatives of the model with respect to (a, T) by SymPy, and the formula entry by entry."""
    sp = pytest.importorskip("sympy")
    a, T, t = sp.symbols("a T t", positive=True)
    f, p = a * sp.exp(-sp.log(2) * t / T), (a, T)
    at = {a: page["popt"][0], T: page["half_life"].value}
    J = np.array([[float(sp.diff(f, u).subs(at).subs(t, s)) for u in p] for s in range(8)])
    H = np.array([[[float(sp.diff(f, u, v).subs(at).subs(t, s)) for v in p] for u in p] for s in range(8)])
    C = np.linalg.inv(J.T @ J) * 0.25
    b = -0.5 * np.linalg.solve(J.T @ J, J.T @ np.array([np.trace(C @ h) for h in H]))
    assert b[1] == pytest.approx(page["half_life"].bias, rel=1e-9)
    assert C[1, 1] == pytest.approx(page["half_life"].gamma, rel=1e-9)


def simulate(truth, sigma, draws, seed=47):
    """Gauss–Newton on (a, k) for many series, written apart from the page (2 × 2 normal equations by hand)."""
    t = np.arange(8.0)
    y = truth[0] * np.exp(-truth[1] * t) + sigma * np.random.default_rng(seed).standard_normal((draws, 8))
    a, k = np.full(draws, truth[0]), np.full(draws, truth[1])
    for _ in range(25):
        e = np.exp(-np.outer(k, t))
        r, d = y - a[:, None] * e, -a[:, None] * t * e
        A, B, D = np.sum(e * e, 1), np.sum(e * d, 1), np.sum(d * d, 1)
        u, v = np.sum(e * r, 1), np.sum(d * r, 1)
        det = A * D - B * B
        da, dk = (D * u - B * v) / det, (A * v - B * u) / det
        a, k = a + da, k + dk
    assert np.max(np.abs(dk)) < 1e-6
    e = np.exp(-np.outer(k, t))
    d = -a[:, None] * t * e
    A, B, D = np.sum(e * e, 1), np.sum(e * d, 1), np.sum(d * d, 1)
    det = A * D - B * B
    caa, cak, ckk = sigma**2 * D / det, -sigma**2 * B / det, sigma**2 * A / det
    m = -2 * cak[:, None] * t * e + ckk[:, None] * a[:, None] * t**2 * e
    u, v = np.sum(e * m, 1), np.sum(d * m, 1)
    ba, bk = -0.5 * (D * u - B * v) / det, -0.5 * (A * v - B * u) / det
    return (a, k), (caa, cak, ckk), (ba, bk)


def test_the_estimates_and_the_correction_against_200_000_fits(page):
    """The mean of the errors of the estimates is ``bias``; the value minus the bias is nearer to the truth on average, the
    value plus the bias is farther. Half the noise of the page, so that the terms of order 4 are below the dispersion."""
    truth, sigma, n = page["popt"], 0.25, 200_000
    (a, k), (caa, cak, ckk), (ba, bk) = simulate(truth, sigma, n)
    C = page["pcov"] / 4
    b = page["estimate_bias"](truth, C, sigma)
    for estimates, true, variance, bias in ((a, truth[0], C[0, 0], b[0]), (k, truth[1], C[1, 1], b[1])):
        assert abs(estimates.mean() - true - bias) < 4 * (variance / n) ** 0.5
        assert estimates.var() == pytest.approx(variance, rel=0.03)
    q = ec.log(2.0) / ec.Model(order=2).fitted(truth, C, bias=b)[1]
    T, T0, error = np.log(2) / k, np.log(2) / truth[1], q.std / n**0.5
    assert q.bias > 8 * error                                     # the simulation can see it
    assert abs(T.mean() - T0 - q.bias) < 4 * error
    bias = -np.log(2) / k**2 * bk + np.log(2) / k**3 * ckk          # the bias computed at each estimate, as a user does
    i = 7
    own = ec.Model(order=2).fitted([a[i], k[i]], [[caa[i], cak[i]], [cak[i], ckk[i]]], bias=[ba[i], bk[i]])
    assert (ec.log(2.0) / own[1]).bias == pytest.approx(bias[i], rel=1e-9)
    assert abs((T - bias).mean() - T0) < 4 * error < abs((T + bias).mean() - T0)


def test_the_bias_of_the_estimates_by_sensitivities(page):
    """The formula of the page for any model: gradient and Hessian of the model at each point."""
    d = [ec.sensitivities(lambda a, k: a * ec.exp(-k * s), at=page["popt"], hessian=True) for s in page["t"]]
    J, m = np.array([g for g, _ in d]) / 0.5, np.array([np.sum(page["pcov"] * h) for _, h in d]) / 0.5
    np.testing.assert_allclose(-0.5 * np.linalg.pinv(J) @ m, page["b"], rtol=1e-9)


@pytest.mark.parametrize("noise", ["constant", "proportional"])
def test_three_readings_per_point(noise):
    """20 000 straight lines through 12 points, three readings each: how often the slope is within the standard deviation
    announced (0.683 is right), with the deviation of each point, and with the two recipes of the page."""
    rng, x = np.random.default_rng(3), np.linspace(0, 10, 12)
    line, X = 2 * x + 1, np.stack([x, np.ones(12)], axis=1)
    y = line + 0.1 * (line if noise == "proportional" else 1) * rng.standard_normal((20_000, 3, 12))
    each, y = y.var(axis=1, ddof=1), y.mean(axis=1)

    def straight(shape):
        """The fit with σᵢ = q·shape/√3, q² the mean of (sᵢ/shape)²; the curve, the coverage and the bias of the slope."""
        w = 3 / (np.mean(each / shape**2, axis=1, keepdims=True) * shape**2)
        C = np.linalg.inv(np.einsum("pi,pj,np->nij", X, X, w))
        p = np.einsum("nij,pj,np->ni", C, X, w * y)
        errors, std = p[:, 0] - 2, np.sqrt(C[:, 0, 0])
        return p @ X.T, np.mean(np.abs(errors) < std), errors.mean() / errors.std()

    assert straight(np.sqrt(each))[1] < 0.36
    curve, cover, bias = straight(np.ones(12))
    if noise == "proportional":
        assert cover < 0.65                                      # a common s
        assert straight(y)[1] < 0.65 and straight(y)[2] < -0.25   # weights computed from the readings
        curve, *_ = straight(curve)
        curve, cover, bias = straight(curve)
    assert 0.66 < cover < 0.69 and abs(bias) < 0.03


@pytest.mark.parametrize("noise,weights", [("proportional", "equal"), ("proportional", "f"), ("counts", "equal"), ("counts", "f"),
                                           ("counts", "√f")])
def test_a_noise_that_grows_with_the_signal(noise, weights):
    """The decay of the page read every hour until 9 h, no σ given: Student's interval at 95 % for k holds the true value too
    seldom with equal weights, or with the wrong law, and as announced with the right one, taken from the fitted curve."""
    t, n = np.arange(10.0), 8_000
    curve = 10 * np.exp(-0.5 * t)
    rng = np.random.default_rng(6)
    y = curve + 0.1 * (np.sqrt(curve) if noise == "counts" else curve) * rng.standard_normal((n, 10))
    p = np.tile([10.0, 0.5], (n, 1))

    def fit(p, w):
        for _ in range(12):
            e = np.exp(-p[:, 1:] * t)
            J = np.stack([e, -p[:, :1] * t * e], axis=-1) * w[..., None]
            r = (y - p[:, :1] * e) * w
            C = np.linalg.inv(np.einsum("nti,ntj->nij", J, J))
            p = p + np.clip(np.einsum("nij,ntj,nt->ni", C, J, r), [-3, -0.2], [3, 0.2])
        return p, C[:, 1, 1] * np.sum(r**2, axis=1) / 8

    p, variance = fit(p, np.ones((n, 10)))
    if weights != "equal":
        for _ in range(2):
            p, variance = fit(p, (np.exp(p[:, 1:] * t) / p[:, :1]) ** (0.5 if weights == "√f" else 1))
    if (noise, weights) == ("proportional", "f"):
        assert abs(p[:, 0].mean() - 10) < 0.04 < 10 - fit(p, 1 / y)[0][:, 0].mean()       # weights from the readings
    cover = np.mean(np.abs(p[:, 1] - 0.5) < 2.306 * np.sqrt(variance))           # t at 0.975, 8 degrees of freedom
    if (noise, weights) in (("proportional", "f"), ("counts", "√f")):
        assert 0.94 < cover < 0.96
    else:
        assert cover < {"equal": 0.87, "f": 0.93}[weights]


@pytest.mark.parametrize("noise", [0.05, 0.10])
def test_equal_weights_on_a_noise_proportional_to_the_signal(noise):
    """The three rates of the page (4, 8 and 16 readings), for the half-life, with Student's factor; fits by Gauss–Newton."""
    assert "in 94 % of the cases with 4 readings, but in about 75 % with 8 and 48 % with 16" in " ".join(PAGE.split())
    for n, factor, rate in ((4, 4.303, 0.94), (8, 2.447, 0.755), (16, 2.145, 0.48)):
        t, a, k = np.arange(float(n)), np.full(20_000, 10.0), np.full(20_000, 0.5)
        y = 10 * np.exp(-0.5 * t) * (1 + noise * np.random.default_rng(8).standard_normal((20_000, n)))
        for _ in range(30):
            e = np.exp(-k[:, None] * t)
            J = np.stack([e, -a[:, None] * t * e], axis=-1)
            r = y - a[:, None] * e
            C = np.linalg.inv(np.einsum("nti,ntj->nij", J, J))
            step = np.einsum("nij,ntj,nt->ni", C, J, r)
            a, k = a + np.clip(step[:, 0], -2, 2), k + np.clip(step[:, 1], -0.1, 0.1)
        assert np.max(np.abs(step)) < 1e-9
        std = np.log(2) / k**2 * np.sqrt(C[:, 1, 1] * np.sum(r**2, axis=1) / (n - 2))
        assert np.mean(np.abs(np.log(2) / k - np.log(2) / 0.5) < factor * std) == pytest.approx(rate, abs=0.01)


def test_a_common_deviation_from_few_readings():
    """Straight lines, 3 points, 2 readings: the interval at 95 % needs Student's t with n(r - 1) = 3 degrees of freedom."""
    y = np.random.default_rng(4).standard_normal((40_000, 2, 3))
    s = np.sqrt(y.var(axis=1, ddof=1).mean(axis=1) / 2)
    G = np.array([-0.5, 0.0, 0.5])
    errors, std = np.abs(y.mean(axis=1) @ G), s * np.linalg.norm(G)
    assert np.mean(errors < 1.96 * std) < 0.87
    assert np.mean(errors < 3.182 * std) == pytest.approx(0.95, abs=0.005)


def test_what_passes_unseen():
    """The cases that the page lists as undetected: if one of them is refused one day, the page is to be changed."""
    x, ratios = np.arange(2000.0, 2025.0), []
    for sigma in np.logspace(-1, 1, 100):
        C = np.linalg.inv(np.vander(x, 2).T @ np.vander(x, 2)) * sigma**2
        try:                                                                              # five digits
            slope, b = ec.Model(order=1).fitted([0.0, 0.0], [[float(f"{v:.4e}") for v in row] for row in C])
            ratios.append((2012 * slope + b).std / (sigma / 5))
        except ec.CovarianceError:
            pass
    assert 50 < len(ratios) < 80 and min(ratios) < 0.5 and max(ratios) > 2
    C = np.array([[0.04, 0.001], [0.001, 0.0025]])
    for wrong in (np.sqrt(C), np.diag(np.sqrt(np.diag(C))), [[0.04, 0.0], [0.0, 0.0]]):
        assert len(ec.Model(order=1).fitted([1.0, 2.0], wrong)) == 2


def test_curve_fit_with_bounds_and_a_very_small_parameter():
    """A lifetime of 2 ns in seconds: with bounds, SciPy 1.17 steps by 1.5e-8 to differentiate, and the matrix is wrong; the
    two remedies of the page. (The wrong matrix is SciPy's: only the remedies are asserted.)"""
    curve_fit = pytest.importorskip("scipy.optimize").curve_fit

    def f(t, a, tau, c):
        return a * np.exp(-t / tau) + c

    def jac(t, a, tau, c):
        e = np.exp(-t / tau)
        return np.stack([e, a * t / tau**2 * e, np.ones_like(t)], axis=1)

    t = np.linspace(0, 12, 40)
    y = f(t, 1e4, 2.0, 50.0)
    s = np.sqrt(y)
    y = y + s * np.random.default_rng(3).standard_normal(40)
    options = dict(sigma=s, absolute_sigma=True, bounds=(0, np.inf))
    ns = ec.Model(order=1).fitted(*curve_fit(f, t, y, [1.2e4, 2.4, 40.0], **options))
    seconds = ec.Model(order=1).fitted(*curve_fit(f, t * 1e-9, y, [1.2e4, 2.4e-9, 40.0], jac=jac, **options))
    J = jac(t, *(q.value for q in ns)) / s[:, None]
    exact = np.sqrt(np.diag(np.linalg.inv(J.T @ J)))
    np.testing.assert_allclose([q.std for q in ns], exact, rtol=1e-4)
    np.testing.assert_allclose([q.std for q in seconds], exact * [1, 1e-9, 1], rtol=1e-4)


def test_the_scaled_deviation_is_known_to_one_over_root_two_nu():
    """30 000 straight lines through 8 points, σ estimated: the dispersion of √(χ²/ν) is about 1/√(2ν) = 0.29 (0.283
    exactly), and the scaled matrix is right on average."""
    x, y = np.arange(8.0), np.random.default_rng(2).standard_normal((30_000, 8))
    p, residuals = np.polyfit(x, y.T, 1, full=True)[:2]
    s = np.sqrt(residuals / 6)
    assert s.std() == pytest.approx(1 / 12**0.5, abs=0.01)
    assert np.mean(s**2) * np.linalg.inv(np.vander(x, 2).T @ np.vander(x, 2))[0, 0] == pytest.approx(p[0].var(), rel=0.04)


def test_the_whole_fit_through_wrap(page):
    """The matrix (JᵀJ)⁻¹σ² and the formula of M. J. Box, against the derivatives of the fit itself, at the curve; not at the readings."""
    fit, popt, b = page["fit"], page["popt"], page["b"]

    def through(values):
        return ec.wrap(fit, array_input=True, n_outputs=2)(ec.Model(order=2).input_array(values, std=0.5, bias=0.0))

    at_curve, at_readings = through(page["model"](popt)), through(page["y"])
    assert [q.std for q in at_curve] == pytest.approx(np.sqrt(np.diag(page["pcov"])), rel=1e-6)
    assert [q.bias for q in at_curve] == pytest.approx(b, rel=1e-4)
    assert (round(at_curve[0].bias, 4), round(at_readings[0].bias, 4)) == (0.0053, 0.0057)


def test_the_counts_reach_the_maximum_of_the_likelihood():
    """The weights 1/f repeated, against the zero of the derivatives of Σ (n ln f − f), on Poisson counts."""
    mpmath = pytest.importorskip("mpmath")
    t = np.arange(12.0)
    n = np.random.default_rng(3).poisson(40 * np.exp(-0.4 * t) + 2).astype(float)

    def curve(q):
        return q[0] * np.exp(-q[1] * t) + 2

    q = np.array([40.0, 0.4])
    for _ in range(30):                                                         # the weights
        s = np.sqrt(curve(q))
        for _ in range(30):                                                     # Gauss–Newton, with these weights
            J = np.stack([np.exp(-q[1] * t), -q[0] * t * np.exp(-q[1] * t)], axis=1) / s[:, None]
            q = q + np.linalg.solve(J.T @ J, J.T @ ((n - curve(q)) / s))

    def slope(a, k):
        e = [mpmath.exp(-k * u) for u in t]
        r = [c / (a * w + 2) - 1 for c, w in zip(n, e)]
        return sum(x * w for x, w in zip(r, e)), sum(-x * a * u * w for x, u, w in zip(r, t, e))

    best = mpmath.findroot(slope, (32, 0.3))
    assert q == pytest.approx([float(v) for v in best], rel=1e-9)
