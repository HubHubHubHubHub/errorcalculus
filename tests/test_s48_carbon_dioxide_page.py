"""The page on carbon dioxide at Mauna Loa (docs/examples-carbon-dioxide.md): every block runs and every printed value is the one written.

Oracles, without the library: the normal equations in exact fractions and the closed form of the root (SymPy) for the date and its three
standard deviations; another simulation, with the gradient written by hand, for the rates, the factors and the correlations of the prose."""

import re
import warnings
from fractions import Fraction

import numpy as np
import pytest
from _pages import run, text

PAGE = "examples-carbon-dioxide.md"
YEAR = np.arange(1959, 2026) + 0.5                                               # a mean of a year is that of its middle
U = (YEAR - 1992.5) / 10
X = np.stack([U ** 2, U, np.ones(67)], axis=1)
P = np.linalg.solve(X.T @ X, X.T)
LAG = abs(np.subtract.outer(YEAR, YEAR))


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run(PAGE)


def test_every_printed_value_is_the_one_written(page):
    assert page[1] == 6


def test_the_data(page):
    """The sums below were computed from the file of NOAA GML created on 16 December 2026."""
    co2 = [Fraction(v) for v in re.findall(r"\d{3}\.\d\d(?=[,\]])", text(PAGE).split("co2 = np.array([")[1].split("year =")[0])]
    assert len(co2) == 67 and [float(v) for v in co2] == list(page[0]["co2"]) and list(page[0]["year"]) == list(YEAR)
    assert sum(co2) == Fraction("24203.81") and sum(i * v for i, v in enumerate(co2)) == Fraction("840621.98")


def test_the_date_and_its_three_standard_deviations(page):
    sp = pytest.importorskip("sympy")
    u = [Fraction(y - 1992, 10) for y in range(1959, 2026)]
    co2 = [Fraction(str(v)) for v in page[0]["co2"]]
    A = sp.Matrix(67, 3, lambda i, j: sp.Rational(u[i].numerator, u[i].denominator) ** (2 - j))
    y = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in co2])
    M = (A.T * A).inv() * A.T
    coef = M * y
    r = np.array([float(v) for v in y - A * coef])
    a, b, c = sp.symbols("a b c")
    root = sp.Rational(3985, 2) + 10 * (sp.sqrt(b ** 2 - 4 * a * (c - 450)) - b) / (2 * a)
    at = dict(zip((a, b, c), coef))
    g = np.array([float(sp.diff(root, v).subs(at)) for v in (a, b, c)]) @ np.array(M, dtype=float)
    s2, rho = r @ r / 64, r[1:] @ r[:-1] / (r @ r)
    for q, V in zip((page[0][k] for k in ("given", "scaled", "correlated")), (0.12 ** 2 * np.eye(67), s2 * np.eye(67), s2 * rho ** LAG)):
        assert q.value == pytest.approx(float(root.subs(at)), abs=1e-9) and q.std == pytest.approx((g @ V @ g) ** 0.5, rel=1e-9)
    t = text(PAGE)
    assert "are at least 16 and 2.5 times too small" in t and "nine years after the last mean" in t and "days" not in t
    assert round(page[0]["given"].value - YEAR[-1]) == 9 and "2034.45 is the middle of June 2034" in t
    assert 0.45 * 365 == pytest.approx(31 + 28 + 31 + 30 + 31 + 15, abs=3)                      # 15 June
    stds = [page[0][k].std for k in ("given", "scaled", "correlated")]
    assert round(stds[2] / stds[0]) == 16 and round(stds[2] / stds[1], 1) == 2.5


def test_the_signs_of_correlated_residuals(page):
    r, t = page[0]["r"], text(PAGE)
    assert np.sum(r[1:] * r[:-1] < 0) == 10 and "change 10 times; those of independent residuals would change about 33 times" in t
    z = np.random.default_rng(6).standard_normal((20_000, 67))
    z = z - (z @ P.T) @ X.T
    assert np.mean(np.sum(z[:, 1:] * z[:, :-1] < 0, axis=1)) == pytest.approx(33, abs=1.5)
    rho = np.sum(z[:, 1:] * z[:, :-1], axis=1) / np.sum(z ** 2, axis=1)
    assert np.mean(abs(rho) < 2 / 67 ** 0.5) == pytest.approx(0.95, abs=0.015)
    assert "within ± 2/√n of 0 in about 95 % of the cases, here ± 0.24. It is 0.80." in t and round(2 / 67 ** 0.5, 2) == 0.24
    assert f"{page[0]['rho']:.2f}" == "0.80" and round(page[0]["s"], 2) == 0.76


def simulate(page, rho, seed, n=100_000, sigma=None):
    """Errors of the date over its three standard deviations, errors, autocorrelations and standard deviations of the residuals."""
    curve = X @ (P @ page[0]["co2"])
    y = curve + (sigma or page[0]["s"]) * np.random.default_rng(seed).standard_normal((n, 67)) @ np.linalg.cholesky(rho ** LAG).T
    a, b, c = P @ y.T
    r = y - np.stack([a, b, c], axis=1) @ X.T
    square = np.sum(r ** 2, axis=1)
    s2, found = square / 64, np.sum(r[:, 1:] * r[:, :-1], axis=1) / square
    v = (np.sqrt(b * b - 4 * a * (c - 450)) - b) / (2 * a)                        # (date − 1992.5)/10
    w = 10 / (2 * a * v + b)[:, None] * (np.stack([v * v, v, np.ones(n)], axis=1) @ P)      # derivatives of −date by the 67 means
    products = np.stack([np.sum(w[:, k:] * w[:, :67 - k], axis=1) * (2 if k else 1) for k in range(67)], axis=1)
    correlated = np.sum(products * found[:, None] ** np.arange(67), axis=1)
    std = np.sqrt([0.12 ** 2 * products[:, 0], s2 * products[:, 0], s2 * correlated])
    error = abs(1992.5 + 10 * v - page[0]["given"].value)
    return error / std, error, found, np.sqrt(s2)


def test_the_rates_and_the_factors(page):
    t = text(PAGE)
    z, error, found, _ = simulate(page, page[0]["rho"], 7)
    rates = [100 * np.mean(k < 2) for k in z]
    assert rates == pytest.approx([int(v) for v in re.search(r"hold the true date in (\d+) %, (\d+) % and (\d+) % of the cases", t).groups()], abs=0.8)
    assert rates == pytest.approx(100 * page[0]["hits"] / 1000, abs=6)            # 1000 series: 1.6 % of standard error at most
    assert np.sqrt(np.mean(error ** 2)) == pytest.approx(page[0]["correlated"].std, rel=0.02)
    assert found.mean() == pytest.approx(0.66, abs=0.005) and "leaves 0.66 on average in the residuals" in t
    assert 100 * np.mean(found >= page[0]["rho"]) == pytest.approx(6, abs=0.6) and "such a noise leaves as much in 6 % of the cases only" in t


def test_the_noises_that_leave_the_residuals_observed(page):
    """The table of the noises: ρ, σ such that the residuals keep 0.76 ppm on average, rate of the third bar, factor and years for 95 %."""
    rows = re.findall(r"\| ρ = (0\.\d+), σ = ([\d.]+) ppm \| ([\d.]+) \| (\d+) % \| ± ([\d.]+) \| ± ([\d.]+) years \|", text(PAGE))
    assert [r[0] for r in rows] == ["0.80", "0.90", "0.95"]
    for rho, sigma, left, rate, factor, years in rows:
        z, _, found, s = simulate(page, float(rho), 8, sigma=float(sigma))
        assert s.mean() == pytest.approx(page[0]["s"], abs=0.01) and found.mean() == pytest.approx(float(left), abs=0.008)
        assert 100 * np.mean(z[2] < 2) == pytest.approx(float(rate), abs=0.8)
        assert np.quantile(z[2], 0.95) == pytest.approx(float(factor), abs=0.065)
        assert np.quantile(z[2], 0.95) * page[0]["correlated"].std == pytest.approx(float(years), abs=0.07)
    assert "at least ± 1.3 years" in text(PAGE)


def test_a_short_series_does_not_show_its_correlation():
    """15 points, noise with ρ = 0.9: what a line and a parabola leave in the residuals, and how often this passes 2/√n."""
    t, x = text(PAGE) + text("from-a-fit.md"), np.arange(15.0) - 7
    root = np.linalg.cholesky(0.9 ** abs(np.subtract.outer(x, x)))
    noise = np.random.default_rng(9).standard_normal((100_000, 15)) @ root.T
    for degree, mean, passes in ((1, 0.35, 27), (2, 0.18, 6)):
        A = np.vander(x, degree + 1)
        r = noise - noise @ np.linalg.pinv(A).T @ A.T
        rho = np.sum(r[:, 1:] * r[:, :-1], axis=1) / np.sum(r ** 2, axis=1)
        assert rho.mean() == pytest.approx(mean, abs=0.008) and 100 * np.mean(rho > 2 / 15 ** 0.5) == pytest.approx(passes, abs=0.8)
    said = "with 15 points, a noise with ρ = 0.9 leaves on average 0.35 after the fit of a line, and 0.18 after that of a parabola, below 2/√n = 0.52"
    assert t.count(said) == 2 and round(2 / 15 ** 0.5, 2) == 0.52


def test_the_covariance_given_to_curve_fit(page):
    optimize = pytest.importorskip("scipy.optimize")
    V = page[0]["s"] ** 2 * page[0]["rho"] ** LAG
    popt, pcov = optimize.curve_fit(lambda u, a, b, c: a * u ** 2 + b * u + c, U, page[0]["co2"], sigma=V, absolute_sigma=True)
    C = np.linalg.inv(X.T @ np.linalg.solve(V, X))
    np.testing.assert_allclose(pcov, C, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(popt, C @ X.T @ np.linalg.solve(V, page[0]["co2"]), rtol=1e-6)
    assert "`sigma=V, absolute_sigma=True`" in text(PAGE) and "s² ρ^|i−j|" in text("from-a-fit.md")


def test_the_other_choices(page):
    dates = [page[0]["crossing"](*k) for k in ((1959, 2), (1989, 2), (1959, 3), (1959, 4))]
    assert dates[0] == pytest.approx(page[0]["given"].value, abs=1e-6)
    for (first, degree), d in zip(((1959, 2), (1989, 2), (1959, 3), (1959, 4)), dates):
        k = YEAR >= first
        p = np.polynomial.Polynomial.fit(YEAR[k], page[0]["co2"][k], degree)      # another basis, another solver
        grid = np.linspace(2025.5, d, 200)
        assert p(d) == pytest.approx(450, abs=1e-6) and np.all(p(grid[:-1]) < 450)
    assert max(dates) == dates[0] and round(dates[0] - min(dates), 1) == 2.3 and "All give an earlier date, by up to 2.3 years" in text(PAGE)


def test_a_higher_degree_leaves_correlated_residuals(page):
    r = page[0]["co2"] - np.polynomial.Polynomial.fit(U, page[0]["co2"], 4)(U)
    assert round(r[1:] @ r[:-1] / (r @ r), 2) == 0.69 and "a polynomial of degree 4 still leaves 0.69" in text(PAGE)


def test_what_the_page_says_of_its_source_and_of_its_limits():
    t = text(PAGE)
    for sentence in ('"made freely available to the public and the scientific community"', "obtained by C. D. Keeling",
                     "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_mlo.csv", "**extrapolation of a polynomial**",
                     "Data and terms of use: header of the file, [NOAA GML](https://gml.noaa.gov/ccgg/trends/data.html)",
                     "real variations from year to year, treated here as a noise",
                     "this page is not a forecast"):
        assert sentence in t
