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
YEAR = np.arange(1959, 2026)
U = (YEAR - 1992) / 10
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
    u = [Fraction(int(y) - 1992, 10) for y in YEAR]
    co2 = [Fraction(str(v)) for v in page[0]["co2"]]
    A = sp.Matrix(67, 3, lambda i, j: sp.Rational(u[i].numerator, u[i].denominator) ** (2 - j))
    y = sp.Matrix([sp.Rational(v.numerator, v.denominator) for v in co2])
    M = (A.T * A).inv() * A.T
    coef = M * y
    r = np.array([float(v) for v in y - A * coef])
    a, b, c = sp.symbols("a b c")
    root = 1992 + 10 * (sp.sqrt(b ** 2 - 4 * a * (c - 450)) - b) / (2 * a)
    at = dict(zip((a, b, c), coef))
    g = np.array([float(sp.diff(root, v).subs(at)) for v in (a, b, c)]) @ np.array(M, dtype=float)
    s2, rho = r @ r / 64, r[1:] @ r[:-1] / (r @ r)
    for q, V in zip((page[0][k] for k in ("given", "scaled", "correlated")), (0.12 ** 2 * np.eye(67), s2 * np.eye(67), s2 * rho ** LAG)):
        assert q.value == pytest.approx(float(root.subs(at)), abs=1e-9) and q.std == pytest.approx((g @ V @ g) ** 0.5, rel=1e-9)
    t = text(PAGE)
    assert "are 16 and 2.5 times too small" in t and "A standard deviation of nine days, eight years ahead" in t
    stds = [page[0][k].std for k in ("given", "scaled", "correlated")]
    assert round(stds[2] / stds[0]) == 16 and round(stds[2] / stds[1], 1) == 2.5 and round(stds[0] * 365.25) == 9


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


def simulate(page, rho, seed, n=40_000):
    """Errors of the date over its three standard deviations, dispersion of the date, mean autocorrelation of the residuals."""
    curve = X @ (P @ page[0]["co2"])
    y = curve + page[0]["s"] * np.random.default_rng(seed).standard_normal((n, 67)) @ np.linalg.cholesky(rho ** LAG).T
    a, b, c = P @ y.T
    r = y - np.stack([a, b, c], axis=1) @ X.T
    square = np.sum(r ** 2, axis=1)
    s2, found = square / 64, np.sum(r[:, 1:] * r[:, :-1], axis=1) / square
    v = (np.sqrt(b * b - 4 * a * (c - 450)) - b) / (2 * a)                        # (date − 1992)/10
    w = 10 / (2 * a * v + b)[:, None] * (np.stack([v * v, v, np.ones(n)], axis=1) @ P)      # derivatives of −date by the 67 means
    products = np.stack([np.sum(w[:, k:] * w[:, :67 - k], axis=1) * (2 if k else 1) for k in range(67)], axis=1)
    correlated = np.sum(products * found[:, None] ** np.arange(67), axis=1)
    std = np.sqrt([0.12 ** 2 * products[:, 0], s2 * products[:, 0], s2 * correlated])
    error = abs(1992 + 10 * v - page[0]["given"].value)
    return error / std, error, found.mean()


def test_the_rates_and_the_factors(page):
    t = text(PAGE)
    z, error, found = simulate(page, page[0]["rho"], 7)
    rates = [100 * np.mean(k < 2) for k in z]
    assert rates == pytest.approx([int(v) for v in re.findall(r"\| (\d+) % \|", t)], abs=1.2)
    assert rates == pytest.approx(100 * page[0]["hits"] / 1000, abs=6)            # 1000 series: 1.6 % of standard error at most
    assert np.sqrt(np.mean(error ** 2)) == pytest.approx(page[0]["correlated"].std, rel=0.02)
    assert found == pytest.approx(0.66, abs=0.01) and "0.66 on average, for a noise with ρ = 0.80" in t
    factor = np.quantile(z[2], 0.95)
    assert factor == pytest.approx(3.2, abs=0.08) and round(3.2 * page[0]["correlated"].std, 1) == 1.3
    assert "take ± 3.2 standard deviations instead of 2, that is ± 1.3 years; if the noise had ρ = 0.90, ± 4.3." in t
    assert np.quantile(simulate(page, 0.90, 8)[0][2], 0.95) == pytest.approx(4.3, abs=0.12)


def test_the_other_choices(page):
    dates = [page[0]["crossing"](*k) for k in ((1959, 2), (1989, 2), (1959, 3), (1959, 4))]
    assert dates[0] == pytest.approx(page[0]["given"].value, abs=1e-6)
    for (first, degree), d in zip(((1959, 2), (1989, 2), (1959, 3), (1959, 4)), dates):
        k = YEAR >= first
        p = np.polynomial.Polynomial.fit(YEAR[k], page[0]["co2"][k], degree)      # another basis, another solver
        grid = np.linspace(2025, d, 200)
        assert p(d) == pytest.approx(450, abs=1e-6) and np.all(p(grid[:-1]) < 450)
    assert 2 < max(dates) - min(dates) < 2.5 and "move the date by more than two years, against a standard deviation of 0.39" in text(PAGE)


def test_what_the_page_says_of_its_source_and_of_its_limits():
    t = text(PAGE)
    for sentence in ('"made freely available to the public and the scientific community"', "obtained by C. D. Keeling",
                     "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_mlo.csv", "**extrapolation of a polynomial**",
                     "this page is not a forecast"):
        assert sentence in t
