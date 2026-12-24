"""The page "A few measurements": its outputs, and the numbers of its prose and of its tables."""

import warnings

import numpy as np
import pytest
from _pages import run, text

from errorcalculus import calibration as cal

PAGE = "calibration.md"
q = np.array([0.5**0.5, 0.0])


def square(x):
    return (x**2).sum(-1)


def test_the_page_prints_what_it_says():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ns, checked = run(PAGE, stated=["the two parts of the variance under N(mean, s2)"])
    assert checked == 13


def test_the_table_of_the_path():
    # F = |x|², |q|² = 1/2, sigma = 1, n = 6, by the moments of the mean and of the estimated variance (10 degrees of freedom)
    n, d, gradient2 = 6, 2, 4 * 0.5
    odd, even = gradient2, 2 * d
    estimated = gradient2 + 4 * d / n                   # E 4|mean|² E s²
    fitted = estimated + 2 * d * (1 + 2 / (d * (n - 1)))
    page = text(PAGE)
    for line in (f"Γ[F], the first order | {odd:g} |", f"variance of F | {odd + even:g} |", f"the odd part of F around q | {odd:g} |",
                 f"from the even part | {even:g} |", f"around the mean of the measurements | {estimated:.2f} |",
                 f"under the fitted normal distribution | {fitted:.2f} |", "every method of this page | 6 |"):
        assert line in page, line
    assert f"The exact means are {fitted:.2f} and 6." in page
    assert estimated + 5 / 9 * 2 * d * 1.2 == pytest.approx(6)


def test_the_costs_of_the_table():
    n, d, k, m, N, c = 7, 3, 5, 2, 4, 1.5
    page = text(PAGE)
    for method, formula, value in (
            ("pair", "n + 2", n + 2), ("triplet", "n + 3", n + 3), ("blocks", "(m + 1)·n", (m + 1) * n),
            ("interpolation", "(r + 1)(r + 2)/2", (d + 1) * (d + 2) // 2), ("simplex", "d + 2", d + 2), ("reflection", "2N", 2 * N),
            ("control", "(d + 1)(d + 2)/2 + (k + m + 1)·n", (d + 1) * (d + 2) // 2 + (k + m + 1) * n),
            ("gradient", "(r + 1)(1 + c) + (k + m + 1)·n", (d + 1) * (1 + c) + (k + m + 1) * n)):
        line = page[page.index(f'| `"{method}"` |'):]
        assert line.split(" | ")[2] == formula
        settings = {"blocks": {"blocks": m}, "reflection": {"pairs": N}, "control": {"blocks": m, "pilot": k},
                    "gradient": {"blocks": m, "pilot": k, "gradient_cost": c}}.get(method, {})
        assert cal._cost(method, n, d, True, d, **settings) == value


def test_the_errors_of_the_prose():
    page = text(PAGE)
    for n, words in ((50, "with 50, the same table gives {} % for `\"direct\"` and {} % for `\"interpolation\"`"),
                     (500, "with 500 measurements it is {} % in the example, against {} % for `\"interpolation\"`")):
        r = {(p.covariance, p.method): f"{100 * p.risk**0.5:.0f}" for p in cal.plan(n, 2, ratio=0.5).rows}
        assert words.format(r["known", "direct"], r["known", "interpolation"]) in page


def test_the_simulations_of_the_prose():
    rng = np.random.default_rng(71)
    X, I = q + rng.standard_normal((50_000, 6, 2)), np.eye(2)
    t, w = np.polynomial.hermite_e.hermegauss(60)
    P, W = np.stack(np.meshgrid(t, t, indexing="ij"), -1) + q, np.outer(w, w) / w.sum()**2
    variance = lambda f: (W * f(P)**2).sum() - (W * f(P)).sum()**2
    page = text(PAGE)
    f = lambda x: 10 * np.log10(2 + square(x))
    assert f"gives on average {cal._interpolation(f, X, I, 2).mean() / variance(f):.1f} times the variance" in page
    f = lambda x: np.sin(1.3 * x[..., 0]) + np.exp(0.4 * x[..., 1]) + 0.3 * x[..., 0] * x[..., 1]
    g = lambda x: np.stack([1.3 * np.cos(1.3 * x[..., 0]) + 0.3 * x[..., 1], 0.4 * np.exp(0.4 * x[..., 1]) + 0.3 * x[..., 0]], -1)
    direct = np.mean((f(X).var(-1, ddof=1) - variance(f))**2)
    a, warned = cal._gradient(f, g, X, f(X), rng, 2, 1, 4)
    b = cal._gradient(lambda x: f(-x), lambda x: -g(-x), -X, f(X), rng, 2, 1, 4)[0]
    a, b = (np.mean((e - variance(f))**2) / direct for e in (a, b))
    assert "was 1.1 to 1.5 times that" in page and "two times out of three" in page
    assert a == pytest.approx(1.13, abs=0.06) and b == pytest.approx(1.48, abs=0.1)
    assert np.mean(warned > 12 / 42) == pytest.approx(2 / 3, abs=0.03)


def test_the_standard_error_and_the_correlated_measurements():
    rng, page = np.random.default_rng(72), text(PAGE)
    for n, many, share in ((6, 40_000, 62), (20, 20_000, 75), (50, 20_000, 83), (200, 5_000, 90)):
        y = square(q + rng.standard_normal((many, n, 2)))
        v = y.var(-1, ddof=1)
        inside = np.mean(np.abs(v - 6) < 2 * cal._errors(y, v)[1]["variance"])
        assert f"{share} % " in page and f"n = {n}" in page and 100 * inside == pytest.approx(share, abs=1.5)
    for n, share in ((6, 32), (50, 80)):
        x = rng.standard_normal((20_000, n, 2))
        for i in range(1, n):
            x[:, i] = 0.9 * x[:, i - 1] + np.sqrt(0.19) * x[:, i]
        assert f"{share} % " in page and 100 * square(q + x).var(-1, ddof=1).mean() / 6 == pytest.approx(share, abs=2)
