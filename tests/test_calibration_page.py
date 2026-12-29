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
    assert checked == 14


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
    n, d, k, m, N, c = 7, 3, 4, 2, 4, 1.5                # the pilot has 4 blocks by default
    assert cal._PILOT == k
    page = text(PAGE)
    for method, formula, value in (
            ("pair", "n + 2", n + 2), ("triplet", "n + 3", n + 3), ("blocks", "(m + 1)·n", (m + 1) * n),
            ("interpolation", "(d + 1)(d + 2)/2", (d + 1) * (d + 2) // 2), ("simplex", "d + 2", d + 2), ("reflection", "2N", 2 * N),
            ("control", "(d + 1)(d + 2)/2 + (m + 5)·n", (d + 1) * (d + 2) // 2 + (k + m + 1) * n),
            ("gradient", "(d + 1)(1 + c) + (m + 5)·n", (d + 1) * (1 + c) + (k + m + 1) * n)):
        line = page[page.index(f'| `"{method}"` |'):]
        assert line.split(" | ")[2] == formula
        settings = {"blocks": {"blocks": m}, "reflection": {"pairs": N}, "control": {"blocks": m, "pilot": k},
                    "gradient": {"blocks": m, "pilot": k, "gradient_cost": c}}.get(method, {})
        assert cal._cost(method, n, d, True, d, **settings) == value
    # fewer measurements than quantities
    with pytest.warns(cal.CalibrationWarning, match="^X is read as 3 measurements of 5"):
        c = cal.Calibration(np.random.default_rng(3).standard_normal((3, 5)))
    words = " ".join(page.split())
    rows = {r.method: r.evaluations for r in c.options(gradient_cost=1).rows}
    assert rows["interpolation"] == 3 * 4 // 2 + 1 == 7 and rows["gradient"] == 3 * 2 + 6 * 3 + 1
    assert "count min(d, n − 1) for d in the cost of `\"gradient\"`, and of `\"interpolation\"` without `shape`" in words
    assert "For a single quantity, `shape` says nothing" in words and "changes the draws of `\"blocks\"` and `\"reflection\"`" in words


def test_the_errors_of_the_prose():
    page = text(PAGE)
    for n, words in ((50, "with 50, and without `budget`, the table gives {} % for `\"direct\"` and {} % for `\"interpolation\"`"),
                     ):
        r = {(p.covariance, p.method): f"{100 * p.risk**0.5:.0f}" for p in cal.plan(n, 2, ratio=0.5).rows}
        assert words.format(r["free", "direct"], r["free", "interpolation"]) in page
    more, six = ({(p.covariance, p.method): f"{100 * p.risk**0.5:.0f}" for p in cal.plan(n, 2, ratio=0.5).rows} for n in (12, 6))
    assert f"twelve measurements has an error of {more['free', 'direct']} %, against {six['free', 'interpolation']} %" in page
    assert "13.5 in the example" in page and 6 / (4 * 0.5 / 6 + 4 / 6**2) == pytest.approx(13.5)     # 4|q|²σ²/n + 4σ⁴/n²


def test_the_simulations_of_the_prose():
    rng = np.random.default_rng(71)
    X, I = q + rng.standard_normal((50_000, 6, 2)), np.eye(2)
    t, w = np.polynomial.hermite_e.hermegauss(60)
    P, W = np.stack(np.meshgrid(t, t, indexing="ij"), -1) + q, np.outer(w, w) / w.sum()**2
    variance = lambda f: (W * f(P)**2).sum() - (W * f(P)).sum()**2
    page = text(PAGE)
    f = lambda x: 10 * np.log10(2 + square(x))
    assert (f"gives on average {cal._interpolation(f, X, None, 2).mean() / variance(f):.1f} times the variance, "
            f"{cal._interpolation(f, X, I, 2).mean() / variance(f):.1f} with the shape known") in page
    # a wrong shape, then errors that are not normal: |x|² with errors of variance v, third moment t and fourth moment u
    mean = lambda e, shape: cal._interpolation(square, q + e, shape, 2).mean() / (
        square(2 * q * np.sqrt((e**2).mean((0, 1)))) + 4 * q @ (e**3).mean((0, 1)) + ((e**4).mean((0, 1)) - (e**2).mean((0, 1))**2).sum())
    assert f"gives here {mean(rng.standard_normal((50_000, 6, 2)) * [1, 3], I):.1f} times the variance" in page
    R = 1.0 * (e := X * [1, 3]) - e.mean(1, keepdims=True)
    assert "A warning says so for a list with n ≤ d, and for an array without `shape` with n < d;" in " ".join(page.split())
    assert "the `bias` of an input of a `Model` is something else: the mean of its error" in " ".join(page.split())
    assert "variances, not standard deviations" in page
    seen = []
    cal.Calibration([1.0, 2.0, 4.0]).variance(lambda x: seen.append(x.shape) or x**2, vectorized=True)
    cal.Calibration(X[0]).variance(lambda x: seen.append(x.shape) or square(x.T), vectorized=True)
    assert seen[0] == (3,) and seen[2] == (2, 6) and "an array (d, k), or (k,) if X is a list of numbers" in " ".join(page.split())
    told = np.mean(cal._improbable(I, np.swapaxes(R, 1, 2) @ R, 6)[:, 0, 1] * 2 < cal._CONTRADICTED)
    assert 0 < told < 0.01 and "less than once in 100 times" in " ".join(page.split())
    assert f"{mean((rng.random((50_000, 6, 2)) - 0.5) * 12**0.5, None):.1f} times the variance for uniform" in page
    assert mean(rng.exponential(size=(200_000, 6, 2)) - 1, None) == pytest.approx(0.47, abs=0.015) and "0.47 times for exponential" in page
    f = lambda x: np.sin(1.3 * x[..., 0]) + np.cos(x[..., 1])
    g = lambda x: np.stack([1.3 * np.cos(1.3 * x[..., 0]), -np.sin(x[..., 1])], -1)
    direct = np.mean((f(X).var(-1, ddof=1) - variance(f))**2)
    a, warned = cal._gradient(f, g, X, f(X), rng, 2, 1, 4)
    b = cal._gradient(lambda x: f(-x), lambda x: -g(-x), -X, f(X), rng, 2, 1, 4)[0]
    a, b = (np.mean((e - variance(f))**2) / direct for e in (a, b))
    assert "was about 2.5 times larger" in page and "four times out of five" in " ".join(page.split())
    assert a == pytest.approx(2.55, abs=0.15) and b == pytest.approx(2.35, abs=0.15)          # b: with the opposite axes
    assert np.mean(warned > 12 / 42) == pytest.approx(0.82, abs=0.03)


def test_the_example_of_the_gradient():
    # the sum of 20 cosines, errors of 0.3 around its maximum, 40 measurements; "blocks" for the same cost has 6 blocks
    n, d, s, rng, page = 40, 20, 0.3, np.random.default_rng(73), " ".join(text(PAGE).split())
    f, g, true = lambda x: np.cos(x).sum(-1), lambda x: -np.sin(x), d * (1 - np.exp(-s**2))**2 / 2
    cost = cal._cost("gradient", n, d, False, d, 1, blocks=1, pilot=4)
    assert cost == 282 and 7 * n == 280 and f"here {2 * n}/{cost}" in page and f"The true variance is {true:.3f}" in page
    out = []
    for _ in range(4):
        X = s * rng.standard_normal((1000, n, d))
        y = f(X)
        v, ratio = cal._gradient(f, g, X, y, rng, d, 1, 4)
        out.append([cal._s2(y), cal._blocks(f, X, y, None, rng, 6).mean(-1), v, ratio])
    direct, blocks, v, ratio = np.concatenate(out, 1)
    direct, blocks, e = (100 * np.sqrt(np.mean((a / true - 1)**2)) for a in (direct, blocks, v))
    assert (e, blocks, direct) == (pytest.approx(11, abs=0.7), pytest.approx(14, abs=0.8), pytest.approx(25, abs=1.2))
    assert "its error was 11 %, against 14 % for `\"blocks\"` at the same cost and 25 % for `\"direct\"`" in page
    c = cal.Calibration(np.random.default_rng(1).normal(0, s, (n, d)))             # the case printed is an ordinary one
    p = c.variance(lambda x: np.cos(x).sum(), "gradient", gradient=g, gradient_cost=1, seed=1)
    low, high = np.quantile(ratio, [0.1, 0.9])
    assert abs(p.variance / true - 1) < 0.11 and low < p.residual_ratio < high and p.evaluations == cost + 5


def test_the_square_root_of_the_variance():
    rng, page = np.random.default_rng(74), " ".join(text(PAGE).split())
    for n, share in ((3, 0.80), (6, 0.89)):
        s = np.sqrt(square(q + rng.standard_normal((200_000, n, 2))).var(-1, ddof=1) / 6)
        assert s.mean() == pytest.approx(share, abs=0.006) and f"{share:.2f} " in page
    assert "0.80 times the true one for n = 3 and 0.89 for n = 6" in page


def test_the_standard_error_and_the_correlated_measurements():
    rng, page = np.random.default_rng(72), text(PAGE)
    v = cal.Calibration([[1.05, 0.82], [1.04, -1.30], [1.61, 0.45], [0.17, 0.58], [1.07, 0.29], [0.74, 0.55]]).variance(square)
    assert f"here {v.variance:.2f} ± {v.stderr['variance']:.2f} for the variance" in page
    for n, many, share in ((6, 40_000, 62), (50, 20_000, 83)):
        y = square(q + rng.standard_normal((many, n, 2)))
        v = y.var(-1, ddof=1)
        inside = np.mean(np.abs(v - 6) < 2 * cal._errors(y, v)[1]["variance"])
        assert f"{share} % " in page and f"n = {n}" in page and 100 * inside == pytest.approx(share, abs=1.5)
    for n, share in ((6, 32), (50, 80)):
        x = rng.standard_normal((20_000, n, 2))
        for i in range(1, n):
            x[:, i] = 0.9 * x[:, i - 1] + np.sqrt(0.19) * x[:, i]
        assert f"{share} % " in page and 100 * square(q + x).var(-1, ddof=1).mean() / 6 == pytest.approx(share, abs=2)


def test_the_table_of_the_separate_series():
    # x y, errors 1: U is a function of the means and of the variances (F affine in each quantity), 3 and 20 readings
    def errors(mu, sigma, sizes, rng, many=200_000):
        m = [a + sigma / np.sqrt(n) * rng.standard_normal(many) for a, n in zip(mu, sizes)]
        v = [sigma**2 * rng.chisquare(n - 1, many) / (n - 1) for n in sizes]
        first = m[1]**2 * v[0] + m[0]**2 * v[1]
        theta = sigma**2 * (mu[0]**2 + mu[1]**2) + sigma**4
        curved = v[0] * v[1]
        return [(e.mean() / theta, np.sqrt(np.mean((e / theta - 1)**2))) for e in (first + (1 - sum(1 / n for n in sizes)) * curved, first, first + curved)]
    direct, first, fitted = errors((0, 0), 1.0, (3, 20), np.random.default_rng(1))
    assert direct == pytest.approx((1.00, 0.914), abs=0.012) and first == pytest.approx((0.383, 0.806), abs=0.012)
    assert fitted == pytest.approx((1.38, 1.34), abs=0.025)
    direct, first, _ = errors((1, 2), 0.01, (6, 6), np.random.default_rng(2))
    assert direct == pytest.approx((1.0, 0.52), abs=0.006) and first == pytest.approx(direct, abs=5e-4)
    assert np.sqrt(3) == pytest.approx(1.73, abs=0.005)          # one set of rows: κ₄/n + 2/(n − 1) = 6/3 + 1, n = 3
    for words in ("| 1.00 | 91 % |", "| 1.00 | 173 % |", "| 0.38 | 81 % |", "| 1.38 | 134 % |", "misses 62 % of the variance"):
        assert words in text(PAGE)
