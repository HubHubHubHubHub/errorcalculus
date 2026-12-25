"""The page "Published cases, computed again": its outputs, and the numbers of its prose, each from a computation that does
not use the library (a closed form, a quadrature, or a simulation written here)."""

import math
import re
import warnings

import numpy as np
import pytest
from _pages import DOCS, run, text

from errorcalculus import CalibrationWarning, packets
from errorcalculus.limits import Law

PAGE = "examples-published.md"


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ns, checked = run(PAGE)
    return ns, checked, caught


def gauss(n, d):
    """Gauss–Legendre points of [-1, 1]^d, on the first axis, and their weights, of sum 1."""
    t, w = np.polynomial.legendre.leggauss(n)
    grid = np.stack([g.ravel() for g in np.meshgrid(*[t] * d, indexing="ij")])
    return grid, np.prod(np.stack([g.ravel() for g in np.meshgrid(*[w / 2] * d, indexing="ij")]), axis=0)


def parts(plus, minus, w):
    """The odd and even parts of the variance, and the mean, on a quadrature rule."""
    o, e = (plus - minus) / 2, (plus + minus) / 2
    mean = w @ e
    return w @ o**2, w @ (e - mean)**2, mean


def test_the_page_prints_what_it_says(page):
    ns, checked, caught = page
    assert checked == 10
    assert [w.category for w in caught] == [CalibrationWarning] and "is not stable" in str(caught[0].message)
    assert "the {class}`~errorcalculus.CalibrationWarning` is right" in text(PAGE)
    prose = re.sub(r"```.*?```", " ", (DOCS / PAGE).read_text(encoding="utf-8"), flags=re.S)
    assert len(prose.split()) <= 1200


def test_resistance_and_reactance(page):
    ns, words = page[0], text(PAGE)
    X = np.array([[5.007, 19.663e-3, 1.0456], [4.994, 19.639e-3, 1.0438], [5.005, 19.640e-3, 1.0468], [4.990, 19.685e-3, 1.0428],
                  [4.999, 19.678e-3, 1.0433]])                                           # GUM, Table H.2
    assert np.array_equal(ns["readings"], X)
    outputs = lambda x: np.stack([x[..., 0] / x[..., 1] * np.cos(x[..., 2]), x[..., 0] / x[..., 1] * np.sin(x[..., 2]), x[..., 0] / x[..., 1]])
    y = outputs(X)
    two = np.sqrt(y.var(axis=1, ddof=1) / 5)                                              # approach 2, Table H.4
    assert y.mean(axis=1).round(3).tolist() == [127.732, 219.847, 254.260] and two.round(3).tolist() == [0.071, 0.295, 0.236]
    assert "Both tables print 0.071, 0.295 and 0.236 Ω" in words
    assert np.sqrt(ns["one"].variance / 5) == pytest.approx(two, rel=1e-12) and ns["one"].evaluations == 6
    v, i, p = X.mean(axis=0)                                                              # approach 1, by the derivatives
    z = v / i
    J = np.array([[np.cos(p) / i, -z * np.cos(p) / i, -z * np.sin(p)], [np.sin(p) / i, -z * np.sin(p) / i, z * np.cos(p)], [1 / i, -z / i, 0]])
    first = np.sqrt(np.diag(J @ np.cov(X.T) @ J.T) / 5)
    assert first.round(4).tolist() == [0.0711, 0.2956, 0.2363] and round(first[1], 3) == 0.296
    assert "our first order rounds to 0.296, where Table H.3 prints 0.295" in words
    # every triplet reflected through its mean: none moves a standard deviation of the mean by more than 0.0002 Ω
    moved = []
    for a in range(5):
        for b in range(a + 1, 5):
            Y, three = X.copy(), [k for k in range(5) if k not in (a, b)]
            Y[three] = 2 * X[three].mean(axis=0) - X[three]
            moved.append(np.sqrt((outputs(Y).var(axis=1, ddof=1) + y.var(axis=1, ddof=1)) / 10) - two)
    assert 1.5e-4 < np.abs(moved).max() < 2e-4 and np.abs(np.sqrt(ns["three"].variance / 5) - two).max() <= np.abs(moved).max() * (1 + 1e-9)
    assert ns["three"].evaluations == 9 and "three more evaluations and moves the results by 0.0002 Ω at most, whichever the three readings" in words
    assert 1.5e-4 < np.abs(first - two).max() < 2.1e-4 and "agree to 0.0002 Ω" in words
    relative = X.std(axis=0, ddof=1) / X.mean(axis=0)
    assert 0.001 < relative.min() and relative.max() < 0.002 and "between 0.1 % and 0.2 % of the values" in words


CATCH = np.array([.03, .03, .04, .09, .14, .18, .20, .22, .25, .25, .25, .27, .27, .27, .30, .38, .40, .42, .51, .55, .61, .74, .80, .82, .84, .86,
                  1.02, 1.41, 1.91, 2.08, 2.35, 2.72, 3.20, 3.21, 3.22, 3.26, 3.39, 4.21, 4.76, 5.61, 7.47, 8.06, 8.25, 8.80, 8.85, 9.10, 12.92,
                  16.94, 23.61, 1782.19])                                                 # Pennington 1996, Table 1


def series(t, m=50):
    """The function g_m of Pennington 1996, Eq. (3)."""
    term = (m - 1) / m * t
    total = 1 + term
    for j in range(2, 200):
        term = term * (m - 1)**2 / (m * (m + 2 * j - 3)) * t / j
        total = total + term
    return total


def given(weights, mean, s2, m=50):
    """E exp(Σ aᵢ xᵢ) for m normal values given their mean and their sample variance: the centred values are uniform on a sphere
    of ℝ^(m − 1), and their product with a fixed vector has the density (1 − t²)^((m − 4)/2) on [-1, 1]."""
    a = np.concatenate([weights, np.zeros(m - len(weights))])
    k = np.sqrt((m - 1) * s2) * np.linalg.norm(a - a.mean())
    t, w = np.polynomial.legendre.leggauss(400)
    f = w * (1 - t**2)**((m - 4) / 2)
    return np.exp(mean * a.sum()) * (f * np.exp(k * t)).sum() / f.sum()


def test_catches_at_sea(page):
    ns, words, n = page[0], text(PAGE), 50
    assert np.array_equal(ns["catch"], CATCH)
    logs = np.log(CATCH)
    mean, s2, sample = logs.mean(), logs.var(ddof=1), CATCH.var(ddof=1)
    assert (round(mean, 3), round(s2, 3), round(sample)) == (0.175, 3.921, 63320)        # the values printed p. 501
    true = np.exp(4) * (np.exp(4) - 1)
    assert round(true) == 2926 and "the true variance is 2926" in words and "sample variance is 63 320" in words
    assert round(sample / true) == 22 and "22 times the true variance" in words
    formula = np.exp(2 * mean) * (series(2 * s2) - series((n - 2) / (n - 1) * s2))        # Eq. (2)
    limit = given([2], mean, s2) - given([1, 1], mean, s2)                                # E(sample variance | mean, s²)
    assert limit == pytest.approx(formula, rel=1e-9) and round(formula) == 1259 and abs(formula / 1261 - 1) < 0.002
    assert "Eq. (2) of the paper (p. 499), gives 1261" in words and "the limit is 1259" in words
    # the standard deviation of the variance of a fresh block, from the moments of Σ exp(xᵢ) and Σ exp(2xᵢ)
    E4, E31, E22, E211, E1111 = (given(a, mean, s2) for a in ([4], [3, 1], [2, 2], [2, 1, 1], [1, 1, 1, 1]))
    p22 = n * E4 + n * (n - 1) * E22
    p211 = n * E4 + 2 * n * (n - 1) * E31 + n * (n - 1) * E22 + n * (n - 1) * (n - 2) * E211
    p1111 = n * E4 + 4 * n * (n - 1) * E31 + 3 * n * (n - 1) * E22 + 6 * n * (n - 1) * (n - 2) * E211 + n * (n - 1) * (n - 2) * (n - 3) * E1111
    spread = np.sqrt((p22 - 2 * p211 / n + p1111 / n**2) / (n - 1)**2 - limit**2)
    assert round(spread, -3) == 14000 and round(spread / limit) == 11 and "a standard deviation of 14 000, eleven times the limit" in words
    assert spread / np.sqrt(20_000) == pytest.approx(100, abs=2) and "20 000 blocks are needed for ± 100" in words
    assert round(100 * (sample - limit) / 101 / limit) == 49 and round((sample - limit) / (0.01 * limit), -2) == 4900
    assert "49 % too much for 100 blocks, 1 % for 4900" in words
    # fresh blocks drawn here: their mean is the formula
    rng, fresh = np.random.default_rng(1996), []
    for _ in range(4):
        e = rng.standard_normal((50_000, n))
        e -= e.mean(axis=1, keepdims=True)
        fresh.append(np.exp(mean + e * np.sqrt((n - 1) * s2 / (e**2).sum(axis=1, keepdims=True))).var(axis=1, ddof=1))
    assert abs(np.mean(fresh) - formula) < 4 * spread / np.sqrt(200_000)
    v = ns["v"]                                                                           # the 100 blocks of the page, and the data
    assert v.evaluations == 101 * n + 5 and abs(v.variance - (sample + 100 * formula) / 101) < 4 * spread * 10 / 101


def test_the_conditions_of_the_methods():
    """What the page recommends is said with its condition, the one of the page "A few measurements"."""
    words, other = text(PAGE), text("calibration.md")
    assert "All methods but the first take the measurements as **normal**, independent" in other
    assert '| a few independent readings; F far from linear | the estimator of your field if it has one; otherwise `"blocks"` if the readings ' \
           'are normal, `"direct"` if not |' in words
    assert 'a function without such a formula and for independent normal readings' in words
    assert '`"direct"`, which assumes no distribution' in words
    assert '`"triplet"`, which assumes independent normal readings as `"blocks"` does' in words
    # readings that are not normal: x² is 1 at the four readings, and the blocks do not see it
    from errorcalculus.calibration import Calibration
    X = [-1.0, -1.0, 1.0, 1.0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wrong = Calibration(X).variance(np.square, "blocks", blocks=100, seed=0, vectorized=True).variance
    assert np.var(np.square(X), ddof=1) == 0 and not caught
    assert f"for the four readings −1, −1, 1, 1 and F = x², 100 blocks give {wrong:.2f} without a warning, where the sample variance is 0" in words
    assert "1.06 without a warning" in words
    # the packet: a symmetric distribution
    from errorcalculus import InputError
    with pytest.raises(InputError, match="must be symmetric"):
        packets.packet(lambda x: x, at=0.0, std=1.0, distribution=Law.exponential())
    assert "| inputs that are not normal, with a symmetric distribution | `packet(…, distribution=…)` |" in words
    assert "or for errors that are symmetric but not normal" in words
    assert "A distribution that is not symmetric is refused: simulate it with {func}`~errorcalculus.compare_methods`" in words


def test_comparison_loss(page):
    p, words, u, r = page[0]["p"], text(PAGE), 0.005, 0.9
    std, bias = 1e6 * np.sqrt(4 * u**4 * (1 + r**2)), 1e6 * 2 * u**2                      # F(x + W) = |W|², W normal
    assert (round(std), round(bias)) == (67, 50) and "a mean of 50·10⁻⁶ and a standard uncertainty of 67·10⁻⁶" in words
    assert f'`"taylor2"` gives the exact value, {std:.1f}, without a draw' in words
    assert "0.000 0.9 0 50 0 67" in text("examples-metrology.md")
    assert p.odd == 0 and p.first_order == 0 and p.pairs == 20_000
    assert abs(1e6 * p.std - std) < 4e6 * p.stderr["std"] and abs(1e6 * p.bias - bias) < 4e6 * p.stderr["bias"]


def test_slab(page):
    r, words = page[0]["r"], text(PAGE)
    dx, s0, sd = np.array([2.0, 3.0, 1.0]), np.array([0.90, 0.15, 0.60]), np.array([0.70, 0.12, 0.50])     # Clements et al. 2024, Table 1
    a, centre = sd * dx, np.exp(-(s0 * dx).sum())
    T = lambda xi: centre * np.exp(-np.tensordot(a, xi, 1))
    moment = lambda k: np.prod(np.exp(-k * s0 * dx) * np.sinh(k * a) / (k * a))            # Eq. (24), with Σ^Δ in the denominator
    m1, m2 = moment(1), moment(2)
    variance, odd, even = m2 - m1**2, (m2 - centre**2) / 2, (m2 + centre**2) / 2 - m1**2    # T(ξ) T(−ξ) = T(0)²
    grid, w = gauss(24, 3)
    assert parts(T(grid), T(-grid), w) == pytest.approx((odd, even, m1), rel=1e-10)
    assert round(m1, 5) == 0.08378 and abs(variance / 5.504e-3 - 1) < 2e-4 and "E[T] = 0.08378 and Var[T] = 5.504·10⁻³" in words
    assert f"their exact values are {1e3 * odd:.3f}·10⁻³ and {1e3 * even:.3f}·10⁻³" in words and "4.589·10⁻³ and 0.916·10⁻³" in words
    first = centre**2 * (a**2).sum() / 3
    assert f"The first order gives {1e3 * first:.3f}·10⁻³, {100 * first / variance:.0f} % of the variance" in words and "2.609·10⁻³, 47 %" in words
    for name, exact in (("variance", variance), ("odd", odd), ("even", even), ("bias", m1 - centre)):
        assert abs(getattr(r, name) - exact) < 4 * r.stderr[name], name
    assert r.pairs == 100_000 and r.evaluations == 6 * r.pairs and abs(r.value - centre) < 4 * np.sqrt(centre / 10 / (2 * r.pairs))
    mean = (r.plus + r.minus).mean(axis=0) / 2
    assert abs(mean.mean() - m1) < 4 * mean.std() / np.sqrt(r.pairs) and round(mean.mean(), 4) == round(r.value + r.bias, 4) == 0.0838
    # the cost, exactly. Everything depends on ξ through s = a·ξ, whose density is piecewise quadratic: Gauss–Legendre between its
    # breakpoints, and 0, where the values of the pairs have a kink
    signs = [np.array(e) for e in np.ndindex(2, 2, 2)]
    density = lambda s: sum((-1)**e.sum() * np.maximum(s + (1 - 2 * e) @ a, 0)**2 for e in signs) / (16 * np.prod(a))
    cuts, (t, w) = np.unique([0.0] + [(1 - 2 * e) @ a for e in signs]), np.polynomial.legendre.leggauss(40)
    nodes = np.concatenate([(lo + hi) / 2 + (hi - lo) / 2 * t for lo, hi in zip(cuts[:-1], cuts[1:])])
    weights = np.concatenate([(hi - lo) / 2 * w for lo, hi in zip(cuts[:-1], cuts[1:])]) * density(nodes)
    over = lambda f: weights @ f
    assert (over(np.ones_like(nodes)), over(centre * np.exp(-nodes)), over(centre**2 * np.exp(-2 * nodes))) == pytest.approx((1, m1, m2), rel=1e-12)
    # Eq. (10) on independent draws, the mean known: one run of 10 particles, u = b/10, gives (u − E T)² − u(1 − u)/9
    b, tp, tm = np.arange(11)[:, None], centre * np.exp(-nodes), centre * np.exp(nodes)
    pmf = np.array([math.comb(10, k) for k in range(11)])[:, None] * tp**b * (1 - tp)**(10 - b)
    z = (b / 10 - m1)**2 - b / 10 * (1 - b / 10) / 9
    assert over((pmf * z).sum(axis=0)) == pytest.approx(variance, rel=1e-12)
    direct = np.sqrt(over((pmf * z**2).sum(axis=0)) - variance**2)
    # a pair, as the library draws it: two runs, and in each run the same random numbers at x + W, at x − W and at x, whose value is
    # subtracted. For one particle, d = (1₊ − 1₋)/2 and f = (1₊ + 1₋)/2 − 1₀, with E 1ᵤ1ᵥ = min(u, v); a run averages 10 particles
    low, c = np.minimum(tp, tm), m1 - centre
    md, mf = (tp - tm) / 2, (tp + tm) / 2 - centre
    d2, f2 = (tp + tm - 2 * low) / 4, (tp + tm + 2 * low) / 4 + centre - np.minimum(tp, centre) - np.minimum(tm, centre)
    df = (tp - tm) / 4 - (np.minimum(tp, centre) - np.minimum(tm, centre)) / 2
    A, B, C = md**2 + (d2 - md**2) / 10, md * (mf - c) + (df - md * mf) / 10, (mf - c)**2 + (f2 - mf**2) / 10
    assert over(md**2 + (mf - c)**2) == pytest.approx(variance, rel=1e-12)
    pair = np.sqrt(over(A**2 + 2 * B**2 + C**2) - variance**2)                                # the product of two independent runs
    assert r.stderr["variance"] * np.sqrt(r.pairs) == pytest.approx(pair, rel=0.03)
    ratio = pair / (direct / np.sqrt(6))
    assert ratio == pytest.approx(1.2408, abs=1e-4)
    assert f"six for each pair, two of them at the centre), its standard error on the variance is {ratio:.2f} times that of Eq. (10)" in words


def test_ishigami(page):
    ns, words, pi = page[0], text(PAGE), np.pi
    F = lambda x: np.sin(x[0]) + 7 * np.sin(x[1])**2 + 0.1 * x[2]**4 * np.sin(x[0])
    grid, w = gauss(48, 3)
    odd, even, mean = parts(F(pi * grid), F(-pi * grid), w)
    variance = 0.5 + 7**2 / 8 + 0.1**2 * pi**8 / 18 + 0.1 * pi**4 / 5                      # the closed forms, checked by the quadrature
    assert (odd + even, even, mean) == pytest.approx((variance, 7**2 / 8, 3.5), rel=1e-12)
    first = (1 + 0.1 * pi**4 / 5)**2 / 2 / variance                                         # S₁: the paper prints 0.3138
    x1 = lambda x: np.sin(x) * (1 + 0.1 * pi**4 / 5)                                         # E(G | x₁) − E G
    t, h = np.polynomial.legendre.leggauss(48)
    assert h / 2 @ x1(pi * t)**2 / variance == pytest.approx(first, rel=1e-12)
    assert round(even / variance, 4) == 0.4424 and round(first, 4) == 0.3139 and abs(first - 0.3138) < 1.5e-4
    assert "are printed as S₁ = 0.3138, S₂ = 0.4424 and S₃ = 0" in words and "The closed form gives 0.3139 for S₁" in words
    assert f"The first order gives {100 * pi**2 / 3 / variance:.0f} % of the variance" in words and "gives 24 %" in words
    settings = dict(at=np.zeros(3), std=pi / np.sqrt(3), pairs=200_000, seed=0, vectorized=True)
    g = packets.packet(ns["ishigami"], distribution=Law.uniform(dim=3), **settings)
    share = g.even / g.variance
    assert f"variance {g.variance:.2f} ± {g.stderr['variance']:.2f}, even part {share:.3f}, first order {pi**2 / 3:.2f}" in words
    O, E = (g.plus - g.minus) / 2, (g.plus + g.minus) / 2                                  # the standard error of the share
    o2, e2 = O**2, (E - E.mean())**2
    error = np.std(e2 - share * (o2 + e2)) / g.variance / np.sqrt(g.pairs)
    assert round(error, 3) == 0.001 and abs(share - even / variance) < 3 * error and "S₂ to 0.001, its standard error" in words
    assert abs(g.variance - variance) < 4 * g.stderr["variance"]
    # the normal distribution with the same standard deviations, by Gauss–Hermite quadrature
    t, h = np.polynomial.hermite_e.hermegauss(60)
    x = np.stack([a.ravel() for a in np.meshgrid(t, t, t, indexing="ij")]) * pi / np.sqrt(3)
    h = np.prod(np.stack([a.ravel() for a in np.meshgrid(h, h, h, indexing="ij")]), axis=0)
    odd, even, _ = parts(F(x), F(-x), h / h.sum())
    normal = ns["g"]                                                                       # the last packet of the page
    assert abs(normal.variance - (odd + even)) < 4 * normal.stderr["variance"] and normal.first_order == pytest.approx(pi**2 / 3)
    assert round((odd + even) / variance) == 5 and round(normal.variance / g.variance) == 5 and "the variance is five times larger" in words
