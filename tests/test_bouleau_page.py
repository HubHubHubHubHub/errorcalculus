"""The page "Bouleau's papers, computed" (docs/bouleau-papers.md): every block runs, every printed value is the one written, and the
results and the numbers of the prose are checked against closed forms, quadratures that draw nothing, or separate simulations."""

import math
import re
import warnings

import numpy as np
import pytest
from _pages import run, text

from errorcalculus import packets
from errorcalculus.errors import InputError
from errorcalculus.limits import Law

PAGE = "bouleau-papers.md"


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ns, checked = run(PAGE)
    assert checked == 5
    return ns


def near(estimate, stderr, exact):
    assert abs(estimate - exact) < 4 * stderr, (estimate, stderr, exact)


# --- the portfolio ----------------------------------------------------------------------------------------------------
def price(K, sigma, S0=100.0, rate=0.02):
    """The discounted mean of the payoff over the log-normal price at time 1, by a trapezoidal rule from the strike on."""
    z = np.linspace((math.log(K / S0) - rate + sigma ** 2 / 2) / sigma, 14, 200_001)
    f = (S0 * np.exp(rate - sigma ** 2 / 2 + sigma * z) - K) * np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    return math.exp(-rate) * (np.sum(f) - (f[0] + f[-1]) / 2) * (z[1] - z[0])


def exact_parts(V, scale, at=0.2, std=0.04):
    t = np.linspace(-9, 9, 4001)
    w = np.exp(-t ** 2 / 2)
    w = w / np.sum(w)
    d = math.sqrt(scale) * std * t
    odd, even = (V(at + d) - V(at - d)) / 2, (V(at + d) + V(at - d)) / 2 - V(at)
    return np.sum(w * odd ** 2), np.sum(w * (even - np.sum(w * even)) ** 2), np.sum(w * even)


def test_the_prices(page):
    for K in (100, 130):
        for sigma in (0.1, 0.2, 0.3):
            assert float(page["call"](K, sigma)) == pytest.approx(price(K, sigma), rel=1e-7)
    h, V = 0.5, page["portfolio"]                                   # the second derivatives in the price of the stock
    gamma = [(price(K, 0.2, 100 + h) - 2 * price(K, 0.2) + price(K, 0.2, 100 - h)) / h ** 2 for K in (100, 130)]
    assert page["a2"] == pytest.approx(-gamma[0] / gamma[1], rel=1e-3)
    assert (V(0.2001) - V(0.1999)) / 2e-4 == pytest.approx(0, abs=1e-4)                       # hence gradient=0.0
    assert (page["call"](100, 0.2001) - page["call"](100, 0.1999)) / 2e-4 == pytest.approx(0.2 * 100 ** 2 * gamma[0], rel=1e-3)


def test_the_portfolio(page):
    said = text(PAGE)
    m = re.search(r"scale odd/s even/s variance/s bias/s (.*?) first order: 0 ", said).group(1)
    rows = np.array(re.findall(r"[-\d.e]+", m.replace("±", " ")), dtype=float).reshape(3, 9)
    for row in rows:
        odd, even, bias = (v / row[0] for v in exact_parts(page["portfolio"], row[0]))
        for (estimate, stderr), exact in zip(row[1:].reshape(4, 2), (odd, even, odd + even, bias)):
            near(estimate, stderr, exact)
    odd, even, bias = exact_parts(page["portfolio"], 1)
    assert f"the exact variance is {odd + even:.3f}" in said and f"a standard deviation of {math.sqrt(odd + even):.2f}." in said
    assert even / (odd + even) > 0.94 and "Nearly all of it is in the even part" in said
    alone = math.sqrt(sum(exact_parts(lambda s: page["call"](100, s), 1)[:2]))
    assert f"The call of strike 100 alone has a standard deviation of {alone:.2f}" in said and round(alone / math.sqrt(odd + even)) == 5
    h, V = 1e-3, page["portfolio"]
    formula = (V(0.2 + h) - 2 * V(0.2) + V(0.2 - h)) / h ** 2 * 0.04 ** 2 / 2
    assert f"the formula gives −{-formula:.3f}, and the exact bias is −{-bias:.4f}" in said
    assert f"{math.erfc(0.2 / 0.04 / math.sqrt(2)) / 2:.0e}" == "3e-07" and "a probability of 3·10⁻⁷" in said


def test_the_bias_of_a_convex_payoff_can_be_negative(page):
    assert exact_parts(lambda s: page["call"](102, s), 1)[2] < 0 < exact_parts(lambda s: page["call"](130, s), 1)[2]


# --- the maximum of a walk --------------------------------------------------------------------------------------------
def test_the_mean_over_the_walks(page):
    v, n, said = np.array(page["v"]), 256, text(PAGE)
    near(np.mean(v), np.std(v) / math.sqrt(len(v)), (n + 1) / (2 * n))
    assert f"The exact mean of Γ is {(n + 1) / (2 * n):.3f}" in said and "is exactly (n + 1)/(2n)" in said
    places = np.argmax(np.cumsum(np.random.default_rng(5).normal(size=(100_000, 8)), axis=1), axis=1) + 1      # a short walk
    near(np.mean(places), np.std(places) / math.sqrt(100_000), 4.5)


def two_places(g, a, b, s):
    """E[O²]/s and Var(E)/s for max(X, Y − g), X and Y errors of variances a·s and b·s and of covariance min(a, b)·s: with the mean
    P and the difference D of X and Y + a constant, max = P + |g + D|/2, and P given D is normal: one integral on D."""
    var_d, cov, var_p = abs(a - b), (a - b) / 2, (a + b + 2 * min(a, b)) / 4
    t = np.linspace(-9, 9, 200_001)
    w = np.exp(-t ** 2 / 2)
    w, d = w / np.sum(w), t * math.sqrt(var_d * s)
    odd, even = (abs(g + d) - abs(g - d)) / 4, (abs(g + d) + abs(g - d)) / 4
    e_o2 = var_p * s + 2 * np.sum(w * odd * d) * cov / var_d + np.sum(w * odd ** 2)
    return e_o2 / s, (np.sum(w * even ** 2) - np.sum(w * even) ** 2) / s


def test_the_walk_with_two_maxima(page):
    q, said, sums = page["q"], text(PAGE), page["sums"]
    assert q.first_order == pytest.approx(61 / 256, rel=1e-12) and "Γ = 61/256 = 0.238" in said and "lower by 0.00045 only" in said
    gap = sums[60] - sums[248]
    for i in (1, 2):                                                # at 0.01, other places count too: see below
        for estimate, stderr, exact in zip((q.odd_rate[i], q.even_rate[i]), (q.stderr["odd"][i], q.stderr["even"][i]),
                                           two_places(gap, 61 / 256, 249 / 256, q.scales[i])):
            assert abs(estimate - exact) < 4 * stderr + 1e-6
    rng, values = np.random.default_rng(21), []                     # plain draws, without pairs
    for _ in range(20):
        steps = page["walk"] + 0.01 * rng.standard_normal((2000, 256))
        values.append(np.cumsum(steps, axis=1).max(axis=1) / 16)
    values = np.concatenate(values)
    variance = np.var(values) / 1e-4
    near(q.variance_rate[0], math.hypot(q.stderr["variance"][0], variance * math.sqrt(2 / values.size)), variance)
    assert variance / q.first_order == pytest.approx(2, abs=0.1) and "the variance is about twice Γ" in said


# --- the square of a parameter ----------------------------------------------------------------------------------------
def test_the_square_of_a_parameter(page):
    a, n, p, said = 0.01, 100, page["square"], text(PAGE)
    for name, exact in {"odd": 4 * a / n, "even": 2 / n ** 2, "variance": 4 * a / n + 2 / n ** 2, "bias": 1 / n}.items():
        near(getattr(p, name), p.stderr[name], exact)
    errors = (np.concatenate([p.plus, p.minus]) - a) ** 2 * n
    assert n * (p.variance + p.bias ** 2) == pytest.approx(np.mean(errors), rel=1e-3)
    near(np.mean(errors), np.std(errors[:20_000] + errors[20_000:]) / 2 / math.sqrt(20_000), 4 * a + 3 / n)
    assert "is exactly 4a + 3/n = 0.07, and Γ gives 0.04" in said and n * p.first_order == pytest.approx(4 * a)


def test_the_sign_drawn_for_each_measurement(page):
    a, said = 0.01, text(PAGE)
    x, r = np.linspace(-14, 14, 200_001), math.sqrt(a)
    density = (np.exp(-(x - r) ** 2 / 2) + np.exp(-(x + r) ** 2 / 2)) / math.sqrt(8 * math.pi)
    score = x * np.tanh(r * x) / (2 * r) - 0.5
    bound = 1 / (np.sum(score ** 2 * density) * (x[1] - x[0]))
    assert f"The bound 1/J(a) is {bound:.2f} here, {bound / (4 * a):.0f} times 4a" in said
    errors = 100 * page["error"] ** 2
    near(np.mean(errors), np.std(errors) / math.sqrt(errors.size), 2 + 4 * a)
    assert "The exact value is 2 + 4a = 2.04" in said


# --- the graduation ---------------------------------------------------------------------------------------------------
def rounded(f, h, mean=0.0, down=False):
    """E f(Y rounded, Y) for Y ~ N(mean, 1), by the midpoint rule, with points that share the step h evenly."""
    y = (np.arange(-12 * 4000, 12 * 4000) + 0.5) * h / 4000 if h > 1 else (np.arange(-240_000, 240_000) + 0.5) * h / 2000
    w = np.exp(-(y - mean) ** 2 / 2)
    return np.sum(w * f(h * (np.floor(y / h) if down else np.round(y / h)), y)) / np.sum(w)


def test_a_gap_of_a_few_standard_errors_proves_nothing():
    """For F(x) = x, the variance is Γ at every size: these gaps, of 2.7 and 3.8 standard errors, are due to the draws alone."""
    for seed, low, high in ((0, 2, 3), (200, 3.5, 4)):
        p = packets.packet(lambda x: x, at=0.0, std=1.0, pairs=1000, seed=seed, vectorized=True)
        assert low < abs(p.variance - 1) / p.stderr["variance"] < high
    said = text(PAGE)
    assert "for two reasons: the random draws, whose effect the standard error measures, and the size of the error" in said
    assert "Where a result is further" not in said


def test_the_graduation():
    said = text(PAGE)
    for h, written in ((2, "0.9 % below h²/12 for h = 2"), (4, "35 % below for h = 4")):
        k = np.arange(1, 50)
        series = 12 / math.pi ** 2 * np.sum((-1.0) ** k / k ** 2 * np.exp(-2 * (math.pi * k / h) ** 2))
        assert rounded(lambda r, y: (r - y) ** 2, h) / (h ** 2 / 12) - 1 == pytest.approx(series, abs=1e-5)
        assert f"{-100 * series:.{1 if h == 2 else 0}f} % below" in written and written in said
        between = rounded(lambda r, y: (r - y) ** 2, h, h / 2) / (h ** 2 / 12) - 1               # the mean midway between two graduations
        assert between == pytest.approx(-series, rel=0.03) and "about as much above when the mean is midway" in said
    h, m = 0.1, 0.3                                                 # φ(y) = y³ + y², Y ~ N(0.3, 1)
    square = 9 * (m ** 4 + 6 * m ** 2 + 3) + 12 * (m ** 3 + 3 * m) + 4 * (m ** 2 + 1)
    assert rounded(lambda r, y: (r ** 3 + r ** 2 - y ** 3 - y ** 2) ** 2, h, m) == pytest.approx(h ** 2 / 12 * square, rel=0.01)
    assert rounded(lambda r, y: r ** 3 + r ** 2 - y ** 3 - y ** 2, h, m) == pytest.approx(h ** 2 / 24 * (6 * m + 2), rel=0.01)
    assert rounded(lambda r, y: r - y, h, m, down=True) == pytest.approx(-h / 2, rel=1e-3)


def test_a_noise_that_is_not_symmetric_is_refused():
    with pytest.raises(InputError, match="must be symmetric"):
        packets.packet(np.sin, at=1.0, std=0.1, distribution=Law.uniform(low=-1, high=0), vectorized=True)
    assert "`packets` refuses such a distribution" in text(PAGE)


# --- the sources ------------------------------------------------------------------------------------------------------
def test_the_sources_are_in_the_references():
    said, references = text(PAGE), text("references.md")
    cited = set(re.findall(r"\[([^\]]+)\]\(references\.md\)", said))
    assert cited == {"Bouleau 2003b", "Bouleau 2005", "Bouleau 2007", "Bouleau 2021", "Bouleau and Chorro 2004"}
    assert all(f"**{name}.**" in references for name in cited)
    for sentence in ("The statements are about the limit, so the second difference does not contradict them", "These are averages over Y"):
        assert sentence in said
