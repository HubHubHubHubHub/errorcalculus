"""The page *Lab work*: every block runs and prints what is written; the standard deviations against closed forms; what the page says
that ± 2 standard deviations hold, against simulations of the whole experiments with NumPy alone."""

import math
import warnings

import numpy as np
import pytest
from _pages import run, text

import errorcalculus as ec

PAGE = "lab-work.md"
T = text(PAGE)
N = 60_000                                                  # experiments: the coverage at 95 % is found to about 0.1 %


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ns, checked = run(PAGE)
    assert checked == 8
    return ns


@pytest.fixture(scope="module")
def scipy_page(page):
    pytest.importorskip("scipy")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ns, checked = run(PAGE, "py", dict(page))
    assert checked == 3
    return ns


def held(errors, std, k=2):
    return np.mean(np.abs(errors) <= k * std)


def test_the_table_of_student():
    stats = pytest.importorskip("scipy.stats")
    for n in (3, 5, 10):
        t = stats.t(n - 1)
        assert f"| {n} | {100 * (2 * t.cdf(1) - 1):.0f} % | {100 * (2 * t.cdf(2) - 1):.0f} % | {t.ppf(0.975):.1f} |" in T
    assert "| known | 68 % | 95 % | 2.0 |" in T
    assert "the 95 % become 92 % for these ten points" in T and round(2 * stats.t(8).cdf(2) - 1, 2) == 0.92
    assert "in 90 % of the cases only" in T and round(2 * stats.t(5).cdf(2) - 1, 2) == 0.9
    assert "for 95 %, multiply by 2.6" in T and round(stats.t(5).ppf(0.975), 1) == 2.6


# --- pendulum -------------------------------------------------------------------------------------------------------------
def test_the_pendulum(page):
    t10, g = page["t10"], page["g"]
    s = math.sqrt(np.sum((t10 - t10.mean()) ** 2) / 9) / math.sqrt(10)
    assert g.std == pytest.approx(g.value * math.hypot(2 * s / t10.mean(), 0.001 / math.sqrt(3) / 0.801), rel=1e-12)
    # the period of a swing of 10°: 1/M(1, cos(θ/2)), M the arithmetic-geometric mean
    a, b = 1.0, math.cos(math.radians(10) / 2)
    for _ in range(5):
        a, b = (a + b) / 2, math.sqrt(a * b)
    longer = 1 / a
    assert f"lengthen the period by {100 * (longer - 1):.2f} %" in T
    lower = g.value * (1 - 1 / longer ** 2)
    assert f"lowers g by {lower:.3f} m/s², more than the standard deviation" in T and lower > g.std


def test_what_the_interval_of_the_pendulum_holds():
    rng = np.random.default_rng(1)
    t10 = 20 * math.pi * math.sqrt(0.801 / 9.81) + 0.06 * rng.standard_normal((N, 10))
    length = 0.801 + 0.001 * rng.uniform(-1, 1, N)
    mean, s = t10.mean(axis=1), t10.std(axis=1, ddof=1) / math.sqrt(10)
    g = 4 * math.pi ** 2 * length / (mean / 10) ** 2
    cover = held(g - 9.81, g * np.hypot(2 * s / mean, 0.001 / math.sqrt(3) / length))
    assert cover == pytest.approx(0.93, abs=0.005) and "hold the true value in 93 % of the cases" in T


# --- capacitor ------------------------------------------------------------------------------------------------------------
def discharge_fit(y, t, sigma=None):
    """Gauss–Newton on (U0, τ) for many series; the standard deviation of τ, σ known or estimated from the residuals."""
    A, tau = np.full(len(y), 6.0), np.full(len(y), 14.7)
    for _ in range(12):
        e = np.exp(-t / tau[:, None])
        J = np.stack([e, A[:, None] * e * t / tau[:, None] ** 2], axis=-1)
        r = y - A[:, None] * e
        C = np.linalg.inv(np.einsum("nti,ntj->nij", J, J))
        step = np.einsum("nij,ntj,nt->ni", C, J, r)
        A, tau = A + step[:, 0], tau + step[:, 1]
    assert np.max(np.abs(step)) < 1e-6
    return tau, np.sqrt(C[:, 1, 1] * (np.sum(r ** 2, axis=1) / (len(t) - 2) if sigma is None else sigma ** 2))


def test_the_capacitor(scipy_page):
    ns = scipy_page
    tau, std = discharge_fit(ns["U"][None], ns["t"], 0.05)
    assert ns["half_life"].value == pytest.approx(math.log(2) * tau[0], rel=1e-6)
    assert ns["half_life"].std == pytest.approx(math.log(2) * std[0], rel=1e-4)
    assert ns["C"].std == pytest.approx(10 * tau[0] * math.hypot(std[0] / tau[0], 0.01 / math.sqrt(3)), rel=1e-4)
    assert (ns["U0"] * ec.exp(-12 / ns["tau"])).std > 0
    with pytest.raises(ec.UnsupportedOperationError, match="ec.exp"):
        math.exp(-12 / ns["tau"])


def test_what_the_interval_of_the_capacitor_holds():
    t = np.arange(0.0, 50.0, 5.0)
    y = 6 * np.exp(-t / 14.7) + 0.05 * np.random.default_rng(2).standard_normal((N // 3, 10))
    for sigma, cover, words in ((0.05, 0.955, "hold the true half-life in 95 % of the cases, because the noise is known"),
                                (None, 0.92, "the 95 % become 92 %")):
        tau, std = discharge_fit(y, t, sigma)
        assert held(tau - 14.7, std) == pytest.approx(cover, abs=0.007) and words in T


# --- peak -----------------------------------------------------------------------------------------------------------------
def tops(y, x):
    """The recipe of the page for many spectra, the derivatives written by hand: position, height, their standard deviations, and
    a over its own."""
    i = y.argmax(axis=1)
    P = np.linalg.pinv(np.vander(2.0 * np.arange(-3, 4), 3))
    a, b, c = np.take_along_axis(y, i[:, None] + np.arange(-3, 4), axis=1).dot(P.T).T
    of_position = np.stack([b / (2 * a ** 2), -1 / (2 * a), 0 * a], axis=1) @ P
    of_height = np.stack([b ** 2 / (4 * a ** 2), -b / (2 * a), 1 + 0 * a], axis=1) @ P
    return (x[i] - b / (2 * a), c - b ** 2 / (4 * a), *(0.01 * np.linalg.norm(d, axis=1) for d in (of_position, of_height)),
            a / (0.01 * np.linalg.norm(P[0])))


def test_the_peak(page):
    position, height, s1, s2, significance = (float(v[0]) for v in tops(page["y"][None], page["x"]))
    assert (page["position"].value, page["position"].std) == pytest.approx((position, s1), rel=1e-9)
    assert (page["height"].value, page["height"].std) == pytest.approx((height, s2), rel=1e-9)
    assert page["a"].value / page["a"].std == pytest.approx(significance, rel=1e-9)
    assert page["x"][page["y"].argmax()] == 532 and "The largest reading is at 532 nm" in T


@pytest.mark.parametrize("centre", [530.0, 530.5, 531.2])
def test_what_the_intervals_of_the_peak_hold(centre):
    """Gaussian peaks of the width of the page, wherever the centre lies between two abscissae; the window is chosen in each spectrum."""
    x = np.arange(500.0, 562.0, 2.0)
    y = 0.9 * np.exp(-0.5 * ((x - centre) / 12) ** 2) + 0.01 * np.random.default_rng(3).standard_normal((N, len(x)))
    position, height, s1, s2, significance = tops(y, x)
    assert held(position - centre, s1) == pytest.approx(0.95, abs=0.01) and "hold the true position in 95 % of the cases" in T
    assert held(height - 0.9, s2) == pytest.approx(0.95, abs=0.01) and np.mean(significance < -3) > 0.999
    assert round(2 * 12 * math.sqrt(2 * math.log(2))) == 28 and "(28 nm at half its height)" in T
    assert x[y.argmax(axis=1)].std() == pytest.approx(1.1, abs=0.05) and "varies by 1.1 nm from one experiment to the next" in T
    # a Gaussian fitted to all the readings: position not correlated with the height nor with the width, by symmetry
    whole = 0.01 / (0.9 * np.linalg.norm((x - centre) / 144 * np.exp(-0.5 * ((x - centre) / 12) ** 2)))
    assert np.median(s1) / whole == pytest.approx(3, abs=0.4) and "would be three times smaller" in T


def test_a_window_that_is_too_wide():
    """On the exact curve, a wide window lowers the top; the position moves if the peak is not symmetrical, and not otherwise."""
    u = np.arange(-40.0, 41.0, 2.0)

    def top(y, half):
        a, b, c = np.polyfit(u[abs(u) <= half], y[abs(u) <= half], 2)
        return -b / (2 * a), c - b ** 2 / (4 * a)

    symmetrical, skewed = np.exp(-0.5 * (u / 12) ** 2), np.exp(-0.5 * (u / np.where(u < 0, 9, 15)) ** 2)
    assert top(symmetrical, 20)[1] < top(symmetrical, 6)[1] < 1 + 1e-3 and abs(top(symmetrical, 20)[0]) < 1e-9
    assert top(skewed, 20)[0] > top(skewed, 6)[0] + 0.5
    assert "A window that is too wide flattens the top, and moves it if the peak is not symmetrical." in T


def test_argmax_in_wrap(page):
    """The reason that the page gives: a derivative of 0 between the jumps."""
    x = page["x"]
    q = ec.Model(order=1).input_array(page["y"], std=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ec.wrap(lambda v: x[np.argmax(v)], array_input=True)(q).std == 0.0
    assert "`ec.wrap` can only find a standard deviation of 0, which is wrong" in T


# --- calibration ----------------------------------------------------------------------------------------------------------
def test_the_calibration(page):
    """The usual formula, written out; the slope and the intercept without their covariance."""
    c, A, r = page["conc"], page["absorbance"], page["sample"]
    sxx = np.sum((c - c.mean()) ** 2)
    b = np.sum((c - c.mean()) * A) / sxx
    a = A.mean() - b * c.mean()
    s = math.sqrt(np.sum((A - a - b * c) ** 2) / 5)
    std = s / b * math.sqrt(1 / 3 + 1 / 7 + (r.mean() - A.mean()) ** 2 / (b ** 2 * sxx))
    assert (page["c0"].value, page["c0"].std) == pytest.approx(((r.mean() - a) / b, std), rel=1e-9)
    assert page["c1"].std == pytest.approx(math.hypot(std, 0.01 * page["c0"].value), rel=1e-9)
    apart = math.sqrt(s ** 2 / 3 + s ** 2 * (1 / 7 + c.mean() ** 2 / sxx) + page["c0"].value ** 2 * s ** 2 / sxx) / b
    assert f"as two independent inputs, they would give ± {apart:.3f}" in T


def test_what_the_intervals_of_the_calibration_hold():
    c, rng = np.arange(0.0, 14.0, 2.0), np.random.default_rng(4)
    A = 0.004 + 0.0712 * c + 0.005 * rng.standard_normal((N, 7))
    r = 0.004 + 0.0712 * 7.3 + 0.005 * rng.standard_normal((N, 3)).mean(axis=1)
    b = A @ (c - 6) / 112
    s = np.sqrt(np.sum((A - A.mean(axis=1)[:, None] - b[:, None] * (c - 6)) ** 2, axis=1) / 5)
    c0 = 6 + (r - A.mean(axis=1)) / b
    std = s / b * np.sqrt(1 / 3 + 1 / 7 + (c0 - 6) ** 2 / 112)
    assert held(c0 - 7.3, std) == pytest.approx(0.90, abs=0.006) and "in 90 % of the cases only" in T
    assert held(c0 - 7.3, std, 2.571) == pytest.approx(0.95, abs=0.006)
    true = 7.3 * (1 + 0.01 * rng.standard_normal(N))                             # the stock solution is not what its label says
    assert held(c0 - true, np.hypot(std, 0.01 * c0)) == pytest.approx(0.95, abs=0.006) and "For c1 they hold it in 95 %" in T


@pytest.mark.parametrize("result", ["g = 9.806 ± 0.023 m/s²", "the half-life is 10.18 ± 0.12 s, and C = 146.8 ± 2.0 µF",
                                    "the peak is at 531.27 ± 0.18 nm, and its absorbance is 0.899 ± 0.006",
                                    "the concentration is 7.31 ± 0.09 mg/L"])
def test_the_results_in_words_are_those_printed(result):
    """The numbers of each sentence, among the outputs that the first test checks (the height with one digit less)."""
    printed = T.replace("0.8988 ± 0.0057", "0.899 ± 0.006")
    for number in result.replace(",", "").split(" ± ")[1:]:
        assert printed.count("± " + number.split()[0]) >= 2
    assert "**Result:** " + result in T
