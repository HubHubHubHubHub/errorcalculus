"""The page *Lab work*: every section runs alone and prints what is written; the standard deviations against closed forms; what the page says
that ± 2 standard deviations hold, against simulations of the whole experiments with NumPy alone."""

import math
import re
import warnings

import numpy as np
import pytest
from _pages import DOCS, FENCE, run, text

import errorcalculus as ec

PAGE = "lab-work.md"
T = text(PAGE)
SECTIONS = {s.split("\n")[0]: s for s in (DOCS / PAGE).read_text(encoding="utf-8").split("\n## ") if FENCE.search(s)}
N = 60_000                                                  # experiments: the coverage at 95 % is found to about 0.1 %


@pytest.fixture(scope="module")
def alone(tmp_path_factory):
    """Runs one section in a namespace of its own, warnings as errors; compares what it prints; returns the namespace."""
    done = {}

    def run_alone(word, checked, language="python"):
        if word not in done:
            (title,) = (s for s in SECTIONS if word in s)
            file = tmp_path_factory.mktemp("section") / "section.md"
            file.write_text(SECTIONS[title], encoding="utf-8")
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                done[word] = run(file, language)
        assert done[word][1] == checked
        return done[word][0]
    return run_alone


@pytest.fixture
def ohm(alone):
    return alone("What to declare", 2)


@pytest.fixture
def pendulum(alone):
    return alone("pendulum", 3)


@pytest.fixture
def calibration(alone):
    return alone("calibration", 2)


@pytest.fixture
def capacitor(alone):
    pytest.importorskip("scipy")
    return alone("capacitor", 3, "py")


@pytest.fixture
def peak(alone):
    return alone("peak", 3)


def test_every_section_with_code_is_run():
    """One fixture above for each of them; each has one block, and imports what it uses."""
    assert [s.split(":")[0].split(",")[0] for s in SECTIONS] == ["What to declare", "A pendulum", "A calibration line", "A capacitor", "A peak"]
    for section in SECTIONS.values():
        (code,) = (b for kind, b in FENCE.findall(section) if kind.startswith("py"))
        assert code.startswith("import numpy as np\nimport errorcalculus as ec\n")


def held(errors, std, k=2):
    return np.mean(np.abs(errors) <= k * std)


def test_the_table_of_student():
    stats = pytest.importorskip("scipy.stats")
    for n in (3, 5, 10):
        t = stats.t(n - 1)
        assert f"| {n} | {100 * (2 * t.cdf(1) - 1):.0f} % | {100 * (2 * t.cdf(2) - 1):.0f} % | {t.ppf(0.975):.1f} |" in T
    assert "| known | 68 % | 95 % | 2.0 |" in T
    # after a fit, ν = points − parameters degrees of freedom: the line n = ν + 1
    assert "read the first table at n = points − parameters + 1" in T
    assert "| 95 %; 92 % |" in T and round(2 * stats.t(8).cdf(2) - 1, 2) == 0.92
    assert "| 90 % (for 95 %, multiply by 2.6) |" in T and round(2 * stats.t(5).cdf(2) - 1, 2) == 0.9
    assert round(stats.t(5).ppf(0.975), 1) == 2.6


@pytest.mark.parametrize("share", [0.9, 0.5])
def test_the_factor_for_a_mean_of_five_and_another_input(share):
    """``share``: the part of the variance that comes from the mean."""
    rng, a, b = np.random.default_rng(6), math.sqrt(share), math.sqrt(1 - share)
    y = rng.standard_normal((N, 5)) * a * math.sqrt(5)
    error = y.mean(axis=1) + b * rng.standard_normal(N)
    factor = np.quantile(np.abs(error) / np.sqrt(y.var(axis=1, ddof=1) / 5 + b * b), 0.95)
    assert 2.0 < factor < 2.75 and "the right factor is smaller, but not below 2" in T


# --- what to declare --------------------------------------------------------------------------------------------------------
def test_ohm(ohm):
    I, U = ohm["current"], ohm["voltage"]
    d = I - I.mean()
    b = d @ U / (d @ d)
    s = math.sqrt(np.sum((U - U.mean() - b * d) ** 2) / 6 / (d @ d))
    assert (ohm["slope"].value, ohm["slope"].std) == pytest.approx((b, s), rel=1e-9)
    R = ohm["slope"] * ohm["voltmeter"] / ohm["ammeter"]
    assert R.std == pytest.approx(b * math.sqrt((s / b) ** 2 + (0.005 ** 2 + 0.01 ** 2) / 3), rel=1e-9)


def test_the_lens():
    """1/f = 1/p + 1/q: ∂f/∂p = f²/p², ∂f/∂q = f²/q²; the position of the lens is in p and, with the other sign, in q."""
    p, q = 0.30, 0.60
    f = p * q / (p + q)
    u, v = (f / p) ** 2, (f / q) ** 2
    apart, right = 2 * math.hypot(u, v), 2 * math.sqrt(u ** 2 + (u - v) ** 2 + v ** 2)                                  # mm
    assert f"a standard deviation of {right:.2f} mm. p and q declared apart would give {apart:.2f} mm with 2 mm on each" in T
    assert f"and {apart * math.sqrt(2):.2f} mm with 2√2 mm, that of a difference" in T
    m = ec.Model(order=1)
    source, lens, screen = (m.input(x, std=0.002) for x in (0.0, p, p + q))
    P, Q = lens - source, screen - lens
    assert 1000 * (P * Q / (P + Q)).std == pytest.approx(right, rel=1e-12)


def test_the_mistakes_without_a_message(pendulum, capacitor):
    from scipy.optimize import curve_fit

    assert f"{ec.Model(order=1).input(1.4, std=0.0003):.3f}" == "1.400 ± 0.000"
    ns, noise = capacitor, np.full(10, 0.05)
    std = {}
    for name, options in (("both", {"sigma": noise, "absolute_sigma": True}), ("sigma", {"sigma": noise}), ("absolute", {"absolute_sigma": True})):
        popt, pcov = curve_fit(ns["discharge"], ns["t"], ns["U"], p0=[6, 10], **options)
        std[name] = ec.Model(order=1).fitted(popt, pcov)[1].std
        swapped = ec.Model(order=1).fitted(popt, pcov, names=["tau", "U0"])
        assert swapped[0].value == popt[0]                                   # U0, under the name of tau
    assert std["sigma"] > 1.05 * std["both"] and std["absolute"] == pytest.approx(20 * std["both"], rel=1e-3)
    assert "only one of `sigma=` and `absolute_sigma=True`" in T
    box = re.search(r"```{warning}\n(.*?)```", (DOCS / PAGE).read_text(encoding="utf-8"), re.S).group(1)
    assert box.count("\n- ") == 5 == box.count("\n") - 1


# --- pendulum -------------------------------------------------------------------------------------------------------------
def test_the_pendulum(pendulum):
    t10, g = pendulum["t10"], pendulum["g"]
    s = math.sqrt(np.sum((t10 - t10.mean()) ** 2) / 9) / math.sqrt(10)
    assert g.std == pytest.approx(g.value * math.hypot(2 * s / t10.mean(), 0.001 / math.sqrt(3) / 0.801), rel=1e-12)
    # ν = u⁴/Σ(uᵢ⁴/νᵢ), the ruler being known; the factor and the shares that the page prints
    timing = 2 * s / t10.mean() * g.value
    assert g.df == pytest.approx(9 * (g.std / timing) ** 4, rel=1e-9) and "Timing makes 90 % of the variance" in T
    assert round(100 * (timing / g.std) ** 2) == 90 and "`interval` computes it, as for the pendulum below" in T
    # the period of a swing of 10°: 1/M(1, cos(θ/2)), M the arithmetic-geometric mean
    a, b = 1.0, math.cos(math.radians(10) / 2)
    for _ in range(5):
        a, b = (a + b) / 2, math.sqrt(a * b)
    longer = 1 / a
    assert f"swings of ± 10°, for which the formula is not exact, lengthen the period by {100 * (longer - 1):.2f} %" in T
    lower = g.value * (1 - 1 / longer ** 2)
    assert f"lower g by {lower:.3f} m/s², more than the standard deviation" in T and lower > g.std


def test_comparing(pendulum):
    d = pendulum["d"]
    assert d.std == pendulum["g"].std and "The difference d is 0.2 standard deviations from 0" in T
    m = ec.Model(order=1)
    g1, g2 = m.input(9.8, std=0.1), m.input(9.8, std=0.1)
    assert (g1 == g2) is False and (g1 - g2).std == pytest.approx(0.1 * math.sqrt(2), rel=1e-12)


def test_what_the_interval_of_the_pendulum_holds():
    rng = np.random.default_rng(1)
    t10 = 20 * math.pi * math.sqrt(0.801 / 9.81) + 0.06 * rng.standard_normal((N, 10))
    length = 0.801 + 0.001 * rng.uniform(-1, 1, N)
    mean, s = t10.mean(axis=1), t10.std(axis=1, ddof=1) / math.sqrt(10)
    g = 4 * math.pi ** 2 * length / (mean / 10) ** 2
    cover = held(g - 9.81, g * np.hypot(2 * s / mean, 0.001 / math.sqrt(3) / length))
    assert cover == pytest.approx(0.93, abs=0.005) and "| g | estimated from 10 readings | 93 % |" in T


# --- capacitor ------------------------------------------------------------------------------------------------------------
def discharge_fit(y, t, sigma=None, constant=False):
    """Gauss–Newton on (U0, τ), or (U0, τ, c), for many series; τ, its standard deviation (σ known, or estimated from the residuals), and
    the sum of the squares of the residuals."""
    A, tau, c = np.full(len(y), 6.0), np.full(len(y), 14.7), np.zeros(len(y))
    for _ in range(25):
        e = np.exp(-t / tau[:, None])
        J = np.stack([e, A[:, None] * e * t / tau[:, None] ** 2] + [np.ones_like(e)] * constant, axis=-1)
        r = y - A[:, None] * e - c[:, None]
        C = np.linalg.inv(np.einsum("nti,ntj->nij", J, J))
        step = np.einsum("nij,ntj,nt->ni", C, J, r)
        A, tau = A + step[:, 0], tau + step[:, 1]
        c = c + step[:, 2] if constant else c
    assert np.max(np.abs(step)) < 1e-6
    squares = np.sum(r ** 2, axis=1)
    return tau, np.sqrt(C[:, 1, 1] * (squares / (len(t) - 2) if sigma is None else sigma ** 2)), squares


def test_the_capacitor(capacitor):
    ns = capacitor
    tau, std, squares = discharge_fit(ns["U"][None], ns["t"], 0.05)
    assert (ns["tau"].value, ns["tau"].std) == pytest.approx((tau[0], std[0]), rel=1e-4)
    assert round(squares[0] / 0.05 ** 2, 1) == 9.3 and "to be compared with points − parameters, 8" in T
    at_12 = ns["discharge"](12, ns["U0"], ns["tau"])
    U0 = ns["U0"].value
    gradient = np.array([1.0, 12 * U0 / tau[0] ** 2]) * math.exp(-12 / tau[0])
    assert at_12.std == pytest.approx(math.sqrt(gradient @ ns["pcov"] @ gradient), rel=1e-6)


T10 = np.arange(0.0, 50.0, 5.0)
CLEAN = 6 * np.exp(-T10 / 14.7)


def test_what_the_interval_of_the_capacitor_holds():
    y = CLEAN + 0.05 * np.random.default_rng(2).standard_normal((N // 3, 10))
    for sigma, cover in ((0.05, 0.955), (None, 0.92)):
        tau, std, _ = discharge_fit(y, T10, sigma)
        assert held(tau - 14.7, std) == pytest.approx(cover, abs=0.007)
    assert "| half-life | known; estimated from the 10 points | 95 %; 92 % |" in T


def test_what_the_sum_of_squares_does_not_see():
    """An offset of 0.05 V, equal to the noise; readings whose errors are correlated (0.7 from one to the next)."""
    noise = np.random.default_rng(5).standard_normal((N // 3, 10))
    y = CLEAN + 0.05 + 0.05 * noise
    tau, std, squares = discharge_fit(y, T10, 0.05)
    assert held(tau - 14.7, std) == pytest.approx(0.56, abs=0.01) and "hold the true half-life in 56 % of the cases" in T
    assert np.mean(squares) / 0.05 ** 2 == pytest.approx(8.9, abs=0.1) and "it is 8.9 on average" in T
    tau, std, _ = discharge_fit(y, T10, 0.05, constant=True)                                 # the remedy
    assert held(tau - 14.7, std) == pytest.approx(0.95, abs=0.015)
    for k in range(1, 10):
        noise[:, k] = 0.7 * noise[:, k - 1] + math.sqrt(1 - 0.49) * noise[:, k]
    tau, std, squares = discharge_fit(CLEAN + 0.05 * noise, T10, 0.05)
    assert held(tau - 14.7, std) < 0.82 and np.mean(squares) / 0.05 ** 2 < 6                 # χ² looks better than it should


# --- peak -----------------------------------------------------------------------------------------------------------------
def tops(y, x, k=3):
    """The recipe of the page for many spectra (2k + 1 readings), the derivatives written by hand: position, height, their standard
    deviations, and a over its own."""
    i = y.argmax(axis=1)
    P = np.linalg.pinv(np.vander(2.0 * np.arange(-k, k + 1), 3))
    a, b, c = np.take_along_axis(y, i[:, None] + np.arange(-k, k + 1), axis=1).dot(P.T).T
    of_position = np.stack([b / (2 * a ** 2), -1 / (2 * a), 0 * a], axis=1) @ P
    of_height = np.stack([b ** 2 / (4 * a ** 2), -b / (2 * a), 1 + 0 * a], axis=1) @ P
    return (x[i] - b / (2 * a), c - b ** 2 / (4 * a), *(0.01 * np.linalg.norm(d, axis=1) for d in (of_position, of_height)),
            a / (0.01 * np.linalg.norm(P[0])))


def spectra(centre, sigma=12.0):
    x = np.arange(480.0, 582.0, 2.0)
    return x, 0.9 * np.exp(-0.5 * ((x - centre) / sigma) ** 2) + 0.01 * np.random.default_rng(3).standard_normal((N, len(x)))


def test_the_peak(peak):
    position, height, s1, s2, significance = (float(v[0]) for v in tops(peak["y"][None], peak["x"]))
    a, b, c = (peak[k] for k in "abc")
    q, h = peak["x"][peak["i"]] - b / (2 * a), c - b ** 2 / (4 * a)
    assert (q.value, q.std) == pytest.approx((position, s1), rel=1e-9) and (h.value, h.std) == pytest.approx((height, s2), rel=1e-9)
    assert a.value / a.std == pytest.approx(significance, rel=1e-9) and "a negative by three standard deviations at least (here, ten)" in T


@pytest.mark.parametrize("centre", [530.0, 530.5, 531.2])
def test_what_the_intervals_of_the_peak_hold(centre):
    """Gaussian peaks of the width of the page, wherever the centre lies between two abscissae; the window is chosen in each spectrum."""
    x, y = spectra(centre)
    position, height, s1, s2, significance = tops(y, x)
    assert held(position - centre, s1) == pytest.approx(0.95, abs=0.01) and "| position of the peak | known | 95 % |" in T
    assert held(height - 0.9, s2) == pytest.approx(0.95, abs=0.01) and np.mean(significance < -3) > 0.999
    assert x[y.argmax(axis=1)].std() == pytest.approx(1.1, abs=0.05) and "it varies by 1.1 nm between experiments" in T


def test_the_peak_when_its_noise_is_not_known(peak):
    """The variant of the introduction, in the code of the section: the same peak, and the noise estimated from the residuals."""
    assert "if the noise of the peak is not known, write `cov=True` alone, without `w`" in T
    (code,) = (b for _, b in FENCE.findall(next(s for s in SECTIONS.values() if s.startswith("A peak"))))
    known = 'w=np.full(7, 1 / 0.010), cov="unscaled"'
    assert code.count(known) == 1
    ns = {}
    exec(code.replace(known, "cov=True").replace("print(", "str("), ns)
    a, b, c = np.polyfit(ns["x"][ns["near"]], ns["y"][ns["near"]], 2)
    s = math.sqrt(np.sum((ns["y"][ns["near"]] - np.polyval([a, b, c], ns["x"][ns["near"]])) ** 2) / 4)
    for name in "abc":
        assert ns[name].value == pytest.approx(peak[name].value, rel=1e-9)
        assert ns[name].std == pytest.approx(peak[name].std * s / 0.010, rel=1e-5)


def test_the_width_of_the_window():
    """Half of the width at half height is a limit for the position, whatever the width; a window as wide as the peak is wrong."""
    width = 2 * math.sqrt(2 * math.log(2))
    assert round(12 * width) == 28 and "(here, 12 nm for 28 nm)" in T
    for full, k in ((28, 3), (20, 2), (56, 7)):
        x, y = spectra(530.3, full / width)
        position, height, s1, s2, _ = tops(y, x, k)
        assert 4 * k / full <= 0.5 and held(position - 530.3, s1) > 0.93 and held(height - 0.9, s2) > 0.93
    cover = []
    for centre in (530.0, 530.5, 531.0, 531.5):                               # from an abscissa to the middle of two, and back
        x, y = spectra(centre, 28 / width)
        position, height, s1, s2, _ = tops(y, x, 7)
        cover.append(held(position - centre, s1))
        assert held(height - 0.9, s2) < 0.01 and "and the true height almost never" in T
    assert 0.55 < min(cover) < 0.6 and 0.7 < max(cover) < 0.75 and cover[1] == pytest.approx(cover[3], abs=0.01)
    assert "in 55 to 75 % of the cases, depending on where the top falls between two abscissae" in T
    low = []
    for points in (7, 15, 201):                                              # at the limit, on the exact curve
        u = np.linspace(-width / 4, width / 4, points)
        assert 0.1 <= round(100 * (1 - np.polyfit(u, np.exp(-u ** 2 / 2), 2)[2]), 1) <= 0.2
        v = np.linspace(-0.5, 0.5, points)                                   # in units of the half width at half height
        low.append(round(100 * (1 - np.polyfit(v, 1 / (1 + v ** 2), 2)[2]), 1))
    assert "the height of a Gaussian peak is 0.1 to 0.2 % too low" in T
    assert f"that of a Lorentzian one, whose wings are wide, {min(low)} to {max(low)} %" in T


def test_argmax_in_wrap(peak):
    """The reason that the page gives: a derivative of 0 between the jumps."""
    x = peak["x"]
    q = ec.Model(order=1).input_array(peak["y"], std=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ec.wrap(lambda v: x[np.argmax(v)], array_input=True)(q).std == 0.0
    assert "`ec.wrap` can only find a standard deviation of 0" in T


# --- calibration ----------------------------------------------------------------------------------------------------------
def test_the_calibration(calibration):
    """The usual formula, written out; the slope and the intercept without their covariance."""
    c, A, r = calibration["conc"], calibration["absorbance"], calibration["sample"]
    sxx = np.sum((c - c.mean()) ** 2)
    b = np.sum((c - c.mean()) * A) / sxx
    a = A.mean() - b * c.mean()
    s = math.sqrt(np.sum((A - a - b * c) ** 2) / 5)
    std = s / b * math.sqrt(1 / 3 + 1 / 7 + (r.mean() - A.mean()) ** 2 / (b ** 2 * sxx))
    assert (calibration["c0"].value, calibration["c0"].std) == pytest.approx(((r.mean() - a) / b, std), rel=1e-9)
    assert calibration["c1"].std == pytest.approx(math.hypot(std, 0.01 * calibration["c0"].value), rel=1e-9)
    apart = math.sqrt(s ** 2 / 3 + s ** 2 * (1 / 7 + c.mean() ** 2 / sxx) + calibration["c0"].value ** 2 * s ** 2 / sxx) / b
    assert f"as two independent inputs, they would give c0 ± {apart:.3f}" in T


def test_what_the_intervals_of_the_calibration_hold():
    c, rng = np.arange(0.0, 14.0, 2.0), np.random.default_rng(4)
    A = 0.004 + 0.0712 * c + 0.005 * rng.standard_normal((N, 7))
    r = 0.004 + 0.0712 * 7.3 + 0.005 * rng.standard_normal((N, 3)).mean(axis=1)
    b = A @ (c - 6) / 112
    s = np.sqrt(np.sum((A - A.mean(axis=1)[:, None] - b[:, None] * (c - 6)) ** 2, axis=1) / 5)
    c0 = 6 + (r - A.mean(axis=1)) / b
    std = s / b * np.sqrt(1 / 3 + 1 / 7 + (c0 - 6) ** 2 / 112)
    assert held(c0 - 7.3, std) == pytest.approx(0.90, abs=0.006) and "| c0, without the stock solution | estimated from 7 points | 90 %" in T
    assert held(c0 - 7.3, std, 2.571) == pytest.approx(0.95, abs=0.006)
    true = 7.3 * (1 + 0.01 * rng.standard_normal(N))                             # the stock solution is not what its label says
    assert held(c0 - true, np.hypot(std, 0.01 * c0)) == pytest.approx(0.95, abs=0.006) 


def test_the_results_in_words_are_those_printed():
    """Every number with its ± in a sentence is printed by the code of the same section."""
    results = 0
    for section in SECTIONS.values():
        code = "".join(b for _, b in FENCE.findall(section))
        words = re.sub(r"\s+", " ", re.search(r"(?:\*\*Result:\*\*|R = ).*?(?:\n\n|\. )", section, re.S).group())
        for number in re.findall(r"[\d.]+ ± [\d.]+\d", words):
            assert number in code
            results += 1
    assert results == 7
