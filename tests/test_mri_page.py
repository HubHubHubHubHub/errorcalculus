"""The page on the magnitude of an MRI signal (docs/examples-mri.md): every block runs, every printed value is the one written, and the
numbers of the prose and of the table are checked against mpmath or a simulation."""

import re
import warnings

import numpy as np
import pytest
from _pages import run, text

import errorcalculus as ec
from errorcalculus.applications import mri

PAGE = "examples-mri.md"


@pytest.fixture(scope="module")
def page():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run(PAGE, stated=["signal = σ, 20 scans, 8 channels", "without signal, the mean of the square is 2σ²",
                                 "for g groups, (g − 1)/√g times the standard deviation"])


def test_every_printed_value_is_the_one_written(page):
    assert page[1] == 8


def test_the_table_of_the_first_order():
    mp = pytest.importorskip("mpmath")
    rows = re.findall(r"\| (\d) % \| (?:signal = )?([\d.]+) σ \| ([\d.]+) σ \| (\d+) σ \|", text(PAGE))
    assert [r[0] for r in rows] == ["5", "1"]

    def f(t):
        return mp.sqrt(mp.pi / 2) * mp.hyp1f1(-0.5, 1, -mp.mpf(t) ** 2 / 2)
    gaps = (lambda t: f(t) - t - 1 / (2 * mp.mpf(t)), lambda t: 1 / mp.sqrt(2 + mp.mpf(t) ** 2 - f(t) ** 2) - 1, lambda t: f(t) - t)
    with mp.workdps(30):
        for percent, *starts in rows:
            for gap, start in zip(gaps, starts):
                tolerance, t = int(percent) / 100, float(start)
                digit = 1 if start.isdigit() else 0.1                       # the smallest value with these digits (10 and 50: rounded)
                assert gap(t + digit / 20) < tolerance < gap(t - digit)
        assert f(0) == pytest.approx(1.25, abs=0.004)
        assert float(1 / mp.sqrt(11 - f(3) ** 2)) == pytest.approx(1.03, abs=0.005)


def test_the_second_order_term_of_the_variance():
    m = ec.Model(order=2)
    x = [m.input(3.0, std=1.0, bias=0.0), m.input(0.0, std=1.0, bias=0.0)]
    got = ec.compare.taylor2_variance(lambda a, b: ec.hypot(a, b), x)
    assert f"{getattr(got, 'variance', got):.3f}" == "1.056" and f"{mri.rice_variance(3.0, 1.0):.3f}" == "0.935"
    assert "it gives 1.056 for a signal of 3, and the exact variance is 0.935" in text(PAGE)


def test_the_corrected_signal(page):
    mean, sigma = page[0]["mean"], page[0]["sigma"]
    signal = mri.signal_from_mean(mean, sigma)
    assert round(mean.value - 60) == 16 and round((mean.value - 60) / mean.std) == 9
    rng = np.random.default_rng(11)
    R = np.hypot(60 + 40 * rng.standard_normal((4000, 400)), 40 * rng.standard_normal((4000, 400)))
    s = np.sqrt(40 ** 2 * rng.chisquare(4000, 4000) / 4000)                 # 2000 pixels of background, 2 parts each
    found = mri.signal_from_mean(R.mean(axis=1), s)
    assert found.mean() == pytest.approx(60, abs=0.05 + 3 * 2.4 / 4000 ** 0.5) and found.std() == pytest.approx(signal.std, rel=0.05)
    assert f"{found.mean():.1f}" == "60.0" and f"{found.std():.1f}" == "2.4" and sigma.std < 0.5
    assert "Over 4000 simulated images, the signals found have a mean of 60.0 and a standard deviation of 2.4." in text(PAGE)


def test_the_squares_of_short_integers_overflow():
    assert (np.array([200], dtype=np.int16) ** 2)[0] < 0 and "the squares taken below would overflow without a message" in text(PAGE)


def test_the_pixels_of_an_interpolated_image():
    """Zero filling by 2 in each direction: the noise fills the centred quarter of the Fourier plane."""
    rng, found, said = np.random.default_rng(8), [], []
    band = np.ix_(np.r_[0:12, 36:48], np.r_[0:12, 36:48])
    for _ in range(3000):
        k = np.zeros((48, 48), complex)
        k[band] = 40 / 24 * (rng.standard_normal((2, 24, 24)).T @ np.array([1, 1j]))
        r = abs(60 + 48 ** 2 * np.fft.ifft2(k))[:20, :20]
        found.append(r.mean())
        said.append(r.std(ddof=1) / 20)
    m = ec.Model(order=1)
    slope = mri.signal_from_mean(m.input(mri.rice_mean(60.0, 40.0), std=1.0), 40.0).std
    assert slope * np.mean(said) == pytest.approx(2.3, abs=0.05) and slope * np.std(found) == pytest.approx(4.5, abs=0.2)
    t = text(PAGE)
    assert "the error found is 2.3, and the true one 4.5" in t and "they count for about 100 independent pixels" in t
    assert "multiply each standard error by √(pixels/independent pixels)" in t


def test_the_jackknife_of_repeated_scans(page):
    """The same series, 4000 times: 20 scans, 100 independent values of the noise, each in 4 pixels, for the region and for the background."""
    ns, t = page[0], text(PAGE)
    assert ns["groups"].shape == (10, 2, 800) and ns["left_out"][3] == ns["corrected"](np.delete(ns["groups"], 3, axis=0))
    rng = np.random.default_rng(9)
    first, square = np.empty((4000, 10)), np.empty((4000, 10))               # of each group: 200 independent values
    for g in range(10):
        noise = 40 * rng.standard_normal((4, 4000, 200))
        first[:, g] = np.hypot(60 + noise[0], noise[1]).mean(axis=1)
        square[:, g] = (noise[2] ** 2 + noise[3] ** 2).mean(axis=1)

    def result(a, b):
        return mri.signal_from_mean(a, np.sqrt(b / 2))
    found = result(first.mean(axis=1), square.mean(axis=1))
    rest = result(*((v.sum(axis=1, keepdims=True) - v) / 9 for v in (first, square)))
    error = 9 / 10 ** 0.5 * rest.std(axis=1, ddof=1)
    scatter, announced = found.std(), np.mean(error ** 2) ** 0.5
    assert announced == pytest.approx(scatter, rel=0.04) and ns["error"] < scatter * (1 + 3 * 0.24)
    m = ec.Model(order=1)                                                    # the pixels taken as independent
    pixels = ns["groups"].reshape(-1, 800)
    wrong = mri.signal_from_mean(m.readings(pixels[:, :400].ravel()), ec.sqrt(m.readings(pixels[:, 400:].ravel() ** 2) / 2)).std
    assert wrong == pytest.approx(scatter / 2, rel=0.05)
    assert f"the results have a standard deviation of {scatter:.2f}, and this error is {announced:.2f} (root mean square)" in t
    assert f"It scatters by {100 * error.std() / error.mean():.0f} % from one series to the other, with 10 groups" in t
    assert f"With all the pixels taken as independent, it would be {wrong:.1f}." in t and ns["error"] > 1.3 * scatter


def test_the_jackknife_of_a_mean_is_that_of_readings(page):
    groups = page[0]["groups"][..., :400]
    left_out = [np.delete(groups, i, axis=0).mean() for i in range(10)]
    assert 9 / 10 ** 0.5 * np.std(left_out, ddof=1) == pytest.approx(ec.Model(order=1).readings(groups.mean(axis=(1, 2))).std, rel=1e-12)
    assert "For a plain mean, this error is that of `readings` for the averages of the groups." in text(PAGE)


def test_the_jackknife_when_the_scans_are_not_independent():
    """20 scans, 10 groups, a mean: the error (root mean square) against the scatter of the results. And a median, 10 groups of one."""
    rng, t = np.random.default_rng(14), text(PAGE)

    def compare(x, f=np.mean):
        left_out = np.stack([f(np.delete(x, slice(i, i + x.shape[1] // 10), axis=1), axis=1) for i in range(0, x.shape[1], x.shape[1] // 10)])
        return 9 / 10 ** 0.5 * left_out.var(axis=0, ddof=1).mean() ** 0.5 / f(x, axis=1).std()
    e = rng.standard_normal((20_000, 20))
    ar = e.copy()
    for i in range(1, 20):
        ar[:, i] = 0.8 * ar[:, i - 1] + 0.6 * e[:, i]
    assert compare(e) == pytest.approx(1, abs=0.02)
    assert compare(e + np.linspace(-1, 1, 20)) > 1.1 and compare(ar) < 0.8
    assert compare(e - 0.3 * e.mean(axis=1, keepdims=True)) > 1.3          # negative correlations
    assert compare(e[:, :10], np.median) > 1.2
    assert "a drift usually makes this error too large, and a positive correlation between the effects of different groups on the result makes it too small" in t
    assert "varies smoothly with the data: a corrected signal, a ratio, a fit, but not a median" in t


def test_the_error_of_each_pixel_of_an_image(page):
    """Numbers carry the error of σ only; the means of the scans as quantities give the error of each pixel."""
    rng, s, m = np.random.default_rng(15), page[0]["sigma"], page[0]["m"]
    scans = np.hypot(200 + 40 * rng.standard_normal((20, 20, 20)), 40 * rng.standard_normal((20, 20, 20)))
    numbers = mri.signal_from_mean(scans.mean(axis=0), s)
    pixels = mri.signal_from_mean(m.input_array(scans.mean(axis=0), std=scans.std(axis=0, ddof=1) / 20 ** 0.5, bias=0.0), s)
    assert pixels.std.mean() == pytest.approx(pixels.values.std(), rel=0.1) and numbers.std.max() < numbers.values.std() / 50
    assert "`m.input_array(means, std=errors, bias=0.0)`" in text(PAGE) and "numbers would carry the error of σ only" in text(PAGE)
    v, e = scans.mean(axis=0), scans.std(axis=0, ddof=1) / 20 ** 0.5             # one model for each row, σ declared again: the same errors
    for i in range(3):
        one = ec.Model(order=2)
        row = mri.signal_from_mean(one.input_array(v[i], std=e[i], bias=0.0), one.input(s.value, std=s.std, bias=s.bias, name="sigma"))
        np.testing.assert_allclose(row.std, pixels.std[i], rtol=1e-12)
        np.testing.assert_allclose(row.bias, pixels.bias[i], rtol=1e-9)
    assert 8 * (256 * 256) ** 2 == pytest.approx(34e9, rel=0.02)
    assert "takes 34 GB for 256 × 256 pixels, and nothing warns of it: use one model for each row, and declare σ in each" in text(PAGE)


def test_the_other_ways_to_get_sigma():
    row = re.findall(r"\| (its [^|]+|the standard deviation of the complex noise[^|]*) \| √([^|]+) = ([\d.]+) \|", text(PAGE))
    exact = {"(2 − π/2)": (2 - np.pi / 2) ** 0.5, "(π/2)": (np.pi / 2) ** 0.5, "2": 2 ** 0.5}
    assert len(row) == 3 and all(f"{exact[formula]:.3f}" == value for _, formula, value in row)
    rng = np.random.default_rng(3)
    z = 40 * (rng.standard_normal((2, 400_000)).T @ np.array([1, 1j]))
    got = [abs(z).std() / 0.655, abs(z).mean() / 1.253, np.mean(abs(z) ** 2) ** 0.5 / 1.414]
    assert got == pytest.approx([40] * 3, rel=5e-3)


def test_a_region_that_is_not_uniform():
    half = (mri.rice_mean(0.0, 1.0) + mri.rice_mean(2.0, 1.0)) / 2
    assert f"{mri.signal_from_mean(half, 1.0):.2f}" == "1.34"
    assert "half without signal and half at 2 σ, the result is 1.34 σ, and the mean of the signals is σ" in text(PAGE)


def test_the_norm_of_the_channels():
    ratios = [f"{mri.fitted_variance(8 ** 0.5, 1.0, n, coils=8).ratio:.3f}" for n in (5, 20, 80)]
    assert "it is √8 σ, and the ratios are {}, {} and {}".format(*ratios) in text(PAGE)


def test_sigma_estimated_from_the_same_scans():
    """One channel, a signal of σ, 5 scans: the whole procedure, from the scans."""
    rng = np.random.default_rng(12)
    x = 1 + rng.standard_normal((400_000, 5)) + 1j * rng.standard_normal((400_000, 5))
    centre = x.mean(axis=1)
    s = (np.sum(abs(x - centre[:, None]) ** 2, axis=1) / (2 * 4)) ** 0.5
    ratio = mri.rice_variance(abs(centre), s) / mri.rice_variance(1.0, 1.0)
    assert ratio.mean() == pytest.approx(1.03, abs=0.005) and ratio.std() == pytest.approx(0.44, abs=0.01)
    help_ = " ".join(mri.fitted_variance.__doc__.split())
    for said in (text(PAGE), help_):
        assert "1.03 instead of 1.05" in said and "44 %" in said and "adds to" not in said


def test_the_mean_of_complex_scans():
    """n complex scans averaged before the magnitude: σ/√n, and the bias σ²/(2 signal) divided by n."""
    rng = np.random.default_rng(10)
    for n in (4, 16):
        z = 6 + (rng.standard_normal((200_000, n, 2)) @ np.array([1, 1j])).mean(axis=1)
        assert z.real.std() == pytest.approx(n ** -0.5, rel=0.01)
        r = abs(z)
        assert r.mean() == pytest.approx(mri.rice_mean(6.0, n ** -0.5), abs=4 * r.std() / 200_000 ** 0.5)
        assert n * (mri.rice_mean(6.0, n ** -0.5) - 6) == pytest.approx(1 / 12, rel=0.01)
    assert "σ is then divided by √n, and the bias σ²/(2 signal) by n" in text(PAGE)


def test_a_phase_that_drifts():
    d = np.random.default_rng(6).normal(0, 0.5, 400_000)
    assert abs(np.exp(1j * d).mean()) == pytest.approx(np.exp(-0.5 ** 2 / 2), abs=0.003) and "by exp(−d²/2), for many scans" in text(PAGE)
    assert abs(np.exp(1j * d.reshape(-1, 2)).mean(axis=1)).mean() == pytest.approx(0.94, abs=0.003)            # two scans: not 0.88
    assert "normal phases of standard deviation d, in radians, independent from one scan to the next" in text(PAGE)


def test_the_fitted_model():
    t = text(PAGE)
    assert mri.fitted_variance(1.0, 1.0, 5, coils=8).ratio == pytest.approx(1.69, abs=0.005) and "too large by 69 %" in t
    assert mri.fitted_variance(1.5, 1.0, 20).ratio > 1 > mri.fitted_variance(1.7, 1.0, 20).ratio and "near a signal of 1.6 σ" in t
    shown = [mri.fitted_variance(s, 1.0, n).ratio for s in (1.0, 2.0, 3.0, 5.0) for n in (5, 20, 80)]
    assert max(abs(r - 1) for r in shown) < 0.05 and f"{mri.fitted_variance(0.0, 1.0, 5).ratio:.2f}" == "1.17"
    assert "With one channel the ratio is within 5 % of 1 for these signals, but it is 1.17 without signal for 5 scans." in t
    excess = [n * (mri.fitted_variance(1.0, 1.0, n, coils=8).ratio - 1) for n in (1000, 4000)]
    assert excess[0] == pytest.approx(excess[1], rel=0.01)


def test_one_series_can_fall_on_the_other_side():
    """A signal of σ, 5 scans: the share of the series whose variance is below the true one."""
    rng, share = np.random.default_rng(13), []
    for coils in (1, 8):
        c = rng.standard_normal((200_000, coils, 2)) @ np.array([1, 1j]) / 5 ** 0.5
        c[:, 0] += 1
        norm = np.linalg.norm(c, axis=1)
        actual = mri.rice_variance(abs(c[:, 0]) / norm, 1.0) if coils > 1 else mri.rice_variance(1.0, 1.0)
        share.append(np.mean(mri.rice_variance(norm, 1.0) < actual))
    assert f"{share[0]:.2f}" == "0.41" and share[1] < 1e-3
    assert "for a signal of σ and 5 scans, 41 % of the series give a variance below the true one with one channel, and fewer than one in 1000 with 8" in text(PAGE)


def test_the_sample_variance_with_one_channel():
    """Unbiased for 5 scans and a signal of σ, where the fitted model gives 5 % too much."""
    rng = np.random.default_rng(2)
    r = np.hypot(1 + rng.standard_normal((400_000, 5)), rng.standard_normal((400_000, 5)))
    v = r.var(axis=1, ddof=1)
    assert v.mean() == pytest.approx(mri.rice_variance(1.0, 1.0), abs=4 * v.std() / 400_000 ** 0.5)


def test_the_mean_of_the_solutions_that_exist_is_too_large():
    """Averages of 25 pixels, signal of σ/2: a part of them is below the noise, the mean of the others is too large."""
    rng = np.random.default_rng(4)
    r = np.hypot(0.5 + rng.standard_normal((20_000, 25)), rng.standard_normal((20_000, 25))).mean(axis=1)
    found = mri.signal_from_mean(r, 1.0, below="nan")
    assert 0.1 < np.mean(np.isnan(found)) < 0.5 and np.nanmean(found) > 0.6
    r = np.hypot(2 + rng.standard_normal((400_000, 4)), rng.standard_normal((400_000, 4))).mean(axis=1)
    few = mri.signal_from_mean(r, 1.0, below="nan")                      # 1 % of NaN: another bias is larger
    assert 0 < np.mean(np.isnan(few)) < 0.02 and np.nanmean(few) < 2 - 0.01
    assert "If the mean and σ are both numbers, `below=\"nan\"` gives NaN there instead, and a mean that ignores these NaN is biased, upwards if they are many" in text(PAGE)


def test_what_the_page_says_of_its_limits():
    for sentence in ("not against measurements on a scanner", "σ must be the same in the region and in the background",
                     "do not combine them as independent quantities", "They are means over the series of scans"):
        assert sentence in text(PAGE)


def test_a_text_is_not_a_signal():
    for call in (lambda: mri.rice_mean(np.array("3", dtype=object), 1.0), lambda: mri.rice_mean("3", 1.0), lambda: mri.rice_mean([3.0], "1"), lambda: mri.fitted_variance("3", 1.0, 4)):
        with pytest.raises(ec.InputError, match="text"):
            call()
