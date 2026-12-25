"""applications.mri: the moments of a magnitude, their inverse, their use on quantities, the variance of a fitted distribution.

Oracles, without the library: the confluent hypergeometric form in mpmath, the integral of the density, derivatives by mpmath,
simulated coils, the expansion in 1/n, and a mixture of Poisson, gamma and beta distributions (values computed once by SciPy)."""

import math
import sys

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus.applications import mri

try:
    import mpmath as mp
except ImportError:
    mp = None
needs_mpmath = pytest.mark.skipif(mp is None, reason="needs mpmath")
RATIOS = [0.0, 1e-6, 0.03, 0.5, 1.0, 2.2, 4.0, 7.0, 9.99, 10.01, 13.0, 40.0, 1e3, 1e6]


def exact_mean(signal, sigma):
    return sigma * mp.sqrt(mp.pi / 2) * mp.hyp1f1(-0.5, 1, -(signal / sigma) ** 2 / 2)


def exact(signal, sigma):
    """Mean and variance, with 40 digits."""
    with mp.workdps(40):
        a, s = mp.mpf(signal), mp.mpf(sigma)
        m = exact_mean(a, s)
        return float(m), float(a * a + 2 * s * s - m * m)


# --- moments -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ratio", RATIOS)
@needs_mpmath
def test_mean_and_variance_against_the_hypergeometric_form(ratio):
    for sigma in (1.0, 0.3):
        mean, variance = exact(ratio * sigma, sigma)
        assert mri.rice_mean(ratio * sigma, sigma) == pytest.approx(mean, rel=1e-14)
        assert mri.rice_variance(ratio * sigma, sigma) == pytest.approx(variance, rel=1e-13)


@pytest.mark.parametrize("signal, sigma", [(0.0, 1.0), (0.8, 1.3), (6.0, 2.0), (33.0, 3.0)])
@needs_mpmath
def test_moments_against_the_integral_of_the_density(signal, sigma):
    def moment(k):
        def f(r):
            return (r ** (k + 1) / sigma ** 2 * mp.exp(-(r * r + signal ** 2) / (2 * sigma ** 2))
                    * mp.besseli(0, r * signal / sigma ** 2))
        return mp.quad(f, mp.linspace(max(0, signal - 14 * sigma), signal + 14 * sigma, 15))
    with mp.workdps(20):
        assert float(moment(0)) == pytest.approx(1, rel=1e-14)
        m1, m2 = moment(1), moment(2)
        assert mri.rice_mean(signal, sigma) == pytest.approx(float(m1), rel=1e-13)
        assert mri.rice_second_moment(signal, sigma) == pytest.approx(float(m2), rel=1e-13)
        assert mri.rice_variance(signal, sigma) == pytest.approx(float(m2 - m1 * m1), rel=1e-12)


def test_moments_against_values_of_mpmath():
    for ratio, mean, variance in ((1.0, 1.5485724605511453, 0.6019233344225713), (6.0, 6.08393860010801, 0.9856911101157891),
                                  (20.0, 20.02501568405722, 0.9987468532624292)):
        assert mri.rice_mean(ratio, 1.0) == pytest.approx(mean, rel=1e-14)
        assert mri.rice_variance(ratio, 1.0) == pytest.approx(variance, rel=1e-12)
        assert mri.signal_from_mean(2 * mean, 2.0) == pytest.approx(2 * ratio, rel=1e-13)


def test_without_signal_and_with_a_large_one():
    assert mri.rice_mean(0.0, 2.0) == pytest.approx(2 * math.sqrt(math.pi / 2), rel=1e-14)
    assert mri.rice_variance(0, 2) == pytest.approx(4 * (2 - math.pi / 2), rel=1e-14)
    assert mri.rice_variance(1e9, 1.0) == 1.0 and mri.rice_mean(1e9, 1.0) == 1e9


def test_arrays():
    signal = np.array([[0.0, 1.0, 12.0], [3.0, 9.0, 50.0]])
    sigma = np.array([1.0, 0.5, 1.0])
    for f in (mri.rice_mean, mri.rice_second_moment, mri.rice_variance):
        r = f(signal, sigma)
        assert r.shape == (2, 3) and r.dtype == float
        assert all(r[i, j] == pytest.approx(f(signal[i, j], sigma[j]), rel=1e-13) for i in range(2) for j in range(3))
        assert isinstance(f(1, 2), float) and f([1, 2], 1).shape == (2,)
    back = mri.signal_from_mean(mri.rice_mean(signal, sigma), sigma)
    assert back.shape == (2, 3) and np.allclose(back, signal, rtol=1e-13, atol=1e-6)
    assert signal[0, 1] == 1.0 and isinstance(mri.signal_from_mean(3, 1), float)


def test_scipy_is_not_needed(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    assert mri.fitted_variance(mri.signal_from_mean(mri.rice_mean(1.0, 1.0), 1.0), 1.0, 5, coils=2).ratio > 1


# --- the signal from the mean ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ratio", [0.02, 0.4, 1.0, 3.0, 9.99, 10.01, 60.0, 1e4])
@needs_mpmath
def test_the_signal_solves_the_equation_of_the_mean(ratio):
    with mp.workdps(40):
        mean = exact_mean(mp.mpf(ratio), mp.mpf(1))
        rel = 1e-14 + 1e-15 / min(ratio, 1) ** 2                 # the mean is flat at 0: rounding it moves the signal
        assert mri.signal_from_mean(float(mean), 1.0) == pytest.approx(ratio, rel=4 * rel)
        assert mri.signal_from_mean(float(3 * mean), 3.0) == pytest.approx(3 * ratio, rel=4 * rel)


def test_a_mean_at_or_below_that_of_the_noise():
    floor = mri.rice_mean(0.0, 0.7)
    assert mri.signal_from_mean(floor, 0.7) == pytest.approx(0, abs=1e-7)
    for mean in (0.999 * floor, 0.0, np.array([2.0, 0.8])):
        with pytest.raises(ec.DomainError, match="without signal"):
            mri.signal_from_mean(mean, 0.7)
    m = ec.Model(order=1)
    with pytest.raises(ec.NonDifferentiableError):
        mri.signal_from_mean(m.input(floor, std=0.1), 0.7)
    with pytest.raises(ec.DomainError, match="without signal"):
        mri.signal_from_mean(m.input(0.8, std=0.1), 0.7)


def test_below_nan_for_the_values_below_the_noise_only():
    floor = mri.rice_mean(0.0, 0.7)
    mean = np.array([[0.8, 1.0, floor], [0.0, 3.0, 40.0]])
    low = np.array([[True, False, False], [True, False, False]])
    got = mri.signal_from_mean(mean, 0.7, below="nan")
    assert np.array_equal(np.isnan(got), low)
    kept = mri.signal_from_mean(np.where(low, 2.0, mean), 0.7)              # the others: the same bits
    assert got[~low].tobytes() == kept[~low].tobytes()
    ok = np.array([1.0, 3.0, 40.0])
    assert mri.signal_from_mean(ok, 0.7, below="nan").tobytes() == mri.signal_from_mean(ok, 0.7).tobytes()
    one = mri.signal_from_mean(0.8, 0.7, below="nan")
    assert isinstance(one, float) and math.isnan(one)
    assert np.isnan(mri.signal_from_mean(1.0, [0.7, 0.9], below="nan")).tolist() == [False, True]


def test_the_message_counts_the_values_below_the_noise():
    with pytest.raises(ec.DomainError, match=r'2 of 4 .*below="nan"'):
        mri.signal_from_mean([0.8, 3.0, 0.1, 5.0], 0.7)
    with pytest.raises(ec.DomainError, match=r'1 of 1 .*below="nan"'):
        mri.signal_from_mean(0.8, 0.7, below="raise")
    with pytest.raises(ec.DomainError, match="1 of 3 "):
        mri.signal_from_mean(1.0, [0.7, 0.9, 0.5])


@pytest.mark.parametrize("below", ["raise", "nan"])
def test_invalid_arguments_whatever_below(below):
    for mean, sigma in ((math.nan, 1.0), ([2.0, math.nan], 1.0), ([2.0, math.inf], 1.0), (-1.0, 1.0), (2.0, 0.0), (2.0, -1.0),
                        (2.0, math.nan), (2.0, [1.0, math.inf]), (2.0 + 0j, 1.0)):
        with pytest.raises(ec.InputError):
            mri.signal_from_mean(mean, sigma, below=below)


def test_another_value_of_below_is_refused():
    x = ec.Model(order=1).input(3.0, std=0.1)
    for below in ("NaN", "ignore", None, math.nan, True, ["nan"], np.array(["nan", "nan"])):
        for mean in (3.0, 0.1, x):
            with pytest.raises(ec.InputError, match="below must be"):
                mri.signal_from_mean(mean, 1.0, below=below)


def test_a_quantity_below_the_noise_is_refused_whatever_below():
    m = ec.Model(order=2)
    low, high = m.input(0.8, std=0.1, bias=0.0), m.input(3.0, std=0.1, bias=0.0)
    for below in ("raise", "nan"):
        for mean, sigma in ((low, 0.7), (0.8, m.input(0.7, std=0.01, bias=0.0))):
            with pytest.raises(ec.DomainError, match="a quantity cannot be NaN") as e:
                mri.signal_from_mean(mean, sigma, below=below)
            assert "below=" not in str(e.value)
    a, b = mri.signal_from_mean(high, 0.7), mri.signal_from_mean(high, 0.7, below="nan")
    assert (a.value, a.std, a.bias) == (b.value, b.std, b.bias)


# --- quantities --------------------------------------------------------------------------------------------------------
def inverse(mean, sigma):
    return mp.findroot(lambda x: exact_mean(x, sigma) - mean, mp.sqrt(mean ** 2 - sigma ** 2))


@pytest.mark.parametrize("ours, oracle", [(mri.rice_mean, exact_mean), (mri.signal_from_mean, inverse)])
@pytest.mark.parametrize("x, s", [(1.4, 0.8), (3.0, 1.1), (9.0, 0.5)])
@needs_mpmath
def test_errors_of_the_two_arguments(ours, oracle, x, s):
    m = ec.Model(order=2)
    q = ours(m.input(x, std=0.02, bias=0.003, name="x"), m.input(s, std=0.01, bias=-0.002, name="s"))
    with mp.workdps(30):
        d = {k: float(mp.diff(oracle, (x, s), k)) for k in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2))}
    assert q.value == pytest.approx(d[0, 0], rel=1e-13)
    assert q.sharp["x"] == pytest.approx(0.02 * d[1, 0], rel=1e-9) and q.sharp["s"] == pytest.approx(0.01 * d[0, 1], rel=1e-9)
    bias = 0.003 * d[1, 0] - 0.002 * d[0, 1] + (4e-4 * d[2, 0] + 1e-4 * d[0, 2]) / 2
    assert q.bias == pytest.approx(bias, rel=1e-9)


@needs_mpmath
def test_correlated_errors_use_the_mixed_derivative():
    m = ec.Model(order=2)
    x, s = m.correlated([1.5, 1.0], cov=[[4e-4, 1e-4], [1e-4, 9e-4]], bias=[0.0, 0.0])
    with mp.workdps(30):
        d = {k: float(mp.diff(exact_mean, (1.5, 1), k)) for k in ((2, 0), (1, 1), (0, 2))}
    assert mri.rice_mean(x, s).bias == pytest.approx((4e-4 * d[2, 0] + 2e-4 * d[1, 1] + 9e-4 * d[0, 2]) / 2, rel=1e-9)


def test_one_argument_with_an_error():
    m = ec.Model(order=2)
    s = m.input(1.0, std=0.1, bias=0.0)
    assert mri.rice_mean(0.0, s).std == pytest.approx(0.1 * math.sqrt(math.pi / 2), rel=1e-14)
    q = mri.rice_second_moment(3.0, s)
    assert (q.value, q.std, q.bias) == pytest.approx((11.0, 0.4, 0.02), rel=1e-14)
    x = mri.rice_mean(m.input(0.0, std=0.1, bias=0.0), 1.0)      # flat at 0: a bias, no standard deviation
    assert x.std == 0 and x.bias == pytest.approx(0.01 * math.sqrt(math.pi / 2) / 4, rel=1e-13)
    assert mri.signal_from_mean(mri.rice_mean(m.input(2.0, std=0.1, bias=0.0), 1.0), 1.0).std == pytest.approx(0.1, rel=1e-13)


def one_by_one(f, x, s):
    """f on the broadcast arguments, element by element: the values, std, biases and covariances of the results."""
    a = np.empty(np.broadcast_shapes(np.shape(x), np.shape(s)), dtype=object)
    for v, i in ((x, 0), (s, 1)):
        o = np.empty(np.shape(v), dtype=object)
        for k in np.ndindex(o.shape):
            o[k] = v[k] if o.shape else v
        o = np.broadcast_to(o, a.shape)
        for k in np.ndindex(a.shape):
            a[k] = (a[k] or ()) + (o[k],)
    return ec.array([f(*pair) for pair in a.ravel()]).reshape(a.shape)


@pytest.mark.parametrize("f", [mri.rice_mean, mri.rice_second_moment, mri.signal_from_mean])
@pytest.mark.parametrize("order", [1, 2])
def test_arrays_with_quantities_against_the_same_one_by_one(f, order):
    m = ec.Model(order=order)
    b = {} if order == 1 else {"bias": 0.003}
    q = m.input_array(np.array([[2.0, 3.0, 30.0], [1.7, 9.0, 4.0]]), std=0.1, **b)
    s, t = m.input(1.0, std=0.05, **b), m.input_array([1.0, 0.8, 1.1], std=0.02, **b)
    numbers = np.array([[2.0, 3.0, 30.0], [1.7, 9.0, 4.0]])
    for x, sigma in ((numbers, s), (q, 1.0), (q, s), (q, t), (numbers, t), (3.0, t), (q[0, 1], np.array([1.0, 1.2])), (q[:, :1], t)):
        got, want = f(x, sigma), one_by_one(f, x, sigma)
        assert isinstance(got, ec.QuantityArray) and got.shape == want.shape
        assert np.allclose(got.values, want.values, rtol=1e-13, atol=0) and np.allclose(got.cov(), want.cov(), rtol=1e-12, atol=1e-16)
        if order == 2:
            assert np.allclose(got.bias, want.bias, rtol=1e-11, atol=1e-15)
    for same in (f(list(q[0]), s), f(q[0].tolist(), s), f(np.array(q[0].tolist(), dtype=object), s)):
        assert np.array_equal(same.values, f(q[0], s).values) and np.array_equal(same.std, f(q[0], s).std)
    assert np.array_equal(f(numbers.tolist(), s).std, f(numbers, s).std) and np.array_equal(f([3, 4], s).std, f([3.0, 4.0], s).std)
    with pytest.raises(ec.ModelMismatchError):
        f(q, ec.Model(order=order).input(1.0, std=0.05, **b))


@pytest.mark.parametrize("f", [mri.rice_mean, mri.rice_second_moment, mri.rice_variance, mri.signal_from_mean])
@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "float32"])
def test_every_real_dtype_gives_the_result_of_float64(f, dtype):
    """Images are stored as short integers: their squares must not overflow. The same bits as after a conversion by hand."""
    top = {"int8": 127, "uint8": 255, "int16": 32000, "uint16": 65000, "float32": 30000.1}[dtype]
    x, s = np.array([[top, 100], [90, 60]], dtype=dtype), np.array([40, 30], dtype=dtype)

    def bits(r):
        parts = (r.values, r.std, r.bias) if isinstance(r, ec.QuantityArray) else (r.value, r.std, r.bias) if isinstance(r, ec.Quantity) else (r,)
        assert np.asarray(parts[0]).dtype == np.float64
        return [np.asarray(p).tobytes() for p in parts]
    wide = lambda v: v.astype(np.float64)  # noqa: E731
    for a, b in ((x, s), (x, 40.0), (x[0, 0], s), (x[0, 0], s[0])):
        assert bits(f(a, b)) == bits(f(wide(a), wide(b) if isinstance(b, (np.ndarray, np.generic)) else b))
    if f is mri.rice_variance:
        return
    m = ec.Model(order=2)
    q, t = m.input(120.0, std=1.0, bias=0.01), m.input_array([120.0, 90.0], std=1.0, bias=0.01)
    u, v = m.input(40.0, std=0.5, bias=0.01), m.input_array([40.0, 30.0], std=0.5, bias=0.01)
    for a, b in ((x, u), (x, v), (x[0, 0], u), (x[0, 0], v)):
        assert bits(f(a, b)) == bits(f(wide(a), b))
    for a, b in ((q, s), (t, s), (q, s[0]), (t, s[0])):
        assert bits(f(a, b)) == bits(f(a, wide(b)))


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "float32"])
def test_the_fitted_variance_for_every_real_dtype(dtype):
    x = np.array([100, 40], dtype=dtype)
    assert mri.fitted_variance(x[0], x[1], np.uint8(5), coils=np.int8(100)) == mri.fitted_variance(100.0, 40.0, 5, coils=100)


def test_an_image_row_by_row():
    """The errors of independent pixels take 8 N² bytes; row by row, the same results."""
    mean = np.linspace(3.0, 9.0, 12).reshape(3, 4)
    m = ec.Model(order=2)
    s = m.input(1.0, std=0.05, bias=0.0)
    whole = mri.signal_from_mean(m.input_array(mean, std=0.1, bias=0.0), s)
    rows = [mri.signal_from_mean(m.input_array(row, std=0.1, bias=0.0), s) for row in mean]
    assert np.array_equal(whole.std, [r.std for r in rows]) and np.array_equal(whole.bias, [r.bias for r in rows])
    assert f"{(256 * 256) ** 2 * 8 / 1e9:.0f} GB for 256 × 256 pixels" in " ".join(mri.rice_mean.__doc__.split())


def test_a_certified_model():
    s = ec.Model(order=2, certified=True).input(1.0, std=0.05, bias=0.0)
    assert mri.rice_mean(2.0, s).std == pytest.approx(mri.rice_mean(2.0, ec.Model(order=1).input(1.0, std=0.05)).std, rel=1e-15)
    assert mri.rice_second_moment([2.0, 3.0], s).shape == (2,)
    for f in (mri.rice_mean, mri.signal_from_mean):
        with pytest.raises(ec.UncertifiedError):
            f([2.0, 3.0], s)


def test_an_image_with_one_uncertain_sigma():
    """The error of σ is common to all the pixels: it does not decrease in their mean."""
    s = ec.Model(order=2).input(1.0, std=0.05, bias=0.0, name="sigma")
    mean = mri.signal_from_mean(np.full((30, 40), mri.rice_mean(2.0, 1.0)), s).mean()
    one = mri.signal_from_mean(mri.rice_mean(2.0, 1.0), s)
    assert (mean.value, mean.std, mean.bias) == pytest.approx((2.0, one.std, one.bias), rel=1e-12) and one.std > 0.02


def test_an_array_of_quantities_with_values_below_the_noise():
    m = ec.Model(order=1)
    s = m.input(1.0, std=0.05)
    for mean in (np.array([2.0, 1.1, 3.0, 0.2]), m.input_array([2.0, 1.1, 3.0, 0.2], std=0.1)):
        for below in ("raise", "nan"):
            with pytest.raises(ec.DomainError, match="2 of 4 .*a quantity cannot be NaN.*mask"):
                mri.signal_from_mean(mean, s, below=below)
        assert mri.signal_from_mean(mean[np.array([True, False, True, False])], s).shape == (2,)
    with pytest.raises(ec.NonDifferentiableError):
        mri.signal_from_mean([mri.rice_mean(0.0, 1.0), 3.0], s)


def test_the_variance_takes_numbers_only():
    x = ec.Model(order=1).input_array([1.0, 2.0], std=0.1)
    for q in (x, x[0], list(x)):
        with pytest.raises(ec.UnsupportedOperationError, match="numbers"):
            mri.rice_variance(q, 1.0)


# --- the variance of a fitted distribution -----------------------------------------------------------------------------
def reduced(t):
    special = pytest.importorskip("scipy.special")
    y = t * t / 4
    return 2 + t * t - math.pi / 2 * ((1 + 2 * y) * special.ive(0, y) + 2 * y * special.ive(1, y)) ** 2


@pytest.mark.parametrize("signal, n, coils", [(0.0, 5, 1), (1.0, 1, 1), (3.0, 5, 1), (1.0, 5, 2), (0.6, 8, 4), (1.5, 20, 8),
                                                    (2.0, 5, 8)])
def test_fitted_variance_against_simulated_coils(signal, n, coils):
    """The mean of n scans gives the centre and the weights; the variances of |w·x| follow for both centres."""
    rng = np.random.default_rng(5)
    q = signal * np.exp(1j * np.arange(coils)) / math.sqrt(coils)
    noise = rng.standard_normal((40_000, coils, 2)) @ np.array([1, 1j]) / math.sqrt(n)
    centre = q + noise
    w = centre.conj() / np.linalg.norm(centre, axis=1)[:, None]
    fitted, actual = (4 * reduced(abs(np.sum(w * c, axis=1))) for c in (centre, q))
    r = mri.fitted_variance(2 * signal, 2.0, n, coils=coils)
    for got, sample in ((r.fitted, fitted), (r.actual, actual)):
        assert got == pytest.approx(sample.mean(), abs=4.5 * sample.std() / 200 + 1e-12)
    assert r.ratio == r.fitted / r.actual


@pytest.mark.parametrize("signal, n, coils, fitted, actual", [
    (1.0, 1, 1, 0.71556780, 0.60192333), (3.0, 5, 1, 0.93035076, 0.93475335), (0.5, 5, 2, 0.59509611, 0.45957855),
    (1.0, 20, 8, 0.68911068, 0.54104015), (5.0, 20, 8, 0.97959540, 0.97846972), (1.0, 50, 32, 0.73489445, 0.51661664)])
def test_fitted_variance_against_the_mixture(signal, n, coils, fitted, actual):
    """Given K, Poisson of mean n·signal²/2, the squared norm is gamma(coils + K), the squared cosine beta(1 + K, coils − 1)."""
    r = mri.fitted_variance(signal, 1.0, n, coils=coils)
    assert r.fitted == pytest.approx(fitted, rel=2e-8)
    assert r.actual == pytest.approx(actual, rel=5e-5 if coils == 2 else 2e-8)


def test_the_accuracy_announced_for_fitted_variance():
    """Two channels and one scan are the worst case: 1.7e-4 for ``actual`` (reference: the mixture above, with 80 nodes)."""
    r = mri.fitted_variance(1.15, 1.0, 1, coils=2)
    assert r.actual == pytest.approx(0.5664697607331542, rel=2e-4)
    assert r.fitted == pytest.approx(0.8265485249094573, rel=1e-12)
    assert "2e-4 (relative)" in mri.fitted_variance.__doc__


def test_a_list_of_quantities_and_numbers():
    q = ec.Model(order=1).input(3.0, std=0.1)
    r = mri.rice_mean([q, 2.0], 1.0)
    assert np.array_equal(r.values, mri.rice_mean(np.array([3.0, 2.0]), 1.0))
    assert r[0].std == mri.rice_mean(q, 1.0).std > 0 == r[1].std


@pytest.mark.parametrize("t", [1.0, 2.0, 4.0])
@pytest.mark.parametrize("coils", [1, 2, 6])
@needs_mpmath
def test_fitted_variance_for_many_scans(t, coils):
    """fitted − actual = σ² (h″ + (4C − 3) h′/t)/(2n) + O(1/n²), h(t) the variance for σ = 1."""
    with mp.workdps(30):
        h1, h2 = (float(mp.diff(lambda x: x * x + 2 - exact_mean(x, 1) ** 2, t, k)) for k in (1, 2))
    r = mri.fitted_variance(t, 1.0, 100_000, coils=coils)
    assert 200_000 * (r.fitted - r.actual) == pytest.approx(h2 + (4 * coils - 3) * h1 / t, rel=2e-3, abs=1e-5)


def test_the_sign_for_one_coil_and_for_several():
    assert mri.fitted_variance(1.0, 1.0, 10).ratio > 1 > mri.fitted_variance(3.0, 1.0, 10).ratio
    assert mri.fitted_variance(3.0, 1.0, 10, coils=2).ratio > 1
    r = mri.fitted_variance(3.0, 2.0, 10)
    assert r.actual == mri.rice_variance(3.0, 2.0)               # with one coil, the weight is a phase


# --- refusals ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [mri.rice_mean, mri.rice_second_moment, mri.rice_variance, mri.signal_from_mean,
                               lambda a, s: mri.fitted_variance(a, s, 5)])
def test_invalid_arguments(f):
    masked = np.ma.masked_array([2.0, 3.0], mask=[False, True])
    for a, s in ((-1.0, 1.0), (2.0, 0.0), (2.0, -1.0), (math.nan, 1.0), (2.0, math.inf), (2.0 + 0j, 1.0), (2.0, 1j), (masked, 1.0)):
        with pytest.raises(ValueError) as e:
            f(a, s)
        assert isinstance(e.value, ec.ErrorCalculusError)


def test_the_message_names_the_argument_and_counts_the_values():
    image, sigma = np.full((4, 4), 3.0), np.where(np.eye(4) > 0, 0.0, 1.0)            # σ is 0 outside the object
    for f in (mri.rice_mean, mri.rice_second_moment, mri.rice_variance, mri.signal_from_mean):
        what = "mean" if f is mri.signal_from_mean else "signal"
        with pytest.raises(ec.InputError, match=r"^sigma must be finite and positive: 4 of 16 values are not.* mask, ok = sigma > 0"):
            f(image, sigma)
        with pytest.raises(ec.InputError, match=rf"^{what} must be finite and non-negative: 1 of 3 values are not.* mask, ok = {what} >= 0$"):
            f([1.5, -1.0, 2.0], 1.0)
        for bad in (math.nan, math.inf):
            with pytest.raises(ec.InputError, match=rf"2 of 3 values are not.* mask, ok = np.isfinite\({what}\) & \({what} >= 0\)$"):
                f([bad, -1.0, 2.0], 1.0)
            with pytest.raises(ec.InputError, match=r"^sigma .*1 of 2 values are not.* mask, ok = np.isfinite\(sigma\) & \(sigma > 0\)$"):
                f(3.0, [bad, 1.0])
        with pytest.raises(ec.InputError, match=r"^sigma must be finite and positive, got 0.0$"):
            f(3.0, 0.0)
        with pytest.raises(ec.InputError, match="^sigma must be finite and positive: 1 of 1 values"):
            f(3.0, [0.0])
        ok = sigma > 0
        assert f(image[ok], sigma[ok]).shape == (12,)


def test_the_help_says_when_the_mean_of_the_others_is_biased():
    help_ = " ".join(mri.signal_from_mean.__doc__.split())
    assert "In both cases" not in help_
    assert 'With ``below="nan"`` the result is NaN for these values, the others are unchanged, and their mean is biased' in help_


def test_shapes_that_do_not_broadcast():
    for f, what in ((mri.rice_mean, "signal"), (mri.rice_second_moment, "signal"), (mri.rice_variance, "signal"), (mri.signal_from_mean, "mean")):
        with pytest.raises(ec.InputError, match=rf"{what} and sigma .*\(4, 3\).*\(4,\)"):
            f(np.full((4, 3), 3.0), np.ones(4))
        assert f(np.full((4, 3), 3.0), np.ones((4, 1))).shape == (4, 3)


def test_invalid_numbers_of_scans_and_coils():
    for n, coils in ((0, 1), (2.5, 1), (5, 0), (5, 1.5), (True, 1), ("5", 1)):
        with pytest.raises(ec.InputError, match="integer"):
            mri.fitted_variance(1.0, 1.0, n, coils=coils)
    with pytest.raises(ec.InputError, match="one number"):
        mri.fitted_variance([1.0, 2.0], 1.0, 5)
    with pytest.raises(ec.UnsupportedOperationError, match="numbers"):
        mri.fitted_variance(ec.Model(order=1).input(1.0, std=0.1), 1.0, 5)


def test_the_advice_for_an_array_of_quantities():
    m = ec.Model(order=1)
    a, q = m.input_array([1.0, 2.0], std=0.1), m.input(1.0, std=0.1)
    with pytest.raises(ec.UnsupportedOperationError, match=r"\.value of a quantity, or \.values of an array"):
        mri.rice_variance(a, 1.0)
    assert mri.rice_variance(a.values, 1.0).shape == (2,) and mri.rice_variance(q.value, 1.0) > 0
    assert "*Examples: the magnitude of an MRI signal*" in " ".join(mri.__doc__.split())


def test_the_help_warns_near_the_mean_of_the_noise():
    """The example of the help: two orders are not enough where the derivative has no limit."""
    said = " ".join(mri.signal_from_mean.__doc__.split())
    q = mri.signal_from_mean(ec.Model(order=2).input(1.2534, std=0.01, bias=0.0), 1.0)
    assert f"for σ = 1, a mean of 1.2534 ± 0.01 gives {q.value:.2f} ± {q.std:.2f} with a bias of −{-q.bias:.0f}" in said
    far = mri.signal_from_mean(ec.Model(order=2).input(1.3, std=0.01, bias=0.0), 1.0)                      # 5 standard deviations above
    assert abs(far.bias) < 0.1 * far.std and "by several of its standard deviations" in said
