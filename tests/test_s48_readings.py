"""``Model.readings``: the mean of repeated readings, with s/√n and n − 1 degrees of freedom.

Oracles: the formulas with Python's ``statistics``, the example that GTC gives for ``type_a.estimate``, GTC itself, a simulation."""

import math
import re
import statistics

import numpy as np
import pytest

import errorcalculus as ec

DATA = [10.3, 9.8, 10.6, 10.1, 10.2]


@pytest.mark.parametrize("data", [DATA, tuple(DATA), np.array(DATA), [3, 5], [5.0, 5.0, 6.0], range(15)])
def test_the_mean_its_standard_deviation_and_its_degrees_of_freedom(data):
    values = [float(v) for v in data]
    n = len(values)
    q = ec.Model(order=1).readings(data)
    assert q.value == pytest.approx(statistics.fmean(values), rel=1e-14)
    assert q.std == pytest.approx(statistics.stdev(values) / math.sqrt(n), rel=1e-14) and q.df == pytest.approx(n - 1, rel=1e-14)


def test_the_printed_interval_and_the_example_of_gtc():
    m = ec.Model(order=1)
    assert str(m.readings(DATA).interval()) == "10.20 ± 0.36 (95 %, k = 2.78, df = 4)"
    q = m.readings(range(15))                                    # the docstring of type_a.estimate: ureal(7.0,1.1547005383792515,14)
    assert (q.value, q.std, q.df) == pytest.approx((7.0, 1.1547005383792515, 14), rel=1e-14)


def test_against_gtc():
    type_a = pytest.importorskip("GTC.type_a")
    rng = np.random.default_rng(6)
    for n in (2, 3, 8, 50):
        a, b = rng.normal(5.0, 0.3, n), rng.normal(-2.0, 0.1, n + 1)
        m = ec.Model(order=1)
        q, g = m.readings(a) * m.readings(b), type_a.estimate(a) * type_a.estimate(b)
        assert (q.value, q.std, q.df) == pytest.approx((g.x, g.u, g.df), rel=1e-10)


def test_it_is_an_input_like_the_others():
    """The same model as with ``input``: names, groups, sharps, biases, contributions."""
    s = statistics.stdev(DATA) / math.sqrt(5)

    def seen(declare, **kw):
        m = ec.Model(order=2)
        x, y = declare(m, **kw), declare(m)
        q = ec.exp(x / 10) * y
        return repr(x), repr(q), dict(q.sharp), ec.contributions(q), q.df, m.groups, len(m.inputs), q.summary().assumed_zero_bias

    for kw in ({}, {"name": "volt", "bias": 0.02}):
        by_hand = seen(lambda m, **k: m.input(float(np.mean(DATA)), std=float(np.std(DATA, ddof=1) / math.sqrt(5)), df=4, **k), **kw)
        assert seen(lambda m, **k: m.readings(DATA, **k), **kw) == by_hand
    m = ec.Model(order=2, require_bias=True)
    with pytest.raises(ec.MissingBiasError):
        m.readings(DATA)
    assert m.readings(DATA, bias=0.0, name="v").std == pytest.approx(s) and list(m.groups) == ["v"]
    with pytest.raises(ec.DuplicateNameError):
        m.readings(DATA, bias=0.0, name="v")
    with pytest.raises(ec.FirstOrderError):
        ec.Model(order=1).readings(DATA, bias=0.1)


@pytest.mark.parametrize("data,text", [
    ([10.3], r"two readings.*got 1.*input\(value, std=.*certificate"), ([], r"two readings.*got 0"), (10.3, r"two readings.*got 1"),
    ([1.0, math.nan, 2.0], r"finite.*remove"), ([1.0, math.inf], r"finite.*remove"),
    ([10.3] * 5, r"5 readings are all equal to 10\.3.*more readings"), ([0.1] * 3, "all equal"),
    (["a", "b"], "real numbers"), ([1.0, None], "real"), ([1 + 1j, 2.0], "real"), ([[1.0, 2.0], [3.0]], "real numbers")])
def test_what_is_refused(data, text):
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError, match=text):
        m.readings(data)
    assert m.inputs == () and m.readings(DATA).value == pytest.approx(10.2)                          # nothing was registered


def test_two_dimensions_are_refused_with_what_to_write():
    """The two expressions of the message are run: read together, one group; read separately, one input per row."""
    data = np.array([DATA, [0.31, 0.29, 0.33, 0.30, 0.32]])
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError, match="one quantity") as refusal:
        m.readings(data)
    together, apart = re.findall(r"`(.*?)`", str(refusal.value))
    u, i = eval(together, {"m": m, "np": np, "data": data})
    x, y = eval(apart, {"m": m, "data": data})
    each = data[0] / data[1].mean() - data[1] * data[0].mean() / data[1].mean() ** 2                     # u/i, linearised, reading by reading
    assert (u / i).std == pytest.approx(each.std(ddof=1) / math.sqrt(5)) and (u / i).df == pytest.approx(4)
    assert (x.std, y.std) == pytest.approx((u.std, i.std)) and (x.df, y.df) == pytest.approx((4, 4)) and ec.gamma(x, y) == 0


def test_the_coverage_by_simulation():
    rng = np.random.default_rng(12)
    held = 0
    for _ in range(2000):
        i = ec.Model(order=1).readings(rng.normal(1.0, 0.2, 3)).interval()
        held += i.low <= 1.0 <= i.high
    assert held / 2000 == pytest.approx(0.95, abs=0.02)


def test_the_step_of_the_display_is_one_more_error():
    """resolution=d: the same standard deviation and the same df as with a second input of standard deviation d/√12, which is known."""
    m, d = ec.Model(order=1), 0.5
    one, two = m.readings(DATA, resolution=d), m.readings(DATA) + m.input(0.0, std=d / math.sqrt(12))
    assert (one.std, one.df) == pytest.approx((two.std, two.df), rel=1e-13) and one.value == two.value and len(ec.contributions(one)) == 1
    a, b = statistics.variance(DATA) / 5, d * d / 12
    assert (one.std, one.df) == pytest.approx((math.sqrt(a + b), 4 * (a + b) ** 2 / a ** 2), rel=1e-13)
    other = m.readings([1.0, 1.2, 1.1], name="other")
    assert (one + other).df == pytest.approx((two + other).df, rel=1e-13)                                   # and in the sums that follow
    equal = m.readings([10.3, 10.3], resolution=0.1)
    assert equal.value == 10.3 and equal.std == pytest.approx(0.1 / math.sqrt(12)) and equal.df == math.inf
    assert m.readings(DATA, resolution=1e-200).df == pytest.approx(4)
    assert m.readings([0.1] * 3, resolution=0.1).value == 0.1                                  # np.mean gives 0.10000000000000002
    assert m.readings([1e-200, 3e-200]).std == 0                                               # s² underflows: no bare error


def test_the_step_of_the_display_against_gtc():
    GTC = pytest.importorskip("GTC")
    pytest.importorskip("GTC.type_a")
    q, g = ec.Model(order=1).readings(DATA, resolution=0.7), GTC.type_a.estimate(DATA) + GTC.ureal(0, 0.7 / math.sqrt(12))
    assert (q.std, q.df) == pytest.approx((g.u, g.df), rel=1e-12)


@pytest.mark.parametrize("d", [0, -0.1, math.nan, math.inf, "0.1", True, [0.1]])
def test_an_invalid_step(d):
    with pytest.raises(ec.InputError, match="resolution"):
        ec.Model(order=1).readings(DATA, resolution=d)


def test_the_two_advices_for_equal_readings():
    """Equal readings do not show that the scatter is below the step: two readings of σ = d are equal in 27 % of cases."""
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError) as refusal:
        m.readings([10.3, 10.3])
    text = str(refusal.value)
    assert "equal by chance" in text and "resolution=d" in text
    q = eval(re.search(r"`(m\.input.*?)`", text).group(1), {"m": m, "math": math, "s": 0.2, "d": 0.1})
    assert q.value == 10.3 and q.std == pytest.approx(math.sqrt(0.2 ** 2 / 2 + 0.1 ** 2 / 12)) and q.df == math.inf


def test_a_masked_reading_is_refused():
    v = np.ma.array([10.3, 9.8, 1000.0, 10.6], mask=[0, 0, 1, 0])
    m = ec.Model(order=1)
    for hidden in (v, np.ma.masked_invalid([10.3, 9.8, math.nan, 10.6])):
        with pytest.raises(ec.InputError, match=r"masked.*values\.compressed\(\)"):
            m.readings(hidden)
    assert m.readings(v.compressed()).value == pytest.approx(30.7 / 3) and m.readings(np.ma.array(DATA)).df == pytest.approx(4)


def test_the_coverage_with_a_coarse_display():
    """Normal readings (σ = 1) rounded to the step d, the true value at the worst place in the step. With resolution=d, u² = s²/n + d²/12: at
    least 92 % from 3 readings on, 83 % for two. Without it, 20 readings and d = 5σ: 52 %."""
    stdtrit = pytest.importorskip("scipy.special").stdtrit
    rng, N = np.random.default_rng(11), 40_000

    def held(n, d, with_step):
        z, rates = rng.standard_normal((N, n)), []
        for place in np.linspace(0, 0.5, 6):
            v = d * np.round(z / d + place)
            s2 = v.var(axis=1, ddof=1) / n
            u2 = s2 + with_step * d * d / 12
            nu = (n - 1) * u2 ** 2 / np.maximum(s2 ** 2, 1e-12 * u2 ** 2 + 1e-300) if with_step else n - 1
            kept = s2 > (-1 if with_step else 1e-12)
            rates.append(100 * np.mean((np.abs(v.mean(axis=1) - d * place) <= stdtrit(nu, 0.975) * np.sqrt(u2))[kept]))
        return min(rates)

    assert min(held(n, d, True) for n in (4, 5, 10, 20) for d in (0.2, 0.5, 1, 2, 5)) > 92.7
    assert min(held(3, d, True) for d in (0.2, 0.5, 1, 2)) == pytest.approx(92, abs=0.7)
    assert min(held(2, d, True) for d in (1, 1.5, 2, 3)) == pytest.approx(83, abs=0.9)
    assert held(20, 5, False) == pytest.approx(52, abs=1.5)
    doc = " ".join(ec.Model.readings.__doc__.split())
    assert "at least 92 % of cases from three readings on, but 83 % for two" in doc and "52 % for 20 readings" in doc


def test_the_docstring_says_independent():
    assert "independent" in ec.Model.readings.__doc__ and "drift" in ec.Model.readings.__doc__
