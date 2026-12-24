"""``Model.readings``: the mean of repeated readings, with s/√n and n − 1 degrees of freedom.

Oracles: the formulas with Python's ``statistics``, the example that GTC gives for ``type_a.estimate``, GTC itself, a simulation."""

import itertools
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


@pytest.mark.parametrize("data", ["1.23(4)", ["1.23(4)", "1.31(5)"], np.array(["1.23 ± 0.04"])])
def test_a_text_with_a_standard_deviation_is_not_a_reading(data):
    """The advice of ``input_array`` would give an array of inputs, not the mean of readings."""
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError, match=r"^the readings must be an array of real numbers; '1\.23.*already gives a standard deviation: m\.input\('1\.23") as refusal:
        m.readings(data)
    assert "ec.array" not in str(refusal.value) and "np.shape" not in str(refusal.value)
    assert eval(re.search(r"m\.input\('.*?'\)", str(refusal.value)).group(), {"m": m}).std == 0.04
    with pytest.raises(ec.InputError, match=r"np\.array\(texts, dtype=float\)"):
        m.readings(["10.3", "9.8"])


def test_the_docstring_on_a_fine_display():
    """20 normal readings on a step of half their scatter: the mean is right to s/√n, and d²/12, which their mean divides by n, is counted whole."""
    special = pytest.importorskip("scipy.special")
    rng, n, d = np.random.default_rng(8), 20, 0.5
    true = rng.uniform(0, d, (100_000, 1))
    r = np.round((true + rng.standard_normal((100_000, n))) / d) * d
    s2 = r.var(axis=1, ddof=1) / n
    u2 = s2 + d * d / 12
    rate = 100 * np.mean(np.abs(r.mean(axis=1) - true[:, 0]) <= special.stdtrit((n - 1) * (u2 / s2) ** 2, 0.975) * np.sqrt(u2))
    assert rate == pytest.approx(98, abs=0.4)
    doc = " ".join(ec.Model.readings.__doc__.split())
    assert "too wide for many readings: 98 % for 20 readings on a step of half their scatter" in doc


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


def _rates(n, d, places):
    """The exact rate at 95 % for n normal readings (σ = 1) rounded to the step d, the true value at each place f of the step: a sum over
    all the multisets of steps, with their multinomial probabilities. First with resolution=d, then without it (the series of equal
    readings, which are refused, being excluded)."""
    special = pytest.importorskip("scipy.special")
    J = np.arange(-math.ceil(6 / d), math.ceil(6 / d) + 2)
    c = np.array(list(itertools.combinations_with_replacement(range(len(J)), n)))
    counts = np.stack([(c == j).sum(axis=1) for j in range(len(J))], axis=1)
    coef = special.gammaln(n + 1) - special.gammaln(counts + 1).sum(axis=1)
    mean, equal = J[c].mean(axis=1), c[:, 0] == c[:, -1]
    s2 = np.where(equal, 0, J[c].var(axis=1, ddof=1) / n)
    u2 = s2 + 1 / 12
    nu = np.where(equal, 1e12, (n - 1) * u2 ** 2 / np.where(equal, 1, s2) ** 2)
    U, U0 = special.stdtrit(nu, 0.975) * np.sqrt(u2), special.stdtrit(n - 1, 0.975) * np.sqrt(s2)
    rates = []
    for f in places:
        p = special.ndtr((J - f + 0.5) * d) - special.ndtr((J - f - 0.5) * d)
        P = np.exp(coef + counts @ np.log(np.maximum(p, 1e-300)))
        assert P.sum() == pytest.approx(1, abs=1e-6)
        rates.append((100 * P[np.abs(mean - f) <= U].sum(), 100 * P[(np.abs(mean - f) <= U0) & ~equal].sum() / P[~equal].sum()))
    return np.array(rates).T


def test_the_coverage_with_a_coarse_display():
    """The rates of the docstring, rounded down, at the worst place of the true value in the step."""
    places = [*np.linspace(0, 0.5, 41), 0.155, 0.434]                                                     # 0.25 is one of them
    lowest = {(n, d): _rates(n, d, places)[0].min() for n, d in ((2, 1), (2, 2.25), (2, 4), (3, 0.5), (3, 0.9), (3, 2), (4, 0.9), (5, 0.75), (20, 5))}
    assert lowest[2, 2.25] == pytest.approx(81.2, abs=0.1) == min(lowest.values())
    assert lowest[3, 0.9] == pytest.approx(91.65, abs=0.1) == min(v for (n, _), v in lowest.items() if n > 2)
    without = _rates(20, 5, [0.2, 0.25, 0.155])[1]
    assert without == pytest.approx([52.0, 39.8, 35.4], abs=0.1)
    # more readings, and fine steps: a simulation
    special, rng, rates = pytest.importorskip("scipy.special"), np.random.default_rng(33), {}
    for n in (2, 3, 4, 5, 8, 20, 100):
        z = rng.standard_normal((40_000, n))
        for d, f in itertools.product((0.1, 0.3, 0.8, 1.5, 3, 8), (0, 0.15, 0.25, 0.4, 0.5)):
            r = np.round(z / d + f)
            s2 = r.var(axis=1, ddof=1) / n
            u2, some = s2 + 1 / 12, np.where(s2 > 0, s2, 1)
            nu = np.where(s2 > 0, np.minimum((n - 1) * (u2 / some) ** 2, 1e12), 1e12)
            rates[n, d, f] = 100 * np.mean(np.abs(r.mean(axis=1) - f) <= special.stdtrit(nu, 0.975) * np.sqrt(u2))
    assert min(v for (n, *_), v in rates.items() if n > 2) > 91 and min(rates.values()) > 81
    doc = " ".join(ec.Model.readings.__doc__.split())
    assert ("For normal readings, the interval at 95 % then holds the true value in at least 91 % of cases for 3 to 100 readings (81 % for two), on the "
            "steps tried, of 0.1 to 8 times their scatter") in doc
    assert "``df`` is then larger than n − 1 (Welch–Satterthwaite)" in doc
    assert ec.Model(order=1).readings(DATA, resolution=0.1).df > len(DATA) - 1
    assert "in as few as 35 % of cases" in doc and "equal readings are refused without it" in doc


def test_a_column_or_a_row_of_readings():
    m = ec.Model(order=1)
    for values in (np.array(DATA).reshape(-1, 1), np.array([DATA])):
        with pytest.raises(ec.InputError, match="give values.ravel()") as refusal:
            m.readings(values)
        assert str(values.shape) in str(refusal.value) and m.readings(values.ravel()).df == pytest.approx(4)


def test_the_docstring_says_independent():
    assert "independent" in ec.Model.readings.__doc__ and "drift" in ec.Model.readings.__doc__
