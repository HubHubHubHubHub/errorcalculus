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
    ([10.3] * 5, r"all equal to 10\.3.*display.*d / 12 \*\* 0\.5"), ([0.1] * 3, "all equal"),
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


def test_the_docstring_says_independent():
    assert "independent" in ec.Model.readings.__doc__ and "drift" in ec.Model.readings.__doc__
