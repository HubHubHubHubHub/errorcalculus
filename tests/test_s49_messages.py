"""Four messages: a budget with an input named total, a distribution given by variance=, readings in an iterator, and the advice of
a simulated interval on an input that already has a distribution."""
import re
import warnings

import numpy as np
import pytest

import errorcalculus as ec


def test_a_budget_with_an_input_named_total():
    m = ec.Model(order=1)
    x, y = m.input(1.0, std=0.3, name="total"), m.input(2.0, std=0.4, name="y")
    lines = str(ec.budget(x + y)).splitlines()
    assert [re.split("  +", s)[0] for s in lines[2:]] == ["total", "y", "total of the lines"]
    assert lines[-1].split()[-3:] == ["0.5", "100.0", "%"]
    assert str(ec.budget(2 * y)).splitlines()[-1].startswith("total  ")


@pytest.mark.parametrize("d", [ec.rectangular(1), ec.student(0.2, 5)])
def test_a_distribution_given_as_a_variance(d):
    m = ec.Model(order=1)
    for declare in (m.input, m.input_array):
        with pytest.raises(ec.InputError, match="variance= takes a number.*write std=ec") as e:
            declare(1.0 if declare == m.input else [1.0, 2.0], variance=d)
        written = re.search(r"std=(ec\..*\))", str(e.value))[1]
        assert eval(written, {"ec": ec}) == d
    assert m.inputs == ()


@pytest.mark.parametrize("make", [lambda v: (x for x in v), iter, lambda v: map(float, v), lambda v: dict(enumerate(v)).values()])
def test_readings_in_an_iterator(make):
    v = [10.3, 9.8, 10.6]
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError, match=r"m\.readings\(list\(values\)\)"):
        m.readings(make(v))
    assert m.inputs == () and m.readings(list(make(v))).std == m.readings(np.array(v)).std


def advice(*inputs):
    f = lambda *a: sum(a)  # noqa: E731
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ec.compare.monte_carlo(f, list(inputs), seed=1, n_samples=20_000).interval()
    (w,) = seen
    assert w.category is ec.IntervalWarning
    return str(w.message)


def test_the_advice_for_an_estimate_with_a_distribution():
    """Limits estimated with 4 degrees of freedom: the error is rectangular, not the mean of normal readings."""
    m = ec.Model(order=1)
    x, y = m.input(1.0, std=ec.rectangular(1), df=4, name="x"), m.input(2.0, std=0.5, df=4, name="y")
    for only in (advice(x), advice(m.input_array([1.0, 2.0], std=ec.triangular(1), df=3)[0])):
        assert "q.interval(0.95)" in only and "student" not in only and "readings" not in only
        assert "draws such an input from the distribution declared" in only and "does not count its df" in only
    for text in (advice(y), advice(x, y)):
        assert "std=student(s, df) in the place of std=s, df=df" in text and "any other input keeps its distribution" in text
