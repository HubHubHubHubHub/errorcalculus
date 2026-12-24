"""The maximum (or minimum) of an array whose values are closer than their errors: a TieWarning gives a lower bound of the bias
that is left out, against the closed form for two Gaussian variables and simulations. And the text of the summary of a
quantity whose error is zero at the first order. No number returned changes."""

import copy
import math
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st
from test_g76_cumsum_max_min import mean_of_the_larger, parts


def caught(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = fn()
    assert all(w.category is ec.TieWarning for w in rec)
    return r, [str(w.message) for w in rec]


def silent(fn):
    r, messages = caught(fn)
    assert messages == []
    return r


def least(message):
    """The lower bound that the message gives."""
    return float(re.search(r"by at least (\S+) on average", message).group(1))


def inputs(values, order=2, **kw):
    return ec.Model(order=order).input_array(values, **({"std": 0.2} | kw))


# ---------------------------------------------------------------------------------------------------------------------
# What is said
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 2])
def test_three_close_values(order):
    """1.00, 1.01, 0.99 ± 0.2: the mean of the largest is above 1.01 by 0.1595, by one integral (∫ (1 − Π F_i) − ∫ Π F_i)."""
    a = inputs([1.0, 1.01, 0.99], order)
    z = 0.2 * np.random.default_rng(1).standard_normal((400_000, 3))
    bias = np.mean((a.values + z).max(axis=1)) - 1.01
    for f in (a.max, lambda: np.max(a), lambda: np.amax(a)):
        q, (message,) = caught(f)
        assert q is a[1]                                                         # the element, unchanged
        assert least(message) == pytest.approx(mean_of_the_larger(0.01, 0.2 * math.sqrt(2)), rel=5e-3)
        assert 0.6 * bias < least(message) < bias == pytest.approx(0.159468, abs=1e-3)
        assert "the largest, 1.01, is at 0.01 from" in message and "deviation 0.283." in message
        assert "above 1.01" in message and "is not 0.2:" in message


def test_the_minimum_is_the_mirror():
    a, b = inputs([1.0, 1.01, 0.99]), inputs([-1.0, -1.01, -0.99])
    (p, (m,)), (q, (n,)) = caught(a.max), caught(b.min)
    assert q is b[1] and least(m) == least(n) and "the smallest, -1.01, is at 0.01" in n and "below -1.01" in n and "np.min(v" in n
    assert "np.max(v" in m


def test_the_bound_counts_the_correlations():
    m = ec.Model(order=2)
    x, y = m.correlated([5.0, 4.9], cov=[[0.04, -0.03], [-0.03, 0.09]])
    q, (message,) = caught(ec.array([x, y]).max)
    assert q.value == 5.0 and least(message) == pytest.approx(mean_of_the_larger(0.1, math.sqrt(0.04 + 0.09 + 0.06)), rel=5e-3)


def test_the_warning_is_at_the_line_of_the_user():
    with pytest.warns(ec.TieWarning) as rec:
        np.max(inputs([1.0, 1.01]))
    assert [w.filename for w in rec] == [__file__]


@pytest.mark.parametrize("name", ["max", "min"])
def test_the_simulation_that_the_message_gives_runs(name):
    a = inputs([1.0, 1.01, 0.99], bias=0.0)
    message = caught(getattr(a, name))[1][0]
    expression = re.search(r"errorcalculus\.(compare_methods\(.*'monte_carlo'\)\))", message).group(1)
    r = silent(lambda: eval("ec." + expression, {"ec": ec, "np": np, "a": a})).results
    assert r["calculus"].bias == 0.0
    assert abs(r["monte_carlo"].bias) == pytest.approx(0.159468, abs=1e-3) and abs(r["monte_carlo"].bias) > least(message)


# ---------------------------------------------------------------------------------------------------------------------
# When it is said
# ---------------------------------------------------------------------------------------------------------------------
def distance(ratio):
    """d/θ where the mean of the larger of two is θ·ratio above."""
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_of_the_larger(mid, 1.0) > ratio else (lo, mid)
    return lo


def test_the_threshold_is_a_tenth_of_the_standard_deviation():
    for own in (0.2, 0.05, 0.9):                                                 # of the largest value; the other has 0.2
        theta = math.hypot(own, 0.2)
        d = theta * distance(0.1 * own / theta)
        assert 0 < d < 2 * theta
        for k, n in ((0.99, 1), (1.01, 0)):
            a = inputs([7.0, 7.0 - k * d], std=[own, 0.2])
            assert len(caught(a.max)[1]) == n


def test_no_warning_beyond_two_standard_deviations_of_the_difference():
    """A value almost without error: a tenth of its standard deviation is nothing, beside the other errors."""
    for own in (0.0, 1e-6, 0.01):
        for k, n in ((1.99, 1), (2.01, 0)):
            a = inputs([7.0, 7.0 - k * math.hypot(own, 0.2)], std=[own, 0.2])
            assert len(caught(a.max)[1]) == n


def test_silent_where_the_maximum_is_clear():
    rng = np.random.default_rng(2)
    for n in (5, 30, 1000):
        v = rng.standard_normal(n)
        v[n // 2] = v.max() + 1.0
        a = inputs(v, std=0.2)                                                   # 3.5 standard deviations of the difference
        assert silent(a.max) is a[n // 2]
    a = inputs([1.0, 1.01, 5.0])
    silent(a.max)                                                                # a near tie, not at the maximum
    assert len(caught(a.min)[1]) == 1


def test_silent_with_a_common_error():
    """The error of a calibration moves the values together: it does not change which one is the largest."""
    m = ec.Model(order=2)
    v = np.array([1.0, 1.0001, 0.9999])
    gain = m.input(1.0, std=0.05, bias=0.0)
    silent((gain * v).max)
    own = m.input_array(np.zeros(3), std=0.002, bias=0.0)                        # and a small error of each
    silent((gain * v + own).max)
    assert len(caught((m.input(1.0, std=0.002, bias=0.0) * v + own).max)[1]) == 1


def test_silent_for_equal_errors_and_for_constants():
    x = ec.Model(order=2).input(1.0, std=0.2, bias=0.0)
    silent(ec.array([x, x + 0.01]).max)                                          # the difference has no error
    silent(ec.array([1.0, 1.01, x - 3]).max)


def test_one_warning_for_each_call_about_the_largest_bound():
    a = inputs([[1.0, 1.1, 0.0], [5.0, 3.0, 4.99], [9.0, 0.0, 1.0]])
    r, (message,) = caught(lambda: a.max(axis=1))
    assert "the largest, 5.0, is at 0.01 " in message and [q.value for q in r] == [1.1, 5.0, 9.0]
    assert "the largest, 1.1, is at 0.1 " in caught(a[:1].max)[1][0]
    silent(lambda: a.max(axis=0))
    tie = inputs([1.0, 1.0, 0.99])                                               # an exact tie: its own message, alone
    (message,) = caught(tie.max)[1]
    assert "comparison at a tie" in message


def test_the_result_is_the_element_bit_for_bit():
    rng = np.random.default_rng(3)
    for certified in (False, True):
        for bb in (False, True):
            m = ec.Model(order=2, certified=certified, bias_breakdown=bb)
            x = m.input_array(rng.normal(size=(4, 5)), std=0.3, bias=0.01)
            a = x * x
            for f, arg in ((a.max, np.argmax), (a.min, np.argmin)):
                assert parts(caught(f)[0]) == parts(a.ravel()[int(arg(a.values))])


def test_never_without_a_real_bias():
    """Random arrays, correlated or not: where the warning is given, the simulated mean confirms the bound."""
    rng, given = np.random.default_rng(4), 0
    for n in (2, 3, 6, 20):
        for _ in range(15):
            S = rng.standard_normal((n, 3))
            m = ec.Model(order=1)
            a = m.input_array(np.zeros(3), std=1.0) @ S.T + rng.normal(0, 2, n)
            q, messages = caught(a.max)
            if messages:
                given += 1
                e = rng.standard_normal((20_000, 3)) @ S.T
                gap = (a.values + e).max(axis=1) - q.value - e[:, a.values.argmax()]
                assert gap.mean() + 5 * gap.std() / math.sqrt(20_000) > least(messages[0]) > 0.0995 * q.std
    assert 20 < given < 60


# ---------------------------------------------------------------------------------------------------------------------
# Internal models: their errors are not those of the user
# ---------------------------------------------------------------------------------------------------------------------
def test_silent_in_the_computations_of_the_library():
    a = inputs([1.0, 1.3, 0.2], bias=0.0, std=0.01)
    top = lambda v: np.max(v, axis=0)  # noqa: E731
    silent(lambda: a.max())
    silent(lambda: ec.sensitivities(lambda x, y: ec.array([x, y]).max(), at=[1.0, 1.3], hessian=True))
    silent(lambda: ec.BiasOperator.from_inputs([a[0], a[1]]).apply(lambda x, y: ec.array([x, y]).max(), at=[1.0, 1.001]))
    methods = ("calculus", "gauss", "sensitivity", "sigma_points", "monte_carlo")
    near = inputs([1.0, 1.01, 0.99], bias=0.0)
    r = silent(lambda: ec.compare_methods(top, [near], methods=methods, n_samples=1000, seed=1))
    assert r.results["calculus"].bias == 0.0
    silent(lambda: ec.compare_methods(lambda v: np.max(v, axis=0) + 0j, [near], methods=methods, n_samples=1000, seed=1,
                                      complex_output=True))
    assert len(caught(near.max)[1]) == 1                                         # and after it, said again
    S = st.uniform(0.0, 1.0, gamma=1.0)
    top = lambda x: np.max(np.array([1.0, 0.0]) * x + np.array([0.0, 0.5]))  # noqa: E731
    assert silent(lambda: S.gamma(top, at=0.51)) == 1.0


def test_an_exact_tie_is_still_said_in_a_comparison_of_methods():
    a = inputs([1.0, 1.0], bias=0.0)
    assert caught(lambda: ec.compare_methods(lambda v: np.max(v, axis=0), [a], methods=("calculus",)))[1]


def test_the_numbers_of_the_concepts_page():
    page = (Path(__file__).resolve().parents[1] / "docs" / "concepts.md").read_text(encoding="utf-8")
    t = 20.0 + 0.01 * np.arange(10)
    q, (message,) = caught(inputs(t, std=0.1, bias=0.0).max)
    assert f"here {least(message):.2f} for a simulated value of 0.12" in page
    x, y = inputs([1.0, 1.01])
    silent(lambda: (max(x, y), max([x, y]), x < y))                              # the limit that the page gives
    assert "write `ec.array([x, y]).max()`" in page and len(caught(ec.array([x, y]).max)[1]) == 1


# ---------------------------------------------------------------------------------------------------------------------
# The summary of an error that is zero at the first order
# ---------------------------------------------------------------------------------------------------------------------
NOTE = " (no error at the first order: the errors cancel, as in x - x, or their effect starts beyond it, as in x ** 2 at 0: " \
       "see errorcalculus.compare_methods)"


def test_the_summary_says_that_a_zero_error_is_of_the_first_order_only():
    x = ec.Model(order=1).input(0.0, std=0.3)
    for q, value in ((x ** 2, "0.0"), (ec.cos(x), "1.0"), (x - x, "0.0"), ((ec.array([x, x]) ** 2)[1], "0.0")):
        s = silent(q.summary)
        assert str(s) == f"{value} ± 0.0{NOTE}" and s.first_order_zero is True and "first_order_zero=True" in repr(s)
        assert (s.std, s.variance, s.bias) == (0.0, 0.0, None)
        assert str(q.summary(scale=0.25)) == f"{value} ± 0.0 (scale 0.25){NOTE}"
        assert pickle.loads(pickle.dumps(s)) == s == copy.copy(s)


def test_the_other_summaries_are_unchanged():
    m1, m2 = ec.Model(order=1), ec.Model(order=2)
    x, y = m1.input(2.0, std=0.5), m2.input(0.0, std=0.5, bias=0.0)
    for s, text in ((x.summary(), "2.0 ± 0.5"), ((0 * x).summary(), "0.0 ± 0.0"),
                    (m1.input(3.0, std=0.0).summary(), "3.0 ± 0.0"),
                    ((y - y).summary(), "0.0 ± 0.0 [bias 0.0, mean 0.0]")):
        assert str(s) == text and s.first_order_zero is False
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        assert str((y * y).summary()) == "0.0 ± 0.0 [bias 0.25, mean 0.25]"
    old = {k: v for k, v in x.summary().__dict__.items() if k != "first_order_zero"}         # a pickle of 0.7 or before
    s = object.__new__(ec.ErrorSummary)
    s.__setstate__(old)
    assert s == x.summary() and str(s) == "2.0 ± 0.5"
