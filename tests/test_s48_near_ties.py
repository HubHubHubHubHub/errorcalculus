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
    assert mean_of_the_larger(0.01, 0.2 * math.sqrt(2)) < bias == pytest.approx(0.159468, abs=1e-3)
    for f in (a.max, lambda: np.max(a), lambda: np.amax(a)):
        q, (message,) = caught(f)
        assert q is a[1]                                                         # the element, unchanged
        assert message.startswith("max of close values: ") and "the largest is then above the one returned" in message


def test_the_minimum_is_the_mirror():
    q, (message,) = caught(inputs([-1.0, -1.01, -0.99]).min)
    assert q.value == -1.01 and message.startswith("min of close values: ") and "np.min(v" in message
    assert "the smallest is then below the one returned" in message


def test_the_correlations_count():
    for c, n in ((-0.03, 1), (0.035, 0)):                                        # θ = 0.436 and 0.245, for d = 0.4
        m = ec.Model(order=2)
        x, y = m.correlated([5.0, 4.6], cov=[[0.04, c], [c, 0.09]])
        assert len(caught(ec.array([x, y]).max)[1]) == n


def test_a_loop_says_it_once():
    """The text holds no number: the default filter of Python shows it once for a line of the program."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("default")
        for k in range(20):
            inputs(20.0 + 0.01 * np.arange(10) + k, std=0.1 + 0.01 * k).max()
    (w,) = rec
    assert len(str(w.message)) < 520 and w.filename == __file__


def test_the_warning_is_at_the_line_of_the_user():
    with pytest.warns(ec.TieWarning) as rec:
        np.max(inputs([1.0, 1.01]))
    assert [w.filename for w in rec] == [__file__]


@pytest.mark.parametrize("name", ["max", "min"])
def test_the_simulation_that_the_message_gives_runs(name):
    a = inputs([1.0, 1.01, 0.99], bias=0.0)
    message = caught(getattr(a, name))[1][0]
    expression = re.search(r"import errorcalculus as ec: (ec\.compare_methods\(.*n_samples=100_000\)), for a", message).group(1)
    r = silent(lambda: eval(expression, {"ec": ec, "np": np, "a": a})).results
    assert r["calculus"].bias == 0.0
    assert abs(r["monte_carlo"].bias) == pytest.approx(0.159468, abs=3e-3)
    table = inputs([[1.0, 1.01, 0.99], [5.0, 1.0, 2.0]], bias=0.0)               # the two other cases that the message names
    r = eval(expression.replace("[a]", "[a[0]]"), {"ec": ec, "np": np, "a": table}).results
    assert abs(r["monte_carlo"].bias) == pytest.approx(0.159468, abs=3e-3)
    other = f"np.{name}(f(v), axis=0)"
    assert message.endswith("with " + other)
    r = eval(expression.replace(f"np.{name}(v, axis=0)", other), {"ec": ec, "np": np, "a": a, "f": lambda v: 3.0 * v + 1.0}).results
    assert abs(r["monte_carlo"].bias) == pytest.approx(3 * 0.159468, abs=9e-3)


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


def test_one_warning_for_all_the_lines():
    a = inputs([[1.0, 1.1, 0.0], [5.0, 3.0, 4.99], [9.0, 0.0, 1.0]])
    r, messages = caught(lambda: a.max(axis=1))
    assert len(messages) == 1 and [q.value for q in r] == [1.1, 5.0, 9.0]
    silent(lambda: a.max(axis=0))
    (message,) = caught(inputs([1.0, 1.0, 0.99]).max)[1]                         # an exact tie: its own message, alone
    assert "comparison at a tie" in message
    b = inputs([[1.0, 1.0, 0.0], [5.0, 3.0, 4.99]])                              # and it does not hide the other line
    assert ["comparison at a tie" in s for s in caught(lambda: b.max(axis=1))[1]] == [True, False]
    assert len(caught(lambda: b[:1].max(axis=1))[1]) == 1


def test_lines_of_different_units():
    """Thirty clear lines of tiny values, whose gaps are the smallest of the table, do not hide the close values."""
    v, std = np.tile([3e-6, 1e-6, 2e-6], (31, 1)), np.full((31, 3), 1e-9)
    v[17], std[17] = [300.0, 299.0, 1.0], 1.0
    a = inputs(v, std=std)
    assert len(caught(lambda: a.max(axis=1))[1]) == len(caught(lambda: a.min(axis=1))[1]) + 1 == 1
    v, std = np.tile([3e-6, 2.9e-6, 2.8e-6], (31, 1)), np.full((31, 3), 1e-9)     # the same for a value that is not the nearest one
    v[17], std[17] = [300.0, 0.0, 299.0], 1.0
    a = list(inputs(v, std=std))
    a[17] = ec.array([a[17][0], a[17][0] - 0.5, a[17][2]])
    assert len(caught(lambda: np.stack(a).max(axis=1))[1]) == 1
    a = inputs([[9.0, 1.0], [7.0, 6.0]], std=[[0.01, 0.01], [0.9, 0.2]])         # 0.057, beside 0.1 σ = 0.09: the σ of its line
    silent(lambda: a.max(axis=1))
    x, y, z = inputs([5.0, 1.0, 3.0])                                            # each element with those of its own line
    silent(lambda: ec.array([[x, y], [z, z - 0.01]]).max(axis=1))


def test_the_biases_move_the_means():
    """At order 2, the means are value + bias: two Gaussian errors, where the mean of the larger is known exactly."""
    seen = set()
    for name, sign in (("max", 1.0), ("min", -1.0)):
        for first in (-0.3, -0.05, 0.0, 0.05, 0.3):
            for second in (-0.3, 0.0, 0.3):
                a = inputs([7.0 + sign * 0.1, 7.0], std=0.1, bias=[first, second])
                d, theta = 0.1 + sign * (first - second), 0.1 * math.sqrt(2)
                n = len(caught(getattr(a, name))[1])
                assert n == (d < 2 * theta and mean_of_the_larger(d, theta) > 0.01)
                seen.add((name, n))
    assert len(seen) == 4
    assert len(caught(inputs([7.0, 6.9], std=0.0, bias=[0.0, 0.3]).max)[1]) == 1 # the biases alone change the order
    silent(inputs([7.0, 6.9], std=0.0, bias=[0.0, 0.05]).max)


def test_a_bias_of_curvature_counts():
    x, y = inputs([1.0, 1.0], std=0.1, bias=0.0)
    silent(ec.array([x, 0.99 - 30 * (y - 1.0) ** 2]).max)                        # the second one is 0.69 on average
    assert len(caught(ec.array([x, 0.65 + 30 * (y - 1.0) ** 2]).max)[1]) == 1    # and here 0.95


def test_another_distribution_declared():
    """Rectangular errors, d = 1.9 θ: the larger one is always the same, and the simulation gives no error to show."""
    s = (0.05, 1.0)
    for k, n in ((1.9, 0), (1.01, 0), (0.99, 1)):
        m = ec.Model(order=1)
        d = k * math.hypot(*s)
        a = ec.array([m.input(10.0 + d, std=ec.rectangular(s[0] * math.sqrt(3))), m.input(10.0, std=ec.rectangular(math.sqrt(3)))])
        assert len(caught(a.max)[1]) == n
        r = ec.compare_methods(lambda v: np.max(v, axis=0), [a], methods=("monte_carlo",), n_samples=20_000, seed=1)
        assert (abs(r.results["monte_carlo"].bias) > 0.1 * s[0]) or not n


def test_only_the_distributions_of_the_two_values_count():
    """An input that is in neither value, or that has a small part of the variance of their difference, changes nothing."""
    m = ec.Model(order=1)
    ruler = m.input(5.0, std=ec.rectangular(0.1))
    x, y = m.input(1.0, std=0.01), m.input(0.0, std=0.8)                         # d = 1.25 θ, 4 σ of x
    assert len(caught(ec.array([x, y]).max)[1]) == 1
    assert len(caught(ec.array([x + ruler, y + ruler]).max)[1]) == 1             # in both: not in the difference
    for part, n in ((0.24, 1), (0.26, 0)):                                       # a quarter of the variance of the difference
        r = m.input(0.0, std=ec.rectangular(math.sqrt(3 * part)))
        g = m.input(0.0, std=math.sqrt(1 - part))
        assert len(caught(ec.array([0.0 * g + 1.25, g + r]).max)[1]) == n
    table = ec.array([[x, y], [ruler, ruler - 5.0]])                             # and each line has its own rule
    assert len(caught(lambda: table.max(axis=1))[1]) == 1


def test_a_heavy_tail_keeps_the_limit_of_a_normal_error():
    """Student's t: beyond θ, the mean of the larger still moves by about as much as for a normal error, or more."""
    for df in (3, 5, 10):
        for k, n in ((1.15, 1), (1.99, 1), (2.01, 0)):
            m = ec.Model(order=1)
            y = m.input(0.0, std=ec.student(0.5, df))
            a = ec.array([m.input(k * math.hypot(y.std, 1e-3), std=1e-3), y])
            assert len(caught(a.max)[1]) == n
            r = ec.compare_methods(lambda v: np.max(v, axis=0), [a], methods=("monte_carlo",), n_samples=100_000, seed=1)
            assert r.results["monte_carlo"].bias > 0.1 * 1e-3


def test_only_a_few_rows_of_the_sharp_are_read(monkeypatch):
    """The cost does not follow the size of the sharp (n × n for n independent inputs): pairs examined, counted."""
    from errorcalculus import _array

    calls, real = [], _array._rules._erfc_np
    monkeypatch.setattr(_array._rules, "_erfc_np", lambda r: calls.append(r.size) or real(r))
    monkeypatch.setattr(ec.QuantityArray, "_std_norm", None)                     # reads all of it
    a = inputs(np.arange(1000) * 1.0, std=0.01, order=1)
    for f, pairs in ((a.max, 16), (a.min, 16), (lambda: a.reshape(100, 10).max(axis=1), 116)):
        calls.clear()
        silent(f)
        assert sum(calls) == pairs and max(calls) * 1000 <= 2 ** 15              # by blocks of rows: the memory is bounded


def test_each_line_has_its_nearest_value_examined():
    """Forty clear or strongly correlated lines do not hide the only one where the errors decide."""
    x = inputs([-0.1] + [100.0] * 40, std=1.0, order=1)
    for a, axis in ((np.stack([x, np.zeros(41)]), 0), (np.stack([x, x * 0.0]), 0), (np.stack([x, x * 0.0], axis=1), 1)):
        r, messages = caught(lambda: a.max(axis=axis))                           # what np.maximum(x, 0.0) says to write
        assert r[0].value == r[0].std == 0.0 and len(messages) == 1
    silent(lambda: np.stack([x[1:], np.zeros(40)]).max(axis=0))
    m = ec.Model(order=1)
    common, y = m.input_array(np.full(40, 5.0), std=1.0), m.input_array([5.0, 4.9], std=1.0)
    lines = [ec.array([c, c * (1.0 - 1e-6) - 1e-4]) for c in common]             # d/σ = 1e-4, θ = 1e-6
    silent(lambda: np.stack(lines).max(axis=1))
    assert len(caught(lambda: np.stack([*lines, y]).max(axis=1))[1]) == 1


def test_exact_ties_take_no_place():
    m = ec.Model(order=1)
    x, y = m.input(10.0, std=1.0), m.input(9.9, std=1.0)
    assert len(caught(ec.array([x] * 40 + [y]).max)[1]) == 1
    silent(ec.array([x] * 40).max)


def test_constant_lines_are_ranked_by_the_distance():
    """0 returned, a second value just below without crossing, and a third one that crosses: not only the nearest."""
    m = ec.Model(order=1)
    x, y = m.input(-0.1, std=0.01), m.input(-0.2, std=1.0)
    assert len(caught(ec.array([0.0 * x, x, y]).max)[1]) == 1
    far = [ec.array([0.0 * x, x - 50.0, y - 100.0])] * 30
    assert len(caught(lambda: np.stack([*far, ec.array([0.0 * x, x, y])]).max(axis=1))[1]) == 1


def test_the_nearest_values_are_examined():
    """The limit that the page gives: a value beyond the 16 nearest ones is not seen."""
    for n, seen in ((15, 1), (16, 0)):
        m = ec.Model(order=1)
        x, y = m.input(1.0, std=0.05), m.input(1.0, std=0.05)                    # two calibrations, n + 1 values with the first
        v = 10.0 - 0.001 * np.arange(n + 3)
        assert len(caught(ec.array([float(c) * (x if i <= n else y) for i, c in enumerate(v)]).max)[1]) == seen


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
    """Random arrays, correlated or not: where the warning is given, the simulated mean moves by a tenth of σ or more."""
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
                assert gap.mean() + 5 * gap.std() / math.sqrt(20_000) > 0.1 * q.std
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


def test_the_example_of_the_concepts_page():
    page = (Path(__file__).resolve().parents[1] / "docs" / "concepts.md").read_text(encoding="utf-8")
    assert len(caught(inputs(20.0 + 0.01 * np.arange(10), std=0.1, bias=0.0).max)[1]) == 1
    x, y = inputs([1.0, 1.01])
    silent(lambda: (max(x, y), max([x, y]), x < y))                              # the limit that the page gives
    assert "write `ec.array([x, y]).max()`" in page and len(caught(ec.array([x, y]).max)[1]) == 1
    assert "# The largest of several close values\n" in page                     # the title that the message names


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
                    ((y - y).summary(), "0.0 ± 0.0 [bias 0.0, value + bias = 0.0]")):
        assert str(s) == text and s.first_order_zero is False
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        assert str((y * y).summary()) == "0.0 ± 0.0 [bias 0.25, value + bias = 0.25]"
    old = {k: v for k, v in x.summary().__dict__.items() if k != "first_order_zero"}         # a pickle of 0.7 or before
    s = object.__new__(ec.ErrorSummary)
    s.__setstate__(old)
    assert s == x.summary() and str(s) == "2.0 ± 0.5"
