"""Calibration.from_series: the variance of F over one measurement, from quantities read separately.

The oracles are the definition by enumeration, exact identities, closed risks and simulations with their standard errors."""

import itertools
import math
import pickle
import re

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import calibration as cal

MANY = 100_000
U, I = [1.2, 0.7, 1.9], [0.3, -0.4, 0.8, 0.1, 0.5]


def product(x):
    return x[..., 0] * x[..., 1]


def quadratic(x):
    return x[..., 0]**2 + x[..., 0] * x[..., 1] - 0.5 * x[..., 1]**2


def curved(x):
    return np.exp(0.4 * x[..., 0] - 0.3 * x[..., 1])


def wave(x):
    return np.sin(x[..., 0]) * np.cos(x[..., 1])


def one(f):
    return lambda x: float(f(np.asarray(x)))


class Recorder:
    def __init__(self, f):
        self.f, self.points = f, []

    def __call__(self, x):
        self.points.append(np.array(x))
        return float(self.f(np.asarray(x)))


def enumeration(f, series):
    """The definition: the mean of (y − y')²/2 over the pairs of combinations that differ by every index."""
    grid = list(itertools.product(*[range(len(x)) for x in series]))
    y = {g: float(f(np.array([x[i] for x, i in zip(series, g)]))) for g in grid}
    return np.mean([(y[g] - y[h])**2 / 2 for g in grid for h in grid if all(i != j for i, j in zip(g, h))])


def close_to(values, expected, k=4.0):
    z = (values.mean() - expected) / (values.std() / np.sqrt(values.size))
    assert abs(z) < k, (values.mean(), expected, z)


def many_series(mu, sigma, sizes, rng, draw=None):
    draw = draw or (lambda shape: rng.standard_normal(shape))
    return [m + s * draw((MANY, n)) for m, s, n in zip(mu, sigma, sizes)]


def on_the_grid(f, Xs):
    """The complete estimate for many data sets at once."""
    sizes = [x.shape[1] for x in Xs]
    index = np.array(list(itertools.product(*[range(n) for n in sizes])))
    return cal._complete(f(np.stack([x[:, index[:, k]] for k, x in enumerate(Xs)], -1)), sizes)


def variance(f, mu, sigma):
    t, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    y = f(np.stack(np.meshgrid(mu[0] + sigma[0] * t, mu[1] + sigma[1] * t, indexing="ij"), -1))
    m = w @ y @ w
    return w @ (y - m)**2 @ w


# --- "direct" -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("series", [[U, I], [[1.0, 1.0, 2.0], [0.0, 0.0]], [[1.0, 2.5], [0.3, 0.1, 0.9], [2.0, 2.2, 1.7, 1.7]]])
@pytest.mark.parametrize("f", [quadratic, curved, wave])
def test_direct_is_the_mean_over_all_the_pairs_of_combinations(series, f):
    F = Recorder(f)
    v = cal.Calibration.from_series(series).variance(F)
    N = math.prod(map(len, series))
    assert v.method == "direct" and v.variance == pytest.approx(enumeration(f, series), rel=1e-12)
    assert v.evaluations == len(F.points) == N + 1
    assert {tuple(p) for p in F.points} == set(itertools.product(*series))
    assert v.outputs.shape == tuple(map(len, series)) and v.stderr is None and v.gain is None
    assert v.outputs[(1,) * len(series)] == float(f(np.array([x[1] for x in series])))


def test_direct_has_no_draw():
    c = cal.Calibration.from_series([U, I])
    assert c.variance(one(curved), seed=1).variance == c.variance(one(curved), seed=2).variance == c.variance(one(curved)).variance


def test_direct_keeps_its_digits_for_a_large_constant():
    c = cal.Calibration.from_series([U, I])
    assert c.variance(lambda x: 2.0**30 + quadratic(x)).variance == pytest.approx(c.variance(one(quadratic)).variance, rel=1e-6)


def test_direct_treats_several_outputs_one_by_one_and_accepts_a_vectorized_function():
    c = cal.Calibration.from_series([U, I])
    v = c.variance(lambda x: np.array([quadratic(x), curved(x)]))
    w = c.variance(lambda x: np.stack([quadratic(x.T), curved(x.T)]), vectorized=True)
    expected = [c.variance(one(f)).variance for f in (quadratic, curved)]
    assert np.allclose(v.variance, expected, rtol=1e-12) and np.allclose(w.variance, expected, rtol=1e-12)
    assert v.outputs.shape == w.outputs.shape == (3, 5, 2)


@pytest.mark.parametrize("f", [product, quadratic, curved, wave])
def test_direct_is_unbiased_for_normal_readings(f):
    rng = np.random.default_rng(50)
    close_to(on_the_grid(f, many_series((0.5, 0.2), (1.0, 0.7), (3, 6), rng)), variance(f, (0.5, 0.2), (1.0, 0.7)))


def test_direct_and_rows_are_unbiased_for_exponential_readings():
    rng = np.random.default_rng(51)                      # x² + y with x, y exponential: 24 − 4 + 1
    Xs = many_series((0, 0), (1, 1), (4, 3), rng, rng.standard_exponential)
    def f(x): return x[..., 0]**2 + x[..., 1]
    close_to(on_the_grid(f, Xs), 21.0)
    close_to(np.var(f(cal._rows(Xs, rng)), axis=-1, ddof=1), 21.0)


def test_direct_has_the_risk_announced_and_uses_the_long_series():
    # x y about 0, 3 and 20 readings: 0.835 for "direct" (closed form), 3 for one set of rows
    rng = np.random.default_rng(52)
    Xs = many_series((0, 0), (1, 1), (3, 20), rng)
    close_to((on_the_grid(product, Xs) - 1)**2, 0.8351, 4)
    close_to((np.var(product(cal._rows(Xs, rng)), axis=-1, ddof=1) - 1)**2, 3.0, 4)


# --- the cap --------------------------------------------------------------------------------------------------------------
def test_the_number_of_evaluations_has_a_cap_and_the_message_gives_two_ways_that_work():
    rng = np.random.default_rng(1)
    c = cal.Calibration.from_series([rng.normal(size=30), rng.normal(size=30), rng.normal(size=12)])
    called = []
    with pytest.raises(ec.InputError) as e:
        c.variance(called.append)
    text = str(e.value)
    assert not called and "10805" in text and "10000" in text
    budget = int(re.search(r"budget=(\d+)", text)[1])
    blocks = int(re.search(r'"rows", blocks=(\d+)', text)[1])
    v = c.variance(lambda x: x[0] * x[1] + x[2], budget=budget, vectorized=True)
    w = c.variance(lambda x: x[0] * x[1] + x[2], "rows", blocks=blocks, vectorized=True, seed=1)
    assert v.evaluations == budget == 10805 and w.evaluations <= 10000
    assert w.variance == pytest.approx(v.variance, rel=0.05)
    with pytest.raises(ec.InputError, match="budget"):
        c.variance(lambda x: x[0], budget=budget - 1)


def test_a_smaller_cap_is_obeyed():
    c = cal.Calibration.from_series([U, I])
    assert c.variance(one(product), budget=16).evaluations == 16
    with pytest.raises(ec.InputError, match="16 evaluations"):
        c.variance(one(product), budget=15)
    for bad in (0, 2.5, True):
        with pytest.raises(ec.InputError, match="budget"):
            c.variance(one(product), budget=bad)


# --- "rows" and "blocks" --------------------------------------------------------------------------------------------------
def test_rows_takes_each_reading_once_at_most_and_averages_to_direct():
    c, F = cal.Calibration.from_series([U, I]), Recorder(curved)
    v = c.variance(F, "rows", seed=3)
    P = np.array(F.points[:3])
    assert v.evaluations == len(F.points) == 4 and v.spread is None
    assert sorted(P[:, 0]) == sorted(U) and len(set(P[:, 1])) == 3 and set(P[:, 1]) <= set(I)
    assert v.variance == pytest.approx(np.var(curved(P), ddof=1), rel=1e-13)
    w = c.variance(lambda x: curved(x.T), "rows", blocks=20_000, vectorized=True, seed=3)
    assert w.evaluations == 60_005
    assert abs(w.variance - c.variance(one(curved)).variance) < 4 * w.spread / np.sqrt(20_000)


def test_rows_does_not_depend_on_sorted_series():
    rng = np.random.default_rng(53)
    Xs = [np.sort(x) for x in many_series((0.5, 0.2), (1, 1), (5, 5), rng)]
    # one permutation serves for a whole call of the kernel: small groups, so that the choices vary
    W = np.concatenate([np.var(product(cal._rows([x[k:k + 100] for x in Xs], rng)), axis=-1, ddof=1) for k in range(0, MANY, 100)])
    assert W.reshape(-1, 100).mean(1).mean() == pytest.approx(1.29, abs=0.05)


def test_a_fresh_block_keeps_the_mean_and_the_variance_of_each_series():
    rng = np.random.default_rng(2)
    for x in (np.array(U), np.array(I), np.array([1.0, 3.0]), np.full(4, 0.1)):
        y = cal._redrawn(x, rng)
        assert y.mean() == pytest.approx(x.mean(), rel=1e-14) and y.std() == pytest.approx(x.std(), rel=1e-13, abs=1e-300)
    assert np.array_equal(cal._redrawn(np.full(4, 0.1), rng), np.full(4, 0.1))


def test_blocks_is_unbiased_and_has_the_risk_of_the_proof():
    rng = np.random.default_rng(54)
    Xs, theta = many_series((0, 0), (1, 1), (3, 5), rng), 1.0
    W = [np.var(product(cal._rows(Xs, rng)), axis=-1, ddof=1)]
    W += [np.var(product(cal._rows([cal._redrawn(x, rng) for x in Xs], rng)), axis=-1, ddof=1) for _ in range(3)]
    B = np.mean(W, 0)
    close_to(B, theta)
    close_to((B - theta)**2, 1.3667 + (3 - 1.3667) / 4)


def test_blocks_counts_and_repeats():
    c, F = cal.Calibration.from_series([U, I]), Recorder(curved)
    v = c.variance(F, "blocks", blocks=4, seed=1)
    assert v.evaluations == len(F.points) == 16 and v.spread > 0
    assert v.variance == c.variance(one(curved), "blocks", blocks=4, seed=1).variance != c.variance(one(curved), "blocks", blocks=4, seed=2).variance


def test_blocks_is_refused_when_nothing_can_be_drawn():
    c = cal.Calibration.from_series([[1.0, 2.0], [0.5, 0.1]])
    with pytest.raises(ec.InputError, match='use "direct"'):
        c.variance(one(curved), "blocks")
    assert c.variance(one(curved), "direct").evaluations == 5


# --- "interpolation" ------------------------------------------------------------------------------------------------------
def test_interpolation_equals_direct_for_a_product_and_for_two_readings_each():
    for series, f in (([U, I], product), ([[1.0, 2.5], [0.3, 0.1]], quadratic)):
        c = cal.Calibration.from_series(series)
        v = c.variance(one(f), "interpolation", quadratic=True)
        assert v.evaluations == 7 and v.variance == pytest.approx(c.variance(one(f)).variance, rel=1e-12)


def test_interpolation_is_the_closed_form():
    a, b = np.array(U), np.array(I)
    s, m, n = np.array([a.var(ddof=1), b.var(ddof=1)]), np.array([a.mean(), b.mean()]), np.array([3, 5])
    g, D = np.array([2 * m[0] + m[1], m[0] - m[1]]), np.array([[2.0, 1.0], [1.0, -1.0]])
    w = 1 - 1 / n[:, None] - 1 / n
    w[[0, 1], [0, 1]] = (1 - 2 / n) * (n - 1) / (n + 1)
    expected = s @ g**2 + s @ (w * D**2) @ s / 2
    assert cal.Calibration.from_series([U, I]).variance(one(quadratic), "interpolation", quadratic=True).variance == pytest.approx(expected, rel=1e-12)


def test_interpolation_is_unbiased_with_the_smallest_risk():
    rng = np.random.default_rng(55)
    Xs = many_series((0, 0), (1, 1), (3, 5), rng)
    m, s = np.stack([x.mean(1) for x in Xs], -1), np.stack([x.std(1, ddof=1) for x in Xs], -1)
    beta, D = cal._polynomial(quadratic, m[:, None], s[:, None] * np.eye(2))
    v = cal._mean_over_series(beta, D, (3, 5))
    close_to(v, 0.5 * (4 + 2 + 1))                       # half the sum of the squared second derivatives
    assert np.mean((v - 3.5)**2) < np.mean((on_the_grid(quadratic, Xs) - 3.5)**2)


def test_a_series_of_equal_readings_gives_a_number_and_no_useless_evaluation():
    c = cal.Calibration.from_series([[1.0, 1.0, 1.0], I])
    F = Recorder(product)
    v = c.variance(F, "interpolation", quadratic=True)
    assert v.evaluations == len(F.points) == 4 and v.variance == pytest.approx(np.var(I, ddof=1), rel=1e-12)
    assert v.variance == pytest.approx(c.variance(one(product)).variance, rel=1e-12)


def test_interpolation_must_be_declared_and_is_checked():
    c = cal.Calibration.from_series([U, I])
    with pytest.raises(ec.InputError, match='quadratic=True; otherwise use "direct" or "blocks"'):
        c.variance(one(curved), "interpolation")
    with pytest.warns(ec.CalibrationWarning, match='use "direct" or "blocks"'):
        c.variance(one(curved), "interpolation", quadratic=True)


# --- what is said ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["direct", "rows", "blocks", "interpolation"])
def test_the_result_always_says_one_measurement(method):
    v = cal.Calibration.from_series([U, I]).variance(one(product), method, quadratic=True, seed=1)
    assert str(v).startswith("variance of F over one measurement, one reading of each of the 2 quantities (not of F at their means): ")
    assert "independent" in v.guarantee and v.guarantee in str(v)
    assert pickle.loads(pickle.dumps(v)).variance == v.variance


def test_what_the_object_holds():
    c = cal.Calibration.from_series((U, np.array(I)))
    assert isinstance(c, cal.Calibration) and c.n == (3, 5) and c.d == 2
    assert repr(c) == "Calibration(2 quantities read separately, 3 and 5 readings)"
    assert np.allclose(c.mean, [np.mean(U), np.mean(I)]) and np.allclose(c.cov, np.diag([np.var(U, ddof=1), np.var(I, ddof=1)]))
    assert [x.tolist() for x in c.X] == [U, I] and not c.X[0].flags.writeable and not c.mean.flags.writeable
    assert pickle.loads(pickle.dumps(c)).variance(one(curved)).variance == c.variance(one(curved)).variance


def test_options_lists_the_methods_with_their_true_cost():
    c = cal.Calibration.from_series([U, I])
    for budget in (None, 16, 200):
        rows = c.options(budget).rows
        assert [r.method for r in rows] == ["direct", "rows", "blocks", "interpolation"]
        for r in rows:
            assert r.available and (budget is None or r.evaluations <= budget)
            v = c.variance(one(product), r.method, quadratic=True, seed=1, **r.settings)
            assert v.evaluations == r.evaluations
    few = {r.method: r for r in c.options(8).rows}
    assert not few["direct"].available and "16 evaluations" in few["direct"].note and few["rows"].settings == {"blocks": 2}
    large = cal.Calibration.from_series([np.arange(200.0), np.arange(200.0)])
    assert not large.options().rows[0].available and "budget=40005" in large.options().rows[0].note
    assert large.options(40005).rows[0].available
    two = {r.method: r for r in cal.Calibration.from_series([[1.0, 2.0], [0.5, 0.1]]).options().rows}
    assert not two["blocks"].available and 'use "direct"' in two["blocks"].note


# --- what is refused ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["pair", "triplet", "simplex", "reflection", "control", "gradient", "other"])
def test_the_other_methods_are_refused_with_the_list(method):
    with pytest.raises(ec.InputError, match="'direct', 'rows', 'blocks', 'interpolation'"):
        cal.Calibration.from_series([U, I]).variance(one(product), method)


def test_rows_is_for_series_only():
    with pytest.raises(ec.InputError, match="from_series"):
        cal.Calibration(np.column_stack([U, U])).variance(one(product), "rows")
    with pytest.raises(ec.InputError, match="from_series"):
        cal.Calibration(np.column_stack([U, U])).variance(one(product), budget=100)


@pytest.mark.parametrize("settings", [{"outputs": [1.0]}, {"pairs": 3}, {"pilot": 3}, {"gradient": one(product)}, {"gradient_cost": 1}, {"blocks": 2}])
def test_settings_that_direct_does_not_use_are_refused(settings):
    with pytest.raises(ec.InputError, match=next(iter(settings)) + "= is not used"):
        cal.Calibration.from_series([U, I]).variance(one(product), **settings)


def test_a_generator_and_a_function_of_two_arguments_are_refused():
    c = cal.Calibration.from_series([U, I])
    with pytest.raises(ec.InputError, match="not a generator"):
        c.variance(one(product), "rows", seed=np.random.default_rng(1))
    with pytest.raises(ec.InputError, match="one argument"):
        c.variance(lambda u, i: u * i)


def test_a_table_is_refused_and_both_ways_out_work():
    X = np.random.default_rng(3).normal(size=(6, 2))
    with pytest.raises(ec.InputError) as e:
        cal.Calibration.from_series(X)
    assert "Calibration(X)" in str(e.value) and "Calibration.from_series(list(np.asarray(X).T))" in str(e.value)
    assert cal.Calibration(X).n == 6 and cal.Calibration.from_series(list(np.asarray(X).T)).n == (6, 6)


@pytest.mark.parametrize("series, words", [
    ([U], r"Calibration\(x\)"), ([1.0, 2.0, 3.0], "a sequence of readings for each quantity"), ([], "at least 2 quantities"), (3.0, "sequence"),
    ([U, [1.0]], r"x\[1\] has 1 reading.*Model\.input"), ([U, [1.0, np.nan]], r"x\[1\].*finite"), ([U, ["a", "b"]], r"x\[1\]"),
    ([U, [[1.0, 2.0], [3.0, 4.0]]], r"x\[1\]"), ([U, [1.0, 2j]], "complex")])
def test_wrong_series_are_named(series, words):
    with pytest.raises(ec.InputError, match=words):
        cal.Calibration.from_series(series)


def test_rows_of_different_lengths_send_to_from_series():
    with pytest.raises(ec.InputError) as e:
        cal.Calibration([U, I])
    assert "Calibration.from_series(X)" in str(e.value) and "Model.readings" in str(e.value)


def test_a_point_where_f_is_not_defined_is_explained():
    c = cal.Calibration.from_series([[0.1, 0.2, 3.0], [0.0, 1.0]])
    with pytest.raises(ec.NonFiniteError, match="combines one reading of each quantity"):
        c.variance(lambda x: np.log(x[0] - x[1]))
    with pytest.raises(ec.NonFiniteError, match='use "direct"'):
        cal.Calibration.from_series([[0.1, 0.2, 3.0], [1.0, 1.5]]).variance(lambda x: np.log(x[0]) + x[1], "blocks", blocks=50, seed=1)


def test_a_noise_of_f_and_a_constant_f_give_warnings():
    c, rng = cal.Calibration.from_series([U, I]), np.random.default_rng(4)
    with pytest.warns(ec.CalibrationWarning, match="two different values"):
        c.variance(lambda x: product(x) + rng.normal())
    with pytest.warns(ec.CalibrationWarning, match="same value"):
        assert c.variance(lambda x: 0.1).variance == 0
