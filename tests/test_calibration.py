"""errorcalculus.calibration: the variance of F over one measurement, from a few measurements of its input.

The oracles are closed forms, exact integrals (Gauss–Hermite), identities and simulations with their standard errors. The
estimators of the module accept leading axes, so that the simulations run on many calibrations at once."""

import dataclasses
import inspect
import itertools
import pickle
import re
import warnings
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import calibration as cal

Q = np.array([np.sqrt(0.5), 0.0])                       # the running example: F = |x|², sigma = 1, six measurements
C2 = np.array([[2.0, 0.6], [0.6, 0.5]])
MANY = 100_000


def square(x):
    return (x**2).sum(-1)


def curved(x):
    return np.sin(1.3 * x[..., 0]) + np.exp(0.4 * x[..., 1]) + 0.3 * x[..., 0] * x[..., 1]


def affine(x):
    return 1.0 + 2.0 * x[..., 0] - x[..., 1]


def one(f):
    """The same function for one point."""
    return lambda x: float(f(np.asarray(x)))


def truth(f, q, C):
    """Var f(X), X normal, by a Gauss–Hermite rule of 60 × 60 nodes."""
    t, w = np.polynomial.hermite_e.hermegauss(60)
    w = w / w.sum()
    y = f(q + np.stack(np.meshgrid(t, t, indexing="ij"), -1) @ np.linalg.cholesky(C).T)
    m = w @ y @ w
    return w @ (y - m)**2 @ w


def s2(y):
    return np.var(y, axis=-1, ddof=1)


def sample(q, C, n, rng, many=MANY):
    return q + rng.standard_normal((many, n, len(q))) @ np.linalg.cholesky(C).T


def close_to(values, expected, k=4.0):
    """The mean of the values is the expected one, within k standard errors."""
    z = (values.mean() - expected) / (values.std() / np.sqrt(values.size))
    assert abs(z) < k, (values.mean(), expected, z)


class Recorder:
    """F, with the points it received."""

    def __init__(self, f):
        self.f, self.points = f, []

    def __call__(self, x):
        self.points.append(np.array(x))
        return float(self.f(np.asarray(x)))


pytestmark = pytest.mark.filterwarnings("ignore:X is read as")            # many cases have n < d on purpose


def data(n=6, d=2, seed=1):
    return np.random.default_rng(seed).standard_normal((n, d)) + 0.5


# --- the direct variance and the result ---------------------------------------------------------------------------------
def test_direct_is_the_sample_variance_of_the_outputs():
    X = data()
    F = Recorder(square)
    v = cal.Calibration(X).variance(F)
    assert v.method == "direct" and v.evaluations == 7 and v.gain is None
    assert v.variance == pytest.approx(np.var((X**2).sum(1), ddof=1), rel=1e-14)
    assert np.array_equal(v.outputs, (X**2).sum(1)) and np.array_equal(F.points, np.r_[X, X[5:]])
    assert cal.Calibration(X[:2]).variance(one(square)).variance == pytest.approx(np.var((X[:2]**2).sum(1), ddof=1))


def test_the_module_and_the_warning_are_reached_from_the_package():
    assert ec.calibration is cal
    assert ec.CalibrationWarning is cal.CalibrationWarning and issubclass(ec.CalibrationWarning, UserWarning)
    assert ec.CalibrationWarning.__module__ == "errorcalculus"


def test_the_result_is_frozen_and_pickles():
    v = cal.Calibration(data(), shape=np.eye(2)).variance(one(square), "pair", seed=3)
    with pytest.raises(AttributeError):
        v.variance = 1.0
    with pytest.raises(ValueError):
        v.outputs[0] = 1.0
    w = pickle.loads(pickle.dumps(v))
    assert w.variance == v.variance and np.array_equal(w.outputs, v.outputs) and not w.outputs.flags.writeable


# --- rule 1: the target is the variance over one measurement ------------------------------------------------------------
def test_the_target_is_said_everywhere():
    v = cal.Calibration(data()).variance(one(square))
    assert v.target == "variance of F over one measurement (not of the mean of the 6 measurements of 2 quantities)"
    assert v.target in str(v)
    for text in (cal.__doc__, cal.Calibration.__doc__, cal.Calibration.variance.__doc__):
        assert "one measurement" in text and ("readings" in text or "Calibration" in text)


def test_the_target_is_not_the_variance_of_the_mean():
    # an affine F of variance 5: the estimators have the mean 5, not 5/n
    X = sample(Q, np.eye(2), 6, np.random.default_rng(11))
    close_to(s2(affine(X)), 5.0)
    close_to(cal._pair(affine, X, affine(X), np.eye(2), np.random.default_rng(12))[0], 5.0)


# --- the draws keep what they must keep ---------------------------------------------------------------------------------
def test_pair_moves_two_measurements_and_keeps_their_mean_and_their_distance():
    X, L = data(), np.linalg.cholesky(C2)
    F = Recorder(curved)
    v = cal.Calibration(X, shape=C2).variance(F, "pair", seed=5)
    A, B = F.points[6:8]
    assert v.evaluations == len(F.points) == 9
    (i, j), = [p for p in itertools.combinations(range(6), 2) if np.allclose(A + B, X[p[0]] + X[p[1]], rtol=1e-12)]
    assert np.linalg.norm(np.linalg.solve(L, A - B)) == pytest.approx(np.linalg.norm(np.linalg.solve(L, X[i] - X[j])))
    assert np.linalg.norm(A - X[i]) > 1e-3 and np.linalg.norm(A - X[j]) > 1e-3
    y = curved(X)
    W, W2 = s2(y), s2(np.r_[curved(A), curved(B), np.delete(y, [i, j])])
    assert v.variance == pytest.approx((W + W2) / 2, rel=1e-13) and v.gain == pytest.approx((W - W2)**2 / 4, rel=1e-10)


def test_triplet_reflects_three_measurements_through_their_mean():
    X = data()
    F = Recorder(curved)
    v = cal.Calibration(X).variance(F, "triplet")
    P = np.array(F.points[6:9])
    assert v.evaluations == len(F.points) == 10
    i, = [list(t) for t in itertools.combinations(range(6), 3) if np.allclose(P.sum(0), X[list(t)].sum(0), rtol=1e-12)]
    key = lambda A: A[np.argsort(A[:, 0])]
    np.testing.assert_allclose(key(P), key(2 * X[i].mean(0) - X[i]), rtol=1e-12)
    y = curved(X)
    W, W2 = s2(y), s2(np.r_[curved(P), np.delete(y, i)])
    assert v.variance == pytest.approx((W + W2) / 2, rel=1e-13) and v.gain == pytest.approx((W - W2)**2 / 4, rel=1e-10)


@pytest.mark.filterwarnings("ignore:the average over")
@pytest.mark.parametrize("n, d", [(6, 2), (3, 1), (4, 7)])
def test_blocks_keep_the_mean_and_the_estimated_covariance(n, d):
    X = data(n, d)
    A = np.random.default_rng(2).standard_normal((d, d))
    C = A @ A.T + np.eye(d)
    R = X - X.mean(0)
    for shape in (None, C):
        F = Recorder(lambda x: np.cos(x).sum())
        v = cal.Calibration(X, shape=shape).variance(F, "blocks", blocks=2, seed=4)
        assert v.evaluations == len(F.points) == 3 * n + 1
        P = np.array(F.points[:-1]).reshape(3, n, d)
        for Y in P[1:]:
            np.testing.assert_allclose(Y.mean(0), X.mean(0), rtol=1e-12)
            T = Y - Y.mean(0)
            assert not np.allclose(Y, X)
            if shape is None:
                np.testing.assert_allclose(T.T @ T, R.T @ R, atol=1e-12)
            else:
                assert np.sum(T @ np.linalg.inv(C) * T) == pytest.approx(np.sum(R @ np.linalg.inv(C) * R))
        W = s2(np.cos(P).sum(-1))
        assert not np.allclose(P[1], P[2])
        assert v.variance == pytest.approx(W.mean(), rel=1e-12) and v.gain == pytest.approx(2 / 3 * s2(W), rel=1e-9)


def test_one_fresh_block_has_the_gain_of_a_pair_of_variances():
    v = cal.Calibration(data()).variance(one(curved), "blocks", seed=1)
    W = s2(v.outputs)
    assert v.evaluations == 13 and v.gain == pytest.approx((2 * (v.variance - W))**2 / 4)


def test_the_rotations_are_uniform():
    # E O = 0, E O_ij² = 1/k, E O_ij⁴ = 3/(k(k + 2)): the first columns of a QR factor without its signs fail the first
    O = cal._haar((MANY,), 3, np.random.default_rng(8))
    np.testing.assert_allclose(O @ np.swapaxes(O, 1, 2), np.broadcast_to(np.eye(3), O.shape), atol=1e-12)
    for i, j in itertools.product(range(3), range(3)):
        close_to(O[:, i, j], 0.0)
        close_to(O[:, i, j]**2, 1 / 3)
        close_to(O[:, i, j]**4, 1 / 5)
    H = cal._contrasts(5)
    np.testing.assert_allclose(H @ H.T, np.eye(4), atol=1e-15)
    np.testing.assert_allclose(H.sum(1), 0.0, atol=1e-15)


# --- simulations: no bias, and the gains ---------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [square, curved])
@pytest.mark.parametrize("C", [np.eye(2), C2])
def test_the_estimators_have_the_true_variance_as_mean_and_a_smaller_risk(f, C):
    rng = np.random.default_rng(21)
    X, L, theta = sample(Q, C, 6, rng), np.linalg.cholesky(C), truth(f, Q, C)
    y = f(X)
    direct = s2(y)
    close_to(direct, theta)
    blocks = [cal._average(cal._blocks(f, X, y, shape, rng, m)) for shape, m in ((L, 1), (None, 1), (L, 3))]
    for value, gain in (cal._pair(f, X, y, L, rng), cal._triplet(f, X, y), *blocks):
        close_to(value, theta)
        measured = (direct - theta)**2 - (value - theta)**2
        close_to(measured - gain, 0.0)                  # the estimated gain has the true gain as mean
        assert gain.mean() > 5 * gain.std() / np.sqrt(MANY)


def test_triplet_changes_nothing_for_an_affine_response():
    X = sample(Q, C2, 5, np.random.default_rng(3), 1000)
    y = affine(X)
    value, gain = cal._triplet(affine, X, y)
    np.testing.assert_allclose(value, s2(y), rtol=1e-12)
    assert gain.max() < 1e-24
    L = np.linalg.cholesky(C2)
    assert (cal._pair(affine, X, y, L, np.random.default_rng(4))[1] > 1e-12).mean() > 0.9        # the pair does


def test_an_affine_response_gains_the_known_share_with_the_pair():
    # θ²(d − 1)/(d(n − 1)²)
    rng = np.random.default_rng(13)
    X = rng.standard_normal((MANY, 4, 3))
    f = lambda x: x[..., 0]
    close_to(cal._pair(f, X, f(X), np.eye(3), rng)[1], 2 / 27)


# --- the order of the rows -----------------------------------------------------------------------------------------------
def test_the_measurements_moved_are_drawn_at_random():
    # powers of 2: a sum of rows says which rows; every subset has the same probability
    x = 2.0 ** np.arange(5)
    X = np.c_[x, x[::-1]]
    c, many = cal.Calibration(X, shape=np.eye(2)), 3000
    for method, k in (("pair", 2), ("triplet", 3)):
        found = {}
        for seed in range(many):
            F = Recorder(square)
            c.variance(F, method, seed=seed, outputs=square(X))
            total = int(round(np.sum(F.points[:-1], axis=0)[0]))
            found[total] = found.get(total, 0) + 1
        assert set(found) == {sum(int(x[i]) for i in t) for t in itertools.combinations(range(5), k)}
        counts = np.array(list(found.values()))
        assert ((counts - many / 10)**2).sum() / (many / 10) < 33.7             # chi², 9 degrees of freedom, 1e-4


def test_sorted_rows_do_not_create_a_bias():
    # moving always the first three rows: a bias when the rows are sorted; the mean over all the triplets has none
    rng = np.random.default_rng(31)
    X = rng.standard_normal((MANY, 6, 1))
    f = lambda x: np.tanh(2 * x[..., 0])
    t, w = np.polynomial.hermite_e.hermegauss(100)
    theta = w @ np.tanh(2 * t)**2 / w.sum()
    S = np.sort(X, 1)
    first = cal._triplet(f, S, f(S))[0]
    assert (first.mean() - theta) / (first.std() / np.sqrt(MANY)) > 8
    rows = [list(t) + [i for i in range(6) if i not in t] for t in itertools.combinations(range(6), 3)]
    close_to(np.mean([cal._triplet(f, S[:, r], f(S[:, r]))[0] for r in rows], axis=0), theta)


def test_the_estimate_does_not_depend_on_the_order_of_the_rows():
    # over the draws: the same values with the same probabilities for sorted and for permuted rows
    x = np.random.default_rng(32).standard_normal(5)
    found = [{round(cal.Calibration(r).variance(np.exp, "triplet", seed=s).variance, 10) for s in range(200)}
             for r in (x, np.sort(x), -np.sort(-x))]
    assert found[0] == found[1] == found[2] and len(found[0]) == 10
    v = cal.Calibration(np.sort(x)).variance(np.exp, "triplet", seed=1)
    np.testing.assert_allclose(v.outputs, np.exp(np.sort(x)))                   # in the order of the rows


# --- blocks: the average may not be stable ------------------------------------------------------------------------------
def test_blocks_warns_when_the_average_is_not_stable():
    # one measurement far above the others: its block weighs 1/(m + 1), and it carries most of the average
    x = np.r_[np.random.default_rng(2).standard_normal(49), 8.0]
    c = cal.Calibration(x)
    with pytest.warns(ec.CalibrationWarning, match="not stable") as w:
        v = c.variance(np.exp, "blocks", blocks=100, seed=3, vectorized=True)
    assert w[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = []
        c.variance(lambda t: P.append(t) or np.exp(t), "blocks", blocks=100, seed=3, vectorized=True)
    W = s2(np.exp(np.array(P[:-1])))
    assert v.variance == pytest.approx(W.mean()) and v.spread == pytest.approx(np.std(W[1:], ddof=1))
    assert np.sqrt(s2(W) / 101) > v.variance * np.sqrt(2 / 49)


def test_blocks_is_silent_for_an_ordinary_function():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for seed in range(200):
            c = cal.Calibration(data(seed=seed))
            assert c.variance(lambda x: square(x.T), "blocks", blocks=4, seed=seed, vectorized=True).spread > 0
            v = c.variance(lambda x: np.exp(3 * x[0]), "blocks", seed=seed, vectorized=True)
            assert v.spread is None                     # one fresh block shows no spread, and gives no warning
    assert cal.Calibration(data()).variance(one(square)).spread is None


# --- rules 2 and 5, and the refusals ------------------------------------------------------------------------------------
def test_options_evaluates_nothing_and_takes_no_function():
    assert "F" not in inspect.signature(cal.Calibration.options).parameters
    o = cal.Calibration(data(), shape=np.eye(2)).options()
    costs = {r.method: r.evaluations for r in o.rows if r.available}
    assert [costs[m] for m in ("direct", "pair", "triplet", "blocks")] == [7, 9, 10, 13]


def test_options_says_what_is_missing():
    free = {r.method: r for r in cal.Calibration(data()).options().rows}
    assert not free["pair"].available and "shape=" in free["pair"].note
    line = {r.method: r for r in cal.Calibration(data()[:, 0]).options().rows}
    assert not line["pair"].available
    two = {r.method: r for r in cal.Calibration(data()[:2]).options().rows}
    assert [m for m, r in two.items() if r.available] == ["direct"]


def test_options_uses_the_budget():
    c = cal.Calibration(data(), shape=np.eye(2))
    rows = {r.method: r for r in c.options(budget=20).rows}
    assert rows["blocks"].settings == {"blocks": 2} and rows["blocks"].evaluations == 19
    assert not {r.method: r for r in c.options(budget=9).rows}["triplet"].available
    assert "budget" in {r.method: r for r in c.options(budget=9).rows}["triplet"].note
    for r in c.options(budget=30).rows[:4]:
        assert c.variance(one(curved), r.method, seed=0, **r.settings).evaluations == r.evaluations <= 30
    assert all(m in str(c.options(budget=20)) for m in rows)
    with pytest.raises(ec.InputError, match="budget"):
        c.options(budget=0)


def test_the_method_never_depends_on_the_outputs():
    p = inspect.signature(cal.Calibration.variance).parameters["method"]
    assert p.default == "direct"
    with pytest.raises(ec.InputError, match="method"):
        cal.Calibration(data()).variance(one(square), "auto")


def test_refusals_that_say_what_to_do():
    X = data()
    with pytest.raises(ec.InputError, match="shape="):
        cal.Calibration(X).variance(one(square), "pair")
    with pytest.raises(ec.InputError, match="exchanges"):
        cal.Calibration(X[:, 0], shape=1.0).variance(np.sin, "pair")
    for method in ("pair", "triplet", "blocks"):
        with pytest.raises(ec.InputError, match="at least 3 measurements"):
            cal.Calibration(X[:2], shape=np.eye(2)).variance(one(square), method)
        with pytest.raises(ec.InputError, match=r'\(with 2, use "direct"\)$'):
            cal.Calibration(X[:2]).variance(one(square), method)
        with pytest.raises(ec.InputError, match="at least 3 measurements.*X is read as 2 measurements of 50 quantities, one per row"):
            cal.Calibration(np.zeros((2, 50))).variance(one(square), method)
    with pytest.raises(ec.InputError, match="at least 2 measurements"):
        cal.Calibration(X[:1])
    with pytest.raises(ec.CovarianceError, match="shape is not symmetric"):
        cal.Calibration(X, shape=[[1.0, 0.3], [0.2, 1.0]])
    for bad in ([[1.0, 1.0], [1.0, 1.0]], np.diag([1.0, -1.0]), np.diag([1.0, 0.0])):
        with pytest.raises(ec.InputError, match="symmetric and positive definite"):
            cal.Calibration(X, shape=bad)
    v = np.array([1.0, 1 / 3])
    with pytest.raises(ec.InputError, match="positive definite"):
        cal.Calibration(X, shape=np.outer(v, v))
    assert cal.Calibration(X * [1, 1e-12], shape=np.diag([1.0, 1e-24])).d == 2     # units, not a singular matrix
    with pytest.raises(ec.InputError, match="2 × 2"):
        cal.Calibration(X, shape=np.eye(3))
    with pytest.raises(ec.InputError, match="finite"):
        cal.Calibration([[1.0, np.nan], [0.0, 1.0]])
    with pytest.raises(ec.InputError, match="complex"):
        cal.Calibration(X + 0j)
    with pytest.raises(ec.InputError):
        cal.Calibration(np.zeros((3, 2, 2)))
    with pytest.raises(ec.InputError):
        cal.Calibration(np.ma.masked_array(X, X > 1))


def test_options_of_another_method_are_refused():
    c = cal.Calibration(data(), shape=np.eye(2))
    with pytest.raises(ec.InputError, match="blocks= is not used"):
        c.variance(one(square), "pair", blocks=3)
    for bad in (0, 1.5, True):
        with pytest.raises(ec.InputError, match="blocks"):
            c.variance(one(square), "blocks", blocks=bad)
    with pytest.raises(ec.InputError, match="seed"):
        c.variance(one(square), "blocks", seed=np.random.default_rng(0))


def test_the_gaussian_condition_is_in_the_guarantee():
    c = cal.Calibration(data(), shape=np.eye(2))
    assert "whatever this distribution" in c.variance(one(square)).guarantee
    for method in ("pair", "triplet", "blocks"):
        g = c.variance(one(square), method).guarantee
        assert "normal" in g and 'only "direct" keeps its guarantee' in g, method


# --- the function: points, copies, several outputs, refusals ------------------------------------------------------------
def test_outputs_already_computed_are_not_computed_again():
    X = data()
    c = cal.Calibration(X, shape=np.eye(2))
    for method, new in (("direct", 1), ("pair", 3), ("triplet", 4), ("blocks", 7)):
        F = Recorder(curved)
        v = c.variance(F, method, outputs=curved(X), seed=2)
        assert v.evaluations == len(F.points) == new
        assert v.variance == pytest.approx(c.variance(one(curved), method, seed=2).variance, rel=1e-14)
    with pytest.raises(ec.InputError, match="6 measurements"):
        c.variance(one(curved), outputs=curved(X)[:5])
    with pytest.raises(ec.NonFiniteError, match="outputs"):
        c.variance(one(curved), outputs=[1, 2, 3, 4, 5, np.inf])


def test_vectorized_receives_the_points_on_the_last_axis():
    X = data()
    c = cal.Calibration(X, shape=C2)
    seen = []

    def F(x):
        seen.append(x.shape)
        return curved(x.T)

    for method in ("direct", "pair", "triplet", "blocks"):
        assert c.variance(F, method, vectorized=True, seed=9).variance == pytest.approx(
            c.variance(one(curved), method, seed=9).variance, rel=1e-13)
    assert seen[0] == (2, 6) and (2, 2) in seen
    with pytest.raises(ec.InputError, match="last axis"):
        c.variance(lambda x: 1.0, vectorized=True)


def test_a_series_of_numbers_gives_numbers_to_the_function():
    x = np.array([1.1, 0.9, 1.3, 0.8])
    got = []
    v = cal.Calibration(x).variance(lambda t: got.append(t) or t**2, "triplet", seed=1)
    assert all(type(t) is float for t in got) and v.evaluations == 8
    column = cal.Calibration(x[:, None]).variance(lambda t: float(t[0])**2, "triplet", seed=1)
    assert column.variance == v.variance
    w = cal.Calibration(x).variance(np.square, "blocks", vectorized=True, seed=1)
    assert w.variance == pytest.approx(cal.Calibration(x).variance(lambda t: t * t, "blocks", seed=1).variance)


@pytest.mark.filterwarnings("ignore:F has the same value")
def test_several_outputs_are_treated_one_by_one():
    X = data()
    c = cal.Calibration(X, shape=np.eye(2))
    G = lambda x: np.array([[square(x), curved(x)], [affine(x), 0.0]])
    for method in ("direct", "pair", "triplet", "blocks"):
        v = c.variance(G, method, seed=6)
        a, b = (c.variance(one(f), method, seed=6) for f in (square, curved))
        assert v.variance.shape == (2, 2) and v.outputs.shape == (6, 2, 2) and v.evaluations == a.evaluations
        np.testing.assert_allclose(v.variance[0], [a.variance, b.variance], rtol=1e-13)
        if method != "direct":
            np.testing.assert_allclose(v.gain[0], [a.gain, b.gain], rtol=1e-9)
        assert v.variance[1, 1] == 0.0 and "\n" in str(v)
        w = c.variance(G, method, seed=6, outputs=[G(x) for x in X])            # one row per measurement
        np.testing.assert_allclose(w.variance, v.variance, rtol=1e-13)
        np.testing.assert_array_equal(w.outputs, v.outputs)
    with pytest.raises(ec.InputError, match="same shape"):
        c.variance(lambda x: np.zeros(1 + (x[0] > 0.5)))


def test_a_function_that_writes_in_its_argument_or_reuses_its_output():
    X = data()
    kept = X.copy()
    c = cal.Calibration(X, shape=np.eye(2))
    X[:] = 0.0                                          # the measurements were copied
    buffer = np.zeros(1)

    def F(x):
        buffer[0] = square(x)
        x[:] = np.nan
        return buffer

    for method in ("direct", "pair", "triplet", "blocks"):
        assert c.variance(F, method, seed=1).variance[0] == pytest.approx(
            cal.Calibration(kept, shape=np.eye(2)).variance(one(square), method, seed=1).variance, rel=1e-14)
    assert not c.X.flags.writeable and np.array_equal(c.X, kept)


def test_refused_outputs():
    c = cal.Calibration(data())
    with pytest.raises(ec.NonFiniteError, match=r"at the point \[") as e:
        c.variance(lambda x: np.log(-1.0) if x[0] > 0 else 1.0)
    assert "nan" in str(e.value)
    with pytest.raises(ec.InputError, match="complex"):
        c.variance(lambda x: 1j * x[0])
    with pytest.raises(ec.InputError, match="real numbers"):
        c.variance(lambda x: "a")
    m = ec.Model(order=1)
    q = m.input(1.0, std=0.1)
    with pytest.raises(ec.InputError, match="quantity"):
        c.variance(lambda x: q)
    with pytest.raises(ec.InputError, match="callable"):
        c.variance(3.0)


def test_the_seed_gives_the_same_draws():
    c = cal.Calibration(data(), shape=np.eye(2))
    v = [c.variance(one(curved), "blocks", seed=s).variance for s in (7, 7, np.random.SeedSequence(7), (7, 1), None)]
    assert v[0] == v[1] == v[2] and len({v[0], v[3], v[4]}) == 3


def test_the_numbers_read_on_a_calibration():
    X = data()
    c, g = cal.Calibration(X), cal.Calibration(X, shape=C2)
    np.testing.assert_allclose(c.mean, X.mean(0))
    np.testing.assert_allclose(c.cov, np.cov(X.T), rtol=1e-13)
    R = X - X.mean(0)
    np.testing.assert_allclose(g.cov, np.sum(R @ np.linalg.inv(C2) * R) / 10 * C2, rtol=1e-13)
    assert (c.n, c.d) == (6, 2) and "6 measurements" in repr(c) and "2" in repr(c)


# --- a function known to be quadratic -----------------------------------------------------------------------------------
def polynomial(d, seed=0, A=None):
    """F(x) = 0.7 + b·x + ½ xᵀAx, with b and A, for points on the last axis but one."""
    rng = np.random.default_rng(100 + seed)
    b, M = rng.standard_normal(d), rng.standard_normal((d, d))
    A = M + M.T if A is None else A
    return (lambda x: 0.7 + x @ b + np.einsum("...i,ij,...j->...", x, A, x) / 2), b, A


def smallest(X, C, b, A):
    """The conditional mean of the direct variance given the mean and the estimated covariance, for a quadratic F."""
    n, d = X.shape
    R = X - X.mean(0)
    g = b + A @ X.mean(0)                               # the gradient at the mean
    if C is None:
        S, k = R.T @ R, n - 1
        return g @ S @ g / k + (k * np.trace(S @ A @ S @ A) - np.trace(S @ A)**2) / (2 * k * n * (n + 1))
    nu = d * (n - 1)
    v = np.sum(R @ np.linalg.inv(C) * R) / nu
    return v * g @ C @ g + (1 - 2 / n) * nu / (nu + 2) * v**2 * np.trace(C @ A @ C @ A) / 2


def spd(d, seed=0):
    M = np.random.default_rng(200 + seed).standard_normal((d, d))
    return M @ M.T + np.eye(d)


@pytest.mark.parametrize("n, d", [(6, 2), (3, 1), (3, 4), (5, 3), (4, 3)])
@pytest.mark.parametrize("known", [True, False])
def test_interpolation_is_the_conditional_mean_of_the_direct_variance(n, d, known):
    X, C = data(n, d, 3), spd(d) if known else None
    f, b, A = polynomial(d)
    c = cal.Calibration(X, shape=C)
    v = c.variance(one(f), "interpolation", quadratic=True)
    U = smallest(X, C, b, A)
    r = d if known else min(d, n - 1)
    assert v.variance == pytest.approx(U, rel=1e-9) and v.evaluations == (r + 1) * (r + 2) // 2 + 1
    assert v.outputs is None and v.gain is None and v.spread is None
    # the oracle itself: the mean of the variances of many complete draws
    rng = np.random.default_rng(41)
    many = np.broadcast_to(X, (40_000, n, d))
    Y = cal._draw(many, None if C is None else np.linalg.cholesky(C), rng)
    close_to(s2(f(Y)), U)


def test_interpolation_where_the_measurements_span_less_than_expected():
    # four measurements on a line of the plane, and four equal ones
    X = np.outer([0.0, 1.0, 2.5, 4.0], [1.0, 2.0]) + 1.0
    f, b, A = polynomial(2)
    v = cal.Calibration(X).variance(one(f), "interpolation", quadratic=True)
    assert v.evaluations == 4 and v.variance == pytest.approx(smallest(X, None, b, A), rel=1e-9)
    with pytest.warns(ec.CalibrationWarning, match="same value"):
        assert cal.Calibration(np.ones((4, 2))).variance(one(f), "interpolation", quadratic=True).variance == 0.0


@pytest.mark.parametrize("n, d", [(6, 2), (3, 1), (3, 5), (8, 3)])
def test_simplex_is_the_same_number_when_the_curvature_is_isotropic(n, d):
    X, C = data(n, d, 7), spd(d, 1)
    f, b, A = polynomial(d, 1, 1.7 * np.linalg.inv(C))
    c = cal.Calibration(X, shape=C)
    for seed in range(5):
        v = c.variance(one(f), "simplex", quadratic=True, seed=seed)
        assert v.variance == pytest.approx(smallest(X, C, b, A), rel=1e-9) and v.evaluations == d + 4
    f, b, A = polynomial(d, 2)
    values = cal._simplex(f, np.broadcast_to(X, (40_000, n, d)), np.linalg.cholesky(C), np.random.default_rng(42))
    assert values.min() >= 0
    if d > 1:
        assert values.std() > 1e-3 * values.mean()
        close_to(values, smallest(X, C, b, A))


@pytest.mark.parametrize("n, d", [(6, 2), (3, 1), (3, 5), (5, 3)])
@pytest.mark.parametrize("known", [True, False])
def test_reflection_has_the_same_conditional_mean(n, d, known):
    X, C = data(n, d, 8), spd(d, 2) if known else None
    f, b, A = polynomial(d, 3)
    L = None if C is None else np.linalg.cholesky(C)
    close_to(cal._reflection(f, np.broadcast_to(X, (40_000, n, d)), L, np.random.default_rng(43), 3), smallest(X, C, b, A))
    F = Recorder(f)
    v = cal.Calibration(X, shape=C).variance(F, "reflection", quadratic=True, pairs=4, seed=1)
    P = np.array(F.points[:-2])
    assert v.evaluations - 2 == len(P) == 8 and v.variance >= 0
    np.testing.assert_allclose(P[:4] + P[4:], np.broadcast_to(2 * X.mean(0), (4, d)), atol=1e-12)
    assert cal.Calibration(X, shape=C).variance(one(f), "reflection", quadratic=True).evaluations == 4 * n + 2      # 2n pairs
    with pytest.raises(ec.InputError, match="pairs"):
        cal.Calibration(X, shape=C).variance(one(f), "reflection", quadratic=True, pairs=1)


def test_rule_4_the_degree_is_declared_never_certified():
    c = cal.Calibration(data(), shape=np.eye(2))
    for method in ("interpolation", "simplex", "reflection"):
        with pytest.raises(ec.InputError, match="quadratic=True") as e:
            c.variance(one(square), method)
        assert "cannot be established from values of F" in str(e.value) and '"blocks"' in str(e.value)
        g = c.variance(one(square), method, quadratic=True, seed=1).guarantee
        assert "polynomial of degree at most 2" in g and "declared" in g
    with pytest.raises(ec.InputError, match="shape="):
        cal.Calibration(data()).variance(one(square), "simplex", quadratic=True)
    # the warning is needed: on a function that is not quadratic, the interpolation is far from the variance
    f = lambda x: 10 * np.log10(2 + (x**2).sum(-1))
    X = sample(np.zeros(2), np.eye(2), 6, np.random.default_rng(44), 20_000)
    bias = cal._interpolation(f, X, np.eye(2), 2).mean() / truth(f, np.zeros(2), np.eye(2)) - 1
    assert bias == pytest.approx(1.24, abs=0.05)


def test_the_running_example():
    # F = |x|², sigma = 1, |q|² = 1/2, n = 6: Γ = 2, variance 6, fitted distribution 8.13, corrected 6
    X = sample(Q, np.eye(2), 6, np.random.default_rng(45))
    m, v = X.mean(1), ((X - X.mean(1, keepdims=True))**2).sum((1, 2)) / 10
    first_order, curvature = 4 * v * (m**2).sum(1), 4 * v**2                    # under N(m, vI)
    fitted, U = first_order + curvature, cal._interpolation(square, X, np.eye(2), 2)
    np.testing.assert_allclose(U, first_order + 5 / 9 * curvature, rtol=1e-9)
    assert truth(square, Q, np.eye(2)) == pytest.approx(6.0)
    close_to(first_order, 10 / 3)
    close_to(fitted, 8 + 2 / 15)
    close_to(U, 6.0)
    close_to((U / 6 - 1)**2, 811 / 1215)
    close_to((s2(square(X)) / 6 - 1)**2, 58 / 45)
    close_to((fitted / 6 - 1)**2, 1.3354320987654321)


# --- choosing before measuring ------------------------------------------------------------------------------------------
def risks(p):
    return {(r.covariance, r.method): r for r in p.rows}


def test_plan_gives_the_exact_risks():
    r = risks(cal.plan(6, 2, ratio=0.5, budget=14))
    F = Fraction
    for key, value in {("known", "direct"): F(58, 45), ("known", "interpolation"): F(811, 1215), ("known", "simplex"): F(811, 1215),
                       ("known", "pair"): F(58, 45) - F(1, 50) * F(17, 9), ("known", "triplet"): F(2386, 2025),
                       ("known", "blocks"): (F(58, 45) + F(811, 1215)) / 2, ("free", "direct"): F(58, 45),
                       ("free", "interpolation"): F(2246, 2835), ("free", "blocks"): F(590, 567),
                       ("free", "triplet"): F(2386, 2025)}.items():
        assert r[key].risk == pytest.approx(float(value), rel=1e-12), key
    # reflection, N = 6: 811/540 + (487/45)/6 + (224/135)/5, over (3/2)²
    assert r["known", "reflection"].risk == pytest.approx(float((F(811, 540) + F(487, 270) + F(224, 675)) / F(9, 4)))
    assert r["known", "reflection"].settings == {"pairs": 6} and ("free", "reflection") not in r
    assert ("free", "pair") not in r and ("free", "simplex") not in r
    r = risks(cal.plan(6, 10, ratio=0.5, budget=22))
    for key, value in {("free", "direct"): F(26, 45), ("known", "simplex"): F(5491, 43875), ("free", "interpolation"): F(1322, 4725),
                       ("free", "triplet"): F(1726, 3375)}.items():
        assert r[key].risk == pytest.approx(float(value), rel=1e-12), key
    assert r["free", "blocks"].settings == {"blocks": 2} and ("known", "interpolation") not in r      # 67 evaluations
    assert risks(cal.plan(6, 10, ratio=0.5))["free", "blocks"].risk == pytest.approx(2026 / 4725)


@pytest.mark.parametrize("n, d, ratio", [(6, 2, 0.5), (5, 3, 2.0)])
def test_the_risks_of_plan_are_those_of_a_simulation(n, d, ratio):
    # F = |x|²: V = 2d, G = 4|q|², in units of sigma⁴
    q = np.zeros(d)
    q[0] = np.sqrt(ratio * d / 2)
    rng = np.random.default_rng(51)
    X, I = sample(q, np.eye(d), n, rng, 50_000), np.eye(d)
    y, theta = square(X), 2 * d * (1 + ratio)
    r = risks(cal.plan(n, d, ratio=ratio, budget=3 * n + 1))
    N = r["known", "reflection"].settings["pairs"]
    values = {("known", "direct"): s2(y), ("known", "pair"): cal._pair(square, X, y, I, rng)[0],
              ("known", "triplet"): cal._triplet(square, X, y)[0],
              ("known", "blocks"): cal._blocks(square, X, y, I, rng, 2).mean(-1),
              ("free", "blocks"): cal._blocks(square, X, y, None, rng, 2).mean(-1),
              ("known", "interpolation"): cal._interpolation(square, X, I, d),
              ("free", "interpolation"): cal._interpolation(square, X, None, min(d, n - 1)),
              ("known", "simplex"): cal._simplex(square, X, I, rng),
              ("known", "reflection"): cal._reflection(square, X, I, rng, N)}
    for key, value in values.items():
        close_to(value / theta, 1.0)
        close_to((value / theta - 1)**2, r[key].risk)


def test_plan_counts_as_options_and_as_variance_do():
    X = data(5, 3)
    f = polynomial(3, 5)[0]
    for shape, name in ((np.eye(3), "known"), (None, "free")):
        c = cal.Calibration(X, shape=shape)
        rows = {m.method: m for m in c.options(budget=25).rows}
        for r in cal.plan(5, 3, ratio=1.0, budget=25).rows:
            if r.covariance == name:
                assert (r.evaluations, r.settings) == (rows[r.method].evaluations, rows[r.method].settings), r.method
                assert c.variance(one(f), r.method, quadratic=True, **r.settings).evaluations == r.evaluations <= 25


def test_plan_refuses_and_prints():
    text = str(cal.plan(6, 2, ratio=0.5, budget=13))
    assert "one measurement" in text and "quadratic" in text and "114 %" in text and "82 %" in text
    for bad in ({"ratio": -1.0}, {"ratio": np.inf}, {"ratio": 0.5, "budget": 0}, {"ratio": None}):
        with pytest.raises(ec.InputError):
            cal.plan(6, 2, **bad)
    with pytest.raises(ec.InputError, match="n must"):
        cal.plan(1, 2, ratio=1.0)
    assert [r.method for r in cal.plan(2, 2, ratio=1.0).rows] == ["direct", "direct"]
    assert cal.plan(6, 2, ratio=0.5, budget=1).rows == ()
    assert "pair" not in {r.method for r in cal.plan(6, 1, ratio=0.5).rows}


# --- a quadratic control: a polynomial that need not be F ---------------------------------------------------------------
def curved_slope(x):
    return np.stack([1.3 * np.cos(1.3 * x[..., 0]) + 0.3 * x[..., 1], 0.4 * np.exp(0.4 * x[..., 1]) + 0.3 * x[..., 0]], -1)


def decibels(x):
    return 10 * np.log10(2 + (x**2).sum(-1))


def silent(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.CalibrationWarning)
        return f(*args, **kwargs)


@pytest.mark.parametrize("n, d", [(6, 2), (3, 1), (3, 4), (5, 3)])
def test_a_quadratic_function_leaves_nothing_to_the_draws(n, d):
    X, C = data(n, d, 9), spd(d, 3)
    f, b, A = polynomial(d, 4)
    v = cal.Calibration(X, shape=C).variance(one(f), "control", seed=1)
    assert v.variance == pytest.approx(smallest(X, C, b, A), rel=1e-9) and v.coefficient == pytest.approx(1.0, abs=1e-6)
    assert v.evaluations == (d + 1) * (d + 2) // 2 + (4 + 2) * n + 1
    slope = lambda x: b + A @ x
    for shape in (None, C):                             # with a known shape too, it is the estimate of the free covariance
        w = cal.Calibration(X, shape=shape).variance(one(f), "gradient", gradient=slope, gradient_cost=1.5, seed=1)
        assert w.variance == pytest.approx(smallest(X, None, b, A), rel=1e-9) and w.coefficient is None
        assert w.evaluations == (min(d, n - 1) + 1) * 2.5 + 6 * n + 1
        assert w.residual_ratio < 1e-12 or np.isnan(w.residual_ratio)


@pytest.mark.parametrize("seed, inside", [(4, True), (29, False)])
def test_control_is_the_formula(seed, inside):
    # the polynomial by least squares on its own points, the coefficient on the pilot blocks, then the other blocks
    X = data(5, 2, 10)
    n, L = 5, np.linalg.cholesky(C2)
    F = Recorder(decibels)
    v = silent(cal.Calibration(X, shape=C2).variance, F, "control", blocks=2, pilot=3, seed=seed)
    P = np.array(F.points[:-1])
    assert len(P) == v.evaluations - 1 == 5 + 6 + 15 + 10 and np.array_equal(P[:5], X)
    design = lambda x: np.c_[np.ones(len(x)), x, x[:, 0]**2, x[:, 0] * x[:, 1], x[:, 1]**2]
    k = np.linalg.solve(design(P[5:11]), decibels(P[5:11]))
    b, A = k[1:3], np.array([[2 * k[3], k[4]], [k[4], 2 * k[5]]])
    blocks = [P[i:i + n] for i in range(11, 36, n)]
    Wf = np.array([s2(decibels(B)) for B in blocks + [X]])
    Wq = np.array([s2(design(B) @ k) for B in blocks + [X]])
    c = np.cov(Wf[:3], Wq[:3])
    g = min(max(c[0, 1] / c[1, 1], 0), 1)
    assert v.coefficient == pytest.approx(g, rel=1e-8) and (0 < c[0, 1] / c[1, 1] < 1) == inside
    assert v.variance == pytest.approx(g * smallest(X, C2, b, A) + np.mean(Wf[3:] - g * Wq[3:]), rel=1e-9)
    # the ratio: each block of the pilot is judged with the mean and the coefficient of the others
    left, alone = [], []
    for j in range(3):
        a, b = np.delete(Wf[:3], j), np.delete(Wq[:3], j)
        g = min(max((a[1] - a[0]) / (b[1] - b[0]), 0), 1)
        alone.append(Wf[j] - a.mean())
        left.append(alone[-1] - g * (Wq[j] - b.mean()))
    assert v.residual_ratio == pytest.approx(np.sum(np.square(left)) / np.sum(np.square(alone)), rel=1e-6)
    np.testing.assert_allclose(v.outputs, decibels(X))


@pytest.mark.parametrize("n, d", [(5, 2), (4, 6)])
def test_gradient_is_the_formula(n, d):
    X = data(n, d, 11)
    f = lambda x: np.sin(x).sum(-1) + 0.3 * x[..., 0] * x[..., 1]
    slope = lambda x: np.cos(x) + 0.3 * np.r_[x[1], x[0], np.zeros(d - 2)]
    F, G = Recorder(f), []
    v = silent(cal.Calibration(X).variance, F, "gradient", gradient=lambda x: G.append(x.copy()) or slope(x), gradient_cost=2,
               blocks=2, pilot=3, seed=3)
    r, P = min(d, n - 1), np.array(F.points[:-1])
    assert len(G) == r + 1 and len(P) == 6 * n and v.evaluations == 3 * (r + 1) + 6 * n + 1
    m, S = X.mean(0), (X - X.mean(0)).T @ (X - X.mean(0))
    h = np.sqrt(np.trace(S) / r)
    np.testing.assert_allclose(G[0], m)
    B = (np.array(G[1:]) - m) / h
    np.testing.assert_allclose(B @ B.T, np.eye(r), atol=1e-12)
    np.testing.assert_allclose(B.T @ B @ S, S, atol=1e-10)                      # the directions that the measurements span
    a, K = B @ slope(m), np.array([[B[i] @ (slope(m + h * B[j]) - slope(m)) / h for j in range(r)] for i in range(r)])
    b, A = B.T @ a, B.T @ (K + K.T) @ B / 2
    q = lambda x: (x - m) @ b + np.einsum("ki,ij,kj->k", x - m, A, x - m) / 2
    blocks = [P[i:i + n] for i in range(n, 6 * n, n)] + [X]
    Wf, Wr = np.array([s2(f(Y)) for Y in blocks]), np.array([s2(f(Y)) - s2(q(Y)) for Y in blocks])
    assert v.variance == pytest.approx(smallest(X, None, b - A @ m, A) + Wr[3:].mean(), rel=1e-9)
    assert v.residual_ratio == pytest.approx(np.var(Wr[:3]) / np.var(Wf[:3]), rel=1e-6)


def test_the_directions_do_not_depend_on_more_than_the_covariance():
    # a rotation of the measurements that keeps their mean and covariance gives the same points to the gradient
    X = data(5, 3, 12)
    Y = cal._draw(X, None, np.random.default_rng(1))
    points = []
    for Z in (X, Y):
        silent(cal.Calibration(Z).variance, one(lambda x: np.sin(x).sum(-1)), "gradient",
               gradient=lambda x: points.append(x.copy()) or np.cos(x), gradient_cost=1, seed=1)
    np.testing.assert_allclose(points[:4], points[4:], atol=1e-10)


@pytest.mark.parametrize("f, slope", [(curved, curved_slope), (decibels, lambda x: 8.685889638 * x / (2 + (x**2).sum(-1, keepdims=True)))])
def test_the_controls_have_the_true_variance_as_mean(f, slope):
    rng = np.random.default_rng(61)
    for C in (np.eye(2), C2):
        X, L, theta = sample(Q, C, 6, rng, 20_000), np.linalg.cholesky(C), truth(f, Q, C)
        y = f(X)
        close_to(cal._control(f, X, y, L, rng, 1, 4)[0], theta)
        close_to(cal._gradient(f, slope, X, y, rng, 2, 2, 2)[0], theta)
    # a wrong gradient costs precision, not the mean
    wrong = cal._gradient(f, lambda x: 2.5 * slope(x), X, y, rng, 2, 1, 2)[0]
    close_to(wrong, theta)
    assert wrong.std() > 1.5 * cal._gradient(f, slope, X, y, rng, 2, 1, 2)[0].std()


def test_rule_3_the_pilot_says_when_the_gradient_does_not_help():
    # at this amplitude the gradient has a larger risk than the direct variance, and the pilot says so two times out of three
    rng = np.random.default_rng(62)
    X = sample(Q, np.eye(2), 6, rng, 50_000)
    y, theta = curved(X), truth(curved, Q, np.eye(2))
    value, ratio = cal._gradient(curved, curved_slope, X, y, rng, 2, 1, 4)
    direct = ((s2(y) - theta)**2).mean()
    assert 1.05 < ((value - theta)**2).mean() / direct < 1.25
    # the gradient is taken on one side of the mean: on the mirror image of the same problem the risk is another one
    mirror = cal._gradient(lambda x: curved(-x), lambda x: -curved_slope(-x), -X, y, rng, 2, 1, 4)[0]
    close_to(mirror, theta)
    assert 1.35 < ((mirror - theta)**2).mean() / direct < 1.65
    assert 0.6 < (ratio > 2 / 7).mean() < 0.75          # 6 + 36 evaluations: the cost of 7 blocks, of which 2 are averaged
    # and at a small amplitude, where F is nearly quadratic, it is right to be silent
    X = Q + 0.05 * (X - Q)
    value, ratio = cal._gradient(curved, curved_slope, X, curved(X), rng, 2, 1, 4)
    assert (ratio < 2 / 7).mean() > 0.95


def test_rule_3_the_warning_and_the_note():
    X = data(6, 2, 13)
    c = cal.Calibration(X)
    with pytest.warns(ec.CalibrationWarning, match='"blocks"') as w:
        v = c.variance(one(curved), "gradient", gradient=curved_slope, gradient_cost=1, seed=1)
    assert w[0].filename == __file__ and v.residual_ratio > 2 / 7
    small = cal.Calibration(Q + 0.02 * X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert small.variance(one(curved), "gradient", gradient=curved_slope, gradient_cost=1, seed=1).residual_ratio < 0.1
        # an affine function: the blocks do not vary, there is nothing to compare
        v = c.variance(one(affine), "gradient", gradient=lambda x: np.array([2.0, -1.0]), gradient_cost=0, seed=1)
    assert np.isnan(v.residual_ratio) and v.variance == pytest.approx(s2(affine(X)))
    for pilot in (0, 1, 2):
        for method, k in (("gradient", {"gradient": curved_slope, "gradient_cost": 1}), ("control", {})):
            if pilot == 2 and method == "gradient":
                continue
            with pytest.raises(ec.InputError, match="pilot must be an integer, at least " + ("2" if k else "3")):
                cal.Calibration(X, shape=np.eye(2)).variance(one(curved), method, pilot=pilot, **k)
    row = {r.method: r for r in c.options(gradient_cost=1).rows}["gradient"]
    assert row.available and "residual_ratio" in row.note
    row = {r.method: r for r in c.options().rows}["gradient"]
    assert not row.available and "gradient_cost=" in row.note
    with pytest.raises(ec.InputError, match="gradient="):
        c.variance(one(curved), "gradient", gradient_cost=1)
    for bad in (None, -1, np.nan, "a"):
        with pytest.raises(ec.InputError, match="gradient_cost"):
            c.variance(one(curved), "gradient", gradient=curved_slope, gradient_cost=bad)


def test_rule_2_the_pilot_does_not_see_the_measured_outputs():
    c = cal.Calibration(data(6, 2, 14), shape=np.eye(2))
    y = decibels(c.X)
    other = np.r_[3 * y[-2::-1], y[-1]]                 # the last output is checked
    a, b = (silent(c.variance, one(decibels), "control", outputs=o, seed=5) for o in (y, other))
    assert a.coefficient == b.coefficient and a.residual_ratio == b.residual_ratio and a.variance != b.variance
    assert a.evaluations == b.evaluations == 6 + 5 * 6 + 1
    a, b = (silent(c.variance, one(curved), "gradient", gradient=curved_slope, gradient_cost=1, outputs=o, seed=5)
            for o in (curved(c.X), np.r_[other[:-1], curved(c.X[-1])]))
    assert a.residual_ratio == b.residual_ratio and a.variance != b.variance


def test_rule_5_a_negative_estimate_is_returned_as_it_is():
    found = 0
    for seed in range(60):
        c = cal.Calibration(np.random.default_rng(seed).standard_normal((4, 2)) * 1.5)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            v = c.variance(one(curved), "gradient", gradient=curved_slope, gradient_cost=1, seed=seed)
        negative = [m for m in w if "negative" in str(m.message)]
        assert len(negative) == (v.variance < 0)
        found += len(negative)
        assert all(m.category is ec.CalibrationWarning and "bias" in str(m.message)
                   and "not because of this value" in str(m.message) for m in negative)
    assert found >= 3


def test_the_costs_of_the_controls_and_the_budget():
    c = cal.Calibration(data(5, 3, 15), shape=np.eye(3))
    f, b, A = polynomial(3, 6)
    for budget in (None, 60, 95):
        for r in c.options(budget=budget, gradient_cost=1.5).rows[-2:]:
            k = {"gradient": lambda x: b + A @ x, "gradient_cost": 1.5} if r.method == "gradient" else {}
            assert r.available and r.settings.keys() == {"blocks", "pilot"}
            v = c.variance(one(f), r.method, **k, **r.settings)
            assert v.evaluations == r.evaluations and (budget is None or budget - 5 < r.evaluations <= budget)
    assert not any(r.available for r in c.options(budget=30, gradient_cost=1).rows[-2:])
    with pytest.raises(ec.InputError, match="gradient_cost"):
        c.options(gradient_cost=-1)
    assert "gradient" not in {r.method for r in cal.plan(5, 3, ratio=1.0).rows}


def test_the_controls_with_several_outputs_with_numbers_and_vectorized():
    X = data(6, 2, 16)
    c = cal.Calibration(X, shape=C2)
    F, G = lambda x: np.array([curved(x), decibels(x)]), lambda x: np.array([curved_slope(x), 8.685889638 * x / (2 + x @ x)])
    k = {"gradient": G, "gradient_cost": 1, "seed": 4}
    v, w = silent(c.variance, F, "gradient", **k), silent(c.variance, F, "control", seed=4)
    for i, f in enumerate((curved, decibels)):
        a = silent(c.variance, one(f), "gradient", gradient=lambda x: G(x)[i], gradient_cost=1, seed=4)
        b = silent(c.variance, one(f), "control", seed=4)
        assert v.variance[i] == pytest.approx(a.variance, rel=1e-10) and v.residual_ratio[i] == pytest.approx(a.residual_ratio)
        assert w.variance[i] == pytest.approx(b.variance, rel=1e-10) and w.coefficient[i] == pytest.approx(b.coefficient)
    many = lambda x: np.array([curved(x.T), decibels(x.T)])
    slopes = lambda x: np.array([curved_slope(x.T).T, 8.685889638 * x / (2 + (x**2).sum(0))])
    u = silent(c.variance, many, "gradient", gradient=slopes, gradient_cost=1, seed=4, vectorized=True)
    np.testing.assert_allclose(u.variance, v.variance, rtol=1e-10)
    line = cal.Calibration(X[:, 0])
    a = silent(line.variance, np.sin, "gradient", gradient=np.cos, gradient_cost=1, seed=2)
    b = silent(line.variance, np.sin, "gradient", gradient=np.cos, gradient_cost=1, seed=2, vectorized=True)
    column = silent(cal.Calibration(X[:, :1]).variance, lambda x: np.sin(x[0]), "gradient", gradient=np.cos, gradient_cost=1, seed=2)
    assert a.variance == pytest.approx(b.variance) and a.variance == pytest.approx(column.variance) and a.evaluations == 4 + 36 + 1
    with pytest.raises(ec.InputError, match="gradient must return"):
        c.variance(one(curved), "gradient", gradient=lambda x: 1.0, gradient_cost=1)
    with pytest.raises(ec.NonFiniteError, match="gradient is not finite"):
        c.variance(one(curved), "gradient", gradient=lambda x: x * np.nan, gradient_cost=1)


def test_equal_measurements_leave_nothing_to_control():
    c = cal.Calibration(np.ones((4, 2)), shape=np.eye(2))
    for method, k in (("control", {}), ("gradient", {"gradient": curved_slope, "gradient_cost": 1})):
        with pytest.raises(ec.InputError, match="all equal"):
            c.variance(one(curved), method, **k)
    assert silent(c.variance, one(curved), "blocks", seed=1).variance == 0.0


def test_the_guarantees_of_the_controls():
    c = cal.Calibration(data(), shape=np.eye(2))
    v = silent(c.variance, one(curved), "control", seed=1)
    w = silent(c.variance, one(curved), "gradient", gradient=curved_slope, gradient_cost=1, seed=1)
    assert "finite fourth moment" in v.guarantee and "if F has a finite fourth moment and the gradient given, " in w.guarantee
    # the gradient is taken far from the measurements along an axis with small errors: its moments there are not those of a measurement
    assert "even wrong, is at most a power of 1 + |x| (not checked)" in w.guarantee
    assert all("normal measurements with the same distribution, " in g for g in (v.guarantee, w.guarantee))
    # "gradient" does not use the shape: its pilot cannot say whether "blocks", which uses it, would be better
    assert "shape is not used" in w.guarantee
    free = silent(cal.Calibration(data()).variance, one(curved), "gradient", gradient=curved_slope, gradient_cost=1, seed=1)
    assert "shape is not used" not in free.guarantee and free.variance == w.variance
    for g in (v.guarantee, w.guarantee):
        assert "normal" in g and 'only "direct" keeps its guarantee' in g and "not checked" in g
        assert "may be above" in g                      # no smaller risk is promised


# --- traps of use -------------------------------------------------------------------------------------------------------
EVERY = [("direct", {}), ("pair", {}), ("triplet", {}), ("blocks", {"blocks": 2}), ("interpolation", {"quadratic": True}),
         ("simplex", {"quadratic": True}), ("reflection", {"quadratic": True}), ("control", {}),
         ("gradient", {"gradient": lambda x: 2 * x, "gradient_cost": 0})]


@pytest.mark.parametrize("method, k", EVERY)
def test_a_function_with_a_noise_of_its_own_gives_a_warning(method, k):
    c = cal.Calibration(data(6, 2, 17), shape=np.eye(2))
    rng = np.random.default_rng(4)                      # one point misses about 1 noise in 70: this seed is not one of them
    noisy = lambda x: square(x) + rng.standard_normal()
    told = "quadratic=True" if "quadratic" in k else "two different values at the same point"
    with pytest.warns(ec.CalibrationWarning, match=told) as w:
        v = c.variance(noisy, method, seed=1, **k)
    text, = [str(m.message) for m in w if told in str(m.message)]
    assert re.search(r"[0-9.e+]+ % of the standard deviation", text) and "random" in text and "tolerance of a solver" in text
    assert np.isfinite(v.variance)
    # a noise ten thousand times smaller than the dispersion of F is not reported
    tiny = lambda x: square(x) + 1e-4 * rng.standard_normal()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        v = c.variance(tiny, method, seed=1, **k)
    assert not any(told in str(m.message) for m in w)
    assert v.variance == pytest.approx(silent(c.variance, one(square), method, seed=1, **k).variance, rel=0.02)


def test_the_points_that_are_evaluated_again():
    # one point below 100 evaluations, five from there on, in another order; counted, and in options and plan too
    X = data(6, 2, 22)
    c = cal.Calibration(X, shape=np.eye(2))
    for m, again in ((15, 1), (16, 5)):
        F = Recorder(square)
        v = silent(c.variance, F, "blocks", blocks=m, seed=1)
        assert v.evaluations == len(F.points) == 6 * (m + 1) + again
        assert np.array_equal(F.points[-again:], X[::-1][:again])
    for budget, blocks in ((97, 15), (103, 15), (106, 15), (107, 16)):
        for row in ({r.method: r for r in c.options(budget=budget).rows}["blocks"], risks(cal.plan(6, 2, ratio=1, budget=budget))["known", "blocks"]):
            assert row.settings == {"blocks": blocks} and row.evaluations == 6 * (blocks + 1) + (1 if blocks == 15 else 5) <= budget
    # a noise drawn again from the same seed at each call: seen since the points come in another order
    with pytest.warns(ec.CalibrationWarning, match="two different values"):
        c.variance(lambda x: (x**2).sum(0) + np.random.default_rng(0).standard_normal(x.shape[1]), vectorized=True)


def test_the_other_forms_of_a_noisy_or_wrong_function():
    c = cal.Calibration(data(6, 2, 18))
    y = square(c.X)
    simulator = ec.limits.RandomFunction(lambda x, rng: rng.standard_normal(), estimand="mean")
    with pytest.raises(ec.InputError, match="RandomFunction"):
        c.variance(simulator)
    # outputs given in another order than the rows
    with pytest.warns(ec.CalibrationWarning, match="outputs="):
        c.variance(one(square), "triplet", outputs=y[::-1], seed=1)
    F = Recorder(square)
    assert quiet(c.variance, F, outputs=y).evaluations == len(F.points) == 1        # the check
    bits = iter([1.0] * 6 + [1.0 + 4e-16])
    with warnings.catch_warnings(record=True) as w:                         # rounding errors are not a noise
        warnings.simplefilter("always")
        c.variance(lambda x: next(bits))
    assert len(w) == 1 and "same value" in str(w[0].message)
    rng = np.random.default_rng(5)
    many = lambda x: np.array([square(x), square(x) + rng.standard_normal()])
    with pytest.warns(ec.CalibrationWarning, match="two different values"):
        c.variance(many)


def test_a_zero_variance_with_a_zero_standard_error():
    # the values differ, and their squares underflow: 0 ± 0 is not a proof either
    with pytest.warns(ec.CalibrationWarning, match="not a proof"):
        v = cal.Calibration(data(6, 2, 23)).variance(lambda x: 1e-200 * x[0])
    assert v.variance == 0.0 == v.stderr["variance"]


@pytest.mark.parametrize("method, k", EVERY)
def test_equal_values_are_not_a_proof_of_a_zero_variance(method, k):
    c = cal.Calibration(data(6, 2, 19), shape=np.eye(2))
    k = k | ({"gradient": lambda x: 0 * x} if method == "gradient" else {})
    with pytest.warns(ec.CalibrationWarning, match="same value at the") as w:
        v = c.variance(lambda x: float(x[0] > 50), method, seed=1, **k)
    assert len(w) == 1 and v.variance == 0.0 == v.std and "not a proof" in str(w[0].message)


def test_equal_values_of_one_output_or_of_given_outputs():
    c = cal.Calibration(data(6, 2, 20))
    with pytest.warns(ec.CalibrationWarning, match="1 of the 2 outputs"):
        c.variance(lambda x: np.array([x[0], 3.0]))
    with pytest.warns(ec.CalibrationWarning, match="same value"):
        c.variance(None, outputs=np.ones(6))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.variance(one(square))


def test_the_standard_deviation_and_the_standard_error():
    X = data(7, 2, 21)
    c = cal.Calibration(X, shape=np.eye(2))
    v = c.variance(lambda x: np.array([square(x), curved(x)]))
    y = np.stack([square(X), curved(X)])
    left = np.stack([np.var(np.delete(y, i, 1), axis=1, ddof=1) for i in range(7)])
    np.testing.assert_allclose(v.stderr["variance"], np.sqrt(6 / 7 * ((left - left.mean(0))**2).sum(0)), rtol=1e-12)
    np.testing.assert_allclose(v.std, np.sqrt(v.variance), rtol=1e-15)
    np.testing.assert_allclose(v.stderr["std"], v.stderr["variance"] / (2 * v.std), rtol=1e-12)
    assert sorted(v.stderr) == ["std", "variance"] and pickle.loads(pickle.dumps(v)).stderr["std"].shape == (2,)
    v = c.variance(one(square), "triplet", seed=1)
    assert v.std == v.variance**0.5 and v.stderr is None
    assert np.isnan(cal.Calibration(X[:2]).variance(one(square)).stderr["std"])
    found = 0
    for seed in range(60):
        c = cal.Calibration(np.random.default_rng(seed).standard_normal((4, 2)) * 1.5)
        v = silent(c.variance, one(curved), "gradient", gradient=curved_slope, gradient_cost=1, seed=seed)
        assert np.isnan(v.std) == (v.variance < 0)
        found += v.variance < 0
    assert found
    assert f"too small on average): {c.variance(one(square)).std:.6g}" in str(c.variance(one(square)))


def quiet(f, *args, **kwargs):
    """The result of f, which must give no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return f(*args, **kwargs)


def test_a_shape_computed_from_the_same_measurements():
    X = data(6, 4, 31) * np.array([1e-6, 1.0, 1e5, 3.0]) + np.array([1.0, 1e3, 0.0, 0.0])
    for C in (np.cov(X.T), np.cov(X.T, ddof=0), 7 * np.cov(X.T).round(18)):
        with pytest.warns(ec.CalibrationWarning, match="C must not be computed from these measurements"):
            cal.Calibration(X, shape=C)
    with pytest.warns(ec.CalibrationWarning, match="must not be computed"):
        cal.Calibration(data(5, 2, 32), shape=np.cov(data(5, 2, 32).T))
    # silent: the covariance of other measurements, a nearby matrix, dimension 1, and measurements in a cross, whose covariance happens to be 2/3·I
    S = np.cov(X.T)
    S[0, 1] = S[1, 0] = S[0, 1] * 1.001
    quiet(cal.Calibration, X, shape=np.cov((data(9, 4, 33) * np.array([1e-6, 1.0, 1e5, 3.0])).T))
    quiet(cal.Calibration, X, shape=S)
    quiet(cal.Calibration, X, shape=np.cov((X * [1, 2, 1, 1]).T))        # the same correlations, other sizes
    quiet(cal.Calibration, X[:, 1], shape=np.var(X[:, 1]))
    quiet(cal.Calibration, np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]]), shape=np.eye(2))


def cubic(x):
    return square(x) + 0.4 * (x[..., 0]**3 + x[..., 1]**3)


@pytest.mark.parametrize("method, more", [("interpolation", 1), ("simplex", 2), ("reflection", 2)])
def test_a_function_that_is_not_quadratic_though_declared(method, more):
    X = data(6, 2, 34)
    for shape in (np.eye(2), None) if method != "simplex" else (np.eye(2),):
        c = cal.Calibration(X, shape=shape)
        F = Recorder(cubic)
        with pytest.warns(ec.CalibrationWarning, match="quadratic=True") as w:
            v = c.variance(F, method, quadratic=True, seed=1)
        assert len(w) == 1 and "% of the standard deviation" in str(w[0].message) and "blocks" in str(w[0].message)
        cost = {"interpolation": 6, "simplex": 4, "reflection": 24}[method]
        assert v.evaluations == len(F.points) == cost + more == {r.method: r for r in c.options().rows}[method].evaluations
        # the value is that of the estimator, without the check
        L, rng, f = c._L, cal._draws(1), cubic
        assert v.variance == pytest.approx({"interpolation": lambda: cal._interpolation(f, X, L, 2), "simplex": lambda: cal._simplex(f, X, L, rng),
                                            "reflection": lambda: cal._reflection(f, X, L, rng, 12)}[method](), rel=1e-12)
        if method == "interpolation":
            assert any(np.array_equal(F.points[-1], x) for x in X)      # one of the measurements


@pytest.mark.parametrize("method", ["interpolation", "simplex", "reflection"])
def test_the_check_of_the_degree_is_silent_for_a_polynomial_of_degree_2(method):
    rng = np.random.default_rng(35)
    for n, d, size, offset in ((6, 2, 1.0, 0.0), (6, 2, 1e-4, 1e6), (3, 5, 1.0, 0.0), (40, 13, 1.0, 1.0), (3, 1, 10.0, 0.0)):
        H, b = rng.standard_normal((d, d)), rng.standard_normal(d)
        F = lambda x: offset + b @ x + x @ H @ x / size
        X = size * rng.standard_normal((n, d))
        for shape in (np.eye(d) + 0.5, None) if method != "simplex" else (np.eye(d) + 0.5,):
            quiet(cal.Calibration(X, shape=shape).variance, F, method, quadratic=True, seed=2)
    for seed in range(20):                              # a dispersion of a few rounding errors of F
        quiet(cal.Calibration(data(6, 2, seed), shape=np.eye(2)).variance, lambda x: 1.0 + 1e-14 * (x[0] + x[1]), method, quadratic=True, seed=seed)
    X = data(5, 2, 36)
    quiet(cal.Calibration(X, shape=np.eye(2)).variance, lambda x: np.array([x[0]**2, x[0] * x[1] + 3]), method, quadratic=True, vectorized=True)
    if method != "simplex":
        quiet(cal.Calibration(X[:, 0]).variance, lambda x: x**2, method, quadratic=True)


def test_the_check_of_the_degree_with_several_outputs():
    c = cal.Calibration(data(6, 2, 34))
    with pytest.warns(ec.CalibrationWarning, match="quadratic=True"):
        c.variance(lambda x: np.array([square(x), cubic(x)]), "interpolation", quadratic=True)


def test_known_outputs_check_the_degree():
    X = data(6, 2, 37)
    c = cal.Calibration(X)
    F = Recorder(square)
    v = quiet(c.variance, F, "interpolation", quadratic=True, outputs=square(X))
    assert v.evaluations == len(F.points) == 6 and np.array_equal(v.outputs, square(X))
    assert v.variance == quiet(c.variance, one(square), "interpolation", quadratic=True).variance
    # one wrong value out of six is seen, wherever it is
    for i in range(6):
        with pytest.warns(ec.CalibrationWarning, match="outputs="):
            c.variance(one(square), "interpolation", quadratic=True, outputs=square(X) + np.eye(6)[i])
    for method in ("simplex", "reflection"):
        with pytest.raises(ec.InputError, match="outputs= is not used"):
            cal.Calibration(X, shape=np.eye(2)).variance(one(square), method, quadratic=True, outputs=square(X))


def test_no_function_is_needed_for_known_outputs():
    X = data(6, 2, 38)
    c = cal.Calibration(X)
    v = c.variance(None, outputs=square(X))
    assert v.evaluations == 0 and v.variance == c.variance(one(square)).variance
    for k in ({}, {"method": "triplet", "outputs": square(X)}):
        with pytest.raises(ec.InputError, match="callable"):
            c.variance(None, **k)


@pytest.mark.parametrize("n, size", [(6, (1e-9, 1e6)), (6, (1e12, 1e-3)), (400, (1e-9, 3e4))])
def test_the_units_of_the_coordinates_do_not_matter(n, size):
    Z, size = data(n, 2, 41), np.array(size)
    F = lambda z: z[0]**2 + z[1]**2 + z[0] + 0.5 * z[0] * z[1]
    small, large = cal.Calibration(Z), cal.Calibration(Z * size)
    for method, k in (("interpolation", {"quadratic": True}), ("reflection", {"quadratic": True}), ("triplet", {}), ("blocks", {"blocks": 2})):
        a = small.variance(F, method, seed=1, **k)
        b = large.variance(lambda x: F(x / size), method, seed=1, **k)
        assert a.variance == pytest.approx(b.variance, rel=1e-9) and a.evaluations == b.evaluations, method
    g = lambda z: np.array([2 * z[0] + 1 + 0.5 * z[1], 2 * z[1] + 0.5 * z[0]])
    b = large.variance(lambda x: F(x / size), "gradient", gradient=lambda x: g(x / size) / size, gradient_cost=1, seed=1)
    assert b.variance == pytest.approx(small.variance(F, "interpolation", quadratic=True).variance, rel=1e-6) and b.evaluations == 6 + 6 * n + (5 if n > 6 else 1)
    assert [r.evaluations for r in small.options().rows] == [r.evaluations for r in large.options().rows]


@pytest.mark.parametrize("n, d", [(3, 5), (4, 4), (6, 20), (6, 2)])
def test_the_rank_and_the_counts_announced(n, d):
    # a mean that is large compared with the errors: the rounding of the residuals adds no direction
    r = min(d, n - 1)
    slope = lambda x: 2 * (x - 1e4)
    for offset in (0.0, 100.0, 1e6):
        c = cal.Calibration(offset + data(n, d, 42))
        rows = {o.method: o.evaluations for o in c.options(gradient_cost=1).rows}
        free = risks(cal.plan(n, d, ratio=1.0))["free", "interpolation"].evaluations
        F = Recorder(square)
        v = c.variance(F, "interpolation", quadratic=True)
        assert rows["interpolation"] == free == v.evaluations == len(F.points) == (r + 1) * (r + 2) // 2 + 1
        w = silent(c.variance, one(square), "gradient", gradient=slope, gradient_cost=1, seed=1)
        assert rows["gradient"] == w.evaluations == 2 * (r + 1) + 6 * n + (1 if 2 * (r + 1) + 6 * n < 100 else 5)


def test_a_coordinate_that_does_not_vary_costs_nothing():
    Z = data(6, 2, 43)
    X = np.c_[Z[:, 0], np.full(6, 0.1), Z[:, 1], np.full(6, 1e6 + 0.1)]         # 0.1 is not equal to its mean, by one rounding
    F = lambda x: x[0]**2 + x[0] * x[2] + x[1]
    c = cal.Calibration(X)
    v = quiet(c.variance, F, "interpolation", quadratic=True)
    w = cal.Calibration(Z).variance(lambda z: z[0]**2 + z[0] * z[1], "interpolation", quadratic=True)
    assert v.evaluations == w.evaluations == 7 and v.variance == pytest.approx(w.variance, rel=1e-9)


def test_the_ratio_of_the_control_is_not_too_small():
    # F = 10 log(2 + |x|²) around 0: the ratio of the pilot, judged with coefficients fitted on the other blocks, against 400 blocks
    f = lambda x: 10 * np.log10(2 + square(x))
    X, rng = sample(np.zeros(2), np.eye(2), 6, np.random.default_rng(44), 4_000), np.random.default_rng(45)
    y = f(X)
    exact = np.median(cal._control(f, X[:400], y[:400], np.eye(2), rng, 1, 400)[2])
    for pilot in (3, 4, 8):
        assert np.median(cal._control(f, X, y, np.eye(2), rng, 1, pilot)[2]) > 0.9 * exact


def test_the_draws_are_not_those_of_the_same_seed_elsewhere():
    # the measurements simulated with default_rng(i), then seed=i
    for seed in (0, 1, 12345, [3, 4]):
        own = cal._draws(seed).standard_normal(50)
        sequence = np.random.SeedSequence(seed)
        for other in (np.random.default_rng(seed), *(np.random.default_rng(k) for k in sequence.spawn(6))):
            assert np.intersect1d(own, other.standard_normal(1000)).size == 0
        np.testing.assert_array_equal(own, cal._draws(np.random.SeedSequence(seed)).standard_normal(50))
    assert not np.array_equal(cal._draws(None).standard_normal(3), cal._draws(None).standard_normal(3))
    X = np.random.default_rng(1).normal(Q, 1.0, (6, 2))
    v = silent(cal.Calibration(X, shape=np.eye(2)).variance, one(square), "blocks", seed=1)
    assert v.gain > 1e-3 and abs(v.variance / s2(square(X)) - 1) > 1e-3
    mean = [silent(cal.Calibration(np.random.default_rng(i).normal(Q, 1.0, (6, 2)), shape=np.eye(2)).variance, lambda x: (x**2).sum(0), "reflection",
                   quadratic=True, seed=i, vectorized=True).variance for i in range(3000)]
    close_to(np.array(mean), 6.0)


def test_the_gradient_is_taken_far_from_the_mean():
    # F = √(1 − x) and ten measurements of standard deviation 0.4: its gradient does not exist three standard deviations above the mean
    X = 0.4 * np.random.default_rng(51).standard_normal(10)
    X = 0.4 * (X - X.mean()) / X.std(ddof=1)
    with pytest.raises(ec.NonFiniteError, match="gradient is not finite") as e:
        cal.Calibration(X).variance(lambda x: np.sqrt(1 - x), "gradient", gradient=lambda x: -0.5 / np.sqrt(1 - x), gradient_cost=1, seed=1)
    assert " 3 standard deviations" in str(e.value) and '"blocks"' in str(e.value) and "[1.2]" in str(e.value) and "wherever" not in str(e.value)
    assert "standard deviations" in cal.Calibration.variance.__doc__ and "several times" in cal.Calibration.variance.__doc__
    # when the errors are large for F, the risk is several times that of "direct", and the pilot nearly always says so
    rng = np.random.default_rng(46)
    for f, slope in ((lambda x: np.exp(0.5 * x), lambda x: 0.5 * np.exp(0.5 * x)), (lambda x: np.sin(1.3 * x), lambda x: 1.3 * np.cos(1.3 * x))):
        X, F = rng.standard_normal((2_000, 50, 1)), lambda x: f(x[..., 0])
        t, w = np.polynomial.hermite_e.hermegauss(60)
        theta = w @ f(t)**2 / w.sum() - (w @ f(t) / w.sum())**2
        v, ratio = cal._gradient(F, slope, X, F(X), rng, 1, 1, 4)
        assert ((v - theta)**2).mean() > 2 * ((s2(F(X)) - theta)**2).mean() and (ratio > 100 / 304).mean() > 0.75


def test_the_result_says_how_many_measurements_of_how_many_quantities():
    X = data(6, 2, 47)
    assert "6 measurements of 2 quantities" in str(cal.Calibration(X).variance(one(square)))
    assert "2 measurements of 6 quantities" in str(cal.Calibration(X.T).variance(one(square)))
    assert "6 measurements of 1 quantity)" in str(cal.Calibration(X[:, 0]).variance(np.sin))


def test_a_standard_error_of_zero():
    # three outputs 0 and three outputs 1: all at the distance 1/2 of their mean, so that leaving one out changes nothing in the jackknife
    c = cal.Calibration(np.array([-3.0, -2, -1, 1, 2, 3]))
    with pytest.warns(ec.CalibrationWarning, match="standard error is 0") as w:
        v = c.variance(lambda x: 0.1 * (x > 0))
    assert len(w) == 1 and v.variance == pytest.approx(0.003) and v.stderr["variance"] < 1e-12
    quiet(c.variance, lambda x: 0.1 * (x > -1.5))
    with pytest.warns(ec.CalibrationWarning, match="standard error is 0"):
        c.variance(lambda x: np.array([x, float(x > 0)]))


def test_reflection_needs_pairs():
    c = cal.Calibration(data(6, 2, 48), shape=np.eye(2))
    v = c.variance(one(square), "reflection", quadratic=True)
    assert "few pairs" in v.guarantee and v.evaluations == 26
    assert {r.method: r for r in c.options().rows}["reflection"].settings == {"pairs": 12}
    for n, d, ratio in itertools.product((3, 6, 20, 50), (2, 5, 20), (0.5, 5.0)):       # 2n pairs: not worse than "direct"
        r = risks(cal.plan(n, d, ratio=ratio))
        assert r["known", "reflection"].risk <= r["known", "direct"].risk


def test_the_alarm_of_the_blocks_is_rare_for_an_ordinary_function():
    rng = np.random.default_rng(49)
    for n in (6, 50):
        X = sample(Q, np.eye(2), n, rng, 1_000)
        for m in (2, 3, 10):
            assert np.mean(cal._unstable(cal._blocks(square, X, square(X), None, rng, m), n)) < 0.01
    f = lambda x: np.exp(2 * x[..., 0])
    assert np.mean(cal._unstable(cal._blocks(f, X, f(X), None, rng, 10), 50)) > 0.8


def test_the_messages_of_ordinary_mistakes():
    X = data(6, 2, 50)
    c = cal.Calibration(X)
    with pytest.raises(ec.InputError, match="F returned None"):
        c.variance(lambda x: None)
    with pytest.raises(ec.InputError, match=r"outputs\[:, 0\]"):
        c.variance(one(square), "triplet", outputs=square(X)[:, None])
    with pytest.raises(ec.InputError, match=r"X\.T"):
        cal.Calibration(X.T, shape=np.eye(2))
    with pytest.raises(ec.InputError, match="shape must be a matrix 2 × 2") as e:
        cal.Calibration(X, shape=np.eye(3))
    assert "X.T" not in str(e.value)


@pytest.mark.parametrize("method, k", [e for e in EVERY if e[0] not in ("control", "gradient")])
def test_a_noise_small_compared_with_a_large_value(method, k):
    # F = 1e9 + x, an error of 1e-5 and a noise of 1e-4: the noise makes the variance, whatever the size of F
    c, rng = cal.Calibration(1e-5 * data(6, 2, 52), shape=np.eye(2)), np.random.default_rng(53)
    seen = 0
    for seed in range(20):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c.variance(lambda x: 1e9 + x[0] + 1e-4 * rng.standard_normal(), method, seed=seed, **k)
        seen += any("% of the standard deviation" in str(m.message) for m in w)
    assert seen >= 17
    # and without the noise, the rounding errors of F are not taken for one
    c = cal.Calibration(1e-4 * data(6, 2, 52), shape=np.eye(2))
    for seed in range(20):
        quiet(c.variance, lambda x: 1e9 + x[0], method, seed=seed, **k)


def test_a_shape_nearly_symmetric():
    Z, size = data(6, 2, 54), np.array([1e-9, 1e6])
    for units in (np.ones(2), size, size[::-1]):
        scale = np.outer(units, units)
        # a correlation that is 0 but for the rounding errors, not the same ones on the two sides
        a = cal.Calibration(Z * units, shape=np.array([[1.0, 1e-17], [3e-17, 1.0]]) * scale)
        assert a.variance(lambda x: square(x / units), "interpolation", quadratic=True).variance == pytest.approx(
            cal.Calibration(Z, shape=np.eye(2)).variance(square, "interpolation", quadratic=True).variance, rel=1e-12)
        # the rounding errors of a computation: the result is that of the symmetric matrix, to the last bit
        for one_side, other in ((0.5, 0.5 + 5e-10), (-0.3, -0.3 - 9e-10), (0.999, 0.999 + 5e-10)):
            C = np.array([[1.0, one_side], [other, 1.0]]) * scale
            a, b = (silent(cal.Calibration, Z * units, shape=M) for M in (C, (C + C.T) / 2))
            assert np.array_equal(a.cov, b.cov) and np.array_equal(a.cov, a.cov.T)
            for method, k in (("blocks", {}), ("simplex", {"quadratic": True}), ("interpolation", {"quadratic": True})):
                f = lambda x: square(x / units)
                assert a.variance(f, method, seed=1, **k).variance == b.variance(f, method, seed=1, **k).variance
        for C, words in (([[1.0, 0.5], [0.5 + 1e-8, 1.0]], r"shape is not symmetric: .*tolerance 1e-09.*give \(C \+ C.T\) / 2"),
                         # the average would change the variance of the difference of the two errors by a factor 5
                         ([[1.0, 0.99999], [0.9999, 1.0]], "shape is not symmetric"), ([[1.0, -0.9999], [-0.99999, 1.0]], "shape is not symmetric"),
                         ([[1.0, 0.0], [2e-9, 1.0]], "one of its triangles is zero"), ([[1.0, 1.0], [1.0, 1.0]], "symmetric and positive definite"),
                         ([[1.0, 1.1], [1.1, 1.0]], "symmetric and positive definite")):
            with pytest.raises(ec.InputError, match=words):
                cal.Calibration(Z * units, shape=np.array(C) * scale)
    # three quantities whose sum hardly varies: one entry moved by 9e-5 changes the variance of this sum by a factor 2.5
    C = np.full((3, 3), -0.49999) + 1.49999 * np.eye(3)
    C[0, 1] += 9e-5
    with pytest.raises(ec.CovarianceError, match="shape is not symmetric"):
        cal.Calibration(data(6, 3, 54), shape=C)


def test_a_nearly_symmetric_covariance_of_the_same_measurements():
    X = data(6, 2, 76)
    C = np.cov(X.T) * [[1, 1 + 4e-10], [1 - 4e-10, 1]]
    with pytest.warns(ec.CalibrationWarning, match="must not be computed"):
        cal.Calibration(X, shape=C)


def test_a_list_of_variances_is_not_a_shape():
    with pytest.raises(ec.InputError, match=r"give np.diag\(v\), v the variances, not the standard deviations"):
        cal.Calibration(data(6, 2, 77), shape=[1, 9])
    with pytest.raises(ec.InputError) as e:
        cal.Calibration(data(6, 2, 77), shape=[1, 9, 4])
    assert "np.diag" not in str(e.value)


def test_the_shape_of_one_quantity():
    # it says nothing: the same estimates whatever its value; it opens the two methods that need a shape, and changes the draws
    x = data(6, 1, 78)[:, 0]
    free, one_, seven = cal.Calibration(x), cal.Calibration(x, shape=1), cal.Calibration(x, shape=7)
    rows = [{r.method for r in c.options(gradient_cost=1).rows if r.available} for c in (free, one_, seven)]
    assert rows[1] == rows[2] == rows[0] | {"simplex", "control"}
    f = lambda x: x**2 + 0.1 * x**3
    for method, k in (("direct", {}), ("triplet", {}), ("interpolation", {"quadratic": True}), ("gradient", {"gradient": lambda x: 2 * x, "gradient_cost": 1})):
        v = [silent(c.variance, f, method, seed=1, **k).variance for c in (free, one_, seven)]
        assert v[1] == pytest.approx(v[0], rel=1e-12) and v[2] == pytest.approx(v[0], rel=1e-12), method
    for method, k in (("blocks", {}), ("reflection", {"quadratic": True}), ("simplex", {"quadratic": True}), ("control", {})):
        v = [silent(c.variance, f, method, seed=1, **k).variance for c in (one_, seven)]
        assert v[0] == pytest.approx(v[1], rel=1e-12), method
    many = [silent(c.variance, f, "blocks", blocks=4000, seed=2) for c in (free, one_)]
    assert many[0].variance != many[1].variance
    assert abs(many[0].variance - many[1].variance) < 5 * np.hypot(many[0].spread, many[1].spread) / 4000**0.5
    assert many[0].spread == pytest.approx(many[1].spread, rel=0.1)                                      # the same distribution
    pairs = [np.std([c.variance(square_of_one, "reflection", quadratic=True, pairs=3, seed=s).variance for s in range(400)]) for c in (free, one_)]
    assert pairs[1] > 1.3 * pairs[0]


def square_of_one(x):
    return x**2


# --- measurements by columns, and a shape that the measurements contradict ----------------------------------------------
U, CURRENT = [12.1, 11.4, 12.6, 12.3, 11.8], [2.10, 1.85, 2.02, 2.20, 1.93]


def test_the_measurements_given_one_quantity_after_the_other():
    # the convention of np.cov: 2 lists of 5 numbers are read as 2 measurements of 5 quantities
    power = lambda x: x[0] * x[1]
    for pair in ([U, CURRENT], (U, CURRENT), [np.array(U), np.array(CURRENT)], (np.array(U[:2]), np.array(CURRENT[:2]))):
        with pytest.warns(ec.CalibrationWarning, match="np.column_stack") as w:
            cal.Calibration(pair)
        assert len(w) == 1 and w[0].filename == __file__
    assert "2 measurements of 2 quantities" in str(w[0].message)
    # silent: one column per quantity, rows in a list, one quantity
    v = quiet(quiet(cal.Calibration, np.column_stack([U, CURRENT])).variance, power)
    assert v.std == pytest.approx(np.std(np.multiply(U, CURRENT), ddof=1))
    quiet(cal.Calibration, [[u, i] for u, i in zip(U, CURRENT)])
    quiet(cal.Calibration, U)
    for bad in ([U, CURRENT[:3]], (np.array(U), np.array(CURRENT[:3]))):
        with pytest.raises(ec.InputError, match="different lengths") as e:
            cal.Calibration(bad)
        assert "3, 5" in str(e.value) and "Model" in str(e.value)
    with pytest.raises(ec.InputError, match="array of numbers"):
        cal.Calibration([[1.0, [2.0, 3.0]], [1.0, 2.0]])


def test_an_array_with_one_row_per_quantity():
    # five readings of two quantities, given as to np.cov
    for X in (np.array([U, CURRENT]), np.asfortranarray([U, CURRENT])):
        with pytest.warns(ec.CalibrationWarning, match="^X is read as 2 measurements of 5 quantities, one per row") as w:
            cal.Calibration(X)
        assert len(w) == 1 and w[0].filename == __file__ and "give X.T (np.column_stack(X) for a list)" in str(w[0].message)
    # the filter written in the message
    line = next(s for s in str(w[0].message).split("`") if s.startswith("warnings.filterwarnings"))
    for X, k in ((np.array([U, CURRENT]), {}), ([U, CURRENT], {}), ([U, CURRENT], {"shape": np.eye(5)})):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ec.CalibrationWarning, match="^X is read as"):
                cal.Calibration(X, **k)
            exec(line, {"warnings": warnings})
            cal.Calibration(X)
            with pytest.raises(ec.CalibrationWarning, match="does not match"):                           # the others remain
                cal.Calibration(data(8, 2, 79) * [1, 1000], shape=np.eye(2))
    # silent: as many measurements as quantities, or a shape, which fixes d
    rng = np.random.default_rng(80)
    quiet(cal.Calibration, rng.standard_normal((5, 5)))
    quiet(cal.Calibration, rng.standard_normal((4, 6)), shape=np.eye(6))
    quiet(cal.Calibration, rng.standard_normal((40, 2)))
    for n, d in ((29, 30), (2, 3), (2, 50), (3, 40), (30, 1000)):
        with pytest.warns(ec.CalibrationWarning, match=f"^X is read as {n} measurements of {d} quantities"):
            cal.Calibration(rng.standard_normal((n, d)))
    with pytest.warns(ec.CalibrationWarning, match="^X is read as") as w:                                # a list: once
        cal.Calibration([U, CURRENT])
    assert len(w) == 1


def test_a_shape_that_the_measurements_contradict():
    rng = np.random.default_rng(61)
    mean, sd = np.array([293.0, 101325.0]), np.array([1.0, 100.0])               # K and Pa
    for n in (6, 15):
        for _ in range(20):
            X = mean + sd * rng.standard_normal((n, 2))
            with pytest.warns(ec.CalibrationWarning, match="does not match") as w:
                cal.Calibration(X, shape=np.eye(2))
            s = X.var(0)
            assert len(w) == 1 and f"is {s[0] / s[1]:.3g} times that of x[1]" in str(w[0].message) and "same unit" in str(w[0].message)
            quiet(cal.Calibration, X, shape=np.diag(sd**2))
    # fewer measurements than quantities, and a wrong correlation
    Z = rng.standard_normal((4, 7))
    quiet(cal.Calibration, Z, shape=np.eye(7))
    for i in (0, 3, 6):
        with pytest.warns(ec.CalibrationWarning, match=rf"x\[{i}\]"):
            cal.Calibration(Z * np.where(np.arange(7) == i, 1e3, 1.0), shape=np.eye(7))
    Z = rng.standard_normal((20, 2)) @ np.linalg.cholesky([[1, 0.99], [0.99, 1]]).T
    with pytest.warns(ec.CalibrationWarning, match="correlation is 0.9"):
        cal.Calibration(Z, shape=np.eye(2))
    with pytest.warns(ec.CalibrationWarning, match="does not match"):
        cal.Calibration(Z @ [[1, 0], [0, -1]], shape=[[1, 0.99], [0.99, 1]])
    quiet(cal.Calibration, Z, shape=[[1, 0.99], [0.99, 1]])
    # rounded readings: three points on a line are ordinary
    quiet(cal.Calibration, np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]]), shape=np.eye(2))


def test_a_quantity_that_does_not_vary():
    # the shape is not judged on it: another message says that it does not vary
    for X, names in ((np.column_stack([U, np.full(5, 0.1)]), r"x\[1\] does"), (np.column_stack([[12.7, *U], np.full(6, 0.1)]), r"x\[1\] does"),
                     (np.full((7, 2), [0.1, 0.3]), r"x\[0\], x\[1\] do ")):
        with pytest.warns(ec.CalibrationWarning, match=names) as w:
            cal.Calibration(X, shape=np.eye(2))
        assert len(w) == 1 and "variance in X is 0" in str(w[0].message) and "too coarse" in str(w[0].message)
        assert "does not match" not in str(w[0].message)
        with pytest.warns(ec.CalibrationWarning, match=names) as w:              # without shape too: an error counted as 0 is said
            cal.Calibration(X)
        assert len(w) == 1 and "counted as 0" in str(w[0].message)
    # and the others are still judged
    X = np.column_stack([np.full(8, 0.1), data(8, 2, 66) * [1, 1e4]])
    with pytest.warns(ec.CalibrationWarning) as w:
        cal.Calibration(X, shape=np.eye(3))
    assert len(w) == 2 and "x[0] does not vary" in str(w[0].message) and "x[1] is" in str(w[1].message) and "that of x[2]" in str(w[1].message)


def test_rounded_readings_and_the_shape():
    rng = np.random.default_rng(67)

    def told(X, C):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cal.Calibration(X, shape=C)
        return any("does not match" in str(m.message) for m in w)

    def rate(n, d, step, rho=0.0, true=0.0, size=1.0, many=300):
        # readings of step ``step`` for errors of 1, of correlation ``true``; the shape declared has the correlation ``rho``
        L = np.linalg.cholesky((1 - true) * np.eye(d) + true).T
        X = step * np.round((rng.uniform(0, 50, (many, 1, d)) + rng.standard_normal((many, n, d)) @ L) / step)
        return np.mean([told(x, (1 - rho) * np.eye(d) + rho) for x in X * np.where(np.arange(d) == 1, size, 1.0)])
    # a right shape: without the simulation, 24, 17, 4, 12, 38 and 65 % of false alarms
    for n, d, step, rho in ((4, 5, 1, 0), (6, 3, 2, 0.8), (20, 2, 2, 0.9), (20, 5, 2, 0.9), (4, 3, 1, 0.9), (3, 3, 1, 0.9)):
        assert rate(n, d, step, rho, rho) < 0.02, (n, d, step, rho)
    # a wrong one is still seen: two equal columns, a strong correlation, other units
    assert told(np.column_stack([[-1, -1, 0, 0, 1, 1]] * 2), np.eye(2))
    assert not told(np.column_stack([[-1, 0, 0, 1]] * 2), np.eye(2))                # four such points are ordinary
    X = np.round(rng.standard_normal((300, 6, 2)) @ np.linalg.cholesky([[1, 0.99], [0.99, 1]]).T)
    assert np.mean([told(x, np.eye(2)) for x in X]) > 0.28
    assert rate(20, 2, 1, true=0.99) > 0.9 and rate(6, 2, 1, size=100) > 0.95 and rate(10, 2, 2, size=10) > 0.9
    # the case of the message, and draws that do not depend on the seed of the user
    with pytest.warns(ec.CalibrationWarning, match="less than 4 times in 1000 for readings rounded as these"):
        cal.Calibration(np.column_stack([[-1, -1, 0, 0, 1, 1]] * 2), shape=np.eye(2))
    with pytest.warns(ec.CalibrationWarning, match="less than once in 10 000"):
        cal.Calibration(data(8, 2, 68) * [1, 1e4], shape=np.eye(2))
    np.random.seed(3)
    state = np.random.get_state()[1].copy()
    assert [told(x, np.eye(2)) for x in X[:20]] == [told(x, np.eye(2)) for x in X[:20]]
    np.testing.assert_array_equal(np.random.get_state()[1], state)


def on_a_circle(*angles):
    """Three measurements whose residuals are vectors of length 1 in the plane, at these angles."""
    H = np.array([[1, -1, 0] / np.sqrt(2), [1, 1, -2] / np.sqrt(6)])
    return H.T @ np.array([np.cos(angles), np.sin(angles)])


def test_three_measurements_nearly_on_a_line():
    # n = 3: the probability of an angle as small as this one is its sine, however small, and an alarm needs 1e-4/(d(d − 1))
    for angle in (1e-3, 1e-4, 3e-5, 1e-5, 1e-6):
        R = on_a_circle(0.3, 0.3 + angle)
        assert cal._improbable(np.eye(2), R.T @ R, 3)[0, 1] == pytest.approx(np.sin(angle), rel=2e-3)
    for d, angle in ((3, 2.5e-5), (5, 1e-5), (8, 3e-6)):
        X = on_a_circle(0.3, 0.3 + angle, *(0.3 + np.pi * np.arange(1, d - 1) / (d - 1)))
        quiet(cal.Calibration, X, shape=np.eye(d))
    with pytest.warns(ec.CalibrationWarning, match="once in 10 000"):
        cal.Calibration(on_a_circle(0.3, 0.3 + 1e-5, 1.3), shape=np.eye(3))


def test_the_correlation_of_three_measurements_of_many_quantities():
    # written in the help: with 19 quantities, no correlation is contradicted, even by points on one line
    for d, told in ((18, True), (19, False)):
        X = on_a_circle(0.3, 0.3, *(0.3 + np.pi * np.arange(1, d - 1) / (d - 1)))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cal.Calibration(X, shape=np.eye(d))
        assert any("does not match" in str(m.message) for m in w) == told


def test_rounded_readings_of_covariance_proportional_to_the_shape():
    # by chance, with few rounded readings: a shape known from another source is right to be given
    C = np.array([[1, 0.5], [0.5, 1]])
    quiet(cal.Calibration, np.array([[0.0, 0], [1, 1], [0, 1]]), shape=C)
    rng = np.random.default_rng(79)
    for step in (1, 2):
        told = 0
        for _ in range(300):
            X = step * np.round((rng.uniform(0, 50, 2) + rng.standard_normal((3, 2)) @ np.linalg.cholesky(C).T) / step)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                cal.Calibration(X, shape=C)
            told += any("proportional" in str(m.message) for m in w)
        assert told < 5, step
    # a covariance computed from X: always seen without rounding, and with enough rounded readings
    for X in (data(3, 2, 80), data(4, 3, 80), np.round(data(12, 2, 81) * 10), np.round(data(20, 3, 82) * 2)):
        with pytest.warns(ec.CalibrationWarning, match="proportional") as w:
            cal.Calibration(X, shape=np.cov(X.T))
        assert "If it was, give Calibration(X), without shape; a C known from another source can be kept" in str(w[0].message)


def test_the_step_of_the_readings():
    for x, step in (([0, 2, 5], 1), ([0.1, 0.3, 0.8, 0.3], 0.1), ([101325.4, 101325.0, 101326.0], 0.2), ([-6.0, 0, 15], 3)):
        assert cal._step_of_the_readings(np.array(x, float)) == pytest.approx(step, rel=1e-6)
    x = np.random.default_rng(69).standard_normal((50, 6))                # not rounded: no step, or a very small one
    assert max(cal._step_of_the_readings(row) for row in x) < 0.05 and np.mean([cal._step_of_the_readings(row) < 1e-3 for row in x]) > 0.9
    # points on one line have the same probability, whatever the rounding errors of the step
    x = np.array([-1.0, 0, 0, 1, 2, 5])
    for step in (0.1, 0.3, 0.7, 1.1, 1 / 3):
        R = cal._centred(np.column_stack([step * x, 2 - 3 * step * x]))[1]
        assert cal._improbable(np.diag([1.0, 9.0]), R.T @ R, 6)[0, 1] == 1e-13**2
        # and the unit of the readings does not change the decision, though the readings simulated are often all equal in one column
        for n in (5, 6, 7):
            X = step * np.column_stack([np.resize([0.0, 2, 2], n), np.r_[0.0, np.full(n - 1, 200.0)]])
            with pytest.warns(ec.CalibrationWarning, match="4 times in 1000"):
                cal.Calibration(X, shape=np.eye(2))
    # many readings: fewer series, in small groups
    X = np.round(np.random.default_rng(70).standard_normal((3000, 4))) * [1, 1, 1, 1.5]
    with pytest.warns(ec.CalibrationWarning, match="does not match"):
        cal.Calibration(X, shape=np.eye(4))


def test_the_words_on_the_shape_and_on_the_standard_deviation():
    X = data(8, 2, 68)
    with pytest.warns(ec.CalibrationWarning, match="does not match") as w:
        cal.Calibration(X * [1, 1e4], shape=np.eye(2))
    assert "far from normal" in str(w[0].message) and "variances, not standard deviations" in str(w[0].message)
    text = " ".join(cal.Calibration.__doc__.split())
    assert "variances and covariances, not standard deviations" in text and "for an array without ``shape`` with n < d" in text
    text = " ".join(cal.VarianceEstimate.__doc__.split())
    assert "too small on average" in text and "0.80 times the standard deviation for n = 3 and 0.89 times for n = 6" in text
    v = cal.Calibration(X).variance(square_and_sum := lambda x: [x[0], x[0]**2 + x[1]])
    assert "standard deviation (the square root, too small on average): \n[" in str(v) and square_and_sum(X[0]) == list(v.outputs[0])
    assert f"too small on average): {v.std[0]:.6g}\n" in str(cal.Calibration(X).variance(lambda x: x[0]))


@pytest.mark.parametrize("n, d, rho", [(3, 2, 0.0), (3, 2, 0.9), (4, 5, 0.5), (6, 2, 0.8), (30, 3, 0.3)])
def test_the_probabilities_of_the_check_of_the_shape(n, d, rho):
    # they are bounds: exact (sphericity), or nearly so in the tail (sizes); the units and the factor play no part
    C = (1 - rho) * np.eye(d) + rho
    R = np.random.default_rng(62).standard_normal((200_000, n, d)) @ np.linalg.cholesky(C).T
    R -= R.mean(1, keepdims=True)
    S = np.swapaxes(R, 1, 2) @ R
    sizes, round_ = cal._misfit(C, S, n - 1)
    for p in (sizes, round_):
        for a in (0.1, 0.01, 0.001):
            e = 5 * np.sqrt(a / 200_000)
            assert np.mean(p[:, 0, 1] < a) < a + e and np.mean(p[:, 0, 1] < a) > (0.75 if p is sizes else 1) * a - e
    assert np.mean(np.minimum(sizes, round_).min((1, 2)) * d * (d - 1) < 1e-3) < 1e-3 + 5 * np.sqrt(1e-3 / 200_000)
    if (n, d) == (6, 2):                                # the rates written in the help
        for size, low, high in ((10, 0.35, 0.40), (100, 0.99, 1)):
            Z = np.random.default_rng(63).standard_normal((50_000, n, d)) * [1, size]
            Z -= Z.mean(1, keepdims=True)
            told = 2 * cal._improbable(np.eye(2), np.swapaxes(Z, 1, 2) @ Z, n)[:, 0, 1] < 1e-4
            assert low < np.mean(told) <= high
    u = np.outer(units := 10.0 ** np.arange(-3, d - 3), units)
    np.testing.assert_allclose(cal._misfit(7 * C * u, S[:5] * u, n - 1), cal._misfit(C, S[:5], n - 1), rtol=1e-6)


# --- the row of outputs= that is checked --------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [3, 4, 5, 9])
def test_wrong_outputs_are_seen_whatever_the_number_of_measurements(n):
    f = lambda x: np.sin(x[..., 0]) + square(x)
    g = lambda x: np.array([np.cos(x[0]), 0]) + 2 * x
    X = data(n, 2, 63)
    c = cal.Calibration(X, shape=np.eye(2))
    y = f(X)
    for method, k in (("direct", {}), ("pair", {}), ("triplet", {}), ("blocks", {}), ("blocks", {"blocks": 40}), ("control", {}),
                      ("gradient", {"gradient": g, "gradient_cost": 1})):
        for wrong in (1000 * y, y[::-1]):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                c.variance(one(f), method, outputs=wrong, seed=1, **k)
            told = [str(m.message) for m in w if "two different values" in str(m.message)]
            assert len(told) == 1 and "outputs=" in told[0] and "all their digits" in told[0], (method, k)
        F = Recorder(f)
        v = silent(c.variance, F, method, outputs=y, seed=1, **k)
        full = silent(c.variance, one(f), method, seed=1, **k)
        assert v.evaluations == full.evaluations - n and v.variance == pytest.approx(full.variance, rel=1e-12)
        assert any(np.array_equal(p, X[-1]) for p in F.points)


def test_the_evaluations_left_when_the_outputs_are_known():
    X = data(6, 2, 64)
    c = cal.Calibration(X)
    rows = {r.method: r.evaluations for r in c.options().rows}
    v = c.variance(one(square), "interpolation", quadratic=True, outputs=square(X))
    assert v.evaluations == rows["interpolation"] - 1 and c.variance(one(square), outputs=square(X)).evaluations == rows["direct"] - 6 == 1
    assert 'one fewer for ``"interpolation"``' in " ".join(cal.Calibration.options.__doc__.split())
    for method in ("simplex", "reflection"):
        with pytest.raises(ec.InputError, match="does not evaluate F at the measurements"):
            cal.Calibration(X, shape=np.eye(2)).variance(one(square), method, quadratic=True, outputs=square(X))


# --- where F is evaluated -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n, d", [(50, 1), (50, 2), (12, 3), (4, 6)])
def test_the_polynomial_is_read_one_standard_deviation_from_the_mean(n, d):
    X, (f, b, A) = 5 + data(n, d, 65), polynomial(d, 7)
    W = np.linalg.pinv(np.cov(X.T).reshape(d, d))
    for shape in (None, np.eye(d)):
        F = Recorder(f)
        c = cal.Calibration(X, shape=shape)
        v = quiet(c.variance, F, "interpolation", quadratic=True)
        P = np.array(F.points[:-1]) - X.mean(0)
        if shape is None:
            assert np.sqrt(np.einsum("ki,ij,kj->k", P, W, P)).max() < 1.42      # √2 for the sum of two directions
        assert v.variance == pytest.approx(smallest(X, shape, b, A), rel=1e-9)
        w = cal.Calibration(X, shape=shape).variance(lambda x: 1e6 + one(f)(x), "interpolation", quadratic=True)
        assert w.variance == pytest.approx(v.variance, rel=1e-7)                # little is lost in the rounding errors


def test_a_quadratic_function_defined_for_positive_numbers():
    # x² for x > 0 only, 50 measurements 5 ± 1: no point is needed much farther than the measurements
    for seed in range(100):
        X = 5 + np.random.default_rng([seed, 3]).standard_normal(50)
        if X.min() > 0:
            f = lambda x: x**2 if x > 0 else np.nan
            v = quiet(cal.Calibration(X).variance, f, "interpolation", quadratic=True)
            assert v.variance == pytest.approx(smallest(X[:, None], None, np.zeros(1), 2 * np.eye(1)), rel=1e-9)
            for method in ("simplex", "reflection", "control"):
                silent(cal.Calibration(X, shape=1.0).variance, f, method, quadratic=True, seed=seed)


def test_a_function_not_defined_at_a_drawn_point():
    c = cal.Calibration(np.array([0.2, 0.9, 1.4, 1.9, 0.6]))
    for seed in range(20):
        try:
            c.variance(np.log, "blocks", blocks=20, seed=seed)
        except ec.NonFiniteError as e:
            assert '"direct"' in str(e) and "seed" in str(e) and "bias" in str(e)
            break
    else:
        raise AssertionError
    with pytest.raises(ec.NonFiniteError, match="one of the measurements") as e:
        c.variance(lambda x: np.log(x - 1), "blocks")
    assert "seed" not in str(e.value)


def test_the_axes_of_equal_coordinates_have_a_sign():
    # d = 2 and equal variances: the axes are (1, 1) and (1, −1), and the largest coordinate does not choose a sign
    for seed in range(50):
        Z = np.random.default_rng(seed).standard_normal((6, 2))
        Z = (Z - Z.mean(0)) / Z.std(0)
        B = cal._axes(Z[np.random.default_rng(seed).permutation(6)], 2)[0]
        assert np.all(B[0] > 0), B


def test_the_distance_of_the_gradient_in_the_message():
    # mm and s: with errors of 300 and 1, the second direction is explored hundreds of times farther than its error
    X = np.array([1500.0, 1.0]) + np.random.default_rng(66).standard_normal((6, 2)) * [300, 1.0]
    F = lambda x: x[0] * np.sin(x[1])
    G = lambda x: np.array([np.sin(x[1]), x[0] * np.cos(x[1])])
    with pytest.warns(ec.CalibrationWarning, match="on the pilot") as w:
        cal.Calibration(X).variance(F, "gradient", gradient=G, gradient_cost=1, seed=1)
    far = float(re.search(r"up to ([0-9.e+]+) standard deviations", str(w[0].message))[1])
    P = []
    silent(cal.Calibration(X).variance, F, "gradient", gradient=lambda x: P.append(x.copy()) or G(x), gradient_cost=1, seed=1)
    R = np.array(P) - X.mean(0)
    assert far == pytest.approx(np.sqrt(np.einsum("ki,ij,kj->k", R, np.linalg.inv(np.cov(X.T)), R)).max(), rel=0.06) and far > 50
    assert "similar sizes" in str(w[0].message) and "rough" in str(w[0].message)


# --- warnings that must be right ----------------------------------------------------------------------------------------
def test_an_affine_function_with_a_large_constant_gives_nothing_to_compare():
    slope = np.array([1.0, -2.0])
    for size, amplitude in ((101325.0, 0.1), (1e6, 1e-3), (1e7, 1e-3), (1e9, 1.0)):
        for seed in range(10):
            c = cal.Calibration(np.random.default_rng([68, seed]).standard_normal((6, 2)))
            v = quiet(c.variance, lambda x: size + amplitude * (x @ slope), "gradient", gradient=lambda x: amplitude * slope, gradient_cost=1, seed=seed)
            assert np.isnan(v.residual_ratio)


def test_the_limit_of_the_pilot_counts_the_blocks():
    X = data(6, 2, 13)
    for m, limit in ((1, 12 / 42), (9, 60 / 90)):
        found = 0
        for seed in range(30):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                v = cal.Calibration(X).variance(one(curved), "gradient", gradient=curved_slope, gradient_cost=1, blocks=m, seed=seed)
            told = [str(s.message) for s in w if "on the pilot" in str(s.message)]
            assert all(f"{100 * v.residual_ratio:.0f} % of the variance" in s if v.residual_ratio <= 10 else "more than 10 times the variance" in s
                       for s in told)
            assert len(told) == (v.residual_ratio > limit) and all(f"less than {100 * limit:.0f} %" in s for s in told)
            found += len(told)
        assert 0 < found < 30


def test_a_function_that_changes_at_a_drawn_point_only():
    X = data(6, 2, 67)
    top = X[:, 0].max() + 0.05
    v = quiet(cal.Calibration(X).variance, lambda x: float(x[0] > top), "blocks", seed=next(
        s for s in range(100) if np.any(cal._draw(X, None, cal._draws(s))[:, 0] > top)))
    assert v.variance > 0


def test_the_smallest_budget_of_reflection():
    c = cal.Calibration(data(3, 2, 68))
    rows = {b: {r.method: r for r in c.options(budget=b).rows}["reflection"] for b in range(1, 9)}
    assert [r.available for r in rows.values()] == [False] * 5 + [True] * 3 and rows[6].settings == {"pairs": 2} == rows[7].settings
    assert "needs 6 evaluations" in rows[4].note


def test_the_alarm_of_the_blocks_says_which_output():
    x = np.r_[np.random.default_rng(2).standard_normal(49), 8.0]
    with pytest.warns(ec.CalibrationWarning, match=r"not stable for 1 of the 3 outputs \(the first: \[1\]\)"):
        cal.Calibration(x).variance(lambda t: np.array([t, np.exp(t), t**2 / 9]), "blocks", blocks=100, seed=3, vectorized=True)
    with pytest.warns(ec.CalibrationWarning, match="not stable: "):
        cal.Calibration(x).variance(np.exp, "blocks", blocks=100, seed=3, vectorized=True)
    text = " ".join(cal.Calibration.variance.__doc__.split())
    assert "can say when it is not" in text and "proves nothing" in text and "two seeds" in text


def test_small_things():
    X = data(6, 2, 69)
    c = cal.Calibration(X)
    assert c.variance(one(square), "interpolation", quadratic=np.True_).variance > 0
    for no in (np.False_, 1, "yes", None):
        with pytest.raises(ec.InputError, match="quadratic=True"):
            c.variance(one(square), "interpolation", quadratic=no)
    # counts are whole numbers, written as such
    v = silent(c.variance, one(curved), "gradient", gradient=curved_slope, gradient_cost=1, seed=1)
    assert type(v.evaluations) is int and v.evaluations == 43
    assert silent(c.variance, one(curved), "gradient", gradient=curved_slope, gradient_cost=0.5, seed=1).evaluations == 41.5
    assert "1234571 evaluations" in str(dataclasses.replace(v, evaluations=1_234_571)) and "1234571" in str(c.options(budget=1_234_571))
    # a singular shape, from as few measurements as quantities; nothing to control when the measurements are equal
    few = data(3, 4, 70)
    with pytest.raises(ec.InputError, match="singular") as e:
        cal.Calibration(few, shape=np.cov(few.T))
    assert "Calibration(X)" in str(e.value)
    same = {r.method: r for r in cal.Calibration(np.ones((4, 2)), shape=np.eye(2)).options(gradient_cost=1).rows}
    for method in ("control", "gradient"):
        assert not same[method].available and "all equal" in same[method].note
    assert same["blocks"].available


# --- a budget, empty outputs, the draws of two children, a noise that takes two values ----------------------------------
@pytest.mark.parametrize("n, d", [(16, 1), (7, 2), (6, 3), (4, 2)])      # (4, 2): "gradient" with 19 blocks costs 99.75, and 100.75 with its check
def test_a_method_is_available_when_its_call_is_within_the_budget(n, d):
    # around 100 evaluations, where the check goes from one point to five; the cost of a gradient need not be a whole number
    X, (f, b, A) = data(n, d, 71), polynomial(d, 8)
    c = cal.Calibration(X, shape=np.eye(d))
    F, G = lambda x: f(x.T), lambda x: (b + x.T @ A).T
    spent = {}

    def evaluations(method, g, settings):
        key = method, g if method == "gradient" else None, tuple(settings.items())
        if key not in spent:
            k = {"quadratic": True} if method in ("interpolation", "simplex", "reflection") else {}
            k |= {"gradient": G, "gradient_cost": g} if method == "gradient" else {}
            spent[key] = silent(c.variance, F, method, vectorized=True, seed=1, **k, **settings).evaluations
        return spent[key]

    for g, budget in itertools.product((0.25, 0.75, 1, 2), (40, 60, *range(94, 116))):
        for r in c.options(budget=budget, gradient_cost=g).rows:
            if cal._missing(r.method, n, d, True):
                continue
            free = {"blocks": "blocks", "control": "blocks", "gradient": "blocks", "reflection": "pairs"}.get(r.method)
            fixed = {"pilot": 4} if r.method in ("control", "gradient") else {}
            least = {**fixed, **({free: 2 if free == "pairs" else 1} if free else {})}
            assert r.available == (evaluations(r.method, g, least) <= budget), (r, budget, g)
            if r.available:
                assert r.evaluations == evaluations(r.method, g, r.settings) <= budget, (r, budget, g)
                if free:                                # and one more block, or one more pair, would exceed it
                    assert evaluations(r.method, g, {**r.settings, free: r.settings[free] + 1}) > budget, (r, budget, g)
    if d == 1:
        row = {r.method: r for r in cal.Calibration(np.arange(16.0)).options(budget=101, gradient_cost=0.75).rows}["gradient"]
        assert row.available and row.evaluations == 100.5


def test_a_polynomial_that_is_worth_nothing():
    # K and Pa: the polynomial is far from F, and a percentage would have many digits
    X = np.array([300.0, 1e5]) + data(6, 2, 83) * [1, 1e4]
    F, G = lambda x: x[0] + np.sin(x[1] / 1e3), lambda x: np.array([1.0, np.cos(x[1] / 1e3) / 1e3])
    with pytest.warns(ec.CalibrationWarning, match="on the pilot, the polynomial leaves more than 10 times the variance of the draws; ") as w:
        v = cal.Calibration(X).variance(F, "gradient", gradient=G, gradient_cost=1, seed=1)
    assert v.residual_ratio > 10 and not any(len(word) > 12 and word.isdigit() for m in w for word in str(m.message).split())


def test_an_empty_output_is_refused():
    c = cal.Calibration(data(6, 2, 72))
    for method in ("direct", "blocks"):
        with pytest.raises(ec.InputError, match="F returned an empty array: it must return at least one number"):
            c.variance(lambda x: [], method)
        with pytest.raises(ec.InputError, match="F returned an empty array: it must return at least one number"):
            c.variance(lambda x: np.empty((0, x.shape[1])), method, vectorized=True)
    with pytest.raises(ec.InputError, match="outputs is an empty array: it must hold at least one number per measurement"):
        c.variance(None, outputs=np.empty((6, 0)))


def test_two_children_of_a_seed_give_different_draws():
    c = cal.Calibration(data(6, 2, 73), shape=np.eye(2))
    children = np.random.SeedSequence(5).spawn(3)
    v = [c.variance(one(curved), "blocks", seed=s).variance for s in children]
    assert len(set(v)) == 3 and v[0] == c.variance(one(curved), "blocks", seed=np.random.SeedSequence(5).spawn(3)[0]).variance


def test_a_noise_that_takes_two_values_is_often_missed():
    # the check of one point misses a normal noise about once in 100 times, and a noise of two values every other time
    X, many = data(6, 2, 74), 2_000
    rng = np.random.default_rng(75)
    missed = {}
    for name, noise in (("normal", rng.standard_normal), ("two", lambda: float(rng.integers(2)))):
        c = cal.Calibration(X)
        missed[name] = 0
        for _ in range(many):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                c.variance(lambda x: noise())
            missed[name] += not any("two different values" in str(m.message) for m in w)
    assert missed["normal"] < 0.02 * many and missed["two"] == pytest.approx(0.5 * many, abs=0.05 * many)
    text = " ".join(cal.Calibration.variance.__doc__.split())
    assert "about 1 time in 100 if it is normal" in text and "1 time in 2" in text


def test_a_plan_without_any_method_says_so():
    empty, some = str(cal.plan(5, 2, ratio=1, budget=3)), str(cal.plan(5, 2, ratio=1, budget=30))
    assert empty.endswith("no method within this budget: without budget=, the table is complete")
    assert "no method" not in some + str(cal.plan(5, 2, ratio=1)) and cal.plan(5, 2, ratio=1, budget=3).rows == ()


def test_the_advice_of_readings_on_the_table_of_a_calibration():
    """X has one measurement per row; m.readings asks for one quantity per row: the message says which one to give."""
    X = np.random.default_rng(1).normal([28.0, 15.0], [3.0, 0.5], size=(5, 2))
    m, c = ec.Model(order=1), cal.Calibration(X)
    with pytest.raises(ec.InputError, match=r"if each row is instead one measurement of all the quantities, as in Calibration, data is values\.T"):
        m.readings(X)
    data = X.T                                                                                               # the advice
    q = m.correlated(data.mean(axis=1), cov=np.cov(data) / data.shape[1], df=data.shape[1] - 1)
    assert [a.value for a in q] == pytest.approx(c.mean) and [a.std for a in q] == pytest.approx(np.sqrt(np.diag(c.cov) / 5))
