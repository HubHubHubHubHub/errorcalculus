"""errorcalculus.calibration: the variance of F over one measurement, from a few measurements of its input.

The oracles are closed forms, exact integrals (Gauss–Hermite), identities and simulations with their standard errors. The
estimators of the module accept leading axes, so that the simulations run on many calibrations at once."""

import inspect
import itertools
import pickle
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


def data(n=6, d=2, seed=1):
    return np.random.default_rng(seed).standard_normal((n, d)) + 0.5


# --- the direct variance and the result ---------------------------------------------------------------------------------
def test_direct_is_the_sample_variance_of_the_outputs():
    X = data()
    F = Recorder(square)
    v = cal.Calibration(X).variance(F)
    assert v.method == "direct" and v.evaluations == 6 and v.gain is None
    assert v.value == pytest.approx(np.var((X**2).sum(1), ddof=1), rel=1e-14)
    assert np.array_equal(v.outputs, (X**2).sum(1)) and np.array_equal(F.points, X)
    assert cal.Calibration(X[:2]).variance(one(square)).value == pytest.approx(np.var((X[:2]**2).sum(1), ddof=1))


def test_the_module_and_the_warning_are_reached_from_the_package():
    assert ec.calibration is cal
    assert ec.CalibrationWarning is cal.CalibrationWarning and issubclass(ec.CalibrationWarning, UserWarning)
    assert ec.CalibrationWarning.__module__ == "errorcalculus"


def test_the_result_is_frozen_and_pickles():
    v = cal.Calibration(data(), shape=np.eye(2)).variance(one(square), "pair", seed=3)
    with pytest.raises(AttributeError):
        v.value = 1.0
    with pytest.raises(ValueError):
        v.outputs[0] = 1.0
    w = pickle.loads(pickle.dumps(v))
    assert w.value == v.value and np.array_equal(w.outputs, v.outputs) and not w.outputs.flags.writeable


# --- rule 1: the target is the variance over one measurement ------------------------------------------------------------
def test_the_target_is_said_everywhere():
    v = cal.Calibration(data()).variance(one(square))
    assert v.target == "variance of F over one measurement (not of the mean of the n measurements)"
    assert v.target in str(v)
    for text in (cal.__doc__, cal.Calibration.__doc__, cal.Calibration.variance.__doc__):
        assert "one measurement" in text and "readings" in text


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
    A, B = F.points[6:]
    assert v.evaluations == len(F.points) == 8
    (i, j), = [p for p in itertools.combinations(range(6), 2) if np.allclose(A + B, X[p[0]] + X[p[1]], rtol=1e-12)]
    assert np.linalg.norm(np.linalg.solve(L, A - B)) == pytest.approx(np.linalg.norm(np.linalg.solve(L, X[i] - X[j])))
    assert np.linalg.norm(A - X[i]) > 1e-3 and np.linalg.norm(A - X[j]) > 1e-3
    y = curved(X)
    W, W2 = s2(y), s2(np.r_[curved(A), curved(B), np.delete(y, [i, j])])
    assert v.value == pytest.approx((W + W2) / 2, rel=1e-13) and v.gain == pytest.approx((W - W2)**2 / 4, rel=1e-10)


def test_triplet_reflects_three_measurements_through_their_mean():
    X = data()
    F = Recorder(curved)
    v = cal.Calibration(X).variance(F, "triplet")
    P = np.array(F.points[6:])
    assert v.evaluations == len(F.points) == 9
    i, = [list(t) for t in itertools.combinations(range(6), 3) if np.allclose(P.sum(0), X[list(t)].sum(0), rtol=1e-12)]
    key = lambda A: A[np.argsort(A[:, 0])]
    np.testing.assert_allclose(key(P), key(2 * X[i].mean(0) - X[i]), rtol=1e-12)
    y = curved(X)
    W, W2 = s2(y), s2(np.r_[curved(P), np.delete(y, i)])
    assert v.value == pytest.approx((W + W2) / 2, rel=1e-13) and v.gain == pytest.approx((W - W2)**2 / 4, rel=1e-10)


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
        assert v.evaluations == len(F.points) == 3 * n
        P = np.array(F.points).reshape(3, n, d)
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
        assert v.value == pytest.approx(W.mean(), rel=1e-12) and v.gain == pytest.approx(2 / 3 * s2(W), rel=1e-9)


def test_one_fresh_block_has_the_gain_of_a_pair_of_variances():
    v = cal.Calibration(data()).variance(one(curved), "blocks", seed=1)
    W = s2(v.outputs)
    assert v.evaluations == 12 and v.gain == pytest.approx((2 * (v.value - W))**2 / 4)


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
            c.variance(F, method, seed=seed, outputs=np.zeros(5))
            total = int(round(np.sum(F.points, axis=0)[0]))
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
    found = [{round(cal.Calibration(r).variance(np.exp, "triplet", seed=s).value, 10) for s in range(200)}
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
    W = s2(np.exp(np.array(P)))
    assert v.value == pytest.approx(W.mean()) and v.spread == pytest.approx(np.std(W[1:], ddof=1))
    assert np.sqrt(s2(W) / 101) > v.value * np.sqrt(2 / 49)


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
    assert [costs[m] for m in ("direct", "pair", "triplet", "blocks")] == [6, 8, 9, 12]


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
    assert rows["blocks"].settings == {"blocks": 2} and rows["blocks"].evaluations == 18
    assert not {r.method: r for r in c.options(budget=8).rows}["triplet"].available
    assert "budget" in {r.method: r for r in c.options(budget=8).rows}["triplet"].note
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
    with pytest.raises(ec.InputError, match="at least 2 measurements"):
        cal.Calibration(X[:1])
    for bad in ([[1.0, 1.0], [1.0, 1.0]], [[1.0, 0.3], [0.2, 1.0]], np.diag([1.0, -1.0]), np.diag([1.0, 0.0])):
        with pytest.raises(ec.InputError, match="symmetric and positive definite"):
            cal.Calibration(X, shape=bad)
    v = np.array([1.0, 1 / 3])
    with pytest.raises(ec.InputError, match="positive definite"):
        cal.Calibration(X, shape=np.outer(v, v))
    assert cal.Calibration(X, shape=np.diag([1.0, 1e-24])).d == 2                  # units, not a singular matrix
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
    for method, new in (("direct", 0), ("pair", 2), ("triplet", 3), ("blocks", 6)):
        F = Recorder(curved)
        v = c.variance(F, method, outputs=curved(X), seed=2)
        assert v.evaluations == len(F.points) == new
        assert v.value == pytest.approx(c.variance(one(curved), method, seed=2).value, rel=1e-14)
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
        assert c.variance(F, method, vectorized=True, seed=9).value == pytest.approx(
            c.variance(one(curved), method, seed=9).value, rel=1e-13)
    assert seen[0] == (2, 6) and (2, 2) in seen
    with pytest.raises(ec.InputError, match="last axis"):
        c.variance(lambda x: 1.0, vectorized=True)


def test_a_series_of_numbers_gives_numbers_to_the_function():
    x = np.array([1.1, 0.9, 1.3, 0.8])
    got = []
    v = cal.Calibration(x).variance(lambda t: got.append(t) or t**2, "triplet", seed=1)
    assert all(type(t) is float for t in got) and v.evaluations == 7
    column = cal.Calibration(x[:, None]).variance(lambda t: float(t[0])**2, "triplet", seed=1)
    assert column.value == v.value
    w = cal.Calibration(x).variance(np.square, "blocks", vectorized=True, seed=1)
    assert w.value == pytest.approx(cal.Calibration(x).variance(lambda t: t * t, "blocks", seed=1).value)


def test_several_outputs_are_treated_one_by_one():
    X = data()
    c = cal.Calibration(X, shape=np.eye(2))
    G = lambda x: np.array([[square(x), curved(x)], [affine(x), 0.0]])
    for method in ("direct", "pair", "triplet", "blocks"):
        v = c.variance(G, method, seed=6)
        a, b = (c.variance(one(f), method, seed=6) for f in (square, curved))
        assert v.value.shape == (2, 2) and v.outputs.shape == (6, 2, 2) and v.evaluations == a.evaluations
        np.testing.assert_allclose(v.value[0], [a.value, b.value], rtol=1e-13)
        if method != "direct":
            np.testing.assert_allclose(v.gain[0], [a.gain, b.gain], rtol=1e-9)
        assert v.value[1, 1] == 0.0 and "\n" in str(v)
        w = c.variance(G, method, seed=6, outputs=[G(x) for x in X])            # one row per measurement
        np.testing.assert_allclose(w.value, v.value, rtol=1e-13)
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
        assert c.variance(F, method, seed=1).value[0] == pytest.approx(
            cal.Calibration(kept, shape=np.eye(2)).variance(one(square), method, seed=1).value, rel=1e-14)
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
    v = [c.variance(one(curved), "blocks", seed=s).value for s in (7, 7, np.random.SeedSequence(7), (7, 1), None)]
    assert v[0] == v[1] == v[2] and len({v[0], v[3], v[4]}) == 3


def test_the_numbers_read_on_a_calibration():
    X = data()
    c, g = cal.Calibration(X), cal.Calibration(X, shape=C2)
    np.testing.assert_allclose(c.mean, X.mean(0))
    np.testing.assert_allclose(c.cov, np.cov(X.T), rtol=1e-13)
    R = X - X.mean(0)
    np.testing.assert_allclose(g.cov, np.sum(R @ np.linalg.inv(C2) * R) / 10 * C2, rtol=1e-13)
    assert (c.n, c.d) == (6, 2) and "6 measurements" in repr(c) and "2" in repr(c)
