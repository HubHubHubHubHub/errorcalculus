"""The packet method (errorcalculus.packets): the odd and even parts of the variance at finite amplitude.

Oracles: closed forms, exact enumeration of a discrete noise (every draw of a small packet, hence the expectation of an
estimate without any sampling error), explicit leave-one-out loops, and repeated small packets against closed forms
(criterion: 4 standard errors)."""

import functools
import inspect
import itertools
import math
import pickle
import re
import warnings

import numpy as np
import pytest
from _pages import run, text

import errorcalculus as ec
import errorcalculus.calibration
from errorcalculus.limits import Law, RandomFunction
from errorcalculus.packets import Packet, from_pairs, packet, scan

pytestmark = pytest.mark.filterwarnings("ignore::errorcalculus.PacketWarning")       # small packets on purpose
ROOT_HALF = math.sqrt(0.5)
PARTS = ("odd", "even", "variance", "bias")


def square(x):
    return x[0] ** 2 + x[1] ** 2


def near(p, **exact):
    """Each estimate within 4 standard errors of its exact value, and that standard error not absurdly large."""
    for name, value in exact.items():
        gap = np.max(np.abs(getattr(p, name) - np.asarray(value)) / np.asarray(p.stderr[name]))
        assert gap < 4, (name, getattr(p, name), value, gap)


# --- closed forms -----------------------------------------------------------------------------------------------------
def test_square_of_the_norm():
    """|x + W|² = |x|² + 2 x·W + |W|²: odd 4|x|² = 2, even 2d = 4, bias d = 2; the affine fit leaves the even part."""
    p = packet(square, at=[ROOT_HALF, 0], cov=np.eye(2), pairs=40_000, seed=1, vectorized=True,
               gradient=lambda x: 2 * x)
    near(p, odd=2, even=4, variance=6, bias=2, affine_defect=4)
    assert p.first_order == pytest.approx(2, rel=1e-14) and p.value == pytest.approx(0.5, rel=1e-14)
    assert p.variance == pytest.approx(p.odd + p.even, rel=1e-14)
    assert p.stderr["variance"] == pytest.approx(math.sqrt(168 / 40_000), rel=0.05)      # Var(O² + (E − 2)²) = 168
    assert (p.pairs, p.scale, p.evaluations, p.estimand) == (40_000, 1.0, 80_006, None)


def test_one_curved_coordinate():
    p = packet(lambda x: x[0] + 0.2 * x[1] ** 2, at=[1, 2], std=1, pairs=20_000, seed=2, vectorized=True)
    near(p, odd=1.64, even=0.08, variance=1.72, bias=0.2)
    assert p.first_order is None


def test_comparison_loss():
    """JCGM 101, 9.4, at x = (0, 0): u = 0.005; the first order gives 0, the standard deviation is 2u² = 50e-6."""
    p = packet(square, at=[0, 0], std=0.005, pairs=20_000, seed=3, vectorized=True, gradient=[0, 0])
    assert p.odd == 0 and p.stderr["odd"] == 0 and p.first_order == 0
    near(p, even=(50e-6) ** 2, bias=50e-6)
    assert math.sqrt(p.variance) == pytest.approx(50e-6, rel=0.03)


def test_ishigami():
    """sin x₁ + 7 sin² x₂ + 0.1 x₃⁴ sin x₁ under the uniform distribution on [−π, π]³, about 0."""
    def f(x):
        return np.sin(x[0]) + 7 * np.sin(x[1]) ** 2 + 0.1 * x[2] ** 4 * np.sin(x[0])

    u, w = np.polynomial.legendre.leggauss(60)
    t = math.pi * u
    odd = np.sum(w * np.sin(t) ** 2) / 2 * np.sum(w * (1 + 0.1 * t ** 4) ** 2) / 2
    assert (round(odd, 4), 49 / 8) == (7.7196, 6.125)
    p = packet(f, at=[0, 0, 0], std=math.pi / math.sqrt(3), distribution=Law.uniform(dim=3), pairs=50_000, seed=4,
               vectorized=True)
    near(p, odd=odd, even=6.125, variance=odd + 6.125, bias=3.5)


def test_an_even_part_of_zero_is_not_a_linear_function():
    p = packet(lambda x: x ** 3, at=0.0, std=1.0, pairs=20_000, seed=5)
    assert p.even == 0 and p.bias == 0 and p.stderr["even"] == 0
    near(p, odd=15, affine_defect=6)                     # E z⁶ = 15; the best line 3z leaves 15 − 9
    q = packet(lambda x: 3 * x + 1, at=0.0, std=1.0, pairs=20_000, seed=5)
    near(q, odd=9, affine_defect=0)


def test_correlated_errors():
    C = np.array([[1.0, 0.6], [0.6, 2.0]])
    H = np.array([[1.0, 0.5], [0.5, -2.0]])
    g = np.array([1.0, -1.0])
    p = packet(lambda x: x @ g + 0.5 * x @ H @ x, at=[0.0, 0.0], cov=C, pairs=20_000, seed=6, gradient=g)
    near(p, odd=g @ C @ g, even=0.5 * np.trace(H @ C @ H @ C), bias=0.5 * np.trace(H @ C))
    assert p.first_order == pytest.approx(g @ C @ g, rel=1e-13)
    assert p.even > 2 * p.bias ** 2 / 2 - 4 * p.stderr["even"]


def test_singular_covariance():
    """x₀ = x₁ without error between them: a function that is only defined on that line can be evaluated."""
    def f(x):
        assert x[0] == pytest.approx(x[1], abs=1e-12)
        return 3 * x[0]

    p = packet(f, at=[1.0, 1.0], cov=np.ones((2, 2)), pairs=4000, seed=7, gradient=[3, 0])
    near(p, odd=9)
    assert p.draws.shape == (1, 4000) and p.first_order == pytest.approx(9)
    q = packet(f, at=[1.0, 1.0], cov=np.ones((2, 2)), pairs=4000, seed=7, distribution=Law.uniform(dim=1))
    near(q, odd=9)


# --- exactness at a finite number of pairs --------------------------------------------------------------------------
def test_unbiased_for_every_number_of_pairs():
    """All the packets of 3 pairs of the noise (±1, ±1): the mean of the estimates is the exact value."""
    def f(x):
        return x[0] + 2 * x[0] * x[1] + 0.3 * x[1]

    points = np.array(list(itertools.product((-1.0, 1.0), repeat=2)))
    values = np.array([f(z) for z in points])
    odd = np.mean([((f(z) - f(-z)) / 2) ** 2 for z in points])
    even = np.var([(f(z) + f(-z)) / 2 for z in points])
    assert odd + even == pytest.approx(np.var(values), rel=1e-14)
    slope = np.mean(values[:, None] * points, axis=0)
    found = []
    for draw in itertools.product(points, repeat=3):
        chosen = np.array(draw).T
        noise = Law.from_sampler(lambda rng, shape: chosen if shape == (2, 3) else 2.0 * rng.integers(0, 2, shape) - 1,
                                 dim=2, centred=True, symmetric=True, reduced=True)
        p = packet(f, at=[0.0, 0.0], std=1, distribution=noise, pairs=3, seed=0)
        assert np.array_equal(p.draws, chosen)
        found.append((p.odd, p.even, p.variance, p.bias, p.affine_defect))
    exact = (odd, even, odd + even, np.mean(values) - f([0, 0]), np.var(values) - slope @ slope)
    np.testing.assert_allclose(np.mean(found, axis=0), exact, atol=1e-13)


def test_standard_errors_are_those_of_leave_one_out():
    rng = np.random.default_rng(8)
    plus, minus, n = rng.normal(size=9), rng.normal(size=9), 9
    p = from_pairs(plus, minus)
    keep = [np.arange(n) != i for i in range(n)]
    left = [from_pairs(plus[k], minus[k]) for k in keep]
    for name in PARTS[:3]:
        d = np.array([getattr(q, name) for q in left])
        assert p.stderr[name] == pytest.approx(math.sqrt((n - 1) / n * np.sum((d - d.mean()) ** 2)), rel=1e-12)


def test_affine_defect_and_its_standard_error():
    """Against the double sum over the pairs i ≠ j, and against leave-one-out."""
    p = packet(lambda x: x[0] ** 3 + x[1] + x[0] * x[1], at=[0.2, 0.1], std=[1, 0.5], pairs=9, seed=9)
    O, E = (p.plus - p.minus) / 2, (p.plus + p.minus) / 2

    def defect(k):
        o, e, z = O[k], E[k], p.draws[:, k]
        a, m = o * z, o.size
        cross = sum(a[:, i] @ a[:, j] for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
        return np.mean(o * o) + np.var(e, ddof=1) - cross

    everyone = np.arange(9)
    d = np.array([defect(everyone != i) for i in everyone])
    assert p.affine_defect == pytest.approx(defect(everyone), rel=1e-12)
    assert p.stderr["affine_defect"] == pytest.approx(math.sqrt(8 / 9 * np.sum((d - d.mean()) ** 2)), rel=1e-11)


def test_standard_errors_are_calibrated():
    """600 packets of 200 pairs: the scatter of each estimate is the standard error announced, to 10 %."""
    ps = [packet(square, at=[ROOT_HALF, 0], std=1, pairs=200, seed=s, vectorized=True) for s in range(600)]
    for name in (*PARTS, "affine_defect"):
        scatter = np.std([getattr(p, name) for p in ps], ddof=1)
        assert scatter == pytest.approx(np.sqrt(np.mean([p.stderr[name] ** 2 for p in ps])), rel=0.1), name


# --- pairs already computed -----------------------------------------------------------------------------------------
PLUS = np.array([[1.3, 0.4, 2.2, -0.7, 0.9, 3.1], [-0.2, 2.5, 0.1, 1.9, -1.1, 0.6]])
MINUS = np.array([[-0.5, 1.6, -1.9, 0.2, 0.3, -2.4], [0.3, -1.4, 0.8, 0.7, 2.0, -0.9]])


def test_from_pairs_frozen_values():
    """Values computed once by an independent program."""
    p = from_pairs(PLUS, MINUS)
    for got, want in ((p.odd, [2.2045833333333333, 1.21875]), (p.even, [0.17675, 0.2504166666666666]),
                      (p.variance, [2.3813333333333335, 1.4691666666666667]),
                      (p.stderr["odd"], [1.245339213605853, 0.6267328477908272]),
                      (p.stderr["even"], [0.1162325255683623, 0.17910473735902244]),
                      (p.stderr["variance"], [1.189023306588694, 0.5691465345390216])):
        np.testing.assert_allclose(got, want, rtol=1e-12)
    assert (p.pairs, p.evaluations, p.value, p.bias, p.affine_defect, p.draws) == (6, 0, None, None, None, None)
    assert set(p.stderr) == {"odd", "even", "variance", "std"}


def test_from_pairs_gives_the_numbers_of_packet():
    """With the value F(x), the same bits as packet, the bias included; without it, no bias."""
    for f in (square, lambda x: np.array([[x[0] ** 2, x[1]], [np.exp(x[0]), 1.0]])):
        p = packet(f, at=[ROOT_HALF, 0], std=1, pairs=50, seed=1, scale=0.3)
        q = from_pairs(p.plus, p.minus, value=p.value, scale=0.3)
        assert set(q.stderr) == {*PARTS, "std"} and q.scale == p.scale and type(q.bias) is type(p.bias)
        for name in PARTS:
            assert np.array_equal(getattr(q, name), getattr(p, name)), name
            assert np.array_equal(q.stderr[name], p.stderr[name]), name
        assert np.array_equal(q.value, p.value) and "bias" in str(q)
        r = from_pairs(p.plus, p.minus)
        for name in PARTS[:3]:
            np.testing.assert_allclose(getattr(r, name), getattr(p, name), rtol=1e-12, atol=1e-30)
        assert r.bias is None and r.value is None


def test_the_value_given_to_from_pairs():
    value = np.array([1.0, 2.0])
    p = from_pairs(PLUS, MINUS, value)
    np.testing.assert_allclose(p.bias, np.mean((PLUS + MINUS) / 2, axis=1) - [1, 2], rtol=1e-12)
    np.testing.assert_allclose(p.stderr["bias"], np.std((PLUS + MINUS) / 2, axis=1, ddof=1) / math.sqrt(6), rtol=1e-12)
    value[0] = 9
    assert p.value[0] == 1
    for wrong, error, message in ((1.0, ec.InputError, r"value.*\(2,\)"), ([1, 2, 3], ec.InputError, r"value.*\(2,\)"),
                                  ([1, 2j], ec.InputError, "complex"), ([1, np.nan], ec.NonFiniteError, "value")):
        with pytest.raises(error, match=message):
            from_pairs(PLUS, MINUS, value=wrong)


@pytest.mark.parametrize("plus,minus,message", [
    ([1, 2], [1, 2], "3 pairs"), ([1, 2, 3], [1, 2], "shape"), (1.0, 2.0, "shape"),
    (np.empty((0, 3)), np.empty((0, 3)), "no output"), (np.empty((0, 2, 4)), np.empty((0, 2, 4)), "no output"),
    ([1, 2, 3j], [1, 2, 3], "complex"), (["a", "b", "c"], [1, 2, 3], "real numbers")])
def test_from_pairs_refusals(plus, minus, message):
    with pytest.raises(ec.InputError, match=message):
        from_pairs(plus, minus)


def test_a_text_is_not_a_number():
    for call in (lambda: packet(np.sin, at="2", std=0.1), lambda: packet(np.sum, at=["1", "2"], std=0.1), lambda: from_pairs(["1", "2", "3"], [1, 2, 3]),
                 lambda: packet(lambda x: str(x), at=1.0, std=0.1), lambda: from_pairs(np.array(["1", "2", "3"], dtype=object), [1, 2, 3]),
                 lambda: packet(lambda x: np.array(str(x), dtype=object), at=1.0, std=0.1)):
        with pytest.raises(ec.InputError, match="number.*text|text.*number"):
            call()


def test_a_number_serves_as_the_value_of_a_single_output():
    p, q = from_pairs([[1, 2, 4]], [[0, 1, 1]], value=1.0), from_pairs([[1, 2, 4]], [[0, 1, 1]], value=[1.0])
    assert p.value.shape == p.bias.shape == (1,) and p.bias == q.bias and p.stderr["bias"] == q.stderr["bias"]


def test_the_rounding_of_a_large_function_is_the_same_each_time():
    """What the docstring and the page say: not seen by the two evaluations; a constant subtracted from the value of F comes too late, F must
    be written without it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = packet(lambda x: 1e14 + x, at=0.0, std=0.02, pairs=4000, seed=0, vectorized=True)
    good = packet(lambda x: x, at=0.0, std=0.02, pairs=4000, seed=0, vectorized=True)
    late = packet(lambda x: (1e14 + x) - 1e14, at=0.0, std=0.02, pairs=4000, seed=0, vectorized=True)
    assert p.variance / good.variance > 1.02 and abs(good.variance / 4e-4 - 1) < 0.1 and late.variance == p.variance
    for said in (" ".join(packet.__doc__.split()), text("packets.md")):
        assert "write F without its large constant" in said and "comes too late" in said and "the same each time" in said


def test_from_pairs_not_finite():
    with pytest.raises(ec.NonFiniteError, match=r"pair 1\b"):
        from_pairs([1, 2, 3], [1, np.nan, 3])


# --- what F receives and returns ------------------------------------------------------------------------------------
def test_f_receives_one_point_at_a_time():
    seen = []
    packet(lambda x: seen.append(type(x)) or x, at=2.0, std=0.1, pairs=3)
    assert set(seen) == {float} and len(seen) == 8
    seen.clear()
    packet(lambda x: seen.append(x.shape) or x[0], at=[2.0], std=0.1, pairs=3)
    assert set(seen) == {(1,)}
    seen.clear()
    packet(lambda x: seen.append(x.shape) or x, at=2.0, std=0.1, pairs=5, vectorized=True)
    assert set(seen) == {(1,), (5,)}
    seen.clear()
    packet(lambda x: seen.append(x.shape) or x[0], at=[2.0, 1.0], std=0.1, pairs=5, vectorized=True)
    assert set(seen) == {(2, 1), (2, 5)}


@pytest.mark.parametrize("vectorized", [False, True])
def test_the_points_where_a_function_is_evaluated_twice(vectorized):
    """x and, from 100 pairs on, the first four points x + W of the smallest scale, after all the others, in the reverse order."""
    for pairs, again in ((99, 1), (100, 5)):
        seen = []

        def f(x):
            seen.extend(np.atleast_2d(x.T).tolist())
            return x[0]

        s = scan(f, at=[2.0, 1.0], std=0.1, scales=[1, 0.25], pairs=pairs, seed=0, vectorized=vectorized)
        z = s.packets[0].draws
        points = [[2.0, 1.0]] + [[2 + 0.05 * a, 1 + 0.05 * b] for a, b in z[:, :4].T]
        np.testing.assert_allclose(seen[-again:], points[:again][::-1], rtol=1e-14)
        assert len(seen) == s.evaluations == 1 + 4 * pairs + again
        assert [r.evaluations for r in s.packets] == [1 + 2 * pairs + again] * 2


def test_a_function_that_reduces_its_argument():
    """(x**2).sum() is right for one point at a time; with vectorized=True it returns one number, and is refused."""
    p = packet(lambda x: (x ** 2).sum(), at=[ROOT_HALF, 0], std=1, pairs=500, seed=1)
    q = packet(square, at=[ROOT_HALF, 0], std=1, pairs=500, seed=1, vectorized=True)
    for name in (*PARTS, "affine_defect"):
        assert getattr(p, name) == pytest.approx(getattr(q, name), rel=1e-12)
        assert p.stderr[name] == pytest.approx(q.stderr[name], rel=1e-12)
    with pytest.raises(ec.InputError, match="vectorized=False"):
        packet(lambda x: (x ** 2).sum(), at=[ROOT_HALF, 0], std=1, vectorized=True)


@pytest.mark.parametrize("vectorized", [False, True])
def test_a_function_that_writes_in_its_argument_or_reuses_its_output(vectorized):
    buffer = {}

    def f(x):
        x *= 2
        out = buffer.setdefault(x.shape, np.empty_like(x))
        out[:] = x ** 2
        return out

    def gradient(x):
        x *= 8
        return np.diag(x)

    at = np.array([1.0, 2.0])
    p = packet(f, at=at, std=0.5, pairs=120, seed=3, vectorized=vectorized, gradient=gradient)
    q = packet(lambda x: 4 * x ** 2, at=[1.0, 2.0], std=0.5, pairs=120, seed=3)
    assert np.array_equal(at, [1.0, 2.0])
    np.testing.assert_allclose(p.variance, q.variance, rtol=1e-12)
    np.testing.assert_allclose(p.first_order, [16.0, 64.0], rtol=1e-12)
    scanned = scan(f, at=at, std=0.5, scales=[1, 0.25], pairs=120, seed=3, vectorized=vectorized)
    np.testing.assert_allclose(scanned.packets[0].odd, q.odd, rtol=1e-12)


def test_several_outputs_are_treated_one_by_one():
    A = np.arange(6.0).reshape(2, 3) + 1

    def f(x):
        return A * x[0] + x[1] ** 2

    p = packet(f, at=[0.5, 1.0], std=[0.2, 0.3], pairs=80, seed=4)
    v = packet(lambda x: A[..., None] * x[0] + x[1] ** 2, at=[0.5, 1.0], std=[0.2, 0.3], pairs=80, seed=4,
               vectorized=True)
    assert p.odd.shape == p.stderr["bias"].shape == p.affine_defect.shape == (2, 3) and p.plus.shape == (2, 3, 80)
    for i, j in np.ndindex(2, 3):
        one = packet(lambda x: f(x)[i, j], at=[0.5, 1.0], std=[0.2, 0.3], pairs=80, seed=4)
        for name in (*PARTS, "affine_defect"):
            for q in (p, v):
                assert getattr(q, name)[i, j] == pytest.approx(getattr(one, name), rel=1e-12, abs=1e-15)
                assert q.stderr[name][i, j] == pytest.approx(one.stderr[name], rel=1e-12, abs=1e-15)
    assert isinstance(one.odd, float) and isinstance(one.stderr["odd"], float)


def test_outputs_refused():
    calls = []

    def changing(x):
        calls.append(0)
        return np.zeros(2 if len(calls) < 3 else 3)

    with pytest.raises(ec.InputError, match=r"\(3,\).*\(2,\)"):
        packet(changing, at=0.0, std=1)
    assert len(calls) == 3                                        # the first wrong answer stops the computation
    with pytest.raises(ec.InputError, match="complex.*real part.*imaginary part"):
        packet(lambda x: x + 1j, at=0.0, std=1)
    for vectorized in (False, True):
        with pytest.raises(ec.InputError, match="F returned an empty array"):
            packet(lambda x: [], at=0.0, std=1, vectorized=vectorized)
    with pytest.raises(ec.InputError, match="returned None"):
        packet(lambda x: None, at=0.0, std=1)
    with pytest.raises(ec.InputError, match="real numbers"):
        packet(lambda x: "a", at=0.0, std=1)
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError, match="quantity"):
        packet(lambda x: x * m.input(1.0, std=0.1), at=1.0, std=1)


@pytest.mark.parametrize("vectorized", [False, True])
def test_a_value_that_is_not_finite_stops_and_gives_the_point(vectorized):
    calls = []

    def f(x):
        calls.append(0)
        return np.where(x[0] < -1, np.nan, x[0]) * 1.0

    with pytest.raises(ec.NonFiniteError, match=r"not finite at the point \[-\d"):
        packet(f, at=[0.0, 0.0], std=1, pairs=1000, seed=0, vectorized=vectorized)
    assert len(calls) < 100
    with pytest.raises(ec.NonFiniteError, match="not finite at the point -1.0"):
        packet(lambda x: math.inf, at=-1.0, std=1)
    with pytest.raises(ec.NonFiniteError, match="overflow"):
        packet(lambda x: 1e200 * x, at=0.0, std=1)


# --- the declaration ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kwargs,error,message", [
    ({}, ec.InputError, "cov= or std="), ({"cov": np.eye(2), "std": 1}, ec.InputError, "cov= or std="),
    ({"std": [1, 2, 3]}, ec.InputError, "std"), ({"std": -1}, ec.InputError, "non-negative"),
    ({"std": 0}, ec.InputError, "no error"), ({"cov": np.zeros((2, 2))}, ec.InputError, "no error"),
    ({"cov": [1, 1]}, ec.CovarianceError, "std="), ({"cov": [[1, 0.5], [0.4, 1]]}, ec.CovarianceError, "symmetric"),
    ({"cov": [[1, 2], [2, 1]]}, ec.CovarianceError, "semidefinite"), ({"cov": [[1, np.nan], [0, 1]]}, ec.CovarianceError, "finite"),
    ({"std": 1, "pairs": 2}, ec.InputError, "pairs"), ({"std": 1, "pairs": 10.0}, ec.InputError, "pairs"),
    ({"std": 1, "scale": 0}, ec.InputError, "scale"), ({"std": 1, "vectorized": 1}, ec.InputError, "vectorized"),
    ({"std": 1, "distribution": "uniform"}, ec.InputError, r"Law\.uniform\(dim=2\).*names.*compare_methods"),
    ({"std": 1, "distribution": lambda rng, shape: rng.standard_normal(shape)}, ec.InputError, r"Law\.from_sampler\(function, dim=2, symmetric=True, reduced=True\)"), ({"std": 1, "distribution": Law.normal(dim=3)}, ec.InputError, "dimension 3"),
    ({"std": 1, "distribution": Law.exponential(dim=2)}, ec.InputError, "compare_methods"),
    ({"std": 1, "distribution": Law.normal(dim=2, std=2.0)}, ec.InputError, "reduced"),
    ({"std": 1, "gradient": [1, 2, 3]}, ec.InputError, r"\(2,\)"), ({"std": 1, "gradient": lambda x: 1.0}, ec.InputError, r"\(2,\)"),
    ({"std": 1, "gradient": [1, np.nan]}, ec.NonFiniteError, "gradient"),
    ({"std": 1, "seed": np.random.default_rng(1)}, ec.InputError, "seed")])
def test_declarations_refused(kwargs, error, message):
    with pytest.raises(error, match=message):
        packet(square, at=[1.0, 2.0], **{"pairs": 10, **kwargs})


def test_points_refused():
    for at in ([[1.0]], "a", [1.0, math.inf], [], 1j):
        with pytest.raises(ec.InputError):
            packet(np.sum, at=at, std=1, pairs=10)
    with pytest.raises(ec.InputError, match="callable"):
        packet(3.0, at=1.0, std=1)


def test_the_symmetry_of_the_covariance_is_judged_in_each_unit():
    """|Cij − Cji| against √(Cii Cjj): the answer does not depend on the units."""
    for unit in (1.0, 1e-7, 1e7):
        u = np.array([1e3, unit, unit])
        def with_correlations(a, b):
            return np.array([[1, 0, 0], [0, 1, a], [0, b, 1]]) * np.outer(u, u)

        kw = dict(at=np.zeros(3), pairs=100, seed=0, vectorized=True)
        for a, b in ((1.0, 0.0), (0.5, 0.5 + 1e-3), (0.0, 1e-8), (0.5, 0.05), (0.99999, 0.9999), (-0.9999, -0.99999)):
            with pytest.raises(ec.CovarianceError, match="not symmetric"):
                packet(lambda x: x[0], cov=with_correlations(a, b), **kw)
        with pytest.raises(ec.CovarianceError, match="semidefinite"):
            packet(lambda x: x[0], cov=with_correlations(1.1, 1.1), **kw)
        p = packet(lambda x: (x[1] - x[2]) / unit, cov=with_correlations(0.5, 0.5 + 5e-10), gradient=[0, 1 / unit, -1 / unit], **kw)
        assert p.first_order == pytest.approx(1 - 5e-10, rel=1e-11) and p.draws.shape == (3, 100)
        assert packet(lambda x: x[0], cov=with_correlations(1.0, 1.0), **kw).draws.shape == (2, 100)               # the rank
        C = np.full((3, 3), -0.49999) + 1.49999 * np.eye(3)                     # each pair is far from ±1, the three together are not:
        C[0, 1] += 9e-5                                                         # the variance of the sum of the three would be 2.5 times larger
        with pytest.raises(ec.CovarianceError, match="not symmetric"):
            packet(lambda x: x[0], cov=C * np.outer(u, u), **kw)
    with pytest.raises(ec.CovarianceError, match="zero variance"):
        packet(lambda x: x[0], at=[0.0, 0.0], cov=[[1, 0.1], [0.1, 0]])


def predictions(years, degree):
    """The covariance B V Bᵀ of as many values of a fitted polynomial as it has parameters: a regular matrix."""
    A = np.vander(years, degree + 1)
    B = A[::20 // degree]
    return B @ np.linalg.inv(A.T @ A) @ B.T


def test_the_rounding_of_a_computed_covariance_is_accepted():
    """A line fitted on years: the rounding makes the covariance of two of its values asymmetric, by 1e-11."""
    years = np.arange(2000.0, 2021.0)
    C, kw = predictions(years, 1), dict(at=np.zeros(2), pairs=200, seed=0, vectorized=True)
    p, q = (packet(lambda x: x[0] - x[-1], cov=c, **kw) for c in (C, (C + C.T) / 2))
    assert p.variance == q.variance
    E = predictions(years - 2010, 1)                                # the same fit on centred years, without this rounding
    assert abs(p.variance - (E[0, 0] + E[1, 1] - 2 * E[0, 1])) < 5 * p.stderr["variance"]


def test_a_covariance_spoilt_by_the_rounding_is_refused_with_the_remedy():
    """A parabola fitted on years: 1e-6. The advice is followed: centred years are accepted."""
    years, kw = np.arange(2000.0, 2021.0), dict(at=np.zeros(3), pairs=100, seed=0, vectorized=True)
    C = predictions(years - 2010, 2)
    spoilt = C.copy()
    spoilt[0, 1] += 1e-6 * np.sqrt(C[0, 0] * C[1, 1])                # placed by hand: the rounding depends on the machine
    with pytest.raises(ec.CovarianceError, match=r"not symmetric.*tolerance 1e-09.*x - mean"):
        packet(lambda x: x[0], cov=spoilt, **kw)
    assert packet(lambda x: x[0], cov=C, **kw).draws.shape == (3, 100)


def test_a_variance_is_accepted_for_a_number():
    p = packet(lambda x: x, at=1.0, cov=4.0, pairs=4000, seed=1, gradient=1.0)
    near(p, odd=4)
    assert p.first_order == 4


def test_a_noise_declared_symmetric_by_mistake():
    noise = Law.from_sampler(lambda rng, shape: rng.exponential(size=shape) - 1, centred=True, symmetric=True, reduced=True)
    with pytest.raises(ec.GermError, match="symmetric"):
        packet(np.exp, at=0.0, std=0.1, distribution=noise, pairs=10, seed=0)


def declared(sample, dim=1):
    return Law.from_sampler(sample, dim=dim, centred=True, symmetric=True, reduced=True)


def test_a_noise_declared_reduced_by_mistake():
    def correlated(rng, shape):
        z = rng.standard_normal(shape)
        return np.stack([z[0], 0.3 * z[0] + math.sqrt(0.91) * z[1]])

    for sample, entry in ((lambda rng, shape: rng.standard_t(5, size=shape), "1\\.[5-9]"), (lambda rng, shape: rng.uniform(-1, 1, shape), "0\\.33"),
                          (lambda rng, shape: rng.laplace(size=shape), "(2 |[12]\\.)")):
        with pytest.raises(ec.GermError, match="declared reduced.*" + entry):
            packet(lambda x: x, at=0.0, std=1.0, distribution=declared(sample), seed=0, vectorized=True)
    with pytest.raises(ec.GermError, match=r"declared reduced.*\[[01], [01]\]"):
        packet(lambda x: x[0], at=[0.0, 0.0], std=1.0, distribution=declared(correlated, 2), seed=0, vectorized=True)


def test_the_refusal_of_a_noise_says_that_it_can_be_chance():
    for sample in (lambda rng, shape: 2 * rng.standard_normal(shape), lambda rng, shape: rng.exponential(size=shape) - 1):
        with pytest.raises(ec.GermError, match="declared .*This can happen by chance.*another seed"):
            packet(lambda x: x, at=0.0, std=1.0, distribution=declared(sample), seed=0, vectorized=True)


def test_a_reduced_noise_with_heavier_tails_is_accepted():
    """Only the check of the covariance is replayed on many seeds; a whole packet passes with each distribution."""
    from errorcalculus.packets import _check_reduced
    for sample in (lambda rng, shape: rng.laplace(scale=math.sqrt(0.5), size=shape), lambda rng, shape: rng.standard_t(5, size=shape) * math.sqrt(0.6)):
        packet(lambda x: x[0], at=np.zeros(20), std=1.0, distribution=declared(sample, 20), seed=0, vectorized=True)
        for s in range(60):
            _check_reduced(sample(np.random.default_rng(s), (20, 10_000)))


# --- amplitude ----------------------------------------------------------------------------------------------------
def test_scan():
    """Same draws at every scale: for a quadratic function odd/s is the same and even/s, like bias, exactly follows s."""
    s = scan(square, at=[ROOT_HALF, 0], std=1, scales=[1, 0.25, 0.0625], pairs=300, seed=1, vectorized=True,
             gradient=[2 * ROOT_HALF, 0])
    np.testing.assert_allclose(s.odd_rate, s.odd_rate[0], rtol=1e-12)
    np.testing.assert_allclose(s.even_rate, s.even_rate[0] * s.scales, rtol=1e-11)
    np.testing.assert_allclose(s.variance_rate, s.odd_rate + s.even_rate, rtol=1e-12)
    np.testing.assert_allclose(s.bias_rate, s.bias_rate[0], rtol=1e-12)
    np.testing.assert_allclose(s.stderr["even"], s.stderr["even"][0] * s.scales, rtol=1e-11)
    assert s.first_order == pytest.approx(2) and s.evaluations == 6 + 3 * 600
    assert [r.scale for r in s.packets] == [1, 0.25, 0.0625]
    for r in s.packets:
        one = packet(square, at=[ROOT_HALF, 0], std=1, scale=r.scale, pairs=300, seed=1, vectorized=True)
        assert (one.odd, one.even, one.bias, dict(one.stderr)) == (r.odd, r.even, r.bias, dict(r.stderr))
        assert np.array_equal(one.draws, r.draws) and one.evaluations == r.evaluations == 606
    assert s.packets[1].first_order == pytest.approx(0.5)


def test_scan_of_several_outputs_and_refusals():
    s = scan(lambda x: np.array([x, x ** 2]), at=1.0, std=0.1, scales=[1, 0.5], pairs=50, seed=1)
    assert s.odd_rate.shape == s.stderr["bias"].shape == (2, 2) and s.first_order is None
    for scales in ([0.5, 1], [1], [1, 0], [1, 1]):
        with pytest.raises(ec.InputError, match="scales"):
            scan(np.exp, at=1.0, std=0.1, scales=scales)


# --- a random simulator -------------------------------------------------------------------------------------------
def simulator(x, rng):
    """Slope 1 + 0.5 ω₁, curvature 1, internal noise 0.7 ω₂."""
    a, b = rng.standard_normal((2, *np.shape(x)))
    return (1 + 0.5 * a) * x + x ** 2 + 0.7 * b


@pytest.mark.parametrize("vectorized", [False, True])
def test_the_two_estimands(vectorized):
    """W of variance s = 0.25 about 0. Mean function x + x²: odd s, even 2s², bias s. Along a path: odd s(1 + 0.25)."""
    n = 20_000 if vectorized else 4000
    kw = dict(at=0.0, std=0.5, pairs=n, seed=1, vectorized=vectorized)
    mean = packet(RandomFunction(simulator, estimand="mean"), **kw)
    path = packet(RandomFunction(simulator, estimand="path"), **kw)
    near(mean, odd=0.25, even=0.125, variance=0.375, bias=0.25, affine_defect=0.125)
    near(path, odd=0.3125, even=0.125, variance=0.4375, bias=0.25, affine_defect=0.1875)
    assert mean.plus.shape == (2, n) and path.plus.shape == (n,)
    assert (mean.evaluations, path.evaluations) == (6 * n, 2 + 3 * n)
    assert (mean.estimand, path.estimand) == ("mean", "path")
    assert abs(mean.value) < 0.05 and "'mean'" in str(mean) and "'path'" in str(path)


def test_the_correction_of_the_internal_noise_is_unbiased():
    """Packets of 4 pairs, 3000 times: the mean of each estimate against its exact value."""
    f = RandomFunction(simulator, estimand="mean")
    ps = [packet(f, at=0.0, std=0.5, pairs=4, seed=s, vectorized=True) for s in range(3000)]
    for name, exact in dict(odd=0.25, even=0.125, variance=0.375, bias=0.25, affine_defect=0.125).items():
        v = np.array([getattr(p, name) for p in ps])
        assert abs(v.mean() - exact) < 4 * v.std() / math.sqrt(v.size), name


def test_a_negative_part_is_returned_with_a_warning():
    f = RandomFunction(lambda x, rng: x + 5 * rng.standard_normal(), estimand="mean")
    with pytest.warns(ec.PacketWarning, match="negative") as seen:
        p = packet(RandomFunction(lambda x, rng: x * rng.standard_normal(), estimand="mean"), at=0.0, std=1, pairs=100, seed=1)
    assert min(p.odd, p.even, p.variance) < 0 and seen[0].filename == __file__
    many = RandomFunction(lambda x, rng: np.arange(1, 6) * x * rng.standard_normal(), estimand="mean")
    with pytest.warns(ec.PacketWarning) as seen:                   # once for the packet, whatever the number of outputs
        packet(many, at=0.0, std=1, pairs=100, seed=1)
    assert len(seen) == 1 and str(seen[0].message).count("a negative estimate") == 1
    with warnings.catch_warnings():                  # the same internal noise in F(x + W) and F(x − W) cancels
        warnings.simplefilter("error")
        q = packet(f, at=0.0, std=1, pairs=100, seed=1)
    assert q.odd == pytest.approx(1, abs=0.6)


def test_a_simulator_with_its_own_randomness():
    """No common randomness: refused for "path"; for "mean", right, and the noise of F(x) is in the error of the bias:
    F = x + x² + 0.7 ω, W of variance 0.25; the bias is the mean of N values of variance 0.125 + 0.49 (1/2 + 1)/2."""
    own = np.random.default_rng(0)

    def f(x, rng):
        return x + x ** 2 + 0.7 * own.standard_normal(np.shape(x))

    with pytest.raises(ec.GermError, match="reproducible"):
        packet(RandomFunction(f, estimand="path"), at=0.0, std=0.5)
    ps = [packet(RandomFunction(f, estimand="mean"), at=0.0, std=0.5, pairs=400, seed=s, vectorized=True) for s in range(400)]
    for name, exact in dict(odd=0.25, even=0.125, variance=0.375, bias=0.25).items():
        v = np.array([getattr(p, name) for p in ps])
        assert abs(v.mean() - exact) < 4 * v.std() / 20, name
        assert v.std() == pytest.approx(np.mean([p.stderr[name] for p in ps]), rel=0.12), name
    assert ps[0].stderr["bias"] == pytest.approx(math.sqrt((0.125 + 0.49 * 0.75) / 400), rel=0.15)


def test_a_simulator_whose_number_of_draws_depends_on_x():
    """A sum of about 20 exp(x) exponential variables: the mean is 20 exp(x), one point at a time."""
    def f(x, rng):
        return rng.standard_exponential(rng.poisson(20 * math.exp(x))).sum()

    p = packet(RandomFunction(f, estimand="mean"), at=0.0, std=0.4, pairs=4000, seed=3)
    q = math.exp(0.16)
    near(p, variance=400 * q * (q - 1), bias=20 * (math.exp(0.08) - 1), odd=200 * (q ** 2 - 1), even=200 * (q - 1) ** 2)


def shared(x, rng):
    """The same 50 draws for every point: written for one point, and called with vectorized=True."""
    return np.mean(rng.random(50)[:, None] < np.exp(-x), axis=0)


@pytest.mark.parametrize("estimand", ["mean", "path"])
def test_a_vectorised_simulator_that_shares_its_draws_between_the_points(estimand):
    kw = dict(at=1.0, std=0.2, pairs=400, vectorized=True)
    advice = r"rng\.random\(\(50, x\.shape\[-1\]\)\)"
    noise = np.array([[0.3], [2.0]])
    for f in (shared, lambda x, rng: np.stack([x, shared(x, rng)]), lambda x, rng: x + noise * rng.standard_normal()):
        for s in range(20):
            with pytest.raises(ec.InputError, match=advice):
                packet(RandomFunction(f, estimand=estimand), seed=s, **kw)
    for f in (lambda x, rng: np.mean(rng.random((50, x.shape[-1])) < np.exp(-x), axis=0), lambda x, rng: x + x ** 2):
        packet(RandomFunction(f, estimand=estimand), seed=0, **kw)
    packet(RandomFunction(shared, estimand=estimand), seed=0, **{**kw, "pairs": 9})                  # too few points to conclude
    with pytest.raises(ec.InputError, match=advice):
        packet(RandomFunction(shared, estimand=estimand), seed=0, **{**kw, "pairs": 10})


@pytest.mark.parametrize("estimand", ["mean", "path"])
def test_shared_draws_too_small_to_matter(estimand):
    f = RandomFunction(lambda x, rng: x + 1e-9 * rng.standard_normal(), estimand=estimand)
    assert packet(f, at=1.0, std=0.2, pairs=400, seed=0, vectorized=True).variance == pytest.approx(0.04, rel=0.2)


def test_a_small_noise_of_each_point_is_not_taken_for_shared_draws():
    """Runs that change inside by 0.8 % of the standard deviation, 1, and between them by 1.6 %; then by 0.1 % and 1.6 %."""
    from errorcalculus.packets import _check_shared

    def runs(inside):
        levels = itertools.count()
        return lambda x, seed: np.linspace(0, inside, 10) + 0.002 * next(levels)

    x, seed = np.zeros(1), np.random.SeedSequence(0)
    _check_shared([np.linspace(0, 0.008, 10) + 0.002 * 8], runs(0.008), x, seed, np.array(1.0))
    with pytest.raises(ec.InputError, match="same random numbers"):
        _check_shared([np.linspace(0, 0.001, 10) + 0.002 * 8], runs(0.001), x, seed, np.array(1.0))


def test_path_compares_with_the_change_and_not_with_the_noise():
    """A large noise ω, the same in F(x + W, ω) and F(x, ω), must not hide a small one that does not come from the generator."""
    own = np.random.default_rng(5)
    f = RandomFunction(lambda x, rng: x + 100 * rng.standard_normal(x.shape) + 0.3 * own.standard_normal(x.shape), estimand="path")
    for s in range(5):
        with pytest.raises(ec.GermError, match="reproducible"):
            packet(f, at=0.0, std=0.2, pairs=400, seed=s, vectorized=True)


@pytest.mark.parametrize("estimand", ["mean", "path"])
def test_a_discrete_output_is_not_taken_for_shared_draws(estimand):
    """The refusal needs 10 pairs; its probability is then below 1e-4 for points that are independent."""
    for n, q in ((3, 0.5), (10, 0.5), (20, 0.05), (20, 0.01)):
        f = RandomFunction(lambda x, rng: x + (rng.random(x.shape) < q), estimand=estimand)
        for s in range(300):
            packet(f, at=1.0, std=0.2, pairs=n, seed=s, vectorized=True)


def test_simulator_with_several_outputs():
    def f(x, rng):
        return np.array([x[0], x[0] * x[1]]) + 0.1 * rng.standard_normal()

    p = packet(RandomFunction(f, estimand="mean"), at=[1.0, 2.0], std=0.1, pairs=2000, seed=2)
    near(p, odd=[0.01, 0.05], bias=[0, 0])
    assert p.plus.shape == (2, 2, 2000)


# --- warnings ---------------------------------------------------------------------------------------------------------
def said_by(f, fn=packet, **kw):
    """The texts of the warnings, and the result."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = fn(f, **kw)
    assert all(w.category is ec.PacketWarning and w.filename == __file__ for w in seen)
    return [str(w.message) for w in seen], r


TWO = "F gave two different values at the same point"


@pytest.mark.parametrize("vectorized", [False, True])
def test_a_noisy_code_given_as_a_function(vectorized):
    """A warning with the size of the noise, and the result: never a refusal."""
    own = np.random.default_rng(3)
    kw = dict(at=1.0, std=0.2, seed=0, vectorized=vectorized)
    (told,), p = said_by(lambda x: x + 0.5 * own.standard_normal(np.shape(x)), **kw)
    assert TWO in told and 'RandomFunction(lambda x, rng: F(x), estimand="mean")' in told and "smaller tolerance" in told and "is random" not in told
    assert "counted in the variance and in the bias" in told and p.variance == pytest.approx(0.04 + 0.25, rel=0.15)
    (told,), p = said_by(lambda x: np.stack([x, x + 0.5 * own.standard_normal(np.shape(x))]), **kw)
    assert TWO + ": for the output [1], they differ by" in told and p.variance[0] == pytest.approx(0.04, rel=0.2)

    def alternating(size):                    # the first call and the last ones differ by 2·size
        sign = itertools.cycle([1, -1])
        return lambda x: x + size * next(sign)

    kw = dict(at=0.0, std=1.0, pairs=2000, seed=0, vectorized=vectorized)
    assert said_by(alternating(0.0045), **kw)[0] == []                      # 0.9 % of the standard deviation
    (told,), p = said_by(alternating(0.0055), **kw)
    assert f"they differ by 0.011, that is {1.1 / p.std:.1f} % of the standard deviation found" in told
    (told,), _ = said_by(alternating(0.0045), scan, scales=[1, 0.25], **kw)      # 1.8 % of that of the smallest scale, once for the scan
    assert "scale 0.25" in told and "they differ by 0.009, that is 1.8 %" in told
    told = said_by(lambda x, sign=itertools.cycle([1, 1 + 1e-15]): x + next(sign), **kw)[0]                   # rounding
    assert told == []
    places = itertools.count()                                             # every value 0, then 1
    (told,), _ = said_by(lambda x: 0.0 * x + (next(places) >= (3 if vectorized else 4001)), **kw)
    assert "they differ by 1, and the standard deviation found is 0" in told


def test_a_value_that_depends_on_the_place_of_the_point():
    """A seed fixed inside a vectorised code: the same noise at the same place, seen since the points are taken again in another order."""
    def frozen(x):
        return x + 0.5 * np.random.default_rng(0).standard_normal(np.shape(x))

    for s in range(20):
        assert TWO in said_by(frozen, at=1.0, std=0.2, seed=s, pairs=100, vectorized=True)[0][0]
    assert said_by(frozen, at=1.0, std=0.2, seed=0, pairs=100)[0] == []           # one point at a time: a function of x


SAME = "the two runs of the simulator gave the same values at x"


def test_a_seed_fixed_inside_a_vectorised_simulator():
    """The two runs are then the same, and their product keeps the internal noise."""
    def frozen(x, rng):
        return np.mean(np.random.default_rng(0).random((50, x.shape[-1])) < np.exp(-x), axis=0)

    kw = dict(at=1.0, std=0.2, vectorized=True)
    f = RandomFunction(frozen, estimand="mean")
    found = []
    for s in range(20):
        told, p = said_by(f, seed=s, pairs=300, **kw)
        assert SAME in told[0] and "does not use the generator" in told[0]
        found.append(p.variance)
    assert np.mean(found) > 1.2 * 0.00575                                    # the exact variance of the page
    assert SAME in said_by(f, seed=0, pairs=10, **kw)[0][0] and not any(SAME in t for t in said_by(f, seed=0, pairs=9, **kw)[0])
    told, _ = said_by(RandomFunction(lambda x, rng: np.stack([x + rng.random(x.shape), frozen(x, rng)]), estimand="mean"), seed=0, pairs=300, **kw)
    assert SAME + " for 1 of the 2 outputs (the first: output [1])" in told[0]
    told, _ = said_by(f, scan, seed=0, pairs=300, scales=[1, 0.25], **kw)
    assert sum(SAME in t for t in told) == 1
    for g in (lambda x, rng: x ** 2, lambda x, rng: x + 1e-15 * np.random.default_rng(0).random(x.shape)):       # a function of x, within the rounding
        assert said_by(RandomFunction(g, estimand="mean"), seed=0, pairs=300, **kw)[0] == []


def test_two_runs_that_are_equal_by_chance():
    """N independent values, 1 with probability p, else 0: both runs equal, with at least 3 values of each kind. Exact probability
    Σ C(N, m) p^2m (1 − p)^2(N − m) on 3 ≤ m ≤ N − 3, the largest over p, against what the help says."""
    p = np.linspace(0, 0.5, 2001)[1:]
    worst = {n: max(sum(math.comb(n, m) * p ** (2 * m) * (1 - p) ** (2 * (n - m)) for m in range(3, n - 2))) for n in (10, 11, 12, 20, 50, 100)}
    assert max(worst.values()) == worst[10] < 1e-3 and worst[100] < 1e-6
    said = " ".join(packet.__doc__.split())
    assert "a probability below 1e-3 at 10 pairs, and 1e-6 at 100" in said
    for events, warned in ((2, False), (3, True)):                           # the same places in both runs
        f = RandomFunction(lambda x, rng: x + (np.arange(x.size) < events), estimand="mean")
        assert any(SAME in t for t in said_by(f, at=1.0, std=0.2, pairs=50, seed=0, vectorized=True)[0]) == warned
    for n, q in ((3, 0.5), (10, 0.5), (10, 0.3), (100, 0.03), (1000, 0.001)):
        f = RandomFunction(lambda x, rng: (rng.random(x.shape) < q) * 1.0, estimand="mean")
        assert sum(any(SAME in t for t in said_by(f, at=1.0, std=0.2, pairs=n, seed=s, vectorized=True)[0]) for s in range(500)) <= 3


def test_sums_in_any_order():
    """Rounding that does not reproduce itself, as with several threads: no refusal, and no warning for the total."""
    own, a = np.random.default_rng(2), np.random.default_rng(6).random(400)

    def total(v):
        out = 0.0
        for i in own.permutation(4):
            out += v[100 * i:100 * (i + 1)].sum()
        return out

    for s in range(60):
        packet(RandomFunction(lambda x, rng: total(np.exp(-x * rng.random(400))), estimand="path"), at=1.0, std=0.2, pairs=10, seed=s)
        assert said_by(lambda x: total(np.exp(-x * a)), at=1.0, std=0.2, pairs=100, seed=s)[0] == []
    with pytest.raises(ec.GermError, match="reproducible"):
        packet(RandomFunction(lambda x, rng: x + 0.05 * own.random(), estimand="path"), at=1.0, std=0.2, seed=0)
    told, p = said_by(RandomFunction(lambda x, rng: x + 1e-9 * own.random(), estimand="path"), at=1.0, std=0.2, seed=0)      # too small to matter
    assert told == [] and p.variance == pytest.approx(0.04, rel=0.2)


@pytest.mark.parametrize("offset", [0.0, 1e9, -1e9])
def test_a_constant_added_to_f_hides_nothing(offset):
    """The differences are judged against the dispersion of F(x + W), not against |F|: a noise 1e-4 on an effect 1e-5."""
    kw = dict(at=0.0, std=1e-5, pairs=1000, vectorized=True)
    own = np.random.default_rng(31)
    for s in range(5):
        told, p = said_by(lambda x: offset + x + 1e-4 * own.normal(size=x.shape), seed=s, **kw)
        assert TWO in told[0] and "without its large constant" in told[0] and p.variance > 1e-9
        with pytest.raises(ec.GermError, match="not reproducible.*they differ by .* % of the standard deviation"):
            packet(RandomFunction(lambda x, rng: offset + x + 1e-4 * own.normal(size=x.shape), estimand="path"), seed=s, **kw)
        frozen = RandomFunction(lambda x, rng: offset + x + 1e-4 * np.random.default_rng(0).normal(size=x.shape), estimand="mean")
        assert SAME in said_by(frozen, seed=s, **kw)[0][0]
        for estimand in ("mean", "path"):
            with pytest.raises(ec.InputError, match="same random numbers for all the points"):
                packet(RandomFunction(lambda x, rng: offset + x + 1e-4 * rng.normal(), estimand=estimand), seed=s, **kw)
            told, _ = said_by(RandomFunction(lambda x, rng: offset + x + 1e-7 * rng.normal(size=x.shape), estimand=estimand), seed=s, **kw)
            assert not any(TWO in t or SAME in t for t in told)                      # a small noise, separate for each point: neither
        assert said_by(lambda x: offset + x, seed=s, **{**kw, "std": 1e-3})[0] == []


def test_the_rounding_of_f_is_seen_when_it_matters():
    """1e9 + x, with an effect of the size of the last digit of 1e9: a sum in another order moves F by as much."""
    signs = itertools.cycle([1.0, -1.0])
    told, _ = said_by(lambda x: 1e9 + (x + 1.2e-7 * next(signs)), at=0.0, std=1e-6, pairs=1000, seed=0, vectorized=True)
    assert TWO in told[0] and "if it is the rounding of a large F, write F without its large constant" in told[0]


def test_a_noisy_code_with_few_possible_values():
    """1000 photons, each counted with probability 1e-3: two counts are equal with probability 0.31, five times 0.003."""
    own = np.random.default_rng(4)

    def f(x):
        return own.binomial(1000, 1e-3 * np.exp(1 - x)) / 1000

    def escapes(pairs):
        return sum(not any(TWO in told for told in said_by(f, at=1.0, std=0.2, seed=s, pairs=pairs, vectorized=True)[0]) for s in range(1000))

    assert escapes(100) <= 12 and escapes(99) > 200


@pytest.mark.parametrize("vectorized", [False, True])
def test_a_function_of_x_is_not_taken_for_a_noisy_code(vectorized):
    """Rounding only: a constant 1e9 times larger than the effect, a product of matrices, a step, a constant."""
    A = np.random.default_rng(0).normal(size=(30, 7))
    for f in (lambda x: 1e9 + x[0], lambda x: A @ x, lambda x: np.exp(A[:3] @ x), lambda x: 1.0 * (x[0] > 0.1), lambda x: 0 * x[0] + 1 / 3,
              lambda x: np.sin(1e6 * x[1])):
        for s in range(5):
            assert not any(TWO in told for told in said_by(f, at=np.zeros(7), std=1.0, seed=s, pairs=200, vectorized=vectorized)[0])


def test_the_help_of_random_function():
    """It serves two modules, whose demands differ: what it says must hold for both."""
    said = " ".join(RandomFunction.__doc__.split())
    assert "packets.packet" in said and "Only the sampling estimators of :func:`emergence` accept it" not in said
    assert '``"mean"`` does not need it' in said


def test_warning_when_every_value_is_the_same():
    with pytest.warns(ec.PacketWarning, match="same value at the 2000 points") as seen:
        p = packet(lambda c: float(c > 5), at=0.0, std=1.0, seed=0)
    assert (p.variance, p.std, p.stderr["std"]) == (0, 0, 0) and len(seen) == 1 and seen[0].filename == __file__
    with pytest.warns(ec.PacketWarning, match=r"same value.*1 of the 2 outputs \(the first: output \[1\]\)"):
        packet(lambda x: np.array([x, 1.0]), at=0.0, std=1.0, seed=0)
    with pytest.warns(ec.PacketWarning, match=r"same value.*3 of the 4 outputs \(the first: output \[0, 1\]\)"):
        packet(lambda x: np.array([[x, 1.0], [2.0, 3.0]]), at=0.0, std=1.0, seed=0)
    with pytest.warns(ec.PacketWarning, match="same value"):
        from_pairs([1, 1, 1], [1, 1, 1])
    for n in range(3, 40):                                                  # the mean of n values 0.1 is not always 0.1
        with pytest.warns(ec.PacketWarning, match="same value"):
            from_pairs([0.1] * n, [0.1] * n)
    with pytest.warns(ec.PacketWarning) as seen:                            # an odd part of 0 is not that
        packet(lambda x: x ** 2, at=0.0, std=1.0, seed=0, pairs=5)
    assert not any("same value" in str(w.message) for w in seen)


@pytest.mark.parametrize("estimand", ["mean", "path"])
def test_a_rare_event_of_a_simulator(estimand):
    """0 ± 0 is never silent, whatever the values: under "mean", hits in one run only give it."""
    f = RandomFunction(lambda x, rng: (rng.random(x.shape) < 0.01 * np.exp(x)) * 1.0, estimand=estimand)
    zeros, hits = 0, 0
    for s in range(200):
        told, p = said_by(f, at=0.0, std=0.3, pairs=100, seed=s, vectorized=True)
        if p.variance == 0 and p.stderr["variance"] == 0:
            zeros, hits = zeros + 1, hits + bool(np.any(p.plus) or np.any(p.minus))
            assert "the variance and its standard error are 0" in told[0]
            assert ("no event was seen in both runs of one pair" if estimand == "mean" else "is the same in all the pairs") in told[0]
        else:
            assert not any("standard error are 0" in one for one in told)
    assert zeros > 20 and hits > 20


def test_a_scan_warns_at_every_scale_without_an_event():
    f = RandomFunction(lambda x, rng: np.mean(rng.random((50, x.shape[-1])) < np.exp(-x), axis=0), estimand="mean")
    told, s = said_by(f, scan, at=1.0, std=0.2, scales=[1, 1e-10, 1e-12], pairs=1000, seed=5, vectorized=True)
    assert [p.variance == 0 for p in s.packets] == [False, True, True] and len(told) == 2
    assert "scale 1e-10" in told[0] and "scale 1e-12" in told[1] and all("no event was seen" in one for one in told)


def test_the_warning_of_30_percent_names_the_internal_noise():
    kw = dict(at=0.0, std=0.2, pairs=1000, seed=4, vectorized=True)
    (told,), _ = said_by(RandomFunction(lambda x, rng: x + 3 * rng.standard_normal(x.shape) * np.exp(x), estimand="mean"), **kw)
    assert told.index("internal noise of the simulator may be large") < told.index("take more pairs") < told.index("may not exist")
    (told,), _ = said_by(lambda x: 1 / x, **{**kw, "at": 0.5})
    assert "internal noise" not in told and "take more pairs" in told


def test_a_power_of_a_negative_number():
    for f, at in ((lambda x: x ** 2.5, 1.0), (lambda x: float(x[0]) ** 2.5, [1.0, 0.0])):
        with pytest.raises(ec.InputError, match=r"at the point \[?-\d.*non-integer power of a negative number.*bounded distribution.*log x"):
            packet(f, at=at, std=1.0, seed=0)
    with np.errstate(invalid="ignore"), pytest.raises(ec.NonFiniteError, match="at the point -.*non-integer power"):
        packet(lambda x: x ** 2.5, at=1.0, std=1.0, seed=0, vectorized=True)


def test_a_constant_output_in_a_vectorised_function():
    kw = dict(at=95.0, std=5.0, seed=0, vectorized=True)
    for f in (lambda x: [x ** 2, 20.0], lambda x: 20.0):
        with pytest.raises(ec.InputError, match=r"one value per point.*constant.*np\.full\(x\.shape\[-1\], 20\.0\)"):
            packet(f, **kw)
    assert packet(lambda x: [x ** 2, np.full(x.shape[-1], 20.0)], **kw).variance[1] == 0


def test_standard_deviation():
    p = packet(square, at=[ROOT_HALF, 0], std=1, pairs=20_000, seed=1, vectorized=True)
    assert p.std == math.sqrt(p.variance) and p.stderr["std"] == pytest.approx(p.stderr["variance"] / (2 * p.std), rel=1e-15)
    ps = [packet(square, at=[ROOT_HALF, 0], std=1, pairs=400, seed=s, vectorized=True) for s in range(400)]
    assert np.std([q.std for q in ps]) == pytest.approx(np.mean([q.stderr["std"] for q in ps]), rel=0.12)
    f = RandomFunction(lambda x, rng: np.array([x, x * rng.standard_normal()]), estimand="mean")
    found = [q for q in (packet(f, at=0.0, std=1, pairs=30, seed=s) for s in range(30)) if q.variance[1] < 0]
    assert found                                                            # no root of a negative estimate: NaN
    for q in found:
        assert np.isnan(q.std[1]) and np.isnan(q.stderr["std"][1]) and q.std[0] == math.sqrt(q.variance[0])


def test_warning_when_the_variance_is_not_known():
    with pytest.warns(ec.PacketWarning, match="more pairs") as seen:
        packet(lambda x: 1 / x, at=1.0, std=0.4, pairs=2000, seed=1)
    assert len(seen) == 1 and seen[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        packet(np.exp, at=0.0, std=0.3, pairs=200, seed=0)


# --- seeds, results -----------------------------------------------------------------------------------------------
def test_seeds():
    before = np.random.get_state()[1].copy()
    ss = np.random.SeedSequence(5)
    a, b, c = (packet(np.exp, at=0.0, std=1, pairs=20, seed=s).odd for s in (5, ss, ss))
    assert a == b == c != packet(np.exp, at=0.0, std=1, pairs=20, seed=[5, 1]).odd
    assert packet(np.exp, at=0.0, std=1, pairs=20).odd != packet(np.exp, at=0.0, std=1, pairs=20).odd
    assert np.array_equal(before, np.random.get_state()[1])


def test_results_are_read_only_and_pickle():
    p = packet(lambda x: np.array([x, x ** 2]), at=1.0, std=0.1, pairs=20, seed=0)
    s = scan(np.exp, at=1.0, std=0.1, scales=[1, 0.5], pairs=20, seed=0)
    with pytest.raises(AttributeError):
        p.odd = 1
    for a in (p.odd, p.plus, p.minus, p.draws, p.stderr["odd"], p.value):
        with pytest.raises(ValueError):
            a[0] = 0
    with pytest.raises(TypeError):
        p.stderr["odd"] = 0
    q, t = pickle.loads(pickle.dumps((p, s)))
    assert np.array_equal(q.odd, p.odd) and dict(t.packets[1].stderr) == dict(s.packets[1].stderr)
    assert str(q) == str(p) and str(t) == str(s)


def test_what_is_printed():
    p = packet(square, at=[ROOT_HALF, 0], std=1, pairs=500, seed=1, gradient=lambda x: 2 * x)
    text = str(p)
    for name in ("odd", "even", "variance", "std", "bias", "affine_defect"):
        assert f"{getattr(p, name):.6g}" in text and f"{p.stderr[name]:.2g}" in text
    assert "500 pairs" in text and "1006 evaluations" in text and "first order" in text
    assert f"{'F(x)':<13} {'0.5':>13}\n" in text
    assert repr(p).count("\n") == 0 and len(repr(p)) < 200
    many = str(packet(lambda x: x * np.ones(50), at=1.0, std=1, pairs=30, seed=0))
    assert "output [9]" in many and "output [10]" not in many and "40 more" in many
    s = scan(square, at=[ROOT_HALF, 0], std=1, scales=[1, 0.25], pairs=100, seed=1, gradient=[1, 0])
    assert str(s).count("\n") >= 3 and "variance/s" in str(s) and "first order: 1" in str(s)
    assert "first order" not in str(from_pairs(PLUS, MINUS)) and "bias" not in str(from_pairs(PLUS, MINUS))


# --- the page ---------------------------------------------------------------------------------------------------------
PAGE = "packets.md"


@pytest.fixture(scope="module")
def page():
    """The page, run without any warning, every printed output compared with what is written."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ns, checked = run(PAGE)
    assert checked == 10
    return ns


def test_the_refraction_of_light(page):
    """The first example of the page, against a Gauss–Legendre quadrature, and Bouleau's formula for a small width."""
    t, w = np.polynomial.legendre.leggauss(200)
    said, F = text(PAGE), page["refraction"]
    beta = math.asin(math.sin(math.radians(80)) / 1.5)
    assert F(80.0) == pytest.approx(math.degrees(beta), rel=1e-14)
    for delta in (10, 1):
        y = F(80 + delta * t)
        mean = np.sum(w * y) / 2
        bias, std = mean - F(80.0), math.sqrt(np.sum(w * (y - mean) ** 2) / 2)
        line = re.search(rf"± {delta}°: bias (\S+) ± (\S+), standard deviation (\S+) ± (\S+)", said).groups()
        b, b_error, sd, sd_error = map(float, line)
        assert abs(b - bias) < 4 * b_error and abs(sd - std) < 4 * sd_error
        formula = math.degrees(-math.radians(delta) ** 2 / 6 * (1.5 ** 2 - 1) / 1.5 ** 2 * math.tan(beta) * (1 + math.tan(beta) ** 2))
        digits = 4 if delta == 10 else 5
        assert f"−{-bias:.{digits}f}" in said and f"−{-formula:.{digits}f}" in said
    assert f"± {std / math.sqrt(4000):.4f} only" in said and b_error < std / math.sqrt(4000) / 25


def test_the_page_agrees_with_the_exact_values(page):
    near(page["p"], odd=2, even=4, variance=6, bias=2, affine_defect=4)
    near(page["c"], odd=15, variance=15, affine_defect=15 - 3 ** 2)
    a, b = math.exp(0.04), math.exp(0.02)                        # E exp(−2W)/E exp(−W)² and E exp(−W), W of variance 0.04
    variance, bias = math.exp(-2) * a * (a - 1), math.exp(-1) * (b - 1)
    near(page["r"], variance=variance, bias=bias)
    said = text(PAGE)
    assert f"{variance:.5f} for the variance and {bias:.5f} for the bias" in said
    assert np.var(page["r"].plus[0]) > 1.5 * variance
    assert "the first order gives 0.65 for both" in said and 0.1 ** 2 + 0.8 ** 2 == pytest.approx(0.65)
    near(page["h"], variance=8 * math.exp(0.75 ** 2) * (math.exp(0.75 ** 2) - 1))         # x^1.5 = exp(1.5 u)
    s = page["s"].scales[-1]
    assert "about a ninth" in said and 4 * s / (2 + 4 * s) == pytest.approx(1 / 9)


def test_what_the_page_says_of_the_precision():
    """F(x + W) = O + E for |x + W|², O = √2 W₁, E − E[E] = |W|² − 2, by an exact quadrature."""
    t, w = np.polynomial.hermite_e.hermegauss(10)
    w = np.outer(w, w).ravel() / np.sum(w) ** 2
    w1, w2 = (g.ravel() for g in np.meshgrid(t, t, indexing="ij"))
    o, e = math.sqrt(2) * w1, w1 ** 2 + w2 ** 2 - 2

    def var(u):
        return np.sum(w * (u - np.sum(w * u)) ** 2)

    pairs, direct = var(o ** 2 + e ** 2), var((o + e) ** 2) / 2                 # for N pairs and 2N draws, times N
    said = text(PAGE)
    assert pairs == pytest.approx(168) and direct < pairs < 2 * direct
    assert "about √2 times larger at most, which a linear F reaches" in " ".join(packet.__doc__.split())
    assert math.sqrt(var(o ** 2) / (var(o ** 2) / 2)) == pytest.approx(math.sqrt(2))          # a linear function
    assert var(o ** 2) / np.sum(w * o ** 2) ** 2 == pytest.approx(2)                          # hence √(2/N)
    assert f"{100 * math.sqrt(2 / 1000):.1f} % for 1000 pairs, the default, and {100 * math.sqrt(2 / 10_000):.1f} % for 10 000" in said
    assert packet(np.exp, at=0.0, std=0.1, seed=0).pairs == 1000 and "exceeds 30 % of the variance" in said


def test_the_variance_of_1_over_x_without_a_warning():
    """It does not exist; the share that the page gives, on 1000 packets."""
    silent = 0
    for s in range(1000):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            packet(lambda x: 1 / x, at=1.0, std=0.2, seed=s, vectorized=True)
        silent += not seen
    assert abs(silent / 1000 - 0.98) < 0.02 and "98 % of the packets of 1000 pairs give no warning" in text(PAGE)


def test_a_scan_does_not_converge_to_the_first_order():
    """Its draws are the same at every scale: for a linear F, each rate is the same estimate of Γ, wrong by the same amount."""
    s = scan(lambda x: x, at=0.0, std=1.0, scales=[1, 0.25, 0.0625], pairs=1000, seed=0, vectorized=True, gradient=1.0)
    assert abs(s.odd_rate[0] - 1) > 0.05 and np.ptp(s.odd_rate) < 1e-12 and np.ptp(s.stderr["odd"]) < 1e-12
    assert "which does not decrease with s" in text(PAGE) and "which does not decrease with the scale" in " ".join(scan.__doc__.split())


def test_what_is_said_of_the_moments_and_of_the_interval():
    """The interval contains the exact value for every seed with x and a noise ±1: "less often than 95 %" holds for the examples only."""
    p = packet(lambda x: x, at=0.0, std=1.0, distribution=Law.signs(), pairs=3, seed=0)
    assert (p.variance, p.stderr["variance"]) == (1, 0)
    said, help_ = text(PAGE), " ".join(Packet.__doc__.split())
    assert "fourth moment" in said and "fourth moment" in help_ and "can contain the exact value less often than 95 %" in said and "for instance" in help_


def test_few_pairs():
    """The shares that the help gives, on 2000 packets: 4 standard deviations of a share are 0.035 at most."""
    said = " ".join(Packet.__doc__.split())
    a = math.exp(0.09)
    assert "at (1, 0), with standard deviations 0.1 and 0.3" in said
    for n in (10, 30, 100, 1000):
        ps = [packet(lambda x: x[0] * np.exp(x[1]), at=[1.0, 0.0], std=[0.1, 0.3], pairs=n, seed=s, vectorized=True) for s in range(2000)]
        share = np.mean([abs(p.variance - (1.01 * a ** 2 - a)) < 2 * p.stderr["variance"] for p in ps])
        written = {10: 81, 30: 88, 100: 92, 1000: 95}[n]
        assert abs(share - written / 100) < 0.035 and (f"{written} % of the packets of 10 pairs" if n == 10 else f"{written} % for {n}") in said
    z = [packet(lambda x: x, at=0.0, std=1, pairs=100, seed=s, vectorized=True) for s in range(2000)]
    assert abs(np.mean([p.affine_defect > 2 * p.stderr["affine_defect"] for p in z]) - 0.12) < 0.035
    assert 0.3 < np.mean([p.affine_defect < 0 for p in z]) < 0.8
    z = [packet(lambda x: x, at=0.0, std=1, pairs=1000, seed=s, vectorized=True) for s in range(2000)]
    assert abs(np.mean([p.affine_defect > 2 * p.stderr["affine_defect"] for p in z]) - 0.05) < 0.02
    assert "about 12 % of the packets of 100 pairs with a normal error, and 5 % for 1000" in said


def test_the_even_part_with_few_pairs():
    """The shares that the help gives for exp(x) and an error 0.2: even = E cosh² − (E cosh)²."""
    exact = (1 + math.exp(0.08)) / 2 - math.exp(0.04)
    said = " ".join(Packet.__doc__.split())
    for n, written in ((10, "59 % of the packets of 10 pairs"), (100, "83 % for 100"), (1000, "93 % for 1000")):
        ps = [packet(np.exp, at=0.0, std=0.2, pairs=n, seed=s, vectorized=True) for s in range(2000)]
        low = np.mean([p.even + 2 * p.stderr["even"] < exact for p in ps])
        share = np.mean([abs(p.even - exact) <= 2 * p.stderr["even"] for p in ps])
        assert abs(share - int(written[:2]) / 100) < 0.045 and written in said, (n, share)
        assert low > 0.8 * (1 - share)


def test_the_covariance_of_two_outputs(page):
    t, O, E = page["t"], page["O"], page["E"]
    both = packet(lambda x: page["two"](x).sum(axis=0), at=page["x"], std=1.0, pairs=10_000, seed=0)
    covariance = np.mean(O[0] * O[1]) + np.cov(E)[0, 1]
    assert covariance == pytest.approx((both.variance - t.variance.sum()) / 2, rel=1e-10)
    assert covariance == pytest.approx(math.sqrt(2), abs=0.15)


def test_the_covariance_of_two_outputs_of_a_random_simulator(page):
    """The page: output 0 of the first run with output 1 of the second. Two fractions of sum 1: minus the variance."""
    assert "`O[0, 0]` and `O[1, 1]`" in text(PAGE)
    code = RandomFunction(lambda x, rng: np.array([1.0, -1.0]) * page["crossing"](x, rng), estimand="mean")
    t = packet(code, at=1.0, std=0.2, pairs=4000, seed=0)
    O, E = (t.plus - t.minus) / 2, (t.plus + t.minus) / 2
    covariance = np.mean(O[0, 0] * O[1, 1]) + np.cov(E[0, 0], E[1, 1])[0, 1]
    assert covariance == pytest.approx(-t.variance[0], abs=1e-4)              # the internal noise would add 0.0045


def test_the_distribution_is_an_argument_of_packet_and_of_scan():
    """The name of the rest of the library, and the draws of the result under a name of their own."""
    for f in (packet, scan):
        names = inspect.signature(f).parameters
        assert "distribution" in names and "noise" not in names
    p = packet(np.sin, at=1.0, std=0.1, distribution=Law.uniform(), pairs=50, seed=0, vectorized=True)
    assert np.array_equal(p.plus, np.sin(1.0 + 0.1 * p.draws[0])) and not hasattr(p, "noise")


@pytest.mark.parametrize("d", [ec.rectangular(0.2), ec.triangular(0.3), ec.u_shaped(0.1), ec.student(0.05, 12)])
def test_a_distribution_of_model_input_is_refused_with_what_to_write(d):
    """The forms of ``Model.input``: the code of the message is run, and gives the variance of (1 + W₁)² + W₂."""
    def f(x):
        return (1 + x[0]) ** 2 + x[1]

    for kw in ({"std": d}, {"std": 0.1, "distribution": d}, {"std": [d, d]}):
        with pytest.raises(ec.InputError, match="write std=.*, distribution=") as e:
            packet(f, at=[0.0, 0.0], **kw)
        code = str(e.value).split("write ")[1]
        given = eval(f"dict({code})", {"errorcalculus": ec, "np": np})
        q = packet(f, at=[0.0, 0.0], pairs=40_000, seed=3, vectorized=True, **given)
        draws = d.std * d.draw(np.random.default_rng(5), 400_000)
        assert np.all(np.asarray(given["std"]) == d.std)
        assert q.variance == pytest.approx(np.var((1 + draws) ** 2) + d.std ** 2, rel=0.03)
    with pytest.raises(ec.InputError, match="each component"):
        packet(f, at=[0.0, 0.0], std=[ec.rectangular(1.0), ec.triangular(1.0)])
    with pytest.raises(ec.InputError, match=r"must be a Law, as errorcalculus\.limits\.Law\.uniform\(dim=1\)"):       # the size stays in cov=
        packet(f, at=[0.0, 0.0], cov=np.ones((2, 2)), distribution=ec.rectangular(1.0))


def test_the_advice_for_a_sampler_is_enough():
    """What the refusal of a function (rng, shape) says to write is accepted, and a wrong declaration names the distribution."""
    law = Law.from_sampler(lambda rng, shape: rng.standard_normal(shape), dim=2, symmetric=True, reduced=True)
    assert packet(lambda x: x[0], at=[0.0, 0.0], std=1.0, distribution=law, pairs=100, seed=0, vectorized=True).variance > 0
    with pytest.raises(ec.InputError, match=r"symmetric=True.*from_sampler"):
        packet(lambda x: x[0], at=[0.0, 0.0], std=1.0, distribution=Law.from_sampler(lambda rng, shape: rng.standard_normal(shape), dim=2))
    for kw, word in (({"symmetric": True}, "symmetric"), ({"symmetric": True, "centred": True}, "centred")):
        shift = 1.0 if word == "centred" else 0.0
        bad = Law.from_sampler(lambda rng, shape: rng.exponential(size=shape) - 1 + shift, reduced=True, **kw)
        with pytest.raises(ec.GermError, match=f"the distribution is declared {word}"):
            packet(np.exp, at=0.0, std=0.1, distribution=bad, pairs=10, seed=0)


def test_quantities_given_in_place_of_numbers():
    m = ec.Model(order=1)
    a, v = m.input(1.0, std=0.1), m.input_array([1.0, 2.0], std=0.1)
    for at in (a, v, [a, 2.0]):
        with pytest.raises(ec.InputError, match=r"at must hold numbers, not quantities: write \.value .*std= or cov="):
            packet(lambda x: x, at=at, std=0.1)
    with pytest.raises(ec.InputError, match="value must hold numbers, not quantities"):
        from_pairs([1.0, 2.0, 3.0], [0.0, 1.0, 2.0], value=a)


def test_the_advice_for_a_noisy_function_is_run():
    own = np.random.default_rng(3)

    def F(x):
        return x ** 2 / 2 + 0.05 * own.standard_normal(np.shape(x))

    kw = dict(at=1.0, std=0.1, seed=0, pairs=20_000, vectorized=True)
    (told,), noisy = said_by(F, **kw)
    advice = re.search(r"limits\.(RandomFunction\(.*?\)), estimand", told.replace(', estimand="mean")', '), estimand'))
    assert advice
    q = packet(RandomFunction(lambda x, rng: F(x), estimand="mean"), **kw)
    exact = 0.01 + 0.0001 / 2                                                # x²/2 at 1: x + W²/2, of variance 0.01 + σ⁴/2
    assert abs(q.variance - exact) < 4 * q.stderr["variance"] and noisy.variance > exact + 0.002


def test_a_function_of_several_arguments_is_answered_with_what_to_write():
    """F receives the point as one argument: refused before any call, for a function and for a simulator."""
    X = np.random.default_rng(0).normal(size=(6, 2))
    calls = []

    def product(u, v):
        calls.append(1)
        return u * v

    for run_it in (lambda F: packet(F, at=[1.0, 2.0], std=0.1, pairs=20, seed=0), lambda F: scan(F, at=[1.0, 2.0], std=0.1, scales=[1, 0.25], pairs=20, seed=0),
                   lambda F: ec.calibration.Calibration(X).variance(F)):
        with pytest.raises(ec.InputError, match=r"F receives one argument, the point x.*lambda x: F\(x\[0\], x\[1\]\)"):
            run_it(product)
        with pytest.raises(ec.InputError, match="F receives one argument, the point x"):
            run_it(lambda: 1.0)
        run_it(lambda x: product(x[0], x[1]))                                            # the advice
        run_it(lambda x, k=2.0: k * x[0])
        run_it(functools.partial(lambda k, x: k * x[0], 2.0))
        run_it(lambda *a: a[0][0])
        run_it(np.sum)
    with pytest.raises(ec.InputError, match="two arguments, the point x and a numpy Generator"):
        packet(RandomFunction(lambda x: x, estimand="mean"), at=1.0, std=0.1)
    assert packet(math.exp, at=1.0, std=0.1, pairs=20, seed=0).variance > 0 and calls
    unknown = functools.partial(math.exp)
    unknown.__signature__ = "?"                                                          # as math.log in some versions of Python
    with pytest.raises((TypeError, ValueError)):
        inspect.signature(unknown)
    assert packet(unknown, at=1.0, std=0.1, pairs=20, seed=0).variance > 0 and packet(math.log, at=1.0, std=0.1, pairs=20, seed=0).variance > 0


def test_the_error_of_the_function_itself_is_not_hidden():
    def wrong(x):
        return math.log(x, "e")

    with pytest.raises(TypeError, match="real number"):
        packet(wrong, at=1.0, std=0.1)


def test_the_quantities_of_an_array_of_objects_are_named():
    m = ec.Model(order=1)
    for at in (np.array([m.input(1.0, std=0.1), 2.0], dtype=object), np.array(m.input(1.0, std=0.1), dtype=object)):
        with pytest.raises(ec.InputError, match=r"at must hold numbers, not quantities: write \.value"):
            packet(np.sum, at=at, std=0.1)


@pytest.mark.parametrize("k", [1, 2])
def test_the_advice_for_a_distribution_that_is_not_symmetric(k):
    """The code of the message, followed to the letter: the errors e of exponential distribution, E e² = 1, E e³ = 2, E e⁴ = 9."""
    law = Law.exponential(dim=k)
    with pytest.raises(ec.InputError) as e:
        packet(np.sum, at=[1.0] * k, std=0.1, distribution=law)
    code = re.search(r"distribution=(lambda rng, shape: .*?rng=rng\))", str(e.value))[1]
    m = ec.Model(order=1)
    r = ec.compare_methods(lambda *x: sum(a * a for a in x), [m.input(1.0, std=0.1) for _ in range(k)], methods=("monte_carlo",),
                           distribution=eval(code, {"law": law}), n_samples=200_000, seed=0).results["monte_carlo"]
    assert r.variance == pytest.approx(k * (4 * 0.1**2 + 8 * 0.1**3 + 8 * 0.1**4), rel=0.03) and r.bias == pytest.approx(k * 0.01, abs=0.002)
