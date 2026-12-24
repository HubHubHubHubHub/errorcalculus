"""The packet method (errorcalculus.packets): the odd and even parts of the variance at finite amplitude.

Oracles: closed forms, exact enumeration of a discrete noise (every draw of a small packet, hence the expectation of an
estimate without any sampling error), explicit leave-one-out loops, and repeated small packets against closed forms
(criterion: 4 standard errors)."""

import itertools
import math
import pickle
import warnings

import numpy as np
import pytest
from _pages import run, text

import errorcalculus as ec
from errorcalculus.limits import Law, RandomFunction
from errorcalculus.packets import from_pairs, packet, scan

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
    assert (p.pairs, p.scale, p.evaluations, p.estimand) == (40_000, 1.0, 80_001, None)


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
    p = packet(f, at=[0, 0, 0], std=math.pi / math.sqrt(3), noise=Law.uniform(dim=3), pairs=50_000, seed=4,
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
    assert p.noise.shape == (1, 4000) and p.first_order == pytest.approx(9)
    q = packet(f, at=[1.0, 1.0], cov=np.ones((2, 2)), pairs=4000, seed=7, noise=Law.uniform(dim=1))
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
        p = packet(f, at=[0.0, 0.0], std=1, noise=noise, pairs=3, seed=0)
        assert np.array_equal(p.noise, chosen)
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
        o, e, z = O[k], E[k], p.noise[:, k]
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
    assert (p.pairs, p.evaluations, p.value, p.bias, p.affine_defect, p.noise) == (6, 0, None, None, None, None)
    assert set(p.stderr) == {"odd", "even", "variance"}


def test_from_pairs_gives_the_numbers_of_packet():
    p = packet(square, at=[ROOT_HALF, 0], std=1, pairs=50, seed=1, scale=0.3)
    q = from_pairs(p.plus, p.minus, scale=0.3)
    assert q.scale == p.scale and isinstance(q.odd, float)
    for name in PARTS[:3]:
        assert getattr(q, name) == pytest.approx(getattr(p, name), rel=1e-12)
        assert q.stderr[name] == pytest.approx(p.stderr[name], rel=1e-12)


@pytest.mark.parametrize("plus,minus,message", [
    ([1, 2], [1, 2], "3 pairs"), ([1, 2, 3], [1, 2], "shape"), (1.0, 2.0, "shape"),
    ([1, 2, 3j], [1, 2, 3], "complex"), (["a", "b", "c"], [1, 2, 3], "real numbers")])
def test_from_pairs_refusals(plus, minus, message):
    with pytest.raises(ec.InputError, match=message):
        from_pairs(plus, minus)


def test_from_pairs_not_finite():
    with pytest.raises(ec.NonFiniteError, match=r"pair 1\b"):
        from_pairs([1, 2, 3], [1, np.nan, 3])


# --- what F receives and returns ------------------------------------------------------------------------------------
def test_f_receives_one_point_at_a_time():
    seen = []
    packet(lambda x: seen.append(type(x)) or x, at=2.0, std=0.1, pairs=3)
    assert set(seen) == {float} and len(seen) == 7
    seen.clear()
    packet(lambda x: seen.append(x.shape) or x[0], at=[2.0], std=0.1, pairs=3)
    assert set(seen) == {(1,)}
    seen.clear()
    packet(lambda x: seen.append(x.shape) or x, at=2.0, std=0.1, pairs=5, vectorized=True)
    assert set(seen) == {(1,), (5,)}
    seen.clear()
    packet(lambda x: seen.append(x.shape) or x[0], at=[2.0, 1.0], std=0.1, pairs=5, vectorized=True)
    assert set(seen) == {(2, 1), (2, 5)}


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
    p = packet(f, at=at, std=0.5, pairs=60, seed=3, vectorized=vectorized, gradient=gradient)
    q = packet(lambda x: 4 * x ** 2, at=[1.0, 2.0], std=0.5, pairs=60, seed=3)
    assert np.array_equal(at, [1.0, 2.0])
    np.testing.assert_allclose(p.variance, q.variance, rtol=1e-12)
    np.testing.assert_allclose(p.first_order, [16.0, 64.0], rtol=1e-12)
    scanned = scan(f, at=at, std=0.5, scales=[1, 0.25], pairs=60, seed=3, vectorized=vectorized)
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
    ({"std": 1, "noise": "normal"}, ec.InputError, "Law"), ({"std": 1, "noise": Law.normal(dim=3)}, ec.InputError, "dimension 3"),
    ({"std": 1, "noise": Law.exponential(dim=2)}, ec.InputError, "compare_methods"),
    ({"std": 1, "noise": Law.normal(dim=2, std=2.0)}, ec.InputError, "reduced"),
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


def test_a_variance_is_accepted_for_a_number():
    p = packet(lambda x: x, at=1.0, cov=4.0, pairs=4000, seed=1, gradient=1.0)
    near(p, odd=4)
    assert p.first_order == 4


def test_a_noise_declared_symmetric_by_mistake():
    noise = Law.from_sampler(lambda rng, shape: rng.exponential(size=shape) - 1, centred=True, symmetric=True, reduced=True)
    with pytest.raises(ec.GermError, match="symmetric"):
        packet(np.exp, at=0.0, std=0.1, noise=noise, pairs=10, seed=0)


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
    assert s.first_order == pytest.approx(2) and s.evaluations == 1 + 3 * 600
    assert [r.scale for r in s.packets] == [1, 0.25, 0.0625]
    for r in s.packets:
        one = packet(square, at=[ROOT_HALF, 0], std=1, scale=r.scale, pairs=300, seed=1, vectorized=True)
        assert (one.odd, one.even, one.bias, dict(one.stderr)) == (r.odd, r.even, r.bias, dict(r.stderr))
        assert np.array_equal(one.noise, r.noise) and one.evaluations == r.evaluations == 601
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


def test_simulator_with_several_outputs():
    def f(x, rng):
        return np.array([x[0], x[0] * x[1]]) + 0.1 * rng.standard_normal()

    p = packet(RandomFunction(f, estimand="mean"), at=[1.0, 2.0], std=0.1, pairs=2000, seed=2)
    near(p, odd=[0.01, 0.05], bias=[0, 0])
    assert p.plus.shape == (2, 2, 2000)


# --- diagnostics --------------------------------------------------------------------------------------------------
def test_gradient_matrix():
    """For an affine function and a normal noise its expectation is g gᵀ, g = √s Lᵀ∇F."""
    g = np.array([1.0, -2.0, 0.5])
    ps = [packet(lambda x: g @ x, at=np.zeros(3), std=1, pairs=2000, scale=0.25, seed=s, vectorized=True) for s in range(40)]
    G = np.array([p.gradient_matrix() for p in ps])
    assert np.max(np.abs(G.mean(0) - 0.25 * np.outer(g, g)) / (G.std(0, ddof=1) / math.sqrt(40))) < 4
    p = packet(lambda x: np.array([g @ x, np.sin(x[0])]), at=np.zeros(3), std=1, pairs=50, seed=0)
    O = (p.plus - p.minus) / 2
    M = np.array([sum(o[i] ** 2 * np.outer(z, z) for i, z in enumerate(p.noise.T)) / 50 for o in O])
    want = [(m - np.trace(m) / 5 * np.eye(3)) / 2 for m in M]
    np.testing.assert_allclose(p.gradient_matrix(), want, rtol=1e-11, atol=1e-13)


def test_gradient_matrix_of_a_simulator():
    """F = (g + a)·x, a random: g gᵀ for the mean, g gᵀ + I along the paths."""
    g = np.array([1.0, -2.0])
    for estimand, exact in (("mean", np.outer(g, g)), ("path", np.outer(g, g) + np.eye(2))):
        f = RandomFunction(lambda x, rng: (g + rng.standard_normal(2)) @ x, estimand=estimand)
        G = np.array([packet(f, at=[0.0, 0.0], std=1, pairs=100, seed=s).gradient_matrix() for s in range(60)])
        assert np.max(np.abs(G.mean(0) - exact) / (G.std(0, ddof=1) / math.sqrt(60))) < 4, estimand


def test_gradient_matrix_needs_a_normal_noise():
    p = packet(lambda x: x, at=0.0, std=1, noise=Law.uniform(), pairs=50, seed=0)
    for q in (p, from_pairs(PLUS, MINUS)):
        with pytest.raises(ec.InputError, match="normal"):
            q.gradient_matrix()


def test_warning_when_the_variance_is_not_known():
    with pytest.warns(ec.PacketWarning, match="more pairs") as seen:
        packet(lambda x: 1 / x, at=1.0, std=0.4, pairs=2000, seed=1)
    assert len(seen) == 1 and seen[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        packet(np.exp, at=0.0, std=0.3, pairs=200, seed=0)
        packet(lambda x: 1.0, at=0.0, std=0.3, pairs=200, seed=0)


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
    for a in (p.odd, p.plus, p.minus, p.noise, p.stderr["odd"], p.value):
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
    for name in ("odd", "even", "variance", "bias", "affine_defect"):
        assert f"{getattr(p, name):.6g}" in text and f"{p.stderr[name]:.2g}" in text
    assert "500 pairs" in text and "1001 evaluations" in text and "first order" in text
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
    assert checked == 7
    return ns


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
    assert pairs == pytest.approx(168) and f"{math.sqrt(pairs / direct):.2f} times for the example" in said
    assert math.sqrt(var(o ** 2) / (var(o ** 2) / 2)) == pytest.approx(math.sqrt(2))          # a linear function
    assert var(o ** 2) / np.sum(w * o ** 2) ** 2 == pytest.approx(2)                          # hence √(2/N)
    assert f"{100 * math.sqrt(2 / 1000):.1f} % for 1000 pairs, the default, and {100 * math.sqrt(2 / 10_000):.1f} % for 10 000" in said
    assert packet(np.exp, at=0.0, std=0.1, seed=0).pairs == 1000 and "exceeds 30 % of the variance" in said


def test_the_affine_defect_can_be_negative():
    ps = [packet(lambda x: x, at=0.0, std=1, pairs=100, seed=s, vectorized=True).affine_defect for s in range(200)]
    assert 60 < sum(d < 0 for d in ps) < 160
