"""One distribution per input, and the interval of the simulation.

Oracles: SciPy (standard deviations, quantiles, distribution functions), closed forms, and the examples 9.2 to 9.5 of JCGM 101:2008
(Supplement 1 to the GUM), whose numbers were read in the document and are written here as constants."""

import copy
import inspect
import math
import pathlib
import pickle
import re
import warnings

import numpy as np
import pytest

import errorcalculus as ec

A = 0.7
MAKERS = {"rectangular": lambda: ec.rectangular(A), "triangular": lambda: ec.triangular(A), "u_shaped": lambda: ec.u_shaped(A),
          "student": lambda: ec.student(A, 5)}


def _scipy(name):
    st = pytest.importorskip("scipy.stats")
    return {"rectangular": st.uniform(-A, 2 * A), "triangular": st.triang(0.5, -A, 2 * A), "u_shaped": st.arcsine(-A, 2 * A),
            "student": st.t(5, scale=A)}[name]


def simulate(f, inputs, **kw):
    return ec.compare_methods(f, inputs, methods=("monte_carlo",), **{"seed": 1, **kw}).results["monte_carlo"]


def shortest_holds(interval, low, high, half_digit=0.0):
    """The ends of the shortest interval, without a standard error: 1 % of its length (their scatter is 0.2 % on the examples below)."""
    gap = half_digit + 0.01 * (high - low)
    return interval.low_stderr is None and interval.high_stderr is None and abs(interval.low - low) <= gap and abs(interval.high - high) <= gap


def holds(interval, low, high, half_digit=0.0, times=4):
    """The published ends, themselves the result of a simulation when half_digit is not 0."""
    n = times * (2 if half_digit else 1)
    return (abs(interval.low - low) <= half_digit + n * interval.low_stderr
            and abs(interval.high - high) <= half_digit + n * interval.high_stderr)


# --- the declaration ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", MAKERS)
def test_the_standard_deviation(name):
    d = MAKERS[name]()
    assert d.std == pytest.approx(_scipy(name).std(), rel=1e-14)
    for order in (1, 2):
        m = ec.Model(order=order)
        x, v = m.input(3.0, std=d, name="x"), m.input_array([1.0, 2.0], std=d)
        assert x.std == d.std and list(v.std) == [d.std, d.std] and x.value == 3.0
        assert dict(ec.contributions(x)) == {"x": d.std ** 2}


def test_repr_and_immutability():
    assert repr(ec.rectangular(2e-6)) == "rectangular(2e-06)" and repr(ec.student(2, 18)) == "student(2.0, 18.0)"
    with pytest.raises(AttributeError):
        ec.triangular(1.0).std = 2.0


def test_a_half_width_of_zero_is_an_exact_input():
    m = ec.Model(order=2)
    x = m.input(3.0, std=ec.rectangular(0.0), bias=0.0)
    assert x.std == 0.0 and m.sources == ()


@pytest.mark.parametrize("call, words", [
    (lambda m: ec.rectangular(-1.0), "half_width"), (lambda m: ec.u_shaped(math.inf), "half_width"), (lambda m: ec.triangular("a"), "half_width"),
    (lambda m: ec.student(-1.0, 5), "scale"), (lambda m: ec.student(1.0, 2), "greater than 2"), (lambda m: ec.student(1.0, math.nan), "df"),
    (lambda m: ec.student(1.0, math.inf), "df"),
    (lambda m: m.input(1.0, std=ec.rectangular(1.0), variance=1.0), "exactly one"),
    (lambda m: m.input_array([1.0], std=ec.rectangular(1.0), variance=1.0), "exactly one"),
    (lambda m: m.input(1.0, variance=ec.rectangular(1.0)), r"write std=ec.rectangular\(1.0\)"),
    (lambda m: m.input_array([1.0, 2.0], std=[ec.rectangular(1.0), 0.1]), r"for different ones.*errorcalculus.array\(\[m.input"),
    (lambda m: m.input_array([1.0, 2.0], std=ec.rectangular(np.array([1.0, 2.0]))), r"half_width.*errorcalculus.array\(\[m.input"),
    (lambda m: ec.student([1.0, 2.0], 5), r"scale.*errorcalculus.array\(\[m.input"),
    (lambda m: m.input_array([1.0, 2.0], std=["a", 0.1]), "std / variance must be an array of real numbers"),
    (lambda m: m.correlated([1.0, 2.0], cov=ec.rectangular(1.0)), "jointly normal"),
    (lambda m: m.correlated([1.0, 2.0], std=[ec.rectangular(1.0), 0.1], corr=[[1, 0.5], [0.5, 1]]), "jointly normal"),
    (lambda m: m.complex_input(1j, std=ec.rectangular(1.0), pseudo_variance=0), "std must be a real number")])
def test_refusals_of_a_declaration(call, words):
    m = ec.Model(order=2)
    with pytest.raises(ec.InputError, match=words):
        call(m)
    assert m.inputs == () and m.sources == ()


@pytest.mark.parametrize("order", [1, 2])
def test_degrees_of_freedom_given_twice_are_refused(order):
    """Student's t holds its own; the other distributions accept df, and the advice of the message gives the interval of Student's t."""
    m = ec.Model(order=order)
    for call in (lambda: m.input(1.0, std=ec.student(0.3, 5), df=5), lambda: m.input_array([1.0, 2.0], std=ec.student(0.3, 5), df=9)):
        with pytest.raises(ec.InputError, match=r"given twice.*std=0.3, df=5; .*std=student\(0.3, 5\) without df="):
            call()
    assert m.inputs == () and m.sources == ()
    assert m.input(1.0, std=0.3, df=5).interval(0.95).half_width == pytest.approx(0.3 * 2.570581836, rel=1e-8)
    assert m.input(1.0, std=ec.student(0.3, 5)).df == math.inf and m.input(1.0, std=ec.rectangular(0.3), df=8).df == 8


def test_an_input_shows_its_distribution():
    """repr of the input, copies included; not of a derived quantity, nor of an input given by a number."""
    m1, m = ec.Model(order=1), ec.Model(order=2)
    x, v = m.input(1.0, std=ec.rectangular(0.3), name="x"), m.input_array([1.0, 2.0], std=ec.student(1, 4))
    assert repr(x) == f"Quantity(value=1.0, std={x.std!r}, bias=0.0, distribution=rectangular(0.3))" and "rectangular" in repr(m.inputs[0])
    assert repr(m1.input(1.0, std=ec.u_shaped(2))) == f"Quantity(value=1.0, std={2 / math.sqrt(2)!r}, distribution=u_shaped(2.0))"
    assert "distribution=student(1.0, 4.0)" in repr(v[1]) and "distribution=rectangular(0.3)" in repr(pickle.loads(pickle.dumps(x)))
    for q in (x + 1.0, 2 * x, m.input(1.0, std=0.1), m.input(1.0, std=ec.rectangular(0.0)), *m.correlated([1.0], cov=[[1.0]])):
        assert "distribution" not in repr(q)
    assert "distribution" not in str(x)


def test_an_array_shows_the_distributions_of_its_elements():
    """One if it is common to them all, else a list with the shape of the values; nothing for the other arrays, whose repr is unchanged."""
    m1, m = ec.Model(order=1), ec.Model(order=2)
    v = m.input_array([1.0, 2.0], std=ec.triangular(0.1), bias=0.0)
    assert repr(v) == f"QuantityArray(values=[1.0, 2.0], std=[{v[0].std!r}, {v[1].std!r}], bias=[0.0, 0.0], distribution=triangular(0.1))"
    assert repr(m1.input_array([1.0], std=ec.triangular(0.1))) == f"QuantityArray(values=[1.0], std=[{v[0].std!r}], distribution=triangular(0.1))"
    x, y = m.input(1.0, std=ec.rectangular(0.3)), m.input(1.0, std=0.1)
    assert repr(ec.array([x, y])).endswith("distribution=[rectangular(0.3), None])")
    assert repr(ec.array([[x, y], [v[0], 2 * x]])).endswith("distribution=[[rectangular(0.3), None], [triangular(0.1), None]])")
    plain = m.input_array([1.0, 2.0], std=0.5, bias=0.0)
    assert repr(plain) == "QuantityArray(values=[1.0, 2.0], std=[0.5, 0.5], bias=[0.0, 0.0])"
    for a in (2 * v, plain, ec.array([2 * x, y]), m.correlated([1.0, 2.0], cov=np.eye(2), as_array=True)):
        assert "distribution" not in repr(a)


def test_the_note_names_the_inputs():
    m = ec.Model(order=2)
    a, b = m.input(1.0, std=ec.rectangular(0.3), name="a"), m.input(1.0, std=0.1, name="b")
    v = m.input_array(np.zeros(5), std=ec.triangular(1.0), name="v")

    def note(*x):
        return simulate(lambda *x: x[0] if np.ndim(x[0]) < 2 else x[0][0], list(x), n_samples=400).notes[-1]

    assert "distribution declared: a rectangular(0.3), normal for the others;" in note(b, a)
    assert "distribution declared: a rectangular(0.3);" in note(a)
    assert "distribution declared: a rectangular(0.3), v[0] triangular(1.0), v[1] triangular(1.0) and 3 more, normal for the others;" in note(v, a, b)
    assert "distribution declared: v[0] triangular(1.0), v[1] triangular(1.0), v[2] triangular(1.0), v[3] triangular(1.0);" in note(*v[:4])


def test_a_distribution_is_not_a_number():
    """2 * rectangular(a) would be a number, simulated as a normal error without a message."""
    for wrong in (lambda d: 2 * d, lambda d: d / 2, float, lambda d: math.hypot(d, 1.0)):
        with pytest.raises(TypeError):
            wrong(ec.rectangular(1.0))


# --- the draws ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", MAKERS)
def test_the_draws_follow_the_distribution(name):
    st = pytest.importorskip("scipy.stats")
    seen = []
    x = ec.Model(order=2).input(3.0, std=MAKERS[name](), bias=0.0)
    r = simulate(lambda v: seen.append(v) or v, [x], n_samples=200_000)
    v = np.concatenate(seen[1:]) - 3.0
    assert v.size == 200_000 and st.kstest(v[:100_000], _scipy(name).cdf).pvalue > 1e-3
    if name != "student":
        assert np.max(np.abs(v)) <= A * (1 + 1e-12) and np.max(np.abs(v)) > 0.98 * A
    for level in (0.5, 0.95, 0.99):
        low, high = _scipy(name).interval(level)
        assert holds(r.interval(level), 3 + low, 3 + high)
    assert any("declared" in n and "antithetic" in n for n in r.notes)


def test_each_input_keeps_its_own():
    """A normal input, a rectangular one, an array of U-shaped ones and a correlated pair, in one call and in any order of the arguments."""
    m = ec.Model(order=2)
    n, u = m.input(0.0, std=0.3, bias=0.0), m.input(0.0, std=ec.u_shaped(1.0), bias=0.0)
    pair = m.correlated([0.0, 0.0], cov=[[1.0, 0.6], [0.6, 2.0]], bias=0.0)
    v = m.input_array([0.0, 0.0], std=ec.rectangular(1.0), bias=0.0)
    seen = []
    simulate(lambda *a: seen.append(a) or a[0], [v[1], pair[1], u, n, pair[0], v], n_samples=200_000)
    v1, p1, uu, nn, p0, vv = (np.concatenate([s[i] for s in seen[1:]], axis=-1) for i in range(6))
    kurtosis = lambda z: np.mean(z ** 4) / np.mean(z ** 2) ** 2  # noqa: E731
    assert [round(kurtosis(z), 1) for z in (v1, uu, nn, p0, p1, vv[0])] == [1.8, 1.5, 3.0, 3.0, 3.0, 1.8]
    assert np.array_equal(vv[1], v1)
    C = np.corrcoef(np.stack([v1, p1, uu, nn, p0, vv[0]]))
    expected = np.eye(6)
    expected[1, 4] = expected[4, 1] = 0.6 / math.sqrt(2)
    assert np.max(np.abs(C - expected)) < 0.02
    assert np.std(p1) == pytest.approx(math.sqrt(2), rel=0.01) and np.std(uu) == pytest.approx(math.sqrt(0.5), rel=0.01)


def test_an_explicit_distribution_applies_to_every_input():
    def pair(std):
        m = ec.Model(order=2)
        return [m.input(1.0, std=std, bias=0.0), m.input(2.0, std=0.3, bias=0.0)]

    f, d = lambda x, y: x * x * y, ec.rectangular(0.5)
    for shape in ("normal", "uniform", lambda rng, size: rng.standard_normal(size)):
        a, b = (simulate(f, pair(std), distribution=shape, n_samples=4000) for std in (d, d.std))
        assert a == b and a.interval() == b.interval()
    assert simulate(f, pair(d), n_samples=4000).variance != simulate(f, pair(d.std), n_samples=4000).variance


@pytest.mark.parametrize("complex_output", [False, True])
def test_without_a_declared_distribution_the_default_is_normal(complex_output):
    m = ec.Model(order=2)
    x = [m.input(1.0, std=0.2), *m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]])]
    f = lambda x, y, z: x * y + z ** 2  # noqa: E731
    for call in (simulate, ec.compare.monte_carlo):
        a, b = (call(f, x, seed=4, n_samples=1000, complex_output=complex_output, **k) for k in ({}, {"distribution": "normal"}))
        assert repr(a) == repr(b) and any("distribution normal;" in n for n in a.notes)
    for function in (ec.compare_methods, ec.compare.monte_carlo):
        assert inspect.signature(function).parameters["distribution"].default is None


def test_a_complex_output_takes_the_declared_distributions():
    x = ec.Model(order=2).input(0.0, std=ec.rectangular(1.0), bias=0.0)
    r = simulate(lambda x: x ** 2 + 1j * x, [x], complex_output=True, n_samples=100_000)
    assert r.real_cov[0, 0] == pytest.approx(4 / 45, rel=0.02) and r.real_cov[1, 1] == pytest.approx(1 / 3, rel=0.02)
    assert any("declared" in n for n in r.notes) and not hasattr(r, "interval")


def test_taylor2_is_refused_with_a_declared_distribution():
    m = ec.Model(order=2)
    x = m.input(1.0, std=ec.rectangular(0.1), bias=0.0)
    with pytest.raises(ec.UnsupportedDistributionError, match='distribution="normal"'):
        ec.compare_methods(lambda x: x * x, [x], methods=("calculus", "taylor2"))
    both = ec.compare_methods(lambda x: x * x, [x], methods=("taylor2", "monte_carlo"), distribution="normal", seed=1).results
    assert both["monte_carlo"].variance == pytest.approx(both["taylor2"].variance, rel=0.01)
    # called directly, which gave the normal value 0.2256 instead of 0.0909 for x² y
    for complex_output in (False, True):
        with pytest.raises(ec.UnsupportedDistributionError, match=r'x0 rectangular\(0.1\).*distribution="normal"'):
            ec.compare.taylor2_variance(lambda x: x * x, [x], complex_output=complex_output)
    # an input declared but not given to the function does not count
    ec.compare_methods(lambda y: y * y, [m.input(1.0, std=0.1)], methods=("taylor2",))


@pytest.mark.parametrize("wrong", ["cauchy", ("normal",), {"x": "uniform"}, 3])
def test_other_distributions_are_still_refused(wrong):
    x = ec.Model(order=2).input(1.0, std=ec.rectangular(0.1))
    with pytest.raises(ec.UnsupportedDistributionError, match="unknown distribution"):
        simulate(lambda x: x, [x], distribution=wrong)


def test_scale_bias_and_order():
    """x̃ = x + s·b + √s·L z: at scale s, the half-width is √s·a, about x + s·b."""
    f, s = lambda x: x, 0.25
    m = ec.Model(order=2)
    r = simulate(f, [m.input(1.0, std=ec.rectangular(2.0), bias=0.4)], scale=s)
    assert holds(r.interval(0.95), 1.1 - 0.95, 1.1 + 0.95)
    one = simulate(f, [ec.Model(order=1).input(1.0, std=ec.rectangular(2.0))])
    assert holds(one.interval(0.95), 1 - 1.9, 1 + 1.9)


def test_copies_keep_the_distribution():
    m = ec.Model(order=2)
    x = m.input(1.0, std=ec.rectangular(0.5), name="x")
    f = lambda x: x * x  # noqa: E731
    reference = simulate(f, [x], n_samples=1000).variance
    for y in (pickle.loads(pickle.dumps(x)), copy.deepcopy(x)):
        assert simulate(f, [y], n_samples=1000).variance == reference


# --- the interval -------------------------------------------------------------------------------------------------------
def test_the_ranks_of_the_supplement():
    """7.7.2: q = pM (rounded), r = (M − q)/2 or (M − q + 1)/2, [y(r), y(r+q)]; the shortest is the least of the M − q lengths."""
    seen = []
    m = ec.Model(order=2)
    x = [m.input(0.0, std=1.0), m.input(1.0, std=ec.triangular(1.0))]
    r = simulate(lambda x, y: seen.append(x * x + y) or x * x + y, x, n_samples=4002)
    y = np.sort(np.concatenate(seen[1:]))
    M = y.size
    for p in (0.9, 0.95, 0.9333):
        q = int(p * M) if p * M == int(p * M) else int(p * M + 0.5)
        k = (M - q) // 2 if (M - q) % 2 == 0 else (M - q + 1) // 2
        i = r.interval(p)
        assert (i.low, i.high) == (y[k - 1], y[k + q - 1])
        lengths = [y[j + q] - y[j] for j in range(M - q)]
        s = r.interval(p, shortest=True)
        assert s.high - s.low == min(lengths) and s.low in y and s.low_stderr is None and s.high_stderr is None
    assert all(type(v) is float for v in r.interval()) and r.interval() == r.interval(0.95)
    i = r.interval()
    low, high = i
    assert (low, high) == (i.low, i.high) and repr(i).startswith("SimulatedInterval(low=") and "high_stderr=" in repr(i)


CASES = {"sum": (lambda x, y: x + y, lambda q: 2 - math.sqrt(2 * (1 - q)) if q > 0.5 else math.sqrt(2 * q)),      # on [0, 2]
         "square": (lambda x, y: (x - 0.5) ** 2, lambda q: q * q / 4),
         "curved": (lambda x, y: np.exp(x), math.exp)}


@pytest.mark.parametrize("user", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_the_standard_errors_of_the_ends(case, user):
    """Two rectangular inputs on [0, 1], closed-form quantiles: over 300 seeds, the gaps divided by the standard errors have a standard deviation
    near 1, for antithetic pairs (an even function included, whose pairs are twice the same value) and for independent draws."""
    f, quantile = CASES[case]
    m = ec.Model(order=2)
    x = [m.input(0.5, std=ec.rectangular(0.5), bias=0.0) for _ in range(2)]
    shape = (lambda rng, size: rng.uniform(-math.sqrt(3), math.sqrt(3), size)) if user else None
    z = []
    for seed in range(300):
        i = simulate(f, x, n_samples=10_000, seed=seed, distribution=shape).interval(0.95)
        z.append([(i.low - quantile(0.025)) / i.low_stderr, (i.high - quantile(0.975)) / i.high_stderr])
    assert np.all(np.abs(np.std(z, axis=0) - 1.0) < 0.2) and np.all(np.abs(np.mean(z, axis=0)) < 0.35)


def test_the_ends_of_a_discrete_output():
    """A reading rounded to 0.1, and an indicator: the end is one of the separate values, and changes with the seed. Its standard error is not 0 then."""
    x = [ec.Model(order=2).input(0.0, std=1.0, bias=0.0)]
    for f, n in ((lambda x: np.round(x, 1), 4000), (lambda x: np.round(x, 1), 40_000), (lambda x: 1.0 * (x > 1.96), 10_000)):
        got = np.array([(i.high, i.high_stderr) for i in (simulate(f, x, n_samples=n, seed=s).interval() for s in range(200))])
        assert len(set(got[:, 0])) > 1 and np.mean(got[:, 1] == 0) < 0.02
        assert 0.6 < got[:, 1].mean() / got[:, 0].std() < 1.5
    # far from the next value, the end does not change
    i = simulate(lambda x: 1.0 * (x > 0.5), x, n_samples=10_000).interval()
    assert (i.low, i.high, i.low_stderr, i.high_stderr) == (0.0, 1.0, 0.0, 0.0)
    # exactly 0, also when the mean of equal values is rounded: np.std(np.full(1000, 20.2)) is 7e-15
    reading = [ec.Model(order=2).input(20.003, std=0.1, bias=0.0)]
    for seed in range(5):
        i = simulate(lambda x: 0.2 * np.round(x / 0.2), reading, n_samples=20_000, seed=seed).interval()
        assert (round(i.low, 9), round(i.high, 9), i.low_stderr, i.high_stderr) == (19.8, 20.2, 0.0, 0.0)


def test_the_shortest_interval_favours_no_side():
    """The antithetic values of a linear function are symmetric, and so are the lengths: taking the first of two mirror images would shift the
    interval to the left, by 0.5 to 1 standard error on average."""
    x = ec.Model(order=2).input(0.0, std=1.0, bias=0.0)
    got = np.array([tuple(simulate(lambda x: x, [x], n_samples=20_000, seed=s).interval(0.95, shortest=True)) for s in range(200)])
    centre = 0.5 * (got[:, 0] + got[:, 1])
    assert abs(centre.mean()) < 4 * centre.std() / math.sqrt(200) and np.min(np.abs(centre)) > 0
    assert 60 < np.sum(centre > 0) < 140


def test_the_refusals_of_an_interval():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    results = ec.compare_methods(lambda x: x * x, [x], methods=("calculus", "sigma_points", "monte_carlo"), seed=1, n_samples=4000).results
    for name in ("calculus", "sigma_points"):
        with pytest.raises(ec.ComparisonError, match="monte_carlo"):
            results[name].interval()
    with pytest.raises(ec.ComparisonError, match="monte_carlo"):
        simulate(lambda x: x, [m.input(1.0, std=0.0, bias=0.1)]).interval()
    r = results["monte_carlo"]
    r.interval(0.95), r.interval(0.5, shortest=True)
    for level in (0.0, 1.0, 95, -0.1, math.nan, "0.95", True):
        with pytest.raises(ec.InputError, match="level"):
            r.interval(level)
    with pytest.raises(ec.InputError, match="n_samples of at least 20000"):
        r.interval(0.99)
    simulate(lambda x: x * x, [x], n_samples=20_000).interval(0.99)
    # the limit is exact: 1 - 0.9 and 1 - 0.95 are rounded, in opposite directions
    simulate(lambda x: x * x, [x], n_samples=2000).interval(0.9)
    for level, n in ((0.9, 2000), (0.95, 4000)):
        with pytest.raises(ec.InputError, match=f"n_samples of at least {n},"):
            simulate(lambda x: x * x, [x], n_samples=n - 2).interval(level)
    # the samples are drawn in pairs: the number asked for is even, and is enough
    for level in (0.91, 0.93, 0.9545, 0.97):
        with pytest.raises(ec.InputError) as e:
            simulate(lambda x: x, [x], n_samples=1000).interval(level)
        n = int(re.search(r"at least (\d+),", str(e.value))[1])
        simulate(lambda x: x, [x], n_samples=n).interval(level)
        with pytest.raises(ec.InputError):
            simulate(lambda x: x, [x], n_samples=n - 1).interval(level)


def test_the_values_kept_do_not_show():
    x = ec.Model(order=2).input(1.0, std=0.1, bias=0.0)
    a, b = (simulate(lambda x: x * x, [x], n_samples=4000) for _ in range(2))
    assert a == b and "array" not in repr(a) and "_values" not in repr(a)
    assert pickle.loads(pickle.dumps(a)).interval() == a.interval()


# --- a variance that the simulation does not give ------------------------------------------------------------------------
def _ratio(c):
    """a·b/c (user manual of the NIST Uncertainty Machine, 3), c with the given ``std``."""
    m = ec.Model(order=2)
    return lambda a, b, c: a * b / c, [m.input(32.0, std=0.5, bias=0.0), m.input(0.9, std=0.025, bias=0.0), m.input(1.0, std=c, bias=0.0)]


def test_a_variance_without_meaning_is_said():
    """c = 1 ± 0.3, normal: 1/c has no variance, and that of the simulation depends on the seed. The interval exists, and does not."""
    stds, intervals = [], []
    for seed in (1, 2, 3):
        with pytest.warns(RuntimeWarning, match=r"the simulated variance is known to ± \d+ % only.*interval"):
            r = simulate(*_ratio(0.3), seed=seed)
        stds.append(math.sqrt(r.variance))
        intervals.append(r.interval(0.95))
    assert [round(s) for s in stds] == [812, 1737, 421]                          # written in docs/comparison.md, with the next one
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                           # what the warning does not see
        assert round(math.sqrt(simulate(*_ratio(0.2), seed=2).variance), 1) == 7.2
    for i in intervals[1:]:
        assert holds(i, intervals[0].low, intervals[0].high, times=6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = simulate(*_ratio(ec.triangular(0.3 * math.sqrt(6))))                 # the distribution of the manual, which gives 13, 18.2 and 67
    assert round(math.sqrt(r.variance)) == 13 and round(r.interval().low, 1) == 18.2 and round(r.interval().high) == 67


@pytest.mark.parametrize("complex_output", [False, True])
def test_the_threshold_of_that_warning(complex_output):
    """30 % of the variance: on both sides of it over 60 seeds."""
    f, x = _ratio(0.25)
    said = 0
    for seed in range(60):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            r = simulate((lambda *v: f(*v) * (0.6 + 0.8j)) if complex_output else f, x, seed=seed, n_samples=2000, complex_output=complex_output)
        ratio = r.hermitian_variance_stderr / r.hermitian_variance if complex_output else r.variance_stderr / r.variance
        assert len(seen) == (ratio > 0.3) and all("interval" not in str(w.message) or not complex_output for w in seen)
        assert all(f"± {100 * ratio:.0f} %" in str(w.message) and w.filename == __file__ for w in seen)
        said += len(seen)
    assert 5 < said < 55


def test_no_such_warning_for_ordinary_functions():
    m = ec.Model(order=2)
    z = [m.input(0.0, std=1.0, bias=0.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for f in (lambda z: z, lambda z: z * z, np.exp, np.sin, lambda z: 0.0 * z):
            for seed in range(20):
                simulate(f, z, seed=seed, n_samples=10_000)
        simulate(lambda z: z, [m.input(0.0, std=ec.student(1.0, 3), bias=0.0)])
        simulate(lambda z: z, [m.input(1.0, std=0.0, bias=0.1)])


def test_the_variance_of_a_student_input_near_two_degrees_of_freedom():
    """At 2.1 degrees of freedom, a million samples give about half of the variance for most seeds; the ends of the interval are right. The help and
    the pages say it, and nothing warns."""
    st = pytest.importorskip("scipy.stats")
    ratios = []
    for seed in range(9):
        x = ec.Model(order=1).input(0.0, std=ec.student(1.0, 2.1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                    # now and then a very large value
            r = ec.compare_methods(lambda x: x, [x], methods=("monte_carlo",), seed=seed).results["monte_carlo"]
        i, end = r.interval(0.95), st.t.ppf(0.975, 2.1)
        assert abs(i.high - end) < 6 * i.high_stderr and abs(i.low + end) < 6 * i.low_stderr and i.high_stderr < 0.01 * end
        ratios.append(r.variance / x.std ** 2)
    assert 0.4 < np.median(ratios) < 0.6 and sum(0.35 < q < 0.65 for q in ratios) > 4
    said = " ".join(ec.student.__doc__.split())
    assert "Below ``df`` = 5 the simulated variance converges slowly, and near 2, where the exact one becomes infinite, it has no meaning" in said
    pages = {p: " ".join((pathlib.Path(__file__).parent.parent / "docs" / p).read_text(encoding="utf-8").split()) for p in ("comparison.md", "examples-metrology.md")}
    assert "at 2.1, a million samples give about half of the variance for most seeds" in pages["comparison.md"]
    assert "Below five degrees of freedom, the simulated variance converges slowly, and near two it has no meaning" in pages["examples-metrology.md"]


# --- the examples of JCGM 101 -------------------------------------------------------------------------------------------
def _additive(stds, make):
    m = ec.Model(order=2)
    return simulate(lambda *x: sum(x), [m.input(0.0, std=make(u), bias=0.0) for u in stds])


def test_9_2_the_additive_model():
    """Tables 2, 3 and 4: normal, rectangular with the same width, rectangular with one width ten times larger."""
    def rectangular(u):
        return ec.rectangular(u * math.sqrt(3))

    r = _additive([1, 1, 1, 1], lambda u: float(u))
    assert holds(r.interval(), -2 * 1.959963984540054, 2 * 1.959963984540054)
    r = _additive([1, 1, 1, 1], rectangular)
    end = 2 * math.sqrt(3) * (2 - (3 / 5) ** 0.25)
    assert round(end, 2) == 3.88 and holds(r.interval(), -end, end) and round(math.sqrt(r.variance), 2) == 2.00
    r = _additive([1, 1, 1, 10], rectangular)
    assert holds(r.interval(), -17.0, 17.0, 0.05) and math.sqrt(r.variance) == pytest.approx(math.sqrt(103), rel=0.005)
    assert 1.959963984540054 * math.sqrt(103) == pytest.approx(19.9, abs=0.05)         # the first order


def test_9_3_the_mass_calibration():
    """Tables 5 and 6."""
    m = ec.Model(order=2)
    x = [m.input(100_000.0, std=0.050, bias=0.0), m.input(1.234, std=0.020, bias=0.0), m.input(1.20, std=ec.rectangular(0.10), bias=0.0),
         m.input(8e3, std=ec.rectangular(1e3), bias=0.0), m.input(8.00e3, std=ec.rectangular(0.05e3), bias=0.0)]

    def deviation(mr, dm, air, w, r):
        return (mr + dm) * (1 + (air - 1.2) * (1 / w - 1 / r)) - 100_000.0

    r = simulate(deviation, x)
    assert round(deviation(*x).std, 4) == 0.0539 and abs(math.sqrt(r.variance) - 0.0754) < 3e-4
    assert shortest_holds(r.interval(shortest=True), 1.0834, 1.3825, 5e-5)


# Tables 8 (r = 0) and 9 (r = 0.9), columns of the Monte Carlo method, in 1e-6: u and the shortest 95 % interval
LOSS = {(0.0, 0.0): (50, 0, 150), (0.010, 0.0): (112, 0, 367), (0.050, 0.0): (502, 1590, 3543),
        (0.0, 0.9): (67, 0, 185), (0.010, 0.9): (121, 13, 398), (0.050, 0.9): (504, 1628, 3555)}


@pytest.mark.parametrize("x1, r", LOSS)
def test_9_4_the_comparison_loss(x1, r):
    m = ec.Model(order=2)
    pair = m.correlated([x1, 0.0], std=[0.005, 0.005], corr=[[1, r], [r, 1]], bias=0.0)
    s = simulate(lambda a, b: 1e6 * (a * a + b * b), pair)
    u, low, high = LOSS[x1, r]
    assert abs(math.sqrt(s.variance) - u) < 0.5 + 0.01 * u and shortest_holds(s.interval(shortest=True), low, high, 0.5)
    if (x1, r) == (0.0, 0.0):                                       # F.2: the distribution of the loss is exponential, of mean 50
        i = s.interval(shortest=True)
        assert i.low < 0.01 and shortest_holds(i, 0.0, -50 * math.log(0.05))
        assert holds(s.interval(), -50 * math.log(0.975), -50 * math.log(0.025))


def test_9_5_the_gauge_block():
    """Tables 10 and 11. A rectangular distribution of inexact limits ±(w ± d) (6.4.3.4) is (w + d·e)·v, e and v rectangular on [−1, 1]."""
    m = ec.Model(order=2)
    one = ec.rectangular(1.0)
    x = [m.input(v, std=s, bias=0.0) for v, s in (
        (50_000_623.0, ec.student(25, 18)), (215.0, ec.student(6, 24)), (0.0, ec.student(4, 5)), (0.0, ec.student(7, 8)),
        (11.5e-6, ec.rectangular(2e-6)), (-0.1, 0.2), (0.0, ec.u_shaped(0.5)), (0.0, one), (0.0, one), (0.0, one), (0.0, one))]

    def block(ls, d_mean, d1, d2, alpha_s, theta_mean, cycle, v, e, v2, e2):
        d_alpha, d_theta = (1e-6 + 0.1e-6 * e) * v, (0.050 + 0.025 * e2) * v2
        theta = theta_mean + cycle
        return (ls * (1 + alpha_s * (theta - d_theta)) + d_mean + d1 + d2) / (1 + (alpha_s + d_alpha) * theta) - 50e6

    r = simulate(block, x)
    assert round(r.value) == 838 and round(math.sqrt(r.variance)) == 36
    assert shortest_holds(r.interval(0.99, shortest=True), 745, 932, 0.5)
