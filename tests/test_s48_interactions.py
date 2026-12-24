"""The two intervals used together: that of Student's t (``Quantity.interval``, ``df=``) and that of a simulation
(``MethodResult.interval``, ``std=student(s, df)``). Each reads its own declaration; the other one gives an ``IntervalWarning``.

Oracles: SciPy (distribution of Student's t), closed forms, simulated series of readings."""

import math
import pathlib
import pickle
import re
import warnings

import numpy as np
import pytest

import errorcalculus as ec

READINGS = np.array([10.3, 9.8, 10.6, 10.1, 10.2])
U = READINGS.std(ddof=1) / math.sqrt(5)


def simulate(f, x, **kw):
    return ec.compare.monte_carlo(f, x, **{"seed": 1, "n_samples": 20_000, **kw})


def said(read):
    """(the result, the texts of the IntervalWarning given), any other warning being an error."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = read()
    assert all(w.category is ec.IntervalWarning and w.filename == __file__ for w in seen), [str(w.message) for w in seen]
    return result, [str(w.message) for w in seen]


# --- a simulation takes for known a standard deviation given with df ----------------------------------------------------------
def test_the_interval_of_a_simulation_warns_of_df():
    m = ec.Model(order=1)
    x = m.readings(READINGS, name="v")
    r, none = said(lambda: simulate(lambda t: t, [x]))
    assert none == [] and any("taken as known, although estimated: v (df = 4)" in n for n in r.notes)            # nothing false before the interval
    for level, shortest in ((0.95, False), (0.9, True)):
        i, (text,) = said(lambda: r.interval(level, shortest=shortest))
        assert re.search(rf"v \(df = 4\).*too narrow.*q\.interval\({level}\).*std=student\(s, df\) in the place of std=s, df=df", text)
        assert i == said(lambda: r.interval(level, shortest=shortest))[0]
    # the draws are those of a known standard deviation, and one note more
    k = ec.Model(order=1)
    known = simulate(lambda t: t, [k.input(READINGS.mean(), std=x.std)])
    assert r.notes[:-1] == known.notes
    assert (known.variance, known.interval()) == (r.variance, said(r.interval)[0])
    assert said(pickle.loads(pickle.dumps(r)).interval)[1] == said(r.interval)[1] != [] and "_estimated" not in repr(r)
    # whatever the distribution asked for, and the type of the level
    assert "q.interval(0.95)" in said(lambda: simulate(lambda t: t, [x], distribution="normal").interval(np.float64(0.95)))[1][0]
    with pytest.raises(ec.InputError, match="level"):
        r.interval(95)


def test_the_advices_of_the_warning_are_the_right_ones():
    """q.interval(0.95), and the simulation of student(s, 4): the same interval, ± t(4) u."""
    t = pytest.importorskip("scipy.stats").t.ppf(0.975, 4)
    m = ec.Model(order=1)
    x, drawn = m.readings(READINGS), m.input(READINGS.mean(), std=ec.student(U, 4))
    i, none = said(lambda: x.interval(0.95))
    assert none == [] and i.half_width == pytest.approx(t * U)
    s, none = said(lambda: simulate(lambda v: v, [drawn], n_samples=400_000).interval(0.95))
    assert none == [] and abs(s.low - i.low) < 5 * s.low_stderr and abs(s.high - i.high) < 5 * s.high_stderr


def test_which_inputs_are_named():
    """Those whose finite df counts in the interval, one name per group; the first three beyond four."""
    m = ec.Model(order=1)
    x, y, known = m.input(1.0, std=0.1, df=4, name="x"), m.input(1.0, std=0.1, df=2.5, name="y"), m.input(1.0, std=0.1, name="z")
    a, b = m.correlated([1.0, 2.0], std=[0.1, 0.2], corr=[[1, 0.5], [0.5, 1]], df=3, group="pair")
    v = m.input_array(np.ones(6), std=0.1, df=7, name="v")
    exact = m.input(1.0, std=0.0, df=3, name="exact")
    r = lambda *q: simulate(lambda *q: sum(t if np.ndim(t) < 2 else t[0] for t in q), list(q)).interval  # noqa: E731
    assert said(r(known, exact))[1] == [] and said(r(m.input(1.0, std=ec.rectangular(1))))[1] == []
    for q, names in (((known, x), "x (df = 4)"), ((y, x), "x (df = 4), y (df = 2.5)"), ((a, b), "pair (df = 3)"),
                     ((v[:4],), "v[0] (df = 7), v[1] (df = 7), v[2] (df = 7), v[3] (df = 7)"),
                     ((v,), "v[0] (df = 7), v[1] (df = 7), v[2] (df = 7) and 3 more")):
        assert f"the standard deviation of {names} is an estimate" in said(r(*q))[1][0]
    # a rectangular distribution whose limits are known with 50 degrees of freedom (GUM, H.1.3.4): taken as known too
    text = said(r(m.input(1.0, std=ec.rectangular(1), df=50, name="w")))[1][0]
    assert "(df = 50)" in text and "to simulate the mean of normal readings, declare" in text and "any other input keeps its distribution" in text


def test_the_lab_page_says_what_to_do_with_a_coarse_display():
    """Twenty readings on a display of step 4 standard deviations: about 85 % without resolution=, 95 % or more with it."""
    assert "`m.readings(values, resolution=d)`" in (pathlib.Path(__file__).parent.parent / "docs/lab-work.md").read_text(encoding="utf-8")
    rng, N, held = np.random.default_rng(5), 1500, np.zeros(2)
    for _ in range(N):
        mu = rng.uniform(0, 4)
        v, m = 4 * np.round((mu + rng.normal(size=20)) / 4), ec.Model(order=1)
        for j, d in enumerate((None, 4.0)):
            if d or np.ptp(v):
                i = m.readings(v, resolution=d).interval(0.95)
                held[j] += abs(i.value - mu) <= i.half_width
    assert held[0] / N < 0.9 and held[1] / N > 0.93


def test_an_input_without_effect_at_first_order_still_warns():
    """x² at 0: the derivative is 0 and the interval depends on df all the same, its high end by the factor (t(4)/1.96)² = 2."""
    m = ec.Model(order=2)
    x, drawn = m.input(0.0, std=1.0, df=4, bias=0.0), m.input(0.0, std=ec.student(1.0, 4), bias=0.0)
    square = lambda x: x ** 2  # noqa: E731
    results = ec.compare_methods(square, [x], methods=("calculus", "monte_carlo"), seed=1, n_samples=200_000).results
    assert results["calculus"].variance == 0
    narrow, texts = said(results["monte_carlo"].interval)
    assert len(texts) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                     # the variance does not exist
        wide = simulate(square, [drawn], n_samples=200_000)
    assert said(wide.interval)[0].high / narrow.high > 2


def test_a_complex_output_says_it_in_its_notes():
    x = ec.Model(order=1).input(1.0, std=0.1, df=4, name="x")
    r, texts = said(lambda: simulate(lambda x: x + 1j * x, [x], complex_output=True))
    assert texts == [] and any("although estimated: x (df = 4)" in n for n in r.notes) and not hasattr(r, "interval")
    assert "no interval for a complex output" in " ".join(ec.compare_methods.__doc__.split())


def coverage(share, nu):
    """The coverage of ± 1.96 u for a normal output, u² = share·s² + 1 − share, s² being χ²(ν)/ν: the interval of the simulation."""
    stats = pytest.importorskip("scipy.stats")
    v = stats.chi2.ppf((np.arange(2000) + 0.5) / 2000, nu) / nu
    return float(np.mean(2 * stats.norm.cdf(stats.norm.ppf(0.975) * np.sqrt(share * v + 1 - share)) - 1))


def test_the_warning_is_given_when_the_df_count():
    """Always when the coverage loses more than half a point, never when it loses less than a tenth: the share of the input counts, not
    only its df."""
    loud = silent = 0
    for nu in (1, 2, 4, 9, 30, 100, 1000):
        for share in (1.0, 0.8, 0.5, 0.3, 0.1, 0.01, 0.0):
            m = ec.Model(order=1)
            x, y = m.input(0.0, std=math.sqrt(share), df=nu), m.input(0.0, std=math.sqrt(1 - share))
            loss = 0.95 - coverage(share, nu)
            for f in (lambda x, y: x + y, lambda x, y: np.exp(0.01 * (x + y))):
                warned = said(simulate(f, [x, y], n_samples=40_000).interval)[1] != []
                assert warned or loss < 0.005, (nu, share, loss)
                assert not warned or loss > 0.001, (nu, share, loss)
                loud, silent = loud + warned, silent + (not warned)
    assert loud > 20 and silent > 20


def test_an_input_that_has_no_effect_does_not_warn():
    m = ec.Model(order=1)
    z, y, known = m.input(0.0, std=1.0, df=2, name="z"), m.input(1.0, std=0.1, df=1000, name="y"), m.input(1.0, std=0.1)
    many = m.input_array(np.zeros(30), std=1.0, df=2)
    for f, q in ((lambda z, y: y, [z, known]), (lambda z, y: y, [z, y]), (lambda y: y, [y]), (lambda z, y: y + 1e-6 * z, [z, known]),
                 (lambda v, y: y, [many, known]), (lambda z: 0 * z + 3.0, [z])):
        for shortest in (False, True):
            assert said(lambda: simulate(f, q).interval(0.95, shortest=shortest))[1] == []
    (text,) = said(simulate(lambda z, y, k: z + y + k, [z, y, known]).interval)[1]
    assert "of z (df = 2) is an estimate" in text                                                          # y does not count
    # at a higher level the tails matter more
    x = m.input(0.0, std=1.0, df=200)
    r = simulate(lambda x: x, [x], n_samples=400_000)
    assert said(lambda: r.interval(0.95))[1] == [] and len(said(lambda: r.interval(0.999))[1]) == 1


def test_an_effect_that_the_first_order_does_not_see_warns():
    """x·y at (0, 0), x² + y, |x|, and an input that acts at one end of the interval only; a user law; a rectangular distribution."""
    m = ec.Model(order=1)
    x, y = m.input(0.0, std=1.0, df=3, name="x"), m.input(0.0, std=1.0, name="y")
    for f in (lambda x, y: x * y, lambda x, y: x ** 2 + 0.1 * y, lambda x, y: abs(x), lambda x, y: np.maximum(3 * x, y),
              lambda x, y: np.minimum(3 * x, y), lambda x, y: np.where(x > 1, 10 * x, y), lambda x, y: np.round(3 * x)):
        assert len(said(simulate(f, [x, y]).interval)[1]) == 1
    for law in (lambda rng, shape: rng.standard_normal(shape), lambda rng, shape: rng.choice([-1.0, 1.0], shape), "uniform"):
        assert len(said(simulate(lambda x, y: x + 0.1 * y, [x, y], distribution=law).interval)[1]) == 1
    many = [m.input(0.0, std=1.0, df=3, name=f"x{k}") for k in range(10)]                                # each counts little, not their sum
    (text,) = said(simulate(lambda *x: sum(x), many, n_samples=200_000).interval)[1]
    assert "x0 (df = 3), x1 (df = 3), x2 (df = 3) and 7 more" in text
    a, b = m.correlated([0.0, 0.0], std=[1.0, 1.0], corr=[[1, 0.9], [0.9, 1]], df=3, group="pair")
    for f in (lambda a, b: a + b, lambda a, b: a - b, lambda a, b: b):
        (text,) = said(simulate(f, [a, b]).interval)[1]
        assert "pair (df = 3)" in text


# --- Student's interval does not count the degrees of freedom of a distribution -----------------------------------------------
def test_the_interval_of_a_quantity_warns_of_student():
    m = ec.Model(order=1)
    s, x = m.input(1.0, std=ec.student(0.1, 5), name="s"), m.input(1.0, std=0.1, df=5, name="x")
    for q in (s, 2 * s + x, ec.exp(s) * m.input(2.0, std=0.1)):
        _, (text,) = said(lambda: q.interval(0.99))
        assert re.search(r"s student\(0\.1, 5\.0\).*not counted.*simulations.*for s, std=0\.1, df=5\b", text)
    other = m.input(1.0, std=ec.rectangular(1.0))
    assert said(lambda: (x + other + (s - s) + 0 * s).interval())[1] == []                          # s does not contribute
    many = sum(m.input(1.0, std=ec.student(0.1, 5 + k), name=f"y{k}") for k in range(5))
    assert "y0 student(0.1, 5.0), y1 student(0.1, 6.0), y2 student(0.1, 7.0) and 2 more" in said(many.interval)[1][0]
    with pytest.raises(ec.InputError):
        s.interval(2)


def test_a_student_input_that_does_not_count_does_not_warn():
    m = ec.Model(order=1)
    x, tiny, many = m.input(1.0, std=0.1, name="x"), m.input(1.0, std=ec.student(1e-9, 5), name="t"), m.input(1.0, std=ec.student(0.1, 2000))
    for q in (x + tiny, many, x + many):
        assert said(lambda: q.interval(0.95))[1] == []
    assert said(lambda: ec.budget(x + tiny + m.input(1.0, std=0.1, df=4)))[1] == []
    s = m.input(1.0, std=ec.student(0.1, 5), name="s")
    (text,) = said(lambda: (x + tiny + s).interval(0.95))[1]
    assert "s student(0.1, 5.0) are not counted" in text and "for s, std=0.1, df=5" in text


def test_the_rule_of_one_per_cent():
    """A warning if and only if the degrees of freedom of the student inputs raise the factor k by more than 1 %."""
    t, rng, loud = pytest.importorskip("scipy.stats").t, np.random.default_rng(4), np.zeros(2)
    for _ in range(300):
        m, u = ec.Model(order=1), 10 ** rng.uniform(-1, 0.3, 3)
        nu, own = rng.choice([1, 2, 4, 10, 40]), rng.choice([3, 5, 20, 100])
        known, x, s = m.input(0.0, std=u[0]), m.input(0.0, std=u[1], df=nu), m.input(0.0, std=ec.student(u[2], own))
        v = np.array([u[0] ** 2, u[1] ** 2, u[2] ** 2 * own / (own - 2)])
        v /= v.sum()
        for k, (level, read) in enumerate(((0.99, lambda: (known + x + s).interval(0.99)), (0.95, lambda: ec.budget(known + x + s)))):
            before, after = v[1] ** 2 / nu, v[1] ** 2 / nu + v[2] ** 2 / own
            ratio = t.ppf(0.5 + level / 2, 1 / after) / t.ppf(0.5 + level / 2, 1 / before)
            if abs(ratio - 1.01) > 1e-6:
                assert (said(read)[1] != []) == (ratio > 1.01), (u, nu, own, level, ratio)
                loud[k] += ratio > 1.01
    assert all(loud > 50) and all(loud < 250)


def test_what_the_mirror_costs():
    """P(|T₅| < 2.576 √(5/3)) = 97.9 %, where the interval says 99 %; the declaration advised holds 99 %."""
    t = pytest.importorskip("scipy.stats").t
    m = ec.Model(order=1)
    s, x = m.input(1.0, std=ec.student(0.1, 5)), m.input(1.0, std=0.1, df=5)
    held = [2 * t.cdf(said(lambda: q.interval(0.99))[0].half_width / 0.1, 5) - 1 for q in (s, x)]
    assert held == pytest.approx([0.979, 0.99], abs=5e-4)


def test_the_budget_warns_where_it_has_a_column_df():
    m = ec.Model(order=1)
    s, x = m.input(1.0, std=ec.student(0.1, 5), name="s"), m.input(1.0, std=0.1, df=4, name="x")
    table, (text,) = said(lambda: ec.budget(s + x))
    assert "s student(0.1, 5.0)" in text and " df " in str(table)
    for q in (s, x, s + m.input(1.0, std=0.1)):                                                 # no column df, or no student
        table, texts = said(lambda: ec.budget(q))
        assert texts == [] and (" df " in str(table)) == (q is x)


def test_the_class_of_the_warning():
    assert issubclass(ec.IntervalWarning, UserWarning) and ec.IntervalWarning.__module__ == "errorcalculus"
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError, match="given twice"):
        m.input(1.0, std=ec.student(0.1, 5), df=5)


# --- the coverage -----------------------------------------------------------------------------------------------------------
def test_the_coverage_of_the_four_combinations():
    """2000 series of 5 normal readings. P(|T₄| < 1.96) = 87.8 %, P(|T₄| < 2.576 √2) = 97.8 %."""
    rng, N, held, warned = np.random.default_rng(21), 2000, np.zeros(4), np.zeros(4)
    for k in range(N):
        v = rng.normal(10.0, 0.3, 5)
        m = ec.Model(order=1)
        x, s = m.readings(v), m.input(v.mean(), std=ec.student(v.std(ddof=1) / math.sqrt(5), 4))
        reads = (lambda: x.interval(0.95), lambda: simulate(lambda t: t, [s], n_samples=4000, seed=k).interval(0.95),
                 lambda: simulate(lambda t: t, [x], n_samples=4000, seed=k).interval(0.95), lambda: s.interval(0.99))
        for j, read in enumerate(reads):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                low, high = read()
            held[j] += low <= 10.0 <= high
            warned[j] += any(w.category is ec.IntervalWarning for w in seen)
    assert 100 * held / N == pytest.approx([95, 95, 87.8, 97.8], abs=2) and list(warned) == [0, 0, N, N]


# --- the two objects ----------------------------------------------------------------------------------------------------------
def test_the_two_intervals_are_read_in_the_same_way():
    m = ec.Model(order=1)
    x = m.input(2500.0, std=0.3)
    i, r = x.interval(0.95), simulate(lambda x: x, [x], n_samples=400_000).interval(0.95)
    for j in (i, r):
        low, high = j
        assert (low, high) == (j.low, j.high) and j.level == 0.95 and str(j) == f"{j}" == f"{j:.2u}"
        for short in (".2uS", ".2uSL", "S"):
            with pytest.raises(ec.InputError, match=r"standard deviation: write an interval with '\.2u'"):
                format(j, short)
        with pytest.raises(ec.InputError, match="invalid format"):
            format(j, ".2")
    assert str(i) == "2500.00 ± 0.59 (95 %, k = 1.96, df = inf)" and str(r) == "[2499.41, 2500.59] (95 %)"
    assert f"{r:.1f}" == "[2499.4, 2500.6] (95 %)" and f"{r:>30.1f}" == f"{r:.1f}".rjust(30)
    assert f"{r:.1fL}" == r"[2499.4,\ 2500.6]\ (95\,\%)"


def test_the_text_of_a_simulated_interval():
    """Both ends are written as the value of a quantity is: at one decimal place, with one power of ten for the two."""
    make = ec.compare.SimulatedInterval
    for (low, high), spec, text in (((1.26e-6, 1.8444e-4), "", "[0.000001, 0.000184]"), ((-0.123456, 0.2), ".3f", "[-0.123, 0.200]"),
                                    ((-0.123456, 0.2), ".1e", "[-1.2, 2.0]e-01"), ((9.84, 10.56), ".2e", "[0.98, 1.06]e+01"),
                                    ((1.3e-6, 1.844e-4), ".3f", "[0.000, 0.000]"), ((-2.5e-7, -1e-7), ".3f", "[-0.000, -0.000]"),
                                    ((0.0, 0.0), "", "[0.0, 0.0]"), ((0.0, 0.0), ".2f", "[0.00, 0.00]"), ((0.0, 1.0), "", "[0.00, 1.00]"), ((-1.0, 0.0), "", "[-1.00, 0.00]"),
                                    ((2e-9, 1.0), "", "[0.00, 1.00]"), ((2.0, 2.0), "", "[2.0, 2.0]"), ((-5.25, -5.25), "", "[-5.25, -5.25]"),
                                    ((-1500.0, 25_000.0), "", "[-0.2, 2.5]e+04"), ((-25_000.0, 1500.0), "", "[-2.5, 0.2]e+04"),
                                    ((-3.0, 3.0), "", "[-3.0, 3.0]"), ((-3.0, -1.0), ".1f", "[-3.0, -1.0]"), ((-6.29, -0.0488), "", "[-6.3, -0.0]"),
                                    ((0.0488, 6.29), "", "[0.0, 6.3]"), ((50000746.2, 50000931.1), ".0f", "[50000746, 50000931]"),
                                    ((1.3e-7, 2.6e-7), "u", "[1.3, 2.6]e-07"), ((99.96, 100.04), ".1e", "[1.0, 1.0]e+02")):
        assert format(make(low, high, None, None, 0.99), spec) == text + " (99 %)"
    assert f"{make(-1.5e-4, 2e-4, None, None, 0.95):.1eL}" == r"[-1.5,\ 2.0] \times 10^{-4}\ (95\,\%)"
    assert f"{make(-1.5, 2, None, None, 0.95):.1fL}" == r"[-1.5,\ 2.0]\ (95\,\%)"


def test_the_ends_printed_are_those_of_the_interval():
    """Read again, each end is the one given, to half a unit of the second digit of half the length; the number of decimals is the same. The code
    ``f`` gives the two texts of Python."""
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(3000):
        low, high = np.sort(rng.normal(size=2) * 10.0 ** rng.integers(-12, 12, 2) * rng.choice([1, 0], 2, p=[0.95, 0.05]))
        half, i = (high - low) / 2, ec.compare.SimulatedInterval(float(low), float(high), None, None, 0.95)
        for spec in ("", ".1u", ".4u", ".3e"):
            a, b, e = re.fullmatch(r"\[(-?[0-9.]+), (-?[0-9.]+)\](e[+-][0-9]+)? \(95 %\)", format(i, spec)).groups("")
            assert len(a.partition(".")[2]) == len(b.partition(".")[2]) and (spec != ".3e" or e)
            assert not e or 1 <= max(abs(float(a)), abs(float(b))) < 10 or low == high == 0                  # the exponent of the larger end
            digit = max(abs(low), abs(high)) * 1e-3 if spec == ".3e" else half * {"": 0.05, ".1u": 0.5, ".4u": 5e-4}[spec]
            assert max(abs(float(a + e) - low), abs(float(b + e) - high)) <= max(digit, 1e-12 * max(-low, high)) * 1.001, (low, high, spec)
            seen.add(bool(e))
        assert format(i, ".3f") == f"[{low:.3f}, {high:.3f}] (95 %)" and format(i, "L").count(r",\ ") == 1
    assert seen == {True, False}


def test_a_format_code_for_a_budget():
    b = ec.budget(ec.Model(order=1).input(10.2, std=0.4, df=4, name="x"))
    assert f"{b}" == str(b)
    with pytest.raises(ec.UnsupportedOperationError, match=r"a budget.*b\.quantity.*b\.lines"):
        f"{b:L}"
    assert f"{b.quantity:.2uL}" == r"10.20 \pm 0.40"
    assert "8 MB for a million samples, also in a pickle" in " ".join(ec.compare.MethodResult.interval.__doc__.split())
