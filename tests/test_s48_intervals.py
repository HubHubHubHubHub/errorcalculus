"""Degrees of freedom (``df=``) and coverage intervals (``Quantity.df``, ``Quantity.interval``).

Oracles, without the library: the numbers published in JCGM 100:2008 (GUM), Table G.2, G.4.1, H.1.6 and H.2, read in the
document; SciPy and mpmath for the quantiles of Student's t; GTC for the effective degrees of freedom; simulations."""

import copy
import math
import pickle
import re
import warnings
from statistics import NormalDist

import numpy as np
import pytest
from _pages import DOCS

import errorcalculus as ec

INF = math.inf


def factor(p, nu):
    from errorcalculus._intervals import student_factor

    return student_factor(p, nu)


# Table G.2 of the GUM: ν -> t_p(ν) for p = 68.27, 90, 95, 95.45, 99, 99.73 % (note a: 68.27, 95.45 and 99.73 are those of 1, 2 and 3
# standard deviations of a normal distribution, here with all their digits)
LEVELS = (math.erf(1 / math.sqrt(2)), 0.90, 0.95, math.erf(2 / math.sqrt(2)), 0.99, math.erf(3 / math.sqrt(2)))
TABLE_G2 = {1: (1.84, 6.31, 12.71, 13.97, 63.66, 235.80), 2: (1.32, 2.92, 4.30, 4.53, 9.92, 19.21),
            3: (1.20, 2.35, 3.18, 3.31, 5.84, 9.22), 4: (1.14, 2.13, 2.78, 2.87, 4.60, 6.62), 5: (1.11, 2.02, 2.57, 2.65, 4.03, 5.51),
            8: (1.07, 1.86, 2.31, 2.37, 3.36, 4.28), 10: (1.05, 1.81, 2.23, 2.28, 3.17, 3.96), 16: (1.03, 1.75, 2.12, 2.17, 2.92, 3.54),
            19: (1.03, 1.73, 2.09, 2.14, 2.86, 3.45), 30: (1.02, 1.70, 2.04, 2.09, 2.75, 3.27), 50: (1.01, 1.68, 2.01, 2.05, 2.68, 3.16),
            100: (1.005, 1.660, 1.984, 2.025, 2.626, 3.077), INF: (1.000, 1.645, 1.960, 2.000, 2.576, 3.000)}


# --- the factor of Student's t --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("nu", TABLE_G2)
def test_factor_against_table_g2(nu):
    for p, published in zip(LEVELS, TABLE_G2[nu]):
        assert abs(factor(p, nu) - published) <= (5.01e-4 if nu >= 100 else 5.01e-3), (nu, p)


def test_factor_against_scipy():
    special = pytest.importorskip("scipy.special")
    for nu in (1.0, 1.01, 1.5, 2.0, 2.7, 5.0, 16.74, 100.0, 1e4, 1e8, 1e12):
        for p in (1e-3, 0.5, 0.6827, 0.95, 0.9973, 0.9999):
            assert factor(p, nu) == pytest.approx(special.stdtrit(nu, (1 + p) / 2), rel=1e-9), (nu, p)


def test_factor_against_closed_forms_and_mpmath():
    for p in (0.01, 0.5, 0.95, 0.999, 0.9999):
        assert factor(p, 1.0) == pytest.approx(math.tan(math.pi * p / 2), rel=1e-9)            # ν = 1: Cauchy
        assert factor(p, 2.0) == pytest.approx(p * math.sqrt(2 / (1 - p * p)), rel=1e-9)
        assert factor(p, INF) == pytest.approx(NormalDist().inv_cdf((1 + p) / 2), rel=1e-14)
    mp = pytest.importorskip("mpmath")
    for p, nu in ((0.95, 16.7), (0.99, 1.3), (0.9999, 37.5)):
        t = mp.mpf(factor(p, nu))
        inside = 1 - mp.betainc(mp.mpf(nu) / 2, mp.mpf(1) / 2, 0, nu / (nu + t * t), regularized=True)
        assert float(inside) == pytest.approx(p, abs=1e-12)


# --- the published examples ------------------------------------------------------------------------------------------------
def test_the_product_of_g41():
    """G.4.1, example: y = b x1 x2 x3, relative standard uncertainties 0.25, 0.57 and 0.82 %, 10, 5 and 15 readings."""
    m = ec.Model(order=1)
    y = 3.0
    for x, r, n in ((2.0, 0.0025, 10), (5.0, 0.0057, 5), (7.0, 0.0082, 15)):
        y = y * m.input(x, std=x * r, df=n - 1)
    assert round(y.df, 1) == 19.0
    i = y.interval(0.95)
    assert round(i.k, 2) == 2.09 and round(100 * i.half_width / y.value, 1) == 2.2


def test_the_gauge_block_of_h1():
    """H.1.6: 16.7 effective degrees of freedom. The GUM then truncates to 16 and multiplies 2.92 by the rounded 32 nm: 93 nm."""
    m = ec.Model(order=1)
    u = {"ls": (25, 18), "d": (13 / math.sqrt(5), 24), "d1": (10 / 2.57, 5), "d2": (20 / 3, 8),
         "d_alpha": (50e6 * 0.1 * 1e-6 / math.sqrt(3), 50), "d_theta": (50e6 * 11.5e-6 * 0.05 / math.sqrt(3), 2)}
    q = 50_000_838.0
    parts = [m.input(0.0, std=s, df=nu, name=k) for k, (s, nu) in u.items()]
    q = sum(parts, q) + 0.0 * m.input(1.0, std=1.0, df=1)               # an input without effect does not count
    assert round(q.df, 1) == 16.7
    assert round(parts[1].df) == 24 and round((parts[1] + parts[2] + parts[3]).df, 1) == 25.6                  # Table H.1
    i = q.interval(0.99)
    assert round(i.k, 1) == 2.9 and round(i.half_width) == 92 and round(2.92 * 32) == 93
    assert str(i) == "50000838 ± 92 (99 %, k = 2.90, df = 16.7)"


H2 = np.array([[5.007, 19.663e-3, 1.0456], [4.994, 19.639e-3, 1.0438], [5.005, 19.640e-3, 1.0468], [4.990, 19.685e-3, 1.0428],
               [4.999, 19.678e-3, 1.0433]])


def test_the_correlated_group_of_h2():
    """H.2: five simultaneous sets of (V, I, φ). A combination of their means has the 4 degrees of freedom of the five values that it
    takes: approach 2 of the GUM computes R, X and Z for each set, then their means."""
    n = len(H2)
    m = ec.Model(order=1)
    V, I, phi = m.correlated(H2.mean(axis=0), cov=np.cov(H2.T) / n, df=n - 1)
    for q, f in ((V / I * ec.cos(phi), lambda v, i, p: v / i * np.cos(p)), (V / I * ec.sin(phi), lambda v, i, p: v / i * np.sin(p)),
                 (V / I, lambda v, i, p: v / i)):
        each = f(*H2.T)
        assert q.df == pytest.approx(4, rel=1e-12)
        assert q.interval().half_width == pytest.approx(2.776445 * each.std(ddof=1) / math.sqrt(n), rel=5e-3)


# --- one estimate, or several ------------------------------------------------------------------------------------------------
def test_welch_satterthwaite_by_hand():
    m = ec.Model(order=2)
    x, y, z = m.input(1.0, std=3.0, df=2), m.input(1.0, variance=16.0, df=7.5), m.input(1.0, std=2.0)
    q = x - 2 * y + z
    parts = {9.0: 2, 64.0: 7.5}
    assert q.df == pytest.approx((9 + 64 + 4) ** 2 / sum(v * v / nu for v, nu in parts.items()), rel=1e-14)
    assert (x.df, (3 * x).df, y.df) == pytest.approx((2, 2, 7.5)) and z.df == INF
    assert (z + 1).df == INF and m.input(4.0, std=0.0, df=3).df == INF


def test_one_std_is_one_estimate():
    """Five readings of the same standard deviation s: their mean has 4 degrees of freedom, not 20."""
    m = ec.Model(order=1)
    r = np.array([10.1, 10.4, 9.9, 10.2, 10.0])
    s = r.std(ddof=1)
    shared = m.input_array(r, std=s, df=4)
    assert shared.mean().df == pytest.approx(4) and (shared[0] - shared[3]).df == pytest.approx(4)
    i, direct = shared.mean().interval(), m.input(r.mean(), std=s / math.sqrt(5), df=4).interval()
    assert (i.low, i.high) == pytest.approx((direct.low, direct.high))
    each = m.input_array(r, std=np.full(5, s), df=4)                     # five estimates
    assert each.mean().df == pytest.approx(20) and each[2].df == pytest.approx(4)
    own = m.input_array([[1.0, 2.0], [3.0, 4.0]], std=[[1.0, 1.0], [2.0, 0.0]], df=[[3, 5], [INF, 7]])
    assert [own[i, j].df for i in (0, 1) for j in (0, 1)] == pytest.approx([3, 5, INF, INF])
    assert (own[0, 0] + own[0, 1]).df == pytest.approx(4 / (1 / 3 + 1 / 5))
    two = m.input_array([1.0, 2.0], std=1.0, df=4)                       # another estimate than ``shared``
    assert (two[0] + two[1]).df == pytest.approx(4) and (two[0] + shared[0] * (1 / s)).df == pytest.approx(8)
    assert m.input_array([1.0, 2.0], variance=4.0, df=6).sum().df == pytest.approx(6)
    assert m.input_array([1.0, 2.0], variance=[4.0, 4.0], df=6).sum().df == pytest.approx(12)
    with pytest.raises(ec.InputError, match="one std has one df"):
        m.input_array([1.0, 2.0], std=0.1, df=[3, 4])


def test_a_group_is_one_estimate():
    m = ec.Model(order=1)
    a, b = m.correlated([1.0, 2.0], std=[0.1, 0.2], corr=[[1, 0.5], [0.5, 1]], df=3)
    c = m.input(0.0, std=0.3, df=6)
    assert (a + b).df == pytest.approx(3) and (a - 7 * b).df == pytest.approx(3) and a.df == pytest.approx(3)
    g = 0.01 + 0.04 + 0.02
    assert (a + b + c).df == pytest.approx((g + 0.09) ** 2 / (g * g / 3 + 0.09 ** 2 / 6))
    p, q = m.fitted([1.0, 2.0], [[0.01, 0.002], [0.002, 0.04]], df=5)
    assert (p * q).df == pytest.approx(5)
    p, q = m.fitted([1.0, 2.0], [[0.01, 0.002], [0.002, 0.04]])
    assert (p * q).df == INF
    for call in (lambda: m.correlated([1.0, 2.0], std=[0.1, 0.2], corr=np.eye(2), df=[3, 4]),
                 lambda: m.fitted([1.0, 2.0], np.eye(2), df=[3, 4])):
        with pytest.raises(ec.InputError, match="df must be one number"):
            call()


def test_against_gtc():
    GTC = pytest.importorskip("GTC")
    m = ec.Model(order=1)
    x, y = m.input(1.2, std=0.1, df=3), m.input(0.7, std=0.05, df=9)
    a, b = m.correlated([2.0, 3.0], cov=[[0.04, 0.01], [0.01, 0.02]], df=5)
    gx, gy = GTC.ureal(1.2, 0.1, 3), GTC.ureal(0.7, 0.05, 9)
    ga, gb = GTC.multiple_ureal([2.0, 3.0], [0.2, math.sqrt(0.02)], 5)
    GTC.set_correlation(0.01 / (0.2 * math.sqrt(0.02)), ga, gb)
    q, g = ec.exp(x) * a / b + y, GTC.exp(gx) * ga / gb + gy
    assert q.std == pytest.approx(g.u, rel=1e-12) and q.df == pytest.approx(g.df, rel=1e-10)
    for p in (0.9, 0.95, 0.99):
        assert q.interval(p).k == pytest.approx(GTC.reporting.k_factor(g.df, 100 * p), rel=1e-9)


# --- the interval ------------------------------------------------------------------------------------------------------------
def test_the_record():
    m = ec.Model(order=1)
    i = m.input(10.2, std=0.4, df=4).interval()
    assert isinstance(i, ec.CoverageInterval) and i.level == 0.95 and i.bias is None and i.df == pytest.approx(4)
    assert i.k == pytest.approx(2.7764451051977987, rel=1e-10) and i.half_width == i.k * i.std and i.std == 0.4
    assert (i.low, i.high) == (10.2 - i.half_width, 10.2 + i.half_width) and i.value == 10.2
    assert str(i) == "10.2 ± 1.1 (95 %, k = 2.78, df = 4)"
    assert str(m.input(10.2, std=0.4).interval(0.6827)) == "10.20 ± 0.40 (68.27 %, k = 1.00, df = inf)"
    with pytest.raises(AttributeError):
        i.k = 2.0


def test_the_formats_of_the_interval():
    """The codes of a quantity, applied to the half-width; the short form, which gives a standard uncertainty in the GUM (7.2.2), is refused."""
    i = ec.Model(order=1).input(10.2, std=0.4, df=4).interval()
    end = " (95 %, k = 2.78, df = 4)"
    assert f"{i}" == str(i) == "10.2 ± 1.1" + end
    assert [f"{i:{s}}" for s in (".2f", ".3u", "u", ".1e")] == [t + end for t in ("10.20 ± 1.11", "10.20 ± 1.11", "10.2 ± 1.1", "(1.0 ± 0.1)e+01")]
    assert f"{i:*<40.2f}" == ("10.20 ± 1.11" + end).ljust(40, "*") and f"{i:40}" == str(i).rjust(40)
    y = ec.exp(ec.Model(order=2).input(1.0, std=0.05, bias=0.0, df=10)).interval()
    assert f"{y:.3f}" == "2.718 ± 0.303 [bias 0.003] (95 %, k = 2.23, df = 10)"
    for spec in ("S", ".2uS"):
        with pytest.raises(ec.InputError, match="standard deviation.*'.2u'"):
            format(i, spec)
    with pytest.raises(ec.InputError, match="invalid format"):
        format(i, ".2")


def test_a_factor_k_is_not_a_level():
    q = ec.Model(order=1).input(10.2, std=0.4, df=4)
    with pytest.raises(ec.UnsupportedOperationError, match=r"write 3 \* q\.std"):
        q.interval(k=3)
    page = " ".join((DOCS / "examples-metrology.md").read_text(encoding="utf-8").split())
    assert "for U at k = 2, take `2 * y.std`; it holds about 95 % only when `df` is large" in page
    assert 2 * NormalDist().cdf(2) - 1 == pytest.approx(0.9545, abs=1e-4)


def test_the_first_page_declares_the_degrees_of_freedom():
    """Five readings without df: the factor 1.96 holds P(|T₄| < 1.96) = 88 %."""
    page = " ".join((DOCS / "getting-started.md").read_text(encoding="utf-8").split())
    assert page.count("df=len(v) - 1") == 2 and "print(volt.interval(0.95))" in page
    assert "Only the interval and `volt.df` read it" in page
    assert "in 88 % of cases" in page and factor(0.88, 4) == pytest.approx(1.96, abs=0.02)


def test_the_bias_is_beside_never_inside():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.05, bias=0.0, df=10)
    y = ec.exp(x)
    i = y.interval()
    assert i.bias == y.bias == pytest.approx(math.e * 0.05 ** 2 / 2)
    assert (i.low + i.high) / 2 == pytest.approx(y.value, rel=1e-15) and str(i) == "2.72 ± 0.30 [bias 0.003] (95 %, k = 2.23, df = 10)"


def test_a_degenerate_first_order_is_refused_or_warned():
    m = ec.Model(order=2)
    x = m.input(0.0, std=0.1, bias=0.0, df=4)
    y, one = m.input(0.0, std=0.1, bias=0.0), ec.Model(order=1).input(0.0, std=0.1)
    p, q = m.correlated([1.0, 2.0], cov=[[0.01, 0.01], [0.01, 0.01]], bias=0.0)                        # of rank 1
    square = x ** 2 - y ** 2
    assert square.bias == 0                    # as for x - x, although its error is not 0: a null bias does not tell them apart
    for q in (x ** 2, one ** 2, x - x, (x + 1) / (x + 1), p - q, square, m.input(1.0, std=0.0, bias=0.3)):
        for read in (lambda: q.df, q.interval):
            with pytest.raises(ec.UnsupportedOperationError, match=r"first order.* cancel.*x - x.*x \*\* 2 at 0.*simulate.*only a bias"):
                read()
    c = m.input(5.0, std=0.0)
    assert c.df == INF and (c.interval().low, c.interval().high) == (5.0, 5.0)
    a, b = m.input(1.0, std=0.1, df=3), m.input(2.0, std=0.1, df=5)
    assert (a / (a + b) + b / (a + b)).interval().half_width < 1e-15               # errors that cancel but for the rounding


def _warns(read):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        read()
    return [w.category for w in seen] == [ec.DegenerateFirstOrderWarning]


def test_the_warning_of_summary_is_that_of_the_interval():
    """x² near 0, σ = 0.1: std = 2|x|σ falls below √2 σ² at x = σ/√2. The same threshold for the two readings at order 2; at order 1,
    nothing can warn, and the documentation says so."""
    at = {v: ec.Model(order=2).input(v, std=0.1, bias=0.0, df=4) ** 2 for v in (1e-3, 0.0707, 0.0708, 0.5)}
    assert [_warns(q.interval) for q in at.values()] == [_warns(q.summary) for q in at.values()] == [True, True, False, False]
    assert not _warns((ec.Model(order=1).input(1e-3, std=0.1, df=4) ** 2).interval)
    page = (DOCS / "examples-metrology.md").read_text(encoding="utf-8")
    assert "order=2" in ec.Quantity.interval.__doc__ and "At order 1, nothing shows it" in page


def test_arrays_and_complex_quantities_are_refused_by_name():
    m = ec.Model(order=2)
    a, z = m.input_array([1.0, 2.0], std=0.1, df=4), m.complex_input(1 + 1j, std=0.1, pseudo_variance=0)
    za = ec.array([z, z])
    for q, hint in ((a, "for q in a"), (z, r"\.real"), (za, r"\.real")):
        for read in (lambda: q.df, lambda: q.interval(0.95)):
            with pytest.raises(ec.UnsupportedOperationError, match=hint):
                read()
        assert not hasattr(q, "df")
    grid = m.input_array(np.ones((2, 2)), std=0.1, df=4)
    with pytest.raises(ec.UnsupportedOperationError, match=r"for q in a\.ravel\(\)"):
        grid.interval()
    assert [q.interval().df for q in grid.ravel()] == pytest.approx([4] * 4)


@pytest.mark.parametrize("df", [0, 0.5, -1, math.nan, -INF, "4", None, 1j, [3], True, np.True_])
def test_invalid_degrees_of_freedom(df):
    m = ec.Model(order=1)
    for call in (lambda: m.input(1.0, std=0.1, df=df, name="x"), lambda: m.input_array([1.0, 2.0], std=0.1, df=df, name="x"),
                 lambda: m.correlated([1.0, 2.0], cov=np.eye(2), df=df, group="x"), lambda: m.fitted([1.0], [[1.0]], df=df, group="x")):
        with pytest.raises(ec.InputError, match="df"):
            call()
    assert m.inputs == () and m.groups == {}                                    # nothing is registered
    with pytest.raises(ec.InputError, match="df"):
        m.input_array([1.0, 2.0], std=[0.1, 0.2], df=0.5)
    with pytest.raises(ec.InputError, match="df"):
        m.input_array([1.0, 2.0], std=[0.1, 0.2], df=[True, True])
    assert m.input(1.0, std=0.1, df=np.int64(3)).df == pytest.approx(3) and m.input(1.0, std=0.1, df=1).df == 1


def test_what_is_said_of_a_df_that_is_not_a_number():
    m = ec.Model(order=1)
    for df, said in (("4", "'4'"), (None, "None"), (True, "True")):
        with pytest.raises(ec.InputError, match=rf"^df must be a number \(leave it out for a standard deviation that is known\), got {said}$"):
            m.input(1.0, std=0.1, df=df)
    with pytest.raises(ec.UnsupportedOperationError, match="^df and interval exist for one real quantity, not for an array: "):
        m.input_array([1.0, 2.0], std=0.1).interval()


@pytest.mark.parametrize("level", [0, 1, 95, -0.5, math.nan, "0.95", None, True, 1 - 1e-7, 1 - 1e-16])
def test_invalid_levels(level):
    with pytest.raises(ec.InputError, match="level"):
        ec.Model(order=1).input(1.0, std=0.1).interval(level)
    assert "(99.9999 %, k = 4.89, df = inf)" in str(ec.Model(order=1).input(1.0, std=0.1).interval(0.999999))


def test_nothing_changes_without_df():
    def results(**kw):
        m = ec.Model(order=2, bias_breakdown=True)
        x, y = m.input(1.3, std=0.1, **kw), m.input_array([2.0, 3.0], std=0.2, **kw)
        a, b = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.02]], **kw)
        q = ec.exp(x) * y[0] / (y[1] + a * b)
        return repr(q), dict(q.sharp), ec.contributions(q), ec.contributions(q, kind="bias"), str(q.summary()), m.sources, dict(m.groups), repr(m)

    assert results() == results(df=4) == results(df=INF)


def test_copies_pickles_and_the_certified_mode():
    m = ec.Model(order=1)
    q = m.input(1.0, std=0.1, df=3) + m.input(1.0, std=0.1, df=5)
    for r in (copy.deepcopy(q), pickle.loads(pickle.dumps(q))):
        assert r.df == q.df == pytest.approx(7.5) and r.model.input(1.0, std=0.1, df=2).df == pytest.approx(2)
    m = ec.Model(order=2, certified=True)
    assert (m.input(1.0, std=0.5, df=3) * 2.0).interval().k == pytest.approx(3.182446305, rel=1e-9)


# --- coverage ------------------------------------------------------------------------------------------------------------------
def test_the_coverage_of_two_sources_by_simulation():
    """x̄ + ȳ, 4 and 6 readings, the same standard deviation of the means. The formulas are vectorised here, and the library gives the
    same intervals on the first draws."""
    n, N = (4, 6), 40_000
    rng = np.random.default_rng(2)
    data = [math.sqrt(k) * rng.standard_normal((N, k)) for k in n]
    mean, var = [d.mean(axis=1) for d in data], [d.var(axis=1, ddof=1) / d.shape[1] for d in data]
    u2 = var[0] + var[1]
    nu = u2 ** 2 / (var[0] ** 2 / 3 + var[1] ** 2 / 5)
    grid = np.linspace(3, 8, 201)
    U = np.interp(nu, grid, [factor(0.95, v) for v in grid]) * np.sqrt(u2)
    assert np.mean(np.abs(mean[0] + mean[1]) <= U) == pytest.approx(0.95, abs=0.01)
    for j in range(20):
        m = ec.Model(order=1)
        q = m.input(mean[0][j], std=math.sqrt(var[0][j]), df=3) + m.input(mean[1][j], std=math.sqrt(var[1][j]), df=5)
        assert q.interval().half_width == pytest.approx(U[j], rel=1e-3)


def test_a_calibration_line_and_a_new_reading_of_the_same_s():
    """x0 = (y0 - a)/b: the line fitted to 5 points and y0, the mean of 3 new readings, share the estimate s. In one group, 3 degrees of
    freedom, and the right coverage; in two declarations, more than 3 (each counted as an estimate of its own)."""
    stdtrit = pytest.importorskip("scipy.special").stdtrit
    rng, N, t = np.random.default_rng(9), 200_000, np.arange(5.0)
    J = np.stack([np.ones(5), t], axis=1)
    C = np.linalg.inv(J.T @ J)
    d = 1.0 + 2.0 * t + 0.05 * rng.standard_normal((N, 5))
    p = d @ J @ C
    s2 = np.sum((d - p @ J.T) ** 2, axis=1) / 3
    y0 = 6.4 + 0.05 * rng.standard_normal((N, 3)).mean(axis=1)
    x0 = (y0 - p[:, 0]) / p[:, 1]
    line, new = s2 * (C[0, 0] + 2 * x0 * C[0, 1] + x0 ** 2 * C[1, 1]) / p[:, 1] ** 2, s2 / 3 / p[:, 1] ** 2
    assert line + new == pytest.approx(s2 * (1 / 3 + 1 / 5 + (x0 - 2) ** 2 / 10) / p[:, 1] ** 2)               # inverse prediction, by hand
    u, two = np.sqrt(line + new), 3 * (line + new) ** 2 / (line ** 2 + new ** 2)
    assert 100 * np.mean(np.abs(x0 - 2.7) <= stdtrit(3, 0.975) * u) == pytest.approx(95.0, abs=0.25)
    assert 100 * np.mean(np.abs(x0 - 2.7) <= stdtrit(two, 0.975) * u) == pytest.approx(91, abs=0.4)
    page = " ".join((DOCS / "examples-metrology.md").read_text(encoding="utf-8").split())
    assert "in 91 % of cases" in page and "np.sum((seen - np.polyval(line, at)) ** 2) / 3" in page and "s2 / len(new)" in page
    for j in range(5):
        m, cov = ec.Model(order=1), np.zeros((3, 3))
        cov[:2, :2], cov[2, 2] = s2[j] * C, s2[j] / 3
        a, b, y = m.correlated([*p[j], y0[j]], cov=cov, df=3)
        i = ((y - a) / b).interval()
        assert i.df == pytest.approx(3) and i.half_width == pytest.approx(stdtrit(3, 0.975) * u[j], rel=1e-8)
        a, b = m.fitted(p[j], s2[j] * C, df=3)
        assert ((m.input(y0[j], std=math.sqrt(s2[j] / 3), df=3) - a) / b).df == pytest.approx(two[j])


def test_gtc_gives_the_same_intervals_in_the_cases_below_95():
    GTC = pytest.importorskip("GTC")
    rng = np.random.default_rng(3)
    for n, k in ((2, None), (3, None), (2, 20)):
        r = rng.standard_normal(n)
        other = (0.1, 0.5) if k is None else (0.1, rng.standard_normal(k).std(ddof=1) / math.sqrt(k), k - 1)
        first = (r.mean(), r.std(ddof=1) / math.sqrt(n), n - 1)
        m = ec.Model(order=1)
        i = sum(m.input(v[0], std=v[1], df=v[2] if len(v) > 2 else INF) for v in (first, other)).interval()
        g = GTC.ureal(*first) + GTC.ureal(*other)
        assert i.df == pytest.approx(g.df, rel=1e-10) and i.half_width == pytest.approx(GTC.reporting.k_factor(g.df, 95) * g.u, rel=1e-8)
    assert "GTC gives the same degrees of freedom and the same intervals" in " ".join((DOCS / "examples-metrology.md").read_text(encoding="utf-8").split())


def test_the_docstring_of_fitted_covers_the_repeated_readings():
    """3 points read twice, σᵢ from the pooled estimate: n(r − 1) = 3 degrees of freedom, whose factor is 3.18; 1.96 would hold 86 %."""
    doc = " ".join(ec.Model.fitted.__doc__.split())
    assert "or n(r − 1) when the σᵢ come from the scatter of r readings at each of the n points" in doc
    assert "Leave it out when the σᵢ are known" in doc and factor(0.855, 3) == pytest.approx(1.96, abs=0.01)


def test_the_docstrings_say_that_one_estimate_is_declared_once():
    for f in (ec.Model.input, ec.Model.input_array):
        assert "too many degrees of freedom" in " ".join(f.__doc__.split())


def test_the_table_of_the_page():
    """How often the interval at 95 % holds the true value: the table of docs/examples-metrology.md, by simulation. The formulas of the
    interval are written here without the library."""
    stdtrit = pytest.importorskip("scipy.special").stdtrit
    rng, N = np.random.default_rng(5), 200_000

    def readings(true, u, n):
        d = true + u * math.sqrt(n) * rng.standard_normal((N, n))
        return d.mean(axis=1), d.std(axis=1, ddof=1) / math.sqrt(n)

    def held(y, true, u, nu):
        return 100 * np.mean(np.abs(y - true) <= stdtrit(nu, 0.975) * u)

    def known_too(n, r):
        y, s = readings(0.0, 1.0, n)
        return held(y + r * rng.standard_normal(N), 0.0, np.sqrt(s ** 2 + r ** 2), (s ** 2 + r ** 2) ** 2 * (n - 1) / s ** 4)

    x, u = readings(1.0, 1.0, 3)
    c, d = readings(0.0, 1 / math.sqrt(2), 2), readings(0.0, 1 / math.sqrt(20), 20)
    w = c[1] ** 2 + d[1] ** 2
    known = 2 * rng.uniform(-math.sqrt(3), math.sqrt(3), N)
    a, b = readings(0.0, 1 / math.sqrt(4), 4), readings(0.0, 1 / math.sqrt(6), 6)                         # the same scatter
    e, square = readings(0.5, 0.3, 5), readings(1.0, 0.5, 5)
    v = a[1] ** 2 + b[1] ** 2
    U = stdtrit(4, 0.975) * 2 * np.abs(square[0]) * square[1]
    rates = {"the mean of 3 normal readings": held(x, 1.0, u, 2),
             "the sum of two means, of 4 and 6 readings of the same scatter": held(a[0] + b[0], 0.0, np.sqrt(v), v ** 2 / (a[1] ** 4 / 3 + b[1] ** 4 / 5)),
             "the mean of 3 readings, plus a rectangular error with twice the standard deviation of this mean":
                 held(x + known, 1.0, np.sqrt(u ** 2 + 4), (u ** 2 + 4) ** 2 / (u ** 4 / 2)),
             "the mean of 2 readings, plus a known normal error with half the standard deviation of this mean": known_too(2, 0.5),
             "the mean of 3 readings, plus the same": known_too(3, 0.5),
             "the sum of the means of 2 and of 20 readings of the same scatter": held(c[0] + d[0], 0.0, np.sqrt(w), w ** 2 / (c[1] ** 4 + d[1] ** 4 / 19)),
             "exp(x), x being the mean of 5 readings; the mean has the standard deviation 0.3":
                 held(np.exp(e[0]), math.exp(0.5), np.exp(e[0]) * e[1], 4),
             "x² at x = 1, x being the mean of 5 readings; the mean has the standard deviation 0.5":
                 held(square[0] ** 2, 1.0, 2 * np.abs(square[0]) * square[1], 4)}
    page = (DOCS / "examples-metrology.md").read_text(encoding="utf-8")
    for case, rate in rates.items():
        written = re.search(re.escape(f"| {case} | ") + r"(\d+) % \|", page)
        assert written and rate == pytest.approx(float(written.group(1)), abs=0.65), (case, rate)
    for ratio in (0.25, 0.5, math.sqrt(4 / 6), 2.0, 4.0):
        first = ratio * a[0], ratio * a[1]
        v = first[1] ** 2 + b[1] ** 2
        assert 93.8 < held(first[0] + b[0], 0.0, np.sqrt(v), v ** 2 / (first[1] ** 4 / 3 + b[1] ** 4 / 5)) < 96, ratio
    assert "94 to 96 % when one scatter is up to four times the other" in " ".join(page.split())
    assert known_too(10, 0.5) == pytest.approx(95, abs=0.65) and "with 10 readings instead of 2, the rate is 95 %" in page
    shifted, su = readings(1.3, 0.1, 5)                                                           # a declared bias of 0.3, true value 1
    U3 = stdtrit(4, 0.975) * su
    rates = [100 * np.mean(np.abs(v - 1.0) <= half) for v, half in ((shifted, U3), (shifted - 0.3, U3), (square[0] ** 2 - square[1] ** 2, U))]
    assert rates == pytest.approx([38, 95, 86], abs=0.65)
    assert "of three standard deviations leaves 38 % instead of 95 for the mean of five readings" in " ".join(page.split()) and "the rate would be 86 %" in page
    below, above = np.mean(square[0] ** 2 + U < 1), np.mean(square[0] ** 2 - U > 1)
    assert round(10 * below / (below + above)) == 9 and "nine misses in ten are intervals that lie too low" in page
    (p, u), (q, w) = readings(1.0, 0.1, 5), readings(1.0, 0.1, 5)                                 # the quotient of two means
    u, w = u / q, w * p / q ** 2
    U = stdtrit(4 * (u ** 2 + w ** 2) ** 2 / (u ** 4 + w ** 4), 0.975) * np.hypot(u, w)
    below, above = np.mean(p / q + U < 1), np.mean(p / q - U > 1)
    assert 100 * (1 - below - above) == pytest.approx(95, abs=0.75) and round(4 * below / (below + above)) == 3
    assert "each with a standard deviation of 10 % of its value, three misses in four are intervals that lie too low" in " ".join(page.split())
    assert 0.5 ** 2 / (2 * 0.5) == 0.25 and "The bias, a quarter of the standard deviation there" in page
    m = ec.Model(order=1)
    data = rng.standard_normal((3, 6))                                                                 # the call of the page
    assert m.correlated(data.mean(axis=1), cov=np.cov(data) / 6, df=6 - 1)[1].std == pytest.approx(data[1].std(ddof=1) / math.sqrt(6))
