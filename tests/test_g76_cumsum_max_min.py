"""G76: ``cumsum``, ``max`` and ``min`` of arrays of quantities, against successive additions, exact rationals, closed
forms and the element chosen by hand; a tie at the maximum gives one TieWarning, at the line of the call."""

import itertools
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st
from test_s46_docs import run


def silent(fn):
    """fn() raises no warning at all (every warning is an error here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()


def parts(q):
    """Everything a quantity carries, as text: equal only when every number is, bit for bit (−0.0 is not 0.0)."""
    out = [q.value, dict(q.sharp)]
    if q.model.order == 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ec.DegenerateFirstOrderWarning)
            out += [q.bias, q.summary().assumed_zero_bias]
        try:
            out.append(sorted(ec.contributions(q, kind="bias", by="source").items()))
        except ec.NotTrackedError:
            pass
    return repr(out)


def table(shape, order=2, bb=False, certified=False, seed=1):
    """An array computed from inputs that share sources, with declared and undeclared biases."""
    rng = np.random.default_rng(seed)
    m = ec.Model(order=order, bias_breakdown=bb, certified=certified)
    kw = {} if order == 1 else {"bias": 0.01}
    x = m.input_array(rng.normal(size=shape), std=0.3, name="x", **kw)
    y = m.input_array(rng.normal(size=shape[-1]), std=0.2, name="y")
    return x * y + x * x


# ---------------------------------------------------------------------------------------------------------------------
# cumsum
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order,bb", [(1, False), (2, False), (2, True)])
def test_cumsum_is_the_successive_addition_bit_for_bit(order, bb):
    a = table((3, 4), order, bb)
    for axis, lines in ((0, [[a[i, j] for i in range(3)] for j in range(4)]), (1, [list(a[i]) for i in range(3)])):
        for c in (a.cumsum(axis), a.cumsum(axis=axis - 2), np.cumsum(a, axis=axis), np.cumsum(a, axis)):
            assert isinstance(c, ec.QuantityArray) and c.shape == (3, 4)
            for k, line in enumerate(lines):
                got = c[:, k] if axis == 0 else c[k]
                assert [parts(q) for q in got] == [parts(q) for q in itertools.accumulate(line)]
    for c in (a.cumsum(), np.cumsum(a), a.ravel().cumsum(0)):
        assert c.shape == (12,)
        assert [parts(q) for q in c] == [parts(q) for q in itertools.accumulate(a.ravel())]


def test_cumsum_of_a_three_dimensional_array_and_shapes_of_numpy():
    a = table((2, 3, 4))
    for axis in (None, 0, 1, 2, -1, -2, -3):
        c = a.cumsum(axis)
        want = np.cumsum(a.values, axis=axis)
        assert c.shape == want.shape and c.values.tobytes() == want.tobytes()
        np.testing.assert_allclose(c.bias, np.cumsum(a.bias, axis=axis), rtol=1e-15)
    one = ec.array(a[0, 0, 0])                                  # 0-d: one element, as np.cumsum of a 0-d array
    assert one.ndim == 0 and one.cumsum().shape == (1,) and parts(one.cumsum()[0]) == parts(a[0, 0, 0])
    assert a[:0].cumsum().shape == (0,) and a[:0].cumsum(1).shape == (0, 3, 4)


@pytest.mark.parametrize("order", [1, 2])
def test_the_last_cumulative_sum_is_the_sum_up_to_rounding(order):
    a = table((50, 7), order, bb=order == 2)
    for last, total in ((a.cumsum()[-1], a.sum()), (a.cumsum(0)[-1, 3], a.sum(0)[3]),
                        (a.cumsum(1)[5, -1], a.sum(1)[5])):
        assert last.value == pytest.approx(total.value, rel=1e-13)
        assert last.sharp.keys() == total.sharp.keys()
        assert all(last.sharp[k] == pytest.approx(v, rel=1e-13, abs=1e-15) for k, v in total.sharp.items())
        if order == 2:
            assert last.bias == pytest.approx(total.bias, rel=1e-13)
            assert last.summary().assumed_zero_bias == total.summary().assumed_zero_bias


def test_covariances_of_a_cumulative_sum_in_closed_form():
    """Reading errors σ_k and one error of calibration g common to all, P the cumulative sum of the values:
    Γ[S_i, S_j] = Σ_{k ≤ min(i, j)} σ_k² + g² P_i P_j."""
    p, sd, g = np.array([3.0, 1.0, 4.0, 1.5]), np.array([0.1, 0.2, 0.3, 0.4]), 0.05
    m = ec.Model(order=1)
    s = (m.input_array(p, std=sd) + m.input(0.0, std=g) * p).cumsum()
    own, total = np.cumsum(sd ** 2), np.cumsum(p)
    want = [[own[min(i, j)] + g ** 2 * total[i] * total[j] for j in range(4)] for i in range(4)]
    np.testing.assert_allclose(s.cov(), want, rtol=1e-14)


def test_cumsum_marks_only_the_partial_sums_that_hold_the_group():
    m = ec.Model(order=2)
    a = ec.array([m.input(1.0, std=0.1, bias=0.0, name="a"), m.input(1.0, std=0.1, name="b"),
                  m.input(1.0, std=0.1, bias=0.0, name="c")])
    assert [q.summary().assumed_zero_bias for q in a.cumsum()] == [(), ("b",), ("b",)]


def test_cumsum_and_max_keep_the_dependency_on_an_error():
    """x³ at 0 has no error left at this order, but is not a constant: √ is refused there, accepted at a constant 0."""
    m = ec.Model(order=1)
    x = m.input(0.0, std=1.0) ** 3
    c = ec.array([0.0, x, 0.0]).cumsum()
    assert ec.sqrt(c[0]).value == 0.0
    for q in (c[1], c[2], ec.array([x, -1.0]).max(), ec.array([[x, -1.0]]).max(axis=1)[0]):
        with pytest.raises(ec.NonDifferentiableError):
            ec.sqrt(q)


def test_cumsum_overflow_is_refused():
    m = ec.Model(order=1)
    with np.errstate(over="ignore"), pytest.raises(ec.NonFiniteError):
        m.input_array([1e308, 1e308], std=1.0).cumsum()


@pytest.mark.parametrize("bb", [False, True])
def test_certified_cumsum_is_each_partial_sum_rounded_once(bb):
    m = ec.Model(order=2, certified=True, bias_breakdown=bb)
    v = np.array([[1.0, 1e-30, 1e16, 3.0], [0.1, 0.2, 0.3, -0.6], [1e100, 1.0, -1e100, 5e-324],
                  [1.0, -1.0, 2.0, -0.0]])
    x = m.input_array(v, std=0.1, bias=v / 7)
    a = x * m.input(3.0, std=0.7)
    for axis in (0, 1):
        c = a.cumsum(axis)
        for name in ("values", "bias"):
            exact = np.cumsum(np.vectorize(Fraction, otypes=[object])(getattr(a, name)), axis=axis)
            assert getattr(c, name).tolist() == np.vectorize(float)(exact).tolist()
        for ix in np.ndindex(v.shape):
            head = tuple(slice(i + 1) if d == axis else i for d, i in enumerate(ix))
            want = parts(a[head].sum())
            assert parts(c[ix]) == want
    assert a.cumsum(1).values[3].tolist() == [3.0, 0.0, 6.0, 6.0]                    # an exact cancellation
    assert parts(a.cumsum()[-1]) == parts(a.sum())
    assert a[:0].cumsum(1).shape == (0, 4)


def test_complex_cumsum_is_that_of_the_parts():
    m = ec.Model(order=2)
    z = m.complex_input_array([[1 + 2j, 3 - 1j], [-0.5j, 2.0]], std=0.1, pseudo_variance=0.004j, bias=0.01 + 0.02j) ** 2
    for axis in (None, 0, -1):
        for c in (z.cumsum(axis), np.cumsum(z, axis=axis)):
            assert isinstance(c, ec.ComplexQuantityArray)
            assert [parts(q) for q in c.real.ravel()] == [parts(q) for q in z.real.cumsum(axis).ravel()]
            assert [parts(q) for q in c.imag.ravel()] == [parts(q) for q in z.imag.cumsum(axis).ravel()]
    zeros = ec.array([complex(-0.0, -0.0), m.complex_input(complex(-0.0, 0.0), std=0.1, pseudo_variance=0.0)])
    c = zeros.cumsum()                                          # the signs of the zeros of the additions in order
    assert [math.copysign(1, q.value.real) for q in c] == [-1, -1] and math.copysign(1, c[1].value.imag) == 1


# ---------------------------------------------------------------------------------------------------------------------
# max, min
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order,bb", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("name", ["max", "min"])
def test_the_element_chosen_with_all_its_errors(name, order, bb):
    a = table((2, 3, 4), order, bb)
    method, arg = getattr(a, name), getattr(np, "arg" + name)
    q = silent(method)
    assert isinstance(q, ec.Quantity) and parts(q) == parts(a.ravel()[int(arg(a.values))])
    for axis in (0, 1, 2, -1, (0, 2), (2, 0), (1, -1), (), (0, 1, 2)):
        want = getattr(np, name)(a.values, axis=axis)
        for r in (silent(lambda: method(axis)), silent(lambda: getattr(np, name)(a, axis=axis)),
                  silent(lambda: getattr(np, "a" + name)(a, axis))):
            if np.ndim(want) == 0:
                assert parts(r) == parts(q)
                continue
            assert r.shape == want.shape and r.values.tobytes() == want.tobytes()
            for ix in np.ndindex(want.shape):                   # the values are distinct: they tell the element
                (i,) = np.flatnonzero(a.values.ravel() == want[ix])
                assert parts(r[ix]) == parts(a.ravel()[int(i)])


def test_an_array_of_inputs_gives_its_registered_objects():
    m = ec.Model(order=2)
    x = m.input_array([[1.0, 5.0], [7.0, 2.0]], std=0.1, name="x")
    assert x.max() is x[1, 0] and np.min(x) is x[0, 0]
    assert x.max(axis=0)[1] is x[0, 1] and x.min(axis=1)[1] is x[1, 1]
    assert ec.gamma(x.max(), x[1, 0]) == x[1, 0].gamma


def _ties(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = fn()
    assert all(w.category is ec.TieWarning for w in rec)
    return r, rec


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name", ["max", "min"])
def test_a_tie_warns_once_at_the_line_of_the_call_and_gives_the_first(name, order):
    m = ec.Model(order=order)
    x = m.input_array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]], std=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], name="x")
    for call, first in ((lambda: getattr(x, name)(), x[0, 0]), (lambda: getattr(np, name)(x), x[0, 0]),
                        (lambda: getattr(np, "a" + name)(x), x[0, 0])):
        r, rec = _ties(call)
        assert r is first and len(rec) == 1
        assert rec[0].filename == __file__ and "tie" in str(rec[0].message) and "2.0" in str(rec[0].message)
    for axis, first in ((0, x[0]), (1, x[:, 0]), ((0, 1), x[0, 0])):
        r, rec = _ties(lambda: getattr(x, name)(axis))
        assert len(rec) == 1 and (r is first or all(p is q for p, q in zip(r, first)))
    assert _ties(lambda: max([x[0, 0], x[0, 1], x[0, 2]]))[0] is x[0, 0]          # the one of max(list)


def test_only_a_tie_at_the_maximum_between_different_errors_warns():
    m = ec.Model(order=2)
    x, y, z = (m.input(v, std=0.1, bias=0.0, name=n) for v, n in ((1.0, "x"), (1.0, "y"), (2.0, "z")))
    a = ec.array([x, y, z])
    assert silent(a.max) is z                                   # the tie x, y is not at the maximum…
    assert len(_ties(a.min)[1]) == 1                            # … but at the minimum
    b = ec.array([[x, z], [z, y]])
    silent(lambda: b.max(axis=1))
    assert len(_ties(lambda: b.max())[1]) == 0                  # z twice: the same errors
    silent(ec.array([x, x + 0.0, x]).max)
    silent(ec.array([3.0, x, 3.0]).max)                         # two exact constants
    for tie in ([x, 1.0], [1.0, x], [x, x, x, y], [x, m.input(1.0, std=0.0, bias=0.2)],
                [m.input(1.0, std=0.0, bias=0.1), m.input(1.0, std=0.0, bias=0.2)], [x, x + (z - 2.0) * 1e-300]):
        r, rec = _ties(ec.array(tie).max)
        assert len(rec) == 1 and r.value == 1.0 and parts(r) == parts(ec.array(tie)[0])
    # a tie in one line only, among lines without a tie
    c = ec.array([[z, x], [x, y], [y, z]])
    r, rec = _ties(lambda: c.max(axis=1))
    assert len(rec) == 1 and "(1.0)" in str(rec[0].message) and [parts(q) for q in r] == [parts(q) for q in (z, x, z)]


def test_zeros_of_either_sign_are_a_tie():
    m = ec.Model(order=1)
    n, p = m.input(-0.0, std=0.1), m.input(0.0, std=0.2)
    for pair in ([n, p], [p, n]):
        for f in (ec.array(pair).max, ec.array(pair).min):
            r, rec = _ties(f)
            assert r is pair[0] and len(rec) == 1


def test_a_tie_warning_turned_into_an_error_propagates():
    x = ec.Model(order=1).input_array([1.0, 1.0], std=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ec.TieWarning):
            x.max()


def test_dimension_zero_and_empty_arrays():
    m = ec.Model(order=2)
    q = m.input(2.0, std=0.1, name="q")
    assert ec.array(q).max() is q and np.min(ec.array(q)) is q
    a = m.input_array(np.ones((2, 3)), std=0.1)
    for f in (a[:0].max, a[:0].min, lambda: np.max(a[:0]), lambda: a[:0].max(axis=0), lambda: a[:, :0].min(axis=1)):
        with pytest.raises(ec.DomainError, match="(max|min) of an empty array"):
            f()
    assert a[:0].max(axis=1).shape == (0,)                      # as NumPy: no line to read


def test_certified_mode_chooses_and_warns_without_a_refusal():
    m = ec.Model(order=2, certified=True)
    x = m.input_array([1.0, 3.0, 3.0], std=[0.1, 0.2, 0.3], bias=0.0)
    r, rec = _ties(x.max)
    assert r is x[1] and len(rec) == 1
    y = x * x / 7.0
    assert parts(silent(y.min)) == parts(y[0])


# ---------------------------------------------------------------------------------------------------------------------
# Layer 3: the ties are recorded, not reported, by the internal models
# ---------------------------------------------------------------------------------------------------------------------
def test_an_internal_model_records_the_tie():
    from errorcalculus.structures import _jet_model
    for f in (lambda a: a.max(), np.min, lambda a: a.max(axis=0), lambda a: max(list(a))):
        m = _jet_model(2)
        a = m.input_array([1.0, 1.0], std=[1.0, 2.0], bias=0.0)
        r = silent(lambda: f(a))
        assert r is a[0] and m._tie_met
        m = _jet_model(2)
        silent(lambda: f(m.input_array([1.0, 2.0], std=1.0, bias=0.0)))
        assert not m._tie_met


def test_a_coefficient_with_a_corner_is_reported_as_with_the_max_of_a_list():
    def structure(top):
        return silent(lambda: st.ErrorStructure.from_density(lambda x: 1 + 0 * x, top, support=(0.0, 1.0)))

    one, half = np.array([1.0, 0.0]), np.array([0.0, 0.5])
    a, b = structure(lambda x: max([x, 0.5])), structure(lambda x: np.max(one * x + half))
    (va, ra), (vb, rb) = (_ties(lambda: s.drift(at=0.5)) for s in (a, b))
    assert len(ra) == len(rb) == 1 and rb[0].filename == __file__ and va == vb
    assert silent(lambda: a.drift(at=0.75)) == silent(lambda: b.drift(at=0.75))


# ---------------------------------------------------------------------------------------------------------------------
# Arguments, refusals, messages
# ---------------------------------------------------------------------------------------------------------------------
def test_neutral_arguments_are_accepted_and_the_others_refused_by_name():
    a = table((2, 3))
    assert parts(np.max(a, axis=None, out=None, keepdims=False)) == parts(a.max())
    assert parts(np.cumsum(a, axis=None, dtype=None, out=None)[-1]) == parts(a.cumsum()[-1])
    for call in (lambda f: f(a, out=np.zeros(3)), lambda f: f(a, keepdims=True), lambda f: f(a, initial=0.0),
                 lambda f: f(a, where=a.values > 0)):
        for f in (np.max, np.min, np.amax, np.amin):
            with pytest.raises(ec.UnsupportedOperationError, match=r"np\.(max|min) on quantities supports only"):
                call(f)
    for kw in ({"dtype": float}, {"out": np.zeros(6)}):
        with pytest.raises(ec.UnsupportedOperationError, match=r"np\.cumsum on quantities supports only"):
            np.cumsum(a, **kw)
        with pytest.raises(ec.UnsupportedOperationError, match=r"np\.cumsum on quantities supports only"):
            np.cumsum(a + 1j, **kw)


def test_axes_are_checked():
    a = table((2, 3))
    for f, what in ((a.cumsum, "cumsum"), (a.max, "max"), (a.min, "min")):
        for axis in (2, -3):
            with pytest.raises(ec.InputError, match=f"axis {axis} is out of bounds for an array of dimension 2"):
                f(axis)
        for axis in (True, 0.5, "x"):
            with pytest.raises(ec.InputError, match=f"{what}: the axis must be an integer"):
                f(axis)
    with pytest.raises(ec.InputError, match="cumsum: the axis must be an integer, got tuple"):
        a.cumsum((0, 1))
    with pytest.raises(ec.InputError, match="max: duplicate axis"):
        a.max((0, -2))
    with pytest.raises(ec.InputError, match="sum/mean: duplicate axis"):
        a.sum((0, 0))


def test_complex_quantities_have_no_order():
    z = ec.array([1j, ec.Model(order=1).input(1.0, std=0.1)])
    for f in (z.max, z.min, lambda: np.max(z), lambda: np.amin(z, axis=0)):
        with pytest.raises(ec.UnsupportedOperationError, match=r"no order.*\.real and \.imag"):
            f()


def test_the_refusals_say_where_to_go():
    m = ec.Model(order=1)
    a, b = m.input_array([1.0, 4.0], std=0.1), m.input_array([2.0, 3.0], std=0.1)
    for f in (np.argmax, np.sort, np.ptp, np.median):
        with pytest.raises(ec.UnsupportedOperationError, match=rf"function {f.__name__} is not supported.*a\.values"):
            f(a)
    assert a[a.values.argmax()] is a[1] and a[a.values.argsort()[::-1]][0] is a[1]          # what the message suggests
    for f, name in ((np.maximum, "max"), (np.minimum, "min"), (np.fmax, "max"), (np.fmin, "min")):
        for args in ((a, b), (a[0], b[0]), (a, 2.0)):
            with pytest.raises(ec.UnsupportedOperationError, match=rf"np\.stack\(\[a, b\]\)\.{name}\(axis=0\)"):
                f(*args)
    assert [q.value for q in np.stack([a, b]).max(axis=0)] == [2.0, 4.0]


# ---------------------------------------------------------------------------------------------------------------------
# Near ties, and the pages
# ---------------------------------------------------------------------------------------------------------------------
def mean_of_the_larger(d, theta):
    """E max(X, Y) − x for X − Y ~ N(d, θ²), d = x − y ≥ 0: max(X, Y) = Y + (X − Y)⁺, and E(D⁺) = d·Φ(d/θ) + θ·φ(d/θ)."""
    r = d / theta
    return theta * math.exp(-r * r / 2) / math.sqrt(2 * math.pi) - d * 0.5 * math.erfc(r / math.sqrt(2))


def test_the_mean_of_the_larger_of_two_against_an_integral():
    mpmath = pytest.importorskip("mpmath")
    for d, theta in ((0.0, 1.0), (0.5, math.sqrt(2)), (2.0, 0.7)):
        exact = mpmath.quad(lambda t: max(-d, theta * t) * mpmath.npdf(t), [-mpmath.inf, -d / theta, mpmath.inf])
        assert mean_of_the_larger(d, theta) == pytest.approx(float(exact), rel=1e-12)


def test_a_near_tie_is_silent_and_a_simulation_shows_the_bias():
    m = ec.Model(order=2)
    x = m.input_array([1.05, 1.0], std=0.1, bias=0.0)
    q = silent(x.max)
    assert (q.value, q.std, q.bias) == (1.05, 0.1, 0.0)
    r = silent(lambda: ec.compare_methods(lambda v: np.max(v, axis=0), [x], seed=2, n_samples=200_000,
                                          methods=("calculus", "monte_carlo"))).results
    want = mean_of_the_larger(0.05, 0.1 * math.sqrt(2))
    assert r["calculus"].bias == 0.0 and abs(r["monte_carlo"].bias - want) < 5 * r["monte_carlo"].bias_stderr
    assert want > 0.034 and r["monte_carlo"].bias_stderr < 0.001


def test_the_example_of_the_concepts_page():
    """Ten readings 0.01 apart, std 0.1: E max by one integral, ∫ (1 − Π F_i) − ∫ Π F_i, against the page."""
    ns, checked = silent(lambda: run("concepts.md"))
    assert checked >= 3
    x = 20.0 + 0.01 * np.arange(10)
    t = np.linspace(18.0, 22.0, 40001)
    F = np.prod([[0.5 * math.erfc(-(u - v) / 0.1 / math.sqrt(2)) for u in t[::10]] for v in x], axis=0)
    mean = 22.0 - np.sum((F[1:] + F[:-1]) / 2) * 1e-3
    r = ns["result"].results["monte_carlo"]
    assert ns["hottest"].value == 20.09 and ns["hottest"].bias == 0.0
    assert abs(r.bias - (mean - 20.09)) < 5 * r.bias_stderr and round(mean - 20.09, 2) == 0.12


def test_the_energy_of_the_getting_started_page():
    ns, _ = silent(lambda: run("getting-started.md"))
    p = np.array([120.0, 135.0, 128.0, 140.0])
    np.testing.assert_allclose(ns["energy"].values, np.cumsum(p), rtol=1e-15)
    std = np.sqrt(9.0 * np.arange(1, 5) + (0.02 * np.cumsum(p)) ** 2)
    np.testing.assert_allclose(ns["energy"].std, std, rtol=1e-14)
