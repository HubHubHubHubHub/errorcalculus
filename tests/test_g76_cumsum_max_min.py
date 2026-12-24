"""G76: ``cumsum``, ``max`` and ``min`` of arrays of quantities, against successive additions, exact rationals, closed
forms and the element chosen by hand; a tie at the maximum gives one TieWarning, at the line of the call."""

import itertools
import math
import os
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


def value(fn):
    """fn(), whatever is said of close values (tests/test_s48_near_ties.py)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "(max|min) of close values", ec.TieWarning)
        return fn()


# for the tests that read the elements chosen among close values; the warning itself: tests/test_s48_near_ties.py
close_values = pytest.mark.filterwarnings("ignore:(max|min) of close values:errorcalculus.TieWarning")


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
    q = value(method)
    assert isinstance(q, ec.Quantity) and parts(q) == parts(a.ravel()[int(arg(a.values))])
    for axis in (0, 1, 2, -1, (0, 2), (2, 0), (1, -1), (), (0, 1, 2)):
        want = getattr(np, name)(a.values, axis=axis)
        for r in (value(lambda: method(axis)), value(lambda: getattr(np, name)(a, axis=axis)),
                  value(lambda: getattr(np, "a" + name)(a, axis))):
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
    for axis, first in ((0, x[0]), (1, x[:, 0]), ((0, 1), x[0, 0]), ((1, 0), x[0, 0])):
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
    near = m.input(math.nextafter(1.0, 2.0), std=0.2, bias=0.0)      # one unit in the last place: not a tie, close values
    for f, chosen in ((ec.array([x, near]).max, near), (ec.array([x, near]).min, x)):
        r, rec = _ties(f)
        assert r is chosen and len(rec) == 1 and "of close values" in str(rec[0].message)
    d = m.input_array([[1.0, 2.0], [2.0, 1.0]], std=0.1, bias=0.0)
    for axis in ((0, 1), (1, 0)):                                # the first in C order, whatever the order of the axes
        assert _ties(lambda: d.max(axis))[0] is d[0, 1] and _ties(lambda: d.min(axis))[0] is d[0, 0]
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


def test_a_tie_met_inside_numpy_is_reported_at_the_line_of_the_user():
    x = ec.Model(order=1).input_array([1.0, 1.0], std=0.1)
    for f in (lambda: np.max([x[0], x[1]]), lambda: np.less(x, 1.0), lambda: np.sort([x[0], x[1]]), lambda: x[0] < x[1],
              lambda: x[0] < 1.0, lambda: x <= x[::-1], lambda: max([x[0], x[1]])):
        rec = _ties(f)[1]
        assert rec and all(w.filename == __file__ for w in rec)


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


def test_a_function_with_a_corner_is_refused_with_the_max_of_a_list_and_warned_with_that_of_an_array():
    """The two sides are compared for max([x, 0.5]); this check does not follow an array: a value, with a warning."""
    S, one, half = st.uniform(0.0, 1.0, gamma=1.0), np.array([1.0, 0.0]), np.array([0.0, 0.5])
    for read in (S.gamma, S.local_bias):
        with pytest.raises(ec.NonDifferentiableError):
            read(lambda x: max([x, 0.5]), at=0.5)
        rec = _ties(lambda: read(lambda x: np.max(one * x + half), at=0.5))[1]
        assert len(rec) == 1 and "cannot follow the function" in str(rec[0].message)


def test_the_drift_of_a_coefficient_with_a_corner_has_the_value_of_the_max_of_a_list_and_one_warning():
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
@close_values
def test_neutral_arguments_are_accepted_and_the_others_refused_by_name():
    a = table((2, 3))
    assert parts(np.max(a, axis=None, out=None, keepdims=False)) == parts(a.max(keepdims=False)) == parts(a.max())
    assert parts(np.cumsum(a, axis=None, dtype=None, out=None)[-1]) == parts(a.cumsum()[-1])
    for call in (lambda f: f(a, out=np.zeros(3)), lambda f: f(a, initial=0.0), lambda f: f(a, where=a.values > 0)):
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


def advice(fn, expression, **names):
    """The value of ``expression``, which the refusal of fn must print word for word."""
    with pytest.raises(ec.UnsupportedOperationError) as e:
        fn()
    assert expression in str(e.value), str(e.value)
    return eval(expression, {"np": np, "ec": ec, **names})


def check(got, F, a):
    """got, computed from the inputs a (std 0.1), against F on arrays of floats: values, and Γ by differences of F."""
    got = ec.array([got]) if isinstance(got, (ec.Quantity, ec.ComplexQuantity)) else ec.array(got)
    v = a.values
    want = np.asarray(F(v))
    np.testing.assert_allclose(got.values.reshape(want.shape), want, rtol=1e-14, atol=1e-14)
    g = np.zeros(want.shape)
    for ix in np.ndindex(v.shape):
        h = np.zeros(v.shape)
        h[ix] = 1e-6
        g += ((np.asarray(F(v + h)) - np.asarray(F(v - h))) / 2e-6 * 0.1) ** 2
    np.testing.assert_allclose(got.gamma.reshape(want.shape), g, rtol=1e-7, atol=1e-12)


V1 = np.array([1.3, 4.1, 2.2, 3.6, 0.7])
V2 = np.array([[1.3, 4.1, 2.2], [3.6, 0.7, 2.9], [0.4, 9.0, 0.2], [0.1, 0.5, 0.3]])


@close_values
@pytest.mark.parametrize("v", [V1, V2])
def test_each_refusal_prints_an_expression_that_runs(v):
    a = ec.Model(order=1).input_array(v, std=0.1)
    t = np.arange(v.shape[-1]) ** 2 / 3.0
    trapezoid = getattr(np, "trapezoid", None) or np.trapz              # NumPy 2 renamed it
    for f, expression in ((np.argmax, "a.values.argmax()"), (np.argmin, "a.values.argmin()"),
                          (np.argsort, "a.values.argsort()")):
        assert np.array_equal(advice(lambda: f(a), expression, a=a), f(v))
    for f, expression, F in (
            (np.argmax, "a.ravel()[a.values.argmax()]", np.max),
            (np.argmin, "a.ravel()[a.values.argmin()]", np.min),
            (np.sort, "a.ravel()[a.values.argsort(axis=None)]", lambda u: np.sort(u, axis=None)),
            (np.ptp, "a.max() - a.min()", np.ptp),
            (np.diff, "a[..., 1:] - a[..., :-1]", np.diff),
            (lambda a: trapezoid(a, t), "((a[..., 1:] + a[..., :-1]) / 2 * np.diff(t)).sum(axis=-1)",
             lambda u: trapezoid(u, t)),
            (np.std, "ec.sqrt(((a - a.mean()) ** 2).mean())", np.std),
            (np.var, "((a - a.mean()) ** 2).mean()", np.var)):
        check(advice(lambda: f(a), expression, a=a, t=t), F, a)


@pytest.mark.parametrize("v", [V1, V2])
def test_the_wrapping_that_the_other_refusals_print_runs(v):
    a = ec.Model(order=1).input_array(v, std=0.1)
    expression = "ec.wrap(f, array_input=True)(a.ravel())"
    for F in (np.median, np.prod, np.linalg.norm, lambda u: np.percentile(u, 30), lambda u: np.average(u, weights=v)):
        check(advice(lambda: F(a), expression, a=a, f=lambda u: F(u.reshape(v.shape))), F, a)
    for F in (lambda u: np.clip(u, 0.45, 3.0), lambda u: np.cumprod(u, axis=0), lambda u: np.where(u > 2.0, u, 0.0),
              lambda u: np.gradient(u, axis=-1)):
        with pytest.raises(ec.UnsupportedOperationError, match="n_outputs=k"):
            np.clip(a, 0.45, 3.0)
        f = ec.wrap(lambda u: F(u.reshape(v.shape)).ravel(), array_input=True, n_outputs=v.size)
        check(f(a.ravel()), F, a)


def test_an_expression_says_what_it_computes_and_that_it_does_not_read_the_other_arguments():
    a = ec.Model(order=1).input_array(V2, std=0.1)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    for f, scope in ((np.argmax, "flattened"), (np.argmin, "flattened"), (np.argsort, "last axis"),
                     (np.sort, "all the elements"), (np.ptp, "all the elements"), (np.diff, "last axis"),
                     (trapezoid, "last axis"), (np.std, "all the elements, with ddof=0"),
                     (np.var, "all the elements, with ddof=0")):
        for kw in ({}, {"axis": 0}):
            with pytest.raises(ec.UnsupportedOperationError) as e:
                f(a, **kw)
            assert scope in str(e.value) and ("other arguments of this call are not read" in str(e.value)) == bool(kw)
    for call in (lambda: np.std(a, ddof=1), lambda: np.diff(a, 2), lambda: trapezoid(a, dx=0.5)):
        with pytest.raises(ec.UnsupportedOperationError, match="other arguments of this call are not read: adapt"):
            call()


@pytest.mark.parametrize("v", [V1, V2])
def test_the_refusal_of_a_function_that_moves_elements_prints_an_exact_indexing(v):
    a = ec.Model(order=2).input_array(v, std=0.1)
    b, x = a * a, a.ravel()
    expression = "a.ravel()[f(np.arange(a.size).reshape(a.shape))]"
    for F in (np.ravel, np.squeeze, np.flip, np.copy, np.atleast_2d, np.atleast_3d, lambda u: np.expand_dims(u, 0),
              lambda u: np.roll(u, 2), lambda u: np.take(u, [2, 0], axis=0), lambda u: np.swapaxes(u, 0, -1),
              lambda u: np.moveaxis(u, 0, -1), lambda u: np.broadcast_to(u, (2, *v.shape)),
              lambda u: np.repeat(u, 2, axis=0), lambda u: np.tile(u, 2), lambda u: np.delete(u, 1, axis=0)):
        r = advice(lambda: F(a), expression, a=a, f=F)
        where = F(np.arange(v.size).reshape(v.shape))
        assert r.shape == where.shape and all(p is x[int(k)] for p, k in zip(r.ravel(), where.ravel()))
    for F in (np.hstack, np.vstack, np.dstack, np.column_stack):
        for two, want in (("np.concatenate([a, b], axis=0)", np.concatenate([v, v * v])),
                          ("np.stack([a, b], axis=0)", np.stack([v, v * v]))):
            assert np.array_equal(advice(lambda: F([a, b]), two, a=a, b=b).values, want)


def test_the_refusal_of_a_rounding_function_does_not_advise_wrap():
    a = ec.Model(order=1).input_array(V1, std=0.1)
    for f in (np.round, np.around, np.fix):
        assert np.array_equal(advice(lambda: f(a), "np.round(a.values, 2)", a=a), V1)
        with pytest.raises(ec.UnsupportedOperationError, match="zero almost everywhere") as e:
            f(a)
        assert "wrap" not in str(e.value)


def test_a_zero_hessian_gives_the_bias_of_a_piecewise_linear_function_of_close_values():
    v = np.array([293.12, 293.13, 293.16, 293.18, 293.19])                      # kelvins: values closer than a step
    a = ec.Model(order=2).input_array(v, std=0.02, bias=[0.0, 0.0, 0.003, 0.0, 0.001])
    with pytest.raises(ec.UnsupportedOperationError, match="order 2.*hessian=lambda v: np.zeros"):
        np.median(a)
    zero = eval("lambda v: np.zeros((v.size, v.size))", {"np": np})
    for F, k in ((np.median, 2), (np.max, 4)):
        q = silent(lambda: ec.wrap(F, array_input=True, hessian=zero)(a))
        assert q.value == v[k] and q.std == pytest.approx(0.02, rel=1e-7) and q.bias == pytest.approx(a.bias[k], rel=1e-7)


def test_a_zero_hessian_for_several_percentiles():
    """np.percentile interpolates: 0.25 v₀ + 0.75 v₁ and 0.75 v₂ + 0.25 v₃; the message gives the two shapes of the Hessian."""
    a = ec.Model(order=2).input_array([0.5, 1.5, 2.5, 3.5], std=[0.1, 0.2, 0.05, 0.3], bias=[0.0, 0.004, 0.002, 0.0])
    expression = "np.zeros((k, v.size, v.size))"
    with pytest.raises(ec.UnsupportedOperationError) as e:
        np.percentile(a, [25, 75])
    assert f"hessian=lambda v: np.zeros((v.size, v.size)), or {expression} for k numbers" in str(e.value)
    q = silent(lambda: ec.wrap(lambda v: np.percentile(v, [25, 75]), array_input=True, n_outputs=2,
                               hessian=eval("lambda v: " + expression, {"np": np, "k": 2}))(a.ravel()))
    assert [p.value for p in q] == pytest.approx([1.25, 2.75], rel=1e-15)
    assert [p.std for p in q] == pytest.approx([np.hypot(0.025, 0.15), np.hypot(0.0375, 0.075)], rel=1e-8)
    assert [p.bias for p in q] == pytest.approx([0.003, 0.0015], rel=1e-8)


@pytest.mark.parametrize("shape", ["scalar", "array", "complex array", "complex"])
def test_the_warning_of_a_summary_is_at_the_line_of_the_user(shape):
    m = ec.Model(order=2)
    x = m.input_array([0.0, 0.0], std=0.1, bias=0.0) ** 2
    q = {"scalar": x[0], "array": x, "complex array": x * 1j, "complex": x[0] * 1j}[shape]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        q.summary()
    assert rec and all(w.category is ec.DegenerateFirstOrderWarning and w.filename == __file__ for w in rec)


@close_values
@pytest.mark.parametrize("v", [V1, V2])
def test_the_refusals_of_maximum_print_what_to_write(v):
    m = ec.Model(order=1)
    a, b, q = m.input_array(v, std=0.1), v[::-1] + 0.05, m.input(2.0, std=0.3)
    for f, name in ((np.maximum, "max"), (np.fmax, "max"), (np.minimum, "min"), (np.fmin, "min")):
        F = getattr(np, name + "imum")
        two = f"np.stack([a, b]).{name}(axis=0)"
        check(advice(lambda: f(a, b), two, a=a, b=b), lambda u: F(u, b), a)
        c = a[::-1] + 0.05
        check(advice(lambda: f(a, c), two, a=a, b=c), lambda u: F(u, u[::-1] + 0.05), a)
        one = f"np.stack([a, np.full(a.shape, c)]).{name}(axis=0)"
        check(advice(lambda: f(a, 2.0), one, a=a, c=2.0), lambda u: F(u, 2.0), a)
        r = advice(lambda: f(a, q), one, a=a, c=q)
        python = {"max": max, "min": min}[name]
        assert [parts(e) for e in r.ravel()] == [parts(python(e, q)) for e in a.ravel()]
        x = a.ravel()[1]
        for y in (q, 2.5):
            assert advice(lambda: f(x, y), f"{name}(x, y)", x=x, y=y) is python(x, y)


def test_the_refusals_of_a_ufunc_method_print_what_to_write():
    v = np.array([[1.5, -1.0, 4.0], [3.0, 2.0, 0.5]])
    a, calls = ec.Model(order=1).input_array(v, std=0.1), []
    for f, name in ((np.add.accumulate, "cumsum"), (np.add.reduce, "sum"), (np.maximum.reduce, "max"),
                    (np.minimum.reduce, "min")):
        for b in (a, a[0]):
            check(advice(lambda: f(b), f"a.{name}(axis=0)", a=b), f, b)
        x = a[0, 1]                                     # np.max of one quantity comes here, as np.maximum.reduce
        for call in {"max": (f, np.max, np.amax), "min": (f, np.min, np.amin), "sum": (f, np.sum)}.get(name, (f,)):
            r = advice(lambda: call(x), f"ec.array(x).{name}()", x=x)
            assert parts(r if name != "cumsum" else r[0]) == parts(x)
            calls.append(call)
        got, F = eval(f"ec.array(x).{name}()", {"ec": ec, "x": a}), getattr(np, name)            # x may be an array
        check(got, F, a)
    assert len(calls) == 9
    for f in (np.multiply.reduce, np.maximum.accumulate, np.subtract.reduce):
        with pytest.raises(ec.UnsupportedOperationError, match="is not supported on quantities with errors$"):
            f(a)


ONE = "a @ x ** np.arange(len(a) - 1, -1, -1.0)"
MANY = "x[:, None] ** np.arange(len(a) - 1, -1, -1.0) @ a"


def test_the_refusal_of_polyval_prints_an_exact_expression():
    """Against Horner's rule on the quantities: coefficients and abscissas, numbers or quantities, order 2."""
    m = ec.Model(order=2)
    a = m.fitted([2.0, 0.7, 0.3], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.01]], as_array=True)
    q = m.input_array([1.5, 0.0, -2.0], std=0.1, bias=0.01)

    def same(got, x, c):
        want = (c[0] * x + c[1]) * x + c[2]
        for p in ("real", "imag") if isinstance(want, ec.ComplexQuantity) else (None,):
            g, w = (getattr(r, p) if p else r for r in (got, want))
            for name in ("value", "gamma", "bias"):
                assert getattr(g, name) == pytest.approx(getattr(w, name), rel=1e-13, abs=1e-15)

    for c in (a, a * (1 - 2j)):
        for x in (3, -2.0, 0, 0.0, 1 + 2j, q[0], q[1], q[2]):
            same(advice(lambda: np.polyval(c, x), ONE, a=c, x=x), x, c)
        for x in (np.array([3, -2, 0]), np.array([0.5, 0.0]), q):
            r = advice(lambda: np.polyval(c, x), MANY, a=c, x=x)
            assert r.shape == x.shape
            for got, xi in zip(r, x):
                same(got, xi, c)
    for c in ([2.0, 0.7, 0.3], np.array([2.0, 0.7, 0.3])):
        for got, xi in zip(advice(lambda: np.polyval(c, q), MANY, a=c, x=q), q):
            same(got, xi, c)
    assert eval(ONE, {"np": np, "a": a, "x": 10 ** 10}).value == pytest.approx(2e20)     # the integers do not overflow
    with pytest.raises(ec.UnsupportedOperationError) as e:
        np.polyval(a, 2.0)
    assert "highest degree first" in str(e.value) and "not read" not in str(e.value)


@pytest.mark.parametrize("v", [V1, V2])
def test_the_refusals_for_complex_arrays_print_the_expression_that_holds_for_them(v):
    m = ec.Model(order=1)
    a, t = m.input_array(v, std=0.1), np.arange(v.shape[-1]) ** 2 / 3.0
    z = a * (1 + 2j)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    for f, expression in ((np.diff, "a[..., 1:] - a[..., :-1]"),
                          (lambda u: trapezoid(u, t), "((a[..., 1:] + a[..., :-1]) / 2 * np.diff(t)).sum(axis=-1)")):
        r = advice(lambda: f(z), expression, a=z, t=t)
        check(r.real, f, a)
        check(r.imag, lambda u: 2 * f(u), a)
    for f in (np.std, np.median, np.sort):
        with pytest.raises(ec.UnsupportedOperationError, match="complex quantities in this version$"):
            f(z)


@pytest.mark.parametrize("order", [1, 2])
def test_the_wrapping_in_a_certified_model_needs_the_derivatives_that_the_refusal_names(order):
    a = ec.Model(order=order, certified=True).input_array([1.5, 3.0, 2.0], std=0.1)
    with pytest.raises(ec.UnsupportedOperationError,
                       match=r"in a certified model, give gradient= \(and hessian= at order 2\)"):
        np.prod(a)
    with pytest.raises(ec.UncertifiedError):
        ec.wrap(np.prod, array_input=True)(a)
    kw = {"hessian": lambda v: np.prod(v) / np.outer(v, v) * (1 - np.eye(v.size))} if order == 2 else {}
    q = ec.wrap(np.prod, array_input=True, gradient=lambda v: np.prod(v) / v, **kw)(a)
    assert q.value == 9.0 and q.std == pytest.approx(0.1 * math.sqrt(6 ** 2 + 3 ** 2 + 4.5 ** 2), rel=1e-15)


def test_the_cumulative_sum_of_a_list_goes_through_an_array():
    """NumPy adds the elements of a list by itself, and gives an array of objects: the help says what to write."""
    popt, pcov = [2.0, 0.7, 0.3], [[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.01]]
    p = ec.Model(order=2).fitted(popt, pcov)
    assert type(np.cumsum(p)) is np.ndarray
    want = [parts(q) for q in itertools.accumulate(p)]
    assert [parts(q) for q in np.cumsum(p)] == want
    page = open(os.path.join(os.path.dirname(__file__), "..", "docs", "getting-started.md"), encoding="utf-8").read()
    for text in (ec.Model.fitted.__doc__, ec.QuantityArray.cumsum.__doc__, page):
        assert "np.cumsum(ec.array(p))" in text and "as_array=True" in text
    a = ec.Model(order=2).fitted(popt, pcov, as_array=True)
    with pytest.raises(TypeError, match="no callable exp method"):                       # the message of NumPy
        np.exp(p)
    assert "`np.exp(ec.array(p))`" in page and [parts(q) for q in np.exp(ec.array(p))] == [parts(q) for q in np.exp(a)]
    for q, x in zip(np.exp(ec.array(p)), p):
        assert parts(q) == parts(ec.exp(x))
    for c in (np.cumsum(ec.array(p)), np.cumsum(a)):
        assert isinstance(c, ec.QuantityArray) and [parts(q) for q in c] == want


@close_values
@pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
def test_the_refusal_of_keepdims_prints_the_indexing(name):
    for v in (V1, V2, np.arange(24.0).reshape(2, 3, 4) % 7.3, np.array(2.0)):
        a = ec.Model(order=1).input_array(v, std=0.1) if v.ndim else ec.array(ec.Model(order=1).input(2.0, std=0.1))
        axes = [None, *range(-v.ndim, v.ndim), *([(0, -1), ()] if v.ndim > 1 else [])]
        for z in (a, a * (1 + 2j)) if name in ("sum", "mean") else (a,):
            for axis in axes:
                for f in (lambda: getattr(z, name)(axis=axis, keepdims=True),
                          lambda: getattr(np, name)(z, axis, keepdims=True)):
                    with pytest.raises(ec.UnsupportedOperationError, match="keepdims") as e:
                        f()
                    expression = str(e.value).split(": ")[1].split(" keeps")[0]
                    r = eval(expression, {"ec": ec, "a": z})
                    want = getattr(np, name)(z.values, axis=axis, keepdims=True)
                    assert np.shape(r.values if v.ndim else r.value) == want.shape
                    np.testing.assert_allclose(r.values if v.ndim else r.value, want, rtol=1e-14)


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


def test_a_near_tie_and_the_bias_that_a_simulation_shows():
    m = ec.Model(order=2)
    x = m.input_array([1.05, 1.0], std=0.1, bias=0.0)
    q, rec = _ties(x.max)
    assert (q.value, q.std, q.bias) == (1.05, 0.1, 0.0) and len(rec) == 1
    r = silent(lambda: ec.compare_methods(lambda v: np.max(v, axis=0), [x], seed=2, n_samples=200_000,
                                          methods=("calculus", "monte_carlo"))).results
    want = mean_of_the_larger(0.05, 0.1 * math.sqrt(2))             # θ = σ√2: the error of the difference
    assert r["calculus"].bias == 0.0 and abs(r["monte_carlo"].bias - want) < 5 * r["monte_carlo"].bias_stderr
    assert want > 0.034 and r["monte_carlo"].bias_stderr < 0.001


def test_the_example_of_the_concepts_page():
    """Ten readings 0.01 apart, std 0.1: E max by one integral, ∫ (1 − Π F_i) − ∫ Π F_i, against the page."""
    (ns, checked), rec = _ties(lambda: run("concepts.md"))
    assert checked >= 5 and [w.filename for w in rec] == ["concepts.md"]                # hottest = t.max(), and nothing else
    x = 20.0 + 0.01 * np.arange(10)
    t = np.linspace(18.0, 22.0, 40001)
    F = np.prod([[0.5 * math.erfc(-(u - v) / 0.1 / math.sqrt(2)) for u in t[::10]] for v in x], axis=0)
    mean = 22.0 - np.sum((F[1:] + F[:-1]) / 2) * 1e-3
    r = ns["result"].results["monte_carlo"]
    assert ns["hottest"].value == 20.09 and ns["hottest"].bias == 0.0
    assert abs(r.bias - (mean - 20.09)) < 5 * r.bias_stderr and round(mean - 20.09, 2) == 0.12


def test_what_the_concepts_page_says_of_a_measured_maximum():
    """Coverage of the true maximum at ± 2 standard deviations, for readings y = truth + error: the page says 91 %
    for the largest reading (exactly 91.1 %, a difference of two products of normal distribution functions), 18 % for a simulation around the readings, and gives the conditions of its advice."""
    rng = np.random.default_rng(3)
    truth, sd = 20.0 + 0.01 * np.arange(10), 0.1
    y = truth + sd * rng.standard_normal((3000, 10))
    top = y.max(axis=1)
    sim = (y[:, None] + sd * rng.standard_normal((3000, 500, 10))).max(axis=2)
    below = lambda t: math.prod(0.5 * math.erfc((v - t) / sd / math.sqrt(2)) for v in truth)  # noqa: E731
    exact = below(20.09 + 2 * sd) - below(20.09 - 2 * sd)
    assert exact == pytest.approx(0.911327, abs=1e-6) and np.mean(abs(top - 20.09) <= 2 * sd) == pytest.approx(exact, abs=0.02)
    assert np.mean(abs(sim.mean(axis=1) - 20.09) <= 2 * sim.std(axis=1)) == pytest.approx(0.18, abs=0.03)
    page = open(os.path.join(os.path.dirname(__file__), "..", "docs", "concepts.md"), encoding="utf-8").read()
    assert f"standard deviations of `max` in {100 * exact:.0f} % of the cases" in page
    mean = ec.Model(order=1).input_array(truth, std=sd)[0:10].mean()         # the window that is not flat enough
    assert round(20.09 - mean.value, 3) == 0.045 and round(mean.std, 3) == 0.032


def test_the_top_of_a_fitted_parabola_as_the_concepts_page_writes_it():
    """The expression of the page, its standard deviation and its coverage on a parabola (a curve that it describes)."""
    page = open(os.path.join(os.path.dirname(__file__), "..", "docs", "concepts.md"), encoding="utf-8").read()
    fit, top = "c = np.linalg.pinv(np.vander(x, 3, increasing=True)) @ a", "c[0] - c[1] ** 2 / (4 * c[2])"
    position = "-c[1] / (2 * c[2])"
    assert fit in page and top in page and position in page
    x, rng, hits = np.linspace(-0.6, 0.6, 31), np.random.default_rng(4), 0
    for _ in range(300):
        a = ec.Model(order=1).input_array(5.0 - 2.0 * x ** 2 + 0.1 * rng.standard_normal(31), std=0.1)
        ns = {"np": np, "x": x, "a": a}
        exec(fit, ns)
        q = eval(top, ns)
        hits += abs(q.value - 5.0) <= 2 * q.std
    assert 0.91 < hits / 300 < 0.99                                          # 95 % for a Gaussian error
    b, k, h = np.polyfit(x, a.values, 2)
    assert q.value == pytest.approx(h - k * k / (4 * b), rel=1e-12)
    assert eval(position, ns).value == pytest.approx(-k / (2 * b), rel=1e-10)


def test_the_criterion_of_the_fitted_parabola():
    """c[2] negative by at least three of its standard deviations, top in the window: a plateau almost never passes, a
    parabola whose ends are 5 standard deviations below the top almost always does, with the coverage of ± 2 std."""
    x, rng = np.linspace(-1, 1, 11), np.random.default_rng(5)
    P = np.linalg.pinv(np.vander(x, 3, increasing=True))
    for h, low, high in ((0.0, 0.0, 0.005), (5.0, 0.99, 1.0)):
        c = (-h * x ** 2 + rng.standard_normal((20000, 11))) @ P.T
        s = c[:, 1] / (2 * c[:, 2])
        keep = (c[:, 2] < -3 * np.linalg.norm(P[2])) & (abs(s) < 1)
        assert low <= keep.mean() <= high
    std = np.linalg.norm(P[0] - s[:, None] * P[1] + (s ** 2)[:, None] * P[2], axis=1)
    assert np.mean(abs(c[:, 0] - c[:, 1] * s / 2)[keep] <= 2 * std[keep]) == pytest.approx(0.955, abs=0.01)


def test_the_energy_of_the_getting_started_page():
    ns, _ = silent(lambda: run("getting-started.md"))
    p = np.array([120.0, 135.0, 128.0, 140.0])
    np.testing.assert_allclose(ns["energy"].values, np.cumsum(p), rtol=1e-15)
    std = np.sqrt(9.0 * np.arange(1, 5) + (0.02 * np.cumsum(p)) ** 2)
    np.testing.assert_allclose(ns["energy"].std, std, rtol=1e-14)
