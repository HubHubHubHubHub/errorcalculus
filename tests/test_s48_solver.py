"""An expensive solver that supplies its derivatives: from_derivatives with several outputs; check_derivatives with second
derivatives along directions, with the map of a pool, and with the scale taken from the standard deviations at 0."""

import math
import pickle
import re
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import errorcalculus as ec

N, R, M = 4, 6, 5
_rng = np.random.default_rng(48)
AT = np.array([0.7, -1.3, 0.4, 2.0])
D0 = 0.05 * _rng.normal(size=(N, R))                             # six sources for four inputs
W = _rng.normal(size=(M, N))


def values(x):
    """Five outputs of sizes 1 to 1e4, with their derivatives in closed form."""
    return 10.0 ** np.arange(M) * np.exp(W @ x / 3)


def slopes(x):
    return values(x)[:, None] * W / 3


def hessians(x):
    return values(x)[:, None, None] * W[:, :, None] * W[:, None, :] / 9


def along(D, x=AT):
    return np.einsum("ik,oij,jk->ok", D, hessians(x), D)


def inputs(order=2, **kw):
    """Quantities whose errors are correlated, with a declared bias, an undeclared one and a constant."""
    m = ec.Model(order=order, **kw)
    e = [m.input(0.0, std=1.0, bias=0.1 * k if k < 3 and order == 2 else None, name=f"e{k}") for k in range(R)]
    return m, [AT[i] + sum(float(D0[i, k]) * e[k] for k in range(R)) for i in range(N - 1)] + [float(AT[-1])]


def silent(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call()


def quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.SuppliedDerivativeWarning)
        return call()


def same(q, e, rtol=1e-13):
    """Two quantities are equal up to rounding: value, sharp, bias, undeclared biases, breakdown."""
    scale = max(abs(v) for v in e.sharp.values()) if e.sharp else 1.0
    assert q.value == e.value and set(q.sharp) == set(e.sharp)
    assert all(abs(q.sharp[k] - e.sharp[k]) <= rtol * scale for k in e.sharp)
    if e.model.order == 2:
        assert q.bias == pytest.approx(e.bias, rel=1e-12)
        assert q.summary().assumed_zero_bias == e.summary().assumed_zero_bias


# --- from_derivatives: several outputs ----------------------------------------------------------------------------------
@pytest.mark.parametrize("breakdown", [False, True])
@pytest.mark.parametrize("form", ["hessian", "directional"])
def test_several_outputs_are_those_of_one_output_at_a_time(form, breakdown):
    m, xs = inputs(bias_breakdown=breakdown)
    D = ec.error_directions(xs)
    y, g, h, c = values(AT), slopes(AT), hessians(AT), along(D)
    q = ec.from_derivatives(xs, y, g, **({"hessian": h} if form == "hessian" else {"directional": (D, c)}))
    assert type(q) is ec.QuantityArray and q.shape == (M,)
    for o in range(M):
        one = ec.from_derivatives(xs, y[o], g[o], **({"hessian": h[o]} if form == "hessian" else {"directional": (D, c[o])}))
        assert type(one) is ec.Quantity
        same(q[o], one)
        if breakdown:
            for by in ("group", "source"):
                a, b = ec.contributions(q[o], by=by, kind="bias"), ec.contributions(one, by=by, kind="bias")
                assert set(a) == set(b) and all(a[k] == pytest.approx(b[k], rel=1e-11, abs=1e-15 * abs(one.bias)) for k in a)


def test_several_outputs_against_the_formulas():
    """Γ = G C Gᵀ and A = G a + ½ tr(H C), by hand."""
    m, xs = inputs()
    D = np.vstack([D0[:-1], np.zeros(R)])
    a = np.append(D0[:-1] @ [0.0, 0.1, 0.2, 0.0, 0.0, 0.0], 0.0)
    q = ec.from_derivatives(xs, values(AT), slopes(AT), directional=(D, along(D)))
    np.testing.assert_allclose(q.cov(), slopes(AT) @ D @ D.T @ slopes(AT).T, rtol=1e-12)
    np.testing.assert_allclose(q.bias, slopes(AT) @ a + 0.5 * np.einsum("oij,ij->o", hessians(AT), D @ D.T), rtol=1e-12)
    np.testing.assert_allclose(ec.from_derivatives(ec.array(xs), values(AT), slopes(AT), hessian=hessians(AT)).bias, q.bias,
                               rtol=1e-12)


@pytest.mark.parametrize("form", ["hessian", "directional"])
def test_several_outputs_of_results_that_already_have_a_bias(form):
    """u = x², v = x y with x = 2 ± 0.1, y = 3 ± 0.2: A[u] = 0.01 from x alone, and A[v] = 0. The outputs 2u and 3u + u v."""
    m = ec.Model(order=2, bias_breakdown=True)
    x, y = m.input(2.0, std=0.1, bias=0.0, name="x"), m.input(3.0, std=0.2, bias=0.0, name="y")
    xs = [x * x, x * y]
    H = np.array([[[0.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]]])
    D = ec.error_directions(xs)
    second = {"hessian": H} if form == "hessian" else {"directional": (D, np.einsum("oij,ir,jr->or", H, D, D))}
    q = ec.from_derivatives(xs, [8.0, 36.0], [[2.0, 0.0], [9.0, 4.0]], **second)
    for a, b in zip(q, (2 * xs[0], 3 * xs[0] + xs[0] * xs[1])):
        parts, whole = ec.contributions(a, kind="bias"), ec.contributions(b, kind="bias")
        assert a.bias == pytest.approx(b.bias, rel=1e-12) and set(parts) == set(whole)
        assert all(parts[k] == pytest.approx(whole[k], rel=1e-12) for k in whole)
    assert ec.contributions(q[0], kind="bias") == pytest.approx({"x": 0.02}, rel=1e-12)


def test_several_outputs_at_first_order_and_one_output_in_a_list():
    m, xs = inputs(order=1)
    q = ec.from_derivatives(xs, values(AT), slopes(AT))
    for o in range(M):
        same(q[o], ec.from_derivatives(xs, values(AT)[o], slopes(AT)[o]))
    D = ec.error_directions(xs)
    ec.from_derivatives(xs, values(AT), slopes(AT), directional=(D, along(D)))
    with pytest.raises(ec.InputError):
        ec.from_derivatives(xs, values(AT), slopes(AT), hessian=hessians(AT)[0])
    one = ec.from_derivatives(xs, [2.0], [[1.0, 0.0, 0.0, 3.0]])
    assert type(one) is ec.QuantityArray and one.shape == (1,)
    assert type(ec.from_derivatives(xs, np.array(2.0), [1.0, 0.0, 0.0, 3.0])) is ec.Quantity


def test_several_complex_outputs():
    m, xs = inputs()
    D = ec.error_directions(xs)
    u = np.exp(1j * np.arange(M))
    y, g, h, c = u * values(AT), u[:, None] * slopes(AT), u[:, None, None] * hessians(AT), u[:, None] * along(D)
    for kw in ({"hessian": h}, {"directional": (D, c)}):
        q = ec.from_derivatives(xs, y, g, complex_output=True, **kw)
        assert type(q) is ec.ComplexQuantityArray and q.shape == (M,)
        for o in range(M):
            one = ec.from_derivatives(xs, y[o], g[o], complex_output=True, hessian=h[o])
            same(q[o].real, one.real, 1e-12)
            same(q[o].imag, one.imag, 1e-12)
        with pytest.raises(ec.InputError, match="complex_output"):
            ec.from_derivatives(xs, y, g, **kw)


def test_a_matrix_of_values_is_refused():
    m, xs = inputs(order=1)
    with pytest.raises(ec.InputError, match="one-dimensional"):
        ec.from_derivatives(xs, np.ones((2, 2)), np.ones((2, 2, N)))


def test_a_null_gradient_still_depends_on_the_inputs():
    m, xs = inputs()
    q = ec.from_derivatives(xs, [1.0, 2.0], np.zeros((2, N)), hessian=np.zeros((2, N, N)))
    for e in q:
        assert e.summary().assumed_zero_bias == ("e3", "e4", "e5") and not e.sharp
        with pytest.raises(ec.NonDifferentiableError):
            ec.sqrt(e - e.value)
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(q - q.values)


def test_refusals_with_several_outputs():
    m, xs = inputs()
    D = ec.error_directions(xs)
    y, g, h, c = values(AT), slopes(AT), hessians(AT), along(D)
    skew = h.copy()
    skew[0, 0, 1] *= 1.5                                         # the smallest output: seen on its own scale
    for value, gradient, kw in ((y, g[0], {"hessian": h}), (y, g[:-1], {"hessian": h}), (y, g.T, {"hessian": h}),
                                (y, g, {"hessian": h[0]}), (y, g, {"hessian": skew}), (y, g, {"directional": (D, c[0])}),
                                (y, g, {"directional": (D, c.T)}), (y, g, {}), (y[0], g, {"hessian": h}),
                                (np.outer(y, y), g, {"hessian": h}), ([], np.zeros((0, N)), {"hessian": np.zeros((0, N, N))}),
                                (y, g, {"directional": (np.eye(N), np.zeros((M, N)))})):
        with pytest.raises(ec.InputError):
            ec.from_derivatives(xs, value, gradient, **kw)
    ys = [xs[0], xs[0].model.input(1.0, std=0.0, bias=0.0)]
    E = np.column_stack([ec.error_directions(ys), np.zeros(2)])
    k = np.zeros((2, E.shape[1]))
    ec.from_derivatives(ys, [1.0, 1.0], np.ones((2, 2)), directional=(E, k))
    k[1, -1] = 1.0
    with pytest.raises(ec.InputError, match="zero direction"):
        ec.from_derivatives(ys, [1.0, 1.0], np.ones((2, 2)), directional=(E, k))
    with pytest.raises(ec.NonFiniteError):
        ec.from_derivatives(xs, y * np.nan, g, hessian=h)


def test_several_outputs_inside_sensitivities():
    def f(*xs):
        return ec.from_derivatives(xs, values(AT), slopes(AT), hessian=hessians(AT))[2]

    g, h = ec.sensitivities(f, at=AT, hessian=True)
    np.testing.assert_allclose(g, slopes(AT)[2], rtol=1e-14)
    np.testing.assert_allclose(h, hessians(AT)[2], rtol=1e-13)


# --- check_derivatives: second derivatives along directions -------------------------------------------------------------
def first(x):
    return values(x)[1]


def first_slope(x):
    return slopes(x)[1]


KW = dict(at=AT, array_input=True)
D1 = D0 * [1, 1, 0.1, 1, 1, 3]
C1 = along(D1)[1]


def check(c, D=D1, f=first, g=first_slope, **kw):
    return ec.check_derivatives(f, g, **{**KW, "converged": True, "directional": (D, c), **kw})


def test_right_second_derivatives_along_directions():
    r = silent(lambda: check(C1))
    assert (r.verdict, r.first_order, r.second_order) == ("agreement",) * 3 and r.hessian_gap < 1e-4 and not r.notes
    assert r.evaluations == 13 + 2 * R                           # two evaluations by direction
    assert silent(lambda: check(C1, converged=False)).verdict == "agreement"
    r = silent(lambda: check(C1[:2], D1[:, :2]))                 # some of the directions only
    assert r.verdict == "agreement" and r.evaluations == 13 + 4
    assert silent(lambda: check(np.append(C1, 0.0), np.column_stack([D1, np.zeros(N)]))).evaluations == 13 + 2 * R
    r = silent(lambda: check(along(D1), f=values, g=slopes))     # several outputs
    assert r.verdict == "agreement" and r.evaluations == 13 + 2 * R


@pytest.mark.parametrize("wrong", ["twice", "half", "sign", "hessian", "one", "permuted"])
def test_wrong_second_derivatives_along_directions(wrong):
    k = int(np.argmax(np.abs(C1)))
    c = {"twice": 2 * C1, "half": C1 / 2, "sign": -C1, "hessian": C1 / np.sum(D1 ** 2, axis=0), "permuted": np.roll(C1, 1),
         "one": np.where(np.arange(R) == k, 1.2, 1.0) * C1}[wrong]
    with pytest.warns(ec.SuppliedDerivativeWarning, match="second order: column"):
        r = check(c)
    assert (r.first_order, r.second_order) == ("agreement", "incompatible")
    if wrong == "one":
        assert f"column {k} of D: " in r.notes[0] and r.hessian_gap == pytest.approx(1 / 6, rel=1e-3) and " 0.17 " in r.notes[0]
    assert r.evaluations <= 13 + 2 * R + 84                      # one direction is enough
    with pytest.raises(ec.SuppliedDerivativeError):
        check(c, strict=True)
    r = silent(lambda: check(c, converged=False))                # a loose tolerance could explain it
    assert r.second_order == "undetermined" and "converged=True" in r.notes[0] and "column" in r.notes[0]


def test_the_column_at_fault_is_numbered_among_those_given():
    """A null column before it counts."""
    D, c = np.column_stack([np.zeros(N), D1, np.zeros(N)]), np.append(0.0, np.append(C1, 0.0))
    k = int(np.argmax(np.abs(c)))
    c[k] *= 2
    r = quiet(lambda: check(c, D))
    assert r.second_order == "incompatible" and f"column {k} of D: " in r.notes[0]


def test_the_evaluations_before_an_incompatibility():
    """They are all counted; the direction accused is read at three lengths, so that a noise is sampled more than once."""
    seen = []
    k = int(np.argmax(np.abs(C1)))
    r = quiet(lambda: check(np.where(np.arange(R) == k, 1.08, 1.0) * C1, f=lambda x: seen.append(x.tobytes()) or first(x)))
    assert r.second_order == "incompatible" and len(seen) == r.evaluations == 13 + 2 * R + 84
    assert len(seen) - len(set(seen)) <= 20


def test_a_corner_along_one_direction_and_an_error_in_another():
    """The largest gap is that of the corner, which decides nothing; the next direction is then judged, if the function is
    declared converged."""
    f, g = (lambda x, y: x + 5 * x * abs(x) + y * y), (lambda x, y: [1 + 10 * abs(x), 2 * y])
    kw = dict(at=[0.0, 1.0], scale=1.0, directional=(0.1 * np.eye(2), [0.1, 0.04]))
    r = quiet(lambda: ec.check_derivatives(f, g, converged=True, **kw))
    assert r.second_order == "incompatible" and "column 1 of D:" in r.notes[-1]
    r = silent(lambda: ec.check_derivatives(f, g, **kw))
    assert r.second_order == "undetermined" and "column 0 of D:" in r.notes[-1] and r.evaluations == 13 + 4 + 84


def test_second_derivatives_below_the_rounding_of_the_values():
    r = silent(lambda: ec.check_derivatives(lambda x: 1e12 + x + x * x, lambda x: [1 + 2 * x], at=[1.0], converged=True,
                                            directional=([[0.1]], [0.02])))
    assert r.second_order == "agreement" and "second order: the second derivative is small" in r.notes[-1]


def test_no_note_on_the_diagonal_with_directional():
    assert not silent(lambda: check(C1, directions=np.eye(N))).notes


def test_the_gap_is_relative_to_the_largest_of_the_directions():
    """What counts for the bias ½ Σ c: a direction that contributes nothing is not a reason to accuse; a direction with
    a small step in units of scale but a large contribution is one."""
    k = int(np.argmin(np.abs(C1)))
    c = C1.copy()
    c[k] += 0.03 * np.max(np.abs(C1))
    r = silent(lambda: check(c))
    assert r.verdict == "agreement" and r.hessian_gap == pytest.approx(0.03, rel=0.02)
    # x²·1000 with an error 0.001, y² with an error 0.5: the second gives nearly the whole bias
    f, g = (lambda x, y: 1000 * x * x + y * y), (lambda x, y: [2000 * x, 2 * y])
    kw = dict(at=[1.0, 1.0], converged=True)
    D = np.diag([1e-3, 0.5])
    assert silent(lambda: ec.check_derivatives(f, g, directional=(D, [2e-3, 0.5]), **kw)).verdict == "agreement"
    assert quiet(lambda: ec.check_derivatives(f, g, directional=(D, [2e-3, 1.0]), **kw)).second_order == "incompatible"


def test_each_output_is_judged_on_its_own_scale():
    c = along(D1)
    c[0] *= 2                                                    # the smallest output
    r = quiet(lambda: check(c, f=values, g=slopes))
    assert r.second_order == "incompatible"


def test_complex_second_derivatives_along_directions():
    u = 1 + 2j
    f, g = (lambda x: u * first(x)), (lambda x: u * first_slope(x))
    assert silent(lambda: check(u * C1, f=f, g=g)).verdict == "agreement"
    assert quiet(lambda: check(np.conj(u) * C1, f=f, g=g)).second_order == "incompatible"
    assert quiet(lambda: check(u * C1)).second_order == "incompatible"         # a real function


def test_the_differences_do_not_decide():
    corner = lambda x: x + x * abs(x)                                                                      # noqa: E731
    kw = dict(converged=True, directional=([[0.1]], [0.02]))
    r = silent(lambda: ec.check_derivatives(corner, lambda x: [1 + 2 * abs(x)], at=[0.0], scale=1.0, **kw))
    assert (r.first_order, r.second_order) == ("agreement", "undetermined") and "column 0 of D" in r.notes[0]
    r = silent(lambda: ec.check_derivatives(lambda x: math.sqrt(1.005 - x), lambda x: [-0.5 / math.sqrt(1.005 - x)], at=[1.0],
                                            **kw))
    assert r.second_order == "undetermined" and math.isnan(r.hessian_gap) and "not defined" in r.notes[-1]
    rng = np.random.default_rng(3)                               # a noisy function
    noisy = lambda x: first(x) * (1 + 1e-5 * rng.uniform(-1, 1))                                           # noqa: E731
    seen = [silent(lambda: check(C1, f=noisy, seed=t)).second_order for t in range(100)]
    assert seen.count("undetermined") > 90


def test_a_linear_function_has_null_second_derivatives():
    f, g = (lambda x: 1.0 + W[0] @ x), (lambda x: W[0])
    r = silent(lambda: check(np.zeros(R), f=f, g=g))
    assert r.verdict == "agreement"
    assert quiet(lambda: check(np.full(R, 0.1), f=f, g=g)).second_order == "incompatible"


def test_a_note_when_the_second_derivatives_are_small():
    f, g = (lambda x: x + 1e-6 * x * x), (lambda x: [1 + 2e-6 * x])
    r = silent(lambda: ec.check_derivatives(f, g, at=[1.0], directional=([[0.1]], [-2e-8]), converged=True))
    assert r.verdict == "agreement" and "not seen" in r.notes[0]


def test_a_note_when_a_second_derivative_given_as_0_is_not_checked():
    """a cos δ at δ = 0 ± 0.001: the curvature is small against the slope in a over the scale; its omission passes, with a
    note. A Hessian that is rightly 0 has none, even with some noise."""
    m = ec.Model(order=2)
    at = [m.input(0.0, std=1e-3, bias=0.0), m.input(2.0, std=0.02, bias=0.0)]
    f, g = (lambda d, a: a * math.cos(d)), (lambda d, a: [-a * math.sin(d), math.cos(d)])
    r = silent(lambda: ec.check_derivatives(f, g, lambda d, a: np.zeros((2, 2)), at=at, converged=True))
    assert r.verdict == "agreement" and "the second derivative is small" in r.notes[-1]
    assert quiet(lambda: ec.check_derivatives(f, g, lambda d, a: np.zeros((2, 2)), at=at, converged=True, scale=1.0)).verdict == (
        "incompatible")
    rng = np.random.default_rng(5)
    for noise in (0.0, 1e-14, 1e-12, 1e-10):
        f, g = (lambda x: (1.0 + W[0] @ x) * (1 + noise * rng.uniform(-1, 1))), (lambda x: W[0])
        seen = [silent(lambda: ec.check_derivatives(f, g, lambda x: np.zeros((N, N)), **KW, converged=True, seed=t))
                for t in range(50)]
        assert sum(r.verdict == "agreement" and not r.notes for r in seen) >= 49


def test_refusals_of_directional():
    H = lambda x: hessians(x)[1]                                                                           # noqa: E731
    for kw in (dict(directional=D1), dict(directional=(D1, C1[:-1])),
               dict(directional=(D1.T, C1)), dict(directional=(D1, C1), hessian=H),
               dict(directional=(D1 * np.nan, C1)), dict(directional=(D1 * 1j, C1)),
               dict(directional=(np.zeros((N, 2)), [0.0, 0.0])),
               dict(directional=(np.zeros((N, 0)), [])), dict(directional=(D1, along(D1))), dict(directional=(D1, None)),
               dict(directional=(D1, [[1.0], [1.0, 2.0]])),
               dict(directional=(np.column_stack([D1, np.zeros(N)]), np.append(C1, 1.0)))):
        with pytest.raises(ec.InputError):
            ec.check_derivatives(first, first_slope, **KW, **kw)
    with pytest.raises(ec.NonFiniteError):
        check(C1 * np.nan)
    assert silent(lambda: check(C1, order=1)).evaluations == 13                # checked, not used


# --- the scale at 0 -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("form", ["list", "object", "array"])
def test_the_scale_of_a_null_quantity_is_ten_standard_deviations(form):
    """A perturbation of 0 ± 0.01 mm, in metres: the function varies over 0.1 mm."""
    L, s = 1e-4, 1e-5
    f, g, h = (lambda x, y: y * math.exp(x / L)), (lambda x, y: [y * math.exp(x / L) / L, math.exp(x / L)]), (
        lambda x, y: [[y * math.exp(x / L) / L ** 2, math.exp(x / L) / L], [math.exp(x / L) / L, 0.0]])
    m = ec.Model(order=2)
    xs = [m.input(0.0, std=s, bias=0.0), m.input(3.0, std=0.1, bias=0.0)]
    at = {"list": xs, "object": np.array(xs, dtype=object), "array": ec.array(xs)}[form]
    assert silent(lambda: ec.check_derivatives(f, g, h, at=[0.0, 3.0], converged=True)).verdict == "undetermined"
    r = silent(lambda: ec.check_derivatives(f, g, h, at=at, converged=True))
    assert r.verdict == "agreement"
    e = silent(lambda: ec.check_derivatives(f, g, h, at=[0.0, 3.0], converged=True, scale=[10 * s, 3.0]))
    assert (r.gradient_gap, r.hessian_gap) == (e.gradient_gap, e.hessian_gap)
    r = ec.check_derivatives(f, g, h, at=at, converged=True, scale=[2 * s, 3.0])               # a scale given is kept
    assert r.gradient_gap != e.gradient_gap


def test_the_scale_of_a_value_far_below_its_standard_deviation():
    """A zero that is computed is treated as a zero; from a tenth of a standard deviation on, the scale is |x|: a positive
    quantity known within a factor 2 or 3 is not displaced to negative values."""
    m = ec.Model(order=1)
    for x, s in ((0.1 + 0.2 - 0.3, 0.1), (-9e-4, 0.1), (1.1e-3, 1.1e-3), (-0.01, 0.01), (0.02, 0.02)):
        seen = []
        ec.check_derivatives(lambda y: seen.append(y) or math.exp(y), lambda y: [math.exp(y)], at=[m.input(x, std=0.01)],
                             directions=np.eye(1), order=1)
        assert max(abs(y - x) for y in seen) == pytest.approx(2e-3 * s, rel=1e-9)
    r = silent(lambda: ec.check_derivatives(math.log, lambda y: [1 / y], lambda y: [[-1 / y ** 2]], at=[m.input(0.8, std=2.0)],
                                            converged=True))
    assert r.verdict == "agreement"


def test_the_scale_without_an_error_at_0_is_1():
    m = ec.Model(order=1)
    zero = m.input(0.0, std=0.0)
    for at in ([0.0, 2.0], [zero, 2.0], [0.0, m.input(2.0, std=0.5)]):
        seen = []
        ec.check_derivatives(lambda x, y: seen.append((x, y)) or math.exp(x + y), lambda x, y: [math.exp(x + y)] * 2, at=at,
                             directions=np.eye(2), order=1)
        assert max(abs(x) for x, _ in seen) == 2e-3 and max(abs(y - 2) for _, y in seen) == pytest.approx(4e-3)


# --- the map of a pool --------------------------------------------------------------------------------------------------
def test_a_pool_gives_the_same_result():
    for c, kw in ((C1, {}), (2 * C1, {}), (None, {}), (None, {"directional": None, "hessian": None})):
        kw = {"directional": (D1, c)} if c is not None else {"directional": None}
        for g in (first_slope, lambda x: -first_slope(x)):
            a = quiet(lambda: ec.check_derivatives(first, g, **KW, converged=True, **kw))
            with ThreadPoolExecutor(3) as pool:
                b = quiet(lambda: ec.check_derivatives(first, g, **KW, converged=True, map=pool.map, **kw))
            assert str(a) == str(b) and (a.gradient_gap, a.hessian_gap) == (b.gradient_gap, b.hessian_gap)


def test_the_points_of_a_step_are_sent_together():
    sent = []

    def record(fn, points):
        points = list(points)
        sent.append(len(points))
        pickle.dumps(fn)                                         # what a pool of processes needs
        return [fn(p) for p in points]

    r = ec.check_derivatives(first, first_slope, **KW, converged=True, directional=(D1, C1), map=record)
    assert sent == [12, 2 * R] and r.evaluations == 13 + 2 * R
    sent.clear()
    ec.check_derivatives(first, first_slope, **KW, map=record)   # the six gradients, then the two orders
    assert sent == [6, 12, 12]


def test_a_pool_of_processes():
    with ProcessPoolExecutor(2) as pool:
        r = ec.check_derivatives(math.exp, _exp_slope, at=[1.0], converged=True, map=partial(pool.map, chunksize=4))
    assert r.verdict == "agreement" and r.evaluations == 25


def _exp_slope(x):
    return [math.exp(x)]


def test_failures_in_a_pool():
    def f(x):
        if x > 1:
            raise RuntimeError("no convergence")
        return x * x

    def g(x):
        if x > 1:
            raise ZeroDivisionError
        return [2 * x]

    with ThreadPoolExecutor(2) as pool:
        r = silent(lambda: ec.check_derivatives(f, g, at=[1.0], map=pool.map))
        assert r.verdict == "undetermined" and r.evaluations == ec.check_derivatives(f, g, at=[1.0]).evaluations

        def stops(x):
            if x != 1:
                raise KeyError("another exception")
            return x

        with pytest.raises(KeyError):
            ec.check_derivatives(stops, g, at=[1.0], order=1, map=pool.map)
    for order in (1, 2):                                         # a failure of the pool is not one of the function
        with pytest.raises(RuntimeError, match="shutdown"):
            ec.check_derivatives(lambda x: x * x, lambda x: [2 * x], at=[1.0], order=order, map=pool.map)
    with pytest.raises(ec.InputError):
        ec.check_derivatives(f, g, at=[1.0], map=4)


@pytest.mark.parametrize("order", [1, 2])
def test_a_map_that_loses_a_result(order):
    f, g = (lambda x: x * x), (lambda x: [2 * x])
    for wrong in (lambda fn, points: [fn(p) for p in points][:-1], lambda fn, points: [],
                  lambda fn, points: [fn(p) for p in points][:max(1, len(points) - 1)]):
        with pytest.raises(ec.InputError, match="one result for each point"):
            ec.check_derivatives(f, g, at=[1.0], order=order, map=wrong)


def test_a_gradient_that_refuses_a_displaced_point():
    """An InputError of the user's gradient, or a wrong shape, is raised as it is, not taken for an undefined point."""
    def g(x):
        if x != 1:
            raise ec.InputError("outside the table")
        return [2 * x]

    with pytest.raises(ec.InputError, match="outside the table"):
        ec.check_derivatives(lambda x: x * x, g, at=[1.0])
    with pytest.raises(ec.InputError, match="shape"):
        ec.check_derivatives(lambda x: x * x, lambda x: [2.0] if x == 1 else [2.0, 1.0], at=[1.0])
    r = silent(lambda: ec.check_derivatives(lambda x: x * x, lambda x: [2 * x if x <= 1 else math.nan], at=[1.0]))
    assert (r.first_order, r.second_order) == ("agreement", "undetermined") and "not finite" in r.notes[-1]


# --- the page -----------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def page():
    ns = {}
    text = (Path(__file__).resolve().parents[1] / "docs" / "external-solver.md").read_text(encoding="utf-8")
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        exec(block, ns)
    return ns


def test_the_several_outputs_of_the_page_against_a_closed_form(page):
    """−(k u′)′ = q with u(0) = u(1) = 0, k constant on four pieces: u from the flux k u′ = s − q x, at 40 digits."""
    mpmath = pytest.importorskip("mpmath")

    def exact(pieces, *k):
        q, e = mpmath.mpf(10), [mpmath.mpf(i) / 4 for i in range(5)]
        inverse = [(e[i + 1] - e[i]) / k[i] for i in range(4)]
        moment = [q * (e[i + 1] ** 2 - e[i] ** 2) / 2 / k[i] for i in range(4)]
        return sum(moment) / sum(inverse) * sum(inverse[:pieces]) - sum(moment[:pieces])

    C = np.outer(page["std"], page["std"]) * page["corr"]
    with mpmath.workdps(40):
        k0 = [mpmath.mpf(float(v)) for v in page["k0"]]
        ij = [tuple(int(i == a) for a in range(4)) for i in range(4)]
        G = np.array([[float(mpmath.diff(partial(exact, o), k0, i)) for i in ij] for o in (1, 2, 3)])
        H = np.array([[[float(mpmath.diff(partial(exact, o), k0, tuple(map(sum, zip(i, j))))) for j in ij] for i in ij]
                      for o in (1, 2, 3)])
        value = [float(exact(o, *k0)) for o in (1, 2, 3)]
    profile = page["profile"]
    np.testing.assert_allclose(profile.values, value, rtol=1e-11)
    np.testing.assert_allclose(profile.cov(), G @ C @ G.T, rtol=1e-9)
    np.testing.assert_allclose(profile.bias, 0.5 * np.einsum("oij,ij->o", H, C), rtol=1e-8)


def test_the_sigma_points_are_at_the_root_of_the_number_of_sources():
    """What the page says of their distance, and of scale=1/r."""
    m = ec.Model(order=2)
    xs = [m.input(0.0, std=1.0, bias=0.0) for _ in range(9)]
    seen = []

    def f(*x):
        seen.append(x)
        return math.exp(sum(x) / 9)

    one = ec.compare_methods(f_of(f), xs, methods=("calculus", "sigma_points"), vectorized=False).results
    moved = [sorted(abs(v) for v in x) for x in seen if len(set(x)) > 1]
    assert len(moved) == 18 and all(v[-1] == pytest.approx(3.0) and v[-2] == 0 for v in moved)
    seen.clear()
    small = ec.compare_methods(f_of(f), xs, methods=("calculus", "sigma_points"), vectorized=False, scale=1 / 9).results
    assert max(max(x) - min(x) for x in seen) == pytest.approx(1.0)
    for name, rtol in (("calculus", 1e-14), ("sigma_points", 0.1)):
        assert small[name].gamma_estimate == pytest.approx(one[name].variance, rel=rtol)
        assert small[name].variance == pytest.approx(one[name].variance / 9, rel=rtol)
        assert small[name].bias == pytest.approx(one[name].bias / 9, rel=rtol)


def f_of(f):
    g = lambda *x: np.full(9, math.exp(sum(x) / 9) / 9)                                                   # noqa: E731
    return ec.wrap(f, gradient=g, hessian=lambda *x: np.full((9, 9), math.exp(sum(x) / 9) / 81))
