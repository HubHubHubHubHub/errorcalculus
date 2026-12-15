"""Version 0.3.1, layer 1: warnings at a tie of a comparison (G55), at a corner of a wrapped function (G56) and when the
first order leaves out more variance than it reports (G57); NumPy's shape functions on arrays. No value changes: the
numbers below are those of version 0.3.0, bit for bit."""

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec


def _silent(fn):
    """fn() raises no warning at all (every warning is an error here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()


def _pair(order=2, sx=1.0, sy=1.0, vx=1.0, vy=1.0):
    m = ec.Model(order=order)
    kw = {} if order == 1 else {"bias": 0.0}
    return m, m.input(vx, std=sx, name="x", **kw), m.input(vy, std=sy, name="y", **kw)


# ---------------------------------------------------------------------------------------------------------------------
# G55: comparisons at a tie
# ---------------------------------------------------------------------------------------------------------------------
def test_tie_warning_is_a_user_warning_at_the_root():
    assert issubclass(ec.TieWarning, UserWarning)
    assert issubclass(ec.DegenerateFirstOrderWarning, UserWarning)
    assert "TieWarning" in ec.__all__ and "DegenerateFirstOrderWarning" in ec.__all__


def test_max_and_min_at_a_tie_warn_and_keep_the_values_of_030():
    _, x, y = _pair()
    with pytest.warns(ec.TieWarning, match="tie"):
        M = max(x, y)
    assert (M.value, M.gamma, M.bias, dict(M.sharp)) == (1.0, 1.0, 0.0, {"x": 1.0})
    with pytest.warns(ec.TieWarning):
        N = min(x, y)
    assert (N.value, N.gamma, N.bias, dict(N.sharp)) == (1.0, 1.0, 0.0, {"x": 1.0})


@pytest.mark.parametrize("op", ["<", "<=", ">", ">="])
def test_every_ordering_comparison_at_a_tie_warns_and_compares_the_values(op):
    _, x, y = _pair(order=1)
    expected = {"<": False, "<=": True, ">": False, ">=": True}[op]
    with pytest.warns(ec.TieWarning):
        r = eval(f"x {op} y")
    assert r is expected


def test_sorted_and_a_number_at_a_tie_warn():
    m, x, y = _pair()
    with pytest.warns(ec.TieWarning):
        sorted([y, x])
    z = m.input(0.0, std=0.5, bias=0.0, name="z")
    with pytest.warns(ec.TieWarning):
        assert (z > 0) is False
    with pytest.warns(ec.TieWarning):
        max(z, 0.0)
    with pytest.warns(ec.TieWarning):
        assert (0.0 <= z) is True                      # the reflected comparison
    with pytest.warns(ec.TieWarning):
        z >= np.float64(0.0)
    s = m.input(1.0, std=0.0, bias=0.1, name="s")      # a purely systematic error is an error
    with pytest.warns(ec.TieWarning):
        s < 1.0


def test_arrays_at_a_tie_warn():
    m = ec.Model(order=1)
    X = m.input_array([1.0, 2.0], std=1.0, name="X")
    Y = m.input_array([1.0, 3.0], std=1.0, name="Y")
    with pytest.warns(ec.TieWarning):
        r = X < Y
    assert r.tolist() == [False, True]
    with pytest.warns(ec.TieWarning):
        X >= np.array([0.0, 2.0])
    with pytest.warns(ec.TieWarning):
        Y[0] <= X                                       # a scalar against an array
    _silent(lambda: X[0] <= X)                          # the same quantity: equal errors


def test_comparisons_without_a_tie_or_with_equal_errors_are_silent():
    m, x, y = _pair()
    w = m.input(2.0, std=1.0, bias=0.0, name="w")
    c = m.input(2.0, std=0.0, name="c")                  # an exact constant
    _silent(lambda: max(x, w))
    _silent(lambda: sorted([w, x, 3.0]))
    _silent(lambda: max(x, x))
    _silent(lambda: x <= x + 0.0)
    _silent(lambda: c >= 2.0)
    _silent(lambda: x == y)
    _silent(lambda: x != y)
    m1 = ec.Model(order=1)
    X = m1.input_array([1.0, 2.0], std=1.0, name="X")
    _silent(lambda: X < np.array([5.0, 6.0]))
    _silent(lambda: X <= X)
    m2 = ec.Model(order=1)
    with pytest.raises(ec.ModelMismatchError):
        _silent(lambda: x < m2.input(1.0, std=1.0))


def test_the_tie_check_never_refuses_a_comparison_of_030():
    """The errors are read at the tied pairs only, without arithmetic: no certified rule, no overflow of another
    pair."""
    m = ec.Model(order=1, certified=True)
    X = m.input_array([float(2**53), 1.0], std=0.0)
    assert _silent(lambda: X < np.array([2**53 + 1, 2], dtype=np.int64)).tolist() == [False, True]
    Y = m.input_array([1.0, 2.0], std=0.0)
    assert _silent(lambda: Y <= [1.0, np.inf]).tolist() == [True, True]
    Z = ec.Model(order=1).input_array([1.0, 1e308], std=0.0)          # exact constants; the other pair overflows
    assert _silent(lambda: Z <= np.array([1.0, -1e308])).tolist() == [True, False]


def test_an_object_array_of_numbers_at_a_tie_warns():
    X = ec.Model(order=1).input_array([1.0, 2.0], std=1.0)
    with pytest.warns(ec.TieWarning):
        assert (X <= np.array([1.0, 3.0], dtype=object)).tolist() == [True, True]
    with pytest.warns(ec.TieWarning):
        X[0] >= np.array([1.0, 0.0], dtype=object)


def test_object_integers_are_compared_exactly_by_the_tie_check():
    """Python integers in an object array are not rounded to floats: 2**53 + 1 is no tie with 2**53, and 2**10000
    does not overflow (the comparisons of 0.3.0)."""
    X = ec.Model(order=1).input_array([float(2**53), 1.0], std=1.0)
    assert _silent(lambda: X < np.array([2**53 + 1, 2], dtype=object)).tolist() == [True, True]
    assert _silent(lambda: X <= np.array([2**53 + 1, 2], dtype=object)).tolist() == [True, True]
    assert _silent(lambda: X < np.array([2**10000, 3], dtype=object)).tolist() == [True, True]
    with pytest.warns(ec.TieWarning):                                   # the second pair is a tie
        assert (X < np.array([2**10000, 1], dtype=object)).tolist() == [True, False]


def test_the_tie_text_states_its_hypotheses():
    _, x, y = _pair()
    with pytest.warns(ec.TieWarning, match="can have a bias of order ε") as rec:
        max(x, y)
    assert "independent centred Gaussian errors" in str(rec[0].message)


# ---------------------------------------------------------------------------------------------------------------------
# G56: a corner of a wrapped function without its gradient
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 2])
def test_wrap_of_max_at_a_tie_warns_and_keeps_the_values_of_030(order):
    _, x, y = _pair(order=order, sy=2.0)
    F = ec.wrap(lambda a, b: max(a, b))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        W = F(x, y)
    texts = [str(w.message) for w in rec if w.category is ec.NumericalDerivativeWarning]
    assert any("corner" in t for t in texts)
    assert len(texts) == (1 if order == 1 else 2)        # order 2: the Hessian check of 0.3.0 as well
    assert (W.value, W.gamma) == (1.0, 1.2499999999770823)
    assert dict(W.sharp) == {"x": 0.49999999999541644, "y": 0.9999999999908329}
    if order == 2:
        assert W.bias == 10240.0


def test_wrap_of_abs_at_zero_warns_and_strict_refuses():
    m = ec.Model(order=1)
    t = m.input(0.0, std=0.5, name="t")
    with pytest.warns(ec.NumericalDerivativeWarning, match="corner"):
        W = ec.wrap(lambda a: abs(a))(t)
    assert (W.value, W.gamma) == (0.0, 0.0)
    with pytest.raises(ec.NumericalDerivativeError, match="corner"):
        ec.wrap(lambda a: abs(a), strict=True)(t)
    _silent(lambda: ec.wrap(lambda a: abs(a), check=False)(t))   # no check asked: none made, as in 0.3.0


@pytest.mark.parametrize("func, at", [
    (math.exp, (0.3,)),
    (lambda t: t * t, (0.0,)),                            # stationary point
    (lambda t: math.cos(t), (0.0,)),                      # stationary point
    (lambda a, b: a * b + math.sin(a), (1.0, 2.0)),
    (lambda a, b: 3.0 * a - 2.0 * b, (10.0, -3.0)),       # linear: the jump is rounding noise
    (lambda a: math.exp(50.0 * a), (0.1,)),               # a large curvature against the gradient
    (lambda a: abs(a), (1e-3,)),                          # a corner farther than the step: not seen, correctly
])
@pytest.mark.parametrize("order", [1, 2])
def test_smooth_wrapped_functions_are_silent(func, at, order):
    m = ec.Model(order=order)
    xs = [m.input(v, std=0.1) for v in at]
    _silent(lambda: ec.wrap(func)(*xs))


def test_a_bend_sharper_than_the_step_is_reported_as_such():
    """√(t² + δ²) with δ = 1e-12, far below the step (≈ 6e-6): at the steps it looks like abs at 0; the text says it
    may be a corner or a bend the step does not resolve (the evaluations cannot tell them apart)."""
    t = ec.Model(order=1).input(0.0, std=0.1)
    with pytest.warns(ec.NumericalDerivativeWarning, match="bends on a scale smaller than the step") as rec:
        W = ec.wrap(lambda a: math.sqrt(a * a + 1e-24))(t)
    assert "not differentiable there" not in str(rec[0].message)
    assert W.gamma == 0.0
    W2 = _silent(lambda: ec.wrap(lambda a: math.sqrt(a * a + 1e-24), step=1e-14)(t))   # a step that resolves it
    assert W2.gamma == 0.0


def test_supplied_gradient_is_not_checked():
    m = ec.Model(order=1)
    t = m.input(1.0, std=0.1, name="t")
    W = _silent(lambda: ec.wrap(lambda a: a * a, gradient=lambda a: [5.0])(t))  # trusted, as documented
    assert W.gamma == pytest.approx(0.25, rel=1e-15)                           # the true Γ is 0.04
    assert "trusted" in ec.wrap.__doc__


# ---------------------------------------------------------------------------------------------------------------------
# G57: the first order at a critical point
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("func, at, std, ref", [
    (lambda q: ec.cos(q), 0.0, 0.3, (1.0, 0.0, -0.045, 0.955)),
    (lambda q: ec.exp(-q * q), 0.0, 3.0, (1.0, 0.0, -9.0, -8.0)),
    (lambda q: q * q, 0.0, 0.1, (0.0, 0.0, 0.010000000000000002, 0.010000000000000002)),
])
def test_summary_at_a_critical_point_warns_and_keeps_the_values_of_030(func, at, std, ref):
    m = ec.Model(order=2)
    q = func(m.input(at, std=std, bias=0.0, name="x"))
    with pytest.warns(ec.DegenerateFirstOrderWarning, match="a lower bound of the standard deviation"):
        S = q.summary()
    assert (S.value, S.std, S.bias, S.corrected_value) == ref
    assert (q.gamma, q.bias) == (ref[1], ref[2])
    _silent(lambda: str(q))                               # only summary warns
    _silent(lambda: q.std)


def test_summary_warning_reports_the_relative_shift_of_the_corrected_value():
    m = ec.Model(order=2)
    q = ec.exp(-m.input(0.0, std=3.0, bias=0.0) ** 2)
    with pytest.warns(ec.DegenerateFirstOrderWarning) as rec:
        q.summary()
    assert "9 times |value|" in str(rec[0].message)
    m0 = ec.Model(order=2)
    q0 = m0.input(0.0, std=0.1, bias=0.0) ** 2                                 # value 0: the shift alone
    with pytest.warns(ec.DegenerateFirstOrderWarning) as rec:
        q0.summary()
    assert "|value|" not in str(rec[0].message)


def test_summary_with_the_breakdown_separates_the_declared_bias():
    m = ec.Model(order=2, bias_breakdown=True)
    q = ec.cos(m.input(0.0, std=0.3, bias=0.01, name="x"))
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        q.summary()
    p = m.input(1.0, std=0.0, bias=0.1, name="p")        # purely systematic: no curvature, silent
    _silent(lambda: p.summary())
    _silent(lambda: (p * 2.0).summary())


def test_summary_at_a_critical_point_of_an_array_warns():
    m = ec.Model(order=2)
    X = m.input_array([0.0, 1.0], std=0.3, bias=0.0)
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        np.cos(X).summary()


def test_summary_silent_cases():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0, name="x")
    _silent(lambda: (x * x).summary())                   # small error against the curvature
    _silent(lambda: ec.cos(x).summary(scale=1e-4))
    c = m.input(2.0, std=0.0, name="c")
    _silent(lambda: (c * c).summary())                   # no error at all
    m1 = ec.Model(order=1)
    _silent(lambda: ec.cos(m1.input(0.0, std=0.3)).summary())   # order 1: no bias to compare with
    z = ec.cos(ec.Model(order=2).input(0.0, std=0.3, bias=0.0))
    _silent(lambda: z.summary(scale=0.0))
    # a systematic input without the breakdown: A cannot be split, nothing is said (a written limit)
    ms = ec.Model(order=2)
    s = ms.input(1.0, std=0.0, bias=0.1, name="s")
    _silent(lambda: s.summary())
    _silent(lambda: ec.cos(ms.input(0.0, std=0.3, bias=0.0, name="t")).summary())
    # a saddle, xy at (0, 0): Γ = 0 and A = 0 (a written limit)
    mc = ec.Model(order=2)
    _silent(lambda: (mc.input(0.0, std=1.0, bias=0.0) * mc.input(0.0, std=1.0, bias=0.0)).summary())


@pytest.mark.parametrize("bb", [False, True])
def test_many_small_errors_are_silent_and_underflows_do_not_hide_a_critical_point(bb):
    """Σ xᵢ² over 300 inputs of value 1 and std 0.1: Γ = 12, A = 3; the second-order term omitted has the variance 0.06
    (Gaussian errors): silent (n = 300 sources in the bound). x² at 0 with std 1e-100: Γ = 0, A = 1e-200, whose square
    underflows: the critical point is still reported (no square is formed)."""
    m = ec.Model(order=2, bias_breakdown=bb)
    X = m.input_array(np.ones(300), std=0.1, bias=0.0)
    q = np.sum(X * X)
    S = _silent(lambda: q.summary())
    assert (S.variance, S.bias) == (12.000000000000002, 3.000000000000001)
    m1 = ec.Model(order=2, bias_breakdown=bb)
    x = m1.input(0.0, std=1e-100, bias=0.0)
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        S1 = (x * x).summary()
    assert (S1.std, S1.bias) == (0.0, 1e-200)


def test_curvature_terms_are_summed_with_an_extended_exponent():
    """z² + b terms with std(z) = 1e154 and bias(b) = −1e308: A = 0 and Γ = 0 at z = 0. At scale 1e-300 the curvature
    part is 2e8 while the unscaled sum overflows; four terms of 5e307 at scale 1 make A_c = 2e308, beyond the floats,
    with a bound √(2/4)·A_c ≈ 1.41e308 inside them: both reported. x² − y² at scale 2: the curvature terms ±1e308
    cancel (A_c = 0): silent, and no refusal (the values of 0.3.0)."""
    m = ec.Model(order=2, bias_breakdown=True)
    q = sum(m.input(0.0, std=1e154, bias=0.0) ** 2 + m.input(0.0, std=0.0, bias=-1e308) for _ in range(2))
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        q.summary(scale=1e-300)
    mb = ec.Model(order=2, bias_breakdown=True)
    qb = sum(mb.input(0.0, std=math.sqrt(5e307), bias=0.0) ** 2 + mb.input(0.0, std=0.0, bias=-5e307)
             for _ in range(4))
    assert (qb.gamma, qb.bias) == (0.0, 0.0)
    with pytest.warns(ec.DegenerateFirstOrderWarning, match="= 1.414213562"):
        qb.summary()
    m2 = ec.Model(order=2, bias_breakdown=True)
    x, y = (m2.input(0.0, std=1e154, bias=0.0) for _ in range(2))
    S = _silent(lambda: (x**2 - y**2).summary(scale=2))
    assert (S.value, S.std, S.bias, S.corrected_value) == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("bb", [False, True])
def test_the_bound_is_decided_exactly(bb):
    """Three cases at the edge of the floats: a cancellation of curvature terms that leaves a tiny one (x² − y² + z²,
    terms 1e308, −1e308, 1e-200: A_c = 1e-200, Γ = 0); a standard deviation one ulp below the bound (x² · 2⁴⁰⁰ at
    x = 0.5⁻ with n = 2: sd = (1 − 2⁻⁵³)·2⁴⁰⁰, bound 2⁴⁰⁰); a scale that makes s·A underflow (x² at 0, std 1e-100,
    scale 1e-200). All reported; the values are those of 0.3.0."""
    m = ec.Model(order=2, bias_breakdown=bb)
    x, y = (m.input(0.0, std=1e154, bias=0.0) for _ in range(2))
    z = m.input(0.0, std=1e-100, bias=0.0)
    if bb:
        with pytest.warns(ec.DegenerateFirstOrderWarning):
            S = (x**2 - y**2 + z**2).summary()
        assert (S.std, S.bias) == (0.0, 1e-200)
    m2 = ec.Model(order=2, bias_breakdown=bb)
    u = m2.input(math.nextafter(0.5, 0.0), std=1.0, bias=0.0)
    m2.input(0.0, std=1.0, bias=0.0)                                     # a second source, unused: n = 2
    q = u**2 * 2.0**400
    with pytest.warns(ec.DegenerateFirstOrderWarning, match="n = 2 error sources"):
        S2 = q.summary()
    assert S2.std < 2.0**400 == S2.bias
    for v in (0.5, math.nextafter(0.5, math.inf)):                       # at the bound and one ulp above: silent
        mv = ec.Model(order=2, bias_breakdown=bb)
        uv = mv.input(v, std=1.0, bias=0.0)
        mv.input(0.0, std=1.0, bias=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ec.DegenerateFirstOrderWarning)
            Sv = (uv**2 * 2.0**400).summary()
        assert Sv.std >= 2.0**400 == Sv.bias
    mt = ec.Model(order=2, bias_breakdown=bb)                            # s·A subnormal, not zero
    t = mt.input(1.0, std=1.0, bias=0.0)
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        St = (math.ulp(0.0) * t**2).summary(scale=1.49)
    assert (St.std, St.bias) == (2 * math.ulp(0.0), math.ulp(0.0))
    m3 = ec.Model(order=2, bias_breakdown=bb)
    w = m3.input(0.0, std=1e-100, bias=0.0)
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        S3 = (w * w).summary(scale=1e-200)
    assert (S3.std, S3.bias) == (0.0, 0.0)


@pytest.mark.parametrize("extra, warns", [(0, True), (299, False)])
def test_the_bound_counts_the_sources_of_the_model(extra, warns):
    """x² at 0.1 with std 1: √Γ = 0.2, A_c = 1. With n = 1 source the bound √2 exceeds 0.2: reported; with 299 more
    sources in the model, √(2/300) ≈ 0.082 is below it: silent (the bound weakens with n)."""
    m = ec.Model(order=2)
    x = m.input(0.1, std=1.0, bias=0.0)
    for _ in range(extra):
        m.input(0.0, std=1.0, bias=0.0)
    q = x * x
    if warns:
        with pytest.warns(ec.DegenerateFirstOrderWarning, match="n = 1 error sources"):
            S = q.summary()
    else:
        S = _silent(lambda: q.summary())
    assert (S.std, S.bias) == (math.sqrt(q.gamma), 1.0) and abs(S.std - 0.2) < 1e-15


def test_constrained_optimum_is_silent():
    """X31: at an optimum under a constraint, the gradient of the full function does not vanish (an active multiplier):
    min of (x − 3)² + (y − 4)² on the unit circle is at (0.6, 0.8), where the gradient is (−4.8, −6.4)."""
    m = ec.Model(order=2)
    x = m.input(0.6, std=0.05, bias=0.0, name="x")
    y = m.input(0.8, std=0.05, bias=0.0, name="y")
    C = (x - 3.0) ** 2 + (y - 4.0) ** 2
    assert C.gamma == pytest.approx(64 * 0.05**2, rel=1e-12)
    _silent(lambda: C.summary())


# ---------------------------------------------------------------------------------------------------------------------
# NumPy's shape functions on arrays (F8)
# ---------------------------------------------------------------------------------------------------------------------
def test_numpy_shape_functions():
    m = ec.Model(order=1)
    X = m.input_array([1.0, 2.0, 3.0], std=0.1)
    assert (np.ndim(X), np.shape(X), np.size(X), np.size(X, 0)) == (1, (3,), 3, 3)
    Y = m.input_array(np.zeros((2, 3)), std=0.1)
    assert (np.ndim(Y), np.shape(Y), np.size(Y), np.size(Y, 1), np.size(Y, -2)) == (2, (2, 3), 6, 3, 2)
    with pytest.raises(ec.UnsupportedOperationError):
        np.size(Y, (0, 1))
