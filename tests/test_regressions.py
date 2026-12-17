"""Regression tests for the defects found by an independent code review, each attached to its guarantee:
G9 / G23 (scale-mixed covariances), G16 / G17 (tiny and huge arguments), G7 / G17 (refusals identical at both
orders), G19 (step-halving check at stationary points), G21 (models), comparisons (==, complex, None) and the
exception classes."""

import math
import pickle

import numpy as np
import pytest

import errorcalculus as ec


# --- G9, G23: covariances with variables in different units ----------------------------------------------------------
@pytest.mark.parametrize("C", [
    [[1e3, 0.0], [0.0, 1e-12]],
    [[1e4, 1e-5], [1e-5, 1e-12]],                     # correlation 0.1
    [[1e20, 0.0, 0.0], [0.0, 1.0, 0.5e-10], [0.0, 0.5e-10, 1e-20]],
])
def test_g09_scale_mixed_covariance(C):
    C = np.array(C)
    m = ec.Model(order=2)
    xs = m.correlated(np.ones(len(C)), cov=C)
    got = ec.covariance_matrix(list(xs))
    d = np.sqrt(np.diag(C))
    assert np.allclose(got / np.outer(d, d), C / np.outer(d, d), rtol=0, atol=1e-14 * len(C))


def test_g09_scale_mixed_singular():
    # rank one in correlation (perfectly correlated) at very different scales: one source
    s = np.array([1e5, 1e-7])
    C = np.outer(s, s)
    m = ec.Model(order=1)
    xs = m.correlated([0.0, 0.0], cov=C)
    assert len(m.sources) == 1
    assert ec.covariance_matrix(list(xs)) == pytest.approx(C, rel=1e-14)


def test_g09_zero_variance_rows():
    m = ec.Model(order=1)
    xs = m.correlated([1.0, 2.0, 3.0], cov=np.diag([0.0, 4.0, 0.0]))
    assert [q.std for q in xs] == [0.0, 2.0, 0.0]
    with pytest.raises(ec.CovarianceError):
        m.correlated([1.0, 2.0], cov=[[0.0, 1e-3], [1e-3, 1.0]])


def test_g23_operator_scale_mixed_diffusion():
    op = ec.BiasOperator(drift=[0.0, 0.0], diffusion=np.diag([1e3, 1e-12]), dimension=2)
    assert op.gamma(lambda a, b: b, at=[0.0, 0.0]) == pytest.approx(1e-12, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("order", [1, 2])
def test_summary_std_no_underflow(order):
    """Regression: summary().std was √(s·Γ), 0 for std = 1e-200 (Γ underflows), and differed from .std in the last
    digit at s = 1."""
    m = ec.Model(order=order)
    kw = {} if order == 1 else {"bias": 0.0}
    q = m.input(1.0, std=1e-200, **kw)
    assert q.summary().std == 1e-200
    assert q.summary(scale=0.25).std == 0.5e-200
    x, y = m.input(1.2, std=0.1, **kw), m.input(0.7, std=0.05, **kw)
    f = x * ec.sin(y) + x ** 2
    assert f.summary().std == f.std


def test_operator_rejects_a_quantity_of_another_model():
    """Regression: a function returning a quantity captured from another model had its bias or Γ read in silence."""
    other = ec.Model(order=2).input(0.0, std=1.0, bias=0.7)
    op = ec.BiasOperator(drift=[0.0], diffusion=[[1.0]], dimension=1)
    for call in (lambda: op.apply(lambda t: other, at=[0.0]),
                 lambda: op.gamma(lambda t: other, at=[0.0]),
                 lambda: op.gamma(lambda t: t, lambda t: other, at=[0.0]),
                 lambda: op.gamma_via_bias(lambda t: other, at=[0.0])):
        with pytest.raises(ec.ModelMismatchError):
            call()
    with pytest.raises(ec.ModelMismatchError):
        u = lambda t: (other if isinstance(t, ec.Quantity) else t,)       # the identity on numbers
        op.transport(u, inverse=lambda w: (w,)).apply(lambda t: t, at=[0.0])


# --- G16, G17: tiny and huge arguments (no overflow / underflow of intermediates) ------------------------------------
_D1 = {"log": lambda v: 1 / v, "log10": lambda v: 1 / v / math.log(10), "log2": lambda v: 1 / v / math.log(2),
       "asinh": lambda v: 1 / math.hypot(1, v), "atan": lambda v: (1 / math.hypot(1, v)) ** 2,
       "acosh": lambda v: 1 / (math.sqrt(v - 1) * math.sqrt(v + 1))}


@pytest.mark.parametrize("name, v, s", [
    ("log", 1e-200, 1e-202), ("log10", 1e-170, 1e-172), ("log2", 1e-180, 1e-182), ("log", 1e-140, 1e-142),
    ("asinh", 1e200, 1e190), ("asinh", 1e-200, 1e-202), ("asinh", 1e140, 1e138), ("atan", 1e150, 1e140),
    ("atan", 1e-170, 1e-172), ("acosh", 1e200, 1e190), ("acosh", 1e140, 1e138),
])
@pytest.mark.parametrize("order", [1, 2])
def test_g17_extreme_arguments(name, v, s, order):
    """Never a foreign exception nor a silently wrong value: the right value, or NonFiniteError in both engines
    (A = ½ f″ Γ needs f″ representable: f″(1e-200) = −1e400 is not)."""
    fn = getattr(ec, name)
    m = ec.Model(order=order)
    try:
        q = fn(m.input(v, std=s))
    except ec.NonFiniteError:
        assert order == 2
        with pytest.raises(ec.NonFiniteError):
            fn(m.input_array([v], std=[s]))
        return
    arr = fn(m.input_array([v], std=[s]))
    assert q.std == pytest.approx(abs(_D1[name](v)) * s, rel=1e-13, abs=0.0)
    assert arr.std[0] == pytest.approx(q.std, rel=1e-14, abs=0.0)
    if order == 2:
        assert arr.bias[0] == pytest.approx(q.bias, rel=1e-14, abs=1e-300)


def test_g17_atan2_hypot_extreme():
    m = ec.Model(order=2)
    a, b = m.input(1e-90, std=1e-92), m.input(1e-90, std=1e-92)
    t = ec.atan2(a, b)
    assert t.std == pytest.approx(math.hypot(1e-92, 1e-92) / (2e-90), rel=1e-13, abs=0.0)
    h = ec.hypot(m.input(1e105, std=1e100), m.input(1e105, std=1e100))
    # A = ½(h_xx σ² + h_yy σ²) with h_xx = h_yy = y²/r³ = 1/(2√2 · 1e105)
    assert h.bias == pytest.approx(1e200 / (2 * math.sqrt(2) * 1e105), rel=1e-13)
    h2 = ec.hypot(m.input(1e200, std=1e150), m.input(1e200, std=1e150))
    assert math.isfinite(h2.bias) and h2.bias > 0
    h3 = ec.hypot(m.input(1e-110, std=1e-112), m.input(1e-110, std=1e-112))
    assert math.isfinite(h3.bias) and h3.bias > 0
    t2 = ec.atan2(1.0, m.input(1e160, std=1e150))   # Γ = 1e-340 underflows; std (scaled norm) does not
    assert t2.std == pytest.approx(1e-170, rel=1e-4, abs=0.0)  # derivative 1e-320 is subnormal: few significant bits


def test_g17_gamma_overflow_is_nonfinite_error():
    m = ec.Model(order=1)
    x = m.input(1.0, std=1e200)
    with pytest.raises(ec.NonFiniteError):
        x.gamma
    with pytest.raises(ec.NonFiniteError):
        ec.covariance_matrix([x])
    y = m.input(0.0, std=1e154) + m.input(0.0, std=1e154)
    with pytest.raises(ec.NonFiniteError):
        y.gamma
    with pytest.raises(ec.NonFiniteError):
        m.input(1.0, std=1e100).summary(scale=1e200)


def test_g17_readings_overflow_is_nonfinite_error():
    """Regression: QuantityArray.cov(), contributions() and the elementwise gamma returned inf in silence (or with a
    NumPy warning only), where covariance_matrix and Quantity.gamma raise NonFiniteError."""
    import warnings
    m = ec.Model(order=2, bias_breakdown=True)
    a = m.input_array([1.0, 2.0], std=1e200, bias=0.0, name="a")
    x = m.input(1.0, std=1e200, bias=0.0, name="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")              # no NumPy warning either
        with pytest.raises(ec.NonFiniteError):
            a.cov()
        with pytest.raises(ec.NonFiniteError):
            ec.gamma(a, a)
        with pytest.raises(ec.NonFiniteError):
            ec.contributions(x)
        with pytest.raises(ec.NonFiniteError):
            ec.contributions(a)
        with pytest.raises(ec.NonFiniteError):
            ec.contributions(x * x * x, kind="bias")


# --- G7, G17: an empty sharp that depends on a source, at a singular point; a lone bias of a constant gives
# NonFiniteError --------------------------------------------------------------------------------------------------------
def _w_both_orders():
    m1, m2 = ec.Model(order=1), ec.Model(order=2)
    w1 = (lambda x: x ** 2 - 2 * x + 1)(m1.input(1.0, std=0.1))
    w2 = (lambda x: x ** 2 - 2 * x + 1)(m2.input(1.0, std=0.1))
    assert not w1.sharp and not w2.sharp and w2.bias == pytest.approx(0.01)
    return m1, m2, w1, w2


@pytest.mark.parametrize("op", [ec.sqrt, lambda w: w ** 0.5, lambda w: w ** 1.5, lambda w: ec.atan2(w, 0.0)])
def test_g17_refusal_same_at_both_orders(op):
    """Identical at both orders. w = (x − 1)² at x = 1 has an empty sharp but depends on x, and its null jet does not
    decide √w = |x − 1| (Γ = 0.01): refused by NonDifferentiableError at both orders (0.3.3, R1; up to 0.3.2 order 1
    returned a value without error, and order 2 refused it through its bias by NonFiniteError). A constant (an input
    with std=0) passes at both orders, with the same value."""
    m1, m2, w1, w2 = _w_both_orders()
    for w in (w1, w2):
        with pytest.raises(ec.NonDifferentiableError, match="depends on a source of error"):
            op(w)
    z1, z2 = m1.input(0.0, std=0.0), m2.input(0.0, std=0.0)
    assert op(z1).sharp == {} and op(z2).sharp == {} and op(z2).bias == 0.0
    assert op(z2).value == op(z1).value


@pytest.mark.parametrize("op", [abs, lambda w: ec.hypot(w, 0.0)])
def test_g17_a_null_jet_that_decides(op):
    """|w| and hypot(w, 0) with w = (x − 1)² = O(|x − 1|²): at order 1 the jet is null exactly (Γ = 0) and the result
    still depends on x; at order 2 the bias of w is not zero and cannot be propagated there (NonFiniteError, as up to
    0.3.2)."""
    m1, m2, w1, w2 = _w_both_orders()
    r = op(w1)
    assert r.value == 0.0 and r.sharp == {} and r._d
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(r)
    with pytest.raises(ec.NonFiniteError):
        op(w2)


def test_g17_lone_bias_at_singular_point():
    m = ec.Model(order=2)
    s = m.input(0.0, std=0.0, bias=0.5)
    for op in (abs, ec.sqrt, lambda w: w ** 0.5, lambda w: ec.hypot(w, 0.0), lambda w: ec.atan2(w, 0.0),
               lambda w: ec.atan2(w, -1.0)):
        with pytest.raises(ec.NonDifferentiableError):
            op(s)
    sa = m.input_array([0.0, 1.0], std=0.0, bias=[0.5, 0.0])
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(sa)
    # without bias: exact result, at both engines
    z = m.input(0.0, std=0.0)
    assert ec.sqrt(z).value == 0.0
    assert ec.sqrt(m.input_array([0.0, 4.0], std=0.0)).values.tolist() == [0.0, 2.0]


# --- G19: step-halving check beyond the rounding noise ---------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 2])
def test_g19_no_false_alarm(order):
    m = ec.Model(order=order)
    f = ec.wrap(lambda t: math.exp(t) - t)          # stationary point at 0
    q = f(m.input(0.0, std=0.1))
    assert q.std == pytest.approx(0.0, abs=1e-8)
    g = ec.wrap(lambda a, b: 3.1 * a + 2.7 * b)      # linear: zero Hessian
    r = g(m.input(1.0, std=0.1), m.input(-2.0, std=0.2))
    if order == 2:
        assert abs(r.bias) < 1e-6


def test_g19_still_alarms_on_a_kink():
    m = ec.Model(order=1)
    f = ec.wrap(lambda t: abs(t - 1e-7), strict=True)
    with pytest.raises(ec.NumericalDerivativeError):
        f(m.input(0.0, std=0.1))


# --- G21: models in atan2 / hypot ------------------------------------------------------------------------------------
def test_g21_binary_functions_check_models():
    m1, m2 = ec.Model(order=2), ec.Model(order=2)
    for a, b in ((m1.input(0.0, std=0.0), m2.input(0.0, std=0.0)),
                 (m1.input(0.0, std=0.1), m2.input(0.0, std=0.1)),
                 (m1.input(0.0, std=0.1), m2.input(-1.0, std=0.1))):
        for fn in (ec.hypot, ec.atan2):
            with pytest.raises(ec.ModelMismatchError):
                fn(a, b)


# --- ==, complex and None -----------------------------------------------------------------------------------------
def test_eq_never_raises():
    m = ec.Model(order=2)
    x = m.input(1e308, std=1.0)
    assert (x == -x) is False
    assert (x == -1e308) is False
    y = m.input(1e308, std=1e308)
    z = m.input(1e308, std=1e308)
    assert (y == -z) is False
    qa = m.input_array([1.0, 2.0], std=0.1)
    assert (qa == None).tolist() == [False, False]  # noqa: E711
    assert (qa != None).tolist() == [True, True]  # noqa: E711
    assert (x == None) is False  # noqa: E711


def test_complex_and_none_operands_refused():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1)
    qa = m.input_array([1.0, 2.0], std=0.1)
    assert type(x * np.complex128(1 + 2j)).__name__ == "ComplexQuantity"      # S32: a complex quantity
    for bad in (np.complex128(1 + 2j), np.array([1 + 2j, 3.0])):     # S34: arrays of complex quantities
        assert type(qa * bad).__name__ == "ComplexQuantityArray"
        if np.ndim(bad):
            assert type(x * bad).__name__ == "ComplexQuantityArray"
    with pytest.raises(ec.UnsupportedOperationError):
        qa < np.array([1j, 2.0])
    with pytest.raises(TypeError):
        qa + None
    with pytest.raises(TypeError):
        np.round(x)
    with pytest.raises(TypeError):
        round(x)


# --- exception classes -----------------------------------------------------------------------------------------------
def test_input_array_errors_in_hierarchy():
    m = ec.Model(order=2)
    with pytest.raises(ec.InputError):
        m.input_array([1.0, 2.0], std=[0.1, 0.2, 0.3])
    with pytest.raises(ec.InputError):
        m.input_array([1.0, 2.0], std=0.1, bias=[0.1, 0.2, 0.3])
    with pytest.raises(ec.InputError):
        m.input_array(["a", "b"], std=0.1)
    q0 = m.input_array(1.0, std=0.1, name="z0")
    assert m.inputs[-1] is q0[()]
    assert "z0[()]" in [str(k) for k in m.groups]
    assert pickle.loads(pickle.dumps(q0)).values == 1.0
