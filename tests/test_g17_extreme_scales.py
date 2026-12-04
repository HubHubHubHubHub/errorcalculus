"""G17, extreme scales: when an intermediate result of the propagation underflows or overflows while the exact result is a
normal number, the result keeps its digits or the operation raises NonFiniteError; it is never wrong without an error.

Every case below has a normal exact result (standard deviation and bias) built from an intermediate that leaves the
floating-point range: a squared sharp, a derivative, a scaled entry of a matrix, a scaled right-hand side. The oracles
are closed forms evaluated with mpmath at 60 digits, or exact rationals."""

import math
import sys
import warnings
from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest

import errorcalculus as ec

REL = 1e-13
TINY = float(np.finfo(float).tiny)


def _as_before(value, hexconst):
    """A result of 0.1.3 at ordinary scales, recorded on macOS: the same bits there; elsewhere within 4 units in the last
    place, since pow, exp and log round their last bit differently in other C libraries."""
    ref = float.fromhex(hexconst)
    if sys.platform == "darwin":
        return value == ref
    return abs(value - ref) <= 4 * math.ulp(ref)


def _derivatives(name, x):
    """(f′(x), f″(x)) in mpmath."""
    x = mp.mpf(x)
    ln2, ln10 = mp.log(2), mp.log(10)
    g = 2 / mp.sqrt(mp.pi) * mp.exp(-x * x)
    table = {
        "exp": (mp.exp(x), mp.exp(x)),
        "expm1": (mp.exp(x), mp.exp(x)),
        "log": (1 / x, -1 / x**2),
        "log1p": (1 / (1 + x), -1 / (1 + x) ** 2),
        "log2": (1 / (x * ln2), -1 / (x**2 * ln2)),
        "log10": (1 / (x * ln10), -1 / (x**2 * ln10)),
        "sqrt": (1 / (2 * mp.sqrt(x)), -1 / (4 * x * mp.sqrt(x))),
        "sin": (mp.cos(x), -mp.sin(x)),
        "asin": (1 / mp.sqrt(1 - x**2), x / (1 - x**2) ** mp.mpf(1.5)),
        "atan": (1 / (1 + x**2), -2 * x / (1 + x**2) ** 2),
        "sinh": (mp.cosh(x), mp.sinh(x)),
        "tanh": (mp.sech(x) ** 2, -2 * mp.tanh(x) * mp.sech(x) ** 2),
        "asinh": (1 / mp.sqrt(1 + x**2), -x / (1 + x**2) ** mp.mpf(1.5)),
        "acosh": (1 / mp.sqrt(x**2 - 1), -x / (x**2 - 1) ** mp.mpf(1.5)),
        "erf": (g, -2 * x * g),
        "erfc": (-g, 2 * x * g),
    }
    return table[name]


def _expected(name, x, sigma, bias=0.0):
    with mp.workdps(60):
        d1, d2 = _derivatives(name, x)
        s = mp.mpf(sigma)
        return float(abs(d1) * s), float(d1 * mp.mpf(bias) + d2 * s * s / 2)


# (function, nominal value, standard deviation): every exact standard deviation and bias is a normal number.
UNARY = [
    ("sqrt", 2.0**-500, 2.0**-540),          # the squared sharp underflows
    ("log", 2.0**-500, 2.0**-540),
    ("log", 2.0**600, 2.0**500),             # f″ underflows
    ("log", 2.0**-600, 2.0**-600),           # f″ overflows and the squared sharp underflows: A = −1/2
    ("sqrt", 2.0**700, 2.0**500),            # the denominator of f″ overflows
    ("sqrt", 1.25 * 2.0**-700, 2.0**-720),   # the denominator of f″ is subnormal
    ("sqrt", 2.0**-1060, 2.0**-1000),        # subnormal argument: f″ overflows
    ("log1p", 2.0**600, 2.0**500),
    ("log2", 2.0**600, 2.0**500),
    ("log10", 2.0**600, 2.0**500),
    ("atan", 2.0**600, 2.0**500),            # f′ and f″ underflow
    ("asinh", 2.0**600, 2.0**500),
    ("acosh", 2.0**600, 2.0**500),
    ("tanh", 360.0, 1e150),                  # cosh² overflows
    ("tanh", -400.0, 2.0**800),
    ("exp", -720.0, 2.0**500),               # e^x is subnormal
    ("expm1", -720.0, 2.0**500),
    ("erf", 30.0, 2.0**600),                 # exp(−x²) underflows
    ("erfc", -30.0, 2.0**600),
    ("sin", 3 * 2.0**-1074, 2.0**500),       # f″ is subnormal: ½ f″ would be rounded
    ("asin", 3 * 2.0**-1074, 2.0**500),
    ("sinh", 3 * 2.0**-1074, 2.0**500),
    ("erf", 3 * 2.0**-1074, 2.0**500),
]


def _ids(cases):
    return [f"{c[0]}({float(c[1]).hex()})" for c in cases]


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("name,x,sigma", UNARY, ids=_ids(UNARY))
def test_unary_extreme(name, x, sigma, order, dense):
    m = ec.Model(order=order, bias_breakdown=order == 2)
    q = m.input_array([x], std=sigma, name="x") if dense else m.input(x, std=sigma, name="x")
    r = getattr(ec, name)(q)
    if dense:
        r = r[0]
    std, bias = _expected(name, x, sigma)
    assert std >= TINY and abs(bias) >= TINY
    assert r.std == pytest.approx(std, rel=REL, abs=0.0)
    if order == 2:
        assert r.bias == pytest.approx(bias, rel=REL, abs=0.0)
        parts = ec.contributions(r, kind="bias", by="source")
        assert sum(parts.values()) == pytest.approx(r.bias, rel=REL, abs=0.0)


@pytest.mark.parametrize("dense", [False, True])
def test_unary_extreme_with_input_bias(dense):
    """The input bias goes through f′ (a derivative below the normal range here) and adds to the curvature."""
    m = ec.Model(order=2)
    x, sigma, b = 2.0**600, 2.0**500, 2.0**550
    q = m.input_array([x], std=sigma, bias=b) if dense else m.input(x, std=sigma, bias=b)
    r = ec.atan(q)
    if dense:
        r = r[0]
    _, bias = _expected("atan", x, sigma, b)
    assert r.bias == pytest.approx(bias, rel=REL, abs=0.0)


def _check(q, std, bias=None):
    assert q.std == pytest.approx(std, rel=REL, abs=0.0)
    if bias is not None:
        assert q.bias == pytest.approx(bias, rel=REL, abs=0.0)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [1, 2])
def test_hypot_ratio_underflows(order, dense):
    m = ec.Model(order=order)
    x = m.input_array([2.0**-600], std=2.0**500) if dense else m.input(2.0**-600, std=2.0**500)
    q = ec.hypot(x, 2.0**600)
    if dense:
        q = q[0]
    with mp.workdps(60):
        a, b, s = mp.mpf(2) ** -600, mp.mpf(2) ** 600, mp.mpf(2) ** 500
        r = mp.sqrt(a * a + b * b)
        std = float(a / r * s)
        bias = float(b * b / r**3 * s * s / 2)
    _check(q, std, bias if order == 2 else None)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [1, 2])
def test_atan2_second_derivative_underflows(order, dense):
    """atan2(y, x) with y = 2^300 exact and x = 2^-300 ± 2^800: ∂ₓₓ = 2xy/r⁴ = 2^-1199."""
    m = ec.Model(order=order)
    x = m.input_array([2.0**-300], std=2.0**800) if dense else m.input(2.0**-300, std=2.0**800)
    q = ec.atan2(2.0**300, x)
    if dense:
        q = q[0]
    with mp.workdps(60):
        yy, xx, s = mp.mpf(2) ** 300, mp.mpf(2) ** -300, mp.mpf(2) ** 800
        r2 = xx * xx + yy * yy
        std = float(yy / r2 * s)
        bias = float(2 * xx * yy / r2**2 * s * s / 2)
    _check(q, std, bias if order == 2 else None)


@pytest.mark.parametrize("form", ["number", "quantity", "array"])
@pytest.mark.parametrize("order", [1, 2])
def test_division_derivatives_underflow(order, form):
    """1 / y with y = 2^600 ± 2^500: f′ = −2^-1200, f″ = 2^-1799."""
    m = ec.Model(order=order)
    if form == "array":
        y = m.input_array([2.0**600], std=2.0**500)
        q = (1.0 / y)[0]
    else:
        y = m.input(2.0**600, std=2.0**500)
        q = 1.0 / y if form == "number" else m.input(1.0, std=0.0) / y
    _check(q, 2.0**-700, 2.0**-800 if order == 2 else None)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("x", [-708.0, -707.8, -707.95])
def test_half_second_derivative_below_the_normal_range(x, dense):
    """exp at x ≈ −708: f″ = e^x is normal but ½ f″ is subnormal, and the last bit of f″ would be rounded away before
    the product with Γ; the bias is ½ f″ Γ rounded once (f″ as computed in floating point)."""
    m = ec.Model(order=2)
    s = 2.0**500
    f2 = float(np.exp(np.float64(x)))
    assert f2 / 2 < TINY
    q = m.input_array([x], std=s) if dense else m.input(x, std=s)
    r = ec.exp(q)
    if dense:
        r = r[0]
    assert r.bias == float(F(f2) / 2 * F(s) ** 2)


@pytest.mark.parametrize("breakdown", [False, True])
@pytest.mark.parametrize("dense", [False, True])
def test_division_squared_sharp_underflows_inside_the_range(dense, breakdown):
    """x / y with y = 2^-200 ± 2^-560 (Γ[y] = 2^-1120 underflows, f_yy = 2x/y³ is large): bias x σ²/y³."""
    m = ec.Model(order=2, bias_breakdown=breakdown)
    xv, sx, yv, sy = 3.0, 2.0**-600, 2.0**-200, 2.0**-560
    if dense:
        q = (m.input_array([xv], std=sx, name="x") / m.input_array([yv], std=sy, name="y"))[0]
    else:
        q = m.input(xv, std=sx, name="x") / m.input(yv, std=sy, name="y")
    X, SX, Y, SY = F(xv), F(sx), F(yv), F(sy)
    bias = float(X * SY**2 / Y**3)
    with mp.workdps(40):
        mpq = lambda r: mp.mpf(r.numerator) / r.denominator  # noqa: E731
        std = mp.sqrt(mpq(SX / Y) ** 2 + mpq(X * SY / Y**2) ** 2)
    assert q.std == pytest.approx(float(std), rel=REL)
    assert q.bias == pytest.approx(bias, rel=REL, abs=0.0)
    if breakdown:
        assert sum(ec.contributions(q, kind="bias", by="source").values()) == pytest.approx(bias, rel=REL, abs=0.0)


@pytest.mark.parametrize("c",[1.5 * 2.0**1023, -(1.75 * 2.0**1022), 3 * 2.0**-1074])
@pytest.mark.parametrize("order", [1, 2])
def test_division_by_a_number_whose_reciprocal_leaves_the_range(c, order):
    """q / c with 1/c subnormal (c beyond 2^1022) or infinite (c subnormal): every coefficient is rounded once."""
    m = ec.Model(order=order, bias_breakdown=order == 2)
    v, s, b = (2.0**600, 2.0**600 * 1.3, 2.0**590 * 1.1) if abs(c) > 1 else (2.0**-500, 2.0**-520 * 1.3,
                                                                             2.0**-530 * 1.1)
    q = m.input(v, std=s, bias=b if order == 2 else None, name="x") / c
    assert q.value == float(F(v) / F(c))
    assert q.std == float(F(s) / abs(F(c)))
    if order == 2:
        assert q.bias == float(F(b) / F(c))
        assert ec.contributions(q, kind="bias", by="group") == {"x:bias": float(F(b) / F(c))}


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("x,p,sigma,std,bias", [
    (2.0**-600, 3.0, 2.0**600, 3 * 2.0**-600, 3 * 2.0**600),
    (2.0**-800, 2.5, 2.0**600, 2.5 * 2.0**-600, 1.875 * 2.0**800),
])
def test_power_derivative_underflows(x, p, sigma, std, bias, order, dense):
    m = ec.Model(order=order)
    q = m.input_array([x], std=sigma) if dense else m.input(x, std=sigma)
    r = q**p
    if dense:
        r = r[0]
    _check(r, std, bias if order == 2 else None)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("order", [1, 2])
def test_number_to_a_power_underflows(order, dense):
    """2 ** y with y = −1100 ± 2^1000: the value 2^-1100 underflows, f′ σ and ½ f″ σ² do not."""
    m = ec.Model(order=order)
    y = m.input_array([-1100.0], std=2.0**1000) if dense else m.input(-1100.0, std=2.0**1000)
    r = 2.0**y
    if dense:
        r = r[0]
    with mp.workdps(60):
        f, ln2 = mp.mpf(2) ** -1100, mp.log(2)
        std = float(f * ln2 * mp.mpf(2) ** 1000)
        bias = float(f * ln2 * ln2 * mp.mpf(2) ** 2000 / 2)
    _check(r, std, bias if order == 2 else None)


@pytest.mark.parametrize("dense", [False, True])
def test_quantity_to_a_quantity_power_underflows(dense):
    m = ec.Model(order=2)
    if dense:
        x = m.input_array([2.0**-600], std=2.0**600)
        y = m.input_array([3.0], std=2.0**-1000)
        r = (x**y)[0]
    else:
        r = m.input(2.0**-600, std=2.0**600) ** m.input(3.0, std=2.0**-1000)
    _check(r, 3 * 2.0**-600, 3 * 2.0**600)


@pytest.mark.parametrize("dense", [False, True])
def test_power_intermediate_out_of_range_is_refused(dense):
    """x^(p−1) for x = 0.9999, p = 10⁷: the power of the mantissa itself leaves the range; the standard deviation
    (about 2^-420) cannot be formed with its digits by this method: NonFiniteError, never a silent 0."""
    m = ec.Model(order=1)
    q = m.input_array([0.9999], std=2.0**1000) if dense else m.input(0.9999, std=2.0**1000)
    with pytest.raises(ec.NonFiniteError):
        q**1e7


# --- linear algebra ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("value,sigma", [(2.0**1000, 1.1 * 2.0**-70), (2.0**1000, 2.0**-1000),
                                         (2.0**-1000, 1.1 * 2.0**-1010), (-(2.0**900), 3.0 * 2.0**-200)])
def test_det_one_by_one_is_the_entry(value, sigma, order):
    m = ec.Model(order=order)
    x = m.input(value, std=sigma, bias=sigma if order == 2 else None)
    q = ec.linalg.det([[x]])
    assert q.value == value
    assert q.std == sigma
    if order == 2:
        assert q.bias == sigma


@pytest.mark.parametrize("diagonal", [True, False])
@pytest.mark.parametrize("exponent", [500, -500])
def test_det_curvature_keeps_its_digits(diagonal, exponent):
    """det(diag(t + x, t + x)) has bias σ², det([[t, x], [x, t]]) has bias −σ² (x = 0 ± σ)."""
    m = ec.Model(order=2, bias_breakdown=True)
    t, sigma = 2.0**exponent, 2.0 ** (-exponent // 5)
    x = m.input(0.0, std=sigma, bias=0.0, name="x")
    a = [[t + x, 0], [0, t + x]] if diagonal else [[t, x], [x, t]]
    q = ec.linalg.det(a)
    exact = (1 if diagonal else -1) * float(F(sigma) ** 2)
    assert q.value == t * t
    assert q.bias == pytest.approx(exact, rel=1e-14, abs=0.0)
    parts = ec.contributions(q, kind="bias", by="source")
    assert sum(parts.values()) == pytest.approx(exact, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("order", [1, 2])
def test_det_bias_of_the_matrix_far_below_its_entries(order):
    """det(diag(2^1000 ± σ with bias β, 3)) = 3·(2^1000 ± σ): the bias A[a] (2^-80) is 2^-1080 times the entry."""
    m = ec.Model(order=order)
    sigma, beta = 1.1 * 2.0**-70, 1.3 * 2.0**-80
    x = m.input(2.0**1000, std=sigma, bias=beta if order == 2 else None)
    q = ec.linalg.det([[x, 0.0], [0.0, 3.0]])
    _check(q, 3 * sigma, 3 * beta if order == 2 else None)


@pytest.mark.parametrize("order", [1, 2])
def test_solve_right_hand_side_far_below_its_row(order):
    """A row of a in units 2^1000 and a right-hand side 2^-70 in that row: the right-hand side scaled by the row
    is subnormal. Exact solution [−v/E, v/E, 0] with E = 2^-20."""
    a = np.array([[2.0**1000, 2.0**1000, 0.0], [0.0, 2.0**-20, 2.0**1000], [0.0, 0.0, 2.0**1000]])
    v = 1.1 * 2.0**-70
    m = ec.Model(order=order, bias_breakdown=order == 2)
    b = m.input_array([0.0, v, 0.0], std=[0.0, v, 0.0], bias=[0.0, v, 0.0] if order == 2 else None)
    q = ec.linalg.solve(a, b)
    e = float(F(v) / F(2.0**-20))
    np.testing.assert_allclose(q.values, [-e, e, 0.0], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(q.std, [e, e, 0.0], rtol=1e-14, atol=0.0)
    if order == 2:
        np.testing.assert_allclose(q.bias, [-e, e, 0.0], rtol=1e-14, atol=0.0)
        parts = ec.contributions(q, kind="bias", by="group")
        np.testing.assert_allclose(sum(parts.values()), [-e, e, 0.0], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("order", [1, 2])
def test_solve_sharp_of_the_matrix_far_below_its_row(order):
    """The same matrix with the error on a₁₁ = E ± s and an exact right-hand side: a♯ x, scaled by its row, is
    subnormal. x₁ = v/E, x₁♯ = −s v/E², A[x₁] = s² v/E³ (the curvature of v/E), x₀ = −x₁."""
    H, E, s, v = 2.0**1000, 2.0**-20, 2.0**-30, 1.1 * 2.0**-70
    m = ec.Model(order=order)
    a11 = m.input(E, std=s, bias=0.0 if order == 2 else None)
    q = ec.linalg.solve([[H, H, 0.0], [0.0, a11, H], [0.0, 0.0, H]], np.array([0.0, v, 0.0]))
    x1, d1, b1 = (float(F(v) / F(E)), float(F(s) * F(v) / F(E) ** 2), float(F(s) ** 2 * F(v) / F(E) ** 3))
    np.testing.assert_allclose(q.values, [-x1, x1, 0.0], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(q.std, [d1, d1, 0.0], rtol=1e-14, atol=0.0)
    if order == 2:
        np.testing.assert_allclose(q.bias, [-b1, b1, 0.0], rtol=1e-14, atol=0.0)


# --- wrap and readings --------------------------------------------------------------------------------------------------
def test_wrap_squared_sharp_underflows():
    """F(x) = 2^599 x² given with its derivatives, at x = 1 ± 2^-540: A = ½ 2^600 σ² = 2^-481."""
    m = ec.Model(order=2, bias_breakdown=True)
    F2 = ec.wrap(lambda x: 2.0**599 * x * x, gradient=lambda x: [2.0**600 * x], hessian=lambda x: [[2.0**600]])
    q = F2(m.input(1.0, std=2.0**-540, name="x"))
    assert q.bias == 2.0**-481
    assert sum(ec.contributions(q, kind="bias").values()) == 2.0**-481


def test_summary_variance_when_gamma_underflows():
    q = ec.Model(order=2).input(1.0, std=2.0**-540)
    s = q.summary(scale=2.0**200)
    assert s.variance == 2.0**-880
    assert s.std == 2.0**-440


def test_summary_variance_when_gamma_overflows():
    q = ec.Model(order=2).input(1.0, std=2.0**540)
    s = q.summary(scale=2.0**-200)
    assert s.variance == 2.0**880


def test_correlation_of_tiny_errors():
    m = ec.Model(order=1)
    x, y = m.input(1.0, std=2.0**-540), m.input(2.0, std=2.0**-540)
    R = ec.correlation_matrix([x, x + y, y])
    np.testing.assert_allclose(R, [[1, 2**-0.5, 0], [2**-0.5, 1, 2**-0.5], [0, 2**-0.5, 1]], rtol=1e-15, atol=1e-16)


# --- cancellation, several scales in one sharp, derivatives that underflow to zero ---------------------------------------
@pytest.mark.parametrize("dense", [False, True])
def test_bias_cancellation_between_extended_terms(dense):
    """x / y with x = y = 2^-600, A[x] = A[y] = 2^600, σ[y] = 2^-600: A = 2^1200 − 2^1200 + 1 = 1 (exact)."""
    m = ec.Model(order=2)
    make = m.input_array if dense else m.input
    t, b = 2.0**-600, 2.0**600
    x = make([t] if dense else t, std=0.0, bias=b)
    y = make([t] if dense else t, std=t, bias=b)
    q = x / y
    q = q[0] if dense else q
    assert q.std == 1.0
    assert q.bias == 1.0


@pytest.mark.parametrize("bb", [False, True])
def test_extended_form_with_opposite_scales(bb):
    """Γ[x, y] = 2^1000 2^-400 + 2^-400 2^1000 = 2^601, times f_xy = 2^-1070: A = 2^-469."""
    m = ec.Model(order=2, bias_breakdown=bb)
    u, v = m.input(0.0, std=1.0, name="u"), m.input(0.0, std=1.0, name="v")
    x, y = u * 2.0**1000 + v * 2.0**-400, u * 2.0**-400 + v * 2.0**1000
    h = 2.0**-1070
    f = ec.wrap(lambda x, y: x + y + h * x * y, gradient=lambda x, y: [1 + h * y, 1 + h * x],
                hessian=lambda x, y: [[0, h], [h, 0]])
    q = f(x, y)
    assert q.bias == 2.0**-469
    if bb:
        assert sum(ec.contributions(q, kind="bias", by="source").values()) == 2.0**-469


@pytest.mark.parametrize("bb", [False, True])
def test_det_slice_with_two_scales(bb):
    """det [[1 + t, 2^600 t], [2^-600 t, 1]] = 1 + t − t² at t = 0 ± 1: value 1, std 1, bias −1."""
    m = ec.Model(order=2, bias_breakdown=bb)
    t = m.input(0.0, std=1.0, name="t")
    q = ec.linalg.det([[1 + t, 2.0**600 * t], [2.0**-600 * t, 1.0]])
    assert (q.value, q.std, q.bias) == (1.0, 1.0, -1.0)
    if bb:
        assert ec.contributions(q, kind="bias", by="source") == {"t": -1.0}


def test_det_slice_with_two_scales_paired_hessian():
    g, H = ec.sensitivities(lambda t: ec.linalg.det([[1 + t, 2.0**600 * t], [2.0**-600 * t, 1.0]]), at=[0.0],
                            hessian=True)
    assert g[0] == 1.0
    assert H[0, 0] == -2.0


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("bb", [False, True])
def test_power_second_derivative_underflows_to_zero(dense, bb):
    """x ** y at x = 2^300 ± 2^300, y = −2 exact: f_xx = 6·2^-1200 underflows in the plain formula; A = 3·2^-600."""
    m = ec.Model(order=2, bias_breakdown=bb)
    make = m.input_array if dense else m.input
    x = make([2.0**300] if dense else 2.0**300, std=2.0**300, bias=0.0, name="x")
    y = make([-2.0] if dense else -2.0, std=0.0, bias=0.0, name="y")
    q = x**y
    q = q[0] if dense else q
    assert q.std == 2.0**-599
    assert q.bias == 3.0 * 2.0**-600


@pytest.mark.parametrize("dense", [False, True])
def test_power_of_ordinary_quantities_unchanged(dense):
    """x ** y at x = 5, y = 300 (σ = A = 1/8): every intermediate is normal; the results of the plain formulas."""
    m = ec.Model(order=2, bias_breakdown=True)
    make = m.input_array if dense else m.input
    x = make([5.0] if dense else 5.0, std=0.125, bias=0.125, name="x")
    y = make([300.0] if dense else 300.0, std=0.125, bias=0.125, name="y")
    q = x**y
    q = q[0] if dense else q
    assert _as_before(q.std, "0x1.66808bf54215cp+699")      # the results of 0.1.3
    assert _as_before(q.bias, "0x1.ab17e17307213p+701")


def test_wrap_cross_term_underflows_to_zero():
    """F = x + y + 2^-1000 x y with x = 2^-100 t, y = 2^1000 t: the cross term 2 h x♯ is 0 in floating point, its
    product with y♯ is 2^-100. The split by source agrees with A."""
    m = ec.Model(order=2, bias_breakdown=True)
    t = m.input(0.0, std=1.0, name="t")
    h = 2.0**-1000
    f = ec.wrap(lambda x, y: x + y + h * x * y, gradient=lambda x, y: [1 + h * y, 1 + h * x],
                hessian=lambda x, y: [[0, h], [h, 0]])
    q = f(t * 2.0**-100, t * 2.0**1000)
    assert q.bias == 2.0**-100
    assert ec.contributions(q, kind="bias", by="source") == {"t": 2.0**-100}


def test_solve_column_with_two_scales():
    """A = [[H, H, 0], [0, E, H], [0, 0, H]], b = [H t, 2^-100 t, 0]: x₂ = 2^-80 t (value, std and bias 2^-80), although
    the scaled right-hand side 2^-1100 t of that row is subnormal next to the first entry of its column."""
    m = ec.Model(order=2, bias_breakdown=True)
    t = m.input(1.0, std=1.0, bias=1.0, name="t")
    H, E = 2.0**1000, 2.0**-20
    q = ec.linalg.solve([[H, H, 0.0], [0.0, E, H], [0.0, 0.0, H]], ec.array([H * t, 2.0**-100 * t, 0.0]))
    assert (q[1].value, q[1].std, q[1].bias) == (2.0**-80, 2.0**-80, 2.0**-80)


def test_normal_sum_of_subnormal_squares():
    """q = 1 + Σ u_i, 4096 sources of std 1.04·2^-517: each square is subnormal, Γ is normal (exact rational oracle)."""
    n, s = 4096, 1.04 * 2.0**-517
    exact = float(n * F(s) ** 2)
    for bb in (False, True):
        m = ec.Model(order=2, bias_breakdown=bb)
        q = 1.0 + sum(m.input(0.0, std=s, bias=0.0) for _ in range(n))
        assert ec.covariance_matrix([q])[0, 0] == exact
        assert q.summary(scale=2.0**900).variance == float(n * F(s) ** 2 * F(2.0**900))
        assert (q**2).bias == exact
        assert (ec.array([q]) ** 2)[0].bias == exact
        assert q.gamma == exact
        assert ec.gamma(q) == exact
        assert ec.array([q]).gamma[0] == exact


def test_dense_breakdown_when_only_a_squared_sharp_underflows():
    """exp(a + b), a = 100 ± 1, b = 0 ± 2^-540 (dense): Γ is normal and trusted, but (b♯)² underflows; the curvature of
    source b is ½ e^100 2^-1080, a normal number, and the split by source agrees with the scalar engine."""
    m = ec.Model(order=2, bias_breakdown=True)
    a = m.input_array([100.0], std=1.0, name="a")
    b = m.input_array([0.0], std=2.0**-540, name="b")
    q = np.exp(a + b)[0]
    with mp.workdps(60):
        kb = float(mp.exp(mp.mpf(100.0)) * mp.mpf(2) ** -1081)
    split = ec.contributions(q, kind="bias", by="source")
    assert split["b[0]"] == pytest.approx(kb, rel=REL, abs=0.0)
    m2 = ec.Model(order=2, bias_breakdown=True)
    qs = ec.exp(m2.input(100.0, std=1.0, name="a") + m2.input(0.0, std=2.0**-540, name="b"))
    scalar = ec.contributions(qs, kind="bias", by="source")
    assert (split["a[0]"], split["b[0]"]) == (scalar["a"], scalar["b"])


@pytest.mark.parametrize("bb", [False, True])
def test_det_slice_too_wide_for_one_scaling(bb):
    """det [[1 + 2^600 t, 0], [0, 1 + 2^-700 t]] = 1 + (2^600 + 2^-700) t + 2^-100 t², t = 0 ± 1: the sharp of the
    matrix spans 2^1300, so that no power of 2 keeps both entries and their squares in range (tr² and tr(PP) overflow
    in the plain formula, and cancel exactly); bias 2^-100."""
    m = ec.Model(order=2, bias_breakdown=bb)
    t = m.input(0.0, std=1.0, name="t")
    q = ec.linalg.det([[1 + 2.0**600 * t, 0.0], [0.0, 1 + 2.0**-700 * t]])
    assert (q.value, q.std, q.bias) == (1.0, 2.0**600, 2.0**-100)
    if bb:
        assert ec.contributions(q, kind="bias", by="source") == {"t": 2.0**-100}


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("bb", [False, True])
def test_extended_forms_round_alike(dense, bb):
    """(x + z) / x with x = 2^600 + t + u, z of bias 2^300 and no error: A = A[z]/x = 2^-300. The two forms Γ[x+z, x]
    and Γ[x, x] are equal and their terms cancel exactly; both are formed with extended exponents and must round alike."""
    m = ec.Model(order=2, bias_breakdown=bb)
    x = 2.0**600 + m.input(0.0, std=0.1 * 2.0**600, bias=0.0) + m.input(0.0, std=0.2 * 2.0**600, bias=0.0)
    z = m.input(0.0, std=0.0, bias=2.0**300)
    q = (ec.array([x + z]) / ec.array([x]))[0] if dense else (x + z) / x
    assert q.bias == 2.0**-300


def test_wrap_terms_cancelling_beyond_the_range():
    """F = x² − y² + z at (t, t, z), σ(t) = 2^600, A[z] = 1: the two curvature terms ±2^1200 cancel; A = 1."""
    m = ec.Model(order=2)
    t = m.input(0.0, std=2.0**600, bias=0.0)
    z = m.input(0.0, std=0.0, bias=1.0)
    f = ec.wrap(lambda x, y, z: x * x - y * y + z, gradient=lambda x, y, z: [2 * x, -2 * y, 1.0],
                hessian=lambda x, y, z: [[2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 0.0]])
    assert f(t, t, z).bias == 1.0


@pytest.mark.parametrize("order", [1, 2])
def test_power_with_an_exact_zero_cross_derivative_unchanged(order):
    """x ** y at y = −1/log x: f_xy = (f/x)(1 + y log x) is an exact 0 of the formula, not an underflow; the plain
    formulas are kept (the results of 0.1.3, bit for bit)."""
    m = ec.Model(order=order)
    x = m.input(1.5, std=0.125, bias=0.125 if order == 2 else None)
    y = m.input(float.fromhex("-0x1.3bafd4f4758c3p+1"), std=0.375, bias=0.125 if order == 2 else None)
    q = x**y
    assert _as_before(q.std, "0x1.813af1fcedfd5p-4")


@pytest.mark.parametrize("order", [1, 2])
def test_summary_at_scale_minus_zero(order):
    q = ec.Model(order=order).input(1.0, std=0.125, bias=0.0 if order == 2 else None)
    assert q.summary(scale=-0.0).variance.hex() == "-0x0.0p+0"


@pytest.mark.parametrize("n", [1, 3, 5])
def test_solve_terms_cancelling_beyond_the_range(n):
    """diag(a, 1, …) x = (b, 0, …) with a = 2^-600 ± 1 of bias 2^600, b = 2^-600 of bias 2^100: the terms of A[x₀] are
    2^700 − 2^1200 + 2^1200 (exact); they are summed exactly before the solve. A[x₀] = 2^700."""
    m = ec.Model(order=2)
    a = m.input(2.0**-600, std=1.0, bias=2.0**600)
    b = m.input(2.0**-600, std=0.0, bias=2.0**100)
    A = [[a if i == j == 0 else float(i == j) for j in range(n)] for i in range(n)]
    q = ec.linalg.solve(A, ec.array([b] + [0.0] * (n - 1)))[0]
    assert q.bias == 2.0**700


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize("bb", [False, True])
def test_det_curvature_of_a_slice_out_of_range(n, bb):
    """det diag(1 + 2^600 t, 1 + 2^400 t, 1, …) at t = 0 ± 1: A = 2^1000, from ½(tr² − tr(PP)), whose terms cancel."""
    m = ec.Model(order=2, bias_breakdown=bb)
    t = m.input(0.0, std=1.0, bias=0.0, name="t")
    A = [[1.0 + (2.0**600 if i == 0 else 2.0**400 if i == 1 else 0.0) * t if i == j else 0.0 for j in range(n)]
         for i in range(n)]
    q = ec.linalg.det(A)
    assert q.bias == pytest.approx(2.0**1000, rel=REL, abs=0.0)       # through the inverse of S, as computed
    if bb:
        assert ec.contributions(q, kind="bias", by="source")["t"] == pytest.approx(2.0**1000, rel=REL, abs=0.0)


def test_det_curvature_of_a_slice_out_of_range_paired_hessian():
    def f(t):
        return ec.linalg.det([[1 + 2.0**600 * t, 0.0, 0.0], [0.0, 1 + 2.0**400 * t, 0.0], [0.0, 0.0, 1.0]])

    g, H = ec.sensitivities(f, at=[0.0], hessian=True)
    assert H[0, 0] == pytest.approx(2.0**1001, rel=REL, abs=0.0)


@pytest.mark.parametrize("quantity", [False, True])
def test_solve_column_above_2_1000_small_component(quantity):
    """a = [[1, 2^-200, 0], [0, 1, 0], [0, 0, 1]], b = (0, 2^100, 2^1020): x₀ = −2^-100 (as in 0.1.3). The column is
    shifted only as far as needed: a shift by 2^-1020 made x₀ = −2^-1120 underflow to 0."""
    m = ec.Model(order=2)
    a = np.array([[1.0, 2.0**-200, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    b = np.array([0.0, 2.0**100, 2.0**1020])
    if quantity:
        b = m.input_array(b, std=0.0, bias=0.0)
    else:
        a = m.input_array(a, std=np.where(a == 1.0, 2.0**-60, 0.0), bias=0.0)
    q = ec.linalg.solve(a, b)
    assert q.values[0] == -(2.0**-100)


@pytest.mark.parametrize("shapes", [((2, 1), (1, 3)), ((2, 3), (3,)), ((4,), (1,))])
def test_gamma_of_two_broadcast_arrays_normal_sum_of_subnormal_products(shapes):
    """Γ[a, b] for arrays of different shapes that broadcast, whose entries are normal sums of products that underflowed
    one by one: recomputed exactly, entry by entry of the broadcast shape."""
    n, s = 4096, 1.04 * 2.0**-517
    m = ec.Model(order=2)
    q = 1.0 + sum(m.input(0.0, std=s) for _ in range(n))

    def filled(shape):
        return ec.array(_nested(shape, q))

    g = ec.gamma(filled(shapes[0]), filled(shapes[1]))
    assert np.shape(g) == np.broadcast_shapes(*shapes)
    assert np.all(np.asarray(g) == float(n * F(s) ** 2))


def _nested(shape, q):
    return q if not shape else [_nested(shape[1:], q) for _ in range(shape[0])]


def test_gamma_of_two_arrays_normal_sum_of_subnormal_products():
    n, s = 4096, 1.04 * 2.0**-517
    m = ec.Model(order=2)
    a = ec.array([1.0 + sum(m.input(0.0, std=s) for _ in range(n))])
    assert ec.gamma(a, a)[0] == float(n * F(s) ** 2)



# linalg.solve with quantities: a component swamped by other rows after the equilibration (cases from a sweep against
# exact rationals; in 0.1.3 as well): the value and the standard deviation.
_SWAMPED = {
    "x0_lost": ([["-0x1p+0", "0x0p+0", "0x0p+0", "0x1p+900"], ["-0x1p-200", "0x1p+600", "0x0p+0", "0x0p+0"],
                 ["0x0p+0", "0x0p+0", "-0x1p-600", "0x0p+0"], ["0x0p+0", "0x0p+0", "0x0p+0", "0x1p+0"]],
                ["0x1p+1020", "-0x1p+900", "0x0p+0", "0x1p-1020"], ["0x0p+0", "0x1p-200", "0x0p+0", "0x0p+0"]),
    "x0_x3_wrong": ([["0x1p+0", "0x1p+1020", "0x0p+0", "0x0p+0"], ["0x0p+0", "-0x1p+1000", "0x0p+0", "0x0p+0"],
                     ["0x0p+0", "0x0p+0", "0x1p+600", "0x0p+0"], ["-0x1p+200", "-0x1p-600", "0x1p+0", "0x1p-600"]],
                    ["0x1p-600", "0x1p+0", "-0x1p+900", "0x0p+0"], ["0x1p+0", "0x1p-60", "0x0p+0", "0x0p+0"]),
    "small_x1": ([["-0x1p+0", "0x0p+0"], ["-0x1p-200", "0x1p+1000"]], ["0x1p+600", "-0x1p+0"], ["0x1p+60", "0x1p+600"]),
    "std": ([["-0x1p+0", "-0x1p+1010", "0x1p-900"], ["0x0p+0", "0x1p+600", "0x0p+0"], ["0x0p+0", "0x0p+0", "0x1p+0"]],
            ["-0x1p+1000", "0x0p+0", "-0x1p-1020"], ["0x1p-900", "0x0p+0", "0x1p+1010"]),
    "std_small": ([["-0x1p+1000", "0x0p+0", "0x0p+0"], ["0x0p+0", "-0x1p+1000", "0x0p+0"],
                   ["-0x1p+60", "-0x1p+1000", "0x1p+0"]], ["0x1p+1020", "0x0p+0", "-0x1p-600"],
                  ["0x1p+600", "0x1p-600", "0x0p+0"]),
    "sign": ([["0x1p-1000", "0x0p+0", "-0x1p-60", "-0x1p+60"], ["0x1p-600", "0x1p-600", "0x0p+0", "0x0p+0"],
              ["0x1p+600", "0x1p+1020", "0x1p+0", "0x1p-200"], ["-0x1p+1020", "0x0p+0", "-0x1p+0", "0x1p+0"]],
             ["-0x1p+1000", "0x0p+0", "0x0.0000000004p-1022", "0x1.8p+199"], ["0x0p+0", "0x0p+0", "0x1p+600", "0x1p-900"]),
}


def _exact_inverse(a):
    n = len(a)
    M = [[F(a[i][j]) for j in range(n)] + [F(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [v / M[c][c] for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                M[r] = [vr - M[r][c] * vc for vr, vc in zip(M[r], M[c])]
    return [row[n:] for row in M]


def _exact_sqrt(s2):
    e = (s2.numerator.bit_length() - s2.denominator.bit_length()) // 2 * 2
    return math.ldexp(math.sqrt(float(s2 / F(2) ** e)), e // 2) if s2 else 0.0


@pytest.mark.parametrize("case", sorted(_SWAMPED))
@pytest.mark.parametrize("order", [1, 2])
def test_solve_component_swamped_after_equilibration(case, order):
    a, b, sd = ([[float.fromhex(v) for v in r] for r in _SWAMPED[case][0]],
                [float.fromhex(v) for v in _SWAMPED[case][1]], [float.fromhex(v) for v in _SWAMPED[case][2]])
    n = len(a)
    ai = _exact_inverse(a)
    x = [float(sum((ai[i][j] * F(b[j]) for j in range(n)), F(0))) for i in range(n)]
    s = [_exact_sqrt(sum(((ai[i][j] * F(sd[j])) ** 2 for j in range(n)), F(0))) for i in range(n)]
    m = ec.Model(order=order)
    bq = m.input_array(np.array(b), std=np.array(sd), bias=0.0 if order == 2 else None)
    q = ec.linalg.solve(np.array(a), bq)
    for i in range(n):
        assert q.values[i] == pytest.approx(x[i], rel=REL, abs=0.0)
        if s[i] >= 2.0**-1022:
            assert q.std[i] == pytest.approx(s[i], rel=REL, abs=0.0)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("y0, qq, num", [
    (2.0**28 + 1, "0x1.78b563861ff4dp+47", "0x1.78b563861ff4cp+47"),
    (2.0**24, "0x1.e0fabe16a444ep+40", "0x1.e0fabe16a444fp+40"),
    (-(2.0**26), "0x1.48b5e441bdb9ap+45", "0x1.48b5e441bdb9bp+45"),
])
def test_large_exponents_near_one_unchanged(dense, y0, qq, num):
    """x ** y and x ** p with x = 1 − 2^-28 and |y| up to 2^28: every intermediate of the plain formulas is normal, so
    they are kept (the biases of 0.1.3, bit for bit). A bound |y| ≤ 2^20 sent them to the extended formulas."""
    m = ec.Model(order=2)
    x = m.input(1.0 - 2.0**-28, std=0.125, bias=0.0)
    y = m.input(y0, std=0.25, bias=0.0)
    if dense:
        a, b = ec.array([x]), ec.array([y])
        assert _as_before((a**b)[0].bias, qq)
        assert _as_before((a**y0)[0].bias, num)
    else:
        assert _as_before((x**y).bias, qq)
        assert _as_before((x**y0).bias, num)


def test_solve_band_shift_keeps_a_component_near_the_subnormals():
    """A band of a right-hand side beyond 2^1000 is shifted only as far as needed: a component of the solution just
    below the normal range on the way (x₀ = −1.1·2^-1022) is not sent through the subnormals and back."""
    m = ec.Model(order=2)
    a = np.eye(3)
    a[0, 1] = 2.0**-1050
    b = m.input_array([0.0, 1.1 * 2.0**28, 2.0**1023], std=0.0, bias=0.0)
    q = ec.linalg.solve(a, b)
    assert q.values[0] == float(-F(a[0, 1]) * F(b.values[1]))


def test_correlation_cross_term_below_the_range():
    """A covariance whose products of sharps underflow, between errors of normal size: the correlation is normal."""
    m = ec.Model(order=1)
    t, u, v = [m.input(0.0, std=1.0) for _ in range(3)]
    x = 2.0**-470 * u + 2.0**-600 * t
    y = 2.0**-470 * v + 2.0**-600 * t
    exact = F(2) ** -1200 / (F(2) ** -940 + F(2) ** -1200)
    assert ec.correlation_matrix([x, y])[0, 1] == float(exact)


@pytest.mark.parametrize("quantity_b", [False, True])
def test_solve_curvature_from_a_solution_below_the_range(quantity_b):
    """x = b/a = 2^-1600 is not representable, but its curvature b·std(a)²/a³ = 2^-800 is: the solution enters the
    sharp and the curvature with its exponent."""
    m = ec.Model(order=2)
    a = m.input(2.0**600, std=2.0**1000, bias=0.0)
    b = m.input_array([2.0**-1000], std=0.0, bias=0.0) if quantity_b else [2.0**-1000]
    q = ec.linalg.solve([[a]], b)[0]
    assert q.bias == 2.0**-800


@pytest.mark.parametrize("kind", ["bias", "curvature"])
def test_wrap_bias_or_curvature_terms_cancelling_beyond_the_range(kind):
    """Terms g_i A[x_i], or ½ H_ij Γ[x_i, x_j], that overflow and cancel: summed with their exponents (the bias is 1),
    never a ValueError from the float sum."""
    m = ec.Model(order=2)
    big = kind == "bias"
    x = m.input(0.0, std=2.0**400, bias=2.0**600 if big else 0.0)
    y = m.input(0.0, std=2.0**400, bias=2.0**600 if big else 0.0)
    z = m.input(0.0, std=0.0, bias=1.0)
    g = [2.0**600, -(2.0**600), 1.0] if big else [0.0, 0.0, 1.0]
    h = 0.0 if big else 2.0**600
    fn = ec.wrap(lambda x, y, z: 0.0, gradient=lambda *a: g,
                 hessian=lambda *a: [[h, 0.0, 0.0], [0.0, -h, 0.0], [0.0, 0.0, 0.0]], check=False)
    assert fn(x, y, z).bias == 1.0


def test_dense_cancellation_without_floating_point_warning():
    """The dense bias 2^1200 − 2^1200 + 1, formed with extended exponents, raises no NumPy warning on the way (and
    runs under np.errstate(all='raise'))."""
    m = ec.Model(order=2)
    x = m.input_array([2.0**-600], std=0.0, bias=2.0**600)
    y = m.input_array([2.0**-600], std=2.0**-600, bias=2.0**600)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            q = x / y
    assert q[0].bias == 1.0


def test_solve_row_spanning_more_than_the_range():
    """A row of a whose entries span more than the floating-point range (−2^-600 next to −2^1020): its equilibrated
    entry underflows, the factorisation is no longer that of a, and the refinement corrects with the exact inverse
    (x₁ = 2^-209, not 2^-210)."""
    a = np.array([[-(2.0**-600), -(2.0**-1020), 0.0, -(2.0**1020)],
                  [0.0, 1.0, 0.0, 2.0**1010],
                  [0.0, -(2.0**60), 1.0, 0.0],
                  [-(2.0**600), -(2.0**-600), 0.0, 1.0]])
    b = np.array([2.0**-200, 0.0, 2.0**60, -(2.0**1000)])
    m = ec.Model(order=1)
    q = ec.linalg.solve(a, m.input_array(b, std=0.0))
    exact = _exact_inverse(a)
    xs = [sum((exact[i][j] * F(b[j]) for j in range(4)), F(0)) for i in range(4)]
    for i in range(4):
        e = float(xs[i])
        if e == 0.0 or abs(e) >= 2.0**-1022:
            assert q.values[i] == e


@pytest.mark.parametrize("quantity_y", [False, True])
def test_power_value_below_the_range_curvature_normal(quantity_y):
    """x = 1 − 2^-53, y = 3·2^61: x^y = e^-768 underflows to 0, but the curvature ½ f_xx std² ≈ 6.6e-303 is a normal
    number (0.1.3 returned a bias 0). The digits of the power cannot be kept by the extended method: refused."""
    x0, y0, sx = 1.0 - 2.0**-53, 3.0 * 2.0**61, 2.0**-10
    m = ec.Model(order=2)
    x = m.input(x0, std=sx, bias=0.0)
    X, Y = mp.mpf(x0), mp.mpf(y0)
    exact = float(Y * (Y - 1) * X ** (Y - 2) * mp.mpf(sx) ** 2 / 2)
    try:
        q = x ** m.input(y0, std=0.0, bias=0.0) if quantity_y else x**y0
    except ec.NonFiniteError:
        return
    assert abs(q.bias - exact) <= REL * exact


@pytest.mark.parametrize("n", [4, 9])
def test_solve_row_spanning_more_than_the_range_embedded(n):
    """The same system embedded in an identity of order n: up to order 8 the refinement corrects with the exact
    inverse; above, with the factorisation of the equilibrated matrix, which does not contract here: refused by name,
    never x₁ = 2^-210."""
    a = np.eye(n)
    a[:4, :4] = [[-(2.0**-600), -(2.0**-1020), 0.0, -(2.0**1020)],
                 [0.0, 1.0, 0.0, 2.0**1010],
                 [0.0, -(2.0**60), 1.0, 0.0],
                 [-(2.0**600), -(2.0**-600), 0.0, 1.0]]
    b = np.ones(n)
    b[:4] = [2.0**-200, 0.0, 2.0**60, -(2.0**1000)]
    m = ec.Model(order=1)
    try:
        q = ec.linalg.solve(a, m.input_array(b, std=0.0))
    except ec.NonFiniteError:
        assert n > 8
        return
    assert q.values[1] == 2.0**-209


def test_refinement_residual_products_are_exact():
    """The residual of the refinement multiplies mantissas of a and of the solution: each is split into two halves of
    at most 26 bits (hi + lo = m exactly), whose four products are exact, so the residual is exact (a plain product
    of two mantissas is rounded: a = x = 1.1, b = fl(a x) gave a residual 0)."""
    from errorcalculus.linalg import _split26
    rng = np.random.default_rng(20261204)
    m = np.frexp(rng.uniform(-1e3, 1e3, 4000))[0]
    w = np.frexp(rng.uniform(-1e3, 1e3, 4000))[0]
    hm, lm = _split26(m)
    hw, lw = _split26(w)
    assert np.array_equal(hm + lm, m) and np.array_equal(hw + lw, w)
    for i in range(0, 4000, 97):
        exact = F(float(m[i])) * F(float(w[i]))
        parts = [float(u[i]) * float(v[i]) for u in (hm, lm) for v in (hw, lw)]
        for (u, v), q in zip([(u, v) for u in (hm, lm) for v in (hw, lw)], parts):
            assert F(q) == F(float(u[i])) * F(float(v[i]))
        assert sum((F(q) for q in parts), F(0)) == exact


@pytest.mark.parametrize("order", [1, 2])
def test_summary_std_of_an_overflowing_norm(order):
    """σ = 2·2^1023 overflows, but at scale 2^-1074 the variance 2^974 and the standard deviation 2^487 are normal."""
    m = ec.Model(order=order)
    q = sum(m.input(0.0, std=2.0**1023, bias=0.0 if order == 2 else None) for _ in range(4))
    s = q.summary(scale=2.0**-1074)
    assert s.variance == 2.0**974 and s.std == 2.0**487


def test_det_trace_product_below_the_range():
    """det [[2^500, 2^-100], [z, 2^500]] = 2^1000 − 2^-100 z: the products (S⁻¹)_ji (D₁ a♯ D₂)_ij of the trace
    underflow (−2^-599 times 2^-501) although both factors are normal."""
    m = ec.Model(order=2, bias_breakdown=True)
    z = m.input(0.0, std=1.0, bias=1.0)
    d = ec.linalg.det([[2.0**500, 2.0**-100], [z, 2.0**500]])
    assert d.std == 2.0**-100 and d.bias == -(2.0**-100)


def test_correlation_and_cov_of_sums_of_underflowed_products():
    """4096 common sources of σ = (1 + 2^-42)·2^-517 and one own source of σ = 1 on each of two quantities: the
    covariance 4096·σ² is a normal sum of products that underflow one by one."""
    m = ec.Model(order=1)
    sig = (1.0 + 2.0**-42) * 2.0**-517
    common = [m.input(0.0, std=sig) for _ in range(4096)]
    tot = sum(common)
    x = tot + m.input(0.0, std=1.0)
    y = tot + m.input(0.0, std=1.0)
    cov = F(4096) * F(sig) ** 2
    exact = float(cov / (1 + cov))
    assert ec.correlation_matrix([x, y])[0, 1] == exact
    assert ec.array([x, y]).cov()[0, 1] == float(cov)


@pytest.mark.parametrize("dense", [False, True])
def test_power_value_near_the_top_unchanged(dense):
    """x = 1.25·2^55, x ** 17.1 ≈ 2^946: every intermediate is normal, the plain formulas are kept (0.1.3's bias,
    ½ p(p − 1) x^(p−2) σ², from the platform's pow: its last bit differs between C libraries)."""
    m = ec.Model(order=2)
    x = m.input(1.25 * 2.0**55, std=2.0**-60, bias=0.0)
    q = (ec.array([x]) ** 17.1)[0] if dense else x**17.1
    p = 17.1
    assert q.bias == float(0.5 * (p * (p - 1.0) * np.power(1.25 * 2.0**55, p - 2.0)) * 2.0**-120)


def test_solve_keeps_the_sign_of_zero():
    m = ec.Model(order=2)
    q = ec.linalg.solve([[1.0]], m.input_array([-0.0], std=0.0, bias=0.0))[0]
    assert math.copysign(1.0, q.value) == -1.0


@pytest.mark.parametrize("dense", [False, True])
def test_number_to_a_power_near_the_top_unchanged(dense):
    """2 ** y at y = 950.3 (value 2^950): every intermediate is normal, the results of 0.1.3, bit for bit: f, f ln 2 σ
    and f ln 2 A + ½ f ln²2 σ², from the platform's pow (its last bit differs between C libraries)."""
    m = ec.Model(order=2)
    y = m.input(950.3, std=2.0**-30, bias=2.0**-40)
    q = (2.0 ** ec.array([y]))[0] if dense else 2.0**y
    f = float(np.power(2.0, 950.3))
    lb = math.log(2.0)
    f1, f2 = f * lb, f * lb * lb
    assert (q.value, q.std, q.bias) == (f, f1 * 2.0**-30, f1 * 2.0**-40 + 0.5 * f2 * 2.0**-60)


@pytest.mark.parametrize("breakdown", [False, True])
def test_solve_refinement_denominator_after_cancellation(breakdown):
    """The bias right-hand side cancels ([2^600, −1] formed from terms of 2^1000): the denominator of the backward
    error is |the right-hand side as formed| + |a||x|, not the sum of the absolute values of its terms."""
    m = ec.Model(order=2, bias_breakdown=breakdown)
    a = m.input_array(np.array([[-1.0, 0.0], [-(2.0**-200), 2.0**1000]]), std=0.0,
                      bias=np.array([[2.0**1000, -(2.0**600)], [2.0**1000, 1.0]]))
    b = m.input_array(np.array([-1.0, 2.0**1000]), std=0.0, bias=np.array([2.0**1000, 2.0**1000]))
    q = ec.linalg.solve(a, b)
    assert [float(v) for v in q.bias] == [-(2.0**600), -(2.0**-600)]


@pytest.mark.parametrize("breakdown", [False, True])
def test_det_bias_slice_with_products_below_the_range(breakdown):
    """det [[2^500, 2^-400 + 2^1000 z], [z, 2^500]] = 2^1000 − 2^-400 z − 2^1000 z²: bias −2^-400 (the bias slice spans
    2^499 to 2^-501; centring it does not bring the product −2^-899·2^-501 of the trace back)."""
    m = ec.Model(order=2, bias_breakdown=breakdown)
    z = m.input(0.0, std=0.0, bias=1.0)
    d = ec.linalg.det([[2.0**500, 2.0**-400 + 2.0**1000 * z], [z, 2.0**500]])
    assert d.bias == -(2.0**-400)


def test_det_curvature_products_below_the_range():
    """det [[2^300, 2^100, 0], [0, 2^300, z], [z, 0, 2^300]] = 2^900 + 2^100 z²: bias 2^-200 at σ = 2^-150, from the
    products of tr(PP) (−2^-1100 each), without cancellation."""
    m = ec.Model(order=2)
    z = m.input(0.0, std=2.0**-150, bias=0.0)
    d = ec.linalg.det([[2.0**300, 2.0**100, 0.0], [0.0, 2.0**300, z], [z, 0.0, 2.0**300]])
    assert abs(d.bias / 2.0**-200 - 1.0) < 1e-15


@pytest.mark.parametrize("order", [1, 2])
def test_summary_std_from_a_subnormal_norm(order):
    """σ = √3·2^-1074 is rounded to 2^-1073 as a float, but at scale 2^1000 the standard deviation √3·2^-574 is normal."""
    m = ec.Model(order=order)
    q = sum(m.input(0.0, std=2.0**-1074, bias=0.0 if order == 2 else None) for _ in range(3))
    assert q.summary(scale=2.0**1000).std.hex() == "0x1.bb67ae8584caap-574"


@pytest.mark.parametrize("dense", [False, True])
def test_matmul_and_wrap_sums_of_underflowed_products(dense):
    """Σ of 4096 products s·s, s = (1 + 2^-42)·2^-517, each below the range, normal in total: sharp, bias and split of
    matmul, sharp of wrap."""
    n, s = 4096, (1.0 + 2.0**-42) * 2.0**-517
    expected = float(F(n) * F(s) ** 2)
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(0.0, std=s, bias=s, name="x")
    q = np.full(n, s) @ ec.array([x] * n)
    if dense:
        q = ec.array([q])[0]
    assert list(q.sharp.values())[0] == expected and q.bias == expected
    assert ec.contributions(q, kind="bias")["x:bias"] == expected
    m1 = ec.Model(order=1)
    y = m1.input(0.0, std=s)
    f = ec.wrap(lambda *xs: math.fsum(s * v for v in xs), gradient=lambda *xs: np.full(n, s), check=False)
    assert f(*([y] * n)).std == expected


def test_group_contribution_sum_of_underflowed_squares():
    """The variance contribution of a group: Σ c², each c² below the range, normal in total."""
    n, s = 512, (1.0 + 2.0**-52) * 2.0**-514     # s² = (1 + 2^-51)·2^-1028: its last bit is below 2^-1074
    m = ec.Model(order=1)
    xs = m.correlated(np.zeros(n), cov=np.eye(n), group="g")
    q = sum(xs) * s
    assert ec.contributions(q)["g"] == float(F(n) * F(s) ** 2)


@pytest.mark.parametrize("order", [1, 2])
def test_solve_right_hand_side_lost_when_formed(order):
    """a = [[2^-600 + 2^200 t, 2^-800 t], [0, 1]], b = [2^-600 + 2^200 t, 2^-400]: x₀ = 1 − 2^-600 t/(1 + 2^800 t), sharp
    −2^-600, bias 2^200. The right-hand side of the sharp, 2^799 − (2^799 + 2^-601) in the units of S, is 0 when
    formed in floating point: the check must not trust it."""
    m = ec.Model(order=order)
    t = m.input(0.0, std=1.0, **({"bias": 0.0} if order == 2 else {}))
    q = ec.linalg.solve([[2.0**-600 + 2.0**200 * t, 2.0**-800 * t], [0.0, 1.0]], [2.0**-600 + 2.0**200 * t, 2.0**-400])[0]
    assert q.std == 2.0**-600
    if order == 2:
        assert q.bias == 2.0**200


def test_gamma_via_bias_with_products_beyond_the_range():
    """f A[g] = −2^1200 and g A[f] = 2^1200 cancel: Γ[f, g] = 2^-1022 (0.1.3 refused the product by name)."""
    m = ec.Model(order=2)
    u = m.input_array(np.zeros(4), std=2.0**-512, bias=0.0).sum()
    f = u + m.input(2.0**600, std=0.0, bias=2.0**900)
    g = u + m.input(2.0**300, std=0.0, bias=-(2.0**600))
    assert ec.gamma_via_bias(f, g) == 2.0**-1022


@pytest.mark.parametrize("kind", ["beta", "kappa"])
def test_wrap_split_of_sums_of_underflowed_products(kind):
    """The split of the bias of wrap: Σ of 4096 products s·c below the range, normal in total."""
    n, s = 4096, (1.0 + 2.0**-42) * 2.0**-517
    expected = float(F(n) * F(s) ** 2)
    lin = ec.wrap(lambda *xs: math.fsum(s * v for v in xs), gradient=lambda *xs: np.full(n, s),
                  hessian=lambda *xs: np.zeros((n, n)), check=False)
    m = ec.Model(order=2, bias_breakdown=True)
    if kind == "beta":
        x = m.input(0.0, std=0.0, bias=s, name="x")
    else:
        z = m.input(0.0, std=1.0, bias=0.0, name="z")
        x = (z * z) * s
    c = ec.contributions(lin(*([x] * n)), kind="bias")
    assert list(c.values()) == [expected]


def test_solve_zero_right_hand_side_row_still_checked():
    """A row whose right-hand side is 0 is not accepted for that alone: its residual, −(S y)_1, is not small
    (a = [[2^1000, 0, 2^600], [−2^1010, 2^600, 0], [0, −2^-900, 2^-600]], b = [2^1010, 0, 1]: x₁ = 2^410 (2^10 − 2^200))."""
    a = np.array([[2.0**1000, 0.0, 2.0**600], [-(2.0**1010), 2.0**600, 0.0], [0.0, -(2.0**-900), 2.0**-600]])
    m = ec.Model(order=2)
    q = ec.linalg.solve(a, m.input_array(np.array([2.0**1010, 0.0, 1.0]), std=np.array([0.0, 2.0**200, 0.0]), bias=0.0))
    assert float(q.values[1]) == float(F(2) ** 410 * (F(2) ** 10 - F(2) ** 200))


@pytest.mark.parametrize("order", [1, 2])
def test_solve_ordinary_cancellation_of_the_right_hand_side_unchanged(order):
    """At ordinary scales the right-hand side is formed in floating point, as in 0.1.3 (a documented limitation: the
    exact sharp −2^-60 and bias 2^-20 come out 0); only an entry out of range triggers the exact check."""
    m = ec.Model(order=order)
    t = m.input(0.0, std=1.0, **({"bias": 0.0} if order == 2 else {}))
    q = ec.linalg.solve([[1.0 + 2.0**40 * t, 2.0**-40 * t], [0.0, 1.0]], [1.0 + 2.0**40 * t, 2.0**-20])[0]
    assert q.std == 0.0
    if order == 2:
        assert q.bias == 0.0


_FUZZ_A6 = [['0x1.0000000000000p-340', '0x1.0000000000000p-798', '0x1.0000000000000p+116', '0x0.0p+0', '0x1.0000000000000p-495', '-0x1.0000000000000p+701'], ['0x1.0000000000000p-37', '0x1.0000000000000p+832', '0x1.0000000000000p+373', '-0x1.0000000000000p+600', '-0x1.0000000000000p+534', '0x0.0p+0'], ['0x0.0p+0', '0x0.0p+0', '0x1.0000000000000p+441', '0x0.0p+0', '-0x1.0000000000000p+644', '0x0.0p+0'], ['0x0.0p+0', '-0x1.0000000000000p+310', '0x1.0000000000000p-15', '0x1.0000000000000p-587', '0x1.0000000000000p-814', '-0x1.0000000000000p-954'], ['0x0.0p+0', '0x1.0000000000000p+923', '0x0.0p+0', '0x1.0000000000000p+157', '0x1.0000000000000p+28', '0x0.0p+0'], ['-0x1.0000000000000p-679', '0x0.0p+0', '0x0.0p+0', '-0x1.0000000000000p-614', '0x0.0p+0', '0x1.0000000000000p-749']]
_FUZZ_B6 = [['-0x1.fbcaafdeb6fd0p+0', '0x1.0000000000000p-806', '0x1.0000000000000p-215', '0x1.0000000000000p-946'], ['0x1.7dbb5a00a9252p-3', '0x1.0000000000000p+37', '0x1.0000000000000p+837', '0x0.0p+0'], ['0x1.1aa8d940bb1b2p+0', '0x1.0000000000000p+518', '0x0.0p+0', '-0x1.0000000000000p-799'], ['-0x1.f09c46e705ec3p-6', '-0x1.0000000000000p+371', '0x0.0p+0', '0x1.0000000000000p-188'], ['0x1.8ddfd2d155c50p-1', '-0x1.0000000000000p+804', '0x1.0000000000000p+318', '0x0.0p+0'], ['0x1.10174904a2079p-11', '0x1.0000000000000p-921', '0x0.0p+0', '-0x1.0000000000000p-887']]


def test_solve_refinement_never_returns_an_unsettled_column():
    """6 × 6, entries from 2^-1000 to 2^1000 (a deterministic random draw): the refinement stopped on a column whose
    exact backward error was 1. Each column is now either refused by name or returned with a backward error ≤ 2^-30
    (against a as given, in exact rationals)."""
    from errorcalculus.linalg import _Equilibrated
    a = np.array([[float.fromhex(v) for v in r] for r in _FUZZ_A6])
    b = np.array([[float.fromhex(v) for v in r] for r in _FUZZ_B6])
    eq = _Equilibrated(a)
    try:
        xm, xe = eq.solve_terms(eq.plain(b), pairs=True)
    except ec.NonFiniteError:
        return
    n = len(a)
    for c in range(b.shape[1]):
        x = [F(float(xm[i, c])) * F(2) ** int(xe[i, c]) for i in range(n)]
        for i in range(n):
            t = [F(float(a[i, j])) * x[j] for j in range(n)]
            r = F(float(b[i, c])) - sum(t)
            d = abs(F(float(b[i, c]))) + sum(abs(v) for v in t)
            assert d == 0 or abs(r) <= d / 2**30


@pytest.mark.parametrize("e", [-1023, -1024, -1074])
def test_solve_hidden_right_hand_side_at_the_edge_of_the_range(e):
    """The product a_01 x_1 = 2^e just below the normal range (its mantissas multiplied, 1/4 ≤ m < 1): the check of the
    formation of the right-hand side takes the exponent of the entry itself (sharp −2^(e+600), bias 2^(e+1400))."""
    m = ec.Model(order=2)
    t = m.input(0.0, std=1.0, bias=0.0)
    q = ec.linalg.solve([[2.0**-600 + 2.0**200 * t, 2.0 ** (e + 400) * t], [0.0, 1.0]], [2.0**-600 + 2.0**200 * t, 2.0**-400])[0]
    assert q.std == 2.0 ** (e + 600) and q.bias == 2.0 ** (e + 1400)


def test_solve_refinement_goes_on_below_the_range_while_the_residual_is_large():
    """Sharp of x for b₀ with σ = 2^-900: exactly x₀ = x₂ = −2^-900/(1 + 2^200), below the range. The first exact
    correction, rounded entry by entry, leaves x₀ = 0; the second gives x₀ = x₂, whose floats do not move (both 0): it was
    dropped because the residual of the previous step had not halved, and the column, still wrong on its last row, was
    refused. 0.1.3 returned the standard deviations 0 (exact, rounded): so must this one, from settled pairs."""
    from errorcalculus.linalg import _Equilibrated
    a = np.array([[-1.0, 0.0, -(2.0**200)], [0.0, -1.0, 0.0], [-(2.0**-600), 1.0, 2.0**-600]])
    b = np.array([-(2.0**60), 1.5 * 2.0**199, 0.0])
    m = ec.Model(order=2)
    q = ec.linalg.solve(a, m.input_array(b, std=np.array([2.0**-900, 0.0, 0.0]), bias=0.0))
    assert list(q.std) == [0.0, 0.0, 0.0]
    eq = _Equilibrated(a)
    xm, xe = eq.solve_terms(eq.plain(np.array([[2.0**-900], [0.0], [0.0]])), pairs=True)
    x = [F(float(xm[i, 0])) * F(2) ** int(xe[i, 0]) for i in range(3)]
    exact = -F(2) ** -900 / (1 + F(2) ** 200)
    assert abs(x[0] - exact) <= abs(exact) / 2**52 and abs(x[2] - exact) <= abs(exact) / 2**52 and x[1] == 0


_C550 = float.fromhex("0x1.0000000000001p+550")     # (1 + 2^-52) 2^550
_V550 = float.fromhex("0x1.ffffffffffffep+549")     # (1 − 2^-52) 2^550


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("dense", [False, True])
def test_solve_products_of_the_right_hand_side_kept_exact(order, dense):
    """a = I + [[c, h], [0, 0]] t, b = [v, −h], c v − h² = −2^996 exactly (c, v, h near 2^550): the products c v and h h
    of the right-hand side of the sharp (or bias) leave the range, and their difference is 2^996. They are formed exactly
    (106 bits), not as rounded products of mantissas, which are equal: the sharp (or the bias) was 0."""
    m = ec.Model(order=order)
    t = m.input(0.0, std=1.0 if order == 1 else 0.0, **({"bias": 1.0} if order == 2 else {}))
    a = [[1.0 + _C550 * t, 2.0**550 * t], [0.0, 1.0]]
    b = [_V550, -(2.0**550)]
    q = ec.linalg.solve(ec.array(a) if dense else a, b)[0]
    exact = float(F(2.0**550) ** 2 - F(_C550) * F(_V550))
    assert exact == 2.0**996
    assert (q.std if order == 1 else q.bias) == exact


def test_wrap_products_of_the_bias_kept_exact():
    """g = [c, h], A = [v, −h]: c v − h² = −2^996 exactly, both products beyond the range; formed exactly, not as
    rounded products of mantissas (the bias was 0)."""
    m = ec.Model(order=2)
    x = m.input(0.0, std=0.0, bias=_V550)
    y = m.input(0.0, std=0.0, bias=-(2.0**550))
    f = ec.wrap(lambda x, y: 0.0, gradient=lambda x, y: [_C550, 2.0**550], hessian=lambda x, y: [[0.0, 0.0], [0.0, 0.0]],
                check=False)
    assert f(x, y).bias == -(2.0**996)


@pytest.mark.parametrize("how", ["scalar", "split", "dense"])
def test_log_bias_with_the_square_of_the_sharp_kept_exact(how):
    """log x, x = 2^100, σ = (1 + 2^-52) 2^550, A = (1 + 2^-51) 2^999: A/x − σ²/(2x²) = −2^795 exactly. σ² is formed
    exactly (106 bits) up to the sum: rounded to 53 bits, it cancels A/x (the bias was 0)."""
    s = (1 + 2.0**-52) * 2.0**550
    b = (1 + 2.0**-51) * 2.0**999
    m = ec.Model(order=2, bias_breakdown=how == "split")
    if how == "dense":
        got = float(ec.log(m.input_array([2.0**100], std=s, bias=b)).bias[0])
    else:
        got = ec.log(m.input(2.0**100, std=s, bias=b)).bias
    assert got == float(F(b) / F(2.0**100) - F(s) ** 2 / (2 * F(2.0**100) ** 2)) == -(2.0**795)


def test_wrap_curvature_with_forms_beyond_the_range_kept_exact():
    """f(a, b, z) = a b − z² at (c t, v t, h t): A = Γ[a, b] − Γ[z, z] = c v − h² = −2^996, the two forms near 2^1100:
    formed exactly up to the sum (the bias was 0)."""
    m = ec.Model(order=2)
    t = m.input(0.0, std=1.0, bias=0.0)
    f = ec.wrap(lambda a, b, z: a * b - z * z, gradient=lambda a, b, z: [b, a, -2 * z],
                hessian=lambda a, b, z: [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -2.0]], check=False)
    assert f(_C550 * t, _V550 * t, 2.0**550 * t).bias == -(2.0**996)


def test_wrap_products_in_and_beyond_the_range_summed_exactly():
    """g = [c₀, c₁], A = [v₀, −v₁]: c₀v₀ overflows, c₁v₁ rounds to the largest float; c₀v₀ − c₁v₁ = 4 d u 2^1024 = 2^947
    (d = 2^-27, u = 2^-52). Once a sum takes the exact path, every product in it is formed exactly, also those whose
    rounded value is a float (the bias was 0x1.000000ffffffcp+970)."""
    d, u = 2.0**-27, 2.0**-52
    c0, v0 = (1 + d - u) * 2.0**512, (1 - d + u) * 2.0**512
    c1, v1 = (1 + d + u) * 2.0**512, (1 - d - u) * 2.0**512
    m = ec.Model(order=2)
    x0 = m.input(0.0, std=0.0, bias=v0)
    x1 = m.input(0.0, std=0.0, bias=-v1)
    f = ec.wrap(lambda a, b: 0.0, gradient=lambda a, b: [c0, c1], hessian=lambda a, b: [[0.0, 0.0], [0.0, 0.0]], check=False)
    assert f(x0, x1).bias == float(F(c0) * F(v0) - F(c1) * F(v1)) == 2.0**947


def test_det_curvatures_of_slices_beyond_the_range_summed_exactly():
    """det [[1 + c t, h u], [h u, 1 + v t]], t and u independent: A = c v − h² = −2^996, the curvatures of the two slices
    near 2^1100 (exact rationals): summed exactly, not rounded one by one (the bias was 0)."""
    m = ec.Model(order=2)
    t = m.input(0.0, std=1.0, bias=0.0)
    u = m.input(0.0, std=1.0, bias=0.0)
    q = ec.linalg.det(ec.array([[1.0 + _C550 * t, 2.0**550 * u], [2.0**550 * u, 1.0 + _V550 * t]]))
    assert q.bias == -(2.0**996)


@pytest.mark.parametrize("dense", [False, True])
def test_split_curvature_of_a_slow_path_summed_exactly(dense):
    """log x, x = 2^100 with x♯_t = (1 + u) 2^550 and κ_t = ½ (1 + 2u) 2^1000 (u = 2^-52): the contribution of t to the
    bias is κ_t / x − x♯_t² / (2x²) = −2^795, the two terms near 2^899 (rounded one by one, they cancelled: no
    contribution at all)."""
    u = 2.0**-52
    g, H = (1 + u) * 2.0**550, (1 + 2 * u) * 2.0**1000
    m = ec.Model(order=2, bias_breakdown=True)
    t = m.input(0.0, std=1.0, bias=0.0, name="t")
    x = ec.wrap(lambda a: 2.0**100, gradient=lambda a: [g], hessian=lambda a: [[H]], check=False)(t)
    q = ec.log(ec.array([x]))[0] if dense else ec.log(x)
    assert q.bias == -(2.0**795)
    assert ec.contributions(q, kind="bias", by="source") == {"t": -(2.0**795)}


def test_extended_products_of_exact_factors():
    """xprod accepts exact factors (an integer mantissa, from xsq_exact, xdot_exact, xsum_exact, xfrac_exact)."""
    from errorcalculus import _ext
    a, b = _C550, _V550
    sq = _ext.xsq_exact([a, b])
    assert F(sq[0]) * F(2) ** sq[1] == F(a) ** 2 + F(b) ** 2
    n, e = _ext.xprod((0.75, 3), sq, _ext.xf(b))
    assert F(n) * F(2) ** e == 6 * (F(a) ** 2 + F(b) ** 2) * F(b)
    assert _ext.xprod(sq, (0.0, 0)) == (0.0, 0)
    assert _ext.xprod(sq, (math.inf, 0))[0] == math.inf
    r = F(3, 2**1100)
    assert _ext.xfrac_exact(r) == (3, -1100)


def test_extended_products_are_exact():
    """xprod: the product of pairs as an exact integer multiple of a power of 2; xsum of such products, one rounding."""
    from errorcalculus import _ext
    rng = np.random.default_rng(20261204)
    for _ in range(200):
        fs = [float(v) * 2.0 ** int(e) for v, e in zip(rng.uniform(-1, 1, 3), rng.integers(-300, 300, 3))]
        n, e = _ext.xprod(*map(_ext.xf, fs))
        assert F(n) * F(2) ** e == F(fs[0]) * F(fs[1]) * F(fs[2])
        s = _ext.xval(_ext.xsum([_ext.xprod(_ext.xf(fs[0]), _ext.xf(fs[1])), _ext.xprod(_ext.xf(-fs[0]), _ext.xf(fs[1])),
                                 _ext.xf(fs[2])]))
        assert s == fs[2]


@pytest.mark.parametrize("by", ["source", "group"])
def test_wrap_split_of_the_curvature_of_underflowed_products(by):
    """(Σ x_i)² of 64 copies of one source, σ = (1 + 2^-42) 2^-517: the 4 096 curvature products ¼ H σ² underflow one by
    one, their sum (the only contribution) is normal: recomputed exactly, as the bias itself (it was 2 048 ulp off)."""
    n = 64
    s = float.fromhex("0x1.0000000000400p-517")
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(0.0, std=s, bias=0.0, name="x")
    f = ec.wrap(lambda *a: sum(a) ** 2, gradient=lambda *a: np.full(n, 2 * sum(a)), hessian=lambda *a: np.full((n, n), 2.0),
                check=False)
    q = f(*([x] * n))
    exact = float(F(n) ** 2 * F(s) ** 2)
    assert q.bias == exact
    assert list(ec.contributions(q, kind="bias", by=by).values()) == [exact]


@pytest.mark.parametrize("dense", [False, True])
def test_std_beyond_the_largest_float_refused(dense):
    """σ = √2 · 1.5·2^1023 is not a float: NonFiniteError, not inf; summary at a small scale still gives √(sΓ)."""
    m = ec.Model(order=2)
    s = 1.5 * 2.0**1023
    q = m.input(0.0, std=s, bias=0.0) + m.input(0.0, std=s, bias=0.0)
    with pytest.raises(ec.NonFiniteError):
        float(ec.array([q]).std[0]) if dense else q.std
    sd = q.summary(scale=2.0**-1074).std
    assert sd == pytest.approx(float(mp.sqrt(2) * mp.mpf(s) * mp.mpf(2) ** -537), rel=REL, abs=0.0)
    assert "inf" in repr(q)


def test_variance_contribution_of_a_group_overflowing_refused_by_name():
    """Two sources of one group, each contribution 1.125·2^1023: their sum overflows, NonFiniteError (not OverflowError
    from the float sum)."""
    m = ec.Model(order=2)
    a, b = m.correlated([0.0, 0.0], cov=np.eye(2), bias=[0.0, 0.0], group="g")
    q = (a + b) * (1.5 * 2.0**511)
    assert all(math.isfinite(v) for v in ec.contributions(q, kind="variance", by="source").values())
    with pytest.raises(ec.NonFiniteError):
        ec.contributions(q, kind="variance", by="group")
