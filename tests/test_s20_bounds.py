"""Layer 3: the running rounding bound at an interface, one rule per operation (exact structural zeros per partial
derivative, computed zeros, the underflow of a factor read on the factors, composed derivatives), checked against an
mpmath oracle on the exact floats, for every primitive the jets follow."""
import math

import mpmath as mp
import numpy as np
import pytest

from errorcalculus import _ties
from errorcalculus import structures as st
from errorcalculus.errors import NonDifferentiableError

try:
    from scipy import special as _sp
except ImportError:  # pragma: no cover
    _sp = None

U = mp.mpf(2) ** -53
O = st.ornstein_uhlenbeck()


TINY = mp.mpf(2) ** -1075       # below half the smallest subnormal: no two floats are so close


def _covered(j, want):
    """Each finite component of the value, gradient and Hessian of the jet j is within 2⁶ times its bound of the exact
    value (or within half the smallest subnormal of it: the exact value rounds to it), or its bound is not finite (a
    difference it cannot resolve)."""
    for got, err, w in zip((j.x, j.g, j.h), j.e, want):
        got, err = float(np.ravel(got)[0]), float(np.ravel(err)[0])
        if not math.isfinite(got) or not math.isfinite(err):
            continue
        gap = abs(mp.mpf(got) - w)
        if not (gap <= mp.mpf(err) * U * 64 or gap <= TINY):
            return False, (got, err, w)
    return True, None


# --- unary functions: name, numpy function, (F, F', F'') in mpmath, points b in the domain ------------------------
def _m(f, f1, f2):
    return lambda b: (f(b), f1(b), f2(b))


UNARY = [
    ("exp", np.exp, _m(mp.exp, mp.exp, mp.exp), [0.3, -745.0, -740.0, 700.0]),
    ("expm1", np.expm1, _m(mp.expm1, mp.exp, mp.exp), [0.3, 1e-300, -745.0, -40.0]),
    ("log", np.log, _m(mp.log, lambda b: 1 / b, lambda b: -1 / b ** 2), [0.3, 1e200, 1e-200, 1e300]),
    ("log1p", np.log1p, _m(mp.log1p, lambda b: 1 / (1 + b), lambda b: -1 / (1 + b) ** 2), [0.3, 1e200, 1e-300]),
    ("log2", np.log2, _m(lambda b: mp.log(b, 2), lambda b: 1 / (b * mp.log(2)), lambda b: -1 / (b * b * mp.log(2))),
     [0.3, 1e200, 1e-200]),
    ("log10", np.log10, _m(mp.log10, lambda b: 1 / (b * mp.log(10)), lambda b: -1 / (b * b * mp.log(10))),
     [0.3, 1e200, 1e-200]),
    ("sqrt", np.sqrt, _m(mp.sqrt, lambda b: 1 / (2 * mp.sqrt(b)), lambda b: -1 / (4 * b * mp.sqrt(b))),
     [0.3, 1e300, 1e-300, 5e-324]),
    ("sin", np.sin, _m(mp.sin, mp.cos, lambda b: -mp.sin(b)), [0.3, 3.141592653589793, 1e-300, 1e22]),
    ("cos", np.cos, _m(mp.cos, lambda b: -mp.sin(b), lambda b: -mp.cos(b)), [0.3, 1.5707963267948966, 1e-300]),
    ("tan", np.tan, _m(mp.tan, lambda b: mp.sec(b) ** 2, lambda b: 2 * mp.tan(b) * mp.sec(b) ** 2),
     [0.3, 1.5707963267948966, 1e-300]),
    ("asin", np.arcsin, _m(mp.asin, lambda b: 1 / mp.sqrt(1 - b * b), lambda b: b / (1 - b * b) ** mp.mpf(1.5)),
     [0.3, 0.9999999999999999, 1e-300]),
    ("acos", np.arccos, _m(mp.acos, lambda b: -1 / mp.sqrt(1 - b * b), lambda b: -b / (1 - b * b) ** mp.mpf(1.5)),
     [0.3, 0.9999999999999999, -0.9999999999999999]),
    ("atan", np.arctan, _m(mp.atan, lambda b: 1 / (1 + b * b), lambda b: -2 * b / (1 + b * b) ** 2),
     [0.3, 1e200, 1e-300, 1e120]),
    ("sinh", np.sinh, _m(mp.sinh, mp.cosh, mp.sinh), [0.3, 700.0, -700.0, 1e-300]),
    ("cosh", np.cosh, _m(mp.cosh, mp.sinh, mp.cosh), [0.3, 700.0, 1e-300]),
    ("tanh", np.tanh, _m(mp.tanh, lambda b: mp.sech(b) ** 2, lambda b: -2 * mp.tanh(b) * mp.sech(b) ** 2),
     [0.3, 30.0, 350.0, 400.0, 1e-300]),
    ("asinh", np.arcsinh, _m(mp.asinh, lambda b: 1 / mp.sqrt(1 + b * b), lambda b: -b / (1 + b * b) ** mp.mpf(1.5)),
     [0.3, 1e200, 1e-300, 1e120]),
    ("acosh", np.arccosh, _m(mp.acosh, lambda b: 1 / mp.sqrt(b * b - 1), lambda b: -b / (b * b - 1) ** mp.mpf(1.5)),
     [1.3, 1e200, 1.0000000000000002, 1e120]),
    ("atanh", np.arctanh, _m(mp.atanh, lambda b: 1 / (1 - b * b), lambda b: 2 * b / (1 - b * b) ** 2),
     [0.3, 0.9999999999999999, 1e-300]),
]
if _sp is not None:
    _g = lambda b: 2 / mp.sqrt(mp.pi) * mp.exp(-b * b)          # noqa: E731
    UNARY += [
        ("erf", _sp.erf, _m(mp.erf, _g, lambda b: -2 * b * _g(b)), [0.3, 27.0, 1e-300, 26.0]),
        ("erfc", _sp.erfc, _m(mp.erfc, lambda b: -_g(b), lambda b: 2 * b * _g(b)), [0.3, 27.0, 26.5, -3.0]),
    ]

SCALES = [(1.0, 1.0), (1e150, 1e150), (1e150, 1e300), (1e-150, 1e300), (1.0, 1e300), (1e-150, 1e-150)]


def _unary_cases():
    for name, fn, F, pts in UNARY:
        for b in pts:
            for a, c in SCALES:
                yield pytest.param(fn, F, b, a, c, id=f"{name}-{b:g}-{a:g}-{c:g}")


@pytest.mark.parametrize("fn, F, b, a, c", list(_unary_cases()))
def test_the_bound_of_a_function_and_its_derivatives_covers_the_oracle(fn, F, b, a, c):
    mp.mp.dps = 120
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x: c * fn(a * x + b), (0.0,), 1.0)
    A, B, C = mp.mpf(a), mp.mpf(b), mp.mpf(c)
    f, f1, f2 = F(B)
    ok, why = _covered(j, (C * f, C * A * f1, C * A * A * f2))
    assert ok, why


# --- binary operations: F(u, v) and its partial derivatives, u = a1 x + b1, v = a2 x + b2 -------------------------
def _div(u, v):
    return u / v, 1 / v, -u / v ** 2, 0, -1 / v ** 2, 2 * u / v ** 3


def _pow(u, v):
    p = u ** v
    return p, v * u ** (v - 1), p * mp.log(u), v * (v - 1) * u ** (v - 2), u ** (v - 1) * (1 + v * mp.log(u)), \
        p * mp.log(u) ** 2


def _hypot(u, v):
    r = mp.sqrt(u * u + v * v)
    return r, u / r, v / r, v * v / r ** 3, -u * v / r ** 3, u * u / r ** 3


def _atan2(u, v):                     # atan2(u, v): u is the first argument (y)
    r2 = u * u + v * v
    return mp.atan2(u, v), v / r2, -u / r2, -2 * u * v / r2 ** 2, (u * u - v * v) / r2 ** 2, 2 * u * v / r2 ** 2


def _mul(u, v):
    return u * v, v, u, 0, 1, 0


def _add(u, v):
    return u + v, 1, 1, 0, 0, 0


def _sub(u, v):
    return u - v, 1, -1, 0, 0, 0


BINARY = [
    ("add", lambda u, v: u + v, _add, [(0.3, 0.7), (1e-308, -1e-308 * 0.75), (1e300, -1e300)]),
    ("sub", lambda u, v: u - v, _sub, [(0.3, 0.7), (3e-308, 1e-308)]),
    ("mul", lambda u, v: u * v, _mul, [(0.3, 0.7), (1e-200, 1e-200), (1e-160, 1e-170)]),
    ("div", lambda u, v: u / v, _div, [(0.3, 0.7), (1e-200, 1e200), (1.0, 1e300), (1e-300, 1e150), (1e300, 1e-10)]),
    ("pow", lambda u, v: u ** v, _pow, [(0.3, 0.7), (1e-300, 1.079), (1e-300, 1.2), (1e300, -1.05), (2.0, -1074.5)]),
    ("hypot", np.hypot, _hypot, [(0.3, 0.7), (1e-200, 1e200), (1e300, 1e-300), (1e-160, 1e-160)]),
    ("atan2", np.arctan2, _atan2, [(0.3, 0.7), (1e-200, 1e200), (1e200, 1e-200), (1e-160, 1e-160), (1e300, -1e300)]),
]
BSCALES = [(1.0, 1.0, 1.0), (1e150, 1.0, 1e300), (1.0, 1e150, 1e300), (1e150, 1e150, 1e-150), (1e-150, 1e-150, 1e300)]


def _binary_cases():
    for name, fn, F, pts in BINARY:
        for b1, b2 in pts:
            for a1, a2, c in BSCALES:
                yield pytest.param(fn, F, b1, b2, a1, a2, c, id=f"{name}-{b1:g},{b2:g}-{a1:g},{a2:g},{c:g}")


@pytest.mark.parametrize("fn, F, b1, b2, a1, a2, c", list(_binary_cases()))
def test_the_bound_of_a_binary_operation_covers_the_oracle(fn, F, b1, b2, a1, a2, c):
    mp.mp.dps = 120
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x: c * fn(a1 * x + b1, a2 * x + b2), (0.0,), 1.0)
    A1, A2, C = mp.mpf(a1), mp.mpf(a2), mp.mpf(c)
    f, fu, fv, fuu, fuv, fvv = F(mp.mpf(b1), mp.mpf(b2))
    want = (C * f, C * (A1 * fu + A2 * fv), C * (A1 * A1 * fuu + 2 * A1 * A2 * fuv + A2 * A2 * fvv))
    ok, why = _covered(j, want)
    assert ok, why


@pytest.mark.parametrize("p", [2.0, 3.0, 1.079, 0.5, -1.0, -2.5, 40.0, 1e5])
@pytest.mark.parametrize("b, a, c", [(0.3, 1.0, 1.0), (1e-10, 1.0, 1e300), (0.99, 1e150, 1e300), (1e-300, 1e150, 1e300),
                                     (1e100, 1e-150, 1e-150)])
def test_the_bound_of_a_power_by_a_number_covers_the_oracle(p, b, a, c):
    mp.mp.dps = 120
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x: c * (a * x + b) ** p, (0.0,), 1.0)
    P, B, A, C = (mp.mpf(t) for t in (p, b, a, c))
    want = (C * B ** P, C * A * P * B ** (P - 1), C * A * A * P * (P - 1) * B ** (P - 2))
    ok, why = _covered(j, want)
    assert ok, why


# --- the witnesses of the review --------------------------------------------------------------------------------------
@pytest.mark.parametrize("amp", [1e150, 1.0])
def test_the_derivative_of_a_power_of_a_constant_covers_its_underflow(amp):
    """A4: ∂_y(a^y) = a^y log a, where a^y underflows: the floor of a^y is carried by |log a|."""
    mp.mp.dps = 100
    j, _ = _ties._run(lambda z: 1e300 * (1e-300) ** (1.079 + amp * z), (0.0,), 1.0)
    a = mp.mpf(1e-300)
    want = mp.mpf(1e300) * a ** mp.mpf(1.079) * mp.log(a) * mp.mpf(amp)
    assert abs(mp.mpf(j.g) - want) <= mp.mpf(j.e[1]) * U * 64


def test_a_structural_zero_of_a_quotient_carries_no_floor():
    """A2: the second derivative of x/y in x is exactly 0; no floor on it may hide the kink of x|x|."""
    def f(x):
        return (((1e150 * x) / 1.0) - 1e150 * x) * 1e30 + (x * x if x >= 0 else -x * x)

    with pytest.raises(NonDifferentiableError):
        O.local_bias(f, at=0.0)


def test_the_floor_of_an_outer_product_is_read_on_its_factors():
    """A3: (a x)(a x)·b in d = 2, a = 1e-200, b = 1e300: the outer product of the gradients underflows to 0; its bound
    keeps the floor (oracle: ∂xx = 2 a² b)."""
    mp.mp.dps = 100
    a, b = 1e-200, 1e300
    j, _ = _ties._run(lambda x, y: b * ((a * x) * (a * x)), (0.0, 0.0), 1.0)
    want = 2 * mp.mpf(a) ** 2 * mp.mpf(b)
    assert abs(mp.mpf(float(j.h[0, 0])) - want) <= mp.mpf(float(j.e[2][0, 0])) * U * 64


def test_two_writings_of_one_polynomial_join_on_a_product():
    """B1: b a² x² written two ways joins at 0 on a product of Ornstein–Uhlenbeck structures; ℒf = ½ ∂xx f = b a²."""
    P = st.product(st.ornstein_uhlenbeck(), st.ornstein_uhlenbeck())

    def f(x, y):
        return 1e300 * ((1e-200 * x) * (1e-200 * x)) if x > 0 else (1e300 * (1e-200 * x)) * (1e-200 * x)

    assert P.local_bias(f, at=(0.0, 0.0)) == pytest.approx(1e-100, rel=1e-12)


# --- the floor of a library value is not put on an exact value (0^p, sin 0, exp 0) -----------------------------------
@pytest.mark.parametrize("f", [
    lambda x: 1e307 * x ** 3 + (x * x if x >= 0 else -x * x),
    lambda x: 1e307 * x ** 3 + (1.0 if x >= 0 else -1.0),
    lambda x: 1e307 * x ** 2 + (x if x >= 0 else -x),
    lambda x: 1e307 * np.sin(x) + (x * x if x >= 0 else -x * x),
    lambda x: 1e307 * np.tan(x) + (x * x if x >= 0 else -x * x),
    lambda x: 1e307 * x + (x * x if x >= 0 else -x * x),        # 0·g² with g² overflowing: no NaN
])
def test_a_large_exact_term_does_not_hide_a_kink(f):
    with pytest.raises(NonDifferentiableError):
        O.local_bias(f, at=0.0)


def test_the_bound_of_hypot_is_normalised_before_it_overflows():
    A = 1e155

    def f(x):
        return np.hypot(A * (1 + x / A), A) if x >= 0 else A * np.sqrt((1 + x / A) ** 2 + 1)

    assert O.gamma(f, at=0.0) == pytest.approx(0.5, rel=1e-14)
    assert O.local_bias(f, at=0.0) == pytest.approx(1 / (4 * math.sqrt(2) * A), rel=1e-12)


@pytest.mark.parametrize("big", [
    lambda x: 1e200 * x - 1e200 * x,
    lambda x: np.sin(1e200 * x) / 1e200 - x,
])
def test_a_smooth_join_after_an_overflowing_square_is_accepted(big):
    # an exact zero coefficient adds no term to the bound either (0 times an overflowing square is not NaN)
    def f(x):
        return big(x) + (x * x / 100 if x >= 0 else (x / 10) * (x / 10))

    assert O.local_bias(f, at=0.0) == pytest.approx(0.01 + O.local_bias(big, at=0.0), rel=1e-12, abs=1e-15)

