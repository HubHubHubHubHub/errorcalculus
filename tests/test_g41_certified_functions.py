"""G41, the certified mode, for the elementary functions, the powers with a fractional or a quantity exponent, atan2,
hypot and ``wrap``: every output (value, each coefficient of the sharp, bias, each term of the bias breakdown) is the
floating-point number nearest to the exact value of the rule of the operation, its operands taken as exact (for
``wrap``: the value and the derivatives that the user gives, taken as exact); an output beyond the largest float raises
``NonFiniteError``.

Oracle, independent of the library: the value and the partial derivatives at the nominal values from mpmath at 1 500
bits (exact fractions where they are rational), the rule formed with ``fractions.Fraction``, each result rounded once by
``float(Fraction)``. A value of mpmath at 1 500 bits rounds like the exact value unless the exact value lies within
2^-1400 (relative) of a midpoint between two floats; the exact cases (a square, an exact power, a midpoint) are checked
against exact rationals."""

import math
import time
from fractions import Fraction as F

import numpy as np
import pytest

import errorcalculus as ec
from test_g41_certified_rules import (
    _array,
    _check,
    _expect,
    _model,
    _number,
    _overflows,
    _qdata,
    _rn,
    _rule,
    _scalar,
    _shared,
)

mp = pytest.importorskip("mpmath")
PREC = 1500


def _fr(v) -> F:
    """An mpf as an exact fraction (its sign, mantissa and exponent: ``man_exp`` drops the sign)."""
    v = mp.mpf(v)
    if v == 0:
        return F(0)
    sign, man, exp, _ = v._mpf_
    return (-1) ** sign * F(man) * F(2) ** exp


def _m(x) -> "mp.mpf":
    return mp.mpf(F(x).numerator) / mp.mpf(F(x).denominator)


# --- value, first and second derivative of each function, at an exact x -----------------------------------------------
def _derivs(name: str, x: float):
    """(f, f′, f″) at x as Fractions (exact where rational, else mpmath at PREC bits)."""
    X = F(x)
    with mp.workprec(PREC):
        t = _m(x)
        if name == "exp":
            e = _fr(mp.exp(t))
            return e, e, e
        if name == "expm1":
            e = _fr(mp.exp(t))
            return _fr(mp.expm1(t)), e, e
        if name == "log1p":
            return _fr(mp.log1p(t)), 1 / (1 + X), -1 / (1 + X) ** 2
        if name in ("log2", "log10"):
            b = 2 if name == "log2" else 10
            il = _fr(1 / mp.log(b))
            return _fr(mp.log(t, b)) if X != 1 else F(0), il / X, -il / X**2
        if name == "sqrt":
            r = _fr(mp.sqrt(t))
            return r, 1 / (2 * r), -1 / (4 * r * X)
        if name == "sin":
            return _fr(mp.sin(t)), _fr(mp.cos(t)), -_fr(mp.sin(t))
        if name == "cos":
            return _fr(mp.cos(t)), -_fr(mp.sin(t)), -_fr(mp.cos(t))
        if name == "tan":
            tt = _fr(mp.tan(t))
            return tt, 1 + tt * tt, 2 * tt * (1 + tt * tt)
        if name in ("asin", "acos"):
            w = (1 - X) * (1 + X)
            iw = _fr(1 / mp.sqrt(_m(w)))
            s = 1 if name == "asin" else -1
            v = _fr(mp.asin(t) if name == "asin" else mp.acos(t))
            return v, s * iw, s * X * iw / w
        if name == "atan":
            return _fr(mp.atan(t)), 1 / (1 + X * X), -2 * X / (1 + X * X) ** 2
        if name == "sinh":
            return _fr(mp.sinh(t)), _fr(mp.cosh(t)), _fr(mp.sinh(t))
        if name == "cosh":
            return _fr(mp.cosh(t)), _fr(mp.sinh(t)), _fr(mp.cosh(t))
        if name == "tanh":
            th = _fr(mp.tanh(t))
            s2 = _fr(1 / mp.cosh(t) ** 2)
            return th, s2, -2 * th * s2
        if name == "asinh":
            v = 1 + X * X
            iv = _fr(1 / mp.sqrt(_m(v)))
            return _fr(mp.asinh(t)), iv, -X * iv / v
        if name == "acosh":
            u = X * X - 1
            iu = _fr(1 / mp.sqrt(_m(u)))
            return _fr(mp.acosh(t)), iu, -X * iu / u
        if name == "atanh":
            w = 1 - X * X
            return _fr(mp.atanh(t)), 1 / w, 2 * X / w**2
        if name in ("erf", "erfc"):
            g = _fr(2 / mp.sqrt(mp.pi) * mp.exp(-t * t))
            s = 1 if name == "erf" else -1
            return _fr(mp.erf(t) if name == "erf" else mp.erfc(t)), s * g, -2 * X * s * g
        if name == "abs":
            return abs(X), F(1 if x > 0 else -1), F(0)
    raise AssertionError(name)


def _unary_oracle(name, q):
    X = _qdata(q)
    f, f1, f2 = _derivs(name, float(X[0]))
    return (f,) + _rule(X, None, f1, F(0), f2, F(0), F(0))


def _binary_derivs(name: str, a: float, b: float):
    """(f, f_a, f_b, f_aa, f_ab, f_bb) of atan2(a, b) (a the ordinate), hypot(a, b), or a ** b (a > 0)."""
    A, B = F(a), F(b)
    with mp.workprec(PREC):
        if name == "atan2":
            W = A * A + B * B
            return _fr(mp.atan2(_m(a), _m(b))), B / W, -A / W, -2 * A * B / W**2, (A * A - B * B) / W**2, 2 * A * B / W**2
        if name == "hypot":
            W = A * A + B * B
            r = _fr(mp.sqrt(_m(W)))
            return r, A / r, B / r, B * B / (r * W), -A * B / (r * W), A * A / (r * W)
        if name == "pow":
            v = _fr(mp.power(_m(a), _m(b)))
            L = _fr(mp.log(_m(a))) if A != 1 else F(0)
            return v, B * v / A, v * L, B * (B - 1) * v / A**2, v / A * (1 + B * L), v * L * L
    raise AssertionError(name)


def _binary_oracle(name, a, b):
    """f(a, b) with a or b (or both) quantities; a number has an empty sharp and a zero bias."""
    Xa, Xb = _qdata(a), _qdata(b)
    f, fa, fb, faa, fab, fbb = _binary_derivs(name, float(Xa[0]), float(Xb[0]))
    return (f,) + _rule(Xa, Xb, fa, fb, faa, fab, fbb)


def _fpow_oracle(q, p: float):
    """x ** p for a number p (not an integer)."""
    X = _qdata(q)
    x, P_ = X[0], F(p)
    with mp.workprec(PREC):
        v = _fr(mp.power(_m(x), _m(p)))
    return (v,) + _rule(X, None, P_ * v / x, F(0), P_ * (P_ - 1) * v / x**2, F(0), F(0))


# --- domains of the random arguments -----------------------------------------------------------------------------------
_DOMAIN = {
    # name: (generator of the value in its domain); E is a scale exponent
    "exp": lambda r: float(r.uniform(-700, 700)) * float(r.choice([1, 1e-3, 1e-9, 2.0**-60])),
    "expm1": lambda r: float(r.uniform(-40, 40)) * float(r.choice([1, 1e-3, 1e-9, 2.0**-60, 2.0**-900])),
    "log1p": lambda r: float(r.choice([-1 + 2.0 ** -int(r.integers(1, 52)), float(r.uniform(-0.99, 3)),
                                       math.ldexp(float(r.uniform(-1, 1)), -int(r.integers(1, 1000))),
                                       math.ldexp(float(r.uniform(0.5, 1)), int(r.integers(1, 1000)))])),
    "log2": lambda r: math.ldexp(float(r.uniform(0.5, 1.0)), int(r.integers(-1070, 1020))),
    "log10": lambda r: math.ldexp(float(r.uniform(0.5, 1.0)), int(r.integers(-1070, 1020))),
    "sqrt": lambda r: math.ldexp(float(r.uniform(0.5, 1.0)), int(r.integers(-1070, 1020))),
    "sin": lambda r: math.ldexp(float(r.uniform(-1, 1)), int(r.integers(-40, 60))),
    "cos": lambda r: math.ldexp(float(r.uniform(-1, 1)), int(r.integers(-40, 60))),
    "tan": lambda r: math.ldexp(float(r.uniform(-1, 1)), int(r.integers(-40, 60))),
    "asin": lambda r: float(r.uniform(-1, 1)) * float(r.choice([1, 2.0**-30])),
    "acos": lambda r: float(r.uniform(-1, 1)) * float(r.choice([1, 2.0**-30])),
    "atan": lambda r: math.ldexp(float(r.uniform(-1, 1)), int(r.integers(-60, 60))),
    "sinh": lambda r: float(r.uniform(-700, 700)) * float(r.choice([1, 1e-3, 1e-9, 2.0**-60])),
    "cosh": lambda r: float(r.uniform(-700, 700)) * float(r.choice([1, 1e-3, 1e-9, 2.0**-60])),
    "tanh": lambda r: float(r.uniform(-30, 30)) * float(r.choice([1, 1e-3, 1e-9, 2.0**-60])),
    "asinh": lambda r: math.ldexp(float(r.uniform(-1, 1)), int(r.integers(-60, 60))),
    "acosh": lambda r: 1.0 + math.ldexp(float(r.uniform(0.01, 1)), int(r.integers(-50, 60))),
    "atanh": lambda r: float(r.uniform(-1, 1)) * float(r.choice([1, 2.0**-30])),
    "erf": lambda r: float(r.uniform(-7, 7)) * float(r.choice([1, 1e-3, 2.0**-60])),
    "erfc": lambda r: float(r.uniform(-7, 28)) * float(r.choice([1, 1e-3, 2.0**-60])),
    "abs": lambda r: math.ldexp(float(r.uniform(-1, 1)), int(r.integers(-60, 60))),
}
FUNCTIONS = sorted(_DOMAIN)


def _fn(name):
    return abs if name == "abs" else getattr(ec, name)


def _input_at(r, m, t, v):
    """A quantity of value v (exactly) with a random error, sometimes shared through t."""
    e = math.frexp(v)[1] if v else 0
    sd = math.ldexp(float(r.uniform(0.5, 1.0)), e - int(r.integers(1, 40))) if r.uniform() < 0.8 else 0.0
    kw = {}
    if m.order == 2:
        kw["bias"] = math.ldexp(float(r.uniform(-1, 1)), e - 10) if r.uniform() < 0.6 else 0.0
    q = m.input(v, std=sd, **kw)
    if r.uniform() < 0.5:
        q = q + math.ldexp(float(r.integers(1, 5)), e - int(r.integers(5, 60))) * t
        if q.value != v:                                   # never: the shared term has value 0
            raise AssertionError
    return q


# --- one argument ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("seed", range(6))
def test_certified_function_is_the_rounding_of_the_exact_rule(name, seed):
    r = np.random.default_rng(10_000 + 97 * seed + FUNCTIONS.index(name))
    m = _model(r)
    t = _shared(m)
    v = _DOMAIN[name](r)
    if name == "abs" and v == 0.0:
        v = 0.5
    x = _input_at(r, m, t, v)
    fn = _fn(name)
    _expect(lambda: fn(x), _unary_oracle(name, x))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_certified_function_of_an_array_is_the_rounding_of_the_exact_rule(name):
    r = np.random.default_rng(20_000 + FUNCTIONS.index(name))
    m = ec.Model(order=2, bias_breakdown=True, certified=True)
    t = _shared(m)
    vals = [_DOMAIN[name](r) for _ in range(4)]
    if name == "abs":
        vals = [v or 0.25 for v in vals]
    X = ec.array([_input_at(r, m, t, v) for v in vals]).reshape(2, 2)
    Ps = {i: _unary_oracle(name, X[i]) for i in np.ndindex(2, 2)}
    op = lambda: _fn(name)(X)  # noqa: E731
    if any(_overflows(P) for P in Ps.values()):
        with pytest.raises(ec.NonFiniteError):
            op()
        return
    res = op()
    for i, P in Ps.items():
        _check(res[i], P)
    # the NumPy ufunc of the same function, and the scalar path, give the same bits
    np_name = {"asin": "arcsin", "acos": "arccos", "atan": "arctan", "asinh": "arcsinh", "acosh": "arccosh",
               "atanh": "arctanh", "abs": "absolute"}.get(name, name)
    if hasattr(np, np_name):
        res2 = getattr(np, np_name)(X)
        assert res2.values.tolist() == res.values.tolist() and res2._S.tolist() == res._S.tolist()
        assert res2.bias.tolist() == res.bias.tolist()
    q = _fn(name)(X[1, 0])
    assert (q.value, q.bias) == (res.values[1, 0], res.bias[1, 0])


# --- two arguments ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["atan2", "hypot"])
@pytest.mark.parametrize("seed", range(10))
def test_certified_atan2_and_hypot_are_the_rounding_of_the_exact_rule(name, seed):
    r = np.random.default_rng(30_000 + seed + (0 if name == "atan2" else 500))
    m = _model(r)
    t = _shared(m)
    E = int(r.choice([3, 3, 200, 500]))
    a, b = _scalar(r, m, t, E), _scalar(r, m, t, E)
    c = _number(r, E)
    fn = getattr(ec, name)
    _expect(lambda: fn(a, b), _binary_oracle(name, a, b))
    _expect(lambda: fn(a, c), _binary_oracle(name, a, c))
    _expect(lambda: fn(c, b), _binary_oracle(name, c, b))
    A = ec.array([a, b])
    B = ec.array([b, a])
    Ps = [_binary_oracle(name, a, b), _binary_oracle(name, b, a)]
    if any(_overflows(P) for P in Ps):
        with pytest.raises(ec.NonFiniteError):
            fn(A, B)
    else:
        res = fn(A, B)
        _check(res[0], Ps[0])
        _check(res[1], Ps[1])
        res2 = (np.arctan2 if name == "atan2" else np.hypot)(A, B)
        assert res2.values.tolist() == res.values.tolist() and res2._S.tolist() == res._S.tolist()


# --- powers -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_certified_powers_are_the_rounding_of_the_exact_rule(seed):
    r = np.random.default_rng(40_000 + seed)
    m = _model(r)
    t = _shared(m)
    E = int(r.choice([3, 3, 60, 300]))
    x = _scalar(r, m, t, E, positive=True)
    y = _input_at(r, m, t, float(r.choice([0.5, 1.5, -2.5, 0.1, 3.0, -1.0, 1 / 3])) * float(r.uniform(0.5, 2)))
    p = float(r.choice([0.5, -0.5, 1.5, 2.5, 0.1, 1 / 3, -7.25]))
    c = float(r.choice([2.0, 10.0, 0.5, 3.0, math.e, 1.0]))
    _expect(lambda: x**p, _fpow_oracle(x, p))
    _expect(lambda: np.power(x, p), _fpow_oracle(x, p))
    _expect(lambda: x**y, _binary_oracle("pow", x, y))
    _expect(lambda: c**y, _binary_oracle("pow", c, y))
    _expect(lambda: np.power(c, y), _binary_oracle("pow", c, y))
    X = ec.array([x, x * 2.0])
    Ps = [_fpow_oracle(X[0], p), _fpow_oracle(X[1], p)]
    if not any(_overflows(P) for P in Ps):
        res = X**p
        _check(res[0], Ps[0])
        _check(res[1], Ps[1])
    Pq = [_binary_oracle("pow", X[0], y), _binary_oracle("pow", X[1], y)]
    if not any(_overflows(P) for P in Pq):
        res = X**y
        _check(res[0], Pq[0])
        _check(res[1], Pq[1])


def test_certified_power_with_mixed_integer_and_fractional_exponents():
    m = ec.Model(order=2, bias_breakdown=True, certified=True)
    X = m.input_array([1.5, 2.25, 3.0, 0.75], std=[0.25, 0.5, 0.0, 0.125], bias=[0.0, 0.125, 0.5, -0.25])
    ps = [2.0, 0.5, -1.0, 2.5]
    res = X ** np.array(ps)
    for i, p in enumerate(ps):
        P = _fpow_oracle(X[i], p) if p != int(p) else None
        if P is None:
            from test_g41_certified_rules import _pow
            P = _pow(_qdata(X[i]), int(p))
        _check(res[i], P)


# --- exact cases: no endless loop, and the exact value ---------------------------------------------------------------
def _timed(op, limit=0.5):
    t0 = time.perf_counter()
    out = op()
    assert time.perf_counter() - t0 < limit
    return out


def test_certified_exact_cases_end_and_are_exact():
    m = ec.Model(order=2, bias_breakdown=True, certified=True)
    x4 = m.input(4.0, std=0.5, bias=0.25)
    q = _timed(lambda: ec.sqrt(x4))
    assert q.value == 2.0 and q.sharp == {"x0": 0.125}
    _check(q, (F(2),) + _rule(_qdata(x4), None, F(1, 4), F(0), F(-1, 32), F(0), F(0)))
    tiny = m.input(2.0**-1074, std=2.0**-1080)
    assert _timed(lambda: ec.sqrt(tiny)).value == 2.0**-537
    z = m.input(0.0, std=0.5, bias=0.125)
    for name, val, d1, d2 in [("exp", 1, 1, 1), ("expm1", 0, 1, 1), ("sin", 0, 1, 0), ("cos", 1, 0, -1),
                              ("tan", 0, 1, 0), ("sinh", 0, 1, 0), ("cosh", 1, 0, 1), ("tanh", 0, 1, 0),
                              ("asin", 0, 1, 0), ("acos", None, -1, 0), ("atan", 0, 1, 0), ("asinh", 0, 1, 0),
                              ("atanh", 0, 1, 0), ("log1p", 0, 1, -1)]:
        q = _timed(lambda: getattr(ec, name)(z))
        exact = _unary_oracle(name, z)
        if val is not None:
            assert exact[0] == val
        assert exact[1] == {k: F(d1) * c for k, c in _qdata(z)[1].items()}
        _check(q, exact)
    for k in (-1074, -3, 0, 1, 7, 1023):
        q = _timed(lambda: ec.log2(m.input(2.0**k, std=2.0**k)))     # the sharp 1/ln 2 (std 0.5 would overflow)
        assert q.value == float(k)
    for k in range(0, 23):
        assert _timed(lambda: ec.log10(m.input(10.0**k, std=0.5))).value == float(k)
    assert _timed(lambda: ec.hypot(m.input(3.0, std=0.5), m.input(4.0, std=0.25))).value == 5.0
    assert _timed(lambda: 2.0 ** m.input(3.0, std=0.5)).value == 8.0
    assert _timed(lambda: 4.0 ** m.input(0.5, std=0.5)).value == 2.0
    assert _timed(lambda: m.input(0.25, std=0.5) ** 0.5).value == 0.5
    one = m.input(1.0, std=0.5, bias=0.125)
    assert _timed(lambda: one ** m.input(7.5, std=0.25)).value == 1.0
    assert _timed(lambda: 1.0 ** m.input(7.5, std=0.25)).value == 1.0


def test_certified_power_at_a_midpoint_rounds_to_even():
    """x = t² with t = 2^18 − 1: x ** 1.5 = t³, an odd integer of 54 bits, exactly halfway between two floats; the
    certified mode rounds it to even (a loop on bounds alone would never end)."""
    tt = 2**18 - 1
    assert (tt**3).bit_length() == 54 and tt**3 % 2 == 1
    m = ec.Model(order=2, certified=True)
    x = m.input(float(tt * tt), std=1.0, bias=0.5)
    q = _timed(lambda: x**1.5)
    assert q.value == float(F(tt**3))                    # ties to even
    _check(q, (F(tt**3),) + _rule(_qdata(x), None, F(3, 2) * tt, F(0), F(3, 4) / tt, F(0), F(0)))
    q2 = _timed(lambda: float(tt * tt) ** m.input(1.5, std=2.0**-30))
    assert q2.value == float(F(tt**3))


def test_certified_derivative_that_cancels_is_an_exact_zero():
    """exp: A[e^x] = e^x (A[x] + Γ[x]/2) is exactly 0 when A[x] = −Γ[x]/2; erf: A = g (A[x] − x Γ[x]) is 0 when
    A[x] = x Γ[x]. A loop on bounds alone would never decide the sign of an exact zero."""
    m = ec.Model(order=2, certified=True)
    x = m.input(1.25, std=0.5, bias=-0.125)
    assert _timed(lambda: ec.exp(x)).bias == 0.0
    y = m.input(0.75, std=0.5, bias=0.1875)
    assert _timed(lambda: ec.erf(y)).bias == 0.0
    w = m.input(0.5, std=0.5, bias=0.25)                    # log2: (2x A − Γ) / (2x² ln 2) = 0
    assert _timed(lambda: ec.log2(w)).bias == 0.0


def test_certified_points_where_a_function_is_not_differentiable():
    """An errorless argument at such a point: the exact value; with an error there: refused as in the default mode."""
    m = ec.Model(order=2, certified=True)
    assert ec.sqrt(m.input(0.0, std=0.0)).value == 0.0
    assert ec.acos(m.input(1.0, std=0.0)).value == 0.0
    assert ec.acos(m.input(-1.0, std=0.0)).value == math.pi
    assert ec.asin(m.input(1.0, std=0.0)).value == math.pi / 2
    assert ec.acosh(m.input(1.0, std=0.0)).value == 0.0
    assert abs(m.input(0.0, std=0.0)).value == 0.0
    assert ec.atan2(m.input(0.0, std=0.0), m.input(-2.0, std=0.5)).value == math.pi
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(m.input(0.0, std=1.0))
    with pytest.raises(ec.DomainError):
        ec.log1p(m.input(-1.0, std=1.0))


# --- wrap ---------------------------------------------------------------------------------------------------------------
def test_certified_wrap_takes_the_given_derivatives_as_exact():
    m = ec.Model(order=2, bias_breakdown=True, certified=True)
    t = _shared(m)
    x = m.input(0.3, std=0.1, bias=0.01) + 0.25 * t
    y = m.input(-1.7, std=0.2, bias=-0.03) + 0.5 * t
    f = ec.wrap(lambda u, v: u * u * v, gradient=lambda u, v: [2 * u * v, u * u],
                hessian=lambda u, v: [[2 * v, 2 * u], [2 * u, 0.0]])
    q = f(x, y)
    u, v = 0.3, -1.7
    g1, g2 = 2 * u * v, u * u                            # the floats the user's code returns, taken as exact
    h11, h12 = 2 * v, 2 * u
    P = (F(u * u * v),) + _rule(_qdata(x), _qdata(y), F(g1), F(g2), F(h11), F(h12), F(0))
    _check(q, P)
    # a number among the arguments contributes nothing
    f3 = ec.wrap(lambda u, c: u * c, gradient=lambda u, c: [c, u], hessian=lambda u, c: [[0.0, 1.0], [1.0, 0.0]])
    _check(f3(x, 3.0), (F(0.3 * 3.0),) + _rule(_qdata(x), None, F(3.0), F(0), F(0), F(0), F(0)))


def test_certified_wrap_at_first_order_needs_the_gradient_only():
    m = ec.Model(order=1, certified=True)
    x = m.input(2.0, std=0.5)
    q = ec.wrap(math.exp, gradient=lambda u: [math.exp(u)])(x)
    assert q.value == math.exp(2.0) and q.sharp == {"x0": math.exp(2.0) * 0.5}


@pytest.mark.parametrize("kw", [{}, {"gradient": lambda u: [2.0]}, {"hessian": lambda u: [[0.0]]}])
def test_certified_wrap_refuses_numerical_derivatives(kw):
    x = ec.Model(order=2, certified=True).input(2.0, std=0.5, bias=0.0)
    with pytest.raises(ec.UncertifiedError):
        ec.wrap(lambda u: 2.0 * u, **kw)(x)


def test_certified_wrap_refuses_a_number_that_is_not_a_float():
    x = ec.Model(order=1, certified=True).input(2.0, std=0.5)
    with pytest.raises(ec.UncertifiedError):
        ec.wrap(lambda u: F(1, 3), gradient=lambda u: [1.0])(x)
    with pytest.raises(ec.UncertifiedError):
        ec.wrap(lambda u: 1.0, gradient=lambda u: [F(1, 3)])(x)


# --- values that the default mode does not round correctly -------------------------------------------------------------
def test_certified_values_are_correctly_rounded_where_libm_is_not_required_to_be():
    """A few hundred random arguments per function: the certified value always equals the oracle (the platform's
    libm may differ by one unit in the last place)."""
    r = np.random.default_rng(5)
    m = ec.Model(order=1, certified=True)
    for name in ("exp", "sin", "cos", "tan", "atan", "tanh", "erf", "log10", "asinh", "sinh"):
        vals = [_DOMAIN[name](r) for _ in range(100)]
        X = m.input_array(vals, std=0.0)
        got = getattr(ec, name)(X).values.tolist()
        for v, g in zip(vals, got):
            assert g == _rn(_derivs(name, v)[0]), (name, v)


# --- outputs far below the smallest float: zero, with the sign of the exact value -------------------------------------
def _sign(v):
    return math.copysign(1.0, v)


@pytest.mark.parametrize("case", ["exp", "exp_moderate", "expm1", "tanh", "erf", "erfc", "pow_far", "pow_moderate",
                                  "pow_k"])
def test_certified_outputs_far_below_the_smallest_float_have_the_sign_of_the_exact_value(case):
    """e^(−10^6), the derivatives of tanh at 10^5 or of erf at 300, x ** y near 2^-100000: each output rounds to zero,
    with the sign of the exact value, at once (each factor such as e^y is bounded relative to its own scale 2^k, never
    to an absolute precision that would have to reach 2^-100000)."""
    m = ec.Model(order=2, certified=True)
    t = m.input(0.0, std=1.0, bias=0.0)
    neg = -0.5 * t                                    # a shared error of negative coefficient
    if case in ("exp", "exp_moderate", "expm1"):
        x = m.input(-1e6 if case != "exp_moderate" else -800.0, std=0.0) + neg
        q = _timed(lambda: (ec.expm1 if case == "expm1" else ec.exp)(x))
        signs = [(q.value, -1.0 if case == "expm1" else 1.0), (q.sharp, -1.0), (q.bias, 1.0)]
        if case == "expm1":
            assert q.value == -1.0
            signs = signs[1:]
    elif case == "tanh":
        q = _timed(lambda: ec.tanh(m.input(1e5, std=0.0) + neg))
        assert q.value == 1.0
        signs = [(q.sharp, -1.0), (q.bias, -1.0)]            # ½ f″ Γ = −tanh·sech²·Γ
    elif case in ("erf", "erfc"):
        q = _timed(lambda: getattr(ec, case)(m.input(300.0, std=0.0) + neg))
        assert q.value == (1.0 if case == "erf" else 0.0)
        s = 1.0 if case == "erf" else -1.0
        signs = [(q.sharp, -s), (q.bias, -s)]                # f′ = ±G, ½ f″ Γ = ∓x G Γ
    elif case == "pow_k":
        q = _timed(lambda: (m.input(0.5, std=0.0) + 2.0**-60 * t) ** 120001)
        signs = [(q.value, 1.0), (q.sharp, 1.0), (q.bias, 1.0)]
    else:
        y0 = 100000.0 if case == "pow_far" else 2000.5
        q = _timed(lambda: m.input(0.5, std=0.0) ** (m.input(y0, std=0.0) + t))
        signs = [(q.value, 1.0), (q.sharp, -1.0), (q.bias, 1.0)]   # f_y = V ln 0.5 < 0, ½ f_yy Γ = ½ V ln² 0.5 Γ
    for v, sg in signs:
        if not isinstance(v, float):                  # a sharp: a coefficient that rounds to zero is not stored
            assert dict(v) == {} or (len(v) == 1 and _sign(next(iter(v.values()))) == sg), (case, v)
            continue
        assert v == 0.0 and _sign(v) == sg, (case, v, sg)


# --- terms far below the smallest float, of opposite signs ------------------------------------------------------------
@pytest.mark.parametrize("case", ["tanh_far", "tanh_near", "pow_far", "pow_far_bias"])
def test_certified_outputs_far_below_with_terms_of_opposite_signs(case):
    """Below 2^-(2^16), the terms of an output that share one scale (sech² and tanh·sech²; x^y, x^y ln x, x^y ln² x)
    may have opposite signs: the sign of their sum is decided from their bounds, not refused; where the bias of tanh
    is A·sech²·(1 − tanh x) (A = Γ), it comes at once, not after about 2.9 x bits."""
    m = ec.Model(order=2, certified=True)
    t = m.input(0.0, std=1.0, bias=0.0)
    if case == "tanh_far":
        x = m.input(30000.0, std=0.1, bias=0.01)
        _expect(lambda: _timed(lambda: ec.tanh(x), 2.0), _unary_oracle("tanh", x))
    elif case == "tanh_near":
        x = m.input(12000.0, std=0.125, bias=2.0**-6)          # A = Γ: the bias is Γ sech² (1 − tanh x) > 0
        _expect(lambda: _timed(lambda: ec.tanh(x), 2.0), _unary_oracle("tanh", x))
    else:
        x = m.input(0.5, std=0.0) + 0.001 * t
        y = m.input(1e5, std=0.0, bias=0.25 if case == "pow_far_bias" else 0.0) + t
        _expect(lambda: _timed(lambda: x**y, 2.0), _binary_oracle("pow", x, y))


def test_certified_wrap_refuses_an_integer_beyond_the_floats_by_name():
    x = ec.Model(order=1, certified=True).input(2.0, std=0.5)
    with pytest.raises(ec.NonFiniteError):
        ec.wrap(lambda u: 10**400, gradient=lambda u: [1.0])(x)
    with pytest.raises(ec.NonFiniteError):
        ec.wrap(lambda u: 1.0, gradient=lambda u: [10**400])(x)


def test_certified_output_with_terms_on_both_sides_of_the_tiny_threshold():
    """tanh at 22 709.8, A = −Γ: the bias −2Γ sech² + Γ sech² (1 − tanh x) has a term near 2^-65527, bounded, and one
    near 2^-131054, below the threshold; the bound of the latter must not hide the sign of the former."""
    m = ec.Model(order=2, bias_breakdown=True, certified=True)
    sd = 0.2643406885507958
    x = m.input(22709.8119247029, std=sd, bias=-0.06987599962350882)
    _expect(lambda: _timed(lambda: ec.tanh(x), 2.0), _unary_oracle("tanh", x))
