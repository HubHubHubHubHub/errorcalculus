"""G41, the certified mode, for the rational rules and log: x·y, x/y, x/c, c/x, x**k (k an integer), sum, mean,
matmul, dot and log, on quantities and on arrays. Every output (value, each coefficient of the sharp, bias, each term
of the bias breakdown) is the floating-point number nearest to the exact value of the rule of the operation, its
operands taken as exact; an output beyond the largest float raises ``NonFiniteError``.

Oracles, independent of the library. The rule of f(x, y) at the nominal values, from the exact partial derivatives
(fractions.Fraction): x♯ ↦ f_x x♯ + f_y y♯, A ↦ f_x A[x] + f_y A[y] + ½ (f_xx Γ[x] + 2 f_xy Γ[x, y] + f_yy Γ[y]),
β ↦ f_x β_x + f_y β_y, κ_s ↦ f_x κ_x,s + f_y κ_y,s + ½ (f_xx x♯_s² + 2 f_xy x♯_s y♯_s + f_yy y♯_s²); a sum and a
matrix product as sums of such terms; each result rounded once by ``float(Fraction)`` (a correctly rounded division of
integers). The value of log: ``decimal`` at 320 significant digits (its ``ln`` is correctly rounded), converted by
``float`` (correctly rounded from the decimal string)."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction as F

import numpy as np
import pytest

import errorcalculus as ec


# --- exact data of a scalar quantity, and the rules -----------------------------------------------------------------
def _qdata(q):
    """(value, {source: sharp}, bias or None, {group: β}, {source: κ}) as exact rationals."""
    if not isinstance(q, ec.Quantity):
        return F(q), {}, F(0), {}, {}
    return (F(q._v), {s: F(c) for s, c in q._s.items()}, None if q._a is None else F(q._a),
            {g: F(c) for g, c in (q._beta or {}).items()}, {s: F(c) for s, c in (q._kappa or {}).items()})


def _rule(X, Y, fx, fy, fxx, fxy, fyy):
    """(sharp, bias, β, κ) of f(x, y) from the exact derivatives (Y may be None: one argument)."""
    _, Sx, Ax, Bx, Kx = X
    Sy, Ay, By, Ky = ({}, F(0), {}, {}) if Y is None else Y[1:]
    srcs = set(Sx) | set(Sy)
    S = {s: fx * Sx.get(s, 0) + fy * Sy.get(s, 0) for s in srcs}
    if Ax is None or Ay is None:                       # first order (a number has bias 0 at either order)
        return S, None, None, None
    gxx = sum((c * c for c in Sx.values()), F(0))
    gxy = sum((c * Sy.get(s, 0) for s, c in Sx.items()), F(0))
    gyy = sum((c * c for c in Sy.values()), F(0))
    A = fx * Ax + fy * Ay + (fxx * gxx + 2 * fxy * gxy + fyy * gyy) / 2
    B = {g: fx * Bx.get(g, 0) + fy * By.get(g, 0) for g in set(Bx) | set(By)}
    K = {}
    for s in srcs | set(Kx) | set(Ky):
        u, w = Sx.get(s, F(0)), Sy.get(s, F(0))
        K[s] = fx * Kx.get(s, 0) + fy * Ky.get(s, 0) + (fxx * u * u + 2 * fxy * u * w + fyy * w * w) / 2
    return S, A, B, K


def _add(P, Q):
    """Sum of two (value, sharp, bias, β, κ)."""
    v = P[0] + Q[0]
    S = {s: P[1].get(s, 0) + Q[1].get(s, 0) for s in set(P[1]) | set(Q[1])}
    if P[2] is None:
        return v, S, None, None, None
    return (v, S, P[2] + Q[2], {g: P[3].get(g, 0) + Q[3].get(g, 0) for g in set(P[3]) | set(Q[3])},
            {s: P[4].get(s, 0) + Q[4].get(s, 0) for s in set(P[4]) | set(Q[4])})


def _scaled(P, c):
    return (P[0] * c, {s: v * c for s, v in P[1].items()}, None if P[2] is None else P[2] * c,
            None if P[3] is None else {g: v * c for g, v in P[3].items()},
            None if P[4] is None else {s: v * c for s, v in P[4].items()})


def _mul(X, Y):
    return (X[0] * Y[0],) + _rule(X, Y, Y[0], X[0], F(0), F(1), F(0))


def _div(X, Y):
    x, y = X[0], Y[0]
    return (x / y,) + _rule(X, Y, 1 / y, -x / y**2, F(0), -1 / y**2, 2 * x / y**3)


def _pow(X, k):
    x = X[0]
    if k == 0:
        return F(1), {}, (None if X[2] is None else F(0)), {}, {}
    return (x**k,) + _rule(X, None, k * x ** (k - 1), F(0), k * (k - 1) * x ** (k - 2) if k != 1 else F(0), F(0), F(0))


def _log_value(x: float) -> float:
    with localcontext() as ctx:
        ctx.prec = 320
        return float(Decimal(x).ln())


def _log(X, xf):
    x = X[0]
    return (_log_value(xf),) + _rule(X, None, 1 / x, F(0), -1 / x**2, F(0), F(0))


# --- rounding and comparison ------------------------------------------------------------------------------------------
def _rn(x):
    if isinstance(x, float):
        return x
    try:
        return float(x)
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def _outputs(P):
    v, S, A, B, K = P
    out = [v] + list(S.values())
    if A is not None:
        out += [A] + list(B.values()) + list(K.values())
    return out


def _overflows(P) -> bool:
    return any(math.isinf(_rn(t)) for t in _outputs(P))


def _same(got, exact) -> bool:
    return got == _rn(exact)


def _check(q, P):
    """q (a Quantity) against the exact (value, sharp, bias, β, κ) P."""
    v, S, A, B, K = P
    assert _same(q._v, v), ("value", q._v, v)
    for s in set(S) | set(q._s):
        assert _same(q._s.get(s, 0.0), S.get(s, F(0))), ("sharp", s, q._s.get(s), S.get(s))
    if A is None:
        assert q._a is None
        return
    assert _same(q._a, A), ("bias", q._a, A)
    if q._beta is not None:
        for g in set(B) | set(q._beta):
            assert _same(q._beta.get(g, 0.0), B.get(g, F(0))), ("beta", g)
        for s in set(K) | set(q._kappa):
            assert _same(q._kappa.get(s, 0.0), K.get(s, F(0))), ("kappa", s, q._kappa.get(s), K.get(s))


def _expect(op, P):
    """op() is refused (NonFiniteError) when an output of the exact rule overflows; otherwise it is checked."""
    if _overflows(P):
        with pytest.raises(ec.NonFiniteError):
            op()
        return None
    q = op()
    _check(q, P)
    return q


# --- generators ---------------------------------------------------------------------------------------------------------
def _model(r):
    order = int(r.integers(1, 3))
    bb = order == 2 and bool(r.integers(0, 2))
    return ec.Model(order=order, bias_breakdown=bb, certified=True)


def _number(r, E, positive=False):
    if r.uniform() < 0.4:
        m = float(r.integers(1, 9))
    else:
        m = float(r.uniform(0.5, 1.0))
    if not positive and r.uniform() < 0.5:
        m = -m
    return math.ldexp(m, int(r.integers(-E, E + 1)))


def _scalar(r, m, t, E, positive=False):
    """An input with a random error (sometimes none), plus sometimes c·t for a shared source t (certified operations)."""
    v = _number(r, E, positive)
    e = math.frexp(v)[1]
    sd = math.ldexp(float(r.uniform(0.5, 1.0)), e - int(r.integers(1, 40))) if r.uniform() < 0.7 else 0.0
    kw = {}
    if m.order == 2:
        kw["bias"] = math.ldexp(float(r.uniform(-1, 1)), e - 10) if r.uniform() < 0.6 else 0.0
    q = m.input(v, std=sd, **kw)
    if r.uniform() < 0.6:
        q = q + math.ldexp(float(r.integers(1, 5)), e - int(r.integers(0, 60))) * t
    return q


def _array(r, m, t, E, shape, positive=False):
    v = np.array([_number(r, E, positive) for _ in range(int(np.prod(shape)))]).reshape(shape)
    e = np.frexp(v)[1]
    sd = np.where(r.uniform(size=shape) < 0.7, np.ldexp(r.uniform(0.5, 1.0, shape), e - r.integers(1, 40, shape)), 0.0)
    kw = {}
    if m.order == 2:
        kw["bias"] = np.where(r.uniform(size=shape) < 0.6, np.ldexp(r.uniform(-1, 1, shape), e - 10), 0.0)
    q = m.input_array(v, std=sd, **kw)
    if r.uniform() < 0.7:
        c = np.where(r.uniform(size=shape) < 0.6, np.ldexp(r.integers(1, 5, shape).astype(float),
                                                            e - r.integers(0, 60, shape)), 0.0)
        q = q + c * t
    return q


def _shared(m):
    return m.input(0.0, std=1.0, **({"bias": 0.0} if m.order == 2 else {}))


def _scales(r):
    return int(r.choice([3, 3, 200, 500]))


# --- scalar quantities ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(60))
def test_certified_scalar_rules_are_the_rounding_of_the_exact_rule(seed):
    r = np.random.default_rng(seed)
    m = _model(r)
    t = _shared(m)
    E = _scales(r)
    x, y = _scalar(r, m, t, E), _scalar(r, m, t, E)
    c = _number(r, E)
    X, Y, C = _qdata(x), _qdata(y), _qdata(c)
    _expect(lambda: x * y, _mul(X, Y))
    _expect(lambda: y * x, _mul(Y, X))
    _expect(lambda: x / y, _div(X, Y))
    _expect(lambda: x / c, _div(X, C))
    _expect(lambda: c / x, _div(C, X))
    _expect(lambda: x * x, _mul(X, X))
    for k in (-3, -2, -1, 0, 1, 2, 3, 5):
        _expect(lambda: x**k, _pow(X, k))
    _expect(lambda: x**2.0, _pow(X, 2))
    _expect(lambda: np.square(x), _pow(X, 2))
    xp = _scalar(r, m, t, E, positive=True)
    _expect(lambda: ec.log(xp), _log(_qdata(xp), xp.value))
    _expect(lambda: np.log(xp), _log(_qdata(xp), xp.value))


def test_certified_product_keeps_the_digits_that_two_roundings_lose():
    """x = a + a t, y = a − t with a = 1 + 2^-52 and a shared source t: (xy)♯_t = a·a − a = 2^-52 + 2^-104 exactly, a
    float. The default mode rounds a·a first (to 1 + 2^-51) and returns 2^-52; the certified mode returns the exact
    value."""
    a = 1.0 + 2.0**-52
    got = []
    for cert in (True, False):
        m = ec.Model(order=2, bias_breakdown=True, certified=cert)
        t = m.input(0.0, std=1.0, bias=0.0)
        x = a + a * t
        y = a - t
        q = x * y
        (sid,) = t._s
        got.append(q._s[sid])
        if cert:
            _check(q, _mul(_qdata(x), _qdata(y)))
    assert got == [2.0**-52 + 2.0**-104, 2.0**-52]


def test_x_times_an_errorless_quantity_is_certified_and_agrees_with_the_array_path():
    """S07e left x * c_q refused for a scalar quantity c_q without error, while the array path certified it."""
    m = ec.Model(order=2, bias_breakdown=True, certified=True)
    x = m.input(1.1, std=0.3, bias=0.01)
    t = m.input(0.0, std=1.0, bias=0.0)
    cq = (x - x) + 2.0**-3 * 5.0               # errorless (exact zero sharp and bias), certified
    y = x + 0.7 * t
    q = y * cq
    a = ec.array([y]) * ec.array([cq])
    assert q._v == a.values[0] and q._a == a.bias[0]
    assert {s: c for s, c in q._s.items()} == {int(s): c for s, c in zip(a._sup.tolist(), a._S[0].tolist()) if c}
    _check(q, _mul(_qdata(y), _qdata(cq)))


# --- arrays ---------------------------------------------------------------------------------------------------------------
def _elem(qa, idx):
    return qa[idx] if isinstance(qa, ec.QuantityArray) else qa


@pytest.mark.parametrize("seed", range(40))
def test_certified_array_rules_are_the_rounding_of_the_exact_rule(seed):
    r = np.random.default_rng(1000 + seed)
    m = _model(r)
    t = _shared(m)
    E = _scales(r)
    n, p = int(r.integers(1, 4)), int(r.integers(1, 4))
    X, Y = _array(r, m, t, E, (n, p)), _array(r, m, t, E, (n, p))
    y1 = _array(r, m, t, E, (p,))
    c = np.array([_number(r, E) for _ in range(p)])
    s = _scalar(r, m, t, E)
    Xp = _array(r, m, t, E, (n, p), positive=True)
    cases = [
        (lambda: X * Y, lambda i: _mul(_qdata(X[i]), _qdata(Y[i]))),
        (lambda: X * y1, lambda i: _mul(_qdata(X[i]), _qdata(y1[i[-1]]))),
        (lambda: s * X, lambda i: _mul(_qdata(s), _qdata(X[i]))),
        (lambda: X / Y, lambda i: _div(_qdata(X[i]), _qdata(Y[i]))),
        (lambda: X / y1, lambda i: _div(_qdata(X[i]), _qdata(y1[i[-1]]))),
        (lambda: X / c, lambda i: _div(_qdata(X[i]), _qdata(float(c[i[-1]])))),
        (lambda: c / X, lambda i: _div(_qdata(float(c[i[-1]])), _qdata(X[i]))),
        (lambda: X / 3.0, lambda i: _div(_qdata(X[i]), _qdata(3.0))),
        (lambda: X**2, lambda i: _pow(_qdata(X[i]), 2)),
        (lambda: X**-1, lambda i: _pow(_qdata(X[i]), -1)),
        (lambda: X**3.0, lambda i: _pow(_qdata(X[i]), 3)),
        (lambda: np.square(X), lambda i: _pow(_qdata(X[i]), 2)),
        (lambda: np.multiply(X, Y), lambda i: _mul(_qdata(X[i]), _qdata(Y[i]))),
        (lambda: ec.log(Xp), lambda i: _log(_qdata(Xp[i]), float(Xp.values[i]))),
        (lambda: np.log(Xp), lambda i: _log(_qdata(Xp[i]), float(Xp.values[i]))),
    ]
    for op, oracle in cases:
        Ps = {i: oracle(i) for i in np.ndindex(n, p)}
        if any(_overflows(P) for P in Ps.values()):
            with pytest.raises(ec.NonFiniteError):
                op()
            continue
        res = op()
        assert res.shape == (n, p)
        for i, P in Ps.items():
            _check(res[i], P)


def test_certified_power_with_an_integer_array_of_exponents():
    m = ec.Model(order=2, certified=True)
    X = m.input_array([1.5, -2.25, 3.0], std=[0.25, 0.5, 0.0], bias=[0.0, 0.125, 0.5])
    res = X ** np.array([2, -1, 0])
    for i, k in enumerate((2, -1, 0)):
        _check(res[i], _pow(_qdata(X[i]), k))


# --- sums, means, products of matrices ---------------------------------------------------------------------------
def _sum_of(items):
    tot = None
    for q in items:
        d = _qdata(q)
        tot = d if tot is None else _add(tot, d)
    return tot


@pytest.mark.parametrize("seed", range(30))
def test_certified_sum_and_mean_are_the_rounding_of_the_exact_sum(seed):
    r = np.random.default_rng(2000 + seed)
    m = _model(r)
    t = _shared(m)
    E = _scales(r)
    n, p = int(r.integers(1, 5)), int(r.integers(1, 5))
    X = _array(r, m, t, E, (n, p))
    elems = [[X[i, j] for j in range(p)] for i in range(n)]
    allq = [q for row in elems for q in row]
    _expect(lambda: X.sum(), _sum_of(allq))
    _expect(lambda: np.sum(X), _sum_of(allq))
    _expect(lambda: X.mean(), _scaled(_sum_of(allq), F(1, n * p)))
    _expect(lambda: np.mean(X), _scaled(_sum_of(allq), F(1, n * p)))
    S0 = X.sum(axis=0)
    for j in range(p):
        _check(S0[j], _sum_of([elems[i][j] for i in range(n)]))
    M1 = X.mean(axis=1)
    for i in range(n):
        _check(M1[i], _scaled(_sum_of(elems[i]), F(1, p)))


@pytest.mark.parametrize("order, breakdown", [(1, False), (2, False), (2, True)])
def test_certified_reductions_of_an_array_of_dimension_0(order, breakdown):
    """One element: every reduction gives this quantity, whose errors are already floats, without any rounding."""
    m = ec.Model(order=order, certified=True, bias_breakdown=breakdown)
    second = {"bias": 0.01} if order == 2 else {}
    x, y = m.input(0.7, std=0.05, name="x", **second), m.input(0.3, std=0.02, name="y")
    for q in (x, x * y, x * 0.0, m.input(5e-324, std=0.1)):
        a = ec.array(q)
        assert a.shape == ()
        for f in (a.sum, a.mean, a.max, a.min, lambda: np.sum(a), lambda: np.mean(a), lambda: np.max(a), lambda: a.cumsum()[0],
                  lambda: a.sum(axis=()), lambda: a.mean(axis=())):
            r = f()
            assert isinstance(r, ec.Quantity) and r == q
            assert (r.value, r.std, ec.contributions(r)) == (q.value, q.std, ec.contributions(q))
            assert ec.gamma(r, x) == ec.gamma(q, x) and ec.gamma(r, y) == ec.gamma(q, y)
            if order == 2:
                assert r.bias == q.bias and r.summary().assumed_zero_bias == q.summary().assumed_zero_bias
            if breakdown:
                assert ec.contributions(r, kind="bias") == ec.contributions(q, kind="bias")


def test_certified_sum_keeps_small_terms_that_cancel_large_ones():
    """[2^60, 1, −2^60]: the float sum loses the 1 (pairwise or not); the certified sum is exactly 1, and so are its
    sharp and bias."""
    m = ec.Model(order=2, certified=True)
    X = m.input_array([2.0**60, 1.0, -(2.0**60)], std=[2.0**40, 1.0, 2.0**40], bias=[2.0**50, 0.5, -(2.0**50)])
    s = X.sum()
    assert s.value == 1.0 and s.bias == 0.5
    assert np.mean(X).value == _rn(F(1, 3))


def _matmul_oracle(A, B):
    """[[Σ_k a_ik b_kj]] for A (n, m) and B (m, p) as nested lists of quantities or numbers."""
    n, mm, p = len(A), len(B), len(B[0])
    out = {}
    for i in range(n):
        for j in range(p):
            tot = None
            for k in range(mm):
                d = _mul(_qdata(A[i][k]), _qdata(B[k][j]))
                tot = d if tot is None else _add(tot, d)
            out[i, j] = tot
    return out


def _rows(Q):
    if isinstance(Q, ec.QuantityArray):
        return [[Q[i, j] for j in range(Q.shape[1])] for i in range(Q.shape[0])]
    return np.asarray(Q, dtype=float).tolist()


@pytest.mark.parametrize("seed", range(30))
def test_certified_matmul_and_dot_are_the_rounding_of_the_exact_rule(seed):
    r = np.random.default_rng(3000 + seed)
    m = _model(r)
    t = _shared(m)
    E = int(r.choice([3, 3, 150, 300]))
    n, k, p = (int(v) for v in r.integers(1, 4, 3))
    A = _array(r, m, t, E, (n, k))
    B = _array(r, m, t, E, (k, p))
    c = np.array([[_number(r, E) for _ in range(p)] for _ in range(k)])
    u, w = _array(r, m, t, E, (k,)), _array(r, m, t, E, (k,))
    both = lambda res, i, j: res[i, j]  # noqa: E731
    for op, left, right, shape, at in [
        (lambda: A @ B, _rows(A), _rows(B), (n, p), both),
        (lambda: np.matmul(A, B), _rows(A), _rows(B), (n, p), both),
        (lambda: np.dot(A, B), _rows(A), _rows(B), (n, p), both),
        (lambda: A @ c, _rows(A), c.tolist(), (n, p), both),
        (lambda: A @ u, _rows(A), [[u[i]] for i in range(k)], (n,), lambda res, i, j: res[i]),
        (lambda: u @ B, [[u[i] for i in range(k)]], _rows(B), (p,), lambda res, i, j: res[j]),
    ]:
        O = _matmul_oracle(left, right)
        if any(_overflows(P) for P in O.values()):
            with pytest.raises(ec.NonFiniteError):
                op()
            continue
        res = op()
        assert res.shape == shape
        for (i, j), P in O.items():
            _check(at(res, i, j), P)
    O = _matmul_oracle([[u[i] for i in range(k)]], [[w[i]] for i in range(k)])[0, 0]
    _expect(lambda: np.dot(u, w), O)
    _expect(lambda: u @ w, O)


# --- log --------------------------------------------------------------------------------------------------------------------
_LOG_POINTS = ([1.0, 2.0, 0.5, 4.0, math.e, 10.0, 0.1, 1e-300, 1e300, 5e-324, 2.0**-1074, 2.0**-1022, 2.0**1023,
                1.7976931348623157e308, 2.2250738585072014e-308, 1.0 + 2.0**-52, 1.0 - 2.0**-53, 1.0 + 2.0**-30,
                1.0 - 2.0**-30, math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.7071067811865476, 0.7071067811865475,
                1.4142135623730951, 1.4142135623730950]
               + [math.ldexp(1.0, e) for e in range(-1074, 1024, 37)]
               + [1.0 + k * 2.0**-52 for k in range(1, 40)] + [1.0 - k * 2.0**-53 for k in range(1, 40)])


def test_certified_log_value_is_correctly_rounded():
    m = ec.Model(order=1, certified=True)
    r = np.random.default_rng(7)
    pts = list(_LOG_POINTS) + [math.ldexp(float(r.uniform(0.5, 1.0)), int(r.integers(-1074, 1025))) for _ in range(400)]
    pts = [v for v in pts if v > 0.0 and math.isfinite(v)]
    X = m.input_array(np.array(pts), std=0.0)
    got = ec.log(X).values
    for v, g in zip(pts, got.tolist()):
        assert g == _log_value(v), (v, g, _log_value(v))
        assert ec.log(m.input(v, std=0.0)).value == g


def test_certified_log_refuses_the_domain_as_the_default_mode():
    m = ec.Model(order=2, certified=True)
    with pytest.raises(ec.DomainError):
        ec.log(m.input(0.0, std=1.0, bias=0.0))
    with pytest.raises(ec.DomainError):
        ec.log(m.input_array([1.0, -2.0], std=1.0, bias=0.0))


# --- what stays refused, budgets, the default mode --------------------------------------------------------------------------
def test_certified_mode_still_refuses_wrap_without_its_derivatives():
    m = ec.Model(order=2, bias_breakdown=True, certified=True)
    x = m.input(2.0, std=0.5, bias=0.25)
    for f in [lambda: ec.wrap(lambda u: 2.0 * u)(x), lambda: ec.wrap(lambda u: 2.0 * u, gradient=lambda u: [2.0])(x)]:
        with pytest.raises(ec.UncertifiedError):
            f()


def test_certified_power_with_a_large_integer_exponent_is_computed_not_refused():
    """x ** k is computed from the exact integer x^k while it stays short; beyond, from bounds of e^(k ln|x|) (x^k is
    then a rational whose odd part has far more than 54 bits: never a float nor halfway between two, so the bounds
    separate). Either way the outputs are the floats nearest to the exact rule, in seconds at most."""
    import mpmath as mp

    m = ec.Model(order=2, certified=True)
    for v, k in [(1.0 + 2.0**-52, 10**7), (-(1.0 + 2.0**-52), 10**7 + 1), (1.0 - 2.0**-53, -(10**9)), (3.0, 600)]:
        x = m.input(v, std=1e-3, bias=2.0**-20)
        q = x ** k
        with mp.workprec(4000):
            X = mp.mpf(v)
            f = X ** k
            d1 = k * X ** (k - 1)
            d2 = k * (k - 1) * X ** (k - 2)
            assert q.value == float(f)
            (sh,) = q.sharp.values()
            assert sh == float(d1 * mp.mpf(1e-3))
            assert q.bias == float(d1 * mp.mpf(2.0**-20) + d2 / 2 * mp.mpf(1e-3) ** 2)


def test_certified_power_of_many_elements_beyond_the_budget_of_one_operation():
    """4 400 elements whose exact x^80 has about 4 000 bits each (18 million together, beyond the budget of a single
    exact computation): computed exactly, in parts."""
    r = np.random.default_rng(3)
    v = 1.0 + np.floor(r.uniform(0.0, 1.0, size=4400) * 2.0**52) * 2.0**-52
    v = np.where(np.floor(v * 2.0**52) % 2 == 0, v + 2.0**-52, v)          # odd 53-bit integers: 53 bits each
    X = ec.Model(order=1, certified=True).input_array(v, std=0.0)
    got = (X ** 80).values
    for i in range(0, 4400, 211):
        assert got[i] == float(F(v[i]) ** 80)


def test_certified_division_by_a_number_that_is_not_a_float_is_refused():
    x = ec.Model(order=2, certified=True).input(3.0, std=1.0, bias=0.5)
    with pytest.raises(ec.UncertifiedError):
        x / F(1, 3)
    with pytest.raises(ec.UncertifiedError):
        (2**53 + 1) / x
    assert (x / F(1, 4)).value == 12.0


def test_certified_overflow_is_refused_not_infinite():
    m = ec.Model(order=1, certified=True)
    x = m.input(2.0**600, std=2.0**590)
    with pytest.raises(ec.NonFiniteError):
        x * x
    with pytest.raises(ec.NonFiniteError):
        m.input_array([2.0**600, 1.0], std=1.0) @ m.input_array([2.0**600, 1.0], std=1.0)


# --- operands that are not floating-point numbers, through every path -------------------------------------------------
_BIG = 2**53 + 1  # an integer that is not a float: rounding it first, then operating, rounds twice


def test_certified_numpy_ufuncs_refuse_a_number_that_is_not_a_float():
    """np.true_divide(x, c) and the other ufuncs reach the scalar engine through their own conversion of c: it must
    not round c before the certified operation (a double rounding, wrong in the last bit)."""
    x = ec.Model(order=2, certified=True).input(1.0, std=0.5, bias=0.25)
    for f in [lambda: np.true_divide(x, F(3, 11)), lambda: np.true_divide(F(3, 11), x),
              lambda: np.true_divide(x, _BIG), lambda: np.true_divide(_BIG, x), lambda: np.multiply(x, F(1, 3)),
              lambda: np.multiply(_BIG, x), lambda: np.add(x, _BIG), lambda: np.subtract(F(1, 3), x),
              lambda: np.divide(x, np.array(F(1, 3), dtype=object))]:
        with pytest.raises(ec.UncertifiedError):
            f()
    assert np.true_divide(x, F(1, 4)).value == 4.0
    assert np.multiply(x, 2**53).value == 2.0**53
    y = ec.Model(order=2).input(1.0, std=0.5, bias=0.25)  # the default mode rounds the number once, as before
    assert np.true_divide(y, F(3, 11)).value == 1.0 / float(F(3, 11))


def test_certified_arrays_refuse_an_integer_just_beyond_two_to_the_53():
    a = ec.Model(order=2, certified=True).input_array([1.5, 2.5], std=0.25, bias=0.125)
    for f in [lambda: a / _BIG, lambda: _BIG / a, lambda: a / -_BIG, lambda: a * _BIG, lambda: a + _BIG,
              lambda: a * np.array([_BIG, 1], dtype=np.int64), lambda: a @ np.array([_BIG, 1], dtype=np.int64)]:
        with pytest.raises(ec.UncertifiedError):
            f()
    assert (a * 2**53).values.tolist() == [1.5 * 2.0**53, 2.5 * 2.0**53]
    assert (a * np.array([-(2**53), 1], dtype=np.int64)).values.tolist() == [-1.5 * 2.0**53, 2.5]


def test_certified_operations_refuse_a_non_finite_number_with_a_library_error():
    m = ec.Model(order=2, certified=True)
    x = m.input(3.0, std=0.5, bias=0.25)
    a = m.input_array([1.5, 2.5], std=0.25, bias=0.125)
    inf, nan = math.inf, math.nan
    for f in [lambda: x / inf, lambda: inf / x, lambda: x / nan, lambda: nan / x, lambda: x * inf, lambda: x + nan,
              lambda: np.true_divide(x, inf), lambda: a / inf, lambda: inf / a, lambda: a / nan,
              lambda: a / np.array([inf, 1.0]), lambda: a @ np.array([inf, 1.0]), lambda: np.array([inf, 1.0]) @ a,
              lambda: a * x * np.array([inf, 1.0])]:
        with pytest.raises(ec.NonFiniteError):
            f()


def test_certified_power_of_an_array_of_large_exponents_is_quick():
    """An array of distinct large exponents (exact powers of millions of bits together) is computed from bounds, in
    well under two seconds, never by forming the integers."""
    import time

    import mpmath as mp

    a = ec.Model(order=1, certified=True).input_array([1.0 + 2.0**-52] * 6, std=1e-3)
    t0 = time.perf_counter()
    got = (a ** np.arange(300000, 300006)).values
    assert time.perf_counter() - t0 < 2.0
    with mp.workprec(2000):
        assert got.tolist() == [float(mp.mpf(1.0 + 2.0**-52) ** k) for k in range(300000, 300006)]
