"""G41, the certified mode (``Model(certified=True)``): every output of a certified operation (value, each coefficient of
the sharp, bias, each term of the bias breakdown) is the floating-point number nearest to the exact value of the rule
of that operation, its operands taken as exact; every other operation raises ``UncertifiedError``.

Oracles, independent of the library: exact rationals (``fractions.Fraction``), rounded once by ``float(Fraction)``
(a correctly rounded division of integers). ``linalg.solve``: Gaussian elimination on rationals and the rules
x♯ = a⁻¹(b♯ − a♯x), A[x] = a⁻¹(A[b] − A[a]x − Σ_s a♯_s x♯_s). ``linalg.det``: no inverse at all, the expansion of
det(a + tX) by rows, det(a + tX) = Σ_S t^|S| det(a with the rows of S taken from X): d♯_s = Σ_i det(a; row i from a♯_s),
A[det a] = Σ_i det(a; row i from A[a]) + Σ_s Σ_{i<j} det(a; rows i, j from a♯_s)."""

import math
import pickle
from fractions import Fraction as F
from itertools import combinations

import numpy as np
import pytest

import errorcalculus as ec


# --- oracles -----------------------------------------------------------------------------------------------------------
def _fdet(M):
    M = [list(r) for r in M]
    n = len(M)
    d = F(1)
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return F(0)
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
            d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            if M[r][c]:
                f = M[r][c] / M[c][c]
                M[r] = [u - f * v for u, v in zip(M[r], M[c])]
    return d


def _fsolve(a, B):
    """a⁻¹B for B a list of n rows of p rationals."""
    n, p = len(a), len(B[0])
    M = [list(a[i]) + list(B[i]) for i in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c] / M[c][c]
                M[r] = [u - f * v for u, v in zip(M[r], M[c])]
    return [[M[i][n + j] / M[i][i] for j in range(p)] for i in range(n)]


def _mm(a, X):
    return [[sum((a[i][k] * X[k][j] for k in range(len(X))), F(0)) for j in range(len(X[0]))] for i in range(len(a))]


def _sub(X, Y):
    return [[u - v for u, v in zip(rx, ry)] for rx, ry in zip(X, Y)]


def _rows(a, repl):
    return [list(repl[i]) if i in repl else list(a[i]) for i in range(len(a))]


def _data(q, two_d=True):
    """(values, {source: sharp}, bias, {group: B}, {source: K}) of a QuantityArray as exact rationals; vectors as
    columns."""
    def mat(X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        return [[F(v) for v in row] for row in X.tolist()]
    sh = {int(s): mat(q._S[..., j]) for j, s in enumerate(q._sup.tolist())}
    A = mat(q._A) if q._A is not None else None
    B = {int(g): mat(q._B[..., j]) for j, g in enumerate(q._bg.tolist())} if q._B is not None else None
    K = {int(s): mat(q._K[..., j]) for j, s in enumerate(q._sup.tolist())} if q._K is not None else None
    return mat(q._v), sh, A, B, K


def _rn(x):
    try:
        return float(x)
    except OverflowError:
        return math.inf if x > 0 else -math.inf


def _zero(n, p):
    return [[F(0)] * p for _ in range(n)]


def _oracle_solve(A, Bq):
    a, Sa, Aa, Ba, Ka = _data(A)
    b, Sb, Ab, Bb, Kb = _data(Bq)
    n, p = len(b), len(b[0])
    x = _fsolve(a, b)
    srcs = sorted(set(Sa) | set(Sb))
    xs = {s: _fsolve(a, _sub(Sb.get(s, _zero(n, p)), _mm(Sa.get(s, _zero(n, n)), x))) for s in srcs}
    out = {"x": x, "xs": xs}
    if Aa is not None:
        g = _zero(n, p)
        for s in srcs:
            if s in Sa:
                g = [[u + v for u, v in zip(r1, r2)] for r1, r2 in zip(g, _mm(Sa[s], xs[s]))]
        out["A"] = _fsolve(a, _sub(_sub(Ab, _mm(Aa, x)), g))
    if Ba is not None:
        groups = sorted(set(Ba) | set(Bb))
        out["B"] = {g_: _fsolve(a, _sub(Bb.get(g_, _zero(n, p)), _mm(Ba.get(g_, _zero(n, n)), x))) for g_ in groups}
        out["K"] = {s: _fsolve(a, _sub(_sub(Kb.get(s, _zero(n, p)), _mm(Ka.get(s, _zero(n, n)), x)),
                                       _mm(Sa.get(s, _zero(n, n)), xs[s]))) for s in srcs}
    return out


def _oracle_det(A):
    a, Sa, Aa, Ba, Ka = _data(A)
    n = len(a)

    def first(X):                       # Σ_i det(a; row i from X): the first derivative, without an inverse
        return sum((_fdet(_rows(a, {i: X[i]})) for i in range(n)), F(0))

    def second(X):                      # Σ_{i<j} det(a; rows i, j from X): ½ the second derivative
        return sum((_fdet(_rows(a, {i: X[i], j: X[j]})) for i, j in combinations(range(n), 2)), F(0))

    out = {"d": _fdet(a), "ds": {s: first(X) for s, X in Sa.items()}}
    if Aa is not None:
        curv = {s: second(X) for s, X in Sa.items()}
        out["A"] = first(Aa) + sum(curv.values(), F(0))
        if Ba is not None:
            out["B"] = {g: first(X) for g, X in Ba.items()}
            out["K"] = {s: first(Ka[s]) + curv[s] for s in Sa}
    return out


# --- generators --------------------------------------------------------------------------------------------------------
def _matrix(r, n, E):
    """A well-conditioned matrix in random units: (integers or 53-bit mantissas + diagonal) · 2^(row + column)."""
    base = np.where(r.uniform(size=(n, n)) < 0.5, r.integers(-7, 8, (n, n)).astype(float), r.uniform(-1, 1, (n, n)))
    base = np.where(r.uniform(size=(n, n)) < 0.3, 0.0, base) + (4.0 + r.uniform()) * np.eye(n)
    rs, cs = r.integers(-E, E + 1, n), r.integers(-E, E + 1, n)
    return np.ldexp(base, rs[:, None] + cs[None, :]), rs, cs


def _quantities(m, r, v, shared):
    """v (an array of floats) as inputs with random errors, plus ``shared``·t for a common source t (certified
    operations only: an array of numbers times a quantity, and a sum)."""
    E = np.frexp(np.where(v != 0, v, 1.0))[1]
    sd = np.where(r.uniform(size=v.shape) < 0.6, np.ldexp(np.abs(r.uniform(0.5, 1.0, v.shape)), E - r.integers(1, 40, v.shape)),
                  0.0)
    kw = {}
    if m.order == 2:
        kw["bias"] = np.where(r.uniform(size=v.shape) < 0.5, np.ldexp(r.uniform(-1, 1, v.shape), E - 10), 0.0)
    q = m.input_array(v, std=sd, **kw)
    if shared is not None:
        t = m.input(0.0, std=1.0, **({"bias": 0.0} if m.order == 2 else {}))
        q = q + shared * t
    return q


def _case(seed):
    r = np.random.default_rng(seed)
    order = int(r.integers(1, 3))
    bb = order == 2 and bool(r.integers(0, 2))
    m = ec.Model(order=order, bias_breakdown=bb, certified=True)
    E = int(r.choice([3, 150, 250]))
    n = int(r.integers(1, 5))
    av, rs, cs = _matrix(r, n, E)
    shared = None
    if r.integers(0, 2):
        shared = np.where(r.uniform(size=(n, n)) < 0.4, np.ldexp(r.integers(1, 5, (n, n)).astype(float),
                                                             rs[:, None] + cs[None, :] - int(r.integers(0, 60))), 0.0)
    return r, m, n, rs, _quantities(m, r, av, shared)


def _same(got, exact):
    return got == _rn(exact) and (got != 0.0 or exact == 0 or abs(exact) < F(2) ** -1075)


@pytest.mark.parametrize("seed", range(40))
def test_certified_det_is_the_rounding_of_the_exact_rule(seed):
    _, m, n, _, A = _case(seed)
    o = _oracle_det(A)
    outs = [o["d"], *o["ds"].values()] + ([o["A"]] if "A" in o else []) + list(o.get("B", {}).values()) \
        + list(o.get("K", {}).values())
    if any(math.isinf(_rn(v)) for v in outs) or abs(o["d"]) < F(2) ** -1022:
        with pytest.raises(ec.NonFiniteError):
            ec.linalg.det(A)
        return
    q = ec.linalg.det(A)
    assert _same(q.value, o["d"])
    for s, v in o["ds"].items():
        assert _same(q._s.get(s, 0.0), v), s
    assert set(q._s) <= set(o["ds"])
    if m.order == 2:
        assert _same(q.bias, o["A"])
    if m.bias_breakdown:
        for g, v in o["B"].items():
            assert _same(q._beta.get(g, 0.0), v)
        for s, v in o["K"].items():
            assert _same(q._kappa.get(s, 0.0), v)


@pytest.mark.parametrize("seed", range(40))
def test_certified_solve_is_the_rounding_of_the_exact_rule(seed):
    r, m, n, rs, A = _case(seed)
    vector = bool(r.integers(0, 2))
    p = 1 if vector else int(r.integers(1, 3))
    bv = np.ldexp(r.uniform(-1, 1, (n,) if vector else (n, p)), (rs - int(r.integers(-5, 5)))[:, None].reshape(
        (n,) if vector else (n, 1)))
    Bq = _quantities(m, r, bv, None)
    o = _oracle_solve(A, Bq)
    allv = [v for row in o["x"] for v in row] + [v for X in o["xs"].values() for row in X for v in row]
    for key in ("A",):
        if key in o:
            allv += [v for row in o[key] for v in row]
    for key in ("B", "K"):
        for X in o.get(key, {}).values():
            allv += [v for row in X for v in row]
    if any(math.isinf(_rn(v)) for v in allv):
        with pytest.raises(ec.NonFiniteError):
            ec.linalg.solve(A, Bq)
        return
    q = ec.linalg.solve(A, Bq)
    V = q._v.reshape(n, -1)
    sup = q._sup.tolist()

    def col(X, j):
        return np.asarray(X)[..., j].reshape(n, -1)

    for i in range(n):
        for j in range(p):
            assert _same(float(V[i, j]), o["x"][i][j])
            for s, X in o["xs"].items():
                got = float(col(q._S, sup.index(s))[i, j]) if s in sup else 0.0
                assert _same(got, X[i][j]), (i, j, s)
            if m.order == 2:
                assert _same(float(q._A.reshape(n, -1)[i, j]), o["A"][i][j])
            if m.bias_breakdown:
                bg = q._bg.tolist()
                for g, X in o["B"].items():
                    got = float(col(q._B, bg.index(g))[i, j]) if g in bg else 0.0
                    assert _same(got, X[i][j])
                for s, X in o["K"].items():
                    got = float(col(q._K, sup.index(s))[i, j]) if s in sup else 0.0
                    assert _same(got, X[i][j])


def test_certified_inv_of_an_integer_matrix_is_exact():
    """inv of a 5×5 integer matrix whose inverse has entries 1/3: each entry is the float nearest to the rational."""
    m = ec.Model(order=1, certified=True)
    a = np.array([[2, 1, 0, 0, 0], [1, 2, 1, 0, 0], [0, 1, 2, 1, 0], [0, 0, 1, 2, 1], [0, 0, 0, 1, 2]], dtype=float)
    q = ec.linalg.inv(m.input_array(a, std=0.0))
    exact = _fsolve([[F(v) for v in r] for r in a.tolist()], [[F(int(i == j)) for j in range(5)] for i in range(5)])
    assert q.values.tolist() == [[float(v) for v in r] for r in exact]


@pytest.mark.parametrize("order", [1, 2])
def test_certified_solve_a_a_is_the_identity(order):
    """solve(a, a) = I exactly, with an empty sharp and a zero bias: x♯ = a⁻¹(a♯ − a♯ I) = 0."""
    m = ec.Model(order=order, certified=True)
    r = np.random.default_rng(3)
    a = m.input_array(r.normal(size=(4, 4)) + 3 * np.eye(4), std=0.1, **({"bias": 0.01} if order == 2 else {}))
    q = ec.linalg.solve(a, a)
    assert q.values.tolist() == np.eye(4).tolist()
    assert not np.any(q._S)
    if order == 2:
        assert not np.any(q.bias)


@pytest.mark.parametrize("breakdown", [False, True])
def test_certified_solve_keeps_a_cancelling_right_hand_side(breakdown):
    """a = [[1 + 2^40 t, 2^-40 t], [0, 1]], b = [1 + 2^40 t, 2^-20], t = 0 ± 1: x₀ has the sharp −2^-60 and the bias
    2^-20 (exact rationals), which the default mode loses in the right-hand side formed in floating point (a limitation
    of the default mode, kept: its results are those of earlier versions)."""
    out = []
    for cert in (True, False):
        m = ec.Model(order=2, bias_breakdown=breakdown, certified=cert)
        t = m.input(0.0, std=1.0, bias=0.0, name="t")
        a = ec.array([[1 + 2.0**40 * t, 2.0**-40 * t], [0.0, 1.0]])
        b = ec.array([1 + 2.0**40 * t, 2.0**-20])
        out.append(ec.linalg.solve(a, b)[0])
    q, qd = out
    assert (q.value, q.sharp["t"], q.bias) == (1.0, -(2.0**-60), 2.0**-20)
    assert dict(qd.sharp) == {} and qd.bias == 0.0
    if breakdown:
        assert ec.contributions(q, kind="bias", by="source") == {"t": 2.0**-20}


@pytest.mark.parametrize("seed", range(20))
def test_certified_det_is_the_nearest_float_whatever_the_platform(seed):
    """Dense matrices of order 3 to 8: the determinant computed in floating point (LAPACK) is often one or two units
    in the last place off, by an amount that depends on the BLAS library; the certified determinant is the float
    nearest to the exact one on every platform."""
    r = np.random.default_rng(seed)
    n = 3 + seed % 6
    av = r.normal(size=(n, n))
    exact = float(_fdet([[F(v) for v in row] for row in av.tolist()]))
    assert ec.linalg.det(ec.Model(order=1, certified=True).input_array(av, std=0.0)).value == exact


# --- the operations of the certified mode ---------------------------------------------------------------------------
def _models():
    return ec.Model(order=2, bias_breakdown=True, certified=True), ec.Model(order=2, bias_breakdown=True)


def _uncertified_operations(x, y, X, Y):
    # the functions, the powers, atan2, hypot and wrap with its derivatives are certified
    # (tests/test_g41_certified_rules.py, tests/test_g41_certified_functions.py); what stays refused: a wrapped function
    # without its derivatives, and numbers that are not floats exactly
    return {
        "wrap without derivatives": lambda: ec.wrap(lambda u: 2.0 * u)(x),
        "wrap without its Hessian": lambda: ec.wrap(lambda u: 2.0 * u, gradient=lambda u: [2.0])(x),
        "wrap returning a fraction": lambda: ec.wrap(lambda u: F(1, 3), gradient=lambda u: [2.0],
                                                     hessian=lambda u: [[0.0]])(x),
        "x ** (1/3)": lambda: x ** F(1, 3), "X ** (1/3)": lambda: X ** F(1, 3),
        "x * (1/3)": lambda: x * F(1, 3),
    }


def test_certified_mode_refuses_the_other_operations():
    m, _ = _models()
    x = m.input(2.0, std=0.5, bias=0.25)
    y = m.input(3.0, std=0.25, bias=0.0)
    X = m.input_array([[1.0, 2.0], [3.0, 4.0]], std=0.1, bias=0.01)
    Y = m.input_array([[5.0, 6.0], [7.0, 8.0]], std=0.2, bias=0.0)
    for name, f in _uncertified_operations(x, y, X, Y).items():
        with pytest.raises(ec.UncertifiedError):
            f()
        assert issubclass(ec.UncertifiedError, ec.NonFiniteError), name


def test_certified_operations_give_the_bits_of_the_default_mode():
    """x ± y, x ± c, c·x, −x, the same on arrays (c a number or an array of numbers), and the structural operations:
    one rounding per output, the same bits in both modes."""
    res = []
    for m in _models():
        x = m.input(2.0**-3 * 3.1, std=0.5, bias=0.25, name="x")
        y = m.input(3.7, std=0.25, bias=-0.125, name="y")
        X = m.input_array([[1.1, 2.0], [3.0, -4.3]], std=[[0.1, 0.0], [0.3, 0.7]], bias=0.01, name="X")
        Y = m.input_array([[5.0, 6.3], [7.0, 8.0]], std=0.2, bias=0.0, name="Y")
        c = np.array([[1.7, -2.0], [0.0, 3.3]])
        qs = [x + y, x - y, x + 1.3, 1.3 - x, 0.7 * x, x * -2.9, -x, +x, sum([x, y, x])]
        arrs = [X + Y, X - Y, X + c, c - X, c * X, X * 3.1, -X, +X, X + x, x * c, ec.array([x, y]),
                X[0], X.T, X.reshape(4), np.stack([X, Y]), np.concatenate([X, Y]), np.transpose(X)]
        res.append([(q.value, dict(q.sharp), q.bias, dict(q._beta), dict(q._kappa)) for q in qs]
                   + [(a.values.tolist(), a._S.tolist(), a.bias.tolist(), a._B.tolist(), a._K.tolist()) for a in arrs])
    assert res[0] == res[1]


def test_certified_model_attributes():
    m = ec.Model(order=1, certified=True, name="c")
    assert m.certified is True and ec.Model(order=2).certified is False
    assert "certified=True" in repr(m)
    x = m.input(1.0, variance=2.0)                     # √2 rounded once: the float nearest
    assert x.sharp == {"x0": math.sqrt(2.0)}
    assert pickle.loads(pickle.dumps(ec.linalg.det([[x]]))).value == 1.0


@pytest.mark.parametrize("make", [lambda x: x + (2**53 + 1), lambda x: (2**53 + 1) - x, lambda x: (2**53 + 1) * x,
                                  lambda x: x * F(1, 10), lambda x: ec.array([x, x]) + np.array([2**53 + 1, 0], dtype=object),
                                  lambda x: ec.array([x, 2**53 + 1])])
def test_certified_mode_refuses_a_number_that_is_not_a_float(make):
    """An operand that is not exactly a float (an integer beyond 2^53, a fraction) would be rounded before the
    operation, which would then round again: refused, not rounded twice."""
    x = ec.Model(order=2, certified=True).input(3.0, std=1.0, bias=0.5)
    with pytest.raises(ec.UncertifiedError):
        make(x)


def test_certified_mode_accepts_numbers_that_are_floats():
    x = ec.Model(order=1, certified=True).input(3.0, std=1.0)
    assert (x + 2**52).value == 3.0 + 2**52 and (x * F(1, 4)).value == 0.75 and (x - np.float32(0.5)).value == 2.5
    assert ec.array([x, 2**60]).values.tolist() == [3.0, 2.0**60]


def test_certified_mode_refuses_correlated_inputs():
    """The sharps of correlated inputs come from a floating-point factorisation of the covariance (LAPACK): not
    certified."""
    m = ec.Model(order=1, certified=True)
    with pytest.raises(ec.UncertifiedError):
        m.correlated([1.0, 2.0], cov=[[2.0, 1.0], [1.0, 2.0]])


def test_certified_mode_refuses_a_matrix_beyond_its_budget():
    """inv of a dense 40 × 40 matrix of floats with an error on each entry: 1 600 sources, beyond the budget of the
    exact computation: refused at once, not computed for minutes."""
    m = ec.Model(order=1, certified=True)
    a = m.input_array(np.random.default_rng(0).normal(size=(40, 40)) + 10 * np.eye(40), std=1e-3)
    with pytest.raises(ec.UncertifiedError, match="budget"):
        ec.linalg.inv(a)
