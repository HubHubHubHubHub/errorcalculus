"""G18: linear algebra. solve, inv, det = global rule (2×2 and 3×3 against sympy; 4×4 and 5×5 against a Gaussian
elimination written with scalar quantities, a code path independent of linalg); singular matrix → DomainError.
Tolerance 1e-10."""

import mpmath
import numpy as np
import pytest
import sympy as sp

import errorcalculus as ec


def make(seed, n, bb=False):
    rs = np.random.default_rng(seed)
    m = ec.Model(order=2, bias_breakdown=bb)
    av = rs.normal(size=(n, n)) + n * np.eye(n)
    a_sd = rs.uniform(0.01, 0.1, (n, n))
    a_b = rs.uniform(-0.02, 0.02, (n, n))
    a = m.input_array(av, std=a_sd, bias=a_b, name="a")
    bv = rs.normal(size=n)
    b = m.input_array(bv, std=rs.uniform(0.01, 0.1, n), bias=rs.uniform(-0.02, 0.02, n), name="b")
    return m, a, b, av, a_sd, a_b, bv, b


def symbolic_oracle(expr_list, syms, vals, sds, biases):
    """Value, sharp (per symbol: ∂F·σ) and A = ∇F·b + ½ Σ ∂²F/∂s² σ² (independent inputs), at 40 digits."""
    mpmath.mp.dps = 40
    out = []
    subs = {s: sp.Float(v, 40) for s, v in zip(syms, vals)}
    for e in expr_list:
        grads = [sp.diff(e, s) for s in syms]
        val = float(e.evalf(40, subs=subs))
        g = np.array([float(d.evalf(40, subs=subs)) for d in grads])
        h = np.array([float(sp.diff(d, s).evalf(40, subs=subs)) for d, s in zip(grads, syms)])
        out.append((val, g * sds, float(g @ biases + 0.5 * np.sum(h * sds**2)), np.abs(g) @ np.abs(biases)
                    + 0.5 * np.sum(np.abs(h) * sds**2)))
    return out


def check(q, m, exp, tol=1e-10):
    val, sharp, A, A_scale = exp
    assert abs(q.value - val) <= tol * max(abs(val), 1.0)
    got = np.array([q.sharp.get(s, 0.0) for s in m.sources])
    assert np.max(np.abs(got - sharp)) <= tol * max(np.max(np.abs(sharp)), 1e-300)
    assert abs(q.bias - A) <= tol * A_scale


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("seed", range(3))
def test_g18_sympy(seed, n):
    m, a, b, av, a_sd, a_b, bv, bq = make(seed, n)
    A = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"a{i}{j}"))
    B = sp.Matrix(n, 1, lambda i, j: sp.Symbol(f"b{i}"))
    syms = list(A) + list(B)
    vals = list(av.ravel()) + list(bv)
    sds = np.concatenate([a_sd.ravel(), bq.std])
    biases = np.concatenate([a_b.ravel(), bq.bias])
    x_sym = A.LUsolve(B)
    det_sym = A.det()
    inv_sym = A.inv()
    exp = symbolic_oracle(list(x_sym) + [det_sym] + list(inv_sym), syms, vals, sds, biases)
    x = ec.linalg.solve(a, bq)
    for i in range(n):
        check(x[i], m, exp[i])
    check(ec.linalg.det(a), m, exp[n])
    inv = ec.linalg.inv(a)
    for i in range(n):
        for j in range(n):
            check(inv[i, j], m, exp[n + 1 + i * n + j])


def gauss_solve(a_rows, b):
    """Gaussian elimination without pivoting, on scalar quantities (independent of linalg)."""
    n = len(b)
    M = [list(r) for r in a_rows]
    y = list(b)
    for k in range(n):
        for i in range(k + 1, n):
            f = M[i][k] / M[k][k]
            for j in range(k, n):
                M[i][j] = M[i][j] - f * M[k][j]
            y[i] = y[i] - f * y[k]
    x = [None] * n
    for i in reversed(range(n)):
        s = y[i]
        for j in range(i + 1, n):
            s = s - M[i][j] * x[j]
        x[i] = s / M[i][i]
    det = M[0][0]
    for i in range(1, n):
        det = det * M[i][i]
    return x, det


def close_q(q1, q2, m, tol=1e-10):
    s1 = np.array([q1.sharp.get(s, 0.0) for s in m.sources])
    s2 = np.array([q2.sharp.get(s, 0.0) for s in m.sources])
    assert abs(q1.value - q2.value) <= tol * max(abs(q2.value), 1.0)
    assert np.max(np.abs(s1 - s2)) <= tol * max(np.max(np.abs(s2)), 1e-300)
    assert abs(q1.bias - q2.bias) <= tol * max(abs(q2.bias), np.max(np.abs(s2)) ** 2, 1e-300)


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("n", [4, 5])
@pytest.mark.parametrize("seed", range(3))
def test_g18_gauss(seed, n, bb):
    m, a, b, *_ = make(100 + seed, n, bb)
    xs, det = gauss_solve(a.tolist(), b.tolist())
    x = ec.linalg.solve(a, b)
    for i in range(n):
        close_q(x[i], xs[i], m)
    d = ec.linalg.det(a)
    close_q(d, det, m)
    if bb:
        for q1, q2 in [(x[0], xs[0]), (d, det)]:
            d1 = ec.contributions(q1, kind="bias", by="source")
            d2 = ec.contributions(q2, kind="bias", by="source")
            scale = max(abs(v) for v in list(d2.values()))
            assert all(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) <= 1e-10 * scale for k in set(d1) | set(d2))
    # matrix right-hand side
    X = ec.linalg.solve(a, a)
    assert np.allclose(X.values, np.eye(n), atol=1e-12)
    assert np.max(np.abs(X.std)) <= 1e-12


def test_g18_singular():
    m = ec.Model(order=2)
    a = m.input_array([[1.0, 2.0], [2.0, 4.0]], std=0.1)
    with pytest.raises(ec.DomainError):
        ec.linalg.solve(a, np.ones(2))
    with pytest.raises(ec.DomainError):
        ec.linalg.inv(a)
    with pytest.raises(ec.DomainError):
        ec.linalg.det(a)
    with pytest.raises(ec.DomainError):
        np.linalg.det(a)


# --- singularity criterion κ_s = ρ(|a⁻¹||a|) > 1/(100 ε) and computations on the equilibrated matrix ----------------
def mp_oracle(av, a_sd, a_b, bv, b_sd, b_b):
    """x = a⁻¹b, its sharp on the n² + n independent sources and A[x], by the rules of errorcalculus.linalg evaluated in mpmath at
    50 digits (checks the floating-point computation, not the formula, which test_g18_sympy checks)."""
    mpmath.mp.dps = 50
    n = len(bv)
    a = mpmath.matrix([[mpmath.mpf(float(t)) for t in r] for r in av])
    b = mpmath.matrix([mpmath.mpf(float(t)) for t in bv])
    # mpmath's LU has an absolute pivot tolerance: invert an equilibrated copy, a⁻¹ = Dc (Dr a Dc)⁻¹ Dr
    dr = [1 / max(abs(a[i, j]) for j in range(n)) for i in range(n)]
    dc = [1 / max(abs(dr[i] * a[i, j]) for i in range(n)) for j in range(n)]
    s = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            s[i, j] = dr[i] * a[i, j] * dc[j]
    si = s ** -1
    ai = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            ai[i, j] = dc[i] * si[i, j] * dr[j]
    x = ai * b
    sharps = {}
    for i in range(n):            # sources of a, row-major (a zero σ is an exact constant: no source)
        for j in range(n):
            r = mpmath.matrix(n, 1)
            r[i] = -mpmath.mpf(float(a_sd[i, j])) * x[j]
            sharps[("a", i, j)] = ai * r
    for i in range(n):            # sources of b
        r = mpmath.matrix(n, 1)
        r[i] = mpmath.mpf(float(b_sd[i]))
        sharps[("b", i)] = ai * r
    g = mpmath.matrix(n, 1)       # g_i = Σ_j Γ[a_ij, x_j] = Σ_j σ_ij · x_j♯(source ij)
    gabs = mpmath.matrix(n, 1)
    for i in range(n):
        for j in range(n):
            t = mpmath.mpf(float(a_sd[i, j])) * sharps[("a", i, j)][j]
            g[i] += t
            gabs[i] += abs(t)
    ab = mpmath.matrix([[mpmath.mpf(float(t)) for t in r] for r in a_b])
    bb = mpmath.matrix([mpmath.mpf(float(t)) for t in b_b])
    rhs = bb - ab * x - g
    Ax = ai * rhs
    # scale of the terms of A[x]: |a⁻¹| (|A[b]| + |A[a]||x| + Σ|Γ terms|)
    absai = mpmath.matrix([[abs(ai[i, j]) for j in range(n)] for i in range(n)])
    scale = absai * mpmath.matrix([abs(bb[i]) + sum(abs(ab[i, j] * x[j]) for j in range(n)) + gabs[i]
                                   for i in range(n)])
    keep = [k for k in sharps if (a_sd[k[1], k[2]] if k[0] == "a" else b_sd[k[1]]) != 0.0]
    S = np.array([[float(sharps[k][i]) for k in keep] for i in range(n)])
    return (np.array([float(t) for t in x]), S, np.array([float(t) for t in Ax]),
            np.array([float(t) for t in scale]))


def check_against_mp(av, a_sd, a_b, bv, b_sd, b_b, tol=1e-12):
    m = ec.Model(order=2)
    a = m.input_array(av, std=a_sd, bias=a_b, name="a")
    b = m.input_array(bv, std=b_sd, bias=b_b, name="b")
    x = ec.linalg.solve(a, b)
    xv, S, Ax, A_scale = mp_oracle(av, a_sd, a_b, bv, b_sd, b_b)
    names = m.sources
    got = np.array([[q.sharp.get(s, 0.0) for s in names] for q in x.tolist()])
    assert np.all(np.abs(x.values - xv) <= tol * np.abs(xv))
    assert np.all(np.abs(got - S) <= tol * np.max(np.abs(S), axis=1, keepdims=True))
    assert np.all(np.abs(x.bias - Ax) <= tol * A_scale)
    return x


def test_g18_badly_scaled_diagonal_accepted_and_exact():
    """diag(1e9, 1e-9): condition number 1e18, κ_s = 1 (refused by a rule on cond(a))."""
    av = np.diag([1e9, 1e-9])
    check_against_mp(av, 1e-3 * np.abs(av), 1e-4 * av, np.array([2e9, 3e-9]), np.array([1e6, 1e-12]),
                     np.array([1e5, 1e-13]))
    m = ec.Model(order=2)
    a = m.input_array(av, std=1e-3 * np.abs(av), name="a")
    d = ec.linalg.det(a)
    assert d.value == 1.0
    assert ec.linalg.inv(a).values[0, 0] == 1e-9


def test_g18_trap_unscaled_elimination():
    """a = [[1, 1e20], [1, 1]], b = (1e20, 2): κ_s = 1; np.linalg.solve on a gives (0, 1) instead of (1, 1)."""
    av = np.array([[1.0, 1e20], [1.0, 1.0]])
    bv = np.array([1e20, 2.0])
    x = check_against_mp(av, 1e-3 * np.abs(av), np.zeros((2, 2)), bv, 1e-3 * np.abs(bv), np.zeros(2))
    assert np.allclose(x.values, [1.0, 1.0], rtol=1e-15, atol=0)


@pytest.mark.parametrize("seed", range(5))
def test_g18_invariance_by_units(seed):
    """Results and refusals are invariant by D₁ a D₂: solve(D₁aD₂, D₁b) = D₂⁻¹ x (sharps and biases too)."""
    rs = np.random.default_rng(seed)
    n = 4
    av = rs.normal(size=(n, n)) + n * np.eye(n)
    a_sd = rs.uniform(0.01, 0.1, (n, n))
    a_b = rs.uniform(-0.02, 0.02, (n, n))
    bv = rs.normal(size=n)
    b_sd = rs.uniform(0.01, 0.1, n)
    b_b = rs.uniform(-0.02, 0.02, n)
    d1 = 10.0 ** rs.uniform(-150, 150, n)
    d2 = 10.0 ** rs.uniform(-150, 150, n)
    x0 = check_against_mp(av, a_sd, a_b, bv, b_sd, b_b)
    D = d1[:, None] * d2[None, :]
    x1 = check_against_mp(D * av, D * a_sd, D * a_b, d1 * bv, d1 * b_sd, d1 * b_b)
    assert np.allclose(x1.values * d2, x0.values, rtol=1e-12, atol=0)
    assert np.allclose(x1.bias * d2, x0.bias, rtol=1e-12, atol=0)
    assert np.allclose(x1.std * d2, x0.std, rtol=1e-12, atol=0)
    # det: det(D₁aD₂) = Π d1 Π d2 det a (milder units, so that the determinant stays representable)
    d1 = 10.0 ** rs.uniform(-30, 30, n)
    d2 = 10.0 ** rs.uniform(-30, 30, n)
    D = d1[:, None] * d2[None, :]
    m = ec.Model(order=2)
    a0 = m.input_array(av, std=a_sd, bias=a_b, name="a0")
    a1 = m.input_array(D * av, std=D * a_sd, bias=D * a_b, name="a1")
    f = np.prod(d1) * np.prod(d2)
    q0, q1 = ec.linalg.det(a0), ec.linalg.det(a1)
    assert q1.value == pytest.approx(f * q0.value, rel=1e-12)
    assert q1.bias == pytest.approx(f * q0.bias, rel=1e-12)
    assert q1.std == pytest.approx(abs(f) * q0.std, rel=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_g18_invariance_by_units_sparse(seed):
    """Regression: under NumPy 2 a column holding a zero was never equilibrated (an int64 sentinel cast to int32 became
    0), so that sparse matrices in badly chosen units were refused. Same invariance as above, with zeros."""
    rs = np.random.default_rng(1000 + seed)
    n = 5
    av = rs.normal(size=(n, n))
    av[rs.random((n, n)) < 0.5] = 0.0
    np.fill_diagonal(av, n + rs.random(n))
    a_sd = rs.uniform(0.01, 0.1, (n, n))
    a_b = rs.uniform(-0.02, 0.02, (n, n))
    bv = rs.normal(size=n)
    b_sd = rs.uniform(0.01, 0.1, n)
    b_b = rs.uniform(-0.02, 0.02, n)
    d1 = 10.0 ** rs.uniform(-150, 150, n)
    d2 = 10.0 ** rs.uniform(-150, 150, n)
    x0 = check_against_mp(av, a_sd, a_b, bv, b_sd, b_b)
    D = d1[:, None] * d2[None, :]
    # The scaled system is judged by invariance against x0 (itself checked against mpmath): the LU of mpmath has an
    # absolute pivot tolerance that sparse matrices in such units can cross.
    m = ec.Model(order=2)
    a1 = m.input_array(D * av, std=D * a_sd, bias=D * a_b, name="a")
    b1 = m.input_array(d1 * bv, std=d1 * b_sd, bias=d1 * b_b, name="b")
    x1 = ec.linalg.solve(a1, b1)
    assert np.allclose(x1.values * d2, x0.values, rtol=1e-12, atol=0)
    assert np.allclose(x1.bias * d2, x0.bias, rtol=1e-12, atol=0)
    assert np.allclose(x1.std * d2, x0.std, rtol=1e-12, atol=0)


@pytest.mark.parametrize("order", [1, 2])
def test_g18_tiny_column_with_a_zero_accepted_and_exact(order):
    """Regression: [[1, 1, 0], [1, 0, 1], [0, 1, 1]] with its middle column in units t = 2^-1070 (subnormal entries,
    next to a zero). κ_s is that of the original matrix; a x = (1 + 2^-47, 2, 1 + 2^-47) has the representable
    solution (1, 2^-47 / t, 1) = (1, 2^1023, 1). The unscaled column made the inverse overflow: refused as singular."""
    t = 2.0 ** -1070
    m = ec.Model(order=order)
    a = m.input_array([[1.0, t, 0.0], [1.0, 0.0, 1.0], [0.0, t, 1.0]], std=0.0, name="a")
    u = 1.0 + 2.0 ** -47
    x = ec.linalg.solve(a, np.array([u, 2.0, u]))
    assert x.values[0] == pytest.approx(1.0, rel=1e-15)
    assert x.values[1] == pytest.approx(2.0 ** 1023, rel=1e-15)
    assert x.values[2] == pytest.approx(1.0, rel=1e-15)
    s = 2.0 ** -1000
    bv = np.array([[1.0, s, 0.0], [1.0, 0.0, 1.0], [0.0, s, 1.0]])
    d = ec.linalg.det(m.input_array(bv, std=0.01 * bv, name="b"))     # relative errors of 1 %
    assert d.value == pytest.approx(-2.0 * s, rel=1e-15)
    # cofactor expansion: C_ij a_ij = −s for five entries, 0 for a_23, hence std = 0.01 s √5
    assert d.std == pytest.approx(0.01 * s * 5.0 ** 0.5, rel=1e-12)


def hilbert(n):
    return np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])


@pytest.mark.parametrize("seed", range(3))
def test_g18_refusal_invariant_by_units(seed):
    rs = np.random.default_rng(seed)
    m = ec.Model(order=1)
    for n, refused in [(8, False), (13, True)]:
        d1 = 2.0 ** rs.integers(-300, 300, n) * rs.uniform(1, 2, n)
        d2 = 2.0 ** rs.integers(-300, 300, n) * rs.uniform(1, 2, n)
        for av in (hilbert(n), d1[:, None] * hilbert(n) * d2[None, :]):
            a = m.input_array(av, std=1e-3 * np.abs(av))
            if refused:
                with pytest.raises(ec.DomainError, match="scaled condition number"):
                    ec.linalg.solve(a, np.ones(n))
            else:
                ec.linalg.solve(a, np.ones(n))
                ec.linalg.det(a)


def test_g18_rounded_singular_refused():
    m = ec.Model(order=2)
    a = m.input_array(0.1 * np.arange(1.0, 10.0).reshape(3, 3), std=0.01)
    for fn in (lambda: ec.linalg.solve(a, np.ones(3)), lambda: ec.linalg.inv(a), lambda: ec.linalg.det(a)):
        with pytest.raises(ec.DomainError):
            fn()


def test_g18_zero_row_or_column():
    m = ec.Model(order=1)
    for av in ([[1.0, 2.0], [0.0, 0.0]], [[1.0, 0.0], [2.0, 0.0]]):
        a = m.input_array(np.array(av), std=0.1)
        with pytest.raises(ec.DomainError, match="row|column"):
            ec.linalg.solve(a, np.ones(2))
        with pytest.raises(ec.DomainError, match="row|column"):
            ec.linalg.det(a)


@pytest.mark.parametrize("ratio", [1e-310, 3e-315, 1e-317, 2e-318])
def test_g18_entries_far_below_row_maximum(ratio):
    """Regression: a = [[R, −e], [R, e]] (κ_s = 2 for every e/R); the equilibration in two ldexp steps passed
    through subnormals and lost up to 1e-6 relative on inv and det. With one ldexp, both are exact to 1e-14."""
    R = 2.0 ** 1000  # so that e, det and the inverse stay normal numbers
    e = ratio * R
    av = np.array([[R, -e], [R, e]])
    m = ec.Model(order=1)
    a = m.input_array(av, std=1e-3 * np.abs(av))
    d = ec.linalg.det(a)
    assert d.value == pytest.approx(2 * R * e, rel=1e-14)
    ai = ec.linalg.inv(a).values
    exact = np.array([[1 / (2 * R), 1 / (2 * R)], [-1 / (2 * e), 1 / (2 * e)]])
    assert np.all(np.abs(ai - exact) <= 1e-14 * np.abs(exact))


def test_g18_lists_of_quantities():
    """Regression: lists holding quantities went to NumPy (UFuncTypeError); now taken as arrays."""
    m = ec.Model(order=2)
    x, y = m.input(2.0, std=0.1, bias=0.01), m.input(3.0, std=0.2, bias=-0.02)
    a = np.array([[4.0, 1.0], [1.0, 3.0]])
    r1 = ec.linalg.solve(a, [x, y])
    r2 = ec.linalg.solve(a, ec.array([x, y]))
    assert np.array_equal(r1.values, r2.values) and np.array_equal(r1.bias, r2.bias)
    d1 = ec.linalg.det([[x, 1.0], [1.0, y]])
    d2 = x * y - 1.0
    assert d1.value == pytest.approx(d2.value, rel=1e-15)
    assert d1.bias == pytest.approx(d2.bias, rel=1e-13)
    assert ec.linalg.inv([[x, 1.0], [1.0, y]]).shape == (2, 2)


def test_g18_subnormal_determinant_refused_with_its_size():
    m = ec.Model(order=1)
    a = m.input_array(0.01 * np.eye(160), std=0.0001)
    with pytest.raises(ec.NonFiniteError, match="subnormal"):
        ec.linalg.det(a)


def test_g18_numpy_routing():
    m = ec.Model(order=1)
    a = m.input_array([[2.0, 1.0], [1.0, 3.0]], std=0.1)
    assert np.linalg.det(a).value == pytest.approx(5.0)
    assert np.allclose(np.linalg.inv(a).values, np.linalg.inv([[2.0, 1.0], [1.0, 3.0]]))
    assert np.allclose(np.linalg.solve(a, np.array([1.0, 2.0])).values, np.linalg.solve(a.values, [1.0, 2.0]))
    assert np.allclose(np.dot(a, a).values, a.values @ a.values)
