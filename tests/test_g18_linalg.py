"""G18: linear algebra. solve, inv, det = global rule (2×2 and 3×3 against sympy; 4×4 and 5×5 against a Gaussian
elimination written with scalar quantities, a code path independent of linalg); singular matrix → DomainError.
Tolerance 1e-10; 1e-12 against mpmath (50 digits), 1e-13 against differences at 100 digits (right-hand sides and
matrices that share or transform the error sources of a)."""

from fractions import Fraction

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


def identity_bias_term_scale(av, a_b):
    """X = a⁻¹a = I does not depend on a: X♯ = 0 and A[X] = 0 exactly. In A[X] = a⁻¹(A[a] − A[a]X − g) the term
    g = Σ_j Γ[a_ij, X_jp] is 0 since X♯ = 0, so the terms that cancel are A[a] and A[a]X, of scale 2|a⁻¹||A[a]| (the rounding of g, of order ε|a⁻¹|²σ², is far below the
    bound with the biases used here). The identity does not detect a missing or rescaled g:
    test_g18_right_hand_side_sharing_the_sources_of_a does."""
    with mpmath.workdps(50):
        ai = mpmath.matrix([[mpmath.mpf(float(t)) for t in r] for r in av]) ** -1
        return 2.0 * np.abs(np.array(ai.tolist(), dtype=float)) @ np.abs(a_b)


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("n", [4, 5])
@pytest.mark.parametrize("seed", range(3))
def test_g18_gauss(seed, n, bb):
    m, a, b, av, a_sd, a_b, *_ = make(100 + seed, n, bb)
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
    # matrix right-hand side sharing the sources of a: X = a⁻¹a = I exactly, without error and without bias
    X = ec.linalg.solve(a, a)
    assert np.allclose(X.values, np.eye(n), rtol=0, atol=1e-12)
    assert np.max(np.abs(X.std)) <= 1e-12
    assert np.all(np.abs(X.bias) <= 1e-13 * identity_bias_term_scale(av, a_b))


def difference_oracle(F, av, a_sd, a_b):
    """F(a), a matrix, with independent errors on the entries of a: value, and per source s (entries of a, row-major)
    the sharp ∂_sF σ_s, the drift ∂_sF b_s and the curvature ½ ∂²_sF σ_s²; drift and curvature sum to A[F]. The
    derivatives are central differences of F itself (step 1e-25, 100 digits: exact far beyond double precision), so that
    the rules of linalg (implicit differentiation, term g) are not used."""
    n = av.shape[0]

    def arr(M):
        return np.array([[float(M[i, j]) for j in range(M.cols)] for i in range(M.rows)])

    with mpmath.workdps(100):
        h = mpmath.mpf(10) ** -25
        a = mpmath.matrix([[mpmath.mpf(float(t)) for t in r] for r in av])
        F0 = F(a)
        sharp, drift, curvature = (np.zeros((F0.rows, F0.cols, n * n)) for _ in range(3))
        for i in range(n):
            for j in range(n):
                up, down = a.copy(), a.copy()
                up[i, j] += h
                down[i, j] -= h
                Fu, Fd = F(up), F(down)
                d1, d2 = arr((Fu - Fd) / (2 * h)), arr((Fu - 2 * F0 + Fd) / h**2)
                s = i * n + j
                sharp[:, :, s] = d1 * a_sd[i, j]
                drift[:, :, s] = d1 * a_b[i, j]
                curvature[:, :, s] = 0.5 * d2 * a_sd[i, j] ** 2
        return arr(F0), sharp, drift, curvature


def make_a(seed, n, bb):
    m = ec.Model(order=2, bias_breakdown=bb)
    rs = np.random.default_rng(300 + seed)
    av = rs.normal(size=(n, n)) + n * np.eye(n)
    a_sd = rs.uniform(0.01, 0.1, (n, n))
    a_b = rs.uniform(-0.02, 0.02, (n, n))
    return m, m.input_array(av, std=a_sd, bias=a_b, name="a"), av, a_sd, a_b


def check_against_differences(m, entries, expected, bb):
    """entries: (quantity, i, p) to compare with the entry (i, p) of ``expected`` (difference_oracle); with the split of
    the bias by source (curvature under the source, drift under "source:bias") if bb."""
    value, sharp, drift, curvature = expected
    scale = np.abs(drift) + np.abs(curvature)
    for q, i, p in entries:
        assert abs(q.value - value[i, p]) <= 1e-13 * max(abs(value[i, p]), 1.0)
        got = np.array([q.sharp.get(s, 0.0) for s in m.sources])
        assert np.max(np.abs(got - sharp[i, p])) <= 1e-13 * np.max(np.abs(sharp[i, p]))
        assert abs(q.bias - (drift[i, p] + curvature[i, p]).sum()) <= 1e-13 * scale[i, p].sum()
        if bb:
            parts = ec.contributions(q, kind="bias", by="source")
            assert set(parts) <= set(m.sources) | {f"{s}:bias" for s in m.sources}
            for k, s in enumerate(m.sources):
                assert abs(parts.get(s, 0.0) - curvature[i, p, k]) <= 1e-13 * scale[i, p].max()
                assert abs(parts.get(f"{s}:bias", 0.0) - drift[i, p, k]) <= 1e-13 * scale[i, p].max()


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("seed", range(3))
def test_g18_right_hand_side_sharing_the_sources_of_a(seed, n, bb):
    """solve(a, aᵀ), whose solution is correlated with a: the term g_ip = Σ_j Γ[a_ij, X_jp] of the bias is not 0
    (in solve(a, a) it is). Matrix right-hand side, and its first column as a vector (the first row of a)."""
    m, a, *data = make_a(seed, n, bb)
    X = ec.linalg.solve(a, a.T)
    x = ec.linalg.solve(a, a[0])
    entries = [(X[i, p], i, p) for i in range(n) for p in range(n)] + [(x[i], i, 0) for i in range(n)]
    check_against_differences(m, entries, difference_oracle(lambda M: M ** -1 * M.T, *data), bb)


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("seed", range(3))
def test_g18_matrices_that_are_not_inputs(seed, n, bb):
    """solve and det of matrices computed from the inputs by non-linear operations, whose entries already carry a
    curvature by source: S = a ∘ a + n² I, solve(S, aᵀ ∘ aᵀ + a) (matrix, and first column as a vector), det(S)."""
    m, a, *data = make_a(seed, n, bb)

    def S(M):
        return mpmath.matrix([[M[i, j] ** 2 + (n * n if i == j else 0) for j in range(n)] for i in range(n)])

    def solution(M):
        return S(M) ** -1 * mpmath.matrix([[M[j, i] ** 2 + M[i, j] for j in range(n)] for i in range(n)])

    s = a * a + n * n * np.eye(n)
    rhs = a.T * a.T + a
    X = ec.linalg.solve(s, rhs)
    x = ec.linalg.solve(s, rhs[:, 0])
    entries = [(X[i, p], i, p) for i in range(n) for p in range(n)] + [(x[i], i, 0) for i in range(n)]
    check_against_differences(m, entries, difference_oracle(solution, *data), bb)
    det = difference_oracle(lambda M: mpmath.matrix([[mpmath.det(S(M))]]), *data)
    check_against_differences(m, [(ec.linalg.det(s), 0, 0)], det, bb)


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
    assert x.values[0] == pytest.approx(1.0, rel=1e-15, abs=0.0)
    assert x.values[1] == pytest.approx(2.0 ** 1023, rel=1e-15)
    assert x.values[2] == pytest.approx(1.0, rel=1e-15, abs=0.0)
    s = 2.0 ** -1000
    bv = np.array([[1.0, s, 0.0], [1.0, 0.0, 1.0], [0.0, s, 1.0]])
    d = ec.linalg.det(m.input_array(bv, std=0.01 * bv, name="b"))     # relative errors of 1 %
    assert d.value == pytest.approx(-2.0 * s, rel=1e-15, abs=0.0)
    # cofactor expansion: C_ij a_ij = −s for the six entries a_11, a_12, a_21, a_23, a_32, a_33 and 0 for the three
    # zero entries, hence std = 0.01 s √6 (abs=0: the default absolute tolerance of approx would accept any value here)
    assert d.std == pytest.approx(0.01 * s * 6.0 ** 0.5, rel=1e-12, abs=0.0)


def hilbert(n):
    return np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("seed", range(3))
def test_g18_refusal_invariant_by_units(seed, order):
    """Hilbert 8 (κ_s ≈ 1e10) is accepted and Hilbert 13 (κ_s above 1/(100 ε)) refused, in any units of rows and
    columns, by solve, inv and det, at both orders (with biases at order 2)."""
    rs = np.random.default_rng(seed)
    m = ec.Model(order=order)

    def quantity(av):
        bias = 1e-4 * av if order == 2 else None
        return m.input_array(av, std=1e-3 * np.abs(av), bias=bias)

    for n, refused in [(8, False), (13, True)]:
        d1 = 2.0 ** rs.integers(-300, 300, n) * rs.uniform(1, 2, n)
        d2 = 2.0 ** rs.integers(-300, 300, n) * rs.uniform(1, 2, n)
        # det in milder units, so that det(D₁aD₂) = Π d1 Π d2 det a stays a normal number when a is accepted
        e1 = 2.0 ** rs.integers(-15, 15, n) * rs.uniform(1, 2, n)
        e2 = 2.0 ** rs.integers(-15, 15, n) * rs.uniform(1, 2, n)
        H = hilbert(n)
        for av, av_det in ((H, H), (d1[:, None] * H * d2[None, :], e1[:, None] * H * e2[None, :])):
            a, a_det = quantity(av), quantity(av_det)
            if refused:   # the refusal comes before any result is formed: det is refused in the wide units too
                for call in (lambda: ec.linalg.solve(a, np.ones(n)), lambda: ec.linalg.inv(a),
                             lambda: ec.linalg.det(a), lambda: ec.linalg.det(a_det)):
                    with pytest.raises(ec.DomainError, match="scaled condition number"):
                        call()
            else:
                for r in (ec.linalg.solve(a, np.ones(n)), ec.linalg.inv(a)):
                    assert np.all(np.isfinite(r.values)) and np.all(np.isfinite(r.std))
                    assert order == 1 or np.all(np.isfinite(r.bias))
                d = ec.linalg.det(a_det)
                assert np.isfinite(d.value) and np.isfinite(d.std) and (order == 1 or np.isfinite(d.bias))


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


# --- entries whose ratio max/min exceeds the largest float --------------------------------------------------------
# a0 has small integer entries and the errors are powers of 2 times a0, so that every scaling by powers of 2 below is
# exact, subnormal entries included: the scaled problem is the unscaled one in other units, exactly.
A0 = np.array([[4.0, 1.0, 2.0], [1.0, 4.0, 1.0], [2.0, -1.0, 4.0]])
B0 = np.array([3.0, 1.0, -2.0])


def scaled_system(order, e1, e2):
    """(model, a, b) for D₁ a0 D₂ and D₁ b0, D = diag(2^e); with e = 0 the unscaled system."""
    d1, d2 = 2.0 ** np.asarray(e1, dtype=float), 2.0 ** np.asarray(e2, dtype=float)
    D = d1[:, None] * d2[None, :]
    m = ec.Model(order=order)
    two = order == 2
    a = m.input_array(D * A0, std=D * 2.0**-8 * np.abs(A0), bias=D * 2.0**-10 * A0 if two else None, name="a")
    b = m.input_array(d1 * B0, std=d1 * 2.0**-6 * np.abs(B0), bias=d1 * 2.0**-9 * B0 if two else None, name="b")
    return m, a, b


def sharps_of(m, q):
    return np.array([[e.sharp.get(s, 0.0) for s in m.sources] for e in q.tolist()])


E1_WIDE, E2_WIDE = [500, 0, -500], [400, -100, -400]     # entries from 2^-900 to 2^902: max/min ≈ 4e541


@pytest.mark.parametrize("order", [1, 2])
def test_g18_scale_ratio_beyond_float_range_accepted_and_exact(order):
    """Entries from about 1e-271 to 1e271 in one matrix (κ_s that of a0): accepted, and solve, inv, det are those of
    the unscaled problem, scaled back, bit for bit (the equilibrated matrix is the same); at order 2 also against
    mpmath at 50 digits on the scaled matrix itself."""
    d1, d2 = 2.0 ** np.array(E1_WIDE, dtype=float), 2.0 ** np.array(E2_WIDE, dtype=float)
    m0, a0, b0 = scaled_system(order, [0, 0, 0], [0, 0, 0])
    m1, a1, b1 = scaled_system(order, E1_WIDE, E2_WIDE)
    nz = np.abs(a1.values)
    assert nz.max() / 1e308 > nz.min()                   # the ratio max/min exceeds the largest float
    x0, x1 = ec.linalg.solve(a0, b0), ec.linalg.solve(a1, b1)
    assert np.array_equal(x1.values * d2, x0.values)
    assert np.array_equal(sharps_of(m1, x1) * d2[:, None], sharps_of(m0, x0))
    i0, i1 = ec.linalg.inv(a0), ec.linalg.inv(a1)
    back = d2[:, None] * d1[None, :]                      # inv(D₁aD₂) = D₂⁻¹ inv(a) D₁⁻¹
    assert np.array_equal(i1.values * back, i0.values)
    assert np.array_equal(i1.std * back, i0.std)
    q0, q1 = ec.linalg.det(a0), ec.linalg.det(a1)
    f = float(np.prod(d1) * np.prod(d2))
    assert q1.value == f * q0.value and q1.std == f * q0.std
    # exact determinant (sympy, rationals): the entries are exactly a0_ij 2^(e1_i + e2_j); mpmath's LU has an absolute
    # pivot tolerance and returns 0 here
    det_exact = sp.Matrix(A0.astype(int).tolist()).det() * sp.Integer(2) ** (sum(E1_WIDE) + sum(E2_WIDE))
    assert abs(q1.value - float(det_exact)) <= 1e-14 * abs(float(det_exact))
    if order == 1:
        return
    assert np.array_equal(x1.bias * d2, x0.bias)
    assert np.array_equal(i1.bias * back, i0.bias)
    assert q1.bias == f * q0.bias
    check_against_mp(a1.values, a1.std, a1.bias, b1.values, b1.std, b1.bias)
    # inv against mpmath, column by column: inv(a) e_j = solve(a, e_j) with an exact right-hand side (a model holding
    # the sources of a only, as the oracle)
    m2 = ec.Model(order=2)
    i2 = ec.linalg.inv(m2.input_array(a1.values, std=a1.std, bias=a1.bias, name="a"))
    for j in range(3):
        xv, S, Ax, A_scale = mp_oracle(a1.values, a1.std, a1.bias, np.eye(3)[j], np.zeros(3), np.zeros(3))
        col = i2[:, j]
        assert np.all(np.abs(col.values - xv) <= 1e-12 * np.abs(xv))
        assert np.all(np.abs(sharps_of(m2, col) - S) <= 1e-12 * np.max(np.abs(S), axis=1, keepdims=True))
        assert np.all(np.abs(col.bias - Ax) <= 1e-12 * A_scale)


E1_SUB = [0, -1060, 0]      # the middle row in units 2^-1060: subnormal entries next to normal ones (ratio ≈ 1e320)


@pytest.mark.parametrize("order", [1, 2])
def test_g18_subnormal_row_accepted_or_refused_by_name(order):
    """A row of subnormal entries: the solution of solve is exact (the unscaled one, bit for bit); inv, whose middle
    column would be 2^1060 times that of the unscaled inverse, and det, which would be subnormal, are refused with
    NonFiniteError, never returned as inf, nan or a subnormal without digits."""
    m0, a0, b0 = scaled_system(order, [0, 0, 0], [0, 0, 0])
    m1, a1, b1 = scaled_system(order, E1_SUB, [0, 0, 0])
    nz = np.abs(a1.values)
    assert nz.min() < np.finfo(float).tiny and nz.max() / 1e308 > nz.min()
    assert np.array_equal(np.ldexp(a1.values[1], 1060), A0[1])   # the subnormal entries are exact
    x0, x1 = ec.linalg.solve(a0, b0), ec.linalg.solve(a1, b1)
    assert np.array_equal(x1.values, x0.values)
    with pytest.raises(ec.NonFiniteError, match="not finite"):
        ec.linalg.inv(a1)
    with pytest.raises(ec.NonFiniteError, match="subnormal"):
        ec.linalg.det(a1)


@pytest.mark.parametrize("order", [1, 2])
def test_g18_subnormal_row_sharp_and_bias_exact(order):
    """Regression: solve formed a♯x and A[a]x before the row scaling D₁; with a row of a in subnormal units these
    products underflowed and the sharp and the bias of the solution lost digits (0.4 % and 1 % here), silently.
    Minimal case: a = [[2, 1], [s, 3s]], s = 2^-1060, one error source on a_10 (σ = 2^-6 s, bias 2^-7 s, exact
    subnormals), b = (1, s). x = (0.4, 0.2) and x♯ = (0.00125, −0.0025) are normal numbers; the same system with the
    second row in units 1 is exact."""
    s = 2.0**-1060
    av = np.array([[2.0, 1.0], [s, 3.0 * s]])
    a_sd = np.array([[0.0, 0.0], [2.0**-6 * s, 0.0]])
    a_b = np.array([[0.0, 0.0], [2.0**-7 * s, 0.0]])
    bv = np.array([1.0, s])
    m = ec.Model(order=order)
    a = m.input_array(av, std=a_sd, bias=a_b if order == 2 else None, name="a")
    x = ec.linalg.solve(a, bv)
    xv, S, Ax, A_scale = mp_oracle(av, a_sd, a_b, bv, np.zeros(2), np.zeros(2))
    assert np.all(np.abs(x.values - xv) <= 1e-12 * np.abs(xv))
    assert np.all(np.abs(sharps_of(m, x) - S) <= 1e-12 * np.max(np.abs(S), axis=1, keepdims=True))
    if order == 2:
        assert np.all(np.abs(x.bias - Ax) <= 1e-12 * A_scale)


@pytest.mark.parametrize("sigma", [2.0**-80, 0.3 * 2.0**-50])
@pytest.mark.parametrize("order", [1, 2])
def test_g18_huge_row_small_sharp_large_solution_exact(order, sigma):
    """Mirror of the subnormal row: a row in huge units (scaled down by D₁) whose sharp is small, multiplied by a large
    x_j. Scaling the sharp by its row before the product underflows (x♯ flushed to 0, or digits lost); forming the
    product first underflows in the subnormal case above: each product is formed with a single scaling.
    a = [[2^1000, 1], [0, 1]], one source on a_01 (σ, bias σ), b = (2^1001, 2^1000): x = (1, 2^1000), and
    x♯_0 = −σ x_1 / a_00 = −σ, A[x]_0 = −A[a_01] x_1 / a_00 = −σ exactly (powers of 2)."""
    m = ec.Model(order=order)
    sd = np.array([[0.0, sigma], [0.0, 0.0]])
    a = m.input_array(np.array([[2.0**1000, 1.0], [0.0, 1.0]]), std=sd, bias=sd if order == 2 else None, name="a")
    x = ec.linalg.solve(a, np.array([2.0**1001, 2.0**1000]))
    assert np.array_equal(x.values, [1.0, 2.0**1000])
    s0 = x.tolist()[0].sharp
    assert list(s0) == ["a[0,1]"] and s0["a[0,1]"] == pytest.approx(-sigma, rel=1e-15, abs=0.0)
    if order == 2:
        assert x.bias[0] == pytest.approx(-sigma, rel=1e-15, abs=0.0)


# NumPy warns about the overflow of the intermediate solve; the contract is the exception
@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_g18_unrepresentable_results_refused_by_name():
    """A value, a sharp or a bias that is not representable raises NonFiniteError (never an inf or a nan returned)."""
    m = ec.Model(order=2)
    tiny_big = m.input_array(np.diag([1e-200, 1e200]), std=np.diag([1e-203, 1e197]), name="a")
    with pytest.raises(ec.NonFiniteError, match="solution is not finite"):       # x₀ = 1e400
        ec.linalg.solve(tiny_big, np.array([1e200, 1.0]))
    with pytest.raises(ec.NonFiniteError, match="solution is not finite"):       # inverse entry 1e310
        ec.linalg.inv(m.input_array(np.diag([1e-310, 1.0]), std=0.0, name="c"))
    for order in (1, 2):                                                          # x = (1, 1), x♯ ≈ 1e310
        mo = ec.Model(order=order)
        a = mo.input_array(np.diag([1e-300, 1.0]), std=np.diag([1e10, 0.1]), name="a")
        with pytest.raises(ec.NonFiniteError, match="sharp"):
            ec.linalg.solve(a, np.array([1e-300, 1.0]))
    # x = (1, 1) and x♯ ≈ 1e160 representable, A[x] ≈ σ² x / a² ≈ 1e320 is not
    a = m.input_array(np.diag([1e-200, 1.0]), std=np.diag([1e-40, 0.1]), name="d")
    with pytest.raises(ec.NonFiniteError, match="bias"):
        ec.linalg.solve(a, np.array([1e-200, 1.0]))
    # det = 1 representable; d♯ = d (a⁻¹)₀₀ σ₀₀ = 1e310
    with pytest.raises(ec.NonFiniteError, match="sharp"):
        ec.linalg.det(m.input_array(np.diag([1e-200, 1e200]), std=np.diag([1e110, 0.0]), name="e"))
    # det = 1 + 1e-400 representable; A[d] = d tr(a⁻¹ A[a]) = 1e308 + 1e308
    e = 1e-200
    with pytest.raises(ec.NonFiniteError, match="bias"):
        ec.linalg.det(m.input_array([[e, 1.0], [-1.0, e]], std=0.0, bias=[[0.0, 1e308], [-1e308, 0.0]], name="f"))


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
    assert d1.value == pytest.approx(d2.value, rel=1e-15, abs=0.0)
    assert d1.bias == pytest.approx(d2.bias, rel=1e-13, abs=0.0)
    assert ec.linalg.inv([[x, 1.0], [1.0, y]]).shape == (2, 2)


def test_g18_subnormal_determinant_refused_with_its_size():
    m = ec.Model(order=1)
    a = m.input_array(0.01 * np.eye(160), std=0.0001)
    with pytest.raises(ec.NonFiniteError, match="subnormal"):
        ec.linalg.det(a)


def block_case(k):
    """25 blocks of determinant 1.1 to rounding, κ_s ≈ 2^42, and k entries 1.1: det S ≈ 2^(−1046.6 − 0.86 k)."""
    b = 2.0**20
    a = np.diag(np.full(50 + k, 1.1))
    a[:50, :50] = np.kron(np.eye(25), np.array([[b, b], [b, b + 1.1 / b]]))
    return a


def exact_det(a):
    """Exact determinant (rationals) of a matrix made of 2×2 diagonal blocks and diagonal entries."""
    d, i, n = Fraction(1), 0, len(a)
    while i < n:
        if i + 1 < n and a[i, i + 1] != 0.0:
            p, q, r, s = (Fraction(float(t)) for t in a[i:i + 2, i:i + 2].ravel())
            d, i = d * (p * s - q * r), i + 2
        else:
            d, i = d * Fraction(float(a[i, i])), i + 1
    return d


@pytest.mark.parametrize("case, order, sign", [("subnormal", 1, 1), ("subnormal", 2, -1), ("zero", 1, -1), ("zero", 2, 1),
                                               ("identity", 1, -1)])
def test_g18_det_whose_equilibrated_determinant_is_not_normal(case, order, sign):
    """Regression: det S was formed as a number before its exponent was restored. In the subnormal range the determinant
    was wrong in silence (1 % for the first case), and below it was refused, although det a is an ordinary number. One source, on the last entry, alone in its row and column: d♯ = d σ / a, and
    A[d] = d b / a."""
    av = {"subnormal": lambda: block_case(27), "zero": lambda: block_case(60), "identity": lambda: np.eye(1100)}[case]()
    av[-1, -1] *= sign
    n = len(av)
    m = ec.Model(order=order)
    sd, b = np.zeros((n, n)), np.zeros((n, n))
    sd[-1, -1], b[-1, -1] = 0.01, 0.02
    d = ec.linalg.det(m.input_array(av, std=sd, bias=b if order == 2 else None, name="a"))
    exact = exact_det(av)
    assert (exact < 0) == (sign < 0)
    assert abs(Fraction(d.value) / exact - 1) <= Fraction(1, 10**10)
    e = float(exact) / av[-1, -1]
    assert d.std == pytest.approx(0.01 * abs(e), rel=1e-10, abs=0.0)
    if order == 2:
        assert d.bias == pytest.approx(0.02 * e, rel=1e-10, abs=0.0)


def test_g18_det_whose_equilibrated_determinant_overflows():
    """Mirror: a Sylvester–Hadamard matrix H of order 512 times 2^-4: S = H/2, det S = 2^(2304 − 512) overflows,
    det a = 2^(2304 − 2048) does not."""
    h = np.ones((1, 1))
    while len(h) < 512:
        h = np.block([[h, h], [h, -h]])
    m = ec.Model(order=1)
    sd = np.zeros_like(h)
    sd[0, 0] = 2.0**-10
    d = ec.linalg.det(m.input_array(h * 2.0**-4, std=sd, name="a"))
    assert d.value == pytest.approx(2.0**256, rel=1e-10)            # det of a Sylvester matrix of order 2^k ≥ 4: > 0
    h[0] *= -1
    assert ec.linalg.det(m.input_array(h * 2.0**-4, std=0.0)).value == pytest.approx(-(2.0**256), rel=1e-10)
    # (a⁻¹)₀₀ = 2^4 / 512 = 2^-5
    assert d.std == pytest.approx(2.0**256 * 2.0**-5 * 2.0**-10, rel=1e-10)


def test_g18_numpy_routing():
    m = ec.Model(order=1)
    a = m.input_array([[2.0, 1.0], [1.0, 3.0]], std=0.1)
    assert np.linalg.det(a).value == pytest.approx(5.0)
    assert np.allclose(np.linalg.inv(a).values, np.linalg.inv([[2.0, 1.0], [1.0, 3.0]]), rtol=1e-14, atol=0)
    assert np.allclose(np.linalg.solve(a, np.array([1.0, 2.0])).values, [0.2, 0.6], rtol=1e-14, atol=0)
    assert np.allclose(np.dot(a, a).values, [[5.0, 5.0], [5.0, 10.0]], rtol=1e-15, atol=0)
