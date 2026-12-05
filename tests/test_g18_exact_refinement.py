"""G18, ``linalg``: a column of ``solve`` / ``inv`` that the floating-point check sends to the refinement is replaced by
the exact solution rounded once per entry (the floating-point number nearest to it), wherever the exact elimination is
affordable: an exact zero comes out as 0, never as rounding noise. The exact elimination (fraction-free LU factorisation
of the integer form of the equilibrated matrix, and the adjugate built from it) is checked against rational arithmetic."""

from fractions import Fraction as F

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import linalg
from errorcalculus.errors import DomainError

CASE12 = [[0, 1, 3, -1, 3, 0, -3, 0, 0, -1, 0, 0], [3, 0, 0, 0, -2, 0, -1, 3, 1, 3, -3, 0],
          [0, -2, 3, -3, -1, 3, -2, 2, 3, -1, 2, 0], [3, 0, 0, -3, 2, 0, -2, 0, 0, 0, 0, -3],
          [0, 0, 1, 3, 0, 0, -3, 0, 0, 0, 3, -2], [0, 2, 0, 2, -3, 2, 0, 0, 2, 3, -2, 0],
          [-3, -3, -2, 3, -2, -3, -2, 0, 0, 2, 1, 0], [0, 3, 3, 2, -2, -2, 0, 0, -1, 1, -1, 3],
          [0, -1, 2, 0, 0, 0, -3, 1, 0, 0, 0, 1], [1, -1, 2, 0, 0, 0, 0, 3, 1, -1, 3, 3],
          [-2, -1, -2, -3, 0, 3, 0, 0, 0, -3, 2, -2], [0, 2, 1, 1, 0, 0, 0, -2, 0, 0, 0, 3]]


def _sparse_integer(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(-3, 4, (n, n)).astype(float) * (rng.uniform(size=(n, n)) < 0.15)
    a[np.arange(n), rng.permutation(n)] = rng.choice([-2.0, -1.0, 1.0, 2.0, 3.0], n)
    std = np.where(rng.uniform(size=(n, n)) < 0.3, 0.1, 0.0) * (a != 0)
    return a, std


def _case(name):
    if name == "case12":
        a = np.array(CASE12, dtype=float)
        std = 0.1 * (np.abs(a) == 3)
    elif name == "laplacian36":
        T = 2 * np.eye(6) - np.eye(6, k=1) - np.eye(6, k=-1)
        a = np.kron(T, np.eye(6)) + np.kron(np.eye(6), T)
        std = 0.01 * np.eye(36)
    else:
        n = int(name[-2:])
        for seed in range(100):
            a, std = _sparse_integer(n, seed)
            if abs(np.linalg.det(a)) > 0.5 and np.linalg.cond(a) < 1e4:
                break
    return a, std


def _rational_inverse(a):
    n = len(a)
    M = [[F(float(a[i][j])) for j in range(n)] + [F(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [v / M[c][c] for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [row[n:] for row in M]


@pytest.mark.parametrize("name", ["case12", "laplacian36", "integer40", "integer48", "integer64"])
def test_solve_a_a_refined_columns_are_the_identity_exactly(name):
    """solve(a, a) of sparse integer matrices of orders 12 to 64 and of a 5-point Laplacian: each column is either the
    result of the factorisation, accepted by the floating-point check (bit for bit as in earlier versions), or, if it
    was sent to the refinement, the column of the identity exactly (its zeros 0, not rounding noise), with a zero sharp
    (b♯ − a♯ x is then formed exactly 0); and on each of these matrices some columns are refined."""
    a, std = _case(name)
    n = len(a)
    m = ec.Model(order=1)
    A = m.input_array(a, std=std)
    q = ec.linalg.solve(A, A)
    eq = linalg._Equilibrated(a)
    X0 = np.ldexp(np.linalg.solve(eq.S, np.ldexp(a, eq.er[:, None])), eq.ec[:, None])
    I = np.eye(n)
    refined = 0
    for j in range(n):
        if np.array_equal(q.values[:, j], I[:, j]) and not np.array_equal(X0[:, j], I[:, j]):
            refined += 1
            assert np.all(q.std[:, j] == 0.0), j
        else:
            assert np.array_equal(q.values[:, j], X0[:, j]), j
    assert refined > 0


def test_solve_order_10_spanning_the_range_correctly_rounded():
    """Order 10, entries from 2^-474 to 2^499 (the columns are sent to the refinement): each component is the
    floating-point number nearest to the exact solution (rational arithmetic), not only within 1e-13 of it."""
    from test_g17_extreme_scales import _SPAN10_A, _SPAN10_B
    a = [[float.fromhex(v) for v in r] for r in _SPAN10_A]
    b = [float.fromhex(v) for v in _SPAN10_B]
    n = len(a)
    ai = _rational_inverse(a)
    m = ec.Model(order=1)
    q = ec.linalg.solve(np.array(a), ec.array([m.input(b[0], std=1.0)] + b[1:]))
    for i in range(n):
        x = sum((ai[i][j] * F(b[j]) for j in range(n)), F(0))
        assert q.values[i] == float(x), i


def _check_zsolve(a, rng):
    eq = linalg._Equilibrated(np.asarray(a, dtype=float))
    Z, lo, _ = eq._zform()
    n = len(a)
    S = [[F(float(eq.a[i, j])) * F(2) ** int(eq.er[i] + eq.ec[j]) for j in range(n)] for i in range(n)]
    for i in range(n):                                  # S = diag(2^lo) Z, exactly
        assert all(S[i][j] == F(Z[i][j]) * F(2) ** lo[i] for j in range(n)), i
    cs = [[int(i == k) for i in range(n)] for k in range(n)]
    cs += [[int(v) for v in rng.integers(-(2 ** 60), 2 ** 60, n)] for _ in range(3)]
    cs.append([0] * n)
    for c in cs:                                        # Z t = d c, exactly, with d = ± det Z ≠ 0
        t, d = eq._zsolve(c)
        assert d != 0
        assert all(sum(Z[i][j] * t[j] for j in range(n)) == d * c[i] for i in range(n)), c
        assert eq._zadj(c) == (t, d), c                 # the adjugate, built from the factorisation: the same pair
    assert eq._lu() is eq._lu()                         # factorised once per matrix
    assert eq._adjt() is eq._adjt()                     # its adjugate too


@pytest.mark.parametrize("seed", range(12))
def test_exact_elimination_is_the_rational_inverse(seed):
    """The fraction-free LU factorisation of the integer form Z of S and its solve: Z t = d c exactly, for unit vectors
    (the columns of d Z⁻¹), random integers and 0, for integer matrices, floats of ordinary scale and entries spread
    over 2^±600 (rows and columns), orders 1 to 10."""
    rng = np.random.default_rng(seed)
    n = 1 + seed % 10
    while True:
        if seed % 3 == 0:
            a = rng.integers(-3, 4, (n, n)).astype(float)
        elif seed % 3 == 1:
            a = rng.standard_normal((n, n))
        else:
            a = rng.standard_normal((n, n)) * np.ldexp(1.0, rng.integers(-600, 601, (n, n)))
        try:
            eq_ok = linalg._Equilibrated(a) is not None
        except DomainError:
            eq_ok = False
        if eq_ok:
            _check_zsolve(a, rng)
            return


def test_exact_solve_with_row_swaps_and_a_zero_diagonal():
    """Pivots taken off the diagonal (a zero diagonal, and a pivot of fewer bits lower in its column): the solve applies
    the row permutation of the factorisation to the right-hand side."""
    rng = np.random.default_rng(7)
    _check_zsolve([[0.0, 3.0, 1.0, 0.0], [5.0, 0.0, 2.0, 1.0], [1.0, 1.0, 0.0, 7.0], [2.0, 0.0, 9.0, 0.0]], rng)
    a = rng.integers(-9, 10, (12, 12)).astype(float)
    np.fill_diagonal(a, 0.0)
    a[np.arange(12), (np.arange(12) + 1) % 12] = 2.0 ** 40 + 1.0
    _check_zsolve(a, rng)


def test_exact_columns_switch_to_the_adjugate_for_many_columns():
    """One column is solved on the factorisation directly (no adjugate built: n² operations instead of n³); many
    columns of one matrix go through the adjugate, built once from the factorisation, each column then a product
    without division. Same pair (t, d) either way, so the same bits."""
    rng = np.random.default_rng(3)
    n = 12
    a = rng.standard_normal((n, n)) * np.ldexp(1.0, rng.integers(-300, 301, (n, n)))
    one = linalg._Equilibrated(a)
    many = linalg._Equilibrated(a)
    _, lo, _ = one._zform()
    cs = [[int(v) for v in rng.integers(-(2 ** 50), 2 ** 50, n)] for _ in range(n)]
    xr1 = {(j, 0): (cs[0][j], lo[j]) for j in range(n)}
    one._exact_columns(np.ones((n, 1)), xr1, np.ones((1, 1), dtype=bool))
    assert not hasattr(one, "_adjd")
    xr = {(j, c): (cs[c][j], lo[j]) for j in range(n) for c in range(n)}
    XM, XE = many._exact_columns(np.ones((n, n)), xr, np.ones((1, n), dtype=bool))
    assert hasattr(many, "_adjd")
    for c in range(n):                                  # the same rounded entries as the direct solve, column by column
        t, d = many._zsolve(cs[c])
        for i in range(n):
            if t[i]:
                assert (XM[i, c], XE[i, c]) == linalg._ext.xdiv(t[i], d, int(many.ec[i])), (i, c)


def test_exact_columns_adjugate_threshold_counts_only_solved_columns():
    """The adjugate costs about 0.8 n direct solves to build: it is built once the columns solved directly for the
    matrix (over all calls) reach max(2, 4n/5), or when one call has that many columns left to solve. Zero and non-finite
    right-hand sides are not solved, so they do not count."""
    rng = np.random.default_rng(5)
    n = 12                                              # threshold 9
    a = rng.standard_normal((n, n)) * np.ldexp(1.0, rng.integers(-300, 301, (n, n)))
    eq = linalg._Equilibrated(a)
    _, lo, _ = eq._zform()
    cs = [[int(v) for v in rng.integers(-(2 ** 50), 2 ** 50, n)] for _ in range(n)]
    RM = np.ones((n, n))
    RM[:, 1] = np.nan                                   # column 1: not finite; columns 2–11: zero (absent from xr)
    xr = {(j, 0): (cs[0][j], lo[j]) for j in range(n)}
    eq._exact_columns(RM, xr, np.ones((1, n), dtype=bool))
    assert not hasattr(eq, "_adjd")                     # one column solved, not twelve
    eq2 = linalg._Equilibrated(a)
    got = []
    for c in range(n):                                  # one column a call: direct until 9 solved, then the adjugate
        XM, XE = eq2._exact_columns(np.ones((n, 1)), {(j, 0): (cs[c][j], lo[j]) for j in range(n)},
                                    np.ones((1, 1), dtype=bool))
        assert hasattr(eq2, "_adjd") == (c >= 9), c
        got.append((XM[:, 0].tolist(), XE[:, 0].tolist()))
    eq3 = linalg._Equilibrated(a)
    for c in range(n):                                  # the same entries as the direct solve
        t, d = eq3._zsolve(cs[c])
        assert got[c] == ([linalg._ext.xdiv(v, d, int(eq3.ec[i]))[0] if v else 0.0 for i, v in enumerate(t)],
                          [linalg._ext.xdiv(v, d, int(eq3.ec[i]))[1] if v else 0 for i, v in enumerate(t)]), c


def test_exactly_singular_integer_form_refused_by_name():
    """An exactly singular integer form (built directly: no floating-point matrix with an accepted condition number is
    exactly singular in the cases measured) is refused by DomainError, not returned."""
    eq = linalg._Equilibrated(np.eye(3))
    eq._z = ([[1, 2, 3], [2, 4, 6], [1, 0, 1]], [0, 0, 0], [2, 3, 1])
    with pytest.raises(DomainError):
        eq._lu()


def _rat_solve(a, b):
    ai = _rational_inverse(a)
    return [sum((ai[i][j] * F(float(b[j])) for j in range(len(b))), F(0)) for i in range(len(b))]


def test_failing_columns_retried_exactly_as_before():
    """Order 32: an integer block whose columns of solve(A, A) the floating-point refinement cannot settle (exact zeros
    computed as noise), next to rows with tiny entries 2^-850 to 2^-900 (rows of about 900 bits: the exact elimination
    is beyond its cost estimate), and a right-hand side with one column out of range. The columns that fail in floating
    point are solved exactly (as the rational retry of earlier versions did), not refused, whatever the other columns."""
    blk = [[2.0, -3.0, 2.0, 0.0, 0.0], [1.0, 0.0, 0.0, -2.0, 2.0], [0.0, -1.0, 0.0, -2.0, 0.0],
           [0.0, 0.0, -1.0, 0.0, 1.0], [-3.0, 2.0, 2.0, 0.0, 3.0]]
    n = 32
    a = np.eye(n)
    std = np.zeros((n, n))
    a[:5, :5] = blk
    std[0, 2] = std[1, 4] = 0.1
    rng = np.random.default_rng(1)
    for i in range(5, n - 1):
        for j in range(i + 1, n):
            a[i, j] = rng.choice([-1.0, 1.0]) * 2.0 ** -int(rng.integers(850, 901))
    assert not linalg._Equilibrated(a)._exact_affordable()
    m = ec.Model(order=1)
    A = m.input_array(a, std=std)
    c = np.zeros(n)
    c[0], c[10] = 1.0, 2.0 ** -1060
    B = ec.array([[A[i, j] for j in range(n)] + [float(c[i])] for i in range(n)])
    q = ec.linalg.solve(A, B)
    for col in (0, 1, 2, 3, 4, n):
        x = _rat_solve(a, [a[i, col] if col < n else c[i] for i in range(n)])
        top = max(abs(v) for v in x)
        assert max(abs(F(float(q.values[i, col])) - x[i]) for i in range(n)) <= F(1, 10 ** 12) * top, col


def test_cost_estimate_applies_from_order_9():
    """Above order 8 the exact elimination is used only within its cost estimate, at every order (it was skipped up to
    order 32: 28 s for the elimination alone at order 32 with rows of 1000 bits); an integer matrix stays affordable."""
    n = 24
    a = np.eye(n)
    for i in range(n - 1):
        a[i, i + 1] = 2.0 ** -(850 + i)
    assert not linalg._Equilibrated(a)._exact_affordable()
    assert linalg._Equilibrated(_case("integer40")[0])._exact_affordable()


_B5 = 5 * (2 * 2 ** 50 + 1) + 1          # b = _B5 · 2^-1075: b / 5 = (2^51 + 1.2) · 2^-1075, its 53 bits on a tie


@pytest.mark.parametrize("a, b", [([[5.0]], [_B5]), ([[5.0, 1.0], [0.0, 1.0]], [_B5, 0]),
                                  ([[2.0 ** 106, 1.0], [2.0 ** 40 + 1, 1.0]], [2 ** 106, 0])])
def test_subnormal_results_rounded_once(a, b):
    """A refined entry below 2^-1022 is rounded once, to the subnormal grid: not to 53 bits, then again to the grid
    (an exact (2^50 + 0.6)·2^-1074 came out as 2^50·2^-1074; an exact 2^-1075 (1 + 2^-66) came out as 0, its nearest
    float being 2^-1074)."""
    bf = [float(F(v, 2 ** 1075)) for v in b]
    assert [F(v) for v in bf] == [F(v, 2 ** 1075) for v in b]
    m = ec.Model(order=1)
    A = m.input_array(np.array(a), std=0.1 * (np.array(a) != 0))
    q = ec.linalg.solve(A, np.array(bf))
    x = _rat_solve(a, bf)
    for i in range(len(b)):
        assert q.values[i] == float(x[i]), i


def test_subnormal_results_rounded_once_sweep():
    """1×1 systems c x = b with x subnormal, for several divisors and numerators: each result is the nearest float."""
    m = ec.Model(order=1)
    for c in (3, 5, 7, 9, 11, 13):
        for j in (2 ** 50, 2 ** 50 + 2, 2 ** 49 + 6, 2 ** 51 - 2, 12345678, 2 ** 40):
            for delta in (1, -1, 2, -2):
                bn = c * (2 * j + 1) + delta
                bb = float(F(bn, 2 ** 1075))
                if bn % 2 or F(bb) != F(bn, 2 ** 1075):
                    continue
                x = ec.linalg.solve(m.input_array(np.array([[float(c)]]), std=0.1), np.array([bb])).values[0]
                assert x == float(F(bb) / c), (c, j, delta)
    for c in (5 * 2.0 ** 1021, 7 * 2.0 ** 1021, 1.1 * 2.0 ** 1023):
        assert ec.linalg.inv(m.input_array(np.array([[c]]), std=1.0)).values[0, 0] == float(1 / F(c)), c


def test_outer_products_have_the_bits_of_einsum():
    """The products of the right-hand side formed by broadcasting have the bits of einsum, signs of zeros included
    (einsum gives +0 for (−0)·x), for products that do not underflow: every use in ``linalg`` multiplies mantissas
    (|m| ≥ 1/2) or their halves of 26 bits."""
    rng = np.random.default_rng(0)
    A = rng.choice([-0.0, 0.0, 1.5, -2.0], (4, 5))
    B = rng.choice([-0.0, 0.0, 3.0, -1.0], (5, 3))
    for spec, u, v in (("ij,jk->ijk", A, B), ("ij,j->ij", A, B[:, 0]), ("ij,kj->ikj", A, B.T)):
        r, e = linalg._outer(spec, u, v), np.einsum(spec, u, v)
        assert np.array_equal(r, e) and np.array_equal(np.signbit(r), np.signbit(e))
