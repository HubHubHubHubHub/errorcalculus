"""G18, ``linalg``: a column of ``solve`` / ``inv`` that the floating-point check sends to the refinement is replaced by
the exact solution rounded once per entry (the floating-point number nearest to it), wherever the exact elimination is
affordable: an exact zero comes out as 0, never as rounding noise. The exact elimination (fraction-free Gauss–Jordan on
the integer form of the equilibrated matrix) is checked against rational arithmetic."""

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


def _check_adj(a):
    eq = linalg._Equilibrated(np.asarray(a, dtype=float))
    adj, d = eq._adj()
    _, lo, _ = eq._zform()
    n = len(a)
    S = [[F(float(eq.a[i, j])) * F(2) ** int(eq.er[i] + eq.ec[j]) for j in range(n)] for i in range(n)]
    for i in range(n):                                  # S · (adj diag(2^-lo) / d) = I, exactly
        for k in range(n):
            v = sum((S[i][j] * F(adj[j][k]) * F(2) ** -lo[k] for j in range(n)), F(0)) / d
            assert v == (1 if i == k else 0), (i, k)


@pytest.mark.parametrize("seed", range(12))
def test_exact_elimination_is_the_rational_inverse(seed):
    """adj and d of the fraction-free elimination: S⁻¹ = adj diag(2^-lo) / d exactly, for integer matrices, floats of
    ordinary scale and entries spread over 2^±600 (rows and columns), orders 1 to 10."""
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
            _check_adj(a)
            return


def test_exactly_singular_integer_form_refused_by_name():
    """An exactly singular integer form (built directly: no floating-point matrix with an accepted condition number is
    exactly singular in the cases measured) is refused by DomainError, not returned."""
    eq = linalg._Equilibrated(np.eye(3))
    eq._z = ([[1, 2, 3], [2, 4, 6], [1, 0, 1]], [0, 0, 0], [2, 3, 1])
    with pytest.raises(DomainError):
        eq._adj()
