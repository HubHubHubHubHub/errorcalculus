"""G14: taylor2_variance = exact mean and variance of the quadratic Taylor polynomial under normal inputs.

Oracle: the polynomial Q(z) = ∇F·δ + ½ δᵀHδ, δ = √s L z + s b, is built in sympy with exact rationals (∇F and H from
sympy at 40 digits), and its moments are computed monomial by monomial with E[z^m] = (m − 1)!! (independent
standard normals), without retyping the formula; plus a Monte Carlo on the polynomial itself. 1e-10.
No oracle here takes a derivative, a variance or a bias from the library; the factor L is that of the library, checked
against the declared covariance (L Lᵀ = C)."""

import math
import random

import numpy as np
import pytest
import sympy as sp

import errorcalculus as ec
from _helpers import SYMBOLS3, checked_factor, oracle, random_setup, random_tree


def gaussian_expectation(poly: sp.Poly) -> sp.Rational:
    total = sp.Integer(0)
    for monom, coeff in poly.terms():
        if any(e % 2 for e in monom):
            continue
        total += coeff * sp.prod([sp.factorial2(e - 1) if e else 1 for e in monom])
    return total


def moments(grad, H, L, b, s):
    """(E[Q], Var Q) for Q(z) = ∇F·δ + ½ δᵀHδ, δ = √s L z + s b, z ~ N(0, I_k), exactly (rationals)."""
    n, k = L.shape
    z = sp.symbols(f"z0:{max(k, 1)}")
    R = sp.Rational
    sq = sp.sqrt(R(s))
    delta = [sq * sum(R(float(L[i, j])) * z[j] for j in range(k)) + R(s) * R(float(b[i])) for i in range(n)]
    Q = sum(R(float(grad[i])) * delta[i] for i in range(n))
    Q += R(1, 2) * sum(R(float(H[i, j])) * delta[i] * delta[j] for i in range(n) for j in range(n))
    Q = sp.expand(Q)
    P = sp.Poly(Q, *z)
    m1 = gaussian_expectation(P)
    m2 = gaussian_expectation(sp.Poly(sp.expand(Q * Q), *z))
    return float(m1), float(m2 - m1**2), Q, z


SCALES = [sp.Rational(1, 4), sp.Rational(1, 100), sp.Rational(1, 10000)]


@pytest.mark.parametrize("s", SCALES, ids=["1/4", "1/100", "1/10000"])
@pytest.mark.parametrize("k", range(12))
def test_g14_random_compositions(k, s):
    rng = random.Random(70_000 + k)
    tree = random_tree(rng, SYMBOLS3, rng.randint(2, 4))
    m, xs, vals, C, b = random_setup(700 + k, order=2)
    if k % 3 == 0:                                    # b = 0: the formula of soerp and propagate
        m = ec.Model(order=2)
        xs = [*m.correlated(vals[:2], cov=C[:2, :2], bias=[0.0, 0.0]), m.input(vals[2], std=math.sqrt(C[2, 2]),
                                                                               bias=0.0)]
        b = np.zeros(3)
    func = lambda *X: tree.fun(list(X))  # noqa: E731
    F = func(*xs)
    if not isinstance(F, ec.Quantity):
        pytest.skip("constant composition")
    _, grad, H = oracle(tree, 3, vals)
    L = checked_factor(m, xs, C)
    mean, var, _, _ = moments(grad, H, L, b, s)
    r = ec.compare.taylor2_variance(func, list(xs), scale=float(s))
    scale_var = abs(var) + float(s) * float(np.abs(grad) @ np.abs(C) @ np.abs(grad))
    assert abs(r.variance - var) <= 1e-10 * scale_var, (r.variance, var)
    scale_mean = abs(mean) + float(s) * (abs(grad) @ np.abs(b) + 0.5 * np.sum(np.abs(H) * np.abs(C)))
    assert abs(r.bias - mean) <= 1e-10 * scale_mean, (r.bias, mean)
    p = 4 if np.any(b != 0) else 3
    assert r.n_evaluations == 1 + p * (p + 1) // 2


@pytest.mark.parametrize("k", range(3))
def test_g14_monte_carlo_on_the_polynomial(k):
    rng = random.Random(71_000 + k)
    tree = random_tree(rng, SYMBOLS3, 3)
    m, xs, vals, C, b = random_setup(710 + k, order=2)
    func = lambda *X: tree.fun(list(X))  # noqa: E731
    if not isinstance(func(*xs), ec.Quantity):
        pytest.skip("constant composition")
    _, grad, H = oracle(tree, 3, vals)
    L = checked_factor(m, xs, C)
    s = 0.25
    r = ec.compare.taylor2_variance(func, list(xs), scale=s)
    Z = np.random.default_rng(k).standard_normal((L.shape[1], 400_000))
    D = math.sqrt(s) * (L @ Z) + s * b[:, None]
    Q = grad @ D + 0.5 * np.einsum("in,ij,jn->n", D, H, D)
    se_mean = Q.std() / math.sqrt(Q.size)
    se_var = np.std((Q - Q.mean()) ** 2) / math.sqrt(Q.size)
    assert abs(Q.mean() - r.bias) <= 4 * se_mean
    assert abs(Q.var() - r.variance) <= 4 * se_var


def test_g14_first_order_and_reduction_to_soerp():
    """Order 1 (b = 0): variance = s ∇FᵀC∇F + ½ s² tr((HC)²), bias = ½ s tr(HC) (curvature only).

    ∇F and H come from sympy (real symbols, 40 digits), not from the library, and the first-order variance is
    ∇FᵀC∇F computed here, not the Γ of the engine."""
    m = ec.Model(order=1)
    x, y = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]])
    f = lambda x, y: x * x * y + ec.exp(y)  # noqa: E731
    X, Y = sp.symbols("x y", real=True)
    expr = X * X * Y + sp.exp(Y)
    at = {X: sp.Float(1.0, 40), Y: sp.Float(2.0, 40)}
    grad = np.array([float(sp.diff(expr, v).evalf(40, subs=at)) for v in (X, Y)])
    H = np.array([[float(sp.diff(expr, u, v).evalf(40, subs=at)) for v in (X, Y)] for u in (X, Y)])
    C = np.array([[0.04, 0.01], [0.01, 0.09]])
    s = 0.5
    r = ec.compare.taylor2_variance(f, [x, y], scale=s)
    assert r.variance == pytest.approx(s * grad @ C @ grad + 0.5 * s * s * np.trace(H @ C @ H @ C), rel=1e-13)
    assert r.bias == pytest.approx(0.5 * s * np.trace(H @ C), rel=1e-13, abs=0.0)
    assert any("first-order" in note for note in r.notes)


def test_g14_array_argument():
    """An array argument: func receives a QuantityArray of the (rebuilt) inputs."""
    m = ec.Model(order=2)
    v = m.input_array([0.5, 1.0, 1.5], std=[0.1, 0.2, 0.1], bias=[0.01, 0.0, -0.02])
    w = m.input(2.0, std=0.3)
    f = lambda v, w: (ec.sin(v) * w).sum() + (v @ v)  # noqa: E731
    g = lambda a, b_, c, w: ec.sin(a) * w + ec.sin(b_) * w + ec.sin(c) * w + a * a + b_ * b_ + c * c  # noqa: E731
    r1 = ec.compare.taylor2_variance(f, [v, w], scale=0.1)
    r2 = ec.compare.taylor2_variance(g, [v[0], v[1], v[2], w], scale=0.1)
    assert r1.variance == pytest.approx(r2.variance, rel=1e-13, abs=0.0)
    assert r1.bias == pytest.approx(r2.bias, rel=1e-13, abs=0.0)
