"""G20: sensitivities gives the exact gradient and Hessian (paired mode of the engine), against sympy.

The Hessian is tested through every contraction site that feeds A (scalar engine, arrays, matmul, linalg.solve,
linalg.det, wrap): a site left in the ordinary mode would give a wrong Hessian silently. Through those sites, each
entry is checked at the scale of its own terms, those that the chain rule adds up node by node.
"""

import random
import warnings

import mpmath
import numpy as np
import pytest
import sympy as sp

import errorcalculus as ec
from _helpers import SYMBOLS3, oracle, random_tree


def sym_hessian(expr, syms, at):
    mpmath.mp.dps = 40
    subs = {s: sp.Float(float(v), 40) for s, v in zip(syms, at)}
    g = np.array([float(sp.diff(expr, s).evalf(40, subs=subs)) for s in syms])
    H = np.array([[float(sp.diff(expr, s, t).evalf(40, subs=subs)) for t in syms] for s in syms])
    return g, H


@pytest.mark.parametrize("k", range(40))
def test_g20(k):
    rng = random.Random(50_000 + k)
    tree = random_tree(rng, SYMBOLS3, rng.randint(2, 5))
    at = np.random.default_rng(k).uniform(-1.5, 1.5, 3)
    func = lambda *xs: tree.fun(list(xs))  # noqa: E731
    g, H = ec.sensitivities(func, at=at, hessian=True)
    F, g_exp, H_exp = oracle(tree, 3, at)
    scale_g = max(np.max(np.abs(g_exp)), 1e-300)
    assert np.max(np.abs(g - g_exp)) <= 1e-12 * scale_g
    # paired mode: each entry exact at the scale of its own terms; the random trees are well conditioned, so the
    # entry itself (with a floor at 1e-12 of the largest entry, for the cancellations of the trees) is the scale
    assert np.all(np.abs(H - H_exp) <= 1e-12 * np.abs(H_exp) + 1e-13 * np.max(np.abs(H_exp)))
    assert np.array_equal(H, H.T)
    assert np.array_equal(ec.sensitivities(func, at=at), g)


def test_g20_constant_and_warning():
    g = ec.sensitivities(lambda a, b: 3.0, at=[1.0, 2.0])
    assert np.array_equal(g, [0.0, 0.0])
    g, H = ec.sensitivities(lambda a, b: 3.0, at=[1.0, 2.0], hessian=True)
    assert np.array_equal(H, np.zeros((2, 2)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ec.sensitivities(lambda *xs: xs[0] * xs[1], at=np.ones(201), hessian=False)
        assert not [x for x in w if issubclass(x.category, RuntimeWarning)]


class _Stop(Exception):
    pass


def test_g20_warning_beyond_200_with_hessian():
    def func(*xs):  # stops at the first second-order evaluation, after the warning
        if xs[0].model.order == 2:
            raise _Stop
        return xs[0] * xs[1]

    with pytest.warns(RuntimeWarning, match="n = 201"), pytest.raises(_Stop):
        ec.sensitivities(func, at=np.ones(201), hessian=True)


def test_g20_number_of_passes():
    calls = []

    def func(*xs):
        calls.append(xs[0].model.order)
        return xs[0] * xs[1] * xs[2] * xs[3]

    ec.sensitivities(func, at=[1.0, 2.0, 3.0, 4.0], hessian=True)
    assert calls.count(1) == 1 and calls.count(2) == 10  # n(n+1)/2 paired passes


@pytest.mark.parametrize("haa, hbb, hab", [
    (5e10, 5e10, 1e-3),        # coupling 1e-3 against diagonals 5e10, to 1e-12
    (2e8 / 3, 2e8 / 3, 0.1),   # a scaled polarisation loses ~1e-8 here
    (1e8, 1e-8, 1.0),
    (1e10, 1e-6, 0.5),
])
def test_g20_dominant_diagonal(haa, hbb, hab):
    f = lambda a, b: 0.5 * haa * a * a + 0.5 * hbb * b * b + hab * a * b  # noqa: E731
    _, H = ec.sensitivities(f, at=(0.3, -0.2), hessian=True)
    assert abs(H[0, 1] - hab) <= 1e-12 * abs(hab)
    assert H[0, 0] == pytest.approx(haa, rel=1e-14)
    assert H[1, 1] == pytest.approx(hbb, rel=1e-14, abs=0.0)


def test_g20_review_example():
    """exp(10a) + exp(10b) + 1e-3 sin(ab) at (2, 2); scaled polarisation: 3.6e-4 relative on H_ab."""
    a, b = sp.symbols("a b", real=True)
    expr = sp.exp(10 * a) + sp.exp(10 * b) + sp.Rational(1, 1000) * sp.sin(a * b)
    _, H = ec.sensitivities(lambda a, b: ec.exp(10 * a) + ec.exp(10 * b) + 1e-3 * ec.sin(a * b), at=(2.0, 2.0),
                            hessian=True)
    _, H_exp = sym_hessian(expr, (a, b), (2.0, 2.0))
    assert abs(H[0, 1] - H_exp[0, 1]) <= 1e-12 * abs(H_exp[0, 1])


def test_g20_noise_diagonal():
    """Counterexample to polarisation: the diagonal is rounding noise (exactly 0), H_ab = 1."""
    f = lambda a, b: ec.cosh(5 * a + 5 * b) - ec.cosh(5 * a) * ec.cosh(5 * b) - ec.sinh(5 * a) * ec.sinh(5 * b) + a * b  # noqa: E731,E501
    _, H = ec.sensitivities(f, at=(0.3, 0.4), hessian=True)
    # the terms of the recursion are of the order of 25 cosh(3.5) ≈ 4e2: exact at that scale
    assert abs(H[0, 1] - 1.0) <= 1e-12 * 25 * np.cosh(3.5)


# --- the Hessian through every contraction site --------------------------------------------------------------------
A, B, C = sp.symbols("a b c", real=True)
AT = (0.7, -0.4, 1.3)


def _site_arrays(a, b, c):
    v = ec.array([a, b, c])
    w = ec.array([b, c, a])
    return (ec.exp(v * w) + ec.sin(v) * w ** 2).sum()


def _site_matmul(a, b, c):
    v = ec.array([a, b])
    M = ec.array([[a, b * c], [ec.sin(c), a * b]])
    return v @ M @ v


def _site_solve(a, b, c):
    M = ec.array([[a + 2.0, b], [c, a * c + 3.0]])
    x = ec.linalg.solve(M, ec.array([b, 1.0 + c * c]))
    return x[0] * x[1] + x[0]


def _site_inv(a, b, c):
    M = ec.array([[a + 2.0, b], [c, a * c + 3.0]])
    return ec.linalg.inv(M)[0, 1]


def _site_det(a, b, c):
    M = ec.array([[a + 2.0, b * c, 0.5], [ec.sin(a), c + 3.0, b], [a * b, 1.0, c * c + 2.0]])
    return ec.linalg.det(M)


_poly = ec.wrap(lambda x, y: x * x * y + y ** 3,
                gradient=lambda x, y: [2 * x * y, x * x + 3 * y * y],
                hessian=lambda x, y: [[2 * y, 2 * x], [2 * x, 6 * y]])


def _site_wrap(a, b, c):
    return _poly(a * c, ec.sin(b)) + a


def _site_wrap_numeric(a, b, c):
    f = ec.wrap(lambda x, y: np.exp(x) * np.cos(y))
    return f(a, b * c)


def _site_cancelling(a, b, c):
    return ec.exp(a + b) * ec.exp(-a / 3) * ec.exp(-2 * a / 3) + c * c


def _site_dense_unary_binary(a, b, c):
    v = ec.array([a, b])
    w = ec.array([c, a])
    return (ec.atan2(v, 2.0 + w * w) + ec.hypot(v, w) + (v * v + 1.0) ** w.values + (v ** 2 + 1.0) ** w).sum()


_SM = sp.Matrix([[A + 2, B], [C, A * C + 3]])
_SX = _SM.LUsolve(sp.Matrix([B, 1 + C * C]))
SITES = [
    ("arrays", _site_arrays,
     sum(sp.exp(p * q) + sp.sin(p) * q**2 for p, q in [(A, B), (B, C), (C, A)])),
    ("matmul", _site_matmul,
     (sp.Matrix([[A, B]]) * sp.Matrix([[A, B * C], [sp.sin(C), A * B]]) * sp.Matrix([A, B]))[0, 0]),
    ("solve", _site_solve, _SX[0] * _SX[1] + _SX[0]),
    ("inv", _site_inv, _SM.inv()[0, 1]),
    ("det", _site_det,
     sp.Matrix([[A + 2, B * C, sp.Rational(1, 2)], [sp.sin(A), C + 3, B], [A * B, 1, C * C + 2]]).det()),
    ("wrap", _site_wrap, (A * C) ** 2 * sp.sin(B) + sp.sin(B) ** 3 + A),
    # = exp(b) + c²: the derivatives in a are 0, sums of terms that cancel up to rounding, and sympy would simplify
    # the product as soon as it is built
    ("cancelling", _site_cancelling,
     sp.Mul(sp.exp(A + B), sp.exp(-A / 3), sp.exp(-2 * A / 3), evaluate=False) + C**2),
    ("dense_unary_binary", _site_dense_unary_binary,
     sum(sp.atan(p / (2 + q**2)) + sp.sqrt(p**2 + q**2) + (p**2 + 1)**qv + (p**2 + 1)**q
         for p, q, qv in [(A, C, sp.Float(AT[2], 40)), (B, A, sp.Float(AT[0], 40))])),
]


def chain_rule_scales(expr, syms, at):
    """For each entry of ∇F and ∇²F, the sum of the absolute values of the terms that the chain rule adds up, node by
    node on the tree of ``expr`` as it is written: for a node f(u₁, …, u_r),
    G = Σ|f_k| G_k and 𝓗 = Σ|f_k| 𝓗_k + Σ|f_kl| G_k G_lᵀ. The derivative is never formed as a symbolic expression, so
    that sympy cannot merge terms which a computation adds separately. The scale bounds the entry from above, and it
    is 0 only if every term of the entry is 0 at the point."""
    n = len(syms)
    subs = {s: sp.Float(float(v), 40) for s, v in zip(syms, at)}
    index = {s: i for i, s in enumerate(syms)}

    def visit(node):
        if node in index:
            return np.eye(n)[index[node]], np.zeros((n, n))
        if not node.free_symbols:
            return np.zeros(n), np.zeros((n, n))
        # the arguments that depend on the variables become dummies; the others (exponents, coefficients) stay numbers
        pos = [k for k, u in enumerate(node.args) if u.free_symbols]
        dummies = sp.symbols(f"u0:{len(pos)}", real=True)
        args = list(node.args)
        for d, k in zip(dummies, pos):
            args[k] = d
        f = node.func(*args)
        here = {d: node.args[k].evalf(40, subs=subs) for d, k in zip(dummies, pos)}
        children = [visit(node.args[k]) for k in pos]
        g, H = np.zeros(n), np.zeros((n, n))
        for d, (gd, Hd) in zip(dummies, children):
            fd = sp.diff(f, d)
            w = abs(float(fd.evalf(40, subs=here)))
            g += w * gd
            H += w * Hd
            for e, (ge, _) in zip(dummies, children):
                H += abs(float(sp.diff(fd, e).evalf(40, subs=here))) * np.outer(gd, ge)
        return g, H

    return visit(expr)


@pytest.mark.parametrize("name, func, expr", SITES, ids=[s[0] for s in SITES])
def test_g20_through_sites(name, func, expr):
    """Each entry to 1e-12 of the scale of its own terms (no floor at the largest entry): a small entry next to large
    ones is checked at its own scale, and an entry without any term (the coupling b-c of the dense site) must be 0.
    The bound relative to the largest entry is kept as well: where the terms of an entry cancel, their scale can
    exceed the largest entry, and the per-entry bound alone would then be the looser one."""
    g, H = ec.sensitivities(func, at=AT, hessian=True)
    g_exp, H_exp = sym_hessian(expr, (A, B, C), AT)
    g_scale, H_scale = chain_rule_scales(expr, (A, B, C), AT)
    assert np.all(np.abs(g - g_exp) <= 1e-12 * g_scale), (g, g_exp)
    assert np.all(np.abs(H - H_exp) <= 1e-12 * H_scale), (H, H_exp)
    assert np.max(np.abs(g - g_exp)) <= 1e-12 * np.max(np.abs(g_exp))
    assert np.max(np.abs(H - H_exp)) <= 1e-12 * np.max(np.abs(H_exp)), (H, H_exp)


def test_g20_wrap_numeric_hessian():
    """A wrapped function without derivatives: the paired mode contracts its numerical Hessian (1e-4, G19)."""
    g, H = ec.sensitivities(_site_wrap_numeric, at=AT, hessian=True)
    g_exp, H_exp = sym_hessian(sp.exp(A) * sp.cos(B * C), (A, B, C), AT)
    assert np.max(np.abs(H - H_exp)) <= 1e-4 * np.max(np.abs(H_exp))
