"""Shared test helpers: random compositions with a symbolic oracle (sympy, evaluated in mpmath at 40 digits)."""

from __future__ import annotations

import functools
import random

import mpmath
import numpy as np
import sympy as sp

import errorcalculus as ec

mpmath.mp.dps = 40

# Unary building blocks: (name, sympy builder, errorcalculus builder). Each keeps the argument inside the domain.
UNARY = [
    ("sin", sp.sin, ec.sin),
    ("cos", sp.cos, ec.cos),
    ("atan", sp.atan, ec.atan),
    ("tanh", sp.tanh, ec.tanh),
    ("asinh", sp.asinh, ec.asinh),
    ("erf", sp.erf, ec.erf),
    ("erfc", sp.erfc, ec.erfc),
    ("exp_tanh", lambda u: sp.exp(sp.tanh(u)), lambda u: ec.exp(ec.tanh(u))),
    ("expm1_sin", lambda u: sp.exp(sp.sin(u)) - 1, lambda u: ec.expm1(ec.sin(u))),
    # log(2 + u²), not log(1 + u²): for small u the latter is rounded to relative ε/u² (seen on a random composition of G1), and
    # everything downstream inherits it; log1p(u²) below covers small arguments accurately
    ("log_2pu2", lambda u: sp.log(2 + u**2), lambda u: ec.log(2 + u**2)),
    ("log1p_u2", lambda u: sp.log(1 + u**2), lambda u: ec.log1p(u**2)),
    ("log2", lambda u: sp.log(2 + u**2) / sp.log(2), lambda u: ec.log2(2 + u**2)),
    ("log10", lambda u: sp.log(2 + u**2) / sp.log(10), lambda u: ec.log10(2 + u * u)),
    ("sqrt", lambda u: sp.sqrt(1 + u**2), lambda u: ec.sqrt(1 + u**2)),
    ("asin", lambda u: sp.asin(sp.tanh(u) / 2), lambda u: ec.asin(ec.tanh(u) / 2)),
    ("acos", lambda u: sp.acos(sp.tanh(u) / 2), lambda u: ec.acos(ec.tanh(u) / 2)),
    ("atanh", lambda u: sp.atanh(sp.tanh(u) / 2), lambda u: ec.atanh(ec.tanh(u) / 2)),
    ("acosh", lambda u: sp.acosh(2 + u**2), lambda u: ec.acosh(2 + u**2)),
    ("cosh", lambda u: sp.cosh(sp.tanh(u)), lambda u: ec.cosh(ec.tanh(u))),
    ("sinh", lambda u: sp.sinh(sp.tanh(u)), lambda u: ec.sinh(ec.tanh(u))),
    ("tan", lambda u: sp.tan(sp.tanh(u)), lambda u: ec.tan(ec.tanh(u))),
    ("cube", lambda u: u**3, lambda u: u**3),
    ("pow07", lambda u: (1 + u**2) ** sp.Rational(7, 10), lambda u: (1 + u**2) ** 0.7),
    ("inv", lambda u: 1 / (1 + u**2), lambda u: 1 / (1 + u * u)),
    ("neg", lambda u: -u, lambda u: -u),
    ("square_np", lambda u: u**2, lambda u: np.square(u)),
]

BINARY = [
    ("add", lambda u, v: u + v, lambda u, v: u + v),
    ("sub", lambda u, v: u - v, lambda u, v: u - v),
    ("mul", lambda u, v: u * v, lambda u, v: u * v),
    ("div", lambda u, v: u / (1 + v**2), lambda u, v: u / (1 + v**2)),
    # oracle written atan(u / (2 + v²)), equal to atan2(u, 2 + v²) since the abscissa is > 0: sympy differentiates
    # sp.atan2 by cases and took 273 s on one composition
    ("atan2", lambda u, v: sp.atan(u / (2 + v**2)), lambda u, v: ec.atan2(u, 2 + v**2)),
    ("hypot", lambda u, v: sp.sqrt((1 + u**2) + v**2), lambda u, v: ec.hypot(ec.sqrt(1 + u**2), v)),
    # base 2 + u² rather than 1 + u²: log(1 + u²) rounded in floating point is ill-conditioned for small u (relative
    # error ε/u²), and the engine is exact with respect to the rounded intermediates, as any automatic
    # differentiation (one random composition of G1: 1.6e-10, while a one-ulp perturbation of the inputs moves 1e-15)
    ("powqq", lambda u, v: (2 + u**2) ** sp.tanh(v), lambda u, v: (2 + u**2) ** ec.tanh(v)),
    ("lin", lambda u, v: sp.Rational(3, 2) * u - v / 4 + 1, lambda u, v: 1.5 * u - v / 4 + 1),
]


class Tree:
    """A random composition: a sympy expression and the same function on errorcalculus objects."""

    def __init__(self, sym, fun, desc):
        self.sym = sym
        self.fun = fun
        self.desc = desc


def random_tree(rng: random.Random, symbols, depth: int) -> Tree:
    n = len(symbols)
    if depth == 0:
        if rng.random() < 0.85:
            i = rng.randrange(n)
            return Tree(symbols[i], lambda xs, i=i: xs[i], f"x{i}")
        c = sp.Rational(rng.randint(-9, 9) or 1, rng.randint(1, 5))
        cf = float(c)
        return Tree(c, lambda xs, cf=cf: cf, str(c))
    if rng.random() < 0.55:
        name, fs, fe = rng.choice(UNARY)
        a = random_tree(rng, symbols, depth - 1)
        return Tree(fs(a.sym), lambda xs, a=a, fe=fe: fe(a.fun(xs)), f"{name}({a.desc})")
    name, fs, fe = rng.choice(BINARY)
    a = random_tree(rng, symbols, depth - 1)
    b = random_tree(rng, symbols, rng.randrange(depth))
    if rng.random() < 0.5:
        a, b = b, a
    return Tree(fs(a.sym, b.sym), lambda xs, a=a, b=b, fe=fe: fe(a.fun(xs), b.fun(xs)), f"{name}({a.desc}, {b.desc})")


@functools.lru_cache(maxsize=None)
def derivatives(expr_srepr: str, nvars: int, point: tuple):
    """(F, ∇F, ∇²F) at the point, by sympy differentiation evaluated in mpmath (40 digits), as floats."""
    symbols = sp.symbols(f"x0:{nvars}", real=True)
    expr = sp.sympify(expr_srepr)
    assert expr.free_symbols <= set(symbols), "the oracle must use the real symbols of SYMBOLS3"
    grads = [sp.diff(expr, s) for s in symbols]
    hess = [[sp.diff(g, s) for s in symbols] for g in grads]
    f = sp.lambdify(symbols, [expr, grads, hess], modules="mpmath")
    val, g, H = f(*[mpmath.mpf(p) for p in point])
    return float(val), np.array([float(t) for t in g]), np.array([[float(t) for t in row] for row in H])


def oracle(tree: Tree, nvars: int, point) -> tuple:
    return derivatives(sp.srepr(tree.sym), nvars, tuple(float(p) for p in point))


# real symbols: with symbols of unknown sign, sympy's assumption queries made one gradient take 289 s
SYMBOLS3 = sp.symbols("x0:3", real=True)


def random_setup(seed: int, *, order=2, bias_breakdown=False, correlated=True):
    """A model with 3 inputs: a correlated pair (group 'c') and an independent input, with non-zero biases."""
    rs = np.random.default_rng(seed)
    m = ec.Model(order=order, bias_breakdown=bias_breakdown)
    vals = rs.uniform(-1.5, 1.5, 3)
    sds = rs.uniform(0.05, 0.5, 3)
    rho = rs.uniform(-0.9, 0.9) if correlated else 0.0
    C = np.diag(sds**2)
    C[0, 1] = C[1, 0] = rho * sds[0] * sds[1]
    b = rs.uniform(-0.1, 0.1, 3) if order == 2 else None
    pair = m.correlated(vals[:2], cov=C[:2, :2], bias=None if b is None else b[:2], group="c", names=["u", "v"])
    w = m.input(vals[2], std=sds[2], bias=None if b is None else b[2], name="w")
    xs = [*pair, w]
    return m, xs, vals, C, (np.zeros(3) if b is None else b)


def sharp_matrix(m: ec.Model, xs) -> np.ndarray:
    """Rows: the sharps of xs on the model's sources (the factor L of the oracle)."""
    names = m.sources
    return np.array([[q.sharp.get(s, 0.0) for s in names] for q in xs])


def checked_factor(m: ec.Model, xs, C) -> np.ndarray:
    """sharp_matrix(m, xs), after checking L Lᵀ = C, the DECLARED covariance: an oracle that takes L from the library
    would otherwise follow a wrong factorisation of the inputs."""
    L = sharp_matrix(m, xs)
    sd = np.sqrt(np.diag(C))
    assert np.all(np.abs(L @ L.T - C) <= 1e-14 * np.outer(sd, sd)), (L @ L.T, C)
    return L


def sharp_vector(m: ec.Model, q) -> np.ndarray:
    if not isinstance(q, ec.Quantity):
        return np.zeros(len(m.sources))
    return np.array([q.sharp.get(s, 0.0) for s in m.sources])


def close(got, exp, scale, rtol) -> bool:
    return abs(got - exp) <= rtol * scale
