"""Five reference cases: random trees drawn with the seed 20261201, the
first five with |A| > 1e-3 and Γ > 1e-4. The functions are written with errorcalculus, so they take quantities as
well as NumPy arrays of samples."""

from __future__ import annotations

import random

import numpy as np

import errorcalculus as ec

UNARY = ["exp", "log", "sqrt", "sin", "cos", "atan", "pow"]
BINARY = ["add", "sub", "mul", "div"]
FUN = {"exp": ec.exp, "log": ec.log, "sqrt": ec.sqrt, "sin": ec.sin, "cos": ec.cos, "atan": ec.atan}


def tree(rng, depth):
    if depth == 0 or rng.random() < 0.15:
        return ("var", rng.randrange(3))
    if rng.random() < 0.45:
        op = rng.choice(UNARY)
        p = rng.choice([-1.5, -1.0, 0.5, 2.0, 3.0]) if op == "pow" else None
        return (op, tree(rng, depth - 1), p)
    return (rng.choice(BINARY), tree(rng, depth - 1), tree(rng, depth - 1))


def evaluate(t, X):
    tag = t[0]
    if tag == "var":
        return X[t[1]]
    if tag in BINARY:
        a, b = evaluate(t[1], X), evaluate(t[2], X)
        if tag == "add":
            return a + b
        if tag == "sub":
            return a - b
        if tag == "mul":
            return a * b
        return a / (b * b + 1)
    u = evaluate(t[1], X)
    if tag == "exp":
        return FUN["exp"](u / (u * u + 1))
    if tag == "log":
        return FUN["log"](u * u + 1)
    if tag == "sqrt":
        return FUN["sqrt"](u * u + 1)
    if tag == "pow":
        return (u * u + 1) ** t[2]
    return FUN[tag](u)


def random_case(rng):
    x = [rng.uniform(0.5, 2.0) for _ in range(3)]
    sd = [rng.uniform(0.05, 0.5) for _ in range(3)]
    R = np.array([[1, rng.uniform(-.6, .6), 0], [0, 1, rng.uniform(-.6, .6)], [0, 0, 1]])
    R = R @ R.T
    D = np.diag(1 / np.sqrt(np.diag(R)))
    C = (D @ R @ D) * np.outer(sd, sd)
    a = [rng.uniform(-0.3, 0.3) for _ in range(3)]
    return x, C, a


def cases():
    """[(tree, x, C, b)] for the five reference cases."""
    rng = random.Random(20261201)
    out = []
    for _ in range(200):
        t = tree(rng, rng.randint(3, 6))
        x, C, a = random_case(rng)
        m = ec.Model(order=2)
        xs = m.correlated(x, cov=C, bias=a)
        y = evaluate(t, xs)
        if isinstance(y, ec.Quantity) and abs(y.bias) > 1e-3 and y.gamma > 1e-4:
            out.append((t, np.array(x), C, np.array(a)))
        if len(out) == 5:
            break
    return out


CASES = cases()


def setup(case, order=2):
    t, x, C, b = case
    m = ec.Model(order=order)
    xs = m.correlated(x, cov=C, bias=b if order == 2 else None)
    return m, xs, (lambda *X: evaluate(t, X))
