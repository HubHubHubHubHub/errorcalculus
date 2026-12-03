"""G1 (sharp = global rule) and G2 (A = global rule): 200 random compositions (depth 3-6, correlated inputs, non-zero
input biases) against symbolic derivatives (sympy, evaluated at 40 digits).

G1: q♯ = ∇F(x)ᵀ L.   G2: A[F] = ∇F·b + ½ tr(∇²F · C).   Tolerance 1e-12, relative to the scale of the terms.
"""

import random

import numpy as np
import pytest

import errorcalculus as ec
from _helpers import SYMBOLS3, oracle, random_setup, random_tree, checked_factor, sharp_vector

N_CASES = 200


def case(k: int):
    rng = random.Random(10_000 + k)
    tree = random_tree(rng, SYMBOLS3, rng.randint(3, 6))
    m, xs, vals, C, b = random_setup(k)
    return tree, m, xs, vals, C, b


@pytest.mark.parametrize("k", range(N_CASES))
def test_g01_g02_composition(k):
    tree, m, xs, vals, C, b = case(k)
    q = tree.fun(xs)
    F, g, H = oracle(tree, 3, vals)
    if not isinstance(q, ec.Quantity):  # the composition does not involve the inputs
        assert np.all(g == 0.0) and abs(float(q) - F) <= 1e-12 * max(abs(F), 1.0)
        return
    assert abs(q.value - F) <= 1e-12 * max(abs(F), 1.0), tree.desc
    # G1
    L = checked_factor(m, xs, C)
    expected = g @ L
    got = sharp_vector(m, q)
    scale = np.abs(g) @ np.abs(L)
    total = float(scale.sum())
    assert np.all(np.abs(got - expected) <= 1e-12 * scale + 1e-15 * total), (tree.desc, got, expected)
    # G2
    A_exp = float(g @ b + 0.5 * np.sum(H * C))
    A_scale = float(np.abs(g) @ np.abs(b) + 0.5 * np.sum(np.abs(H * C)))
    assert abs(q.bias - A_exp) <= 1e-12 * A_scale, (tree.desc, q.bias, A_exp)
