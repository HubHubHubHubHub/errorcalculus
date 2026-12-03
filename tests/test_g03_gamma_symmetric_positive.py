"""G3: Γ is exactly symmetric, Γ[F] exactly non-negative; covariance_matrix and cov() are symmetric (explicitly
symmetrised) and positive semidefinite (eigenvalues ≥ −1e-12 · trace). Property-based (hypothesis)."""

import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import errorcalculus as ec
from _helpers import SYMBOLS3, random_setup, random_tree


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")  # nan row for a zero error
@settings(max_examples=150, deadline=None)
@given(st.integers(min_value=0, max_value=10**6))
def test_g03_symmetry_positivity(seed):
    rng = random.Random(seed)
    _, xs, *_ = random_setup(seed % 1000)
    qs = [random_tree(rng, SYMBOLS3, rng.randint(1, 4)).fun(xs) for _ in range(5)]
    qs = [q for q in qs if isinstance(q, ec.Quantity)]
    for f in qs:
        assert f.gamma >= 0.0
        assert ec.gamma(f) == f.gamma
        for g in qs:
            assert ec.gamma(f, g) == ec.gamma(g, f)
    if qs:
        M = ec.covariance_matrix(qs)
        assert np.array_equal(M, M.T)
        assert np.linalg.eigvalsh(M).min() >= -1e-12 * max(np.trace(M), 1e-300)
        R = ec.correlation_matrix(qs)
        assert np.array_equal(R, R.T, equal_nan=True)


@settings(max_examples=50, deadline=None)
@given(st.integers(min_value=0, max_value=10**6))
def test_g03_array_cov(seed):
    rs = np.random.default_rng(seed)
    m = ec.Model(order=2)
    n = int(rs.integers(2, 6))
    a = m.input_array(rs.uniform(-2, 2, n), std=rs.uniform(0, 1, n))
    B = rs.normal(size=(4, n))
    y = ec.sin(B @ a) * 2 + (B @ a) ** 2
    M = y.cov()
    assert np.array_equal(M, M.T)
    assert np.linalg.eigvalsh(M).min() >= -1e-12 * max(np.trace(M), 1e-300)
    assert np.all(y.gamma >= 0.0)
