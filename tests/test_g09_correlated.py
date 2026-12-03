"""G9: correlated inputs. covariance_matrix(inputs) returns cov (1e-14); singular matrices (spectral fallback); the
split by group does not depend on the factorisation (1e-12)."""

import numpy as np
import pytest

import errorcalculus as ec


def random_cov(rs, n, rank=None):
    rank = n if rank is None else rank
    G = rs.normal(size=(n, rank))
    return G @ G.T


@pytest.mark.parametrize("seed", range(20))
def test_g09_full_rank(seed):
    rs = np.random.default_rng(seed)
    n = int(rs.integers(2, 7))
    C = random_cov(rs, n)
    m = ec.Model(order=2)
    xs = m.correlated(rs.normal(size=n), cov=C, bias=np.zeros(n))
    M = ec.covariance_matrix(xs)
    assert np.max(np.abs(M - C)) <= 1e-14 * np.max(np.abs(C)) * n
    L = m.factor("c0")
    assert L.shape == (n, n) and np.allclose(np.triu(L, 1), 0.0)  # Cholesky


@pytest.mark.parametrize("seed", range(20))
def test_g09_rank_deficient(seed):
    rs = np.random.default_rng(100 + seed)
    n = int(rs.integers(3, 7))
    r = int(rs.integers(1, n))
    C = random_cov(rs, n, r)
    m = ec.Model(order=2)
    xs = m.correlated(rs.normal(size=n), cov=C, bias=np.zeros(n), group="g")
    assert len(m.groups["g"]) == r
    M = ec.covariance_matrix(xs)
    assert np.max(np.abs(M - C)) <= 1e-12 * np.max(np.abs(C))


def test_g09_rank_not_decided_by_cholesky_pivots(monkeypatch):
    """Regression: the rank was determined by the smallest Cholesky pivot², which only bounds the smallest eigenvalue
    from above. On a rank-5 covariance of size 6, one BLAS library returned pivot² = 5.6e-15 (below the tolerance
    6e-15, rank 5) and another a value above it (rank 6). A Cholesky that succeeds with tiny pivots is simulated here
    (factor of R + 2e-14 I), so that the test does not depend on the BLAS library."""
    rs = np.random.default_rng(100)
    n = int(rs.integers(3, 7))
    r = int(rs.integers(1, n))
    assert (n, r) == (6, 5)
    C = random_cov(rs, n, r)
    real = np.linalg.cholesky
    monkeypatch.setattr(np.linalg, "cholesky", lambda R: real(R + 2e-14 * np.eye(len(R))))
    m = ec.Model(order=2)
    xs = m.correlated(rs.normal(size=n), cov=C, bias=np.zeros(n), group="g")
    assert len(m.groups["g"]) == r
    M = ec.covariance_matrix(xs)
    assert np.max(np.abs(M - C)) <= 1e-12 * np.max(np.abs(C))


@pytest.mark.parametrize("seed", range(20))
def test_g09_group_split_independent_of_factorisation(seed):
    rs = np.random.default_rng(200 + seed)
    n = 4
    C_full = random_cov(rs, n)
    C_sing = random_cov(rs, n, 2)
    vals = rs.uniform(0.5, 1.5, n)
    for C in (C_full, C_sing):
        m = ec.Model(order=2)
        xs = m.correlated(vals, cov=C, bias=np.zeros(n), group="g")
        w = m.input(0.7, std=0.3, bias=0.0, name="w")
        F = xs[0] * ec.sin(xs[1]) + ec.exp(xs[2] * xs[3] / 4) + w * xs[0]
        grad = np.array([np.sin(vals[1]) + 0.7, vals[0] * np.cos(vals[1]),
                         vals[3] / 4 * np.exp(vals[2] * vals[3] / 4), vals[2] / 4 * np.exp(vals[2] * vals[3] / 4)])
        part = ec.contributions(F)
        exp_g = grad @ C @ grad
        assert abs(part["g"] - exp_g) <= 1e-12 * (np.abs(grad) @ np.abs(C) @ np.abs(grad))
        assert abs(part["w"] - (vals[0] * 0.3) ** 2) <= 1e-14 * part["w"]


def test_g09_std_corr_form_and_errors():
    m = ec.Model(order=1)
    xs = m.correlated([1.0, 2.0], std=[0.1, 0.2], corr=[[1.0, 0.5], [0.5, 1.0]])
    assert np.allclose(ec.covariance_matrix(xs), [[0.01, 0.01], [0.01, 0.04]], rtol=1e-14, atol=0)
    with pytest.raises(ec.InputError):
        m.correlated([1.0, 2.0], cov=np.eye(2), std=[1, 1])
    with pytest.raises(ec.CovarianceError):
        m.correlated([1.0, 2.0], cov=[[1.0, 0.5], [0.4, 1.0]])
    with pytest.raises(ec.CovarianceError):
        m.correlated([1.0, 2.0], cov=[[1.0, 2.0], [2.0, 1.0]])  # not positive semidefinite
    with pytest.raises(ec.CovarianceError):
        m.correlated([1.0, 2.0], cov=np.eye(3))
    with pytest.raises(ec.CovarianceError):
        m.correlated([1.0, 2.0], std=[1, 1], corr=[[2.0, 0.0], [0.0, 1.0]])


def test_g09_as_array_and_names():
    m = ec.Model(order=1)
    qa = m.correlated([1.0, 2.0, 3.0], cov=np.diag([1.0, 4.0, 9.0]) + 0.5, group="k", names=["a", "b", "c"],
                      as_array=True)
    assert isinstance(qa, ec.QuantityArray)
    assert qa[1] is m.inputs[1]
    assert m.groups["k"] == ("k[0]", "k[1]", "k[2]")
    assert np.allclose(qa.cov(), np.diag([1.0, 4.0, 9.0]) + 0.5, rtol=1e-14, atol=0)
    with pytest.raises(ec.DuplicateNameError):
        m.input(1.0, std=1.0, name="a")
    with pytest.raises(ec.DuplicateNameError):
        m.input(1.0, std=1.0, name="k[0]")
