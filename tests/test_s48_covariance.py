"""``Model.correlated``: which matrices are taken, which are refused, and what the message says."""

import re
import warnings

import numpy as np
import pytest

import errorcalculus as ec


def corr(C):
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def taken(C):
    m = ec.Model(order=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # a sound matrix gives no warning
        x = m.correlated(np.zeros(len(C)), cov=C)
    return x, len(m.groups["c0"])


def test_ordinary_matrices_are_taken_without_a_word():
    """np.cov of enough readings: full rank. np.cov of a few readings, or quantities linked by an equation: a singular matrix, taken
    with its rank, and the combination without error has none."""
    rng = np.random.default_rng(48)
    for _ in range(400):
        p = int(rng.integers(2, 9))
        scale, A = 10 ** rng.uniform(-3, 3, (p, 1)), rng.normal(size=(p, p))
        C = np.cov(scale * (A @ rng.normal(size=(p, p + 5))))
        x, r = taken(C)
        assert r == p
        k = int(rng.integers(2, p + 1))
        C = np.cov(scale * (A @ rng.normal(size=(p, k))))
        x, r = taken(C)
        assert r == k - 1
        np.testing.assert_allclose(corr(ec.covariance_matrix(x)), corr(C), rtol=0, atol=1e-12)
        S = A @ A.T
        T = np.vstack([np.eye(p), -np.ones(p)])             # the last one is minus the sum of the others
        x, r = taken(T @ S @ T.T)
        assert r == p and sum(x).std <= 1e-7 * max(q.std for q in x)


def test_a_negative_eigenvalue_beyond_the_rounding_is_refused():
    rng = np.random.default_rng(49)
    for _ in range(300):
        n = int(rng.integers(2, 9))
        w, V = np.linalg.eigh(corr(np.cov(rng.normal(size=(n, n + 5)))))
        w[0] = -10 ** rng.uniform(-13, -1)
        R = V @ np.diag(w) @ V.T
        R, s = corr(0.5 * (R + R.T)), 10 ** rng.uniform(-3, 3, n)
        with pytest.raises(ec.CovarianceError, match="not positive semidefinite"):
            taken(0.5 * (R + R.T) * np.outer(s, s))


def test_the_limit_of_the_help():
    """[[1, 1 + d], [1 + d, 1]] has the eigenvalue -d; the limit is 2e-15 for two inputs."""
    eps = 2.0 ** -52
    assert taken(np.array([[1.0, 1 + 4 * eps], [1 + 4 * eps, 1.0]]))[1] == 1        # -0.9e-15
    with pytest.raises(ec.CovarianceError, match="eigenvalue -4"):
        taken(np.array([[1.0, 1 + 22 * eps], [1 + 22 * eps, 1.0]]))                  # -4.9e-15


def test_a_singular_matrix_rounded_to_a_few_digits():
    """Three fractions of sum 1, each covariance rounded to four decimals: refused, and the message gives the cause and the remedy."""
    C = np.array([[2.0, -1.0], [-1.0, 3.0]]) / 7
    T = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    C = T @ C @ T.T
    assert taken(C)[1] == 2
    with pytest.raises(ec.CovarianceError, match="negative variance.*a few digits.*all its digits") as e:
        taken(np.round(C, 4))
    assert "declare the independent ones and compute the others" in str(e.value)       # a published table has no more digits
    m = ec.Model(order=1)
    a, b = m.correlated([0.2, 0.3], cov=np.round(C, 4)[:2, :2])
    c = 1 - a - b
    assert (a + b + c).std == 0 and c.std == pytest.approx(C[2, 2] ** 0.5, rel=1e-3)
    least = float(re.search(r"eigenvalue (\S+) of", str(e.value)).group(1))
    assert least == pytest.approx(np.linalg.eigvalsh(corr(np.round(C, 4)))[0], rel=5e-3)


def test_the_table_of_the_page_on_the_concepts():
    std = [0.02, 0.03, 0.031]
    with pytest.raises(ec.CovarianceError, match="a few digits"):
        ec.Model(order=1).correlated([0.2, 0.3, 0.5], std=std, corr=[[1, -0.3, -0.359], [-0.3, 1, -0.783], [-0.359, -0.783, 1]])
    a = ec.Model(order=1).correlated([0.2, 0.3, 0.5], std=std, corr=[[1, -0.3, -0.359], [-0.3, 1, -0.782], [-0.359, -0.782, 1]])
    assert 0 < sum(a).std < 0.05 * max(std)                 # one unit of the last digit less: taken, with an error on the sum


def test_a_variance_below_the_rounding_is_not_seen():
    """The limit that the help states: the covariance of a line fitted far from the origin, the time in seconds of the epoch. The floats
    nearest to the exact covariance do not hold the variance at mid-range: it is read as 0 by ``correlated``, and refused by ``fitted``."""
    t = 1.7e9
    C = np.array([[1.0, -t], [-t, t * t + 0.25]])           # slope and intercept; the variance at t is 0.25
    (slope, intercept), r = taken(C)
    assert r == 1 and (slope * t + intercept).std < 1e-6 * intercept.std
    with pytest.raises(ec.CovarianceError, match="singular"):
        ec.Model(order=1).fitted([0.0, 0.0], C)
    assert "len(m.groups[group])" in " ".join(ec.Model.correlated.__doc__.split()) and ":meth:`fitted`" in ec.Model.correlated.__doc__
