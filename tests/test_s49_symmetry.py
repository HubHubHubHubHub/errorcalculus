"""The symmetry of a covariance is judged on the correlations, |Cᵢⱼ − Cⱼᵢ| against √(Cᵢᵢ Cⱼⱼ): the units play no part."""

import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits

SCALES = 1e-2 / 4.0 ** np.arange(4)


def by_correlated(C):
    return ec.Model(order=1).correlated(np.zeros(len(C)), cov=C)


def by_operator(C):
    return ec.BiasOperator(drift=np.zeros(len(C)), diffusion=C, dimension=len(C))


def by_operator_at_a_point(C):
    return ec.BiasOperator(drift=np.zeros(len(C)), diffusion=lambda w: C, dimension=len(C)).coefficients(at=np.zeros(len(C)))


def by_fit_order(C):
    return limits.fit_order(SCALES, 1.0 + SCALES, covariance=C)


ENTRIES = [(by_correlated, ec.CovarianceError), (by_operator, ec.CovarianceError), (by_operator_at_a_point, ec.CovarianceError),
           (by_fit_order, ec.InputError)]


def matrix(rng, n=4):
    """A covariance in units of 1e-6 to 1e6, symmetric to the last bit."""
    A, s = rng.normal(size=(n, n + 3)), 10 ** rng.uniform(-6, 6, n)
    C = A @ A.T
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d) * np.outer(s, s)
    return 0.5 * (C + C.T), s


@pytest.mark.parametrize("give,error", ENTRIES)
def test_the_units_play_no_part(give, error):
    """One covariance moved by 1e-9 of √(Cᵢᵢ Cⱼⱼ), the smallest included, is refused; by 1e-13, it is taken."""
    rng = np.random.default_rng(491)
    for _ in range(60):
        C, s = matrix(rng)
        i, j = rng.choice(4, 2, replace=False)
        give(C)
        D = C.copy()
        D[i, j] += 1e-13 * s[i] * s[j]
        give(D)
        D[i, j] = C[i, j] + 1e-9 * s[i] * s[j]
        with pytest.raises(error, match="symmetric"):
            give(D)


def test_a_wrong_entry_beside_a_large_variance():
    """A length in metres and a pressure in pascals: one of the two covariances has a zero too many."""
    C = [[1e-12, 0.5], [0.05, 1e12]]
    with pytest.raises(ec.CovarianceError, match=r"two opposite correlations differ by 4\.5e-01 \(tolerance 1e-12\)"):
        by_correlated(C)
    with pytest.raises(ec.CovarianceError, match="two opposite correlations differ by 4"):
        ec.Model(order=1).fitted([0.0, 0.0], C)


@pytest.mark.parametrize("give", [give for give, _ in ENTRIES])
def test_a_symmetric_matrix_rounded_to_a_few_digits_is_taken(give):
    rng = np.random.default_rng(492)
    for _ in range(60):
        C, _ = matrix(rng)
        give(np.array([[float(f"{c:.6g}") for c in row] for row in C]))


def test_a_computed_covariance_is_taken():
    """The products of data in different units, by formulas that do not return a matrix symmetric to the last bit."""
    rng = np.random.default_rng(493)
    for _ in range(200):
        n = int(rng.integers(2, 7))
        X = 10 ** rng.uniform(-6, 6, (n, 1)) * rng.normal(size=(n, 40))
        C = np.array([[float(np.sum(X[i] * (X[j] * (1 / 3 if i < j else 1)))) * (3 if i < j else 1) for j in range(n)] for i in range(n)])
        assert n < 3 or np.any(C != C.T)
        by_correlated(C)
        s, R = np.sqrt(np.diag(C)), np.corrcoef(X)
        ec.Model(order=1).correlated(np.zeros(n), std=s, corr=R)


def test_a_zero_variance():
    """A quantity without error is taken with zero covariances; any other covariance is refused, symmetric or not."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = by_correlated([[4.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
        assert [q.std for q in x] == [2.0, 0.0, 1.0]
        a, b = ec.Model(order=1).correlated([0.0, 0.0], std=[0.0, 1.0], corr=[[1.0, 0.5], [0.5, 1.0]])
        assert a.std == 0 and b.std == 1
        with pytest.raises(ec.CovarianceError, match="a zero variance with a non-zero covariance"):
            by_correlated([[0.0, 1e-20], [1e-20, 1.0]])
        for M in ([[0.0, 1e-20], [2e-20, 1.0]], [[-1.0, 1e-20], [2e-20, 1.0]]):
            with pytest.raises(ec.CovarianceError, match="not symmetric"):
                by_correlated(M)
        C = np.zeros((4, 4))
        C[0, 0] = 1e-6                                      # values without noise but for the first one
        assert by_fit_order(C).resolved == by_fit_order(np.zeros((4, 4))).resolved
