"""The symmetry of a covariance is judged on the correlations, |Cᵢⱼ − Cⱼᵢ| against 1e-4 √(Cᵢᵢ Cⱼⱼ): the units play no part, the rounding of
a computation is averaged out, and a typing error is refused."""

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


def by_fitted(C):
    return ec.Model(order=1).fitted(np.zeros(len(C)), C)


ENTRIES = [(by_correlated, ec.CovarianceError), (by_fitted, ec.CovarianceError), (by_operator, ec.CovarianceError), (by_operator_at_a_point, ec.CovarianceError),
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
    """One covariance moved by 1e-3 of √(Cᵢᵢ Cⱼⱼ), the smallest included, is refused; by 5e-5, it is taken."""
    rng = np.random.default_rng(491)
    for _ in range(60):
        C, s = matrix(rng)
        i, j = rng.choice(4, 2, replace=False)
        give(C)
        D = C.copy()
        D[i, j] += 5e-5 * s[i] * s[j]
        give(D)
        D[i, j] = C[i, j] + 1e-3 * s[i] * s[j]
        with pytest.raises(error, match=r"symmetric.*tolerance 1e-04"):
            give(D)


@pytest.mark.parametrize("give,error", ENTRIES)
@pytest.mark.parametrize("units", [(1.0, 1.0, 1.0, 1.0), (1e-6, 1e6, 1.0, 1e3)])
def test_a_typing_error_is_refused(give, error, units):
    """A zero too many, one triangle only, a third decimal: in the units of each quantity."""
    R = np.full((4, 4), 0.5) + 0.5 * np.eye(4)
    for wrong in (0.05, 0.501, 0.499, 0.0):
        S = R.copy()
        S[0, 1] = wrong
        with pytest.raises(error, match="symmetric"):
            give(S * np.outer(units, units))
    for one in (np.triu(R), np.tril(R)):
        with pytest.raises(error, match="symmetric"):
            give(one * np.outer(units, units))


def seen(o):
    if isinstance(o, list):
        return [(q.value, q.sharp) for q in o]
    if isinstance(o, limits.OrderFit):
        return o.order, o.order_stderr, o.resolved, o.local.tolist()
    return [a.tolist() for a in o] if isinstance(o, tuple) else ec.covariance_matrix(o.inputs()).tolist() if hasattr(o, "inputs") else repr(o)


@pytest.mark.parametrize("give", [by_correlated, by_fitted, by_operator_at_a_point, by_fit_order])
def test_an_asymmetry_that_is_taken_gives_the_result_of_the_average(give):
    rng = np.random.default_rng(494)
    for _ in range(40):
        C, s = matrix(rng)
        C, s = (C / np.outer(s, s) * 1e-10, np.full(4, 1e-5)) if give is by_fit_order else (C, s)
        D = C + 4e-5 * np.outer(s, s) * rng.uniform(-1, 1, (4, 4)) * (1 - np.eye(4))
        assert np.any(D != D.T)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert seen(give(D)) == seen(give((D + D.T) / 2)) != seen(give(C))


def predictions(x, degree, rng):
    """(C, G): the covariance of the first degree + 1 predictions of a fitted polynomial, by the usual formula, and a factor of the
    same matrix computed on the centred variable, C = G Gᵀ to the last digits."""
    s = rng.uniform(0.5, 2, len(x))
    A, z = np.vander(x, degree + 1), np.vander((x - x.mean()) / np.ptp(x), degree + 1)
    B, G = A[:degree + 1], z[:degree + 1] @ np.linalg.pinv(z / s[:, None])
    return B @ np.linalg.inv(A.T @ (A / s[:, None] ** 2)) @ B.T, G


@pytest.mark.parametrize("x,degree,within", [(np.arange(2000.0, 2021.0), 1, 1e-8), (np.arange(2000.0, 2021.0), 2, 1e-3),
                                             (np.linspace(273.15, 373.15, 15), 3, 1e-5)])
def test_the_predictions_of_a_fit_are_taken(x, degree, within):
    """Years, kelvins: the rounding of the inversion leaves an asymmetry of 1e-11 to 1e-5. The difference of two neighbours, where most
    of the variance cancels, and the mean, are right."""
    rng, most = np.random.default_rng(495), 0.0
    for _ in range(100):
        C, G = predictions(x, degree, rng)
        most = max(most, np.max(np.abs(C - C.T) / np.sqrt(np.outer(np.diag(C), np.diag(C)))))
        q = ec.array(by_correlated(C))
        for c, std in ((np.eye(degree + 1)[1] - np.eye(degree + 1)[0], (q[1] - q[0]).std), (np.full(degree + 1, 1 / (degree + 1)), q.mean().std)):
            assert std == pytest.approx(np.linalg.norm(c @ G), rel=within)
    assert most > 1e-12


def test_quantities_computed_from_others_in_any_units_are_taken():
    """J C Jᵀ, singular (six quantities computed from four), in units of 1e-6 to 1e6."""
    rng = np.random.default_rng(496)
    for _ in range(100):
        J, L = rng.normal(size=(6, 4)) * 10.0 ** rng.uniform(-6, 6, (6, 1)), rng.normal(size=(4, 4))
        C = J @ (L @ L.T) @ J.T
        for q, v in zip(by_correlated(C), np.diag(C)):
            assert q.std == pytest.approx(np.sqrt(v), rel=1e-9)


def test_the_help_gives_the_tolerance():
    from errorcalculus import _core
    assert _core._SYMMETRY == 1e-4
    for f in (ec.Model.correlated, ec.Model.fitted):
        assert "1e-4 on the correlation" in " ".join(f.__doc__.split())


def test_a_wrong_entry_beside_a_large_variance():
    """A length in metres and a pressure in pascals: one of the two covariances has a zero too many."""
    C = [[1e-12, 0.5], [0.05, 1e12]]
    with pytest.raises(ec.CovarianceError, match=r"two opposite correlations differ by 4\.5e-01 \(tolerance 1e-04\)"):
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
            with pytest.raises(ec.CovarianceError, match="not symmetric: a quantity whose variance is not positive has"):
                by_correlated(M)
        C = np.zeros((4, 4))
        C[0, 0] = 1e-6                                      # values without noise but for the first one
        assert by_fit_order(C).resolved == by_fit_order(np.zeros((4, 4))).resolved
