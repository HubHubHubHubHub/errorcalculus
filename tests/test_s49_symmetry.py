"""The symmetry of a covariance is judged on the correlations: two opposite ones may differ by 1e-9, by 1e-4 for the matrix of a fit. The
units play no part, the rounding of a computation is averaged out, and a wrong entry is refused. Every asymmetry is set by hand."""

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


GIVEN = [(by_correlated, ec.CovarianceError), (by_operator, ec.CovarianceError), (by_operator_at_a_point, ec.CovarianceError),
         (by_fit_order, ec.InputError)]
ENTRIES = [*GIVEN, (by_fitted, ec.CovarianceError)]


def matrix(rng, n=4):
    """A covariance in units of 1e-6 to 1e6, of correlations below 1/2, symmetric to the last bit."""
    A, s = rng.normal(size=(n, n + 3)), 10 ** rng.uniform(-6, 6, n)
    C = A @ A.T
    d = np.sqrt(np.diag(C))
    C = (C / np.outer(d, d) + np.eye(n)) / 2 * np.outer(s, s)
    return 0.5 * (C + C.T), s


@pytest.mark.parametrize("give,error,taken,refused", [*((*e, 5e-10, 1e-8) for e in GIVEN), (by_fitted, ec.CovarianceError, 9e-5, 1.1e-4)])
def test_the_units_play_no_part(give, error, taken, refused):
    """One covariance moved by a part of √(Cᵢᵢ Cⱼⱼ), the smallest included."""
    rng = np.random.default_rng(491)
    for _ in range(60):
        C, s = matrix(rng)
        i, j = rng.choice(4, 2, replace=False)
        give(C)
        D = C.copy()
        D[i, j] += taken * s[i] * s[j]
        give(D)
        D[i, j] = C[i, j] + refused * s[i] * s[j]
        with pytest.raises(error, match=f"symmetric: two opposite correlations differ by .*tolerance {'1e-04' if give is by_fitted else '1e-09'}"):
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
        D = C + (4e-5 if give is by_fitted else 4e-10) * np.outer(s, s) * rng.uniform(-1, 1, (4, 4)) * (1 - np.eye(4))
        assert np.any(D != D.T)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert seen(give(D)) == seen(give((D + D.T) / 2)) != seen(give(C))


def with_zeros(M):
    C = np.eye(4)
    C[:len(M), :len(M)] = M
    return C


@pytest.mark.parametrize("give,error", GIVEN)
def test_a_wrong_entry_that_would_change_a_combination(give, error):
    """0.99999 and 0.9999: the standard deviation of a − b is 0.0045 or 0.014. Three correlations of −0.49999, one entry moved by 9e-5: no
    pair is nearly proportional, and the average would multiply the variance of the sum by 2.5."""
    three = np.full((3, 3), -0.49999) + 1.49999 * np.eye(3)
    assert three.sum() == pytest.approx(6e-5, rel=1e-9)
    three[0, 1] += 9e-5
    assert ((three + three.T) / 2).sum() == pytest.approx(2.5 * 6e-5, rel=1e-9)
    for M in ([[1.0, 0.99999], [0.9999, 1.0]], [[1.0, -0.99999], [-0.9999, 1.0]], three):
        with pytest.raises(error, match=r"differ by 9\.0e-05 \(tolerance 1e-09\)"):
            give(with_zeros(M))


def predictions(x, at, degree):
    """(C, G), C = G Gᵀ: the covariance of the predictions of a polynomial fitted on x with errors of variance 1, by the centred variable."""
    z, w = (np.vander((np.asarray(v) - np.mean(x)) / np.ptp(x), degree + 1) for v in (x, at))
    G = w @ np.linalg.pinv(z)
    C = G @ G.T
    return (C + C.T) / 2, G


YEARS, KELVINS = np.arange(2000.0, 2021.0), np.linspace(273.15, 373.15, 15)


@pytest.mark.parametrize("x,degree,gap", [(YEARS, 1, 5e-11), (KELVINS, 2, 1.1e-11)])
@pytest.mark.parametrize("first", [0, 10])
def test_the_predictions_of_a_fit_are_taken(x, degree, gap, first):
    """With the largest asymmetries measured by the usual formula, not centred. The difference of two neighbours, where most of the variance
    cancels, and the mean, are right."""
    C, G = predictions(x, x[first:first + degree + 1], degree)
    s = np.sqrt(np.diag(C))
    q = ec.array(by_correlated(C + gap / 2 * np.outer(s, s) * np.sign(np.arange(degree + 1) - np.arange(degree + 1)[:, None])))
    assert (q[1] - q[0]).std == pytest.approx(np.linalg.norm(G[1] - G[0]), rel=1e-9)
    assert q.mean().std == pytest.approx(np.linalg.norm(G.mean(axis=0)), rel=1e-9)


@pytest.mark.parametrize("x,degree,gap", [(YEARS, 2, 6e-6), (KELVINS, 3, 1e-8)])
def test_the_predictions_that_rounding_spoils_are_refused_with_what_to_do(x, degree, gap):
    C, _ = predictions(x, x[:degree + 1], degree)
    C[0, 1] += gap * np.sqrt(C[0, 0] * C[1, 1])
    with pytest.raises(ec.CovarianceError) as e:
        by_correlated(C)
    said = str(e.value)
    assert f"differ by {gap:.1e} (tolerance 1e-09)" in said and "if it was rounded, as in a table, give (C + C.T) / 2, with C = np.array(cov)" in said
    assert "if it was computed, as for the predictions of a fit, declare the parameters (m.fitted) and compute the predictions from them" in said


def test_quantities_linked_by_an_equation_are_taken_in_any_units():
    """a, b and a + b: a singular matrix, with an asymmetry of 9e-13."""
    R, s = np.array([[1.0, 0, 1], [0, 1, 1], [1, 1, 2]]), np.array([1e-6, 1.0, 1e6])
    K = 4.5e-13 * np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]])
    for q, v in zip(by_correlated((R + K) * np.outer(s, s)), np.sqrt(np.diag(R)) * s):
        assert q.std == pytest.approx(v, rel=1e-12)


def test_the_help_gives_the_tolerances():
    from errorcalculus import _core
    assert (_core._SYMMETRY, _core._SYMMETRY_FIT) == (1e-9, 1e-4)
    assert "1e-9 on the correlations" in " ".join(ec.Model.correlated.__doc__.split())
    said = " ".join(ec.Model.fitted.__doc__.split())
    assert "1e-4 on the correlation matrix. In a matrix copied by hand, a wrong digit below this limit is not seen" in said


def test_the_asymmetry_that_a_right_fit_leaves_is_taken():
    """A polynomial of degree 8 on x from 20 to 80, not centred: np.polyfit leaves up to 2.2e-5, and the curve is right to 1e-4."""
    x = np.linspace(20, 80, 30)
    z = np.vander((x - 50) / 60, 9)
    C = np.linalg.inv(z.T @ z)
    C, s = (C + C.T) / 2, np.sqrt(np.diag(C))
    D = C.copy()
    D[0, 1] += 2.2e-5 * s[0] * s[1]
    assert [q.std for q in by_fitted(D)] == pytest.approx(s, rel=1e-4)


def test_a_wrong_entry_beside_a_large_variance():
    """A length in metres and a pressure in pascals: one of the two covariances has a zero too many."""
    C = [[1e-12, 0.5], [0.05, 1e12]]
    with pytest.raises(ec.CovarianceError, match=r"two opposite correlations differ by 4\.5e-01 \(tolerance 1e-09\)"):
        by_correlated(C)
    with pytest.raises(ec.CovarianceError, match="two opposite correlations differ by 4"):
        ec.Model(order=1).fitted([0.0, 0.0], C)


@pytest.mark.parametrize("give", [give for give, _ in ENTRIES])
def test_a_symmetric_matrix_rounded_to_a_few_digits_is_taken(give):
    rng = np.random.default_rng(492)
    for _ in range(60):
        C, _ = matrix(rng)
        give(np.array([[float(f"{c:.6g}") for c in row] for row in C]))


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
        for M in ([[0.0, 1e-20], [2e-20, 1.0]], [[0.0, 1e-20], [0.0, 1.0]], [[0.0, 0.0], [0.5, 1.0]]):
            for give in (by_correlated, by_fitted, by_operator):
                with pytest.raises(ec.CovarianceError, match="a zero variance with a non-zero covariance") as e:
                    give(M)
                assert "triangle" not in str(e.value)
        with pytest.raises(ec.CovarianceError, match="a negative variance"):
            by_correlated([[-1.0, 1e-20], [2e-20, 1.0]])
        C = np.zeros((4, 4))
        C[0, 0] = 1e-6                                      # values without noise but for the first one
        assert by_fit_order(C).resolved == by_fit_order(np.zeros((4, 4))).resolved
