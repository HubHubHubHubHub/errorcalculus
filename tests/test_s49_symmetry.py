"""The symmetry of a covariance is judged on the correlations: two opposite ones may differ by 1e-4, and by a tenth of 1 − |ρ|. The units
play no part, the rounding of a computation is averaged out, and a typing error is refused. Every asymmetry is set by hand."""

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
    """A covariance in units of 1e-6 to 1e6, of correlations below 1/2, symmetric to the last bit."""
    A, s = rng.normal(size=(n, n + 3)), 10 ** rng.uniform(-6, 6, n)
    C = A @ A.T
    d = np.sqrt(np.diag(C))
    C = (C / np.outer(d, d) + np.eye(n)) / 2 * np.outer(s, s)
    return 0.5 * (C + C.T), s


def pair(rho, gap, units=(1.0, 1.0, 1.0, 1.0)):
    """Four quantities; the two opposite correlations of the first and the third are ρ ± gap/2."""
    R = np.eye(4)
    R[0, 2], R[2, 0] = rho + gap / 2, rho - gap / 2
    return R * np.outer(units, units)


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


TAKEN = [(0.5, 9.9e-5), (1 - 2e-3, 9.9e-5), (1 - 5e-4, 4.5e-5), (1 - 1e-6, 9e-8), (1 - 1e-9, 9e-11), (1 - 1e-13, 9e-13)]
REFUSED = [(0.5, 1.1e-4), (1 - 5e-4, 5.5e-5), (1 - 1e-6, 1.1e-7), (1 - 1e-9, 1.1e-10), (1 - 1e-13, 1.1e-12)]


@pytest.mark.parametrize("give,error", [e for e in ENTRIES if e[0] is not by_fitted])
@pytest.mark.parametrize("units", [(1.0, 1.0, 1.0, 1.0), (1e-6, 1e6, 1e3, 1.0)])
@pytest.mark.parametrize("sign", [1, -1])
def test_two_quantities_nearly_proportional(give, error, units, sign):
    """The gap is at most a tenth of 1 − |ρ|, or 1e-12."""
    for rho, gap in TAKEN:
        give(pair(sign * rho, gap, units))
        give(pair(sign * rho, -gap, units))
    for rho, gap in REFUSED:
        with pytest.raises(error, match="not symmetric") as e:
            give(pair(sign * rho, gap, units))
        assert ("nearly proportional" in str(e.value)) == (gap < 1e-4)


def test_what_is_taken_hardly_changes_a_difference():
    """The variance of the reduced difference, 2(1 − ρ), of the average and of the two readings: 5 % at most."""
    for rho, gap in TAKEN[:4]:
        a, _, b, _ = by_correlated(pair(rho, gap))
        for one in (rho - gap / 2, rho + gap / 2):
            assert (a - b).gamma == pytest.approx(2 * (1 - one), rel=0.0501)


@pytest.mark.parametrize("name", ["cov", "corr"])
@pytest.mark.parametrize("sign,combination", [(1, "difference"), (-1, "sum")])
def test_the_refusal_of_two_quantities_nearly_proportional(name, sign, combination):
    """0.99999 and 0.9999: the standard deviation of a − b is 0.0045 or 0.014. No average is advised."""
    M = [[1.0, sign * 0.99999], [sign * 0.9999, 1.0]]
    with pytest.raises(ec.CovarianceError) as e:
        ec.Model(order=1).correlated([10.0, 10.0], **({"cov": M} if name == "cov" else {"std": [1.0, 1.0], "corr": M}))
    said = str(e.value)
    assert said.startswith(f"{name} is not symmetric: the opposite correlations of the quantities 0 and 1 differ by 9.0e-05")
    assert "1 - |ρ| = 5.5e-05" in said and f"nearly proportional, and this gap changes the variance of their {combination}" in said
    assert "C.T" not in said and "take more digits" in said and ("m.fitted" in said) == (name == "cov")


def test_the_refusal_names_the_pair_at_fault():
    """A larger gap, between two quantities far from proportional, is taken."""
    M = np.eye(4)
    M[0, 1], M[1, 0], M[2, 3], M[3, 2] = 0.5, 0.50005, 0.9999, 0.99988
    with pytest.raises(ec.CovarianceError, match="of the quantities 2 and 3 differ by 2.0e-05"):
        by_correlated(M)


def test_no_average_is_advised_when_it_would_change_a_difference():
    """A gap above 1e-4: the average of 0.999 and 0.9999 is not that of a rounding either."""
    with pytest.raises(ec.CovarianceError) as e:
        by_correlated([[1.0, 0.9999], [0.999, 1.0]])
    assert "differ by 9.0e-04 (tolerance 1e-04)" in str(e.value) and "C.T" not in str(e.value)


def test_fitted_keeps_its_rule():
    """1e-4 alone, then its own check of the smallest eigenvalue."""
    for rho, gap in ((1 - 1e-6, 9e-5), (1 - 1e-9, 1e-6)):
        by_fitted(pair(rho, gap))
    with pytest.raises(ec.CovarianceError, match="tolerance 1e-04"):
        by_fitted(pair(1 - 1e-6, 1.1e-4))


def predictions(x, at, degree):
    """(C, G), C = G Gᵀ: the covariance of the predictions of a polynomial fitted on x with errors of variance 1, by the centred variable."""
    z, w = (np.vander((np.asarray(v) - np.mean(x)) / np.ptp(x), degree + 1) for v in (x, at))
    G = w @ np.linalg.pinv(z)
    C = G @ G.T
    return (C + C.T) / 2, G


@pytest.mark.parametrize("degree,gap", [(1, 5e-11), (2, 9e-6)])
@pytest.mark.parametrize("first", [2000.0, 2010.0])
def test_the_predictions_of_a_fit_are_taken(degree, gap, first):
    """Fitted on the years 2000 to 2020, by the usual formula, not centred: the largest asymmetries measured. The difference of two
    neighbouring years, where most of the variance cancels, and the mean, are right."""
    C, G = predictions(np.arange(2000.0, 2021.0), first + np.arange(degree + 1), degree)
    s = np.sqrt(np.diag(C))
    q = ec.array(by_correlated(C + gap / 2 * np.outer(s, s) * np.sign(np.arange(degree + 1) - np.arange(degree + 1)[:, None])))
    assert (q[1] - q[0]).std == pytest.approx(np.linalg.norm(G[1] - G[0]), rel=1e-9)
    assert q.mean().std == pytest.approx(np.linalg.norm(G.mean(axis=0)), rel=1e-9)


def test_the_predictions_of_a_parabola_at_a_week_are_refused():
    C, _ = predictions(np.arange(2000.0, 2021.0), [2010.0, 2010.0 + 1 / 52], 2)
    C[0, 1] += 9e-6 * C[0, 0]
    with pytest.raises(ec.CovarianceError, match="nearly proportional.*as for the predictions of a fit, declare the parameters .m.fitted. and"):
        by_correlated(C)


def test_quantities_linked_by_an_equation_are_taken_in_any_units():
    """a, b and a + b: a singular matrix, with an asymmetry of 9e-13."""
    R, s = np.array([[1.0, 0, 1], [0, 1, 1], [1, 1, 2]]), np.array([1e-6, 1.0, 1e6])
    K = 4.5e-13 * np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]])
    for q, v in zip(by_correlated((R + K) * np.outer(s, s)), np.sqrt(np.diag(R)) * s):
        assert q.std == pytest.approx(v, rel=1e-12)


def test_the_help_gives_the_tolerance():
    from errorcalculus import _core
    assert _core._SYMMETRY == 1e-4
    for f in (ec.Model.correlated, ec.Model.fitted):
        assert "1e-4 on the correlation" in " ".join(f.__doc__.split())
    assert _core._NEAR == 0.1 and "a tenth of 1 − |ρ|" in " ".join(ec.Model.correlated.__doc__.split())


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
