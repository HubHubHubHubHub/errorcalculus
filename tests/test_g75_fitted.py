"""G75: ``Model.fitted``, the parameters of a least-squares fit. On a sound matrix, the quantities of ``correlated``, bit for
bit; the matrix is never rescaled; a matrix that is missing, infinite, of the wrong shape, not symmetric, with a negative
variance, or spoilt by rounding, is refused with its cause, and so is a parameter that ended at its bound."""

from types import SimpleNamespace

import numpy as np
import pytest

import errorcalculus as ec

P = np.array([10.2, 0.48, 1.1])
C = np.array([[0.16, 0.011, -0.02], [0.011, 0.0017, 0.0009], [-0.02, 0.0009, 0.03]])


def lmfit_result(names=("a", "k", "c"), values=P, covar=C, **others):
    """The attributes read from a ``ModelResult`` or a ``MinimizerResult`` of lmfit 1.3.4. A fixed parameter and one tied
    by an expression are in ``params``, not in ``var_names``."""
    params = {n: SimpleNamespace(value=float(v), vary=True, expr=None, stderr=None) for n, v in zip(names, values)}
    return SimpleNamespace(params={**others, **params}, var_names=list(names), covar=covar)


def same(p, q):
    """The same inputs, bit for bit, in two models."""
    for x, y in zip(p, q, strict=True):
        assert x.value == y.value and dict(x.sharp) == dict(y.sharp)
        assert x._a == y._a and x._z == y._z
    assert p[0].model.groups == q[0].model.groups
    assert p[0].model._names == q[0].model._names


@pytest.mark.parametrize("order", [1, 2])
def test_two_arrays_give_the_quantities_of_correlated(order):
    for options in ({}, dict(names=["a", "k", "c"], group="fit"), {} if order == 1 else dict(bias=[0.1, 0.01, -0.02])):
        m, r = ec.Model(order=order), ec.Model(order=order)
        same(m.fitted(P, C, **options), r.correlated(P, cov=C, **{"group": "fit0", **options}))


def test_the_rounding_of_an_inverse_is_symmetrised_as_correlated_does():
    x = np.linspace(0, 1, 9)
    popt, pcov = np.polyfit(x, np.cos(x), 3, cov=True)
    m, r = ec.Model(order=2), ec.Model(order=2)
    same(m.fitted(popt, pcov), r.correlated(popt, cov=pcov, group="fit0"))


def test_as_array_and_assumed_zero_bias():
    m = ec.Model(order=2)
    p = m.fitted(P, C, names=["a", "k", "c"], as_array=True)
    assert isinstance(p, ec.QuantityArray) and p.shape == (3,)
    assert (p[1] / p[0]).summary().assumed_zero_bias == ("fit(a, k, c)",)
    with pytest.raises(ec.MissingBiasError):
        ec.Model(order=2, require_bias=True).fitted(P, C)


def test_the_names_are_read_again_in_the_name_of_the_group():
    m = ec.Model(order=2)
    a, k, c = m.fitted(P, C, names=iter(["a", "k", "c"]))
    assert list(ec.contributions(a / k)) == ["fit(a, k, c)"] == list(m.groups)
    x, *_ = m.fitted(P, C)
    y, *_ = m.fitted(P, C)
    z, *_ = m.fitted(lmfit_result(("a2", "k2", "c2")))
    w, *_ = m.fitted(P, C, names=["a3", "k3", "c3"], group="second run")
    assert (x + y + z + w).summary().assumed_zero_bias == ("fit0", "fit1", "fit(a2, k2, c2)", "second run")
    assert m.correlated(P, cov=C)[0].summary().assumed_zero_bias == ("c0",)        # unchanged
    with pytest.raises(ec.DuplicateNameError, match=r"'k' is already used.*names="):
        m.fitted(P, C, names=["a4", "k", "c4"])
    for names in ("ak", ["a", 1, "c"], ["a", "k:", "c"], ["a", "k"]):
        refused("name", P, C, names=names, error=ec.InputError)


def test_the_matrix_is_never_rescaled():
    """A factor on pcov is the same factor on every variance: nothing else is read, and nothing is multiplied."""
    p = ec.Model(order=1).fitted(P, 4 * C)
    np.testing.assert_allclose(ec.covariance_matrix(p), 4 * C, rtol=1e-14)
    result = lmfit_result()
    result.scale_covar, result.redchi, result.nfree = True, 7.0, 5
    np.testing.assert_allclose(ec.covariance_matrix(ec.Model(order=1).fitted(result)), C, rtol=1e-14)


# --- an object with params, var_names and covar -----------------------------------------------------------------------
def test_a_result_gives_its_varied_parameters_in_the_order_of_covar():
    m, r = ec.Model(order=2), ec.Model(order=2)
    fixed = SimpleNamespace(value=0.25, vary=False, expr=None, stderr=0)
    tied = SimpleNamespace(value=2.2, vary=False, expr="2 * c", stderr=0.3)
    p = m.fitted(lmfit_result(offset=fixed, twice=tied), bias=[0.0, 0.01, 0.0])
    same(p, r.correlated(P, cov=C, names=["a", "k", "c"], bias=[0.0, 0.01, 0.0], group="fit(a, k, c)"))
    shuffled = lmfit_result()
    shuffled.params = dict(reversed(shuffled.params.items()))
    same(ec.Model(order=2).fitted(shuffled, bias=[0.0, 0.01, 0.0]), p)


def test_other_names_and_another_matrix_for_a_result():
    m = ec.Model(order=1)
    first = m.fitted(lmfit_result())
    with pytest.raises(ec.DuplicateNameError):
        m.fitted(lmfit_result())
    second = m.fitted(lmfit_result(covar=None), 2 * C, names=["a2", "k2", "c2"])
    assert second[0].gamma == pytest.approx(2 * first[0].gamma, rel=1e-14)
    assert {"a", "k", "c", "a2", "k2", "c2"} <= m._names


def test_a_result_without_matrix():
    with pytest.raises(ec.InputError, match=r"covar is None.*bound.*no effect.*vary=False.*stopped.*leastsq"):
        ec.Model(order=1).fitted(lmfit_result(covar=None))
    with pytest.raises(ec.InputError, match="covar is None"):
        r = lmfit_result()
        del r.covar
        ec.Model(order=1).fitted(r)


@pytest.mark.parametrize("value,low,high,at", [
    (0.42 - 3e-13, -np.inf, 0.42, True), (0.42, 0.0, 0.42, True), (3e-13, 0.0, np.inf, True), (0.6 + 2e-13, 0.6, np.inf, True),
    (0.42 - 4e-6, -np.inf, 0.42, True), (4e-6, 0.0, 1.0, True), (1e9, 1e9, np.inf, True), (1e9 + 1e-6, 1e9, np.inf, True),
    (0.42 - 5e-6, -np.inf, 0.42, False), (5e-6, 0.0, 1.0, False), (0.02, 0.0, np.inf, False), (1e9 + 0.02, 1e9, np.inf, False),
    (1e9 - 0.02, 0.0, 1e9, False), (0.3, -np.inf, np.inf, False)])
def test_a_parameter_at_its_bound(value, low, high, at):
    """At the bound: within 1e-4 of the standard deviation that the matrix gives (here 0.0412)."""
    r = lmfit_result()
    r.params["k"] = SimpleNamespace(value=value, vary=True, expr=None, min=low, max=high, stderr=1e-3)
    if at:
        refused("'k' ended at its bound .*widen.*vary=False", r, error=ec.InputError)
        refused("'k' ended at its bound", r, C, names=["a2", "k2", "c2"], error=ec.InputError)
    else:
        assert ec.Model(order=1).fitted(r)[1].value == value


def test_a_result_whose_parameters_are_not_determined():
    """Huge correlated errors: the estimate is within 1e-4 of its standard deviation from a bound where it is not."""
    s = np.array([1e13, 1.0, 1.0])
    r = lmfit_result(covar=C * np.outer(s, s))
    r.params["a"] = SimpleNamespace(value=6e6, min=0.0, max=np.inf)
    refused(r"'a' ended at its bound 0, or the points do not determine it \(6e\+06 ± 4e\+12\)", r, error=ec.InputError)


def test_a_result_with_an_infinite_matrix_or_without_a_bound():
    r = lmfit_result(covar=np.full((3, 3), np.inf))
    r.params["k"] = SimpleNamespace(value=0.48, min=0.0, max=np.inf)
    refused("not finite", r)
    r = lmfit_result()
    r.params["k"] = SimpleNamespace(value=0.48, min=None, max=None)
    assert ec.Model(order=1).fitted(r)[1].value == 0.48


def test_a_parameter_at_its_bound_without_variance():
    D = C.copy()
    D[1] = D[:, 1] = 0
    r = lmfit_result(covar=D)
    r.params["k"] = SimpleNamespace(value=0.0, min=0.0, max=np.inf)
    refused("'k' ended at its bound 0", r, error=ec.InputError)
    r.params["k"].value = 1e-9
    assert ec.Model(order=1).fitted(r)[1].std == 0


# --- refusals: the cause and the remedy, and nothing registered -------------------------------------------------------
def refused(match, *args, error=ec.CovarianceError, **options):
    m = ec.Model(order=1)
    with pytest.raises(error, match=match):
        m.fitted(*args, **options)
    assert not m.inputs and not m.groups


@pytest.mark.parametrize("popt", [P, (P, C), object(), SimpleNamespace(x=P, jac=np.eye(3)), None,
                                  SimpleNamespace(params=P, cov_params=lambda: C)])
def test_a_missing_matrix(popt):
    refused(rf"covariance matrix of the parameters is missing.*{type(popt).__name__}", popt, error=ec.InputError)
    refused("missing", popt, None, error=ec.InputError)


def test_an_object_that_is_not_read_as_a_result():
    absent, numbers = lmfit_result(), lmfit_result()
    absent.var_names = ["a", "__lnsigma", "c"]
    numbers.params = dict(zip("akc", P))
    for r in (absent, numbers, SimpleNamespace(params=list(P), var_names=["a", "k", "c"], covar=C)):
        refused(r"is not one of lmfit.*fitted\(popt, pcov\)", r, error=ec.InputError)


@pytest.mark.parametrize("popt", [1.0, P[None], C])
def test_estimates_that_are_not_a_list(popt):
    refused(r"^popt must be .*one-dimensional.*cov=True", popt, C, error=ec.InputError)


def test_estimates_that_are_not_finite():
    for bad in (np.nan, np.inf):
        refused(r"^popt is not finite, \[1\.0, (nan|inf), 2\.0\]: the fit failed", [1.0, bad, 2.0], C, error=ec.InputError)


def test_estimates_that_are_not_numbers():
    q = ec.Model(order=1).input(1.0, std=0.1)
    for popt in ([q, q, q], ["a", "b", "c"], P * 1j, [object()] * 3):
        refused("^popt must be", popt, C, error=ec.InputError)


def test_an_infinite_matrix():
    refused("not finite.*as many parameters as points.*no effect", P, np.full((3, 3), np.inf))
    D = C.copy()
    D[1, 1] = np.nan
    refused("not finite", P, D)


def test_a_result_read_without_bounds_nor_initial_value():
    r = lmfit_result()
    r.params["k"] = SimpleNamespace(value=0.48, min=0.0, max=np.inf, init_value=None)
    assert ec.Model(order=1).fitted(r)[1].value == 0.48


def test_a_wrong_shape():
    for D in (C[:2, :2], C[:2], C.ravel(), 0.1, np.ones((8, 3))):
        refused(r"shape \(3, 3\).*give the covariance matrix of the parameters$", P, D)
    refused(r"shape \(3, 3\) for 3 parameters.*standard deviations", P, np.sqrt(np.diag(C)))
    refused(r"shape \(1, 1\) for 1 parameter, got", [1.0], C)


def test_not_numbers():
    refused("real numbers", P, "unscaled", error=ec.InputError)
    refused("real numbers", P, C * 1j, error=ec.InputError)


@pytest.mark.filterwarnings("error")
def test_a_negative_variance():
    D = C.copy()
    D[2, 2] = -1e-9
    refused("negative variance.*minimum.*centre", P, D)
    r = lmfit_result(covar=D)
    r.params["c"] = SimpleNamespace(value=1.1, min=0.0, max=np.inf)
    refused("negative variance", r)
    r.params["c"].value = 0.0             # at its bound as well: the variance comes first
    refused("negative variance", r)


def test_a_matrix_that_is_not_symmetric_or_not_positive():
    D = C.copy()
    D[0, 1] *= 1 + 1e-3
    refused("not symmetric", P, D)
    D[0, 1] = C[0, 1] * (1 + 1e-7)        # what an inversion can leave: the average is taken
    assert ec.covariance_matrix(ec.Model(order=1).fitted(P, D))[0, 1] == pytest.approx(C[0, 1] * (1 + 5e-8), rel=1e-12)
    D[0, 1] = C[0, 1] + 5e-5 * np.sqrt(C[0, 0] * C[1, 1])                   # 5e-5 on the correlation: a wrong entry
    refused("not symmetric.*centre", P, D)
    D[0, 1] = C[0, 1] + 5e-6 * np.sqrt(C[0, 0] * C[1, 1])
    assert ec.Model(order=1).fitted(P, D)[0].std == pytest.approx(0.4, rel=1e-14)
    D = C.copy()
    D[0, 1] = D[1, 0] = 0.02              # a correlation above 1
    refused("not positive.*centre", P, D)
    refused("singular.*centre", [1.0, 2.0], [[1.0, 1.0], [1.0, 1.0]])
    r = 1 - 2e-15                         # the smallest eigenvalue, 1 - r, is 9 times the precision of the floats
    refused("singular.*centre.*units.*order 1", [1.0, 2.0], [[1.0, r], [r, 1.0]])
    r = 1 - 3.33e-15                      # 15 times: the threshold is 10 n, with n = 2
    refused("singular", [1.0, 2.0], [[1.0, r], [r, 1.0]])
    r = 1 - 1e-13
    x, y = ec.Model(order=1).fitted([1.0, 2.0], [[1.0, r], [r, 1.0]])
    assert (x - y).gamma == pytest.approx(2e-13, rel=0.02)


def test_the_certified_mode_refuses_as_correlated_does():
    with pytest.raises(ec.UncertifiedError):
        ec.Model(order=1, certified=True).fitted(P, C)


def test_a_fixed_parameter_given_with_a_zero_variance():
    """iminuit keeps the fixed parameters in its matrix, with rows and columns of zeros."""
    D = np.zeros((4, 4))
    D[np.ix_([0, 1, 3], [0, 1, 3])] = C
    p = ec.Model(order=2).fitted([*P[:2], 5.0, P[2]], D)
    np.testing.assert_allclose(ec.covariance_matrix(p), D, rtol=1e-14, atol=0)
    assert p[2].std == 0 and p[2].value == 5.0


def test_parameters_of_very_different_sizes():
    """The conditioning is that of the correlation matrix: the units do not count."""
    s = np.array([1e-9, 1.0, 1e8])
    p = ec.Model(order=1).fitted(P * s, C * np.outer(s, s))
    np.testing.assert_allclose(ec.covariance_matrix(p), C * np.outer(s, s), rtol=1e-13)


# --- matrices of ill-conditioned fits, against the exact covariance -----------------------------------------------------
RANGES = {"0-10": np.linspace(0, 10, 25), "20-100": np.linspace(20, 100, 25), "years": np.arange(1990.0, 2021.0),
          "kelvin": np.linspace(273.15, 373.15, 21), "centred": np.linspace(-1, 1, 25)}


def curve_ratios(x, degree):
    """The standard deviation of the fitted polynomial at x, from np.polyfit and ``fitted``, over the exact one."""
    popt, pcov = np.polyfit(x, np.sin(x / np.ptp(x)), degree, w=np.full(len(x), 100.0), cov="unscaled")
    p = ec.Model(order=1).fitted(popt, pcov)
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(80):
        X = mpmath.matrix([[mpmath.mpf(float(t)) ** (degree - j) for j in range(degree + 1)] for t in x])
        exact = (X.T * X) ** -1 / 10000
        ratios = []
        for i in (0, len(x) // 3, len(x) // 2, len(x) - 1):
            curve = sum(float(X[i, j]) * p[j] for j in range(degree + 1))
            ratios.append(float(curve.std / mpmath.sqrt((X[i, :] * exact * X[i, :].T)[0])))
    return np.array(ratios)


@pytest.mark.parametrize("name,degree", [("0-10", 6), ("0-10", 8), ("20-100", 6), ("20-100", 8), ("kelvin", 4),
                                         ("years", 2), ("centred", 8)])
def test_an_accurate_matrix_is_taken(name, degree):
    """``correlated`` refuses some of them (0-10, degree 6), for an asymmetry of 1e-11 left by the inversion."""
    np.testing.assert_allclose(curve_ratios(RANGES[name], degree), 1, atol=5e-3)


@pytest.mark.filterwarnings("ignore:Polyfit may be poorly conditioned")
@pytest.mark.parametrize("name,degree", [("years", 3), ("years", 4), ("20-100", 12)])
def test_a_matrix_spoilt_by_rounding_is_refused(name, degree):
    with pytest.raises(ec.CovarianceError, match="centre"):
        curve_ratios(RANGES[name], degree)


# --- the real packages --------------------------------------------------------------------------------------------------
X = np.arange(8.0)
Y = np.array([10.31, 5.81, 4.02, 2.05, 1.62, 0.93, 0.20, 0.61])


def decay(x, a, k):
    return a * np.exp(-k * x)


def test_scipy_curve_fit():
    curve_fit = pytest.importorskip("scipy.optimize").curve_fit
    s = np.full(8, 0.5)
    absolute = ec.Model(order=1).fitted(*curve_fit(decay, X, Y, [10, 0.5], sigma=s, absolute_sigma=True))
    popt, pcov = curve_fit(decay, X, Y, [10, 0.5], sigma=s)
    scaled = ec.Model(order=1).fitted(popt, pcov)
    reduced = np.sum(((Y - decay(X, *popt)) / 0.5) ** 2) / 6
    assert scaled[1].gamma == pytest.approx(reduced * absolute[1].gamma, rel=1e-6)


@pytest.mark.filterwarnings("ignore:Covariance of the parameters")
def test_scipy_infinite_matrix():
    curve_fit = pytest.importorskip("scipy.optimize").curve_fit
    refused("not finite", *curve_fit(decay, X[:2], Y[:2], [10, 0.5]))


@pytest.mark.parity
def test_lmfit():
    lmfit = pytest.importorskip("lmfit")
    model = lmfit.Model(decay)
    fit = model.fit(Y, x=X, a=10, k=0.5, weights=2.0, scale_covar=False)
    a, k = ec.Model(order=1).fitted(fit)
    assert (a.value, k.value) == (fit.params["a"].value, fit.params["k"].value)
    assert k.std == pytest.approx(fit.params["k"].stderr, rel=1e-12)
    params = model.make_params(a=10, k=0.5)
    params["a"].vary = False
    (k,) = ec.Model(order=1).fitted(model.fit(Y, params, x=X))
    assert k.std > 0


@pytest.mark.parity
def test_lmfit_tied_parameters_and_minimizer():
    """A peak: the width at half maximum is tied to sigma, and computed from it with its error."""
    lmfit = pytest.importorskip("lmfit")
    x = np.linspace(-3, 3, 21)
    y = 2 * np.exp(-(x - 0.4)**2 / 2) + 0.03 * np.cos(7 * x)
    model = lmfit.models.GaussianModel()
    fit = model.fit(y, model.guess(y, x=x), x=x)
    amplitude, center, sigma = ec.Model(order=1).fitted(fit)
    width = 2 * ec.sqrt(2 * ec.log(2.0)) * sigma
    assert width.std == pytest.approx(fit.params["fwhm"].stderr, rel=1e-6)
    height = amplitude / (sigma * np.sqrt(2 * np.pi))
    assert height.std == pytest.approx(fit.params["height"].stderr, rel=1e-6)
    result = lmfit.minimize(lambda p: decay(X, p["a"], p["k"]) - Y, model_params(lmfit))
    assert ec.Model(order=1).fitted(result)[1].std == pytest.approx(result.params["k"].stderr, rel=1e-12)


def model_params(lmfit, start=0.4, **bounds):
    p = lmfit.Parameters()
    p.add("a", 10.0)
    p.add("k", start, **bounds)
    return p


@pytest.mark.parity
@pytest.mark.parametrize("start,bounds", [(0.4, dict(max=0.42)), (0.3, dict(max=0.42)), (0.4, dict(min=0, max=0.42)),
                                          (0.7, dict(min=0.6)), (0.4, dict(max=0.5)), (0.3, dict(max=0.5))])
def test_lmfit_parameter_at_its_bound(start, bounds):
    """The minimum is at k = 0.5016. At a bound, lmfit 1.3.4 gives no matrix, or one that depends on the initial value."""
    lmfit = pytest.importorskip("lmfit")
    fit = lmfit.minimize(lambda p: decay(X, p["a"], p["k"]) - Y, model_params(lmfit, start, **bounds))
    refused("covar is None.*ended at its bound" if fit.covar is None else "'k' ended at its bound", fit, error=ec.InputError)


@pytest.mark.parity
@pytest.mark.parametrize("bound", [0.0, 1e6])
def test_lmfit_offset_on_either_side_of_its_bound(bound):
    """The true offset is the bound. Without the bound, the best offset is below it one time in two: with the bound, the fit
    then ends there, and is refused; when the best offset is above, even by less than a standard deviation, it is taken."""
    lmfit = pytest.importorskip("lmfit")
    x, count = np.linspace(0, 10, 25), {True: 0, False: 0}

    def fit(y, start, low):
        p = lmfit.Parameters()
        p.add("a", 8.0)
        p.add("k", 0.4)
        p.add("c", bound + start, min=low)
        return lmfit.minimize(lambda p: (decay(x, p["a"], p["k"]) + p["c"] - y) / 0.2, p, scale_covar=False)

    for seed in range(20):
        y = decay(x, 10, 0.5) + bound + 0.2 * np.random.default_rng(seed).standard_normal(25)
        best = fit(y, 0.5, -np.inf)
        at = best.params["c"].value < bound
        for start in (0.05, 0.5):
            result = fit(y, start, bound)
            if at and result.covar is not None:
                refused("'c' ended at its bound", result, error=ec.InputError)
                count[at] += 1
            elif not at:
                c = ec.Model(order=1).fitted(result)[2]
                assert c.std == pytest.approx(best.params["c"].stderr, rel=0.02)
                count[at] += c.value - bound < c.std
    assert count[False] > 8 and (count[True] > 8 or bound)           # (near 1e6, lmfit gives no matrix at the bound)


@pytest.mark.parity
def test_lmfit_method_without_matrix_then_leastsq():
    lmfit = pytest.importorskip("lmfit")
    fit = lmfit.Model(decay).fit(Y, x=X, a=10, k=0.4, method="nelder")
    if fit.covar is None:                 # (lmfit estimates it when numdifftools is installed)
        refused("covar is None", fit, error=ec.InputError)
    again = lmfit.Model(decay).fit(Y, fit.params, x=X)
    assert ec.Model(order=1).fitted(again)[1].std == pytest.approx(0.0245, abs=1e-4)
