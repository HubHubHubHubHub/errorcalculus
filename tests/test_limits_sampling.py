"""Sampling estimators of emergence: antithetic pairs, linear control variate, plain means; standard errors.

G33 (sampling part): the bias of the square contains the variance at every scale, under pairs, control and plain means.
G34: the standard error of Â is constant in s with pairs or control, of slope −½ in s without.
G35: calibration at the smallest number of samples admitted: z-scores of ``gamma_finest`` and ``bias_finest`` against
the exact values at the scale s (closed forms), standard deviation in [0.85, 1.15], mean in [−0.25, 0.25].
G40 (sampling part): the fields of ScaleResult are recomputed from ``plus``, ``minus`` and ``scale`` (pairs), and from
``samples`` and ``noise`` (control, plain means).
"""

import math
import warnings

import mpmath as mp
import numpy as np
import pytest

from errorcalculus import GermError, InputError, LimitWarning
from errorcalculus import limits as lim

X0 = 0.3


def _quiet(*args, **kwargs):
    kwargs.setdefault("keep_samples", True)       # the tests read the samples
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        return lim.emergence(*args, **kwargs)


# --- closed forms of E[Δ]/s and E[Δ²]/s for F = exp at x, x̃ = x + √s z -------------------------------------------------
def _mgf(kind, t):
    t = mp.mpf(t)
    if kind == "normal":
        return mp.exp(t * t / 2)
    if kind == "uniform":
        a = mp.sqrt(3) * t
        return mp.sinh(a) / a
    return mp.exp(-t) / (1 - t)          # exponential: z = u − 1


def _exact_exp(kind, x, s):
    """(E[Δ]/s, E[Δ²]/s) at the scale s, for F = exp."""
    with mp.workdps(50):
        r = mp.sqrt(mp.mpf(s))
        ex = mp.exp(mp.mpf(x))
        m1, m2 = _mgf(kind, r), _mgf(kind, 2 * r)
        return float(ex * (m1 - 1) / s), float(ex * ex * (m2 - 2 * m1 + 1) / s)


# --- contract ---------------------------------------------------------------------------------------------------------
def test_sampling_runs_with_pairs_by_default_for_a_symmetric_noise():
    r = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=20_000, seed=1)
    assert r.method == "sampling"
    assert any("pairs" in n for n in r.notes)
    for res in r.results:
        assert res.bias_rate_stderr > 0.0 and res.second_moment_rate_stderr > 0.0 and res.variance_rate_stderr > 0.0
        assert res.plus.shape == (10_000,) and res.minus.shape == (10_000,)
        assert res.samples.shape == (20_000,) and res.weights is None
    # the same draws at every scale
    assert all(np.array_equal(r.results[0].noise, res.noise) for res in r.results)
    assert r.n_evaluations == 1 + 4 * 20_000


def test_sampling_is_reproducible_with_a_seed():
    a = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=4_000, seed=7)
    b = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=4_000, seed=7)
    c = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=4_000, seed=8)
    assert a.gamma == b.gamma and a.bias == b.bias
    assert a.gamma != c.gamma


def test_auto_reduction_is_control_for_an_asymmetric_centred_noise():
    r = _quiet(np.exp, lim.additive(std=1.0, noise=lim.Law.exponential()), at=X0, method="sampling",
               n_samples=20_000, seed=2)
    assert any("control" in n for n in r.notes)
    assert r.results[0].plus is None and r.results[0].noise.shape == (1, 20_000)


def test_plain_means_are_noted_with_their_cost():
    r = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=4_000, seed=3,
               variance_reduction="none")
    assert any("1/√s" in n for n in r.notes)


def test_minimal_number_of_samples():
    with pytest.raises(InputError, match="400"):
        lim.emergence(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=399)
    with pytest.raises(InputError, match="10000"):
        lim.emergence(np.exp, lim.additive(std=1.0, noise=lim.Law.exponential()), at=X0, method="sampling",
                      n_samples=9_999)
    _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=400, seed=0)
    _quiet(np.exp, lim.additive(std=1.0, noise=lim.Law.exponential()), at=X0, method="sampling", n_samples=10_000,
           seed=0)


def test_reductions_need_their_property():
    with pytest.raises(GermError, match="symmetric"):
        lim.emergence(np.exp, lim.additive(std=1.0, noise=lim.Law.exponential()), at=X0, method="sampling",
                      variance_reduction="pairs")
    shifted = lim.Germ(lambda x, z, s: x + math.sqrt(s) * z, noise=lim.Law.normal(mean=1.0))
    with pytest.raises(GermError, match="centred"):
        lim.emergence(np.exp, shifted, at=X0, method="sampling", variance_reduction="control", n_samples=10_000)


def test_declared_properties_of_a_sampler_law_are_checked_on_the_draws():
    """A sampler law declared symmetric but asymmetric (exponential): its third moment is many standard errors from 0."""
    liar = lim.Law.from_sampler(lambda rng, shape: rng.exponential(size=shape) - 1.0, centred=True, symmetric=True,
                                reduced=True)
    with pytest.raises(GermError, match="third moment"):
        lim.emergence(np.exp, lim.additive(std=1.0, noise=liar), at=X0, n_samples=20_000, seed=0)
    liar2 = lim.Law.from_sampler(lambda rng, shape: rng.exponential(size=shape), centred=True, reduced=True)
    with pytest.raises(GermError, match="mean"):
        lim.emergence(np.exp, lim.additive(std=1.0, noise=liar2), at=X0, n_samples=20_000, seed=0)


def test_sampler_law_goes_to_sampling_by_default():
    law = lim.Law.from_sampler(lambda rng, shape: rng.standard_normal(shape), centred=True, symmetric=True,
                               reduced=True)
    r = _quiet(np.exp, lim.additive(std=1.0, noise=law), at=X0, n_samples=20_000, seed=4)
    assert r.method == "sampling"
    assert abs(r.gamma - math.exp(0.6)) <= 5 * r.gamma_error


def test_too_many_nodes_go_to_sampling():
    """3¹¹ > 10⁵ nodes: method="auto" samples."""
    c = np.linspace(0.05, 0.14, 11)
    r = _quiet(lambda X: np.exp(np.tensordot(c, X, axes=1)), lim.additive(std=np.ones(11)), at=np.zeros(11),
               n_samples=20_000, seed=5)
    assert r.method == "sampling"
    assert abs(r.gamma - float(c @ c)) <= 5 * r.gamma_error


# --- G33 under sampling ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("noise, reduction", [(lim.Law.normal(), "pairs"), (lim.Law.normal(), "control"),
                                              (lim.Law.normal(), "none"), (lim.Law.exponential(), "control"),
                                              (lim.Law.uniform(), "pairs")])
def test_g33_square_bias_identity_under_sampling(noise, reduction):
    r = _quiet(np.exp, lim.additive(std=1.0, noise=noise), at=X0, method="sampling", n_samples=20_000, seed=11,
               variance_reduction=reduction)
    for res in r.results:
        big = float(np.max(res.samples ** 2)) / res.scale
        gap = res.square_bias_rate - 2.0 * r.value * res.bias_rate - res.second_moment_rate
        assert abs(gap) <= 1e-12 * big


# --- G40 under sampling ----------------------------------------------------------------------------------------------
def test_g40_fields_recomputed_from_plus_and_minus():
    r = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=10_000, seed=12)
    F0 = r.value
    for res in r.results:
        dp, dm = res.plus - F0, res.minus - F0
        b = math.fsum(0.5 * (dp + dm)) / dp.size / res.scale
        q = math.fsum(0.5 * (dp * dp + dm * dm)) / dp.size / res.scale
        assert b == pytest.approx(res.bias_rate, rel=1e-13, abs=1e-13 * abs(q))
        assert q == pytest.approx(res.second_moment_rate, rel=1e-13, abs=0.0)
        assert np.array_equal(res.samples, np.concatenate([res.plus, res.minus]))


@pytest.mark.parametrize("noise, reduction", [(lim.Law.exponential(), "control"), (lim.Law.normal(), "none")])
def test_g40_fields_recomputed_from_samples_and_noise(noise, reduction):
    r = _quiet(np.exp, lim.additive(std=1.0, noise=noise), at=X0, method="sampling", n_samples=10_000, seed=13,
               variance_reduction=reduction)
    F0 = r.value
    for res in r.results:
        D = res.samples - F0
        z = res.noise
        for y, field in ((D, "bias_rate"), (D * D, "second_moment_rate")):
            if reduction == "control":
                A = np.column_stack([np.ones(D.size), z.T])
                coef = np.linalg.lstsq(A, y, rcond=None)[0]
                est = coef[0] / res.scale                  # E z = 0 known: the intercept is the controlled mean
            else:
                est = math.fsum(y) / y.size / res.scale
            assert est == pytest.approx(getattr(res, field), rel=1e-9, abs=1e-12)


# --- G34 ---------------------------------------------------------------------------------------------------------------
SCALES34 = [1e-4, 1e-5, 1e-6]


@pytest.mark.parametrize("noise, reduction", [(lim.Law.normal(), "pairs"), (lim.Law.exponential(), "control")])
def test_g34_standard_error_of_the_bias_is_constant_in_s(noise, reduction):
    r = _quiet(np.exp, lim.additive(std=1.0, noise=noise), at=X0, method="sampling", n_samples=40_000, seed=21,
               variance_reduction=reduction, scales=SCALES34)
    ratio = r.results[-1].bias_rate_stderr / r.results[0].bias_rate_stderr
    assert 0.9 <= ratio <= 1.1


def test_g34_standard_error_of_the_bias_grows_as_one_over_root_s_without_reduction():
    r = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=40_000, seed=22,
               variance_reduction="none", scales=SCALES34)
    slope = math.log(r.results[-1].bias_rate_stderr / r.results[0].bias_rate_stderr) / math.log(1e-2)
    assert slope == pytest.approx(-0.5, abs=0.05)


def test_standard_error_of_gamma_is_constant_in_s_in_every_case():
    for reduction in ("pairs", "control", "none"):
        r = _quiet(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=40_000, seed=23,
                   variance_reduction=reduction, scales=SCALES34)
        ratio = r.results[-1].second_moment_rate_stderr / r.results[0].second_moment_rate_stderr
        assert 0.9 <= ratio <= 1.1, reduction


# --- G35 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind, n", [("normal", 400), ("uniform", 400), ("exponential", 10_000)])
def test_g35_calibration_at_the_smallest_number_of_samples(kind, n):
    noise = {"normal": lim.Law.normal(), "uniform": lim.Law.uniform(), "exponential": lim.Law.exponential()}[kind]
    germ = lim.additive(std=1.0, noise=noise)
    zb, zg = [], []
    exact = None
    for seed in range(400):
        r = _quiet(np.exp, germ, at=X0, method="sampling", n_samples=n, seed=seed)
        last = r.results[-1]
        if exact is None:
            exact = _exact_exp(kind, X0, last.scale)
        zb.append((r.bias_finest - exact[0]) / last.bias_rate_stderr)
        zg.append((r.gamma_finest - exact[1]) / last.second_moment_rate_stderr)
    for z in (np.array(zb), np.array(zg)):
        assert 0.85 <= float(np.std(z)) <= 1.15
        assert -0.25 <= float(np.mean(z)) <= 0.25


# --- limits under sampling -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("noise", [lim.Law.normal(), lim.Law.exponential(), lim.Law.uniform()])
def test_limits_within_their_indicator(noise):
    r =_quiet(np.exp, lim.additive(std=1.0, noise=noise), at=X0, method="sampling", n_samples=200_000, seed=31)
    assert abs(r.gamma - math.exp(0.6)) <= 4 * r.gamma_error
    assert abs(r.bias - 0.5 * math.exp(0.3)) <= 4 * r.bias_error
    assert r.gamma_order.order_stderr is None or r.gamma_order.order_stderr >= 0.0
    assert any("extrapolation" in n for n in r.notes)


def test_heavy_tails_warn():
    """F = exp(4x) under the exponential noise at the smallest number of samples: the kurtosis of Δ² is far too large
    for its standard error to be trusted."""
    with pytest.warns(LimitWarning, match="kurtosis"):
        lim.emergence(lambda t: np.exp(4.0 * t), lim.additive(std=1.0, noise=lim.Law.exponential()), at=0.0,
                      method="sampling", n_samples=10_000, seed=1)


def test_no_heavy_tail_warning_on_a_regular_case():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        lim.emergence(np.exp, lim.additive(std=1.0), at=X0, method="sampling", n_samples=200_000, seed=2)
    assert not any("kurtosis" in str(w.message) for w in rec)
