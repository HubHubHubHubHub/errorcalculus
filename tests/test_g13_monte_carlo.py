"""G13: Monte Carlo. Γ̂ and Â within 4 standard errors of Γ and A at s = 1e-4 (beyond, the O(s) bias of the estimator
exceeds the standard error), five reference cases, fixed seed, n_samples = 10⁶."""

import numpy as np
import pytest

import errorcalculus as ec
from _reference_cases import CASES, setup


@pytest.mark.parametrize("i", range(5))
def test_g13(i):
    m, xs, f = setup(CASES[i])
    F = f(*xs)
    s = 1e-4
    r = ec.compare.monte_carlo(f, list(xs), scale=s, n_samples=1_000_000, seed=1000 + i)
    assert r.n_evaluations == 1_000_001
    assert abs(r.gamma_estimate - F.gamma) <= 4 * r.variance_stderr / s
    assert abs(r.bias_estimate - F.bias) <= 4 * r.bias_stderr / s
    # the standard errors are informative (not vacuous): a few per mille of Γ, a few per cent of A at most
    assert r.variance_stderr / s <= 1e-2 * F.gamma
    assert r.bias_stderr / s <= 5e-2 * abs(F.bias)


def test_g13_seed_reproducible_and_loop_equals_vectorized():
    m, xs, f = setup(CASES[0])
    r1 = ec.compare.monte_carlo(f, list(xs), scale=1e-3, n_samples=400, seed=7)
    r2 = ec.compare.monte_carlo(f, list(xs), scale=1e-3, n_samples=400, seed=7)
    r3 = ec.compare.monte_carlo(f, list(xs), scale=1e-3, n_samples=400, seed=7, vectorized=False)
    assert r1 == r2 or (r1.variance == r2.variance and r1.bias == r2.bias)
    assert r3.variance == pytest.approx(r1.variance, rel=1e-12, abs=0.0)
    assert r3.bias == pytest.approx(r1.bias, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("dist", ["uniform", "callable"])
def test_g13_other_distributions(dist):
    """For F linear the variance does not depend on the law of z (unit variance): Γ̂ ≈ Γ; Â = ∇F·b exactly with the
    antithetic pairs of a library law, within 4 standard errors with the independent draws of a user law."""
    m = ec.Model(order=2)
    x, y = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]], bias=[0.1, -0.2])
    f = lambda x, y: 3 * x - 2 * y  # noqa: E731
    law = "uniform" if dist == "uniform" else (lambda rng, shape: rng.choice([-1.0, 1.0], size=shape))
    r = ec.compare.monte_carlo(f, [x, y], scale=1e-2, distribution=law, n_samples=200_000, seed=3)
    F = f(x, y)
    assert abs(r.gamma_estimate - F.gamma) <= 4 * r.variance_stderr / 1e-2
    if dist == "uniform":
        assert r.bias_estimate == pytest.approx(F.bias, rel=1e-10)
        assert any("antithetic pairs" in n for n in r.notes)
    else:
        assert abs(r.bias_estimate - F.bias) <= 4 * r.bias_stderr / 1e-2
        assert any("independent draws" in n for n in r.notes)


def test_g13_asymmetric_user_law():
    """Regression: with antithetic pairs an asymmetric user law was symmetrised in silence (odd moments lost).
    F = x², x = 1, σ = 1, s = 0.01, z = Exp(1) − 1 (centred, reduced, third moment 2): Var F(x̃) = 4s + 4s^{3/2}·μ₃ +
    s²(μ₄ − 1) with μ₃ = 2, μ₄ = 9, that is 0.0488, against 0.0408 for the symmetrised law."""
    m = ec.Model(order=2)
    x = m.input(1.0, std=1.0, bias=0.0)
    law = lambda rng, shape: rng.exponential(1.0, size=shape) - 1.0  # noqa: E731
    s = 0.01
    r = ec.compare.monte_carlo(lambda x: x * x, [x], scale=s, distribution=law, n_samples=400_000, seed=11)
    exact = 4 * s + 4 * s ** 1.5 * 2 + s * s * (9 - 1)
    assert abs(r.variance - exact) <= 4 * r.variance_stderr
    assert abs(r.variance - 0.0408) > 10 * r.variance_stderr


@pytest.mark.parametrize("law", ["normal", "user"])
def test_g13_smallest_n_samples_calibrated(law):
    """Regression: with one pair per batch, the z-scores of the bias had a standard deviation of 1.5 at
    n_samples = 40. Now n_samples ≥ 400; at 400, over 400 seeds, the z-scores of the bias and of the variance against a
    run of 4·10⁶ samples have a standard deviation in [0.85, 1.25] and |mean| ≤ 0.25."""
    m = ec.Model(order=2)
    x, y = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]], bias=[0.1, -0.2])
    f = lambda x, y: x * ec.exp(y)  # noqa: E731
    s = 1e-2
    dist = "normal" if law == "normal" else (lambda rng, shape: rng.standard_normal(shape))
    big = ec.compare.monte_carlo(f, [x, y], scale=s, n_samples=4_000_000, seed=0)
    zb, zv = [], []
    for seed in range(400):
        r = ec.compare.monte_carlo(f, [x, y], scale=s, n_samples=400, seed=seed, distribution=dist)
        assert r.n_evaluations == 401
        zb.append((r.bias - big.bias) / r.bias_stderr)
        zv.append((r.variance - big.variance) / r.variance_stderr)
    for z in (zb, zv):
        assert 0.85 <= float(np.std(z)) <= 1.25 and abs(float(np.mean(z))) <= 0.25


@pytest.mark.parametrize("a", [0.0, 1.0])
def test_g13_paired_variance_unbiased(a):
    """Regression: under antithetic pairs the variance was Σ(v − v̄)²/(2P − 1) over the 2P values, of expectation
    σ²(2P − 1 − ρ)/(2P − 1) since the members of a pair are correlated (ρ). Checked at P = 2, where the bias of that
    estimator is −ρ/3, on F(z) = z + a z², z standard normal, pairs (F(z), F(−z)): σ² = 1 + 2a², ρ = (2a² − 1)/(1 + 2a²)
    (ρ = −1 for a = 0, ρ = 1/3 for a = 1). Over 40 000 replicates the new estimate is within 4 standard errors of σ², the
    old one more than 10 standard errors away."""
    from errorcalculus.compare import _paired_variance

    rng = np.random.default_rng(2026)
    sigma2 = 1.0 + 2.0 * a * a
    new, old = [], []
    for z in rng.standard_normal((40_000, 2)):
        Fp, Fm = z + a * z * z, -z + a * z * z
        new.append(_paired_variance(Fp, Fm))
        v = np.concatenate([Fp, Fm])
        old.append(float(np.sum((v - v.mean()) ** 2) / 3.0))
    for est, near in ((new, True), (old, False)):
        se = float(np.std(est, ddof=1)) / np.sqrt(len(est))
        dev = abs(float(np.mean(est)) - sigma2)
        assert (dev <= 4 * se) if near else (dev >= 10 * se)


def test_g13_linear_variance_is_mean_square_half_difference():
    """For a linear F under antithetic pairs, the variance returned is the mean of ((F(c + D_i) − F(c − D_i))/2)² over
    the P pairs, an unbiased estimate (not that mean times 2P/(2P − 1)). The draws are reproduced from the seed: the
    first draw of numpy.random.default_rng(seed) is the (k, P) array of z."""
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.2, bias=0.0)
    s, P, seed = 1e-2, 200, 5
    r = ec.compare.monte_carlo(lambda x: 3 * x + 1, [x], scale=s, n_samples=2 * P, seed=seed)
    z = np.random.default_rng(seed).standard_normal((1, P))[0]
    expected = float(np.mean((3 * np.sqrt(s) * 0.2 * z) ** 2))
    assert r.variance == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert any("correlation within pairs accounted for" in n for n in r.notes)


def test_g13_no_source():
    m = ec.Model(order=2)
    x = m.input(2.0, std=0.0, bias=0.3)
    r = ec.compare.monte_carlo(lambda x: x * x, [x], scale=0.01, seed=0)
    assert r.variance == 0.0 and r.variance_stderr == 0.0 and r.bias_stderr == 0.0 and r.n_evaluations == 2
    assert r.bias == pytest.approx((2.003) ** 2 - 4.0, rel=1e-12, abs=0.0)


def test_g13_errors():
    m, xs, f = setup(CASES[0])
    with pytest.raises(ec.UnsupportedDistributionError):
        ec.compare.monte_carlo(f, list(xs), distribution="cauchy")
    with pytest.raises(ec.InputError):
        ec.compare.monte_carlo(f, list(xs), n_samples=3)
    with pytest.raises(ec.InputError):
        ec.compare.monte_carlo(f, list(xs), n_samples=399)
    with pytest.raises(ec.InputError):
        ec.compare.monte_carlo(f, list(xs), scale=0.0)
    m2 = ec.Model(order=2)
    u = m2.input(0.1, std=1.0)
    with pytest.raises(ec.NonFiniteError, match="domain"):  # the samples leave the domain of log
        ec.compare.monte_carlo(lambda u: ec.log(u), [u], scale=1.0, n_samples=1000, seed=0)
