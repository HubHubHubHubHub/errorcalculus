"""Edge cases of the sampling estimators and of check_germ: a sampler law that is not centred, check_germ in dimension 2
with draws that are not common between scales, ``against`` under sampling, samplers that modify x in place, a random
simulator that is not finite at x, the regime of a germ that vanishes, a seed given as a Generator, overflow in the
kurtosis check."""

import math
import warnings

import numpy as np
import pytest

from errorcalculus import GermError, InputError, LimitWarning, NonFiniteError
from errorcalculus import limits as lim


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        return lim.emergence(*args, **kwargs)


def test_sampler_law_not_centred_is_accepted():
    """A law declared not centred is not checked for a zero mean (it is not refused)."""
    law = lim.Law.from_sampler(lambda rng, shape: rng.exponential(size=shape), centred=False)
    germ = lim.Germ(lambda x, z, s: x + s * z, noise=law)
    r = _quiet(lambda t: t, germ, at=0.0, n_samples=10_000, seed=0)
    assert abs(r.bias - 1.0) <= 4.0 * r.bias_error + 0.05
    assert lim.check_germ(germ, at=0.0, n_samples=10_000, seed=0).regime == "weakly random"


def _binomial_2d(rng, x, s):
    m = int(round(1.0 / s))
    return np.stack([x[0] + s, rng.binomial(m, x[1]) / m])


def _circle(rng, x, s):
    th = rng.uniform(0.0, 2.0 * np.pi, x.shape[1])
    return x + np.sqrt(s) * np.stack([np.cos(th), np.sin(th)])


@pytest.mark.parametrize("sampler", [_binomial_2d, _circle])
def test_check_germ_two_dimensions_black_box(sampler):
    """Each checked quantity has its own standard error: no false "not resolved" in dimension 2."""
    germ = lim.Germ.from_sampler(sampler, dim=2)
    regimes = [lim.check_germ(germ, at=[0.2, 0.3], n_samples=10_000, seed=k).regime for k in range(20)]
    assert regimes.count("strongly random") >= 19, regimes


def test_against_under_sampling():
    """Under sampling, the order towards a target uses the covariance of the samples, and the gaps are also given in
    standard errors (gamma_z, bias_z); not under quadrature."""
    def gc(rng, x, s):
        m = int(round(1.0 / s))
        return rng.binomial(m, x) / m
    r = _quiet(lambda t: t * t, lim.Germ.from_sampler(gc), at=0.3, n_samples=20_000, seed=3)
    a = r.against(gamma=4 * 0.09 * 0.21, bias=0.21)
    assert not (a["bias_order"].resolved and a["bias_order"].order < 0.0)
    assert set(a) == {"gamma_order", "bias_order", "gamma_gap", "bias_gap", "gamma_z", "bias_z"}
    assert abs(a["bias_z"]) < 5.0 and abs(a["gamma_z"]) < 5.0
    q = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3).against(gamma=math.exp(0.6))
    assert set(q) == {"gamma_order", "gamma_gap"}


def test_sampler_modifying_x_in_place():
    def inplace(rng, x, s):
        x += np.sqrt(s) * rng.standard_normal(x.shape)
        return x
    germ = lim.Germ.from_sampler(inplace)
    r = _quiet(np.exp, germ, at=0.3, n_samples=20_000, seed=1)
    assert abs(r.gamma - math.exp(0.6)) <= 0.2
    assert lim.check_germ(germ, at=0.3, n_samples=20_000, seed=1).regime == "strongly random"


def test_random_function_not_finite_at_x():
    rf = lim.RandomFunction(lambda x, rng: np.sqrt(x - 0.31) + 0.0 * rng.standard_normal(np.shape(x)),
                            estimand="path")
    with pytest.raises(NonFiniteError):
        lim.emergence(rf, lim.additive(std=1.0), at=0.3, n_samples=10_000, seed=0)


def test_vanishing_germ_is_not_weakly_random():
    """Weakly random needs a non-zero limit of E[δ]/s (the bias dominates); a germ that vanishes at order s is
    neither weakly nor strongly random at this gauge: it is negligible."""
    rep = lim.check_germ(lim.Germ(lambda x, s: x + s * s, noise=None), at=0.4)
    assert rep.regime == "negligible"
    assert any("Γ = 0 and A = 0" in n for n in rep.notes)


def test_seed_as_generator_is_refused_clearly():
    with pytest.raises(InputError, match="seed"):
        lim.emergence(np.exp, lim.additive(std=1.0), at=0.3, method="sampling", n_samples=1_000,
                      seed=np.random.default_rng(0))
    with pytest.raises(InputError, match="seed"):
        lim.check_germ(lim.Germ.from_sampler(lambda rng, x, s: x), at=0.3, seed=np.random.default_rng(0))


def test_kurtosis_check_does_not_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("ignore", LimitWarning)
        r = lim.emergence(lambda t: 1e40 * np.exp(t), lim.additive(std=1.0), at=0.3, method="sampling",
                          n_samples=2_000, seed=0)
    assert math.isfinite(r.gamma)


def test_declared_centred_still_checked():
    law = lim.Law.from_sampler(lambda rng, shape: rng.exponential(size=shape), centred=True, reduced=True)
    with pytest.raises(GermError, match="centred"):
        lim.emergence(np.exp, lim.additive(std=1.0, noise=law), at=0.0, n_samples=10_000, seed=0)
