"""G39: check_germ — the regimes "weakly random" (a shift s·b alone) and "strongly random"; the graduation is "not
resolved" at x = 0.77, 0.3 and 1/3 (two sequences of scales); Germ.from_sampler (a black box) is accepted.

Graduation of step a, without noise, s = a²/12 (Bouleau 2021, chap. 4, p. 41–44): the quotient (Δx)²/s has no limit
at a point. At x = 1/3 with a = 0.4/2^k it equals 4/3 at every step (a constant sequence, wrong limit); at x = 0.3 the
error vanishes from a = 0.1 on; the second sequence of scales (× 0.618) reveals both.
"""

import math
import warnings

import numpy as np
import pytest

from errorcalculus import GermError, InputError, LimitWarning
from errorcalculus import limits as lim

GRAD_SCALES = (0.4 / 2.0 ** np.arange(6)) ** 2 / 12.0


def graduation():
    return lim.Germ(lambda x, s: np.sqrt(12 * s) * np.round(x / np.sqrt(12 * s)), noise=None, name="graduation")


def gc_sampler(rng, x, s):
    """Glivenko–Cantelli: Y_n = Bin(n, y)/n with s = 1/n (Bouleau 2021, section 10.2, p. 221–222)."""
    n = int(round(1.0 / s))
    return rng.binomial(n, x) / n


def test_strongly_random_additive():
    rep = lim.check_germ(lim.additive(std=1.0), at=0.3)
    assert rep.regime == "strongly random"
    assert np.allclose(rep.drift, 0.0, atol=1e-15)
    assert np.allclose(rep.covariance, 1.0, rtol=1e-13)
    assert rep.drift.shape == (4, 1) and rep.covariance.shape == (4, 1, 1) and rep.fourth.shape == (4,)
    assert rep.fourth == pytest.approx(3.0 * rep.scales, rel=1e-12)         # E|δ|⁴/s = 3s → 0: local
    assert rep.fourth_order.resolved and rep.fourth_order.order == pytest.approx(1.0, abs=1e-6)
    assert "strongly random" in rep.table()


def test_strongly_random_mehler_and_two_dimensions():
    assert lim.check_germ(lim.mehler(), at=0.7).regime == "strongly random"
    L = np.array([[1.0, 0.0], [0.5, 2.0]])
    rep = lim.check_germ(lim.additive(sharp=L), at=[0.1, -0.2])
    assert rep.regime == "strongly random"
    assert np.allclose(rep.covariance[-1], L @ L.T, rtol=1e-12)
    assert rep.drift.shape == (4, 2) and rep.covariance.shape == (4, 2, 2)


@pytest.mark.parametrize("germ", [lim.additive(std=0.0, bias=1.5),
                                  lim.Germ(lambda x, s: x + s * np.sin(x), noise=None),
                                  lim.Germ(lambda x, z, s: x + s * (1.0 + 0.3 * z), noise=lim.Law.normal())])
def test_weakly_random(germ):
    """A shift s·b, or a noise of order s (not √s): Var δ/s → 0 while E δ/s has a non-zero limit."""
    rep = lim.check_germ(germ, at=0.4)
    assert rep.regime == "weakly random"


@pytest.mark.parametrize("x", [0.77, 0.3, 1.0 / 3.0])
def test_graduation_is_not_resolved(x):
    rep = lim.check_germ(graduation(), at=x, scales=GRAD_SCALES)
    assert rep.regime == "not resolved"
    assert any("weak_limits" in n or "averaged" in n for n in rep.notes)


def test_graduation_at_one_third_is_refused_by_t1():
    """At x = 1/3 the first sequence gives (Δx)²/s = 4/3 at every step from a = 0.2 on (1/3 at a = 0.4), but the drift
    E[δ]/s diverges with alternating signs: (T1) refuses it (the second sequence is not what refuses it; its witness
    is the log-periodic drift of test_limits_audit_s11.py)."""
    rep = lim.check_germ(graduation(), at=1.0 / 3.0, scales=GRAD_SCALES)
    assert np.allclose(rep.covariance[1:, 0, 0], 4.0 / 3.0, rtol=1e-9)
    assert rep.regime == "not resolved"
    assert any("(T1)" in n for n in rep.notes)


def test_black_box_glivenko_cantelli():
    germ = lim.Germ.from_sampler(gc_sampler, name="Glivenko–Cantelli")
    assert germ.noise is None and germ.expansion is None
    rep = lim.check_germ(germ, at=0.3, n_samples=100_000, seed=1)
    assert rep.regime == "strongly random"
    assert abs(rep.covariance[-1, 0, 0] - 0.21) <= 0.01
    # emergence on the black box: Γ[x²] = 4y²·y(1 − y), A[x²] = y(1 − y), by plain means
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        r = lim.emergence(lambda t: t * t, germ, at=0.3, n_samples=100_000, seed=2)
    assert r.method == "sampling"
    assert abs(r.gamma - 4 * 0.09 * 0.21) <= 4.0 * r.gamma_error
    assert abs(r.bias - 0.21) <= 4.0 * r.bias_error
    assert any("1/√s" in n for n in r.notes)


def test_black_box_refusals():
    germ = lim.Germ.from_sampler(gc_sampler)
    with pytest.raises(InputError, match="sampler"):
        lim.emergence(np.exp, germ, at=0.3, method="quadrature")
    with pytest.raises(GermError, match="sampler"):
        lim.emergence(np.exp, germ, at=0.3, variance_reduction="pairs")
    with pytest.raises(GermError, match="sample"):
        germ.perturb(np.array([0.3]), None, 0.01)
    x = germ.sample(0.3, scale=0.01, size=1000, seed=3)
    assert x.shape == (1000,) and np.all((x >= 0.0) & (x <= 1.0))
    with pytest.raises(InputError, match="callable"):
        lim.Germ.from_sampler(3)
    bad = lim.Germ.from_sampler(lambda rng, x, s: np.zeros(3))
    with pytest.raises(GermError, match="shape"):
        lim.check_germ(bad, at=0.3, n_samples=10_000)


def test_check_germ_arguments():
    with pytest.raises(InputError, match="at"):
        lim.check_germ(lim.additive(std=1.0))
    with pytest.raises(InputError, match="Germ"):
        lim.check_germ("additive", at=0.0)
    with pytest.raises(InputError, match="n_samples"):
        lim.check_germ(lim.additive(std=1.0), at=0.0, n_samples=0)


def test_check_germ_by_sampling():
    """The exponential noise by sampling (a sampler law has no rule): drift 0, covariance 1, strongly random."""
    law = lim.Law.from_sampler(lambda rng, shape: rng.exponential(size=shape) - 1.0, centred=True, reduced=True)
    rep = lim.check_germ(lim.additive(std=1.0, noise=law), at=0.0, n_samples=100_000, seed=4)
    assert rep.regime == "strongly random"
    assert abs(rep.covariance[-1, 0, 0] - 1.0) <= 0.05
    assert abs(rep.drift[-1, 0]) <= 1e-9                 # the linear control removes the noise exactly from E δ
    assert math.isfinite(rep.fourth[-1])
