"""G37: rounding. The real error of the bias quotient (against the same quadrature in extended precision, mpmath at
50 digits) is at most 4 × ``rounding`` for s from 1e-14 to 1e-9; a LimitWarning is emitted when the rounding
dominates, and not on regular cases at the default scales."""

import math
import warnings

import mpmath as mp
import numpy as np
import pytest

from errorcalculus import limits as lim

SCALES = 10.0 ** -np.arange(9.0, 14.01, 0.5)      # 1e-9 … 1e-14, ratio √10
FAR = 1000 * math.pi + 0.3


def additive_mp(x, z, s, m=None, sd=None):
    return x + mp.sqrt(s) * z


def mehler_mp(x, z, s, m=0, sd=1):
    return x + (-(s / 2) * (x - m) + mp.sqrt(s * (1 - s / 4)) * sd * z)


CASES = {
    "exp at 0.3, normal": (np.exp, mp.exp, 0.3, lambda: lim.additive(std=1.0), lim.Law.normal(), additive_mp),
    "exp at -2, normal": (np.exp, mp.exp, -2.0, lambda: lim.additive(std=1.0), lim.Law.normal(), additive_mp),
    "sin far, normal": (np.sin, mp.sin, FAR, lambda: lim.additive(std=1.0), lim.Law.normal(), additive_mp),
    "sin far, exponential": (np.sin, mp.sin, FAR, lambda: lim.additive(std=1.0, noise=lim.Law.exponential()),
                             lim.Law.exponential(), additive_mp),
    "sin far, Mehler": (np.sin, mp.sin, FAR, lambda: lim.mehler(), lim.Law.normal(), mehler_mp),
    "x - 1e6 at 1e6 + 0.3, exponential": (lambda t: t - 1e6, lambda t: t - 10**6, 1e6 + 0.3,
                                          lambda: lim.additive(std=1.0, noise=lim.Law.exponential()),
                                          lim.Law.exponential(), additive_mp),
}


@pytest.mark.parametrize("name", list(CASES))
def test_real_error_below_four_times_the_indicator(name):
    f, fm, x0, make, law, germ_mp = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lim.LimitWarning)
        r = lim.emergence(f, make(), at=x0, scales=SCALES)
    Z, W = law.nodes(20)
    mp.mp.dps = 50
    X = mp.mpf(x0)
    worst = 0.0
    for res in r.results:
        S = mp.mpf(res.scale)
        exact = mp.fsum(mp.mpf(float(w)) * (fm(germ_mp(X, mp.mpf(float(z)), S)) - fm(X))
                        for w, z in zip(W, Z[0])) / S
        err = abs(float(mp.mpf(res.bias_rate) - exact))
        assert err <= 4.0 * res.rounding, (name, res.scale, err, res.rounding)
        worst = max(worst, err / res.rounding)
    # the indicator is not vacuous: within a factor 1e5 of the real error at its worst (the libm decides how close:
    # sin far from 0 under the normal noise gave 1.1e-4 with glibc, where other libraries round less well)
    assert worst > 1e-5


def test_warning_when_the_rounding_floor_is_crossed():
    """Scales from 1e-4 to 1e-12: the coarse differences are resolved, the fine ones are below the rounding."""
    with pytest.warns(lim.LimitWarning, match="below the floor of double precision"):
        r = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3, scales=10.0 ** -np.arange(4.0, 13.0, 2.0))
    assert any(n.startswith("warning:") for n in r.notes)


def test_warning_when_every_scale_is_below_the_floor():
    """All the scales below the floor: the values agree within a large rounding (a false "constant"): warned."""
    with pytest.warns(lim.LimitWarning, match="not small"):
        r = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3, scales=SCALES)
    assert r.bias_order.reason == "constant"


@pytest.mark.parametrize("f, x0", [(np.exp, 0.3), (lambda t: t * t, 0.3), (lambda t: 2.0 * t + 1.0, 0.3),
                                    (np.sin, 0.0), (np.cos, 0.0)])
def test_no_warning_at_the_default_scales(f, x0):
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        r = lim.emergence(f, lim.additive(std=1.0), at=x0)
    assert not any(n.startswith("warning:") for n in r.notes)


def test_gamma_is_insensitive_to_rounding():
    """Γ keeps its digits at s = 1e-12, where A has lost most of them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lim.LimitWarning)
        r = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3, scales=[1e-10, 1e-11, 1e-12])
    assert abs(r.results[-1].second_moment_rate - math.exp(0.6)) <= 1e-9
