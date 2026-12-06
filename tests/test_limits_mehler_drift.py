"""The Mehler germ far from its mean: its drift s(x − m)/2 dominates its noise σ√s, the quotients expand in powers of
s·(x − m), and Γ and A can come out wrong with small indicators. emergence warns when, at the largest scale,
s·(x − m)²/σ² > 1 (any coordinate), and only then; the values are unchanged."""
import math
import warnings

import numpy as np
import pytest

from errorcalculus import LimitWarning
from errorcalculus import limits as lim


def _drift_warnings(func, germ, at, scales=None):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        r = lim.emergence(func, germ, at=at, scales=scales)
    msgs = [str(w.message) for w in wl if issubclass(w.category, LimitWarning)]
    return r, [m for m in msgs if "drift" in m]


def test_a_wrong_bias_far_from_the_mean_is_warned():
    # F(t) = atan(e^{0.519u + 0.272}) + (0.336u + 0.425)², u = t − 10⁸: A came out −2.54e7 ± 1.1e5 without any warning,
    # instead of −3.51e7
    c = 1e8

    def F(t):
        u = t - c
        return np.arctan(np.exp(0.519 * u + 0.272)) + (0.336 * u + 0.425) ** 2

    x = c + 0.972
    r, drift = _drift_warnings(F, lim.mehler(), x, scales=1e-2 / 10.0 ** np.arange(4))
    assert drift, "the drift of the Mehler germ must be warned"
    assert "s·(x − m)²/σ²" in drift[0]
    assert abs(r.bias - (-3.51e7)) > r.bias_error          # the value is still wrong: the warning says so


@pytest.mark.parametrize("gauge", ["quadratic", "time"])
def test_the_threshold_is_one_at_the_largest_scale(gauge):
    m, sd = 3.0, 0.5
    g = lim.mehler(mean=m, std=sd, gauge=gauge)
    # default scales: the largest is 1e-2, so the threshold is |x − m| = 10σ
    _, below = _drift_warnings(np.sin, g, m + 9.0 * sd)
    _, above = _drift_warnings(np.sin, g, m - 11.0 * sd)
    assert not below
    assert len(above) == 1


def test_an_ordinary_point_is_not_warned():
    _, drift = _drift_warnings(np.sin, lim.mehler(), 2.0)
    assert not drift


def test_smaller_scales_lift_the_warning():
    x = 100.0
    _, default = _drift_warnings(np.sin, lim.mehler(), x)
    _, small = _drift_warnings(np.sin, lim.mehler(), x, scales=0.5 / x ** 2 / 4.0 ** np.arange(4))
    assert default and not small


def test_the_coordinate_is_named_in_dimension_two():
    g = lim.mehler(dim=2, mean=[0.0, 1.0], std=[1.0, 2.0])
    _, drift = _drift_warnings(lambda X: np.sin(X[0]) + np.cos(X[1]), g, [0.5, 1.0 + 2.0 * 50.0])
    assert len(drift) == 1 and "coordinate 1" in drift[0]


def test_the_values_are_those_without_the_warning():
    g = lim.mehler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1 = lim.emergence(np.sin, g, at=300.0)
        r2 = lim.emergence(np.sin, lim.mehler(), at=300.0)
    for a, b in ((r1.gamma, r2.gamma), (r1.bias, r2.bias), (r1.gamma_error, r2.gamma_error),
                 (r1.bias_error, r2.bias_error)):
        assert a == b or (math.isnan(a) and math.isnan(b))
