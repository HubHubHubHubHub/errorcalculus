"""The rounding warnings of emergence (quadrature): what they say, and when they keep silent.

(a) floor crossed: the last difference between scales is not resolved against the rounding of fit_order (2u·|value|
    included), while an earlier one is; (b) a "constant" A whose propagated rounding is not small beside the natural
    size N of A, N = max(|A|, the smallest of the defined references |Γ|/|F(x)|, |Γ|/R_x (not when Γ is negligible:
    F′(x) = 0) and max|F(x̃) − F(x)|/s at the largest scale), never infinite;
    a function constant on the perturbed points (every F(x̃) − F(x) exactly 0) is not warned: a note says so, and the
    indicators keep the rounding of F; the warnings do not depend on the unit of x.
"""

import math
import warnings

import numpy as np
import pytest

from errorcalculus import LimitWarning
from errorcalculus import limits as lim


def _run(f, germ, x, scales=None):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = lim.emergence(f, germ, at=x, scales=scales)
    return r, [str(w.message) for w in rec if issubclass(w.category, LimitWarning)]


def test_constant_function_is_not_warned():
    r, msgs = _run(lambda t: 7.0 + 0.0 * t, lim.additive(std=1.0), 0.3)
    assert msgs == []
    assert r.gamma == 0.0 and r.bias == 0.0
    assert any("F(x̃) = F(x)" in n for n in r.notes)


def test_null_germ_is_not_warned():
    r, msgs = _run(lambda t: t - 1e16, lim.additive(std=0.0), 1e16)
    assert msgs == [] and r.gamma == 0.0 and r.bias == 0.0


def test_variation_below_the_spacing_of_f_keeps_an_honest_indicator():
    """F = 10²⁰ + t: every F(x̃) rounds to F(x), and Γ = 0 is returned; the indicator of Γ keeps the rounding of F
    (it was 0, as if Γ = 0 were exact; the true Γ is 1)."""
    r, _ = _run(lambda t: 1e20 + t, lim.additive(std=1.0), 0.3)
    assert r.gamma == 0.0
    assert abs(r.gamma - 1.0) <= r.gamma_error
    assert abs(r.bias - 0.0) <= r.bias_error


@pytest.mark.parametrize("c", [1.0, 2.0 ** 20, 2.0 ** -20, 2.0 ** 40])
def test_warnings_do_not_depend_on_the_unit_of_x(c):
    """F_c(t) = t/c − 1 at x = c, std = c: the same numbers bit for bit for every power of two c, and the same
    warnings (the reference √Γ/|x| depended on c)."""
    r1, m1 = _run(lambda t: t - 1.0, lim.additive(std=1.0), 1.0)
    rc, mc = _run(lambda t, c=c: t / c - 1.0, lim.additive(std=c), c)
    assert (rc.gamma, rc.bias, rc.gamma_error, rc.bias_error) == (r1.gamma, r1.bias, r1.gamma_error, r1.bias_error)
    assert mc == m1


@pytest.mark.parametrize("f, x", [(np.sin, 0.0), (lambda t: t * t, 0.3), (np.exp, 0.3), (np.cos, 0.0),
                                  (lambda t: t, 0.0), (np.tanh, 0.0), (lambda t: t ** 3, 0.0),
                                  (lambda t: (t - 0.3) ** 3, 0.3), (lambda t: (t - 0.3) ** 2, 0.3)])
def test_regular_cases_at_the_default_scales_are_silent(f, x):
    _, msgs = _run(f, lim.additive(std=1.0), x)
    assert msgs == []


def test_all_scales_below_the_floor_still_warned():
    """exp(t) − exp(0.3) at 0.3, s from 1e-12 to 1e-14: F(x) = 0, A = 0.66 instead of 0.675: warned."""
    _, msgs = _run(lambda t: np.exp(t) - math.exp(0.3), lim.additive(std=1.0), 0.3, [1e-12, 1e-13, 1e-14])
    assert any("not small" in m for m in msgs)


def test_tiny_scales_at_the_origin_keep_an_honest_indicator():
    """F = t + t² at 0, s = 1e-34/4^k: t² is lost beside t, A = 0 is returned (true 1); no reference makes the warning
    certain, but the indicator covers the error."""
    r, _ = _run(lambda t: t + t * t, lim.additive(std=1.0), 0.0, 1e-34 / 4.0 ** np.arange(4))
    assert abs(r.bias - 1.0) <= r.bias_error


def test_floor_threshold_is_that_of_fit_order():
    """The floor warning reads the differences against the rounding of fit_order, 2u·|value| included: the order of A
    reported as 'below rounding' and the warning agree."""
    r, msgs = _run(np.exp, lim.additive(std=1.0), 0.3, 10.0 ** -np.arange(4.0, 13.0, 2.0))
    assert any("below the floor of double precision" in m for m in msgs)
    from errorcalculus.limits import _U
    vals = np.array([x.bias_rate for x in r.results])
    rnd = np.array([x.rounding for x in r.results]) + 2.0 * _U * np.abs(vals)
    d = np.abs(vals[:-1] - vals[1:])
    assert d[-1] <= 4.0 * (rnd[-2] + rnd[-1]) and d[0] > 4.0 * (rnd[0] + rnd[1])
