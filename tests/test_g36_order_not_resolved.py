"""G36: an order that the data do not resolve is returned as None, with its reason: below rounding, noise, sign
change, constant sequence. And fit_order on exact power laws (constructed cases)."""

import math

import numpy as np
import pytest

from errorcalculus import InputError
from errorcalculus import limits as lim

S = 1e-2 / 4.0 ** np.arange(5)


@pytest.mark.parametrize("p", [0.5, 1.0, 1.5, 2.0])
def test_exact_power_law_by_differences(p):
    v = 0.7 * S**p
    o = lim.fit_order(S, v)
    assert o.resolved and o.reason == ""
    assert o.order == pytest.approx(p, abs=1e-9)
    assert np.allclose(o.local, p, rtol=0, atol=1e-9) and o.local.shape == (S.size - 2,)
    assert o.order_stderr is None


@pytest.mark.parametrize("p", [0.5, 1.0, 2.0])
def test_exact_power_law_to_a_limit(p):
    s = np.array([1e-1, 3e-2, 1e-3, 2e-4])        # need not be geometric with a limit
    v = -1.0 - 2.0 * s**p
    o = lim.fit_order(s, v, limit=-1.0)
    assert o.resolved and o.order == pytest.approx(p, abs=1e-6)   # v − limit loses ≈ 1e-9 to the rounding of v
    assert o.local.shape == (s.size - 1,) and np.allclose(o.local, p, rtol=0, atol=1e-6)


def test_order_is_that_of_the_last_resolved_pair():
    """v = c₁ s + c₂ s²: the local order goes from about 1.5 to 1; the order is the last one (closest to the limit)."""
    v = 1.0 + 0.01 * S + 5.0 * S**2
    o = lim.fit_order(S, v)
    assert o.local[0] > o.local[-1] and o.order == o.local[-1]
    assert abs(o.order - 1.0) < abs(o.local[0] - 1.0)


def test_below_rounding():
    """The differences at the finest scales are below the rounding: they are dropped; if no pair is left, the order is
    None, "below rounding"."""
    v = 1.0 + S
    rnd = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    o = lim.fit_order(S, v, rounding=rnd)
    assert not o.resolved and o.order is None and o.reason == "below rounding"
    assert np.all(np.isnan(o.local))
    # with one more resolved difference at the coarse end, the order comes from that pair
    o = lim.fit_order(S, v, rounding=[0.0, 0.0, 0.0, 1.0, 1.0])
    assert o.resolved and o.order == pytest.approx(1.0, abs=1e-9)
    assert np.isnan(o.local[-1]) and not np.isnan(o.local[0])


def test_noise():
    """Differences below 4 standard errors (from the covariance of the values): "noise"."""
    v = 2.0 + S
    C = np.eye(S.size) * 1e-2
    o = lim.fit_order(S, v, covariance=C)
    assert not o.resolved and o.reason == "noise"


def test_sign_change():
    """An oscillating sequence (a graduation, a quadrature at its limit): "sign change", never a number."""
    v = np.array([1.0, 2.0, 1.5, 1.8, 1.6])
    o = lim.fit_order(S, v)
    assert not o.resolved and o.reason == "sign change" and o.order is None
    o = lim.fit_order(S, 1.0 + np.array([1, -1, 1, -1, 1]) * S, limit=1.0)
    assert not o.resolved and o.reason == "sign change"


def test_constant():
    """Every difference below the rounding: "constant" (exact at every scale)."""
    v = np.full(S.size, 0.25) + np.array([0, 1, -1, 0, 1]) * 1e-17
    o = lim.fit_order(S, v, rounding=1e-16)
    assert not o.resolved and o.reason == "constant"
    o = lim.fit_order(S, np.full(S.size, 0.25))
    assert o.reason == "constant"
    o = lim.fit_order(S, np.full(S.size, 0.25), limit=0.25)
    assert o.reason == "constant"


def test_emergence_reports_constant_and_none():
    """A quadratic F under a symmetric germ: A is exact at every scale, its order is None, "constant"."""
    r = lim.emergence(lambda t: 3.0 * t * t - t, lim.additive(std=0.5), at=1.5)
    assert r.bias_order.order is None and r.bias_order.reason == "constant"
    assert r.bias == pytest.approx(0.75, abs=1e-12)
    assert any("agree at every scale" in n for n in r.notes)


def test_order_stderr_by_the_delta_method():
    """order_stderr = √(gᵀ C g), g the gradient of the order with respect to the values, checked by differences."""
    v = 1.0 + 0.3 * S
    rng = np.random.default_rng(3)
    M = rng.standard_normal((S.size, S.size)) * 1e-8
    C = M @ M.T
    o = lim.fit_order(S, v, covariance=C)
    i = int(np.flatnonzero(np.isfinite(o.local))[-1])

    def order_of(vals):
        d = vals[:-1] - vals[1:]
        return math.log(d[i] / d[i + 1]) / math.log(S[0] / S[1])

    h = 1e-9
    g = np.array([(order_of(v + h * e) - order_of(v - h * e)) / (2 * h) for e in np.eye(S.size)])
    assert o.order_stderr == pytest.approx(math.sqrt(g @ C @ g), rel=1e-5)
    o = lim.fit_order(S, v, covariance=C, limit=1.0)
    assert o.order_stderr is not None and o.order_stderr > 0.0


def test_arguments():
    with pytest.raises(InputError, match="geometric"):
        lim.fit_order([1.0, 0.5, 0.1], [1.0, 2.0, 3.0])
    with pytest.raises(InputError, match="at least 3"):
        lim.fit_order([1.0, 0.5], [1.0, 2.0])
    with pytest.raises(InputError, match="decreasing"):
        lim.fit_order([0.1, 0.2, 0.4], [1.0, 2.0, 3.0])
    with pytest.raises(InputError, match="one entry per scale"):
        lim.fit_order(S, [1.0, 2.0])
    with pytest.raises(InputError, match="finite"):
        lim.fit_order(S, [1.0, 2.0, np.nan, 1.0, 1.0])
    with pytest.raises(InputError, match="limit"):
        lim.fit_order(S, 1.0 + S, limit=True)
    with pytest.raises(InputError, match="rounding"):
        lim.fit_order(S, 1.0 + S, rounding=-1.0)
    with pytest.raises(InputError, match="covariance"):
        lim.fit_order(S, 1.0 + S, covariance=np.eye(3))
