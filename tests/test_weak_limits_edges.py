"""Edge cases of weak_limits, finite_form, ou_semigroup and MehlerGauge: functions with a corner, high dimension, the
Gauss–Laguerre rule, rounding in the finite forms, pickling, functions that change their argument."""

import math
import pickle
import warnings

import numpy as np
import pytest

from errorcalculus import LimitWarning
from errorcalculus import limits as lim
from errorcalculus.errors import InputError


def no_warning(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error", LimitWarning)
        return fn()


# --- functions with a corner -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("germ", [lim.additive(std=1.0), lim.mehler()], ids=["additive", "mehler"])
def test_corner_under_quadrature_is_warned(germ):
    """|y| has a corner: when √s·max|z| falls below the spacing of the nodes of the law, the rule no longer sees it and
    the brackets fall to 0 faster than any order the germ allows (E[δ₀] = 0.39894 for the theoretical bias)."""
    with pytest.warns(LimitWarning, match="order"):
        lim.weak_limits(np.abs, np.ones_like, germ, law=lim.Law.normal())


def test_corner_by_sampling_is_right():
    w = lim.weak_limits(np.abs, np.ones_like, lim.additive(std=1.0), law=lim.Law.normal(), method="sampling",
                        n_samples=200_000, seed=1)
    assert abs(w.theoretical - 1.0 / math.sqrt(2.0 * math.pi)) <= 4.0 * w.errors["theoretical"]


def test_regular_case_is_not_warned_for_its_order():
    no_warning(lambda: lim.weak_limits(np.tanh, lambda t: t + t * t, lim.additive(std=1.0), law=lim.Law.normal()))
    no_warning(lambda: lim.weak_limits(np.sin, np.cos, lim.mehler(), law=lim.Law.normal()))


# --- high dimension ----------------------------------------------------------------------------------------------------
def tanh0(x):
    return np.tanh(x[0])


def first(x):
    return x[0]


def test_auto_samples_when_the_rule_cannot_be_checked():
    """In dimension 5 the default rule has 3 nodes per coordinate, which the check with half the nodes cannot test:
    "auto" samples instead (the quadrature gave −0.0638 ± 2e-10 for −0.1818)."""
    w = lim.weak_limits(tanh0, first, lim.additive(std=np.ones(5)), law=lim.Law.normal(dim=5), n_samples=20_000,
                        seed=1)
    assert w.method == "sampling"
    exact = lim.weak_limits(np.tanh, lambda t: t, lim.additive(std=1.0), law=lim.Law.normal()).theoretical
    assert abs(w.theoretical - exact) <= 4.0 * w.errors["theoretical"]


def test_unchecked_quadrature_is_warned():
    with pytest.warns(LimitWarning, match="not checked"):
        lim.weak_limits(tanh0, first, lim.additive(std=np.ones(5)), law=lim.Law.normal(dim=5), method="quadrature")


def test_finite_form_in_dimension_five():
    """f = cos(x₁ + … + x₅): ℰ_τ = (½(1 + e^{−10}) − ½(e^{−5(1−r)} + e^{−5(1+r)}))/τ, r = e^{−τ/2}. The rule of 3
    nodes cannot be checked: the sampling is used, and said."""
    tau = 0.1
    r = math.exp(-tau / 2)
    exact = (0.5 * (1 + math.exp(-10)) - 0.5 * (math.exp(-5 * (1 - r)) + math.exp(-5 * (1 + r)))) / tau
    with pytest.warns(LimitWarning, match="sampling"):
        v = lim.finite_form(lambda x: np.cos(np.sum(x, axis=0)), tau=tau, dim=5, n_samples=200_000, seed=2)
    assert abs(v - exact) <= 0.03 * exact


def test_finite_form_switch_to_sampling_is_said():
    with pytest.warns(LimitWarning, match="sampling"):
        v = lim.finite_form(lambda x: x * x, tau=0.5, nodes=400, n_samples=100_000, seed=3)
    exact = 2.0 * (1 - math.exp(-0.5)) / 0.5           # ℰ_τ[x²] = 2 ℰ_τ[h₂], x² = √2 h₂ + 1
    assert abs(v - exact) <= 0.05 * exact


# --- the Gauss–Laguerre rule ----------------------------------------------------------------------------------------
def test_exponential_law_of_x():
    """laggauss returns NaN weights from 190 nodes on: the law takes at most 150, and Law.nodes refuses a rule that is
    not finite."""
    w = no_warning(lambda: lim.weak_limits(lambda t: t * t, lambda t: t * t, lim.additive(std=1.0),
                                           law=lim.Law.exponential()))
    # ℰ[x², x²] = ½ E Γ[x²] = 2 E[X²] = 2 under X = u − 1
    assert abs(w.energy - 2.0) <= 1e-8
    with pytest.raises(InputError):
        lim.Law.exponential().nodes(200)


# --- rounding in the finite forms --------------------------------------------------------------------------------------
@pytest.mark.parametrize("tau, mean", [(1e-40, 0.0), (1e-24, 1e6), (1e-12, 1e6)])
def test_finite_form_rounding_is_warned(tau, mean):
    """f = x: ℰ_τ = (1 − e^{−τ/2})/τ ≈ 0.5; the increments are lost in x + increment, or rounded to a few digits."""
    with pytest.warns(LimitWarning, match="round|lost"):
        lim.finite_form(lambda x: x, tau=tau, mean=mean)


def test_finite_form_regular_and_constant_are_not_warned():
    v = no_warning(lambda: lim.finite_form(lambda x: x, tau=1e-6))
    assert abs(v - 0.5) <= 1e-6
    assert no_warning(lambda: lim.finite_form(lambda x: np.full_like(x, 3.0), tau=1e-6)) == 0.0
    no_warning(lambda: lim.finite_form(lambda x: x, tau=1e-6, mean=1e3))


# --- the result object ---------------------------------------------------------------------------------------------------
def test_weak_limits_pickles_and_is_read_only():
    w = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal(), method="sampling",
                        n_samples=1000, seed=1)
    w2 = pickle.loads(pickle.dumps(w))
    assert w2.theoretical == w.theoretical and np.array_equal(w2.table_values["energy"], w.table_values["energy"])
    for obj in (w, w2):
        for arr in (obj.scales, obj.table_values["energy"], obj.stderrs["theoretical"], obj.orders["energy"].local):
            with pytest.raises(ValueError):
                arr[0] = 5.0
    assert np.array_equal(w2.scales, w.scales)
    assert np.array_equal(w2.orders["energy"].local, w.orders["energy"].local, equal_nan=True)
    assert dict(w2.limit_stderrs) == dict(w.limit_stderrs)


def test_no_value_is_said_given_apart():
    # the limit kept at the smallest scale: the extrapolation is not exposed by WeakLimits, and no note says it is
    w = lim.weak_limits(lambda x: x, lambda x: x, lim.additive(std=1.0), law=lim.Law.normal(), method="sampling",
                        n_samples=1000, seed=1)
    assert any("the limit is the value at the smallest scale" in n for n in w.notes)
    assert not any("given apart" in n for n in w.notes)


def test_limit_stderrs():
    w = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal(), method="sampling",
                        n_samples=1000, seed=1)
    assert set(w.limit_stderrs) == set(w.errors)
    assert all(v > 0 for v in w.limit_stderrs.values())
    q = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal())
    assert dict(q.limit_stderrs) == {}


def test_function_that_changes_its_argument():
    def mutating(x):
        x *= 2.0
        return x * x / 4.0

    a = lim.weak_limits(mutating, mutating, lim.additive(std=1.0), law=lim.Law.normal())
    b = lim.weak_limits(lambda x: x * x, lambda x: x * x, lim.additive(std=1.0), law=lim.Law.normal())
    assert a.theoretical == b.theoretical and a.energy == b.energy


# --- ou_semigroup and MehlerGauge --------------------------------------------------------------------------------------
def test_ou_semigroup_default_nodes_in_dimension_four():
    """P_τ f for f = exp(Σ x_i/2): exp(Σ a r x_i + 4 a²(1 − r²)/2), a = ½."""
    tau = 0.3
    r = math.exp(-tau / 2)
    v = lim.ou_semigroup(lambda x: np.exp(np.sum(x, axis=0) / 2), tau=tau, at=[0.1, 0.2, 0.3, 0.4])
    assert abs(v - math.exp(0.5 * r * 1.0 + 4 * 0.25 * (1 - r * r) / 2)) <= 1e-10
    with pytest.raises(InputError):
        lim.ou_semigroup(np.sin, tau=tau, at=[[0.1, 0.2]])
    with pytest.raises(InputError):
        lim.ou_semigroup(np.sin, tau=tau, at=0.1, nodes=1)


def test_mehler_gauge_subnormal_and_equality():
    for bad in (lambda: lim.MehlerGauge.from_noise(5e-324), lambda: lim.MehlerGauge.from_scale(5e-324),
                lambda: lim.MehlerGauge.from_tau(5e-324)):
        with pytest.raises(InputError):
            bad()
    g = lim.MehlerGauge.from_tau(1.0)
    assert g.__eq__(3) is NotImplemented
