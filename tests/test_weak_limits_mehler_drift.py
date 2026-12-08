"""weak_limits under a germ of mehler whose law of X puts mass far from the mean of the germ: at a point y of the law
the germ moves by −s(y − m)/2 before it adds its noise σ√s, the averaged brackets expand in powers of s·(y − m), and
the biases and the energy can come out wrong with small indicators. weak_limits warns when, at the largest scale,
s·E[(X − m)²]/σ² > 1 on a coordinate (the threshold of emergence; the same number for a law of one point), and only
then; the values are unchanged."""
import math
import warnings

import numpy as np
import pytest

from errorcalculus import LimitWarning
from errorcalculus import limits as lim

NAMES = ("theoretical", "practical", "symmetric", "singular", "energy")


def _run(phi, chi, germ, law, **kw):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        r = lim.weak_limits(phi, chi, germ, law=law, **kw)
    msgs = [str(w.message) for w in wl if issubclass(w.category, LimitWarning)]
    return r, [m for m in msgs if m.startswith("Mehler germ")], msgs


def _emergence_drift(func, germ, at, scales=None):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        lim.emergence(func, germ, at=at, scales=scales)
    return [str(w.message) for w in wl if issubclass(w.category, LimitWarning) and "drift" in str(w.message)]


@pytest.mark.parametrize("method", ["quadrature", "sampling"])
@pytest.mark.parametrize("gauge", ["quadratic", "time"])
def test_a_law_far_from_the_mean_is_warned(method, gauge):
    kw = {"n_samples": 4000, "seed": 3} if method == "sampling" else {}
    r, drift, _ = _run(np.sin, np.cos, lim.mehler(gauge=gauge), lim.Law.normal(mean=50.0), method=method, **kw)
    assert len(drift) == 1
    assert "s·E[(X − m)²]/σ²" in drift[0] and "25" in drift[0]
    assert r.method == method
    assert any(n.startswith("warning: Mehler germ") for n in r.notes)


@pytest.mark.parametrize("mean", [0.0, 5.0])
def test_a_law_near_the_mean_is_not_warned(mean):
    # q = 0.01·(mean² + 1): 0.01 and 0.26
    _, drift, _ = _run(np.sin, np.cos, lim.mehler(), lim.Law.normal(mean=mean))
    assert not drift


def test_a_bimodal_law_centred_on_the_mean_is_warned():
    # the mean of the law is m: a check on the mean alone would not see it; the second moment does (q = 100)
    _, drift, _ = _run(np.sin, np.cos, lim.mehler(), lim.Law.discrete([-100.0, 100.0], weights=[0.5, 0.5]))
    assert len(drift) == 1 and "100" in drift[0]


def test_a_wide_law_centred_on_the_mean_is_warned():
    # N(0, 20²): q = 4; a precaution (no failure was measured for a wide normal law centred on m)
    _, drift, _ = _run(np.sin, np.cos, lim.mehler(), lim.Law.normal(std=20.0))
    assert len(drift) == 1


def test_a_law_given_by_a_sampler_is_estimated_on_the_draws():
    def sampler(rng, shape):
        return rng.choice([-100.0, 100.0], size=shape) + 0.1 * rng.standard_normal(shape)

    law = lim.Law.from_sampler(sampler)
    _, drift, _ = _run(np.sin, np.cos, lim.mehler(), law, n_samples=20000, seed=5)
    assert len(drift) == 1 and "estimated on the draws" in drift[0]


@pytest.mark.parametrize("x, mean, std", [(10.0, 0.0, 1.0), (7.7, 0.7, 0.7), (10.5, 0.0, 1.0), (9.5, 0.0, 1.0),
                                          (-12.0, 1.0, 1.3)])
def test_a_law_of_one_point_gets_the_decision_of_emergence(x, mean, std):
    # the same number as the drift check of emergence, to the bit, including at the threshold (x = m + 10σ: q = 1)
    g = lim.mehler(mean=mean, std=std)
    _, drift, _ = _run(np.sin, np.cos, g, lim.Law.discrete([x], weights=[1.0]))
    assert bool(drift) == bool(_emergence_drift(np.sin, lim.mehler(mean=mean, std=std), x))


def test_the_threshold_is_strict():
    # dyadic scales and point: q = 1/4·2² = 1 exactly is not warned; the next float above is
    scales = 0.25 / 4.0 ** np.arange(4)
    one = lim.Law.discrete([2.0], weights=[1.0])
    above = lim.Law.discrete([math.nextafter(2.0, 3.0)], weights=[1.0])
    below = lim.Law.discrete([math.nextafter(2.0, 1.0)], weights=[1.0])
    assert not _run(np.sin, np.cos, lim.mehler(), one, scales=scales)[1]
    assert not _run(np.sin, np.cos, lim.mehler(), below, scales=scales)[1]
    warned = _run(np.sin, np.cos, lim.mehler(), above, scales=scales)[1]
    assert len(warned) == 1
    assert "= 1 >" not in warned[0]          # enough digits: never "1 > 1"


def test_the_coordinate_is_named_in_dimension_two():
    g = lim.mehler(dim=2, mean=[0.0, 1.0], std=[1.0, 2.0])
    law = lim.Law.normal(dim=2, mean=[0.0, 101.0], std=[1.0, 2.0])
    _, drift, _ = _run(lambda X: np.sin(X[0]) + np.cos(0.5 * X[1]), lambda X: np.cos(X[0]) * np.sin(0.5 * X[1]),
                       g, law)
    assert len(drift) == 1
    assert "coordinate 1" in drift[0] and "coordinate 0" not in drift[0]


@pytest.mark.parametrize("unit", [2.0 ** -600, 1.0, 2.0 ** 600])
def test_the_check_does_not_depend_on_the_unit(unit):
    # computed on (X − m)/σ: s·Σ W·(X − m)²/σ² would be 0/0 or inf/inf, NaN, and the warning lost
    g = lim.mehler(std=unit)
    law = lim.Law.normal(mean=50.0 * unit, std=unit)
    with np.errstate(all="raise"):
        _, drift, _ = _run(lambda x: x / unit, lambda x: x / unit, g, law)
    assert len(drift) == 1 and "25" in drift[0]


def test_other_germs_are_never_warned():
    law = lim.Law.normal(mean=50.0)
    ref = lim.mehler()

    def perturb(x, z, s):
        return ref._perturb_and_increment(np.asarray(x, dtype=float), z, s)[0]

    by_hand = lim.Germ(perturb, noise=lim.Law.normal(), expansion="scale")
    for g in (lim.additive(std=1.0), by_hand):
        assert not _run(np.sin, np.cos, g, law)[1]


def test_the_values_are_those_without_the_check():
    # the same germ with the check switched off: every number identical, every other warning identical
    law = lim.Law.normal(mean=40.0, std=3.0)
    for method, kw in (("quadrature", {}), ("sampling", {"n_samples": 4000, "seed": 11})):
        r1, drift, msgs1 = _run(np.sin, lambda x: np.cos(0.3 * x), lim.mehler(), law, method=method, **kw)
        g = lim.mehler()
        g._mehler = None
        r2, none, msgs2 = _run(np.sin, lambda x: np.cos(0.3 * x), g, law, method=method, **kw)
        assert drift and not none
        assert [m for m in msgs1 if not m.startswith("Mehler germ")] == msgs2
        for n in NAMES:
            a, b = getattr(r1, n), getattr(r2, n)
            assert a == b or (math.isnan(a) and math.isnan(b))
            assert r1.errors[n] == r2.errors[n]
            assert np.array_equal(r1.table_values[n], r2.table_values[n])


def test_finite_form_is_never_warned():
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        lim.finite_form(np.sin, tau=0.5, mean=50.0, std=1.0)
    assert not [w for w in wl if str(w.message).startswith("Mehler germ")]


def test_the_warning_points_at_the_caller():
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        lim.weak_limits(np.sin, np.cos, lim.mehler(), law=lim.Law.normal(mean=50.0))
        lim.emergence(np.sin, lim.mehler(), at=50.0)
    ours = [w for w in wl if issubclass(w.category, LimitWarning)]
    assert ours and all(w.filename == __file__ for w in ours)
