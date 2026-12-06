"""Contracts of the first release of ``errorcalculus.limits``.

- check_germ under sampling: "negligible" means a drift limit not distinguished from 0 at 4 standard errors, said as
  such, with the drift limit and its decision radius in the report; the error of the Richardson step is estimated by a
  step at the order fitted on the scales without the smallest (the step at the order fitted on the last three values
  coincides with the last step by construction, so its gap is 0 whatever the values);
- emergence under quadrature: an extrapolation is rejected when its spread exceeds max(10³, 3 R*) times the
  first-order step at the smallest scale, R* the same ratio for a pure power t^(m−1) on the given scales (so that an
  exactly extrapolated remainder is never rejected, whatever the set of scales), with a message that does not claim
  that the expansion is invalid;
- the types of the refusals of a quadrature (InputError), ``keep_samples=False`` by default, ``method="quadrature"``
  for a germ without noise in check_germ, ``Emergence.limit_stderrs``, a warning for a rule that is not checked,
  ``finite_form(full_output=True)``, the check of ``ou_semigroup`` with half the nodes.
"""

import math
import pickle
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import InputError, LimitWarning
from errorcalculus import limits as lim
from errorcalculus.limits import _default_scales, _limit_of


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        return fn(*a, **k)


def _shift_bb(b, sigma=0.3):
    """δ = b s + σ s z, given as a black box (plain means)."""
    return lim.Germ.from_sampler(lambda rng, x, s: x + b * s + sigma * s * rng.standard_normal(x.shape))


def _det(f):
    return lim.Germ(lambda x, s: x + f(s) + 0.0 * x, noise=None)


# ======================================================================================================================
# check_germ: "negligible" under sampling, the drift limit and its decision radius
# ======================================================================================================================
def test_negligible_under_sampling_says_what_is_seen():
    """δ = 0.01 s + 0.3 s z, 10⁴ draws: the drift limit 0.01 is below 4 standard errors (0.012), hence "negligible";
    the report says that a drift below the radius is not excluded, and does not claim Γ = 0 and A = 0."""
    rep = lim.check_germ(_shift_bb(0.01), at=0.0, n_samples=10_000, seed=0)
    assert rep.regime == "negligible", (rep.regime, rep.notes)
    assert rep.drift_limit.shape == (1,) and rep.drift_limit_radius.shape == (1,)
    assert rep.drift_limit_radius[0] >= 0.01
    assert abs(rep.drift_limit[0] - 0.01) <= rep.drift_limit_radius[0]
    assert any("not excluded" in n for n in rep.notes), rep.notes
    assert not any("Γ = 0 and A = 0" in n for n in rep.notes), rep.notes
    assert not any("strongly random at that gauge" in n for n in rep.notes), rep.notes
    assert any("another gauge is not resolved" in n for n in rep.notes), rep.notes
    assert "drift limit" in rep.table()


def test_more_draws_resolve_the_drift():
    rep = lim.check_germ(_shift_bb(0.01), at=0.0, n_samples=40_000, seed=0)
    assert rep.regime == "weakly random", (rep.regime, rep.notes)
    assert abs(rep.drift_limit[0] - 0.01) <= rep.drift_limit_radius[0]


def test_a_centred_noise_of_order_s_is_negligible():
    rep = lim.check_germ(_shift_bb(0.0), at=0.0, n_samples=10_000, seed=0)
    assert rep.regime == "negligible", (rep.regime, rep.notes)
    assert abs(rep.drift_limit[0]) <= rep.drift_limit_radius[0]


def test_a_shift_with_a_noise_of_order_s_stays_weakly_random():
    rep = lim.check_germ(_shift_bb(1.0), at=0.3, n_samples=10_000, seed=0)
    assert rep.regime == "weakly random"
    assert abs(rep.drift_limit[0] - 1.0) <= rep.drift_limit_radius[0]


def _richardson_counterexample():
    """δ = s(a + s + 100 s²) with a chosen so that the Richardson step at the order fitted on the last three default
    scales gives exactly 0: the step and the step one scale earlier at that same order coincide by construction."""
    s = 1e-2 / 4.0 ** np.arange(4)
    u = s + 100 * s * s
    d = u[:-1] - u[1:]
    a = -(u[-1] - d[-1] / (d[-2] / d[-1] - 1))
    return a, _det(lambda sc: sc * (a + sc + 100 * sc * sc))


def test_the_richardson_residual_is_not_zero_by_construction():
    a, germ = _richardson_counterexample()
    assert a != 0.0
    rep = lim.check_germ(germ, at=0.0)
    assert rep.regime != "negligible", (rep.regime, rep.notes)
    assert rep.regime == "not resolved"
    assert rep.drift_limit_radius[0] >= abs(a)
    # on scales 256 times smaller the drift a is seen
    rep2 = lim.check_germ(germ, at=0.0, scales=1e-2 / 4.0 ** np.arange(4) / 256)
    assert rep2.regime == "weakly random", (rep2.regime, rep2.notes)


@pytest.mark.parametrize("p", [1.1, 1.5, 2.0])
def test_pure_powers_stay_negligible_with_a_tiny_radius(p):
    rep = lim.check_germ(_det(lambda s: s**p), at=0.4)
    assert rep.regime == "negligible", (rep.regime, rep.notes)
    assert abs(rep.drift_limit[0]) <= rep.drift_limit_radius[0] <= 1e-10      # the rounding of x + δ at x = 0.4
    assert any("Γ = 0 and A = 0" in n for n in rep.notes)


def test_a_small_nonzero_drift_limit_is_given():
    rep = lim.check_germ(_det(lambda s: 0.01 * s + s**1.5), at=0.4)
    assert rep.regime == "weakly random"
    assert abs(rep.drift_limit[0] - 0.01) <= rep.drift_limit_radius[0] <= 1e-10


def test_three_scales_do_not_check_the_step():
    """With three scales and a resolved order, the step at the order fitted without the smallest scale is not
    available: no "negligible"."""
    rep = lim.check_germ(_det(lambda s: s * s), at=0.4, scales=[1e-2, 2.5e-3, 6.25e-4])
    assert rep.regime == "not resolved", (rep.regime, rep.notes)
    assert math.isinf(rep.drift_limit_radius[0])


def test_drift_limit_fields_are_read_only_and_pickle():
    g = lim.additive(sharp=np.array([[1.0, 0.0], [0.5, 2.0]]), bias=[0.2, -0.1])
    rep = lim.check_germ(g, at=[0.1, 0.2])
    assert rep.drift_limit.shape == (2,) and rep.drift_limit_radius.shape == (2,)
    assert np.allclose(rep.drift_limit, [0.2, -0.1], atol=1e-12)
    assert not rep.drift_limit.flags.writeable and not rep.drift_limit_radius.flags.writeable
    back = pickle.loads(pickle.dumps(rep))
    assert np.array_equal(back.drift_limit, rep.drift_limit)
    assert not back.drift_limit_radius.flags.writeable


def test_check_germ_without_noise_is_a_degenerate_quadrature():
    rep = lim.check_germ(_det(lambda s: s * s), at=0.4)
    assert rep.method == "quadrature"
    assert any("one evaluation per scale" in n for n in rep.notes)


@pytest.mark.parametrize("seed", range(5))
def test_the_witness_above_the_threshold_order_agrees_under_both_methods(seed):
    """δ = 0.3 s^0.8 z: Var δ/s of order 0.6 > 0.5, negligible under quadrature and under sampling."""
    q = lim.check_germ(lim.Germ(lambda x, z, s: x + 0.3 * s**0.8 * z, noise=lim.Law.normal()), at=0.4)
    bb = lim.Germ.from_sampler(lambda rng, x, s: x + 0.3 * s**0.8 * rng.standard_normal(x.shape))
    r = lim.check_germ(bb, at=0.4, n_samples=10_000, seed=seed)
    assert q.regime == "negligible" and r.regime == "negligible", (q.regime, r.regime, r.notes)


# ======================================================================================================================
# emergence: the threshold of rejection is relative to the set of scales
# ======================================================================================================================
def _rejections(ws):
    return [str(w.message) for w in ws if issubclass(w.category, LimitWarning) and "rejected" in str(w.message)]


def test_an_exact_cubic_remainder_is_kept_on_scales_of_ratio_10():
    """F = t + 100 t⁴ at 0: Γ_s = 1 + 105·10⁴ s³, exactly extrapolated by the cubic through 4 scales of ratio 10."""
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        e = lim.emergence(lambda t: t + 100 * t**4, lim.additive(std=1.0), at=0.0, scales=1e-2 / 10.0 ** np.arange(4))
    assert not _rejections(ws), _rejections(ws)
    assert e.gamma == e.gamma_extrapolated
    assert abs(e.gamma - 1.0) < 1e-12


def test_an_exact_cubic_remainder_of_the_bias_is_kept():
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        e = lim.emergence(lambda t: 0.5 * t * t + 1e3 * t**8, lim.additive(std=1.0), at=0.0,
                          scales=1e-2 / 10.0 ** np.arange(4))
    assert not _rejections(ws), _rejections(ws)
    assert e.bias == e.bias_extrapolated
    assert abs(e.bias - 0.5) < 1e-12


def _limit_on(vals, s, expansion):
    notes, warn, kept = [], [], {}
    ext, value, err = _limit_of("Γ", np.asarray(vals, dtype=float), np.zeros(len(s)), 0.0, None, s, expansion, notes,
                                kept, warn=warn)
    return ext, value, err, warn


def test_the_default_scales_in_sqrt_keep_an_exact_remainder_of_degree_5():
    s = _default_scales("sqrt")
    t = np.sqrt(s)
    ext, value, _, warn = _limit_on(2.0 + t**5, s, "sqrt")
    assert not warn, warn
    assert value == ext and abs(value - 2.0) < 1e-14
    ext, value, _, warn = _limit_on(2.0 + 1e3 * t**6, s, "sqrt")
    assert warn and "rejected" in warn[0]
    assert value == 2.0 + 1e3 * t[-1] ** 6


def test_the_default_scales_in_s_are_unchanged():
    """R* = 195 on 4 scales of ratio 4 in s: the threshold stays 10³ (3 R* = 585)."""
    s = _default_scales("scale")
    _, _, _, warn = _limit_on(s**3, s, "scale")
    assert not warn
    _, value, _, warn = _limit_on(s**4, s, "scale")
    assert warn and value == s[-1] ** 4


def test_a_large_quintic_term_is_rejected_and_the_value_kept_is_close():
    with pytest.warns(LimitWarning, match="rejected"):
        e = lim.emergence(lambda t: t + 1e5 * t**5, lim.additive(std=1.0), at=0.0)
    assert e.gamma == e.gamma_finest
    assert e.gamma > 0.0 and abs(e.gamma - 1.0) < 0.1


def test_a_rejection_by_cancellation_is_warned_and_covered():
    """δ = s(s³ − cs), c = 21 h², h the smallest default scale: the bias quotient s³ − cs takes the same value at the
    last two scales, so the step at the smallest scale is 0 and the exact cubic extrapolation is rejected; the warning
    does not claim that the expansion is invalid, and the indicator covers the extrapolation."""
    h = 0.01 / 64
    c = 21 * h * h
    germ = lim.Germ(lambda x, s: x + s * (s**3 - c * s), noise=None, expansion="scale")
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        e = lim.emergence(lambda t: t, germ, at=0.0)
    rej = _rejections(ws)
    assert rej, [str(w.message) for w in ws]
    msg = rej[0]
    assert "does not prove" in msg and "smaller scales" in msg
    assert "do not follow the declared expansion" not in msg
    assert abs(e.bias_extrapolated - e.bias) <= e.bias_error


def test_the_message_of_a_rejection_names_the_degree():
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        lim.emergence(lambda t: t**5, lim.additive(std=1.0), at=0.0)
    rej = _rejections(ws)
    assert rej and "beyond degree 3" in rej[0] and "empirical" in rej[0]


# ======================================================================================================================
# M7: a quadrature refused by a valid object is an InputError
# ======================================================================================================================
def _gc(rng, x, s):
    n = int(round(1.0 / s))
    return rng.binomial(n, x) / n


def test_refusals_of_a_quadrature_are_input_errors():
    law = lim.Law.from_sampler(lambda rng, shape: rng.standard_normal(shape), centred=True, symmetric=True,
                               reduced=True)
    with pytest.raises(InputError, match="quadrature"):
        law.nodes(4)
    with pytest.raises(InputError, match="quadrature"):
        lim.emergence(np.exp, lim.Germ.from_sampler(_gc), at=0.3, method="quadrature")
    with pytest.raises(InputError, match="quadrature"):
        lim.emergence(np.exp, lim.additive(std=1.0, noise=law), at=0.3, method="quadrature")
    with pytest.raises(InputError, match="quadrature"):
        lim.weak_limits(np.sin, np.cos, lim.Germ.from_sampler(_gc), law=lim.Law.uniform(low=0.0, high=1.0),
                        method="quadrature")
    assert "InputError" in ec.GermError.__doc__


# ======================================================================================================================
# M8
# ======================================================================================================================
def test_emergence_does_not_keep_the_samples_by_default():
    q = lim.emergence(np.sin, lim.additive(std=1.0), at=0.2)
    s = lim.emergence(np.sin, lim.additive(std=1.0), at=0.2, method="sampling", n_samples=400, seed=0)
    for r in q.results + s.results:
        assert r.samples is None and r.weights is None and r.plus is None and r.minus is None and r.noise is None
    k = lim.emergence(np.sin, lim.additive(std=1.0), at=0.2, method="sampling", n_samples=400, seed=0,
                      keep_samples=True)
    assert k.results[0].plus.shape == (200,)
    assert (k.gamma, k.bias, k.gamma_error, k.bias_error) == (s.gamma, s.bias, s.gamma_error, s.bias_error)


def test_limit_stderrs():
    q = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3)
    assert dict(q.limit_stderrs) == {}
    s = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3, method="sampling", n_samples=400, seed=0)
    assert set(s.limit_stderrs) == {"gamma", "bias"}
    assert all(v > 0.0 for v in s.limit_stderrs.values())
    with pytest.raises(TypeError):
        s.limit_stderrs["gamma"] = 0.0
    a = s.against(gamma=math.exp(0.6), bias=0.5 * math.exp(0.3))
    assert a["gamma_z"] == pytest.approx(a["gamma_gap"] / s.limit_stderrs["gamma"], rel=1e-15)
    assert a["bias_z"] == pytest.approx(a["bias_gap"] / s.limit_stderrs["bias"], rel=1e-15)
    back = pickle.loads(pickle.dumps(s))
    assert dict(back.limit_stderrs) == dict(s.limit_stderrs)


@pytest.mark.parametrize("nodes", [2, 3])
def test_a_rule_that_is_not_checked_is_warned_in_emergence(nodes):
    with pytest.warns(LimitWarning, match="not checked"):
        e = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3, nodes=nodes)
    assert any("not checked" in n for n in e.notes)


def test_exact_rules_and_germs_without_noise_are_not_warned():
    with warnings.catch_warnings():
        warnings.simplefilter("error", LimitWarning)
        lim.emergence(np.exp, lim.additive(std=1.0, noise=lim.Law.signs()), at=0.3)
        lim.emergence(np.exp, _det(lambda s: s), at=0.3)


def test_finite_form_full_output():
    f = lambda t: t * t                    # noqa: E731
    v = lim.finite_form(f, tau=0.3)
    r = lim.finite_form(f, tau=0.3, full_output=True)
    assert isinstance(v, float) and isinstance(r, lim.FiniteFormResult)
    assert r.value == v and r.method == "quadrature" and r.stderr is None
    assert r.quadrature_error is not None and r.quadrature_error >= 0.0 and r.rounding >= 0.0
    vs = lim.finite_form(f, tau=0.3, method="sampling", n_samples=10_000, seed=0)
    rs = lim.finite_form(f, tau=0.3, method="sampling", n_samples=10_000, seed=0, full_output=True)
    assert rs.value == vs and rs.method == "sampling" and rs.stderr > 0.0 and rs.quadrature_error is None
    with pytest.raises(AttributeError):
        rs.value = 0.0                      # frozen
    assert pickle.loads(pickle.dumps(rs)) == rs
    assert lim.FiniteFormResult is ec.limits.FiniteFormResult
    with pytest.raises(InputError, match="full_output"):
        lim.finite_form(f, tau=0.3, full_output=1)


def test_finite_form_unchecked_rule_has_no_quadrature_error():
    with pytest.warns(LimitWarning, match="not checked"):
        r = lim.finite_form(lambda t: t * t, tau=0.3, nodes=3, method="quadrature", full_output=True)
    assert r.quadrature_error is None and r.notes


def test_ou_semigroup_checks_its_rule():
    f = lambda t: t**4                      # noqa: E731
    exact = 3.0 * (1.0 - math.exp(-1.0)) ** 2
    with pytest.warns(LimitWarning, match="not checked"):
        lim.ou_semigroup(f, tau=1.0, at=0.0, nodes=2)
    with pytest.warns(LimitWarning, match="differ"):
        v4 = lim.ou_semigroup(f, tau=1.0, at=0.0, nodes=4)
    assert abs(v4 - exact) <= 1e-14 * exact
    with warnings.catch_warnings():
        warnings.simplefilter("error", LimitWarning)
        v = lim.ou_semigroup(f, tau=1.0, at=0.0)
        assert abs(v - exact) <= 1e-13 * exact
        lim.ou_semigroup(f, tau=1.0, at=0.0, nodes=40)
