"""Regressions from the blind review of the second layer (limits), December 2026: check_germ (a small non-zero
drift limit, every coordinate of the drift, a non-local germ, lost increments), the indicator of a slow order without
a declared expansion, an absurd extrapolation under quadrature, a reused SeedSequence, the label of the table, the
witness of the second sequence of scales, read-only results, messages, Law.discrete."""

import pickle
import warnings

import numpy as np
import pytest

import errorcalculus.limits as L
from errorcalculus import InputError, LimitWarning
from errorcalculus import limits as lim


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        return fn(*a, **k)


# --- check_germ: a drift with a small non-zero limit is not negligible ----------------------------------------------
@pytest.mark.parametrize("perturb", [lambda x, s: x + 0.01 * s + s ** 1.5 + 0.0 * x,
                                     lambda x, s: x + 0.01 * s + 100.0 * s * s + 0.0 * x])
def test_drift_with_a_small_nonzero_limit_is_weakly_random(perturb):
    rep = lim.check_germ(lim.Germ(perturb, noise=None), at=0.4)
    assert rep.regime == "weakly random", (rep.regime, rep.notes)


def test_drift_with_a_small_nonzero_limit_and_a_noise_of_order_s():
    germ = lim.Germ(lambda x, z, s: x + 0.01 * s + s ** 1.5 + 0.3 * s * z, noise=lim.Law.normal())
    assert lim.check_germ(germ, at=0.4).regime == "weakly random"


@pytest.mark.parametrize("perturb", [lambda x, s: x + s * s + 0.0 * x, lambda x, s: x + s ** 1.5 + 0.0 * x,
                                     lambda x, s: x + s ** 1.1 + 0.0 * x])
def test_a_drift_that_goes_to_zero_stays_negligible(perturb):
    rep = lim.check_germ(lim.Germ(perturb, noise=None), at=0.4)
    assert rep.regime == "negligible", (rep.regime, rep.notes)


# --- check_germ: every coordinate of the drift must converge --------------------------------------------------------
def _two_coordinates(c1):
    def perturb(x, z, s):
        out = np.array(x, dtype=float)
        out[0] = out[0] + 10.0 * s + np.sqrt(s) * z[0]
        out[1] = out[1] + c1(s) + np.sqrt(s) * z[1]
        return out
    return lim.Germ(perturb, noise=lim.Law.normal(dim=2), dim=2)


def test_every_coordinate_of_the_drift_must_converge():
    rep = lim.check_germ(_two_coordinates(lambda s: 0.001 * np.sqrt(s)), at=[0.1, 0.2])   # E[δ₁]/s = 0.001/√s
    assert rep.regime == "not resolved", (rep.regime, rep.drift[:, 1])
    assert any("(T1)" in n and "coordinate 1" in n for n in rep.notes)
    assert len(rep.drift_orders) == 2 and not rep.drift_orders[1].resolved or rep.drift_orders[1].order < 0.0


def test_every_coordinate_converging_gives_a_regime():
    rep = lim.check_germ(_two_coordinates(lambda s: 0.5 * s), at=[0.1, 0.2])
    assert rep.regime == "strongly random"
    assert len(rep.drift_orders) == 2


# --- check_germ: a non-local germ gets no regime --------------------------------------------------------------------
def test_a_non_local_germ_gets_no_regime():
    """A jump of size 1 with probability s: E|δ|⁴/s = 1 does not go to 0, not an error germ."""
    germ = lim.Germ.from_sampler(lambda rng, x, s: x + (rng.random(x.shape) < s).astype(float))
    rep = lim.check_germ(germ, at=0.0, n_samples=200_000, seed=1)
    assert rep.regime == "not resolved", (rep.regime, rep.notes)
    assert any("(T3)" in n for n in rep.notes)


# --- check_germ: lost increments ------------------------------------------------------------------------------------
def test_check_germ_warns_lost_increments():
    with pytest.warns(LimitWarning, match="lost"):
        rep = lim.check_germ(lim.additive(std=1.0), at=1e16)
    assert rep.regime == "not resolved"


def test_check_germ_warns_a_lost_shift():
    with pytest.warns(LimitWarning, match="lost"):
        rep = lim.check_germ(lim.additive(std=0.0, bias=1e-14), at=0.4)
    assert rep.regime == "not resolved"


def test_no_lost_warning_for_ordinary_points():
    with warnings.catch_warnings():
        warnings.simplefilter("error", LimitWarning)
        assert lim.check_germ(lim.additive(std=1.0), at=1e3).regime == "strongly random"


# --- emergence: the indicator of a slow order, without a declared expansion -----------------------------------------
@pytest.mark.parametrize("p", [1.25, 1.1])
def test_indicator_without_expansion_covers_a_slow_order(p):
    """E[Δ]/s = 1 + s^(p − 1) for F = t: the indicator covers the error of the value at the smallest scale."""
    e = lim.emergence(lambda t: t, lim.Germ(lambda x, s: x + s + s ** p, noise=None), at=0.4)
    assert abs(e.bias - 1.0) <= e.bias_error, (e.bias - 1.0, e.bias_error)
    assert any("slow" in n for n in e.notes)


def test_indicator_without_expansion_unchanged_at_order_one():
    """At an observed order ≥ 0.5 the indicator is the last difference, as before (plus the gap to the second
    sequence): the same number, to the bit."""
    e = lim.emergence(lambda t: t, lim.Germ(lambda x, s: x + s + s * s, noise=None), at=0.4)
    assert not any("slow" in n for n in e.notes)
    assert e.bias_error == 0.0005284375002373443


# --- emergence and weak_limits: an absurd extrapolation under quadrature ---------------------------------------------
@pytest.mark.parametrize("f, germ, G", [
    (np.exp, lim.additive(std=12.0, noise=lim.Law.exponential()), 144.0),
    (lambda t: np.exp(t * t), lim.additive(std=8.0), 0.0)])
def test_an_absurd_extrapolation_is_rejected_and_warned(f, germ, G):
    with pytest.warns(LimitWarning, match="extrapolation"):
        e = lim.emergence(f, germ, at=0.0)
    assert e.gamma == e.gamma_finest
    assert e.gamma >= 0.0
    # the rejection changes the value kept, never makes the indicator smaller: it still covers the rejected limit
    assert e.gamma_error >= abs(e.gamma_extrapolated - e.gamma_finest)


def test_a_rejection_on_lost_increments_keeps_a_wide_indicator():
    """At x = 1e15 (float spacing 0.125) the increments ±√s of signs noise are lost below s = 1e-2 (the values there are
    0): the extrapolation may be rejected, and the indicator is then not the rounding of a lost value."""
    with pytest.warns(LimitWarning, match="lost"):
        e = lim.emergence(lambda t: np.sin(t - 1e15), lim.additive(std=1.0, noise=lim.Law.signs()), at=1e15,
                          scales=1e-2 / 10.0 ** np.arange(4))
    assert e.gamma_finest == 0.0
    assert e.gamma_error >= abs(e.gamma_extrapolated - e.gamma_finest)
    assert e.bias_error >= abs(e.bias_extrapolated - e.bias_finest)


def test_a_rate_of_order_s4_keeps_the_value_at_the_smallest_scale():
    """F = t⁵ at 0: Γ_s = 945 s⁴ exactly (limit 0), which the cubic extrapolation misses by 945·∏ sᵢ; the value at the
    smallest scale is the better one, and the indicator still covers the exact limit and the rejected extrapolation."""
    with pytest.warns(LimitWarning, match="rejected"):
        e = lim.emergence(lambda t: t ** 5, lim.additive(std=1.0), at=0.0)
    s = np.array([r.scale for r in e.results])
    assert e.gamma == e.gamma_finest == pytest.approx(945.0 * s[-1] ** 4, rel=1e-9)
    assert abs(e.gamma_extrapolated) == pytest.approx(945.0 * np.prod(s), rel=1e-6)
    assert abs(e.gamma) <= e.gamma_error and e.gamma_error >= abs(e.gamma_extrapolated - e.gamma_finest)


def test_a_regular_extrapolation_is_kept_under_quadrature():
    with warnings.catch_warnings():
        warnings.simplefilter("error", LimitWarning)
        e = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3)
    assert e.gamma == e.gamma_extrapolated and e.bias == e.bias_extrapolated
    assert abs(e.gamma - np.exp(0.6)) < 1e-10


# --- a SeedSequence given twice gives the same result ---------------------------------------------------------------
def test_the_same_seedsequence_gives_the_same_result():
    ss = np.random.SeedSequence(7)
    kw = dict(at=0.3, method="sampling", n_samples=10_000, seed=ss)
    a = lim.emergence(np.exp, lim.additive(std=1.0), **kw)
    b = lim.emergence(np.exp, lim.additive(std=1.0), **kw)
    c = lim.emergence(np.exp, lim.additive(std=1.0), **{**kw, "seed": 7})
    assert a.bias == b.bias == c.bias and a.gamma == b.gamma == c.gamma
    assert ss.n_children_spawned == 0


def test_the_same_seedsequence_in_check_germ_and_weak_limits():
    ss = np.random.SeedSequence(3)
    g = lim.Germ.from_sampler(lambda rng, x, s: x + np.sqrt(s) * rng.standard_normal(x.shape))
    r1 = lim.check_germ(g, at=0.2, n_samples=20_000, seed=ss)
    r2 = lim.check_germ(g, at=0.2, n_samples=20_000, seed=ss)
    assert np.array_equal(r1.covariance, r2.covariance)
    kw = dict(law=lim.Law.normal(), method="sampling", n_samples=4_000, seed=ss)
    w1 = _quiet(lim.weak_limits, lambda y: y * y, lambda y: y, lim.additive(std=1.0), **kw)
    w2 = _quiet(lim.weak_limits, lambda y: y * y, lambda y: y, lim.additive(std=1.0), **kw)
    assert w1.theoretical == w2.theoretical


# --- Emergence.table says which value is kept ------------------------------------------------------------------------
def test_table_says_which_value_is_kept():
    e = _quiet(lim.emergence, np.exp, lim.additive(std=1.0), at=0.3, method="sampling", n_samples=400, seed=0,
               variance_reduction="none")
    assert e.gamma == e.gamma_finest != e.gamma_extrapolated
    t = e.table()
    assert "Γ finest" in t and "Γ extrapolated" not in t


def test_table_says_extrapolated_under_quadrature():
    t = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3).table()
    assert "A extrapolated" in t and "Γ extrapolated" in t


# --- the second sequence of scales: a witness where it is needed ----------------------------------------------------
def _wiggle(x, s):
    return x + s * (1.0 + 0.5 * np.sin(2 * np.pi * np.log(s / 1e-2) / np.log(4.0)))


def test_the_second_sequence_refuses_a_log_periodic_drift(monkeypatch):
    """The drift is exactly 1 on the scales 1e-2/4^k, 0.59 on the second sequence: only the second sequence sees it."""
    germ = lim.Germ(_wiggle, noise=None)
    rep = lim.check_germ(germ, at=0.4)
    assert rep.regime == "not resolved"
    assert any("second sequence" in n for n in rep.notes)
    monkeypatch.setattr(L, "_SECOND_SEQUENCE", 1.0)
    assert lim.check_germ(germ, at=0.4).regime == "weakly random"


def test_the_second_sequence_warns_emergence_on_a_log_periodic_drift():
    with pytest.warns(LimitWarning, match="two sequences"):
        lim.emergence(lambda t: t, lim.Germ(_wiggle, noise=None), at=0.4)


# --- results are read-only -------------------------------------------------------------------------------------------
def test_results_are_read_only():
    e = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3)
    rep = lim.check_germ(lim.additive(std=1.0), at=0.3)
    arrays = [e.results[0].samples, e.results[0].weights, e.gamma_order.local, e.bias_order.local, rep.drift,
              rep.covariance, rep.scales, rep.fourth, rep.drift_order.local, rep.fourth_order.local]
    for a in arrays:
        assert a is None or not a.flags.writeable
    for obj in (pickle.loads(pickle.dumps(e)), pickle.loads(pickle.dumps(rep))):
        for a in ((obj.results[0].samples, obj.gamma_order.local) if hasattr(obj, "results")
                  else (obj.drift, obj.covariance)):
            assert a is None or not a.flags.writeable


# --- messages, Law.discrete ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("call", [lambda: lim.ou_semigroup(lambda t: 1.0, tau=0.1, at=0.3),
                                  lambda: lim.finite_form(lambda t: 1.0, tau=0.1)])
def test_message_does_not_mention_a_missing_parameter(call):
    with pytest.raises(InputError) as exc:
        call()
    assert "vectorized=False" not in str(exc.value)


def test_message_mentions_vectorized_where_it_exists():
    with pytest.raises(InputError, match="vectorized=False"):
        lim.emergence(lambda t: 1.0, lim.additive(std=1.0), at=0.3)


def test_centred_is_judged_coordinate_by_coordinate():
    P = np.array([[1e3, -1e3, 0.0, 0.0], [5e-11, 5e-11, 5e-11, 5e-11]])
    assert not lim.Law.discrete(P, weights=np.full(4, 0.25)).centred
    Q = np.array([[1e3, -1e3, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]])
    assert lim.Law.discrete(Q, weights=np.full(4, 0.25)).centred
