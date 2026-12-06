"""Layer 2: regressions. Each test is a defect that was found and fixed; it fails on the code before the fix."""

import math
import warnings

import numpy as np
import pytest

from errorcalculus import GermError, InputError, LimitWarning
from errorcalculus import limits as lim


# --- default scales of an expansion in √s ------------------------------------------------------------------------------
def test_sqrt_expansion_default_scales_reach_the_asymptotic_regime():
    """tanh at 0.7 under the exponential noise: with 4 scales from 1e-2 (a factor 8 in √s), the four values lay on a
    cubic in √s whose value at 0 was 25 indicators away from Γ, without a warning. The default for an expansion in √s
    has 6 scales."""
    t = math.tanh(0.7)
    G, A = (1.0 - t * t) ** 2, -t * (1.0 - t * t)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LimitWarning)
        r = lim.emergence(np.tanh, lim.additive(std=1.0, noise=lim.Law.exponential()), at=0.7)
    assert len(r.results) == 6
    assert abs(r.gamma - G) <= 10.0 * r.gamma_error and abs(r.bias - A) <= 10.0 * r.bias_error
    assert r.gamma_error < 1e-5 and abs(r.gamma - G) < 1e-6          # was: error 3.8e-5 for an indicator of 1.5e-6


def test_scale_expansion_default_scales_unchanged():
    r = lim.emergence(np.tanh, lim.additive(std=1.0), at=0.7)
    assert np.array_equal(r.scales, 1e-2 / 4.0 ** np.arange(4))


# --- extrapolation indicator ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("expansion, m", [("scale", 4), ("sqrt", 4), ("sqrt", 6)])
def test_the_two_extrapolation_gaps_are_proportional(expansion, m):
    """The indicator takes the larger of |E − E_fine| (without the largest scale) and |E − E_coarse| (without the
    smallest): for any values, E − E_coarse = (t₀/t_{m−1})(E − E_fine), t = s or √s. The second is a fixed margin on
    the first, not an independent check (GUARANTEES, error indicators)."""
    s = 1e-2 / 4.0 ** np.arange(m)
    t = s if expansion == "scale" else np.sqrt(s)
    w = lim._extrapolation_weights(s, expansion)
    wf = lim._extrapolation_weights(s[1:], expansion)
    wc = lim._extrapolation_weights(s[:-1], expansion)
    rng = np.random.default_rng(7)
    for _ in range(20):
        v = rng.normal(size=m)
        E = float(w @ v)
        assert E - float(wc @ v[:-1]) == pytest.approx((t[0] / t[-1]) * (E - float(wf @ v[1:])), rel=1e-9, abs=1e-12)


def test_a_feature_narrower_than_the_nodes_can_stay_unseen():
    """A documented limit (GUARANTEES): F = t²(1 + exp(−(t/1e-6)²)) at 0 has A = 2; the nodes at the default scales do not
    see the narrow term, and A ≈ 1 comes out with a small indicator. If this starts to warn or to be right, update the
    documentation."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = lim.emergence(lambda t: t * t * (1.0 + np.exp(-(t / 1e-6) ** 2)), lim.additive(std=1.0), at=0.0)
    assert abs(r.bias - 1.0) < 1e-6 and r.bias_error < 1e-6
    assert not any(issubclass(w.category, LimitWarning) for w in rec)


# --- observed order below the order of the expansion -------------------------------------------------------------------
def test_order_below_the_expansion_warns():
    # F is not C³ at 0: order ¼ for A
    with pytest.warns(LimitWarning, match="order"):
        lim.emergence(lambda t: np.abs(t) ** 2.5, lim.additive(std=1.0), at=0.0)


@pytest.mark.parametrize("f, scales", [
    (lambda t: 1.0 - np.cos(t), 1e-6 / 10.0 ** np.arange(4)),              # internal cancellation: rounding noise
    (lambda t: np.exp(t) - 1.0, 1e-11 / 10.0 ** np.arange(4)),
])
def test_rounding_noise_never_gives_a_silent_order(f, scales):
    """F computed with a cancellation: the values follow the rounding noise of the platform's exp and cos, so the
    observed order is either not resolved (the differences change sign) or resolved below the order of the expansion,
    depending on the processor (AVX-512 or not). Either way it is never silent: an unresolved order is reported as
    such, a resolved one below the expansion is warned, and a LimitWarning is emitted."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = lim.emergence(f, lim.additive(std=1.0), at=0.0, scales=scales)
    msgs = [str(w.message) for w in rec if issubclass(w.category, LimitWarning)]
    assert msgs
    for name, o in (("A", r.bias_order), ("Γ", r.gamma_order)):
        assert (not o.resolved) or o.order >= 0.9 or any(m.startswith(f"{name}: the observed order") for m in msgs)


def test_negative_gamma_is_within_its_indicator_or_warned():
    """Γ is a limit of second moments: an extrapolated Γ below 0 is either within its indicator of 0, or warned."""
    with pytest.warns(LimitWarning) as rec:
        r = lim.emergence(lambda t: np.abs(t) ** 2.5, lim.additive(std=1.0), at=0.0)
    assert r.gamma < 0.0             # the case of the review: Γ = −7.9e-6, true Γ = 0
    assert r.gamma + r.gamma_error >= 0.0 or any("negative" in str(w.message) for w in rec)
    # a germ without noise whose quotients have a term in √s, declared "scale": Γ_s = (1 − 100√s)², the extrapolation
    # in s is far from the limit 1, and its indicator says so; never a silent negative Γ
    g = lim.Germ(lambda x, s: x + math.sqrt(s) * (1.0 - 100.0 * math.sqrt(s)), noise=None, expansion="scale")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        r = lim.emergence(lambda t: t, g, at=0.0)
    assert r.gamma + r.gamma_error >= 0.0 or any("negative" in str(w.message) for w in rec)


# --- increments lost in x + D ------------------------------------------------------------------------------------------
def test_increments_lost_in_the_addition_are_warned():
    """x = 1e16: every increment √s·z (at most 0.66 at the default scales) is below half the spacing of the floats near x,
    so x̃ = x at every node; Γ, A and their indicators came out 0 without a warning, where Γ = 1."""
    with pytest.warns(LimitWarning, match="lost"):
        r = lim.emergence(lambda t: t - 1e16, lim.additive(std=1.0), at=1e16)
    assert r.gamma == 0.0 and r.gamma_error == 0.0          # the values are those of the floats; the warning says why
    # dimension 2: the first coordinate alone is lost
    with pytest.warns(LimitWarning, match=r"lost.*coordinate 0"):
        lim.emergence(lambda X: X[0] + X[1], lim.additive(std=[1.0, 1.0]), at=[1e16, 1.0])
    # through the inputs of a model, and through the Mehler germ (its drift is lost too when x = m)
    from errorcalculus import Model
    m = Model(order=2)
    x = m.input(1e16, std=1.0)
    with pytest.warns(LimitWarning, match="lost"):
        lim.emergence(lambda t: t - 1e16, lim.Germ.from_inputs([x]))
    with pytest.warns(LimitWarning, match="lost"):
        lim.emergence(lambda t: t - 1e16, lim.mehler(mean=1e16, std=1.0), at=1e16)


def test_a_rounding_residue_of_a_zero_increment_is_not_lost():
    """An increment that is 0 in exact arithmetic can come out of a matrix product as a rounding residue (≈ 1e-17 on an
    AVX-512 processor, for symmetric nodes); x + 1e-17 = x is not a lost increment. Here a node at 1e-30, beside nodes at
    ±a: the increment there is negligible beside the others of its coordinate, and is not counted."""
    a = 1.0 / math.sqrt(1.0 - 1e-6)
    law = lim.Law.discrete([-a, 1e-30, a], weights=[0.5 - 0.5e-6, 1e-6, 0.5 - 0.5e-6])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        lim.emergence(np.exp, lim.additive(std=1.0, noise=law), at=1.0)
    assert not any("lost" in str(w.message) for w in rec)


def test_increments_not_lost_are_not_warned():
    """Regular points, and large points whose increments keep more than half of their size: no warning on that ground."""
    for f, x, std in ((np.exp, 0.3, 1.0), (lambda t: t - 1e6, 1e6, 1.0), (lambda t: t - 1e12, 1e12, 1.0)):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            lim.emergence(f, lim.additive(std=std), at=x)
        assert not any("lost" in str(w.message) for w in rec)


# --- rounding floor warning independent of F(x) ---------------------------------------------------------------------
@pytest.mark.parametrize("f", [np.exp, lambda t: np.exp(t) - math.exp(0.3)])
def test_rounding_floor_warning_does_not_depend_on_the_value_at_x(f):
    with pytest.warns(LimitWarning, match="not small"):
        lim.emergence(f, lim.additive(std=1.0), at=0.3, scales=[1e-12, 1e-13, 1e-14])


# --- few nodes -----------------------------------------------------------------------------------------------------------
def test_dimension_ten_default_nodes_no_spurious_quadrature_warning():
    """3 nodes per coordinate in dimension 10: the check with half the nodes used a 1-node rule (Δ = 0), warned on every
    run and added an indicator of 200 % of Γ. The rule is not checked: that is warned (as in weak_limits and
    finite_form), and nothing else."""
    k = 10
    c = np.linspace(0.05, 0.14, k)
    G = float(c @ c)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        r = lim.emergence(lambda X: np.exp(np.tensordot(c, X, axes=1)), lim.additive(std=np.ones(k)), at=np.zeros(k))
    msgs = [str(w.message) for w in ws if issubclass(w.category, LimitWarning)]
    assert len(msgs) == 1 and "not checked" in msgs[0], msgs
    assert abs(r.gamma - G) <= 10.0 * r.gamma_error and r.gamma_error <= 1e-6 * G
    assert any("not checked" in n for n in r.notes)


def test_one_node_is_refused():
    with pytest.raises(InputError, match="nodes"):
        lim.emergence(np.exp, lim.additive(std=1.0), at=0.3, nodes=1)


# --- flags of a discrete law -----------------------------------------------------------------------------------------
def test_discrete_flags_are_relative_to_the_identity():
    """A far point of tiny weight made the tolerance of `reduced` of order 1: a law of variance 1.4 passed as reduced."""
    a, p = 1e6, 0.25e-12
    b = math.sqrt(0.9 / (1 - 2 * p))
    law = lim.Law.discrete([-a, -b, b, a], weights=[p, 0.5 - p, 0.5 - p, p])
    assert not law.reduced
    with pytest.raises(GermError):
        lim.additive(std=1.0, noise=law)
    law2 = lim.Law.discrete([-1.0, 1.0, a], weights=[0.5, 0.5 - 1e-12, 1e-12])
    assert not law2.centred


def test_zero_weight_points_are_dropped():
    """A point of weight 0 does not belong to the law: it is not evaluated (here it would leave the domain of log)."""
    law = lim.Law.discrete([-1.0, 1.0, -1e3], weights=[0.5, 0.5, 0.0])
    assert law.centred and law.symmetric and law.reduced
    Z, W = law.nodes(1)
    assert W.size == 2
    r = lim.emergence(np.log, lim.additive(std=1.0, noise=law), at=2.0)
    assert abs(r.gamma - 0.25) <= 10.0 * r.gamma_error


# --- fit_order ---------------------------------------------------------------------------------------------------------
def test_fit_order_counts_the_rounding_of_the_values_themselves():
    """Without `rounding`, values converged to the last bit gave a resolved order from differences of a few ulp."""
    S = 1e-2 / 4.0 ** np.arange(6)
    o = lim.fit_order(S, 0.1 + 3e-15 * S / S[0])          # was: order 0.5, resolved (true order 1)
    assert not o.resolved or abs(o.order - 1.0) <= 0.15
    rng = np.random.default_rng(1)
    o = lim.fit_order(S, 1.0 + 1e-12 * S + rng.integers(0, 3, S.size) * 2.0 ** -52)    # was: order −0.29, resolved
    assert not o.resolved or abs(o.order - 1.0) <= 0.25
    o = lim.fit_order(S, 1.0 + 1e-3 * S)                 # well resolved: unchanged
    assert o.resolved and o.order == pytest.approx(1.0, abs=1e-7)


def test_fit_order_argument_shapes_raise_input_error():
    S = 1e-2 / 4.0 ** np.arange(4)
    with pytest.raises(InputError, match="rounding"):
        lim.fit_order(S, 1.0 + S, rounding=[1e-16, 1e-16])
    with pytest.raises(InputError, match="symmetric"):
        lim.fit_order(S, 1.0 + S, covariance=np.triu(np.ones((4, 4))))


# --- Law --------------------------------------------------------------------------------------------------------------
def test_law_cannot_be_altered():
    law = lim.Law.discrete([-1.0, 1.0], weights=[0.5, 0.5])
    with pytest.raises(AttributeError):
        del law._centred
    with pytest.raises(ValueError):
        law._points[0, 0] = 5.0
    with pytest.raises(ValueError):
        law._weights[0] = 0.9


def test_sigma_points_repr_names_them():
    assert "sigma_points" in repr(lim.Law.sigma_points(dim=2))


# --- a germ without noise --------------------------------------------------------------------------------------------
def test_sampling_requested_for_a_germ_without_noise_is_noted():
    g = lim.Germ(lambda x, s: x + s * np.cos(x), noise=None, expansion="scale")
    r = lim.emergence(np.sin, g, at=0.4, method="sampling")
    assert any("sampling" in n for n in r.notes)


def test_second_sequence_evaluates_only_what_it_compares():
    """Without a declared expansion, the second sequence of scales is read at its finest scale only."""
    g = lim.Germ(lambda x, z, s: x + math.sqrt(s) * z, noise=lim.Law.normal())
    r = lim.emergence(np.exp, g, at=0.3)
    assert r.n_evaluations == 1 + 4 * 20 + 10 + 20
