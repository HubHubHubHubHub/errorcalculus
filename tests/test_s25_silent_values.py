"""Version 0.3.1: three results that were wrong without saying so are now warned (G59–G61). No value changes: the
nodes, weights, values, standard errors, statuses and counts of calls below are those of version 0.3.0, bit for bit;
only a warning and a message are added, and a computation that is right stays silent.

- ``Law.nodes(n)`` of a law with a density: a rule too coarse for the density (G59);
- ``limits.finite_form`` by quadrature: every difference of the coupling vanishes at the points of the rule while the
  function is not constant on them (G60);
- ``ErrorStructure.energy(f, method="sampling")`` in dimension 1: a jump of f between two neighbouring draws (G61)."""

import math
import warnings

import numpy as np
import pytest
from scipy.special import i0, i1

import errorcalculus as ec
import errorcalculus.limits as lm
import errorcalculus.structures as st


def _record(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [a for a in w]


def _of(ws, cls, text):
    return [a for a in ws if issubclass(a.category, cls) and text in str(a.message)]


def _indicator(x):
    return np.where(np.asarray(x) > 0, 1.0, 0.0)


def _von_mises():
    return lm.Law.from_density(lambda t: np.exp(np.cos(t)), support=(-math.pi, math.pi))


# ---------------------------------------------------------------------------------------------------------------------
# G59: Law.nodes of a law with a density
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 4, 16, 64])
def test_a_rule_too_coarse_for_the_density_is_warned(n):
    L = _von_mises()
    (x, w), ws = _record(lambda: L.nodes(n))
    assert _of(ws, ec.LimitWarning, "too coarse"), [str(a.message) for a in ws]
    x0, w0 = L._coords[0][1][0].rule(n)                  # the nodes and weights themselves are unchanged
    assert np.array_equal(x[0], x0) and np.array_equal(w, w0)


@pytest.mark.parametrize("n", [128, 256, 512, 1024])
def test_a_rule_that_resolves_the_density_is_silent(n):
    L = _von_mises()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, w = L.nodes(n)
    assert float(w @ np.cos(x[0])) == pytest.approx(i1(1) / i0(1), rel=1e-9)


def test_a_normal_law_given_by_its_density_with_four_intervals_is_warned():
    """nodes(4) of the normal density keeps one node: E x⁴ = 0 instead of 3."""
    L = lm.Law.from_density(lambda t: np.exp(-t * t / 2), support=(-math.inf, math.inf))
    (x, w), ws = _record(lambda: L.nodes(4))
    assert w.size == 1 and float(w @ x[0] ** 4) == 0.0          # unchanged
    assert _of(ws, ec.LimitWarning, "too coarse")


def test_a_narrow_density_with_sixty_four_intervals_is_warned():
    """A normal density of standard deviation 0.1 on [−1, 1]: E x²/σ² ≈ 0.24 with 64 intervals, 1 with 512."""
    L = lm.Law.from_density(lambda t: np.exp(-t * t / (2 * 0.1 ** 2)), support=(-1.0, 1.0))
    (x, w), ws = _record(lambda: L.nodes(64))
    assert float(w @ x[0] ** 2) / 0.01 < 0.5 and _of(ws, ec.LimitWarning, "too coarse")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, w = L.nodes(512)
    assert float(w @ x[0] ** 2) / 0.01 == pytest.approx(1.0, rel=1e-6)


def test_the_warning_of_a_coarse_rule_says_how_much_mass_it_misses():
    (x, w), ws = _record(lambda: _von_mises().nodes(4))
    (m,) = _of(ws, ec.LimitWarning, "too coarse")
    text = str(m.message)
    assert "4 intervals" in text and "512" in text
    assert m.filename == __file__                         # the line of the user


def test_the_warning_of_a_coarse_rule_is_an_error_under_the_filter_error():
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.LimitWarning)
        with pytest.raises(ec.LimitWarning, match="too coarse"):
            _von_mises().nodes(4)


def test_other_laws_and_the_internal_rules_are_silent():
    """The laws of the Gauss rules, and the computations of the package that take rules of a density law (they compare
    two sizes of rule themselves), give no warning of a coarse rule."""
    for law in (lm.Law.normal(), lm.Law.uniform(), lm.Law.normal(dim=2)):
        _, ws = _record(lambda: law.nodes(4))
        assert not _of(ws, ec.LimitWarning, "too coarse")
    dens = lm.Law.from_density(lambda t: np.exp(-t * t / 2), support=(-math.inf, math.inf))
    g = lm.additive(std=1.0)
    _, ws = _record(lambda: lm.weak_limits(lambda x: x, lambda x: x, g, law=dens, nodes=8))
    assert not _of(ws, ec.LimitWarning, "too coarse")
    S = st.ErrorStructure.from_density(lambda t: np.exp(np.cos(t)), lambda t: 1.0 + 0.0 * t,
                                       support=(-math.pi, math.pi))
    I_ = S.image(lambda x: 2 * x + 1, inverse=lambda y: (y - 1) / 2)
    _, ws = _record(lambda: I_.energy(lambda y: y, nodes=8))
    assert not _of(ws, ec.LimitWarning, "too coarse")


# ---------------------------------------------------------------------------------------------------------------------
# G60: finite_form by quadrature
# ---------------------------------------------------------------------------------------------------------------------
def _tau(eps):
    return -2 * math.log(math.cos(eps))


def test_a_jump_between_the_nodes_of_finite_form_is_warned():
    r, ws = _record(lambda: lm.finite_form(_indicator, tau=_tau(0.01), full_output=True))
    assert r.value == 0.0 and r.method == "quadrature"   # unchanged (the exact value is 15.915)
    (m,) = _of(ws, ec.LimitWarning, "not constant")
    assert "sampling" in str(m.message) and m.filename == __file__
    assert any("not constant" in n for n in r.notes)


def test_the_other_values_of_the_indicator_keep_their_warning_only():
    for eps in (0.03, 0.1, 0.3):
        _, ws = _record(lambda: lm.finite_form(_indicator, tau=_tau(eps)))
        assert _of(ws, ec.LimitWarning, "differ by") and not _of(ws, ec.LimitWarning, "not constant")


def test_finite_form_of_smooth_or_constant_functions_is_silent():
    for f, g in ((lambda x: x, None), (np.sin, None), (np.abs, None), (lambda x: 0 * x + 3.0, None),
                 (lambda x: x, lambda x: 0 * x + 1.0), (lambda x: x * x - 1, lambda x: x)):
        _, ws = _record(lambda: lm.finite_form(f, g, tau=_tau(0.01)))
        assert not _of(ws, ec.LimitWarning, "not constant")


@pytest.mark.parametrize("tau, mean", [(1e-40, 0.0), (1e-24, 1e6)])
def test_increments_lost_in_the_rounding_keep_their_own_warning_only(tau, mean):
    """f = x: the increments of the coupling are lost in x + increment; that warning explains the zero."""
    _, ws = _record(lambda: lm.finite_form(lambda x: x, tau=tau, mean=mean))
    assert _of(ws, ec.LimitWarning, "lost") or _of(ws, ec.LimitWarning, "round")
    assert not _of(ws, ec.LimitWarning, "not constant")


def test_a_steep_step_below_the_exact_lower_bound_is_warned():
    """ℰ_τ[f] ≥ (1 − e^{−τ/2}) Var f / τ (each Hermite chaos q ≥ 1 contributes (1 − e^{−qτ/2}) c_q²/τ): tanh(x/10⁻³)
    at τ = 10⁻⁴ gave about 7.7e-71 (Var f ≈ 1, so the bound is about 0.5), with no warning."""
    r, ws = _record(lambda: lm.finite_form(lambda x: np.tanh(np.asarray(x) / 1e-3), tau=1e-4, full_output=True))
    assert r.value == pytest.approx(7.72278929972768e-71, rel=1e-9)               # unchanged (not set to 0)
    (m,) = _of(ws, ec.LimitWarning, "lower bound")
    assert "sampling" in str(m.message) and m.filename == __file__


@pytest.mark.parametrize("tau", [1e-4, 1e-2, 1.0])
@pytest.mark.parametrize("f", [lambda x: x, lambda x: x * x, np.abs, lambda x: np.maximum(x, 0.0), np.exp,
                               lambda x: np.tanh(5 * np.asarray(x)), lambda x: 0 * x + 2.0],
                         ids=["x", "x2", "abs", "relu", "exp", "tanh5x", "constant"])
def test_the_new_warnings_of_finite_form_are_silent_on_the_witnesses(f, tau):
    _, ws = _record(lambda: lm.finite_form(f, tau=tau))
    assert not _of(ws, ec.LimitWarning, "lower bound") and not _of(ws, ec.LimitWarning, "not constant")


def test_the_lower_bound_is_also_seen_on_the_indicator():
    """At ε = 0.03 the value 7.6e-7 is below the bound (about 0.125); at ε = 0.1 and 0.3 the values (0.54, 0.42, exact
    about 1.6 and 0.53) are wrong but above it: the check with half the nodes warns them, not the bound."""
    _, ws = _record(lambda: lm.finite_form(_indicator, tau=_tau(0.03)))
    assert _of(ws, ec.LimitWarning, "lower bound")
    for eps in (0.1, 0.3):
        _, ws = _record(lambda: lm.finite_form(_indicator, tau=_tau(eps)))
        assert _of(ws, ec.LimitWarning, "differ by") and not _of(ws, ec.LimitWarning, "lower bound")


def test_a_jump_of_g_alone_is_warned():
    _, ws = _record(lambda: lm.finite_form(lambda x: x, _indicator, tau=_tau(0.01)))
    assert _of(ws, ec.LimitWarning, "not constant")


# ---------------------------------------------------------------------------------------------------------------------
# G61: energy by sampling in dimension 1
# ---------------------------------------------------------------------------------------------------------------------
def test_a_jump_between_two_draws_is_warned_and_nothing_else_changes():
    OU = st.ornstein_uhlenbeck()
    r, ws = _record(lambda: OU.energy(_indicator, method="sampling"))
    assert (r.value, r.error, r.evaluations) == (0.0, 0.0, 10000)      # unchanged
    assert r.status == "not established"                               # was "sampled"
    (m,) = _of(ws, ec.StructureWarning, "jump")
    assert m.filename == __file__
    assert "jump" in r.message


@pytest.mark.parametrize("budget,seed", [(10, 0), (100, 3), (10000, 0)])
@pytest.mark.parametrize("f", [np.abs, lambda x: np.sqrt(x * x + 1e-6), lambda x: (x + np.abs(x)) / 2],
                         ids=["abs", "smoothed abs", "relu"])
def test_a_corner_is_not_a_jump(f, budget, seed):
    """|x| has the energy 1/2 under Ornstein–Uhlenbeck; the slopes at two draws allow its change between them."""
    r, ws = _record(lambda: st.ornstein_uhlenbeck().energy(f, method="sampling", budget=budget, seed=seed))
    assert r.status == "sampled" and not _of(ws, ec.StructureWarning, "between the draws")


@pytest.mark.parametrize("err", [ValueError, ec.DomainError, ec.NonFiniteError, ec.NonDifferentiableError])
def test_an_error_of_f_during_the_search_is_said(err):
    def f(x):
        if getattr(x, "value", x) == 0.3:
            raise err("undefined at the cut")
        return 1.0 if x > 0.3 else 0.0

    r, ws = _record(lambda: st.ornstein_uhlenbeck().energy(f, method="sampling", budget=100, seed=3))
    assert (r.value, r.error, r.evaluations, r.status) == (0.0, 0.0, 100, "sampled")
    assert _of(ws, ec.StructureWarning, "stopped on an error") and err.__name__ in r.message


def test_a_layer_with_a_draw_in_it_is_still_warned():
    """tanh(50(x − 0.3)) with 10 draws: one draw falls in the layer; the energy is about 12.7, the estimate 0.0089."""
    r, ws = _record(lambda: st.ornstein_uhlenbeck().energy(lambda x: ec.tanh(50 * (x - 0.3)), method="sampling",
                                                           budget=10, seed=0))
    assert r.status == "not established" and _of(ws, ec.StructureWarning, "between the draws")
    assert r.value == pytest.approx(0.008856950199237344, rel=1e-9)            # unchanged


@pytest.mark.parametrize("c", [1e160, 1e200])
def test_the_lower_bound_does_not_overflow_on_a_large_constant(c):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert lm.finite_form(lambda x: np.full_like(np.asarray(x, dtype=float), c), tau=1e-4) == 0.0


def test_a_rule_delegated_to_another_law_is_the_one_used():
    """A property ``nodes`` that returns the bound rule of another law (variance 4): the package takes that rule."""
    target = lm.Law.normal(std=2.0)

    class Delegate(lm.Law):
        @property
        def nodes(self):
            return target.nodes

    F = st.FormEvaluation(st.Measure.law(Delegate.normal()), lambda u, v, x: u.grad(x) * v.grad(x), core="C1",
                          quadrature=8)
    assert F.energy(lambda x: x * x).value == pytest.approx(8.0, rel=1e-12)


def test_the_law_of_an_image_of_an_image_is_checked():
    S = st.ErrorStructure.from_density(lambda t: ec.exp(ec.cos(t)), lambda t: 1 + 0 * t, support=(-math.pi, math.pi))
    J = S.image(lambda x: 2 * x + 1, inverse=lambda y: (y - 1) / 2).image(lambda y: (y - 1) / 2,
                                                                          inverse=lambda x: 2 * x + 1)
    _, ws = _record(lambda: J.law.nodes(4))
    assert _of(ws, ec.LimitWarning, "too coarse")


def test_the_image_of_a_refined_source_is_not_warned():
    """The source redefines its rule (128 n intervals): the image receives that rule, right, and is not warned."""
    class Refined(lm.Law):
        def nodes(self, n):
            return super().nodes(128 * n)

    law = Refined.from_density(lambda t: np.exp(np.cos(t)), support=(-math.pi, math.pi))

    class Source(st.ErrorStructure):
        __slots__ = ()

        @property
        def law(self):
            return law

    S = st.ErrorStructure.from_density(lambda t: ec.exp(ec.cos(t)), lambda t: 1 + 0 * t, support=(-math.pi, math.pi))
    object.__setattr__(S, "__class__", Source)
    image = S.image(lambda x: 2 * x + 1, inverse=lambda y: (y - 1) / 2)
    (x, w), ws = _record(lambda: image.law.nodes(4))
    assert float(w @ np.cos((x[0] - 1) / 2)) == pytest.approx(0.44638996589653457, rel=1e-12)
    assert not _of(ws, ec.LimitWarning, "too coarse")


def test_the_message_does_not_say_infinite_where_the_coefficient_vanishes():
    S = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: x * x, support=(-1.0, 1.0))
    r, ws = _record(lambda: S.energy(lambda x: 1.0 if x > 0 else 0.0, method="sampling", budget=100, seed=3))
    (m,) = _of(ws, ec.StructureWarning, "between the draws")
    assert "where p c does not vanish" in str(m.message) and r.status == "not established"


def test_a_redefined_rule_is_still_used_by_the_package():
    """A subclass that refines the rule: the computations of the package take it, as in 0.3.0."""
    class Refined(lm.Law):
        def nodes(self, n):
            return super().nodes(4 * n)

    L = Refined.normal()
    F = st.FormEvaluation(st.Measure.law(L), lambda u, v, x: u.grad(x) * v.grad(x), core="C1", quadrature=8)
    r = F.energy(ec.sin)
    assert r.status == "checked" and r.value == pytest.approx((1 + math.exp(-2)) / 4, rel=1e-12)


def test_the_law_of_an_image_checks_the_rule_of_its_source():
    S = st.ErrorStructure.from_density(lambda t: ec.exp(ec.cos(t)), lambda t: 1 + 0 * t, support=(-math.pi, math.pi))
    image = S.image(lambda x: 2 * x + 1, inverse=lambda y: (y - 1) / 2)
    (x, w), ws = _record(lambda: image.law.nodes(4))
    assert _of(ws, ec.LimitWarning, "too coarse")
    _, ws = _record(lambda: image.law.nodes(512))
    assert not _of(ws, ec.LimitWarning, "too coarse")


def test_a_steep_layer_between_two_draws_is_warned():
    """tanh(x/10⁻⁶): Γ is 10¹² sech⁴ near 0 and the energy is about 2.66e5, but no draw falls in the layer."""
    OU = st.ornstein_uhlenbeck()
    r, ws = _record(lambda: OU.energy(lambda x: ec.tanh(x / 1e-6), method="sampling", seed=0))
    assert r.status == "not established" and _of(ws, ec.StructureWarning, "between the draws")


def test_a_jump_seen_through_an_image_is_warned():
    OU = st.ornstein_uhlenbeck()
    I_ = OU.image(lambda x: 2 * x + 1, inverse=lambda y: (y - 1) / 2)
    r, ws = _record(lambda: I_.energy(lambda y: np.where(np.asarray(y) > 1, 1.0, 0.0), method="sampling"))
    assert r.value == 0.0 and _of(ws, ec.StructureWarning, "jump")


def test_the_jump_warning_is_an_error_under_the_filter_error():
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.StructureWarning)
        with pytest.raises(ec.StructureWarning, match="jump"):
            st.ornstein_uhlenbeck().energy(_indicator, method="sampling")


@pytest.mark.parametrize("f", [lambda x: x, lambda x: x * x, ec.sin, lambda x: ec.exp(x / 2), ec.atan])
def test_smooth_functions_by_sampling_are_silent_and_unchanged(f):
    OU = st.ornstein_uhlenbeck()
    r, ws = _record(lambda: OU.energy(f, method="sampling", seed=3))
    assert not _of(ws, ec.StructureWarning, "jump")
    assert r.evaluations == 10000 and r.status == "sampled"
