"""Version 0.3.1, the last round of review of G59–G61: the lower bound of ``finite_form`` compared at the scale of f
scaled to 1 (a value below it is warned whatever the amplitude of f), the rule of a law resolved once per rule taken,
and the errors of f at the first midpoint of the search between two draws. No value changes."""

import functools
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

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


# ---------------------------------------------------------------------------------------------------------------------
# G60: the lower bound at any amplitude
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("c", [1.0, 1e100, 1.4e154, 1e-100])
def test_a_value_below_the_lower_bound_is_warned_at_any_amplitude(c):
    """c·tanh(x/10⁻³) at τ = 10⁻⁴: the energy is at least (1 − e^{−τ/2})/τ · tanh²(1) · erfc(10⁻³/√2) · c² (the
    function is odd and |tanh(x/10⁻³)| ≥ tanh(1) for |x| ≥ 10⁻³), about 0.29 c², representable for c = 1.4e154; the
    quadrature gives about 7.7e-71 c². The variance of f at the nodes times c² overflows for c = 1.4e154: the
    comparison is made with f scaled to 1."""
    r, ws = _record(lambda: lm.finite_form(lambda x: c * np.tanh(np.asarray(x) / 1e-3), tau=1e-4, full_output=True))
    assert r.value == pytest.approx(7.72278929972768e-71 * c * c, rel=1e-9, abs=0.0) and r.value != 0.0
    (m,) = _of(ws, ec.LimitWarning, "lower bound")
    assert "inf" not in str(m.message).split("Var f / τ =")[1].split("(")[0], str(m.message)


def test_the_lower_bound_is_representable_where_the_test_says():
    tau = 1e-4
    bound = -math.expm1(-tau / 2) / tau * math.tanh(1.0) ** 2 * math.erfc(1e-3 / math.sqrt(2))
    assert 0.28 < bound < 0.30 and math.isfinite(bound * 1.4e154 * 1.4e154)


def test_the_tiny_value_is_kept_and_not_zero():
    r, _ = _record(lambda: lm.finite_form(lambda x: np.tanh(np.asarray(x) / 1e-3), tau=1e-4, full_output=True))
    assert r.value != 0.0 and r.value == pytest.approx(7.72278929972768e-71, rel=1e-9, abs=0.0)


# ---------------------------------------------------------------------------------------------------------------------
# G59: the rule of a law is resolved once per rule taken
# ---------------------------------------------------------------------------------------------------------------------
def test_a_property_nodes_is_read_once_per_rule_taken():
    target = lm.Law.normal(std=2.0)
    reads = []

    class Delegate(lm.Law):
        @property
        def nodes(self):
            reads.append(1)
            return target.nodes

    law = Delegate.normal()
    reads.clear()
    law._package_nodes(8)
    assert len(reads) == 1


def test_a_property_nodes_that_changes_is_called_as_it_resolves():
    """The property returns, in turn, the rule of a normal law of variance 4 and of variance 1 (each a
    ``functools.partial``): each rule taken by the package is the one its single reading returns, as in 0.3.0 (value 8,
    error 6, "not established", since the two rules of the check differ)."""
    laws = [lm.Law.normal(std=2.0), lm.Law.normal(std=1.0)]
    turn = []

    class Alternate(lm.Law):
        @property
        def nodes(self):
            turn.append(1)
            return functools.partial(laws[(len(turn) - 1) % 2].nodes)

    law = Alternate.normal()
    turn.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = st.FormEvaluation(st.Measure.law(law), lambda u, v, x: u.grad(x) * v.grad(x), core="C1", quadrature=8)
        r = F.energy(lambda x: x * x)
    assert len(turn) == 2
    assert (r.value, r.status) == (pytest.approx(8.0, rel=1e-12), "not established")


# ---------------------------------------------------------------------------------------------------------------------
# G61: an error of f at the first midpoint of the search
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("err", [ValueError, ec.DomainError, ec.NonFiniteError, ec.NonDifferentiableError])
@pytest.mark.parametrize("at", [0.3022329260317883, 0.3])
def test_an_error_of_f_at_the_first_midpoint_or_later_is_said(err, at):
    """With 100 draws and the seed 3, the first midpoint of the search for the jump at 0.3 is 0.3022329260317883."""
    def f(x):
        if getattr(x, "value", x) == at:
            raise err("undefined here")
        return 1.0 if x > 0.3 else 0.0

    r, ws = _record(lambda: st.ornstein_uhlenbeck().energy(f, method="sampling", budget=100, seed=3))
    assert (r.value, r.error, r.evaluations, r.status) == (0.0, 0.0, 100, "sampled")
    assert _of(ws, ec.StructureWarning, "stopped on an error") and err.__name__ in r.message


def test_the_first_midpoint_is_the_one_of_the_test():
    """The value used above is a midpoint at which f is evaluated during the search (otherwise the test is void)."""
    seen = []

    def f(x):
        seen.append(float(getattr(x, "value", x)))
        return 1.0 if x > 0.3 else 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st.ornstein_uhlenbeck().energy(f, method="sampling", budget=100, seed=3)
    assert 0.3022329260317883 in seen


# ---------------------------------------------------------------------------------------------------------------------
# The statement of the limit of G61 (a draw inside the layer)
# ---------------------------------------------------------------------------------------------------------------------
def test_the_limit_of_a_draw_in_the_layer_is_stated_as_measured():
    text = " ".join((Path(__file__).resolve().parents[1] / "docs" / "GUARANTEES.md").read_text(encoding="utf-8").split())
    assert "the slope there accounts for the change and nothing is reported" not in text
    assert "When a draw falls inside the layer, the search may set the change aside" in text
