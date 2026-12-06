"""G39, the fourth regime of check_germ: "negligible" when E[δ]/s and Var δ/s both go to 0 (at the gauge s, Γ = 0 and
A = 0). Neither "weakly random" (δ = 0.7 s² + 0.3 s z has a variance of the order of its bias) nor "strongly random"
(δ = s² is deterministic) fits that whole class; its regime in Bouleau's sense is read at another gauge, which the
observed orders indicate. The regime and its reason are printed by ``GermReport.table()``.

Also: a variance that decreases, but more slowly than the threshold order 0.5, is read as not going to 0; the report
says so (δ = 0.5 s + 0.3 s^0.6 z)."""

import numpy as np
import pytest

from errorcalculus import limits as lim

X = 0.4


def _det(f):
    return lim.Germ(lambda x, s: x + f(x, s), noise=None)


def _noisy(f):
    return lim.Germ(lambda x, z, s: x + f(x, z, s), noise=lim.Law.normal())


_NEGLIGIBLE = {
    "zero, no noise": (_det(lambda x, s: 0.0 * x), {}),
    "zero, with a noise": (_noisy(lambda x, z, s: 0.0 * z), {}),
    "zero, black box": (lim.Germ.from_sampler(lambda rng, x, s: x.copy()), {"n_samples": 10_000, "seed": 0}),
    "s^2": (_det(lambda x, s: s * s + 0.0 * x), {}),
    "s^1.5": (_det(lambda x, s: s**1.5 + 0.0 * x), {}),
    "0.7 s^2 + 0.3 s z": (_noisy(lambda x, z, s: 0.7 * s * s + 0.3 * s * z), {}),
    "0.7 s^2 + 0.3 s^1.5 z": (_noisy(lambda x, z, s: 0.7 * s * s + 0.3 * s**1.5 * z), {}),
    "0.3 s^0.75 z": (_noisy(lambda x, z, s: 0.3 * s**0.75 * z), {}),
}


@pytest.mark.parametrize("case", sorted(_NEGLIGIBLE))
def test_germs_that_vanish_at_order_s_are_negligible(case):
    germ, kw = _NEGLIGIBLE[case]
    rep = lim.check_germ(germ, at=X, **kw)
    assert rep.regime == "negligible", (case, rep.regime, rep.notes)
    assert any("Γ = 0 and A = 0" in n for n in rep.notes)
    assert "negligible" in rep.table()


@pytest.mark.parametrize("germ", [_det(lambda x, s: s * np.sin(x)), lim.additive(std=lambda x: np.abs(x), dim=1)])
def test_a_germ_that_vanishes_at_the_point_is_negligible_there(germ):
    """s·sin x at x = 0, an additive germ of standard deviation |x| at x = 0: no error at that point."""
    rep = lim.check_germ(germ, at=0.0)
    assert rep.regime == "negligible", (rep.regime, rep.notes)


def test_exactly_zero_increments_are_said():
    rep = lim.check_germ(_det(lambda x, s: 0.0 * x), at=X)
    assert any("x̃ = x at every scale" in n for n in rep.notes)


@pytest.mark.parametrize("case,expected", [("0.7 s^2 + 0.3 s^1.5 z", "weakly random"),
                                           ("0.7 s^2 + 0.3 s z", "strongly random"),
                                           ("0.3 s^0.75 z", "strongly random"), ("s^2", "weakly random")])
def test_the_regime_at_the_observed_gauge_is_given(case, expected):
    germ, kw = _NEGLIGIBLE[case]
    rep = lim.check_germ(germ, at=X, **kw)
    assert any("gauge" in n and expected in n for n in rep.notes), rep.notes


@pytest.mark.parametrize("germ", [lim.additive(std=0.0, bias=1.5),
                                  _det(lambda x, s: s * np.sin(x)),
                                  _noisy(lambda x, z, s: s * (1.0 + 0.3 * z))])
def test_weakly_random_witnesses_are_unchanged(germ):
    assert lim.check_germ(germ, at=X).regime == "weakly random"


@pytest.mark.parametrize("germ", [lim.additive(std=0.3), lim.additive(std=0.3, bias=0.2), lim.mehler()])
def test_strongly_random_witnesses_are_unchanged(germ):
    rep = lim.check_germ(germ, at=X)
    assert rep.regime == "strongly random"
    assert not any("threshold" in n for n in rep.notes)


def test_a_slowly_decreasing_variance_is_flagged():
    """Var δ/s = 0.09 s^0.2 → 0, but at order 0.2, below the threshold 0.5: read as not going to 0, and said."""
    rep = lim.check_germ(_noisy(lambda x, z, s: 0.5 * s + 0.3 * s**0.6 * z), at=X)
    assert rep.regime == "strongly random"
    assert any("threshold" in n for n in rep.notes), rep.notes
    assert "threshold" in rep.table()


def test_table_prints_the_notes():
    rep = lim.check_germ(lim.additive(std=1.0), at=0.3)
    t = rep.table()
    for n in rep.notes:
        assert n in t
