"""G51, second list: slopes close to 1, positive minima, zeros of the grid, the mass of the rules, functions without a
derivative, what a table says. The expected values are exact (closed forms in the comments)."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st
from errorcalculus.limits import Law
from errorcalculus.structures import FormEvaluation, Measure, hamza_report


def _one(x):
    return 1.0 + 0.0 * x


def _report(a, **kw):
    kw.setdefault("support", (-1.0, 1.0))
    return hamza_report(_one, a, **kw)


def _square(u, v, x):
    return u.grad(x) * v.grad(x)


def _form(P, q=16, form=_square):
    return FormEvaluation(P, form, core="C¹", quadrature=q)


# --- Hamza ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [0.9999995, 0.9995, 1.0005, 1.0000005])
def test_exponent_close_to_one_is_not_read_as_one(alpha):
    (p,) = _report(lambda x: abs(x) ** alpha, singular_points=(0.0,)).points
    assert p.if_power_law == "indeterminate"
    if alpha == 0.9999995:
        assert "0.9999995" in p.statement


@pytest.mark.parametrize("shift, beta", [(0.0, 1.0), (30.0, 0.5), (300.0, 1.0), (800.0, 1.0), (1e4, 1.0), (1e7, 2.0)])
def test_shifted_logarithms_are_indeterminate(shift, beta):
    # |x| (C − log|x|)^β: regular if and only if β > 1, whatever C
    (p,) = _report(lambda x: abs(x) * (shift - ec.log(abs(x))) ** beta, support=(-0.5, 0.5), singular_points=(0.0,)).points
    assert p.if_power_law == "indeterminate"


def test_positive_minimum_is_not_a_zero():
    for a, kw in ((lambda x: x * x + 1e-40, {}), (lambda x: x * x + 1e-40, {"singular_points": (0.0,)}),
                  (lambda x: (x - 1e6) ** 2 + 1e-14, {"support": (1e6 - 1, 1e6 + 1)})):
        for p in _report(a, **kw).points:
            assert p.if_power_law == "indeterminate" and p.value > 0.0 and "positive" in p.statement
    assert _report(lambda x: x * x + 1e-9).points == ()


def test_statement_gives_the_distances():
    (p,) = _report(lambda x: abs(x) ** 1.5, singular_points=(0.0,)).points
    assert p.value == 0.0 and f"{p.right.distances[0]:.3g}" in p.statement


def test_underflow_is_not_an_interval_of_zeros():
    r = _report(lambda x: ec.exp(-x * x / 2), support=(-50.0, 50.0))
    assert r.points == () and any("underflows" in n for n in r.notes)


def test_zeros_at_neighbouring_points_of_a_coarse_grid():
    r = _report(lambda x: (x * (x - 1) * (x + 1)) ** 2, support=(-2.0, 2.0), grid=(-1.0, 0.0, 1.0))
    assert [(p.x, p.if_power_law) for p in r.points] == [(-1.0, "not regular"), (0.0, "not regular"), (1.0, "not regular")]


def test_zero_far_from_the_origin_is_kept():
    (p,) = _report(lambda x: (x - 1e8) ** 2, support=(1e8 - 1, 1e8 + 1)).points
    assert p.x == 1e8 and p.if_power_law in ("indeterminate", "not regular") and p.value == 0.0
    assert _report(lambda x: 1.1 - ec.cos(3 * (x - 1e8)), support=(1e8 - 1, 1e8 + 1)).points == ()


# --- the rules of the laws ---------------------------------------------------------------------------------------------------
def _gauss_energy(c):
    # ½E[(1 + 3X²)²], X of density ∝ exp(−cx²) on ]−1, 1[
    Z = math.sqrt(math.pi / c) * math.erf(math.sqrt(c))
    i2 = Z / (2 * c) - math.exp(-c) / c
    i4 = 3 * i2 / (2 * c) - math.exp(-c) / c
    return 0.5 * (1 + 6 * i2 / Z + 9 * i4 / Z)


@pytest.mark.parametrize("c, q", [(100.0, 16), (10.0, 4), (100.0, 128), (100.0, 512), (10.0, 512)])
def test_rule_too_coarse_for_the_law(c, q):
    L = Law.from_density(lambda x: np.exp(-c * x * x), support=(-1, 1))
    I = _form(Measure.law(L), q).energy(lambda x: x + x ** 3)
    if q == 512:                                               # with 128 intervals, c = 100: the error is 5e-3
        assert I.status == "checked" and I.value == pytest.approx(_gauss_energy(c), rel=1e-10)
    else:
        assert I.status == "not established" and "mass" in I.message


@pytest.mark.parametrize("q", [2, 3])
def test_law_with_a_density_needs_four(q):
    L = Law.from_density(_one, support=(0, 1))
    with pytest.raises(ec.InputError, match="at least 4"):
        _form(Measure.law(L), q)
    assert _form(Measure.law(Law.normal()), q).energy(lambda x: x).value == pytest.approx(0.5, rel=1e-14)


# --- functions ------------------------------------------------------------------------------------------------------------------
def _atom(x=0.0):
    return _form(Measure.atoms([x], [1.0]))


@pytest.mark.parametrize("f", [abs, lambda x: np.arctan2(x, -1.0), lambda x: np.sqrt(x * x), lambda x: ec.sqrt(x * x),
                               lambda x: np.hypot(x, 0 * x)])
def test_no_derivative_at_the_atom(f):
    with pytest.raises(ec.ErrorCalculusError):
        _atom().energy(f)


def test_arctan2_off_the_cut():
    assert _atom().energy(lambda x: np.arctan2(x, 2.0)).value == 0.125
    assert _atom(-1.0).energy(lambda x: np.arctan2(0.0, x)).value == 0.0


def test_power_with_a_variable_exponent_does_not_underflow():
    assert _atom(1e-200).energy(lambda x: 1e200 * x ** (x + 2)).value == pytest.approx(2.0, rel=1e-12)


def test_norm_needs_no_derivative():
    null = _form(Measure.atoms([0.0], [1.0]), form=lambda u, v, x: 0.0 * x)
    assert null.norm(abs).value == 0.0 and null.energy(abs).value == 0.0
    assert _form(Measure.law(Law.uniform(low=-1, high=1)), 3).norm(abs).value > 0.0
    F = _form(Measure.density(_one, support=(-1, 1), weight=0.5, breaks=[-1, 0, 1]), 4)
    assert F.norm(abs).value == pytest.approx(1 / math.sqrt(3), rel=1e-14)                        # E X² = 1/3


# --- masses and tables ------------------------------------------------------------------------------------------------------------
def test_remainder_does_not_allow_an_excess():
    with pytest.raises(st.StructureError):
        _form(Measure.atoms([0.0], [1.5], remainder=0.5))
    W = _form(Measure.atoms([0.0], [0.5], remainder=0.5)).along(lambda n: (lambda x: x / n), ns=(1, 2))
    assert W.remainder == 0.5 and "left out" in W.table()


def test_evaluations_are_counted():
    W = _form(Measure.atoms([0.0], [1.0])).along(lambda n: (lambda x: x / n), ns=(1, 2, 4))
    assert all(i.evaluations > 0 for i in W.norms + W.energies)


def test_each_quantity_has_its_status():
    F = _form(Measure.density(_one, support=(0, 1)), 8)
    W = F.along(lambda n: (lambda x: x ** 4 / n), ns=(1, 2))   # x⁸ is beyond the check of 4 nodes, x⁶ is not
    assert [i.status for i in W.norms] == ["not established"] * 2 and [i.status for i in W.energies] == ["checked"] * 2
    rows = W.table().splitlines()
    assert sum("not established, checked" in r for r in rows) == 3
    assert sum("pairs with" in r and "not established" in r for r in rows) == 1


def test_windows_are_those_of_their_tail():
    # uₙ = x/n under U(0, 1): ‖uₙ − u_m‖ = (1/n − 1/m)/√3, ℰ = ½(1/n − 1/m)²
    W = _form(Measure.density(_one, support=(0, 1)), 8).along(lambda n: (lambda x: x / n), ns=(1, 3, 4, 9, 20))
    assert W.pairs == ((1, 3), (1, 4), (1, 9), (1, 20), (3, 9), (3, 20), (4, 9), (4, 20), (9, 20))
    for (n0, a, e), n, gap in zip(W.windows, (1, 3, 4, 9), (19 / 20, 17 / 60, 1 / 5, 11 / 180)):
        assert n0 == n and a == pytest.approx(gap / math.sqrt(3), rel=1e-13) and e == pytest.approx(gap ** 2 / 2, rel=1e-13)


def test_last_lines_of_a_table():
    W = _form(Measure.density(_one, support=(0, 1)), 8).along(lambda n: (lambda x: x / n), ns=(1, 2))
    rows = W.table().splitlines()
    assert len(rows) == 1 + 1 + 2 + 1 + 1 + 1 + 1               # title, head, 2 values, head, 1 pair, 1 window, the caution
    assert rows[-1].startswith("the pattern of a form that does not close") and rows[-1].endswith("may behave otherwise")
