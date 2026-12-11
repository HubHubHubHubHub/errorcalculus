"""Second review of layer 3: jumps hidden by smooth terms, value jumps at declared kinks, junctions decided at a tie,
products, scalings and budgets. Expected values in closed form."""
import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck()


def jump_on_parabola(x):
    return x * x + (0.1 if x > 0 else 0.0)


def step(x):
    return 1.0 if x > 0 else 0.0


def plateau(x):
    """0, then 10x³ − 15x⁴ + 6x⁵ on [0, 1], then 1: C² (first and second derivatives vanish at both junctions)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


def test_a_jump_added_to_a_polynomial_is_not_in_the_domain():
    assert O.domain(jump_on_parabola).status != "checked"
    assert O.energy(jump_on_parabola).status == "not established"
    with pytest.raises(ec.BoundaryError):
        O.bias(jump_on_parabola, at=1.0)
    assert O.check_generator(jump_on_parabola, lambda x: x).status == "not established"


def test_a_declared_kink_does_not_hide_a_jump_of_the_value():
    assert O.energy(step, kinks=(0.0,)).status == "not established"
    assert O.check_generator(lambda x: 1.0, step, kinks=(0.0,)).status == "not established"
    conds = {c.name: c.status for c in O.domain(step, kinks=(0.0,)).conditions}
    assert conds["finite_energy"] != "checked" and conds["bias_in_L2"] != "checked"


def test_the_null_form_takes_a_step_with_zero_energy():
    e = st.ornstein_uhlenbeck(gamma=0.0).energy(step)
    assert e.value == 0.0 and e.status == "checked"


def test_a_c2_junction_decided_at_a_tie_passes():
    assert O.gamma(plateau, at=0.0) == 0.0
    assert O.local_bias(plateau, at=1.0) == 0.0
    assert O.local_bias(plateau, at=0.0) == 0.0
    assert O.gamma(lambda x: x if x >= 0 else x, at=0.0) == 1.0


def test_a_c1_junction_passes_at_order_one_only():
    # x|x| written with a branch: f′(0) = 0 on both sides, f″(0±) = ±2
    f = lambda x: x * x if x >= 0 else -x * x  # noqa: E731
    assert O.gamma(f, at=0.0) == 0.0
    with pytest.raises(ec.NonDifferentiableError):
        O.local_bias(f, at=0.0)


def test_kinks_decided_at_a_tie_are_still_refused():
    for f in (lambda x: x if x >= 0 else -x, lambda x: max(x, 0.0), lambda x: np.maximum(x, 0.0)):
        with pytest.raises(ec.NonDifferentiableError):
            O.gamma(f, at=0.0)
    P = st.product(O, O)
    with pytest.raises(ec.NonDifferentiableError):
        P.gamma(lambda x, y: max(x, y), at=(0.0, 0.0))
    assert P.gamma(lambda x, y: max(x, y), at=(1.0, 0.0)) == 1.0


def test_a_product_refuses_a_negative_gamma_at_a_point():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = st.ErrorStructure.from_density(lambda x: 1.0, lambda x: (x - 0.2) ** 2 - 1e-6, support=(0.0, 1.0))
    with pytest.raises(ec.StructureError):
        S.gamma(lambda x: x, at=0.2)
    with pytest.raises(ec.StructureError):
        st.product(S).gamma(lambda x: x, at=(0.2,))


def test_a_product_keeps_gamma_without_intermediate_underflow():
    P = st.product(st.ornstein_uhlenbeck(gamma=1e-300))
    f, g = (lambda x: 1e-50 * x), (lambda x: 1e300 * x)
    assert P.gamma(f, g, at=(0.0,)) == pytest.approx(1e-50, rel=1e-15, abs=0.0)
    assert P.gamma(g, f, at=(0.0,)) == pytest.approx(1e-50, rel=1e-15, abs=0.0)


def test_check_drift_of_a_huge_constant():
    # a = −x/2 under N(0, 1): ‖b − a‖² = b² + 1/4 for a constant b
    r = O.check_drift(lambda x: 1e308)
    assert r.status == "differs"
    assert r.l2 == pytest.approx(1e308, rel=1e-12)


def test_the_budget_bounds_the_calls_of_the_checks():
    e = O.energy(step, budget=96)
    assert e.evaluations <= 96 and e.status == "not established"


def test_the_check_grid_of_a_product_is_capped_beyond_16_factors():
    assert st.product(*[O] * 16)._check_nodes().shape == (16, 6 ** 6)
