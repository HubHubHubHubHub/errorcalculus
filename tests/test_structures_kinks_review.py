"""Regression cases of the review of the kink search and of the Mehler cancellation warning (dimension 1).

A jump of f′ located by bisection between the nodes cannot be told from a smooth layer narrower than the floating-point
resolution: it leaves the membership "not established" (bias refuses), it never refutes it. Expected values are exact
(closed form written next to them) or a named status."""

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck()


def _cond(chk, name):
    return {a.name: a for a in chk.conditions}[name]


def test_a_layer_narrower_than_the_resolution_is_not_refuted():
    """f = x² + √((x − 0.001)² + 1e-40) is C^∞ (f″ = 2 + δ²/(y² + δ²)^{3/2}, δ = 1e-20), with polynomial growth: in
    the domain. Its layer is narrower than the spacing of the floats near 0.001: undecided, not refuted."""
    f = lambda x: x * x + ec.sqrt((x - 0.001) ** 2 + 1e-40)
    chk = O.domain(f)
    assert chk.status != "refuted"
    assert _cond(chk, "no_interior_singular_part").status == "not established"


def test_a_c1_function_is_not_given_a_singular_mass():
    """|x − 0.3|^{1.0001} is C¹: f′ does not jump (its f″ is not in L², which is another condition)."""
    chk = O.domain(lambda x: abs(x - 0.3) ** 1.0001)
    assert _cond(chk, "no_interior_singular_part").status != "refuted"


def test_subnormal_derivatives_show_no_jump():
    """f = 5e-324·x² is a smooth polynomial (ℒf = ε(1 − x²)): its quantised derivatives must not read as a jump."""
    chk = O.domain(lambda x: 5e-324 * x * x)
    c = _cond(chk, "no_interior_singular_part")
    assert c.status != "refuted"
    assert "jumps by" not in c.detail


def test_a_small_true_jump_between_two_nodes_is_not_checked():
    """f = x² + 1e-9|x − 0.3|: f′ jumps by 2e-9 at 0.3, the weak bias has the mass 1e-9 p(0.3) = 3.81e-10 there: f is
    not in the domain. The jump is far above the rounding of the derivatives: it must not be "checked"."""
    f = lambda x: x * x + 1e-9 * abs(x - 0.3)
    chk = O.domain(f)
    assert chk.status != "checked"
    assert _cond(chk, "no_interior_singular_part").status == "not established"
    with pytest.raises(st.BoundaryError):
        O.bias(f, at=1.0)


@pytest.mark.parametrize("f", [lambda x: abs(x), lambda x: abs(x - 0.3) + x ** 3, lambda x: abs(x - 1e-300),
                               lambda x: abs(x - 0.3)])
def test_located_jumps_leave_the_membership_undecided_and_are_reported(f):
    """A located jump is reported (place, size) and suggests declaring the kink; bias refuses."""
    chk = O.domain(f)
    c = _cond(chk, "no_interior_singular_part")
    assert c.status == "not established"
    assert "jump" in c.detail and "kinks" in c.detail
    assert chk.evaluations <= 400
    with pytest.raises(st.BoundaryError):
        O.bias(f, at=1.5)


@pytest.mark.parametrize("f", [ec.sin, ec.exp, lambda x: x ** 4 - x, lambda x: ec.cos(3 * x) * x])
def test_smooth_functions_stay_checked(f):
    """The search for small jumps must not make smooth functions undecided."""
    assert _cond(O.domain(f), "no_interior_singular_part").status == "checked"


def test_mehler_warns_on_a_subnormal_cancellation():
    """f(z) = 1e308 z, x = 1e-310, m = nextafter(−1e-310, 0), σ = 1e-320, τ = 2 ln 2: P_τ f = 1e308 (m + ½(x − m)) =
    2.4726e-16 (exact arithmetic on these floats), the formula in binary64 gives 4.94e-16: its centre rounds by a whole
    subnormal ulp. A LimitWarning is due."""
    with pytest.warns(ec.LimitWarning, match="cancels"):
        lim.ou_semigroup(lambda z: z * 1e308, tau=2 * math.log(2.0), at=1e-310,
                         mean=float(np.nextafter(-1e-310, 0.0)), std=1e-320)


def test_mehler_does_not_warn_at_huge_scales_without_cancellation():
    """x = 1.5e308, m = 0, σ = 2, τ = 1: the centre 1.5e308 e^{−1/2} loses nothing (P_τ f = 1.5 e^{−1/2} for
    f(z) = z/1e308)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.LimitWarning)
        v = lim.ou_semigroup(lambda z: z / 1e308, tau=1.0, at=1.5e308, mean=0.0, std=2.0)
    assert v == pytest.approx(1.5 * math.exp(-0.5), rel=1e-13)


# --- declared kinks for domain and bias --------------------------------------------------------------------------------
R3 = lambda x: 1 + abs(x - 0.3) - 2 * abs(x - 0.31) + abs(x - 0.32)


def test_kinks_no_node_separates_are_invisible_without_declaration():
    """The three kinks of R3 lie between two nodes and their masses cancel against 1 and x: the check sees nothing
    (a limit of any check by points, written in the docstring)."""
    assert O.domain(R3).status == "checked"


def test_declared_kinks_refute_the_membership():
    """[f′] = 2, −4, 2 at 0.3, 0.31, 0.32: the weak bias has the masses p c [f′]/2 ≠ 0 there (p = N(0, 1), c = 1)."""
    chk = O.domain(R3, kinks=(0.3, 0.31, 0.32))
    c = _cond(chk, "no_interior_singular_part")
    assert c.status == "refuted" and "0.31" in c.detail
    with pytest.raises(st.BoundaryError):
        O.bias(R3, at=1.0, kinks=(0.3, 0.31, 0.32))
    with pytest.raises(st.BoundaryError):
        O.bias(R3, at=1.0, kinks=(0.3, 0.31, 0.32), assume_in_domain=True)


def test_a_declared_kink_without_jump_of_the_flux_is_accepted():
    """|x|³ is C²: declared at 0, its f′ does not jump; on the pieces the integrals converge fast."""
    chk = O.domain(lambda x: abs(x) ** 3, kinks=(0.0,))
    assert _cond(chk, "no_interior_singular_part").status == "checked"
    assert chk.status == "checked"
    # Af(1) = ℒf(1) = −x·3x²/2 + ½·6x = −1.5 + 3 = 1.5 at x = 1 (a = −x/2, c = 1)
    assert O.bias(lambda x: abs(x) ** 3, at=1.0, kinks=(0.0,)) == pytest.approx(1.5, rel=1e-14)


def test_a_declared_kink_reports_its_mass():
    """|x − 0.3| declared: [f′] = 2, mass ½ p(0.3) c [f′] = p(0.3) = e^{−0.045}/√(2π) = 0.38138781546052417."""
    c = _cond(O.domain(lambda x: abs(x - 0.3), kinks=(0.3,)), "no_interior_singular_part")
    assert c.status == "refuted"
    assert "0.381388" in c.detail


def test_kinks_are_checked_like_those_of_check_generator():
    with pytest.raises(ec.InputError):
        O.domain(lambda x: x, kinks=(0.3, 0.2))
    with pytest.raises(ec.InputError):
        st.uniform(0.0, 1.0, gamma=1.0).domain(lambda x: x, kinks=(1.0,))
    with pytest.raises(ec.InputError):
        st.jacobi(0.5, 1.0).domain(lambda x: x, kinks=(0.5,))     # unbounded density at an end: no pieces
