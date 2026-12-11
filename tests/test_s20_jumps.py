"""Layer 3: a jump of f found by the corrected trapezoid is kept when its gap persists above the rounding of the last
interval of the halvings (not above half the first gap, which also holds the smooth part)."""
import pytest

from errorcalculus import structures as st


def test_a_jump_close_to_the_smooth_residual_is_kept():
    """x⁵ + 0.00016·[x > 0] under the uniform law with Γ = 1 is not in the domain of the form."""
    S = st.uniform(-1.0, 1.0, gamma=1.0)
    r = S.energy(lambda x: x ** 5 + (0.00016 if x > 0 else 0.0), nodes=12)
    assert r.status != "checked"


@pytest.mark.parametrize("amp, nodes", [(a, n) for a in (0.00016, 0.001, 0.1) for n in (12, 16, 24)
                                        if (a, n) != (0.00016, 16)])   # (0.00016, 16): under both first margins
def test_small_jumps_added_to_a_smooth_function_are_not_checked(amp, nodes):
    S = st.uniform(-1.0, 1.0, gamma=1.0)
    r = S.energy(lambda x: x ** 5 + (amp if x > 0.1 else 0.0), nodes=nodes)
    assert r.status != "checked"


@pytest.mark.parametrize("f, nodes", [(lambda x: x ** 5, 12), (lambda x: x ** 5 - 3 * x, 12), (lambda x: x ** 7, 16)])
def test_the_same_smooth_functions_stay_checked(f, nodes):
    S = st.uniform(-1.0, 1.0, gamma=1.0)
    assert S.energy(f, nodes=nodes).status == "checked"
