"""Layer 3: a rounding bound that is not finite, or that overflows only in its sum, resolves no difference at an
interface; the bound keeps a floor under an underflow."""
import pytest

from errorcalculus import _ties
from errorcalculus import structures as st
from errorcalculus.errors import NonDifferentiableError

O = st.ornstein_uhlenbeck()


def _scaled_abs(x):
    return (5e307 * x - 5e307 * x) * 1e-307 + (x if x >= 0 else -x)       # exactly |x| on the binary constants


def _value_jump(x):
    return 5e307 * (x + 1) - 5e307 * (x + 1) + (1e298 if x >= 0 else -1e298)


@pytest.mark.parametrize("call", [
    lambda: O.gamma(_scaled_abs, at=0.0),
    lambda: O.local_bias(_scaled_abs, at=0.0),
    lambda: O.flux(_scaled_abs, at=0.0),
    lambda: O.gamma(_value_jump, at=0.0),
    lambda: O.local_bias(_value_jump, at=0.0),
    lambda: O.gamma(lambda x: 2e307 * x - 2e307 * x + (1e297 * x if x >= 0 else -1e297 * x), lambda x: 1e-297 * x,
                    at=0.0),
])
def test_an_unbounded_rounding_resolves_no_difference(call):
    with pytest.raises(NonDifferentiableError):
        call()


def test_the_bound_keeps_a_floor_under_an_underflow():
    j, _ = _ties._run(lambda x: ((1e-200 * x) * 1e-200) * 1e300, (1.0,), 1.0)
    assert j.x == 0.0
    assert j.e[0] * 2.0 ** -53 >= 1e-100                          # the exact value, ≈ 1e-100, is lost to the underflow


def test_smooth_branches_stay_accepted():
    assert O.gamma(lambda x: x if x >= 0 else x, at=0.0) == pytest.approx(1.0)
    assert O.gamma(lambda x: x * x * x if x >= 0 else x * x * x, at=0.0) == 0.0
