"""Layer 3: an exact zero carries no floor of underflow into the rounding bound at an interface; the computed partial
derivatives carry theirs."""
import mpmath as mp
import numpy as np
import pytest

from errorcalculus import _ties
from errorcalculus import structures as st
from errorcalculus.errors import NonDifferentiableError

O = st.ornstein_uhlenbeck()
P = st.product(O, O)


def _zero(x):
    return ((0.0 * x) * 1e200) * 1e200


@pytest.mark.parametrize("call", [
    lambda: O.gamma(lambda x: _zero(x) + (x if x >= 0 else -x), at=0.0),
    lambda: O.local_bias(lambda x: _zero(x) + (x if x >= 0 else -x), at=0.0),
    lambda: O.flux(lambda x: _zero(x) + (x if x >= 0 else -x), at=0.0),
    lambda: O.local_bias(lambda x: _zero(x) + (x * x if x >= 0 else -x * x), at=0.0),
    lambda: P.gamma(lambda x, y: _zero(y) + (y if y >= 0 else -y), lambda x, y: y, at=(0.0, 0.0)),
])
def test_an_exact_zero_does_not_widen_the_bound(call):
    with pytest.raises(NonDifferentiableError):
        call()


@pytest.mark.parametrize("fun, exact", [
    (lambda x: np.exp(1e150 * x - 750.0), lambda a: [mp.exp(-750), a * mp.exp(-750), a * a * mp.exp(-750)]),
    (lambda x: np.exp(1e150 * x - 740.0), lambda a: [mp.exp(-740), a * mp.exp(-740), a * a * mp.exp(-740)]),
    (lambda x: np.log(1e150 * x + 1e200), lambda a: [mp.log(mp.mpf(1e200)), a / mp.mpf(1e200),
                                                     -(a / mp.mpf(1e200)) ** 2]),
    (lambda x: 1 / (1e150 * x + 1e200), lambda a: [1 / mp.mpf(1e200), -a / mp.mpf(1e200) ** 2,
                                                   2 * a * a / mp.mpf(1e200) ** 3]),
])
def test_the_bounds_of_the_derivatives_cover_their_underflow(fun, exact):
    mp.mp.dps = 60
    j, _ = _ties._run(fun, (0.0,), 1.0)
    want = exact(mp.mpf(1e150))
    for got, err, w in zip((j.x, j.g, j.h), j.e, want):
        assert abs(mp.mpf(got) - w) <= mp.mpf(err) * mp.mpf(2) ** -53 * 64


def test_two_writings_of_one_function_join():
    def f(x):
        return np.exp(1e150 * x - 750.0) if x >= 0 else np.exp(1e150 * x - 700.0) * np.exp(-50.0)

    assert O.gamma(f, at=0.0) == pytest.approx(0.0, abs=1e-300)
