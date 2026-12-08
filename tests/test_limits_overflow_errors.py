"""Overflows inside the computations of limits raise NonFiniteError, never InputError (which blames an argument) nor
a bare OverflowError; under a germ of mehler far from the law or the point, the NonFiniteError says so."""
import warnings

import numpy as np
import pytest

from errorcalculus import InputError, NonFiniteError
from errorcalculus import limits as lim

HUGE = 1e160


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            return f()


# --- the rounding indicators of weak_limits overflow ----------------------------------------------------------------

@pytest.mark.parametrize("germ, kw", [(lim.mehler(), {}), (lim.additive(std=1.0), {}),
                                      (lim.mehler(), {"method": "sampling", "n_samples": 4000, "seed": 1}),
                                      (lim.additive(std=1.0), {"method": "sampling", "n_samples": 4000, "seed": 1})])
def test_weak_limits_rounding_overflow_is_a_non_finite_error(germ, kw):
    # the brackets are 0 (constant functions), but the rounding indicator of the energy, u²·R_φ·R_χ, overflows
    with pytest.raises(NonFiniteError, match="rounding indicators"):
        _quiet(lambda: lim.weak_limits(lambda x: HUGE + 0 * x, lambda x: HUGE + 0 * x, germ, law=lim.Law.normal(),
                                       **kw))


def test_fit_order_still_refuses_an_infinite_rounding():
    with pytest.raises(InputError, match="rounding must be finite"):
        lim.fit_order([1e-2, 5e-3, 2.5e-3], [1.0, 1.0, 1.0], rounding=[np.inf, 0.0, 0.0])


# --- bare OverflowError of Python -----------------------------------------------------------------------------------

@pytest.mark.parametrize("germ", [lim.mehler(), lim.additive(std=1.0)])
@pytest.mark.parametrize("kw", [{}, {"method": "sampling", "n_samples": 1000, "seed": 2}])
def test_emergence_rounding_overflow_is_a_non_finite_error(germ, kw):
    with pytest.raises(NonFiniteError, match="rounding"):
        _quiet(lambda: lim.emergence(lambda x: 1e200 + 0 * x, germ, at=0.0, **kw))


def test_check_germ_rounding_overflow_is_a_non_finite_error():
    with pytest.raises(NonFiniteError, match="rounding"):
        _quiet(lambda: lim.check_germ(lim.additive(std=1.0), at=1e300))


# --- the cause, far from the mean of a Mehler germ ------------------------------------------------------------------

def test_weak_limits_says_the_law_is_far_from_the_mean_of_the_germ():
    # exp(−(x − 10⁶)) overflows on the perturbed points: the germ carries them about 5 000 below the law
    with pytest.raises(NonFiniteError) as e:
        _quiet(lambda: lim.weak_limits(lambda x: np.exp(-(x - 1e6)), lambda x: 1.0 + 0 * x, lim.mehler(),
                                       law=lim.Law.normal(mean=1e6)))
    msg = str(e.value)
    assert msg.startswith("phi is not finite at some perturbed points")
    assert "far from the mean of the Mehler germ" in msg and "s·E[(X − m)²]/σ²" in msg
    assert type(e.value) is NonFiniteError


def test_emergence_says_the_point_is_far_from_the_mean_of_the_germ():
    with pytest.raises(NonFiniteError) as e:
        _quiet(lambda: lim.emergence(lambda x: np.exp(-(x - 1e6)), lim.mehler(), at=1e6))
    msg = str(e.value)
    assert msg.startswith("func is not finite at some perturbed points")
    assert "far from the mean of the Mehler germ" in msg and "s·(x − m)²/σ²" in msg


def test_the_messages_are_unchanged_near_the_mean_or_under_another_germ():
    def phi(x):
        return np.where(np.abs(x) > 6.0, np.inf, np.sin(x))

    for g in (lim.mehler(), lim.additive(std=1.0)):
        with pytest.raises(NonFiniteError) as e:
            _quiet(lambda: lim.weak_limits(phi, np.cos, g, law=lim.Law.normal()))
        assert str(e.value) == "phi is not finite at some points of the law of X"
    with pytest.raises(NonFiniteError) as e:
        _quiet(lambda: lim.weak_limits(lambda x: np.exp(-(x - 1e6)), lambda x: 1.0 + 0 * x, lim.additive(std=1e4),
                                       law=lim.Law.normal(mean=1e6)))
    assert "Mehler" not in str(e.value)
    with pytest.raises(NonFiniteError) as e:
        _quiet(lambda: lim.emergence(lambda x: np.where(np.abs(x - 0.3) > 0.2, np.inf, x), lim.mehler(), at=0.3))
    assert "Mehler" not in str(e.value) and str(e.value).startswith("func is not finite at some perturbed points")
