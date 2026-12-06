"""G38: RandomFunction — the two estimands have the right limits; a simulator that is not reproducible is refused; the
negative values of "mean" are kept.

F(x, ω) = x + ω sin 3x, ω ~ N(0, 1), at x = 0.3 under the additive normal germ x̃ = x + √s z:
- "path": E[(F(x̃, ω) − F(x, ω))²]/s = 1 + (½(1 − cos 2a·e^{−18s}) − 2 sin²a·e^{−9s/2} + sin²a)/s, a = 3x, of limit
  1 + 9 cos²(3x) ≈ 4.478;
- "mean": m(x) = x, and E[Δ₁Δ₂]/s = 1 at every scale.
"""

import math
import warnings

import numpy as np
import pytest

from errorcalculus import GermError, InputError, LimitWarning
from errorcalculus import limits as lim

X0 = 0.3


def simulator(x, rng):
    return x + rng.standard_normal(np.shape(x)) * np.sin(3.0 * x)


def _path_exact(s):
    a = 3.0 * X0
    g2 = 0.5 * (1.0 - math.cos(2 * a) * math.exp(-18.0 * s)) - 2.0 * math.sin(a) ** 2 * math.exp(-4.5 * s) \
        + math.sin(a) ** 2
    return 1.0 + g2 / s


def _quiet(*args, **kwargs):
    kwargs.setdefault("keep_samples", True)       # the tests read the samples
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        return lim.emergence(*args, **kwargs)


@pytest.mark.parametrize("reduction", ["pairs", "control", "none"])
def test_g38_path_estimand(reduction):
    rf = lim.RandomFunction(simulator, estimand="path")
    r = _quiet(rf, lim.additive(std=1.0), at=X0, n_samples=100_000, seed=1, variance_reduction=reduction)
    assert r.method == "sampling"
    for res in r.results:
        assert abs(res.second_moment_rate - _path_exact(res.scale)) <= 4.0 * res.second_moment_rate_stderr
        assert abs(res.bias_rate) <= 4.0 * res.bias_rate_stderr          # A = E[½ F″] = 0
        assert res.square_bias_rate is None and res.variance_rate is not None and res.fourth_rate is not None
        units = res.samples.size // 2 if reduction == "pairs" else res.samples.size
        assert res.reference.shape == (units,)
    assert abs(r.gamma - (1.0 + 9.0 * math.cos(0.9) ** 2)) <= 4.0 * r.gamma_error


@pytest.mark.parametrize("reduction", ["pairs", "control", "none"])
def test_g38_mean_estimand(reduction):
    rf = lim.RandomFunction(simulator, estimand="mean")
    r = _quiet(rf, lim.additive(std=1.0), at=X0, n_samples=100_000, seed=2, variance_reduction=reduction)
    for res in r.results:
        assert abs(res.second_moment_rate - 1.0) <= 4.0 * res.second_moment_rate_stderr
        assert res.variance_rate is None and res.fourth_rate is None and res.square_bias_rate is None
    assert abs(r.gamma - 1.0) <= 4.0 * r.gamma_error


def test_the_two_estimands_differ():
    """Path 4.48 against mean 1.02 at s = 0.01 (the targets differ: the estimand is required)."""
    p = _quiet(lim.RandomFunction(simulator, estimand="path"), lim.additive(std=1.0), at=X0, n_samples=100_000, seed=3)
    m = _quiet(lim.RandomFunction(simulator, estimand="mean"), lim.additive(std=1.0), at=X0, n_samples=100_000, seed=3)
    assert p.gamma > 4.0 and m.gamma < 1.2
    with pytest.raises(TypeError):
        lim.RandomFunction(simulator)
    with pytest.raises(InputError, match="estimand"):
        lim.RandomFunction(simulator, estimand="both")
    with pytest.raises(InputError, match="callable"):
        lim.RandomFunction(3.0, estimand="path")


def test_negative_values_of_mean_are_kept():
    """m(x) = 0 for F = ω x: Γ of the mean function is 0, and its unbiased estimate is negative half of the time."""
    rf = lim.RandomFunction(lambda x, rng: x * rng.standard_normal(np.shape(x)), estimand="mean")
    negative = 0
    for seed in range(12):
        r = _quiet(rf, lim.additive(std=1.0), at=0.7, n_samples=10_000, seed=seed)
        negative += sum(res.second_moment_rate < 0.0 for res in r.results)
    assert negative > 0


def test_a_simulator_that_is_not_reproducible_is_refused():
    fresh = lim.RandomFunction(lambda x, rng: x + np.random.default_rng().standard_normal(np.shape(x)),
                               estimand="path")
    with pytest.raises(GermError, match="reproducible"):
        lim.emergence(fresh, lim.additive(std=1.0), at=X0, n_samples=10_000, seed=0)


def test_random_function_needs_sampling():
    rf = lim.RandomFunction(simulator, estimand="path")
    with pytest.raises(InputError, match="sampling"):
        lim.emergence(rf, lim.additive(std=1.0), at=X0, method="quadrature")


def test_common_randomness_bounds_the_quotient():
    """With the same ω in x and x̃, the quotient stays near 4.5; independent ω would give about 1/s."""
    r = _quiet(lim.RandomFunction(simulator, estimand="path"), lim.additive(std=1.0), at=X0, n_samples=20_000, seed=4)
    assert max(res.second_moment_rate for res in r.results) < 10.0


def test_evaluations_are_counted():
    r = _quiet(lim.RandomFunction(simulator, estimand="path"), lim.additive(std=1.0), at=X0, n_samples=10_000, seed=5)
    # 4 scales × 10 000 perturbed points, the references F(x, ω) of the 5 000 pairs (the same ω at every scale), and
    # one more call of the references to check reproducibility
    assert r.n_evaluations == 4 * 10_000 + 2 * 5_000
