"""ou_semigroup on N(m, σ²): P_τ f(x) = E f(m + e^{−τ/2}(x − m) + σ√(1 − e^{−τ}) Z), coordinate by coordinate.

The default (mean 0, std 1) is the published path, unchanged bit for bit."""

import math
import warnings

import numpy as np
import pytest

from errorcalculus import limits as lim
from errorcalculus.errors import InputError, LimitWarning


def test_default_arguments_change_nothing():
    f = lambda x: np.sin(x) + x ** 2
    for at in (0.0, 0.7, -2.5):
        assert lim.ou_semigroup(f, tau=0.3, at=at) == lim.ou_semigroup(f, tau=0.3, at=at, mean=0.0, std=1.0)
    g = lambda X: X[0] * X[1] + np.cos(X[1])
    assert lim.ou_semigroup(g, tau=1.1, at=[0.2, -0.4]) == lim.ou_semigroup(g, tau=1.1, at=[0.2, -0.4], mean=0.0,
                                                                            std=[1.0, 1.0])


@pytest.mark.parametrize("m,s,lam,tau,x", [(1.0, 2.0, 0.5, 0.3, 1.75), (-3.0, 0.25, 2.0, 1.0, -2.0),
                                           (10.0, 5.0, -0.1, 0.05, 0.0)])
def test_mehler_formula_on_exponentials(m, s, lam, tau, x):
    r = math.exp(-tau / 2)
    exact = math.exp(lam * (m + r * (x - m)) + lam ** 2 * s ** 2 * (1 - r * r) / 2)
    assert lim.ou_semigroup(lambda u: np.exp(lam * u), tau=tau, at=x, mean=m, std=s) == pytest.approx(
        exact, rel=1e-12, abs=0)


def test_vector_mean_and_std():
    m, s = np.array([1.0, -2.0]), np.array([0.5, 3.0])
    tau, x = 0.8, np.array([0.3, 1.0])
    r = math.exp(-tau / 2)
    # f = x₀ x₁ : P_τ f = Π (mᵢ + r(xᵢ − mᵢ)) (independent coordinates)
    exact = (m[0] + r * (x[0] - m[0])) * (m[1] + r * (x[1] - m[1]))
    assert lim.ou_semigroup(lambda X: X[0] * X[1], tau=tau, at=x, mean=m, std=s) == pytest.approx(exact, rel=1e-13,
                                                                                                  abs=1e-15)


@pytest.mark.parametrize("kw", [{"std": 0.0}, {"std": -1.0}, {"std": math.inf}, {"mean": math.nan},
                                {"mean": [0.0, 1.0]}, {"std": [1.0, 2.0, 3.0]}])
def test_refusals(kw):
    with pytest.raises(InputError):
        lim.ou_semigroup(lambda x: x, tau=0.5, at=0.3, **kw)


def test_the_check_with_half_the_nodes_still_warns():
    with pytest.warns(LimitWarning):
        lim.ou_semigroup(lambda x: np.cos(40 * x), tau=1.0, at=0.0, mean=1.0, std=2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lim.ou_semigroup(lambda x: x ** 4, tau=1.0, at=0.0, mean=1.0, std=2.0)
