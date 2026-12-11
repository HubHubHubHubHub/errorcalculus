"""Local signs through sin and tan, the value-only tracer at a point, the shared distance of the polar rules, the
derivative of a power that would overflow."""

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding as rnd
from errorcalculus.structures import FormEvaluation, Measure


def _atom(x):
    return FormEvaluation(Measure.atoms([x], [1.0]), lambda u, v, t: np.sum(u.grad(t) * v.grad(t), axis=0), core="C1",
                          quadrature=2)


# --- sin and tan keep the sign of their argument only near 0 ---------------------------------------------------------
@pytest.mark.parametrize("f, x", [
    (lambda x: x + np.arctan2(np.sin(x) - np.sin(0 * x + 4.0), -1.0), 4.0),     # sin x − sin 4 changes sign at 4
    (lambda x: x + np.arctan2(np.tan(x) - np.tan(0 * x + 2.0), -1.0), 2.0),
])
def test_a_cut_reached_through_sin_or_tan_is_refused(f, x):
    with pytest.raises(ec.NonDifferentiableError):
        _atom(x).energy(f)


def test_a_cut_reached_through_sin_of_two_variables_is_refused():
    with pytest.raises(ec.NonDifferentiableError):
        _atom((4.0, 4.0)).energy(lambda x, y: x + np.arctan2(np.sin(x) - np.sin(y), -1.0))


@pytest.mark.parametrize("g", [lambda x: np.sin(x * x), lambda x: np.sinh(x * x), lambda x: np.tan(x * x),
                               lambda x: np.arctan(x * x)])
def test_a_nonnegative_argument_at_zero_keeps_its_sign(g):
    e = _atom(0.0).energy(lambda x: x + np.arctan2(g(x), -1.0))          # g ≥ 0 near 0: no cut crossed
    assert e.value == 0.5 and e.status == "checked"


# --- the value-only tracer at a point ---------------------------------------------------------------------------------
def _branch(x, y):
    r = x * (1 - x) if x < 0.5 else x * (1 - x)
    return r * np.sqrt(y) + np.arctan2(x + 0.1, y + 0.1) + np.hypot(x, y) ** 1.5


@pytest.mark.parametrize("pt", [(0.3, 0.7), (0.8, 0.2), (0.25, 0.01)])
def test_the_value_tracer_gives_the_bounds_of_the_scalar_tracer(pt):
    t = rnd.trace(_branch, rnd.inputs(pt), 1)[0]
    v, e = rnd.trace_value(_branch, pt)
    assert v == t.v and e == t.e


def test_the_value_tracer_refuses_a_comparison_the_rounding_may_change():
    f = lambda x: (x * 3.0) / 3.0 if (x * 3.0) / 3.0 < 0.1 else x                      # noqa: E731
    assert rnd.trace(f, rnd.inputs((0.1,)), 1) is None
    assert rnd.trace_value(f, (0.1,)) is None


# --- the distance ρ: one primitive ----------------------------------------------------------------------------------
def test_polar_bounds_are_equal_on_arrays_and_on_scalars():
    f = lambda x, y: np.arctan2(x + 0.1, y + 0.1)                                     # noqa: E731
    rng = np.random.default_rng(20261211)
    X = np.vstack([[0.2561156569838144, 1.3764580262225814], rng.uniform(-2.0, 2.0, (200, 2))]).T
    v, e = rnd.trace_values(f, X)
    for k in range(X.shape[1]):
        t = rnd.trace(f, rnd.inputs(tuple(X[:, k])), 1)[0]
        assert v[k] == t.v and e[k] == t.e


# --- the derivative of x^y ------------------------------------------------------------------------------------------
def test_the_derivative_of_a_power_does_not_overflow_when_it_is_finite():
    t = rnd.trace(lambda x: x ** (0 * x + 1e-10), rnd.inputs([1e-310]), 1)[0]
    assert np.isfinite(t.g[0]) and np.isfinite(t.eg[0])
    assert t.g[0] == pytest.approx(9.999999286198678e299, rel=1e-12)
