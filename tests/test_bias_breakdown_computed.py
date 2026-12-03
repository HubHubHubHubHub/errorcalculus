"""G10, continued: the split of the bias by source of operations applied to computed quantities, which already carry a
curvature. Closed forms: x = 2, σ = 0.3, b = 0.02, so that u = x² has the curvature σ² = 0.09 and the drift 2xb = 0.08."""

import math

import numpy as np
import pytest

import errorcalculus as ec


def inputs():
    m = ec.Model(order=2, bias_breakdown=True)
    return m.input(2.0, std=0.3, bias=0.02, name="x"), m.input(3.0, std=0.2, bias=-0.01, name="y")


def check(q, value, parts):
    got = ec.contributions(q, kind="bias", by="source")
    assert q.value == pytest.approx(value, rel=1e-13, abs=0.0)
    assert q.bias == pytest.approx(math.fsum(parts.values()), rel=1e-13, abs=0.0)
    for key in set(got) | set(parts):
        assert got.get(key, 0.0) == pytest.approx(parts.get(key, 0.0), rel=1e-13, abs=1e-15)


X4 = {"x": 2.16, "x:bias": 0.64}              # x⁴: ½ 12x² σ², 4x³ b
X2_TIMES_3 = {"x": 0.27, "x:bias": 0.24}


def test_matmul():
    x, y = inputs()
    u, three = ec.array([x * x]), np.array([3.0])
    check(u @ three, 12.0, X2_TIMES_3)
    check(three @ u, 12.0, X2_TIMES_3)
    check(u @ u, 16.0, X4)
    check(u @ ec.array([y * y]), 36.0, {"x": 0.81, "x:bias": 0.72, "y": 0.16, "y:bias": -0.24})


def test_wrap():
    x, _ = inputs()
    check(ec.wrap(lambda t: 3 * t, gradient=lambda t: [3.0], hessian=lambda t: [[0.0]])(x * x), 12.0, X2_TIMES_3)
    check(ec.wrap(lambda t: t * t, gradient=lambda t: [2 * t], hessian=lambda t: [[2.0]])(x * x), 16.0, X4)


@pytest.mark.parametrize("name, factor", [("sum", 1.0), ("mean", 0.5)])
def test_reductions(name, factor):
    x, y = inputs()
    parts = {"x": 0.09, "x:bias": 0.08, "y": 0.04, "y:bias": -0.06}
    check(getattr(ec.array([x * x, y * y]), name)(), 13.0 * factor, {k: factor * v for k, v in parts.items()})


@pytest.mark.parametrize("join", [np.stack, np.concatenate])
def test_joins(join):
    x, _ = inputs()
    u = ec.array([x * x])
    for q in join([u, u]).ravel().tolist():
        check(q, 4.0, {"x": 0.09, "x:bias": 0.08})


def test_inv():
    x, _ = inputs()                           # x⁻²: ½ 6x⁻⁴ σ², −2x⁻³ b
    check(ec.linalg.inv(ec.array([[x * x]]))[0, 0], 0.25, {"x": 0.016875, "x:bias": -0.005})
