"""G23: BiasOperator.from_inputs(xs).apply(φ, at=values) == φ(*xs).bias and .gamma(φ, ψ, ...) ==
ec.gamma(φ(*xs), ψ(*xs)) (random compositions, 1e-12).
G24: summary(scale=s) has variance s·Γ, bias s·A, std √(s·Γ) (random s, 1e-15)."""

import math
import random

import numpy as np
import pytest

import errorcalculus as ec
from _helpers import SYMBOLS3, random_setup, random_tree


@pytest.mark.parametrize("k", range(60))
def test_g23(k):
    rng = random.Random(60_000 + k)
    tp = random_tree(rng, SYMBOLS3, rng.randint(2, 5))
    tq = random_tree(rng, SYMBOLS3, rng.randint(2, 5))
    m, xs, vals, C, b = random_setup(k)
    phi = lambda *z: tp.fun(list(z))  # noqa: E731
    psi = lambda *z: tq.fun(list(z))  # noqa: E731
    L = ec.BiasOperator.from_inputs(xs)
    F, G = phi(*xs), psi(*xs)
    if not isinstance(F, ec.Quantity) or not isinstance(G, ec.Quantity):
        return
    got = L.apply(phi, at=vals)
    scale = abs(F.bias) + F.gamma + max(abs(F.sharp.get(s, 0.0)) for s in m.sources) * np.max(np.abs(b))
    assert abs(got - F.bias) <= 1e-12 * scale
    gg = L.gamma(phi, psi, at=vals)
    assert abs(gg - ec.gamma(F, G)) <= 1e-12 * math.sqrt(F.gamma * G.gamma)
    gv = L.gamma_via_bias(phi, psi, at=vals)
    assert abs(gv - ec.gamma(F, G)) <= 1e-12 * (abs((F * G).bias) + abs(F.value * G.bias) + abs(G.value * F.bias))


def test_g23_not_input():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1)
    with pytest.raises(ec.NotAnInputError):
        ec.BiasOperator.from_inputs([x, x * 2])
    assert ec.BiasOperator.from_inputs([x]).apply(lambda t: 3.0, at=[1.0]) == 0.0


def test_g23_callable_coefficients():
    L = ec.BiasOperator(drift=lambda w: np.array([w[0], 0.0]), diffusion=lambda w: np.diag([1.0, w[1] ** 2]),
                        dimension=2)
    # L(x y) at (2, 3): drift·∇ + ½ tr(D H) = 2·3 + 0 + ½·(0) = 6
    assert L.apply(lambda a, b: a * b, at=[2.0, 3.0]) == pytest.approx(6.0, rel=1e-15, abs=0.0)
    assert L.gamma(lambda a, b: a + b, at=[2.0, 3.0]) == pytest.approx(1.0 + 9.0, rel=1e-15, abs=0.0)
    with pytest.raises(ec.CovarianceError):
        ec.BiasOperator(drift=[0.0, 0.0], diffusion=[[1.0, 2.0], [2.0, 1.0]], dimension=2)


@pytest.mark.parametrize("seed", range(50))
def test_g24_scale(seed):
    rs = np.random.default_rng(seed)
    m = ec.Model(order=2)
    x = m.input(rs.normal(), std=rs.uniform(0.01, 1.0), bias=rs.normal() * 0.1)
    y = m.input(rs.normal(), std=rs.uniform(0.01, 1.0))
    q = ec.sin(x) * y + x**2
    s = float(10 ** rs.uniform(-8, 2))
    summ = q.summary(scale=s)
    assert abs(summ.variance - s * q.gamma) <= 1e-15 * s * q.gamma
    assert abs(summ.bias - s * q.bias) <= 1e-15 * abs(s * q.bias)
    assert abs(summ.std - math.sqrt(s * q.gamma)) <= 1e-15 * math.sqrt(s * q.gamma)
    assert summ.corrected_value == q.value + summ.bias
    assert summ.scale == s and summ.order == 2 and summ.assumed_zero_bias == ("x1",)
    with pytest.raises(ec.InputError):
        q.summary(scale=-1.0)


def test_g24_array_summary():
    m = ec.Model(order=1)
    a = m.input_array([1.0, 2.0], std=[0.1, 0.2])
    s = a.summary(scale=4.0)
    assert [t.std for t in s] == pytest.approx([0.2, 0.4], rel=1e-15, abs=0.0)
