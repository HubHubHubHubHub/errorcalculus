"""G10: contributions. Σ variance = Γ[q] (1e-14); with bias_breakdown, Σ bias = A[q] (1e-12); by group,
variance = ∇Fᵀ C_g ∇F and curvature = ½ tr(∇²F · C_g) (symbolic oracle, 1e-12)."""

import math
import random

import numpy as np
import pytest

import errorcalculus as ec
from _helpers import SYMBOLS3, oracle, random_setup, random_tree


@pytest.mark.parametrize("k", range(60))
def test_g10(k):
    rng = random.Random(40_000 + k)
    tree = random_tree(rng, SYMBOLS3, rng.randint(2, 5))
    m, xs, vals, C, b = random_setup(k, bias_breakdown=True)
    q = tree.fun(xs)
    if not isinstance(q, ec.Quantity):
        return
    F, g, H = oracle(tree, 3, vals)
    # sums
    var_g = ec.contributions(q)
    var_s = ec.contributions(q, by="source")
    assert abs(math.fsum(var_g.values()) - q.gamma) <= 1e-14 * q.gamma
    assert abs(math.fsum(var_s.values()) - q.gamma) <= 1e-14 * q.gamma
    bias_g = ec.contributions(q, kind="bias")
    bias_s = ec.contributions(q, by="source", kind="bias")
    A_scale = float(np.abs(g) @ np.abs(b) + 0.5 * np.sum(np.abs(H * C)))
    assert abs(math.fsum(bias_g.values()) - q.bias) <= 1e-12 * A_scale
    assert abs(math.fsum(bias_s.values()) - q.bias) <= 1e-12 * A_scale
    # by group, against the oracle: group "c" = inputs 0, 1; group "w" = input 2
    for gname, idx in (("c", [0, 1]), ("w", [2])):
        Cg = np.zeros((3, 3))
        Cg[np.ix_(idx, idx)] = C[np.ix_(idx, idx)]
        v_exp = g @ Cg @ g
        v_scale = np.abs(g) @ np.abs(Cg) @ np.abs(g)
        assert abs(var_g.get(gname, 0.0) - v_exp) <= 1e-12 * v_scale + 1e-300
        k_exp = 0.5 * np.sum(H * Cg)
        k_scale = 0.5 * np.sum(np.abs(H * Cg))
        assert abs(bias_g.get(gname, 0.0) - k_exp) <= 1e-12 * k_scale + 1e-300
        b_exp = sum(g[i] * b[i] for i in idx)
        b_scale = sum(abs(g[i] * b[i]) for i in idx)
        assert abs(bias_g.get(f"{gname}:bias", 0.0) - b_exp) <= 1e-12 * b_scale + 1e-300


def test_g10_not_tracked_and_keys():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.01, name="x")
    with pytest.raises(ec.NotTrackedError):
        ec.contributions(x * x, kind="bias")
    with pytest.raises(ec.InputError):
        ec.contributions(x, by="nothing")
    m2 = ec.Model(order=2, bias_breakdown=True)
    s = m2.input(2.0, std=0.0, bias=0.5, name="sys")
    y = m2.input(1.0, std=0.1, bias=0.0, name="y")
    q = s * y
    d = ec.contributions(q, kind="bias")
    assert set(d) == {"sys:bias"}  # y has a zero bias and no curvature in s·y: no key (exact zeros are pruned)
    assert d["sys:bias"] == pytest.approx(0.5 * 1.0)
    assert math.fsum(d.values()) == pytest.approx(q.bias, rel=1e-14, abs=0.0)


def test_g10_array_elementwise():
    m = ec.Model(order=2, bias_breakdown=True)
    a = m.input_array([1.0, 2.0], std=[0.1, 0.2], bias=[0.01, 0.02], name="a")
    y = ec.exp(a) * a.sum()
    d = ec.contributions(y)
    assert set(d) == {"a[0]", "a[1]"}
    assert np.allclose(d["a[0]"] + d["a[1]"], y.gamma, rtol=1e-14, atol=0)
    db = ec.contributions(y, kind="bias")
    assert np.allclose(sum(db.values()), y.bias, rtol=1e-12, atol=0)
