"""G7: order 1 and order 2 give the same value and the same sharp, bit for bit (scalars and arrays)."""

import random

import numpy as np
import pytest

import errorcalculus as ec
from _helpers import SYMBOLS3, random_setup, random_tree


@pytest.mark.parametrize("k", range(100))
def test_g07_scalar_compositions(k):
    rng = random.Random(20_000 + k)
    tree = random_tree(rng, SYMBOLS3, rng.randint(3, 6))
    _, xs1, *_ = random_setup(k, order=1)
    _, xs2, *_ = random_setup(k, order=2)
    q1, q2 = tree.fun(xs1), tree.fun(xs2)
    if not isinstance(q1, ec.Quantity):
        assert not isinstance(q2, ec.Quantity) and float(q1) == float(q2)
        return
    assert q1.value == q2.value
    assert dict(q1.sharp) == dict(q2.sharp)
    with pytest.raises(ec.FirstOrderError):
        q1.bias


@pytest.mark.parametrize("seed", range(10))
def test_g07_arrays_and_linalg(seed):
    rs = np.random.default_rng(seed)
    vals = rs.uniform(0.5, 2.0, (3, 3))
    sds = rs.uniform(0.01, 0.2, (3, 3))
    out = []
    for order in (1, 2):
        m = ec.Model(order=order)
        a = m.input_array(vals, std=sds)
        r = ec.exp(a / 3) @ a + np.sqrt(a) * a.T - a ** 1.5
        d = ec.linalg.det(a)
        x = ec.linalg.solve(a, a[:, 0])
        out.append((r, d, x))
    (r1, d1, x1), (r2, d2, x2) = out
    assert np.array_equal(r1.values, r2.values)
    assert np.array_equal(r1._S, r2._S) and np.array_equal(r1._sup, r2._sup)
    assert d1.value == d2.value and dict(d1.sharp) == dict(d2.sharp)
    assert np.array_equal(x1.values, x2.values) and np.array_equal(x1._S, x2._S)


def test_g07_wrap_same_sharp():
    f = ec.wrap(lambda a, b: a * np.sin(b) + b ** 2)
    res = []
    for order in (1, 2):
        m = ec.Model(order=order)
        a, b = m.input(1.2, std=0.1), m.input(0.7, std=0.2)
        res.append(f(a, b))
    assert res[0].value == res[1].value and dict(res[0].sharp) == dict(res[1].sharp)
