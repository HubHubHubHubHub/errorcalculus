"""G21: any operation between quantities of two models raises ModelMismatchError; == returns False.
G22: a model and its quantities, pickled together, reload with the same values, sharps, biases (bit for bit) and
remain combinable."""

import pickle

import numpy as np
import pytest

import errorcalculus as ec


@pytest.fixture
def two():
    m1, m2 = ec.Model(order=2), ec.Model(order=2)
    return m1.input(1.0, std=0.1), m2.input(1.0, std=0.1), m1, m2


OPS = [
    lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a, b: a / b, lambda a, b: a ** b,
    lambda a, b: a < b, lambda a, b: ec.atan2(a, b), lambda a, b: ec.hypot(a, b), lambda a, b: ec.gamma(a, b),
    lambda a, b: ec.gamma_via_bias(a, b), lambda a, b: ec.covariance_matrix([a, b]), lambda a, b: ec.array([a, b]),
    lambda a, b: ec.BiasOperator.from_inputs([a, b]),
]


@pytest.mark.parametrize("op", OPS)
def test_g21_mismatch(two, op):
    x, y, *_ = two
    with pytest.raises(ec.ModelMismatchError):
        op(x, y)


def test_g21_arrays_and_eq(two):
    x, y, m1, m2 = two
    a1 = m1.input_array([1.0, 2.0], std=0.1)
    a2 = m2.input_array([1.0, 2.0], std=0.1)
    for op in (lambda a, b: a + b, lambda a, b: a * b, lambda a, b: a @ b, lambda a, b: np.stack([a, b]),
               lambda a, b: a + y):
        with pytest.raises(ec.ModelMismatchError):
            op(a1, a2)
    assert (x == y) is False
    assert (x != y) is True
    assert not (a1 == a2).any()
    assert x == x * 1.0 and x != x + 1e-3


def test_g22_pickle_roundtrip():
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(1.0, std=0.1, bias=0.01, name="x")
    c = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]], group="c")
    a = m.input_array([3.0, 4.0], std=0.2, name="a")
    q = ec.exp(x) * c[0] + ec.sin(c[1])
    qa = a * q + a.sum()
    m2, x2, c2, a2, q2, qa2 = pickle.loads(pickle.dumps((m, x, c, a, q, qa)))
    assert x2 is m2.inputs[0] and c2[1] is m2.inputs[2] and a2[0] is m2.inputs[3]
    assert q2.value == q.value and dict(q2.sharp) == dict(q.sharp) and q2.bias == q.bias
    assert ec.contributions(q2, kind="bias") == ec.contributions(q, kind="bias")
    assert q2.summary() == q.summary()
    assert np.array_equal(qa2.values, qa.values) and np.array_equal(qa2.bias, qa.bias)
    r = q2 + x2 * a2[1]
    r0 = q + x * a[1]
    assert r.value == r0.value and dict(r.sharp) == dict(r0.sharp) and r.bias == r0.bias
    with pytest.raises(ec.ModelMismatchError):
        q2 + q
    # only q pickled: its model comes along
    q3 = pickle.loads(pickle.dumps(q))
    assert q3.model is not m and q3.value == q.value
