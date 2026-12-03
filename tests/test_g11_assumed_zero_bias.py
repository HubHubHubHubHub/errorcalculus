"""G11: assumed_zero_bias lists exactly the groups without a declared bias on which q depends (structural
dependency); require_bias=True raises MissingBiasError."""

import numpy as np
import pytest

import errorcalculus as ec


@pytest.fixture
def model():
    m = ec.Model(order=2)
    a = m.input(1.0, std=0.1, name="a")                 # bias not declared: assumed zero
    b = m.input(2.0, std=0.2, bias=0.0, name="b")       # declared 0: not marked
    c = m.input(3.0, std=0.3, bias=0.05, name="c")      # declared
    k = m.input(4.0, std=0.0, name="k")                 # exact constant: nothing to report
    p = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]], group="p")   # assumed zero
    return m, a, b, c, k, p


def azb(q):
    return q.summary().assumed_zero_bias


def test_g11_inputs(model):
    _, a, b, c, k, p = model
    assert azb(a) == ("a",)
    assert azb(b) == () and azb(c) == () and azb(k) == ()
    assert azb(p[0]) == ("p",) and azb(p[1]) == ("p",)


def test_g11_propagation(model):
    _, a, b, c, k, p = model
    assert azb(b * c + k) == ()
    assert azb(a * b) == ("a",)
    assert azb(ec.exp(a) + p[1] * c) == ("a", "p")
    assert azb(a - a) == ("a",)  # structural: x − x keeps the group of x
    s = str((a * b).summary())
    assert "assumed zero" in s and "a" in s


def test_g11_arrays(model):
    m, a, b, c, k, p = model
    arr = ec.array([a, b, c])
    y = arr * 2.0
    assert [azb(q) for q in y] == [("a",), (), ()]
    z = ec.array([[a, b], [c, k]]) @ ec.array([[b, b], [c, c]])
    assert [s.assumed_zero_bias for s in z.summary()] == [("a",), ("a",), (), ()]
    assert azb(y.sum()) == ("a",)


def test_g11_linalg(model):
    m, a, b, c, k, p = model
    M = ec.array([[a + 2, b], [c, k]])
    x = ec.linalg.solve(M, np.array([1.0, 2.0]))
    assert [s.assumed_zero_bias for s in x.summary()] == [("a",), ("a",)]
    assert azb(ec.linalg.det(M)) == ("a",)


def test_g11_require_bias():
    m = ec.Model(order=2, require_bias=True)
    with pytest.raises(ec.MissingBiasError):
        m.input(1.0, std=0.1)
    with pytest.raises(ec.MissingBiasError):
        m.input_array([1.0, 2.0], std=0.1)
    with pytest.raises(ec.MissingBiasError):
        m.correlated([1.0, 2.0], cov=np.eye(2))
    x = m.input(1.0, std=0.1, bias=0.0)
    assert azb(x) == ()
    assert len(m.inputs) == 1  # the refused declarations registered nothing
