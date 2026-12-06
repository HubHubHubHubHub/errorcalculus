"""Empty sums in the certified mode are exact zeros, whatever the NumPy version.

Products of integer (object) arrays over an empty axis are filled with None by NumPy < 1.25 and with 0 by later
versions. The certified mode must not depend on that: inputs without any source of error (an empty sum over the
sources) and products with an empty inner axis give zeros. The CI job with NumPy 1.24 runs these tests."""
import numpy as np

import errorcalculus as ec


def test_certified_solve_with_exact_inputs_and_the_bias():
    c = ec.Model(order=2, certified=True)
    q = ec.linalg.solve([[2.0, 1.0], [1.0, 3.0]], c.input_array([1.0, -0.0], std=0.0, bias=0.0))
    assert np.array_equal(q.values, np.linalg.solve([[2.0, 1.0], [1.0, 3.0]], [1.0, 0.0]))
    assert np.all(np.asarray(q.bias) == 0.0)


def test_certified_matmul_without_sources_and_with_the_bias():
    c = ec.Model(order=2, certified=True)
    a = c.input_array([[1.0, 2.0], [3.0, 4.0]], std=0.0, bias=0.0)
    b = c.input_array([[0.5], [-1.0]], std=0.0, bias=0.0)
    r = a @ b
    assert np.array_equal(r.values, [[-1.5], [-2.5]])
    assert np.all(np.asarray(r.bias) == 0.0)


def test_certified_matmul_over_an_empty_inner_axis_is_zero():
    c = ec.Model(order=2, certified=True)
    a = c.input_array(np.zeros((2, 0)), std=0.0, bias=0.0)
    b = c.input_array(np.zeros((0, 3)), std=0.0, bias=0.0)
    r = a @ b
    assert r.values.shape == (2, 3)
    assert np.all(r.values == 0.0)
    assert np.all(np.asarray(r.bias) == 0.0)
