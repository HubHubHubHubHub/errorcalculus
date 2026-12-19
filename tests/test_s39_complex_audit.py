"""Regression cases from the complex release audit."""
import math

import numpy as np
import pytest

import errorcalculus as ec


def pair():
    m = ec.Model(order=2)
    x = m.input(-1., std=.1, bias=0., name="x")
    return m, x, ec.complex_quantity(x, -0.), ec.complex_quantity(x, 1.)


@pytest.mark.parametrize("container", [list, tuple, lambda xs: object_array(xs)])
def test_mixed_operand_keeps_real_leaves_and_lower_cut(container):
    m, x, f, h = pair()
    a = ec.array([f, f])
    result = a + container([0., h])
    assert math.copysign(1., result[0].value.imag) == -1.
    assert ec.log(result[0]).value == -math.pi * 1j
    root = ec.sqrt(result[0])
    assert root.value == -1j
    assert root.imag.sharp["x"] == pytest.approx(.05)
    assert root.bias == pytest.approx(.00125j)
    assert result[1] == f + h
    # Explicit construction still promotes constants, while a real sequence does not.
    assert math.copysign(1., (a + ec.array([0., h]))[0].value.imag) == 1.
    assert (a + container([0., x]))[0] == f + 0.
    cut = m.complex_input(-1., variance=.01, pseudo_variance=0., bias=0.)
    powered = ec.array([cut, h]) ** container([2, h])
    assert powered[0] == cut ** 2
    assert powered[1] == h ** h


def object_array(xs):
    out = np.empty(len(xs), dtype=object)
    for i, x in enumerate(xs):
        out[i] = x
    return out


def test_mixed_equality_keeps_constant_and_leaf_models():
    m, x, f, h = pair()
    foreign = ec.Model(order=2).complex_input(2j, variance=1, pseudo_variance=0, bias=0)
    zero = ec.complex_quantity(0*x, 0.)
    a = ec.array([zero, zero])
    assert np.array_equal(a == [0., foreign], [True, False])
    assert np.array_equal(a == [0., zero], [True, True])
    with pytest.raises(ec.ModelMismatchError):
        a + [0., foreign]


def test_mixed_matrix_operand_keeps_absent_imaginary_parts():
    from errorcalculus._complex_array import _split
    m, x, f, h = pair()
    re, im, absent = _split([x, h], m)
    assert np.array_equal(absent, [True, False])
    assert re[0] == x
    assert im[1] == h.imag
    result = ec.array([[f, h]]) @ [x, h]
    expected = f*x + h*h
    assert result[0] == expected
