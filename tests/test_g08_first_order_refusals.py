"""G8: at order 1, bias, contributions(kind="bias"), input(bias=...), gamma_via_bias and BiasOperator.from_inputs
raise FirstOrderError (and so do require_bias / bias_breakdown in the model)."""

import numpy as np
import pytest

import errorcalculus as ec


@pytest.fixture
def first():
    m = ec.Model(order=1)
    return m, m.input(1.0, std=0.1), m.input(2.0, std=0.2)


def test_g08_bias(first):
    _, x, y = first
    with pytest.raises(ec.FirstOrderError):
        (x * y).bias


def test_g08_contributions(first):
    _, x, y = first
    with pytest.raises(ec.FirstOrderError):
        ec.contributions(x * y, kind="bias")
    assert ec.contributions(x * y) == pytest.approx({"x0": 4.0 * 0.01, "x1": 1.0 * 0.04})


def test_g08_input_bias(first):
    m, *_ = first
    with pytest.raises(ec.FirstOrderError):
        m.input(1.0, std=0.1, bias=0.0)
    with pytest.raises(ec.FirstOrderError):
        m.input_array([1.0, 2.0], std=0.1, bias=0.0)
    with pytest.raises(ec.FirstOrderError):
        m.correlated([1.0, 2.0], cov=np.eye(2), bias=[0.0, 0.0])


def test_g08_gamma_via_bias(first):
    _, x, y = first
    with pytest.raises(ec.FirstOrderError):
        ec.gamma_via_bias(x, y)


def test_g08_from_inputs(first):
    _, x, y = first
    with pytest.raises(ec.FirstOrderError):
        ec.BiasOperator.from_inputs([x, y])


def test_g08_array_bias(first):
    m, *_ = first
    a = m.input_array([1.0, 2.0], std=0.1)
    with pytest.raises(ec.FirstOrderError):
        a.bias


def test_g08_model_options():
    with pytest.raises(ec.FirstOrderError):
        ec.Model(order=1, require_bias=True)
    with pytest.raises(ec.FirstOrderError):
        ec.Model(order=1, bias_breakdown=True)


def test_g08_summary_first_order(first):
    _, x, _ = first
    s = x.summary(scale=4.0)
    assert s.order == 1 and s.bias is None and s.corrected_value is None and s.assumed_zero_bias == ()


@pytest.mark.parametrize("order", [0, 3, 1.0, True, "2"])
def test_model_order_invalid(order):
    with pytest.raises(ec.ModelError):
        ec.Model(order=order)
