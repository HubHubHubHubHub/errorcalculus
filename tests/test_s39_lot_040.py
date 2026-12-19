"""The closed real-engine 0.4.0 lot: minimal defects and unchanged neighbours."""
import math
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus._core import _binary
from errorcalculus._array import _engine


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("power", [1000, 1022, 1023])
@pytest.mark.parametrize("h", [(0, 1, 0), (1, 1, -1), (1, -1, 1)])
def test_r7_curvature(bb, power, h):
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(0., std=.5, bias=0.)
    y = -x
    d = tuple(float(v) * 2.**power for v in h)
    expected = float(Fraction(d[0]) / 8 - Fraction(d[1]) / 4 + Fraction(d[2]) / 8)
    scalar = _binary(x, y, 0., 0., 0., *d)
    dense = _engine(ec.array([x]), ec.array([y]), np.array([0.]), 0., 0., *d)
    assert scalar.bias.hex() == expected.hex()
    assert float(dense.bias[0]).hex() == expected.hex()
    # Finite neighbours keep precisely the historical order of arithmetic.
    old = d[0] * .25 + 2. * d[1] * -.25 + d[2] * .25
    if math.isfinite(old):
        assert scalar.bias.hex() == (0. + .5 * old).hex()


def test_r7_true_overflow_stays_named():
    m = ec.Model(order=2)
    x = m.input(0., std=2., bias=0.)
    with pytest.raises(ec.NonFiniteError):
        _binary(x, x, 0., 0., 0., 2.**1023, 2.**1023, 2.**1023)


@pytest.mark.parametrize("bb", [False, True])
def test_r7_constant_second_operand_and_mixed_array(bb):
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(0., std=1., bias=0.) + m.input(0., std=1., bias=0.)
    zero = 0. * x
    result = _engine(ec.array([x, x]), ec.array([zero, zero]), np.zeros(2), 0., 0.,
                     np.array([2.**1023, 2.]), 0., 0.)
    assert result.bias.tolist() == [2.**1023, 2.]
    assert result[1] == _binary(x, zero, 0., 0., 0., 2., 0., 0.)


def test_complex_refusal_advice_matches_context():
    from errorcalculus.compare import _scalar_output
    from errorcalculus._real import real_array
    with pytest.raises(ec.ComparisonError, match="complex_output=True") as caught:
        _scalar_output(1j, "test")
    assert "complex_input" not in str(caught.value)
    with pytest.raises(ec.InputError) as caught:
        real_array(1j, "a covariance")
    assert "complex_input" not in str(caught.value)
    with pytest.raises(ec.InputError, match="Model.complex_input"):
        ec.Model(order=1).input(1j, std=1.)
    assert real_array([1., -0.], "values").tobytes() == np.array([1., -0.]).tobytes()
