"""A quantity as the magnitude of a pint quantity (the page for users of uncertainties)."""

import math

import pytest

import errorcalculus as ec

pytestmark = pytest.mark.parity


@pytest.mark.parametrize("order", [1, 2])
def test_a_quantity_is_the_magnitude_of_a_pint_quantity(order):
    ureg = pytest.importorskip("pint").UnitRegistry()
    m = ec.Model(order=order)
    d, t = m.input(2.0, std=0.1, name="d"), m.input(3.0, std=0.2, name="t")
    v = (d * ureg.m / (t * ureg.s)).to("km/h")
    assert isinstance(v.magnitude, ec.Quantity) and v.units == ureg("km/h").units
    assert v.magnitude.value == pytest.approx(2.4, rel=1e-15)
    assert v.magnitude.std == pytest.approx(2.4 * math.hypot(0.1 / 2, 0.2 / 3), rel=1e-14)
    assert ec.covariance_matrix([v.magnitude, d])[0, 1] == pytest.approx(1.2 * 0.1**2, rel=1e-14)
    if order == 2:
        assert v.magnitude.bias == pytest.approx(2.4 * (0.2 / 3) ** 2, rel=1e-14)
    s = d * ureg.m + 100 * t * ureg.cm
    assert s.to("m").magnitude.std == pytest.approx(math.hypot(0.1, 0.2), rel=1e-14)
