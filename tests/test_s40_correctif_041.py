"""0.4.1 corrections and unchanged neighbours."""
from fractions import Fraction
import math
import numpy as np
import pytest
import errorcalculus as ec


@pytest.mark.parametrize("container", [list, tuple, lambda x: np.array(x, dtype=object)])
@pytest.mark.parametrize("certified", [False, True])
def test_equality_mixed_large_integer(container, certified):
    m = ec.Model(order=2, certified=certified)
    a = m.input(1., std=.5)
    qa = ec.array([a, 2.])
    for leaf in [10**400, None, 3., 2.]:
        rhs = container([a, leaf])
        expected = [bool(a == a), bool(qa[1] == leaf)]
        for lhs, other in [(qa, rhs), (rhs, qa)]:
            assert np.asarray(lhs == other).tolist() == expected
            assert np.asarray(lhs != other).tolist() == [not v for v in expected]
    rhs = container([10**400, 2.])
    assert np.asarray(qa == rhs).tolist() == [False, True]
    assert np.asarray(rhs != qa).tolist() == [True, False]


@pytest.mark.parametrize("certified", [False, True])
def test_equality_real_object_scalar(certified):
    m = ec.Model(order=2, certified=certified)
    a = m.input(1., std=.5)
    for qa in [ec.array([a, 2.]), ec.array(np.array(a * 0. + 2., dtype=object))]:
        for rhs in [Fraction(2), Fraction(1, 3), 2., 10**400]:
            expected = np.array([bool(q == rhs) for q in np.asarray(qa.tolist(), dtype=object).flat])
            expected = expected.reshape(qa.shape)
            for lhs, other in [(qa, rhs), (rhs, qa)]:
                assert np.array_equal(lhs == other, expected)
                assert np.array_equal(lhs != other, ~expected)


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_binary_number_recovery(bb, reverse):
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(0., std=2.**512, bias=0., name="x")
    t = 2.**1023
    args = (t, x) if reverse else (x, t)
    q = ec.hypot(*args)
    expected = float(Fraction(2.**512)**2 / (2 * Fraction(t)))
    assert q.bias.hex() == expected.hex()
    if bb:
        assert ec.contributions(q, kind="bias") == {"x": expected}


@pytest.mark.parametrize("xv,p", [(1. - 2.**-53, 750. * 2.**53), (1. + 2.**-52, -375. * 2.**53), (-.5, 1077.)])
def test_power_lost_derivatives(xv, p):
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 100
        x, power = Decimal(xv), Decimal(p)
        d1 = float(power * x ** (int(p) - 1))
        d2 = float(power * (power - 1) * x ** (int(p) - 2))
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(xv, std=1., bias=0., name="x")
    for q in [x ** p, (ec.array([x]) ** p)[0]]:
        assert math.isclose(q.sharp["x"], d1, rel_tol=2e-14, abs_tol=2.**-1074)
        assert math.isclose(q.bias, d2 / 2., rel_tol=2e-14, abs_tol=2.**-1074)


def test_power_ordinary_neighbours():
    from errorcalculus import _rules
    x = np.array([1e103, 1e300, 1e-160, 1e-150, 2., -2., .5, 1.])
    p = np.array([-1., .5, 3., 3., 2., 3., 2.**60, 2.**60])
    with np.errstate(all="ignore"):
        old = _rules.pow_number(x, p)
        new = _rules.pow_number_scaled(x, p)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(old, new))


@pytest.mark.parametrize("reverse", [False, True])
def test_binary_number_finite_neighbours(reverse):
    m = ec.Model(order=2)
    # Both functions, both constant positions: the finite historical unary formula.
    for fun in [ec.hypot, ec.atan2]:
        u = m.input(2., std=.125, bias=.25)
        from errorcalculus import _rules
        vals = (3., 2.) if reverse else (2., 3.)
        f, fx, fy, fxx, fxy, fyy = _rules.BINARY[fun.__name__](*map(np.float64, vals))
        d1, d2 = (fy, fyy) if reverse else (fx, fxx)
        expected = float(d1) * .25 + .5 * float(d2) * (.125 * .125)
        q = fun(3., u) if reverse else fun(u, 3.)
        assert q.bias.hex() == expected.hex()


def test_binary_number_true_overflow_keeps_refusal():
    m = ec.Model(order=2)
    x = m.input(1., std=2.**600, bias=0.)
    for fun in [ec.atan2, ec.hypot]:
        with pytest.raises(ec.NonFiniteError, match="Γ is not finite "):
            fun(x, 1.)


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("shape", [None, (), (1,)])
def test_recovered_negative_zero(bb, shape):
    m = ec.Model(order=2, bias_breakdown=bb)
    u = m.input(1., std=2.**512, bias=0., name="u")
    for exponent in [-537, -536, -530]:
        w = m.input(0., std=2.**exponent, bias=0.)
        x, y = u + w, u
        if shape is not None:
            x = ec.array(np.array(x, dtype=object).reshape(shape))
            y = ec.array(np.array(y, dtype=object).reshape(shape))
        q = ec.atan2(x, y)
        from errorcalculus import _rules
        fxx = float(_rules.atan2(np.float64(1.), np.float64(1.))[3])
        oracle = float(Fraction(fxx) * Fraction(2.**exponent)**2 / 2)
        assert float(np.asarray(q.bias).flat[0]).hex() == oracle.hex()


def test_finite_subnormal_half_breakdown():
    from errorcalculus._core import _binary
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(0., std=2.**500, bias=0., name="x")
    for d in [2.**-1074, 2.**-1073, 2.**-1072]:
        q = _binary(x, x, 0., 0., 0., d, 0., 0.)
        expected = float(Fraction(d) * Fraction(2.**500)**2 / 2)
        assert q.bias.hex() == expected.hex()
        assert ec.contributions(q, kind="bias") == {"x": expected}
