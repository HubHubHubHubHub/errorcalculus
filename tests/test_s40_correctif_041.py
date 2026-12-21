"""0.4.1 corrections and unchanged neighbours."""
from fractions import Fraction
import math
import warnings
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


@pytest.mark.parametrize("rhs", [2**53 + 1, np.int64(2**53 + 1), float("nan"), float("inf")])
@pytest.mark.parametrize("shape", [(), (1,), (2, 2)])
def test_certified_equality_preserves_numeric_refusals(rhs, shape):
    m = ec.Model(order=2, certified=True)
    q = ec.array(np.full(shape, m.input(float(2**53), std=0., bias=0.), dtype=object))
    error = ec.UncertifiedError if isinstance(rhs, (int, np.integer)) else ec.NonFiniteError
    for lhs, other in [(q, rhs), (rhs, q)]:
        # NumPy 1.x scalar operators announce, by a DeprecationWarning of NumPy itself, the refusal they then
        # propagate; the operator under test stays the same on every version.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "elementwise comparison failed", DeprecationWarning)
            with pytest.raises(error):
                lhs == other
            with pytest.raises(error):
                lhs != other


@pytest.mark.parametrize("container", [list, tuple, lambda x: np.array(x, dtype=object)])
def test_certified_mixed_fraction_retains_historical_leaf_comparison(container):
    m = ec.Model(order=2, certified=True)
    a = m.input(1., std=.5, bias=0.)
    q = ec.array([a, 2.])
    rhs = container([a, Fraction(1, 3)])
    expected = [bool(q[0] == a), bool(q[1] == Fraction(1, 3))]
    for lhs, other in [(q, rhs), (rhs, q)]:
        assert np.asarray(lhs == other).tolist() == expected
        assert np.asarray(lhs != other).tolist() == [not v for v in expected]


@pytest.mark.parametrize("shape", [None, (), (1,), (2, 2)])
def test_power_exact_shift_near_one(shape):
    from decimal import Decimal, localcontext
    xv, p = 1. + 187. * 2.**-52, -2.**54
    with localcontext() as ctx:
        ctx.prec = 120
        X, P = Decimal(xv), Decimal(p)
        sharp = float(P * X**(P - 1))
        bias = float(P * (P - 1) * X**(P - 2) / 2)
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(xv, std=1., bias=0., name="x")
    q = x**p if shape is None else ec.array(np.full(shape, x, dtype=object))**p
    leaves = [q] if shape is None else [q[ix] for ix in np.ndindex(shape)]
    for leaf in leaves:
        assert math.isclose(leaf.sharp["x"], sharp, rel_tol=2e-14, abs_tol=2.**-1074)
        assert math.isclose(leaf.bias, bias, rel_tol=2e-14, abs_tol=2.**-1074)


@pytest.mark.parametrize("shape", [None, (), (1,), (2, 2)])
@pytest.mark.parametrize("bb", [False, True])
def test_recovered_curvature_with_rounded_linear_zero(shape, bb):
    from errorcalculus import _rules
    m = ec.Model(order=2, bias_breakdown=bb)
    u = m.input(1., std=2.**512, bias=0.)
    w = m.input(0., std=2.**-540, bias=2.**-1074)
    x, y = u + w, u
    if shape is not None:
        x, y = [ec.array(np.full(shape, z, dtype=object)) for z in (x, y)]
    q = ec.atan2(x, y)
    _, fx, _, fxx, _, _ = _rules.atan2(np.float64(1.), np.float64(1.))
    expected = float(Fraction(float(fx))*Fraction(2.**-1074)
                     + Fraction(float(fxx))*Fraction(2.**-540)**2/2)
    assert all(float(v).hex() == expected.hex() for v in np.asarray(q.bias).flat)


@pytest.mark.parametrize("shape", [None, (), (1,), (2, 2)])
@pytest.mark.parametrize("bb", [False, True])
def test_power_recovery_does_not_add_refusal(shape, bb):
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(.5, std=2.**512, bias=0.)
    with np.errstate(all="ignore"):
        q = x**1077 if shape is None else ec.array(np.full(shape, x, dtype=object))**1077
    leaves = [q] if shape is None else [q[ix] for ix in np.ndindex(shape)]
    # The complete historical result is retained when unary contraction overflows.
    for leaf in leaves:
        assert leaf.value.hex() == leaf.bias.hex() == 0.0.hex()
        assert not leaf.sharp


def test_public_breakdown_zero_sign_is_not_promised():
    from pathlib import Path
    text = (Path(__file__).parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Public breakdown readings still omit zero coefficients" in text
    m = ec.Model(order=2, bias_breakdown=True)
    u = m.input(1., std=2.**512, bias=0., name="u")
    w = m.input(0., std=2.**-537, bias=0., name="w")
    q = ec.atan2(ec.array([u+w, u+128*w]), ec.array([u, u]))
    assert float(q.bias[0]).hex() == (-0.).hex()
    assert float(ec.contributions(q, kind="bias")["w"][0]).hex() == 0.0.hex()


@pytest.mark.parametrize("p", [2, 3, .5, -1])
@pytest.mark.parametrize("array", [False, True])
def test_ordinary_power_skips_recovery(monkeypatch, p, array):
    from errorcalculus import _rules
    def unexpected(*args, **kwargs):
        pytest.fail("ordinary derivatives must not enter recovery")
    monkeypatch.setattr(_rules, "pow_number_scaled", unexpected)
    m = ec.Model(order=2)
    x = m.input(1.25, std=.1, bias=0.)
    q = (ec.array([x]*1000) if array else x)**p
    assert np.all(np.isfinite(q.bias))


@pytest.mark.parametrize("bb", [False, True])
def test_hypot_extreme_nonzero_bias_fraction(bb):
    from errorcalculus import _rules
    m = ec.Model(order=2, bias_breakdown=bb)
    value, number, sharp, bias = 2.**700, 2.**701, 2.**674, 2.**670
    q = ec.hypot(m.input(value, std=sharp, bias=bias, name="x"), number)
    f, fx, _, fxx, _, _ = _rules.hypot(np.float64(value), np.float64(number))
    expected = float(Fraction(float(fx))*Fraction(bias) + Fraction(float(fxx))*Fraction(sharp)**2/2)
    assert q.value.hex() == float(f).hex()
    assert q.sharp["x"].hex() == float(Fraction(float(fx))*Fraction(sharp)).hex()
    assert math.isclose(q.bias, expected, rel_tol=2e-14, abs_tol=0.)


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("exponent", [500, 511])
def test_power_inexact_recovered_half_keeps_scalar_history(bb, exponent):
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(2., std=2.**exponent, bias=0., name="x")
    q = x**-1077
    assert q.value.hex() == q.bias.hex() == 0.0.hex()
    assert not q.sharp
    # The dense contraction halves after multiplication and can retain the result.
    d2 = 1077 * 1078 * Fraction(2)**-1079
    expected = float(d2 * Fraction(2.**exponent)**2 / 2)
    assert math.isclose(float((ec.array([x])**-1077).bias[0]), expected, rel_tol=2e-14)


@pytest.mark.parametrize("shape", [None, (), (2,), (2, 2)])
@pytest.mark.parametrize("order,bb", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("base,p", [(.5, 1078), (-.5, 1078), (.25, 540), (4., -540)])
def test_subnormal_power_derivatives_are_scaled_through_propagation(shape, bb, order, base, p):
    m = ec.Model(order=order, bias_breakdown=bb)
    x = m.input(base, std=2.**500, bias=0. if order == 2 else None, name="x")
    q = x**p if shape is None else ec.array(np.full(shape, x, dtype=object))**p
    leaves = [q] if shape is None else [q[ix] for ix in np.ndindex(shape)]
    d1 = p * Fraction(base)**(p - 1)
    d2 = p * (p - 1) * Fraction(base)**(p - 2)
    sharp = float(d1 * Fraction(2.**500))
    bias = float(d2 * Fraction(2.**500)**2 / 2)
    for leaf in leaves:
        if shape is None and order == 2 and base in (.25, 4.):
            # The used inexact half still keeps the complete historical result.
            assert not leaf.sharp and leaf.bias.hex() == 0.0.hex()
            continue
        assert math.isclose(leaf.sharp.get("x", 0.), sharp, rel_tol=2e-14, abs_tol=2.**-1074)
        if order == 2:
            assert math.isclose(leaf.bias, bias, rel_tol=2e-14, abs_tol=2.**-1074)
            if bb:
                assert math.isclose(ec.contributions(leaf, kind="bias")["x"], bias,
                                    rel_tol=2e-14, abs_tol=2.**-1074)


@pytest.mark.parametrize("shape", [None, (), (2,), (2, 2)])
@pytest.mark.parametrize("bb", [False, True])
def test_unused_inexact_half_does_not_discard_linear_bias(shape, bb):
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(2., std=0., bias=1., name="x")
    q = x**-1077 if shape is None else ec.array(np.full(shape, x, dtype=object))**-1077
    expected = float(-1077 * Fraction(2)**-1078)
    leaves = [q] if shape is None else [q[ix] for ix in np.ndindex(shape)]
    for leaf in leaves:
        assert not leaf.sharp
        assert leaf.bias.hex() == expected.hex()
        if bb:
            assert ec.contributions(leaf, kind="bias") == {"x:bias": expected}


def test_recovered_power_broadcast_preserves_ordinary_lanes():
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(.5, std=2.**500, bias=0., name="x")
    y = m.input(1.25, std=.1, bias=.25, name="y")
    q = ec.array([[x], [y]]) ** np.array([1078, 3])
    expected = float(1078 * Fraction(.5)**1077 * Fraction(2.**500))
    assert math.isclose(q[0, 0].sharp["x"], expected, rel_tol=2e-14)
    assert q[1, 1] == y**3
    assert q[0, 1] == x**3


@pytest.mark.parametrize("shape", [None, (), (2,), (2, 2)])
def test_recovered_power_retains_a_derivative_that_rounds_to_zero(shape):
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(4., std=0., bias=2.**500, name="x")
    q = x**-542 if shape is None else ec.array(np.full(shape, x, dtype=object))**-542
    expected = float(-542 * Fraction(4)**-543 * Fraction(2.**500))
    assert float(-542 * Fraction(4)**-543) == 0.
    for leaf in ([q] if shape is None else [q[ix] for ix in np.ndindex(shape)]):
        assert math.isclose(leaf.bias, expected, rel_tol=2e-14)
        assert math.isclose(ec.contributions(leaf, kind="bias")["x:bias"], expected, rel_tol=2e-14)


def test_nonzero_linear_cancellation_remains_a_documented_limit():
    from pathlib import Path
    text = (Path(__file__).parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "exact cancellation of nonzero linear terms" in text


@pytest.mark.parametrize("base,p", [(.5, 1076), (.5, 1077), (-.5, 1078), (2., -1076)])
@pytest.mark.parametrize("direction", [-1, 0, 1])
@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("shape", [None, (), (2,), (2, 2)])
def test_recovered_binary_power_cancellation_is_exact(base, p, direction, bb, shape):
    std = 2.**500
    b = float(-(p - 1) * Fraction(std)**2 / (2 * Fraction(base)))
    if direction:
        b = math.nextafter(b, math.copysign(math.inf, direction))
    d1 = p * Fraction(base)**(p - 1)
    d2 = p * (p - 1) * Fraction(base)**(p - 2)
    expected = float(d1 * Fraction(b) + d2 * Fraction(std)**2 / 2)
    if not direction:
        assert expected == 0.
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(base, std=std, bias=b, name="x")
    q = x**p if shape is None else ec.array(np.full(shape, x, dtype=object))**p
    for leaf in ([q] if shape is None else [q[ix] for ix in np.ndindex(shape)]):
        assert leaf.bias.hex() == expected.hex()
        assert leaf.sharp["x"].hex() == float(d1 * Fraction(std)).hex()
        if bb:
            parts = ec.contributions(leaf, kind="bias")
            assert parts["x:bias"].hex() == float(d1 * Fraction(b)).hex()
            assert parts["x"].hex() == float(d2 * Fraction(std)**2 / 2).hex()


@pytest.mark.parametrize("direction", [0, 1])
@pytest.mark.parametrize("shape", [None, (), (2,), (2, 2)])
def test_recovered_cancellation_in_existing_curvature(shape, direction):
    m = ec.Model(order=2, bias_breakdown=True)
    u = m.input(0., std=2.**500, bias=0., name="u")
    coefficient = -1076. if not direction else math.nextafter(-1076., math.inf)
    x = .5 + u + coefficient * (u*u)
    d1 = 1077 * Fraction(.5)**1076
    d2 = 1077 * 1076 * Fraction(.5)**1075
    expected = float(d1 * Fraction(x.bias) + d2 * Fraction(2.**500)**2 / 2)
    q = x**1077 if shape is None else ec.array(np.full(shape, x, dtype=object))**1077
    for leaf in ([q] if shape is None else [q[ix] for ix in np.ndindex(shape)]):
        assert leaf.bias.hex() == expected.hex()
        assert ec.contributions(leaf, kind="bias").get("u", 0.).hex() == expected.hex()


@pytest.mark.parametrize("base,p", [(.7, 2100.), (.9, 7100.), (1.1, -7900.),
                                  (1. - 2.**-53, 750. * 2.**53)])
def test_recovered_mantissas_within_half_ulp_of_decimal(base, p):
    from decimal import Context, Decimal as D, localcontext
    from errorcalculus import _rules
    scaled = {}
    # Caller Decimal settings must not influence the recovery.
    with localcontext(Context(prec=3, Emax=9, Emin=-9)), np.errstate(all="ignore"):
        result = _rules.pow_number_scaled(base, p, scaled=scaled)
    pairs = scaled.get(0, {shift: math.frexp(float(result[shift])) for shift in (1, 2)})
    assert set(pairs) == {1, 2}
    with localcontext(Context(prec=240)):
        for shift, (mantissa, exponent) in pairs.items():
            oracle = D(p) * D(base)**(D(p) - shift)
            if shift == 2:
                oracle *= D(p) - 1
            normalized = oracle / D(2)**exponent
            error = abs(D(mantissa) - normalized) / D(math.ulp(mantissa))
            assert error <= D('.5')


@pytest.mark.parametrize("p", [0, 1])
def test_array_constant_exponents_skip_recovery(p, monkeypatch):
    from errorcalculus import _rules
    def unexpected(*args, **kwargs):
        pytest.fail("constant exponent must not enter recovery")
    monkeypatch.setattr(_rules, "pow_number_scaled", unexpected)
    m = ec.Model(order=2)
    x = m.input(1.25, std=.1, bias=.25)
    a = ec.array([x, x])
    for leaf in a**p:
        assert leaf == x**p


def _decimal_state(context):
    return (context.prec, context.rounding, context.Emin, context.Emax,
            context.capitals, context.clamp, dict(context.flags), dict(context.traps))


@pytest.fixture
def standard_decimal_prototype():
    import decimal as d
    original = d.DefaultContext.copy()

    def restore(source):
        for field in ("prec", "rounding", "Emin", "Emax", "capitals", "clamp"):
            setattr(d.DefaultContext, field, getattr(source, field))
        d.DefaultContext.flags = source.flags.copy()
        d.DefaultContext.traps = source.traps.copy()

    try:
        restore(d.Context(prec=28, rounding=d.ROUND_HALF_EVEN, Emin=-999999,
                          Emax=999999, capitals=1, clamp=0, flags=[],
                          traps=[d.InvalidOperation, d.DivisionByZero, d.Overflow]))
        yield d.DefaultContext
    finally:
        restore(original)


@pytest.mark.parametrize("setting", [
    "Emin", "Emax", "prec", "rounding", "capitals", "clamp", "flags",
    "FloatOperation", "Inexact", "Rounded", "Underflow", "Overflow",
    "InvalidOperation", "range", "all",
])
@pytest.mark.parametrize("shape", [None, (), (2,)])
@pytest.mark.parametrize("fresh_thread", [False, True])
def test_recovery_independent_of_decimal_prototype(standard_decimal_prototype,
                                                  setting, shape, fresh_thread):
    import decimal as d
    from concurrent.futures import ThreadPoolExecutor
    from errorcalculus import _rules

    def snapshot():
        pairs = []
        for base, power in [(.7, 2100.), (.9, 7100.), (1.1, -7900.),
                            (1. - 2.**-53, 750. * 2.**53), (.7, 8355.)]:
            for shift in (1, 2):
                mantissa, exponent = _rules._scaled_power_derivative(base, power, shift)
                pairs.append((mantissa.hex(), exponent))
        m = ec.Model(order=2, bias_breakdown=True)
        x = m.input(.7, std=0., bias=2.**500, name="x")
        q = x**2100 if shape is None else ec.array(np.full(shape, x, dtype=object))**2100
        leaves = [q] if shape is None else [q[ix] for ix in np.ndindex(shape)]
        public = [(leaf.value.hex(), dict(leaf.sharp), leaf.bias.hex(),
                   {k: v.hex() for k, v in ec.contributions(leaf, kind="bias").items()})
                  for leaf in leaves]
        assert all(row[2] == "0x1.ed8f8cef40dd2p-570" for row in public)
        return pairs, public

    def checked_snapshot():
        current = d.getcontext()
        before = _decimal_state(current)
        prototype_before = _decimal_state(d.DefaultContext)
        try:
            return snapshot()
        finally:
            assert d.getcontext() is current
            assert _decimal_state(current) == before
            assert _decimal_state(d.DefaultContext) == prototype_before

    # Also preserve a hostile caller context with nonempty status flags.
    caller = d.Context(prec=3, rounding=d.ROUND_UP, Emin=-9, Emax=9,
                       capitals=0, clamp=1, flags=[d.Inexact],
                       traps=[d.FloatOperation, d.Inexact, d.Rounded, d.Underflow,
                              d.Overflow, d.InvalidOperation])
    with d.localcontext(caller):
        expected = checked_snapshot()
        prototype = standard_decimal_prototype
        changes = {"Emin": -246, "Emax": 9, "prec": 3,
                   "rounding": d.ROUND_DOWN, "capitals": 0, "clamp": 1}
        for field, value in changes.items():
            if setting in (field, "all"):
                setattr(prototype, field, value)
        if setting in ("range", "all"):
            prototype.Emin, prototype.Emax = -9, 9
        for signal in (d.FloatOperation, d.Inexact, d.Rounded, d.Underflow,
                       d.Overflow, d.InvalidOperation):
            if setting in (signal.__name__, "all"):
                prototype.traps[signal] = True
        if setting in ("flags", "all"):
            for signal in prototype.flags:
                prototype.flags[signal] = True
        if fresh_thread:
            # This new thread initializes its own current context from the
            # modified prototype; exceptions propagate through Future.result.
            with ThreadPoolExecutor(max_workers=1) as pool:
                actual = pool.submit(checked_snapshot).result(timeout=10)
        else:
            actual = checked_snapshot()
        assert actual == expected
