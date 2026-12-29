"""The closed real-engine 0.4.0 lot: minimal defects and unchanged neighbours."""
import math
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus._core import _binary
from errorcalculus._array import _engine


@pytest.mark.parametrize("bb", [False, True])
def test_r7_fortran_recovery_and_finite_neighbours(bb):
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(0., std=1.5, bias=0., name="x")
    t = np.array([[2.**-1023, 1.], [2.**-1023, 2.]])
    results = [ec.hypot(x * np.ones((2, 2), order=order), t) for order in ("C", "F")]
    for q in results:
        for ix in np.ndindex(t.shape):
            expected = float(Fraction(1.5)**2 / (2 * Fraction(float(t[ix]))))
            assert float(q.bias[ix]).hex() == expected.hex()
            assert q[ix] == results[0][ix]
            if bb:
                assert ec.contributions(q[ix], kind="bias") == {"x": expected}
    assert results[0].bias.tobytes() == results[1].bias.tobytes()


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("name", ["atan2", "div"])
def test_r7_binary_keeps_unrounded_sharp_products(bb, name):
    from errorcalculus import _rules
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(0., std=2.**-540, bias=0., name="x")
    t = 2.**-511.75
    operation = ec.atan2 if name == "atan2" else lambda x, y: x / y
    q = operation(x, x + t)
    h = getattr(_rules, name)(np.float64(0.), np.float64(t))[3:]
    expected = float((Fraction(float(h[0])) / 2 + Fraction(float(h[1]))
                      + Fraction(float(h[2])) / 2) * Fraction(2.**-540)**2)
    assert q.bias.hex() == expected.hex() == "-0x1.6a09e667f3bcep-57"
    assert q.value.hex() == "0x0.0p+0"
    assert list(q._s.values()) == [float(2.**-540 / t)]
    if bb:
        assert ec.contributions(q, kind="bias") == {"x": expected}
    # No overflow on this neighbour: retain the historical underflow, including its bits.
    neighbour = operation(x, x + 2.**-510)
    assert neighbour.bias.hex() == "0x0.0p+0"


@pytest.mark.parametrize("dense", [False, True])
def test_r7_breakdown_keeps_original_derivatives_and_groups(dense):
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(0., std=2.**500, bias=0., name="x")
    z = m.input(0., std=2.**499, bias=0., name="z")
    x = x + z
    h = (2.**-1074, 2.**30, -2.**31)
    q = (_engine(ec.array([x]), ec.array([x]), np.zeros(1), 0., 0., *h)[0] if dense
         else _binary(x, x, 0., 0., 0., *h))
    expected = {"x": 2.**-75, "z": 2.**-77}
    assert ec.contributions(q, kind="bias") == expected
    assert q.bias.hex() == sum(expected.values()).hex()
    assert q._s == {}
    # A finite neighbour must still use the original arithmetic, source by source.
    h = (2.**-1072, 0., 0.)
    q = (_engine(ec.array([x]), ec.array([x]), np.zeros(1), 0., 0., *h)[0] if dense
         else _binary(x, x, 0., 0., 0., *h))
    assert q.bias.hex() == (2.**-73 + 2.**-75).hex()
    assert ec.contributions(q, kind="bias") == {"x": 2.**-73, "z": 2.**-75}


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("bb", [False, True])
def test_r7_zero_coefficient_does_not_contract(dense, bb):
    import warnings
    m = ec.Model(order=2, bias_breakdown=bb)
    x = m.input(0., std=2.**512, bias=0., name="x")
    y = x * 2.**-1024
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = (_engine(ec.array([x]), ec.array([y]), np.zeros(1), 0., 0., 0., 2.**1023, 0.)[0]
             if dense else _binary(x, y, 0., 0., 0., 0., 2.**1023, 0.))
    assert q.bias.hex() == (2.**1023).hex()
    assert q._s == {}
    if bb:
        assert ec.contributions(q, kind="bias") == {"x": 2.**1023}


@pytest.mark.parametrize("dense", [False, True])
def test_r7_overflowing_contraction_with_finite_half(dense):
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(0., std=2.**512, bias=0., name="x")
    q = (_engine(ec.array([x]), ec.array([x]), np.zeros(1), 0., 0., 2.**-1023, 0., 0.)[0]
         if dense else _binary(x, x, 0., 0., 0., 2.**-1023, 0., 0.))
    assert q.bias.hex() == "0x1.0000000000000p+0"
    assert ec.contributions(q, kind="bias") == {"x": 1.}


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


@pytest.mark.parametrize("cert", [False, True])
def test_real_array_operands_and_equality(cert):
    m = ec.Model(order=2, certified=cert)
    a = m.input(1., std=.5, bias=0.)
    qa = ec.array([a, 2.])
    for leaf in (None, float("nan"), "bad"):
        assert (qa == [a, leaf]).tolist() == [True, False]
        assert (qa != [a, leaf]).tolist() == [False, True]
    assert (qa == [a, 2.]).tolist() == [True, True]
    assert (qa == (2**64 + 1)).tolist() == [False, False]
    assert (qa != (2**64 + 1)).tolist() == [True, True]
    with pytest.raises(ec.InputError):
        qa == np.array(["a", "b", "c"])
    assert ec.array([a, np.True_]).values.tobytes() == ec.array([a, True]).values.tobytes()
    for seq in ([True, 2.], [1, 10**400]):
        for operation in (lambda: a * seq, lambda: seq * a):
            with pytest.raises(ec.UnsupportedOperationError, match="Python sequence"):
                operation()
    q0 = ec.array(a)
    for number in (2**63, 2**64, Fraction(1, 2)):
        result = q0 * number
        expected = a * number
        assert result.shape == ()
        assert result.values.tobytes() == np.asarray(expected.value).tobytes()
        assert result.bias.tobytes() == np.asarray(expected.bias).tobytes()
        assert result[()] == expected
    if cert:
        with pytest.raises(ec.UncertifiedError):
            q0 * Fraction(1, 3)
    else:
        assert (q0 * Fraction(1, 3))[()] == a * Fraction(1, 3)


def test_real_and_complex_boolean_construction_contract():
    m = ec.Model(order=2)
    a = m.input(1., std=.5, bias=0.)
    z = ec.complex_quantity(a, 1.)
    assert ec.array([a, np.True_]).values.tobytes() == ec.array([a, 1.]).values.tobytes()
    with pytest.raises(ec.InputError):
        ec.array([z, np.True_])
    for q in (a, z):
        assert ec.array([q, True]).values.tobytes() == ec.array([q, 1.]).values.tobytes()


@pytest.mark.parametrize("p", [2**53 + 1, 2.**64, Fraction(2**64 + 1), 2**60])
@pytest.mark.parametrize("expression", [lambda x, p: x ** p, lambda x, p: (x + 0.) ** p,
                                       lambda x, p: np.power(np.sin(x * 0.) + x, p)])
def test_form_energy_refuses_far_negative_power(p, expression):
    from errorcalculus.structures import FormEvaluation, Measure
    form = FormEvaluation(Measure.atoms([-1.], [1.]), lambda u, v, x: u.grad(x) * v.grad(x),
                          core="C1", quadrature=2)
    with pytest.raises(ec.UnsupportedOperationError):
        form.energy(lambda x: expression(x, p), lambda x: x)


def test_form_energy_neighbours_and_internal_dual_unchanged():
    from errorcalculus.structures import FormEvaluation, Measure
    from errorcalculus._diagnostics import _Dual
    from errorcalculus._form_dual import _FormDual
    form = FormEvaluation(Measure.atoms([-1.], [1.]), lambda u, v, x: u.grad(x) * v.grad(x),
                          core="C1", quadrature=2)
    for p in (2., 3., 2.**53, 2. - 2.**53):
        assert form.energy(lambda x: x ** p, lambda x: x).value.hex() == (.5 * p * (-1.) ** (p - 1)).hex()
    raw = _Dual(np.array([-1.]), np.ones((1, 1)), np.ones(1, dtype=bool))
    assert (raw ** (2.**64)).g[0, 0] == 2.**64  # historical internal behaviour, deliberately retained
    adapter = _FormDual(raw.v, raw.g, raw.dep)
    for f in (lambda x: np.sin(x) + x * x, lambda x: 1. / (2. - x), lambda x: np.hypot(x, 2.)):
        a, b = f(raw), f(adapter)
        assert a.v.tobytes() == b.v.tobytes()
        assert a.g.tobytes() == b.g.tobytes()


@pytest.mark.parametrize("axis", [1.5, (0, 0), (0, .5), True, [0], 3])
def test_axes_named_refusals(axis):
    m = ec.Model(order=2)
    a = m.input(1., std=.5, bias=0.)
    qa = ec.array([[a, 2.], [3., a]])
    with pytest.raises(ec.InputError):
        qa.sum(axis=axis)
    # np.size takes None or one integer axis: a tuple or a list of axes stays unsupported, as in 0.3.4.
    expected = ec.UnsupportedOperationError if isinstance(axis, (tuple, list)) else ec.InputError
    with pytest.raises(expected):
        np.size(qa, axis=axis)


def test_axes_numpy_neighbours():
    m = ec.Model(order=2)
    a = m.input(1., std=.5, bias=.25)
    qa = ec.array([[a, 2.], [3., a]])
    for axis in (None, (), 0, -1, (0, 1), np.array(0)):
        assert np.asarray(qa.sum(axis=axis).values if isinstance(qa.sum(axis=axis), ec.QuantityArray)
                          else qa.sum(axis=axis).value).tobytes() == np.asarray(qa.values.sum(axis=axis)).tobytes()
    for axes in (None, (1, 0), [-1, -2], np.array([1, 0])):
        assert qa.transpose(axes).values.tobytes() == qa.values.transpose(axes).tobytes()
    for axes in ((1.5, 0), (0, 0), (2, 0), ()):
        with pytest.raises(ec.InputError):
            qa.transpose(axes)
    for axis in (0, -1, np.array(0)):
        assert np.size(qa, axis=axis) == np.size(qa.values, axis=axis)


def test_real_and_complex_exponent_messages_use_hold():
    m = ec.Model(order=2)
    x = m.input(-1., std=.5, bias=0.)
    messages = []
    for base in (x, ec.array([x]), ec.complex_quantity(x, 0.)):
        with pytest.raises(ec.UnsupportedOperationError, match="do not hold exactly") as caught:
            base ** (2**53 + 1)
        messages.append(str(caught.value))
    assert len(set(messages)) == 1
    assert (x ** 2).value.hex() == (1.).hex()


def test_version_and_citation_agree():
    import re
    from datetime import date
    from pathlib import Path
    assert ec.__version__ == "0.10.0"
    root = Path(__file__).parents[1]
    citation = (root / "CITATION.cff").read_text(encoding="utf-8")
    assert f"\nversion: {ec.__version__}\n" in citation
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    releases = dict(re.findall(r"^## (\S+) — (unreleased|\d{4}-\d\d-\d\d)$", changelog, re.M))
    release_date = releases[ec.__version__]
    cited = re.search(r"^date-released: (\d{4}-\d\d-\d\d)$", citation, re.M)
    assert cited is not None
    citation_date = date.fromisoformat(cited.group(1))
    if release_date == "unreleased":
        latest_date = next(value for value in releases.values() if value != "unreleased")
        assert citation_date >= date.fromisoformat(latest_date)
    else:
        assert citation_date == date.fromisoformat(release_date)
