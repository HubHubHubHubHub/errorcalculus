"""Regression cases from the complex release audit."""
import math
import array
import collections
from decimal import Decimal
from fractions import Fraction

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


EXPONENT_CONTAINERS = [lambda k: k, lambda k: [k], lambda k: (k,),
                      lambda k: range(k, k+1), lambda k: collections.deque([k]),
                      lambda k: array.array('q', [k]), lambda k: memoryview(array.array('q', [k])),
                      lambda k: np.array(k), lambda k: np.array([k]),
                      lambda k: np.array([Fraction(k)], dtype=object),
                      lambda k: np.array([Decimal(k)], dtype=object)]


@pytest.mark.parametrize("container", EXPONENT_CONTAINERS)
@pytest.mark.parametrize("power", [lambda a, b: a**b, np.power])
def test_exponent_storage_uses_common_exact_integer_refusal(container, power):
    from errorcalculus._core import _inexact_exponent_refusal
    m, x, f, h = pair()
    k = 2**53 + 1
    with pytest.raises(ec.UnsupportedOperationError) as err:
        power(ec.array([f]), container(k))
    assert str(err.value) == str(_inexact_exponent_refusal(k, complex_call=True))
    assert "hold exactly" in str(err.value)
    # Decimal stays outside the complex operand domain even when its integer is exact.
    neighbor = container(3)
    if isinstance(neighbor, np.ndarray) and neighbor.dtype == object and isinstance(neighbor.flat[0], Decimal):
        with pytest.raises(ec.UnsupportedOperationError):
            power(ec.array([f]), neighbor)
    else:
        assert power(ec.array([f]), neighbor)[0] == f**3


def test_common_exponent_check_does_not_evaluate_sequence_protocols():
    from errorcalculus._core import _check_integer_exponents
    accesses = []

    class Custom(list):
        @property
        def __array__(self):
            accesses.append('array')
            raise AssertionError('must not evaluate the descriptor')

        def __iter__(self):
            accesses.append('iter')
            raise AssertionError('must not iterate a customised sequence')

    assert not _check_integer_exponents(Custom([2**53+1]), complex_call=True)
    assert accesses == []


def test_integer_rational_and_complex_power_selection_are_kept():
    m, x, f, h = pair()
    for k in (3, -3, 2**60):
        unit = ec.complex_quantity(0*x, 1.)
        assert unit**Fraction(k) == unit**k
    # The documented reading of a nonintegral fraction as a float is unchanged.
    assert f**Fraction(10**17+1, 10**17) == f**1


@pytest.mark.parametrize("axis", [True, False, np.bool_(True), np.array(0), np.array(1),
                                 np.int64(-1), -3, -2, -1, 0, 1, 2, 0., "0", None])
@pytest.mark.parametrize("combine", [np.stack, np.concatenate])
def test_complex_combination_axes_match_real_entry_point(axis, combine):
    m, x, f, h = pair()
    real, comp = ec.array([x, x]), ec.array([f, f])
    try:
        expected = combine([real, real], axis=axis)
    except ec.ErrorCalculusError as expected_error:
        with pytest.raises(type(expected_error)) as err:
            combine([comp, comp], axis=axis)
        assert str(err.value) == str(expected_error)
    else:
        result = combine([comp, comp], axis=axis)
        assert result.shape == expected.shape
        assert np.all(result.real == expected)


@pytest.mark.parametrize("bad", [[[1], [2, 3]], ["bad"]])
@pytest.mark.parametrize("part", ["re", "im"])
def test_complex_array_parts_name_conversion_errors(bad, part):
    m, x, f, h = pair()
    r = ec.array([x, x])
    args = {"re": r, "im": [0., 1.]}
    args[part] = bad
    args["im" if part == "re" else "re"] = r
    with pytest.raises(ec.InputError, match=part + " must be an array of real numbers"):
        ec.complex_quantity(**args)
    assert ec.complex_quantity(r, [0., 1.]).shape == (2,)


def test_complex_array_parts_share_signaling_nan_refusal_without_decimal_signals():
    from decimal import localcontext
    m, x, f, h = pair()
    r = ec.array([x])
    for bad in ([Decimal('sNaN')], np.array([Decimal('sNaN')], dtype=object)):
        with localcontext() as context:
            context.clear_flags()
            with pytest.raises(ec.DomainError, match="signaling NaN"):
                ec.complex_quantity(r, bad)
            assert not any(context.flags.values())
    assert ec.complex_quantity(r, [Decimal('1')])[0].value == -1+1j


@pytest.mark.parametrize("argument", ["values", "variance", "pseudo_variance", "bias"])
def test_complex_input_array_conversion_refusals_are_named_and_atomic(argument):
    m = ec.Model(order=2)
    args = dict(values=[1j, 2j], variance=1., pseudo_variance=0., bias=0., name="z")
    args[argument] = [[1], [2, 3]]
    with pytest.raises(ec.InputError, match=argument + " must be an array of"):
        m.complex_input_array(**args)
    assert m.complex_input_array([1j, 2j], variance=1., pseudo_variance=0., bias=0., name="z").shape == (2,)


def test_documented_large_exact_exponent_is_bounded_on_negative_real_axis():
    m, x, f, h = pair()
    with pytest.raises(ec.UnsupportedOperationError, match="integer exponent outside"):
        f**(2**60)
    assert (ec.complex_quantity(0*x, 1.)**(2**60)).value == 1+0j
    assert (f**2).value == 1+0j


def test_documented_conjugation_preserves_g_and_conjugates_p_and_bias():
    m = ec.Model(order=2)
    f = m.complex_input(1+2j, variance=2., pseudo_variance=.5+.3j, bias=.1+.2j)
    g = f.conjugate()
    assert g.hermitian_gamma == f.hermitian_gamma
    assert g.pseudo_gamma == f.pseudo_gamma.conjugate()
    assert g.bias == f.bias.conjugate()
    zero = ec.complex_quantity(f.real, -0.)
    assert math.copysign(1., zero.conjugate().value.imag) == 1.


@pytest.mark.parametrize("side", [-1., 1.])
def test_documented_angle_includes_both_endpoints(side):
    m, x, f, h = pair()
    result = ec.angle(ec.complex_quantity(x, math.copysign(0., side)))
    assert result.value == side * math.pi
    assert result.gamma == 0.
    assert result.bias == 0.


def test_documented_abs2_list_contract_requires_a_quantity():
    m, x, f, h = pair()
    for values in ([2.], [10**400]):
        with pytest.raises(ec.InputError, match="abs2 expects"):
            ec.abs2(values)
    with pytest.raises(ec.UnsupportedOperationError, match="beyond the range"):
        ec.abs2([f, 10**400])
    assert ec.abs2([f, 2.])[1].value == 4.


def test_changelog_announces_complex_guide_without_stale_promise():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    release = (root / "CHANGELOG.md").read_text(encoding="utf-8").split("## 0.3.4")[0]
    assert "docs/complex-quantities.md" in release
    assert (root / "docs/complex-quantities.md").is_file()
    assert "come next" not in release
