"""G41, the sign of an exact zero in the certified mode: a value that is exactly 0 carries the sign that IEEE 754 gives
to the operation on these operands (products and quotients: the exclusive or of the signs; ``sqrt(-0)`` = −0; an odd
integer power of −0 is −0; the odd functions keep the sign of ±0; ``atan2(±0, x > 0)`` = ±0, ``atan2(−0, +0)`` = −0),
the same sign as the default mode. A value that underflows keeps the sign of its exact value. The exact zeros of the
sharp, of the bias and of its breakdown, and those of ``linalg``, are +0 (a stated convention: these are sums of several
terms, with no IEEE operation to follow)."""

import math

import numpy as np
import pytest

import errorcalculus as ec


def _sign(v) -> float:
    return math.copysign(1.0, float(v))


def _models():
    return ec.Model(order=2), ec.Model(order=2, certified=True)


_ODD = ["sin", "tan", "asin", "atan", "sinh", "tanh", "asinh", "atanh", "erf", "expm1", "log1p"]


# --- the one-argument functions at ±0 ---------------------------------------------------------------------------------
@pytest.mark.parametrize("std", [0.1, 0.0])
@pytest.mark.parametrize("name", _ODD)
def test_odd_functions_keep_the_sign_of_a_zero_argument(name, std):
    d, c = _models()
    f = getattr(ec, name)
    for z in (-0.0, 0.0):
        qd, qc = f(d.input(z, std=std)), f(c.input(z, std=std))
        assert qd.value == 0.0 and qc.value == 0.0
        assert _sign(qc.value) == _sign(qd.value) == _sign(z), (name, z)


@pytest.mark.parametrize("name", _ODD)
def test_odd_functions_are_odd_to_the_bit_at_zero(name):
    c = ec.Model(order=1, certified=True)
    f = getattr(ec, name)
    a = f(c.input(-0.0, std=0.0)).value
    b = -f(c.input(0.0, std=0.0)).value
    assert a.hex() == b.hex() == "-0x0.0p+0"


@pytest.mark.parametrize("name", ["sin", "tanh", "erf", "atan", "asinh"])
def test_the_sign_is_continuous_down_to_minus_zero(name):
    """−1e-300, the smallest subnormal −5e-324, then −0: the value keeps a negative sign all the way."""
    c = ec.Model(order=1, certified=True)
    f = getattr(ec, name)
    for z in (-1e-300, -5e-324, -0.0):
        assert _sign(f(c.input(z, std=0.0)).value) == -1.0, (name, z)


def test_sqrt_of_minus_zero_is_minus_zero():
    d, c = _models()
    for z in (-0.0, 0.0):
        vd, vc = ec.sqrt(d.input(z, std=0.0)).value, ec.sqrt(c.input(z, std=0.0)).value
        assert vc == 0.0 and _sign(vc) == _sign(vd) == _sign(z)


@pytest.mark.parametrize("name,arg", [("cos", 0.0), ("cosh", 0.0), ("exp", 0.0), ("erfc", 0.0), ("log2", 1.0),
                                      ("log10", 1.0), ("acos", 1.0), ("acosh", 1.0), ("abs", -0.0), ("log", 1.0)])
def test_even_and_positive_zeros_are_unchanged(name, arg):
    """Functions whose value at these points is +0 (or not 0) give what IEEE gives."""
    d, c = _models()
    f = abs if name == "abs" else getattr(ec, name)
    vd, vc = f(d.input(arg, std=0.0)).value, f(c.input(arg, std=0.0)).value
    assert vc == vd and _sign(vc) == _sign(vd)


# --- the rational rules -------------------------------------------------------------------------------------------------
def _two(m, kind):
    """−0 with an error, and a quantity 2 (with an error, or errorless)."""
    x = m.input(-0.0, std=0.1, bias=0.01, name="x")
    y = m.input(2.0, std=0.1 if kind == "error" else 0.0, bias=0.0, name="y")
    return x, y


_RULES = {
    "x*y": lambda x, y: x * y,
    "y*x": lambda x, y: y * x,
    "x*2.0": lambda x, y: x * 2.0,
    "0.5*x": lambda x, y: 0.5 * x,
    "x/y": lambda x, y: x / y,
    "x/2.0": lambda x, y: x / 2.0,
    "-0.0/y": lambda x, y: -0.0 / y,
    "x*(-y)": lambda x, y: x * (-y),
    "x**3": lambda x, y: x**3,
    "x**5": lambda x, y: x**5,
    "x**2": lambda x, y: x**2,
    "x**4": lambda x, y: x**4,
    "x**3.0": lambda x, y: x**3.0,
    "x**2.0": lambda x, y: x**2.0,
}


@pytest.mark.parametrize("kind", ["error", "errorless"])
@pytest.mark.parametrize("rule", sorted(_RULES))
def test_rational_rules_give_the_ieee_sign_of_an_exact_zero(rule, kind):
    """``x * 2.0`` and ``x * y`` (y = 2) are the same exact operation: they now give the same zero, the IEEE one."""
    d, c = _models()
    qd = _RULES[rule](*_two(d, kind))
    qc = _RULES[rule](*_two(c, kind))
    assert qc.value == 0.0
    assert _sign(qc.value) == _sign(qd.value), (rule, kind, qd.value, qc.value)


@pytest.mark.parametrize("p", [0.5, 1.5, 2.5, 3.0, 2.0, 5.0, 1.0 / 3.0])
def test_fractional_powers_of_an_errorless_zero_follow_pow(p):
    """x ** p at x = ±0 (errorless): the zero of pow, +0 unless p is an odd integer (not that of sqrt for p = 0.5)."""
    d, c = _models()
    for z in (-0.0, 0.0):
        vd = (d.input(z, std=0.0) ** p).value
        vc = (c.input(z, std=0.0) ** p).value
        assert vd == vc == 0.0
        assert _sign(vc) == _sign(vd) == _sign(math.pow(z, p)), (p, z, vd, vc)
        X = c.input_array([z, 4.0], std=0.0)
        assert _sign((X**p).values[0]) == _sign(math.pow(z, p))


def test_the_two_writings_of_a_product_agree():
    c = ec.Model(order=1, certified=True)
    x = c.input(-0.0, std=0.1)
    y = c.input(2.0, std=0.0)
    assert (x * 2.0).value.hex() == (x * y).value.hex() == "-0x0.0p+0"
    assert (0.5 * x).value.hex() == (x / 2.0).value.hex() == "-0x0.0p+0"


def test_underflow_keeps_the_sign_of_the_exact_value():
    c = ec.Model(order=1, certified=True)
    x = c.input(-1e-200, std=0.0)
    y = c.input(1e-200, std=0.0)
    assert (x * y).value.hex() == "-0x0.0p+0"
    assert (x * 1e-200).value.hex() == "-0x0.0p+0"


# --- atan2 -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("a,b,std", [(-0.0, 2.0, 0.1), (0.0, 2.0, 0.1), (-0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                     (-0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (-0.0, -0.0, 0.0), (0.0, -0.0, 0.0)])
def test_atan2_follows_ieee_on_signed_zeros(a, b, std):
    d, c = _models()
    vd = ec.atan2(d.input(a, std=std), d.input(b, std=std)).value
    vc = ec.atan2(c.input(a, std=std), c.input(b, std=std)).value
    assert vd == float(np.arctan2(a, b))
    assert vc == vd and _sign(vc) == _sign(vd), (a, b, vd, vc)


# --- arrays ------------------------------------------------------------------------------------------------------------
def test_arrays_give_the_ieee_sign_of_exact_zeros():
    d, c = _models()
    vals = np.array([-0.0, 0.0, -0.0, 1.5])
    other = np.array([2.0, -3.0, -1.0, 0.0])
    out = {}
    for tag, m in (("d", d), ("c", c)):
        a = m.input_array(vals, std=0.1, name="a")
        b = m.input_array(other, std=0.1, name="b")
        e = m.input_array(np.abs(vals), std=0.0, name="e") * 0.0 + m.input_array(vals, std=0.0, name="f")
        out[tag] = {
            "a*b": (a * b).values,
            "a/numbers": (a / np.array([2.0, 2.0, -2.0, 4.0])).values,
            "a*numbers": (a * np.array([2.0, 2.0, -2.0, 0.0])).values,
            "sin(a)": np.sin(a).values,
            "sqrt(f)": np.sqrt(e[:3]).values,
        }
    for key in out["d"]:
        for vd, vc in zip(out["d"][key].tolist(), out["c"][key].tolist()):
            assert vd == vc and _sign(vc) == _sign(vd), (key, vd, vc)


def test_the_sign_of_terms_of_opposite_signs_far_below_2_to_minus_2_to_19_is_refused():
    """The bias of tanh at |x| = 10^6 with an error: sech² x ≈ 2^-2885390, below 2^-(2^19), and the terms of the bias
    have opposite signs; the sign of the zero is not decided: UncertifiedError (written in the guarantees). At 3·10^4
    the terms are bounded and the sign is decided."""
    c = ec.Model(order=2, certified=True)
    with pytest.raises(ec.UncertifiedError):
        ec.tanh(c.input(1e6, std=0.1))
    q = ec.tanh(c.input(3e4, std=0.1))
    assert q.bias == 0.0 and _sign(q.bias) == -1.0


# --- what keeps +0 by convention ---------------------------------------------------------------------------------------
def test_zeros_of_the_sharp_and_of_the_bias_are_plus_zero():
    """sin at −0 with an error: the bias −½ sin(x) Γ[x] is an exact zero, written +0."""
    c = ec.Model(order=2, certified=True)
    q = ec.sin(c.input(-0.0, std=0.1, bias=0.0))
    assert q.bias.hex() == "0x0.0p+0"
    p = c.input(-0.0, std=0.0) * c.input(2.0, std=0.1)
    assert all(_sign(s) == 1.0 for s in np.atleast_1d(p.sharp).tolist() if s == 0.0)


def test_linalg_zeros_are_plus_zero_in_the_certified_mode():
    """A stated difference with the default mode, which keeps −0 here."""
    c = ec.Model(order=2, certified=True)
    q = ec.linalg.solve([[1.0]], c.input_array([-0.0], std=0.0, bias=0.0))[0]
    assert q.value.hex() == "0x0.0p+0"


@pytest.mark.parametrize("op", ["dot", "mean"])
def test_a_tiny_negative_exact_sum_keeps_its_sign_in_the_certified_mode(op):
    """The exact value is negative and rounds to zero: −0 in the certified mode (correct rounding); the default mode,
    which rounds each term first, gives +0 (the example of concepts.md)."""
    d, c = _models()
    out = {}
    for name, m in (("default", d), ("certified", c)):
        if op == "dot":
            q = np.dot(m.input_array([5e-324, 0.0], std=0.0), m.input_array([-0.5, 0.0], std=0.0))
        else:
            q = m.input_array([-5e-324, 0.0, -1.0, 1.0], std=0.0).mean()
        out[name] = float(q.value)
    assert out["certified"] == 0.0 and _sign(out["certified"]) == -1.0
    assert out["default"] == 0.0 and _sign(out["default"]) == 1.0


def test_sums_of_zeros_are_plus_zero_as_in_numpy():
    d, c = _models()
    for m in (d, c):
        a = m.input_array([-0.0, -0.0], std=0.0)
        assert ec.array(a).sum().value.hex() == "0x0.0p+0"
