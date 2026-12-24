"""G79: format(q, spec) rounds the value and the standard deviation at one decimal place, exactly, as `uncertainties`
does for the same specification, and never shows a bias that is not zero as a zero."""

import decimal
import math
import random
import re
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec


def quantity(value, std, bias=None):
    m = ec.Model(order=1 if bias is None else 2)
    return m.input(value, std=std) if bias is None else m.input(value, std=std, bias=bias)


# --- what does not change ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("args", [(2.5, 0.25), (2.5, 0.25, 0.01), (2.5, 0.0, 0.0), (1e300, 1e-300, -1e-5)])
def test_no_specification_is_str(args):
    q = quantity(*args)
    v, s = args[0], args[1]
    assert f"{q}" == str(q) == format(q, "") == f"{v!r} ± {s!r}" + (f" [bias {args[2]!r}]" if len(args) == 3 else "")
    assert f"{q!r}" == repr(q)


# --- written by hand ----------------------------------------------------------------------------------------------------
Q = (2.6997176151520064, 0.1453842429031768)


@pytest.mark.parametrize("args, spec, text", [
    (Q, ".3f", "2.700 ± 0.145"),
    (Q, ".3e", "(2.700 ± 0.145)e+00"),
    (Q, "S", "2.70(15)"),
    (Q, "u", "2.70 ± 0.15"),
    (Q, ".1uS", "2.7(1)"),
    (Q, ".2fS", "2.70(15)"),
    (Q, ".0f", "3 ± 0."),                               # rounded to zero, not zero
    (Q, ".0fS", "3(0.)"),
    ((100.02147, 0.00035), ".2uS", "100.02147(35)"),    # GUM 7.2.2
    ((10.05762, 0.027), ".2uS", "10.058(27)"),          # GUM 7.2.6
    ((0.827, 0.119), "u", "0.83 ± 0.12"),               # the two examples of the Particle Data Group
    ((0.827, 0.367), "u", "0.8 ± 0.4"),
    ((0.5, 0.0996), ".2uS", "0.50(10)"),                # 0.0996 has one digit more once rounded
    ((0.5, 0.0996), ".1uS", "0.5(1)"),
    ((0.5, 0.0951), "S", "0.50(10)"),                   # 950 to 999: 1000, two digits
    ((0.5, 0.0951), ".2uS", "0.500(95)"),
    ((0.5, 0.0354), "S", "0.500(35)"),                  # up to 354: two digits; 355 to 949: one
    ((0.5, 0.03551), "S", "0.50(4)"),
    ((0.5, 0.0949), "S", "0.50(9)"),
    ((100.0, 35.0), "S", "100(35)"),
    ((20.0, 9.5), "S", "20(10)"),
    ((0.5, 0.355), "S", "0.50(35)"),                    # the floats 0.355 and 0.95 are below 0.355 and 0.95
    ((0.5, 0.95), "S", "0.5(9)"),
    ((9.96, 0.5), ".2e", "(9.96 ± 0.50)e+00"),
    ((12.34, 4.56), ".2uS", "12.3(4.6)"),               # the point is kept where the uncertainty has units
    ((1234.0, 42.0), "S", "1.23(4)e+03"),
    ((1234.0, 42.0), ".2uS", "1234(42)"),
    ((1234.0, 42.0), "u", "(1.23 ± 0.04)e+03"),
    ((1234.0, 42.0), ".1ufS", "1234(42)"),              # f: no exponent, and no digit hidden before the point
    ((1234.0, 42.0), ".2ueS", "1.234(42)e+03"),
    ((1234.0, 42.0), ".3e", "(1.234 ± 0.042)e+03"),
    ((-1.234e-7, 4.2e-9), "S", "-1.23(4)e-07"),
    ((-1.234e-4, 4.2e-6), "S", "-0.000123(4)"),
    ((0.09, 0.3), "S", "0.09(30)"),                     # an uncertainty larger than the value
    ((1.5, 1234.0), "S", "0.0(1.2)e+03"),
    ((1.5, 1234.0), ".3e", "(0.002 ± 1.234)e+03"),
    ((9.996, 0.001), ".2e", "(1.00 ± 0.00)e+01"),       # the exponent is that of the rounded value
    ((0.0, 0.02), "S", "0.000(20)"),
    ((1.0, 0.0), ".3f", "1.000 ± 0"),                   # an error exactly zero is 0
    ((1.0, 0.0), ".3e", "(1.000 ± 0)e+00"),
    ((2.375, 0.0), "S", "2.375(0)"),                    # no digit to match: the shortest exact writing
    ((1e22, 0.0), ".2uS", "1(0)e+22"),
    ((0.0, 0.0), ".2e", "(0.00 ± 0)e+00"),
    ((0.0, 0.0), "S", "0.0(0)"),
])
def test_first_order(args, spec, text):
    assert format(quantity(*args), spec) == text


@pytest.mark.parametrize("args, spec, text", [
    ((*Q, 0.0123), ".3f", "2.700 ± 0.145 [bias 0.012]"),
    ((*Q, 0.0123), "S", "2.70(15) [bias 0.01]"),
    ((*Q, -0.123), ".2uS", "2.70(15) [bias -0.12]"),
    ((*Q, 0.0), "S", "2.70(15) [bias 0]"),              # exactly zero
    ((*Q, 7.6e-5), "S", "2.70(15) [bias 8e-05]"),       # would be 0.00
    ((*Q, -7.6e-5), ".3f", "2.700 ± 0.145 [bias -8e-05]"),
    ((12.0, 1.04, 0.49), ".1uS", "12(1) [bias 0.5]"), # half of the standard deviation
    ((12.0, 1.04, 0.51), ".1uS", "12(1) [bias 1]"),
    ((1234.0, 42.0, 17.0), "S", "1.23(4)e+03 [bias 0.02e+03]"),
    ((1234.0, 42.0, 17.0), "u", "(1.23 ± 0.04)e+03 [bias 0.02e+03]"),
    ((1234.0, 42.0, 1.7), "S", "1.23(4)e+03 [bias 2e+00]"),   # next to an exponent, the bias has its own
    ((400.0, 80.0, 4.0), "S", "4.0(8)e+02 [bias 4e+00]"),
    ((400.0, 80.0, 4.0), "u", "(4.0 ± 0.8)e+02 [bias 4e+00]"),
    ((400.0, 80.0, -0.04), "S", "4.0(8)e+02 [bias -4e-02]"),
    ((400.0, 80.0, 4.0), ".2uS", "400(80) [bias 4]"),
    ((400.0, 80.0, 0.04), ".2uS", "400(80) [bias 0.04]"),
    ((4.0, 0.8, 0.04), ".1ueS", "4.0(8)e+00 [bias 4e-02]"),
    ((400.0, 80.0, 0.0), "S", "4.0(8)e+02 [bias 0]"),
    ((1.0, 0.0, -0.005), ".1uS", "1.000(0) [bias -0.005]"),   # no standard deviation: the digits are those of the bias
    ((1.0, 0.0, -0.0123), "S", "1.000(0) [bias -0.012]"),
    ((1.0, 0.0, -0.005), ".1f", "1.0 ± 0 [bias -0.005]"),
    ((0.0, 0.0, 1234.0), "S", "0.0(0)e+03 [bias 1.2e+03]"),
    ((0.0, 0.0, 1234.0), ".2e", "(0.00 ± 0)e+03 [bias 1.23e+03]"),
    ((0.0, 0.01, 1234.0), "S", "0.000(10) [bias 1234.000]"),
])
def test_second_order(args, spec, text):
    assert format(quantity(*args), spec) == text


def test_derived_quantity():
    m = ec.Model(order=2)
    x = m.input(0.3, std=0.5, bias=0.0)
    q = x**2                                            # std 2·0.3·0.5, bias 0.5²
    assert f"{q:S}" == "0.09(30) [bias 0.25]"


# --- width and alignment: of the whole text --------------------------------------------------------------------------
def test_width():
    q = quantity(*Q)
    assert f"{q:12S}" == f"{q:>12S}" == "    2.70(15)"
    assert f"{q:<12S}|" == "2.70(15)    |"
    assert f"{q:*^12S}" == "**2.70(15)**"
    assert f"{q:.^18.3f}" == "..2.700 ± 0.145..."
    assert format(q, "}>10S") == "}}2.70(15)"
    assert f"{q:3S}" == "2.70(15)"
    assert f"{q:>50}" == str(q).rjust(50) and f"{q:<50}" == str(q).ljust(50)


@pytest.mark.parametrize("spec", ["d", ".3", ".2S", ".3g", "g", ".0u", ".0uS", ".00uf", "x", "+.3f", "010.3f", "=10.3f", ",.3f", "S.2f",
                                  ".2fSS", ".f", " ", "%", ".3F", "P", "p", ".2uP", "LL", "SLS", ".2L", "Lu", ".2uS ", "\n", "S\n", "10\n", "\n>10S", ".٣f"])
def test_invalid(spec):
    with pytest.raises(ValueError, match="format") as e:
        format(quantity(*Q), spec)
    assert repr(spec) in str(e.value) and isinstance(e.value, ec.InputError)


def test_overflowing_std_is_refused():
    m = ec.Model(order=1)
    q = m.input(1.0, std=1.5e308) + m.input(1.0, std=1.5e308)
    assert str(q) == "2.0 ± inf"
    with pytest.raises(ec.NonFiniteError):
        format(q, ".3f")


# --- exactness: the exact value of the float, rounded once, half to even ----------------------------------------------
def nearest(x, last):
    """The integer nearest to x / 10**last, ties to even (Fraction, independent of decimal and of float formatting)."""
    return round(Fraction(x) / Fraction(10)**last)


def test_rounded_once():
    rng = random.Random(79)
    for _ in range(3000):
        v, s = rng.choice([-1, 1]) * 10**rng.uniform(-6, 6), 10**rng.uniform(-9, 3)
        n = rng.randint(1, 3)
        e = math.floor(math.log10(s))
        e += (s >= Fraction(10)**(e + 1)) - (s < Fraction(10)**e)
        last = e - n + 1
        if nearest(s, last) == 10**n:                   # 9.96 is 10., one digit fewer
            last += 1
        if last > 0:
            continue
        text = format(quantity(v, s), f".{n}uf")
        a, b = text.split(" ± ")
        assert Fraction(a) == nearest(v, last) * Fraction(10)**last, (v, s, n)
        assert Fraction(b) == nearest(s, last) * Fraction(10)**last, (v, s, n)
        assert len(b.partition(".")[2]) == -last


def test_context_of_the_caller_is_not_used():
    q = quantity(2.6997176151520064, 0.1453842429031768, 0.0151)
    with decimal.localcontext(decimal.Context(prec=2, rounding=decimal.ROUND_UP, traps=[decimal.Inexact])):
        assert f"{q:.6f}" == "2.699718 ± 0.145384 [bias 0.015100]"
        assert f"{q:.6e}" == "(2.699718 ± 0.145384)e+00 [bias 0.015100e+00]"
        assert decimal.getcontext().prec == 2 and not decimal.getcontext().flags[decimal.Inexact]


def test_halves_are_those_of_the_floats():
    assert f"{quantity(0.125, 0.375):.2f}" == "0.12 ± 0.38"          # exact halves: to even
    assert f"{quantity(2.675, 1.0):.2f}" == "2.67 ± 1.00"            # the float 2.675 is below 2.675


def test_large_precision():
    q = quantity(0.1, 0.25, 1e-3)
    assert format(quantity(1.7e308, 1e300, -1e-300), ".999f") == f"{1.7e308:.999f} ± {1e300:.999f} [bias -{1e-300:.999f}]"
    assert format(q, ".60f") == f"{0.1:.60f} ± {0.25:.60f} [bias {1e-3:.60f}]"


# --- against uncertainties ----------------------------------------------------------------------------------------------
def test_uncertainties():
    ufloat = pytest.importorskip("uncertainties").ufloat
    rng = np.random.default_rng(790)
    specs = ["S", "u", ".1uS", ".2uS", ".3u", ".2uf", ".1ufS", ".2ueS", ".3f", ".1f", ".2e", ".4e", ".3fS", ".3eS"]
    for i in range(2800):
        v = float(rng.choice([-1, 1]) * 10**rng.uniform(-7, 7))
        s = float(abs(v) * 10**rng.uniform(-6, 1))
        spec = specs[i % len(specs)]
        got = format(quantity(v, s), spec).replace(" ± ", "+/-")
        assert got == format(ufloat(v, s), spec), (v, s, spec)


def test_where_uncertainties_differs():
    """The differences that the documentation lists: ties, a deviation rounded to zero, f with a deviation of 950 to 999."""
    ufloat = pytest.importorskip("uncertainties").ufloat
    for v, s, spec, ours, theirs in [(862.8, 45.0, ".1u", "(8.6 ± 0.4)e+02", "(8.6+/-0.5)e+02"),
                                     (285.0, 9.8, ".1uS", "2.8(1)e+02", "2.9(1)e+02"),
                                     (268.0, 0.2, ".0f", "268 ± 0.", "268+/-0"),
                                     (495.0, 98.0, "f", "495 ± 98", "495+/-100")]:
        assert format(quantity(v, s), spec) == ours and format(ufloat(v, s), spec) == theirs


# --- the help, and the arrays ------------------------------------------------------------------------------------------
def test_help():
    doc = ec.Quantity.__format__.__doc__
    assert "errorcalculus._" not in doc
    q, r = quantity(1.23456, 0.0412, 0.04), quantity(254.4, 0.081, -1.5)
    columns = re.search(r'``(f"[^`]*q\.value[^`]*")``', doc).group(1)
    lines = [eval(columns, {"q": x}) for x in (q, r)]
    assert lines == ["       1.235 ±    0.041     +0.040", "     254.400 ±    0.081     -1.500"]
    assert format(quantity(0.0512345, 0.00023, 1e-5), ".3f") == "0.051 ± 0.000 [bias 1e-05]" and "0.051 ± 0.000 [bias 1e-05]" in doc


def test_an_array_refuses_a_code_and_gives_the_loop():
    m = ec.Model(order=1)
    a = m.input_array([1.0, 2.0], std=[0.1, 0.2])
    assert f"{a}" == str(a) == repr(a)
    with pytest.raises(ec.UnsupportedOperationError) as e:
        f"{a:.1uS}"
    assert isinstance(e.value, TypeError)
    loop = re.search(r"\[f.*? in a\]", str(e.value)).group()
    assert loop == '[f"{q:.1uS}" for q in a]' and eval(loop, {"a": a}) == ["1.0(1)", "2.0(2)"]
    M = m.input_array([[1.0, 2.0], [3.0, 4.0]], std=0.1)
    with pytest.raises(ec.UnsupportedOperationError, match=r"a\.ravel\(\)"):
        f"{M:S}"
    assert [f"{q:S}" for q in M.ravel()] == ["1.00(10)", "2.00(10)", "3.00(10)", "4.00(10)"]


def test_an_array_of_complex_quantities_refuses_a_code_and_gives_the_loop():
    m = ec.Model(order=2)
    z = m.input_array([[1.0, 2.0], [3.0, 4.0]], std=0.1, bias=0.0) * (1 - 2j)
    for a in (z, z[0]):
        assert f"{a}" == format(a, "") == str(a) == repr(a)
        with pytest.raises(ec.UnsupportedOperationError, match="not to an array") as e:
            f"{a:.1f}"
        assert isinstance(e.value, TypeError) and "a.ravel()" in str(e.value)
        loop = re.search(r"\[\(f.*? in a\]", str(e.value)).group()
        assert loop == '[(f"{q.real:.1f}", f"{q.imag:.1f}") for q in a]'
        got = eval(loop, {"a": a.ravel()})
        assert got[:2] == [("1.0 ± 0.1 [bias 0]", "-2.0 ± 0.2 [bias 0]"), ("2.0 ± 0.1 [bias 0]", "-4.0 ± 0.2 [bias 0]")]
        assert len(got) == a.size


# --- the bias: at most one bracket, and never a hidden one -------------------------------------------------------------
def test_a_bias_is_never_shown_as_zero():
    rng = random.Random(791)
    for _ in range(2000):
        v, s = rng.uniform(-10, 10), rng.choice([0.0, 10**rng.uniform(-6, 2)])
        b = rng.choice([-1, 1]) * 10**rng.uniform(-9, 2)
        spec = rng.choice(["S", "u", ".1uS", ".2uS", ".1f", ".3f", ".0f", ".2e", ".0fS"])
        text = format(quantity(v, s, b), spec)
        shown = float(re.search(r" \[bias (.*)\]$", text).group(1))
        assert shown * b > 0 and abs(shown - b) <= 0.5001 * abs(shown), (v, s, b, spec, text)   # rounding of one digit
        assert text.startswith(format(quantity(v, s), spec)) or not s


def test_the_text_to_write_to_keep_all_the_digits():
    """The changelog announces that str(q) will round, and gives the expressions of the present text."""
    for order in (1, 2):
        m = ec.Model(order=order)
        for v, s in ((3.0, 0.2), (-1e-7, 2e-9), (1.5e30, 0.0)):
            q = m.input(v, std=s, **({"bias": -0.1 * s} if order == 2 else {}))
            assert str(q) == f"{q}" == f"{q.value!r} ± {q.std!r}" + (f" [bias {q.bias!r}]" if order == 2 else "")
