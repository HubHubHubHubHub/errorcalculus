"""G81: ``Model.input`` reads the text that ``format`` and ``str`` write, "1.23(4)" or "1.23 ± 0.04", and refuses a text with
two possible readings."""

import math
import random
import re
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec


def read(text, order=1, **options):
    q = ec.Model(order=order).input(text, **options)
    return (q.value, q.std) if order == 1 else (q.value, q.std, q.bias)


# --- written by hand ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, value, std", [
    ("1.23(4)", 1.23, 0.04),
    ("1.23 ± 0.04", 1.23, 0.04),
    ("1.23+/-0.04", 1.23, 0.04),
    ("1.23 +/- 0.04", 1.23, 0.04),
    ("1.23±0.04", 1.23, 0.04),
    ("1.23(4)e-5", 1.23e-5, 4e-7),
    ("1.23(4)E+05", 1.23e5, 4e3),
    ("1.23(4)e-123", 1.23e-123, 4e-125),
    ("(1.23 ± 0.04)e-5", 1.23e-5, 4e-7),
    ("(1.23+/-0.04)e5", 1.23e5, 4e3),
    ("(1.23 ± 0.04)", 1.23, 0.04),
    ("1.23e-3 ± 4e-5", 1.23e-3, 4e-5),
    ("100.02147(35)", 100.02147, 0.00035),              # GUM 7.2.2
    ("1234(42)", 1234.0, 42.0),
    ("1230(40)", 1230.0, 40.0),
    ("12.3(4.6)", 12.3, 4.6),                           # a point in the parentheses: the number itself
    ("1.23(0.04)", 1.23, 0.04),
    ("0.0(1.2)e+03", 0.0, 1200.0),
    ("1.2(34)", 1.2, 3.4),
    ("0.123(4)", 0.123, 0.004),
    (".23(4)", 0.23, 0.04),
    ("12.(3)", 12.0, 3.0),
    ("-1.23(4)e-07", -1.23e-7, 4e-9),
    ("+1.23(4)", 1.23, 0.04),
    ("\u22121.23(4)e\u22125", -1.23e-5, 4e-7),          # the minus sign of a printed text
    ("  1.23(4)\n", 1.23, 0.04),
    ("2.375(0)", 2.375, 0.0),                           # 0: no error
    ("1.0 ± 0", 1.0, 0.0),
    ("1.23 ± 4e-07", 1.23, 4e-7),                       # as str writes two floats
    ("-1.5e-05 ± 0.04", -1.5e-5, 0.04),
    ("0 ± 1.5e-5", 0.0, 1.5e-5),                        # one of the two is 0: the exponent is that of the other
    ("1.23e-5 ± 0", 1.23e-5, 0.0),
])
def test_read(text, value, std):
    assert read(text) == (value, std)
    assert read(np.str_(text)) == (value, std)


@pytest.mark.parametrize("text, value, std, bias", [
    ("2.70(15) [bias 0.01]", 2.7, 0.15, 0.01),
    ("2.70(15) [bias -8e-05]", 2.7, 0.15, -8e-5),
    ("2.70(15) [bias +0.01]", 2.7, 0.15, 0.01),
    ("1.23(4)e+03 [bias 0.02e+03]", 1230.0, 40.0, 20.0),
    ("(1.23 ± 0.04)e+03 [bias 2e+00]", 1230.0, 40.0, 2.0),
    ("4.0(8)e+02 [bias 0]", 400.0, 80.0, 0.0),
    ("4.0(8)e+02 [bias \u22124e+00]", 400.0, 80.0, -4.0),
    ("400(80) [bias 4]", 400.0, 80.0, 4.0),
    ("1.000(0) [bias -0.005]", 1.0, 0.0, -0.005),
    ("1e-05 ± 1e-06 [bias 0.001]", 1e-5, 1e-6, 0.001),
])
def test_read_a_bias(text, value, std, bias):
    m = ec.Model(order=2, require_bias=True)
    q = m.input(text, name="q")
    assert (q.value, q.std, q.bias) == (value, std, bias)
    assert q.summary().assumed_zero_bias == ()
    with pytest.raises(ec.FirstOrderError, match="order=2"):
        read(text)
    with pytest.raises(ec.InputError, match="bias"):
        read(text, order=2, bias=0.0)


def test_the_input_is_that_of_the_numbers():
    m, r = ec.Model(order=2, bias_breakdown=True), ec.Model(order=2, bias_breakdown=True)
    for text, value, options in [("1.23(4)", 1.23, dict(std=0.04)), ("1.23(4) [bias 0.01]", 1.23, dict(std=0.04, bias=0.01))]:
        q, s = m.input(text), r.input(value, **options)
        assert (q.value, dict(q.sharp), q.bias) == (s.value, dict(s.sharp), s.bias)
        assert q.summary().assumed_zero_bias == s.summary().assumed_zero_bias
        assert ec.contributions(q * q, kind="bias") == ec.contributions(s * s, kind="bias")
    assert m.sources == r.sources == ("x0", "x1")
    q = m.input("5.0(1)", bias=0.2, name="u")
    assert (q.bias, m.sources[-1], q.summary().assumed_zero_bias) == (0.2, "u", ())
    with pytest.raises(ec.MissingBiasError):
        ec.Model(order=2, require_bias=True).input("1.23(4)")
    assert ec.Model(order=2, require_bias=True).input("1.23(4)", bias=0.0).summary().assumed_zero_bias == ()       # declared, and zero
    assert ec.Model(order=1, certified=True).input("1.23(4)").std == 0.04


# --- what format and str write is read again ---------------------------------------------------------------------------
NUMBER = r"[-+]?[0-9]+(?:\.[0-9]*)?(?:e[-+][0-9]+)?"


def written(text):
    """The numbers of a text of format or str, as floats of exact fractions: independent of the reader."""
    main, _, bias = text.partition(" [bias ")
    common = re.search(r"\)(e[-+][0-9]+)$", main)
    scale = Fraction(10) ** int(common.group(1)[1:]) if common else 1
    short = re.fullmatch(r"([-0-9.]+)\(([0-9.]+)\)(e.*)?", main)
    if short:
        v, s = short.group(1), short.group(2)
        unit = 1 if "." in s else Fraction(1, 10 ** len(v.partition(".")[2]))
    else:
        (v, s), unit = re.findall(NUMBER, main)[:2], 1
    numbers = [Fraction(v) * scale, Fraction(s) * unit * scale]
    return [float(x) for x in numbers + ([Fraction(bias[:-1])] if bias else [])], s


def test_what_is_written_is_read():
    rng = random.Random(81)
    specs = ["", "S", "u", ".1uS", ".2uS", ".3u", ".3f", ".1f", ".0fS", ".2e", ".3eS", ".2ueS", ".1ufS", ".4e", "14S", "<30.2f", "^40"]
    kinds = {"read": 0, "refused": 0}
    for i in range(20000):
        order = 1 + i % 2
        s = rng.choice([0.0] + 9 * [10**rng.uniform(-6, 4)])
        m = ec.Model(order=order)
        bias = dict(bias=rng.choice([0.0, 1, -1, 1]) * 10**rng.uniform(-8, 3)) if order == 2 else {}
        text = format(m.input(rng.choice([-1, 1]) * 10**rng.uniform(-6, 6), std=s, **bias), rng.choice(specs))
        numbers, std = written(text.strip())
        if float(std) == 0 and std != "0":                  # zero, or rounded to zero
            kinds["refused"] += 1
            with pytest.raises(ec.InputError, match="rounded to zero"):
                m.input(text)
        else:
            kinds["read"] += 1
            q = m.input(text)
            assert [q.value, q.std] + ([q.bias] if order == 2 else []) == numbers, text
    assert kinds["read"] > 15000 and kinds["refused"] > 1000


def test_written_again_the_same():
    """One digit is enough to see that nothing moves: the text, read then written with the same decimals, is the same."""
    rng = random.Random(810)
    for _ in range(3000):
        n = rng.randint(1, 5)
        text = f"{rng.uniform(-50, 50):.{n}f}({rng.randint(1, 99)})"
        q = ec.Model(order=1).input(text)
        value, std = text[:-1].split("(")
        if len(std) <= n:                                   # beyond, format writes the point: 1.2(3.4)
            assert format(q, f".{n}fS") == text


# --- refused ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "1.23", "12", "1e-5", "", "abc", "nan", "1.23(nan)", "inf(1)", "1.23()", "(4)", "1.23 (4)", "1,23(4)", "1.23(4)(5)", "1.23(4", "1.23 4", "(1.23(4))",
    "1.23 ± 0.04 ± 0.05", "1.23 ± -0.04", "1.23(-4)", "1.23 ± 4%", "1.23 ±", "± 0.04", "6.674 30(15)e-11", "1.23(4)e", "1.23(4) e-5", "1.23(4)e-5.0", "1.23(4)e1000",
    "1.23e-5(4)", "(1.23e-3 ± 0.04)e-5", "(1.23 ± 0.04e-3)e-5", "(1.23 ± 0.04", "1.23 ± 0.04)", "1.23 ± 0.04)e-5", "1_000(1)", "1.23(4) m", "1.23(4) [bias]", "1.23(4) [bias 0.1", "1.23(4)[bias 0.1]",
    "1.23(4) [bias nan]", "2.0 ± inf", "\u0661(\u0662)", "1.23(4)\n1.23(4)",
])
def test_not_read(text):
    m = ec.Model(order=2)
    with pytest.raises(ec.InputError) as e:
        m.input(text)
    message = str(e.value)
    assert repr(text) in message
    for form in re.findall(r"'([^']*)'", message.replace(repr(text), "")):       # each form that the message gives is read
        assert m.input(form).value in (1.23, 1.23e-5)
    assert "std=0.04" in message


@pytest.mark.parametrize("text, reason, remedies", [
    ("1.23(4.5)", "decimals", ["1.23 ± 4.5", "1.23(45)"]),
    ("12(4.6)", "decimals", ["12 ± 4.6"]),
    ("1.23(0.040)", "decimals", ["1.23 ± 0.040"]),
    ("1.23(4.5)e-5", "decimals", ["(1.23 ± 4.5)e-5"]),
    ("1.23 ± 0.04e-5", "both", ["(1.23 ± 0.04)e-5"]),
    ("12.3 ± 1.5e-5", "both", ["(12.3 ± 1.5)e-5"]),
    ("1.23e-5 ± 0.04", "both", ["(1.23 ± 0.04)e-5"]),
    ("1.23e-05 ± 4", "both", ["(1.23 ± 4)e-05"]),       # str would write 4.0
    ("1.23(00)", "rounded to zero", []),
    ("3(0.)", "rounded to zero", []),
    ("2.70 ± 0.00", "rounded to zero", []),
    ("2.7 ± 0.0", "rounded to zero", []),               # f"{q:.1f}" for 2.7 ± 0.01, or str of an exact constant
    ("(2.70 ± 0.00)e+01", "rounded to zero", []),
    ("4.0(8)e+02 [bias 4]", "exponent", []),
    ("(4.0 ± 0.8)e+02 [bias -4.0]", "exponent", []),
])
def test_two_readings(text, reason, remedies):
    m = ec.Model(order=2)
    with pytest.raises(ec.InputError, match=reason) as e:
        m.input(text)
    message = str(e.value)
    assert repr(text) in message and m.inputs == () and m.sources == ()
    for remedy in remedies:
        assert repr(remedy) in message
        m.input(remedy)


@pytest.mark.parametrize("text", ["1.23 ± 0.04e-5", "1.23e-5 ± 0.04"])
def test_an_exponent_on_each_number_is_the_way_out(text):
    with pytest.raises(ec.InputError) as e:
        read(text)
    each = re.search(r"'([^']*e[^']* ± [^']*e[^']*)'", str(e.value)).group(1)
    assert read(each) in [(1.23, 0.04e-5), (1.23e-5, 0.04)]


def test_a_text_and_a_standard_deviation():
    m = ec.Model(order=1)
    for text, options in (("1.23(4)", dict(std=0.04)), ("1.23", {})):       # a NumPy string is shown as the text it holds
        with pytest.raises(ec.InputError) as e:
            m.input(np.str_(text), **options)
        assert repr(text) in str(e.value) and "str_" not in str(e.value)
    for options in (dict(std=0.04), dict(variance=0.0016), dict(std=0.0)):
        with pytest.raises(ec.InputError, match="the text gives the standard deviation"):
            m.input("1.23(4)", **options)
    assert m.inputs == ()
    with pytest.raises(ec.InputError, match="exactly one of std= and variance="):
        m.input(1.23)


def test_an_array_of_texts_gives_the_loop():
    m = ec.Model(order=1)
    texts = ["1.23(4)", "2.5 ± 0.1"]
    for values in (texts, np.array(texts), ["1.23(4)", 2.0]):
        with pytest.raises(ec.InputError) as e:
            m.input_array(values)
        loop = re.search(r"ec\.array\(\[.*?\]\)", str(e.value)).group()
    a = eval(loop, {"ec": ec, "m": m, "texts": texts})
    assert a.values.tolist() == [1.23, 2.5] and a.std.tolist() == [0.04, 0.1]
    with pytest.raises(ec.InputError) as e:
        m.input_array([1.0, None], std=0.1)
    assert "ec.array" not in str(e.value)


# --- against uncertainties -----------------------------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore:Using UFloat objects with std_dev==0")
def test_uncertainties():
    fromstr = pytest.importorskip("uncertainties").ufloat_fromstr
    rng = random.Random(811)
    for _ in range(4000):
        n = rng.randint(0, 6)
        v = f"{rng.uniform(-100, 100):.{n}f}"
        e = rng.choice(["", f"e{rng.randint(-12, 12)}", f"e{rng.randint(-12, 12):+03d}"])
        text = rng.choice([f"{v}({rng.randint(1, 999)}){e}", f"({v} ± {rng.uniform(0.1, 9):.{n + 1}f}){e}", f"{v}+/-{rng.uniform(0.1, 9):.{n + 1}f}"])
        u, (value, std) = fromstr(text), read(text)
        if not e:
            assert value == u.n, text
        assert math.isclose(value, u.n, rel_tol=1e-15) and math.isclose(std, u.s, rel_tol=1e-15), text


@pytest.mark.filterwarnings("ignore:Using UFloat objects with std_dev==0")
def test_where_uncertainties_reads_what_is_refused_here():
    fromstr = pytest.importorskip("uncertainties").ufloat_fromstr
    for text, std in [("1.23", 0.01), ("1.23(4.5)", 4.5), ("1.23 ± 0.04e-5", 4e-7), ("1.23e-5 ± 0.04", 0.04), ("(1.23(4))", 0.04), ("2.70 ± 0.00", 0.0)]:
        assert fromstr(text).s == std
        with pytest.raises(ec.InputError):
            read(text)
    with pytest.raises(ValueError):
        fromstr("1.23(4) [bias 0.01]")
    assert (read("1.23(4)e-5")[1], fromstr("1.23(4)e-5").s) == (4e-7, 4.0000000000000003e-07)
