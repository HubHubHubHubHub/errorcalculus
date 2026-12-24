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
    (".509 296 7(3)", 0.5092967, 3e-7),
    ("12.(3)", 12.0, 3.0),
    ("-1.23(4)e-07", -1.23e-7, 4e-9),
    ("+1.23(4)", 1.23, 0.04),
    ("\u22121.23(4)e\u22125", -1.23e-5, 4e-7),          # the minus sign of a printed text
    ("  1.23(4)\n", 1.23, 0.04),
    ("6.674 30(15)e-11", 6.6743e-11, 1.5e-15),          # CODATA 2022: digits in groups of three, from the decimal point
    ("0.510 998 950 69(16)", 0.51099895069, 1.6e-10),
    ("9.109 383 7139(28)e-31", 9.1093837139e-31, 2.8e-40),      # a last group of four there
    ("1 836.152 673 426(32)", 1836.152673426, 3.2e-8),
    ("25 812.807(1)", 25812.807, 0.001),
    ("6.674\u202f30(15)e-11", 6.6743e-11, 1.5e-15),     # narrow, thin and no-break spaces
    ("6.674\u200930 ± 0.000\u00a015", 6.6743, 0.00015),
    ("(6.674 30 ± 0.000 15)e-11", 6.6743e-11, 1.5e-15),
    ("1 234 567(89)", 1234567.0, 89.0),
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
    ("4.0(8)e+02 [bias 0]", 400.0, 80.0, 0.0),          # declared, and zero, even if it was only assumed zero when written
    ("4.0(8)e+02 [bias \u22124e+00]", 400.0, 80.0, -4.0),
    ("400(80) [bias 4]", 400.0, 80.0, 4.0),
    ("1.234 56(78) [bias 0.000 12]", 1.23456, 7.8e-4, 1.2e-4),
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
    kinds = {"read": 0, "refused": 0, "exponent": 0}
    for i in range(20000):
        order = 1 + i % 2
        s = rng.choice([0.0] + 9 * [10**rng.uniform(-6, 4)])
        m = ec.Model(order=order)
        bias = dict(bias=rng.choice([0.0, 1, -1, 1]) * 10**rng.uniform(-8, 3)) if order == 2 else {}
        text = format(m.input(rng.choice([-1, 1]) * 10**rng.uniform(-6, 6), std=s, **bias), rng.choice(specs))
        numbers, std = written(text.strip())
        main = text.split(" [")[0]
        one_exponent = "e" in main and not re.search(r"\)e|e.*±.*e", main)          # str: 1.23 ± 4e-05
        if float(std) == 0:                                 # zero, or rounded to zero
            kinds["refused"] += 1
            with pytest.raises(ec.InputError, match="rounded to zero"):
                m.input(text)
        elif one_exponent:
            kinds["exponent"] += 1
            with pytest.raises(ec.InputError, match="both numbers"):
                m.input(text)
        else:
            kinds["read"] += 1
            q = m.input(text)
            assert [q.value, q.std] + ([q.bias] if order == 2 else []) == numbers, text
    assert kinds["read"] > 14000 and kinds["refused"] > 2000 and 500 < kinds["exponent"] < 800, kinds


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
    "1.23 ± 0.04 ± 0.05", "1.23 ± -0.04", "1.23(-4)", "1.23 ± 4%", "1.23 ±", "± 0.04", "1.23(4)e", "1.23(4) e-5", "1.23(4)e-5.0", "1.23(4)e1000",
    "1.23e-5(4)", "(1.23e-3 ± 0.04)e-5", "(1.23 ± 0.04e-3)e-5", "(1.23 ± 0.04", "1.23 ± 0.04)", "1.23 ± 0.04)e-5", "1_000(1)", "1.23(4) m", "1.23(4) [bias]", "1.23(4) [bias 0.1", "1.23(4)[bias 0.1]",
    "1.23(4) [bias nan]", "2.0 ± inf", "\u0661(\u0662)", "1.23(4)\n1.23(4)", "1\n234(5)", "1.234\t56(7)", ".(4)",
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
    ("1.23e-05 ± 4.0", "both", ["(1.23 ± 4.0)e-05", "1.23e-05 ± 4.0e0"]),
    ("5.2 ± 1.3e-10", "both", ["(5.2 ± 1.3)e-10", "5.2e0 ± 1.3e-10"]),                   # whatever the exponent
    ("16.7+/-1.5e-27", "both", ["(16.7 ± 1.5)e-27", "16.7e0 ± 1.5e-27"]),
    ("5.2 ± 1.3e-05 [bias 0.1]", "the bias follows", ["(5.2 ± 1.3)e-05", "5.2e0 ± 1.3e-05"]),
    ("5.2 ± 1.3e-05", "both", ["(5.2 ± 1.3)e-05", "5.2e0 ± 1.3e-05"]),
    ("3.5 ± 1.2e+20", "both", ["(3.5 ± 1.2)e+20", "3.5e0 ± 1.2e+20"]),
    ("0 ± 1.5e-5", "both", ["(0 ± 1.5)e-5"]),
    ("1234+/-0", "rounded to zero", []),                # uncertainties: f"{ufloat(1234.5, 0.3):.0f}"
    ("(1+/-0)e+03", "rounded to zero", []),
    ("2.375(0)", "rounded to zero", []),                # f"{q:S}" for an exact constant
    ("1.000(0) [bias -0.005]", "rounded to zero", []),
    ("1.23e-5 ± 0", "rounded to zero", []),
    ("1.23 ± 0e-5", "rounded to zero", []),
    ("1.23(4)e-330", "rounded to zero", []),            # below the smallest float
    ("1.23(00)", "rounded to zero", []),
    ("3(0.)", "rounded to zero", []),
    ("2.70 ± 0.00", "rounded to zero", []),
    ("2.7 ± 0.0", "rounded to zero", []),               # f"{q:.1f}" for 2.7 ± 0.01, or str of an exact constant
    ("(2.70 ± 0.00)e+01", "rounded to zero", []),
    ("4.0(8)e+02 [bias 4]", "exponent", ["4.0(8)e+02 [bias 4e+02]", "4.0(8)e+02 [bias 4e0]"]),
    ("(4.0 ± 0.8)e+02 [bias -4.0]", "exponent", ["(4.0 ± 0.8)e+02 [bias -4.0e+02]", "(4.0 ± 0.8)e+02 [bias -4.0e0]"]),
])
def test_two_readings(text, reason, remedies):
    m = ec.Model(order=2)
    with pytest.raises(ec.InputError, match=reason) as e:
        m.input(text)
    message = str(e.value)
    assert ("the bias follows" in message) == (reason == "the bias follows")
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


def test_a_standard_deviation_of_zero_gives_what_to_write():
    for text in ("1234 ± 0", "1234(0)", "1234.0 ± 0.0"):
        with pytest.raises(ec.InputError, match="rounded to zero") as e:
            read(text)
        call = re.search(r"input\(value, std=0\)", str(e.value)).group()
        q = eval("ec.Model(order=1)." + call, {"ec": ec, "value": 1234.0})
        assert (q.value, q.std, dict(q.sharp)) == (1234.0, 0.0, {})


def test_groups_of_three_digits():
    """Read as the same digits without the spaces; one space elsewhere, and the text is refused."""
    rng = random.Random(812)
    for _ in range(3000):
        whole, decimals = str(rng.randint(0, 10 ** rng.randint(1, 9))), "".join(rng.choices("0123456789", k=rng.randint(0, 12)))
        left = len(whole) % 3 or 3
        groups = [whole[:left], *(whole[i:i + 3] for i in range(left, len(whole), 3))]
        parts = [decimals[i:i + 3] for i in range(0, len(decimals), 3)]
        end = f"({rng.randint(1, 99)}){rng.choice(['', 'e-5'])}"
        dot = "." if decimals else ""
        plain, spaced = whole + dot + decimals + end, " ".join(groups) + dot + " ".join(parts) + end
        assert read(spaced) == read(plain), spaced
        if " " in spaced:
            i = rng.choice([i for i, c in enumerate(spaced) if c == " "])
            for wrong in (spaced[:i] + "  " + spaced[i + 1:], spaced[:i] + spaced[i + 1:i + 2] + " " + spaced[i + 2:]):
                with pytest.raises(ec.InputError):          # two spaces, or a space moved by one digit
                    read(wrong)


CAUSES = {
    "relative": "input(1.23, std=0.04 * 1.23)",
    "two": "only one standard deviation is read",
    "asymmetric": "asymmetric uncertainty",
    "none": "no standard deviation is written",
    "comma": "write 1.234 or 1234",
    "power": "use e-5 for a power of ten",
    "LaTeX": "LaTeX is not read",
    "after": "what follows the numbers is not read",
    "space": "a space is read only between groups of three digits",
}


@pytest.mark.parametrize("cause, texts", [
    ("relative", ["1.23 ± 4%", "50.0 ± 2 %", "1.23 ± 0.5 ppm", "1.23(4)%", "1.23 ± 5 ppb", "1.23 ± 4 ‰", "6.674 30 ± 22 ppm"]),
    ("two", ["1.23 ± 0.04 ± 0.05", "1.23(4)(5)", "1.23(4)stat(5)syst", "1.23 ± 0.04 (stat) ± 0.05 (syst)", "1 234.5 ± 0.3 ± 0.1", "1.23(4) ± 0.05", "1.23(4) (5)"]),
    ("asymmetric", ["1.23 +0.04 -0.05", "1.23(+4-5)", "1.23^{+0.04}_{-0.05}", "1.23 -0.05 +0.04", "1.23 (+0.04, -0.05)", "1.23 +0.04/-0.05", "10^{+0.4}_{-0.5}"]),
    ("none", ["1.23", "299792458", "299 792 458", "6.674 30", "1.602 176 634e-19", "-1.5E+3"]),
    ("comma", ["1,234(5)", "1,234,567(89)", "12,345 ± 67", "1,23(4)", "1.23 ± 0,04", "1,234.5(3)", "1,23 ± 0,04 GeV"]),
    ("power", ["(1.230±0.040)×10⁻⁵", "1.23(4) x 10^-5", "1.23(4)·10⁻⁵", "1.23(4) \\times 10^{-5}", "1.23(4)D-5", "1.23(4)e⁻⁵", "1.23(4) 10^-5", "1.23(4)*1e-5",
               "6.674 30(15) x 10^-11", "6.674 30(15)×10⁻¹¹", "1.23(4) 10⁻⁵"]),
    ("LaTeX", ["$1.23(4)$", "1.23 \\pm 0.04"]),
    ("after", ["172.57 ± 0.29 GeV", "172.57 ± 0.29 eV", "1.23(4) m", "1.23(4)mm", "20.0(1) °C", "0.510 998 950 69(16) MeV", "10 973 731.568 157(12) m^-1",
               "1.602 176 634e-19 (exact)", "1.23(4) (k=2)", "1.23(4)k", "1.23 ± 0.04 (95 CL)"]),
    ("space", ["1.23 (4)", "1.23(4) e-5", "(1.23 ± 0.04) e-5", "1.23 456(7)", "1.2345 678(9)", "1234 567(8)", "1.234 (5)", "1.234 56789(1)", "2.418 884 326509(47)", "12 3456(7)"]),
    (None, ["abc", "nan", "1.23(4)e1000", "1.23(4) [bias]", "2.0 ± inf", "1.23(4)[bias 0.1]", "1.23 +- 0.04", "1.23(-4)", "1.23 ± -0.04"]),
])
def test_the_first_cause_is_named(cause, texts):
    """One cause, the first in the order of the text, and no other: groups of three digits are never blamed when they are right."""
    for text in texts:
        with pytest.raises(ec.InputError) as e:
            read(text)
        message = str(e.value)
        assert [c for c in CAUSES if CAUSES[c] in message] == [cause] * (cause is not None), text
        assert "leave out" not in message and "remove" not in message


def test_the_advice_for_a_relative_standard_deviation():
    q = eval("ec.Model(order=1).input(1.23, std=0.04 * 1.23)", {"ec": ec})
    assert q.std == pytest.approx(0.0492, rel=1e-14)


def test_an_exponent_of_zero_changes_nothing():
    assert read("1.23e0 ± 0.04") == read("1.23 ± 0.04e0") == (1.23, 0.04)
    assert read("1.23(4)e+00 [bias 0.01]", order=2) == (1.23, 0.04, 0.01)


def test_a_number_beyond_the_floats():
    for text in ("1.23(4)e400", "1e400 ± 1e1", "-1e400 ± 1e1", "1e1 ± 1e400"):
        with pytest.raises(ec.InputError, match=f"cannot read '{re.escape(text)}': .*range of the floats"):
            read(text)
    with pytest.raises(ec.InputError, match="got the text '1.5'$"):
        ec.Model(order=1).input("1.5", std=10**400)


def test_a_long_text_is_cut_in_the_message():
    with pytest.raises(ec.InputError) as e:
        read("1" * 100000)
    assert len(str(e.value)) < 600


def test_a_bias_assumed_zero_is_read_as_declared():
    """The help says it: [bias 0] is written for both."""
    m = ec.Model(order=2)
    q = m.input(1.5, std=0.1)
    assert f"{q:S}" == "1.50(10) [bias 0]" and q.summary().assumed_zero_bias == ("x0",)
    assert m.input(f"{q:S}").summary().assumed_zero_bias == ()
    help = " ".join(ec.Model.input.__doc__.split())
    assert "``[bias 0]``, or ``[bias 0.00]``, declares a bias of zero, even when" in help and "exponent" in help


def test_a_text_and_a_standard_deviation():
    m = ec.Model(order=1)
    for text, options in (("1.23(4)", dict(std=0.04)), ("1.23", {})):       # a NumPy string is shown as the text it holds
        with pytest.raises(ec.InputError) as e:
            m.input(np.str_(text), **options)
        assert repr(text) in str(e.value) and "str_" not in str(e.value)
    for options in (dict(std=0.04), dict(variance=0.0016), dict(std=0.0)):
        with pytest.raises(ec.InputError, match="the text gives the standard deviation"):
            m.input("1.23(4)", **options)
    for text, options, advice in (("1.23", dict(std=0.04), "input(1.23, std=0.04)"), (" 12", dict(variance="4"), "input(12.0, variance=4.0)")):
        with pytest.raises(ec.InputError, match="value must be a real number, got the text") as e:         # a column of a file, not converted
            m.input(text, **options)
        assert advice in str(e.value) and "gives the standard deviation" not in str(e.value)
        assert eval("ec.Model(order=1)." + advice, {"ec": ec}).std in (0.04, 2.0)
    for text, options in (("abc", dict(std=0.04)), ("nan", dict(std=0.04)), ("1.23", dict(std="abc")), ("1.23", dict(std=[1.0]))):
        with pytest.raises(ec.InputError, match=f"got the text '{text}'$"):          # nothing to advise
            m.input(text, **options)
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
    for texts in (["1.23 ± 0.04"], ["1.23+/-0.04"]):
        with pytest.raises(ec.InputError, match="ec.array"):
            m.input_array(texts)
    for values in (np.array(["1.23(4)", "2.5 ± 0.1"], dtype=object), np.array([["1.23(4)"], ["2.5 ± 0.1"]])):
        with pytest.raises(ec.InputError) as e:
            m.input_array(values, std=0.1)
        a = eval(re.search(r"ec\.array\(\[.*?\]\)(\.reshape\(.*\))?", str(e.value)).group(), {"ec": ec, "m": m, "np": np, "texts": values})
        assert a.shape == values.shape and a.std.ravel().tolist() == [0.04, 0.1]
    for values in (["1.23", "2.0"], np.array(["1.23", "2.0"], dtype=object)):        # numbers, not converted
        with pytest.raises(ec.InputError) as e:
            m.input_array(values, std=0.1)
        assert "ec.array" not in str(e.value)
        numbers = eval(re.search(r"np\.array\(.*?\)", str(e.value)).group(), {"np": np, "texts": values})
        assert m.input_array(numbers, std=0.1).values.tolist() == [1.23, 2.0]
    for values in ([1.0, None], [[1.0, 2.0], [3.0]]):
        with pytest.raises(ec.InputError, match="values must be an array of real numbers$"):
            m.input_array(values, std=0.1)
    with pytest.raises(ec.InputError, match="values must be an array of real numbers: .*1.23"):
        m.correlated(texts, cov=np.eye(2))
    with pytest.raises(ec.CovarianceError, match="the covariance matrix must be an array of real numbers: "):
        m.correlated([1.0, 2.0], cov=[[1.0, 0.0], [1.0]])
    for values, bad in ((["1.0", ""], "''"), (["abc"], "'abc'")):       # an empty cell, a word: the element is shown, no advice
        with pytest.raises(ec.InputError, match="values must be an array of real numbers: .*" + bad) as e:
            m.input_array(values, std=0.1)
        assert not any(w in str(e.value) for w in ("ec.array", "np.array", "str_"))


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
    for text, std in [("1.23", 0.01), ("1.23(4.5)", 4.5), ("1.23 ± 0.04e-5", 4e-7), ("1.23e-5 ± 0.04", 0.04), ("(1.23(4))", 0.04), ("2.70 ± 0.00", 0.0),
                      ("5.2 ± 1.3e-10", 1.3e-10), ("1234+/-0", 0.0)]:
        assert fromstr(text).s == std
        with pytest.raises(ec.InputError):
            read(text)
    with pytest.raises(ValueError):
        fromstr("1.23(4) [bias 0.01]")
    assert (read("1.23(4)e-5")[1], fromstr("1.23(4)e-5").s) == (4e-7, 4.0000000000000003e-07)
