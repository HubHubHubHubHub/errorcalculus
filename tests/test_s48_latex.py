"""The code L of ``format``: the text of the same code without L, written for LaTeX, as `uncertainties` writes it; the bias in brackets."""

import random
import re

import numpy as np
import pytest

import errorcalculus as ec

Q = (2.6997176151520064, 0.1453842429031768)
BIAS = r"\ [\mathrm{bias}\ "


def quantity(value, std, bias=None):
    m = ec.Model(order=1 if bias is None else 2)
    return m.input(value, std=std) if bias is None else m.input(value, std=std, bias=bias)


@pytest.mark.parametrize("args, spec, text", [
    (Q, "L", r"2.70 \pm 0.15"),
    (Q, "SL", "2.70(15)"),
    (Q, "LS", "2.70(15)"),
    (Q, ".1uSL", "2.7(1)"),
    (Q, ".3fL", r"2.700 \pm 0.145"),
    (Q, ".3eL", r"\left(2.700 \pm 0.145\right) \times 10^{0}"),
    ((1234.0, 42.0), "uL", r"\left(1.23 \pm 0.04\right) \times 10^{3}"),
    ((1234.0, 42.0), "SL", r"1.23(4) \times 10^{3}"),
    ((-1.234e-7, 4.2e-9), "SL", r"-1.23(4) \times 10^{-7}"),
    ((1.234e-105, 4.2e-107), "SL", r"1.23(4) \times 10^{-105}"),
    ((1.0, 0.0), ".3fL", r"1.000 \pm 0"),
    ((*Q, 0.0123), ".2uSL", "2.70(15)" + BIAS + "0.01]"),
    ((*Q, 0.0), "SL", "2.70(15)" + BIAS + "0]"),
    ((*Q, -7.6e-5), ".3fL", r"2.700 \pm 0.145" + BIAS + r"{-}8 \times 10^{-5}]"),
    ((1234.0, 42.0, 17.0), "L", r"\left(1.23 \pm 0.04\right) \times 10^{3}" + BIAS + r"0.02 \times 10^{3}]"),
    ((400.0, 80.0, 4.0), "SL", r"4.0(8) \times 10^{2}" + BIAS + r"4 \times 10^{0}]"),
    ((400.0, 80.0, 0.0), "SL", r"4.0(8) \times 10^{2}" + BIAS + "0]"),
    ((1.0, 0.0, -0.005), "L", r"1.000 \pm 0" + BIAS + "{-}0.005]"),
])
def test_written_by_hand(args, spec, text):
    assert format(quantity(*args), spec) == text


def test_width():
    """The width is that of the LaTeX text."""
    q = quantity(*Q)
    assert f"{q:20L}" == r"2.70 \pm 0.15".rjust(20) and f"{q:L<20SL}" == "2.70(15)".ljust(20, "L")


def number(text):
    """The float of a number written for LaTeX."""
    return float(re.sub(r" \\times 10\^\{(-?[0-9]+)\}$", r"e\1", text))


def test_the_numbers_are_those_of_the_text_without_L():
    rng = random.Random(480)
    seen = 0
    for _ in range(3000):
        q = quantity(rng.choice([-1, 1]) * 10**rng.uniform(-9, 9), 10**rng.uniform(-9, 9), rng.choice([0, -1, 1]) * 10**rng.uniform(-9, 9))
        spec = rng.choice(["S", "u", ".1uS", ".2u", ".3f", ".2e", ".2ueS"])
        plain, latex = format(q, spec), format(q, spec + "L")
        (main, b), (tex, tex_b) = plain[:-1].split(" [bias "), latex[:-1].split(BIAS)
        assert number(tex_b.replace("{-}", "-")) == float(b)
        assert not re.search(r"±|e[-+]", latex) and latex.count("{") == latex.count("}")
        assert re.findall(r"[-0-9.]+", main.split("e")[0]) == re.findall(r"[-0-9.]+", tex.split(r" \times")[0])
        exponent = re.search(r"10\^\{(-?[0-9]+)\}$", tex)
        assert (int(exponent[1]) if exponent else None) == (int(main.split("e")[1]) if "e" in main else None)
        seen += exponent is not None
    assert seen > 1000


def test_uncertainties():
    ufloat = pytest.importorskip("uncertainties").ufloat
    rng = np.random.default_rng(481)
    specs = ["L", "SL", "LS", "uL", ".1uSL", ".2uSL", ".3uL", ".2ufL", ".2ueSL", ".3fL", ".2eL", ".3eSL"]
    for i in range(2400):
        v = float(rng.choice([-1, 1]) * 10**rng.uniform(-7, 7))
        s = float(abs(v) * 10**rng.uniform(-6, 1))
        assert format(quantity(v, s), specs[i % 12]) == format(ufloat(v, s), specs[i % 12]), (v, s, specs[i % 12])
    assert format(quantity(3.0, 0.2), ".0fL") == r"3 \pm 0." and format(ufloat(3.0, 0.2), ".0fL") == r"3 \pm 0"      # as without L


def test_an_interval():
    i = ec.Model(order=1).input(10.2, std=0.4, df=4).interval()
    end = r"\ (95\,\%,\ k = 2.78,\ \mathrm{df} = 4)"
    assert f"{i:.2uL}" == r"10.2 \pm 1.1" + end and f"{i:.1eL}" == r"\left(1.0 \pm 0.1\right) \times 10^{1}" + end
    y = ec.Model(order=2).input(1.0, std=0.05, bias=0.003).interval(0.99)
    assert f"{y:.3fL}" == r"1.000 \pm 0.129" + BIAS + r"0.003]\ (99\,\%,\ k = 2.58,\ \mathrm{df} = \infty)"
    for spec in ("SL", "LS", ".2uSL", "S"):
        with pytest.raises(ec.InputError, match="standard deviation.*'.2u'"):
            format(i, spec)
    assert f"{i:S<50.2uL}" == f"{i:.2uL}".ljust(50, "S")                       # S is a fill here


def test_arrays_and_complex_quantities_refuse_it_as_the_other_codes():
    m = ec.Model(order=1)
    a, z = m.input_array([1.0, 2.0], std=0.1), m.complex_input(1 + 2j, std=0.1, pseudo_variance=0.0)
    with pytest.raises(ec.UnsupportedOperationError) as e:
        f"{a:.2uSL}"
    assert eval(re.search(r"\[f.*? in a\]", str(e.value)).group(), {"a": a}) == ["1.00(10)", "2.00(10)"]
    with pytest.raises(ec.UnsupportedOperationError) as e:
        f"{z:.2uSL}"
    parts = re.findall(r'f"\{.*?\}"', str(e.value))
    assert [eval(part, {"z": z}) for part in parts] == ["1.000(71)", "2.000(71)"]
