"""``str(q)`` keeps two digits of the standard deviation, as ``f"{q:.2u}"``; ``repr(q)`` keeps every digit."""

import csv
import io
import json
import logging
import random
import re
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec


def quantity(value, std, bias=None):
    m = ec.Model(order=1 if bias is None else 2)
    return m.input(value, std=std) if bias is None else m.input(value, std=std, bias=bias)


@pytest.mark.parametrize("args, text", [
    ((2.6997176151520064, 0.1453842429031768), "2.70 ± 0.15"),
    ((2.6997176151520064, 0.1453842429031768, 0.014038531598790434), "2.70 ± 0.15 [bias 0.01]"),
    ((1.0, 0.1, 0.0), "1.00 ± 0.10 [bias 0]"),
    ((50000838.0, 31.7), "50000838 ± 32"),
    ((1234567.0, 4200.0), "(1.2346 ± 0.0042)e+06"),
    ((6.6743e-11, 1.5e-15), "(6.67430 ± 0.00015)e-11"),
    ((0.3, 0.0), "0.3 ± 0"),                            # an exact number: its shortest writing, whole
    ((0.1 + 0.2, 0.0, 0.0), "0.30000000000000004 ± 0 [bias 0]"),
    ((299792458.0, 0.0), "299792458.0 ± 0"),
    ((1.0, 0.0, -0.005), "1.0000 ± 0 [bias -0.0050]"),  # no standard deviation: two digits of the bias
    ((10.0, 0.012, 3.4567), "10.000 ± 0.012 [bias 3.457]"),        # a dominant bias: value - bias keeps the digits of the deviation
    ((2.7, 0.15, 8.4e-7), "2.70 ± 0.15 [bias 8e-07]"),
    ((-0.0, 0.0), "-0.0 ± 0"),
])
def test_written_by_hand(args, text):
    q = quantity(*args)
    assert str(q) == f"{q}" == format(q, "") == "%s" % q == text
    assert f"{q:>60}" == text.rjust(60)


def test_a_power_of_ten_as_in_the_changelog():
    assert str(ec.Model(order=1).input(146200.0, std=1500.0)) == "(1.462 ± 0.015)e+05"


def test_repr_keeps_every_digit():
    rng = random.Random(482)
    for _ in range(300):
        v, s, b = rng.uniform(-9, 9) * 10**rng.uniform(-9, 9), 10**rng.uniform(-9, 9), rng.uniform(-1, 1)
        assert repr(quantity(v, s)) == f"{quantity(v, s)!r}" == f"Quantity(value={v!r}, std={s!r})"
        assert repr(quantity(v, s, b)) == f"Quantity(value={v!r}, std={s!r}, bias={b!r})"
        assert str([quantity(v, s)]) == f"[Quantity(value={v!r}, std={s!r})]"          # a list prints the repr of its elements


def test_what_is_lost():
    """Half a unit of the second digit of the deviation at most: 1/20 of the deviation for the value, 5 % for the deviation."""
    rng = random.Random(483)
    m = ec.Model(order=1)
    for _ in range(2000):
        v, s = rng.choice([-1, 1]) * 10**rng.uniform(-9, 9), 10**rng.uniform(-9, 9)
        q = m.input(str(quantity(v, s)))                # always read: one power of ten for both numbers
        assert abs(Fraction(q.value) - Fraction(v)) <= Fraction(s) * Fraction(51, 1000)
        assert abs(q.std - s) <= 0.051 * s


def test_an_overflowing_deviation_is_printed():
    """``std`` refuses it; ``print`` must not fail."""
    m = ec.Model(order=1)
    q = m.input(1.0, std=1.5e308) + m.input(1.0, std=1.5e308)
    assert str(q) == "2.0 ± inf"
    m = ec.Model(order=2)
    q = m.input(1.0, std=1.5e308, bias=0.25) + m.input(1.0, std=1.5e308, bias=0.0)
    assert str(q) == "2.0 ± inf [bias 0.25]"


def test_a_complex_quantity_rounds_each_part():
    """The digits of a part are those of its own deviation; -0.0 stays, it chooses the side of a branch cut."""
    m = ec.Model(order=1)
    z = ec.complex_quantity(m.input(1.23456, std=0.0123), m.input(-20.5, std=3.0))
    assert str(z) == f"{z}" == "(1.235 ± 0.012) + i(-20.5 ± 3.0)" and "value=1.23456" in repr(z)
    assert str(ec.complex_quantity(m.input(-1.5, std=0.1), -0.0)).endswith("+ i(-0.0 ± 0)")


def test_an_array_prints_every_digit():
    a = ec.Model(order=1).input_array([1.23456, 2.0], std=0.1)
    assert str(a) == repr(a) and "1.23456" in str(a)


def test_a_file_of_texts():
    """csv, json, savetxt and logging call str: the numbers are written one by one to keep them, as the documentation says."""
    q = quantity(2.6997176151520064, 0.1453842429031768)
    out = io.StringIO()
    csv.writer(out).writerows([[q], [q.value, q.std]])
    short, full = out.getvalue().splitlines()
    assert short == "2.70 ± 0.15" and [float(x) for x in full.split(",")] == [q.value, q.std]
    assert json.loads(json.dumps(q, default=str)) == logging.LogRecord("", 20, "", 1, "%s", (q,), None).getMessage() == short
    table = io.StringIO()
    np.savetxt(table, np.array([q], dtype=object), fmt="%s")
    assert table.getvalue().strip() == short


def test_a_summary_prints_every_digit():
    q = quantity(2.6997176151520064, 0.1453842429031768)
    assert str(q.summary()) == "2.6997176151520064 ± 0.1453842429031768"


def test_the_former_text():
    """The expressions of the help give the text of 0.8, character for character."""
    doc = " ".join(ec.Quantity.__format__.__doc__.split())
    first, second = re.findall(r'``(f"\{q\.value!r\}.*?")``', doc)
    assert eval(first, {"q": quantity(0.1 + 0.2, 1e-5)}) == "0.30000000000000004 ± 1e-05"
    assert eval(second, {"q": quantity(2.5, 0.25, 0.0)}) == "2.5 ± 0.25 [bias 0.0]"


def test_a_list_of_quantities_in_numpy():
    q = quantity(2.6997176151520064, 0.1453842429031768)
    assert "2.6997176151520064" in str(np.array([q, None], dtype=object))
