"""``format(q, spec)`` for a quantity, and the reading of the text it writes (internal).

The codes are a part of those of ``uncertainties``: ``[[fill]align][width][.precision][u][f|e][S][L]``. The value and
the standard deviation are rounded at the same decimal place 10**last, which is given by ``.3f`` (decimals), by ``.3e``
(decimals of the larger of the two, with one exponent for both) or, with ``u`` or without a precision, by the standard
deviation: ``.2u`` keeps two of its digits, and ``u`` the number of digits of the Particle Data Group (*Review of
Particle Physics* 2024, Introduction, § 5.3: two if the first three digits are at most 354, one up to 949; from 950 on
they become 1000, and two are kept). ``S`` gives the short form 2.70(15) of the GUM (§ 7.2.2), and
``L`` (after or before ``S``) the same text for LaTeX. The width is that of the whole text.

At the second order the bias follows in brackets, at the same decimal place. One that would be written 0.00 without
being zero is written with one significant digit of its own, so that only a zero bias is shown as 0; next to a common
exponent it has an exponent too. A bias of half a unit of that place is written so, as 0.005 beside 2.70 ± 0.15: the text 0.0005 of
the bias 0.00049, once read, is then written again 0.0005, not 0.001.

The two ends of a simulated interval are written as the value of a quantity is: at one decimal place, with one power of ten for
the two, so that an end may be rounded to 0.00. Half the length has the part of the standard deviation.

Every number is rounded once, from the exact value of its float, to nearest, ties to even. The digits are those of
``uncertainties`` 3.2.3 except where that package divides by the power of ten before it rounds (ties, as 862.8 ± 45 with
``.1u``: 0.4 here, 0.5 there) or reads the three digits of a deviation such as 0.355, whose float is below it; where
``f``, without a number of digits, meets a standard deviation of 95 to 99, 950 to 999, and so on (written as it is here,
as 100, 1000 there); where a deviation is rounded to zero (``0.`` here, ``0`` there); and where it is zero, when no
decimals are asked for (the whole value here).
"""

from __future__ import annotations

import decimal
import re

from .errors import InputError

_SPEC = re.compile(r"(?:(.)?([<>^]))?([1-9][0-9]*)?(?:\.([0-9]{1,3}))?(u)?([fe])?(SL?|LS?)?")
_EXACT = decimal.Context(prec=2000, rounding=decimal.ROUND_HALF_EVEN, Emin=-9999, Emax=9999)     # 309 + 999 digits at most


def format_quantity(q, spec: str, numbers=None, end: str = "") -> str:
    """``numbers``: the value, the uncertainty and the bias, if they are not those of a quantity, or the list of the two ends of a simulated
    interval; ``end`` follows the text of an interval."""
    m = _SPEC.fullmatch(spec)
    fill, align, width, prec, u, kind, form = m.groups("") if m else ("",) * 7
    n = int(prec) if prec else None
    if end and "S" in form:
        raise InputError("the number in parentheses of the short form 10.20(13) is a standard deviation: write an interval "
                         "with '.2u' or '.2f'")
    if m is None or (n is not None and not (u or kind)) or (u and n == 0):
        raise InputError(f"invalid format specification {spec!r} for a quantity: write '.3f' or '.3e' (decimals), '.2u' "
                         "(digits of the standard deviation) or 'u' (their number chosen by the rule of the Particle "
                         "Data Group), then 'S' for the short form 2.70(15) and 'L' for LaTeX; an alignment and a width come "
                         "first, as in '>12.2uS'")
    if not (u or kind or form):
        text = str(q)
    elif isinstance(numbers, list):
        rounded, exponent = _rounding(max(numbers, key=abs), 0.5 * numbers[1] - 0.5 * numbers[0], n, u, kind)
        text = f"[{', '.join(f'{rounded(x):f}' for x in numbers)}]{exponent}{end}"
    else:
        text = _text(*(numbers or (q._v, q.std, q._a)), n, u, kind, "S" in form) + end
    return format(_latex(text) if "L" in form else text, f"{fill}{align or '>'}{width}")


def _latex(text: str) -> str:
    """The same text for the math mode of LaTeX, without a package: 1.23(4) \\times 10^{3}, with the same digits."""
    text = re.sub(r"^\((.*)\)(?=e)", r"\\left(\1\\right)", text)
    text = re.sub(r"e([-+][0-9]+)", lambda m: rf" \times 10^{{{int(m[1])}}}", text)
    for plain, tex in (("±", r"\pm"), (" [bias -", " [bias {-}"), (" [bias ", r"\ [\mathrm{bias}\ "),      # {-}: a sign, not a difference
                       (" (", r"\ ("), (" %", r"\,\%"), (", ", r",\ "), ("df", r"\mathrm{df}"), ("inf", r"\infty")):      # of an interval
        text = text.replace(plain, tex)
    return text


def _leading(x: float, digits: int) -> int:
    """The exponent of the first digit of x once rounded to that many significant digits (0 for x = 0)."""
    return int(f"{x:.{digits - 1}e}".partition("e")[2])


def _last_digit(s: float, digits: int | None) -> int:
    """The exponent of the last digit kept of an uncertainty s > 0 (digits None: the Particle Data Group)."""
    if digits is None:
        d = decimal.Decimal.from_float(s)
        return d.adjusted() - ((d.as_tuple().digits + (0, 0))[:3] <= (3, 5, 4))     # 950 to 999: 9.6 is 10
    return _leading(s, digits) - digits + 1


def _rounding(v, err, n, u, kind):
    """The function that rounds a number at the decimal place chosen for the value v and its error err, in units of their common power
    of ten, and the text of this power ("" if there is none)."""
    ref = max(abs(v), err)
    if n is not None and not u:
        last = -n if kind == "f" else _leading(ref, n + 1) - n
    elif err:
        last = _last_digit(err, n)
    else:                                                   # no error at all: the shortest writing of the value
        last = decimal.Decimal(repr(float(v))).as_tuple().exponent
    if kind == "f":
        last = min(last, 0)
    unit = decimal.Decimal((0, (1,), last))

    def rounded(x):
        return _EXACT.quantize(decimal.Decimal(x), unit)

    e = rounded(ref).adjusted() if ref else 0
    if kind == "e" or (not kind and (last > 0 or e < -4)):
        return lambda x: _EXACT.scaleb(rounded(x), -e), f"e{e:+03d}"
    return rounded, ""


def _text(v, s, b, n, u, kind, short) -> str:
    rounded, exponent = _rounding(v, s or abs(b or 0.0), n, u, kind)     # without a standard deviation, the bias gives the digits
    r = rounded(s)
    std = f"{r:f}" if s else "0"
    if short and r:
        std = std.lstrip("0.")
    elif s and std == "0":
        std = "0."                                          # rounded to zero, not zero
    text = f"{rounded(v):f}({std}){exponent}" if short else f"{rounded(v):f} ± {std}"
    if exponent and not short:
        text = f"({text}){exponent}"
    if b is None:
        return text
    r = rounded(decimal.Decimal(repr(float(b)))) and rounded(b)      # half a unit, 0.005, whatever its float, is rounded to zero (to even)
    small = f"{b:.0e}" if exponent else f"{b:.1g}"
    return f"{text} [bias {f'{r:f}{exponent}' if r else small if b else '0'}]"


_GAP = "[ \u00a0\u2009\u202f]"                                # between groups of three digits, counted from the point: 6.674 30
_DEC = rf"(?:(?:[0-9]{{3}}{_GAP})+[0-9]{{1,4}}|[0-9]*)"         # CODATA leaves a last group of four digits
_NUM = rf"(?:(?:[1-9][0-9]{{0,2}}(?:{_GAP}[0-9]{{3}})+|[0-9]+)(?:\.{_DEC})?|\.(?=[0-9]){_DEC})"
_EXP = r"([eE][+-]?[0-9]{1,3})?"
_SHORT = re.compile(rf"([+-]?{_NUM})\(({_NUM})\){_EXP}")
_PLUS_MINUS = re.compile(rf"([+-]?{_NUM}){_EXP}\s*±\s*({_NUM}){_EXP}")
_COMMON = re.compile(rf"\(([+-]?{_NUM})\s*±\s*({_NUM})\){_EXP}")
_BIAS = re.compile(rf"(.*\S)\s+\[bias ([+-]?{_NUM}){_EXP}\]", re.S)


def _match(text: str):
    return _SHORT.fullmatch(text) or _COMMON.fullmatch(text) or _PLUS_MINUS.fullmatch(text)


def read_quantity(text: str) -> tuple[float, float, float | None]:
    """The value, the standard deviation and the bias (None if none is written) of a text such as "1.23(4)", "1.23 ± 0.04",
    "(1.23+/-0.04)e-5", then "[bias 0.01]": what ``format`` writes. Each number is the float nearest to the decimal number
    written. A text with two possible readings is refused, and so is a standard deviation of zero, or rounded to zero."""
    def refuse(why):
        raise InputError(f"cannot read {str(text) if len(text) <= 60 else text[:57] + '...'!r}: {why}")

    main, b = text.strip().replace("\u2212", "-").replace("+/-", "±"), None
    if m := _BIAS.fullmatch(main):
        main, b, eb = m.groups("")
        b = re.sub(_GAP, "", b)
    if not (m := _match(main)):                             # a cause is given only when the text alone settles it
        why = ""
        if re.fullmatch(rf"[+-]?{_NUM}{_EXP}", main):
            why = "no standard deviation is written (for an exact constant, give input(value, std=0)); "
        elif _match(re.sub("(?<=[0-9]),(?=[0-9])", "", main)) and not re.search(r"\.[0-9]*,", main):       # 1.234,5 is 1234.5
            why = "a comma is not read, for 1,234 write 1.234 or 1234; "
        refuse(why + "write one value and one standard deviation, in the same unit, as '1.23(4)', '1.23 ± 0.04' or '1.23(4)e-5', "
               "or give numbers, input(value, std=...)")
    *numbers, last = (re.sub(_GAP, "", g) for g in m.groups(""))
    if m.re is _PLUS_MINUS:
        (v, ev, s), es, e = numbers, last, ""
    else:
        (v, s), ev, es, e = numbers, last, last, last
    decimals = len(v.partition(".")[2])
    if m.re is _SHORT and "." not in s:                     # in units of the last digit of the value
        es = f"e{int(e[1:] or 0) - decimals}"
    value, std = float(v + ev), float(s + es)
    if max(abs(value), std) == float("inf"):
        refuse("a number lies beyond the range of the floats (about 1.8e308)")
    if not std:
        refuse("the standard deviation is zero, or was rounded to zero; write more digits or, for an exact constant, give numbers, "
               "input(value, std=0)")
    if m.re is _SHORT and "." in s and len(s.partition(".")[2]) != decimals:
        refuse(f"({s}) and {v} do not have the same number of decimals; write the standard deviation in full, after ±")
    if bool(ev) != bool(es) and m.re is _PLUS_MINUS and int((ev or es)[1:]):
        bias = "" if b is None else f" [bias {b}{eb}]"
        refuse(f"is the power of ten that of both numbers? Write '({v} ± {s}){ev or es}{bias}' if it is, and "
               f"'{v}{ev or 'e0'} ± {s}{es or 'e0'}{bias}' if it is not")
    if b is not None and int(e[1:] or 0) and not eb and float(b):
        refuse(f"is the exponent {e} also that of the bias? Write '{main} [bias {b}{e}]' if it is, and "
               f"'{main} [bias {b}e0]' if it is not")
    return value, std, None if b is None else float(b + eb)
