"""``format(q, spec)`` for a quantity (internal).

The codes are a part of those of ``uncertainties``: ``[[fill]align][width][.precision][u][f|e][S]``. The value and
the standard deviation are rounded at the same decimal place 10**last, which is given by ``.3f`` (decimals), by ``.3e``
(decimals of the larger of the two, with one exponent for both) or, with ``u`` or without a precision, by the standard
deviation: ``.2u`` keeps two of its digits, and ``u`` the number of digits of the Particle Data Group (*Review of
Particle Physics* 2024, Introduction, § 5.3: two if the first three digits are at most 354, one up to 949; from 950 on
they become 1000, and two are kept). ``S`` gives the short form 2.70(15) of the GUM (§ 7.2.2). The width is that of the
whole text.

At the second order the bias follows in brackets, at the same decimal place. One that would be written 0.00 without
being zero is written with one significant digit of its own, so that only a zero bias is shown as 0; next to a common
exponent it has an exponent too.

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

_SPEC = re.compile(r"(?:(.)?([<>^]))?([1-9][0-9]*)?(?:\.([0-9]{1,3}))?(u)?([fe])?(S)?")
_EXACT = decimal.Context(prec=2000, rounding=decimal.ROUND_HALF_EVEN, Emin=-9999, Emax=9999)     # 309 + 999 digits at most


def format_quantity(q, spec: str, numbers=None, end: str = "") -> str:
    """``numbers``: the value, the uncertainty and the bias, if they are not those of a quantity; ``end`` follows the text."""
    m = _SPEC.fullmatch(spec)
    fill, align, width, prec, u, kind, short = m.groups() if m else (None,) * 7
    n = None if prec is None else int(prec)
    if m is None or (n is not None and not (u or kind)) or (u and n == 0):
        raise InputError(f"invalid format specification {spec!r} for a quantity: write '.3f' or '.3e' (decimals), '.2u' "
                         "(digits of the standard deviation) or 'u' (their number chosen by the rule of the Particle "
                         "Data Group), then 'S' for the short form 2.70(15); an alignment and a width come first, as in "
                         "'>12.2uS'")
    text = _text(*(numbers or (q._v, q.std, q._a)), n, u, kind, short) + end if u or kind or short else str(q)
    return format(text, f"{fill or ''}{align or '>'}{width or ''}")


def _leading(x: float, digits: int) -> int:
    """The exponent of the first digit of x once rounded to that many significant digits (0 for x = 0)."""
    return int(f"{x:.{digits - 1}e}".partition("e")[2])


def _last_digit(s: float, digits: int | None) -> int:
    """The exponent of the last digit kept of an uncertainty s > 0 (digits None: the Particle Data Group)."""
    if digits is None:
        d = decimal.Decimal.from_float(s)
        return d.adjusted() - ((d.as_tuple().digits + (0, 0))[:3] <= (3, 5, 4))     # 950 to 999: 9.6 is 10
    return _leading(s, digits) - digits + 1


def _text(v, s, b, n, u, kind, short) -> str:
    err = s or abs(b or 0.0)                                # without a standard deviation, the bias gives the digits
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

    def rounded(x, e=0):
        return _EXACT.scaleb(_EXACT.quantize(decimal.Decimal.from_float(x), unit), -e)

    e = rounded(ref).adjusted() if ref else 0
    common = kind == "e" or (kind is None and (last > 0 or e < -4))
    e, exponent = (e, f"e{e:+03d}") if common else (0, "")
    r = rounded(s, e)
    std = f"{r:f}" if s else "0"
    if short and r:
        std = std.lstrip("0.")
    elif s and std == "0":
        std = "0."                                          # rounded to zero, not zero
    text = f"{rounded(v, e):f}({std}){exponent}" if short else f"{rounded(v, e):f} ± {std}"
    if common and not short:
        text = f"({text}){exponent}"
    if b is None:
        return text
    r = rounded(b, e)
    small = f"{b:.0e}" if common else f"{b:.1g}"
    return f"{text} [bias {f'{r:f}{exponent}' if r else small if b else '0'}]"
