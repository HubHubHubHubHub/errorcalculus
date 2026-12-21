"""0.3.4: three defects of the real engine, each case with the neighbours it must not change.

P6  powers by an integer exponent: (1) an integer that the floats do not hold exactly (2**53 + 1, Fraction(2**64 + 1),
    np.uint64(2**64 - 1), or such an element of a list or an array) is refused for every base, before its conversion
    (its float loses its parity); (2) a negative base with an integer exponent outside [2 − 2^53, 2^53] is refused
    (p − 1 and p − 2 are rounded there, and the derivatives took the wrong sign); (3) an exponent that is not an
    integer but whose float is one (Fraction(2**53 + 1, 2)) is refused by DomainError where the base is negative.
    Integral Decimals, np.matrix exponents, deque and array.array (read by Python, as a list), memoryview of simple
    integers of at least 8 bytes (read by NumPy, as an array) and range (read lazily) are read as the others; what
    NumPy converts by an available array protocol on the instance is not read. The certified mode keeps its rules.
P2  np.stack and np.concatenate: an axis out of bounds was brought back into them by a modulo; it is refused, and so is
    an axis that is not an integer.
P5  a number beyond the range of the floats raised a bare OverflowError, and operands whose shapes do not broadcast a
    bare ValueError: both are named refusals (== and != keep their contract: unequal).
"""
import array
import collections
import ctypes
import warnings
import decimal
import operator
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec

N = 2 ** 53
BIG = 10 ** 400


def _bits(r):
    """Every float of a result (value, sharp, bias; element by element for an array), as hex strings."""
    if isinstance(r, ec.Quantity):
        out = [r.value] + list(r.sharp.values()) + ([] if r.model.order == 1 else [r.bias])
        return [float(t).hex() for t in out]
    out = list(np.ravel(r.values)) + list(np.ravel(r.gamma)) + ([] if r.model.order == 1 else list(np.ravel(r.bias)))
    return [float(t).hex() for t in out]


def _model(certified=False):
    m = ec.Model(order=2, certified=certified)
    neg = m.input(-1.0, std=0.1, name="neg")
    pos = m.input(1.0, std=0.1, name="pos")
    arr = m.input_array([-1.0, 1.0], std=[0.1, 0.2], name="arr")
    return m, neg, pos, arr


def _ways(q, qa, p):
    """Every path of a power by the number p (scalars, arrays, np.power, delegation to an array)."""
    return [lambda: q ** p, lambda: pow(q, p), lambda: np.power(q, p), lambda: qa ** p, lambda: np.power(qa, p),
            lambda: q ** np.array([p]), lambda: qa ** [p, 2.0]]


# --- P6, rule 2: a negative base, an integer exponent outside [2 − 2^53, 2^53] ------------------------------------------
FAR = [float(N + 2), 1.0 - N, -float(N), 2.0 ** 64, 2.0 ** 60, -(2.0 ** 70)]


@pytest.mark.parametrize("p", FAR)
def test_p6_negative_base_far_exponent_refused(p):
    m, neg, pos, arr = _model()
    for f in _ways(neg, arr, p):
        with pytest.raises(ec.UnsupportedOperationError, match="wrong sign"):
            f()
    c = m.input(-2.0, std=0.0, name="c")                 # a constant too: the rule is written for every element
    with pytest.raises(ec.UnsupportedOperationError):
        c ** p


@pytest.mark.parametrize("p", FAR)
def test_p6_positive_base_and_minus_zero_unchanged(p):
    m, neg, pos, arr = _model()
    r = pos ** p                                         # 1 ** p: value 1, f' = p
    assert r.value == 1.0 and r.sharp["pos"] == p * 0.1
    z = m.input(-0.0, std=0.0, name="z")                 # −0.0 is not < 0
    if p > 0:
        assert (z ** p).value == 0.0
    else:
        with pytest.raises(ec.DomainError):              # 0 ** p, p < 0: refused as in 0.3.3
            z ** p


def test_p6_bounds_of_the_interval_are_computed_with_the_right_signs():
    m, neg, pos, arr = _model()
    r = neg ** float(N)                                  # p even: f = 1, f' = p·(−1)^(p−1) = −p
    assert r.value == 1.0 and r.sharp["neg"] == -float(N) * 0.1
    r = neg ** (2.0 - N)                                 # p even: f' = −p > 0
    assert r.value == 1.0 and r.sharp["neg"] == (N - 2.0) * 0.1
    r = neg ** float(N - 1)                              # p odd: f = −1, f' = p > 0
    assert r.value == -1.0 and r.sharp["neg"] == float(N - 1) * 0.1
    assert _bits(neg ** float(N)) == _bits(neg ** N) == _bits(np.power(neg, N))
    assert _bits(arr ** (2.0 - N)) == _bits(np.power(arr, 2.0 - N))


def test_p6_refusals_of_0_3_3_keep_their_priority():
    m = ec.Model(order=2)
    qa = m.input_array([-1.0, 0.0], std=[0.1, 0.0], name="qa")
    with pytest.raises(ec.DomainError):                  # 0 ** p, p < 0, before the new rule
        qa ** (1.0 - N)
    with pytest.raises(ec.DomainError):                  # a non-finite exponent
        qa ** float("inf")


def test_p6_certified_mode_unchanged_for_far_floats():
    m, neg, pos, arr = _model(certified=True)
    r = neg ** (2.0 ** 64)                               # exact rule: f' = −2^64
    assert r.value == 1.0 and r.sharp["neg"] == -(2.0 ** 64) * 0.1
    r = neg ** float(N + 2)
    assert r.sharp["neg"] == -float(N + 2) * 0.1


def test_p6_square_unchanged():
    m, neg, pos, arr = _model()
    assert _bits(np.square(neg)) == _bits(neg ** 2.0) == _bits(neg * neg)
    assert _bits(np.square(arr)) == _bits(arr ** 2.0)


# --- P6, rule 1: an integer exponent that the floats do not hold, for every base ----------------------------------------
INEXACT = [N + 1, -(N + 1), 2 ** 64 + 1, Fraction(2 ** 64 + 1), np.uint64(2 ** 64 - 1), np.int64(N + 1),
           np.array(N + 1), np.array(N + 1, dtype=object)]


@pytest.mark.parametrize("k", INEXACT, ids=repr)
def test_p6_inexact_integer_exponent_refused_for_every_base(k):
    m, neg, pos, arr = _model()
    q15 = m.input(1.5, std=0.1, name="q15")
    for q, qa in ((neg, arr), (pos, arr), (q15, arr)):
        for f in (lambda: q ** k, lambda: pow(q, k), lambda: np.power(q, k), lambda: qa ** k,
                  lambda: np.power(qa, k)):
            with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
                f()


@pytest.mark.parametrize("ks", [[2, N + 1], (2, N + 1), [[2], [N + 1]], np.array([2, N + 1], dtype=np.int64),
                                np.array([2, 2 ** 64 - 1], dtype=np.uint64),
                                np.array([2, 2 ** 64 + 1], dtype=object),
                                np.array([2, Fraction(2 ** 64 + 1)], dtype=object)], ids=repr)
def test_p6_inexact_integer_in_an_array_of_exponents(ks):
    m, neg, pos, arr = _model()
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        arr ** ks
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        np.power(pos, ks)


@pytest.mark.parametrize("k", [2 ** 60, N, Fraction(4), np.int64(3), True, False, 3, np.array(5),
                               np.array(4, dtype=object)], ids=repr)
def test_p6_exact_integers_unchanged(k):
    m, neg, pos, arr = _model()
    f = float(k.item() if isinstance(k, np.ndarray) else k)
    assert _bits(pos ** k) == _bits(pos ** f)
    assert _bits(np.power(pos, k)) == _bits(pos ** f)
    if abs(f) <= N:
        assert _bits(neg ** k) == _bits(neg ** f)
        assert _bits(arr ** k) == _bits(arr ** f)


def test_p6_exact_integer_arrays_unchanged():
    m, neg, pos, arr = _model()
    assert _bits(arr ** np.array([2, 3])) == _bits(arr ** np.array([2.0, 3.0]))
    assert _bits(arr ** [True, False]) == _bits(arr ** [1.0, 0.0])
    assert _bits(pos ** np.array([2 ** 60, N], dtype=np.int64)) == _bits(pos ** np.array([2.0 ** 60, float(N)]))
    big = np.full(1000, 3, dtype=np.int64)
    big[-1] = N + 1
    with pytest.raises(ec.UnsupportedOperationError):
        pos ** big


def test_p6_fraction_not_integer_still_rounded():
    m, neg, pos, arr = _model()
    q = m.input(1.5, std=0.1, name="q")
    assert _bits(q ** Fraction(1, 3)) == _bits(q ** (1 / 3))


def test_p6_certified_mode_keeps_uncertified_error():
    m, neg, pos, arr = _model(certified=True)
    for k in (N + 1, Fraction(2 ** 64 + 1), np.uint64(2 ** 64 - 1), np.int64(N + 1), np.array(N + 1)):
        with pytest.raises(ec.UncertifiedError):
            neg ** k
    with pytest.raises(ec.UncertifiedError):
        arr ** [2, N + 1]
    for k in (np.array(2 ** 54 + 1), np.array(2 ** 64 - 1, dtype=np.uint64)):   # 0-d: read exactly, not rounded
        with pytest.raises(ec.UncertifiedError):
            neg ** k
    assert _bits(neg ** np.array(2 ** 54)) == _bits(neg ** (2 ** 54))
    r = neg ** (2 ** 60)                                # held exactly: the exact rule, f' = −2^60
    assert r.value == 1.0 and r.sharp["neg"] == -(2.0 ** 60) * 0.1


def test_p6_integer_beyond_the_floats_as_exponent():
    m, neg, pos, arr = _model()
    for f in (lambda: pos ** BIG, lambda: np.power(pos, BIG), lambda: arr ** BIG, lambda: arr ** [2, BIG],
              lambda: pos ** Fraction(BIG)):
        with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
            f()
    with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
        arr ** [2, Fraction(BIG, 3)]                     # not an integer: refused at its conversion
    mc, negc, posc, arrc = _model(certified=True)
    for f in (lambda: posc ** BIG, lambda: arrc ** BIG, lambda: arrc ** [2, BIG]):
        with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
            f()


class _Sub(np.ndarray):
    pass


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")      # np.matrix
@pytest.mark.parametrize("make", [lambda: np.matrix([[N + 1, 3]]),
                                  lambda: np.array([N + 1, 2], dtype=np.int64).view(np.matrix),
                                  lambda: np.array([N + 1, 2], dtype=np.int64).view(_Sub),
                                  lambda: np.array([2, N + 1], dtype=object).view(_Sub)],
                         ids=["matrix", "int64 view matrix", "int64 subclass", "object subclass"])
def test_p6_subclass_of_ndarray_as_exponents(make):
    """Review A1: a 2-d subclass (np.matrix) or any subclass of ndarray is read element by element too."""
    ks = make()
    m, neg, pos, arr = _model()
    for f in (lambda: arr ** ks, lambda: np.power(arr, ks), lambda: neg ** ks, lambda: pos ** ks):
        with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
            f()


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")      # np.matrix
def test_p6_subclass_of_ndarray_exact_unchanged():
    m, neg, pos, arr = _model()
    assert _bits(arr ** np.matrix([[2, 3]])) == _bits(arr ** np.array([[2.0, 3.0]]))
    assert _bits(arr ** np.array([2, 3]).view(_Sub)) == _bits(arr ** np.array([2.0, 3.0]))


@pytest.mark.parametrize("ks", [[Decimal(N + 1), 2], (Decimal(N + 1), 2), np.array([Decimal(N + 1), 2], dtype=object),
                                Decimal(N + 1), np.array(Decimal(N + 1), dtype=object), [Decimal(-(2 ** 64 + 1))]],
                         ids=repr)
def test_p6_integral_decimal_not_held_refused(ks):
    """Review A2: an integral Decimal is an integer exponent (compared exactly with its float)."""
    m, neg, pos, arr = _model()
    for f in (lambda: arr ** ks, lambda: np.power(arr, ks), lambda: np.power(neg, ks), lambda: np.power(pos, ks)):
        with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
            f()
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        neg ** np.array([Decimal(N + 1)], dtype=object)


def test_p6_decimal_neighbours():
    m, neg, pos, arr = _model()
    assert _bits(arr ** [Decimal(4), Decimal(N)]) == _bits(arr ** [4.0, float(N)])      # held exactly
    assert _bits(pos ** np.array([Decimal("0.5")], dtype=object)) == _bits(pos ** np.array([0.5]))
    with pytest.raises(ec.DomainError, match="must be finite"):                         # NaN: as in 0.3.3
        arr ** [Decimal("nan"), 2]
    with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
        arr ** [Decimal("1e400"), 2]                    # integral, its float is not finite: rule 1 (was DomainError)
    with pytest.raises(ec.UnsupportedOperationError, match="wrong sign"):
        arr ** [Decimal(2 ** 60), 2]                    # held exactly, negative base: the rule of the far exponents


NOT_INTEGER = [Fraction(N + 1, 2), Fraction(2 ** 60 + 1, 2), Decimal(N + 1) / 2, Fraction(1, 10 ** 400),
               Fraction(10 ** 17 + 1, 10 ** 17), Decimal("1.00000000000000000001")]   # the last two: read as 1.0


@pytest.mark.parametrize("e", NOT_INTEGER, ids=repr)
def test_p6_not_integer_whose_float_is_one_negative_base(e):
    """Review A3: at x < 0 its float was taken for an integer exponent (x ** Fraction(2**53 + 1, 2) gave +1)."""
    m, neg, pos, arr = _model()
    scalar = [lambda: np.power(neg, e), lambda: np.power(neg, np.array(e, dtype=object))]
    if not isinstance(e, Decimal):
        scalar += [lambda: neg ** e, lambda: pow(neg, e)]
    for f in scalar:
        with pytest.raises(ec.DomainError, match="is not an integer"):
            f()
    for f in (lambda: arr ** e, lambda: np.power(arr, e), lambda: arr ** [e, 2], lambda: arr ** (e, 2.0),
              lambda: arr ** np.array([e, 2], dtype=object), lambda: neg ** np.array([e], dtype=object)):
        with pytest.raises(ec.DomainError, match="is not an integer"):
            f()
    c = m.input(-2.0, std=0.0, name="c")                 # a constant too
    with pytest.raises(ec.DomainError):
        np.power(c, e)


@pytest.mark.parametrize("e", NOT_INTEGER, ids=repr)
def test_p6_not_integer_whose_float_is_one_other_bases_unchanged(e):
    """A base ≥ 0 (and −0.0) reads it as a float, as in 0.3.3; the element of base ≥ 0 of an array too."""
    m, neg, pos, arr = _model()
    f = float(e)
    ref = (lambda q: np.power(q, Decimal(f))) if isinstance(e, Decimal) else (lambda q: q ** f)   # same path
    assert _bits(np.power(pos, e)) == _bits(ref(pos))
    z = m.input(-0.0, std=0.0, name="z")
    assert _bits(np.power(z, e)) == _bits(ref(z))
    one = m.input_array([1.0, 0.5], std=0.1, name="one")
    assert _bits(one ** [e, 2]) == _bits(one ** [f, 2.0])
    assert _bits(one ** (2, e)) == _bits(one ** (2.0, f))


def test_p6_not_integer_message_and_order():
    m, neg, pos, arr = _model()
    with pytest.raises(ec.DomainError) as info:          # review C4: not called an integer exponent
        neg ** Fraction(2 ** 60 + 1, 2)
    assert "integer exponent" not in str(info.value) and "outside the domain" in str(info.value)
    with pytest.raises(ec.DomainError, match="outside the domain"):     # before the rule of the far exponents
        arr ** [Fraction(N + 1, 2), 2.0 ** 64]
    with pytest.raises(ec.DomainError, match=r"\*\* 0.3333333333333333 is outside the domain of the power function$"):
        neg ** Fraction(1, 3)                            # a float that is not an integer: as in 0.3.3
    mc, negc, posc, arrc = _model(certified=True)
    for f in (lambda: negc ** Fraction(N + 1, 2), lambda: arrc ** [Fraction(N + 1, 2), 2],
              lambda: arrc ** [Decimal(N + 1) / 2, 2]):
        with pytest.raises(ec.UncertifiedError):         # the certified mode already refused it
            f()


def test_p6_rule_1_comes_first():
    """Review B2: the integer is read before its conversion, before the refusals of the domain."""
    m = ec.Model(order=2)
    for z in (m.input(0.0, std=1.0, name="z"), m.input(0.0, std=0.0, name="z0")):
        with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
            z ** -(N + 1)
        with pytest.raises(ec.DomainError):              # held exactly: the refusal of the domain, as in 0.3.3
            z ** -N


def test_p6_order_of_the_refusals():
    """Review (tour 2) C2: the order written in docs/api.md and the CHANGELOG."""
    m = ec.Model(order=2)
    nan = float("nan")
    a = m.input_array([-1.0, 0.0], std=[0.1, 0.0], name="a")
    az = m.input_array([-1.0, 0.0], std=[0.1, 1.0], name="az")
    d = m.input_array([-1.0, -0.5], std=0.1, name="d")
    z = m.input(0.0, std=1.0, name="z")
    H = Fraction(N + 1, 2)
    for f in (lambda: a ** [N + 1, nan], lambda: a ** [1j, N + 1], lambda: a ** [N + 1, 2, 3]):
        with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):    # (1) rule 1 first
            f()
    with pytest.raises(ec.UnsupportedOperationError, match="beyond the range"):       # (2) the conversion
        a ** [Fraction(BIG, 3), nan]
    for f in (lambda: z ** nan, lambda: a ** [H, nan], lambda: a ** [2.0 ** 64, nan], lambda: a ** [nan, 2, 3]):
        with pytest.raises(ec.DomainError, match="must be finite"):                    # (3) a non-finite exponent
            f()
    with pytest.raises(ec.InputError, match="cannot be broadcast"):                    # (4) the shapes
        a ** [H, 2, 3]
    for f in (lambda: a ** [H, -1.0], lambda: d ** [2.0 ** 64, 0.5], lambda: d ** [H, 0.5]):
        with pytest.raises(ec.DomainError, match="outside the domain of the power function$"):   # (5) the domain
            f()
    with pytest.raises(ec.NonDifferentiableError):                                     # (5) non-differentiable
        az ** [H, 0.5]
    with pytest.raises(ec.DomainError, match="is not an integer"):                     # (6) before (7)
        d ** [H, 2.0 ** 64]
    x2 = m.input(-2.0, std=0.1, name="x2")
    b = m.input_array([-1.0, 2.0], std=0.1, name="b")
    for f in (lambda: x2 ** H, lambda: b ** H):                                       # (6) before (8): 0.3.3 gave
        with pytest.raises(ec.DomainError, match="is not an integer"):                 # NonFiniteError
            f()
    for f in (lambda: x2 ** 2.0 ** 64, lambda: b ** 2.0 ** 64):                       # (7) before (8)
        with pytest.raises(ec.UnsupportedOperationError, match="wrong sign"):
            f()


def test_p6_decimal_on_a_scalar_quantity_as_in_0_3_3():
    """Review (tour 2) B1: a Decimal is not a real number for Python; x ** Decimal is the TypeError of 0.3.3."""
    m, neg, pos, arr = _model()
    for e in (Decimal(N + 1), Decimal(2), Decimal(N + 1) / 2):
        for f in (lambda: neg ** e, lambda: pow(pos, e)):
            with pytest.raises(TypeError, match="unsupported operand"):
                f()


def _containers(ks):
    return [range(ks[0], ks[0] + 1) if len(ks) == 1 else range(ks[0], ks[1] + 1, ks[1] - ks[0]),
            array.array("q", ks), collections.deque(ks), memoryview(array.array("q", ks))]


@pytest.mark.parametrize("kind", ["range", "array", "deque", "memoryview"])
def test_p6_other_containers_of_exponents(kind):
    """Review (tour 2) A1: range, array.array, deque, memoryview are read as their conversion reads them (xs **
    range(2**53 + 1, 2**53 + 3) gave +1)."""
    i = ["range", "array", "deque", "memoryview"].index(kind)
    m, neg, pos, arr = _model()
    far = _containers([N + 1, N + 3])[i]
    for f in (lambda: arr ** far, lambda: np.power(arr, far), lambda: np.power(neg, _containers([N + 1])[i]),
              lambda: np.power(pos, _containers([N + 1])[i]), lambda: arr ** [far, far]):
        with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
            f()
    ok = _containers([2, 3])[i]                          # their exact neighbours: as in 0.3.3, to the bit
    assert _bits(arr ** ok) == _bits(arr ** np.array([2.0, 3.0]))
    assert _bits(np.power(neg, _containers([3])[i])) == _bits(np.power(neg, np.array([3.0])))
    held = _containers([N - 2, N])[i]
    assert _bits(arr ** held) == _bits(arr ** np.array([float(N - 2), float(N)]))
    mc, negc, posc, arrc = _model(certified=True)        # the certified mode: as in 0.3.3
    with pytest.raises(ec.UncertifiedError):
        arrc ** _containers([N + 1, N + 3])[i]
    assert _bits(arrc ** _containers([2, 3])[i]) == _bits(arrc ** np.array([2.0, 3.0]))


def test_p6_other_containers_neighbours_unchanged():
    m, neg, pos, arr = _model()
    two = m.input_array([-2.0, 0.5], std=[0.1, 0.2], name="two")
    assert _bits(arr ** array.array("d", [3.0, 2.0])) == _bits(arr ** np.array([3.0, 2.0]))
    assert _bits(arr ** bytearray(b"\x02\x03")) == _bits(arr ** np.array([2.0, 3.0]))
    one = m.input_array([1.0, 0.5], std=0.1, name="one")       # Python integers beyond int64, held exactly
    assert _bits(one ** range(2 ** 64, 2 ** 64 + 2 ** 12 + 1, 2 ** 12)) == _bits(one ** np.array([2.0 ** 64,
                                                                                                  2.0 ** 64 + 2 ** 12]))
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        arr ** array.array("Q", [2 ** 64 - 1, 2])
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        arr ** collections.deque([Decimal(N + 1), 2])
    with pytest.raises(ec.DomainError, match="is not an integer"):     # rule 3 through a deque
        arr ** collections.deque([Fraction(N + 1, 2), 2])
    assert _bits(two ** collections.deque([2, Fraction(N + 1, 2)])) == _bits(two ** [2.0, float(N + 1) / 2])
    # what 0.3.3 refused stays refused, by the same class and message
    for o, cls, msg in ((collections.deque([1, [2, 3]]), ValueError, "inhomogeneous"),
                        (collections.deque(["a", 2]), ValueError, "could not convert string to float: 'a'"),
                        ("ab", ValueError, "could not convert string to float: 'ab'"),
                        (b"ab", ValueError, "could not convert string to float: b'ab'"),
                        ({1: 2}, TypeError, "not 'dict'"), ({2, 3}, TypeError, "not 'set'"),
                        ((k for k in (2, 3)), TypeError, "not 'generator'"),
                        (None, ec.DomainError, "must be finite")):
        with pytest.raises(cls, match=msg):
            arr ** o
    with pytest.raises(TypeError, match="unsupported operand"):          # a scalar quantity: not an operand
        neg ** range(2, 3)


def _outcome(f):
    """The result of f, to the bit, or the class and message of its refusal."""
    try:
        return ("ok", _bits(f()))
    except Exception as exc:                                             # noqa: BLE001
        return (type(exc).__name__, str(exc))


def test_p6_deque_read_as_a_list():
    """Review (tour 3) A2, C2: a deque is read element by element as a list is, never rounded by NumPy before the
    check (mixed integers and floats, integers of both signs beyond int64), and in the same order of the refusals."""
    m, neg, pos, arr = _model()
    one = m.input_array([1.0, 0.5], std=0.1, name="one")
    nan = float("nan")
    for elems in ([N + 1, 0.5], [N + 1, 2.0], [N + 1, np.float64(0.5)], [N + 1, "2"], [N + 1, nan], [1j, N + 1]):
        as_list = _outcome(lambda: arr ** list(elems))
        assert as_list[0] == "UnsupportedOperationError" and "lose its parity" in as_list[1]
        assert _outcome(lambda: arr ** collections.deque(elems)) == as_list
        assert _outcome(lambda: np.power(arr, collections.deque(elems))) == as_list
    nested = [collections.deque([N + 1, 0.5]), collections.deque([2, 3])]
    assert _outcome(lambda: arr ** nested) == _outcome(lambda: arr ** [[N + 1, 0.5], [2, 3]])
    for o in (collections.deque([-1, 2 ** 64 - 1]), range(2 ** 63 - 1, 2 ** 63 + 1)):    # a positive base too
        with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
            one ** o
    assert _outcome(lambda: arr ** collections.deque([2, 0.5])) == _outcome(lambda: arr ** [2, 0.5])


def test_p6_containers_do_not_change_the_warnings():
    """Review (tour 3) A1: reading a range, a deque… changes no filter of the warnings; a TieWarning shown once per
    place under the default filters is shown once, as in 0.3.3."""
    import sys

    m = ec.Model(order=2)
    a = m.input(1.0, std=0.1, name="a")
    b = m.input(1.0, std=0.2, name="b")
    xs = m.input_array([2.0, 3.0], std=0.1, name="xs")
    registries = [getattr(mod, "__warningregistry__", None) for name, mod in list(sys.modules.items())
                  if name.startswith("errorcalculus")] + [globals().get("__warningregistry__")]
    for reg in registries:
        if isinstance(reg, dict):
            reg.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for _ in range(4):
            a < b                                                        # noqa: B015 - a TieWarning
            xs ** range(2, 4)
            xs ** collections.deque([2, 3])
    assert sum(issubclass(w.category, ec.TieWarning) for w in caught) == 1


class _Counted:
    """An exponent read through __array__, which counts its calls."""

    def __init__(self):
        self.calls = 0

    def __array__(self, dtype=None, copy=None):
        self.calls += 1
        return np.array([2.0, 3.0], dtype=dtype)


def test_p6_array_protocol_called_as_in_0_3_3():
    """Review (tour 3) C1: an object with __array__ is not read by the check: __array__ is called as in 0.3.3."""
    m, neg, pos, arr = _model()
    for f in (lambda o: arr ** o, lambda o: np.power(arr, o)):
        o = _Counted()
        assert _bits(f(o)) == _bits(arr ** np.array([2.0, 3.0]))
        assert o.calls == 1


def test_p6_memoryview_read_as_numpy_reads_it():
    """Review (tour 4) A1: a memoryview is read as its conversion reads it (np.asarray, its buffer in any byte order):
    a buffer of integers in the non-native order ('>q') passed with the value +1."""
    m, neg, pos, arr = _model()
    for dt in (">i8", "<i8", ">u8", "<u8"):
        far = memoryview(np.array([N + 1, 2], dtype=dt))
        for f in (lambda: arr ** far, lambda: np.power(arr, far), lambda: arr ** [far, far]):
            with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
                f()
        ok = memoryview(np.array([2, 3], dtype=dt))                       # exact neighbours: as in 0.3.3, to the bit
        assert _bits(arr ** ok) == _bits(np.power(arr, ok)) == _bits(arr ** np.array([2.0, 3.0]))
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        np.power(neg, memoryview(np.array(N + 1, dtype=">i8")))           # 0-d
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        arr ** memoryview(np.array([[3, 4], [2, N + 1]], dtype=">i8"))           # 2-d
    assert _bits(arr ** memoryview(np.array([3.0, 2.0], dtype=">f8"))) == _bits(arr ** np.array([3.0, 2.0]))
    assert _bits(arr ** memoryview(np.array([2, 3], dtype=">i4"))) == _bits(arr ** np.array([2.0, 3.0]))
    # a structured dtype is not read (written as a limit): converted as in 0.3.3, 2**53 + 1 rounded to 2**53
    st = np.zeros(2, dtype=[("a", "<i8")])
    st["a"] = [N + 1, 2]
    assert _bits(arr ** memoryview(st)) == _bits(arr ** np.array([float(N), 2.0]))
    mv = memoryview(np.array([2, 3], dtype=">i8"))
    mv.release()
    with pytest.raises(ValueError):                                       # released: the ValueError of 0.3.3
        arr ** mv


class _ListArray(list):
    def __array__(self, dtype=None, copy=None):
        return np.array([3.0, 2.0], dtype=dtype)


class _TupleArray(tuple):
    def __array__(self, dtype=None, copy=None):
        return np.array([3.0, 2.0], dtype=dtype)


class _DequeArray(collections.deque):
    def __array__(self, dtype=None, copy=None):
        return np.array([3.0, 2.0], dtype=dtype)


class _ListInterface(list):
    _data = np.array([3.0, 2.0])                                         # kept alive: the interface points into it

    @property
    def __array_interface__(self):
        return self._data.__array_interface__


class _PlainList(list):
    pass


def test_p6_sequences_with_an_array_protocol_as_in_0_3_3():
    """Review (tour 4) B1: a subclass of list, tuple or deque that NumPy converts by its array protocol is not read
    element by element: converted by __array__ as in 0.3.3, alone or as an element of a list. A plain subclass is read
    as a list."""
    m, neg, pos, arr = _model()
    want = _bits(arr ** np.array([3.0, 2.0]))
    for o in (_ListArray([N + 1, 2]), _TupleArray((N + 1, 2)), _DequeArray([N + 1, 2]), _ListInterface([N + 1, 2]),
              _ListArray([Fraction(N + 1, 2), 2])):
        assert _bits(arr ** o) == _bits(np.power(arr, o)) == want
    assert _bits(arr ** [_ListArray([N + 1, 2]), _ListArray([2, 3])]) == _bits(arr ** np.array([[3.0, 2.0]] * 2))
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        arr ** _PlainList([N + 1, 2])
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        arr ** [[N + 1, 2], _ListArray([2, 3])]                          # its plain list is read
    assert _bits(arr ** _PlainList([2, 3])) == _bits(arr ** np.array([2.0, 3.0]))


@pytest.mark.parametrize("base", [list, tuple, collections.deque])
@pytest.mark.parametrize("protocol", ["__array_struct__", "__array_interface__", "__array__"])
@pytest.mark.parametrize("order", [1, 2])
def test_p6_unavailable_array_protocol_keeps_conversion(base, protocol, order):
    """A declared descriptor bypasses the check even if it raises AttributeError: the limit of 0.3.3."""
    def unavailable(self):
        raise AttributeError("no array available")

    cls = type("Unavailable", (base,), {protocol: property(unavailable)})
    m = ec.Model(order=order)
    q = m.input(-1.0, std=0.1, name="q")
    a = m.input_array([-1.0, 1.0], std=0.1, name="a")
    assert np.asarray(cls([N + 1, 2])).tolist() == [N + 1, 2]
    for apply in (lambda p: a ** p, lambda p: pow(a, p), lambda p: np.power(a, p), lambda p: np.power(q, p)):
        for nested in (False, True):
            wrap = (lambda p: [p]) if nested else (lambda p: p)
            assert _bits(apply(wrap(cls([N + 1, 2])))) == _bits(apply(wrap([float(N), 2])))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert _bits(apply(wrap(cls([3, 2])))) == _bits(apply(wrap([3, 2])))
            assert not caught
    assert _bits(a ** cls([Fraction(N + 1, 2), 2])) == _bits(a ** [float(Fraction(N + 1, 2)), 2])


@pytest.mark.parametrize("base", [list, tuple, collections.deque])
@pytest.mark.parametrize("protocol", ["__array_struct__", "__array_interface__", "__array__"])
@pytest.mark.parametrize("location", ["instance", "class", "getattr"])
def test_p6_available_array_protocol_uses_instance_lookup(base, protocol, location):
    """The converted exponent is 3, not the inexact integer stored in the sequence; __array__ is called once."""
    data = np.array([3.0, 2.0])
    calls = []

    def convert(*args, dtype=None, copy=None):
        calls.append("array")
        return np.array(data, dtype=dtype)

    value = convert if protocol == "__array__" else getattr(data, protocol)

    def lookup(self, name):
        if name == protocol:
            return value
        raise AttributeError(name)

    def no_iteration(self):
        raise AssertionError("the exponent check must not iterate this sequence")

    attrs = {"__iter__": no_iteration}
    if location == "class":
        attrs[protocol] = value
    elif location == "getattr":
        attrs["__getattr__"] = lookup
    cls = type("Available", (base,), attrs)
    for order in (1, 2):
        m = ec.Model(order=order)
        a = m.input_array([-1.0, 1.0], std=0.1, name="a")
        for apply in (lambda p: a ** p, lambda p: np.power(a, p)):
            for nested in (False, True):
                p = cls([N + 1, 2])
                if location == "instance":
                    setattr(p, protocol, value)
                calls.clear()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = apply([p] if nested else p)
                assert not caught
                assert calls == (["array"] if protocol == "__array__" else [])
                assert _bits(result) == _bits(apply([data] if nested else data))


def test_p6_array_buffer_precedes_array_protocols():
    """NumPy ignores array protocols on an array.array: its buffer supplies the exponent."""
    class Buffered(array.array):
        def __array__(self, dtype=None, copy=None):
            raise AssertionError("the buffer takes precedence")

    m, neg, pos, arr = _model()
    p = Buffered("q", [N + 1, 2])
    assert np.asarray(p).tolist() == [N + 1, 2]
    with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
        arr ** p
    assert _bits(arr ** Buffered("q", [3, 2])) == _bits(arr ** [3, 2])


@pytest.mark.parametrize("base", [ctypes.Structure, ctypes.Union])
@pytest.mark.parametrize("order", [1, 2])
def test_p6_ctypes_buffer_keeps_conversion_warnings(base, order):
    """A misleading format must not add a third warning to the two conversions of 0.3.3."""
    cls = type("Single", (base,), {"_pack_": 1, "_fields_": [("x", ctypes.c_double)]})
    p = memoryview((cls * 2)(cls(3.0), cls(2.0)))
    m = ec.Model(order=order)
    a = m.input_array([-1.0, 1.0], std=0.1, name="a")
    # Whether NumPy warns on this format depends on the Python version (its ctypes formats): count it here.
    with warnings.catch_warnings(record=True) as once:
        warnings.simplefilter("always")
        np.asarray(p)
    for apply in (lambda p: a ** p, lambda p: np.power(a, p)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = apply(p)
        assert _bits(result) == _bits(apply([3.0, 2.0]))
        assert len(caught) == 2 * len(once)
        if not once:
            continue
        assert all(w.category is RuntimeWarning for w in caught)
        assert str(caught[0].message) == str(caught[1].message)
        assert "does not match its itemsize" in str(caught[0].message)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeWarning, match="does not match its itemsize"):
                apply(p)


def test_p6_unchecked_buffer_formats_keep_conversion():
    """Floating buffers, including long double, keep the conversion of 0.3.3 without a pre-reading."""
    m, neg, pos, arr = _model()
    for dt in ("<f8", ">f8", np.longdouble):
        p = memoryview(np.array([3.0, 2.0], dtype=dt))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = arr ** p
        assert not caught
        assert _bits(result) == _bits(arr ** [3.0, 2.0])
    if np.finfo(np.longdouble).nmant > 52:
        p = memoryview(np.array([np.longdouble(N) + 1], dtype=np.longdouble))
        assert _bits(np.power(pos, p)) == _bits(np.power(pos, [float(N)]))


@pytest.mark.parametrize("base", [list, tuple, collections.deque])
@pytest.mark.parametrize("protocol", ["__array_struct__", "__array_interface__", "__array__"])
@pytest.mark.parametrize("mode", ["alternating", "warning", "one_shot"])
def test_p6_protocol_descriptors_are_read_once(base, protocol, mode):
    """Stateful descriptors keep the value, sharp, bias and warnings of their first historical reading."""
    for order in (1, 2):
        m = ec.Model(order=order)
        a = m.input_array([-1.0], std=1.0, name="a")
        for nested in (False, True):
            data = np.array([2.0])
            reads, calls = [], []

            def convert(dtype=None, copy=None):
                calls.append("array")
                return np.array(data, dtype=dtype)

            def descriptor(self):
                reads.append(protocol)
                if mode == "warning":
                    warnings.warn("protocol read", UserWarning)
                if mode == "one_shot" and len(reads) > 1:
                    raise AttributeError("already read")
                data[0] = 2 if len(reads) % 2 else 3
                return convert if protocol == "__array__" else getattr(data, protocol)

            cls = type("Stateful", (base,), {protocol: property(descriptor)})
            for apply in (lambda p: a ** p, lambda p: np.power(a, p)):
                reads.clear()
                calls.clear()
                p = cls([2])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = apply([p] if nested else p)
                assert reads == [protocol]
                assert calls == (["array"] if protocol == "__array__" else [])
                assert [(w.category, str(w.message)) for w in caught] == (
                    [(UserWarning, "protocol read")] if mode == "warning" else [])
                assert _bits(result) == _bits(apply([[2.0]] if nested else [2.0]))


@pytest.mark.parametrize("base", [list, tuple, collections.deque])
@pytest.mark.parametrize("protocol", ["__array_struct__", "__array_interface__", "__array__"])
@pytest.mark.parametrize("error", [ValueError, TypeError, RuntimeError, OverflowError])
def test_p6_protocol_descriptor_errors_keep_conversion(base, protocol, error):
    """A descriptor's own exception is not a numeric conversion overflow."""
    reads = []

    def descriptor(self):
        reads.append(protocol)
        raise error("protocol unavailable")

    cls = type("Unavailable", (base,), {protocol: property(descriptor)})
    m = ec.Model(order=2)
    a = m.input_array([-1.0], std=1.0, name="a")
    for nested in (False, True):
        reads.clear()
        p = cls([3])
        with pytest.raises(error, match="^protocol unavailable$"):
            a ** ([p] if nested else p)
        assert reads == [protocol]


@pytest.mark.parametrize("base", [list, tuple, collections.deque])
def test_p6_mixed_fraction_and_protocol_reads_protocol_once(base):
    """The fraction mask must not reconvert a neighbouring protocol or skip the ordinary fraction."""
    reads = []

    def descriptor(self):
        reads.append("array")
        exponent = 2 if len(reads) == 1 else 3
        return lambda dtype=None, copy=None: np.array([exponent], dtype=dtype)

    cls = type("Stateful", (base,), {"__array__": property(descriptor)})
    for values in ([[1.0], [-1.0]], [[-1.0], [1.0]]):
        m = ec.Model(order=2)
        a = m.input_array(values, std=1.0, name="a")
        reads.clear()
        p = [[Fraction(10**17 + 1, 10**17)], cls([2])]
        if values[0][0] < 0:
            with pytest.raises(ec.DomainError, match="exponent is not an integer"):
                a ** p
        else:
            result = a ** p
            assert _bits(result) == _bits(a ** [[1.0], [2.0]])
        assert reads == ["array"]


@pytest.mark.parametrize("base", [list, tuple, collections.deque])
@pytest.mark.parametrize("method", ["__iter__", "__len__", "__getitem__"])
def test_p6_custom_sequence_methods_keep_historical_calls(base, method):
    """No extra user method call, even when iteration supplies different data from the stored elements."""
    calls = []

    def read(self, *args):
        calls.append(method)
        if method == "__iter__":
            return iter([3])
        return getattr(base, method)(self, *args)

    cls = type("CustomSequence", (base,), {method: read})
    m = ec.Model(order=2)
    a = m.input_array([-1.0], std=1.0, name="a")
    for nested in (False, True):
        p = cls([N + 1])
        calls.clear()
        result = a ** ([p] if nested else p)
        count = 0 if method == "__getitem__" else (2 if base is collections.deque else 1)
        assert calls == [method] * count
        exponent = 3.0 if method == "__iter__" else float(N)
        assert _bits(result) == _bits(a ** ([[exponent]] if nested else [exponent]))


@pytest.mark.parametrize("base", [list, tuple, collections.deque])
@pytest.mark.parametrize("method", ["__getattr__", "__getattribute__"])
def test_p6_dynamic_protocol_lookup_keeps_historical_reads(base, method):
    """Dynamic attribute lookup is left entirely to the historical conversion."""
    reads = []
    names = ("__array_struct__", "__array_interface__", "__array__")

    def lookup(self, name):
        if name in names:
            reads.append(name)
            if name == "__array__":
                return lambda dtype=None, copy=None: np.array([3], dtype=dtype)
        return base.__getattribute__(self, name)

    cls = type("Dynamic", (base,), {method: lookup})
    m = ec.Model(order=2)
    a = m.input_array([-1.0], std=1.0, name="a")
    assert _bits(a ** cls([N + 1])) == _bits(a ** [3.0])
    assert reads == list(names)


@pytest.mark.parametrize("protocol", [None, "__array_struct__", "__array_interface__", "__array__"])
@pytest.mark.parametrize("code", ["q", "Q", "l", "L"])
def test_p6_array_subclass_check_reads_buffer_not_iterator(protocol, code):
    """The buffer wins over protocols and a disagreeing iterator, in both directions."""
    calls = []

    def unread(self):
        raise AssertionError("the check must use the buffer")

    def iterate(self):
        calls.append("iter")
        return iter([self.iter_value])

    attrs = {"__iter__": iterate, "typecode": property(unread), "itemsize": property(unread)}
    if protocol:
        attrs[protocol] = property(unread)
    cls = type("Buffered", (array.array,), attrs)
    if array.array(code).itemsize < 8:
        pytest.skip("needs a 64-bit buffer")
    for order in (1, 2):
        m = ec.Model(order=order)
        a = m.input_array([-1.0], std=1.0, name="a")
        for nested in (False, True):
            for apply in (lambda p: a ** p, lambda p: np.power(a, p)):
                p = cls(code, [3])
                p.iter_value = N + 1
                calls.clear()
                result = apply([p] if nested else p)
                assert calls == ["iter"]  # historical complex-number check
                assert _bits(result) == _bits(apply([[3.0]] if nested else [3.0]))
                p = cls(code, [N + 1])
                p.iter_value = 3
                calls.clear()
                with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
                    apply([p] if nested else p)
                assert calls == []


@pytest.mark.parametrize("base, class_reads", [(list, 24), (tuple, 26), (collections.deque, 28)])
def test_p6_attribute_lookup_keeps_all_historical_reads(base, class_reads):
    """The preliminary type check must not add reads of a customised __class__, either."""
    reads = []

    def lookup(self, name):
        reads.append(name)
        return base.__getattribute__(self, name)

    cls = type("Counted", (base,), {"__getattribute__": lookup})
    m = ec.Model(order=2)
    a = m.input_array([-1.0], std=1.0, name="a")
    result = a ** cls([3])
    assert _bits(result) == _bits(a ** [3.0])
    assert reads.count("__class__") == class_reads
    assert [name for name in reads if name != "__class__"] == (
        (["dtype"] if base is collections.deque else [])
        + ["__array_struct__", "__array_interface__", "__array__"])


def test_p6_range_read_lazily():
    """Review (tour 4) C1: a range is read without being materialized, only its elements of modulus > 2^53, and stops
    at the first refusal; refusals and results as for the list of its elements."""
    import tracemalloc

    m, neg, pos, arr = _model()
    big = range(N + 1, N + 1 + 2 * 10 ** 6, 2)                            # 10**6 elements, refused at the first
    tracemalloc.start()
    try:
        with pytest.raises(ec.UnsupportedOperationError, match="lose its parity"):
            np.power(pos, big)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10 ** 6
    for r in (range(N + 3, N - 3, -1), range(-(N - 3), -(N + 3), -1), range(-(N + 2), N + 3, 2 ** 51),
              range(N + 4, -(N + 4), -(2 ** 51)), range(-(N + 3), -(N + 1)), range(N + 2, N + 9),
              range(2 ** 64, 2 ** 64 + 2 ** 12 * 50, 2 ** 12), range(-(2 ** 64), -(2 ** 64) - 2 ** 13, -(2 ** 12)),
              range(N - 1, N + 1), range(-N, -N + 2), range(2 ** 1100, 2 ** 1100 + 2), range(-5, 5)):
        assert _outcome(lambda: np.power(pos, r)) == _outcome(lambda: np.power(pos, list(r))), r


# --- P2: the axis of np.stack and np.concatenate --------------------------------------------------------------------
def _pair(shape=(2,)):
    m = ec.Model(order=2)
    a = m.input_array(np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape), std=0.1, name="a")
    b = m.input_array(np.arange(5.0, 5.0 + np.prod(shape)).reshape(shape), std=0.2, name="b")
    return a, b


@pytest.mark.parametrize("shape", [(2,), (1, 2)])
def test_p2_axes_within_bounds_unchanged(shape):
    a, b = _pair(shape)
    nd = len(shape)
    for ax in range(-(nd + 1), nd + 1):
        r = np.stack([a, b], axis=ax)
        assert np.array_equal(r.values, np.stack([a.values, b.values], axis=ax))
    for ax in range(-nd, nd):
        r = np.concatenate([a, b], axis=ax)
        assert np.array_equal(r.values, np.concatenate([a.values, b.values], axis=ax))
    assert np.array_equal(np.stack([a, b], axis=np.int64(0)).values, np.stack([a.values, b.values]))
    assert np.array_equal(np.stack([a, b], axis=True).values, np.stack([a.values, b.values], axis=True))


@pytest.mark.parametrize("shape", [(2,), (1, 2)])
def test_p2_axes_out_of_bounds_refused(shape):
    a, b = _pair(shape)
    nd = len(shape)
    for ax in (nd + 1, nd + 2, -(nd + 2), -(nd + 3), np.int64(5)):
        with pytest.raises(ec.InputError, match="out of bounds"):
            np.stack([a, b], axis=ax)
    for ax in (nd, nd + 1, -(nd + 1), np.int64(-5)):
        with pytest.raises(ec.InputError, match="out of bounds"):
            np.concatenate([a, b], axis=ax)


def test_p2_axis_not_an_integer_refused():
    a, b = _pair()
    for ax in (1.5, "0", None, np.float64(0.0)):
        with pytest.raises(ec.InputError, match="must be an integer"):
            np.stack([a, b], axis=ax)
    for ax in (1.5, "0", True, False, np.True_):
        with pytest.raises(ec.InputError, match="must be an integer"):
            np.concatenate([a, b], axis=ax)
    with pytest.raises(ec.UnsupportedOperationError):    # axis=None of concatenate: refused as in 0.3.3
        np.concatenate([a, b], axis=None)


def test_p2_boolean_axes_as_in_numpy():
    """Review C3: np.stack takes a boolean axis as the installed NumPy does: a Python bool always; a NumPy boolean
    scalar before NumPy 2.3 (with NumPy's DeprecationWarning), not from 2.3 on; a 0-d boolean array never.
    np.concatenate refuses every boolean."""
    import warnings

    a, b = _pair()
    for ax in (True, False):
        np.stack([a.values, b.values], axis=ax)
        assert np.array_equal(np.stack([a, b], axis=ax).values, np.stack([a.values, b.values], axis=ax))
    for ax in (np.True_, np.False_, np.array(True), np.array(False)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                expected = np.stack([a.values, b.values], axis=ax)
            except TypeError:
                expected = None
            if expected is None:
                with pytest.raises(ec.InputError, match="must be an integer"):
                    np.stack([a, b], axis=ax)
            else:
                assert np.ndim(ax) == 0 and isinstance(ax, np.bool_)
                assert np.array_equal(np.stack([a, b], axis=ax).values, expected)
        with pytest.raises(ec.InputError, match="must be an integer"):
            np.concatenate([a, b], axis=ax)


def test_p2_shapes_that_do_not_combine():
    m = ec.Model(order=2)
    a = m.input_array([1.0, 2.0], std=0.1, name="a")
    c = m.input_array([1.0, 2.0, 3.0], std=0.1, name="c")
    with pytest.raises(ec.InputError, match="do not combine"):
        np.stack([a, c])
    with pytest.raises(ec.InputError, match="do not combine"):
        np.concatenate([a.reshape(1, 2), c.reshape(1, 3)], axis=0)
    with pytest.raises(ec.InputError, match="do not combine"):
        np.concatenate([a.reshape(1, 2), c])
    with pytest.raises(ValueError):                      # InputError is a ValueError, as the bare one was
        np.stack([a, c])


# --- P5: numbers beyond the floats ---------------------------------------------------------------------------------
def test_p5_operands_beyond_the_floats():
    m, neg, pos, qa = _model()
    for f in (lambda: neg * BIG, lambda: BIG * neg, lambda: neg + BIG, lambda: neg - BIG, lambda: BIG - neg,
              lambda: neg / BIG, lambda: BIG / neg, lambda: BIG ** pos, lambda: qa * BIG, lambda: BIG * qa,
              lambda: qa + BIG, lambda: qa / BIG, lambda: BIG ** qa, lambda: np.multiply(neg, BIG),
              lambda: np.maximum(qa, BIG), lambda: np.arctan2(neg, BIG), lambda: np.hypot(qa, BIG),
              lambda: ec.atan2(neg, BIG), lambda: ec.hypot(BIG, neg), lambda: ec.array([neg, BIG]),
              lambda: neg < BIG, lambda: neg >= BIG, lambda: BIG > neg, lambda: qa < BIG,
              lambda: neg * Fraction(BIG, 3), lambda: ec.gamma_via_bias(neg, BIG)):
        with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
            f()


def test_p5_inputs_beyond_the_floats():
    m = ec.Model(order=2)
    q = m.input(1.0, std=0.1, name="q")
    for f in (lambda: m.input(BIG, std=0.1), lambda: m.input(1.0, std=BIG), lambda: m.input(1.0, variance=BIG),
              lambda: m.input(1.0, std=0.1, bias=BIG), lambda: m.input(Fraction(BIG), std=0.1),
              lambda: m.correlated([1.0, BIG], std=[0.1, 0.1], corr=np.eye(2)),
              lambda: m.correlated([1.0, 2.0], std=[0.1, BIG], corr=np.eye(2)),
              lambda: m.correlated([1.0, 2.0], cov=[[1.0, 0.0], [0.0, BIG]]),
              lambda: m.correlated([1.0, 2.0], std=[0.1, 0.1], corr=np.eye(2), bias=[0.0, BIG]),
              lambda: q.summary(scale=BIG)):
        with pytest.raises(ec.InputError, match="beyond the range of the floats"):
            f()
    with pytest.raises(ec.CovarianceError):              # as a non-finite covariance is
        m.correlated([1.0, 2.0], cov=[[1.0, 0.0], [0.0, BIG]])


def test_p5_certified_mode():
    m, neg, pos, qa = _model(certified=True)
    for f in (lambda: neg * BIG, lambda: neg + BIG, lambda: qa * BIG, lambda: BIG ** neg,
              lambda: ec.array([neg, BIG])):
        with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
            f()
    with pytest.raises(ec.InputError):
        m.input(BIG, std=0.1)
    with pytest.raises(ec.UncertifiedError):             # a 0-d integer array is read exactly too
        neg * np.array(N + 1)
    assert _bits(neg * np.array(3)) == _bits(neg * 3.0)


def test_p5_equality_keeps_its_contract():
    for cert in (False, True):
        m, neg, pos, qa = _model(certified=cert)
        assert (neg == BIG) is False and (neg != BIG) is True
        assert (BIG == neg) is False and (BIG != neg) is True
        assert np.equal(neg, BIG) is False and np.not_equal(neg, BIG) is True
        assert (qa == BIG).tolist() == [False, False] and (qa != BIG).tolist() == [True, True]
        for o in (Fraction(BIG), Fraction(BIG, 3), np.array(BIG, dtype=object)):
            assert (neg == o) is False and (neg != o) is True
            assert np.equal(neg, o) is False and np.not_equal(neg, o) is True
            assert np.equal(qa, o).tolist() == [False, False] and np.not_equal(qa, o).tolist() == [True, True]


def test_p5_reflected_power_with_a_base_beyond_the_floats():
    for cert in (False, True):
        m, neg, pos, qa = _model(certified=cert)
        for f in (lambda: BIG ** pos, lambda: BIG ** qa, lambda: np.power(BIG, qa),
                  lambda: np.power(Fraction(BIG, 3), pos), lambda: pos.__rpow__(Fraction(BIG)),
                  lambda: pos.__rpow__(Fraction(BIG, 3)), lambda: qa.__rpow__(Fraction(BIG)),
                  lambda: qa.__rpow__(Fraction(BIG, 3))):
            with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
                f()
        assert _bits(pos.__rpow__(Fraction(3, 2))) == _bits(1.5 ** pos)


def test_p5_values_of_0_3_3_unchanged():
    m, neg, pos, qa = _model()
    assert (qa < [1, BIG]).tolist() == [True, True]      # a list of numbers: compared by NumPy, as in 0.3.3
    assert (qa == [1, BIG]).tolist() == [False, False]
    with pytest.raises(ec.UnsupportedOperationError):    # an object array of numbers: refused as in 0.3.3
        qa * [1, BIG]
    assert _bits(neg * 3) == _bits(neg * 3.0) and _bits(pos ** 2) == _bits(pos ** 2.0)


# --- P5: shapes that do not broadcast ---------------------------------------------------------------------------------
def test_p5_shapes_that_do_not_broadcast():
    m = ec.Model(order=2)
    qa = m.input_array([1.0, 2.0], std=0.1, name="qa")
    q3 = m.input_array([1.0, 2.0, 3.0], std=0.1, name="q3")
    a = m.input(1.0, std=0.1, name="a")
    cases = [lambda: qa == np.array(["a", "b", "c"]), lambda: qa != np.array(["a", "b", "c"]),
             lambda: qa + q3, lambda: qa - q3, lambda: qa * q3, lambda: qa / q3, lambda: qa ** q3,
             lambda: np.power(qa, [1, 2, 3]), lambda: qa ** [1.0, 2.0, 3.0], lambda: qa < q3, lambda: qa >= [1, 2, 3],
             lambda: qa == q3, lambda: qa == [1, 2, 3], lambda: qa + [1, 2, 3], lambda: qa * np.ones(3),
             lambda: np.arctan2(qa, q3), lambda: np.hypot(qa, [1, 2, 3]), lambda: a * np.ones(3) + qa,
             lambda: ec.gamma(qa, q3)]
    for f in cases:
        with pytest.raises(ec.InputError, match="cannot be broadcast together"):
            f()
    with pytest.raises(ValueError):                      # InputError is a ValueError
        qa + q3
    assert (qa == np.array(["a", "b"])).tolist() == [False, False]     # same shape: unequal, as in 0.3.3


def test_p5_shapes_that_broadcast_unchanged():
    m = ec.Model(order=2)
    qa = m.input_array([1.0, 2.0], std=0.1, name="qa")
    col = m.input_array([[1.0], [3.0]], std=0.2, name="col")
    r = qa * col
    assert r.shape == (2, 2)
    assert _bits(r) == _bits(np.multiply(qa, col))
    assert (qa < [[1.5], [0.5]]).tolist() == [[True, False], [False, False]]


def _object_exponent(value, shape=()):
    result = np.empty(shape, dtype=object)
    for index in np.ndindex(shape):
        result[index] = value
    return result


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("traps", [False, True])
@pytest.mark.parametrize("value", ["3", "3.000", "-0", "0E-999", "2.5", "1E-100",
                                    "1.00000000000000001", "9007199254740993", "1E400"])
def test_p6_decimal_context_is_untouched(order, traps, value):
    """All signals, flags and context settings survive both successful calculations and intended refusals."""
    m = ec.Model(order=order)
    a = m.input_array([1.0], std=1.0, name="a")
    d = Decimal(value)
    expected_error = ec.UnsupportedOperationError if value in ("9007199254740993", "1E400") else None
    for seeded in (False, True):
        with decimal.localcontext() as ctx:
            ctx.prec, ctx.Emin, ctx.Emax, ctx.clamp = 1, -2, 2, 1
            ctx.rounding = decimal.ROUND_UP
            for signal in ctx.traps:
                ctx.traps[signal] = traps
                ctx.flags[signal] = seeded
            before = repr(ctx)
            for p in (d, [d], _object_exponent(d), _object_exponent(_object_exponent(d))):
                for apply in (lambda p: a ** p, lambda p: np.power(a, p)):
                    with warnings.catch_warnings(record=True) as caught:
                        if expected_error:
                            with pytest.raises(expected_error):
                                apply(p)
                        else:
                            assert _bits(apply(p)) == _bits(a ** float(d))
                    assert not caught
                    assert repr(ctx) == before


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("unit", ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as"])
def test_p6_duration_arrays_keep_historical_conversion(order, unit):
    m = ec.Model(order=order)
    a = m.input_array([-1.0], std=1.0, name="a")
    for shape in ((), (1,), (1, 1)):
        p = np.full(shape, 3, dtype=f"timedelta64[{unit}]")
        assert _bits(a ** p) == _bits(a ** np.full(shape, 3.0))
        assert _bits(np.power(a, p)) == _bits(a ** p)
    if unit in ("W", "D", "h", "m", "s", "ms", "us"):
        p = np.timedelta64(3, unit)
        for apply in (lambda: a ** p, lambda: np.power(a, p)):
            with pytest.raises(TypeError, match=r"float\(\) argument.*datetime.timedelta"):
                apply()


@pytest.mark.parametrize("dtype", ["M8[D]", "U20", "S20", [("n", "i8")], [("n", ">i8")]])
def test_p6_non_numeric_arrays_keep_historical_value(dtype):
    m = ec.Model(order=2)
    a = m.input_array([-1.0], std=1.0, name="a")
    for shape in ((), (1,)):
        for value in (3, N + 1):
            p = np.full(shape, value, dtype=dtype)
            assert _bits(a ** p) == _bits(a ** np.asarray(p, dtype=float))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_p6_nested_object_arrays_read_exact_integers_and_fractions(order, shape, depth):
    m = ec.Model(order=order)
    neg = m.input(-1.0, std=1.0, name="neg")
    arr = m.input_array([-1.0], std=1.0, name="arr")
    values = (N + 1, np.int64(N + 1), np.array(N + 1, dtype=">i8"), Fraction(N + 1), Decimal(N + 1),
              Fraction(10**17 + 1, 10**17), Decimal("1.00000000000000001"))
    for index, value in enumerate(values):
        fractional = index >= 5
        p = value
        for _ in range(depth):
            p = _object_exponent(p)
        if shape:
            p = _object_exponent(p, shape)
        for base in (neg, arr):
            for apply in (lambda: base ** p, lambda: np.power(base, p)):
                with pytest.raises(ec.DomainError if fractional else ec.UnsupportedOperationError):
                    apply()
    p = np.array(3)
    for _ in range(depth):
        p = _object_exponent(p)
    if shape:
        p = _object_exponent(p, shape)
    assert _bits(arr ** p) == _bits(arr ** np.full(shape, 3.0))


@pytest.mark.parametrize("outer", [False, True])
def test_p6_object_arrays_keep_fraction_positions_and_repeated_references(outer):
    m = ec.Model(order=2)
    a = m.input_array([[-1.0, 1.0], [-1.0, 1.0]], std=1.0, name="a")
    p = np.empty((2,), dtype=object)
    p[0] = _object_exponent(np.array(3))
    p[1] = _object_exponent(Fraction(10**17 + 1, 10**17))
    if outer:
        p = [p, p]
    assert _bits(a ** p) == _bits(a ** [3.0, 1.0])
    with pytest.raises(ec.DomainError, match="not an integer"):
        (-a) ** p


@pytest.mark.parametrize("shape", [(), (1,)])
def test_p6_object_arrays_leave_custom_sequence_methods_to_conversion(shape):
    calls = []

    class Custom(list):
        @property
        def __array__(self):
            calls.append("array")
            raise AssertionError("object element must be read as a scalar")

        def __float__(self):
            calls.append("float")
            warnings.warn("converted", UserWarning)
            return 3.0

    m = ec.Model(order=2)
    a = m.input_array([-1.0], std=1.0, name="a")
    p = _object_exponent(Custom([N + 1]), shape)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = a ** p
    assert _bits(result) == _bits(a ** np.full(shape, 3.0))
    assert calls == ["float"]
    assert [(w.category, str(w.message)) for w in caught] == [(UserWarning, "converted")]


@pytest.mark.parametrize("certified", [False, True])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("kind", ["int", "fraction", "decimal"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_p5_beyond_floats_in_ordinary_operand_containers(certified, order, kind, sign):
    m = ec.Model(order=order, certified=certified)
    q = m.input(1.0, std=0.5, name="q")
    a = m.input_array([1.0], std=0.5, name="a")
    value = {"int": sign * BIG, "fraction": Fraction(sign * BIG, 3),
             "decimal": Decimal("-1E400" if sign < 0 else "1E400")}[kind]
    for wrapped in ([value], (value,), _object_exponent(value), _object_exponent(value, (1,))):
        for operation in (operator.add, operator.sub, operator.mul, operator.truediv,
                          np.add, np.subtract, np.multiply, np.true_divide):
            for left, right in ((a, wrapped), (wrapped, a)):
                with pytest.raises(ec.ErrorCalculusError):
                    operation(left, right)
        scalar_conversion = isinstance(wrapped, np.ndarray) and wrapped.ndim == 0 and kind != "decimal"
        with decimal.localcontext():
            for operation in (operator.lt, operator.le, operator.gt, operator.ge,
                              np.less, np.less_equal, np.greater, np.greater_equal):
                if scalar_conversion:
                    with pytest.raises(ec.UnsupportedOperationError):
                        operation(a, wrapped)
                else:
                    assert np.array_equal(operation(a, wrapped), operation(a.values, wrapped))
                if isinstance(wrapped, np.ndarray):
                    if scalar_conversion and isinstance(operation, np.ufunc):
                        with pytest.raises(ec.UnsupportedOperationError):
                            operation(q, wrapped)
                    else:
                        assert np.array_equal(operation(q, wrapped), operation(q.value, wrapped))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("certified", [False, True])
@pytest.mark.parametrize("text", ["sNaN", "-sNaN", "sNaN42", "-sNaN123"])
@pytest.mark.parametrize("traps,seeded", [(False, False), (True, False), (True, True)])
def test_signaling_decimal_refusals_leave_context_unchanged(order, certified, text, traps, seeded):
    m = ec.Model(order=order, certified=certified)
    q = m.input(1.0, std=0.5, name="q")
    a = m.input_array([1.0], std=0.5, name="a")
    d = Decimal(text)
    with decimal.localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 1, -2, 2
        for signal in ctx.traps:
            ctx.traps[signal] = traps
            ctx.flags[signal] = seeded
        before = repr(ctx)
        for p in (d, [d], (d,), collections.deque([d]), _object_exponent(d), _object_exponent(d, (1,)),
                  _object_exponent(_object_exponent(d))):
            calls = [lambda: a ** p, lambda: pow(a, p), lambda: np.power(a, p), lambda: np.power(q, p),
                     lambda: a + p, lambda: p + a, lambda: a < p, lambda: np.greater(p, a),
                     lambda: p ** a, lambda: np.power(p, q)]
            if not isinstance(p, (list, tuple, collections.deque)):
                calls.extend([lambda: q ** p, lambda: pow(q, p)])
            for call in calls:
                with warnings.catch_warnings(record=True) as caught:
                    with pytest.raises(ec.DomainError):
                        call()
                assert not caught
                assert repr(ctx) == before


def test_operand_checks_do_not_evaluate_custom_numeric_or_sequence_protocols():
    from errorcalculus._core import _refuse_signaling_nan
    calls = []

    class CustomDecimal(Decimal):
        def is_snan(self):
            calls.append("is_snan")
            raise AssertionError

        def __float__(self):
            calls.append("float")
            raise AssertionError

    class CustomList(list):
        @property
        def __array__(self):
            calls.append("array")
            raise AssertionError

        def __iter__(self):
            calls.append("iter")
            raise AssertionError

    for value in (CustomDecimal("3"), CustomList([BIG]), _object_exponent(CustomList([BIG]))):
        _refuse_signaling_nan(value)
        _refuse_signaling_nan(value, exponent=True)
    assert calls == []


def test_signaling_decimal_in_scalar_sequence_storage_is_not_evaluated():
    calls = []

    class ScalarList(list):
        def __float__(self):
            calls.append("float")
            return 3.0

    class ScalarArray(np.ndarray):
        def __float__(self):
            calls.append("float")
            return 3.0

    m = ec.Model(order=2)
    a = m.input_array([-1.0], std=0.5, name="a")
    for scalar in (ScalarList([Decimal("sNaN")]), _object_exponent(Decimal("sNaN")).view(ScalarArray)):
        calls.clear()
        p = _object_exponent(scalar)
        assert _bits(a ** p) == _bits(a ** 3.0)
        assert calls == ["float"]


@pytest.mark.parametrize("certified", [False, True])
def test_signaling_decimal_keeps_equality_contract(certified):
    m = ec.Model(order=2, certified=certified)
    a = m.input_array([1.0], std=0.5, name="a")
    d = Decimal("sNaN")
    for op in (operator.eq, operator.ne, np.equal, np.not_equal):
        for p in (d, [d], (d,)):
            assert op(a, p).tolist() == [op in (operator.ne, np.not_equal)]
        for p in (_object_exponent(d), _object_exponent(d, (1,))):
            # 0.4.2: an object array without quantities is compared leaf by leaf, as the list above
            assert op(a, p).tolist() == [op in (operator.ne, np.not_equal)]
