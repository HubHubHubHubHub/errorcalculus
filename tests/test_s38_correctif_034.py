"""0.3.4: three defects of the real engine, each case with the neighbours it must not change.

P6  powers by an integer exponent: (1) an integer that the floats do not hold exactly (2**53 + 1, Fraction(2**64 + 1),
    np.uint64(2**64 - 1), or such an element of a list or an array) is refused for every base, before its conversion
    (its float loses its parity); (2) a negative base with an integer exponent outside [2 − 2^53, 2^53] is refused
    (p − 1 and p − 2 are rounded there, and the derivatives took the wrong sign). The certified mode keeps its rules.
P2  np.stack and np.concatenate: an axis out of bounds was brought back into them by a modulo; it is refused, and so is
    an axis that is not an integer.
P5  a number beyond the range of the floats raised a bare OverflowError, and operands whose shapes do not broadcast a
    bare ValueError: both are named refusals (== and != keep their contract: unequal).
"""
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
