"""``errorcalculus.array``: a number among quantities is exact, and each refusal says what to write."""

import numpy as np
import pytest

import errorcalculus as ec


def test_numbers_among_quantities_are_exact():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.01, name="x")
    a = ec.array([x, 2, np.float64(3.0), np.True_])
    assert a.values.tolist() == [1.0, 2.0, 3.0, 1.0] and a.std.tolist() == [0.1, 0, 0, 0] and a.bias.tolist() == [0.01, 0, 0, 0]
    assert ec.array([[2.0, x], [x, x]]).std.tolist() == [[0.0, 0.1], [0.1, 0.1]]


@pytest.mark.parametrize("seq", [[1.0, 2.0], [1, 2], np.array([1.0, 2.0]), [[1.0], [2.0]], 3.0, [1j, 2.0]])
def test_numbers_alone_are_refused_with_the_two_ways_out(seq):
    with pytest.raises(ec.InputError, match="no quantity in the sequence, only numbers, which belong to no model") as e:
        ec.array(seq)
    assert "np.array(" in str(e.value) and "input_array(values, std=" in str(e.value)
    m = ec.Model(order=1)
    x = m.input(1.0, std=0.1)
    assert (np.array([1.0, 2.0]) * x).std.tolist() == [0.1, 0.2]            # the first way out: exact constants
    assert m.input_array([1.0, 2.0], std=0.1).std.tolist() == [0.1, 0.1]    # the second


def test_an_empty_sequence():
    for seq in ([], [[], []], np.array([])):
        with pytest.raises(ec.InputError, match="the sequence is empty"):
            ec.array(seq)
    assert ec.Model(order=2).input_array(np.zeros((2, 0)), std=0.1).shape == (2, 0)          # the model is known: taken


def test_an_array_in_the_sequence_keeps_its_errors():
    """The advice was ``.values``, which would drop the errors."""
    m = ec.Model(order=1)
    a, b, x = m.input_array([1.0, 2.0], std=0.1), m.input_array([3.0, 4.0], std=0.2), m.input(0.0, std=1.0)
    c, A = m.input_array([1.0, 2.0, 3.0], std=0.1), m.input_array([[1.0, 2.0], [3.0, 4.0]], std=0.1)
    for seq, advice in [([a, b], ["np.stack", "np.concatenate"]), ((a, b), ["np.stack", "np.concatenate"]), ([A, A], ["np.stack", "np.concatenate"]),
                        ([a, c], ["np.concatenate"]), ([a, 1.0], ["unpack"]), ([x, a], ["unpack"]), ([[x, a], [x, b]], ["unpack"])]:
        with pytest.raises(ec.UnsupportedOperationError) as e:
            ec.array(seq)
        text = str(e.value)
        assert ".values" not in text and [w for w in ("np.stack", "np.concatenate", "unpack") if w in text] == advice
        for f in advice:                                    # each advice, followed on that sequence
            if f == "unpack":
                assert "ec.array([x, *a])" in text
            else:
                assert getattr(np, f[3:])(seq).std.size == sum(e.size for e in seq)
    assert ec.array([x, *a]).std.tolist() == [1.0, 0.1, 0.1] and ec.array([*a, 1.0]).std.tolist() == [0.1, 0.1, 0.0]
    assert ec.array([[x, *a], [x, *b]]).shape == (2, 3)
    assert np.stack([a, b]).std.tolist() == [[0.1, 0.1], [0.2, 0.2]] and np.concatenate([a, b]).shape == (4,)
    assert ec.array(a) is a


@pytest.mark.parametrize("bad, found", [([1.0, None], "NoneType"), (["1.23(4)"], "str"), ([[1.0, 2.0], [3.0]], "rows"), ({}, "dict")])
def test_the_element_that_is_refused_is_named(bad, found):
    x = ec.Model(order=1).input(1.0, std=0.1)
    for seq in (bad, [x, *bad]) if isinstance(bad, list) else (bad,):
        with pytest.raises(ec.InputError, match="only quantities and numbers, got .*" + found) as e:
            ec.array(seq)
        assert ("lengths" in str(e.value)) == (found == "rows") and ("m.input reads a text" in str(e.value)) == (found == "str")
    with pytest.raises(ec.InputError, match="got list .*different lengths"):
        ec.array([[x, 1.0], [2.0]])
