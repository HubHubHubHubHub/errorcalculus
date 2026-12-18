"""Version 0.3.2, the second round of review of G62: what the detection of complex numbers reads (buffers by their
dtype, object fields, data under a mask, sequences by protocol), what it must not refuse or read at length (a real
field named Z, a range, a sequence that holds itself), and the operands that are not lists."""

import array
import collections
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus._real import _complex_dtype, has_complex
from errorcalculus.structures import _hill

MATCH = "complex numbers are not supported"
Z = np.complex128(3 + 4j)


class Indexed:
    """A sequence for NumPy (``__len__``, ``__getitem__``) that is not registered as one."""

    def __init__(self, items):
        self._items = list(items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        return self._items[i]


def _refused(call, error=ec.InputError):
    for action in ("ignore", "error"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            with pytest.raises(error, match=MATCH):
                call()


def _values(held, n):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return [c.value for c in ec.Model(order=2).correlated(held, cov=np.eye(n))]


def test_a_real_field_named_z_in_a_buffer_is_real():
    for name in ("Z", "Zeta", "aZd"):
        view = memoryview(np.array([(1.0,), (2.0,)], dtype=[(name, "f8")]))
        assert not has_complex(view)
    assert _values(memoryview(np.array([1.0, 2.0])), 2) == [1.0, 2.0]
    assert has_complex(memoryview(np.array([(1j,)], dtype=[("a", "c16")])))
    assert has_complex(memoryview(np.array([1j], dtype="c8")))


def test_complex_numbers_in_object_fields_object_buffers_and_under_a_mask_are_refused():
    field = np.array([(Z,)], dtype=[("z", "O")])
    nested = np.array([((Z, 1.0),)], dtype=[("in", [("z", "O"), ("r", "f8")])])
    buffer = memoryview(np.array([Z], dtype=object))
    masked = np.ma.array([Z], dtype=object, mask=[True])
    for held in (field, field[0], nested, buffer, masked, np.ma.array([1j], mask=[True])):
        assert has_complex(held)
    for held in (field, buffer):
        _refused(lambda held=held: ec.Model(order=2).correlated(held, cov=[[1.0]]))
    real = np.array([(1.5, 2)], dtype=[("v", "O"), ("n", "i4")])
    assert not has_complex(real) and not has_complex(real[0])
    assert not has_complex(np.ma.array([1.0, 2.0], mask=[True, False]))


def test_sequences_by_protocol_are_read_as_numpy_reads_them():
    assert has_complex(Indexed([Z])) and has_complex(Indexed([Indexed([1.0, Z])]))
    _refused(lambda: ec.Model(order=2).correlated(Indexed([Z]), cov=[[1.0]]))
    _refused(lambda: ec.sensitivities(lambda x: x * x, at=Indexed([Z])))
    _refused(lambda: ec.Model(order=2).correlated([1.0], cov=Indexed([Indexed([Z])])))
    tagged = collections.UserList([Z])
    tagged.dtype = np.dtype("O")
    assert has_complex(tagged)
    assert _values(Indexed([1.0, 2.0]), 2) == [1.0, 2.0]
    assert _values(collections.deque([1.0, 2.0]), 2) == [1.0, 2.0]
    assert _values(array.array("d", [1.0, 2.0]), 2) == [1.0, 2.0]


def test_the_detection_is_bounded_on_ranges_strings_and_sequences_that_hold_themselves():
    assert not has_complex(range(10**12))
    assert not has_complex(collections.UserString("12")) and not has_complex(bytearray(b"12"))
    assert not has_complex({0: 1j})                                    # a mapping is not converted element by element
    loop = [1.0]
    loop.append(loop)
    assert not has_complex(loop)
    twice = collections.UserList()
    for _ in range(3):
        twice.append(twice)                                            # 3 ** depth readings without the memory
    assert not has_complex(twice)
    twice.append(Z)
    assert has_complex(twice)
    obj = np.empty(1, dtype=object)
    obj[0] = obj
    assert not has_complex(obj)
    deep = 1j
    for _ in range(10):
        deep = [deep]
    assert has_complex(deep)


def test_a_structured_dtype_with_titles_is_read_once_per_field():
    dt = np.dtype("f8")
    for i in range(40):                                                # 2 ** 40 visits through ``fields.values()``
        dt = np.dtype([((f"title{i}", f"name{i}"), dt)])
    assert not _complex_dtype(dt)
    assert _complex_dtype(np.dtype([(("title", "name"), "c16")]))


def test_operands_that_are_not_lists_are_refused_by_name():
    q = ec.Model(order=2).input(1.0, std=0.1)
    for other in (collections.UserList([1j]), collections.deque([1j]), memoryview(np.array([1j])), Indexed([Z])):
        _refused(lambda other=other: q + other, ec.UnsupportedOperationError)
        _refused(lambda other=other: q < other, ec.UnsupportedOperationError)
    for other in (np.array([1j]), np.array([Z], dtype=object)):     # arrays of complex quantities (S34)
        assert type(q + other).__name__ == "ComplexQuantityArray"
        _refused(lambda other=other: q < other, ec.UnsupportedOperationError)
    for other in (collections.UserList([1.0]), "x", None, {0: 1.0}):   # real or foreign operands: as in 0.3.1
        with pytest.raises(TypeError):
            q + other
    assert (q + np.array([1.0, 2.0])).shape == (2,)


def test_a_real_object_with_its_own_float_is_not_read_as_a_sequence():
    """Conservation (passes before and after this round): a real object converted by its own __float__."""
    class Own:
        def __float__(self):
            return 2.0

    assert not has_complex(Own()) and not has_complex([Own()])
    assert _values([Own(), 1.0], 2) == [2.0, 1.0]


def test_the_tail_estimate_is_the_mean_of_the_log_ratios_with_and_without_overflow():
    """Conservation (passes before and after this round): _hill, against the computation of 0.3.1."""
    vals = np.abs(np.random.default_rng(0).standard_normal(400)) ** 4
    mean, big = _hill(vals)
    order = np.sort(vals)
    assert sorted(vals[big]) == list(order[-20:])
    assert mean == float(np.mean(np.log(vals[big] / order[-21])))      # the computation of 0.3.1, bit for bit
    wide = np.full(400, 5e-311)
    wide[:20] = 0.5
    with np.errstate(all="raise"):
        mean, big = _hill(wide)
    assert sorted(big) == list(range(20))
    assert mean == pytest.approx(np.log(0.5) - np.log(5e-311), rel=1e-14)
    assert _hill(vals[:399]) is None and _hill(np.zeros(400)) is None
