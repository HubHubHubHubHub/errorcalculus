"""Version 0.3.2, the third round of review of G62: lists and tuples read by their storage (neither a ``dtype``
attribute nor a redefined ``__len__`` changes what is read), a container cut by the depth read again from a shorter
path, object buffers of more than 32 dimensions, and shared buffers and dtypes read once (no exponential cost)."""

import time
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus._real import _complex_dtype, has_complex

MATCH = "complex numbers are not supported"
Z = np.complex128(3 + 4j)


def _values(data, n):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return [q.value for q in ec.Model(order=2).correlated(data, cov=np.eye(n))]


def _refused(data, n):
    for action in ("ignore", "error"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            with pytest.raises(ec.InputError, match=MATCH):
                ec.Model(order=2).correlated(data, cov=np.eye(n))


def test_a_dtype_attribute_of_a_list_does_not_replace_its_elements():
    class RealTaggedComplex(list):
        dtype = np.dtype("complex128")

    class ComplexTaggedReal(list):
        dtype = np.dtype("float64")

    assert not has_complex(RealTaggedComplex([1.25, 2.5]))
    assert _values(RealTaggedComplex([1.25, 2.5]), 2) == [1.25, 2.5]
    assert has_complex(ComplexTaggedReal([Z]))
    _refused(ComplexTaggedReal([Z]), 1)


def test_a_redefined_length_of_a_list_does_not_hide_its_elements():
    class Short(list):
        def __len__(self):
            return 0

    class ShortTuple(tuple):
        def __len__(self):
            return 0

    assert has_complex(Short([Z])) and has_complex(ShortTuple((Z,)))
    _refused(Short([Z]), 1)
    assert not has_complex(Short([1.25]))


def _box(value):
    a = np.empty((), dtype=object)
    a[()] = value
    return a


def _shared_at_two_depths(leaf, deep_first):
    shared = _box(np.array(leaf))
    deep = shared
    for _ in range(62):
        deep = _box(deep)
    a = np.empty(2, dtype=object)
    a[0], a[1] = (deep, shared) if deep_first else (shared, deep)
    return a


def test_a_container_cut_by_the_depth_is_read_again_from_a_shorter_path():
    for deep_first in (True, False):
        data = _shared_at_two_depths(3 + 4j, deep_first)
        assert has_complex(data)
        _refused(_shared_at_two_depths(3 + 4j, deep_first), 2)
        assert not has_complex(_shared_at_two_depths(3.0, deep_first))


def test_an_object_buffer_of_more_than_32_dimensions_is_read():
    try:
        real = np.full((1,) * 33, 1.25, dtype=object)
        cplx = np.full((1,) * 33, Z, dtype=object)
    except ValueError:                          # NumPy 1: at most 32 dimensions
        pytest.skip("this version of NumPy has at most 32 dimensions")
    assert not has_complex(memoryview(real)) and not has_complex(real)
    assert has_complex(memoryview(cplx)) and has_complex(cplx)


def test_shared_buffers_are_read_once():
    value = memoryview(np.array([1.25]))
    for _ in range(40):                         # 2^41 visits if each reference were read again
        parent = np.empty(2, dtype=object)
        parent[0] = value
        parent[1] = value
        value = memoryview(parent)
    start = time.perf_counter()
    assert not has_complex(value)
    assert time.perf_counter() - start < 2.0


def test_a_dtype_shared_by_several_fields_is_read_once():
    dt = np.dtype("f8")
    for _ in range(40):                         # 2^40 leaves if each field were read again
        dt = np.dtype({"names": ["a", "b"], "formats": [dt, dt], "offsets": [0, 0], "itemsize": 8})
    start = time.perf_counter()
    assert not _complex_dtype(dt)
    assert time.perf_counter() - start < 2.0
    cdt = np.dtype("c16")
    for _ in range(40):
        cdt = np.dtype({"names": ["a", "b"], "formats": [cdt, cdt], "offsets": [0, 0], "itemsize": 16})
    assert _complex_dtype(cdt)
