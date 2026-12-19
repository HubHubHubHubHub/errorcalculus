"""0.4.1 corrections and unchanged neighbours."""
from fractions import Fraction
import math
import numpy as np
import pytest
import errorcalculus as ec


@pytest.mark.parametrize("container", [list, tuple, lambda x: np.array(x, dtype=object)])
@pytest.mark.parametrize("certified", [False, True])
def test_equality_mixed_large_integer(container, certified):
    m = ec.Model(order=2, certified=certified)
    a = m.input(1., std=.5)
    qa = ec.array([a, 2.])
    for leaf in [10**400, None, 3., 2.]:
        rhs = container([a, leaf])
        expected = [bool(a == a), bool(qa[1] == leaf)]
        for lhs, other in [(qa, rhs), (rhs, qa)]:
            assert np.asarray(lhs == other).tolist() == expected
            assert np.asarray(lhs != other).tolist() == [not v for v in expected]
    rhs = container([10**400, 2.])
    assert np.asarray(qa == rhs).tolist() == [False, True]
    assert np.asarray(rhs != qa).tolist() == [True, False]


@pytest.mark.parametrize("certified", [False, True])
def test_equality_real_object_scalar(certified):
    m = ec.Model(order=2, certified=certified)
    a = m.input(1., std=.5)
    for qa in [ec.array([a, 2.]), ec.array(np.array(a * 0. + 2., dtype=object))]:
        for rhs in [Fraction(2), Fraction(1, 3), 2., 10**400]:
            expected = np.array([bool(q == rhs) for q in np.asarray(qa.tolist(), dtype=object).flat])
            expected = expected.reshape(qa.shape)
            for lhs, other in [(qa, rhs), (rhs, qa)]:
                assert np.array_equal(lhs == other, expected)
                assert np.array_equal(lhs != other, ~expected)
