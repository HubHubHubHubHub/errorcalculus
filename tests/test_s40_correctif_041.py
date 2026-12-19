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
