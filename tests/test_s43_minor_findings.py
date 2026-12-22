"""0.4.2 minor corrections: ragged sequences and datetime leaves in the equality of real arrays."""

import operator

import numpy as np
import pytest

import errorcalculus as ec


def _arrays(certified=False):
    m = ec.Model(order=2, certified=certified)
    e = m.input(1., std=0., bias=0.)
    zero_dim = np.empty((), dtype=object)
    zero_dim[()] = e
    return e, (ec.array([e, 2. * e]), ec.array(zero_dim), ec.array([e])[:0])


_RAGGED = [[None, [1., 2.]], (None, (1., 2.)), [1., [1., 2.]], [[1.], [1., 2.]], [[], 1.], ['a', [1., 2.]],
           [float('nan'), [1., 2.]], [1., range(2)], [np.zeros(2), np.zeros(3)], [np.zeros((2, 3)), np.zeros((2, 4))],
           [[[1.], [2.]], [[1.], 2.]]]


@pytest.mark.parametrize('certified', [False, True])
@pytest.mark.parametrize('rhs', _RAGGED, ids=[str(i) for i in range(len(_RAGGED))])
def test_ragged_sequence_is_refused_by_name(rhs, certified):
    e, arrays = _arrays(certified)
    for qa in arrays:
        for op in (operator.eq, operator.ne, np.equal, np.not_equal):
            for a, b in ((qa, rhs), (rhs, qa)):
                with pytest.raises(ec.InputError, match='ragged sequence'):
                    op(a, b)
    # a scalar quantity leaves the comparison to Python, as before
    assert (e == rhs) is False and (e != rhs) is True


class _BadArray:
    def __array__(self, dtype=None, copy=None):
        raise ValueError('not ours')


def test_other_value_errors_are_not_renamed():
    _, (qa, _, _) = _arrays()
    deep = 1.                                     # regular, but nested deeper than the arrays of NumPy
    for _ in range(70):
        deep = [deep]
    for rhs, text in (([_BadArray(), 1.], 'not ours'), ([[1., 2.], _BadArray()], 'not ours'), (deep, None)):
        for op in (operator.eq, operator.ne):
            for a, b in ((qa, rhs), (rhs, qa)):
                with pytest.raises(ValueError, match=text) as info:
                    op(a, b)
                assert 'ragged' not in str(info.value)
