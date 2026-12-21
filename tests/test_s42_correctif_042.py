"""Regression oracles for the first three 0.4.2 fixes."""

from decimal import Decimal
from fractions import Fraction
import math
import operator

import numpy as np
import pytest

import errorcalculus as ec


class _MatchesOne:
    def __eq__(self, other):
        return other == 1.

    def __ne__(self, other):
        return other != 1.


_LEAVES = [1., 2., None, float('nan'), '1', '', True, False,
           np.bool_(True), np.bool_(False), np.int64(1), np.float64(1),
           Fraction(1), Fraction(1, 3), Decimal(1), Decimal('NaN'),
           2**53 + 1, 10**400, -10**400, _MatchesOne()]


@pytest.mark.parametrize('leaf', _LEAVES, ids=[str(i) for i in range(len(_LEAVES))])
@pytest.mark.parametrize('shape,other_shape', [((), ()), ((2,), (2,)),
                                             ((2, 1), (1, 3)), ((0, 1), (1, 3))])
@pytest.mark.parametrize('order,uncertain', [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize('nested', [False, True])
def test_object_equality_scalar_oracle(leaf, shape, other_shape, order, uncertain, nested):
    m = ec.Model(order=order)
    q = m.input(1., std=.25 if uncertain else 0., bias=0. if order == 2 else None)
    qa = (ec.array(np.full(shape, q, dtype=object)) if math.prod(shape)
          else ec.array([q])[:0].reshape(shape))
    rhs = np.full(other_shape, leaf, dtype=object)
    # Mix supported and unsupported leaves without losing the 0-d case.
    if rhs.size > 1:
        rhs.flat[0] = 1.
    if nested and rhs.ndim:
        rhs = rhs.tolist()
    qobj, robj = np.broadcast_arrays(np.full(shape, q, dtype=object), np.asarray(rhs, dtype=object))
    for reverse in (False, True):
        for op in (operator.eq, operator.ne):
            expected = np.empty(qobj.shape, dtype=bool)
            for ix in np.ndindex(qobj.shape):
                a, b = (robj[ix], qobj[ix]) if reverse else (qobj[ix], robj[ix])
                expected[ix] = op(a, b)
            actual = op(rhs, qa) if reverse else op(qa, rhs)
            assert np.asarray(actual).shape == expected.shape
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('rhs', [np.array([Fraction(1, 3)], dtype=object),
                               np.array([2**53 + 1], dtype=object),
                               np.array([float('nan')], dtype=object)])
def test_object_certified_refusals(rhs):
    m = ec.Model(order=2, certified=True)
    qa = ec.array([m.input(1., std=0., bias=0.)])
    error = ec.NonFiniteError if isinstance(rhs[0], float) else ec.UncertifiedError
    for op in (np.equal, np.not_equal):
        for a, b in ((qa, rhs), (rhs, qa)):
            with pytest.raises(error):
                op(a, b)


def test_object_shapes_and_models():
    m, n = ec.Model(order=2), ec.Model(order=2)
    a, b = [model.input(1., std=0., bias=0.) for model in (m, n)]
    qa = ec.array([a, a])
    for op in (np.equal, np.not_equal):
        for x, y in ((qa, np.array([1., None, 2.], dtype=object)),
                     (np.array([1., None, 2.], dtype=object), qa)):
            with pytest.raises(ec.InputError, match='cannot be broadcast together'):
                op(x, y)
    np.testing.assert_array_equal(qa == ec.array([b, b]), [False, False])
    np.testing.assert_array_equal(qa != np.array([b, None], dtype=object), [True, True])
