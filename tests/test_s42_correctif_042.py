"""0.4.2 corrections: equality with object arrays without quantities, subnormal half-derivatives of bias breakdowns."""

from decimal import Decimal
from fractions import Fraction
import math
import operator
import warnings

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
    if nested and isinstance(leaf, _MatchesOne):
        pytest.skip('lists keep the path of 0.4.1, where such an object leaf compares unequal')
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


_UNITS = [1, 2, 3, 5, 7, 15, 16, 17, 2**20 - 1, 2**20 + 1,
          2**51 - 1, 2**51 + 1, 2**52 - 1, 2**52]
_EXPONENTS = [0, 1, 10, 100, 500, 511, 512, 700, 1000]


def _rounded_once(actual, exact):
    # one rounding to nearest of the exact term: the float nearest to it, also at a binade boundary
    assert math.isfinite(actual)
    assert actual == float(exact)


@pytest.mark.parametrize('engine', ['sparse', 'dense'])
@pytest.mark.parametrize('position', [0, 1, 2])
@pytest.mark.parametrize('sign', [-1, 1])
def test_subnormal_half_fraction_grid(engine, position, sign):
    from errorcalculus._core import _binary
    from errorcalculus._array import _engine
    # This grid also includes exact halves and overflow of the sharp square.
    for units in _UNITS:
        for exponent in _EXPONENTS:
            m = ec.Model(order=2, bias_breakdown=True)
            sharp = 2.**exponent
            x = m.input(0., std=sharp, bias=0., name='x')
            d = sign * math.ldexp(float(units), -1074)
            ds = [0., 0., 0.]
            ds[position] = d
            expected = Fraction(d) * Fraction(sharp)**2 / (1 if position == 1 else 2)
            if engine == 'sparse':
                q = _binary(x, x, 0., 0., 0., *ds)
            else:
                qa = ec.array([x])
                q = _engine(qa, qa, np.zeros(1), 0., 0., *ds)[0]
            actual = ec.contributions(q, kind='bias').get('x', 0.)
            _rounded_once(actual, expected)
            # Bias was already correctly rounded; preserve historical +0 on
            # the finite path and the recovered sign after overflow.
            old_bias = float(expected)
            if exponent <= 511:
                old_bias = 0. + old_bias
            assert q.bias.hex() == old_bias.hex()


@pytest.mark.parametrize('exponent', [1, 100, 500, 511, 512, 1000])
def test_subnormal_halves_combined_fraction(exponent):
    from errorcalculus._core import _binary
    # Shared and distinct sources, opposite sharp signs, cancellation and a
    # third coefficient with an exact half; round the whole curvature once.
    m = ec.Model(order=2, bias_breakdown=True)
    s = 2.**exponent
    u = m.input(0., std=s, bias=0., name='u')
    v = m.input(0., std=s, bias=0., name='v')
    x, y = u + v, u - v
    for units in [(3, 5, 7), (3, -3, 3), (3, 2, -7), (-5, 3, -1), (1, 3, -7)]:
        ds = tuple(math.ldexp(float(n), -1074) for n in units)
        q = _binary(x, y, 0., 0., 0., *ds)
        parts = ec.contributions(q, kind='bias')
        for source, direction in [('u', 1), ('v', -1)]:
            exact = (Fraction(ds[0])/2 + direction*Fraction(ds[1]) + Fraction(ds[2])/2)*Fraction(s)**2
            _rounded_once(parts.get(source, 0.), exact)


@pytest.mark.parametrize('seed', range(6))
def test_subnormal_halves_two_inputs_fraction(seed):
    import random
    from errorcalculus._core import _binary
    # Two distinct inputs and a shared one; each case has a subnormal or inexact half-derivative, so every bias
    # contribution of the curvature is the exact contraction rounded once.
    rng = random.Random(seed)
    units = [1, 2, 3, 5, 7, 2**20 + 1, 2**51 + 1, 2**52 - 1]
    for _ in range(150):
        m = ec.Model(order=2, bias_breakdown=True)
        u = m.input(0., std=math.ldexp(1 + rng.random(), rng.choice([0, 7, 300, 500, 511])), bias=0., name='u')
        v = m.input(0., std=math.ldexp(1 + rng.random(), rng.choice([0, 3, 200, 510])), bias=0., name='v')
        x, y = (u, v) if rng.random() < .5 else (u, 3. * u + v)
        ds = [rng.choice([-1, 1]) * math.ldexp(float(rng.choice(units)), -1074)]
        ds += [rng.choice([0., rng.choice([-1, 1]) * math.ldexp(1 + rng.random(), rng.randrange(-1060, 0))])
               for _ in range(2)]
        rng.shuffle(ds)
        q = _binary(x, y, 0., 0., 0., *ds)
        parts = ec.contributions(q, kind='bias')
        for key, name in ((0, 'u'), (1, 'v')):
            a, b = Fraction(x._s.get(key, 0.)), Fraction(y._s.get(key, 0.))
            exact = (Fraction(ds[0]) * a * a + 2 * Fraction(ds[1]) * a * b + Fraction(ds[2]) * b * b) / 2
            if exact:
                _rounded_once(parts.get(name, 0.), exact)   # a subnormal or inexact half: the whole curvature
            else:
                assert parts.get(name, 0.) == 0.


def test_object_leaf_that_is_an_array_keeps_the_historical_refusal():
    m = ec.Model(order=2)
    e = m.input(1., std=0., bias=0.)
    qa = ec.array([e, 2. * e])
    for second in (2., None):
        o = np.empty(2, dtype=object)
        o[0], o[1] = np.array([1., 2.]), second
        for op in (operator.eq, operator.ne):
            for x, y in ((qa, o), (o, qa)):
                # NumPy 1.x announces, by its own DeprecationWarning, the refusal it then propagates
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', 'elementwise comparison failed', DeprecationWarning)
                    with pytest.raises(ec.InputError, match='only quantities and numbers'):
                        op(x, y)
    o0 = np.empty((), dtype=object)
    o0[()] = np.array([])
    with pytest.raises(ec.InputError, match='only quantities and numbers'):
        e == o0


def test_object_zero_dimensional_result_is_the_scalar_comparison():
    m = ec.Model(order=2)
    e = m.input(1., std=0., bias=0.)
    for leaf in (None, 1., 'a'):
        o0 = np.empty((), dtype=object)
        o0[()] = leaf
        assert type(e == o0) is type(e == leaf) and (e == o0) == (e == leaf)
        assert type(e != o0) is type(e != leaf) and (e != o0) == (e != leaf)


@pytest.mark.parametrize('h', [-1.5 * 2.**-1022, 1.75 * 2.**-1060])
def test_subnormal_half_with_a_small_sharp(h):
    # a subnormal half-derivative whose first product with a small sharp falls below the normals, or to zero
    from errorcalculus._core import _binary
    m = ec.Model(order=2, bias_breakdown=True)
    s = m.input(0., std=1., bias=0., name='s')
    x, y = 1.2345 * 2.**-40 * s, 2.**450 * s
    q = _binary(x, y, 0., 0., 0., 0., h, 0.)
    exact = Fraction(h) * Fraction(x._s[0]) * Fraction(y._s[0])
    _rounded_once(ec.contributions(q, kind='bias')['s'], exact)


class _NotATruth:
    def __eq__(self, other):
        return np.array([1, 2])

    __ne__ = __eq__


class _Raises:
    def __eq__(self, other):
        raise TypeError('no comparison')

    __ne__ = __eq__


def test_lists_keep_the_path_of_041_and_odd_leaves_of_object_arrays_refuse():
    m = ec.Model(order=2)
    e = m.input(1., std=0., bias=0.)
    qa = ec.array([e, 2. * e])
    # lists: the answers of 0.4.1
    np.testing.assert_array_equal(qa == [1.0, _NotATruth()], [True, False])
    np.testing.assert_array_equal(qa != [1.0, _NotATruth()], [False, True])
    np.testing.assert_array_equal(qa == [1.0, _Raises()], [True, False])
    # object arrays: a leaf without a single truth value, or whose comparison raises, keeps the historical refusal
    for leaf in (_NotATruth(), _Raises()):
        o = np.empty(2, dtype=object)
        o[0], o[1] = 1.0, leaf
        for op in (operator.eq, operator.ne):
            with pytest.raises(ec.InputError, match='only quantities and numbers'):
                op(qa, o)


def test_recomputed_term_beyond_the_floats_keeps_its_ordinary_value():
    # A subnormal half-derivative triggers the recomputation of every term; a term whose exact value rounds beyond
    # the floats keeps the finite value of 0.4.1 instead of making the whole breakdown refuse.
    import math
    import random
    from errorcalculus._core import _binary
    thr = Fraction(2)**1024 - Fraction(2)**970
    rng = random.Random(3)
    for _ in range(20000):
        w1 = math.ldexp(1 + rng.random(), 510)
        hyy = math.ldexp(1 + rng.random(), 1)
        hxy = math.ldexp(1 + rng.random(), 500)
        p2 = Fraction(hyy) * Fraction(w1)**2
        tgt = thr + Fraction(rng.randrange(0, 2**10)) * Fraction(2)**960
        u1 = float((tgt - p2) / (2 * Fraction(hxy) * Fraction(w1)))
        hxx = 2.**-1074
        ex = Fraction(hxx) * Fraction(u1)**2 + 2 * Fraction(hxy) * Fraction(u1) * Fraction(w1) + p2
        ordinary = hxx * u1 * u1 + 2.0 * hxy * u1 * w1 + hyy * w1 * w1
        if ex >= thr and math.isfinite(ordinary):
            break
    else:
        pytest.skip('no case found')
    m = ec.Model(order=2, bias_breakdown=True)
    s1 = m.input(0., std=1., bias=0., name='s1')
    s2 = m.input(0., std=1., bias=0., name='s2')
    u2 = math.ldexp(1.7, 510)
    w2 = -(u1 * w1) / u2
    q = _binary(u1 * s1 + u2 * s2, w1 * s1 + w2 * s2, 0., 0., 0., 2 * hxx, 2 * hxy, 2 * hyy)
    parts = ec.contributions(q, kind='bias')
    assert parts['s1'] == ordinary   # the ordinary term of 0.4.1, finite
    assert math.isfinite(parts['s2']) and math.isfinite(q.bias)
