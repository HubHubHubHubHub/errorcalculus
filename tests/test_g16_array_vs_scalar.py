"""G16: QuantityArray (dense) = Quantity element by element (sparse): random arrays, ufuncs and matmul.

Tolerance 1e-14, relative to the largest magnitude of the component compared (scale of the terms)."""

import numpy as np
import pytest

import errorcalculus as ec


def components(q, m):
    srcs = m.sources
    s = np.array([q.sharp.get(n, 0.0) for n in srcs])
    a = q.bias if m.order == 2 else 0.0
    return q.value, s, a


def compare(arr, scalars, m, tol=1e-14):
    flat = arr._tolist_flat() if isinstance(arr, ec.QuantityArray) else [arr]
    scal = list(np.ravel(np.array(scalars, dtype=object)))
    assert len(flat) == len(scal)
    V = np.array([[components(q, m)[0] for q in flat], [components(q, m)[0] for q in scal]])
    S = np.array([[components(q, m)[1] for q in flat], [components(q, m)[1] for q in scal]])
    A = np.array([[components(q, m)[2] for q in flat], [components(q, m)[2] for q in scal]])
    for X in (V, S, A):
        scale = max(np.max(np.abs(X)), 1e-300)
        assert np.max(np.abs(X[0] - X[1])) <= tol * scale


def setup(seed, order=2, bb=False):
    rs = np.random.default_rng(seed)
    m = ec.Model(order=order, bias_breakdown=bb)
    vals = rs.uniform(0.2, 1.5, (3, 4))
    a = m.input_array(vals, std=rs.uniform(0.01, 0.3, (3, 4)), bias=rs.uniform(-0.05, 0.05, (3, 4))
                      if order == 2 else None)
    c = m.correlated(rs.uniform(0.5, 1.0, 4), cov=np.diag(rs.uniform(0.01, 0.1, 4)) + 0.005,
                     bias=np.zeros(4) if order == 2 else None, as_array=True)
    return m, a, c, rs


UFUNCS = [np.exp, np.expm1, np.log, np.log1p, np.log2, np.log10, np.sqrt, np.sin, np.cos, np.tan, np.arctan,
          np.sinh, np.cosh, np.tanh, np.arcsinh, np.absolute, np.negative, np.square]
EC_UNARY = [ec.exp, ec.expm1, ec.log, ec.log1p, ec.log2, ec.log10, ec.sqrt, ec.sin, ec.cos, ec.tan, ec.asin,
            ec.acos, ec.atan, ec.sinh, ec.cosh, ec.tanh, ec.asinh, ec.atanh, ec.erf, ec.erfc]


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("seed", range(5))
def test_g16_ufuncs(seed, order):
    m, a, c, rs = setup(seed, order)
    s = a.tolist()
    for uf in UFUNCS:
        compare(uf(a), [[uf(q) for q in row] for row in s], m)
    half = a / 2  # inside ]−1, 1[ for asin, acos, atanh
    sh = half.tolist()
    for f in EC_UNARY:
        compare(f(half), [[f(q) for q in row] for row in sh], m)
    compare(ec.acosh(a + 1.5), [[ec.acosh(q + 1.5) for q in row] for row in s], m)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("seed", range(5))
def test_g16_binary_and_broadcast(seed, order):
    m, a, c, rs = setup(seed, order)
    s = a.tolist()
    cs = c.tolist()
    col = rs.uniform(0.5, 2.0, (3, 1))
    compare(a * c, [[q * r for q, r in zip(row, cs)] for row in s], m)
    compare(a / c - a, [[q / r - q for q, r in zip(row, cs)] for row in s], m)
    compare(a ** c, [[q ** r for q, r in zip(row, cs)] for row in s], m)
    compare(a ** 2.5, [[q ** 2.5 for q in row] for row in s], m)
    compare(2.0 ** a, [[2.0 ** q for q in row] for row in s], m)
    compare(col / a, [[float(col[i, 0]) / q for q in row] for i, row in enumerate(s)], m)
    compare(ec.atan2(a, c), [[ec.atan2(q, r) for q, r in zip(row, cs)] for row in s], m)
    compare(ec.hypot(a, c), [[ec.hypot(q, r) for q, r in zip(row, cs)] for row in s], m)
    compare(np.arctan2(c, a), [[np.arctan2(r, q) for q, r in zip(row, cs)] for row in s], m)
    compare(a.sum(axis=0), [sum(s[i][j] for i in range(3)) for j in range(4)], m)
    compare(a.mean(), sum(q for row in s for q in row) / 12, m)


@pytest.mark.parametrize("bb", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_g16_matmul(seed, bb):
    m, a, c, rs = setup(seed, 2, bb)
    s = a.tolist()
    cs = c.tolist()
    B = a.T  # 4 × 3
    sB = B.tolist()
    prod = a @ B
    expected = [[sum((s[i][k] * sB[k][j] for k in range(4)), start=0.0) for j in range(3)] for i in range(3)]
    compare(prod, expected, m)
    v = a @ c
    compare(v, [sum((s[i][k] * cs[k] for k in range(4)), start=0.0) for i in range(3)], m)
    N = rs.normal(size=(2, 3))
    compare(N @ a, [[sum((float(N[i, k]) * s[k][j] for k in range(3)), start=0.0) for j in range(4)]
                    for i in range(2)], m)
    if bb:
        for q_arr, q_sc in zip(prod._tolist_flat(), [q for row in expected for q in row]):
            d1 = ec.contributions(q_arr, kind="bias", by="source")
            d2 = ec.contributions(q_sc, kind="bias", by="source")
            keys = set(d1) | set(d2)
            scale = max(abs(x) for x in list(d1.values()) + list(d2.values()))
            assert all(abs(d1.get(k_, 0.0) - d2.get(k_, 0.0)) <= 1e-14 * scale for k_ in keys)


def test_g16_shape_operations():
    m, a, c, rs = setup(0)
    s = a.tolist()
    assert a[1, 2] is s[1][2]
    assert a.T.shape == (4, 3) and a.reshape(2, 6).shape == (2, 6) and a.ravel().shape == (12,)
    assert a.reshape(2, 6)[1, 0] is s[1][2]
    st = np.stack([a, a], axis=0)
    assert st.shape == (2, 3, 4)
    cat = np.concatenate([a, a + 1], axis=1)
    compare(cat[:, 4:], [[q + 1 for q in row] for row in s], m)
    assert len(a) == 3 and [len(r) for r in a] == [4, 4, 4]
    assert np.sum(a, axis=1).shape == (3,)
    assert np.transpose(a).shape == (4, 3) and np.reshape(a, (12,)).shape == (12,)
    with pytest.raises(ec.UnsupportedOperationError):
        np.sort(a)
    with pytest.raises(ec.UnsupportedOperationError):
        np.asarray(a)
    with pytest.raises(ec.UnsupportedOperationError):
        np.floor(a)
    eq = a == a.reshape(3, 4)
    assert eq.dtype == bool and eq.all()
    assert not (a == a + 1e-3).any()
    assert not (a == a * 1.0 + c[0] - c[0] + a[0, 0]).any()
