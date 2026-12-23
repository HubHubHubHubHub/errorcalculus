"""G74: a quantity built from a value, a gradient and second derivatives already computed (the Hessian, or its
contractions along the directions of the errors) is the one of the engine; the contractions are refused unless their
directions rebuild the covariance of the inputs."""

import numpy as np
import pytest

import errorcalculus as ec

COV = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, -0.02], [0.0, -0.02, 0.01]])
AT = np.array([0.3, -0.7, 1.1])
_B = np.random.default_rng(74).normal(size=(3, 3))
H = _B + _B.T
G0 = np.array([1.0, -2.0, 0.5])


def model(order=2, **kw):
    m = ec.Model(order=order, **kw)
    return m, m.correlated(AT, cov=COV, bias=[0.01, 0.0, -0.02] if order == 2 else None)


def engine(xs):
    """The quadratic function of gradient G0 and Hessian H at AT."""
    d = [x - a for x, a in zip(xs, AT)]
    return 7.0 + sum(g * u for g, u in zip(G0, d)) + 0.5 * sum(H[i, j] * d[i] * d[j] for i in range(3) for j in range(3))


def close(a, b, tol=1e-13):
    assert a.value == pytest.approx(b.value, rel=1e-14)
    for k in set(a.sharp) | set(b.sharp):
        assert a.sharp.get(k, 0.0) == pytest.approx(b.sharp.get(k, 0.0), abs=tol)
    assert a.bias == pytest.approx(b.bias, abs=tol)


def contractions(D):
    return np.einsum("ik,ij,jk->k", D, H, D)


def test_directions_rebuild_the_covariance():
    m, xs = model()
    D = ec.error_directions(xs)
    assert D.shape == (3, 3)
    np.testing.assert_allclose(D @ D.T, ec.covariance_matrix(xs), atol=1e-17)
    assert np.array_equal(D, ec.error_directions(ec.array(xs)))
    y = m.input(1.0, std=0.5, bias=0.0)
    D = ec.error_directions([y, 2.0, xs[0] + y])                  # any quantities, and numbers
    assert D.shape[0] == 3 and not D[1].any()
    np.testing.assert_allclose(D @ D.T, ec.covariance_matrix([y, 2.0, xs[0] + y]), atol=1e-16)


def test_hessian_and_contractions_give_the_engine():
    m, xs = model()
    e = engine(xs)
    close(ec.from_derivatives(xs, 7.0, G0, hessian=H), e)
    D = ec.error_directions(xs)
    q = ec.from_derivatives(xs, 7.0, G0, directional=(D, contractions(D)))
    close(q, e)
    assert q.sharp == ec.from_derivatives(xs, 7.0, G0, hessian=H).sharp
    # any directions with the same D Dᵀ: a rotation, the columns in another order, a zero column more
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    for E in (D @ R, D[:, ::-1], -D, np.column_stack([D, np.zeros(3)])):
        close(ec.from_derivatives(ec.array(xs), 7.0, G0, directional=(E, contractions(E))), e)


def test_same_as_wrap():
    m, xs = model()
    w = ec.wrap(lambda *x: 7.0, gradient=lambda *x: G0, hessian=lambda *x: H)(*xs)
    q = ec.from_derivatives(xs, 7.0, G0, hessian=H)
    assert (q.value, dict(q.sharp), q.bias) == (w.value, dict(w.sharp), w.bias)


def test_the_diagonal_alone_is_refused():
    """x·y with a covariance 0.5: the bias is 0.5; the diagonal of the Hessian gives 0."""
    m = ec.Model(order=2)
    xs = m.correlated([1.0, 2.0], cov=[[1.0, 0.5], [0.5, 1.0]], bias=0.0)
    with pytest.raises(ec.InputError, match="covariance"):
        ec.from_derivatives(xs, 2.0, [2.0, 1.0], directional=(np.eye(2), [0.0, 0.0]))
    D = ec.error_directions(xs)
    c = [2 * d[0] * d[1] for d in D.T]
    assert ec.from_derivatives(xs, 2.0, [2.0, 1.0], directional=(D, c)).bias == pytest.approx(0.5, rel=1e-15)
    # independent inputs whose standard deviations are forgotten
    ys = [m.input(1.0, std=0.1, bias=0.0), m.input(1.0, std=0.2, bias=0.0)]
    with pytest.raises(ec.InputError, match="covariance"):
        ec.from_derivatives(ys, 2.0, [2.0, 1.0], directional=(np.eye(2), [1.0, 1.0]))
    # a small input next to a large one: each entry is compared on the scale of its own inputs
    zs = [m.input(1.0, std=1e6, bias=0.0), m.input(1.0, std=1e-6, bias=0.0)]
    with pytest.raises(ec.InputError, match="covariance"):
        ec.from_derivatives(zs, 2.0, [2.0, 1.0], directional=(np.diag([1e6, 2e-6]), [1.0, 1.0]))
    with pytest.raises(ec.InputError, match="covariance"):       # a direction on an input that has no error
        ec.from_derivatives([ys[0], 1.0], 2.0, [2.0, 1.0], directional=(np.diag([0.1, 0.2]), [1.0, 1.0]))


def test_a_second_derivative_along_a_zero_direction():
    """The second derivatives along the directions, not the entries of the Hessian: seen when an input has no error."""
    m = ec.Model(order=2)
    xs = [m.input(1.0, std=0.1, bias=0.0), m.input(3.0, std=0.0, bias=0.0)]
    with pytest.raises(ec.InputError, match="zero direction"):
        ec.from_derivatives(xs, 10.0, [2.0, 6.0], directional=(np.diag([0.1, 0.0]), [0.02, 2.0]))
    q = ec.from_derivatives(xs, 10.0, [2.0, 6.0], directional=(np.diag([0.1, 0.0]), [0.02, 0.0]))
    assert q.bias == pytest.approx(0.01, rel=1e-15)


def test_the_symmetry_of_a_complex_hessian():
    """A part of the Hessian that is only rounding noise is judged on the scale of the whole, as by wrap."""
    m, xs = model()
    N = np.zeros((3, 3))
    N[0, 1] = 1e-16
    q = ec.from_derivatives(xs, 7.0, G0, hessian=H + 1j * N, complex_output=True)
    close(q.real, engine(xs))
    f = lambda x: 7 + G0 @ (x - AT) + (x - AT) @ H @ (x - AT) / 2 + 0j                                     # noqa: E731
    assert ec.check_derivatives(f, lambda x: G0 + H @ (x - AT), lambda x: H + 1j * N, at=AT, array_input=True
                                ).verdict == "agreement"


def test_first_order():
    m, xs = model(order=1)
    q = ec.from_derivatives(xs, 7.0, G0)
    assert q.gamma == pytest.approx(G0 @ COV @ G0, rel=1e-13)
    D = ec.error_directions(xs)
    r = ec.from_derivatives(xs, 7.0, G0, directional=(D, [0.0, 0.0, 0.0]))        # checked, not used
    assert r.sharp == q.sharp
    with pytest.raises(ec.InputError, match="covariance"):
        ec.from_derivatives(xs, 7.0, G0, directional=(np.eye(3), [0.0, 0.0, 0.0]))
    with pytest.raises(ec.InputError):
        ec.from_derivatives(xs, 7.0, G0, hessian=np.eye(2))


def test_breakdown():
    m, xs = model(bias_breakdown=True)
    D = ec.error_directions(xs)
    q = ec.from_derivatives(xs, 7.0, G0, directional=(D, contractions(D)))
    e = engine(xs)
    for by in ("group", "source"):
        a, b = ec.contributions(q, by=by, kind="bias"), ec.contributions(e, by=by, kind="bias")
        assert set(a) == set(b) and all(a[k] == pytest.approx(b[k], abs=1e-14) for k in a)
    with pytest.raises(ec.UnsupportedOperationError, match="error_directions"):
        ec.from_derivatives(xs, 7.0, G0, directional=(D[:, ::-1], contractions(D[:, ::-1])))


def test_the_undeclared_biases_are_reported():
    m = ec.Model(order=2)
    x, y = m.input(1.0, std=0.1, name="x"), m.input(1.0, std=0.1, bias=0.0, name="y")
    D = ec.error_directions([x, y])
    for kw in (dict(hessian=np.zeros((2, 2))), dict(directional=(D, [0.0, 0.0]))):
        q = ec.from_derivatives([x, y], 1.0, [1.0, 1.0], **kw)
        assert q.summary().assumed_zero_bias == ("x",)
        z = ec.from_derivatives([x, y], 1.0, [0.0, 0.0], **kw)     # a null gradient still depends on its inputs
        assert z.summary().assumed_zero_bias == ("x",)
        with pytest.raises(ec.NonDifferentiableError):
            ec.sqrt(z - 1.0)


def test_complex():
    m, xs = model()
    D = ec.error_directions(xs)
    c = contractions(D)
    g, h = G0 * (1 + 2j), H * (1 + 2j)
    e = engine(xs) - 7.0
    for kw in (dict(hessian=h), dict(directional=(D, c * (1 + 2j)))):
        q = ec.from_derivatives(xs, 3 - 1j, g, complex_output=True, **kw)
        assert type(q) is ec.ComplexQuantity and q.value == 3 - 1j
        close(q.real - 3.0, e)
        close(q.imag + 1.0, 2 * e)
        with pytest.raises(ec.InputError):
            ec.from_derivatives(xs, 3 - 1j, g, **kw)
    with pytest.raises(ec.InputError):                           # complex contractions of a real quantity
        ec.from_derivatives(xs, 3.0, G0, directional=(D, c * 1j))


def test_refusals():
    m, xs = model()
    D = ec.error_directions(xs)
    for call in (lambda: ec.from_derivatives([1.0, 2.0], 7.0, [1.0, 1.0], hessian=np.eye(2)),
                 lambda: ec.from_derivatives(xs, 7.0, G0),        # order 2 without second derivatives
                 lambda: ec.from_derivatives(xs, 7.0, G0, hessian=H, directional=(D, contractions(D))),
                 lambda: ec.from_derivatives(xs, 7.0, G0[:2], hessian=H),
                 lambda: ec.from_derivatives(xs, 7.0, G0, hessian=H[:2]),
                 lambda: ec.from_derivatives(xs, 7.0, G0, hessian=np.triu(H)),
                 lambda: ec.from_derivatives(xs, [7.0, 1.0], G0, hessian=H),
                 lambda: ec.from_derivatives(xs, 7.0, G0, directional=(D, [1.0])),
                 lambda: ec.from_derivatives(xs, 7.0, G0, directional=(D[:2], [1.0, 1.0, 1.0])),
                 lambda: ec.from_derivatives(xs, 7.0, G0, directional=D),
                 lambda: ec.from_derivatives(xs[0], 7.0, [1.0], hessian=[[1.0]]),
                 lambda: ec.error_directions([1.0, 2.0]), lambda: ec.error_directions(xs[0])):
        with pytest.raises(ec.InputError):
            call()
    for bad in (dict(value=np.nan), dict(gradient=G0 * np.inf), dict(hessian=H * np.nan)):
        with pytest.raises(ec.NonFiniteError):
            ec.from_derivatives(xs, bad.get("value", 7.0), bad.get("gradient", G0), hessian=bad.get("hessian", H))
    other = ec.Model(order=2).input(1.0, std=0.1)
    with pytest.raises(ec.InputError):
        ec.from_derivatives([xs[0], np.nan], 7.0, [1.0, 1.0], hessian=np.eye(2))
    with pytest.raises(ec.ModelMismatchError):
        ec.from_derivatives([xs[0], other], 7.0, [1.0, 1.0], hessian=np.eye(2))
    z = m.complex_input(1 + 1j, std=0.1, pseudo_variance=0.0, bias=0.0)
    with pytest.raises((ec.InputError, ec.UnsupportedOperationError)):
        ec.from_derivatives([z], 7.0, [1.0], hessian=[[1.0]])
    c = ec.Model(order=1, certified=True)
    with pytest.raises(ec.UncertifiedError, match="wrap"):
        ec.from_derivatives([c.input(1.0, std=0.5)], 7.0, [1.0])


def test_inside_sensitivities():
    """The engine then replaces Γ by another form: the Hessian is right there, contractions are refused."""
    def f(*xs):
        return ec.from_derivatives(xs, 7.0, G0, hessian=H)

    g, h = ec.sensitivities(f, at=AT, hessian=True)
    np.testing.assert_allclose(g, G0)
    np.testing.assert_allclose(h, H, rtol=1e-14)

    def c(*xs):
        D = ec.error_directions(xs)
        return ec.from_derivatives(xs, 7.0, G0, directional=(D, contractions(D)))

    with pytest.raises(ec.UnsupportedOperationError, match="hessian"):
        ec.sensitivities(c, at=AT, hessian=True)
