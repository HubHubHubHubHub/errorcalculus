"""G17: domain. Outside the domain → DomainError; non-C² point or infinite derivative with a non-zero sharp →
NonDifferentiableError; overflow → NonFiniteError; never nan/inf returned silently; same refusals at both orders."""

import numpy as np
import pytest

import errorcalculus as ec

OUTSIDE = [
    (ec.log, 0.0), (ec.log, -1.0), (ec.log2, 0.0), (ec.log10, -2.0), (ec.log1p, -1.0), (ec.log1p, -3.0),
    (ec.sqrt, -1e-300), (ec.asin, 1.5), (ec.acos, -1.0000001), (ec.acosh, 0.5), (ec.atanh, 1.0), (ec.atanh, -1.0),
]
NONDIFF = [(ec.sqrt, 0.0), (ec.asin, 1.0), (ec.asin, -1.0), (ec.acos, 1.0), (ec.acos, -1.0), (ec.acosh, 1.0),
           (abs, 0.0)]


def models():
    return [ec.Model(order=1), ec.Model(order=2)]


@pytest.mark.parametrize("fn,x", OUTSIDE)
@pytest.mark.parametrize("order", [1, 2])
def test_g17_outside(fn, x, order):
    m = ec.Model(order=order)
    q = m.input(x, std=0.1)
    with pytest.raises(ec.DomainError):
        fn(q)
    exact = m.input(x, std=0.0)
    with pytest.raises(ec.DomainError):
        fn(exact)
    arr = m.input_array([0.5, x], std=0.1)
    with pytest.raises(ec.DomainError):
        fn(arr)


@pytest.mark.parametrize("fn,x", NONDIFF)
@pytest.mark.parametrize("order", [1, 2])
def test_g17_nondiff(fn, x, order):
    m = ec.Model(order=order)
    q = m.input(x, std=0.1)
    with pytest.raises(ec.NonDifferentiableError):
        fn(q)
    exact = m.input(x, std=0.0)
    r = fn(exact)
    assert r.gamma == 0.0 and not r.sharp
    if order == 2:
        assert r.bias == 0.0
    regular = 2.0 if fn is ec.acosh else 0.5
    arr = m.input_array([regular, x], std=[0.1, 0.0])
    r_arr = fn(arr) if fn is not abs else abs(arr)
    assert r_arr.gamma[1] == 0.0 and r_arr.gamma[0] > 0.0
    arr2 = m.input_array([regular, x], std=0.1)
    with pytest.raises(ec.NonDifferentiableError):
        fn(arr2) if fn is not abs else abs(arr2)


@pytest.mark.parametrize("order", [1, 2])
def test_g17_systematic_error_at_nondiff_point(order):
    """The domain rule looks at the sharp only, identically at both orders; at order 2 an input of std=0 with a
    bias depends on an error and cannot be carried through a point where f′ is infinite: NonDifferentiableError (G17)."""
    m = ec.Model(order=order)
    s = m.input(0.0, std=0.0, bias=0.1) if order == 2 else m.input(0.0, std=0.0)
    if order == 1:
        assert ec.sqrt(s).value == 0.0
        return
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(s)


@pytest.mark.parametrize("order", [1, 2])
def test_g17_division_and_powers(order):
    m = ec.Model(order=order)
    x = m.input(0.0, std=0.1)
    y = m.input(2.0, std=0.1)
    z0 = m.input(0.0, std=0.0)
    with pytest.raises(ec.DomainError):
        y / x
    with pytest.raises(ec.DomainError):
        1.0 / x
    with pytest.raises(ec.DomainError):
        y / 0.0
    with pytest.raises(ec.DomainError):
        x ** -1
    with pytest.raises(ec.DomainError):
        m.input(-2.0, std=0.1) ** 0.5
    with pytest.raises(ec.NonDifferentiableError):
        x ** 0.5
    with pytest.raises(ec.NonDifferentiableError):
        x ** -0.5
    assert (z0 ** 0.5).value == 0.0 and (z0 ** 0.5).gamma == 0.0
    with pytest.raises(ec.DomainError):
        z0 ** -0.5
    one = x ** 0
    assert one.value == 1.0 and one.gamma == 0.0
    assert (x ** 1) is x
    sq = x ** 2
    assert sq.value == 0.0 and sq.gamma == 0.0
    if order == 2:
        assert sq.bias == pytest.approx(0.01)
    with pytest.raises(ec.DomainError):
        x ** y
    with pytest.raises(ec.DomainError):
        (-2.0) ** y
    with pytest.raises(ec.DomainError):
        0.0 ** y


@pytest.mark.parametrize("order", [1, 2])
def test_g17_binary_singular(order):
    m = ec.Model(order=order)
    x = m.input(0.0, std=0.1)
    y = m.input(0.0, std=0.1)
    neg = m.input(-1.0, std=0.1)
    with pytest.raises(ec.NonDifferentiableError):
        ec.hypot(x, y)
    with pytest.raises(ec.NonDifferentiableError):
        ec.atan2(y, x)
    with pytest.raises(ec.NonDifferentiableError):  # the cut of atan2
        ec.atan2(y, neg)
    assert ec.atan2(0.0, neg).value == pytest.approx(np.pi)  # exact ordinate: smooth in the abscissa
    assert ec.hypot(m.input(0.0, std=0.0), 0.0).value == 0.0


@pytest.mark.parametrize("order", [1, 2])
def test_g17_overflow(order):
    m = ec.Model(order=order)
    x = m.input(1000.0, std=0.1)
    with pytest.raises(ec.NonFiniteError):
        ec.exp(x)
    with pytest.raises(ec.NonFiniteError):
        ec.cosh(x)
    with pytest.raises(ec.NonFiniteError):
        x * 1e308
    big = m.input(1e200, std=1e199)
    with pytest.raises(ec.NonFiniteError):
        big * big
    arr = m.input_array([1.0, 1000.0], std=0.1)
    with pytest.raises(ec.NonFiniteError):
        ec.exp(arr)
    with pytest.raises(ec.NonFiniteError):
        x + float("inf")


def test_g17_unsupported():
    m = ec.Model(order=2)
    x = m.input(1.5, std=0.1)
    import math

    for op in (float, int, complex, round, math.floor, math.ceil, math.trunc):
        with pytest.raises(ec.UnsupportedOperationError):
            op(x)
    with pytest.raises(ec.UnsupportedOperationError):
        x % 1.0
    with pytest.raises(ec.UnsupportedOperationError):
        x // 1.0
    with pytest.raises(ec.UnsupportedOperationError):
        math.exp(x)
    with pytest.raises(ec.UnsupportedOperationError):
        np.floor(x)
    with pytest.raises(ec.UnsupportedOperationError):
        np.sign(x)
    with pytest.raises(TypeError):
        hash(x)


def test_g17_inputs_invalid():
    m = ec.Model(order=2)
    with pytest.raises(ec.InputError):
        m.input(float("nan"), std=0.1)
    with pytest.raises(ec.InputError):
        m.input(1.0, std=-0.1)
    with pytest.raises(ec.InputError):
        m.input(1.0, std=0.1, variance=0.01)
    with pytest.raises(ec.InputError):
        m.input(1.0)
    with pytest.raises(ec.InputError):
        m.input(1.0, std=float("inf"))
    with pytest.raises(ec.InputError):
        m.input(1.0, std=0.1, bias=float("nan"))
    with pytest.raises(ec.InputError):
        m.input(1.0, std=0.1, name="a:b")
