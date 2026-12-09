"""G49: the bridge to layer 1 — S.inputs declares one input per coordinate (one group per factor) with the variance
c(at) and the bias a(at); Γ[F] and A[F] computed by layer 1 agree with S.gamma and S.bias (1e-13 at the scale of the
terms); bias_operator() goes through the same routine as S.gamma and S.local_bias (equal to the bit); refusals:
a coordinate outside 𝒟A, order 1 without first_order, a certified model (first); a failure creates nothing."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck(mean=1.0, std=2.0, gamma=0.5)
J = st.jacobi(2.0, 3.0)
P = st.product(O, J, weights=(1.0, 0.25))
PT = (0.5, 0.3)


def F(x, y):
    return x * x * y


def test_inputs_reproduce_gamma_and_bias_in_d1():
    m = ec.Model(order=2)
    (x,) = O.inputs(m, at=0.7)
    q = ec.exp(x) * x
    f = lambda t: ec.exp(t) * t
    assert ec.gamma(q) == pytest.approx(O.gamma(f, at=0.7), rel=1e-13)
    assert q.bias == pytest.approx(O.bias(f, at=0.7), rel=1e-13)
    assert m.sources == ("x0",) and len(m.groups) == 1


def test_inputs_of_a_product():
    m = ec.Model(order=2)
    xs = P.inputs(m, at=PT, names=("u", "v"))
    assert tuple(m.groups) == ("u", "v")                                     # one group per factor
    q = F(*xs)
    assert ec.gamma(q) == pytest.approx(P.gamma(F, at=PT), rel=1e-13)
    assert q.bias == pytest.approx(P.local_bias(F, at=PT), rel=1e-13)


def test_the_xy_test():
    """F = xy on OU(0, 1) ⊗ OU(0, 9) (Γ[I] = σ²): c = (1, 9), a = (−x/2, −y/2); Γ[F] = y²·1 + x²·9 = 2.88 and
    A[F] = y a₁ + x a₂ = −xy = 0.48 at (0.4, −1.2) (C4: no cross term, the coordinates are independent)."""
    Q = st.product(st.ornstein_uhlenbeck(), st.ornstein_uhlenbeck(std=3.0))
    m = ec.Model(order=2)
    x, y = Q.inputs(m, at=(0.4, -1.2))
    q = x * y
    assert ec.gamma(q) == pytest.approx(2.88, rel=1e-13)
    assert q.bias == pytest.approx(0.48, rel=1e-13)
    assert Q.gamma(lambda u, v: u * v, at=(0.4, -1.2)) == pytest.approx(2.88, rel=1e-14)
    assert Q.local_bias(lambda u, v: u * v, at=(0.4, -1.2)) == pytest.approx(0.48, rel=1e-14)


def test_bias_operator_is_the_same_routine():
    for S, at, f, g in ((O, 0.7, lambda t: ec.exp(t) * t, lambda t: t * t),
                        (J, 0.3, lambda t: t ** 3, lambda t: ec.log(1 + t)),
                        (P, PT, F, lambda x, y: x + y * y)):
        L = S.bias_operator()
        w = np.atleast_1d(np.asarray(at, dtype=float))
        assert isinstance(L, ec.BiasOperator) and L.dimension == S.dim
        assert L.apply(f, at=w) == S.local_bias(f, at=at)                      # to the bit
        assert L.gamma(f, at=w) == S.gamma(f, at=at)
        assert L.gamma(f, g, at=w) == S.gamma(f, g, at=at)
        b, D = L.coefficients(at=w)
        assert np.array_equal(b, np.atleast_1d(S.drift(at=at))) and np.array_equal(D, S.diffusion(at=at))


def test_bias_operator_with_a_constant_two():
    """c = 2: the factorised path of BiasOperator gives 1.9999999999999996; the structure gives 2."""
    S = st.ornstein_uhlenbeck(gamma=2.0)
    assert S.bias_operator().gamma(lambda t: t, at=np.array([0.3])) == 2.0


def test_refusals_in_order():
    U = st.uniform(0.0, 1.0, gamma=1.0)                   # I is not in the domain
    cm = ec.Model(order=2, certified=True)
    with pytest.raises(ec.UncertifiedError):
        U.inputs(cm, at=0.5)                                # the certified refusal comes first
    with pytest.raises(st.BoundaryError):
        U.inputs(ec.Model(order=2), at=0.5)
    with pytest.raises(st.BoundaryError):
        U.bias_operator()
    with pytest.raises(ec.FirstOrderError):
        O.inputs(ec.Model(order=1), at=0.5)
    with pytest.raises(ec.InputError):
        O.inputs(ec.Model(order=2), at=0.5, first_order=True)
    with pytest.raises(ec.InputError):
        O.inputs("m", at=0.5)
    with pytest.raises(ec.InputError):
        P.inputs(ec.Model(order=2), at=0.5)


def test_first_order_does_not_need_the_domain():
    """first_order=True declares inputs without bias: only c(at) is used, so the uniform with constant Γ passes."""
    U = st.uniform(0.0, 1.0, gamma=1.0)
    m = ec.Model(order=1)
    (x,) = U.inputs(m, at=0.5, first_order=True)
    assert ec.gamma(x) == pytest.approx(1.0, rel=1e-15)


def test_atomic_failure():
    m = ec.Model(order=2)
    m.input(1.0, std=1.0, name="v")
    before = (m.inputs, m.sources, dict(m.groups))
    with pytest.raises(ec.DuplicateNameError):
        P.inputs(m, at=PT, names=("u", "v"))                # the second name collides: nothing created
    assert (m.inputs, m.sources, dict(m.groups)) == before
    with pytest.raises(ec.InputError):
        P.inputs(m, at=PT, names=("u", "u"))
    assert (m.inputs, m.sources, dict(m.groups)) == before


def test_default_names_skip_used_ones():
    m = ec.Model(order=2)
    m.input(1.0, std=1.0)                                  # x0
    xs = P.inputs(m, at=PT)
    assert tuple(m.groups) == ("x0", "x1", "x2") and len(xs) == 2


def test_null_factor_rule():
    """A factor with c = 0 and a = 0 at the point gives an exact constant (no group)."""
    with pytest.warns(st.StructureWarning):
        Z = st.product(O, st.ornstein_uhlenbeck(gamma=0.0))
    m = ec.Model(order=2)
    xs = Z.inputs(m, at=(0.5, 0.0))
    assert len(m.groups) == 1 and ec.gamma(xs[1]) == 0.0 and xs[1].bias == 0.0


def test_from_drift_refuses_when_drift_not_in_L2():
    with pytest.warns(st.StructureWarning):
        T = st.ErrorStructure.from_drift(lambda x: ec.exp(x * x), lambda x: -x * ec.exp(x * x))
    with pytest.raises(st.BoundaryError, match="coordinates_in_domain"):
        T.inputs(ec.Model(order=2), at=0.3)
    with pytest.raises(st.BoundaryError):
        T.bias_operator()
