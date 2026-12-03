"""G5: transport of the bias operator. θ_{v∘u}(L) = θ_v(θ_u(L)) and θ_{u⁻¹}(θ_u(L)) = L (coefficients compared at
points w); closed oracle for a linear u(x) = M x: drift′ = M·drift, diffusion′ = M D Mᵀ. Tolerance 1e-10."""

import numpy as np
import pytest

import errorcalculus as ec

DRIFT = np.array([0.1, -0.2])
DIFF = np.array([[0.3, 0.1], [0.1, 0.2]])


def base():
    return ec.BiasOperator(drift=DRIFT, diffusion=DIFF, dimension=2)


def close(a, b, tol=1e-10):
    return np.max(np.abs(np.asarray(a) - np.asarray(b))) <= tol * max(1.0, np.max(np.abs(b)))


def polar(r, t):
    return [r * ec.cos(t), r * ec.sin(t)]


def polar_inv(x, y):
    return [ec.hypot(x, y), ec.atan2(y, x)]


def expo(a, b):
    return [ec.exp(a), ec.exp(b)]


def expo_inv(p, q):
    return [ec.log(p), ec.log(q)]


def points(rs, n=20):
    """Points (r, θ) with r > 0 and θ in ]−π, π[ (where polar is a local diffeomorphism)."""
    return np.column_stack([rs.uniform(0.3, 2.0, n), rs.uniform(-3.0, 3.0, n)])


def test_g05_linear_closed_form():
    M = np.array([[2.0, 1.0], [-0.5, 1.5]])
    Minv = np.linalg.inv(M)
    u = lambda a, b: [M[0, 0] * a + M[0, 1] * b, M[1, 0] * a + M[1, 1] * b]  # noqa: E731
    ui = lambda a, b: [Minv[0, 0] * a + Minv[0, 1] * b, Minv[1, 0] * a + Minv[1, 1] * b]  # noqa: E731
    T = base().transport(u, inverse=ui)
    rs = np.random.default_rng(0)
    for w in rs.normal(size=(20, 2)):
        b, D = T.coefficients(at=w)
        assert close(b, M @ DRIFT)
        assert close(D, M @ DIFF @ M.T)


def test_g05_round_trip_polar():
    L = base()
    back = L.transport(polar, inverse=polar_inv).transport(polar_inv, inverse=polar)
    rs = np.random.default_rng(1)
    for w in points(rs):
        b, D = back.coefficients(at=w)
        assert close(b, DRIFT)
        assert close(D, DIFF)


def test_g05_composition_polar_then_exp():
    L = base()
    two_steps = L.transport(polar, inverse=polar_inv).transport(expo, inverse=expo_inv)
    comp = lambda r, t: expo(*polar(r, t))  # noqa: E731
    comp_inv = lambda p, q: polar_inv(*expo_inv(p, q))  # noqa: E731
    one_step = L.transport(comp, inverse=comp_inv)
    rs = np.random.default_rng(2)
    for rt in points(rs):
        w = np.exp([rt[0] * np.cos(rt[1]), rt[0] * np.sin(rt[1])])
        b1, D1 = one_step.coefficients(at=w)
        b2, D2 = two_steps.coefficients(at=w)
        assert close(b1, b2)
        assert close(D1, D2)


def test_g05_errors():
    L = base()
    with pytest.raises(ec.TransportError):
        L.transport(lambda a, b: [a + b], inverse=lambda a, b: [a, b]).coefficients(at=[1.0, 2.0])
    with pytest.raises(ec.TransportError):  # inconsistent inverse
        L.transport(expo, inverse=lambda p, q: [p, q]).coefficients(at=[1.0, 2.0])
