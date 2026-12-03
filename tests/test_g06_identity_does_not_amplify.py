"""G6: the exercise "the identity that amplifies errors".

V1, V2 independent, σ = 1; u(x1, x2) = (x1, x1 + x2). With U1 = V1, U2 = V1 + V2 and V2′ = U2 − U1, the error calculus
gives V2′.std == 1 exactly and Γ[U1, U2] == 1. The rule (⋆) σ_F = Σ |∂_i F| σ_i, applied along the chain, would give
σ_U2 = 1 + 1 = 2, then σ_V2′ = |1|·2 + |−1|·1 = 3 for the identity V2′ = V2; nothing in the library computes it.
"""

import numpy as np

import errorcalculus as ec


def test_identity_does_not_amplify():
    m = ec.Model(order=1)
    V1 = m.input(0.0, std=1.0, name="V1")
    V2 = m.input(0.0, std=1.0, name="V2")
    U1 = V1
    U2 = V1 + V2
    V2p = U2 - U1
    assert V2p.std == 1.0
    assert ec.gamma(U1, U2) == 1.0
    # the rule (⋆) would give 3 here (not computed by the library)


def test_identity_operator_level():
    L = ec.BiasOperator(drift=np.zeros(2), diffusion=np.eye(2), dimension=2)
    u = lambda a, b: [a, a + b]  # noqa: E731
    u_inv = lambda a, b: [a, b - a]  # noqa: E731
    back = L.transport(u, inverse=u_inv).transport(u_inv, inverse=u)
    for w in np.random.default_rng(0).normal(size=(10, 2)):
        b, D = back.coefficients(at=w)
        assert np.max(np.abs(b)) <= 1e-15
        assert np.max(np.abs(D - np.eye(2))) <= 1e-15
