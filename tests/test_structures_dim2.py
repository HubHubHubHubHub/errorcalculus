"""Structures given by a density in dimension 2 on a bounded box (G43 d = 2, G44 d = 2): coefficients, the conormal
boundary part of the weak form, the minimal closure and the declared reflecting closure.

Exact values (sympy, outside the library), on the square [0, 1]²:
- p ∝ (1 + x)(1 + y²) (Z = 2), c = [[1 + x², ρxy], [ρxy, 1 + y]], ρ = 3/10; at (0.3, 0.6):
  a = ½ div(p c)/p = (4354/5525, 14549/11050); with f = x²y + y³/3 and g = 1 + xy², Γ[f, g] = 520263/1250000 and
  ℒf = 557493/221000; ℰ(f, g) = 96881/100800, H = E[ℒf·g] = 522577/100800, B = ½∮ p g nᵀc∇f = 14749/2400, and
  ℰ + H − B = 0 (the identity −ℰ = H − B);
- p = 1, c = [[1, ρ], [ρ, 1]], f = cos(πy), g = cos(πx): ℰ = 2ρ, H = 0, B = 2ρ. ∂ₙf = 0 on every side, but the
  conormal flux ±ρπ sin(πy) on the vertical sides is not 0: f is not in the domain of the reflecting generator
  (counterexample of the review of the API, 09/12).
"""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

RHO = 0.3
SQ = ((0.0, 1.0), (0.0, 1.0))


def p2(x, y):
    return (1.0 + x) * (1.0 + y * y)


def c2(x, y):
    return [[1.0 + x * x, RHO * x * y], [RHO * x * y, 1.0 + y]]


def f2(x, y):
    return x * x * y + y ** 3 / 3.0


def g2(x, y):
    return 1.0 + x * y * y


def const_c(rho):
    def c(x, y):
        return [[1.0 + 0.0 * x, rho + 0.0 * x], [rho + 0.0 * y, 1.0 + 0.0 * y]]
    return c


def one(x, y):
    return 1.0 + 0.0 * x


def close(a, b, rel):
    return abs(a - b) <= rel * max(abs(b), 1e-300)


S = st.ErrorStructure.from_density(p2, c2, support=SQ, assume=("reflecting_closure",))
AT = (0.3, 0.6)


def test_attributes():
    assert S.dim == 2 and S.support == SQ
    assert S.core == "C1_up_to_boundary" and S.boundary == "reflecting"
    assert S.assumptions["reflecting_closure"].status == "declared"
    assert S.assumptions["normalized"].status == "checked"
    assert close(S.density(at=AT), 1.3 * 1.36 / 2.0, 1e-12)


def test_coefficients():
    a = S.drift(at=AT)
    assert a.shape == (2,)
    assert close(a[0], 4354.0 / 5525.0, 1e-12) and close(a[1], 14549.0 / 11050.0, 1e-12)
    C = S.diffusion(at=AT)
    assert np.allclose(C, [[1.09, 0.054], [0.054, 1.6]], rtol=1e-14, atol=0.0)
    assert close(S.gamma(f2, g2, at=AT), 520263.0 / 1250000.0, 1e-13)
    assert close(S.local_bias(f2, at=AT), 557493.0 / 221000.0, 1e-12)


def test_weak_form_with_the_conormal_boundary_part():
    r = S.check_generator(f2, g2)
    assert close(r.energy.value, 96881.0 / 100800.0, 1e-10)
    assert close(r.interior.value, 522577.0 / 100800.0, 1e-10)
    assert close(r.boundary, 14749.0 / 2400.0, 1e-10)
    assert r.singular == 0.0 and r.kinks == ()
    assert abs(r.gap) <= 1e-9 * r.scale and r.status == "identity holds"


def test_conormal_counterexample():
    R = st.ErrorStructure.from_density(one, const_c(RHO), support=SQ, assume=("reflecting_closure",))
    f = lambda x, y: ec.cos(math.pi * y)
    g = lambda x, y: ec.cos(math.pi * x)
    r = R.check_generator(f, g)
    assert close(r.energy.value, 2 * RHO, 1e-10) and abs(r.interior.value) <= 1e-12 and close(r.boundary, 2 * RHO, 1e-10)
    with pytest.raises(ec.BoundaryError):
        R.bias(f, at=(0.4, 0.3), assume_in_domain=True)
    R0 = st.ErrorStructure.from_density(one, const_c(0.0), support=SQ, assume=("reflecting_closure",))
    v = R0.bias(f, at=(0.4, 0.3), assume_in_domain=True)
    assert close(v, -0.5 * math.pi ** 2 * math.cos(0.3 * math.pi), 1e-12)
    with pytest.raises(ec.BoundaryError):                         # dimension 2: the membership must be declared
        R0.bias(f, at=(0.4, 0.3))


def test_minimal_closure_by_default():
    M = st.ErrorStructure.from_density(one, const_c(RHO), support=SQ)
    assert M.core == "C1_compact" and M.boundary == "dirichlet"
    assert M.assumptions["reflecting_closure"].status == "not established"
    assert M.assumptions["coordinates_in_domain"].status == "refuted"
    h = lambda x, y: ec.sin(math.pi * x) * ec.sin(math.pi * y)
    at = (0.4, 0.3)
    expected = math.pi ** 2 * (-math.sin(0.4 * math.pi) * math.sin(0.3 * math.pi)
                               + RHO * math.cos(0.4 * math.pi) * math.cos(0.3 * math.pi))
    assert close(M.bias(h, at=at, assume_in_domain=True), expected, 1e-12)
    with pytest.raises(ec.BoundaryError):                         # a trace that does not vanish
        M.bias(lambda x, y: ec.cos(math.pi * y), at=at, assume_in_domain=True)
    with pytest.raises(ec.BoundaryError):
        M.inputs(ec.Model(order=2), at=at)


def jac(x, y):
    return [[x * (1.0 - x), 0.0 * x], [0.0 * y, y * (1.0 - y)]]


def test_bridge_to_layer_one_in_dimension_two():
    # c vanishes on the sides where the coordinate flux would not: the coordinates may be declared in the domain
    R0 = st.ErrorStructure.from_density(p2, jac, support=SQ, assume=("reflecting_closure", "coordinates_in_domain"))
    assert R0.assumptions["coordinates_in_domain"].status == "declared"
    op = R0.bias_operator()
    assert op.apply(f2, at=list(AT)) == R0.local_bias(f2, at=AT)       # the same path: to the bit
    assert op.gamma(f2, g2, at=list(AT)) == R0.gamma(f2, g2, at=AT)
    m = ec.Model(order=2)
    x, y = R0.inputs(m, at=AT)
    F = f2(x, y)
    assert close(F.gamma, R0.gamma(f2, at=AT), 1e-13) and close(F.bias, R0.local_bias(f2, at=AT), 1e-13)
    # a declaration does not override a coordinate flux seen at the nodes of a side
    S2 = st.ErrorStructure.from_density(p2, c2, support=SQ, assume=("reflecting_closure", "coordinates_in_domain"))
    assert S2.assumptions["coordinates_in_domain"].status == "refuted"
    with pytest.raises(ec.BoundaryError):
        S2.bias_operator()


def test_energy_in_dimension_two():
    e = S.energy(f2, g2)
    assert e.status == "checked" and close(e.value, 96881.0 / 100800.0, 1e-10)


@pytest.mark.parametrize("kw,exc", [
    (dict(support=((0.0, math.inf), (0.0, 1.0))), ec.InputError),         # unbounded sides: a later version
    (dict(support=SQ, assume=("other",)), ec.InputError),
])
def test_refusals(kw, exc):
    with pytest.raises(exc):
        st.ErrorStructure.from_density(one, const_c(0.0), **kw)


def test_not_semidefinite():
    with pytest.raises(st.StructureError):
        st.ErrorStructure.from_density(one, const_c(1.5), support=SQ)
