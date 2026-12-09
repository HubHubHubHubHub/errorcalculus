"""G44 (dimension 1): the weak form of the generator.

For f, g regular on each piece between the declared kinks x_k,

    −ℰ(f, g) = H − B + J,   H = E[ℒf·g],   B = ½[p c f′ g] (outgoing, between the ends),   J = ½ Σ_k p c [f′] g (x_k),

with ℰ(f, g) = ½ E[c f′ g′], ℒf = a f′ + ½ c f″, [f′] = f′(x_k+) − f′(x_k−). B vanishes at an end that is not regular
(∫ dx/(p c) = ∞ near it). Every expected value below is exact: a closed form, or computed with sympy outside the library
(exact expression next to the literal). The energy and H are computed by two independent integrals.
"""

import math

import pytest

import errorcalculus as ec
from errorcalculus import structures as st

SQ2PI = math.sqrt(2 * math.pi)


def assert_case(chk, energy, interior, boundary, singular=0.0, rel=1e-12):
    scale = max(abs(energy), abs(interior), abs(boundary), abs(singular))
    assert isinstance(chk, st.GeneratorCheck)
    assert chk.energy.value == pytest.approx(energy, rel=0, abs=rel * scale)
    assert chk.interior.value == pytest.approx(interior, rel=0, abs=rel * scale)
    assert chk.boundary == pytest.approx(boundary, rel=0, abs=rel * scale)
    assert chk.singular == pytest.approx(singular, rel=0, abs=rel * scale)
    assert abs(chk.gap) <= rel * scale
    assert chk.gap == pytest.approx(chk.energy.value + chk.interior.value - chk.boundary + chk.singular, rel=1e-15,
                                    abs=1e-15 * scale)
    assert chk.status == "identity holds"
    assert chk.scale == pytest.approx(scale, rel=1e-10)


def test_uniform_constant_gamma_identity_is_not_in_the_domain():
    """Bouleau 2003, Example III.3 and Remark III.5, p. 34–36: [0, 1], Γ[u] = u′², f = g = I. The weak bias of I is
    ½(δ₀ − δ₁): (ℰ, H, B, gap) = (½, 0, ½, 0)."""
    U = st.uniform(0.0, 1.0, gamma=1.0)
    assert_case(U.check_generator(lambda x: x, lambda x: x), 0.5, 0.0, 0.5)


def test_uniform_neumann_witness():
    """f = g = x²/2 − x³/3: f′(0) = f′(1) = 0 (Remark III.5, p. 36: f ∈ 𝒟A, Af = ½f″). (ℰ, H, B) = (1/60, −1/60, 0).
    This case, unlike the previous one, sees the sign of the identity."""
    U = st.uniform(0.0, 1.0, gamma=1.0)
    f = lambda x: x ** 2 / 2 - x ** 3 / 3
    assert_case(U.check_generator(f, f), 1 / 60, -1 / 60, 0.0)
    assert U.bias(f, at=0.25) == pytest.approx(0.5 * (1 - 2 * 0.25), rel=1e-15, abs=0)


@pytest.mark.parametrize("name,low,high,gam,f,g,E,H,B", [
    # sympy: (1/2, 1/2, ½·(2 − 0))
    ("x2_x", 0.0, 1.0, 1.0, lambda x: x ** 2, lambda x: x, 0.5, 0.5, 1.0),
    # sympy: cos(πx), x² : (−1, 1, 0)
    ("cos", 0.0, 1.0, 1.0, lambda x: ec.cos(math.pi * x), lambda x: x ** 2, -1.0, 1.0, 0.0),
    # sympy: [−1, 2], Γ = ½ u′², e^x, x : ℰ = (e³ − 1)e^{−1}/12, H = (2 + e³)e^{−1}/12, B = ½(e²/3 + e^{−1}/6)
    ("exp", -1.0, 2.0, 0.5, lambda x: ec.exp(x), lambda x: x, (math.exp(3) - 1) * math.exp(-1) / 12,
     (2 + math.exp(3)) * math.exp(-1) / 12, 0.5 * (math.exp(2) / 3 + math.exp(-1) / 6)),
])
def test_uniform_constant_gamma(name, low, high, gam, f, g, E, H, B):
    assert_case(st.uniform(low, high, gamma=gam).check_generator(f, g), E, H, B)


@pytest.mark.parametrize("low,high,f,g,E", [
    (0.0, 1.0, lambda x: x, lambda x: x ** 2, 1 / 60),                 # sympy: 1/60
    (0.0, 1.0, lambda x: ec.exp(x), lambda x: x, -19 + 7 * math.e),     # sympy: 7e − 19
    (-1.0, 3.0, lambda x: x ** 2, lambda x: x, 8 / 15),                 # sympy: 8/15
])
def test_uniform_without_border_terms(low, high, f, g, E):
    """Bouleau 2003, § VI.1.1, Lemma VI.2, p. 93–95: Γ[u] = (x − l)²(h − x)²u′²/(h − l)², no boundary term."""
    S = st.uniform(low, high, gamma="no_boundary")
    assert_case(S.check_generator(f, g), E, -E, 0.0)


def test_uniform_without_border_terms_bias_of_the_book():
    """Lemma VI.2 and p. 95: A[U] = U(1 − U)(1 − 2U), A[u] = ½x²(1 − x)²u″ + x(1 − x)(1 − 2x)u′."""
    S = st.uniform(0.0, 1.0, gamma="no_boundary")
    for x in (0.1, 0.5, 0.83):
        assert S.bias(lambda u: u, at=x) == pytest.approx(x * (1 - x) * (1 - 2 * x), rel=1e-14, abs=1e-17)
        expected = 0.5 * x ** 2 * (1 - x) ** 2 * (-math.sin(x)) + x * (1 - x) * (1 - 2 * x) * math.cos(x)
        assert S.bias(ec.sin, at=x) == pytest.approx(expected, rel=1e-13, abs=1e-16)


@pytest.mark.parametrize("a,b,E2,E1", [
    # sympy: ℰ(x², x) = 16/(315 B(½, 2)), ℰ(x, x) = 8/(105 B(½, 2)) ; B(½, 2) = 4/3
    (0.5, 2.0, 16 / (315 * 4 / 3), 8 / (105 * 4 / 3)),
    # sympy: π/(16 B(½, ½)) = 1/16 for both
    (0.5, 0.5, 1 / 16, 1 / 16),
    # sympy: 1/(105 B(3, 2)), 1/(120 B(3, 2)) ; B(3, 2) = 1/12
    (3.0, 2.0, 12 / 105, 12 / 120),
])
def test_jacobi_no_boundary_part(a, b, E2, E1):
    """Beta(a, b), Γ[I] = x(1 − x): p c = x^a(1 − x)^b/B(a, b) → 0 at both ends, even where p diverges (a or b < 1)."""
    J = st.jacobi(a, b)
    assert_case(J.check_generator(lambda x: x ** 2, lambda x: x), E2, -E2, 0.0)
    assert_case(J.check_generator(lambda x: x, lambda x: x), E1, -E1, 0.0)
    assert E1 == pytest.approx(a * b / (2 * (a + b) * (a + b + 1)), rel=1e-15)


@pytest.mark.parametrize("shape,scale,E", [(1.0, 1.0, 6 / 25), (2.5, 2.0, 63 / 5), (0.5, 1.0, 3 / 40)])
def test_multiplicative_gamma(shape, scale, E):
    """Γ[I] = α²x² on Gamma(k, θ) (Bouleau 2003, § VII.1.1 d), p. 140: constant proportional error), α = 0.2;
    sympy: ℰ(x², x) = 6/25, 63/5, 3/40."""
    law = "exponential" if shape == 1.0 and scale == 1.0 else "gamma"
    kw = {} if law == "exponential" else {"shape": shape, "scale": scale}
    S = st.multiplicative(law, alpha=0.2, **kw)
    assert_case(S.check_generator(lambda x: x ** 2, lambda x: x), E, -E, 0.0)


LN = dict(s0=100.0, sigma=0.2, r=0.02, t=1.0)


def test_lognormal_smooth():
    S = st.lognormal(**LN)
    # sympy: ℰ(y, y) = 200 e^{2/25} ; ℰ(y², y) = 40000 e^{9/50} ; ℰ(log y, y) = 2 e^{1/50}
    assert_case(S.check_generator(lambda y: y, lambda y: y), 200 * math.exp(2 / 25), -200 * math.exp(2 / 25), 0.0)
    assert_case(S.check_generator(lambda y: y ** 2, lambda y: y), 40000 * math.exp(9 / 50), -40000 * math.exp(9 / 50),
                0.0)
    assert_case(S.check_generator(ec.log, lambda y: y), 2 * math.exp(1 / 50), -2 * math.exp(1 / 50), 0.0)


@pytest.mark.parametrize("s0,sig,r,t", [(100.0, 0.2, 0.05, 2.0), (3.0, 0.5, -0.01, 0.25)])
def test_lognormal_energy_for_any_horizon(s0, sig, r, t):
    """ℰ(y, y) = ½σ²E[Y²] = ½σ²s₀² exp(2rt + σ²t) (log Y ~ N(log s₀ + (r − σ²/2)t, σ²t)): the weight 1/t enters once."""
    E = 0.5 * sig ** 2 * s0 ** 2 * math.exp(2 * r * t + sig ** 2 * t)
    S = st.lognormal(s0=s0, sigma=sig, r=r, t=t)
    assert_case(S.check_generator(lambda y: y, lambda y: y), E, -E, 0.0)


def call(y):
    return 0.5 * ((y - 100.0) + abs(y - 100.0))


def test_call_at_the_strike_test_function_one():
    """(y − K)⁺ under the log-normal structure, s₀ = K = 100, σ = 0.2, t = 1, r = 0.02 (log Y ~ N(log 100, 0.04)).
    With v = 1: ℰ = 0, the naive bias H = E[1_{y>K} ℒ] = −10/√(2π), the interior mass J = ½σ²K²p(K) = 10/√(2π)."""
    S = st.lognormal(**LN)
    m = 10 / SQ2PI
    assert m == pytest.approx(3.9894228040143268, rel=1e-16)
    chk = S.check_generator(call, lambda y: 1.0 + 0.0 * y, kinks=(100.0,))
    assert chk.singular == pytest.approx(m, rel=1e-14, abs=0)
    assert_case(chk, 0.0, -m, 0.0, m, rel=1e-11)


def test_call_at_the_strike_test_function_identity():
    """Same call, v = y: sympy gives ℰ = 100(2 − erfc(√2/5))e^{2/25}, J = ½·1000√2/√π."""
    S = st.lognormal(**LN)
    E = 100 * (2 - math.erfc(math.sqrt(2) / 5)) * math.exp(2 / 25)
    J = 500 * math.sqrt(2) / math.sqrt(math.pi)
    chk = S.check_generator(call, lambda y: y, kinks=(100.0,))
    assert_case(chk, E, -E - J, 0.0, J, rel=1e-11)


def test_undeclared_kink_is_seen_in_the_gap():
    S = st.lognormal(**LN)
    chk = S.check_generator(call, lambda y: 1.0 + 0.0 * y)
    assert chk.status != "identity holds"
    assert "kinks" in chk.message


def test_local_bias_at_a_kink_is_not_defined():
    S = st.lognormal(**LN)
    with pytest.raises(ec.NonDifferentiableError):
        S.local_bias(call, at=100.0)
    assert S.local_bias(call, at=120.0) == pytest.approx(S.drift(at=120.0)[0], rel=1e-15)


def test_fields_of_the_report():
    chk = st.uniform(0.0, 1.0, gamma=1.0).check_generator(lambda x: x, lambda x: x)
    for f in ("energy", "interior", "boundary", "singular", "kinks", "gap", "scale", "status", "message"):
        assert hasattr(chk, f)
    for I in (chk.energy, chk.interior):
        assert isinstance(I, st.Integral)
        assert I.status == "checked" and I.evaluations > 0 and I.error is not None and "Gauss" in I.method
    with pytest.raises(AttributeError):
        chk.gap = 0.0
