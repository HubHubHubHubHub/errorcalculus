"""Domain of the generator in dimension 1: bias (value of the generator), local_bias (interior expression), domain.

f ∈ 𝒟A iff f ∈ L²(P), ℰ[f] < ∞, Q = p c f′ is absolutely continuous, Q′/(2p) ∈ L²(P), and Q → 0 at the regular ends
(∫ dx/(p c) < ∞ near the end); at an end that is not regular, the flux condition follows from the others. These
conditions are checked numerically, function by function: a check is not a proof, and a check that does not conclude
leaves the condition "not established".
"""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st


def statuses(chk):
    return {a.name: a.status for a in chk.conditions}


def test_uniform_constant_gamma_three_objects():
    """Bouleau 2003, Example III.3, p. 34; Remark III.5, p. 36: I is not in 𝒟A (f′(0) = f′(1) = 1 ≠ 0)."""
    U = st.uniform(0.0, 1.0, gamma=1.0)
    assert U.local_bias(lambda x: x, at=0.5) == 0.0
    with pytest.raises(st.BoundaryError) as e:
        U.bias(lambda x: x, at=0.5)
    assert "flux" in str(e.value) and "local_bias" in str(e.value)
    chk = U.domain(lambda x: x)
    assert isinstance(chk, st.DomainCheck)
    s = statuses(chk)
    assert s["flux_low"] == s["flux_high"] == "refuted" and chk.status == "refuted"
    assert U.assumptions["coordinates_in_domain"].status == "refuted"
    assert issubclass(st.BoundaryError, st.StructureError) and issubclass(st.StructureError, ValueError)


def test_uniform_constant_gamma_neumann_functions_are_in_the_domain():
    U = st.uniform(0.0, 1.0, gamma=1.0)
    f = lambda x: ec.cos(math.pi * x)          # f′(0) = f′(1) = 0 (Remark III.5)
    s = statuses(U.domain(f))
    assert s["flux_low"] == s["flux_high"] == "checked"
    assert U.bias(f, at=0.3) == pytest.approx(-0.5 * math.pi ** 2 * math.cos(0.3 * math.pi), rel=1e-14, abs=0)


def test_ou_accepts_smooth_functions_of_moderate_growth():
    ou = st.ornstein_uhlenbeck()
    for f in (lambda x: x ** 2, ec.sin, lambda x: ec.exp(x / 3), lambda x: x ** 5):
        chk = ou.domain(f)
        assert chk.status == "checked", chk.message
        s = statuses(chk)
        assert s["flux_low"] == s["flux_high"] == "by construction"     # ends at infinity are not regular


def test_ou_refuses_a_function_outside_l2():
    """e^{x²/4} is not in L²(N(0, 1)) (∫ e^{x²/2} e^{−x²/2} = ∞): its bias is not established."""
    ou = st.ornstein_uhlenbeck()
    f = lambda x: ec.exp(x * x / 4)
    chk = ou.domain(f)
    assert chk.status in ("not established", "refuted")
    with pytest.raises(st.BoundaryError):
        ou.bias(f, at=0.5)
    assert ou.local_bias(f, at=0.5) == pytest.approx(
        (-0.0625 + 0.5 * (0.5 + 0.0625)) * math.exp(0.0625), rel=1e-14)   # −½x f′ + ½f″, f′ = (x/2)f, f″ = (½ + x²/4)f
    # declared by the user, function by function
    assert ou.bias(f, at=0.5, assume_in_domain=True) == ou.local_bias(f, at=0.5)


def test_ou_refuses_an_interior_kink():
    """|x − 0.3| has a weak bias with a mass at 0.3 (its derivative jumps by 2): not in 𝒟A."""
    ou = st.ornstein_uhlenbeck()
    f = lambda x: abs(x - 0.3)
    assert ou.domain(f).status in ("refuted", "not established")
    with pytest.raises(st.BoundaryError):
        ou.bias(f, at=1.0)
    with pytest.raises(ec.NonDifferentiableError):
        ou.local_bias(f, at=0.3)


def test_jacobi_flux_is_the_limit_of_the_product():
    """Beta(½, 1), Γ[I] = x(1 − x): p c = √x(1 − x)/2 → 0. f = I: flux 0 although p(0) = ∞, A[I] = ¼ − 3x/4.
    f = √x: p c f′ = (1 − x)/4 → ¼ at 0 (regular end, since a = ½ < 1): not in 𝒟A; a limit along points is reported
    ("not established", with the estimate ¼), not refuted, and bias refuses."""
    J = st.jacobi(0.5, 1.0)
    assert J.bias(lambda x: x, at=0.2) == pytest.approx(0.25 - 0.75 * 0.2, rel=1e-15, abs=0)
    s = statuses(J.domain(lambda x: x))
    assert s["flux_low"] == "checked" and s["flux_high"] == "by construction"   # b = 1: 1 is not regular
    chk = J.domain(ec.sqrt)
    assert statuses(chk)["flux_low"] == "not established" and chk.status == "not established"
    with pytest.raises(st.BoundaryError) as e:
        J.bias(ec.sqrt, at=0.2)
    assert "0.25" in str(e.value)


def test_jacobi_assumptions_and_drift():
    J = st.jacobi(0.5, 2.0)
    assert J.assumptions["coordinates_in_domain"].status == "by construction"
    for x in (0.0, 0.3, 1.0):
        assert J.drift(at=x)[0] == pytest.approx(0.5 * (0.5 - 2.5 * x), rel=1e-15, abs=1e-16)
        assert J.diffusion(at=x)[0, 0] == pytest.approx(x * (1 - x), rel=1e-15, abs=0)
    assert J.density(at=0.0) == math.inf


def test_lognormal_drift_of_the_book():
    """Bouleau 2003, § VII.1.1 e), p. 140: A[I](y) = (y/2)(σ²/2 + r − log(y/s₀)/t), zero at y₀ = s₀e^{(r + σ²/2)t}."""
    s0, sig, r, t = 100.0, 0.2, 0.05, 2.0
    S = st.lognormal(s0=s0, sigma=sig, r=r, t=t)
    for y in (50.0, 100.0, 180.0):
        expected = y / 2 * (sig ** 2 / 2 + r - math.log(y / s0) / t)
        assert S.drift(at=y)[0] == pytest.approx(expected, rel=1e-13, abs=1e-13 * y)
        assert S.bias(lambda u: u, at=y) == pytest.approx(expected, rel=1e-13, abs=1e-13 * y)
        assert S.diffusion(at=y)[0, 0] == pytest.approx(sig ** 2 * y ** 2, rel=1e-14)
    y0 = s0 * math.exp((r + sig ** 2 / 2) * t)
    assert abs(S.drift(at=y0)[0]) <= 1e-13 * y0
    assert S.domain(ec.log).status == "checked"
    assert S.weights == (0.5,)                 # built from ornstein_uhlenbeck(std=√t).scaled(1/t)


def test_multiplicative_exponential_drift():
    """Exponential duration with a proportional error α²x² (Bouleau 2003, § VII.1.1 d), p. 140): a = α²x(2 − x)/2."""
    S = st.multiplicative("exponential", alpha=0.2)
    for x in (0.1, 1.0, 3.0):
        assert S.drift(at=x)[0] == pytest.approx(0.04 * x * (2 - x) / 2, rel=1e-14, abs=1e-17)
    assert S.bias(lambda x: x, at=1.0) == pytest.approx(0.02, rel=1e-14)


def test_check_drift():
    ou = st.ornstein_uhlenbeck(mean=1.0, std=2.0)
    good = ou.check_drift(lambda x: -(x - 1.0) / 2)
    assert isinstance(good, st.DriftCheck) and good.status == "agrees"
    assert good.l2 <= 1e-14
    bad = ou.check_drift(lambda x: -x / 2)          # misses the mean: b − a = −1/2 everywhere
    assert bad.status == "differs"
    assert bad.l2 == pytest.approx(0.5, rel=1e-12)
    assert bad.max_abs == pytest.approx(0.5, rel=1e-12)


def test_scaled_keeps_the_weight():
    ou = st.ornstein_uhlenbeck()
    S = ou.scaled(0.25)
    assert S.weights == (0.25,)
    assert S.diffusion(at=0.3)[0, 0] == 0.25
    assert S.drift(at=0.3)[0] == pytest.approx(0.25 * -0.15, rel=1e-15)
    assert S.scaled(2.0).weights == (0.5,)
    assert S.energy(lambda x: x).value == pytest.approx(0.125, rel=1e-14)


def test_at_outside_the_support_and_on_the_boundary():
    U = st.uniform(0.0, 1.0, gamma="no_boundary")
    for bad in (-0.1, 1.5, math.nan, math.inf):
        with pytest.raises(ec.InputError):
            U.gamma(lambda x: x, at=bad)
    for edge in (0.0, 1.0):
        U.gamma(lambda x: x, at=edge)
        U.local_bias(lambda x: x, at=edge)
        with pytest.raises(ec.InputError):
            U.bias(lambda x: x, at=edge)


def test_bias_cost_is_moderate():
    import time
    ou = st.ornstein_uhlenbeck()
    t = time.perf_counter()
    ou.bias(ec.sin, at=0.3)
    assert time.perf_counter() - t < 2.0


def test_report_fields():
    chk = st.ornstein_uhlenbeck().domain(lambda x: x ** 2)
    names = [a.name for a in chk.conditions]
    assert names == ["in_L2", "finite_energy", "bias_in_L2", "no_interior_singular_part", "flux_low", "flux_high"]
    for a in chk.conditions:
        assert a.status in st.STATUSES
    assert chk.evaluations > 0 and isinstance(chk.message, str)
    E = st.ornstein_uhlenbeck().energy(lambda x: x)
    for f in ("value", "error", "method", "evaluations", "status", "message"):
        assert hasattr(E, f)
    D = st.ornstein_uhlenbeck().check_drift(lambda x: -x / 2)
    for f in ("max_abs", "at_max", "l2", "relative", "error", "status", "evaluations", "message"):
        assert hasattr(D, f)
    assert st.STATUSES == ("by construction", "checked", "declared", "not established", "refuted")
