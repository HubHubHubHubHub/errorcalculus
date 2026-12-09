"""G45: ErrorStructure.from_drift in dimension 1 — a structure from Γ[I] = c and A[I] = a (Bouleau 2003, § V.1.3,
lemma p. 72–73), under the corrected conditions: with f = exp(∫₀ˣ 2a/c), ∫(1 + x²) f/c < ∞ (normalisation and
I ∈ L²), ∫ f < ∞ (energy of I) and ∫ a² f/c < ∞ (a ∈ L²(P)). The lemma as printed omits the last one: with
c = e^{x²}, a = −x e^{x²} its hypotheses hold and a ∉ L²(P).

Exact values: (c, a) = (1 + x², −x): f = 1/(1 + x²), p = (1 + x²)⁻²/(π/2); the three integrals are π, π, π/2."""

import math
import warnings

import pytest

import errorcalculus as ec
from errorcalculus import structures as st

INF = math.inf


def c_cauchy(x):
    return 1.0 + x * x


def a_cauchy(x):
    return -x


S = st.ErrorStructure.from_drift(c_cauchy, a_cauchy)


def test_admissible_structure():
    for x in (-3.0, -0.2, 0.5, 4.0):
        assert S.drift(at=x)[0] == -x                                   # the drift given, exactly
    assert S.density(at=0.5) == pytest.approx(32 / (25 * math.pi), rel=1e-10)
    assert S.density(at=-3.0) == pytest.approx(1 / (50 * math.pi), rel=1e-10)
    a = S.assumptions
    for k in ("normalizable", "identity_energy_finite", "drift_in_L2"):
        assert a[k].status == "checked", k
    assert a["coordinates_in_domain"].status == "checked"
    # f = x/√(1 + x²) (bounded): Af = −5x/(2(1 + x²)^{3/2}), −2/√5 at ½ and 3√10/40 at −3; E[(Af)²] = 125/256
    f = lambda x: x / ec.sqrt(1.0 + x * x)
    assert S.bias(f, at=0.5) == pytest.approx(-0.89442719099991587856, rel=1e-12)
    assert S.bias(f, at=-3.0) == pytest.approx(0.23717082451262844990, rel=1e-12)
    # x³ is not in L²(P) (E[x⁶] = ∞ for p ∝ (1 + x²)⁻²): the domain check must not accept it
    assert S.domain(lambda x: x ** 3).status != "checked"


def test_ornstein_uhlenbeck_by_its_drift():
    """(c, a) = (1, −x/2): N(0, 1), p(0.3) = e^{−0.045}/√(2π)."""
    O = st.ErrorStructure.from_drift(lambda x: 1.0 + 0 * x, lambda x: -x / 2)
    assert O.density(at=0.3) == pytest.approx(0.381387815460524085608, rel=1e-10)
    assert O.bias(lambda x: x * x, at=0.5) == pytest.approx(0.75, rel=1e-12)


def test_the_printed_lemma_is_not_enough():
    """c = e^{x²}, a = −x e^{x²}: f = e^{−x²}, normalisable (∫ f/c = √(π/2)), but a² f/c = x² is not integrable:
    a ∉ L²(P), I is not in the domain; the structure is built with a warning and A[I] is refused, the condition
    named."""
    with pytest.warns(st.StructureWarning, match="drift_in_L2"):
        T = st.ErrorStructure.from_drift(lambda x: ec.exp(x * x), lambda x: -x * ec.exp(x * x))
    assert T.assumptions["drift_in_L2"].status == "not established"
    assert T.assumptions["normalizable"].status == "checked"
    with pytest.raises(st.BoundaryError):
        T.bias(lambda x: x, at=0.3)
    m = ec.Model(order=2)
    with pytest.raises(st.BoundaryError):
        T.inputs(m, at=0.3)
    assert T.gamma(lambda x: x, at=0.3) == pytest.approx(math.exp(0.09), rel=1e-14)   # Γ stays usable


def test_oscillating_counterexample_is_refused():
    """c = 1, f = e^{−x²}(2 + sin e^{x²}), a = ½ f′/f: a ∉ L²(P). Refused, at construction (the potential is not
    resolved, the law is not established) or at A[I], with the condition named."""
    def a(x):
        e = ec.exp(x * x)
        return 0.5 * (-2 * x + ec.cos(e) * 2 * x * e / (2 + ec.sin(e)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", st.StructureWarning)
            T = st.ErrorStructure.from_drift(lambda x: 1.0 + 0 * x, a)
    except st.StructureError as exc:
        assert "normalizable" in str(exc) or "potential" in str(exc)
        return
    with pytest.raises(st.BoundaryError):
        T.bias(lambda x: x, at=0.3)


def test_not_normalisable_is_refused():
    """c = σ²x², a = μx on ]0, ∞[: f = x^{2μ/σ²}, f/c ∝ x^{2μ/σ² − 2}: never integrable on ]0, ∞[."""
    with pytest.raises(st.StructureError, match="normalizable"):
        st.ErrorStructure.from_drift(lambda x: 0.04 * x * x, lambda x: 0.05 * x, support=(0.0, INF))


def test_bounded_support_by_drift():
    """Jacobi(2, 3) by its drift: c = x(1 − x), a = ½(2 − 5x) on ]0, 1[: f/c = x(1 − x)², Beta(2, 3)."""
    J = st.ErrorStructure.from_drift(lambda x: x * (1.0 - x), lambda x: 0.5 * (2.0 - 5.0 * x), support=(0.0, 1.0))
    ref = st.jacobi(2.0, 3.0)
    for x in (0.1, 0.5, 0.9):
        assert J.density(at=x) == pytest.approx(ref.density(at=x), rel=1e-10)
    assert J.assumptions["coordinates_in_domain"].status == "checked"


def test_arguments():
    with pytest.raises(ec.InputError):
        st.ErrorStructure.from_drift("c", a_cauchy)
    with pytest.raises(st.StructureError):
        st.ErrorStructure.from_drift(lambda x: -1.0 + 0 * x, a_cauchy)     # c < 0
