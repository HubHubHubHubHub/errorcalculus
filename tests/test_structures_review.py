"""Regression cases of the review of the structures module: domain decisions, numerical checks, kinks, scales, counters.

Each expected value is exact (closed form written next to it) or a named refusal."""

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim
from errorcalculus import structures as st

U = st.uniform(0.0, 1.0, gamma=1.0)
O = st.ornstein_uhlenbeck()


# --- domain decisions ---------------------------------------------------------------------------------------------
def test_a_declaration_does_not_override_a_refutation():
    """I on [0, 1] with Γ = u′²: the flux is 1 at both regular ends (refuted); declaring it in the domain is refused."""
    assert U.domain(lambda x: x).status == "refuted"
    with pytest.raises(st.BoundaryError):
        U.bias(lambda x: x, at=0.5, assume_in_domain=True)


@pytest.mark.parametrize("eps", [1e-200, 1e-100, 1e-20])
def test_a_function_outside_l2_is_never_checked_whatever_its_scale(eps):
    """ε e^{x²/4} ∉ L²(N(0, 1)) for every ε ≠ 0 (ε² e^{x²/2} p = ε²/√(2π) on ℝ)."""
    f = lambda x: eps * ec.exp(x * x / 4)
    chk = O.domain(f)
    assert chk.status != "checked"
    assert {a.name: a.status for a in chk.conditions}["in_L2"] != "checked"
    with pytest.raises(st.BoundaryError):
        O.bias(f, at=0.5)


def test_a_slowly_vanishing_flux_is_not_refuted():
    """Beta(a, 1), a = 1e-7, f = x^q, q = 1 − 2e-8: Q = a q x^{a+q−1}(1 − x) → 0 (a + q − 1 = 8e-8 > 0), and
    ℒf ∈ L² (a + 2q − 2 = 6e-8 > 0): f is in the domain; a numerical check may leave it undecided, never refuted."""
    S = st.jacobi(1e-7, 1.0)
    chk = S.domain(lambda x: x ** (1 - 2e-8))
    s = {a.name: a.status for a in chk.conditions}
    assert s["flux_low"] != "refuted" and s["no_interior_singular_part"] != "refuted"
    assert chk.status != "refuted"


def test_the_flux_of_sqrt_is_still_refuted():
    chk = st.jacobi(0.5, 1.0).domain(ec.sqrt)
    assert {a.name: a.status for a in chk.conditions}["flux_low"] == "refuted"


def test_an_undecided_membership_is_not_called_a_measure():
    """f = x^{7/4} − (7/8)x² on [0, 1], Γ = u′²: f′(0) = f′(1) = 0 and f″² ~ x^{−1/2} is integrable, so f is in the
    domain; the check may not conclude, but then the message does not say that the bias is a measure."""
    f = lambda x: x ** 1.75 - 0.875 * x * x
    chk = U.domain(f)
    assert chk.status != "refuted"
    if chk.status == "not established":
        with pytest.raises(st.BoundaryError) as e:
            U.bias(f, at=0.5)
        assert "measure" not in str(e.value)


# --- integrals and kinks ------------------------------------------------------------------------------------------
def test_the_tail_of_a_truncated_rule_is_not_checked():
    """ℰ[e^{10x} + |x|] = ½E[(10e^{10X} + sgn X)²] = 50e^{200} + 10e^{50} erf(10/√2) + ½ under N(0, 1)."""
    E = O.energy(lambda x: ec.exp(10 * x) + abs(x), kinks=(0.0,))
    exact = 50 * math.exp(200) + 10 * math.exp(50) * math.erf(10 / math.sqrt(2)) + 0.5
    assert E.status != "checked" or abs(E.value - exact) <= 1e-6 * exact


def test_close_kinks():
    """f = |x − ½| − |x − ½ − d|, g = x on [0, 1], Γ = u′², d = 1e-9: ℰ = d, H = B = 0, J = ½(2·½ − 2(½ + d)) = −d."""
    d = 1e-9
    c = U.check_generator(lambda x: abs(x - 0.5) - abs(x - 0.5 - d), lambda x: x, kinks=(0.5, 0.5 + d))
    assert c.energy.value == pytest.approx(d, rel=1e-6)
    assert c.singular == pytest.approx(-d, rel=1e-6)
    assert c.status == "identity holds"


def test_a_test_function_with_a_kink_at_the_kink():
    """f = g = |x| under N(0, 1): ℰ = ½, H = E[−(x/2) sgn(x)|x|] = −½, B = 0, J = ½ p(0)·2·g(0) = 0."""
    c = O.check_generator(abs, abs, kinks=(0.0,))
    assert c.energy.value == pytest.approx(0.5, rel=1e-12)
    assert c.interior.value == pytest.approx(-0.5, rel=1e-12)
    assert c.singular == 0.0 and c.status == "identity holds"


def test_kinks_under_an_exponential_law():
    """Exponential law, Γ[I] = 0.04x², f = |x − 1|, g = 1: ℰ = B = 0, J = ½ p(1) c(1)·2 = 0.04/e, H = −J."""
    S = st.multiplicative("exponential", alpha=0.2)
    c = S.check_generator(lambda x: abs(x - 1.0), lambda x: 1.0 + 0.0 * x, kinks=(1.0,))
    assert c.singular == pytest.approx(0.04 / math.e, rel=1e-12)
    assert c.interior.value == pytest.approx(-0.04 / math.e, rel=1e-9)
    assert c.status == "identity holds"


def test_the_boundary_part_takes_the_limit_of_the_flux():
    """Beta(½, 1), f = √x, g = 1: Q = (1 − x)/4, B = ½[Q]₀¹ = −1/8."""
    c = st.jacobi(0.5, 1.0).check_generator(ec.sqrt, lambda x: 1.0 + 0.0 * x)
    assert c.boundary == pytest.approx(-0.125, rel=1e-6)


# --- the semigroup with a mean ------------------------------------------------------------------------------------
def test_mehler_with_a_large_mean_and_a_small_time():
    """f(x) = x: P_τ f(x) = x + (1 − e^{−τ/2})(m − x) = 1 + 5e-21 (1e16 − 1)."""
    v = lim.ou_semigroup(lambda z: z, tau=1e-20, at=1.0, mean=1e16, std=1.0)
    assert v == pytest.approx(1.0 + 5e-21 * (1e16 - 1.0), rel=1e-10)


# --- non-finite values and scales ---------------------------------------------------------------------------------
@pytest.mark.parametrize("call", [
    lambda: st.multiplicative("exponential", alpha=1.0).diffusion(at=1e200),
    lambda: O.gamma(lambda x: 1e200 * x, at=0.0),
    lambda: O.log_density(at=1e200),
])
def test_non_finite_results_raise(call):
    with pytest.raises(ec.NonFiniteError):
        call()


def test_a_flux_is_finite_or_refused():
    """p c at 1e200 under the exponential law with Γ[I] = x²: e^{−1e200}·1e400, which is 0 in floating point."""
    try:
        v = st.multiplicative("exponential", alpha=1.0).flux(lambda x: x, at=1e200)[0]
    except ec.NonFiniteError:
        return
    assert v == 0.0


@pytest.mark.parametrize("call", [
    lambda: st.ornstein_uhlenbeck(std=1e-200), lambda: st.ornstein_uhlenbeck(std=1e200),
    lambda: O.scaled(1e200).scaled(1e200), lambda: O.scaled(1e-200).scaled(1e-200),
    lambda: st.uniform(-1e308, 1e308, gamma=1.0),
])
def test_scales_that_are_not_representable_are_refused(call):
    with pytest.raises(ec.InputError):
        call()


def test_small_jacobi_parameters():
    """Beta(a, a), a = 1e-20: ℰ[I] = a²/(2·2a(2a + 1)) ≈ a/4 = 2.5e-21. Almost all the mass is within 1e-20 of the
    ends, which a Gauss rule computed in floating point cannot resolve: the rule must not divide by zero, and a wrong
    value must not be "checked"."""
    E = st.jacobi(1e-20, 1e-20).energy(lambda x: x)
    assert E.status == "not established" or E.value == pytest.approx(2.5e-21, rel=1e-6)


# --- the null form ------------------------------------------------------------------------------------------------
def test_the_null_form():
    """Γ ≡ 0: A = 0 on all of L², P_τ = Id."""
    with pytest.warns(st.StructureWarning):
        Z = st.ornstein_uhlenbeck(gamma=0.0)
    assert Z.semigroup(lambda x: x * x, tau=1.0, at=2.0) == 4.0
    assert Z.bias(abs, at=0.0) == 0.0


# --- the finite end 0 of the log-normal law -----------------------------------------------------------------------
def test_lognormal_coefficients_at_zero():
    S = st.lognormal(s0=100.0, sigma=0.2, r=0.02, t=1.0)
    assert S.diffusion(at=0.0)[0, 0] == 0.0
    assert S.drift(at=0.0)[0] == 0.0
    assert S.density(at=0.0) == 0.0
    with pytest.raises(ec.InputError):
        S.bias(lambda y: y, at=0.0)


# --- arguments ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("call", [
    lambda: O.gamma(3, at=0.0),
    lambda: O.energy(lambda x: x, kinks=(0.0,), nodes="invalid"),
    lambda: O.semigroup(lambda X: X[0] * X[1], tau=1.0, at=[1.0, 2.0]),
])
def test_invalid_arguments(call):
    with pytest.raises(ec.InputError):
        call()


# --- counters -----------------------------------------------------------------------------------------------------
class Counted:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x):
        self.n += 1
        return self.f(x)


@pytest.mark.parametrize("S,f", [(O, lambda x: x), (U, lambda x: x), (st.jacobi(0.5, 1.0), ec.sqrt)])
def test_evaluations_count_the_calls(S, f):
    c = Counted(f)
    assert S.domain(c).evaluations == c.n
    c2 = Counted(f)
    assert S.energy(c2).evaluations == c2.n


@pytest.mark.parametrize("vectorised", [True, False])
def test_evaluations_of_check_drift(vectorised):
    def b(x):
        if not vectorised and np.ndim(x) > 0:
            raise TypeError("scalar only")
        return 0.0 * x
    c = Counted(b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert U.check_drift(c).evaluations == c.n
