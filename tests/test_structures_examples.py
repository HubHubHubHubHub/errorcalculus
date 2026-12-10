"""Applied examples of the structures, with exact values: a reflecting end, the first of two failures, an exponential
waiting time, a call at its strike, a common calibration error, durations with proportional errors, an Euler scheme.
ℰ = ½E[Γ]; −ℰ(f, g) = H − B + J."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

INF = math.inf


def _identity(x):
    return x


# --- a reflecting end: U[0, 1], Γ[f] = f′², f = I: Γ[I] = 1, ℒI = 0 and the bias measure ½δ₀ − ½δ₁ -------------------------
@pytest.mark.parametrize("g, energy, boundary", [(lambda x: 1.0 + 0 * x, 0.0, 0.0), (lambda x: x, 0.5, 0.5),
                                                 (lambda x: 1 - x, -0.5, -0.5), (lambda x: x * x, 0.5, 0.5)])
def test_reflecting_end(g, energy, boundary):
    U = st.uniform(0.0, 1.0, gamma=1.0)
    c = U.check_generator(_identity, g)
    assert (c.energy.value, c.interior.value, c.boundary) == pytest.approx((energy, 0.0, boundary), abs=1e-14)
    assert c.status == "identity holds" and U.local_bias(_identity, at=0.3) == 0.0
    with pytest.raises(ec.BoundaryError):
        U.bias(_identity, at=0.3)


def test_function_with_a_zero_flux_at_the_ends():
    U = st.uniform(0.0, 1.0, gamma=1.0)

    def f(x):
        return x * x / 2 - x ** 3 / 3                           # f′ = x(1 − x)

    c = U.check_generator(f, f)                                # ½∫x²(1 − x)² = 1/60
    assert (c.energy.value, c.interior.value, c.boundary) == pytest.approx((1 / 60, -1 / 60, 0.0), abs=1e-15)
    assert U.bias(f, at=0.3) == pytest.approx(0.5 * (1 - 0.6), rel=1e-13)


# --- the first of two failures: X, Y ~ Exp(1), M = min, G = |X − Y| --------------------------------------------------------
def test_gap_of_two_failures():
    # G ~ Exp(1) with Γ[I] = 2: ℒI = −1 and the bias measure δ₀ − e^{−g}dg; against v = e^{−g}: ℰ = −½, H = −½, B = −1
    S = st.ErrorStructure.from_density(lambda g: ec.exp(-g), lambda g: 2.0 + 0 * g, support=(0.0, INF))
    c = S.check_generator(_identity, lambda g: ec.exp(-g))
    assert (c.energy.value, c.interior.value, c.boundary) == pytest.approx((-0.5, -0.5, -1.0), rel=1e-9)
    assert S.local_bias(_identity, at=0.7) == pytest.approx(-1.0, rel=1e-14)
    assert S.energy(_identity).value == pytest.approx(1.0, rel=1e-10)
    with pytest.raises(ec.BoundaryError):
        S.bias(_identity, at=0.7)


def test_first_failure_and_gap_are_correlated():
    # Γ of (M, G) is [[1, −1], [−1, 2]]: Γ[M + G] = Γ[max] = 1, and 3 without the covariance
    m = ec.Model(order=1)
    x, y = m.correlated([0.4, 1.1], cov=[[1.0, -1.0], [-1.0, 2.0]], names=["M", "G"])
    assert (x + y).std == pytest.approx(1.0, rel=1e-14)


def test_first_failure_with_proportional_errors():
    # α = λ = 1 at m = 3/2: the active component gives m − m²/2 = 3/8, the scalar structure Exp(2) gives m − m² = −3/4
    active = st.multiplicative("exponential", alpha=1.0)
    scalar = st.multiplicative("exponential", alpha=1.0, scale=0.5)
    assert active.bias(_identity, at=1.5) == pytest.approx(3 / 8, rel=1e-14)
    assert scalar.bias(_identity, at=1.5) == pytest.approx(-3 / 4, rel=1e-14)


# --- an exponential waiting time X = −log(1 − U)/r ----------------------------------------------------------------------------
def test_exponential_waiting_time():
    r, u = 2.0, 0.3
    S = st.uniform(0.0, 1.0, gamma="no_boundary")              # Γ[I] = u²(1 − u)²

    def f(t):
        return -ec.log(1 - t) / r

    assert S.gamma(f, at=u) == pytest.approx(u * u / r ** 2, rel=1e-13)                       # 0.0225
    # the logarithm at 1 is beyond the Gauss rule (f ∈ L² is then not established, and declared here): 0.0825
    assert S.bias(f, at=u, assume_in_domain=True) == pytest.approx((u - 1.5 * u * u) / r, rel=1e-12)
    assert S.energy(f).value == pytest.approx(1 / 24, rel=1e-9)
    X = S.image(f, inverse=lambda x: -ec.expm1(-r * x), support=(0.0, INF))
    x = -math.log(1 - u) / r
    assert X.density(at=x) == pytest.approx(r * math.exp(-r * x), rel=1e-12)
    assert float(X.diffusion(at=x)[0, 0]) == pytest.approx(0.0225, rel=1e-12)
    assert float(X.drift(at=x)[0]) == pytest.approx(0.0825, rel=1e-12)
    N = st.uniform(0.0, 1.0, gamma=1.0)                        # a constant error on U: ℰ[X] = ∞
    assert N.energy(f).status == "not established"
    with pytest.raises(ec.BoundaryError):
        N.bias(f, at=u)
    clock = st.multiplicative("exponential", alpha=0.1, scale=1 / r)
    assert clock.energy(_identity).value == pytest.approx(0.0025, rel=1e-12)
    assert clock.bias(_identity, at=0.5) == pytest.approx(0.0025, rel=1e-13)


# --- a call at its strike -----------------------------------------------------------------------------------------------------
def test_call_at_the_strike():
    S = st.lognormal(s0=100.0, sigma=0.2, r=0.02, t=1.0)

    def call(x):
        return x - 100.0 if x > 100.0 else 0.0 * x

    mass = 10 / math.sqrt(2 * math.pi)                         # ½ p(K) c(K) = 3.9894…
    c = S.check_generator(call, lambda x: 1.0 + 0 * x, kinks=(100.0,))
    assert c.singular == pytest.approx(mass, rel=1e-13) and c.interior.value == pytest.approx(-mass, rel=1e-9)
    assert c.energy.value == 0.0 and c.status == "identity holds"
    d = S.check_generator(call, _identity, kinks=(100.0,))
    assert d.singular == pytest.approx(100 * mass, rel=1e-13)
    assert d.interior.value == pytest.approx(-540.94425971332516, rel=1e-9)
    assert d.energy.value == pytest.approx(100 * math.exp(0.08) * (1 + math.erf(math.sqrt(2) / 5)), rel=1e-9)
    with pytest.raises(ec.BoundaryError):
        S.bias(call, at=110.0, kinks=(100.0,))


# --- a common calibration error, N finite: Yᵢ = Zᵢ + εᵢC, Ŷ = ΣεᵢYᵢ/S, εᵢ = i^{−q}, S = Σεᵢ² ------------------------------------
@pytest.mark.parametrize("q, n, w", [(0.0, 4, 1.0), (0.0, 4, 0.01), (0.0, 100, 0.01), (0.5, 100, 0.01), (1.0, 100, 1.0)])
def test_common_calibration(q, n, w):
    # Ŷ = C + ΣεᵢZᵢ/S: variance 1 + 1/S, Γ = 1 + w/S. For N → ∞ the error of the Zᵢ disappears if and only if S → ∞, that is
    # q ≤ ½ (q = ½ is the limit case, at the speed 1/log N)
    eps = [(i + 1) ** -q for i in range(n)]
    s = math.fsum(e * e for e in eps)
    O = st.ornstein_uhlenbeck()
    P = st.product(*([O] * (n + 1)), weights=[w] * n + [1.0])
    Y = P.image([[e / s for e in eps] + [1.0]])
    assert float(Y.diffusion(at=0.0)[0, 0]) == pytest.approx(1 + w / s, rel=1e-14)
    assert float(Y.drift(at=1.0)[0]) == pytest.approx(-0.5 * (1 + w / s) / (1 + 1 / s), rel=1e-14)


# --- two durations with proportional errors --------------------------------------------------------------------------------------
@pytest.mark.parametrize("f, gamma, bias, energy", [
    (lambda x, y: x, 9 / 400, 3 / 800, 1 / 100), (lambda x, y: x + y, 13 / 400, 3 / 160, 1 / 20),
    (lambda x, y: x * y, 9 / 320, 39 / 1600, 1 / 10), (lambda x, y: x / (x + y), 9 / 5120, -3 / 640, 1 / 1200)])
def test_two_durations(f, gamma, bias, energy):
    P = st.product(st.multiplicative("exponential", alpha=0.1), st.multiplicative("exponential", alpha=0.2))
    at = (1.5, 0.5)
    assert P.gamma(f, at=at) == pytest.approx(gamma, rel=1e-13)
    assert P.bias(f, at=at, assume_in_domain=True) == pytest.approx(bias, rel=1e-12)
    E = P.energy(f)                                            # x/(x + y) is not smooth at (0, 0): not established
    assert E.value == pytest.approx(energy, rel=1e-12 if E.status == "checked" else 1e-3)
    assert E.status == ("not established" if energy == 1 / 1200 else "checked")
    x, y = P.inputs(ec.Model(order=2), at=at)
    z = f(x, y)
    assert (z.std ** 2, z.bias) == pytest.approx((gamma, bias), rel=1e-12)


# --- the Euler scheme of an Ornstein–Uhlenbeck process, N Gaussian draws --------------------------------------------------------
@pytest.mark.parametrize("n, m_n, v_n, e2", [(4, 2401 / 4096, 734161 / 1048576, 1.4615773181614031),
                                             (100, 0.60577043649072822, 0.63462875014920563, 1.271271268550991)])
def test_euler_scheme(n, m_n, v_n, e2):
    h = 1.0 / n
    q = 1 - h / 2
    row = [math.sqrt(h) * q ** (n - 1 - k) for k in range(n)]
    X = st.product(*([st.ornstein_uhlenbeck()] * n)).image([row], shift=q ** n)
    assert float(X.diffusion(at=0.0)[0, 0]) == pytest.approx(v_n, rel=1e-13)
    assert X.bias(_identity, at=1.0) == pytest.approx(-(1 - m_n) / 2, rel=1e-13)
    assert X.energy(lambda y: y * y).value == pytest.approx(e2, rel=1e-12)


def test_draws_with_a_variable_error():
    # N(0, 1) with Γ[I] = 1 + ξ²: drift ξ(1 − ξ²)/2, no zero; with Γ[I] = ξ², an isolated zero of exponent 2
    S = st.ErrorStructure.from_density(lambda x: -x * x / 2, lambda x: 1 + x * x, support=(-INF, INF), log=True)
    assert float(S.drift(at=2.0)[0]) == pytest.approx(-3.0, rel=1e-13)
    assert S.energy(_identity).value == pytest.approx(1.0, rel=1e-10)
    r = st.hamza_report(lambda x: ec.exp(-x * x / 2), lambda x: x * x, support=(-INF, INF))
    assert r.points[0].right.exponent == pytest.approx(2.0, abs=1e-6)


# --- a density that jumps: the coordinate is not in the domain --------------------------------------------------------------------
def test_interface_is_refused():
    # density ¼ on the left and ¾ on the right of 0: −ℰ(I, v) has the mass (p₊ − p₋)/2 = ¼ at 0, which p′ = 0 does not show
    def p(x):
        return 0.75 + 0 * x if x > 0 else 0.25 + 0 * x

    with pytest.raises(st.StructureError, match="normalizable"):
        st.ErrorStructure.from_density(p, lambda x: 1.0 + 0 * x, support=(-1.0, 1.0))
    # the two halves and the tent of half-width h, by a form cut at the interface: ℰ(I, v_h) = −¼ for every h
    P = (st.Measure.density(lambda x: 0.25 + 0 * x, support=(-1, 0), breaks=[-1, -0.1, 0])
         + st.Measure.density(lambda x: 0.75 + 0 * x, support=(0, 1), breaks=[0, 0.1, 1]))
    F = st.FormEvaluation(P, lambda u, v, x: u.grad(x) * v.grad(x), core="C¹ up to the ends", quadrature=4)
    assert F.energy(_identity, lambda x: np.maximum(1 - abs(x) / 0.1, 0.0)).value == pytest.approx(-0.25, rel=1e-14)
