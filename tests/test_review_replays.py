"""Counterexamples from earlier reviews, replayed: each expected value is written in closed form or is a named refusal."""
import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding as rnd
from errorcalculus import limits as lim
from errorcalculus import structures as st


def _ks(u):
    u = np.sort(np.ravel(u))
    n = len(u)
    return float(np.max(np.abs(u - (np.arange(1, n + 1) - 0.5) / n)))


def test_image_with_overlapping_coordinates_drift():
    sp = pytest.importorskip("sympy")
    from errorcalculus import symbolic as s
    x, y, z = sp.symbols("x y z", real=True)
    S = s.structure_from_density(1, [[1 + x**2, 0], [0, 1]], (x, y), support=((0, 1), (0, 1)))
    image = S.image((2 * x, 3 * y), inverse=(y / 2, z / 3), coords=(y, z))
    # Y1 = 2x: L(2x) = 2 L x = 2 a1 = 2 * (1/2) c11'(x) = 2x = Y1
    assert sp.simplify(image.drift[0] - y) == 0
    assert image.local_bias(y).evaluate(y=1, z=1) == 1.0


def test_bias_of_the_identity_where_gamma_vanishes_at_the_nodes():
    e = 1e-5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = st.ErrorStructure.from_density(lambda x: ec.exp(-x * x / 2), lambda x: ec.exp(-((x - .25) / e) ** 2),
                                           support=(-math.inf, math.inf))
        b = S.bias(lambda x: x, at=.250005)
    # a = (c' + c p'/p)/2 with c = exp(-u^2), c' = -2u c/e, p'/p = -x, u = (x - 1/4)/e close to 1/2 (x - 1/4 is exact)
    x0 = .250005
    u = (x0 - .25) / e
    expected = 0.5 * math.exp(-u * u) * (-2 * u / e - x0)
    assert b == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert b == S.local_bias(lambda x: x, at=.250005)


def test_narrow_truncated_normal_refused_by_name():
    s = 1e-4
    Z = s * math.sqrt(2 * math.pi) * math.erf(.5 / (s * math.sqrt(2)))
    L = lim.Law.from_density(lambda x: np.exp(-.5 * ((x - .5) / s) ** 2) / Z, support=(0., 1.), normalize=False)
    with pytest.raises(ec.NonFiniteError):
        L.sample(20000, rng=741)


def test_narrow_truncated_laplace_draws_follow_the_law():
    s = 1e-4
    M = 2 * s * (1 - math.exp(-.5 / s))
    L = lim.Law.from_density(lambda x: np.exp(-np.abs(x - .5) / s) / M, support=(0., 1.), normalize=False)
    z = np.ravel(L.sample(20000, rng=741))
    F = np.where(z < .5, .5 * np.exp((z - .5) / s), 1 - .5 * np.exp(-(z - .5) / s))
    assert _ks(F) < 0.02


def test_mass_within_half_a_float_of_a_negative_end_refused():
    w, e = 2.0 ** 40, -2.0 ** 55
    h = e + w
    L = lim.Law.from_density(lambda x: .05 * ((h - x) / w) ** -.95 / w, support=(e, h), normalize=False)
    with pytest.raises(ec.NonFiniteError):
        L.sample(10, rng=741)


def test_logarithmic_factor_in_the_tail_refused_by_name():
    a = 0.055
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ec.NonFiniteError):
            S = st.ErrorStructure.from_density(lambda x: a * a * x ** (a - 1) * (-ec.log(x)), lambda x: x * x,
                                               support=(0.0, 1.0), normalize=False)
            S.sample(100, seed=1)


def test_nan_in_traced_minimum_and_fmax():
    t = rnd.trace(lambda x: np.minimum(x, np.nan), rnd.inputs([1.0]), 1)
    assert t is None or math.isnan(t[0].v)           # np.minimum(1.0, nan) is nan
    t = rnd.trace(lambda x: np.fmax(x, np.nan), rnd.inputs([1.0]), 1)
    assert t is None or t[0].v == 1.0                # np.fmax(1.0, nan) is 1.0


def _status(d, name):
    return {c.name: c.status for c in d.conditions}[name]


def test_cauchy_identity_is_not_in_l2():
    S = st.ErrorStructure.from_density(lambda x: 1 / (math.pi * (1 + x * x)), lambda x: 1.0 + 0 * x,
                                       support=(-math.inf, math.inf))
    d = S.domain(lambda x: x)
    assert d.status != "checked" and _status(d, "in_L2") != "checked"
    with pytest.raises(ec.BoundaryError):
        S.bias(lambda x: x, at=0.5)


def test_bias_outside_l2_is_not_certified():
    S = st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: 1.0 + 0 * x, support=(0.0, 1.0))
    f = lambda x: x - x * x / 2  # noqa: E731   Lf = 1/(2x) - 1, not in L2(2x dx)
    d = S.domain(f)
    assert d.status != "checked" and _status(d, "bias_in_L2") != "checked"
    with pytest.raises(ec.BoundaryError):
        S.bias(f, at=0.5)
    assert S.energy(f).value == pytest.approx(1 / 12, rel=1e-12)   # (1/2) int 2x (1 - x)^2 dx


def test_kink_where_gamma_vanishes_is_in_the_domain():
    S = st.ErrorStructure.from_density(lambda x: 0.5 + 0 * x, lambda x: x * x * (1 - x * x) ** 2, support=(-1.0, 1.0))
    assert S.domain(abs, kinks=(0.0,)).status != "refuted"
    assert S.domain(abs).status != "refuted"


def test_bias_operator_apply_is_local_bias_refuses_outside_the_domain():
    J = st.jacobi(1.0, 1.0)
    # the local expression a f' + c f''/2 = (1 - 2x)/2 (-1/x^2) + x(1 - x)/x^3 at 1/2: 0 + 2
    assert float(np.ravel(J.bias_operator().apply(lambda x: 1 / x, at=np.array([0.5])))[0]) == pytest.approx(2.0)
    with pytest.raises(ec.BoundaryError):
        J.bias(lambda x: 1 / x, at=0.5)


def test_image_with_a_determinant_beyond_the_float_range():
    P = st.product(st.ornstein_uhlenbeck(std=1e-150), st.ornstein_uhlenbeck(std=1e-150))
    S = P.image(lambda x, y: (1e170 * x, 1e170 * y), inverse=lambda u, v: (u / 1e170, v / 1e170),
                support=((-math.inf, math.inf),) * 2)
    C = np.asarray(S.diffusion(at=(1e20, 2e20)))
    assert C[0, 1] == 0.0 and C[1, 0] == 0.0
    assert C[0, 0] == pytest.approx(1e40, rel=1e-14) and C[1, 1] == pytest.approx(1e40, rel=1e-14)


def test_arcsine_draws_at_a_tiny_unit():
    L = 2.0 ** -990
    logp = lambda x: -.5 * np.log(x / L) - .5 * np.log1p(-x / L) - math.log(math.pi * L)  # noqa: E731
    z = np.ravel(lim.Law.from_density(logp, support=(0., L), log=True, normalize=False).sample(2000, rng=741))
    assert _ks((2 / math.pi) * np.arcsin(np.sqrt(z / L))) < 0.05
