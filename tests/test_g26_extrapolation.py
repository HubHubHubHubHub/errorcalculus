"""G26: the extrapolated limit lies within 10 error indicators of the target, and the indicator is small on regular
symmetric cases (at most 1e-5, relative to the target or to 1), at the default scales. Oracle: sympy."""

import math
import warnings

import numpy as np
import pytest
import sympy as sp

from errorcalculus import limits as lim
from errorcalculus.limits import _extrapolation_weights

y = sp.symbols("y", real=True)
CASES = [
    (sp.exp(y), np.exp, 0.3),
    (sp.sin(y), np.sin, 1.1),
    (sp.atan(y), np.arctan, -0.4),
    (sp.log(y), np.log, 3.0),
    (sp.sqrt(1 + y**2), lambda t: np.sqrt(1.0 + t * t), 0.7),
    (y**3 - 2 * y, lambda t: t**3 - 2.0 * t, 0.9),
]
GERMS = {
    "normal": (lambda: lim.additive(std=1.0), True),
    "uniform": (lambda: lim.additive(std=1.0, noise=lim.Law.uniform()), True),
    "signs": (lambda: lim.additive(std=1.0, noise=lim.Law.signs()), True),
    "mehler": (lambda: lim.mehler(), True),
    "mehler, time gauge": (lambda: lim.mehler(gauge="time"), True),
    "exponential": (lambda: lim.additive(std=1.0, noise=lim.Law.exponential()), False),
}


def target(expr, x0, germ):
    d1 = float(sp.diff(expr, y).subs(y, x0).evalf(30))
    d2 = float(sp.diff(expr, y, 2).subs(y, x0).evalf(30))
    if germ.startswith("mehler"):
        return d1 * d1, 0.5 * (d2 - x0 * d1)
    return d1 * d1, 0.5 * d2


@pytest.mark.parametrize("germ_name", list(GERMS))
@pytest.mark.parametrize("case", range(len(CASES)))
def test_extrapolated_limit_within_its_indicator(germ_name, case):
    expr, f, x0 = CASES[case]
    make, symmetric = GERMS[germ_name]
    G, A = target(expr, x0, germ_name)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        r = lim.emergence(f, make(), at=x0)
    assert r.gamma_extrapolated == r.gamma and r.bias_extrapolated == r.bias
    assert abs(r.gamma - G) <= 10.0 * r.gamma_error, (germ_name, case, r.gamma - G, r.gamma_error)
    assert abs(r.bias - A) <= 10.0 * r.bias_error, (germ_name, case, r.bias - A, r.bias_error)
    if symmetric:
        assert r.gamma_error <= 1e-5 * max(1.0, abs(G)), (germ_name, case, r.gamma_error)
        assert r.bias_error <= 1e-5 * max(1.0, abs(A)), (germ_name, case, r.bias_error)
    # the extrapolation improves on the finest scale (regular F)
    assert abs(r.gamma - G) <= abs(r.gamma_finest - G) + 4.0 * r.gamma_error


@pytest.mark.parametrize("expansion", ["scale", "sqrt"])
def test_extrapolation_weights(expansion):
    """Σ wᵢ = 1 and Σ wᵢ sᵢ^{p_j} = 0, p_j = j (powers of s) or j/2 (powers of √s), j = 1 … m − 1."""
    s = 1e-2 / 4.0 ** np.arange(5)
    w = _extrapolation_weights(s, expansion)
    assert math.fsum(w) == pytest.approx(1.0, abs=1e-12)
    step = 1.0 if expansion == "scale" else 0.5
    for j in range(1, s.size):
        p = step * j
        assert abs(math.fsum(w * s**p)) <= 1e-12 * math.fsum(np.abs(w) * s**p)


def test_extrapolation_is_exact_on_a_polynomial_in_the_scale():
    """A germ whose quotients are exactly polynomial in s of degree m − 1: the extrapolation recovers the limit."""
    germ = lim.Germ(lambda x, s: x + s + s * s, noise=None, expansion="scale")
    r = lim.emergence(lambda t: t, germ, at=0.5, scales=[0.4, 0.2, 0.1, 0.05])   # Δ²/s = s + 2s² + s³
    assert r.bias == pytest.approx(1.0, abs=1e-14)
    assert r.gamma == pytest.approx(0.0, abs=1e-14)


def test_without_declared_expansion_the_limit_is_the_finest_value():
    """A hand-written germ declares no expansion: no extrapolation, the finest value, and a second sequence of
    scales (× 0.618) that agrees for a smooth F."""
    germ = lim.Germ(lambda x, z, s: x + math.sqrt(s) * z, noise=lim.Law.normal(), name="hand-written")
    assert germ.expansion is None
    r = lim.emergence(np.exp, germ, at=0.3)
    assert r.gamma_extrapolated is None and r.bias_extrapolated is None
    assert r.gamma == r.gamma_finest == r.results[-1].second_moment_rate
    assert r.bias == r.bias_finest == r.results[-1].bias_rate
    assert abs(r.gamma - math.exp(0.6)) <= 10.0 * r.gamma_error
    assert abs(r.bias - 0.5 * math.exp(0.3)) <= 10.0 * r.bias_error
    # one evaluation at x, 4 × 20 nodes, 10 at half the nodes, and the second sequence: 4 × 20
    assert r.n_evaluations == 1 + 80 + 10 + 20      # the second sequence is read at its smallest scale only
    assert any("second sequence" in n for n in r.notes)


def test_two_sequences_disagree_for_a_graduation():
    """A graduation of step a = √(12 s) at x = 1/3: on the first sequence of scales the second moment (Γ) is constant
    (a false limit; A diverges), the second sequence (× 0.618) disagrees: LimitWarning."""
    germ = lim.Germ(lambda x, s: np.sqrt(12 * s) * np.round(x / np.sqrt(12 * s)), noise=None)
    scales = (0.4 / 2.0 ** np.arange(1, 5)) ** 2 / 12
    with pytest.warns(lim.LimitWarning, match="two sequences of scales disagree"):
        lim.emergence(lambda t: t, germ, at=1 / 3, scales=scales)
