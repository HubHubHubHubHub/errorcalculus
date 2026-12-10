"""Review of the laws with a density (0.3, second part): four values reported as checked that are not, and the tails
of the draws by inversion. Each expected value is exact (elementary integrals, given in the comments).

- A1: a C¹ layer above half a float of the end (the density doubled at the first interior float), Z = 1/a + a
  correction of order s^a, s = 2⁻⁵³: the normalisation is not established.
- A2: q = d^(a−1)(1 + e^(−d/ε)), ε = 2⁻⁵⁴, Z = 1/a + ε^a γ(a, 1/ε): the deviation from the power is visible at the
  first floats; the normalisation is not established.
- A3: a product keeps the check of a known moment of its factors (Jacobi(1e-20, 1e-20) scaled by 1e20: the rule does
  not integrate E[x(1 − x)]).
- A4: a small budget does not hide a rule that has lost its mass (N(0, 1) from its density, 4 intervals: the weights
  renormalised onto the single node 0); ℰ[x²] = ½ E[(2X)²] = 2.
- Tails of the draws: beyond the rule, the power of the distance is checked at three depths; a mixture of two powers
  refuses the draws, a pure power keeps them."""

import math

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st

A = 0.4
S53 = 2.0 ** -53


def _bump(x):
    return (1 - x) ** (A - 1) * (1 + np.maximum(1 - 4 * ((1 - x) / S53 - 1) ** 2, 0) ** 2)


def _layer(x):
    return (1 - x) ** (A - 1) * (1 + ec.exp(-(1 - x) / 2.0 ** -54))


def _power(x):
    return (1 - x) ** (A - 1)


def _c(x):
    return (1 - x) ** 2


def test_a1_layer_above_half_float_not_checked():
    # the layer is written with np.maximum (no derivative by the engine): the law alone, as from_density builds it
    from errorcalculus import _densities
    with pytest.raises(ec.InputError, match="power of the distance"):
        _densities.build(_bump, (0.0, 1.0), False, None, None, True, ec.InputError)


def test_a2_deviation_at_first_floats_not_checked():
    with pytest.raises(ec.StructureError, match="power of the distance"):
        st.ErrorStructure.from_density(_layer, _c, support=(0.0, 1.0))


def test_a1_a2_witnesses_stay_checked():
    P = st.ErrorStructure.from_density(_power, _c, support=(0.0, 1.0))
    assert P.assumptions["normalized"].status == "checked"
    assert P.density(at=0.5) == pytest.approx(A * 0.5 ** (A - 1), rel=1e-10)
    U = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: x * (1 - x), support=(0.0, 1.0))
    assert U.assumptions["normalized"].status == "checked"


def test_a3_product_keeps_the_moment_check_of_its_factors():
    J = st.jacobi(1e-20, 1e-20).scaled(1e20)
    O = st.ornstein_uhlenbeck()
    assert J.energy(lambda x: x, nodes=32).status == "not established"
    E = st.product(J, O).energy(lambda x, y: x, nodes=32)
    assert E.status == "not established"
    assert "moment" in E.message


def test_a3_product_of_regular_factors_unchanged():
    E = st.product(st.jacobi(2.0, 3.0), st.ornstein_uhlenbeck()).energy(lambda x, y: x + y)
    # ½ E[x(1 − x)] + ½ = ½ · (2·3)/(5·6) + ½ = 0.6
    assert E.status == "checked"
    assert E.value == pytest.approx(0.6, rel=1e-12)


def _normal():
    return st.ErrorStructure.from_density(lambda x: ec.exp(-x * x / 2), lambda x: 1 + 0 * x,
                                          support=(-math.inf, math.inf))


@pytest.mark.parametrize("budget,same", [(6, False), (12, True)])
def test_a4_small_budget_does_not_hide_a_lost_mass(budget, same):
    N = _normal()
    f = lambda x: x * x  # noqa: E731
    E = N.energy(f, f if same else None, budget=budget)
    assert E.status == "not established"
    assert "mass" in E.message


def test_a4_default_rule_unchanged():
    E = _normal().energy(lambda x: x * x)
    assert E.status == "checked"
    assert E.value == pytest.approx(2.0, rel=1e-12)


def test_a4_product_with_a_density_factor_small_budget():
    P = st.product(_normal(), st.ornstein_uhlenbeck())
    E = P.energy(lambda x, y: x * x, budget=24)
    assert E.status == "not established"


def _log_mixture(x):
    # log of ½ a x^(a−1) + ½ b x^(b−1), a = 0.05, b = 0.055 (CDF ½ x^a + ½ x^b: normalised), written without overflow
    a, b = 0.05, 0.055
    return math.log(0.5 * a) + (a - 1) * ec.log(x) + ec.log(1 + (b / a) * x ** (b - a))


def test_tail_mixture_of_powers_refuses_the_draws():
    S = st.ErrorStructure.from_density(_log_mixture, lambda x: x * x, support=(0.0, 1.0), log=True,
                                       normalize=False)
    with pytest.raises(ec.NonFiniteError, match="power"):
        S.sample(100, seed=1)


def test_tail_beyond_every_draw_is_not_checked():
    # −log x on (0, 1): beyond the rule the mass is about 1e-136, which no u (a multiple of 2⁻⁵³) reaches; the
    # logarithmic factor there does not refuse the draws. P(X ≤ ½) = ½(1 + log 2)
    from errorcalculus import limits as lim
    L = lim.Law.from_density(lambda x: -ec.log(x), support=(0.0, 1.0))
    z = L.sample(4000, rng=5)
    p = 0.5 * (1 + math.log(2.0))
    assert abs(np.mean(z <= 0.5) - p) < 4 * math.sqrt(p * (1 - p) / z.size)


def test_tail_pure_power_keeps_the_draws():
    a = 0.05
    S = st.ErrorStructure.from_density(lambda x: math.log(a) + (a - 1) * ec.log(x), lambda x: x * x,
                                       support=(0.0, 1.0), log=True, normalize=False)
    z = S.sample(4000, seed=3)[0]
    assert np.all((z > 0) & (z < 1))
    # P(X ≤ 1/2) = 2^(−a)
    assert abs(np.mean(z <= 0.5) - 0.5 ** a) < 4 * math.sqrt(0.5 ** a * (1 - 0.5 ** a) / z.size)
