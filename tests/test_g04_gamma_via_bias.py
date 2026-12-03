"""G4: Γ by the bias, gamma_via_bias(f, g) == gamma(f, g), on random compositions (tolerance 1e-12, scale of the
terms A[fg], f A[g], g A[f])."""

import random

import pytest

import errorcalculus as ec
from _helpers import SYMBOLS3, random_setup, random_tree


@pytest.mark.parametrize("k", range(100))
def test_g04(k):
    rng = random.Random(30_000 + k)
    tf = random_tree(rng, SYMBOLS3, rng.randint(2, 5))
    tg = random_tree(rng, SYMBOLS3, rng.randint(2, 5))
    _, xs, *_ = random_setup(k)
    f, g = tf.fun(xs), tg.fun(xs)
    if not isinstance(f, ec.Quantity) or not isinstance(g, ec.Quantity):
        return
    via = ec.gamma_via_bias(f, g)
    direct = ec.gamma(f, g)
    p = f * g
    scale = abs(p.bias) + abs(f.value * g.bias) + abs(g.value * f.bias) + abs(direct)
    assert abs(via - direct) <= 1e-12 * scale
    via1 = ec.gamma_via_bias(f)
    scale1 = abs((f * f).bias) + 2 * abs(f.value * f.bias) + f.gamma
    assert abs(via1 - f.gamma) <= 1e-12 * scale1


def test_g04_numbers_and_first_order():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1)
    assert ec.gamma_via_bias(x, 3.0) == 0.0
    assert ec.gamma_via_bias(2.0, 3.0) == 0.0
    m1 = ec.Model(order=1)
    y = m1.input(1.0, std=0.1)
    with pytest.raises(ec.FirstOrderError):
        ec.gamma_via_bias(y, y)
