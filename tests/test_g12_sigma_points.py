"""G12: sigma points. |Â − A| and |Γ̂ − Γ| decrease as O(s) (slope in [0.9, 1.1] over s = 1e-2 … 1e-5, five reference
cases); for a quadratic F, Â − A = ½ s bᵀHb and Γ̂ − Γ = 2s ∇FᵀCHb + s² bᵀHCHb (exact if b = 0), against these closed
forms computed by sympy, at 1e-12."""

import numpy as np
import pytest
import sympy as sp

import errorcalculus as ec
from _reference_cases import CASES, setup

SCALES = [1e-2, 1e-3, 1e-4, 1e-5]


@pytest.mark.parametrize("i", range(5))
def test_g12_slope(i):
    assert len(CASES) == 5
    m, xs, f = setup(CASES[i])
    F = f(*xs)
    errA, errG = [], []
    for s in SCALES:
        r = ec.compare.sigma_points(f, list(xs), scale=s)
        assert r.n_evaluations == 7
        errA.append(abs(r.bias_estimate - F.bias))
        errG.append(abs(r.gamma_estimate - F.gamma))
    slopeA = np.polyfit(np.log10(SCALES), np.log10(errA), 1)[0]
    slopeG = np.polyfit(np.log10(SCALES), np.log10(errG), 1)[0]
    assert 0.9 <= slopeA <= 1.1, (slopeA, errA)
    assert 0.9 <= slopeG <= 1.1, (slopeG, errG)


def quadratic(seed, k, with_bias):
    """F = c + gᵀx + ½ xᵀHx on n = 3 correlated inputs (k sources), with its closed-form sigma-point errors."""
    rs = np.random.default_rng(seed)
    n = 3
    Hs = rs.normal(size=(n, n))
    H = Hs + Hs.T
    g = rs.normal(size=n)
    c = rs.normal()
    x = rs.uniform(-1, 1, n)
    L = rs.normal(scale=0.3, size=(n, k))
    C = L @ L.T
    b = rs.uniform(-0.5, 0.5, n) if with_bias else np.zeros(n)
    m = ec.Model(order=2)
    xs = m.correlated(x, cov=C, bias=b)

    def f(*X):
        out = c
        for i in range(n):
            out = out + g[i] * X[i]
            for j in range(n):
                out = out + 0.5 * H[i, j] * X[i] * X[j]
        return out

    # closed forms, by sympy (exact rationals from the floats)
    Hm = sp.Matrix(n, n, lambda i, j: sp.Rational(H[i, j]))
    Cm = sp.Matrix(n, n, lambda i, j: sp.Rational(C[i, j]))
    bm = sp.Matrix(n, 1, lambda i, j: sp.Rational(b[i]))
    xm = sp.Matrix(n, 1, lambda i, j: sp.Rational(x[i]))
    grad = sp.Matrix(n, 1, lambda i, j: sp.Rational(g[i])) + Hm * xm
    return m, xs, f, H, C, b, Hm, Cm, bm, grad


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("seed", range(3))
def test_g12_quadratic_closed_forms(seed, k, with_bias):
    m, xs, f, H, C, b, Hm, Cm, bm, grad = quadratic(seed, k, with_bias)
    F = f(*xs)
    for s in (0.1, 0.01):
        r = ec.compare.sigma_points(f, list(xs), scale=s)
        sr = sp.Rational(s)
        dA = float(sr / 2 * (bm.T * Hm * bm)[0, 0])
        dG = float(2 * sr * (grad.T * Cm * Hm * bm)[0, 0] + sr**2 * (bm.T * Hm * Cm * Hm * bm)[0, 0])
        # scale of the terms: the estimates are differences of F values divided by s
        Fscale = float(np.max(np.abs([f(*(x.value for x in xs))]))) + 1.0
        tolA = 1e-12 * (abs(F.bias) + abs(dA) + Fscale / s)
        tolG = 1e-12 * (F.gamma + abs(dG) + Fscale ** 2 / s)
        assert abs((r.bias_estimate - F.bias) - dA) <= tolA
        assert abs((r.gamma_estimate - F.gamma) - dG) <= tolG
        if not with_bias:
            assert abs(r.bias_estimate - F.bias) <= tolA and abs(r.gamma_estimate - F.gamma) <= tolG


def test_g12_no_source_and_first_order():
    m = ec.Model(order=2)
    x = m.input(2.0, std=0.0, bias=0.3)          # purely systematic error: no source
    r = ec.compare.sigma_points(lambda x: x * x, [x], scale=0.01)
    assert r.variance == 0.0 and r.n_evaluations == 2
    assert r.bias_estimate == pytest.approx(((2.0 + 0.003) ** 2 - 4.0) / 0.01, rel=1e-12)
    m1 = ec.Model(order=1)
    y = m1.input(2.0, std=0.1)
    r = ec.compare.sigma_points(lambda y: y * y, [y], scale=1.0)
    assert r.bias_estimate == pytest.approx(0.01, rel=1e-12, abs=0.0)   # curvature only: ½·2·0.01
    assert any("first-order" in note for note in r.notes)
