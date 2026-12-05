"""G17/G18, ``linalg.det`` at extreme scales: when an intermediate result of the formulas of the derivatives (an entry of
the inverse of the equilibrated matrix, a scaled sharp or bias, a product of a trace, the curvature) is not a normal
number, the outputs concerned are computed exactly from the integer adjugate and rounded once; elsewhere the results
of earlier versions are kept, bit for bit.

Every case has a normal exact result. The oracles are closed forms (exact rationals)."""

from fractions import Fraction as F

import numpy as np
import pytest

import errorcalculus as ec

REL = 1e-13

_C550 = float.fromhex("0x1.0000000000001p+550")     # (1 + 2^-52) 2^550
_V550 = float.fromhex("0x1.ffffffffffffep+549")     # (1 − 2^-52) 2^550


def _check(q, std, bias=None):
    assert q.std == pytest.approx(std, rel=REL, abs=0.0)
    if bias is not None:
        assert q.bias == pytest.approx(bias, rel=REL, abs=0.0)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("value,sigma", [(2.0**1000, 1.1 * 2.0**-70), (2.0**1000, 2.0**-1000),
                                         (2.0**-1000, 1.1 * 2.0**-1010), (-(2.0**900), 3.0 * 2.0**-200)])
def test_det_one_by_one_is_the_entry(value, sigma, order):
    m = ec.Model(order=order)
    x = m.input(value, std=sigma, bias=sigma if order == 2 else None)
    q = ec.linalg.det([[x]])
    assert q.value == value
    assert q.std == sigma
    if order == 2:
        assert q.bias == sigma


@pytest.mark.parametrize("diagonal", [True, False])
@pytest.mark.parametrize("exponent", [500, -500])
def test_det_curvature_keeps_its_digits(diagonal, exponent):
    """det(diag(t + x, t + x)) has bias σ², det([[t, x], [x, t]]) has bias −σ² (x = 0 ± σ)."""
    m = ec.Model(order=2, bias_breakdown=True)
    t, sigma = 2.0**exponent, 2.0 ** (-exponent // 5)
    x = m.input(0.0, std=sigma, bias=0.0, name="x")
    a = [[t + x, 0], [0, t + x]] if diagonal else [[t, x], [x, t]]
    q = ec.linalg.det(a)
    exact = (1 if diagonal else -1) * float(F(sigma) ** 2)
    assert q.value == t * t
    assert q.bias == pytest.approx(exact, rel=1e-14, abs=0.0)
    parts = ec.contributions(q, kind="bias", by="source")
    assert sum(parts.values()) == pytest.approx(exact, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("order", [1, 2])
def test_det_bias_of_the_matrix_far_below_its_entries(order):
    """det(diag(2^1000 ± σ with bias β, 3)) = 3·(2^1000 ± σ): the bias A[a] (2^-80) is 2^-1080 times the entry."""
    m = ec.Model(order=order)
    sigma, beta = 1.1 * 2.0**-70, 1.3 * 2.0**-80
    x = m.input(2.0**1000, std=sigma, bias=beta if order == 2 else None)
    q = ec.linalg.det([[x, 0.0], [0.0, 3.0]])
    _check(q, 3 * sigma, 3 * beta if order == 2 else None)


@pytest.mark.parametrize("bb", [False, True])
def test_det_slice_with_two_scales(bb):
    """det [[1 + t, 2^600 t], [2^-600 t, 1]] = 1 + t − t² at t = 0 ± 1: value 1, std 1, bias −1."""
    m = ec.Model(order=2, bias_breakdown=bb)
    t = m.input(0.0, std=1.0, name="t")
    q = ec.linalg.det([[1 + t, 2.0**600 * t], [2.0**-600 * t, 1.0]])
    assert (q.value, q.std, q.bias) == (1.0, 1.0, -1.0)
    if bb:
        assert ec.contributions(q, kind="bias", by="source") == {"t": -1.0}


def test_det_slice_with_two_scales_paired_hessian():
    g, H = ec.sensitivities(lambda t: ec.linalg.det([[1 + t, 2.0**600 * t], [2.0**-600 * t, 1.0]]), at=[0.0],
                            hessian=True)
    assert g[0] == 1.0
    assert H[0, 0] == -2.0


@pytest.mark.parametrize("bb", [False, True])
def test_det_slice_too_wide_for_one_scaling(bb):
    """det [[1 + 2^600 t, 0], [0, 1 + 2^-700 t]] = 1 + (2^600 + 2^-700) t + 2^-100 t², t = 0 ± 1: the sharp of the
    matrix spans 2^1300, so that no power of 2 keeps both entries and their squares in range (tr² and tr(PP) overflow
    in the plain formula, and cancel exactly); bias 2^-100."""
    m = ec.Model(order=2, bias_breakdown=bb)
    t = m.input(0.0, std=1.0, name="t")
    q = ec.linalg.det([[1 + 2.0**600 * t, 0.0], [0.0, 1 + 2.0**-700 * t]])
    assert (q.value, q.std, q.bias) == (1.0, 2.0**600, 2.0**-100)
    if bb:
        assert ec.contributions(q, kind="bias", by="source") == {"t": 2.0**-100}


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize("bb", [False, True])
def test_det_curvature_of_a_slice_out_of_range(n, bb):
    """det diag(1 + 2^600 t, 1 + 2^400 t, 1, …) at t = 0 ± 1: A = 2^1000, from ½(tr² − tr(PP)), whose terms cancel."""
    m = ec.Model(order=2, bias_breakdown=bb)
    t = m.input(0.0, std=1.0, bias=0.0, name="t")
    A = [[1.0 + (2.0**600 if i == 0 else 2.0**400 if i == 1 else 0.0) * t if i == j else 0.0 for j in range(n)]
         for i in range(n)]
    q = ec.linalg.det(A)
    assert q.bias == pytest.approx(2.0**1000, rel=REL, abs=0.0)
    if bb:
        assert ec.contributions(q, kind="bias", by="source")["t"] == pytest.approx(2.0**1000, rel=REL, abs=0.0)


def test_det_curvature_of_a_slice_out_of_range_paired_hessian():
    def f(t):
        return ec.linalg.det([[1 + 2.0**600 * t, 0.0, 0.0], [0.0, 1 + 2.0**400 * t, 0.0], [0.0, 0.0, 1.0]])

    g, H = ec.sensitivities(f, at=[0.0], hessian=True)
    assert H[0, 0] == pytest.approx(2.0**1001, rel=REL, abs=0.0)


def test_det_trace_product_below_the_range():
    """det [[2^500, 2^-100], [z, 2^500]] = 2^1000 − 2^-100 z: the products (S⁻¹)_ji (D₁ a♯ D₂)_ij of the trace
    underflow (−2^-599 times 2^-501) although both factors are normal."""
    m = ec.Model(order=2, bias_breakdown=True)
    z = m.input(0.0, std=1.0, bias=1.0)
    d = ec.linalg.det([[2.0**500, 2.0**-100], [z, 2.0**500]])
    assert d.std == 2.0**-100 and d.bias == -(2.0**-100)


@pytest.mark.parametrize("breakdown", [False, True])
def test_det_bias_slice_with_products_below_the_range(breakdown):
    """det [[2^500, 2^-400 + 2^1000 z], [z, 2^500]] = 2^1000 − 2^-400 z − 2^1000 z²: bias −2^-400 (the bias slice spans
    2^499 to 2^-501; centring it does not bring the product −2^-899·2^-501 of the trace back)."""
    m = ec.Model(order=2, bias_breakdown=breakdown)
    z = m.input(0.0, std=0.0, bias=1.0)
    d = ec.linalg.det([[2.0**500, 2.0**-400 + 2.0**1000 * z], [z, 2.0**500]])
    assert d.bias == -(2.0**-400)


def test_det_curvature_products_below_the_range():
    """det [[2^300, 2^100, 0], [0, 2^300, z], [z, 0, 2^300]] = 2^900 + 2^100 z²: bias 2^-200 at σ = 2^-150, from the
    products of tr(PP) (−2^-1100 each), without cancellation."""
    m = ec.Model(order=2)
    z = m.input(0.0, std=2.0**-150, bias=0.0)
    d = ec.linalg.det([[2.0**300, 2.0**100, 0.0], [0.0, 2.0**300, z], [z, 0.0, 2.0**300]])
    assert abs(d.bias / 2.0**-200 - 1.0) < 1e-15


def _triangular(n, seed):
    r = np.random.default_rng(seed)
    return np.tril(r.normal(size=(n, n))) + 3 * np.eye(n)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("n", [40, 80])
def test_det_of_ordinary_triangular_and_block_matrices_is_not_refused(n, order):
    """Regression of the first strict trigger: the exact zeros of the inverse of a triangular or block-diagonal matrix
    were taken for entries lost to underflow, which sent ordinary determinants to the exact path (refused above order
    32). Ordinary matrices keep the floating-point path: det of a triangular matrix is the product of its diagonal,
    with the sharp d/a_ii on each diagonal entry and 0 elsewhere."""
    m = ec.Model(order=order)
    a = _triangular(n, n)
    kw = {"bias": np.zeros((n, n))} if order == 2 else {}
    q = ec.linalg.det(m.input_array(a, std=1e-3 * np.ones((n, n)), **kw))
    assert q.value == pytest.approx(float(np.prod(np.diag(a))), rel=1e-12)
    blocks = np.zeros((n, n))
    for k in range(0, n, 8):
        blocks[k:k + 8, k:k + 8] = np.random.default_rng(k).normal(size=(8, 8)) + 4 * np.eye(8)
    ec.linalg.det(m.input_array(blocks, std=1e-3, **kw))


def test_det_curvatures_of_slices_beyond_the_range_summed_exactly():
    """det [[1 + c t, h u], [h u, 1 + v t]], t and u independent: A = c v − h² = −2^996, the curvatures of the two slices
    near 2^1100 (exact rationals): summed exactly, not rounded one by one (the bias was 0)."""
    m = ec.Model(order=2)
    t = m.input(0.0, std=1.0, bias=0.0)
    u = m.input(0.0, std=1.0, bias=0.0)
    q = ec.linalg.det(ec.array([[1.0 + _C550 * t, 2.0**550 * u], [2.0**550 * u, 1.0 + _V550 * t]]))
    assert q.bias == -(2.0**996)
