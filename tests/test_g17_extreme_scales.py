"""G17, extreme scales, for ``linalg.solve`` / ``inv`` and for the readings (``std``, ``summary``, contributions): when an
intermediate result underflows or overflows while the exact result is a normal number, the result keeps its digits or
the operation raises NonFiniteError; it is never wrong without an error.

Every case below has a normal exact result built from an intermediate that leaves the floating-point range: a scaled
entry of a matrix, a scaled right-hand side, a component of a solution swamped after the equilibration, a Γ beyond the
range read at a smaller scale. The oracles are closed forms evaluated with mpmath at 60 digits, or exact rationals."""

import math
from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _core

REL = 1e-13


@pytest.mark.parametrize("order", [1, 2])
def test_solve_right_hand_side_far_below_its_row(order):
    """A row of a in units 2^1000 and a right-hand side 2^-70 in that row: the right-hand side scaled by the row
    is subnormal. Exact solution [−v/E, v/E, 0] with E = 2^-20."""
    a = np.array([[2.0**1000, 2.0**1000, 0.0], [0.0, 2.0**-20, 2.0**1000], [0.0, 0.0, 2.0**1000]])
    v = 1.1 * 2.0**-70
    m = ec.Model(order=order, bias_breakdown=order == 2)
    b = m.input_array([0.0, v, 0.0], std=[0.0, v, 0.0], bias=[0.0, v, 0.0] if order == 2 else None)
    q = ec.linalg.solve(a, b)
    e = float(F(v) / F(2.0**-20))
    np.testing.assert_allclose(q.values, [-e, e, 0.0], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(q.std, [e, e, 0.0], rtol=1e-14, atol=0.0)
    if order == 2:
        np.testing.assert_allclose(q.bias, [-e, e, 0.0], rtol=1e-14, atol=0.0)
        parts = ec.contributions(q, kind="bias", by="group")
        np.testing.assert_allclose(sum(parts.values()), [-e, e, 0.0], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("order", [1, 2])
def test_solve_sharp_of_the_matrix_far_below_its_row(order):
    """The same matrix with the error on a₁₁ = E ± s and an exact right-hand side: a♯ x, scaled by its row, is
    subnormal. x₁ = v/E, x₁♯ = −s v/E², A[x₁] = s² v/E³ (the curvature of v/E), x₀ = −x₁."""
    H, E, s, v = 2.0**1000, 2.0**-20, 2.0**-30, 1.1 * 2.0**-70
    m = ec.Model(order=order)
    a11 = m.input(E, std=s, bias=0.0 if order == 2 else None)
    q = ec.linalg.solve([[H, H, 0.0], [0.0, a11, H], [0.0, 0.0, H]], np.array([0.0, v, 0.0]))
    x1, d1, b1 = (float(F(v) / F(E)), float(F(s) * F(v) / F(E) ** 2), float(F(s) ** 2 * F(v) / F(E) ** 3))
    np.testing.assert_allclose(q.values, [-x1, x1, 0.0], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(q.std, [d1, d1, 0.0], rtol=1e-14, atol=0.0)
    if order == 2:
        np.testing.assert_allclose(q.bias, [-b1, b1, 0.0], rtol=1e-14, atol=0.0)


def test_summary_variance_when_gamma_underflows():
    q = ec.Model(order=2).input(1.0, std=2.0**-540)
    s = q.summary(scale=2.0**200)
    assert s.variance == 2.0**-880
    assert s.std == 2.0**-440


def test_summary_variance_when_gamma_overflows():
    q = ec.Model(order=2).input(1.0, std=2.0**540)
    s = q.summary(scale=2.0**-200)
    assert s.variance == 2.0**880


def test_solve_column_with_two_scales():
    """A = [[H, H, 0], [0, E, H], [0, 0, H]], b = [H t, 2^-100 t, 0]: x₂ = 2^-80 t (value, std and bias 2^-80), although
    the scaled right-hand side 2^-1100 t of that row is subnormal next to the first entry of its column."""
    m = ec.Model(order=2, bias_breakdown=True)
    t = m.input(1.0, std=1.0, bias=1.0, name="t")
    H, E = 2.0**1000, 2.0**-20
    q = ec.linalg.solve([[H, H, 0.0], [0.0, E, H], [0.0, 0.0, H]], ec.array([H * t, 2.0**-100 * t, 0.0]))
    assert (q[1].value, q[1].std, q[1].bias) == (2.0**-80, 2.0**-80, 2.0**-80)


@pytest.mark.parametrize("order", [1, 2])
def test_summary_at_scale_minus_zero(order):
    q = ec.Model(order=order).input(1.0, std=0.125, bias=0.0 if order == 2 else None)
    assert q.summary(scale=-0.0).variance.hex() == "-0x0.0p+0"


@pytest.mark.parametrize("n", [1, 3, 5])
def test_solve_terms_cancelling_beyond_the_range(n):
    """diag(a, 1, …) x = (b, 0, …) with a = 2^-600 ± 1 of bias 2^600, b = 2^-600 of bias 2^100: the terms of A[x₀] are
    2^700 − 2^1200 + 2^1200 (exact); they are summed exactly before the solve. A[x₀] = 2^700."""
    m = ec.Model(order=2)
    a = m.input(2.0**-600, std=1.0, bias=2.0**600)
    b = m.input(2.0**-600, std=0.0, bias=2.0**100)
    A = [[a if i == j == 0 else float(i == j) for j in range(n)] for i in range(n)]
    q = ec.linalg.solve(A, ec.array([b] + [0.0] * (n - 1)))[0]
    assert q.bias == 2.0**700


@pytest.mark.parametrize("quantity", [False, True])
def test_solve_column_above_2_1000_small_component(quantity):
    """a = [[1, 2^-200, 0], [0, 1, 0], [0, 0, 1]], b = (0, 2^100, 2^1020): x₀ = −2^-100 (as in 0.1.3). The column is
    shifted only as far as needed: a shift by 2^-1020 made x₀ = −2^-1120 underflow to 0."""
    m = ec.Model(order=2)
    a = np.array([[1.0, 2.0**-200, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    b = np.array([0.0, 2.0**100, 2.0**1020])
    if quantity:
        b = m.input_array(b, std=0.0, bias=0.0)
    else:
        a = m.input_array(a, std=np.where(a == 1.0, 2.0**-60, 0.0), bias=0.0)
    q = ec.linalg.solve(a, b)
    assert q.values[0] == -(2.0**-100)


_SWAMPED = {
    "x0_lost": ([["-0x1p+0", "0x0p+0", "0x0p+0", "0x1p+900"], ["-0x1p-200", "0x1p+600", "0x0p+0", "0x0p+0"],
                 ["0x0p+0", "0x0p+0", "-0x1p-600", "0x0p+0"], ["0x0p+0", "0x0p+0", "0x0p+0", "0x1p+0"]],
                ["0x1p+1020", "-0x1p+900", "0x0p+0", "0x1p-1020"], ["0x0p+0", "0x1p-200", "0x0p+0", "0x0p+0"]),
    "x0_x3_wrong": ([["0x1p+0", "0x1p+1020", "0x0p+0", "0x0p+0"], ["0x0p+0", "-0x1p+1000", "0x0p+0", "0x0p+0"],
                     ["0x0p+0", "0x0p+0", "0x1p+600", "0x0p+0"], ["-0x1p+200", "-0x1p-600", "0x1p+0", "0x1p-600"]],
                    ["0x1p-600", "0x1p+0", "-0x1p+900", "0x0p+0"], ["0x1p+0", "0x1p-60", "0x0p+0", "0x0p+0"]),
    "small_x1": ([["-0x1p+0", "0x0p+0"], ["-0x1p-200", "0x1p+1000"]], ["0x1p+600", "-0x1p+0"], ["0x1p+60", "0x1p+600"]),
    "std": ([["-0x1p+0", "-0x1p+1010", "0x1p-900"], ["0x0p+0", "0x1p+600", "0x0p+0"], ["0x0p+0", "0x0p+0", "0x1p+0"]],
            ["-0x1p+1000", "0x0p+0", "-0x1p-1020"], ["0x1p-900", "0x0p+0", "0x1p+1010"]),
    "std_small": ([["-0x1p+1000", "0x0p+0", "0x0p+0"], ["0x0p+0", "-0x1p+1000", "0x0p+0"],
                   ["-0x1p+60", "-0x1p+1000", "0x1p+0"]], ["0x1p+1020", "0x0p+0", "-0x1p-600"],
                  ["0x1p+600", "0x1p-600", "0x0p+0"]),
    "sign": ([["0x1p-1000", "0x0p+0", "-0x1p-60", "-0x1p+60"], ["0x1p-600", "0x1p-600", "0x0p+0", "0x0p+0"],
              ["0x1p+600", "0x1p+1020", "0x1p+0", "0x1p-200"], ["-0x1p+1020", "0x0p+0", "-0x1p+0", "0x1p+0"]],
             ["-0x1p+1000", "0x0p+0", "0x0.0000000004p-1022", "0x1.8p+199"], ["0x0p+0", "0x0p+0", "0x1p+600", "0x1p-900"]),
}


def _exact_inverse(a):
    n = len(a)
    M = [[F(a[i][j]) for j in range(n)] + [F(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [v / M[c][c] for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                M[r] = [vr - M[r][c] * vc for vr, vc in zip(M[r], M[c])]
    return [row[n:] for row in M]


def _exact_sqrt(s2):
    e = (s2.numerator.bit_length() - s2.denominator.bit_length()) // 2 * 2
    return math.ldexp(math.sqrt(float(s2 / F(2) ** e)), e // 2) if s2 else 0.0


@pytest.mark.parametrize("case", sorted(_SWAMPED))
@pytest.mark.parametrize("order", [1, 2])
def test_solve_component_swamped_after_equilibration(case, order):
    a, b, sd = ([[float.fromhex(v) for v in r] for r in _SWAMPED[case][0]],
                [float.fromhex(v) for v in _SWAMPED[case][1]], [float.fromhex(v) for v in _SWAMPED[case][2]])
    n = len(a)
    ai = _exact_inverse(a)
    x = [float(sum((ai[i][j] * F(b[j]) for j in range(n)), F(0))) for i in range(n)]
    s = [_exact_sqrt(sum(((ai[i][j] * F(sd[j])) ** 2 for j in range(n)), F(0))) for i in range(n)]
    m = ec.Model(order=order)
    bq = m.input_array(np.array(b), std=np.array(sd), bias=0.0 if order == 2 else None)
    q = ec.linalg.solve(np.array(a), bq)
    for i in range(n):
        assert q.values[i] == pytest.approx(x[i], rel=REL, abs=0.0)
        if s[i] >= 2.0**-1022:
            assert q.std[i] == pytest.approx(s[i], rel=REL, abs=0.0)


def test_solve_band_shift_keeps_a_component_near_the_subnormals():
    """A band of a right-hand side beyond 2^1000 is shifted only as far as needed: a component of the solution just
    below the normal range on the way (x₀ = −1.1·2^-1022) is not sent through the subnormals and back."""
    m = ec.Model(order=2)
    a = np.eye(3)
    a[0, 1] = 2.0**-1050
    b = m.input_array([0.0, 1.1 * 2.0**28, 2.0**1023], std=0.0, bias=0.0)
    q = ec.linalg.solve(a, b)
    assert q.values[0] == float(-F(a[0, 1]) * F(b.values[1]))


@pytest.mark.parametrize("quantity_b", [False, True])
def test_solve_curvature_from_a_solution_below_the_range(quantity_b):
    """x = b/a = 2^-1600 is not representable, but its curvature b·std(a)²/a³ = 2^-800 is: the solution enters the
    sharp and the curvature with its exponent."""
    m = ec.Model(order=2)
    a = m.input(2.0**600, std=2.0**1000, bias=0.0)
    b = m.input_array([2.0**-1000], std=0.0, bias=0.0) if quantity_b else [2.0**-1000]
    q = ec.linalg.solve([[a]], b)[0]
    assert q.bias == 2.0**-800


def test_solve_row_spanning_more_than_the_range():
    """A row of a whose entries span more than the floating-point range (−2^-600 next to −2^1020): its equilibrated
    entry underflows, the factorisation is no longer that of a, and the refinement corrects with the exact inverse
    (x₁ = 2^-209, not 2^-210)."""
    a = np.array([[-(2.0**-600), -(2.0**-1020), 0.0, -(2.0**1020)],
                  [0.0, 1.0, 0.0, 2.0**1010],
                  [0.0, -(2.0**60), 1.0, 0.0],
                  [-(2.0**600), -(2.0**-600), 0.0, 1.0]])
    b = np.array([2.0**-200, 0.0, 2.0**60, -(2.0**1000)])
    m = ec.Model(order=1)
    q = ec.linalg.solve(a, m.input_array(b, std=0.0))
    exact = _exact_inverse(a)
    xs = [sum((exact[i][j] * F(b[j]) for j in range(4)), F(0)) for i in range(4)]
    for i in range(4):
        e = float(xs[i])
        if e == 0.0 or abs(e) >= 2.0**-1022:
            assert q.values[i] == e


@pytest.mark.parametrize("n", [4, 9])
def test_solve_row_spanning_more_than_the_range_embedded(n):
    """The same system embedded in an identity of order n: up to order 8 the refinement corrects with the exact
    inverse; above, with the factorisation of the equilibrated matrix, which does not contract here: refused by name,
    never x₁ = 2^-210."""
    a = np.eye(n)
    a[:4, :4] = [[-(2.0**-600), -(2.0**-1020), 0.0, -(2.0**1020)],
                 [0.0, 1.0, 0.0, 2.0**1010],
                 [0.0, -(2.0**60), 1.0, 0.0],
                 [-(2.0**600), -(2.0**-600), 0.0, 1.0]]
    b = np.ones(n)
    b[:4] = [2.0**-200, 0.0, 2.0**60, -(2.0**1000)]
    m = ec.Model(order=1)
    try:
        q = ec.linalg.solve(a, m.input_array(b, std=0.0))
    except ec.NonFiniteError:
        assert n > 8
        return
    assert q.values[1] == 2.0**-209


def test_refinement_residual_products_are_exact():
    """The residual of the refinement multiplies mantissas of a and of the solution: each is split into two halves of
    at most 26 bits (hi + lo = m exactly), whose four products are exact, so the residual is exact (a plain product
    of two mantissas is rounded: a = x = 1.1, b = fl(a x) gave a residual 0)."""
    from errorcalculus.linalg import _split26
    rng = np.random.default_rng(20261204)
    m = np.frexp(rng.uniform(-1e3, 1e3, 4000))[0]
    w = np.frexp(rng.uniform(-1e3, 1e3, 4000))[0]
    hm, lm = _split26(m)
    hw, lw = _split26(w)
    assert np.array_equal(hm + lm, m) and np.array_equal(hw + lw, w)
    for i in range(0, 4000, 97):
        exact = F(float(m[i])) * F(float(w[i]))
        parts = [float(u[i]) * float(v[i]) for u in (hm, lm) for v in (hw, lw)]
        for (u, v), q in zip([(u, v) for u in (hm, lm) for v in (hw, lw)], parts):
            assert F(q) == F(float(u[i])) * F(float(v[i]))
        assert sum((F(q) for q in parts), F(0)) == exact


@pytest.mark.parametrize("order", [1, 2])
def test_summary_std_of_an_overflowing_norm(order):
    """σ = 2·2^1023 overflows, but at scale 2^-1074 the variance 2^974 and the standard deviation 2^487 are normal."""
    m = ec.Model(order=order)
    q = sum(m.input(0.0, std=2.0**1023, bias=0.0 if order == 2 else None) for _ in range(4))
    s = q.summary(scale=2.0**-1074)
    assert s.variance == 2.0**974 and s.std == 2.0**487


def test_solve_keeps_the_sign_of_zero():
    m = ec.Model(order=2)
    q = ec.linalg.solve([[1.0]], m.input_array([-0.0], std=0.0, bias=0.0))[0]
    assert math.copysign(1.0, q.value) == -1.0


@pytest.mark.parametrize("breakdown", [False, True])
def test_solve_refinement_denominator_after_cancellation(breakdown):
    """The bias right-hand side cancels ([2^600, −1] formed from terms of 2^1000): the denominator of the backward
    error is |the right-hand side as formed| + |a||x|, not the sum of the absolute values of its terms."""
    m = ec.Model(order=2, bias_breakdown=breakdown)
    a = m.input_array(np.array([[-1.0, 0.0], [-(2.0**-200), 2.0**1000]]), std=0.0,
                      bias=np.array([[2.0**1000, -(2.0**600)], [2.0**1000, 1.0]]))
    b = m.input_array(np.array([-1.0, 2.0**1000]), std=0.0, bias=np.array([2.0**1000, 2.0**1000]))
    q = ec.linalg.solve(a, b)
    assert [float(v) for v in q.bias] == [-(2.0**600), -(2.0**-600)]


@pytest.mark.parametrize("order", [1, 2])
def test_summary_std_from_a_subnormal_norm(order):
    """σ = √3·2^-1074 is rounded to 2^-1073 as a float, but at scale 2^1000 the standard deviation √3·2^-574 is normal."""
    m = ec.Model(order=order)
    q = sum(m.input(0.0, std=2.0**-1074, bias=0.0 if order == 2 else None) for _ in range(3))
    assert q.summary(scale=2.0**1000).std.hex() == "0x1.bb67ae8584caap-574"


@pytest.mark.parametrize("order", [1, 2])
def test_solve_right_hand_side_lost_when_formed(order):
    """a = [[2^-600 + 2^200 t, 2^-800 t], [0, 1]], b = [2^-600 + 2^200 t, 2^-400]: x₀ = 1 − 2^-600 t/(1 + 2^800 t), sharp
    −2^-600, bias 2^200. The right-hand side of the sharp, 2^799 − (2^799 + 2^-601) in the units of S, is 0 when
    formed in floating point: the check must not trust it."""
    m = ec.Model(order=order)
    t = m.input(0.0, std=1.0, **({"bias": 0.0} if order == 2 else {}))
    q = ec.linalg.solve([[2.0**-600 + 2.0**200 * t, 2.0**-800 * t], [0.0, 1.0]], [2.0**-600 + 2.0**200 * t, 2.0**-400])[0]
    assert q.std == 2.0**-600
    if order == 2:
        assert q.bias == 2.0**200


def test_solve_zero_right_hand_side_row_still_checked():
    """A row whose right-hand side is 0 is not accepted for that alone: its residual, −(S y)_1, is not small
    (a = [[2^1000, 0, 2^600], [−2^1010, 2^600, 0], [0, −2^-900, 2^-600]], b = [2^1010, 0, 1]: x₁ = 2^410 (2^10 − 2^200))."""
    a = np.array([[2.0**1000, 0.0, 2.0**600], [-(2.0**1010), 2.0**600, 0.0], [0.0, -(2.0**-900), 2.0**-600]])
    m = ec.Model(order=2)
    q = ec.linalg.solve(a, m.input_array(np.array([2.0**1010, 0.0, 1.0]), std=np.array([0.0, 2.0**200, 0.0]), bias=0.0))
    assert float(q.values[1]) == float(F(2) ** 410 * (F(2) ** 10 - F(2) ** 200))


@pytest.mark.parametrize("order", [1, 2])
def test_solve_ordinary_cancellation_of_the_right_hand_side_unchanged(order):
    """At ordinary scales the right-hand side is formed in floating point, as in 0.1.3 (a documented limitation: the
    exact sharp −2^-60 and bias 2^-20 come out 0); only an entry out of range triggers the exact check."""
    m = ec.Model(order=order)
    t = m.input(0.0, std=1.0, **({"bias": 0.0} if order == 2 else {}))
    q = ec.linalg.solve([[1.0 + 2.0**40 * t, 2.0**-40 * t], [0.0, 1.0]], [1.0 + 2.0**40 * t, 2.0**-20])[0]
    assert q.std == 0.0
    if order == 2:
        assert q.bias == 0.0


_FUZZ_A6 = [['0x1.0000000000000p-340', '0x1.0000000000000p-798', '0x1.0000000000000p+116', '0x0.0p+0', '0x1.0000000000000p-495', '-0x1.0000000000000p+701'], ['0x1.0000000000000p-37', '0x1.0000000000000p+832', '0x1.0000000000000p+373', '-0x1.0000000000000p+600', '-0x1.0000000000000p+534', '0x0.0p+0'], ['0x0.0p+0', '0x0.0p+0', '0x1.0000000000000p+441', '0x0.0p+0', '-0x1.0000000000000p+644', '0x0.0p+0'], ['0x0.0p+0', '-0x1.0000000000000p+310', '0x1.0000000000000p-15', '0x1.0000000000000p-587', '0x1.0000000000000p-814', '-0x1.0000000000000p-954'], ['0x0.0p+0', '0x1.0000000000000p+923', '0x0.0p+0', '0x1.0000000000000p+157', '0x1.0000000000000p+28', '0x0.0p+0'], ['-0x1.0000000000000p-679', '0x0.0p+0', '0x0.0p+0', '-0x1.0000000000000p-614', '0x0.0p+0', '0x1.0000000000000p-749']]


_FUZZ_B6 = [['-0x1.fbcaafdeb6fd0p+0', '0x1.0000000000000p-806', '0x1.0000000000000p-215', '0x1.0000000000000p-946'], ['0x1.7dbb5a00a9252p-3', '0x1.0000000000000p+37', '0x1.0000000000000p+837', '0x0.0p+0'], ['0x1.1aa8d940bb1b2p+0', '0x1.0000000000000p+518', '0x0.0p+0', '-0x1.0000000000000p-799'], ['-0x1.f09c46e705ec3p-6', '-0x1.0000000000000p+371', '0x0.0p+0', '0x1.0000000000000p-188'], ['0x1.8ddfd2d155c50p-1', '-0x1.0000000000000p+804', '0x1.0000000000000p+318', '0x0.0p+0'], ['0x1.10174904a2079p-11', '0x1.0000000000000p-921', '0x0.0p+0', '-0x1.0000000000000p-887']]


def test_solve_refinement_never_returns_an_unsettled_column():
    """6 × 6, entries from 2^-1000 to 2^1000 (a deterministic random draw): the refinement stopped on a column whose
    exact backward error was 1. Each column is now either refused by name or returned with a backward error ≤ 2^-30
    (against a as given, in exact rationals)."""
    from errorcalculus.linalg import _Equilibrated
    a = np.array([[float.fromhex(v) for v in r] for r in _FUZZ_A6])
    b = np.array([[float.fromhex(v) for v in r] for r in _FUZZ_B6])
    eq = _Equilibrated(a)
    try:
        xm, xe = eq.solve_terms(eq.plain(b), pairs=True)
    except ec.NonFiniteError:
        return
    n = len(a)
    for c in range(b.shape[1]):
        x = [F(float(xm[i, c])) * F(2) ** int(xe[i, c]) for i in range(n)]
        for i in range(n):
            t = [F(float(a[i, j])) * x[j] for j in range(n)]
            r = F(float(b[i, c])) - sum(t)
            d = abs(F(float(b[i, c]))) + sum(abs(v) for v in t)
            assert d == 0 or abs(r) <= d / 2**30


@pytest.mark.parametrize("e", [-1023, -1024, -1074])
def test_solve_hidden_right_hand_side_at_the_edge_of_the_range(e):
    """The product a_01 x_1 = 2^e just below the normal range (its mantissas multiplied, 1/4 ≤ m < 1): the check of the
    formation of the right-hand side takes the exponent of the entry itself (sharp −2^(e+600), bias 2^(e+1400))."""
    m = ec.Model(order=2)
    t = m.input(0.0, std=1.0, bias=0.0)
    q = ec.linalg.solve([[2.0**-600 + 2.0**200 * t, 2.0 ** (e + 400) * t], [0.0, 1.0]], [2.0**-600 + 2.0**200 * t, 2.0**-400])[0]
    assert q.std == 2.0 ** (e + 600) and q.bias == 2.0 ** (e + 1400)


def test_solve_refinement_goes_on_below_the_range_while_the_residual_is_large():
    """Sharp of x for b₀ with σ = 2^-900: exactly x₀ = x₂ = −2^-900/(1 + 2^200), below the range. The first exact
    correction, rounded entry by entry, leaves x₀ = 0; the second gives x₀ = x₂, whose floats do not move (both 0): it was
    dropped because the residual of the previous step had not halved, and the column, still wrong on its last row, was
    refused. 0.1.3 returned the standard deviations 0 (exact, rounded): so must this one, from settled pairs."""
    from errorcalculus.linalg import _Equilibrated
    a = np.array([[-1.0, 0.0, -(2.0**200)], [0.0, -1.0, 0.0], [-(2.0**-600), 1.0, 2.0**-600]])
    b = np.array([-(2.0**60), 1.5 * 2.0**199, 0.0])
    m = ec.Model(order=2)
    q = ec.linalg.solve(a, m.input_array(b, std=np.array([2.0**-900, 0.0, 0.0]), bias=0.0))
    assert list(q.std) == [0.0, 0.0, 0.0]
    eq = _Equilibrated(a)
    xm, xe = eq.solve_terms(eq.plain(np.array([[2.0**-900], [0.0], [0.0]])), pairs=True)
    x = [F(float(xm[i, 0])) * F(2) ** int(xe[i, 0]) for i in range(3)]
    exact = -F(2) ** -900 / (1 + F(2) ** 200)
    assert abs(x[0] - exact) <= abs(exact) / 2**52 and abs(x[2] - exact) <= abs(exact) / 2**52 and x[1] == 0


_C550 = float.fromhex("0x1.0000000000001p+550")     # (1 + 2^-52) 2^550


_V550 = float.fromhex("0x1.ffffffffffffep+549")     # (1 − 2^-52) 2^550


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("dense", [False, True])
def test_solve_products_of_the_right_hand_side_kept_exact(order, dense):
    """a = I + [[c, h], [0, 0]] t, b = [v, −h], c v − h² = −2^996 exactly (c, v, h near 2^550): the products c v and h h
    of the right-hand side of the sharp (or bias) leave the range, and their difference is 2^996. They are formed exactly
    (106 bits), not as rounded products of mantissas, which are equal: the sharp (or the bias) was 0."""
    m = ec.Model(order=order)
    t = m.input(0.0, std=1.0 if order == 1 else 0.0, **({"bias": 1.0} if order == 2 else {}))
    a = [[1.0 + _C550 * t, 2.0**550 * t], [0.0, 1.0]]
    b = [_V550, -(2.0**550)]
    q = ec.linalg.solve(ec.array(a) if dense else a, b)[0]
    exact = float(F(2.0**550) ** 2 - F(_C550) * F(_V550))
    assert exact == 2.0**996
    assert (q.std if order == 1 else q.bias) == exact


@pytest.mark.parametrize("dense", [False, True])
def test_std_beyond_the_largest_float_refused(dense):
    """σ = √2 · 1.5·2^1023 is not a float: NonFiniteError, not inf; summary at a small scale still gives √(sΓ)."""
    m = ec.Model(order=2)
    s = 1.5 * 2.0**1023
    q = m.input(0.0, std=s, bias=0.0) + m.input(0.0, std=s, bias=0.0)
    with pytest.raises(ec.NonFiniteError):
        float(ec.array([q]).std[0]) if dense else q.std
    sd = q.summary(scale=2.0**-1074).std
    assert sd == pytest.approx(float(mp.sqrt(2) * mp.mpf(s) * mp.mpf(2) ** -537), rel=REL, abs=0.0)
    assert "inf" in repr(q)


def test_variance_contribution_of_a_group_overflowing_refused_by_name():
    """Two sources of one group, each contribution 1.125·2^1023: their sum overflows, NonFiniteError (not OverflowError
    from the float sum)."""
    m = ec.Model(order=2)
    a, b = m.correlated([0.0, 0.0], cov=np.eye(2), bias=[0.0, 0.0], group="g")
    q = (a + b) * (1.5 * 2.0**511)
    assert all(math.isfinite(v) for v in ec.contributions(q, kind="variance", by="source").values())
    with pytest.raises(ec.NonFiniteError):
        ec.contributions(q, kind="variance", by="group")


def test_bias_contribution_of_a_group_with_overflowing_partial_sums():
    """Curvature terms c, c, −c of one group with c = 1.5·2^1023: the partial sum c + c overflows while the sum is c;
    the group contribution is c (math.fsum alone raises OverflowError), and a sum that overflows is inf (then refused
    by contributions)."""
    c = 1.5 * 2.0**1023
    assert _core._fsum_ext([c, c, -c]) == c
    assert _core._fsum_ext([c, -c, 2.0**-1074]) == 2.0**-1074
    assert _core._fsum_ext([c, c]) == math.inf


# Small integer matrices at ordinary scales: a component that is exactly 0 is computed with a rounding noise (1e-17);
# in a row whose exact terms all vanish, its componentwise backward error is then near 1 whatever the size of the
# noise, and a refinement whose residual is rounded to 53 bits never brings it to 0.
_INT3 = ([[2.0, -3.0, -2.0], [3.0, 3.0, 3.0], [-1.0, 0.0, 2.0]],
         [[0.0, 0.1, 0.1], [0.1, 0.0, 0.1], [0.1, 0.0, 0.1]])
_INT5_B = ([[-2.0, 0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0, 1.0], [2.0, -2.0, 0.0, 0.0, -3.0],
            [-1.0, 0.0, -1.0, 1.0, 0.0], [3.0, -1.0, 0.0, -1.0, 3.0]],
           [[0.1, 0, 0, 0, 0.1], [0, 0, 0, 0, 0.1], [0, 0.1, 0, 0, 0], [0.1, 0, 0, 0, 0], [0.1, 0, 0, 0, 0.1]],
           [3.0, 0.0, 2.0, 0.0, 0.0])
_INT6 = ([[3.0, 3.0, -2.0, 0.0, -1.0, 0.0], [-2.0, 0.0, 2.0, 0.0, 3.0, 3.0], [2.0, 0.0, 3.0, 0.0, 0.0, 0.0],
          [-3.0, 1.0, 1.0, 0.0, -2.0, -1.0], [3.0, 0.0, -2.0, -3.0, 3.0, 0.0], [3.0, 3.0, 0.0, 2.0, -2.0, 3.0]],
         [[0.1, 0.1, 0, 0, 0, 0], [0, 0, 0, 0, 0.1, 0.1], [0, 0, 0, 0, 0, 0], [0.1, 0.1, 0, 0, 0.1, 0],
          [0, 0, 0, 0.1, 0, 0], [0, 0.1, 0, 0, 0.1, 0]])
_INT5_AA = ([[2.0, -3.0, 2.0, 0.0, 0.0], [1.0, 0.0, 0.0, -2.0, 2.0], [0.0, -1.0, 0.0, -2.0, 0.0],
             [0.0, 0.0, -1.0, 0.0, 1.0], [-3.0, 2.0, 2.0, 0.0, 3.0]],
            [[0, 0, 0.1, 0, 0], [0, 0, 0, 0, 0.1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])


def _exact_solution_and_std(a, std, B):
    """x = a⁻¹ B (B: n × p numbers) and the standard deviations of x, the sources being the entries of a with std > 0:
    x♯ = −a⁻¹ (σ_ij E_ij) x."""
    n, p = len(a), len(B[0])
    ai = _exact_inverse(a)
    X = [[sum((ai[i][k] * F(B[k][j]) for k in range(n)), F(0)) for j in range(p)] for i in range(n)]
    var = [[F(0)] * p for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if std[i][j]:
                for c in range(p):
                    # the sharp of x for this source: −a⁻¹ e_i σ X[j][c]
                    for k in range(n):
                        var[k][c] += (ai[k][i] * F(std[i][j]) * X[j][c]) ** 2
    return np.array([[float(v) for v in r] for r in X]), np.array([[_exact_sqrt(v) for v in r] for r in var])


@pytest.mark.parametrize("order", [1, 2])
def test_solve_of_a_small_integer_matrix_by_itself_not_refused(order):
    """solve(a, a) = I, with sharp and bias 0, for a 3×3 integer matrix with five uncertain entries: returned, not
    refused as a solution that does not settle."""
    m = ec.Model(order=order)
    A = m.input_array(np.array(_INT3[0]), std=np.array(_INT3[1]), bias=0.0 if order == 2 else None)
    q = ec.linalg.solve(A, A)
    assert np.max(np.abs(q.values - np.eye(3))) <= 4 * 2.0**-53
    assert np.max(q.std) <= 1e-15
    if order == 2:
        assert np.max(np.abs(q.bias)) <= 1e-15


@pytest.mark.parametrize("kind", ["solve", "inv"])
def test_solve_and_inv_of_small_integer_matrices_against_exact(kind):
    """solve(a, b) (5×5, order 2) and inv(a) (6×6, order 1) of integer matrices with a few uncertain entries: values
    and standard deviations within a few roundings of the exact ones (they were refused)."""
    if kind == "solve":
        a, std, b = _INT5_B
        B = [[v] for v in b]
        m = ec.Model(order=2)
        q = ec.linalg.solve(m.input_array(np.array(a), std=np.array(std), bias=0.0), np.array(b))
        vals, sds = q.values[:, None], q.std[:, None]
    else:
        a, std = _INT6
        B = np.eye(6).tolist()
        m = ec.Model(order=1)
        q = ec.linalg.inv(m.input_array(np.array(a), std=np.array(std)))
        vals, sds = q.values, q.std
    X, S = _exact_solution_and_std(a, std, B)
    assert np.max(np.abs(vals - X)) <= 1e-15 * max(1.0, float(np.max(np.abs(X))))
    assert np.max(np.abs(sds - S)) <= 1e-15 * float(np.max(S))


@pytest.mark.parametrize("n", [5, 8, 9, 12])
def test_solve_of_an_embedded_integer_matrix_by_itself_not_refused(n):
    """The 5×5 integer matrix embedded in the identity of order n (above order 8 the refinement corrects with the
    factorisation): solve(a, a) is returned, within a few roundings of I."""
    a, std = np.eye(n), np.zeros((n, n))
    a[:5, :5], std[:5, :5] = _INT5_AA
    m = ec.Model(order=2)
    A = m.input_array(a, std=std, bias=0.0)
    q = ec.linalg.solve(A, A)
    assert np.max(np.abs(q.values - np.eye(n))) <= 1e-15
    assert np.max(q.std) <= 1e-15 and np.max(np.abs(q.bias)) <= 1e-15


def test_hessian_through_solve_of_a_small_integer_matrix():
    """sensitivities(hessian=True) of Σ solve(a(x), b) with the 5×5 integer matrix (paired mode of the engine): not
    refused, and the Hessian is symmetric."""
    a, _, b = _INT5_B
    pos = [(0, 0), (0, 4), (1, 4), (2, 1), (3, 0), (4, 0), (4, 4)]

    def f(*x):
        rows = [[a[i][j] for j in range(5)] for i in range(5)]
        for k, (i, j) in enumerate(pos):
            rows[i][j] = rows[i][j] + x[k]
        return ec.linalg.solve(ec.array(rows), np.array(b)).sum()

    _, H = ec.sensitivities(f, at=[0.0] * len(pos), hessian=True)
    H = np.asarray(H)
    assert np.all(np.isfinite(H)) and np.array_equal(H, H.T)


# A 10×10 matrix whose entries span 2^-474 to 2^499, all normal: entries of the equilibrated matrix underflow within
# their row, and the refinement by its factorisation does not settle; the factorisation's result has a sharp wrong by a
# factor 1e21 (exact componentwise backward error 1).
_SPAN10_A = [
    ['0x1.556866ddd571ep+405', '-0x1.176d8eed8a055p-255', '0x0.0p+0', '0x1.0000000000000p-171', '0x1.0000000000000p+217', '0x1.f284e3db09e01p+498', '-0x1.8a4b3d1c87bcdp+415', '0x1.0000000000000p+266', '0x1.88f3334e81a2cp-354', '0x1.8344b6ace9f70p-269'],
    ['0x1.1985f15d8d666p+53', '-0x1.7555fbf120271p+224', '0x1.44349f083fa82p+182', '0x0.0p+0', '-0x1.5bf68dda1dcc7p-344', '-0x1.0000000000000p-52', '-0x1.a1972160bfec2p+109', '-0x1.0000000000000p+294', '0x1.0000000000000p+321', '0x0.0p+0'],
    ['-0x1.9716d90291fd2p+8', '-0x1.707032afe90c0p-40', '0x1.8c7f197917d74p-459', '0x1.0000000000000p-182', '0x1.a155087dce9c4p-336', '-0x1.927ac561be140p+32', '-0x1.f7a8a00daa868p-290', '0x0.0p+0', '0x1.0000000000000p+353', '0x0.0p+0'],
    ['0x1.0000000000000p-58', '0x1.0000000000000p+297', '0x1.0000000000000p+101', '0x0.0p+0', '0x0.0p+0', '0x0.0p+0', '0x1.7e0b98935d09cp+77', '0x1.548a08db8aefep+311', '-0x1.0000000000000p+281', '-0x1.a0bfd9bb5a0fcp-375'],
    ['0x1.0000000000000p-280', '0x1.0000000000000p-457', '-0x1.0000000000000p-198', '0x0.0p+0', '0x0.0p+0', '-0x1.39e1c3c871f3cp+276', '-0x1.f2b85535be460p-122', '0x1.ac29533720b1ep-475', '0x0.0p+0', '0x1.0000000000000p+123'],
    ['-0x1.ab9179b0dcb48p-474', '0x0.0p+0', '-0x1.0000000000000p-166', '0x1.0000000000000p+414', '0x1.a62e35323574ep+51', '-0x1.3dfb272592f28p+77', '-0x1.0000000000000p+184', '0x0.0p+0', '-0x1.0000000000000p+139', '-0x1.36e15332a3cdep-134'],
    ['0x1.739a3331a30bep-381', '-0x1.0000000000000p+108', '-0x1.0000000000000p-266', '0x0.0p+0', '-0x1.f7d65278ea88ap-152', '-0x1.0000000000000p-32', '0x1.91ba9d9899640p+224', '-0x1.a48396e6be77cp-141', '0x1.db39cd78187d9p-47', '-0x1.0000000000000p+256'],
    ['-0x1.4f83b2c5078d5p+20', '0x1.0000000000000p-107', '0x1.33bddd272214cp+414', '-0x1.458a5913a2008p-258', '0x1.65946cbc93b9cp+87', '0x1.0000000000000p-293', '-0x1.0af6c2d1fdfa8p+441', '0x1.56c094f893e62p-394', '0x1.a302d16f755eep+332', '-0x1.e2ee124892943p-409'],
    ['-0x1.0000000000000p+36', '-0x1.a15e3b7b66021p+19', '0x1.e463ec2400b33p+427', '-0x1.20eca81f83c36p+457', '0x1.0000000000000p+63', '0x0.0p+0', '0x1.0000000000000p+454', '0x0.0p+0', '0x0.0p+0', '0x1.0000000000000p+280'],
    ['0x1.0000000000000p+209', '0x0.0p+0', '0x0.0p+0', '0x0.0p+0', '-0x1.0000000000000p-325', '-0x1.0000000000000p+276', '0x0.0p+0', '0x1.0000000000000p+120', '0x0.0p+0', '0x0.0p+0'],
]
_SPAN10_B = ['-0x1.434bc85ef403cp-469', '0x1.0000000000000p+188', '0x1.14bda6c6997b2p-191', '0x1.736215208b87ep+199', '0x1.0000000000000p-107', '-0x1.bdb4b1f5bb962p-37', '-0x1.0000000000000p-34', '0x0.0p+0', '-0x1.0000000000000p+376', '-0x1.0000000000000p+80']
_SPAN10_SB = ['0x0.0p+0', '0x1.6e54d06e04ccep+203', '-0x1.0000000000000p+495', '0x0.0p+0', '0x1.8b8146fe2d80ep-464', '-0x1.0cb57fa12ebefp+39', '0x0.0p+0', '0x1.0000000000000p-59', '0x0.0p+0', '0x1.dcfbffbf57d66p-4']


def test_solve_order_10_spanning_the_range_not_returned_wrong():
    """Order 10, entries from 2^-474 to 2^499: the solve is returned right (value and sharps against exact rationals,
    each component whose exact value is a normal number within 1e-13) or refused by name, never returned wrong."""
    a = [[float.fromhex(v) for v in r] for r in _SPAN10_A]
    b = [float.fromhex(v) for v in _SPAN10_B]
    sb = [float.fromhex(v) for v in _SPAN10_SB]
    n = len(a)
    ai = _exact_inverse(a)
    m = ec.Model(order=1)
    qs = [m.input(b[i], std=abs(sb[i]), name=f"b{i}") if sb[i] else b[i] for i in range(n)]
    try:
        q = ec.linalg.solve(np.array(a), ec.array(qs))
    except ec.NonFiniteError:
        return
    tiny = F(2.0**-1022)
    for i in range(n):
        x = sum((ai[i][j] * F(b[j]) for j in range(n)), F(0))
        if abs(x) >= tiny:
            assert abs(F(float(q.values[i])) - x) <= F(1e-13) * abs(x)
        for j in range(n):
            if sb[j]:
                s = ai[i][j] * F(abs(sb[j]))
                if abs(s) >= tiny:
                    assert abs(F(q[i].sharp.get(f"b{j}", 0.0)) - s) <= F(1e-13) * abs(s), (i, j)


def test_solve_of_wilkinson_growth_next_to_an_integer_block_not_returned_wrong():
    """blockdiag(W_60, a_s): W_60 is Wilkinson's growth matrix (the factorisation gives x wrong by 3 where x = 1), a_s
    a 6×6 integer matrix whose refinement does not settle by the factorisation: the W block is returned right, or the
    solve is refused by name, never returned wrong."""
    a_s = np.array([[2.0, 1.0, 0.0, 0.0, 2.0, -1.0], [0.0, 0.0, 0.0, 0.0, 2.0, 0.0], [0.0, 0.0, -1.0, 2.0, 2.0, 0.0],
                    [1.0, -1.0, -2.0, 1.0, 0.0, 1.0], [3.0, 0.0, -3.0, -3.0, 0.0, 0.0], [2.0, 3.0, 0.0, -1.0, 0.0, 3.0]])
    std_s = np.array([[0.0, 0.1, 0.0, 0.0, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0, 0.1, 0.0], [0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
                      [0.0] * 6, [0.0, 0.0, 0.0, 0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 0.1, 0.0, 0.1]])
    b_s = [3.0, 0.0, 1.0, 1.0, 3.0, -3.0]
    n, k = 60, 6
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1.0
    a, std = np.zeros((n + k, n + k)), np.zeros((n + k, n + k))
    a[:n, :n], a[n:, n:], std[n:, n:] = W, a_s, std_s
    m = ec.Model(order=1)
    A = m.input_array(a, std=std)
    b = np.concatenate([W @ np.ones(n), b_s])
    try:
        q = ec.linalg.solve(A, b)
    except ec.NonFiniteError:
        return
    assert np.max(np.abs(q.values[:n] - 1.0)) <= 1e-13


def _sparse_integer(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(-3, 4, (n, n)).astype(float) * (rng.uniform(size=(n, n)) < 0.15)
    a[np.arange(n), rng.permutation(n)] = rng.choice([-2.0, -1.0, 1.0, 2.0, 3.0], n)
    std = np.where(rng.uniform(size=(n, n)) < 0.3, 0.1, 0.0) * (a != 0)
    return a, std


@pytest.mark.parametrize("case", ["laplacian36", "integer40", "integer48"])
def test_solve_above_order_32_of_ordinary_matrices_not_refused(case):
    """Above order 32 (no refinement in rational arithmetic): solve(a, a) of a 5-point Laplacian of order 36 with an
    uncertain diagonal, and of sparse integer matrices of order 40 and 48, is returned within a few roundings of I
    (its exact zeros computed as rounding noise must not make the solve refused)."""
    if case == "laplacian36":
        T = 2 * np.eye(6) - np.eye(6, k=1) - np.eye(6, k=-1)
        a = np.kron(T, np.eye(6)) + np.kron(np.eye(6), T)
        std = 0.01 * np.eye(36)
    else:
        n = int(case[-2:])
        for seed in range(100):
            a, std = _sparse_integer(n, seed)
            if abs(np.linalg.det(a)) > 0.5 and np.linalg.cond(a) < 1e4:
                break
    m = ec.Model(order=1)
    A = m.input_array(a, std=std)
    q = ec.linalg.solve(A, A)
    n = len(a)
    assert np.max(np.abs(q.values - np.eye(n))) <= 1e-12
    assert np.max(q.std) <= 1e-12
