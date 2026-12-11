"""Layer 3: the running rounding bound at an interface, second part. The product of two uncertainties is kept (a
product of two computed zeros is not exact); a term that is not resolved (an overflowed intermediate, a denominator whose
error may reach its value) makes every bound computed from it infinite; and a compared component whose bound is not
finite resolves nothing, so the point is refused even when its values agree. Checked against an mpmath oracle on the
exact floats, in dimensions 1 and 2."""
import math

import mpmath as mp
import numpy as np
import pytest

from errorcalculus import _ties
from errorcalculus import structures as st
from errorcalculus.errors import NonDifferentiableError

from test_s20_bounds import BINARY, BSCALES, SCALES, UNARY

U = mp.mpf(2) ** -53
TINY = mp.mpf(2) ** -1075
O = st.ornstein_uhlenbeck()


BIG = mp.mpf(np.finfo(float).max)


def _covered(j, want):
    """Each component of the jet j (any shape) is within 2⁶ times its bound of the exact value (or within half the
    smallest subnormal of it), or its bound is not finite (a tie refuses it); a component computed not finite has an
    exact value beyond the floats, or a bound not finite."""
    for got, err, w in zip((j.x, j.g, j.h), j.e, want):
        got = np.ravel(np.asarray(got, dtype=float))
        err = np.ravel(np.asarray(err, dtype=float))
        w = np.ravel(np.asarray(w, dtype=object))
        for g, e, x in zip(got, err, w):
            if not math.isfinite(e):
                continue
            if not math.isfinite(g):
                if abs(x) <= BIG:
                    return False, (float(g), float(e), mp.nstr(x, 17))
                continue
            gap = abs(mp.mpf(float(g)) - x)
            if not (gap <= mp.mpf(float(e)) * U * 64 or gap <= TINY):
                return False, (float(g), float(e), mp.nstr(x, 17))
    return True, None


# --- P.1: two computed zeros ------------------------------------------------------------------------------------------
def test_two_computed_zeros_keep_the_product_of_their_uncertainties():
    s = _ties._T(1e-200) * _ties._T(1e-200)
    p = s * s
    assert s.v == 0.0 and s.e > 0.0
    assert p.v == 0.0 and p.e > 0.0


def test_an_exact_zero_factor_still_gives_an_exact_zero():
    p = _ties._T(0.0) * (_ties._T(1e-200) * _ties._T(1e-200))
    assert (p.v, p.e) == (0.0, 0.0)


_A, _B, _D, _C1, _C2 = 1e150, 1e-200, 1e200, 1e300, 1e200


def _q(x):
    t = np.arctan2(_B + _A * x, _D) + np.arctan2(_B - _A * x, _D) - 2 * np.arctan2(_B + 0 * x, _D)
    return _C2 * (_C1 * t)


def test_the_bound_of_a_symmetrised_atan2_covers_the_oracle():
    mp.mp.dps = 200
    with np.errstate(all="ignore"):
        j, _ = _ties._run(_q, (0.0,), 1.0)
    a, b, d, c1, c2 = (mp.mpf(t) for t in (_A, _B, _D, _C1, _C2))
    exact2 = -4 * c1 * c2 * a * a * b * d / (b * b + d * d) ** 2
    ok, why = _covered(j, (mp.mpf(0), mp.mpf(0), exact2))
    assert ok, why
    assert j.e[2] > 0.0


def test_a_kink_hidden_by_two_computed_zeros_is_refused():
    def f(x):
        y = _q(x)
        return y if x >= 0 else -y

    with pytest.raises(NonDifferentiableError):
        O.local_bias(f, at=0.0)


# --- P.2, P.3: an overflowed intermediate -----------------------------------------------------------------------------
def test_the_inverse_of_an_overflowed_square_is_not_resolved():
    c = _ties._T(float(np.cosh(356.0)))
    inv = 1.0 / (c * c)
    assert inv.v == 0.0 and not math.isfinite(inv.e)


@pytest.mark.parametrize("f, order", [
    (lambda x: 1e308 * (np.tanh(356.0 + (x if x >= 0 else -x)) - np.tanh(356.0)), 1),
    (lambda x: 1e308 * (np.tanh(356.0 + (x * x if x >= 0 else -x * x)) - np.tanh(356.0)), 2),
    (lambda x: 1e308 * (np.tanh(356.0 + (x if x >= 0 else -x)) - np.tanh(356.0)) + x, 1),
])
def test_a_kink_behind_an_overflowed_intermediate_is_refused(f, order):
    if order == 1:
        with pytest.raises(NonDifferentiableError):
            O.gamma(f, at=0.0)
    with pytest.raises(NonDifferentiableError):
        O.local_bias(f, at=0.0)


def test_a_component_whose_bound_is_not_finite_resolves_nothing():
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x: 1e308 * (np.tanh(356.0 + x) - np.tanh(356.0)), (0.0,), 1.0)
    assert j.g == 0.0 and not math.isfinite(j.e[1])


# --- P.5 (b): the tanh family near the overflow of cosh² -----------------------------------------------------------------
_TANH = [u for u in UNARY if u[0] == "tanh"][0]


@pytest.mark.parametrize("b", [355.0, 355.5, 356.0, 357.0, 360.0, 365.0, 370.0])
@pytest.mark.parametrize("a, c", SCALES + [(1.0, 1e308), (1e-200, 1e200), (1e200, 1e-200)])
def test_the_bound_of_tanh_near_the_overflow_of_its_square_covers_the_oracle(b, a, c):
    mp.mp.dps = 400
    _, fn, F, _ = _TANH
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x: c * fn(a * x + b), (0.0,), 1.0)
    A, B, C = mp.mpf(a), mp.mpf(b), mp.mpf(c)
    f, f1, f2 = F(B)
    ok, why = _covered(j, (C * f, C * A * f1, C * A * A * f2))
    assert ok, why


# --- P.5 (c): dimension 2, component by component -----------------------------------------------------------------------
def _cases_2d():
    for name, fn, F, pts in BINARY:
        for b1, b2 in pts:
            for a1, a2, c in BSCALES:
                yield pytest.param(fn, F, b1, b2, a1, a2, c, id=f"{name}-{b1:g},{b2:g}-{a1:g},{a2:g},{c:g}")


@pytest.mark.parametrize("fn, F, b1, b2, a1, a2, c", list(_cases_2d()))
def test_the_bound_of_a_binary_operation_in_dimension_two_covers_the_oracle(fn, F, b1, b2, a1, a2, c):
    mp.mp.dps = 150
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x, y: c * fn(a1 * x + b1, a2 * y + b2), (0.0, 0.0), 1.0)
    f, fu, fv, fuu, fuv, fvv = F(mp.mpf(b1), mp.mpf(b2))
    A, B, C = mp.mpf(a1), mp.mpf(a2), mp.mpf(c)
    want = (C * f, [C * A * fu, C * B * fv], [[C * A * A * fuu, C * A * B * fuv], [C * A * B * fuv, C * B * B * fvv]])
    ok, why = _covered(j, want)
    assert ok, why


def _cases_2d_unary():
    for name, fn, F, pts in UNARY:
        for b in pts:
            for a, c in SCALES:
                yield pytest.param(fn, F, b, a, c, id=f"{name}-{b:g}-{a:g}-{c:g}")


@pytest.mark.parametrize("fn, F, b, a, c", list(_cases_2d_unary()))
def test_the_bound_of_a_function_of_a_difference_in_dimension_two_covers_the_oracle(fn, F, b, a, c):
    mp.mp.dps = 150
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x, y: c * fn(a * x - a * y + b), (0.0, 0.0), 1.0)
    f, f1, f2 = F(mp.mpf(b))
    A, C = mp.mpf(a), mp.mpf(c)
    v = C * A * A * f2
    ok, why = _covered(j, (C * f, [C * A * f1, -C * A * f1], [[v, -v], [-v, v]]))
    assert ok, why


# --- P.3 ter: scales whose square of the gradient overflows; a bound NaN stays not finite -------------------------------
OSCALES = [(1e155, 1.0), (1e160, 1.0), (1e200, 1.0), (1e155, 1e20), (1e200, 1e100)]
OBSCALES = [(1e155, 1e155, 1.0), (1e200, 1e200, 1.0), (1e155, 1.0, 1e20)]


def _cases_overflow():
    for name, fn, F, pts in UNARY:
        for b in pts:
            for a, c in OSCALES:
                yield pytest.param(fn, F, (b,), (a, c), id=f"{name}-{b:g}-{a:g}-{c:g}")
    for name, fn, F, pts in BINARY:
        for b in pts + ([(1e150, 1e160)] if name == "atan2" else []):
            for a, h, c in OBSCALES:
                yield pytest.param(fn, F, b, (a, h, c), id=f"{name}-{b[0]:g},{b[1]:g}-{a:g},{h:g},{c:g}")


@pytest.mark.parametrize("fn, F, b, s", list(_cases_overflow()))
def test_the_bound_covers_the_oracle_when_the_square_of_the_gradient_overflows(fn, F, b, s):
    mp.mp.dps = 200
    with np.errstate(all="ignore"):
        if len(b) == 1:
            (b,), (a, c) = b, s
            j, _ = _ties._run(lambda x, y: c * fn(a * (x - y) + b), (0.0, 0.0), 1.0)
            f, f1, f2 = F(mp.mpf(b))
            A, C = mp.mpf(a), mp.mpf(c)
            v = C * A * A * f2
            want = (C * f, [C * A * f1, -C * A * f1], [[v, -v], [-v, v]])
        else:
            (b1, b2), (a, h, c) = b, s
            j, _ = _ties._run(lambda x, y: c * fn(a * x + b1, h * y + b2), (0.0, 0.0), 1.0)
            f, fu, fv, fuu, fuv, fvv = F(mp.mpf(b1), mp.mpf(b2))
            A, H, C = mp.mpf(a), mp.mpf(h), mp.mpf(c)
            want = (C * f, [C * A * fu, C * H * fv],
                    [[C * A * A * fuu, C * A * H * fuv], [C * A * H * fuv, C * H * H * fvv]])
    ok, why = _covered(j, want)
    assert ok, why


def test_a_kink_behind_a_logarithm_of_a_large_scale_is_refused_on_a_product():
    A = 1e200

    def q(x):
        return np.log(A * (1 + x)) - np.log(A + 0 * x) - x          # log(1 + x) − x: q″(0) = −1

    P = st.product(O, O)
    with pytest.raises(NonDifferentiableError):
        P.local_bias(lambda x, y: q(x) if x >= 0 else -q(x), at=(0.0, 0.0))


def test_a_kink_behind_a_symmetrised_atan2_is_refused_on_a_product():
    A, B, D, C = 1e155, 1e150, 1e160, 1e20

    def q(x):
        return C * (np.arctan2(B + A * x, D) + np.arctan2(B - A * x, D) - 2 * np.arctan2(B + 0 * x, D))

    P = st.product(O, O)
    f = lambda x, y: q(x) if x >= 0 else -q(x)                       # C¹ (q′(0) = 0), q″(0) ≈ −4: Γ is 0
    assert P.gamma(f, at=(0.0, 0.0)) == 0.0
    with pytest.raises(NonDifferentiableError):
        P.local_bias(f, at=(0.0, 0.0))


def test_a_first_order_coefficient_of_value_zero_adds_no_term():
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x: ((1e160 * x) ** 2) ** 0, (0.0,), 1.0)
    assert (j.x, j.g, j.h) == (1.0, 0.0, 0.0)


# --- P.1 bis, P.3 bis: a computed zero coefficient adds no term to the value of a jet ----------------------------------
def test_a_computed_zero_coefficient_does_not_make_the_hessian_nan():
    with np.errstate(all="ignore"):
        j, _ = _ties._run(lambda x: np.arctan2(1e-200 + 1e200 * x, 1e200), (0.0,), 1.0)
    assert math.isfinite(j.h)


def test_a_kink_next_to_an_underflowed_coefficient_is_refused():
    def f(x):
        return np.arctan2(1e-200 + 1e200 * x, 1e200) + (x * x if x >= 0 else -x * x)

    with pytest.raises(NonDifferentiableError):
        O.local_bias(f, at=0.0)


def test_a_kink_next_to_an_underflowed_coefficient_is_refused_on_a_product():
    P = st.product(st.ornstein_uhlenbeck(), st.ornstein_uhlenbeck())

    def f(x, y):
        return np.arctan2(1e-200 + 1e200 * x, 1e200) + (x * x if x >= 0 else -x * x) + y

    with pytest.raises(NonDifferentiableError):
        P.local_bias(f, at=(0.0, 0.0))


def test_the_bound_of_a_product_keeps_the_product_of_the_uncertainties():
    # _eprod(c, ec, P, eP) with c = P = 0 computed: ec·eP·u
    assert _ties._eprod(0.0, 1.0, 0.0, 1.0) == 2.0 ** -53


# --- what must stay accepted ------------------------------------------------------------------------------------------
def test_a_smooth_join_on_a_product_is_still_accepted():
    P = st.product(st.ornstein_uhlenbeck(), st.ornstein_uhlenbeck())

    def f(x, y):
        return np.sin(x + y) if x >= 0 else np.sin(x + y)

    g = lambda x, y: np.sin(x + y)          # noqa: E731
    assert P.local_bias(f, at=(0.0, 0.0)) == P.local_bias(g, at=(0.0, 0.0))
    assert P.gamma(f, at=(0.0, 0.0)) == P.gamma(g, at=(0.0, 0.0))
