"""Complex quantities, third part: the elementary functions (exp, log, sqrt, sin, cos, tan, sinh, cosh, tanh), angle, the
powers that are not integers (F ** c, F ** H, c ** H), the cuts and the singular points.

Oracles independent of the representation: (I6) with φ, φ′, φ″ evaluated by mpmath at 40 digits, closed forms written
in the docstrings, and the signs of zero of C99, Annex G, as Python's cmath gives them.
"""
import cmath
import math

import mpmath as mp
import numpy as np
import pytest

import errorcalculus as ec

HOLO = ["exp", "log", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh"]
MP = {
    "exp": (mp.exp, mp.exp, mp.exp),
    "log": (mp.log, lambda z: 1 / z, lambda z: -1 / z ** 2),
    "sqrt": (mp.sqrt, lambda z: 1 / (2 * mp.sqrt(z)), lambda z: -1 / (4 * z * mp.sqrt(z))),
    "sin": (mp.sin, mp.cos, lambda z: -mp.sin(z)),
    "cos": (mp.cos, lambda z: -mp.sin(z), lambda z: -mp.cos(z)),
    "tan": (mp.tan, lambda z: 1 / mp.cos(z) ** 2, lambda z: 2 * mp.tan(z) / mp.cos(z) ** 2),
    "sinh": (mp.sinh, mp.cosh, mp.sinh),
    "cosh": (mp.cosh, mp.sinh, mp.cosh),
    "tanh": (mp.tanh, lambda z: 1 / mp.cosh(z) ** 2, lambda z: -2 * mp.tanh(z) / mp.cosh(z) ** 2),
}


def close(a, b, rtol=1e-12, atol=0.0):
    np.testing.assert_allclose(np.asarray(a, dtype=complex), np.asarray(b, dtype=complex), rtol=rtol, atol=atol)


def readings(F):
    return F.value, F.hermitian_gamma, F.pseudo_gamma, F.bias


def expected(f, f1, f2, z, G, P, A):
    """(I6): φ(z), |φ′|² G, φ′² P, φ′ A + ½ φ″ P, by mpmath at 40 digits."""
    with mp.workdps(40):
        w = mp.mpc(z.real, z.imag)
        d1, d2 = f1(w), f2(w)
        return (complex(f(w)), float(abs(d1) ** 2 * G), complex(d1 * d1 * P),
                None if A is None else complex(d1 * A + d2 * P / 2))


def shared(z, order=2, bb=False):
    """U = Re z + 2a + b, V = Im z + a − b on two unit sources of biases 0.5 and −0.25: G = 7, P = 3 + 2i,
    A = 0.75 + 0.75i."""
    m = ec.Model(order=order, bias_breakdown=bb)
    a = m.input(0.0, std=1.0, name="a", **({} if order == 1 else {"bias": 0.5}))
    b = m.input(0.0, std=1.0, name="b", **({} if order == 1 else {"bias": -0.25}))
    return m, ec.complex_quantity(z.real + 2 * a + b, z.imag + a - b)


# --- (I6) against mpmath ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("config", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("z", [0.3 + 0.9j, -2.5 - 0.4j, 1.7 - 3.1j, -0.6 + 2.2j])
@pytest.mark.parametrize("name", HOLO)
def test_identity_I6_against_mpmath(name, z, config):
    order, bb = config
    m, F = shared(z, order, bb)
    val, G, P, A = expected(*MP[name], z, 7.0, 3 + 2j, None if order == 1 else 0.75 + 0.75j)
    H = getattr(ec, name)(F)
    close(H.value, val, rtol=1e-13)
    close(H.hermitian_gamma, G, rtol=1e-13)
    close(H.pseudo_gamma, P, rtol=1e-13, atol=1e-14 * G)
    if order == 2:
        close(H.bias, A, rtol=1e-12, atol=1e-14 * (abs(A) + G))
        if bb:
            for part in (H.real, H.imag):
                close(sum(ec.contributions(part, kind="bias").values()), part.bias, rtol=1e-12, atol=1e-15)
    else:
        with pytest.raises(ec.FirstOrderError):
            H.bias


@pytest.mark.parametrize("name", HOLO)
def test_ufuncs_are_the_module_functions_bit_for_bit(name):
    m, F = shared(0.8 - 0.35j)
    assert readings(getattr(np, name)(F)) == readings(getattr(ec, name)(F))


def test_composition_follows_I6_twice():
    """log(exp(F)) = F at |Im F| < π: same value, G, P and A (to rounding); sqrt(F)² = F."""
    m, F = shared(0.4 + 1.1j)
    close(readings(ec.log(ec.exp(F))), readings(F), rtol=1e-14, atol=1e-15)
    close(readings(ec.sqrt(F) ** 2), readings(F), rtol=1e-14, atol=1e-15)


# --- the real axis: the real engine, and a constant zero of the sign of the limit ------------------------------------

@pytest.mark.parametrize("name", ["exp", "sin", "cos", "tan", "sinh", "cosh", "tanh"])
@pytest.mark.parametrize("u", [-1.3, -0.0, 0.0, 0.7, 2.0])
@pytest.mark.parametrize("sigma", [0.0, -0.0])
def test_real_axis_is_the_real_engine(name, u, sigma):
    m = ec.Model(order=2)
    x = m.input(u, std=0.1, bias=0.02)
    F = ec.complex_quantity(x, sigma)
    H = getattr(ec, name)(F)
    R = getattr(ec, name)(x)
    assert H.real == R                                   # the propagated data of the real engine, bit for bit
    assert H.imag == 0 and not H.imag._d                 # a constant zero
    assert math.copysign(1.0, H.value.imag) == math.copysign(1.0, getattr(cmath, name)(complex(u, sigma)).imag)


@pytest.mark.parametrize("sigma", [0.0, -0.0])
def test_real_axis_of_log_and_sqrt(sigma):
    m = ec.Model(order=2)
    x = m.input(3.0, std=0.1, bias=0.02)
    for name in ("log", "sqrt"):
        H = getattr(ec, name)(ec.complex_quantity(x, sigma))
        assert H.real == getattr(ec, name)(x) and H.imag == 0 and not H.imag._d
        assert math.copysign(1.0, H.value.imag) == math.copysign(1.0, sigma)


def test_a_real_axis_keeps_the_groups_of_an_assumed_zero_bias():
    """V = 0·t is a constant 0 that carries the group of t (bias assumed zero), as in the real engine: the results
    on the real axis keep it."""
    m = ec.Model(order=2)
    x = m.input(0.5, std=0.1, bias=0.0, name="x")
    t = m.input(1.0, std=0.1, name="t")
    F = ec.complex_quantity(x, t * 0.0)
    assert F.imag == 0 and not F.imag._d
    for name in HOLO:
        assert getattr(ec, name)(F).summary().assumed_zero_bias == ("t",)
    assert (F ** 0.5).summary().assumed_zero_bias == ("t",)


# --- cuts (design § 3.4) ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sigma", [1.0, -1.0])
def test_on_the_cut_a_number_fixes_the_side(sigma):
    """U = −2 ± 0.1 (bias 0.01), V = ±0: log = log 2 ± iπ, derivative along the cut 1/z; sqrt = ±i√2; F ** (1/3) on the
    same side; angle ±π without error."""
    m = ec.Model(order=2)
    u = m.input(-2.0, std=0.1, bias=0.01)
    s0 = math.copysign(0.0, sigma)
    F = ec.complex_quantity(u, s0)
    z = complex(-2.0, s0)
    G, P, A = 0.01, 0.01, 0.01
    for name in ("log", "sqrt"):
        val, g, p, a = expected(*MP[name], complex(-2.0, 0.0), G, P, A)     # the upper side (mpmath)
        if sigma < 0:                                    # the lower side: f(z̄) = conj f(z), φ′ and φ″ conjugated
            p, a = p.conjugate(), a.conjugate()
        val = getattr(cmath, name)(z)                    # the side given by the sign of zero
        close(readings(getattr(ec, name)(F)), (val, g, p, a), rtol=1e-13, atol=1e-16)
    c = 1 / 3
    with mp.workdps(40):
        w = mp.mpc(-2.0, 0.0) if sigma > 0 else mp.conj(mp.mpc(-2.0, 0.0))
        base = mp.mpf(2) ** c * mp.expjpi(sigma * c)     # the principal value on that side
        d1 = c * base / w
        d2 = c * (c - 1) * base / w ** 2
        ref = (complex(base), float(abs(d1) ** 2 * G), complex(d1 * d1 * P), complex(d1 * A + d2 * P / 2))
    close(readings(F ** c), ref, rtol=1e-13)
    T = ec.angle(F)
    assert T.value == sigma * math.pi and T.gamma == 0.0 and T.bias == 0.0
    assert ec.log(F).value.imag == sigma * math.pi


@pytest.mark.parametrize("fn", [ec.log, ec.sqrt, ec.angle, lambda F: F ** 0.5, lambda F: F ** (0.25 + 1j)])
def test_on_the_cut_the_table_of_refusals(fn):
    m = ec.Model(order=2)
    u = m.input(-2.0, std=0.1, bias=0.0)
    x = m.input(0.0, std=1.0, bias=0.0)
    y = m.input(0.0, std=1.0, bias=0.0)
    z = m.input(0.0, std=0.0, bias=1.0)
    h = m.input(0.5, std=0.1, bias=0.0)
    xb = m.input(0.0, std=1.0, bias=0.3)                 # a sharp and a bias: the sharp decides
    for v in (x, xb):
        with pytest.raises(ec.NonDifferentiableError, match="carries an error"):
            fn(ec.complex_quantity(u, v))
    with pytest.raises(ec.NonFiniteError):
        fn(ec.complex_quantity(u, z))
    for v in (x ** 3, x - x, x * x - y * y):
        with pytest.raises(ec.NonDifferentiableError, match="constan"):
            fn(ec.complex_quantity(u, v))
    with pytest.raises(ec.NonDifferentiableError, match="branch cut"):
        ec.complex_quantity(u, x) ** h                   # F ** H passes by log F


def test_off_the_cut_no_warning_and_no_refusal():
    m = ec.Model(order=2)
    u = m.input(-2.0, std=0.1, bias=0.0)
    x = m.input(0.0, std=1.0, bias=0.0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for v in (x + 1e-300, x - 1e-300):
            L = ec.log(ec.complex_quantity(u, v))
            close(L.value, complex(math.log(2.0), math.copysign(math.pi, v.value)))
            close(L.hermitian_gamma, 1.01 / 4)


# --- zero ---------------------------------------------------------------------------------------------------------------

def test_at_zero():
    m = ec.Model(order=2)
    c = m.input(0.0, std=0.0)
    x = m.input(0.0, std=1.0, bias=0.0)
    h = m.input(0.5, std=0.1, bias=0.0)
    for s in (0.0, -0.0):
        F0 = ec.complex_quantity(c, s)
        for fn in (ec.log, ec.angle, lambda F: F ** 0.5, lambda F: F ** h):
            with pytest.raises(ec.DomainError):
                fn(F0)
        S = ec.sqrt(F0)
        assert S.value == 0 and math.copysign(1.0, S.value.imag) == math.copysign(1.0, s)
        assert S.real == 0 and S.imag == 0 and not S.real._d and not S.imag._d
    for F in (ec.complex_quantity(x, 0.0), ec.complex_quantity(c, x), ec.complex_quantity(x, x) ** 2,
              ec.complex_quantity(x ** 3, 0.0)):
        for fn in (ec.log, ec.sqrt, ec.angle, lambda F: F ** 0.5, lambda F: F ** h):
            with pytest.raises(ec.DomainError):
                fn(F)
    for fn in (lambda: 0 ** ec.complex_quantity(x, 1.0), lambda: 0j ** x, lambda: (0 + 0j) ** h):
        with pytest.raises(ec.DomainError):
            fn()


# --- stable values ------------------------------------------------------------------------------------------------------

def test_log_near_the_unit_circle_and_far_from_it():
    m = ec.Model(order=2)
    t = m.input(0.0, std=1e-3, bias=0.0)
    with mp.workdps(50):
        for z in (complex(1.0, 2.0 ** -30), complex(math.cos(0.3), math.sin(0.3)), complex(0.6, 0.8),
                  complex(1e300, 1e300), complex(1e-140, -3e-140), complex(-1.7e308, 1.7e308)):
            L = ec.log(ec.complex_quantity(z.real + t, z.imag))
            ref = complex(mp.log(mp.mpc(z.real, z.imag)))
            assert abs(L.value.real - ref.real) <= 2 * math.ulp(abs(ref.real)) + 1e-300
            assert L.value.imag == math.atan2(z.imag, z.real)


def test_exp_beyond_the_overflow_of_the_modulus():
    m = ec.Model(order=2)
    u = m.input(0.0, std=1e-160, bias=0.0)              # G = |e^z|² 1e-320 stays finite
    with mp.workdps(40):
        for z in (complex(710.0, math.pi / 4), complex(709.9, 0.8), complex(-740.0, 1.0)):
            E = ec.exp(ec.complex_quantity(z.real + u, z.imag))
            ref = mp.exp(mp.mpc(z.real, z.imag))
            close(E.value, complex(ref), rtol=1e-14)
            close(E.hermitian_gamma, float(abs(ref) ** 2 * mp.mpf(1e-160) ** 2), rtol=1e-13)
    with pytest.raises(ec.NonFiniteError):
        ec.exp(ec.complex_quantity(720.0 + u, 0.5))


def test_tanh_and_tan_of_large_arguments():
    """tanh(20 + 0.5i): sech² from 4w/(1 + w)² (1 − tanh² is 0 in floats); tanh(800 + i) = 1; tan(1 − 800i) = −i."""
    m = ec.Model(order=2)
    u = m.input(0.0, std=1.0, bias=0.0)
    for z in (complex(20.0, 0.5), complex(-35.0, -2.0), complex(0.4, 0.9)):
        H = ec.tanh(ec.complex_quantity(z.real + u, z.imag))
        val, G, P, A = expected(*MP["tanh"], z, 1.0, 1.0, 0.0)
        close(readings(H), (val, G, P, A), rtol=1e-12)
        T = ec.tan(ec.complex_quantity(-z.imag, z.real + u))     # tan(iz) = i tanh z
        close(T.value, 1j * val, rtol=1e-14)
        close(T.hermitian_gamma, G, rtol=1e-12)
    close(ec.tanh(ec.complex_quantity(800.0 + u, 1.0)).value, 1.0)
    close(ec.tan(ec.complex_quantity(1.0, -800.0 + u)).value, -1j)


@pytest.mark.parametrize("y", [0.1, 1.5])
@pytest.mark.parametrize("name", ["exp", "sinh", "cosh"])
def test_large_arguments_with_an_error_on_both_parts(name, y):
    # the cross term of φ″ (|φ″| ≥ 2^1023) stays finite (it gave inf·0 = NaN in the bias): tour 1, B1
    m = ec.Model(order=2)
    p, q = m.input(0.0, std=1e-160), m.input(0.0, std=1e-160)
    x = 709.1 if name == "exp" else 710.4    # |φ″| above 2^1023 in its real (y = 0.1) or imaginary (y = 1.5) part
    H = getattr(ec, name)(ec.complex_quantity(x + p, y + q))
    ref = getattr(mp, name)(mp.mpc(x, y))
    assert max(abs(ref.real), abs(ref.imag)) > 2.0 ** 1023
    assert abs(complex(H.value) - complex(ref)) <= 1e-15 * abs(ref)
    d1 = ref if name == "exp" else getattr(mp, "cosh" if name == "sinh" else "sinh")(mp.mpc(x, y))
    assert math.isclose(H.hermitian_gamma, float(abs(d1) ** 2 * mp.mpf("2e-320")), rel_tol=1e-13)
    assert H.bias == 0
    with pytest.raises(ec.NonFiniteError, match="Γ"):    # a Γ beyond the floats is refused as such
        u, v = m.input(0.0, std=1e-3), m.input(0.0, std=1e-3)
        getattr(ec, name)(ec.complex_quantity(x + u, y + v)).hermitian_gamma


def _bias_oracle(name, z, gu, gv, guv):
    """A′ = ½φ″P (no input bias), P = Γ[U] − Γ[V] + 2iΓ[U, V], with mpmath at 60 digits (the Γ given as floats,
    their difference exact); S34 (C2 of the review): computed off the working precision of 53 bits."""
    with mp.workdps(60):
        w = mp.mpc(z.real, z.imag)
        f2 = {"exp": mp.exp, "sinh": mp.sinh, "cosh": mp.cosh}[name](w)
        return complex(f2 * mp.mpc(mp.mpf(gu) - mp.mpf(gv), 2 * mp.mpf(guv)) / 2)


def _close_parts(a, ref, ulps=2.0):
    """Each part of a within ``ulps`` units of abs(½φ″P), checked part by part (a mixed error: a part much smaller than
    the modulus comes from two terms of that modulus that cancel, each rounded at its own scale)."""
    for x, r in ((a.real, ref.real), (a.imag, ref.imag)):
        assert abs(x - r) <= ulps * 2.0 ** -52 * abs(ref), (a, ref)


@pytest.mark.parametrize("name", ["exp", "sinh", "cosh"])
def test_large_curvature_with_correlated_parts(name):
    # tour 2: a cross term Γ[U, V] beyond 2^1023 (B1) and a partial sum of the curvature beyond the floats (B2); the
    # halves are summed, the bias is the float of ½φ″P
    m = ec.Model(order=2)
    s = 1.3e154 if name == "exp" else 1e154      # the bias itself a float (|A| up to 1.4e308)
    x = m.input(0.0, std=s)
    H = getattr(ec, name)(ec.complex_quantity(x - 1.0, x + 0.5))
    ref = _bias_oracle(name, complex(-1.0, 0.5), s * s, s * s, s * s)
    _close_parts(complex(H.bias), ref)
    m = ec.Model(order=2)
    x = m.input(0.0, std=1.0)
    z = complex(709.5 if name == "exp" else 710.2, 0.7)
    H = getattr(ec, name)(ec.complex_quantity(z.real + x, z.imag + 0.5 * x))
    ref = _bias_oracle(name, z, 1.0, 0.25, 0.5)
    _close_parts(complex(H.bias), ref)
    # correlated parts at a moderate point: the same A as the plain formula
    m = ec.Model(order=2)
    x, q = m.input(0.0, std=0.3, bias=0.01), m.input(0.0, std=0.2)
    H = getattr(ec, name)(ec.complex_quantity(0.4 + x, -0.3 + 0.7 * x + q))
    w = mp.mpc(0.4, -0.3)
    f1 = {"exp": mp.exp, "sinh": mp.cosh, "cosh": mp.sinh}[name](w)
    ref = complex(f1 * mp.mpc(0.01, 0.007)) + _bias_oracle(name, complex(0.4, -0.3), 0.09, 0.49 * 0.09 + 0.04, 0.063)
    assert abs(complex(H.bias) - ref) <= 4e-16 * abs(ref)


@pytest.mark.parametrize("name", ["sin", "cos"])
def test_large_imaginary_arguments_with_an_error_on_both_parts(name):
    m = ec.Model(order=2)
    p, q = m.input(0.0, std=1e-160), m.input(0.0, std=1e-160)
    H = getattr(ec, name)(ec.complex_quantity(0.1 + p, 709.1 + q))
    ref = getattr(mp, name)(mp.mpc(0.1, 709.1))
    assert abs(complex(H.value) - complex(ref)) <= 1e-15 * abs(ref)
    assert H.bias == 0


def test_tan_on_the_real_axis_at_the_float_of_a_pole_is_refused():
    # tour 1, B2: the one exception to the rule of the real axis, named in docs/api.md (the real tan computes there)
    m = ec.Model(order=2)
    x = m.input(math.pi / 2, std=1e-3, bias=0.0)
    assert math.isfinite(ec.tan(x).value)
    for z in (ec.complex_quantity(x, 0.0), ec.complex_quantity(x * 0.0 + math.pi / 2, 0.0)):
        with pytest.raises(ec.DomainError, match="pole"):
            ec.tan(z)
    with pytest.raises(ec.DomainError, match="pole"):
        ec.tanh(ec.complex_quantity(0.0, x))


@pytest.mark.parametrize("k", [0, 1, -1, 7, -40])
def test_poles_of_tan_and_tanh(k):
    """A nominal value within one ulp of (k + ½)π is the pole (refused); the next float below the float nearest to it,
    further than one ulp, is computed."""
    p = math.fsum([(k + 0.5) * math.pi, (k + 0.5) * 1.2246467991473532e-16])   # (k + ½)π to about one ulp
    m = ec.Model(order=2)
    x = m.input(0.0, std=0.1, bias=0.0)
    y = m.input(0.0, std=0.1, bias=0.0)                  # an imaginary part of value 0 that carries an error
    with pytest.raises(ec.DomainError, match="pole"):
        ec.tan(ec.complex_quantity(p + x, y))
    with pytest.raises(ec.DomainError, match="pole"):
        ec.tanh(ec.complex_quantity(x, p))
    q = p
    for _ in range(4):
        q = math.nextafter(q, 0.0)
    T = ec.tan(ec.complex_quantity(q + x, y))
    assert math.isfinite(T.value.real) and abs(T.value.real) > 1e12
    with pytest.raises(ec.DomainError, match="pole"):      # on the real axis too
        ec.tan(ec.complex_quantity(p + x, 0.0))
    T = ec.tan(ec.complex_quantity(q + x, 0.0))
    assert T.real.value == ec.tan(q + x).value


# --- powers -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("c", [0.5, -1.25, 1 / 3, 0.5 + 0.25j, -2j, 2.5 + 0j])
def test_constant_powers_follow_I6(c):
    z = 1 - 2j
    m, F = shared(z)
    with mp.workdps(40):
        cc = mp.mpc(c)
        f = (lambda w: mp.power(w, cc), lambda w: cc * mp.power(w, cc - 1), lambda w: cc * (cc - 1) * mp.power(w, cc - 2))
    close(readings(F ** c), expected(*f, z, 7.0, 3 + 2j, 0.75 + 0.75j), rtol=1e-12)
    close(readings(np.power(F, c)), readings(F ** c), rtol=0)


def test_positive_real_axis_with_a_real_exponent_is_the_real_power():
    m = ec.Model(order=2)
    x = m.input(2.0, std=0.1, bias=0.01)
    for s in (0.0, -0.0):
        H = ec.complex_quantity(x, s) ** 0.75
        assert H.real == x ** 0.75 and H.imag == 0 and not H.imag._d
        assert math.copysign(1.0, H.value.imag) == math.copysign(1.0, s)
    H = ec.complex_quantity(x, 0.0) ** -0.75
    assert math.copysign(1.0, H.value.imag) == -1.0      # Im (x + i0)^c ≈ c x^(c−1)·(+0), c < 0


def test_quantity_exponent_and_reflected_powers():
    """F ** H, x ** F and c ** H against exp(H log F) written by hand (I6 on log, then the product, then exp)."""
    m = ec.Model(order=2)
    u = m.input(1.0, std=0.1, bias=0.0)
    h = m.input(2.0, std=0.2, bias=0.0)
    F = ec.complex_quantity(u, 1.0)
    L = cmath.log(1 + 1j)
    dh = 2j * L
    close(readings(F ** h), (2j, 0.08 + 0.04 * abs(dh) ** 2, 0.08j + 0.04 * dh * dh, 0.01 + 0.02 * 2j * L * L))
    assert F ** h != F ** 2
    R = (-2.0) ** ec.complex_quantity(h, 0.0)            # log(−2) = log 2 + iπ (the upper side, as Python)
    lc = complex(math.log(2.0), math.pi)
    close(readings(R), ((-2.0 + 0j) ** 2, 0.04 * abs(4 * lc) ** 2, 0.04 * (4 * lc) ** 2, 0.02 * 4 * lc * lc), rtol=1e-12)
    X = u ** ec.complex_quantity(h, 1.0)                 # exp((h + i) log u), u > 0
    close(X.value, 1.0, rtol=1e-15)
    close(X.hermitian_gamma, 0.01 * abs(2.0 + 1j) ** 2, rtol=1e-12)


def test_angle_of_numbers_quantities_and_arrays():
    m = ec.Model(order=2)
    x = m.input(-3.0, std=0.1, bias=0.0)
    T = ec.angle(x)
    assert T.value == math.pi and T.gamma == 0.0
    assert ec.angle(1j) == np.angle(1j) and np.all(ec.angle(np.array([1j, -1.0])) == np.angle(np.array([1j, -1.0])))
    A = ec.angle(ec.array([x, -x]))                         # S34 (D16): element by element, a real array
    assert type(A).__name__ == "QuantityArray" and list(A.values) == [math.pi, 0.0]
    with pytest.raises(ec.InputError):
        ec.angle("1")
