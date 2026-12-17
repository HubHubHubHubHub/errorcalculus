"""Complex quantities, second part: the arithmetic (+, −, ×, /, integer powers, conjugate, modulus, abs2), the summary,
the routing of the operators and of the NumPy functions, and the equality.

Oracles independent of the representation: closed forms written in the docstrings, and SymPy in exact rational
arithmetic (the inputs have dyadic values, standard deviations and biases, so that each input is an exact affine
function of its sources; Γ, the pseudo-variance P and A are obtained by differentiating the composed expression).
"""
import cmath
import math
import pickle
import random
import warnings
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec

EPS = 2.0 ** -52


def close(a, b, rtol=1e-12, atol=0.0):
    np.testing.assert_allclose(np.asarray(a, dtype=complex), np.asarray(b, dtype=complex), rtol=rtol, atol=atol)


def kind(o):
    return type(o).__name__


def readings(F):
    return F.value, F.hermitian_gamma, F.pseudo_gamma, F.bias


def shared_pair(order=2, bb=False):
    """F = (1 + 2a + b) + i(2 + a − b), H = (a − b) + i(1 + a + 2b) on two unit sources of biases 0.5 and −0.25:
    S_F = (2+i, 1−i), F = 1+2i, G = 7, P = 3+2i, A = 0.75+0.75i; S_H = (1+i, −1+2i), H = i, G = 7, P = −3−2i,
    A = 0.75; Γ(F, H) = S_F·S_H = 2+6i."""
    m = ec.Model(order=order, bias_breakdown=bb)
    a = m.input(0.0, std=1.0, name="a", **({} if order == 1 else {"bias": 0.5}))
    b = m.input(0.0, std=1.0, name="b", **({} if order == 1 else {"bias": -0.25}))
    return m, a, b, ec.complex_quantity(1 + 2 * a + b, 2 + a - b), ec.complex_quantity(a - b, 1 + a + 2 * b)


# --- closed forms -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, op, expected", [
    ("sum", lambda F, H: F + H, (1 + 3j, 14.0, 4 + 12j, 1.5 + 0.75j)),
    ("product", lambda F, H: F * H, (-2 + 1j, 46.0, -6 - 28j, 2 + 8.25j)),
    ("quotient", lambda F, H: F / H, (2 - 1j, 38.0, 34 + 12j, 11.5 + 7.75j)),
    ("square", lambda F, H: F ** 2, ((1 + 2j) ** 2, 4 * 5 * 7.0, (2 + 4j) ** 2 * (3 + 2j),
                                     (2 + 4j) * (0.75 + 0.75j) + (3 + 2j))),
    ("inverse", lambda F, H: 1 / F, (1 / (1 + 2j), 7 / 25, (3 + 2j) / (1 + 2j) ** 4,
                                     -(0.75 + 0.75j) / (1 + 2j) ** 2 + (3 + 2j) / (1 + 2j) ** 3)),
    ("conjugate", lambda F, H: F.conjugate(), (1 - 2j, 7.0, 3 - 2j, 0.75 - 0.75j)),
    ("number times", lambda F, H: (2 - 1j) * F, ((2 - 1j) * (1 + 2j), 35.0, (2 - 1j) ** 2 * (3 + 2j),
                                                 (2 - 1j) * (0.75 + 0.75j))),
])
def test_closed_forms(name, op, expected):
    """Square: A[F²] = 2F A + P (I6 with φ = z²); inverse: φ′ = −1/z², φ″ = 2/z³; a constant factor c: G·|c|², P·c²."""
    m, a, b, F, H = shared_pair()
    close(readings(op(F, H)), expected, atol=1e-14)


def test_modulus_and_abs2():
    """|F| = hypot(U, V) (I7): Γ = ½G + ½Re(z̄²P)/|z|² = 3.4; |F|² (I2, I3): Γ = 2|z|²G + 2Re(z̄²P) = 68,
    A = 2Re(z̄A) + G = 11.5."""
    m, a, b, F, H = shared_pair()
    r = abs(F)
    assert kind(r) == "Quantity" and r == ec.hypot(F.real, F.imag)
    close(r.gamma, 3.4)
    I = ec.abs2(F)
    close((I.value, I.gamma, I.bias), (5.0, 68.0, 11.5))
    assert ec.abs2(2.0) == 4.0 and ec.abs2(3 + 4j) == 25.0 and ec.abs2(a) == a * a


# --- an exact oracle: SymPy on rationals ------------------------------------------------------------------------------

sp = pytest.importorskip("sympy")


class _Case:
    """Random compositions computed twice: by the library, and by SymPy on exact rationals. Each input coordinate is
    value + Σ_k L_ck ξ_k + b_c t; then Γ-like readings come from ∂/∂ξ_k and A = ∂/∂t + ½ Σ_k ∂²/∂ξ_k² at 0."""

    def __init__(self, rng, order, bb):
        self.order = order
        self.m = ec.Model(order=order, bias_breakdown=bb)
        self.xi = sp.symbols("xi0:6", real=True)
        self.t = sp.Symbol("t", real=True)
        self.nsrc = 0
        self.leaves = []                       # (library object, sympy expression)
        for i in range(3):
            v, s = self._dyadic(rng, 3), self._dyadic(rng, 1, positive=True)
            b = self._dyadic(rng, 1) if order == 2 else None
            kw = {} if b is None else {"bias": b}
            x = self.m.input(v, std=s, name=f"x{i}", **kw)
            k = self._source()
            e = sp.Rational(v) + sp.Rational(s) * self.xi[k] + (sp.Rational(b) * self.t if b else 0)
            self.leaves.append((x, e))
        # a complex input: its factor is read back from the model (floats are exact rationals)
        z = complex(self._dyadic(rng, 2), self._dyadic(rng, 2))
        G = self._dyadic(rng, 1, positive=True)
        p = complex(self._dyadic(rng, 1), self._dyadic(rng, 1)) * G / 4
        bz = complex(self._dyadic(rng, 1), self._dyadic(rng, 1)) if order == 2 else None
        kw = {} if bz is None else {"bias": bz}
        Z = self.m.complex_input(z, variance=G, pseudo_variance=p, name="z", **kw)
        L = self.m.factor("z")
        ks = [self._source() for _ in range(L.shape[1])]
        parts = []
        for row, val, bias in ((0, z.real, None if bz is None else bz.real), (1, z.imag, None if bz is None else bz.imag)):
            e = sp.Rational(val) + sum(sp.Rational(float(L[row, j])) * self.xi[ks[j]] for j in range(L.shape[1]))
            if bias:
                e += sp.Rational(bias) * self.t
            parts.append(e)
        self.leaves.append((Z, parts[0] + sp.I * parts[1]))
        x0, x1 = self.leaves[0], self.leaves[1]
        self.leaves.append((ec.complex_quantity(x0[0], x1[0]), x0[1] + sp.I * x1[1]))
        self.leaves.append((ec.complex_quantity(x1[0], -0.5), x1[1] - sp.I / 2))

    def _source(self):
        self.nsrc += 1
        return self.nsrc - 1

    @staticmethod
    def _dyadic(rng, scale, positive=False):
        v = rng.randint(1 if positive else -8 * scale, 8 * scale) / 8
        return float(v if v or positive else 0.25)

    def draw(self, rng, depth):
        if depth == 0 or rng.random() < 0.25:
            r = rng.random()
            if r < 0.7:
                return rng.choice(self.leaves)
            if r < 0.85:
                c = self._dyadic(rng, 2)
                return c, sp.Rational(c)
            c = complex(self._dyadic(rng, 2), self._dyadic(rng, 2))
            return c, sp.Rational(c.real) + sp.I * sp.Rational(c.imag)
        op = rng.choice(["add", "sub", "mul", "mul", "div", "pow", "conj", "neg"])
        a = self.draw(rng, depth - 1)
        if op in ("conj", "neg"):
            if not isinstance(a[0], ec.ComplexQuantity):
                return a
            return (a[0].conjugate(), sp.conjugate(a[1])) if op == "conj" else (-a[0], -a[1])
        if op == "pow":
            if not isinstance(a[0], ec.ComplexQuantity):
                return a
            k = rng.choice([-2, -1, 0, 2, 3])
            return a[0] ** k, a[1] ** k
        b = self.draw(rng, depth - 1)
        if op == "div":
            return a[0] / b[0], a[1] / b[1]
        f = {"add": lambda u, v: u + v, "sub": lambda u, v: u - v, "mul": lambda u, v: u * v}[op]
        return f(a[0], b[0]), f(a[1], b[1])

    def oracle(self, e):
        zero = {s: 0 for s in (*self.xi, self.t)}
        val = complex(sp.N(e.subs(zero), 30))
        d1 = [sp.diff(e, s) for s in self.xi[:self.nsrc]]
        g1 = [complex(sp.N(d.subs(zero), 30)) for d in d1]
        G = sum(abs(d) ** 2 for d in g1)
        P = sum(d * d for d in g1)
        A = None
        if self.order == 2:
            A = complex(sp.N((sp.diff(e, self.t) + sum(sp.diff(d, s) for d, s in zip(d1, self.xi)) / 2).subs(zero), 30))
        return val, G, P, A, g1


@pytest.mark.parametrize("order, bb", [(1, False), (2, False), (2, True)])
def test_random_compositions_against_sympy(order, bb):
    rng = random.Random(3200 + 10 * order + bb)
    case = _Case(rng, order, bb)
    done = 0
    while done < 12:
        q, e = case.draw(rng, 3)
        if not isinstance(q, ec.ComplexQuantity):
            continue
        try:
            val, G, P, A, g1 = case.oracle(e)
        except (ZeroDivisionError, TypeError, ValueError):
            continue
        if not all(map(math.isfinite, (abs(val), G, abs(P)))) or abs(val) > 1e12:
            continue
        done += 1
        # the scale of the terms: an error relative to it (mixed error), not to a reading that cancels
        scale = max(1.0, abs(val), G)
        close(q.value, val, rtol=1e-11, atol=1e-11 * scale)
        close(q.hermitian_gamma, G, rtol=1e-11, atol=1e-11 * scale)
        close(q.pseudo_gamma, P, rtol=1e-11, atol=1e-11 * scale)
        assert abs(q.pseudo_gamma) <= q.hermitian_gamma * (1 + 4 * EPS) + 1e-300          # (I1)
        if order == 2:
            close(q.bias, A, rtol=1e-10, atol=1e-10 * scale)
            if bb:
                parts = ec.contributions(q.real, kind="bias"), ec.contributions(q.imag, kind="bias")
                close(sum(parts[0].values()) + 1j * sum(parts[1].values()), q.bias, rtol=1e-10, atol=1e-10 * scale)
        else:
            with pytest.raises(ec.FirstOrderError):
                q.bias


@pytest.mark.parametrize("order", [1, 2])
def test_identities_I2_to_I5_against_sympy(order):
    """(I2) A[|F|²] = 2Re(F̄A) + G; (I3) Γ[|F|²] = 2|F|²G + 2Re(F̄²P); (I4) a rotation λ = e^{iθ}: G, λ²P, λA
    (λ rounded: |λ|² ≠ 1 by an ulp, so G·|λ|²); (I5) conjugation: G, P̄, Ā. G, P, A are the oracle's."""
    rng = random.Random(3210 + order)
    case = _Case(rng, order, False)
    done = 0
    while done < 8:
        q, e = case.draw(rng, 2)
        if not isinstance(q, ec.ComplexQuantity):
            continue
        try:
            z, G, P, A, _ = case.oracle(e)
        except (ZeroDivisionError, TypeError, ValueError):
            continue
        if abs(z) > 1e6:
            continue
        done += 1
        scale = max(1.0, abs(z) ** 2, G)
        I = ec.abs2(q)
        close(I.gamma, 2 * abs(z) ** 2 * G + 2 * (z.conjugate() ** 2 * P).real, rtol=1e-10, atol=1e-10 * scale ** 2)
        lam = cmath.exp(0.7j)
        R = lam * q
        close((R.hermitian_gamma, R.pseudo_gamma), (abs(lam) ** 2 * G, lam * lam * P), rtol=1e-10, atol=1e-10 * scale)
        C = q.conjugate()
        close((C.hermitian_gamma, C.pseudo_gamma), (G, P.conjugate()), rtol=1e-11, atol=1e-11 * scale)
        if order == 2:
            close(I.bias, 2 * (z.conjugate() * A).real + G, rtol=1e-10, atol=1e-10 * scale)
            close(R.bias, lam * A, rtol=1e-10, atol=1e-10 * scale)
            close(C.bias, A.conjugate(), rtol=1e-11, atol=1e-11 * scale)


def test_the_pair_is_the_real_computation():
    """G64: each part of a result is the real engine's computation of the same expression in U and V."""
    m, a, b, F, H = shared_pair()
    U, V, X, Y = F.real, F.imag, H.real, H.imag
    P = F * H
    assert P.real == U * X - V * Y and P.imag == U * Y + V * X
    S = F + H
    assert S.real == U + X and S.imag == V + Y
    C = F.conjugate()
    assert C.real == U and C.imag == -V
    assert ec.abs2(F) == U * U + V * V


# --- division ---------------------------------------------------------------------------------------------------------

def test_division_witnesses():
    """(0 + 10³⁰⁸i)/(10²⁰⁰ + 10⁻²⁰⁰i) = 10⁻²⁹² + 10¹⁰⁸i (Smith's method alone: a zero real part); X/X = 1 at
    10³⁰⁸(1 + i), with a null error; a real divisor: part by part."""
    m = ec.Model(order=2)
    x = m.input(0.0, std=1.0, bias=0.0)
    q = ec.complex_quantity(x, 1e308) / (1e200 + 1e-200j)
    close(q.value, 1e-292 + 1e108j)
    close(list(q.real.sharp.values()), [1e-200])                       # Re(1/c)·x♯; Im(1/c) = −10⁻⁶⁰⁰ underflows
    u = m.input(1e308, std=1e300, bias=0.0)
    v = m.input(1e308, std=1e300, bias=0.0)
    X = ec.complex_quantity(u, v)
    r = X / X
    close(r.value, 1.0)
    assert r.hermitian_gamma < 1e-40 and abs(r.bias) < 1e-40
    D = X / 2.0
    assert D.real == u / 2.0 and D.imag == v / 2.0
    E = X / u
    assert E.real == u / u and E.imag == v / u


def test_robust_division_of_numbers_against_fractions():
    """The value of a quotient: within 3ε of |q| (componentwise error) over magnitudes 10^±300, against exact
    rationals."""
    from errorcalculus._complex import _cdiv
    rng = random.Random(32)
    worst = 0.0
    for _ in range(3000):
        a, b, c, d = (rng.uniform(-1, 1) * 10.0 ** rng.randint(-300, 300) for _ in range(4))
        if c == 0.0 and d == 0.0:
            continue
        q = _cdiv(a, b, c, d)
        A, B, Cc, Dd = map(Fraction, (a, b, c, d))
        den = Cc * Cc + Dd * Dd
        er, ei = (A * Cc + B * Dd) / den, (B * Cc - A * Dd) / den
        mod2 = er * er + ei * ei
        if not (Fraction(10) ** -580 < mod2 < Fraction(10) ** 600):
            continue                                   # the quotient itself under- or overflows
        err2 = max((Fraction(q.real) - er) ** 2, (Fraction(q.imag) - ei) ** 2)
        worst = max(worst, math.sqrt(err2 / mod2))
    assert worst <= 3 * EPS


def test_division_by_zero_is_a_domain_error():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    y = m.input(2.0, std=0.1, bias=0.0)
    F = ec.complex_quantity(x, y)
    Z = ec.complex_quantity(x - 1.0, 0.0)
    for op in (lambda: F / Z, lambda: F / 0j, lambda: F / 0.0, lambda: F / (x - 1.0), lambda: (1 + 1j) / Z,
               lambda: y / Z, lambda: 1j / (x - 1.0), lambda: Z ** -1, lambda: Z ** -3):
        with pytest.raises(ec.DomainError) as info:
            op()
        assert not isinstance(info.value, ZeroDivisionError)


# --- powers -----------------------------------------------------------------------------------------------------------

def test_integer_powers():
    """(1+i)^100 = −2^50 exactly (every step of the iterated squaring is exact); exponents 2, 2.0, 2+0j, np.int64(2)
    the same; F**1 is F; F**0 the constant 1, also at 0 (and A = 0)."""
    m = ec.Model(order=2)
    u = m.input(1.0, std=0.1, bias=0.0)
    v = m.input(1.0, std=0.1, bias=0.0)
    F = ec.complex_quantity(u, v)
    assert (F ** 100).value == complex(-2.0 ** 50, 0.0)
    close((F ** 100).hermitian_gamma, abs(100 * (1 + 1j) ** 99) ** 2 * 0.02)
    for k in (2, 2.0, 2 + 0j, np.int64(2), np.float64(2.0), np.complex128(2)):
        assert F ** k == F * F
    assert F ** 1 is F
    Z = ec.complex_quantity(u - 1.0, 0.0)
    assert Z ** 0 == 1 and (Z ** 0).bias == 0
    close(readings(Z ** 2), (0.0, 0.0, 0.0, 0.01))
    close(readings(F ** -1), readings(1 / F), rtol=1e-15)


def test_powers_of_every_kind_compute_and_a_modulus_is_refused():
    """S33: the non-integer, quantity and reflected powers compute (exp(· log ·)); pow with a modulus is refused."""
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    F = ec.complex_quantity(x, 1.0)
    for op in (lambda: F ** 0.5, lambda: F ** (1 + 1j), lambda: F ** x, lambda: F ** F, lambda: 2 ** F,
               lambda: (1 + 1j) ** x, lambda: x ** 2j, lambda: x ** F):
        assert kind(op()) == "ComplexQuantity"
    with pytest.raises(ec.UnsupportedOperationError):
        pow(F, 2, 3)
    with pytest.raises(ec.DomainError):
        F ** math.inf
    R = x ** (2 + 0j)
    assert kind(R) == "ComplexQuantity" and R.real == x ** 2 and R.imag == 0 and not math.copysign(1, R.value.imag) < 0


# --- mixed operands, routing, refusals --------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["ignore", "error"])
def test_routing(mode):
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0, name="x")
    y = m.input(2.0, std=0.2, bias=0.0, name="y")
    with warnings.catch_warnings():
        warnings.simplefilter(mode)
        F = x + 1j * y
        assert F == ec.complex_quantity(x, y)
        close((F.hermitian_gamma, F.pseudo_gamma), (0.05, -0.03))
        for expr, value in ((lambda: x * 1j, 1j), (lambda: 1j * x, 1j), (lambda: x + (2 - 1j), 3 - 1j),
                            (lambda: (2 - 1j) - x, 1 - 1j), (lambda: 1j / x, 1j), (lambda: x * (1 + 0j), 1.0),
                            (lambda: x * np.complex128(1j), 1j), (lambda: np.complex128(1j) * x, 1j),
                            (lambda: np.multiply(x, 1j), 1j), (lambda: x * np.array(1j), 1j),
                            (lambda: np.add(F, 1.0), 2 + 2j), (lambda: np.true_divide(F, 2j), 1 - 0.5j),
                            (lambda: np.negative(F), -1 - 2j), (lambda: np.conj(F), 1 - 2j),
                            (lambda: np.square(F), (1 + 2j) ** 2), (lambda: np.reciprocal(F), 1 / (1 + 2j)),
                            (lambda: np.power(F, 3), (1 + 2j) ** 3)):
            q = expr()
            assert kind(q) == "ComplexQuantity"
            close(q.value, value)
        assert kind(np.absolute(F)) == "Quantity" and np.absolute(F) == abs(F)
        assert np.equal(F, ec.complex_quantity(x, y)) and not np.not_equal(F, F)


def test_refusals_and_their_order():
    """B15: certified first (x * 1j with x of a certified model), then two models; arrays, order comparisons, the
    functions of the next lots, keyword arguments of the ufuncs: named refusals."""
    mc = ec.Model(order=2, certified=True)
    xc = mc.input(1.0, std=0.1, bias=0.0)
    m1, m2 = ec.Model(order=2), ec.Model(order=2)
    x = m1.input(1.0, std=0.1, bias=0.0)
    y = m2.input(1.0, std=0.1, bias=0.0)
    for op in (lambda: xc * 1j, lambda: 1j * xc, lambda: xc + 1j * y, lambda: np.multiply(xc, 1j), lambda: xc / 1j):
        with pytest.raises(ec.UncertifiedError):
            op()
    for op in (lambda: x * (1j * y), lambda: x + 1j * y, lambda: (1j * x) / (1j * y), lambda: (1j * x) ** 2 * y):
        with pytest.raises(ec.ModelMismatchError):
            op()
    F = 1j * x
    for op in (lambda: F + np.array([1.0, 2.0]), lambda: np.array([1.0, 2.0]) * F):        # S34: arrays
        assert type(op()).__name__ == "ComplexQuantityArray"
    for op in (lambda: F @ F,
               lambda: F < F, lambda: x < 1j, lambda: np.expm1(F), lambda: ec.erf(F), lambda: ec.log1p(F),
               lambda: np.add(F, 1.0, dtype=complex), lambda: np.add.reduce([F, F]), lambda: F // 2, lambda: F % 2):
        with pytest.raises(ec.UnsupportedOperationError):
            op()
    with pytest.raises(TypeError):
        F + "1"


def test_real_paths_keep_their_messages():
    """The order comparisons of a real quantity with a complex number keep the refusal of the real path (G62)."""
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    for op in (lambda: x < 1j, lambda: np.less(x, 1j), lambda: x >= np.complex128(1j), lambda: np.less(x, np.array(1j))):
        with pytest.raises(ec.UnsupportedOperationError, match="complex numbers are not supported"):
            op()


def test_signed_zeros():
    """Annex G of C99 for a real operand; conjugation flips the sign of a zero imaginary part; .value keeps it."""
    m = ec.Model(order=2)
    u = m.input(-1.0, std=0.1, bias=0.0)
    F = ec.complex_quantity(u, 0.0)
    for C in (F.conjugate(), np.conj(F), -F, 2.0 - F):
        assert math.copysign(1.0, C.value.imag) == -1.0
    assert math.copysign(1.0, (F + 2.0).value.imag) == 1.0
    assert math.copysign(1.0, (u - 0j).value.imag) == -1.0 and math.copysign(1.0, (u + 0j).value.imag) == 1.0
    assert math.copysign(1.0, (u * 1j).value.real) == -1.0          # u·0 with u = −1: the product of the real engine


def test_constant_parts_stay_constant():
    """A number part multiplies as a number: (x + 0i)·(x + 0i) has the imaginary part 0, a constant (it depends on no
    source), as x·0 in the real engine."""
    m = ec.Model(order=2)
    x = m.input(-2.0, std=0.1, bias=0.0)
    S = ec.complex_quantity(x, 0.0) ** 3
    assert not S.imag._d and S.imag == 0
    assert (x * 1j).real == 0 and not (x * 1j).real._d


# --- equality ---------------------------------------------------------------------------------------------------------

def test_equality():
    m, a, b, F, H = shared_pair()
    assert F == F * 1 and not (F != F * 1) and F != H
    Fx = ec.complex_quantity(a, 0.0)
    assert Fx == a and a == Fx and not (a != Fx)
    c = ec.complex_quantity(a * 0.0 + 1.0, 2.0)
    assert c == 1 + 2j and 1 + 2j == c and c == np.complex128(1 + 2j) and c != 1 + 2.5j
    assert (a * 0.0 + 1.0) == 1 + 0j and not ((a * 0.0 + 1.0) == 1 + 1j)
    m2, *_, F2, H2 = shared_pair()
    assert F != F2 and not (F == F2)
    assert ec.complex_quantity(a, 0.0) == ec.complex_quantity(a, -0.0)
    assert not (ec.complex_quantity(a, 0.0) == complex(math.nan, 0.0))


# --- summary ----------------------------------------------------------------------------------------------------------

def test_summary():
    m, a, b, F, H = shared_pair()
    s = F.summary(scale=0.01)
    assert kind(s) == "ComplexErrorSummary"
    close((s.value, s.hermitian_variance, s.pseudo_variance, s.bias, s.corrected_value),
          (1 + 2j, 0.07, 0.03 + 0.02j, 0.0075 + 0.0075j, 1.0075 + 2.0075j))
    close((s.pseudo_modulus, s.pseudo_phase), (abs(0.03 + 0.02j), cmath.phase(3 + 2j)))
    assert s.real == F.real.summary(scale=0.01) and s.imag == F.imag.summary(scale=0.01)
    assert s.order == 2 and s.assumed_zero_bias == () and "pseudo-variance" in str(s)
    m1, a1, b1, F1, H1 = shared_pair(order=1)
    s1 = F1.summary()
    assert s1.bias is None and s1.corrected_value is None and s1.order == 1
    m = ec.Model(order=2)
    z = m.complex_input(1j, variance=2.0, pseudo_variance=-1.0, name="z")          # bias assumed zero
    sz = (z * z).summary()
    assert sz.assumed_zero_bias == ("z",) and sz.pseudo_phase == cmath.phase(-4.0 * -1.0 + 0j)
    big = m.input(0.0, variance=1e308, bias=0.0)
    sb = ec.complex_quantity(big, big).summary(scale=1e-10)            # G = 2e308 beyond the range, s·G is not
    close((sb.hermitian_variance, sb.pseudo_variance), (2e298, 2e298j))
    with pytest.raises(ec.InputError):
        F.summary(scale=-1.0)


def test_summary_warns_per_part():
    """G57 (DegenerateFirstOrderWarning) of each part: F = x² + i at x = 0 (a critical point of the real part)."""
    m = ec.Model(order=2)
    x = m.input(0.0, std=1.0)
    F = ec.complex_quantity(x * x, 1.0)
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        F.summary()


def test_pickle_of_a_result():
    m, a, b, F, H = shared_pair()
    q = pickle.loads(pickle.dumps(F * H))
    close(readings(q), readings(F * H))


# --- review of the arithmetic (tour 1): extreme scales ---------------------------------------------------------------

def test_division_keeps_the_small_jets_of_a_large_dividend():
    """A1: H/(1 + 0i), H/(1 + 1e-300i) and H/(2 + 1i) keep the jets of a part far below the other part."""
    m = ec.Model(order=2)
    u = m.input(2.0 ** 600, std=0.0, name="u")
    v = m.input(0.0, std=2.0 ** -500, bias=2.0 ** -501, name="v")
    H = ec.complex_quantity(u, v)
    for d in (1 + 0j, 1 + 1e-300j, 2 + 1j):
        Q = H / d
        w = 1 / d
        close(Q.hermitian_gamma, abs(w) ** 2 * 2.0 ** -1000, rtol=1e-13)
        close(Q.bias, 1j * w * 2.0 ** -501, rtol=1e-13)
    m = ec.Model(order=2)
    u = m.input(1e200, std=0.0, name="u")
    v = m.input(0.0, std=1e-120, bias=1e-121, name="v")
    Q = ec.complex_quantity(u, v) / (1 + 0j)
    assert Q.imag.sharp == {"v": 1e-120} and Q.bias == 1e-121j


def test_negative_powers_keep_their_jets():
    """A2: (x + 0i)^-3 and F^-3 off the real axis: the jet −3F^-4·S_F, also where F^3 itself would underflow."""
    m = ec.Model(order=2)
    x = m.input(1e-60, std=1e-260, name="x")
    R = ec.complex_quantity(x, 0.0) ** -3
    close(list(R.real.sharp.values()), list((x ** -3).sharp.values()), rtol=1e-14)
    assert not R.imag._d
    y = m.input(1e-120, std=1e-300, name="y")
    F = ec.complex_quantity(x, y)
    r = abs(3 * (1 / (1e-60 + 1e-120j)) ** 4)
    close((F ** -3).hermitian_gamma, (r * 1e-260) ** 2 + (r * 1e-300) ** 2, rtol=1e-13)
    with pytest.raises(ec.NonFiniteError):                                       # B2: an overflow, not "value 0"
        ec.complex_quantity(m.input(0.5, std=0.01), 0.0) ** -3000


def test_summary_below_the_range_of_the_products():
    """A3: s·G = 1e-240 where each product of the sharp underflows (as the real summary)."""
    m = ec.Model(order=2)
    t = m.input(1.0, std=1e-170, bias=0.0, name="t")
    u = m.input(1.0, std=1e-170, bias=0.0, name="u")
    s = ec.complex_quantity(t, 0.0).summary(scale=1e100)
    close((s.hermitian_variance, s.pseudo_variance, s.real.variance), (1e-240, 1e-240, 1e-240), rtol=1e-14)
    s = ec.complex_quantity(t, u).summary(scale=1e100)
    close((s.hermitian_variance, s.pseudo_variance), (2e-240, 0.0), rtol=1e-14, atol=1e-300)


def test_review_contract_points():
    """B1 a complex number that is not finite: NonFiniteError; B3 a constant 0 over a quantity stays the constant 0;
    B4 certified first for powers; B5 the refusal of a number to a complex power is reachable."""
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    y = m.input(2.0, std=0.1, bias=0.0)
    F = ec.complex_quantity(x, y)
    for d in (complex(math.nan, 0.0), complex(0.0, math.inf), complex(1.0, math.nan)):
        with pytest.raises(ec.NonFiniteError):
            F / d
    c0 = m.input(0.0, std=0.0)
    for q in ((c0 + 0j) / y, (y + 0j) ** -1, 1j / y, ec.complex_quantity(c0, 0.0) / (y + 0j)):
        z = q.imag if q.real._v else q.real
        assert not z._d and z == 0
    assert abs((c0 + 0j) / y) == 0
    mc = ec.Model(order=2, certified=True)
    xc = mc.input(1.0, std=0.1, bias=0.0)
    for op in (lambda: xc ** (2.5 + 0j), lambda: xc ** complex(math.nan, 0.0), lambda: xc ** 2j):
        with pytest.raises(ec.UncertifiedError):
            op()
    # S33: a number to a complex power is exp(H log c); 0 ** H is refused
    assert readings(2 ** F) == readings(np.power(2, F))
    assert kind(1j ** x) == "ComplexQuantity"
    for op in (lambda: 0 ** F, lambda: 0j ** x):
        with pytest.raises(ec.DomainError):
            op()


def test_a_real_over_a_divisor_of_constant_imaginary_part_zero():
    """x/(y + 0i) and x/(2 − 0i): the real quotient, and the constant 0 x·(−d) of the real engine (Annex G: the
    imaginary part is x·(−d)/c²)."""
    m = ec.Model(order=2)
    x = m.input(-3.0, std=0.1, bias=0.0)
    y = m.input(2.0, std=0.1, bias=0.0)
    for d, dim in ((ec.complex_quantity(y, 0.0), 0.0), (2 + 0j, 0.0), (complex(2.0, -0.0), -0.0)):
        q = x / d
        assert kind(q) == "ComplexQuantity" and q.real == x / (y if not isinstance(d, complex) else 2.0)
        z = (x * math.copysign(0.0, -dim)).value
        assert not q.imag._d and q.imag == 0 and math.copysign(1.0, q.value.imag) == math.copysign(1.0, z)


# --- review of the corrections (tour 2) -------------------------------------------------------------------------------

def test_division_keeps_the_jets_of_the_divisor():
    """Tour 2, A1: the jets of the divisor (−F·S_H/H², curvature F·S_H²/H³) at |H| = 2^±300 and with a large F."""
    m = ec.Model(order=2)
    v = m.input(0.0, std=1e-170, name="v")
    Q = 1e200 / ec.complex_quantity(1e80, v)
    close((Q.hermitian_gamma, Q.imag.sharp["v"]), (1e-260, -1e-130), rtol=1e-14)
    hr = m.input(2.0 ** -300, std=2.0 ** -600, name="hr")
    close((ec.complex_quantity(hr, 2.0 ** -301) ** -1).bias, 6.283639635581093e-92 - 3.4560017995696004e-91j, rtol=1e-12)
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(0.0, std=1.0, bias=1.0, name="x")
    R = ec.complex_quantity(1e-74, 1e-188 * x) ** -1
    close((R.real.bias, math.fsum(ec.contributions(R.real, kind="bias").values())), (-1e-154, -1e-154), rtol=1e-14)


def test_division_near_the_largest_float():
    """Tour 2, A2: a finite quotient near the largest float, the dividend scaled up by the divisor's power of two."""
    m = ec.Model(order=2)
    u = m.input(math.ldexp(1.2, 714), std=1.0, name="u")
    h = complex(math.ldexp(1.99, -311), math.ldexp(1.99, -311))
    Q = u / h
    assert Q.value == u.value / h
    close(Q.real.sharp["u"], (1 / h).real, rtol=1e-15)


def test_a_constant_zero_divisor_part_keeps_its_groups():
    """Tour 2, A3: the groups of an assumed zero bias carried by a constant 0 imaginary part of the divisor."""
    m = ec.Model(order=2)
    p, q = m.correlated([1.0, 2.0], std=[0.1, 0.1], corr=[[1, .5], [.5, 1]], group="g")
    x = m.input(3.0, std=0.1, bias=0.0)
    y = m.input(2.0, std=0.1, bias=0.0)
    H = ec.complex_quantity(y, (p ** 0) * 0.0)
    for r in (ec.complex_quantity(x, 1.0) / H, x / H, H ** -1, H ** -2, H ** 3, ec.complex_quantity(x, 1.0) * H):
        assert r.summary().assumed_zero_bias == ("g",)


def test_the_value_of_a_negative_power():
    """Tour 2 B1, tour 3 A1: the real power on the real axis; (1/F)^k elsewhere, also beyond |k| = 100 (where Python's
    complex power turns polar) and where a component of F^k is subnormal; the imaginary 0 of the real axis has the
    sign of k·x^(k−1)·(±0)."""
    import mpmath as mp
    mp.mp.dps = 50
    m = ec.Model(order=2)
    y = m.input(3.0, std=0.1, bias=0.0)
    assert (ec.complex_quantity(y, 0.0) ** -33).real == y ** -33
    w = m.input(-2.0, std=0.1, bias=0.0)
    for k, s in ((-3, -1.0), (-2, 1.0), (2, -1.0), (3, 1.0)):     # k·x^(k-1)·(+0), x = -2
        assert math.copysign(1.0, (ec.complex_quantity(w, 0.0) ** k).value.imag) == s
        assert math.copysign(1.0, (ec.complex_quantity(w, -0.0) ** k).value.imag) == -s
    for z, k in ((complex(-3.0, 1e-20), -101), (complex(2.0 ** -5, 2.0 ** -588), -100), (complex(3.0, 1.1), -17)):
        F = ec.complex_quantity(-3.0 if z.real == -3.0 else z.real, m.input(z.imag, std=z.imag / 8))
        v = (F ** k).value
        ref = mp.mpc(z.real, z.imag) ** k
        assert abs(v.real - float(ref.real)) <= 1e-13 * abs(float(ref.real))
        assert abs(v.imag - float(ref.imag)) <= 1e-13 * abs(float(ref.imag))
