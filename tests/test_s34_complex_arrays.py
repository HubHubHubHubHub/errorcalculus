"""Arrays of complex quantities (ComplexQuantityArray): structure, broadcasting, ufuncs, @, covariances, parity with
the scalar calculus (G68), refusals; and the bias of a part of a holomorphic function at a power-of-two scale."""
import math
import pickle

import mpmath as mp
import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _complex_array as CA


def shared_pair(order=2):
    """F = (1 + 2a + b) + i(2 + a - b), H = (a - b) + i(1 + a + 2b) on two shared unit sources."""
    m = ec.Model(order=order)
    a = m.input(0.0, std=1.0, name="a", **({} if order == 1 else {"bias": 0.5}))
    b = m.input(0.0, std=1.0, name="b", **({} if order == 1 else {"bias": -0.25}))
    return m, a, b, ec.complex_quantity(1 + 2 * a + b, 2 + a - b), ec.complex_quantity(a - b, 1 + a + 2 * b)


def same(p, q):
    """The same propagated data, bit for bit (value with its sign of zero, sharp, bias)."""
    return (p.value == q.value and math.copysign(1.0, p.value) == math.copysign(1.0, q.value) and p._s == q._s
            and p._a == q._a)


def same_c(F, H):
    return same(F.real, H.real) and same(F.imag, H.imag)


# --- construction -----------------------------------------------------------------------------------------------------

def test_array_separates_the_parts_before_any_conversion():
    m, a, b, F, H = shared_pair()
    A = ec.array([[F, a], [2.0, -1j]])
    assert type(A).__name__ == "ComplexQuantityArray" and A.shape == (2, 2)
    assert same_c(A[0, 0], F) and same(A[0, 1].real, a) and ec.array([F, H])[0].real is F.real
    assert list(np.signbit(A.values.imag.ravel())) == [False, False, False, True]
    assert ec.array([a, b]).__class__.__name__ == "QuantityArray"          # a real sequence stays real
    with pytest.raises(ec.InputError):
        ec.array([F, [H, H]])                                               # ragged
    with pytest.raises(ec.InputError):
        ec.array([1j, 2.0])                                                 # no quantity
    with pytest.raises(ec.NonFiniteError):
        ec.array([F, complex(math.inf, 0.0)])


def test_complex_quantity_of_arrays_broadcasts_and_keeps_signed_zeros():
    m = ec.Model(order=2)
    u = m.input_array([-1.0, -2.0], std=0.1, bias=0.0)
    A = ec.complex_quantity(u, np.array([[0.0], [-0.0]]))
    assert A.shape == (2, 2)
    assert np.signbit(A.values.imag).tolist() == [[False, False], [True, True]]
    assert ec.angle(A).values.tolist() == [[math.pi, math.pi], [-math.pi, -math.pi]]
    with pytest.raises(ec.InputError):
        ec.complex_quantity(u, np.array([0.0, 1.0, 2.0]))
    with pytest.raises(ec.InputError):
        ec.complex_quantity(u, np.array([1j, 0.0]))
    with pytest.raises(ec.ModelMismatchError):
        ec.complex_quantity(u, ec.Model(order=2).input_array([0.0, 0.0], std=1.0, bias=0.0))


def test_complex_input_array_is_atomic_and_named():
    m = ec.Model(order=2)
    Z = m.complex_input_array([[1j, 2.0]], variance=[[1.0, 4.0]], pseudo_variance=0.5j, bias=[[0.0, 1 + 1j]],
                              name="Z")
    assert Z.shape == (1, 2)
    np.testing.assert_allclose(Z.hermitian_gamma, [[1.0, 4.0]])
    np.testing.assert_allclose(Z.pseudo_gamma, [[0.5j, 0.5j]])
    np.testing.assert_allclose(Z.bias, [[0.0, 1 + 1j]])
    assert "Z[0,1].re" in m._names and "Z[0,1][0]" in m.sources
    n, names = len(m.sources), set(m._names)
    for kw in ({"variance": [1.0, 1.0], "pseudo_variance": [0.0, 2.0]}, {"variance": [1.0, -1.0], "pseudo_variance": 0},
               {"std": 1.0, "pseudo_variance": 0, "bias": [0.0, math.nan]}):
        with pytest.raises((ec.CovarianceError, ec.InputError)):
            m.complex_input_array([0j, 1j], **kw)
        assert len(m.sources) == n and set(m._names) == names
    with pytest.raises(ec.DuplicateNameError):
        m.complex_input_array([0j], variance=1.0, pseudo_variance=0.0, name="Z")
    m1 = ec.Model(order=1)
    with pytest.raises(ec.FirstOrderError):
        m1.complex_input_array([0j], variance=1.0, pseudo_variance=0.0, bias=0.0)
    mr = ec.Model(order=2, require_bias=True)
    with pytest.raises(ec.MissingBiasError):
        mr.complex_input_array([0j], variance=1.0, pseudo_variance=0.0)
    assert not mr._names


# --- parity with the scalar calculus (G68) ----------------------------------------------------------------------------

@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "pow2", "pow-2", "powh", "exp", "log", "sqrt", "tan",
                                "tanh", "abs", "abs2", "angle", "conj", "neg", "rpow"])
def test_every_element_is_the_scalar_result_bit_for_bit(op):
    m, a, b, F, H = shared_pair()
    x = a + 3.0
    E = [F, H, F * H, F - 2.5]
    A = ec.array(E)
    B = ec.array([H, F, F + H, F])
    f = {"add": lambda p, q: p + q, "sub": lambda p, q: q - p, "mul": lambda p, q: p * q, "div": lambda p, q: p / q,
         "pow2": lambda p, q: p ** 2, "pow-2": lambda p, q: p ** -2, "powh": lambda p, q: p ** x,
         "exp": lambda p, q: np.exp(p), "log": lambda p, q: ec.log(p), "sqrt": lambda p, q: np.sqrt(p),
         "tan": lambda p, q: ec.tan(p), "tanh": lambda p, q: np.tanh(p), "abs": lambda p, q: abs(p),
         "abs2": lambda p, q: ec.abs2(p), "angle": lambda p, q: ec.angle(p), "conj": lambda p, q: np.conj(p),
         "neg": lambda p, q: -p, "rpow": lambda p, q: (1 + 1j) ** p}[op]
    CA.VECTORISED = False                     # the element-by-element path: bit for bit (the vectorised one: S35)
    try:
        R = f(A, B)
    finally:
        CA.VECTORISED = True
    for k, (p, q) in enumerate(zip(E, B.tolist())):
        ref = f(p, q)
        if isinstance(ref, ec.ComplexQuantity):
            assert same_c(R[k], ref)
        else:
            assert same(R[k], ref)


def test_broadcasting_with_numbers_quantities_and_complex_numbers():
    m, a, b, F, H = shared_pair()
    A = ec.array([F, H])
    for R, refs in ((A * np.array([[1j], [2.0]]), [[F * 1j, H * 1j], [F * 2.0, H * 2.0]]),
                    (a + A, [[a + F, a + H]]), (np.array([1j, 2]) * a, [[a * 1j, a * (2 + 0j)]]),
                    (m.input_array([1.0, 2.0], std=0.1, bias=0.0) * 1j, None)):
        assert type(R).__name__ == "ComplexQuantityArray"
        if refs is not None:
            got = R.tolist() if R.ndim == 2 else [R.tolist()]
            assert all(same_c(g, r) for gr, rr in zip(got, refs) for g, r in zip(gr, rr))
    with pytest.raises(ec.InputError):
        A + ec.array([F, F, F])


def test_a_refusal_of_one_element_refuses_the_array():
    m, a, b, F, H = shared_pair()
    u = m.input(-2.0, std=0.1, bias=0.0)
    A = ec.array([F, ec.complex_quantity(u, a)])                    # the second on the cut, with an error
    with pytest.raises(ec.NonDifferentiableError):
        ec.log(A)
    with pytest.raises(ec.DomainError):
        A / ec.array([F, 0j * F])


def test_equality_element_by_element():
    m, a, b, F, H = shared_pair()
    A = ec.array([F, H])
    assert (A == ec.array([F, F])).tolist() == [True, False]
    assert (A != ec.array([F, F])).tolist() == [False, True]
    assert (A == "x").tolist() == [False, False]
    other = shared_pair()[3]
    assert (A == ec.array([other, other])).tolist() == [False, False]


# --- structure, reductions, readings ----------------------------------------------------------------------------------

def test_structure_is_that_of_the_parts():
    m, a, b, F, H = shared_pair()
    A = ec.array([[F, H, 1j], [H, F, a]])
    assert A.T.shape == (3, 2) and same_c(A.T[2, 1], A[1, 2])
    assert same_c(A.reshape(3, 2)[2, 1], A[1, 2]) and same_c(A.ravel()[4], A[1, 1])
    assert same_c(np.transpose(A)[0, 1], H) and np.reshape(A, (6,)).shape == (6,)
    assert np.concatenate([A, A], axis=1).shape == (2, 6) and np.stack([A[0], A[1]], axis=1).shape == (3, 2)
    assert np.ndim(A) == 2 and np.shape(A) == (2, 3) and np.size(A, 1) == 3
    S = np.stack([A[0], [1.0, a, 2j]])                                    # a sequence of numbers and quantities
    assert same_c(S[1, 1], ec.complex_quantity(a, 0.0))
    assert [type(r).__name__ for r in A] == ["ComplexQuantityArray"] * 2
    assert pickle.loads(pickle.dumps(A)).values.tolist() == A.values.tolist()
    assert type(ec.array([F]).reshape(())).__name__ == "ComplexQuantity"      # as the real arrays


def test_sum_mean_and_their_axes():
    m, a, b, F, H = shared_pair()
    A = ec.array([[F, H], [H, F]])
    s0 = A.sum(axis=0)
    assert same_c(s0[0], (F + H)) or s0[0] == F + H
    np.testing.assert_allclose(A.mean(axis=1).values, [(1 + 3j) / 2] * 2)
    np.testing.assert_allclose(np.sum(A).hermitian_gamma, abs(2 * (3 + 2j)) ** 2 + abs(2 * 1j) ** 2)
    with pytest.raises(ec.InputError):
        A.sum(axis=2)
    with pytest.raises(ec.UnsupportedOperationError):
        np.sum(A, keepdims=True)


def test_readings_and_covariances():
    m, a, b, F, H = shared_pair()
    A = ec.array([[F], [H]])
    np.testing.assert_allclose(A.hermitian_gamma, [[7.0], [7.0]])
    np.testing.assert_allclose(A.pseudo_gamma, [[3 + 2j], [-3 - 2j]])
    C = A.hermitian_cov()
    assert np.all(C == C.conj().T) and np.all(C.diagonal().imag == 0.0)
    np.testing.assert_allclose(C, ec.hermitian_covariance(A))
    np.testing.assert_allclose(A.pseudo_cov(), ec.pseudo_covariance(A))
    np.testing.assert_allclose(ec.hermitian_gamma(A, ec.array([H, F])), [[-2j, 7.0], [7.0, 2j]])
    np.testing.assert_allclose(ec.pseudo_gamma(A), A.pseudo_gamma)
    assert len(A.summary()) == 2 and A.summary()[0].hermitian_variance == 7.0
    m1 = shared_pair(order=1)
    with pytest.raises(ec.FirstOrderError):
        ec.array([m1[3]]).bias


def test_readings_beyond_the_floats_are_exact_or_refused():
    m = ec.Model(order=2)
    u = m.input(0.0, variance=1e308, bias=0.0)
    v = m.input(0.0, variance=1e308, bias=0.0)
    A = ec.array([ec.complex_quantity(u, v)])                      # Γ[U] + Γ[V] = 2e308: refused
    with pytest.raises(ec.NonFiniteError):
        A.hermitian_gamma
    B = ec.array([ec.complex_quantity(2 * u, 2 * u)])               # P = 0 + 2i·4e308: refused; Re P = 0 exactly
    with pytest.raises(ec.NonFiniteError):
        B.pseudo_gamma
    C = ec.array([ec.complex_quantity(2 * u, 2 * v)])               # Γ[U] − Γ[V] = 0 exactly, Γ[U, V] = 0
    assert C.pseudo_gamma.tolist() == [0j]


def test_matmul_is_four_real_products_without_conjugation():
    m, a, b, F, H = shared_pair()
    A = ec.array([[F, H], [1j, a]])
    for B in (ec.array([[H, F], [F, 2.0]]), np.array([[1j, 2.0], [0.5, -1j]]), ec.array([[a, b], [b, a]])):
        R = A @ B
        Bl = B.tolist() if not isinstance(B, np.ndarray) else B.tolist()
        for i in range(2):
            for j in range(2):
                ref = A[i, 0] * Bl[0][j] + A[i, 1] * Bl[1][j]
                np.testing.assert_allclose([R[i, j].value, R[i, j].hermitian_gamma, R[i, j].pseudo_gamma,
                                            R[i, j].bias],
                                           [ref.value, ref.hermitian_gamma, ref.pseudo_gamma, ref.bias], rtol=1e-13)
        np.testing.assert_allclose(ec.pseudo_gamma(R[0, 1], R[1, 0]),
                                   ec.pseudo_gamma(A[0, 0] * Bl[0][1] + A[0, 1] * Bl[1][1],
                                                   A[1, 0] * Bl[0][0] + A[1, 1] * Bl[1][0]), rtol=1e-13)
    v = np.array([1j, 2.0]) @ A
    assert type(v).__name__ == "ComplexQuantityArray" and v.shape == (2,)
    s = A[0] @ A[1]
    assert type(s).__name__ == "ComplexQuantity"
    for bad in (lambda: A @ F, lambda: F @ A, lambda: A @ 2.0):
        with pytest.raises(ec.UnsupportedOperationError):
            bad()


# --- refusals ---------------------------------------------------------------------------------------------------------

def test_refusals_are_named():
    m, a, b, F, H = shared_pair()
    A = ec.array([F, H])
    for op in (lambda: A.gamma, lambda: A.std, lambda: A.sharp, lambda: A.cov(), lambda: A < A, lambda: bool(A),
               lambda: float(A[0:1].sum()), lambda: np.asarray(A), lambda: np.add(A, A, out=None, dtype=complex),
               lambda: np.add.reduce(A), lambda: np.vdot(A, A), lambda: np.linalg.norm(A), lambda: ec.linalg.inv(
                   ec.array([[F]])), lambda: np.log1p(A), lambda: np.arctan2(A, A), lambda: ec.gamma(A),
               lambda: ec.contributions(A), lambda: ec.covariance_matrix(A), lambda: A // 2, lambda: A[ec.array([F])]):
        with pytest.raises(ec.UnsupportedOperationError):
            op()
    mc = ec.Model(order=2, certified=True)
    xc = mc.input_array([1.0, 2.0], std=0.1, bias=0.0)
    with pytest.raises(ec.UncertifiedError):
        xc * 1j
    with pytest.raises(ec.UncertifiedError):
        mc.complex_input_array([0j], variance=1.0, pseudo_variance=0.0)


def test_real_arrays_are_unchanged():
    """The real paths do not see the complex arrays: a real array with a real operand, comparisons with a complex
    number keep the refusal of the real path."""
    m = ec.Model(order=2)
    q = m.input_array([1.0, 2.0], std=0.1, bias=0.0)
    assert type(q * 2.0).__name__ == "QuantityArray" and type(q @ np.ones(2)).__name__ == "Quantity"
    with pytest.raises(ec.UnsupportedOperationError, match="complex numbers are not supported"):
        q < np.array([1j, 2.0])


# --- the bias of a part of a holomorphic function at a power-of-two scale (review of 2af6052) ------------------------

def _half_phi2_p(name, z, gu, gv, guv, au=0.0, av=0.0):
    with mp.workdps(60):
        w = mp.mpc(z.real, z.imag)
        f = {"exp": mp.exp, "sinh": mp.sinh, "cosh": mp.cosh}[name]
        f1 = {"exp": mp.exp, "sinh": mp.cosh, "cosh": mp.sinh}[name](w)
        P = mp.mpc(mp.mpf(gu) - mp.mpf(gv), 2 * mp.mpf(guv))
        return complex(f1 * mp.mpc(au, av) + f(w) * P / 2)


@pytest.mark.parametrize("bb", [False, True])
def test_a_term_beyond_the_floats_compensated_by_the_other(bb):
    """B1 and B2 of the review: ½fxx(Γ[U] − Γ[V]) ≈ 1.96e308 and fxy·Γ[U, V] ≈ −0.33e308; the bias is finite, with
    and without bias_breakdown."""
    m = ec.Model(order=2, bias_breakdown=bb) if bb else ec.Model(order=2)
    e = m.input(0.0, std=1.0)
    c, s = 4 * math.cos(math.pi / 16), 4 * math.sin(math.pi / 16)
    u0 = math.log(2.875e307)
    E = ec.exp(ec.complex_quantity(u0 + c * e, math.pi / 8 + s * e))
    ref = _half_phi2_p("exp", complex(u0, math.pi / 8), c * c, s * s, c * s)
    big = max(abs(ref.real), abs(ref.imag))
    for x, r in ((E.bias.real, ref.real), (E.bias.imag, ref.imag)):
        assert abs(x - r) <= 4 * 2.0 ** -52 * big


def test_the_difference_of_the_squares_is_one_exact_sum():
    """B3 (a) of the review: Γ[U] = 1 + 1e-18, Γ[V] = 1; the difference 1e-18 is kept (0 when Γ[U] and Γ[V] were
    rounded separately); C1: a subnormal φ″ (exp at Re z = −744.4) no longer gives a false 0."""
    m = ec.Model(order=2)
    e1, e2, e3 = (m.input(0.0, std=s) for s in (1.0, 1.0, 1e-9))
    E = ec.exp(ec.complex_quantity(0.3 + e1 + e3, e2))
    assert E.bias == pytest.approx(complex(0.5 * math.exp(0.3) * 1e-18, 0.0), rel=1e-12)
    x = m.input(0.0, std=1.0)
    T = ec.exp(ec.complex_quantity(-744.4 + x, 0.25 + x))
    ref = _half_phi2_p("exp", complex(-744.4, 0.25), 1.0, 1.0, 1.0)
    assert T.bias != 0 and abs(T.bias - ref) <= 1e-3 * abs(ref)      # φ″ is subnormal: a few digits only


def test_the_real_engine_is_unchanged_by_the_scaled_half_curvature():
    """The path of two real arguments keeps its expression (wide=False): atan2 and hypot, order 2, bias_breakdown."""
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(1.0, std=0.1, bias=0.01)
    y = m.input(2.0, std=0.2, bias=-0.02)
    T = ec.atan2(y + x, x * y)
    p, q = y + x, x * y
    r2 = p.value ** 2 + q.value ** 2
    assert T.gamma == pytest.approx(ec.gamma((q.value / r2) * p - (p.value / r2) * q), rel=1e-12)


# --- review of debe0ec --------------------------------------------------------------------------------------------

def test_dot_with_a_sequence_of_complex_quantities_is_a_product():
    m, a, b, F, H = shared_pair()
    ca = ec.array([F, H])
    ref = ca @ ec.array([F, H])
    for r in (np.dot(ca, [F, H]), np.dot([F, H], ca)):
        assert type(r).__name__ == "ComplexQuantity" and same_c(r, ref)
    assert np.dot(ca, [[F], [H]]).shape == (1,)
    q = m.input_array([1.0, 2.0], std=0.1, bias=0.0)
    assert np.dot(q, [F, H]).value == (q @ ec.array([F, H])).value


def test_a_cross_term_far_below_the_largest_coefficient_is_kept():
    """Γ[U, V] = 2^-600 with coefficients 2^500 (the scaled path would lose it): exact, and the bias by source sums to
    the bias."""
    m = ec.Model(order=2, bias_breakdown=True)
    a, b, c = (m.input(0.0, std=1.0, bias=0.0, name=n) for n in "abc")
    E = ec.exp(ec.complex_quantity(2.0 ** 500 * a + 2.0 ** -300 * c, 2.0 ** 500 * b + 2.0 ** -300 * c))
    assert E.bias == complex(0.0, 2.0 ** -600)
    assert sum(ec.contributions(E.imag, by="source", kind="bias").values()) == 2.0 ** -600


def test_reductions_and_products_keep_the_sign_of_a_zero():
    m = ec.Model(order=2)
    u = m.input_array([-1.0, -2.0], std=0.1, bias=0.0)
    F, H = ec.complex_quantity(u[0], -0.0), ec.complex_quantity(u[1], -0.0)
    ca = ec.array([F, H])
    assert same_c(ca.sum(), F + H) and ec.log(ca.sum()).value == ec.log(F + H).value
    assert np.signbit(ca.mean().value.imag) and np.signbit(ca.reshape(2, 1).sum(axis=1).values.imag).all()
    assert np.signbit((ca @ [1.0, 0.0]).value.imag) and np.signbit((ca @ [1.0, 1.0]).value.imag)
    G = ec.complex_quantity(u[0], 0.0)
    assert not np.signbit(ec.array([F, G]).sum().value.imag)          # one +0 term: +0, as F + G


def test_sequences_are_routed_and_not_promoted():
    m, a, b, F, H = shared_pair()
    q = m.input_array([1.0, 2.0], std=0.1, bias=0.0)
    assert same_c((a * [1j, 2])[0], a * 1j) and same((a * [1j, 2])[1].real, a * 2)
    assert type(a + [1j, 2]).__name__ == "ComplexQuantityArray"
    assert np.concatenate([q, [1j]]).shape == (3,) and np.stack([q, [1j, 2]]).shape == (2, 2)
    assert same_c(ec.exp([a, 1j])[0], ec.exp(ec.complex_quantity(a, 0.0)))
    assert same_c(ec.exp([a, F])[1], ec.exp(F))
    G = ec.complex_quantity(a - 1, -0.0)
    assert ec.log(ec.array([G, G]) + [-0.0, 1j])[0].value == ec.log(G + (-0.0)).value
    assert same_c((ec.array([F, H]) * [1.5, 2j])[0], F * 1.5)


def test_empty_results_of_real_readings_are_real_and_axes_are_checked():
    m, a, b, F, H = shared_pair()
    E = ec.array([F, H])[:0]
    for r in (abs(E), ec.abs2(E), ec.angle(E), np.absolute(E)):
        assert type(r).__name__ == "QuantityArray"
    ca = ec.array([F, H])
    for bad in (lambda: np.stack([ca, ca], axis=5), lambda: np.concatenate([ca, ca], axis=3)):
        with pytest.raises(ec.InputError):
            bad()


def test_readings_of_an_array_are_those_of_each_element():
    m = ec.Model(order=2)
    x, y, z = (m.input(0.0, std=1.0, bias=0.0) for _ in range(3))
    F = ec.complex_quantity(x + 1e-9 * y, z)
    A = ec.array([F, F * 2])
    assert A.pseudo_gamma.tolist() == [F.pseudo_gamma, (F * 2).pseudo_gamma]
    assert A.hermitian_gamma.tolist() == [F.hermitian_gamma, (F * 2).hermitian_gamma]
    assert A.pseudo_cov()[0, 0] == F.pseudo_gamma and A.hermitian_cov()[1, 1] == (F * 2).hermitian_gamma
    m.input(0.0, std=1.0, name="z0[0]")
    assert m.complex_input_array([0j], variance=1.0, pseudo_variance=0.0).shape == (1,)


# --- review of ba7a2f2 ----------------------------------------------------------------------------------------------

def test_the_curvature_term_is_exact_across_scales():
    """A part of sin: Γ[U] − Γ[V] ≈ 1.6e60 times φ″ and a term of 2^-300 coefficients; overflow named."""
    m = ec.Model(order=2)
    a, b, c = (m.input(0.0, std=1.0, bias=0.0) for _ in range(3))
    U = 2.0 ** -300 + 2.0 ** 500 * a + 2.0 ** 100 * c
    S = ec.sin(ec.complex_quantity(U, 1 + 2.0 ** 500 * b))
    with mp.workdps(80):
        z = mp.mpc(2.0 ** -300, 1)
        P = mp.mpc(mp.mpf(2) ** 200, 0)                      # Γ[U] − Γ[V] = 2^200 exactly, Γ[U, V] = 0
        ref = complex(-mp.sin(z) * P / 2)
    assert S.bias.real == pytest.approx(ref.real, rel=1e-15) and S.bias.real != 0.0
    with pytest.raises(ec.NonFiniteError):
        ec.exp(ec.complex_quantity(2.0 ** 600 * a, 2.0 ** 100 * c))


def test_signs_of_zeros_of_mean_and_of_a_product_with_a_mixed_list():
    m = ec.Model(order=2)
    a = m.input(0.0, std=1.0, bias=0.0)
    F = ec.complex_quantity(-2 + 0 * a, -5e-324)
    H = ec.complex_quantity(-2 + 0 * a, -0.0)
    assert np.signbit(ec.array([F, H]).mean().value.imag) == np.signbit(((F + H) / 2).value.imag)
    assert not np.signbit(ec.array([F, H])[:0].sum().value.imag)          # an empty sum is +0
    F1 = ec.complex_quantity(1 + a, -0.0)
    A = ec.array([[1 - 0j, -3 - 0j], [F1, F1]])
    ref = A[0, 0] * 1.0 + A[0, 1] * (1 + 0j)
    r = (A @ [1.0, 1 + 0j])[0]
    assert np.signbit(r.value.imag) == np.signbit(ref.value.imag) and ec.log(r).value == ec.log(ref).value
