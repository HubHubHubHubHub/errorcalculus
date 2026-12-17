"""Complex quantities, first part: the pair F = U + iV, the complex input and the readings G, P, A.

The expected numbers are closed forms: with sharps S_U, S_V on the sources, G = |S_U|² + |S_V|², P = |S_U|² − |S_V|² +
2i <S_U, S_V>, and the real covariance of (U, V) is ½ [[G + Re P, Im P], [Im P, G − Re P]].
"""
import math
import sys
import pickle
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus._real import has_complex

EPS = np.finfo(float).eps


def close(a, b, rtol=1e-12, atol=0.0):
    np.testing.assert_allclose(np.asarray(a, dtype=complex), np.asarray(b, dtype=complex), rtol=rtol, atol=atol)


def pair_inputs(order=2):
    m = ec.Model(order=order)
    kw = {} if order == 1 else {"bias": 0.0}
    return m, m.input(1.0, std=0.1, name="x", **kw), m.input(2.0, std=0.2, name="y", **kw)


def shared_pair(order=2):
    """F = (1 + 2a + b) + i(2 + a - b) and H = (a - b) + i(1 + a + 2b) on two unit sources a, b (biases 0.5 and -0.25):
    S_F = (2+i, 1-i), G = 7, P = 3+2i, A[F] = 0.75+0.75i; S_H = (1+i, -1+2i), G = 7, P = -3-2i;
    Γ(F, conj H) = S_F . conj(S_H) = -2i ; Γ(F, H) = S_F . S_H = 2+6i."""
    m = ec.Model(order=order)
    a = m.input(0.0, std=1.0, name="a", **({} if order == 1 else {"bias": 0.5}))
    b = m.input(0.0, std=1.0, name="b", **({} if order == 1 else {"bias": -0.25}))
    return m, a, b, ec.complex_quantity(1 + 2 * a + b, 2 + a - b), ec.complex_quantity(a - b, 1 + a + 2 * b)


# --- complex_quantity --------------------------------------------------------------------------------------------------

def test_the_parts_are_kept():
    m, x, y = pair_inputs()
    F = ec.complex_quantity(x, y)
    assert isinstance(F, ec.ComplexQuantity)
    assert F.real is x and F.imag is y and F.model is m
    assert F.value == complex(1.0, 2.0) and type(F.value) is complex


def test_a_number_part_is_an_exact_constant_with_its_sign_of_zero():
    m, x, _ = pair_inputs()
    for z in (0.0, -0.0):
        F = ec.complex_quantity(-x, z)
        assert math.copysign(1.0, F.value.imag) == math.copysign(1.0, z)
        assert isinstance(F.imag, ec.Quantity) and F.imag.gamma == 0.0 and F.imag.bias == 0.0
    G = ec.complex_quantity(3, x)
    assert G.value == complex(3.0, 1.0) and G.real.gamma == 0.0
    assert ec.complex_quantity(np.float64(2.5), x).value == complex(2.5, 1.0)


def test_complex_quantity_refusals():
    m1, x, _ = pair_inputs()
    m2, y, _ = pair_inputs()
    with pytest.raises(ec.ModelMismatchError):
        ec.complex_quantity(x, y)
    for bad in (1j, np.complex128(1.0), 1 + 0j, [1j]):
        with pytest.raises(ec.InputError):
            ec.complex_quantity(x, bad)
    with pytest.raises(ec.InputError):
        ec.complex_quantity(1.0, 2.0)
    for bad in (math.inf, math.nan, True):
        with pytest.raises(ec.InputError):
            ec.complex_quantity(x, bad)
    mc = ec.Model(order=2, certified=True)
    xc = mc.input(1.0, std=0.1, bias=0.0)
    with pytest.raises(ec.UncertifiedError):                         # certified first, before the other refusals
        ec.complex_quantity(xc, 1j)


def test_arrays_are_refused_in_this_version():
    m = ec.Model(order=2)
    u = m.input_array([1.0, 2.0], std=0.1, bias=0.0)
    with pytest.raises(ec.UnsupportedOperationError):
        ec.complex_quantity(u, 0.0)


# --- the readings ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("order", [1, 2])
def test_readings_of_shared_sources(order):
    m, a, b, F, H = shared_pair(order)
    assert F.hermitian_gamma == 7.0 and F.pseudo_gamma == 3 + 2j
    close(F.real_cov(), [[5.0, 1.0], [1.0, 2.0]])
    assert H.hermitian_gamma == 7.0 and H.pseudo_gamma == -3 - 2j
    if order == 2:
        assert F.bias == 0.75 + 0.75j and H.bias == 0.75
    else:
        with pytest.raises(ec.FirstOrderError):
            F.bias


def test_the_parts_read_as_the_real_engine():
    m, a, b, F, H = shared_pair()
    assert F.real_cov()[0, 0] == F.real.gamma and F.real_cov()[1, 1] == F.imag.gamma
    assert F.real_cov()[0, 1] == ec.gamma(F.real, F.imag) == F.real_cov()[1, 0]
    G, P, C = F.hermitian_gamma, F.pseudo_gamma, F.real_cov()
    close(C, 0.5 * np.array([[G + P.real, P.imag], [P.imag, G - P.real]]))
    close(G ** 2 - abs(P) ** 2, 4 * np.linalg.det(C))


def test_module_readings():
    m, a, b, F, H = shared_pair()
    assert ec.hermitian_gamma(F) == 7.0 and ec.pseudo_gamma(F) == 3 + 2j
    close(ec.hermitian_gamma(F, H), -2j)
    close(ec.hermitian_gamma(H, F), 2j)
    close((ec.pseudo_gamma(F, H), ec.pseudo_gamma(H, F)), (2 + 6j, 2 + 6j))
    close(ec.hermitian_gamma(F, F), 7.0)
    X = a - b                                                        # sharp (1, -1): Γ(U, X) = 1, Γ(V, X) = 2
    close((ec.hermitian_gamma(F, X), ec.pseudo_gamma(F, X)), (1 + 2j, 1 + 2j))
    close(ec.hermitian_gamma(X, F), 1 - 2j)
    close(ec.hermitian_covariance([F, H, X, 2.0]),
          [[7, -2j, 1 + 2j, 0], [2j, 7, 2 - 1j, 0], [1 - 2j, 2 + 1j, 2, 0], [0, 0, 0, 0]])
    close(ec.pseudo_covariance([F, H]), [[3 + 2j, 2 + 6j], [2 + 6j, -3 - 2j]])


def test_module_readings_on_reals_and_numbers():
    m, x, y = pair_inputs()
    assert ec.hermitian_gamma(x) == x.gamma == ec.pseudo_gamma(x)
    assert ec.hermitian_gamma(x, y) == ec.gamma(x, y) == 0.0
    assert ec.hermitian_gamma(2.0) == 0.0 and ec.pseudo_gamma(2.0) == 0.0
    assert ec.hermitian_gamma(1j) == 0.0 and ec.pseudo_gamma(1j) == 0j
    F = ec.complex_quantity(x, y)
    assert ec.hermitian_gamma(F, 1j) == 0j and ec.pseudo_gamma(2.0, F) == 0j
    other = pair_inputs()[1]
    with pytest.raises(ec.ModelMismatchError):
        ec.hermitian_gamma(F, other)
    with pytest.raises(ec.ModelMismatchError):
        ec.pseudo_covariance([F, other])


def test_covariance_matrices_are_exactly_hermitian_and_symmetric():
    rng = np.random.default_rng(31)
    m = ec.Model(order=2)
    s = m.input_array(np.zeros(4), std=1.0, bias=0.0)
    Fs = [ec.complex_quantity(rng.standard_normal(4) @ s, rng.standard_normal(4) @ s) for _ in range(5)]
    H, P = ec.hermitian_covariance(Fs), ec.pseudo_covariance(Fs)
    assert np.array_equal(H, H.conj().T) and np.all(H.imag.diagonal() == 0) and np.array_equal(P, P.T)
    for i, F in enumerate(Fs):
        close(H[i, i], F.hermitian_gamma)
        close(P[i, i], F.pseudo_gamma)
        assert abs(F.pseudo_gamma) <= F.hermitian_gamma * (1 + 4 * EPS)
    assert np.all(np.linalg.eigvalsh(H) > -1e-12 * np.abs(H).max())


def test_readings_check_their_own_finiteness():
    m = ec.Model(order=2)
    u = m.input(0.0, std=1.2e154, bias=0.0)
    v = m.input(0.0, std=1.2e154, bias=0.0)
    F = ec.complex_quantity(u, v)                                   # Γ[U] and Γ[V] finite, their sum is not
    with pytest.raises(ec.NonFiniteError):
        F.hermitian_gamma
    assert F.pseudo_gamma == 0j
    w = m.input(0.0, variance=1e308, bias=0.0)
    W = ec.complex_quantity(w, w)                                   # 2 Γ[U, V] overflows
    with pytest.raises(ec.NonFiniteError):
        W.pseudo_gamma
    with pytest.raises(ec.NonFiniteError):
        ec.hermitian_covariance([F])


def test_ambiguous_readings_and_conversions_are_refused():
    m, x, y = pair_inputs()
    F = ec.complex_quantity(x, y)
    for read in (lambda: F.gamma, lambda: F.std, lambda: F.sharp, lambda: F.cov(), lambda: ec.gamma(F),
                 lambda: ec.gamma(x, F), lambda: ec.gamma_via_bias(F), lambda: ec.covariance_matrix([F])):
        with pytest.raises(ec.UnsupportedOperationError, match="hermitian_gamma"):
            read()
    with pytest.raises(ec.UnsupportedOperationError, match=r"\.real"):
        ec.contributions(F)
    for op in (lambda: bool(F), lambda: float(F), lambda: complex(F), lambda: int(F), lambda: F < F,
               lambda: F >= 1j, lambda: round(F), lambda: np.asarray(F), lambda: np.asarray(F, dtype=complex),
               lambda: np.exp(F), lambda: ec.log1p(F), lambda: ec.atan2(F, 1.0), lambda: ec.hypot(F, 1.0)):
        with pytest.raises(ec.UnsupportedOperationError):
            op()


def test_equality_compares_the_propagated_data():
    m, x, y = pair_inputs()
    F = ec.complex_quantity(x, y)
    assert F == ec.complex_quantity(x, y) and not (F != ec.complex_quantity(x, y))
    assert F != ec.complex_quantity(x, y + 1e-15)
    assert F != ec.complex_quantity(*pair_inputs()[1:])            # another model
    Fx = ec.complex_quantity(x, 0.0)
    assert Fx == x and x == Fx and not (Fx != x) and Fx != y
    c = m.input(2.0, std=0.0)
    C = ec.complex_quantity(c, -0.0)
    assert C == 2 and C == 2 + 0j and 2 == C and C != 2 + 1e-300j
    assert ec.complex_quantity(c, 0.0) == C                         # +0 and -0 are equal
    with pytest.raises(TypeError):
        hash(F)


def test_immutable_and_picklable():
    m, a, b, F, H = shared_pair()
    with pytest.raises(AttributeError):
        F._u = a
    with pytest.raises(TypeError):
        ec.ComplexQuantity(a, b)
    G = pickle.loads(pickle.dumps(F))
    assert G.value == F.value and G.hermitian_gamma == 7.0 and G.pseudo_gamma == 3 + 2j and G.bias == F.bias


def test_has_complex_recognises_complex_quantities():
    m, x, y = pair_inputs()
    F = ec.complex_quantity(x, y)
    nested = np.empty(1, dtype=object)
    nested[0] = F
    assert has_complex(F) and has_complex([[F]]) and has_complex((1.0, [F])) and has_complex(nested)
    assert not has_complex(x) and not has_complex([x, 1.0])
    with pytest.raises(ec.UnsupportedOperationError, match="complex_input"):
        x + F                                                        # until the arithmetic of complex quantities
    for op in (lambda: F * 2, lambda: 2 - F, lambda: F / x, lambda: -F, lambda: abs(F), lambda: F ** 2,
               lambda: F.conjugate(), lambda: ec.wrap(lambda t: t)(F), lambda: ec.wrap(lambda a, b: a)(x, F)):
        with pytest.raises(ec.UnsupportedOperationError):
            op()


# --- Model.complex_input -----------------------------------------------------------------------------------------------

def test_complex_input_requires_the_pseudo_variance():
    m = ec.Model(order=2)
    with pytest.raises(TypeError):
        m.complex_input(1 + 2j, variance=1.0, bias=0.0)
    F = m.complex_input(1 + 2j, variance=1.0, pseudo_variance=0.0, bias=0.0, name="z")
    assert F.value == 1 + 2j and F.pseudo_gamma == 0j
    close(F.hermitian_gamma, 1.0, rtol=2 * EPS)                    # the coefficients are √½, rounded
    assert dict(F.real.sharp) == {"z[0]": math.sqrt(0.5)} and dict(F.imag.sharp) == {"z[1]": math.sqrt(0.5)}
    assert m.groups == {"z": ("z[0]", "z[1]")} and m.sources == ("z[0]", "z[1]")
    assert m.inputs == (F.real, F.imag)
    for taken in ("z", "z.re", "z.im", "z[0]"):
        with pytest.raises(ec.DuplicateNameError):
            m.complex_input(0j, variance=1.0, pseudo_variance=0.0, bias=0.0, name=taken)
    assert len(m.sources) == 2
    Z = m.complex_input(0j, variance=1.0, pseudo_variance=0.0)
    assert "z0" in m.groups


@pytest.mark.parametrize("G, p, rank", [(13.0, -5 + 3j, 2), (2.0, 2.0, 1), (2.0, -2.0, 1), (2.0, -2j, 1),
                                        (4.0, 4j, 1), (1.0, 0.0, 2), (0.0, 0.0, 0), (1.0, 0.5 - 0.5j, 2),
                                        (1e300, 0.5e300 + 0.5e300j, 2), (1e-300, 1e-301j, 2), (1.0, 1e-320j, 2),
                                        (2.0 ** -1000, 0.0, 2), (1.7976931348623157e308, -1.7976931348623157e308, 1)])
def test_complex_input_rebuilds_G_and_P(G, p, rank):
    m = ec.Model(order=2)
    F = m.complex_input(0.5 - 1j, variance=G, pseudo_variance=p, bias=0.0)
    assert len(m.sources) == rank
    close(F.hermitian_gamma, G, atol=1e-14 * G)
    close(F.pseudo_gamma, p, atol=1e-14 * G)
    pc = complex(p)
    if G < 1e308:
        close(F.real_cov(), 0.5 * np.array([[G + pc.real, pc.imag], [pc.imag, G - pc.real]]), atol=1e-14 * G)


def test_complex_input_std_is_the_root_of_G_and_may_exceed_the_range():
    m = ec.Model(order=2)
    F = m.complex_input(1 - 1j, std=2.0, pseudo_variance=1.0, bias=0.0)
    close((F.hermitian_gamma, F.pseudo_gamma), (4.0, 1.0))
    for kw in ({"std": 1.0, "variance": 1.0}, {}, {"std": -1.0}, {"variance": -1.0}, {"std": math.inf}):
        with pytest.raises(ec.InputError):
            m.complex_input(0j, pseudo_variance=0.0, bias=0.0, **kw)
    H = m.complex_input(0j, std=1e200, pseudo_variance=1e300, bias=0.0)   # G = 1e400: Γ as for a real input of std 1e200
    close(H.real.std, 1e200 / math.sqrt(2), rtol=1e-14)
    with pytest.raises(ec.NonFiniteError):
        H.hermitian_gamma


def test_the_positivity_of_the_declaration():
    """|p| ≤ G within 4ε relative to G: between G and G(1 + 4ε) the declaration has rank 1; beyond, it is refused."""
    m = ec.Model(order=2)
    n = len(m.sources)
    for p in (1.5, 1.0 + 8 * EPS, 1.7e308):
        with pytest.raises(ec.CovarianceError):
            m.complex_input(0j, variance=1.0 if p < 1e300 else 1e308, pseudo_variance=p, bias=0.0)
    with pytest.raises(ec.CovarianceError):
        m.complex_input(0j, variance=0.0, pseudo_variance=1e-320, bias=0.0)
    assert len(m.sources) == n
    F = m.complex_input(0j, variance=1.0, pseudo_variance=(1.0 + 2 * EPS) * 1j, bias=0.0)
    assert len(m.sources) == n + 1
    close((F.hermitian_gamma, F.pseudo_gamma), (1.0, 1j), atol=4 * EPS)


def test_a_nearly_singular_direction_is_kept():
    """G = 1, p = iρ: Var(U − V) = 1 − ρ, exact by Sterbenz, kept by the direct factor (and not cut by a tolerance)."""
    rho = 0.999999999999999
    m = ec.Model(order=2)
    F = m.complex_input(0j, variance=1.0, pseudo_variance=1j * rho, bias=0.0)
    close(((F.real - F.imag) * 1e8).gamma, 1e16 * (1 - rho), rtol=1e-6)
    a = 1.0 - 2.0 ** -50
    for p, d in ((2j * a, complex(-1.0, 1.0) / math.sqrt(2.0)), (2 * a, 1j)):
        F = ec.Model(order=2).complex_input(0j, variance=2.0, pseudo_variance=p, bias=0.0)
        close((d.real * F.real + d.imag * F.imag).gamma, 2.0 ** -50, rtol=1e-6)


def test_complex_input_at_the_top_of_the_float_range():
    m = ec.Model(order=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F = m.complex_input(0j, variance=1e308, pseudo_variance=1e308, bias=0.0)
        close((F.real.gamma, F.imag.gamma), (1e308, 0.0), rtol=1e-14)
        close((F.hermitian_gamma, F.pseudo_gamma), (1e308, 1e308), rtol=1e-14)


@pytest.mark.parametrize("kw", [{"value": complex(0.0, math.nan)}, {"value": math.inf}, {"value": True},
                                {"value": [1j]}, {"value": "1"}, {"bias": complex(math.inf, 0.0)},
                                {"pseudo_variance": complex(math.nan, 0.0)}, {"pseudo_variance": True},
                                {"variance": math.inf}, {"variance": -1.0}, {"variance": 1j}])
def test_refusals_register_nothing(kw):
    m = ec.Model(order=2, bias_breakdown=True)
    x = m.input(1.0, std=1.0, bias=0.0)
    before = (m.sources, dict(m.groups), m.inputs)
    args = {"value": 0j, "variance": 1.0, "pseudo_variance": 0.0, "bias": 0.0}
    args.update(kw)
    value = args.pop("value")
    with pytest.raises(ec.InputError):
        m.complex_input(value, **args, name="w")
    assert (m.sources, dict(m.groups), m.inputs) == before
    m.complex_input(0j, variance=1.0, pseudo_variance=0.0, bias=0.0, name="w")     # the name was not taken


def test_bias_conventions():
    m = ec.Model(order=2, bias_breakdown=True)
    F = m.complex_input(1 + 1j, variance=1.0, pseudo_variance=0.0, bias=0.5 - 0.25j, name="z")
    assert F.bias == 0.5 - 0.25j and (F.real.bias, F.imag.bias) == (0.5, -0.25)
    assert ec.contributions(F.real, kind="bias") == {"z:bias": 0.5}
    assert ec.contributions(F.imag, kind="bias") == {"z:bias": -0.25}
    Z = m.complex_input(1j, variance=1.0, pseudo_variance=0.0)              # assumed zero, as in a real model
    assert Z.bias == 0j and Z.real.summary().assumed_zero_bias == ("z0",)
    R = m.complex_input(1j, variance=1.0, pseudo_variance=0.0, bias=2.0)    # a real bias
    assert R.bias == 2 + 0j
    with pytest.raises(ec.MissingBiasError):
        ec.Model(order=2, require_bias=True).complex_input(1j, variance=1.0, pseudo_variance=0.0)
    m1 = ec.Model(order=1)
    for b in (0.0, 1j):
        with pytest.raises(ec.FirstOrderError):
            m1.complex_input(0j, variance=1.0, pseudo_variance=0.0, bias=b)
    F1 = m1.complex_input(2j, variance=1.0, pseudo_variance=0.5)
    close((F1.hermitian_gamma, F1.pseudo_gamma), (1.0, 0.5))
    with pytest.raises(ec.FirstOrderError):
        F1.bias


def test_zero_variance():
    m = ec.Model(order=2)
    C = m.complex_input(1 + 1j, variance=0.0, pseudo_variance=0.0)
    assert C == 1 + 1j and m.sources == () and dict(m.groups) == {}
    B = m.complex_input(1j, variance=0.0, pseudo_variance=0.0, bias=1j, name="b")   # a systematic error only
    assert B.bias == 1j and B.hermitian_gamma == 0.0 and m.groups["b"] == ()


def test_refusals_of_the_model():
    with pytest.raises(ec.UncertifiedError):
        ec.Model(order=2, certified=True).complex_input(0j, variance=1.0, pseudo_variance=0.0, bias=0.0)


def test_real_constructors_point_to_complex_input():
    m = ec.Model(order=2)
    for make in (lambda: m.input(1 + 2j, std=1.0, bias=0.0), lambda: m.input(1 + 0j, std=1.0, bias=0.0),
                 lambda: m.input_array([1j, 2], std=1.0, bias=0.0),
                 lambda: m.correlated([1j, 0.0], cov=np.eye(2), bias=[0.0, 0.0])):
        with pytest.raises(ec.InputError, match="complex_input"):
            make()
    assert m.sources == ()


# --- review of the first part ------------------------------------------------------------------------------------------

def test_a_subnormal_std_is_kept_as_for_a_real_input():
    m = ec.Model(order=2)
    F = m.complex_input(0j, std=1e-310, pseudo_variance=0.0, bias=0.0)
    assert len(m.sources) == 2
    c = F.real.sharp["z0[0]"]
    assert 0.0 < c < 1e-308 and abs(c - 1e-310 / math.sqrt(2)) <= 2 * 2.0 ** -1074
    assert m.input(0.0, std=1e-310, bias=0.0).sharp == {"x0": 1e-310}


def test_a_finite_reading_beyond_finite_parts():
    """P = Γ[U] − Γ[V] + 2i Γ[U, V] is finite (here 0) although Γ[U] and Γ[V] are beyond the largest float: it is
    computed exactly; G itself is beyond the range and refused."""
    m = ec.Model(order=2)
    F = m.complex_input(0j, std=1e200, pseudo_variance=0.0, bias=0.0)
    assert F.pseudo_gamma == 0j
    with pytest.raises(ec.NonFiniteError):
        F.hermitian_gamma
    x = m.input(0.0, std=2e154, bias=0.0)
    y = m.input(0.0, std=2e154, bias=0.0)
    G = ec.complex_quantity(x, y)
    assert G.pseudo_gamma == 0j and ec.pseudo_gamma(G, G) == 0j
    assert ec.hermitian_gamma(G, ec.complex_quantity(x, -1.0 * y)) == 0j   # Γ[x] − Γ[y] + i(...)
    with pytest.raises(ec.NonFiniteError):
        G.real_cov()
    with pytest.raises(ec.NonFiniteError):
        ec.hermitian_gamma(G)


def test_more_refusals_and_names():
    m, x, y = pair_inputs()
    F = ec.complex_quantity(x, y)
    for op in (lambda: F // 2, lambda: F % 2, lambda: divmod(F, 2), lambda: format(F, ".3f"),
               lambda: F << 1, lambda: F & 1, lambda: ~F):
        with pytest.raises(ec.UnsupportedOperationError):
            op()
    with pytest.raises(ec.InputError):
        ec.hermitian_covariance(F)
    assert ec.hermitian_gamma(np.array(1j)) == 0.0 and ec.pseudo_gamma(np.array(1j)) == 0j
    m.input(0.0, std=1.0, name="z0.re")
    Z = m.complex_input(0j, variance=1.0, pseudo_variance=0.0, bias=0.0)
    assert "z1" in m.groups
    other = pair_inputs()[1]
    with pytest.raises(ec.ModelMismatchError):                  # models before arrays
        ec.complex_quantity(x, other)


def test_second_review_two_ways_of_a_reading_agree():
    """The exact way of a reading sums the same rounded products as math.fsum: across the threshold where a product
    leaves the range, the reading does not jump; a subnormal result is rounded once."""
    from fractions import Fraction
    for a in (1e150, 1e152, 1e154, 1e155, 1e156):
        m = ec.Model(order=2)
        x = m.input(0.0, std=a, bias=0.0)
        y = m.input(0.0, std=a * (1 + 2.0 ** -52), bias=0.0)
        F = ec.complex_quantity(x, y)
        P = F.pseudo_gamma
        cx = next(iter(x.sharp.values()))
        cy = next(iter(y.sharp.values()))

        def rp(c):                                     # the product rounded to 53 bits, exponent unbounded
            if math.isfinite(c * c):
                return Fraction(c * c)
            mm, e = math.frexp(c)
            m2, e2 = math.frexp(mm * mm)
            return Fraction(m2) * Fraction(2) ** (2 * e + e2)

        exact = rp(cx) - rp(cy)
        if abs(exact) <= Fraction(sys.float_info.max):
            assert P.real == float(exact)
    x, y = 1.4874136344444004e-155, 8.33042945575198e-154       # A² + xy − A², A² beyond the range
    m = ec.Model(order=2)
    a = m.input(0.0, std=1e200, bias=0.0)
    a2 = m.input(0.0, std=1e200, bias=0.0)
    s = m.input(0.0, std=1.0, bias=0.0)
    F = ec.complex_quantity(a + x * s, a2)
    H = ec.complex_quantity(a + y * s, a2)
    assert ec.pseudo_gamma(F, H).real == float(Fraction(x) * Fraction(y)) == x * y


def test_second_review_covariances_are_the_readings():
    m = ec.Model(order=2)
    x = m.input(0.3, std=0.1, bias=0.0)
    y = m.input(0.7, std=0.2, bias=0.0)
    z = m.input(1.1, std=1e200, bias=0.0)
    w = m.input(1.3, std=1e200, bias=0.0)
    items = [ec.complex_quantity(x, y), ec.complex_quantity(z, w), ec.complex_quantity(y * x, x), 2.0, 1j, x]
    Hm, Pm = ec.hermitian_covariance(items[:1] + items[2:]), ec.pseudo_covariance(items)
    sel = items[:1] + items[2:]
    for i, a in enumerate(sel):
        for j, b in enumerate(sel):
            if isinstance(a, ec.ComplexQuantity) or isinstance(b, ec.ComplexQuantity):
                assert Hm[i, j] == ec.hermitian_gamma(a, b)
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            if isinstance(a, ec.ComplexQuantity) or isinstance(b, ec.ComplexQuantity):
                assert Pm[i, j] == ec.pseudo_gamma(a, b)
    assert Pm[1, 1] == items[1].pseudo_gamma
    assert np.array_equal(Hm, Hm.conj().T) and np.array_equal(Pm, Pm.T)


def test_second_review_format_without_specification():
    m, x, y = pair_inputs()
    F = ec.complex_quantity(x, y)
    assert f"{F}" == str(F) == "{}".format(F)
