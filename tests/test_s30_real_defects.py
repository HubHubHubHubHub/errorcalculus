"""0.3.3: six silent defects of the real engine (R1–R6), each with its witness and the cases it must not change.

R1  an argument with an empty sharp that depends on a source of error (x³ or x − x at 0) is not a constant: refused
    where a function is not smooth, at both orders (sqrt(x⁴) = x² has a bias; sqrt(x²) = |x| has a variance).
R2  == of arrays compares element by element, without a subtraction that could overflow elsewhere in the array.
R3  an operand given as a list is converted in the model of the other operand, or refused (two models never share
    their sources); a number inf given to np.stack or np.concatenate is refused.
R4  atan2 where the radius √(x² + y²) overflows: the derivatives no longer vanish.
R5  taylor2: the variance as a sum of squares, s‖g + s w‖² + ½ s²‖M‖², no term lost to a cancellation.
R6  Model.correlated, covariance_matrix, QuantityArray.cov and BiasOperator: the symmetrisation no longer overflows
    near the largest float.
"""
import math
import pickle
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rules, compare


def _xy(order=2, **kw):
    m = ec.Model(order=order, **kw)
    X = m.input(0.0, std=1.0, bias=0.0, name="X") if order == 2 else m.input(0.0, std=1.0, name="X")
    Y = m.input(0.0, std=1.0, bias=0.0, name="Y") if order == 2 else m.input(0.0, std=1.0, name="Y")
    return m, X, Y


# --- R1 --------------------------------------------------------------------------------------------------------------
NULL_JET = [
    ("sqrt(X**4)", lambda X, Y: ec.sqrt(X ** 4)),
    ("sqrt(X*X*X*X)", lambda X, Y: ec.sqrt(X * X * X * X)),
    ("abs(X**3)", lambda X, Y: abs(X ** 3)),
    ("(X**4)**0.5", lambda X, Y: (X ** 4) ** 0.5),
    ("hypot(X²−Y², 2XY)", lambda X, Y: ec.hypot(X * X - Y * Y, 2 * X * Y)),
    ("atan2(X**3, -1)", lambda X, Y: ec.atan2(X ** 3, -1.0)),
    ("atan2(X**3, 0)", lambda X, Y: ec.atan2(X ** 3, 0.0)),
    ("sqrt(X - X)", lambda X, Y: ec.sqrt(X - X)),
]


# at order 1 a null jet gives g = O(|x|²), which decides |g| and hypot(g, h): their jet is null exactly
DECIDED_AT_ORDER_1 = {"abs(X**3)", "hypot(X²−Y², 2XY)"}


@pytest.mark.parametrize("name, f", NULL_JET, ids=[n for n, _ in NULL_JET])
@pytest.mark.parametrize("order", [1, 2])
def test_r1_a_null_jet_is_not_a_constant_scalar(name, f, order):
    m, X, Y = _xy(order)
    if order == 1 and name in DECIDED_AT_ORDER_1:
        r = f(X, Y)
        assert r.value == 0.0 and r.sharp == {} and r._d
        return
    with pytest.raises(ec.NonDifferentiableError, match="depends on a source of error"):
        f(X, Y)


@pytest.mark.parametrize("order", [1, 2])
def test_r1_a_null_jet_that_decides_with_one_source(order):
    """With a single input and a single source, a null jet of order 2 gives g = O(|x|³): |x³| and hypot(x³, 0) have a
    null jet exactly, scalars, arrays and certified alike; the result still depends on x. sqrt(x⁴) = x² (bias 1) and
    sqrt(x⁶) = |x|³ (bias 0) have the same null argument: still refused, as are the fractional powers."""
    for cert in (False, True):
        m = ec.Model(order=order, certified=cert)
        X = m.input(0.0, std=1.0, **({"bias": 0.0} if order == 2 else {}))
        for r in (abs(X ** 3), ec.hypot(X ** 3, 0.0), abs(abs(X ** 3))):
            assert r.value == 0.0 and r.sharp == {} and r._d
            if order == 2:
                assert r.bias == 0.0
            with pytest.raises(ec.NonDifferentiableError):
                ec.sqrt(r)
        for g in (X ** 4, X ** 6):
            with pytest.raises(ec.NonDifferentiableError):
                ec.sqrt(g)
        with pytest.raises(ec.NonDifferentiableError):
            abs(X ** 3) ** 1.5
    m = ec.Model(order=order)
    Xa = m.input_array([0.0], std=1.0, **({"bias": 0.0} if order == 2 else {}))
    r = abs(Xa ** 3)
    assert r.values.tolist() == [0.0] and r.gamma.tolist() == [0.0]


def test_r1_layer2_structures_keep_their_smooth_gammas():
    """Γ(x) = 1 + |x³| is C² at the node 0: the structure is built as up to 0.3.2. Written (x²) ** 1.5, the same Γ is
    refused (a null jet does not give the sign of the base of a power)."""
    from errorcalculus import structures as st
    S = st.ErrorStructure.from_density(lambda x: 1.0 + 0.0 * x, lambda x: 1.0 + abs(x ** 3), support=(-1.0, 1.0))
    assert S.drift(at=0.0).tolist() == [0.0]
    assert S.drift(at=0.5).tolist() == pytest.approx([0.375], rel=1e-12)
    with pytest.raises(ec.NonDifferentiableError):
        st.ErrorStructure.from_density(lambda x: 1.0 + 0.0 * x, lambda x: 1.0 + (x ** 2) ** 1.5, support=(-1.0, 1.0))


def test_r1_the_second_review():
    """Accepted by a looser rule, wrong in 0.3.2 without an error, refused in 0.3.3: a second input of std=0 with a
    bias (|s − x²| has the bias E|1 − ξ²| ≈ 0.968), a correlated group of rank 1 whose bias leaves its factor, powers
    that lower the order of vanishing ((|x³| ** 0.7) ** 0.7 = |x|^1.47, infinite bias), a base whose sign the null jet
    does not give ((−(x − 1)²) ** 1.5 is defined on no side)."""
    m = ec.Model(order=2)
    x = m.input(0.0, std=1.0, bias=0.0)
    s = m.input(0.0, std=0.0, bias=1.0)
    m2 = ec.Model(order=2)
    u, v = m2.correlated([0.0, 0.0], cov=[[1.0, 1.0], [1.0, 1.0]], bias=[1.0, 0.0])
    m3 = ec.Model(order=2)
    t = m3.input(0.0, std=1.0, bias=0.0)
    m4 = ec.Model(order=1)
    w = m4.input(1.0, std=1.0)
    for f in (lambda: abs(s - x * x), lambda: ec.hypot(s - x * x, 0.0), lambda: abs((u - v) - u * u),
              lambda: (abs(t ** 3) ** 0.7) ** 0.7, lambda: (t ** 3) ** 0.75, lambda: (-((w - 1.0) ** 2)) ** 1.5,
              lambda: ((w - 1.0) ** 2) ** 0.75):
        with pytest.raises(ec.NonDifferentiableError, match="depends on a source of error"):
            f()


@pytest.mark.parametrize("name, f", NULL_JET, ids=[n for n, _ in NULL_JET])
def test_r1_a_null_jet_is_not_a_constant_array(name, f):
    m = ec.Model(order=2)
    X = m.input_array([0.0, 1.0], std=1.0, bias=0.0, name="X")
    Y = m.input_array([0.0, 1.0], std=1.0, bias=0.0, name="Y")
    with pytest.raises(ec.NonDifferentiableError, match="depends on a source of error"):
        f(X, Y)


def test_r1_the_witnesses_of_the_review():
    """hypot(X² − Y², 2XY) = X² + Y² has the bias 2 and sqrt(X⁴) = X² the bias 1: 0.3.2 returned 0 for both."""
    m, X, Y = _xy()
    assert (X * X + Y * Y).bias == 2.0 and (X * X).bias == 1.0
    U, V = X * X - Y * Y, 2 * X * Y
    assert not U.sharp and not V.sharp and U.bias == 0.0 and V.bias == 0.0
    for f in (lambda: ec.hypot(U, V), lambda: ec.sqrt(X ** 4)):
        with pytest.raises(ec.NonDifferentiableError):
            f()


def test_r1_order_one_corner():
    """At order 1, sqrt(x²) at 0 returned a value without error; |x| has Γ = 1."""
    m, X, _ = _xy(order=1)
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(X * X)


def test_r1_certified_mode():
    m = ec.Model(order=2, certified=True)
    X = m.input(0.0, std=1.0, bias=0.0, name="X")
    with pytest.raises(ec.NonDifferentiableError, match="depends on a source of error"):
        ec.sqrt(X ** 4)
    Xa = m.input_array([0.0, 1.0], std=1.0, bias=0.0, name="Xa")
    with pytest.raises(ec.NonDifferentiableError, match="depends on a source of error"):
        ec.sqrt(Xa ** 4)


def test_r1_one_element_is_enough():
    m = ec.Model(order=2)
    X = m.input_array([1.0, 0.0], std=1.0, bias=0.0, name="X")
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(X ** 4)
    Xz = m.input_array([0.0, 0.0], std=1.0, bias=0.0, name="Xz")
    with pytest.raises(ec.NonDifferentiableError):     # through a sum, an index, a stack, a product of matrices
        ec.sqrt(np.sum(Xz ** 4))
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt((X ** 4)[1])
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(np.stack([X ** 4, X ** 4])[0])
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(ec.array([X[1] ** 4, 1.0]))
    with pytest.raises(ec.NonDifferentiableError):
        abs((X ** 3) @ np.array([0.0, 1.0]))


def test_r1_constants_still_pass():
    """Numbers, inputs with std=0, 0·x and x ** 0 are constants: the values and the empty errors of 0.3.2."""
    for order in (1, 2):
        m, X, Y = _xy(order)
        c = m.input(0.0, std=0.0, name="c")
        cases = [(ec.sqrt(c), 0.0), (abs(c), 0.0), (c ** 0.5, 0.0), (ec.hypot(c, 0.0), 0.0),
                 (ec.atan2(c, -1.0), math.pi), (ec.atan2(-c, -1.0), -math.pi), (ec.atan2(c, 0.0), 0.0),
                 (abs(0.0 * X), 0.0), (ec.sqrt(0.0 * X), 0.0), (ec.sqrt(X ** 0 - 1.0), 0.0), (ec.sqrt(2 * c + c), 0.0)]
        for q, v in cases:
            assert q.value == v and q.sharp == {}
            if order == 2:
                assert q.bias == 0.0
        a = ec.sqrt(ec.array([X + 1.0, 0.0]))           # a number inside an array
        assert a.values.tolist() == [1.0, 0.0] and a.gamma.tolist() == [0.25, 0.0]
        k = m.input_array([0.0, 4.0], std=0.0, name="k")
        assert ec.sqrt(k).values.tolist() == [0.0, 2.0]


def test_r1_pickle_keeps_the_dependency():
    m, X, _ = _xy()
    q = pickle.loads(pickle.dumps(X ** 3))
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(q)
    qa = pickle.loads(pickle.dumps(ec.array([X ** 3, 1.0])))
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(qa)
    # a state written by 0.3.2 or earlier (without the dependency): the sharp decides, as in 0.3.2
    c = m.input(0.0, std=0.0, name="c")
    old = object.__new__(type(c))
    old.__setstate__(c.__getstate__()[:-1])
    assert ec.sqrt(old).value == 0.0


def test_r1_an_input_of_std_0_with_a_bias_is_not_a_constant():
    """X = x + ε²b with std=0: sqrt(X*X) at 0 has the bias |b|, acos(1 − X²) and acosh(1 + X²) the bias √2·|b|; 0.3.2
    returned 0 for each. Refused, for scalars, arrays, correlated inputs and BiasOperator; without a bias, exact."""
    m = ec.Model(order=2)
    s = m.input(0.0, std=0.0, bias=0.5)
    for f in (lambda: ec.sqrt(s), lambda: ec.sqrt(s * s), lambda: abs(s * s), lambda: ec.acos(1.0 - s * s),
              lambda: ec.acosh(1.0 + s * s), lambda: ec.atan2(s ** 3, -1.0)):
        with pytest.raises(ec.NonDifferentiableError, match="bias of an input"):
            f()
    sa = m.input_array([0.0, 1.0], std=0.0, bias=[0.5, 0.0])
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(sa * sa)
    u, v = m.correlated([0.0, 0.0], cov=[[1.0, 0.0], [0.0, 0.0]], bias=[0.0, 1.0])
    with pytest.raises(ec.NonDifferentiableError):
        ec.sqrt(v * v)
    from errorcalculus.operators import BiasOperator
    with pytest.raises(ec.NonDifferentiableError):
        BiasOperator(drift=[1.0], diffusion=[[0.0]], dimension=1).apply(lambda w: ec.sqrt(w * w), at=[0.0])
    c = m.input(0.0, std=0.0)
    assert ec.sqrt(c * c).value == 0.0 and not ec.sqrt(c * c)._d


def test_r1_the_decision_reads_the_inputs_at_the_call():
    """abs(x**3) at 0 is accepted in a model of one input and one source; declaring a further input, even an
    unrelated constant with a bias, makes the next call refused (the null jet of order 2 no longer decides)."""
    m = ec.Model(order=2)
    x = m.input(0.0, std=1.0, bias=0.0)
    assert abs(x ** 3).bias == 0.0
    m.input(3.0, std=0.0, bias=1.0)
    with pytest.raises(ec.NonDifferentiableError):
        abs(x ** 3)


@pytest.mark.parametrize("certified", [False, True])
def test_r1_hypot_of_arrays_with_one_source(certified):
    """hypot of an array whose elements have a null jet of order 2, in a model of one input and one source: exact
    and dependent where the jet is null, as for scalars; refused at order 2 with two sources."""
    m = ec.Model(order=2, certified=certified) if certified else ec.Model(order=2)
    x = m.input(0.0, std=1.0, bias=0.0)
    a = ec.array([x ** 3, x ** 3])
    r = ec.hypot(a, 0.0)
    assert r.values.tolist() == [0.0, 0.0]
    m2 = ec.Model(order=2)
    y = m2.input(0.0, std=1.0, bias=0.0)
    m2.input(0.0, std=1.0, bias=0.0)
    with pytest.raises(ec.NonDifferentiableError):
        ec.hypot(ec.array([y ** 3]), 0.0)


# --- R2 --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("certified", [False, True])
def test_r2_equality_element_by_element(certified):
    m = ec.Model(order=2, certified=certified)
    x = m.input(1.0, std=1.0, bias=0.0, name="x")
    A, B = ec.array([x, 1e308]), ec.array([x, -1e308])
    assert np.asarray(A == B).tolist() == [True, False]
    assert np.asarray(A != B).tolist() == [False, True]
    assert np.asarray(ec.array([x, 2.0]) == ec.array([x + 0.0, 2.0])).tolist() == [True, True]
    assert np.asarray(ec.array([x, 2.0]) == ec.array([2 * x - x + 1e-300, 2.0])).tolist() == [True, True]
    assert np.asarray(ec.array([x, 2.0]) == ec.array([x * 1.0000000000000002, 2.0])).tolist() == [False, True]


def test_r2_bias_and_shapes():
    m = ec.Model(order=2)
    x = m.input(1.0, std=1.0, bias=0.5, name="x")
    y = m.input(1.0, std=1.0, bias=0.0, name="y")
    assert np.asarray(ec.array([x]) == ec.array([y])).tolist() == [False]
    with pytest.raises(ValueError):
        ec.array([x, 1.0]) == ec.array([x, 1.0, 2.0])  # noqa: B015


# --- R3 --------------------------------------------------------------------------------------------------------------
def test_r3_two_models_are_never_merged():
    m1, m2 = ec.Model(order=2), ec.Model(order=2)
    x = m1.input(1.0, std=1.0, bias=0.0, name="x")
    y = m2.input(1.0, std=1.0, bias=0.0, name="y")
    a = ec.array([x])
    for f in (lambda: a @ [y], lambda: [y] @ a, lambda: ec.gamma(a, [y]), lambda: np.stack([a, [y]]),
              lambda: np.concatenate([a, [y]]), lambda: a + [y], lambda: np.dot(a, [y])):
        with pytest.raises(ec.ModelMismatchError):
            f()
    assert (a @ [2.0]).gamma == 4.0                    # numbers stay numbers


def test_r3_a_number_inf_is_refused_by_stack():
    m = ec.Model(order=2)
    a = ec.array([m.input(1.0, std=1.0, bias=0.0, name="x")])
    for f in (lambda: np.stack([a, [np.inf]]), lambda: np.concatenate([a, [np.nan]])):
        with pytest.raises(ec.NonFiniteError):
            f()
    assert np.stack([a, [2.0]]).values.tolist() == [[1.0], [2.0]]


# --- R4 --------------------------------------------------------------------------------------------------------------
def test_r4_atan2_where_the_radius_overflows():
    r = 1.4e308
    m = ec.Model(order=2)
    V = m.input(r, std=1e154, bias=r, name="V")
    t = ec.atan2(V, r)
    # ∂θ/∂V = r/(V² + r²) = 1/(2r) at V = r: Γ[10¹⁵⁴ θ] = (10³⁰⁸/(2r))² = 1/2.8², A[θ] = r/(2r) − (1/(4r²))·10³⁰⁸ ≈ 1/2
    assert ec.gamma(1e154 * t) == pytest.approx(1 / 2.8 ** 2, rel=1e-14)
    assert t.bias == pytest.approx(0.5, rel=1e-14)
    Va = m.input_array([r, 1.0], std=[1e154, 0.1], bias=[r, 0.0], name="Va")
    ta = ec.atan2(Va, np.array([r, 2.0]))
    assert ta.bias[0] == pytest.approx(0.5, rel=1e-14)
    with pytest.raises(ec.NonFiniteError):             # the radius itself overflows: hypot refuses
        ec.hypot(V, r)


def test_r4_ordinary_points_keep_the_floats_of_0_3_2():
    rng = np.random.default_rng(30)
    x = rng.standard_normal(2000) * 10.0 ** rng.integers(-150, 150, 2000)
    y = rng.standard_normal(2000) * 10.0 ** rng.integers(-150, 150, 2000)
    ir = 1.0 / np.hypot(x, y)
    c, s = x * ir, y * ir
    ir2 = ir * ir
    old = (np.arctan2(y, x), c * ir, -s * ir, -2.0 * c * s * ir2, (s * s - c * c) * ir2, 2.0 * c * s * ir2)
    for a, b in zip(_rules.atan2(y, x), old):
        assert np.array_equal(a, b, equal_nan=True)


# --- R5 --------------------------------------------------------------------------------------------------------------
def test_r5_taylor2_loses_no_term():
    m = ec.Model(order=2)
    x = m.input(0.0, std=2.0 ** -30, bias=1.0, name="x")
    f = lambda t: 2.0 ** 60 * (t * t / 2 - t)  # noqa: E731
    # F = 2⁶⁰(t²/2 − t), t = b + σz (s = 1): the linear part cancels, Var = ½(2⁶⁰σ²)² Var(z²)/… = ½
    assert compare.taylor2_variance(f, [x]).variance == 0.5
    res = compare.compare_methods(f, [x], methods=["taylor2"]).results["taylor2"]
    assert res.variance == 0.5 and res.variance >= 0.0


def test_r5_closed_forms():
    """F = ab: Var = s(b²σa² + a²σb²) + s²σa²σb² without bias; with biases (βa, βb) the linear part is
    √s(b + sβb)σa z₁ + √s(a + sβa)σb z₂ (the bias moves the point of the gradient)."""
    m = ec.Model(order=2)
    x = m.input(0.3, std=0.1, name="x")
    y = m.input(-1.2, std=0.2, name="y")
    s = 0.01
    r = compare.taylor2_variance(lambda a, b: a * b, [x, y], scale=s)
    assert r.variance == pytest.approx(s * (1.44 * 0.01 + 0.09 * 0.04) + s * s * 0.01 * 0.04, rel=1e-14)
    m = ec.Model(order=2)
    x = m.input(0.3, std=0.1, bias=2.0, name="x")
    y = m.input(-1.2, std=0.2, bias=-3.0, name="y")
    r = compare.taylor2_variance(lambda a, b: a * b, [x, y], scale=s)
    exact = s * ((-1.2 + s * -3.0) ** 2 * 0.01 + (0.3 + s * 2.0) ** 2 * 0.04) + s * s * 0.01 * 0.04
    assert r.variance == pytest.approx(exact, rel=1e-14)


# --- R6 --------------------------------------------------------------------------------------------------------------
def test_r6_correlated_near_the_largest_float():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = ec.Model(order=2)
        u, v = m.correlated([0.0, 0.0], cov=[[1e308, 0.0], [0.0, 0.0]], bias=[0.0, 0.0])
        assert ec.gamma(u) == pytest.approx(1e308, rel=1e-14) and ec.gamma(v) == 0.0
        m = ec.Model(order=2)
        u, v = m.correlated([0.0, 0.0], cov=[[1.7e308, 1e308], [1e308, 1.7e308]])
        assert ec.gamma(u) == pytest.approx(1.7e308, rel=1e-14) and ec.gamma(u, v) == pytest.approx(1e308, rel=1e-14)


def test_r6_the_readings_of_the_covariance_near_the_largest_float():
    """covariance_matrix, correlation_matrix, QuantityArray.cov and BiasOperator symmetrise without overflow (0.3.2
    refused them with NonFiniteError, or with two RuntimeWarning of NumPy and a misleading message)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = ec.Model(order=2)
        u, v = m.correlated([0.0, 0.0], cov=[[1e308, 0.0], [0.0, 1.0]], bias=0.0)
        assert ec.covariance_matrix([u, v]).tolist() == [[1e308, 0.0], [0.0, 1.0]]
        assert ec.array([u, v]).cov().tolist() == [[1e308, 0.0], [0.0, 1.0]]
        assert ec.correlation_matrix([u, v]).tolist() == [[1.0, 0.0], [0.0, 1.0]]
        L = ec.BiasOperator(drift=[0.0, 0.0], diffusion=[[1.7e308, 1e308], [1e308, 1.7e308]], dimension=2)
        assert L.apply(lambda a, b: 1e-200 * a * b, at=[1.0, 1.0]) == pytest.approx(1e108, rel=1e-14)


def test_r6_ordinary_covariances_unchanged():
    rng = np.random.default_rng(6)
    G = rng.standard_normal((4, 4))
    C = G @ G.T
    m = ec.Model(order=2)
    qs = m.correlated(np.zeros(4), cov=C)
    M = ec.covariance_matrix(qs)
    assert np.max(np.abs(M - C)) <= 1e-14 * 4 * np.max(np.abs(C))
