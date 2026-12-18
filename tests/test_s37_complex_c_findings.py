"""Arrays of complex quantities at the points where the review found them unlike the real arrays: 0-d arrays,
booleans, integers beyond the floats, == with a sequence that holds an unsupported element. The rule: a complex array
behaves as the real array at the same entry point; the real twins are tested too, and stay as they were."""
import math

import numpy as np
import pytest

import errorcalculus as ec

BIG = 10 ** 400


def setup():
    m = ec.Model(order=2)
    a = m.input(2.0, std=1.0, bias=0.5, name="a")
    q0 = m.input_array(np.array(2.0), std=1.0, bias=0.0, name="q0")
    qa = m.input_array([1.0, 2.0], std=1.0, bias=0.0, name="qa")
    Z = m.complex_input_array(1 + 1j, std=1.0, pseudo_variance=0.25, bias=0.0, name="Z")
    ca = m.complex_input_array([1 + 1j, 2 - 1j], std=1.0, pseudo_variance=0.0, bias=0.0, name="ca")
    return m, a, q0, qa, Z, ca


def same(p, q):
    """The same propagated data, bit for bit (value with its sign of zero, sharp, bias)."""
    return (p.value == q.value and math.copysign(1.0, p.value) == math.copysign(1.0, q.value) and p._s == q._s
            and p._a == q._a)


def same_c(F, H):
    return same(F.real, H.real) and same(F.imag, H.imag)


def kind(r):
    return type(r).__name__ + (f"{r.shape}" if hasattr(r, "shape") and not isinstance(r, np.generic) else "")


# --- 1. 0-d arrays --------------------------------------------------------------------------------------------------
# (real twin, its type; complex case, its type; the scalar computation of the element, for the parity)
ZERO_D = [
    ("+ 1", lambda S: S["q0"] + 1, "QuantityArray()", lambda S: S["Z"] + 1, "ComplexQuantityArray()",
     lambda S: S["z"] + 1),
    ("1 +", lambda S: 1 + S["q0"], "QuantityArray()", lambda S: 1 + S["Z"], "ComplexQuantityArray()",
     lambda S: 1 + S["z"]),
    ("* itself", lambda S: S["q0"] * S["q0"], "QuantityArray()", lambda S: S["Z"] * S["Z"], "ComplexQuantityArray()",
     lambda S: S["z"] * S["z"]),
    ("* a quantity", lambda S: S["q0"] * S["a"], "QuantityArray()", lambda S: S["Z"] * S["a"],
     "ComplexQuantityArray()", lambda S: S["z"] * S["a"]),
    ("quantity *", lambda S: S["a"] * S["q0"], "QuantityArray()", lambda S: S["F"] * S["q0"],
     "ComplexQuantityArray()", lambda S: S["F"] * S["q0"][()]),
    ("* 1j", lambda S: S["q0"] * 2.0, "QuantityArray()", lambda S: S["q0"] * 1j, "ComplexQuantityArray()",
     lambda S: S["q0"][()] * 1j),
    ("+ 0-d ndarray", lambda S: S["q0"] + np.array(1.0), "QuantityArray()", lambda S: S["Z"] + np.array(1j),
     "ComplexQuantityArray()", lambda S: S["z"] + 1j),
    ("real 0-d + 0-d complex ndarray", lambda S: np.array(1.0) + S["q0"], "QuantityArray()",
     lambda S: S["q0"] + np.array(1j), "ComplexQuantityArray()", lambda S: S["q0"][()] + 1j),
    ("/ 2", lambda S: S["q0"] / 2, "QuantityArray()", lambda S: S["Z"] / 2, "ComplexQuantityArray()",
     lambda S: S["z"] / 2),
    ("** 2", lambda S: S["q0"] ** 2, "QuantityArray()", lambda S: S["Z"] ** 2, "ComplexQuantityArray()",
     lambda S: S["z"] ** 2),
    ("** 0.5", lambda S: S["q0"] ** 0.5, "QuantityArray()", lambda S: S["Z"] ** 0.5, "ComplexQuantityArray()",
     lambda S: S["z"] ** 0.5),
    ("2 **", lambda S: 2 ** S["q0"], "QuantityArray()", lambda S: 2 ** S["Z"], "ComplexQuantityArray()",
     lambda S: 2 ** S["z"]),
    ("np.add", lambda S: np.add(S["q0"], 1), "QuantityArray()", lambda S: np.add(S["Z"], 1),
     "ComplexQuantityArray()", lambda S: S["z"] + 1),
    ("np.multiply by 1j", lambda S: np.multiply(S["q0"], 2.0), "QuantityArray()", lambda S: np.multiply(S["q0"], 1j),
     "ComplexQuantityArray()", lambda S: S["q0"][()] * 1j),
    ("np.exp", lambda S: np.exp(S["q0"]), "QuantityArray()", lambda S: np.exp(S["Z"]), "ComplexQuantityArray()",
     lambda S: ec.exp(S["z"])),
    ("ec.exp", lambda S: ec.exp(S["q0"]), "QuantityArray()", lambda S: ec.exp(S["Z"]), "ComplexQuantityArray()",
     lambda S: ec.exp(S["z"])),
    ("ec.log", lambda S: ec.log(S["q0"]), "QuantityArray()", lambda S: ec.log(S["Z"]), "ComplexQuantityArray()",
     lambda S: ec.log(S["z"])),
    ("np.sqrt", lambda S: np.sqrt(S["q0"]), "QuantityArray()", lambda S: np.sqrt(S["Z"]), "ComplexQuantityArray()",
     lambda S: ec.sqrt(S["z"])),
    ("np.square", lambda S: np.square(S["q0"]), "QuantityArray()", lambda S: np.square(S["Z"]),
     "ComplexQuantityArray()", lambda S: S["z"] ** 2),
    ("np.reciprocal", lambda S: 1.0 / S["q0"], "QuantityArray()", lambda S: np.reciprocal(S["Z"]),
     "ComplexQuantityArray()", lambda S: 1.0 / S["z"]),
    ("abs", lambda S: abs(S["q0"]), "QuantityArray()", lambda S: abs(S["Z"]), "QuantityArray()",
     lambda S: abs(S["z"])),
    ("np.absolute", lambda S: np.absolute(S["q0"]), "QuantityArray()", lambda S: np.absolute(S["Z"]),
     "QuantityArray()", lambda S: abs(S["z"])),
    ("unary -", lambda S: -S["q0"], "QuantityArray()", lambda S: -S["Z"], "ComplexQuantityArray()",
     lambda S: -S["z"]),
    ("np.negative", lambda S: np.negative(S["q0"]), "QuantityArray()", lambda S: np.negative(S["Z"]),
     "ComplexQuantityArray()", lambda S: -S["z"]),
]


def _scope():
    m, a, q0, qa, Z, ca = setup()
    return {"m": m, "a": a, "q0": q0, "qa": qa, "Z": Z, "z": Z[()], "ca": ca, "F": ca[0]}


@pytest.mark.parametrize("case", ZERO_D, ids=[c[0] for c in ZERO_D])
def test_an_operation_on_a_0d_array_gives_a_0d_array_as_the_real_arrays(case):
    _, real, real_kind, cx, cx_kind, scalar = case
    S = _scope()
    assert kind(real(S)) == real_kind                                    # the real twin, unchanged
    r = cx(S)
    assert kind(r) == cx_kind
    e, s = r[()], scalar(S)                                              # the element: the scalar computation
    if cx_kind.startswith("Complex"):
        assert same_c(e, s)
    else:
        assert same(e, s)


@pytest.mark.parametrize("label, real, cx", [
    ("sum", lambda S: S["q0"].sum(), lambda S: S["Z"].sum()),
    ("mean", lambda S: S["q0"].mean(), lambda S: S["Z"].mean()),
    ("np.sum", lambda S: np.sum(S["q0"]), lambda S: np.sum(S["Z"])),
    ("sum of 1-d", lambda S: S["qa"].sum(), lambda S: S["ca"].sum()),
    ("sum over every axis", lambda S: S["qa"].sum(axis=0), lambda S: S["ca"].sum(axis=0)),
    ("@", lambda S: S["qa"] @ S["qa"], lambda S: S["ca"] @ S["ca"]),
    ("np.dot", lambda S: np.dot(S["qa"], S["qa"]), lambda S: np.dot(S["ca"], S["ca"])),
    ("[()]", lambda S: S["q0"][()], lambda S: S["Z"][()]),
    ("[...]", lambda S: S["q0"][...], lambda S: S["Z"][...]),
    ("[0] of 1-d", lambda S: S["qa"][0], lambda S: S["ca"][0]),
    ("[np.int64(1)] of 1-d", lambda S: S["qa"][np.int64(1)], lambda S: S["ca"][np.int64(1)]),
    ("[0, ...] of 1-d", lambda S: S["qa"][0, ...], lambda S: S["ca"][0, ...]),
    ("reshape(())", lambda S: S["qa"][:1].reshape(()), lambda S: S["ca"][:1].reshape(())),
    ("T of 0-d", lambda S: S["q0"].T, lambda S: S["Z"].T),
    ("transpose of 0-d", lambda S: S["q0"].transpose(), lambda S: S["Z"].transpose()),
    ("tolist of 0-d", lambda S: S["q0"].tolist(), lambda S: S["Z"].tolist()),
    ("ec.abs2", lambda S: ec.abs2(S["q0"]), lambda S: ec.abs2(S["Z"])),
    ("ec.angle", lambda S: ec.angle(S["q0"]), lambda S: ec.angle(S["Z"])),
])
def test_a_reduction_an_index_and_abs2_angle_give_the_element_as_the_real_arrays(label, real, cx):
    S = _scope()
    r, c = real(S), cx(S)
    assert type(r).__name__ == "Quantity"                                # the real twin, unchanged
    assert type(c).__name__ == ("Quantity" if label in ("ec.abs2", "ec.angle") else "ComplexQuantity")


@pytest.mark.parametrize("label, real, cx, shape", [
    ("[None]", lambda S: S["q0"][None], lambda S: S["Z"][None], (1,)),
    ("reshape(1)", lambda S: S["q0"].reshape(1), lambda S: S["Z"].reshape(1), (1,)),
    ("ravel", lambda S: S["q0"].ravel(), lambda S: S["Z"].ravel(), (1,)),
    ("stack of two 0-d", lambda S: np.stack([S["q0"], S["q0"]]), lambda S: np.stack([S["Z"], S["Z"]]), (2,)),
    ("stack with a 0-d ndarray", lambda S: np.stack([ec.array(S["a"]), np.array(1.0)]),
     lambda S: np.stack([ec.array(S["F"]), np.array(1j)]), (2,)),
    ("conj", lambda S: S["q0"], lambda S: S["Z"].conj(), ()),
    ("construction", lambda S: ec.array(S["a"]), lambda S: ec.array(S["F"]), ()),
])
def test_structure_of_a_0d_array_as_the_real_arrays(label, real, cx, shape):
    S = _scope()
    r, c = real(S), cx(S)
    assert type(r).__name__ == "QuantityArray" and r.shape == shape
    assert type(c).__name__ == "ComplexQuantityArray" and c.shape == shape


def test_equality_of_0d_arrays_is_a_numpy_boolean_as_the_real_arrays():
    S = _scope()
    q0, Z = S["q0"], S["Z"]
    for r in (q0 == q0, q0 == 2.0, q0 != q0):                            # the real twins
        assert isinstance(r, np.bool_)
    for r in (Z == Z, Z == 1 + 1j, Z != Z, Z == None, np.equal(Z, Z), np.not_equal(Z, Z)):  # noqa: E711
        assert isinstance(r, np.bool_)
    assert bool(Z == Z) and not bool(Z != Z) and not bool(Z == 1 + 1j) and not bool(Z == None)  # noqa: E711


def test_a_0d_complex_ndarray_operand_keeps_its_shape():
    S = _scope()
    Z, q0 = S["Z"], S["q0"]
    for r in (Z + np.array(1j), Z * np.array(2 - 1j), q0 + np.array(1j), np.array(1j) * q0):
        assert type(r).__name__ == "ComplexQuantityArray" and r.shape == ()
    assert same_c((Z * np.array(2 - 1j))[()], Z[()] * (2 - 1j))


# --- 2. booleans ----------------------------------------------------------------------------------------------------
def test_booleans_are_the_numbers_one_and_zero_where_the_real_arrays_take_them():
    S = _scope()
    m, a, qa, ca, F = S["m"], S["a"], S["qa"], S["ca"], S["F"]
    # the real twins, unchanged
    assert ec.array([a, True]).values.tolist() == [2.0, 1.0]
    assert ec.exp([a, True]).values.tolist() == [math.exp(2.0), math.e]
    assert (qa * [True, 2.0]).values.tolist() == [1.0, 4.0]
    assert m.input_array([True, False], std=1.0, bias=0.0).values.tolist() == [1.0, 0.0]
    with pytest.raises(ec.InputError):
        ec.array([a, np.True_])                                          # a NumPy boolean: refused by the real array
    with pytest.raises(ec.InputError):
        m.input(True, std=1.0, bias=0.0)                                 # a scalar input: refused
    # the complex arrays: the same numbers
    A = ec.array([a, 1j, True])
    assert A.values.tolist() == [2 + 0j, 1j, 1 + 0j]
    assert same_c(A[2], ec.array([a, 1j, 1.0])[2])
    assert ec.array([F, False]).values.tolist() == [1 + 1j, 0j]
    assert same_c(ec.exp([a, True, 1j])[1], ec.exp([a, 1.0, 1j])[1])
    assert same_c((a * [True, 1j])[0], (a * [1.0, 1j])[0])
    assert same_c((ca * [True, 1j])[0], ca[0] * 1.0)
    X = m.complex_input_array([True, False], std=1.0, pseudo_variance=0.0, bias=0.0)
    assert X.values.tolist() == [1 + 0j, 0j]
    Y = m.complex_input_array([1.0, 2.0], std=True, pseudo_variance=False, bias=False)
    assert Y.hermitian_gamma.tolist() == pytest.approx([1.0, 1.0])
    assert ec.complex_quantity(qa, [True, False]).values.tolist() == [1 + 1j, 2 + 0j]
    with pytest.raises(ec.InputError):
        ec.array([a, 1j, np.True_])                                      # as the real array
    with pytest.raises(ec.InputError):
        m.complex_input(True, std=1.0, pseudo_variance=0.0, bias=0.0)    # as Model.input
    with pytest.raises(ec.InputError):
        ec.complex_quantity(a, True)                                     # two scalars: as Model.input


def test_compare_methods_still_refuses_a_boolean_output():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0, name="x")
    with pytest.raises(ec.ComparisonError, match="bool"):
        ec.compare_methods(lambda t: t > 1.0, [x], methods=("sigma_points",), complex_output=True)


# --- 3. integers beyond the floats ----------------------------------------------------------------------------------
@pytest.mark.parametrize("label, fn, exc", [
    ("a * [1j, BIG]", lambda S: S["a"] * [1j, BIG], ec.UnsupportedOperationError),
    ("[1j, BIG] * a", lambda S: [1j, BIG] * S["a"], ec.UnsupportedOperationError),
    ("ca * [1j, BIG]", lambda S: S["ca"] * [1j, BIG], ec.UnsupportedOperationError),
    ("ca * BIG", lambda S: S["ca"] * BIG, ec.UnsupportedOperationError),
    ("ca + BIG", lambda S: S["ca"] + BIG, ec.UnsupportedOperationError),
    ("F * BIG", lambda S: S["F"] * BIG, ec.UnsupportedOperationError),
    ("F ** BIG", lambda S: S["F"] ** BIG, ec.UnsupportedOperationError),
    ("ca ** [1, BIG]", lambda S: S["ca"] ** [1, BIG], ec.UnsupportedOperationError),
    ("ca @ [1, BIG]", lambda S: S["ca"] @ [1, BIG], ec.UnsupportedOperationError),
    ("ca @ [1j, BIG]", lambda S: S["ca"] @ [1j, BIG], ec.UnsupportedOperationError),
    ("stack", lambda S: np.stack([S["ca"], [1, BIG]]), ec.UnsupportedOperationError),
    ("object array", lambda S: S["ca"] * np.array([1j, BIG], dtype=object), ec.UnsupportedOperationError),
    ("ec.array", lambda S: ec.array([S["F"], BIG]), ec.InputError),
    ("ec.exp of a list", lambda S: ec.exp([S["a"], 1j, BIG]), ec.InputError),
    ("complex_quantity(BIG, a)", lambda S: ec.complex_quantity(BIG, S["a"]), ec.InputError),
    ("complex_quantity(a, BIG)", lambda S: ec.complex_quantity(S["a"], BIG), ec.InputError),
    ("complex_quantity(qa, BIG)", lambda S: ec.complex_quantity(S["qa"], BIG), ec.InputError),
    ("complex_quantity(qa, [1, BIG])", lambda S: ec.complex_quantity(S["qa"], [1, BIG]), ec.InputError),
    ("complex_input", lambda S: S["m"].complex_input(BIG, std=1.0, pseudo_variance=0.0), ec.InputError),
    ("complex_input std", lambda S: S["m"].complex_input(1.0, std=BIG, pseudo_variance=0.0), ec.InputError),
    ("complex_input variance", lambda S: S["m"].complex_input(1.0, variance=BIG, pseudo_variance=0.0),
     ec.InputError),
    ("complex_input_array", lambda S: S["m"].complex_input_array([1, BIG], std=1.0, pseudo_variance=0.0),
     ec.InputError),
    ("complex_input_array std", lambda S: S["m"].complex_input_array([1, 2], std=[1, BIG], pseudo_variance=0.0),
     ec.InputError),
])
def test_an_integer_beyond_the_floats_is_refused_by_name(label, fn, exc):
    S = _scope()
    with pytest.raises(exc, match="beyond the range of the floats") as info:
        fn(S)
    assert isinstance(info.value, ec.ErrorCalculusError)


def test_an_integer_beyond_the_floats_is_equal_to_nothing():
    S = _scope()
    ca, F = S["ca"], S["F"]
    assert (ca == [1j, BIG]).tolist() == [False, False]
    assert (ca != [1j, BIG]).tolist() == [True, True]
    assert (F == BIG) is False and (F != BIG) is True
    assert (ca == BIG).tolist() == [False, False]


def test_the_real_engine_keeps_its_overflow_on_an_integer_beyond_the_floats():
    """The real engine is not touched by this lot: its scalar paths still raise a bare OverflowError."""
    S = _scope()
    for fn in (lambda: S["a"] * BIG, lambda: S["qa"] * BIG, lambda: ec.array([S["a"], BIG])):
        with pytest.raises(OverflowError):
            fn()


# --- 4. == with a sequence that holds an unsupported element --------------------------------------------------------
def test_equality_with_a_sequence_compares_element_by_element():
    S = _scope()
    m, a, ca, F = S["m"], S["a"], S["ca"], S["F"]
    G = ca[1]
    assert (ca == [F, None]).tolist() == [True, False]
    assert ([F, None] == ca).tolist() == [True, False]                  # reflected
    assert (ca != [F, None]).tolist() == [False, True]
    assert (ca == [F, "x"]).tolist() == [True, False]
    assert (ca == [None, G]).tolist() == [False, True]
    assert (ca == ["x", None]).tolist() == [False, False]
    assert (ca == [F, G]).tolist() == [True, True]
    assert (ca == [F, a]).tolist() == [True, False]
    assert np.equal(ca, [F, None]).tolist() == [True, False]
    assert np.not_equal(ca, [F, None]).tolist() == [False, True]
    other = ec.Model(order=2).input(1.0, std=1.0, bias=0.0)
    assert (ca == [F, other]).tolist() == [True, False]                 # another model: False, element by element
    assert (ca == [[F, None], [None, G]]).tolist() == [[True, False], [False, True]]   # broadcast
    O = np.empty(2, dtype=object)
    O[0], O[1] = F, None
    assert (ca == O).tolist() == [True, False]
    for r in (ca == [F, None], ca == ["x", None], ca == None):           # noqa: E711 - the same type of output
        assert isinstance(r, np.ndarray) and r.dtype == bool and r.shape == (2,)


def test_equality_with_a_sequence_of_another_shape_raises():
    S = _scope()
    ca, F = S["ca"], S["F"]
    with pytest.raises(ec.InputError):
        ca == [[F], None]                                                # ragged: no shape
    with pytest.raises(ec.InputError):
        ca == [F, None, None]                                            # does not broadcast


def test_the_real_equality_with_such_a_sequence_is_unchanged():
    """The real arrays raise on a sequence with an unsupported element (the real engine, not touched here)."""
    S = _scope()
    qa, a = S["qa"], S["a"]
    with pytest.raises(ec.InputError):
        qa == [a, None]
    assert (qa == ["x", None]).tolist() == [False, False]
    assert (qa == None).tolist() == [False, False]                      # noqa: E711
