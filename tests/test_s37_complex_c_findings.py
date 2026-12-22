"""Arrays of complex quantities at the points where the review found them unlike the real arrays: 0-d arrays,
booleans, integers beyond the floats, == with a sequence that holds an unsupported element. The rule: a complex array
behaves as the real array at the same entry point; the real twins are tested too, and stay as they were."""
import decimal
import fractions
import math
import warnings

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
    assert ec.array([a, np.True_]).values.tolist() == [2.0, 1.0]          # real 0.4.0: as Python True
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
        ec.array([a, 1j, np.True_])                                      # complex constructor: historical refusal
    with pytest.raises(ec.InputError):
        m.complex_input(True, std=1.0, pseudo_variance=0.0, bias=0.0)    # as Model.input
    with pytest.raises(ec.InputError):
        ec.complex_quantity(a, True)                                     # two scalars: as Model.input


def test_the_booleans_of_a_boolean_array_are_numbers_in_array_as_for_the_real_array():
    S = _scope()
    a, F = S["a"], S["F"]
    # the real twins, unchanged
    assert ec.array([a, np.array(True)]).values.tolist() == [2.0, 1.0]
    assert ec.array([[a, 1.0], np.array([True, False])]).values.tolist() == [[2.0, 1.0], [1.0, 0.0]]
    for seq in ([a, np.True_], [a, np.array([True, False])[0]]):
        assert ec.array(seq).values.tolist() == [2.0, 1.0]
    # the complex arrays: the same numbers, each element that of 1.0 and 0.0
    A = ec.array([F, np.array(True)])
    assert A.values.tolist() == [1 + 1j, 1 + 0j] and same_c(A[1], ec.array([F, 1.0])[1])
    B = ec.array([[F, 1j], np.array([True, False])])
    assert B.shape == (2, 2) and B.values.tolist() == [[1 + 1j, 1j], [1 + 0j, 0j]]
    C = ec.array([[F, 1j], [1.0, 0.0]])
    assert same_c(B[1, 0], C[1, 0]) and same_c(B[1, 1], C[1, 1])
    assert (S["ca"] * [F, np.array(False)]).values.tolist() == [2j, 0j]
    for bad in ([F, np.True_], [F, np.array([True, False])[0]]):        # a NumPy boolean alone: refused, as there
        with pytest.raises(ec.InputError):
            ec.array(bad)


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
    # an operand that holds quantities: refused as an operand too (it went through the constructor first)
    ("ca * [a, BIG]", lambda S: S["ca"] * [S["a"], BIG], ec.UnsupportedOperationError),
    ("ca + [F, BIG]", lambda S: S["ca"] + [S["F"], BIG], ec.UnsupportedOperationError),
    ("ca - [a, BIG]", lambda S: S["ca"] - [S["a"], BIG], ec.UnsupportedOperationError),
    ("ca / [F, BIG]", lambda S: S["ca"] / [S["F"], BIG], ec.UnsupportedOperationError),
    ("ca ** [a, BIG]", lambda S: S["ca"] ** [S["a"], BIG], ec.UnsupportedOperationError),
    ("[a, BIG] * ca", lambda S: [S["a"], BIG] * S["ca"], ec.UnsupportedOperationError),
    ("[F, BIG] + ca", lambda S: [S["F"], BIG] + S["ca"], ec.UnsupportedOperationError),
    ("[a, BIG] / ca", lambda S: [S["a"], BIG] / S["ca"], ec.UnsupportedOperationError),
    ("np.multiply(ca, [a, BIG])", lambda S: np.multiply(S["ca"], [S["a"], BIG]), ec.UnsupportedOperationError),
    ("np.add([F, BIG], ca)", lambda S: np.add([S["F"], BIG], S["ca"]), ec.UnsupportedOperationError),
    ("ca @ [a, BIG]", lambda S: S["ca"] @ [S["a"], BIG], ec.UnsupportedOperationError),
    ("[F, BIG] @ ca", lambda S: [S["F"], BIG] @ S["ca"], ec.UnsupportedOperationError),
    ("np.dot(ca, [F, BIG])", lambda S: np.dot(S["ca"], [S["F"], BIG]), ec.UnsupportedOperationError),
    ("np.dot([a, BIG], ca)", lambda S: np.dot([S["a"], BIG], S["ca"]), ec.UnsupportedOperationError),
    ("ca * [[a], [BIG]]", lambda S: S["ca"] * [[S["a"]], [BIG]], ec.UnsupportedOperationError),
    ("ca * [[F, BIG]]", lambda S: S["ca"] * [[S["F"], BIG]], ec.UnsupportedOperationError),
    ("object array of a quantity", lambda S: S["ca"] * _objs(S["a"], BIG), ec.UnsupportedOperationError),
    ("F * [a, BIG]", lambda S: S["F"] * [S["a"], BIG], ec.UnsupportedOperationError),
    ("a * [F, BIG]", lambda S: S["a"] * [S["F"], BIG], ec.UnsupportedOperationError),
    ("qa * [F, BIG]", lambda S: S["qa"] * [S["F"], BIG], ec.UnsupportedOperationError),
    ("concatenate with a quantity", lambda S: np.concatenate([S["ca"], [S["a"], BIG]]), ec.UnsupportedOperationError),
    ("stack with a complex quantity", lambda S: np.stack([S["ca"], [S["F"], BIG]]), ec.UnsupportedOperationError),
    ("ec.abs2 of a list", lambda S: ec.abs2([S["F"], BIG]), ec.UnsupportedOperationError),
    ("ec.angle of a list", lambda S: ec.angle([S["F"], BIG]), ec.UnsupportedOperationError),
    ("hermitian_gamma of two", lambda S: ec.hermitian_gamma(S["ca"], [S["F"], BIG]), ec.UnsupportedOperationError),
    ("ec.array", lambda S: ec.array([S["F"], BIG]), ec.InputError),
    # a list given to exp (and the other elementary functions) is converted by ``array``, a constructor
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


def _objs(*xs):
    o = np.empty(len(xs), dtype=object)
    for i, x in enumerate(xs):
        o[i] = x
    return o


@pytest.mark.parametrize("label, fn, name", [
    ("complex_input_array values", lambda S: S["m"].complex_input_array([1, BIG], std=1.0, pseudo_variance=0.0),
     "values"),
    ("complex_input_array std", lambda S: S["m"].complex_input_array([1, 2], std=[1, BIG], pseudo_variance=0.0),
     "std"),
    ("complex_input_array variance",
     lambda S: S["m"].complex_input_array([1, 2], variance=[1, BIG], pseudo_variance=0.0), "variance"),
    ("complex_input_array pseudo_variance",
     lambda S: S["m"].complex_input_array([1, 2], std=1.0, pseudo_variance=[0, BIG]), "pseudo_variance"),
    ("complex_input_array bias",
     lambda S: S["m"].complex_input_array([1, 2], std=1.0, pseudo_variance=0.0, bias=[0, BIG]), "bias"),
    ("complex_quantity(qa, BIG)", lambda S: ec.complex_quantity(S["qa"], BIG), "im"),
    ("complex_quantity(BIG, qa)", lambda S: ec.complex_quantity(BIG, S["qa"]), "re"),
    ("complex_quantity(qa, [1, BIG])", lambda S: ec.complex_quantity(S["qa"], [1, BIG]), "im"),
    ("complex_quantity([a, BIG], 0.0)", lambda S: ec.complex_quantity([S["a"], BIG], 0.0), "re"),
    # the scalar twins, unchanged
    ("complex_input pseudo_variance", lambda S: S["m"].complex_input(1.0, std=1.0, pseudo_variance=BIG),
     "pseudo_variance"),
    ("complex_quantity(a, BIG)", lambda S: ec.complex_quantity(S["a"], BIG), "im"),
])
def test_a_constructor_names_the_argument_that_holds_an_integer_beyond_the_floats(label, fn, name):
    S = _scope()
    prefix = f"{name} must be finite" if label == "complex_quantity(a, BIG)" else name
    with pytest.raises(ec.InputError, match=f"^{prefix}: an integer of 1329 bits lies beyond the range of the floats"):
        fn(S)


def test_an_integer_beyond_the_floats_is_equal_to_nothing():
    S = _scope()
    ca, F = S["ca"], S["F"]
    assert (ca == [1j, BIG]).tolist() == [False, False]
    assert (ca != [1j, BIG]).tolist() == [True, True]
    assert (F == BIG) is False and (F != BIG) is True
    assert (ca == BIG).tolist() == [False, False]
    assert (ca == [F, BIG]).tolist() == [True, False]                   # beside a quantity (a bare OverflowError for a
    assert (ca == [S["a"], BIG]).tolist() == [False, False]             # real one before)
    assert ([F, BIG] != ca).tolist() == [False, True]


def test_the_real_engine_names_an_integer_beyond_the_floats():
    """The real paths inherit the named operand refusal of 0.3.4."""
    S = _scope()
    for fn in (lambda: S["a"] * BIG, lambda: S["qa"] * BIG, lambda: ec.array([S["a"], BIG]),
               lambda: ec.abs2([S["a"], BIG]), lambda: ec.angle([S["a"], BIG]), lambda: ec.exp([S["a"], BIG])):
        with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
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


def _scalar_eq(x, y):
    return bool(x == y)


def test_equality_with_a_sequence_gives_what_the_scalar_equality_gives_for_each_element():
    """A number that is not finite, a complex number beside a quantity of a certified model: False there, as the scalar
    == gives (they raised NonFiniteError, UncertifiedError for the whole array)."""
    S = _scope()
    ca, F = S["ca"], S["F"]
    G = ca[1]
    nan, inf = float("nan"), float("inf")
    mc = ec.Model(order=2, certified=True)
    xc = mc.input(1.0, std=0.5, bias=0.0, name="xc")
    qc = mc.input_array([1.0, 2.0], std=0.5, bias=0.0, name="qc")
    cases = [
        (ca, [F, nan]), (ca, [nan, F]), (ca, [F, inf]), (ca, [F, complex(nan, 1.0)]), (ca, [F, np.float64(nan)]),
        (ca, [1j, xc]), (ca, [xc, 1j]), (ca, [F, xc]), (ca, _objs(F, nan)), (qc, [qc[0], 1j]), (qc, [1j, 2.0]),
        (qc, [qc[0], F]),
    ]
    for A, seq in cases:
        want = [_scalar_eq(A[i], seq[i]) for i in range(2)]                # the scalar ==, element by element
        assert (A == seq).tolist() == want, (A, seq)
        assert (seq == A).tolist() == want                                   # reflected
        assert (A != seq).tolist() == [not w for w in want]
        assert np.equal(A, seq).tolist() == want
    assert (ca == [F, nan]).tolist() == [True, False]
    assert (ca == [[F, nan], [nan, G]]).tolist() == [[True, False], [False, True]]   # broadcast
    assert (qc == [qc[0], 1j]).tolist() == [True, False]
    assert (ca == [1j, xc]).tolist() == [False, False]


@pytest.mark.parametrize("label, fn", [
    ("U", lambda ca: ca == np.array(["a", "b", "c"])), ("S", lambda ca: ca == np.array([b"a", b"b", b"c"])),
    ("object of strings", lambda ca: ca == _objs("a", "b", "c")),
    ("reflected", lambda ca: np.array(["a", "b", "c"]) == ca),
    ("reflected S", lambda ca: np.array([b"a", b"b", b"c"]) == ca),
    ("reflected object", lambda ca: _objs("a", "b", "c") == ca),
    ("!=", lambda ca: ca != np.array(["a", "b", "c"])),
    ("np.equal", lambda ca: np.equal(ca, np.array(["a", "b", "c"]))),
    ("2-d", lambda ca: ca == np.array([["a", "b", "c"]] * 2)),
    ("list", lambda ca: ca == ["a", "b", "c"]),
])
def test_equality_with_an_array_of_strings_of_another_shape_raises_input_error(label, fn):
    S = _scope()
    # NumPy 1.x array operators announce, by a DeprecationWarning of NumPy itself, the refusal they then propagate;
    # the operator under test stays the same on every version.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "elementwise comparison failed", DeprecationWarning)
        with pytest.raises(ec.InputError, match="cannot be broadcast"):
            fn(S["ca"])


def test_equality_with_an_array_of_strings_that_broadcasts_is_false_element_by_element():
    S = _scope()
    ca, Z, F = S["ca"], S["Z"], S["F"]
    assert not _scalar_eq(F, "a") and not _scalar_eq(F, b"a")             # the scalar ==
    for r in (ca == np.array(["a", "b"]), ca == np.array([b"a", b"b"]), np.array(["a", "b"]) == ca,
              ca == np.array("a"), ca == _objs("a", "b")):
        assert isinstance(r, np.ndarray) and r.dtype == bool and r.tolist() == [False, False]
    assert (ca != np.array(["a", "b"])).tolist() == [True, True]
    assert (ca == np.array([["a", "b"], ["c", "d"]])).shape == (2, 2)
    assert (Z == np.array(["a", "b", "c"])).tolist() == [False, False, False]


def test_the_real_equality_with_such_a_sequence_is_elementwise():
    """Real 0.4.0: an unsupported leaf is unequal, as for the complex arrays."""
    S = _scope()
    qa, a = S["qa"], S["a"]
    assert (qa == [a, None]).tolist() == [bool(qa[0] == a), False]
    assert (qa == ["x", None]).tolist() == [False, False]
    assert (qa == None).tolist() == [False, False]                      # noqa: E711
    assert (qa == [qa[0], float("nan")]).tolist() == [True, False]
    with pytest.raises(ec.InputError):
        qa == np.array(["a", "b", "c"])                                  # named since 0.3.4


# --- 5. subclasses of ndarray in a sequence; real numbers of Python kept as objects by NumPy -------------------------
def _fill(shape, first, other):
    """A nested list of the given shape: ``first`` in its first position, ``other`` elsewhere."""
    if not shape:
        return first
    out = [_fill(shape[1:], other, other) for _ in range(shape[0])]
    out[0] = _fill(shape[1:], first, other)
    return out


def _same_result(r, s):
    """The same result, bit for bit, element by element (complex or real arrays, boolean arrays)."""
    if isinstance(r, np.ndarray):
        return isinstance(s, np.ndarray) and r.dtype == s.dtype and r.shape == s.shape and r.tolist() == s.tolist()
    if type(r) is not type(s) or r.shape != s.shape:
        return False
    eq = same_c if isinstance(r, ec.ComplexQuantityArray) else same
    return all(eq(r[ix], s[ix]) for ix in np.ndindex(r.shape))


def _ro(x):
    x = np.array(x)
    x.setflags(write=False)
    return x


SUBCLASSES = [
    ("matrix bool 1x1", lambda: np.matrix([[False]])),
    ("matrix bool 1x2", lambda: np.matrix([[False, True]])),
    ("matrix float 1x2", lambda: np.matrix([[2.0, 3.0]])),
    ("matrix complex 1x2", lambda: np.matrix([[2j, 3.0]])),
    ("matrix int 2x1", lambda: np.matrix([[4], [5]])),
    ("masked bool", lambda: np.ma.array([True, True], mask=[False, True])),
    ("masked float", lambda: np.ma.array([1.0, 5.0], mask=[False, True])),
    ("masked complex", lambda: np.ma.array([1j, 5.0], mask=[False, True])),
    ("masked without mask", lambda: np.ma.array([1.0, 5.0])),
    ("read-only", lambda: _ro([2.0, 3.0])),
    ("view with a step", lambda: np.array([True, False, False, True])[::-2]),
    ("big-endian", lambda: np.array([2j, 3.0], dtype=">c16")),
]
ENTRIES = [
    ("array", lambda x, C: ec.array([C, x])),
    ("operand with quantities", lambda x, C: ec.array([C, C]) * [C, x]),
    ("operand of numbers", lambda x, C: ec.array([C]) * [x]),
    ("reflected operand", lambda x, C: [C, x] * ec.array([C, C])),
    ("abs2", lambda x, C: ec.abs2([C, x])),
    ("angle", lambda x, C: ec.angle([C, x])),
    ("==", lambda x, C: ec.array([C, C]) == [C, x]),
    ("concatenate", lambda x, C: np.concatenate([ec.array([C]), [x]])),
]


_NO_MATRIX_WARNING = pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")


@_NO_MATRIX_WARNING
@pytest.mark.parametrize("entry, fn", ENTRIES, ids=[e[0] for e in ENTRIES])
@pytest.mark.parametrize("label, make", SUBCLASSES, ids=[s[0] for s in SUBCLASSES])
def test_a_subclass_of_ndarray_in_a_sequence_is_read_as_its_data(label, make, entry, fn):
    """A np.matrix, a masked array (the data under the mask), a read-only array, a view, a big-endian array: read as
    np.asarray reads them, as the real ``array`` does (the booleans of a matrix gave wrong values, a matrix of floats
    was refused, a masked element gave NonFiniteError)."""
    S = _scope()
    x = make()
    C = _fill(np.shape(np.asarray(x)), S["F"], 1j)
    try:
        want = fn(np.asarray(x), C)
    except ec.DomainError:                                               # angle(0): refused alike
        with pytest.raises(ec.DomainError):
            fn(x, C)
        return
    assert _same_result(fn(x, C), want)


@_NO_MATRIX_WARNING
def test_the_cases_of_the_review_and_their_real_twins():
    S = _scope()
    a, qa, ca, F = S["a"], S["qa"], S["ca"], S["F"]
    MF, MFT = np.matrix([[False]]), np.matrix([[False, True]])
    MT = np.ma.array([True, True], mask=[False, True])                   # the data True under the mask
    # the real twins, unchanged
    assert ec.array([[[a]], MF]).values.tolist() == [[[2.0]], [[0.0]]]
    assert ec.array([[[a, 1.0]], MFT]).values.tolist() == [[[2.0, 1.0]], [[0.0, 1.0]]]
    assert (qa * [MT]).values.tolist() == [[1.0, 2.0]]
    assert ec.array([[a, 1.0], MT]).values.tolist() == [[2.0, 1.0], [1.0, 1.0]]
    assert ec.array([[[a]], np.matrix([[2.0]])]).values.tolist() == [[[2.0]], [[2.0]]]
    # the complex arrays: the same numbers
    assert ec.array([[[F]], MF]).values.tolist() == [[[1 + 1j]], [[0j]]]
    assert (ca[:1] * [[[1j]], MF]).values.tolist() == [[[-1 + 1j]], [[0j]]]
    assert ec.abs2([[[F]], MF]).values.tolist() == [[[2.0]], [[0.0]]]
    assert (ca * [MT]).values.tolist() == [[1 + 1j, 2 - 1j]]
    assert ec.array([[F, 1j], MT]).values.tolist() == [[1 + 1j, 1j], [1 + 0j, 1 + 0j]]
    assert ec.array([[[F, 1j]], MFT]).values.tolist() == [[[1 + 1j, 1j]], [[0j, 1 + 0j]]]
    assert (ca[:1] == [[[F]], MF]).tolist() == [[[True]], [[False]]]
    assert ec.array([[[F]], np.matrix([[2.0]])]).values.tolist() == [[[1 + 1j]], [[2 + 0j]]]


@pytest.mark.filterwarnings("ignore:Warning. converting a masked element to nan:UserWarning")
def test_a_masked_element_alone_in_a_sequence_is_refused_as_by_the_real_array():
    """A 0-d masked array whose element is masked: the masked constant, not finite (refused, as the real ``array``
    refuses it); unmasked, its data."""
    S = _scope()
    for x in (np.ma.array(True, mask=True), np.ma.array(4.0, mask=True)):
        with pytest.raises(ec.NonFiniteError):
            ec.array([S["a"], x])
        with pytest.raises(ec.NonFiniteError):
            ec.array([S["F"], x])
    assert ec.array([S["F"], np.ma.array(4.0)]).values.tolist() == [1 + 1j, 4 + 0j]


NUMBERS = [2 ** 64, 2 ** 70, -2 ** 63 - 1, fractions.Fraction(1, 3), fractions.Fraction(-7, 2)]


@pytest.mark.parametrize("n", NUMBERS, ids=[repr(n) for n in NUMBERS])
def test_a_python_real_number_kept_as_an_object_by_numpy_is_an_operand_as_its_float(n):
    """An integer beyond int64 or a Fraction beside a complex array: its float, as in a sequence and as the scalar
    calculus reads it (``(q0 * 1j) * 2**64`` was refused, where 0.3.3 computed it on the element)."""
    S = _scope()
    q0, ca = S["q0"], S["ca"]
    Z0 = q0 * 1j
    for op in (lambda x: x * n, lambda x: n * x, lambda x: x + n, lambda x: x - n, lambda x: n - x,
               lambda x: x / n, lambda x: n / x):
        r = op(Z0)
        assert r.shape == () and same_c(r[()], op(Z0[()]))               # the element: the scalar computation
        full = op(ca)
        assert all(same_c(full[i], op(ca[i])) for i in range(2))
    assert _same_result(ca * n, ca * [n, n])                             # as the list form
    for real in (q0, S["qa"]):                                         # real 0.4.0: the scalar float operand
        assert _same_result(real * n, real * float(n))


def test_a_decimal_stays_refused_and_named():
    S = _scope()
    d = decimal.Decimal("0.1")
    for fn in (lambda: S["ca"] * d, lambda: S["q0"] * 1j * d, lambda: d - S["Z"]):
        with pytest.raises(ec.UnsupportedOperationError, match="of type Decimal"):
            fn()
    with pytest.raises(ec.UnsupportedOperationError, match="of type Decimal"):
        S["ca"] * [d, 1]                                                 # the list form


# --- 6. integer exponents that the floats do not represent; angle and abs2 of a number kept as an object -------------
def _parity_scope():
    m = ec.Model(order=2)
    W = m.complex_input(1 + 0j, std=1e-3, pseudo_variance=0.0, bias=0.0, name="W")
    G = m.complex_input(1j, std=1e-3, pseudo_variance=0.0, bias=0.0, name="G")
    x = m.input(-1.0, std=1e-3, bias=0.0, name="x")
    arr = ec.array([W, -1 + 0j])
    return {"arr": arr, "c": arr[1], "G": G, "U": ec.complex_quantity(x, 0.0), "x": x,
            "ca": m.complex_input_array([1 + 1j, -1 + 0j], std=1.0, pseudo_variance=0.0, bias=0.0, name="ca")}


INEXACT = [2 ** 64 + 1, -(2 ** 64 + 1), 2 ** 53 + 1, -(2 ** 53 + 1), np.uint64(2 ** 63 + 1), np.int64(2 ** 62 + 1),
           np.array(2 ** 62 + 1),
           # a Fraction of integer value is that integer (S37, review 4, A1): it gave (-1) ** Fraction(2**64 + 1) = +1
           fractions.Fraction(2 ** 64 + 1), fractions.Fraction(2 ** 53 + 1, 1), fractions.Fraction(-(2 ** 53 + 1))]
POWER_FORMS = [
    ("c ** k (constant on the real axis)", lambda S, k: S["c"] ** k),
    ("U ** k (real axis, real part with an error)", lambda S, k: S["U"] ** k),
    ("G ** k", lambda S, k: S["G"] ** k),
    ("pow(G, k)", lambda S, k: pow(S["G"], k)),
    ("np.power(G, k)", lambda S, k: np.power(S["G"], k)),
    ("arr ** k", lambda S, k: S["arr"] ** k),
    ("np.power(arr, k)", lambda S, k: np.power(S["arr"], k)),
    ("arr ** [k, k]", lambda S, k: S["arr"] ** [k, k]),
    ("arr ** (k, 3)", lambda S, k: S["arr"] ** (k, 3)),
    ("arr ** object array", lambda S, k: S["arr"] ** np.array([k, 2], dtype=object)),
    ("G ** [k, 1]", lambda S, k: S["G"] ** [k, 1]),
    ("[G, x] ** k", lambda S, k: ec.array([S["G"], S["x"]]) ** k),
    ("ca ** [x, k]", lambda S, k: S["ca"] ** [S["x"], k]),
]


@pytest.mark.parametrize("k", INEXACT, ids=[repr(k) for k in INEXACT])
@pytest.mark.parametrize("label, fn", POWER_FORMS, ids=[f[0] for f in POWER_FORMS])
def test_an_integer_exponent_that_the_floats_do_not_hold_is_refused_by_name(label, fn, k):
    """(-1 + 0j) ** (2**64 + 1) gave +1 (the exponent read as the float 2**64, its parity lost), in the scalar
    calculus on the real axis and in every array form; the exponent is now refused before any reading as a float."""
    S = _parity_scope()
    with pytest.raises(ec.UnsupportedOperationError, match="do not hold exactly"):
        fn(S, k)


@pytest.mark.parametrize("label, k", [
    ("int64 array", np.array([2 ** 62 + 1, 3], dtype=np.int64)),
    ("uint64 array", np.array([2 ** 63 + 1, 3], dtype=np.uint64)),
])
def test_an_integer_array_exponent_that_the_floats_do_not_hold_is_refused_by_name(label, k):
    S = _parity_scope()
    for fn in (lambda: S["ca"] ** k, lambda: np.power(S["arr"], k)):
        with pytest.raises(ec.UnsupportedOperationError, match="do not hold exactly"):
            fn()


EXACT = [3, -3, 101, -101, 1001, 2 ** 53 - 1, -(2 ** 53 - 1), 2 ** 53, 2 ** 60, np.int64(2 ** 62), float(2 ** 64 + 1),
         complex(2 ** 64 + 1), np.array([2 ** 62, 7], dtype=np.int64)]


@pytest.mark.parametrize("k", EXACT, ids=[repr(k) for k in EXACT])
def test_an_exponent_that_the_floats_hold_is_computed_as_before(k):
    """Representable exponents are computed, except for the negative real base refusal inherited from 0.3.4."""
    S = _parity_scope()
    if np.ndim(k) == 0 and not 2 - 2 ** 53 <= complex(k).real <= 2 ** 53:
        for fn in (lambda: S["arr"] ** k, lambda: S["c"] ** k, lambda: S["U"] ** k):
            with pytest.raises(ec.UnsupportedOperationError, match="integer exponent outside"):
                fn()
        # A genuinely complex base still follows the original complex computation.
        assert isinstance(S["G"] ** k, ec.ComplexQuantity)
        return
    r = S["arr"] ** k
    ks = k if np.ndim(k) else [k, k]
    assert all(same_c(r[i], S["arr"][i] ** ks[i]) for i in range(2))
    if isinstance(k, int) and abs(k) <= 2 ** 53:
        assert (S["c"] ** k).value == (-1) ** (k % 2)


FRACTION_TWINS = [(fractions.Fraction(2 ** 53 + 1), 2 ** 53 + 1), (fractions.Fraction(2 ** 64 + 1), 2 ** 64 + 1),
                  (np.array(fractions.Fraction(2 ** 53 + 1), dtype=object), np.array(2 ** 53 + 1, dtype=object)),
                  (np.array([fractions.Fraction(2 ** 53 + 1), 3], dtype=object),
                   np.array([2 ** 53 + 1, 3], dtype=object))]


@pytest.mark.parametrize("q, k", FRACTION_TWINS, ids=[repr(q) for q, _ in FRACTION_TWINS])
@pytest.mark.parametrize("label, fn", POWER_FORMS, ids=[f[0] for f in POWER_FORMS])
def test_a_fraction_of_inexact_integer_value_is_refused_as_its_integer(label, fn, q, k):
    """A Fraction of integer value that the floats do not hold is refused as the integer it stands for, with the same
    error and message, in every form (alone, in a 0-d object array, in an object array); it was read as its float."""
    S = _parity_scope()
    with pytest.raises(ec.UnsupportedOperationError) as twin:
        fn(S, k)
    with pytest.raises(ec.UnsupportedOperationError) as err:
        fn(S, q)
    assert str(err.value) == str(twin.value)


FRACTIONS_KEPT = [(fractions.Fraction(3), 3), (fractions.Fraction(-3), -3), (fractions.Fraction(2 ** 60), 2 ** 60),
                  (fractions.Fraction(1, 3), 1 / 3)]


@pytest.mark.parametrize("q, k", FRACTIONS_KEPT, ids=[repr(q) for q, _ in FRACTIONS_KEPT])
@pytest.mark.parametrize("label, fn", POWER_FORMS, ids=[f[0] for f in POWER_FORMS])
def test_a_fraction_that_the_floats_hold_is_computed_as_its_number(label, fn, q, k):
    """A Fraction of integer value exact in the floats, or not of integer value, is an exponent as before: the result
    of the integer (or of the float) it stands for, in every form."""
    S = _parity_scope()
    try:
        w = fn(S, k)
    except ec.ErrorCalculusError as err:                 # ca ** [x, k]: x ** on the cut, whatever k; the same refusal
        with pytest.raises(type(err)):
            fn(S, q)
        return
    r = fn(S, q)
    if isinstance(w, ec.ComplexQuantityArray):
        assert r.shape == w.shape == (2,) and all(same_c(r[i], w[i]) for i in range(2))
    else:
        assert same_c(r, w)


def test_beyond_the_floats_an_integer_exponent_keeps_its_refusal():
    S = _parity_scope()
    for fn in (lambda: S["G"] ** BIG, lambda: S["arr"] ** [1, BIG], lambda: S["arr"] ** [2 ** 64, BIG]):
        with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
            fn()


@pytest.mark.parametrize("n", [2 ** 64, -2 ** 64, fractions.Fraction(1, 3), fractions.Fraction(-1, 3)],
                         ids=["2**64", "-2**64", "1/3", "-1/3"])
def test_angle_and_abs2_of_a_number_kept_as_an_object_take_its_float(n):
    """``angle(2**64)`` and ``angle(Fraction(1, 3))`` raised a bare AttributeError (``np.angle`` of an object array)."""
    for v in (n, [n], [n, -1.5], np.array([n, 2], dtype=object)):
        r = ec.angle(v)
        f = np.array([float(e) for e in np.ravel(np.array(v, dtype=object))]).reshape(np.shape(v))
        assert type(r) is type(np.angle(f if np.ndim(v) else float(n)))
        assert np.array_equal(r, np.angle(f if np.ndim(v) else float(n)))
    assert ec.abs2(n) == float(n) * float(n)


def test_angle_and_abs2_of_a_number_beyond_the_floats_or_a_decimal_are_refused_by_name():
    for fn in (lambda: ec.angle(BIG), lambda: ec.abs2(BIG), lambda: ec.angle([BIG])):
        with pytest.raises(ec.UnsupportedOperationError, match="beyond the range of the floats"):
            fn()
    d = decimal.Decimal("1.5")
    for fn in (lambda: ec.angle(d), lambda: ec.abs2(d), lambda: ec.angle([d, 1.0])):
        with pytest.raises(ec.UnsupportedOperationError, match="of type Decimal"):
            fn()


def test_angle_and_abs2_of_floats_and_real_arrays_are_unchanged():
    for v in (2.0, -2.0, 3, -3, -0.0, np.float64(-2.0), np.int64(-5), 1j, [1.0, -2.0], np.array([-1.0, 2.0])):
        r = ec.angle(v)
        assert type(r) is type(np.angle(v)) and np.array_equal(r, np.angle(v))
    assert ec.abs2(-3) == 9.0 and ec.abs2(np.array([-1.0, 2.0])).tolist() == [1.0, 4.0]
