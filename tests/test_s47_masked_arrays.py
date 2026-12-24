"""A masked array of NumPy (np.ma) with a masked element is refused wherever the numbers of the user enter the calculus:
the conversions of NumPy drop the mask, and the number under it was used without a message. Without a masked element,
the result is that of the plain array, bit for bit; the refusal says what to write, and each expression is run here."""

import re
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus.applications import thermo

D = np.array([1.3, 0.8, 2.5])
P = np.array([1.0, 2.0, 3.0])
C = np.diag([0.04, 0.09, 0.01]) + 0.001
S = np.array([[2.0, 0.1, 0.3], [0.2, 3.0, 0.1], [0.1, 0.4, 2.5]])
CORR = np.eye(3) * 0.5 + 0.5


def m(order=2, **kw):
    return ec.Model(order=order, **kw)


def scalar():
    return m().input(1.1, std=0.1, bias=0.02)


def array():
    return m().input_array([1.1, 1.2, 1.3], std=0.1, bias=0.02)


def scaled(x):
    """A function of one scalar array argument, for ``wrap``: its value is the array x itself."""
    return ec.wrap(lambda t: x, array_input=True, n_outputs=x.size, check=False)(array())


def certified(value=6.0, gradient=(6.0, 3.0, 2.0), hessian=np.zeros((3, 3))):
    a = m(certified=True).input_array(P, std=0.1, bias=0.0)
    return ec.wrap(lambda t: value, gradient=lambda t: gradient, hessian=lambda t: hessian, array_input=True)(a)


def supplied(value=1.0, gradient=P, **kw):
    return ec.from_derivatives(list(array()), value, gradient, **(kw or {"hessian": S + S.T}))


def directions(f=lambda D: D, g=lambda c: c):
    a = m(1).input_array(P, std=0.1)
    D = ec.error_directions(list(a))
    return ec.from_derivatives(list(m(2).input_array(P, std=0.1, bias=0.0)), 1.0, P, directional=(f(D), g(P)))


def compared(x, **kw):
    """``compare_methods`` on a function whose output has the mask of x, repeated."""
    def f(t):
        r = np.resize(np.asarray(x), np.shape(t))
        return t * (np.ma.array(r, mask=np.resize(x.mask, r.shape)) if isinstance(x, np.ma.MaskedArray) else r)
    return ec.compare_methods(f, [scalar()], seed=1, vectorized=True, n_samples=400, methods=("monte_carlo",),
                              **kw).results


# name: (function of an array that may be masked, the plain array)
ENTRIES = {
    "input_array values": (lambda x: m(1).input_array(x, std=0.1), D),
    "input_array std": (lambda x: m(1).input_array(P, std=x), D),
    "input_array variance": (lambda x: m(1).input_array(P, variance=x), D),
    "input_array bias": (lambda x: m().input_array(P, std=0.1, bias=x), D),
    "input_array rows": (lambda x: m(1).input_array([x, x], std=0.1), D),
    "input_array rows of std": (lambda x: m(1).input_array([P, P], std=(x, P)), D),
    "complex_input_array values": (lambda x: m(1).complex_input_array(x, std=0.1, pseudo_variance=0), D + 1j),
    "complex_input_array real values": (lambda x: m(1).complex_input_array(x, std=0.1, pseudo_variance=0), D),
    "complex_input_array std": (lambda x: m(1).complex_input_array(P, std=x, pseudo_variance=0), D),
    "complex_input_array variance": (lambda x: m(1).complex_input_array(P, variance=x, pseudo_variance=0), D),
    "complex_input_array pseudo": (lambda x: m(1).complex_input_array(P, std=9.0, pseudo_variance=x), D),
    "complex_input_array bias": (lambda x: m().complex_input_array(P, std=0.1, pseudo_variance=0, bias=x), D),
    "correlated values": (lambda x: m(1).correlated(x, cov=C), D),
    "correlated cov": (lambda x: m(1).correlated(P, cov=x), C),
    "correlated std": (lambda x: m(1).correlated(P, std=x, corr=CORR), D),
    "correlated corr": (lambda x: m(1).correlated(P, std=P, corr=x), CORR),
    "correlated bias": (lambda x: m().correlated(P, cov=C, bias=x), D),
    "fitted popt": (lambda x: m(1).fitted(x, C), D),
    "fitted pcov": (lambda x: m(1).fitted(P, x), C),
    "fitted bias": (lambda x: m().fitted(P, C, bias=x), D),
    "array": (lambda x: ec.array([list(array()), x]), D),
    "array of a complex": (lambda x: ec.array([list(array() * 1j), x]), D),
    "stack": (lambda x: np.stack([array(), x]), D),
    "concatenate": (lambda x: np.concatenate([x, array()]), D),
    "stack of complex": (lambda x: np.stack([array() * 1j, x]), D),
    "exp of rows": (lambda x: ec.exp([list(array()), x]), D),
    "dot": (lambda x: np.dot(array(), x), D),
    "dot, on the left": (lambda x: np.dot(x, array()), D),
    "matmul, on the left": (lambda x: x @ array(), D),
    "complex matmul": (lambda x: (array() * 1j) @ x, D),
    "complex matmul, on the left": (lambda x: x @ (array() * 1j), D),
    "multiply(x, a)": (lambda x: np.multiply(x, array()), D),
    "multiply(x, q)": (lambda x: np.multiply(x, scalar()), D),
    "power(x, a)": (lambda x: np.power(x, array()), D),
    "less(x, a)": (lambda x: np.less(x, array()), D),
    "a < x": (lambda x: array() < x, D),
    "a >= x": (lambda x: array() >= x, D),
    "hypot(x, a)": (lambda x: ec.hypot(x, array()), D),
    "atan2(q, x)": (lambda x: ec.atan2(scalar(), x), D),
    "nested operand": (lambda x: array() * [x], D),
    "complex_quantity": (lambda x: ec.complex_quantity(array(), x), D),
    "solve(a, x)": (lambda x: ec.linalg.solve(m().input_array(S, std=0.1, bias=0.0), x), D),
    "solve(x, a)": (lambda x: ec.linalg.solve(x, array()), S),
    "np.linalg.solve(x, a)": (lambda x: np.linalg.solve(x, array()), S),
    "solve of numbers": (lambda x: np.asarray(ec.linalg.solve(S, x)), D),
    "inv of numbers": (lambda x: np.asarray(ec.linalg.inv(x)), S),
    "det of numbers": (ec.linalg.det, S),
    "wrap value": (scaled, D),
    "wrap gradient": (lambda x: ec.wrap(lambda t: t.sum(), gradient=lambda t: x, hessian=lambda t: S + S.T,
                                        array_input=True)(array()), D),
    "wrap hessian": (lambda x: ec.wrap(lambda t: t.sum(), gradient=lambda t: P, hessian=lambda t: x,
                                       array_input=True)(array()), S + S.T),
    "wrap step": (lambda x: ec.wrap(lambda t: t.sum(), step=x, array_input=True, check=False)(array()), D * 1e-3),
    "wrap complex value": (lambda x: ec.wrap(lambda t: x, array_input=True, n_outputs=3, complex_output=True,
                                             check=False)(array()), D + 1j),
    "wrap argument": (lambda x: ec.wrap(lambda t: t * 2.0, array_input=True)(x), D),
    "wrap certified gradient": (lambda x: certified(gradient=x), D),
    "wrap certified hessian": (lambda x: certified(hessian=x), S + S.T),
    "from_derivatives gradient": (lambda x: supplied(gradient=x), D),
    "from_derivatives hessian": (lambda x: supplied(hessian=x), S + S.T),
    "from_derivatives directions": (lambda x: directions(f=lambda D: x), np.eye(3) * 0.1),
    "from_derivatives along": (lambda x: directions(g=lambda c: x), D),
    "from_derivatives complex": (lambda x: supplied(gradient=x, hessian=S + S.T, complex_output=True), D + 1j),
    "check_derivatives": (lambda x: ec.check_derivatives(lambda t: (t * t).sum(), lambda t: 2 * t, at=x,
                                                         array_input=True), D),
    "check_derivatives gradient": (lambda x: ec.check_derivatives(lambda t: (t * D).sum(), lambda t: x, at=P,
                                                                  array_input=True), D),
    "sensitivities": (lambda x: ec.sensitivities(lambda a, b, c: a * b * c, at=x), D),
    "compare, vectorized": (compared, D),
    "compare, vectorized complex": (lambda x: compared(x, complex_output=True), D + 1j),
    "van der Waals": (lambda x: thermo.van_der_waals(1.0, a=0.1, b=0.1).pressure(1.0, x), D),
}
for _n, _f in {"+": lambda a, x: a + x, "-": lambda a, x: a - x, "*": lambda a, x: a * x, "/": lambda a, x: a / x,
               "**": lambda a, x: a ** x, "==": lambda a, x: a == x, "!=": lambda a, x: a != x}.items():
    ENTRIES[f"q {_n} x"] = (lambda x, f=_f: f(scalar(), x), D)
    ENTRIES[f"a {_n} x"] = (lambda x, f=_f: f(array(), x), D)
    ENTRIES[f"complex a {_n} x"] = (lambda x, f=_f: f(array() * (1 + 2j), x), D)
    if _n not in ("==", "!="):
        ENTRIES[f"complex q {_n} x"] = (lambda x, f=_f: f(scalar() * (1 + 2j), x), D)
ENTRIES["a @ x"] = (lambda x: array() @ x, D)
ENTRIES["a ** integers"] = (lambda x: array() ** x, np.array([1, 2, 3]))


def silent(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ec.DegenerateFirstOrderWarning)
        return fn()


@pytest.mark.parametrize("name", ENTRIES)
def test_a_masked_element_is_refused_and_a_mask_without_one_changes_nothing(name):
    f, plain = ENTRIES[name]
    want = repr(silent(lambda: f(plain)))
    for free in (np.ma.array(plain), np.ma.array(plain, mask=np.zeros(plain.shape, dtype=bool))):
        assert repr(silent(lambda: f(free))) == want
    for at in (0, -1):
        mask = np.zeros(plain.size, dtype=bool)
        mask[at] = True
        x = np.ma.array(plain, mask=mask.reshape(plain.shape))
        with pytest.raises(ec.InputError, match="masked element") as e:
            silent(lambda: f(x))
        assert isinstance(e.value, ValueError)


@pytest.mark.parametrize("read", [
    lambda x: m(1).input(x, std=0.1), lambda x: m(1).input(1.0, std=x), lambda x: m(1).input(1.0, variance=x),
    lambda x: m().input(1.0, std=0.1, bias=x), lambda x: m(1).input_array([1.0, x], std=0.1),
    lambda x: m(1).input_array([1.0, 2.0], std=[0.1, x]), lambda x: array() * [1.0, 2.0, x],
    lambda x: ec.array([scalar(), x]), lambda x: ec.array([scalar() * 1j, x]), lambda x: ec.wrap(lambda t: x)(scalar()),
    lambda x: ec.wrap(lambda s, t: s * t)(scalar(), x), lambda x: certified(value=x), lambda x: supplied(value=x)])
def test_the_masked_constant_is_refused_by_the_same_message(read):
    """An element read from a masked array (x[2], np.ma.masked), alone or in a list."""
    x = np.ma.array(D, mask=[0, 0, 1])
    assert x[2] is np.ma.masked
    for e in (x[2], np.ma.array(4.0, mask=True)):
        with pytest.raises(ec.InputError, match="masked element"):
            silent(lambda: read(e))
    silent(lambda: read(x[1]))


def test_an_array_of_quantities_under_a_mask_is_refused():
    q = scalar()
    x = np.ma.array([q, q + 1.0], mask=[False, True])
    for f in (ec.array, ec.exp, lambda x: q * x, lambda x: array()[:2] + x):
        with pytest.raises(ec.InputError, match="masked element"):
            f(x)
    assert ec.array(x.compressed())[0].value == q.value


def test_what_the_message_says_to_write():
    """With the mask on the values, on std, or absent from the values (np.ma.nomask); for a masked matrix, keep comes
    from the mask of the values."""
    hide, std = [0, 0, 1], np.array([0.1, 0.2, 0.3])
    v, bias, cov = np.array([10.3, 9.8, 1000.0]), np.array([0.0, 0.01, 0.02]), np.diag(std ** 2) + 1e-3
    masked, row = np.ma.array(v, mask=hide), np.array(hide, dtype=bool)
    mstd, mcov = np.ma.array(std, mask=hide), np.ma.array(cov, mask=row | row[:, None])
    for a, values, s, c in ((masked, masked, std, cov), (mstd, v, mstd, cov), (mstd, np.ma.array(v), mstd, cov),
                            (masked, masked, mstd, mcov)):
        with pytest.raises(ec.InputError) as e:
            m().input_array(values, std=s, bias=bias)
        text = str(e.value)
        ns = {"np": np, "a": a, "values": values, "std": s, "bias": bias, "cov": c}
        exec(re.search(r"keep = ~np.ma.getmaskarray\(a\)", text).group(), ns)
        for expression in ("values[keep]", "std[keep]", "bias[keep]", "cov[keep][:, keep]"):
            assert expression in text
            ns[expression] = eval(expression, ns)
        x = m().input_array(ns["values[keep]"], std=ns["std[keep]"], bias=ns["bias[keep]"])
        assert (x.values.tolist(), x.std.tolist(), x.bias.tolist()) == ([10.3, 9.8], [0.1, 0.2], [0.0, 0.01])
        y = m().correlated(ns["values[keep]"], cov=ns["cov[keep][:, keep]"], as_array=True)
        assert y.values.tolist() == [10.3, 9.8]
        np.testing.assert_allclose(y.cov(), [[0.011, 0.001], [0.001, 0.041]], rtol=1e-13)
    with pytest.raises(ec.InputError, match="masked matrix, a is the array of the values"):
        m().correlated(v, cov=mcov)


@pytest.mark.filterwarnings("ignore:Warning. converting a masked element to nan:UserWarning")
@pytest.mark.parametrize("certified", [False, True])
@pytest.mark.parametrize("hidden", [
    np.ma.masked, np.ma.array(3.0, mask=True), np.ma.array(3, mask=True),
    np.ma.array(np.array(3, dtype=object), mask=True)], ids=["constant", "float", "int", "object"])
def test_a_masked_element_alone_beside_a_quantity(hidden, certified):
    """The element of a loop over a masked array, by the operators and by the functions of NumPy."""
    q = m(1, certified=certified).input(2.0, std=0.1)
    one = np.ma.array(3.0)
    calls = [lambda x: q + x, lambda x: q - x, lambda x: q * x, lambda x: q / x, lambda x: q ** x, lambda x: q < x,
             lambda x: q >= x, lambda x: np.add(q, x), lambda x: np.subtract(x, q), lambda x: np.multiply(q, x),
             lambda x: np.divide(x, q), lambda x: np.power(q, x), lambda x: np.hypot(q, x), lambda x: np.arctan2(q, x),
             lambda x: np.less(q, x)]
    if not certified and np.asarray(hidden).dtype != object:       # np.ma takes an object, and refuses
        calls += [lambda x: (q * 1j) + x, lambda x: (q * 1j) * x, lambda x: (q * 1j) ** x]
    for f in calls:
        with pytest.raises(ec.InputError, match="masked element"):
            f(hidden)
        assert repr(f(one)) == repr(f(3.0))


def test_a_masked_complex_number_alone_beside_a_quantity():
    q, x = m(1).input(2.0, std=0.1), np.ma.array(3j, mask=True)
    for f in (lambda x: q * x, lambda x: q * 1j + x, lambda x: (q * 1j) ** x):
        with pytest.raises(ec.InputError, match="masked element"):
            f(x)
        assert repr(f(np.ma.array(3j))) == repr(f(3j))


def test_the_matrices_of_a_masked_array_of_quantities():
    """v * q is a masked array of quantities: a masked measurement was a row of zeros in the covariance matrix."""
    v = np.ma.array([1.0, 2.0, 1000.0], mask=[0, 0, 1])
    r = v * m(1).input(2.0, std=0.1)
    for f in (ec.covariance_matrix, ec.correlation_matrix, ec.hermitian_covariance, ec.pseudo_covariance):
        for x in (r, list(r)):
            with pytest.raises(ec.InputError, match="masked element"):
                f(x)
        assert f(r.compressed()).tolist() == f(list(r.compressed())).tolist() and f(r.compressed()).shape == (2, 2)
    np.testing.assert_allclose(ec.covariance_matrix(r.compressed()), [[0.01, 0.02], [0.02, 0.04]], rtol=1e-13)


def test_what_numpy_keeps_when_the_masked_array_is_on_the_left():
    """np.ma computes v op q by itself: with one quantity, a masked array of quantities with the same mask, which the
    calculus refuses in its turn; with an array of quantities, a refusal."""
    v, q = np.ma.array(D, mask=[0, 0, 1]), scalar()
    for f in (lambda x, y: x + y, lambda x, y: x - y, lambda x, y: x * y):
        r = f(v, q)
        assert isinstance(r, np.ma.MaskedArray) and r.mask.tolist() == [False, False, True]
        assert repr(r[0]) == repr(f(D[0], q))
        with pytest.raises(ec.InputError, match="masked element"):
            ec.array(r)
        for a in (array(), array() * 1j):
            with pytest.raises(ec.UnsupportedOperationError):
                f(v, a)
    for f in (lambda: q < v, lambda: q >= v):                    # on the right, the calculus reads the operand
        with pytest.raises(ec.InputError, match="masked element"):
            f()


def test_the_reading_of_the_containers():
    from errorcalculus._real import unmasked

    v = np.ma.array(D, mask=[0, 0, 1])
    held = np.empty(2, dtype=object)
    held[0], held[1] = 1.0, v
    for x in (v, [v], (1.0, [v]), held, [held], np.ma.masked, np.ma.array(np.eye(2), mask=np.eye(2)),
              np.ma.array([(1.0, 2)], mask=[(True, False)], dtype=[("a", float), ("b", int)]),
              np.ma.array([(1.0,), (2.0,)], mask=[(False,), (True,)], dtype=[("a", float)])):
        with pytest.raises(ec.InputError, match="masked element"):
            unmasked(x)
    loop = [1.0]
    loop.append(loop)
    twice = [1.0]
    for _ in range(200):                                        # 2**200 paths, 201 lists
        twice = [twice, twice]
    fields = np.ma.array([(1.0, 2)], mask=[(False, False)], dtype=[("a", float), ("b", int)])
    for x in (None, "masked", 1.0, 3, D, D.astype(object), np.recarray(2, dtype=[("a", float)]), loop, twice, fields,
              {"a": v}, scalar(), array()):
        assert unmasked(x) is x
