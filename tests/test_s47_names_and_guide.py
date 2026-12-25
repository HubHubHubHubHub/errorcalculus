"""The default names of the inputs (the first free one, found without searching again from 0), the refusal of a covariance matrix
that rounding left asymmetric, and the lines of the page for users of uncertainties that are not in a block of code."""
import base64
import copy
import math
import pickle
import random
import re
from pathlib import Path

import numpy as np
import pytest

import errorcalculus as ec

GUIDE = (Path(__file__).resolve().parents[1] / "docs" / "coming-from-uncertainties.md").read_text(encoding="utf-8")

# a model of order 1 pickled by errorcalculus 0.6.0 (protocol 4), with three exact constants: x0, x1 and x3
MODEL_060 = """
gASVTAEAAAAAAACME2Vycm9yY2FsY3VsdXMuX2NvcmWUjAVNb2RlbJSTlCmBlH2UKIwGX29yZGVylEsBjA1fcmVxdWlyZV9iaWFzlImMA19iYp
SJjAVfY2VydJSJjAVfbmFtZZROjAZfbmFtZXOUj5QojAJ4MZSMAngzlIwCeDCUkIwHX2lucHV0c5RdlChoAIwIUXVhbnRpdHmUk5QpgZQoaANH
P/AAAAAAAAB9lE4okZROToiJdJRiaBIpgZQoaANHQAAAAAAAAAB9lE5oFU5OiIl0lGJoEimBlChoA0dACAAAAAAAAH2UTmgVTk6IiXSUYmWMCl
9zcmNfbmFtZXOUXZSMCl9zcmNfZ3JvdXCUXZSMCl9ncnBfbmFtZXOUXZSMDF9ncnBfc291cmNlc5RdlIwLX2dycF9mYWN0b3KUXZSMDF9ncnBf
YXNzdW1lZJRdlHViLg==
"""


# --- names ------------------------------------------------------------------------------------------------------------
def first_free(names, prefix, suffixes=("",)):
    """The rule: the smallest i such that prefix + i, with each suffix, is free."""
    i = 0
    while any(f"{prefix}{i}{s}" in names for s in suffixes):
        i += 1
    return f"{prefix}{i}"


def unless_taken(before, names, declaration):
    """The names registered: none if one of them is taken (x0[0], with x0 free), since the declaration is then refused."""
    if names & before:
        with pytest.raises(ec.DuplicateNameError):
            declaration()
        return set()
    declaration()
    return names


def declare(m, kind, rng):
    """One declaration, whose default names are compared with the rule applied to the names taken before it."""
    before = set(m._names)
    if kind == "input":
        m.input(1.0, std=0.1)
        expected = {first_free(before, "x")}
    elif kind == "constant":
        m.input(1.0, std=0)
        expected = {first_free(before, "x")}
    elif kind == "named":
        name = f"{rng.choice('xcz')}{rng.randrange(40)}{rng.choice(['', '', '.re', '[0]', '[0].im', '[()]', '[0,1][1]'])}"
        if name in before:
            with pytest.raises(ec.DuplicateNameError):
                m.input(1.0, std=0.1, name=name)
            expected = set()
        else:
            m.input(1.0, std=0.1, name=name)
            expected = {name}
    elif kind == "refused":
        with pytest.raises(ec.InputError):
            m.input_array([1.0, math.inf], std=0.1)
        with pytest.raises(ec.CovarianceError):
            m.correlated([1.0, 2.0], cov=[[1.0, 2.0], [2.0, 1.0]])
        expected = set()
    elif kind == "array":
        base = first_free(before, "x")
        expected = {base, f"{base}[0]", f"{base}[1]"}
        expected = unless_taken(before, expected, lambda: m.input_array([1.0, 2.0], std=0.1))
    elif kind == "correlated":
        group, first = first_free(before, "c", ("", "[0]", "[1]")), first_free(before, "x")
        expected = {group, f"{group}[0]", f"{group}[1]", first, first_free(before | {first}, "x")}
        expected = unless_taken(before, expected, lambda: m.correlated([1.0, 2.0], cov=np.eye(2)))
    else:
        m.complex_input(1j, std=0.1, pseudo_variance=0.0)
        z = first_free(before, "z", ("", ".re", ".im", "[0]", "[1]"))
        expected = {z, f"{z}.re", f"{z}.im", f"{z}[0]", f"{z}[1]"}
        if kind != "complex":                                                   # after a complex number, an array
            before |= expected
            shape = rng.choice([(), (0,), (1,), (2,), (1, 2)])
            m.complex_input_array(np.ones(shape), std=0.1, pseudo_variance=0.0)
            ends = ["[()]"] if shape == () else ["[" + ",".join(map(str, ix)) + "]" for ix in np.ndindex(shape)]
            ends = ["", *(e + s for e in ends for s in ("", ".re", ".im", "[0]", "[1]"))]
            z = first_free(before, "z", ends)
            expected = {z + e for e in ends}
    assert m._names == before | expected, kind


KINDS = ("input", "input", "constant", "named", "named", "refused", "array", "correlated", "complex", "complex array")


@pytest.mark.parametrize("seed", range(20))
def test_a_default_name_is_the_first_free_one(seed):
    """Random declarations, with names of the user that take the default ones, refusals, copies and pickles."""
    rng = random.Random(seed)
    m = ec.Model(order=1)
    for _ in range(60):
        declare(m, rng.choice(KINDS), rng)
        if rng.random() < 0.1:
            m = rng.choice([copy.deepcopy, lambda o: pickle.loads(pickle.dumps(o))])(m)


@pytest.mark.parametrize("taken", ["z0", "z0.re", "z0.im", "z0[0]", "z0[1]"])
def test_a_complex_input_needs_its_five_names(taken):
    m = ec.Model(order=1)
    m.input(1.0, std=0.1, name=taken)
    m.complex_input(1j, std=0.1, pseudo_variance=0.0)
    assert m.sources == (taken, "z1[0]", "z1[1]")


def test_the_first_free_name_depends_on_the_shape():
    """z0[0,1] is taken: z0 is not free for the shape (1, 2), and still is for the shape (2,)."""
    m = ec.Model(order=1)
    m.input(1.0, std=0.1, name="z0[0,1]")
    for shape in ((1, 2), (2,)):
        m.complex_input_array(np.ones(shape), std=0.1, pseudo_variance=0.0)
    assert {"z1[0,1].re", "z0[1].re"} <= m._names and "z2" not in m._names


def test_a_refused_declaration_takes_no_name():
    m = ec.Model(order=1)
    m.input(1.0, std=0.1, name="x0[1]")
    with pytest.raises(ec.DuplicateNameError):
        m.input_array([1.0, 2.0], std=0.1)                  # x0 is free, x0[1] is not
    m.input(1.0, std=0.1)
    assert m.sources == ("x0[1]", "x0")


def test_a_shallow_copy_shares_the_names():
    """copy.copy(m) shares the set of the names with m, as before: neither model gives a name that the other took."""
    m = ec.Model(order=1)
    c = copy.copy(m)
    for model in (m, c, c, m, c):
        declare(model, "input", None)
    assert m._names is c._names and m._names == {f"x{i}" for i in range(5)}


def test_a_model_pickled_by_0_6_0():
    m = pickle.loads(base64.b64decode(MODEL_060))
    assert m._names == {"x0", "x1", "x3"}
    for _ in range(3):
        m.input(1.0, std=0.1)
    assert m.sources == ("x2", "x4", "x5")
    m.complex_input(1j, std=0.1, pseudo_variance=0.0)
    assert m.sources[3:] == ("z0[0]", "z0[1]")


class Counting(set):
    """The names of a model, with the number of times one of them is looked for."""

    def __init__(self):
        super().__init__()
        self.looked = 0

    def __contains__(self, name):
        self.looked += 1
        return super().__contains__(name)


@pytest.mark.parametrize("declare_one", [lambda m: m.input(1.0, std=0.1), lambda m: m.input(1.0, std=0),
                                         lambda m: m.input_array([1.0], std=0.1),
                                         lambda m: m.correlated([1.0, 2.0], cov=np.eye(2)),
                                         lambda m: m.complex_input(1j, std=0.1, pseudo_variance=0.0),
                                         lambda m: m.complex_input_array([1j], std=0.1, pseudo_variance=0.0)])
def test_the_search_of_a_name_does_not_start_again_from_0(declare_one):
    """Counted, not timed: n declarations look for a number of names proportional to n."""
    m, n = ec.Model(order=1), 300
    m._names = Counting()
    for _ in range(n):
        declare_one(m)
    assert m._names.looked <= 20 * n


def test_the_names_of_one_large_correlated_group():
    m, n = ec.Model(order=1), 200
    m.input(1.0, std=0.1, name="x7")
    m._names = Counting()
    m._names.add("x7")
    m.correlated(np.ones(n), cov=np.eye(n))
    assert {f"x{i}" for i in range(n + 1)} <= m._names and f"x{n + 1}" not in m._names
    assert m._names.looked <= 8 * n


# --- the refusal of a matrix that is not symmetric: every remedy printed is run ------------------------------------------
def refusal(declaration, error=ec.CovarianceError):
    with pytest.raises(error) as exc:
        declaration()
    return str(exc.value)


def remedy(text, **given):
    """The matrix that the message says to give, None if it gives no expression."""
    found = re.search(r"give (.+), with C = np\.array\((\w+)\)", text)
    return found and eval(found[1], {"np": np, "C": np.array(given[found[2]])})


def by_cov(M):
    return ec.Model(order=1).correlated([1.0, 2.0], cov=M)


def by_corr(M):
    return ec.Model(order=1).correlated([1.0, 2.0], std=[0.2, 0.3 ** 0.5], corr=M)


def by_fitted(M):
    return ec.Model(order=1).fitted([1.0, 2.0], M)


FIT = "centre and scale the variable of the fit"
ROUNDED = [(by_cov, "cov", [[0.03177108, 0.00575443], [0.00575441, 0.03044212]], "6.4e-07"),           # as published
           (by_cov, "cov", [[0.040, 0.0112], [0.011, 0.030]], "5.8e-03"), (by_corr, "corr", [[1.0, 0.5], [0.501, 1.0]], "1.0e-03"),
           (by_corr, "corr", [[1.0, 0.51], [0.5, 1.0]], "1.0e-02"), (by_fitted, "pcov", [[0.040, 0.0112], [0.011, 0.030]], "5.8e-03")]


@pytest.mark.parametrize("declare_by,name,M,gap", ROUNDED)
def test_a_rounded_matrix_is_refused_with_its_asymmetry_and_its_average(declare_by, name, M, gap):
    text = refusal(lambda: declare_by(M))
    assert text.startswith(f"{name} is not symmetric") and f" {gap} " in text and "(C + C.T) / 2" in text and (FIT in text) == (name == "pcov")
    assert ("m.fitted" in text) == (name == "cov")
    a, b = declare_by(remedy(text, **{name: M}))
    scale = 0.2 * 0.3 ** 0.5 if name == "corr" else 1.0
    assert ec.covariance_matrix([a, b])[0, 1] == pytest.approx(scale * (M[0][1] + M[1][0]) / 2, rel=1e-12)


@pytest.mark.parametrize("declare_by,name,diag", [(by_cov, "cov", (0.04, 0.03)), (by_corr, "corr", (1.0, 1.0)), (by_fitted, "pcov", (0.04, 0.03))])
@pytest.mark.parametrize("c", [0.011, -0.011, 2e-4])
@pytest.mark.parametrize("upper", [True, False])
def test_a_matrix_given_by_one_triangle_is_completed_not_averaged(declare_by, name, diag, c, upper):
    """The average would divide the covariance by two."""
    M = [[diag[0], c * upper], [c * (not upper), diag[1]]]
    text = refusal(lambda: declare_by(M))
    assert text.startswith(f"{name} is not symmetric") and "triangle" in text and "/ 2" not in text and FIT not in text
    full = remedy(text, **{name: M})
    assert full.tolist() == [[diag[0], c], [c, diag[1]]]
    scale = 0.2 * 0.3 ** 0.5 if name == "corr" else 1.0
    assert ec.covariance_matrix(declare_by(full))[0, 1] == pytest.approx(scale * c, rel=1e-12)


@pytest.mark.parametrize("declare_by,name,M,gap", [
    (by_cov, "cov", [[0.04, 0.01], [0.02, 0.03]], "2.9e-01"), (by_corr, "corr", [[1.0, 0.52], [0.5, 1.0]], "2.0e-02"),
    (by_cov, "cov", [[4e4, 1e-3], [3e-3, 1e-9]], "3.2e-01"),               # 5e-8 of the largest entry
    (by_fitted, "pcov", [[0.04, 0.01], [0.02, 0.03]], "2.9e-01")])
def test_another_asymmetry_has_no_remedy(declare_by, name, M, gap):
    text = refusal(lambda: declare_by(M))
    assert text.startswith(f"{name} is not symmetric") and f" {gap} " in text and remedy(text) is None and "C.T" not in text
    assert (FIT in text) == (name == "pcov")


def test_one_triangle_in_three_dimensions():
    """One zero is not a triangle; a triangle may hold zeros."""
    L = np.array([[1.0, 0, 0], [0.2, 1.0, 0], [0, 0.1, 1.0]])
    for M in (L, L.T):
        text = refusal(lambda: ec.Model(order=1).correlated([1.0, 2.0, 3.0], cov=M))
        assert remedy(text, cov=M).tolist() == [[1.0, 0.2, 0], [0.2, 1.0, 0.1], [0, 0.1, 1.0]]
    M = L + L.T - np.eye(3)
    M[0, 1] = 0
    assert "triangle" not in refusal(lambda: ec.Model(order=1).correlated([1.0, 2.0, 3.0], cov=M))


@pytest.mark.parametrize("declare_by,taken,refused,tolerance", [(by_cov, 5e-10, 2e-9, "1e-09"), (by_corr, 5e-10, 2e-9, "1e-09"),
                                                                (by_fitted, 9e-6, 2e-5, "1e-05")])
def test_the_tolerances(declare_by, taken, refused, tolerance):
    declare_by([[1.0, 0.5], [0.5 + taken, 1.0]])
    assert f"tolerance {tolerance})" in refusal(lambda: declare_by([[1.0, 0.5], [0.5 + refused, 1.0]]))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("M", [[[0.0, 1.0], [2.0, 1.0]], [[-1.0, 1.0], [2.0, 1.0]]])
def test_a_variance_that_is_not_positive_with_an_asymmetry(M):
    assert "not symmetric" in refusal(lambda: by_cov(M))


def test_a_matrix_rounded_until_it_is_not_positive():
    M = [[1.0, 0.99, 0.98], [0.99, 1.0, 1.0], [0.98, 1.0, 1.0]]
    for declaration in (lambda: ec.Model(order=1).correlated([1.0, 2.0, 3.0], cov=M), lambda: ec.Model(order=1).fitted([1.0, 2.0, 3.0], M)):
        assert "take more digits" in refusal(declaration)


# --- wrap called with options: every expression printed is run -----------------------------------------------------------
def written(text, f, values, **options):
    """The expression of the message, run, with the values of the options in place of the dots."""
    code = re.search(r"write (ec\.wrap\(.*\))$", text)[1]
    for k, v in options.items():
        assert f"{k}=..." in code
        code = code.replace(f"{k}=...", f"{k}={v!r}")
    assert "..." not in code
    return eval(code, {"ec": ec, "f": f, **values})


def covariance(p, q):
    return ec.covariance_matrix([p, q])[0, 1]


def test_an_option_that_is_a_quantity():
    m = ec.Model(order=1)
    x, g = m.input(3.0, std=0.2), m.input(2.0, std=0.15)

    def f(x, offset=0.0, gain=1.0):                                           # gain is not the second argument
        return x * gain + offset

    exact = x * g
    for call, names, options in ((lambda: ec.wrap(f)(x, gain=g), {"x": x}, {}), (lambda: ec.wrap(f)(x, offset=1.0, gain=g), {"x": x}, {"offset": 1.0}),
                                 (lambda: ec.wrap(f)(x=x, gain=g), {"x": x}, {}), (lambda: ec.wrap(f)(3.0, gain=g), {"x": 3.0}, {}),
                                 (lambda: ec.wrap(f)(x, 1.0, gain=g), {"x1": x, "x2": 1.0}, {}), (lambda: ec.wrap(f)(gain=g, x=x), {"x": x}, {})):
        q = written(refusal(call, TypeError), f, {**names, "gain": g}, **options)
        one = 3.0 * g if names.get("x") == 3.0 else exact
        assert q.value == pytest.approx(7.0 if options or "x2" in names else 6.0, rel=1e-12) and q.std == pytest.approx(one.std, rel=1e-6)
        assert covariance(q, g) == pytest.approx(covariance(one, g), rel=1e-6)


def test_the_name_of_an_option_does_not_collide():
    m = ec.Model(order=1)
    a, b = m.input(3.0, std=0.2), m.input(2.0, std=0.15)
    f = lambda t, x=1.0, x1=1.0: t * x * x1  # noqa: E731
    q = written(refusal(lambda: ec.wrap(f)(a, x=b), TypeError), f, {"arg": a, "x": b})
    assert q.value == 6.0 and q.std == pytest.approx((a * b).std, rel=1e-6)
    q = written(refusal(lambda: ec.wrap(f)(a, 2.0, x1=b), TypeError), f, {"arg1": a, "arg2": 2.0, "x1": b})
    assert q.value == 12.0


def test_the_options_of_wrap_are_kept():
    m = ec.Model(order=1)
    a, g, h = m.input_array([1.0, 2.0], std=0.1), m.input(2.0, std=0.15), m.input(5.0, std=0.3)

    def f(v, p=1, gain=1.0, shift=0.0):
        return float(np.sum(v ** p) * gain + shift)

    w = ec.wrap(f, array_input=True)
    for x in (a, list(a), np.array([1.0, 2.0])):
        q = written(refusal(lambda: w(x, p=3), TypeError), f, {"x": x}, p=3)
        assert (q if isinstance(q, float) else q.value) == 9.0
        q = written(refusal(lambda: w(x, p=3, shift=h, gain=g), TypeError), f, {"x": x, "gain": g, "shift": h}, p=3)
        exact = (x[0] ** 3 + x[1] ** 3) * g + h
        assert q.value == 23.0 and q.std == pytest.approx(exact.std, rel=1e-6) and covariance(q, h) == pytest.approx(0.09, rel=1e-6)

    two = lambda x, k=1.0: (k * x, x + k)  # noqa: E731
    p, q = written(refusal(lambda: ec.wrap(two, n_outputs=2)(g, k=h), TypeError), two, {"x": g, "k": h})
    assert (p.value, q.value) == (10.0, 7.0)
    turn = lambda x, k=1.0: complex(x, k)  # noqa: E731
    z = written(refusal(lambda: ec.wrap(turn, complex_output=True)(g, k=h), TypeError), turn, {"x": g, "k": h})
    assert z.value == 2 + 5j
    text = refusal(lambda: ec.wrap(f, gradient=lambda x: [1.0], hessian=lambda x: [[0.0]], step=0.1)(g, p=2), TypeError)
    assert "f(x, p=...), gradient=..., hessian=..., step=...)(x)" in text


def test_an_option_that_holds_several_quantities():
    m = ec.Model(order=1)
    x, a, z = m.input(3.0, std=0.2), m.input_array([1.0, 2.0], std=0.1), m.complex_input(1j, std=0.1, pseudo_variance=0.0)
    for v in (a, list(a), z):
        text = refusal(lambda: ec.wrap(lambda x, table: x)(x, table=v), TypeError)
        assert "table= holds" in text and "by position" in text and "lambda" not in text


# --- the page for users of uncertainties ------------------------------------------------------------------------------
def said(*pieces):
    page = " ".join(GUIDE.split())
    for p in pieces:
        assert p in page, p


trapezoid = getattr(np, "trapezoid", None) or np.trapz
W, T = np.array([1.0, 2.0, 3.0, 4.0]), np.arange(4.0)
REFUSED = {                                                 # f, and its linear or multilinear oracle on numbers
    "np.average": lambda z: np.average(z, weights=W), "np.prod": np.prod, "np.diff": np.diff, "np.sort": np.sort,
    "np.argmax": np.argmax, "np.trapezoid": lambda z: trapezoid(z, T), "np.median": np.median,
    "np.where": lambda z: np.where(z > 1.5, z, 0), "np.append": lambda z: np.append(z, z[0]),
    "np.hstack": lambda z: np.hstack([z, z]), "np.vstack": lambda z: np.vstack([z, z]),
    "np.insert": lambda z: np.insert(z, 1, z[0]), "np.outer": lambda z: np.outer(z, W),
    "np.any": lambda z: bool(np.any(z)),                    # NumPy 1: the element itself, for objects
    "np.polyval": lambda z: np.polyval(z, 1.5), "polyval at a": lambda z: np.polyval([1, 2], z),
    "copy": lambda z: z.copy(), "flatten": lambda z: z.flatten()}


@pytest.mark.parametrize("name", REFUSED)
def test_the_array_of_objects_takes_the_functions_that_the_array_refuses(name):
    """Values against NumPy on numbers; variances against the gradient by central differences (exact to rounding: each
    function is affine in each of its arguments, away from the ties)."""
    f, v = REFUSED[name], np.array([3.0, 1.0, 2.0, 5.0])
    C = 0.01 * (np.eye(4) + 0.5)
    a = ec.Model(order=1).correlated(v, cov=C, as_array=True)
    with pytest.raises((ec.UnsupportedOperationError, AttributeError)):
        f(a)
    out = np.ravel(np.array(f(np.array(a.tolist())), dtype=object))
    np.testing.assert_allclose([float(getattr(q, "value", q)) for q in out], np.ravel(f(v)).astype(float), rtol=1e-14)
    J = np.array([(np.ravel(f(v + d)).astype(float) - np.ravel(f(v - d)).astype(float)) / 0.5 for d in 0.25 * np.eye(4)])
    np.testing.assert_allclose([getattr(q, "gamma", 0.0) for q in out], np.einsum("ij,ik,kj->j", J, C, J), rtol=1e-12, atol=1e-16)


def test_the_limits_of_the_array_of_objects():
    said("`o = np.array(a.tolist())`", "`ec.array(o)` brings it back")
    m = ec.Model(order=1)
    a = m.input_array([[2.0, 1.0], [1.5, 3.0]], std=0.1)
    o = np.array(a.tolist())
    assert o.dtype == object and o.shape == (2, 2)
    for f in (np.exp, np.sqrt, np.std, np.linalg.inv, lambda z: np.percentile(z, 30)):
        with pytest.raises((TypeError, AttributeError)):
            f(o)
    assert np.array_equal(ec.exp(ec.array(o)).std, ec.exp(a).std)
    o[0, 1] = 7.0
    assert ec.array(o).values.tolist() == [[2.0, 7.0], [1.5, 3.0]] and ec.array(o).std[0, 1] == 0.0


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")      # np.matrix, in uncertainties
def test_the_matrix_product_of_umatrix():
    said("`unumpy.umatrix(values, stds)`, `a * b`, `a.I`", "`a @ b`, `ec.linalg.inv(a)`")
    v, s = [[2.0, 1.0], [1.0, 3.0]], [[0.1, 0.1], [0.1, 0.1]]
    a = ec.Model(order=1).input_array(v, std=s)
    assert ((a @ a).values.tolist(), (a * a).values.tolist()) == ([[5.0, 5.0], [5.0, 10.0]], [[4.0, 1.0], [1.0, 9.0]])
    unumpy = pytest.importorskip("uncertainties.unumpy")
    u = unumpy.umatrix(v, s)
    for ours, theirs in ((a @ a, u * u), (ec.linalg.inv(a), u.I)):
        np.testing.assert_allclose(ours.values, unumpy.nominal_values(theirs), rtol=1e-12)
        np.testing.assert_allclose(ours.std, unumpy.std_devs(theirs), rtol=1e-12)


def test_the_rounded_print_and_the_text_without_loss():
    said('`print(f"{x:u}")`', '`f"{x.value!r} {x.std!r}"`', "`v, s = map(float, text.split())`")
    m = ec.Model(order=1)
    x = m.input(5.0, std=0.223606797749979)
    assert f"{x:u}" == "5.00 ± 0.22" and str(x) == "5.00 ± 0.22"
    uncertainties = pytest.importorskip("uncertainties")
    assert str(uncertainties.ufloat(5.0, 0.223606797749979)) == "5.00+/-0.22"


def test_the_text_without_loss_is_read_back():
    m, rng = ec.Model(order=1), random.Random(1)
    for _ in range(300):
        x = m.input(rng.choice([-1, 1]) * 10 ** rng.uniform(-20, 20), std=10 ** rng.uniform(-25, 20)) * 3
        v, s = map(float, f"{x.value!r} {x.std!r}".split())
        assert (v, s) == (x.value, x.std)


def test_options_arrays_and_integers_go_through_a_lambda():
    said('`ec.wrap(lambda x: f(x, table, mode="b"))(x)`')
    table = np.arange(5) ** 2

    def f(x, table, n=1, mode="a"):
        return float(np.interp(x, np.arange(len(table)), table)) * (range(4)[n] if mode == "b" else 0)

    x = ec.Model(order=1).input(2.5, std=0.1)
    with pytest.raises(ec.InputError):
        ec.wrap(f)(x, table)
    for arg in (x, 2.5):                                     # it said that f has no argument mode
        with pytest.raises(TypeError, match=r"positional arguments only.* ec\.wrap\(lambda x: f\(x, mode=\.\.\.\)\)"):
            ec.wrap(f)(arg, mode="b")
    y = ec.wrap(lambda x: f(x, table, n=2, mode="b"))(x)     # slope 5 between 2 and 3
    assert y.value == 13.0 and y.std == pytest.approx(2 * 5 * 0.1, rel=1e-6)


def test_the_line_on_plots():
    """matplotlib is not needed by the tests: the attributes that the line names, and, where it is installed, what it says."""
    said("`plt.errorbar(x, y.values, yerr=y.std, fmt=\"o\")`", "`plt.plot(x, y)` draws the values alone, without a message")
    y = ec.Model(order=1).input_array([1.0, 2.0, 4.0], std=[0.1, 0.2, 0.3])
    assert type(y.values) is type(y.std) is np.ndarray and y.std.tolist() == [0.1, 0.2, 0.3]
    figure = pytest.importorskip("matplotlib.figure")
    ax = figure.Figure().subplots()
    assert ax.plot([1, 2, 3], y)[0].get_ydata().tolist() == [1.0, 2.0, 4.0]
    bars = ax.errorbar([1, 2, 3], y.values, yerr=y.std, fmt="o")[2][0].get_segments()
    np.testing.assert_allclose([b[1, 1] - b[0, 1] for b in bars], 2 * y.std)


def test_a_quantity_is_not_a_key():
    said("a quantity is not hashable")
    x = ec.Model(order=1).input(1.0, std=0.1)
    with pytest.raises(TypeError):
        {x: 1}


def test_every_row_of_the_dictionary_has_two_cells():
    rows = [r for r in GUIDE.splitlines() if r.startswith("|")]
    assert len(rows) > 18 and all(len(re.split(r"(?<!\\)\|", r)) == 4 for r in rows)


# --- sentences of the other pages -------------------------------------------------------------------------------------
def test_an_input_without_effect_at_the_first_order():
    """getting-started: the exact variance of L cos β for independent normal errors, from E cos β and E cos² β."""
    mpmath = pytest.importorskip("mpmath")
    s2, length, s = mpmath.mpf("0.05") ** 2, 100, mpmath.mpf("0.01")
    exact = mpmath.sqrt((length ** 2 + s ** 2) * (1 + mpmath.exp(-2 * s2)) / 2 - (length * mpmath.exp(-s2 / 2)) ** 2)
    assert round(float(exact), 3) == 0.177
    m = ec.Model(order=2)
    p = m.input(100.0, std=0.01, bias=0.0) * ec.cos(m.input(0.0, std=0.05, bias=0.0))
    assert p.bias == pytest.approx(-0.125, rel=1e-12) and 12 < -p.bias / p.std < 13
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        p.summary()


@pytest.mark.parametrize("seed", range(5))
def test_the_bound_by_the_curvature_terms(seed):
    """external-solver: for q = g·h + ½ h·H h, h normal of covariance diag(σ²), Var q − Γ = ½ tr((HD)²) ≥ 2 Σκ²."""
    rng = np.random.default_rng(seed)
    n, H, g, sd = 4, rng.standard_normal((4, 4)), rng.standard_normal(4), rng.uniform(0.1, 2.0, 4)
    H = H + H.T
    m = ec.Model(order=2, bias_breakdown=True)
    h = [m.input(0.0, std=s, bias=0.0, name=f"h{i}") for i, s in enumerate(sd)]
    q = sum(g[i] * h[i] for i in range(n)) + sum(0.5 * H[i, j] * h[i] * h[j] for i in range(n) for j in range(n))
    kappa = ec.contributions(q, by="source", kind="bias")
    M = sd[:, None] * H * sd
    assert [kappa[f"h{i}"] for i in range(n)] == pytest.approx(np.diag(M) / 2, rel=1e-12)
    assert 2 * sum(k * k for k in kappa.values()) <= 0.5 * np.trace(M @ M) * (1 + 1e-12)
    x, y = h[:2]
    assert sum(abs(k) for k in ec.contributions(x * y, by="source", kind="bias").values()) == 0.0


def test_no_warning_with_ten_more_inputs(recwarn):
    m = ec.Model(order=2)
    u, v = m.input(0.45, std=1.0, bias=0.0), m.input(0.0, std=1.0, bias=0.0)
    with pytest.warns(ec.DegenerateFirstOrderWarning):
        (u ** 2 + v ** 2).summary()
    recwarn.clear()
    for _ in range(10):
        m.input(1.0, std=0.1, bias=0.0)
    (u ** 2 + v ** 2).summary()
    assert not recwarn.list


def test_getting_started_says_what_a_tolerance_is_and_which_order_to_take():
    """A reader who follows this page alone declared ± 0.2 °C of a data sheet as a standard deviation."""
    text = (Path(__file__).parent.parent / "docs/getting-started.md").read_text(encoding="utf-8")
    first = text[:text.index("## Second order")]
    assert "`std=0.2 / 3**0.5`" in first and "Start there; take order 2 when" in first
