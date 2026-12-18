"""The guide to complex quantities (docs/complex-quantities.md): every code block runs, every printed value is the one
written in its comment (to twelve significant digits, complex numbers included), and every printed value is computed
again without the library, by SymPy, from the definitions (the sharps, Γ and A of Bouleau's calculus applied to the
real map x ↦ (U, V); the finite-scale estimators of compare_methods from their formulas), and from the closed form
written in its comment."""

import ast
import contextlib
import functools
import io
import re
import warnings
from pathlib import Path

import pytest

import errorcalculus as ec

PAGE = Path(__file__).resolve().parents[1] / "docs" / "complex-quantities.md"
REFUSALS = ("DomainError",)


def _literal(comment):
    """The number a comment begins with: up to " = " (e.g. "7.0 = |2 + i|² + |1 − i|²")."""
    return comment.split(" = ", 1)[0].strip()


def _blocks():
    return re.findall(r"```python\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S)


def _run_page():
    """Runs the blocks of the page in one namespace, one top-level statement at a time. Returns the printed numbers, in
    the order of the page, as (source, value before printing, printed text, literal of the comment, whole comment),
    the refusals checked, as (source, comment, message of the exception), and the namespace."""
    ns, printed, refused = {}, [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for block in _blocks():
            lines = block.splitlines()
            for node in ast.parse(block).body:
                src = "\n".join(lines[node.lineno - 1:node.end_lineno])
                first = lines[node.lineno - 1]
                comment = first.partition("  #")[2].strip().lstrip("#").strip()
                code = compile(ast.Module([node], []), str(PAGE.name), "exec")
                if comment.startswith(REFUSALS):
                    with pytest.raises(getattr(ec, comment.split(":")[0])) as exc:
                        exec(code, ns)
                    refused.append((src, comment, str(exc.value)))
                    continue
                is_print = (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                            and getattr(node.value.func, "id", None) == "print")
                if not is_print:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        exec(code, ns)
                    assert buf.getvalue() == "", ("output from a statement that is not a commented print", src)
                    continue
                assert len(node.value.args) == 1, ("one value per print", src)
                value = eval(compile(ast.Expression(node.value.args[0]), str(PAGE.name), "eval"), ns)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(code, ns)
                assert buf.getvalue().count("\n") == 1, ("one line per print", src)
                printed.append((src, complex(value), buf.getvalue().strip(), _literal(comment), comment))
    return printed, refused, ns


@pytest.fixture(scope="module")
def page_run():
    return _run_page()


def _close(a: complex, b: complex, rel: float = 1e-12) -> bool:
    """|a − b| ≤ rel·|b| (a zero b must be met exactly)."""
    return abs(a - b) <= rel * abs(b)


def test_the_page_is_in_the_table_of_contents_after_comparison():
    index = (PAGE.parent / "index.md").read_text(encoding="utf-8")
    assert "\ncomplex-quantities\n" in index
    assert index.index("\ncomparison\n") < index.index("\ncomplex-quantities\n")


def test_every_print_is_at_the_top_level_of_its_block():
    """Only top-level prints are compared: a print inside a loop, a test or a function would escape the checks."""
    for block in _blocks():
        tree = ast.parse(block)
        top = {id(node.value) for node in tree.body if isinstance(node, ast.Expr)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "print":
                assert id(node) in top, ("print below the top level", ast.unparse(node))


def test_a_refusal_is_the_last_statement_of_its_block():
    """Run as a notebook cell, a block stops at its first exception: a refusal must end its block."""
    for block in _blocks():
        lines = block.splitlines()
        body = ast.parse(block).body
        for k, node in enumerate(body):
            comment = lines[node.lineno - 1].partition("  #")[2].strip().lstrip("#").strip()
            if comment.startswith(REFUSALS):
                assert k == len(body) - 1, ("a refusal before the end of its block", lines[node.lineno - 1])


def test_the_refusal_at_the_singular_point_gives_its_reason(page_run):
    _, refused, _ = page_run
    assert len(refused) == 1
    src, comment, message = refused[0]
    assert src.startswith("ec.log(Z0)") and comment == "DomainError: log at 0"
    assert message.startswith("log at 0:") and "not differentiable" in message


def test_every_printed_value_is_the_one_written(page_run):
    """The literal of the comment is the printed number, to twelve significant digits (relative to its modulus)."""
    printed, _, _ = page_run
    for src, value, out, lit, _ in printed:
        assert complex(out) == value, (src, out, value)
        assert _close(complex(out), complex(lit)), (src, out, lit)


# --- oracles, without the library -------------------------------------------------------------------------------------
def _calculus(sp, F, xs, at, C, A):
    """Bouleau's calculus at a point, from the definitions, for a complex expression F of the real variables xs: the
    sharp ∂F, P = Σ ∂_kF ∂_lF C_kl, G = Σ ∂_kF conj(∂_lF) C_kl, the bias Σ ∂_kF A_k + ½ Σ ∂_klF C_kl; also the
    gradient, for the covariances between two expressions."""
    grad = [sp.diff(F, x).subs(at) for x in xs]
    n = len(xs)
    P = sum(grad[k] * grad[l] * C[k][l] for k in range(n) for l in range(n))
    G = sum(grad[k] * sp.conjugate(grad[l]) * C[k][l] for k in range(n) for l in range(n))
    bias = (sum(grad[k] * A[k] for k in range(n))
            + sp.Rational(1, 2) * sum(sp.diff(F, xs[k], xs[l]).subs(at) * C[k][l] for k in range(n) for l in range(n)))
    return sp.expand(G), sp.expand(P), sp.expand(bias), grad


def _normal_moments(sp, mu, var, k):
    """E[t^j], j ≤ k, for t normal of mean mu and variance var, from the moment generating function."""
    u = sp.Symbol("u")
    mgf = sp.exp(mu * u + var * u ** 2 / 2)
    return [sp.simplify(sp.diff(mgf, u, j).subs(u, 0)) for j in range(k + 1)]


@functools.lru_cache(maxsize=1)
def _exact_values():
    """The exact value of every printed number of the page, in its order, by SymPy from the definitions."""
    sp = pytest.importorskip("sympy")
    R, I = sp.Rational, sp.I
    a, b, x, y, t = sp.symbols("a b x y t", real=True)
    out = []

    # 1. F = (1 + 2a + b) + i(2 + a − b), two unit sources of biases 1/2 and −1/4
    F = (1 + 2 * a + b) + I * (2 + a - b)
    at, C, A = {a: 0, b: 0}, [[1, 0], [0, 1]], [R(1, 2), R(-1, 4)]
    G, P, B, gF = _calculus(sp, F, [a, b], at, C, A)
    gU = [sp.re(g) for g in gF]
    gV = [sp.im(g) for g in gF]
    out += [F.subs(at), G, P, B,
            sum(g * g for g in gU), sum(g * g for g in gV), sum(p * q for p, q in zip(gU, gV))]   # real_cov()

    # 2. exp(F)
    E = sp.exp(F)
    G, P, B, _ = _calculus(sp, E, [a, b], at, C, A)
    out += [G, P, B]

    # 3. complex inputs: the pair (x, y) of covariance ½ [[G + Re p, Im p], [Im p, G − Re p]] and bias (Re β, Im β)
    def pair(g, p):
        return [[(g + sp.re(p)) / 2, sp.im(p) / 2], [sp.im(p) / 2, (g - sp.re(p)) / 2]]

    z0 = {x: 1, y: 2}
    CZ, AZ = pair(13, -5 + 3 * I), [0, R(1, 2)]
    out += [CZ[0][0], CZ[1][1], CZ[0][1]]
    G, P, B, _ = _calculus(sp, (x + I * y) ** 2, [x, y], z0, CZ, AZ)
    out += [G, B]
    G, P, B, _ = _calculus(sp, (x + I * y) ** 2, [x, y], z0, pair(2, 0), AZ)
    out += [G, P, B]

    # 4. the array [F, F², exp F]: the value and G of F², Γ(F, conj F²) and Γ(F, F²)
    G2, _, _, g2 = _calculus(sp, F ** 2, [a, b], at, C, A)
    out += [(F ** 2).subs(at), G2,
            sp.expand(sum(gF[k] * sp.conjugate(g2[k]) for k in range(2))),
            sp.expand(sum(gF[k] * g2[k] for k in range(2)))]

    # 5. compare_methods on f(t) = t² + it at t = 0, variance 4, bias 1, scale s = 1/4
    s, var, bias = R(1, 4), 4, 1
    f = t ** 2 + I * t
    # the calculus: s·Γ, s·A
    Gc, Pc, Bc, _ = _calculus(sp, f, [t], {t: 0}, [[var]], [bias])
    # sigma points (k = 1): t± = s b ± √(k s)·σ, d = half difference of (U, V)
    tp, tm = s * bias + sp.sqrt(s) * 2, s * bias - sp.sqrt(s) * 2
    d = (f.subs(t, tp) - f.subs(t, tm)) / 2
    dU, dV = sp.re(d), sp.im(d)
    Gs, Ps = dU ** 2 + dV ** 2, dU ** 2 - dV ** 2 + 2 * I * dU * dV
    # second-order Taylor moments: exact for this quadratic f, t normal of mean s·b and variance s·σ²
    m = _normal_moments(sp, s * bias, s * var, 4)
    var_U = m[4] - m[2] ** 2
    var_V = m[2] - m[1] ** 2
    cov_UV = m[3] - m[2] * m[1]
    Gt, Pt, Bt = var_U + var_V, var_U - var_V + 2 * I * cov_UV, m[2] + I * m[1]
    out += [s * Gc, Gs, Gt, s * Pc, Ps, Pt, s * Bc, Bt]
    return [sp.expand(sp.sympify(v)) for v in out]


def test_every_printed_value_is_the_exact_value(page_run):
    sp = pytest.importorskip("sympy")
    printed, _, _ = page_run
    ex = _exact_values()
    assert len(printed) == len(ex)
    for (src, value, out, lit, _), v in zip(printed, ex):
        exact = complex(sp.N(v, 40))
        assert _close(value, exact), (src, value, exact)
        assert _close(complex(lit), exact), (src, lit, exact)


def test_the_comments_are_the_approved_ones_and_their_equalities_hold(page_run):
    """The comment of every printed number is, whole, the printed number followed by an approved text; every member of
    an equality written there ("= …") is given here by its value, and each must equal the oracle of that print."""
    sp = pytest.importorskip("sympy")
    R, I, e = sp.Rational, sp.I, sp.E
    ex = _exact_values()
    G, P = ex[1], ex[2]
    z = 1 + 2 * I                       # the value of F, and of the complex inputs
    s = R(1, 4)
    tails = {0: ("", []),
             1: (" = |2 + i|² + |1 − i|²", [sp.Abs(2 + I) ** 2 + sp.Abs(1 - I) ** 2]),
             2: (" = (2 + i)² + (1 − i)²", [(2 + I) ** 2 + (1 - I) ** 2]),
             3: (" = (2 + i)·0.5 + (1 − i)·(−0.25)", [(2 + I) * R(1, 2) + (1 - I) * R(-1, 4)]),
             4: (" = (G + Re P)/2", [(G + sp.re(P)) / 2]),
             5: (" = (G − Re P)/2", [(G - sp.re(P)) / 2]),
             6: (" = Im P/2", [sp.im(P) / 2]),
             7: (" = 7e²", [7 * e ** 2]),
             8: (" = e^(2 + 4i) (3 + 2i)", [sp.exp(2 + 4 * I) * (3 + 2 * I)]),
             9: (" = e^(1 + 2i) (2.25 + 1.75i)", [sp.exp(1 + 2 * I) * (R(9, 4) + R(7, 4) * I)]),
             10: (" = (13 − 5)/2", [R(13 - 5, 2)]),
             11: (" = (13 + 5)/2", [R(13 + 5, 2)]),
             12: (" = 3/2", [R(3, 2)]),
             13: (" = |2z|²·13", [sp.Abs(2 * z) ** 2 * 13]),
             14: (" = 2z·0.5i + (−5 + 3i)", [2 * z * I / 2 + (-5 + 3 * I)]),
             15: (" = |2z|²·2", [sp.Abs(2 * z) ** 2 * 2]),
             16: (" = (2z)²·0", [(2 * z) ** 2 * 0]),
             17: (" = 2z·0.5i", [2 * z * I / 2]),
             18: (" = (1 + 2i)²", [(1 + 2 * I) ** 2]),
             19: (" = |2F|² G = 4·5·7", [sp.Abs(2 * z) ** 2 * G, 4 * 5 * 7]),
             20: (" = conj(2F) G", [sp.conjugate(2 * z) * G]),
             21: (" = 2F P", [2 * z * P]),
             22: (" = s·4", [s * 4]),
             23: (" = 0.25 + 1", [R(1, 4) + 1]),
             24: (" = 2.25 + 1", [R(9, 4) + 1]),
             25: (" = −s·4", [-s * 4]),
             26: (" = 0.25 − 1 + 2i·0.5", [R(1, 4) - 1 + 2 * I * R(1, 2)]),
             27: (" = 2.25 − 1 + 2i·0.5", [R(9, 4) - 1 + 2 * I * R(1, 2)]),
             28: (" = s(4 + i)", [s * (4 + I)]),
             29: (" = s(4 + i) + ½ s²·2", [s * (4 + I) + R(1, 2) * s ** 2 * 2])}
    printed, _, _ = page_run
    assert sorted(tails) == list(range(len(printed))) and len(ex) == len(printed)
    for k, (tail, values) in tails.items():
        lit, comment = printed[k][3], printed[k][4]
        assert comment == lit + tail, (k, comment, lit + tail)
        for v in values:
            assert sp.simplify(sp.expand_complex(v - ex[k])) == 0, (k, tail, v, ex[k])


def test_the_closed_forms_of_the_exponential_by_cmath():
    """The three readings of exp F, from the closed forms, by cmath (a check of the SymPy oracle by another route)."""
    import cmath
    import math
    ex = _exact_values()
    sp = pytest.importorskip("sympy")
    for k, v in ((7, 7 * math.e ** 2), (8, cmath.exp(2 + 4j) * (3 + 2j)), (9, cmath.exp(1 + 2j) * (2.25 + 1.75j))):
        assert _close(v, complex(sp.N(ex[k], 40)), 1e-14), (k, v)


def test_the_statements_of_the_text():
    """Targeted guards on the prose: the API as the library has it (real_cov is a method), the formulas of the text,
    and nothing left unfinished."""
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    for wrong in ("real_cov[", "see the test", "…", "TODO", "XXX"):
        assert wrong not in text, wrong
    for right in ("returned by the method `real_cov()`", "A[φ(F)] = φ′(F) A[F] + ½ φ″(F) P[F]",
                  "A[F] + ½ P[F] = (0.75 + 0.75i) + (1.5 + i) = 2.25 + 1.75i", "(|P| ≤ G always)",
                  "The bias of Z² is 2z A[Z] + P[Z]", "Σ F♯ conj(2F F♯) = conj(2F) Σ|F♯|²",
                  "Σ F♯ (2F F♯) = 2F Σ(F♯)²", "the sigma points the squared half difference d² = 0.25",
                  "the exact variance 2.25 of t² for t normal of mean s·1 and variance s·4",
                  "½ s² bᵀHb = ½ s²·2", "`complex_output=True`", "{doc}`comparison`",
                  "At 0 the logarithm is not defined and the square root is not differentiable",
                  "`gauss` the same without the bias, and `sensitivity` only the complex gradient",
                  "no element lies on the real axis or at a pole of `tan` or `tanh`"):
        assert right in text, right


def test_the_names_used_by_the_page_are_those_of_the_library():
    """The page calls real_cov(), hermitian_cov() and pseudo_cov() as methods and reads the other readings as
    attributes, as the classes define them."""
    import inspect
    ComplexQuantity, ComplexQuantityArray = ec.ComplexQuantity, ec.ComplexQuantityArray
    assert inspect.isfunction(ComplexQuantity.__dict__["real_cov"])
    for name in ("hermitian_gamma", "pseudo_gamma", "bias", "value"):
        assert isinstance(inspect.getattr_static(ComplexQuantity, name), property), name
    for name in ("hermitian_cov", "pseudo_cov"):
        assert inspect.isfunction(ComplexQuantityArray.__dict__[name]), name
    for name in ("hermitian_gamma", "pseudo_gamma", "values", "bias"):
        assert isinstance(inspect.getattr_static(ComplexQuantityArray, name), property), name
    for name in ("complex_quantity", "array", "exp", "log", "compare_methods"):
        assert hasattr(ec, name), name
    assert hasattr(ec.Model, "complex_input")
    fields = set(ec.ComplexMethodResult.__dataclass_fields__)
    assert {"hermitian_variance", "pseudo_variance", "bias", "real_cov"} <= fields


def test_what_each_method_returns_as_section_5_says():
    """§ 5: covariance, G, P and bias for sigma_points, monte_carlo, taylor2 and calculus (the bias at order 2 only);
    gauss without the bias; sensitivity only the gradient. § 2: log and sqrt refused at 0."""
    f = lambda t: t * t + 1j * t  # noqa: E731
    for order in (1, 2):
        m = ec.Model(order=order)
        x = m.input(0.5, variance=4.0, bias=1.0 if order == 2 else None)
        r = ec.compare_methods(f, [x], methods=("calculus", "gauss", "sensitivity", "sigma_points", "monte_carlo",
                                                "taylor2"), scale=0.25, n_samples=400, seed=1,
                               complex_output=True).results
        for k in ("sigma_points", "monte_carlo", "taylor2", "calculus", "gauss"):
            assert r[k].real_cov is not None and r[k].hermitian_variance is not None, k
            assert r[k].pseudo_variance is not None, k
        for k in ("sigma_points", "monte_carlo", "taylor2"):
            assert r[k].bias is not None, k
        assert (r["calculus"].bias is None) == (order == 1)
        assert r["gauss"].bias is None and r["gauss"].bias_estimate is None
        s = r["sensitivity"]
        assert s.gradient is not None
        assert s.real_cov is None and s.hermitian_variance is None and s.pseudo_variance is None and s.bias is None
    m = ec.Model(order=2)
    a, b = m.input(0.0, std=1.0, bias=0.0), m.input(0.0, std=1.0, bias=0.0)
    for fn in (ec.log, ec.sqrt):
        with pytest.raises(ec.DomainError):
            fn(ec.complex_quantity(a, b))


# --- the prose: every number and formula of the text, computed again ------------------------------------------------
# Each statement of the prose that holds a number or a formula is an item: a pattern read in the page, whose groups
# are the numbers as the page writes them, and a check that computes them again (SymPy or exact arithmetic for a value
# of the theory, the library for an output of the library) and confronts them with the page. A formula is read whole:
# the item holds its text, and the check the identity, computed. Every number of the prose lies in an item, and every
# mutation of one of them is caught (the last tests).
_WORDS = {"two": 2, "three": 3, "four": 4, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13}
_ORDINALS = {"first": 1, "second": 2, "third": 3}
_POWERS = {"²": 2, "³": 3}
_NUMBER = re.compile(r"\d+(?:[./]\d+)?|½|[²³]|\b(?:two|three|four|ten|eleven|twelve|thirteen|first|second|third)\b")


def _prose(page: str) -> str:
    """The prose of the page: the code blocks and the titles removed, the white space normalised."""
    text = re.sub(r"```python\n.*?```", " ", page, flags=re.S)
    text = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    return " ".join(text.split())


def _value(s: str, **names):
    """A number or an expression as the page writes it (−, ·, ½, ², i, e^…), as an exact SymPy expression."""
    import sympy as sp

    t = (s.strip().replace("−", "-").replace("·", "*").replace("½", "(1/2)").replace("²", "**2").replace("³", "**3")
         .replace("^", "**"))
    t = re.sub(r"(\d)\s*i\b", r"\1*I", t)
    t = re.sub(r"\bi(?=[a-zA-Z])", "I*", t)            # "it": i·t
    t = re.sub(r"\bi\b", "I", t)
    return sp.sympify(t, locals={"I": sp.I, "e": sp.E, **names}, rational=True)


def _same(x, y) -> bool:
    """Two exact values (SymPy, or a float read exactly) are equal."""
    import sympy as sp

    return sp.simplify(sp.expand_complex(sp.nsimplify(x, rational=True) - sp.nsimplify(y, rational=True))) == 0


@functools.lru_cache(maxsize=None)
def _vectorised(k: int):
    """(taken, values bit for bit): whether exp of an array whose elements have k sources together (one each, sparse)
    takes the vectorised path, and whether its values are those of the elements alone, bit for bit."""
    import math

    import numpy as np

    from errorcalculus import _complex_array as CA

    calls = []
    original = CA._wide_engine

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    m = ec.Model(order=2)
    A = ec.complex_quantity(1.0 + m.input_array(np.zeros(k), std=1.0, bias=0.0), 1.0)
    CA._wide_engine = spy
    try:
        E = ec.exp(A)
    finally:
        CA._wide_engine = original
    alone = [ec.exp(A[i]).value for i in range(k)]
    bits = all(v == w and math.copysign(1.0, v.real) == math.copysign(1.0, w.real)
               and math.copysign(1.0, v.imag) == math.copysign(1.0, w.imag) for v, w in zip(E.values.tolist(), alone))
    return bool(calls), bits


@functools.lru_cache(maxsize=None)
def _normal_square_variance(mu, var):
    """Var(t²) for t normal of mean mu and variance var, from the moment generating function (SymPy)."""
    import sympy as sp

    m = _normal_moments(sp, sp.nsimplify(mu), sp.nsimplify(var), 4)
    return sp.simplify(m[4] - m[2] ** 2)


def _facts(ns):
    """The values and identities that the items confront with the page, computed once: the library on the objects of
    the page (its namespace), SymPy from the definitions."""
    import cmath
    import inspect

    import numpy as np
    import sympy as sp

    from errorcalculus import _complex as C

    I = sp.I
    ex = _exact_values()
    f = {}
    F, a, b = ns["F"], ns["a"], ns["b"]
    G, P, A = F.hermitian_gamma, F.pseudo_gamma, F.bias
    f["rel"] = inspect.signature(_close).parameters["rel"].default
    f["api titles"] = re.findall(r"^## (.+)$", (PAGE.parent / "api.md").read_text(encoding="utf-8"), re.M)
    f["test file"] = "tests/" + Path(__file__).name
    f["F = U + iV"] = F.value == complex(F.real.value, F.imag.value)
    f["inputs"] = (a, b)
    # the sharps, by SymPy (the derivatives of F) and by the library (its two parts)
    xa, xb = sp.symbols("a b", real=True)
    Fs = (1 + 2 * xa + xb) + I * (2 + xa - xb)
    at = {xa: 0, xb: 0}
    grad = {"a": sp.diff(Fs, xa).subs(at), "b": sp.diff(Fs, xb).subs(at)}
    f["grad"] = grad
    f["sharp"] = {k: complex(F.real.sharp.get(k, 0.0), F.imag.sharp.get(k, 0.0)) for k in ("a", "b")}
    sh = list(f["sharp"].values())
    f["two parts refused"] = all(_raises(lambda w=w: getattr(F, w), ec.UnsupportedOperationError)
                                 for w in ("sharp", "gamma", "std")) and len((F.real.sharp, F.imag.sharp)) == 2
    gU, gV, gUV = ec.gamma(F.real), ec.gamma(F.imag), ec.gamma(F.real, F.imag)
    f["G = Γ[U] + Γ[V] = Σ|F♯|²"] = (_close(G, gU + gV) and _close(G, sum(abs(z) ** 2 for z in sh))
                                      and _same(ex[1], sum(sp.Abs(g) ** 2 for g in grad.values())))
    f["P = Γ[U] − Γ[V] + 2iΓ[U, V] = Σ(F♯)²"] = (_close(P, gU - gV + 2j * gUV) and _close(P, sum(z * z for z in sh))
                                                 and _same(ex[2], sum(g * g for g in grad.values())))
    vU, vV, c = sp.symbols("vU vV c", real=True)
    f["P = 0"] = sp.simplify((vU - vV + 2 * I * c).subs({vV: vU, c: 0})) == 0
    r1, r2, th = sp.symbols("r1 r2 theta", real=True)
    zs = [r1 * sp.exp(I * th), r2 * sp.exp(I * th)]
    Pl, Gl = sum(z * z for z in zs), sum(z * sp.conjugate(z) for z in zs)
    f["|P| = G on a line"] = sp.simplify(sp.expand_complex(Pl * sp.conjugate(Pl) - Gl ** 2)) == 0
    u1, u2, v1, v2 = sp.symbols("u1 u2 v1 v2", real=True)
    Gs = u1 ** 2 + u2 ** 2 + v1 ** 2 + v2 ** 2
    Ps = (u1 ** 2 + u2 ** 2) - (v1 ** 2 + v2 ** 2) + 2 * I * (u1 * v1 + u2 * v2)
    f["|P| ≤ G"] = (sp.expand(sp.expand_complex(Gs ** 2 - Ps * sp.conjugate(Ps)) - 4 * (u1 * v2 - u2 * v1) ** 2) == 0
                    and abs(P) <= G)
    f["real_cov shape"] = F.real_cov().shape
    # the holomorphic functions: G, P and A of φ(F) against φ′ and φ″ (SymPy) at the value of F
    f["holomorphic"] = tuple(C.HOLOMORPHIC)
    w = sp.Symbol("w")
    z0 = sp.nsimplify(F.value)
    become, bias = True, True
    for name in C.HOLOMORPHIC:
        phi = getattr(sp, name)(w)
        d1 = complex(sp.N(sp.diff(phi, w).subs(w, z0), 40))
        d2 = complex(sp.N(sp.diff(phi, w, 2).subs(w, z0), 40))
        for R in (getattr(ec, name)(F), getattr(np, name)(F)):
            become = (become and _close(R.hermitian_gamma, abs(d1) ** 2 * G) and _close(R.pseudo_gamma, d1 * d1 * P))
            bias = bias and _close(R.bias, d1 * A + 0.5 * d2 * P)
    f["|φ′|² G and φ′² P"] = become
    f["A[φ(F)]"] = bias
    m3 = ec.Model(order=2)
    f["P = 0, no curvature term"] = all(
        abs(ec.exp(m3.complex_input(1 + 2j, variance=v, pseudo_variance=0.0, bias=0.0)).bias)
        <= 1e-15 * v * abs(cmath.exp(1 + 2j)) for v in (0.5, 2.0, 13.0))
    f["φ′ = φ″ = e^F"] = sp.diff(sp.exp(w), w) == sp.exp(w) and sp.diff(sp.exp(w), w, 2) == sp.exp(w)
    f["A"], f["P/2"] = ex[3], ex[2] / 2
    f["A, P/2 by the library"] = _close(A, complex(sp.N(ex[3]))) and _close(P / 2, complex(sp.N(ex[2] / 2)))
    # the cut and the singular point
    m5 = ec.Model(order=2)
    u, v = m5.input(0.0, std=1.0, bias=0.0), m5.input(0.0, std=1.0, bias=0.0)
    cut = True
    for fn in (ec.log, ec.sqrt):
        cut = (cut and _raises(lambda fn=fn: fn(ec.complex_quantity(-1.0 + u, v)), ec.NonDifferentiableError)
               and not _raises(lambda fn=fn: fn(ec.complex_quantity(1.0 + u, v)), Exception)
               and not _raises(lambda fn=fn: fn(ec.complex_quantity(-1.0 + u, -0.0)), Exception)
               and _raises(lambda fn=fn: fn(ec.complex_quantity(u, v)), ec.DomainError))
    f["cut"] = cut
    # complex inputs
    m, Z, W = ns["m"], ns["Z"], ns["W"]
    f["z parts"] = (any(q is Z.real for q in m.inputs) and any(q is Z.imag for q in m.inputs)
                    and m.factor("z").shape[0] == 2 and "z" in m.groups)
    f["names"] = m._names
    f["page order"] = m.order                           # the model of the page: ec.Model(order=2)
    orders = []
    for o in (1, 2):
        if not _raises(lambda o=o: ec.Model(order=o).complex_input(1.0, variance=1.0, pseudo_variance=0.0,
                                                                     bias=0.5j), ec.FirstOrderError):
            orders.append(o)
    f["bias orders"] = orders
    f["φ″ of w²"] = sp.diff(w ** 2, w, 2)
    f["Z² bias"] = _close(W.bias, 2 * Z.value * Z.bias + Z.pseudo_gamma)
    m6 = ec.Model(order=2)
    nc = True
    for v6 in (2.0, 13.0, 1e6):
        K = m6.complex_input(1 + 2j, variance=v6, pseudo_variance=0.0, bias=0.5j)
        # no term of the order of G: the bias is 2z·A, up to the roundings of terms of the order of G
        nc = nc and abs((K * K).bias - 2 * (1 + 2j) * 0.5j) <= 4 * 2.0 ** -52 * v6
    f["no curvature, whatever G"] = nc
    # the arrays: the matrices from the sharps, with the readings on their diagonals
    X = ns["X"]
    N = X.size
    S = np.array([[complex(X[i].real.sharp.get(s, 0.0), X[i].imag.sharp.get(s, 0.0)) for s in m.sources]
                  for i in range(N)])
    H, Q = X.hermitian_cov(), X.pseudo_cov()
    f["N × N matrices"] = (H.shape == (N, N) == Q.shape and np.allclose(H, S @ S.conj().T, rtol=1e-12, atol=0)
                           and np.allclose(Q, S @ S.T, rtol=1e-12, atol=0)
                           and np.array_equal(np.diag(H), X.hermitian_gamma)
                           and np.array_equal(np.diag(Q), X.pseudo_gamma))
    F0 = Fs.subs(at)
    g2 = [sp.diff(Fs ** 2, x).subs(at) for x in (xa, xb)]
    g1 = list(grad.values())
    f["(F²)♯ = 2F F♯"] = all(_same(p, 2 * F0 * q) for p, q in zip(g2, g1))
    f["powers of X[1]"] = [k for k in (1, 2, 3, 4) if X.values[1] == F.value ** k]    # the code of the page: F * F
    f["Σ F♯ conj(2F F♯)"] = _same(sum(q * sp.conjugate(2 * F0 * q) for q in g1),
                                  sp.conjugate(2 * F0) * sum(sp.Abs(q) ** 2 for q in g1))
    f["Σ F♯ (2F F♯)"] = _same(sum(q * (2 * F0 * q) for q in g1), 2 * F0 * sum(q * q for q in g1))
    # § 5
    x, cm = ns["x"], ns["c"]
    r = cm.results
    f["x"] = (x.value, x.std ** 2, x.bias)
    f["scale"] = r["calculus"].scale
    f["methods"] = tuple(r)
    f["real_cov"] = {k: np.asarray(r[k].real_cov) for k in r}
    f["Im P"] = {k: r[k].pseudo_variance.imag for k in r}
    f["bias difference"] = r["taylor2"].bias - r["calculus"].bias
    code = re.search(r"lambda t: (.+?), \[x\]", "".join(_blocks())).group(1)
    f["func"] = _value(code.replace("1j", "I"), t=sp.Symbol("t", real=True))
    return f


def _raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def _t():
    import sympy as sp

    return sp.Symbol("t", real=True)


def _re_part(f):
    import sympy as sp

    return sp.re(f["func"])


def _im_part(f):
    import sympy as sp

    return sp.im(f["func"])


def _sigma(f, s):
    """(d_U, d_V) of the sigma points of § 5 (k = 1): t± = s·b ± √s·σ, d = (F(t+) − F(t−))/2 (SymPy)."""
    import sympy as sp

    x0, var, b = (sp.nsimplify(q) for q in f["x"])
    t = _t()
    tp, tm = x0 + s * b + sp.sqrt(s * var), x0 + s * b - sp.sqrt(s * var)
    d = (f["func"].subs(t, tp) - f["func"].subs(t, tm)) / 2
    return sp.re(d), sp.im(d)


def _check_s5_point(g, f):
    t = _t()
    s = _value(g["s"])
    return (_same(_value(g["f"], t=t), f["func"]) and _same(_value(g["t0"]), f["x"][0])
            and _same(_value(g["var"]), f["x"][1]) and _same(_value(g["b"]), f["x"][2]) and _same(s, f["scale"]))


def _check_s5_covariance(g, f):
    import sympy as sp

    s = sp.nsimplify(f["scale"])
    dU, dV = _sigma(f, s)
    x0, var, b = (sp.nsimplify(q) for q in f["x"])
    mo = _normal_moments(sp, x0 + s * b, s * var, 3)
    cov_taylor = mo[3] - mo[2] * mo[1]                   # cov(t², t), t normal
    c0, c1, rc = _value(g["c0"]), _value(g["c1"]), f["real_cov"]
    return (_WORDS.get(g["n"]) == len(f["methods"]) - 1 and _same(c0, rc["calculus"][0, 1])
            and _same(c1, rc["sigma_points"][0, 1]) and _same(c1, rc["taylor2"][0, 1]) and _same(c1, dU * dV)
            and _same(c1, cov_taylor) and all(_same(f["Im P"][k], 2 * rc[k][0, 1]) for k in f["methods"]))


def _check_s5_bias(g, f):
    import sympy as sp

    t = _t()
    s = sp.nsimplify(f["scale"])
    H, b, bhb = _value(g["H"]), _value(g["b"]), _value(g["bhb"])
    n = _ORDINALS[g["o"]]                                # H: the derivative of this order of the real part, t^k
    return (n == 2 and _same(t ** _POWERS[g["k"]], sp.re(f["func"])) and _same(H, sp.diff(sp.re(f["func"]), t, n))
            and _same(b, f["x"][2]) and _same(bhb, b * H * b)
            and _same(sp.nsimplify(f["bias difference"].real), sp.Rational(1, 2) * s ** 2 * bhb)
            and f["bias difference"].imag == 0.0)


# (name, pattern in the prose, check(groups, facts)); a pattern without groups is a formula, read whole
_ITEMS = [
    ("F = U + iV", r"a complex number F = U \+ iV computed", lambda g, f: f["F = U + iV"]),
    ("api section", r"\{doc\}`api` \(§ (?P<sec>[^)]+)\)", lambda g, f: g["sec"] in f["api titles"]),
    ("twelve digits", r"to (?P<w>\w+) significant digits",
     lambda g, f: _WORDS.get(g["w"]) is not None and f["rel"] == 10.0 ** -_WORDS[g["w"]]),
    ("the test file", r"the test suite \(`(?P<p>[^`]+)`\)", lambda g, f: g["p"] == f["test file"]),
    ("two unit sources", r"With (?P<n>\w+) (?P<kind>\w+) sources a and b, of biases (?P<ba>\S+) and (?P<bb>[^:\s]+):",
     lambda g, f: (_WORDS.get(g["n"]) == len(f["inputs"]) and g["kind"] == "unit"
                   and all(q.std == 1.0 for q in f["inputs"])
                   and _same(_value(g["ba"]), f["inputs"][0].bias) and _same(_value(g["bb"]), f["inputs"][1].bias))),
    ("the sharps", r"here (?P<sa>[^;(]+?) on a and (?P<sb>[^;(]+?) on b \(",
     lambda g, f: all(_same(_value(g[k]), f["grad"][s]) and _same(_value(g[k]), f["sharp"][s])
                      for k, s in (("sa", "a"), ("sb", "b")))),
    ("its two parts", r"give its (?P<n>\w+) parts; `F\.sharp`, `F\.gamma` and `F\.std` are refused, as ambiguous",
     lambda g, f: _WORDS.get(g["n"]) == 2 and f["two parts refused"]),
    ("G", r"G = Γ\[U\] \+ Γ\[V\] = Σ\|F♯\|² is the mean squared modulus", lambda g, f: f["G = Γ[U] + Γ[V] = Σ|F♯|²"]),
    ("P", r"P = Γ\[U\] − Γ\[V\] \+ 2iΓ\[U, V\] = Σ\(F♯\)² measures",
     lambda g, f: f["P = Γ[U] − Γ[V] + 2iΓ[U, V] = Σ(F♯)²"]),
    ("P = 0", r"P = 0 when U and V have equal variances and no correlation", lambda g, f: f["P = 0"]),
    ("|P| = G", r"\|P\| = G when the error lies on a line of the plane", lambda g, f: f["|P| = G on a line"]),
    ("|P| ≤ G", r"\(\|P\| ≤ G always\)", lambda g, f: f["|P| ≤ G"]),
    ("2 × 2", r"give the (?P<n1>\d+) × (?P<n2>\d+) covariance of the errors of \(U, V\)",
     lambda g, f: (int(g["n1"]), int(g["n2"])) == f["real_cov shape"]),
    ("the holomorphic functions", r"For a holomorphic φ \((?P<names>(?:`\w+`, )+)and the corresponding NumPy ufuncs\)",
     lambda g, f: tuple(re.findall(r"`(\w+)`", g["names"])) == f["holomorphic"]),
    ("G and P of φ(F)", r"the sharp of φ\(F\) is φ′\(F\) times the sharp of F, so that G and P become \|φ′\|² G and "
                        r"φ′² P\.", lambda g, f: f["|φ′|² G and φ′² P"]),
    ("A of φ(F)", r"A\[φ\(F\)\] = φ′\(F\) A\[F\] \+ ½ φ″\(F\) P\[F\]\.", lambda g, f: f["A[φ(F)]"]),
    ("P = 0, no curvature", r"G does not enter it, and an error with P = 0 gives no curvature term\.",
     lambda g, f: f["P = 0, no curvature term"]),
    ("φ′ = φ″ = e^F", r"Here φ′ = φ″ = e\^F,", lambda g, f: f["φ′ = φ″ = e^F"]),
    ("A + P/2", r"A\[F\] \+ ½ P\[F\] = \((?P<A>[^)]+)\) \+ \((?P<hP>[^)]+)\) = (?P<S>[\d.]+ \+ [\d.]+i)\.",
     lambda g, f: (_same(_value(g["A"]), f["A"]) and _same(_value(g["hP"]), f["P/2"])
                   and _same(_value(g["S"]), f["A"] + f["P/2"]) and f["A, P/2 by the library"])),
    ("the cut", r"The logarithm and the square root have a cut on the negative real axis and a singular point at 0\. "
                r"At 0 the logarithm is not defined and the square root is not differentiable; the calculus refuses a "
                r"quantity of nominal value 0 that carries an error", lambda g, f: f["cut"]),
    ("p = 0", r"its pseudo-variance \(mandatory; (?P<p>[\d.]+) means equal variances of U and V without correlation\)",
     lambda g, f: _equal_variances(_value(g["p"]))),
    ("bias at order 2", r"and, at order (?P<o>\d+), its bias\.", lambda g, f: [int(g["o"])] == f["bias orders"]),
    ("z.re and z.im", r"Its (?P<n>\w+) parts are the inputs `(?P<re>[\w.]+)` and `(?P<im>[\w.]+)` of one group of "
                      r"sources", lambda g, f: (_WORDS.get(g["n"]) == 2 and g["re"] == "z.re" and g["im"] == "z.im"
                                                and {g["re"], g["im"]} <= f["names"] and f["z parts"])),
    ("Z²", r"The bias of Z² is 2z A\[Z\] \+ P\[Z\]: the curvature term ½ φ″ P is P itself, since φ″ = (?P<f2>\d+)\.",
     lambda g, f: _same(_value(g["f2"]), f["φ″ of w²"]) and f["Z² bias"]),
    ("no curvature", r"With a pseudo- ?variance (?P<p>[\d.]+), the same function has no curvature term, whatever the "
                     r"hermitian variance", lambda g, f: _same(_value(g["p"]), 0) and f["no curvature, whatever G"]),
    ("N × N", r"give the N × N matrices Γ\(F_i, F̄_j\) = Σ F_i♯ conj\(F_j♯\) and Γ\(F_i, F_j\) = Σ F_i♯ F_j♯ of the "
              r"flattened array, with G and P on their diagonals", lambda g, f: f["N × N matrices"]),
    ("(F²)♯", r"The covariances of F and F(?P<k>[²³]) follow from \(F(?P<k2>[²³])\)♯ = 2F F♯:",
     lambda g, f: (f["powers of X[1]"] == [_POWERS[g["k"]]] == [_POWERS[g["k2"]]] == [2]
                   and f["(F²)♯ = 2F F♯"])),
    ("Σ conj", r"Σ F♯ conj\(2F F♯\) = conj\(2F\) Σ\|F♯\|² and", lambda g, f: f["Σ F♯ conj(2F F♯)"]),
    ("Σ", r"and Σ F♯ \(2F F♯\) = 2F Σ\(F♯\)²\.", lambda g, f: f["Σ F♯ (2F F♯)"]),
    ("256 sources", r"elements have at most (?P<k>\d+) sources together, or their sharps are dense",
     lambda g, f: _vectorised(int(g["k"]))[0] and not _vectorised(int(g["k"]) + 1)[0]),
    ("bit for bit", r"On the vectorised path the values are those of the elements alone, bit for bit",
     lambda g, f: _vectorised(256) == (True, True)),
    ("bias at order 2 only", r"`calculus` returns the same \(the bias at order (?P<o>\d+) only\)",
     lambda g, f: _calculus_bias_orders() == [int(g["o"])]),
    ("the point of § 5", r"For F = (?P<f>[^,]+?) at t = (?P<t0>[\d.]+), with variance (?P<var>[\d.]+) and bias "
                         r"(?P<b>[\d.]+), at the scale s = (?P<s>[\d./]+):", _check_s5_point),
    ("three methods", r"The (?P<n>\w+) methods agree on the imaginary part t, which is linear\.",
     lambda g, f: (_WORDS.get(g["n"]) == len(f["methods"])
                   and len({float(f["real_cov"][k][1, 1]) for k in f["methods"]}) == 1
                   and _im_part(f).diff(_t(), 2) == 0)),
    ("derivative 0", r"its derivative is (?P<d>[\d.]+) at t = (?P<t0>[\d.]+)\)",
     lambda g, f: (_same(_value(g["d"]), _re_part(f).diff(_t()).subs(_t(), _value(g["t0"])))
                   and _same(_value(g["t0"]), f["x"][0]))),
    ("calculus 0", r"the local calculus gives (?P<c>[\d.]+),", lambda g, f: _same(_value(g["c"]),
                                                                                    f["real_cov"]["calculus"][0, 0])),
    ("d² = 0.25", r"the squared half difference d² = (?P<d2>[\d.]+),",
     lambda g, f: (_same(_value(g["d2"]), _sigma(f, _value(str(f["scale"])))[0] ** 2)
                   and _same(_value(g["d2"]), f["real_cov"]["sigma_points"][0, 0]))),
    ("2.25", r"the exact variance (?P<v>[\d.]+) of t² for t normal of mean s·(?P<mu>[\d.]+) and variance "
             r"s·(?P<var>[\d.]+)\.",
     lambda g, f: (_same(_value(g["mu"]), f["x"][2]) and _same(_value(g["var"]), f["x"][1])
                   and _same(_value(g["v"]), _normal_square_variance(_value(g["mu"]) * _value(str(f["scale"])),
                                                                     _value(g["var"]) * _value(str(f["scale"]))))
                   and _same(_value(g["v"]), f["real_cov"]["taylor2"][0, 0]))),
    ("covariance 0.5", r"The covariance of U and V is (?P<c0>[\d.]+) for the calculus and (?P<c1>[\d.]+) for the "
                       r"(?P<n>\w+) other methods, hence the imaginary part of P\.", _check_s5_covariance),
    ("½ s² bᵀHb", r"the term ½ s² bᵀHb = ½ s²·(?P<bhb>\d+) of the input bias b = (?P<b>\d+) \(H = (?P<H>\d+), the "
                  r"(?P<o>\w+) derivative of t(?P<k>[²³])\)", _check_s5_bias),
    # the orders and the exponents of the prose, confronted with the code of the page
    ("the second-order calculus", r"how the (?P<o>\w+)-order calculus extends to the holomorphic functions",
     lambda g, f: _ORDINALS.get(g["o"]) == f["page order"] and f["bias orders"] == [f["page order"]]),
    ("the second-order bias", r"The (?P<o>\w+)-order bias gains a term in P only",
     lambda g, f: [_ORDINALS.get(g["o"])] == f["bias orders"] and f["A[φ(F)]"]),
    ("the second-order Taylor moments", r"and the (?P<o>\w+)-order Taylor moments the exact variance",
     lambda g, f: _ORDINALS.get(g["o"]) is not None and f"taylor{_ORDINALS[g['o']]}" in f["methods"]),
    ("the real part t²", r"They differ on the real part t(?P<k>[²³]), whose variance at a finite scale comes from the "
                         r"curvature alone", lambda g, f: _same(_t() ** _POWERS[g["k"]], _re_part(f))),
]


def _equal_variances(p) -> bool:
    """Whether a complex input of pseudo-variance p has equal variances of U and V and no correlation (the library)."""
    m = ec.Model(order=2)
    try:
        C = m.complex_input(1 + 2j, variance=2.0, pseudo_variance=complex(p)).real_cov()
    except ec.ErrorCalculusError:
        return False
    return C[0, 0] == C[1, 1] and C[0, 1] == 0.0


@functools.lru_cache(maxsize=1)
def _calculus_bias_orders():
    """The orders at which compare_methods(…, complex_output=True) gives the bias of `calculus`."""
    out = []
    for o in (1, 2):
        m = ec.Model(order=o)
        x = m.input(0.5, variance=4.0, **({"bias": 1.0} if o == 2 else {}))
        r = ec.compare_methods(lambda t: t * t + 1j * t, [x], methods=("calculus",), complex_output=True)
        if r.results["calculus"].bias is not None:
            out.append(o)
    return out


def _failures(prose: str, f) -> list:
    """The items that the prose does not satisfy: the pattern not found, or a check that fails."""
    out = []
    for name, pattern, check in _ITEMS:
        found = re.search(pattern, prose)
        try:
            ok = bool(found) and bool(check(found.groupdict(), f))
        except Exception:  # noqa: BLE001 - a number that does not parse is a failure of the item
            ok = False
        if not ok:
            out.append(name)
    return out


@pytest.fixture(scope="module")
def facts(page_run):
    pytest.importorskip("sympy")
    return _facts(page_run[2])


def test_every_number_and_formula_of_the_prose_is_computed_again(facts):
    assert _failures(_prose(PAGE.read_text(encoding="utf-8")), facts) == []


def test_every_number_of_the_prose_lies_in_a_checked_statement():
    """The inventory is complete: every number of the prose (a digit, ½, an exponent ² or ³, a number written as a word,
    an ordinal; not in inline code) lies in the match of an item."""
    prose = _prose(PAGE.read_text(encoding="utf-8"))
    code = [m.span() for m in re.finditer(r"`[^`]*`", prose)]
    covered = [m.span() for _, pattern, _ in _ITEMS for m in [re.search(pattern, prose)] if m]
    numbers = [m for m in _NUMBER.finditer(prose) if not any(a <= m.start() < b for a, b in code)]
    assert len(numbers) >= 50
    for m in numbers:
        assert any(a <= m.start() and m.end() <= b for a, b in covered), (m.group(0), prose[m.start() - 40:m.end() + 40])


def _mutated(token: str) -> str:
    """Another number in place of a number of the page (the first digit changed, ½ to ⅓, ² to ³ and back, a word or
    an ordinal to the next one)."""
    if token == "½":
        return "⅓"
    if token in _POWERS:
        return "³" if token == "²" else "²"
    for table in (_WORDS, _ORDINALS):
        if token in table:
            words = list(table)
            return words[(words.index(token) + 1) % len(words)]
    k = next(i for i, ch in enumerate(token) if ch.isdigit())
    return token[:k] + str((int(token[k]) + 1) % 10) + token[k + 1:]


def test_every_mutation_of_a_number_of_the_prose_is_caught(facts):
    """Each number of the prose, changed alone on a copy of the text, makes an item fail (the page is not touched)."""
    prose = _prose(PAGE.read_text(encoding="utf-8"))
    code = [m.span() for m in re.finditer(r"`[^`]*`", prose)]
    caught = 0
    for m in _NUMBER.finditer(prose):
        if any(a <= m.start() < b for a, b in code):
            continue
        copy = prose[:m.start()] + _mutated(m.group(0)) + prose[m.end():]
        assert _failures(copy, facts), ("a mutation not caught", m.group(0), prose[m.start() - 40:m.end() + 40])
        caught += 1
    assert caught >= 50


@pytest.mark.parametrize("old, new", [
    ("0.5 for the two other methods", "0.7 for the two other methods"),
    ("here 2 + i on a and 1 − i on b", "here 2 − i on a and 1 − i on b"),
    ("here 2 + i on a and 1 − i on b", "here 2 + i on a and 1 + i on b"),
    ("Here φ′ = φ″ = e^F", "Here φ′ = φ″ = e^(2F)"),
    ("(H = 2, the second", "(H = 1, the second"),
    ("|φ′|² G and φ′² P", "|φ′| G and φ′² P"),
    ("= conj(2F) Σ|F♯|²", "= 2F Σ|F♯|²"),
    ("(|P| ≤ G always)", "(|P| ≥ G always)"),
    ("A[F] + ½ φ″(F) P[F]", "A[F] + φ″(F) P[F]"),
    ("the curvature term ½ φ″ P is P itself", "the curvature term ½ φ″ P is 2P itself"),
    ("For a holomorphic φ (`exp`, `log`,", "For a holomorphic φ (`exp`, `log10`,"),
    # the exponents and the orders that the inventory did not see (second review)
    ("covariances of F and F²", "covariances of F and F³"),
    ("follow from (F²)♯", "follow from (F³)♯"),
    ("the real part t²", "the real part t³"),
    ("how the second-order calculus", "how the third-order calculus"),
    ("The second-order bias", "The third-order bias"),
    ("and the second-order Taylor moments", "and the third-order Taylor moments"),
    ("and the second-order Taylor moments", "and the first-order Taylor moments"),
    ("the second derivative of t²", "the third derivative of t²"),
    ("the second derivative of t²", "the second derivative of t³"),
])
def test_the_cases_of_the_review_and_some_formulas_are_caught(facts, old, new):
    """The examples of the review (0.5 → 0.7, the sharps, φ′ = φ″ = e^F, H = 2) and some formulas, mutated on a copy of
    the text."""
    prose = _prose(PAGE.read_text(encoding="utf-8"))
    assert old in prose
    assert _failures(prose.replace(old, new, 1), facts)
