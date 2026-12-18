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
    and the refusals checked, as (source, comment, message of the exception)."""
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
    return printed, refused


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
    _, refused = page_run
    assert len(refused) == 1
    src, comment, message = refused[0]
    assert src.startswith("ec.log(Z0)") and comment == "DomainError: log at 0"
    assert message.startswith("log at 0:") and "not differentiable" in message


def test_every_printed_value_is_the_one_written(page_run):
    """The literal of the comment is the printed number, to twelve significant digits (relative to its modulus)."""
    printed, _ = page_run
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
    printed, _ = page_run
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
    printed, _ = page_run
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
