"""The notebook of day 2 (docs/notebook-day2.md): every code block runs, every printed value is the one written in its
comment, and every printed value is computed again without the library (SymPy from the closed forms, the Gaussian
moments and the finite sums of a discrete law; mpmath for the moments of the maximum of Gaussian variables)."""

import ast
import contextlib
import functools
import io
import math
import re
import warnings
from pathlib import Path

import pytest

import errorcalculus as ec

PAGE = Path(__file__).resolve().parents[1] / "docs" / "notebook-day2.md"
NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$")
REFUSALS = ("NonDifferentiableError",)


def _literal(comment):
    """The number a comment begins with: up to " = ", ": ", ", " or " (" (e.g. "6.25 = 25/4")."""
    return re.split(r" = |: |, | \(", comment, maxsplit=1)[0].strip()


def _blocks():
    return re.findall(r"```python\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S)


def _run_page():
    """Runs the blocks of the page in one namespace, one top-level statement at a time. Returns the printed numbers, in
    the order of the page, as (source, value before printing, printed text, literal of the comment, whole comment), the
    printed words, as (source, printed text, literal of the comment), the refusals, as (source, comment, message), and
    the namespace."""
    ns, printed, words, refused = {}, [], [], []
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
                assert len(node.value.args) == 1 and not node.value.keywords, ("one value per print", src)
                # the argument is evaluated once, and that value is printed (a second evaluation could differ)
                value = eval(compile(ast.Expression(node.value.args[0]), str(PAGE.name), "eval"), ns)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    print(value)
                assert buf.getvalue().count("\n") == 1, ("one line per print", src)
                if isinstance(value, str):
                    words.append((src, buf.getvalue().strip(), comment))
                else:
                    printed.append((src, float(value), buf.getvalue().strip(), _literal(comment), comment))
    return printed, words, refused, ns


@pytest.fixture(scope="module")
def page_run():
    return _run_page()


def test_the_page_is_in_the_table_of_contents():
    index = (PAGE.parent / "index.md").read_text(encoding="utf-8")
    assert "\nnotebook-day2\n" in index


def test_every_print_is_at_the_top_level_of_its_block():
    """Only top-level prints are compared: a print inside a loop, a test or a function would escape the checks."""
    for block in _blocks():
        tree = ast.parse(block)
        top = {id(node.value) for node in tree.body if isinstance(node, ast.Expr)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "print":
                assert id(node) in top, ("print below the top level", ast.unparse(node))


def test_a_refusal_is_the_last_statement_of_its_block():
    for block in _blocks():
        lines = block.splitlines()
        body = ast.parse(block).body
        for k, node in enumerate(body):
            comment = lines[node.lineno - 1].partition("  #")[2].strip().lstrip("#").strip()
            if comment.startswith(REFUSALS):
                assert k == len(body) - 1, ("a refusal before the end of its block", lines[node.lineno - 1])


def test_the_refusal_gives_the_reason_of_its_comment(page_run):
    _, _, refused, _ = page_run
    assert len(refused) == 1
    src, comment, message = refused[0]
    assert comment == "NonDifferentiableError: |x| at 0", (src, comment)
    assert "abs is not twice differentiable at 0.0" in message, message


def test_the_warnings_are_those_written(page_run):
    """The words printed are the names of all the warnings caught in each block, in the order of the page (max of three
    operands at a tie makes two comparisons at a tie); the last block catches none."""
    _, words, _, ns = page_run
    assert [w[1] for w in words] == ["TieWarning", "TieWarning TieWarning", "DegenerateFirstOrderWarning",
                                     "DegenerateFirstOrderWarning"]
    for src, out, lit in words:
        assert out == lit, (src, out, lit)
    assert ns["caught"] == []


def test_every_printed_value_is_the_one_written(page_run):
    printed, _, _, _ = page_run
    for k, (src, value, out, lit, _) in enumerate(printed):
        assert NUMBER.match(out) and NUMBER.match(lit), (src, out, lit)
        # the last digits of an extrapolated limit depend on the platform: its tolerance is that of its oracle
        rel, tol = (0.0, TOLERANCES[k]) if k in TOLERANCES else (1e-12, 0.0)
        assert math.isclose(float(out), float(lit), rel_tol=rel, abs_tol=tol), (src, out, lit)
        assert float(out) == value


# --- oracles, without the library ---------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _exact_values():
    """The exact value of every printed number of the page, in its order (SymPy)."""
    sp = pytest.importorskip("sympy")
    R, th, y, y1, y2 = sp.Rational, sp.Symbol("theta"), sp.Symbol("y"), sp.Symbol("y1"), sp.Symbol("y2")
    out = []

    # 1. The chord f(θ) = 2 cos(θ/2) at θ = 1: Γ = f′², A = ½ f″ (limits, then the rules)
    f = 2 * sp.cos(th / 2)
    G, A = (sp.diff(f, th) ** 2).subs(th, 1), (sp.diff(f, th, 2) / 2).subs(th, 1)
    out += [G, A, 1, G, A, A, R(1, 2)]
    # the asymmetric law: −1/√2 with probability 2/3, √2 with probability 1/3; the exact rate at ε = 1/10
    atoms, probs, eps = [-1 / sp.sqrt(2), sp.sqrt(2)], [R(2, 3), R(1, 3)], R(1, 10)
    rate = sum(p * (f.subs(th, 1 + eps * a) - f.subs(th, 1)) for a, p in zip(atoms, probs)) / eps ** 2
    out += [rate, (rate - A) / eps]
    # transport: ℓ² = 2 + 2 cos θ, its bias −cos θ and its Γ = 4 sin² θ, at θ = 1
    g = f ** 2
    out += [(sp.diff(g, th, 2) / 2).subs(th, 1), 2 * f.subs(th, 1) * A + G, (sp.diff(g, th) ** 2).subs(th, 1)]

    # 2. Three readings under the standard Gaussian law: Γ at 0, E Γ = E|∇F|², Var F
    def gauss_mean(expr, xs):
        e = sp.expand(expr)
        for v in xs:
            e = sp.integrate(e * sp.exp(-v ** 2 / 2) / sp.sqrt(2 * sp.pi), (v, -sp.oo, sp.oo))
        return sp.simplify(e)

    for F, xs in ((2 * y1 + 1, [y1, y2]), (y1 ** 2 + y1 * y2, [y1, y2]), (y ** 3 - R(5, 2) * y, [y])):
        grad2 = sum(sp.diff(F, v) ** 2 for v in xs)
        out += [grad2.subs({v: 0 for v in xs}), gauss_mean(grad2, xs),
                gauss_mean(F ** 2, xs) - gauss_mean(F, xs) ** 2]

    # 3. Ties: one branch keeps the error of its operand, Γ = 1 and A = 0
    out += [1, 0, 1]

    # 4. Critical points: cos φ at 0, σ = 3/10 (second order, then the law); χ² at 0, σ = 1; cos φ₁ + cos φ₂ at 1/2
    s, phi = R(3, 10), sp.Symbol("phi")
    out += [0, (sp.diff(sp.cos(phi), phi, 2) / 2).subs(phi, 0) * s ** 2,
            sp.exp(-s ** 2 / 2) - 1, sp.sqrt((1 + sp.exp(-2 * s ** 2)) / 2 - sp.exp(-s ** 2))]
    out += [0, gauss_mean(y1 ** 2 + y2 ** 2, [y1, y2])]
    out += [0, sp.sqrt(2) * R(1, 10) * sp.sin(R(1, 2))]
    return [sp.sympify(t) for t in out]


# the prints whose value is not exact to twelve digits, with the absolute tolerance of their oracle: three limits that
# the library extrapolates (larger than the error bar of the limit, 3.7e-12, 3.2e-12 and 1.1e-10 when written), and a
# difference of two rates divided by ε = 0.1, printed to nine decimals
TOLERANCES = {0: 1e-10, 1: 1e-10, 5: 1e-9, 8: 6e-10}


def test_the_exact_values_are_those_of_the_text():
    sp = pytest.importorskip("sympy")
    ex = _exact_values()
    R = sp.Rational
    assert sp.simplify(ex[0] - sp.sin(R(1, 2)) ** 2) == 0 and sp.simplify(ex[1] + sp.cos(R(1, 2)) / 4) == 0
    assert sp.simplify(ex[9] + sp.cos(1)) == 0 and sp.simplify(ex[10] + sp.cos(1)) == 0
    assert sp.simplify(ex[11] - 4 * sp.sin(1) ** 2) == 0
    assert ex[12:21] == [4, 4, 4, 0, 6, 3, R(25, 4), R(73, 4), R(25, 4)]
    assert ex[25] == -R(9, 200) and ex[29] == 2


def test_every_printed_value_is_the_exact_value(page_run):
    printed, _, _, ns = page_run
    ex = _exact_values()
    assert len(printed) == len(ex) == 32
    for k, ((src, value, out, lit, _), v) in enumerate(zip(printed, ex)):
        exact = float(v)
        if k in TOLERANCES:
            assert abs(value - exact) <= TOLERANCES[k], (src, value, exact)
            continue
        assert math.isclose(value, exact, rel_tol=1e-12, abs_tol=0.0), (src, value, exact)
        assert math.isclose(float(lit), exact, rel_tol=1e-12, abs_tol=1e-300), (src, lit, exact)
    # "within the error indicator of the limit": each limit is within the indicator that the library reports for it
    indicators = {0: ns["em"].gamma_error, 1: ns["em"].bias_error, 5: ns["em3"].bias_error}
    for k, ind in indicators.items():
        assert abs(printed[k][1] - float(ex[k])) <= ind <= TOLERANCES[k], (k, printed[k][1], ind)


def test_the_comments_are_the_approved_ones_and_their_equalities_hold(page_run):
    """The comment of every printed number is, whole, the printed number followed by an approved text; every member of
    an equality written there is given here by its value, and each must equal the oracle of that print."""
    sp = pytest.importorskip("sympy")
    R = sp.Rational
    sig = R(3, 10)
    within = ", = {} within the error indicator of the limit"
    tails = {0: (within.format("sin²(1/2)"), [sp.sin(R(1, 2)) ** 2]),
             1: (within.format("−¼ cos(1/2)"), [-sp.cos(R(1, 2)) / 4]),
             2: (", the rate approaches its limit as s", []),
             3: (" = sin²(1/2)", [sp.sin(R(1, 2)) ** 2]), 4: (" = −¼ cos(1/2)", [-sp.cos(R(1, 2)) / 4]),
             5: (within.format("−¼ cos(1/2)"), [-sp.cos(R(1, 2)) / 4]),
             6: (", the rate approaches its limit as √s", []),
             7: (", the exact E[Δℓ]/ε² at ε = 0.1", []), 8: (", (E[Δℓ]/ε² − A[ℓ])/ε at ε = 0.1", []),
             9: (" = −cos 1", [-sp.cos(1)]), 10: (", g′(ℓ) A[ℓ] + ½ g″(ℓ) Γ[ℓ]", []),
             11: (" = 4 sin² 1", [4 * sp.sin(1) ** 2]), 12: ("", []), 13: (" = 4", [4]), 14: (" = 4", [4]),
             15: ("", []), 16: (" = 6", [6]), 17: (" = 3", [3]), 18: (" = 25/4", [R(25, 4)]),
             19: (" = 73/4", [R(73, 4)]), 20: (" = 25/4", [R(25, 4)]), 21: ("", []), 22: ("", []), 23: ("", []),
             24: ("", []), 25: (" = −σ²/2", [-sig ** 2 / 2]), 26: (" = e^{−σ²/2} − 1", [sp.exp(-sig ** 2 / 2) - 1]),
             27: (", √(½(1 + e^{−2σ²}) − e^{−σ²})", [sp.sqrt((1 + sp.exp(-2 * sig ** 2)) / 2 - sp.exp(-sig ** 2))]),
             28: ("", []), 29: (" = 2σ², the exact mean of T", [2]), 30: ("", []),
             31: (", = √2 σ sin(1/2)", [sp.sqrt(2) * R(1, 10) * sp.sin(R(1, 2))])}
    printed, _, _, _ = page_run
    ex = _exact_values()
    assert sorted(tails) == list(range(len(printed)))
    for k, (tail, values) in tails.items():
        lit, comment = printed[k][3], printed[k][4]
        assert comment == lit + tail, (k, comment, lit + tail)
        for v in values:
            assert sp.simplify(v - ex[k]) == 0, (k, tail, v)


def test_the_moments_of_the_maximum_at_a_tie():
    """The true error of the maximum at a tie, stated in the text: E max(Y₁, Y₂) = 1/√π, E max(Y₁, Y₂)² = 1,
    E max(Y₁, Y₂, Y₃)² = 1 + √3/(2π), for independent standard Gaussian variables (mpmath, from the density
    k φ Φ^(k−1) of the maximum of k of them); and the third-order term of the bounded asymmetric error."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    phi = lambda x: mp.exp(-x ** 2 / 2) / mp.sqrt(2 * mp.pi)                          # noqa: E731
    Phi = lambda x: mp.ncdf(x)                                                         # noqa: E731
    moment = lambda k, p: mp.quad(lambda x: x ** p * k * phi(x) * Phi(x) ** (k - 1), [-mp.inf, 0, mp.inf])  # noqa: E731
    assert abs(moment(2, 1) - 1 / mp.sqrt(mp.pi)) < mp.mpf(10) ** -25
    assert abs(moment(2, 2) - 1) < mp.mpf(10) ** -25
    assert abs(moment(3, 2) - (1 + mp.sqrt(3) / (2 * mp.pi))) < mp.mpf(10) ** -25
    assert abs(1 / mp.sqrt(mp.pi) - mp.mpf("0.564")) < 5e-4 and abs(moment(3, 2) - mp.mpf("1.276")) < 5e-4
    assert round(float(moment(3, 2) - 1) * 100) == 28                                  # above the branch, Γ = 1
    assert abs(moment(2, 2) - moment(2, 1) ** 2 - (1 - 1 / mp.pi)) < mp.mpf(10) ** -25   # the variance of the maximum
    third = mp.sin(mp.mpf(1) / 2) / (24 * mp.sqrt(2))                                  # ⅙ E[Y³] f‴(1)
    assert mp.nstr(third, 5) == "0.014125"
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    for statement in ("= ε/√π ≈ 0.564 ε", "1 + √3/(2π) ≈ 1.276", "= sin(1/2)/(24√2) = 0.014125…",
                      "close to the exact −0.0440", "0.0609", "the exact one, 0.0680",
                      "about 28 % larger than the value of the branch", "It is not the variance of the error, ε²(1 − 1/π)",
                      "at 0, −ε²Y²/2, with a remainder of order ε⁴", "it is still 5 % above",
                      "within 0.4 % of the exact one"):
        assert statement in text, statement


def test_the_figures_of_the_prose():
    """The other figures of the prose, recomputed: the gap of the rate at ε = 0.1 to its limit (5 %), the exact standard
    deviation of cos φ₁ + cos φ₂ (0.0680) and the relative gap of the first order to it (below 0.4 %)."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    sp = pytest.importorskip("sympy")
    ex = _exact_values()
    third = sp.sin(sp.Rational(1, 2)) / (24 * sp.sqrt(2))
    assert round(float(ex[8] / third - 1) * 100) == 5
    s = mp.mpf("0.1")
    # Var cos φ for φ ~ N(1/2, s²): E cos² − (E cos)², with E cos(φ) = e^{−s²/2} cos(1/2), E cos 2φ = e^{−2s²} cos 1
    var1 = (1 + mp.exp(-2 * s ** 2) * mp.cos(1)) / 2 - (mp.exp(-s ** 2 / 2) * mp.cos(mp.mpf(1) / 2)) ** 2
    exact_std = mp.sqrt(2 * var1)
    assert abs(exact_std - mp.mpf("0.0680")) < 5e-5
    assert 0 < 1 - float(ex[31]) / float(exact_std) < 0.004
    # χ²: T = Y₁² + Y₂² with σ = 1 is exponential of mean 2; its standard deviation is 2 as well
    y1, y2 = sp.symbols("y1 y2")
    gm = lambda e: sp.integrate(sp.integrate(sp.expand(e) * sp.exp(-(y1 ** 2 + y2 ** 2) / 2) / (2 * sp.pi),  # noqa: E731
                                             (y1, -sp.oo, sp.oo)), (y2, -sp.oo, sp.oo))
    T = y1 ** 2 + y2 ** 2
    assert gm(T) == 2 and sp.sqrt(gm(T ** 2) - gm(T) ** 2) == 2


def test_the_statements_of_the_text():
    """Targeted guards on the prose, not a validation of it: statements it must make, formulas with their delimiters,
    and statements it must not make (they were wrong, misleading or ambiguous when written). A sentence added elsewhere
    is not seen: a change of the prose is read again."""
    text = " ".join(PAGE.read_text(encoding="utf-8").split())
    for wrong in ("true in the first chaos and only there", "exactly for the distribution of Y", "in the second Wiener chaos (F",
                  "When the error is not symmetric, the term in ε³ is there", "is the whole error",
                  "A point that is not critical gives no warning", "Two printed values are limits",
                  "error bar", "wrong by 28 %", "and the two have the same distribution",
                  "the operations that cannot choose a branch"):
        assert wrong not in text, wrong
    for right in ("E[Δℓ²] = ε² f′(θ)² + O(ε³) and E[Δℓ] = ½ ε² f″(θ) + ⅙ ε³ E[Y³] f‴(θ) + O(ε⁴)",
                  "Γ[ℓ] = f′(θ)² = sin²(θ/2) and A[ℓ] = ½ f″(θ) = −¼ cos(θ/2)",
                  "it is centred, of variance 1, and E[Y³] = 1/√2", "with f‴(θ) = ¼ sin(θ/2)",
                  "A[g(ℓ)] = g′(ℓ) A[ℓ] + ½ g″(ℓ) Γ[ℓ]", "ℓ² = 4 cos²(θ/2) = 2 + 2 cos θ",
                  "E Γ[F] = 2ℰ[F]", "Var F ≤ E Γ[F], holds in the three cases, with equality for F affine only",
                  "E Γ[F] = k Var F", "max² + min² = Y₁² + Y₂²",
                  "T follows the exponential distribution of mean 2σ², whose standard deviation is 2σ² as well",
                  "When Y is symmetric, E[Y³] = 0 and both remainders are O(ε⁴)",
                  "Γ vanishes at the mean point while E Γ = 2 Var",
                  "When E[Y³] f‴(θ) is not zero, the term in ε³ is there",
                  "Three printed values are limits", "an estimate, not a certified bound",
                  "max² and min² have the same distribution, by symmetry",
                  "This bound is a criterion, not a certificate", "Far from a critical point at this scale",
                  "while the error ε²Y₁Y₂ has the variance ε⁴",
                  "for every affine F, that is, for every F whose centred part F − E[F] lies in the first chaos",
                  "It bounds the term of Taylor's formula that the first order leaves out, not the error itself",
                  "the bound is σ²/√2 = 0.0636, above the exact standard deviation 0.0609"):
        assert right in text, right


def test_the_silence_at_a_saddle_and_the_bound_of_the_cosine():
    """Two statements of the prose that print nothing: xy at (0, 0) is silent with 0 ± 0 and the bias 0, while
    Var(ε²Y₁Y₂) = ε⁴; and, for the cosine at a critical point, the bound σ²/√2 exceeds the exact standard deviation."""
    sp = pytest.importorskip("sympy")
    y1, y2 = sp.symbols("y1 y2")
    gm = lambda e: sp.integrate(sp.integrate(sp.expand(e) * sp.exp(-(y1 ** 2 + y2 ** 2) / 2) / (2 * sp.pi),  # noqa: E731
                                             (y1, -sp.oo, sp.oo)), (y2, -sp.oo, sp.oo))
    assert gm(y1 * y2) == 0 and gm((y1 * y2) ** 2) == 1                       # Var(ε²Y₁Y₂) = ε⁴
    eps = 0.1
    m = ec.Model(order=2)
    x = m.input(0.0, std=eps, name="x")
    y = m.input(0.0, std=eps, name="y")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = (x * y).summary()
    assert caught == [] and s.std == 0.0 and s.corrected_value == 0.0
    sigma = sp.Rational(3, 10)
    bound = sigma ** 2 / sp.sqrt(2)
    exact = sp.sqrt((1 + sp.exp(-2 * sigma ** 2)) / 2 - sp.exp(-sigma ** 2))
    assert round(float(bound), 4) == 0.0636 and round(float(exact), 4) == 0.0609 and bound > exact
