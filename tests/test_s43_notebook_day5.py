"""The notebook of day 5 (docs/notebook-day5.md): every code block runs, every printed value is the one written in its
comment, and every printed value is computed again without the library (SymPy: the Euler recursion on symbols, Gaussian
and exponential moments, the closed forms of the Mehler semigroup, the generator of the exponential durations)."""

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

PAGE = Path(__file__).resolve().parents[1] / "docs" / "notebook-day5.md"
NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$")
REFUSALS = ("BoundaryError",)


def _literal(comment):
    """The number a comment begins with: up to " = ", ": ", ", " or " (" (e.g. "0.0325 = 13/400")."""
    return re.split(r" = |: |, | \(", comment, maxsplit=1)[0].strip()


def _blocks():
    return re.findall(r"```python\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S)


def _text():
    return " ".join(PAGE.read_text(encoding="utf-8").split())


def _run_page():
    """Runs the blocks of the page in one namespace, one top-level statement at a time. Returns the printed numbers, in
    the order of the page, as (source, value before printing, printed text, literal of the comment, whole comment), the
    printed words, as (source, printed text, whole comment), the refusals, as (source, comment, message), the warnings,
    and the namespace."""
    ns, printed, words, refused = {}, [], [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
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
    return printed, words, refused, caught, ns


@pytest.fixture(scope="module")
def page_run():
    return _run_page()


def test_the_page_is_in_the_table_of_contents():
    index = (PAGE.parent / "index.md").read_text(encoding="utf-8")
    assert "\nnotebook-day5\n" in index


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
    _, _, refused, _, _ = page_run
    assert len(refused) == 1
    src, comment, message = refused[0]
    assert comment == "BoundaryError: f′ jumps by 2 at 0", (src, comment)
    assert "f′ jumps by 2 at the declared kink 0.0" in message, message


def test_no_block_warns(page_run):
    """The page shows no warning: a reader who runs it must see none from the library."""
    caught = page_run[3]
    assert [str(w.message) for w in caught if issubclass(w.category, ec.ErrorCalculusWarning)] == []


def test_the_words_printed(page_run):
    words = page_run[1]
    assert [(out, comment) for _, out, comment in words] == [("True", "True")]


# --- oracles, without the library ---------------------------------------------------------------------------------------
def _gauss(sp, expr, xs):
    """E[expr] for independent standard Gaussian variables xs, expr a polynomial (the moments (n − 1)!!)."""
    poly = sp.Poly(sp.expand(expr), *xs)
    moment = lambda n: 0 if n % 2 else sp.factorial2(n - 1)                            # noqa: E731
    return sp.simplify(sum(c * sp.prod([moment(n) for n in powers]) for powers, c in poly.terms()))


def _euler(sp, xi):
    """The recursion of the scheme, on exact numbers or symbols."""
    h, x = sp.Rational(1, len(xi)), sp.Integer(1)
    for z in xi:
        x = sp.expand(x * (1 - h / 2) + sp.sqrt(h) * z)
    return x


def _durations(sp, F, t1, t2):
    """Γ[F] and ℒF for two independent durations of density e^{−t}, Γ[Tᵢ] = (cᵢ Tᵢ)², the drift (p c)′/(2p)."""
    G = L = 0
    for t, c in ((t1, sp.Rational(1, 10)), (t2, sp.Rational(1, 5))):
        p, g = sp.exp(-t), c ** 2 * t ** 2
        G += g * sp.diff(F, t) ** 2
        L += sp.diff(p * g, t) / (2 * p) * sp.diff(F, t) + g * sp.diff(F, t, 2) / 2
    return sp.simplify(G), sp.simplify(L)


@functools.lru_cache(maxsize=1)
def _exact_values():
    """The exact value of every printed number of the page, in its order (SymPy)."""
    sp = pytest.importorskip("sympy")
    R = sp.Rational
    out = []

    # 1. the four draws; Γ[F] = Σ (∂F)², A[F] = Σ aₖ ∂ₖF + ½ Σ ∂ₖₖF with aₖ = 0 or −ξₖ/2
    xi = sp.symbols("xi1:5")
    at = dict(zip(xi, (R(1, 2), R(-1), R(1, 4), R(3, 4))))
    X = _euler(sp, xi)
    gamma = lambda F: sum(sp.diff(F, z) ** 2 for z in xi).subs(at)                                # noqa: E731
    bias = lambda F, a: sum(a * z * sp.diff(F, z) + sp.diff(F, z, 2) / 2 for z in xi).subs(at)   # noqa: E731
    half = -R(1, 2)
    out += [gamma(X ** 2), gamma(X ** 2), bias(X ** 2, 0), bias(X ** 2, half)]
    out += [X.subs(at), gamma(X), gamma(X ** 2), gamma(X ** 2), bias(X ** 2, 0), bias(X, half), bias(X ** 2, half)]
    q = 1 - R(1, 200)
    out += [sum(R(1, 100) * q ** (2 * (100 - k)) for k in range(1, 101))]

    # 2. E[(Δx²)²]/ε² at ε = 1/5 and in the limit; the averaged biases against x²
    x, g, eps = sp.symbols("x g epsilon", positive=True)
    rates = _second_moment_rates(sp)
    out += [r.subs(eps, R(1, 5)) for r in rates] + [sp.limit(r, eps, 0) for r in rates]
    out += [_gauss(sp, sp.diff(x ** 2, x, 2) / 2 * x ** 2, [x]),
            _gauss(sp, (sp.diff(x ** 2, x, 2) - x * sp.diff(x ** 2, x)) / 2 * x ** 2, [x]),
            -_gauss(sp, sp.diff(x ** 2, x) ** 2, [x]) / 2]

    # 3. the gauges of the coupling, and 400 couplings at ε² = 1/400
    r = 1 - R(1, 25) / 2
    out += [r, -2 * sp.log(r), 400, 2 * (1 - (1 - R(1, 800)) ** 400)]

    # 4. finite forms: for x², ⟨f − P f, f⟩ = 2(1 − r²); for sin, e^{−1}(sinh 1 − sinh r); for the indicator, arccos(r)/(2π)
    out += [rates[2].subs(eps, R(1, 5)) * R(1, 25)]
    form2 = lambda tau: 2 * (1 - sp.exp(-tau)) / tau                                   # noqa: E731
    out += [form2(R(1, 2)), form2(R(1, 10)), _gauss(sp, sp.diff(x ** 2, x) ** 2, [x]) / 2]
    jump = lambda tau: sp.acos(sp.exp(-tau / 2)) / (2 * sp.pi * tau)                   # noqa: E731
    out += [jump(R(1, 2)), jump(R(1, 100))]
    r = sp.exp(-R(1, 4))
    out += [2 * sp.exp(-1) * (sp.sinh(1) - sp.sinh(r)), 2 * (1 - r), (1 + sp.exp(-2)) / 4, R(1, 2)]
    out += [R(1, 2), -R(1, 2)]                                       # |x|: ½ E[1], and ½(0 − 1·1) at x = 1

    # 5. the image of the four draws: N(m, v) with Γ = v, drift −(y − m)/2, energy ½ v E[(2Y)²]
    m, v = X.subs({z: 0 for z in xi}), gamma(X)
    out += [v, -(X.subs(at) - m) / 2, 2 * v * (v + m ** 2)]
    t1, t2 = sp.symbols("t1 t2", positive=True)
    G, L = _durations(sp, t1 / (t1 + t2), t1, t2)
    out += [e.subs({t1: a, t2: b}) for e in (G, L) for a, b in ((R(3, 2), R(1, 2)), (3, 1))]
    u, w = sp.Symbol("u"), R(1, 20)
    c = w * u ** 2 * (1 - u) ** 2
    out += [c.subs(u, R(3, 4)), (sp.diff(c, u) / 2).subs(u, R(3, 4)), sp.integrate(c, (u, 0, 1)) / 2,
            sp.integrate(c, (u, 0, 1)) / 2]
    G, _ = _durations(sp, t1 + t2, t1, t2)
    out += [G.subs({t1: R(3, 2), t2: R(1, 2)}), sp.integrate(sp.expand(G.subs({t1: 2 * u, t2: 2 * (1 - u)})), (u, 0, 1))]
    return [sp.sympify(t) for t in out]


@functools.lru_cache(maxsize=1)
def _second_moment_rates(sp):
    """E[(Δx²)²]/ε² under N(0, 1): additive Gaussian, additive centred exponential, Mehler coupling."""
    x, g, eps = sp.symbols("x g epsilon", positive=True)
    delta = sp.expand(((x + eps * g) ** 2 - x ** 2) ** 2)
    gauss = _gauss(sp, delta, [x, g])
    of_x = sp.Poly(delta, x)
    inner = sum(c * _gauss(sp, x ** n, [x]) for (n,), c in of_x.terms())              # the mean over X
    expo = sp.integrate(sp.expand(inner) * sp.exp(-(g + 1)), (g, -1, sp.oo))
    r = 1 - eps ** 2 / 2
    s = sp.Symbol("s")                                                                 # s stands for √(1 − r²)
    moved = _gauss(sp, sp.expand(((r * x + s * g) ** 2 - x ** 2) ** 2), [x, g])
    mehler = moved.subs(s, sp.sqrt(1 - r ** 2))
    return tuple(sp.expand(sp.simplify(e / eps ** 2)) for e in (gauss, expo, mehler))


# the prints whose value is not exact to twelve digits, with the absolute tolerance of their oracle: the limits that the
# library extrapolates (their indicators when written: 2.7e-12, 1.1e-9, 4.9e-12, 5.1e-12; 2.5e-13 to 6.7e-13 for the
# energies; 4.1e-11, 4.1e-11 and 2.5e-13 for the biases), and the energy of the ratio (quadrature, indicator 2.3e-12)
TOLERANCES = {0: 1e-9, 1: 2e-8, 2: 1e-9, 3: 1e-9, 15: 1e-10, 16: 1e-10, 17: 1e-10, 18: 1e-9, 19: 1e-9, 20: 1e-10,
              47: 1e-10}


def test_every_printed_value_is_the_one_written(page_run):
    printed = page_run[0]
    for k, (src, value, out, lit, _) in enumerate(printed):
        assert NUMBER.match(out) and NUMBER.match(lit), (src, out, lit)
        # the last digits of an extrapolated limit depend on the platform: its tolerance is that of its oracle
        rel, tol = (0.0, TOLERANCES[k]) if k in TOLERANCES else (1e-12, 0.0)
        assert math.isclose(float(out), float(lit), rel_tol=rel, abs_tol=tol), (src, out, lit)
        assert float(out) == value


def test_every_printed_value_is_the_exact_value(page_run):
    printed, _, _, _, ns = page_run
    ex = _exact_values()
    assert len(printed) == len(ex) == 50
    for k, ((src, value, out, lit, _), v) in enumerate(zip(printed, ex)):
        exact = float(v.evalf(30))
        if k in TOLERANCES:
            assert abs(value - exact) <= TOLERANCES[k] and abs(float(lit) - exact) <= 1e-10, (src, value, exact)
            continue
        assert math.isclose(value, exact, rel_tol=1e-12, abs_tol=0.0), (src, value, exact)
        assert math.isclose(float(lit), exact, rel_tol=1e-12, abs_tol=0.0), (src, lit, exact)
    # "within the error indicator of the limit": each limit is within the indicator that the library reports for it (twice
    # that of the energy for twice the energy; the rounding of the product by 2 is far below)
    indicators = {0: ns["add"].gamma_error, 1: ns["meh"].gamma_error, 2: ns["add"].bias_error, 3: ns["meh"].bias_error,
                  15: 2 * ns["gauss"].errors["energy"], 16: 2 * ns["expo"].errors["energy"],
                  17: 2 * ns["mehler"].errors["energy"], 18: ns["gauss"].errors["theoretical"],
                  19: ns["mehler"].errors["theoretical"], 20: ns["gauss"].errors["symmetric"],
                  47: ns["D"].energy(ns["ratio"]).error}
    assert sorted(indicators) == sorted(TOLERANCES)
    for k, ind in indicators.items():
        assert abs(printed[k][1] - float(ex[k].evalf(30))) <= ind <= TOLERANCES[k], (k, printed[k][1], ind)


def test_the_comments_are_the_approved_ones_and_their_equalities_hold(page_run):
    """The comment of every printed number is, whole, the printed number followed by an approved text; every member of
    an equality written there is given here by its value, and each must equal the oracle of that print."""
    sp = pytest.importorskip("sympy")
    R = sp.Rational
    limit = (", within the error indicator of the limit", [])
    e2, X, m, v = R(1, 25), R(3503, 4096), R(2401, 4096), R(734161, 1048576)
    r, half = sp.exp(-R(1, 4)), R(1, 2)
    v100 = (1 - (1 - R(1, 200)) ** 200) / (1 - R(1, 400))
    tails = {0: limit, 1: limit, 2: limit, 3: limit, 4: ("", [X]),
             5: (" = 734161/1048576, this is v₄", [v, (1 - R(7, 8) ** 8) / (1 - R(1, 16))]),
             6: (", 4 X₄² v₄", [4 * X ** 2 * v]), 7: (", 4 X₄² v₄", [4 * X ** 2 * v]), 8: (", v₄", [v]),
             9: (", −(X₄ − m₄)/2", [-(X - m) / 2]), 10: (", v₄ − X₄ (X₄ − m₄)", [v - X * (X - m)]),
             11: (", v₁₀₀", [v100]), 12: (", = 4 + 3ε² at ε = 0.2", [4 + 3 * e2]),
             13: (", = 4 + 9ε² at ε = 0.2", [4 + 9 * e2]), 14: (", = 4 − ε² at ε = 0.2", [4 - e2]),
             15: limit, 16: limit, 17: limit, 18: limit, 19: limit, 20: limit, 21: ("", []),
             22: (", −2 log 0.98", [-2 * sp.log(R(98, 100))]), 23: ("", []),
             24: (", 2(1 − 0.99875⁴⁰⁰)", [2 * (1 - R(99875, 100000) ** 400)]),
             25: (" = 4ε² − ε⁴ at ε = 0.2", [4 * e2 - e2 ** 2]),
             26: (", 2(1 − e^{−τ})/τ at τ = 0.5", [4 * (1 - sp.exp(-half))]),
             27: (", 2(1 − e^{−τ})/τ at τ = 0.1", [20 * (1 - sp.exp(-R(1, 10)))]), 28: ("", []), 29: ("", []),
             30: ("", []), 31: (", (sinh 1 − sinh r)/(eτ) at τ = 0.5", [2 * (sp.sinh(1) - sp.sinh(r)) / sp.E]),
             32: (", (1 − r)/τ at τ = 0.5", [2 * (1 - r)]), 33: (" = (1 + e^{−2})/4", [(1 + sp.exp(-2)) / 4]),
             34: ("", []), 35: ("", []), 36: ("", []), 37: (" = 734161/1048576, as X.gamma", [v]),
             38: (", as Y.bias", [-(X - m) / 2]), 39: (", 2 v₄ (v₄ + m₄²)", [2 * v * (v + m ** 2)]),
             40: (" = 9/5120", [R(9, 5120)]), 41: (" = 9/5120", [R(9, 5120)]), 42: (" = −3/640", [-R(3, 640)]),
             43: (" = −27/6400", [-R(27, 6400)]), 44: (" = 9/5120", [R(9, 5120)]), 45: (" = −3/640", [-R(3, 640)]),
             46: (" = 1/1200", [R(1, 1200)]), 47: (", 1/1200 by a quadrature on the half-lines", [R(1, 1200)]),
             48: (" = 13/400", [R(13, 400)]), 49: (" = 1/15, the image at s = 2", [R(1, 15)])}
    printed = page_run[0]
    ex = _exact_values()
    assert sorted(tails) == list(range(len(printed)))
    for k, (tail, values) in tails.items():
        lit, comment = printed[k][3], printed[k][4]
        assert comment == lit + tail, (k, comment, lit + tail)
        for val in values:
            assert abs(sp.N(val - ex[k], 30)) < sp.Float("1e-25"), (k, tail, val)


def test_the_scheme_of_the_text():
    """X_N = m_N + Σ bₖ ξₖ with m_N = q^N, bₖ = √h q^{N−k}, v_N = (1 − q^{2N})/(1 − h/4); the limit 1 − e^{−1}."""
    sp = pytest.importorskip("sympy")
    for n in (1, 2, 4):
        xi = sp.symbols("xi1:%d" % (n + 1))
        h = sp.Rational(1, n)
        q = 1 - h / 2
        assert sp.expand(_euler(sp, xi) - q ** n - sum(sp.sqrt(h) * q ** (n - k) * xi[k - 1] for k in range(1, n + 1))) == 0
        assert sp.simplify(sum(h * q ** (2 * (n - k)) for k in range(1, n + 1)) - (1 - q ** (2 * n)) / (1 - h / 4)) == 0
    N = sp.Symbol("N", positive=True)
    assert sp.limit((1 - (1 - 1 / (2 * N)) ** (2 * N)) / (1 - 1 / (4 * N)), N, sp.oo) == 1 - sp.exp(-1)
    assert int(10 ** 4 * (1 - math.exp(-1))) == 6321
    assert "1 − e^{−1} = 0.6321…" in _text()


def test_the_rates_at_a_finite_gauge():
    sp = pytest.importorskip("sympy")
    eps = sp.Symbol("epsilon", positive=True)
    gauss, expo, mehler = _second_moment_rates(sp)
    assert sp.expand(gauss - (4 + 3 * eps ** 2)) == 0
    assert sp.expand(expo - (4 + 9 * eps ** 2)) == 0
    assert sp.expand(mehler - (4 - eps ** 2)) == 0
    text = _text()
    assert "is 4 + 3ε² for the additive Gaussian error, 4 + 9ε² for an additive error εG" in text
    assert "and 4 − ε² for the Mehler coupling" in text


def test_the_statements_on_the_coupling():
    """The coupling is the only choice α, β ≥ 0; its conditional mean −ε²x/2; the additive errors add up to a mean square
    distance 1 and a variance 2 after 400 steps; integration by parts, ½E[φ′χ′] = −E[(Lφ)χ], on polynomials."""
    sp = pytest.importorskip("sympy")
    x, al, be, eps = sp.symbols("x alpha beta epsilon", nonnegative=True)
    # E[(X̃ − X)²] = (α − 1)² + β²; with α² + β² = 1 it is 2(1 − α)
    assert sp.expand(((al - 1) ** 2 + be ** 2).subs(be, sp.sqrt(1 - al ** 2)) - 2 * (1 - al)) == 0
    assert sp.solve(sp.Eq(2 * (1 - al), eps ** 2), al) == [1 - eps ** 2 / 2]
    assert 400 * sp.Rational(25, 10000) == 1
    for phi in (x ** 2, x ** 3 + x, x ** 4):
        for chi in (x ** 2, x + x ** 3):
            gen = (sp.diff(phi, x, 2) - x * sp.diff(phi, x)) / 2
            assert _gauss(sp, sp.diff(phi, x) * sp.diff(chi, x), [x]) / 2 + _gauss(sp, gen * chi, [x]) == 0
    assert "Lφ = ½(φ″ − xφ′)" in _text()


def test_the_finite_forms_of_the_text():
    """P_τ h_q = r^q h_q for q ≤ 4; x² = 1 + √2 h₂; the finite form of sin from E sin² and E[sin X sin X̃]; the probability
    arccos(r)/π of opposite signs, and the equivalents 1/(2π√τ) and ε/π."""
    sp = pytest.importorskip("sympy")
    mp = pytest.importorskip("mpmath")
    x, g, tau = sp.symbols("x g tau", positive=True)
    r, s = sp.symbols("r s", positive=True)
    for q in range(5):
        # the probabilists' Hermite polynomial He_q, and its mean under r x + s g with s² = 1 − r²
        he = sp.expand(2 ** (-sp.Rational(q, 2)) * sp.hermite(q, x / sp.sqrt(2)))
        moved = sp.Poly(sp.expand(he.subs(x, r * x + s * g)), g)
        mean = sum(c * (0 if n % 2 else sp.factorial2(n - 1)) for (n,), c in moved.terms())
        assert sp.simplify(sp.expand(sp.expand(mean).subs(s, sp.sqrt(1 - r ** 2)) - r ** q * he)) == 0, q
    assert sp.expand(1 + sp.sqrt(2) * (x ** 2 - 1) / sp.sqrt(2) - x ** 2) == 0
    # the mean of sin X sin X̃ is ½(E cos(X − X̃) − E cos(X + X̃)), of variances 2(1 − r) and 2(1 + r)
    rr = sp.Rational(3, 4)
    product = (sp.exp(-(1 - rr)) - sp.exp(-(1 + rr))) / 2
    assert abs(sp.N(product - sp.exp(-1) * sp.sinh(rr), 30)) < sp.Float("1e-28")
    assert abs(sp.N((1 - sp.exp(-2)) / 2 - sp.exp(-1) * sp.sinh(1), 30)) < sp.Float("1e-28")
    # P(X > 0, X̃ < 0) twice, by a quadrature of the Gaussian density
    mp.mp.dps = 20
    r0 = mp.mpf("0.98")
    ratio = r0 / mp.sqrt(1 - r0 ** 2)
    opposite = 2 * mp.quad(lambda t: mp.npdf(t) * mp.ncdf(-ratio * t), [0, 0.2, 0.5, 1, 2, 5, 12])
    assert abs(opposite - mp.acos(r0) / mp.pi) < mp.mpf(10) ** -14
    assert sp.limit(sp.acos(sp.exp(-tau / 2)) / (2 * sp.pi * tau) * 2 * sp.pi * sp.sqrt(tau), tau, 0, "+") == 1
    assert sp.limit(sp.acos(1 - tau ** 2 / 2) / tau, tau, 0, "+") == 1
    text = _text()
    for right in ("ℰ_τ[f] = arccos(e^{−τ/2})/(2πτ), of the order of 1/(2π√τ)", "arccos(r)/π, equivalent to ε/π when ε → 0"):
        assert right in text, right


def test_the_absolute_value_is_not_in_the_domain_of_the_generator():
    """Its Hermite coefficients: E[|X| h_{2k}]² behaves as k^{−5/2}, so that Σ q a_q² = E[1] = 1 and Σ q² a_q² diverges."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    # E[|X| He_{2k}] = √(2/π) (−1)^{k+1} (2k)!/(2^k k! (2k − 1)), here squared and divided by (2k)!
    a2 = lambda k: 2 / mp.pi * mp.factorial(2 * k) / (4 ** k * mp.factorial(k) ** 2 * (2 * k - 1) ** 2)   # noqa: E731
    for k in (0, 1, 2, 3):
        he = lambda t, n=2 * k: 2 ** (-mp.mpf(n) / 2) * mp.hermite(n, t / mp.sqrt(2))                  # noqa: E731
        c = 2 * mp.quad(lambda t: t * he(t) * mp.npdf(t), [0, 2, 5, 14])
        assert abs(c ** 2 / mp.factorial(2 * k) - a2(k)) < mp.mpf(10) ** -20, k
    # Σ q a_q² = 1: what the first K terms leave out is the tail of the equivalent, 2/(π^{3/2} √K)
    K = 1000
    left = 1 - mp.fsum(2 * k * a2(k) for k in range(1, K + 1))
    assert 0 < left and abs(left * mp.pi ** 1.5 * mp.sqrt(K) / 2 - 1) < 1e-2
    ratios = [a2(k) * mp.mpf(k) ** 2.5 for k in (1000, 2000)]
    assert abs(ratios[1] / ratios[0] - 1) < 1e-3                         # q² a_q² is of order q^{−1/2}: the sum diverges


def test_the_image_of_the_durations():
    """R = T₁/(T₁ + T₂) is uniform and independent of the sum; Γ[R] depends on R alone; the mean of its bias given R, and
    that of Γ[T₁ + T₂] given the sum."""
    sp = pytest.importorskip("sympy")
    t1, t2, s, u = sp.symbols("t1 t2 s u", positive=True)
    w = sp.Rational(1, 100) + sp.Rational(1, 25)
    sub = {t1: u * s, t2: (1 - u) * s}
    joint = sp.simplify(sp.exp(-(t1 + t2)).subs(sub) * s)                                # the Jacobian of (u, s) is s
    assert sp.simplify(joint - s * sp.exp(-s)) == 0                                      # no u: uniform, independent
    G, L = (sp.simplify(e.subs(sub, simultaneous=True)) for e in _durations(sp, t1 / (t1 + t2), t1, t2))
    assert sp.simplify(G - w * u ** 2 * (1 - u) ** 2) == 0
    assert sp.diff(L, s) != 0                                                            # the bias depends on the sum
    mean = sp.integrate(sp.expand(sp.expand(L) * s * sp.exp(-s)), (s, 0, sp.oo))
    assert sp.simplify(mean - w * u * (1 - u) * (1 - 2 * u)) == 0
    G, _ = _durations(sp, t1 + t2, t1, t2)
    assert sp.simplify(sp.integrate(sp.expand(G.subs(sub, simultaneous=True)), (u, 0, 1)) - w * s ** 2 / 3) == 0
    text = _text()
    for right in ("Γ[R] = (α² + β²)R²(1 − R)²", "(α² + β²)R(1 − R)(1 − 2R)", "Γ(s) = (α² + β²)s²/3"):
        assert right in text, right
