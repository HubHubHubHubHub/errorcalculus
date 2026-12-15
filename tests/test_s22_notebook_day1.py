"""The notebook of day 1 (docs/notebook-day1.md): every code block runs, every printed value is the one written in its
comment, and every printed value is computed again, exactly, without the library (SymPy, from the closed forms: the
formulas of Gauss, Rayleigh's small sphere, Bertrand's chords, the drift (p c)′/(2p) of a structure)."""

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

PAGE = Path(__file__).resolve().parents[1] / "docs" / "notebook-day1.md"
NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$")
REFUSALS = ("BoundaryError",)


def _literal(comment):
    """The number a comment begins with: up to " = ", ": ", ", " or " (" (e.g. "0.0015 = 15 (σ_a/a)²")."""
    return re.split(r" = |: |, | \(", comment, maxsplit=1)[0].strip()


def _run_page():
    """Runs the blocks of the page in one namespace, one top-level statement at a time. Returns the printed numbers, in
    the order of the page, as (source, value before printing, printed text, literal of the comment), the printed words
    (a status), as (source, printed text, literal of the comment), and the number of refusals checked."""
    text = PAGE.read_text(encoding="utf-8")
    ns, printed, words, refused = {}, [], [], 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for block in re.findall(r"```python\n(.*?)```", text, re.S):
            lines = block.splitlines()
            for node in ast.parse(block).body:
                src = "\n".join(lines[node.lineno - 1:node.end_lineno])
                first = lines[node.lineno - 1]
                comment = first.partition("  #")[2].strip().lstrip("#").strip()
                code = compile(ast.Module([node], []), str(PAGE.name), "exec")
                if comment.startswith(REFUSALS):
                    with pytest.raises(getattr(ec, comment.split(":")[0])):
                        exec(code, ns)
                    refused += 1
                    continue
                is_print = (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                            and getattr(node.value.func, "id", None) == "print")
                if not is_print:
                    exec(code, ns)
                    continue
                assert len(node.value.args) == 1, ("one value per print", src)
                value = eval(compile(ast.Expression(node.value.args[0]), str(PAGE.name), "eval"), ns)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(code, ns)
                if isinstance(value, str):
                    words.append((src, buf.getvalue().strip(), comment))
                else:
                    printed.append((src, float(value), buf.getvalue().strip(), _literal(comment)))
    return printed, words, refused


@pytest.fixture(scope="module")
def page_run():
    return _run_page()


def test_the_page_is_in_the_table_of_contents():
    index = (PAGE.parent / "index.md").read_text(encoding="utf-8")
    assert "\nnotebook-day1\n" in index


def test_every_printed_value_is_the_one_written(page_run):
    printed, words, refused = page_run
    assert refused == 5
    for src, value, out, lit in printed:
        assert NUMBER.match(out) and NUMBER.match(lit), (src, out, lit)
        assert math.isclose(float(out), float(lit), rel_tol=1e-12, abs_tol=0.0), (src, out, lit)
        assert float(out) == value
    for src, out, lit in words:
        assert out == lit, (src, out, lit)


def test_the_energies_of_bertrand_are_those_of_the_laws(page_run):
    """Method 1 has the finite energy ½ E[sin²(Θ/2)] = 1/4, checked; methods 2 and 3 have an infinite energy (SymPy),
    and the library must not report a checked value for it (it reports "not established")."""
    sp = pytest.importorskip("sympy")
    _, words, _ = page_run
    assert [w[1] for w in words] == ["checked", "not established", "not established"]
    r, th = sp.symbols("r theta", positive=True)
    assert sp.integrate(sp.sin(th / 2) ** 2 / (2 * sp.pi), (th, -sp.pi, sp.pi)) / 2 == sp.Rational(1, 4)
    # E[Γ[ℓ]; R < b] has the primitive G (method 2, density 1) or H (method 3, density 2r), zero at 0, infinite at 1⁻
    G = 2 * (-r ** 2 - sp.log(1 - r ** 2))
    H = 4 * (-r ** 4 / 2 - r ** 2 - sp.log(1 - r ** 2))
    for prim, integrand in ((G, 4 * r ** 3 / (1 - r ** 2)), (H, 4 * r ** 4 / (1 - r ** 2) * 2 * r)):
        assert sp.simplify(sp.diff(prim, r) - integrand) == 0 and prim.subs(r, 0) == 0
        assert sp.limit(prim, r, 1, "-") == sp.oo


def test_the_probabilities_of_bertrand_are_those_of_the_text():
    """The three answers 1/3, 1/2, 1/4, recomputed from the three laws, and stated in the text."""
    sp = pytest.importorskip("sympy")
    r, th = sp.symbols("r theta", positive=True)
    answers = [sp.integrate(1 / (2 * sp.pi), (th, -sp.pi / 3, sp.pi / 3)),               # |θ| < π/3
               sp.integrate(1, (r, 0, sp.Rational(1, 2))),                                # r < 1/2, density 1
               sp.integrate(2 * r, (r, 0, sp.Rational(1, 2)))]                            # r < 1/2, density 2r
    assert answers == [sp.Rational(1, 3), sp.Rational(1, 2), sp.Rational(1, 4)]
    # the length 2cos(θ/2), resp. 2√(1 − r²), equals √3 exactly at the bounds used above
    assert sp.simplify(2 * sp.cos(sp.pi / 6) - sp.sqrt(3)) == 0
    assert sp.simplify(2 * sp.sqrt(1 - sp.Rational(1, 4)) - sp.sqrt(3)) == 0
    text = PAGE.read_text(encoding="utf-8")
    assert "with probability 1/3" in text and "with probability 1/2" in text and "2r dr = 1/4" in text


# --- oracles, without the library ---------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _exact_values():
    """The exact value of every printed number of the page, in its order, by SymPy from the closed forms."""
    sp = pytest.importorskip("sympy")
    a, e, x, r, th = sp.symbols("a epsilon x r theta", positive=True)
    R = sp.Rational
    out = []

    # 1. Gauss: Rayleigh's small sphere, alpha = a³(ε − 1)/(ε + 2), σ = (8π/3) k⁴ α², k = 1
    alpha = a ** 3 * (e - 1) / (e + 2)
    sigma = R(8, 3) * sp.pi * alpha ** 2
    at = {a: R(1, 5), e: R(9, 4)}
    var = {a: R(1, 500) ** 2, e: R(1, 100) ** 2}
    gauss = lambda u, w: sum(sp.diff(u, v) * sp.diff(w, v) * var[v] for v in (a, e))     # noqa: E731
    G_ss, G_sa, G_aa = (gauss(sigma, sigma).subs(at), gauss(sigma, alpha).subs(at), gauss(alpha, alpha).subs(at))
    s0 = sigma.subs(at)
    out += [alpha.subs(at), s0, G_ss / s0 ** 2, sp.sqrt(G_ss) / s0,
            (sp.diff(sigma, a) ** 2 * var[a]).subs(at) / G_ss, sp.simplify(G_sa / sp.sqrt(G_ss * G_aa))]

    # 2. The identity that amplifies errors: (⋆) step by step, then Gauss with the covariance
    x1, x2 = sp.symbols("x1 x2")
    star = lambda F, stds, xs: sum(abs(sp.diff(F, v)) * s for v, s in zip(xs, stds))   # noqa: E731
    s1, s2 = star(x1, [1, 1], [x1, x2]), star(x1 + x2, [1, 1], [x1, x2])
    out += [s1, s2, star(x2 - x1, [s1, s2], [x1, x2])]
    C = sp.eye(2)
    J = sp.Matrix([[1, 0], [1, 1]])                       # u(x1, x2) = (x1, x1 + x2)
    CU = J * C * J.T
    out += [CU[1, 1], CU[0, 1], sp.sqrt((sp.Matrix([[-1, 1]]) * CU * sp.Matrix([-1, 1]))[0, 0])]

    # 3. Bertrand's chords, first order, then method 3 at second order with two models of the bias of R
    f1, f = 2 * sp.cos(th / 2), 2 * sp.sqrt(1 - r ** 2)
    r0 = R(2, 5)
    out += [(sp.diff(f1, th) ** 2).subs(th, 1), (sp.diff(f, r) ** 2 * r).subs(r, r0), (sp.diff(f, r) ** 2 * r ** 2).subs(r, r0)]
    # method 1 drawn at random: energy ½ E[Γ[ℓ]] under the uniform law on [−π, π]; interior bias ½ ℓ″ (drift 0)
    out += [sp.integrate(sp.diff(f1, th) ** 2 / (2 * sp.pi), (th, -sp.pi, sp.pi)) / 2,
            (sp.diff(f1, th, 2) / 2).subs(th, 1)]
    c = r ** 2
    out += [(sp.diff(f, r, 2) / 2 * c).subs(r, r0)]                       # A[R] = 0 declared
    p = 2 * r                                                             # M uniform in the disc: density 2r on [0, 1]
    drift = sp.diff(p * c, r) / (2 * p)                                   # (p c)′/(2p) = 3r/2
    loc = drift * sp.diff(f, r) + c / 2 * sp.diff(f, r, 2)
    out += [drift.subs(r, r0), loc.subs(r, r0), loc.subs(r, r0)]

    # 4. The sphere at second order (ε exact): A[a] = 0, then the log-normal structure of the radii
    sig_a = sigma.subs(e, R(9, 4))
    a0, va = R(1, 5), R(1, 500) ** 2
    s_a0 = sig_a.subs(a, a0)
    out += [(sp.diff(sig_a, a, 2) / 2 * va).subs(a, a0) / s_a0, (sp.diff(sig_a, a) ** 2 * va).subs(a, a0) / s_a0 ** 2]
    mu, s = sp.log(R(1, 5)), R(1, 4)
    pl = sp.exp(-(sp.log(a) - mu) ** 2 / (2 * s ** 2)) / a                # log-normal density, up to a constant
    cl = (a / 100) ** 2
    dl = sp.simplify(sp.diff(pl * cl, a) / (2 * pl))
    bias_sigma = (dl * sp.diff(sig_a, a) + cl / 2 * sp.diff(sig_a, a, 2)).subs(a, a0) / s_a0
    out += [dl.subs(a, a0), bias_sigma, bias_sigma]
    return [sp.sympify(t) for t in out]


def test_the_exact_values_are_those_of_the_text():
    sp = pytest.importorskip("sympy")
    ex = _exact_values()
    R = sp.Rational
    assert ex[0] == R(1, 425) and ex[2] == R(67329, 18062500) and ex[4] == R(65025, 67329) and ex[5] == 1
    assert ex[6:12] == [1, 2, 3, 2, 1, 1]
    assert ex[13:15] == [R(32, 105), R(64, 525)]
    assert ex[15] == R(1, 4) and sp.simplify(ex[16] + sp.cos(R(1, 2)) / 4) == 0
    assert sp.simplify(ex[17] + 20 * sp.sqrt(21) / 441) == 0
    assert ex[18] == R(3, 5) and sp.simplify(ex[19] + 352 * sp.sqrt(21) / 2205) == 0
    assert ex[21:] == [R(3, 2000), R(9, 2500), R(1, 100000), R(9, 5000), R(9, 5000)]


def test_every_printed_value_is_the_exact_value(page_run):
    printed, _, _ = page_run
    ex = _exact_values()
    assert len(printed) == len(ex)
    for (src, value, out, lit), v in zip(printed, ex):
        exact = float(v)
        assert math.isclose(value, exact, rel_tol=1e-12, abs_tol=0.0), (src, value, exact)
        assert math.isclose(float(lit), exact, rel_tol=1e-12, abs_tol=0.0), (src, lit, exact)


# --- the two structures of the page --------------------------------------------------------------------------------------
def test_the_structure_of_bertrand_refuses_the_value_of_the_generator():
    import numpy as np
    from errorcalculus import structures as st
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B = st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: x ** 2, support=(0.0, 1.0))
    chord = lambda x: 2 * np.sqrt(1 - x ** 2)                         # noqa: E731
    with pytest.raises(ec.BoundaryError):
        B.bias(chord, at=0.4)
    with pytest.raises(ec.BoundaryError):
        B.bias(lambda x: x, at=0.4)
    m = ec.Model(order=2)
    with pytest.raises(ec.BoundaryError):
        B.inputs(m, at=0.4)
    assert B.local_bias(lambda x: x, at=0.4) == pytest.approx(0.6, rel=1e-12)


def test_methods_2_and_3_never_get_a_checked_energy_and_method_1_does():
    """The energy of the chord is infinite in methods 2 and 3: whatever the number of nodes, the library must not call a
    value of it checked (a false silent number); in method 1 it is 1/4, checked."""
    import numpy as np
    from errorcalculus import structures as st
    chord = lambda x: 2 * np.sqrt(1 - x ** 2)                         # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S1 = st.uniform(-math.pi, math.pi, gamma=1.0)
        S2 = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: x, support=(0.0, 1.0))
        S3 = st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: x ** 2, support=(0.0, 1.0))
        for S in (S2, S3):
            for n in (16, 32, 64, 128, 256, 512):
                assert S.energy(chord, nodes=n).status != "checked", n
            with pytest.raises(ec.BoundaryError):
                S.bias(chord, at=0.4)
        E1 = S1.energy(lambda t: 2 * np.cos(t / 2))
        assert E1.status == "checked" and math.isclose(E1.value, 0.25, rel_tol=1e-12)
        with pytest.raises(ec.BoundaryError, match="flux"):
            S1.bias(lambda t: 2 * np.cos(t / 2), at=1.0)


def test_the_bridge_and_the_generator_agree_on_the_log_normal_structure():
    import numpy as np
    from errorcalculus import structures as st
    mu, s = np.log(0.2), 0.25
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = st.ErrorStructure.from_density(lambda x: -(np.log(x) - mu) ** 2 / (2 * s ** 2) - np.log(x),
                                           lambda x: (x / 100) ** 2, support=(0.0, math.inf), log=True)
        m = ec.Model(order=2)
        (a,) = P.inputs(m, at=0.2, names=["a"])
        g = (2.25 - 1) / (2.25 + 2)
        sigma = 8 * math.pi / 3 * (a ** 3 * g) ** 2
        direct = P.bias(lambda x: 8 * math.pi / 3 * (x ** 3 * g) ** 2, at=0.2)
    assert math.isclose(sigma.bias, direct, rel_tol=1e-13, abs_tol=0.0)
    assert math.isclose(sigma.bias / sigma.value, 9 / 5000, rel_tol=1e-12, abs_tol=0.0)
