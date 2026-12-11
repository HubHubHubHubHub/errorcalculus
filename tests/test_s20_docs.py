"""The pages of layer 3 in the documentation: every code block runs, and every value it prints is the value written
in its comment; the values are then checked against oracles that do not use the library (SymPy from the equations of
state for the thermodynamic table, closed forms elsewhere)."""

import contextlib
import io
import math
import re
import warnings
from pathlib import Path

import pytest

import errorcalculus as ec

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = ["choosing-gamma-and-a.md", "three-biases.md", "images-and-products.md", "examples-thermodynamics.md"]
NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$")


def _expected(comment):
    """The literal a comment begins with: up to " = ", ": ", ", " or " (" (e.g. "0.084 = x(1 − x)(1 − 2x)")."""
    return re.split(r" = |: |, | \(", comment, maxsplit=1)[0].strip()


def _same(out, exp):
    a, b = out.split(), exp.split()
    if len(a) != len(b):
        return False
    for u, v in zip(a, b):
        if NUMBER.match(u) and NUMBER.match(v):
            if not math.isclose(float(u), float(v), rel_tol=1e-12, abs_tol=1e-15):
                return False
        elif u != v:
            return False
    return True


def _lines(page):
    for block in re.findall(r"```python\n(.*?)```", (DOCS / page).read_text(encoding="utf-8"), re.S):
        yield from (line for line in block.splitlines() if line.strip())


@pytest.mark.parametrize("page", PAGES)
def test_every_printed_value_is_the_one_written(page):
    ns, checked = {}, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for line in _lines(page):
            code, _, comment = line.partition("  #")
            comment = comment.strip().lstrip("#").strip()
            buf = io.StringIO()
            if comment.startswith(("BoundaryError", "StructureError")):
                with pytest.raises(getattr(ec, comment.split(":")[0])):
                    exec(compile(code, page, "exec"), ns)
                checked += 1
                continue
            with contextlib.redirect_stdout(buf):
                exec(compile(code, page, "exec"), ns)
            if code.lstrip().startswith("print"):
                exp = _expected(comment)
                assert _same(buf.getvalue().strip(), exp), (page, line, buf.getvalue())
                checked += 1
    assert checked >= 5


# --- oracles -----------------------------------------------------------------------------------------------------------
def test_from_drift_counterexample_closed_form():
    from errorcalculus import structures as st
    import numpy as np
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        B = st.ErrorStructure.from_drift(lambda x: np.exp(x * x), lambda x: -x * np.exp(x * x))
    # ℒI = a = −x e^{x²} at 0.5; Γ[I] = e^{x²}
    assert B.local_bias(lambda x: x, at=0.5) == pytest.approx(-0.5 * math.exp(0.25), rel=1e-14)
    assert B.gamma(lambda x: x, at=0.5) == pytest.approx(math.exp(0.25), rel=1e-14)


def test_image_by_exp_closed_form():
    # Y = e^X, X ~ N(0, 1), Γ[x] = 1: Γ_Y[I] = y², A_Y[I] = y/2 + y·(−log y)/2 (second-order rule of e^x at x = log y)
    from errorcalculus import structures as st
    import numpy as np
    E = st.ornstein_uhlenbeck().image(np.exp, inverse=np.log)
    assert E.gamma(lambda y: y, at=2.0) == pytest.approx(4.0, rel=1e-14)
    assert E.local_bias(lambda y: y, at=2.0) == pytest.approx(1 - math.log(2.0), rel=1e-13)


def _table(P, S, T, V, k, C_V):
    """The table of the Gaussian theory of fluctuations from the equations of state P(T, V), S(T, V), in SymPy."""
    sp = pytest.importorskip("sympy")
    PT, PV, ST, SV = sp.diff(P, T), sp.diff(P, V), sp.diff(S, T), sp.diff(S, V)
    dV_dT_P = -PT / PV
    C_P = T * (ST + SV * dV_dT_P)
    dP_dV_S = PV - PT * SV / ST
    return {"PP": -k * T * dP_dV_S, "PV": -k * T, "PT": k * T ** 2 / C_V * PT, "SS": k * C_P, "ST": k * T,
            "SV": k * T * dV_dT_P, "SP": sp.Integer(0) * T}


@pytest.mark.parametrize("gas", ["ideal", "van der Waals"])
def test_thermodynamic_table_against_sympy(gas):
    sp = pytest.importorskip("sympy")
    T, V = sp.symbols("T V", positive=True)
    k, N = sp.Integer(1), sp.Integer(1000)
    C_V = sp.Rational(3, 2) * N * k
    if gas == "ideal":
        a, b, T0, V0 = 0, 0, 2, 500
    else:
        a, b, T0, V0 = 1, sp.Rational(1, 10), 2, 2000
    P = N * k * T / (V - N * b) - a * N ** 2 / V ** 2
    S = N * k * sp.log(V - N * b) + C_V * sp.log(T)
    exact = {key: sp.nsimplify(e.subs({T: T0, V: V0})) for key, e in _table(P, S, T, V, k, C_V).items()}
    # the two inputs of the theory, exactly: ⟨ΔT²⟩ = kT²/C_V, ⟨ΔV²⟩ = −kT/(∂P/∂V)_T
    var_T = (k * T ** 2 / C_V).subs(T, T0)
    var_V = (-k * T / sp.diff(P, V)).subs({T: T0, V: V0})
    m = ec.Model(order=1)
    t = m.input(float(T0), std=math.sqrt(float(var_T)), name="T")
    v = m.input(float(V0), std=math.sqrt(float(var_V)), name="V")
    fa, fb = float(a), float(b)
    p = 1000.0 * t / (v - 1000.0 * fb) - fa * 1e6 / (v * v)
    s = 1000.0 * ec.log(v - 1000.0 * fb) + 1500.0 * ec.log(t)
    got = {"PP": p.gamma, "PV": ec.gamma(p, v), "PT": ec.gamma(p, t), "SS": s.gamma, "ST": ec.gamma(s, t),
           "SV": ec.gamma(s, v), "SP": ec.gamma(s, p)}
    for key, e in exact.items():
        if e == 0:
            assert abs(got[key]) <= 1e-12 * math.sqrt(s.gamma * p.gamma), key
        else:
            assert got[key] == pytest.approx(float(e), rel=1e-12), key


def test_fisher_bound_of_the_temperature():
    sp = pytest.importorskip("sympy")
    T, u = sp.symbols("T u", positive=True)
    dens = sp.exp(-u ** 2 / (2 * T)) / sp.sqrt(2 * sp.pi * T)            # k = m = 1
    score = sp.diff(sp.log(dens), T)
    J = 3 * sp.integrate(score ** 2 * dens, (u, -sp.oo, sp.oo))
    var = 3 * sp.Rational(1, 9) * (sp.integrate(u ** 4 * dens, (u, -sp.oo, sp.oo)) - T ** 2)
    assert sp.simplify(1 / J - var) == 0 and sp.simplify(var - T ** 2 / sp.Rational(3, 2)) == 0


def test_a_jacobi_structure_can_have_a_boundary_part():
    # Beta(1/2, 2), c = x(1 − x), f = √x: p c f′ = (3/8)(1 − x)², outgoing part ½[Q] = −3/16 (end 0 regular)
    from errorcalculus import structures as st
    import numpy as np
    r = st.jacobi(0.5, 2.0).check_generator(np.sqrt, lambda x: 1.0 + 0.0 * x)
    assert r.boundary == pytest.approx(-3 / 16, rel=1e-9)


def test_the_bias_operator_gives_the_interior_expression():
    from errorcalculus import structures as st
    import numpy as np
    O = st.ornstein_uhlenbeck()
    assert O.bias_operator().apply(abs, at=np.array([1.0])) == pytest.approx(-0.5, rel=1e-15)
    with pytest.raises(ec.BoundaryError):
        O.bias(abs, at=1.0, kinks=(0.0,))

