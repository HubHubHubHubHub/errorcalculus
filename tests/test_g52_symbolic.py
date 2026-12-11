"""G52: the formal layer (errorcalculus.symbolic, optional). The expected values are derivatives written by hand, closed
forms from Bouleau (2003), or the numeric structures of errorcalculus.structures (another implementation)."""

import math
import os
import subprocess
import sys

import numpy as np
import pytest

sp = pytest.importorskip("sympy")

import errorcalculus as ec  # noqa: E402
from errorcalculus import symbolic as ecs  # noqa: E402

x, y = sp.symbols("x y", real=True)
ENV = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(ec.__file__)))


# --- the acceptance test -----------------------------------------------------------------------------------------------------
def test_acceptance_xy():
    # f = xy at (2, 3), C = [[4, 1], [1, 9]], b = (1/2, −1/4): ∇f = (y, x) = (3, 2), ∂xy f = 1, ∇(x − y) = (1, −1)
    # Γ = 4·9 + 2·1·3·2 + 9·4 = 84 ; ℒ = 3/2 − 2/4 + ½·2·1 = 2 ; Γ[xy, x − y] = (3, 2)·C·(1, −1) = 9 − 16 = −7
    L = ecs.LocalOperator((x, y), diffusion=[[4, 1], [1, 9]], drift=(sp.Rational(1, 2), sp.Rational(-1, 4)))
    at = {x: 2, y: 3}
    assert L.gamma(x * y).expr.subs(at) == sp.Integer(84)
    assert L.local_bias(x * y).expr.subs(at) == sp.Integer(2)
    assert L.gamma(x * y, x - y).expr.subs(at) == sp.Integer(-7)
    assert L.gamma(x * y).evaluate(x=2, y=3) == 84.0 and L.local_bias(x * y).evaluate(x=2.0, y=3.0) == 2.0
    F = ecs.LocalOperator((x, y), diffusion=[[4, 1], [1, 9]], drift=(0.5, -0.25))      # floats: their exact values
    assert F.local_bias(lambda a, b: a * b).expr.subs(at) == 2


def test_the_operator_against_the_numeric_operator():
    # the same (C, b) as a numeric structure: an Ornstein–Uhlenbeck structure in dimension 1, Γ[I] = 1, A[I] = −x/2
    # (Bouleau 2003, ex. III.2, p. 34); ℒ(x³) = −(x/2)·3x² + ½·6x = 3x − 3x³/2
    S = ecs.structure_from_density(sp.exp(-x ** 2 / 2), 1, x, support=(-sp.oo, sp.oo))
    assert ecs.equal(S.drift[0], -x / 2, domain=()) is True
    assert ecs.equal(S.local_bias(x ** 3).expr, 3 * x - sp.Rational(3, 2) * x ** 3, domain=()) is True
    N = S.to_numeric()
    for t in (-1.3, 0.2, 0.7, 2.5):
        assert N.local_bias(lambda u: u ** 3, at=t) == pytest.approx(3 * t - 1.5 * t ** 3, rel=1e-13, abs=1e-14)
        assert S.local_bias(x ** 3).evaluate(x=t) == pytest.approx(3 * t - 1.5 * t ** 3, rel=1e-15, abs=1e-15)


# --- conditions --------------------------------------------------------------------------------------------------------------
def test_conditions_are_collected_before_the_cancellation():
    F = ecs.expression(lambda t: t / t, x)
    assert F.expr == 1 and sp.Ne(x, 0) in F.conditions
    with pytest.raises(ec.DomainError):
        F.evaluate(x=0)
    assert F.evaluate(x=3) == 1.0
    G = ecs.expression(lambda t: np.log(t * t) - 2 * np.log(np.abs(t)), x)
    assert (x ** 2 > 0) in G.conditions and sp.Ne(x, 0) in G.conditions


def test_gamma_of_abs_has_no_value_at_its_corner():
    L = ecs.LocalOperator(x, diffusion=1, drift=0)
    G = L.gamma(lambda t: abs(t))
    with pytest.raises(ec.DomainError):
        G.evaluate(x=0)
    assert G.evaluate(x=-2) == 1.0 and G.evaluate(x=1e-300) == 1.0
    assert L.gamma(sp.Abs(x)).conditions == G.conditions                # read on the tree of an expression as well


def test_conditions_of_the_coefficients_and_of_the_domain():
    L = ecs.LocalOperator(x, diffusion=sp.sqrt(x), drift=0, domain=(x < 4,))
    G = L.gamma(x ** 2)                                                 # √x·(2x)²
    assert (x < 4) in G.conditions and (x > 0) in G.conditions
    assert G.evaluate(x=1) == 4.0
    with pytest.raises(ec.DomainError):
        G.evaluate(x=5)
    with pytest.raises(ec.DomainError):
        G.evaluate(x=-1)


def test_the_two_divergences_from_floating_point():
    # the tracer computes on the reals: x/x is 1 (with x ≠ 0), ((x + 2⁵⁴) − 2⁵⁴)² is x²
    assert ecs.expression(lambda t: ((t + 2 ** 54) - 2 ** 54) ** 2, x).expr == x ** 2
    assert ecs.expression(lambda t: ((t + 2.0 ** 54) - 2.0 ** 54) ** 2, x).expr == x ** 2


def test_a_float_constant_enters_as_its_exact_value():
    F = ecs.expression(lambda t: 0.1 * t, x)
    assert F.expr == sp.Rational(0.1) * x and sp.Rational(0.1) != sp.Rational(1, 10)
    assert ecs.expression(lambda t: sp.Rational(1, 10) * t, x).expr == x / 10


# --- the tracer: a closed list ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [lambda t: t if t > 0 else -t, lambda t: math.exp(t), lambda t: np.maximum(t, 0.0),
                               lambda t: float(t), lambda t: np.sign(t), lambda t: np.vectorize(math.erf)(t),
                               lambda t: np.where(t > 0, t, 0), lambda t: int(t), lambda t: np.floor(t)])
def test_outside_the_closed_list(f):
    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(f, x)


def test_linalg_is_not_traced():
    with pytest.raises(ec.SymbolicTraceError):
        ecs.expression(lambda a, b: ec.linalg.det([[a, b], [b, a]]), (x, y))


def test_the_functions_of_errorcalculus_are_traced():
    F = ecs.expression(lambda t: ec.exp(t) + ec.sqrt(t) + ec.log1p(t) + ec.atan(t) + ec.cosh(t), x)
    assert F.expr == sp.exp(x) + sp.sqrt(x) + sp.log(1 + x) + sp.atan(x) + sp.cosh(x)
    assert (x > 0) in F.conditions and (x + 1 > 0) in F.conditions
    G = ecs.expression(lambda a, b: np.arctan2(a, b) + np.hypot(a, b), (x, y))
    assert G.expr == sp.atan2(x, y) + sp.sqrt(x ** 2 + y ** 2)
    assert sp.Or(y > 0, sp.Ne(x, 0)) in G.conditions


def test_erf_is_traced_when_scipy_gives_a_ufunc():
    pytest.importorskip("scipy")
    assert ecs.expression(lambda t: ec.erf(t), x).expr == sp.erf(x)


def test_a_vector_function():
    F = ecs.expression(lambda a, b: (a * b, a / b), (x, y))
    assert isinstance(F, tuple) and F[0].expr == x * y and sp.Ne(y, 0) in F[1].conditions


# --- equal ------------------------------------------------------------------------------------------------------------------
def test_equal_true_only_on_a_proof():
    assert ecs.equal(sp.sin(x) ** 2 + sp.cos(x) ** 2, 1, domain=()) is True
    assert ecs.equal(sp.sqrt(x ** 2), x, domain=(x > 0,)) is True
    assert ecs.equal(sp.sqrt(x ** 2), x, domain=()) is False           # x = −1/3
    tiny = x + sp.Rational(1, 10 ** 60) * sp.sin(x)                      # the sign of sin(1/3)/10⁶⁰ is established
    assert ecs.equal(x, tiny, domain=()) is False
    assert ecs.equal(sp.sin(x) ** 2, 1 - sp.cos(x) ** 2 + 0 * x, domain=()) is True


def test_equal_checks_a_counterexample_inside_the_domain():
    assert ecs.equal(sp.sqrt(x ** 2), -x, domain=(x < 0,)) is True
    assert ecs.equal(x / x, 1, domain=()) is True                        # SymPy has already simplified x/x


# --- refusals ---------------------------------------------------------------------------------------------------------------
def test_free_symbols_and_drift():
    s = sp.Symbol("s", positive=True)
    with pytest.raises(ec.InputError, match="neither coordinates"):
        ecs.LocalOperator(x, diffusion=s ** 2, drift=0)
    L = ecs.LocalOperator(x, diffusion=s ** 2, drift=0, parameters=(s,))
    assert L.gamma(x ** 2).evaluate(x=1, s=2) == 16.0
    with pytest.raises(ec.InputError, match="a value is needed"):
        L.gamma(x ** 2).evaluate(x=1)
    with pytest.raises(ec.InputError, match="needs a drift"):
        ecs.LocalOperator(x, diffusion=1).local_bias(x ** 2)
    assert ecs.LocalOperator(x, diffusion=1, drift=0).local_bias(x ** 2).evaluate(x=5) == 1.0
    with pytest.raises(ec.InputError, match="real"):
        ecs.LocalOperator(sp.Symbol("z"), diffusion=1, drift=0)
    with pytest.raises(ec.InputError, match="outside the closed list"):
        ecs.LocalOperator(x, diffusion=1, drift=0).gamma(sp.Max(x, 0))
    with pytest.raises(ec.StructureError, match="symmetric"):
        ecs.LocalOperator((x, y), diffusion=[[1, x], [0, 1]], drift=(0, 0))


def test_by_group():
    L = ecs.LocalOperator((x, y), diffusion=[[x ** 2, 0], [0, 4]], drift=(1, -x))
    f = x ** 2 * y
    parts = L.by_group(f, {"a": [x], "b": ["y"]})
    assert ecs.equal(parts["a"].expr + parts["b"].expr, L.gamma(f).expr, domain=()) is True
    assert ecs.equal(parts["a"].expr, x ** 2 * (2 * x * y) ** 2, domain=()) is True     # Γ[x] (∂ₓf)² by hand
    B = L.by_group(f, {"a": [x], "b": [y]}, quantity="bias")
    assert ecs.equal(B["a"].expr + B["b"].expr, L.local_bias(f).expr, domain=()) is True
    with pytest.raises(ec.InputError, match="block diagonal"):
        ecs.LocalOperator((x, y), diffusion=[[1, x], [x, 4]], drift=(0, 0)).by_group(f, {"a": [x], "b": [y]})
    with pytest.raises(ec.InputError, match="cover"):
        L.by_group(f, {"a": [x]})


def test_a_formula_is_immutable():
    F = ecs.expression(lambda t: t * t, x)
    with pytest.raises(AttributeError):
        F._expr = x
    with pytest.raises(AttributeError):
        F.expr = x


# --- structures --------------------------------------------------------------------------------------------------------------
def test_to_numeric_is_from_density_in_dimension_2():
    p = 1 + x * y
    C = [[1 + x ** 2, x * y / 4], [x * y / 4, 2 + y]]
    S = ecs.structure_from_density(p, C, (x, y), support=((0, 1), (0, 1)))
    N = S.to_numeric()
    f = x ** 2 * y + sp.sin(y)
    for at in ((0.3, 0.4), (0.7, 0.2)):
        v = N.local_bias(lambda a, b: a * a * b + np.sin(b), at=at)
        assert v == pytest.approx(S.local_bias(f).evaluate(x=at[0], y=at[1]), rel=1e-12)
        g = N.gamma(lambda a, b: a * a * b + np.sin(b), at=at)
        assert g == pytest.approx(S.gamma(f).evaluate(x=at[0], y=at[1]), rel=1e-13)
    # the drift by hand: a₁ = ½(∂ₓc₁₁ + ∂_y c₂₁ + (c₁₁ ∂ₓp + c₂₁ ∂_y p)/p)
    a1 = sp.Rational(1, 2) * (2 * x + x / 4 + ((1 + x ** 2) * y + (x * y / 4) * x) / p)
    assert ecs.equal(S.drift[0], a1, domain=(x > 0, y > 0)) is True


def test_structure_from_drift_and_the_corrected_lemma():
    # c = 1, a = −x/2: p ∝ exp(−x²/2) (Bouleau 2003, ex. III.2, p. 34)
    S = ecs.structure_from_drift(1, -x / 2, x, support=(-sp.oo, sp.oo))
    assert ecs.equal(S.density, sp.exp(-x ** 2 / 2), domain=()) is True
    assert set(S.assumptions.values()) == {"checked"}
    # the counterexample to the lemma as printed (2003, p. 73): c = e^{x²}, a = −x e^{x²}: p = e^{−2x²}, ∫a²p = ∫x² = ∞
    T = ecs.structure_from_drift(sp.exp(x ** 2), -x * sp.exp(x ** 2), x, support=(-sp.oo, sp.oo))
    assert ecs.equal(T.density, sp.exp(-2 * x ** 2), domain=()) is True
    assert T.assumptions == {"normalizable": "checked", "identity_energy_finite": "checked", "drift_in_L2": "refuted"}
    N = S.to_numeric()
    assert N.bias(lambda t: t, at=0.5) == pytest.approx(-0.25, rel=1e-13)


def test_image_lognormal():
    # N(0, 1) with Γ[I] = 1, A[I] = −x/2, by y = eˣ: Γ_Y[I] = y², A_Y[I] = ℒ(eˣ) = (1 − log y) y/2
    # (Bouleau 2003, § VII.1.1, p. 139–140, with s₀ = 1, σ = 1, r = 1/2, t = 1: (y/2)(σ²/2 + r − log y))
    S = ecs.structure_from_density(sp.exp(-x ** 2 / 2), 1, x, support=(-sp.oo, sp.oo))
    I = S.image(sp.exp(x), inverse=sp.log(y), coords=(y,))
    assert I.support == ((0, sp.oo),) and I.assumptions["inverse"] == "checked"
    assert ecs.equal(I.diffusion[0, 0], y ** 2, domain=(y > 0,)) is True
    assert ecs.equal(I.drift[0], (1 - sp.log(y)) * y / 2, domain=(y > 0,)) is True
    assert ecs.equal(I.density, sp.exp(-sp.log(y) ** 2 / 2) / y, domain=(y > 0,)) is True
    N = I.to_numeric()
    for t in (0.5, 2.0, 7.0):
        assert N.local_bias(lambda u: u, at=t) == pytest.approx((1 - math.log(t)) * t / 2, rel=1e-12)
        assert N.gamma(lambda u: u, at=t) == pytest.approx(t * t, rel=1e-13)
    with pytest.raises(ec.TransportError):
        S.image(sp.exp(x), inverse=y, coords=(y,))
    with pytest.raises(ec.StructureError, match="not computed"):
        ecs.structure_from_density(1, [[1, 0], [0, 1]], (x, y), support=((0, 1), (0, 1))).image(
            (x + y, y), inverse=(x - y, y), coords=(x, y))


def test_image_decreasing_and_conditions_transported():
    # uniform-like source on (0, 1), Γ[I] = x(1 − x) (Jacobi), image y = 1 − x: same structure, b_Y(y) = −b(1 − y)
    S = ecs.structure_from_density(1, x * (1 - x), x, support=(0, 1))
    I = S.image(1 - x, inverse=1 - y, coords=(y,))
    assert I.support == ((0, 1),)
    assert ecs.equal(I.drift[0], -S.drift[0].subs(x, 1 - y), domain=(y > 0, y < 1)) is True
    assert (y > 0) in I.domain and (y < 1) in I.domain


# --- the import ----------------------------------------------------------------------------------------------------------------
def test_import_errorcalculus_does_not_import_sympy():
    code = "import sys, errorcalculus; print('sympy' in sys.modules, 'errorcalculus.symbolic' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=ENV)
    assert r.stdout.split() == ["False", "False"]


def test_without_sympy_the_module_says_what_to_install():
    code = ("import sys; sys.modules['sympy'] = None\n"
            "try:\n    import errorcalculus.symbolic\nexcept ImportError as e:\n    print('IMPORT', e)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=ENV)
    assert "IMPORT" in r.stdout and "errorcalculus[symbolic]" in r.stdout


# --- dimension 2: the drift back to the density, images, composite conditions ---------------------------------------------
def test_structure_from_drift_in_dimension_2():
    p = sp.exp(-(x ** 2 + y ** 2) / 2) * (2 + x ** 2 * y ** 2)       # its sign is established by SymPy (H.7)
    C = [[1 + x ** 2, x * y / 3], [x * y / 3, 2 + y ** 2]]
    box = ((-1, 1), (-1, 2))
    S = ecs.structure_from_density(p, C, (x, y), support=box)
    T = ecs.structure_from_drift(C, list(S.drift), (x, y), support=box)
    for t in (x, y):                                                     # the same density up to a constant
        assert ecs.equal(sp.diff(sp.log(T.density) - sp.log(p), t), 0, domain=()) is True
    N = T.to_numeric()
    assert N.local_bias(lambda a, b: a * b, at=(0.2, 0.3)) == pytest.approx(S.local_bias(x * y).evaluate(x=0.2, y=0.3),
                                                                            rel=1e-12)
    with pytest.raises(ec.InputError, match="gradient"):                 # a = (−y, x), c = I: a rotation
        ecs.structure_from_drift([[1, 0], [0, 1]], (-y, x), (x, y), support=((0, 1), (0, 1)))


def test_image_in_dimension_2():
    u, v = sp.symbols("u v", real=True)
    S = ecs.structure_from_density(1 + x * y, [[1, 0], [0, 1]], (x, y), support=((0, 1), (0, 1)))
    I = S.image((2 * x, y + 1), inverse=(u / 2, v - 1), coords=(u, v))
    assert I.support == ((0, 2), (1, 2))
    assert ecs.equal(I.density, (1 + u * (v - 1) / 2) / 2, domain=()) is True       # p∘ψ·|det Dψ|, det Dψ = 1/2
    N = I.to_numeric()
    # Γ_Y[uv] = 4 v² + u² (C_Y = diag(4, 1)); ℒ_Y(u²v) by the generator of the source: the drift is moved by φ
    assert N.gamma(lambda a, b: a * b, at=(1.0, 1.5)) == pytest.approx(4 * 1.5 ** 2 + 1.0, rel=1e-14)
    assert I.gamma(u * v).evaluate(u=1.0, v=1.5) == 10.0
    assert N.local_bias(lambda a, b: a * a * b, at=(1.0, 1.5)) == pytest.approx(
        I.local_bias(u * u * v).evaluate(u=1.0, v=1.5), rel=1e-12)


def test_composite_conditions_are_decided():
    F = ecs.expression(lambda a, b: np.arctan2(b, a), (x, y))
    assert F.holds(x=-1, y=0) is False and F.holds(x=-1, y=1) is True and F.holds(x=1, y=0) is True
    with pytest.raises(ec.DomainError):
        F.evaluate(x=-1, y=0)                                            # on the cut of atan2


def test_equal_false_is_shown_nonzero():
    assert ecs.equal(sp.exp(x), 1 + x, domain=()) is False
    assert ecs.equal(sp.exp(x), 1 + x, domain=(x > 0,)) is False
