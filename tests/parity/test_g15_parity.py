"""G15: parity with the libraries errorcalculus encompasses, run only where the library is installed.

* uncertainties 3.2: value, std, covariance matrix, error components (|sharp|), 1e-12 relative;
* GTC 1.5: value, u, signed components u_component (independent inputs), correlated inputs (set_correlation on
  inputs declared independent=False); mul2(estimated=False) = taylor2_variance of x·y; 1e-12;
* soerp 1.0.1: mean = corrected value (zero input biases), variance = taylor2_variance at s = 1; 1e-12 / 1e-10;
* folx (JAX, float64): Γ = J·J and A = ∇F·b + ½ Laplacian, with g(z) = F(x + L z) at z = 0 (∇F from sympy); 1e-12;
* second-order mean correction ½ Σ f_ij u(x_i, x_j) in closed form (sympy); 1e-14.
R ``propagate`` is not compared (R is not part of the test environment).
"""

import math
import types

import numpy as np
import pytest
import sympy as sp

import errorcalculus as ec

pytestmark = pytest.mark.parity

X0 = np.array([1.2, 0.8, -0.5])
SD = np.array([0.05, 0.1, 0.07])
CORR = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.4], [-0.2, 0.4, 1.0]])
COV = SD[:, None] * CORR * SD[None, :]

# test functions, written once against a namespace M of elementary functions
FUNCS = {
    "exp_sin": lambda M, x, y, z: x * M.exp(y) + M.sin(x * y) + z,
    "sqrt_ratio": lambda M, x, y, z: M.sqrt(x * x + y * y) / (1 + z * z),
    "log_cos": lambda M, x, y, z: M.log(1 + x * x) * M.cos(z) - y ** 3,
    "atan_tanh": lambda M, x, y, z: M.atan(x / y) + M.tanh(z) * x,
    "rational": lambda M, x, y, z: (x * y * z) / (x + 2.5),
    "gauss_bump": lambda M, x, y, z: M.exp(-x * x) * M.sin(y) + z ** 2 * x,
}
EC = types.SimpleNamespace(exp=ec.exp, sin=ec.sin, cos=ec.cos, sqrt=ec.sqrt, log=ec.log, atan=ec.atan, tanh=ec.tanh)
SP = types.SimpleNamespace(exp=sp.exp, sin=sp.sin, cos=sp.cos, sqrt=sp.sqrt, log=sp.log, atan=sp.atan, tanh=sp.tanh)


def sym_derivatives(name):
    """∇F and ∇²F at X0 from sympy (real symbols, 40 digits): an oracle that does not use the library."""
    syms = sp.symbols("x y z", real=True)
    expr = FUNCS[name](SP, *syms)
    at = {s: sp.Float(float(v), 40) for s, v in zip(syms, X0)}
    grad = np.array([float(sp.diff(expr, s).evalf(40, subs=at)) for s in syms])
    H = np.array([[float(sp.diff(expr, s, t).evalf(40, subs=at)) for t in syms] for s in syms])
    return grad, H


def ours(name, order=2, correlated=True, bias=None):
    m = ec.Model(order=order)
    if correlated:
        xs = m.correlated(X0, cov=COV, bias=bias, names=["x", "y", "z"])
    else:
        xs = [m.input(v, std=s, bias=None if bias is None else b, name=nm)
              for v, s, b, nm in zip(X0, SD, bias if bias is not None else [0.0] * 3, "xyz")]
    return m, xs, FUNCS[name](EC, *xs)


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


# --- uncertainties -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FUNCS)
def test_g15_uncertainties(name):
    unc = pytest.importorskip("uncertainties")
    from uncertainties import umath

    xs_u = unc.correlated_values(X0, COV, tags=["x", "y", "z"])
    fu = FUNCS[name](umath, *xs_u)
    m, xs, F = ours(name, order=1)
    assert rel(F.value, fu.nominal_value) <= 1e-12
    assert rel(F.std, fu.std_dev) <= 1e-12
    G = ec.covariance_matrix([F, *xs])
    Gu = np.array(unc.covariance_matrix([fu, *xs_u]))
    assert np.max(np.abs(G - Gu)) <= 1e-12 * np.max(np.abs(Gu))
    # independent inputs: error components = |sharp| (unsigned in uncertainties)
    xi = [unc.ufloat(v, s, tag=t) for v, s, t in zip(X0, SD, "xyz")]
    fi = FUNCS[name](umath, *xi)
    m, xs, F = ours(name, order=1, correlated=False)
    comp = {v.tag: c for v, c in fi.error_components().items()}
    for t in "xyz":
        assert abs(abs(F.sharp.get(t, 0.0)) - comp.get(t, 0.0)) <= 1e-12 * F.std


# --- GTC -----------------------------------------------------------------------------------------------------------
GTC_FUNCS = ["exp_sin", "sqrt_ratio", "log_cos", "atan_tanh", "rational", "gauss_bump"]


@pytest.mark.parametrize("name", GTC_FUNCS)
def test_g15_gtc(name):
    GTC = pytest.importorskip("GTC")
    M = types.SimpleNamespace(exp=GTC.exp, sin=GTC.sin, cos=GTC.cos, sqrt=GTC.sqrt, log=GTC.log, atan=GTC.atan,
                              tanh=GTC.tanh)
    # independent inputs: value, u and the signed components u_component(y, x) = q.sharp[x]
    xg = [GTC.ureal(v, s, label=t) for v, s, t in zip(X0, SD, "xyz")]
    fg = FUNCS[name](M, *xg)
    m, xs, F = ours(name, order=1, correlated=False)
    assert rel(F.value, fg.x) <= 1e-12 and rel(F.std, fg.u) <= 1e-12
    for t, x in zip("xyz", xg):
        assert abs(F.sharp.get(t, 0.0) - GTC.reporting.u_component(fg, x)) <= 1e-12 * F.std
    # correlated inputs: GTC sets the correlation after creation, on inputs declared independent=False
    xc = [GTC.ureal(v, s, label=t, independent=False) for v, s, t in zip(X0, SD, "xyz")]
    for i in range(3):
        for j in range(i + 1, 3):
            GTC.set_correlation(CORR[i, j], xc[i], xc[j])
    fc = FUNCS[name](M, *xc)
    m, xs, F = ours(name, order=1, correlated=True)
    assert rel(F.std, fc.u) <= 1e-12


@pytest.mark.parametrize("x1, u1, x2, u2", [(1.5, 0.2, -0.7, 0.3), (0.0, 1.0, 0.0, 1.0), (2.0, 0.01, 3.0, 0.5)])
def test_g15_gtc_mul2(x1, u1, x2, u2):
    """mul2(estimated=False) adds u1²u2² to the first-order variance: the taylor2 variance of x·y (s = 1)."""
    GTC = pytest.importorskip("GTC")
    y = GTC.function.mul2(GTC.ureal(x1, u1), GTC.ureal(x2, u2), estimated=False)
    m = ec.Model(order=2)
    a, b = m.input(x1, std=u1, bias=0.0), m.input(x2, std=u2, bias=0.0)
    r = ec.compare.taylor2_variance(lambda a, b: a * b, [a, b], scale=1.0)
    assert rel(r.variance, y.u ** 2) <= 1e-12
    assert r.value == y.x


# --- soerp ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FUNCS)
def test_g15_soerp(name):
    soerp = pytest.importorskip("soerp")
    um = pytest.importorskip("soerp.umath")
    xs_s = [soerp.N(v, s) for v, s in zip(X0, SD)]
    fs = FUNCS[name](um, *xs_s)
    m, xs, F = ours(name, order=2, correlated=False, bias=[0.0, 0.0, 0.0])
    _, H = sym_derivatives(name)
    s_mean = abs(fs.mean) + 0.5 * float(np.sum(np.abs(H) * np.diag(SD**2)))
    assert abs(F.summary().corrected_value - fs.mean) <= 1e-12 * s_mean
    r = ec.compare.taylor2_variance(lambda *a: FUNCS[name](EC, *a), xs, scale=1.0)
    assert rel(r.variance, fs.var) <= 1e-10
    assert abs((F.value + r.bias) - fs.mean) <= 1e-12 * s_mean


# --- folx ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", FUNCS)
def test_g15_folx(name):
    jax = pytest.importorskip("jax")
    folx = pytest.importorskip("folx")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    M = types.SimpleNamespace(exp=jnp.exp, sin=jnp.sin, cos=jnp.cos, sqrt=jnp.sqrt, log=jnp.log, atan=jnp.arctan,
                              tanh=jnp.tanh)
    b = np.array([0.01, -0.02, 0.005])
    m, xs, F = ours(name, order=2, correlated=True, bias=b)
    L = np.array([[q.sharp.get(s, 0.0) for s in m.sources] for q in xs])
    assert np.all(np.abs(L @ L.T - COV) <= 1e-14 * np.outer(SD, SD))   # L is a factor of the declared covariance
    x0 = jnp.array(X0)
    Lj = jnp.array(L)
    g = lambda z: FUNCS[name](M, *(x0 + Lj @ z))  # noqa: E731
    out = folx.forward_laplacian(g, sparsity_threshold=0)(jnp.zeros(L.shape[1]))
    J = np.asarray(out.jacobian.dense_array).ravel()
    grad, _ = sym_derivatives(name)   # ∇F·b: folx gives derivatives along z only, so ∇F comes from sympy
    assert rel(F.gamma, float(J @ J)) <= 1e-12
    A_folx = float(grad @ b + 0.5 * out.laplacian)
    scale_A = float(np.abs(grad) @ np.abs(b)) + 0.5 * abs(float(out.laplacian)) + 1e-300
    assert abs(F.bias - A_folx) <= 1e-12 * scale_A


# --- second-order mean correction in closed form --------------------------------------------------------------------
@pytest.mark.parametrize("expr", ["x*y", "x**2/y", "exp(x)*y", "sqrt(x**2+y**2)", "log(x)+x*y**2"])
def test_g15_mean_correction_closed_form(expr):
    """corrected value = f + ½ Σ f_ij u(x_i, x_j) (zero input biases), closed form by sympy."""
    x, y = sp.symbols("x y", real=True)
    e = sp.sympify(expr, locals={"x": x, "y": y})
    v = {x: sp.Rational(3, 2), y: sp.Rational(7, 10)}
    u = sp.Matrix([[sp.Rational(1, 100), sp.Rational(3, 1000)], [sp.Rational(3, 1000), sp.Rational(4, 100)]])
    H = sp.hessian(e, (x, y)).subs(v)
    exact = float((e.subs(v) + sp.Rational(1, 2) * sum(H[i, j] * u[i, j] for i in range(2) for j in range(2))).evalf(30))
    m = ec.Model(order=2)
    xq, yq = m.correlated([1.5, 0.7], cov=np.array(u, dtype=float), bias=[0.0, 0.0])
    ns = {"exp": ec.exp, "sqrt": ec.sqrt, "log": ec.log, "x": xq, "y": yq}
    F = eval(expr, {"__builtins__": {}}, ns)  # noqa: S307 - fixed test expressions
    assert abs(F.summary().corrected_value - exact) <= 1e-14 * max(abs(exact), 1.0)
    assert math.isfinite(F.bias)
