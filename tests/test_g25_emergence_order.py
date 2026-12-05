"""G25: emergence by quadrature converges to (Γ, A) with the announced order, quantity by quantity.

Order 1 in s for the symmetric additive germ (normal, uniform) and the Mehler germ; for the centred exponential noise
(third moment μ₃ = 2), order ½ for Γ if μ₃F′F″ ≠ 0 and for A if μ₃F‴ ≠ 0, otherwise 1 (or "constant" if the estimate
is exact at every scale). Oracle: symbolic derivatives (sympy). The order is that of the last pair of differences.
"""

import math
import warnings

import numpy as np
import pytest
import sympy as sp

from errorcalculus import limits as lim

y = sp.symbols("y", real=True)
FUNCTIONS = {
    "exp at 0.3": (sp.exp(y), np.exp, 0.3),
    "sin at pi/2": (sp.sin(y), np.sin, math.pi / 2),
    "tanh at 0": (sp.tanh(y), np.tanh, 0.0),
    "log at 2": (sp.log(y), np.log, 2.0),
    "1/(1+y^2) at 0.5": (1 / (1 + y**2), lambda t: 1.0 / (1.0 + t * t), 0.5),
}
SYMMETRIC = 1e-2 / 10.0 ** np.arange(4)       # 1e-2 … 1e-5
ASYMMETRIC = 1e-4 / 10.0 ** np.arange(4)      # 1e-4 … 1e-7


def derivatives(expr, x0):
    return [float(sp.diff(expr, y, j).subs(y, x0).evalf(30)) for j in range(5)]


def targets(d, x0, germ):
    if germ == "mehler":
        return d[1] ** 2, 0.5 * (d[2] - x0 * d[1])
    return d[1] ** 2, 0.5 * d[2]


def expected_orders(d, germ):
    """(order of Γ, order of A); None = constant (exact at every scale, up to rounding)."""
    if germ == "exponential":
        mu3, mu4 = 2.0, 9.0
        a_half, g_half = mu3 * d[3] / 6, mu3 * d[1] * d[2]
        a_one, g_one = mu4 * d[4] / 24, d[1] * d[3] * mu4 / 3 + d[2] ** 2 * mu4 / 4
        return (0.5 if abs(g_half) > 1e-12 else 1.0 if abs(g_one) > 1e-12 else None,
                0.5 if abs(a_half) > 1e-12 else 1.0 if abs(a_one) > 1e-12 else None)
    return None


def check(order_fit, expected, label):
    if expected is None:
        assert not order_fit.resolved and order_fit.reason == "constant", (label, order_fit)
    else:
        assert order_fit.resolved, (label, order_fit)
        assert abs(order_fit.order - expected) <= 0.05, (label, order_fit.order, expected)


@pytest.mark.parametrize("fname", list(FUNCTIONS))
@pytest.mark.parametrize("germ_name", ["additive", "uniform", "mehler"])
def test_symmetric_germs_order_one(fname, germ_name):
    expr, f, x0 = FUNCTIONS[fname]
    germ = {"additive": lim.additive(std=1.0), "uniform": lim.additive(std=1.0, noise=lim.Law.uniform()),
            "mehler": lim.mehler()}[germ_name]
    d = derivatives(expr, x0)
    G, A = targets(d, x0, germ_name)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        r = lim.emergence(f, germ, at=x0, scales=SYMMETRIC)
    # A is exactly 0 at every scale for an odd F at 0 under a symmetric germ; otherwise order 1
    exact_bias = fname == "tanh at 0"
    check(r.gamma_order, 1.0, f"{germ_name}, {fname}, Γ")
    check(r.bias_order, None if exact_bias else 1.0, f"{germ_name}, {fname}, A")
    against = r.against(gamma=G, bias=A)
    check(against["gamma_order"], 1.0, "Γ against the target")
    if exact_bias:
        assert r.bias == 0.0 and all(x.bias_rate == 0.0 for x in r.results)
    else:
        assert abs(against["bias_order"].local[-1] - 1.0) <= 0.05


@pytest.mark.parametrize("fname", list(FUNCTIONS))
def test_exponential_noise_order_by_quantity(fname):
    expr, f, x0 = FUNCTIONS[fname]
    d = derivatives(expr, x0)
    g_exp, a_exp = expected_orders(d, "exponential")
    germ = lim.additive(std=1.0, noise=lim.Law.exponential())
    assert germ.expansion == "sqrt"
    with warnings.catch_warnings():
        warnings.simplefilter("error", lim.LimitWarning)
        r = lim.emergence(f, germ, at=x0, scales=ASYMMETRIC)
    check(r.gamma_order, g_exp, f"exponential, {fname}, Γ")
    check(r.bias_order, a_exp, f"exponential, {fname}, A")
    G, A = targets(d, x0, "additive")
    against = r.against(gamma=G, bias=A)
    for key, exp in (("gamma_order", g_exp), ("bias_order", a_exp)):
        if exp is not None:
            assert abs(against[key].local[-1] - exp) <= 0.05, (fname, key, against[key].local)


def test_exponential_orders_cover_both_cases():
    """The five functions exercise order ½ and order 1 for each quantity under the exponential noise."""
    seen = {(q, o) for expr, _, x0 in FUNCTIONS.values()
            for q, o in zip(("gamma", "bias"), expected_orders(derivatives(expr, x0), "exponential"))}
    assert {("gamma", 0.5), ("gamma", 1.0), ("bias", 0.5), ("bias", 1.0)} <= seen


def test_order_in_two_dimensions():
    """A germ of dimension 2 with a full sharp: Γ = ∇Fᵀ L Lᵀ ∇F, A = ½ tr(L Lᵀ ∇²F), order 1."""
    L = np.array([[0.3, 0.1], [-0.2, 0.4]])
    f = lambda X: np.sin(X[0] * X[1]) + np.exp(0.5 * X[1])  # noqa: E731
    x = np.array([0.4, -0.3])
    u, v = sp.symbols("u v", real=True)
    F = sp.sin(u * v) + sp.exp(v / 2)
    grad = np.array([float(sp.diff(F, w).subs({u: x[0], v: x[1]})) for w in (u, v)])
    H = np.array([[float(sp.diff(F, a, b).subs({u: x[0], v: x[1]})) for b in (u, v)] for a in (u, v)])
    C = L @ L.T
    r = lim.emergence(f, lim.additive(sharp=L), at=x, scales=SYMMETRIC)
    check(r.gamma_order, 1.0, "2-D Γ")
    check(r.bias_order, 1.0, "2-D A")
    G, A = grad @ C @ grad, 0.5 * np.sum(H * C)
    assert abs(r.gamma - G) <= 10 * r.gamma_error and r.gamma_error < 1e-9
    assert abs(r.bias - A) <= 10 * r.bias_error and r.bias_error < 1e-9     # A is small, by cancellation
