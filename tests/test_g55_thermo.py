"""errorcalculus.applications.thermo: the fluctuation table against oracles that do not use the library.

Oracles: SymPy from the equations of state (the coefficients of Landau and Lifshitz § 112; gradients and Hessians), the
explicit inverse T(P, S), V(P, S) of the ideal gas, a numerical inverse at 50 digits (mpmath) for van der Waals, the four
bias identities, and a short simulation."""

import itertools
import math
import subprocess
import sys

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus.applications import thermo

NAMES = ("T", "V", "P", "S", "E", "H", "F", "G")
GASES = {"ideal": (0.0, 0.0, 2.0, 500.0), "van der Waals": (1.0, 0.1, 2.0, 2000.0)}      # a, b, T, V
N = 1000.0


def _gas(gas, **kw):
    a, b, T, V = GASES[gas]
    eq = thermo.ideal_gas(N, **kw) if gas == "ideal" else thermo.van_der_waals(N, a=a, b=b, **kw)
    return eq, T, V


def _symbolic(gas, s0=0):
    """T, V, the eight quantities as SymPy functions of (T, V), and the point (k = 1, exact)."""
    sp = pytest.importorskip("sympy")
    T, V = sp.symbols("T V", positive=True)
    a, b, T0, V0 = (sp.nsimplify(x) for x in GASES[gas])
    n, C = sp.Integer(1000), sp.Integer(1500)
    P = n * T / (V - n * b) - a * n ** 2 / V ** 2
    S = n * sp.log(V - n * b) + C * sp.log(T) + s0
    E = C * T - a * n ** 2 / V
    return T, V, dict(zip(NAMES, (T, V, P, S, E, E + P * V, E - T * S, E + P * V - T * S))), {T: T0, V: V0}


def _close(got, exact, scale, rel=1e-12):
    assert got == pytest.approx(exact, rel=rel, abs=rel * scale)


# --- Γ -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gas", GASES)
def test_table_of_landau_and_lifshitz(gas):
    sp = pytest.importorskip("sympy")
    T, V, q, at = _symbolic(gas)
    P, S = q["P"], q["S"]
    PT, PV, ST, SV = sp.diff(P, T), sp.diff(P, V), sp.diff(S, T), sp.diff(S, V)
    dV_dT_P, C_V = -PT / PV, T * ST
    C_P = T * (ST + SV * dV_dT_P)
    dP_dV_S = PV - PT * SV / ST
    exact = {"TT": T ** 2 / C_V, "VV": -T / PV, "TV": 0, "PP": -T * dP_dV_S, "PV": -T, "PT": T ** 2 / C_V * PT,
             "SS": C_P, "ST": T, "SV": T * dV_dT_P, "SP": 0}
    eq, T0, V0 = _gas(gas)
    t = thermo.fluctuation_table(eq, T=T0, V=V0)
    for (x, y), e in exact.items():
        _close(t.covariance(x, y), float(sp.sympify(e).subs(at)), t.std(x) * t.std(y) if e == 0 else 0)
        assert t.covariance(x, y) == t.covariance(y, x)
    assert t.C_V == pytest.approx(float(C_V.subs(at)), rel=1e-14)
    assert t.C_P == pytest.approx(float(sp.simplify(C_P).subs(at)), rel=1e-13)


@pytest.mark.parametrize("gas", GASES)
def test_every_covariance_and_bias_against_gradients_and_hessians(gas):
    sp = pytest.importorskip("sympy")
    T, V, q, at = _symbolic(gas, s0=700)
    var = {T: (T / sp.diff(q["S"], T)).subs(at), V: (-T / sp.diff(q["P"], V)).subs(at)}
    grad = {n: [sp.diff(e, x).subs(at) for x in (T, V)] for n, e in q.items()}
    eq, T0, V0 = _gas(gas, entropy_constant=700.0)
    aT, aV = 0.25, -3.0
    t = thermo.fluctuation_table(eq, T=T0, V=V0, bias=(aT, aV))
    assert t.names == NAMES and t.gamma.shape == (8, 8) and t.assumed_zero_bias == ()
    for x, y in itertools.combinations_with_replacement(NAMES, 2):
        e = float(sp.N(sum(g * h * v for g, h, v in zip(grad[x], grad[y], var.values())), 40))
        _close(t.covariance(x, y), e, t.std(x) * t.std(y))
    for n, e in q.items():
        parts = [grad[n][0] * sp.nsimplify(aT), grad[n][1] * sp.nsimplify(aV),
                 *(sp.diff(e, x, 2).subs(at) * v / 2 for x, v in var.items())]
        parts = [float(sp.N(p, 40)) for p in parts]
        _close(t.bias[n], math.fsum(parts), max(map(abs, parts)), rel=1e-11)
        assert t.values[n] == pytest.approx(float(sp.N(e.subs(at), 40)), rel=1e-13)


# --- biases: the choice of the independent pair -------------------------------------------------------------------------
def test_biases_of_the_ideal_gas_closed_forms():
    eq, T, V = _gas("ideal")
    P = N * T / V
    t = thermo.fluctuation_table(eq, T=T, V=V)
    exact = {"T": 0, "V": 0, "P": P / N, "S": -1, "E": 0, "H": 0, "F": 0, "G": 0}
    for n, e in exact.items():
        assert t.bias[n] == pytest.approx(e, rel=1e-12, abs=1e-10), n
    u = thermo.fluctuation_table(eq, T=T, V=V, independent=("P", "S"))
    exact = {"T": 0, "V": V / N, "P": 0, "S": 0, "E": 0, "H": 0, "F": -T, "G": -T}
    for n, e in exact.items():
        assert u.bias[n] == pytest.approx(e, rel=1e-9, abs=1e-10), n
    assert np.array_equal(t.gamma, u.gamma)                  # Γ does not depend on the pair, bit for bit
    assert t.assumed_zero_bias == ("T", "V") and u.assumed_zero_bias == ("P", "S")


def test_pressure_and_entropy_as_variables_ideal_gas_explicit_inverse():
    sp = pytest.importorskip("sympy")
    p, s = sp.symbols("p s", positive=True)
    n, C = sp.Integer(1000), sp.Integer(1500)
    # S = n log V + C log T, V = nT/P  ⟹  (n + C) log T = S − n log(n/P)
    T = sp.exp((s - n * sp.log(n / p)) / (n + C))
    V = n * T / p
    eq, T0, V0 = _gas("ideal")
    bP, bS = 0.01, 2.0
    t = thermo.fluctuation_table(eq, T=T0, V=V0, independent=("P", "S"), bias=(bP, bS))
    at = {p: 4, s: n * sp.log(500) + C * sp.log(2)}
    var = {p: t.covariance("P", "P"), s: t.covariance("S", "S")}
    for name, f in (("T", T), ("V", V), ("P", p), ("S", s)):
        parts = [sp.N((sp.diff(f, p) * bP).subs(at), 30), sp.N((sp.diff(f, s) * bS).subs(at), 30),
                 *(sp.N(sp.diff(f, x, 2).subs(at), 30) * v / 2 for x, v in var.items())]
        parts = [float(x) for x in parts]
        _close(t.bias[name], math.fsum(parts), max(map(abs, parts)), rel=1e-10)


def test_pressure_and_entropy_as_variables_van_der_waals_numerical_inverse():
    mp = pytest.importorskip("mpmath")
    with mp.workdps(50):
        a, b, T0, V0 = mp.mpf(1), mp.mpf(1) / 10, mp.mpf(2), mp.mpf(2000)

        def P(T, V):
            return 1000 * T / (V - 1000 * b) - a * 10 ** 6 / V ** 2

        def S(T, V):
            return 1000 * mp.log(V - 1000 * b) + 1500 * mp.log(T)

        P0, S0 = P(T0, V0), S(T0, V0)

        def inverse(p, s):
            return mp.findroot(lambda T, V: (P(T, V) - p, S(T, V) - s), (T0, V0), tol=mp.mpf(10) ** -80)

        dP_dV, dP_dT = mp.diff(lambda v: P(T0, v), V0), 1000 / (V0 - 1000 * b)
        var_P = -T0 * (dP_dV - T0 * dP_dT ** 2 / 1500)       # −kT (∂P/∂V)_S
        var_S = 1500 - T0 * dP_dT ** 2 / dP_dV               # k C_P
        h, bias = mp.mpf(10) ** -12, [0, 0]
        for (dp, ds), v in (((h * P0, 0), var_P), ((0, h * S0), var_S)):
            plus, minus = inverse(P0 + dp, S0 + ds), inverse(P0 - dp, S0 - ds)
            for i, x0 in enumerate((T0, V0)):
                bias[i] += (plus[i] + minus[i] - 2 * x0) / (dp + ds) ** 2 * v / 2
        exact = [float(x) for x in bias]
    eq, T, V = _gas("van der Waals")
    t = thermo.fluctuation_table(eq, T=T, V=V, independent=("P", "S"))
    assert t.bias["T"] == pytest.approx(exact[0], rel=1e-9) and t.bias["V"] == pytest.approx(exact[1], rel=1e-9)
    assert abs(t.bias["T"]) > 1e-5                           # zero for the ideal gas only
    _close(t.bias["P"], 0, t.values["P"] / N)
    _close(t.bias["S"], 0, 1.0)


@pytest.mark.parametrize("gas", GASES)
@pytest.mark.parametrize("pair", [("T", "V"), ("P", "S")])
def test_the_four_bias_identities(gas, pair):
    eq, T, V = _gas(gas, entropy_constant=-300.0)
    t = thermo.fluctuation_table(eq, T=T, V=V, independent=pair, bias=(0.01, -0.3))
    A, P, S, kT = t.bias, t.values["P"], t.values["S"], T
    for name, terms in {"E": (T * A["S"], -P * A["V"], kT), "H": (T * A["S"], V * A["P"]),
                        "F": (-S * A["T"], -P * A["V"]), "G": (-S * A["T"], V * A["P"], -kT)}.items():
        _close(A[name], math.fsum(terms), max(map(abs, (*terms, S * A["T"], kT))), rel=1e-11)


def test_simulation_of_the_independent_pair():
    """T and V drawn normal and independent, their standard deviations scaled by ε, in antithetic pairs: the covariances
    divided by ε² tend to Γ and the mean displacements divided by ε² to A."""
    eq, T0, V0 = _gas("van der Waals")
    t = thermo.fluctuation_table(eq, T=T0, V=V0)
    eps, M = 0.1, 200_000
    z = np.random.default_rng(20261222).standard_normal((2, M))

    def eight(T, V):
        P = N * T / (V - 0.1 * N) - N * N / V ** 2
        S = N * np.log(V - 0.1 * N) + 1.5 * N * np.log(T)
        E = 1.5 * N * T - N * N / V
        return np.array([T, V, P, S, E, E + P * V, E - T * S, E + P * V - T * S])

    dT, dV = eps * t.std("T") * z[0], eps * t.std("V") * z[1]
    zero = eight(np.array([T0]), np.array([V0]))
    plus, minus = eight(T0 + dT, V0 + dV) - zero, eight(T0 - dT, V0 - dV) - zero
    odd, even = (plus - minus) / (2 * eps), (plus + minus) / (2 * eps ** 2)
    for i, x in enumerate(NAMES):
        for j, y in enumerate(NAMES[: i + 1]):
            products = odd[i] * odd[j]
            tol = 5 * products.std() / math.sqrt(M) + 1e-3 * t.std(x) * t.std(y)
            assert abs(products.mean() - t.covariance(x, y)) <= tol, (x, y)
        tol = 5 * even[i].std() / math.sqrt(M) + 1e-3 * abs(even[i]).mean() + 1e-9 * abs(zero[i, 0])
        assert abs(even[i].mean() - t.bias[x]) <= tol, x


# --- units and constants ------------------------------------------------------------------------------------------------
def test_units_and_additive_constants():
    k, n = 1.380649e-23, 6.0e23
    t = thermo.fluctuation_table(thermo.ideal_gas(n, k=k), T=300.0, V=0.025)
    assert t.covariance("P", "V") == pytest.approx(-k * 300.0, rel=1e-12)
    assert t.covariance("S", "T") == pytest.approx(k * 300.0, rel=1e-12)
    assert t.covariance("S", "S") == pytest.approx(2.5 * n * k * k, rel=1e-12)
    assert t.bias["S"] == pytest.approx(-k, rel=1e-12)
    base, T, V = _gas("van der Waals")
    moved, _, _ = _gas("van der Waals", entropy_constant=5000.0, energy_constant=-1e4)
    t, u = (thermo.fluctuation_table(e, T=T, V=V) for e in (base, moved))
    assert np.allclose(t.gamma[:6, :6], u.gamma[:6, :6], rtol=1e-12, atol=1e-9)
    assert u.covariance("F", "F") > 1.1 * t.covariance("F", "F")
    assert u.values["E"] - t.values["E"] == pytest.approx(-1e4, rel=1e-12)
    # dF = −S dT − P dV
    exact = u.values["S"] ** 2 * u.covariance("T", "T") + u.values["P"] ** 2 * u.covariance("V", "V")
    assert u.covariance("F", "F") == pytest.approx(exact, rel=1e-12)


def test_readings():
    eq, T, V = _gas("van der Waals")
    t = thermo.fluctuation_table(eq, T=T, V=V)
    assert t.std("P") == pytest.approx(math.sqrt(t.covariance("P", "P")), rel=1e-14)
    assert t.correlation("T", "V") == 0 and t.correlation("S", "S") == pytest.approx(1, rel=1e-14)
    z = t.quantities["P"] * t.quantities["V"] / t.quantities["T"]            # the quantities go on
    assert z.gamma > 0 and math.isfinite(z.bias)
    assert str(t).splitlines()[-1] == "biases declared for T and V (assumed zero: T, V)" and len(str(t).splitlines()) == 10
    with pytest.raises(ValueError):
        t.gamma[0, 0] = 1.0
    with pytest.raises(TypeError):
        t.bias["T"] = 1.0
    with pytest.raises(ec.InputError, match="unknown quantity"):
        t.covariance("T", "U")


# --- refusals -----------------------------------------------------------------------------------------------------------
def test_unstable_and_critical_states_are_refused():
    a, b = 1.0, 0.1
    eq = thermo.van_der_waals(N, a=a, b=b)
    T_c, V_c = 8 * a / (27 * b), 3 * N * b
    with pytest.raises(thermo.StabilityError, match="cannot be told from 0"):
        thermo.fluctuation_table(eq, T=T_c, V=V_c)
    with pytest.raises(thermo.StabilityError, match="cannot be told from 0"):
        thermo.fluctuation_table(eq, T=T_c * (1 + 1e-12), V=V_c)             # a slope of a few hundred ulps
    with pytest.raises(thermo.StabilityError, match=r"\(∂P/∂V\)_T = .* is positive"):
        thermo.fluctuation_table(eq, T=0.9 * T_c, V=V_c)
    near = thermo.fluctuation_table(eq, T=1.001 * T_c, V=V_c)                # stable: the variance grows as 1/(T − T_c)
    assert near.covariance("V", "V") > 100 * thermo.fluctuation_table(eq, T=2 * T_c, V=V_c).covariance("V", "V")
    with pytest.raises(ec.DomainError, match="excluded volume"):
        thermo.fluctuation_table(eq, T=1.0, V=N * b)
    negative = thermo.EquationsOfState(lambda T, V: N * T / V, lambda T, V: N * ec.log(V) - N * ec.log(T),
                                       lambda T, V: -N * T + 0 * V)
    with pytest.raises(thermo.StabilityError, match="C_V"):
        thermo.fluctuation_table(negative, T=1.0, V=1.0)
    assert issubclass(thermo.StabilityError, ec.DomainError)


@pytest.mark.parametrize("wrong, relation", [
    (dict(energy=lambda T, V: 1.4 * N * T), r"∂E/∂T"),
    (dict(pressure=lambda T, V: 1.1 * N * T / V), r"∂S/∂V\)_T = \(∂P/∂T"),
    (dict(energy=lambda T, V: 1.5 * N * T - 1.0 / V * N * N), r"∂E/∂V"),
])
def test_inconsistent_equations_are_refused(wrong, relation):
    right = dict(pressure=lambda T, V: N * T / V, entropy=lambda T, V: N * ec.log(V) + 1.5 * N * ec.log(T),
                 energy=lambda T, V: 1.5 * N * T)
    thermo.fluctuation_table(thermo.EquationsOfState(**right), T=2.0, V=500.0)
    with pytest.raises(thermo.InconsistentEquationsError, match=relation):
        thermo.fluctuation_table(thermo.EquationsOfState(**{**right, **wrong}), T=2.0, V=500.0)
    assert issubclass(thermo.InconsistentEquationsError, ec.InputError)


def test_invalid_arguments():
    eq = thermo.ideal_gas(N)
    for kw in (dict(T=0.0, V=1.0), dict(T=1.0, V=-1.0), dict(T=math.nan, V=1.0), dict(T=1.0, V=1j),
               dict(T=1.0, V=1.0, independent=("T", "P")), dict(T=1.0, V=1.0, independent="TV"),
               dict(T=1.0, V=1.0, bias=0.1), dict(T=1.0, V=1.0, bias=(0.1,)), dict(T=1.0, V=1.0, bias=(0.1, math.inf))):
        with pytest.raises(ec.InputError):
            thermo.fluctuation_table(eq, **kw)
    with pytest.raises(ec.InputError):
        thermo.fluctuation_table("ideal", T=1.0, V=1.0)
    for make in (lambda: thermo.ideal_gas(0), lambda: thermo.ideal_gas(N, k=-1.0), lambda: thermo.ideal_gas(N, C_V=0),
                 lambda: thermo.van_der_waals(N, a=-1.0, b=0.1), lambda: thermo.EquationsOfState(1, 2, 3)):
        with pytest.raises(ec.InputError):
            make()
    constant = thermo.EquationsOfState(lambda T, V: 1.0, eq.entropy, eq.energy)
    with pytest.raises(ec.InputError, match="pressure"):
        thermo.fluctuation_table(constant, T=1.0, V=1.0)
    with pytest.raises(ec.InputError, match="range of the floats"):
        thermo.fluctuation_table(eq, T=1e-170, V=1.0)


def test_public_names_and_import():
    assert set(thermo.__all__) == {"EquationsOfState", "ideal_gas", "van_der_waals", "fluctuation_table",
                                   "FluctuationTable", "StabilityError", "InconsistentEquationsError"}
    assert all(getattr(thermo, n).__doc__ for n in thermo.__all__)
    path = next(iter(ec.__path__))
    code = (f"import sys; sys.path.insert(0, {str(path)!r} + '/..'); import errorcalculus; "
            "assert not [m for m in sys.modules if m.startswith('errorcalculus.applications')]")
    subprocess.run([sys.executable, "-c", code], check=True)
