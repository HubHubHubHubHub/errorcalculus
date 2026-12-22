"""errorcalculus.applications.thermo: the fluctuation table against oracles that do not use the library.

Oracles: SymPy from the equations of state (the coefficients of Landau and Lifshitz § 112; gradients and Hessians), the
explicit inverse T(P, S), V(P, S) of the ideal gas, a numerical inverse at 50 digits (mpmath) for van der Waals, the four
bias identities, and a short simulation."""

import copy
import dataclasses
import itertools
import math
import pickle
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
    with pytest.raises(thermo.StabilityError, match="to be told from 0"):
        thermo.fluctuation_table(eq, T=T_c, V=V_c)
    with pytest.raises(thermo.StabilityError, match="to be told from 0"):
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
    no_heat = thermo.EquationsOfState(lambda T, V: N * T / V, lambda T, V: N * ec.log(V) + 0 * T, lambda T, V: 0 * T)
    with pytest.raises(thermo.StabilityError, match="C_V"):
        thermo.fluctuation_table(no_heat, T=1.0, V=1.0)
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
                 lambda: thermo.van_der_waals(N, a=-1.0, b=0.1),
                 lambda: thermo.van_der_waals(N, a=1.0, b=-0.1), lambda: thermo.EquationsOfState(1, 2, 3)):
        with pytest.raises(ec.InputError):
            make()
    constant = thermo.EquationsOfState(lambda T, V: 1.0, eq.entropy, eq.energy)
    with pytest.raises(ec.InputError, match="pressure"):
        thermo.fluctuation_table(constant, T=1.0, V=1.0)
    with pytest.raises(ec.InputError, match="range of the floats"):
        thermo.fluctuation_table(eq, T=1e-170, V=1.0)


# --- thresholds, extreme scales, copies ----------------------------------------------------------------------------------
def _radiation(n):
    """n molecules with a thermal radiation (P = T⁴/3) that supplies almost all the pressure, at T = V = 1."""
    return thermo.EquationsOfState(
        lambda T, V: n * T / V + T ** 4 / 3,
        lambda T, V: n * ec.log(V) + 1.5 * n * ec.log(T) + 4 * T ** 3 * V / 3,
        lambda T, V: 1.5 * n * T + T ** 4 * V)


def test_the_threshold_of_a_flat_isotherm():
    # max(|P|, T|P_T|)/V = 4/3 at T = V = 1: the slope −n is refused below 1.33e-10
    t = thermo.fluctuation_table(_radiation(1.5e-10), T=1.0, V=1.0)
    assert t.covariance("V", "V") == pytest.approx(1 / 1.5e-10, rel=1e-12)
    with pytest.raises(thermo.StabilityError, match="hardly depends on V"):
        thermo.fluctuation_table(_radiation(1.2e-10), T=1.0, V=1.0)
    # the threshold is relative to P/V: the same body cut in pieces of volume 1e-6 is accepted or refused alike
    for n, refused in ((1.5e-10, False), (1.2e-10, True)):
        eq = thermo.EquationsOfState(lambda T, V: n * 1e-6 * T / V + T ** 4 / 3,
                                     lambda T, V: n * 1e-6 * (ec.log(V) + 1.5 * ec.log(T)) + 4 * T ** 3 * V / 3,
                                     lambda T, V: 1.5e-6 * n * T + T ** 4 * V)
        if refused:
            with pytest.raises(thermo.StabilityError):
                thermo.fluctuation_table(eq, T=1.0, V=1e-6)
        else:
            assert thermo.fluctuation_table(eq, T=1.0, V=1e-6).covariance("V", "V") == pytest.approx(1e-6 / n, rel=1e-9)
    # a constant pressure, E = −V: P alone gives the scale
    for n, refused in ((1.2e-10, False), (0.8e-10, True)):
        eq = thermo.EquationsOfState(lambda T, V: n * T / V + 1.0, lambda T, V: n * ec.log(V) + 1.5 * ec.log(T),
                                     lambda T, V: 1.5 * T - V)
        if refused:
            with pytest.raises(thermo.StabilityError):
                thermo.fluctuation_table(eq, T=1.0, V=1.0)
        else:
            thermo.fluctuation_table(eq, T=1.0, V=1.0)
    # P = 0 there: T·(∂P/∂T)_V alone gives the scale
    eq = thermo.EquationsOfState(lambda T, V: 1e-11 * (1 - V) + (T - 1), lambda T, V: 1.5 * ec.log(T) + V,
                                 lambda T, V: 1.5 * T + V - 1e-11 * (V - V * V / 2))
    with pytest.raises(thermo.StabilityError, match="hardly depends on V"):
        thermo.fluctuation_table(eq, T=1.0, V=1.0)


@pytest.mark.parametrize("size, refused", [(3e-7, False), (3e-6, True)])
def test_the_tolerance_of_the_consistency_checks(size, refused):
    good = dict(pressure=lambda T, V: N * T / V, entropy=lambda T, V: N * ec.log(V) + 1.5 * N * ec.log(T),
                energy=lambda T, V: 1.5 * N * T + 0 * V)
    for wrong in (dict(energy=lambda T, V: 1.5 * N * (1 + size) * T),                      # (∂E/∂T)_V
                  dict(pressure=lambda T, V: N * T / V + size * N * (T - 2.0) / V),        # (∂P/∂T)_V, the same P at T = 2
                  dict(energy=lambda T, V: 1.5 * N * T + size * 4.0 * V)):                 # (∂E/∂V)_T, against P = 4
        eq = thermo.EquationsOfState(**{**good, **wrong})
        if refused:
            with pytest.raises(thermo.InconsistentEquationsError):
                thermo.fluctuation_table(eq, T=2.0, V=500.0)
        else:
            thermo.fluctuation_table(eq, T=2.0, V=500.0)


def test_the_third_relation_is_judged_on_its_largest_term():
    # a cold liquid, T·S_V and P much larger than (∂E/∂V)_T = 0 for the ideal gas: rounding is not an inconsistency
    t = thermo.fluctuation_table(thermo.EquationsOfState(
        lambda T, V: N * T / V, lambda T, V: N * ec.log(V) + 1.5 * N * ec.log(T),
        lambda T, V: 1.5 * N * T + 1e-9 * V), T=0.3, V=0.7)
    assert t.C_V == pytest.approx(1500, rel=1e-14)
    # P ≫ T·S_V: a pressure at zero temperature, −dE/dV
    cold = thermo.EquationsOfState(lambda T, V: 1e8 / V ** 2 + T / V, lambda T, V: ec.log(V) + 1.5 * ec.log(T),
                                   lambda T, V: 1.5 * T + 1e8 / V + 1.0 * V)
    assert thermo.fluctuation_table(cold, T=1.0, V=1.0).covariance("P", "V") == pytest.approx(-1, rel=1e-9)


def test_a_given_heat_capacity_and_zero_biases_given():
    t = thermo.fluctuation_table(thermo.ideal_gas(N, C_V=2500.0), T=2.0, V=500.0, bias=(0.0, 0.0))
    assert t.C_V == pytest.approx(2500, rel=1e-14) and t.C_P == pytest.approx(3500, rel=1e-13)
    assert t.covariance("T", "T") == pytest.approx(4 / 2500, rel=1e-13)
    assert t.assumed_zero_bias == ()
    assert str(t).splitlines()[-1] == "biases declared for T and V"


def test_correlations_and_the_columns_of_the_text():
    eq, T, V = _gas("van der Waals")
    t = thermo.fluctuation_table(eq, T=T, V=V)
    for x, y in itertools.product(NAMES, repeat=2):
        assert t.correlation(x, y) == pytest.approx(t.covariance(x, y) / (t.std(x) * t.std(y)), rel=1e-12, abs=1e-14)
    row = str(t).splitlines()[1 + NAMES.index("P")].split()
    assert row[0] == "P" and [float(c) for c in row[1:]] == pytest.approx([t.values["P"], t.std("P"), t.bias["P"]], rel=1e-5)
    # no body has an energy without fluctuation: a table changed by hand
    still = dataclasses.replace(t, quantities={**t.quantities, "E": 0.0 * t.quantities["E"]})
    with pytest.raises(ec.InputError, match="undefined: E has no fluctuation"):
        still.correlation("P", "E")


@pytest.mark.parametrize("pair", [("T", "V"), ("P", "S")])
def test_small_units(pair):
    # k = 1e-150: Γ[S] = 2.5 k² = 2.5e-300; the 2 × 2 system for (P, S) has a determinant of order k²
    t = thermo.fluctuation_table(thermo.ideal_gas(1.0, k=1e-150), T=1.0, V=1.0, independent=pair)
    u = thermo.fluctuation_table(thermo.ideal_gas(1.0), T=1.0, V=1.0, independent=pair)
    assert t.bias["V"] == pytest.approx(u.bias["V"], rel=1e-12, abs=1e-14)
    assert t.correlation("S", "V") == pytest.approx(u.correlation("S", "V"), rel=1e-12)
    with pytest.raises(ec.InputError, match="below the range of the floats"):
        thermo.fluctuation_table(thermo.ideal_gas(1.0, k=1e-170), T=1.0, V=1.0, independent=pair)
    with pytest.raises(ec.InputError, match="range of the floats"):          # Γ[V] = V²/N alone overflows
        thermo.fluctuation_table(thermo.ideal_gas(1.0), T=1.0, V=1e160)


def test_heat_capacity_at_constant_pressure_at_extreme_scales():
    t = thermo.fluctuation_table(thermo.ideal_gas(1.0, k=1e-60), T=1e100, V=1e152)      # (∂P/∂T)² underflows
    assert t.C_P == pytest.approx(2.5e-60, rel=1e-13)
    assert t.covariance("S", "S") == pytest.approx(1e-60 * t.C_P, rel=1e-12)
    for args in (dict(N=1e200, k=1e200), dict(N=1e-200, k=1e-200)):
        with pytest.raises(ec.InputError, match="range of the floats"):
            thermo.ideal_gas(**args)


@pytest.mark.parametrize("V", [0.7, 1.0, 1.3, 2.0, 3.1, 5.3])
def test_a_maximum_of_density(V):
    """(∂P/∂T)_V = 0 at T₀ (water at 4 °C): the Maxwell relation compares rounding residues with 0 there."""
    a, T0, C = 0.1, 4.1, 1000.0
    d = 2 * a * T0 ** 3 + 5
    eq = thermo.EquationsOfState(
        lambda T, V: (a * T ** 3 - 3 * a * T0 ** 2 * T + d) / V,
        lambda T, V: 3 * a * (T - T0) * (T + T0) * ec.log(V) + C * ec.log(T),
        lambda T, V: (2 * a * T ** 3 - d) * ec.log(V) + C * T)
    t = thermo.fluctuation_table(eq, T=T0, V=V)
    assert abs(t.correlation("P", "T")) < 1e-12 and t.C_P == pytest.approx(t.C_V, rel=1e-12)
    wrong = thermo.EquationsOfState(eq.pressure, lambda T, V: eq.entropy(T, V) + 1e-3 * V, eq.energy)
    with pytest.raises(thermo.InconsistentEquationsError, match=r"∂S/∂V"):
        thermo.fluctuation_table(wrong, T=T0, V=V)


def test_equations_on_numbers_and_arrays():
    eq = thermo.van_der_waals(N, a=1.0, b=0.1)
    assert eq.pressure(2.0, 2000.0) == pytest.approx(2000 / 1900 - 0.25, rel=1e-14)
    assert np.allclose(eq.pressure(2.0, np.array([500.0, 2000.0])), [5 - 4, 2000 / 1900 - 0.25], rtol=1e-14)
    assert eq.entropy(1.0, 101.0) == 0 and eq.energy(2.0, 1000.0) == 2000.0
    exact = 2000 / 49900 - 1e6 / 50000 ** 2
    assert eq.pressure(2.0, np.array([50000], dtype=np.int32))[0] == pytest.approx(exact, rel=1e-13)       # V² in floats
    assert eq.pressure(2.0, np.int32(50000)) == pytest.approx(exact, rel=1e-13)
    assert thermo.ideal_gas(N).energy(2.0, np.array([1.0, 2.0])).tolist() == [3000.0, 3000.0]
    assert thermo.ideal_gas(N).energy(2.0, math.inf) == 3000.0
    with pytest.raises(ec.DomainError, match="excluded volume"):
        eq.energy(2.0, 50.0)
    v = ec.Model(order=2).input_array([50.0, 60.0], std=[1.0, 1.0], bias=[0.0, 0.0], name="v")
    assert thermo.ideal_gas(10.0).energy(2.0, v).values.tolist() == [30.0, 30.0]
    with pytest.raises(ec.DomainError, match="excluded volume"):
        eq.pressure(2.0, np.array([100.0, 2000.0]))


@pytest.mark.parametrize("copy_of", [copy.deepcopy, lambda o: pickle.loads(pickle.dumps(o))])
def test_tables_and_equations_can_be_copied(copy_of):
    eq, T, V = _gas("van der Waals")
    t = thermo.fluctuation_table(copy_of(eq), T=T, V=V)
    u = copy_of(t)
    assert np.array_equal(t.gamma, u.gamma) and dict(t.bias) == dict(u.bias) and str(t) == str(u)
    assert u.correlation("S", "V") == t.correlation("S", "V")
    for table in (t, u):
        with pytest.raises(ValueError):
            table.gamma.setflags(write=True)
        with pytest.raises(TypeError):
            table.values["T"] = 1.0


def test_deduced_biases_that_overflow():
    with pytest.raises(ec.NonFiniteError, match="deduced from those of P and S"):
        thermo.fluctuation_table(thermo.ideal_gas(N), T=2.0, V=500.0, independent=("P", "S"), bias=(1e308, 1e308))


def test_arrays_as_names_and_a_quantity_of_another_model():
    eq = thermo.ideal_gas(N)
    t = thermo.fluctuation_table(eq, T=2.0, V=500.0, bias=np.array([0.1, 0.2]))
    assert t.bias["T"] == pytest.approx(0.1) and t.bias["V"] == pytest.approx(0.2)
    for call in (lambda: t.covariance(np.array(["T", "V"]), "P"), lambda: t.std(np.array("T")),
                 lambda: t.correlation("T", 3),
                 lambda: thermo.fluctuation_table(eq, T=2.0, V=500.0, bias=np.array(3.0)),
                 lambda: thermo.fluctuation_table(eq, T=2.0, V=500.0, bias=(0.1, [0.1, 0.2])),
                 lambda: thermo.fluctuation_table(eq, T=2.0, V=500.0, independent=np.array(["P", "S"])),
                 lambda: thermo.fluctuation_table(eq, T=2.0, V=500.0, independent=(np.array(["P", "S"]), "S"))):
        with pytest.raises(ec.InputError):
            call()
    other = ec.Model(order=1).input(4.0, std=1.0, name="T")
    with pytest.raises(ec.InputError, match="pressure"):
        thermo.fluctuation_table(thermo.EquationsOfState(lambda T, V: other, eq.entropy, eq.energy), T=2.0, V=500.0)


def test_public_names_and_import():
    assert set(thermo.__all__) == {"EquationsOfState", "ideal_gas", "van_der_waals", "fluctuation_table",
                                   "FluctuationTable", "StabilityError", "InconsistentEquationsError"}
    assert all(getattr(thermo, n).__doc__ for n in thermo.__all__)
    path = next(iter(ec.__path__))
    code = (f"import sys; sys.path.insert(0, {str(path)!r} + '/..'); import errorcalculus; "
            "assert not [m for m in sys.modules if m.startswith('errorcalculus.applications')]")
    subprocess.run([sys.executable, "-c", code], check=True)
