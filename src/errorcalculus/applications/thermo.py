"""Thermodynamic fluctuations of a body at equilibrium, as an error calculus (provisional API).

In the Gaussian theory of fluctuations (Landau and Lifshitz, *Statistical Physics*, Part 1, § 112), the temperature T
and the volume V of a small part of a body, with a fixed number of particles, fluctuate independently, with

    ⟨ΔT²⟩ = kT²/C_V,    ⟨ΔV²⟩ = −kT (∂V/∂P)_T,

and every other quantity follows at first order from the equations of state. :func:`fluctuation_table` declares T and V
with these error variances and propagates them: the variances and covariances are Γ, the biases are A.

What the table is not. Γ is the covariance at first order, at the mean point: it is not the exact covariance of a body
of few particles. The theory gives no bias: the biases of the table are those that follow from the biases declared for
the chosen pair of independent variables, by the curvature of the equations of state. A metastable state (between the
coexistence curve and the spinodal) is locally stable: it is described as such, and nothing reports it. Close to a
critical point the variance of V grows without bound: compare √Γ[V] with V before using the first order.

Units are free but must be coherent; Boltzmann's constant k belongs to the equations of state (1 by default).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from .._core import Model, Quantity, _finite_real, covariance_matrix
from .._functions import log
from ..errors import DomainError, InputError

__all__ = ["EquationsOfState", "ideal_gas", "van_der_waals", "fluctuation_table", "FluctuationTable",
           "StabilityError", "InconsistentEquationsError"]

NAMES = ("T", "V", "P", "S", "E", "H", "F", "G")
_PAIRS = (("T", "V"), ("P", "S"))
_CONSISTENCY = 1e-6      # relative mismatch of a thermodynamic relation above which the equations of state are refused
_FLAT = 1e-10            # |(∂P/∂V)_T| below _FLAT·max(|P|, T|(∂P/∂T)_V|)/V is not told from 0


class StabilityError(DomainError):
    """The state is not thermodynamically stable (C_V ≤ 0, or (∂P/∂V)_T ≥ 0), or (∂P/∂V)_T cannot be told from 0 (a
    critical point, the edge of the spinodal): the Gaussian theory of fluctuations does not apply."""


class InconsistentEquationsError(InputError):
    """The equations of state P, S and E contradict each other at the point: dE = T dS − P dV, or the Maxwell relation
    (∂S/∂V)_T = (∂P/∂T)_V, does not hold."""


def _positive(x, what: str) -> float:
    v = _finite_real(x, what)
    if v <= 0:
        raise InputError(f"{what} must be positive, got {v!r}")
    return v


def _nonnegative(x, what: str) -> float:
    v = _finite_real(x, what)
    if v < 0:
        raise InputError(f"{what} must be non-negative, got {v!r}")
    return v


@dataclass(frozen=True)
class EquationsOfState:
    """The equations of state of a body with a fixed number of particles, in the variables (T, V).

    Parameters
    ----------
    pressure, entropy, energy : callable
        P(T, V), S(T, V) and E(T, V), written with the operations and the functions of :mod:`errorcalculus` (they
        receive quantities). They must satisfy dE = T dS − P dV; :func:`fluctuation_table` checks it at its point.
    k : float
        Boltzmann's constant in the units of the equations of state.

    The biases need the second derivatives of P, S and E, which the propagation gives; a free energy F(T, V) alone would
    ask for its third derivatives, and is not accepted.
    """

    pressure: Callable
    entropy: Callable
    energy: Callable
    k: float = field(default=1.0, kw_only=True)

    def __post_init__(self):
        for what in ("pressure", "entropy", "energy"):
            if not callable(getattr(self, what)):
                raise InputError(f"{what} must be a function of (T, V)")
        object.__setattr__(self, "k", _positive(self.k, "k"))


def ideal_gas(N, *, C_V=None, k=1.0, entropy_constant=0.0, energy_constant=0.0) -> EquationsOfState:
    """N molecules of an ideal gas of constant heat capacity: P = NkT/V, S = Nk log V + C_V log T + constant,
    E = C_V T + constant.

    ``C_V`` is the heat capacity of the whole body, 3Nk/2 (monatomic) by default. The fluctuations of F and G depend on
    ``entropy_constant`` (see :func:`fluctuation_table`).
    """
    return van_der_waals(N, a=0.0, b=0.0, C_V=C_V, k=k, entropy_constant=entropy_constant,
                         energy_constant=energy_constant)


def van_der_waals(N, *, a, b, C_V=None, k=1.0, entropy_constant=0.0, energy_constant=0.0) -> EquationsOfState:
    """N molecules of a van der Waals gas: P = NkT/(V − Nb) − aN²/V², S = Nk log(V − Nb) + C_V log T + constant,
    E = C_V T − aN²/V + constant, with a constant heat capacity ``C_V`` (3Nk/2 by default)."""
    N, k = _positive(N, "N"), _positive(k, "k")
    a, b = _nonnegative(a, "a"), _nonnegative(b, "b")
    C = 1.5 * N * k if C_V is None else _positive(C_V, "C_V")
    s0, e0 = _finite_real(entropy_constant, "entropy_constant"), _finite_real(energy_constant, "energy_constant")
    Nk, Nb, aN2 = N * k, N * b, a * N * N

    def free_volume(V):
        if not V.value > Nb:
            raise DomainError(f"van der Waals gas: V = {V.value!r} must exceed the excluded volume N b = {Nb!r}")
        return V - Nb if Nb else V

    def pressure(T, V):
        P = Nk * T / free_volume(V)
        return P - aN2 / (V * V) if aN2 else P

    def entropy(T, V):
        return Nk * log(free_volume(V)) + C * log(T) + s0

    def energy(T, V):
        E = C * T + e0
        return E - aN2 / V if aN2 else E

    return EquationsOfState(pressure, entropy, energy, k=k)


@dataclass(frozen=True, eq=False)
class FluctuationTable:
    """The fluctuations of T, V, P, S, E, H = E + PV, F = E − TS and G = H − TS (made by :func:`fluctuation_table`).

    Attributes
    ----------
    names : tuple of str
        The order of the rows and columns of ``gamma``: T, V, P, S, E, H, F, G.
    values, bias : Mapping[str, float]
        The value at the mean point and the bias A of each quantity.
    gamma : numpy.ndarray
        The 8 × 8 matrix Γ[X, Y] (read-only). An entry that vanishes in theory, such as Γ[S, P], can be a rounding
        residue, small against √(Γ[X] Γ[Y]).
    C_V, C_P : float
        The heat capacities at the point.
    independent : tuple of str
        The pair whose biases are declared.
    assumed_zero_bias : tuple of str
        The members of the pair whose bias was taken as 0 because none was given.
    quantities : Mapping[str, Quantity]
        The eight quantities themselves (second-order model): any function of them can be propagated further.
    """

    names: tuple
    values: Mapping[str, float]
    gamma: np.ndarray
    bias: Mapping[str, float]
    C_V: float
    C_P: float
    independent: tuple
    assumed_zero_bias: tuple
    quantities: Mapping[str, Quantity]

    def _index(self, name) -> int:
        if name not in self.names:
            raise InputError(f"unknown quantity {name!r}: expected one of {', '.join(self.names)}")
        return self.names.index(name)

    def covariance(self, x: str, y: str) -> float:
        """Γ[x, y], the covariance ⟨Δx Δy⟩ of the Gaussian theory."""
        return float(self.gamma[self._index(x), self._index(y)])

    def std(self, x: str) -> float:
        """√Γ[x], the root mean square fluctuation of x."""
        self._index(x)
        return self.quantities[x].std

    def correlation(self, x: str, y: str) -> float:
        """Γ[x, y]/√(Γ[x] Γ[y]); :class:`~errorcalculus.InputError` if one of them has no fluctuation."""
        c, sx, sy = self.covariance(x, y), self.std(x), self.std(y)
        if not (sx and sy):
            raise InputError(f"the correlation of {x} and {y} is undefined: {x if not sx else y} has no fluctuation")
        return c / sx / sy

    def __str__(self) -> str:
        rows = [f"{'':>2} {'value':>13} {'std':>13} {'bias':>13}"]
        rows += [f"{n:>2} {self.values[n]:>13.6g} {self.std(n):>13.6g} {self.bias[n]:>13.6g}" for n in self.names]
        given = f"biases declared for {self.independent[0]} and {self.independent[1]}"
        if self.assumed_zero_bias:
            given += f" (assumed zero: {', '.join(self.assumed_zero_bias)})"
        return "\n".join([*rows, given])


def _evaluate(eq: EquationsOfState, T: float, V: float, var_T: float, var_V: float, order: int, bias=(None, None)):
    m = Model(order=order, name="thermodynamic fluctuations")
    q = {"T": m.input(T, variance=var_T, bias=bias[0], name="T"), "V": m.input(V, variance=var_V, bias=bias[1], name="V")}
    for name, what in (("P", "pressure"), ("S", "entropy"), ("E", "energy")):
        r = getattr(eq, what)(q["T"], q["V"])
        if not isinstance(r, Quantity) or r.model is not m:
            raise InputError(f"{what}(T, V) must return a quantity computed from T and V, got {type(r).__name__}")
        q[name] = r
    return q


def _check_relation(left: float, right: float, terms: tuple, relation: str) -> None:
    if not abs(left - right) <= _CONSISTENCY * max(map(abs, terms)):
        raise InconsistentEquationsError(f"the equations of state are inconsistent at this point: {relation} does not "
                                         f"hold ({left!r} against {right!r})")


def fluctuation_table(equations: EquationsOfState, *, T, V, independent=("T", "V"), bias=None) -> FluctuationTable:
    """The error variances, covariances and biases of T, V, P, S, E, H, F, G for a body at equilibrium at (T, V).

    Parameters
    ----------
    equations : EquationsOfState
        For instance :func:`ideal_gas` or :func:`van_der_waals`.
    T, V : float
        The mean temperature and the mean volume.
    independent : ("T", "V") or ("P", "S")
        The pair whose biases are declared: the two pairs that the theory gives as uncorrelated. Γ does not depend on
        this choice; the biases do, because a zero bias is not preserved by a change of variables.
    bias : pair of float, optional
        The biases of the two members of ``independent``. Without it they are taken as 0, and named in
        ``assumed_zero_bias``: the Gaussian theory does not give them.

    Notes
    -----
    Adding a constant to the energy changes no fluctuation. Adding a constant to the entropy changes those of F and G,
    since dF = −S dT − P dV: they mean something only with an absolute entropy.

    For every body, the biases satisfy A[E] = T A[S] − P A[V] + kT, A[H] = T A[S] + V A[P],
    A[F] = −S A[T] − P A[V] and A[G] = −S A[T] + V A[P] − kT.

    Raises
    ------
    StabilityError
        C_V ≤ 0, or (∂P/∂V)_T ≥ 0 or not told from 0 (a critical point).
    InconsistentEquationsError
        The three equations of state contradict each other at the point.
    """
    if not isinstance(equations, EquationsOfState):
        raise InputError(f"equations must be an EquationsOfState, got {type(equations).__name__}")
    T, V = _positive(T, "T"), _positive(V, "V")
    pair = tuple(independent) if isinstance(independent, (tuple, list)) else independent
    if pair not in _PAIRS:
        raise InputError(f"independent must be ('T', 'V') or ('P', 'S'), the uncorrelated pairs, got {independent!r}")
    given = (None, None)
    if bias is not None:
        if not isinstance(bias, (tuple, list, np.ndarray)) or len(bias) != 2:
            raise InputError(f"bias must be a pair: the biases of {pair[0]} and {pair[1]}")
        given = tuple(_finite_real(b, f"the bias of {n}") for b, n in zip(bias, pair))

    # first derivatives at the point: the sharps of a model with unit errors
    k = equations.k
    q = _evaluate(equations, T, V, 1.0, 1.0, 1)
    P = q["P"].value
    (P_T, P_V), (S_T, S_V), (E_T, E_V) = ((q[n].sharp.get("T", 0.0), q[n].sharp.get("V", 0.0)) for n in "PSE")
    _check_relation(E_T, T * S_T, (E_T, T * S_T), "(∂E/∂T)_V = T (∂S/∂T)_V")
    _check_relation(S_V, P_T, (S_V, P_T), "(∂S/∂V)_T = (∂P/∂T)_V")
    _check_relation(E_V, T * S_V - P, (E_V, T * S_V, P), "(∂E/∂V)_T = T (∂S/∂V)_T − P")
    C_V = T * S_T
    if not C_V > 0:
        raise StabilityError(f"unstable state: C_V = T (∂S/∂T)_V = {C_V!r} is not positive")
    if abs(P_V) <= _FLAT * max(abs(P), T * abs(P_T)) / V:
        raise StabilityError(f"(∂P/∂V)_T = {P_V!r} cannot be told from 0 at this state (critical point, or edge of the "
                             "spinodal): the fluctuation of the volume diverges in the Gaussian theory")
    if P_V > 0:
        raise StabilityError(f"unstable state: (∂P/∂V)_T = {P_V!r} is positive")
    var_T, var_V = k * T * T / C_V, k * T / -P_V
    if not (0 < var_T < math.inf and 0 < var_V < math.inf):
        raise InputError(f"the variances of T and V, {var_T!r} and {var_V!r}, leave the range of the floats: choose "
                         "other units")

    q = _evaluate(equations, T, V, var_T, var_V, 2, given if pair == ("T", "V") else (0.0, 0.0))
    if pair == ("P", "S"):
        # A[X] = X_T A[T] + X_V A[V] + (curvature part): solve for (A[T], A[V]). The determinant is
        # (∂P/∂T)² − (∂P/∂V)(∂S/∂T) > 0 at a stable state.
        r_P, r_S = (0.0 if b is None else b for b in given)
        r_P, r_S = r_P - q["P"].bias, r_S - q["S"].bias
        det = P_T * S_V - P_V * S_T
        q = _evaluate(equations, T, V, var_T, var_V, 2,
                      ((r_P * S_V - P_V * r_S) / det, (P_T * r_S - S_T * r_P) / det))
    q["H"] = q["E"] + q["P"] * q["V"]
    TS = q["T"] * q["S"]
    q["F"], q["G"] = q["E"] - TS, q["H"] - TS
    gamma = covariance_matrix([q[n] for n in NAMES])
    gamma.setflags(write=False)
    return FluctuationTable(names=NAMES, values=MappingProxyType({n: q[n].value for n in NAMES}), gamma=gamma,
                            bias=MappingProxyType({n: q[n].bias for n in NAMES}), C_V=C_V,
                            C_P=C_V - T * P_T * P_T / P_V, independent=pair,
                            assumed_zero_bias=() if bias is not None else pair,
                            quantities=MappingProxyType({n: q[n] for n in NAMES}))
