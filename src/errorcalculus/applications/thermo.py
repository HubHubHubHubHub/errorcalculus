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

Units are free but must be coherent; Boltzmann's constant k belongs to the equations of state (1 by default). The
fluctuations of F and G depend on the constant of the entropy: they mean something only with an absolute entropy. In
S = Nk log V + C_V log T + constant, a change of the units of V or T changes that constant, hence F and G.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from .._array import QuantityArray
from .._core import Model, Quantity, _finite_real, covariance_matrix
from .._functions import log
from .._real import unmasked
from ..errors import DomainError, InputError, NonFiniteError

__all__ = ["EquationsOfState", "ideal_gas", "van_der_waals", "fluctuation_table", "FluctuationTable",
           "StabilityError", "InconsistentEquationsError"]

NAMES = ("T", "V", "P", "S", "E", "H", "F", "G")
_PAIRS = (("T", "V"), ("P", "S"))
_CONSISTENCY = 1e-6      # relative mismatch of a thermodynamic relation above which the equations of state are refused
_FLAT = 1e-10            # |(∂P/∂V)_T| below _FLAT·max(|P|, T|(∂P/∂T)_V|)/V is refused: it may be a rounding residue


class StabilityError(DomainError):
    """The state is not thermodynamically stable (C_V ≤ 0, or (∂P/∂V)_T ≥ 0), or (∂P/∂V)_T is too small to
    be told from 0 (a critical point, the edge of the spinodal): the Gaussian theory of fluctuations does not apply."""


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

    ``pressure``, ``entropy`` and ``energy`` are the functions P(T, V), S(T, V) and E(T, V), written with the operations
    and the functions of ``errorcalculus`` (they receive quantities). They must satisfy dE = T dS − P dV;
    :func:`fluctuation_table` checks it at its point. ``k`` is Boltzmann's constant in their units.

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
    ``entropy_constant``, which depends on the units of V and T (see :func:`fluctuation_table`).
    """
    return van_der_waals(N, a=0.0, b=0.0, C_V=C_V, k=k, entropy_constant=entropy_constant,
                         energy_constant=energy_constant)


def van_der_waals(N, *, a, b, C_V=None, k=1.0, entropy_constant=0.0, energy_constant=0.0) -> EquationsOfState:
    """N molecules of a van der Waals gas: P = NkT/(V − Nb) − aN²/V², S = Nk log(V − Nb) + C_V log T + constant,
    E = C_V T − aN²/V + constant, with a constant heat capacity ``C_V`` (3Nk/2 by default). The fluctuations of F and G
    depend on ``entropy_constant``, as for :func:`ideal_gas`. The three functions also accept real numbers and
    arrays of them."""
    N, k = _positive(N, "N"), _positive(k, "k")
    a, b = _nonnegative(a, "a"), _nonnegative(b, "b")
    C = 1.5 * N * k if C_V is None else _positive(C_V, "C_V")
    s0, e0 = _finite_real(entropy_constant, "entropy_constant"), _finite_real(energy_constant, "energy_constant")
    gas = _Gas(N * k, N * b, a * N * N, C, s0, e0)
    if not all(map(math.isfinite, (gas.Nk, gas.Nb, gas.aN2, C))) or not (gas.Nk and C):
        raise InputError("N k, N b, a N² or C_V leaves the range of the floats: choose other units")
    return EquationsOfState(gas.pressure, gas.entropy, gas.energy, k=k)


@dataclass(frozen=True)
class _Gas:
    """The van der Waals equations of state (a class of the module, so that they can be pickled)."""

    Nk: float
    Nb: float
    aN2: float
    C: float
    s0: float
    e0: float

    def volumes(self, V):
        """V, a number or an array being converted to floats (V² overflows in integers), and V − N b > 0."""
        if isinstance(V, (Quantity, QuantityArray)):
            v = V.value if isinstance(V, Quantity) else V.values
        else:
            v = V = np.asarray(unmasked(V), dtype=float)[()]
        if not np.all(v > self.Nb):
            raise DomainError(f"V = {v!r} must exceed the excluded volume N b = {self.Nb!r}")
        return V, V - self.Nb if self.Nb else V

    def pressure(self, T, V):
        V, free = self.volumes(V)
        P = self.Nk * T / free
        return P - self.aN2 / (V * V) if self.aN2 else P

    def entropy(self, T, V):
        return self.Nk * log(self.volumes(V)[1]) + self.C * log(T) + self.s0

    def energy(self, T, V):
        V, _ = self.volumes(V)
        E = self.C * T + self.e0
        if self.aN2:
            return E - self.aN2 / V
        if isinstance(V, Quantity):
            return E
        return E + (0.0 * V if isinstance(V, QuantityArray) else np.zeros(np.shape(V)))      # of the shape of V


@dataclass(frozen=True, eq=False)
class FluctuationTable:
    """The fluctuations of T, V, P, S, E, H = E + PV, F = E − TS and G = H − TS (made by :func:`fluctuation_table`).

    Attributes
    ----------
    names : tuple of str
        The order of the rows and columns of ``gamma``: T, V, P, S, E, H, F, G.
    values : Mapping[str, float]
        The value of each quantity at the mean point.
    bias : Mapping[str, float]
        The bias A of each quantity.
    gamma : numpy.ndarray
        The 8 × 8 matrix Γ[X, Y] (read-only). An entry that vanishes in theory, such as Γ[S, P], can be a rounding
        residue, small against √(Γ[X] Γ[Y]); so can a bias.
    C_V : float
        The heat capacity at constant volume.
    C_P : float
        The heat capacity at constant pressure.
    independent : tuple of str
        The pair whose biases are declared.
    assumed_zero_bias : tuple of str
        The members of the pair whose bias was taken as 0 because none was given. For ("P", "S") only the table says it:
        the ``quantities`` then carry the biases of T and V deduced from this assumption as declared ones.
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

    def __getstate__(self):                                  # a mapping proxy cannot be pickled, nor copied in depth
        return {k: dict(v) if isinstance(v, MappingProxyType) else v for k, v in self.__dict__.items()}

    def __setstate__(self, state):
        self.__dict__.update({k: MappingProxyType(v) if isinstance(v, dict) else _read_only(v) if k == "gamma" else v
                              for k, v in state.items()})

    def _index(self, name) -> int:
        if not isinstance(name, str) or name not in self.names:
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
        self._index(x), self._index(y)
        X, Y = self.quantities[x], self.quantities[y]
        if not (X.std and Y.std):
            raise InputError(f"the correlation of {x} and {y} is undefined: {x if not X.std else y} has no fluctuation")
        sx, sy = X.sharp, Y.sharp                            # the sharps are scaled first: no product underflows
        return math.fsum((sx[n] / X.std) * (sy[n] / Y.std) for n in ("T", "V") if n in sx and n in sy)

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


def _read_only(a: np.ndarray) -> np.ndarray:
    """A copy of a matrix of floats on an immutable buffer."""
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype=float).reshape(a.shape)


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
    independent : tuple of str
        ("T", "V") or ("P", "S"), the pair whose biases are declared: the two pairs that the theory gives as
        uncorrelated. Γ does not depend on this choice; the biases do, because a zero bias is not preserved by a change
        of variables.
    bias : tuple of float, optional
        The biases of the two members of ``independent``. Without it they are taken as 0, and named in
        ``assumed_zero_bias``: the Gaussian theory does not give them.

    Notes
    -----
    Adding a constant to the energy changes no fluctuation. Adding a constant to the entropy changes those of F and G,
    since dF = −S dT − P dV: they mean something only with an absolute entropy (a change of the units of V or T in
    log V or log T is such a constant).

    For every body, the biases satisfy A[E] = T A[S] − P A[V] + kT, A[H] = T A[S] + V A[P],
    A[F] = −S A[T] − P A[V] and A[G] = −S A[T] + V A[P] − kT.

    Near the edge of stability, (∂P/∂V)_T is a small difference of large terms: its relative rounding error, which is
    that of Γ[V], grows as it vanishes (about 1e-7 where the slope is 1e-9 of its terms).

    Raises
    ------
    StabilityError
        C_V ≤ 0, or (∂P/∂V)_T ≥ 0, or (∂P/∂V)_T of modulus at most 1e-10 times the larger of P/V and T(∂P/∂T)_V/V (in
        modulus): near a critical point it could then be a rounding residue. A body whose slope is that small without any
        cancellation (a pressure that hardly depends on V) is refused too. Where P and (∂P/∂T)_V both vanish, only a
        slope that is not negative is refused.
    InconsistentEquationsError
        One of (∂E/∂T)_V = T(∂S/∂T)_V, (∂S/∂V)_T = (∂P/∂T)_V, (∂E/∂V)_T = T(∂S/∂V)_T − P fails at the point by more
        than 1e-6 of its largest term, or of the scale r = √(−(∂S/∂T)_V (∂P/∂V)_T) for the second and T r for the third
        (where the terms vanish, as at a maximum of density). A smaller inconsistency is not seen.
    InputError
        An argument is not valid, or a variance or a heat capacity leaves the range of the floats.
    NonFiniteError
        A covariance or a bias overflows.
    """
    if not isinstance(equations, EquationsOfState):
        raise InputError(f"equations must be an EquationsOfState, got {type(equations).__name__}")
    T, V = _positive(T, "T"), _positive(V, "V")
    pair = tuple(independent) if isinstance(independent, (tuple, list)) else independent
    if not isinstance(pair, tuple) or not all(isinstance(n, str) for n in pair) or pair not in _PAIRS:
        raise InputError(f"independent must be ('T', 'V') or ('P', 'S'), the uncorrelated pairs, got {independent!r}")
    given = (None, None)
    if bias is not None:
        if not isinstance(bias, (tuple, list, np.ndarray)) or getattr(bias, "ndim", 1) == 0 or len(bias) != 2:
            raise InputError(f"bias must be a pair: the biases of {pair[0]} and {pair[1]}")
        given = tuple(_finite_real(b, f"the bias of {n}") for b, n in zip(bias, pair))

    # first derivatives at the point: the sharps of a model with unit errors
    k = equations.k
    q = _evaluate(equations, T, V, 1.0, 1.0, 1)
    P = q["P"].value
    (P_T, P_V), (S_T, S_V), (E_T, E_V) = ((q[n].sharp.get("T", 0.0), q[n].sharp.get("V", 0.0)) for n in "PSE")
    _check_relation(E_T, T * S_T, (E_T, T * S_T), "(∂E/∂T)_V = T (∂S/∂T)_V")
    scale = math.sqrt(abs(S_T)) * math.sqrt(abs(P_V))        # P_T/scale = √(C_P/C_V − 1)
    _check_relation(S_V, P_T, (S_V, P_T, scale), "(∂S/∂V)_T = (∂P/∂T)_V")
    _check_relation(E_V, T * S_V - P, (E_V, T * S_V, P, T * scale), "(∂E/∂V)_T = T (∂S/∂V)_T − P")
    C_V = T * S_T
    if not C_V > 0:
        raise StabilityError(f"unstable state: C_V = T (∂S/∂T)_V = {C_V!r} is not positive")
    if abs(P_V) <= _FLAT * max(abs(P), T * abs(P_T)) / V:
        raise StabilityError(f"(∂P/∂V)_T = {P_V!r} is too small against P/V and T (∂P/∂T)_V/V to be told from 0 at this "
                             "state (critical point, edge of the spinodal, or a pressure that hardly depends on V): "
                             "the fluctuation of the volume diverges there in the Gaussian theory")
    if P_V > 0:
        raise StabilityError(f"unstable state: (∂P/∂V)_T = {P_V!r} is positive")
    var_T, var_V, C_P = k * T * T / C_V, k * T / -P_V, C_V - T * P_T * (P_T / P_V)
    if not (0 < var_T < math.inf and 0 < var_V < math.inf and C_V < math.inf and C_P < math.inf):
        raise InputError(f"the variances of T and V, {var_T!r} and {var_V!r}, or the heat capacities, {C_V!r} and "
                         f"{C_P!r}, leave the range of the floats: choose other units")

    q = _evaluate(equations, T, V, var_T, var_V, 2, given if pair == ("T", "V") else (0.0, 0.0))
    if pair == ("P", "S"):
        # A[X] = X_T A[T] + X_V A[V] + (curvature part): solve for (A[T], A[V]). The determinant is
        # (∂P/∂T)² − (∂P/∂V)(∂S/∂T) > 0 at a stable state. The unknowns are A[T]/T and A[V]/V and each equation is
        # divided by its largest coefficient, so that no product leaves the floats.
        r_P, r_S = (0.0 if b is None else b for b in given)
        a, b, c, d = P_T * T, P_V * V, S_T * T, S_V * V
        p, s = max(abs(a), abs(b)), max(abs(c), abs(d))
        a, b, c, d, r_P, r_S = a / p, b / p, c / s, d / s, (r_P - q["P"].bias) / p, (r_S - q["S"].bias) / s
        det = a * d - b * c
        given = (r_P * d - b * r_S) / det * T, (a * r_S - c * r_P) / det * V
        if not all(map(math.isfinite, given)):
            raise NonFiniteError("the biases of T and V deduced from those of P and S overflow")
        q = _evaluate(equations, T, V, var_T, var_V, 2, given)
    q["H"] = q["E"] + q["P"] * q["V"]
    TS = q["T"] * q["S"]
    q["F"], q["G"] = q["E"] - TS, q["H"] - TS
    gamma = covariance_matrix([q[n] for n in NAMES])
    if any(q[n].sharp and gamma[i, i] < np.finfo(float).tiny for i, n in enumerate(NAMES)):
        raise InputError("a variance of the table is below the range of the floats: choose other units")
    gamma = _read_only(gamma)
    return FluctuationTable(names=NAMES, values=MappingProxyType({n: q[n].value for n in NAMES}), gamma=gamma,
                            bias=MappingProxyType({n: q[n].bias for n in NAMES}), C_V=C_V,
                            C_P=C_P, independent=pair,
                            assumed_zero_bias=() if bias is not None else pair,
                            quantities=MappingProxyType({n: q[n] for n in NAMES}))
