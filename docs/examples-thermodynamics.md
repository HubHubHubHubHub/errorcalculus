# Examples: thermodynamic fluctuations

These examples use only the functions of this version. Units are chosen so that Boltzmann's constant is k = 1.

## Fluctuations of a body at equilibrium

In the Gaussian theory of thermodynamic fluctuations, the temperature T and the volume V of a small part of a body
fluctuate independently, with

  ⟨ΔT²⟩ = kT²/C_V,  ⟨ΔV²⟩ = −kT (∂V/∂P)_T,  ⟨ΔT ΔV⟩ = 0,

and the fluctuations of the other quantities follow at first order from the equations of state (Landau and Lifshitz,
*Statistical Physics*, Part 1, § 112). This is exactly an error calculus of order 1: T and V are two independent
inputs with these error variances, and Γ[P], Γ[S, T]… are the second moments of the fluctuations. The table that
the theory gives, for any body, is

| Moment | Value |
|---|---|
| ⟨ΔP²⟩ | −kT (∂P/∂V)_S |
| ⟨ΔP ΔV⟩ | −kT |
| ⟨ΔP ΔT⟩ | (kT²/C_V)(∂P/∂T)_V |
| ⟨ΔS²⟩ | k C_P |
| ⟨ΔS ΔT⟩ | kT |
| ⟨ΔS ΔV⟩ | kT (∂V/∂T)_P |
| ⟨ΔS ΔP⟩ | 0 |

Each line below is compared, in the tests, with the same expression computed exactly by SymPy from the equations of
state.

### Ideal gas

N molecules of a monatomic ideal gas: P = NkT/V, S = Nk log V + C_V log T + constant, C_V = 3Nk/2, C_P = 5Nk/2.

```python
import math
import errorcalculus as ec

k, N = 1.0, 1000.0
T, V = 2.0, 500.0
C_V = 1.5 * N * k

m = ec.Model(order=1)
t = m.input(T, std=math.sqrt(k * T * T / C_V), name="T")   # ⟨ΔT²⟩ = kT²/C_V
v = m.input(V, std=math.sqrt(V * V / N), name="V")         # ⟨ΔV²⟩ = −kT (∂V/∂P)_T = V²/N
p = N * k * t / v
s = N * k * ec.log(v) + C_V * ec.log(t)
print(p.gamma)            # 0.026666666666666665 = (5/3) P²/N
print(ec.gamma(p, v))     # -1.9999999999999998 = −kT
print(ec.gamma(p, t))     # 0.005333333333333333 = (kT²/C_V) Nk/V
print(s.gamma)            # 2500.0 = k C_P
print(ec.gamma(s, t))     # 2.0 = kT
print(ec.gamma(s, v))     # 500.0 = kT (∂V/∂T)_P = kV
print(ec.gamma(s, p))     # 4.440892098500626e-16, a rounding residue of 0
```

### Van der Waals gas

P = NkT/(V − Nb) − aN²/V², S = Nk log(V − Nb) + C_V log T + constant, with C_V = 3Nk/2. The error variance of V
comes from the isothermal compressibility, (∂P/∂V)_T = −NkT/(V − Nb)² + 2aN²/V³ (negative at the chosen state).

```python
k, N, a, b = 1.0, 1000.0, 1.0, 0.1
T, V = 2.0, 2000.0
C_V = 1.5 * N * k
dP_dV = -N * k * T / (V - N * b) ** 2 + 2 * a * N * N / V ** 3

m = ec.Model(order=1)
t = m.input(T, std=math.sqrt(k * T * T / C_V), name="T")
v = m.input(V, std=math.sqrt(-k * T / dP_dV), name="V")    # ⟨ΔV²⟩ = −kT (∂V/∂P)_T
p = N * k * t / (v - N * b) - a * N * N / (v * v)
s = N * k * ec.log(v - N * b) + C_V * ec.log(t)
print(p.gamma)            # 0.001346722068328716 = −kT (∂P/∂V)_S
print(ec.gamma(p, v))     # -1.999999999999999 = −kT
print(ec.gamma(p, t))     # 0.0014035087719298245 = (kT²/C_V)(∂P/∂T)_V
print(s.gamma)            # 3322.323462414578 = k C_P
print(ec.gamma(s, t))     # 2.0 = kT
print(ec.gamma(s, v))     # 3462.414578587698 = kT (∂V/∂T)_P
print(ec.gamma(s, p))     # 4.440892098500626e-16, a rounding residue of 0
```

### The whole table at once

`errorcalculus.applications.thermo` (provisional API) does these steps from the equations of state: it takes the partial
derivatives itself, checks that the equations are consistent and the state stable, and gives the covariances and the
biases of T, V, P, S, E, H = E + PV, F = E − TS and G = H − TS.

```python
from errorcalculus.applications import thermo

gas = thermo.van_der_waals(1000.0, a=1.0, b=0.1)             # k = 1 and C_V = 3Nk/2 by default
table = thermo.fluctuation_table(gas, T=2.0, V=2000.0)
print(round(table.covariance("P", "V"), 12))                 # -2.0 = −kT
print(round(table.covariance("S", "S"), 9))                  # 3322.323462415 = k C_P
print(*table.assumed_zero_bias)                              # T V
```

The theory gives no bias. T and V are uncorrelated, and so are P and S: "no bias" can be assumed of either pair, and the
two assumptions differ, because the equations of state are curved. Γ is the same for both. For the ideal gas:

```python
ideal = thermo.ideal_gas(1000.0)
tv = thermo.fluctuation_table(ideal, T=2.0, V=500.0)                             # A[T] = A[V] = 0
ps = thermo.fluctuation_table(ideal, T=2.0, V=500.0, independent=("P", "S"))     # A[P] = A[S] = 0
print(round(tv.bias["S"], 9), round(tv.bias["P"], 9))        # -1.0 0.004: −k and P/N
print(round(ps.bias["V"], 9), round(ps.bias["F"], 9))        # 0.5 -2.0: V/N and −kT
```

Whatever the body and the biases of the pair, the relations Γ[S, T] = kT and Γ[P, V] = −kT, with dE = T dS − P dV, give

  A[E] = T A[S] − P A[V] + kT,  A[H] = T A[S] + V A[P],  A[F] = −S A[T] − P A[V],  A[G] = −S A[T] + V A[P] − kT.

For the first, the curvature part of A[E] is ½(Γ[T, S] − Γ[P, V]) = kT; the others follow by the product rule.

## Temperature from velocities: the Fisher bound

The velocity of a molecule of mass m in a gas at temperature T has three independent normal components of variance
kT/m. The estimator T̂ = m|v|²/(3k) is unbiased, and its variance 2T²/3 equals 1/J, the inverse of the Fisher
information J of one velocity about T: the estimator reaches the Cramér–Rao bound. Since the heat capacity of one
molecule is C_V = 3k/2, this is 1/J = kT²/C_V, the form of the bound written by Paris (2016, eq. (1) with
F(T) = c_V(T)/T², in units where k = 1).

The distribution of one component is that of an Ornstein–Uhlenbeck structure, whose Gauss rule integrates the polynomials
of degree at most 2n − 1 exactly:

```python
from errorcalculus import structures as st

k, mass, T = 1.0, 1.0, 2.0
O = st.ornstein_uhlenbeck(std=(k * T / mass) ** 0.5)       # one component of the velocity: N(0, kT/m)
x, w = O.law.nodes(16)
u = x[0]
var_T = 3 * (mass / (3 * k)) ** 2 * ((w @ u ** 4) - (w @ u ** 2) ** 2)   # Var T̂, three independent components
score = -1 / (2 * T) + mass * u ** 2 / (2 * k * T * T)       # ∂_T log p(u | T)
J = 3 * (w @ score ** 2)                                     # Fisher information of one velocity
print(round(var_T, 12), round(1 / J, 12), round(k * T * T / 1.5, 12))   # 2.666666666667 2.666666666667 2.666666666667
```

The three numbers are 2T²/3 = 8/3, up to rounding (printed to 12 decimals: the last digits of a sum over the nodes
depend on the machine).
