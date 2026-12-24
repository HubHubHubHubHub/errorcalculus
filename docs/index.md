# errorcalculus

**Bouleau's error calculus for Python.** errorcalculus propagates the *error variance* Γ (the quadratic error) and,
at second order, the *bias* A of quantities through a computation, at the nominal values, following the error
calculus of N. Bouleau ([Bouleau 2003](references.md)).

For a C² function F of quantities x₁, …, xₙ:

$$
F^\sharp = \sum_i \partial_i F\, x_i^\sharp, \qquad
\Gamma[F] = \sum_{i,j} \partial_i F\, \partial_j F\, \Gamma[x_i, x_j], \qquad
A[F] = \sum_i \partial_i F\, A[x_i] + \tfrac12 \sum_{i,j} \partial_{ij} F\, \Gamma[x_i, x_j].
$$

```{note}
Version 0.6.0 is an alpha release with three layers: the calculus in finite dimension, with a
certified mode (`Model(certified=True)`: each output the floating-point number nearest to the exact value of its
rule); the limits, `errorcalculus.limits` (from an error germ to Γ and A as the scale goes to 0, {doc}`tutorial-limits`;
the averaged biases and the energy, {doc}`four-biases`); and the error structures, `errorcalculus.structures` (a law
with its Γ, the generator deduced: {doc}`choosing-gamma-and-a`, {doc}`three-biases`, {doc}`images-and-products`,
{doc}`examples-thermodynamics`), with an optional formal layer, `errorcalculus.symbolic`; and a first application,
`errorcalculus.applications.thermo`. The APIs of layers 2 and 3 and of the applications are provisional: they may still change in a minor version, with a migration note. The API of the 0.x series is not stable: names and
signatures may still change, and every change is listed in the {doc}`changelog`.
```

An error structure (layer 3) starts from a law and its carré du champ Γ, and deduces the generator A:

```python
from errorcalculus import structures as st

S = st.ornstein_uhlenbeck()         # the law N(0, 1) with Γ[u] = u′²; its generator is A u = ½ u″ − ½ x u′
f = lambda x: x**3
print(S.gamma(f, at=0.5))           # 0.5625
print(S.bias(f, at=0.5))            # 1.3125
E = S.energy(f)
print(round(E.value, 12), E.status)
# 13.5 checked
```

Γ[x³] = 9x⁴ is 9/16 at x = ½; A[x³] = 3x − 3x³/2 is 21/16 there; the energy ℰ[x³] = ½ E[Γ[x³]] is 27/2, computed by
a Gauss–Hermite rule and checked against half its nodes. Where a law has ends, the value of the generator and the
interior expression differ:

```python
U = st.uniform(0.0, 1.0, gamma=1.0)            # the uniform law on [0, 1], with Γ[u] = u′²
print(U.local_bias(lambda x: x, at=0.3))       # 0.0
U.bias(lambda x: x, at=0.3)                    # BoundaryError: the identity is not in the domain of the generator
```

The interior expression of the identity is ½ u″ = 0, but its weak bias is carried by the two ends (the flux p c f′ is
1 there): `bias` refuses rather than return the interior value, and `check_generator` gives the weak form with its
boundary part ({doc}`three-biases`).

```{toctree}
:maxdepth: 2

getting-started
lab-work
coming-from-uncertainties
from-a-fit
external-solver
concepts
comparison
complex-quantities
notebook-day1
notebook-day2
notebook-day5
tutorial-limits
four-biases
choosing-gamma-and-a
three-biases
images-and-products
examples-metrology
examples-differential-equation
examples-thermodynamics
api
GUARANTEES
references
changelog
```
