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
The development version (after 0.2.1) is an alpha release with three layers: the calculus in finite dimension, with a
certified mode (`Model(certified=True)`: each output the floating-point number nearest to the exact value of its
rule); the limits, `errorcalculus.limits` (from an error germ to Γ and A as the scale goes to 0, {doc}`tutorial-limits`;
the averaged biases and the energy, {doc}`four-biases`); and the error structures, `errorcalculus.structures` (a law
with its Γ, the generator deduced: {doc}`choosing-gamma-and-a`, {doc}`three-biases`, {doc}`images-and-products`,
{doc}`examples-thermodynamics`), with an optional formal layer, `errorcalculus.symbolic`. The APIs of layers 2 and 3
are provisional: they may still change in a minor version, with a migration note. The API of the 0.x series is not stable: names and
signatures may still change, and every change is listed in the {doc}`changelog`.
```

```{toctree}
:maxdepth: 2

getting-started
concepts
comparison
tutorial-limits
four-biases
choosing-gamma-and-a
three-biases
images-and-products
examples-thermodynamics
api
GUARANTEES
references
changelog
```
