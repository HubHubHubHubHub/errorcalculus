# Images and products

## Images

If X has an error structure and Y = φ(X), the distribution of Y carries the image structure: Γ_Y\[u\](y) = E\[Γ\[u∘φ\](X) | Y = y\]
(Bouleau 2003, § IV.1, p. 51–56). For a diffeomorphism the conditional expectation is a change of variable, and
the image is again a structure with a density, Γ and a drift, computed by the second-order rule.

```python
import numpy as np
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck()                         # N(0, 1), Γ[x] = 1
E = O.image(np.exp, inverse=np.log)                 # the distribution of Y = e^X
print(E.gamma(lambda y: y, at=2.0))                 # 4.0 = y²
print(E.local_bias(lambda y: y, at=2.0))            # 0.3068528194400547 = y(1 − log y)/2 = 1 − log 2
```

The image of the Ornstein–Uhlenbeck structure by exp is the lognormal structure (`lognormal`); the tests check that
the two agree. `image` takes one of three forms:

- `image(func, inverse=…)`: a diffeomorphism onto a box (a map acting coordinate by coordinate, or a map of ℝ^d onto
  ℝ^d); in dimension d ≥ 2, `support=` is required, even for a map acting coordinate by coordinate (in dimension 1 the
  support is the image of the ends); the domain of the generator is transported;
- `image(func, branches=(…), support=…)`: finitely many inverse branches, such as |x| or x²; Γ_Y is then a
  conditional mean over the branches (Bouleau 2003, Example IV.2, p. 53–54), and `branches_exhaustive` is "declared",
  checked at the nodes of the source only;
- `image(matrix, shift=b)`: y = M x + b for a Gaussian structure, with M of one row in this version; the result is an
  Ornstein–Uhlenbeck structure in closed form.

The inverse and the branches are checked at the check nodes of the source: for a diffeomorphism, a Jacobian that
vanishes at a node, or an inverse that does not invert, raises {class}`~errorcalculus.TransportError`; for branches, a
node where the Jacobian vanishes (an interface between branches) is skipped, and only a Jacobian that vanishes at
every node is refused. The exhaustiveness of the branches stays declared.

## Products

Independent quantities with error structures give a product structure: the distribution is the product distribution, and
Γ[f] = Σₙ wₙ Γₙ[f], each Γₙ acting on the n-th coordinate, with the weights wₙ (1 by default; Bouleau 2003, § IV.2,
p. 56–59).

```python
P = st.product(O, st.ornstein_uhlenbeck(gamma=2.0))   # independent; Γ[y] = 2, so A[y] = −y
f = lambda x, y: x * y
print(P.gamma(f, at=(1.0, 2.0)))                    # 6.0 = y² + 2x²
print(P.local_bias(f, at=(1.0, 2.0)))               # -3.0 = y(−x/2) + x(−y)
print(round(P.energy(f).value, 12))                # 1.5 = ½E[y² + 2x²] (a quadrature: the last digit depends on the machine)
```

The energy and the bias of a product are computed by sections: for f(x)g(y), ℰ[fg] = w₁ℰ₁[f]E[g²] + w₂E[f²]ℰ₂[g].
In dimension d ≥ 2 the membership of a function in the domain of the generator is not established numerically in
this version: `bias(f, at=…)` on a product refuses with {class}`~errorcalculus.BoundaryError` unless it is declared,
with `assume_in_domain=True`:

```python
print(P.bias(f, at=(1.0, 2.0), assume_in_domain=True))   # -3.0
```

## With layer 1

A structure gives the inputs of a model at a point: `inputs(model, at=…)` creates one input per coordinate, whose
error variance and bias are the pointwise Γ[I] and A[I] of the structure, so that layer 1 then propagates them through
any formula, at order 2. At order 2 the coordinates must be in the domain of the generator (here by construction:
the coordinates of a Gaussian structure are).

```python
import errorcalculus as ec

m = ec.Model(order=2)
x, y = P.inputs(m, at=(1.0, 2.0))
q = x * y
print(q.gamma, q.bias)                              # 6.0 -3.0, as above
```
