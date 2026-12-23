# Three meanings of a bias in an error structure

For a function f of a quantity with an error structure, "the bias of f" can mean three different things, and layer 3
keeps them apart. In dimension 1, with the density p on ]l, h[, Γ[u] = c u′² and the
drift a = (p c)′/(2p):

| Meaning | Method | Exists |
|---|---|---|
| the interior expression ℒf(x) = a f′ + ½ c f″ | `local_bias(f, at=x)` | wherever f is twice differentiable; says nothing about the domain |
| the weak form v ↦ −ℰ(f, v) | `check_generator(f, v)` | for every f of finite energy; for f regular on each piece between its kinks, with ℒf integrable against v, it splits as E[ℒf·v] − B + J, B the outgoing boundary part ½[p c f′ v], J the singular part at the kinks of f |
| the value Af of the generator | `bias(f, at=x)` | only when f is in the domain of the generator; otherwise {class}`~errorcalculus.BoundaryError` |

When f is in the domain, the three agree: B = J = 0 and Af = ℒf. When it is not, ℒf is still a number, but it is
not the bias of f in the sense of the structure. f can be outside the domain for different reasons: a flux p c f′
that does not vanish at a regular end (a part of the weak form on the boundary, as below), a jump of f′ (a part at a
kink), or only ℒf ∉ L²(P), with no boundary or kink at all (the identity in the counterexample of
{doc}`choosing-gamma-and-a`). For a function that is not piecewise regular, the weak form need not split at all.

## The uniform distribution

Under the uniform distribution on [0, 1] with Γ[u] = u′² (Bouleau 2003, Example III.3, p. 34), the drift is 0 and the ends
are regular. The identity has ℒI = 0 everywhere inside, but it is not in the domain of the generator: its flux
p c I′ = 1 does not vanish at the ends, and its bias is the measure ½(δ₀ − δ₁) (Bouleau 2003, Remark III.5,
p. 35–36, puts the functions of class C² with f′(0) = f′(1) = 0 in the domain).

```python
from errorcalculus import structures as st

U = st.uniform(0.0, 1.0, gamma=1.0)            # Γ[u] = u′² on [0, 1]
f = lambda x: x
print(U.local_bias(f, at=0.3))                 # 0.0: ℒf = ½ f″ inside
U.bias(f, at=0.3)                              # BoundaryError: p·c·f′ = 1 at both ends
r = U.check_generator(f, f)
print(r.energy.value, r.interior.value, r.boundary, r.status)   # 0.5 0.0 0.5 identity holds
```

The weak identity holds with the boundary term: −ℰ(I, I) = −½ = E[ℒI·I] − B = 0 − ½. A function whose derivative
vanishes at both ends, such as h = x²/2 − x³/3, is in the domain, and its bias is the interior expression:

```python
h = lambda x: x * x / 2 - x ** 3 / 3           # h′(0) = h′(1) = 0
print(U.bias(h, at=0.3))                       # 0.20000000000000007 = ½ h″(0.3)
print(U.check_generator(h, h).boundary)        # 0.0 (energy 1/60, interior −1/60)
```

Bouleau makes the same remark on the uniform distribution on [−b, b] (2003, Example V.2 a), p. 75): the identity is not in the
domain of the generator. The same distribution with another Γ has another bias. With Γ[u] = x²(1 − x)² u′² on [0, 1] (the
structure without border terms, Bouleau 2003, § VI.1.1, p. 93–95), the identity is in the domain:

```python
N = st.uniform(0.0, 1.0, gamma="no_boundary")
print(N.bias(f, at=0.3))                       # 0.084 = x(1 − x)(1 − 2x)
```

## What to use

- To propagate an error through a model at a point, use the pointwise values `gamma` and `local_bias`, or give the
  structure to layer 1 with `inputs(model, at=…)`: the bridge asks that each coordinate be in the domain (otherwise
  `BoundaryError`), or, at order 1, `first_order=True`, which needs no bias.
- To know whether a bias exists as a function, use `domain(f)`; to see the boundary and singular parts, use
  `check_generator(f, v)`.
- The biases obtained as limits of perturbations (theoretical, practical, symmetric and singular) are another
  matter, treated in layer 2: see {doc}`four-biases`.
