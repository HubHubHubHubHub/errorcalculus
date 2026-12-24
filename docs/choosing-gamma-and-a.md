# Choosing Γ and A

In layer 3 an error structure is a probability distribution P with a *carré du champ* Γ, the operator that gives the error
variance Γ[u] of a function u at each point. In dimension 1, P has a density p on
an interval ]l, h[ and Γ[u] = c u′², with c = Γ[I] the error variance of the identity. The bias of the identity is
not given separately: it is deduced from the distribution and from c,

  A[I] = a = (p c)′/(2p),

because Bouleau's structures are symmetric (the generator is self-adjoint in L²(P)). There are therefore three ways
to give a structure, and they are not interchangeable.

| What you know | Use | What is deduced |
|---|---|---|
| a classical distribution and its classical Γ | a factory: `ornstein_uhlenbeck`, `uniform`, `jacobi`, `multiplicative`, `lognormal` | everything, in closed form |
| the density p and the error variance c | `ErrorStructure.from_density(p, c, support=…)` | a = (p c)′/(2p) |
| the error variance c and the bias a of the identity | `ErrorStructure.from_drift(c, a)` | the distribution, p ∝ e^V/c, V = ∫ 2a/c |

## The lemma of Bouleau 2003, p. 73, and its correction

Giving c and a and deducing the distribution is the content of a lemma of Bouleau (2003, chap. V § 1.3, p. 72–73). As printed,
it takes g = c and a continuous, g > 0, f = exp(∫₀ˣ 2a/g), and asks (1 + I²) f/g ∈ L¹ and (1 + I²) f ∈ L¹; it then
states that the pre-structure (ℝ, f/(k g) dx, C¹_K, u ↦ u′² g), k the normalising constant, is closable, with
Γ[I] = g and A[I] = a.

Its proof needs one more condition: that a is in L²(P), so that the identity is in the domain of the generator. The
hypotheses as printed do not give it. Take g = e^{x²} and a = −x e^{x²}: then f = e^{−x²}, the distribution is
p ∝ e^{−2x²}, the two printed conditions hold, and ∫ a² f/g dx = ∫ x² dx = ∞. The structure exists (it is a Gaussian
distribution with Γ[u] = e^{x²} u′²), but its generator does not map I to a function of L²(P).

`from_drift` asks the three conditions that the construction needs:

- ∫ (1 + x²) f/c < ∞ (`normalizable`: the distribution exists and I ∈ L²(P));
- ∫ f < ∞ (`identity_energy_finite`: ℰ[I] = ½ E[c] < ∞);
- ∫ a² f/c < ∞ (`drift_in_L2`: A[I] ∈ L²(P)).

Each is checked numerically, and its status says how ("checked" is a numerical check, not a proof). A distribution that cannot
be normalised is refused ({class}`~errorcalculus.StructureError`); another condition that is not established gives a {class}`~errorcalculus.StructureWarning`; the structure is still built, its pointwise
calculus is available, and what needs the condition refuses with {class}`~errorcalculus.BoundaryError`, naming it.

```python
import numpy as np
from errorcalculus import structures as st

S = st.ErrorStructure.from_drift(lambda x: 1 + x * x, lambda x: -x)   # Γ[I] = 1 + x², A[I] = −x
print(S.bias(lambda x: x, at=0.5))                  # -0.5
print(S.assumptions["drift_in_L2"].status)          # checked

B = st.ErrorStructure.from_drift(lambda x: np.exp(x * x), lambda x: -x * np.exp(x * x))   # warns
print(B.assumptions["drift_in_L2"].status)          # not established: ∫ a² f/c = ∫ x² dx = ∞
print(B.local_bias(lambda x: x, at=0.5))            # -0.6420127083438707 = −0.5·e^0.25, the interior expression
B.bias(lambda x: x, at=0.5)                         # BoundaryError: bias_in_L2 is not established
```

The functions are written with NumPy (`np.exp`), not with the functions of the error calculus, because the
structure evaluates them on arrays of nodes.

## Closability, constants, and what is declared

- **Hamza's criterion.** For a density p and an error variance c, both continuous, the form ½∫ p c u′² dx is
  closable as soon as p c ≥ 0 (Bouleau 2003, Proposition III.21 and Example III.22, p. 46–47); p c may vanish at
  points inside the support. The status of `closable` is "declared" for a callable (its continuity cannot be
  checked from values) and "by construction" for the factories. `hamza_report(p, c, support=…)` reads the local
  exponents of p·c at its zeros, as conditional statements, never as a verdict.
- **No error on the constants** (Bouleau 2003, Remark V.1, p. 74): a Dirac distribution with Γ ≠ 0 is not an error structure,
  and is refused. A Dirac distribution with Γ = 0 is admissible, but distributions with atoms are not covered by this version.
- **The domain.** A pointwise value `local_bias(f, at=x)` is the interior expression a f′ + ½ c f″ and needs nothing
  more; the value `bias(f, at=x)` of the generator needs f in its domain, which `domain(f)` checks condition by
  condition. The difference is the subject of {doc}`three-biases`.

## In dimension d ≥ 2

`from_density(p, c, support=box)` takes a density on a bounded box and a symmetric positive semidefinite matrix
c(x); the drift is aⱼ = ½ Σᵢ (∂ᵢcᵢⱼ + cᵢⱼ ∂ᵢ log p). Products of structures of dimension 1 and images are described
in {doc}`images-and-products`. This version has no `cov=` argument for a correlated Gaussian structure, and no
density on the whole of ℝ^d: they need affine images with several rows, planned for a later version.
