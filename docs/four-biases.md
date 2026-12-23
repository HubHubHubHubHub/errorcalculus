# The four biases

At a point x, an error germ has one bias, A[φ] = lim E[φ(x̃) − φ(x)]/s. Averaged over a distribution of x, the bias of φ is
read against a test function χ, and there are four ways to do it, named in [Bouleau 2021](references.md), chap. 10.
{func}`~errorcalculus.limits.weak_limits` computes all four, with the energy, from the same brackets.

## Definitions

Let Y follow the distribution of x, Ỹ be the point perturbed by the germ at the scale s, Δφ = φ(Ỹ) − φ(Y) and Δχ likewise.
As s → 0:

| Name | Limit of | Operator (Bouleau's notation) |
|---|---|---|
| `theoretical` | E[Δφ · χ(Y)]/s | E[Ā[φ] χ]: the bias seen from the limit model, the point Y |
| `practical` | E[(φ(Y) − φ(Ỹ)) · χ(Ỹ)]/s | E[A̲[φ] χ]: the bias seen from the approximating model, the point Ỹ |
| `symmetric` | −½ E[Δφ Δχ]/s | E[Ã[φ] χ], Ã = (Ā + A̲)/2 |
| `singular` | ½ (E[Δφ χ(Y)] + E[Δφ χ(Ỹ)])/s | E[A\\[φ] χ], A\\ = (Ā − A̲)/2 |
| `energy` | ½ E[Δφ Δχ]/s | the bilinear form ℰ[φ, χ] |

The definitions and the names are those of [Bouleau 2021](references.md), section 10.1, p. 209–211 and 215–216 (hypotheses
(H1)–(H3), Theorem 10.3, the singular operator, Proposition 10.8 for the two weighted variances).

At every scale, symmetric = (theoretical + practical)/2, singular = (theoretical − practical)/2, and
energy = −symmetric (guarantee G31). The singular bias is 0 when the germ is reversible with respect to the distribution (the
pair (Y, Ỹ) has the same distribution as (Ỹ, Y)); the energy depends on the germ only through Γ, the theoretical bias also
through its drift.

These are numbers, one element of a matrix (φ against χ), not operators.

## The Gaussian atom

Under Y ~ N(0, 1), take φ(y) = y² and χ(y) = y² + y³. The additive Gaussian germ has Ā[φ] = ½φ″ = 1, so that the
theoretical bias is E[y² + y³] = 1; its energy is ½E[φ′χ′] = ½E[2y(2y + 3y²)] = 2. The Ornstein–Uhlenbeck germ of
{func}`~errorcalculus.limits.mehler` has the same Γ, hence the same energy, but Ā[φ] = 1 − y², so that its theoretical
bias is E[(1 − y²)(y² + y³)] = −2; it is reversible with respect to N(0, 1), so that its singular bias is 0 (a
symmetric semigroup: [Bouleau 2021](references.md), Remark 10.17).

```python
from errorcalculus import limits as lim

phi = lambda y: y**2
chi = lambda y: y**2 + y**3
for name, germ in [("additive", lim.additive(std=1.0)), ("mehler", lim.mehler())]:
    w = lim.weak_limits(phi, chi, germ, law=lim.Law.normal())
    print(name, [round(getattr(w, k), 9) for k in ("theoretical", "practical", "symmetric", "singular", "energy")])
# additive [1.0, -5.0, -2.0, 3.0, 2.0]
# mehler [-2.0, -2.0, -2.0, 0.0, 2.0]
```

The table shows the brackets at each scale, then the limits with their error indicators (after ±) and their orders:

```python
w = lim.weak_limits(phi, chi, lim.additive(std=1.0), law=lim.Law.normal())
print(w.table())
```

```text
      scale    theoretical      practical      symmetric       singular         energy         fourth
-----------------------------------------------------------------------------------------------------
       0.01              1          -5.03         -2.015          3.015          2.015       1.476105
     0.0025              1        -5.0075       -2.00375        3.00375        2.00375     0.36225164
   0.000625              1      -5.001875     -2.0009375      3.0009375      2.0009375    0.090140651
  0.0001563              1     -5.0004687     -2.0002344      3.0002344      2.0002344    0.022508789
         theoretical: 1 ± 2.2e-11   order in s not resolved (constant)
           practical: -5 ± 2.2e-11   order in s 1.000
           symmetric: -2 ± 3.2e-13   order in s 1.000
            singular: 3 ± 2.2e-11   order in s 1.000
              energy: 2 ± 3.2e-13   order in s 1.000
              fourth: -2.43945488809e-17 ± 1.6e-06   order in s 1.004
```

The theoretical bracket of the additive germ is exactly 1 at every scale (a constant sequence: its order is reported
as not resolved, with the reason `constant`); `fourth`, the limit of E[(Δφ)⁴]/s, is 0, as it must be for a local form.

## When to use which

- The **theoretical** bias is the one that the first layer propagates (the bias A of a quantity): it is the bias at a
  point, averaged.
- The **practical** bias is read from the perturbed point Ỹ, the point of the approximating model: it is made of
  φ(Y) − φ(Ỹ), unperturbed minus perturbed, the opposite of an error.
- The **symmetric** bias is −ℰ[φ, χ]: it depends on the germ only through Γ.
- The **singular** bias measures how far the germ is from being reversible with respect to the distribution of x.

A germ given as a black box can be averaged too: under the uniform distribution on (0, 1), the empirical approximation of
Glivenko–Cantelli, Ỹ = Bin(n, Y)/n with s = 1/n, gives the four biases of its limit structure within their indicators
(guarantee G32; [Bouleau 2021](references.md), section 10.2).
