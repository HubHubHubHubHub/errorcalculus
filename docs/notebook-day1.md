# Notebook, day 1: Gauss's formula, the identity that amplifies errors, Bertrand's chords

This page follows the first day of a course on the error calculus, in the order of the course: the formula of Gauss
for small independent errors, an exercise in which a rule of thumb makes the identity amplify errors, and Bertrand's
chords with three models of error. A textbook problem runs through it: the light scattered by a small particle whose
size is uncertain. The last section takes it to the second order, where the bias of the error appears, and shows that
the bias of an input is a modelling choice that an error structure can make for you.

Every block below runs as written, in order, in one session. Every printed value is the one written in its comment, to
twelve significant digits (the last digits of a floating-point result may differ from one machine to another), and
each of them is computed again, exactly and without the library, by the test suite
(`tests/test_s22_notebook_day1.py`, with SymPy); where it is short, the exact value follows the sign = in the comment.

Throughout, Γ is the error variance (the quadratic error) and A the bias of the error, both without the gauge: at a
gauge ε, the error has variance ε²Γ and mean ε²A ({doc}`concepts`).

## 1. Gauss's formula

Let a quantity U = F(V₁, V₂, …) be computed from quantities V₁, V₂, … measured with small, centred, independent errors
of quadratic errors σ₁², σ₂², … Gauss's answer (*Theoria combinationis*, 1821, art. 18) is

$$
\sigma_U^2 = \Bigl(\frac{\partial U}{\partial V_1}\Bigr)^2 \sigma_1^2 + \Bigl(\frac{\partial U}{\partial V_2}\Bigr)^2
\sigma_2^2 + \cdots,
$$

and, for another function W of the same quantities, the covariance of the two errors is
Σᵢ (∂U/∂Vᵢ)(∂W/∂Vᵢ) σᵢ². A first-order model computes exactly this ({doc}`getting-started`).

**The particle.** A dielectric sphere of radius a, small compared with the wavelength, of relative permittivity ε, in
a field of wavenumber k, has the polarizability α = a³(ε − 1)/(ε + 2) and scatters light with the cross-section
σ = (8π/3) k⁴ α² (Rayleigh scattering; [Jackson 1999](references.md), section 10.1). Lengths are in units of 1/k, so
that k = 1. The radius is a = 0.2 with a standard error of 1 %, the permittivity ε = 2.25 with a standard error of 0.01:

```python
import math
import numpy as np
import errorcalculus as ec

m = ec.Model(order=1)
a = m.input(0.2, std=0.002, name="a")          # radius, in units of 1/k
eps = m.input(2.25, std=0.01, name="eps")      # relative permittivity
alpha = a**3 * (eps - 1) / (eps + 2)           # polarizability
sigma = 8 * math.pi / 3 * alpha**2             # scattering cross-section (k = 1)
print(alpha.value)                             # 0.002352941176470589 = 1/425
print(sigma.value)                             # 4.638106801147563e-05 = (8π/3)/425²
print(sigma.gamma / sigma.value**2)            # 0.003727557093425605 = 67329/18062500
print(sigma.std / sigma.value)                 # 0.06105372301035871, the relative standard error of σ
```

A relative error of 1 % on the radius gives 6 % on the cross-section, since σ varies as a⁶: the radius accounts for
almost all of Γ[σ], and the permittivity for the rest.

```python
print(ec.contributions(sigma)["a"] / sigma.gamma)              # 0.9657799759390455 = 65025/67329
print(round(ec.gamma(sigma, alpha) / (sigma.std * alpha.std), 12))   # 1.0
```

The second line is the covariance formula: the errors on σ and on α are not independent, although both are computed
from independent inputs. Here σ is a function of α alone, and the correlation of their errors is exactly 1. The next
section shows what happens when such a correlation is dropped.

## 2. The identity that amplifies errors

A rule of thumb still found in handbooks propagates one number per quantity:

$$
\sigma_U \overset{(\star)}{=} \sum_i \Bigl|\frac{\partial U}{\partial V_i}\Bigr|\,\sigma_i .
$$

Take V₁, V₂ with independent errors of quadratic errors 1, and the linear change of variables u(x₁, x₂) = (x₁, x₁ + x₂):
U₁ = V₁, U₂ = V₁ + V₂. Apply (⋆) to U₁ and U₂, then to the component x₂ − x₁ of u⁻¹, which gives V₂ back:

```python
def star(f, at, stds):
    """The rule (⋆): one standard error per quantity, Σ |∂ᵢf| σᵢ, the gradient computed by the library."""
    return sum(abs(g) * s for g, s in zip(ec.sensitivities(f, at=at), stds))

s1 = star(lambda x1, x2: x1, [1.0, 2.0], [1.0, 1.0])
s2 = star(lambda x1, x2: x1 + x2, [1.0, 2.0], [1.0, 1.0])
print(s1)                                                       # 1.0
print(s2)                                                       # 2.0, while the true value is √2
print(star(lambda y1, y2: y2 - y1, [1.0, 3.0], [s1, s2]))       # 3.0
```

Through u⁻¹ ∘ u, the identity, the error on V₂ has gone from 1 to 3. Gauss's calculus carries the covariance created
by u, and gives the error back exactly:

```python
m = ec.Model(order=1)
v1 = m.input(1.0, std=1.0, name="v1")
v2 = m.input(2.0, std=1.0, name="v2")
u1, u2 = v1, v1 + v2
print(u2.gamma)                  # 2.0
print(ec.gamma(u1, u2))          # 1.0, the covariance created by u
print((u2 - u1).std)             # 1.0
```

The rule (⋆) is not wrong as a bound (it is the triangle inequality in L²), but it is not coherent: what it gives
depends on how the function is written. The quadratic calculus is coherent, because it carries the whole quadratic
structure, variances and covariances. This is what the library propagates.

## 3. Bertrand's chords

A chord of the unit circle is drawn "at random", and one asks for its length ℓ ([Bertrand 1889](references.md)). Three
constructions give three laws, and here three models of error:

1. a point P uniform on the circle, at the signed angle θ from the radius opposite a fixed point A:
   ℓ = 2 cos(θ/2), with Γ[Θ] = 1;
2. the midpoint M of the chord uniform on a radius, at the distance r from the centre: ℓ = 2√(1 − r²), with
   Γ[R] = R;
3. the midpoint M uniform in the disc: the same ℓ, with Γ[R] = R².

Gauss's formula gives Γ[ℓ] = sin²(θ/2), 4r³/(1 − r²) and 4r⁴/(1 − r²), here at θ = 1 and r = 0.4:

```python
m = ec.Model(order=1)
theta = m.input(1.0, variance=1.0, name="theta")     # method 1, Γ[Θ] = 1
print((2 * ec.cos(theta / 2)).gamma)                 # 0.22984884706593015 = sin²(1/2)
r2 = m.input(0.4, variance=0.4, name="r2")           # method 2, Γ[R] = R
print((2 * ec.sqrt(1 - r2**2)).gamma)                # 0.3047619047619048 = 32/105
r3 = m.input(0.4, variance=0.16, name="r3")          # method 3, Γ[R] = R²
print((2 * ec.sqrt(1 - r3**2)).gamma)                # 0.12190476190476195 = 64/525
```

The factor 1/(1 − r²) makes the linearised error explode when the midpoint of the chord approaches the circle.

**Second order: two models of the bias for one law.** At second order the bias of ℓ needs the bias of R. A first
choice is to declare it zero:

```python
m2 = ec.Model(order=2)
r = m2.input(0.4, variance=0.16, bias=0.0, name="r")     # Γ[R] = R², A[R] = 0 declared
print((2 * ec.sqrt(1 - r**2)).bias)                      # -0.2078265621295166 = ½ ℓ″(r) r² = −20√21/441
```

In method 3, M is uniform in the disc: its distance R to the centre has the density 2r on [0, 1]. The error structure
with this law and Γ[R] = R² is symmetric, and its generator is then fixed by the law: its drift is
(p c)′/(2p) = 3r/2, not 0 ({doc}`choosing-gamma-and-a`). The structure gives the interior expression of the bias,
`local_bias`; `bias`, the value of the generator, also checks that the function is in its domain:

```python
from errorcalculus import structures as st

B = st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: x**2, support=(0.0, 1.0))
chord = lambda x: 2 * np.sqrt(1 - x**2)
print(B.local_bias(lambda x: x, at=0.4))           # 0.6000000000000001 = 3r/2, the drift
print(B.local_bias(chord, at=0.4))                 # -0.7315494986958982 = −352√21/2205
B.bias(chord, at=0.4)                              # BoundaryError: its finite energy is not established
B.bias(lambda x: x, at=0.4)                        # BoundaryError: the flux p c = 2 at r = 1 is not zero
B.inputs(m2, at=0.4)                               # BoundaryError: the coordinate is not in the domain
```

The interior expression of the bias of ℓ is the second-order rule with the drift as the bias of the input:

```python
r_s = m2.input(0.4, variance=0.16, bias=B.local_bias(lambda x: x, at=0.4), name="r_s")
print((2 * ec.sqrt(1 - r_s**2)).bias)              # -0.7315494986958984, the same value
```

Both biases are interior expressions. Neither is the bias of a function of the domain. Near the circle, ℓ has an
infinite energy: Γ[ℓ] p = 8r⁵/(1 − r²) is not integrable at r = 1; the numerical check does not prove this, it only
fails to establish a finite energy, and `bias` refuses. The identity carries a flux p c = 2 at the end r = 1, where the
structure has a boundary: this refutes its membership in the domain. In both cases `bias` refuses instead of returning
the interior value ({doc}`three-biases`).

## 4. A particle of uncertain size, at second order

Back to the sphere, with the permittivity now exact and only the radius in error. With A[a] = 0 declared, the
second-order rule gives A[σ] = ½ σ″(a) Γ[a] = 15 σ Γ[a]/a²:

```python
g = (2.25 - 1) / (2.25 + 2)
m = ec.Model(order=2)
a = m.input(0.2, std=0.002, bias=0.0, name="a")
sigma = 8 * math.pi / 3 * (a**3 * g)**2
print(sigma.bias / sigma.value)                # 0.0015 = 15 (0.002/0.2)²
print(sigma.gamma / sigma.value**2)            # 0.0035999999999999995 = 36 (0.002/0.2)²
```

The relative bias is of the same order as the relative error variance, not as the relative standard error: at a
gauge ε both are multiplied by ε². A bias computed at second order is not negligible against the variance of the same
order.

The bias of the radius is a choice of model. Suppose the radius is that of a particle drawn from a population whose
radii are log-normal (median 0.2, parameter s = 0.25), measured with an error proportional to the radius,
Γ[a] = (a/100)². The error structure with this law and this Γ fixes the bias of the radius: (p c)′/(2p) = (a/2)·10⁻⁴
at the median. The structure passes its coordinate to a model of the first layer, and the rest of the computation is
unchanged:

```python
mu, s = np.log(0.2), 0.25
P = st.ErrorStructure.from_density(lambda x: -(np.log(x) - mu)**2 / (2 * s**2) - np.log(x),
                                   lambda x: (x / 100)**2, support=(0.0, math.inf), log=True)
print(P.local_bias(lambda x: x, at=0.2))       # 1.0000000000000003e-05 = (0.2/2)·10⁻⁴, the bias of the radius
m = ec.Model(order=2)
(a,) = P.inputs(m, at=0.2, names=["a"])
sigma = 8 * math.pi / 3 * (a**3 * g)**2
print(sigma.bias / sigma.value)                # 0.0018000000000000002 = 18·10⁻⁴: 6 A[a]/a + 15 Γ[a]/a²
print(P.bias(lambda x: 8 * math.pi / 3 * (x**3 * g)**2, at=0.2) / sigma.value)   # 0.0017999999999999995, the generator itself
```

The bias of the input adds a fifth to the bias of the cross-section. The last line computes the value of the generator
of the structure on σ directly, after checking that σ is in its domain; it agrees with the first layer
({doc}`choosing-gamma-and-a`, {doc}`images-and-products`).

## What this page does not do

- The orders are 1 and 2: the error of σ at a finite gauge also has terms in ε⁴ and beyond, which the calculus does not
  compute ({doc}`comparison` compares it with Monte Carlo and with the second-order Taylor expansion).
- The cross-section is the closed form for a sphere small compared with the wavelength (Rayleigh scattering), and
  only its radius and its permittivity are in error.
- The gauge ε is never inside Γ or A: it multiplies both when an error of a given size is wanted
  (`summary(scale=ε²)`).
