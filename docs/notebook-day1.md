# Notebook, day 1: Gauss's formula, the identity that amplifies errors, Bertrand's chords

This page follows the first day of a course on the error calculus, in the order of the course: the formula of Gauss
for small independent errors, an exercise in which a rule of thumb makes the identity amplify errors, and Bertrand's
chords: three distributions, three models of error, and a quadratic error whose mean over the drawing is infinite in two of
them. A textbook problem runs through it: the light scattered by a small particle whose size is uncertain. The last
section takes it to the second order, where the bias of the error appears, and shows that the bias of an input is a
modelling choice that an error structure can make for you.

Every block below runs as written, in order, in one session. A line whose comment begins with `BoundaryError` raises
this exception on purpose; it is always the last line of its block. Every printed value is the one written in its
comment, to twelve significant digits (the last digits of a floating-point result may differ from one machine to
another), and each printed number is computed again, exactly and without the library, by the test suite
(`tests/test_s22_notebook_day1.py`, with SymPy); where it is short, the exact value follows the sign = in the comment,
and the test checks it too.

Throughout, Γ is the error variance (the quadratic error) and A the bias of the error, both without the gauge: at a
gauge ε, the error has, at leading order, the variance ε²Γ and the mean ε²A ({doc}`concepts`).

## 1. Gauss's formula

Let a quantity U = F(V₁, V₂, …) be computed from quantities V₁, V₂, … measured with small, centred, independent errors,
of variances (quadratic errors) σ₁², σ₂², … Gauss's answer (*Theoria combinationis*, 1821, art. 18) is

$$
\sigma_U^2 = \Bigl(\frac{\partial U}{\partial V_1}\Bigr)^2 \sigma_1^2 + \Bigl(\frac{\partial U}{\partial V_2}\Bigr)^2
\sigma_2^2 + \cdots,
$$

and, for another function W of the same quantities, the covariance of the two errors is
Σᵢ (∂U/∂Vᵢ)(∂W/∂Vᵢ) σᵢ². A first-order model computes exactly this ({doc}`getting-started`).

**The particle.** A non-magnetic, non-absorbing dielectric sphere in vacuum, of radius a small compared with the
wavelength and of real relative permittivity ε_r, in a field of wavenumber k, has the polarizability
α = a³(ε_r − 1)/(ε_r + 2), a volume (the SI polarizability divided by 4πε₀), and scatters light with the
cross-section σ = (8π/3) k⁴ α², an area (Rayleigh scattering; [Jackson 1999](references.md), section 10.1). Lengths are
in units of 1/k, so that k = 1 and σ is in units of 1/k². The radius is a = 0.2 with a standard deviation of 1 %, the
permittivity ε_r = 2.25 with a standard deviation of 0.01 (`std` is the standard deviation of the error of the measurement):

```python
import math
import numpy as np
import errorcalculus as ec

m = ec.Model(order=1)
a = m.input(0.2, std=0.002, name="a")          # radius, in units of 1/k
eps_r = m.input(2.25, std=0.01, name="eps_r")  # relative permittivity
alpha = a**3 * (eps_r - 1) / (eps_r + 2)       # polarizability
sigma = 8 * math.pi / 3 * alpha**2             # scattering cross-section (k = 1)
print(alpha.value)                             # 0.002352941176470589 = 1/425
print(sigma.value)                             # 4.638106801147563e-05 = (8π/3)/425²
print(sigma.gamma / sigma.value**2)            # 0.003727557093425605 = 67329/18062500
print(sigma.std / sigma.value)                 # 0.06105372301035871, the relative standard deviation of σ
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

Take V₁, V₂ with independent errors of variance 1, and the linear change of variables u(x₁, x₂) = (x₁, x₁ + x₂):
U₁ = V₁, U₂ = V₁ + V₂. Apply (⋆) to U₁ and U₂, then to the component x₂ − x₁ of u⁻¹, which gives V₂ back:

```python
def star(f, at, stds):
    """The rule (⋆): one standard deviation per quantity, Σ |∂ᵢf| σᵢ, the gradient computed by the library."""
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

The variance of the error on U₂ − U₁ is Γ[U₂] + Γ[U₁] − 2 Γ[U₁, U₂] = 2 + 1 − 2 = 1.

The rule (⋆) is not wrong as a bound (it is the triangle inequality in L²), but it is not coherent: what it gives
depends on how the function is written. The quadratic calculus is coherent, because it carries the whole quadratic
structure, variances and covariances. This is what the library propagates.

## 3. Bertrand's chords

An equilateral triangle is inscribed in the unit circle, and a chord of the circle is drawn "at random": what is the
probability that it is longer than a side of the triangle, √3 ([Bertrand 1889](references.md))? "At random" does not
fix a distribution on the chords, and three natural constructions give three answers:

1. a point A is fixed on the circle, and a point P is drawn uniformly on it, at the signed angle θ ∈ [−π, π) between
   the radius opposite A and the radius OP: the chord AP has the length ℓ = 2 cos(θ/2), longer than √3 when
   |θ| < π/3, with probability 1/3;
2. a radius is fixed, and r is drawn uniformly on [0, 1]; the point M of the radius at the distance r from the centre
   is the midpoint of the chord: ℓ = 2√(1 − r²), longer than √3 when r < 1/2, with probability 1/2;
3. a point M is drawn uniformly in the disc, and the chord is the segment perpendicular to OM with midpoint M: the same
   ℓ, as a function of the distance r = OM, whose density is 2r on [0, 1]; the probability is ∫₀^½ 2r dr = 1/4.

Each construction is then given its own model of measurement error, of quadratic error ε² on the angle (method 1),
ε² r (method 2) and ε² r² (method 3) on the distance, at a true value θ or r held fixed; without the gauge, Γ[Θ] = 1,
Γ[R] = R and Γ[R] = R². Gauss's formula gives Γ[ℓ] = sin²(θ/2), 4r³/(1 − r²) and 4r⁴/(1 − r²), here at θ = 1 and
r = 0.4:

```python
m = ec.Model(order=1)
theta = m.input(1.0, variance=1.0, name="theta")     # method 1, Γ[Θ] = 1
print((2 * ec.cos(theta / 2)).gamma)                 # 0.22984884706593015 = sin²(1/2)
r2 = m.input(0.4, variance=0.4, name="r2")           # method 2, Γ[R] = R
print((2 * ec.sqrt(1 - r2**2)).gamma)                # 0.3047619047619048 = 32/105
r3 = m.input(0.4, variance=0.16, name="r3")          # method 3, Γ[R] = R²
print((2 * ec.sqrt(1 - r3**2)).gamma)                # 0.12190476190476195 = 64/525
```

There is no contradiction in the three answers 1/3, 1/2 and 1/4: they belong to three distributions on the chords, and "a chord
at random" is incomplete until the drawing is specified. Here the three constructions have been given three models of
precision as well: the quadratic error on ℓ needs the error model, as the probability needs the distribution. In methods 2 and
3, the factor 1/(1 − r²) makes the linearised error explode when the midpoint of the chord approaches the circle, where
ℓ′(r) is singular.

**The angle and the distance drawn at random.** Now let the angle and the distance follow the distributions they were drawn
from: Γ[ℓ] becomes a random variable, and its mean, twice the energy ℰ[ℓ] of ℓ, is finite in method 1,
E[sin²(Θ/2)] = 1/2, and infinite in methods 2 and 3: near r = 1, 4r³/(1 − r²) (density 1) and 4r⁴/(1 − r²) · 2r
(density 2r) are not integrable. At each fixed true value, the leading coefficient of the quadratic error is given by
Gauss's formula, yet its mean over the drawing is infinite: the singularity of ℓ′ at r = 1 makes the first-order
coefficient infinite in the mean. The variance of the error itself is not infinite: a chord has a length 0 ≤ ℓ ≤ 2,
so, as long as the measurement gives a chord, the error on ℓ has a finite variance at a given gauge; what grows without
bound is this variance, over the drawing and the measurement, divided by ε², as ε → 0. This holds as soon as, at each
fixed r, the conditional variance of the error on ℓ, divided by ε², tends to Γ\[ℓ\](r), which is what the local model of
Gauss says (by the law of total variance and Fatou's lemma). The conductance 1/R of a resistance measured with a
Gaussian error, in the same course, is a harsher case: there the error is not even integrable. An error structure
carries the distribution together with Γ, and computes the energy by quadrature, checked with half the nodes:

```python
from errorcalculus import structures as st

S1 = st.uniform(-math.pi, math.pi, gamma=1.0)                              # method 1: uniform angle, Γ[Θ] = 1
S2 = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: x, support=(0.0, 1.0))  # density 1, Γ[R] = R
S3 = st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: x**2, support=(0.0, 1.0))   # density 2r, Γ[R] = R²
chord1 = lambda t: 2 * np.cos(t / 2)
chord = lambda x: 2 * np.sqrt(1 - x**2)
print(S1.energy(chord1).value)                   # 0.25000000000000067 = ½ E[sin²(Θ/2)] = 1/4
print(S1.energy(chord1).status)                  # checked
print(S2.energy(chord).status)                   # not established
print(S3.energy(chord).status)                   # not established
```

For methods 2 and 3 the library gives no energy: the quadrature and its check disagree, and the status says that the
value is not established. A numerical check cannot prove that an integral diverges; it only refuses to conclude, and
the number it carries (`.value`) is not an energy. At second order, the value of the generator, `bias`, requires ℓ to
be in the domain of the generator, a finite energy first; in method 2 this is not established, and `bias` refuses:

```python
S2.bias(chord, at=0.4)                           # BoundaryError: its finite energy is not established
```

Method 1 has a finite energy, and still `bias` refuses: on the interval [−π, π], ℓ carries the flux p c ℓ′, equal to
1/(2π) at −π and to −1/(2π) at π, which is not zero. (On the circle, this is the corner of ℓ at P = A, where ℓ′ jumps
from −1 to 1.) `local_bias` gives the interior expression ½ ℓ″(θ) = −¼ cos(θ/2), the bias of the error at a fixed
true angle:

```python
print(S1.local_bias(chord1, at=1.0))             # -0.2193956404725932 = −¼ cos(1/2)
S1.bias(chord1, at=1.0)                          # BoundaryError: the flux p c ℓ′ at ±π is not zero
```

**Second order, method 3: two models of the bias for one distribution.** At second order the bias of ℓ needs the bias of R. A
first choice is to declare it zero:

```python
m2 = ec.Model(order=2)
r = m2.input(0.4, variance=0.16, bias=0.0, name="r")     # Γ[R] = R², A[R] = 0 declared
print((2 * ec.sqrt(1 - r**2)).bias)                      # -0.2078265621295166 = ½ ℓ″(r) r² = −20√21/441
```

In method 3, M is uniform in the disc: its distance R to the centre has the density 2r on [0, 1]. The error structure
`S3`, with this distribution and Γ[R] = R², is symmetric, and its generator is then fixed by the distribution: its drift is
(p c)′/(2p) = 3r/2, not 0 ({doc}`choosing-gamma-and-a`). The structure gives the interior expression of the bias,
`local_bias`; `bias`, the value of the generator, also checks that the function is in its domain:

```python
print(S3.local_bias(lambda x: x, at=0.4))          # 0.6000000000000001 = 3r/2, the drift
print(S3.local_bias(chord, at=0.4))                # -0.7315494986958982 = −352√21/2205
S3.bias(chord, at=0.4)                             # BoundaryError: its finite energy is not established
```

```python
S3.bias(lambda x: x, at=0.4)                       # BoundaryError: the flux p c = 2 at r = 1 is not zero
```

```python
S3.inputs(m2, at=0.4)                              # BoundaryError: the coordinate is not in the domain
```

The interior expression of the bias of ℓ is the second-order rule with the drift as the bias of the input:

```python
r_s = m2.input(0.4, variance=0.16, bias=S3.local_bias(lambda x: x, at=0.4), name="r_s")
print((2 * ec.sqrt(1 - r_s**2)).bias)              # -0.7315494986958984, the same value
```

Both biases are interior expressions. Neither is the value of the generator on a function in its domain. Near the
circle, ℓ has an infinite energy: Γ[ℓ] p = 8r⁵/(1 − r²) is not integrable at r = 1; the numerical check does not prove
this, it only fails to establish a finite energy, and `bias` refuses. The identity carries a flux p c = 2 at the end r = 1, where the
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

The relative bias is of the same order as the relative error variance, not as the relative standard deviation: at a
gauge ε both are multiplied by ε². A bias computed at second order is not negligible against the variance of the same
order.

The bias of the radius is a choice of model. Suppose the radius is that of a particle drawn from a population whose
radii are log-normal (median 0.2, parameter s = 0.25), measured with an error proportional to the radius,
Γ[a] = (a/100)². The error structure with this distribution and this Γ fixes the bias of the radius: (p c)′/(2p) = (a/2)·10⁻⁴
at the median. (The log-normal distribution also gives a tiny probability to radii beyond the regime of Rayleigh, ka ≥ 1: the
formula is used here as a model on the whole half-line.) The structure passes its coordinate to a second-order
`Model`, and the rest of the computation is unchanged:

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
of the structure on σ directly, after checking that σ is in its domain; it agrees with the `Model`
({doc}`choosing-gamma-and-a`, {doc}`images-and-products`).

## What this page does not do

- The orders are 1 and 2: Γ and A are the leading coefficients. At a finite gauge, the mean and the variance of the
  error of σ have further terms, which the calculus does not compute: possibly in ε³, when the third moments of the
  input errors are not zero, then in ε⁴ and higher; the variance and the mean squared error, too, differ by the square
  of the bias, a term in ε⁴ ({doc}`comparison` compares the calculus with Monte Carlo and with the second-order Taylor
  expansion).
- The cross-section is the closed form for a sphere small compared with the wavelength (Rayleigh scattering), and
  only its radius and its permittivity are in error.
- The gauge ε is never inside Γ or A: ε² multiplies both, and ε the standard deviation, when an error of a given size is
  wanted (`summary(scale=ε²)`).
