# Notebook, day 5: from the errors of a simulation to finite forms, images and products

This page follows the fifth day of a course on the error calculus, and can be read without the days before it (days 3 and 4 have no page yet). It asks
how sensitive the result of a simulation is to the errors made on its draws. The quadratic error Γ appears as a limit
that several models of error share; one of these models, the Mehler coupling, keeps the distribution of the draws at
every size of the error, and gives exact *finite forms*; their limit defines the functions that have a finite quadratic
error (the domain); and the whole computation is a product of error structures followed by an image.

Every block below runs as written, in order, in one session. Every printed value is the one written in its comment, to
twelve significant digits (the last digits of a floating-point result may differ from one machine to another), and each
printed number is computed again, without the library, by the test suite (`tests/test_s43_notebook_day5.py`, with
SymPy); where it is short, the exact value follows the sign = in the comment, and the test checks it too. Two kinds of
values are written with fewer digits: the limits that the library extrapolates, equal here to the exact value within the
error indicator that it reports (an estimate, not a certified bound), and one energy computed by a quadrature on two
half-lines; their comments say so. The line whose comment begins with `BoundaryError` raises this exception on purpose;
it is the last line of its block, and the next block runs as written.

Γ is the error variance (the quadratic error) and A the bias of the error, both without the gauge: at a gauge ε, the
error has, at leading order, the variance ε²Γ and the mean ε²A ({doc}`concepts`). An *error structure* is a
probability distribution together with its Γ; its *generator*, the operator that gives the bias A of a function, is
deduced from the two ({doc}`choosing-gamma-and-a`).

## 1. A simulation whose draws carry errors

The Ornstein–Uhlenbeck process dX = −½X dt + dB, started at X₀ = 1, is simulated up to the time T = 1 by the Euler
scheme with N steps of length h = 1/N, from independent draws ξ₁, …, ξ_N of the distribution N(0, 1):

$$
X_{k+1} = \Bigl(1 - \frac h2\Bigr) X_k + \sqrt h\,\xi_{k+1}, \qquad
X_N = m_N + \sum_{k=1}^N b_k \xi_k, \quad m_N = q^N, \quad b_k = \sqrt h\, q^{N-k}, \quad q = 1 - \frac h2 .
$$

The result X_N has the distribution N(m_N, v_N), with v_N = Σ b_k² = (1 − q^{2N})/(1 − h/4). Suppose now that the
simulation consumes draws ξ_k + δ_k, close to the ideal ones. The error on X_N studied here is the one caused by the δ_k
at a fixed N, not the discretization error of the scheme. Two models of independent errors:

- the additive one, δ_k = εG_k, with G_k standard Gaussian, independent of each other and of the draws: Γ[ξ_k] = 1 and
  A[ξ_k] = 0;
- the Mehler coupling, δ_k = (r − 1)ξ_k + √(1 − r²) G_k with the same G_k and r = 1 − ε²/2: its mean given ξ_k is −ε²ξ_k/2, so that
  Γ[ξ_k] = 1 and A[ξ_k] = −ξ_k/2.

With N = 4 steps, the limits of E[Δ²]/ε² and of E[Δ]/ε², where Δ is the error on X_N², at four given draws:

```python
import math
import numpy as np
import errorcalculus as ec
from errorcalculus import limits as lim, structures as st

def euler(xi):
    h, x = 1.0 / len(xi), 1.0
    for z in xi:
        x = x * (1 - h / 2) + math.sqrt(h) * z
    return x

draws = [0.5, -1.0, 0.25, 0.75]
square = lambda y: y**2
add = lim.emergence(lambda xi: square(euler(xi)), lim.additive(std=np.ones(4)), at=draws)
meh = lim.emergence(lambda xi: square(euler(xi)), lim.mehler(dim=4), at=draws)
print(add.gamma)       # 2.0483858494, within the error indicator of the limit
print(meh.gamma)       # 2.0483858494, within the error indicator of the limit
print(add.bias)        # 0.7001504898, within the error indicator of the limit
print(meh.bias)        # 0.4700583220, within the error indicator of the limit
```

The two models have the same Γ and different biases. The rules of the calculus give the same four numbers without a
limit, from the pairs (Γ, A) of the draws:

```python
def simulate(xi, bias):
    m = ec.Model(order=2)
    return euler([m.input(z, std=1.0, bias=bias(z)) for z in xi])

X = simulate(draws, bias=lambda z: 0.0)
Y = simulate(draws, bias=lambda z: -z / 2)
print(X.value)              # 0.855224609375
print(X.gamma)              # 0.700150489807129 = 734161/1048576, this is v₄
print(square(X).gamma)      # 2.04838584942286, 4 X₄² v₄
print(square(Y).gamma)      # 2.04838584942286, 4 X₄² v₄
print(square(X).bias)       # 0.700150489807129, v₄
print(Y.bias)               # -0.134521484375, −(X₄ − m₄)/2
print(square(Y).bias)       # 0.470058321952820, v₄ − X₄ (X₄ − m₄)
```

On X_N, Γ[φ(X_N)] = v_N φ′(X_N)²: the coefficient v_N is the same for all the draws and for both models. When the step
is refined it tends to 1 − e^{−1} = 0.6321…, the variance at the time 1 of the process itself:

```python
print(simulate([0.0] * 100, bias=lambda z: 0.0).gamma)      # 0.634628750149206, v₁₀₀
```

## 2. The limit and the values at a finite gauge

Keep one quantity X, of distribution N(0, 1), and average over X as well. The *energy* of φ is the limit of
E[(Δφ)²]/(2ε²), that is ½E[φ′(X)²] here. At a finite gauge the ratio depends on the whole model of error. For φ(x) = x²,
E[(Δφ)²]/ε² is 4 + 3ε² for the additive Gaussian error, 4 + 9ε² for an additive error εG with G + 1 of the exponential
distribution of mean 1, and 4 − ε² for the Mehler coupling. At ε = 0.2, then in the limit:

```python
def averaged(germ):
    return lim.weak_limits(square, square, germ, law=lim.Law.normal(), scales=[0.04 / 4**k for k in range(6)])

gauss = averaged(lim.additive(std=1.0))
expo = averaged(lim.additive(std=1.0, noise=lim.Law.exponential()))
mehler = averaged(lim.mehler())
print(2 * gauss.table_values["energy"][0])        # 4.12, = 4 + 3ε² at ε = 0.2
print(2 * expo.table_values["energy"][0])         # 4.36, = 4 + 9ε² at ε = 0.2
print(2 * mehler.table_values["energy"][0])       # 3.96, = 4 − ε² at ε = 0.2
print(2 * gauss.energy)                           # 4.0, within the error indicator of the limit
print(2 * expo.energy)                            # 4.0, within the error indicator of the limit
print(2 * mehler.energy)                          # 4.0, within the error indicator of the limit
```

For φ with bounded first and second derivatives and an error whose fourth moment given X is at most a constant times
ε⁴, the limit depends on the error only through the leading term of its second moment given X; so it does for a
polynomial φ and the three errors above, which have moments of every order. The bias is different ({doc}`four-biases`
names the limits that the next block prints): tested against χ(x) = x², the limit of E[Δφ χ(X)]/ε²
is E[φ″χ]/2 = 1 for the additive error, and E[(φ″ − Xφ′)χ]/2 = E[(1 − X²)X²] = −2 for the Mehler coupling.

```python
print(gauss.theoretical)      # 1.0, within the error indicator of the limit
print(mehler.theoretical)     # -2.0, within the error indicator of the limit
print(gauss.symmetric)        # -2.0, within the error indicator of the limit
```

The third number is minus the energy of φ against χ, −½E[φ′χ′], for the additive error. An integration by parts against
the Gaussian density writes it −½E[φ′χ′] = E[(Lφ)χ] with Lφ = ½(φ″ − xφ′), the generator of the Ornstein–Uhlenbeck
structure. The additive error contains no return to the mean: the term −xφ′/2 comes from the distribution of X, through
the integration by parts. The Mehler coupling has this drift from the start, and its bias is Lφ itself.

## 3. The Mehler coupling

Let G be standard Gaussian, independent of X. The additive error changes the distribution of what it perturbs: X + εG
has the variance 1 + ε². Among the pairs
X̃ = αX + βG with α, β ≥ 0, only one keeps X̃ in the distribution N(0, 1) with E[(X̃ − X)²] = ε² (for ε² ≤ 2): α² + β²
= 1 and 2(1 − α) = ε², so α = r = 1 − ε²/2 and β = √(1 − r²). It has two natural gauges: the mean square distance ε² =
2(1 − r), and the time τ = −2 log r: given X, X̃ has the distribution of the Ornstein–Uhlenbeck process of section 1
at the time τ, started at X.

```python
g = lim.MehlerGauge.from_scale(0.04)              # ε = 0.2
print(g.r)                                        # 0.98
print(g.tau)                                      # 0.0404054146350389, −2 log 0.98
```

Repeat the perturbation 400 times with fresh noises, each time at ε² = 0.0025. The additive errors add up: at the end
the mean square distance to X is 1 and the variance has doubled, from 1 to 2. The Mehler couplings compose by adding
their times, the distribution stays N(0, 1), and the mean square distance is 2(1 − r⁴⁰⁰):

```python
once = lim.MehlerGauge.from_scale(0.0025)
many = once
for _ in range(399):
    many = many.compose(once)
print(many.tau / once.tau)                        # 400.0
print(many.scale)                                 # 0.787318019111, 2(1 − 0.99875⁴⁰⁰)
```

## 4. Finite forms, and the domain

Let P_τ be the semigroup of this process, P_τ f(x) = E[f(rx + √(1 − r²) G)] with r = e^{−τ/2}. Since X and X̃ have the
same distribution, expanding the square gives an identity without a remainder, for every f with E[f(X)²] finite:

$$
E[(f(\tilde X) - f(X))^2] = 2\,E[f(X)\,(f - P_\tau f)(X)] = 2\tau\,\mathcal E_\tau[f], \qquad
\mathcal E_\tau[f] = \frac1\tau\,E[f(X)\,(f - P_\tau f)(X)] .
$$

For x² at ε = 0.2, the left side is 4ε² − ε⁴:

```python
print(2 * g.tau * lim.finite_form(square, tau=g))      # 0.1584 = 4ε² − ε⁴ at ε = 0.2
```

The *finite form* ℰ_τ is defined on all square-integrable functions, and 0 ≤ ℰ_τ[f] ≤ E[f(X)²]/τ. On the normalised
Hermite polynomials h_q, an orthonormal basis of the square-integrable functions under N(0, 1), P_τ h_q = e^{−qτ/2} h_q; hence, for f = Σ a_q h_q, ℰ_τ[f] = Σ a_q² (1 − e^{−qτ/2})/τ, which
increases (for f not constant), when τ decreases to 0, to ℰ[f] = ½ Σ q a_q², finite or not. For x² = 1 + √2 h₂, the
finite form is 2(1 − e^{−τ})/τ and the limit is 2, the energy ½E[(2X)²]:

```python
O = st.ornstein_uhlenbeck()                            # N(0, 1) with Γ[f] = f′²
print(lim.finite_form(square, tau=0.5))                # 1.57387736114947, 2(1 − e^{−τ})/τ at τ = 0.5
print(lim.finite_form(square, tau=0.1))                # 1.90325163928081, 2(1 − e^{−τ})/τ at τ = 0.1
print(O.energy(square).value)                          # 2.0
```

The functions for which the limit is finite form the domain of the form: those with Σ q a_q² finite, that is, with a
weak derivative such that E[f′(X)²] is finite. The indicator f(x) = 1 if x > 0, 0 otherwise, is not one of them. The
square of its error is 1 when X and X̃ have opposite signs, which happens with the probability arccos(r)/π, so that
ℰ_τ[f] = arccos(e^{−τ/2})/(2πτ), equivalent to 1/(2π√τ) when τ → 0. The mean square error on the indicator is arccos(r)/π,
equivalent to ε/π when ε → 0: it is of order ε, not ε², and no Γ describes it. The Gauss
quadrature used by default is not accurate for a function with a jump (the library warns): the finite form is computed
here from draws:

```python
step = lambda x: np.where(x > 0, 1.0, 0.0)
exact = lambda tau: math.acos(math.exp(-tau / 2)) / (2 * math.pi * tau)
print(exact(0.5))                                      # 0.215828294488784
print(exact(0.01))                                     # 1.59022347189124
e = lim.finite_form(step, tau=0.01, method="sampling", seed=5, full_output=True)
print(str(abs(e.value - exact(0.01)) < 4 * e.stderr))  # True
```

**Contractions.** If |T(u) − T(v)| ≤ |u − v|, then the error on T(f(X)) is at most the error on f(X), in absolute value,
for each outcome: ℰ_τ[T∘f] ≤ ℰ_τ[f] at every τ, hence ℰ[T∘f] ≤ ℰ[f] in the limit. For T = sin and f(x) = x:

```python
print(lim.finite_form(np.sin, tau=0.5))                # 0.231948238399025, (sinh 1 − sinh r)/(eτ) at τ = 0.5
print(lim.finite_form(lambda x: x, tau=0.5))           # 0.442398433857190, (1 − r)/τ at τ = 0.5
print(O.energy(ec.sin).value)                          # 0.283833820809153 = (1 + e^{−2})/4
print(O.energy(lambda x: x).value)                     # 0.5
```

**Two domains.** The absolute value is a contraction too, and its energy is finite, equal to that of x. The generator
asks for more, Σ q² a_q² finite, and |x| does not satisfy it: its derivative jumps at 0. Away from 0 the expression ½(f″
− xf′) has a value, but it is not the bias of |x| in the structure, which has in addition a mass at 0
({doc}`three-biases`); the library gives the first on request and refuses the second:

```python
print(O.energy(abs, kinks=(0.0,)).value)               # 0.5
print(O.local_bias(abs, at=1.0))                       # -0.5
O.bias(abs, at=1.0, kinks=(0.0,))                      # BoundaryError: f′ jumps by 2 at 0
```

## 5. Products and images

The simulation of section 1 can be read again with two operations on error structures ([Bouleau 2003](references.md), §
IV.1, p. 51–56, and § IV.2, p. 56–59). The four draws, with independent errors, have the *product* of four
Ornstein–Uhlenbeck structures; X₄, a function of the draws, has the *image* of this product by the scheme. The
coefficients of the affine map are the b_k and m₄:

```python
q = 1 - 1 / 8
b = np.array([[0.5 * q**3, 0.5 * q**2, 0.5 * q, 0.5]])
S = st.product(O, O, O, O).image(b, shift=q**4)
identity = lambda y: y
print(S.gamma(identity, at=X.value))              # 0.700150489807129 = 734161/1048576, as X.gamma
print(S.bias(identity, at=X.value))               # -0.134521484375, as Y.bias
print(S.energy(square).value)                     # 1.46157731816140, 2 v₄ (v₄ + m₄²)
```

The image is the Ornstein–Uhlenbeck structure of N(m₄, v₄). Its bias is that of the Mehler coupling, since the structure
deduces the bias from the distribution and Γ. The four draws are perturbed side by side, for the same time τ, and the
result is a Mehler coupling for the time τ, not 4τ: times add when perturbations follow one another, as in section 3.

An image is in general an average. If Z = φ(X), then Γ_Z\[u\](z) = E\[Γ\[u∘φ\](X) | Z = z\]. Take two independent
durations T₁ and T₂ of the exponential distribution of mean 1, measured by two devices with a constant relative error
each: Γ[T₁] = α²T₁² and Γ[T₂] = β²T₂², with α = 0.1 and β = 0.2.

```python
def duration(alpha):
    return st.ErrorStructure.from_density(lambda t: -t, lambda t: alpha**2 * t**2, support=(0.0, math.inf), log=True)

D = st.product(duration(0.1), duration(0.2))
ratio = lambda t1, t2: t1 / (t1 + t2)
print(D.gamma(ratio, at=(1.5, 0.5)))              # 0.0017578125 = 9/5120
print(D.gamma(ratio, at=(3.0, 1.0)))              # 0.0017578125 = 9/5120
print(D.local_bias(ratio, at=(1.5, 0.5)))         # -0.0046875 = −3/640
print(D.local_bias(ratio, at=(3.0, 1.0)))         # -0.00421875 = −27/6400
```

The ratio R = T₁/(T₁ + T₂) is uniform on [0, 1] and independent of the sum T₁ + T₂, and Γ[R] = (α² + β²)R²(1 − R)² is a
function of R alone: two pairs of durations with R = 3/4 give the same Γ. The bias still depends on the sum; the image
keeps its conditional mean given R, (α² + β²)R(1 − R)(1 − 2R). The image is therefore the uniform structure without
border terms, of Γ\[r\] = r²(1 − r)² ([Bouleau 2003](references.md), § VI.1.1, p. 93–95), with the weight α² + β²:

```python
U = st.uniform(0.0, 1.0, gamma="no_boundary").scaled(0.1**2 + 0.2**2)
print(U.gamma(identity, at=0.75))                 # 0.0017578125 = 9/5120
print(U.bias(identity, at=0.75))                  # -0.0046875 = −3/640
print(U.energy(identity).value)                   # 0.000833333333333333 = 1/1200
print(D.energy(ratio).value)                      # 0.0008333333333, 1/1200 by a quadrature on the half-lines
```

For the sum, the average is needed for Γ too. Γ[T₁ + T₂] = α²T₁² + β²T₂² is not a function of T₁ + T₂. Given T₁ + T₂ =
s, T₁ = Rs with R uniform, so that the image has Γ(s) = (α² + β²)s²/3:

```python
total = lambda t1, t2: t1 + t2
print(D.gamma(total, at=(1.5, 0.5)))              # 0.0325 = 13/400
r, w = U.law.nodes(10)                            # a Gauss rule of the uniform distribution on [0, 1]
image_gamma = sum(p * D.gamma(total, at=(2 * t, 2 * (1 - t))) for t, p in zip(r[0], w))
print(image_gamma)                                # 0.0666666666666667 = 1/15, the image at s = 2
```

At the pair (1.5, 0.5) the quadratic error on the sum is 13/400; its mean over the pairs of sum 2 is 1/15.
