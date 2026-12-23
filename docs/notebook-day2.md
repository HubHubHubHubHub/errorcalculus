# Notebook, day 2: the order of an error, three readings of Γ, ties and critical points

This page follows the second day of a course on the error calculus. Day 1 ({doc}`notebook-day1`) propagated the
quadratic error Γ and the bias A by the rules of the calculus. Day 2 asks where these two numbers come from and when they
say what they seem to say: an error of a measurement, made smaller and smaller, gives Γ and A as limits; Γ is a random
variable, and three numbers can be read from it; and at two kinds of points (a tie between two measurements, the top of
a curve) the first order says nothing, or something wrong, and the library warns in the cases shown here.

Every block below runs as written, in order, in one session. Every printed value is the one written in its comment, to
twelve significant digits (the last digits of a floating-point result may differ from one machine to another), and each
printed number is computed again, without the library, by the test suite (`tests/test_s26_notebook_day2.py`, with
SymPy); where it is short, the exact value follows the sign = in the comment, and the test checks it too. A word printed
(the names of the warnings caught) is checked as written. Three printed values are limits that the library
extrapolates; on these examples they are exact to within the error indicator it reports (an estimate, not a certified
bound), and the comment says so. A line whose comment begins with `NonDifferentiableError` raises this exception on
purpose; it is always the last line of its block, and the next block runs as written.

As on day 1, Γ is the error variance (the quadratic error) and A the bias of the error, both without the gauge: at a
gauge ε, the error has, at leading order, the variance ε²Γ and the mean ε²A ({doc}`concepts`).

## 1. The order of an error

A chord of the unit circle is drawn from a fixed point A to a point P at the angle θ (method 1 of Bertrand's chords on
day 1): its length is ℓ = f(θ) = 2 cos(θ/2). The angle θ = 1 is measured with an error: the measurement is θ + εY, where
the gauge ε is small and Y is a centred random variable of variance 1. Taylor's formula gives the error on the chord,

$$
\Delta\ell = f(\theta + \varepsilon Y) - f(\theta) = \varepsilon Y f'(\theta) + \tfrac12 \varepsilon^2 Y^2 f''(\theta)
+ \tfrac16 \varepsilon^3 Y^3 f'''(\theta) + O(\varepsilon^4),
$$

so that, Y being bounded, E[Δℓ²] = ε² f′(θ)² + O(ε³) and E[Δℓ] = ½ ε² f″(θ) + ⅙ ε³ E[Y³] f‴(θ) + O(ε⁴). When Y is
symmetric, E[Y³] = 0 and both remainders are O(ε⁴): the error has the variance ε²Γ and the mean ε²A, with
Γ[ℓ] = f′(θ)² = sin²(θ/2) and A[ℓ] = ½ f″(θ) = −¼ cos(θ/2). The layer `errorcalculus.limits` ({doc}`tutorial-limits`) computes the two rates
E[Δℓ]/ε² and E[Δℓ²]/ε² at the scales s = ε² = 10⁻², 10⁻²/4, …, by a quadrature of the distribution of Y, and
extrapolates them to s → 0. Here Y is uniform on [−√3, √3]:

```python
import warnings
import numpy as np
import errorcalculus as ec
from errorcalculus import limits as lim

f = lambda th: 2 * np.cos(th / 2)                       # the chord AP
germ = lim.additive(std=1.0, noise=lim.Law.uniform())   # θ + √s Y, Y uniform on [−√3, √3]
em = lim.emergence(f, germ, at=1.0)
print(em.gamma)        # 0.229848847066, = sin²(1/2) within the error indicator of the limit
print(em.bias)         # -0.2193956404734, = −¼ cos(1/2) within the error indicator of the limit
print(round(em.bias_order.order, 1))   # 1.0, the rate approaches its limit as s
```

The rules of the calculus give the same two numbers at once, without any limit: an input of variance Γ[Θ] = 1 and of
bias A[Θ] = 0 (the measurement is centred), and the chord computed from it at second order.

```python
m = ec.Model(order=2)
theta = m.input(1.0, std=1.0, bias=0.0, name="theta")
ell = 2 * ec.cos(theta / 2)
print(ell.gamma)       # 0.229848847065930 = sin²(1/2)
print(ell.bias)        # -0.219395640472593 = −¼ cos(1/2)
```

When E[Y³] f‴(θ) is not zero, the term in ε³ is there (an error that is not symmetric can still have E[Y³] = 0).
Take Y equal to −1/√2 with probability 2/3 and to √2 with probability 1/3: it is centred, of variance 1, and
E[Y³] = 1/√2. The limits are the same, but the bias rate approaches
its limit as ε = √s, not as s, and its first correction is ⅙ E[Y³] f‴(θ) ε, with f‴(θ) = ¼ sin(θ/2):

```python
Y3 = lim.Law.discrete(np.array([-2**-0.5, 2**0.5]), weights=np.array([2 / 3, 1 / 3]))
em3 = lim.emergence(f, lim.additive(std=1.0, noise=Y3), at=1.0)
print(em3.bias)                                  # -0.2193956404843, = −¼ cos(1/2) within the error indicator of the limit
print(round(em3.bias_order.order, 1))            # 0.5, the rate approaches its limit as √s
first = em3.results[0]                           # the scale s = 10⁻², ε = 0.1
print(first.bias_rate)                           # -0.21791501012706, the exact E[Δℓ]/ε² at ε = 0.1
print(round((first.bias_rate - ell.bias) / 0.1, 9))   # 0.014806303, (E[Δℓ]/ε² − A[ℓ])/ε at ε = 0.1
```

The last number tends to ⅙ E[Y³] f‴(1) = sin(1/2)/(24√2) = 0.014125… as ε → 0; at ε = 0.1 it is still 5 % above. The
calculus keeps the first two orders, Γ and A; the third moment of the error is the first thing it leaves out, and it
is of order ε³, one order beyond the bias.

**The transport formula.** The bias of a function g of ℓ is not the function of the bias: by the rule of the calculus,
A[g(ℓ)] = g′(ℓ) A[ℓ] + ½ g″(ℓ) Γ[ℓ]. For g(u) = u², ℓ² = 4 cos²(θ/2) = 2 + 2 cos θ, and the two ways agree:

```python
g = ell**2
print(g.bias)                                    # -0.540302305868140 = −cos 1
print(2 * ell.value * ell.bias + ell.gamma)      # -0.540302305868140, g′(ℓ) A[ℓ] + ½ g″(ℓ) Γ[ℓ]
print(g.gamma)                                   # 2.83229367309428 = 4 sin² 1
```

## 2. Three readings of Γ

When the input itself is random (on day 1, the angle of the chord drawn uniformly), Γ[F] is a random variable, a
function of the input. Three numbers are then read from it, and they are not the same:

- Γ[F] at the mean point, what a first-order model computes at the mean of the inputs;
- its mean E Γ[F] = 2ℰ[F], twice the energy of F;
- the variance Var F of F under the distribution of the inputs, which is not an error at all.

Take two independent standard Gaussian variables Y₁, Y₂ with the structure of Ornstein–Uhlenbeck, Γ[Yᵢ] = 1, so that
Γ[F] = |∇F|². For F affine the three readings agree; for F = Y₁² + Y₁Y₂, a constant plus an element of the second
Wiener chaos, Γ vanishes at the mean point while E Γ = 2 Var; and for F = Y³ − 5Y/2, of the chaos of orders 3 and 1,
they differ, though Γ at the mean point equals Var by accident:

```python
from errorcalculus import structures as st

O = st.ornstein_uhlenbeck()                 # the standard Gaussian distribution, Γ[y] = 1
P = st.product(O, O)                        # two independent copies
x2, w2 = P.law.nodes(30)                    # a Gauss–Hermite rule of the distribution of (Y₁, Y₂)
x1, w1 = O.law.nodes(30)

def at_mean(F, d):
    m = ec.Model(order=1)
    return F(*[m.input(0.0, std=1.0) for _ in range(d)]).gamma

def variance(F, x, w):
    v = F(*x)
    return w @ v**2 - (w @ v)**2

affine = lambda y1, y2: 2 * y1 + 1
chaos2 = lambda y1, y2: y1**2 + y1 * y2
cubic = lambda y: y**3 - 2.5 * y
print(at_mean(affine, 2))                   # 4.0
print(2 * P.energy(affine).value)           # 4.000000000000002 = 4
print(variance(affine, x2, w2))             # 3.999999999999998 = 4
print(at_mean(chaos2, 2))                   # 0.0
print(2 * P.energy(chaos2).value)           # 6.000000000000002 = 6
print(variance(chaos2, x2, w2))             # 2.999999999999998 = 3
print(at_mean(cubic, 1))                    # 6.25 = 25/4
print(2 * O.energy(cubic).value)            # 18.25 = 73/4
print(variance(cubic, x1, w1))              # 6.25 = 25/4
```

The Gaussian Poincaré inequality, Var F ≤ E Γ[F], holds in the three cases, with equality for F affine only; in the
Wiener chaos of order k, E Γ[F] = k Var F. A first-order model at the mean point gives the first reading. The three
readings agree for every affine F, that is, for every F whose centred part F − E[F] lies in the first chaos; for an F
that is not affine, two of them agree only by accident, as Γ at the mean point and Var F do for the cubic.

## 3. Ties

Two measurements of the same quantity give the same value, x = y = 1, each with an error of variance 1, independent; the
result is the larger one. The maximum is not differentiable at a tie, but a comparison of two numbers is not refused:
the library takes one branch, keeps the error of one operand, and warns.

```python
m = ec.Model(order=2)
x = m.input(1.0, std=1.0, name="x")
y = m.input(1.0, std=1.0, name="y")
z = m.input(1.0, std=1.0, name="z")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    big = max(x, y)
print(" ".join(w.category.__name__ for w in caught))   # TieWarning
print(big.gamma)                            # 1.0
print(big.bias)                             # 0.0
```

At a tie, the error of the maximum is exactly ε max(Y₁, Y₂), for Gaussian errors εY₁ and εY₂. Its mean is ε E max(Y₁, Y₂)
= ε/√π ≈ 0.564 ε: a bias of order ε, not ε², which no second-order calculus represents. Its mean square is
ε² E max(Y₁, Y₂)² = ε², since max² + min² = Y₁² + Y₂² and max² and min² have the same distribution, by symmetry: here the Γ of
one branch happens to be the mean square error, ε⁻² E[(ε max)²] = 1. It is not the variance of the error, ε²(1 − 1/π),
since the mean ε/√π is itself of order ε. With three measurements at a tie, the mean square is not that of a branch
either:

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    big3 = max(x, y, z)
print(" ".join(w.category.__name__ for w in caught))   # TieWarning TieWarning
print(big3.gamma)                           # 1.0
```

(two comparisons at a tie, two warnings), while ε⁻² E[(ε max(Y₁, Y₂, Y₃))²] = 1 + √3/(2π) ≈ 1.276: the true mean square
is about 28 % larger than the value of the branch. The warning is the signal that the result is not the error of the
maximum. A comparison of two numbers (`max`, `min`, `<`) takes a branch and warns; a function of the calculus that is
not differentiable at the point of its argument, such as the absolute value at 0, is refused when that argument
carries an error:

```python
diff = x - y
abs(diff)                                   # NonDifferentiableError: |x| at 0
```

## 4. Critical points

At a point where the first derivative vanishes, the first order gives no error at all. Where the second derivative
does not vanish, the error is then of order ε², and its leading term is the second-order term that the first order
leaves out (for cos φ at 0, −ε²Y²/2, with a remainder of order ε⁴). An interferometer set at the top of a fringe: the
intensity cos φ, at the phase φ = 0, measured with a Gaussian error of standard deviation σ = 0.3.

```python
m = ec.Model(order=2)
phi = m.input(0.0, std=0.3, name="phi")
c = ec.cos(phi)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    s = c.summary()
print(" ".join(w.category.__name__ for w in caught))   # DegenerateFirstOrderWarning
print(s.std)                                # 0.0
print(s.bias)                               # -0.045 = −σ²/2
```

The distribution of φ gives the truth, by a quadrature of the normal distribution N(0, σ²):

```python
xs, ws = lim.Law.normal(std=0.3).nodes(40)
mean_c = ws @ np.cos(xs[0])
print(mean_c - 1)                           # -0.0440025181669 = e^{−σ²/2} − 1
print(np.sqrt(ws @ np.cos(xs[0])**2 - mean_c**2))   # 0.0608598425434, √(½(1 + e^{−2σ²}) − e^{−σ²})
```

The bias −σ²/2 is that of the second order, close to the exact −0.0440; the standard deviation 0 is wrong, by the whole
error, 0.0609. The warning says so: the first-order standard deviation is below a lower bound of the standard
deviation of the term it leaves out, for Gaussian input errors (`DegenerateFirstOrderWarning`, {doc}`GUARANTEES`).
This bound is a criterion, not a certificate: its silence does not establish the standard deviation (xy at (0, 0),
with two independent errors εY₁ and εY₂, gives 0 ± 0 and the bias 0 without a warning, while the error ε²Y₁Y₂ has the
variance ε⁴), and it depends on the scale and on the curvature, not only on the first derivative. It bounds the term of
Taylor's formula that the first order leaves out, not the error itself: for the cosine above, the bound is
σ²/√2 = 0.0636, above the exact standard deviation 0.0609.

The bias can be exact and the standard deviation still wrong. The energy of two independent centred Gaussian errors,
T = Y₁² + Y₂², at the origin, with σ = 1:

```python
m = ec.Model(order=2)
y1 = m.input(0.0, std=1.0, name="y1")
y2 = m.input(0.0, std=1.0, name="y2")
T = y1 * y1 + y2 * y2
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    s = T.summary()
print(" ".join(w.category.__name__ for w in caught))   # DegenerateFirstOrderWarning
print(s.std)                                # 0.0
print(s.corrected_value)                    # 2.0 = 2σ², the exact mean of T
```

T follows the exponential distribution of mean 2σ², whose standard deviation is 2σ² as well: value + bias is exactly the mean
of T, the standard deviation 0 is wrong, and the warning is given all the same.

Far from a critical point at this scale, the criterion is silent. Two phases at φ₁ = φ₂ = 1/2, with σ = 0.1, and their
sum cos φ₁ + cos φ₂:

```python
m = ec.Model(order=2)
p1 = m.input(0.5, std=0.1, name="phi1")
p2 = m.input(0.5, std=0.1, name="phi2")
F = ec.cos(p1) + ec.cos(p2)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    s = F.summary()
print(len(caught))                          # 0
print(s.std)                                # 0.0678010098842, = √2 σ sin(1/2)
```

The first-order standard deviation is within 0.4 % of the exact one, 0.0680, and the library says nothing.
