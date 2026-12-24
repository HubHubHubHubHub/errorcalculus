# The packet method

`errorcalculus.packets` (a provisional API) estimates the variance and the bias of F(x + W) for an error W of a given size.
It needs no derivative and does not assume that the error is small. F is evaluated at pairs of points x + W and x − W,
and the result splits the variance into two parts: an odd part, equal to the first-order variance if F is linear or quadratic, and an even part, which the
first order leaves out.

Use it for a function that is not close to its tangent over the size of the error, or for a code that
returns values and no derivatives. If the first order is enough, a {class}`~errorcalculus.Model` is faster, and has no sampling error.

## The odd and even parts

The error W has mean 0, a known covariance C, and a symmetric distribution: W and −W have the same distribution. For one draw of W, let

$$
O = \frac{F(x+W) - F(x-W)}{2}, \qquad E = \frac{F(x+W) + F(x-W)}{2}.
$$

O is the *odd part* of F about x, and E its *even part*: O changes sign when W is replaced by −W, and E does not. Hence O has mean 0, and so has
the product O·E of O with any even quantity. Since F(x + W) = O + E,

$$
\operatorname{Var} F(x+W) = E[O^2] + \operatorname{Var}(E), \qquad
E[F(x+W)] - F(x) = E[E - F(x)].
$$

This split is classical ([Owen](references.md), section 8.2, p. 7). `odd` estimates the first term, E[O²], `even` the second one,
Var(E), and `bias` the mean of E − F(x). For a linear F, `odd` estimates Γ = ∇Fᵀ C ∇F, the error variance of the first
order, and E is constant. Drawing points around x and averaging is the method of N. Bouleau
([Bouleau 2021](references.md), section 11.1, p. 249–251), who lets the size of the error go to 0. Here it keeps its size.

## An example with everything known

F(x) = x₁² + x₂² at the point (√½, 0), with independent normal errors of variance 1. Here

$$
F(x+W) = |x|^2 + 2\,x\cdot W + |W|^2, \qquad O = 2\,x\cdot W, \qquad E = |x|^2 + |W|^2 .
$$

The odd part of the variance is 4|x|² = 2, which is also Γ. The even part is Var |W|² = 4, and the bias is E|W|² = 2. The variance is 6,
three times what the first order gives.

```python
import numpy as np
from errorcalculus import packets
from errorcalculus.limits import Law, RandomFunction

def F(x):
    return x[0]**2 + x[1]**2

x = np.array([np.sqrt(0.5), 0.0])
p = packets.packet(F, at=x, cov=np.eye(2), pairs=10_000, seed=0, gradient=lambda x: 2 * x)
print(p)
```

```text
packet of 10000 pairs, scale 1, 20001 evaluations of F
                   estimate standard error
first order               2
odd                 1.99008          0.028
even                4.17409           0.13
variance            6.16416           0.15
bias                1.99191           0.02
affine defect       4.18393           0.12
```

Each estimate is within a few standard errors of its exact value. The numbers are the fields `p.odd`, `p.even`, `p.variance` and `p.bias`, and `p.stderr`
holds the standard errors under the same names. `gradient=` is optional, and only gives the line "first order".

For independent errors, write their standard deviations, `std=[1, 1]` or `std=1`, instead of `cov=`. F receives one point at a time, an array of 2 numbers
here, or a number if `at` is a number. A function written for arrays is much faster with `vectorized=True`: it then receives
all the points at once, on the last axis, and returns one value per point. F may return an array: each output has its own estimates.

## Size of the error, and number of pairs

**The size** is not a setting of the method. It is that of your error: `std` or `cov`, with `scale=1`.

**The number of pairs** sets the standard errors, which decrease as 1/√N. For a normal error and a function close to
linear, the standard error of the variance, divided by the variance, is about √(2/N): 4.5 % for 1000 pairs, the default, and 1.4 % for 10 000.
For the standard deviation, take half of it. It can be much larger for a very curved function, so read `stderr`. A `PacketWarning` says when
the standard error exceeds 30 % of the variance.

The standard errors describe the random draws, and nothing else. They do not cover a covariance or a distribution of the errors that is
badly known. The normal distribution is the default. For another symmetric one, give `noise=`, of variance 1:

```python
def G(x):
    return x[0] * np.exp(x[1])

for noise in (Law.normal(dim=2), Law.uniform(dim=2)):
    q = packets.packet(G, at=[1.0, 0.0], std=[0.1, 0.8], noise=noise, pairs=50_000, seed=1, vectorized=True)
    print(f"{q.variance:.3f} ± {q.stderr['variance']:.3f}")
```

```text
1.692 ± 0.027
1.078 ± 0.005
```

The two errors have the same standard deviations, and the first order gives 0.65 for both. A distribution that is not symmetric is refused, since
x − W would not be a value that the error can give: {func}`~errorcalculus.compare_methods` accepts it, with `distribution=`.

## When is the first order enough?

`scan` makes the error smaller and smaller, with the same draws. The scale s multiplies the covariance, so s = 0.25 halves the error. Each part is divided by s:

```python
s = packets.scan(F, at=x, cov=np.eye(2), scales=[1, 0.25, 0.0625], pairs=10_000, seed=0, gradient=lambda x: 2 * x)
print(s)
```

```text
10000 pairs, the same at every scale, 60001 evaluations of F
     scale                odd/s               even/s           variance/s               bias/s
         1       1.9901 ± 0.028        4.1741 ± 0.13        6.1642 ± 0.15        1.9919 ± 0.02
      0.25       1.9901 ± 0.028       1.0435 ± 0.033       3.0336 ± 0.053        1.9919 ± 0.02
    0.0625       1.9901 ± 0.028     0.26088 ± 0.0084        2.251 ± 0.033        1.9919 ± 0.02
first order: 2
```

Here even/s is 4s and odd/s does not move: at s = 0.0625, a standard deviation of 0.25, the first order misses about a ninth of the
variance. For a smooth F, odd/s and variance/s tend to Γ, even/s to 0, and bias/s to the bias of the
error calculus for inputs without bias. The rows share their draws: do not combine their standard errors as if they were
independent. A scan describes the scales that you ask for, and three rows that look alike prove no convergence.
For the limits themselves, use {func}`~errorcalculus.limits.emergence` ({doc}`tutorial-limits`).

## An even part of zero does not mean that F is linear

The function x³ is odd about 0. Its even part and its bias are 0, and its gradient at 0 is 0 too. Its variance for a
normal error of variance 1 is E[W⁶] = 15:

```python
c = packets.packet(lambda x: x**3, at=0.0, std=1.0, pairs=100_000, seed=0, vectorized=True, gradient=0.0)
print(c)
```

```text
packet of 100000 pairs, scale 1, 200001 evaluations of F
                   estimate standard error
first order               0
odd                  15.467           0.36
even                      0              0
variance             15.467           0.36
bias                      0              0
affine defect       6.44307            0.2
```

What tells that x³ is not linear is the last line. The *affine defect* is the part of the variance that no function
a + b·W can reproduce: 15 − 3² = 6 here, the best line being 3W. It is 0 for a function a + b·W, and its estimate can then come out slightly negative.

## A random simulator

A Monte Carlo code gives another result at each run, even at the same x. Its variance then mixes the effect of the error of x with
the internal noise of the code. Here a code gives the fraction of 50 particles that cross a wall of thickness x, each with probability e⁻ˣ:

```python
def crossing(x, rng):
    return np.mean(rng.random(50) < np.exp(-x))

code = RandomFunction(crossing, estimand="mean")
r = packets.packet(code, at=1.0, std=0.2, pairs=4000, seed=0)
print(r)
```

```text
random simulator, estimand 'mean': the variance of m(x + W), m(x) = E F(x, ω)
packet of 4000 pairs, scale 1, 24000 evaluations of F
                   estimate standard error
odd              0.00556163        0.00014
even            0.000124542          2e-05
variance         0.00568617        0.00015
bias             0.00746625        0.00032
affine defect   0.000211116        0.00012
```

With `estimand="mean"`, the question is the variance of m(x + W), where m(x) is the mean of the code over its runs. Here m(x) = e⁻ˣ, and the exact values are
0.00575 for the variance and 0.00743 for the bias. Each point is run twice with independent random numbers, and the
product of the two runs replaces each square: the internal noise then has mean 0 in the estimates. The variance of
the raw outputs is larger, because it contains this noise:

```python
print(f"{np.var(r.plus[0], ddof=1):.4f}")
```

```text
0.0102
```

Subtracting the internal variance without bias is known for direct draws ([Clements et al. 2024](references.md), eq. (8)–(10), p. 7). An
estimate corrected in this way can be negative when a part is small. It is returned as it is, with a `PacketWarning`,
because setting it to 0 would create a bias.

With `estimand="path"`, the question is the variance of F(x + W, ω) − F(x, ω), with the same random numbers ω at both points. This asks for a code that draws the same
numbers whatever x. `"mean"` does not need that.

## What the method does not bring

- **No better precision on the variance.** 2N independent draws of F(x + W) cost the same as N pairs, and give a variance that is
  often more precise: the standard error from the pairs is at most √2 times larger. It is √2 times larger for a linear function, and 1.13 times
  for the example of this page. The gain is the split into two parts.
- **A more precise bias only when the odd part dominates.** The odd part cancels in the bias. For the same cost, its standard error is smaller than with direct draws if `even` is smaller than `odd`, and
  larger otherwise.
- **Nothing for a function close to linear.** The first order gives its variance without sampling.
- **Nothing on the errors of the inputs.** They must come from elsewhere.

## Values computed elsewhere

If the code runs outside Python, compute the values at the points x + W and x − W yourself, and give them to `from_pairs`, the pairs on the last axis:

```python
w = np.random.default_rng(2).normal(size=(2, 1000))
print(packets.from_pairs(F(x[:, None] + w), F(x[:, None] - w)))
```

```text
packet of 1000 pairs, scale 1, 0 evaluations of F
                   estimate standard error
odd                 2.05264          0.091
even                4.15148           0.36
variance            6.20412           0.42
```

The bias needs F(x), and the affine defect needs the draws: they are not given here.
