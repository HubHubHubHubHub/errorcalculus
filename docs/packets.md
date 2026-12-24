# The packet method

`errorcalculus.packets` (a provisional API) estimates the variance and the bias of F(x + W) for an error W of a given size.
It needs no derivative and does not assume that the error is small. F is evaluated at pairs of points x + W and x − W, for
independent draws of W. These points around x form the *packet*.

If you only want the variance and the bias of one number, {func}`~errorcalculus.compare_methods` already simulates them, for any
distribution. The packet method adds four things: the variance split into two parts, one of which the first order leaves out; several outputs; a code that is
itself random; and values computed elsewhere. If the first order is enough, a {class}`~errorcalculus.Model` is faster, and has no sampling error.

## The odd and even parts

The error W has mean 0, a known covariance C, and a symmetric distribution: W and −W have the same distribution. For one draw of W, let

$$
O = \frac{F(x+W) - F(x-W)}{2}, \qquad E = \frac{F(x+W) + F(x-W)}{2}.
$$

O is the *odd part* of F about x, and E its *even part*: O changes sign when W is replaced by −W, and E does not. Hence O has mean 0, and is not
correlated with E. Since F(x + W) = O + E,

$$
\operatorname{Var} F(x+W) = E[O^2] + \operatorname{Var}(E), \qquad
E[F(x+W)] - F(x) = E[E - F(x)].
$$

This split is classical ([Owen](references.md), section 8.2, p. 7). `odd` estimates the first term, E[O²], `even` the second one,
Var(E), and `bias` the mean of E − F(x). If F is linear or quadratic, E[O²] is the first-order variance Γ = ∇Fᵀ C ∇F. If F is linear, Var(E) is 0.
Drawing points around x and averaging is the method of N. Bouleau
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
packet of 10000 pairs, scale 1, 20002 evaluations of F
                   estimate standard error
F(x)                    0.5
first order               2
odd                 1.99008          0.028
even                4.17409           0.13
variance            6.16416           0.15
std                 2.48277           0.03
bias                1.99191           0.02
affine defect       4.18393           0.12
```

Every line is a field, such as `p.even` or `p.std`, and `p.stderr` holds the standard errors under the same names. The lines "first order" to "variance"
are variances, and `std` is the square root of the last one. `gradient=` is optional, and only gives the line "first order".

For independent errors, give their standard deviations, `std=[1, 1]` or `std=1`, instead of `cov=`. F receives one point at a time, an array of 2 numbers
here, or a number if `at` is a number. With `vectorized=True` it receives all the points at once, on the last axis, and returns one value per point, which is
much faster. F may return an array: each output has its own estimates.

## Size of the error, and number of pairs

**The size** is not a setting of the method. It is that of your error: `std` or `cov`, with `scale=1`.

**The number of pairs** sets the standard errors, which decrease as 1/√N. For a normal error and a function close to
linear, the standard error of the variance, divided by the variance, is about √(2/N): 4.5 % for 1000 pairs, the default, and 1.4 % for 10 000.
It can be much larger for a very curved function: a `PacketWarning` says when
it exceeds 30 % of the variance. The standard errors describe the random draws, and nothing else: they do not cover a covariance or a
distribution of the errors that is badly known.

The normal distribution is the default. For another symmetric one, give `noise=`, of variance 1:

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

The two errors have the same standard deviations, and the first order gives 0.65 for both.

## When is the first order enough?

`scan` makes the error smaller and smaller, with the same draws. The scale s multiplies the covariance, so s = 0.25 halves the error. Each part is divided by s:

```python
s = packets.scan(F, at=x, cov=np.eye(2), scales=[1, 0.25, 0.0625], pairs=10_000, seed=0, gradient=lambda x: 2 * x)
print(s)
```

```text
10000 pairs, the same at every scale, 60002 evaluations of F
     scale                odd/s               even/s           variance/s               bias/s
         1       1.9901 ± 0.028        4.1741 ± 0.13        6.1642 ± 0.15        1.9919 ± 0.02
      0.25       1.9901 ± 0.028       1.0435 ± 0.033       3.0336 ± 0.053        1.9919 ± 0.02
    0.0625       1.9901 ± 0.028     0.26088 ± 0.0084        2.251 ± 0.033        1.9919 ± 0.02
first order: 2
```

Here even/s is 4s and odd/s does not move: at s = 0.0625, a standard deviation of 0.25, the first order misses about a ninth of the
variance. For a smooth F, odd/s and variance/s tend to Γ, even/s to 0, and bias/s to the bias that a `Model(order=2)` gives for
inputs declared with `bias=0`. A scan describes the scales that you ask for, and three rows that look alike prove no convergence.
For the limits themselves, use {func}`~errorcalculus.limits.emergence` ({doc}`tutorial-limits`).

## An even part of zero does not mean that F is linear

The function x³ is odd about 0. Its even part and its bias are 0, and its gradient at 0 is 0 too. Its variance for a
normal error of variance 1 is E[W⁶] = 15:

```python
c = packets.packet(lambda x: x**3, at=0.0, std=1.0, pairs=100_000, seed=0, vectorized=True, gradient=0.0)
print(c)
```

```text
packet of 100000 pairs, scale 1, 200002 evaluations of F
                   estimate standard error
F(x)                      0
first order               0
odd                  15.467           0.36
even                      0              0
variance             15.467           0.36
std                  3.9328          0.046
bias                      0              0
affine defect       6.44307            0.2
```

The last line tells that x³ is not linear. The *affine defect* is the part of the variance that no function
a + b·W can reproduce: 15 − 3² = 6 here, the best line being 3W. It is 0 for a function a + b·W. Its estimate then varies around 0, and
is more than 2 standard errors above 0 in about 12 % of the packets of 100 pairs: do not conclude from 2 standard errors.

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
F(x)                0.36696
odd              0.00556163        0.00014
even            0.000124542          2e-05
variance         0.00568617        0.00015
std               0.0754067          0.001
bias             0.00746625        0.00032
affine defect   0.000211116        0.00012
```

With `estimand="mean"`, the question is the variance of m(x + W), where m(x) is the mean of the code over its runs. Here m(x) = e⁻ˣ, and the exact values are
0.00575 for the variance and 0.00743 for the bias. Each pair is run twice with independent random numbers, and the
product of the two runs replaces each square: the internal noise then has mean 0 in the estimates. In the values of the first run at the points x + W, `r.plus[0]`, it adds
to the variance:

```python
print(f"{np.var(r.plus[0], ddof=1):.4f}")
```

```text
0.0102
```

Subtracting the internal variance without bias is known for direct draws ([Clements et al. 2024](references.md), eq. (8)–(10), p. 7). An
estimate corrected in this way can be negative when a part is small. It is returned as it is, with a `PacketWarning`,
because setting it to 0 would create a bias. If the variance itself is negative, `std` is NaN.

Choose `estimand="path"` when the random numbers ω are part of the question and stay the same while x changes, as the same sample
measured again: the question is then the variance of F(x + W, ω) − F(x, ω). It asks for a code that draws the same numbers whatever x. `"mean"` does not need that.

## Values computed elsewhere

If the code runs outside Python, compute the values at the points x + W and x − W yourself, and give them to `from_pairs`, the pairs on the last axis, with F(x) if you want
the bias. For a table with one line per computation, transpose it first, `plus.T`.

```python
w = np.random.default_rng(2).normal(size=(2, 1000))
print(packets.from_pairs(F(x[:, None] + w), F(x[:, None] - w), value=F(x)))
```

```text
packet of 1000 pairs, scale 1, 0 evaluations of F
                   estimate standard error
F(x)                    0.5
odd                 2.05264          0.091
even                4.15148           0.36
variance            6.20412           0.42
std                 2.49081          0.085
bias                1.99723          0.064
```

F(x) is taken as exact: for a random code, the standard error of the bias does not count its noise. The affine defect needs the draws, and is not given.

The values are in `plus` and `minus` in every result. They also give the covariance of two outputs, whose split is the same:

```python
def two(x):
    return np.array([x[0] + x[1], x[0]**2 + x[1]**2])

t = packets.packet(two, at=x, std=1.0, pairs=10_000, seed=0)
O, E = (t.plus - t.minus) / 2, (t.plus + t.minus) / 2
print(f"{np.mean(O[0] * O[1]) + np.cov(E)[0, 1]:.2f}")
```

```text
1.43
```

The exact covariance is 2x₁ = √2.

## Common mistakes

- **Few pairs.** The interval of ± 2 standard errors around the variance contains the exact value less often than 95 %. For x₁·exp(x₂) at (1, 0), with standard deviations 0.1 and 0.3,
  it does in 81 % of the packets of 10 pairs, 88 % for 30, 92 % for 100 and 95 % for 1000.
  The even part of a function close to linear needs more pairs. For exp(x) at 0 with a standard deviation 0.2, the exact value is within ± 2 standard errors in
  59 % of the packets of 10 pairs, 84 % for 100 and 93 % for 1000. The estimate is then most often too small, and its standard error too.
- **No warning taken for a proof.** A variance that does not exist, as that of 1/x for a normal error, can give a result without any warning.
- **A random code given as a function.** Its noise would count in the variance. It is refused if its two values at x differ by more than 1 % of the
  standard deviation found. A small noise, or two values equal by chance, can escape: give a `RandomFunction`.
- **A seed fixed inside the code.** `np.random.default_rng(0)` inside F makes it a function of x with a frozen noise: nothing can detect it. Draw from the `rng` that F receives.
- **The same draws for all the points.** With `vectorized=True`, a simulator must draw separate numbers for each point: `rng.random((50, x.shape[-1]))`, not
  `rng.random(50)[:, None]`, which is refused. Numbers shared in part are not detected, and make the standard errors wrong.
- **An event that is too rare.** If F has the same value at every point, the answer is 0 ± 0, with a `PacketWarning`: a threshold may never have been reached.
- **A positive quantity with a large relative error.** A normal error can make it negative, where F often has no meaning. Work with its logarithm (below).
- **A distribution that is not symmetric.** It is refused, since x − W would not be a value that the error can give. `compare_methods` accepts it, with `distribution=`.
- **Two rows of a scan compared.** They share their draws: do not combine their standard errors as if they were independent.

Here x = 2 is known to about 50 %, and F(x) = x^1.5. The error is put on u = log x:

```python
h = packets.packet(lambda u: np.exp(u)**1.5, at=np.log(2.0), std=0.5, pairs=50_000, seed=0, vectorized=True)
print(f"{h.variance:.2f} ± {h.stderr['variance']:.2f}")
```

```text
10.85 ± 0.21
```

This is another distribution for x, log-normal, and a choice to be stated with the result.

## What the method does not bring

- **No better precision on the variance.** 2N independent draws of F(x + W) cost the same as N pairs, and give a variance that is
  often more precise: for many pairs, the standard error from the pairs is about √2 times larger at most. It is √2 times larger for a linear function, and 1.13 times
  for the first example of this page.
- **A more precise bias only when the odd part dominates.** For the same cost, its standard error is smaller than with direct draws if `even` is smaller than `odd`, and
  larger otherwise.
- **Nothing on the errors of the inputs.** They must come from elsewhere.
