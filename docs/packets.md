# The packet method

`errorcalculus.packets` (a provisional API) estimates the variance and the bias of F(x + W) for an error W of a given size.
It needs no derivative and does not assume that the error is small. F is evaluated at independent pairs of points x + W and x − W
around x, which form the *packet*.

{func}`~errorcalculus.compare_methods` already simulates the variance and the bias of one number, for any distribution of the error, symmetric or not.
The packet method accepts several outputs, a code that is itself random, and values computed elsewhere.
It also splits the variance into two parts, and the first-order formula misses one of them. If the first order is enough, a
{class}`~errorcalculus.Model` is faster. {doc}`bouleau-papers` and {doc}`examples-published` have other examples.

```{note}
`cov` and `std` are taken as exact. If you estimated them from a few measurements of x, and F is curved at the scale of the errors, the
variance found here is biased, and its standard error does not say so: see {doc}`calibration`.
```

## A first example: the bias of an angle

Light enters a glass of index 1.5. The angle of incidence α is known to ± δ, with a uniform distribution. What is the bias of the angle of
refraction, arcsin(sin α/1.5)? N. Bouleau asks this for a small δ ([Bouleau 2021](references.md), exercise 2.2, p. 22). Here α = 80°:

```python
import numpy as np
from errorcalculus import packets
from errorcalculus.limits import Law, RandomFunction

def refraction(alpha):
    return np.degrees(np.arcsin(np.sin(np.radians(alpha)) / 1.5))

for delta in (10, 1):
    r = packets.packet(refraction, at=80.0, std=delta / np.sqrt(3), distribution=Law.uniform(), pairs=2000, seed=0, vectorized=True)
    print(f"± {delta}°: bias {r.bias:.5f} ± {r.stderr['bias']:.5f}, standard deviation {r.std:.4f} ± {r.stderr['std']:.4f}")
```

```text
± 10°: bias -0.25076 ± 0.00496, standard deviation 0.9131 ± 0.0088
± 1°: bias -0.00252 ± 0.00005, standard deviation 0.0895 ± 0.0009
```

`std` is the size of the error, δ/√3 for a uniform distribution, and `distribution` its distribution, scaled to a variance of 1. Each estimate is given with its
standard error. The exact biases are −0.2462° and −0.00247°. The formula of the exercise, −(δ²/6) ((n² − 1)/n²) tan β (1 + tan² β) in
radians, for the index n and the angle of refraction β, gives −0.2472° and −0.00247°.

For δ = 1°, 4000 independent draws would give the bias to ± 0.0014 only. In each pair, the linear parts of the two errors cancel.

## The odd and even parts

The error W has mean 0, a known covariance C, and a symmetric distribution: W and −W have the same distribution. For one draw of W, let

$$
O = \frac{F(x+W) - F(x-W)}{2}, \qquad E = \frac{F(x+W) + F(x-W)}{2}.
$$

O is the *odd part* of F about x, and E its *even part*: if W is replaced by −W, O changes sign and E does not. Hence O has mean 0, and is not
correlated with E. Since F(x + W) = O + E,

$$
\operatorname{Var} F(x+W) = E[O^2] + \operatorname{Var}(E), \qquad
E[F(x+W)] - F(x) = E[E - F(x)].
$$

This split is classical ([Owen](references.md), section 8.2, p. 7). `odd` estimates E[O²], `even` estimates
Var(E), and `bias` the mean of E − F(x). If F is linear or quadratic, E[O²] is the first-order variance Γ = ∇Fᵀ C ∇F. If F is linear, Var(E) is 0, up to the rounding of the computer.
Averaging over points drawn around x is the method of N. Bouleau ([Bouleau 2021](references.md), section 11.1, p. 249–251), for an error whose size goes to 0.

## An example with everything known

F(x) = x₁² + x₂² at the point (√½, 0), with independent normal errors of variance 1:

$$
F(x+W) = |x|^2 + 2\,x\cdot W + |W|^2, \qquad O = 2\,x\cdot W, \qquad E = |x|^2 + |W|^2 .
$$

The odd part of the variance is 4|x|² = 2, which is also Γ. The even part is Var |W|² = 4, and the bias is E|W|² = 2. The variance is 6, or 3Γ.

```python
def F(x):
    return x[0]**2 + x[1]**2

x = np.array([np.sqrt(0.5), 0.0])
p = packets.packet(F, at=x, cov=np.eye(2), pairs=10_000, seed=0, gradient=lambda x: 2 * x)
print(p)
```

```text
packet of 10000 pairs, scale 1, 20006 evaluations of F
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

Every line is a field, such as `p.even`, and `p.stderr` holds the standard errors. `std` is the square root of `variance`.
The optional `gradient=` only gives the line "first order".

For independent errors, `std=[1, 1]` or `std=1` can replace `cov=`. F receives one point at a time, an array of 2 numbers
here, or a number if `at` is a number. With `vectorized=True` it receives all the points at once, on the last axis, and returns one value per point, which is
faster. If F returns an array, each output has its own estimates.

## Size of the error, and number of pairs

**The size** is that of your error, not a setting.

**The number of pairs** sets the standard errors. They decrease as 1/√N if F(x + W) has a finite fourth moment. For a normal error and a function close to
linear, the standard error of the variance, divided by the variance, is about √(2/N): 4.5 % for 1000 pairs, the default, and 1.4 % for 10 000.
It can be much larger for a very curved function; a `PacketWarning` says when
it exceeds 30 % of the variance. It does not include the error of a badly known covariance.

The default distribution is normal. Another symmetric one, given by `distribution=`, can change the result:

```python
def G(x):
    return x[0] * np.exp(x[1])

for z in (Law.normal(dim=2), Law.uniform(dim=2)):
    q = packets.packet(G, at=[1.0, 0.0], std=[0.1, 0.8], distribution=z, pairs=50_000, seed=1, vectorized=True)
    print(f"{q.variance:.3f} ± {q.stderr['variance']:.3f}")
```

```text
1.692 ± 0.027
1.078 ± 0.005
```

The standard deviations are the same, and the first order gives 0.65 for both.

## When is the first order enough?

`scan` makes the error smaller, with the same draws. The scale s multiplies the covariance, so s = 0.25 halves the error. Each part is divided by s:

```python
s = packets.scan(F, at=x, cov=np.eye(2), scales=[1, 0.25, 0.0625], pairs=10_000, seed=0, gradient=lambda x: 2 * x)
print(s)
```

```text
10000 pairs, the same at every scale, 60006 evaluations of F
     scale                odd/s               even/s           variance/s               bias/s
         1       1.9901 ± 0.028        4.1741 ± 0.13        6.1642 ± 0.15        1.9919 ± 0.02
      0.25       1.9901 ± 0.028       1.0435 ± 0.033       3.0336 ± 0.053        1.9919 ± 0.02
    0.0625       1.9901 ± 0.028     0.26088 ± 0.0084        2.251 ± 0.033        1.9919 ± 0.02
first order: 2
```

Here even/s is 4s and odd/s does not move: at s = 0.0625, the first order misses about a ninth of the
variance. For a smooth F, odd/s and variance/s tend to Γ up to the standard error, which does not decrease with s, and even/s to 0. For the limits, see
{func}`~errorcalculus.limits.emergence` ({doc}`tutorial-limits`).

## An even part of zero does not mean that F is linear

The function x³ is odd about 0: its even part, its bias and its gradient there are 0. For a normal error of variance 1, its variance is
E[W⁶] = 15:

```python
c = packets.packet(lambda x: x * x * x, at=0.0, std=1.0, pairs=100_000, seed=0, vectorized=True, gradient=0.0)
print(c)
```

```text
packet of 100000 pairs, scale 1, 200006 evaluations of F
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

The last line tells that x³ is not linear. The *affine defect* is the variance left after subtracting the best straight line a + b·W.
Here this line is 3W, and 15 − 3² = 6 is left. For a linear function, the estimate varies around 0, and can be negative.

## A random simulator

A Monte Carlo code gives another result at each run, even at the same x. This internal noise adds to the effect of the error of x.
Here a code gives the fraction of 50 particles that cross a wall of thickness x, each with probability e⁻ˣ:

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

`estimand="mean"` asks for the variance of m(x + W), m(x) being the mean of the code over its runs. Here m(x) = e⁻ˣ, and the exact values are
0.00575 for the variance and 0.00743 for the bias. Each pair is run twice, with new random numbers. Multiplying the two runs, instead of squaring one,
removes the internal noise on average (for direct draws, see [Clements et al. 2024](references.md)). It is still in the values of the first run, `r.plus[0]`, whose variance is larger:

```python
print(f"{np.var(r.plus[0], ddof=1):.4f}")
```

```text
0.0102
```

A small part can then have a negative estimate. It is returned as it is, with a `PacketWarning`,
since replacing it by 0 would create a bias.

Use `"path"` if the same random numbers are kept when x changes. The result is then the variance of the change F(x + W, ω) − F(x, ω), where ω
stands for these numbers. The code must then draw the same numbers whatever x. `"mean"` does not need that.

## Values computed elsewhere

If the code runs outside Python, give its values at the points x + W and x − W to `from_pairs`, and F(x) for the bias.
The pairs are on the last axis: transpose a table with one line per computation. Keep `plus` and `minus` in the same order, or the two parts are wrong.
The noise of a random code is counted in the variance.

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

Every result holds these values, in `plus` and `minus`. They give the covariance of two outputs, split likewise:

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

The exact covariance is 2x₁ = √2. With `"mean"`, the first axis is that of the two runs: use `O[0, 0]` and `O[1, 1]`, one output from each run,
and the same for E.

## Common mistakes

- **Few pairs.** Below 1000 pairs, ± 2 standard errors can contain the exact value less often than 95 %.
- **No warning taken for a proof.** The variance of 1/x does not exist for a normal error. With a standard deviation of 20 %, 98 % of the packets of 1000 pairs give no warning.
- **A random code given as a function.** Its noise is counted in the variance. F is evaluated twice at 5 points (at x only below 100 pairs), and
  a `PacketWarning` says if they differ by more than 1 % of the standard deviation found.
- **A very large F.** If F is 10¹⁴ + x, the computer rounds it to a multiple of 1/64. This error is the same each time, and gives no warning:
  write F without its large constant, here x. To subtract 10¹⁴ from the value of F comes too late: the digits are already lost.
- **A seed fixed inside the code.** The noise is then frozen. With one point at a time, nothing can detect it. Draw from the `rng` that F receives.
- **The same draws for all the points.** With `vectorized=True`, draw separate numbers for each point: `rng.random((50, x.shape[-1]))`, not
  `rng.random(50)[:, None]`.
- **An event that is too rare.** If no change of F is seen, the answer is 0 ± 0, with a `PacketWarning`: a threshold may never have been reached.
- **A positive quantity known to 20 % or worse.** A normal error can bring it close to 0. Work with its logarithm (below).

Here x = 2 is known to about 50 %, F(x) = x^1.5, and the error is put on u = log x:

```python
h = packets.packet(lambda u: np.exp(u)**1.5, at=np.log(2.0), std=0.5, pairs=50_000, seed=0, vectorized=True)
print(f"{h.variance:.2f} ± {h.stderr['variance']:.2f}")
```

```text
10.85 ± 0.21
```

The distribution of x is then log-normal: state this choice with the result.

## What the method does not bring

- **No better precision on the variance.** 2N independent draws cost the same as N pairs, and often do better.
- **Not always a better precision on the bias.** For the same cost, the bias is more precise than with direct draws if `even` is smaller than `odd`, and less precise if it is larger.
