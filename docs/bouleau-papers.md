# Bouleau's papers, computed

The error calculus of N. Bouleau describes errors that are infinitely small. Take an error W of x, of mean 0, and √s W, the same error made
smaller. For a smooth function F, the variance and the bias of F(x + √s W), divided by s, tend to Γ[F] and A[F] when s goes to 0: these
limits are the numbers of the calculus. {doc}`packets` computes the variance and the bias for an error of a given size, without a derivative,
and its function `scan` makes this error smaller.

This page takes three published statements and compares them with the results for an error of a given size. A result differs from Γ or A for
two reasons: the random draws, whose effect the standard error measures, and the size of the error. The statements are about the limit, so
the second difference does not contradict them. For the papers, the page numbers are those of the arXiv preprints, unless the journal is
named.

## A portfolio insensitive to the volatility

**Source.** [Bouleau 2003b](references.md), section 4.2, paragraph a2, eq. (4.3), p. 12, and [Bouleau 2021](references.md), eq. (14.8) and
(14.9), p. 320.

**Statement.** In the Black–Scholes model, let V₀ be the price of an option at time 0, S₀ that of the stock, γ the second derivative of V₀
in S₀, T the maturity and σ the volatility. An error on σ gives Γ[V₀] = (T σ S₀² γ)² Γ[σ], so that a portfolio of a₁ options of one kind and
a₂ of another is insensitive to σ, Γ[V₀] = 0, as soon as a₁γ₁ + a₂γ₂ = 0.

Here the portfolio holds one call of strike 100 and a₂ calls of strike 130, with σ = 0.20 ± 0.04:

```python
import math
import numpy as np
from errorcalculus import packets

S0, rate, T = 100.0, 0.02, 1.0                               # price of the stock, interest rate, maturity in years
cdf = np.vectorize(lambda x: math.erfc(-x / math.sqrt(2)) / 2)

def d1(K, sigma):
    return (np.log(S0 / K) + (rate + sigma**2 / 2) * T) / (sigma * np.sqrt(T))

def call(K, sigma):
    sigma = np.abs(sigma)
    return S0 * cdf(d1(K, sigma)) - K * np.exp(-rate * T) * cdf(d1(K, sigma) - sigma * np.sqrt(T))

a2 = -np.exp((d1(130, 0.2)**2 - d1(100, 0.2)**2) / 2)        # minus the ratio of the two γ

def portfolio(sigma):
    return call(100, sigma) + a2 * call(130, sigma)

print(f"{a2:.3f} {portfolio(0.2):.2f}")
print(packets.scan(portfolio, at=0.2, std=0.04, scales=[1, 0.25, 0.0625], pairs=4000, seed=0, vectorized=True, gradient=0.0))
```

```text
-1.819 6.68
4000 pairs, the same at every scale, 24006 evaluations of F
     scale                odd/s               even/s           variance/s               bias/s
         1   0.005171 ± 0.00036     0.09914 ± 0.0058     0.10431 ± 0.0061     -0.22434 ± 0.005
      0.25 0.00048218 ± 6.2e-05    0.025903 ± 0.0018    0.026385 ± 0.0018    -0.22533 ± 0.0051
    0.0625 3.2471e-05 ± 4.6e-06  0.0064616 ± 0.00044  0.0064941 ± 0.00045    -0.22511 ± 0.0051
first order: 0
```

**What it shows.** The first order is 0, as announced, and variance/s does go to 0 with s. But an error of 0.04 is not infinitely small. At this
size the exact variance is 0.106: the price of the portfolio, 6.68, has a standard deviation of 0.33. Nearly all of it is in the even part,
which comes from the curvature of V₀ in σ. The call of strike 100 alone has a standard deviation of 1.56, so that the calls of strike 130
divide the error by about 5.

The curvature also creates a bias. If the error of σ has mean 0, the book gives ½ V₀″(σ) Γ[σ], and notes that this can be negative even for an
option with a convex payoff. Here the formula gives −0.228, and the exact bias is −0.2275.

Two details. The paper supposes in this paragraph that the payoff is continuously differentiable. That of a call is not, but its price is a
smooth function of σ. And a normal error of 20 % makes σ negative with a probability of 3·10⁻⁷. The code then takes |σ|. For a larger error, work
with log σ.

## The maximum of a random walk

**Source.** [Bouleau 2005](references.md), "Application", p. 10, and [Bouleau 2021](references.md), section 9.3.3, p. 186–187.

**Statement.** The steps of a random walk are independent, with mean 0 and variance 1. Their errors are not correlated, and the mean of their
error variance is 1. When the number n of steps goes to infinity, the mean of Γ[max Sₖ/√n], where Sₖ is the sum of the first k steps, tends to
the mean of the time when a Brownian motion on [0, 1] reaches its maximum.

This limit is ½. Take normal steps, and the same error variance, 1, for each. For n steps, Γ is then K/n, where K is the number of steps up to
the maximum, since the errors of the later steps do not count. The steps are symmetric, so that the mean of K/n is exactly (n + 1)/(2n). Here are
1000 walks of 256 steps, with a packet of 100 pairs for each, and errors of standard deviation 0.001:

```python
n = 256

def highest(steps):                                          # the steps are on the first axis
    return np.max(np.cumsum(steps, axis=0), axis=0) / np.sqrt(n)

walks = np.random.default_rng(0).normal(size=(1000, n))
v = [packets.packet(highest, at=w, std=0.001, pairs=100, seed=i, vectorized=True).variance / 0.001**2 for i, w in enumerate(walks)]
print(f"{np.mean(v):.3f} ± {np.std(v) / np.sqrt(1000):.3f}")
```

```text
0.496 ± 0.012
```

The exact mean of Γ is 0.502. This is a mean over the walks. One walk can behave differently, if two of its sums compete for the maximum:

```python
walk = walks[396]
sums = np.cumsum(walk) / np.sqrt(n)
print(np.argmax(sums) + 1, np.argmax(sums[100:]) + 101, f"{np.max(sums) - np.max(sums[100:]):.5f}")

gradient = (np.arange(n) <= np.argmax(sums)) / np.sqrt(n)
q = packets.scan(highest, at=walk, std=1.0, scales=[1e-4, 1e-6, 1e-8], pairs=10_000, seed=0, vectorized=True, gradient=gradient)
print(f"first order {q.first_order:.3f}")
for s, odd, even in zip(q.scales, q.odd_rate, q.even_rate):
    print(f"error {np.sqrt(s):.4f}: odd/s {odd:.3f}, even/s {even:.3f}")
```

```text
61 249 0.00045
first order 0.238
error 0.0100: odd/s 0.402, even/s 0.065
error 0.0010: odd/s 0.307, even/s 0.046
error 0.0001: odd/s 0.237, even/s 0.000
```

**What it shows.** The maximum is reached at step 61, and the sum at step 249 is lower by 0.00045 only. The gradient follows step 61, so that
Γ = 61/256 = 0.238. This is the right variance/s for errors of 0.0001. Errors of 0.01 are still small compared with the steps, but the maximum can
then be near either place, and the variance is about twice Γ. The smaller the error, the rarer such walks are.

## Estimating the square of a parameter

**Source.** [Bouleau and Chorro 2004](references.md), Proposition 4.1, p. 309 of the journal. The example is in the longer preprint, with
Proposition 4.3.6 and section 4.3.3, p. 18–20.

**Statement.** The mean θ of a normal distribution of variance 1 is estimated from n measurements, and a = θ² is wanted. When n goes to
infinity, n times the mean square error of the estimate of a tends to Γ[a] = 4a. And 4a < 1/J(a), where J(a) is the Fisher information on a
of a measurement whose mean is √a or −√a, with probability ½ each.

The paper takes θ between −1 and 1. The estimate is θ + W, the mean of the measurements, where W is normal with variance 1/n. The packet is then the
experiment itself:

```python
a, n = 0.01, 100
square = packets.packet(lambda t: t**2, at=np.sqrt(a), std=1 / np.sqrt(n), pairs=20_000, seed=0, vectorized=True, gradient=2 * np.sqrt(a))
print(square)
print(f"{n * (square.variance + square.bias**2):.3f}")
```

```text
packet of 20000 pairs, scale 1, 40006 evaluations of F
                   estimate standard error
F(x)                   0.01
first order          0.0004
odd             0.000398381        4.1e-06
even            0.000206309        6.3e-06
variance        0.000604691        9.7e-06
std               0.0245905         0.0002
bias             0.00995954         0.0001
affine defect   0.000207963        4.4e-06
0.070
```

**What it shows.** For n = 100, n times the mean square error is exactly 4a + 3/n = 0.07, and Γ gives 0.04. The difference is large because
θ = 0.1 is not larger than the error 1/√n = 0.1. It goes to 0 when n increases, as the proposition says.

The bound 1/J(a) is 2.04 here, 51 times 4a. It belongs to another experiment, and the paper keeps the two apart: the sign is
drawn again for each measurement, so that the mean of the measurements tends to 0. The mean of their squares, minus 1, still estimates a:

```python
rng = np.random.default_rng(0)
measurements = rng.choice([-1, 1], size=(20_000, n)) * np.sqrt(a) + rng.normal(size=(20_000, n))
error = np.mean(measurements**2, axis=1) - 1 - a
print(f"{n * np.mean(error**2):.2f}")
```

```text
2.05
```

The exact value is 2 + 4a = 2.04. With one θ common to all the measurements, a is known much better.

## When not to use packets

```{note}
The packet method is for a random error. A value Y rounded to the nearest graduation of an instrument has an error that is a function of Y.
[Bouleau 2007](references.md), Theorem 4, p. 7–8, shows that this error acts like a uniform noise when the step h of the graduation is small. If
Y has a regular density, the mean square error of φ(Y) is then close to h² E[φ′(Y)²]/12, and its mean error to h² E[φ″(Y)]/24. These are
averages over Y. For one given value of Y, the reading is always the same, and a packet with a uniform error would give a variance that does
not exist.

Even on average, the step must be small. For Y normal of variance 1, the mean square error of Y is 0.9 % below h²/12 for h = 2, and 35 % below
for h = 4, when a graduation is at the mean of Y. It is about as much above when the mean is midway between two graduations.

If the instrument always rounds down, the mean error is about −h/2 (remark 2, p. 9). This error is not symmetric, and `packets` refuses such a distribution.

For a graduation, use {func}`~errorcalculus.limits.weak_limits`, with the example of section 5 of {doc}`tutorial-limits`.
```
