# Examples: uncertainty budgets

Two budgets published by the Joint Committee for Guides in Metrology are computed again here, and the results compared
with the published numbers: the calibration of a gauge block (the [GUM](references.md), H.1) and the comparison loss of
a microwave power meter ([JCGM 101](references.md), Supplement 1 to the GUM, 9.4). The GUM writes numbers with a decimal
comma, this page with a point.

The words correspond as follows, for a result y = f(x₁, …, xₙ):

| GUM | errorcalculus |
|---|---|
| estimate xᵢ, standard uncertainty u(xᵢ) | `m.input(x, std=u)` |
| combined standard uncertainty u_c(y), first order (5.1.2, equation (10)) | `y.std` |
| the component uᵢ(y) = \|∂f/∂xᵢ\| u(xᵢ), squared | an entry of `ec.contributions(y)` |
| covariance u(xᵢ, xⱼ) | `m.correlated([x1, x2], std=…, corr=…)`, or `cov=…` |

The *bias* of this library is the mean shift that the curvature of f creates (defined below). It is not the bias of an
instrument: a known systematic error is corrected before the budget, as the GUM assumes (3.2.4).

## From the data to a standard deviation

`std` is always one standard deviation. Data sheets and certificates give other numbers:

| The information | `std` | Source |
|---|---|---|
| n repeated readings of standard deviation s, their mean being used | s/√n | GUM 4.2.3 |
| an expanded uncertainty U, with its coverage factor k | U/k | GUM 4.3.3 |
| limits ±U said to hold at 95 %, for normal errors | U/1.96 | GUM 4.3.4 |
| limits ±a, all values between them equally probable (rectangular distribution) | a/√3 | GUM 4.3.7 |
| limits ±a, values near the centre more probable (triangular distribution) | a/√6 | GUM 4.3.9 |
| a sinusoidal cycle of amplitude a (arcsine, or U-shaped, distribution) | a/√2 | JCGM 101, 6.4.6 |

## The calibration of a gauge block

A gauge block of nominal length 50 mm is compared with a standard of known length l_s; the comparator gives the
difference d of the two lengths. The blocks are not at 20 °C, the temperature at which lengths are defined: with θ the
deviation of the block from 20 °C, θ − δθ that of the standard, α_s the expansion coefficient of the standard and α_s +
δα that of the block, d = l (1 + (α_s + δα) θ) − l_s (1 + α_s (θ − δθ)). The length l at 20 °C follows. The GUM first
simplifies this expression (H.3); here it is not needed:

```python
def gauge(ls, d_mean, d1, d2, alpha_s, theta_mean, cycle, d_alpha, d_theta):
    d = d_mean + d1 + d2                             # mean reading, random and systematic effects of the comparator
    theta = theta_mean + cycle                       # mean temperature, and its cyclic variation
    return (ls * (1 + alpha_s * (theta - d_theta)) + d) / (1 + (alpha_s + d_alpha) * theta)
```

Each input is declared from what H.1.3 says of it, in nm and °C. An effect whose best estimate is 0 is an input of value
0. `order=2` propagates the bias as well as the standard deviation, and `bias=0.0` states that the errors of the input
have mean 0:

```python
import math
import errorcalculus as ec

m = ec.Model(order=2)
inputs = [
    m.input(50_000_623.0, std=75 / 3, bias=0.0, name="ls"),                    # certificate: U = 75 nm, k = 3
    m.input(215.0, std=13 / math.sqrt(5), bias=0.0, name="d_mean"),            # mean of 5 readings, s = 13 nm
    m.input(0.0, std=10 / 2.57, bias=0.0, name="d1"),                          # 10 nm at 95 %, t-factor of 6 readings
    m.input(0.0, std=20 / 3, bias=0.0, name="d2"),                             # 20 nm at three standard deviations
    m.input(11.5e-6, std=2e-6 / math.sqrt(3), bias=0.0, name="alpha_s"),       # rectangular, ± 2e-6 per °C
    m.input(-0.1, std=0.2, bias=0.0, name="theta_mean"),                       # 19.9 °C, standard uncertainty 0.2 °C
    m.input(0.0, std=0.5 / math.sqrt(2), bias=0.0, name="cycle"),              # U-shaped, amplitude 0.5 °C
    m.input(0.0, std=1e-6 / math.sqrt(3), bias=0.0, name="d_alpha"),           # rectangular, ± 1e-6 per °C
    m.input(0.0, std=0.05 / math.sqrt(3), bias=0.0, name="d_theta"),           # rectangular, ± 0.05 °C
]
length = gauge(*inputs)
print(round(length.value), round(length.std, 1))     # 50000838 31.7
```

The GUM gives l = 50.000 838 mm and u_c(l) = 32 nm (H.1.5). The budget, line by line, in nm:

```python
for name, variance in ec.contributions(length).items():
    print(f"{name:<11}{variance ** 0.5:5.1f}")
```

```text
ls          25.0
d_mean       5.8
d1           3.9
d2           6.7
alpha_s      0.0
theta_mean   0.0
cycle        0.0
d_alpha      2.9
d_theta     16.6
```

These are the components of Table H.1 of the GUM: 25, 5.8, 3.9, 6.7, 0, 0, 2.9 and 16.6 nm (its line θ gathers
`theta_mean` and `cycle`). The contributions are variances, whose sum is `length.std ** 2`: take their square roots to
read them in nm, and add their squares, not the roots.

### What the first order does not see

Three lines are 0, that of α_s and the two parts of θ, although these inputs have an uncertainty. The length depends on
them through the products δα·θ and α_s·δθ, and the estimates of δα and δθ are 0: the sensitivity coefficients vanish at
this point. The product of the two errors is a term of the second order, which `std` leaves out.
{func}`~errorcalculus.compare_methods` computes the same function of the same inputs by other methods
({doc}`comparison`):

```python
check = ec.compare_methods(gauge, inputs, methods=("calculus", "taylor2", "monte_carlo", "sigma_points"), seed=1)
for name, result in check.results.items():
    print(f"{name:<13}{result.variance ** 0.5:5.1f}")
```

```text
calculus      31.7
taylor2       33.8
monte_carlo   33.8
sigma_points  31.7
```

`"taylor2"` keeps the second-order terms of the variance, for normal errors, and `"monte_carlo"` simulates a million
sets of normal errors. Both give the 34 nm of the GUM, which adds the two terms l_s u(δα) u(θ) = 11.7 nm and l_s u(α_s)
u(δθ) = 1.7 nm (H.1.7). `"sigma_points"` moves one source of error at a time: it does not see a product of two of them,
and its agreement with the first order proves nothing here.

No warning announces this case. **A line at 0 for an input that has an uncertainty is the sign to look for**: compare
then with `"taylor2"`. The bias, on the other hand, is negligible: two independent errors of mean 0 have a product of
mean 0.

```python
print(abs(length.bias) < 1e-6)                       # True: less than 1e-6 nm
```

## The comparison loss of a power meter

A power meter and a standard receive the same signal; the meter reflects a part of it, by a complex coefficient X₁ +
jX₂. The relative loss is δY = X₁² + X₂² (JCGM 101, 9.4.1). A good meter is one whose coefficient is estimated at 0,
with a standard uncertainty of 0.005 on each part:

```python
def loss(x1, x2):
    return x1 ** 2 + x2 ** 2

m = ec.Model(order=2)
x1 = m.input(0.0, std=0.005, bias=0.0, name="x1")
x2 = m.input(0.0, std=0.005, bias=0.0, name="x2")
dy = loss(x1, x2)
print(dy.value, dy.std, dy.bias)                     # 0.0 0.0 5e-05
```

Both derivatives vanish: the first order gives a standard deviation of 0, "incorrectly", as the Supplement says
(9.4.2.2.1). The bias does not vanish: the loss is a sum of squares, 0 at the estimate and positive everywhere else, and
its mean is 50·10⁻⁶, the published value (Table 8). `summary` warns that the standard deviation is not to be used here:

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    summary = dy.summary()
print(caught[0].category.__name__)                   # DegenerateFirstOrderWarning
print(summary.corrected_value)                       # 5e-05, value + bias
```

The Supplement treats six cases: three values of x₁, with x₂ = 0, and a correlation r of the two errors of 0 or 0.9.
`"taylor2"` gives the standard deviation; the function is quadratic and the errors are normal: it is exact. In units of
10⁻⁶:

```python
print("   x1    r  value  value+bias  std  taylor2")
for r in (0.0, 0.9):
    for x in (0.0, 0.010, 0.050):
        m = ec.Model(order=2)
        pair = m.correlated([x, 0.0], std=[0.005, 0.005], corr=[[1, r], [r, 1]], bias=0.0, names=["x1", "x2"])
        dy = loss(*pair)
        second = ec.compare_methods(loss, pair, methods=("taylor2",)).results["taylor2"]
        a, b, c, d = (1e6 * v for v in (dy.value, dy.value + dy.bias, dy.std, second.variance ** 0.5))
        print(f"{x:.3f}  {r}  {a:5.0f}  {b:10.0f}  {c:3.0f}  {d:7.0f}")
```

```text
   x1    r  value  value+bias  std  taylor2
0.000  0.0      0          50    0       50
0.010  0.0    100         150  100      112
0.050  0.0   2500        2550  500      502
0.000  0.9      0          50    0       67
0.010  0.9    100         150  100      121
0.050  0.9   2500        2550  500      505
```

The columns `value+bias` and `taylor2` are the analytical results of Tables 8 and 9 of the Supplement; `value` and `std`
are those of the GUM at the first order. For correlated errors, the GUM has no formula of the second order (9.4.3.1.1).

At x₁ = 0.010 the first order gives 100 ± 100 and no warning, where the mean is 150: the bias is half the standard
deviation. At x₁ = 0.050 it is a tenth of it. **Compare the bias with the standard deviation**: when it is not small,
neither the value nor the first-order standard deviation can be reported alone.

## Add the bias, or subtract it?

`bias` is the mean of f(x + h) − f(x), where x is the declared value and h its error. If x is your estimate and x + h
the true value (the point of view of Supplement 1, whose distributions describe what is known of the true value), the
mean of the quantity is value + bias: **add** it. If x + h is your measurement and x the fixed true value, the result
computed from the measurement is too large by the bias, on average: **subtract** it.

The tables above, and `corrected_value` in a summary, are the first reading; so is the GUM, when it corrects a height l
cos β measured with a device whose tilt β, in a fixed plane, is estimated at 0, and takes l (1 − u²(β)/2) (F.2.4.4).
Here is the second. The true coefficient is 0.010, the true loss 100·10⁻⁶; the coefficient is measured a million times,
and the loss computed each time:

```python
import numpy as np

m = ec.Model(order=2)
dy = loss(m.input(0.010, std=0.005, bias=0.0), m.input(0.0, std=0.005, bias=0.0))
readings = np.array([[0.010], [0.0]]) + 0.005 * np.random.default_rng(1).standard_normal((2, 1_000_000))
mean = loss(*readings).mean()
print(round(mean * 1e6), round((mean - dy.bias) * 1e6))            # 150 100
```

The mean of the computed losses is too large by the bias, and stays so however many are averaged: only its scatter
decreases. (In practice x is not known, and the bias is computed at the measurement; for a quadratic function it is the
same everywhere.) The two readings answer two different questions; say in the report which one is used.

## What the library does not do

**Coverage factors and degrees of freedom.** The library knows standard deviations, not how well each is known. The
effective number of degrees of freedom of the GUM (G.4.1) follows from the contributions and from the numbers of Table
H.1:

```python
degrees = {"ls": 18, "d_mean": 24, "d1": 5, "d2": 8, "d_alpha": 50, "d_theta": 2}
parts = ec.contributions(length)
effective = length.gamma ** 2 / sum(parts[name] ** 2 / nu for name, nu in degrees.items())
print(round(effective, 1))                           # 16.7
print(round(2.92 * length.std))                      # 92
```

The GUM finds 16.7 as well, reads t₉₉(16) = 2.92 in its Table G.2, and gives U₉₉ = 93 nm, from the rounded u_c = 32 nm
(H.1.6).

**Distributions.** The first order and the bias depend on the standard deviations and the correlations, not on the shape
of the distributions. A coverage interval depends on the shape: for x₁ = x₂ = 0, the shortest 95 % interval of the loss
is [0, 150·10⁻⁶] (Table 8), which no "± 2 std" gives. `compare_methods` returns a bias and a variance, not quantiles,
and draws all the errors from one distribution, normal by default. For an interval, or for inputs of different
distributions, simulate the function yourself: `gauge` and `loss` accept NumPy arrays as they are.

**Standard deviations that are themselves uncertain.** The Supplement gives 36 nm, not 34, for the gauge block (Table
11): it draws l_s and the three parts of d from Student's t-distributions, whose standard deviations are √(ν/(ν − 2))
times larger for ν degrees of freedom, and widens the two rectangular distributions of uncertain limits. If you follow
this convention, declare these larger standard deviations.

## Your own budget

1. Write the function on ordinary numbers and test it, with consistent units.
2. Declare one input per independent effect, including those estimated at 0, with the table of the second section;
   inputs that share a cause (the same instrument, the same standard) are correlated: use `m.correlated`, or write the
   common effect as an input of its own.
3. Read `ec.contributions`: the largest line says what to improve, a line at 0 calls for step 4.
4. Run `compare_methods` with `"taylor2"` and `"monte_carlo"`; a gap that matters means that the first order is not
   enough. Where these two differ from each other, the second order is not enough either: keep the simulation.
5. Compare the bias with the standard deviation, and choose its sign as above.
