# Examples: uncertainty budgets

Two budgets published by the Joint Committee for Guides in Metrology are computed again here, and the results compared
with the published numbers: the calibration of a gauge block (the [GUM](references.md), H.1) and the comparison loss of
a microwave power meter ([JCGM 101](references.md), Supplement 1 to the GUM, 9.4).

The words correspond as follows, for a result y = f(x₁, …, xₙ):

| GUM | errorcalculus |
|---|---|
| estimate xᵢ, standard uncertainty u(xᵢ) | `m.input(x, std=u)` |
| combined standard uncertainty u_c(y), first order (5.1.2, equation (10)) | `y.std` |
| the square uᵢ²(y) of the component uᵢ(y) = \|∂f/∂xᵢ\| u(xᵢ), for independent inputs | an entry of `ec.contributions(y)` |
| uncertainty budget, as Table H.1 | `print(ec.budget(y))` |
| covariance u(xᵢ, xⱼ) | `m.correlated([x1, x2], std=…, corr=…)`, or `cov=…` |

The *bias* that the library computes here is the mean shift that the curvature of f creates (defined below). It is not
the bias of an instrument: a known systematic error is corrected before the budget, as the GUM assumes (3.2.4).

## From the data to a standard deviation

`std` is always one standard deviation. Data sheets and certificates give other numbers:

| The information | `std` | `df` | Source |
|---|---|---|---|
| n repeated readings of standard deviation s, their mean being used | s/√n | n − 1 | GUM 4.2.3 |
| the same, s being known from other, more numerous readings | s/√n | that of s: N − 1 for N readings | GUM 4.2.4 |
| an uncertainty U equal to k standard deviations | U/k | ν, if the certificate gives it | GUM 4.3.3 |
| limits ±U said to hold at 95 %, for normal errors | U/1.96 | | GUM 4.3.4 |
| the same, U being computed from n readings only | U/t₉₅(n − 1) | n − 1 | GUM G.3.2, Table G.2 |
| limits ±a, all values between them equally probable (rectangular distribution) | a/√3 | | GUM 4.3.7 |
| limits ±a, values near the centre more probable (triangular distribution) | a/√6 | | GUM 4.3.9 |
| a sinusoidal cycle of amplitude a (arcsine, or U-shaped, distribution) | a/√2 | | JCGM 101, 6.4.6 |

`df` is the number of degrees of freedom of `std`. It serves only for an interval ("An interval at 95 %" below); where the column is
empty, leave it out. A certificate that gives U = 0.06 at k = 2 with ν = 30 is declared by `std=0.06 / 2, df=30`.

The last three can be declared as they are, `std=ec.rectangular(a)`, `std=ec.triangular(a)` and `std=ec.u_shaped(a)`: the
standard deviation is the same, and a simulation then follows the distribution (see "A distribution for each input").

## The calibration of a gauge block

A gauge block of nominal length 50 mm is compared with a standard of known length l_s; the comparator gives the
difference d of the two lengths. The blocks are not at 20 °C, the temperature at which lengths are defined: with θ the
deviation of the block from 20 °C, θ − δθ that of the standard, α_s the expansion coefficient of the standard and α_s +
δα that of the block, d = l (1 + (α_s + δα) θ) − l_s (1 + α_s (θ − δθ)). The length l at 20 °C follows. The GUM first
simplifies this expression, in its equation (H.3); here it is not needed:

```python
def gauge(ls, d_mean, d1, d2, alpha_s, theta_mean, cycle, d_alpha, d_theta):
    d = d_mean + d1 + d2                             # mean reading, random and systematic effects of the comparator
    theta = theta_mean + cycle                       # mean temperature, and its cyclic variation
    return (ls * (1 + alpha_s * (theta - d_theta)) + d) / (1 + (alpha_s + d_alpha) * theta)
```

Each input is declared from what H.1.3 says of it, in nm and °C. An effect whose best estimate is 0 is an input of value
0. `order=2` propagates the bias as well as the standard deviation, and `bias=0.0` states that the errors of the input
have mean 0. The degrees of freedom are those of Table H.1:

```python
import math
import errorcalculus as ec

m = ec.Model(order=2)
inputs = [
    m.input(50_000_623.0, std=75 / 3, df=18, bias=0.0, name="ls"),             # certificate: U = 75 nm, k = 3
    m.input(215.0, std=13 / math.sqrt(5), df=24, bias=0.0, name="d_mean"),     # 5 readings; s = 13 nm, from 25 others
    m.input(0.0, std=10 / 2.57, df=5, bias=0.0, name="d1"),                    # 10 nm at 95 %, t-factor of 6 readings
    m.input(0.0, std=20 / 3, df=8, bias=0.0, name="d2"),                       # 20 nm at three standard deviations
    m.input(11.5e-6, std=2e-6 / math.sqrt(3), bias=0.0, name="alpha_s"),       # rectangular, ± 2e-6 per °C
    m.input(-0.1, std=0.2, bias=0.0, name="theta_mean"),                       # 19.9 °C, standard uncertainty 0.2 °C
    m.input(0.0, std=0.5 / math.sqrt(2), bias=0.0, name="cycle"),              # U-shaped, amplitude 0.5 °C
    m.input(0.0, std=1e-6 / math.sqrt(3), df=50, bias=0.0, name="d_alpha"),    # rectangular, ± 1e-6 per °C
    m.input(0.0, std=0.05 / math.sqrt(3), df=2, bias=0.0, name="d_theta"),     # rectangular, ± 0.05 °C
]
length = gauge(*inputs)
print(round(length.value), round(length.std, 1))     # 50000838 31.7
```

The GUM gives l = 50.000 838 mm and u_c(l) = 32 nm (H.1.5). The budget, in nm (`inf` marks a standard deviation declared without `df`):

```python
print(ec.budget(length))
```

```text
result: 50000838 ± 32 [bias 2e-07]
input            std  sensitivity  component    df  share of variance
ls                25            1         25    18             62.4 %
d_mean          5.81            1       5.81    24              3.4 %
d1              3.89            1       3.89     5              1.5 %
d2              6.67            1       6.67     8              4.4 %
alpha_s     1.15e-06         21.5   2.48e-05   inf              0.0 %
theta_mean       0.2     -0.00247   0.000495   inf              0.0 %
cycle          0.354     -0.00247   0.000874   inf              0.0 %
d_alpha     5.77e-07        5e+06       2.89    50              0.8 %
d_theta       0.0289         -575       16.6     2             27.5 %
total                                   31.7  16.7            100.0 %
```

The components are the numbers of Table H.1 of the GUM: 25, 5.8, 3.9, 6.7, 0, 0, 2.9 and 16.6 nm. (The table also gathers the
three parts of d in one component, 9.7 nm, and `theta_mean` and `cycle` in one line θ.) The entries of
`ec.contributions(length)` are variances, whose sum is `length.std ** 2`: take their square roots to read them in nm, and add their squares, not the roots.

`print(ec.budget(length))` prints a ready table. For a report in LaTeX, choose the columns and write the rows from its lines, here the
component in nm and the share of the variance:

```python
for line in ec.budget(length).lines:
    name = line.group.replace("_", r"\_")
    print(rf"{name} & {line.component:.1f} & {100 * line.share:.1f}\,\% \\")
```

```text
ls & 25.0 & 62.4\,\% \\
d\_mean & 5.8 & 3.4\,\% \\
d1 & 3.9 & 1.5\,\% \\
d2 & 6.7 & 4.4\,\% \\
alpha\_s & 0.0 & 0.0\,\% \\
theta\_mean & 0.0 & 0.0\,\% \\
cycle & 0.0 & 0.0\,\% \\
d\_alpha & 2.9 & 0.8\,\% \\
d\_theta & 16.6 & 27.5\,\% \\
```

### What the first order does not see

Three lines have a share of 0, that of α_s and the two parts of θ, although these inputs have an uncertainty. The length depends on
them through the products δα·θ and α_s·δθ, and the estimates of δα and δθ are 0: the sensitivity coefficients vanish at
this point, or nearly so. The product of the two errors is a term of the second order, which `std` leaves out.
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

`"monte_carlo"` simulates a million sets of normal errors. `"taylor2"` adds to the variance the terms that come from the
second derivatives, for normal errors too. Both give the 34 nm of the GUM, which adds the two terms l_s u(δα)
u(θ) = 11.7 nm and l_s u(α_s) u(δθ) = 1.7 nm (H.1.7). `"sigma_points"` moves one source of error at a time: it sees
neither a product of two of them nor the effect of a square on the variance, so its agreement proves nothing.

**No warning announces this case, and the budget does not show it reliably. Run this comparison for every budget.** An
input whose sensitivity is exactly 0 has no line at all: with the simplified equation (H.3) of the
GUM, `alpha_s`, `theta_mean` and `cycle` are missing. Look for the inputs that you declared and that the table does not show. An
input whose sensitivity is only small has a line that looks negligible: with the estimates δα = 0.05·10⁻⁶ and δθ =
0.002, the three lines are 0.1, 0.5 and 0.9 nm, and `std` is still 31.7 nm where `"taylor2"` gives 33.8.

`"taylor2"` is not the whole second order: the GUM (5.1.2, note) also has terms with third derivatives, negligible here.
For x³ at x = 1 ± 0.1, the variance is 0.0900 at the first order, 0.0918 by `"taylor2"` and 0.0936 in truth.

## The comparison loss of a power meter

A power meter and a standard receive the same signal; the meter reflects a part of it, by a complex coefficient X₁ +
jX₂. The relative loss is δY = X₁² + X₂² (JCGM 101, 9.4.1). A good meter is one whose coefficient is estimated at 0,
with a standard uncertainty of 0.005 on each part:

```python
def loss(x1, x2):
    return x1 ** 2 + x2 ** 2

m = ec.Model(order=2)
x1, x2 = (m.input(0.0, std=0.005, bias=0.0, name=name) for name in ("x1", "x2"))
dy = loss(x1, x2)
print(dy.value, dy.std, dy.bias)                     # 0.0 0.0 5e-05
```

Both derivatives vanish: the first order gives a standard deviation of 0, "incorrectly", as the Supplement says
(9.4.2.2.1). The bias does not vanish: the loss is a sum of squares, 0 at the estimate and positive everywhere else, and
its mean is 50·10⁻⁶, the published value (Table 8). `dy.summary()` warns that the standard deviation is not to be used
here (`DegenerateFirstOrderWarning`).

The Supplement treats six cases: three values of x₁, with x₂ = 0, and a correlation r of the two errors of 0 or 0.9.
`"taylor2"` gives the standard deviation, exactly: the function is quadratic and the errors are normal. In 10⁻⁶:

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

`bias` is the mean of f(x + h) − f(x), x being the declared value and h its error. It answers two questions.

**The declared value is the true value: what is the mean of the results?** Each result is computed from a measurement
x + h. Their mean is value + bias: for a true coefficient 0.010, the true loss is 100·10⁻⁶ and the computed losses are
150·10⁻⁶ on average. The result computed from a measurement is too large by the bias, on average.

**The declared value is a measurement: what is the true value?** There are two answers, and they differ. For the
measured coefficient 0.010:

- value − bias = 50·10⁻⁶ is the estimate that is right on average over repeated measurements: **subtract** the bias to
  remove the excess of the first question. It can fall outside the possible values: for a measured coefficient 0,
  value − bias is −50·10⁻⁶, and a loss is never negative;
- value + bias = 150·10⁻⁶ is the mean of the distribution that Supplement 1 gives to the true value, centred on the
  measurement: **add** the bias in a budget that follows it. The tables above are of this kind; `mean_value`, in a
  summary, is always value + bias. The GUM itself reports f(x), without the bias (4.1.4), except in a case such as the
  height l cos β measured with a device whose tilt β, in a fixed plane, is estimated at 0: it takes l (1 − u²(β)/2)
  (F.2.4.4).

Say in the report which one is used. Here is the excess, and its correction: the true coefficient is 0.010, it is
measured a million times, and the loss computed each time:

```python
import numpy as np

m = ec.Model(order=2)
dy = loss(m.input(0.010, std=0.005, bias=0.0), m.input(0.0, std=0.005, bias=0.0))
readings = np.array([[0.010], [0.0]]) + 0.005 * np.random.default_rng(1).standard_normal((2, 1_000_000))
mean = loss(*readings).mean()
print(round(mean * 1e6), round((mean - dy.bias) * 1e6))            # 150 100
```

The mean of the computed losses is too large by the bias, and stays so however many are averaged: only its scatter
decreases. (In practice the bias is computed at the measurement; for a quadratic function it is the same everywhere.)

## Correlated inputs

A liquid is weighed by difference: full bottle 78.000 g, empty bottle 68.000 g, each with a standard deviation of 0.005
g and a correlation of 0.8, because the two readings share the errors of the balance:

```python
m = ec.Model(order=2)
full, empty = m.correlated([78.0, 68.0], std=[0.005, 0.005], corr=[[1, 0.8], [0.8, 1]], bias=0.0, names=["full", "empty"])
liquid = full - empty
print(round(liquid.std, 4))                          # 0.0032
print(list(ec.contributions(liquid)))                # ['c0']
print(m.members["c0"])                               # ('full', 'empty')
```

Independent errors would give 0.0071 g. **Correlated inputs share one line of the budget**, that of their group, named
`c0` unless `group=` names it (`m.members` gives its inputs), and an input that contributes nothing is hidden in it. To read one line per effect, declare the effects instead of
the correlation: `balance`, of standard deviation 0.005 √0.8, added to both readings, and an error of 0.005 √0.2 for
each. The standard deviation is the same, and `balance` has no line: its error cancels.

## A distribution for each input

The first order and the bias depend on the standard deviations and the correlations, not on the shape
of the distributions. **The second order of the variance depends on the shape** when the effect of an input is not
linear: the square of an error of mean 0 has the variance 2σ⁴ if the error is normal, 0.8σ⁴ if it is rectangular, 0.5σ⁴
if it is U-shaped. **A coverage interval always depends on the shape.** Take l cos β, with
l = 2500.0 ± 0.3 mm (normal) and a tilt β between −2° and 2° (rectangular). Without the distributions, `"taylor2"` and the
simulation suppose normal errors; the right simulation is written by hand:

```python
def projected(l, beta):
    return l * np.cos(beta)

m, bound, rng = ec.Model(order=2), math.radians(2), np.random.default_rng(1)
inputs = [m.input(2500.0, std=0.3, bias=0.0), m.input(0.0, std=bound / math.sqrt(3), bias=0.0)]
normal = ec.compare_methods(projected, inputs, methods=("monte_carlo",), seed=1).results["monte_carlo"]
own = projected(2500 + 0.3 * rng.standard_normal(1_000_000), rng.uniform(-bound, bound, 1_000_000))
print(round(normal.variance ** 0.5, 2), round(own.std(), 2))                 # 0.78 0.54
```

The right value is 0.54 (F.2.4.4 gives the variance of the rectangular case); `"taylor2"` gives 0.78 as well. With
the distribution in the place of the standard deviation, there is nothing else to write:

```python
inputs = [m.input(2500.0, std=0.3, bias=0.0), m.input(0.0, std=ec.rectangular(bound), bias=0.0)]
result = ec.compare_methods(projected, inputs, methods=("monte_carlo",), seed=1).results["monte_carlo"]
coverage = result.interval(0.95)
low, high = coverage
print(round(result.variance ** 0.5, 2), round(low, 2), round(high, 2))       # 0.54 2498.37 2500.4
print(round(coverage.low_stderr, 3), round(coverage.high_stderr, 3))         # 0.001 0.001
```

`ec.rectangular(a)`, `ec.triangular(a)` and `ec.u_shaped(a)` take the limit a of the table of the second section, and compute the
standard deviation. `ec.student(s / math.sqrt(n), n - 1)` is the distribution that the Supplement gives to the mean of n readings
(6.4.9); its standard deviation is larger than s/√n, and exists from four readings on. If the function contains the square of this
input, its variance exists from six readings on, and the simulated variance has a standard error from ten on; the interval below
needs neither. Below five degrees of freedom, the simulated variance converges slowly, and near two it has no meaning; the ends
of the interval are right. An input declared with a number is
simulated as normal, and correlated inputs as jointly normal. If the number was given with `df=`, or by `m.readings`, it is taken as known, and the
interval below is too narrow: see "Which interval". `repr` of an input shows its distribution, and `result.notes` those that were
simulated.

`interval(0.95)` holds 95 % of the simulated values, with as many values below it as above it (7.7 of the Supplement). Its ends are
estimates: `low_stderr` and `high_stderr` say how much another seed would move them. When the values accumulate at a limit, ask
for the shortest interval, which has no standard errors ({doc}`comparison` says why). For the loss of the power meter with x₁ = x₂ = 0 and r = 0, it is [0, 150·10⁻⁶] (Table 8), which no
"± 2 std" gives:

```python
m = ec.Model(order=2)
pair = [m.input(0.0, std=0.005, bias=0.0) for _ in range(2)]
result = ec.compare_methods(loss, pair, methods=("monte_carlo",), seed=1).results["monte_carlo"]
for interval in (result.interval(0.95), result.interval(0.95, shortest=True)):
    print(f"[{1e6 * interval.low:.0f}, {1e6 * interval.high:.0f}]")
```

```text
[1, 185]
[0, 150]
```

The distribution of this loss is exponential: the exact ends are 1.3 and 184.4 for the first interval, 0 and 149.8 for the second.

## An interval at 95 %

The interval of the section above is read on a simulation. The one below is computed from `std`, without a simulation.

A standard deviation estimated from a few readings is itself uncertain. Its number of degrees of freedom ν says how well it is
known: n − 1 for n readings, n − p for a fit of p parameters to n points. For one that you judge right to within a fraction r of
itself, the GUM takes ν = 1/(2r²) (G.4.2), that is 8 for 25 %. Give ν by `df=`; without it, the standard deviation counts as
known. For repeated readings, `m.readings` computes the mean, s/√n and n − 1:

```python
readings = np.array([10.3, 9.8, 10.6, 10.1, 10.2])
m = ec.Model(order=1)
x = m.readings(readings)
print(x.interval(0.95))                              # 10.20 ± 0.36 (95 %, k = 2.78, df = 4)
```

The interval is value ± k·`std`; k is the factor of Student's t for ν degrees of freedom, 1.96 at 95 % when every standard deviation is
known. `x.interval(0.95)` has the fields `k`, `half_width`, `low`, `high`. `df = inf` in the printed text means that every
standard deviation counts as known: check that no `df` was forgotten. (An input declared by `ec.student` counts as known here too.
A warning says what to declare instead when the interval is too narrow by more than 1 %; it can also be too wide, by 45 % at the level 68 %
for `ec.student(s, 3)`, without a warning: see "Which interval".) `f"{x.interval():.3f}"` sets the number of decimals. An
interval is asked by its level: for U at k = 2, take `2 * y.std`; it holds about 95 % only when `df` is large.

The gauge block again:

```python
print(length.interval(0.99))                         # 50000838 ± 92 [bias 2e-07] (99 %, k = 2.90, df = 16.7)
```

`length.df`, on the last line of the budget above, is the effective number of degrees of freedom of the GUM (G.4.1), by the
formula of Welch and Satterthwaite, ν = u⁴ / Σ (uᵢ⁴/νᵢ), uᵢ² being the contributions to the variance u². The GUM finds 16.7 as well, truncates it to 16, reads
t₉₉(16) = 2.92 in its Table G.2, and gives U₉₉ = 93 nm, from u_c = 32 nm (H.1.6).

**One estimate counts once.** The formula supposes that the standard deviations were estimated independently of each other. When
one estimate serves for several inputs, declare them together, with one `df`:

- readings that share one standard deviation: `input_array` with one number `std`. An array `std` means one estimate for each
  element, and `df` can then be an array;
- the means of n simultaneous readings of several quantities: `m.correlated(means, cov=np.cov(data) / n, df=n - 1)`, with one row of
  `data` for each quantity;
- the parameters of a fit whose matrix was multiplied by χ²/ν: `m.fitted(popt, pcov, df=nu)` ({doc}`from-a-fit`).

```python
shared = m.input_array(readings, std=readings.std(ddof=1), df=4)
print(shared.mean().interval())                      # 10.20 ± 0.36 (95 %, k = 2.78, df = 4)
```

The same holds for a calibration line and new readings whose scatter is that of the fit: one estimate s², so one group, whose
matrix holds that of the fit and the variance s²/r of the mean of the r new readings. Here a line is fitted to five points, and x
is read on it from r = 3 readings; `np.polyfit` multiplies its matrix by s², which has 5 − 2 = 3 degrees of freedom:

```python
at, seen = np.arange(5.0), np.array([1.02, 2.97, 5.04, 7.01, 8.93])
new = np.array([6.42, 6.37, 6.41])
line, pcov = np.polyfit(at, seen, 1, cov=True)
s2 = np.sum((seen - np.polyval(line, at)) ** 2) / 3
cov = np.zeros((3, 3))
cov[:2, :2], cov[2, 2] = pcov, s2 / len(new)
slope, start, reading = m.correlated([*line, new.mean()], cov=cov, df=3)
print(((reading - start) / slope).interval())        # 2.708 ± 0.054 (95 %, k = 3.18, df = 3)
```

With `m.fitted` for the line and `m.input` for the new mean, this s would count as two estimates, and the interval at 95 % would hold
the true value in 91 % of cases. These two calls are right when the new readings give their own standard deviation, with its
own `df`, here 3 − 1 = 2: there are then two estimates.

Nothing shows that the same s was given to two calls of `m.input`: the result would then have too many degrees of freedom.
One cause of error is declared once: a standard used for two means is one input, added to both, and its error cancels in their
difference. Declared twice, it would count as two independent errors.

**What the interval supposes.** The errors are normal, or several contributions of comparable size add up; the function is nearly
linear over the errors. Here is how often `interval(0.95)` holds the true value, in simulations:

| Case | In the interval |
|---|---|
| the mean of 3 normal readings | 95 % |
| the sum of two means, of 4 and 6 readings of the same scatter | 95 % |
| the mean of 3 readings, plus a rectangular error with twice the standard deviation of this mean | 97 % |
| the mean of 2 readings, plus a known normal error with half the standard deviation of this mean | 89 % |
| the mean of 3 readings, plus the same | 92 % |
| the sum of the means of 2 and of 20 readings of the same scatter | 88 % |
| exp(x), x being the mean of 5 readings; the mean has the standard deviation 0.3 | 94 % |
| x² at x = 1, x being the mean of 5 readings; the mean has the standard deviation 0.5 | 89 % |

For the means of 4 and 6 readings, the rate is 94 to 96 % when one scatter is up to four times the other.

**Two or three readings plus another error.** For the three sums at 88 to 92 %, every hypothesis holds: the errors are normal and
the function is linear. The loss comes from the formula of Welch and Satterthwaite, which is an approximation, bad when an
estimate with 1 or 2 degrees of freedom is neither dominant nor negligible. GTC gives the same degrees of freedom and the same
intervals. Take more readings: for the first of these sums, with 10 readings instead of 2, the rate is 95 %.

**A curved function.** For x², nine misses in ten are intervals that lie too low. The bias, a quarter of the standard deviation there, is
the sign to look for: at order 2, it is printed beside the interval, `[bias …]`, and is neither added nor subtracted (see above for
its sign). To subtract it is not enough: the rate would be 86 %. Simulate. Closer to x = 0, `interval` gives at order 2 the warning
of `summary`. At order 1, nothing shows it: take `order=2` when you doubt. At x = 0, where the first order gives no error
to x², the interval is refused. An interval can also hold at 95 % and miss mostly on one side: for the quotient of two means of 5
readings, each with a standard deviation of 10 % of its value, three misses in four are intervals that lie too low.

**A declared bias.** The interval is centred on the value, not on the value corrected: an unsubtracted bias of three standard
deviations leaves 38 % instead of 95 for the mean of five readings. Subtract a bias that you know before you read the interval.

## Which interval

`y.interval(0.95)`, from `std` and Student's factor, and `result.interval(0.95)`, read on a simulation, answer the same question. Each has
its own way to declare a standard deviation u = s/√n that comes from n readings:

| | `y.interval` | `result.interval` of a simulation |
|---|---|---|
| Take it when | the function is nearly linear over the errors | the function is curved, or one error that is not normal dominates |
| The mean of n readings | `m.readings(values)`, or `std=u, df=n - 1` | `std=ec.student(u, n - 1)`, from four readings on |
| Limits ±a | `std=ec.rectangular(a)`, or `std=a / math.sqrt(3)` | `std=ec.rectangular(a)` |

**Never read one interval on the declaration of the other.** A simulation takes for known a standard deviation given with `df`, and
`y.interval` does not count the degrees of freedom of `ec.student`: an `IntervalWarning` says what to declare when the interval is too narrow by more than 1 %. For a
simulation, this is judged beyond the noise of the samples: with few of them, a small loss can pass without a warning. For five
readings, the first mistake gives an interval at 95 % that holds the true value in 88 % of cases, the second one at 99 % that holds it in 98 %. The
readings above, declared for a simulation, give the interval of `x.interval(0.95)`:

```python
m = ec.Model(order=1)
drawn = m.input(readings.mean(), std=ec.student(readings.std(ddof=1) / math.sqrt(5), 4))
result = ec.compare_methods(lambda v: v, [drawn], methods=("monte_carlo",), seed=1).results["monte_carlo"]
print(result.interval(0.95))                         # [9.84, 10.56] (95 %)
```

**The gauge block, as the Supplement simulates it.** The Supplement gives 36 nm, not 34, for the gauge block (Table
11): it replaces some normal distributions by Student's t, whose standard deviations are √(ν/(ν − 2)) times larger for ν
degrees of freedom, and widens two rectangular ones, whose limits are themselves inexact. To follow it, declare the distributions of
its Table 10, whose numbers are rounded; `ec.student(25, 18)` for l_s has the scale and the degrees of freedom of that table. Without the widening:

```python
shapes = [ec.student(25, 18), ec.student(6, 24), ec.student(4, 5), ec.student(7, 8), ec.rectangular(2e-6), 0.2, ec.u_shaped(0.5),
          ec.rectangular(1e-6), ec.rectangular(0.05)]
m = ec.Model(order=2)
drawn = [m.input(q.value, std=shape, bias=0.0) for q, shape in zip(length.model.inputs, shapes)]
result = ec.compare_methods(gauge, drawn, methods=("monte_carlo",), seed=1).results["monte_carlo"]
print(round(result.variance ** 0.5, 1))              # 35.5
print(f"{result.interval(0.99, shortest=True):.0f}")          # [50000746, 50000931] (99 %)
```

The Supplement gives [50 000 745, 50 000 932] (Table 11). Inexact limits ±(a ± d) (6.4.3) are simulated by two inputs in the place of one: the
error is (a + d·e)·v, with e and v rectangular between −1 and 1. With them, the simulation gives 36 nm.

## What the library does not do

**A simulation from `df=`.** The degrees of freedom given by `df=` serve `y.interval` only. For a simulation, declare `ec.student`. Neither has an
answer for the correlated means of a few readings when the function is curved: a simulation draws correlated inputs as jointly normal,
and the library has no joint distribution of Student's t.

**The number of samples.** The adaptive procedure of the Supplement (7.9) is not implemented: you choose `n_samples`, and `low_stderr` and
`high_stderr` say whether it is large enough.

**The distribution of the result.** `result` gives a mean, a variance and intervals. The simulated values are not public.

## Your own budget

1. Write the function on ordinary numbers and test it, with consistent units.
2. Declare one input per independent effect, including those estimated at 0, with the table of the second section;
   inputs that share a cause (the same instrument, the same standard) are correlated: use `m.correlated`, or write the
   common effect as an input of its own.
3. Print `ec.budget`: the largest line says what to improve; correlated inputs share one.
4. In every case, run `compare_methods` with `"calculus"` and `"monte_carlo"`, and with `"taylor2"` if every input is
   normal (it is refused otherwise). A gap that matters between `"calculus"` and the others means that the first order is
   not enough. An input declared with a number is simulated as normal: if there is a gap and the input is not normal,
   declare its distribution (see "A distribution for each input") and simulate again. Where the simulation differs from
   `"taylor2"` by more than its own error (`variance_stderr`, `bias_stderr`), keep the simulation.
5. Compare the bias with the standard deviation, and choose its sign by the question that you answer.
6. For an interval, give `df=` for each standard deviation that comes from a few readings, and read `interval` only if step 4 shows
   no gap that matters. Otherwise declare `ec.student` instead of `df=`, and read the interval of the simulation ("Which interval").
