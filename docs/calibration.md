# A few measurements

You measured the input x of a function F a few times, and F is not linear at the scale of the errors. What is the variance
of F(x) over one measurement? {mod}`errorcalculus.calibration` estimates it from the n measurements.

```{note}
The target is the variance of F over **one** measurement: how much F(x) changes from a measurement to the next. The error of
F at the *mean* of the n measurements is another question: see [One measurement, or their mean](#one-measurement-or-their-mean).
```

## An example

The input is a point of the plane, measured six times, **independently**. F is the square of the distance to the origin.

```python
import numpy as np
from errorcalculus.calibration import Calibration, plan

X = np.array([[1.05, 0.82], [1.04, -1.30], [1.61, 0.45], [0.17, 0.58], [1.07, 0.29], [0.74, 0.55]])

def F(x):
    return x[0]**2 + x[1]**2

c = Calibration(X)
print(c.variance(F))
```

```text
variance of F over one measurement (not of the mean of the 6 measurements of 2 quantities): 1.00981
standard deviation (the square root, too small on average): 1.00489
method 'direct', 7 evaluations of F
unbiased for independent measurements with the same distribution, whatever this distribution (if the variance of F is finite)
```

This is the sample variance of the six values of F; the seventh evaluation is a check. The variance is unbiased, that is, right on
average (the `bias` of an input of a `Model` is something else: the mean of its error). Its square root is too small on average: here 0.80
times the true one for n = 3 and 0.89 for n = 6.

**One measurement per row.** If each quantity has its own list, U and I, give `Calibration(np.column_stack([U, I]))`. `[U, I]`, as for
`np.cov`, would be read as two measurements. A warning says so for a list with n ≤ d, and for an array without `shape` with n < d;
otherwise, read "n measurements of d quantities" in the result. Quantities read separately, each a number of times of its own, go in
[`Calibration.from_series`](#quantities-read-separately).

We drew the measurements ourselves, around q = (√½, 0), with independent normal errors of standard deviation σ = 1: the answer is 6.
Since F is a polynomial of degree 2, a better estimate exists:

```python
v = c.variance(F, "interpolation", quadratic=True)
print(round(v.variance, 2), v.evaluations)        # 1.16 7
```

It is far from 6 too: these measurements are close by chance. A better method makes a smaller error on average only: see
[`plan`](#choose-before-measuring).

**The shape.** If you know the covariance of the errors up to a factor, `shape=C` says that it is σ²C, σ unknown. For a temperature
known to 1 K and a pressure to 100 Pa, independent, C is `np.diag([1, 100**2])`: variances, not standard deviations. Here
both errors have the same size:

```python
C = [[1, 0], [0, 1]]                              # only for the same unit, the same error, and no correlation
known = Calibration(X, shape=C)
print(round(known.variance(F, "interpolation", quadratic=True).variance, 2))       # 1.92
```

The error is then smaller on average. But a wrong C makes the estimate wrong by any factor. C must not be computed from these measurements.
A warning comes if it is proportional to their covariance, or if they contradict it clearly: different units, for example. No warning
proves nothing, above all with a few rounded readings. If the second error is three times the first, `"interpolation"` gives here 0.7
times the variance on average, and the warning comes less than once in 100 times. Without a reason to know C, give `Calibration(X)`.
For a single quantity, `shape` says nothing: it only opens `"simplex"` and `"control"`, and changes the draws of `"blocks"` and
`"reflection"` for a given seed; those of `"reflection"` are then more scattered.

**The standard error.** `"direct"` also gives `stderr`, here 1.01 ± 0.41 for the variance. It is most often too small. For this F, the
interval estimate ± 2 standard errors held the true variance in 62 % of simulated series for n = 6 and 83 % for n = 50, instead of
95 %. The other methods give none: no formula is proved.

## Why not simulate with the estimated parameters?

If we draw many points from the normal distribution with the mean and the variance of the measurements, the result is biased when F is
not linear. In the example, over 100 000 series:

```python
rng = np.random.default_rng(1)
many = np.array([0.5**0.5, 0.0]) + rng.standard_normal((100_000, 6, 2))
mean = many.mean(axis=1)
s2 = ((many - mean[:, None])**2).sum(axis=(1, 2)) / 10         # the estimate of σ²
odd, even = 4 * s2 * (mean**2).sum(axis=1), 4 * s2**2          # the two parts of the variance under N(mean, s2)
print((odd + even).mean().round(2))                            # 8.1
print((odd + 5 / 9 * even).mean().round(2))                    # 5.97
```

The exact means are 8.13 and 6. More points do not help: the error comes from the six measurements, whose mean is not q and whose
variance is not σ².

| Errors | Quantity | Value, or mean |
|---|---|---|
| very small | Γ[F], the first order | 2 |
| finite, σ known | variance of F | 6 |
| | its part from the odd part of F around q | 2 |
| | its part from the even part | 4 |
| finite, σ estimated | the odd part, around the mean of the measurements | 3.33 |
| | the variance under the fitted normal distribution | 8.13 |
| | `"direct"`, `"interpolation"`, and every method of this page | 6 |

The first line is what {class}`~errorcalculus.Model` computes. If F is nearly linear at the scale of the errors, stay with it.

## The methods

All methods but the first take the measurements as **normal**, independent, with the same mean and covariance.
The distribution of the measurements given their mean and their estimated covariance does not depend on the unknown parameters.
New sets of measurements, or *blocks*, can therefore be drawn with the same mean and estimated covariance. Averaging their
sample variances keeps the mean and never increases the scatter. Two methods first subtract from F a polynomial of degree 2, tested on
a few extra blocks, the *pilot*.

| `method=` | What it does | Evaluations of F | Needs, besides normal measurements |
|---|---|---|---|
| `"direct"` | sample variance of the outputs | n | nothing, not even normal measurements |
| `"pair"` | two measurements drawn again | n + 2 | `shape`, d ≥ 2 |
| `"triplet"` | three measurements reflected through their mean | n + 3 | — (no effect if F is affine) |
| `"blocks"` | all the measurements drawn again, m times (1 by default) | (m + 1)·n | — |
| `"interpolation"` | the mean over all the draws, exactly | (d + 1)(d + 2)/2 | F quadratic |
| `"simplex"` | the mean and d + 1 points around it | d + 2 | F quadratic, `shape` |
| `"reflection"` | N random symmetric pairs around the mean | 2N | F quadratic |
| `"control"` | a polynomial from values of F, a pilot, and blocks | (d + 1)(d + 2)/2 + (m + 5)·n | `shape`; F nearly quadratic to be useful |
| `"gradient"` | the same, from the gradient of F | (d + 1)(1 + c) + (m + 5)·n | the gradient, of cost c; F nearly quadratic to be useful |

All but `"direct"` need n ≥ 3. With n ≤ d, count min(d, n − 1) for d in the cost of `"gradient"`, and of `"interpolation"` without `shape`.

Details: {meth}`~errorcalculus.calibration.Calibration.variance`. With `vectorized=True`, F receives k points, an array (d, k), or
(k,) if X is a list of numbers, and returns k values on the last axis. Several outputs are treated one by one. One to five more
evaluations check F, and a warning gives any gap above 1 % of the standard deviation:

- **F must have no noise of its own.** A random code, or the tolerance of an iterative solver, would count in the variance.
  A smaller noise passes. One point misses a large normal noise about 1 time in 100, discrete outputs (counts, rounded values) far more
  often (1 time in 2 for two equally likely values). An error identical at each call is never seen.
- **`quadratic=True`** declares the degree, from the formula of F: values of F cannot prove it. If it is false, the estimate may be wrong
  by any factor: for F = 10 log₁₀(2 + |x|²) in the example, `"interpolation"` gives on average 1.7 times the variance, 1.9 with the shape known.
  A warning refutes the declaration; no warning proves nothing.

## Choose before measuring

`plan` gives the exact root-mean-square error of each method, relative to the true variance, for a quadratic function whose
curvature is the same in all directions: a guide if yours has comparable curvatures of the same sign. `ratio` is the linear part of
the variance of F divided by the part due to curvature. For your own F, guess x and its error (exact for F of degree 2 at most):

```python
import errorcalculus as ec
from errorcalculus.compare import taylor2_variance

m = ec.Model(order=1)
x, y = m.input(0.5**0.5, std=1.0), m.input(0.0, std=1.0)
linear = (x**2 + y**2).std**2                                               # Γ[F]
curved = taylor2_variance(lambda x, y: x**2 + y**2, [x, y]).variance - linear
print(round(linear, 6), round(curved, 6))                                   # 2.0 4.0
print(plan(6, 2, ratio=0.5, budget=21))
```

```text
error on the variance of F over one measurement: 6 normal measurements in dimension 2,
F quadratic with an isotropic curvature, first-order part over curvature part = 0.5
covariance  method          evaluations  rms error  settings
known       direct                    7      114 %
known       pair                      9      112 %
known       triplet                  10      109 %
known       blocks                   19       94 %  blocks=2
known       interpolation             7       82 %
known       simplex                   6       82 %
known       reflection               20      114 %  pairs=9
free        direct                    7      114 %
free        triplet                  10      109 %
free        blocks                   19       98 %  blocks=2
free        interpolation             7       89 %
```

If F is quadratic and the measurements normal, no unbiased estimate does better than `"interpolation"`. More measurements lower the
error: with 50, and without `budget`, the table gives 38 % for `"direct"` and 28 % for `"interpolation"`.
For measurements already made, `c.options(budget=21)` lists the methods.

**Choose the method without looking at the values of F at the measurements.** To keep the one that gives the smallest variance creates a
bias.

- F is a polynomial of degree 2: `"interpolation"`. If d is large: `"simplex"` with a known shape, `"reflection"` with many pairs otherwise.
- Any other F, evaluations cheap: `"blocks"`, with as many blocks as you can afford.
- F expensive: `"triplet"`, three evaluations for a small gain; or `"direct"`.

Known values of F at the measurements go in `outputs=`, one per row of X, with all their digits. Only the last
row, or five, is checked: take care of the order. `c.variance(None, outputs=y)` needs no function, and checks nothing. `"simplex"` and
`"reflection"` do not accept `outputs=`.

## Average over blocks

```python
v = c.variance(F, "blocks", blocks=200, seed=1)
print(round(v.variance, 2), round(v.spread, 2), v.evaluations)      # 1.19 0.45 1211
```

The result approaches that of `"interpolation"`, 1.16. `spread` is the standard deviation of the variances of the fresh blocks.

For a very spread output, such as an exponential, thousands of blocks may be needed. A
{class}`~errorcalculus.CalibrationWarning` can say that the average is not stable: take more blocks and another seed. With few
measurements it hardly ever comes: compare two seeds, or look at `spread`/√m.

`"blocks"` needs F far from the measurements too. If F is not defined there, as a logarithm below 0, use `"direct"`: trying seeds until
one succeeds creates a bias.

## A function that is nearly quadratic

`"control"` and `"gradient"` are unbiased even if the polynomial is a poor approximation, but then often *less* precise than `"direct"`.
`residual_ratio` is the share of the variance of the blocks that the polynomial leaves.

```python
def wave(x):
    return np.cos(x).sum()

def slope(x):
    return -np.sin(x)

wide = Calibration(np.random.default_rng(1).normal(0, 0.3, (40, 20)))
v = wide.variance(wave, "gradient", gradient=slope, gradient_cost=1, seed=1)
print(round(v.variance, 3), round(v.residual_ratio, 3), v.evaluations)      # 0.068 0.011 287
```

The true variance is 0.074. Over 4000 such series, 40 measurements of 20 quantities, its error was 11 %, against 14 %
for `"blocks"` at the same cost and 25 % for `"direct"`. With six measurements, it gains little.

The polynomial is worth its cost when this ratio is below (m + 1)·n/evaluations: here 80/282, without the 5 of the check. Above it, a warning
advises `"blocks"`, with another seed. It is a rough judge, better with `pilot=16`. No warning proves nothing, above all with a `shape`:
`"blocks"` uses it, `"gradient"` does not.

**Give `"gradient"` coordinates whose errors have similar sizes**, as x/σ. It then takes the gradient about √(n − 1) standard deviations away
from the mean, 2.2 for n = 6 and 7 for n = 50; with K and Pa, it can be hundreds. It is for errors small compared with the scale over
which the curvature of F changes: on sin(1.3 x₁) + cos(x₂), in the example, its mean square error was about 2.5 times larger than that of
`"direct"`, and the warning came four times out of five.

## Quantities read separately

A voltage was read 3 times, a current 20 times, not at the same instants. No reading of one belongs with a reading of the other. Give one
list per quantity to {meth}`~errorcalculus.calibration.Calibration.from_series`:

```python
U = [0.35, 0.82, 0.33]
I = [-1.30, 0.91, 0.45, -0.54, 0.58, 0.36, 0.29, 0.03, 0.55, -0.74,
     -0.16, -0.48, 0.60, 0.04, -0.29, -0.78, -0.26, 0.01, -0.28, 1.29]

def power(x):
    return x[0] * x[1]

s = Calibration.from_series([U, I])
print(s.variance(power))
```

```text
variance of F over one measurement, one reading of each of the 2 quantities (not of F at their means): 0.117883
standard deviation (the square root, too small on average): 0.343341
method 'direct', 61 evaluations of F
unbiased for independent readings, whatever the distribution of each quantity (if the variance of F is finite). If they are normal and F is affine in each quantity (a product), no unbiased estimate has a smaller risk
```

`"direct"` evaluates F at all the combinations of the readings, here 3 × 20, and once more as a check. It compares the combinations that share no
reading. There is no draw: the same readings give the same number.

**The target is one measurement**: how much the power changes if U and I are each read again *once*. For the error of the power at the *means* of
the two series, declare them in a `Model`:

```python
m = ec.Model(order=1)
u, i = m.readings(U), m.readings(I)
print(round((u * i).std, 2), round(s.variance(power).std, 2))        # 0.07 0.34
```

`readings` declares the *mean* of a series; that is why the first number is smaller.

**The series must be independent.** If U and I were read together, at the same instants, their errors may be correlated: give
`Calibration(np.column_stack([U, I]))`. Nothing detects the mistake. Give one list per *quantity*: a table given as a list of rows would be read in the wrong
direction. A warning comes if the numbers of a series are more scattered than from one series to the next. Around 0, for quantities nearly equal, or with 2 or 3 readings, it often
cannot tell, and comes only for at least as many rows as columns. With ten quantities or more, one of them much larger than the others, and errors of 20 %, it is often wrong in both directions.

**A series whose readings are all equal** counts as exact, and a warning names it: the display may be too coarse to show its error.

| `method=` | What it does | Evaluations of F | Needs, besides independent readings |
|---|---|---|---|
| `"direct"` | all the combinations | n₁·n₂·…·n_K | nothing, not even normal readings |
| `"rows"` | measurements made up at random, in `blocks` sets of min n | `blocks`·min n | nothing, not even normal readings |
| `"blocks"` | one such set, and m others with the series drawn again | (m + 1)·min n | normal readings |
| `"interpolation"` | the mean over all the draws, exactly | (K + 1)(K + 2)/2 | normal readings, F quadratic |

The number of combinations grows fast. Above 10 000 evaluations, the check included, `"direct"` is refused before it starts: accept them with `budget=`, or take `"rows"`
with many blocks, which approaches the same value. F must be defined at all the combinations: `"direct"` tells if it is not, `"rows"` only if it
meets the point, and trying seeds until it does not creates a bias. No method gives a standard error here. The other methods of this page, `shape=`, `outputs=` and `plan` are not available for separate series.

**What it gains.** We drew these readings with means 0 and errors 1: the true variance is 1. Over all such pairs of series (exact values, or 200 000 simulations):

| | Mean, true value 1 | rms error |
|---|---|---|
| `"direct"` | 1.00 | 91 % |
| 3 rows made up at random, `"rows"` | 1.00 | 173 % |
| the first order, for one measurement | 0.38 | 81 % |
| the fitted normal distribution | 1.38 | 134 % |

The first order misses 62 % of the variance on average, and yet its rms error is the smallest here: an unbiased estimate is right on average, it is not always the closest.

**When it gains nothing.** With means 1 and 2, errors 0.01 and six readings each, the product is nearly affine at the scale of the errors. `"direct"` and
the first order then have the same mean and the same rms error, 52 %, to all the digits shown. Stay with the first order. For one measurement, declare the means with the
variances of *one reading*, not with `readings`:

```python
x = m.correlated(s.mean, cov=s.cov)
print(round(power(x).std, 2))                                         # 0.31
```

Here, where F is not nearly affine, it gives 0.31 instead of 0.34.

## When this brings nothing

- **The measurements are not independent**: a time series, an instrument that drifts. With a correlation of 0.9 between successive
  measurements (0.9ᵏ at k steps), `"direct"` gives on average 32 % of the variance for n = 6 in the example, and 80 % for n = 50.
  An error common to all the measurements, such as that of the certificate of the instrument, is not counted. Nothing detects either.
- **The measurements are not normal**: only `"direct"` keeps its guarantee. In the example with six measurements, `"interpolation"` gives on average
  1.5 times the variance for uniform errors, and 0.47 times for exponential ones.
- **More measurements are cheap.** In the example, `"direct"` with twelve measurements has an error of 79 %, against 89 % for
  `"interpolation"` with six.

## One measurement, or their mean

The mean of the n measurements has the covariance of one measurement divided by n. Declare it with
{meth}`Model.correlated <errorcalculus.Model.correlated>`, which keeps the correlations between the coordinates:

```python
m = ec.Model(order=1)
x, y = m.correlated(c.mean, cov=c.cov / len(X), df=len(X) - 1, names=["x", "y"])
print(round((x**2 + y**2).std, 2))                                                   # 0.37
print(round(c.variance(F, "interpolation", quadratic=True).variance**0.5, 2))        # 1.08
```

Take the first one when the quantity is fixed and the measurements are averaged: the result is F(mean). Take `Calibration` when F will be
applied to single measurements. The true variances differ by a factor n if F is nearly linear, and by 13.5 in the example. For a single
coordinate, {meth}`Model.readings <errorcalculus.Model.readings>` declares the mean.

## Sources

Nothing here is new in its principle: Hoyle (1968), Cheng (1985), Angus (1993), Langsrud (2005) and others, referenced in the
help of {mod}`errorcalculus.calibration`.
