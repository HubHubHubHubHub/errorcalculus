# A few measurements

You measured the input x of a function F a few times, and F is not linear at the scale of the errors. What is the variance
of F(x) over one measurement? {mod}`errorcalculus.calibration` estimates it from the n measurements, with or without new
evaluations of F.

```{note}
The target is the variance of F over **one** measurement: how much F(x) changes from a measurement to the next. The error of
F at the *mean* of the n measurements is another question: see [One measurement, or their mean](#one-measurement-or-their-mean).
```

## An example

The input is a point of the plane, measured six times. The measurements must be **independent**: the successive points of a time
series are not, nor are neighbouring pixels of a filtered image. F is the square of the distance to the origin.

```python
import numpy as np
from errorcalculus.calibration import Calibration, plan

X = np.array([[1.05, 0.82], [1.04, -1.30], [1.61, 0.45], [0.17, 0.58], [1.07, 0.29], [0.74, 0.55]])

def F(x):
    return x[0]**2 + x[1]**2

c = Calibration(X)                                # one measurement per row
print(c.variance(F))
```

```text
variance of F over one measurement (not of the mean of the 6 measurements of 2 quantities): 1.00981
standard deviation 1.00489
method 'direct', 7 evaluations of F
unbiased for independent measurements with the same distribution, whatever this distribution (if the variance of F is finite)
```

This is the sample variance of the six values of F; the seventh evaluation is a check. We drew the measurements ourselves, around
q = (√½, 0), with independent normal errors of standard deviation σ = 1, so that we know the answer: 6. Six measurements say little
about a variance. Since F is a polynomial of degree 2, a better estimate exists:

```python
v = c.variance(F, "interpolation", quadratic=True)
print(round(v.variance, 2), v.evaluations)        # 1.16 7
```

It is far from 6 too: these six measurements are close to each other by chance. No method repairs that. What a method
changes is the error made on average: see [`plan`](#choose-before-measuring).

**The shape.** If you know the covariance of the errors up to a factor, `shape=C` says that it is σ²C, σ unknown. Here the two
errors are independent and of the same size:

```python
known = Calibration(X, shape=np.eye(2))
print(round(known.variance(F, "interpolation", quadratic=True).variance, 2))       # 1.92
```

The error is then smaller on average. C must not be computed from these measurements. A warning says when C is proportional to their
covariance; nothing else shows a wrong C. With `shape=np.eye(2)` and a second error in fact three times the first, `"interpolation"` gives here 0.7
times the variance on average. Without a reason to know C, give `Calibration(X)`.

**The standard error.** `"direct"` also gives `stderr`, here 1.01 ± 0.41 for the variance. It is most often too small. For this F, the
interval estimate ± 2 standard errors held the true variance in 62 % of many simulated series for n = 6, 75 % for n = 20, 83 % for n = 50
and 90 % for n = 200, instead of 95 %. The other methods give none: we have none that is proved right.

## Why not simulate with the estimated parameters?

It seems natural to draw many points from the normal distribution with the mean and the variance of the measurements. For a
function that is not linear, the result is too large on average. In the example, over 100 000 series:

```python
rng = np.random.default_rng(1)
many = np.array([0.5**0.5, 0.0]) + rng.standard_normal((100_000, 6, 2))
mean = many.mean(axis=1)
s2 = ((many - mean[:, None])**2).sum(axis=(1, 2)) / 10         # the estimate of σ²
odd, even = 4 * s2 * (mean**2).sum(axis=1), 4 * s2**2          # the two parts of the variance under N(mean, s2)
print((odd + even).mean().round(2))                            # 8.1
print((odd + 5 / 9 * even).mean().round(2))                    # 5.97
```

The exact means are 8.13 and 6. More points do not help: the error comes from the six measurements. Their mean is not q, and F is
steeper around it on average; and the square of the estimated variance is too large on average. The whole path, for F = |x|²,
|q|² = ½, σ = 1, n = 6:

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

All the methods but the first take the measurements as **normal**, independent, with the same mean and the same covariance.
The distribution of the measurements given their mean and their estimated covariance does not depend on the unknown parameters.
New sets of measurements can therefore be drawn with the same mean and the same estimated covariance. Averaging their sample variances
keeps the mean and never increases the scatter.

Two methods first subtract from F a polynomial of degree 2. A few extra blocks, the *pilot*, test it first.

| `method=` | What it does | Evaluations of F | Needs, besides normal measurements |
|---|---|---|---|
| `"direct"` | sample variance of the outputs | n | nothing, not even normal measurements |
| `"pair"` | two measurements drawn again | n + 2 | `shape`, d ≥ 2 |
| `"triplet"` | three measurements reflected through their mean | n + 3 | — (no effect if F is affine) |
| `"blocks"` | all the measurements drawn again, m times | (m + 1)·n | — |
| `"interpolation"` | the mean over all the draws, exactly | (d + 1)(d + 2)/2 | F quadratic |
| `"simplex"` | the mean and d + 1 points around it | d + 2 | F quadratic, `shape` |
| `"reflection"` | N random symmetric pairs around the mean | 2N | F quadratic |
| `"control"` | a polynomial from values of F, a pilot, and blocks | (d + 1)(d + 2)/2 + (m + 5)·n | `shape`; F nearly quadratic to be useful |
| `"gradient"` | the same, from the gradient of F | (d + 1)(1 + c) + (m + 5)·n | the gradient, of cost c; F nearly quadratic to be useful |

The help of {meth}`~errorcalculus.calibration.Calibration.variance` gives the details. One to five more evaluations check F, and a warning gives
the gap if it is above 1 % of the standard deviation:

- **F must have no noise of its own.** That of a random code, or the tolerance of an iterative solver, would be counted in the variance.
  A smaller noise passes, and one point misses a large noise about 1 time in 100. Nothing shows an error that is the same at each call,
  such as that of a solver that always starts from the same point.
- **`quadratic=True`** declares the degree, from the formula of F: values of F cannot prove it. If it is false, the estimate may be wrong
  by any factor: for F = 10 log₁₀(2 + |x|²) in the example, with the shape known, `"interpolation"` gives on average 1.9 times the variance. A
  warning refutes the declaration; no warning proves nothing.

## Choose before measuring

`plan` gives the exact root-mean-square error of each method, relative to the true variance, for a quadratic function with the same
curvature in all directions. `ratio` compares two parts of the variance of F: the linear part divided by the part due to curvature. It
is large when F is nearly linear. For your own F, guess x and its error: the parts are Γ[F] and 2A²/d, with A the bias of F and d
the number of coordinates.

```python
import errorcalculus as ec

m = ec.Model(order=2)
x, y = m.input(0.5**0.5, std=1.0, bias=0.0), m.input(0.0, std=1.0, bias=0.0)
f = x**2 + y**2
print(round(f.std**2, 6), round(f.std**2 / (2 * f.bias**2 / 2), 6))         # 2.0 0.5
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

If F is quadratic and the measurements normal, no unbiased estimate does better than `"interpolation"`, even with more evaluations of F.
More measurements lower the error: with 50, the same table gives 38 % for `"direct"` and 27 % for `"interpolation"`.
For measurements already made, `c.options(budget=21)` lists the methods and what each one needs.

**Choose the method without looking at the values of F at the measurements.** To try several and keep the one that gives the
smallest variance creates a bias that no method removes.

- F is a polynomial of degree 2: `"interpolation"`. If d is large: `"simplex"` with a known shape, `"reflection"` otherwise, which with few
  pairs is often less precise than `"direct"`.
- Any other F, evaluations cheap: `"blocks"`, with as many blocks as you can afford.
- F expensive: `"triplet"`, three evaluations for a small gain; or `"direct"`.

If you already have the values of F at the measurements, give them by `outputs=`, one per row of X. Only one row, or five, is checked:
take care of the order. `c.variance(None, outputs=y)` needs no function.

## Average over blocks

```python
v = c.variance(F, "blocks", blocks=200, seed=1)
print(round(v.variance, 2), round(v.spread, 2), v.evaluations)      # 1.19 0.45 1211
```

The result approaches that of `"interpolation"`, 1.16, without knowing that F is quadratic. `spread` is the standard deviation of the
variances of the fresh blocks. The variance of your own measurements has weight 1/(m + 1) in the average.

For a function whose output is very spread, such as an exponential over several units of its argument, thousands of blocks may be needed.
A {class}`~errorcalculus.CalibrationWarning` says when the average is not stable: start again with more blocks and another seed.

## A function that is nearly quadratic

`"control"` and `"gradient"` are unbiased even if the polynomial is a poor approximation, but they can then be *less* precise
than `"direct"`, for a larger cost. `residual_ratio` is the share of the variance of the blocks that the polynomial does not explain.

```python
def wave(x):
    return np.sin(0.5 * x[0]) + np.cos(0.4 * x[1])

def slope(x):
    return np.array([0.5 * np.cos(0.5 * x[0]), -0.4 * np.sin(0.4 * x[1])])

v = c.variance(wave, "gradient", gradient=slope, gradient_cost=1, seed=1)
print(round(v.variance, 3), round(v.residual_ratio, 3), v.evaluations)      # 0.048 0.205 43.0
```

The polynomial is worth its cost when this ratio is below (m + 1)·n/evaluations, the check left out: here 12/42. Above it, a warning
advises `"blocks"`, with another seed. No warning is not a proof, above all if you give a `shape`: `"blocks"` uses it, `"gradient"` does not.

`"gradient"` is for errors that are small compared with the scale over which the curvature of F changes. It takes the gradient up to
√(n − 1) standard deviations away from the mean, 2.2 for n = 6 and 7 for n = 50. For larger errors, its risk can be several times that of
`"direct"`: on sin(1.3 x₁) + cos(x₂), in the example, its mean square error was about 2.5 times larger, and the warning came four times
out of five.

## When this brings nothing

- **The measurements are not independent**: a time series, an instrument that drifts. Neighbours are alike, and every estimate is too small.
  With a correlation of 0.9 between successive measurements, 0.81 at two steps, and so on, `"direct"` gives on average 32 % of the variance
  for n = 6 in the example, and 80 % for n = 50. Nothing detects it.
- **The measurements are not normal**: only `"direct"` keeps its guarantee. In the example with six measurements, `"interpolation"` gives on average
  1.5 times the variance for uniform errors, and 0.47 times for exponential ones.
- **More measurements are cheap.** In the example, `"direct"` with twelve measurements has an error of 79 %, against 82 % for
  `"interpolation"` with six. This depends on n, d and F: compare with `plan`.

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
applied to single measurements, such as those of an instrument used once per object. The two variances differ by a factor n if F is
nearly linear, and by another factor otherwise: 13.5 in the example, for n = 6. For a single coordinate,
{meth}`Model.readings <errorcalculus.Model.readings>` declares the mean.

## Sources

Nothing here is new in its principle. Draws given the mean and the covariance: Cheng (1985), Langsrud (2005), Lindqvist and Taraldsen
(2005). Polynomials: Hoyle (1968). Simplex: Julier (2003). Controls: Angus (1993), Chen, Villa and Ghattas (2019). Simulation: [JCGM 101](references.md).
The references are in the help of {mod}`errorcalculus.calibration`.
