# A few measurements

You measured the input x of a function F a few times, and F is not linear at the scale of the errors. What is the variance
of F(x) over one measurement? {mod}`errorcalculus.calibration` estimates it from the n measurements, with or without new
evaluations of F.

```{note}
The target is the variance of F over **one** measurement: how much F(x) changes from a measurement to the next. The error of
F at the *mean* of the n measurements is another question, about n times smaller: see
[One measurement, or their mean](#one-measurement-or-their-mean).
```

## An example

The input is a point of the plane, measured six times; the errors of the two coordinates are independent, normal, with the
same unknown variance, and **independent from a measurement to the next**. The successive points of a time series, or neighbouring pixels of an
image that was interpolated or filtered, are not: see [below](#when-this-brings-nothing). F is the square of the distance to the origin.

```python
import numpy as np
from errorcalculus.calibration import Calibration, plan

X = np.array([[1.05, 0.82], [1.04, -1.30], [1.61, 0.45], [0.17, 0.58], [1.07, 0.29], [0.74, 0.55]])

def F(x):
    return x[0]**2 + x[1]**2

c = Calibration(X, shape=np.eye(2))               # one measurement per row; covariance σ²I, σ unknown
print(c.variance(F))
```

```text
variance of F over one measurement (not of the mean of the n measurements): 1.00981
standard deviation 1.00489
method 'direct', 7 evaluations of F
unbiased for independent measurements with the same distribution, whatever this distribution (if the variance of F is finite)
```

This is the sample variance of the six values of F. We drew the measurements ourselves, around q = (√½, 0) with σ = 1, so
that we know the answer: 6. The estimate is unbiased, but six measurements say little about a variance. Since F is a
polynomial of degree 2, a better estimate exists:

```python
v = c.variance(F, "interpolation", quadratic=True)
print(round(v.variance, 3), v.evaluations)           # 1.924 7
```

It is far from 6 too: these six measurements are close to each other by chance. No method repairs that. What a method
changes is the error made on average, and `plan` gives it [before the measurements](#choose-before-measuring).

### What the standard error is worth

For `"direct"`, the result also gives standard errors, estimated from the same outputs:

```python
v = c.variance(F)
print(round(v.std, 2), round(v.stderr["variance"], 2), round(v.stderr["std"], 2))      # 1.0 0.41 0.2
```

With few measurements, they are most often too small. For this F, we drew many series of n measurements: the interval value ± 2 standard
errors held the true variance in 62 % of the series for n = 6, 75 % for n = 20, 83 % for n = 50 and 90 % for n = 200, instead of
95 %. Here it is 1.01 ± 0.41, and the truth is 6. For a small n, rely on [`plan`](#choose-before-measuring), and not on `stderr`.
The other methods give no standard error: the dispersion of their draws does not contain the error that comes from the measurements
themselves, and we have no estimate of it that is proved right. The standard
deviation `std` is the square root of an unbiased variance, and is itself too small on average.

## Why not simulate with the estimated parameters?

It seems natural to compute the mean and the variance of the measurements, and to draw many points from the normal
distribution with these parameters. For a function that is not linear, the result is too large on average. In the example,
with 100 000 series of six measurements:

```python
rng = np.random.default_rng(1)
many = np.array([0.5**0.5, 0.0]) + rng.standard_normal((100_000, 6, 2))
mean = many.mean(axis=1)
s2 = ((many - mean[:, None])**2).sum(axis=(1, 2)) / 10         # the estimate of σ²
odd, even = 4 * s2 * (mean**2).sum(axis=1), 4 * s2**2          # the two parts of the variance under N(mean, s2)
print((odd + even).mean().round(2))                            # 8.1
print((odd + 5 / 9 * even).mean().round(2))                    # 5.97
```

The exact means are 8.13 and 6. Drawing more points from the fitted distribution does not help: the error comes from the
six measurements. It has two causes. The mean of the measurements is not q, and the function is steeper around it on
average; the square of the estimated variance is too large on average. Here is the whole path, from very small errors to a
few measurements, for F = |x|², |q|² = ½, σ = 1, n = 6:

| Errors | Quantity | Value, or mean |
|---|---|---|
| very small | Γ[F], the first order | 2 |
| finite, σ known | variance of F | 6 |
| | its part from the odd part of F around q | 2 |
| | its part from the even part | 4 |
| finite, σ estimated | the odd part, around the mean of the measurements | 3.33 |
| | the variance under the fitted normal distribution | 8.13 |
| | `"direct"`, `"interpolation"`, and every method of this page | 6 |

The first line is what {class}`~errorcalculus.Model` computes. For errors of this size, it leaves out two thirds of the
variance:

```python
import errorcalculus as ec

m = ec.Model(order=1)
x, y = m.input(0.5**0.5, std=1.0), m.input(0.0, std=1.0)
print(round((x**2 + y**2).std**2, 6))             # 2.0
```

If the errors are small enough for F to be nearly linear, stay with it: it is faster, and it follows the errors through the
rest of the computation.

## The methods

All the methods but the first take the measurements as **normal**, independent, with the same mean and the same covariance.
Given their mean and their estimated covariance, the measurements then have a known distribution, from which others can be
drawn: the average of sample variances over such draws has the same mean as the first one, and a smaller dispersion.

| `method=` | What it does | Evaluations of F | Needs, besides normal measurements |
|---|---|---|---|
| `"direct"` | sample variance of the outputs | n | nothing, not even normal measurements |
| `"pair"` | two measurements drawn again | n + 2 | `shape`, d ≥ 2 |
| `"triplet"` | three measurements reflected through their mean | n + 3 | — (no effect if F is affine) |
| `"blocks"` | all the measurements drawn again, m times | (m + 1)·n | — |
| `"interpolation"` | the mean over all the draws, exactly | (r + 1)(r + 2)/2 | F quadratic |
| `"simplex"` | the mean and d + 1 points around it | d + 2 | F quadratic, `shape` |
| `"reflection"` | N random symmetric pairs around the mean | 2N | F quadratic |
| `"control"` | a quadratic polynomial subtracted, and blocks | (d + 1)(d + 2)/2 + (k + m + 1)·n | `shape`; F nearly quadratic to be useful |
| `"gradient"` | the same, with the gradient of F | (r + 1)(1 + c) + (k + m + 1)·n | the gradient; F nearly quadratic to be useful |

d is the number of coordinates; r = d if `shape` is given, min(d, n − 1) otherwise, and always min(d, n − 1) for
`"gradient"`; k is the number of blocks of the pilot, c the cost of a gradient. All the methods but `"direct"` need n ≥ 3.
F is also evaluated again at one of these points, at five from 100 evaluations on, to check that it gives the same value; the results count it.

**A function without noise.** If F is random inside (a Monte Carlo code, a stochastic simulator), its own noise would be counted in the
variance. The tolerance of an iterative solver has the same effect. A {class}`~errorcalculus.CalibrationWarning` gives the gap found when it is above 1 % of the
standard deviation of F; a smaller noise, or one that seldom acts, can pass, and one point misses a large noise about 1 time in 100. Average runs of the code, or reduce the tolerance, until this noise is negligible.

**The shape.** `shape=C` says that the covariance of the measurements is σ²C, with C known and σ unknown. It leaves one number
to estimate instead of d(d + 1)/2, and reduces the risk. If C is wrong, so are the estimates that use it, and nothing detects it: without a
reason to know C, give `Calibration(X)`.

**`quadratic=True`.** No number of values of F shows that it is a polynomial of degree 2: it can always differ elsewhere. The
three methods for quadratic functions therefore ask you to declare it, from the formula of F. If it is false, they may be wrong by any
factor. For F = 10 log₁₀(2 + |x|²) in the example, `"interpolation"` gives on average 1.9 times the variance.

**The guarantee** is in the result, with its conditions, which the program does not check:

```python
print(c.variance(F, "triplet", seed=1).guarantee)
```

```text
unbiased for independent normal measurements of any covariance; its risk is never above that of "direct", and it is below if F is not almost everywhere affine (if F has a finite fourth moment). Outside this normal model, only "direct" keeps its guarantee
```

## Choose before measuring

`plan` gives the exact root-mean-square error of each method, relative to the true variance, for a reference function:
quadratic, with the same curvature in all directions. `ratio` is the first-order variance over the part of the curvature:
here 2/4.

```python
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
known       simplex                   5       82 %
known       reflection               21      111 %  pairs=10
free        direct                    7      114 %
free        triplet                  10      109 %
free        blocks                   19       98 %  blocks=2
free        interpolation             7       89 %
```

With six measurements, a variance is known to within a factor of about 2, whatever the method. The line `"interpolation"` is a floor
for every unbiased estimate, however many times F is evaluated. More measurements lower it: with 50, the same table gives
38 % for `"direct"` and 27 % for `"interpolation"`.

`options` lists the methods for measurements already made. It takes no function: it cannot look at the values.

```python
print(Calibration(X).options(budget=21))
```

```text
method          evaluations  settings, conditions
direct                    7  independent measurements, any distribution
pair                      —  not available: the covariance must be known up to a factor (shape=): with a free covariance, a pair cannot move; use "triplet" or "blocks"
triplet                  10  normal measurements; no effect if F is affine
blocks                   19  blocks=2, normal measurements
interpolation             7  normal measurements, F known to be quadratic (quadratic=True)
simplex                   —  not available: the covariance must be known up to a factor (shape=); use "interpolation" or "reflection"
reflection               21  pairs=10, normal measurements, F known to be quadratic (quadratic=True)
control                   —  not available: the covariance must be known up to a factor (shape=); use "blocks" or "gradient"
gradient                  —  not available: give gradient_cost= (and gradient= to variance)
```

**Choose the method without looking at the values of F at the measurements.** To try several and keep the one that gives the
smallest variance, or the one that is not negative, creates a bias that no method removes.

- F is a polynomial of degree 2: `"interpolation"`, or `"simplex"` if d is large and the shape known.
- Any other F, evaluations cheap: `"blocks"`, with as many blocks as you can afford.
- F expensive: `"triplet"`, three evaluations for a small gain; or `"direct"`.

The values of F at the measurements, if you already have them, are given by `outputs=`, one per row of X; they are not computed again.

## Average over blocks

```python
v = c.variance(F, "blocks", blocks=200, seed=1)
print(round(v.variance, 2), round(v.spread, 2), v.evaluations)      # 1.93 1.03 1211
```

The result approaches that of `"interpolation"`, 1.92, without knowing that F is quadratic. `spread` is the standard deviation of the
variances of the fresh blocks.

The block of the measurements themselves counts for 1/(m + 1) of the average. For a function whose output is very spread, such
as an exponential over several units of its argument, a few blocks carry most of the average, and thousands may be needed.
A {class}`~errorcalculus.CalibrationWarning` says when the average is not stable; the value is returned as it is.

## A function that is nearly quadratic

`"control"` and `"gradient"` subtract a polynomial of degree 2 whose mean over the draws is known exactly, and average the
rest over blocks. They are unbiased even if the polynomial is a poor approximation, but they can then be *less* precise
than `"direct"`, for a larger cost. A pilot, on other draws, tells: `residual_ratio` is the share of the variance of the draws that the
polynomial leaves.

```python
def decay(x):
    return np.exp(-0.2 * x[0]) * x[1]

def slope(x):
    e = np.exp(-0.2 * x[0])
    return np.array([-0.2 * e * x[1], e])

v = c.variance(decay, "gradient", gradient=slope, gradient_cost=1, seed=1)
print(round(v.variance, 3), round(v.residual_ratio, 4), v.evaluations)      # 0.413 0.0006 43.0
```

The ratio is to be compared with (m + 1)·n/evaluations, the check left out: here 12/42; above it, `"blocks"` for the same cost is probably
better, and a warning says so. The pilot uses a few blocks only: it can be wrong, and no warning is not a proof. On sin(1.3 x₁) + exp(0.4 x₂) + 0.3 x₁x₂, with
the measurements of the example (σ = 1), the mean square error of `"gradient"` was 1.1 to 1.5 times that of `"direct"`, according to the
orientation of the axes, and the warning came two times out of three.

## When this brings nothing

- **The measurements are not independent**: a time series, an instrument that drifts, neighbouring pixels of an image that was interpolated. No
  method of this page is then unbiased, `"direct"` included: neighbours are alike, their dispersion is too small, and so is the
  estimate. With a correlation of 0.9 between successive measurements, 0.81 at two steps, and so on, `"direct"` gives on average 32 % of the variance for n = 6 in
  the example, and 80 % for n = 50. Nothing detects it. Take measurements far enough apart, or repeat the whole series.
- **The measurements are not normal**: only `"direct"` keeps its guarantee. The other methods draw points from a normal distribution, where F must
  also be defined.
- **F is affine**: `"direct"` is already the best unbiased estimate when the covariance is unknown.
- **Many measurements.** The gains above do not vanish when n increases, but the error of `"direct"` decreases as 1/√n, without any
  assumption on the distribution: with 500 measurements it is 12 % in the example, against 9 % for `"interpolation"`.
- **F is evaluated on measurements that you can repeat cheaply**: six more measurements are worth more than any method of this page.

## One measurement, or their mean

{meth}`Model.readings <errorcalculus.Model.readings>` declares the *mean* of repeated readings, with the standard deviation
s/√n. What is computed from it carries the error of F at this mean:

```python
m = ec.Model(order=1)
x, y = (m.readings(column, name=name) for column, name in zip(X.T, "xy"))
print(round((x**2 + y**2).std, 2))                # 0.39
print(round(c.variance(F, "interpolation", quadratic=True).variance**0.5, 2))      # 1.39
```

Take `readings` when the quantity is fixed and the measurements are averaged: the result is F(mean), and 0.39 its
standard deviation. Take `Calibration` when F will be applied to single measurements of the same kind, such as those of an instrument
used once per object: 1.39 is then the standard deviation of one output.

## Sources

Nothing here is new in its principle. Drawing normal measurements with a given mean and a given covariance: R. C. H. Cheng, *J. Statist. Comput.
Simulation* 21 (1985) 39–49, doi:10.1080/00949658508810795; D. T. Pham, *Mon. Weather Rev.* 129 (2001) 1194–1207; Ø. Langsrud,
*Stat. Comput.* 15 (2005) 53–60, doi:10.1007/s11222-005-4789-5. Averages given a sufficient statistic, and the best unbiased
estimates: B. H. Lindqvist and G. Taraldsen, *Biometrika* 92 (2005) 451–464, doi:10.1093/biomet/92.2.451; M. H. Hoyle, *Ann. Math.
Statist.* 39 (1968) 1125–1143; S. G. Ghurye and I. Olkin, *Ann. Math. Statist.* 40 (1969) 1261–1271,
doi:10.1214/aoms/1177697501; K. Y. F. Chan, S. M. S. Lee and K. W. Ng, *Stat. Comput.* 16 (2006) 267–277,
doi:10.1007/s11222-006-8078-8. Renewed pairs are the steps of Kac's walk: E. A. Carlen, J. S. Geronimo and M. Loss, *SIAM J. Math.
Anal.* 40 (2008) 327–364, doi:10.1137/070695423. Points of the simplex, and their random rotation: S. J. Julier, *Proc.
American Control Conference* (2003) 2430–2434, doi:10.1109/ACC.2003.1243439; A. Genz and J. Monahan, *SIAM J. Sci. Comput.* 19
(1998) 426–439, doi:10.1137/S1064827595286803. Controls: J. E. Angus, *Math. Comput. Simulation* 35 (1993) 1–13,
doi:10.1016/0378-4754(93)90033-Q; P. Chen, U. Villa and O. Ghattas, *J. Comput. Phys.* 385 (2019) 163–186,
doi:10.1016/j.jcp.2019.01.047. Propagation of a distribution by simulation: [JCGM 101](references.md).
