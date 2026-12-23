# From a fit to a result

A least-squares fit returns estimates of its parameters and a covariance matrix. {meth}`Model.fitted
<errorcalculus.Model.fitted>` declares them in one line; the quantities computed from them then carry the right error,
provided that the matrix is the right one. This page follows an example to its result, says which matrix each tool
returns, and ends with the bias.

## An example

A signal decays as a·exp(−k t). Eight readings were taken, one per hour, with independent errors of standard deviation
0.5, known from the instrument. The wanted result is the half-life, ln 2 / k. The fit takes a few lines of NumPy
(Gauss–Newton steps; `model` and `fit` also take many series at once, which will serve below):

```python
import numpy as np
import errorcalculus as ec

t = np.arange(8.0)
y = np.array([10.31, 5.81, 4.02, 2.05, 1.62, 0.93, 0.20, 0.61])
sigma = 0.5

def model(p):
    return p[..., :1] * np.exp(-p[..., 1:] * t)

def jacobian(p):                                  # one row per point, one column per parameter
    e = np.exp(-p[..., 1:] * t)
    return np.stack([e, -p[..., :1] * t * e], axis=-1)

def fit(y):
    p = np.broadcast_to([10.0, 0.5], y.shape[:-1] + (2,))
    for _ in range(20):
        J = jacobian(p)
        Jt = np.swapaxes(J, -1, -2)
        p = p + np.linalg.solve(Jt @ J, Jt @ (y - model(p))[..., None])[..., 0]
    return p

popt = fit(y)
J = jacobian(popt)
pcov = np.linalg.inv(J.T @ J) * sigma**2
print(popt.round(4))                              # [10.1861  0.5016]
```

From there, the result:

```python
m = ec.Model(order=1)
a, k = m.fitted(popt, pcov, names=["a", "k"])
half_life = ec.log(2.0) / k
print(round(half_life.value, 4), round(half_life.std, 4))     # 1.382 0.1139
print(list(ec.contributions(half_life)))          # ['fit(a, k)']
```

The parameters of a fit form one group of correlated errors. Its name, `fit(a, k)`, is where the names are read again: in
`contributions`, in `summary()`, in `m.groups`; `group="run 3"` gives another one. The names are labels, in the order of
`popt`, and nothing can tell that they were given in another order: compare the values with what you expect. Two fits in
one model need different names (`names=["a2", "k2"]`, also for a result of lmfit).

With SciPy, `popt` and `pcov` come from `curve_fit`; the result of a fit by lmfit is given as it is, and its parameters
keep their names:

```py
from scipy.optimize import curve_fit

def f(t, a, k):
    return a * np.exp(-k * t)

s = np.full(8, 0.5)
a, k = ec.Model(order=1).fitted(*curve_fit(f, t, y, p0=[10, 0.5], sigma=s, absolute_sigma=True))
print(round((ec.log(2.0) / k).std, 4))            # 0.1139
```

```py
import lmfit

result = lmfit.Model(f).fit(y, t=t, a=10, k=0.5, weights=1 / s, scale_covar=False)
a, k = ec.Model(order=1).fitted(result)
print(round((ec.log(2.0) / k).std, 4))            # 0.1139
```

lmfit's covariance matrix holds the parameters that were varied, in the order of `result.var_names`, and so does the
list that `fitted` returns. A fixed parameter is a number, `result.params["b"].value`. A parameter tied to others by an
expression is not in the list either: compute it from the others (the width of a peak from its `sigma`, for instance).

## Which matrix does the tool return?

Let σᵢ be the standard deviation of the error of the reading i, and J the matrix of the derivatives of the model, each
row divided by its σᵢ. The covariance matrix of the estimates is C = (JᵀJ)⁻¹ when the errors of the readings are
independent, and small enough for the model to be nearly linear over them.

- **The σᵢ are known**, from the instrument or from a study of its noise. C is the matrix to give.
- **The σᵢ are known only up to a common factor**: no σ was given, or only relative weights. The factor is then
  estimated from the residuals rᵢ: χ² = Σ rᵢ²/σᵢ², ν is the number of points minus the number of parameters, and the
  matrix to give is C·χ²/ν. This takes for granted that the model is right: a model that is wrong gives larger residuals, which
  are then read as larger errors.

**Repeated readings.** A standard deviation sᵢ computed at each point from its own few readings is not a known σᵢ: the
points whose readings agree by chance take nearly all the weight. With three readings per point, the standard deviation
of the slope of a straight line through 12 points comes out more than twice too small, the true slope lies within it one
time in three instead of two times in three, and the factor χ²/ν does not repair this. Estimate the noise from all the
points together:

- if it is the same everywhere, take s² = the mean of the sᵢ², fit the means of the r readings, and give s/√r to each
  point as a known σᵢ;
- if it varies with the signal, a common s would be wrong. For a noise proportional to the signal, fit once without
  weights, take q² = the mean of (sᵢ/fᵢ)², where fᵢ is the fitted curve, give q·fᵢ/√r as σᵢ, and do it once more with the
  new curve. Use fᵢ and not the readings: weights computed from the readings favour those that are too low by chance, and the
  fit is biased.

Many tools multiply by χ²/ν unless told otherwise, even when the σᵢ were given. `fitted` cannot tell from the numbers,
and multiplies nothing: choose the option.

| Tool | σᵢ known | σᵢ unknown, or relative |
|---|---|---|
| `scipy.optimize.curve_fit` | `sigma=s, absolute_sigma=True` | the default |
| `np.polyfit` (highest degree first) | `w=1/s, cov="unscaled"` | `cov=True` |
| lmfit | `weights=1/s, scale_covar=False` | the default |
| `scipy.optimize.least_squares` (residuals divided by s, `loss="linear"`) | `C = np.linalg.inv(r.jac.T @ r.jac)` | `C * 2 * r.cost / nu` |
| `scipy.odr` (deprecated) after `set_job(fit_type=2)`, odrpack with `task="OLS"` | `out.beta, out.cov_beta` | `out.beta, out.cov_beta * out.res_var` |
| iminuit (a χ² cost, such as `LeastSquares`) | `mi.values, mi.covariance` | `mi.covariance * mi.fval / nu` |
| `scipy.stats.linregress` | use `np.polyfit` | use `np.polyfit(x, y, 1, cov=True)` |

Both columns were checked by running the tools on a fit of known covariance, with SciPy 1.17, lmfit 1.3, iminuit 2.34
and odrpack 0.10. Five traps:

- `np.polyfit` takes `w=1/s`, not 1/s²;
- `absolute_sigma=True` without `sigma=` takes every σᵢ equal to 1;
- the two ODR tools make by default another fit, with errors on x as well (of standard deviation 1 if none is given):
  the options of the table ask for errors on y alone;
- their `sd_beta` is already multiplied by √(χ²/ν), their `cov_beta` is not;
- `linregress` returns two standard errors without the covariance of the slope and the intercept.

In the example, the errors were known. Here is what the default of `curve_fit` and of lmfit would have given:

```python
nu = len(y) - len(popt)
reduced = np.sum(((y - model(popt)) / sigma) ** 2) / nu
print(nu, round(reduced, 3))                      # 6 0.352
scaled = ec.log(2.0) / ec.Model(order=1).fitted(popt, pcov * reduced)[1]
print(round(scaled.std, 4))                       # 0.0675
```

This χ²/ν is low, but not abnormal: with 6 degrees of freedom, its mean is 1 and its standard deviation √(2/ν) = 0.58.
The scaled standard deviation inherits this dispersion: it is itself known to about 1/√(2ν), here 29 %
(and 50 % for ν = 2). This is why the σᵢ are to be used when they are known. When they are not, an interval around the result takes
the quantiles of Student's t with ν degrees of freedom instead of the normal ones. And when the σᵢ are known, a χ²/ν
farther from 1 than two or three times √(2/ν) says that the model, or the σᵢ, are wrong: look for the cause rather
than multiply.

## Do not leave the covariance behind

The estimates of a and k are correlated. The signal at t = 1.5 h, computed from the two parameters, with and without
their covariance:

```python
level = a * ec.exp(-1.5 * k)
apart = ec.Model(order=1)
a1, k1 = (apart.input(v, std=s) for v, s in zip(popt, np.sqrt(np.diag(pcov))))
print(round(level.std, 3), round((a1 * ec.exp(-1.5 * k1)).std, 3))   # 0.262 0.37
```

Nothing signals the mistake: the value is the same.

## The bias of the result

**The bias of the estimates.** When the model is not linear in its parameters, the least-squares estimates are biased,
even with readings that are not: the mean of (estimate − true value) is not 0, but of the order of the variance. To
this order it is b = −½ (JᵀJ)⁻¹ Jᵀ m, with mᵢ = Σⱼₗ Cⱼₗ ∂²fᵢ/∂pⱼ∂pₗ / σᵢ ([Pázman and Denis 1999](references.md), eq.
(14), without constraint; they attribute the formula to M. J. Box, 1971). It does not require normal errors. For another
model, `ec.sensitivities(f, at=popt, hessian=True)` gives the first and second derivatives at one point. For the example:

```python
def estimate_bias(p, pcov, sigma):
    e = np.exp(-p[1] * t)
    curvature = 2 * pcov[0, 1] * (-t * e) + pcov[1, 1] * p[0] * t**2 * e      # Σ C ∂²f; ∂²f/∂a² = 0
    return -0.5 * np.linalg.pinv(jacobian(p) / sigma) @ (curvature / sigma)

b = estimate_bias(popt, pcov, sigma)
print(b.round(5))                                 # [0.00525 0.00173]
```

**The bias of the function.** ln 2 / k is curved, and adds a bias of the same order, ½ (ln 2 / k)″ var(k). At order 2,
errorcalculus adds the two, if the first is given by `bias=`:

```python
m = ec.Model(order=2)
a, k = m.fitted(popt, pcov, names=["a", "k"], bias=b)
half_life = ec.log(2.0) / k
without = ec.log(2.0) / ec.Model(order=2).fitted(popt, pcov)[1]
print(round(half_life.bias, 4), round(without.bias, 4))       # 0.0046 0.0094
```

Without `bias=`, the bias of the estimates is taken as 0 (`without.summary().assumed_zero_bias` names the group), and the bias
of the half-life is here twice too large. A simulation decides between the two. The fitted curve is taken as the
truth, and 100 000 series of readings are drawn around it and fitted:

```python
rng = np.random.default_rng(1)
estimates = fit(model(popt) + sigma * rng.standard_normal((100_000, 8)))
errors = np.log(2) / estimates[:, 1] - half_life.value
print(round(errors.std(), 4))                     # 0.115
print(round(errors.mean(), 4), round(errors.std() / 100_000**0.5, 4))    # 0.0043 0.0004
```

The mean error agrees with 0.0046, and excludes 0.0094.

**Correct by subtracting.** The bias is the mean of (estimate − true value), and the estimate is what we have: the
corrected half-life is `half_life.value - half_life.bias`. The simulation shows it: its results are too large by
0.0043, on average. Adding would double the bias. In particular, do not take `summary().corrected_value` here: it is
value + bias, the mean of the results when the value is the true one.

```python
print(round(half_life.value - half_life.bias, 4))             # 1.3773
```

The correction is 4 % of the standard deviation: for one fit, it does not matter. It matters when the results of many
fits are averaged, because the standard deviation of the mean decreases, and the bias stays: here, after about 600 fits,
they are equal.

When the σᵢ are unknown, the same formulas apply, with the scaled matrix. When the model is linear in its parameters
(`np.polyfit`), the estimates have no bias: declare `bias=0.0`.

## When the matrix means nothing

`fitted` refuses the matrices of this section. Those of the next one, it cannot tell from right ones.

**A matrix that is infinite or missing.** `curve_fit` returns infinities when a parameter has no effect on the model,
or when there are as many parameters as points and no known σᵢ. lmfit gives no matrix when
a parameter has no effect, when the fit was stopped before its end, or with some of its methods.

**A parameter of lmfit at its bound.** The matrix describes errors that go both ways, and there they cannot: lmfit gives
no matrix, or one that depends on the initial values. A parameter is at its bound when it ended within 1e-4 of its
standard deviation from it. Widen the bound if it has no meaning; otherwise, fix the parameter there and fit the others,
knowing that their errors are then those of the model with this value.

**A matrix spoilt by rounding.** A polynomial in a variable that is far from 0 has coefficients whose errors nearly
cancel each other, and the floats may not hold enough digits for that:

```python
year = np.arange(1990.0, 2021.0)
series = np.sin((year - 1990) / 10)
powers = year[:, None] ** np.arange(4)
curve_errors = np.linalg.inv(powers.T @ powers) * 0.1**2
try:
    ec.Model(order=1).fitted([0.0, 0.0, 0.0, 0.0], curve_errors)
except ec.CovarianceError as error:
    print(str(error)[:69])
```

```text
pcov is singular, or not positive, within the precision of the floats
```

Centre and scale the variable: the curve is the same, and the coefficients are well determined.

```python
u = (year - year.mean()) / 15
c = ec.Model(order=1).fitted(*np.polyfit(u, series, 3, w=np.full(31, 1 / 0.1), cov="unscaled"))
in_2020 = c[0] + c[1] + c[2] + c[3]                # u = 1
print(round(in_2020.std, 4))                      # 0.064
```

## What `fitted` cannot see

These pass without a message. Look at the standard deviations before you go on.

- **A bound, in two arrays.** Near an active bound, `curve_fit` returns a matrix as if there were none, and iminuit gives
  almost no error to the parameter: compare `popt` with the bounds. More generally, when an estimate is
  within one or two standard deviations of its bound, whatever the tool, the bound acts on the estimates of other
  series of readings: their errors are not those of the matrix, and their mean is not 0.
- **A parameter without effect on the model.** `curve_fit` with bounds returns a variance of 0 for it, which is also how a
  fixed parameter is declared.
- **As many parameters as points**, with the default of lmfit: it multiplies by a χ² that is almost 0, and so is the matrix.
- **Very small parameters in `curve_fit` with bounds**, below about 1e-6: a lifetime of 2 ns given in seconds, for instance. SciPy
  then computes the derivatives with a step made for parameters of order 1, and the standard deviations were wrong by a factor
  of 6 to 7 in a trial. Choose units where the parameters are of order 1 (here, ns), or give the derivatives, `jac=`.
- **A matrix copied with a few digits.** When the parameters are strongly correlated, the digits that were dropped are those that
  count: for a straight line through the years 2000 to 2024, a matrix copied with five digits halves the standard
  deviation of the line in 2012. Pass the matrix that the tool returned, with all its digits.
- **Another matrix of the right shape**: `np.sqrt(pcov)`, or `np.diag(perr)` with the standard deviations `perr`.
- **Errors that are not independent from one reading to the next.** An error common to all the readings, such as that of a
  calibration, does not increase the residuals, and is not in the matrix. For a scale known to 1 %, multiply the
  results that it affects by another input, `m.input(1.0, std=0.01, bias=0.0)` (here the amplitude; the half-life does not
  depend on the scale). Errors that are correlated in another way go into the fit itself: `sigma=` of `curve_fit` accepts a
  covariance matrix.
