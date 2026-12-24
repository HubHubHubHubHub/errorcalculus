# From a fit to a result

A least-squares fit returns estimates of its parameters and a covariance matrix. {meth}`Model.fitted
<errorcalculus.Model.fitted>` declares them in one line; the quantities computed from them then carry the right error,
provided that the matrix is the right one.

## An example

A signal decays as a·exp(−k t). Eight readings were taken, one per hour, with independent errors of standard deviation
0.5, known from the instrument. We want the half-life, ln 2 / k. The fit takes a few lines of NumPy:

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

The parameters of a fit form one group of correlated errors. Its name, `fit(a, k)`, appears in
`contributions`, `summary()` and `m.groups`; `group="run 3"` gives another one. The names are labels, in the order of
`popt`: another order passes unseen. Two fits in one model need different names (`names=["a2", "k2"]`, also for a result of
lmfit).

With SciPy, `popt` and `pcov` come from `curve_fit`; a result of lmfit is given as it is, with its names:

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

For a result of lmfit, the list holds the parameters that were varied, in the order of `result.var_names`. A fixed
parameter is a number, `result.params["b"].value`. A parameter tied to others by an expression is to be computed from them
(the width of a peak from its `sigma`, for instance).

## Which matrix does the tool return?

Let σᵢ be the standard deviation of the error of the reading i, and J the matrix of the derivatives of the model, each
row divided by its σᵢ. The covariance matrix of the estimates is C = (JᵀJ)⁻¹ when the errors of the readings are
independent, and small enough for the model to be nearly linear over them.

- **The σᵢ are known**, from the instrument or from a study of its noise. C is the matrix to give.
- **The σᵢ are known only up to a common factor**: you gave relative weights, or none, and the tool then takes all the σᵢ
  equal. The factor is estimated from the residuals rᵢ: χ² = Σ rᵢ²/σᵢ², ν is the number of points minus the number of
  parameters, and the matrix to give is C·χ²/ν. A model that is wrong gives larger residuals, read as larger errors.

**Is the noise the same everywhere?** Plot the residuals against the fitted curve fᵢ. If they spread as the curve rises, equal
σᵢ are wrong, and χ²/ν does not repair them. We simulated decays 10·exp(−0.5 t), read once per hour from t = 0, with a normal
noise of 5 or 10 % of the signal (20 000 series in each case). With equal σᵢ, the intervals at 95 % held the true half-life in
94 % of the cases with 4 readings, but in about 75 % with 8 and 48 % with 16: the readings of the tail, the most
precise, do not get their weight. For a noise proportional to the signal, fit without weights, fit again with
σᵢ = fᵢ, once more with the new curve, and keep the factor χ²/ν: the intervals held the true value in 95 % of the cases, for
the three numbers of readings. For counts, do the same with σᵢ = √fᵢ (repeated until the curve no longer changes, this
gives the estimates of maximum likelihood for Poisson counts). With the wrong one of these two models, or a noise between
them, they held it in 92 to 94 % of the cases with 8 readings, but in as few as 77 % with 16. Take fᵢ and not the
readings, whose weights favour those that are too low by chance. With few points the plot may show nothing: what you know
of the instrument decides.

**Are the errors independent?** Plot the residuals in the order of the readings. Long runs of the same sign, or an
autocorrelation ρ = Σ rᵢ rᵢ₊₁ / Σ rᵢ² well above 2/√n for n readings at regular intervals, say that the curve is wrong, or
that neighbouring errors are alike. In the second case the standard deviations are too small, and χ²/ν does not repair them:
give the fit the covariance s² ρ^|i−j|, where s² is the variance of the residuals. They are then better, but still too small:
{doc}`examples-carbon-dioxide` measures it on real data. A small autocorrelation does not show that the errors are
independent: with 15 points, a noise with ρ = 0.9 leaves on average 0.35 after the fit of a line, and 0.18 after that of a
parabola, below 2/√n = 0.52. With a short series, ρ must come from what you know of the measurement.

**Repeated readings.** A standard deviation sᵢ computed at each point from its own few readings is not a known σᵢ: the
points whose readings agree by chance take nearly all the weight. With three readings per point, the standard deviation
of the slope of a line through 12 points comes out more than twice too small, and χ²/ν does not repair it. Fit the means
of the r readings, with a noise estimated from the n points together: σᵢ = s/√r, where s² is the mean of the sᵢ², if it is the
same everywhere; σᵢ = q·fᵢ/√r, with fᵢ from a first fit and q² the mean of the (sᵢ/fᵢ)², if it is proportional to the
signal. These σᵢ then count as known, with n(r − 1) degrees of freedom.

Many tools multiply by χ²/ν unless told otherwise, even when the σᵢ were given. `fitted` cannot tell from the numbers,
and multiplies nothing: choose the option.

| Tool | σᵢ known | σᵢ relative, or unknown and all equal |
|---|---|---|
| `scipy.optimize.curve_fit` | `sigma=s, absolute_sigma=True` | the default |
| `np.polyfit` (highest degree first) | `w=1/s, cov="unscaled"` | `cov=True` |
| lmfit | `weights=1/s, scale_covar=False` | the default |
| `scipy.optimize.least_squares` (residuals divided by s, `loss="linear"`) | `C = np.linalg.inv(r.jac.T @ r.jac)` | `C * 2 * r.cost / nu` |
| iminuit (a χ² cost, such as `LeastSquares`) | `mi.values, mi.covariance` | `mi.covariance * mi.fval / nu` |
| `scipy.stats.linregress` | use `np.polyfit` | use `np.polyfit(x, y, 1, cov=True)` |

Both columns were checked by running the tools on a fit of known covariance, with SciPy 1.17, lmfit 1.3 and
iminuit 2.34. The traps:

- `np.polyfit` takes `w=1/s`, not 1/s²; without `cov=`, it returns the coefficients alone, and `fitted(*...)` receives
  as many numbers;
- `absolute_sigma=True` without `sigma=` takes every σᵢ equal to 1;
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
The scaled standard deviation inherits this dispersion: it is itself known to about 1/√(2ν), here 29 %.
This is why the σᵢ are to be used when they are known. An abnormal χ²/ν then says that the model, or the σᵢ, are wrong: look for
the cause rather than multiply. For ν = 6, it lies between 0.21 and 2.41 in 95 % of the cases.

**Intervals.** When the σᵢ are estimated, an interval takes the quantiles of Student's t instead of the normal ones, with ν
degrees of freedom for the factor χ²/ν, n(r − 1) for repeated readings. With 3 points read twice, ± 2 standard deviations hold
the true value in 86 % of the cases; 95 % takes ± 3.2. Give ν by `df=`, and `interval` finds the factor:

```python
estimated = ec.log(2.0) / ec.Model(order=1).fitted(popt, pcov * reduced, df=nu)[1]
print(estimated.interval(0.95))                   # 1.38 ± 0.17 (95 %, k = 2.45, df = 6)
```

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

## Data that already carry an error

The data to fit can be quantities themselves: logarithms of readings, or abscissae that were measured. There are two ways, and
each has its limit.

**Independent errors on y, exact x.** Give the fitting tool the values and the standard deviations, then its result to `fitted`.
A voltage decays as exp(−t/τ): its logarithm is a line in t, of slope −1/τ.

```python
lab = ec.Model(order=1)
ln_U = ec.log(lab.input_array([6.02, 3.61, 2.25, 1.32, 0.83], std=0.02, name="U"))      # volts
clock_times = np.arange(0.0, 50.0, 10.0)                                                # seconds
slope, start = lab.fitted(*np.polyfit(clock_times, ln_U.values, 1, w=1 / ln_U.std, cov="unscaled"), names=["slope", "start"])
independent = -1 / slope
print(round(independent.value, 2), round(independent.std, 2))     # 20.02 0.12
```

With `curve_fit`, write `sigma=ln_U.std, absolute_sigma=True`. The tool takes these errors as independent. An error common to all
the points must not be in them: with a gain known to 5 % left in `ln_U`, the standard deviation of the slope comes out more than
five times that of the right fit, and that of the intercept 22 % too small. And the parameters are new inputs: what they share with the other
quantities of the model is lost.

**Errors on x, or errors common to several points.** Compute the fit on the quantities. For a line, least squares are a linear
system. Here each time has an error of 0.3 s, and the clock itself is known to 1 %:

```python
times = lab.input_array(clock_times, std=0.3, name="t") * lab.input(1.0, std=0.01, name="clock")
s = ln_U.std                                                      # numbers: they only set the weights
A = ec.array([[q, 1.0] for q in times]) / s[:, None]
slope, start = ec.linalg.solve(A.T @ A, A.T @ (ln_U / s))
tau = -1 / slope
print(round(tau.value, 2), round(tau.std, 2))                     # 20.02 0.39
```

The value is the same, and the standard deviation more than three times that of the first way, which ignores the errors of the times.
All the errors are followed, and so are their links with the rest of the model. The value remains that of least squares: the
errors of x do not change the weights, and they flatten the line on average, by a small amount if they are small against the range of
x. A model of order 2 counts it in the bias of the slope.

If the model is not linear in its parameters, write a function `fit` that takes x and y joined in one array and returns the k
parameters, then `ec.wrap(fit, array_input=True, n_outputs=k)(np.concatenate([x, y]))`. The derivatives are numerical, and a
{class}`~errorcalculus.NumericalDerivativeWarning` says when the iterations of the fit stop too early for them. With `curve_fit` or
`least_squares`, the standard deviations are hardly affected, but **at order 2 the bias then means nothing**, and a smaller tolerance
does not repair it. Give a step of one standard deviation, `step=np.concatenate([x.std, y.std])`: on the examples that we tried,
the bias is then right to 5 %, although a warning can remain. A step must be positive: if x is exact, write `fit` as a function of y alone, with
`step=y.std`. A fit iterated until it no longer moves, as the one at the top of this page, does not need this.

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
of the half-life is here twice too large. To decide, 100 000 series of readings are drawn around the fitted curve,
taken as the truth, and fitted:

```python
rng = np.random.default_rng(1)
estimates = fit(model(popt) + sigma * rng.standard_normal((100_000, 8)))
errors = np.log(2) / estimates[:, 1] - half_life.value
print(round(errors.std(), 4))                     # 0.115
print(round(errors.mean(), 4), round(errors.std() / 100_000**0.5, 4))    # 0.0043 0.0004
```

The mean error agrees with 0.0046, and excludes 0.0094. Without a simulation,
`ec.wrap(fit, array_input=True, n_outputs=2)` gives the standard deviations and the biases of a and k too, if its inputs
are the values of the fitted curve, `model(popt)`; from the readings `y`, it gives others (0.0057 instead of 0.0053 for
the bias of a).

**Correct by subtracting.** The bias is the mean of (estimate − true value), as in {doc}`getting-started`: the corrected half-life is
`half_life.value - half_life.bias`. Adding would double the bias. In particular, do not take
`summary().mean_value` here: it is value + bias, the mean of the results when the value is the true one.

```python
print(round(half_life.value - half_life.bias, 4))             # 1.3773
```

The correction is 4 % of the standard deviation: for one fit, it does not matter. It does for the average of many fits, whose
standard deviation decreases while the bias stays: here, they are equal after about 600 fits.

When the σᵢ are unknown, the same formulas apply, with the scaled matrix. When the model is linear in its parameters
(`np.polyfit`), the estimates have no bias: declare `bias=0.0` in a model of order 2.

## When the matrix means nothing

`fitted` refuses these matrices, except some that rounding has only partly spoilt.

**A matrix that is infinite or missing.** `curve_fit` returns infinities when a parameter has no effect on the model,
or when there are as many parameters as points and no known σᵢ. lmfit gives no matrix when a
parameter has no effect, when the fit was stopped before its end, or with some of its methods.

**A parameter of lmfit at its bound.** The matrix describes errors that go both ways, and there they cannot: lmfit gives
no matrix, or one that depends on the initial values. Widen the bound if it has no meaning; otherwise, fix the
parameter there: the errors of the others are then those of the model with this value.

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

Centre and scale the variable: the curve is the same, and the coefficients are well determined. Do it even if a matrix
passes: near the limit, one from `curve_fit` was accepted with standard deviations wrong by 20 %.

```python
u = (year - year.mean()) / 15
c = ec.Model(order=1).fitted(*np.polyfit(u, series, 3, w=np.full(31, 1 / 0.1), cov="unscaled"))
in_2020 = c[0] + c[1] + c[2] + c[3]                # u = 1
print(round(in_2020.std, 4))                      # 0.064
```

## What `fitted` cannot see

These pass without a message: look at the standard deviations.

- **A bound, in two arrays.** Near an active bound, `curve_fit` returns a matrix as if there were none, and iminuit gives
  almost no error to the parameter: compare `popt` with the bounds. With any tool, a bound within one or two standard
  deviations of the estimate makes the errors differ from those of the matrix, with a mean that is not 0.
- **A parameter without effect on the model.** `curve_fit` with bounds returns a variance of 0 for it, which is also how a
  fixed parameter is declared.
- **As many parameters as points**, with the default of lmfit: it multiplies by a χ² that is almost 0, and so is the matrix.
- **Parameters below about 1e-6 in `curve_fit` with bounds**, such as a lifetime of 2 ns given in seconds: the standard
  deviations can be wrong by a factor of several. Choose other units (here, ns), or give the derivatives, `jac=`.
- **A matrix copied with a few digits.** Between strongly correlated parameters, this can change a standard deviation several
  times over. Pass all the digits.
- **Another matrix of the right shape**: `np.sqrt(pcov)`, or `np.diag(perr)` with the standard deviations `perr`.
- **Errors that are not independent from one reading to the next.** An error common to all of them, such as that of a
  calibration, does not show in the residuals, nor in the matrix. For a scale known to 1 %, multiply the
  results that it affects by another input, `m.input(1.0, std=0.01)` (here the amplitude; the half-life does not
  depend on the scale). Errors that are correlated in another way go into the fit itself: `sigma=` of `curve_fit` accepts a
  covariance matrix. If the data are quantities, see [Data that already carry an error](#data-that-already-carry-an-error).
