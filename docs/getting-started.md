# Getting started

Users of the package `uncertainties` can start from {doc}`coming-from-uncertainties`.

## Install

```sh
python -m pip install errorcalculus
```

Python 3.10 or later. NumPy is the only dependency; SciPy is used when it is installed.

## First order: error variances

A model holds the error sources and fixes the order of the calculus. At order 1, only error variances are propagated
(the calculus of Gauss). Start there; take order 2 when the function is curved over the errors, or when an input is biased.

```python
import errorcalculus as ec

m = ec.Model(order=1)
x = m.input(2.0, std=0.1, name="x")
y = m.input(3.0, std=0.2, name="y")

f = x * ec.exp(y / 10)
print(f)                   # 2.70 ± 0.15
print(f.value, f.std)      # 2.6997176151520064 0.1453842429031768
print(f.gamma)             # 0.021136578084529907, the error variance Γ[f]
print(dict(f.sharp))       # {'x': 0.13498588075760032, 'y': 0.05399435230304014}
print(ec.contributions(f)) # {'x': 0.01822118800390509, 'y': 0.0029153900806248158}
```

`std` is the standard deviation σ of the error on the number declared just before it, and "±" is one standard deviation of
the result, not an interval that contains it: to the first order,
√((∂f/∂x · 0.1)² + (∂f/∂y · 0.2)²) = 0.145. A sheet or a ruler that says "± 0.2" most often gives limits, not σ: write
`std=0.2 / 3**0.5`. Declared as it stands, it makes the error √3 times too large, with no message ({doc}`lab-work`). The contributions are variances: their sum is Γ[f] = `f.std ** 2`. The names are
optional labels, without effect on the numbers: for independent inputs, they are the keys of `contributions` and of
`sharp`, and an input without a name is called `x0`, `x1`, … (correlated inputs form one group, whose contribution is given
as a whole, under the name of the group: `c0`, or the argument `group=`; `m.members` gives its inputs).

Asking for a bias at order 1 raises {class}`~errorcalculus.FirstOrderError`:

```python
f.bias   # FirstOrderError: a first-order model does not propagate biases: declare the model with order=2 ...
```

## Second order: error variances and biases

The *bias* of a result is the mean of its error. At order 2, a model propagates it too; `bias=` declares the mean of the
error of an input, measured value minus true value.

```python
m = ec.Model(order=2)
x = m.input(2.0, std=0.1, bias=0.01, name="x")
y = m.input(3.0, std=0.2, name="y")        # bias not declared

f = x * ec.exp(y / 10)
print(f)                     # 2.70 ± 0.15 [bias 0.01]
s = f.summary(scale=1.0)
print(s.mean_value)          # 2.713756146750797, value + bias: not a correction, see below
print(s.assumed_zero_bias)   # ('y',)
print(f"{f:.3f}")            # 2.700 ± 0.145 [bias 0.014]
print(f"{f:S}")              # 2.70(15) [bias 0.01]
```

`print(f)` keeps two digits of the standard deviation, and the other numbers stop at the same decimal (a bias too small
for it keeps one digit). A format code chooses the digits: `.3f` gives three decimals, and `S` the short form, where the
number in parentheses is the standard deviation in units of the last digits (2.70(15) is 2.70 ± 0.15).
`help(ec.Quantity.__format__)` lists the codes.

Nothing is rounded in `f` itself: `f.value`, `f.std` and `f.bias` have every digit, and so has `repr(f)`, which a notebook
shows for a cell that ends with `f`. Arrays and `f.summary()` print every digit too. To store a result, write these three
numbers, not the text: `csv`, `pandas`, `np.savetxt` with `fmt="%s"`, `json.dumps` with `default=str` and `logging` call
`str(f)`, which has lost digits.

The bias of `y` was not declared: it is taken as zero, and `summary().assumed_zero_bias` names `y` for every result that
depends on it (`print` does not show it). With `Model(order=2, require_bias=True)`, an undeclared bias raises {class}`~errorcalculus.MissingBiasError` instead.

**An input can have no effect at the first order.** Where the derivative vanishes at the nominal value (cos β at 0, x² at
0), the first order gives this input no share of the variance, however large its error, and a model of order 1 says nothing:

```python
m = ec.Model(order=1)
length, beta = m.input(100.0, std=0.01, name="length"), m.input(0.0, std=0.05, name="beta")
projection = length * ec.cos(beta)
print(projection.std, ec.contributions(projection))    # 0.01 {'length': 0.0001}
```

For normal errors, the exact standard deviation is 0.177, almost all of it from `beta`. At order 2, the bias is −0.125, more than
twelve times the standard deviation, and `summary()` warns: if a nominal value sits at such a point, use a model of order 2.

### What the bias means, and how to correct by it

Let x be the true value of an input and x + h a measurement of it. The bias of f is the mean of f(x + h) − f(x) over the
errors h. A curved function creates one, even if h has mean 0. Take a square of side 2, whose measured side is 1.5 or
2.5, each half of the time: the error has mean 0 and standard deviation 0.5. The areas computed are 2.25 and 6.25. Their
mean is 4.25, too large by 0.25. The model finds this bias from the standard deviation:

```python
m = ec.Model(order=2)
side = m.input(2.0, std=0.5, bias=0.0, name="side")     # the true side
area = side ** 2
print(area.value, area.bias)               # 4.0 0.25
print(area.summary().mean_value)           # 4.25
```

**If the value declared is the true one**, value + bias is the mean of the results computed from measurements:
`mean_value`, in a summary, is this number.

**If the value declared is a measurement**, as is usual, the result computed from it exceeds the true one by the bias, on average (it is
too small if the bias is negative): to correct it, **subtract** the bias. For the two measurements of the example:

```python
corrected = []
for measured in (1.5, 2.5):
    area = ec.Model(order=2).input(measured, std=0.5, bias=0.0) ** 2
    corrected.append(area.value - area.bias)
print(corrected, sum(corrected) / 2)       # [2.0, 6.0] 4.0
```

The mean of the corrected results is the true area. Adding the bias would give 2.5 and 6.5, of mean 4.5: the error would be
doubled instead of removed. The same rule holds for the bias of an input: an instrument that reads 0.01 too high on average
has `bias=0.01`, to be subtracted. The correction is exact here because the function is quadratic; in general it leaves
errors of higher order.

Correcting a single result changes little when the bias is small against the standard deviation. It matters when many
results are averaged: the standard deviation of their mean decreases, the bias stays. An uncertainty budget that follows
Supplement 1 to the GUM asks another question, and adds the bias: see
[Add the bias, or subtract it?](examples-metrology.md#add-the-bias-or-subtract-it)

## Repeated measurements

Let v₁, …, vₙ be n measurements of the same quantity, repeated independently. Each has a standard deviation, estimated by
s = √(Σ (vᵢ − v̄)² / (n − 1)); but the number that enters the computation is their **mean** v̄, whose standard deviation
is √n times smaller (the variance of a mean of n independent errors is σ²/n):

```python
import numpy as np

v = np.array([5.007, 4.994, 5.005, 4.990, 4.999])
m = ec.Model(order=2)
volt = m.readings(v, bias=0.0, name="volt")
print(round(volt.value, 6), round(volt.std, 6))   # 4.999 0.003209
print(volt.interval(0.95))                        # 4.9990 ± 0.0089 [bias 0] (95 %, k = 2.78, df = 4)
```

`m.readings(v)` stands for `m.input(v.mean(), std=v.std(ddof=1) / np.sqrt(len(v)), df=len(v) - 1)`, where
`v.std(ddof=1)` is s (without `ddof=1`, NumPy divides by n). `df` is its number of degrees of freedom, n − 1. Only the
interval and `volt.df` read it: without `df`, s would count as known, and the interval at 95 %, too short, would hold the true value in 88 % of cases
({doc}`examples-metrology`, "An interval at 95 %"). The same holds for quantities measured *together*, at each
repetition: declare their means, with the covariance matrix of the means, which is that of the measurements divided by n.

```python
amp = np.array([0.01966, 0.01964, 0.01967, 0.01963, 0.01965])        # read at the same times as v
u, i = m.correlated([v.mean(), amp.mean()], cov=np.cov(v, amp) / len(v), df=len(v) - 1, bias=0.0, names=["u", "i"])
print(round((u / i).value, 3), round((u / i).std, 3))   # 254.402 0.082
```

The spread of the measurements says nothing of an error that is the same at every repetition. An unknown calibration
error, given by a standard uncertainty, is another input, added to the mean: `volt + m.input(0.0, std=0.01, bias=0.0)`. If
the error itself is known (an instrument that reads 0.01 too high), correct the readings for it first.

## Correlated inputs

```python
m = ec.Model(order=2)
a, b = m.correlated([1.0, 2.0], std=[0.1, 0.2], corr=[[1.0, 0.5], [0.5, 1.0]], bias=[0.0, 0.0],
                    names=["a", "b"])
g = a * b
print(ec.gamma(a, b))                  # 0.010000000000000002
print(ec.covariance_matrix([a, b]))    # [[0.01 0.01] [0.01 0.04]]
print(g.bias)                          # 0.010000000000000002 = Γ[a, b]
```

The parameters of a fit are correlated inputs: `m.fitted(*curve_fit(...))` declares them, with
`df=points - parameters` if the noise is estimated from the residuals, see {doc}`from-a-fit`.
Compute the predictions from these parameters, rather than declaring the covariance matrix of the predictions: with more predictions than
parameters this matrix is singular, and its rounding errors can make `correlated` refuse it. An asymmetry of 1e-9 at most on the
correlations, as rounding leaves in most computations, is averaged out; a larger one is refused.
`correlated` and `fitted` return a list. To apply NumPy functions to it, declare the inputs with `as_array=True`, or write
`np.exp(ec.array(p))`, `np.cumsum(ec.array(p))` for a list `p`: on the list itself, `np.exp` raises a `TypeError`, and
`np.cumsum` gives a plain NumPy array of objects.

## Arrays and linear algebra

```python
import numpy as np

m = ec.Model(order=2)
v = m.input_array([1.0, 2.0, 3.0], std=0.1, bias=0.0, name="v")
w = np.sqrt(v * v + 1)                 # NumPy ufuncs are routed to the error calculus
print(w.values, w.std, w.bias)

A = m.input_array([[2.0, 1.0], [1.0, 3.0]], std=0.01, bias=0.0, name="A")
x = ec.linalg.solve(A, np.array([1.0, 2.0]))
print(x.values, x.std, x.bias)         # [0.2 0.6] [0.004 0.00282843] [-4.e-06  8.e-06]
```

`ec.array` makes an array of quantities already declared. A number among them is exact, without error; numbers alone are
refused, because no quantity gives the model: keep them in a NumPy array, or declare them with `m.input_array`.

```python
c = ec.array([v[0], 2.0, v[1] * v[2]])
print(c.std)                           # [0.1 0. 0.36055513]
```

An array of n independent values, and each result computed from it, keeps the effect of every value on every element. That takes
8 n² bytes: 8 MB for 1000 values, 800 MB for 10 000. For a large image whose pixels are treated one by one, take one model
for each block of pixels: the numbers are the same.

Arrays also have `sum`, `mean`, `cumsum`, `max` and `min`, along an axis or over all the elements (for `max` and `min`
of close values, see {doc}`concepts`). For example, the energy used since the start, from the mean power of each hour.
Each reading has its own error, and all share the error of one calibration factor:

```python
power = np.array([120.0, 135.0, 128.0, 140.0])        # W, one value per hour
m = ec.Model(order=1)
factor = m.input(1.0, std=0.02, name="factor")        # calibration: 2 %, the same error at every hour
P = factor * m.input_array(power, std=3.0, name="P")  # reading errors: 3 W, independent
energy = np.cumsum(P)                                 # Wh, after 1, 2, 3 and 4 hours
print(energy.values)                                  # [120. 255. 383. 523.]
print(np.round(energy.std, 2))                        # [ 3.84  6.63  9.26 12.06]
print(round(np.sqrt(np.sum(P.std ** 2)), 2))          # 7.97
```

The last line adds the variances of the four hours as if their errors were independent: 7.97 Wh instead of 12.06 Wh,
since the calibration error does not average out.

For a large image treated by blocks, each model declares the common errors again. The standard deviations of the pixels are then
right. For a sum over the image, the effects of a common error add from block to block, and the independent errors add by their
variances:

```python
image = 1000.0 + np.arange(10_000.0).reshape(100, 100)     # counts, of standard deviation √count
stds, total, common, independent = [], 0.0, 0.0, 0.0
for row in image:                                          # one model for each row
    m = ec.Model(order=1)
    gain = m.input(2.0, std=0.001, name="gain")            # the same error for every pixel
    light = gain * m.input_array(row, std=np.sqrt(row), name="count")
    s = light.sum()
    stds.append(light.std)
    total += s.value
    common += s.sharp["gain"]                              # one error: its effects add
    independent += s.gamma - s.sharp["gain"] ** 2          # independent errors: their variances add
print(total / image.size)                                  # 11999.0, the mean over the image
print(round(np.hypot(common, independent ** 0.5) / image.size, 6))     # 6.196273
```

If no result combines two pixels, one error of standard deviation 1 can serve for all of them. The array then takes 8 bytes for each
pixel and each error:

```python
m = ec.Model(order=1)
gain = m.input(2.0, std=0.001, name="gain")
noise = m.input(0.0, std=1.0, name="noise")
light = gain * (image + np.sqrt(image) * noise)
print(np.allclose(light.std, stds))                        # True
```

The standard deviation of each pixel is right, and so is its bias at the second order. But the noises of two pixels are taken as
equal: a sum, a mean, a difference or a filter of pixels is then wrong, without a message.

## Your own functions

A function written with the functions of `errorcalculus` (or with the supported NumPy ufuncs) takes quantities as
it takes numbers. Any other function can be wrapped, with its derivatives or without them (they are then computed by
centred differences, and checked by step halving). For a solver with its own derivatives, see {doc}`external-solver`:

```python
@ec.wrap
def h(u, t):
    return u * np.sin(t)      # called with floats

m = ec.Model(order=2)
u = m.input(1.5, std=0.05, bias=0.0, name="u")
t = m.input(0.3, std=0.01, bias=0.0, name="t")
print(h(u, t))                # 0.443 ± 0.021 [bias -2e-05]
```

The steps of these differences are 6e-6 · max(|x|, 1) for the first derivatives and 1.2e-4 · max(|x|, 1) for the second
ones. For an argument much smaller than 1, such as a capacitance in farads, steps on its own scale are tried as well, and
nothing has to be given ({doc}`external-solver` says how the steps are chosen, and when a `step=` is useful). For the gain of an RC
filter at 200 Hz:

```python
def gain(R, C):
    return 1 / np.sqrt(1 + (2 * np.pi * 200 * R * C) ** 2)

m = ec.Model(order=2)
R = m.input(1e3, std=10.0, bias=0.0, name="R")          # ohms
C = m.input(1e-6, std=2e-8, bias=0.0, name="C")         # farads
print(f"{ec.wrap(gain)(R, C):.5f}")   # 0.62268 ± 0.00852 [bias 0.00008]
```

Derivatives describe the effect of small errors. If the function has a jump or a kink within reach of the errors, or is far from linear at their
scale, the result can be wrong without a warning: use {doc}`packets`, which needs no derivative.

A {class}`~errorcalculus.NumericalDerivativeWarning` says that a derivative is in doubt. The result can be right or wrong: do
not use it before you have followed the advice of the message (the tolerance of a solver, the step), or given the derivatives.

With `array_input=True`, the function receives one array. This gives the NumPy functions that arrays of quantities do
not support, for example the median of the powers above:

```python
middle = ec.wrap(np.median, array_input=True)(P)
print(middle.value, round(middle.std, 2))         # 131.5 3.38
```

At order 2, give the Hessian of a function that is piecewise linear, such as a median or a percentile: it is zero, and
finite differences between close values do not find it. For one output,
`ec.wrap(np.median, array_input=True, hessian=lambda v: np.zeros((v.size, v.size)))`.

The gradient and the Hessian of a function are available exactly:

```python
grad, hess = ec.sensitivities(lambda p, q: p * ec.sin(q), at=[1.5, 0.3], hessian=True)
```

## Comparing methods

{func}`~errorcalculus.compare_methods` computes the same model with other methods (see {doc}`comparison`):

```python
m = ec.Model(order=2)
x = m.input(1.0, std=1.0, bias=0.0, name="x")
cmp = ec.compare_methods(lambda x: ec.exp(x), [x], scale=1e-4, seed=1,
                         methods=("calculus", "sigma_points", "monte_carlo", "taylor2"))
print(cmp.table())
```

```text
method                value      variance           std          bias evaluations
---------------------------------------------------------------------------------
calculus            2.71828   0.000738906     0.0271828   0.000135914           1
sigma_points        2.71828    0.00073893     0.0271833   0.000135915           3
monte_carlo         2.71828   0.000736655     0.0271414   0.000135483     1000001
taylor2             2.71828   0.000738943     0.0271835   0.000135914           2
```
