# Coming from uncertainties

[uncertainties](https://uncertainties.readthedocs.io/) propagates standard deviations to the first order, with
correlations. errorcalculus does the same (the two are compared in the test suite, guarantee G15), and adds the second
order: the *bias* that a curved function creates. This page translates the usual operations, then shows what is new
and what is missing.

## The same computation

With `uncertainties`:

```py
from uncertainties import ufloat, umath

x = ufloat(2.0, 0.1)
y = ufloat(3.0, 0.2)
f = x * umath.exp(y / 10)
print(f.n, round(f.s, 12))            # 2.6997176151520064 0.145384242903
```

With `errorcalculus`, the errors belong to a *model*, which fixes the order of the calculus:

```python
import errorcalculus as ec

m = ec.Model(order=1)                 # first order: standard deviations only
x = m.input(2.0, std=0.1, name="x")
y = m.input(3.0, std=0.2, name="y")
f = x * ec.exp(y / 10)
print(f.value, f.std)                 # 2.6997176151520064 0.1453842429031768
```

## Dictionary

| uncertainties | errorcalculus |
|---|---|
| `ufloat(2.0, 0.1)` | `m.input(2.0, std=0.1)`, with `m = ec.Model(order=1)` |
| `ufloat(2.0, 0.1, "x")` (a tag) | `m.input(2.0, std=0.1, name="x")` (a name, unique in the model) |
| `ufloat_fromstr("2.00(10)")` | `m.input("2.00(10)")` (see *What differs*) |
| `f.n`, `f.s` | `f.value`, `f.std` |
| `print(x)`, one or two digits of the standard deviation | `print(f"{x:u}")`; `print(x)` keeps two digits |
| `f"{f:.3f}"`, `f"{f:.1uS}"` | the same codes, with the bias at the second order (see *What differs*) |
| `umath.sin(x)` | `ec.sin(x)`, or `np.sin(x)` |
| `umath.gamma(x)` (the function Γ) | `ec.wrap(math.gamma)(x)`; `ec.gamma(x)` is the variance of the error of x |
| `f.error_components()` (standard deviations) | `ec.contributions(f)` (variances: their sum is `f.std**2`; one term for a group of correlated inputs) |
| `f.derivatives[x]` | `ec.sensitivities(func, at=[2.0, 3.0])`, the gradient of a function |
| `correlated_values(values, cov)` | `m.correlated(values, cov=cov)` |
| `correlated_values_norm([(v, s), …], corr)` | `m.correlated(values, std=stds, corr=corr)` |
| `covariance_matrix([f, g])`, `correlation_matrix([f, g])` | `ec.covariance_matrix([f, g])`, `ec.correlation_matrix([f, g])` |
| `unumpy.uarray(values, stds)` | `m.input_array(values, std=stds)` |
| `unumpy.nominal_values(a)`, `unumpy.std_devs(a)` | `a.values`, `a.std` |
| `unumpy.ulinalg.inv(a)` | `ec.linalg.inv(a)`, and `ec.linalg.solve(a, b)` |
| `unumpy.umatrix(values, stds)`, `a * b`, `a.I` | `m.input_array(values, std=stds)`, `a @ b`, `ec.linalg.inv(a)`; `a * b` is the product element by element |
| `uncertainties.wrap(f)` | `ec.wrap(f)`, with `gradient=` if it is known ({doc}`external-solver`) |
| `uncertainties.wrap(f)(x, table, mode="b")` | `ec.wrap(lambda x: f(x, table, mode="b"))(x)`: arrays, options and integers go inside |
| `uncertainties.wrap(f)(x, gain=g)`, g a quantity | `ec.wrap(lambda x, g: f(x, gain=g))(x, g)`: a quantity stays an argument |
| `ufloat_fromstr(repr(x))`, without loss | write `f"{x.value!r} {x.std!r}"` (and `x.bias!r` at the second order); read `v, s = map(float, text.split())`, then `m.input(v, std=s)`, a new independent input |
| `plt.errorbar(x, unumpy.nominal_values(y), unumpy.std_devs(y))` | `plt.errorbar(x, y.values, yerr=y.std, fmt="o")`; `plt.plot(x, y)` draws the values alone, without a message |

## Correlated values: the result of a fit

A fit returns the parameters and their covariance matrix. With `uncertainties`:

```py
from uncertainties import correlated_values

a, b = correlated_values([1.2, 0.7], [[0.04, -0.018], [-0.018, 0.01]])
print(round((a + 2 * b).s, 9))        # 0.089442719
```

With `errorcalculus`, {meth}`Model.fitted <errorcalculus.Model.fitted>` takes the same two objects (for SciPy,
`m.fitted(*curve_fit(...))`, with `df=points - parameters` if the noise is estimated from the residuals), or the result of a fit by lmfit:

```python
m = ec.Model(order=1)
a, b = m.fitted([1.2, 0.7], [[0.04, -0.018], [-0.018, 0.01]], names=["a", "b"])
print(round((a + 2 * b).std, 9))      # 0.089442719
print(round(ec.covariance_matrix([a, b])[0, 1], 9))   # -0.018
```

The two errors nearly cancel in a + 2b. Declared independent, the same parameters would give 0.283, three times too
much: never copy the standard deviations of a fit without its covariance matrix. Whether this matrix has the right scale
depends on the options of the fit: see {doc}`from-a-fit`. Copy a printed matrix with all its digits, and both triangles:
rounded to three decimals, it can be refused, or give a wrong standard deviation without a message.

## What the second order adds

Take a length whose nominal value is 10, with an error h of mean 0 and standard deviation 1, and its square. To the first
order, the area is 100 ± 20; but the mean of (10 + h)² over the errors h is 101, not 100. With `order=2`, the model propagates this shift too:

```python
m = ec.Model(order=2)
side = m.input(10.0, std=1.0, bias=0.0, name="side")
area = side ** 2
print(area.value, area.std, area.bias)   # 100.0 20.0 1.0
```

The bias is the mean of f(x + h) − f(x), at the nominal value x: if x is the true value, and the results are computed from
measurements x + h, their mean is too large by this bias; to correct such a
result, subtract the bias ({doc}`getting-started`). It goes as the variance: it is small against the standard deviation when
the errors are small, but averaging many results reduces the standard deviation and not the bias. An input can have a bias of its own (`bias=0.01`); one that is not declared is taken as 0,
and the summary says so:

```python
g = ec.log(m.input(2.0, std=0.2, name="r"))
print(g.summary().assumed_zero_bias)     # ('r',)
```

See {doc}`concepts` for the rules, and {doc}`comparison` to set the results against a Monte Carlo simulation.
The simulation draws normal errors unless you say otherwise. The first-order standard deviation and the bias depend only
on the standard deviations and the correlations of the inputs; the variance beyond the first order also depends on the
shape of their distributions, as the example with a rectangular tilt in {doc}`examples-metrology` shows.

## What differs

- **The model.** Quantities of two models do not combine ({class}`~errorcalculus.ModelMismatchError`). Make one model per
  problem; a name can be used once in a model (in a notebook, create the model in the cell that declares the inputs).
- **Refusals.** `ec.sqrt(x)` at 0 with an error raises {class}`~errorcalculus.NonDifferentiableError`: the first-order rule
  does not apply there. `uncertainties` returns nan for the standard deviation.
- **Comparisons.** `x < y` compares the values; at a tie between two errors that differ, a
  {class}`~errorcalculus.TieWarning` says that the branch chosen may not carry the error of the result.
  `x == y` is true only if x − y is exactly 0, without error and without bias, and gives no warning: two independent
  inputs 2.0 ± 0.1 are not equal, as in `uncertainties`. But a quantity is not hashable: it cannot be a key of a dictionary
  or an element of a set.
- **NumPy functions.** An array of quantities `a` refuses some of them, such as `np.average`, `np.prod`, `np.median` and
  `np.where`, and the assignment `a[0] = x`. They work on `o = np.array(a.tolist())`, an array of objects like those of
  `unumpy`. There `np.exp`, `np.std`, `np.percentile` and `np.linalg` fail: `ec.array(o)` brings it back.
- **Printing.** `print(f)` keeps two digits of the standard deviation (`uncertainties`: one or two, the code `u` here), and `repr(f)` every
  digit. The format codes `.3f`, `.3e`, `.2u`, `u` and `S` round as in
  `uncertainties`, with " ± " for `+/-`, and the bias follows in brackets. It is the mean of the error, in the unit of the
  value; one too small for the decimals of the standard deviation keeps one digit, so that only a zero bias is written 0.

```python
m = ec.Model(order=2)
f = m.input(2.0, std=0.1, bias=0.01) * ec.exp(m.input(3.0, std=0.2, bias=0.0) / 10)
print(f"{f:.3f}")                        # 2.700 ± 0.145 [bias 0.014]
print(f"{f:.3e}")                        # (2.700 ± 0.145)e+00 [bias 0.014e+00]
print(f"{f:S}")                          # 2.70(15) [bias 0.01]
print(f"{f:.1uS}")                       # 2.7(1) [bias 0.01]
print(f"{f.value:12.3f} ± {f.std:8.3f} {f.bias:+10.3f}")   # 2.700 ± 0.145 +0.014
```

  A width applies to the whole text, not to each number: the last line is the way to make columns. A standard deviation
  that is rounded to zero is written `0.` or `0.000`, and `0` only if it is zero. The last digit can differ at a tie, because
  the number itself is rounded, not its quotient by a power of ten: 285 ± 9.8 with `.1uS` gives `2.8(1)e+02` here, and
  `2.9(1)e+02` there.

- **LaTeX.** The code `L`, at the end, writes the same digits for LaTeX, as in `uncertainties`. The text goes in math mode, between two
  `$`: `f"$f = {f:SL}$"`. It needs no package. The bias follows in brackets here too. An interval takes the code as well.

```python
print(f"{f:.3fL}")                       # 2.700 \pm 0.145\ [\mathrm{bias}\ 0.014]
print(f"$f = {f:SL}$")                   # $f = 2.70(15)\ [\mathrm{bias}\ 0.01]$
print(f"{1e-6 * f:.2uSL}")               # 2.70(15) \times 10^{-6}\ [\mathrm{bias}\ 0.01 \times 10^{-6}]
print(f"{f.interval(0.95):.2uL}")        # 2.70 \pm 0.28\ [\mathrm{bias}\ 0.01]\ (95\,\%,\ k = 1.96,\ \mathrm{df} = \infty)
```

- **Reading.** `m.input` reads the forms that it writes: `1.23(4)`, `1.23 ± 0.04`, `1.23+/-0.04`, and `1.23(4)e-5` or
  `(1.23 ± 0.04)e-5` for a power of ten common to both. The digits may be in groups of three, as in the tables of CODATA.
  The number in parentheses, or after ±, is taken as one standard deviation: divide it first if the source gives two
  standard deviations, or a tolerance. A bias in brackets is read too, by a model of order 2 (at order 1, `[bias 0]` only).
  These texts are refused:
  - `1.23` alone (`uncertainties` takes one unit of the last digit, 0.01);
  - an exponent on one of the two numbers only: `1.23 ± 0.04e-5`, or `1.23 ± 4e-05` as `print` could write it until 0.8;
  - a standard deviation written `0.00` or `0`, which may have been rounded to zero: for an exact constant, write
    `m.input(1234.0, std=0)`;
  - `1.23(4.5)`, where 4.5 may be the number itself or a number of units of the last digit;
  - a comma, of the decimals or of the thousands;
  - and what is not one value and one standard deviation in the same unit: a unit, a percentage, `×10⁻⁵`, LaTeX, two
    uncertainties, an asymmetric one.

```python
m = ec.Model(order=2)
g = m.input("9.81(2)", bias=0.0, name="g")
t = m.input("1.50(1)e-1 [bias 0.02e-1]", name="t")
print(g.value, g.std, t.value, t.std, t.bias)   # 9.81 0.02 0.15 0.001 0.002
depth = g * t ** 2 / 2
print(f"{depth:.2uS}")                          # 0.1104(15) [bias 0.0029]
print(m.input(f"{depth:.2uS}").std)             # 0.0015
print(m.input("6.674 30(15)e-11"))              # (6.67430 ± 0.00015)e-11 [bias 0]
m.input("1.23 ± 0.04e-5")                       # InputError: cannot read '1.23 ± 0.04e-5': is the power of ten that ...
m.input("1234 ± 0")                             # InputError: cannot read '1234 ± 0': the standard deviation is zero, or ...
readings = ec.array([m.input(s) for s in ["1.23(4)", "1.31(5)", "1.27(4)"]])
print(readings.std)                             # [0.04 0.05 0.04]
```

  What is written has lost digits, its degrees of freedom, and its link with the inputs: `m.input(f"{depth:.2uS}")`
  is a new, independent input. A bias that was only assumed to be zero is written `[bias 0]` too, and is then read as declared. To store a result as text, use
  `f"{q:S}"`.

## What is missing

The format codes `P`, `p`, `g`, `%`, `+`, `,` and the padding with zeros are refused ({class}`~errorcalculus.InputError`), and a code applies to one quantity,
not to an array: write `[f"{q:S}" for q in a]`.

Some functions of `umath` have no equivalent of their own, among them `gamma`, `lgamma`, `degrees`, `radians`, `fmod`, `floor`,
`ceil`; nor has `unumpy.ulinalg.pinv`. {func}`~errorcalculus.wrap` takes a smooth function of numbers, such as
`math.lgamma`; for degrees, multiply by `math.pi / 180`.

A quantity can be the magnitude of a `pint` quantity: `(d * ureg.m / (t * ureg.s)).to("km/h")` propagates the errors of `d`
and `t`.
