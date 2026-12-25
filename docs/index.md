# errorcalculus

errorcalculus gives the error of a result from the errors of the quantities it is computed from. Install it with
`python -m pip install errorcalculus` (Python 3.10 or later, NumPy). The computation is ordinary Python code:

```python
import errorcalculus as ec

m = ec.Model(order=2)
x = m.input(2.0, std=0.1, bias=0.0, name="x")
y = m.input(3.0, std=0.2, bias=0.0, name="y")
f = x * ec.exp(y / 10)
print(f"{f:.4f}")                   # 2.6997 ± 0.1454 [bias 0.0005]
```

The number after ± is one standard deviation, computed to the first order, with the correlations between the errors.
The *bias* is the mean of the error of the result. A curved function creates one, even if the errors of the inputs have
mean 0, as here. With `order=1`, only the standard deviations are computed.

## Where to start

| You have | Read |
|---|---|
| a series of measurements | [Repeated measurements](getting-started.md#repeated-measurements) |
| a few measurements, and a function that is not linear at the scale of their errors | {doc}`calibration` |
| the parameters of a fit | {doc}`from-a-fit` |
| a fit to data that already carry errors, on x too | [Data that already carry an error](from-a-fit.md#data-that-already-carry-an-error) |
| a fit to a series in time | {doc}`from-a-fit`, then {doc}`examples-carbon-dioxide` |
| readings from a lab session: a line, a decay, a peak, a calibration | {doc}`lab-work` |
| a formula, and an uncertainty budget to write | {doc}`getting-started`, then {doc}`examples-metrology` |
| a code in Python that computes, and small errors | [Your own functions](getting-started.md#your-own-functions), then {doc}`examples-differential-equation` |
| a solver that runs outside Python, or has its own derivatives | {doc}`external-solver` |
| a script written for `uncertainties` | {doc}`coming-from-uncertainties` |
| amplitudes, impedances, complex numbers | {doc}`complex-quantities` |
| the magnitude of a noisy complex signal, as in MRI | {doc}`examples-mri` |
| a bias, and a doubt about its sign | [What the bias means](getting-started.md#what-the-bias-means-and-how-to-correct-by-it) |
| a result, to check by a simulation | {doc}`comparison` |
| an error too large for the first order, or a code with jumps or kinks | {doc}`packets`, then {doc}`bouleau-papers` |
| measurements or a code, and a doubt about the tool | {doc}`examples-published` |
| another package, to compare | [Other libraries](comparison.md#other-libraries) |

## The calculus

The rules are those of the error calculus of N. Bouleau ([Bouleau 2003](references.md)). Γ[X, Y] is the covariance of the
errors of X and Y, Γ[X] = Γ[X, X] the *error variance* of X, the square of its standard deviation, and A[X] its bias. The
*sharp* X♯ is the list of the coefficients of the error of X on independent sources of error of variance 1; the sum of
their squares is Γ[X]. For a twice continuously differentiable function F of quantities x₁, …, xₙ, at their nominal
values:

$$
F^\sharp = \sum_i \partial_i F\, x_i^\sharp, \qquad
\Gamma[F] = \sum_{i,j} \partial_i F\, \partial_j F\, \Gamma[x_i, x_j], \qquad
A[F] = \sum_i \partial_i F\, A[x_i] + \tfrac12 \sum_{i,j} \partial_{ij} F\, \Gamma[x_i, x_j].
$$

The library has three layers. The first one propagates errors by these rules; the pages of the table need only this one.
The two others say where Γ and A come from:

- `errorcalculus.limits` starts from a model of the error itself, made smaller and smaller, and gives Γ and A as limits
  ({doc}`tutorial-limits`);
- `errorcalculus.structures` starts from the probability distribution of a quantity and from its Γ, and deduces the bias
  ({doc}`choosing-gamma-and-a`). The optional `errorcalculus.symbolic` does it with formulas.

```{note}
This is an alpha release. Names and signatures may still change in the 0.x series; every change is listed in the
{doc}`changelog`. The interfaces of `limits`, `packets`, `structures`, `calibration`, `symbolic` and `applications` are provisional.
```

```{toctree}
:maxdepth: 2
:caption: Use

getting-started
lab-work
coming-from-uncertainties
from-a-fit
calibration
external-solver
complex-quantities
```

```{toctree}
:maxdepth: 2
:caption: Worked examples

examples-metrology
examples-differential-equation
examples-carbon-dioxide
examples-thermodynamics
examples-mri
examples-published
```

```{toctree}
:maxdepth: 2
:caption: Understand and compare

concepts
comparison
notebook-day1
notebook-day2
notebook-day5
```

```{toctree}
:maxdepth: 2
:caption: Limits and error structures (layers 2 and 3)

tutorial-limits
packets
bouleau-papers
four-biases
choosing-gamma-and-a
three-biases
images-and-products
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
GUARANTEES
references
changelog
```
