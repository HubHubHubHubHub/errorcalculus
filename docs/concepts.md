# Concepts

## Error variance, bias, sharp

In Bouleau's error calculus a quantity X is known up to a small error ΔX. Its *error variance* (or quadratic error)
Γ[X] and its *bias* A[X] describe that error when it is made small, ε being its size (the *gauge*):

$$
\operatorname{var}[\Delta X \mid X] = \Gamma[X]\, \varepsilon^2, \qquad
\mathbb{E}[\Delta X \mid X] = A[X]\, \varepsilon^2
$$

([Bouleau 2003](references.md), chap. I § 2.1, p. 3). Γ[F] is the variance **of the error** committed on F, never the
variance of F itself; the documentation says "error variance" throughout.

Γ is a bilinear form: Γ[X, Y] is the covariance of the errors of X and Y. The library represents it through the
**sharp** X♯ of each quantity, a vector of coefficients on independent error sources of unit variance:
Γ[X, Y] = ⟨X♯, Y♯⟩. The sharp is a finite-dimensional realisation of Bouleau's sharp ([Bouleau 2003](references.md),
chap. V § 2, p. 78–80), and `q.sharp` gives it as a mapping from source names to coefficients.

For a C² function F the three objects propagate by the chain rule, at the nominal values:

$$
F(X)^\sharp = \sum_i \partial_i F\, X_i^\sharp, \qquad
A[F(X)] = \sum_i \partial_i F\, A[X_i] + \tfrac12 \sum_{i,j} \partial_{ij} F\, \Gamma[X_i, X_j].
$$

The second formula is why biases matter: a curved function creates a bias even from unbiased inputs.

## The order of the calculus

`Model(order=1)` propagates sharps only, hence error variances: this is the first-order calculus of Gauss, in which
errors have no systematic part. `Model(order=2)` propagates sharps and biases. The order is a mandatory argument, so
that every program states which calculus it uses. At order 1, a bias is **refused**
({class}`~errorcalculus.FirstOrderError`), not reported as zero: 0 would be a wrong value, and `None` would spread
silently through arithmetic. The value and the sharp are the same at both orders, bit for bit (guarantee G7).

At order 1, a result can have the standard deviation 0 although its inputs have errors. Either these errors cancel, as in
x − x, and the result has no error; or their effect starts beyond the first order, as in x² at 0. The first order does not tell
which: the text of `q.summary()` then says so, and {func}`~errorcalculus.compare_methods` shows the error.

The four cells of Bouleau's classification of error calculi (infinitesimal or finite errors, deterministic or
probabilistic; [Bouleau 2003](references.md), preface and chap. V § 1.2) correspond to the methods of
{doc}`comparison`.

## Inputs, sources and groups

- `m.input(value, std=..., bias=...)` declares an independent input: one **group** with one **source**.
- `m.input_array(values, std=..., bias=...)` declares n independent inputs at once.
- `m.correlated(values, cov=...)` (or `std=` and `corr=`) declares inputs that share one group; their sharps are the
  rows of a factor L of the covariance, C = L Lᵀ (Cholesky, or a spectral factorisation of the correlation matrix when
  C is singular or nearly so; the rank is then determined by the eigenvalues, never by the Cholesky pivots).

A singular covariance matrix is accepted: the inputs are then linked, and one of their combinations has no error. The
number of sources of the group is the rank of the matrix. Here three fractions have the sum 1:

```python
import numpy as np
import errorcalculus as ec

m = ec.Model(order=1)
cov = np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]]) * 1e-4
a, b, c = m.correlated([0.2, 0.3, 0.5], cov=cov, names=["a", "b", "c"])
print(len(m.groups["c0"]))                                 # 2
print(round((a + b + c).std, 12))                          # 0.0
```

A covariance matrix can also become singular by accident, when the variance of a combination is smaller than what the
rounding of the floats leaves of the entries, as for the intercept and the slope of a line fitted far from the origin. The matrix alone does not
tell the two cases apart, and no warning is given: if your inputs are not linked and the rank is below their number, a
variance has been lost. {meth}`Model.fitted <errorcalculus.Model.fitted>`, for the parameters of a fit, refuses such a
matrix. An eigenvalue that is negative beyond the rounding is always refused; the usual cause is a singular matrix copied
with a few digits.

Give then all its digits. If a table gives no more, declare the independent quantities, and compute the others by the
equation that links them. Let the table give for a, b and c = 1 − a − b the standard deviations 0.02, 0.03, 0.031, and the
correlations −0.3 (a, b), −0.359 (a, c), −0.783 (b, c); this matrix is refused, and two of the three are enough:

```python
m = ec.Model(order=1)
a, b = m.correlated([0.2, 0.3], std=[0.02, 0.03], corr=[[1, -0.3], [-0.3, 1]], names=["a", "b"])
c = 1 - a - b
print(round(c.std, 4), (a + b + c).std)                    # 0.0307 0.0
```

Do so even when the rounded matrix is accepted: with −0.782 in place of −0.783 it is taken without a message, and
a + b + c, which is 1 exactly, gets a small error.

The split of Γ by group (`contributions(q, by="group")`) does not depend on the factorisation; the split by source
does when a group has several sources.

## Biases assumed zero

At order 2, an input declared without `bias=` has a bias taken as zero, and its group is marked. Every result that
depends on a marked group lists it in `summary().assumed_zero_bias` and in its printed summary. The dependency is
structural: `x − x` still depends on the group of x. Declare `bias=0.0` to state that a bias is known to be zero, or
use `Model(order=2, require_bias=True)` to make declarations mandatory.

One exception: an input declared with `std=0` and no bias is an **exact constant**. It has no group, so nothing is
marked. A constant with an error of known value b, left uncorrected, is declared by `std=0, bias=b` (a group without
source); an error of unknown value, by its standard deviation, `std=u, bias=0.0`. `require_bias=True` refuses `std=0` without `bias=` like any other input.

## The scale

Inputs are declared in physical units at gauge 1: `std=σ` and `bias=b` mean Γ[X] = σ² and A[X] = b.
`q.summary(scale=s)` returns the variance s·Γ, the standard deviation √(s·Γ), the bias s·A and `mean_value`, equal to
value + s·A: the mean of the results when the values declared are the true ones. To correct a result computed from
measurements, subtract the bias instead
([What the bias means](getting-started.md#what-the-bias-means-and-how-to-correct-by-it)). The scale is s = ε², so that
variance and bias are of the same order in s.

```{warning}
There are two ways to declare inputs, and they must not be mixed.

- **Physical units, gauge 1.** `std` is the standard deviation of the actual error and `bias` its actual bias; the
  gauge is already inside them, and `q.gamma`, `q.bias` are the error variance and bias of the result at that size
  of error. This is enough for a single calculation at a fixed size of error.
- **Bouleau's convention.** Γ and A carry no gauge: Γ[X] = lim var[ΔX | X] / ε² describes the shape of the error,
  ε its size. Declare `std` = √Γ[X] and `bias` = A[X] without ε, and obtain the actual error with
  `q.summary(scale=ε**2)` or `compare_methods(..., scale=ε**2)`.

The numbers agree, because the rules are linear in (Γ, A): multiplying Γ and A of every input by ε² multiplies those of
every result by ε². But an input whose `std` already contains ε, read at `scale=ε**2`, is counted with ε⁴. Use
Bouleau's convention whenever the gauge matters to the question: behaviour as ε → 0, results compared across gauges,
or a sequence of models with more and more error sources. In the last case each source has its own size ε_n, the
weights (ε_n/ε)² belong to the error structure, and whether the limit exists (a finite error for the quantities of
interest) depends on them, typically on the convergence of a series of weights. Each truncation to finitely many
sources is computed exactly, but the numbers do not tell whether the limit exists: keep Γ normalised and the weights
explicit, and state the limit separately.
```

## Comparisons, conversions, branches

- `float(q)` and `int(q)` raise {class}`~errorcalculus.UnsupportedOperationError`: nothing drops an error in silence.
- `<`, `<=`, `>`, `>=` compare nominal values: a branch is chosen at the nominal value.
- `max` and `min` of an array give the element of largest or smallest nominal value, with its own error. When several
  elements have this value and their errors differ, the first one is given, with a
  {class}`~errorcalculus.TieWarning`. Close values give this warning too: see below.
- `q == r` is true when `q − r` is an exact zero (value 0, empty sharp, and zero bias at order 2); quantities are
  therefore not hashable.

### The largest of several close values

Near the nominal values, the maximum of an array is one of its elements, a function with no curvature: `max` gives this
element, with its error and its bias. The maximum bends only where two values cross. When the values differ by much more
than their errors, the errors do not reach a crossing and the result is right. When they differ by less, the errors
decide which value is the largest, and favour the values whose error is positive. Take ten values,
0.01 apart, each with an error of standard deviation 0.1:

```python
import numpy as np
import errorcalculus as ec

m = ec.Model(order=2)
t = m.input_array(20.0 + 0.01 * np.arange(10), std=0.1, bias=0.0, name="t")
hottest = t.max()                                          # TieWarning: max of close values
print(hottest)                                             # 20.09 ± 0.1 [bias 0.0]
result = ec.compare_methods(lambda v: np.max(v, axis=0), [t], methods=("calculus", "monte_carlo"), seed=1)
simulated = result.results["monte_carlo"]
print(round(simulated.bias, 2))                            # 0.12
print(round(simulated.variance ** 0.5, 2))                 # 0.06
```

The simulation answers this question: if the values declared are the true ones, what is the distribution of the largest
of ten readings? It is above the true maximum by 0.12 on average, with a standard deviation of 0.06. For two values
whose true difference d ≥ 0 is read with a Gaussian error of standard deviation θ, the largest is too large by
θ φ(d/θ) − d Φ(−d/θ) on average, with φ and Φ the density and the distribution function of the normal distribution:
0.4 θ at d = 0, 0.08 θ at d = θ, less than 0.01 θ from d = 2 θ (θ is the standard deviation of the error of the
difference: σ√2 for two independent readings of standard deviation σ).

`max` and `min` of an array give a {class}`~errorcalculus.TieWarning` when this number, for the value returned and one of the
others, exceeds a tenth of the standard deviation, with d < 2 θ. At order 2, d is the difference of the means, value + bias.
The result is unchanged. The warning does not say:

- that several values are too large together, when each one alone is below this limit;
- what the size of the error is: with standard deviations declared without ε ([The scale](#the-scale)), it can appear for nothing;
- that a value which is not among those examined, with a much larger error, can also be the largest, sometimes by many
  standard deviations. Examined are the 16 values nearest to the one returned; with an `axis`, the nearest one of each line,
  and 16 others for the whole array.

An error common to all the values, such as that of a calibration, is not in θ, but it is in the standard deviation of the
result. Where errors declared rectangular, triangular or U-shaped make more than a quarter of θ², the limit is d < θ. The function `max` of
Python, for two quantities or a list, and the test `x < y` warn at equal values only: write `ec.array([x, y]).max()`.

For a function that contains `max`, `min` or a
branch, a gap between the lines of the table of {func}`~errorcalculus.compare_methods`, `result.table()`, shows that the
result depends on the errors in this way.

The simulation does not correct the maximum of *measured* values. These already contain their errors, and their largest
value is already too large on average; a simulation around them adds the errors a second time. For readings of the ten
values above, the true maximum is within two standard deviations of `max` in 91 % of the cases, and within two standard
deviations of the simulated mean in 18 %. To estimate the maximum of a curve a measured at the points x, use several
readings:

- the mean `a[i:j].mean()` over a window that contains the maximum, chosen before the readings are seen. The curve must
  vary there by much less than the standard deviation of this mean, otherwise the result is too low: the mean of the ten
  values above is 0.045 below their maximum, for a standard deviation of 0.032;
- the top of a parabola fitted to the readings of such a window, with x counted from the middle of the window:
  `c[0] - c[1] ** 2 / (4 * c[2])`, where `c = np.linalg.pinv(np.vander(x, 3, increasing=True)) @ a`. Use it only if
  `c[2]` is negative by at least three of its standard deviations and if the position of the top,
  `-c[1] / (2 * c[2])`, lies in the window: this is almost never so on a plateau. The curve must also be close to a
  parabola over the window: the wider the window, the less this holds.

The position of the largest reading, `a.values.argmax()`, is a number without an error: the library does not give its
uncertainty, which is large when neighbouring values are close. The position of the top of the parabola has an error.

## Domains

Outside the domain of a function the library raises {class}`~errorcalculus.DomainError`. Where a function is defined
but not C² (`sqrt` at 0, `abs` at 0, `asin` at ±1, …) and the argument carries an error,
{class}`~errorcalculus.NonDifferentiableError` is raised; with an exact argument the result is exact. These domain
refusals are the same at both orders. An argument with an empty sharp that still depends on an error (`x**3` at 0; at
order 2, an input of `std=0` with a non-zero bias, a purely systematic error, and what is computed from it) is not a
constant: it is refused there by {class}`~errorcalculus.NonDifferentiableError` (guarantee G17).

A result or a reading (Γ, a covariance matrix, contributions, a summary) that overflows raises
{class}`~errorcalculus.NonFiniteError`. No nan or inf is returned in silence (guarantee G17), with one documented
exception: `correlation_matrix` returns nan on the row of a quantity without error, whose correlations are undefined.

## The certified mode

`Model(certified=True)` declares a model whose every result is certified operation by operation: each output (the
value, each coefficient of the sharp, the bias, each term of the bias breakdown) is the floating-point number nearest
to the exact value of the rule of the operation, its operands taken as exact (guarantee G41). The certified
operations are those for which this holds: the independent inputs (`input`, `input_array`); −x, x + y, x − y,
x ± c and c·x, for a number or an array of numbers c that are floating-point numbers exactly (a single rounding per
output, the same bits as in the default mode; an integer beyond 2^53, a fraction or an extended-precision float would
be rounded twice, and is refused, through the operators as through the NumPy functions; a number that is not finite
raises {class}`~errorcalculus.NonFiniteError`); the rational rules x·y, x/y, x/c, c/x and `x**k` for an integer k, `sum`,
`mean`, `cumsum`, `max`, `min`, `@` (`np.matmul`, `np.dot`), on quantities and on arrays, each output computed exactly on integers
(the rule of x/y, for instance, divides a polynomial in the operands by y², y³), then rounded once; the functions (`exp`, `log`, `sqrt`,
`sin`, `atan2`, `hypot`, `erf` and the others), `x**p` for a fractional p, `x**y` and `c**y` with an exponent that carries
an error; `wrap` given its gradient (and its Hessian at order 2), whose numbers are taken as exact; the structural
operations on arrays; and `linalg.solve`, `inv` and `det`, computed exactly from the integer form of the matrix and
rounded once.

For a function, each output is a combination, with exact rational coefficients, of a few real numbers attached to
the function at the point: e^x for `exp`, sin x and cos x for `sin` and `cos`, √(1 − x²) for the derivatives of
`asin`, x^y, x^y ln x and x^y ln² x for a power. These are bounded by integers, from series whose truncation and
rounding errors are bounded alongside the computation, and the precision grows until both bounds of the output round
to the same float. Exact cases (a perfect square, a rational power, log2 of a power of 2, x = 0) are computed exactly.
A factor such as e^y carries its own scale 2^k, so that an output far below the smallest float comes out at once as
a zero with the sign of the exact value.

A value that is exactly zero has the sign that IEEE 754 gives to the operation, as in the default mode: x·y and x/y
take the exclusive or of the signs, `(−0)**3` = −0, sqrt(−0) = −0, an odd function keeps the sign of ±0, and
atan2(±0, x > 0) = ±0; `x * 2.0` and `x * y` with y = 2 give the same zero. An exact zero of the sharp, of the bias
or of a result of `linalg` is +0: these are sums of several terms, with no single IEEE operation to follow (the
default mode keeps −0 in `solve([[1]], [−0])`). `sum`, `mean`, `cumsum` and `@` give +0 when the exact sum is zero, as IEEE 754
gives x + (−x) = +0; when the exact value is not zero but rounds to zero, the zero keeps its sign: the dot product of
(5e-324, 0) with (−0.5, 0) is −0. The default mode gives +0 there, since it rounds each term before summing.

The operations that are not certified raise {class}`~errorcalculus.UncertifiedError`, a subclass of
{class}`~errorcalculus.NonFiniteError`, rather than return a result of unknown accuracy: correlated inputs, complex
quantities, `from_derivatives`, `wrap` without its derivatives (numerical derivatives), a matrix whose exact computation would exceed the budget of the
mode, an output of `erf` or `erfc` whose bounds would not separate at 2^16 bits (none is known), and an output far
below 2^-(2^19) whose terms have opposite signs, whose sign is not decided (the bias of `tanh` at |x| beyond about
1.8·10^5, with an error).

The mode certifies each operation, not a composition: `solve` certified on a matrix computed by certified
additions is the nearest float to the exact solution of the system as formed. Its results do not depend on the
platform (processor, BLAS library), except the refusal of a matrix near the singularity threshold of
`linalg`, the same in both modes. Its readings (Γ, `std`, `contributions`, `summary`) are computed as in the
default mode.

## Models and processes

Quantities of two models never combine ({class}`~errorcalculus.ModelMismatchError`). A model and its quantities
pickle together; two separate loads give two distinct models, so results computed in other processes do not recombine
with the model of the parent process.

## The bias operator

{class}`~errorcalculus.BiasOperator` represents the bias as an operator on functions of m variables,

$$
(L\varphi)(w) = \sum_k b_k\, \partial_k \varphi + \tfrac12 \sum_{k,l} D_{kl}\, \partial_{kl} \varphi,
\qquad \Gamma(\varphi, \psi) = L(\varphi\psi) - \varphi L(\psi) - \psi L(\varphi),
$$

with a drift b and a diffusion D that may depend on the point. In the language of [Bouleau 2003](references.md)
(chap. II–III), L is the generator A of an error structure restricted to C² functions; the quadratic form
Γ[f] = A[f²] − 2 f A[f] is chap. II, eq. (13), p. 27. Its transport by a diffeomorphism u,
θ_u(L)φ = L(φ ∘ u) ∘ u⁻¹, is coherent: θ_{v∘u}(L) = θ_v(θ_u(L)) (guarantee G5).

## The engine

The propagation is a forward recursion of value, sharp and bias. It is the recursion of value, gradient and Laplacian
known as the *Forward Laplacian* ([Li et al. 2024](references.md)), applied here to error variances and biases. The
cost of an elementary operation grows linearly with the number of error
sources carried by its operands.
