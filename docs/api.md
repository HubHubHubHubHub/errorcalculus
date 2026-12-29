# API reference

The names of the first sections are exported at the root of the package (`import errorcalculus as ec`). Those of
`errorcalculus.linalg`, `limits`, `packets`, `structures`, `calibration`, `symbolic` and `applications`, and the functions `sigma_points`,
`monte_carlo` and `taylor2_variance` and the class `SimulatedInterval` of `errorcalculus.compare`, stay in their module.

## Names that are kept

A program written today must not break without a word. **The rule.** If a name of this list, a public method or property of its classes, a public function of its two modules,
or the name of one of their arguments, is changed or removed, the former one works for at least one minor version more (0.10 for a change made in 0.9), with a `DeprecationWarning` that says what to write. The
[changelog](changelog) announces it, and says when it will go. A result that was wrong is corrected at once, and the changelog says so.

**The names.** `Model`, `Quantity`, `QuantityArray`, `ErrorSummary`, `CoverageInterval`, `Budget`, `BudgetLine`, `BiasOperator`, `Comparison`,
`MethodResult`, `ComplexMethodResult`, `ComplexQuantity`, `ComplexQuantityArray`, `ComplexErrorSummary`, `rectangular`,
`triangular`, `u_shaped`, `student`, `gamma`, `gamma_via_bias`, `covariance_matrix`, `correlation_matrix`, `contributions`,
`budget`, `sensitivities`, `array`, `complex_quantity`, `hermitian_gamma`, `pseudo_gamma`, `hermitian_covariance`,
`pseudo_covariance`, `abs2`, `angle`, `exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `asin`,
`acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `hypot`, `erf`, `erfc`, `wrap`, `check_derivatives`,
`DerivativeCheck`, `from_derivatives`, `error_directions`, `compare_methods`, `ErrorCalculusError`, `ModelError`,
`ModelMismatchError`, `DuplicateNameError`, `NotAnInputError`, `OrderError`, `FirstOrderError`, `InputError`, `CovarianceError`,
`MissingBiasError`, `DomainError`, `NonDifferentiableError`, `NonFiniteError`, `UncertifiedError`, `UnsupportedOperationError`,
`NotTrackedError`, `NumericalDerivativeError`, `SuppliedDerivativeError`, `TransportError`, `ComparisonError`,
`UnsupportedDistributionError`, `NumericalDerivativeWarning`, `SuppliedDerivativeWarning`, `TieWarning`,
`DegenerateFirstOrderWarning`, `IntervalWarning`, `linalg`, `compare`.

**Not covered.** The modules `limits`, `structures`, `symbolic`, `packets`, `calibration` and `applications`, whose interface may still change in any minor
version, and their exceptions and warnings, exported at the root: `GermError`, `LimitWarning`, `StructureError`, `BoundaryError`, `StructureWarning`,
`SymbolicTraceError`, `PacketWarning`, `CalibrationWarning`; the text printed by a result, and that of the messages.

## Models and quantities

```{eval-rst}
.. autoclass:: errorcalculus.Model

.. autoclass:: errorcalculus.Quantity

.. autoclass:: errorcalculus.QuantityArray

.. autoclass:: errorcalculus.ErrorSummary
   :no-members:

.. autoclass:: errorcalculus.CoverageInterval
   :no-members:

.. autoclass:: errorcalculus.Budget
   :no-members:

.. autoclass:: errorcalculus.BudgetLine
   :no-members:

.. autofunction:: errorcalculus.array
```

## Distributions of an input

```{eval-rst}
.. autofunction:: errorcalculus.rectangular
.. autofunction:: errorcalculus.triangular
.. autofunction:: errorcalculus.u_shaped
.. autofunction:: errorcalculus.student
```

## Variances, covariances and budget

```{eval-rst}
.. autofunction:: errorcalculus.gamma
.. autofunction:: errorcalculus.gamma_via_bias
.. autofunction:: errorcalculus.covariance_matrix
.. autofunction:: errorcalculus.correlation_matrix
.. autofunction:: errorcalculus.contributions
.. autofunction:: errorcalculus.budget
```

## Complex quantities

A complex quantity F = U + iV is a pair of real quantities of the same model, which may share their sources; Γ is
extended by complex bilinearity and A by complex linearity. Its readings are the hermitian variance
G = Γ(F, F̄) = Γ[U] + Γ[V], the pseudo-variance P = Γ(F, F) = Γ[U] − Γ[V] + 2i Γ[U, V] (|P| ≤ G), the bias
A[F] = A[U] + i A[V], and the covariance of the errors of (U, V), ½ [[G + Re P, Im P], [Im P, G − Re P]].

**Arithmetic.** `+`, `-`, `*`, `/`, `-F`, `+F`, integer powers `F ** k` (an exponent of integer value: `2`, `2.0`,
`2+0j`, NumPy integers), `F.conjugate()` (and `np.conj`), `abs(F)` (a real quantity, `hypot(U, V)`) and `abs2(F)`
(a real quantity, U² + V², smooth also at 0) between complex quantities, real quantities, real numbers and complex
numbers (`x + 1j * y` builds a complex quantity). Each part of a result is computed by the real engine, so Γ and A
are those of the real map x ↦ (U, V). A real operand is not turned into a complex number with a zero imaginary part
(the rule of C99, Annex G): `x * F = xU + i xV`, `F + r = (U + r) + iV`, `r - F = (r - U) - iV`. A product of two
complex operands follows the order of Python's complex product. The value of a quotient by a complex number or
quantity is computed by the robust division of [Baudin and Smith 2012](references.md), which scales both operands by powers of two;
its sharp and bias come from the real engine on both operands scaled by one power of two, which brings the divisor
near 1 (a divisor of constant imaginary part 0 divides part by part, as the real engine). A negative power
`F ** -k` is `(1/F) ** k` (value, sharp and bias); a base of constant imaginary part 0 gives the real power, with a
constant zero imaginary part of the sign of the limit (x ± i0)^k, that is of k·x^(k−1)·(±0). An integer exponent
that the floats do not hold exactly (`2**53 + 1`, `np.int64(2**62 + 1)`, `Fraction(2**64 + 1)`; `2**60` is held)
is refused by name (`UnsupportedOperationError`), alone, in a sequence or in an array: read as a float, it would lose
its parity. On the negative real axis with constant imaginary part zero, the real engine also requires
`2 - 2**53 <= k <= 2**53`, even for exactly held integers such as `2**60`. As in
the real engine, a term of a sharp or of a bias that falls below the smallest float in an intermediate result (a
partial product, 1/H on the scaled divisor, the square of a small sharp in a curvature term) is lost, even where
the final term would be in the range: this happens for parts or sources whose magnitudes differ by several
hundred powers of two (from about 2^540 for a curvature term). A division by a nominal value 0 raises `DomainError`;
`F ** 0` is the constant 1 (also at 0); a negative power of a nominal value 0 raises `DomainError`. Not in this
version, refused by name: the elementary functions other than those below, and the certified mode
(`UncertifiedError`, also for `x * 1j` with `x` of a certified model).

**Functions.** `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh` (and the corresponding NumPy
ufuncs) of a complex quantity: each part is computed by the real engine's rule of two arguments from φ, φ′ and φ″ at
the nominal value, so that G′ = |φ′|² G, P′ = φ′² P and A′ = φ′ A + ½ φ″ P at a regular point. The value and the
derivatives come from a formula fixed for each function: `log` takes ½ log1p(u² + v² − 1) near the unit circle (the
increment exact, rounded once) and the logarithm of a scaled modulus elsewhere; `sqrt` computes its larger component
first; `exp` stays finite beyond e^709 where the result is finite; `tanh` and `tan` use sech² = 4w/(1 + w)²,
w = e^(−2sz) and s the sign of Re z, for large arguments, and refuse a pole (`DomainError`) when the nominal value lies within one ulp of
it. On the real axis (an imaginary part that is a constant 0, a number or a constant quantity), the real part is the
real engine's function of U, and the imaginary part a constant zero of the sign of the limit φ(u ± i0); the one
exception is a pole of `tan`: a real part within one ulp of (k + ½)π is refused also on the real axis, where the
real `tan` computes (at the float of π/2, and at its neighbour on the other side of the pole). As in the real engine,
a derivative φ′, or at order 2 φ″, beyond the largest float raises `NonFiniteError`, even where the final reading
would be in the range (sqrt near 1e-208 at order 2, where φ″ ≈ z^(−3/2) overflows). The bias is ½ Re(φ″P) and
½ Im(φ″P) for the two parts (plus φ′A), the curvature term within 2^-44 of its exact value from φ″ and the sharps
(in floats where a bound of the error proves it, exactly otherwise), so that it is refused only where it is itself
beyond the floats, and a difference Γ[U] − Γ[V] or a term Γ[U, V] far below the other terms is kept; it may differ in
the last bits from ½ Re(φ″·`pseudo_gamma`), whose products are rounded. The terms of `bias_breakdown` are computed source by source in the same way. Γ[U] and Γ[V] themselves may then exceed the floats while the bias does not.
`angle(F)` is atan2(V, U) of the real engine, a real quantity in [−π, π], with the endpoints selected by the sign of
the imaginary zero. Powers that are not integers are
exp(· log ·): `F ** c` (c a constant, real or complex), `F ** H` (H a real or complex quantity, with its term in
dH·log F even where H has an integer value), `c ** H` (a number to a quantity, one of them complex; log c is the
principal logarithm).

**Cuts and singular points** of `log`, `sqrt`, `angle` and the non-integer powers (the negative real axis, and 0).
The quantity carries no record of its history: whether its imaginary part is a constant is read from the part itself
(a number, or a quantity that depends on no source). On the cut, an imaginary part that is a constant gives the side
fixed by the sign of its zero (`log(u − 0j)` has the imaginary part −π), with the derivative along the cut; one that
carries an error raises `NonDifferentiableError`; one with an empty sharp and a bias raises `NonFiniteError`; one
with an empty sharp and no bias that is not a constant (`x**3` at 0) raises `NonDifferentiableError`. At 0: `log(0)`,
`angle(0)` and `0 ** c` (c not an integer) raise `DomainError`, `sqrt(0)` is 0; a complex quantity of nominal value
0 that carries an error, or depends on a source, raises `DomainError` in `log`, `sqrt`, `angle` and the non-integer
powers (`abs` follows the real `hypot`; `abs2` is smooth). No warning is given near a cut: the computation off the
cut is exact locally, even where a perturbation at a finite gauge crosses the cut.

**Equality.** `F == H` compares the propagated data of each part (value, sharp, bias) case by case, without
subtraction, with complex quantities, real quantities and real or complex numbers, in both directions; two models are
never equal. Equal data do not mean a stable branch: `(x + 0j) ** 3 == 0` at x = 0 is true, while a function of it
that is not smooth at 0 sees the difference (the data are the jet of order 2 only); +0 and −0 are equal, but lead to
the two sides of a cut.

**Arrays.** A `ComplexQuantityArray` is a pair of real `QuantityArray` of the same shape (`.real`, `.imag`). It is
built by `array` from a (nested) sequence that holds a complex quantity or a complex number (the parts are separated
before any NumPy conversion; a real quantity or number has the imaginary part +0), by `complex_quantity` with an
array part (the two parts broadcast together), by `Model.complex_input_array` (independent complex inputs, one group
per element, every element checked before anything is registered), or by an operation between an array and something
complex (`np.array([1j, 2]) * x`). Its structure (`[]`, `reshape`, `T` and `transpose` without conjugation, `ravel`,
`len`, iteration, `tolist`, `np.stack`, `np.concatenate`), `sum`, `mean` and `cumsum` are those of its two parts (a
zero value of a part has the sign that the sum of the terms in order gives: −0 only when every term is −0). Its arithmetic,
powers, functions (`exp`, …, `abs`, `abs2`, `angle`, `conjugate`) and `==` are computed element by element by the
scalar calculus above, with broadcasting: every element of the result is the complex quantity that the same
computation gives on the elements alone, with the same refusals (cuts, poles, singular points), which raise for the
whole array. When every element is ordinary, the holomorphic functions (no element on the real axis, none at a pole
of `tan` or `tanh`) and `+`, `-`, `*` with arrays, quantities and finite floats or integers are computed on the whole
array, part by part, by the same rules, when the sources are few (at most 256) or the sharps dense: the values are
those of the elements alone, bit for bit, the sharps, biases and terms of `bias_breakdown` agree with them up to the
roundings (a sum over the sources in another order; an element where that sum may lose bits, by cancellation or below
the normal floats, takes the exact curvature term of the scalar calculus), the groups of an assumed zero bias and the
dependencies are the same (0·x is the constant 0); any other call goes element by element. The numbers of a sequence keep their kind (a real one is not promoted to a complex number, as in the
scalar calculus); two real elements give a real result, whose imaginary part is +0. `@` and `np.dot` (dimensions 1
and 2, as the real arrays, without conjugation) are four real matrix products, with their covariance and bias terms
(a zero value with the sign of the sum of the products in order). The readings are element by element, each that of
the element alone, bit for bit: `.values` (read-only complex128, assembled part by part), `.bias`,
`.hermitian_gamma`, `.pseudo_gamma`; the matrices of the flattened array (C order) `hermitian_cov()` and
`pseudo_cov()` come from one matrix product, with these readings on their diagonal; the full real covariance is
`covariance_matrix(np.concatenate([F.real.ravel(), F.imag.ravel()]))`. A complex array behaves as the real array at
the same entry point, except `==` and `!=`, which compare each element as the scalar `==` does (see *Equality*), and
a NumPy boolean given alone in a construction sequence (see *Numbers*). Real arrays also accept scalar real numbers
that NumPy keeps as objects, and compare mixed quantity sequences element by element. A
NumPy array in a sequence is read as NumPy reads it, without its subclass: the rows of a `np.matrix`. A masked array
with a masked element is refused (`InputError`) here, in a declaration, as an operand of an operation, in `linalg`, in
the covariance matrices and in what the functions given to `wrap` return. Not detected: a masked index
(`a[v > 0.5]` takes the masked elements too, as NumPy does), `==` and `!=` of a quantity with `np.ma.masked` or with a
masked array of objects, and `np.ma.masked` alone in `gamma` or `contributions`, or returned to `sensitivities`, read as
an exact number.
*0-d arrays*: an operation on a 0-d array (the operators, the NumPy functions, `abs`, and an operation of a 0-d real
array with something complex, `q0 * 1j`) gives a 0-d array, whose element is the scalar
result; a reduction (`sum`, `mean`, and `@` or `np.dot` of two 1-d arrays), an index that selects one element (`A[()]`,
`A[0]` of a 1-d array, `reshape(())`) and `tolist` give the element, a `ComplexQuantity`; `np.dot` with a 0-d operand
is the product `*`, a 0-d array for two 0-d operands, as for the real arrays; `==` and `!=` give a NumPy boolean; `abs2`
and `angle` give the element of a 0-d array, real or complex. *Numbers*: True and False are the numbers 1 and 0
wherever the real arrays take them (the operands, `array`, `complex_quantity` with an array part,
`complex_input_array`), and refused where the real constructors refuse them (`complex_input` and `complex_quantity` of
two scalars, as `Model.input`; a NumPy boolean alone in a complex `array`, the booleans of a boolean array being numbers
there; a real `array([a, np.True_])` accepts it as 1);
an integer beyond the range of the floats is refused by name, `UnsupportedOperationError` as an operand (a sequence
that holds quantities included, a list given to `angle`, or a list containing a quantity given to `abs2`) and `InputError` in a constructor (with the
name of the argument; a list given to `exp` and the other elementary functions, or to `hermitian_gamma` and
`pseudo_gamma` with one argument, is converted by `array`), and is equal to nothing; another real number of Python
(an integer beyond int64, a `Fraction`) is an operand as its float, alone as in a sequence, and so is the argument
of `angle` and `abs2` (a number, or a list of numbers given to `angle`; a `Decimal` is refused by name), except an
integer exponent that the floats do not hold exactly, a `Fraction` of integer value included (see *Arithmetic*).
A nonintegral `Fraction` exponent is read as its float, including when it rounds to an integer.
`abs2` refuses purely numerical lists with `InputError`. *Equality*: `==` with a
sequence compares element by element, each element as the scalar `==` compares it, so that an element that the
calculus does not take (`None`, a string, a number that is not finite, a quantity of another model) gives False
(`ca == [F, None]`, `ca == [F, nan]`); an array of strings gives False for every element; a ragged sequence, or a
shape that does not broadcast, raises `InputError`. Refused by name: `gamma`, `std`, `sharp`,
`cov()`, the order comparisons, `bool`, the conversions, `np.asarray`, `np.linalg` and `errorcalculus.linalg`, the
arguments `out`, `where` and `dtype` of a ufunc, and the methods `reduce` and `accumulate`. The element-by-element
computation costs one scalar computation per element (tens of microseconds); the vectorised path, with a few shared
sources, a few microseconds per element for a function (its value and derivatives are computed element by element),
less for `+`, `-`, `*`.

```{eval-rst}
.. autoclass:: errorcalculus.ComplexQuantity
   :members: summary, conjugate, real_cov

.. autoclass:: errorcalculus.ComplexQuantityArray
   :members: hermitian_cov, pseudo_cov, summary, conjugate, sum, mean, cumsum, reshape, transpose, ravel, tolist

.. autoclass:: errorcalculus.ComplexErrorSummary
   :no-members:

.. autofunction:: errorcalculus.complex_quantity
.. autofunction:: errorcalculus.hermitian_gamma
.. autofunction:: errorcalculus.pseudo_gamma
.. autofunction:: errorcalculus.hermitian_covariance
.. autofunction:: errorcalculus.pseudo_covariance
.. autofunction:: errorcalculus.abs2
.. autofunction:: errorcalculus.angle
```

## Elementary functions

`exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`,
`sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `hypot`, `erf`, `erfc`. Each accepts a number, a NumPy array, a
`Quantity` or a `QuantityArray`; on numbers and arrays it returns the ordinary NumPy result. The corresponding NumPy
ufuncs (`np.exp`, …, `np.arctan2`, `np.hypot`, and the arithmetic ufuncs) are routed to the same rules.

```{eval-rst}
.. autofunction:: errorcalculus.exp
.. autofunction:: errorcalculus.atan2
.. autofunction:: errorcalculus.hypot
```

**Powers.** `x ** p`, `pow(x, p)` and `np.power(x, p)` follow the same rules, wherever the exponent is accepted: a
`Decimal` is not a real number for Python, so that `x ** Decimal(…)` and `pow(x, Decimal(…))` on a `Quantity` raise
the `TypeError` of Python, except ordinary `sNaN` operands (`DomainError` without decimal signals, outside `==`/`!=`),
while `np.power`, a `QuantityArray` base and the elements of a list, a tuple or an array
read it. The check reads numbers, ordinary lists, tuples and deques, NumPy arrays and subclasses, and the elements
of a `range` of modulus above 2^53 without listing it; `array.array` objects (including subclasses with
protocols) are read through `memoryview`, never their iterator, and buffers are checked only for simple struct
integer formats, with optional byte order, matching `itemsize` and at least 8 bytes.
For `list`, `tuple` and `deque` subclasses, `__array_struct__`, `__array_interface__` and `__array__` are inspected
statically on the instance and type, without evaluating descriptors; an object whose array protocol or attribute
lookup is customised is converted to floats without the check.
A declared protocol counts even if it would raise `AttributeError`; overridden `__iter__`, `__len__` or
`__getitem__`, other objects, non-numeric dtypes (except object arrays) and other buffer formats bypass the check,
so an integer beyond 2^53 can then be rounded without a message. The refusals come in this order:

1. an integer that the floats do not hold exactly (`2**53 + 1`, `Fraction(2**64 + 1)`, `np.uint64(2**64 - 1)`, an
   element `Decimal(2**53 + 1)`) raises `UnsupportedOperationError`, whatever the base: its float would lose its
   parity (`0 ** -(2**53 + 1)` raises it). `2**60` and `2**53` are held exactly, and pass it;
2. an exponent that cannot be converted to a float (a complex number, a number beyond the floats) raises
   `UnsupportedOperationError`;
3. a non-finite exponent raises `DomainError`;
4. exponents whose shape cannot be broadcast with the base raise `InputError`;
5. the refusals of the domain (`0 ** p` with p < 0, a negative base with an exponent that is not an integer:
   `DomainError`) and of the points where x ** p is not differentiable (`NonDifferentiableError`);
6. where x < 0, an exponent that is not an integer but whose float is one raises `DomainError`, as any exponent that
   is not an integer does. This is any `Fraction`, `Decimal` or NumPy float of extended precision that is not an
   integer and whose float is an integer: |p| ≥ 2^52 (`Fraction(2**53 + 1, 2)`), a tiny p read as 0.0
   (`Fraction(1, 10**400)`), or a p within half an ulp of an integer (`Fraction(10**17 + 1, 10**17)`, read as 1.0);
7. where x < 0 (−0.0 is not), an integer exponent outside [2 − 2^53, 2^53] raises `UnsupportedOperationError`:
   p − 1 and p − 2 are not all floats there, and the derivatives would take the wrong sign;
8. last, the computation: a value that overflows raises `NonFiniteError`. Steps 6 and 7 come before it:
   `(-2) ** Fraction(2**53 + 1, 2)` raises the `DomainError` of step 6, and `(-2) ** 2.0**64` the refusal of step 7.

In a certified model, an exponent is read exactly, and one that is not held exactly raises `UncertifiedError`.

Outside certified mode, where x^(p−1) or x^(p−2) underflows to 0 although the derivative that contains it does not
(x = 1 − 2^−53 and p = 750·2^53, for example), scalar quantities and real arrays compute this derivative by splitting
the power and combining binary exponents. Where the intermediate power is subnormal and not 0, a derivative can be
inaccurate.

**Numbers beyond the floats.** An operand that cannot be converted to a float (`10**400`) raises
`UnsupportedOperationError` when converted to a float (comparisons retaining objects keep exact ordering);
a value, standard deviation, variance or bias given to a model raises `InputError`
(`CovarianceError` for a covariance or correlation matrix), as a non-finite one does. `==` gives False and `!=` gives
True. Operands whose shapes cannot be broadcast together raise `InputError`.

**Stacking.** `np.stack` accepts an axis from −(n + 1) to n, and `np.concatenate` one from −n to n − 1, for arrays of
dimension n. Another axis, or an axis that is not an integer, raises `InputError`. A boolean axis is taken as the
installed NumPy takes it: `np.stack` accepts a Python `bool`, and a NumPy boolean scalar (`np.True_`) before NumPy
2.3 only; it refuses a 0-d boolean array; `np.concatenate` refuses every boolean. Arrays whose shapes do not combine
raise `InputError`.

**Other axes.** `sum`, `mean`, `max` and `min` accept `None`, an integer axis or a tuple of distinct integer axes, and
`cumsum` accepts `None` (the flattened array) or an integer axis; boolean axes, duplicate axes and axes out of bounds
raise `InputError`. `mean`, `max` and `min` of no element raise `DomainError`; `max` and `min` of complex quantities are
refused. `np.size` accepts `None` or an integer axis in bounds.
`transpose` follows NumPy's permutations, with invalid axes reported as `InputError`.

**Overflow in a bias.** If an intermediate product or sum overflows in the curvature term of an operation on two real
quantities or arrays, the products are summed again on a common binary scale, and the term is kept when it is finite. A
derivative or a result that is not finite raises `NonFiniteError`.

## User functions

```{eval-rst}
.. autofunction:: errorcalculus.wrap
.. autofunction:: errorcalculus.check_derivatives

.. autoclass:: errorcalculus.DerivativeCheck
   :no-members:

.. autofunction:: errorcalculus.from_derivatives
.. autofunction:: errorcalculus.error_directions
.. autofunction:: errorcalculus.sensitivities
```

## Linear algebra

```{eval-rst}
.. automodule:: errorcalculus.linalg
   :members: solve, inv, det
```

## The bias operator

```{eval-rst}
.. autoclass:: errorcalculus.BiasOperator
```

## Comparing methods

```{eval-rst}
.. autofunction:: errorcalculus.compare_methods

.. autoclass:: errorcalculus.Comparison

.. autoclass:: errorcalculus.MethodResult
   :no-members:

   .. automethod:: interval

.. autoclass:: errorcalculus.compare.SimulatedInterval
   :no-members:

.. autoclass:: errorcalculus.ComplexMethodResult
   :no-members:

.. autofunction:: errorcalculus.compare.sigma_points
.. autofunction:: errorcalculus.compare.monte_carlo
.. autofunction:: errorcalculus.compare.taylor2_variance
```

## Limits (layer 2, provisional API)

**Provisional API, since 0.2.** Its indicators are estimates and numerical
diagnostics, not certified bounds. Until the API review announced for 1.0, a minor version may change exception types
for unsupported combinations, default values, the strings of `method`, which conditions are notes and which are
warnings, and the thresholds of `check_germ` and of the rejection of an extrapolation; the changelog will say so, with
a migration note. Germs are not picklable in this version, except those of `ErrorStructure.germ`. Numerical results are covered by the guarantees G25–G40;
names of functions and of result fields are not expected to change.

The names of `errorcalculus.limits` stay in that module (only its two exceptions are also at the root).

```{eval-rst}
.. automodule:: errorcalculus.limits
   :no-members:

.. autofunction:: errorcalculus.limits.emergence

.. autoclass:: errorcalculus.limits.Emergence
   :members: against, table, limit_stderrs

.. autoclass:: errorcalculus.limits.ScaleResult
   :no-members:

.. autoclass:: errorcalculus.limits.RandomFunction
   :no-members:

.. autofunction:: errorcalculus.limits.fit_order

.. autoclass:: errorcalculus.limits.OrderFit
   :no-members:

.. autoclass:: errorcalculus.limits.Germ
   :members: from_inputs, from_sampler, perturb, sample

.. autofunction:: errorcalculus.limits.additive
.. autofunction:: errorcalculus.limits.mehler

.. autofunction:: errorcalculus.limits.check_germ

.. autoclass:: errorcalculus.limits.GermReport
   :members: table

.. autoclass:: errorcalculus.limits.Law
   :members: normal, uniform, exponential, signs, sigma_points, discrete, from_sampler, from_density, nodes, sample

.. autofunction:: errorcalculus.limits.weak_limits

.. autoclass:: errorcalculus.limits.WeakLimits
   :members: at_scale, table

.. autoclass:: errorcalculus.limits.MehlerGauge
   :members: from_scale, from_tau, from_noise, tau, scale, one_minus_r, r, compose

.. autofunction:: errorcalculus.limits.finite_form

.. autoclass:: errorcalculus.limits.FiniteFormResult
   :no-members:

.. autofunction:: errorcalculus.limits.ou_semigroup
```

## The packet method (provisional API)

The names of `errorcalculus.packets` stay in that module (only its warning is also at the root). Examples: {doc}`packets`.

```{eval-rst}
.. automodule:: errorcalculus.packets
   :no-members:

.. autofunction:: errorcalculus.packets.packet
.. autofunction:: errorcalculus.packets.scan
.. autofunction:: errorcalculus.packets.from_pairs

.. autoclass:: errorcalculus.packets.Packet

.. autoclass:: errorcalculus.packets.Scan
   :members: odd_rate, even_rate, variance_rate, bias_rate, stderr
```

## Error structures (layer 3, provisional API)

`FormEvaluation.energy` refuses the same powers as the quantities (see *Powers* above), also for a power of an
intermediate expression. The internal checks of the ties and of the rounding do not make these refusals.

**A function with a corner.** At a point where a function f decides a branch at a tie, `gamma` and `local_bias` compare its
two sides, and refuse a corner. Write such an f with `max([…])` or `min([…])` of a list: this check does not follow the
maximum of an array, for which the value of one side is given, with a `TieWarning`.

**Provisional API, since 0.3.** This module covers dimension 1, products of structures of dimension 1
(their pointwise values, energy and bias by sections), images (diffeomorphisms onto a box, finitely many branches,
the affine image of a Gaussian structure), densities on a bounded box in dimension d ≥ 2 (conormal boundary term,
minimal or declared reflecting closure), the germs of the structures for layer 2, and diagnostics of closability (the
zeros of p·c in dimension 1, a declared form along a sequence). Its diagnostics are numerical checks, not proofs: a status "checked" means that a quadrature agrees with its own
counter-check within its tolerance; the counter-check is named in the status (the Gauss rule with half the nodes in
dimension 1, a composite rule with fewer nodes per panel in dimension d ≥ 2, the double exponential rule with half the
intervals for a normalisation). `drift(at=x)` gives the local coefficient a(x) at any point of the support, whether or
not the coordinates are in the domain of the generator; `bias(f, at=x)` checks that f is in the domain of the generator; `inputs` at order 2
and `bias_operator` need the coordinates in the domain, but not each function propagated afterwards: they give the
interior expression ℒf, as `local_bias` does, and do not certify that a formula propagated through them is in the domain. A density may vanish at points inside the support (Hamza's criterion asks only
p·c ≥ 0); the pointwise values there are those of the formulas, and `hamza_report` reads the local exponents. This
version has no `cov=` argument and no density on the whole of ℝ^d for d ≥ 2 (they need affine images with several
rows); a correlated structure is given by `from_density` on a box. Until the API review announced for 1.0, a minor version may change defaults, tolerances, the strings of
statuses and methods, and the exception raised for an unsupported combination; the changelog will say so.

The names of `errorcalculus.structures` stay in that module (only its exceptions are also at the root).

```{eval-rst}
.. automodule:: errorcalculus.structures
   :no-members:

.. autofunction:: errorcalculus.structures.ornstein_uhlenbeck
.. autofunction:: errorcalculus.structures.uniform
.. autofunction:: errorcalculus.structures.jacobi
.. autofunction:: errorcalculus.structures.multiplicative
.. autofunction:: errorcalculus.structures.lognormal
.. autofunction:: errorcalculus.structures.product

.. autoclass:: errorcalculus.structures.ErrorStructure
   :members: from_density, from_drift, dim, support, core, boundary, weights, assumptions, law, sample, density,
             log_density, diffusion, drift, flux, gamma, local_bias, bias, domain, energy, check_generator, check_drift,
             scaled, inputs, bias_operator, image, germ, points_function

.. autoclass:: errorcalculus.structures.OrnsteinUhlenbeck
   :members: semigroup

.. autoclass:: errorcalculus.structures.ProductStructure
   :members: factors, factor_names, bias, energy

.. autoclass:: errorcalculus.structures.ImageStructure
   :members: source, density, diffusion, drift, gamma, local_bias, bias, domain, energy, check_generator, law, sample

.. autoclass:: errorcalculus.structures.Assumption
   :no-members:

.. autoclass:: errorcalculus.structures.Integral
   :no-members:

.. autoclass:: errorcalculus.structures.DomainCheck
   :no-members:

.. autoclass:: errorcalculus.structures.GeneratorCheck
   :no-members:

.. autoclass:: errorcalculus.structures.DriftCheck
   :no-members:

.. autofunction:: errorcalculus.structures.hamza_report

.. autoclass:: errorcalculus.structures.HamzaReport
   :members: table

.. autoclass:: errorcalculus.structures.HamzaPoint
   :no-members:

.. autoclass:: errorcalculus.structures.HamzaSide
   :no-members:

.. autoclass:: errorcalculus.structures.Measure
   :members: atoms, density, law, dim

.. autoclass:: errorcalculus.structures.FormEvaluation
   :members: norm, energy, along, core, measure

.. autoclass:: errorcalculus.structures.WitnessTable
   :members: table

.. autodata:: errorcalculus.structures.STATUSES
   :no-value:
```

## The variance of a function from a few measurements (provisional API)

```{eval-rst}
.. automodule:: errorcalculus.calibration
   :no-members:

.. autoclass:: errorcalculus.calibration.Calibration
   :members: variance, options

.. autoclass:: errorcalculus.calibration.VarianceEstimate
   :no-members:

.. autoclass:: errorcalculus.calibration.Options
   :no-members:

.. autoclass:: errorcalculus.calibration.MethodOption
   :no-members:

.. autofunction:: errorcalculus.calibration.plan

.. autoclass:: errorcalculus.calibration.Plan
   :no-members:

.. autoclass:: errorcalculus.calibration.PlanRow
   :no-members:
```

## The formal layer (optional, provisional API)

**Provisional API (0.3); needs SymPy** (`pip install "errorcalculus[symbolic]"`). Importing `errorcalculus` imports
neither this module nor SymPy. Γ and the local generator are given as SymPy expressions, each with the conditions under
which it holds; nothing is simplified unless asked.

```{eval-rst}
.. automodule:: errorcalculus.symbolic
   :no-members:

.. autoclass:: errorcalculus.symbolic.LocalOperator
   :members: gamma, local_bias, by_group, coords, parameters, dim, diffusion, drift, domain

.. autoclass:: errorcalculus.symbolic.Formula
   :members: expr, conditions, symbols, evaluate, holds, simplify

.. autofunction:: errorcalculus.symbolic.expression
.. autofunction:: errorcalculus.symbolic.equal
.. autofunction:: errorcalculus.symbolic.structure_from_density
.. autofunction:: errorcalculus.symbolic.structure_from_drift

.. autoclass:: errorcalculus.symbolic.SymbolicStructure
   :members: density, support, boundary_flux, assumptions, to_numeric, image
```

## Applications: thermodynamic fluctuations

**Provisional API (0.5).** `from errorcalculus.applications import thermo`; importing `errorcalculus` does not import it.
Examples: {doc}`examples-thermodynamics`.

```{eval-rst}
.. automodule:: errorcalculus.applications.thermo
   :no-members:

.. autoclass:: errorcalculus.applications.thermo.EquationsOfState
.. autofunction:: errorcalculus.applications.thermo.ideal_gas
.. autofunction:: errorcalculus.applications.thermo.van_der_waals
.. autofunction:: errorcalculus.applications.thermo.fluctuation_table

.. autoclass:: errorcalculus.applications.thermo.FluctuationTable
   :members: covariance, std, correlation

.. autoexception:: errorcalculus.applications.thermo.StabilityError
.. autoexception:: errorcalculus.applications.thermo.InconsistentEquationsError
```

## Applications: the magnitude of an MRI signal

**Provisional API.** `from errorcalculus.applications import mri`; importing `errorcalculus` does not import it.
Examples: {doc}`examples-mri`.

```{eval-rst}
.. automodule:: errorcalculus.applications.mri
   :no-members:

.. autofunction:: errorcalculus.applications.mri.rice_mean
.. autofunction:: errorcalculus.applications.mri.rice_second_moment
.. autofunction:: errorcalculus.applications.mri.rice_variance
.. autofunction:: errorcalculus.applications.mri.signal_from_mean
.. autofunction:: errorcalculus.applications.mri.fitted_variance

.. autoclass:: errorcalculus.applications.mri.FittedVariance
   :members: ratio
```

## Exceptions and warnings

```{eval-rst}
.. automodule:: errorcalculus.errors
   :no-members:

.. autoexception:: errorcalculus.ErrorCalculusError
.. autoexception:: errorcalculus.ModelError
.. autoexception:: errorcalculus.ModelMismatchError
.. autoexception:: errorcalculus.DuplicateNameError
.. autoexception:: errorcalculus.NotAnInputError
.. autoexception:: errorcalculus.OrderError
.. autoexception:: errorcalculus.FirstOrderError
.. autoexception:: errorcalculus.InputError
.. autoexception:: errorcalculus.CovarianceError
.. autoexception:: errorcalculus.MissingBiasError
.. autoexception:: errorcalculus.DomainError
.. autoexception:: errorcalculus.NonDifferentiableError
.. autoexception:: errorcalculus.NonFiniteError
.. autoexception:: errorcalculus.UncertifiedError
.. autoexception:: errorcalculus.UnsupportedOperationError
.. autoexception:: errorcalculus.NotTrackedError
.. autoexception:: errorcalculus.NumericalDerivativeError
.. autoexception:: errorcalculus.SuppliedDerivativeError
.. autoexception:: errorcalculus.TransportError
.. autoexception:: errorcalculus.ComparisonError
.. autoexception:: errorcalculus.UnsupportedDistributionError
.. autoexception:: errorcalculus.GermError
.. autoexception:: errorcalculus.StructureError
.. autoexception:: errorcalculus.BoundaryError
.. autoexception:: errorcalculus.SymbolicTraceError

.. autoclass:: errorcalculus.NumericalDerivativeWarning
.. autoexception:: errorcalculus.SuppliedDerivativeWarning
.. autoclass:: errorcalculus.TieWarning
.. autoclass:: errorcalculus.DegenerateFirstOrderWarning

.. autoclass:: errorcalculus.IntervalWarning
.. autoclass:: errorcalculus.LimitWarning
.. autoclass:: errorcalculus.StructureWarning
.. autoclass:: errorcalculus.CalibrationWarning
.. autoclass:: errorcalculus.PacketWarning
```
