# API reference

All names below are exported at the root of the package (`import errorcalculus as ec`), except those of
`errorcalculus.linalg` and the functions `sigma_points`, `monte_carlo` and `taylor2_variance` of
`errorcalculus.compare`.

## Models and quantities

```{eval-rst}
.. autoclass:: errorcalculus.Model

.. autoclass:: errorcalculus.Quantity

.. autoclass:: errorcalculus.QuantityArray

.. autoclass:: errorcalculus.ErrorSummary
   :no-members:

.. autofunction:: errorcalculus.array
```

## Readings

```{eval-rst}
.. autofunction:: errorcalculus.gamma
.. autofunction:: errorcalculus.gamma_via_bias
.. autofunction:: errorcalculus.covariance_matrix
.. autofunction:: errorcalculus.correlation_matrix
.. autofunction:: errorcalculus.contributions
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

## User functions

```{eval-rst}
.. autofunction:: errorcalculus.wrap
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

.. autofunction:: errorcalculus.compare.sigma_points
.. autofunction:: errorcalculus.compare.monte_carlo
.. autofunction:: errorcalculus.compare.taylor2_variance
```

## Limits (layer 2, in development)

The names of `errorcalculus.limits` stay in that module (only its two exceptions are also at the root).

```{eval-rst}
.. automodule:: errorcalculus.limits
   :no-members:

.. autofunction:: errorcalculus.limits.emergence

.. autoclass:: errorcalculus.limits.Emergence
   :members: against, table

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
   :members: normal, uniform, exponential, signs, sigma_points, discrete, from_sampler, nodes, sample

.. autofunction:: errorcalculus.limits.weak_limits

.. autoclass:: errorcalculus.limits.WeakLimits
   :members: at_scale, table

.. autoclass:: errorcalculus.limits.MehlerGauge
   :members: from_scale, from_tau, from_noise, tau, scale, one_minus_r, r, compose

.. autofunction:: errorcalculus.limits.finite_form
.. autofunction:: errorcalculus.limits.ou_semigroup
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
.. autoexception:: errorcalculus.TransportError
.. autoexception:: errorcalculus.ComparisonError
.. autoexception:: errorcalculus.UnsupportedDistributionError
.. autoexception:: errorcalculus.GermError

.. autoclass:: errorcalculus.NumericalDerivativeWarning
.. autoclass:: errorcalculus.LimitWarning
```
