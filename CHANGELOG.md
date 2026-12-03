# Changelog

All notable changes are listed here. The 0.x series has no stable API: a minor version may change names and
signatures, and says so below.

## Unreleased

## 0.1.0 — 2026-12-03

First release: layer 1 of the library, the error calculus in finite dimension.

- `Model(order=1 | 2)`: a registry of error sources and the order of the calculus (mandatory). Independent inputs
  (`input`, `input_array`) and correlated inputs (`correlated`: Cholesky, or a spectral factorisation of the
  correlation matrix for a singular covariance). Input biases are declared at order 2; an undeclared bias is taken as
  zero and reported (`assumed_zero_bias`), or refused with `require_bias=True`.
- `Quantity` and `QuantityArray` (NumPy protocols for the supported ufuncs and functions): value, sharp, error
  variance Γ, standard deviation, bias A (order 2; `FirstOrderError` at order 1).
- 23 elementary functions with explicit domain rules (`DomainError`, `NonDifferentiableError`, `NonFiniteError`:
  never a nan or an inf returned in silence).
- `linalg.solve`, `linalg.inv`, `linalg.det`, computed on a matrix equilibrated by powers of 2, refused above a
  scaled condition number κ_s = ρ(|a⁻¹||a|) of 1/(100 ε).
- `wrap` (user functions with given or numerical derivatives, checked by step halving) and `sensitivities` (exact
  gradient and Hessian, the latter by a paired mode of the engine).
- Readings: `gamma`, `covariance_matrix`, `correlation_matrix`, `contributions` (error variance by group or source;
  bias by source with `bias_breakdown=True`), `summary(scale=s)`.
- `BiasOperator`: the bias operator on functions, `gamma_via_bias`, transport by a diffeomorphism.
- `compare_methods` and `errorcalculus.compare`: error calculus, first order, sensitivities, sigma points, Monte Carlo
  and second-order Taylor moments of the same model.
- Guarantees G1–G24, each with its test file ([docs/GUARANTEES.md](docs/GUARANTEES.md)); parity with
  `uncertainties`, GTC, soerp and folx (G15).
