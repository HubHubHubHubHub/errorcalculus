# Changelog

All notable changes are listed here. The 0.x series has no stable API: a minor version may change names and
signatures, and says so below.

## Unreleased

## 0.1.1 — 2026-12-03

### Fixed

- `compare.monte_carlo` (and the `"monte_carlo"` method of `compare_methods`): under antithetic pairs (laws
  `"normal"` and `"uniform"`) the variance was Σ(v − v̄)²/(2P − 1) over the 2P samples, whose expectation is
  σ²(2P − 1 − ρ)/(2P − 1), ρ the correlation within a pair: a relative bias of −ρ/(2P − 1), at most 0.25 % at
  `n_samples = 400` and about 1e-6 at the default `n_samples`. The estimate is now unbiased,
  Σ(v − v̄)²/(2P) + s²/P with s² the empirical variance of the P pair means; the variances of the batches that
  give the standard error use the same estimate. Independent draws (a user-supplied law) are unchanged.
- `linalg.solve` (hence `inv`): the right-hand sides of the sharp and the bias (b♯ − a♯x, A[b] − A[a]x − g) were
  formed before the scaling of the rows; with a row of `a` in subnormal units the products lost digits and the sharp
  and the bias of the solution were wrong (by 0.4 % and 1 % in a 2 × 2 example), without any error. Each product
  (a♯ᵢⱼ xⱼ, A[a]ᵢⱼ xⱼ, …) is now formed with a single scaling, its row's included, so that neither a row in tiny units
  nor a row in huge units (a small entry times a large xⱼ) loses digits before the scaling.

### Changed

- The exceptions and the warning carry their public name, `errorcalculus.<Name>` (`__module__`), in tracebacks,
  the documentation and pickle; they are documented under that name.

### Documentation and tests

- Cross-references to Python and NumPy through intersphinx; the documentation builds with `sphinx -n -W`
  (every reference resolved), in the CI and on Read the Docs.
- Releases are published to PyPI by trusted publishing, from the `release` workflow, when a tag is pushed.
- Independent oracles (sympy) for the gradient and the Hessian in the tests of `taylor2` and of the parity with
  folx; tolerances at the scale of each term in the Hessian test across the engine; `linalg`: bias of
  `solve(a, a)`, invariance of the decisions under a change of units at order 2 and through `inv`, and matrices
  whose entries span more than the floating-point range.
- Tests compared with `pytest.approx` without an explicit absolute tolerance, whose default (1e-12) made some checks
  of small values vacuous; every such comparison now states `abs=0.0`. One expected value, hidden by that default,
  was wrong in the test (the error of a determinant: √6, not √5); the library was right.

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
