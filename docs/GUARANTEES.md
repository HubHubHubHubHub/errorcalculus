# Guarantees

A guarantee is a property of the code that a named test file checks, against an oracle that does not use the code
under test wherever that is possible (symbolic derivatives with sympy, extended precision with mpmath, closed forms,
other libraries). The register below is the contract of version 0.1.3: a change that weakens a guarantee changes this
page and the changelog in the same pull request.

**Tolerances.** "Relative to the scale of the terms" means that the gap is divided by the sum of the absolute values of
the terms of the formula being checked (for A[F] = ∇F·b + ½ tr(∇²F C), the sum of the absolute values of the products
that make it up), not by the result itself, which may be small by cancellation.

**Notation.** x: nominal values of the inputs; L: their sharps (one row per input, one column per error source), so
that C = L Lᵀ is the matrix of Γ[xᵢ, xⱼ]; b: the input biases; F: a C² function; s = ε²: the scale.

| # | Guarantee | Oracle | Tolerance | Test file |
|---|---|---|---|---|
| G1 | The sharp follows the global rule: q♯ = ∇F(x)ᵀ L, for any composition of supported operations | 200 random compositions (depth 3 to 6, correlated inputs) against symbolic derivatives (sympy, 40 digits) | 1e-12, scale of the terms (with a floor of 1e-15 of the total scale) | `tests/test_g01_g02_global_rules.py` |
| G2 | The bias follows the global rule: A[F] = ∇F·b + ½ tr(∇²F C), whatever the way F is written | the same compositions, non-zero input biases | 1e-12, scale of the terms | `tests/test_g01_g02_global_rules.py` |
| G3 | Γ is exactly symmetric and Γ[F] exactly non-negative; `covariance_matrix` and `QuantityArray.cov()` are symmetric (explicitly symmetrised) and positive semidefinite | property-based tests (hypothesis) | exact; eigenvalues ≥ −1e-12 · trace | `tests/test_g03_gamma_symmetric_positive.py` |
| G4 | Γ by the bias: `gamma_via_bias(f, g) == gamma(f, g)` | random compositions | 1e-12, scale of A[fg], f A[g], g A[f] and Γ[f, g] | `tests/test_g04_gamma_via_bias.py` |
| G5 | Transport of the bias operator: θ_{v∘u}(L) = θ_v(θ_u(L)) and θ_{u⁻¹}(θ_u(L)) = L; for a linear u(x) = Mx, drift′ = M·drift and diffusion′ = M D Mᵀ | closed form (linear u); polar coordinates on the plane minus a cut (θ in ]−3, 3[); polar then coordinatewise exponential | 1e-10 | `tests/test_g05_transport.py` |
| G6 | "The identity that amplifies errors": with V₁, V₂ independent of unit error, U₁ = V₁, U₂ = V₁ + V₂, the quantity U₂ − U₁ has error exactly 1 (a rule σ_F = Σ\|∂ᵢF\|σᵢ applied along the chain would give 3), and the bias operator transported there and back is unchanged | exact values | exact; 1e-15 | `tests/test_g06_identity_does_not_amplify.py` |
| G7 | Order 1 and order 2 give the same value and the same sharp, bit for bit (scalars, arrays, linear algebra, `wrap`) | the two orders on the same compositions | bit for bit | `tests/test_g07_orders_bitwise.py` |
| G8 | At order 1, `bias`, `contributions(kind="bias")`, `input(bias=...)`, `gamma_via_bias`, `BiasOperator.from_inputs`, and the model options `require_bias` and `bias_breakdown` raise `FirstOrderError` | direct tests | — | `tests/test_g08_first_order_refusals.py` |
| G9 | Correlated inputs: `covariance_matrix(inputs)` returns the declared covariance; singular covariances are accepted (spectral factorisation of the correlation matrix), their rank determined by the eigenvalues, whatever the Cholesky pivots (the same on every BLAS library); the split of Γ by group equals ∇Fᵀ C_g ∇F, hence does not depend on the factorisation; inputs of very different scales keep their errors | random covariances of full and deficient rank, mixed scales | 1e-14 · n · max\|C\|; 1e-12 | `tests/test_g09_correlated.py`, `tests/test_regressions.py` |
| G10 | Contributions: their sum is Γ[q]; with `bias_breakdown=True`, the bias contributions sum to A[q]; by group, the variance part is ∇Fᵀ C_g ∇F and the curvature part ½ tr(∇²F C_g) | random compositions; symbolic oracle by group | 1e-14; 1e-12 | `tests/test_g10_contributions.py`, `tests/test_bias_breakdown_computed.py` |
| G11 | `assumed_zero_bias` lists exactly the groups without a declared bias on which the quantity depends (a structural dependency; an input with `std=0` and no bias is an exact constant, without a group); `require_bias=True` raises `MissingBiasError` | constructed cases (inputs, propagation, arrays, linear algebra) | exact | `tests/test_g11_assumed_zero_bias.py` |
| G12 | Sigma points: \|Â − A\| and \|Γ̂ − Γ\| decrease as O(s) (fitted slope in [0.9, 1.1] over s = 1e-2 … 1e-5); for a quadratic F, Â − A = ½ s bᵀHb and Γ̂ − Γ = 2s ∇FᵀCHb + s² bᵀHCHb, so both are exact when b = 0 | five reference cases (random compositions); quadratic polynomials with b = 0 and b ≠ 0 against these closed forms | slope; 1e-12, relative to \|F\|/s for Â and F²/s for Γ̂ (the scale of the differences of F) | `tests/test_g12_sigma_points.py` |
| G13 | Monte Carlo: Γ̂ and Â lie within 4 standard errors of Γ and A at s = 1e-4, with a fixed seed; the standard errors are calibrated from `n_samples = 400`; an asymmetric user-supplied law is sampled as given (not symmetrised); the variance is estimated without bias, the correlation within antithetic pairs included | five reference cases, 10⁶ samples; standard deviation of z-scores over 400 seeds; an exponential law; the variance estimate at P = 2 pairs over 40 000 replicates (σ² in closed form, ρ = −1 and ρ = 1/3); a linear F with its draws reproduced from the seed | 4 standard errors | `tests/test_g13_monte_carlo.py` |
| G14 | `taylor2_variance` returns the exact mean and variance of the quadratic Taylor polynomial of F under normal inputs | moments of the polynomial computed symbolically (sympy, exact rationals, E[zᵐ] = (m − 1)!!), with a factor L checked against the declared covariance (L Lᵀ = C); Monte Carlo on the polynomial itself | 1e-10 | `tests/test_g14_taylor2.py` |
| G15 | Parity with other libraries: `uncertainties` (value, standard deviation, covariance matrix, error components), GTC (value, standard uncertainty, signed components, correlated inputs; `mul2(estimated=False)` = `taylor2_variance` of x·y), soerp (mean and second-order variance), folx (Γ and A from the Jacobian and the Laplacian); and the second-order mean correction ½ Σ f_ij u(xᵢ, xⱼ) in closed form | the libraries themselves (folx in float64) and sympy | 1e-12 (soerp variance: 1e-10; closed form: 1e-14) | `tests/parity/test_g15_parity.py` (marker `parity`) |
| G16 | `QuantityArray` (dense storage) agrees with `Quantity` element by element (sparse storage) | random arrays, ufuncs, broadcasting, `matmul`, shape operations | 1e-14, scale of the component | `tests/test_g16_array_vs_scalar.py` |
| G17 | Domain: outside the domain → `DomainError`; at a point where the function is not C² or has an infinite derivative, with a non-empty sharp → `NonDifferentiableError`; overflow → `NonFiniteError`, in propagation and in the readings (Γ, `std`, `covariance_matrix`, `QuantityArray.cov()`, `contributions`, `summary`); never a nan or an inf returned in silence, except the nan that `correlation_matrix` returns, by definition, for a quantity without error; the same domain refusals (`DomainError`, `NonDifferentiableError`) at both orders, and at order 2 a bias alone cannot be carried through a singular point (`NonFiniteError`); extreme scales: when an intermediate result of the propagation (a derivative, a squared sharp, a product of derivatives, sharps and biases, an entry or a right-hand side of `linalg` scaled by its row, a trace of `det`) leaves the floating-point range while the exact result is a normal number, the result keeps its digits or the operation raises `NonFiniteError`, never a wrong number without an error, within the limits of the section below (also when the terms of one sum lie at very different scales or cancel); ordinary inputs take the plain floating-point formulas | the functions at the edges of their domains, both orders; extreme arguments; sixteen elementwise functions, the division, the powers, `hypot`, `atan2`, `wrap`, `summary`, `gamma`, `covariance_matrix`, `correlation_matrix`, `solve`, `det` with intermediates out of range, cancellations and sharps at several scales (values, standard deviations, biases and entries from 2⁻¹⁰⁷⁴ to 2¹⁰²³), in scalars and arrays, with the split of the bias | — (1e-13 against mpmath at 60 digits; exact rationals) | `tests/test_g17_domain.py`, `tests/test_regressions.py`, `tests/test_g17_extreme_scales.py` |
| G18 | Linear algebra: `solve`, `inv`, `det` follow the global rule; a matrix with a zero row or column, or with a scaled condition number κ_s = ρ(\|a⁻¹\|\|a\|) above 1/(100 ε), is refused with `DomainError`; results and refusals do not depend on the units of rows and columns, at both orders, through `solve`, `inv` and `det`; exactly invertible but badly scaled matrices are accepted and exact, also when their entries span more than the floating-point range and when a row is in subnormal units (value, sharp and bias of `solve`), within the limits of the section below; a result that is not representable raises `NonFiniteError`; the bias of `solve(a, a)` is 0; a right-hand side that shares the error sources of `a` is handled exactly (the covariation Γ[aᵢⱼ, xⱼ] in the bias, and its split by source), as are matrices computed from the inputs | 2×2 and 3×3 against sympy; 4×4 and 5×5 against a Gaussian elimination written with scalar quantities; mpmath at 50 digits; `solve(a, aᵀ)`, and `solve` and `det` of non-linear functions of the inputs, against differences at 100 digits; diag(1e9, 1e-9); [[1, 1e20], [1, 1]]; random diagonal scalings of dense and sparse matrices; a column of subnormal entries next to a zero; entries from 2⁻⁹⁰⁰ to 2⁹⁰²; a row of subnormal entries; exact rationals for `det` when the determinant of the equilibrated matrix is not a normal number | 1e-10 (1e-12 against mpmath; 1e-13 against differences and for the bias of `solve(a, a)`) | `tests/test_g18_linalg.py` |
| G19 | `wrap` without derivatives, homogeneous scales: gradient within 1e-7 and Hessian within 1e-4 of the exact values (largest entry), off-diagonal terms included; the step-halving check warns on heterogeneous scales (√(x² + y² + z²) at (1, 2, 200)) and does not raise false alarms at stationary points | test functions; the heterogeneous case | 1e-7; 1e-4 | `tests/test_g19_wrap.py`, `tests/test_regressions.py` |
| G20 | `sensitivities` returns the gradient and the Hessian exactly, term by term (each entry up to the rounding of its own terms, with no subtraction between diagonal terms): a coupling of 1e-3 between variables of curvature 5e10 is returned to 1e-12 | sympy, on random compositions and constructed cases; through arrays, `matmul`, `linalg.solve`, `linalg.inv`, `linalg.det` and `wrap` | 1e-12 of each entry, with a floor of 1e-13 of the largest entry (through those operations: 1e-12 of the scale of the entry's own terms, those that the chain rule adds up node by node, without simplification, and of the largest entry; an entry without any term must be 0) | `tests/test_g20_sensitivities.py` |
| G21 | Any operation between quantities of two models raises `ModelMismatchError`; `==` returns `False` | direct tests | — | `tests/test_g21_g22_models.py`, `tests/test_regressions.py` |
| G22 | A model and its quantities, pickled together, reload with the same values, sharps and biases (bit for bit) and remain combinable | pickle round trip | bit for bit | `tests/test_g21_g22_models.py` |
| G23 | `BiasOperator.from_inputs(xs).apply(φ, at=values) == φ(*xs).bias`, and `.gamma(φ, ψ, at=values) == gamma(φ(*xs), ψ(*xs))` | random compositions | 1e-12 | `tests/test_g23_g24_operator_scale.py` |
| G24 | Scale: `summary(scale=s)` has variance s·Γ, bias s·A and standard deviation √(s·Γ) | random s | 1e-15 | `tests/test_g23_g24_operator_scale.py` |

The API itself (the public names, the exception hierarchy) is checked by `tests/test_api_names.py`, and the contract
of `compare_methods` (arguments, refusals, first order, inputs without error, results) by `tests/test_compare_api.py`.

## What is not guaranteed

- **Rounded intermediates.** Like any automatic differentiation, the engine is exact with respect to the rounded
  intermediate results: an ill-conditioned intermediate (log(1 + u²) for a small u) passes its relative error to the
  sharp and the bias downstream. Use `log1p`, `expm1` and `hypot` where they apply.
- **Extreme scales.** The propagation keeps its digits through intermediate results that leave the floating-point
  range (G17), with these exceptions. A result that is itself a subnormal number has fewer digits, as any subnormal
  number; so has an entry of the split of the bias below the normal range, and such entries then add up to the bias
  only within their own rounding. Two cases are still wrong without an error, as in earlier versions: an entry of the
  inverse of the equilibrated matrix of `linalg.det` that underflows before it is multiplied by a large sharp, and the
  curvature term of `matmul` (Γ[a_ik, b_kj] summed over k) when it is a normal sum of products that underflowed one by
  one; its sharp, the linear part of its bias and their split are recomputed exactly in that case. The sign of a zero
  result is not guaranteed out of the ordinary range. The curvature of `det`,
  ½(tr² − tr(PP)), is computed in floating point at ordinary scales, with the accuracy of its larger term when they
  cancel; summed with the exact curvature of a slice out of range, it enters with that rounding. The iterative refinement of `linalg.solve` may not settle where entries of the equilibrated matrix
  underflowed (above order 8 it corrects with the factorisation of that matrix): the solve is then refused with
  `NonFiniteError`; a refined solution is returned only after an exact check of its backward error. `x ** p` and `x ** y` raise `NonFiniteError` when the power of the mantissa of x is out of range
  (|p| above about 2000), even if the derivatives are representable. A determinant within a rounding error of the smallest normal number or
  of the largest float may be refused with `NonFiniteError`. The covariance given to `Model.correlated` or to
  `BiasOperator` is formed and factorised in floating point, and so are the statistics of `compare_methods`: they are
  not checked at extreme scales. A value computed upstream of the engine (inside a function given to `wrap`, or
  before it becomes an input) is outside the check.
- **Near the singularity threshold** of `linalg`, κ_s is computed in floating point, and the decision may differ from
  one BLAS library to another. Below the threshold, each component of a result loses accuracy as any linear solve
  does: typically of order n ε (\|a⁻¹\|\|a\|\|x\|)ᵢ; the componentwise bound of an LU factorisation with partial
  pivoting holds with \|L\|\|U\| in place of \|a\|, which can be larger (growth factor). Each solve is checked by its
  componentwise backward error against the matrix as given, and refined from an exact residual where that error
  exceeds 2^-30 (a component lost by the factorisation, entries out of range); below 2^-30 the result of the
  factorisation is kept as it is, bit for bit as in earlier versions, and a small component can then be less
  accurate than n ε (\|a⁻¹\|\|a\|\|x\|)ᵢ (by up to the growth of the factorisation). The right-hand side of the sharp
  and of the bias is formed in floating point; its rounding is checked only for a column with an entry out of the
  normal range: at ordinary scales, a right-hand side that cancels can lose a small sharp or bias, as in earlier
  versions. A product counts as ordinary when its rounded value is a normal number.
- **Numerical derivatives** of `wrap` are checked by step halving, not proved: the check catches badly chosen steps
  and kinks, and can miss other errors.
- **Performance** is measured, not guaranteed: the cost of an elementary operation grows linearly with the number of
  error sources it carries.
- R `propagate` is not part of the parity tests (G15).
