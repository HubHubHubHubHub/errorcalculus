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
| G17 | Domain: outside the domain → `DomainError`; at a point where the function is not C² or has an infinite derivative, with a non-empty sharp → `NonDifferentiableError`; overflow → `NonFiniteError`, in propagation and in the readings (Γ, `std`, `covariance_matrix`, `QuantityArray.cov()`, `contributions`, `summary`); never a nan or an inf returned in silence, except the nan that `correlation_matrix` returns, by definition, for a quantity without error; the same domain refusals (`DomainError`, `NonDifferentiableError`) at both orders, and at order 2 a bias alone cannot be carried through a singular point (`NonFiniteError`); extreme scales in `linalg.solve` and `inv` and in the readings `std`, `summary` and `contributions`: when an intermediate result (an entry or a right-hand side scaled by its row, a component of the solution, Γ, the norm of the sharp, a partial sum) leaves the floating-point range while the exact result is a normal number, the result keeps its digits or the operation raises `NonFiniteError`, never a wrong number without an error; ordinary inputs give the results of earlier versions, bit for bit, except the solves of `linalg` whose componentwise backward error exceeds 2^-30, which are refined (small integer matrices with exact zeros in the solution, for instance) | the functions at the edges of their domains, both orders; extreme arguments; `solve` with matrices and right-hand sides whose entries span the range (from 2⁻¹⁰⁷⁴ to 2¹⁰²³), components swamped after equilibration, solutions below the range, cancellations beyond the range; `summary` with Γ out of range, `std` beyond the largest float, contributions whose sums overflow; `det` with a curvature, a trace product or a bias far out of range, slices whose curvatures cancel beyond the range (these cases only: see below) | — (`solve`, `det`: exact rationals; readings: 1e-13 against mpmath at 60 digits) | `tests/test_g17_domain.py`, `tests/test_regressions.py`, `tests/test_g17_extreme_scales.py`, `tests/test_g18_det_extreme.py` |
| G18 | Linear algebra: `solve`, `inv`, `det` follow the global rule; a matrix with a zero row or column, or with a scaled condition number κ_s = ρ(\|a⁻¹\|\|a\|) above 1/(100 ε), is refused with `DomainError`; results and refusals do not depend on the units of rows and columns, at both orders, through `solve`, `inv` and `det`; exactly invertible but badly scaled matrices are accepted and exact, also when their entries span more than the floating-point range and when a row is in subnormal units (value, sharp and bias of `solve`), within the limits of the section below; a result that is not representable raises `NonFiniteError`; the bias of `solve(a, a)` is 0; a right-hand side that shares the error sources of `a` is handled exactly (the covariation Γ[aᵢⱼ, xⱼ] in the bias, and its split by source), as are matrices computed from the inputs | 2×2 and 3×3 against sympy; 4×4 and 5×5 against a Gaussian elimination written with scalar quantities; mpmath at 50 digits; `solve(a, aᵀ)`, and `solve` and `det` of non-linear functions of the inputs, against differences at 100 digits; diag(1e9, 1e-9); [[1, 1e20], [1, 1]]; random diagonal scalings of dense and sparse matrices; a column of subnormal entries next to a zero; entries from 2⁻⁹⁰⁰ to 2⁹⁰²; a row of subnormal entries; exact rationals for `det` when the determinant of the equilibrated matrix is not a normal number | 1e-10 (1e-12 against mpmath; 1e-13 against differences and for the bias of `solve(a, a)`) | `tests/test_g18_linalg.py` |
| G19 | `wrap` without derivatives, homogeneous scales: gradient within 1e-7 and Hessian within 1e-4 of the exact values (largest entry), off-diagonal terms included; the step-halving check warns on heterogeneous scales (√(x² + y² + z²) at (1, 2, 200)) and does not raise false alarms at stationary points | test functions; the heterogeneous case | 1e-7; 1e-4 | `tests/test_g19_wrap.py`, `tests/test_regressions.py` |
| G20 | `sensitivities` returns the gradient and the Hessian exactly, term by term (each entry up to the rounding of its own terms, with no subtraction between diagonal terms): a coupling of 1e-3 between variables of curvature 5e10 is returned to 1e-12 | sympy, on random compositions and constructed cases; through arrays, `matmul`, `linalg.solve`, `linalg.inv`, `linalg.det` and `wrap` | 1e-12 of each entry, with a floor of 1e-13 of the largest entry (through those operations: 1e-12 of the scale of the entry's own terms, those that the chain rule adds up node by node, without simplification, and of the largest entry; an entry without any term must be 0) | `tests/test_g20_sensitivities.py` |
| G21 | Any operation between quantities of two models raises `ModelMismatchError`; `==` returns `False` | direct tests | — | `tests/test_g21_g22_models.py`, `tests/test_regressions.py` |
| G22 | A model and its quantities, pickled together, reload with the same values, sharps and biases (bit for bit) and remain combinable | pickle round trip | bit for bit | `tests/test_g21_g22_models.py` |
| G23 | `BiasOperator.from_inputs(xs).apply(φ, at=values) == φ(*xs).bias`, and `.gamma(φ, ψ, at=values) == gamma(φ(*xs), ψ(*xs))` | random compositions | 1e-12 | `tests/test_g23_g24_operator_scale.py` |
| G24 | Scale: `summary(scale=s)` has variance s·Γ, bias s·A and standard deviation √(s·Γ) | random s | 1e-15 | `tests/test_g23_g24_operator_scale.py` |
| G41 | Certified mode (`Model(certified=True)`): every output of a certified operation (the value, each coefficient of the sharp, the bias, each term of the bias breakdown) is the floating-point number nearest to the exact value of the rule of that operation, its operands taken as exact; the certified operations are the independent inputs (`input`, `input_array`), −x, x + y, x − y, x ± c, c·x (c a number or an array of numbers that are floating-point numbers exactly), x·y, x/y, x/c, c/x, x**p for any float p, x**y and c**y with a quantity exponent, `sum`, `mean`, `@` (`np.matmul`, `np.dot`), the functions `exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `abs`, `atan2`, `hypot` (and their NumPy ufuncs), and `wrap` given its gradient (and its Hessian at order 2), whose numbers are taken as exact, on quantities and on arrays (the rational rules computed exactly on integers; the others as a combination, with exact rational coefficients, of a few numbers such as e^x, sin x and cos x, x^y ln x, bounded by integers and tightened until both bounds of each output round to the same float; exact cases, such as a perfect square or a rational power, computed exactly), the structural operations on arrays, and `linalg.solve`, `inv` and `det` (computed exactly from the integer form of the matrix, `det` without an inverse); every other operation (correlated inputs, `wrap` without its derivatives, an output of `erf` or `erfc` whose bounds would not separate at 2^16 bits), a number that is not exactly a float (an integer beyond 2^53, a fraction, an extended-precision float), whatever the path (operators, NumPy ufuncs, arrays of numbers), and a matrix whose exact computation exceeds the budget of the mode raise `UncertifiedError` (a subclass of `NonFiniteError`); a number operand that is not finite, and an output beyond the largest float, raise `NonFiniteError`; the operations that both modes certify give the same bits in both | exact rationals (`fractions.Fraction`) rounded once: the rule of f(x, y) from its exact partial derivatives, term by term (sums and products of matrices as sums of such terms), Gaussian elimination for `solve` and `inv`, the expansion of det(a + tX) by rows for `det` (no inverse); the value of `log` by `decimal` at 320 digits; for the other functions and the powers, the value and the derivatives by `mpmath` at 1 500 bits, as exact fractions; exact cases (squares, rational powers, a power that falls halfway between two floats, log2 of 2^k, log10 of 10^k, points where a function is not differentiable) and outputs far below the smallest float (their sign); random operands in units from 2^-500 to 2^500 with a source shared by several of them, both orders, with and without the breakdown; a right-hand side that cancels (bias 2^-20, which the default mode loses); a product whose two floating-point terms lose 2^-104 | bit for bit | `tests/test_g41_certified.py`, `tests/test_g41_certified_rules.py`, `tests/test_g41_certified_functions.py` |

## Layer 2: limits (`errorcalculus.limits`, in development)

Here a germ perturbs x into x̃ at the scale s, Δ = F(x̃) − F(x), and `emergence` computes E[Δ]/s and E[Δ²]/s by Gauss
quadrature or by sampling, then their limits as s → 0; `weak_limits` averages the brackets over a law of x (the four
biases, the energy, the weighted variances), and `finite_form`, `ou_semigroup` and `MehlerGauge` give the finite
forms of the Ornstein–Uhlenbeck semigroup and the three parametrisations of a Mehler coupling. The numbers G25–G40
are not consecutive (G41, the certified mode, belongs to layer 1).

| # | Guarantee | Oracle | Tolerance | Test file |
|---|---|---|---|---|
| G25 | The quotients converge at order 1 in s for a symmetric noise (normal, uniform, Mehler germ) and at order ½ for an asymmetric one (exponential): the fitted order of the last pair of scales is within 0.05 of the expected order, over s = 1e-2 … 1e-5 (1e-4 … 1e-7 for the exponential noise), on five functions, in one and two dimensions | sympy (derivatives and the expansion of the quotients) | 0.05 on the order | `tests/test_g25_emergence_order.py` |
| G26 | Extrapolated limits: \|Γ̂ − Γ\| ≤ 10 × `gamma_error` and \|Â − A\| ≤ 10 × `bias_error`, at the default scales (4 scales 1e-2/4^k; 6 for an expansion in √s), on six functions and six germs, and on tanh at 0.7 under the exponential noise; on symmetric noises the indicators are at most 1e-5; the extrapolation weights are those of Lagrange at 0, exact on polynomials in s (or √s) of the degree they allow | sympy; closed forms | 10 × the indicator | `tests/test_g26_extrapolation.py` |
| G27 | `weak_limits` on an Euler scheme (X_N = m_N + Σ b_k ξ_k under the additive, exponential and Mehler germs, φ = χ = x²): twice the energy at each scale equals its closed form (4(m² + v)v + 3v²ε², + 8εmc₃ + ε²(3v² + 6c₄), − v²ε²; c₃, c₄ the sums of cubes and fourth powers of the b_k) under quadrature at N = 3 (six dimensions, three germs) and N = 100 (reduced to one dimension; additive and Mehler), and within 4 standard errors by sampling (N = 100, exponential noise); the table of the worked example (ε = 0.2 and 0.05) to four decimals | closed forms, mpmath | 1e-12 relatively; 4 standard errors; four decimals | `tests/test_g27_g28_weak_limits_euler.py` |
| G28 | Twice the energy of x² under N(0, 1), E[(Δ(x²))²]/s, reaches its closed forms 4 + 3s (additive), 4 + 9s (exponential noise, E z⁴ = 9) and 4 − s (Mehler, quadratic gauge) at every scale, and the limit 4; the symmetric bias is exactly −energy | closed forms | 8e-12 per scale | `tests/test_g27_g28_weak_limits_euler.py` |
| G29 | `finite_form` on the normalised Hermite polynomials h_q (q = 1 … 6): ℰ_τ[h_q] = (1 − e^{−qτ/2})/τ for τ = 0.5, 0.1, 0.01 (and 1e-6, relative 1e-9), with any mean and standard deviation and in two dimensions; bilinear and symmetric (bit for bit), polarisation, ℰ_τ[e^{ax}] in closed form, increasing as τ decreases, at most ‖f‖²/τ, and ℰ_τ[T∘f] ≤ ℰ_τ[f] for T 1-Lipschitz; on \|x\| the quadrature is warned at τ ≥ 0.01 (not at τ ≤ 1e-3, where 20, 40 and 80 nodes agree on a value 0.4–1.4 % off: written in the docstring) and the sampling is within 4 standard errors of the closed form; a lost increment or a rounding that is not small against the value is warned (f = x at τ = 1e-40, and under N(10⁶, 1) at τ = 1e-24 and 1e-12), and in dimension 5 the rule that cannot be checked gives way to the sampling, with its standard error; `ou_semigroup`: P_τ h_q = e^{−qτ/2} h_q and P_τ e^{ax} in closed form | closed forms, mpmath | 1e-12 (relative); 1e-13 for `ou_semigroup` | `tests/test_g29_g30_finite_forms.py` |
| G30 | `MehlerGauge`: from the quadratic gauge s, the time τ and the noise variance η², the three parametrisations agree with their values in 80 digits within 4 units in the last place for τ, s and 1 − r (s from 1e-16 to 1.99), and 1 + τ/2 for r; composition adds the times (two couplings at s = 0.04: τ = 0.080811, quadratic gauge 0.0792); immutable; s outside (0, 2) refused | mpmath, 80 digits | 4 ulp; 1 + τ/2 ulp for r | `tests/test_g29_g30_finite_forms.py` |
| G31 | The four biases: for four pairs (φ, χ) under N(0, 1) and the additive, exponential and Mehler germs, the theoretical, practical, symmetric and singular limits and the energy agree with E[A[φ]χ], E[Ā[φ]χ], E[Ã[φ]χ], E[A\[φ]χ] and ℰ[φ, χ] computed symbolically; symmetric = (theoretical + practical)/2 and energy = −symmetric at every scale; the Mehler germ is reversible (singular = 0 at every scale); the additive and Mehler germs have the same energy and different theoretical biases | sympy, mpmath | 1e-6; 10 × the indicator under the exponential noise | `tests/test_g31_g32_four_biases.py` |
| G32 | The empirical approximation of Glivenko–Cantelli, given as a black box, under the uniform law: at each scale the brackets are within 4 standard errors of their exact binomial values, and the limits within the indicator + 0.1 of the operators of the book (the empirical approximation converges slowly) | exact binomial sums | 4 standard errors; the indicator + 0.1 | `tests/test_g31_g32_four_biases.py` |
| G33 | At every scale, `square_bias_rate` − 2 F(x) `bias_rate` = `second_moment_rate` (the bias of F² contains the variance), for seven germs, discrete laws and a germ without noise included, under quadrature and under sampling (antithetic pairs, control variate, plain means: the control variate corrects every moment by the same regression, so that the identity still holds) | algebraic identity | 1e-12 of max F(x̃)²/s | `tests/test_g33_square_bias_identity.py`, `tests/test_limits_sampling.py` |
| G34 | Under sampling, with the same draws at every scale: the standard error of `bias_rate` is constant in s with antithetic pairs or the control variate (ratio in [0.9, 1.1] between s = 1e-4 and 1e-6) and grows as 1/√s with plain means (slope −0.5 ± 0.05); that of `second_moment_rate` is constant in every case | closed forms | 0.1 on the ratio; 0.05 on the slope | `tests/test_limits_sampling.py` |
| G35 | Standard errors calibrated at the smallest number of samples admitted (400 for the symmetric laws of the library, 10⁴ otherwise): over 400 seeds, the z-scores of `bias_rate` and `second_moment_rate` at each scale against their exact values (F = exp, closed forms of the moment generating functions) have a standard deviation in [0.85, 1.15] and a mean in [−0.25, 0.25], under the normal and uniform noises with pairs, the normal noise with the control variate and with plain means, and the exponential noise with the control variate (measured: 0.96 to 1.09; −0.21 to +0.07) | closed forms, mpmath | 0.15 on the standard deviation, 0.25 on the mean | `tests/test_limits_sampling.py` |
| G36 | An order that the values do not resolve is reported as such (`resolved=False`, `order=None`), with its reason: `"below rounding"`, `"noise"`, `"sign change"` or `"constant"`; exact power laws give their exponent | constructed cases | exact; 1e-9 on the exponent | `tests/test_g36_order_not_resolved.py` |
| G37 | Rounding: the error of `bias_rate` against the same quadrature in extended precision is at most 4 × `rounding`, for s = 1e-14 … 1e-9, on functions evaluated with one rounding (exp at 0.3 and −2, sin at 1000π + 0.3, x − 10⁶), with the normal, exponential and Mehler germs; a `LimitWarning` when the rounding dominates the differences, and none on regular cases at the default scales | mpmath, 50 digits | 4 × `rounding` | `tests/test_g37_rounding.py` |
| G38 | `RandomFunction`: with common randomness, the error along a path (`estimand="path"`) and that of the mean function (`"mean"`, the product of two differences at independent ω, kept when negative) reach their limits (F = x + ω sin 3x at 0.3: 1 + 9 cos² 0.9 and 1) within 4 indicators, under pairs, control and plain means; a simulator that does not reproduce itself is refused (`GermError`), and the quadrature too (`InputError`) | closed forms | 4 × the indicator | `tests/test_g38_random_function.py` |
| G39 | `check_germ`: "weakly random" for a shift s·b, s·sin x and a noise of order s; "strongly random" for the additive (one and two dimensions), Mehler and exponential germs and for the empirical approximation of Glivenko–Cantelli given as a black box (`Germ.from_sampler`); "not resolved" for a graduation of step 0.4/2^k at x = 0.77, 0.3 and 1/3, where the first sequence of scales alone gives a constant (Δx)²/s = 4/3 at 1/3: the second sequence (× 0.618) refuses it; no false "not resolved" in two dimensions with draws that are not common between scales; the same graduation has an averaged limit: under X ~ N(0, 1) and s = a²/12, `weak_limits` gives 2ℰ[x²] = 4 within the indicator | constructed cases | exact (regime); 400 of 400 seeds measured for the sampled cases; the indicator | `tests/test_g39_check_germ.py`, `tests/test_limits_sampling_edges.py`, `tests/test_weak_limits_api.py` |
| G40 | Bridge with layer 1: for the germ of `Germ.from_inputs(inputs)`, Γ and A of `emergence` agree with those of the quantity computed by the engine within 10 × the indicators (biased, correlated, array and first-order inputs); `compare_methods` is unchanged, bit for bit, against references computed by version 0.1.4; under sampling, the fields of `ScaleResult` are recomputed from `plus`, `minus` and `scale` (pairs) and from `samples` and `noise` (control, plain means) | the engine of layer 1; stored references; recomputation | 10 × the indicator; bit for bit; 1e-12 | `tests/test_g40_bridge.py`, `tests/test_limits_sampling.py` |

The arguments, the laws, the germs and the result objects of layer 2 are checked by `tests/test_limits_api.py` and `tests/test_weak_limits_api.py`; the edge cases of the averaged limits and of the finite forms (functions with a corner under quadrature, warned by their order; rules that cannot be checked; the Gauss–Laguerre rule beyond 180 nodes, refused; pickling; functions that change their argument) by `tests/test_weak_limits_edges.py`; the
rounding warnings (silent on a constant function and on regular cases, the same under a change of unit of x or of F)
by `tests/test_limits_rounding_warnings.py`; the edge cases of the sampling estimators by
`tests/test_limits_sampling_edges.py`.

The API itself (the public names, the exception hierarchy) is checked by `tests/test_api_names.py`, and the contract
of `compare_methods` (arguments, refusals, first order, inputs without error, results) by `tests/test_compare_api.py`.

## What is not guaranteed

- **Rounded intermediates.** Like any automatic differentiation, the engine is exact with respect to the rounded
  intermediate results: an ill-conditioned intermediate (log(1 + u²) for a small u) passes its relative error to the
  sharp and the bias downstream. Use `log1p`, `expm1` and `hypot` where they apply.
- **Extreme scales.** Except in `linalg.solve`, `linalg.inv` and the readings `std`, `summary` and `contributions` (G17), results are
  checked to be finite, not to keep their digits through every intermediate result.
  A sharp or a bias about 2^1000 times smaller than the value it belongs to, or a derivative or a squared sharp
  beyond the floating-point range, can make a result wrong without an error (`sqrt`, `log`, `hypot`, `tanh`, `atan`
  with standard deviations near 2^±500; `wrap` and `matmul` with products that underflow). `linalg.det` computes its
  derivatives exactly, each rounded once, when an intermediate result of its formulas is not a normal number (an
  entry of the inverse of the equilibrated matrix, a scaled sharp or bias, a product of a trace, judged by the
  exponents of its factors, a trace, the curvature, a product by the determinant); up to order 32 whatever the
  cost, above only while the exact elimination stays cheap, and otherwise it raises `NonFiniteError`. Otherwise its
  value and derivatives come from the floating-point determinant and inverse of the equilibrated matrix: an output
  much smaller than the terms it sums (a cofactor that vanishes, a curvature that cancels, entries of very different
  scales) can be far from exact, without an error, and differ from one BLAS library to another; so can an entry of
  the inverse that the factorisation flushed to zero (not detected). Measured on 1 500 random matrices of order 1 to 5
  whose entries and sharps span 2^-1000 to 2^1000: 234 of 4 921 sharps and 65 of 2 198 terms of the breakdown were
  more than 2^20 units in the last place from the exact value (369 and 144 in 0.1.5). The certified mode computes
  each of them exactly. Γ, the covariance matrix and the contributions are exactly rounded
  sums of products rounded one by one: a normal sum of products that underflowed one by one keeps only their digits.
  A result that is itself a subnormal number has fewer digits, as any subnormal number. A column of
  `linalg.solve` whose componentwise backward error exceeds 2^-30 is replaced by the exact solution of the system
  as formed, rounded once (each entry is the nearest floating-point number, subnormal numbers included; an exact 0
  is +0), up to order 8 and above while the exact elimination stays cheap (about n³ (1 + (L/1000)²) ≤ 4·10⁶, L the
  number of bits of the integer form of the matrix). Beyond, the solution is refined in floating point, and the
  columns that this does not settle are solved exactly as well up to order 32 (16 for a column with an entry, a term
  or a product out of range, or for a matrix whose entries underflow once scaled), whatever the cost (seconds to minutes at order 32 for entries spanning the range); above order 32, for a
  matrix of ordinary scale (its non-zero entries within a factor 2^100 of each
  other), a column whose normwise backward error is at most 2^-30 is returned as refined (a normwise backward error
  of at most 2^-30 is guaranteed, and a component that is exactly 0 can come out as a noise far below the others),
  and any other such solve is refused with `NonFiniteError`, unless the factorisation's result has a componentwise
  backward error of at most 2^-30. A badly scaled column (entries of very
  different sizes in the units of the matrix) keeps the componentwise bound n ε (|a⁻¹||a||x|)ᵢ, which can be large
  next to a small component. A determinant within a rounding error of the smallest normal number or of the
  largest float may be refused with `NonFiniteError`.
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
  versions. The certified mode (G41) forms nothing in floating point: each output of `solve`, `inv` and `det` is
  the exact value of its rule, rounded once. A product counts as ordinary when its rounded value is a normal number.
- **Numerical derivatives** of `wrap` are checked by step halving, not proved: the check catches badly chosen steps
  and kinks, and can miss other errors.
- **Performance** is measured, not guaranteed: the cost of an elementary operation grows linearly with the number of
  error sources it carries. In the certified mode, `linalg` works on integers of many digits: from milliseconds for
  small matrices to seconds or minutes near its budget, about n³ (1 + (L/1000)²) + (n² C + K) (1 + L/1000) ≤ 2·10⁸
  (L the number of bits of the integer form of the matrix, C the number of columns it is applied to, error sources
  included, K the cost of the curvature of `det` at order 2, up to n³ per source); beyond, `UncertifiedError`.
  The other certified operations also work on integers, element by element. Measured on two Xeon servers: about
  1 ms for a product or a quotient of two scalar quantities with a dozen error sources at order 2 with the
  breakdown (25 to 60 times the default mode), 0.4 to 0.5 ms for `log`; for arrays, a cost proportional to the
  number of entries of the sharps (entries × error sources): 1.4 to 2.5 s for the product v·v of 2 000 independent
  inputs (0.07 s in the default mode), 0.1 to 0.25 s for a product of two 20 × 20 matrices on 20 sources, 0.7 to
  2.1 s for the sum of 10 000 independent inputs (0.08 s). A power x**k is computed from the exact integer x^|k| while
  it has at most 4 096 bits, from bounds of e^(k ln|x|) beyond (in parts when the exact integers of an array would
  exceed 2^24 bits in all). The transcendental functions and the powers with a fractional or a quantity exponent
  work element by element from integer bounds: measured on the same servers, 0.8 to 1.5 ms for a function of a scalar
  quantity with two error sources at order 2 with the breakdown (40 to 80 times the default mode), about 2 ms for x**y,
  0.4 to 0.7 ms for the value alone; outputs far below the smallest float (tanh at 3·10^4, x**y near 2^-100000) take
  up to about a second.
- **The certified mode** certifies each operation, not a composition: an output is the nearest float to the exact
  value of its rule for the operands it receives, themselves rounded results. Its loop of tightened bounds ends
  because, outside the exact cases that it recognises, a combination with rational coefficients of the numbers it
  bounds is irrational (Lindemann–Weierstrass: e^q, ln q, sin q, cos q, tan q, atan q... are transcendental for a
  rational q other than 0, and 1 for ln), hence neither a float nor halfway between two; for `erf` and `erfc` this is
  not known, and an output whose bounds do not separate at 2^16 bits raises `UncertifiedError` (none is known). A
  base that is a `fractions.Fraction`, as in `Fraction(1, 3) ** x`, is converted to a float by Python before the
  library sees it: the result is certified for that float, not for 1/3. Its readings (Γ, `std`,
  `contributions`, `summary`) are computed as in the default mode.
- R `propagate` is not part of the parity tests (G15).
- **Layer 2: error indicators** (`gamma_error`, `bias_error`) are not proven bounds. Measured on 3 600 random smooth
  functions (compositions of exp, sin, cos, tanh, atan and rational terms) at random points, under the normal,
  uniform, signs, exponential and Mehler (both gauges) noises, in one and two dimensions, at the default scales: the
  real error of Γ or A never exceeded 10 indicators (0 of 37 424 estimates; at most 7.4 indicators). With 4 scales
  for an expansion in √s it did, in 10 of about 7 200 estimates under an asymmetric noise (up to 219 indicators):
  hence the 6 scales of that default. The indicator is the gap between the extrapolation over all scales and that
  over all but the largest, enlarged by a fixed factor t₀/t_{m−1} (t = s or √s: 64 for 4 scales in s, 8 for 4 in √s,
  32 for 6 in √s), which is the gap without the smallest scale, for any values: a measured margin of safety, not a
  second independent check. It rests on the smoothness of the quotients in s (or √s): for an F that is not smooth
  enough at x, or scales not yet in the asymptotic regime, a `LimitWarning` on the observed order is the usual signal
  (it was emitted on 0.2 % to 0.8 % of the regular cases above), but an order that the values do not resolve is
  reported (`resolved=False`), not warned, and a feature of F narrower than the spread of the nodes can stay unseen:
  F(t) = t²(1 + exp(−(t/10⁻⁶)²)) at 0 gives A ≈ 1 instead of 2, with a small indicator and no warning.
- **Layer 2: rounding indicator.** `rounding` counts F as computed with one rounding (and the rounding of x̃). On
  library functions g(x) it held (real error at most 1.6 × `rounding`, 13 000 points, s = 1e-14 … 1e-9); on composed
  functions it can be exceeded by orders of magnitude (up to 10³ measured on random compositions evaluated far from
  0; more for a function computed through a cancellation, such as 1 − cos t near 0). At the default scales the
  rounding is negligible; below about s = 1e-8, an observed order below that of the expansion is then usually warned
  (a rounding noise may also leave the order unresolved, depending on the processor). The warnings on rounding (a
  floor crossed; a bias "constant" within a propagated rounding that is not small beside a natural size of A, built
  from Γ, F(x), x and the largest |ΔF|/s, each the same under a change of unit of x) do not certify the limit by their
  silence. Measured on 12 160 regular cases (random compositions at ordinary points, F − F(x), x = 0, changes of unit
  of F and of x by 2^±20, five germs, default scales): they warn on 0.43 % (1.00 % with the rule of the previous
  version, whose natural size depended on the unit of x), mostly a "floor" on A under the uniform and signs noises;
  a function constant on the perturbed points is not warned (a note says so). A function computed through a
  cancellation (F − F(x) for a smooth F, at the default scales) had a real error of A above its indicator in 5 % of
  the cases, below 10 indicators.
- **Layer 2: increments lost in x + increment.** For the germs of `additive`, `mehler` and `Germ.from_inputs`, an
  increment that x̃ − x keeps by less than half (x too large for it in double precision, e.g. x = 10¹⁶ with a unit
  error) is warned (`LimitWarning`), unless it is below 2⁻²⁶ of the largest increment of its coordinate (a rounding
  residue of an increment that is 0, as a matrix product can leave); Γ and A are then those of the floats, not of the germ. For a germ given by its own
  `perturb`, the increment is unknown and this is not checked.
- **Layer 2: sampling.** Under sampling the error indicator adds one standard error of the retained value: it is
  not a confidence bound. Measured on 400 seeds (F = exp) and on 1 000 random compositions at the default number of
  samples: the real error of Γ or A was within 1 indicator in 64 % to 79 % of the cases, within 2 in 93 % to 100 %,
  within 4 in at least 99.6 %, never beyond 10 (at most 6.6). The extrapolation was kept in 75 % to 93 % of the
  cases under pairs and the control variate, rarely for the bias under plain means. The standard errors are those of
  independent units and assume a finite fourth moment of Δ: a `LimitWarning` says when the kurtosis of the samples
  makes them unreliable (measured: on none of the regular cases, on 48 % of the seeds for exp(3x) under the
  exponential noise at 10⁴ samples, whose calibration still held). The control variate biases the means by O(1/n).
  The check of the declared properties of a law given by a sampler (mean, third moment) is statistical: it can
  refuse a law whose third moment has no finite variance (a Student t with 3 degrees of freedom), and accept a law
  that is wrongly declared. A germ given by a sampler (`Germ.from_sampler`) has no variance reduction: the standard
  error of the bias grows as 1/√s. For a given seed, the results are reproducible on one machine; between processors
  (AVX-512 and AVX2 measured) they differ in the last digits (at most 1e-12 relative on Γ, more on a bias near 0),
  with the same kept extrapolations, warnings and regimes.
