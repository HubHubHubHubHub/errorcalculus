# Guarantees

A guarantee is a property of the code that a named test file checks, against an oracle that does not use the code
under test wherever that is possible (symbolic derivatives with sympy, extended precision with mpmath, closed forms,
other libraries). The register below is the contract of version 0.2.1, extended by the layers since (G55–G58: the
warnings of 0.3.1): a change that weakens a guarantee changes this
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
| G19 | `wrap` without derivatives, homogeneous scales: gradient within 1e-7 and Hessian within 1e-4 of the exact values (largest entry), off-diagonal terms included; the step-halving check warns on heterogeneous scales (√(x² + y² + z²) at (1, 2, 200)) and does not raise false alarms at stationary points whose curvature the step resolves | test functions; the heterogeneous case | 1e-7; 1e-4 | `tests/test_g19_wrap.py`, `tests/test_regressions.py` |
| G20 | `sensitivities` returns the gradient and the Hessian exactly, term by term (each entry up to the rounding of its own terms, with no subtraction between diagonal terms): a coupling of 1e-3 between variables of curvature 5e10 is returned to 1e-12 | sympy, on random compositions and constructed cases; through arrays, `matmul`, `linalg.solve`, `linalg.inv`, `linalg.det` and `wrap` | 1e-12 of each entry, with a floor of 1e-13 of the largest entry (through those operations: 1e-12 of the scale of the entry's own terms, those that the chain rule adds up node by node, without simplification, and of the largest entry; an entry without any term must be 0) | `tests/test_g20_sensitivities.py` |
| G21 | Any operation between quantities of two models raises `ModelMismatchError`; `==` returns `False` | direct tests | — | `tests/test_g21_g22_models.py`, `tests/test_regressions.py` |
| G22 | A model and its quantities, pickled together, reload with the same values, sharps and biases (bit for bit) and remain combinable | pickle round trip | bit for bit | `tests/test_g21_g22_models.py` |
| G23 | `BiasOperator.from_inputs(xs).apply(φ, at=values) == φ(*xs).bias`, and `.gamma(φ, ψ, at=values) == gamma(φ(*xs), ψ(*xs))` | random compositions | 1e-12 | `tests/test_g23_g24_operator_scale.py` |
| G24 | Scale: `summary(scale=s)` has variance s·Γ, bias s·A and standard deviation √(s·Γ) | random s | 1e-15 | `tests/test_g23_g24_operator_scale.py` |
| G41 | Certified mode (`Model(certified=True)`): every output of a certified operation (the value, each coefficient of the sharp, the bias, each term of the bias breakdown) is the floating-point number nearest to the exact value of the rule of that operation, its operands taken as exact; the certified operations are the independent inputs (`input`, `input_array`), −x, x + y, x − y, x ± c, c·x (c a number or an array of numbers that are floating-point numbers exactly), x·y, x/y, x/c, c/x, x**p for any float p, x**y and c**y with a quantity exponent, `sum`, `mean`, `@` (`np.matmul`, `np.dot`), the functions `exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `abs`, `atan2`, `hypot` (and their NumPy ufuncs), and `wrap` given its gradient (and its Hessian at order 2), whose numbers are taken as exact, on quantities and on arrays (the rational rules computed exactly on integers; the others as a combination, with exact rational coefficients, of a few numbers such as e^x, sin x and cos x, x^y ln x, bounded by integers and tightened until both bounds of each output round to the same float; exact cases, such as a perfect square or a rational power, computed exactly), the structural operations on arrays, and `linalg.solve`, `inv` and `det` (computed exactly from the integer form of the matrix, `det` without an inverse); every other operation (correlated inputs, `wrap` without its derivatives, an output of `erf` or `erfc` whose bounds would not separate at 2^16 bits), a number that is not exactly a float (an integer beyond 2^53, a fraction, an extended-precision float), whatever the path (operators, NumPy ufuncs, arrays of numbers), and a matrix whose exact computation exceeds the budget of the mode raise `UncertifiedError` (a subclass of `NonFiniteError`); a number operand that is not finite, and an output beyond the largest float, raise `NonFiniteError`; the operations that both modes certify give the same bits in both; a value that is exactly 0 carries the sign that IEEE 754 gives to the operation on these operands, as in the default mode (the exclusive or of the signs for x·y, x/y, x/c and c/x; −0 for x**k and x**p at −0 when k or p is an odd positive integer, +0 for another exponent; sqrt(−0) = −0; f(±0) = ±0 for the odd functions `sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `asinh`, `atanh`, `erf`, `expm1`, `log1p`; atan2(±0, x > 0) = ±0 and at the origin as IEEE 754; the value given to `wrap`), and an output that underflows has the sign of its exact value; the exact zeros of the sharp, of the bias and of its breakdown, of `sum`, `mean` and `@` (as in NumPy) and of `linalg` are +0, by convention (they are sums of several terms; the default mode keeps −0 in `solve([[1]], [−0])`) | exact rationals (`fractions.Fraction`) rounded once: the rule of f(x, y) from its exact partial derivatives, term by term (sums and products of matrices as sums of such terms), Gaussian elimination for `solve` and `inv`, the expansion of det(a + tX) by rows for `det` (no inverse); the value of `log` by `decimal` at 320 digits; for the other functions and the powers, the value and the derivatives by `mpmath` at 1 500 bits, as exact fractions; exact cases (squares, rational powers, a power that falls halfway between two floats, log2 of 2^k, log10 of 10^k, points where a function is not differentiable) and outputs far below the smallest float (their sign); random operands in units from 2^-500 to 2^500 with a source shared by several of them, both orders, with and without the breakdown; a right-hand side that cancels (bias 2^-20, which the default mode loses); a product whose two floating-point terms lose 2^-104; the sign of each exact zero against the default mode and against IEEE 754 (`math.copysign`), the odd functions odd to the bit at 0, the sign continuous from −1e-300 through −5e-324 to −0 | bit for bit | `tests/test_g41_certified.py`, `tests/test_g41_certified_rules.py`, `tests/test_g41_certified_functions.py`, `tests/test_g41_signed_zeros.py` |
| G55 | Comparisons at a tie: an ordering comparison (`<`, `<=`, `>`, `>=`, hence `max`, `min`, `sorted`; scalars, arrays, NumPy's comparison ufuncs) of two operands of equal value that are not equal in the sense of `==` (their sharps or their biases differ, read at the tied pairs only, without arithmetic) gives a `TieWarning`; its result is unchanged (it compares the values) and the check never refuses a comparison (certified mode, overflows, NumPy arrays of numbers stored as objects); no warning without a tie, nor for operands equal in the sense of `==` (`max(x, x)`, `x <= x + 0`, an exact constant against a number), nor for `==` and `!=`; inside layer 3, which refuses the point of a corner of the function f itself, a tie met by the engine is compared on its two sides at the first order: a `TieWarning` when they differ (a coefficient Γ or a density, the map of an image, the nodes of a rule) or when the check cannot follow the function (a function of `math` inside `wrap`), silence when they agree (a plateau joined in C¹ or better, by a polynomial or by x^p, p > 1); the check is not counted in the evaluations. Shape functions: `np.ndim`, `np.shape` and `np.size` (axis `None` or an integer) read the shape of a `QuantityArray` | the cases of the review of 0.3.0 (`max(x, y)` at x = y, a quantity at 0 against 0, arrays), the certified mode and an overflow elsewhere in the array (no refusal), an object array of numbers, a coefficient Γ = max(x, 1/2) at 1/2, max(sin x, 0) through `wrap(math.sin)` (dimension 1, and the local bias of a box in dimension 2), and silent cases (plateaus joined in C² by x⁵ terms and by x^2.5, in C¹ by x^1.5; the count of a node at the joint) | exact (values of 0.3.0, bit for bit) | `tests/test_s23_ties_and_readings.py` |
| G56 | `wrap` without the gradient, `check` or `strict`: a corner of the function within the step, or a bend sharper than the step resolves (the jump of the one-sided differences, right minus left, does not shrink when the step is halved: \|J(h/2)\| > 0.75 \|J(h)\| and \|J(h/2)\| > 1e-3 of the scale of the gradient, one scale for all outputs) gives a `NumericalDerivativeWarning`, or a `NumericalDerivativeError` with `strict=True`, from the evaluations already made; the text says that the two cannot be told apart; the values are unchanged; silent on smooth functions whose curvature the step resolves, at such stationary points, on linear functions and on large curvatures | `max(x, y)` at x = y and `abs` at 0 (both orders); √(t² + 10⁻²⁴) at 0 (a bend below the step; silent with a step that resolves it); seven smooth cases | exact (values of 0.3.0, bit for bit) | `tests/test_s23_ties_and_readings.py` |
| G57 | `summary` at order 2: a `DegenerateFirstOrderWarning` when the first-order standard deviation √(s·Γ) is below √(2/n)·\|s·A_c\|, A_c the curvature part of the bias (the sum of the curvature terms with `bias_breakdown`; without it, the whole bias when no input of the model carries a declared bias, otherwise nothing is said) and n the number of error sources of the model; for Gaussian input errors, 2 (s·A_c)²/n is a lower bound of the variance ½ s² tr((C^½HC^½)²) of the second-order term that the first order leaves out (Cauchy–Schwarz on the eigenvalues); computed with an extended exponent and compared without squaring (no underflow, no overflow of the terms, of their sum or of the scale; a bound beyond the floats is still compared); the values are unchanged; silent at a constrained optimum (Γ ≠ 0) at the scales tested, for errors small against the curvature (300 inputs of std 0.1 summed in squares), at order 1, at scale 0, for a purely systematic error | cos and exp(−x²) at 0, x² at 0 (also with std 1e-100), arrays, curvature terms whose sum overflows, x² at 0.1 with 1 and 300 sources (either side of the bound); silent cases (x² − y² at scale 2, terms ±1e308) | exact (values of 0.3.0, bit for bit) | `tests/test_s23_ties_and_readings.py` |

## Layer 2: limits (`errorcalculus.limits`, provisional API)

Here a germ perturbs x into x̃ at the scale s, Δ = F(x̃) − F(x), and `emergence` computes E[Δ]/s and E[Δ²]/s by Gauss
quadrature or by sampling, then their limits as s → 0; `weak_limits` averages the brackets over a law of x (the four
biases, the energy, the weighted variances), and `finite_form`, `ou_semigroup` and `MehlerGauge` give the finite
forms of the Ornstein–Uhlenbeck semigroup and the three parametrisations of a Mehler coupling. The numbers G25–G40
are not consecutive (G41, the certified mode, belongs to layer 1).

| # | Guarantee | Oracle | Tolerance | Test file |
|---|---|---|---|---|
| G25 | The quotients converge at order 1 in s for a symmetric noise (normal, uniform, Mehler germ) and at order ½ for an asymmetric one (exponential): the fitted order of the last pair of scales is within 0.05 of the expected order, over s = 1e-2 … 1e-5 (1e-4 … 1e-7 for the exponential noise), on five functions, in one and two dimensions | sympy (derivatives and the expansion of the quotients) | 0.05 on the order | `tests/test_g25_emergence_order.py` |
| G26 | Extrapolated limits: \|Γ̂ − Γ\| ≤ 10 × `gamma_error` and \|Â − A\| ≤ 10 × `bias_error`, at the default scales (4 scales 1e-2/4^k; 6 for an expansion in √s), on six functions and six germs, and on tanh at 0.7 under the exponential noise; on symmetric noises the indicators are at most 1e-5; the extrapolation weights are those of Lagrange at 0, exact on polynomials in s (or √s) of the degree they allow; under quadrature, an extrapolation that differs from the extrapolations over fewer scales by more than max(10³, 3 R*) times the first-order Richardson error of the value at the smallest scale (R* the same ratio for a pure power t^(m−1) on the given scales: 195 on the default scales in s, so that the threshold stays 10³ there, 1 057 on the default scales in √s, 9 009 on four scales of ratio 10; an empirical criterion of stability, which does not prove the expansion invalid) is rejected, with a `LimitWarning`: the limit is that value, and its indicator covers both that value and the rejected extrapolation, never narrower than before (a moment of the germ infinite at the largest scales: exp under the exponential noise of standard deviation 12, exp(t²) under the normal one of standard deviation 8, once −3.4e38 and −1.7e18 without warning; increments lost at the smallest scales; a second moment rate of order s⁴, where the value at the smallest scale is the better one; a last difference small by cancellation, such as s(s³ − cs), is rejected for any finite threshold); remainders that the extrapolation reproduces exactly are kept (t + 100 t⁴ at ratio 10, Γ to 1e-12; ½ t² + 10³ t⁸; 2 + t⁵ on the default scales in √s); on 2 000 random exponential polynomials under four germs the ratio is at most 4.1 and nothing is rejected (measured); without a declared expansion, the indicator of the value at the smallest scale is \|d\|/(ρ^p − 1) when the observed order p is below 0.5 (the last difference \|d\| otherwise), so that it covers δ = s + s^1.25 and s + s^1.1 (once 1.9 and 5.1 times too small) | sympy; closed forms | 10 × the indicator | `tests/test_g26_extrapolation.py`, `tests/test_limits_audit_s11.py`, `tests/test_limits_first_release.py` |
| G27 | `weak_limits` on an Euler scheme (X_N = m_N + Σ b_k ξ_k under the additive, exponential and Mehler germs, φ = χ = x²): twice the energy at each scale equals its closed form (4(m² + v)v + 3v²ε², + 8εmc₃ + ε²(3v² + 6c₄), − v²ε²; c₃, c₄ the sums of cubes and fourth powers of the b_k) under quadrature at N = 3 (six dimensions, three germs) and N = 100 (reduced to one dimension; additive and Mehler), and within 4 standard errors by sampling (N = 100, exponential noise); the table of the worked example (ε = 0.2 and 0.05) to four decimals | closed forms, mpmath | 1e-12 relatively; 4 standard errors; four decimals | `tests/test_g27_g28_weak_limits_euler.py` |
| G28 | Twice the energy of x² under N(0, 1), E[(Δ(x²))²]/s, reaches its closed forms 4 + 3s (additive), 4 + 9s (exponential noise, E z⁴ = 9) and 4 − s (Mehler, quadratic gauge) at every scale, and the limit 4; the symmetric bias is exactly −energy | closed forms | 8e-12 per scale | `tests/test_g27_g28_weak_limits_euler.py` |
| G29 | `finite_form` on the normalised Hermite polynomials h_q (q = 1 … 6): ℰ_τ[h_q] = (1 − e^{−qτ/2})/τ for τ = 0.5, 0.1, 0.01 (and 1e-6, relative 1e-9), with any mean and standard deviation and in two dimensions; bilinear and symmetric (bit for bit), polarisation, ℰ_τ[e^{ax}] in closed form, increasing as τ decreases, at most ‖f‖²/τ, and ℰ_τ[T∘f] ≤ ℰ_τ[f] for T 1-Lipschitz; on \|x\| the quadrature is warned at τ ≥ 0.01 (not at τ ≤ 1e-3, where 20, 40 and 80 nodes agree on a value 0.4–1.4 % off: written in the docstring) and the sampling is within 4 standard errors of the closed form; a lost increment or a rounding that is not small against the value is warned (f = x at τ = 1e-40, and under N(10⁶, 1) at τ = 1e-24 and 1e-12), and in dimension 5 the rule that cannot be checked gives way to the sampling, with its standard error; `ou_semigroup`: P_τ h_q = e^{−qτ/2} h_q and P_τ e^{ax} in closed form | closed forms, mpmath | 1e-12 (relative); 1e-13 for `ou_semigroup` | `tests/test_g29_g30_finite_forms.py` |
| G30 | `MehlerGauge`: from the quadratic gauge s, the time τ and the noise variance η², the three parametrisations agree with their values in 80 digits within 4 units in the last place for τ, s and 1 − r (s from 1e-16 to 1.99), and 1 + τ/2 for r; composition adds the times (two couplings at s = 0.04: τ = 0.080811, quadratic gauge 0.0792); immutable; s outside (0, 2) refused | mpmath, 80 digits | 4 ulp; 1 + τ/2 ulp for r | `tests/test_g29_g30_finite_forms.py` |
| G31 | The four biases: for four pairs (φ, χ) under N(0, 1) and the additive, exponential and Mehler germs, the theoretical, practical, symmetric and singular limits and the energy agree with E[Ā[φ]χ], E[A̲[φ]χ], E[Ã[φ]χ], E[A\[φ]χ] (Bouleau's notation: Ā theoretical, A̲ practical) and ℰ[φ, χ] computed symbolically; symmetric = (theoretical + practical)/2 and energy = −symmetric at every scale; the Mehler germ is reversible (singular = 0 at every scale); the additive and Mehler germs have the same energy and different theoretical biases | sympy, mpmath | 1e-6; 10 × the indicator under the exponential noise | `tests/test_g31_g32_four_biases.py` |
| G32 | The empirical approximation of Glivenko–Cantelli, given as a black box, under the uniform law: at each scale the brackets are within 4 standard errors of their exact binomial values; without a declared expansion the limit retained is the value at n = 160, within 4 × `limit_stderrs` of the exact bracket at n = 160, and within 4 × `limit_stderrs` plus that known finite bias of the operators of the book (the empirical approximation converges at order 1 in 1/n); measured on 400 seeds: 400 of 400, \|z\| at most 3.34 over 1 600 comparisons | exact binomial sums | 4 standard errors; 4 × `limit_stderrs` (+ the finite bias, for the book) | `tests/test_g31_g32_four_biases.py` |
| G33 | At every scale, `square_bias_rate` − 2 F(x) `bias_rate` = `second_moment_rate` (the bias of F² contains the variance), for seven germs, discrete laws and a germ without noise included, under quadrature and under sampling (antithetic pairs, control variate, plain means: the control variate corrects every moment by the same regression, so that the identity still holds) | algebraic identity | 1e-12 of max F(x̃)²/s | `tests/test_g33_square_bias_identity.py`, `tests/test_limits_sampling.py` |
| G34 | Under sampling, with the same draws at every scale: the standard error of `bias_rate` is constant in s with antithetic pairs or the control variate (ratio in [0.9, 1.1] between s = 1e-4 and 1e-6) and grows as 1/√s with plain means (slope −0.5 ± 0.05); that of `second_moment_rate` is constant in every case | closed forms | 0.1 on the ratio; 0.05 on the slope | `tests/test_limits_sampling.py` |
| G35 | Standard errors calibrated at the smallest number of samples admitted (400 for the symmetric laws of the library, 10⁴ otherwise): over 400 seeds, the z-scores of `bias_rate` and `second_moment_rate` at each scale against their exact values (F = exp, closed forms of the moment generating functions) have a standard deviation in [0.85, 1.15] and a mean in [−0.25, 0.25], under the normal and uniform noises with pairs, the normal noise with the control variate and with plain means, and the exponential noise with the control variate (measured: 0.96 to 1.09; −0.21 to +0.07); this holds for `emergence`: for the averaged brackets of `weak_limits` at the smallest number of draws, the calibration fails on test functions with a heavy tail under the law (see "Layer 2: sampling" below) | closed forms, mpmath | 0.15 on the standard deviation, 0.25 on the mean | `tests/test_limits_sampling.py` |
| G36 | An order that the values do not resolve is reported as such (`resolved=False`, `order=None`), with its reason: `"below rounding"`, `"noise"`, `"sign change"` or `"constant"`; exact power laws give their exponent | constructed cases | exact; 1e-9 on the exponent | `tests/test_g36_order_not_resolved.py` |
| G37 | Rounding: the error of `bias_rate` against the same quadrature in extended precision is at most 4 × `rounding`, for s = 1e-14 … 1e-9, on functions evaluated with one rounding (exp at 0.3 and −2, sin at 1000π + 0.3, x − 10⁶), with the normal, exponential and Mehler germs; a `LimitWarning` when the rounding dominates the differences, and none on regular cases at the default scales | mpmath, 50 digits | 4 × `rounding` | `tests/test_g37_rounding.py` |
| G38 | `RandomFunction`: with common randomness, the error along a path (`estimand="path"`) and that of the mean function (`"mean"`, the product of two differences at independent ω, kept when negative) reach their limits (F = x + ω sin 3x at 0.3: 1 + 9 cos² 0.9 and 1) within 4 indicators, under pairs, control and plain means; a simulator that does not reproduce itself is refused (`GermError`), and the quadrature too (`InputError`) | closed forms | 4 × the indicator | `tests/test_g38_random_function.py` |
| G39 | `check_germ`: "weakly random" for a shift s·b, s·sin x and a noise of order s; "strongly random" for the additive (one and two dimensions), Mehler and exponential germs and for the empirical approximation of Glivenko–Cantelli given as a black box (`Germ.from_sampler`); "negligible" for germs whose drift and variance both vanish faster than s (δ ≡ 0 without noise, with a noise and as a black box; δ = s², s^1.5, 0.7 s² + 0.3 s z, 0.7 s² + 0.3 s^1.5 z, 0.3 s^0.8 z; s·sin x and an additive germ of standard deviation \|x\| at x = 0), with the regime at the observed gauge in a note (weakly random for 0.7 s² + 0.3 s^1.5 z and s², strongly random for 0.7 s² + 0.3 s z and 0.3 s^0.8 z); a variance that decreases at an order between 0.1 and 0.5 is read as strongly random and said in a note (0.5 s + 0.3 s^0.6 z); `table()` prints the regime and the notes; "weakly random", not "negligible", for a drift with a small non-zero limit (δ = 0.01 s + s^1.5, 0.01 s + 100 s², 0.01 s + s^1.5 + 0.3 s z), the drift limit being 0 only within a decision radius (`drift_limit_radius`) that includes the gap between the Richardson step at the smallest scales and the same step one scale earlier, at the order fitted without the smallest scale; "not resolved" when these two steps disagree (δ = s(a + s + 100 s²), a = −2.8e-5, on the default scales; weakly random on scales 256 times smaller) or with three scales only; under sampling "negligible" means a drift limit not distinguished from 0 at that radius (about 4 standard errors): for δ = b s + 0.3 s z given as a black box with 10⁴ draws (radius 0.012), measured on 400 seeds, negligible 400 times at b = 0 and b = 0.003, 393 at b = 0.006, 198 at b = 0.012, 7 at b = 0.018, 0 at b = 0.024, weakly random 398 times at b = 0.01 with 4·10⁴ draws, and \|`drift_limit` − b\| ≤ `drift_limit_radius` on every seed at every b; "not resolved" for a graduation of step 0.4/2^k at x = 0.77, 0.3 and 1/3 (its drift diverges: (T1) refuses it, although at 1/3 the second moment is constant), for a drift that oscillates in log s and is constant on the first sequence of scales (δ = s·(1 + ½ sin(2π log₄(s/0.01))): the second sequence, × 0.618, refuses it, and the first alone would not), for a coordinate of the drift that diverges in two dimensions (0.001/√s beside a converging one), for a germ that is not local (a jump of size 1 with probability s: (T3) not seen), and for increments lost in x + increment (additive germ at x = 1e16, a shift 1e-14·s at 0.4), with a `LimitWarning`; no false "not resolved" in two dimensions with draws that are not common between scales; the same graduation has an averaged limit: under X ~ N(0, 1) and s = a²/12, `weak_limits` gives 2ℰ[x²] = 4 within the indicator | constructed cases | exact (regime) on the reference cases and seeds; 400 of 400 seeds measured for the sampled cases; the indicator | `tests/test_g39_check_germ.py`, `tests/test_g39_negligible_regime.py`, `tests/test_limits_sampling_edges.py`, `tests/test_weak_limits_api.py`, `tests/test_limits_audit_s11.py`, `tests/test_limits_first_release.py` |
| G40 | Bridge with layer 1: for the germ of `Germ.from_inputs(inputs)`, Γ and A of `emergence` agree with those of the quantity computed by the engine within 10 × the indicators (biased, correlated, array and first-order inputs); `compare_methods` is unchanged, bit for bit, against references computed by version 0.1.4; under sampling, the fields of `ScaleResult` are recomputed from `plus`, `minus` and `scale` (pairs) and from `samples` and `noise` (control, plain means) | the engine of layer 1; stored references; recomputation | 10 × the indicator; bit for bit; 1e-12 | `tests/test_g40_bridge.py`, `tests/test_limits_sampling.py` |

The arguments, the laws, the germs and the result objects of layer 2 are checked by `tests/test_limits_api.py` and `tests/test_weak_limits_api.py`; the edge cases of the averaged limits and of the finite forms (functions with a corner under quadrature, warned by their order; rules that cannot be checked; the Gauss–Laguerre rule beyond 180 nodes, refused; pickling; functions that change their argument) by `tests/test_weak_limits_edges.py`; the
rounding warnings (silent on a constant function and on regular cases, the same under a change of unit of x or of F)
by `tests/test_limits_rounding_warnings.py`; the edge cases of the sampling estimators by
`tests/test_limits_sampling_edges.py`.

The API itself (the public names, the exception hierarchy) is checked by `tests/test_api_names.py`, and the contract
of `compare_methods` (arguments, refusals, first order, inputs without error, results) by `tests/test_compare_api.py`.

## Layer 3: error structures (`errorcalculus.structures`, `errorcalculus.symbolic`, provisional API)

An error structure is a law P with its carré du champ Γ; its generator A is deduced. The guarantees are of three
kinds: **T**, a theorem under stated hypotheses (cited), tested on a corpus; **I**, a property of the implementation
(the same code path); **C**, a success measured on a stated corpus. The oracles do not use the module: closed forms,
sympy outside the module, derivatives by hand; a comparison with another path of the same engine is called a
consistency. The statuses `"checked"`, `"not established"`, `"declared"` and `"by construction"` are those of
{doc}`api`: "checked" is a numerical check, not a proof.

| # | Kind | Guarantee | Oracle | Tolerance | Test file |
|---|---|---|---|---|---|
| G42 | T | `ornstein_uhlenbeck(mean=m, std=σ, gamma=γ)`: Γ and the bias at a point (Bouleau 2003, Example III.2, p. 34: Af = ½f″ − ½x f′); the drift −(γ/σ²)(x − m)/2; the energy of the normalised Hermite polynomials He_q((x − m)/σ)/√q! is γq/(2σ²), q = 1 … 6; the semigroup is Mehler's formula on e^{λx} and on the Hermite polynomials; `semigroup` and `limits.ou_semigroup(…, mean, std)` agree bit for bit (I) | closed forms, sympy | 1e-14 to 1e-13; 1e-12 on the semigroup; bit for bit | `tests/test_g42_ornstein_uhlenbeck.py`, `tests/test_m8_ou_semigroup_mean_std.py` |
| G43 | T | `from_density(p, c, support=…)`: the drift b = (1/2p) div(p c) on one-dimensional densities and on boxes in dimension 2 with cross terms and a non-constant p; Γ symmetric and semidefinite; invariant under p ↦ λp | sympy outside the module | 1e-12 of the scale of the terms | `tests/test_g43_from_density.py`, `tests/test_structures_dim2.py` |
| G44 | T | `check_generator(f, g)`: −ℰ(f, g) = H − B + J, with H = E[ℒf·g], B the outgoing boundary part (½[p c f′ g] at the ends; ½∮ p g nᵀc∇f on a box) and J the singular part at the declared kinks (½ p c [f′] g); the uniform law with Γ = u′² and f = g = x: (ℰ, H, B) = (½, 0, ½); with f = g = x²/2 − x³/3, whose derivative vanishes at both ends: (1/60, −1/60, 0); Jacobi structures, for the witnesses f = x and x² (p c → 0 and f′ bounded at the ends): no boundary part (it is not so for every f of finite energy: under Beta(½, 2), f = √x and g = 1 give the boundary part −3/16, and B = −(3/16) g(0) in general); a call at the strike under the lognormal structure (s₀ = K = 100, σ = 0.2, t = 1, r = 0.02) with g = 1: J = 10/√(2π) exactly, and the naive bias E[1_{x>K} ℒf] = −10/√(2π); the conormal boundary part on a square with cross terms | closed forms, sympy | 1e-11 relatively; the gap within the scale of the terms | `tests/test_g44_check_generator.py`, `tests/test_structures_dim2.py` |
| G45 | T | `from_drift(c, a)`: the three conditions of the corrected lemma ({doc}`choosing-gamma-and-a`); admissible cases (Ornstein–Uhlenbeck by its drift; c = 1 + x², a = −x) give a structure whose drift is a; the counterexample c = e^{x²}, a = −x e^{x²} is built with a `StructureWarning`, leaves `drift_in_L2` "not established" and refuses `bias` of the coordinate, naming the condition; an oscillating counterexample is refused either at construction (`StructureError`, the normalisation or the potential not resolved) or by `bias`; a density that cannot be normalised is refused | sympy; closed forms | 1e-12; exact (statuses) | `tests/test_g45_from_drift.py`, `tests/test_g49_bridge.py` |
| G46 | T | Images by a diffeomorphism onto a box (`image(func, inverse=…)`): the density, Γ and the drift of the image are those of the second-order rule, increasing or decreasing; the image of N(0, 1) by exp at y = 2 (c = 4, a = 1 − log 2), and of Beta(2, 3) by 1/(1 + x) (decreasing); the image by exp agrees with `lognormal`; a shear of a Gaussian product in dimension 2; the domain is transported | sympy | 1e-13 to 1e-12 | `tests/test_structures_images.py` |
| G47 | T | Images by finitely many branches (`branches=…`): Γ of the image is the conditional mean of Γ: Bouleau 2003, Example IV.2, p. 53–54 (min and max − min of two Exp(1), with g = 1 and with h = 1 + x²); \|x\| under N(0, 1): Γ_X[I] = 1, a = −y/2, ℒy² = 1 − y², and \|x\| itself not established in the domain of the source; the affine image of a Gaussian product (one row) | closed forms, sympy | 1e-13 to 1e-12 | `tests/test_structures_images.py` |
| G48 | T | Products (Bouleau 2003, § IV.2, p. 56–59): Γ = Σ wₙ Γₙ; the energy by sections (ℰ[fg] = w₁ℰ₁[f]E[g²] + w₂E[f²]ℰ₂[g]); the local bias on tensors; weights kept through `scaled` and nesting, nested products flattened | closed forms | 1e-13 | `tests/test_g48_products.py` |
| G49 | I + C | Bridge with layer 1: `bias_operator()` applies `gamma` and `local_bias` bit for bit (the same routine): it needs the coordinates in the domain at its construction, and does not check the domain of each function it is applied to (`apply(abs, at=[1.0])` gives the interior expression −0.5 under N(0, 1), where `bias(abs, kinks=(0,))` refuses); `inputs(model, at=…)` gives inputs whose Γ and A are the pointwise values (the test xy); refusals: a coordinate outside the domain of the generator, order 1 without `first_order=True`, a certified model; a failure leaves the model unchanged | closed forms; layer 1 | bit for bit; 1e-13 | `tests/test_g49_bridge.py` |
| G50 | T + C | Bridge with layer 2: the tangent germ of a structure gives back Γ and the local bias through `emergence`; `weak_limits` gives the four limits on cases in the domain; outside the domain (uniform law, Γ constant, f = x) under an external additive germ the four limits are (0, −1, −½, ½); a germ off the support is refused | Gaussian moments, closed forms | as G40; exact | `tests/test_structures_germ.py` |
| G51 | T | Diagnostics of closability: `hamza_report` reads the exponent α of a zero of p·c, \|x − x₀\|^α: "regular" for α < 1, "not regular" for α ≥ 1 (Bouleau 2003, Definition III.20, Proposition III.21, p. 46), and "indeterminate" when the exponent read is close to 1 without being recognised as 1 (the tests: α = 0.9995, 0.9999995, 1.0000005 and 1.0005, pure powers; α = 1 itself is "not regular"); \|x\| log^β(1/\|x\|) is "indeterminate"; statements are conditional, never a verdict; `FormEvaluation` along the sequences of Examples III.26 and III.27 (p. 48–49) in closed form | closed forms | 1e-6 on the exponent; exact (statuses) | `tests/test_g51_diagnostics.py`, `tests/test_g51_diagnostics2.py` |
| G52 | T | `symbolic`: Γ and the local bias of xy (Γ = 84, ℒ = 2 at the test point, Γ[xy, x − y] = −7); `to_numeric()` agrees with `from_density`; the conditions of every argument are collected before any cancellation; `equal` is `True` only on a proof; outside its closed list of functions the tracer raises `SymbolicTraceError` | derivatives by hand; an independent numerical oracle | 1e-13 | `tests/test_g52_symbolic.py`, `tests/test_g52_symbolic_review*.py` |
| G53 | I | Named refusals on constructed cases: a Dirac law with Γ ≠ 0, laws with atoms, Γ negative, `uniform` without `gamma`, a support empty or infinite where a box is needed, kinks outside the support or unsorted; no public name gives a verdict of closability. Finite evaluations of a callable do not decide its positivity, its continuity or the shape of its support: what is not recognised is "not established" or declared, with no promise of exhaustive detection | constructed cases | exact | `tests/test_g53_structure_refusals.py` |
| G54 | I | Layers 1 and 2 are unchanged bit for bit by layer 3 (fingerprints of 0.2.1 replayed on two processors, AVX-512 and AVX2); `import errorcalculus` imports neither sympy nor `errorcalculus.symbolic` | stored fingerprints | bit for bit | `tests/test_g52_symbolic.py` (import); fingerprints outside the suite |
| G58 | I | Readings of 0.3.1, no value changed: the detail of `regular_ends` says "probably not regular (by the probes p·c ~ K·dist^α with α ≥ 1, so ∫ dx/(p c) = ∞ near this end), treated here as regular" for an estimated exponent 1 ≤ α < 1.5 when p c has no positive limit at the end (the classing is that of 0.3.0, the flux condition imposed there holds for every function of the domain of the generator); an energy by sampling in dimension 1 with N ≥ 400 draws whose terms seem to have a heavy tail at a finite end (Hill's estimator on the √N largest below 1.5, those draws all in the decile nearest to that end, and terms that keep growing at points between the nearest draw and that end, or cannot be computed there) gives a `StructureWarning` and says so in its `message` (the end of the law sampled: for an image, of its source); silent on bounded terms, on tails that come from an infinite end or from two ends at once, below 400 draws | the energy of Bertrand's chord (infinite) under two parametrisations and two seeds; bounded terms near an end (−1/(x + δ), and −1/(x + 0.1) + x^1.5, under the density 2x); √x (finite energy, infinite variance: reported); √x and the chord written with a branch that gives 0 at the end (still reported); Ornstein–Uhlenbeck with x², x³, x⁴, sin; the polar ends of exponents 0.5, 1, 1.25, 1.5; an end with a positive limit of p c, and an exponent just below 1 | exact (statuses, classing); 1e-12 (estimates) | `tests/test_s23_structures_readings.py` |

The edge cases found by reviews are kept as tests: `tests/test_review_replays.py`, `tests/test_structures_review*.py`,
`tests/test_structures_thresholds*.py`, `tests/test_s19_audit*.py`, `tests/test_s20_*.py`.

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
  and kinks, and can miss other errors. A corner farther from the point than the step is not seen (nor needs to be);
  a smooth bend much sharper than the step is reported as a possible corner (G56: the evaluations cannot tell them
  apart), so `strict=True` refuses it; a corner whose jump is small against the largest output or gradient of the
  function (an offset of 10⁶, another output in larger units) is not seen, since one scale serves all outputs.
  The derivatives given (`gradient`, `hessian`) are trusted: they are never compared with `func`; `check` and
  `strict` concern the numerical derivatives only.
- **Warnings of 0.3.1** (G55–G58) are diagnostics, not proofs. The tie warning reads the nominal values: two values
  that differ by a rounding are not a tie for it; its figure ε/√π holds for two independent centred Gaussian errors
  (two errors ±ε of Rademacher give ε/2, and differences of bias alone give a shift of the order of the bias). The
  warning of `summary` uses a lower bound valid for Gaussian input errors (the variance of a quadratic term depends on
  the fourth moments), weakened by the number n of sources of the model; it says nothing when a declared input bias
  cannot be told from the curvature (a model with a biased input, without `bias_breakdown`), nor at a saddle where
  both Γ and A vanish (xy at (0, 0)). The heavy-tail warning of an energy by sampling misses an infinite energy that
  comes from an infinite end (e^{x²/4} under Ornstein–Uhlenbeck: about 2.0 ± 0.5 from 10⁴ draws and 4.0 ± 0.4 from
  10⁶, with no warning, where the quadrature says "not established"), an infinite energy that comes from two finite
  ends at once (√(x(1 − x)) under the uniform law: about 2.0 ± 0.25, no warning), a tail exponent between 1.5 and 2
  (finite energy, infinite variance), products of structures, and fewer than 400 draws; its exponent is an estimate at
  the depth of the sample, and its end is that of the law sampled (the source of an image). In layer 3, a tie is
  compared on its two sides at the first order, not at the second, and not at an end of the support.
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
  not known, and an output whose bounds do not separate at 2^16 bits raises `UncertifiedError` (none is known). An
  output far below the smallest float is 0 with the sign of its exact value; when its terms have opposite signs and
  the largest of them lies below 2^-(2^19), that sign is not decided and the operation raises `UncertifiedError`
  (the bias of `tanh` at \|x\| beyond about 1.8·10^5, at order 2 with an error). A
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
- **Layer 2: the Mehler germ far from its mean.** The germ of `mehler` moves x by −s(x − m)/2 (quadratic gauge)
  before it adds its noise σ√s z, so that the quotients expand in powers of s·(x − m), not of s alone. When that drift
  is not small beside the noise, the quotients are those of F away from x; if F is close to a polynomial there, they
  are close to a polynomial in s, the extrapolation is stable, and Γ and A come out wrong with small indicators (in
  development, before the warning below: A wrong by 6 % to 1 400 % with an indicator below |A| in 77 of 772 cases at
  |x − m| ≥ 10⁶ σ, without any warning). `emergence` therefore warns when, at the largest scale, s·(x − m)²/σ² > 1 on
  a coordinate (|x − m| > 10 σ on the default scales); the values are unchanged. Measured against mpmath on 479 196
  estimates (random compositions F(X) = f₀(x₀ + (X − x)/λ) with λ/σ = 0.1, 1 and 10, |x − m|/σ = 1 … 10⁸, three
  pairs (m, σ), both gauges, at the default scales and at s = 1e-2 … 1e-5): no result outside its indicator by more
  than 1e-4 relative, with an indicator below its value, was left without a warning; above the threshold, about two
  thirds of the results warned were in fact within their indicators (and about half had no other warning). The
  threshold is empirical, and it does not see the length over which F varies (see the scales of `emergence`). Both
  sets of scales start at 1e-2, so these measurements test the threshold at |x − m| = 10 σ only (errors above 1e-4
  appear at 32 σ for λ = 0.1 σ, above 1 % at 100 σ). A second battery (0.2.1) tests it at other largest scales: the
  same compositions on 1 954 830 estimates, with largest scales 1e-1, 1e-2, 1e-3 and 1e-4 (four scales of ratio 4 or
  10) and points placed by s·(x − m)²/σ² = 0.01 … 1 000. The warning was given exactly when that number exceeds 1.
  Below it, the results left without a warning, with an error above their indicator and above 1e-4 relative, were all
  at λ = 0.1 σ: for largest scales of 1e-2 and below, by at most 1.18 times their indicator (one of them already
  so at x = m); for a largest scale of 1e-1, by up to 15 times, at every distance from the mean, because the noise σ√s is
  there three times λ and F is not resolved by these scales, drift or not. With λ ≥ σ there were none, at any of the
  four largest scales. A threshold of 3 would have left errors of up to 76 % without a warning (largest scale 1e-2,
  λ = 0.1 σ, where the drift warning was the only one), so the threshold stays at 1. The first errors above 1e-4
  without a warning at λ = σ appear at s·(x − m)²/σ² = 1.5 to 7 for a largest scale of 1e-1, 30 to 100 for 1e-2, 100
  for 1e-3, and none was observed up to 1 000 for 1e-4: the form in s·(x − m)² is cautious toward small scales. It rests on the
  expansion (the drift enters Γ as σ²F′²·s(x − m)²/(4σ²)) and on the reduced scales: on scales with
  s·(x − m)²/σ² = 1/2 at the largest (12 000 estimates, |x − m|/σ = 10 … 10⁸, λ = σ), Γ and A were within their
  indicators in every case; beyond |x − m| ≈ 10³ σ the rounding warnings say that digits are lost, and from 10⁷ σ on
  the noise itself is lost in x + increment.
  A point many σ away from the mean usually means that `mean` and `std` do not describe the law of x.
- **Layer 2: `weak_limits` under a Mehler germ far from the law of X.** At each point y of the law the germ moves by
  −s(y − m)/2, so that a `law` with mass many σ away from the mean of the germ is exposed to the same failure. Measured
  against the exact averaged limits of random combinations of exponentials (313 792 estimates; laws N(μ, τ²) with
  |μ − m|/σ = 0 … 10⁶ and τ/σ = 0.1 … 100, functions varying over 0.3 to 3 τ, both gauges, quadrature and
  sampling): in 0.2.0, without any warning, the biases and the energy came out wrong beyond 1e-4 relative from
  |μ − m| = 32 σ and beyond 1 % from 100 σ, with indicators below their values. Since 0.2.1 `weak_limits` warns when
  the germ comes from `mehler` and s·E[(X − m)²]/σ² > 1 at the largest scale on a coordinate (E by the rule of the
  law under quadrature, estimated on the draws under sampling; the same number as in `emergence` for a law of one
  point); the values are unchanged. On those measurements, no wrong result under quadrature was left without a
  warning; under sampling, 56 were, all for the fastest functions (0.3 τ), whose exponential tails the draws do not
  see (see sampling below), not the drift. The cost: under quadrature, about nine in ten of the results warned were
  within their indicators. The second moment, not the mean, is checked, because a law with two modes far on either
  side of m (mean m) fails the same way (measured: biases wrong by up to 73 % without any warning in 0.2.0, warned
  since). The
  check is a precaution, not a bound, and it does not see the length over which φ and χ vary: (i) a small mass very
  far away can carry the brackets while the second moment stays below 1 (measured on discrete laws with
  s·E[(X − m)²]/σ² = 0.3 to 0.99: results wrong by up to 800 %, and by up to 85 times their indicators, without any
  warning, when φ or χ grow toward that mass; about 3 indicators at most for bounded functions); (ii) under
  sampling, draws that miss such a mass do not see it at all; (iii) the check is made coordinate by coordinate, as in
  `emergence` (along a diagonal in dimension d the drift can be up to d times larger); (iv) for a wide normal law
  centred on m (τ = 10 σ and more) no failure due to the drift was measured: the warning is then a precaution. The
  threshold 1 is that of `emergence`: under quadrature these measurements do not separate 1 from 3 or 10, under
  sampling 3 would have left nearly twice as many wrong results without a warning (104 instead of 56).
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
  error of the bias grows as 1/√s. The averaged brackets of `weak_limits` under sampling, at the smallest number of
  draws admitted, have calibrated standard errors only when the brackets have light enough tails under the law of x.
  Measured on 40 pairs (φ, χ) of random exponential polynomials under N(0, 1), 400 seeds each, in five
  configurations (normal, uniform and Mehler germs with antithetic pairs and the exponential noise integrated for
  each draw, all at 400 draws; a normal noise given by a sampler, with plain means, at 10⁴): the z-scores of the
  energy had a standard deviation in [0.85, 1.15] and a mean in [−0.25, 0.25] at every scale and in every
  configuration for 28 pairs of 40. The others are products of exponentials with real exponents (such as
  e^{0.73x}·e^{0.8x}), whose brackets have a heavy tail at 400 draws: their standard errors are underestimated, at
  every scale (standard deviation of the z-scores up to 1.29 for the energy and about 1.55 for the theoretical bias).
  Over all brackets but the fourth moment (whose standard error is not calibrated), 93.5 % of the (pair,
  configuration, bracket, scale) were within that band, and for each pair, configuration and bracket the limit was
  within 4 indicators on at least 94.7 % of the seeds (99.9 % on average).
  For such functions, use more draws than the minimum. For a given seed, the results are reproducible on one machine; between processors
  (AVX-512 and AVX2 measured) they differ in the last digits (at most 1e-12 relative on Γ, more on a bias near 0),
  with the same kept extrapolations, warnings and regimes.
- **Layer 2: regimes of `check_germ`** are numerical diagnostics on the scales and draws given, not proofs. A drift
  limit is called 0 within a decision radius (`drift_limit_radius`: 4 times the rounding and the standard error of
  the Richardson step, plus the gap between two Richardson steps), which is not a bound; under sampling, "negligible"
  does not exclude a drift below that radius (about 4σ/√n for a noise σ·s and n draws). The threshold 0.5 on the
  order of Var δ/s is sharp: a germ whose variance is of order exactly 0.5 (δ = 0.3 s^0.75 z) has its regime set by the sign
  of a rounding error of the fitted order (negligible under quadrature, strongly random under sampling).
- **Layer 2: a provisional API.** `errorcalculus.limits` is published for the first time: until the API review
  announced for 1.0, a minor version may change exception types for unsupported combinations, default values, the
  strings of `method`, which conditions are notes and which are warnings, and the thresholds of `check_germ` and of
  the rejection of an extrapolation (with a migration note in the changelog). Germs are not picklable in this version
  (the factories, `Germ.from_inputs` and `Germ.from_sampler` hold closures): to use separate processes, pass the
  parameters and the seed, and rebuild the germ in each process.
- **Layer 3: numerical checks are not proofs.** A status "checked" says that a quadrature agreed with its own check
  within its tolerance; "not established" says that a check did not conclude, not that the property fails. The
  closability of a pre-structure given by the user, a hypothesis "declared", the exhaustiveness of the branches of an
  image, a conditional expectation outside the cases with branches, and the accuracy of a quadrature beyond its
  estimated error are not guaranteed.
- **Layer 3: what a rule with fixed nodes does not see.** A feature of f narrower than the spacing of the nodes can
  stay unseen by every check: a layer such as exp(−x²/(2·10⁻⁶)) is seen by no rule of a few dozen nodes, and a
  change of f smaller than 10⁻⁶ of the range of f at the nodes is not looked for. A jump of f between two nodes is
  looked for by the trapezoid and the trapezoid corrected by Hermite (an heuristic): a jump can still hide under both
  margins (measured: x⁵ + 0.00016·[x > 0.1] under the uniform law on [−1, 1] is "checked" with 16 nodes, and not with
  12 or 24). A kink that no node separates, and whose mass vanishes against the test functions 1 and the centred
  coordinate, is not seen either: declare it with `kinks=`.
- **Layer 3: a branch decided at a tie.** At a point where a function written with comparisons (`x if x >= 0 else
  -x`, a plateau joined by a polynomial) decides a branch at a tie, the two sides are compared along one fixed
  direction, on jets of order 2, within 2⁶ times a running bound of their rounding (first order; each partial
  derivative computed by its own formula, see the changelog of 0.3): the pieces that meet the point along other
  directions are not examined; a kink smaller than the rounding of the jets (after a cancellation of much larger
  terms, as 1e15·x − 1e15·x + |x|) is not seen; the error that a third derivative would carry into the Hessian is not
  followed; a function that does not run on these jets is not checked there. A component whose value or bound is not
  finite (an intermediate that overflows, a denominator that its own error may reach) resolves nothing, and the point
  is refused even when the two sides agree; since the bound is counted in units of rounding, it overflows for components
  or intermediates beyond about 10³⁰⁶, so that a smooth function written by branches at such scales is refused at a
  tie.
- **Layer 3: cost.** The pointwise Γ and local bias run the function once more on jets when it compares a quantity
  that depends on the point (measured: about 14 µs for Γ of x², 60 µs on a product of two structures, 100 to 230 µs
  at a tie, about 0.9 ms at a tie on a product of two structures; ×1.3 to ×2.3 against the engine alone).
- **Layer 3: a provisional API.** `errorcalculus.structures` and `errorcalculus.symbolic` are published for the
  first time: until the API review announced for 1.0, a minor version may change defaults, tolerances, the strings of
  statuses and of methods, and the exception raised for an unsupported combination, with a migration note.
