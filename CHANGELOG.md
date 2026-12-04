# Changelog

All notable changes are listed here. The 0.x series has no stable API: a minor version may change names and
signatures, and says so below.

## Unreleased

## 0.1.4 — 2026-12-04

### Fixed

- Extreme scales: an intermediate result of the propagation that underflowed or overflowed could make a sharp, a bias,
  its split or a reading wrong without an error, although the exact result was a normal number. This came from
  products of more than two factors whose partial product left the floating-point range before the last factor
  brought it back: ½ f″ Γ with a squared sharp below 2^-1022 (`sqrt`, `log` with standard deviations near 2^-540),
  a derivative below or above the range (`log`, `atan`, `asinh` of 2^600; `tanh` beyond 355; `exp` below −708;
  `erf`, `erfc` beyond 26; `1/y`, `x/y`, `hypot`, `atan2`, `x ** p`, `b ** y` with arguments far from 1), a second
  derivative whose half is subnormal (`sin`, `asin`, `sinh`, `erf` of a subnormal number; `exp` near −708, by one
  unit in the last place), the cross term of the curvature, a right-hand side of `linalg.solve` 2^1000 times smaller
  than its row, the sharp, the curvature and the bias of `linalg.det` far from the entries of the matrix
  (`det([[x]])` returned a standard deviation 0 for x = 2^1000 ± 2^-70), `wrap` with a squared sharp below the
  range, `q / c` with 1/c outside the normal range, `summary` when Γ itself is out of range, and
  `correlation_matrix` of quantities with standard deviations below 2^-540 (nan or wrong). Such products are now
  formed with an extended exponent (the mantissas multiplied, one rounding per factor, and the exponents added), or
  the rows, columns and slices of a matrix are scaled by exact powers of 2. Where such products are summed, they are
  formed exactly (integers) and the sum is rounded once: two rounded products c·v and h·h (c, v, h near 2^550) can be
  equal while c v − h² = −2^996. Their factors are kept exact up to that sum: the forms Γ (σ² = (1 + 2^-52)² 2^1100
  in the bias of `log`; in its split, the curvature of each source summed with its linear part), the traces and
  curvatures of the slices of `linalg.det` computed in rational arithmetic, and, once a sum of `wrap` takes this path,
  every product in it, also those whose rounded value is a float.
- The same class, where the terms of one sum lie at very different scales: Γ, the covariance matrix, `summary` and
  the bias when they are normal sums of products that underflowed one by one (many sources with standard deviations
  near 2^-517); a bias whose large terms cancel exactly (x / y with biases 2^600 on both operands); a sharp whose
  entries span more than the floating-point range (`wrap` with x♯ = (2^1000, 2^-400), the slice of a `det` with
  entries 2^600 and 2^-600, a column of `solve` with entries 1 and 2^-1100 after the scaling of the rows); the cross
  term of the curvature when it underflows to 0; and a second derivative of `x ** y` that underflows to 0 (x = 2^300,
  y = −2). Extended sums and squares are now exact (integers) and rounded once; a slice of the sharp of `det` out of
  range is computed in exact rational arithmetic (from the inverse of the equilibrated matrix, as computed), since its
  curvature ½(tr² − tr(PP)) cancels; a column of the right-hand side of `solve` out of range is summed exactly row by
  row, then split by linearity into bands of 2^1000, each solved with its own scaling.
- `linalg.solve` and `inv`: the factorisation of the equilibrated matrix has its own pivots, and an entry of that
  matrix far below its row can underflow; for a matrix and a right-hand side whose entries span much of the range, a
  component of the solution (its value as well as its error) could then lose its digits without an error, as could
  the sharp and the curvature of a solution below the range (x = 2^-1600 with a curvature of 2^-800). Each solve is now
  checked by its componentwise backward error, computed from the entries of the matrix as given; where it exceeds
  2^-30 (never for ordinary inputs), the solution is refined from an exact residual (the iterative refinement of
  LAPACK's xGERFS), with the exact inverse up to order 8, and kept as mantissas and exponents for the terms formed from
  it. A solution that does not settle raises `NonFiniteError`.
- `wrap`: terms of the bias that overflow and cancel (g_i A[x_i], or ½ H_ij Γ[x_i, x_j] with H and Γ each in range)
  raised `ValueError` from the float sum; they are now summed with their exponents. `correlation_matrix`: a covariance
  whose products of sharps underflow, between errors of normal size, gave a correlation 0 instead of a normal one.
  A dense cancellation of biases formed with extended exponents no longer emits a NumPy warning on the way.
- `linalg.det`: a product of the trace, an entry of the inverse of the equilibrated matrix times a scaled sharp,
  underflowed although both factors were normal (det [[2^500, 2^-100], [z, 2^500]] gave a standard deviation and a
  bias 0 instead of 2^-100); such slices are now shifted, or computed exactly. `correlation_matrix` and
  `QuantityArray.cov()`: a normal sum of products that underflowed one by one is recomputed exactly, as in
  `covariance_matrix` (an error of 2048 units in the last place at 2^-1022). `summary`: a standard deviation whose
  norm overflows while s·Γ is normal is computed from the extended variance (0.1.3 refused it), and so is one whose
  norm was rounded as a subnormal number before the scale brought it back (an error of 15 %).
- `linalg.solve`: the backward error of a column whose right-hand side cancels (a bias [2^600, −1] formed from terms
  of 2^1000) is measured against the right-hand side as formed, not against the sum of the absolute values of its
  terms, which accepted a backward error of 1 (a bias −2^-1000 instead of −2^-600). `linalg.det`: a slice whose
  products of the trace, or of tr(PP) in the curvature, underflow, although its entries and those of the inverse of
  the equilibrated matrix are normal, is computed exactly (a bias 0 instead of −2^-400, or of 2^-200).
- A normal sum of products that underflowed one by one is recomputed exactly also in the sharp, the bias and the split
  of `matmul` (except its curvature term), in the sharp and the split of the bias of `wrap` (its linear part and its
  curvature: (Σ x_i)² over 64 copies of one source with σ near 2^-517 gave a contribution 2048 units in the last
  place off), and in the variance contribution of a group.
- `.std` of a quantity or an array raises `NonFiniteError` when √Γ exceeds the largest float (it returned inf);
  `summary` at a smaller scale still gives √(s·Γ). The variance contribution of a group that overflows raises
  `NonFiniteError` (it raised `OverflowError` from the float sum). A bias contribution of a group whose partial sums
  overflow while the sum does not is summed exactly (it raised `OverflowError`); `NonFiniteError` is raised only when
  the contribution itself is not finite.
- `linalg.solve`: a right-hand side that cancels when formed in floating point (2^799 − (2^799 + 2^-601) = 0 in the
  units of the equilibrated matrix) passed the check of the backward error; for a column with an entry out of the
  normal range in the units of the matrix (here a_01 x_1 = 2^-1200), the check now also bounds the rounding of the
  right-hand side as formed, and refines from the exact residual where it is not negligible (a sharp −2^-600 and a
  bias 2^200 instead of 0). `gamma_via_bias`: terms f·A[g] and g·A[f] beyond the range that cancel are summed
  with their exponents, and a result out of range raises `NonFiniteError` (instead of nan).
- Ordinary inputs give the same results as in 0.1.3, bit for bit: the extended exponents are used only where a
  derivative or a form Γ is outside the normal range (for the powers, where an intermediate of the plain formulas
  is: the value, a derivative, x^(p−1), x^(p−2), y·f, f/x, log x), or where a solve has a componentwise backward error
  above 2^-30. A bias −0 of a dense power is now −0, as in scalars (except for the exponent 1: +0, as in 0.1.3);
  out of the ordinary range, the sign of a zero result is not guaranteed.

### Known limitations

- `x ** p` and `x ** y` raise `NonFiniteError` when the power of the mantissa of x is itself out of range (|p| above
  about 2000), even if the derivatives are representable; this includes a power whose value underflows
  (x = 1 − 2^-28, y = 2^40), for which 0.1.3 returned a bias 0.
- A determinant within a rounding error of the smallest normal number, or of the largest float, may still be refused
  with `NonFiniteError`.
- A result that is itself a subnormal number has fewer digits, as any subnormal number. This includes an entry of
  the split of the bias (`contributions`) below the normal range: such entries can then add up to the bias only
  within their own rounding (a bias of 2^-1022 split over 4096 sources: relative gap 4e-13).
- A split of the bias (`contributions`) one of whose terms overflows is refused with `NonFiniteError`, even when the
  terms of that entry cancel and the bias itself is finite.
- Two cases remain as in 0.1.3, wrong without an error although the exact result is normal: in `linalg.det`, an
  entry of the inverse of the equilibrated matrix that underflows before it is multiplied by a
  large sharp (det [[1, e, 0], [0, 1, e], [2^600 t, 0, 1]] with e = 2^-600 gives a standard deviation 0 instead of
  2^-600); and the curvature term of `matmul` (Γ[a_ik, b_kj] summed over k) when it is a normal sum of products that
  underflowed one by one (relative error up to about 4e-13 at 2^-1022).
- The curvature of `det`, ½(tr² − tr(PP)) per source, is computed in floating point at ordinary scales: when its terms
  cancel, its accuracy is that of the larger term. Summed with the exact curvature of a slice out of range, it enters
  with that rounding.
- Where entries of the equilibrated matrix underflowed (a row of the matrix spanning more than the floating-point
  range), the refinement of `linalg.solve` may not settle (above order 8 it corrects with the factorisation of that
  matrix; below, it can stop on corrections beyond the range): the solve is then refused with `NonFiniteError`. The
  solution returned by the refinement is checked once more against the exact residual.
- A solve whose componentwise backward error is at most 2^-30 is kept as the factorisation gives it, bit for bit as
  in 0.1.3: a small component can then be less accurate than n ε (|a⁻¹||a||x|)ᵢ, by up to the growth of the
  factorisation (the bound of LU with |L||U| in place of |a|), without an error. This is a rounding effect at
  ordinary scales, not an underflow or overflow. Likewise, a right-hand side of the sharp or of the bias of `solve`
  that cancels at ordinary scales is formed in floating point, as in 0.1.3: with a = [[1 + 2^40 t, 2^-40 t], [0, 1]]
  and b = [1 + 2^40 t, 2^-20], the sharp −2^-60 and the bias 2^-20 of x₀ come out 0. A product counts as ordinary
  when its rounded value is a normal number: (1 − 2^-104) 2^-1022, rounded to the smallest normal number, does.
- The covariance given to `Model.correlated` or to `BiasOperator` is formed and factorised in floating point, and the
  statistics of `compare_methods` are computed in floating point: they are not checked at extreme scales.

### Tests

- `tests/test_g17_extreme_scales.py`: sixteen elementwise functions (`exp`, `expm1`, `log`, `log1p`, `log2`, `log10`,
  `sqrt`, `sin`, `asin`, `atan`, `sinh`, `tanh`, `asinh`, `acosh`, `erf`, `erfc`), the division, the powers, `hypot`,
  `atan2`, `wrap`, `summary`, `gamma`, `covariance_matrix`, `correlation_matrix`, `linalg.solve` and `linalg.det`
  with intermediates out of range, components of a solution swamped after equilibration, large exponents of powers
  near 1 (bit for bit with 0.1.3), cancellations and sharps at several scales, against mpmath at 60 digits and exact
  rationals, in scalars and arrays (mostly of one element), at both orders, with the split of the bias.

## 0.1.3 — 2026-12-03

### Fixed

- `linalg.det`: the determinant of the equilibrated matrix was formed as a number before its exponent was restored. When
  it fell in the subnormal range, the result (value, sharp, bias) was wrong without an error, by up to several per cent
  near the bottom of the range; below that range, or above the largest float, a representable determinant was refused
  with `NonFiniteError` (the identity of order 1100). This happens when the rows and columns of the matrix span a
  wide range of scales (a 4 × 4 matrix with κ_s = 1 and entries from 1 to 2^534 returned 1.25 instead of 1.21), in
  large matrices (the identity of order 1100), or in matrices made of many ill-conditioned blocks (n = 50). The other
  results are unchanged.

### Known limitations

- A determinant within a rounding error of the smallest normal number, or of the largest float, may be refused with
  `NonFiniteError`, as before; one such case accepted by 0.1.2 is now refused.
- At extreme scales, an intermediate result that underflows or overflows can still make a result wrong without an
  error: a sharp or a bias about 2^1000 times smaller than the value it belongs to (`linalg.solve`, `linalg.det`), or
  derivatives and squared sharps beyond the floating-point range (`sqrt`, `log`, `hypot`, `tanh`, `atan` with standard
  deviations near 2^±500). This was already the case in 0.1.2; a check of the intermediate results will come in a
  later version.

### Tests

- The split of the bias by source through `matmul`, `wrap`, `sum`, `mean`, `stack`, `concatenate` and `linalg.inv`, of
  quantities that already carry a curvature: it was only tested on inputs.

## 0.1.2 — 2026-12-03

No change in the computations: tests, documentation and publication.

### Tests

- `linalg.solve` with a right-hand side that shares the error sources of `a`: `solve(a, aᵀ)`, whose bias holds a
  non-zero covariation term g (it is 0 in `solve(a, a)`), against differences of a⁻¹aᵀ at 100 digits; matrix and vector
  right-hand sides, and the split of the bias by source. The bound on the bias of `solve(a, a)` is now relative to the
  terms that cancel.
- `linalg.solve` and `linalg.det` of matrices that are themselves non-linear functions of the inputs: the split of the
  bias by source was only tested on inputs.
- The factor L that the oracles of G1, G14 and G15 (folx) take from the sharps of the inputs is checked against the
  declared covariance, L Lᵀ = C.
- G20: the scale of an entry is the sum of the absolute values of the terms of the chain rule on the expression as
  written, and no longer depends on the simplifications of sympy; a case whose derivatives cancel up to rounding.
- `docs/api.md` is compared with the public names, and its list of exceptions with `errors.__all__`.
- No comparison relies any more on the default tolerances of `numpy.allclose`.

### Documentation and publication

- The `release` workflow runs the whole `ci` workflow on the tagged commit, and publishes only if it succeeds.
- The documentation builds when docs.python.org or numpy.org does not answer (the references it needs are
  kept in `docs/_inventories/`).
- `CONTRIBUTING.md`: `inspect.getsource` does not find the source of the exceptions, an accepted consequence of their
  public module name.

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
