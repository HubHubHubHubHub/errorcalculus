# Comparing methods, and other packages

{func}`~errorcalculus.compare_methods` computes the same function of the same inputs with several methods, so that the
error calculus can be set against the methods it is usually compared with. The finite-scale methods perturb the inputs
as x̃ = x + s·b + √s·L z, where x are the nominal values, b the input biases, L the sharps of the inputs, s = ε² the
scale and z a vector of independent components of mean 0 and variance 1.

| Method | What it returns | Cost |
|---|---|---|
| `"calculus"` | Γ and A of the model (A at order 2) | one pass |
| `"gauss"` | Γ, in a first-order clone of the model | one pass |
| `"sensitivity"` | the gradient (`sensitivities`) | one pass |
| `"sigma_points"` | estimates of Γ and A at scale s, error O(s), which can grow with k | 2k + 1 evaluations |
| `"monte_carlo"` | mean and centred variance at scale s, with standard errors, and an interval on request | 2⌊n_samples/2⌋ + 1 evaluations (the nominal point included) |
| `"taylor2"` | exact mean and variance of the quadratic Taylor polynomial under normal inputs | 1 + p(p+1)/2 passes |

Here k is the number of error sources and p the number of directions (k, or k + 1 when b ≠ 0).

Only `"sigma_points"` and `"monte_carlo"` do without derivatives. For a function that has none, such as a code with `np.floor` or
`np.maximum`, write `methods=("monte_carlo",)`, or use {doc}`packets`, which also takes several outputs and random codes.

## Sigma points

x_j^± = x + s·b ± √(ks)·L e_j, j = 1…k, and

Â = mean_j[(F(x_j⁺) + F(x_j⁻))/2 − F(x)] / s,   Γ̂ = mean_j[((F(x_j⁺) − F(x_j⁻))/2)²] / s.

For a quadratic F of Hessian H, Â − A = ½ s bᵀHb and Γ̂ − Γ = 2s ∇FᵀCHb + s² bᵀHCHb: the estimates are exact for a
quadratic F only when b = 0, and O(s) in general (guarantee G12). Like Γ, Γ̂ leaves out the variance of the second-order
term, ½ s² tr((HC)²): near a point where the gradient is zero, the two agree and are both too small
({doc}`external-solver` has an example). The method is a relative of the unscented transform
([Julier and Uhlmann 2004](references.md)), without a weight on the central point.

Each point moves a single source, by √k standard deviations: 1.4 for two sources, but 22 for the 500 readings of an array. A function that
is curved so far, or not defined there, gives an estimate far from Γ, or an error. A note of the result says so when ks reaches 10; for
many sources, write `methods=("calculus", "monte_carlo")`.

## Monte Carlo

The variance returned is the centred variance Var F(x̃), as in [JCGM 101](references.md) (7.6); it differs from
s·Γ by terms of order s² for the symmetric distributions `"normal"` and `"uniform"`, and of order s^{3/2} for a distribution
with a non-zero third moment. For the distributions `"normal"` and `"uniform"` (on [−√3, √3]) the samples are drawn in antithetic
pairs (z, −z); for a distribution supplied as a callable `(rng, shape) -> z`, they are drawn independently, so that an
asymmetric distribution keeps its odd moments. By default, each input follows the distribution given in its declaration,
`std=ec.rectangular(a)`, `ec.triangular(a)`, `ec.u_shaped(a)` or `ec.student(scale, df)`, all symmetric and drawn in antithetic
pairs, and is normal without one ({doc}`examples-metrology` has an example).

The variance is estimated without bias: the two members of an antithetic
pair are correlated, and the estimate accounts for it (the usual Σ(v − v̄)²/(2P − 1) over the 2P samples would
overestimate the variance of a linear F by the factor 2P/(2P − 1)). Standard errors are computed by batches;
`n_samples` is at least 400.

Some variances do not exist. For a·b/c with a = 32 ± 0.5, b = 0.9 ± 0.025 and c = 1 ± 0.3, all normal, the denominator comes near 0, and the simulated standard
deviation is 812, 1737 or 421 for the seeds 1, 2 and 3. A `RuntimeWarning` is given when the standard error of the variance exceeds 30 %
of it. It does not see everything: with c = 1 ± 0.2, a million samples seldom come near enough to 0, and most seeds agree on 7.2. A
denominator that cannot vanish needs a distribution that says so, such as `ec.triangular(a)`. An input
declared by `ec.student` has a variance that becomes infinite when its number of degrees of freedom decreases to 2: at 2.1, a million
samples give about half of the variance for most seeds, seldom with a warning. The coverage interval exists in every case.

`results["monte_carlo"].interval(0.95)` is the coverage interval of the simulated values (JCGM 101, 7.7): the probabilistically
symmetric one, or the shortest with `shortest=True`. It needs 4000 samples at 95 % and 20 000 at 99 %. The ends of the symmetric interval
come with their standard errors: over 300 seeds with 10 000 samples, the scatter of the ends agrees with them to 20 % for smooth outputs. If the
output takes separate values, as a rounded reading does, the end is one of them; a standard error that is not 0, even smaller than the step, then
says that another seed may give the next value.

A standard deviation declared with `df=` is simulated as if it were known: the interval is then too narrow, and an `IntervalWarning` says so when it matters
({doc}`examples-metrology`, "Which interval").

The shortest interval has no standard errors, because its ends are badly determined where the density is flat. For a rectangular output on
[−1, 1], every interval of the level 95 % has the same length, and the ends move by 0.03 from one seed to another, with 4000 samples as with
200 000. For a normal output, they move twice as much as those of the symmetric interval with 10 000 samples, 3.5 times as much with 1 000 000. For
a skewed output, the end on the steep side is slightly inside the exact interval. Try other seeds, or take the symmetric interval.

## Second-order Taylor moments

`"taylor2"` returns the mean and variance of the quadratic Taylor polynomial of F under normal inputs,

variance = s Γ + s² [½ tr((HC)²) + 2 ∇FᵀCHb] + s³ bᵀHCHb,   bias = s A + ½ s² bᵀHb.

With b = 0 this is the "second-order variance" s Γ + ½ s² tr((HC)²) computed by soerp and by R `propagate`. It is not
the s² term of the true variance, which also needs third derivatives ([GUM](references.md), 5.1.2, note). Distributions
other than normal raise {class}`~errorcalculus.UnsupportedDistributionError`.

## Reading the results

{class}`~errorcalculus.Comparison` holds one {class}`~errorcalculus.MethodResult` per method; `table()` prints them
and `discrepancy(reference="calculus")` gives the relative gaps on Γ and A.

## Complex output

With `complex_output=True`, func may return a complex scalar F = U + iV of the real inputs, written `re + 1j*im` (this
form works on quantities and on numbers alike); a real output is promoted. Each method then returns a
{class}`~errorcalculus.ComplexMethodResult`: the 2 × 2 covariance C of (U, V) at scale s (`real_cov`), the hermitian
variance G = C₁₁ + C₂₂, the pseudo-variance P = C₁₁ − C₂₂ + 2iC₁₂ and the complex bias, with the same quantities
divided by s. The estimators are those above, applied to the vector (U, V):

- `"sigma_points"`: C = mean_j d_j d_jᵀ, d_j the half difference of (U, V) at the pair of points j; this is not the
  centred covariance of the 2k + 1 outputs (for x² + iy² at (0, 0), with two unit sources and s = 1, C₁₁ is 0 by the
  method, 0.96 for the centred covariance of the five outputs with divisor 5, and the variance of U under normal
  inputs is 2);
- `"monte_carlo"`: Σ(m_j − m̄)(m_j − m̄)ᵀ/(P − 1) + Σ d_j d_jᵀ/P over the P antithetic pairs (m_j, d_j the half sum
  and half difference of a pair), the extension of the paired variance above; the covariance of the 2P outputs taken
  as independent would be wrong. A user distribution, possibly asymmetric, is sampled by independent draws: antithetic pairs
  would cancel its odd moments, hence Im P for F = Z + iZ². Standard errors of G, Re P, Im P (from the same 20
  batches) and of the bias (from the pair means, or the draws for a user distribution);
- `"taylor2"`: C_ij = d_iᵀd_j + ½⟨M_i, M_j⟩_F with d_i = √s Lᵀ(∇F_i + s H_i b) and M_i = s LᵀH_iL, computed as a
  Gram matrix of these coefficients (no cancellation between terms), the bias of part i
  s ∇F_iᵀb + ½ s² bᵀH_i b + ½ tr M_i; both parts come from the same evaluations;
- `"calculus"` and `"gauss"`: the local covariance [[Γ[U], Γ[U, V]], [Γ[U, V], Γ[V]]] and A for the bias (absent for
  `"gauss"` and at order 1) are the estimates, s times them the fields at scale s; `"sensitivity"`: the complex
  gradient ∂U/∂x_i + i ∂V/∂x_i with respect to the distinct real inputs (for conj(x + iy): 1 and −i).

`table()` shows G, the modulus and the argument of P (P and −P have the same modulus and opposite effects) and the
bias; `discrepancy()` gives abs(ΔG)/G_ref, abs(ΔP)/G_ref and abs(ΔA)/abs(A_ref), with the absolute gaps. Without the
flag, a complex value returned at any point, even a single perturbed one, raises
{class}`~errorcalculus.ComparisonError`; the flag disables no check on the real data. Complex inputs are not
supported: pass the parts `Z.real` and `Z.imag` of a complex input as two real inputs.

## What the test suite compares

| Library | Compared (guarantee G15; Γ is the square of the standard deviation of the error, A its bias) |
|---|---|
| `uncertainties` | value, standard deviation, covariance matrix, error components |
| GTC | value, standard uncertainty, signed components, correlated inputs, `mul2(estimated=False)` |
| soerp | mean, second-order variance |
| folx | Γ and A, from the Jacobian and the Laplacian |

## Other libraries

The packages below were installed, each in its own environment, and run in December 2026. They have different purposes. The
table says what each one returns and some of what it offers that errorcalculus does not; see their documentation for the
rest.

| Package (version run) | What it returns | Some of what it offers and errorcalculus does not |
|---|---|---|
| `uncertainties` 3.2.3 | first-order standard deviations and covariances | the format codes `P`, `p` and `%`; the functions `gamma`, `lgamma` and `fmod` |
| GTC 1.5.2 | first-order uncertainties, complex quantities; a product with its second-order term (`mul2`) | degrees of freedom of complex quantities; straight-line fits |
| gvar 13.1.11 | first-order standard deviations and covariances | random samples of the inputs; a scalar loop about ten times faster in plain arithmetic; splines and an integrator of differential equations |
| metrolopy 1.1.1 | first-order uncertainties and Monte Carlo on the same object, complex quantities | units; samples of the output; fits |
| `auto_uncertainties` 1.3.0 | first-order errors of independent variables, with JAX | functions written in JAX |
| scinum 2.2.2 | first-order uncertainties by named source | asymmetric uncertainties; a correlation set for each source |
| soerp 1.0.1 | mean, variance, skewness and kurtosis at second order | the third and fourth moments; the second-order variance for inputs that are not normal |
| folx 0.2.31 | Jacobian and Laplacian of a JAX function, hence Γ and A | derivatives of whole functions compiled by JAX |
| OpenTURNS 1.28 | Taylor moments (mean at second order), Monte Carlo | a library of distributions and copulas; the distribution of the output; Sobol indices, reliability methods (FORM, SORM), surrogate models |
| suncal 1.7.1 | GUM uncertainty and Monte Carlo side by side, complex quantities | units; a check of the GUM result by the simulation; a symbolic expression of the uncertainty from the same model as the numbers (here, `errorcalculus.symbolic` gives Γ and A as expressions, for an operator declared apart) |
| punpy 1.1.0 | first-order and Monte Carlo propagation through a function | correlation structures of measured arrays, given by a keyword; samples of the output |
| jacobi 1.0.0 | first-order covariance of the output of a function | numerical derivatives with an adaptive step |
| mcerp 1.1.1 | Latin hypercube samples of the output | the distribution of the output; many distributions for the inputs, with imposed correlations |
| `astropy.uncertainty` 8.0.3 | random samples of the output | the distribution of the output; units |

**What errorcalculus adds for a user of these packages.** The bias of an input (the mean of its error) is declared with the
input and propagated as a separate quantity. The second-order bias is obtained on ordinary Python expressions, with
correlated inputs, through `linalg.solve` and for complex quantities. Others compute such a shift too: soerp, OpenTURNS and
folx from second derivatives, each in its own setting, and the Monte Carlo packages as the shift of the mean of their
samples, with a sampling error. A comparison `x < y` between two equal values whose errors differ gives a warning,
{func}`~errorcalculus.check_derivatives` compares the derivatives you supply with your function, and
{func}`~errorcalculus.compare_methods` sets up to six methods in one table.

**What errorcalculus does not do.** It does not return the distribution of the output of a `Model`: `"monte_carlo"` gives a mean, a variance and
a coverage interval, not the simulated values. Without a simulation, the interval of a quantity is that of Student's t, for
real scalar quantities only. It has no
units of its own, but its quantities can be the magnitudes of `pint` quantities. It does not compute skewness or kurtosis,
`"taylor2"` accepts normal inputs only, and the adaptive Monte Carlo procedure of JCGM 101 is not implemented.

For the degrees of freedom of complex quantities, use GTC ({func}`~errorcalculus.budget` gives those of real
quantities, line by line). If you need the distribution of the output, use a package that samples it: mcerp, `astropy.uncertainty`, metrolopy, suncal, punpy or OpenTURNS.

## Error structures (layer 3)

Each ingredient of layer 3 exists elsewhere: the propagation of an error variance and of a second-order term (R
propagate, soerp, OpenTURNS), Γ computed symbolically (suncal), the symbolic drift of Itô's formula (Sim.DiffProc),
generators estimated from data (gEDMD, kramersmoyal), a drift deduced from a density (pyDiffMap, TMDmap) and a carré
du champ computed from data (DiffusionGeometry). We are not aware of a publicly documented general-purpose software
library that combines, in one implementation, probability-space error structures specified by a distribution, a form domain or
core, and a carré du champ; construction of their associated symmetric generators with explicit attention to domain
and boundary conditions; non-injective images by conditional expectation and independent products as operations on
those structures; and propagation of both error variance and bias through user computations.
