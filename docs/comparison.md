# Comparing methods

{func}`~errorcalculus.compare_methods` computes the same function of the same inputs with several methods, so that the
error calculus can be set against the methods it is usually compared with. The finite-scale methods perturb the inputs
as x̃ = x + s·b + √s·L z, where x are the nominal values, b the input biases, L the sharps of the inputs, s = ε² the
scale and z a vector of independent, centred, reduced components.

| Method | What it returns | Cost |
|---|---|---|
| `"calculus"` | Γ and A of the model (A at order 2) | one pass |
| `"gauss"` | Γ, in a first-order clone of the model | one pass |
| `"sensitivity"` | the gradient (`sensitivities`) | one pass |
| `"sigma_points"` | estimates of Γ and A at scale s, error O(s) | 2k + 1 evaluations |
| `"monte_carlo"` | mean and centred variance at scale s, with standard errors | 2⌊n_samples/2⌋ + 1 evaluations (the nominal point included) |
| `"taylor2"` | exact mean and variance of the quadratic Taylor polynomial under normal inputs | 1 + p(p+1)/2 passes |

Here k is the number of error sources and p the number of directions (k, or k + 1 when b ≠ 0).

## Sigma points

x_j^± = x + s·b ± √(ks)·L e_j, j = 1…k, and

Â = mean_j[(F(x_j⁺) + F(x_j⁻))/2 − F(x)] / s,   Γ̂ = mean_j[((F(x_j⁺) − F(x_j⁻))/2)²] / s.

For a quadratic F of Hessian H, Â − A = ½ s bᵀHb and Γ̂ − Γ = 2s ∇FᵀCHb + s² bᵀHCHb: the estimates are exact for a
quadratic F only when b = 0, and O(s) in general (guarantee G12). The method is a relative of the unscented transform
([Julier and Uhlmann 2004](references.md)), without a weight on the central point.

## Monte Carlo

The variance returned is the centred variance Var F(x̃), as in [JCGM 101](references.md) (7.6); it differs from
s·Γ by terms of order s² for the symmetric laws `"normal"` and `"uniform"`, and of order s^{3/2} for a law
with a non-zero third moment. For the laws `"normal"` and `"uniform"` (on [−√3, √3]) the samples are drawn in antithetic
pairs (z, −z); for a law supplied as a callable `(rng, shape) -> z`, they are drawn independently, so that an
asymmetric law keeps its odd moments. The variance is estimated without bias: the two members of an antithetic
pair are correlated, and the estimate accounts for it (the usual Σ(v − v̄)²/(2P − 1) over the 2P samples would
overestimate the variance of a linear F by the factor 2P/(2P − 1)). Standard errors are computed by batches;
`n_samples` is at least 400.

## Second-order Taylor moments

`"taylor2"` returns the mean and variance of the quadratic Taylor polynomial of F under normal inputs,

variance = s Γ + s² [½ tr((HC)²) + 2 ∇FᵀCHb] + s³ bᵀHCHb,   bias = s A + ½ s² bᵀHb.

With b = 0 this is the "second-order variance" s Γ + ½ s² tr((HC)²) computed by soerp and by R `propagate`. It is not
the s² term of the true variance, which also needs third derivatives ([GUM](references.md), 5.1.2, note). Laws other
than normal raise {class}`~errorcalculus.UnsupportedDistributionError` in version 0.1.

## Readings

{class}`~errorcalculus.Comparison` holds one {class}`~errorcalculus.MethodResult` per method; `table()` prints them
and `discrepancy(reference="calculus")` gives the relative gaps on Γ and A.

## What the library encompasses

| Library | Compared (guarantee G15) |
|---|---|
| `uncertainties` | value, standard deviation, covariance matrix, error components |
| GTC | value, standard uncertainty, signed components, correlated inputs, `mul2(estimated=False)` |
| soerp | mean, second-order variance |
| folx | Γ and A, from the Jacobian and the Laplacian |

What these libraries do and errorcalculus 0.1 does not: formatting and parsing of strings (`uncertainties`);
degrees of freedom and complex quantities (GTC); skewness, kurtosis and non-normal inputs for the second-order
variance (soerp); coverage intervals and copulas (R `propagate`); the adaptive Monte Carlo procedure of JCGM 101.

## Error structures (layer 3)

Each ingredient of layer 3 exists elsewhere: the propagation of an error variance and of a second-order term (R
propagate, soerp, OpenTURNS), Γ computed symbolically (Suncal), the symbolic drift of Itô's formula (Sim.DiffProc),
generators estimated from data (gEDMD, kramersmoyal), a drift deduced from a density (pyDiffMap, TMDmap) and a carré
du champ computed from data (DiffusionGeometry). We are not aware of a publicly documented general-purpose software
library that combines, in one implementation, probability-space error structures specified by a law, a form domain or
core, and a carré du champ; construction of their associated symmetric generators with explicit attention to domain
and boundary conditions; non-injective images by conditional expectation and independent products as operations on
those structures; and propagation of both error variance and bias through user computations.
