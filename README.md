# errorcalculus

**Uncertainty propagation for Python, with the bias.** errorcalculus gives the standard deviation of the error of a result from
the errors of the quantities it is computed from, with their correlations. At the second order, it also gives the *bias*, the
mean of the error of the result: a curved function creates one, even when the errors of the inputs have mean 0. The computation is
ordinary Python code, on numbers or NumPy arrays:

```python
import errorcalculus as ec

m = ec.Model(order=2)
side = m.input(10.0, std=0.5, bias=0.0, name="side")
area = side ** 2
print(area)                                # 100 ± 10 [bias 0.2]
print(area.value, area.std, area.bias)     # 100.0 10.0 0.25
```

It also takes the result of a fit (NumPy, SciPy, lmfit), repeated readings, your own functions and the derivatives of an
external solver, and writes an uncertainty budget. To start:
[Getting started](https://errorcalculus.readthedocs.io/en/latest/getting-started.html),
[Lab work](https://errorcalculus.readthedocs.io/en/latest/lab-work.html),
[Coming from uncertainties](https://errorcalculus.readthedocs.io/en/latest/coming-from-uncertainties.html).

> **Status: 0.10.0, alpha.** Three layers: the calculus in finite dimension, with a certified mode; the limits
> (`errorcalculus.limits`, from a model of the error to Γ and A); the error structures (`errorcalculus.structures`, a
> distribution with its Γ, and the generator it determines), with an optional formal layer (`errorcalculus.symbolic`). A
> first application is `errorcalculus.applications.thermo`. The APIs of layers 2 and 3, of `packets`, of `calibration` and of the
> applications are provisional. Names and signatures may still change in the 0.x series; every change is listed in the
> [changelog](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/CHANGELOG.md).

## Install

```sh
python -m pip install errorcalculus
```

Python 3.10 or later; NumPy is the only dependency (SciPy is used when present, for vectorised `erf`/`erfc`). The
optional formal layer needs SymPy 1.12 or later:

```sh
python -m pip install "errorcalculus[symbolic]"
```

## A first computation

The order of the calculus is explicit: `order=1` propagates error variances only (Gauss); `order=2` propagates error
variances and biases.

```python
import errorcalculus as ec

m = ec.Model(order=2)
x = m.input(2.0, std=0.1, bias=0.01, name="x")
y = m.input(3.0, std=0.2, name="y")       # no bias declared: assumed zero, and reported

f = x * ec.exp(y / 10)
print(f)                     # 2.70 ± 0.15 [bias 0.01]
print(f.value, f.std)        # 2.6997176151520064 0.1453842429031768
print(f.gamma)               # 0.021136578084529907, Γ[f], the error variance of f (not the variance of f)
print(dict(f.sharp))         # {'x': 0.13498588075760032, 'y': 0.05399435230304014}
print(ec.contributions(f))   # {'x': 0.01822118800390509, 'y': 0.0029153900806248158}, Γ[f] split by input
print(f.summary().assumed_zero_bias)   # ('y',), the inputs whose bias was assumed to be zero
```

The bias is the mean of the error of f: a curved function creates one, even from errors of mean 0. To correct a result
computed from measurements, subtract it
([What the bias means](https://errorcalculus.readthedocs.io/en/latest/getting-started.html#what-the-bias-means-and-how-to-correct-by-it)).

In a first-order model, asking for a bias raises `FirstOrderError` instead of returning 0 or `None`: Gauss's calculus
excludes biases by construction.

## The calculus

The rules are those of the error calculus of N. Bouleau (*Error Calculus for Finance and Physics: The Language of
Dirichlet Forms*, de Gruyter, 2003). Γ is the *error variance* (the quadratic error) and A the bias, two operators with their
own calculus, the derivatives being taken at the nominal values: a C² function F of quantities x₁, …, xₙ satisfies

```
F♯   = Σᵢ ∂ᵢF · xᵢ♯                                    (the "sharp": a linear error)
Γ[F] = Σᵢⱼ ∂ᵢF ∂ⱼF Γ[xᵢ, xⱼ]
A[F] = Σᵢ ∂ᵢF A[xᵢ] + ½ Σᵢⱼ ∂ᵢⱼF Γ[xᵢ, xⱼ]
```

## An error structure

Layer 3 starts from a distribution and its carré du champ Γ, and deduces the generator A (Bouleau 2003, chapters III and IV):

```python
from errorcalculus import structures as st

S = st.ornstein_uhlenbeck()         # the distribution N(0, 1) with Γ[u] = u′²; its generator is A u = ½ u″ − ½ x u′
f = lambda x: x**3
print(S.gamma(f, at=0.5))           # 0.5625
print(S.bias(f, at=0.5))            # 1.3125
E = S.energy(f)
print(round(E.value, 12), E.status)
# 13.5 checked
```

Γ[x³] = 9x⁴ is 9/16 at x = ½; A[x³] = 3x − 3x³/2 is 21/16 there; the energy ℰ[x³] = ½ E[Γ[x³]] is 27/2, computed by
a Gauss–Hermite rule and checked against half its nodes. Where a distribution has ends, the value of the generator and the
interior expression differ:

```python
U = st.uniform(0.0, 1.0, gamma=1.0)            # the uniform distribution on [0, 1], with Γ[u] = u′²
print(U.local_bias(lambda x: x, at=0.3))       # 0.0
U.bias(lambda x: x, at=0.3)                    # BoundaryError: the identity is not in the domain of the generator
```

The interior expression of the identity is ½ u″ = 0, but its weak bias is carried by the two ends (the flux p c f′ is
1 there): `bias` refuses rather than return the interior value, and `check_generator` gives the weak form with its
boundary part.

## What is in the library

Layer 1, the calculus in finite dimension:

- `Model`, `Quantity`, `QuantityArray`: independent and correlated inputs (Cholesky, or a spectral factorisation for
  singular covariances), NumPy arrays of quantities, 23 elementary functions with their domain rules, linear algebra
  (`errorcalculus.linalg.solve`, `inv`, `det`);
- the result of a fit: `m.fitted(*curve_fit(...))`, `m.fitted(*np.polyfit(..., cov=True))`, or a result of lmfit, with `df=points - parameters` if
  the noise is estimated from the residuals (always for `cov=True`; for `curve_fit`, without `absolute_sigma=True`); the page
  [From a fit to a result](https://errorcalculus.readthedocs.io/en/latest/from-a-fit.html) says which covariance matrix each tool returns;
- a certified mode, `Model(certified=True)`: each output of a certified operation (the value, each coefficient of the
  sharp, the bias) is the floating-point number nearest to the exact value of its rule, computed on integers; the
  arithmetic, `sum`, `mean`, `cumsum`, `max`, `min`, `@`, the elementary functions and the powers listed in guarantee G41, `wrap` given its
  derivatives and `linalg` are certified, and any other operation raises `UncertifiedError`;
- complex quantities (`complex_quantity`, `Model.complex_input`, `ComplexQuantityArray`): arithmetic, holomorphic functions,
  hermitian variance and pseudo-variance;
- user functions: `wrap` (with given or numerical derivatives, checked by step halving; real or complex outputs, scalar
  or array arguments) and `sensitivities` (exact gradient and Hessian);
- external solvers: `check_derivatives` compares the derivatives that you supply (an adjoint gradient) with differences
  of the function, and `from_derivatives` builds one or several quantities from values, gradients and second derivatives
  already computed; both take second derivatives along the directions of the errors (`error_directions`);
- measurements: `Model.readings` (the mean of repeated readings), `m.input("1.23(4)")`, degrees of freedom (`df=`),
  `Quantity.interval` (Student's t), and `budget`, the table of an uncertainty budget (`Model.members` names the inputs of
  a group);
- distributions of the inputs, for the simulation: `rectangular`, `triangular`, `u_shaped`, `student`;
- results: `gamma`, `covariance_matrix`, `correlation_matrix`, `contributions` (of the error variance, and of the
  bias by source), `summary(scale=s)` with s = ε², where ε is Bouleau's gauge;
- printing: `f"{q:.3f}"`, `f"{q:.3e}"`, `f"{q:.2u}"`, `f"{q:.2uS}"`, `f"{q:.2uSL}"`, that is the codes `f`, `e`, `u`, `S` and
  `L` (LaTeX) of `uncertainties`, with the bias in brackets (`P`, `p`, `g` and `%` are refused);
- `BiasOperator`: the bias operator L as an operator on functions, the identity Γ(φ, ψ) = L(φψ) − φL(ψ) − ψL(φ), and
  its transport by a diffeomorphism;
- `compare_methods`: the same model computed by several methods (error calculus, first order, sensitivities, sigma
  points, Monte Carlo, second-order Taylor moments), side by side; the simulation also gives a coverage interval,
  `results["monte_carlo"].interval(0.95)`.

Errors that are not small, and few measurements (provisional APIs):

- `errorcalculus.packets`: the variance and the bias of F(x + W) for an error W of a given size, from pairs of evaluations of F, without its
  derivatives; the part that the first order misses is given separately;
- `errorcalculus.calibration`: the variance of F over one measurement, from a few measurements of its input; `options` and `plan` compare
  the methods before F is evaluated.

Layer 2, the limits (`errorcalculus.limits`, provisional API), after N. Bouleau, *The Mathematics of Errors*
(section 11.1):

- distributions of the error and error germs (`Law`, `Germ`, `additive`, `mehler`, `Germ.from_inputs`, `Germ.from_sampler`);
- `emergence`: the quotients E[Δ]/s and E[Δ²]/s at each scale, by Gauss quadrature or by sampling, and their limits
  Γ and A as s → 0, with error indicators, the measured order of convergence and a rounding indicator;
- `check_germ`: the conditions of an error germ at a point and its regime (strongly random, weakly random,
  negligible); `RandomFunction` for a random simulator;
- `weak_limits`: the theoretical, practical, symmetric and singular biases and the energy, averaged over a distribution of x;
  `finite_form`, `ou_semigroup` and `MehlerGauge` for the Ornstein–Uhlenbeck semigroup.

Layer 3, the error structures (`errorcalculus.structures`, provisional API), after Bouleau 2003:

- `ErrorStructure` in dimension 1 (a distribution with a density and Γ[u] = c u′²) and on a box in dimension d ≥ 2, from a
  density or from a drift; factories `ornstein_uhlenbeck`, `uniform`, `jacobi`, `multiplicative`, `lognormal`;
- the three meanings of a bias: `local_bias` (the interior expression), `check_generator` (the weak form, with its
  boundary part) and `bias` (the value of the generator, only for a function in its domain); `domain`, `energy`, `flux`;
- images (`ErrorStructure.image`), products (`structures.product`), the bridges to layer 1 (`inputs`,
  `bias_operator`) and to layer 2 (`germ`); diagnostics of closability (`hamza_report`, `FormEvaluation`);
- the formal layer `errorcalculus.symbolic` (optional, SymPy): `LocalOperator`, `structure_from_density`,
  `structure_from_drift`, with exact Γ and A, and a conversion to the numerical structures.

Applications (`errorcalculus.applications`, provisional API): `thermo.fluctuation_table`, the variances, covariances and
biases of eight thermodynamic quantities of a body at equilibrium, from its equations of state; `mri`, the mean and the variance of the
magnitude of a noisy complex signal, and the signal found from this mean.

Every guarantee is tested; the register of the guarantees, each with its test file, is
[docs/GUARANTEES.md](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/docs/GUARANTEES.md).

## Relation to other libraries

The propagation engine is the forward recursion of value, gradient and Laplacian known as the *Forward Laplacian*
(R. Li et al., 2024, arXiv:2307.08214), here applied to error variances and biases.

On the quantities compared in the test suite (value, standard deviation, covariances, components), the first-order
part gives the results of `uncertainties` and GTC, and the second-order mean and variance under normal inputs are
those of soerp; Γ and A agree with folx (guarantee G15). The library has neither the degrees of freedom of complex
quantities of GTC nor the higher moments of soerp:
[Comparing methods, and other packages](https://errorcalculus.readthedocs.io/en/latest/comparison.html) says what
fourteen other packages offer.

## Documentation

<https://errorcalculus.readthedocs.io>

The page [Lab work](https://errorcalculus.readthedocs.io/en/latest/lab-work.html) treats five classic measurements, from the
readings to the written result.

## Contributing, support

See [CONTRIBUTING.md](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/CONTRIBUTING.md). Questions and reports: <https://github.com/HubHubHubHubHub/errorcalculus/issues>.

## License

BSD-3-Clause ([LICENSE](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/LICENSE)).
