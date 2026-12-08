# errorcalculus

**Bouleau's error calculus for Python.** errorcalculus propagates the *error variance* Γ (the quadratic error) and,
at second order, the *bias* A of quantities through a computation, exactly in the sense of the chain rule, at the
nominal values. It follows the error calculus of N. Bouleau (*Error Calculus for Finance and Physics: The Language of
Dirichlet Forms*, de Gruyter, 2003), in which Γ and A are two operators with their own calculus: a C² function F of
quantities x₁, …, xₙ satisfies

```
F♯   = Σᵢ ∂ᵢF · xᵢ♯                                    (the "sharp": a linear error)
Γ[F] = Σᵢⱼ ∂ᵢF ∂ⱼF Γ[xᵢ, xⱼ]
A[F] = Σᵢ ∂ᵢF A[xᵢ] + ½ Σᵢⱼ ∂ᵢⱼF Γ[xᵢ, xⱼ]
```

> **Status: 0.2.1, alpha.** Two layers: the calculus in finite dimension, with a certified mode, and the limits
> (`errorcalculus.limits`, from an error germ to Γ and A; its API is provisional). The API of the 0.x series is not
> stable: names and signatures may still change, and every change is listed in the [changelog](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/CHANGELOG.md).

## Install

```sh
python -m pip install errorcalculus
```

Python 3.10 or later; NumPy is the only dependency (SciPy is used when present, for vectorised `erf`/`erfc`).

## A first computation

The order of the calculus is explicit: `order=1` propagates error variances only (Gauss); `order=2` propagates error
variances and biases.

```python
import errorcalculus as ec

m = ec.Model(order=2)
x = m.input(2.0, std=0.1, bias=0.01, name="x")
y = m.input(3.0, std=0.2, name="y")       # no bias declared: assumed zero, and reported

f = x * ec.exp(y / 10)
print(f)              # 2.6997176151520064 ± 0.1453842429031768 [bias 0.014038531598790434]
print(f.gamma)        # Γ[f], the error variance of f (not the variance of f)
print(dict(f.sharp))  # {'x': 0.13498588075760032, 'y': 0.05399435230304014}
print(ec.contributions(f))          # Γ[f] split by input
print(f.summary(scale=1.0))         # ... (bias assumed zero for: y)
```

In a first-order model, asking for a bias raises `FirstOrderError` instead of returning 0 or `None`: Gauss's calculus
excludes biases by construction, and the library says so.

## What is in 0.2

Layer 1, the calculus in finite dimension:

- `Model`, `Quantity`, `QuantityArray`: independent and correlated inputs (Cholesky, or a spectral factorisation for
  singular covariances), NumPy arrays of quantities, 23 elementary functions with their domain rules, linear algebra
  (`errorcalculus.linalg.solve`, `inv`, `det`);
- a certified mode, `Model(certified=True)`: each output of a certified operation (the value, each coefficient of the
  sharp, the bias) is the floating-point number nearest to the exact value of its rule, computed on integers; the
  arithmetic, `sum`, `mean`, `@`, the elementary functions and the powers listed in guarantee G41, `wrap` given its
  derivatives and `linalg` are certified, and any other operation raises `UncertifiedError`;
- user functions: `wrap` (with given or numerical derivatives, checked by step halving) and `sensitivities` (exact
  gradient and Hessian);
- readings: `gamma`, `covariance_matrix`, `correlation_matrix`, `contributions` (of the error variance, and of the
  bias by source), `summary(scale=s)` with s = ε² (Bouleau's gauge);
- `BiasOperator`: the bias operator L as an operator on functions, the identity Γ(φ, ψ) = L(φψ) − φL(ψ) − ψL(φ), and
  its transport by a diffeomorphism;
- `compare_methods`: the same model computed by several methods (error calculus, first order, sensitivities, sigma
  points, Monte Carlo, second-order Taylor moments), side by side.

Layer 2, the limits (`errorcalculus.limits`, provisional API), after N. Bouleau, *The Mathematics of Errors*
(section 11.1):

- laws of the error and error germs (`Law`, `Germ`, `additive`, `mehler`, `Germ.from_inputs`, `Germ.from_sampler`);
- `emergence`: the quotients E[Δ]/s and E[Δ²]/s at each scale, by Gauss quadrature or by sampling, and their limits
  Γ and A as s → 0, with error indicators, the measured order of convergence and a rounding indicator;
- `check_germ`: the conditions of an error germ at a point and its regime (strongly random, weakly random,
  negligible); `RandomFunction` for a random simulator;
- `weak_limits`: the theoretical, practical, symmetric and singular biases and the energy, averaged over a law of x;
  `finite_form`, `ou_semigroup` and `MehlerGauge` for the Ornstein–Uhlenbeck semigroup.

Every guarantee is tested; the register of the 41 guarantees, each with its test file, is
[docs/GUARANTEES.md](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/docs/GUARANTEES.md).

## Relation to other libraries

The propagation engine is the forward recursion of value, gradient and Laplacian known as the *Forward Laplacian*
(R. Li et al., 2023, arXiv:2307.08214), here applied to error variances and biases; it is cited, not claimed. The
first-order part covers what `uncertainties` and GTC compute, and the second-order moments are those of soerp and of
R `propagate`. The test suite checks parity with `uncertainties`, GTC, soerp and folx (guarantee G15).

## Documentation

<https://errorcalculus.readthedocs.io>

## Contributing, support

See [CONTRIBUTING.md](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/CONTRIBUTING.md). Questions and reports: <https://github.com/HubHubHubHubHub/errorcalculus/issues>.

## License

BSD-3-Clause ([LICENSE](https://github.com/HubHubHubHubHub/errorcalculus/blob/main/LICENSE)).
