# An external solver

A solver that computes a number from parameters is a function like another for the error calculus, provided that its
derivatives are supplied. Solvers often have them at low cost: one *adjoint* solution gives the whole gradient, and once the
adjoint is known, one *tangent* solution gives a second derivative along a direction. This page takes a small solver, checks its
derivatives, and propagates the errors of its parameters.

## The solver

A bar made of four pieces in series, heated along its length, is held at temperature 0 at both ends:
−(k u′)′ = q on [0, 1], with a conductivity kᵢ on the piece i. The finite-difference matrix is A(k) = Σᵢ kᵢ Aᵢ, the
temperature is the solution of A(k) u = b, and the output is the temperature in the middle, J = cᵀu. The solver knows
nothing of `errorcalculus`:

```python
import numpy as np

M = 79                                           # interior points; 20 intervals per piece
step = 1 / (M + 1)
E = np.diff(np.eye(M + 2), axis=0)[:, 1:-1] / step                       # the derivative on each interval
pieces = [E[20 * i:20 * i + 20].T @ E[20 * i:20 * i + 20] for i in range(4)]   # the matrices A_i
b = np.full(M, 10.0)                             # the heat source
c = np.eye(M)[39]                                # reads the temperature at x = 1/2

def matrix(k):
    return sum(ki * Ai for ki, Ai in zip(k, pieces))

def temperature(k):
    return c @ np.linalg.solve(matrix(k), b)

k0 = np.array([1.0, 2.0, 1.5, 0.8])
print(round(temperature(k0), 9))                 # 1.219512195
```

**The gradient.** With λ the solution of the adjoint system A(k)ᵀ λ = c, ∂J/∂kᵢ = −λᵀ Aᵢ u: two solutions, whatever the
number of parameters.

```python
def gradient(k):
    A = matrix(k)
    u, adjoint = np.linalg.solve(A, b), np.linalg.solve(A.T, c)
    return np.array([-adjoint @ Ai @ u for Ai in pieces])

print(gradient(k0).round(6))                     # [-0.572948 -0.055584 -0.044616 -0.585589]
```

## Check the derivatives first

{func}`~errorcalculus.wrap` trusts the derivatives it is given: a wrong sign, a forgotten factor or a permuted
component gives a wrong error without a message. {func}`~errorcalculus.check_derivatives` compares them, once, with
differences of the function along a few directions:

```python
import errorcalculus as ec

check = ec.check_derivatives(temperature, gradient, at=k0, array_input=True, converged=True)
print(check.verdict)                             # agreement
print(check.evaluations)                         # 25
```

`converged=True` declares that the function is computed accurately: a formula, a direct linear solver as here, or an
iterative solver of tight tolerance (as an order of magnitude, values accurate to 1e-6 of the variation of the function
over the scale of its arguments, 1e-8 for the second order). The verdict is `"agreement"` (no incompatibility seen at this point, along these
directions), `"incompatible"`, with a {class}`~errorcalculus.SuppliedDerivativeWarning`, or `"undetermined"`, when
neither is established; `notes` then say why. Here is a gradient with the wrong sign:

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    wrong = ec.check_derivatives(temperature, lambda k: -gradient(k), at=k0, array_input=True, converged=True)
print(wrong.verdict, len(caught))                # incompatible 1
```

An incompatibility is confirmed at other steps before it is declared: up to 20 more evaluations per direction (85 in all
here). `order=1` checks the gradient only, at half the cost.

A gap that exceeds 1 % (5 % at the second order) by more than the uncertainty of the differences is `"incompatible"`,
if the other steps confirm it, and otherwise `"undetermined"`. Without `converged=True`, a gap is `"undetermined"`
whatever its size, even for a wrong sign: no warning is issued, and a note gives the gap. The reason is that a loose
tolerance can explain it: with `solve_ivp` of SciPy at its default relative tolerance, 1e-3, the slopes of the computed
solution can differ by more than 100 % from those of the exact solution. Tighten the tolerance for the check, give
`converged=True`, and read the verdict. In a test, write `assert check.verdict == "agreement"`: `strict=True` raises a
{class}`~errorcalculus.SuppliedDerivativeError` for `"incompatible"` only, and is refused without `converged=True`.

A random direction sees a wrong component only in proportion to its size. `directions=np.eye(n)` looks along the axes, one
by one, at 8 evaluations each; the gaps are still relative to the largest component, so that a component that is small
against the others is checked by its own direction alone (`directions=[[0, 1, 0, 0]]`). For the second order, the axes read the diagonal of
the Hessian only: keep the random directions.

## Propagate the errors

The conductivities of the four pieces come from the same calibration, and their errors are correlated:

```python
std = 0.05 * k0                                  # 5 % each
corr = np.full((4, 4), 0.6) + 0.4 * np.eye(4)    # correlation 0.6 between two pieces

m = ec.Model(order=2)
k = m.correlated(k0, std=std, corr=corr, bias=0.0, as_array=True)
T = ec.wrap(temperature, gradient=gradient, array_input=True)(k)
print(round(T.value, 6), round(T.std, 6), round(T.bias, 6))      # 1.219512 0.052871 0.00268
```

With `array_input=True`, the solver receives one array, as it expects. No Hessian was given: the bias comes from
differences of the gradient (16 more calls of `gradient` here, half of them to check the step). Their steps are about
1e-4 · max(|x|, 1): for a parameter much smaller than 1 (a capacitance, a length in metres), give `step=`, one step per
parameter, a small fraction of its value; otherwise the bias can be wrong, sometimes without a warning. For a solver
that is expensive, noisy, or already run, the next section does without these differences.

## Second derivatives along the errors

The curvature term of the bias is ½ Σᵢⱼ Hᵢⱼ Γ[kᵢ, kⱼ]. It does not need the whole Hessian: with D a matrix whose columns
d₁, …, dᵣ satisfy D Dᵀ = Γ, it is ½ Σ dᵀH d over these columns, one second derivative per source of error.
{func}`~errorcalculus.error_directions` gives such a D. For this solver, the derivative of u along d solves
A u′ = −B u with B = Σᵢ dᵢ Aᵢ, and dᵀH d = −2 λᵀ B u′: one more solution per direction. (This holds because A is linear in k,
and b and c do not depend on it. In general, with ′ the derivative along d, A u′ = b′ − A′ u and
dᵀH d = λᵀ(b″ − A″ u − 2 A′ u′) + 2 c′ᵀu′ + c″ᵀu; the first derivative is λᵀ(b′ − A′ u) + c′ᵀu.)

```python
D = ec.error_directions(k)                       # one column per source of error
A = matrix(k0)
u, adjoint = np.linalg.solve(A, b), np.linalg.solve(A.T, c)
second = []
for d in D.T:
    B = matrix(d)                                # A is linear in k
    second.append(-2 * adjoint @ B @ np.linalg.solve(A, -B @ u))

T2 = ec.from_derivatives(k, c @ u, gradient(k0), directional=(D, second))
print(round(T2.value, 6), round(T2.std, 6), round(T2.bias, 6))   # 1.219512 0.052871 0.00268
```

{func}`~errorcalculus.from_derivatives` builds the quantity from numbers that are already computed; it goes on as any
other (`T2 * 2`, `ec.log(T2)`). It compares D Dᵀ with the covariance of the inputs, and refuses directions that do not
rebuild it, such as the axes:

```python
try:
    ec.from_derivatives(k, c @ u, gradient(k0), directional=(np.eye(4), [1.0, 1.0, 1.0, 1.0]))
except ec.InputError as error:
    print(str(error)[:67])
```

```text
the directions D do not rebuild the covariance matrix of the inputs
```

The second derivatives themselves are trusted, as the gradient is. They must be dᵀH d for each column d of D, **not the
diagonal of the Hessian**, which is not enough when the inputs are correlated; for independent inputs, D = diag(σ₁, …, σₙ)
and they are σᵢ² Hᵢᵢ, the diagonal multiplied by the variances. Compare them once with second differences of the solver:

```python
t = 1e-2 / np.max(std / k0)                      # displacements of about 1 % of the parameters
differences = [(temperature(k0 + t * d) - 2 * temperature(k0) + temperature(k0 - t * d)) / t ** 2 for d in D.T]
print(np.allclose(second, differences, rtol=1e-3, atol=0))   # True
```

(`atol=0`, because these numbers can be very small, and `np.allclose` accepts any gap below 1e-8 by default.)

## Is this local description enough?

The derivatives describe the function at the nominal point. {func}`~errorcalculus.compare_methods` sets them against
evaluations of the solver at displaced points, here 9 of them:

```python
f = ec.wrap(temperature, gradient=gradient, array_input=True)
both = ec.compare_methods(f, [k], methods=("calculus", "sigma_points"), vectorized=False)
points = both.results["sigma_points"]
print(round(points.variance ** 0.5, 6), round(points.bias, 6))   # 0.053188 0.002696
```

The standard deviations, 0.0529 and 0.0532, differ by 0.6 %, and so do the biases: with errors of this size, the local
description is enough. A gap comparable with the accuracy that you need means that the errors are too large for it.
(`vectorized=False` calls the solver point by point; `[k]` is the list of its arguments, here one array.)

**Near a minimum or a zero, the sigma points are not enough.** Each of them compares f at two opposite points, and what
f gains on both sides disappears from the difference. Where the gradient is small, the calculus and the sigma points can
then agree on a standard deviation that is too small. Here is an intensity near a zero of the amplitude:

```python
def intensity(u, v):
    return (0.45 + u) ** 2 + v ** 2

m = ec.Model(order=2)
parts = [m.input(0.0, std=1.0, bias=0.0, name=name) for name in ("u", "v")]
near_zero = ec.compare_methods(intensity, parts, methods=("calculus", "sigma_points", "taylor2")).results
print([round(near_zero[name].variance, 6) for name in ("calculus", "sigma_points", "taylor2")])   # [0.81, 0.81, 4.81]
```

The variance is 4.81, for normal errors: `"taylor2"` adds the part of the second derivatives. For a solver that has none,
use `"monte_carlo"` (at least 400 evaluations). Do not rely on the absence of a
{class}`~errorcalculus.DegenerateFirstOrderWarning`: `summary()` gives it only when a lower bound of the missing variance
already exceeds Γ, and this bound is often far below that variance, above all when the model has many inputs.

In a model built with `bias_breakdown=True`, a sharper bound can be read from the curvature terms κ, one per source of
error: for normal errors, the variance that the first order leaves out is at least 2 Σκ², if f is of the second degree. With
ten more inputs in the model, the intensity above gives no warning, yet:

```python
m = ec.Model(order=2, bias_breakdown=True)
u, v = (m.input(x, std=1.0, bias=0.0, name=name) for x, name in ((0.45, "u"), (0.0, "v")))
others = [m.input(1.0, std=0.1, bias=0.0) for _ in range(10)]
bright = u ** 2 + v ** 2
terms = ec.contributions(bright, by="source", kind="bias")
curvature = [k for name, k in terms.items() if not name.endswith(":bias")]
print(round(bright.gamma, 6), round(2 * sum(k * k for k in curvature), 6))   # 0.81 4.0
```

This bound does not see a product such as x·y at (0, 0).

## A complex output

An amplitude, an impedance or a transfer function is complex. With `complex_output=True`, the function and its
derivatives with respect to the real parameters may be complex, and the result is a
{class}`~errorcalculus.ComplexQuantity` ({doc}`complex-quantities`). A low-pass filter with R = 1 kΩ and C = 1 µF, at 1000 rad/s:

```python
def transfer(r, cap):
    return 1 / (1 + 1000j * r * cap)

def transfer_gradient(r, cap):
    return -1000j * transfer(r, cap) ** 2 * np.array([cap, r])

m = ec.Model(order=1)
r, cap = m.input(1000.0, std=10.0, name="R"), m.input(1e-6, std=2e-8, name="C")
filtered = ec.check_derivatives(transfer, transfer_gradient, at=[r, cap], order=1, converged=True)
print(filtered.verdict)                          # agreement
gain = abs(ec.wrap(transfer, gradient=transfer_gradient, complex_output=True)(r, cap))
print(round(gain.value, 6), round(gain.std, 6))  # 0.707107 0.007906
```

The displacements of the check are small fractions of `scale`, by default |x| for each argument. Give `scale` when the
function varies over another size: around a nominal value that is accidentally close to 0, for instance.
