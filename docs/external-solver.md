# An external solver

A solver that computes a number from parameters is a function like another for the error calculus, provided that its
derivatives are supplied. Solvers often have them at low cost: one *adjoint* solution gives the whole gradient, and one
*tangent* solution gives a second derivative along a direction. This page takes a small solver, checks its
derivatives, and propagates the errors of its parameters.

## The solver

A bar made of four pieces in series, heated along its length, is held at temperature 0 at both ends:
−(k u′)′ = q on [0, 1], with a conductivity kᵢ on the piece i. The finite-difference matrix is A(k) = Σᵢ kᵢ Aᵢ, the
temperature is the solution of A(k) u = b, and the output is the temperature in the middle, J = cᵀu. The solver knows
nothing of `errorcalculus`:

```python
import numpy as np

M = 79                                           # interior points; 20 intervals by piece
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

check = ec.check_derivatives(temperature, gradient, at=k0, array_input=True)
print(check.verdict)                             # agreement
print(check.evaluations)                         # 25
```

The verdict is `"agreement"` (no incompatibility seen at this point, along these directions), `"incompatible"`, with a
{class}`~errorcalculus.SuppliedDerivativeWarning`, or `"undetermined"`, when the differences do not decide; `notes` then
say why. Here is a gradient whose sign was forgotten:

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    wrong = ec.check_derivatives(temperature, lambda k: -gradient(k), at=k0, array_input=True)
print(wrong.verdict, len(caught))                # incompatible 1
```

An iterative or adaptive solver is noisy, and with a loose tolerance its derivatives are not those of the exact
solution: tighten the tolerance for the check. A small gap is `"undetermined"` unless `converged=True` declares that the
function is computed accurately. A random direction sees a wrong component only in proportion to its size;
`directions=np.eye(n)` looks at the components one by one, at 8 evaluations each.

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
differences of the gradient (16 more calls of `gradient` here, half of them to check the step). For a solver that is
expensive, noisy, or already run, the next section does without them.

## Second derivatives along the errors

The curvature term of the bias is ½ Σᵢⱼ Hᵢⱼ Γ[kᵢ, kⱼ]. It does not need the whole Hessian: with D a matrix whose columns
d₁, …, dᵣ satisfy D Dᵀ = Γ, it is ½ Σ dᵀH d over these columns, one second derivative by source of error.
{func}`~errorcalculus.error_directions` gives such a D. For this solver, the derivative of u along d solves
A u′ = −B u with B = Σᵢ dᵢ Aᵢ, and dᵀH d = −2 λᵀ B u′: one more solution by direction.

```python
D = ec.error_directions(k)                       # one column by source of error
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
other (`T2 * 2`, `ec.log(T2)`, `ec.contributions(T2)`). It compares D Dᵀ with the covariance of the inputs. The
**diagonal of the Hessian is not enough** when the inputs are correlated, and giving it is refused:

```python
try:
    ec.from_derivatives(k, c @ u, gradient(k0), directional=(np.eye(4), [1.0, 1.0, 1.0, 1.0]))
except ec.InputError as error:
    print(str(error)[:67])
```

```text
the directions D do not rebuild the covariance matrix of the inputs
```

For independent inputs, D = diag(σ₁, …, σₙ) and the second derivatives are σᵢ² Hᵢᵢ: the diagonal is then enough, with the
variances.

## Is this local description enough?

The derivatives describe the function at the nominal point. {func}`~errorcalculus.compare_methods` sets them against
evaluations of the solver at displaced points, here 9 of them:

```python
f = ec.wrap(temperature, gradient=gradient, array_input=True)
both = ec.compare_methods(f, [k], methods=("calculus", "sigma_points"), vectorized=False)
points = both.results["sigma_points"]
print(round(points.variance ** 0.5, 6), round(points.bias, 6))   # 0.053188 0.002696
```

`vectorized=False` calls the solver point by point; `[k]` is the list of its arguments, here one array.

## A complex output

An amplitude, an impedance or a transfer function is complex. With `complex_output=True`, the function and its
derivatives with respect to the real parameters may be complex, and the result is a
{class}`~errorcalculus.ComplexQuantity` ({doc}`complex-quantities`). A low-pass filter at the angular frequency 1000:

```python
def transfer(r, cap):
    return 1 / (1 + 1000j * r * cap)

def transfer_gradient(r, cap):
    return -1000j * transfer(r, cap) ** 2 * np.array([cap, r])

m = ec.Model(order=1)
r, cap = m.input(1000.0, std=10.0, name="R"), m.input(1e-6, std=2e-8, name="C")
filtered = ec.check_derivatives(transfer, transfer_gradient, at=[r, cap], order=1, scale=[1000.0, 1e-6])
print(filtered.verdict)                          # agreement
gain = abs(ec.wrap(transfer, gradient=transfer_gradient, complex_output=True)(r, cap))
print(round(gain.value, 6), round(gain.std, 6))  # 0.707107 0.007906
```

`scale` gives the size of the displacements over which the function varies; by default it is max(|x|, 1), which is far
too large for a capacitance of 1e-6: the verdict would be `"undetermined"`.
