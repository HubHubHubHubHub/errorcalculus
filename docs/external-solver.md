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

The verdict is `"agreement"` (no incompatibility seen at this point, along these directions), `"incompatible"`, with a
{class}`~errorcalculus.SuppliedDerivativeWarning`, or `"undetermined"`, when the differences do not decide; `notes` then
say why. Here is a gradient with the wrong sign:

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    wrong = ec.check_derivatives(temperature, lambda k: -gradient(k), at=k0, array_input=True)
print(wrong.verdict, len(caught))                # incompatible 1
```

An incompatibility is confirmed at other steps before it is declared: up to 20 more evaluations per direction (85 in all
here). `order=1` checks the gradient only, at half the cost.

`converged=True` declares that the function is computed accurately (a formula, a direct linear solver as here, an
iterative solver of tight tolerance): a gap above 1 % is then `"incompatible"` (5 % at the second order). Without it, a
gap below 45 % of the largest derivative, and any gap at the second order, is `"undetermined"`, without a warning, because
a loose tolerance of the solver can explain it: a factor 1.5 stays in this case, and so can a wrong sign in a small component. Tighten the tolerance for the
check, give `converged=True`, and read the verdict.

**An agreement has an accuracy**: 1 % of the largest derivative for the gradient, 5 % for the second derivatives, and up to
twice as much when the differences are uncertain by nearly that limit. An error of 3 % in the second derivatives therefore
passes, and one of 8 % can. Read the gaps themselves, `gradient_gap` and `hessian_gap`: for right derivatives of a function
computed accurately, they are far below these limits.

```python
print(check.gradient_gap < 1e-4, check.hessian_gap < 1e-3)       # True True
```

If a gap is near its limit, or above it, something is probably wrong. `gradient_rtol=` and `hessian_rtol=` make the comparison
stricter.

A random direction sees a wrong component only in proportion to its size. `directions=np.eye(n)` looks along the axes, one
by one, at 8 evaluations each; the gaps are still relative to the largest component, so that a component that is small
against the others is checked by its own direction alone (`directions=[[0, 1, 0, 0]]`). For the second order, the axes read the diagonal of
the Hessian only: keep the random directions.

**Several evaluations at a time.** The displaced points are known in advance. Give the `map` of a pool, and those of
one step are computed together:

```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(4) as pool:
    same = ec.check_derivatives(temperature, gradient, at=k0, array_input=True, converged=True, map=pool.map)
print(same.verdict, same.evaluations)            # agreement 25
```

Threads are enough for a solver that runs as another program, provided that each run has its own files:
`with tempfile.TemporaryDirectory() as folder:` in the function gives a folder to each call. Runs that write the same file mix
their results, and the check then sees a noise. For a solver written in Python, take a `ProcessPoolExecutor`, with functions
defined at the level of a module, and start it under `if __name__ == "__main__":`.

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
and they are σᵢ² Hᵢᵢ, the diagonal multiplied by the variances. Check them once, at a cost of two evaluations of the
solver by column of D, after the 13 of the gradient:

```python
both = ec.check_derivatives(temperature, gradient, at=k, directional=(D, second), array_input=True, converged=True)
print(both.verdict, both.evaluations)            # agreement 21
```

Every column given is checked. With many sources of error, some of them already show an error common to all, such as a
factor 2: `directional=(D[:, :5], second[:5])`. With `converged=True`, an error in one column is seen if it exceeds 5 % to
10 % of the largest second derivative of the output, and `notes` give the number of the column, counted from 0; it can pass when
all of them are small against the first derivatives along D: the bias of curvature is then negligible.

**From the gradient alone.** Without a tangent solution, the difference of two gradients along d gives dᵀH d:

```python
t = 0.01                                         # displacements of 0.01 d
points = [k0 + e * t * d for d in D.T for e in (1, -1)]
g = [gradient(p) for p in points]                # or list(pool.map(gradient, points))
along = np.array([(g[2 * i] - g[2 * i + 1]) @ d / (2 * t) for i, d in enumerate(D.T)]).T
print(np.allclose(along, second, rtol=1e-5, atol=0))         # True
```

This takes two gradients by source of error, 8 here. `wrap` takes four by parameter, half of them to check its step (two with
`check=False`): the gain is real when a few sources move many parameters, or when the gradients are computed in
parallel. The step follows the errors, which suits small parameters too. It is not checked here: give `along` to
`check_derivatives`, as above. The same lines hold for several outputs, with a gradient (m, n).

## Several outputs of one solution

The temperatures at several points come from the same solution u. `from_derivatives` takes them together: m values, a
gradient (m, n), and second derivatives (m, r). The solutions along the directions of the errors
do not depend on the output, and are computed once:

```python
read = np.eye(M)[[19, 39, 59]]                   # reads the temperature at x = 1/4, 1/2 and 3/4
adjoints = np.linalg.solve(A.T, read.T).T        # one row by output
jacobian = np.array([[-a @ Ai @ u for Ai in pieces] for a in adjoints])                     # (3, 4)
tangents = [matrix(d) @ np.linalg.solve(A, -matrix(d) @ u) for d in D.T]
curvature = np.array([[-2 * a @ v for v in tangents] for a in adjoints])                     # (3, 4)

profile = ec.from_derivatives(k, read @ u, jacobian, directional=(D, curvature))
print(profile.std.round(6))                      # [0.046792 0.052871 0.048103]
print(round((profile[2] - profile[0]).std, 6))   # 0.016871
```

The result is a {class}`~errorcalculus.QuantityArray` (a {class}`~errorcalculus.ComplexQuantityArray` with
`complex_output=True`), whose elements keep their correlations: here is the standard deviation of a difference of two
temperatures. It is computed at once, not output by output.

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

**With many sources, the sigma points are far from the nominal point.** Each of them moves a single source, by √r standard
deviations for r sources: 2 here, but 8 for 64 sources. The solver is then read far outside the region that the errors
explore, and a gap does not say that the local description fails. `scale=1/r` brings the displacement back to one standard
deviation; the two methods are then compared for errors √r times smaller (`gamma_estimate` and `bias_estimate` bring the
results back to the errors given; `variance` and `bias` are those of the smaller errors). `"monte_carlo"` displaces
all the sources at once, each by its own error.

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
function varies over another size: around a nominal value that is accidentally close to 0, for instance. For a defect or a
misalignment, of value 0, give the quantities themselves as `at`, as here: where a value is 0, or below a tenth of its standard
deviation, the scale is then 10 standard deviations. If these are small, the curvature over them is small against the slope,
and hardly checked: for a cos δ at δ = 0 ± 0.001 and a = 2, a Hessian of the wrong sign, or null, agrees, with a note. A larger
`scale=` checks it.
