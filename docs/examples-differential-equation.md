# Examples: a differential equation

The parameters of a differential equation are measured, hence uncertain. How large is the error of the solution, at each
time? This page answers in two ways: by running an integrator, unchanged, on quantities; then with a solver that knows
nothing of `errorcalculus` and gives its own derivatives. The equation has a solution in closed form, against which the
tests compare every result below.

## The equation

A population of N₀ individuals grows at the rate r and saturates at the capacity K (the logistic equation):

  N′ = r N (1 − N/K), N(0) = N₀,  with the solution N(t) = K / (1 + (K/N₀ − 1) e^(−rt)).

The three parameters come from independent measurements: r = 0.80 ± 0.04 per hour, K = 1000 ± 50, N₀ = 20 ± 2 (one
standard deviation).

## An integrator written for numbers

This is the classical Runge–Kutta method of order 4, with a fixed step h. It only adds and multiplies, so that it runs
on numbers, on NumPy arrays and on quantities:

```python
import numpy as np

def rk4(f, y, h, steps):
    """The solution of y' = f(y) at the times 0, h, 2h, ..., steps*h."""
    path = [y]
    for _ in range(steps):
        k1 = f(y)
        k2 = f(y + h / 2 * k1)
        k3 = f(y + h / 2 * k2)
        k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(y)
    return path

def population(r, K, N0, h=0.5, steps=24):
    return rk4(lambda N: r * N * (1 - N / K), N0, h, steps)

print(round(population(0.8, 1000.0, 20.0)[12], 2))   # 712.56, at t = 6 h
```

Declare the parameters as inputs, and call the same function:

```python
import errorcalculus as ec

m = ec.Model(order=2)
r = m.input(0.80, std=0.04, bias=0.0, name="r")
K = m.input(1000.0, std=50.0, bias=0.0, name="K")
N0 = m.input(20.0, std=2.0, bias=0.0, name="N0")

path = population(r, K, N0)                          # a list of 25 quantities, one every half hour
hours = [2, 4, 6, 8, 12]
N = ec.array([path[2 * t] for t in hours])
print(N.values.round(1))                             # [91.8 333.6 712.6 924.7 996.7]
print(N.std.round(1))                                # [10.8 42.5 59.  48.7 49.7]
print(N.bias.round(2))                               # [0.14 0.04 -4.35 -3.85 -0.42]
```

**The standard deviation** grows with the population, passes by a maximum near 6 h, then settles at 50, that of the
capacity.

**The bias** is the mean of the solutions over the errors of the parameters, minus the solution at their nominal values.
Here the mean population at 6 h is about 708, not 713: the mean of the solutions is not the solution for the mean
parameters. This is what to compare with the average of many cultures whose parameters vary; to correct a single result,
see {doc}`examples-metrology` for the sign. The bias is small against the standard deviation here; it goes as its
square, so that it would be four times larger for errors twice as large.

### Which parameter matters, and when

```python
for name, part in ec.contributions(N).items():
    print(f"{name:<3}", (part / N.gamma).round(2))
```

```text
r   [0.38 0.7  0.69 0.21 0.  ]
K   [0.   0.02 0.18 0.77 1.  ]
N0  [0.62 0.28 0.13 0.02 0.  ]
```

These are shares of the error variance, at 2, 4, 6, 8 and 12 h: the initial number first, then the rate, and in the end
the capacity alone. To know the population at 4 h better, measure the rate; at 12 h, that would be useless.

### Two instants are correlated

The errors of the parameters are the same at all times. The values of the solution at two times therefore have
correlated errors:

```python
print(ec.correlation_matrix(N).round(2))
```

```text
[[1.   0.94 0.8  0.42 0.06]
 [0.94 1.   0.94 0.57 0.16]
 [0.8  0.94 1.   0.81 0.46]
 [0.42 0.57 0.81 1.   0.89]
 [0.06 0.16 0.46 0.89 1.  ]]
```

Neighbouring times share their errors, the beginning and the end hardly do. The quantities carry these correlations: any
function of several instants takes them into account. For the growth between 4 h and 6 h:

```python
growth = path[12] - path[8]
print(round(growth.std, 1))                          # 24.1
print(round(np.hypot(path[12].std, path[8].std), 1)) # 72.8, wrong: as if the two errors were independent
```

### Is the local description enough?

The error calculus describes the solution near the nominal parameters. {func}`~errorcalculus.compare_methods` sets it
against a simulation (the integrator also runs on arrays of samples), here at 6 h:

```python
def at_six(r, K, N0):
    return population(r, K, N0)[12]

check = ec.compare_methods(at_six, [r, K, N0], methods=("calculus", "monte_carlo"), n_samples=200_000, seed=1)
for name, result in check.results.items():
    print(f"{name:<12}{result.variance ** 0.5:6.1f}{result.bias:7.2f}")
```

```text
calculus      59.0  -4.35
monte_carlo   59.0  -4.26
```

The two agree to 2 % on the bias. (The gap is five times the statistical error of the simulation, `bias_stderr`: it
comes from the terms of higher order, which the error calculus leaves out.)

## The error of the integrator is another error

A numerical solution is wrong even when the parameters are exact, because the step is finite. **The standard deviation
says nothing of this error**: it is that of the numerical solution as computed. Here is the population at 6 h with four
sizes of the step; `error` is its difference from the closed form:

```python
def closed_form(t, r=0.8, K=1000.0, N0=20.0):
    return K / (1 + (K / N0 - 1) * np.exp(-r * t))

print("  h     error     std    bias")
for steps in (6, 12, 24, 48):
    q = population(r, K, N0, h=12 / steps, steps=steps)[steps // 2]
    print(f"{12 / steps:<5}{q.value - closed_form(6):8.3f}{q.std:8.2f}{q.bias:8.3f}")
```

```text
  h     error     std    bias
2.0    -8.736   58.40  -4.338
1.0    -0.858   58.96  -4.358
0.5    -0.068   59.04  -4.354
0.25   -0.005   59.05  -4.354
```

With h = 2, the standard deviation is right to 1 % while the value is wrong by 8.7: less than the standard deviation,
but twice the bias. To use the standard deviation, a discretisation error well below it is enough; **to use the bias,
the discretisation error must be well below the bias**, which asks for a smaller step.

Without a closed form, halve the step. For a method of order 4 the error is divided by about 16, and 16/15 of
the difference estimates it:

```python
coarse, fine = population(0.8, 1000.0, 20.0)[12], population(0.8, 1000.0, 20.0, h=0.25, steps=48)[24]
print(round((coarse - fine) * 16 / 15, 3))           # -0.068
```

## An external solver, with its sensitivities

A solver of a library, or written in another language, does not run on quantities. It can compute its derivatives
instead. The derivative S_p of the solution with respect to a parameter p obeys the *sensitivity equation*, obtained by
differentiating the equation N′ = f(N, p):

  S_p′ = (∂f/∂N) S_p + ∂f/∂p,  S_p(0) = ∂N(0)/∂p.

It is solved together with the equation: here four unknowns, N, S_r, S_K and S_N₀.

```python
def run(p):
    """The solution at the times of `hours` (5), and its derivatives with respect to r, K, N0 (5 x 3): numbers only."""
    r, K, N0 = p

    def f(z):
        N, S = z[0], z[1:]
        source = np.array([N * (1 - N / K), r * N ** 2 / K ** 2, 0.0])          # the derivatives of f in r, K, N0
        return np.concatenate([[r * N * (1 - N / K)], r * (1 - 2 * N / K) * S + source])

    z = np.array(rk4(f, np.array([N0, 0.0, 0.0, 1.0]), 0.1, 120))[[10 * t for t in hours]]
    return z[:, 0], z[:, 1:]

def solution(p):
    return run(p)[0]

def jacobian(p):
    return run(p)[1]
```

A sensitivity equation is easily written wrong. Compare the derivatives with differences of the solution, once
({doc}`external-solver`):

```python
p0 = [0.80, 1000.0, 20.0]
verdict = ec.check_derivatives(solution, jacobian, at=p0, array_input=True, converged=True).verdict
print(verdict)                                       # agreement
```

Then wrap the solver. `n_outputs=5` announces the five times:

```python
solver = ec.wrap(solution, gradient=jacobian, n_outputs=5, array_input=True)
N_ext = ec.array(solver([r, K, N0]))
print(N_ext.values.round(1))                         # [91.8 333.6 712.6 924.7 996.7]
print(N_ext.std.round(1))                            # [10.8 42.5 59.  48.7 49.7]
print(N_ext.bias.round(2))                           # [0.14 0.04 -4.35 -3.85 -0.42]
print(round((N_ext[2] - N_ext[1]).std, 1))           # 24.1
```

The results are the same, correlations between instants included. The bias comes from differences of the jacobian,
computed by `wrap`: their step is about 10⁻⁴ · max(|p|, 1), so give `step=` when a parameter is much smaller than 1. A
model with `order=1` does without them.

With SciPy, only `run` changes. Ask for a tight tolerance: the differences would amplify the noise of a loose one.

```py
from scipy.integrate import solve_ivp

def run(p):
    r, K, N0 = p

    def f(t, z):
        N, S = z[0], z[1:]
        source = np.array([N * (1 - N / K), r * N ** 2 / K ** 2, 0.0])
        return np.concatenate([[r * N * (1 - N / K)], r * (1 - 2 * N / K) * S + source])

    z = solve_ivp(f, (0, 12), [N0, 0.0, 0.0, 1.0], t_eval=hours, rtol=1e-10, atol=1e-10).y
    return z[0], z[1:].T

print(solution(p0).round(1))                         # [91.8 333.6 712.6 924.7 996.7]
```

## What it costs

- **The integrator on quantities** calls the right-hand side as often as on numbers, 4 times per step, but each
  operation propagates a standard deviation and a bias: on one laptop, the 24 steps take 5 ms instead of 0.02 ms, and
  2.5 ms at order 1. The time grows with the number of error sources. Nothing has to be derived by hand: the simplest
  way for a small system.
- **The solver with sensitivities** solves 1 + n times as many equations for n parameters, once for the standard
  deviations, and here 12 more times for the bias (two runs per parameter, and as many to check the step). The solver
  keeps its speed: the way for a large system or an existing code. When one run is long,
  {func}`~errorcalculus.from_derivatives` takes the results of runs already made.
- **A simulation** needs a run per sample, and as many samples as the bias asks for: to see a bias ten times smaller
  than the standard deviation, with a statistical error of 10 % of the bias, about 10 000 independent runs.

## Your own equation

A system is written with `np.array`, which holds quantities as it holds numbers. Two successive reactions A → B → C, of
rates k₁ and k₂ taken from the same fit, hence correlated; the amount of B after 4 h:

```python
def reactions(k1, k2, h=0.1, steps=40):
    return rk4(lambda y: np.array([-k1 * y[0], k1 * y[0] - k2 * y[1]]), np.array([1.0, 0.0]), h, steps)

k1, k2 = m.correlated([0.7, 0.3], std=[0.05, 0.04], corr=[[1.0, 0.4], [0.4, 1.0]], bias=0.0, names=["k1", "k2"])
B = reactions(k1, k2)[-1][1]
print(round(B.value, 4), round(B.std, 4), round(B.bias, 4))          # 0.4207 0.0428 0.0017
print(round(reactions(0.7, 0.3)[-1][1], 4))          # 0.4207, the same function on numbers
```

1. Write the right-hand side with `+ - * /`, powers, and `np.exp`, `np.sin`…, which take numbers and quantities; apply
   these functions to the components, `np.exp(y[0])`, because NumPy refuses `np.exp(y)` when `np.array` holds
   quantities. If the right-hand side depends on the time, make the time one more unknown, of derivative 1.
2. Run it on numbers and choose the step: halve it until the change is well below the standard deviation, or below the
   bias if you use it.
3. Declare the parameters and the initial values that are uncertain, with their correlations (`m.correlated`) when they
   come from the same fit.
4. Do not run on quantities an integrator that adapts its step: the step would carry an error of its own (`solve_ivp` of
   SciPy refuses quantities). Use its sensitivities.
