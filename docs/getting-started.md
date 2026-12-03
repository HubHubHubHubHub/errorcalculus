# Getting started

## Install

```sh
python -m pip install errorcalculus
```

Python 3.10 or later. NumPy is the only dependency; SciPy is used when it is installed.

## First order: error variances

A model holds the error sources and fixes the order of the calculus. At order 1, only error variances are propagated
(the calculus of Gauss).

```python
import errorcalculus as ec

m = ec.Model(order=1)
x = m.input(2.0, std=0.1, name="x")
y = m.input(3.0, std=0.2, name="y")

f = x * ec.exp(y / 10)
print(f)                   # 2.6997176151520064 ± 0.1453842429031768
print(f.gamma)             # 0.021136578084529907, the error variance Γ[f]
print(dict(f.sharp))       # {'x': 0.13498588075760032, 'y': 0.05399435230304014}
print(ec.contributions(f)) # {'x': 0.01822118800390509, 'y': 0.0029153900806248158}
```

Asking for a bias at order 1 raises {class}`~errorcalculus.FirstOrderError`:

```python
f.bias   # FirstOrderError: a first-order model does not propagate biases: declare the model with order=2 ...
```

## Second order: error variances and biases

```python
m = ec.Model(order=2)
x = m.input(2.0, std=0.1, bias=0.01, name="x")
y = m.input(3.0, std=0.2, name="y")        # bias not declared

f = x * ec.exp(y / 10)
print(f)                     # 2.6997176151520064 ± 0.1453842429031768 [bias 0.014038531598790434]
s = f.summary(scale=1.0)
print(s.corrected_value)     # 2.713756146750797, value + s·A
print(s.assumed_zero_bias)   # ('y',)
```

The bias of `y` was not declared: it is taken as zero, and every result that depends on `y` says so. With
`Model(order=2, require_bias=True)`, an undeclared bias raises {class}`~errorcalculus.MissingBiasError` instead.

## Correlated inputs

```python
m = ec.Model(order=2)
a, b = m.correlated([1.0, 2.0], std=[0.1, 0.2], corr=[[1.0, 0.5], [0.5, 1.0]], bias=[0.0, 0.0],
                    names=["a", "b"])
g = a * b
print(ec.gamma(a, b))                  # 0.010000000000000002
print(ec.covariance_matrix([a, b]))    # [[0.01 0.01] [0.01 0.04]]
print(g.bias)                          # 0.010000000000000002 = Γ[a, b]
```

## Arrays and linear algebra

```python
import numpy as np

m = ec.Model(order=2)
v = m.input_array([1.0, 2.0, 3.0], std=0.1, bias=0.0, name="v")
w = np.sqrt(v * v + 1)                 # NumPy ufuncs are routed to the error calculus
print(w.values, w.std, w.bias)

A = m.input_array([[2.0, 1.0], [1.0, 3.0]], std=0.01, bias=0.0, name="A")
x = ec.linalg.solve(A, np.array([1.0, 2.0]))
print(x.values, x.std, x.bias)         # [0.2 0.6] [0.004 0.00282843] [-4.e-06  8.e-06]
```

## Your own functions

A function written with the functions of `errorcalculus` (or with the supported NumPy ufuncs) takes quantities as
it takes numbers. Any other function can be wrapped, with its derivatives or without them (they are then computed by
centred differences, and checked by step halving):

```python
@ec.wrap
def h(u, t):
    return u * np.sin(t)      # called with floats

m = ec.Model(order=2)
u = m.input(1.5, std=0.05, bias=0.0, name="u")
t = m.input(0.3, std=0.01, bias=0.0, name="t")
print(h(u, t))                # 0.4432803099920093 ± 0.02058350645646124 [bias -2.21640150894018e-05]
```

The gradient and the Hessian of a function are available exactly:

```python
grad, hess = ec.sensitivities(lambda p, q: p * ec.sin(q), at=[1.5, 0.3], hessian=True)
```

## Comparing methods

{func}`~errorcalculus.compare_methods` computes the same model with other methods (see {doc}`comparison`):

```python
m = ec.Model(order=2)
x = m.input(1.0, std=1.0, bias=0.0, name="x")
cmp = ec.compare_methods(lambda x: ec.exp(x), [x], scale=1e-4, seed=1,
                         methods=("calculus", "sigma_points", "monte_carlo", "taylor2"))
print(cmp.table())
```

```text
method                value      variance           std          bias evaluations
---------------------------------------------------------------------------------
calculus            2.71828   0.000738906     0.0271828   0.000135914           1
sigma_points        2.71828    0.00073893     0.0271833   0.000135915           3
monte_carlo         2.71828   0.000736656     0.0271414   0.000135483     1000001
taylor2             2.71828   0.000738943     0.0271835   0.000135914           2
```
