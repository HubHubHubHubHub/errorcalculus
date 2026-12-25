# Published cases, computed again

Five published results are computed again with {doc}`packets` and {doc}`calibration`, and compared with the printed
numbers. In several of them these two modules bring little, and the page says where.

| You have | Tool | Case |
|---|---|---|
| a few readings of the inputs, taken together; F nearly linear | a `Model`, or `Calibration(X).variance(F)` | [Resistance and reactance](#resistance-and-reactance-from-five-readings) |
| a few independent readings; F far from linear | the estimator of your field if it has one; otherwise `"blocks"` if the readings are normal, `"direct"` if not | [Catches at sea](#catches-at-sea) |
| an estimate and a covariance, at a point where the derivatives vanish | `packets.packet(F, at=…, cov=…)` | [Comparison loss](#a-comparison-loss-estimated-at-zero) |
| a code that is itself random | `packet` on a `RandomFunction` | [A slab](#a-slab-and-a-random-solver) |
| inputs that are not normal, with a symmetric distribution | `packet(…, distribution=…)` | [The Ishigami function](#the-ishigami-function) |

## Resistance and reactance from five readings

The potential difference V, the current I and the phase φ of a circuit element are read together five times
([GUM](references.md), H.2, Table H.2, p. 86). What are the standard uncertainties of R = (V/I) cos φ, X = (V/I) sin φ and
Z = V/I? The Guide answers twice. Approach 1 propagates the means at the first order (Table H.3, p. 87). Approach 2 computes the
three outputs for each reading (Table H.4, p. 88). Both tables print 0.071, 0.295 and 0.236 Ω, for the *mean* of the five readings.

```python
import numpy as np
import errorcalculus as ec
from errorcalculus import packets
from errorcalculus.calibration import Calibration
from errorcalculus.limits import Law, RandomFunction

readings = np.array([[5.007, 19.663e-3, 1.0456], [4.994, 19.639e-3, 1.0438], [5.005, 19.640e-3, 1.0468],
                     [4.990, 19.685e-3, 1.0428], [4.999, 19.678e-3, 1.0433]])       # V, A, rad

def impedance(x):
    z = x[0] / x[1]
    return np.array([z * np.cos(x[2]), z * np.sin(x[2]), z])

five = Calibration(readings)
one = five.variance(impedance)
print(np.sqrt(one.variance).round(3))             # [0.159 0.661 0.528]
print(np.sqrt(one.variance / 5).round(4))         # [0.0713 0.2955 0.2362]
```

`"direct"`, the default, is approach 2. It gives the variance over one reading; divided by 5, that of the mean. Approach 1 is a
{class}`~errorcalculus.Model`. `"triplet"`, which assumes independent normal readings as `"blocks"` does, also reflects three
readings through their mean:

```python
m = ec.Model(order=1)
V, I, phi = m.correlated(five.mean, cov=five.cov / 5, df=4, names=["V", "I", "phi"])
print([round(q.std, 4) for q in (V / I * ec.cos(phi), V / I * ec.sin(phi), V / I)])       # [0.0711, 0.2956, 0.2363]
three = five.variance(impedance, "triplet", seed=0)
print(np.sqrt(three.variance / 5).round(4), three.evaluations)                            # [0.0712 0.2955 0.2363] 9
```

**What it shows.** The errors of one reading are between 0.1 % and 0.2 % of the values, and F is nearly linear at this scale. The
three computations agree to 0.0002 Ω. (For X, our first order rounds to 0.296, where Table H.3 prints 0.295.) `"triplet"` costs
three more evaluations and moves the results by 0.0002 Ω at most, whichever the three readings. Stay with the `Model`, or with
`"direct"`.

## Catches at sea

M. Pennington estimates the variance of catches whose logarithms are normal ([Pennington 1996](references.md)). His Table 1
(p. 501) has 50 artificial values, drawn with logarithms of mean 0 and variance 4: the true variance is 2926. One value is 1782.19, and the
sample variance is 63 320. The unbiased estimator of minimum variance, Eq. (2) of the paper (p. 499), gives 1261.

Here the logarithm is the measured quantity, and F is the exponential:

```python
catch = np.array([0.03, 0.03, 0.04, 0.09, 0.14, 0.18, 0.20, 0.22, 0.25, 0.25, 0.25, 0.27, 0.27, 0.27, 0.30, 0.38, 0.40,
                  0.42, 0.51, 0.55, 0.61, 0.74, 0.80, 0.82, 0.84, 0.86, 1.02, 1.41, 1.91, 2.08, 2.35, 2.72, 3.20, 3.21,
                  3.22, 3.26, 3.39, 4.21, 4.76, 5.61, 7.47, 8.06, 8.25, 8.80, 8.85, 9.10, 12.92, 16.94, 23.61, 1782.19])
logs = Calibration(np.log(catch))
print(round(logs.variance(np.exp, vectorized=True).variance))                 # 63320
v = logs.variance(np.exp, "blocks", blocks=100, seed=0, vectorized=True)      # warns: the average is not stable
print(round(v.variance), round(v.spread / 100**0.5))                          # 1483 263
```

`"blocks"` averages the sample variance over new sets of 50 logarithms with the same mean and variance. For normal
logarithms, its limit for many blocks is Eq. (2): both are the mean of the sample variance given these two numbers. With all the
digits of the table, the limit is 1259.

The second number is the standard error of the average over the fresh blocks, and the {class}`~errorcalculus.CalibrationWarning` is
right. The variance of a fresh block has a standard deviation of 14 000, eleven times the limit: 20 000 blocks are needed
for ± 100. The block of the data, 63 320, counts for 1/(m + 1) of the average: 49 % too much for 100 blocks, 1 % for 4900.

**What it shows.** Here the right tool is the formula of the paper, exact and free. `"blocks"` is for a function without such a
formula and for independent normal readings, as the logarithms are here. It needs very many blocks when the output is this spread.
If the readings are not normal, it can be wrong: for the four readings −1, −1, 1, 1 and F = x², 100 blocks give 1.06 without a
warning, where the sample variance is 0. Then use `"direct"`, which assumes no distribution. It is unbiased here too, and 22 times
the true variance on this sample.

## A comparison loss estimated at zero

The relative loss of a power meter is δY = X₁² + X₂². Both estimates are 0, both standard uncertainties are 0.005, and the errors
are normal with a correlation of 0.9 ([JCGM 101](references.md), 9.4.3). Table 9 (p. 48) gives a mean of 50·10⁻⁶ and a standard
uncertainty of 67·10⁻⁶, where the first order gives 0 for both. The Supplement notes that the GUM has no formula of higher order
for correlated inputs (9.4.3.1.1).

```python
def loss(x):
    return x[0] * x[0] + x[1] * x[1]

cov = 0.005**2 * np.array([[1, 0.9], [0.9, 1]])
p = packets.packet(loss, at=[0.0, 0.0], cov=cov, pairs=20_000, seed=0, vectorized=True, gradient=lambda x: 2 * x)
print(p.first_order, p.odd)                                                   # 0.0 0.0
print(f"{1e6 * p.std:.1f} ± {1e6 * p.stderr['std']:.1f}, bias {1e6 * p.bias:.1f} ± {1e6 * p.stderr['bias']:.1f}")
```

```text
68.1 ± 1.0, bias 49.6 ± 0.5
```

**What it shows.** The whole variance is in the even part, which the first order does not see. But this function is a polynomial
of degree 2 and the errors are normal: `"taylor2"` gives the exact value, 67.3, without a draw
([the same case](examples-metrology.md#the-comparison-loss-of-a-power-meter)). The packet is for a function that is not such a
polynomial, or for errors that are symmetric but not normal. A distribution that is not symmetric is refused: simulate it with
{func}`~errorcalculus.compare_methods`.

## A slab and a random solver

Particles cross three layers of thickness Δx. The cross section of each layer is uniform between Σ⁰ − Σ^Δ and Σ⁰ + Σ^Δ, and
the fraction transmitted is T = exp(−∑ Σ Δx) ([Clements et al. 2024](references.md), Eq. (21) and (23), Table 1, p. 10–11).
The authors give E[T] = 0.08378 and Var[T] = 5.504·10⁻³ (section 5.2.1, p. 11). Their solver is a Monte Carlo code: it follows a few
particles, and its noise adds to the variance. They subtract the mean of this noise (Eq. (10), p. 7).

Here the code follows 10 particles, and ξ is the error of the three cross sections, in units of Σ^Δ:

```python
dx, mean, half = (np.array(column)[:, None] for column in ([2.0, 3.0, 1.0], [0.90, 0.15, 0.60], [0.70, 0.12, 0.50]))

def solver(xi, rng):
    t = np.exp(-(dx * (mean + half * xi)).sum(axis=0))
    return (rng.random((10, xi.shape[-1])) < t).mean(axis=0)

code = RandomFunction(solver, estimand="mean")
r = packets.packet(code, at=np.zeros(3), std=1 / np.sqrt(3), distribution=Law.uniform(dim=3), pairs=100_000, seed=0, vectorized=True)
print(r)
print(f"mean {r.value + r.bias:.4f}")
```

```text
random simulator, estimand 'mean': the variance of m(x + W), m(x) = E F(x, ω)
packet of 100000 pairs, scale 1, 600000 evaluations of F
                   estimate standard error
F(x)              0.0579665
odd              0.00460433          3e-05
even            0.000927749        1.5e-05
variance         0.00553207        4.1e-05
std               0.0743779        0.00027
bias                0.02586        0.00015
affine defect    0.00103592        2.2e-05
mean 0.0838
```

**What it shows.** The variance and the mean are the published ones, within the standard errors. The odd and even parts
({doc}`packets`) are not in the paper; their exact values are 4.589·10⁻³ and 0.916·10⁻³. The first order gives 2.609·10⁻³, 47 % of the variance.

The packet brings this split and the bias, not a better precision. For the same number of runs of this code (six for each pair,
two of them at the centre), its standard error on the variance is 1.24 times that of Eq. (10) on independent draws.

## The Ishigami function

G = sin x₁ + 7 sin² x₂ + 0.1 x₃⁴ sin x₁ has three inputs uniform on [−π, π]. Its
first-order Sobol' indices are printed as S₁ = 0.3138, S₂ = 0.4424 and S₃ = 0 ([Le Gratiet et al. 2016](references.md), Eq. (63)
and (64), p. 20). The closed form gives 0.3139 for S₁. About 0, the term in x₂ is even and the two others are odd. So the even part of the variance is the variance of the term in
x₂, and its share is S₂.

```python
def ishigami(x):
    return np.sin(x[0]) + 7 * np.sin(x[1])**2 + 0.1 * x[2]**4 * np.sin(x[0])

for z in (Law.uniform(dim=3), Law.normal(dim=3)):
    g = packets.packet(ishigami, at=np.zeros(3), std=np.pi / np.sqrt(3), distribution=z, pairs=200_000, seed=0, vectorized=True,
                       gradient=lambda x: np.array([1.0, 0.0, 0.0]))
    print(f"variance {g.variance:.2f} ± {g.stderr['variance']:.2f}, even part {g.even / g.variance:.3f}, first order {g.first_order:.2f}")
```

```text
variance 13.79 ± 0.04, even part 0.444, first order 3.29
variance 69.88 ± 1.92, even part 0.088, first order 3.29
```

**What it shows.** With the uniform distribution, the share of the even part is S₂ to 0.001, its standard error. The first
order gives 24 % of the variance. The second line is the default, a normal distribution with the same standard deviations: the
variance is five times larger. State the distribution of the errors with `distribution=`. A quadrature is more precise
than any draw here: the case is a check, not a use.
