# Tutorial: from an error germ to (Γ, A)

This page walks through `errorcalculus.limits`, the second layer of the library (a provisional API: see the
{doc}`api` page for what may still change before 1.0; germs are not picklable, except those of
`ErrorStructure.germ`: separate processes should receive the parameters and the seed, and rebuild the germ). The first layer takes (Γ, A) of the inputs as given and propagates them; the
second starts one step earlier, from an *error germ*: a way of perturbing a point x into x̃ at a scale s = ε², with
the error variance and the bias of F at x defined as the limits

$$
\Gamma[F](x) = \lim_{s\to 0} \frac{E[(F(\tilde x) - F(x))^2]}{s}, \qquad
A[F](x) = \lim_{s\to 0} \frac{E[F(\tilde x) - F(x)]}{s}
$$

([Bouleau 2003](references.md), chap. I § 2.1, p. 3, and chap. II, eq. (13), p. 27).

**Whose method.** Estimating the bias by drawing points in a neighbourhood of x, averaging F(X) − F(x) (and, for Γ,
its square) and letting the radius of the neighbourhood go to 0 is the method of N. Bouleau, *The Mathematics of
Errors* ([Bouleau 2021](references.md), section 11.1, "The Bias Simulated by Clusters", p. 249–251). Bouleau suggests
drawing the points under several distributions to see whether the choice matters (p. 250), and section 18.2.1, p. 406, leaves
open "what distribution to take for the cluster". What the library adds is that distribution as an argument of a
function (a germ, with its noise), the measured order of convergence, the extrapolation to s = 0, the error indicators
and, under sampling, standard errors.

## 1. The limits at a point

The additive germ perturbs x into x̃ = x + s·b + √s·σz, z a standard normal noise. For F(x) = x² at x = 1.5 with
σ = 0.3 and b = 0.05, Γ[F] = (2x)²σ² = 0.81 and A[F] = 2x·b + σ² = 0.24.

```python
import numpy as np
from errorcalculus import limits as lim

germ = lim.additive(std=0.3, bias=0.05)
e = lim.emergence(lambda x: x * x, germ, at=1.5)
print(e.gamma, e.gamma_error)   # 0.8099999999999917 1.5437734211006073e-12
print(e.bias, e.bias_error)     # 0.2399999999979098 9.236669287532742e-12
print(e.table())
```

The table gives the two quotients at each scale (4 scales from 1e-2, divided by 4 each time), the limits extrapolated
to s = 0 with their indicators, and the observed order of convergence: 1 in s for a symmetric noise. In the tables of this layer,
the number after ± is the error indicator of the limit (a numerical error), not the standard deviation of an error.

```text
      scale        bias_rate    second_moment    variance_rate  fourth_rate   rounding
--------------------------------------------------------------------------------------
       0.01         0.240025       0.81127821       0.81070209      0.01982    8.7e-14
     0.0025       0.24000625     0.8103195131     0.8101755056     0.004929    3.2e-13
   0.000625     0.2400015625     0.8100798758     0.8100438754     0.001231    1.2e-12
  0.0001563     0.2400003906     0.8100199688     0.8100109688    0.0003076    4.9e-12
limit: A = 0.239999999998 ± 9.2e-12   Γ = 0.81 ± 1.5e-12   (A extrapolated, Γ extrapolated)
order in s: A 1.000   Γ 1.000
```

## 2. The same Γ, another bias

Γ depends on the noise only through its covariance; A also depends on its mean at order s, that is on the germ. The
Ornstein–Uhlenbeck germ of {func}`~errorcalculus.limits.mehler` (x̃ = e^{−s/2}x + √(1 − e^{−s}) z) has, for
F(x) = x² at x = 1.5, Γ[F] = 4x² = 9 and A[F] = 1 − x² = −1.25: the drift −x/2 of the germ enters the bias.

```python
e = lim.emergence(lambda x: x * x, lim.mehler(), at=1.5)
print(e.gamma, e.bias)          # 9.000000000000004 -1.2500000000004186
```

## 3. The bridge with the first layer

{meth}`Germ.from_inputs <errorcalculus.limits.Germ.from_inputs>` is the germ of the inputs of a model: their
covariance and their biases. On it, the limits are the error variance and the bias that the first layer propagates
(guarantee G40).

```python
import errorcalculus as ec

m = ec.Model(order=2)
x = m.input(1.5, std=0.3, bias=0.05, name="x")
y = m.input(-0.4, std=0.2, name="y")
q = x * ec.exp(y)
e = lim.emergence(lambda a, b: a * np.exp(b), lim.Germ.from_inputs([x, y]))
print(q.gamma, e.gamma)         # 0.08087921354109989 0.08087921354110247
print(q.bias, e.bias)           # 0.05362560368285116 0.05362560368279756
```

The limits of `emergence` agree with the first layer to about twelve digits here; their last digits come from
quadrature and extrapolation, and they can differ from one machine to another with its mathematical library.

## 4. Checking a germ

{func}`~errorcalculus.limits.check_germ` checks at a point the three conditions that the library asks of an error
germ ((T1) E[δ]/s has a limit, (T2) so has E[δδᵀ]/s, (T3) E|δ|⁴/s goes to 0, with δ = x̃ − x), then tells its regime:
*strongly random* when the variance of δ is of the order of s (the additive and Mehler germs), *weakly random* when it vanishes faster than s while the
drift E[δ]/s has a non-zero limit (a shift s·b alone: the sensitivity calculus suffices), *negligible* when both vanish
faster than s (Γ = 0 and A = 0 at this gauge), and *not resolved* when the numbers do not settle. Weakly and strongly
random are the classes of [Bouleau 2021](references.md), chap. 4, § 4.1, p. 41–43, who compares the conditional bias
and variance of the error; reading them at the gauge s, and the classes negligible and not resolved, are the
library's. ("At the gauge s" means that the moments of δ are divided by s, and "at the gauge s²", below, that they are
divided by s².)

```python
for name, germ in [("additive", lim.additive(std=1.0)), ("mehler", lim.mehler()),
                   ("shift s", lim.Germ(lambda x, s: x + s, noise=None)),
                   ("s² + s z", lim.Germ(lambda x, z, s: x + 0.7 * s * s + 0.3 * s * z, noise=lim.Law.normal()))]:
    print(name, lim.check_germ(germ, at=0.5).regime)
# additive strongly random
# mehler strongly random
# shift s weakly random
# s² + s z negligible
```

For a negligible germ, the report says at which gauge its regime would be read: for δ = 0.7 s² + 0.3 s z, the drift
and the variance are both of order s², so that at the gauge s² the germ is strongly random.

```python
report = lim.check_germ(lim.Germ(lambda x, z, s: x + 0.7 * s * s + 0.3 * s * z, noise=lim.Law.normal()), at=0.5)
print(report.table())
```

```text
      scale         drift[0]         cov[0,0]        trace cov       fourth
---------------------------------------------------------------------------
       0.01            0.007       0.00090049       0.00090049    2.433e-08
     0.0025          0.00175  0.0002250076563  0.0002250076563    3.797e-10
   0.000625  0.0004374999999  5.625011963e-05  5.625011963e-05    5.933e-12
  0.0001563  0.0001093750001  1.406250187e-05  1.406250187e-05     9.27e-14
order in s: drift 1.000   covariance 1.000   fourth to 0 3.000
drift limit (decision radius): 2.46019e-13 (± 2.4e-12)
regime: negligible
note: quadrature of the noise: 20 nodes
note: E[δ]/s and E[δ δᵀ]/s both go to 0 (|lim E[δ]/s| ≤ 2.38e-12: rounding and the gap between two Richardson steps): numerically, at this scale the germ carries no error (Γ = 0 and A = 0; a diagnostic on these scales, not a proof); its regime in the sense of the bias against the variance is read at another gauge
note: observed: E[δ] of order s^2, Var δ of order s^2; at the gauge s^2 the germ is strongly random (the variance is not negligible beside the bias)
```

The drift limit is called 0 within a decision radius: the rounding, and the gap between the Richardson step at the
smallest scales and the same step one scale earlier; when these two steps disagree the regime is *not resolved*.
Under sampling the radius is about 4 standard errors of the drift limit, and *negligible* only says that the drift
is not distinguished from 0 at that radius: a drift below it is not excluded. More draws lower the radius as 1/√n.
For δ = 0.01 s + 0.3 s z given as a black box (A = 0.01):

```python
shift = lim.Germ.from_sampler(lambda rng, x, s: x + 0.01 * s + 0.3 * s * rng.standard_normal(x.shape))
for n in (10_000, 40_000):
    r = lim.check_germ(shift, at=0.5, n_samples=n, seed=1)
    print(n, r.regime, r.drift_limit, r.drift_limit_radius)
# 10000 negligible [0.00560538] [0.01198759]
# 40000 weakly random [0.00891365] [0.00603772]
```

The regimes of `check_germ` are numerical diagnostics on the scales given, not proofs; their thresholds may change
before 1.0 (the module is a provisional API).

A germ that has no limit at a point is reported as *not resolved*. A graduation of step a, x̃ = a·round(x/a), with
s = a²/12, gives at x = 1/3 and steps 0.4/2^k a constant (Δx)²/s = 4/3 from the second step on, a false limit; but its
drift E[δ]/s diverges, so that (T1) refuses it.

```python
def graduation():
    return lim.Germ(lambda x, s: np.sqrt(12 * s) * np.round(x / np.sqrt(12 * s)), noise=None, name="graduation")

scales = (0.4 / 2.0 ** np.arange(4)) ** 2 / 12
print(lim.check_germ(graduation(), at=1 / 3, scales=scales).regime)   # not resolved
```

A constant sequence can fool a single sequence of scales: the drift δ = s·(1 + ½ sin(2π log₄(s/0.01))) is exactly
s on the default scales 1e-2/4^k. A second sequence of scales (the first times 0.618) sees the oscillation.

```python
wiggle = lim.Germ(lambda x, s: x + s * (1 + 0.5 * np.sin(2 * np.pi * np.log(s / 1e-2) / np.log(4))), noise=None)
print(lim.check_germ(wiggle, at=0.4).regime)   # not resolved
```

## 5. Averaged limits: the Euler scheme

Averaged over a distribution of x, the brackets may converge where the limits at a point do not.
{func}`~errorcalculus.limits.weak_limits` averages them over Y ~ `law`. The same graduation has an averaged limit:
under X ~ N(0, 1), E[(Δ(x²))²]/s → 4, that is twice the energy ℰ[x²] = E[(2x)²]/2 = 2.

```python
w = lim.weak_limits(lambda t: t * t, lambda t: t * t, graduation(), law=lim.Law.normal(), scales=scales,
                    n_samples=200_000, seed=3)
print(w.method, f"{2 * w.energy:.3f} ± {2 * w.errors['energy']:.3f}")     # sampling 3.990 ± 0.084
```

The Euler scheme of the Ornstein–Uhlenbeck process, X_{k+1} = X_k(1 − h/2) + √h ξ_{k+1}, X_0 = 1, h = 1/N, is affine
in its draws: X_N = m_N + Σ b_k ξ_k is normal N(m_N, v_N). A germ on the draws ξ becomes, on X_N, the same germ
(additive Gaussian or Mehler), so that at N = 100 the computation reduces to dimension 1. Twice the energy of x²,
E[(Δ(X_N²))²]/s, tends to 4(m_N² + v_N)v_N for both germs, with different values at each scale:

```python
import math

N = 100
h = 1.0 / N
q = 1.0 - h / 2.0
mN = q**N
vN = math.fsum((math.sqrt(h) * q ** (N - k)) ** 2 for k in range(1, N + 1))
law = lim.Law.normal(mean=mN, std=math.sqrt(vN))
for name, germ in [("additive", lim.additive(std=math.sqrt(vN))), ("mehler", lim.mehler(mean=mN, std=math.sqrt(vN)))]:
    w = lim.weak_limits(lambda t: t * t, lambda t: t * t, germ, law=law, scales=[0.04, 0.01, 0.0025])
    print(name, [f"{2 * v:.4f}" for v in w.table_values["energy"]], f"{2 * w.energy:.4f}")
# additive ['2.5909', '2.5546', '2.5456'] 2.5425
# mehler ['2.5264', '2.5385', '2.5415'] 2.5425
```

These are the values at ε = 0.2, 0.1 and 0.05 and the limit (guarantee G27). The four biases of a pair (φ, χ),
of which the energy is one, are the subject of {doc}`four-biases`.

## 6. Finite forms

The Ornstein–Uhlenbeck structure on N(0, 1) also has finite forms: ℰ_τ[f] = E[f (f − P_τ f)]/τ, with P_τ the
semigroup at time τ. On the normalised Hermite polynomials h_q, ℰ_τ[h_q] = (1 − e^{−qτ/2})/τ, which increases to
q/2 as τ → 0 (guarantee G29).

```python
from numpy.polynomial import hermite_e

def h(q):
    return lambda t: hermite_e.hermeval(t, [0] * q + [1]) / math.sqrt(math.factorial(q))

for q in (1, 2, 4):
    print(q, [f"{lim.finite_form(h(q), tau=tau):.4f}" for tau in (0.5, 0.1, 0.01)])
# 1 ['0.4424', '0.4877', '0.4988']
# 2 ['0.7869', '0.9516', '0.9950']
# 4 ['1.2642', '1.8127', '1.9801']
```

A Mehler coupling has three parametrisations: the time τ, the correlation r = e^{−τ/2}, and the quadratic gauge
s = 2(1 − r), for which E[(Ỹ − Y)²] = 2(1 − r) = s exactly under N(0, 1). {class}`~errorcalculus.limits.MehlerGauge` converts between them and composes couplings (the times
add):

```python
g = lim.MehlerGauge.from_scale(0.04)
print(g.tau, g.r)                         # 0.0404054146350389 0.98
print(g.compose(g).tau, g.compose(g).scale)   # 0.0808108292700778 0.0792
```

## What the numbers do not show

A quotient that converges for some F does not show that the limit exists for every F, nor that the error structure
is closable; nothing in the module is called `closable`. The indicators estimate the error of the extrapolation and of
the rounding; their margin and their known silences are listed in the {doc}`guarantees <GUARANTEES>` (G25–G40).
