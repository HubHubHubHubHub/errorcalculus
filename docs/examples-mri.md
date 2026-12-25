# Examples: the magnitude of an MRI signal

A magnetic resonance image shows the magnitude |z| of a complex signal z. The noise of its real and imaginary parts has mean 0, but that of the
magnitude does not: without any signal, the mean of the image is 1.25 σ, σ being the standard deviation of the noise of each part. This page
shows from which signal on the first order is enough, and how to find a weak signal with its error. It applies to the magnitude of any complex
measurement with such a noise.

The magnitude has the distribution of Rice, if the noises of the two parts are normal and independent, with the same σ. Its mean and its variance
are known exactly ([Xie et al. 2026](references.md), eq. (4) to (7)). `errorcalculus.applications.mri` (provisional API) computes them, with
NumPy alone.

## When is the first order enough?

A signal of 3 and a noise σ = 1 on each part:

```python
import numpy as np
import errorcalculus as ec
from errorcalculus.applications import mri

m = ec.Model(order=2)
real = m.input(3.0, std=1.0, bias=0.0, name="real")
imaginary = m.input(0.0, std=1.0, bias=0.0, name="imaginary")
r = ec.hypot(real, imaginary)
print(f"{r:.4f}")                                              # 3.0000 ± 1.0000 [bias 0.1667]
print(round(r.value + r.bias, 4), round(mri.rice_mean(3.0, 1.0), 4))      # 3.1667 3.1726
print(r.std, round(mri.rice_variance(3.0, 1.0) ** 0.5, 4))      # 1.0 0.9668
```

The bias σ²/(2 signal) explains nearly all the excess of the mean; the standard deviation is 3 % too large. For other signals, in units of σ:

| To | the mean with its bias, from | the standard deviation, from | the mean without its bias, from |
|---|---|---|---|
| 5 % | signal = 1.3 σ | 2.6 σ | 10 σ |
| 1 % | 2.6 σ | 5.2 σ | 50 σ |

(% of σ for the mean, of the exact value for the standard deviation.) Averaging many pixels does not remove the bias of a mean.
The first-order standard deviation is always too large.

The usual second-order term of the variance does not help: it gives 1.056 for a signal of 3, and the exact variance is 0.935. It leaves out the
third derivatives, whose contribution is of the same order (see [Second-order Taylor moments](comparison.md#second-order-taylor-moments)).

## The signal of a region, corrected

A region of 400 pixels with the same signal, and a background of 2000 pixels without signal. The data are simulated: signal 60, σ = 40.
Convert a real image, often stored as short integers, with `image.astype(float)`: the squares taken below would overflow without a message.

```python
rng = np.random.default_rng(3)

def image(signal, sigma, pixels):
    noise = sigma * rng.standard_normal((2, pixels))
    return np.hypot(signal + noise[0], noise[1])

region, background = image(60.0, 40.0, 400), image(0.0, 40.0, 2000)

m = ec.Model(order=2)
mean = m.readings(region, bias=0.0, name="region")             # the average, and its standard error
power = m.readings(background**2, bias=0.0, name="background")
sigma = ec.sqrt(power / 2)                                     # without signal, the mean of the square is 2σ²
signal = mri.signal_from_mean(mean, sigma)
print(f"{mean:.1f} | {sigma:.2f} | {signal:.1f}")
print({k: round(v, 2) for k, v in ec.contributions(signal).items()})
```

```text
76.0 ± 1.7 [bias 0] | 40.21 ± 0.44 [bias -0.002] | 61.1 ± 2.4 [bias -0.03]
{'region': 5.47, 'background': 0.21}
```

The average of the region is 16 above the signal, 9 times its standard error. `signal_from_mean` finds the signal whose exact mean is this
average, and propagates the errors of the average and of σ: 61.1 ± 2.4, for a true value of 60. The second line gives the parts of the variance
of the result: here σ is known well enough. The error bar is larger than that of the average, because at a weak signal the mean magnitude
changes little when the signal changes. Over 4000 simulated images, the signals found have a mean of 60.0 and a standard deviation of 2.4.
For the error of each pixel of an image, give quantities, `m.input_array(means, std=errors, bias=0.0)`: the mean of the scans in each pixel, and
its standard error. In place of quantities, numbers would carry the error of σ only.
Such an array takes 34 GB for 256 × 256 pixels, and nothing warns of it: use one model for each row, and declare σ in each. The error of
every pixel is right. For a mean over several rows, see [Arrays and linear algebra](getting-started.md#arrays-and-linear-algebra).

You can also estimate σ from another statistic of a background without signal (one channel). Divide it by:

| Statistic of the background | Divide by |
|---|---|
| its standard deviation | √(2 − π/2) = 0.655 |
| its mean | √(π/2) = 1.253 |
| the standard deviation of the complex noise, √(mean of its squared modulus) | √2 = 1.414 |

**The 400 pixels are independent here; those of a real image often are not**, after an interpolation or a filter: the error announced is then
too small. If you have repeated scans, use them. Leave out one group of scans at a time, with all its pixels, and compute again (a jackknife):

```python
def corrected(groups):                              # one result, from all the scans and all the pixels of the region and the background
    return mri.signal_from_mean(groups[..., :400].mean(), np.sqrt(np.mean(groups[..., 400:]**2) / 2))

# ten groups of two scans; each value of the noise fills four pixels
groups = np.array([[np.repeat([*image(60.0, 40.0, 100), *image(0.0, 40.0, 100)], 4) for _ in range(2)] for _ in range(10)])
left_out = [corrected(np.delete(groups, i, axis=0)) for i in range(10)]
error = 9 / 10**0.5 * np.std(left_out, ddof=1)                 # for g groups, (g − 1)/√g times the standard deviation
print(f"{corrected(groups):.1f} ± {error:.1f}")                 # 61.1 ± 1.7
```

The pixels need not be independent, nor the region and the background. The groups must have the same size and be independent of each other: a
drift usually makes this error too large, and a positive correlation between the effects of different groups on the result makes it too small
(take longer groups). Over 4000 such
series, the results have a standard deviation of 1.16, and this error is 1.15 (root mean square). It scatters by 24 % from one series to the
other, with 10 groups: the one above is large. With all the pixels taken as independent, it would be 0.6. For a plain mean, this error is that of
`readings` for the averages of the groups. The jackknife serves for another result, if it varies smoothly with the data: a corrected signal, a
ratio, a fit, but not a median.

With a single image, multiply each standard error by √(pixels/independent pixels). This number can differ between the region and the background.
For 400 pixels and zero filling by 2 in each direction, the error found is 2.3, and the true one 4.5: they count for about 100 independent pixels.

Two other corrections are common. The mean of the squares is signal² + 2σ², exactly:

```python
square = m.readings(region**2, bias=0.0, name="squares")
print(f"{ec.sqrt(square - 2 * sigma**2):.1f}")                  # 61.1 ± 2.5 [bias -0.1]
```

(Here `square` and `mean` come from the same pixels: do not combine them as independent quantities.) And if the complex images are available,
average n scans before taking the magnitude: σ is then divided by √n, and the bias σ²/(2 signal) by n. This needs the same phase in all scans:
normal phases of standard deviation d, in radians, independent from one scan to the next, multiply the signal by exp(−d²/2), for many scans.

Limits of this correction:

- The error bar is that of the first order: it means little when it is not small against the signal.
- The signal must be the same in the whole region. For a region half without signal and half at 2 σ, the result is 1.34 σ, and the
  mean of the signals is σ.
- σ must be the same in the region and in the background. With parallel imaging it can vary over the image, and with several channels the
  magnitude need not have the distribution of Rice ([St-Jean et al. 2020](references.md)).
- An average below 1.25 σ, which happens by chance when the signal is weak, has no solution: `signal_from_mean` raises a `DomainError`. If
  the mean and σ are both numbers, `below="nan"` gives NaN there instead, and a mean that ignores these NaN is biased, upwards if they are many.

## A noise model fitted to a few scans

A usual way to get the error of an image: scan n times, take the mean of the complex scans as the signal, and simulate the noise around it. But
this mean contains noise too, so that its magnitude is larger than the signal on average, and the variance of a magnitude depends on the signal
when it is weak. With several channels, the scans also give the weights that combine them, and these weights carry the noise of the n scans.

`fitted_variance` gives the mean, over all the possible series of n scans, of the variance found in this way (`fitted`) and of the true variance of
a new scan combined with the same weights (`actual`):

```python
r = mri.fitted_variance(1.0, 1.0, 20, coils=8)                 # signal = σ, 20 scans, 8 channels
print(round(r.fitted, 3), round(r.actual, 3), round(r.ratio, 2))      # 0.689 0.541 1.27

for signal in (1.0, 2.0, 3.0, 5.0):
    print(f"{signal:.0f}", *(f"{mri.fitted_variance(signal, 1.0, n, coils=c).ratio:.3f}" for c in (1, 8) for n in (5, 20, 80)))
```

```text
1 1.048 1.013 1.003 1.688 1.274 1.079
2 0.993 0.998 0.999 1.221 1.063 1.016
3 0.995 0.999 1.000 1.046 1.012 1.003
5 1.000 1.000 1.000 1.005 1.001 1.000
```

Columns: signal/σ; ratio fitted/actual for 1 channel and 5, 20, 80 scans; the same for 8 channels. With one channel the ratio is within 5 % of 1
for these signals, but it is 1.17 without signal for 5 scans. It falls below 1 near a signal of 1.6 σ. With 8 channels, a signal of σ and 5 scans,
the variance is too large by 69 %. More draws in the simulation do not change this. More scans do: for many scans, the excess is proportional to 1/n.

The signal is that of the combined image, the norm of the vector of the channels. If each of the 8 channels has a signal of σ, it is √8 σ, and
the ratios are 1.060, 1.015 and 1.004.

What these numbers are worth:

- The means and variances of a magnitude are exact formulas. `fitted` and `actual` are integrals computed numerically, under the hypotheses of
  {func}`~errorcalculus.applications.mri.fitted_variance`: normal noise, independent channels of the same σ, σ known, the same signal in all scans.
- If σ is estimated from the same scans, the mean and the scatter of the variance found both change: for one channel, a signal of σ and 5 scans,
  the ratio is 1.03 instead of 1.05, with a scatter of 44 % from one series to the other.
- They are means over the series of scans: for a signal of σ and 5 scans, 41 % of the series give a variance below the true one with one channel,
  and fewer than one in 1000 with 8.
- They are checked against simulations of the channels, not against measurements on a scanner.

With one channel, the sample variance of the magnitudes of n independent scans (divisor n − 1) is unbiased, whatever the signal, without a model.
