# Lab work

Five classic measurements, from the readings to the written result: Ohm's law, a pendulum, a calibration line, the discharge of a
capacitor, the top of a peak. The code of each section runs alone. {doc}`getting-started` presents the library.

With your own readings, change also the numbers that the code takes from these: the 10 of `time / 10` (oscillations timed),
`p0=[6, 10]` (rough values of U0 and τ, read on the curve), `i - 3`, `i + 4` and the 7 of `np.full` (the window of the peak, which
depends on the step of the abscissae); if the noise of the peak is not known, write `cov=True` alone, without `w`.

## What ± means

`±` is one standard deviation of the error, not an interval that is sure to hold the true value. For normal errors, the
true value is within one standard deviation in 68 % of the cases, and within two in 95 %, if the standard deviation is
known. Computed from a few readings, it is not well known, and the intervals hold less. For the mean of n readings:

| n | within 1 standard deviation | within 2 | for 95 %, multiply by |
|---|---|---|---|
| 3 | 58 % | 82 % | 4.3 |
| 5 | 63 % | 88 % | 2.8 |
| 10 | 66 % | 92 % | 2.3 |
| known | 68 % | 95 % | 2.0 |

**With 3 to 5 readings, write their number next to the result.** The last column (Student's t) is for a mean alone; for a result
computed from it and other inputs, the right factor is smaller, but not below 2: `interval` computes it, as for the pendulum below.

## What to declare

**An error that is the same for all the readings, once, as an input of its own**: the gain of a meter, a zero, a stock solution. It
moves all the points of a fit together, and the residuals do not show it. For Ohm's law, with the gains of the two meters known to
± 0.5 % and ± 1 % (limits, to be divided by √3: see the table of {doc}`examples-metrology`):

```python
import numpy as np
import errorcalculus as ec

current = np.arange(1, 9) * 0.010                                         # A
voltage = np.array([0.993, 1.998, 3.017, 4.007, 4.984, 6.000, 6.994, 8.001])                    # V
m = ec.Model(order=1)
slope, zero = m.fitted(*np.polyfit(current, voltage, 1, cov=True), df=6, names=["slope", "zero"])
voltmeter = m.input(1.0, std=0.005 / np.sqrt(3), name="voltmeter")
ammeter = m.input(1.0, std=0.01 / np.sqrt(3), name="ammeter")
print(f"{slope:.2u}")                             # 99.95 ± 0.16
print(f"{slope * voltmeter / ammeter:.2u}")       # 99.95 ± 0.67
```

R = 99.95 ± 0.67 Ω; ± 0.16 forgets the meters. `df=6` says that the noise was estimated from the residuals of the fit, 8 points minus 2
parameters: without it, `interval` would be too narrow, with `df = inf` as the only sign. (`.2u` keeps two digits of the standard deviation; `.3f` can print `1.400 ± 0.000`.)

**The numbers that you read, once each; compute the others from them.** On an optical bench, declare the three positions, not the
distances p and q, which share that of the lens: with 2 mm on each, p = 0.30 m and q = 0.60 m, the focal length has a standard
deviation of 1.13 mm. p and q declared apart would give 0.92 mm with 2 mm on each, and 1.30 mm with 2√2 mm, that of a difference.

**The noise** is supposed here to be the same for all the readings; if it grows with them, see {doc}`from-a-fit`.

```{warning}
These mistakes give a wrong standard deviation without any message:
- the standard deviation of the readings, in place of that of their mean, √n times smaller;
- a limit declared as a standard deviation, without 1/√3;
- a common error left out, or a number computed by hand from others that are declared too;
- in `curve_fit`, only one of `sigma=` and `absolute_sigma=True`: a known noise needs both;
- the names of `fitted` in another order than the parameters (`np.polyfit`: highest degree first).
```

## A pendulum: a series of readings

Ten oscillations are timed, ten times. The length is read on a ruler, to ± 1 mm (limits):

```python
import numpy as np
import errorcalculus as ec

t10 = np.array([17.97, 18.05, 17.88, 17.93, 18.02, 17.91, 17.99, 17.86, 18.01, 17.96])          # s
m = ec.Model(order=1)
time = m.readings(t10, name="timing")                                     # the mean, with its standard deviation
length = m.input(0.801, std=0.001 / np.sqrt(3), name="ruler")             # m
g = 4 * np.pi**2 * length / (time / 10) ** 2
d = g - 9.81
print(round(d.value / d.std, 1))                  # -0.2
print(g.interval(0.95))                           # 9.806 ± 0.050 (95 %, k = 2.20, df = 11)
print(ec.budget(g))
```

```text
result: 9.806 ± 0.023
input        std  sensitivity  component   df  share of variance
timing    0.0197        -1.09     0.0215    9             90.3 %
ruler   0.000577         12.2    0.00707  inf              9.7 %
total                             0.0227   11            100.0 %
```

**Result:** g = 9.806 ± 0.023 m/s² (one standard deviation, ten readings). Timing makes 90 % of the variance: more oscillations would
help more than a better ruler. Only the errors that were declared are counted: swings of ± 10°, for which the formula is not
exact, lengthen the period by 0.19 % and lower g by 0.037 m/s², more than the standard deviation.

**A coarse display.** If the readings take only a few different values, the step d of the display counts too: write
`m.readings(values, resolution=d)`, which adds the variance d²/12. Without it, the interval can be much too narrow, with no message.

**Comparing.** The difference d is 0.2 standard deviations from 0: below 2, the two values agree. Compare two results in the same way,
with `d = g1 - g2`, not with `==`, which is `False` for any two measurements.

## A calibration line, read backwards

Seven standard solutions give a line, absorbance against concentration, and the sample is read three times. The noise is not
known: `cov=True` estimates it from the residuals, as s for the sample. The standards were all diluted from one stock solution,
known to 1 % (one standard deviation): a common error.

```python
import numpy as np
import errorcalculus as ec

conc = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])                    # mg/L
absorbance = np.array([0.008, 0.148, 0.293, 0.428, 0.576, 0.709, 0.865])
sample = np.array([0.524, 0.525, 0.527])
line, line_cov = np.polyfit(conc, absorbance, 1, cov=True)
s = np.sqrt(np.sum((absorbance - np.polyval(line, conc)) ** 2) / (len(conc) - 2))
cov = np.zeros((3, 3))
cov[:2, :2], cov[2, 2] = line_cov, s**2 / len(sample)
m = ec.Model(order=1)
slope, intercept, reading = m.fitted([*line, sample.mean()], cov, df=5, names=["slope", "intercept", "sample"])
c0 = (reading - intercept) / slope
c1 = c0 * m.input(1.0, std=0.01, name="stock")
print(f"{c0:.2u}")                                # 7.309 ± 0.050
print(f"{c1:.2u}")                                # 7.309 ± 0.089
```

**Result:** the concentration is 7.309 ± 0.089 mg/L (one standard deviation). The three errors come from the same s, with 7 − 2 = 5 degrees of
freedom: one `fitted` counts them once. Declare the slope and the intercept together, by `fitted`:
as two independent inputs, they would give c0 ± 0.081. Read the sample within the range of the standards.

## A capacitor: a fit, then a half-life

The voltage of a capacitor is read every 5 s, with a noise of 0.05 V, seen on repeated readings of a constant voltage:

```py
import numpy as np
import errorcalculus as ec
from scipy.optimize import curve_fit

t = np.arange(0.0, 50.0, 5.0)                                             # s
U = np.array([5.97, 4.26, 3.12, 2.20, 1.46, 1.10, 0.75, 0.56, 0.31, 0.29])                      # V

def discharge(t, U0, tau):
    return U0 * np.exp(-t / tau)

popt, pcov = curve_fit(discharge, t, U, p0=[6, 10], sigma=np.full(10, 0.05), absolute_sigma=True)
U0, tau = ec.Model(order=1).fitted(popt, pcov, names=["U0", "tau"])
print(f"{tau * np.log(2):.2u}")                   # 10.18 ± 0.12
print(f"{discharge(12, U0, tau):.2u}")            # 2.648 ± 0.022
print(round(np.sum(((U - discharge(t, *popt)) / 0.05) ** 2), 1))          # 9.3
```

**Result:** the half-life is 10.18 ± 0.12 s, and the voltage at 12 s is 2.648 ± 0.022 V (one standard deviation). The last number is χ²,
to be compared with points − parameters, 8: the curve and the 0.05 V agree with the readings. χ² sees neither an offset nor correlated errors:
with a voltmeter that reads 0.05 V too high every time, it is 8.9 on average, and ± 2 standard deviations hold the true
half-life in 56 % of the cases. If the zero is not sure, add a constant to the curve. If the noise is not known, leave out both
`sigma` and `absolute_sigma`, and give `df=8` to `fitted`.

## A peak: its position and its height

An absorbance is read every 2 nm, with a noise of 0.010. Fit a parabola to the readings around the largest: the top of
a u² + b u + c is at u = −b/(2a), and its height is c − b²/(4a).

```python
import numpy as np
import errorcalculus as ec

x = np.arange(518.0, 548.0, 2.0)                                          # nm
y = np.array([0.489, 0.587, 0.661, 0.748, 0.819, 0.876, 0.882, 0.912, 0.872, 0.832, 0.775, 0.694, 0.611, 0.511, 0.420])
i = y.argmax()
near = slice(i - 3, i + 4)                        # seven readings
fit = np.polyfit(x[near] - x[i], y[near], 2, w=np.full(7, 1 / 0.010), cov="unscaled")
a, b, c = ec.Model(order=1).fitted(*fit, names=["a", "b", "c"])
print(f"{x[i] - b / (2 * a):.2u}")                # 531.27 ± 0.18
print(f"{c - b**2 / (4 * a):.2u}")                # 0.8988 ± 0.0057
print(round(a.value / a.std, 1))                  # -10.3
```

**Result:** the peak is at 531.27 ± 0.18 nm, and its absorbance is 0.8988 ± 0.0057 (one standard deviation).

**The window must not be wider than half of the peak's width at half height** (here, 12 nm for 28 nm). At this limit the height
of a Gaussian peak is 0.1 to 0.2 % too low, and that of a Lorentzian one, whose wings are wide, 0.4 to 0.6 %: with a smaller noise than
here, or for wide wings, take it narrower. Beyond, both standard deviations are too small, even for a symmetrical
peak: with a window of 28 nm, ± 2 of them hold the true position in 55 to 75 % of the cases, depending on where the top falls
between two abscissae, and the true height almost never. The window must also show the curvature: a negative by three standard
deviations at least (here, ten).

**Why not `argmax`?** The position of the largest reading jumps between abscissae, with a derivative of 0 elsewhere: `ec.wrap` can only
find a standard deviation of 0, while it varies by 1.1 nm between experiments.

## How often ± 2 standard deviations hold the true value

Each experiment was repeated by simulation. After a fit with an estimated noise, read the first table at n = points − parameters + 1.

| Result | Noise | They hold it in |
|---|---|---|
| g | estimated from 10 readings | 93 % |
| c0, without the stock solution | estimated from 7 points | 90 % (for 95 %, multiply by 2.6) |
| half-life | known; estimated from the 10 points | 95 %; 92 % |
| position of the peak | known | 95 % |
